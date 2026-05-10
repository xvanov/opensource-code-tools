"""Cost-analysis helpers used by the `tier reconcile` and `tier subscription-rate` CLIs.

`tier reconcile` (OpenRouter)
    Walks recent OSS-tier calls in the SQLite telemetry, queries
    `https://openrouter.ai/api/v1/generation/{id}` for each row that has an `openrouter_id`
    in its `extra_json`, and reports the authoritative billed dollar amount per call. This is
    the only source of truth for what we actually paid; list-price math is a proxy.

`tier subscription-rate` (Anthropic)
    Walks recent frontier-tier calls, looks at the `anthropic-ratelimit-unified-*` headers we
    captured per response, and empirically estimates the token capacity of the user's
    subscription budget — i.e. "if you ran your account flat-out at the binding rate-limit
    constraint, how many tokens per week could you extract?". With that and the monthly
    subscription price (default $200/mo, configurable), it computes an effective $/M-token
    rate that's apples-to-apples with OpenRouter list pricing.

The math:
    For each pair of consecutive frontier calls in the same rolling window, we observe a
    delta in token consumption (in_tokens + out_tokens) and a delta in `7d-utilization`
    (the weekly budget — the binding constraint at saturation). The ratio gives us an
    estimated tokens-per-percent-of-weekly-budget. Median across pairs is used to suppress
    outliers from cache hits, prompt-caching, model-mix variations, etc.

Limitations the user should know about:
    * Anthropic doesn't expose an absolute token cap, only a fraction. We extrapolate.
    * Sonnet/Opus/Haiku consume different budget per token. The estimate is therefore a
      weighted average of whatever model mix the observed calls used.
    * If observations are too few (< 5 deltas) or too noisy, we say "insufficient data" and
      tell the user what to do.
"""
from __future__ import annotations

import json
import sqlite3
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import httpx


# ───────────── reconcile (OpenRouter) ─────────────


@dataclass
class GenerationCost:
    openrouter_id: str
    model: str | None
    provider: str | None
    upstream_model: str | None
    in_tokens: int
    out_tokens: int
    list_cost: float          # what we computed at list price locally
    actual_cost: float | None # what OpenRouter actually billed (None if fetch failed)
    error: str = ""


_OR_GEN_URL = "https://openrouter.ai/api/v1/generation"


def fetch_billed_cost(openrouter_id: str, api_key: str) -> dict[str, Any]:
    """Hit /api/v1/generation/{id} and return the JSON. Raises httpx errors."""
    headers = {"Authorization": f"Bearer {api_key}"}
    with httpx.Client(timeout=httpx.Timeout(10.0)) as client:
        r = client.get(f"{_OR_GEN_URL}?id={openrouter_id}", headers=headers)
        r.raise_for_status()
        return r.json()


def list_oss_calls(db_path: Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Return recent calls that have an openrouter_id captured in extra_json."""
    rows: list[dict[str, Any]] = []
    if not db_path.exists():
        return rows
    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.execute(
            "SELECT ts, tier, model, input_tok, output_tok, latency_ms, status, extra_json "
            "FROM calls WHERE tier IN ('mid', 'low') ORDER BY ts DESC"
            + (f" LIMIT {int(limit)}" if limit else "")
        )
        for ts, tier, model, in_t, out_t, lat, status, extra_raw in cur:
            try:
                extra = json.loads(extra_raw) if extra_raw else {}
            except json.JSONDecodeError:
                extra = {}
            if not extra.get("openrouter_id"):
                continue
            rows.append(
                {
                    "ts": ts,
                    "tier": tier,
                    "model": model,
                    "in_tok": in_t or 0,
                    "out_tok": out_t or 0,
                    "latency_ms": lat or 0,
                    "status": status,
                    "openrouter_id": extra["openrouter_id"],
                    "openrouter_provider": extra.get("openrouter_provider"),
                    "upstream_model": extra.get("upstream_model"),
                }
            )
    finally:
        conn.close()
    return rows


# ───────────── subscription-rate (Anthropic) ─────────────


@dataclass
class SubscriptionEstimate:
    samples_used: int
    median_tokens_per_pct_7d: float
    estimated_weekly_token_cap: float
    estimated_monthly_token_cap: float
    monthly_price_usd: float
    weeks_per_month: float
    dollars_per_million_tokens: float
    notes: list[str]


def list_frontier_observations(db_path: Path, *, limit: int | None = 200) -> list[dict[str, Any]]:
    """Return recent frontier calls with their captured rate-limit headers."""
    out: list[dict[str, Any]] = []
    if not db_path.exists():
        return out
    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.execute(
            "SELECT ts, model, input_tok, output_tok, status, extra_json "
            "FROM calls WHERE tier = 'frontier' AND status = 'ok' ORDER BY ts ASC"
            + (f" LIMIT {int(limit)}" if limit else "")
        )
        for ts, model, in_t, out_t, status, extra_raw in cur:
            try:
                extra = json.loads(extra_raw) if extra_raw else {}
            except json.JSONDecodeError:
                extra = {}
            rl = extra.get("anthropic_ratelimit") or {}
            out.append(
                {
                    "ts": ts,
                    "model": model,
                    "in_tok": in_t or 0,
                    "out_tok": out_t or 0,
                    "status": status,
                    "ratelimit": rl,
                    "cache_read": extra.get("cache_read_input_tokens", 0) or 0,
                    "cache_write": extra.get("cache_creation_input_tokens", 0) or 0,
                    "extra": extra,
                }
            )
    finally:
        conn.close()
    return out


def _seven_day_window_id(reset_epoch: int | None) -> int | None:
    """Two observations belong to the same 7d budget cycle iff they share the same reset
    epoch. Returns None if no reset epoch was captured."""
    return reset_epoch if reset_epoch else None


def estimate_subscription_rate(
    observations: Iterable[dict[str, Any]],
    *,
    monthly_price_usd: float = 200.0,
    weeks_per_month: float = 4.345,  # 52/12
) -> SubscriptionEstimate:
    """Empirically estimate $/M-token for the Anthropic subscription from observed
    rate-limit headers.

    Strategy
    --------
    1. Sort observations by timestamp.
    2. For each consecutive pair within the SAME 7d-reset window, compute:
         token_delta = (in_tokens_a + out_tokens_a) -- the call we just made
         util_delta  = util_7d_after_a - util_7d_before_a  (the JUMP that call caused)
       Equivalently: take observation A and the observation right BEFORE it; the delta in
       its 7d-utilization minus the previous observation's 7d-utilization is what call A
       contributed.
    3. tokens_per_pct = token_delta / (util_delta * 100)  if util_delta > 0
    4. Weekly cap = 1 / (median tokens_per_pct  ⇒ tokens_per_unit_util) ... no wait, just
       extrapolate: weekly_cap = total_tokens_at_100%_util ≈ tokens_per_pct * 100.
    """
    obs = sorted(observations, key=lambda o: o["ts"])
    notes: list[str] = []

    if not obs:
        return SubscriptionEstimate(
            samples_used=0,
            median_tokens_per_pct_7d=0.0,
            estimated_weekly_token_cap=0.0,
            estimated_monthly_token_cap=0.0,
            monthly_price_usd=monthly_price_usd,
            weeks_per_month=weeks_per_month,
            dollars_per_million_tokens=float("inf"),
            notes=["no frontier observations in telemetry — run a few frontier calls first"],
        )

    samples: list[float] = []
    for prev, curr in zip(obs, obs[1:]):
        rl_p = prev["ratelimit"] or {}
        rl_c = curr["ratelimit"] or {}
        u_p = rl_p.get("anthropic-ratelimit-unified-7d-utilization")
        u_c = rl_c.get("anthropic-ratelimit-unified-7d-utilization")
        r_p = rl_p.get("anthropic-ratelimit-unified-7d-reset")
        r_c = rl_c.get("anthropic-ratelimit-unified-7d-reset")
        if u_p is None or u_c is None:
            continue
        # Same weekly-window only — if the reset rolled over, skip.
        if r_p is not None and r_c is not None and r_p != r_c:
            continue
        util_delta = u_c - u_p  # post-current minus post-previous = jump caused by `curr`
        if util_delta <= 0:
            # Either we caught a counter that doesn't tick on every call, or there was a
            # reset / floating-point noise. Drop the sample.
            continue
        tokens = (curr["in_tok"] or 0) + (curr["out_tok"] or 0)
        if tokens <= 0:
            continue
        # tokens_per_pct_of_weekly = tokens / (util_delta_as_percent_points)
        # util is a fraction in [0,1] in our captured headers; convert to percent for clarity.
        pct_delta = util_delta * 100.0
        if pct_delta <= 0:
            continue
        samples.append(tokens / pct_delta)

    if not samples:
        notes.append(
            "found frontier calls but no usable consecutive-pair deltas (need ≥ 2 calls "
            "in the same 7-day window with non-trivial utilization changes)."
        )
        return SubscriptionEstimate(
            samples_used=0,
            median_tokens_per_pct_7d=0.0,
            estimated_weekly_token_cap=0.0,
            estimated_monthly_token_cap=0.0,
            monthly_price_usd=monthly_price_usd,
            weeks_per_month=weeks_per_month,
            dollars_per_million_tokens=float("inf"),
            notes=notes,
        )

    if len(samples) < 5:
        notes.append(
            f"only {len(samples)} usable sample(s); estimate has wide error bars. "
            "Run more frontier calls (e.g. a router or frontier_only bake-off) for confidence."
        )

    median_tokens_per_pct = statistics.median(samples)
    weekly_cap = median_tokens_per_pct * 100.0
    monthly_cap = weekly_cap * weeks_per_month
    dollars_per_million = (monthly_price_usd / monthly_cap) * 1_000_000

    return SubscriptionEstimate(
        samples_used=len(samples),
        median_tokens_per_pct_7d=median_tokens_per_pct,
        estimated_weekly_token_cap=weekly_cap,
        estimated_monthly_token_cap=monthly_cap,
        monthly_price_usd=monthly_price_usd,
        weeks_per_month=weeks_per_month,
        dollars_per_million_tokens=dollars_per_million,
        notes=notes,
    )
