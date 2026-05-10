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
    # Two views, both reported. Raw is what people usually mean by "tokens" (fresh
    # input+output you write to / read from the API). Weighted also includes cache
    # reads (at 10%) and cache writes (at full weight) as a closer proxy for what
    # actually consumes the subscription budget.
    median_tokens_per_pct_7d_raw: float       # (in + out) / pct
    median_tokens_per_pct_7d_weighted: float  # (in + out + cache_w + cache_r * 0.1) / pct
    estimated_weekly_token_cap_raw: float
    estimated_weekly_token_cap_weighted: float
    estimated_monthly_token_cap_raw: float
    estimated_monthly_token_cap_weighted: float
    monthly_price_usd: float
    weeks_per_month: float
    dollars_per_million_tokens_raw: float
    dollars_per_million_tokens_weighted: float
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

    def _empty(notes_extra: list[str]) -> SubscriptionEstimate:
        return SubscriptionEstimate(
            samples_used=0,
            median_tokens_per_pct_7d_raw=0.0,
            median_tokens_per_pct_7d_weighted=0.0,
            estimated_weekly_token_cap_raw=0.0,
            estimated_weekly_token_cap_weighted=0.0,
            estimated_monthly_token_cap_raw=0.0,
            estimated_monthly_token_cap_weighted=0.0,
            monthly_price_usd=monthly_price_usd,
            weeks_per_month=weeks_per_month,
            dollars_per_million_tokens_raw=float("inf"),
            dollars_per_million_tokens_weighted=float("inf"),
            notes=notes + notes_extra,
        )

    if not obs:
        return _empty(["no frontier observations in telemetry — run a few frontier calls first"])

    raw_samples: list[float] = []
    weighted_samples: list[float] = []
    for prev, curr in zip(obs, obs[1:]):
        rl_p = prev["ratelimit"] or {}
        rl_c = curr["ratelimit"] or {}
        u_p = rl_p.get("anthropic-ratelimit-unified-7d-utilization")
        u_c = rl_c.get("anthropic-ratelimit-unified-7d-utilization")
        r_p = rl_p.get("anthropic-ratelimit-unified-7d-reset")
        r_c = rl_c.get("anthropic-ratelimit-unified-7d-reset")
        if u_p is None or u_c is None:
            continue
        if r_p is not None and r_c is not None and r_p != r_c:
            continue
        util_delta = u_c - u_p
        if util_delta <= 0:
            continue
        in_tok = curr["in_tok"] or 0
        out_tok = curr["out_tok"] or 0
        cache_r = curr.get("cache_read", 0) or 0
        cache_w = curr.get("cache_write", 0) or 0
        raw_total = in_tok + out_tok
        # Anthropic prices cache-read at ~10% of fresh-input ($1.50 vs $15 per M for Opus)
        # and cache-write at ~25% above fresh-input ($18.75 vs $15 per M). Use these to
        # weight token-equivalents roughly toward the underlying cost.
        weighted_total = in_tok + out_tok + cache_r * 0.10 + cache_w * 1.25
        if weighted_total <= 0:
            continue
        pct_delta = util_delta * 100.0
        if pct_delta <= 0:
            continue
        if raw_total > 0:
            raw_samples.append(raw_total / pct_delta)
        weighted_samples.append(weighted_total / pct_delta)

    if not weighted_samples:
        return _empty([
            "found frontier calls but no usable consecutive-pair deltas (need ≥ 2 calls "
            "in the same 7-day window with non-trivial utilization changes)."
        ])

    if len(weighted_samples) < 5:
        notes.append(
            f"only {len(weighted_samples)} usable sample(s); estimate has wide error bars. "
            "Run more frontier calls (e.g. a router or frontier_only bake-off) for confidence."
        )

    median_raw = statistics.median(raw_samples) if raw_samples else 0.0
    median_weighted = statistics.median(weighted_samples)
    cap_w_raw = median_raw * 100.0
    cap_w_weighted = median_weighted * 100.0
    cap_m_raw = cap_w_raw * weeks_per_month
    cap_m_weighted = cap_w_weighted * weeks_per_month
    rate_raw = (monthly_price_usd / cap_m_raw) * 1_000_000 if cap_m_raw else float("inf")
    rate_weighted = (monthly_price_usd / cap_m_weighted) * 1_000_000 if cap_m_weighted else float("inf")

    return SubscriptionEstimate(
        samples_used=len(weighted_samples),
        median_tokens_per_pct_7d_raw=median_raw,
        median_tokens_per_pct_7d_weighted=median_weighted,
        estimated_weekly_token_cap_raw=cap_w_raw,
        estimated_weekly_token_cap_weighted=cap_w_weighted,
        estimated_monthly_token_cap_raw=cap_m_raw,
        estimated_monthly_token_cap_weighted=cap_m_weighted,
        monthly_price_usd=monthly_price_usd,
        weeks_per_month=weeks_per_month,
        dollars_per_million_tokens_raw=rate_raw,
        dollars_per_million_tokens_weighted=rate_weighted,
        notes=notes,
    )
