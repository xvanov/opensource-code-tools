"""Tests for the subscription-rate estimator and the OSS-call lister."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from tier.analysis import (
    estimate_subscription_rate,
    list_frontier_observations,
    list_oss_calls,
)


def _make_db(tmp_path: Path) -> Path:
    p = tmp_path / "tel.sqlite"
    conn = sqlite3.connect(str(p))
    conn.executescript(
        """
        CREATE TABLE calls (
            ts REAL NOT NULL,
            tier TEXT NOT NULL,
            model TEXT NOT NULL,
            input_tok INTEGER NOT NULL,
            output_tok INTEGER NOT NULL,
            latency_ms REAL NOT NULL,
            escalations INTEGER NOT NULL,
            streamed INTEGER NOT NULL,
            status TEXT NOT NULL,
            extra_json TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()
    return p


def _insert(db: Path, ts: float, tier: str, model: str, in_t: int, out_t: int, extra: dict):
    conn = sqlite3.connect(str(db))
    conn.execute(
        "INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,?,?)",
        (ts, tier, model, in_t, out_t, 0.0, 0, 0, "ok", json.dumps(extra)),
    )
    conn.commit()
    conn.close()


def test_subscription_rate_no_observations(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    obs = list_frontier_observations(db)
    assert obs == []
    est = estimate_subscription_rate(obs)
    assert est.samples_used == 0
    assert est.dollars_per_million_tokens_raw == float("inf")
    assert est.dollars_per_million_tokens_weighted == float("inf")
    assert any("no frontier observations" in n for n in est.notes)


def test_subscription_rate_basic_extrapolation(tmp_path: Path) -> None:
    """Two consecutive frontier calls in the same 7d window: 10K tokens consumed,
    7d-utilization ticked from 0.10 to 0.11 (1 percentage point)."""
    db = _make_db(tmp_path)
    base = time.time()
    reset = int(base + 7 * 86400)
    # call A — establishes baseline
    _insert(
        db, base, "frontier", "claude-opus-4-7", 0, 0,
        {
            "anthropic_ratelimit": {
                "anthropic-ratelimit-unified-7d-utilization": 0.10,
                "anthropic-ratelimit-unified-7d-reset": reset,
            }
        },
    )
    # call B — 5K input + 5K output, util went +1pp
    _insert(
        db, base + 60, "frontier", "claude-opus-4-7", 5000, 5000,
        {
            "anthropic_ratelimit": {
                "anthropic-ratelimit-unified-7d-utilization": 0.11,
                "anthropic-ratelimit-unified-7d-reset": reset,
            }
        },
    )
    obs = list_frontier_observations(db)
    assert len(obs) == 2
    est = estimate_subscription_rate(obs, monthly_price_usd=200.0)
    # 10,000 tokens for 1pp ⇒ 1,000,000 tokens at 100%; ×4.345 weeks ⇒ ~4.345M/mo;
    # at $200/mo ⇒ ~$46/M tokens.
    assert est.samples_used == 1
    assert abs(est.median_tokens_per_pct_7d_raw - 10000.0) < 1e-6
    assert abs(est.estimated_weekly_token_cap_raw - 1_000_000.0) < 1e-3
    assert 40.0 < est.dollars_per_million_tokens_raw < 50.0


def test_subscription_rate_skips_cross_window(tmp_path: Path) -> None:
    """If 7d-reset epoch differs between two observations, the pair is skipped — different
    weekly windows aren't comparable."""
    db = _make_db(tmp_path)
    base = time.time()
    _insert(
        db, base, "frontier", "claude-opus-4-7", 0, 0,
        {"anthropic_ratelimit": {"anthropic-ratelimit-unified-7d-utilization": 0.95,
                                  "anthropic-ratelimit-unified-7d-reset": 100}},
    )
    # Reset rolled over → window changed → next util is unrelated.
    _insert(
        db, base + 60, "frontier", "claude-opus-4-7", 1_000_000, 1_000_000,
        {"anthropic_ratelimit": {"anthropic-ratelimit-unified-7d-utilization": 0.02,
                                  "anthropic-ratelimit-unified-7d-reset": 200}},
    )
    est = estimate_subscription_rate(list_frontier_observations(db))
    assert est.samples_used == 0


def test_subscription_rate_skips_negative_or_zero_delta(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    base = time.time()
    reset = int(base + 7 * 86400)
    # No util change → drop sample
    _insert(
        db, base, "frontier", "claude-opus-4-7", 0, 0,
        {"anthropic_ratelimit": {"anthropic-ratelimit-unified-7d-utilization": 0.10,
                                  "anthropic-ratelimit-unified-7d-reset": reset}},
    )
    _insert(
        db, base + 60, "frontier", "claude-opus-4-7", 5000, 5000,
        {"anthropic_ratelimit": {"anthropic-ratelimit-unified-7d-utilization": 0.10,
                                  "anthropic-ratelimit-unified-7d-reset": reset}},
    )
    est = estimate_subscription_rate(list_frontier_observations(db))
    assert est.samples_used == 0


def test_list_oss_calls_filters_by_openrouter_id(tmp_path: Path) -> None:
    """Only calls with `openrouter_id` in extra_json should be returned."""
    db = _make_db(tmp_path)
    base = time.time()
    _insert(db, base, "mid", "qwen", 100, 50, {"openrouter_id": "gen-abc"})
    _insert(db, base + 1, "mid", "qwen", 100, 50, {})  # no id captured (legacy row)
    _insert(db, base + 2, "frontier", "opus", 100, 50, {"openrouter_id": "x"})  # wrong tier
    rows = list_oss_calls(db)
    assert len(rows) == 1
    assert rows[0]["openrouter_id"] == "gen-abc"


def test_subscription_rate_ignores_calls_without_ratelimit(tmp_path: Path) -> None:
    """Frontier calls with no captured rate-limit header (older code path) are skipped, not
    crashed on."""
    db = _make_db(tmp_path)
    base = time.time()
    _insert(db, base, "frontier", "claude-opus-4-7", 0, 0, {})
    _insert(db, base + 60, "frontier", "claude-opus-4-7", 5000, 5000, {})
    est = estimate_subscription_rate(list_frontier_observations(db))
    assert est.samples_used == 0
    assert any("usable" in n for n in est.notes)
