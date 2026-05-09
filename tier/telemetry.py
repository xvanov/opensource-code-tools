"""Telemetry sink.

Phase-1 logging + Phase-3 SQLite persistence. The CallRecord dataclass is the canonical row
schema; the `record_call` context manager populates one record per request and on exit both
logs it and (if a sink is registered) writes to SQLite. The sink is registered at app startup
in `tier.server.create_app`.

Why SQLite: zero-dependency, single file, queryable for the `tier stats` CLI, easy to ship.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

log = logging.getLogger("tier.telemetry")

# Module-level singleton sink. We previously used a contextvars.ContextVar so per-test isolation
# was free, but FastAPI request handlers run in tasks that don't reliably inherit the lifespan
# task's context, so the sink wasn't visible at request time. The lifespan owns install/uninstall.
_active_sink: "TelemetrySink | None" = None


@dataclass
class CallRecord:
    tier: str = "frontier"
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    escalations: int = 0
    streamed: bool = False
    status: str = "ok"
    extra: dict[str, object] = field(default_factory=dict)


@contextmanager
def record_call(tier: str, model: str) -> Iterator[CallRecord]:
    rec = CallRecord(tier=tier, model=model)
    start = time.perf_counter()
    try:
        yield rec
    except Exception:
        rec.status = "error"
        raise
    finally:
        rec.latency_ms = (time.perf_counter() - start) * 1000
        log.info(
            "call tier=%s model=%s in=%d out=%d latency=%.0fms esc=%d stream=%s status=%s",
            rec.tier,
            rec.model,
            rec.input_tokens,
            rec.output_tokens,
            rec.latency_ms,
            rec.escalations,
            rec.streamed,
            rec.status,
        )
        if _active_sink is not None:
            _active_sink.write(rec)


# ───────────── SQLite sink ─────────────

_SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    ts          REAL    NOT NULL,
    tier        TEXT    NOT NULL,
    model       TEXT    NOT NULL,
    input_tok   INTEGER NOT NULL,
    output_tok  INTEGER NOT NULL,
    latency_ms  REAL    NOT NULL,
    escalations INTEGER NOT NULL,
    streamed    INTEGER NOT NULL,
    status      TEXT    NOT NULL,
    extra_json  TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_calls_ts   ON calls(ts);
CREATE INDEX IF NOT EXISTS idx_calls_tier ON calls(tier);
"""


class TelemetrySink:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def write(self, rec: CallRecord) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO calls (ts,tier,model,input_tok,output_tok,latency_ms,"
                "escalations,streamed,status,extra_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    time.time(),
                    rec.tier,
                    rec.model,
                    rec.input_tokens,
                    rec.output_tokens,
                    rec.latency_ms,
                    rec.escalations,
                    1 if rec.streamed else 0,
                    rec.status,
                    json.dumps(rec.extra),
                ),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ───────────── queries used by the `tier stats` command ─────────────

    def summary(self) -> dict[str, object]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT tier, "
                "COUNT(*) AS n, "
                "SUM(input_tok) AS in_tok, "
                "SUM(output_tok) AS out_tok, "
                "AVG(latency_ms) AS avg_lat, "
                "SUM(CASE WHEN escalations > 0 THEN 1 ELSE 0 END) AS escalated, "
                "SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS errors "
                "FROM calls GROUP BY tier ORDER BY n DESC"
            )
            rows = [dict(zip([c[0] for c in cur.description], r)) for r in cur.fetchall()]
            cur = self._conn.execute("SELECT COUNT(*) FROM calls")
            total = cur.fetchone()[0]
            return {"total_calls": total, "by_tier": rows}


def install_sink(path: Path | str) -> TelemetrySink:
    global _active_sink
    if _active_sink is not None:
        _active_sink.close()
    _active_sink = TelemetrySink(Path(path))
    return _active_sink


def uninstall_sink() -> None:
    global _active_sink
    if _active_sink is not None:
        _active_sink.close()
        _active_sink = None
