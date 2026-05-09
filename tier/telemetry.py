from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

log = logging.getLogger("tier.telemetry")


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
            "call tier=%s model=%s in=%d out=%d latency=%.0fms escalations=%d streamed=%s status=%s",
            rec.tier,
            rec.model,
            rec.input_tokens,
            rec.output_tokens,
            rec.latency_ms,
            rec.escalations,
            rec.streamed,
            rec.status,
        )
