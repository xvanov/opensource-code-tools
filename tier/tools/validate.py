"""Quality gate for OSS-tier responses.

Phase 3-ish, but the dispatcher needs the gate from day one to avoid serving malformed tool
calls or empty responses to Claude Code. The gate is intentionally conservative — it only
flags clear failures (no content + no tool calls, hallucinated tool name, malformed input
JSON shape). Style/quality scoring belongs in the bake-off harness, not the hot path.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class QualityCheckResult:
    ok: bool
    reason: str = ""


def quality_check_anthropic_message(
    msg: dict[str, Any], *, request_tools: list[dict[str, Any]] | None = None
) -> QualityCheckResult:
    """Validate that an Anthropic-format message coming back from an OSS tier is usable.

    Triggers escalation when:
      * content is empty AND no tool_use blocks
      * a tool_use block names a tool that wasn't offered in the request
      * a tool_use block's input is not a JSON object
    """
    content = msg.get("content") or []
    if not content:
        return QualityCheckResult(False, "empty content")

    tool_blocks = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
    text_blocks = [b for b in content if isinstance(b, dict) and b.get("type") == "text"]

    # All-empty case: no text and no tool calls.
    if not tool_blocks and all(not b.get("text") for b in text_blocks):
        return QualityCheckResult(False, "no text content and no tool calls")

    if tool_blocks:
        offered_names = {t.get("name") for t in (request_tools or []) if isinstance(t, dict)}
        for tb in tool_blocks:
            name = tb.get("name", "")
            if offered_names and name not in offered_names:
                return QualityCheckResult(False, f"hallucinated tool name: {name!r}")
            if not isinstance(tb.get("input"), dict):
                return QualityCheckResult(False, f"tool_use input not a JSON object: {name!r}")

    return QualityCheckResult(True)
