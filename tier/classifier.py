"""Per-request tier classifier.

Deterministic, signal-based, **no LLM in the routing path**. Classifier reads the parsed
Anthropic request body plus the incoming headers and returns a Verdict pointing at one of the
three tiers. The classifier never makes a network call.

Signal precedence (first-match wins):
    1. X-Tier override header (dev/debug)
    2. Image content present       → frontier  (OSS tiers don't do vision reliably)
    3. Sensitive paths mentioned   → frontier  (security/auth/migrations etc.)
    4. Planning keywords           → frontier  (plan/design/review/audit)
    5. Long context (>100k tokens) → frontier  (low-tier context windows are short)
    6. Read-only tool palette + small context → low
    7. Write tools requested but small context → mid
    8. Default                     → mid
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from .tools.schema_translate import READ_ONLY_TOOLS, WRITE_TOOLS

log = logging.getLogger("tier.classifier")

VALID_TIERS = ("frontier", "mid", "low")

PLANNING_KEYWORDS = (
    "plan ",
    "design ",
    " architect",
    "architectur",
    "review",
    "audit",
    " decide",
    "tradeoff",
    "trade-off",
)

# Substring fragments that, when seen anywhere in the prompt or system text, force the request
# onto the frontier tier. Configurable from YAML in v0.2.
SENSITIVE_PATH_FRAGMENTS = (
    "security/",
    "auth/",
    "/auth.",
    "migrations/",
    "secrets/",
    ".env",
    "credentials",
    "private_key",
)


@dataclass(frozen=True)
class Verdict:
    tier: str
    reason: str
    confidence: float = 1.0
    signals: dict[str, Any] | None = None


class Classifier:
    """Phase-1 rule-based classifier.

    The Phase-3 telemetry will record (verdict, escalation_outcome) pairs so we can tune these
    rules from data instead of intuition. For now they're hand-tuned against the kinds of calls
    Claude Code emits during normal coding sessions.
    """

    def __init__(
        self,
        *,
        long_context_tokens: int = 100_000,
        low_context_tokens: int = 32_000,
        sensitive_paths: tuple[str, ...] = SENSITIVE_PATH_FRAGMENTS,
        planning_keywords: tuple[str, ...] = PLANNING_KEYWORDS,
        force_tier: str | None = None,
    ) -> None:
        self._long_context_tokens = long_context_tokens
        self._low_context_tokens = low_context_tokens
        self._sensitive_paths = sensitive_paths
        self._planning_keywords = planning_keywords
        if force_tier and force_tier not in VALID_TIERS:
            raise ValueError(
                f"force_tier={force_tier!r} not in {VALID_TIERS}; check TIER_FORCE_TIER env"
            )
        self._force_tier = force_tier

    def classify(
        self, request: dict[str, Any], headers: dict[str, str] | None = None
    ) -> Verdict:
        headers = headers or {}
        signals: dict[str, Any] = {}

        # 0. Server-level force override (TIER_FORCE_TIER). Used by bake-off harness to pin a
        # proxy instance to one tier when the upstream client can't set X-Tier.
        if self._force_tier:
            return Verdict(
                tier=self._force_tier,
                reason="TIER_FORCE_TIER env override",
                signals={"force": self._force_tier},
            )

        # 1. Explicit override.
        override = _header(headers, "x-tier")
        if override and override.lower() in VALID_TIERS:
            return Verdict(
                tier=override.lower(),
                reason="x-tier header override",
                signals={"override": override},
            )

        # 2. Vision content.
        if self._has_images(request):
            return Verdict(tier="frontier", reason="image content present")

        # 3. Sensitive paths.
        all_text = self._all_text(request).lower()
        signals["context_chars"] = len(all_text)
        for frag in self._sensitive_paths:
            if frag in all_text:
                return Verdict(
                    tier="frontier",
                    reason=f"sensitive path fragment: {frag!r}",
                    signals=signals | {"sensitive_path": frag},
                )

        # 4. Planning keywords.
        for kw in self._planning_keywords:
            if kw in all_text:
                return Verdict(
                    tier="frontier",
                    reason=f"planning keyword: {kw.strip()!r}",
                    confidence=0.85,
                    signals=signals | {"planning_keyword": kw.strip()},
                )

        # 5. Token-budget gate.
        ctx_tokens = self._estimate_tokens(all_text)
        signals["context_tokens"] = ctx_tokens
        if ctx_tokens > self._long_context_tokens:
            return Verdict(
                tier="frontier",
                reason=f"context > {self._long_context_tokens} tokens",
                confidence=0.9,
                signals=signals,
            )

        # 6/7. Tool palette analysis.
        tool_names = self._tool_names(request)
        signals["tool_names"] = sorted(tool_names)
        has_write = bool(tool_names & WRITE_TOOLS)
        only_read = bool(tool_names) and tool_names.issubset(READ_ONLY_TOOLS)

        if only_read and ctx_tokens < self._low_context_tokens:
            return Verdict(
                tier="low",
                reason="read-only tool palette + small context",
                confidence=0.85,
                signals=signals,
            )

        # 8. Default → mid. Write tools allowed at mid; classifier does NOT auto-escalate to
        # frontier here because mid models (Qwen-32B) handle implementation/refactor well.
        return Verdict(
            tier="mid",
            reason="default implementation tier",
            confidence=0.7,
            signals=signals | {"has_write_tools": has_write},
        )

    # ───────────── helpers ─────────────

    def _has_images(self, request: dict[str, Any]) -> bool:
        for m in request.get("messages", []) or []:
            content = m.get("content", "")
            if isinstance(content, list):
                for b in content:
                    if isinstance(b, dict) and b.get("type") in ("image", "image_url"):
                        return True
        return False

    def _tool_names(self, request: dict[str, Any]) -> set[str]:
        names: set[str] = set()
        for t in request.get("tools", []) or []:
            n = t.get("name") if isinstance(t, dict) else None
            if n:
                names.add(n)
        return names

    def _estimate_tokens(self, text: str) -> int:
        # Crude proxy: ~4 chars/token. Phase 3 swaps in tiktoken for accuracy.
        return len(text) // 4

    def _all_text(self, request: dict[str, Any]) -> str:
        import json as _json

        parts: list[str] = []
        sys = request.get("system")
        if isinstance(sys, str):
            parts.append(sys)
        elif isinstance(sys, list):
            for b in sys:
                if isinstance(b, dict) and b.get("type") == "text":
                    parts.append(b.get("text", ""))

        for m in request.get("messages", []) or []:
            content = m.get("content", "")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    t = b.get("type")
                    if t == "text":
                        parts.append(b.get("text", ""))
                    elif t == "tool_use":
                        parts.append(b.get("name", ""))
                        parts.append(_json.dumps(b.get("input", {}) or {}))
                    elif t == "tool_result":
                        c = b.get("content", "")
                        if isinstance(c, str):
                            parts.append(c)
                        elif isinstance(c, list):
                            for cb in c:
                                if isinstance(cb, dict) and cb.get("type") == "text":
                                    parts.append(cb.get("text", ""))
        return "\n".join(parts)


def _header(headers: dict[str, str], name: str) -> str | None:
    target = name.lower()
    for k, v in headers.items():
        if k.lower() == target:
            return v
    return None
