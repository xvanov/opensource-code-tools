"""Per-request tier classifier.

Deterministic, signal-based, **no LLM in the routing path**. Classifier reads the parsed
Anthropic request body plus the incoming headers and returns a Verdict pointing at one of the
three tiers. The classifier never makes a network call.

Signal precedence (first-match wins):
    1. TIER_FORCE_TIER env override                 → forced tier
    2. X-Tier override header (dev/debug)           → forced tier
    3. Image content present                        → frontier
    4. Long context (>100k tokens)                  → frontier
    5. First N user messages of a conversation      → frontier (planning bias)
    6. Read-only tool palette + small context       → low
    7. Default                                      → mid

Why no planning-keyword or sensitive-path rule by default
---------------------------------------------------------
A real Claude Code request bundles a ~70K-token cached system prompt that contains the
words "plan", "design", "review", "audit", "auth/", "security/", etc. natively as part
of the agent's standing instructions. Scanning request text for those keywords therefore
matched on EVERY call and dumped the whole router back into frontier — making "router"
indistinguishable from "frontier_only" on real workloads. We replaced it with a conversation-
position rule (param `first_n_user_messages_frontier`, default 3): the first N turns of a
fresh agent session — which is when the agent reads the spec, makes a TodoWrite plan, and
fixes its architecture — go to frontier. Subsequent execution turns go to mid. This gives the
router a real, deterministic edge over pure-OSS without cratering on Claude Code system-prompt
noise. The keyword and path rules are still wired up; they're just disabled by default. Pass
non-empty `planning_keywords=` / `sensitive_paths=` to re-enable for narrow use cases (and
note they only scan user-message content, not the system prompt).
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
        # Disabled by default — the system prompt poisons keyword matching. Pass non-empty
        # tuples to re-enable; they will only scan user-message content (not system prompt).
        sensitive_paths: tuple[str, ...] = (),
        planning_keywords: tuple[str, ...] = (),
        # The first N user messages of a fresh conversation route to frontier (planning
        # bias). Subsequent execution turns route mid by default. N=3 keeps it cheap while
        # still giving Opus the planning + a couple of revision turns.
        first_n_user_messages_frontier: int = 3,
        force_tier: str | None = None,
    ) -> None:
        self._long_context_tokens = long_context_tokens
        self._low_context_tokens = low_context_tokens
        self._sensitive_paths = sensitive_paths
        self._planning_keywords = planning_keywords
        self._first_n_user_messages_frontier = max(0, int(first_n_user_messages_frontier))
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

        # 3 & 4. Sensitive-paths and planning-keyword rules (DISABLED by default — see
        # module docstring). When configured, scan ONLY user-message text to avoid being
        # poisoned by Claude Code's huge static system prompt.
        user_text = self._user_messages_text(request).lower() if (
            self._sensitive_paths or self._planning_keywords
        ) else ""
        signals["user_text_chars"] = len(user_text)
        for frag in self._sensitive_paths:
            if frag in user_text:
                return Verdict(
                    tier="frontier",
                    reason=f"sensitive path fragment: {frag!r}",
                    signals=signals | {"sensitive_path": frag},
                )
        for kw in self._planning_keywords:
            if kw in user_text:
                return Verdict(
                    tier="frontier",
                    reason=f"planning keyword: {kw.strip()!r}",
                    confidence=0.85,
                    signals=signals | {"planning_keyword": kw.strip()},
                )

        # 5. Token-budget gate. Scan whole context (system + messages) for size.
        all_text = self._all_text(request)
        ctx_tokens = self._estimate_tokens(all_text)
        signals["context_tokens"] = ctx_tokens
        if ctx_tokens > self._long_context_tokens:
            return Verdict(
                tier="frontier",
                reason=f"context > {self._long_context_tokens} tokens",
                confidence=0.9,
                signals=signals,
            )

        # 6. Conversation-position rule: first N user messages → frontier. This is the
        # main "smart" signal that gives router a real cost/quality edge over pure-OSS.
        n_user = sum(
            1 for m in (request.get("messages") or []) if m.get("role") == "user"
        )
        signals["n_user_messages"] = n_user
        if self._first_n_user_messages_frontier and n_user <= self._first_n_user_messages_frontier:
            return Verdict(
                tier="frontier",
                reason=f"first {n_user} user message(s) of conversation",
                confidence=0.9,
                signals=signals,
            )

        # 7. Tool palette analysis.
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
        """Concatenate system + messages + tool-call inputs + tool-result text. Used for
        TOTAL CONTEXT SIZE estimation. Don't use this for keyword matching — the system
        prompt is constant Claude-Code noise that poisons every scan."""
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

    def _user_messages_text(self, request: dict[str, Any]) -> str:
        """Concatenate ONLY user-role message text content. Used for keyword/path scans
        when those rules are configured. Excludes system prompt, tool definitions, and
        assistant-side reasoning."""
        parts: list[str] = []
        for m in request.get("messages", []) or []:
            if m.get("role") != "user":
                continue
            content = m.get("content", "")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "text":
                        parts.append(b.get("text", ""))
                    elif b.get("type") == "tool_result":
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
