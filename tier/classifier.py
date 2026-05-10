"""Per-request tier classifier.

Deterministic, signal-based, **no LLM in the routing path**. Classifier reads the parsed
Anthropic request body plus the incoming headers and returns a Verdict pointing at one of the
three tiers. The classifier never makes a network call.

Signal precedence (first-match wins):
    1. TIER_FORCE_TIER env override                 → forced tier
    2. X-Tier override header (dev/debug)           → forced tier
    3. Image content present                        → frontier
    4. **STUCK detection** (v0.11)                  → frontier  ← see below
    5. Long context (>100k tokens)                  → frontier
    6. First N user messages of a conversation      → frontier (planning bias)
    7. Read-only tool palette + small context       → low
    8. Default                                      → mid

Stuck detection (v0.11)
-----------------------
The classifier scans the conversation history (request.messages) for patterns indicating the
agent is stuck or in a deep-thinking moment that warrants frontier-grade reasoning. Any one
firing routes the next response to frontier instead of mid:

  * **Same tool call repeated N=5+ times in a row.** This is the canonical OSS-loop failure
    we observed in the v0.10 router run (Qwen ran the same Bash grep against Venmo.html 421
    times). The classifier sees the loop in the conversation history and escalates the
    NEXT response to Opus, which can read the loop history and pivot.

  * **Tool-error rate ≥ 70% over last 5 tool_results.** When most recent tool calls returned
    `is_error: true`, the agent isn't making progress — give Opus the next turn to recover.

  * **Deep thinking turn.** Last assistant turn produced ≥ 4000 characters of text and ZERO
    tool calls — pure reasoning. Reasoning quality matters most here; route the follow-up
    to Opus so the next move benefits from Opus's judgment.

  * **No file writes in the last 8 assistant turns.** The agent has been thinking / reading /
    bashing without producing any actual code. Likely stuck or going in circles. Bump up.

Why no planning-keyword or sensitive-path rule by default
---------------------------------------------------------
A real Claude Code request bundles a ~70K-token cached system prompt that contains the
words "plan", "design", "review", "audit", "auth/", "security/", etc. natively as part
of the agent's standing instructions. Scanning request text for those keywords therefore
matched on EVERY call and dumped the whole router back into frontier. Replaced with the
first-N-user-messages and stuck-detection rules above.
"""
from __future__ import annotations

import json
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


@dataclass(frozen=True)
class StuckDetectorConfig:
    """Tunable thresholds for the stuck-pattern signals. Set any value to None or 0 to
    disable that specific signal."""
    same_tool_call_streak: int = 5
    tool_error_window: int = 5
    tool_error_threshold: float = 0.7  # 0.7 ⇒ ≥70% errored in the window
    deep_thinking_chars: int = 4000  # asst-text length threshold for "deep thinking"
    no_progress_turns: int = 8  # how many recent asst turns to inspect for write-tool absence

    @classmethod
    def disabled(cls) -> "StuckDetectorConfig":
        return cls(
            same_tool_call_streak=0,
            tool_error_window=0,
            deep_thinking_chars=0,
            no_progress_turns=0,
        )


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
        # Stuck-detection thresholds. See StuckDetectorConfig.
        stuck: StuckDetectorConfig | None = None,
        force_tier: str | None = None,
    ) -> None:
        self._long_context_tokens = long_context_tokens
        self._low_context_tokens = low_context_tokens
        self._sensitive_paths = sensitive_paths
        self._planning_keywords = planning_keywords
        self._first_n_user_messages_frontier = max(0, int(first_n_user_messages_frontier))
        self._stuck = stuck or StuckDetectorConfig()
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

        # 2.5. Stuck-pattern detection. This is the highest-leverage rule — when the OSS
        # path gets into a tool-call loop or stops producing artifacts, the next request
        # gets routed to frontier so Opus can pivot. Signals catch loops, tool-error
        # streaks, deep-thinking turns, and no-progress streaks.
        stuck_reason = self._detect_stuck(request)
        if stuck_reason:
            return Verdict(
                tier="frontier",
                reason=f"escalating from stuck pattern: {stuck_reason}",
                confidence=0.95,
                signals=signals | {"stuck_reason": stuck_reason},
            )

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

    # ───────────── stuck detection ─────────────

    def _detect_stuck(self, request: dict[str, Any]) -> str | None:
        """Inspect conversation history for patterns indicating the agent is stuck or in
        a deep-thinking moment. Returns a short reason string (for Verdict.reason) or
        None if nothing fires.

        Cheap O(N) walk over the request's messages. We only look at the tail.
        """
        msgs = request.get("messages") or []
        if not msgs:
            return None

        # ── Signal 1: same tool call repeated N times in a row (the v0.10 Venmo loop) ──
        if self._stuck.same_tool_call_streak > 0:
            asst_calls: list[tuple[str, str] | None] = []
            for m in msgs:
                if m.get("role") != "assistant":
                    continue
                content = m.get("content")
                if not isinstance(content, list):
                    asst_calls.append(None)
                    continue
                tcs = [
                    b for b in content
                    if isinstance(b, dict) and b.get("type") == "tool_use"
                ]
                if len(tcs) == 1:
                    tc = tcs[0]
                    asst_calls.append((
                        str(tc.get("name", "")),
                        json.dumps(tc.get("input") or {}, sort_keys=True),
                    ))
                else:
                    asst_calls.append(None)  # any non-singleton-tool turn breaks the streak
            n = self._stuck.same_tool_call_streak
            if len(asst_calls) >= n:
                tail = asst_calls[-n:]
                if all(c is not None for c in tail) and all(c == tail[0] for c in tail):
                    name = tail[0][0]
                    return f"same tool call ({name}) repeated {n}× in a row"

        # ── Signal 2: high tool-error rate in the recent window ──
        if self._stuck.tool_error_window > 0:
            recent_results = []
            for m in msgs:
                if m.get("role") != "user":
                    continue
                content = m.get("content")
                if isinstance(content, list):
                    for b in content:
                        if isinstance(b, dict) and b.get("type") == "tool_result":
                            recent_results.append(bool(b.get("is_error")))
            window = self._stuck.tool_error_window
            if len(recent_results) >= window:
                tail = recent_results[-window:]
                err_rate = sum(tail) / len(tail)
                if err_rate >= self._stuck.tool_error_threshold:
                    return (
                        f"high tool-error rate "
                        f"({sum(tail)}/{window} = {err_rate:.0%}) in recent calls"
                    )

        # ── Signal 3: deep-thinking turn (long text, no tool calls) ──
        if self._stuck.deep_thinking_chars > 0:
            for m in reversed(msgs):
                if m.get("role") != "assistant":
                    continue
                content = m.get("content")
                if not isinstance(content, list):
                    break
                text_chars = sum(
                    len(b.get("text", ""))
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
                has_tools = any(
                    isinstance(b, dict) and b.get("type") == "tool_use"
                    for b in content
                )
                if not has_tools and text_chars >= self._stuck.deep_thinking_chars:
                    return (
                        f"deep-thinking turn "
                        f"({text_chars} chars text, no tool calls)"
                    )
                break  # only inspect the most recent assistant turn

        # ── Signal 4: no file-writes in last K assistant turns (no progress) ──
        if self._stuck.no_progress_turns > 0:
            write_tools = {"Write", "Edit", "MultiEdit", "NotebookEdit"}
            seen_asst = 0
            saw_write = False
            for m in reversed(msgs):
                if m.get("role") != "assistant":
                    continue
                seen_asst += 1
                content = m.get("content")
                if isinstance(content, list):
                    for b in content:
                        if (
                            isinstance(b, dict)
                            and b.get("type") == "tool_use"
                            and b.get("name") in write_tools
                        ):
                            saw_write = True
                            break
                if saw_write or seen_asst >= self._stuck.no_progress_turns:
                    break
            if seen_asst >= self._stuck.no_progress_turns and not saw_write:
                return f"no file writes in last {seen_asst} assistant turns"

        return None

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
