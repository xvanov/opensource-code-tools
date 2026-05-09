"""Bidirectional Anthropic ↔ OpenAI schema translation.

LiteLLM does not handle this for us at the level of tool-call structure, message-block content
arrays, or system-prompt placement, so we own it. The translator covers the shapes Claude Code
and BMAD actually emit; rare/exotic Anthropic features (vision via base64 sources, prompt-caching
markers, citations, server-tool blocks) are dropped or downgraded so the request still parses on
the OpenAI side. Sensitive cases (e.g. images) are caught earlier by the classifier and kept on
the frontier tier.

Functions:
    anthropic_request_to_openai(req) -> dict
    openai_response_to_anthropic(resp, *, request_id=None) -> dict
"""
from __future__ import annotations

import json
import secrets
from typing import Any

# Tools we expose to OSS tiers. Mirrors `tier/classifier.py` — keep in sync.
READ_ONLY_TOOLS: frozenset[str] = frozenset({"Read", "Grep", "Glob", "WebFetch", "WebSearch"})
WRITE_TOOLS: frozenset[str] = frozenset(
    {"Edit", "Write", "MultiEdit", "Bash", "NotebookEdit", "TodoWrite"}
)

# Anthropic-shaped IDs for tool_use blocks. Anthropic tooling expects "toolu_*"; OSS providers
# return "call_*". We normalize so downstream Anthropic clients/servers don't trip on the format.
_TOOLU_PREFIX = "toolu_"


# ───────────────── Anthropic request → OpenAI request ─────────────────


def anthropic_request_to_openai(req: dict[str, Any]) -> dict[str, Any]:
    """Translate an Anthropic /v1/messages body into an OpenAI Chat Completions body.

    The caller is responsible for setting `model` (we drop the Anthropic model name). Streaming
    is *not* preserved here — the dispatcher decides whether to call the OSS provider in buffered
    mode and synthesize streaming on top, or pass-through stream.
    """
    out: dict[str, Any] = {
        "max_tokens": int(req.get("max_tokens", 1024)),
        "messages": [],
    }

    if "temperature" in req:
        out["temperature"] = req["temperature"]
    if "top_p" in req:
        out["top_p"] = req["top_p"]
    # Anthropic's top_k has no OpenAI equivalent — drop.
    if "stop_sequences" in req:
        out["stop"] = req["stop_sequences"]

    # System prompt → first system message. Anthropic accepts string or list of text blocks.
    sys = req.get("system")
    if sys:
        sys_text = _flatten_system(sys)
        if sys_text:
            out["messages"].append({"role": "system", "content": sys_text})

    for m in req.get("messages", []) or []:
        out["messages"].extend(_translate_message(m))

    if "tools" in req:
        out["tools"] = [_translate_tool_def(t) for t in req["tools"]]

    if "tool_choice" in req:
        out["tool_choice"] = _translate_tool_choice(req["tool_choice"])

    return out


def _flatten_system(sys: Any) -> str:
    if isinstance(sys, str):
        return sys
    if isinstance(sys, list):
        return "\n\n".join(
            b.get("text", "") for b in sys if isinstance(b, dict) and b.get("type") == "text"
        )
    return ""


def _translate_message(m: dict[str, Any]) -> list[dict[str, Any]]:
    role = m.get("role", "user")
    content = m.get("content", "")

    if isinstance(content, str):
        return [{"role": role, "content": content}]

    if not isinstance(content, list):
        return [{"role": role, "content": str(content)}]

    if role == "assistant":
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            t = block.get("type")
            if t == "text":
                text_parts.append(block.get("text", ""))
            elif t == "tool_use":
                tool_calls.append(
                    {
                        "id": block.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": block.get("name", ""),
                            "arguments": json.dumps(block.get("input", {}) or {}),
                        },
                    }
                )
            # thinking, redacted_thinking, server_tool_use → drop on OSS tiers
        msg: dict[str, Any] = {"role": "assistant"}
        msg["content"] = "\n".join(text_parts) if text_parts else None
        if tool_calls:
            msg["tool_calls"] = tool_calls
        return [msg]

    # role == "user" (or anything else with array content)
    out: list[dict[str, Any]] = []
    user_text_parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        t = block.get("type")
        if t == "tool_result":
            tc_content = block.get("content", "")
            if isinstance(tc_content, list):
                tc_content = "\n".join(
                    b.get("text", "")
                    for b in tc_content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
            elif not isinstance(tc_content, str):
                tc_content = json.dumps(tc_content)
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": block.get("tool_use_id", ""),
                    "content": tc_content,
                }
            )
        elif t == "text":
            user_text_parts.append(block.get("text", ""))
        elif t == "image":
            # OSS coder models don't reliably do vision — classifier should have routed to
            # frontier already. If not, leave a placeholder so the model knows context is missing.
            user_text_parts.append("[image dropped — OSS tier does not support vision]")
    if user_text_parts:
        out.append({"role": "user", "content": "\n".join(user_text_parts)})
    return out


def _translate_tool_def(t: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": t.get("name", ""),
            "description": t.get("description", ""),
            "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
        },
    }


def _translate_tool_choice(tc: Any) -> Any:
    if isinstance(tc, str):
        return tc
    if not isinstance(tc, dict):
        return "auto"
    t = tc.get("type")
    if t == "auto":
        return "auto"
    if t == "any":
        return "required"
    if t == "none":
        return "none"
    if t == "tool":
        return {"type": "function", "function": {"name": tc.get("name", "")}}
    return "auto"


# ───────────────── OpenAI response → Anthropic response ─────────────────


def openai_response_to_anthropic(
    resp: dict[str, Any], *, request_id: str | None = None
) -> dict[str, Any]:
    """Translate an OpenAI Chat Completions response into Anthropic /v1/messages format."""
    msg_id = request_id or f"msg_{secrets.token_hex(12)}"
    choices = resp.get("choices") or [{}]
    choice = choices[0]
    message = choice.get("message", {}) or {}
    finish_reason = choice.get("finish_reason", "stop")

    blocks: list[dict[str, Any]] = []

    text = message.get("content")
    if text:
        blocks.append({"type": "text", "text": text})

    for tc in message.get("tool_calls") or []:
        try:
            args = json.loads(tc["function"]["arguments"]) if tc.get("function") else {}
        except (json.JSONDecodeError, KeyError, TypeError):
            args = {}
        tool_id = tc.get("id") or ""
        if not tool_id.startswith(_TOOLU_PREFIX):
            tool_id = f"{_TOOLU_PREFIX}{secrets.token_hex(12)}"
        blocks.append(
            {
                "type": "tool_use",
                "id": tool_id,
                "name": tc.get("function", {}).get("name", ""),
                "input": args,
            }
        )

    stop_reason = _map_finish_reason(finish_reason, has_tool_calls=bool(message.get("tool_calls")))

    usage = resp.get("usage") or {}
    return {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": resp.get("model", ""),
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "output_tokens": int(usage.get("completion_tokens", 0) or 0),
        },
    }


def _map_finish_reason(finish_reason: str, *, has_tool_calls: bool) -> str:
    if has_tool_calls or finish_reason in ("tool_calls", "function_call"):
        return "tool_use"
    return {
        "stop": "end_turn",
        "length": "max_tokens",
        "content_filter": "end_turn",
    }.get(finish_reason or "stop", "end_turn")
