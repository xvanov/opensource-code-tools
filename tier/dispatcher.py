"""Per-request dispatch: classifier verdict → provider call → Anthropic-format response.

This is the brain of v0.x. It owns:
  * classifier invocation
  * provider selection (Anthropic passthrough vs OpenRouter call)
  * Anthropic ↔ OpenAI request/response translation
  * synthesizing an Anthropic-shaped SSE stream from a buffered OSS response
  * the escalation loop (Phase 3)

Streaming strategy: we always buffer at the OSS provider and synthesize SSE on top. This is
correct (events arrive in valid order) and dramatically simpler than translating provider
chunks live. Cost is responsiveness — the user sees the final tokens all at once. Acceptable
for Phase 1; revisit if it hurts.
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx
from fastapi import Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .adapters.anthropic import AnthropicPassthrough
from .adapters.openrouter import OpenRouterAdapter, OpenRouterError
from .classifier import Classifier, Verdict
from .telemetry import record_call
from .tools.schema_translate import (
    anthropic_request_to_openai,
    openai_response_to_anthropic,
)
from .tools.validate import quality_check_anthropic_message

log = logging.getLogger("tier.dispatcher")


@dataclass
class TierConfig:
    name: str
    provider: str
    model: str
    temperature: float | None = None
    enforce_json_mode: bool = False
    tools_policy: str = "full"  # "full" | "read_only" | "none"


class Dispatcher:
    def __init__(
        self,
        *,
        anthropic: AnthropicPassthrough,
        openrouter: OpenRouterAdapter | None,
        classifier: Classifier,
        tiers: dict[str, TierConfig],
        max_escalations: int = 2,
        same_tier_retries: int = 1,
    ) -> None:
        self.anthropic = anthropic
        self.openrouter = openrouter
        self.classifier = classifier
        self.tiers = tiers
        self.max_escalations = max_escalations
        self.same_tier_retries = same_tier_retries

    async def messages(self, request: Request, body_bytes: bytes) -> Response:
        """Top-level handler for POST /v1/messages."""
        try:
            req_json = json.loads(body_bytes)
        except json.JSONDecodeError:
            log.warning("non-JSON body on /v1/messages; passing through to frontier")
            return await self.anthropic.forward(request, "/v1/messages", body_bytes)

        verdict = self.classifier.classify(req_json, dict(request.headers))
        log.info(
            "classify tier=%s reason=%s conf=%.2f signals=%s",
            verdict.tier,
            verdict.reason,
            verdict.confidence,
            verdict.signals,
        )

        return await self._execute_with_escalation(
            request=request,
            req_json=req_json,
            body_bytes=body_bytes,
            initial_verdict=verdict,
        )

    # ───────────── escalation loop ─────────────

    async def _execute_with_escalation(
        self,
        *,
        request: Request,
        req_json: dict[str, Any],
        body_bytes: bytes,
        initial_verdict: Verdict,
    ) -> Response:
        tier_order = ["low", "mid", "frontier"]
        tier = initial_verdict.tier
        escalations = 0
        is_stream = bool(req_json.get("stream"))

        while True:
            tier_cfg = self.tiers[tier]
            try:
                result = await self._call_tier(
                    tier_cfg=tier_cfg,
                    request=request,
                    req_json=req_json,
                    body_bytes=body_bytes,
                    is_stream=is_stream,
                    escalations=escalations,
                )
            except _RECOVERABLE_ERRORS as exc:
                log.warning("tier=%s call failed: %s", tier, exc)
                if escalations >= self.max_escalations:
                    raise
                tier = _next_tier_up(tier_order, tier)
                escalations += 1
                continue

            # Frontier passthrough returns immediately (no quality gate; we trust the model).
            if isinstance(result, Response):
                return result

            # OSS path returns a buffered Anthropic message dict.
            anthropic_msg, openai_resp = result
            check = quality_check_anthropic_message(anthropic_msg, request_tools=req_json.get("tools"))
            if not check.ok and escalations < self.max_escalations:
                log.info(
                    "tier=%s quality check failed: %s — escalating",
                    tier,
                    check.reason,
                )
                tier = _next_tier_up(tier_order, tier)
                escalations += 1
                continue

            return self._render_response(
                anthropic_msg=anthropic_msg,
                is_stream=is_stream,
                escalations=escalations,
                tier=tier,
                model=tier_cfg.model,
            )

        # Unreachable.

    async def _call_tier(
        self,
        *,
        tier_cfg: TierConfig,
        request: Request,
        req_json: dict[str, Any],
        body_bytes: bytes,
        is_stream: bool,
        escalations: int,
    ) -> Response | tuple[dict[str, Any], dict[str, Any]]:
        """Execute one tier. Returns either a Response (frontier passthrough) or
        ``(anthropic_msg_dict, openai_resp_dict)`` for OSS tiers so the caller can run quality
        gates before deciding whether to render or escalate.
        """
        if tier_cfg.provider == "anthropic":
            with record_call(tier=tier_cfg.name, model=tier_cfg.model) as rec:
                rec.streamed = is_stream
                rec.escalations = escalations
                return await self.anthropic.forward(request, "/v1/messages", body_bytes)

        if tier_cfg.provider == "openrouter":
            if not self.openrouter:
                raise RuntimeError(
                    f"tier '{tier_cfg.name}' is provider=openrouter but OPENROUTER_API_KEY is unset"
                )
            req_for_oss = self._prepare_oss_request(req_json, tier_cfg)
            openai_body = anthropic_request_to_openai(req_for_oss)
            openai_body["model"] = tier_cfg.model
            if tier_cfg.temperature is not None:
                openai_body["temperature"] = tier_cfg.temperature
            with record_call(tier=tier_cfg.name, model=tier_cfg.model) as rec:
                rec.streamed = is_stream
                rec.escalations = escalations
                openai_resp = await self.openrouter.chat(openai_body)
                rec.input_tokens = int(openai_resp.get("usage", {}).get("prompt_tokens", 0) or 0)
                rec.output_tokens = int(
                    openai_resp.get("usage", {}).get("completion_tokens", 0) or 0
                )
            anthropic_msg = openai_response_to_anthropic(openai_resp)
            return anthropic_msg, openai_resp

        raise RuntimeError(f"unknown provider: {tier_cfg.provider}")

    # ───────────── tier-specific request shaping ─────────────

    def _prepare_oss_request(
        self, req_json: dict[str, Any], tier_cfg: TierConfig
    ) -> dict[str, Any]:
        """Apply tier policy to the request before translation.

        Currently:
          * read_only — strip write tools from the tool list. Classifier promotes write-needing
            requests off this tier already, so this is belt-and-suspenders.
          * none — drop the tool list entirely.
        """
        if tier_cfg.tools_policy == "full":
            return req_json
        from .tools.schema_translate import READ_ONLY_TOOLS

        out = dict(req_json)
        if tier_cfg.tools_policy == "none":
            out.pop("tools", None)
            out.pop("tool_choice", None)
            return out
        if tier_cfg.tools_policy == "read_only":
            tools = req_json.get("tools") or []
            filtered = [t for t in tools if t.get("name") in READ_ONLY_TOOLS]
            if filtered:
                out["tools"] = filtered
            else:
                out.pop("tools", None)
                out.pop("tool_choice", None)
            return out
        return out

    # ───────────── response rendering ─────────────

    def _render_response(
        self,
        *,
        anthropic_msg: dict[str, Any],
        is_stream: bool,
        escalations: int,
        tier: str,
        model: str,
    ) -> Response:
        headers = {
            "x-tier": tier,
            "x-tier-model": model,
            "x-tier-escalations": str(escalations),
        }
        if is_stream:
            return StreamingResponse(
                _synthesize_anthropic_sse(anthropic_msg),
                media_type="text/event-stream",
                headers={**headers, "cache-control": "no-cache", "x-accel-buffering": "no"},
            )
        return JSONResponse(content=anthropic_msg, headers=headers)


def _next_tier_up(order: list[str], current: str) -> str:
    try:
        idx = order.index(current)
    except ValueError:
        return "frontier"
    return order[min(idx + 1, len(order) - 1)]


_RECOVERABLE_ERRORS: tuple[type[BaseException], ...] = (
    OpenRouterError,
    httpx.HTTPError,
    asyncio.TimeoutError,
)


# ───────────── Anthropic SSE synthesis ─────────────


async def _synthesize_anthropic_sse(message: dict[str, Any]) -> AsyncIterator[bytes]:
    """Emit an Anthropic-format event stream from a complete buffered message.

    The event sequence matches what Anthropic actually sends: message_start, then per
    content-block start/delta/stop pairs, then a final message_delta with stop_reason and
    message_stop. Tool-use blocks emit their input as a single ``input_json_delta`` (no streaming
    JSON splits).
    """
    skeleton = {
        "id": message.get("id"),
        "type": "message",
        "role": "assistant",
        "model": message.get("model", ""),
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {
            "input_tokens": message.get("usage", {}).get("input_tokens", 0),
            "output_tokens": 0,
        },
    }

    yield _sse("message_start", {"type": "message_start", "message": skeleton})

    for idx, block in enumerate(message.get("content", []) or []):
        btype = block.get("type")
        if btype == "text":
            yield _sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {"type": "text", "text": ""},
                },
            )
            yield _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {"type": "text_delta", "text": block.get("text", "")},
                },
            )
            yield _sse(
                "content_block_stop", {"type": "content_block_stop", "index": idx}
            )
        elif btype == "tool_use":
            yield _sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {
                        "type": "tool_use",
                        "id": block.get("id", ""),
                        "name": block.get("name", ""),
                        "input": {},
                    },
                },
            )
            yield _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": json.dumps(block.get("input", {}) or {}),
                    },
                },
            )
            yield _sse(
                "content_block_stop", {"type": "content_block_stop", "index": idx}
            )

    yield _sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": message.get("stop_reason", "end_turn"),
                "stop_sequence": message.get("stop_sequence"),
            },
            "usage": {
                "output_tokens": message.get("usage", {}).get("output_tokens", 0),
            },
        },
    )
    yield _sse("message_stop", {"type": "message_stop"})


def _sse(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode()


def make_tiers_from_yaml(yaml_obj: dict[str, Any]) -> dict[str, TierConfig]:
    """Build TierConfig dict from the yaml ``tiers:`` block."""
    out: dict[str, TierConfig] = {}
    for name, cfg in (yaml_obj.get("tiers") or {}).items():
        tools = cfg.get("tools", "full")
        if tools == "full":
            policy = "full"
        elif tools in ("read_only", "search_only"):
            policy = "read_only"
        elif tools == "none":
            policy = "none"
        else:
            policy = "full"
        out[name] = TierConfig(
            name=name,
            provider=cfg.get("provider", "anthropic"),
            model=cfg["model"],
            temperature=cfg.get("temperature"),
            enforce_json_mode=bool(cfg.get("enforce_json_mode", False)),
            tools_policy=policy,
        )
    return out
