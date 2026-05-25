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

from .adapters.anthropic import AnthropicPassthrough, filter_response_headers
from .adapters.azure_foundry import AzureFoundryAdapter, AzureFoundryError
from .adapters.openrouter import OpenRouterAdapter, OpenRouterError
from .classifier import Classifier, Verdict
from .sse import UsageTap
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
    # Per-tier max output token cap. When set, the dispatcher overrides the client's
    # `max_tokens` so the OSS model has room for long Writes. Claude Code defaults to
    # ~8192, which truncates multi-thousand-line file writes mid-JSON and produces
    # the malformed-empty-Write loop seen in the 20260512 bake-off.
    max_output_tokens: int | None = None
    # For reasoning models (e.g. Kimi-K2.6 on Foundry). Without this, the model burns
    # the entire max_tokens budget on hidden `reasoning_content` and returns empty
    # visible output. "low" caps thinking at ~50-200 tokens which is plenty for an
    # agentic-loop call. Pass-through to the provider; ignored by non-reasoning models.
    reasoning_effort: str | None = None  # "low" | "medium" | "high"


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
        azure_foundry: "AzureFoundryAdapter | None" = None,
    ) -> None:
        self.anthropic = anthropic
        self.openrouter = openrouter
        self.azure_foundry = azure_foundry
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

        # Per-request escalation cap override. ``X-Tier-Max-Escalations: 0`` pins the call to
        # the initial tier — the bake-off uses this to lock its pure_oss / mid_only / low_only
        # regimes against fallbacks that would otherwise mask weak-tier failures.
        max_escalations = self.max_escalations
        override = _header(request.headers, "x-tier-max-escalations")
        if override is not None:
            try:
                max_escalations = max(0, int(override))
            except ValueError:
                pass

        return await self._execute_with_escalation(
            request=request,
            req_json=req_json,
            body_bytes=body_bytes,
            initial_verdict=verdict,
            max_escalations=max_escalations,
        )

    # ───────────── escalation loop ─────────────

    async def _execute_with_escalation(
        self,
        *,
        request: Request,
        req_json: dict[str, Any],
        body_bytes: bytes,
        initial_verdict: Verdict,
        max_escalations: int | None = None,
    ) -> Response:
        tier_order = ["low", "mid", "frontier"]
        tier = initial_verdict.tier
        escalations = 0
        cap = self.max_escalations if max_escalations is None else max_escalations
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
                if escalations >= cap:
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
            if not check.ok and escalations < cap:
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
            return await self._call_frontier(
                tier_cfg=tier_cfg,
                request=request,
                body_bytes=body_bytes,
                is_stream=is_stream,
                escalations=escalations,
            )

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
                # Capture the OpenRouter generation id and provider so `tier reconcile`
                # can later fetch the authoritative billed cost via /api/v1/generation/{id}.
                if openai_resp.get("id"):
                    rec.extra["openrouter_id"] = openai_resp["id"]
                if openai_resp.get("provider"):
                    rec.extra["openrouter_provider"] = openai_resp["provider"]
                if openai_resp.get("model"):
                    rec.extra["upstream_model"] = openai_resp["model"]
            anthropic_msg = openai_response_to_anthropic(openai_resp)
            return anthropic_msg, openai_resp

        if tier_cfg.provider == "azure_foundry":
            if not self.azure_foundry:
                raise RuntimeError(
                    f"tier '{tier_cfg.name}' is provider=azure_foundry but "
                    f"AZURE_FOUNDRY_ENDPOINT / AZURE_FOUNDRY_API_KEY is unset"
                )
            req_for_oss = self._prepare_oss_request(req_json, tier_cfg)
            openai_body = anthropic_request_to_openai(req_for_oss)
            openai_body["model"] = tier_cfg.model
            if tier_cfg.temperature is not None:
                openai_body["temperature"] = tier_cfg.temperature
            if tier_cfg.reasoning_effort:
                openai_body["reasoning_effort"] = tier_cfg.reasoning_effort
            with record_call(tier=tier_cfg.name, model=tier_cfg.model) as rec:
                rec.streamed = is_stream
                rec.escalations = escalations
                openai_resp = await self.azure_foundry.chat(openai_body)
                usage = openai_resp.get("usage", {}) or {}
                rec.input_tokens = int(usage.get("prompt_tokens", 0) or 0)
                rec.output_tokens = int(usage.get("completion_tokens", 0) or 0)
                # Azure's prompt_tokens_details.cached_tokens captures Foundry's
                # automatic prompt-prefix caching (free on hit, billed-on-miss).
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                if cached:
                    rec.extra["azure_cached_tokens"] = int(cached or 0)
                if openai_resp.get("id"):
                    rec.extra["azure_response_id"] = openai_resp["id"]
                if openai_resp.get("model"):
                    rec.extra["upstream_model"] = openai_resp["model"]
            anthropic_msg = openai_response_to_anthropic(openai_resp)
            return anthropic_msg, openai_resp

        raise RuntimeError(f"unknown provider: {tier_cfg.provider}")

    async def _call_frontier(
        self,
        *,
        tier_cfg: TierConfig,
        request: Request,
        body_bytes: bytes,
        is_stream: bool,
        escalations: int,
    ) -> Response:
        """Frontier passthrough that *also* taps tokens out of the response for telemetry.

        For buffered responses we parse the JSON body before constructing the FastAPI response.
        For streaming responses we feed each chunk through an SSE parser that updates the
        usage tap as ``message_start`` and ``message_delta`` events arrive — telemetry is
        eventually consistent (final tokens land when the stream finishes), the client still
        sees bytes in real time.
        """
        rec_cm = record_call(tier=tier_cfg.name, model=tier_cfg.model)
        rec = rec_cm.__enter__()
        rec.streamed = is_stream
        rec.escalations = escalations

        try:
            if is_stream:
                tap = UsageTap()

                def _on_event(ev):
                    tap.update(ev)
                    rec.input_tokens = tap.input_tokens
                    rec.output_tokens = tap.output_tokens

                def _on_headers(hdrs):
                    _capture_anthropic_ratelimit(hdrs, rec)

                response = await self.anthropic.forward_stream(
                    request,
                    "/v1/messages",
                    body_bytes,
                    on_event=_on_event,
                    on_headers=_on_headers,
                )
                # Wrap the StreamingResponse iterator so we close the record after the stream
                # finishes — only then do we have final token counts.
                original = response.body_iterator

                async def closing_iter():
                    try:
                        async for chunk in original:
                            yield chunk
                    finally:
                        rec_cm.__exit__(None, None, None)

                response.body_iterator = closing_iter()
                # Add tier observability headers.
                response.headers["x-tier"] = tier_cfg.name
                response.headers["x-tier-model"] = tier_cfg.model
                response.headers["x-tier-escalations"] = str(escalations)
                return response

            body_bytes_resp, status, upstream_headers = await self.anthropic.forward_buffered(
                request, "/v1/messages", body_bytes
            )
            try:
                payload = json.loads(body_bytes_resp)
                usage = payload.get("usage", {}) or {}
                rec.input_tokens = int(usage.get("input_tokens", 0) or 0)
                rec.output_tokens = int(usage.get("output_tokens", 0) or 0)
                # Capture cache token counts too — they affect subscription budget consumption.
                rec.extra["cache_creation_input_tokens"] = int(
                    usage.get("cache_creation_input_tokens", 0) or 0
                )
                rec.extra["cache_read_input_tokens"] = int(
                    usage.get("cache_read_input_tokens", 0) or 0
                )
                if payload.get("model"):
                    rec.extra["upstream_model"] = payload["model"]
            except (json.JSONDecodeError, ValueError, TypeError):
                pass
            _capture_anthropic_ratelimit(upstream_headers, rec)
            rec_cm.__exit__(None, None, None)

            headers = filter_response_headers(upstream_headers)
            headers["x-tier"] = tier_cfg.name
            headers["x-tier-model"] = tier_cfg.model
            headers["x-tier-escalations"] = str(escalations)
            return Response(
                content=body_bytes_resp,
                status_code=status,
                headers=headers,
                media_type=upstream_headers.get("content-type"),
            )
        except Exception:
            rec_cm.__exit__(*_sys_exc_info())
            raise

    # ───────────── tier-specific request shaping ─────────────

    def _prepare_oss_request(
        self, req_json: dict[str, Any], tier_cfg: TierConfig
    ) -> dict[str, Any]:
        """Apply tier policy to the request before translation.

        Currently:
          * max_output_tokens — bump the client's `max_tokens` up to the tier's cap so
            multi-thousand-line file Writes don't get truncated mid-JSON. Claude Code
            sends max_tokens=8192 by default which breaks Qwen/DeepSeek long-Write.
          * read_only — strip write tools from the tool list. Classifier promotes
            write-needing requests off this tier already; belt-and-suspenders.
          * none — drop the tool list entirely.
        """
        out = dict(req_json)

        if tier_cfg.max_output_tokens is not None:
            client_cap = int(req_json.get("max_tokens") or 0)
            if client_cap < tier_cfg.max_output_tokens:
                out["max_tokens"] = tier_cfg.max_output_tokens

        if tier_cfg.tools_policy == "full":
            return out
        from .tools.schema_translate import READ_ONLY_TOOLS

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


_ANTHROPIC_RATELIMIT_HEADERS = (
    "anthropic-ratelimit-unified-status",
    "anthropic-ratelimit-unified-5h-status",
    "anthropic-ratelimit-unified-5h-utilization",
    "anthropic-ratelimit-unified-5h-reset",
    "anthropic-ratelimit-unified-7d-status",
    "anthropic-ratelimit-unified-7d-utilization",
    "anthropic-ratelimit-unified-7d-reset",
    "anthropic-ratelimit-unified-overage-status",
    "anthropic-ratelimit-unified-overage-utilization",
    "anthropic-ratelimit-unified-overage-reset",
    "anthropic-ratelimit-unified-overage-surpassed-threshold",
    "anthropic-ratelimit-unified-fallback-percentage",
    "anthropic-ratelimit-unified-representative-claim",
    "anthropic-ratelimit-unified-reset",
    "anthropic-organization-id",
)


def _capture_anthropic_ratelimit(headers, rec) -> None:
    """Stash relevant rate-limit headers on the CallRecord so subscription_rate can analyze."""
    if not headers:
        return
    # Headers may be httpx.Headers (case-insensitive) or a plain dict; normalize lookup.
    lookup = {}
    items = headers.items() if hasattr(headers, "items") else headers
    for k, v in items:
        lookup[k.lower()] = v
    captured = {}
    for name in _ANTHROPIC_RATELIMIT_HEADERS:
        v = lookup.get(name)
        if v is not None:
            # Numeric utilization fields → float; reset epoch fields → int; status → str.
            if name.endswith("-utilization") or name.endswith("-fallback-percentage") or name.endswith("-surpassed-threshold"):
                try:
                    captured[name] = float(v)
                except (ValueError, TypeError):
                    captured[name] = v
            elif name.endswith("-reset"):
                try:
                    captured[name] = int(v)
                except (ValueError, TypeError):
                    captured[name] = v
            else:
                captured[name] = v
    if captured:
        rec.extra["anthropic_ratelimit"] = captured


def _next_tier_up(order: list[str], current: str) -> str:
    try:
        idx = order.index(current)
    except ValueError:
        return "frontier"
    return order[min(idx + 1, len(order) - 1)]


def _header(headers, name: str) -> str | None:
    """Case-insensitive header lookup against either a dict or Starlette Headers object."""
    target = name.lower()
    items = headers.items() if hasattr(headers, "items") else headers
    for k, v in items:
        if k.lower() == target:
            return v
    return None


def _sys_exc_info():
    import sys

    return sys.exc_info()


_RECOVERABLE_ERRORS: tuple[type[BaseException], ...] = (
    OpenRouterError,
    AzureFoundryError,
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
            max_output_tokens=cfg.get("max_output_tokens"),
            reasoning_effort=cfg.get("reasoning_effort"),
        )
    return out
