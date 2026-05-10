"""Anthropic frontier-tier adapter.

The forward path is split in two so the dispatcher can tap usage info for telemetry without
losing streaming responsiveness:

  * ``forward_buffered`` — for non-streaming requests; returns ``(body_bytes, status, headers)``
    so the dispatcher can parse ``usage.input_tokens`` / ``usage.output_tokens`` out of the JSON
    body before constructing the FastAPI response.

  * ``forward_stream`` — for streaming requests; relays SSE bytes to the client and *also*
    feeds them to a ``UsageTap`` so we record tokens as ``message_start`` and ``message_delta``
    events fly past. No buffering of the full response — the client still sees tokens in real
    time.

Auth resolution (oauth_local / api_key / relay) is delegated to ``tier.auth``.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import AsyncIterator, Callable

import httpx
from fastapi import Request
from fastapi.responses import StreamingResponse

from ..auth import apply_frontier_auth
from ..sse import SSEEvent, SSETapParser

log = logging.getLogger("tier.adapters.anthropic")

_HOP_BY_HOP = {
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "upgrade",
    "accept-encoding",
}
_STRIP_RESPONSE_HEADERS = {
    "content-encoding",
    "transfer-encoding",
    "connection",
    "keep-alive",
}


def _filter_request_headers(headers: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in _HOP_BY_HOP}


def filter_response_headers(headers: httpx.Headers | dict[str, str]) -> dict[str, str]:
    items = headers.items() if hasattr(headers, "items") else headers
    return {k: v for k, v in items if k.lower() not in _STRIP_RESPONSE_HEADERS}


def is_streaming_body(body: bytes) -> bool:
    return b'"stream":true' in body or b'"stream": true' in body


class AnthropicPassthrough:
    def __init__(
        self,
        *,
        base_url: str = "https://api.anthropic.com",
        timeout: float = 600.0,
        auth_mode: str = "oauth_local",
        credentials_path: Path | None = None,
        api_key: str | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(timeout, connect=10.0),
        )
        self._auth_mode = auth_mode
        self._credentials_path = credentials_path or Path.home() / ".claude" / ".credentials.json"
        self._api_key = api_key

    async def aclose(self) -> None:
        await self._client.aclose()

    def _resolve_headers(self, request: Request) -> dict[str, str]:
        return apply_frontier_auth(
            _filter_request_headers(dict(request.headers)),
            mode=self._auth_mode,
            credentials_path=self._credentials_path,
            api_key=self._api_key,
        )

    async def forward_buffered(
        self, request: Request, path: str, body: bytes
    ) -> tuple[bytes, int, dict[str, str]]:
        headers = self._resolve_headers(request)
        upstream = await self._client.request(request.method, path, headers=headers, content=body)
        return upstream.content, upstream.status_code, dict(upstream.headers)

    async def forward_stream(
        self,
        request: Request,
        path: str,
        body: bytes,
        *,
        on_event: Callable[[SSEEvent], None] | None = None,
        on_headers: Callable[[dict[str, str]], None] | None = None,
    ) -> StreamingResponse:
        headers = self._resolve_headers(request)

        async def iterator() -> AsyncIterator[bytes]:
            parser = SSETapParser() if on_event else None
            async with self._client.stream(
                request.method, path, headers=headers, content=body
            ) as upstream:
                if on_headers is not None:
                    try:
                        on_headers(dict(upstream.headers))
                    except Exception:
                        log.exception("on_headers callback raised — ignoring")
                async for chunk in upstream.aiter_raw():
                    if not chunk:
                        continue
                    if parser is not None:
                        for ev in parser.feed(chunk):
                            try:
                                on_event(ev)  # type: ignore[misc]
                            except Exception:  # noqa: BLE001 — telemetry must not break streaming
                                log.exception("on_event callback raised — ignoring")
                    yield chunk

        return StreamingResponse(
            iterator(),
            media_type="text/event-stream",
            headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
        )

    async def forward(self, request: Request, path: str, body: bytes):
        """Convenience method preserved for endpoints that don't need telemetry tapping
        (e.g. /v1/messages/count_tokens, /v1/* catch-all)."""
        from fastapi.responses import Response

        if is_streaming_body(body):
            return await self.forward_stream(request, path, body)
        body_bytes, status, headers = await self.forward_buffered(request, path, body)
        return Response(
            content=body_bytes,
            status_code=status,
            headers=filter_response_headers(headers),
            media_type=headers.get("content-type"),
        )
