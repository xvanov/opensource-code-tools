"""Anthropic frontier-tier adapter.

In Phase 0 this is a transparent passthrough: requests forwarded byte-for-byte (modulo the Host
header) to api.anthropic.com, including SSE streaming. Phase 1+ keeps the same interface but the
dispatcher may pick a different adapter based on the classifier verdict.
"""
from __future__ import annotations

import logging
from typing import AsyncIterator

import httpx
from fastapi import Request
from fastapi.responses import Response, StreamingResponse

log = logging.getLogger("tier.adapters.anthropic")

# Headers that must NOT be forwarded upstream — they'd corrupt the request.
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
    "accept-encoding",  # let httpx decide
}

# Response headers we strip before relaying to the client.
_STRIP_RESPONSE_HEADERS = {
    "content-encoding",
    "transfer-encoding",
    "connection",
    "keep-alive",
}


def _filter_request_headers(headers: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in _HOP_BY_HOP}


def _filter_response_headers(headers: httpx.Headers) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in _STRIP_RESPONSE_HEADERS}


class AnthropicPassthrough:
    """Minimal Anthropic API passthrough used by the Phase 0 server."""

    def __init__(self, base_url: str = "https://api.anthropic.com", timeout: float = 600.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(timeout, connect=10.0),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def forward(self, request: Request, path: str, body: bytes) -> Response:
        """Forward an arbitrary request and return either a buffered or streaming response."""
        upstream_headers = _filter_request_headers(dict(request.headers))
        is_stream = b'"stream":true' in body or b'"stream": true' in body

        if is_stream:
            return await self._forward_stream(request.method, path, upstream_headers, body)
        return await self._forward_buffered(request.method, path, upstream_headers, body)

    async def _forward_buffered(
        self, method: str, path: str, headers: dict[str, str], body: bytes
    ) -> Response:
        upstream = await self._client.request(method, path, headers=headers, content=body)
        return Response(
            content=upstream.content,
            status_code=upstream.status_code,
            headers=_filter_response_headers(upstream.headers),
            media_type=upstream.headers.get("content-type"),
        )

    async def _forward_stream(
        self, method: str, path: str, headers: dict[str, str], body: bytes
    ) -> StreamingResponse:
        # We open the stream lazily inside the iterator so the connection lifetime is bound to the
        # response body iteration, not this function's scope.
        async def iterator() -> AsyncIterator[bytes]:
            async with self._client.stream(
                method, path, headers=headers, content=body
            ) as upstream:
                # Surface upstream errors to the client by reading the body if non-2xx; FastAPI
                # has already started a 200 OK by the time we get here, so we relay regardless and
                # let the SSE error event do the talking.
                async for chunk in upstream.aiter_raw():
                    if chunk:
                        yield chunk

        # Probe a HEAD-like request? No — Anthropic only supports POST. Use a sensible default.
        return StreamingResponse(
            iterator(),
            media_type="text/event-stream",
            headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
        )
