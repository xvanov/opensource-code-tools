"""Anthropic frontier-tier adapter.

In Phase 0 this is a transparent passthrough: requests forwarded to api.anthropic.com (modulo
hop-by-hop headers and auth resolution), including SSE streaming. Phase 1+ keeps the same
interface but the dispatcher may pick a different adapter based on the classifier verdict.

Auth resolution is delegated to ``tier.auth.apply_frontier_auth`` so the adapter can be reused
under all three frontier-auth modes (oauth_local / api_key / relay).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import AsyncIterator

import httpx
from fastapi import Request
from fastapi.responses import Response, StreamingResponse

from ..auth import apply_frontier_auth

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
    """Anthropic API passthrough used by the Phase 0 server."""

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

    async def forward(self, request: Request, path: str, body: bytes) -> Response:
        """Forward an arbitrary request and return either a buffered or streaming response."""
        upstream_headers = apply_frontier_auth(
            _filter_request_headers(dict(request.headers)),
            mode=self._auth_mode,
            credentials_path=self._credentials_path,
            api_key=self._api_key,
        )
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
        async def iterator() -> AsyncIterator[bytes]:
            async with self._client.stream(
                method, path, headers=headers, content=body
            ) as upstream:
                async for chunk in upstream.aiter_raw():
                    if chunk:
                        yield chunk

        return StreamingResponse(
            iterator(),
            media_type="text/event-stream",
            headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
        )
