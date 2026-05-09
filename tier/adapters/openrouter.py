"""OpenRouter (and OpenAI-compatible) adapter.

OpenRouter speaks OpenAI Chat Completions. We use direct httpx instead of the litellm SDK so the
hot path is one library call and we can debug raw payloads. LiteLLM stays available for
multi-provider expansion if/when the routing config grows beyond OpenRouter.
"""
from __future__ import annotations

import logging
from typing import Any

import httpx

from .. import __version__

log = logging.getLogger("tier.adapters.openrouter")


class OpenRouterError(RuntimeError):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"OpenRouter HTTP {status}: {body[:500]}")
        self.status = status
        self.body = body


class OpenRouterAdapter:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        timeout: float = 600.0,
        app_url: str = "https://github.com/innergy/tier",
        app_title: str = "tier",
    ) -> None:
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is required for the OpenRouter adapter")
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=10.0))
        self._extra_headers = {
            # OpenRouter rankings — harmless if absent, helpful if present.
            "HTTP-Referer": app_url,
            "X-Title": app_title,
            "User-Agent": f"tier/{__version__}",
        }

    async def aclose(self) -> None:
        await self._client.aclose()

    async def chat(self, body: dict[str, Any]) -> dict[str, Any]:
        """Buffered Chat Completions call. Forces ``stream=False`` regardless of input."""
        # We always run buffered at the OpenRouter side; streaming is synthesized by the
        # dispatcher from the buffered Anthropic message. Simpler and correct.
        send = {**body, "stream": False}
        # Filter OpenRouter to providers that actually support every parameter in the request.
        # Without this, OpenRouter happily routes a tools-bearing request to a cheap provider
        # that ignores tool calling, and you get "no endpoints support tool use" 404s.
        if send.get("tools") or send.get("response_format"):
            provider = dict(send.get("provider") or {})
            provider.setdefault("require_parameters", True)
            send["provider"] = provider
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            **self._extra_headers,
        }
        resp = await self._client.post(
            f"{self._base_url}/chat/completions", headers=headers, json=send
        )
        if resp.status_code >= 400:
            log.warning(
                "openrouter error model=%s status=%s body=%s",
                send.get("model"),
                resp.status_code,
                resp.text[:300],
            )
            raise OpenRouterError(resp.status_code, resp.text)
        return resp.json()
