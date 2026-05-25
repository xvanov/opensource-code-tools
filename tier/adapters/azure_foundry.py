"""Azure AI Foundry (Model Inference API) adapter.

Foundry exposes an OpenAI-Chat-Completions-compatible endpoint at
``<endpoint>/chat/completions?api-version=<version>`` with ``api-key`` header auth.
The body is the same as OpenAI Chat Completions; ``model`` carries the deployment
name. Reasoning models (e.g. Kimi-K2.6) populate ``message.reasoning_content``;
we don't pass that through — the existing schema_translate path reads only
``content`` and ``tool_calls``, which is exactly the visible output we want.

The wallet model differs from OpenRouter: Azure bills *actual* token usage on a
PAYG contract, not pre-authorized max-cost. So a high `max_tokens` won't block
the request the way OpenRouter does at the credit edge.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

import httpx

from .. import __version__

# Foundry deepseek-v4-flash returns `usage: null` (Foundry quirk). We estimate
# locally with tiktoken so cost telemetry/budget tracking still works.
try:
    import tiktoken

    _ENCODER = tiktoken.get_encoding("cl100k_base")

    def _count_tokens(text: str) -> int:
        return len(_ENCODER.encode(text, disallowed_special=()))

except ImportError:  # pragma: no cover

    def _count_tokens(text: str) -> int:
        return max(1, len(text) // 4)  # crude fallback


def _estimate_request_tokens(body: dict[str, Any]) -> int:
    """Approximate prompt_tokens for an OpenAI Chat Completions body."""
    total = 0
    for m in body.get("messages") or []:
        c = m.get("content", "")
        if isinstance(c, str):
            total += _count_tokens(c)
        elif isinstance(c, list):
            for block in c:
                if isinstance(block, dict):
                    if isinstance(block.get("text"), str):
                        total += _count_tokens(block["text"])
                    elif "content" in block:
                        total += _count_tokens(str(block.get("content", "")))
        for tc in m.get("tool_calls") or []:
            args = tc.get("function", {}).get("arguments", "")
            total += _count_tokens(str(args))
    for t in body.get("tools") or []:
        total += _count_tokens(json.dumps(t.get("function") or t))
    return total + 6  # fixed per-call overhead


def _estimate_response_tokens(message: dict[str, Any]) -> int:
    """Approximate completion_tokens from the assistant message."""
    total = 0
    c = message.get("content")
    if isinstance(c, str):
        total += _count_tokens(c)
    for tc in message.get("tool_calls") or []:
        total += _count_tokens(str(tc.get("function", {}).get("name", "")))
        total += _count_tokens(str(tc.get("function", {}).get("arguments", "")))
    return total

log = logging.getLogger("tier.adapters.azure_foundry")

# Retry policy for 429 (rate limit) and transient 5xx. Honors Retry-After if present,
# otherwise uses an exponential schedule. Capped so a stuck-throttle eventually surfaces
# as an error rather than hanging the request indefinitely.
_RETRY_STATUSES = {429, 500, 502, 503, 504}
_RETRY_SCHEDULE_S = (5, 15, 30, 60)  # default sleep if Retry-After missing
_RETRY_AFTER_CAP_S = 90  # never honor a Retry-After longer than this

# Proactive client-side pacing. The binding constraint for agentic workloads is TPM:
# at ~30K input tokens per Claude Code call, sustainable rate is roughly TPM/30K RPM.
# Tuned for the current Foundry deepseek-v4-flash quota (400K TPM → ~13 RPM → ~4.5s
# minimum gap; we use 5.0s for headroom). Previously 18s at 100K TPM, 0.8s at 50K RPM
# (the latter blew up with 429 storms — see 20260514 commit history). If you bump
# the quota again, recompute: target_gap ≈ 1.2 × 30_000 × 60 / TPM_quota.
_MIN_REQUEST_GAP_S = 5.0


class AzureFoundryError(RuntimeError):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"AzureFoundry HTTP {status}: {body[:500]}")
        self.status = status
        self.body = body


class AzureFoundryAdapter:
    def __init__(
        self,
        *,
        endpoint: str,
        api_key: str,
        api_version: str = "2024-05-01-preview",
        timeout: float = 600.0,
    ) -> None:
        if not endpoint:
            raise ValueError("AZURE_FOUNDRY_ENDPOINT is required")
        if not api_key:
            raise ValueError("AZURE_FOUNDRY_API_KEY is required")
        self._endpoint = endpoint.rstrip("/")
        self._api_key = api_key
        self._api_version = api_version
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=10.0))
        self._headers = {
            "Content-Type": "application/json",
            "api-key": api_key,
            "User-Agent": f"tier/{__version__}",
        }
        # Proactive RPM pacing — every chat() reserves the next slot to ensure we
        # stay under the deployment's request-per-minute cap. See _MIN_REQUEST_GAP_S.
        self._pacer_lock = asyncio.Lock()
        self._next_call_at = 0.0  # time.monotonic() target for the next request

    async def _pace(self) -> None:
        """Sleep until the next allowed request slot, then advance the slot."""
        async with self._pacer_lock:
            now = time.monotonic()
            sleep_for = self._next_call_at - now
            if sleep_for > 0:
                await asyncio.sleep(sleep_for)
                now = time.monotonic()
            self._next_call_at = max(now, self._next_call_at) + _MIN_REQUEST_GAP_S

    async def aclose(self) -> None:
        await self._client.aclose()

    async def chat(self, body: dict[str, Any]) -> dict[str, Any]:
        """Buffered Chat Completions call. Always non-streaming; dispatcher synthesizes SSE.

        Retries automatically on 429 (TPM/RPM throttle) and transient 5xx. Honors the
        Retry-After header (capped) or falls back to an exponential schedule. After all
        retries are exhausted, the final error is raised as AzureFoundryError just like
        a non-retryable failure — the dispatcher's recoverable-error path handles it.
        """
        send = {k: v for k, v in body.items() if k != "stream"}
        send["stream"] = False
        url = f"{self._endpoint}/chat/completions?api-version={self._api_version}"

        last_status = 0
        last_body = ""
        for attempt in range(len(_RETRY_SCHEDULE_S) + 1):
            await self._pace()  # respect RPM cap; also rate-limits retry storms
            resp = await self._client.post(url, headers=self._headers, json=send)
            if resp.status_code < 400:
                data = resp.json()
                # Foundry returns usage=null for deepseek-v4-flash. Fill it in so
                # downstream telemetry + pricing work. Tokenization is approximate
                # (cl100k_base) — fine for $ tracking, not for billing reconciliation.
                if not data.get("usage"):
                    msg = (data.get("choices") or [{}])[0].get("message") or {}
                    in_tok = _estimate_request_tokens(send)
                    out_tok = _estimate_response_tokens(msg)
                    data["usage"] = {
                        "prompt_tokens": in_tok,
                        "completion_tokens": out_tok,
                        "total_tokens": in_tok + out_tok,
                        "_estimated": True,
                    }
                return data

            last_status, last_body = resp.status_code, resp.text
            if resp.status_code not in _RETRY_STATUSES or attempt == len(_RETRY_SCHEDULE_S):
                # Non-retryable or out of attempts → fall through to raise below.
                break

            retry_after_hdr = resp.headers.get("retry-after")
            if retry_after_hdr:
                try:
                    sleep_s = min(_RETRY_AFTER_CAP_S, max(1, int(float(retry_after_hdr))))
                except ValueError:
                    sleep_s = _RETRY_SCHEDULE_S[attempt]
            else:
                sleep_s = _RETRY_SCHEDULE_S[attempt]
            log.warning(
                "azure_foundry %d on %s (attempt %d/%d) — sleeping %ds",
                resp.status_code,
                send.get("model"),
                attempt + 1,
                len(_RETRY_SCHEDULE_S),
                sleep_s,
            )
            await asyncio.sleep(sleep_s)

        log.warning(
            "azure_foundry giving up model=%s status=%s body=%s",
            send.get("model"),
            last_status,
            last_body[:300],
        )
        raise AzureFoundryError(last_status, last_body)
