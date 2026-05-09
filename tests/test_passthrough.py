"""Phase 0 sanity tests: the proxy must forward requests to Anthropic without mangling them.

We don't hit the real API. Instead we mock the upstream with respx and assert that:
  1. POST /v1/messages forwards body and headers.
  2. The hop-by-hop Host/Content-Length headers are stripped.
  3. The x-api-key header is forwarded verbatim.
  4. /v1/messages/count_tokens is forwarded.
  5. Streaming responses are relayed as SSE.
"""
from __future__ import annotations

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from tier.config import Settings
from tier.server import create_app


@pytest.fixture
def client():
    # These tests exercise raw passthrough behavior (hop-by-hop stripping, SSE relay) and need
    # the client's auth headers to reach the upstream untouched, so we pin to relay mode.
    # Auth-mode-specific behavior is covered by tests/test_auth.py.
    settings = Settings(
        anthropic_base_url="https://upstream.test",
        tier_frontier_auth="relay",
    )
    app = create_app(settings=settings)
    with TestClient(app) as c:
        yield c


@respx.mock
def test_messages_passthrough_buffered(client: TestClient) -> None:
    body = {
        "model": "claude-opus-4-7",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
    }
    route = respx.post("https://upstream.test/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={"type": "message", "id": "msg_test", "content": []},
            headers={"content-type": "application/json"},
        )
    )

    response = client.post(
        "/v1/messages",
        json=body,
        headers={
            "x-api-key": "sk-ant-fake",
            "anthropic-version": "2023-06-01",
            "x-tier": "frontier",  # bypass classifier — these tests cover the adapter, not routing
        },
    )

    assert response.status_code == 200
    assert response.json()["id"] == "msg_test"
    assert route.called
    forwarded = route.calls.last.request
    assert forwarded.headers["x-api-key"] == "sk-ant-fake"
    assert forwarded.headers["anthropic-version"] == "2023-06-01"
    # Hop-by-hop headers must be stripped.
    assert forwarded.headers.get("host") in (None, "upstream.test")  # httpx sets host=upstream
    assert "transfer-encoding" not in forwarded.headers


@respx.mock
def test_count_tokens_passthrough(client: TestClient) -> None:
    route = respx.post("https://upstream.test/v1/messages/count_tokens").mock(
        return_value=httpx.Response(200, json={"input_tokens": 7})
    )
    response = client.post(
        "/v1/messages/count_tokens",
        json={"model": "claude-opus-4-7", "messages": [{"role": "user", "content": "hi"}]},
        headers={"x-api-key": "sk-ant-fake"},
    )
    assert response.status_code == 200
    assert response.json() == {"input_tokens": 7}
    assert route.called


@respx.mock
def test_streaming_relayed_as_sse(client: TestClient) -> None:
    sse_body = (
        b"event: message_start\n"
        b'data: {"type":"message_start"}\n\n'
        b"event: content_block_delta\n"
        b'data: {"type":"content_block_delta","delta":{"text":"hello"}}\n\n'
        b"event: message_stop\n"
        b'data: {"type":"message_stop"}\n\n'
    )
    respx.post("https://upstream.test/v1/messages").mock(
        return_value=httpx.Response(
            200, content=sse_body, headers={"content-type": "text/event-stream"}
        )
    )

    with client.stream(
        "POST",
        "/v1/messages",
        json={
            "model": "claude-opus-4-7",
            "max_tokens": 16,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        },
        headers={"x-api-key": "sk-ant-fake", "x-tier": "frontier"},
    ) as response:
        assert response.status_code == 200
        chunks = b"".join(response.iter_bytes())

    assert b"message_start" in chunks
    assert b"content_block_delta" in chunks
    assert b"message_stop" in chunks


def test_healthz(client: TestClient) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
