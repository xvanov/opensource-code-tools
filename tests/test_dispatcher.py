"""Integration tests for the full dispatch pipeline.

We mock both the Anthropic upstream (respx) and the OpenRouter endpoint, then drive the FastAPI
app via TestClient and assert the dispatcher routes correctly and synthesizes valid SSE for OSS
tiers.
"""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx
import yaml
from fastapi.testclient import TestClient

from tier.config import Settings
from tier.server import create_app


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    config = {
        "tiers": {
            "frontier": {
                "provider": "anthropic",
                "model": "claude-opus-4-7",
                "tools": "full",
            },
            "mid": {
                "provider": "openrouter",
                "model": "qwen/qwen-2.5-coder-32b-instruct",
                "tools": "full",
                "temperature": 0.0,
            },
            "low": {
                "provider": "openrouter",
                "model": "qwen/qwen-2.5-coder-7b-instruct",
                "tools": "read_only",
                "temperature": 0.0,
            },
        },
        "escalation": {"max_hops": 2, "retry_same_tier": 0},
    }
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(config))
    return p


@pytest.fixture
def settings(config_path: Path, tmp_path: Path) -> Settings:
    # Provide a fake credentials file so oauth_local mode works in tests where the client
    # doesn't supply auth (we mock upstream so the actual token value never matters).
    creds = tmp_path / ".credentials.json"
    creds.write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "fake-oauth",
                    "expiresAt": 9_999_999_999_000,
                    "subscriptionType": "team",
                }
            }
        )
    )
    return Settings(
        anthropic_base_url="https://upstream.test",
        tier_frontier_auth="oauth_local",
        claude_credentials_path=creds,
        openrouter_api_key="sk-or-test",
        tier_config=config_path,
        # Tests assume per-call default routing; disable the planning-bias rule that
        # routes the first N user messages to frontier — those have their own dedicated
        # tests in test_classifier.py. Also disable stuck detection — its tests live in
        # test_classifier.py too.
        tier_first_n_user_messages_frontier=0,
    )




@pytest.fixture
def client(settings: Settings, tmp_path: Path, monkeypatch):
    # Run the test from a tmp dir so the SQLite telemetry sink writes into a sandbox.
    monkeypatch.chdir(tmp_path)
    with TestClient(create_app(settings=settings)) as c:
        yield c


# ───────────── routing ─────────────


@respx.mock
def test_planning_request_routes_to_frontier(client: TestClient) -> None:
    """X-Tier=frontier override is the deterministic way to force frontier routing."""
    upstream = respx.post("https://upstream.test/v1/messages").mock(
        return_value=httpx.Response(
            200, json={"id": "msg_front", "type": "message", "content": []}
        )
    )
    resp = client.post(
        "/v1/messages",
        json={
            "model": "claude-opus-4-7",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "plan a migration"}],
        },
        headers={"x-tier": "frontier"},
    )
    assert resp.status_code == 200
    assert upstream.called
    assert resp.json()["id"] == "msg_front"


@respx.mock
def test_default_request_routes_to_openrouter(client: TestClient) -> None:
    or_route = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "model": "qwen/qwen-2.5-coder-32b-instruct",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "hello from qwen"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3},
            },
        )
    )

    resp = client.post(
        "/v1/messages",
        json={
            "model": "claude-opus-4-7",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "implement add(a, b)"}],
        },
    )
    assert resp.status_code == 200
    assert or_route.called
    body = resp.json()
    assert body["type"] == "message"
    assert body["content"][0]["text"] == "hello from qwen"
    assert resp.headers["x-tier"] == "mid"
    assert resp.headers["x-tier-model"] == "qwen/qwen-2.5-coder-32b-instruct"


@respx.mock
def test_read_only_tools_route_low(client: TestClient) -> None:
    or_route = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "qwen/qwen-2.5-coder-7b-instruct",
                "choices": [
                    {"message": {"role": "assistant", "content": "found 3 hits"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )
    )
    resp = client.post(
        "/v1/messages",
        json={
            "model": "claude-opus-4-7",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "find every call to foo"}],
            "tools": [
                {"name": "Read", "input_schema": {}},
                {"name": "Grep", "input_schema": {}},
                {"name": "Glob", "input_schema": {}},
            ],
        },
    )
    assert resp.status_code == 200
    assert resp.headers["x-tier"] == "low"
    sent = json.loads(or_route.calls.last.request.content)
    # Read-only fence: no write tools should reach the model.
    sent_names = {t["function"]["name"] for t in sent.get("tools", [])}
    assert sent_names <= {"Read", "Grep", "Glob"}


@respx.mock
def test_streaming_request_yields_anthropic_sse(client: TestClient) -> None:
    respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "qwen/qwen-2.5-coder-32b-instruct",
                "choices": [
                    {"message": {"role": "assistant", "content": "stream me"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )
    )
    with client.stream(
        "POST",
        "/v1/messages",
        json={
            "model": "claude-opus-4-7",
            "max_tokens": 16,
            "stream": True,
            "messages": [{"role": "user", "content": "implement add"}],
        },
    ) as resp:
        assert resp.status_code == 200
        body = b"".join(resp.iter_bytes())

    text = body.decode()
    assert "event: message_start" in text
    assert "event: content_block_start" in text
    assert "event: content_block_delta" in text
    assert "stream me" in text
    assert "event: message_stop" in text


@respx.mock
def test_quality_failure_triggers_escalation(client: TestClient) -> None:
    """OSS model returns an empty response → dispatcher escalates to frontier."""
    or_route = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "qwen/qwen-2.5-coder-32b-instruct",
                "choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 0},
            },
        )
    )
    front = respx.post("https://upstream.test/v1/messages").mock(
        return_value=httpx.Response(
            200, json={"id": "msg_after_escalate", "type": "message", "content": []}
        )
    )
    resp = client.post(
        "/v1/messages",
        json={
            "model": "claude-opus-4-7",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "implement add"}],
        },
    )
    assert resp.status_code == 200
    assert or_route.called
    assert front.called
    assert resp.json()["id"] == "msg_after_escalate"


@respx.mock
def test_x_tier_max_escalations_zero_disables_fallback(client: TestClient) -> None:
    """With X-Tier-Max-Escalations: 0, an OSS quality failure must NOT escalate to frontier."""
    or_route = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "qwen/qwen3-coder",
                "choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 0},
            },
        )
    )
    front = respx.post("https://upstream.test/v1/messages").mock(
        return_value=httpx.Response(200, json={"id": "should_not_call"})
    )
    resp = client.post(
        "/v1/messages",
        json={
            "model": "claude-opus-4-7",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "implement add"}],
        },
        headers={"x-tier": "mid", "x-tier-max-escalations": "0"},
    )
    # OSS responded with empty content (quality failure). Without escalation it gets returned.
    assert resp.status_code == 200
    assert or_route.called
    assert not front.called  # frontier MUST NOT be called when escalation cap is 0
    body = resp.json()
    assert body.get("content") == []  # the empty content surfaced as-is
    assert resp.headers["x-tier"] == "mid"


@respx.mock
def test_frontier_buffered_response_records_tokens(client: TestClient) -> None:
    """Buffered frontier passthrough must parse usage out of the response body for telemetry."""
    respx.post("https://upstream.test/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_x",
                "type": "message",
                "model": "claude-opus-4-7",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 91, "output_tokens": 4},
            },
        )
    )
    resp = client.post(
        "/v1/messages",
        json={
            "model": "claude-opus-4-7",
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "plan a migration"}],
        },
        headers={"x-tier": "frontier"},
    )
    assert resp.status_code == 200
    assert resp.headers["x-tier"] == "frontier"
    # Tokens should be reflected in /stats since the dispatcher tapped the response.
    stats = client.get("/stats").json()
    front_row = next(r for r in stats["by_tier"] if r["tier"] == "frontier")
    assert front_row["in_tok"] == 91
    assert front_row["out_tok"] == 4


@respx.mock
def test_x_tier_header_forces_low(client: TestClient) -> None:
    or_route = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "qwen/qwen-2.5-coder-7b-instruct",
                "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )
    )
    resp = client.post(
        "/v1/messages",
        json={
            "model": "claude-opus-4-7",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "plan something"}],  # would normally be frontier
        },
        headers={"x-tier": "low"},
    )
    assert resp.status_code == 200
    assert resp.headers["x-tier"] == "low"
    assert or_route.called
