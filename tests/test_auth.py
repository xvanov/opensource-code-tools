"""Tests for the three frontier-auth modes."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from tier.auth import (
    OAUTH_BETA_HEADER,
    CredentialsNotFoundError,
    apply_frontier_auth,
    load_oauth_credentials,
)
from tier.config import Settings
from tier.server import create_app


# ----- pure unit tests for apply_frontier_auth -------------------------------------------------


def _write_creds(tmp_path: Path, *, expires_at: int | None = None) -> Path:
    p = tmp_path / "creds.json"
    p.write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "oauth-access-1",
                    "refreshToken": "oauth-refresh-1",
                    "expiresAt": expires_at if expires_at is not None else 9_999_999_999_000,
                    "subscriptionType": "team",
                }
            }
        )
    )
    return p


def test_load_oauth_credentials_ok(tmp_path: Path) -> None:
    p = _write_creds(tmp_path)
    creds = load_oauth_credentials(p)
    assert creds.access_token == "oauth-access-1"
    assert creds.refresh_token == "oauth-refresh-1"
    assert creds.subscription_type == "team"
    assert not creds.is_expired


def test_load_oauth_credentials_missing(tmp_path: Path) -> None:
    with pytest.raises(CredentialsNotFoundError):
        load_oauth_credentials(tmp_path / "absent.json")


def test_load_oauth_credentials_malformed(tmp_path: Path) -> None:
    p = tmp_path / "bad.json"
    p.write_text("{}")
    with pytest.raises(CredentialsNotFoundError):
        load_oauth_credentials(p)


def test_oauth_token_expired_when_past(tmp_path: Path) -> None:
    p = _write_creds(tmp_path, expires_at=1_000_000_000_000)  # year 2001
    assert load_oauth_credentials(p).is_expired


def test_apply_oauth_local_injects_bearer_and_beta(tmp_path: Path) -> None:
    p = _write_creds(tmp_path)
    out = apply_frontier_auth(
        {"x-api-key": "client-key", "anthropic-version": "2023-06-01"},
        mode="oauth_local",
        credentials_path=p,
        api_key=None,
    )
    assert out["Authorization"] == "Bearer oauth-access-1"
    assert OAUTH_BETA_HEADER in out["anthropic-beta"]
    assert "x-api-key" not in {k.lower(): k for k in out}.values()  # client key stripped
    assert out["anthropic-version"] == "2023-06-01"  # unrelated headers preserved


def test_apply_oauth_local_merges_existing_beta(tmp_path: Path) -> None:
    p = _write_creds(tmp_path)
    out = apply_frontier_auth(
        {"anthropic-beta": "prompt-caching-2024-07-31"},
        mode="oauth_local",
        credentials_path=p,
        api_key=None,
    )
    parts = [s.strip() for s in out["anthropic-beta"].split(",")]
    assert "prompt-caching-2024-07-31" in parts
    assert OAUTH_BETA_HEADER in parts


def test_apply_api_key_injects_xapikey() -> None:
    out = apply_frontier_auth(
        {"Authorization": "Bearer should-be-stripped"},
        mode="api_key",
        credentials_path=Path("/nonexistent"),
        api_key="sk-ant-server-managed",
    )
    assert out["x-api-key"] == "sk-ant-server-managed"
    assert "Authorization" not in out


def test_apply_api_key_without_env_raises() -> None:
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        apply_frontier_auth({}, mode="api_key", credentials_path=Path("/x"), api_key=None)


def test_apply_relay_passes_through() -> None:
    out = apply_frontier_auth(
        {"Authorization": "Bearer client-bearer", "x-api-key": "client-key", "x-other": "z"},
        mode="relay",
        credentials_path=Path("/nonexistent"),
        api_key=None,
    )
    assert out["Authorization"] == "Bearer client-bearer"
    assert out["x-api-key"] == "client-key"
    assert out["x-other"] == "z"


# ----- integration test: server actually sends the right headers upstream ----------------------


@pytest.fixture
def oauth_creds_file(tmp_path: Path) -> Path:
    return _write_creds(tmp_path)


@respx.mock
def test_server_oauth_mode_injects_bearer(oauth_creds_file: Path) -> None:
    settings = Settings(
        anthropic_base_url="https://upstream.test",
        tier_frontier_auth="oauth_local",
        claude_credentials_path=oauth_creds_file,
    )
    route = respx.post("https://upstream.test/v1/messages").mock(
        return_value=httpx.Response(200, json={"id": "msg_x", "type": "message", "content": []})
    )
    with TestClient(create_app(settings=settings)) as client:
        # Client sends an api key — proxy must strip it and use OAuth.
        client.post(
            "/v1/messages",
            json={"model": "claude-opus-4-7", "max_tokens": 16, "messages": []},
            headers={
                "x-api-key": "client-supplied-should-be-stripped",
                "x-tier": "frontier",
            },
        )
    assert route.called
    sent = route.calls.last.request
    assert sent.headers.get("authorization") == "Bearer oauth-access-1"
    assert OAUTH_BETA_HEADER in sent.headers.get("anthropic-beta", "")
    assert "x-api-key" not in sent.headers


@respx.mock
def test_server_api_key_mode_injects_xapikey() -> None:
    settings = Settings(
        anthropic_base_url="https://upstream.test",
        tier_frontier_auth="api_key",
        anthropic_api_key="sk-ant-server",
    )
    route = respx.post("https://upstream.test/v1/messages").mock(
        return_value=httpx.Response(200, json={"id": "msg_x", "type": "message", "content": []})
    )
    with TestClient(create_app(settings=settings)) as client:
        client.post(
            "/v1/messages",
            json={"model": "claude-opus-4-7", "max_tokens": 16, "messages": []},
            headers={
                "Authorization": "Bearer client-bearer-should-be-stripped",
                "x-tier": "frontier",
            },
        )
    sent = route.calls.last.request
    assert sent.headers.get("x-api-key") == "sk-ant-server"
    assert "authorization" not in {k.lower() for k in sent.headers}


@respx.mock
def test_server_relay_mode_preserves_client_headers() -> None:
    settings = Settings(
        anthropic_base_url="https://upstream.test",
        tier_frontier_auth="relay",
    )
    route = respx.post("https://upstream.test/v1/messages").mock(
        return_value=httpx.Response(200, json={"id": "msg_x", "type": "message", "content": []})
    )
    with TestClient(create_app(settings=settings)) as client:
        client.post(
            "/v1/messages",
            json={"model": "claude-opus-4-7", "max_tokens": 16, "messages": []},
            headers={"x-api-key": "client-key", "x-tier": "frontier"},
        )
    sent = route.calls.last.request
    assert sent.headers.get("x-api-key") == "client-key"
