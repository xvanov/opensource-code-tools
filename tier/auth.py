"""Frontier-tier auth resolution.

Three modes are supported (selected via `Settings.tier_frontier_auth`):

  * **oauth_local** — read the Claude Code subscription OAuth bearer token from
    ``~/.claude/.credentials.json``. The proxy strips any client-supplied auth and injects
    ``Authorization: Bearer <token>`` plus the OAuth beta header. Token refresh is handled
    out-of-band by Claude Code itself; we re-read the file on each request so refreshes are
    picked up automatically. If the token is expired or missing, the caller decides how to
    handle it (typically a 401 from Anthropic — at which point the user runs Claude Code to
    re-auth).

  * **api_key** — inject ``x-api-key: $ANTHROPIC_API_KEY`` and strip any bearer auth.

  * **relay** — leave the client's auth headers untouched. Useful when the client (e.g.
    Claude Code) already speaks OAuth and you just want a transparent proxy.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

# Anthropic OAuth beta header — required so the API treats a Bearer token as an OAuth
# subscription credential rather than rejecting it.
OAUTH_BETA_HEADER = "oauth-2025-04-20"

# Headers captured from a real Claude Code 2.1.138 session against api.anthropic.com.
# Anthropic uses these to identify the request as Claude Code traffic and apply subscription
# billing rules.
#
# We inject only the two essentials (`claude-code-20250219` for client identity and
# `oauth-2025-04-20` for the OAuth bearer mode). We deliberately do NOT inject feature betas
# like `context-1m-2025-08-07`, `interleaved-thinking-*`, `extended-cache-ttl-*`, etc. —
# those are gated by model and subscription tier, and adding them blindly to a Haiku request
# returns 400 "long context beta is not yet available for this subscription". When Claude Code
# is the upstream client, it already sends the appropriate subset on its own request and we
# merge with it; when our proxy is the originator (e.g. the bake-off harness's curl tests),
# minimal is safer.
#
# NOTE: even with perfect headers, small synthetic Opus calls return 429 when the user is over
# their per-model overage budget — Anthropic appears to require a full Claude-Code-shaped
# payload (large system prompt + tools + cache_control) to permit Opus through the overage gate.
# Claude Code's own requests sail through this gate; our small curl tests do not. The bake-off
# harness drives each regime via real `claude -p` so this isn't a problem in practice.
CLAUDE_CODE_USER_AGENT = "claude-cli/2.1.138 (external, sdk-cli)"
CLAUDE_CODE_BETAS = (
    "claude-code-20250219",
    OAUTH_BETA_HEADER,  # oauth-2025-04-20
)
# The SDK ships these for telemetry; harmless and helps the request look identical.
CLAUDE_CODE_STAINLESS_HEADERS = {
    "x-stainless-arch": "x64",
    "x-stainless-lang": "js",
    "x-stainless-os": "Linux",
    "x-stainless-package-version": "0.93.0",
    "x-stainless-retry-count": "0",
    "x-stainless-runtime": "node",
    "x-stainless-runtime-version": "v24.3.0",
    "x-stainless-timeout": "600",
}
CLAUDE_CODE_OTHER_HEADERS = {
    "x-app": "cli",
    "anthropic-dangerous-direct-browser-access": "true",
}

log = logging.getLogger("tier.auth")


@dataclass(frozen=True)
class OAuthCredentials:
    access_token: str
    refresh_token: str | None
    expires_at_ms: int | None  # Unix epoch ms; None if unknown
    subscription_type: str | None

    @property
    def is_expired(self) -> bool:
        if self.expires_at_ms is None:
            return False
        # 30s clock skew margin.
        return time.time() * 1000 >= (self.expires_at_ms - 30_000)


class CredentialsNotFoundError(RuntimeError):
    pass


def load_oauth_credentials(path: Path) -> OAuthCredentials:
    """Read Claude Code's subscription credentials file and return the bearer token.

    Raises CredentialsNotFoundError if the file is missing or malformed; callers decide whether
    to fall back to another mode or surface the error.
    """
    if not path.exists():
        raise CredentialsNotFoundError(f"credentials file not found: {path}")

    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise CredentialsNotFoundError(f"could not parse {path}: {e}") from e

    oauth = data.get("claudeAiOauth")
    if not oauth or "accessToken" not in oauth:
        raise CredentialsNotFoundError(
            f"{path} has no claudeAiOauth.accessToken — log in via Claude Code first"
        )

    return OAuthCredentials(
        access_token=oauth["accessToken"],
        refresh_token=oauth.get("refreshToken"),
        expires_at_ms=oauth.get("expiresAt"),
        subscription_type=oauth.get("subscriptionType"),
    )


def apply_frontier_auth(
    headers: dict[str, str],
    *,
    mode: str,
    credentials_path: Path,
    api_key: str | None,
) -> dict[str, str]:
    """Return a new header dict with auth resolved for the chosen frontier-auth mode.

    The caller is responsible for ALSO stripping hop-by-hop headers; this function only touches
    the auth-related ones (Authorization, x-api-key, anthropic-beta).
    """
    out = {k: v for k, v in headers.items() if k.lower() not in {"authorization", "x-api-key"}}

    if mode == "relay":
        # Restore the client's auth as-is.
        for k, v in headers.items():
            if k.lower() in {"authorization", "x-api-key"}:
                out[k] = v
        return out

    if mode == "oauth_local":
        creds = load_oauth_credentials(credentials_path)
        if creds.is_expired:
            log.warning(
                "OAuth token in %s appears expired (subscription=%s) — request may 401; "
                "run `claude` to refresh.",
                credentials_path,
                creds.subscription_type,
            )
        out["Authorization"] = f"Bearer {creds.access_token}"
        # Merge Claude Code's full beta list with whatever the client already sent. This is
        # required to land on the subscription billing path for Sonnet/Opus.
        existing_beta = headers.get("anthropic-beta")
        merged = existing_beta or ""
        for beta in CLAUDE_CODE_BETAS:
            merged = _merge_beta(merged, beta)
        out["anthropic-beta"] = merged
        # Add the rest of the Claude Code identifying headers, but DON'T overwrite anything
        # the client already set — if Claude Code is the upstream, its values take precedence.
        for k, v in {**CLAUDE_CODE_STAINLESS_HEADERS, **CLAUDE_CODE_OTHER_HEADERS}.items():
            if not _has_header(headers, k):
                out[k] = v
        if not _has_header(headers, "user-agent"):
            out["user-agent"] = CLAUDE_CODE_USER_AGENT
        return out

    if mode == "api_key":
        if not api_key:
            raise RuntimeError(
                "TIER_FRONTIER_AUTH=api_key but ANTHROPIC_API_KEY is not set in the environment"
            )
        out["x-api-key"] = api_key
        return out

    raise ValueError(f"unknown frontier auth mode: {mode!r}")


def _merge_beta(existing: str | None, required: str) -> str:
    """Merge a required beta flag into a possibly-existing comma-separated beta header."""
    if not existing:
        return required
    parts = [p.strip() for p in existing.split(",") if p.strip()]
    if required not in parts:
        parts.append(required)
    return ",".join(parts)


def _has_header(headers: dict[str, str], name: str) -> bool:
    target = name.lower()
    return any(k.lower() == target for k in headers)
