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
# subscription credential rather than rejecting it. Matches what Claude Code sends.
OAUTH_BETA_HEADER = "oauth-2025-04-20"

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
        out["anthropic-beta"] = _merge_beta(headers.get("anthropic-beta"), OAUTH_BETA_HEADER)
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
