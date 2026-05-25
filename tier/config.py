from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

FrontierAuthMode = Literal["oauth_local", "api_key", "relay"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="",
        extra="ignore",
    )

    # Provider credentials.
    anthropic_api_key: str | None = None
    openrouter_api_key: str | None = None
    anthropic_base_url: str = "https://api.anthropic.com"

    # Azure AI Foundry (Model Inference API). Used when a tier sets provider=azure_foundry.
    azure_foundry_endpoint: str | None = None
    azure_foundry_api_key: str | None = None
    azure_foundry_api_version: str = "2024-05-01-preview"

    # Frontier auth resolution.
    #   oauth_local — read OAuth bearer from ~/.claude/.credentials.json (subscription)
    #   api_key     — inject ANTHROPIC_API_KEY (REST API billing)
    #   relay       — pass whatever auth the client sent through unchanged
    tier_frontier_auth: FrontierAuthMode = "oauth_local"
    claude_credentials_path: Path = Path.home() / ".claude" / ".credentials.json"

    # Server bind.
    tier_host: str = "127.0.0.1"
    tier_port: int = 9000
    tier_config: Path = Path("configs/default.yaml")
    tier_log_level: str = "info"

    # When set, the classifier ALWAYS returns this tier regardless of input. Used by the
    # bake-off harness to pin a proxy instance to one tier (since the upstream client — Claude
    # Code — can't set the X-Tier header itself). Valid values: "frontier", "mid", "low".
    tier_force_tier: str | None = None

    # How many initial user messages of a fresh conversation route to frontier (planning
    # bias) before subsequent turns fall back to the per-call defaults. Set to 0 to disable
    # the rule entirely (useful for tests where we want raw default routing).
    tier_first_n_user_messages_frontier: int = 3


def load_settings() -> Settings:
    return Settings()
