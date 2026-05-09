from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="",
        extra="ignore",
    )

    anthropic_api_key: str | None = None
    openrouter_api_key: str | None = None
    anthropic_base_url: str = "https://api.anthropic.com"

    tier_host: str = "127.0.0.1"
    tier_port: int = 9000
    tier_config: Path = Path("configs/default.yaml")
    tier_log_level: str = "info"


def load_settings() -> Settings:
    return Settings()
