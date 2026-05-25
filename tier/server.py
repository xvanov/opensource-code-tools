"""FastAPI app exposing the Anthropic Messages API surface.

Phase 1+: incoming /v1/messages requests are classified per-call and dispatched to one of three
tiers. Frontier requests are forwarded to api.anthropic.com (subscription OAuth or REST API key).
Mid/low requests are translated to OpenAI Chat Completions, sent to OpenRouter, and translated
back into Anthropic message format. SSE streaming is synthesized from the buffered OSS response.

Other endpoints (count_tokens, /v1/* catch-all) remain pure passthrough — we don't need to
classify them and their semantics are Anthropic-specific.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from .adapters.anthropic import AnthropicPassthrough
from .adapters.azure_foundry import AzureFoundryAdapter
from .adapters.openrouter import OpenRouterAdapter
from .classifier import Classifier
from .config import Settings, load_settings
from .dispatcher import Dispatcher, make_tiers_from_yaml
from .telemetry import install_sink, uninstall_sink

log = logging.getLogger("tier.server")


def _load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        log.warning("tier config %s not found; using empty config", path)
        return {}
    with path.open() as f:
        return yaml.safe_load(f) or {}


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        config = _load_config(settings.tier_config)
        tiers = make_tiers_from_yaml(config)
        if not tiers:
            # Fallback so the server can still passthrough if the YAML is missing or empty.
            from .dispatcher import TierConfig

            tiers = {
                "frontier": TierConfig(
                    name="frontier", provider="anthropic", model="claude-opus-4-7"
                ),
            }
            log.warning("no tiers in config; falling back to anthropic-only frontier")

        anthropic = AnthropicPassthrough(
            base_url=settings.anthropic_base_url,
            auth_mode=settings.tier_frontier_auth,
            credentials_path=settings.claude_credentials_path,
            api_key=settings.anthropic_api_key,
        )

        openrouter = None
        if settings.openrouter_api_key:
            openrouter = OpenRouterAdapter(api_key=settings.openrouter_api_key)

        azure_foundry = None
        if settings.azure_foundry_endpoint and settings.azure_foundry_api_key:
            azure_foundry = AzureFoundryAdapter(
                endpoint=settings.azure_foundry_endpoint,
                api_key=settings.azure_foundry_api_key,
                api_version=settings.azure_foundry_api_version,
            )

        from .classifier import StuckDetectorConfig

        classifier = Classifier(
            force_tier=settings.tier_force_tier,
            first_n_user_messages_frontier=settings.tier_first_n_user_messages_frontier,
            stuck=StuckDetectorConfig(),  # default thresholds; tunable via Settings later
        )

        escalation = config.get("escalation", {}) or {}
        dispatcher = Dispatcher(
            anthropic=anthropic,
            openrouter=openrouter,
            azure_foundry=azure_foundry,
            classifier=classifier,
            tiers=tiers,
            max_escalations=int(escalation.get("max_hops", 2)),
            same_tier_retries=int(escalation.get("retry_same_tier", 1)),
        )

        app.state.dispatcher = dispatcher
        app.state.anthropic = anthropic  # used by /v1/* passthrough
        app.state.openrouter = openrouter
        app.state.azure_foundry = azure_foundry
        app.state.settings = settings
        app.state.config = config

        # Telemetry sink → SQLite at <cwd>/data/tier.sqlite (gitignored).
        sink_path = Path("data") / "tier.sqlite"
        app.state.sink = install_sink(sink_path)

        log.info(
            "tier proxy ready upstream=%s frontier_auth=%s tiers=%s openrouter=%s azure_foundry=%s",
            settings.anthropic_base_url,
            settings.tier_frontier_auth,
            sorted(tiers.keys()),
            "yes" if openrouter else "no",
            "yes" if azure_foundry else "no",
        )
        try:
            yield
        finally:
            await anthropic.aclose()
            if openrouter:
                await openrouter.aclose()
            if azure_foundry:
                await azure_foundry.aclose()
            uninstall_sink()

    app = FastAPI(
        title="tier",
        version="0.1.0",
        description="Hierarchical model router proxy.",
        lifespan=lifespan,
    )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/stats")
    async def stats() -> dict[str, Any]:
        return app.state.sink.summary()

    @app.post("/v1/messages")
    async def messages(request: Request) -> Response:
        body = await request.body()
        return await app.state.dispatcher.messages(request, body)

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request) -> Response:
        body = await request.body()
        return await app.state.anthropic.forward(request, "/v1/messages/count_tokens", body)

    @app.api_route(
        "/v1/{rest:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"]
    )
    async def passthrough(rest: str, request: Request) -> Response:
        body = await request.body()
        return await app.state.anthropic.forward(request, f"/v1/{rest}", body)

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error")
        return JSONResponse(
            status_code=500,
            content={"type": "error", "error": {"type": "tier_proxy_error", "message": str(exc)}},
        )

    return app


app = create_app()
