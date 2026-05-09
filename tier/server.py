"""FastAPI app exposing the Anthropic Messages API surface.

Phase 0: every request is forwarded unchanged to api.anthropic.com. This validates the wire
contract end-to-end before we add classifier + dispatcher logic in Phase 1.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from .adapters.anthropic import AnthropicPassthrough
from .config import Settings, load_settings
from .telemetry import record_call

log = logging.getLogger("tier.server")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        passthrough = AnthropicPassthrough(
            base_url=settings.anthropic_base_url,
            auth_mode=settings.tier_frontier_auth,
            credentials_path=settings.claude_credentials_path,
            api_key=settings.anthropic_api_key,
        )
        app.state.anthropic = passthrough
        app.state.settings = settings
        log.info(
            "tier proxy ready upstream=%s frontier_auth=%s",
            settings.anthropic_base_url,
            settings.tier_frontier_auth,
        )
        try:
            yield
        finally:
            await passthrough.aclose()

    app = FastAPI(
        title="tier",
        version="0.0.1",
        description="Hierarchical model router proxy.",
        lifespan=lifespan,
    )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    # --- Anthropic API surface ---
    # We mount catch-alls under /v1/* to forward every endpoint the Anthropic SDK might hit
    # (messages, count_tokens, models, etc.). Each endpoint we explicitly care about gets its
    # own handler so we can layer in classification/dispatch later.

    @app.post("/v1/messages")
    async def messages(request: Request) -> Response:
        body = await request.body()
        with record_call(tier="frontier", model="passthrough") as rec:
            rec.streamed = b'"stream":true' in body or b'"stream": true' in body
            rec.input_tokens = len(body)  # placeholder until Phase 3 telemetry
            return await app.state.anthropic.forward(request, "/v1/messages", body)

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
