"""`tier` CLI."""
from __future__ import annotations

import logging

import typer
import uvicorn

from .config import load_settings

app = typer.Typer(no_args_is_help=True, add_completion=False, help="tier — model router proxy.")


@app.command()
def serve(
    host: str | None = typer.Option(None, help="Bind address (overrides TIER_HOST)."),
    port: int | None = typer.Option(None, help="Bind port (overrides TIER_PORT)."),
    reload: bool = typer.Option(False, help="Enable hot reload (development)."),
    log_level: str | None = typer.Option(None, help="debug|info|warning|error."),
) -> None:
    """Run the tier proxy."""
    settings = load_settings()
    bind_host = host or settings.tier_host
    bind_port = port or settings.tier_port
    level = (log_level or settings.tier_log_level).lower()

    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s %(levelname)-5s %(name)s: %(message)s",
    )

    uvicorn.run(
        "tier.server:app" if reload else _build_app,
        host=bind_host,
        port=bind_port,
        reload=reload,
        log_level=level,
        factory=not reload,
    )


def _build_app():
    from .server import create_app

    return create_app()


@app.command()
def version() -> None:
    """Print version."""
    from . import __version__

    typer.echo(__version__)


if __name__ == "__main__":
    app()
