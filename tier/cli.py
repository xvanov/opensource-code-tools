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


@app.command()
def stats(
    db: str = typer.Option("data/tier.sqlite", help="Path to telemetry SQLite file."),
) -> None:
    """Show per-tier counts, token totals, latency, and escalation rate."""
    import json
    from pathlib import Path

    from .telemetry import TelemetrySink

    p = Path(db)
    if not p.exists():
        typer.echo(f"no telemetry db at {p} — has the proxy run yet?", err=True)
        raise typer.Exit(1)
    sink = TelemetrySink(p)
    summary = sink.summary()
    typer.echo(f"total calls: {summary['total_calls']}")
    typer.echo("")
    rows = summary["by_tier"]
    if not rows:
        typer.echo("(no calls recorded)")
        return
    typer.echo(f"{'tier':<10} {'n':>6} {'in_tok':>10} {'out_tok':>10} {'avg_ms':>8} {'esc':>5} {'err':>5}")
    typer.echo("-" * 60)
    for r in rows:
        typer.echo(
            f"{r['tier']:<10} {r['n']:>6} {r['in_tok'] or 0:>10} {r['out_tok'] or 0:>10} "
            f"{r['avg_lat'] or 0:>8.0f} {r['escalated'] or 0:>5} {r['errors'] or 0:>5}"
        )
    typer.echo("")
    typer.echo(json.dumps(summary, indent=2, default=str))
    sink.close()


if __name__ == "__main__":
    app()
