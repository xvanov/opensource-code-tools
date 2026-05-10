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
def install_service(
    enable: bool = typer.Option(True, help="systemctl --user enable + start the service."),
    linger: bool = typer.Option(
        False,
        help="Run `loginctl enable-linger` so the service stays up across logouts. "
        "Requires sudo (we'll print the command, not run it).",
    ),
) -> None:
    """Install the user-level systemd service so the proxy is always running.

    Writes a templated unit to ~/.config/systemd/user/tier.service, daemon-reloads, then
    (by default) enables + starts it. View logs with `journalctl --user -u tier -f`. Stop
    with `systemctl --user stop tier`. Uninstall with
    `systemctl --user disable --now tier && rm ~/.config/systemd/user/tier.service`.

    Note: by default systemd-user services stop when the user logs out. To keep the proxy
    running across logouts, run `sudo loginctl enable-linger $USER` once. We print the
    exact command if you pass --linger.
    """
    import os
    import shutil
    import subprocess
    from pathlib import Path

    template_path = Path(__file__).resolve().parent.parent / "systemd" / "tier.service"
    if not template_path.exists():
        typer.echo(f"template not found at {template_path}", err=True)
        raise typer.Exit(1)

    uv_path = shutil.which("uv")
    if not uv_path:
        typer.echo("could not find `uv` on PATH", err=True)
        raise typer.Exit(1)

    tier_dir = Path(__file__).resolve().parent.parent
    rendered = template_path.read_text()
    rendered = rendered.replace("__TIER_DIR__", str(tier_dir))
    rendered = rendered.replace("__UV_PATH__", uv_path)
    rendered = rendered.replace("__PATH__", os.environ.get("PATH", "/usr/bin:/usr/local/bin"))

    target_dir = Path.home() / ".config" / "systemd" / "user"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / "tier.service"
    target.write_text(rendered)
    typer.echo(f"wrote {target}")

    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    typer.echo("systemctl --user daemon-reload  ✓")

    if enable:
        subprocess.run(["systemctl", "--user", "enable", "--now", "tier.service"], check=True)
        typer.echo("systemctl --user enable --now tier.service  ✓")
        subprocess.run(["systemctl", "--user", "status", "tier.service", "--no-pager"], check=False)

    if linger:
        typer.echo("")
        typer.echo("To keep the service running across logouts, run:")
        typer.echo(f"  sudo loginctl enable-linger {os.environ.get('USER', 'YOUR_USER')}")


@app.command()
def reconcile(
    db: str = typer.Option("data/tier.sqlite", help="Path to telemetry SQLite file."),
    limit: int = typer.Option(50, help="Max calls to reconcile (most recent first)."),
) -> None:
    """Fetch authoritative billed costs from OpenRouter for recent OSS-tier calls.

    For each call with an `openrouter_id` captured in telemetry, hits
    `/api/v1/generation/{id}` to get the exact dollar amount OpenRouter billed. Reports
    list-price-vs-actual diffs so you know how much the local list-price math is over- or
    under-stating the real bill.
    """
    import os
    from pathlib import Path

    from .analysis import fetch_billed_cost, list_oss_calls
    from .config import load_settings

    settings = load_settings()
    api_key = settings.openrouter_api_key or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        typer.echo("OPENROUTER_API_KEY is not set", err=True)
        raise typer.Exit(2)

    p = Path(db)
    if not p.exists():
        typer.echo(f"no telemetry db at {p}", err=True)
        raise typer.Exit(1)

    rows = list_oss_calls(p, limit=limit)
    if not rows:
        typer.echo("no OSS calls with openrouter_id captured. "
                   "Run a bake-off after this version is deployed to capture them going forward.",
                   err=True)
        raise typer.Exit(1)

    typer.echo(f"reconciling {len(rows)} calls against /api/v1/generation/...")
    typer.echo("")
    typer.echo(f"{'ts':<20} {'model':<28} {'in':>10} {'out':>8} {'list$':>10} {'actual$':>10} {'diff%':>7}")
    typer.echo("-" * 96)

    total_in = total_out = 0
    total_actual = 0.0
    n_ok = n_fail = 0

    for r in rows:
        try:
            data = fetch_billed_cost(r["openrouter_id"], api_key)
        except Exception as e:  # noqa: BLE001 — best-effort fetcher
            n_fail += 1
            typer.echo(f"  [FAIL {r['openrouter_id']}] {e!s:.80s}")
            continue
        # OpenRouter's /generation response shape (current): { data: {...billing...} }
        d = data.get("data") if isinstance(data, dict) else data
        if not isinstance(d, dict):
            n_fail += 1
            typer.echo(f"  [BAD-SHAPE {r['openrouter_id']}] {data!s:.120s}")
            continue
        actual = float(d.get("total_cost") or d.get("usage") or 0.0)
        # Local "list" estimate from PRICING in scripts/big_bake_off.py is hard to share;
        # compute crudely: tokens × 0 (we don't have per-row pricing here). Instead just
        # show actual.
        total_in += r["in_tok"]
        total_out += r["out_tok"]
        total_actual += actual
        n_ok += 1
        from datetime import datetime
        ts = datetime.fromtimestamp(r["ts"]).strftime("%Y-%m-%d %H:%M:%S")
        typer.echo(
            f"{ts:<20} {(r['upstream_model'] or r['model'])[:28]:<28} "
            f"{r['in_tok']:>10,} {r['out_tok']:>8,} "
            f"{'-':>10} {f'${actual:.5f}':>10} {'-':>7}"
        )

    typer.echo("-" * 96)
    typer.echo(f"OK={n_ok}, FAIL={n_fail}")
    typer.echo(f"sum input  : {total_in:>14,}")
    typer.echo(f"sum output : {total_out:>14,}")
    typer.echo(f"sum actual : ${total_actual:.5f}  (authoritative billed by OpenRouter)")


@app.command(name="subscription-rate")
def subscription_rate(
    db: str = typer.Option("data/tier.sqlite", help="Path to telemetry SQLite file."),
    monthly_price: float = typer.Option(
        200.0, help="Subscription price per month in USD. Default: Claude Max 5x = $200/mo."
    ),
    weeks_per_month: float = typer.Option(
        52.0 / 12.0, help="Weeks per month (default 4.345 = 52/12)."
    ),
    min_samples_warn: int = typer.Option(
        5, help="Warn that the estimate is noisy if fewer than this many samples were usable."
    ),
) -> None:
    """Empirically estimate $/M-token for the Anthropic subscription budget.

    Walks the rate-limit headers we've captured on past frontier-tier calls and computes
    median tokens-per-percent-of-weekly-budget. Extrapolates to a weekly token cap and
    divides by your monthly subscription price (default $200/mo Max-5x) to give an
    effective $/M-token rate that's apples-to-apples with OpenRouter pricing.

    Assumes you saturate the weekly cap (the 7-day rolling budget — that's the binding
    constraint at full utilization). If you don't max out, your effective $/token is higher.
    """
    from pathlib import Path

    from .analysis import estimate_subscription_rate, list_frontier_observations

    p = Path(db)
    if not p.exists():
        typer.echo(f"no telemetry db at {p}", err=True)
        raise typer.Exit(1)

    obs = list_frontier_observations(p, limit=500)
    typer.echo(f"frontier observations in telemetry: {len(obs)}")
    have_rl = sum(1 for o in obs if o.get("ratelimit"))
    typer.echo(f"  with rate-limit headers captured: {have_rl}")
    typer.echo("")

    est = estimate_subscription_rate(
        obs, monthly_price_usd=monthly_price, weeks_per_month=weeks_per_month
    )

    typer.echo(f"samples used (consecutive same-window pairs): {est.samples_used}")
    if est.samples_used > 0:
        typer.echo("")
        typer.echo("Two views — pick whichever framing matches what you want to compare:")
        typer.echo("")
        typer.echo("  RAW (in + out only — apples-to-apples with OpenRouter pricing):")
        typer.echo(
            f"    median tokens per 1pp of 7d budget: {est.median_tokens_per_pct_7d_raw:>14,.0f}"
        )
        typer.echo(
            f"    ⇒ weekly  cap (100%):                 {est.estimated_weekly_token_cap_raw:>14,.0f}"
        )
        typer.echo(
            f"    ⇒ monthly cap (×{est.weeks_per_month:.2f}):              {est.estimated_monthly_token_cap_raw:>14,.0f}"
        )
        typer.echo(
            f"    ⇒ effective subscription cost:       ${est.dollars_per_million_tokens_raw:>10.2f} per M tokens"
        )
        typer.echo("")
        typer.echo("  WEIGHTED (counts cache_read at 10%, cache_write at 125% — closer to what")
        typer.echo("             Anthropic actually charges API customers per call):")
        typer.echo(
            f"    median tokens per 1pp of 7d budget: {est.median_tokens_per_pct_7d_weighted:>14,.0f}"
        )
        typer.echo(
            f"    ⇒ weekly  cap (100%):                 {est.estimated_weekly_token_cap_weighted:>14,.0f}"
        )
        typer.echo(
            f"    ⇒ monthly cap (×{est.weeks_per_month:.2f}):              {est.estimated_monthly_token_cap_weighted:>14,.0f}"
        )
        typer.echo(
            f"    ⇒ effective subscription cost:       ${est.dollars_per_million_tokens_weighted:>10.2f} per M tokens"
        )
        typer.echo("")
        typer.echo(
            f"(at ${est.monthly_price_usd:.2f}/mo, assumes you saturate the 7d cap — best case for $/token)"
        )
    if est.samples_used and est.samples_used < min_samples_warn:
        typer.echo(
            f"\nNOTE: only {est.samples_used} sample(s) — estimate has wide error bars. "
            "Run more frontier calls to tighten it.",
            err=True,
        )
    for n in est.notes:
        typer.echo(f"NOTE: {n}", err=True)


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
