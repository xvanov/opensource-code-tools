#!/usr/bin/env python3
"""Bake-off harness: compare {frontier-only, tier-routed, mid-only, low-only} on the same task.

This is the artifact that proves the router is worth keeping. Each regime sends the same prompt
through the tier proxy with a different ``X-Tier`` header (or none, for the natural router
verdict), then we extract the response code, run a task-defined test, and report cost / tokens /
latency / test pass alongside.

Usage:
    # 1. Start the proxy
    uv run tier serve --port 9000
    # 2. Run the bake-off
    uv run python scripts/bake_off.py --task scripts/tasks/fibonacci.yaml

Add tasks by dropping more YAML files into scripts/tasks/. The schema:

    name: <slug>
    prompt: |
      <single-turn prompt text>
    max_tokens: 2000
    test:
      language: python
      test_code: |
        from solution import <fn>
        assert ...
"""
from __future__ import annotations

import argparse
import asyncio
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import yaml

# Per-million-token pricing (USD). Frontier numbers are list price; subscription users effectively
# pay zero per call until they hit limits, but for an apples-to-apples cost comparison we use
# list price so the bake-off says something meaningful even outside of subscription billing.
PRICING: dict[str, dict[str, float]] = {
    # Anthropic
    "claude-opus-4-7": {"in": 15.00, "out": 75.00},
    "claude-sonnet-4-6": {"in": 3.00, "out": 15.00},
    "claude-haiku-4-5-20251001": {"in": 0.80, "out": 4.00},
    # OpenRouter (rough as of 2026-05; will drift)
    "qwen/qwen3-coder": {"in": 0.22, "out": 0.88},
    "qwen/qwen3-8b": {"in": 0.05, "out": 0.10},
    "qwen/qwen-2.5-7b-instruct": {"in": 0.04, "out": 0.10},
}


REGIMES: list[tuple[str, dict[str, str]]] = [
    ("frontier_only", {"x-tier": "frontier"}),
    ("router",        {}),  # let the classifier decide
    ("mid_only",      {"x-tier": "mid"}),
    ("low_only",      {"x-tier": "low"}),
]


@dataclass
class Result:
    regime: str
    tier: str = ""
    model: str = ""
    in_tokens: int = 0
    out_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    test_passed: bool = False
    test_output: str = ""
    response_text: str = ""
    error: str = ""
    escalations: int = 0


# ───────────── pricing ─────────────


def price_call(model: str, in_tok: int, out_tok: int) -> float:
    p = PRICING.get(model)
    if not p:
        # Try matching just the OpenRouter family if exact id missed (e.g. "qwen/qwen3-coder-480b...").
        for k, v in PRICING.items():
            if k.startswith(model.split(":")[0].split("-0")[0]):
                p = v
                break
    if not p:
        return 0.0
    return (in_tok * p["in"] + out_tok * p["out"]) / 1_000_000


# ───────────── code extraction + test execution ─────────────


def extract_code(response_text: str, language: str) -> str | None:
    """Pull the first fenced code block matching the language tag (or any block, as a fallback)."""
    lang_pattern = rf"```{re.escape(language)}\s*\n(.*?)```"
    m = re.search(lang_pattern, response_text, re.DOTALL)
    if m:
        return m.group(1).rstrip()
    # Fallback: any fenced block.
    m = re.search(r"```[a-zA-Z0-9]*\s*\n(.*?)```", response_text, re.DOTALL)
    if m:
        return m.group(1).rstrip()
    return None


def run_python_test(code: str, test_code: str, timeout: float = 30.0) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="tier-bake-") as td:
        path = Path(td)
        (path / "solution.py").write_text(code)
        (path / "test_solution.py").write_text(test_code)
        try:
            r = subprocess.run(
                [sys.executable, str(path / "test_solution.py")],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=str(path),
            )
            ok = r.returncode == 0
            return ok, (r.stdout + r.stderr)[:2000]
        except subprocess.TimeoutExpired:
            return False, f"TIMEOUT after {timeout}s"


def grade(response_text: str, task: dict) -> tuple[bool, str]:
    test = task.get("test") or {}
    lang = test.get("language", "python")
    code = extract_code(response_text, lang)
    if not code:
        return False, "no code block found in response"
    if lang != "python":
        return False, f"unsupported test language: {lang}"
    return run_python_test(code, test.get("test_code", ""))


# ───────────── single regime ─────────────


async def run_regime(
    client: httpx.AsyncClient,
    regime_name: str,
    headers: dict[str, str],
    task: dict,
) -> Result:
    body = {
        "model": "claude-opus-4-7",  # routed-away by classifier/headers for non-frontier regimes
        "max_tokens": int(task.get("max_tokens", 2000)),
        "messages": [{"role": "user", "content": task["prompt"]}],
    }
    full_headers = {
        "content-type": "application/json",
        "anthropic-version": "2023-06-01",
        **headers,
    }
    rec = Result(regime=regime_name)
    start = time.perf_counter()
    try:
        resp = await client.post(
            "/v1/messages", json=body, headers=full_headers, timeout=600.0
        )
    except Exception as e:
        rec.latency_s = time.perf_counter() - start
        rec.error = f"http error: {e}"
        return rec
    rec.latency_s = time.perf_counter() - start
    rec.tier = resp.headers.get("x-tier", "")
    rec.model = resp.headers.get("x-tier-model", "")
    try:
        rec.escalations = int(resp.headers.get("x-tier-escalations", 0))
    except ValueError:
        pass

    if resp.status_code >= 400:
        rec.error = f"HTTP {resp.status_code}: {resp.text[:300]}"
        return rec

    payload = resp.json()
    if payload.get("type") == "error":
        rec.error = f"upstream error: {payload}"
        return rec

    rec.in_tokens = int(payload.get("usage", {}).get("input_tokens", 0) or 0)
    rec.out_tokens = int(payload.get("usage", {}).get("output_tokens", 0) or 0)
    if not rec.model:
        rec.model = payload.get("model", "")
    rec.response_text = "\n".join(
        b.get("text", "")
        for b in payload.get("content", [])
        if isinstance(b, dict) and b.get("type") == "text"
    )
    rec.cost_usd = price_call(rec.model, rec.in_tokens, rec.out_tokens)
    rec.test_passed, rec.test_output = grade(rec.response_text, task)
    return rec


# ───────────── reporting ─────────────


def render_markdown(task: dict, results: list[Result]) -> str:
    lines: list[str] = []
    lines.append(f"# Bake-off: {task.get('name', '<unnamed>')}\n")
    lines.append("| regime | tier | model | pass | in_tok | out_tok | cost (USD) | latency |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|")
    for r in results:
        if r.error:
            lines.append(
                f"| {r.regime} | {r.tier or '-'} | {(r.model or '-')[:32]} | "
                f"ERR | - | - | - | {r.latency_s:.1f}s |"
            )
            continue
        lines.append(
            f"| {r.regime} | {r.tier or '-'} | {(r.model or '-')[:32]} | "
            f"{'PASS' if r.test_passed else 'FAIL'} | "
            f"{r.in_tokens} | {r.out_tokens} | ${r.cost_usd:.5f} | {r.latency_s:.1f}s |"
        )
    lines.append("")

    # Cost ratio summary.
    front = next((r for r in results if r.regime == "frontier_only" and not r.error), None)
    router = next((r for r in results if r.regime == "router" and not r.error), None)
    if front and router and front.cost_usd > 0:
        savings = (1 - router.cost_usd / front.cost_usd) * 100
        lines.append(f"**router vs frontier_only:** {savings:.1f}% cost reduction")
        if front.test_passed != router.test_passed:
            lines.append(f"⚠ quality mismatch: frontier_only={front.test_passed} router={router.test_passed}")

    # Append per-regime errors.
    errors = [r for r in results if r.error]
    if errors:
        lines.append("\n## errors\n")
        for r in errors:
            lines.append(f"- **{r.regime}** ({r.tier or '?'}): `{r.error[:300]}`")

    return "\n".join(lines)


# ───────────── main ─────────────


async def main_async() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", required=True, help="Path to a task YAML file.")
    parser.add_argument("--proxy", default="http://localhost:9000", help="Tier proxy base URL.")
    parser.add_argument("--regimes", nargs="+", default=None, help="Subset of regime names to run.")
    parser.add_argument(
        "--out",
        default=None,
        help="Optional path to write the markdown report. Defaults to stdout only.",
    )
    args = parser.parse_args()

    task_path = Path(args.task)
    task = yaml.safe_load(task_path.read_text())

    selected = (
        REGIMES
        if not args.regimes
        else [(n, h) for (n, h) in REGIMES if n in set(args.regimes)]
    )

    async with httpx.AsyncClient(base_url=args.proxy, timeout=httpx.Timeout(600.0, connect=10)) as client:
        # Sanity-check the proxy is up.
        try:
            r = await client.get("/healthz", timeout=5.0)
            r.raise_for_status()
        except Exception as e:
            print(f"proxy not reachable at {args.proxy}: {e}", file=sys.stderr)
            return 2

        results: list[Result] = []
        for name, headers in selected:
            print(f"running {name}...", flush=True)
            r = await run_regime(client, name, headers, task)
            print(
                f"  tier={r.tier} model={r.model} "
                f"pass={r.test_passed} in={r.in_tokens} out={r.out_tokens} "
                f"cost=${r.cost_usd:.5f} latency={r.latency_s:.1f}s "
                f"err={r.error[:80]!r}"
            )
            results.append(r)

    md = render_markdown(task, results)
    print()
    print(md)
    if args.out:
        Path(args.out).write_text(md + "\n")
        print(f"\nwrote {args.out}", file=sys.stderr)

    # Exit 0 if router regime passed (so CI / scripting can gate on this).
    router = next((r for r in results if r.regime == "router"), None)
    return 0 if (router and router.test_passed) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main_async()))
