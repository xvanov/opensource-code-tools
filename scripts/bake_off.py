#!/usr/bin/env python3
"""Bake-off harness: run the same prompt through several routing regimes and tally cost,
tokens, latency, and (optionally) test pass rate.

Two ways to drive it:

  * Task file with automated grading (regression-style):
        uv run python scripts/bake_off.py --task scripts/tasks/fibonacci.yaml

  * One-shot ad-hoc prompt (no test, you eyeball the responses):
        uv run python scripts/bake_off.py --prompt "Write a Python TODO app skeleton."

Five regimes ship by default; pick a subset with --regimes:

  frontier_only   — every call to the subscription/Opus tier (no escalation).
  caveman         — frontier tier + a "be terse" system prompt prefix; no router/escalation.
                    Tests whether prompt-engineering alone narrows the cost gap to OSS.
  router          — natural classifier verdict, full escalation enabled.
  pure_oss        — pinned to mid tier, escalation disabled — Anthropic is never called.
  mid_only        — pinned to mid tier (escalation off too).
  low_only        — pinned to low tier (escalation off too).

For "pinned" regimes we set X-Tier-Max-Escalations: 0 so a weak-tier failure surfaces as a
failure in the comparison, instead of being silently masked by the router falling back to
frontier.
"""
from __future__ import annotations

import argparse
import asyncio
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import yaml

# Per-million-token pricing (USD). Frontier numbers are list price; subscription users effectively
# pay zero per call until they hit limits, but for an apples-to-apples cost comparison we use
# list price so the bake-off says something meaningful regardless of billing relationship.
PRICING: dict[str, dict[str, float]] = {
    "claude-opus-4-7": {"in": 15.00, "out": 75.00},
    "claude-sonnet-4-6": {"in": 3.00, "out": 15.00},
    "claude-haiku-4-5-20251001": {"in": 0.80, "out": 4.00},
    "qwen/qwen3-coder": {"in": 0.22, "out": 0.88},
    "qwen/qwen3-8b": {"in": 0.05, "out": 0.10},
    "qwen/qwen-2.5-7b-instruct": {"in": 0.04, "out": 0.10},
}

# A short, neutral system prompt for the caveman regime. Mirrors what someone might paste into
# a Claude Code skill: tells the model to be terse without changing the actual task.
CAVEMAN_SYSTEM = textwrap.dedent("""\
    You are a token-frugal coding assistant. Optimize for information density, not warmth.
    Strict output rules:
      * No greetings, no preamble, no closing remarks.
      * No prose explanations of the code unless the user explicitly asked for them.
      * No code comments. No docstrings. No type-stub blocks.
      * No example usage, no tests, no print statements unless requested.
      * For the requested artifact, emit ONLY the artifact (e.g. a single fenced code block).
""")


# regime_name -> (extra request headers, extra request body fragments)
@dataclass(frozen=True)
class RegimeSpec:
    name: str
    headers: dict[str, str]
    body_extras: dict[str, object]


REGIMES: list[RegimeSpec] = [
    RegimeSpec("frontier_only", {"x-tier": "frontier", "x-tier-max-escalations": "0"}, {}),
    RegimeSpec(
        "caveman",
        {"x-tier": "frontier", "x-tier-max-escalations": "0"},
        {"system": CAVEMAN_SYSTEM},
    ),
    RegimeSpec("router", {}, {}),
    RegimeSpec("pure_oss", {"x-tier": "mid", "x-tier-max-escalations": "0"}, {}),
    RegimeSpec("mid_only", {"x-tier": "mid", "x-tier-max-escalations": "0"}, {}),
    RegimeSpec("low_only", {"x-tier": "low", "x-tier-max-escalations": "0"}, {}),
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
    test_passed: bool | None = None  # None means "no test was run"
    test_output: str = ""
    response_text: str = ""
    error: str = ""
    escalations: int = 0


# ───────────── pricing ─────────────


def price_call(model: str, in_tok: int, out_tok: int) -> float:
    p = PRICING.get(model)
    if not p:
        for k, v in PRICING.items():
            if model.startswith(k):
                p = v
                break
    if not p:
        return 0.0
    return (in_tok * p["in"] + out_tok * p["out"]) / 1_000_000


# ───────────── code extraction + test execution ─────────────


def extract_code(response_text: str, language: str) -> str | None:
    lang_pattern = rf"```{re.escape(language)}\s*\n(.*?)```"
    m = re.search(lang_pattern, response_text, re.DOTALL)
    if m:
        return m.group(1).rstrip()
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
    client: httpx.AsyncClient, regime: RegimeSpec, task: dict
) -> Result:
    body: dict[str, object] = {
        "model": "claude-opus-4-7",  # routed away from for non-frontier regimes
        "max_tokens": int(task.get("max_tokens", 2000)),
        "messages": [{"role": "user", "content": task["prompt"]}],
    }
    body.update(regime.body_extras)
    full_headers = {
        "content-type": "application/json",
        "anthropic-version": "2023-06-01",
        **regime.headers,
    }

    rec = Result(regime=regime.name)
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

    try:
        payload = resp.json()
    except ValueError:
        rec.error = "non-JSON response body"
        return rec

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
    if task.get("test"):
        rec.test_passed, rec.test_output = grade(rec.response_text, task)
    return rec


# ───────────── reporting ─────────────


def render_markdown(task: dict, results: list[Result], *, show_responses: bool) -> str:
    lines: list[str] = []
    lines.append(f"# Bake-off: {task.get('name', '<unnamed>')}\n")
    has_test = bool(task.get("test"))
    if has_test:
        lines.append(
            "| regime | tier | model | pass | in_tok | out_tok | cost (USD) | latency |"
        )
        lines.append("|---|---|---|---|---:|---:|---:|---:|")
    else:
        lines.append("| regime | tier | model | in_tok | out_tok | cost (USD) | latency |")
        lines.append("|---|---|---|---:|---:|---:|---:|")

    for r in results:
        if r.error:
            cells = [
                r.regime, r.tier or "-", (r.model or "-")[:32],
                *(("ERR",) if has_test else ()),
                "-", "-", "-", f"{r.latency_s:.1f}s",
            ]
        else:
            pass_cell = ("PASS" if r.test_passed else "FAIL") if has_test else None
            cells = [
                r.regime, r.tier or "-", (r.model or "-")[:32],
                *((pass_cell,) if has_test else ()),
                str(r.in_tokens), str(r.out_tokens),
                f"${r.cost_usd:.5f}", f"{r.latency_s:.1f}s",
            ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    front = next((r for r in results if r.regime == "frontier_only" and not r.error), None)
    router = next((r for r in results if r.regime == "router" and not r.error), None)
    if front and router and front.cost_usd > 0:
        savings = (1 - router.cost_usd / front.cost_usd) * 100
        lines.append(f"**router vs frontier_only:** {savings:.1f}% cost reduction")
        if has_test and front.test_passed != router.test_passed:
            lines.append(
                f"⚠ quality mismatch: frontier_only={front.test_passed} router={router.test_passed}"
            )
        speedup = front.latency_s / router.latency_s if router.latency_s else 0
        lines.append(f"**latency ratio (router / frontier_only):** {1/speedup:.2f}x")

    caveman = next((r for r in results if r.regime == "caveman" and not r.error), None)
    if front and caveman and front.cost_usd > 0:
        savings = (1 - caveman.cost_usd / front.cost_usd) * 100
        lines.append(f"**caveman vs frontier_only:** {savings:.1f}% cost reduction (prompt-only)")

    errors = [r for r in results if r.error]
    if errors:
        lines.append("\n## errors\n")
        for r in errors:
            lines.append(f"- **{r.regime}** ({r.tier or '?'}): `{r.error[:300]}`")

    if show_responses:
        lines.append("\n## responses (first 1200 chars each)\n")
        for r in results:
            if r.response_text:
                preview = r.response_text[:1200]
                lines.append(f"### {r.regime}  ·  {r.tier}  ·  {r.model}")
                lines.append("```")
                lines.append(preview)
                if len(r.response_text) > 1200:
                    lines.append(f"... [+{len(r.response_text)-1200} chars]")
                lines.append("```")

    return "\n".join(lines)


# ───────────── main ─────────────


async def main_async() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--task", help="Path to a task YAML file (with grading).")
    src.add_argument(
        "--prompt", help="Run an ad-hoc one-shot prompt (no grading; print response previews)."
    )
    parser.add_argument(
        "--max-tokens", type=int, default=2000, help="max_tokens (only with --prompt)."
    )
    parser.add_argument("--proxy", default="http://localhost:9000", help="Tier proxy base URL.")
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=None,
        help="Subset of regime names to run (default: all).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional path to write the markdown report. Defaults to stdout only.",
    )
    parser.add_argument(
        "--no-responses",
        action="store_true",
        help="Skip printing response previews even in --prompt mode.",
    )
    args = parser.parse_args()

    if args.task:
        task = yaml.safe_load(Path(args.task).read_text())
    else:
        task = {"name": "ad-hoc prompt", "prompt": args.prompt, "max_tokens": args.max_tokens}

    selected = (
        REGIMES
        if not args.regimes
        else [r for r in REGIMES if r.name in set(args.regimes)]
    )

    if not selected:
        print("no regimes selected", file=sys.stderr)
        return 2

    show_responses = not args.no_responses and not args.task

    async with httpx.AsyncClient(
        base_url=args.proxy, timeout=httpx.Timeout(600.0, connect=10)
    ) as client:
        try:
            r = await client.get("/healthz", timeout=5.0)
            r.raise_for_status()
        except Exception as e:
            print(f"proxy not reachable at {args.proxy}: {e}", file=sys.stderr)
            return 2

        results: list[Result] = []
        for regime in selected:
            print(f"running {regime.name}...", flush=True)
            r = await run_regime(client, regime, task)
            test_str = ""
            if r.test_passed is not None:
                test_str = f"pass={r.test_passed} "
            print(
                f"  tier={r.tier or '?'} model={r.model or '?'} {test_str}"
                f"in={r.in_tokens} out={r.out_tokens} "
                f"cost=${r.cost_usd:.5f} latency={r.latency_s:.1f}s "
                f"err={r.error[:80]!r}"
            )
            results.append(r)

    md = render_markdown(task, results, show_responses=show_responses)
    print()
    print(md)
    if args.out:
        Path(args.out).write_text(md + "\n")
        print(f"\nwrote {args.out}", file=sys.stderr)

    if task.get("test"):
        router = next((r for r in results if r.regime == "router"), None)
        return 0 if (router and router.test_passed) else 1
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main_async()))
