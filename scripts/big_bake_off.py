#!/usr/bin/env python3
"""Big bake-off: build the same app under four routing regimes, in four isolated directories,
driven by real `claude -p` sessions (not synthetic curl requests). Tracks token usage, wall
clock, and optionally `docker compose up`s the result for a smoke test.

Why drive via `claude -p`:
  * The frontier-tier overage gate at Anthropic rejects sparse Opus requests as 429 — only
    full Claude-Code-shaped requests (system prompt, tool list, cache_control) sail through.
    `claude -p` produces the right shape automatically.
  * Each invocation is its own agent loop with its own context window — exactly the
    "fresh subagent in an isolated directory" the spec called for.
  * Claude Code's `--output-format json` includes a `usage` block we can record.

Regimes:
  * **frontier_only** — `claude -p` direct to api.anthropic.com (no proxy). Subscription Opus.
  * **router**        — `claude -p` with `ANTHROPIC_BASE_URL=:9000` (the always-on proxy with
                        the classifier on). Each turn is routed by content.
  * **pure_oss**      — `claude -p` with `ANTHROPIC_BASE_URL=:9101` (a dedicated proxy spawned
                        for this run with `TIER_FORCE_TIER=mid`). Every turn goes to OSS.
  * **caveman**       — `claude -p` direct, with a CAVEMAN.md skill file in the run directory
                        telling the agent to be terse. Tests whether prompt-engineering
                        narrows the cost gap to OSS without changing the model.

For each regime we record: model, in/out tokens, cache reads/writes, wall clock, exit status,
and (if --docker is set) whether `docker compose up` brought the stack up on a probe port.

Usage:
    # The always-on systemd proxy (port 9000) handles `router`. The script spawns a transient
    # proxy on 9101 for `pure_oss` and tears it down at the end.
    uv run python scripts/big_bake_off.py \\
        --spec scripts/specs/budgeting_app.md \\
        --base-dir /home/k/bakeoff \\
        --regimes frontier_only router pure_oss caveman \\
        --docker
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Per-million-token list pricing for cost estimates. Subscription users effectively pay $0,
# but list pricing makes the comparison meaningful regardless of billing relationship.
PRICING: dict[str, dict[str, float]] = {
    "claude-opus-4-7": {"in": 15.00, "out": 75.00, "cache_read": 1.50, "cache_write": 18.75},
    "claude-sonnet-4-6": {"in": 3.00, "out": 15.00, "cache_read": 0.30, "cache_write": 3.75},
    "claude-haiku-4-5-20251001": {"in": 0.80, "out": 4.00, "cache_read": 0.08, "cache_write": 1.00},
    "qwen/qwen3-coder": {"in": 0.22, "out": 0.88, "cache_read": 0.0, "cache_write": 0.0},
    "qwen/qwen3-coder-next": {"in": 0.11, "out": 0.80, "cache_read": 0.0, "cache_write": 0.0},
    "qwen/qwen3-8b": {"in": 0.05, "out": 0.10, "cache_read": 0.0, "cache_write": 0.0},
    "deepseek/deepseek-v4-pro": {"in": 0.43, "out": 0.87, "cache_read": 0.0, "cache_write": 0.0},
    "deepseek/deepseek-v4-flash": {"in": 0.14, "out": 0.28, "cache_read": 0.0, "cache_write": 0.0},
    # Azure Foundry returns model id without provider prefix; same model, same price.
    "deepseek-v4-flash": {"in": 0.14, "out": 0.28, "cache_read": 0.0, "cache_write": 0.0},
    "deepseek-v4-pro": {"in": 0.43, "out": 0.87, "cache_read": 0.0, "cache_write": 0.0},
    "kimi-k2-6": {"in": 0.60, "out": 2.50, "cache_read": 0.0, "cache_write": 0.0},
    "Kimi-K2.6": {"in": 0.60, "out": 2.50, "cache_read": 0.0, "cache_write": 0.0},
    "z-ai/glm-4.7-flash": {"in": 0.06, "out": 0.40, "cache_read": 0.0, "cache_write": 0.0},
}

CAVEMAN_SKILL = """\
# Caveman Mode

This project runs in caveman mode. Optimize for token efficiency:

* No greetings, no preamble, no closing remarks. State results directly.
* No prose explanations of code unless explicitly asked.
* No code comments and no docstrings unless they encode a non-obvious invariant.
* No example usage, no tests, no print statements unless requested by the spec.
* Use existing files; don't create README/CONTRIBUTING/CHANGELOG/etc. unasked.
* Combine related changes into a single edit instead of many sequential ones.
* When you finish a task, stop. Don't propose follow-ups or "next steps".
"""


@dataclass
class RegimeConfig:
    name: str
    proxy_port: int | None = None  # None => no proxy, direct to Anthropic
    force_tier: str | None = None
    skill_files: dict[str, str] = field(default_factory=dict)


REGIMES: dict[str, RegimeConfig] = {
    # frontier_only: dedicated force-tier=frontier proxy on :9102 so that calls go through
    # OUR proxy (instead of direct to api.anthropic.com). This way we capture rate-limit
    # headers per call and accumulate subscription-rate samples — without that path,
    # frontier calls wouldn't show up in `tier subscription-rate` at all.
    "frontier_only": RegimeConfig("frontier_only", proxy_port=9102, force_tier="frontier"),
    "router": RegimeConfig("router", proxy_port=9000),
    "pure_oss": RegimeConfig("pure_oss", proxy_port=9101, force_tier="mid"),
    "caveman": RegimeConfig(
        "caveman",
        proxy_port=9103,
        force_tier="frontier",
        skill_files={"CLAUDE.md": CAVEMAN_SKILL},
    ),
}


@dataclass
class Result:
    regime: str
    run_dir: Path
    model: str = ""
    in_tokens: int = 0
    out_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    wall_seconds: float = 0.0
    claude_duration_ms: int = 0
    num_turns: int = 0
    exit_code: int | None = None
    is_error: bool = False
    error: str = ""
    artifacts_summary: str = ""
    docker_up: str = ""  # "skipped" | "ok" | "fail: <why>"


# ───────────── proxy lifecycle ─────────────


def boot_force_tier_proxy(port: int, force_tier: str) -> subprocess.Popen:
    env = os.environ.copy()
    env["TIER_PORT"] = str(port)
    env["TIER_FORCE_TIER"] = force_tier
    env["TIER_LOG_LEVEL"] = "warning"
    log = open(f"/tmp/tier-bakeoff-{port}.log", "w")
    proc = subprocess.Popen(
        ["uv", "run", "tier", "serve", "--port", str(port)],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,  # so we can kill the whole process group
    )
    # Wait for healthz.
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError(f"force-tier proxy on :{port} did not become healthy")


def kill_proxy(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=10)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass


# ───────────── single regime run ─────────────


def prepare_run_dir(
    base_dir: Path,
    regime: RegimeConfig,
    spec_text: str,
    fixtures_dir: Path | None = None,
) -> Path:
    run_dir = base_dir / regime.name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    (run_dir / "SPEC.md").write_text(spec_text)
    for filename, content in regime.skill_files.items():
        (run_dir / filename).write_text(content)
    # Copy user-provided real fixture files (real CSV exports, etc.) into the run dir's
    # `samples/` subfolder so each regime gets an identical copy. Spec references `samples/`.
    if fixtures_dir is not None:
        if not fixtures_dir.exists():
            raise FileNotFoundError(f"--fixtures-dir not found: {fixtures_dir}")
        dest = run_dir / "samples"
        shutil.copytree(fixtures_dir, dest)
    return run_dir


def _find_session_log(run_dir: Path) -> Path | None:
    """Find the claude session jsonl for this run dir. Sessions are stored under
    ~/.claude/projects/<encoded-cwd>/<uuid>.jsonl ."""
    project_dir_name = "-" + str(run_dir).strip("/").replace("/", "-").replace("_", "-")
    session_dir = Path.home() / ".claude" / "projects" / project_dir_name
    if not session_dir.exists():
        return None
    sessions = sorted(session_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    return sessions[0] if sessions else None


def _detect_tool_call_loop(session_path: Path, threshold: int) -> str | None:
    """Detect a tool-call loop in the session log. Four patterns trigger:

      (1) Same single tool call repeated `threshold` times in a row.
          Example (20260511 pure_oss iter 2): 51× identical
          `Read backend/main.py:175.0:50.0` after "Wasted call" responses.

      (2) Last `threshold` tool-bearing turns drawn from only ≤2 unique tool
          calls (A/B ping-pong). Example (20260511 pure_oss iter 3): two
          `docker compose exec` variants alternating with text reasoning.

      (3) Last 3 tool_results are InputValidationError or similar tool_use_error.
          Example (20260512 pure_oss iter 2): 8 consecutive `Write` calls with
          missing file_path/content. Catches Qwen's malformed-param failure
          mode upstream of the loop detector — kills in ~3 turns instead of 8+.

      (4) Last 3 tool_results contain the "Wasted call — file unchanged"
          system message. Catches the re-Read-after-no-op pattern that
          drove 20260511 pure_oss iter 2's 51× loop.

    Turns with 0 tool_use blocks are *skipped*, not reset — Qwen often
    emits pure-text "let me think" turns mid-loop and we don't want those
    to mask the loop. Turns with >1 tool_use (parallel calls) reset; those
    indicate forward motion.

    Returns a short description of the loop, or None.
    """
    _FAST_FAIL_N = 3  # consecutive errors or "Wasted call" before kill
    if not session_path.exists():
        return None
    try:
        text = session_path.read_text()
    except OSError:
        return None
    seen_msg_ids: set[str] = set()
    recent: list[tuple[str, str]] = []
    recent_results: list[tuple[bool, bool]] = []  # (is_error, is_wasted_call) per tool_result
    for line in text.splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        dtype = d.get("type")
        if dtype == "user":
            # Track tool_result events for fast-fail detection.
            msg = d.get("message", {}) or {}
            content = msg.get("content")
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict) or block.get("type") != "tool_result":
                        continue
                    is_err = bool(block.get("is_error"))
                    body = block.get("content", "")
                    if isinstance(body, list):
                        body = " ".join(
                            b.get("text", "") for b in body if isinstance(b, dict)
                        )
                    is_wasted = isinstance(body, str) and "Wasted call" in body
                    recent_results.append((is_err, is_wasted))
                    if len(recent_results) > _FAST_FAIL_N:
                        recent_results.pop(0)
            continue
        if dtype != "assistant":
            continue
        msg = d.get("message", {}) or {}
        mid = msg.get("id")
        if not mid or mid in seen_msg_ids:
            continue
        seen_msg_ids.add(mid)
        content = msg.get("content")
        if not isinstance(content, list):
            continue  # skip, don't reset — Qwen reuses msg ids across deltas
        tcs = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
        if not tcs:
            continue  # pure-text turn: skip without resetting
        if len(tcs) > 1:
            recent = []  # parallel tool calls: real forward motion, reset streak
            continue
        tc = tcs[0]
        sig = (
            str(tc.get("name", "")),
            json.dumps(tc.get("input", {}) or {}, sort_keys=True),
        )
        recent.append(sig)
        if len(recent) > threshold:
            recent.pop(0)
    # Fast-fail checks first — they fire on shorter windows than the loop detector.
    if len(recent_results) >= _FAST_FAIL_N:
        if all(r[0] for r in recent_results):
            return f"{_FAST_FAIL_N}+ consecutive tool_use_error responses (likely malformed params)"
        if all(r[1] for r in recent_results):
            return f"{_FAST_FAIL_N}+ consecutive 'Wasted call' responses (re-Read loop)"
    if len(recent) >= threshold:
        unique = {s for s in recent}
        if len(unique) == 1:
            name, inp = recent[0]
            return f"same tool call ({name}) repeated {threshold}+ times in a row: {inp[:160]}"
        if len(unique) == 2:
            names = "/".join(sorted({s[0] for s in unique}))
            return (
                f"A/B tool-call alternation ({names}) — last {threshold} tool turns "
                f"used only 2 unique calls"
            )
    return None


def run_regime(
    regime: RegimeConfig,
    run_dir: Path,
    prompt: str,
    claude_timeout_s: int,
    *,
    loop_threshold: int = 12,
    loop_check_interval_s: float = 30.0,
) -> Result:
    """Spawn `claude -p` for this regime in run_dir. While it runs, a watchdog thread
    polls the claude session log and SIGTERMs the subprocess if the same tool call
    repeats `loop_threshold` times in a row — see _detect_tool_call_loop. This caps
    wasted-token spend on OSS-loop failure modes.
    """
    import threading

    env = os.environ.copy()
    if regime.proxy_port is not None:
        env["ANTHROPIC_BASE_URL"] = f"http://127.0.0.1:{regime.proxy_port}"
    else:
        env.pop("ANTHROPIC_BASE_URL", None)

    rec = Result(regime=regime.name, run_dir=run_dir)

    cmd = [
        "claude",
        "-p",
        prompt,
        "--output-format",
        "json",
        "--dangerously-skip-permissions",
    ]
    print(f"[{regime.name}] cwd={run_dir} proxy={regime.proxy_port or 'direct'}", flush=True)
    start = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(run_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        stdin=subprocess.DEVNULL,
    )

    loop_detected: list[str] = []
    stop_watchdog = threading.Event()

    def _watchdog():
        """Poll the session log; if a loop is detected, SIGTERM the claude subprocess."""
        while not stop_watchdog.wait(loop_check_interval_s):
            if proc.poll() is not None:
                return
            session = _find_session_log(run_dir)
            if not session:
                continue
            why = _detect_tool_call_loop(session, threshold=loop_threshold)
            if why:
                loop_detected.append(why)
                print(f"[{regime.name}] WATCHDOG: aborting — {why}", flush=True)
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                return

    watchdog_thread = threading.Thread(target=_watchdog, daemon=True)
    watchdog_thread.start()

    try:
        stdout, stderr = proc.communicate(timeout=claude_timeout_s)
        rec.exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        rec.wall_seconds = time.perf_counter() - start
        rec.error = f"claude -p timed out after {claude_timeout_s}s"
        rec.is_error = True
        stop_watchdog.set()
        return rec
    finally:
        stop_watchdog.set()

    rec.wall_seconds = time.perf_counter() - start

    if loop_detected:
        rec.is_error = True
        rec.error = f"watchdog aborted: {loop_detected[0]}"
        return rec

    # Repackage stdout/stderr for the existing parser path below.
    class _CompletedProcessShim:
        def __init__(self, returncode, stdout, stderr):
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr

    result = _CompletedProcessShim(rec.exit_code, stdout, stderr)

    raw = result.stdout.strip() or result.stderr.strip()
    if not raw:
        rec.is_error = True
        rec.error = "no output from claude -p"
        return rec

    # claude -p with --output-format json prints a single JSON line at the end.
    parsed = None
    for line in reversed(raw.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                parsed = json.loads(line)
                break
            except json.JSONDecodeError:
                continue
    if parsed is None:
        rec.is_error = True
        rec.error = f"could not parse claude -p output: {raw[:300]}"
        return rec

    rec.is_error = bool(parsed.get("is_error"))
    rec.claude_duration_ms = int(parsed.get("duration_ms") or 0)
    rec.num_turns = int(parsed.get("num_turns") or 0)
    if "model" in parsed:
        rec.model = str(parsed["model"])

    usage = parsed.get("usage") or {}
    rec.in_tokens = int(usage.get("input_tokens") or 0)
    rec.out_tokens = int(usage.get("output_tokens") or 0)
    rec.cache_read_tokens = int(usage.get("cache_read_input_tokens") or 0)
    rec.cache_write_tokens = int(usage.get("cache_creation_input_tokens") or 0)

    # If claude -p didn't tag a model (e.g. OSS path produces an OpenRouter model id we don't
    # see directly in claude's output), fall back to whatever model the proxy reported via its
    # session log so pricing isn't silently zero.
    if not rec.model:
        rec.model = _infer_model_from_session(run_dir)
    rec.cost_usd = price_call(
        rec.model, rec.in_tokens, rec.out_tokens, rec.cache_read_tokens, rec.cache_write_tokens
    )

    rec.artifacts_summary = summarize_artifacts(run_dir)

    if rec.is_error:
        rec.error = str(parsed.get("result") or parsed.get("error") or "claude reported is_error")
    return rec


def price_call(model: str, in_tok: int, out_tok: int, cr_tok: int, cw_tok: int) -> float:
    p = PRICING.get(model)
    if not p:
        for k, v in PRICING.items():
            if model.startswith(k):
                p = v
                break
    if not p:
        return 0.0
    return (
        in_tok * p["in"]
        + out_tok * p["out"]
        + cr_tok * p.get("cache_read", 0.0)
        + cw_tok * p.get("cache_write", 0.0)
    ) / 1_000_000


def summarize_artifacts(run_dir: Path) -> str:
    files = sorted(p.relative_to(run_dir) for p in run_dir.rglob("*") if p.is_file())
    files = [f for f in files if not any(seg in str(f) for seg in (".git/", "node_modules/", "__pycache__/", ".pyc"))]
    return f"{len(files)} files; top: " + ", ".join(str(f) for f in files[:8])


def _archive_previous_regimes(
    base_dir: Path, regime_names: list[str], current_index: int
) -> list[Path]:
    """Move all previously-completed regime dirs out of base_dir BEFORE the next regime
    starts, so the next agent — which has Bash/Read access to the filesystem — can't list
    siblings. The archive lives outside base_dir entirely (sibling timestamp under
    `.bakeoff-archive/`), so even an `ls ../` inside the run dir won't reveal them.
    Returns the list of archived destination paths.
    """
    if current_index == 0:
        return []
    archive_root = base_dir.parent.parent / ".bakeoff-archive" / base_dir.name
    archive_root.mkdir(parents=True, exist_ok=True)
    moved: list[Path] = []
    for prev in regime_names[:current_index]:
        prev_run = base_dir / prev
        if prev_run.exists():
            dest = archive_root / prev
            if dest.exists():
                shutil.rmtree(dest)
            shutil.move(str(prev_run), str(dest))
            moved.append(dest)
        prev_zip = base_dir / f"{prev}.zip"
        if prev_zip.exists():
            shutil.move(str(prev_zip), str(archive_root / prev_zip.name))
    return moved


def _zip_run_dir(run_dir: Path, dest: Path) -> Path:
    """Zip a regime's run dir, stripping Python build droppings first. Returns dest path."""
    import zipfile

    if dest.exists():
        dest.unlink()
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(run_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(run_dir)
            if any(seg in str(rel) for seg in ("__pycache__/", ".pyc", ".git/", "node_modules/")):
                continue
            zf.write(p, arcname=rel)
    return dest


def _infer_model_from_session(run_dir: Path) -> str:
    """Read the most recent assistant message's model field from claude's session log."""
    project_dir_name = "-" + str(run_dir).strip("/").replace("/", "-").replace("_", "-")
    session_dir = Path.home() / ".claude" / "projects" / project_dir_name
    if not session_dir.exists():
        return ""
    sessions = sorted(session_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in sessions[:1]:
        last_model = ""
        for line in path.read_text().splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("type") == "assistant":
                m = d.get("message", {}).get("model")
                if m:
                    last_model = m
        if last_model:
            return last_model
    return ""


# ───────────── docker compose smoke test ─────────────


def docker_smoke_test(run_dir: Path, port: int, deadline_s: int = 90) -> str:
    compose = next(
        (p for p in [run_dir / "docker-compose.yml", run_dir / "compose.yaml"] if p.exists()),
        None,
    )
    if not compose:
        return "skipped (no compose file)"

    env = os.environ.copy()
    project_name = f"bake_{run_dir.name}_{int(time.time())}"
    env["COMPOSE_PROJECT_NAME"] = project_name

    try:
        r = subprocess.run(
            ["docker", "compose", "-f", str(compose), "up", "-d", "--build"],
            cwd=str(run_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        return "fail: docker compose up timed out"
    if r.returncode != 0:
        return f"fail: docker compose up exit {r.returncode}: {r.stderr.strip()[:200]}"

    # Probe: try the discovered port that compose maps. This is best-effort — different stacks
    # publish different ports. We poll any port the agent assigned.
    deadline = time.time() + deadline_s
    last_err = ""
    while time.time() < deadline:
        ps = subprocess.run(
            ["docker", "compose", "-f", str(compose), "ps", "--format", "json"],
            cwd=str(run_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        try:
            services = [json.loads(line) for line in ps.stdout.splitlines() if line.strip()]
        except json.JSONDecodeError:
            services = []
        ports = []
        for svc in services:
            pubs = svc.get("Publishers") or []
            for pub in pubs:
                p = pub.get("PublishedPort")
                if p:
                    ports.append(int(p))
        if ports:
            for p in ports:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{p}/", timeout=3) as resp:
                        if 200 <= resp.status < 500:
                            subprocess.run(
                                ["docker", "compose", "-f", str(compose), "down", "-v"],
                                cwd=str(run_dir),
                                env=env,
                                capture_output=True,
                                timeout=60,
                            )
                            return f"ok (probe :{p} status {resp.status})"
                except Exception as e:
                    last_err = str(e)
        time.sleep(2)
    subprocess.run(
        ["docker", "compose", "-f", str(compose), "down", "-v"],
        cwd=str(run_dir),
        env=env,
        capture_output=True,
        timeout=60,
    )
    return f"fail: no service responded on probed ports (last_err={last_err[:80]})"


# ───────────── reporting ─────────────


def render_report(spec_path: Path, results: list[Result]) -> str:
    lines: list[str] = []
    lines.append(f"# Big bake-off — {spec_path.name}")
    lines.append(f"_{datetime.now().isoformat(timespec='seconds')}_\n")
    lines.append("| regime | model | turns | in_tok | out_tok | cache_r | cache_w | cost | wall | docker |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in results:
        if r.is_error:
            lines.append(
                f"| {r.regime} | ERR | - | - | - | - | - | - | "
                f"{r.wall_seconds:.0f}s | - |"
            )
            continue
        lines.append(
            f"| {r.regime} | {(r.model or '?')[:30]} | {r.num_turns} | "
            f"{r.in_tokens} | {r.out_tokens} | {r.cache_read_tokens} | {r.cache_write_tokens} | "
            f"${r.cost_usd:.4f} | {r.wall_seconds:.0f}s | {r.docker_up or '-'} |"
        )

    lines.append("\n## per-regime detail\n")
    for r in results:
        lines.append(f"### {r.regime}")
        lines.append(f"- run dir: `{r.run_dir}`")
        lines.append(f"- artifacts: {r.artifacts_summary or '(none)'}")
        if r.error:
            lines.append(f"- error: `{r.error[:300]}`")
        lines.append("")

    front = next((r for r in results if r.regime == "frontier_only" and not r.is_error), None)
    router = next((r for r in results if r.regime == "router" and not r.is_error), None)
    if front and router and front.cost_usd > 0:
        savings = (1 - router.cost_usd / front.cost_usd) * 100
        lines.append(f"\n**router vs frontier_only:** {savings:.1f}% cost reduction")
        if front.wall_seconds > 0:
            lines.append(
                f"**latency ratio:** router is {router.wall_seconds/front.wall_seconds:.2f}x "
                f"frontier_only's wall time"
            )
    return "\n".join(lines)


# ───────────── main ─────────────


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--spec", required=True, help="Path to the spec markdown file (the prompt).")
    parser.add_argument(
        "--base-dir",
        default="/home/k/bakeoff",
        help="Where to create per-mode run dirs.",
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        choices=list(REGIMES.keys()),
        default=list(REGIMES.keys()),
    )
    parser.add_argument(
        "--claude-timeout",
        type=int,
        default=2400,
        help="Per-regime timeout in seconds (default 40 min).",
    )
    parser.add_argument(
        "--fixtures-dir",
        default=None,
        help="A directory of real input files (e.g. CSV exports) to copy into each run "
        "dir's samples/ subfolder before claude starts. The spec references samples/. "
        "Same files for every regime so the comparison is apples-to-apples.",
    )
    parser.add_argument(
        "--docker", action="store_true", help="Try `docker compose up` after each run."
    )
    parser.add_argument(
        "--zip-results",
        action="store_true",
        help="After each regime completes, strip __pycache__/.pyc, then zip the run dir to "
        "<base>/<mode>.zip. The unzipped dir is left in place for inspection.",
    )
    # Ralph-mode flags
    parser.add_argument(
        "--ralph",
        action="store_true",
        help="Run each regime as a ralph-loop instead of a single-shot build. Requires "
        "--prd and --check-script. Each regime gets its own scaffolded git repo and "
        "claude -p is spawned repeatedly until prd.json stories all pass.",
    )
    parser.add_argument(
        "--prd",
        default=None,
        help="Path to a ralph-format prd.json. Required with --ralph.",
    )
    parser.add_argument(
        "--check-script",
        default=None,
        help="Path to the project quality-check bash script (executable). Copied into each "
        "ralph run dir as `budgeting_app_check.sh`. Required with --ralph.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=12,
        help="Maximum ralph iterations per regime before giving up (default 12).",
    )
    parser.add_argument(
        "--max-wall-per-regime",
        type=int,
        default=7200,
        help="Maximum cumulative wall seconds per regime in ralph mode (default 7200 = 2h).",
    )
    parser.add_argument(
        "--stall-iterations",
        type=int,
        default=4,
        help="Abort a regime's ralph loop if this many consecutive iterations pass with no "
        "new stories marked passes=true (default 4).",
    )
    parser.add_argument(
        "--continue-run-dir",
        default=None,
        help="Resume a previous ralph run by pointing at an existing <regime> run directory "
        "(e.g. /home/k/bakeoff/20260514-093614/pure_oss). Skips fresh scaffolding so the "
        "agent picks up from the existing git history + progress.txt + prd.json state. "
        "Use with --regimes <name> matching the run dir's leaf. Implies --ralph.",
    )
    args = parser.parse_args()

    if not shutil.which("claude"):
        print("claude binary not on PATH", file=sys.stderr)
        return 2

    if args.ralph:
        if not args.prd or not args.check_script:
            print("--ralph requires both --prd and --check-script", file=sys.stderr)
            return 2
        prd_path = Path(args.prd).resolve()
        check_script_path = Path(args.check_script).resolve()
        if not prd_path.exists():
            print(f"--prd file not found: {prd_path}", file=sys.stderr)
            return 2
        if not check_script_path.exists():
            print(f"--check-script not found: {check_script_path}", file=sys.stderr)
            return 2

    spec_path = Path(args.spec).resolve()
    if not spec_path.exists():
        print(f"spec not found: {spec_path}", file=sys.stderr)
        return 2
    spec_text = spec_path.read_text()

    if args.continue_run_dir:
        # Continuation mode: reuse the existing run dir as-is.
        continue_path = Path(args.continue_run_dir).resolve()
        if not (continue_path / ".git").is_dir():
            print(f"--continue-run-dir not a git repo: {continue_path}", file=sys.stderr)
            return 2
        if continue_path.name not in args.regimes:
            print(
                f"--continue-run-dir leaf {continue_path.name!r} must be in --regimes "
                f"{args.regimes}",
                file=sys.stderr,
            )
            return 2
        base_dir = continue_path.parent
        print(f"continuing in: {continue_path} (base={base_dir})", flush=True)
    else:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base_dir = Path(args.base_dir) / timestamp
        base_dir.mkdir(parents=True, exist_ok=True)
        print(f"runs in: {base_dir}", flush=True)

    # Boot any force-tier proxies that aren't already running.
    transient_proxies: list[subprocess.Popen] = []
    try:
        for name in args.regimes:
            cfg = REGIMES[name]
            if cfg.proxy_port and cfg.force_tier:
                print(
                    f"[setup] booting force-tier={cfg.force_tier} proxy on :{cfg.proxy_port}",
                    flush=True,
                )
                transient_proxies.append(boot_force_tier_proxy(cfg.proxy_port, cfg.force_tier))

        # Compose the prompt: tell Claude to read SPEC.md and build the project in CWD,
        # with hard isolation so different regimes can't peek at each other's work.
        prompt = (
            "Read SPEC.md in the current directory and build the project it describes, in this "
            "directory. Use whatever stack you think is best subject to the spec's constraints. "
            "When you're done, the project must be runnable with `docker compose up` from this "
            "directory. Don't ask clarifying questions — make sensible defaults if anything is "
            "ambiguous. Stop when the project is complete.\n\n"
            "ISOLATION RULES (strict):\n"
            "  * Do all your work strictly inside the current working directory.\n"
            "  * Do NOT read from, write to, or list any path outside cwd. This includes "
            "/home/k/, /tmp/, sibling directories, and any other location.\n"
            "  * Do NOT reference, glance at, or copy from previous bake-off runs or other "
            "regimes' output directories.\n"
            "  * The only inputs you get are SPEC.md and whatever is in samples/.\n"
            "  * The only outputs are files you create inside cwd."
        )

        results: list[Result] = []
        fixtures_dir = Path(args.fixtures_dir).resolve() if args.fixtures_dir else None
        if fixtures_dir is not None:
            print(f"[setup] fixtures from {fixtures_dir} will be copied into each run's samples/", flush=True)

        # Ralph mode dispatches to the iteration loop instead of single-shot.
        if args.ralph:
            import ralph_mode  # local import to keep single-shot path free of overhead

            def _tear_down_prev_regime(prev_run_dir: Path) -> None:
                """`docker compose down` the previous regime's stack so the next regime
                doesn't fight for ports :8000/:8080 (seen in 20260511: frontier_only's
                iter 1 lost ~3 min cleaning up pure_oss containers)."""
                compose = prev_run_dir / "docker-compose.yml"
                if not compose.exists():
                    return
                try:
                    subprocess.run(
                        ["docker", "compose", "down", "--remove-orphans", "-v"],
                        cwd=str(prev_run_dir),
                        timeout=60,
                        capture_output=True,
                    )
                    print(f"[teardown] docker compose down in {prev_run_dir.name}", flush=True)
                except (subprocess.TimeoutExpired, FileNotFoundError) as e:
                    print(f"[teardown] WARN: {prev_run_dir.name}: {e}", flush=True)

            ralph_results: list[ralph_mode.RalphRunResult] = []
            for i, name in enumerate(args.regimes):
                cfg = REGIMES[name]
                if args.continue_run_dir:
                    # Skip teardown, archive, and rescaffold — reuse the existing run dir.
                    run_dir = Path(args.continue_run_dir).resolve()
                    print(f"[setup] resuming existing run dir {run_dir}", flush=True)
                else:
                    # Tear down the previous regime's containers before archiving.
                    if i > 0:
                        prev_name = args.regimes[i - 1]
                        prev_dir = base_dir / prev_name
                        if prev_dir.exists():
                            _tear_down_prev_regime(prev_dir)
                    archived = _archive_previous_regimes(base_dir, args.regimes, i)
                    for d in archived:
                        print(f"[setup] archived previous run -> {d}", flush=True)
                    run_dir = ralph_mode.prepare_ralph_run_dir(
                        base_dir,
                        regime_name=cfg.name,
                        spec_md_path=spec_path,
                        prd_json_path=prd_path,
                        check_script_path=check_script_path,
                        fixtures_dir=fixtures_dir,
                        extra_skill_files=cfg.skill_files,
                    )
                rr = ralph_mode.run_ralph_loop(
                    regime_name=cfg.name,
                    run_dir=run_dir,
                    proxy_port=cfg.proxy_port,
                    max_iterations=args.max_iterations,
                    claude_timeout_per_iter_s=args.claude_timeout,
                    max_total_wall_seconds=args.max_wall_per_regime,
                    price_fn=price_call,
                    stall_iterations=args.stall_iterations,
                )
                if args.zip_results:
                    zip_path = _zip_run_dir(run_dir, base_dir / f"{name}.zip")
                    print(f"[{name}] zipped -> {zip_path}", flush=True)
                ralph_results.append(rr)
                print(
                    f"[ralph {name}] DONE: terminated={rr.terminated} "
                    f"{rr.final_pass_count}/{rr.total_stories} stories passing, "
                    f"{len(rr.iterations)} iters, ${rr.total_cost_usd:.4f}, "
                    f"{rr.total_wall_seconds:.0f}s",
                    flush=True,
                )

            report = ralph_mode.render_ralph_report(ralph_results)
            report_path = base_dir / "REPORT.md"
            report_path.write_text(report + "\n")
            print()
            print(report)
            print(f"\nfull report: {report_path}", file=sys.stderr)
            return 0

        for i, name in enumerate(args.regimes):
            cfg = REGIMES[name]
            # Hide all previously-completed regime dirs (and their zips) before this
            # regime starts. They get moved to ../.bakeoff-archive/<ts>/<prev>/ so this
            # agent sees only its own freshly-prepared dir under base_dir.
            archived = _archive_previous_regimes(base_dir, args.regimes, i)
            for d in archived:
                print(f"[setup] archived previous run -> {d}", flush=True)
            run_dir = prepare_run_dir(base_dir, cfg, spec_text, fixtures_dir=fixtures_dir)
            r = run_regime(cfg, run_dir, prompt, args.claude_timeout)
            if args.docker and not r.is_error:
                print(f"[{name}] docker compose up...", flush=True)
                r.docker_up = docker_smoke_test(run_dir, port=8000 + len(results))
            elif args.docker:
                r.docker_up = "skipped (claude errored)"

            if args.zip_results:
                zip_path = _zip_run_dir(run_dir, base_dir / f"{name}.zip")
                print(f"[{name}] zipped -> {zip_path}", flush=True)
            print(
                f"  done: model={r.model or '?'} turns={r.num_turns} in={r.in_tokens} "
                f"out={r.out_tokens} cost=${r.cost_usd:.4f} wall={r.wall_seconds:.0f}s "
                f"docker={r.docker_up or '-'} err={r.error[:60]!r}",
                flush=True,
            )
            results.append(r)

        report = render_report(spec_path, results)
        report_path = base_dir / "REPORT.md"
        report_path.write_text(report + "\n")
        print()
        print(report)
        print(f"\nfull report: {report_path}", file=sys.stderr)
        return 0
    finally:
        for p in transient_proxies:
            kill_proxy(p)


if __name__ == "__main__":
    sys.exit(main())
