"""Ralph-loop mode for the bake-off harness.

Ralph (https://github.com/snarktank/ralph) runs an autonomous agent in a loop. Each
iteration spawns a fresh `claude -p` with clean context, the agent picks the highest-
priority unfinished story from `prd.json`, implements it, runs a quality check, commits
on pass, marks the story passes=true, and appends learnings to `progress.txt`. The loop
ends when all stories pass OR the agent outputs `<promise>COMPLETE</promise>` OR a max-
iteration cap is hit.

This module owns:
  * prepare_ralph_run_dir(): scaffold the run dir with PRD + CLAUDE.md + check.sh +
    progress.txt + samples + `git init` + initial commit.
  * run_ralph_loop(): execute the iteration loop until termination, returning per-
    iteration accounting.
  * render_ralph_report(): markdown summary for the bake-off harness.

Designed so each regime (frontier_only / pure_oss / etc.) runs its own ralph loop in its
own isolated dir with its own git repo. The repos never share history.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

# ────────────────────────────────────────────────────────────────────────────────
# Ralph CLAUDE.md — the prompt the agent reads from cwd on every iteration. Sourced
# verbatim from https://github.com/snarktank/ralph/blob/main/CLAUDE.md (May 2026).
# Lightly extended with our project-specific quality-check command at the end.
# ────────────────────────────────────────────────────────────────────────────────
RALPH_CLAUDE_MD = """\
# Ralph Agent Instructions

You are an autonomous coding agent working on a software project.

## Your Task

1. Read the PRD at `prd.json` (in the same directory as this file)
2. Read the progress log at `progress.txt` (check Codebase Patterns section first)
3. Check you're on the correct branch from PRD `branchName`. If not, check it out or create from main.
4. Pick the **highest priority** user story where `passes: false`
5. Implement that single user story
6. Run quality checks via `./budgeting_app_check.sh` (the project's gate script)
7. Update CLAUDE.md files if you discover reusable patterns (see below)
8. If checks pass, commit ALL changes with message: `feat: [Story ID] - [Story Title]`
9. Update prd.json to set `passes: true` for the completed story
10. Append your progress to `progress.txt`

## Progress Report Format

APPEND to progress.txt (never replace, always append):
```
## [Date/Time] - [Story ID]
- What was implemented
- Files changed
- **Learnings for future iterations:**
  - Patterns discovered (e.g., "this codebase uses X for Y")
  - Gotchas encountered (e.g., "don't forget to update Z when changing W")
  - Useful context (e.g., "the evaluation panel is in component X")
---
```

The learnings section is critical — it helps future iterations avoid repeating mistakes
and understand the codebase better.

## Consolidate Patterns

If you discover a **reusable pattern** that future iterations should know, add it to the
`## Codebase Patterns` section at the TOP of progress.txt (create it if it doesn't exist).
This section should consolidate the most important learnings observed in THIS codebase.

The entries you write must be specific facts you have just confirmed about *this*
project (file names, schema choices, library quirks you hit). Do NOT copy generic
template examples. If you haven't actually discovered a reusable pattern this
iteration, leave the section unchanged — empty is fine.

## Quality Requirements

- ALL commits must pass `./budgeting_app_check.sh` (the project's quality gate).
  The script's default mode is "quick" — it brings up docker compose and confirms the
  backend `/api/health` endpoint responds. Run that mode each iteration.
- **Only run quick mode.** Do NOT run `./budgeting_app_check.sh --full` during an
  iteration. The harness grades full mode at end-of-run; running it mid-iteration
  wastes the iteration budget and is NOT required for commit.
- **The moment quick mode passes, COMMIT and STOP.** As soon as you see
  `quick check passed`, in this exact order:
    1. Update `prd.json`: set `passes: true` for the story you just implemented.
    2. APPEND your learnings to `progress.txt` (format above — never skip this).
    3. `git add -A && git commit -m "feat: <story-id> - <story-title>"`
    4. End your response.
  Do NOT keep iterating "to be sure". Do NOT run additional checks. The next
  ralph iteration will pick up the next story.
- Do NOT commit broken code. If the quick gate fails, fix the issue or revert
  your changes before exiting.
- If you receive a `Wasted call — file unchanged since your last Read` response,
  do NOT re-issue that Read. The file truly hasn't changed; use the content
  from your earlier read in this conversation.
- Keep changes focused and minimal.
- Follow existing code patterns.

## Stop Condition

After committing your story:
1. Read `prd.json` one more time.
2. Count how many stories have `passes: true`. Compare to the total story count.
3. ONLY if EVERY single story has `passes: true`, reply with:
   <promise>COMPLETE</promise>
4. If even ONE story still has `passes: false`, you MUST NOT emit `COMPLETE`.
   Just end your response — the next iteration will pick up the next story.

The harness verifies your claim against `prd.json`. A false COMPLETE is logged
and ignored; the loop continues anyway. Don't bother claiming early.

## Important

- Work on ONE story per iteration
- Commit frequently
- Keep CI green
- Read the Codebase Patterns section in progress.txt before starting
- The SPEC.md file in this directory has additional context on the project — read it
  for clarification, but the authoritative checklist is prd.json.
"""

# The user-prompt passed to claude -p on every iteration. The heavy lifting is in
# CLAUDE.md which claude reads automatically from cwd.
RALPH_ITERATION_USER_PROMPT = (
    "Begin this iteration. Follow CLAUDE.md exactly: read prd.json and progress.txt, "
    "pick the highest-priority story with passes=false, implement it, run "
    "`./budgeting_app_check.sh` as the quality gate, commit if it passes, and update "
    "prd.json + progress.txt. Output `<promise>COMPLETE</promise>` only if EVERY story "
    "has passes=true."
)


@dataclass
class IterationResult:
    iter_n: int
    wall_seconds: float
    in_tokens: int = 0
    out_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0
    cost_usd: float = 0.0
    model: str = ""
    stories_passing_after: int = 0
    new_stories_passed: list[str] = field(default_factory=list)
    git_commit_made: bool = False
    git_commit_sha: str = ""
    git_commit_message: str = ""
    promise_complete: bool = False
    exit_code: int | None = None
    error: str = ""


@dataclass
class RalphRunResult:
    regime: str
    run_dir: Path
    iterations: list[IterationResult] = field(default_factory=list)
    terminated: str = ""  # "converged" | "promise_complete" | "max_iters" | "wall_budget" | "errored"
    final_pass_count: int = 0
    total_stories: int = 0
    total_in_tokens: int = 0
    total_out_tokens: int = 0
    total_cache_read: int = 0
    total_cache_write: int = 0
    total_cost_usd: float = 0.0
    total_wall_seconds: float = 0.0


# ────────────────────────────────────────────────────────────────────────────────
# Setup
# ────────────────────────────────────────────────────────────────────────────────


def prepare_ralph_run_dir(
    base_dir: Path,
    regime_name: str,
    spec_md_path: Path,
    prd_json_path: Path,
    check_script_path: Path,
    fixtures_dir: Path | None,
    extra_skill_files: dict[str, str] | None = None,
) -> Path:
    """Scaffold an isolated ralph run dir with its own git repo.

    Layout written:
        <run_dir>/
            SPEC.md                       (the markdown spec, supporting context)
            prd.json                      (ralph's story checklist — agent updates this)
            CLAUDE.md                     (ralph's iteration instructions)
            progress.txt                  (empty; agent appends learnings)
            budgeting_app_check.sh        (the quality gate, copied verbatim)
            samples/                      (real fixture files, if provided)
            <extras>                      (per-regime skill files like CAVEMAN.md)

    Then `git init` and an initial commit so iterations have a starting SHA.
    """
    run_dir = base_dir / regime_name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    # Spec + prd + ralph prompt + check script + progress log
    shutil.copy(spec_md_path, run_dir / "SPEC.md")
    shutil.copy(prd_json_path, run_dir / "prd.json")
    shutil.copy(check_script_path, run_dir / "budgeting_app_check.sh")
    os.chmod(run_dir / "budgeting_app_check.sh", 0o755)
    (run_dir / "CLAUDE.md").write_text(RALPH_CLAUDE_MD)
    (run_dir / "progress.txt").write_text("")

    # Per-regime extras (e.g. CAVEMAN.md for the caveman regime, if we use it here).
    if extra_skill_files:
        for filename, content in extra_skill_files.items():
            # Don't overwrite our CLAUDE.md with a regime's CLAUDE.md.
            if filename == "CLAUDE.md":
                continue
            (run_dir / filename).write_text(content)

    # Fixtures (real CSV exports, etc.)
    if fixtures_dir is not None:
        if not fixtures_dir.exists():
            raise FileNotFoundError(f"--fixtures-dir not found: {fixtures_dir}")
        shutil.copytree(fixtures_dir, run_dir / "samples")

    # Stable .gitignore so per-iteration noise doesn't get committed.
    (run_dir / ".gitignore").write_text(
        "\n".join([
            "__pycache__/",
            "*.pyc",
            ".pytest_cache/",
            "node_modules/",
            "*.log",
            "/tmp/",
            ".env",
            "",
        ])
    )

    # Initialize git with a clean initial commit.
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=run_dir, check=True, env=env)
    subprocess.run(["git", "config", "user.email", "ralph-bakeoff@local"], cwd=run_dir, check=True, env=env)
    subprocess.run(["git", "config", "user.name", "ralph-bakeoff"], cwd=run_dir, check=True, env=env)
    subprocess.run(["git", "config", "commit.gpgsign", "false"], cwd=run_dir, check=True, env=env)
    subprocess.run(["git", "add", "."], cwd=run_dir, check=True, env=env)
    subprocess.run(
        ["git", "commit", "-q", "-m", "initial scaffold (ralph)"],
        cwd=run_dir, check=True, env=env,
    )
    return run_dir


# ────────────────────────────────────────────────────────────────────────────────
# Iteration accounting
# ────────────────────────────────────────────────────────────────────────────────


def _count_passing_stories(run_dir: Path) -> tuple[int, int, list[str]]:
    """Read prd.json. Return (passing_count, total_count, passing_ids)."""
    prd_path = run_dir / "prd.json"
    try:
        prd = json.loads(prd_path.read_text())
    except (OSError, json.JSONDecodeError):
        return 0, 0, []
    stories = prd.get("stories", prd if isinstance(prd, list) else [])
    if not isinstance(stories, list):
        return 0, 0, []
    passing = [s.get("id", "") for s in stories if isinstance(s, dict) and s.get("passes") is True]
    return len(passing), len(stories), passing


def _latest_git_commit(run_dir: Path) -> tuple[str, str]:
    """Return (sha, message) of HEAD, or ('', '') if no commits."""
    try:
        out = subprocess.run(
            ["git", "log", "-1", "--pretty=%H%n%s"],
            cwd=run_dir, capture_output=True, text=True, check=True,
        )
    except subprocess.CalledProcessError:
        return "", ""
    parts = out.stdout.strip().split("\n", 1)
    sha = parts[0] if parts else ""
    msg = parts[1] if len(parts) > 1 else ""
    return sha, msg


def _list_session_jsonls(run_dir: Path) -> list[Path]:
    """Return all claude session jsonls associated with this run dir, oldest first."""
    project_dir_name = "-" + str(run_dir).strip("/").replace("/", "-").replace("_", "-")
    session_dir = Path.home() / ".claude" / "projects" / project_dir_name
    if not session_dir.exists():
        return []
    return sorted(session_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)


def _read_jsonl_usage(path: Path) -> tuple[int, int, int, int, str, bool]:
    """Read a claude session jsonl and return (in, out, cache_r, cache_w, model, promise_complete).

    Dedups assistant messages by message-id (claude writes some twice).
    """
    seen: set[str] = set()
    in_tok = out_tok = cr = cw = 0
    model = ""
    promise = False
    try:
        for line in path.read_text().splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("type") != "assistant":
                continue
            msg = d.get("message", {}) or {}
            mid = msg.get("id")
            if mid and mid in seen:
                continue
            if mid:
                seen.add(mid)
            u = msg.get("usage") or {}
            in_tok += int(u.get("input_tokens", 0) or 0)
            out_tok += int(u.get("output_tokens", 0) or 0)
            cr += int(u.get("cache_read_input_tokens", 0) or 0)
            cw += int(u.get("cache_creation_input_tokens", 0) or 0)
            m = msg.get("model")
            if m and not model:
                model = str(m)
            # Look for the promise-complete tag in any text content block.
            for b in msg.get("content", []) or []:
                if isinstance(b, dict) and b.get("type") == "text":
                    t = b.get("text", "")
                    if "<promise>COMPLETE</promise>" in t:
                        promise = True
    except OSError:
        pass
    return in_tok, out_tok, cr, cw, model, promise


# ────────────────────────────────────────────────────────────────────────────────
# Iteration runner
# ────────────────────────────────────────────────────────────────────────────────


def run_ralph_iteration(
    run_dir: Path,
    iter_n: int,
    *,
    proxy_port: int | None,
    claude_timeout_s: int,
    loop_threshold: int = 8,
    loop_check_interval_s: float = 15.0,
) -> IterationResult:
    """Spawn one `claude -p` invocation in run_dir.  The session's CLAUDE.md drives the
    agent through one iteration.  We capture token usage from the resulting session
    jsonl and read post-iteration state from prd.json + git log.
    """
    import threading

    env = os.environ.copy()
    if proxy_port is not None:
        env["ANTHROPIC_BASE_URL"] = f"http://127.0.0.1:{proxy_port}"
    else:
        env.pop("ANTHROPIC_BASE_URL", None)

    cmd = [
        "claude", "-p", RALPH_ITERATION_USER_PROMPT,
        "--output-format", "json",
        "--dangerously-skip-permissions",
    ]

    # Snapshot which session jsonls already exist so we can identify *this* iteration's.
    pre_jsonls = {p.name for p in _list_session_jsonls(run_dir)}

    # Snapshot git HEAD so we know whether the agent committed.
    pre_sha, _ = _latest_git_commit(run_dir)

    rec = IterationResult(iter_n=iter_n, wall_seconds=0.0)
    print(f"[ralph iter {iter_n}] cwd={run_dir.name} proxy={proxy_port or 'direct'} ...", flush=True)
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
        # Reuse the per-call loop detector from the existing harness module.
        # Imported here to avoid circular references when this file is loaded standalone.
        from big_bake_off import _detect_tool_call_loop  # noqa: WPS433
        while not stop_watchdog.wait(loop_check_interval_s):
            if proc.poll() is not None:
                return
            sessions = _list_session_jsonls(run_dir)
            new = [s for s in sessions if s.name not in pre_jsonls]
            if not new:
                continue
            why = _detect_tool_call_loop(new[-1], threshold=loop_threshold)
            if why:
                loop_detected.append(why)
                print(f"[ralph iter {iter_n}] WATCHDOG: aborting — {why}", flush=True)
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                return

    watchdog_thread = threading.Thread(target=_watchdog, daemon=True)
    watchdog_thread.start()

    try:
        proc.communicate(timeout=claude_timeout_s)
        rec.exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        rec.error = f"claude -p timed out after {claude_timeout_s}s"
    finally:
        stop_watchdog.set()

    rec.wall_seconds = time.perf_counter() - start

    if loop_detected:
        rec.error = (rec.error + "; " if rec.error else "") + f"loop watchdog: {loop_detected[0]}"

    # Identify this iteration's session jsonl (newest one not in pre_jsonls).
    post_sessions = _list_session_jsonls(run_dir)
    new_sessions = [s for s in post_sessions if s.name not in pre_jsonls]
    iter_session = new_sessions[-1] if new_sessions else (post_sessions[-1] if post_sessions else None)

    if iter_session is not None:
        in_t, out_t, cr, cw, model, promise = _read_jsonl_usage(iter_session)
        rec.in_tokens = in_t
        rec.out_tokens = out_t
        rec.cache_read = cr
        rec.cache_write = cw
        rec.model = model
        rec.promise_complete = promise

    # Did the agent commit?
    post_sha, post_msg = _latest_git_commit(run_dir)
    if post_sha and post_sha != pre_sha:
        rec.git_commit_made = True
        rec.git_commit_sha = post_sha[:10]
        rec.git_commit_message = post_msg

    # Read prd.json for the new passing count.
    rec.stories_passing_after, _, _ = _count_passing_stories(run_dir)

    return rec


def _diff_passing_ids(run_dir: Path, previous_passing: set[str]) -> tuple[set[str], list[str]]:
    """Return (current_passing_set, list_of_newly_passed_ids)."""
    _, _, current_list = _count_passing_stories(run_dir)
    current = set(current_list)
    new = sorted(current - previous_passing)
    return current, new


# ────────────────────────────────────────────────────────────────────────────────
# Outer loop
# ────────────────────────────────────────────────────────────────────────────────


def run_ralph_loop(
    regime_name: str,
    run_dir: Path,
    *,
    proxy_port: int | None,
    max_iterations: int,
    claude_timeout_per_iter_s: int,
    max_total_wall_seconds: int,
    price_fn,  # callback (model, in, out, cr, cw) -> $; pass in scripts/big_bake_off.py's price_call
    loop_threshold: int = 8,
    stall_iterations: int = 4,
) -> RalphRunResult:
    """Drive `claude -p` in a ralph loop until convergence, max-iters, or wall-budget.

    Termination conditions (any one fires):
      * all stories in prd.json have passes=true → "converged"
      * the agent emitted <promise>COMPLETE</promise> in any iteration → "promise_complete"
      * `max_iterations` reached → "max_iters"
      * cumulative wall time exceeded `max_total_wall_seconds` → "wall_budget"
      * `stall_iterations` consecutive iterations passed without any new story → "stalled"

    Returns aggregated RalphRunResult with per-iteration breakdown.
    """
    rr = RalphRunResult(regime=regime_name, run_dir=run_dir)
    rr.final_pass_count, rr.total_stories, _ = _count_passing_stories(run_dir)
    if rr.total_stories == 0:
        rr.terminated = "errored"
        print(f"[ralph {regime_name}] prd.json has no stories — aborting", flush=True)
        return rr

    overall_start = time.perf_counter()
    previous_passing: set[str] = set()
    stall_counter = 0

    for n in range(1, max_iterations + 1):
        if time.perf_counter() - overall_start > max_total_wall_seconds:
            rr.terminated = "wall_budget"
            print(f"[ralph {regime_name}] wall budget exceeded — stopping", flush=True)
            break

        iter_rec = run_ralph_iteration(
            run_dir,
            iter_n=n,
            proxy_port=proxy_port,
            claude_timeout_s=claude_timeout_per_iter_s,
            loop_threshold=loop_threshold,
        )
        iter_rec.cost_usd = price_fn(
            iter_rec.model,
            iter_rec.in_tokens,
            iter_rec.out_tokens,
            iter_rec.cache_read,
            iter_rec.cache_write,
        )
        # Newly-passed stories this iteration.
        current_passing, newly_passed = _diff_passing_ids(run_dir, previous_passing)
        iter_rec.new_stories_passed = newly_passed
        rr.iterations.append(iter_rec)
        rr.total_in_tokens += iter_rec.in_tokens
        rr.total_out_tokens += iter_rec.out_tokens
        rr.total_cache_read += iter_rec.cache_read
        rr.total_cache_write += iter_rec.cache_write
        rr.total_cost_usd += iter_rec.cost_usd
        rr.total_wall_seconds += iter_rec.wall_seconds

        committed_str = f"commit={iter_rec.git_commit_sha}" if iter_rec.git_commit_made else "no-commit"
        new_str = f"new=[{','.join(newly_passed) or '∅'}]"
        promise_str = " PROMISE-COMPLETE" if iter_rec.promise_complete else ""
        err_str = f" err={iter_rec.error[:60]!r}" if iter_rec.error else ""
        print(
            f"[ralph iter {n}] {iter_rec.wall_seconds:.0f}s {committed_str} "
            f"pass={iter_rec.stories_passing_after}/{rr.total_stories} {new_str} "
            f"in={iter_rec.in_tokens} out={iter_rec.out_tokens} "
            f"cache_r={iter_rec.cache_read} cost=${iter_rec.cost_usd:.4f}"
            f"{promise_str}{err_str}",
            flush=True,
        )

        # Termination check #1: all stories pass.
        if iter_rec.stories_passing_after >= rr.total_stories:
            rr.terminated = "converged"
            previous_passing = current_passing
            break

        # Termination check #2: explicit promise-complete tag — but verify against
        # prd.json. Qwen falsely emits COMPLETE after committing one story; only
        # honor the promise if the count actually matches.
        if iter_rec.promise_complete:
            if iter_rec.stories_passing_after >= rr.total_stories:
                rr.terminated = "promise_complete"
                previous_passing = current_passing
                break
            print(
                f"[ralph {regime_name}] WARN: agent emitted <promise>COMPLETE</promise> "
                f"but only {iter_rec.stories_passing_after}/{rr.total_stories} stories "
                f"pass — ignoring claim and continuing",
                flush=True,
            )
            iter_rec.promise_complete = False  # don't propagate false claim into report

        # Stall detection.
        if not newly_passed:
            stall_counter += 1
            if stall_counter >= stall_iterations:
                rr.terminated = "stalled"
                previous_passing = current_passing
                print(
                    f"[ralph {regime_name}] {stall_counter} consecutive iterations without "
                    f"progress — stopping",
                    flush=True,
                )
                break
        else:
            stall_counter = 0

        previous_passing = current_passing

    if not rr.terminated:
        rr.terminated = "max_iters"

    rr.final_pass_count, _, _ = _count_passing_stories(run_dir)
    return rr


# ────────────────────────────────────────────────────────────────────────────────
# Reporting
# ────────────────────────────────────────────────────────────────────────────────


def render_ralph_report(results: list[RalphRunResult]) -> str:
    lines = ["# Ralph bake-off report\n"]
    lines.append("| regime | iters | terminated | passed | total | tokens (in / out / cache_r) | cost | wall |")
    lines.append("|---|---:|---|---:|---:|---|---:|---:|")
    for r in results:
        lines.append(
            f"| {r.regime} | {len(r.iterations)} | {r.terminated} | "
            f"{r.final_pass_count} | {r.total_stories} | "
            f"{r.total_in_tokens:,} / {r.total_out_tokens:,} / {r.total_cache_read:,} | "
            f"${r.total_cost_usd:.4f} | {r.total_wall_seconds:.0f}s |"
        )

    lines.append("\n## per-regime iteration trace\n")
    for r in results:
        lines.append(f"### {r.regime}")
        lines.append(f"- run dir: `{r.run_dir}`")
        lines.append(f"- terminated: **{r.terminated}** at iter {len(r.iterations)}")
        lines.append(
            f"- {r.final_pass_count}/{r.total_stories} stories passing, "
            f"total cost ${r.total_cost_usd:.4f}, total wall {r.total_wall_seconds:.0f}s\n"
        )
        if r.iterations:
            lines.append("| iter | model | wall | commit | new stories | in | out | cache_r | cost |")
            lines.append("|---:|---|---:|---|---|---:|---:|---:|---:|")
            for it in r.iterations:
                commit_str = it.git_commit_sha if it.git_commit_made else "-"
                new = ",".join(it.new_stories_passed) or "∅"
                lines.append(
                    f"| {it.iter_n} | {(it.model or '?')[:28]} | "
                    f"{it.wall_seconds:.0f}s | {commit_str} | {new} | "
                    f"{it.in_tokens:,} | {it.out_tokens:,} | {it.cache_read:,} | "
                    f"${it.cost_usd:.4f} |"
                )
            lines.append("")
    return "\n".join(lines)
