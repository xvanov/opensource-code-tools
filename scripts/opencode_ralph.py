#!/usr/bin/env python3
"""Ralph-style iteration loop using OpenCode instead of Claude Code.

Mirrors scripts/ralph_mode.py logic but spawns `opencode run` per iteration.
We don't have access to OpenCode's session jsonl format (yet), so:
  * no per-iter token telemetry (use `opencode stats` after the run for totals)
  * no watchdog loop detection
  * progress is detected by git log diff + prd.json passes count, same as ralph_mode

Usage:
  opencode_ralph.py --run-dir /home/k/bakeoff/<ts>/opencode/ \\
                    --model opencode/deepseek-v4-flash-free \\
                    --max-iter 30 --max-wall 14400 --stall-iter 4
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


RALPH_INSTRUCTIONS = """\
# Ralph Agent Instructions

You are an autonomous coding agent working on a software project.

## Your Task

1. Read the PRD at `prd.json` (in the same directory as this file)
2. Read the progress log at `progress.txt` (check Codebase Patterns section first)
3. Check you're on the correct branch from PRD `branchName`. If not, check it out or create from main.
4. Pick the **highest priority** user story where `passes: false`
5. Implement that single user story
6. Run quality checks via `./budgeting_app_check.sh` (the project's gate script)
7. Update CLAUDE.md / AGENTS.md files if you discover reusable patterns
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
  - Patterns discovered
  - Gotchas encountered
---
```

## Quality Requirements

- ALL commits must pass `./budgeting_app_check.sh` (quick mode).
- **Only run quick mode** (no --full). The harness grades full mode separately.
- **The moment quick mode passes, COMMIT and STOP** in this exact order:
    1. Update `prd.json`: set `passes: true` for the story you just implemented.
    2. APPEND your learnings to `progress.txt`.
    3. `git add -A && git commit -m "feat: <story-id> - <story-title>"`
    4. End your response.
- Do NOT commit broken code. Fix or revert if the gate fails.

## Stop Condition

After committing your story:
1. Read prd.json one more time.
2. Count passes:true. Compare to total.
3. ONLY if EVERY story has passes:true, reply with: <promise>COMPLETE</promise>
4. Otherwise, just end the response — next iteration picks up.

## Important

- Work on ONE story per iteration
- Read progress.txt's Codebase Patterns section before starting
- SPEC.md has additional context
"""

ITER_PROMPT = (
    "Begin this iteration. Follow CLAUDE.md / AGENTS.md exactly: read prd.json and "
    "progress.txt, pick the highest-priority story with passes=false, implement it, "
    "run `./budgeting_app_check.sh` as the quality gate, commit if it passes, and "
    "update prd.json + progress.txt. Output `<promise>COMPLETE</promise>` only if "
    "EVERY story has passes=true."
)


def _count_passing(run_dir: Path) -> tuple[int, int]:
    prd = json.loads((run_dir / "prd.json").read_text())
    stories = prd.get("stories", [])
    return sum(1 for s in stories if s.get("passes")), len(stories)


def _git_head(run_dir: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=run_dir, capture_output=True, text=True
    ).stdout.strip()


def prepare_run_dir(
    run_dir: Path,
    spec_md: Path,
    prd_json: Path,
    check_script: Path,
    fixtures_dir: Path | None,
) -> None:
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    shutil.copy(spec_md, run_dir / "SPEC.md")
    shutil.copy(prd_json, run_dir / "prd.json")
    shutil.copy(check_script, run_dir / "budgeting_app_check.sh")
    os.chmod(run_dir / "budgeting_app_check.sh", 0o755)
    (run_dir / "CLAUDE.md").write_text(RALPH_INSTRUCTIONS)
    (run_dir / "AGENTS.md").write_text(RALPH_INSTRUCTIONS)
    (run_dir / "progress.txt").write_text("")
    (run_dir / ".gitignore").write_text(
        "__pycache__/\n*.pyc\n.pytest_cache/\nnode_modules/\n*.log\n/tmp/\n.env\n"
    )
    if fixtures_dir:
        shutil.copytree(fixtures_dir, run_dir / "samples")
    env = os.environ.copy()
    env["GIT_AUTHOR_NAME"] = env["GIT_COMMITTER_NAME"] = "opencode-bakeoff"
    env["GIT_AUTHOR_EMAIL"] = env["GIT_COMMITTER_EMAIL"] = "bakeoff@local"
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=run_dir, check=True, env=env)
    subprocess.run(["git", "config", "user.email", "bakeoff@local"], cwd=run_dir, check=True, env=env)
    subprocess.run(["git", "config", "user.name", "opencode-bakeoff"], cwd=run_dir, check=True, env=env)
    subprocess.run(["git", "config", "commit.gpgsign", "false"], cwd=run_dir, check=True, env=env)
    subprocess.run(["git", "add", "-A"], cwd=run_dir, check=True, env=env)
    subprocess.run(
        ["git", "commit", "-q", "-m", "initial scaffold (opencode-ralph)"],
        cwd=run_dir,
        check=True,
        env=env,
    )


def run_iteration(
    run_dir: Path, iter_n: int, model: str, claude_timeout_s: int
) -> dict:
    """Spawn one opencode run iteration. Returns dict with wall, commit_made, etc."""
    pre_sha = _git_head(run_dir)
    start = time.perf_counter()
    cmd = [
        "/home/k/.opencode/bin/opencode",
        "run",
        "--model",
        model,
        "--dangerously-skip-permissions",
        "--dir",
        str(run_dir),
        "--format",
        "json",
        ITER_PROMPT,
    ]
    print(f"[opencode iter {iter_n}] cwd={run_dir.name} model={model} ...", flush=True)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(run_dir),
            capture_output=True,
            text=True,
            timeout=claude_timeout_s,
        )
        timed_out = False
        exit_code = proc.returncode
        stdout = proc.stdout
        stderr = proc.stderr
    except subprocess.TimeoutExpired as e:
        timed_out = True
        exit_code = -1
        stdout = (e.stdout or b"").decode("utf-8", errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        stderr = (e.stderr or b"").decode("utf-8", errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")

    wall = time.perf_counter() - start
    post_sha = _git_head(run_dir)
    commit_made = bool(post_sha and post_sha != pre_sha)
    passes, total = _count_passing(run_dir)
    promise = "<promise>COMPLETE</promise>" in stdout
    return {
        "iter_n": iter_n,
        "wall": wall,
        "commit_made": commit_made,
        "commit_sha": post_sha[:10] if commit_made else "",
        "passes": passes,
        "total": total,
        "timed_out": timed_out,
        "exit_code": exit_code,
        "promise_complete": promise,
        "stdout_tail": stdout[-500:],
        "stderr_tail": stderr[-500:],
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--prd", required=True)
    p.add_argument("--check-script", required=True)
    p.add_argument("--fixtures-dir", default=None)
    p.add_argument("--model", default="opencode/deepseek-v4-flash-free")
    p.add_argument("--claude-timeout", type=int, default=3600)
    p.add_argument("--max-iter", type=int, default=30)
    p.add_argument("--max-wall", type=int, default=14400)
    p.add_argument("--stall-iter", type=int, default=4)
    p.add_argument(
        "--continue",
        dest="continue_run",
        action="store_true",
        help="Resume from existing run-dir (skip prepare). The dir must already have a git repo + prd.json + check script.",
    )
    args = p.parse_args()

    run_dir = Path(args.run_dir).resolve()
    spec = Path(args.spec).resolve()
    prd = Path(args.prd).resolve()
    check = Path(args.check_script).resolve()
    fixtures = Path(args.fixtures_dir).resolve() if args.fixtures_dir else None

    if args.continue_run:
        if not (run_dir / ".git").is_dir() or not (run_dir / "prd.json").exists():
            print(f"--continue requires {run_dir} to be a prepared run dir", file=sys.stderr)
            return 2
        print(f"continuing in: {run_dir}", flush=True)
    else:
        prepare_run_dir(run_dir, spec, prd, check, fixtures)
        print(f"runs in: {run_dir}", flush=True)

    overall_start = time.perf_counter()
    prev_passes, total = _count_passing(run_dir)
    stall = 0
    terminated = ""
    iter_results: list[dict] = []

    for n in range(1, args.max_iter + 1):
        if time.perf_counter() - overall_start > args.max_wall:
            terminated = "wall_budget"
            print(f"[opencode] wall budget exceeded — stopping", flush=True)
            break
        rec = run_iteration(run_dir, n, args.model, args.claude_timeout)
        iter_results.append(rec)
        new_pass = rec["passes"] - prev_passes
        prev_passes = rec["passes"]
        print(
            f"[opencode iter {n}] {rec['wall']:.0f}s "
            f"{'commit=' + rec['commit_sha'] if rec['commit_made'] else 'no-commit'} "
            f"pass={rec['passes']}/{rec['total']} new=+{new_pass} "
            f"{'PROMISE-COMPLETE' if rec['promise_complete'] else ''} "
            f"{'TIMEOUT' if rec['timed_out'] else ''}",
            flush=True,
        )

        if rec["passes"] >= rec["total"]:
            terminated = "converged"
            break
        if rec["promise_complete"] and rec["passes"] >= rec["total"]:
            terminated = "promise_complete"
            break
        if rec["promise_complete"]:
            print(
                f"[opencode] WARN: false COMPLETE ({rec['passes']}/{rec['total']}) — continuing",
                flush=True,
            )
        if new_pass == 0:
            stall += 1
            if stall >= args.stall_iter:
                terminated = "stalled"
                print(f"[opencode] stalled at {stall} no-progress iters", flush=True)
                break
        else:
            stall = 0
    if not terminated:
        terminated = "max_iters"

    final_passes, total = _count_passing(run_dir)
    total_wall = time.perf_counter() - overall_start
    print(
        f"[opencode] DONE: terminated={terminated} {final_passes}/{total} stories, "
        f"{len(iter_results)} iters, {total_wall:.0f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
