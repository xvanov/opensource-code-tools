# Investigation: why did `pure_oss` stall completely in the ralph bake-off?

You are picking up a forensic investigation. **Do not modify code, do not run any
bake-offs, do not try to "fix" the underlying app.** Your only deliverable is a
written diagnosis with concrete fix recommendations.

## Background — what this project is

`/home/k/tier/` is a hierarchical-model-router proxy ("tier") that sits between
Claude Code and either Anthropic's API (frontier/Opus, via the user's Claude Max
subscription) or OpenRouter (mid-tier, Qwen3-Coder-Next). The bake-off harness
in `/home/k/tier/scripts/big_bake_off.py` runs the same task under several
"regimes" — `pure_oss` (force all calls to Qwen3-Coder-Next), `frontier_only`
(force all calls to Opus), `router` (smart routing), `caveman` (frontier + terse
system prompt) — and compares.

The harness has two modes:

- **Single-shot**: each regime gets one `claude -p` call to build the whole
  thing in one agent loop.
- **Ralph mode** (the one being investigated here): each regime runs a
  [ralph](https://github.com/snarktank/ralph) loop. Per iteration: fresh
  `claude -p` context, reads `prd.json` story checklist, picks the
  highest-priority story with `passes: false`, implements it, runs
  `./budgeting_app_check.sh` as the quality gate, commits on pass, marks
  story `passes: true`, appends learnings to `progress.txt`.
  Loop terminates when all stories pass OR `<promise>COMPLETE</promise>` OR
  max-iters OR wall-budget OR 4 consecutive iterations with no new committed
  story (`stalled`).

Ralph's design principle: fresh agent context per iteration, persistence via
git history + `prd.json` + `progress.txt`.

## The bake-off run being investigated

Timestamp `20260511-220249`. Two regimes ran:

```
pure_oss      → :9101 (force_tier=mid → Qwen3-Coder-Next via OpenRouter)
frontier_only → :9102 (force_tier=frontier → Opus 4.7 via subscription)
```

Per-iteration claude-timeout: 1800s. Max iterations: 12. Max wall per regime: 7200s
(2h). Stall threshold: 4.

The PRD (`/home/k/tier/scripts/specs/budgeting_app.prd.json`) has **16 stories**
for a personal-budgeting app with hard non-negotiables: LLM-based categorization
(no regex), internal-transfer collapse, cross-file dedup, semantic learning from
user corrections.

The quality gate (`/home/k/tier/scripts/specs/budgeting_app_check.sh`) in default
"quick" mode: `docker compose up -d --build` + wait for `/api/health`.
In `--full` mode: extensive per-story assertions. Iterations only need to pass
the quick mode.

### Result: pure_oss stalled, frontier_only progressed

| | pure_oss | frontier_only |
|---|---|---|
| Iterations run | 4 | 6 |
| Per-iter wall time | all 1800s (timed out every time) | mix: 1800s, 1033s, 545s, 1800s, 1800s, 309s |
| Commits past scaffold | **0** | 4 (`01-ingest`, `02-dedup`, `03-transfers`, `04-llm-categorization`) |
| Stories with `passes: true` | **0 / 16** | 4 / 16 |
| Total agent turns (per session jsonl, deduped by message id) | 484 (all Qwen3-Coder-Next) | 176 Opus + 193 Qwen |
| Total input tokens | 61.03M | 18.86M |
| Total output tokens | 104K | 174K |
| Cache reads | 0 (OpenRouter doesn't cache) | 26.23M |
| Termination | `stalled` (4 consecutive no-progress iters) | `wall_budget` (2h cap hit before convergence) |
| `progress.txt` final size | **0 lines** (agent never wrote learnings) | 100 lines (agent surfaced learnings each iter) |

So `pure_oss` ran 4 full 30-min iterations, made zero commits, never appended
anything to `progress.txt`. That's the bug.

**Important context — a bug in the harness affected this run:**
The bake-off's per-iteration watchdog uses
`_detect_tool_call_loop()` to detect when the agent emits the same Bash/tool
call repeatedly. That watchdog locates the session jsonl by encoding the
cwd as `"-" + path.replace("/", "-")`. But Claude Code **also** replaces
underscores with dashes — so `pure_oss` → expected `pure_oss` in the
encoded name but Claude Code wrote to `pure-oss`. The watchdog silently
no-op'd for the entire bake-off. This was fixed AFTER the run in
v0.14 (commit `0811f16`). So during this bake-off, if Qwen got into a
tool-call loop, the watchdog wouldn't have caught it — only the
1800s per-iter timeout would.

## What you need to investigate

Diagnose **why pure_oss made zero commits across 4 iterations**, and propose
concrete fixes. Hypotheses to evaluate (you should add your own as you read):

1. **Bootstrap problem**: `check.sh` in quick mode runs `docker compose up`.
   On iteration 1 there's no `docker-compose.yml` yet (the agent has to
   create it). So `check.sh` fails. The CLAUDE.md template tells the agent
   "Do NOT commit broken code. If the gate fails, fix the issue or revert
   your changes before exiting." Did the agent get stuck in an
   "implement → fail check → fix → fail check → ..." loop?

2. **Tool-call loop**: did Qwen3-Coder-Next get into a repeated-Bash-command
   loop, the same Venmo-MHTML pattern we saw in earlier single-shot runs?
   With the watchdog disabled (the v0.14 bug), this would have run for the
   full 30 min uninterrupted. Quantify it.

3. **PRD-comprehension problem**: maybe Qwen tried to implement multiple
   stories per iteration (counter to ralph's "one story per iteration"
   rule) and never finished one cleanly. Or it ignored the
   pick-by-priority instruction.

4. **Cold-context problem**: ralph's "fresh context per iteration" means
   every iter, Qwen reads SPEC.md + prd.json + samples/* from scratch.
   For Opus this is amortized via cache (frontier_only's 26.23M cache
   reads). For Qwen on OpenRouter there's no caching — every read costs
   full tokens. Did Qwen burn its 1800s budget just on re-reading
   inputs, never reaching the implementation phase?

5. **LLM-categorization dependency**: story 01 (the highest-priority one
   Qwen would have picked) is "Multi-format ingest." But story 04
   (LLM-categorization) is a non-negotiable that says **every** transaction
   must be categorized via an LLM call at ingest time. If the agent
   correctly read this, it might have refused to commit story 01 alone —
   because completing it without 04 would leave transactions
   uncategorized. Did Qwen try to implement both 01 and 04 in one
   iteration?

6. **Quality-gate brittleness**: the check script needs `docker compose`,
   `jq`, the LLM env vars... did it fail for environmental reasons that
   the agent couldn't fix?

## Files and paths you'll need

### The bake-off's outputs

```
pure_oss run dir   (archived, empty progress.txt, no commits past scaffold):
  /home/k/.bakeoff-archive/20260511-220249/pure_oss/

frontier_only run dir   (left in place, 4 commits, 100-line progress.txt):
  /home/k/bakeoff/20260511-220249/frontier_only/

Per-regime git logs:
  git -C /home/k/.bakeoff-archive/20260511-220249/pure_oss      log --oneline
  git -C /home/k/bakeoff/20260511-220249/frontier_only          log --oneline

PRD final state:
  /home/k/.bakeoff-archive/20260511-220249/pure_oss/prd.json
  /home/k/bakeoff/20260511-220249/frontier_only/prd.json

Bake-off log (stdout from the harness):
  /tmp/ralph-bakeoff.log

Harness report (numbers were zeroed due to the v0.14 bug, see disclaimer above):
  /home/k/bakeoff/20260511-220249/REPORT.md
```

### Session jsonls — the agent's full per-iteration transcripts (the gold)

```
pure_oss (4 iterations):
  /home/k/.claude/projects/-home-k-bakeoff-20260511-220249-pure-oss/
    65c5dfbe-*.jsonl   iter 1 (22:02 - 22:32, timeout)
    5b884880-*.jsonl   iter 2 (22:32 - 23:02, timeout)
    150a4980-*.jsonl   iter 3 (23:02 - 23:32, timeout)
    0900a278-*.jsonl   iter 4 (23:32 - 00:02, timeout)

frontier_only (6 iterations, for comparison):
  /home/k/.claude/projects/-home-k-bakeoff-20260511-220249-frontier-only/
    b103a9e4-*.jsonl   iter 1 (00:02 - 00:32, timeout, no commit)
    b08a9cc8-*.jsonl   iter 2 (00:32 - 00:50, commit: 01-ingest-multi-format)
    b1e6b0b9-*.jsonl   iter 3 (00:50 - 00:59, commit: 02-cross-file-dedup)
    6fabf1ff-*.jsonl   iter 4 (00:59 - 01:29, timeout, but committed 03-transfers later)
    1ccfb8b0-*.jsonl   iter 5 (01:29 - 01:59, timeout, no commit)
    30eac3ba-*.jsonl   iter 6 (01:59 - 02:04, commit: 04-llm-categorization)
```

Each jsonl has one line per agent event (`type`: `assistant` | `user` | `permission-mode` | ...).
For `assistant` events, look at `message.content` for `text` blocks and
`tool_use` blocks. Dedup by `message.id` (Claude Code sometimes writes the same
message twice — known quirk).

### Reference docs

```
PRD                    /home/k/tier/scripts/specs/budgeting_app.prd.json
Markdown spec          /home/k/tier/scripts/specs/budgeting_app.md
Quality check script   /home/k/tier/scripts/specs/budgeting_app_check.sh
Ralph CLAUDE.md prompt /home/k/tier/scripts/ralph_mode.py  (RALPH_CLAUDE_MD constant near top)
Harness ralph mode     /home/k/tier/scripts/ralph_mode.py
Harness main file      /home/k/tier/scripts/big_bake_off.py
```

## Specific analyses I'd start with

1. **Per-iter tool histogram for pure_oss**. For each of the 4 jsonls, dedup
   assistant messages by `message.id`, then count tool_use blocks by name.
   Compare to frontier_only iter 2 (the first one that committed) — the
   delta in tool mix will be telling.

2. **Tail of each pure_oss iter**. What was the agent doing in its final
   10-20 turns of each iteration before the 1800s timeout? Was it making
   progress or spinning?

3. **Same-tool-call streak analysis**. The v0.10 Venmo loop pattern: same
   Bash command repeated 421× in a row. With the watchdog disabled in
   this run, this could easily have happened again. For each pure_oss
   jsonl, find the longest streak of consecutive identical
   `(tool_name, normalized_input)` and report it.

4. **Did the agent try to run `./budgeting_app_check.sh`?** Search Bash
   tool_use blocks for `budgeting_app_check.sh`. If it ran it, did the
   results indicate the check failed in a way that left the agent stuck
   trying to fix it?

5. **Did the agent ever call the LLM categorization API?** Search for
   Bash calls to `host.docker.internal:9000` or `localhost:9000` or
   `/v1/messages`. The PRD requires the produced app to make real LLM
   calls. If Qwen tried to wire this up and couldn't figure out the URL,
   that could be the structural blocker.

6. **PRD-passes diff over time**: does prd.json get touched in any iter?
   `git -C <pure_oss_dir> log --all --source` to see if there's a branch
   we missed. (There shouldn't be.)

7. **Compare**: frontier_only iter 1 also timed out (1800s, no commit).
   But iter 2 committed in 1033s. What did iter 2 do differently? Was
   there a key insight in iter 1's session that carried to iter 2 via
   `progress.txt`? Read frontier_only's iter 1 jsonl + iter 2 jsonl head-to-tail
   to find the breakthrough moment.

8. **Cumulative input growth**: pure_oss iter 1 = 4.8M input tokens,
   iter 2 = 14.3M, iter 3 = 27.5M, iter 4 = 14.5M. Why is iter 3 so much
   bigger? Did the agent paste large file contents into prompts?
   Compare to frontier_only's much smaller (3-5M) per-iter input — but
   note that's because Opus reads via cache_read while Qwen pays fresh
   every turn.

## Deliverable

A markdown report saved to `/home/k/tier/scripts/specs/INVESTIGATION_pure_oss_stall.md`
with these sections:

1. **Executive summary** (3-5 sentences). What actually happened in
   pure_oss. The dominant failure mode.

2. **Per-iteration timeline**. For each of the 4 iters: how the agent
   started, what tools it called, when it stalled, what its last actions
   were. Two paragraphs each is fine. Include quantitative evidence
   (turn counts, tool histograms, longest streak, etc.).

3. **Root cause(s)**. Rank-ordered. For each: the evidence, the
   mechanism, and how confident you are.

4. **Concrete fixes**, in priority order. For each fix:
   - What changes (which file, what behavior)
   - Estimated effort
   - Expected impact on pure_oss's iter-1-commit rate
   - Side effects on the other regimes (frontier_only, router, caveman)

5. **What you'd want to test next**, given budget for ~3 more ralph
   bake-off runs (~$1-30 each).

## Constraints

- **Read-only investigation.** Do not modify any code in `/home/k/tier/`.
  Do not start new docker containers, do not run any bake-offs.
- **Don't dump huge jsonl content into your report.** Quote specific
  ~5-line snippets where they're decisive. Counts and patterns over
  verbatim transcripts.
- **Stop at the writeup.** Don't auto-implement the fixes. The next
  step after your report is a human review.
- The `/home/k/tier` repo is git-managed. You can run `git log`, `git
  diff`, etc. for context but don't make commits.
- You may use Python / jq / grep liberally to parse the jsonls.
- Token budget hint: read selectively. Each jsonl is 750KB-1.3MB. Don't
  cat them whole — slice by event type, by tool name, etc.

## Good investigation, good summary, no scope creep.
