# Investigation: pure_oss ralph stall (run 20260511-220249)

**Subject:** Qwen3-Coder-Next (`qwen/qwen3-coder-next-2025-02-03`, served via
OpenRouter through tier `:9101`) ran 4 full 30-min iterations against the
`budgeting_app` PRD in ralph mode and produced **0 commits past scaffold**,
**0/16 stories passing**, and an **empty `progress.txt`**.

## 1. Executive summary

The agent never failed at "implementing the story" in a meaningful sense — it
failed at exiting an iteration. Each of the 4 iterations got Qwen into a
distinct stuck state and the 1800 s timeout was the only thing that broke it
out. The single dominant failure mode is **Qwen3-Coder-Next reflexively
retries the same tool call when its result is unexpected**, in a way that
Opus does not. Three of the four iterations spent the bulk of their wall
budget in a tight retry loop of one or two tool calls (iter 2: 51× the same
malformed `Read`; iter 3: 61×+59× ping-pong on two `docker compose exec`
calls with two identical text rationalizations; iter 4: 9× the same MHTML
parse + 7×7 docker rebuild cycle). The v0.14 watchdog that exists to kill
these loops was silently no-op for this whole run because of the
`pure_oss` → `pure-oss` cwd-encoding bug, so the only floor on a stuck
turn was the per-iter wall timeout.

Secondary contributors: (a) iter 1 actually *succeeded* at the quick gate
at T44 but the agent chose to run `--full` instead of committing, blocking
itself for ~5 min until iter timeout; (b) `progress.txt` stayed empty
across all 4 iters so each iter restarted cold; (c) the agent picked an
async-SQLAlchemy scaffold that immediately produced classes of bugs
(`async with get_session()` on an async generator, `back_populates`
asymmetry) that Opus's synchronous `sqlite3` scaffold sidesteps entirely.

## 2. Per-iteration timeline

Numbers below use the *raw* event count from the jsonl (no message-id
dedup), because Qwen-via-OpenRouter reuses the same `msg_id` across
separate tool_use events — naive dedup undercounted iter 3 by ~10×. The
`(tool_name, normalized_input)` keys count duplicates exactly.

### Iter 1 — scaffolding mega-iter that passed but never committed (22:02–22:32)
*Session: `65c5dfbe-...jsonl`. 56 tool calls, 27 text turns. Longest streak: 6× `./budgeting_app_check.sh`. No tight loop.*

Started cold (empty `progress.txt`, no `backend/`, no `docker-compose.yml`).
T1–T15: read PRD, SPEC, all 7 samples, the check script. T16–T26:
scaffolded the whole app — `parsers.py`, `import_service.py`,
`llm_service.py`, `main.py`, `database.py`, `config.py`, `Dockerfile`,
`docker-compose.yml`, `frontend/index.html`. Picked an **async SQLAlchemy
+ aiosqlite + async-generator session** architecture. T27 ran `check.sh`
→ `FAIL boot — backend never became healthy in 90s` (SQLAlchemy
`back_populates` asymmetry: `TransferLeg.transfer = relationship(...
back_populates="legs")` but `Transfer` had no `legs`). T28–T43: four
rounds of edit + `docker compose up -d --build` + check, ~2 min each,
fixing related back_populates issues.

T44 — `check.sh` **passed**: `PASS boot / PASS frontend-up / quick check
passed`. This was the commit point per CLAUDE.md. Instead, T45 says
*"The basic check passes. Now let me run the full check to see what
else needs to be fixed:"* and the agent fires `./budgeting_app_check.sh
--full` in the background. T46: `TaskOutput {task_id: bi4sjx9bo, block:
true, timeout: 300000}` — a 5-min blocking wait. Iteration timed out
mid-block. **No commit was made; the scaffold that would have passed
quick mode stayed uncommitted and unattributable to any story.**

### Iter 2 — 51× identical Read with malformed offset/limit (22:32–23:02)
*Session: `5b884880-...jsonl`. 131 tool calls + 48 text turns. Longest streak: 50 (same key 51×).*

Read PRD + the uncommitted scaffold from iter 1's working tree (since
git showed only the initial scaffold commit, this is just inspecting
unstaged files). T7 ran quick check — passed. T8 again ran `--full` in
background, T9 polled with `block: true, timeout: 300000`. After the
full mode timed out, the agent dug into `POST /api/import` returning
500. Found two real bugs: `async with get_session()` is invalid (it's
an async generator), and `Rule` is undefined in `import_service.py`.
Fixed both (T34–T39, T65). After rebuild the endpoint returned `200` but
with `{"transactions":[],"total":0,...}` — the import was silently
succeeding with 0 rows.

T73 is the inflection point. The agent's previous Read of
`backend/main.py` came back with the system response *"Wasted call —
file unchanged since your last Read. Refer to that earlier tool_result
instead."* Qwen reads this and… does the same call again. T74–T124 are
**51 consecutive identical Read calls** with `file_path=backend/main.py`,
`offset="175.0"`, `limit="50.0"` (note: numbers passed as **strings with
decimal points**, malformed for the Read schema). Each gets the same
"Wasted call" response, none change behavior. With the v0.14 watchdog
disabled this loop ran out the clock. No more tool calls of substance
after T124.

### Iter 3 — ping-pong text+bash loop, 120+ identical cycles (23:02–23:32)
*Session: `150a4980-...jsonl`. 213 tool calls + 182 pure-text turns. Top duplicates: 61× `docker compose exec ... SAMPLES_DIR`, 59× `docker compose exec ... import_service`; 61× and 58× identical text outputs.*

Reread the codebase + check.sh. Identified a real bug: `SAMPLES_DIR =
BASE_DIR.parent / "samples"` where `BASE_DIR = .../parent.parent` inside
the container resolves to `/samples` not `/app/samples`. Edited `config.py`
to drop one `.parent`. But: docker build cache + restart sequencing left
the container running old code. From ~T80 to T204 the agent fell into
a deterministic 2-call ping-pong (the longest streak as captured is 1
because the two calls *alternate*, not repeat):

```
[A] docker compose exec backend python -c "...print(SAMPLES_DIR)..."   (61×)
[B] docker compose exec backend python -c "...import import_service..." (59×)
```

with two interleaved text outputs:

```
"The config is correct. The issue must be somewhere else. Let me check
 if there's an issue with the database. Let me try to run the import
 manually again:"                                                      (61×)

"The import is working correctly when run manually. The issue is that
 the server is still using the old code. The problem is that the server
 was started before the config was fixed. Let me check if the..."     (58×)
```

The agent explicitly verbalized awareness twice (T175 and T182:
*"I've been stuck in a loop. Let me take a step back"*) but in both
cases the very next turn was the same A/B pair again. Iteration timed
out without committing or writing to `progress.txt`. This is the
27.5M input-token iter: each loop cycle re-sends the growing
conversation at full cost (OpenRouter, cache_read = 0).

### Iter 4 — Venmo MHTML stuck, repeated rebuild cycle (23:32–00:02)
*Session: `0900a278-...jsonl`. 127 tool calls + 58 text turns. Longest streak: 9× same call.*

Same cold start as iters 1–3. Tried to fix the parsers for Venmo MHTML
(the hardest sample). Top duplicates:

```
 9× docker compose exec backend python -c "...quopri... Venmo.html..."
 7× docker compose up -d --build 2>&1 | tail -10
 7× docker compose down -v 2>&1 | tail -3
 5× sleep 10 && curl ... /api/health && curl -X POST /api/import
```

Pattern: write a fix → `down -v` → `up -d --build` → curl import → still
empty → try a new MHTML decode → repeat. The "stuck on Venmo" pattern
matches the earlier v0.10 single-shot regression (the Venmo file is
saved as MHTML, not flat HTML; `quopri` + regex is the wrong tool).
Iter timed out before any committable state. This was the iter that
tripped the harness's "4 consecutive iterations with no committed
story" stall threshold.

### Cross-iter facts

- **Model**: every assistant event reports
  `"model": "qwen/qwen3-coder-next-2025-02-03"`.
- **Caching**: every usage block has
  `"cache_creation_input_tokens": 0, "cache_read_input_tokens": 0`. The
  61M total input over 4 iters is paid fresh.
- **`progress.txt`**: 0 bytes from start to end. The CLAUDE.md
  "learnings" loop never engaged.
- **`./budgeting_app_check.sh` invocations** (real tool calls, not
  string mentions): iter 1: 7; iter 2: 1; iter 3: 1; iter 4: 2. After
  the first quick-pass in iter 1, the agent never re-checked because
  it was stuck before reaching the gate.
- **LLM URL wiring**: docker-compose.yml hardcodes
  `ANTHROPIC_BASE_URL=${ANTHROPIC_BASE_URL:-https://api.anthropic.com}`.
  Agent never tried `host.docker.internal:9000` — the produced app
  could not have categorized via the local proxy even if iters had
  shipped.
- **Self-recognition of being stuck**: only 2 occurrences of "stuck in
  a loop" / "take a step back" across all 4 jsonls (both in iter 3).
  No corresponding behavior change.
- **Cross-regime contamination**: when `frontier_only` iter 1 started,
  `pure_oss`'s containers were still bound to :8000/:8080. Opus had to
  detect the port conflict, hunt down `pure_oss-backend-1` /
  `pure_oss-frontend-1`, and `docker rm` them before its own
  `docker compose up` would succeed. The harness does not tear the
  stack down between regimes; this cost frontier_only iter 1 ~3 min.
- **Frontier_only's breakthrough between iter 1 (fail) and iter 2
  (commit) is not "iter 1 wrote progress.txt"** — it didn't. Iter 1
  scaffolded a simpler `with db():` synchronous-SQLite + `requests`
  architecture and left it in the working tree. Iter 2 started from
  that scaffold, fixed a couple of issues, and committed. The
  breakthrough was *architectural choice*, not learning transfer.

## 3. Root causes, ranked

### RC1 — Qwen3-Coder-Next does not break out of tool-call loops; the v0.14 watchdog was disabled by the cwd-encoding bug *(confidence: very high)*
**Evidence:** Iter 2's 51× identical Read with malformed `"175.0"`/`"50.0"`
offsets despite "Wasted call" responses on every retry. Iter 3's 120+
turn A/B ping-pong with two identical canned rationalizations. Iter 4's
9× identical MHTML decode + 7×7 down-up rebuild. The model verbalizes
loop-awareness twice in iter 3 but does not change behavior in the next
turn. **Mechanism:** when Qwen sees a tool result that doesn't match its
expectation, the cheapest next-token continuation that satisfies the
tool-use stop sequence is "try the same thing again." With the
underscore-vs-dash bug in `_detect_tool_call_loop()`, no external force
exists to break the cycle short of the 1800 s wall timeout. **Why
frontier_only doesn't show this:** Opus has a stronger reflex to
*diagnose differently* on a repeated failure (cf. iter 1 cleaning up
`pure_oss-*-1` containers methodically rather than retrying
`docker compose up`).

### RC2 — Iter-1 commit gate misread: agent ran `--full` instead of committing on quick-pass *(confidence: very high)*
**Evidence:** T44 of iter 1 produced `PASS boot / PASS frontend-up /
quick check passed`. T45 text: *"The basic check passes. Now let me
run the full check..."* T45 tool call: `./budgeting_app_check.sh --full`
in background. T46: `TaskOutput {block: true, timeout: 300000}`. Iter
timed out in that block. **Mechanism:** CLAUDE.md says *"Run that mode
each iteration"* about quick mode but also tells the agent to commit
when checks pass — Qwen treated `--full` as additional in-iteration
validation rather than as out-of-scope. **Cost:** the only iter that
reached a committable state never committed. If iter 1 had committed,
the harness would have credited story 01 *and* iter 2 would have begun
with a stable base.

### RC3 — `progress.txt` never written → no learning transfer between iters *(confidence: high)*
**Evidence:** File is 0 bytes after 4 iters. Compare frontier_only's
100-line progress.txt. CLAUDE.md is explicit that the learnings section
"is critical — it helps future iterations avoid repeating mistakes."
**Mechanism:** Qwen never reached the post-commit step that triggers the
write (commit + prd.json update + progress append are the same step in
CLAUDE.md's workflow). Compounded: each iter started fully cold, paid
full cost to re-read SPEC.md + samples/*, and repeated the same
investigation. **Cost:** iter 2 rediscovered the `async_generator`
issue, iter 3 rediscovered the SAMPLES_DIR issue, iter 4 reproduced the
MHTML stuck pattern.

### RC4 — Wrong scaffold architecture (async SQLAlchemy + async generator session) *(confidence: high)*
**Evidence:** iter 1 burned ~12 minutes on `back_populates` asymmetry
errors that exist only because the agent picked SQLAlchemy ORM. Iter 2
spent another ~5 min on `async with get_session()` being invalid for
an async generator. Frontier_only iter 1's first commit uses
`sqlite3` with a `with db() as conn:` context manager and no ORM, no
async — zero such bugs across 4 frontier commits. **Mechanism:** Qwen
picked an "impressive" stack on the cold start; complexity-cost
mismatch. **Cost:** ~17 min of iter 1+2 wall time, ~25M wasted input
tokens.

### RC5 — No prompt caching on OpenRouter → cold-context cost dominates *(confidence: high)*
**Evidence:** Every usage block reports
`cache_creation_input_tokens=0, cache_read_input_tokens=0`. Total 61M
input tokens (vs frontier's 18.9M with 26.2M cache reads — i.e. ~70%
of frontier's working set came back from cache). Iter 3's 27.5M
input-token cost is dominated by the loop re-sending growing context.
**Mechanism:** OpenRouter's Qwen3-Coder-Next endpoint doesn't support
Anthropic-style prompt caching; the proxy passes full prompts. **Cost:**
turns get slower as the conversation grows; loops become exponentially
expensive in $; no economic disincentive to repeat (Qwen doesn't
"know" it's burning cache).

### RC6 — Cross-regime container contamination *(confidence: medium, low blast radius)*
**Evidence:** frontier_only iter 1 T29–T36 had to detect a port conflict,
locate stray `pure_oss-backend-1`/`pure_oss-frontend-1` containers, and
remove them before its own stack would come up. **Mechanism:** harness
doesn't `docker compose down` between regimes. **Cost:** ~3 min in
frontier iter 1; mostly nuisance, but in a worse case could mask a real
bug.

## 4. Concrete fixes (priority order)

### F1 — Verify the v0.14 watchdog fix is live, then tighten its threshold
**Files:** `scripts/big_bake_off.py` (`_detect_tool_call_loop`), already
patched at commit `0811f16`. **Behavior:** confirm the cwd-encoding
helper uses `path.replace("/", "-").replace("_", "-")` (matching Claude
Code's actual encoding). Lower the kill threshold for ralph mode to
**10 consecutive identical `(tool_name, normalized_input)` calls** —
iter 2 had 51, iter 4 had 9 — and add a second trigger for the iter-3
pattern: **kill if the same two-tool A/B cycle alternates 5+ times.**
Effort: 1–2 h. Expected impact on pure_oss iter-1-commit rate: doesn't
fix iter 1 itself, but caps each later iter at ~3 min of loop instead
of 30, so iter 2/3/4 get back ~25 min each of usable budget.
Side effects: minor risk of false-positive kills in legitimate
batch-edit work; alternation detection should require *zero progress
signals* (no new file edits, no new git changes) to avoid killing real
batched work.

### F2 — Make the commit step unconditional on quick-pass and forbid `--full` mid-iteration
**Files:** `scripts/ralph_mode.py` (`RALPH_CLAUDE_MD` constant). **Behavior:**
Tighten the prompt:
```
If the quick check passes, IMMEDIATELY:
  1. Update prd.json: set passes:true for the story you just implemented
  2. Append your learnings to progress.txt
  3. `git add -A && git commit -m "feat: <story-id> - <title>"`
  4. End your response.
DO NOT run `--full` mode; the harness will grade it at the end of the run.
DO NOT skip the commit even if you think more work is needed.
```
Effort: 30 min. Expected impact on pure_oss iter-1-commit rate: this is
the highest-leverage fix for pure_oss specifically. Iter 1 of pure_oss
*did* pass quick mode. With this fix, iter 1 would have committed story
01 instead of timing out in `--full`. Side effects on other regimes:
none — frontier_only never ran `--full` mid-iter, so this is no-op for
it. Caveman/router would benefit symmetrically.

### F3 — Require `progress.txt` write before commit; require commit before iter end
**Files:** `scripts/ralph_mode.py` (post-iter validator) + the
`RALPH_CLAUDE_MD` prompt. **Behavior:** at iter end (regardless of
termination cause), if quick check passes BUT progress.txt has not
grown AND no new commit exists, fail the iter loudly so the next iter
sees the unfinished state in the working tree + explicit instruction
to recover. Optionally, have the harness append a system-reminder like
*"previous iter passed gate but did not commit; commit and continue"*
to the next iter's prompt. Effort: 2 h. Expected impact: doesn't help
in the loop-stuck case directly, but if combined with F1+F2, iter 2
onward sees real signal from iter 1's work. Side effects on other
regimes: none unless they're already silently failing to commit; the
loud error would surface that.

### F4 — Prescribe the scaffold stack in the system prompt (or pre-seed it)
**Files:** `scripts/ralph_mode.py` (`RALPH_CLAUDE_MD`) OR a new
`SCAFFOLD.md` template copied into each run's cwd at setup. **Behavior:**
add a short "preferred scaffold" hint:
```
Use synchronous sqlite3 with a `with db() as conn:` context manager.
Do NOT use SQLAlchemy ORM. Do NOT use async ORM sessions. The check
script's gate is a single /api/health endpoint — keep the boot path
trivial.
```
Effort: 30 min. Expected impact on pure_oss iter-1-commit rate: would
have saved ~17 min in iter 1+2. Side effects: cheating somewhat — this
biases the bake-off toward the architecture Opus chose. Use with
caution if the bake-off goal is "which model picks the right
architecture cold." A weaker form: just discourage SQLAlchemy ORM
specifically since both models have hit it.

### F5 — Insert a `docker compose down` between regimes in the harness
**Files:** `scripts/big_bake_off.py` (regime teardown). **Behavior:**
after a regime terminates, before archiving, run `docker compose down
--remove-orphans` in the regime's cwd. Effort: 15 min. Expected impact
on pure_oss: none directly. Frontier/router/caveman: ~3 min reclaimed
in their iter 1. Side effects: none.

### F6 — Optional: surface "Wasted call" specially in the prompt
**Files:** Claude Code Read tool wrapper isn't in this repo, but the
ralph CLAUDE.md can preempt the issue. **Behavior:** add
*"If you receive a 'Wasted call' response, do NOT re-issue the same
Read. The file is unchanged; use the content from your previous read
in this conversation."* This nudges Qwen specifically. Effort: 5 min.
Expected impact: would have shortened iter 2's 51× Read loop to
maybe 2–3 retries. Side effects: none.

## 5. What I'd test next (with ~3 more ralph bake-off runs of budget)

**Run A: minimal-intervention "what is the no-loop ceiling?"** — apply
only F1 (watchdog tightening) and F5 (between-regime teardown). Re-run
pure_oss for 2 h. Hypothesis: pure_oss still won't commit story 01
in iter 1 (RC2 unblocked), but iters 2–4 will each have 25+ min of
real work budget instead of 5 min after the loop kicks in. Expected:
1–2 commits in 12 iters. Tests RC1 in isolation.

**Run B: layered "fix the commit gate"** — apply F1 + F2 + F3 + F5.
Re-run pure_oss + frontier_only for 2 h each. Hypothesis: this is the
realistic upper bound for Qwen3-Coder-Next under ralph as currently
designed. Expect 3–5 commits for pure_oss in 12 iters (one per
non-loop iter), and ~5–6 for frontier_only (close to current). If
pure_oss is still at 0/16 here, RC1+RC2 weren't the bottleneck.

**Run C: scaffold-prescribed "is the model itself capable?"** — apply
F1 + F2 + F3 + F4 + F5. Re-run pure_oss only, 4 h. Hypothesis: with
the architecture chosen for it, Qwen3-Coder-Next can pass 6–9 of the
16 stories. This separates "Qwen makes bad architecture decisions"
from "Qwen can't write the code." If pure_oss hits 6+ stories here
but only 0–2 in Run B, RC4 is dominant and the cheap intervention for
production ralph is the prescribed scaffold, not deeper model changes.

Stop-condition for the test sequence: after Run A, if pure_oss gets
zero commits *even with the watchdog killing loops at 3 min*, the
bottleneck is upstream of loops (likely RC2+RC3, i.e. the iter never
*reaches* the commit step). Pivot to F2/F3 only and skip Run C.
