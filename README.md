# tier

A drop-in Anthropic-API-compatible proxy that routes each request to the cheapest tier of model
that can handle it, while keeping Claude Code and BMAD workflows unchanged.

```
Claude Code / BMAD
       │  Anthropic API
       ▼
   tier proxy  ──┬──▶ Anthropic Opus 4.7   (frontier — planning, review)
   (:9000)      ├──▶ Qwen2.5-Coder-32B    (mid — implementation, refactor, tests)
                └──▶ Qwen2.5-Coder-7B     (low — search/lookup, read-only tools)
```

The proxy classifies each request from per-call signals (tool list, prompt content, context size,
conversation depth) and dispatches to the right tier. Frontier is reserved for planning and
complex decisions; cheaper tiers handle grunt work. On worker failure, requests escalate up one
tier (max 2 hops).

## Status

**v0.1.0** — proxy + classifier + OpenRouter mid/low tiers + escalation + telemetry + bake-off
harness. Real end-to-end tested against api.anthropic.com (subscription OAuth) and
openrouter.ai. Phase 0–4 of the design plan are landed.

## Quick start

```bash
cd /home/k/tier
uv sync

# Auth — pick ONE for the frontier tier:
#   (a) use your existing Claude Code subscription (default — TIER_FRONTIER_AUTH=oauth_local)
#   (b) export ANTHROPIC_API_KEY=sk-ant-...   (and set TIER_FRONTIER_AUTH=api_key)
#   (c) just relay whatever the client sends   (TIER_FRONTIER_AUTH=relay)
# Plus an OpenRouter key for the OSS tiers:
echo 'OPENROUTER_API_KEY=sk-or-...' >> .env

uv run tier serve              # listens on http://localhost:9000

# in another shell:
ANTHROPIC_BASE_URL=http://localhost:9000 claude
```

Watch traffic with `uv run tier stats`:

```
total calls: 17

tier            n     in_tok    out_tok   avg_ms   esc   err
------------------------------------------------------------
mid             9       4382        612      980     2     0
low             5        890         34      450     0     0
frontier        3       7104       1208     1820     0     0
```

## Configuration

Environment variables (also accepted via `.env` in the working directory):

| Var | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Forwarded to Anthropic for the frontier tier. |
| `OPENROUTER_API_KEY` | — | Used by the OSS-tier adapter (Phase 1+). |
| `TIER_HOST` | `127.0.0.1` | Bind address. |
| `TIER_PORT` | `9000` | Bind port. |
| `TIER_CONFIG` | `configs/default.yaml` | YAML config for tier definitions and routing rules. |
| `TIER_LOG_LEVEL` | `info` | `debug`, `info`, `warning`, `error`. |

## Architecture

See `/home/k/.claude/plans/okay-that-makes-sense-imperative-stallman.md` for the full design.

Key invariants:

1. **The router is a script, not a model** — putting an LLM in the routing path defeats the cost goal.
2. **Low tier never sees write tools** — 7B tool-calling reliability (~75% on BFCL) is fine for
   read-only operations where retries are cheap; not fine for `Edit` or `Write` where a malformed
   call could corrupt files. The classifier auto-promotes to mid when write tools are requested.
3. **Quality is a floor, not a dimension to trade off** — minimize cost subject to the floor.
4. **The proxy is framework-agnostic** — Claude Code, BMAD, and any other Anthropic-API client all
   work without changes. BMAD-specific tuning lives in a config preset, not core code.

## Phase plan

- [x] **Phase 0** — Skeleton passthrough proxy. Validates API surface.
- [x] **Phase 0.5** — Subscription OAuth, API-key, and relay auth modes for the frontier tier.
- [x] **Phase 1** — Mid tier (`qwen/qwen3-coder`) via OpenRouter; rule-based classifier;
  tool-schema adapter (Anthropic ↔ OpenAI, bidirectional).
- [x] **Phase 2** — Low tier (`qwen/qwen3-8b`) with read-only tool fence.
- [x] **Phase 3** — Quality gate, escalation, SQLite telemetry, `tier stats` CLI.
- [x] **Phase 4** — Bake-off harness comparing frontier-only / router / mid-only / low-only on
  the same task. See `scripts/bake_off.py`.

## Bake-off

Compare the router against the alternatives on a defined task:

```bash
# Boot the proxy in one shell:
uv run tier serve

# In another, run the bake-off (downstream API calls happen here):
uv run python scripts/bake_off.py --task scripts/tasks/fibonacci.yaml
```

Each task is a YAML file: a single-turn prompt, a `max_tokens` budget, and a Python test that
gets run against the model's first fenced code block. Each regime (`frontier_only`, `router`,
`mid_only`, `low_only`) runs the same prompt through the proxy with a different `X-Tier`
header — same code path, only the routing differs. The harness reports cost, tokens, latency,
and pass/fail in a markdown table, plus the cost-reduction ratio of `router` vs `frontier_only`.

Add tasks by dropping more YAML files into `scripts/tasks/`. The schema:

```yaml
name: my_task
prompt: |
  Implement <whatever>. Reply with ONLY a python code block.
max_tokens: 1500
test:
  language: python
  test_code: |
    from solution import <fn>
    assert <fn>(...) == ...
    print("ok")
```

## Development

```bash
uv sync --group dev
uv run pytest                  # run tests
uv run ruff check .            # lint
uv run tier serve --reload     # dev mode with hot reload
```

## License

Internal — INNERGY.
