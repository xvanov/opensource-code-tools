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

**v0.0.1** — Phase 0 (passthrough proxy). Forwards every request to Anthropic unchanged so we can
validate the API surface against Claude Code. Tier routing arrives in v0.1.

## Quick start

```bash
cd /home/k/tier
uv sync
export ANTHROPIC_API_KEY=sk-ant-...
uv run tier serve              # listens on http://localhost:9000

# in another shell:
ANTHROPIC_BASE_URL=http://localhost:9000 claude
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
- [ ] **Phase 1** — Mid tier (Qwen-32B) via OpenRouter; rule-based classifier; tool-schema adapter.
- [ ] **Phase 2** — Low tier (Qwen-7B) with read-only tool fence.
- [ ] **Phase 3** — Quality gate, escalation, SQLite telemetry, `tier stats` CLI.
- [ ] **Phase 4** — Bake-off harness comparing pure Opus / tier-routed / pure Qwen-32B on a real
  app build.

## Development

```bash
uv sync --group dev
uv run pytest                  # run tests
uv run ruff check .            # lint
uv run tier serve --reload     # dev mode with hot reload
```

## License

Internal — INNERGY.
