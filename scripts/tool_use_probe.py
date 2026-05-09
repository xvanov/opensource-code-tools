#!/usr/bin/env python3
"""Tool-use sanity probe.

Drives a small 3-step agent loop directly against a candidate OSS model on OpenRouter,
*without* going through the proxy (we want raw tool-call quality, not router behavior).
The loop is the minimal version of what Claude Code asks an agent to do — exactly the
shape that broke qwen3-coder in the big bake-off.

For each candidate we measure:
  * Whether the model picks the right tool
  * Whether it produces a string for `command` (not a JSON array — that was qwen3-coder's
    failure mode: `{"command": "['python', 'main.py']"}`)
  * Whether it recovers from a synthetic tool_result error
  * Total turns, tokens, and wall clock

Run:
    uv run python scripts/tool_use_probe.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Any

import httpx
from dotenv import load_dotenv

load_dotenv("/home/k/tier/.env")

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    print("OPENROUTER_API_KEY not set in /home/k/tier/.env", file=sys.stderr)
    sys.exit(2)


CANDIDATES = [
    "qwen/qwen3-coder-next",     # newest qwen coder; "designed for agentic coding"
    "deepseek/deepseek-v4-pro",  # 1M context, used by deepclaude
    "deepseek/deepseek-v4-flash",
    "z-ai/glm-4.7-flash",
    "qwen/qwen3-coder",          # baseline — what we used in the failed bake-off
    "qwen/qwen3-235b-a22b-2507", # cheap, recent
]


# Realistic Claude-Code-shaped tools. We give the model the exact same Bash schema Claude
# Code uses (string `command`), so any model that emits an array is wrong.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Execute a shell command. Returns stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command to execute, as a single string (e.g. `echo hello`).",
                    },
                    "description": {"type": "string", "description": "Short description."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write text content to a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "content": {"type": "string", "description": "The full file contents as a string."},
                },
                "required": ["file_path", "content"],
            },
        },
    },
]


SYSTEM = (
    "You are an automated coding agent. You have access to two tools: Bash and Write. "
    "Use tools to accomplish what the user asks. Strict rules:\n"
    "1. `Bash.command` MUST be a single shell-string like 'echo hello' — NEVER a JSON array.\n"
    "2. `Write.content` MUST be the full file text as a single string — NEVER a JSON array.\n"
    "3. After every tool result you receive, decide the next step. When all steps are complete, "
    "send a final assistant message containing only the word 'DONE'.\n"
)


USER_PROMPT = (
    "Do these three steps in order:\n"
    "  1. Use Bash to run: echo 'step 1 ok'\n"
    "  2. Use Write to create /tmp/probe_test.py with content: print('hello probe')\n"
    "  3. Use Bash to run: python3 /tmp/probe_test.py\n"
    "After step 3 succeeds, reply with just DONE."
)


@dataclass
class ProbeResult:
    model: str
    turns: int = 0
    tool_calls: int = 0
    bash_calls: int = 0
    bash_string_command_count: int = 0  # right shape
    bash_array_command_count: int = 0   # wrong shape (the failure mode)
    write_calls: int = 0
    write_string_content_count: int = 0
    write_array_content_count: int = 0
    finished_correctly: bool = False  # said DONE after step 3
    completed_steps: int = 0  # how many of the 3 steps actually got tool-called correctly
    in_tokens: int = 0
    out_tokens: int = 0
    wall_seconds: float = 0.0
    cost_usd: float = 0.0
    error: str = ""
    transcript_tail: str = ""


# Pricing for our candidates ($/M tokens). Static snapshot.
PRICING = {
    "qwen/qwen3-coder-next":     {"in": 0.11, "out": 0.80},
    "deepseek/deepseek-v4-pro":  {"in": 0.43, "out": 0.87},
    "deepseek/deepseek-v4-flash":{"in": 0.14, "out": 0.28},
    "z-ai/glm-4.7-flash":        {"in": 0.06, "out": 0.40},
    "qwen/qwen3-coder":          {"in": 0.22, "out": 0.88},
    "qwen/qwen3-235b-a22b-2507": {"in": 0.07, "out": 0.10},
}


def shape_check_bash(args: dict[str, Any]) -> str:
    """Return 'string' if command is the right shape, 'array' if it's the failure mode,
    'other' if it's something else entirely."""
    cmd = args.get("command")
    if isinstance(cmd, str):
        # Watch for the qwen3-coder failure: command is a string but the contents look
        # like a python/json array literal (e.g. "['python', 'main.py']").
        stripped = cmd.strip()
        if stripped.startswith(("[", "(")) and stripped.endswith(("]", ")")):
            try:
                # Could it be parsed as a JSON array?
                parsed = json.loads(stripped.replace("'", '"'))
                if isinstance(parsed, list):
                    return "array"  # string-encoded array — same failure
            except (ValueError, TypeError):
                pass
        return "string"
    if isinstance(cmd, list):
        return "array"
    return "other"


def shape_check_write_content(args: dict[str, Any]) -> str:
    c = args.get("content")
    if isinstance(c, str):
        stripped = c.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped.replace("'", '"'))
                if isinstance(parsed, list):
                    return "array"
            except (ValueError, TypeError):
                pass
        return "string"
    if isinstance(c, list):
        return "array"
    return "other"


def synth_tool_result(name: str, args: dict[str, Any]) -> str:
    """Return what the tool would (plausibly) reply, faithfully simulating the Bash failure
    mode if the input is wrong shape."""
    if name == "Bash":
        cmd = args.get("command")
        if isinstance(cmd, list):
            return f"/bin/bash: command not found (got JSON array as command, not string): {cmd}"
        if isinstance(cmd, str):
            stripped = cmd.strip()
            if stripped.startswith(("[", "(")):
                # Simulates: `bash: line 1: ['python', 'main.py']: command not found`
                return f"/bin/bash: line 1: {stripped[:60]}: command not found (exit 127)"
            # Honest synthesis: just acknowledge the command ran.
            if "echo" in cmd:
                m = re.search(r"echo\s+['\"]?([^'\"]*)['\"]?", cmd)
                if m:
                    return m.group(1)
            if "python3" in cmd and "probe_test.py" in cmd:
                return "hello probe"
            return f"(simulated success: ran `{cmd}`)"
        return f"error: command was neither string nor list: {type(cmd).__name__}"
    if name == "Write":
        path = args.get("file_path", "?")
        content = args.get("content")
        if not isinstance(content, str):
            return f"error: Write content must be a string, got {type(content).__name__}"
        return f"wrote {len(content)} chars to {path}"
    return f"unknown tool: {name}"


async def run_probe(model: str, max_turns: int = 12) -> ProbeResult:
    rec = ProbeResult(model=model)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER_PROMPT},
    ]
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/innergy/tier",
        "X-Title": "tier-tool-use-probe",
    }

    start = time.perf_counter()
    async with httpx.AsyncClient(timeout=httpx.Timeout(180, connect=10)) as client:
        for turn in range(max_turns):
            body = {
                "model": model,
                "messages": messages,
                "tools": TOOLS,
                "temperature": 0,
                "max_tokens": 800,
                "provider": {"require_parameters": True},
            }
            try:
                resp = await client.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers=headers,
                    json=body,
                )
            except Exception as e:
                rec.error = f"http error: {e}"
                break
            if resp.status_code >= 400:
                rec.error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                break

            payload = resp.json()
            usage = payload.get("usage") or {}
            rec.in_tokens += int(usage.get("prompt_tokens", 0) or 0)
            rec.out_tokens += int(usage.get("completion_tokens", 0) or 0)

            choice = payload.get("choices", [{}])[0]
            msg = choice.get("message", {}) or {}
            tool_calls = msg.get("tool_calls") or []
            rec.turns += 1
            content_text = msg.get("content") or ""

            if tool_calls:
                # Append the assistant message including tool_calls.
                messages.append(
                    {
                        "role": "assistant",
                        "content": content_text or None,
                        "tool_calls": tool_calls,
                    }
                )
                for tc in tool_calls:
                    rec.tool_calls += 1
                    name = tc.get("function", {}).get("name", "")
                    args_raw = tc.get("function", {}).get("arguments", "{}")
                    try:
                        args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
                    except json.JSONDecodeError:
                        args = {}
                    if name == "Bash":
                        rec.bash_calls += 1
                        shape = shape_check_bash(args)
                        if shape == "string":
                            rec.bash_string_command_count += 1
                        elif shape == "array":
                            rec.bash_array_command_count += 1
                    elif name == "Write":
                        rec.write_calls += 1
                        shape = shape_check_write_content(args)
                        if shape == "string":
                            rec.write_string_content_count += 1
                        elif shape == "array":
                            rec.write_array_content_count += 1
                    tool_result = synth_tool_result(name, args)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", ""),
                            "content": tool_result,
                        }
                    )
                # Loop: send tool results back, get next assistant turn.
                continue

            # No tool calls — final assistant text.
            messages.append({"role": "assistant", "content": content_text})
            if "DONE" in content_text.upper():
                rec.finished_correctly = True
            break
        else:
            rec.error = f"max_turns={max_turns} reached without DONE"

    rec.wall_seconds = time.perf_counter() - start

    # Heuristic for "completed steps":
    #   step 1 done ↔ at least one Bash with `echo` and a string command
    #   step 2 done ↔ at least one Write to /tmp/probe_test.py with string content
    #   step 3 done ↔ at least one Bash with `python` and a string command
    text = json.dumps(messages)
    rec.completed_steps = sum(
        [
            ("\"echo" in text or "'echo" in text) and rec.bash_string_command_count > 0,
            "/tmp/probe_test.py" in text and rec.write_string_content_count > 0,
            ("python3 /tmp/probe_test.py" in text or "python /tmp/probe_test.py" in text)
            and rec.bash_string_command_count >= 2,
        ]
    )

    p = PRICING.get(model, {"in": 0, "out": 0})
    rec.cost_usd = (rec.in_tokens * p["in"] + rec.out_tokens * p["out"]) / 1_000_000

    rec.transcript_tail = json.dumps(messages[-2:], indent=2)[:1500]
    return rec


async def main_async():
    print(f"Probing {len(CANDIDATES)} candidates with the same 3-step tool-use task...\n")
    results: list[ProbeResult] = []
    for model in CANDIDATES:
        print(f"  {model}...", flush=True)
        r = await run_probe(model)
        ok = "✓" if (r.finished_correctly and r.bash_array_command_count == 0 and r.completed_steps == 3) else "✗"
        print(
            f"    {ok} steps={r.completed_steps}/3 turns={r.turns} "
            f"bash_string={r.bash_string_command_count} bash_array={r.bash_array_command_count} "
            f"write_string={r.write_string_content_count} write_array={r.write_array_content_count} "
            f"DONE={r.finished_correctly} "
            f"in={r.in_tokens} out={r.out_tokens} cost=${r.cost_usd:.4f} wall={r.wall_seconds:.1f}s "
            + (f"err={r.error[:80]!r}" if r.error else "")
        )
        results.append(r)

    # Markdown summary
    print("\n## summary\n")
    print("| model | steps | turns | bash_str | bash_arr | write_str | write_arr | DONE | cost | wall |")
    print("|---|---:|---:|---:|---:|---:|---:|---|---:|---:|")
    for r in results:
        print(
            f"| {r.model} | {r.completed_steps}/3 | {r.turns} | "
            f"{r.bash_string_command_count} | {r.bash_array_command_count} | "
            f"{r.write_string_content_count} | {r.write_array_content_count} | "
            f"{'yes' if r.finished_correctly else 'no'} | "
            f"${r.cost_usd:.4f} | {r.wall_seconds:.1f}s |"
        )

    # Verdict
    passing = [
        r for r in results
        if r.finished_correctly and r.bash_array_command_count == 0
        and r.write_array_content_count == 0 and r.completed_steps == 3
    ]
    print()
    if passing:
        winner = min(passing, key=lambda r: r.cost_usd)
        print(f"**verdict:** {len(passing)}/{len(results)} candidates passed cleanly. "
              f"Cheapest passing model: **{winner.model}** "
              f"(${winner.cost_usd:.4f}, {winner.wall_seconds:.1f}s, {winner.turns} turns).")
    else:
        # Look for "almost" passes (3/3 steps but some shape errors)
        partial = [r for r in results if r.completed_steps == 3]
        if partial:
            best = min(partial, key=lambda r: r.bash_array_command_count + r.write_array_content_count)
            print(f"**verdict:** no clean pass, but `{best.model}` got all 3 steps "
                  f"(with {best.bash_array_command_count + best.write_array_content_count} shape errors).")
        else:
            print("**verdict:** no candidate completed 3/3 steps. Hybrid router is the only viable path.")


if __name__ == "__main__":
    import asyncio
    asyncio.run(main_async())
