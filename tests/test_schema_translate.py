"""Tests for Anthropic ↔ OpenAI schema translation."""
from __future__ import annotations

import json

from tier.tools.schema_translate import (
    anthropic_request_to_openai,
    openai_response_to_anthropic,
)


# ───────────── request translation ─────────────


def test_simple_text_request() -> None:
    req = {
        "model": "claude-opus-4-7",
        "max_tokens": 100,
        "messages": [{"role": "user", "content": "hi"}],
    }
    out = anthropic_request_to_openai(req)
    assert out["max_tokens"] == 100
    assert out["messages"] == [{"role": "user", "content": "hi"}]
    assert "model" not in out  # adapter sets model


def test_system_prompt_string() -> None:
    req = {"max_tokens": 1, "system": "you are helpful", "messages": []}
    out = anthropic_request_to_openai(req)
    assert out["messages"][0] == {"role": "system", "content": "you are helpful"}


def test_system_prompt_blocks() -> None:
    req = {
        "max_tokens": 1,
        "system": [{"type": "text", "text": "first"}, {"type": "text", "text": "second"}],
        "messages": [],
    }
    out = anthropic_request_to_openai(req)
    assert out["messages"][0]["role"] == "system"
    assert "first" in out["messages"][0]["content"]
    assert "second" in out["messages"][0]["content"]


def test_assistant_with_tool_use_translates() -> None:
    req = {
        "max_tokens": 1,
        "messages": [
            {"role": "user", "content": "look it up"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "let me check"},
                    {
                        "type": "tool_use",
                        "id": "toolu_abc",
                        "name": "Read",
                        "input": {"path": "/etc/hosts"},
                    },
                ],
            },
        ],
    }
    out = anthropic_request_to_openai(req)
    assert len(out["messages"]) == 2
    assistant = out["messages"][1]
    assert assistant["role"] == "assistant"
    assert assistant["content"] == "let me check"
    assert assistant["tool_calls"][0]["id"] == "toolu_abc"
    assert assistant["tool_calls"][0]["function"]["name"] == "Read"
    args = json.loads(assistant["tool_calls"][0]["function"]["arguments"])
    assert args == {"path": "/etc/hosts"}


def test_tool_result_user_message_splits() -> None:
    req = {
        "max_tokens": 1,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_abc",
                        "content": "127.0.0.1 localhost",
                    },
                    {"type": "text", "text": "now what?"},
                ],
            }
        ],
    }
    out = anthropic_request_to_openai(req)
    assert len(out["messages"]) == 2
    tool_msg = out["messages"][0]
    user_msg = out["messages"][1]
    assert tool_msg["role"] == "tool"
    assert tool_msg["tool_call_id"] == "toolu_abc"
    assert tool_msg["content"] == "127.0.0.1 localhost"
    assert user_msg["role"] == "user"
    assert user_msg["content"] == "now what?"


def test_tool_result_with_block_content_concatenates() -> None:
    req = {
        "max_tokens": 1,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_x",
                        "content": [
                            {"type": "text", "text": "line1"},
                            {"type": "text", "text": "line2"},
                        ],
                    }
                ],
            }
        ],
    }
    out = anthropic_request_to_openai(req)
    assert out["messages"][0]["content"] == "line1\nline2"


def test_tool_definitions_translate() -> None:
    req = {
        "max_tokens": 1,
        "messages": [],
        "tools": [
            {
                "name": "Read",
                "description": "read a file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            }
        ],
    }
    out = anthropic_request_to_openai(req)
    tool = out["tools"][0]
    assert tool["type"] == "function"
    assert tool["function"]["name"] == "Read"
    assert tool["function"]["parameters"]["properties"]["path"]["type"] == "string"


def test_tool_choice_any_maps_to_required() -> None:
    out = anthropic_request_to_openai(
        {"max_tokens": 1, "messages": [], "tool_choice": {"type": "any"}}
    )
    assert out["tool_choice"] == "required"


def test_tool_choice_specific_tool() -> None:
    out = anthropic_request_to_openai(
        {"max_tokens": 1, "messages": [], "tool_choice": {"type": "tool", "name": "Read"}}
    )
    assert out["tool_choice"] == {"type": "function", "function": {"name": "Read"}}


def test_stop_sequences_renamed() -> None:
    out = anthropic_request_to_openai(
        {"max_tokens": 1, "messages": [], "stop_sequences": ["END"]}
    )
    assert out["stop"] == ["END"]


# ───────────── response translation ─────────────


def test_response_text_only() -> None:
    resp = {
        "id": "chatcmpl-x",
        "model": "qwen/qwen-2.5-coder-32b-instruct",
        "choices": [
            {"message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1},
    }
    out = openai_response_to_anthropic(resp)
    assert out["type"] == "message"
    assert out["role"] == "assistant"
    assert out["content"] == [{"type": "text", "text": "hello"}]
    assert out["stop_reason"] == "end_turn"
    assert out["usage"]["input_tokens"] == 5
    assert out["usage"]["output_tokens"] == 1


def test_response_tool_calls_become_tool_use_blocks() -> None:
    resp = {
        "id": "chatcmpl-y",
        "model": "qwen",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "looking it up",
                    "tool_calls": [
                        {
                            "id": "call_123",
                            "type": "function",
                            "function": {
                                "name": "Read",
                                "arguments": '{"path":"/etc/hosts"}',
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }
    out = openai_response_to_anthropic(resp)
    assert out["stop_reason"] == "tool_use"
    assert out["content"][0] == {"type": "text", "text": "looking it up"}
    tu = out["content"][1]
    assert tu["type"] == "tool_use"
    assert tu["name"] == "Read"
    assert tu["input"] == {"path": "/etc/hosts"}
    # call_xxx should be rewritten to toolu_xxx for Anthropic-format consistency
    assert tu["id"].startswith("toolu_")


def test_response_malformed_args_become_empty_object() -> None:
    resp = {
        "model": "qwen",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "Read", "arguments": "not json"},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {},
    }
    out = openai_response_to_anthropic(resp)
    assert out["content"][0]["input"] == {}


def test_response_finish_length_maps_to_max_tokens() -> None:
    resp = {
        "model": "qwen",
        "choices": [{"message": {"role": "assistant", "content": "x"}, "finish_reason": "length"}],
        "usage": {},
    }
    out = openai_response_to_anthropic(resp)
    assert out["stop_reason"] == "max_tokens"


def test_round_trip_preserves_tool_id_when_already_toolu() -> None:
    resp = {
        "model": "qwen",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "toolu_existing",
                            "type": "function",
                            "function": {"name": "Read", "arguments": "{}"},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {},
    }
    out = openai_response_to_anthropic(resp)
    assert out["content"][0]["id"] == "toolu_existing"
