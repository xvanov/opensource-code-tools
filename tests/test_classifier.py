"""Tests for the per-request tier classifier."""
from __future__ import annotations

from tier.classifier import Classifier


def _msg(content: str) -> dict:
    return {"role": "user", "content": content}


def test_default_request_goes_to_mid() -> None:
    # Disable first-turn-frontier so we can test the actual default fallback (mid) on a
    # bare 1-message request. With first_n=3 the same request would go to frontier.
    c = Classifier(first_n_user_messages_frontier=0)
    v = c.classify(
        {"messages": [_msg("write a function that adds two numbers")], "tools": []}
    )
    assert v.tier == "mid"


def test_image_content_forces_frontier() -> None:
    c = Classifier()
    v = c.classify(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "data": "..."}},
                        {"type": "text", "text": "what's this?"},
                    ],
                }
            ]
        }
    )
    assert v.tier == "frontier"
    assert "image" in v.reason


def test_planning_keyword_only_fires_when_configured() -> None:
    # By default, planning keywords are disabled — system-prompt poisoning broke them
    # on real Claude Code traffic. They must be opted into via constructor.
    c_default = Classifier(first_n_user_messages_frontier=0)
    v_default = c_default.classify({"messages": [_msg("plan the migration to multi-tenant")]})
    assert v_default.tier == "mid"

    c_opt_in = Classifier(
        planning_keywords=("plan ",), first_n_user_messages_frontier=0
    )
    v_opt_in = c_opt_in.classify({"messages": [_msg("plan the migration to multi-tenant")]})
    assert v_opt_in.tier == "frontier"


def test_planning_keyword_does_not_match_system_prompt_when_configured() -> None:
    """The poison case: system prompt contains 'plan' but user message doesn't.
    Even with the rule enabled, the system prompt must NOT trigger it."""
    c = Classifier(planning_keywords=("plan ",), first_n_user_messages_frontier=0)
    v = c.classify(
        {
            "system": "You are a coder. Use plan and design and review patterns.",
            "messages": [_msg("write a one-line python function that adds 1+1")],
        }
    )
    assert v.tier == "mid"


def test_sensitive_path_only_fires_when_configured() -> None:
    c_default = Classifier(first_n_user_messages_frontier=0)
    v_default = c_default.classify(
        {"messages": [_msg("update the file at src/auth/oauth.py")]}
    )
    assert v_default.tier == "mid"

    c_opt_in = Classifier(
        sensitive_paths=("auth/",), first_n_user_messages_frontier=0
    )
    v_opt_in = c_opt_in.classify(
        {"messages": [_msg("update the file at src/auth/oauth.py")]}
    )
    assert v_opt_in.tier == "frontier"


def test_stuck_same_tool_call_streak_escalates() -> None:
    """The v0.10 Venmo-loop case: 5 identical Bash calls in a row → escalate to frontier."""
    from tier.classifier import StuckDetectorConfig

    same_bash = {
        "type": "tool_use",
        "id": "toolu_x",
        "name": "Bash",
        "input": {"command": "grep foo bar.html"},
    }
    msgs = [_msg("u1")]
    for _ in range(5):
        msgs.append({"role": "assistant", "content": [same_bash]})
        msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_x", "content": ""}]})

    c = Classifier(first_n_user_messages_frontier=0, stuck=StuckDetectorConfig(same_tool_call_streak=5))
    v = c.classify({"messages": msgs})
    assert v.tier == "frontier"
    assert "same tool call" in v.reason
    assert "Bash" in v.reason


def test_stuck_same_tool_call_streak_broken_by_different_input() -> None:
    """If the inputs differ (even slightly), it's not a loop."""
    from tier.classifier import StuckDetectorConfig

    msgs = [_msg("u1")]
    for i in range(5):
        msgs.append({"role": "assistant", "content": [{
            "type": "tool_use", "id": f"t{i}", "name": "Bash",
            "input": {"command": f"echo {i}"},  # different each time
        }]})
        msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": ""}]})
    c = Classifier(first_n_user_messages_frontier=0, stuck=StuckDetectorConfig(same_tool_call_streak=5))
    v = c.classify({"messages": msgs})
    assert v.tier != "frontier" or "same tool call" not in v.reason


def test_stuck_high_tool_error_rate_escalates() -> None:
    """4 of 5 recent tool_results are errors → escalate."""
    from tier.classifier import StuckDetectorConfig

    msgs = [_msg("u1")]
    for i, is_err in enumerate([True, True, False, True, True]):
        msgs.append({"role": "assistant", "content": [{
            "type": "tool_use", "id": f"t{i}", "name": "Bash", "input": {"command": f"x{i}"}
        }]})
        msgs.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"t{i}", "content": "err", "is_error": is_err}
        ]})
    c = Classifier(first_n_user_messages_frontier=0, stuck=StuckDetectorConfig(
        tool_error_window=5, tool_error_threshold=0.7
    ))
    v = c.classify({"messages": msgs})
    assert v.tier == "frontier"
    assert "tool-error rate" in v.reason


def test_stuck_deep_thinking_turn_escalates() -> None:
    """Last assistant turn was a long text dump with no tool calls → escalate."""
    from tier.classifier import StuckDetectorConfig

    long_text = "x" * 5000
    msgs = [
        _msg("u1"),
        {"role": "assistant", "content": [{"type": "text", "text": long_text}]},
        _msg("u2"),
    ]
    # First-N rule would also fire on this, so test with first_n=0 to isolate the stuck rule
    c = Classifier(first_n_user_messages_frontier=0, stuck=StuckDetectorConfig(deep_thinking_chars=4000))
    v = c.classify({"messages": msgs})
    assert v.tier == "frontier"
    assert "deep-thinking" in v.reason


def test_stuck_no_progress_escalates() -> None:
    """8 assistant turns with no Write/Edit calls → escalate."""
    from tier.classifier import StuckDetectorConfig

    msgs = [_msg("u1")]
    for i in range(8):
        # Bash and Read only — no Write/Edit
        msgs.append({"role": "assistant", "content": [{
            "type": "tool_use", "id": f"t{i}", "name": "Bash", "input": {"command": f"x{i}"}
        }]})
        msgs.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"t{i}", "content": "ok"}
        ]})
    c = Classifier(first_n_user_messages_frontier=0, stuck=StuckDetectorConfig(
        same_tool_call_streak=0,  # disable streak to isolate the no-progress signal
        no_progress_turns=8,
    ))
    v = c.classify({"messages": msgs})
    assert v.tier == "frontier"
    assert "no file writes" in v.reason


def test_stuck_disabled_when_config_zeroed() -> None:
    """Passing all zero thresholds disables stuck detection entirely."""
    from tier.classifier import StuckDetectorConfig

    same_bash = {"type": "tool_use", "id": "t", "name": "Bash", "input": {"command": "x"}}
    msgs = [_msg("u1")]
    for _ in range(20):
        msgs.append({"role": "assistant", "content": [same_bash]})
        msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": ""}]})
    c = Classifier(first_n_user_messages_frontier=0, stuck=StuckDetectorConfig.disabled())
    v = c.classify({"messages": msgs})
    # Without the stuck rule, we fall through to the default (mid).
    assert v.tier == "mid"


def test_first_n_user_messages_routes_frontier() -> None:
    """The replacement for planning-keyword routing: first N user messages of a fresh
    conversation route to frontier (planning bias), then to mid (execution)."""
    c = Classifier(first_n_user_messages_frontier=3)
    # Turn 1: only user message
    v1 = c.classify({"messages": [_msg("build me a thing")]})
    assert v1.tier == "frontier"
    # Turn 2: 2 user messages
    msgs2 = [
        _msg("build me a thing"),
        {"role": "assistant", "content": "ok"},
        _msg("here's the tool result"),
    ]
    v2 = c.classify({"messages": msgs2})
    assert v2.tier == "frontier"
    # Turn 4: 4 user messages — past the threshold, falls back to default (mid)
    msgs4 = msgs2 + [
        {"role": "assistant", "content": "ok2"},
        _msg("more"),
        {"role": "assistant", "content": "ok3"},
        _msg("even more"),
    ]
    v4 = c.classify({"messages": msgs4})
    assert v4.tier == "mid"


def test_read_only_tools_with_small_context_routes_low() -> None:
    # Disable first-N-turns rule so tool-palette routing is exercised on a 1-msg request.
    c = Classifier(first_n_user_messages_frontier=0)
    v = c.classify(
        {
            "messages": [_msg("find every reference to the foo function")],
            "tools": [
                {"name": "Read", "input_schema": {}},
                {"name": "Grep", "input_schema": {}},
                {"name": "Glob", "input_schema": {}},
            ],
        }
    )
    assert v.tier == "low"


def test_write_tools_disqualify_low_even_with_small_context() -> None:
    c = Classifier(first_n_user_messages_frontier=0)
    v = c.classify(
        {
            "messages": [_msg("rename foo to bar everywhere")],
            "tools": [
                {"name": "Read", "input_schema": {}},
                {"name": "Edit", "input_schema": {}},
            ],
        }
    )
    assert v.tier == "mid"


def test_x_tier_header_overrides() -> None:
    c = Classifier()
    v = c.classify(
        {"messages": [_msg("hi")]},
        headers={"x-tier": "low"},
    )
    assert v.tier == "low"
    assert "override" in v.reason


def test_x_tier_header_invalid_falls_through() -> None:
    c = Classifier(first_n_user_messages_frontier=0)
    v = c.classify(
        {"messages": [_msg("write a function")]},
        headers={"x-tier": "magic-tier"},
    )
    # Invalid override is ignored; we get the default route.
    assert v.tier == "mid"


def test_long_context_forces_frontier() -> None:
    c = Classifier(long_context_tokens=100)
    big_text = "x" * (100 * 4 + 100)  # comfortably > 100 tokens with 4-char heuristic
    v = c.classify({"messages": [_msg(big_text)]})
    assert v.tier == "frontier"
    assert "context" in v.reason


def test_review_keyword_only_fires_when_configured() -> None:
    c_default = Classifier(first_n_user_messages_frontier=0)
    v_default = c_default.classify({"messages": [_msg("review this PR for security issues")]})
    assert v_default.tier == "mid"

    c_opt_in = Classifier(planning_keywords=("review",), first_n_user_messages_frontier=0)
    v_opt_in = c_opt_in.classify({"messages": [_msg("review this PR for security issues")]})
    assert v_opt_in.tier == "frontier"


def test_force_tier_overrides_everything() -> None:
    c = Classifier(force_tier="low")
    # A planning prompt that would normally go to frontier MUST go to low when forced.
    v = c.classify({"messages": [_msg("plan a migration to multi-tenant")]})
    assert v.tier == "low"
    assert "TIER_FORCE_TIER" in v.reason


def test_force_tier_invalid_raises() -> None:
    import pytest
    with pytest.raises(ValueError, match="force_tier"):
        Classifier(force_tier="bogus")
