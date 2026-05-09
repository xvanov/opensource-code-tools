from __future__ import annotations

from tier.tools.validate import quality_check_anthropic_message


def test_text_response_passes() -> None:
    msg = {"content": [{"type": "text", "text": "hello"}]}
    assert quality_check_anthropic_message(msg).ok


def test_empty_content_fails() -> None:
    res = quality_check_anthropic_message({"content": []})
    assert not res.ok
    assert "empty" in res.reason


def test_only_empty_text_fails() -> None:
    res = quality_check_anthropic_message({"content": [{"type": "text", "text": ""}]})
    assert not res.ok


def test_hallucinated_tool_name_fails() -> None:
    msg = {
        "content": [
            {"type": "tool_use", "id": "toolu_x", "name": "MagicTool", "input": {}}
        ]
    }
    res = quality_check_anthropic_message(
        msg, request_tools=[{"name": "Read", "input_schema": {}}]
    )
    assert not res.ok
    assert "hallucinated" in res.reason


def test_tool_call_with_offered_name_passes() -> None:
    msg = {
        "content": [
            {"type": "tool_use", "id": "toolu_x", "name": "Read", "input": {"path": "/x"}}
        ]
    }
    res = quality_check_anthropic_message(
        msg, request_tools=[{"name": "Read", "input_schema": {}}]
    )
    assert res.ok


def test_tool_input_not_dict_fails() -> None:
    msg = {
        "content": [
            {"type": "tool_use", "id": "toolu_x", "name": "Read", "input": "not a dict"}
        ]
    }
    res = quality_check_anthropic_message(
        msg, request_tools=[{"name": "Read", "input_schema": {}}]
    )
    assert not res.ok
