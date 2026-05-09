"""Tests for the per-request tier classifier."""
from __future__ import annotations

from tier.classifier import Classifier


def _msg(content: str) -> dict:
    return {"role": "user", "content": content}


def test_default_request_goes_to_mid() -> None:
    c = Classifier()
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


def test_planning_keyword_forces_frontier() -> None:
    c = Classifier()
    v = c.classify({"messages": [_msg("plan the migration to multi-tenant")]})
    assert v.tier == "frontier"


def test_sensitive_path_forces_frontier() -> None:
    c = Classifier()
    v = c.classify({"messages": [_msg("update the file at src/auth/oauth.py")]})
    assert v.tier == "frontier"


def test_read_only_tools_with_small_context_routes_low() -> None:
    c = Classifier()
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
    c = Classifier()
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
    c = Classifier()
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


def test_review_keyword_routes_frontier() -> None:
    c = Classifier()
    v = c.classify({"messages": [_msg("review this PR for security issues")]})
    assert v.tier == "frontier"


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
