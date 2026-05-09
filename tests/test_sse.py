"""SSE parser + Anthropic usage tap."""
from __future__ import annotations

from tier.sse import SSETapParser, UsageTap


def test_parses_event_with_data() -> None:
    p = SSETapParser()
    chunk = b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":42}}}\n\n'
    events = p.feed(chunk)
    assert len(events) == 1
    assert events[0].event == "message_start"
    assert events[0].data["message"]["usage"]["input_tokens"] == 42


def test_handles_chunk_split_mid_event() -> None:
    p = SSETapParser()
    a = b'event: message_delta\ndata: {"type":"mes'
    b = b'sage_delta","usage":{"output_tokens":7}}\n\n'
    assert p.feed(a) == []
    events = p.feed(b)
    assert len(events) == 1
    assert events[0].event == "message_delta"
    assert events[0].data["usage"]["output_tokens"] == 7


def test_handles_multiple_events_in_one_chunk() -> None:
    p = SSETapParser()
    chunk = (
        b'event: a\ndata: {"x":1}\n\n'
        b'event: b\ndata: {"y":2}\n\n'
    )
    events = p.feed(chunk)
    assert len(events) == 2
    assert events[0].event == "a"
    assert events[1].event == "b"


def test_ignores_invalid_json_data() -> None:
    p = SSETapParser()
    chunk = b"event: ping\ndata: not-json\n\n"
    events = p.feed(chunk)
    assert len(events) == 1
    assert events[0].event == "ping"
    assert events[0].data is None


def test_usage_tap_picks_up_input_then_output() -> None:
    p = SSETapParser()
    tap = UsageTap()
    stream = (
        b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":195}}}\n\n'
        b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"text":"hi"}}\n\n'
        b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":12}}\n\n'
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    )
    for ev in p.feed(stream):
        tap.update(ev)
    assert tap.input_tokens == 195
    assert tap.output_tokens == 12
    assert tap.stop_reason == "end_turn"
