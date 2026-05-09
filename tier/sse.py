"""Tiny SSE parser used to tap usage info out of streaming Anthropic responses.

Anthropic's event stream emits ``message_start`` (with the initial ``usage.input_tokens``) and
``message_delta`` (with cumulative ``usage.output_tokens``). We need both for telemetry without
buffering the response — clients still get bytes in real time; we just sniff the events as they
fly past.

Format (per SSE spec, with Anthropic's specifics):

    event: <event_name>\\n
    data: <json payload>\\n
    \\n

Multiple ``data:`` lines on one event are concatenated with newlines. Bytes that don't form a
complete event yet are kept in an internal buffer between calls.
"""
from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass
class SSEEvent:
    event: str
    data: dict | None  # parsed JSON, or None if data wasn't valid JSON


class SSETapParser:
    """Stateful parser. Feed it raw bytes; iterate the yielded events."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, chunk: bytes) -> list[SSEEvent]:
        self._buf.extend(chunk)
        events: list[SSEEvent] = []
        while True:
            sep = self._find_separator()
            if sep is None:
                break
            raw = bytes(self._buf[:sep])
            del self._buf[: sep + self._sep_len]
            ev = self._parse(raw)
            if ev is not None:
                events.append(ev)
        return events

    def _find_separator(self) -> int | None:
        """Find the first \\n\\n or \\r\\n\\r\\n. Sets self._sep_len accordingly."""
        for sep, length in ((b"\r\n\r\n", 4), (b"\n\n", 2)):
            idx = self._buf.find(sep)
            if idx >= 0:
                self._sep_len = length
                return idx
        return None

    @staticmethod
    def _parse(raw: bytes) -> SSEEvent | None:
        text = raw.decode("utf-8", errors="ignore")
        event_name = ""
        data_lines: list[str] = []
        for line in text.split("\n"):
            line = line.rstrip("\r")
            if not line or line.startswith(":"):
                continue
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].lstrip())
        if not event_name and not data_lines:
            return None
        data: dict | None = None
        if data_lines:
            joined = "\n".join(data_lines)
            try:
                parsed = json.loads(joined)
                if isinstance(parsed, dict):
                    data = parsed
            except json.JSONDecodeError:
                data = None
        return SSEEvent(event=event_name, data=data)


@dataclass
class UsageTap:
    """Accumulates usage as Anthropic events arrive. Update with each parsed event."""

    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str | None = None

    def update(self, ev: SSEEvent) -> None:
        if ev.event == "message_start" and ev.data:
            usage = ev.data.get("message", {}).get("usage", {}) or {}
            in_tok = usage.get("input_tokens")
            if isinstance(in_tok, int):
                self.input_tokens = in_tok
        elif ev.event == "message_delta" and ev.data:
            usage = ev.data.get("usage") or {}
            out_tok = usage.get("output_tokens")
            if isinstance(out_tok, int):
                self.output_tokens = out_tok
            stop = ev.data.get("delta", {}).get("stop_reason")
            if isinstance(stop, str):
                self.stop_reason = stop
