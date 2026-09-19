"""A fake Anthropic client that replays scripted ``messages.create`` responses.

Build responses with :func:`tool` (a tool_use turn) and :func:`end` (a final text
turn), in the order the agent will call ``create``. Running out is an assertion
failure with a clear message — unlike a ``MagicMock``, which would return another mock
and let the test pass for the wrong reason.
"""

from __future__ import annotations

from typing import Any


class _ToolUse:
    def __init__(self, name: str, inp: dict[str, Any], id: str = "tool-1") -> None:
        self.type = "tool_use"
        self.name = name
        self.input = inp
        self.id = id


class _Text:
    def __init__(self, text: str = "done") -> None:
        self.type = "text"
        self.text = text


class _Usage:
    input_tokens = 10
    output_tokens = 5
    # Non-zero so the cache-miss warning stays quiet during tests.
    cache_read_input_tokens = 10
    cache_creation_input_tokens = 0


class _Response:
    def __init__(self, content: list[Any], stop_reason: str) -> None:
        self.content = content
        self.stop_reason = stop_reason
        self.usage = _Usage()


class _Messages:
    def __init__(self, responses: list[_Response]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kw: Any) -> _Response:
        self.calls.append(kw)
        assert self._responses, "FakeAnthropic ran out of scripted responses"
        return self._responses.pop(0)


class FakeAnthropic:
    def __init__(self, responses: list[_Response]) -> None:
        self.messages = _Messages(responses)


def tool(name: str, inp: dict[str, Any]) -> _Response:
    """A turn in which the model calls `name` with `inp`."""
    return _Response([_ToolUse(name, inp)], "tool_use")


def end(text: str = "done") -> _Response:
    """A turn in which the model stops without calling a tool."""
    return _Response([_Text(text)], "end_turn")
