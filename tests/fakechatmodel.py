"""A fake LangChain chat model that replays scripted ``AIMessage`` responses.

The LangChain-path counterpart of :mod:`tests.fakeanthropic`. Only the surface
``LangChainAgent`` actually uses is implemented: ``bind_tools`` (records the tools and
returns self) and ``invoke`` (pops the next scripted response).
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage


class FakeChatModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[Any] = []
        self.bound_tools: Any = None

    def bind_tools(self, tools: Any, **kwargs: Any) -> FakeChatModel:
        self.bound_tools = tools
        return self

    def invoke(self, messages: Any, **kwargs: Any) -> AIMessage:
        self.calls.append(messages)
        assert self._responses, "FakeChatModel ran out of scripted responses"
        return self._responses.pop(0)


def tool_call(name: str, args: dict[str, Any], id: str = "call-1") -> AIMessage:
    """A turn in which the model calls `name` with `args`."""
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": id, "type": "tool_call"}],
    )


def final(text: str = "done") -> AIMessage:
    """A turn with no tool calls, which ends the loop."""
    return AIMessage(content=text)
