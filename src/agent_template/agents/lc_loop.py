"""LangChain tool-use loop.

The peer of :class:`~agent_template.agents.native_loop.NativeAgent`: same sink-tool
contract, same Anthropic-format tool schemas, same workspace serialization — it just
drives a LangChain ``BaseChatModel`` instead of the Anthropic SDK. This is the backend
that reaches providers other than Anthropic.

Keep the two loops field-for-field mirrors: when you change one, ask whether the other
needs the same change.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

from agent_template.agents.native_loop import serialize_files


def to_openai_tool(schema: dict) -> dict:
    """Convert an Anthropic-format tool schema to OpenAI function-tool shape.

    Done explicitly rather than relying on ``bind_tools`` to auto-detect the
    ``input_schema`` key, so the Anthropic dicts stay the single source of truth.
    """
    return {
        "type": "function",
        "function": {
            "name": schema["name"],
            "description": schema.get("description", ""),
            "parameters": schema["input_schema"],
        },
    }


@dataclass
class LangChainAgent:
    """Single-role tool-use loop over a LangChain chat model.

    ``model`` is a ready ``BaseChatModel``, typed ``Any`` so the provider stays opaque.
    """

    model: Any
    system: str
    tool_schemas: list[dict]
    tool_handlers: dict[str, Callable[..., Any]]
    workspace: dict[str, str] = field(default_factory=dict)
    max_turns: int = 8
    role: str = "agent"

    @traceable(run_type="chain", name="langchain-agent-run")
    def run(self, initial_message: str) -> None:
        bound = self.model.bind_tools([to_openai_tool(s) for s in self.tool_schemas])
        messages: list[BaseMessage] = [
            SystemMessage(content=self.system),
            HumanMessage(content=serialize_files(self.workspace, initial_message)),
        ]

        for _turn in range(self.max_turns):
            response = bound.invoke(messages)
            messages.append(response)

            tool_calls = getattr(response, "tool_calls", None) or []
            if not tool_calls:
                break

            for call in tool_calls:
                name = call["name"]
                args = call.get("args") or {}
                call_id = call.get("id") or ""
                handler = self.tool_handlers.get(name)
                if handler is None:
                    result = f"error: unknown tool {name!r}"
                else:
                    traced = traceable(run_type="tool", name=name)(handler)
                    try:
                        result = str(traced(**args))
                    except Exception as exc:
                        # Hand the error back so the model can correct itself, rather
                        # than killing a run that is otherwise recoverable.
                        result = f"error: {exc}"
                messages.append(ToolMessage(content=result, tool_call_id=call_id))
