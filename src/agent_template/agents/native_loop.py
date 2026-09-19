"""Hand-written Anthropic SDK tool-use loop.

Calls ``client.messages.create()`` directly — no agent framework. One of the two
peer backends behind :mod:`agent_template.agents.runner`; the LangChain one is
:mod:`agent_template.agents.lc_loop`. This one is chosen for ``provider: anthropic``
because it can reach Anthropic-specific features (prompt-cache breakpoints, thinking
budgets) that the LangChain chat surface does not expose.

Agents here do not return anything. Structured output leaves through a *sink* tool;
the loop runs until the model stops calling tools or the turn budget is spent, and
the caller then reads the sink.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from langsmith import traceable

_warned_cache_miss = False


def _warn_cache_miss_once() -> None:
    """Warn at most once per process that prompt caching isn't engaging.

    A follow-up turn reporting ``cache_read_input_tokens == 0`` means the cached
    prefix wasn't reused — usually the TTL lapsed on a slow run, or the prefix is
    below the model's minimum cacheable size.
    """
    global _warned_cache_miss
    if _warned_cache_miss:
        return
    _warned_cache_miss = True
    warnings.warn(
        "[PROMPT CACHE MISS] cache_read_input_tokens=0 on a follow-up turn — the "
        "cached prefix wasn't reused (TTL likely lapsed, or the prefix is below "
        "this model's minimum cacheable size).",
        stacklevel=3,
    )


def render_file_blocks(workspace: dict[str, str]) -> str:
    """Render a workspace as ``=== FILE: name ===`` blocks, sorted.

    Sorted so the rendered prefix is byte-stable between calls — an unsorted dict
    would defeat prompt caching for no reason.
    """
    return "\n\n".join(
        f"=== FILE: {name} ===\n{content}" for name, content in sorted(workspace.items())
    )


def serialize_files(workspace: dict[str, str], initial_message: str) -> str:
    """Prepend the workspace to the opening message. Shared by both backends."""
    if not workspace:
        return initial_message
    return render_file_blocks(workspace) + "\n\n---\n" + initial_message


@dataclass
class NativeAgent:
    """Single-role tool-use loop over the Anthropic SDK."""

    client: Any
    model: str
    system: str
    tool_schemas: list[dict]
    tool_handlers: dict[str, Callable[..., Any]]
    workspace: dict[str, str] = field(default_factory=dict)
    max_tokens: int = 4000
    temperature: float | None = 0.4
    max_turns: int = 8
    thinking_budget_tokens: int | None = None
    role: str = "agent"
    # Workspace files that change on (almost) every call. They sit after the last
    # long-lived cache breakpoint so the stable prefix in front stays identical.
    volatile_files: tuple[str, ...] = ()

    @traceable(run_type="chain", name="native-agent-run")
    def run(self, initial_message: str) -> None:
        messages = [{"role": "user", "content": self._opening_content(initial_message)}]
        system_block = [
            {
                "type": "text",
                "text": self.system,
                "cache_control": {"type": "ephemeral", "ttl": "1h"},
            }
        ]

        for turn in range(self.max_turns):
            kw: dict[str, Any] = {
                "model": self.model,
                "system": system_block,
                "tools": self.tool_schemas,
                "messages": list(messages),
                "max_tokens": self.max_tokens,
            }
            # Temperature and thinking are mutually exclusive on the Anthropic API.
            if self.thinking_budget_tokens:
                kw["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": self.thinking_budget_tokens,
                }
            elif self.temperature is not None:
                kw["temperature"] = self.temperature

            response = self.client.messages.create(
                **kw,
                # Unlocks the 1h TTL used on the stable blocks above.
                extra_headers={"anthropic-beta": "extended-cache-ttl-2025-04-11"},
            )

            if turn > 0 and getattr(response.usage, "cache_read_input_tokens", 0) == 0:
                _warn_cache_miss_once()

            messages.append({"role": "assistant", "content": list(response.content)})
            if response.stop_reason != "tool_use":
                break

            results = self._dispatch_tools(response.content)
            if results:
                messages.append({"role": "user", "content": results})

    def _opening_content(self, initial_message: str) -> list[dict]:
        """Build the opening user turn with cache breakpoints ordered stable -> volatile.

        Three breakpoints, each reused as widely as it can be:
          1. tools + system (on ``system_block``) — identical every call, 1h TTL.
          2. the stable workspace — changes only when real state changes, 1h TTL.
          3. the volatile tail + instruction — changes every call, default 5m TTL,
             so it is reused only across this run's own follow-up turns.
        """
        volatile = set(self.volatile_files)
        stable_ws = {k: v for k, v in self.workspace.items() if k not in volatile}
        volatile_ws = {k: v for k, v in self.workspace.items() if k in volatile}

        content: list[dict] = []
        if stable_ws:
            content.append(
                {
                    "type": "text",
                    "text": render_file_blocks(stable_ws),
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                }
            )

        tail = render_file_blocks(volatile_ws)
        if tail:
            tail += "\n\n---\n" + initial_message
        elif stable_ws:
            tail = "---\n" + initial_message
        else:
            tail = initial_message
        content.append({"type": "text", "text": tail, "cache_control": {"type": "ephemeral"}})
        return content

    def _dispatch_tools(self, content: list[Any]) -> list[dict]:
        """Run each tool_use block through its handler, tracing it at call time."""
        results: list[dict] = []
        for block in content:
            if getattr(block, "type", None) != "tool_use":
                continue
            handler = self.tool_handlers.get(block.name)
            if handler is None:
                result = f"error: unknown tool {block.name!r}"
            else:
                traced = traceable(run_type="tool", name=block.name)(handler)
                try:
                    result = str(traced(**block.input))
                except Exception as exc:
                    # Hand the error back so the model can correct itself, rather
                    # than killing a run that is otherwise recoverable.
                    result = f"error: {exc}"
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": result})
        return results
