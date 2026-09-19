"""Provider dispatch — the one seam every agent factory shares.

Given a role, return a ``make(...)`` callable that builds whichever backend that
role's configured provider calls for. The two backends are alternatives, not a
primary and a fallback: same contract, same schemas, same sinks.

The provider SDK is resolved lazily on the first ``make`` call and then held, so
building agents — which the CLI does before it has decided to run, and which tests do
with injected fakes — never constructs a real client or needs an API key.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from agent_template.agents.lc_loop import LangChainAgent
from agent_template.agents.native_loop import NativeAgent
from agent_template.config import Config


class Agent(Protocol):
    def run(self, initial_message: str) -> None: ...


# (system, tool_schemas, tool_handlers, workspace) -> Agent
AgentMaker = Callable[[str, list[dict], dict[str, Callable[..., Any]], dict[str, str]], Agent]


def make_agent_builder(
    config: Config,
    role: str,
    *,
    client: Any = None,
    model: Any = None,
    max_turns: int,
) -> AgentMaker:
    """Return a per-call agent builder for `role`, dispatched by its provider.

    `client` (an Anthropic SDK client) and `model` (a LangChain chat model) are the
    injection seams for tests; when omitted, the right one is built lazily on first use.
    """
    mc = config.models[role]
    held: dict[str, Any] = {"client": client, "model": model}

    def make(
        system: str,
        tool_schemas: list[dict],
        tool_handlers: dict[str, Callable[..., Any]],
        workspace: dict[str, str],
    ) -> Agent:
        if mc.provider == "anthropic":
            if held["client"] is None:
                from agent_template.models import get_client

                held["client"] = get_client(config)
            return NativeAgent(
                client=held["client"],
                model=mc.model,
                system=system,
                tool_schemas=tool_schemas,
                tool_handlers=tool_handlers,
                workspace=workspace,
                max_tokens=mc.max_tokens,
                temperature=mc.temperature,
                thinking_budget_tokens=mc.thinking_budget_tokens,
                max_turns=max_turns,
                role=role,
            )

        if held["model"] is None:
            from agent_template.models import get_model

            held["model"] = get_model(role, config)
        return LangChainAgent(
            model=held["model"],
            system=system,
            tool_schemas=tool_schemas,
            tool_handlers=tool_handlers,
            workspace=workspace,
            max_turns=max_turns,
            role=role,
        )

    return make
