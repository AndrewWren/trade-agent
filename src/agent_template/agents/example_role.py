"""The example agent role — copy this file to add a real one.

Shows the whole contract in one place: prompt read at build time, a module-scope
Anthropic-format tool schema, a sink dataclass that captures structured output, a
deterministic fallback so the policy always returns something, and `@traceable` on
the returned callable.

The client is built lazily, so ``build_example_role(config)`` does no network I/O.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langsmith import traceable

from agent_template.agents.runner import make_agent_builder
from agent_template.config import Config

_PROMPTS = Path(__file__).parent.parent / "prompts"

# The orchestrator depends on this alias, not on any agent class.
ExampleRolePolicy = Callable[[str], str]

SUBMIT_SUMMARY_SCHEMA: dict = {
    "name": "submit_summary",
    "description": "Submit the finished summary. Call exactly once, then end your turn.",
    "input_schema": {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "A short title."},
            "body": {"type": "string", "description": "The summary itself."},
        },
        "required": ["title", "body"],
    },
}


@dataclass
class SummarySink:
    """Captures the submitted summary. First write wins."""

    title: str = ""
    body: str = ""
    submitted: bool = False

    def submit(self, *, title: str = "", body: str = "") -> str:
        # The return value is fed back to the model as the tool result, so it is
        # written as an instruction rather than as a status code.
        if self.submitted:
            return "A summary is already submitted. End your turn."
        self.title = title
        self.body = body
        self.submitted = True
        return "Summary recorded. End your turn."

    def render(self) -> str:
        if not self.body.strip():
            return ""
        head = f"# {self.title.strip()}\n\n" if self.title.strip() else ""
        return head + self.body.strip() + "\n"


def build_example_role(
    config: Config,
    *,
    client: Any = None,
    model: Any = None,
    max_turns: int | None = None,
) -> ExampleRolePolicy:
    """Build the summariser policy. The backend is resolved on first call.

    `client` / `model` are injection seams for tests — pass a fake and the loop never
    touches the network.
    """
    system = (_PROMPTS / "example_role.md").read_text(encoding="utf-8")
    turns = max_turns if max_turns is not None else config.caps.example_role_turns
    make = make_agent_builder(config, "example_role", client=client, model=model, max_turns=turns)

    def example_role(source_text: str) -> str:
        sink = SummarySink()
        agent = make(
            system,
            [SUBMIT_SUMMARY_SCHEMA],
            {"submit_summary": sink.submit},
            {"source.md": source_text},
        )
        agent.run("Summarise source.md and call submit_summary.")
        # Never return nothing: if the agent submitted nothing, fall back to the input.
        return sink.render() or source_text

    return traceable(run_type="chain", name="example-role")(example_role)
