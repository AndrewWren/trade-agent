"""The example role, exercised over both backends.

The last test is the important one: the same role driven through the native Anthropic
loop and the LangChain loop must produce identical sink output. That equivalence is
the only thing keeping the two peer loops from drifting apart.
"""

from __future__ import annotations

from agent_template.agents.example_role import (
    SUBMIT_SUMMARY_SCHEMA,
    SummarySink,
    build_example_role,
)
from agent_template.agents.lc_loop import to_openai_tool
from agent_template.config import Config
from tests.fakeanthropic import FakeAnthropic, end, tool
from tests.fakechatmodel import FakeChatModel, final, tool_call

SUMMARY = {"title": "Dock inspection", "body": "Three unlogged crates on Deck 4."}


def test_sink_first_write_wins() -> None:
    sink = SummarySink()
    assert sink.submit(title="a", body="first") == "Summary recorded. End your turn."
    assert "already submitted" in sink.submit(title="b", body="second")
    assert sink.body == "first"


def test_sink_renders_empty_when_nothing_submitted() -> None:
    assert SummarySink().render() == ""


def test_native_backend_collects_summary(anthropic_config: Config, source_text: str) -> None:
    client = FakeAnthropic([tool("submit_summary", SUMMARY), end()])
    result = build_example_role(anthropic_config, client=client)(source_text)

    assert result == "# Dock inspection\n\nThree unlogged crates on Deck 4.\n"
    # The workspace reached the model as a labelled file block.
    first_call = client.messages.calls[0]
    sent = str(first_call["messages"])
    assert "=== FILE: source.md ===" in sent


def test_native_backend_sends_cache_breakpoints(anthropic_config: Config, source_text: str) -> None:
    client = FakeAnthropic([tool("submit_summary", SUMMARY), end()])
    build_example_role(anthropic_config, client=client)(source_text)

    kw = client.messages.calls[0]
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    # Temperature is set because no thinking budget is configured.
    assert kw["temperature"] == 0.3
    assert "thinking" not in kw


def test_langchain_backend_collects_summary(openai_config: Config, source_text: str) -> None:
    model = FakeChatModel([tool_call("submit_summary", SUMMARY), final()])
    result = build_example_role(openai_config, model=model)(source_text)

    assert result == "# Dock inspection\n\nThree unlogged crates on Deck 4.\n"
    assert model.bound_tools == [to_openai_tool(SUBMIT_SUMMARY_SCHEMA)]


def test_falls_back_to_source_when_nothing_submitted(
    anthropic_config: Config, source_text: str
) -> None:
    client = FakeAnthropic([end("I have nothing to add.")])
    assert build_example_role(anthropic_config, client=client)(source_text) == source_text


def test_unknown_tool_is_reported_to_the_model(anthropic_config: Config, source_text: str) -> None:
    client = FakeAnthropic([tool("nope", {}), tool("submit_summary", SUMMARY), end()])
    build_example_role(anthropic_config, client=client)(source_text)

    # The error came back as a tool_result rather than raising.
    second_call = client.messages.calls[1]
    assert "error: unknown tool 'nope'" in str(second_call["messages"])


def test_handler_exception_is_returned_to_the_model(
    anthropic_config: Config, source_text: str
) -> None:
    # `body` is required by the schema; omitting it is a TypeError in the handler.
    client = FakeAnthropic(
        [tool("submit_summary", {"unexpected": 1}), tool("submit_summary", SUMMARY), end()]
    )
    result = build_example_role(anthropic_config, client=client)(source_text)

    assert "error:" in str(client.messages.calls[1]["messages"])
    assert result == "# Dock inspection\n\nThree unlogged crates on Deck 4.\n"


def test_turn_budget_is_respected(anthropic_config: Config, source_text: str) -> None:
    client = FakeAnthropic([tool("submit_summary", SUMMARY)] * 2)
    build_example_role(anthropic_config, client=client, max_turns=2)(source_text)
    assert len(client.messages.calls) == 2


def test_both_backends_agree(
    anthropic_config: Config, openai_config: Config, source_text: str
) -> None:
    native = build_example_role(
        anthropic_config, client=FakeAnthropic([tool("submit_summary", SUMMARY), end()])
    )(source_text)
    langchain = build_example_role(
        openai_config, model=FakeChatModel([tool_call("submit_summary", SUMMARY), final()])
    )(source_text)

    assert native == langchain
