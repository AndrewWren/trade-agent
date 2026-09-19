"""Shared fixtures, and the isolation that keeps the suite offline.

The two autouse fixtures matter: without them a developer with real keys exported
would have tests silently take a different path from CI.
"""

from __future__ import annotations

import pytest

from agent_template.config import Config, ModelConfig, default_config


@pytest.fixture(autouse=True)
def _isolate_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """No provider key is visible to a test unless it sets one itself."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture(autouse=True)
def _isolate_langsmith_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear LANGSMITH_TRACING so no test tries to wrap a client or ship a trace."""
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)


@pytest.fixture
def anthropic_config() -> Config:
    """Default config: the example role on the native Anthropic backend."""
    return default_config()


@pytest.fixture
def openai_config() -> Config:
    """Same role, routed to the LangChain backend instead."""
    return Config(models={"example_role": ModelConfig(provider="openai", model="gpt-5.5")})


@pytest.fixture
def source_text() -> str:
    return "The dock inspection found three unlogged crates on Deck 4.\n"
