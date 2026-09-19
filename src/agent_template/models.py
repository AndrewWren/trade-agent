"""Lazy construction of provider SDKs.

Every import of a provider library happens *inside* a branch here, and the client is
built on first use, so importing this module — or building an agent — never requires
an API key and never opens a connection.
"""

from __future__ import annotations

import atexit
import contextlib
import os
from typing import Any

from agent_template.config import Config

_MAX_RETRIES = 6

# Process-wide client, keyed on whether tracing was on when it was built.
_client_cache: dict[bool, Any] = {}


def _tracing_enabled() -> bool:
    return os.environ.get("LANGSMITH_TRACING", "").lower() == "true"


def get_client(config: Config) -> Any:
    """Return the shared Anthropic client, wrapped for LangSmith when tracing is on.

    Cached per process: the Anthropic SDK holds an httpx pool, and building one per
    agent leaks connections across a long run.
    """
    del config  # reserved: per-run client options
    traced = _tracing_enabled()
    cached = _client_cache.get(traced)
    if cached is not None:
        return cached

    from anthropic import Anthropic

    client: Any = Anthropic(max_retries=_MAX_RETRIES)
    if traced:
        from langsmith.wrappers import wrap_anthropic

        client = wrap_anthropic(client)

    _client_cache[traced] = client
    # Close explicitly at exit: without this the httpx finalizer can fire after the
    # event loop is gone and emit "Event loop is closed" on the way out.
    atexit.register(lambda: _close_quietly(client))
    return client


def _close_quietly(client: Any) -> None:
    # Shutdown path: a failure here has nowhere useful to go.
    with contextlib.suppress(Exception):
        client.close()


def get_model(role: str, config: Config) -> Any:
    """Build the LangChain chat model for `role`, importing only that provider."""
    mc = config.models[role]

    if mc.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model_name=mc.model,
            temperature=mc.temperature,
            max_tokens_to_sample=mc.max_tokens,
            timeout=None,
            stop=None,
            max_retries=_MAX_RETRIES,
        )

    if mc.provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=mc.model,
            temperature=mc.temperature,
            max_completion_tokens=mc.max_tokens,
            max_retries=_MAX_RETRIES,
        )

    raise ValueError(f"unknown provider {mc.provider!r} for role {role!r}")
