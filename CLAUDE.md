# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this
repository.

## What this is

A template for a Python project that drives an LLM. Copy it, rename the package, delete the
example role. It is a working project: the suite passes offline with no API keys.

<!-- BEGIN uv-policy -->
## Python: use uv, not pip

Manage Python environments and dependencies with uv. Do not run `pip`, `pip3`, or
`python -m pip`.

- install/refresh a project env: `uv sync` (`--extra dev` here)
- add a dependency: `uv add X` (`--optional dev` for tooling)
- run anything in the project env: `uv run <cmd>`
- `uv pip install` is an escape hatch only — for a throwaway check that must not touch
  `pyproject.toml` or the lockfile. Prefer `uv add`.

`uv.lock` and `.python-version` are committed. Keep `requires-python` in step with the pinned
version. Say uv in what you write, too: READMEs, docs, CI steps, and any install hint inside an
error message should name uv, never pip.
<!-- END uv-policy -->

<!-- BEGIN test-policy -->
## Python: pytest, not unittest

pytest only — no `unittest` imports, no `TestCase`, no `unittest.mock`. Plain `assert`,
`pytest.raises`, fixtures instead of `setUp`, `@pytest.mark.parametrize` instead of loops.
Tests live in `tests/test_<module>.py`.

The suite must pass offline with no API keys. Stub the LLM boundary by **injection** — pass
`client=FakeAnthropic([...])` or `model=FakeChatModel([...])` — rather than patching, and never
`skipif` on a missing key.
<!-- END test-policy -->

<!-- BEGIN lint-policy -->
## Python: ruff and mypy

ruff is the only linter and formatter; mypy is the type checker. No black, flake8, isort, pylint
or pyright.

```bash
uv sync --extra dev          # install (first time + after deps change)
uv run pytest -q             # full suite; no API keys required
uv run pytest tests/test_config.py::test_caps_are_configurable   # single test
uv run mypy .                # type check
uv run ruff check .          # lint
uv run ruff format .         # format
```

Run mypy, ruff check and ruff format before calling a change finished, and report the real
output. `ignore_missing_imports = false` is deliberate: fix an untyped dependency with a `types-*`
package in the dev extra or a narrow `[[tool.mypy.overrides]]`, never globally.

**If a tool seems to run without being installed here, check it.** When another project's
virtualenv is on `PATH`, `uv run` falls through to *that* project's binaries and silently runs a
foreign toolchain against this code — a green suite that proves nothing. Verify with:

```bash
uv run which pytest    # must print a path under this repo's .venv
```

This is not hypothetical: it hid an entirely undeclared test toolchain in a sibling project, where
`uv run pytest` reported a passing suite and then failed outright with `Failed to spawn: pytest`
once the borrowed venv was off `PATH`. Declaring `pytest`, `ruff` and `mypy` in the `dev` extra —
as this template does — is what prevents it.
<!-- END lint-policy -->

## Architecture

Orchestration is plain Python and belongs to neither library. One seam, `agents/runner.py`,
dispatches to **two peer backends**:

- `agents/native_loop.py` — `NativeAgent`, calling `client.messages.create()` directly.
- `agents/lc_loop.py` — `LangChainAgent`, driving a LangChain `BaseChatModel`.

They are **alternatives selected by the role's configured provider, not a primary path and a
fallback.** Same contract, same tool schemas, same sinks; either can serve any role. The native
loop can reach Anthropic-specific prompt caching and thinking budgets; the LangChain loop is what
reaches other providers. `tests/test_example_role.py::test_both_backends_agree` asserts they stay
equivalent — keep them field-for-field mirrors, and when you change one, ask whether the other
needs the same change.

`models.py` imports each provider SDK **lazily, inside its branch**, and builds the client on
first use, so constructing agents never does I/O or requires a key. `make_agent_builder`'s
`client=` / `model=` kwargs exist so tests inject fakes.

### The sink-tool contract

`Agent.run()` returns `None`. Structured output leaves through a sink: a tool handler writes into
a dataclass, the factory reads it afterwards. First write wins. The handler's return string is
fed back to the model as the tool result, so phrase it as an instruction ("Summary recorded. End
your turn."); on failure return `f"error: {exc}"` so the model can retry rather than the run
dying. Every policy ends `return sink.render() or <deterministic fallback>` — never return
nothing.

### Tool schemas

Hand-written Anthropic-format dicts at module scope (`SUBMIT_SUMMARY_SCHEMA`), the single source
of truth. `lc_loop.to_openai_tool` converts them at the LangChain seam. No Pydantic, no `@tool`
inference on the dispatch path.

### Prompt caching (native loop)

Three ephemeral breakpoints ordered stable → volatile: tools+system (1h TTL), the stable
workspace (1h), then the volatile tail plus instruction (default 5m). Files listed in
`NativeAgent.volatile_files` land after the long-lived breakpoint. Workspace blocks are rendered
**sorted** so the prefix is byte-stable. A follow-up turn with `cache_read_input_tokens == 0`
warns once per process.

### LangSmith

All no-ops unless `LANGSMITH_TRACING=true`. Root span in `main.py`, `@traceable(run_type="chain")`
on each policy and loop, tool handlers wrapped at call time with `run_type="tool"`,
`wrap_anthropic` applied only when tracing is on. `--langsmith / --no-langsmith` sets the env var
before any client is built.

## Adding a role

1. `prompts/<role>.md` — the system prompt, read at build time. Never inline prompts in Python.
2. `agents/<role>.py` — a `*_SCHEMA` dict, a `Sink` dataclass, and
   `build_<role>(config, *, client=None, model=None, max_turns=None)` returning a `@traceable`
   callable.
3. Register the role in `_ROLE_DEFAULTS` and add its turn cap to `Caps` in `config.py`.
4. Tests against **both** backends using the fakes.

**When you add an agent factory, stub every `build_<role>` in tests that run the loop or session
end-to-end, or they fall through to real API calls and hang.**

## Models

Default to the current generation: `claude-sonnet-5`, and `claude-opus-5` for a heavy role. For
anything about model IDs, pricing or API parameters, consult the `claude-api` skill rather than
recalling from memory.

## Keeping docs in sync

Always consider whether a change needs `README.md` updated, and always update it for interface or
major changes — CLI flags, config keys, env vars, output artifacts, install or run commands.
Treat the README edit as part of the same change and commit, not a follow-up.
