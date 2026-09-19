# agent-template

A starting point for a Python project that drives an LLM. Copy it, rename the package,
delete the example role, write your own.

It is a working project, not a sketch: `uv sync --extra dev && uv run pytest -q` passes
with no API keys, and mypy and ruff are clean.

## Quick start

This is a **GitHub template repository**, so "Use this template" gives you a new repo with clean
history — the right route when you want the project on GitHub from the start.

Locally, from Claude Code:

```bash
/new-python-project my-thing          # copies, renames the package, syncs, git inits
```

By hand:

```bash
gh repo create my-thing --template AndrewWren/python-agent-template --private --clone
cd my-thing
# rename src/agent_template -> src/my_thing, then update the name, packages and
# script entries in pyproject.toml and the imports
uv sync --extra dev
uv run pytest -q
```

Whichever route, the first thing to do is confirm the four commands are green *before* writing
anything — a green empty project makes the first real failure meaningful.

## Commands

Dependencies are managed by `uv` (Python >=3.14). The package lives under
`src/agent_template` and installs as the wheel package `agent_template`.

```bash
uv sync --extra dev          # install (first time + after deps change)
uv run pytest -q             # full suite; no API keys required
uv run mypy .                # type check
uv run ruff check .          # lint
uv run ruff format .         # format
```

Running for real needs `ANTHROPIC_API_KEY` (and `OPENAI_API_KEY` if a role is
configured with `provider: openai`). Copy `.env.example` to `.env` and fill it in.

```bash
uv run agent-template notes.md                                    # uses ./config.yaml
uv run agent-template notes.md --config config-anthropic.yaml --langsmith
```

## Run configuration

A config is a YAML file merged over the built-in role defaults, so it only has to name
what it changes. `config.yaml` in the working directory is the default — `--config` is for
overriding it, not for switching it on. Three worked examples ship with the repo, and
`config.yaml` is a symlink at whichever one you are currently using:

| file | providers | needs |
| --- | --- | --- |
| `config-anthropic.yaml` | Claude throughout, via the native SDK loop | `ANTHROPIC_API_KEY` |
| `config-openai.yaml` | OpenAI throughout, via the LangChain loop | `OPENAI_API_KEY` |
| `config-mixed.yaml` | both, once you add a second role | both keys |
| `config.yaml` | symlink -> `config-openai.yaml` | repoint it at whichever you want as the default |

So resolution runs: an explicit `--config` path, else `./config.yaml`, else the built-in
defaults — which match `config-anthropic.yaml`, and are what a copy of the template runs
on before any config file exists. An explicit path that is missing is an error; the
implicit one is simply absent. Delete or repoint the symlink to change what a bare
`uv run agent-template ...` does.

`config-mixed.yaml` is the one to grow into: the template ships a single role, so there
is nothing to mix yet, and its second role is commented out ready to be renamed. A config
that puts one role on each provider is what exercises both backends in a single run.

## How it works

Orchestration is plain Python. Below it, one dispatch seam chooses between **two peer
model backends**:

```
main.py                     CLI: loads .env, settles tracing, opens the root trace span
    |
agents/example_role.py      build_example_role(config, *, client=None, model=None)
    |
agents/runner.py            make_agent_builder() — dispatch on the role's provider
    |
    +-- agents/native_loop.py   NativeAgent    — client.messages.create()
    +-- agents/lc_loop.py       LangChainAgent — BaseChatModel.invoke()
    |
models.py                   get_client() / get_model(), lazy imports, no I/O until used
```

`NativeAgent` and `LangChainAgent` are **alternatives chosen by the role's configured
provider, not a primary and a fallback.** Same contract, same tool schemas, same sinks;
either can serve any role. They differ only in reach: the native loop can use
Anthropic-specific prompt caching and thinking budgets, and the LangChain loop is what
gets you to other providers. `test_both_backends_agree` asserts they stay equivalent.

### Agents don't return values

`Agent.run()` returns `None`. Structured output leaves through a **sink**: a tool handler
writes into a dataclass, and the factory reads it afterwards. First write wins; the
handler's return string is fed back to the model as the tool result, so it is phrased as
an instruction (`"Summary recorded. End your turn."`). Errors come back as
`f"error: {exc}"` so the model can correct itself instead of the run dying. Every policy
has a deterministic fallback, so it never returns nothing.

### Tool schemas

Hand-written Anthropic-format dicts at module scope (`SUBMIT_SUMMARY_SCHEMA`). They are
the single source of truth; `lc_loop.to_openai_tool` converts them at the LangChain seam.

### Prompt caching

The native loop sets three ephemeral breakpoints ordered stable → volatile: tools+system
(1h), the stable workspace (1h), then the volatile tail and instruction (default 5m).
Declare churny files in `NativeAgent.volatile_files` so they land after the long-lived
breakpoint. A follow-up turn with `cache_read_input_tokens == 0` warns once per process.

### LangSmith

Everything is a no-op unless `LANGSMITH_TRACING=true`. The CLI opens a root span, each
policy and loop is `@traceable`, tool handlers are wrapped at call time, and the Anthropic
client is passed through `wrap_anthropic` only when tracing is on.

## Project layout

```
src/agent_template/
    config.py           per-role ModelConfig + Caps, YAML merge over defaults
    models.py           lazy provider construction, cached Anthropic client
    main.py             argparse CLI
    agents/
        runner.py       the provider-dispatch seam
        native_loop.py  Anthropic SDK loop + prompt-cache breakpoints
        lc_loop.py      LangChain loop + schema conversion
        example_role.py the pattern to copy: schema, sink, factory
    prompts/
        example_role.md system prompts live in markdown, read at build time
    tools/              shared tool implementations
tests/
    conftest.py         autouse fixtures that keep the suite offline
    fakeanthropic.py    replays scripted messages.create responses
    fakechatmodel.py    replays scripted AIMessages
```

## Adding a role

1. `prompts/<role>.md` — the system prompt.
2. `agents/<role>.py` — a `*_SCHEMA` dict, a `Sink` dataclass, and
   `build_<role>(config, *, client=None, model=None, max_turns=None)` returning a
   `@traceable` callable.
3. Add the role to `_ROLE_DEFAULTS` and `Caps` in `config.py`.
4. Tests against both backends, using the fakes.

**When you add an agent factory, stub every `build_<role>` in tests that run the loop
end-to-end**, or they fall through to real API calls and hang.

## Keeping docs in sync

Always consider whether a change needs this README updated, and always update it for
interface or major changes — CLI flags, config keys, env vars, output artifacts, install
or run commands. Treat the README edit as part of the same change, not a follow-up.
