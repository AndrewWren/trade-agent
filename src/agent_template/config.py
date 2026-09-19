"""Run configuration: which model serves which role, and the turn budgets.

Per-role model choice lives here rather than in the agent modules so a single YAML
file can retarget the whole run at a different provider. That is also what keeps the
two backends honest: a mixed config exercises both in one run.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

PROVIDERS = ("anthropic", "openai")


@dataclass(frozen=True)
class ModelConfig:
    """How one role calls its model."""

    provider: str = "anthropic"
    model: str = "claude-sonnet-5"
    temperature: float | None = 0.4
    max_tokens: int = 4000
    thinking_budget_tokens: int | None = None


@dataclass(frozen=True)
class Caps:
    """Turn budgets, per role. A ceiling, not a target."""

    example_role_turns: int = 6


# The built-in defaults. Add a role here and it is immediately configurable.
_ROLE_DEFAULTS: dict[str, ModelConfig] = {
    "example_role": ModelConfig(
        provider="anthropic", model="claude-sonnet-5", temperature=0.3, max_tokens=2000
    ),
}


@dataclass(frozen=True)
class Config:
    models: dict[str, ModelConfig] = field(default_factory=lambda: dict(_ROLE_DEFAULTS))
    caps: Caps = field(default_factory=Caps)


# Looked for in the working directory when --config is not given. In this repo it is
# a symlink at whichever worked example is the current default; repoint it rather
# than editing it.
DEFAULT_CONFIG_FILENAME = "config.yaml"


def default_config() -> Config:
    """The configuration used when no YAML file is found."""
    return Config()


def resolve_config(path: str | Path | None = None) -> Config:
    """The config for a run: an explicit path, else `./config.yaml`, else the built-ins.

    An explicit path that does not exist is an error; the implicit one is simply absent,
    which is what makes a fresh copy of the template run with no config file at all.
    """
    if path is not None:
        return load_config(path)
    implicit = Path(DEFAULT_CONFIG_FILENAME)
    return load_config(implicit) if implicit.is_file() else default_config()


def _model_from_dict(base: ModelConfig, data: dict[str, Any]) -> ModelConfig:
    known = {k: v for k, v in data.items() if k in ModelConfig.__dataclass_fields__}
    merged = replace(base, **known)
    if merged.provider not in PROVIDERS:
        raise ValueError(f"unknown provider {merged.provider!r}; expected one of {PROVIDERS}")
    return merged


def load_config(path: str | Path) -> Config:
    """Load a YAML config, merging it over the built-in role defaults.

    Unknown roles are an error rather than a silent no-op — a typo'd role name
    would otherwise leave the default model quietly in place.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")

    models = dict(_ROLE_DEFAULTS)
    for role, data in (raw.get("models") or {}).items():
        if role not in models:
            raise ValueError(f"{path}: unknown role {role!r}")
        if not isinstance(data, dict):
            raise ValueError(f"{path}: models.{role} must be a mapping")
        models[role] = _model_from_dict(models[role], data)

    caps_data = raw.get("caps") or {}
    known_caps = {k: v for k, v in caps_data.items() if k in Caps.__dataclass_fields__}
    return Config(models=models, caps=replace(Caps(), **known_caps))
