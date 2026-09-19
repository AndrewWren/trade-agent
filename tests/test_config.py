"""Config loading: defaults, YAML merge, and the errors that should be loud."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_template.config import ModelConfig, default_config, load_config, resolve_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_defaults_target_the_current_model() -> None:
    mc = default_config().models["example_role"]
    assert mc.provider == "anthropic"
    assert mc.model == "claude-sonnet-5"


def test_yaml_merges_over_defaults(tmp_path: Path) -> None:
    path = _write(tmp_path, "models:\n  example_role:\n    provider: openai\n")
    mc = load_config(path).models["example_role"]

    assert mc.provider == "openai"
    # Untouched fields keep their default rather than resetting.
    assert mc.temperature == 0.3
    assert mc.max_tokens == 2000


def test_caps_are_configurable(tmp_path: Path) -> None:
    path = _write(tmp_path, "caps:\n  example_role_turns: 3\n")
    assert load_config(path).caps.example_role_turns == 3


def test_empty_file_is_the_default_config(tmp_path: Path) -> None:
    assert load_config(_write(tmp_path, "")).models == default_config().models


def test_unknown_role_is_an_error(tmp_path: Path) -> None:
    path = _write(tmp_path, "models:\n  typo_role:\n    provider: openai\n")
    with pytest.raises(ValueError, match="unknown role 'typo_role'"):
        load_config(path)


def test_unknown_provider_is_an_error(tmp_path: Path) -> None:
    path = _write(tmp_path, "models:\n  example_role:\n    provider: llama\n")
    with pytest.raises(ValueError, match="unknown provider 'llama'"):
        load_config(path)


def test_model_config_is_frozen() -> None:
    with pytest.raises(AttributeError):
        ModelConfig().model = "other"  # type: ignore[misc]


@pytest.mark.parametrize(
    "name", ["config.yaml", "config-anthropic.yaml", "config-mixed.yaml", "config-openai.yaml"]
)
def test_shipped_configs_load(name: str) -> None:
    """Every example config in the repo root stays loadable as roles are added."""
    config = load_config(REPO_ROOT / name)
    assert set(config.models) == set(default_config().models)


def test_config_yaml_is_the_shortcut_to_config_openai() -> None:
    """`config.yaml` is a symlink; repoint it to change the default without editing it."""
    shortcut = REPO_ROOT / "config.yaml"
    assert shortcut.is_symlink()
    assert shortcut.resolve().name == "config-openai.yaml"


def test_resolve_picks_up_config_yaml_in_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path, "models:\n  example_role:\n    provider: openai\n")
    monkeypatch.chdir(tmp_path)
    assert resolve_config().models["example_role"].provider == "openai"


def test_resolve_falls_back_to_built_ins_without_a_config_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert resolve_config().models == default_config().models


def test_an_explicit_path_beats_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path, "models:\n  example_role:\n    provider: openai\n")
    explicit = tmp_path / "other.yaml"
    explicit.write_text("caps:\n  example_role_turns: 2\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    config = resolve_config(explicit)
    assert config.caps.example_role_turns == 2
    assert config.models["example_role"].provider == "anthropic"


def test_a_missing_explicit_path_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        resolve_config(tmp_path / "nope.yaml")
