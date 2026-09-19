"""Import every module. Catches circular imports and syntax errors in code no
other test exercises yet."""

from __future__ import annotations

import importlib

import pytest

MODULES = [
    "agent_template",
    "agent_template.config",
    "agent_template.main",
    "agent_template.models",
    "agent_template.agents.runner",
    "agent_template.agents.native_loop",
    "agent_template.agents.lc_loop",
    "agent_template.agents.example_role",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    assert importlib.import_module(name) is not None
