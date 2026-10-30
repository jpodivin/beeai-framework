# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0
"""Guard the exact security pin and opt-in backend dependency contract."""

import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


def test_litellm_security_pin_remains_exact_and_optional() -> None:
    root = Path(__file__).resolve().parents[2]
    project = tomllib.loads((root / "pyproject.toml").read_text())
    dependency = project["tool"]["poetry"]["dependencies"]["litellm"]
    assert dependency == {"version": "1.100.4", "optional": True}
    lock = tomllib.loads((root / "poetry.lock").read_text())
    resolved = next(package for package in lock["package"] if package["name"] == "litellm")
    assert resolved["version"] == "1.100.4"
    assert resolved["optional"] is True
    assert project["tool"]["poetry"]["dependencies"]["any-llm-sdk"]["optional"] is True
