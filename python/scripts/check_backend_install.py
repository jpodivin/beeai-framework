# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0
"""Run with an installed wheel in a fresh environment, outside the source tree."""

import importlib.metadata
import importlib.util
import sys

from beeai_framework.adapters.openai import OpenAIChatModel
from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.backend import ChatModel

expected = sys.argv[1] if len(sys.argv) > 1 else "core"
assert RequirementAgent is not None
assert ChatModel is not None
for distribution, module, extra in (
    ("litellm", "litellm", "litellm"),
    ("any-llm-sdk", "any_llm", "any-llm"),
):
    installed = importlib.util.find_spec(module) is not None
    assert installed == (expected in (extra, "both")), (expected, distribution, installed)
    if installed and distribution == "litellm":
        assert importlib.metadata.version(distribution) == "1.100.4"

assert "litellm" not in sys.modules  # Importing core/agents must not import either engine.
assert "any_llm" not in sys.modules
if expected in ("litellm", "any-llm", "both"):
    selected = "any-llm" if expected == "both" else expected
    model = ChatModel.from_name("openai:test", backend=selected, api_key="test")
    assert isinstance(model, OpenAIChatModel)
    assert model.backend == selected
if expected == "langchain":
    from beeai_framework.adapters.langchain.backend.chat import LangChainChatModel

    assert LangChainChatModel is not None
print(f"Installed-wheel isolation ({expected}): PASS")
