# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0
"""Live llama.cpp contract tests; no cloud credentials required."""

import asyncio
import json
import os
from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
from pydantic import BaseModel

from beeai_framework.adapters.openai import OpenAIChatModel, OpenAIEmbeddingModel
from beeai_framework.backend import UserMessage
from beeai_framework.tools import tool

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.asyncio,
    pytest.mark.skipif(not os.getenv("BEEAI_E2E_CHAT_URL"), reason="BEEAI_E2E_CHAT_URL not configured"),
]


@pytest_asyncio.fixture(params=["litellm", "any-llm"])
async def model(request: pytest.FixtureRequest) -> AsyncGenerator[OpenAIChatModel]:
    result = OpenAIChatModel(
        "beeai-chat",
        backend=request.param,
        api_key="local",
        base_url=os.environ["BEEAI_E2E_CHAT_URL"],
        settings={"timeout": 120},
        tool_choice_support={"auto", "none", "required", "single"},
    )

    try:
        yield result
    finally:
        await result.aclose()


async def test_chat_and_stream(model: OpenAIChatModel) -> None:
    for stream in (False, True):
        result = await asyncio.wait_for(
            model.run([UserMessage("Say hello briefly. /no_think")], stream=stream, max_tokens=64), 120
        )
        assert result.get_text_content().strip()
        assert result.usage.total_tokens > 0


async def test_structure(model: OpenAIChatModel) -> None:
    class Answer(BaseModel):
        city: str

    result = await asyncio.wait_for(
        model.run([UserMessage("Return city Paris as JSON. /no_think")], response_format=Answer, max_tokens=128), 120
    )
    assert result.output_structured is not None
    value = result.output_structured
    assert isinstance(value, Answer)
    assert value.city.lower() == "paris"


async def test_tools(model: OpenAIChatModel) -> None:
    @tool
    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    result = await asyncio.wait_for(
        model.run([UserMessage("Use add to add 2 and 3. /no_think")], tools=[add], tool_choice=add, max_tokens=256), 120
    )
    calls = result.get_tool_calls()
    assert len(calls) == 1
    assert calls[0].tool_name == add.name
    assert json.loads(calls[0].args) == {"a": 2, "b": 3}
    assert (await add.run(json.loads(calls[0].args))).get_text_content() == "5"


async def test_agent(model: OpenAIChatModel) -> None:
    from beeai_framework.agents.lite import LiteAgent

    agent = LiteAgent(llm=model, tools=[])
    result = await asyncio.wait_for(agent.run("Say hello briefly. /no_think"), 120)
    assert result is not None


async def test_embeddings(model: OpenAIChatModel) -> None:
    embedding = OpenAIEmbeddingModel(
        "beeai-embedding", backend=model.backend, api_key="local", base_url=os.environ["BEEAI_E2E_EMBEDDING_URL"]
    )
    result = await asyncio.wait_for(embedding.create(values=["Paris is in France", "Berlin is in Germany"]), 120)
    await embedding.aclose()
    assert len(result.embeddings) == 2
    assert len(result.embeddings[0]) == len(result.embeddings[1]) > 0
    assert result.embeddings[0] != result.embeddings[1]


async def test_retrieval(model: OpenAIChatModel) -> None:
    from beeai_framework.adapters.beeai.backend.vector_store import TemporalVectorStore
    from beeai_framework.backend.types import Document

    embedding = OpenAIEmbeddingModel(
        "beeai-embedding", backend=model.backend, api_key="local", base_url=os.environ["BEEAI_E2E_EMBEDDING_URL"]
    )
    try:
        store = TemporalVectorStore(embedding)
        await store.add_documents(
            [Document(content="Paris is the capital of France."), Document(content="Bananas are yellow fruit.")]
        )
        hits = await store.search("What is the capital of France?", k=1)
        assert len(hits) == 1
        assert "Paris" in hits[0].document.content
    finally:
        await embedding.aclose()
