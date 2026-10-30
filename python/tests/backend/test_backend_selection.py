# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0
"""Backend selection and real any-llm/OpenAI transport contract tests."""

import asyncio
import json
from collections.abc import AsyncGenerator
from typing import Any

import httpx
import pytest
from any_llm import AnyLLM

from beeai_framework.adapters.openai import OpenAIChatModel
from beeai_framework.backend import UserMessage
from beeai_framework.backend.errors import BackendError

pytestmark = pytest.mark.unit


def test_selection_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BEEAI_BACKEND", raising=False)
    with pytest.raises(BackendError, match="Select backend"):
        OpenAIChatModel("test", api_key="test")


def test_explicit_selection_overrides_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BEEAI_BACKEND", "invalid")
    model = OpenAIChatModel("test", api_key="test", backend="any-llm")
    assert model.backend == "any-llm"
    assert "backend" not in model._settings


@pytest.mark.asyncio
async def test_any_llm_real_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "test",
                "object": "chat.completion",
                "created": 0,
                "model": "test",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = AnyLLM.create("openai", api_key="test", http_client=http_client, max_retries=0)
        monkeypatch.setattr(AnyLLM, "create", lambda *args, **kwargs: client)
        model = OpenAIChatModel("test", api_key="test", backend="any-llm")
        result = await asyncio.wait_for(model.run([UserMessage("hi")], stop_sequences=["STOP"]), 10)
    assert result.get_text_content() == "hello"
    assert result.usage.total_tokens == 3
    assert requests[0]["stop"] == ["STOP"]
    assert "backend" not in requests[0]


@pytest.mark.asyncio
async def test_clone_retains_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    model = OpenAIChatModel("test", api_key="test", backend="any-llm")
    monkeypatch.setenv("BEEAI_BACKEND", "litellm")
    cloned = await model.clone()
    assert cloned.backend == "any-llm"
    assert cloned._driver is not model._driver


@pytest.mark.asyncio
async def test_parallel_stream_fragments_keep_their_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    from any_llm.types.completion import ChatCompletionChunk

    from beeai_framework.adapters.shared.driver import Driver
    from beeai_framework.tools import tool

    @tool
    def number(x: int) -> int:
        """Return a number."""
        return x

    closed = []

    async def chunks() -> AsyncGenerator[ChatCompletionChunk]:
        try:
            for tool_calls in [
                [
                    {
                        "index": 0,
                        "id": "first",
                        "type": "function",
                        "function": {"name": "number", "arguments": '{"x":'},
                    },
                    {
                        "index": 1,
                        "id": "second",
                        "type": "function",
                        "function": {"name": "number", "arguments": '{"x":'},
                    },
                ],
                [{"index": 0, "function": {"arguments": "1}"}}, {"index": 1, "function": {"arguments": "2}"}}],
            ]:
                yield ChatCompletionChunk(
                    id="response",
                    created=0,
                    model="test",
                    object="chat.completion.chunk",
                    choices=[{"index": 0, "delta": {"tool_calls": tool_calls}, "finish_reason": None}],
                )
        finally:
            closed.append(True)

    async def completion(self: Driver, params: dict[str, Any]) -> Any:
        return chunks()

    monkeypatch.setattr(Driver, "completion", completion)
    model = OpenAIChatModel("test", backend="any-llm", api_key="test")
    result = await model.run([UserMessage("numbers")], stream=True, tools=[number], parallel_tool_calls=True)
    assert {call.id: json.loads(call.args) for call in result.get_tool_calls()} == {
        "first": {"x": 1},
        "second": {"x": 2},
    }
    assert closed == [True]


@pytest.mark.asyncio
async def test_shared_cache_isolates_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    from openai.types.chat import ChatCompletion

    from beeai_framework.adapters.shared.driver import Driver
    from beeai_framework.cache.sliding_cache import SlidingCache

    calls = []

    async def completion(self: Driver, params: dict[str, Any]) -> Any:
        calls.append(self.backend)
        return ChatCompletion(
            id="response",
            created=0,
            model="test",
            object="chat.completion",
            choices=[{"index": 0, "message": {"role": "assistant", "content": self.backend}, "finish_reason": "stop"}],
        )

    monkeypatch.setattr(Driver, "completion", completion)
    cache = SlidingCache(size=10)
    for backend in ("any-llm", "litellm", "any-llm"):
        model = OpenAIChatModel("test", backend=backend, api_key="test", cache=cache)
        result = await model.run([UserMessage("hello")])
        assert result.get_text_content() == backend
    assert calls == ["any-llm", "litellm"]


@pytest.mark.asyncio
async def test_anthropic_signed_reasoning_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    from beeai_framework.adapters.anthropic import AnthropicChatModel

    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "message",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [
                    {"type": "thinking", "thinking": "reasoning", "signature": "signed"},
                    {"type": "text", "text": "hello"},
                ],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 4, "output_tokens": 2},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = AnyLLM.create("anthropic", api_key="test", http_client=http_client, max_retries=0)
        monkeypatch.setattr(AnyLLM, "create", lambda *args, **kwargs: client)
        model = AnthropicChatModel("claude-sonnet-4-6", api_key="test", backend="any-llm")
        response = await model.run([UserMessage("hi")])
        assert response.usage.prompt_tokens == 4
        await model.run([UserMessage("hi"), *response.output, UserMessage("continue")])
        await model.aclose()
    assistant = next(message for message in requests[1]["messages"] if message["role"] == "assistant")
    assert {"type": "thinking", "thinking": "reasoning", "signature": "signed"} in assistant["content"]


@pytest.mark.asyncio
async def test_any_llm_errors_do_not_retry_or_fall_back(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(401, json={"error": {"message": "invalid key", "type": "authentication_error"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = AnyLLM.create("openai", api_key="test", http_client=http_client, max_retries=0)
        monkeypatch.setattr(AnyLLM, "create", lambda *args, **kwargs: client)
        model = OpenAIChatModel("test", api_key="test", backend="any-llm")
        with pytest.raises(Exception, match="Chat Model error"):
            await model.run([UserMessage("hi")])
        await model.aclose()
    assert len(attempts) == 1


def test_explicit_factory_backend_overrides_options(monkeypatch: pytest.MonkeyPatch) -> None:
    from beeai_framework.backend import ChatModel

    monkeypatch.setenv("BEEAI_BACKEND", "litellm")
    model = ChatModel.from_name("openai:test", {"backend": "litellm"}, backend="any-llm", api_key="test")
    assert isinstance(model, OpenAIChatModel)
    assert model.backend == "any-llm"


def test_missing_selected_extra_does_not_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    original = importlib.import_module

    def load(name: str, package: str | None = None) -> Any:
        if name == "any_llm":
            raise ModuleNotFoundError("not installed", name=name)
        return original(name, package)

    monkeypatch.setattr(importlib, "import_module", load)
    with pytest.raises(BackendError, match=r"Install beeai-framework\[any-llm\]"):
        OpenAIChatModel("test", backend="any-llm")


@pytest.mark.asyncio
async def test_unsupported_timeout_fails_before_request(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from beeai_framework.adapters.shared.driver import Driver

    driver = Driver("any-llm", "xai")

    async def prepare(params: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        return SimpleNamespace(TIMEOUT_SUPPORT="unsupported"), params

    monkeypatch.setattr(driver, "_prepare", prepare)
    with pytest.raises(BackendError, match="cannot enforce request timeouts"):
        await driver.completion({"timeout": 30, "messages": []})


@pytest.mark.asyncio
async def test_stream_cancellation_closes_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    from any_llm.types.completion import ChatCompletionChunk

    from beeai_framework.adapters.shared.driver import Driver

    waiting = asyncio.Event()
    closed = asyncio.Event()

    async def chunks() -> AsyncGenerator[ChatCompletionChunk]:
        try:
            waiting.set()
            await asyncio.Event().wait()
            for chunk in []:
                yield chunk
        finally:
            closed.set()

    async def completion(self: Driver, params: dict[str, Any]) -> Any:
        return chunks()

    monkeypatch.setattr(Driver, "completion", completion)
    model = OpenAIChatModel("test", backend="any-llm", api_key="test")

    async def run() -> None:
        await model.run([UserMessage("hi")], stream=True)

    task = asyncio.create_task(run())
    await asyncio.wait_for(waiting.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set()


@pytest.mark.asyncio
async def test_empty_stream_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from any_llm.types.completion import ChatCompletionChunk

    from beeai_framework.adapters.shared.driver import Driver
    from beeai_framework.backend.errors import ChatModelError

    async def chunks() -> AsyncGenerator[ChatCompletionChunk]:
        for chunk in []:
            yield chunk

    async def completion(self: Driver, params: dict[str, Any]) -> Any:
        return chunks()

    monkeypatch.setattr(Driver, "completion", completion)
    model = OpenAIChatModel("test", backend="any-llm", api_key="test")
    with pytest.raises(ChatModelError):
        await model.run([UserMessage("hi")], stream=True)
