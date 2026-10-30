# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0
"""Lazy inference transports: selecting one never imports the other backend."""

import contextlib
import importlib
import inspect
import os
from typing import Any

from beeai_framework.backend.errors import BackendError
from beeai_framework.backend.types import ChatModelCost


class Driver:
    def __init__(self, backend: str | None, provider: str) -> None:
        self.backend: str = backend if backend is not None else os.getenv("BEEAI_BACKEND", "")
        if self.backend not in ("litellm", "any-llm"):
            raise BackendError("Select backend='litellm' or backend='any-llm', or set BEEAI_BACKEND.")
        if self.backend == "litellm":
            os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        module = "litellm" if self.backend == "litellm" else "any_llm"
        try:
            self.module = importlib.import_module(module)
        except ModuleNotFoundError as exc:
            if exc.name != module:
                raise
            raise BackendError(f"Install beeai-framework[{self.backend}] to use this backend.") from exc
        self.provider = provider
        self.client: Any = None
        self.client_config: dict[str, Any] | None = None

    def supported_params(self, model: str) -> list[str]:
        if self.backend == "litellm":
            return self.module.get_supported_openai_params(model=model, custom_llm_provider=self.provider) or []
        from any_llm.types.completion import CompletionParams

        return list(CompletionParams.model_fields)

    async def _prepare(self, params: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        request = {key: value for key, value in params.items() if value is not None}
        request["model"] = request["model"].split("/", 1)[1]
        config = {
            key: request.pop(key)
            for key in (
                "api_key",
                "api_base",
                "base_url",
                "api_version",
                "project_id",
                "space_id",
                "region",
                "extra_headers",
                "aws_access_key_id",
                "aws_secret_access_key",
                "aws_session_token",
                "aws_region_name",
                "vertex_project",
                "vertex_location",
                "vertex_credentials",
            )
            if key in request and request[key] is not None
        }
        base = config.pop("base_url", config.pop("api_base", None))
        config["api_base"] = base
        if not config.get("extra_headers"):
            config.pop("extra_headers", None)
        if "extra_headers" in config:
            config["default_headers"] = config.pop("extra_headers")
        request.pop("max_retries", None)
        provider = {"azure": "azureopenai", "vertex_ai": "vertexai", "dashscope": "dashscope"}.get(
            self.provider, self.provider
        )
        if provider == "watsonx":
            config.pop("region", None)  # Region is already represented by the resolved URL.
        if provider == "bedrock" and "aws_region_name" in config:
            config["region_name"] = config.pop("aws_region_name")
        if provider == "vertexai":
            for source, target in (("vertex_project", "project"), ("vertex_location", "location")):
                if source in config:
                    config[target] = config.pop(source)
            if config.pop("vertex_credentials", None):
                raise BackendError("Explicit Vertex credentials are unsupported by any-llm; use ADC or LiteLLM.")
        if provider in ("gemini", "vertexai") and "default_headers" in config:
            config["http_options"] = {"headers": config.pop("default_headers")}
        if provider == "text-completion-openai":
            raise BackendError("Legacy text completions are unsupported by the any-llm backend.")
        provider_class = self.module.AnyLLM.get_provider_class(provider)
        if provider_class.MAX_RETRIES_SUPPORT != "unsupported":
            config["max_retries"] = 0
        if self.client is None or self.client_config != config:
            await self.aclose()
            if provider == "openai" and base:
                custom_config = dict(config)
                custom_config.pop("api_base")
                self.client = self.module.AnyLLM.create_openai_compatible("beeai", api_base=base, **custom_config)
            else:
                self.client = self.module.AnyLLM.create(provider, **config)
            self.client_config = config
        return self.client, request

    async def completion(self, params: dict[str, Any]) -> Any:
        if self.backend == "litellm":
            # BeeAI owns caching and parameter filtering. Keep the former behavior
            # scoped to this request instead of mutating LiteLLM's global settings.
            return await self.module.acompletion(**(params | {"drop_params": True, "caching": False}))
        client, request = await self._prepare(params)
        if request.get("timeout") is not None and client.TIMEOUT_SUPPORT == "unsupported":
            raise BackendError(f"any-llm cannot enforce request timeouts for {self.provider}; use backend='litellm'.")
        for message in request["messages"]:
            blocks = message.pop("thinking_blocks", None)
            if blocks:
                raise BackendError("LiteLLM thinking-block history cannot be replayed through any-llm.")
        return await client.acompletion(**request)

    async def embedding(self, params: dict[str, Any]) -> Any:
        if self.backend == "litellm":
            return await self.module.aembedding(**params)
        client, request = await self._prepare(params)
        request["inputs"] = request.pop("input")
        if not client.SUPPORTS_EMBEDDING:
            raise BackendError(f"any-llm does not support embeddings for {self.provider}.")
        return await client.aembedding(**request)

    def cost(self, response: Any) -> ChatModelCost:
        result = ChatModelCost()
        if self.backend != "litellm":
            return result
        usage = getattr(response, "usage", None)
        if usage:
            try:
                prompt, completion = self.module.cost_per_token(
                    model=response.model,
                    custom_llm_provider=self.provider,
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                    usage_object=usage,
                )
                result = ChatModelCost(
                    prompt_tokens_usd=prompt, completion_tokens_cost_usd=completion, total_cost_usd=prompt + completion
                )
            except Exception:
                pass
        cost = (getattr(response, "_hidden_params", None) or {}).get("response_cost")
        if cost is not None:
            with contextlib.suppress(ValueError, TypeError):
                result.total_cost_usd = float(cost)
        return result

    @staticmethod
    async def close_stream(stream: Any) -> None:
        """Close transport streams when exhausted, aborted, or rejected."""
        close = getattr(stream, "aclose", None) or getattr(stream, "close", None)
        if close:
            result = close()
            if inspect.isawaitable(result):
                await result

    async def aclose(self) -> None:
        """Release a reusable any-llm client before its event loop shuts down."""
        if self.client is not None:
            client = getattr(self.client, "client", None)
            self.client = None
            self.client_config = None
            if client is not None:
                await self.close_stream(getattr(client, "aio", client))
