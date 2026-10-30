# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0
"""Explicit LiteLLM embedding compatibility entry point."""

from typing import Any

from beeai_framework.adapters.shared.embedding import ProviderEmbeddingModel
from beeai_framework.adapters.shared.embedding import ProviderEmbeddingModelOutput as LiteLLMEmbeddingModelOutput

__all__ = ["LiteLLMEmbeddingModel", "LiteLLMEmbeddingModelOutput"]


class LiteLLMEmbeddingModel(ProviderEmbeddingModel):
    def __init__(self, model_id: str, *, provider_id: str, **kwargs: Any) -> None:
        backend = kwargs.pop("backend", "litellm")
        if backend != "litellm":
            raise ValueError("LiteLLMEmbeddingModel requires backend='litellm'.")
        super().__init__(model_id, provider_id=provider_id, backend="litellm", **kwargs)
