# Inference backends

The base `beeai-framework` package installs neither LiteLLM nor any-llm. The
OpenAI SDK remains a core dependency for schema types/utilities; installing it
does not select an inference backend.

## Install and select

```sh
pip install 'beeai-framework[any-llm]'
export BEEAI_BACKEND=any-llm
```

For existing applications using LiteLLM:

```sh
pip install 'beeai-framework[litellm]'
export BEEAI_BACKEND=litellm
```

LiteLLM is **exactly pinned to 1.100.4**. Do not widen or upgrade this security
pin as part of dependency maintenance without separate verification. any-llm-sdk
is pinned to 1.40.2, the version used for this implementation and its checks.
Both extras can coexist. Neither backend is inferred from installed packages,
and errors never trigger a fallback to the other backend.

Explicit selection overrides the environment:

```python
from beeai_framework.backend import ChatModel, EmbeddingModel, Backend

chat = ChatModel.from_name("openai:gpt-4.1-mini", backend="any-llm")
embedding = EmbeddingModel.from_name("openai:text-embedding-3-small", backend="any-llm")
models = Backend.from_name(
    chat="openai:gpt-4.1-mini",
    embedding="openai:text-embedding-3-small",
    backend="any-llm",
)
```

Provider constructors accept the same `backend` keyword. Existing provider
names, credentials and base URL settings remain the entry points. Credentials
and model availability still depend on the chosen provider. Missing selection
or missing backend packages produce actionable errors. Clone preserves the
selection; shared cache keys distinguish backend, provider, model and settings.
The compatibility classes in `adapters.litellm` explicitly select LiteLLM.

Close provider models with `await model.aclose()` when finished, before closing
the event loop, to release any-llm's reusable HTTP client. Streams are closed on
completion, errors and early exit.

## Provider dependencies and limitations

| Use | Extra | Status with any-llm 1.40.2 |
| --- | --- | --- |
| OpenAI and OpenAI-compatible endpoints | `any-llm` | Local llama.cpp chat/embedding contracts tested |
| Anthropic | `any-llm` | Native SDK HTTP contract and signed reasoning replay tested; no live cloud test |
| Azure OpenAI | `any-llm` | Upstream uses `/openai/v1/`; dated Azure `api_version` configurations are not compatible |
| Gemini | `any-llm-gemini` | Provider SDK required; signed tool-call metadata explicitly rejected |
| Vertex AI | `any-llm-vertexai` | Use application-default credentials; explicit `vertex_credentials` rejected |
| Bedrock | `any-llm-bedrock` | AWS settings mapped; no live cloud validation |
| Mistral | `any-llm-mistral` | Provider SDK required; no live cloud validation |
| Groq | `any-llm-groq` | Chat SDK required; Groq embeddings are explicitly unsupported |
| Watsonx | `any-llm-watsonx` | Chat timeout support and embeddings unavailable; use LiteLLM |
| xAI | `any-llm-xai` | Native backend cannot enforce request timeout; use LiteLLM |

Ollama, Qwen, DeepSeek and MiniMax retain their existing OpenAI-compatible
routing. Tests against llama.cpp validate that protocol, not the native Ollama
API or those cloud services. Legacy OpenAI text completions are unsupported by
any-llm. Unsupported embedding providers fail explicitly.

Text, streaming, parallel tool-call fragments, structured output, usage,
embeddings, agent execution and retrieval share BeeAI's existing normalization.
Any-llm reasoning text and message-level metadata are preserved. Cross-backend
replay of LiteLLM thinking blocks is rejected. Gemini tool-call signatures are
not silently discarded: such responses fail with a limitation error.

Any-llm does not supply LiteLLM's model cost database. Its cost fields retain the
existing zero defaults, meaning **unavailable**, not free inference. Token usage
is preserved when the provider supplies it. Framework retries remain in place;
SDK retries are disabled only where any-llm exposes that control (OpenAI, Anthropic, Azure, Gemini, Vertex and Groq). Bedrock, Mistral, Watsonx and xAI can retain native SDK retries. This is not universal
provider parity; use LiteLLM for the explicitly unsupported capabilities.

## LangChain

A LangChain chat wrapper already exists and remains optional:
`pip install 'beeai-framework[langchain]'`, then wrap a LangChain model with
`beeai_framework.adapters.langchain.backend.chat.LangChainChatModel(model)`.
It does not require either inference backend. It is not a third value for
`BEEAI_BACKEND`: it accepts a constructed LangChain model and does not supply a
matching embedding adapter. Reimplementing it as another provider dispatcher
would duplicate existing functionality without delivering embedding parity.

## Validation

Offline contracts live in `tests/backend/test_backend_selection.py`; the
security pin and optional dependency contract are guarded in
`tests/backend/test_backend_packaging.py`. Existing LiteLLM regression tests
continue to exercise the shared adapter. The test suite defaults to LiteLLM
for historical fixtures; applications have no such default.

Local live contracts in `tests/backend/test_backend_parity_e2e.py` cover both
backends: text and streaming with usage, structured output, tool execution,
LiteAgent, batched embeddings and vector retrieval. Start two llama.cpp server
containers (CPU execution is sufficient), exposing ports 18080 and 18081:

```sh
podman run -d --name beeai-parity-chat -p 18080:8080 \
  -v /tmp/beeai-llama-models:/root/.cache/huggingface:Z \
  ghcr.io/ggml-org/llama.cpp:server@sha256:b32890309c1a33a534a01b0b461e953dc2c5a6bac20213abcf48e22847a19c85 \
  -hf Qwen/Qwen3-4B-GGUF:Q4_K_M --host 0.0.0.0 --port 8080 \
  --jinja -c 8192 --parallel 1 --alias beeai-chat
podman run -d --name beeai-parity-embedding -p 18081:8080 \
  -v /tmp/beeai-llama-models:/root/.cache/huggingface:Z \
  ghcr.io/ggml-org/llama.cpp:server@sha256:b32890309c1a33a534a01b0b461e953dc2c5a6bac20213abcf48e22847a19c85 \
  -hf Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0 --host 0.0.0.0 --port 8080 \
  --embedding --pooling last -c 2048 --parallel 1 --alias beeai-embedding
```

Wait for both `/health` endpoints, then from `python/` in the project environment:

```sh
BEEAI_E2E_CHAT_URL=http://127.0.0.1:18080/v1 \
BEEAI_E2E_EMBEDDING_URL=http://127.0.0.1:18081/v1 \
poetry run pytest tests/backend/test_backend_parity_e2e.py -q
poetry run pytest -m unit
```

Cloud provider authentication, model-specific multimodal behavior and native
provider streaming require credentials and separate live verification. Local
OpenAI-compatible tests cannot certify them. The alternative-library survey is
in [backend-alternatives.md](backend-alternatives.md). Detailed test results and
limits are recorded in [backend-validation.md](backend-validation.md).

The tested model cache used Hugging Face revisions
`bc640142c66e1fdd12af0bd68f40445458f3869b` (chat) and
`370f27d7550e0def9b39c1f16d3fbaa13aa67728` (embedding). Verify the cached GGUF
SHA-256 values when reproducing the run: chat
`7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`,
embedding `06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439`.
The `-hf` shorthand resolves a mutable repository revision; use downloaded,
verified model files with `-m` when strict reproducibility is needed.

For broader examples, llama.cpp's [server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
include `--reasoning off`. This avoids spending the CPU test deadline on long
reasoning generations. It does not make Qwen equivalent to the Granite and
Llama models named by the older examples.
