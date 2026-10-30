# Python backend alternatives assessment

Research date: 2026-10-30. Scope: feasibility and migration design, not an implemented replacement.

## Recommendation

Introduce any-llm as an explicitly selected backend and make LiteLLM strictly optional in the same change. A base installation and an any-llm installation must import and operate without LiteLLM installed; only explicitly selecting the LiteLLM extra should install it. Retaining LiteLLM as a mandatory dependency, even temporarily in the proposed implementation, does not meet the objective. A complete replacement is feasible in principle but is not justified as a drop-in change by this investigation.

The main obstacle is preserving BeeAI behavior, not forwarding chat requests. No runtime compatibility, dependency resolution, performance, or live provider tests were performed. External documentation and upstream main-branch metadata are moving references, not evidence for a particular released version. Select and pin a release before prototyping.

## Existing extension points and coupling

- `beeai_framework/backend/chat.py`: `ChatModel.from_name` parses a provider and delegates to `load_model`; the abstract model already owns execution, caching, events and streaming orchestration.
- `beeai_framework/backend/utils.py`: `load_model` imports a provider-specific class dynamically. Backend selection should be introduced here (and in chat/embedding factories), rather than redefining provider identity.
- `beeai_framework/adapters/litellm/chat.py`: normalizes messages, tools and structured output; filters supported parameters; performs async completion; merges streamed tool arguments; preserves signed thinking blocks; computes costs and reads proxy cost metadata. It also changes LiteLLM global configuration.
- `beeai_framework/adapters/litellm/embedding.py`: has its own request/response mapping and exposes a LiteLLM-specific raw response. Embedding migration must be included explicitly.
- Provider classes inherit these implementations. Anthropic customizes temperature handling; Groq catches LiteLLM-specific errors; Watsonx resolves project/space/region credentials. Replacing the superclass without retaining those contracts would change behavior.
- `beeai_framework/adapters/transformers/backend/chat.py` imports a schema utility through the LiteLLM package. Move shared utilities out before making LiteLLM optional.
- `beeai_framework/backend/utils.py` imports an OpenAI internal schema helper. Audit and declare direct dependencies currently supplied transitively by LiteLLM, including OpenAI and dotenv where used. Optionalizing LiteLLM alone is insufficient.

**Already possible:** `LangChainChatModel` wraps a LangChain `BaseChatModel`, supports asynchronous and streamed calls, tools and structured output. Thus using another inference implementation does not require inventing a new extension mechanism. However, `pyproject.toml` currently installs LiteLLM unconditionally, so this does not deliver a LiteLLM-free installation. Its current extras also pull a substantial LangChain stack.

## Candidates

| Candidate | Fit | Main tradeoff | Assessment |
| --- | --- | --- | --- |
| any-llm | Async completion interface close to the current adapter; provider metadata and provider extras | Still needs BeeAI mappings and provider parity work | Preferred new backend |
| Existing LangChain adapter | Already integrated; provider integrations can be supplied by callers | Additional abstraction and dependencies; current adapter needs parity testing | Fastest existing alternative |
| Pydantic AI model layer | Provider abstraction and selective `pydantic-ai-slim` extras | Different message/stream model; avoid adopting a second agent orchestration layer | Credible second candidate |
| Mirascope | Async, streaming, tools and structured outputs | Different abstraction and provider coverage; version-specific APIs | Less direct fit |
| Direct provider SDKs | Full control over request and response fidelity | BeeAI must maintain every provider translation and workaround | Good for selected providers, expensive universal replacement |

Pydantic AI references: [installation](https://pydantic.dev/docs/ai/overview/install/), [models/providers](https://pydantic.dev/docs/ai/models/overview/).
Mirascope references: [features](https://mirascope.com/docs/learn/llm), [providers](https://mirascope.com/docs/learn/llm/providers). These rankings are architectural judgments, not benchmark results.

## any-llm findings

The distribution is `any-llm-sdk`, imported as `any_llm`. Upstream metadata requires Python >=3.11, overlapping BeeAI's >=3.11,<3.14 range. Provider extras exist; the core still includes OpenAI, Anthropic, HTTPX, Pydantic and other dependencies. Therefore it is not a dependency-free transport abstraction. See [upstream package metadata](https://raw.githubusercontent.com/mozilla-ai/any-llm/main/pyproject.toml).

The [AnyLLM API](https://docs.mozilla.ai/api-reference/any-llm.md) exposes reusable provider instances, asynchronous completion and streaming, provider metadata, retry configuration and optional unified exceptions. Its completion objects are not LiteLLM response objects: BeeAI's `.get` access and `StreamingChoices` type checks must be replaced with explicit mapping. Similar function names do not establish compatibility.

The [provider matrix](https://docs.mozilla.ai/providers.md) lists most relevant providers, including Watsonx, Bedrock, Azure, Vertex, Gemini and Ollama. Notably, Watsonx embeddings are marked unsupported while BeeAI has a Watsonx embedding adapter. Groq embeddings are also marked unsupported, but BeeAI already explicitly rejects them; Groq is not a migration gap. Watsonx blocks claiming full embedding parity. Map names explicitly (for example BeeAI MistralAI versus any-llm `mistral`); investigate Qwen/DashScope endpoint and credential equivalence rather than assuming aliases suffice.

Provider-level metadata is not a substitute for LiteLLM's model-specific supported-parameter lookup. Establish tested capability profiles or explicit configuration. Signed Anthropic thinking history, cache controls, multimodal messages, structured output, token usage, and cost accounting remain unverified. Do not report missing cost information as an accurately measured zero.

## Proposed packaging and selection

Illustrative API, not currently implemented:

```text
pip install 'beeai-framework[any-llm]'
pip install 'beeai-framework[any-llm-ollama]'
pip install 'beeai-framework[litellm]'
ChatModel.from_name("ollama:granite4:latest", backend="any-llm")
```

Make `litellm` and `any-llm-sdk` optional Poetry dependencies and expose matching extras. Provider-specific extras should request the corresponding any-llm SDK extras; validate the actual Poetry representation and generated wheel metadata. Avoid enabling all providers by default. Explicitly support installation of both backends.

Package extras only add dependencies: an `[any-llm]` extra cannot remove a mandatory LiteLLM dependency. Changing the base package dependency contract and removing unconditional LiteLLM imports are prerequisites for this implementation, not deferred follow-up work. Document the resulting installation migration: existing LiteLLM users must explicitly install `[litellm]`. Check transitive dependencies too; an any-llm installation that indirectly installs LiteLLM fails the acceptance criterion.

Keep backend selection explicit and deterministic; do not choose based on which distribution happens to be installed. Missing extras should produce an actionable installation error. Preserve provider names, model IDs containing colons, environment aliases, direct provider-class compatibility, and clone configuration. Do not silently fall back to LiteLLM if a selected any-llm provider lacks a feature.

Use separate `AnyLLMChatModel` and `AnyLLMEmbeddingModel` implementations. Extract only truly shared normalization utilities; do not subclass LiteLLM to implement a supposedly LiteLLM-free backend. Audit shared cache use: current chat cache keys serialize model input; backend selection must not allow responses from distinct implementations/configurations to collide when a cache is shared.

## Validation required before adoption

1. Build wheels and test fresh environments: core only, LiteLLM only, any-llm only, both, and representative provider extras. Verify installed distributions and core/agent imports without LiteLLM. Resolve supported Python 3.11–3.13 combinations and existing optional integrations.
2. Offline transport contract tests: nonstream text, usage-only chunks, empty streams, fragmented parallel tool calls, malformed JSON, structured output validation, Unicode boundaries, multimodal content and reasoning metadata round trips.
3. Exercise abort/timeout behavior, stream cleanup, retries without multiplicative retry layers, fallback errors, clone settings, shared cache isolation and missing dependencies.
4. Embeddings: batch ordering, dimensions, empty inputs, usage and raw-response compatibility. Explicitly document unsupported providers.
5. Live smoke tests with local Ollama and authorized provider credentials: OpenAI-style endpoint, Anthropic multi-turn thinking/tools, Gemini/Vertex, Bedrock and Watsonx. Provider-specific authentication cannot be validated by an OpenAI-shaped mock.
6. Compare latency, import time and installed dependency footprint on pinned versions before making performance or size claims.

Suggested implementation sequence within the change: dependency/import cleanup and mandatory-dependency removal; any-llm chat adapter for a small provider set; embedding adapter; explicit factory selection; installation isolation tests. Deliver these together so the first implementation supports an operational LiteLLM-free installation. Expand provider parity subsequently, with unsupported features reported explicitly. Full removal of the optional LiteLLM adapter remains contingent on resolving embedding gaps and preserving the contracts above.

## Expanded survey: aisuite and further alternatives

### aisuite

**Verdict: credible optional chat backend; not currently demonstrated as a full replacement.**

The inspected [package metadata](https://raw.githubusercontent.com/andrewyng/aisuite/main/pyproject.toml) declares Python ^3.10, provider-specific extras, and no direct LiteLLM dependency. Core dependencies are Pydantic, HTTPX and docstring-parser. This is a good packaging fit, subject to verifying the resolved dependency tree. The OpenAI extra constrains OpenAI to ^1.107.0, whereas the previously inspected any-llm main requires >=2.18.0: these snapshots cannot resolve together when aisuite's OpenAI extra is enabled. Pin actual releases and test the intended extra combinations rather than promising every backend can coexist.

The current [client implementation](https://raw.githubusercontent.com/andrewyng/aisuite/main/aisuite/client.py) offers `chat.completions.acreate` and async streaming. It also supports automatic tool execution via `max_turns`. A BeeAI adapter should pass tool schemas without enabling that loop, keeping execution under BeeAI's control. I found chat and audio interfaces, but no unified embeddings interface in this client. Embeddings therefore require a separate implementation or further upstream work.

The [provider base](https://raw.githubusercontent.com/andrewyng/aisuite/main/aisuite/provider.py) defaults async completion to `asyncio.to_thread`. Streaming is opt-in; its async fallback bridges a synchronous producer through an unbounded queue and does not visibly propagate consumer cancellation to that producer. For providers inheriting this fallback, cancellation and backpressure are concrete integration concerns. Providers overriding it with native async behavior must be assessed separately. It would be inaccurate to describe current aisuite as simply lacking async or streaming.

Remaining gates: per-provider streaming/tool support, structured output, signed reasoning-history fidelity, usage/cost mapping, and authentication parity. No runtime tests were performed; main-branch features are not assumed available in a released wheel.

### Other projects found online

| Project | Evidence and fit | Disposition |
| --- | --- | --- |
| [RouteHub](https://github.com/The-Swarm-Corporation/RouteHub) | Documents async completions, async embeddings, streams and LiteLLM-style helper APIs. Its migration guide explicitly changes response types to OpenAI objects and moves global settings to per-call options. | Worth a focused compatibility spike alongside any-llm. Not proven drop-in for BeeAI's internal LiteLLM imports or provider coverage. |
| [Kosong](https://raw.githubusercontent.com/MoonshotAI/kimi-cli/main/packages/kosong/README.md) | Async agent-oriented abstraction; current README explicitly says archived and no longer maintained. [Metadata](https://raw.githubusercontent.com/MoonshotAI/kimi-cli/main/packages/kosong/pyproject.toml) requires Python >=3.12. | Reject for this migration: maintenance status and loss of BeeAI's Python 3.11 support. |
| [Bifrost](https://github.com/maximhq/bifrost) | OpenAI-compatible gateway with routing and failover. | Viable if a separately deployed gateway is desired; not an in-process Python provider adapter. |
| [Portkey Gateway](https://github.com/Portkey-AI/gateway) | Multi-provider gateway. | Similar architectural tradeoff: server deployment and a client adapter, rather than just changing a package extra. |

RouteHub's published speed and compatibility claims have not been independently tested here. Its raw package metadata could not be retrieved through the browser, so no resolved-dependency or package-isolation conclusion is made. Gateway use would still require replacing BeeAI's current LiteLLM-based OpenAI adapter; merely changing its base URL leaves LiteLLM installed.

### Revised shortlist

Keep any-llm as the leading candidate, with RouteHub as a compatibility-focused challenger and aisuite as a chat-focused candidate. The existing LangChain adapter remains the quickest already-integrated path; Pydantic AI's model layer remains a credible alternative when deeper message mapping is acceptable. Prefer testing these concrete options over treating gateway lists as interchangeable Python SDK replacements.

The acceptance criterion is unchanged: the selected alternative must install and operate without LiteLLM, directly or transitively. A separate native embedding adapter is acceptable architecturally, but its maintenance and provider coverage must be included in the comparison rather than hidden behind an optional LiteLLM fallback.

## Implementation preparation

The initial Poetry check failed because the `huggingface` and `all` extras referenced undeclared `datasets`, and `all` referenced undeclared `llama-index`. Removed the dangling datasets entries and corrected the latter to the declared `llama-index-core`. Regenerated the lock file and synchronized the existing project virtual environment. The migration is now implemented; see [installation and capability limits](inference-backends.md).

The original environment's unit baseline passed: 1,116 passed, 1 skipped, 220 deselected. That environment contained LiteLLM 1.89.2 rather than the manifest's 1.100.4; this result is not validation of the synchronized environment or the planned migration. The selected released any-llm candidate is 1.40.2, as reported by PyPI metadata during preparation. The local llama.cpp parity suite now passes all 12 cases across both backends, including chat, streaming, tools, structured output, agents, embeddings and retrieval. Cloud-specific parity remains unverified without credentials.
