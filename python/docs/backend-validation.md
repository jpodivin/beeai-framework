# Backend migration validation

Validation uses Python 3.11.13, LiteLLM **1.100.4**, and any-llm-sdk **1.40.2**.
The LiteLLM version and both locked distribution hashes match the pre-migration
lockfile. The security pin was not widened. Python 3.12/3.13 installation checks
are defined in CI, but were not executed locally.

## Completed checks

| Check | Result |
| --- | --- |
| Full unit suite, LiteLLM selected | 1,130 passed, 1 skipped (optional `acgs_lite` absent) |
| Full unit suite, any-llm selected | 1,128 passed, 1 skipped; two subsequently added stream tests also pass |
| Combined backend contracts and local live parity | 62 passed |
| Local llama.cpp parity subset | 12 passed across both backends |
| Ruff lint and formatting | Passed |
| Pyrefly | 0 errors; 314 existing suppressions |
| Poetry metadata and lock consistency | Passed, existing metadata deprecation warnings |
| Build wheel and source distribution | Passed |
| All provider extras installed together | Passed; LiteLLM remains 1.100.4 |
| Fresh core-only wheel installation | Neither backend installed; core and agent imports pass |
| Fresh any-llm-only wheel installation | LiteLLM absent; live chat, streaming and embeddings pass |
| Fresh LiteLLM-only wheel installation | Exactly 1.100.4 installed; any-llm absent |
| Fresh LangChain-only wheel installation | Both backends absent; wrapper imports and fake-model execution pass |

The live suite uses actual HTTP calls to two llama.cpp containers with Qwen3
chat and embedding models. It checks usage, streaming, structured output,
function calling and tool execution, LiteAgent, batch embeddings and retrieval.
The any-llm native Anthropic contract uses its actual SDK with HTTPX mock
transport to verify signed reasoning history; it is not a live Anthropic test.
Other contracts cover fragmented parallel calls, cache isolation, clone,
selection precedence, missing dependencies, authentication failure without
fallback, unsupported timeouts, stream cancellation and empty streams.

LiteLLM produces background logging-worker warnings when test event loops close.
These warnings remain visible; no LiteLLM version change was made to suppress
them. Cost estimates are unavailable through any-llm and documented as such.

## Broader E2E limits

The complete non-unit suite was executed with local llama.cpp endpoints:
**179 passed, 18 skipped, 37 failed**. That run used four pytest workers,
a 30-second inference timeout and a 60-second per-test deadline. It is not an
all-green result. Most failures were inference/test timeouts on CPU; other
failures included a llama.cpp sampler error, an embedding example sent to the
chat-only server, and an example requiring CLI arguments.

A targeted retry with thinking disabled, a 120-second inference timeout and a
180-second test deadline passed five of six representative cases: basic chat,
streaming, structured output, tool calling and multi-agent workflow creation.
The combined Ollama example still exceeded its deadline. The embedding example
passed separately when directed to the embedding server.

A retry of all 35 unresolved cases (excluding the separately verified embedding
example and the CLI-only example) completed with **25 passed and 10 failed**.
Seven failures remained 180-second timeouts: the Deepeval/Ragas experiments,
the combined Ollama example, complex/demo/react agents, and the OpenAPI tool
example. One failed in llama.cpp's sampler initialization. Two workflow examples
failed because their event handlers reference `ChatModelOutput.messages` instead
of `output`; those references and the output type are unchanged from the
pre-migration source. These results do not establish an all-green E2E suite.

Older examples name Granite and Llama models and may call weather/search or
other external services. Substituting Qwen on an OpenAI-compatible server does
not certify those models or services. Cloud examples without credentials are
excluded by the existing suite; local tests cannot verify their authentication,
multimodal payloads or provider-specific streaming. No cloud credentials were
available for this migration. The repository's `python:test:eval` task references
an `eval/` directory that is absent; evaluation examples were included in the
broader example run above.

See [inference-backends.md](inference-backends.md) for installation, known
provider limitations and reproducible local commands. Test logs were retained
locally under `/tmp/beeai-*.log`; they are not package artifacts.
