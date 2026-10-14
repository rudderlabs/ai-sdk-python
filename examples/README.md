# Examples

Each folder is a small, runnable app that uses `rudderstack-ai` from this checkout (a [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/) member).

| Example | Integration | Shows |
| --- | --- | --- |
| [`openai-quickstart`](openai-quickstart) | `wrap_openai` | plain and streamed answers, feedback |
| [`openrouter-quickstart`](openrouter-quickstart) | `wrap_openai(provider="openrouter")` | a streamed answer through OpenRouter: its `usage.cost`, the served model's vendor |
| [`litellm-quickstart`](litellm-quickstart) | `instrument_litellm` | the LiteLLM SDK with `fallbacks=`: one call from the model that answered, `requested_model` |
| [`anthropic-quickstart`](anthropic-quickstart) | `wrap_anthropic` | a tool loop as one answer, `messages.stream()` |
| [`google-genai-quickstart`](google-genai-quickstart) | `wrap_google_genai` | Gemini function calling and streaming as one answer |
| [`bedrock-converse-tools-streaming`](bedrock-converse-tools-streaming) | `wrap_bedrock` | Bedrock Converse tool use followed by a streamed answer |
| [`langchain-agent`](langchain-agent) | `RudderStackCallbackHandler` | a LangChain agent run as one answer (Anthropic or OpenAI) |
| [`deep_agents_dogfood`](deep_agents_dogfood) | `RudderStackCallbackHandler` | deterministic and opt-in live multi-agent/Deep Agents attribution checks |
| [`openai-agents`](openai-agents) | `tracked_run` | a triage agent hands off to one of two specialists with tools; session as conversation; Responses or Chat Completions |
| [`claude-agent-sdk-quickstart`](claude-agent-sdk-quickstart) | `tracked_query` | SDK-reported cost, MCP tool |
| [`background-agent`](background-agent) | `ai_task` + `wrap_anthropic` | a scheduled job with a nested sub-task: no user identity, `account_id` / `on_behalf_of`, parent chaining, flush on exit |
| [`lambda-handler`](lambda-handler) | `wrap_openai` + `flush` / `aflush` | synchronous and asynchronous Lambda handlers that preserve response and classification events before the runtime freezes |
| [`chat-app`](chat-app) | `wrap_anthropic` + FastAPI + RudderStack JavaScript SDK | full-stack chat: `AIContextMiddleware` reads the browser SDK's cookies (`anonymousId`, `context.sessionId`), streaming with `bind()`, thumbs feedback; with `RUDDERSTACK_TRACING=1`, OpenTelemetry spans joined to the answers by `trace_id` and `interaction_id` |
| [`tracing-openai`](tracing-openai) | `register_tracing` + `opentelemetry-instrumentation-openai-v2` | tracing only: plain and streamed chat completions as `ai_otel_span` events |
| [`tracing-langchain-openinference`](tracing-langchain-openinference) | `register_tracing` + OpenInference LangChain | tracing only: a chain as one trace, `user.id` / `session.id` via `using_attributes` |
| [`tracing-fastapi-chat`](tracing-fastapi-chat) | `register_tracing` + openai-v2 + FastAPI | tracing only: per-request identity via baggage, HTTP spans filtered out, flush on shutdown |

## Configure

Copy `.env.example` to `.env` in the example folder and fill in real values. `.env` is gitignored.

Serverless handlers must call `flush()` or await `aflush()` before returning; otherwise the runtime can freeze with response or classification events still queued. The `lambda-handler` example shows both invocation styles.

Most user-facing product-events examples send both identities (`user_id` and the browser SDK's `anonymous_id`: the scripts forward a labelled placeholder, `chat-app` reads the browser SDK's cookies; `background-agent` is a system run and sends neither) and enable content capture so their events carry prompt and answer text. Content capture is off by default in the library and in `lambda-handler`; set `RUDDERSTACK_CAPTURE_CONTENT=1` only after reviewing prompts and answers for PII or secrets. On a provider error (e.g. a 429), the scripts print one line, still deliver the `response_status: error` event, and exit with code 1. The `tracing-*` examples keep content capture off and take identity from span attributes (`user.id`, `session.id`).

| Variable | Used by |
| --- | --- |
| `RUDDERSTACK_WRITE_KEY` | all |
| `RUDDERSTACK_DATA_PLANE_URL` | all |
| `ANTHROPIC_API_KEY` | Anthropic, LangChain, Claude Agent SDK, background agent, chat app |
| `AWS_REGION`, `BEDROCK_MODEL_ID` | Bedrock Converse (credentials use boto3's standard AWS credential chain) |
| `OPENAI_API_KEY` | OpenAI, LangChain (with `LLM_PROVIDER=openai`), tracing examples |
| `GEMINI_API_KEY` | Google Gen AI quickstart |
| `OPENROUTER_API_KEY` | OpenRouter quickstart |
| `LITELLM_BASE_URL`, `LITELLM_MODEL`, `LITELLM_FALLBACK_MODEL` | LiteLLM quickstart (default: a LiteLLM proxy on 127.0.0.1:4000) |
| `LLM_PROVIDER` | LangChain: `anthropic` or `openai`; defaults to `anthropic` when `ANTHROPIC_API_KEY` is set |
| `PORT` | chat app (default 3000) |
| `RUDDERSTACK_TRACING` | chat app: `1` also sends the Anthropic calls' OpenTelemetry spans |
| `RUDDERSTACK_JS_WRITE_KEY`, `RUDDERSTACK_CONFIG_URL` | chat app page: a JavaScript source's write key (falls back to `RUDDERSTACK_WRITE_KEY`) and an optional `configUrl` |
| `OPENAI_MODEL`, `ANTHROPIC_MODEL`, `GEMINI_MODEL` | optional model override |
| `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`, `GEMINI_BASE_URL` | optional; point at the local mock or an OpenAI-compatible endpoint to run without keys |

The OpenAI Agents example defaults to the Responses API, and to Chat Completions when `OPENAI_BASE_URL` points anywhere but `api.openai.com` (`OPENAI_AGENTS_API` overrides either). To use Ollama:

```bash
cd examples/openai-agents
OPENAI_API_KEY=ollama OPENAI_BASE_URL=http://127.0.0.1:11434/v1 OPENAI_MODEL=qwen3:1.7b \
RUDDERSTACK_WRITE_KEY=<write-key> RUDDERSTACK_DATA_PLANE_URL=<data-plane-url> \
uv run main.py
```

## Run without API keys

The test suite's mock server speaks the OpenAI, Anthropic, Google Gen AI and RudderStack data plane APIs. From the repository root:

```bash
uv sync --all-packages --all-extras
uv run python tests/mock_server.py --port 8787   # leave running
```

In another shell, point an example at it (any non-empty key works):

```bash
cd examples/openai-quickstart
OPENAI_API_KEY=sk-mock OPENAI_BASE_URL=http://127.0.0.1:8787/v1 \
RUDDERSTACK_WRITE_KEY=local RUDDERSTACK_DATA_PLANE_URL=http://127.0.0.1:8787 \
uv run main.py
curl -s http://127.0.0.1:8787/_mock/events   # what reached the "data plane"
```

CI runs every example this way and validates each event against [`spec/ai-events-v0.2.schema.json`](../spec/ai-events-v0.2.schema.json), and each `ai_otel_span` event against [`spec/ai-otel-span-v0.1.schema.json`](../spec/ai-otel-span-v0.1.schema.json) plus a strict OTLP/JSON parse: `uv run pytest -m e2e`. `openai-agents` instead replays the cassettes in `spec/fixtures/cassettes/` (shared with the Node.js SDK; synthetic until recorded against the real API) and asserts the event fields against them. With real keys exported, `uv run pytest -m live` runs them against the real APIs (events still go to the mock data plane so they can be checked).

For a fast multi-agent field check, run `uv run python main.py` from `examples/deep_agents_dogfood`. It deterministically asserts agent/model errors, cache writes, MCP splitting, nesting, safe tool errors, measured durations, and validates emitted events against the v0.2 schema. Set `DOGFOOD_LIVE=1` with `ANTHROPIC_API_KEY` to drive the same callback integration through a real Deep Agents graph; without credentials, live mode exits with a clear skip message.
 exits with a clear skip message.
