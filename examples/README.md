# Examples

Each folder is a small, runnable app that uses `rudderstack-ai` from this checkout (a [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/) member).

| Example | Integration | Shows |
| --- | --- | --- |
| [`openai-quickstart`](openai-quickstart) | `wrap_openai` | plain and streamed answers, feedback |
| [`openai-responses`](openai-responses) | `wrap_openai` | Responses API with a reasoning model: a streamed function call, `previous_response_id`, reasoning tokens, an `incomplete` answer |
| [`azure-openai`](azure-openai) | `wrap_openai(provider="azure.ai.openai")` | `AzureOpenAI`: a deployment, streamed usage, the base model Azure reports |
| [`openrouter-quickstart`](openrouter-quickstart) | `wrap_openai(provider="openrouter")` | a streamed answer through OpenRouter: its `usage.cost`, the served model's vendor |
| [`litellm-quickstart`](litellm-quickstart) | `instrument_litellm` | the LiteLLM SDK with `fallbacks=`: one call from the model that answered, `requested_model` |
| [`litellm-proxy`](litellm-proxy) | `wrap_openai(provider="litellm")` | a LiteLLM proxy model group that fails over: one call from the served deployment (`x-litellm-model-name`), the proxy's cost, `requested_model` |
| [`anthropic-quickstart`](anthropic-quickstart) | `wrap_anthropic` | a tool loop as one answer, `messages.stream()` |
| [`anthropic-thinking-cache`](anthropic-thinking-cache) | `wrap_anthropic` | extended thinking (reasoning tokens) and a one-hour prompt cache: a write, then a read, priced at their own rates |
| [`anthropic-cloud`](anthropic-cloud) | `wrap_anthropic` | `AnthropicBedrock` and `AnthropicVertex`: `aws.bedrock` / `gcp.vertex_ai`, one price for their model IDs |
| [`provider-retries`](provider-retries) | `wrap_anthropic` | the Anthropic client retrying a 429: one call, priced once; an error once the retries are used up |
| [`google-genai-quickstart`](google-genai-quickstart) | `wrap_google_genai` | Gemini function calling and streaming as one answer |
| [`bedrock-converse-tools-streaming`](bedrock-converse-tools-streaming) | `wrap_bedrock` | Bedrock Converse tool use followed by a streamed answer |
| [`langchain-agent`](langchain-agent) | `RudderStackCallbackHandler` | a LangChain agent run as one answer (Anthropic or OpenAI) |
| [`langgraph-checkpoint`](langgraph-checkpoint) | `RudderStackCallbackHandler` | subgraph + `Send` fan-out, SQLite `interrupt()` and resume in a new process |
| [`deep-agents`](deep-agents) | `RudderStackCallbackHandler` | Deep Agents across providers: a Claude `support` agent delegates through `task` to a Gemini `researcher` and a Claude `billing` subagent; per-agent usage and cost, `parent_tool` |
| [`deep_agents_dogfood`](deep_agents_dogfood) | `RudderStackCallbackHandler` | deterministic and opt-in live multi-agent/Deep Agents attribution checks |
| [`openai-agents`](openai-agents) | `tracked_run` | a triage agent hands off to one of two specialists with tools; session as conversation; Responses or Chat Completions |
| [`claude-agent-sdk-quickstart`](claude-agent-sdk-quickstart) | `tracked_query` | SDK-reported cost; a tool on a real local MCP server over stdio or Streamable HTTP, reported with `mcp_server` |
| [`claude-agent-sdk-subagents`](claude-agent-sdk-subagents) | `tracked_query` | the main agent delegates to a declared subagent: its calls, MCP tool and `parent_tool: Agent` |
| [`cookieless-bot`](cookieless-bot) | `wrap_anthropic` + `ai_interaction` / `ai_task` | Slack-style and cron handlers with explicit identity and conversation IDs |
| [`record-call`](record-call) | `ai_interaction` + `record_call` | manual instrumentation of a provider no wrapper covers (Cohere over plain HTTP): tokens, finish reason, a registered price; an unpriced failed call |
| [`streaming-failures`](streaming-failures) | `wrap_anthropic` | a streamed answer the user aborts and one the provider fails: tokens and parallel tool calls seen so far are kept, unpriced |
| [`scores-evaluator`](scores-evaluator) | `configure(evaluator=...)` + `track_score` | a code check and an LLM judge score every successful answer, a human review comes later: three `ai_interaction_scored` events |
| [`cost-estimation`](cost-estimation) | `register_prices` + `estimate_cost` | `total_cost_usd` from your prices, the same estimate in code and a what-if on another model |
| [`background-agent`](background-agent) | `ai_task` + `wrap_anthropic` | a scheduled job with a nested sub-task: no user identity, `account_id` / `on_behalf_of`, parent chaining, flush on exit |
| [`lambda-handler`](lambda-handler) | `wrap_openai` + `flush` / `aflush` | synchronous and asynchronous Lambda handlers that preserve response and classification events before the runtime freezes |
| [`mcp-server`](mcp-server) | `wrap_mcp_server` | an MCP server over stdio and Streamable HTTP, on 2025-11-25 and 2026-07-28: clients seen, tool calls, an elicitation, a resource, a prompt, a declared tool event, `request_capability` |
| [`mcp-server-lowlevel`](mcp-server-lowlevel) | `wrap_mcp_server` | a low-level `mcp.server.lowlevel.Server` over stdio and Streamable HTTP, both eras: a tool call, a protocol error, a resource, a prompt |
| [`mcp-server-fastmcp-v1`](mcp-server-fastmcp-v1) | `wrap_mcp_server` | an `mcp` 1.x `FastMCP` server over stdio and Streamable HTTP (2025-11-25), with the same events as `mcp-server`; its own environment (`uv sync --group mcp1`) |
| [`openai-agents-mcp`](openai-agents-mcp) | `tracked_run` + `rudderstack_mcp_tool_meta` | an agent calling `mcp-server` over stdio: each `mcp_tool_called` carries its answer's `interaction_id` and `trace_id` |
| [`chat-app`](chat-app) | `wrap_anthropic` + FastAPI + RudderStack JavaScript SDK | full-stack chat: `AIContextMiddleware` reads the browser SDK's cookies (`anonymousId`, `context.sessionId`), streaming with `bind()`, thumbs feedback; with `RUDDERSTACK_TRACING=1`, OpenTelemetry spans joined to the answers by `trace_id` and `interaction_id` |
| [`django-middleware`](django-middleware) | `wrap_openai` + `DjangoAIContextMiddleware` | a Django view: identity (`anonymousId`, `context.sessionId`, fallback `userId`) from the browser SDK's cookies |
| [`flask-middleware`](flask-middleware) | `wrap_openai` + `init_flask` | a Flask route: identity (`anonymousId`, `context.sessionId`, fallback `userId`) from the browser SDK's cookies |

## Advanced: OpenTelemetry export

These export OpenTelemetry spans as `ai_otel_span` events with `rudderstack.ai.tracing` (the `tracing` extra; see [docs/tracing.md](../docs/tracing.md)).

| Example | Integration | Shows |
| --- | --- | --- |
| [`tracing-openai`](tracing-openai) | `register_tracing` + `opentelemetry-instrumentation-openai-v2` | tracing only: plain and streamed chat completions as `ai_otel_span` events |
| [`tracing-langchain-openinference`](tracing-langchain-openinference) | `register_tracing` + OpenInference LangChain | tracing only: a chain as one trace, `user.id` / `session.id` via `using_attributes` |
| [`tracing-fastapi-chat`](tracing-fastapi-chat) | `register_tracing` + openai-v2 + FastAPI | tracing only: per-request identity via baggage, HTTP spans filtered out, flush on shutdown |

## Configure

Copy `.env.example` to `.env` in the example folder and fill in real values. `.env` is gitignored.

Serverless handlers must call `flush()` or await `aflush()` before returning; otherwise the runtime can freeze with response or classification events still queued. `lambda-handler` shows both invocation styles.

Every user-facing product-events example sends both identities (`user_id` and the browser SDK's `anonymous_id`: the scripts forward a labelled placeholder, `chat-app` reads the browser SDK's cookies; `background-agent` is a system run and sends neither; `lambda-handler` sends `user_id` only) and turns content capture on, so its events carry prompt and answer text. Content capture is off by default in the library: review it for PII before enabling it in production. Cookieless bots must not rely on the default shared `ai_system` anonymous ID alone: set a stable bot/workspace `anonymous_id`, `account_id`, and per-thread/job `conversation_id`, as `cookieless-bot` does, or unrelated bot traffic can merge in identity-based analytics. On a provider error (e.g. a 429), the scripts print one line, still deliver the `response_status: error` event, and exit with code 1. The `tracing-*` examples keep content capture off and take identity from span attributes (`user.id`, `session.id`).

| Variable | Used by |
| --- | --- |
| `RUDDERSTACK_WRITE_KEY` | all |
| `RUDDERSTACK_DATA_PLANE_URL` | all |
| `ANTHROPIC_API_KEY` | Anthropic (quickstart, thinking cache, provider retries), LangChain, Deep Agents, Claude Agent SDK, background agent, chat app |
| `AWS_REGION`, `BEDROCK_MODEL_ID` | Bedrock Converse (credentials use boto3's standard AWS credential chain) |
| `OPENAI_API_KEY` | OpenAI, OpenAI Responses, OpenAI Agents (and with MCP), Lambda handler, LangChain (with `LLM_PROVIDER=openai`), tracing examples |
| `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT` | Azure OpenAI (optional `AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_BASE_MODEL`, `AZURE_OPENAI_API_VERSION`) |
| `ANTHROPIC_CLOUD` | Anthropic cloud: `bedrock` (`AWS_BEARER_TOKEN_BEDROCK`, `AWS_REGION`) or `vertex` (`ANTHROPIC_VERTEX_ACCESS_TOKEN` or Application Default Credentials, `ANTHROPIC_VERTEX_PROJECT_ID`, `CLOUD_ML_REGION`) |
| `GEMINI_API_KEY` | Google Gen AI quickstart |
| `GOOGLE_API_KEY` | Deep Agents (the Gemini researcher; `langchain-google-genai` falls back to `GEMINI_API_KEY`) |
| `OPENROUTER_API_KEY` | OpenRouter quickstart |
| `LITELLM_BASE_URL`, `LITELLM_MODEL`, `LITELLM_FALLBACK_MODEL` | LiteLLM quickstart (default: a LiteLLM proxy on 127.0.0.1:4000) |
| `LITELLM_BASE_URL`, `LITELLM_API_KEY`, `LITELLM_MODEL` | LiteLLM proxy (default: `http://127.0.0.1:4000/v1`, model group `unavailable-model`) |
| `COHERE_API_KEY` | record call (optional `COHERE_BASE_URL`) |
| `LLM_PROVIDER` | LangChain: `anthropic` or `openai`; defaults to `anthropic` when `ANTHROPIC_API_KEY` is set |
| `PORT` | chat app (default 3000) |
| `PORT` | Django middleware (default 8000), Flask middleware (default 5000) |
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
uv sync --all-packages --all-extras --no-extra litellm --no-extra all   # litellm-quickstart has its own environment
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

CI runs every example this way and validates each event against [`spec/ai-events-v0.3.schema.json`](../spec/ai-events-v0.3.schema.json), and each `ai_otel_span` event against [`spec/ai-otel-span-v0.1.schema.json`](../spec/ai-otel-span-v0.1.schema.json) plus a strict OTLP/JSON parse: `uv run pytest -m e2e`. `openai-agents` instead replays the cassettes in `spec/fixtures/cassettes/` (shared with the Node.js SDK; synthetic until recorded against the real API) and asserts the event fields against them. With real keys exported, `uv run pytest -m live` runs them against the real APIs (events still go to the mock data plane so they can be checked). The MCP examples' live tests send to the real data plane instead, and run only when `RUDDERSTACK_WRITE_KEY` and `RUDDERSTACK_DATA_PLANE_URL` are set (`openai-agents-mcp` also needs `OPENAI_API_KEY`); otherwise they are skipped with the missing names.

For a fast multi-agent field check, run `uv run python main.py` from `examples/deep_agents_dogfood`. It deterministically asserts agent/model errors, cache writes, MCP splitting, nesting, safe tool errors, measured durations, and validates emitted events against the v0.3 schema. Set `DOGFOOD_LIVE=1` with `ANTHROPIC_API_KEY` to drive the same callback integration through a real Deep Agents graph; without credentials, live mode exits with a clear skip message.
