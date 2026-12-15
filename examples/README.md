# Examples

These runnable apps use `rudderstack-ai` from this checkout.
Each README describes its integration, settings, tests and limits.

## Index

| Example | Shows |
| --- | --- |
| [`openai-quickstart`](openai-quickstart/README.md) | plain and streamed answers, feedback |
| [`openai-responses`](openai-responses/README.md) | Responses API with a reasoning model: a streamed function call, `previous_response_id`, reasoning tokens, an `incomplete` answer |
| [`azure-openai`](azure-openai/README.md) | `AzureOpenAI`: a deployment, streamed usage, the base model Azure reports |
| [`openrouter-quickstart`](openrouter-quickstart/README.md) | a streamed answer through OpenRouter: its `usage.cost`, the served model's vendor |
| [`litellm-quickstart`](litellm-quickstart/README.md) | the LiteLLM SDK with `fallbacks=`: one call from the model that answered, `requested_model` |
| [`litellm-proxy`](litellm-proxy/README.md) | a LiteLLM proxy model group that fails over: one call from the served deployment (`x-litellm-model-name`), the proxy's cost, `requested_model` |
| [`anthropic-quickstart`](anthropic-quickstart/README.md) | a tool loop as one answer, `messages.stream()` |
| [`anthropic-thinking-cache`](anthropic-thinking-cache/README.md) | extended thinking (reasoning tokens) and a one-hour prompt cache: a write, then a read, priced at their own rates |
| [`anthropic-cloud`](anthropic-cloud/README.md) | `AnthropicBedrock` and `AnthropicVertex`: `aws.bedrock` / `gcp.vertex_ai`, one price for their model IDs |
| [`provider-retries`](provider-retries/README.md) | the Anthropic client retrying a 429: one call, priced once; an error once the retries are used up |
| [`google-genai-quickstart`](google-genai-quickstart/README.md) | Gemini function calling and streaming as one answer, provider `gcp.gemini` |
| [`bedrock-converse-tools-streaming`](bedrock-converse-tools-streaming/README.md) | Bedrock Converse tool use followed by a streamed answer |
| [`langchain-agent`](langchain-agent/README.md) | a LangChain agent run as one answer (Anthropic or OpenAI) |
| [`langgraph-checkpoint`](langgraph-checkpoint/README.md) | subgraph + `Send` fan-out, SQLite `interrupt()` and resume in a new process |
| [`deep-agents`](deep-agents/README.md) | Deep Agents across providers: a Claude `support` agent delegates through `task` to a Gemini `researcher` and a Claude `billing` subagent; per-agent usage and cost, `parent_tool` |
| [`deep_agents_dogfood`](deep_agents_dogfood/README.md) | a fast multi-agent field check against an in-memory client (agent rows, cache writes, MCP name splitting, `parent_tool`, safe tool errors); `DOGFOOD_LIVE=1` runs it through a real Deep Agents graph on Claude |
| [`openai-agents`](openai-agents/README.md) | a triage agent hands off to one of two specialists with tools; session as conversation; Responses or Chat Completions |
| [`claude-agent-sdk-quickstart`](claude-agent-sdk-quickstart/README.md) | SDK-reported cost; a tool on a real local MCP server over stdio or Streamable HTTP, reported with `mcp_server` |
| [`claude-agent-sdk-subagents`](claude-agent-sdk-subagents/README.md) | the main agent delegates to a declared subagent: its calls, MCP tool and `parent_tool: Agent` |
| [`cookieless-bot`](cookieless-bot/README.md) | Slack-style and cron handlers with explicit identity and conversation IDs |
| [`record-call`](record-call/README.md) | manual instrumentation of a provider no wrapper covers (Cohere over plain HTTP): tokens, finish reason, a registered price; an unpriced failed call |
| [`streaming-failures`](streaming-failures/README.md) | a streamed answer the user aborts and one the provider fails: tokens and parallel tool calls seen so far are kept, unpriced |
| [`scores-evaluator`](scores-evaluator/README.md) | a code check and an LLM judge score every successful answer, a human review comes later: three `ai_interaction_scored` events |
| [`cost-estimation`](cost-estimation/README.md) | `total_cost_usd` from your prices, the same estimate in code and a what-if on another model |
| [`background-agent`](background-agent/README.md) | a scheduled job with a nested sub-task: no user identity, `account_id` / `on_behalf_of`, parent chaining, flush on exit |
| [`approval-loop`](approval-loop/README.md) | A task that pauses twice for approval and resumes from saved JSON; optional `ai_task_started` |
| [`lambda-handler`](lambda-handler/README.md) | synchronous and asynchronous Lambda handlers that preserve response and classification events before the runtime freezes |
| [`mcp-server`](mcp-server/README.md) | an MCP server over stdio and Streamable HTTP, on 2025-11-25 and 2026-07-28: clients seen, tool calls, an elicitation, a resource, a prompt, a declared tool event, `submit_feedback` |
| [`mcp-server-lowlevel`](mcp-server-lowlevel/README.md) | a low-level `mcp.server.lowlevel.Server` over stdio and Streamable HTTP, both eras: a tool call, a protocol error, a resource, a prompt |
| [`mcp-server-fastmcp-v1`](mcp-server-fastmcp-v1/README.md) | an `mcp` 1.x `FastMCP` server over stdio and Streamable HTTP (2025-11-25), with the same events as `mcp-server` |
| [`openai-agents-mcp`](openai-agents-mcp/README.md) | an agent calling `mcp-server` over stdio: each `mcp_tool_called` carries its answer's `interaction_id` and `trace_id` |
| [`chat-app`](chat-app/README.md) | full-stack chat: `AIContextMiddleware` reads the browser SDK's cookies (`anonymousId`, `context.sessionId`), streaming with `bind()`, thumbs feedback; with `RUDDERSTACK_TRACING=1`, OpenTelemetry spans joined to the answers by `trace_id` and `interaction_id` |
| [`django-middleware`](django-middleware/README.md) | a Django view: identity (`anonymousId`, `context.sessionId`, fallback `userId`) from the browser SDK's cookies |
| [`flask-middleware`](flask-middleware/README.md) | a Flask route: identity (`anonymousId`, `context.sessionId`, fallback `userId`) from the browser SDK's cookies |
| [`tracing-openai`](tracing-openai/README.md) | tracing only: plain and streamed chat completions as `ai_otel_span` events |
| [`tracing-langchain-openinference`](tracing-langchain-openinference/README.md) | tracing only: a chain as one trace, `user.id` / `session.id` via `using_attributes` |
| [`tracing-fastapi-chat`](tracing-fastapi-chat/README.md) | tracing only: per-request identity via baggage, HTTP spans filtered out, flush on shutdown |

## Setup

Use [uv](https://docs.astral.sh/uv/).
From the repository root, install the workspace as [CI](../.github/workflows/ci.yml) and [CONTRIBUTING.md](../CONTRIBUTING.md#setup) do:

```bash
uv sync --locked --all-packages --all-extras --no-extra litellm --no-extra all --no-extra crewai
```

The examples are [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/) members.
LiteLLM quickstart and FastMCP 1.x use separate environments.
Their READMEs give the installation commands.

Change to an example folder.
Copy its credentials template and fill in real values:

```bash
cp .env.example .env
```

Set `RUDDERSTACK_WRITE_KEY` and `RUDDERSTACK_DATA_PLANE_URL` for your source.
Set the provider credentials listed in that example's README.
The `.env` file is gitignored.
Deep Agents dogfood needs no credentials for its default run.

Run the example from its folder:

```bash
uv run main.py
```

The example README lists any different commands.
Optional model and endpoint overrides are listed there too.

The library ships [default list prices](../docs/events.md#cost). Many examples register rates in USD per million tokens to override them. A reported cost wins over either estimate.

Content capture is off by default in the library.
Most product-event examples enable it, so events include prompt and answer text.
Cost estimation and the tracing-only examples leave it off.
Review captured content for PII before enabling it in production.
The tracing-only examples take identity from span attributes such as `user.id` and `session.id`.
Product-event scripts use placeholder identities.
Pass your application's real identity values in production.

## Tests

Run test commands from the repository root.
Each example README gives its exact test selection.
The mock end-to-end tests need no provider keys.
They run the apps as subprocesses against [`tests/mock_server.py`](../tests/mock_server.py).
The server implements OpenAI, Anthropic, Bedrock and Google Gen AI APIs.
It also implements a RudderStack data plane.
Events must match the [AI event schema](../spec/ai-events-v0.4.schema.json).
Recorded examples also check each event field against their [cassettes](../spec/fixtures/cassettes/).
The cassettes are shared with the Node.js SDK.
Most provider examples also check a failed request from the mock.

Run all mock examples:

```bash
uv run pytest -m e2e
```

[CI](../.github/workflows/ci.yml) also posts OTLP payloads to an OpenTelemetry Collector:

```bash
uv run --no-sync pytest -m "e2e or otlp_receiver" -v -rs
```

Set `OTLP_RECEIVER_URL` to enable that receiver check.
Tracing events must match the [span schema](../spec/ai-otel-span-v0.1.schema.json).
Their OTLP/JSON must parse strictly.
Tracing-only tests check that prompt text is absent.

Export the provider keys to run live tests.
Tests skip when the required keys are missing.
Live tests use the real provider API and the mock data plane.
Recorded live tests check events against the new recording.
MCP live tests use your real data plane instead.
They also require `RUDDERSTACK_WRITE_KEY` and `RUDDERSTACK_DATA_PLANE_URL`.
[Live CI](../.github/workflows/examples-live.yml) runs:

```bash
uv run --no-sync pytest -m live -v -rs
```

For the same suite locally:

```bash
uv run pytest -m live
```

## Run without API keys

Start the mock server from the repository root:

```bash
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
