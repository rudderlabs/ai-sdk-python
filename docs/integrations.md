# Integrations

What each integration tracks, and its edge cases. Setup snippets are in the [README](../README.md#choose-your-integration).

## OpenAI

Tracked: `chat.completions.create` / `parse` / `stream` (also under `beta.chat`), `responses.create` / `parse` / `stream`, `beta.responses.create`, their non-streamed `with_raw_response` forms; sync and async, streaming or not.

- Streamed chat calls report usage only when the response includes it. The wrapper asks for it (`stream_options.include_usage`) on every host, including Azure, Groq, OpenRouter, Ollama and vLLM, and hides the extra chunk unless you asked for it. A request the host rejects with HTTP 400 or 422 that names the option or carries no error code is sent once more without it; only a rejection naming it stops the wrapper adding it for that base URL, shared with `with_options()` copies. Coded rejections (a content filter, a prompt too long) are never resent. `stream_usage=True` always adds the option without fallback; `False` never adds it.
- Responses with only tool calls use `finish_reason: tool_calls`; `max_output_tokens` maps to `length`; refusals use `refusal`. A last answer cut off at the output-token limit (`length`, also when `chat.completions.parse()` raises on it) is `response_status: incomplete`, a filtered one (`content_filter`) is `error`; both keep their billed usage and cost.
- `service_tier` from the response (`default` is `standard`, `priority` is `fast`, `scale` is `other`), and Responses hosted tools billed per call (`web_search_call`, `file_search_call`, `code_interpreter_call`, `image_generation_call`) as `server_tool_call_count`.
- Non-streamed `responses.create(background=True)` calls are queued but not tracked because polling/retrieval is not intercepted; streamed background responses are tracked normally.
- The wrapper is a proxy: `isinstance(client, OpenAI)` is `False`. Pass `rudderstack.ai.unwrap(client)` to code that checks the class.
- OpenRouter, LiteLLM proxy and other OpenAI-compatible gateways (`provider="openrouter"` / `"litellm"`): the gateway's own cost wins over a registered price: `usage.cost` (OpenRouter, a LiteLLM proxy's streamed usage), then the proxy's `x-litellm-response-cost` header (`str(float)`, scientific notation too). A blank or invalid value falls back to the registered price. A LiteLLM proxy rewrites the body's `model` to the alias you asked for: the `x-litellm-model-name` header names the deployment that served it, and becomes `model`. A router's call with a vendor-prefixed model (`openai/gpt-4o`) is reported under that vendor (`openai`), with the full name in `model`; `requested_model` is added when a router or fallback served another model (not for a dated version of the same one). OpenRouter's final streamed chunk (usage plus one empty choice repeating `finish_reason`) is counted once.

## LiteLLM

Tracked: `litellm.completion` and `litellm.acompletion` after `instrument_litellm()`, sync and async, streamed or not. Frameworks that call LiteLLM (CrewAI, DSPy, smolagents) are covered too. The Node.js SDK has no LiteLLM SDK: it tracks a LiteLLM proxy through `wrapOpenAI`.

- One call per `completion`: with `fallbacks=`, LiteLLM calls `litellm.acompletion` again for each attempt, and those attempts are not reported on their own. The call is reported from the model that answered, with `requested_model` naming the one asked for.
- Provider: LiteLLM's `custom_llm_provider` through the shared alias table (`gemini` -> `gcp.gemini`, `vertex_ai` -> `gcp.vertex_ai`, `bedrock` -> `aws.bedrock`), else the vendor prefix of the routed model (`anthropic/...` -> `anthropic`).
- Cost: `_hidden_params["response_cost"]` (LiteLLM's price, or the provider's own cost, e.g. OpenRouter's), then a registered price. Streams have no `response_cost`: `usage.cost` when the provider sends one, else a registered price.
- Tokens: `prompt_tokens` includes cache reads (`prompt_tokens_details.cached_tokens`) and writes (`cache_creation_input_tokens`), as the spec wants. Streams report usage only with `stream_options.include_usage`: it is added when you set no `stream_options`, and the extra usage-only chunk is hidden from you.
- Behind a LiteLLM proxy, the proxy's `x-litellm-model-name` header (`_hidden_params["additional_headers"]`) names the served deployment.
- `instrument_litellm()` is idempotent; `uninstrument_litellm()` restores the original functions unless your code replaced them since. Tested with LiteLLM 1.103.1 and 1.88.6; the `litellm` extra allows `>=1.88.6,<2`, the first release without the open LiteLLM security advisories.
- LiteLLM 1.83.1 and later require `openai<3`, so the `litellm` extra cannot be installed alongside `openai` 3 or later. That constraint is LiteLLM's: install it with `openai` 2, or track a LiteLLM proxy through `wrap_openai` instead.

## Anthropic

Tracked: `messages.create` (including `stream=True`), `messages.parse`, the `messages.stream()` helper, the same under `beta.messages`, and every model call of `beta.messages.tool_runner()`; sync and async.

`input_tokens` includes cache reads and writes, so totals mean the same for every provider; cache reads are also in `cached_input_tokens`. One-hour cache writes (`cache_creation.ephemeral_1h_input_tokens`) are `cache_write_1h_tokens`. `usage.service_tier` is `service_tier` (Priority Tier, committed capacity, is `other`; fast mode, `usage.speed: fast`, is `fast`), and `usage.server_tool_use` counts (`web_search_requests` is `web_search`) are `server_tool_call_count`.

## Google Gen AI (Gemini and Vertex AI)

Tracks `models.generate_content`, `models.generate_content_stream` and the `send_message` / `send_message_stream` of chats from `chats.create`, sync and async (`client.aio`), including parallel function calls and automatic function calling. Provider is `google` for the Gemini API and `google.vertex` for a Vertex AI client (`vertexai=True`); pass `provider=` to override it. The two are priced separately: register a price for each provider you call. A `google` price also prices LangChain's `gcp.gemini`, and a `google.vertex` price `gcp.vertex_ai`.

- Tokens: input is `prompt_token_count` (which already includes `cached_content_token_count`) plus `tool_use_prompt_token_count`; output is `candidates_token_count` plus `thoughts_token_count`, and `thoughts_token_count` is also `reasoning_tokens`. So input + output equals Google's `total_token_count`, and thinking tokens are priced once, at the output rate. `cached_content_token_count` is `cached_input_tokens`. Without `thoughts_token_count` there is no `reasoning_tokens`.
- Streamed `usage_metadata` is a running total: the last value wins, never a sum.
- Tool calls come from the response's `function_call` parts: Gemini reports `finish_reason` `STOP` for them too. `finish_reason` uses the shared values: `STOP` is `stop`, or `tool_calls` when the response calls a function; `MAX_TOKENS` is `length`; `SAFETY`, `RECITATION`, `BLOCKLIST`, `PROHIBITED_CONTENT`, `SPII` and the image safety reasons are `content_filter`, and so is a blocked prompt (`prompt_feedback.block_reason`, a successful call with no candidates). Other values pass through as Google sends them.
- Automatic function calling (Python functions in `config.tools`) makes one request per round. Each counts in `llm_call_count` and its function calls in `tool_call_count`. Without streaming, Google returns only the last request's usage, so the call is reported with that usage and left unpriced; a stream reports every request's usage.
- A function response tells its outcome by Google's convention: an `error` key is a failed tool call. The Gemini API sends no function call `id`, so a response can only be tied to its call (for `tool_breakdown` errors) when the model sent one.
- Errors map by HTTP status: 429 `RESOURCE_EXHAUSTED` is `rate_limit`, 400 `INVALID_ARGUMENT` is `invalid_request`, 401 and 403 `PERMISSION_DENIED` are `auth_error`.
- `embed_content` and every other method pass through untracked: AI events v0.3 has no embedding event.

OpenAI-compatible clients such as LiteLLM use `wrap_openai(...)`; their reasoning usage is read from the OpenAI-compatible token detail fields.

## Amazon Bedrock (Converse)

Tracked: `converse` and `converse_stream` of a boto3 `bedrock-runtime` client, for every model Converse supports. Other methods pass through. For Anthropic's own `AnthropicBedrock` client, use `wrap_anthropic(..., provider="aws.bedrock")` instead.

- Events carry `provider: aws.bedrock`, the request's `modelId` as the model (an inference profile ID stays as sent; see [Cloud model IDs and pricing](../README.md#cloud-model-ids-and-pricing)), and the AWS request ID (`ResponseMetadata.RequestId`) as `response_id`.
- Usage: Bedrock's `inputTokens` excludes the prompt cache, so `input_tokens` is `inputTokens + cacheReadInputTokens + cacheWriteInputTokens`, with cache reads also in `cached_input_tokens`. Streams take usage from the `metadata` event.
- `stopReason` becomes `finish_reason`: `end_turn` and `stop_sequence` are `stop`, `tool_use` is `tool_calls`, `max_tokens` is `length`, `guardrail_intervened` and `content_filtered` are `content_filter`; other values pass through. As for every integration, a last answer with `length` is `incomplete` and one with `content_filter` is `error`.
- Tools: every `toolUse` block counts as a tool call (streamed input is assembled per content block); `toolResult` blocks you send back feed `tool_breakdown` and declared tool events (`status: "error"` counts as an error).
- Errors: botocore's `ClientError` maps by its error code and HTTP status (`ThrottlingException` is `rate_limit`, `ValidationException` is `invalid_request`, `AccessDeniedException` is `auth_error`, `ModelTimeoutException` is `timeout`). A `converse_stream` that fails while you read it (botocore raises `EventStreamError`) or that ends without `messageStop` records a failed call. An interaction the wrapper opened for the call ends with it; your own `ai_interaction` stays open, so you can retry inside the same answer.
- Breaking out of the stream loop or calling `response["stream"].close()` records the call as `cancelled`, with its partial tokens left unpriced.
- The wrapper is a proxy over the boto3 client; `client.unwrapped` returns the original.
- The Node.js SDK tracks the same calls through the v3 client's `send()` (cancelled by an `AbortSignal`); the events are the same.

## LangChain and LangGraph

- Outside `ai_interaction`, the handler opens one interaction per root run (`invoke` / `stream`) with identity from `metadata` (`user_id`, `anonymous_id`, `conversation_id`, `interaction_id`, `feature`, `intent`, `trace_id`). Without `conversation_id`, LangGraph's `thread_id` is the conversation.
- With a checkpointer, each `invoke` is one turn; resuming an interrupted graph (`Command(resume=...)`) opens a new interaction without a prompt event.
- A graph that stops at `interrupt()` ends its answer with `response_status: paused` and `pause_reason: human_input` (inside `ai_interaction` too, unless a later call answers it), so nothing is left open while it waits, even across processes. To report the resume as the same turn, pass the same `interaction_id` in the metadata of both runs, for example one derived from the `thread_id`; `Send` branches and subgraphs stay in that interaction. See [examples/langgraph-checkpoint](../examples/langgraph-checkpoint).
- A wrapped OpenAI or Anthropic client called directly from a graph node cannot see the handler's interaction. Wrap the run in `ai_interaction` to join them (that also turns on classification, which handler-opened interactions skip).
- `usage_breakdown[].agent_name` comes from the `agent_name` / `lc_agent_name` metadata (LangChain agents and Deep Agents subagents set it), an `agent:<name>` tag, or the root graph/agent run name as a fallback ([multi-agent](../README.md#multi-agent)). Providers are reported with their OpenTelemetry names (`aws.bedrock`, `gcp.vertex_ai`, `azure.ai.openai`...).
- Batched generations are aggregated into one model call. Cancelled streams keep the usage LangChain emitted so far, summed over its merged chunks, but remain unpriced; retriever child model runs stay attached to their root interaction.

## Claude Agent SDK

- **Resumed and continued sessions.** On `resume` / `continue_conversation`, on later turns of a `ClaudeSDKClient` and on later results of a streaming-input `query()`, the SDK reports usage and cost for the whole session so far. The SDK subtracts the previous result it saw in this process; across processes, store `usage_snapshot()` and pass it as the next turn's `usage_baseline`. Without either, a resumed turn counts its own tokens and prices them with your registered prices (no cost when none is registered).
- **One interaction per turn.** Outside `ai_interaction`, each result is its own answer, all in one conversation (a resumed session keeps the conversation its first query used). With streaming input, every yielded user message starts its turn with that message's text and timestamp. A turn no user message started (a background task notification) is `trigger: system` with no prompt event. These turns are classified only with `classify=True`.
- **`ClaudeSDKClient`**: `async for message in tracked_messages(client.receive_response()): ...`. For a single result you map yourself: `record_claude_result(result_message)`.
- Internal Claude CLI bookkeeping calls that appear only in `ResultMessage.model_usage` are excluded when the tracked message stream proves no assistant response and no subagent used that model. A standalone `record_claude_result()` has no stream to distinguish them, so it maps every reported row.
- `tracked_query` and `tracked_messages` take the interaction fields (`conversation_id`, `feature`, `account_id`, `classify`...) as keyword arguments.
- **Statuses.** `error_max_turns` and `error_max_budget_usd` are `response_status: incomplete` with `error_type` `max_turns` / `max_budget_usd`. A result with a deferred tool (a `PreToolUse` hook returned `defer`: `deferred_tool_use`, `terminal_reason: tool_deferred` from claude-agent-sdk 0.2.126) is `paused` with `pause_reason: deferred_tool`.
- The main loop's `result.usage` adds `service_tier`, one-hour cache writes and `server_tool_use` counts to the main model's call.

## OpenAI Agents SDK

- A run that stops for tool approval (`RunResult.interruptions`) ends as `paused` with `pause_reason: approval`; resume it with the same `interaction_id`. `MaxTurnsExceeded` is `incomplete` with `error_type: max_turns`; a guardrail tripwire is `error` with `guardrail_trip`.
- Hosted tools billed per call (web search, file search...) are `server_tool_call_count`.
- **MCP `_meta`.** Pass `tool_meta_resolver=rudderstack_mcp_tool_meta()` to an `MCPServerStdio` / `MCPServerStreamableHttp` / `MCPServerSse`: each `tools/call` made inside a tracked run carries `com.rudderstack/interaction_id` (and a W3C `traceparent` when an OpenTelemetry span is active), so an MCP server instrumented with the spec joins its `mcp_tool_called` events to this answer. Your own resolver goes in as its argument; its keys win.

## Outbound MCP calls elsewhere

The other integrations don't issue MCP `tools/call` requests themselves: provider-hosted MCP connectors (Anthropic `mcp_servers`, OpenAI Responses `mcp` tools) call the server from the provider, and the Claude Agent SDK's CLI calls it from its own process, so there is no hook to add `_meta`. Their MCP tool calls are still counted, with `mcp_server` in `tool_breakdown`. If your code calls an MCP client directly, add `{"com.rudderstack/interaction_id": current_interaction().id}` to the request's `_meta`.

## Node-only Vercel AI SDK

The Vercel AI SDK integration exists only in `@rudderstack/ai`, because the upstream AI SDK is JavaScript-only. Its fallback attempts, tools kept on a mid-stream error, and AI SDK v5/v6/v7 usage shapes are tested in the Node.js SDK only, outside the shared fixture; Python applications use the provider integrations above.

## Streaming from a route handler

```python
from collections.abc import AsyncIterator

from fastapi.responses import StreamingResponse


@app.post("/chat")
async def chat(body: ChatRequest) -> StreamingResponse:
    with ai_interaction(user_id=body.user_id, conversation_id=body.chat_id) as interaction:

        async def tokens() -> AsyncIterator[str]:
            stream = await client.chat.completions.create(
                model="gpt-4.1-mini", messages=body.messages, stream=True
            )
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        body_stream = interaction.bind(tokens())
    return StreamingResponse(body_stream, headers={"x-interaction-id": interaction.id})
```

`bind()` works with sync and async generators, so Django's `StreamingHttpResponse` and Flask's `Response(stream_with_context(...))` take the bound generator the same way. The interaction ends when the stream ends; a client that disconnects ends it as `cancelled`. A bound stream that is never consumed never sends its answer.
