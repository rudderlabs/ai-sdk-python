# Integrations

What each integration tracks, and its edge cases. Setup snippets are in the [README](../README.md#choose-your-integration).

## OpenAI

`wrap_openai(client, *, analytics=None, provider="openai", stream_usage=None)`. Tracked: `chat.completions.create` / `parse` / `stream` (also under `beta.chat`), `responses.create` / `parse` / `stream`, `beta.responses.create`, and the non-streamed `with_raw_response` forms of `chat.completions` and `responses` `create` / `parse`; sync and async, streaming or not, and copies made with `with_options()` / `copy()`. Not tracked: `with_streaming_response`, a streamed `with_raw_response` call, and a non-streamed `responses.create(background=True)` (only queued; polling is not intercepted). Extra: `openai>=2.0.0,<4`.

- `provider` is the label as you pass it: an `AzureOpenAI` client is not detected, so pass `provider="azure.ai.openai"`; likewise `"openrouter"`, `"litellm"`, `"vllm"`...
- Streamed chat calls report usage only when the response includes it. The wrapper asks for it (`stream_options.include_usage`) on every host, including Azure, Groq, OpenRouter, Ollama and vLLM, and hides the extra chunk unless you asked for it. A request the host rejects with HTTP 400 or 422 that names the option or carries no error code is sent once more without it; only a rejection naming it stops the wrapper adding it for that base URL, shared with `with_options()` / `copy()` copies. Coded rejections (a content filter, a prompt too long) are never resent. `stream_usage=True` always adds the option without fallback; `False` never adds it. Without usage, a streamed call has no tokens and no cost.
- `finish_reason` uses Chat Completions' terms on both APIs: a Responses output with only tool calls is `tool_calls`, `incomplete` at `max_output_tokens` is `length`, a refusal (`message.refusal`, a Responses `refusal` part) is `refusal`; a streamed Chat Completions refusal keeps the wire's `stop`. A last answer cut off at `length` (also when `chat.completions.parse()` raises on it) is `response_status: incomplete`, a filtered one (`content_filter`) is `error`; both keep their billed usage and cost. A refusal stays `success`. A `failed` Responses object is a failed call; `cancelled` is a cancelled call, unpriced. A Responses stream that ends without its terminal event is a failed call (`api_error`) with the tokens seen so far, unpriced.
- Tokens: `cached_tokens` is `cached_input_tokens`; `reasoning_tokens` (Chat `completion_tokens_details`, Responses `output_tokens_details`) is `reasoning_tokens`.
- `service_tier` from the response (`default`, `auto` and `standard_only` are `standard`, `priority` is `fast`, `batch` and `flex` as sent, anything else `other`), and Responses hosted tools billed per call (`web_search_call`, `file_search_call`, `code_interpreter_call`, `image_generation_call`) as `server_tool_call_count`.
- Tools: function, custom and hosted calls count (with `n > 1`, from every choice). OpenAI tool results carry no error flag, so `tool_breakdown` has no `error_count` for OpenAI. Responses `mcp` tool calls carry their `server_label` as `mcp_server`, but get no RudderStack `_meta`: OpenAI's servers make them.
- The wrapper is a proxy and never modifies the client: `isinstance(client, OpenAI)` is `False`. Pass `rudderstack.ai.unwrap(client)` (or `client.unwrapped`) to code that checks the class.
- Gateways: a gateway's own cost wins over a registered price: `usage.cost` (OpenRouter, a LiteLLM proxy's streamed usage), then the LiteLLM proxy's `x-litellm-response-cost` header (`str(float)`, scientific notation too). A blank or invalid value falls back to the registered price. A LiteLLM proxy rewrites the body's `model` to the alias you asked for: the `x-litellm-model-name` header names the deployment that served it, and becomes `model`. With `provider="openrouter"` or `"litellm"`, a call with a vendor-prefixed model (`openai/gpt-4o`) is reported under that vendor (`openai`), with the full name in `model`; `requested_model` is added when a router or fallback served another model (not for a dated version of the same one). OpenRouter's final streamed chunk (usage plus one empty choice repeating `finish_reason`) is counted once.

## LiteLLM

`instrument_litellm(module=None, *, analytics=None)` replaces `completion` and `acompletion` on the `litellm` module (a monkeypatch, unlike the other integrations' proxies); sync and async, streamed or not. Frameworks that call `litellm.completion` / `acompletion` (CrewAI, DSPy, smolagents) are covered too; a `from litellm import completion` bound before `instrument_litellm()` is not. Other functions (`responses`, `text_completion`, `embedding`) pass through untracked. The Node.js SDK has no LiteLLM SDK: it tracks a LiteLLM proxy through `wrapOpenAI`.

- One call per `completion`: with `fallbacks=`, LiteLLM calls `litellm.acompletion` again for each attempt, and those attempts are not reported on their own. The call is reported from the model that answered, with `requested_model` naming the one asked for.
- Provider: LiteLLM's `custom_llm_provider` through the shared alias table (`gemini` -> `gcp.gemini`, `vertex_ai` -> `gcp.vertex_ai`, `bedrock` -> `aws.bedrock`), else the vendor prefix of the routed model (`anthropic/...` -> `anthropic`).
- Cost: `_hidden_params["response_cost"]` (LiteLLM's price, or the provider's own cost, e.g. OpenRouter's), then `usage.cost`, then a registered price. Streams have no `response_cost`: `usage.cost` when the provider sends one, else a registered price.
- Tokens: `prompt_tokens` includes cache reads (`prompt_tokens_details.cached_tokens`, also `cached_input_tokens`) and writes (`cache_creation_input_tokens`, also `cache_write_tokens`), as the spec wants; `completion_tokens_details.reasoning_tokens` is `reasoning_tokens`. Streams report usage only with `stream_options.include_usage`: it is added when you pass no `stream_options`, and the extra usage-only chunk is hidden from you.
- Behind a LiteLLM proxy, the proxy's model-name header (`_hidden_params["additional_headers"]["llm_provider-x-litellm-model-name"]`) names the served deployment.
- Tool calls as in the OpenAI integration: the response's (or streamed) `tool_calls` with names and arguments (for `tool_breakdown` and declared tool events), and their results from the `tool` messages of the next request (no error flag, so the outcome stays unknown). Not recorded: `service_tier` and server tool calls.
- `instrument_litellm()` is idempotent; `uninstrument_litellm()` restores the original functions unless your code replaced them since. The `litellm` extra allows `>=1.88.6,<2` (1.88.6 is the first release without the open LiteLLM security advisories); tested with 1.103.1 and 1.88.6.
- LiteLLM 1.83.1 and later require `openai<3`, so the `litellm` extra cannot be installed alongside `openai` 3 or later. That constraint is LiteLLM's: install it with `openai` 2, or track a LiteLLM proxy through `wrap_openai` instead.

## Anthropic

`wrap_anthropic(client, *, analytics=None, provider="anthropic")`. Tracked: `messages.create` (including `stream=True`), `messages.parse`, the `messages.stream()` helper, the same under `beta.messages`, and every model call of `beta.messages.tool_runner()`; sync and async, and `with_options()` / `copy()` copies. `with_raw_response` is not tracked. `AnthropicBedrock` and `AnthropicVertex` are not detected: pass `provider="aws.bedrock"` or `"gcp.vertex_ai"`. Extra: `anthropic>=1.0.0,<2`.

- `finish_reason` is Anthropic's `stop_reason` as sent (`end_turn`, `tool_use`, `max_tokens`, `refusal`...). A last answer at `max_tokens` is `incomplete` with `error_type: length`; `refusal` stays `success`. A stream that ends without `message_stop` is a failed call (`api_error`) with the tokens seen so far, unpriced.
- `input_tokens` includes cache reads and writes, so totals mean the same for every provider; cache reads are also `cached_input_tokens`, writes `cache_write_tokens`, and one-hour writes (`cache_creation.ephemeral_1h_input_tokens`) `cache_write_1h_tokens`. `usage.output_tokens_details.thinking_tokens`, when reported, is `reasoning_tokens`.
- `usage.service_tier` is `service_tier` (Priority Tier is `other` for provider `anthropic`, `fast` for others; fast mode, `usage.speed: fast`, is `fast`), and `usage.server_tool_use` counts (`web_search_requests` is `web_search`) are `server_tool_call_count`.
- Tool calls are the `tool_use`, `server_tool_use` and `mcp_tool_use` blocks; `mcp_tool_use` carries its `server_name` as `mcp_server`. A tool's error comes from the `tool_result` block (`is_error`) a later request in the same interaction sends back: run the whole tool loop inside one `ai_interaction`.

## Google Gen AI (Gemini and Vertex AI)

`wrap_google_genai(client, *, analytics=None, provider=None)`. Tracks `models.generate_content`, `models.generate_content_stream` and the `send_message` / `send_message_stream` of chats from `chats.create`, sync and async (`client.aio`), including parallel function calls and automatic function calling. Provider is `gcp.gemini` for the Gemini API and `gcp.vertex_ai` for a Vertex AI client (`vertexai=True`), as in every other integration; `provider=` overrides it, used as given. The two are priced separately: register a price for each provider you call. A price registered for `google` still prices `gcp.gemini`, and one for `google.vertex` `gcp.vertex_ai` (a price for the exact provider wins). `model` is the response's `model_version`, else the requested model. Extra: `google-genai>=2.0.0,<3`.

- Tokens: input is `prompt_token_count` (which already includes `cached_content_token_count`) plus `tool_use_prompt_token_count`; output is `candidates_token_count` plus `thoughts_token_count`, and `thoughts_token_count` is also `reasoning_tokens`. So input + output equals Google's `total_token_count`, and thinking tokens are priced once, at the output rate. `cached_content_token_count` is `cached_input_tokens`. Without `thoughts_token_count` there is no `reasoning_tokens`.
- Streamed `usage_metadata` is a running total: the last value wins, never a sum.
- Tool calls come from the response's `function_call` parts: Gemini reports `finish_reason` `STOP` for them too. `finish_reason` uses the shared values: `STOP` is `stop`, or `tool_calls` when the response calls a function; `MAX_TOKENS` is `length`; `SAFETY`, `RECITATION`, `BLOCKLIST`, `PROHIBITED_CONTENT`, `SPII` and the image safety reasons are `content_filter`, and so is a blocked prompt (`prompt_feedback.block_reason`, a successful call with no candidates). Other values pass through as Google sends them.
- Automatic function calling (Python functions in `config.tools`) makes one request per round. Each counts in `llm_call_count` and its function calls in `tool_call_count`. Without streaming, Google returns only the last request's usage, so the call is reported with that usage and left unpriced. A stream reports every request's usage, except on google-genai versions that do not stream the function-calling rounds: those are recovered from the history without usage, and the call is left unpriced.
- Each `executable_code` part (Gemini's hosted code execution) is a `code_execution` tool call. Vertex AI's streamed function-call arguments (`partial_args`) are joined into one call.
- A function response tells its outcome by Google's convention: an `error` key is a failed tool call (an `output` key is its result). The Gemini API sends no function call `id`, so a response can only be tied to its call (for `tool_breakdown` errors) when the model sent one.
- Errors map by HTTP status: 429 `RESOURCE_EXHAUSTED` is `rate_limit`, 400 `INVALID_ARGUMENT` and 422 are `invalid_request`, 401 and 403 `PERMISSION_DENIED` are `auth_error`, 408 and 504 are `timeout`.
- `embed_content` and every other method pass through untracked: AI events v0.4 has no embedding event.

## Amazon Bedrock (Converse)

`wrap_bedrock(client, *, analytics=None)`; the provider is always `aws.bedrock`. Tracked: `converse` and `converse_stream` of a boto3 `bedrock-runtime` client, for every model Converse supports. Other methods pass through. For Anthropic's own `AnthropicBedrock` client, use `wrap_anthropic(..., provider="aws.bedrock")` instead. Extra: `boto3` / `botocore` `>=1.37.24,<2`.

- Events carry the request's `modelId` as the model (an inference profile ID stays as sent; see [Cloud model IDs and pricing](../README.md#cloud-model-ids-and-pricing)), and the AWS request ID (`ResponseMetadata.RequestId`) as `response_id`.
- Usage: Bedrock's `inputTokens` excludes the prompt cache, so `input_tokens` is `inputTokens + cacheReadInputTokens + cacheWriteInputTokens`, with cache reads also in `cached_input_tokens` and writes in `cache_write_tokens`. Streams take usage from the `metadata` event.
- `stopReason` becomes `finish_reason`: `end_turn` and `stop_sequence` are `stop`, `tool_use` is `tool_calls`, `max_tokens` is `length`, `guardrail_intervened` and `content_filtered` are `content_filter`; other values pass through. As for every integration, a last answer with `length` is `incomplete` and one with `content_filter` is `error`.
- Tools: every `toolUse` block counts as a tool call (streamed input is assembled per content block); `toolResult` blocks you send back feed `tool_breakdown` and declared tool events (`status: "error"` counts as an error).
- Errors: botocore's `ClientError` maps by its error code and HTTP status (`ThrottlingException` is `rate_limit`, `ValidationException` is `invalid_request`, `AccessDeniedException` is `auth_error`, `ModelTimeoutException` is `timeout`). A `converse_stream` that fails while you read it (botocore raises `EventStreamError`) or that ends without `messageStop` records a failed call. An interaction the wrapper opened for the call ends with it; your own `ai_interaction` stays open, so you can retry inside the same answer.
- Breaking out of the stream loop or calling `response["stream"].close()` records the call as `cancelled`, with its partial tokens left unpriced.
- The wrapper is a proxy over the boto3 client; `client.unwrapped` (or `rudderstack.ai.unwrap(client)`) returns the original.
- The Node.js SDK tracks the same calls through the v3 client's `send()` (cancelled by an `AbortSignal`); the events are the same.

## LangChain and LangGraph

`RudderStackCallbackHandler(*, analytics=None, emit_prompt=True, trigger="user", agent_name=None)`: `emit_prompt` sends `ai_user_prompt_created` for interactions the handler opens, `trigger` is theirs (`"system"` for background agents), `agent_name` is the default `agent_name`. Pass it in the run's `config`, not to a model's constructor: a handler that sees only model runs makes each model call its own answer, and logs a warning once. Extra: `langchain-core>=1.2.0,<2`.

- Outside `ai_interaction`, the handler opens one interaction per root run (`invoke` / `stream`) with identity from `metadata` (`user_id`, `anonymous_id`, `conversation_id`, `interaction_id`, `feature`, `intent`, `trace_id`). Without `conversation_id`, LangGraph's `thread_id` is the conversation.
- With a checkpointer, each `invoke` is one turn; resuming an interrupted graph (`Command(resume=...)`) opens a new interaction without a prompt event.
- A graph that stops at `interrupt()` ends its answer with `response_status: paused` and `pause_reason: human_input` (inside `ai_interaction` too, unless a later call answers it), so nothing is left open while it waits, even across processes. To report the resume as the same turn, pass the same `interaction_id` in the metadata of both runs, for example one derived from the `thread_id`; `Send` branches and subgraphs stay in that interaction. See [examples/langgraph-checkpoint](../examples/langgraph-checkpoint).
- A wrapped OpenAI or Anthropic client called directly from a graph node cannot see the handler's interaction. Wrap the run in `ai_interaction` to join them (that also allows classification when a classifier is configured; handler-opened interactions are never classified).
- `usage_breakdown[].agent_name` comes from the `agent_name` / `lc_agent_name` metadata (LangChain agents and Deep Agents subagents set it), an `agent:<name>` tag, the parent run's agent, the handler's `agent_name`, or the root graph/agent run name as a fallback ([multi-agent](../README.md#multi-agent)). Providers (`ls_provider`) are reported with their OpenTelemetry names (`aws.bedrock`, `gcp.vertex_ai`, `gcp.gemini`, `azure.ai.openai`...).
- Batched generations are aggregated into one model call. A stream the consumer stops or a cancelled run is a cancelled call that keeps the usage LangChain emitted so far (summed over its merged chunks), unpriced; an interaction the handler opened that no callback touches for 10 minutes is ended as `cancelled`. Retriever child model runs stay attached to their root interaction.
- Tools: a `ToolMessage` with `status="error"` is a failed tool call; `parent_tool` comes from `parent_tool` / `parent_tool_name` metadata or the enclosing tool run (a Deep Agents `task`). A failure a wrapped client already recorded is not counted twice.
- Gemini models whose output tokens leave out thinking get the gap to `total_tokens` added back as output and `reasoning_tokens`. A streamed `ChatOpenAI` call has no `response_id` (langchain-openai replaces it with a run ID).
- `finish_reason` is the provider's as LangChain passes it (`finish_reason` or `stop_reason` in the response metadata, else the generation info's `finish_reason` / `finishReason`). A Gemini model's (`gcp.gemini`, `gcp.vertex_ai`) reasons are mapped as for [Google Gen AI](#google-gen-ai-gemini-and-vertex-ai): `STOP` `stop`, `MAX_TOKENS` `length` (an `incomplete` answer), the safety and other blocked reasons `content_filter` (an `error`).
- Outbound MCP calls (`langchain-mcp-adapters`) get no `_meta`: the handler sees callbacks, not the MCP client's requests.

## Claude Agent SDK

Exports: `tracked_query(*, prompt, options=None, transport=None, analytics=None, usage_baseline=None, **interaction)` (a drop-in for `query()`), `tracked_messages(messages, *, analytics=None, prompt_text=None, usage_baseline=None, resumed=False, **interaction)` for your own message stream, `record_claude_result(result, interaction=None, *, calls_by_model=None, primary_model=None, usage_baseline=None, end=True, **interaction)` for a single `ResultMessage`, and `usage_snapshot(result)`. The interaction fields (`user_id`, `conversation_id`, `feature`, `classify`...) go in as keyword arguments. Extra: `claude-agent-sdk>=0.2.82,<0.3`.

- **Resumed and continued sessions.** On `resume` / `continue_conversation`, on later turns of a `ClaudeSDKClient` and on later results of a streaming-input `query()`, the Claude Agent SDK reports usage and cost for the whole session so far. This package subtracts the previous result it saw for that session in this process; across processes, store `usage_snapshot()` and pass it as the next turn's `usage_baseline`. Without either, a resumed turn counts its own tokens (the main loop's from the result's per-turn usage, subagents' from their messages) and prices them with your registered prices (no SDK cost).
- **One interaction per turn.** Outside `ai_interaction`, each result is its own answer, and the turns of one stream share a conversation. `tracked_query` with `options.resume` uses `conversation_id`, else the context's, else the conversation this process already used for that session, else the session ID. With streaming input, every yielded user message starts its turn with its timestamp (and its text when the content is a string). With `tracked_query`, a turn no user message started (a background task notification) is `trigger: system` with no prompt event; `tracked_messages` keeps such turns `user`. These turns are classified only with `classify=True`.
- **`ClaudeSDKClient`**: `async for message in tracked_messages(client.receive_response()): ...`.
- **Models and tokens.** Each `model_usage` row is one model's call, adding up to the SDK's totals. Internal Claude CLI bookkeeping calls that appear only in `model_usage` are excluded when the tracked message stream proves no assistant response and no subagent used that model; a standalone `record_claude_result()` has no stream to tell them apart, so it maps every row. `thinkingTokens` in `model_usage`, when the CLI reports it, is `reasoning_tokens` (not on the resumed-without-baseline path).
- **Subagents.** A subagent's calls and tools are attributed to the `subagent_type` of the `Task` / `Agent` call that launched it (else the message's own `subagent_type`), and its tools carry that call's name as `parent_tool`. MCP tool names (`mcp__<server>__<tool>`) give `mcp_server`.
- **Statuses.** `error_max_turns` and `error_max_budget_usd` are `response_status: incomplete` with `error_type` `max_turns` / `max_budget_usd`; `stop_reason: max_tokens` is `incomplete` with `length`. Other `error_<x>` subtypes are `error` with `error_type` `<x>` (`during_execution`, `max_structured_output_retries`); a stream that ends without a result is `no_result`; an aborted run (`terminal_reason: aborted...`) or a consumer that stops reading is `cancelled`. A deferred tool (a `PreToolUse` hook returned `defer`: `deferred_tool_use`, or `terminal_reason: tool_deferred`) is `paused` with `pause_reason: deferred_tool`. claude-agent-sdk before 0.2.126 drops `terminal_reason`, so an aborted run is a success there.
- The main loop's `result.usage` adds `service_tier` (`speed: fast` is `fast`), one-hour cache writes and `server_tool_use` counts to the main model's call; subagent calls do not get them.
- Outbound MCP calls get no `_meta`: the CLI process makes them and the SDK has no hook to add it.

## OpenAI Agents SDK

`tracked_run(agent, input, *, tracking=None, **run_kwargs)` runs `Runner.run` (`tracked_run_sync`: `Runner.run_sync`; `tracked_run_streamed`: `Runner.run_streamed`) and reports the whole run, across handoffs, as one interaction; inside `ai_interaction` (or with `tracking["interaction"]`) it reports into that one instead. `run_kwargs` go to the Runner unchanged and your `hooks` still run. `tracking` takes the interaction fields plus `analytics` and `provider` (label for every call, default `openai`); `prompt_text` defaults to a string `input`, `classify` to `False`. If tracking cannot start, the run goes untracked with a warning. Also exported: `register_openai_agents_tracing()` (idempotent; returns the process-wide `RudderStackAgentsTraceProcessor`), `RudderStackRunHooks`, `rudderstack_mcp_tool_meta`. Extra: `openai-agents>=0.8.4,<0.25`.

- **Model calls:** each model response is one call, attributed to the agent that made it, with the agent's configured model name, input, output, reasoning and cached tokens and the response ID; a response `wrap_openai` already recorded is counted once and gains the agent name. `finish_reason` follows the Responses status: `stop` when completed, `length` for an `incomplete` item (unless it names another reason, such as `content_filter`); a `failed` response is a failed call (`api_error`).
- **Token limit:** a Responses run cut off at the output-token limit (the Agents SDK raises `ModelBehaviorError`) is `incomplete` with `error_type: length`, and its last call keeps its usage with `finish_reason: length`. The response is read from the raising frame, best effort, when one model call is in flight.
- **Failed responses before 0.22.0:** in a non-streamed run, openai-agents before 0.22.0 returns a failed or incomplete Responses response without raising and without its status, so the call is reported as a success, unpriced, though it keeps its usage. Streamed runs and later versions raise, and the call fails with its usage.
- **Chat Completions limit:** the Python Agents SDK drops a Chat Completions `finish_reason` (a completion cut off at the token limit is a `success` with `finish_reason: stop`) and reports a missing reasoning count as `0`.
- **Tools:** function tools, hosted tools (`web_search`) and handoffs (`transfer_to_<agent>`) are tool calls. A local function tool also reports its duration and outcome; the default failure output ("An error occurred while running the tool.") counts as a failure. A tool from an agent's `mcp_servers` carries that server's name, as the Agents SDK reports it on the tool's function span (`mcp_data.server`), as `mcp_server` in `tool_breakdown`; with Agents SDK tracing off it has none. Hosted tools billed per call (web search, file search...) are `server_tool_call_count`.
- **Agents used as tools:** the nested run's model calls are recorded from Agents SDK trace spans (on by default; `RunConfig(tracing_disabled=True)` or `OPENAI_AGENTS_DISABLE_TRACING` leave only the top-level calls). The nested run's own tools are not tracked. If you replace processors with `set_trace_processors`, include `register_openai_agents_tracing()`'s.
- **Statuses:** a run that stops for tool approval (`RunResult.interruptions`) ends as `paused` with `pause_reason: approval`; resume it with the same `interaction_id`. `MaxTurnsExceeded` is `incomplete` with `error_type: max_turns`; a guardrail tripwire (input, output or tool) is `error` with `guardrail_trip`. A provider error fails the call in flight and the run; calls before it keep their usage.
- **Conversation:** `tracking["conversation_id"]`, then the Runner's `conversation_id`, then the session's ID, then a generated ID.
- **Streaming:** the interaction ends when `stream_events()` finishes or fails, or when you stop consuming it or call `cancel()` (`cancelled`).
- **MCP `_meta`.** Pass `tool_meta_resolver=rudderstack_mcp_tool_meta()` to an `MCPServerStdio` / `MCPServerStreamableHttp` / `MCPServerSse`: each `tools/call` made inside a tracked run carries `com.rudderstack/interaction_id`, the run's `trace_id` as `com.rudderstack/trace_id` when it has one (set by you or linked from spans), and the active span's W3C `traceparent` only when a `link_trace_id=True` span processor linked that `trace_id` and the span is in that trace (without a `trace_id`, neither is sent; [details](mcp.md#joining-the-calling-agent)), so an MCP server instrumented with the spec joins its `mcp_tool_called` events to this answer. Your own resolver (sync or async) goes in as its argument; its keys win. Hosted MCP tools get no `_meta`: OpenAI's servers make those calls.

## Outbound MCP calls elsewhere

Only the OpenAI Agents SDK integration adds `_meta`. Elsewhere the MCP call is made by the provider (Anthropic `mcp_servers`, OpenAI Responses `mcp` tools), the Claude CLI or an MCP client the integration cannot see; those calls are still counted, with `mcp_server` in `tool_breakdown`. If your code calls an MCP client directly, add `{"com.rudderstack/interaction_id": current_interaction().id}` to the request's `_meta`.

## Vercel AI SDK

Node.js only (`@rudderstack/ai`): the AI SDK is JavaScript-only. Python applications use the provider integrations above.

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
