# Integrations

What each integration tracks, and its edge cases. Setup snippets are in the [README](../README.md#choose-your-integration).

## OpenAI

Tracked: `chat.completions.create` / `parse` / `stream` (also under `beta.chat`), `responses.create` / `parse` / `stream`, `beta.responses.create`, their non-streamed `with_raw_response` forms; sync and async, streaming or not.

- Streamed chat calls report usage only when the response includes it. The wrapper asks for it (`stream_options.include_usage`) on every host, including Azure, Groq, OpenRouter, Ollama and vLLM, and hides the extra chunk unless you asked for it. A request the host rejects with HTTP 400 or 422 that names the option or carries no error code is sent once more without it; only a rejection naming it stops the wrapper adding it for that base URL, shared with `with_options()` copies. Coded rejections (a content filter, a prompt too long) are never resent. `stream_usage=True` always adds the option without fallback; `False` never adds it.
- Responses with only tool calls use `finish_reason: tool_calls`; `max_output_tokens` maps to `length`; refusals use `refusal`. Structured-output truncation and provider filtering preserve billed usage while surfacing the answer outcome.
- Non-streamed `responses.create(background=True)` calls are queued but not tracked because polling/retrieval is not intercepted; streamed background responses are tracked normally.
- The wrapper is a proxy: `isinstance(client, OpenAI)` is `False`. Pass `rudderstack.ai.unwrap(client)` to code that checks the class.
- OpenRouter `usage.cost` and LiteLLM proxy `x-litellm-response-cost` take precedence over registered pricing. Header cost is available on non-streamed `with_raw_response` calls; streamed proxy calls need a terminal usage/cost chunk.

## LiteLLM

Tracked: the module-level `completion` and `acompletion` functions after `instrument_litellm()`, including sync/async streams and recursive fallbacks.

- LiteLLM 1.81.16 usage maps `prompt_tokens_details.cached_tokens` to cache reads and `cache_creation_input_tokens` (or the provider-normalized detail) to cache writes.
- `_hidden_params.response_cost` takes precedence over registered pricing. The returned response's model/provider describe the served route; `requested_model` is included when fallback or routing changed it.
- Recursive provider attempts are owned by one outer public completion, preventing the failed fallback attempt and outer orchestration from being counted twice.
- `instrument_litellm()` is idempotent per module object. `uninstrument_litellm()` is a safe no-op when absent, restores exact originals, and leaves later user monkeypatches untouched.

## Anthropic

Tracked: `messages.create` (including `stream=True`), `messages.parse`, the `messages.stream()` helper, the same under `beta.messages`, and every model call of `beta.messages.tool_runner()`; sync and async.

`input_tokens` includes cache reads and writes, so totals mean the same for every provider; cache reads are also in `cached_input_tokens`.

## Google Gen AI (Gemini and Vertex AI)

Tracks `models.generate_content`, `models.generate_content_stream` and the `send_message` / `send_message_stream` of chats from `chats.create`, sync and async (`client.aio`), including parallel function calls and automatic function calling. Provider is `google` for the Gemini API and `google.vertex` for a Vertex AI client (`vertexai=True`); pass `provider=` to override it. A price registered for either label applies to both, one for the call's own provider first.

- Tokens: input is `prompt_token_count` (which already includes `cached_content_token_count`) plus `tool_use_prompt_token_count`; output is `candidates_token_count` plus `thoughts_token_count`, and `thoughts_token_count` is also `reasoning_tokens`. So input + output equals Google's `total_token_count`, and thinking tokens are priced once, at the output rate. `cached_content_token_count` is `cached_input_tokens`. Without `thoughts_token_count` there is no `reasoning_tokens`.
- Streamed `usage_metadata` is a running total: the last value wins, never a sum.
- Tool calls come from the response's `function_call` parts: Gemini reports `finish_reason` `STOP` for them too. `finish_reason` uses the shared values: `STOP` is `stop`, or `tool_calls` when the response calls a function; `MAX_TOKENS` is `length`; `SAFETY`, `RECITATION`, `BLOCKLIST`, `PROHIBITED_CONTENT`, `SPII` and the image safety reasons are `content_filter`, and so is a blocked prompt (`prompt_feedback.block_reason`, a successful call with no candidates). Other values pass through as Google sends them.
- Automatic function calling (Python functions in `config.tools`) makes one request per round. Each counts in `llm_call_count` and its function calls in `tool_call_count`. Without streaming, Google returns only the last request's usage, so the call is reported with that usage and left unpriced; a stream reports every request's usage.
- A function response tells its outcome by Google's convention: an `error` key is a failed tool call. The Gemini API sends no function call `id`, so a response can only be tied to its call (for `tool_breakdown` errors) when the model sent one.
- Errors map by HTTP status: 429 `RESOURCE_EXHAUSTED` is `rate_limit`, 400 `INVALID_ARGUMENT` is `invalid_request`, 401 and 403 `PERMISSION_DENIED` are `auth_error`.
- `embed_content` and every other method pass through untracked: AI events v0.2 has no embedding event.

OpenAI-compatible clients such as LiteLLM use `wrap_openai(...)`; their reasoning usage is read from the OpenAI-compatible token detail fields.

## Amazon Bedrock (Converse)

Tracked: `converse` and `converse_stream` of a boto3 `bedrock-runtime` client, for every model Converse supports. Other methods pass through. For Anthropic's own `AnthropicBedrock` client, use `wrap_anthropic(..., provider="aws.bedrock")` instead.

- Events carry `provider: aws.bedrock`, the request's `modelId` as the model (an inference profile ID stays as sent; see [Cloud model IDs and pricing](../README.md#cloud-model-ids-and-pricing)), and the AWS request ID (`ResponseMetadata.RequestId`) as `response_id`.
- Usage: Bedrock's `inputTokens` excludes the prompt cache, so `input_tokens` is `inputTokens + cacheReadInputTokens + cacheWriteInputTokens`, with cache reads also in `cached_input_tokens`. Streams take usage from the `metadata` event.
- `stopReason` becomes `finish_reason`: `end_turn` and `stop_sequence` are `stop`, `tool_use` is `tool_calls`, `max_tokens` is `length`, `guardrail_intervened` and `content_filtered` are `content_filter`; other values pass through.
- Tools: every `toolUse` block counts as a tool call (streamed input is assembled per content block); `toolResult` blocks you send back feed `tool_breakdown` and declared tool events (`status: "error"` counts as an error).
- Errors: botocore's `ClientError` maps by its error code and HTTP status (`ThrottlingException` is `rate_limit`, `ValidationException` is `invalid_request`, `AccessDeniedException` is `auth_error`, `ModelTimeoutException` is `timeout`). A `converse_stream` that fails while you read it (botocore raises `EventStreamError`) or that ends without `messageStop` records a failed call. An interaction the wrapper opened for the call ends with it; your own `ai_interaction` stays open, so you can retry inside the same answer.
- Breaking out of the stream loop or calling `response["stream"].close()` records the call as `cancelled`, with its partial tokens left unpriced.
- The wrapper is a proxy over the boto3 client; `client.unwrapped` returns the original.
- The Node.js SDK tracks the same calls through the v3 client's `send()` (cancelled by an `AbortSignal`); the events are the same.

## LangChain and LangGraph

- Outside `ai_interaction`, the handler opens one interaction per root run (`invoke` / `stream`) with identity from `metadata` (`user_id`, `anonymous_id`, `conversation_id`, `interaction_id`, `feature`, `intent`, `trace_id`). Without `conversation_id`, LangGraph's `thread_id` is the conversation.
- With a checkpointer, each `invoke` is one turn; resuming an interrupted graph (`Command(resume=...)`) opens a new interaction without a prompt event.
- A wrapped OpenAI or Anthropic client called directly from a graph node cannot see the handler's interaction. Wrap the run in `ai_interaction` to join them (that also turns on classification, which handler-opened interactions skip).
- `usage_breakdown[].agent_name` comes from the `agent_name` / `lc_agent_name` metadata (LangChain agents and Deep Agents subagents set it), an `agent:<name>` tag, or the root graph/agent run name as a fallback ([multi-agent](../README.md#multi-agent)). Providers are reported with their OpenTelemetry names (`aws.bedrock`, `gcp.vertex_ai`, `azure.ai.openai`...).
- Batched generations are aggregated into one model call. Cancelled streams keep the usage LangChain emitted so far, summed over its merged chunks, but remain unpriced; retriever child model runs stay attached to their root interaction.

## Claude Agent SDK

- **Resumed and continued sessions.** On `resume` / `continue_conversation`, on later turns of a `ClaudeSDKClient` and on later results of a streaming-input `query()`, the SDK reports usage and cost for the whole session so far. The SDK subtracts the previous result it saw in this process; across processes, store `usage_snapshot()` and pass it as the next turn's `usage_baseline`. Without either, a resumed turn counts its own tokens and prices them with your registered prices (no cost when none is registered).
- **One interaction per turn.** Outside `ai_interaction`, each result is its own answer, all in one conversation (a resumed session keeps the conversation its first query used). With streaming input, every yielded user message starts its turn with that message's text and timestamp. A turn no user message started (a background task notification) is `trigger: system` with no prompt event. These turns are classified only with `classify=True`.
- **`ClaudeSDKClient`**: `async for message in tracked_messages(client.receive_response()): ...`. For a single result you map yourself: `record_claude_result(result_message)`.
- Internal Claude CLI bookkeeping calls that appear only in `ResultMessage.model_usage` are excluded when the tracked message stream proves no assistant response and no subagent used that model. A standalone `record_claude_result()` has no stream to distinguish them, so it maps every reported row.
- `tracked_query` and `tracked_messages` take the interaction fields (`conversation_id`, `feature`, `account_id`, `classify`...) as keyword arguments.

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
