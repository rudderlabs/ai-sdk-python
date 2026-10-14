# Integrations

What each integration tracks, and its edge cases. Setup snippets are in the [README](../README.md#choose-your-integration).

## OpenAI

Tracked: `chat.completions.create` / `parse` / `stream` (also under `beta.chat`), `responses.create` / `parse` / `stream`, `beta.responses.create`, their non-streamed `with_raw_response` forms; sync and async, streaming or not.

- Streamed chat calls report usage only when the response includes it. The wrapper asks for it (`stream_options.include_usage`) on api.openai.com and hides the extra chunk unless you asked for it. For a compatible endpoint that supports it, pass `stream_usage=True`; otherwise streamed calls there have no tokens or cost.
- The wrapper is a proxy: `isinstance(client, OpenAI)` is `False`. Pass `rudderstack.ai.unwrap(client)` to code that checks the class.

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

## LangChain and LangGraph

- Outside `ai_interaction`, the handler opens one interaction per root run (`invoke` / `stream`) with identity from `metadata` (`user_id`, `anonymous_id`, `conversation_id`, `interaction_id`, `feature`, `intent`, `trace_id`). Without `conversation_id`, LangGraph's `thread_id` is the conversation.
- With a checkpointer, each `invoke` is one turn; resuming an interrupted graph (`Command(resume=...)`) opens a new interaction without a prompt event.
- A wrapped OpenAI or Anthropic client called directly from a graph node cannot see the handler's interaction. Wrap the run in `ai_interaction` to join them (that also turns on classification, which handler-opened interactions skip).
- `usage_breakdown[].agent_name` comes from the `agent_name` / `lc_agent_name` metadata (LangChain agents and Deep Agents subagents set it), an `agent:<name>` tag, or the root graph/agent run name as a fallback ([multi-agent](../README.md#multi-agent)). Providers are reported with their OpenTelemetry names (`aws.bedrock`, `gcp.vertex_ai`, `azure.ai.openai`...).

## Claude Agent SDK

- **Resumed and continued sessions.** On `resume` / `continue_conversation`, on later turns of a `ClaudeSDKClient` and on later results of a streaming-input `query()`, the SDK reports usage and cost for the whole session so far. The SDK subtracts the previous result it saw in this process; across processes, store `usage_snapshot()` and pass it as the next turn's `usage_baseline`. Without either, a resumed turn counts its own tokens and prices them with your registered prices (no cost when none is registered).
- **One interaction per turn.** Outside `ai_interaction`, each result is its own answer, all in one conversation (a resumed session keeps the conversation its first query used). A turn no user message started (a background task notification) is `trigger: system` with no prompt event. These turns are classified only with `classify=True`.
- **`ClaudeSDKClient`**: `async for message in tracked_messages(client.receive_response()): ...`. For a single result you map yourself: `record_claude_result(result_message)`.
- Internal Claude CLI bookkeeping calls that appear only in `ResultMessage.model_usage` are excluded when the tracked message stream proves no assistant response and no subagent used that model. A standalone `record_claude_result()` has no stream to distinguish them, so it maps every reported row.
- `tracked_query` and `tracked_messages` take the interaction fields (`conversation_id`, `feature`, `account_id`, `classify`...) as keyword arguments.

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
