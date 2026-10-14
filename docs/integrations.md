# Integrations

What each integration tracks, and its edge cases. Setup snippets are in the [README](../README.md#choose-your-integration).

## OpenAI

Tracked: `chat.completions.create` / `parse` / `stream` (also under `beta.chat`), `responses.create` / `parse` / `stream`, `beta.responses.create`, their non-streamed `with_raw_response` forms; sync and async, streaming or not.

- Streamed chat calls report usage only when the response includes it. The wrapper asks for it (`stream_options.include_usage`) on api.openai.com and hides the extra chunk unless you asked for it. For a compatible endpoint that supports it, pass `stream_usage=True`; otherwise streamed calls there have no tokens or cost.
- The wrapper is a proxy: `isinstance(client, OpenAI)` is `False`. Pass `rudderstack.ai.unwrap(client)` to code that checks the class.

## Anthropic

Tracked: `messages.create` (including `stream=True`), `messages.parse`, the `messages.stream()` helper, the same under `beta.messages`, and every model call of `beta.messages.tool_runner()`; sync and async.

`input_tokens` includes cache reads and writes, so totals mean the same for every provider; cache reads are also in `cached_input_tokens`.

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
