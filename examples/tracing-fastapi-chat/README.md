# Tracing: FastAPI chat

Tracing only, with `rudderstack-ai[tracing]`. A `POST /chat` endpoint backed by the async OpenAI client. FastAPI and OpenAI are both instrumented; only the LLM span is exported (HTTP spans are not AI spans), and it keeps the HTTP span as its parent. The endpoint puts `user.id` and `session.id` in OpenTelemetry baggage, and `BaggageSpanProcessor` copies them onto every span, so events are attributed to the calling user. The FastAPI lifespan flushes on shutdown.

## Run

```bash
cp .env.example .env    # OPENAI_API_KEY, RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL; optionally OPENAI_BASE_URL, OPENAI_MODEL (default gpt-5-mini)
uv run uvicorn app:app --port 8000
```

```bash
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"message": "What is the capital of France?", "user_id": "u-1", "session_id": "s-1"}'
```

For spans joined to product events through `ai_context` / `ai_interaction` instead of baggage, see [`chat-app`](../chat-app) with `RUDDERSTACK_TRACING=1`.

## Test without keys

```bash
uv run pytest tests/e2e/test_tracing_examples.py -m e2e -k fastapi
```

From the repository root: starts the app under uvicorn against the mock LLM server (`tests/mock_server.py`, reply `Mock answer: ...`) and the mock data plane, posts one message as `user-1` / `session-1`, then stops it with SIGINT so the lifespan flushes. The event must match `spec/ai-otel-span-v0.1.schema.json`, carry valid OTLP/JSON and contain no prompt text. Needs `uv sync --locked --all-packages --all-extras --no-extra litellm --no-extra all --no-extra crewai`.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_otel_span` | One per request | `span_name: chat <model>`, `gen_ai.request_model` (default `gpt-5-mini`), `parent_span_id` = the HTTP server span, `userId` = `user_id`, `anonymousId` = `session_id`, `context.wrapperLibrary.integration: tracing` |

Against the real API, with the mock data plane (skipped without `OPENAI_API_KEY`):

```bash
uv run pytest tests/e2e/test_tracing_examples.py -m live -k fastapi
```

Prompt and completion text is stripped by the exporter unless content capture is on.
