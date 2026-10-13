# Tracing: FastAPI chat

Tracing only, with `rudderstack-ai[tracing]`. A `POST /chat` endpoint backed by the async OpenAI client. FastAPI and OpenAI are both instrumented; only the LLM span is exported (HTTP spans are not AI spans), and it keeps the HTTP span as its parent. The endpoint puts `user.id` and `session.id` in OpenTelemetry baggage, and `BaggageSpanProcessor` copies them onto every span, so events are attributed to the calling user. The FastAPI lifespan flushes on shutdown.

## Run

```bash
cp .env.example .env   # then fill in the real values
uv run uvicorn app:app --port 8000
```

```bash
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"message": "What is the capital of France?", "user_id": "u-1", "session_id": "s-1"}'
```

Without keys, point it at the mock server (`tests/mock_server.py`, see [the examples README](../README.md#run-without-api-keys)); the reply is then `Mock answer: ...`. For spans joined to product events through `ai_context` / `ai_interaction` instead of baggage, see [`chat-app`](../chat-app) with `RUDDERSTACK_TRACING=1`.

## Events sent

| Event | Count | Notes |
| --- | --- | --- |
| `ai_otel_span` | 1 per request | `chat <model>` span, `userId: u-1`, `anonymousId: s-1`, `parent_span_id` = the HTTP server span |
