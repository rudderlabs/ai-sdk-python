# Chat app (FastAPI + Anthropic + RudderStack JavaScript SDK)

A small full-stack chat: a static page and a FastAPI backend that streams answers from Anthropic through a client wrapped with `wrap_anthropic`, with thumbs-up / thumbs-down feedback. The server's AI events share the browser's identity and session.

- The page loads the RudderStack JavaScript SDK (v3, from the CDN) with the write key and data plane URL from `/config`, and sends a demo user ID as the `x-user-id` header (a stand-in for your signed-in user).
- `AIContextMiddleware` (from `rudderstack.ai.middleware`) reads the browser SDK's cookies on every request, so the server's AI events carry the browser's `anonymousId` and `context.sessionId`: the same profile and session as the browser's events.
- `POST /api/chat` streams the answer and returns `x-interaction-id` / `x-conversation-id` headers; `interaction.bind()` keeps the interaction open until the stream ends.
- `POST /api/feedback` sends the thumbs-up / thumbs-down as `ai_user_action` with that interaction ID.
- The backend registers a price for `claude-haiku-4-5`, so answers carry `total_cost_usd`.
- A provider error (e.g. a 429) is shown in the chat and recorded as `response_status: error`; events are flushed on shutdown.

## Sources

Create a JavaScript source for the page and set its write key as `RUDDERSTACK_JS_WRITE_KEY`; the server uses your Python source (`RUDDERSTACK_WRITE_KEY`). The browser SDK rejects a server source's write key. `RUDDERSTACK_CONFIG_URL` (optional) is passed to the browser SDK as `configUrl`, for non-production control planes. If the browser SDK can't load, the chat still works; the server events then carry only the user ID.

## Run

```bash
cp .env.example .env    # ANTHROPIC_API_KEY, RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL; optionally RUDDERSTACK_JS_WRITE_KEY, RUDDERSTACK_CONFIG_URL, ANTHROPIC_MODEL, PORT
uv run python main.py   # http://localhost:3000, or set PORT
```

Optional modes, combinable:

```bash
RUDDERSTACK_CLASSIFY=1 uv run python main.py                 # intent classification
RUDDERSTACK_TRACING=1 uv run python main.py                  # OpenTelemetry spans joined to the AI events
RUDDERSTACK_TRACING=1 RUDDERSTACK_PRODUCT_EVENTS=1 RUDDERSTACK_WRAP_CLIENT=0 uv run python main.py
```

- `RUDDERSTACK_CLASSIFY=1` configures a `classifier` on the same Anthropic client and model, with a few demo intents and `intent_summary` on. The classifier's own model call is not tracked.
- `RUDDERSTACK_TRACING=1` calls `register_tracing(link_trace_id=True)` from `rudderstack.ai.tracing` (client and content capture from `configure()`) and instruments Anthropic with [`opentelemetry-instrumentation-anthropic`](https://pypi.org/project/opentelemetry-instrumentation-anthropic/). With `link_trace_id=True`, `ai_response_received.trace_id` is the spans' `trace_id`. Content capture is on here, so the spans keep prompt and completion attributes too.
- `RUDDERSTACK_PRODUCT_EVENTS=1` (with tracing) also builds the AI events from the spans (`register_tracing(product_events=True)`). Add `RUDDERSTACK_WRAP_CLIENT=0` to drop the wrapper, so `ai_response_received` comes from the spans alone; with the wrapper kept, each call is still counted once.

## Test without keys

```bash
uv run pytest tests/e2e/test_examples.py -m e2e -k chat_app
```

From the repository root: starts the app under uvicorn against the mock LLM server (`tests/mock_server.py`) and the mock data plane, sends the JavaScript SDK's `rl_anonymous_id` / `rl_session` cookies and `x-user-id`, posts two messages and one feedback, and checks every event against the conformance schema. Also covered: a rate-limited model (429), tracing (`RUDDERSTACK_TRACING=1`) and AI events from spans, with and without the wrapper. The tracing tests need `uv sync --all-packages`.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `page`, `identify` | Page load | Sent by the JavaScript SDK, not this package |
| `ai_user_prompt_created` | Each message | `prompt_text` |
| `ai_response_received` | Each streamed answer ends | `response_status: success`, `time_to_first_token_ms`, `latency_ms`, tokens, `total_cost_usd`, `response_text`; the second message reuses the first's `conversation_id` |
| `ai_user_action` | Feedback | `action_type: feedback_given`, `action_details: {feedback_type: thumbs, feedback_value: true/false}`, `interaction_id` = the `x-interaction-id` header |
| `ai_interaction_classified` | After each `ai_response_received`, with `RUDDERSTACK_CLASSIFY=1` | `intent`, `outcome`, `intent_summary`, `classifier_cost_usd` |
| `ai_otel_span` | One per message, with `RUDDERSTACK_TRACING=1` | `interaction_id` and `conversation_id` of the answer, `trace_id` = `ai_response_received.trace_id`, `context.wrapperLibrary.integration: tracing`, same `userId` / `anonymousId` |

All server events carry `userId: demo_user_1` and the browser's `anonymousId` and `context.sessionId`. On a provider error the answer has `response_status: error` and `error_type: rate_limit`.

Against the real API, with the mock data plane (skipped without `ANTHROPIC_API_KEY`; includes the tracing variant):

```bash
uv run pytest tests/e2e/test_examples.py -m live -k chat_app
```

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
