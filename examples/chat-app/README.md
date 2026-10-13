# Chat app (FastAPI + Anthropic + RudderStack JavaScript SDK)

A small full-stack chat: a static page and a FastAPI backend that streams answers from Anthropic through a client wrapped with `wrap_anthropic`.

- The page loads the RudderStack JavaScript SDK (v3, from the CDN) with the write key and data plane URL from `/config`, and sends a demo user ID as the `x-user-id` header (a stand-in for your signed-in user).
- `AIContextMiddleware` (from `rudderstack.ai.middleware`) reads the browser SDK's cookies on every request, so the server's AI events carry the browser's `anonymousId` and `context.sessionId`: the same profile and session as the browser's events.
- `POST /api/chat` streams the answer and returns `x-interaction-id` / `x-conversation-id` headers; `interaction.bind()` keeps the interaction open until the stream ends.
- `POST /api/feedback` sends 👍 / 👎 as `ai_user_action` with that interaction ID.
- The backend registers a price for `claude-haiku-4-5`, so answers carry `total_cost_usd`.
- Content capture is on in this example, so prompt and answer text are sent (it is off by default in the library).
- A provider error (e.g. a 429) is shown in the chat and recorded as `response_status: error`; events are flushed on shutdown.

## Sources

Create a JavaScript source for the page and set its write key as `RUDDERSTACK_JS_WRITE_KEY`; the server uses your Python source (`RUDDERSTACK_WRITE_KEY`). The browser SDK rejects a server source's write key. `RUDDERSTACK_CONFIG_URL` (optional) is passed to the browser SDK as `configUrl`, for non-production control planes. If the browser SDK can't load, the chat still works; the server events then carry only the user ID.

## Run

```bash
cp .env.example .env   # then fill in the real values
uv run main.py         # http://localhost:3000, or set PORT
```

## Events sent

| Action | Events |
| --- | --- |
| Page load | `page` and `identify` from the JavaScript SDK |
| Each message | `ai_user_prompt_created` (`prompt_text`), `ai_response_received` (tokens, latency, `time_to_first_token_ms`, `response_text`) |
| 👍 / 👎 | `ai_user_action` (`feedback_given`, `feedback_value: true/false`) |

All server events carry `userId: demo_user_1` and the browser's `anonymousId` and `context.sessionId`.

## Intent classification (optional)

With `RUDDERSTACK_CLASSIFY=1`, the backend also configures a `classifier` on the same Anthropic client and model, with a few demo intents and `intent_summary` on. Each answer then adds one `ai_interaction_classified` (`intent`, `outcome`, `intent_summary`, `classifier_cost_usd`), sent after `ai_response_received`; the classifier's own model call is not tracked.

```bash
RUDDERSTACK_CLASSIFY=1 uv run main.py
```

## Tracing (optional)

With `RUDDERSTACK_TRACING=1`, the backend also calls `register_tracing()` from `rudderstack.ai.tracing` (client and content capture from `configure()`) and instruments Anthropic with [`opentelemetry-instrumentation-anthropic`](https://pypi.org/project/opentelemetry-instrumentation-anthropic/). Each message then adds one `ai_otel_span` event, joined to the AI events:

- the span carries the answer's `interaction_id` and `conversation_id`, and the same `userId` / `anonymousId`;
- `ai_response_received.trace_id` equals the span's `trace_id`.

```bash
RUDDERSTACK_TRACING=1 uv run main.py
```

Content capture is on here, so the spans keep prompt and completion attributes too.

`RUDDERSTACK_PRODUCT_EVENTS=1` (with tracing) also builds the AI events from the spans (`register_tracing(product_events=True)`). Add `RUDDERSTACK_WRAP_CLIENT=0` to drop the wrapper, so `ai_response_received` comes from the spans alone; with the wrapper kept, each call is still counted once.

```bash
RUDDERSTACK_TRACING=1 RUDDERSTACK_PRODUCT_EVENTS=1 RUDDERSTACK_WRAP_CLIENT=0 uv run main.py
```
