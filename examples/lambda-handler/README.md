# Lambda handler

Two AWS Lambda-style entry points on the OpenAI Responses API, with a custom classifier. A serverless runtime may freeze the process as soon as the handler returns, so each flushes at the invocation boundary: `handler` calls `flush()` before returning from a synchronous invocation, `async_handler` awaits `aflush()`. A failed provider call still delivers its `response_status: error` event before the exception propagates.

## Run

```bash
cp .env.example .env    # RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL, OPENAI_API_KEY; optionally OPENAI_MODEL
uv run python main.py          # async_handler
uv run python main.py sync     # handler
```

To deploy, set the variables from `.env.example` on the function (Lambda does not read `.env`) and select `main.handler` or `main.async_handler` as the entry point.

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_runtime.py -m e2e -k lambda_handler
```

From the repository root: runs both entry points against `spec/fixtures/cassettes/examples/node-lambda-handler.json` (synthetic, written from the API reference, shared with the Node.js SDK) and checks that the answer and its classification reached the mock data plane before the process exited, every field against the cassette. A second test makes the provider return 401 and checks the error event is flushed.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Before the model call | `userId: user_42` (no `anonymousId`); `prompt_text` |
| `ai_response_received` | Before the handler returns | `primary_provider: openai`, `primary_model`, tokens as the API reported; `response_text`; on a provider failure `response_status: error`, `error_type: auth_error` (401) |
| `ai_interaction_classified` | After the answer, before the handler returns (successful answers only) | `intent: support`, `outcome: resolved`, `classifier: custom` |

All three are delivered before the process exits.

Against the real API (async handler), through the recording proxy, with the events checked against that recording (skipped without `OPENAI_API_KEY`):

```bash
uv run pytest tests/e2e/test_examples_runtime.py -m live -k lambda_handler
```

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
