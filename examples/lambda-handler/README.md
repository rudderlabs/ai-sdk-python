# Lambda handler

Two AWS Lambda-style entry points on the OpenAI Responses API, with a classifier:

- `handler` calls `flush()` before returning from a synchronous invocation.
- `async_handler` awaits `aflush()` before returning from an asynchronous invocation.

A serverless runtime may freeze the process as soon as the handler returns. Flushing at the invocation boundary delivers `ai_user_prompt_created`, `ai_response_received` and `ai_interaction_classified` first. A failed provider call still delivers its `response_status: error` event before the exception propagates.

```bash
cp .env.example .env
uv run python main.py          # async_handler
uv run python main.py sync     # handler
```

To deploy, set the variables from `.env.example` on the function (Lambda does not read `.env`) and select `main.handler` or `main.async_handler` as the entry point.

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.

## Test without keys

- `uv run pytest tests/e2e/test_examples_runtime.py -m e2e -k lambda` (from the repository root) runs both entry points against `spec/fixtures/cassettes/examples/node-lambda-handler.json` (synthetic, written from the API reference, shared with the Node.js SDK) and checks that the answer and its classification reached the mock data plane before the process exited, every field against the cassette.
- `-m live` (nightly, when `OPENAI_API_KEY` is set) runs it against the real API through the recording proxy and checks the events against that recording.
