# Lambda handler

Two AWS Lambda-style entry points using the OpenAI Responses API:

- `handler` calls `flush()` before returning from a synchronous invocation.
- `async_handler` awaits `aflush()` before returning from an asynchronous invocation.

Serverless runtimes may freeze the process as soon as a handler returns. Keep the flush at the invocation boundary so response and classification events are not left in background queues.

```bash
cp .env.example .env
uv run python main.py
```

For deployment, configure the variables from `.env.example` in the function environment and select `main.handler` or `main.async_handler` as the entry point. Real Lambda environments do not read `.env` files; configure those variables on the function.

Content capture is off by default. Set `RUDDERSTACK_CAPTURE_CONTENT=1` only after reviewing whether prompts and model responses can contain personal data, secrets, or other sensitive content.
