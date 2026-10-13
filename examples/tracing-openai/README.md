# Tracing: OpenAI

Instruments the OpenAI client with the official [`opentelemetry-instrumentation-openai-v2`](https://pypi.org/project/opentelemetry-instrumentation-openai-v2/) and sends its GenAI spans to RudderStack with `rudderstack.ai.tracing.register_tracing` (`rudderstack-ai[tracing]`). One plain and one streamed chat completion. Tracing only: no product events.

## Run

```bash
cp .env.example .env   # then fill in the real values
uv run main.py
```

Without keys, point it at the mock server (`tests/mock_server.py`, see [the examples README](../README.md#run-without-api-keys)); the mock answers `Mock answer: ...`.

## Events sent

| Event | Count | Notes |
| --- | --- | --- |
| `ai_otel_span` | 2 | one `chat <model>` client span per call, `gen_ai` summary with tokens; `anonymousId` is the trace id |

Prompt and completion text is not captured by the instrumentation unless `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` is set, and is stripped by the exporter unless content capture is on (`register_tracing(capture_content=True)` or `rudderstack.ai.configure(capture_content=True)`).
