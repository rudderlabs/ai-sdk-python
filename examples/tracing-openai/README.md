# Tracing: OpenAI

Instruments the OpenAI client with the official [`opentelemetry-instrumentation-openai-v2`](https://pypi.org/project/opentelemetry-instrumentation-openai-v2/) and sends its GenAI spans to RudderStack with `rudderstack.ai.tracing.register_tracing` (`rudderstack-ai[tracing]`). One plain and one streamed chat completion. Tracing only: no product events.

## Run

```bash
cp .env.example .env    # OPENAI_API_KEY, RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL; optionally OPENAI_BASE_URL, OPENAI_MODEL (default gpt-5-mini)
uv run python main.py
```

## Test without keys

```bash
uv run pytest tests/e2e/test_tracing_examples.py -m e2e -k openai
```

From the repository root: runs the script against the mock LLM server (`tests/mock_server.py`, which answers `Mock answer: ...`) and the mock data plane. Each event must match `spec/ai-otel-span-v0.1.schema.json`, carry valid OTLP/JSON and contain no prompt text; with `OTLP_RECEIVER_URL` set, each `otlp` payload is also posted to that OpenTelemetry Collector. Needs `uv sync --locked --all-packages --all-extras --no-extra litellm --no-extra all --no-extra crewai`.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_otel_span` | One per chat completion (2) | `span_name: chat <model>`, `gen_ai.provider_name: openai`, `gen_ai.operation_name: chat`, `gen_ai.input_tokens` / `output_tokens` > 0, `anonymousId` = `trace_id`, `context.wrapperLibrary.integration: tracing`, `otlp` |

Against the real API, with the mock data plane (skipped without `OPENAI_API_KEY`):

```bash
uv run pytest tests/e2e/test_tracing_examples.py -m live -k openai
```

Prompt and completion text is not captured by the instrumentation unless `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` is set, and is stripped by the exporter unless content capture is on (`register_tracing(capture_content=True)` or `rudderstack.ai.configure(capture_content=True)`).
