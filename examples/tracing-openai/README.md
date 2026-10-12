# OpenAI basic

Instruments the OpenAI client with the official [`opentelemetry-instrumentation-openai-v2`](https://pypi.org/project/opentelemetry-instrumentation-openai-v2/) and sends its GenAI spans to RudderStack with `register_tracing`. One plain and one streamed chat completion.

## Run

```bash
cp .env.example .env   # then fill in the real values
uv run main.py
```

## Events sent

| Event | Count | Notes |
| --- | --- | --- |
| `ai_otel_span` | 2 | one `chat <model>` client span per call, `gen_ai` summary with tokens; `anonymousId` is the trace id |

Prompt and completion text is not captured by the instrumentation unless `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` is set, and is stripped by the exporter unless `capture_content=True`.
