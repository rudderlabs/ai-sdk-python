# Tracing: LangChain + OpenInference

Instruments LangChain with [OpenInference](https://github.com/Arize-ai/openinference) and sends its spans to RudderStack with `rudderstack.ai.tracing.register_tracing` (`rudderstack-ai[tracing]`). A prompt | model | parser chain becomes one trace; `using_attributes(user_id=..., session_id=...)` puts `user.id` and `session.id` on every span, which the exporter maps to `userId` and `anonymousId`.

## Run

```bash
cp .env.example .env    # OPENAI_API_KEY, RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL; optionally OPENAI_BASE_URL, OPENAI_MODEL (default gpt-5-mini)
uv run python main.py
```

## Test without keys

```bash
uv run pytest tests/e2e/test_tracing_examples.py -m e2e -k langchain
```

From the repository root: runs the chain against the mock LLM server (`tests/mock_server.py`) and the mock data plane. Each event must match `spec/ai-otel-span-v0.1.schema.json`, carry valid OTLP/JSON and contain no prompt text; with `OTLP_RECEIVER_URL` set, each `otlp` payload is also posted to that OpenTelemetry Collector. Needs `uv sync --locked --all-packages --all-extras --no-extra litellm --no-extra all --no-extra crewai`.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_otel_span` | One per span (4): `RunnableSequence` (root), `ChatPromptTemplate`, `ChatOpenAI`, `StrOutputParser` | One shared `trace_id`, `userId: user-42`, `anonymousId: session-7`, `session_id: session-7`, `context.wrapperLibrary.integration: tracing`, `otlp` |

OpenInference uses its own attribute names (`llm.model_name`, `llm.token_count.*`), so these events carry no `gen_ai` summary; the full attributes are in `properties.otlp`.

Against the real API, with the mock data plane (skipped without `OPENAI_API_KEY`):

```bash
uv run pytest tests/e2e/test_tracing_examples.py -m live -k langchain
```

`input.value` / `output.value` / `llm.*_messages` are stripped unless content capture is on.
