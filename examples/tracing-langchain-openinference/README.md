# Tracing: LangChain + OpenInference

Instruments LangChain with [OpenInference](https://github.com/Arize-ai/openinference) and sends its spans to RudderStack with `rudderstack.ai.tracing.register_tracing` (`rudderstack-ai[tracing]`). A prompt | model | parser chain becomes one trace; `using_attributes(user_id=..., session_id=...)` puts `user.id` and `session.id` on every span, which the exporter maps to `userId` and `anonymousId`.

## Run

```bash
cp .env.example .env   # then fill in the real values
uv run main.py
```

Without keys, point it at the mock server (`tests/mock_server.py`, see [the examples README](../README.md#run-without-api-keys)).

## Events sent

| Event | Count | Notes |
| --- | --- | --- |
| `ai_otel_span` | 4 | `RunnableSequence` (root), `ChatPromptTemplate`, `ChatOpenAI`, `StrOutputParser`; all `userId: user-42`, `anonymousId: session-7` |

OpenInference uses its own attribute names (`llm.model_name`, `llm.token_count.*`), so these events carry no `gen_ai` summary; the full attributes are in `properties.otlp`. `input.value` / `output.value` / `llm.*_messages` are stripped unless content capture is on.
