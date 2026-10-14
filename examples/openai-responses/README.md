# OpenAI Responses

`wrap_openai` on the Responses API: a streamed `lookup_order` function call, then a continuation through `previous_response_id` capped by `max_output_tokens`. Both calls report reasoning tokens; the second can end `incomplete` (`finish_reason: length`). One answer: `ai_user_prompt_created` and `ai_response_received` with `llm_call_count: 2`, `tool_breakdown` and a price registered for `o4-mini`.

```bash
cp .env.example .env
uv run python main.py
```

`uv run pytest tests/e2e/test_examples_openai_providers.py -m e2e` replays `spec/fixtures/cassettes/examples/node-openai-responses.json` through the real OpenAI client and checks every event field against it.
