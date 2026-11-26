# Scores and evaluator

Scores successful answers with a code check and an LLM judge through `configure(evaluator=...)`. `track_score` adds a later support-agent review.

The scores are `concise`, `helpfulness` and `agent_review`. Each produces one `ai_interaction_scored` event on the answer's `interaction_id`. The Node.js SDK has the same example under the same name.

## Run

See [Setup](../README.md#setup).

Set `OPENAI_API_KEY`.

Set `OPENAI_MODEL` to use another model (default `gpt-4.1-mini`); the judge uses the same model.

- The evaluator runs in the background: nothing waits for it, its own model calls are never tracked, and it runs only for answers with `response_status: success`.
- `rudderstack.ai.flush()` waits for pending evaluations, then flushes the RudderStack client, so the scores leave before the process exits.
- Captured scores include the judge's `explanation`.
- A failing provider call still sends `ai_response_received` with `response_status: error` and no score; the script prints one line and exits with code 1.

## Test against the mocks

```bash
uv run pytest -m e2e tests/e2e/test_examples.py -k scores_evaluator
```

Checks all events and covers a 429 with no scores sent.

## Test live

Export `OPENAI_API_KEY`:

```bash
uv run pytest -m live tests/e2e/test_examples.py -k scores_evaluator
```

## Validate

In the source's **Live Events** view in RudderStack (or the tests above), the events share one `interaction_id` and `conversation_id`:

| Event | Count | Notes |
| --- | --- | --- |
| `ai_user_prompt_created` | 1 | `prompt_text` |
| `ai_response_received` | 1 | the judge's call adds none |
| `ai_interaction_scored` | 3 | `concise` (`evaluator: code`, `score_label: pass`, `score_value` the answer's length), `helpfulness` (`evaluator: model`, `helpful` or `unhelpful`), `agent_review` (`evaluator: human`, `score_value: 4`, `explanation`) |
