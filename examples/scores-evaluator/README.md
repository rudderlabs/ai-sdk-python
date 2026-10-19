# Scores and evaluator

`configure(evaluator=...)` scores every successful answer after it is out: a code check (`concise`) and an LLM judge (`helpfulness`). `track_score` then sends a score given later, here a support agent's review (`agent_review`). Each score is one `ai_interaction_scored` event on the answer's `interaction_id`. The Node.js SDK has the same example under the same name.

## Run

```bash
cp .env.example .env   # then fill in the real values
uv run main.py
```

`uv run` installs this example and `rudderstack-ai` from the local checkout into the repository's workspace environment. Set `OPENAI_MODEL` to use another model (default `gpt-4.1-mini`); the judge uses the same model.

- The evaluator runs in the background: nothing waits for it, its own model calls are never tracked, and it runs only for answers with `response_status: success`.
- `rudderstack.ai.flush()` waits for pending evaluations, then flushes the RudderStack client, so the scores leave before the process exits.
- Content capture is on, so events carry `prompt_text`, `response_text` and the score's `explanation`. The library default is off; review for PII before enabling it in production.
- A failing provider call still sends `ai_response_received` with `response_status: error` and no score; the script prints one line and exits with code 1.

## Test against the mocks

From the repository root, without API keys:

```bash
uv run pytest -m e2e tests/e2e/test_examples.py -k scores-evaluator
```

Runs the example against the local mock LLM server and data plane, checks every event against the spec, and covers a 429 (no scores sent).

## Test live

With `OPENAI_API_KEY` exported (events still go to the mock data plane, so they can be checked):

```bash
uv run pytest -m live tests/e2e/test_examples.py -k scores-evaluator
```

## Validate

In the source's **Live Events** view in RudderStack (or the tests above), the events share one `interaction_id` and `conversation_id`:

| Event | Count | Notes |
| --- | --- | --- |
| `ai_user_prompt_created` | 1 | `prompt_text` |
| `ai_response_received` | 1 | the judge's call adds none |
| `ai_interaction_scored` | 3 | `concise` (`evaluator: code`, `score_label: pass`, `score_value` the answer's length), `helpfulness` (`evaluator: model`, `helpful` or `unhelpful`), `agent_review` (`evaluator: human`, `score_value: 4`, `explanation`) |
