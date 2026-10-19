# Cost estimation

`register_prices` sets your prices for `gpt-4.1-mini` and `gpt-4.1` once; every answer on a priced model then carries `total_cost_usd`. After one wrapped OpenAI call, `estimate_cost` prices the same usage itself (matching the event) and as a what-if on `gpt-4.1`. The Node.js SDK has the same example under the same name.

## Run

```bash
cp .env.example .env   # then fill in the real values
uv run main.py
```

`uv run` installs this example and `rudderstack-ai` from the local checkout into the repository's workspace environment. Set `OPENAI_MODEL` to use another model (default `gpt-4.1-mini`). A model with no registered price prints `unpriced` and its event has no `total_cost_usd`.

- No prices ship with the package: list prices change and contracts differ, so cost is reported only for models you price (USD per million tokens). A registered name also prices its dated versions (`gpt-4.1-mini` prices `gpt-4.1-mini-2025-04-14`), never a longer model name.
- Content capture is off (the library default), so events carry no prompt or answer text.
- A failing provider call still sends `ai_response_received` with `response_status: error`; the script prints one line, flushes the RudderStack client and exits with code 1.

## Test against the mocks

From the repository root, without API keys:

```bash
uv run pytest -m e2e tests/e2e/test_examples.py -k cost_estimation
```

Runs the example against the local mock LLM server and data plane, checks every event against the spec, checks `total_cost_usd` against the registered rates and the printed `estimate_cost` value, and covers an unpriced model.

## Test live

With `OPENAI_API_KEY` exported (events still go to the mock data plane, so they can be checked):

```bash
uv run pytest -m live tests/e2e/test_examples.py -k cost_estimation
```

## Validate

In the source's **Live Events** view in RudderStack (or the tests above):

| Event | Count | Notes |
| --- | --- | --- |
| `ai_user_prompt_created` | 1 | `feature: cost_example`, no `prompt_text` |
| `ai_response_received` | 1 | `response_status: success`; `total_cost_usd` equal to the `Cost on <model>` line the script prints; `usage_breakdown[0]` with `provider: openai`, the served `model`, token counts and the same `cost_usd`. With an unpriced `OPENAI_MODEL`, `total_cost_usd` and `cost_usd` are absent |
