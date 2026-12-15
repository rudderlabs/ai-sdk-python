# Cost estimation

Registers prices for `gpt-4.1-mini` and `gpt-4.1` with `register_prices`. `estimate_cost` compares a wrapped OpenAI call with a what-if on `gpt-4.1`.

Answers on priced models carry `total_cost_usd`. The estimate for the served model matches the event. The Node.js SDK has the same example under the same name.

## Run

See [Setup](../README.md#setup).

Set `OPENAI_API_KEY`.

Set `OPENAI_MODEL` to use another model (default `gpt-4.1-mini`). The SDK checks registered prices first, then bundled defaults. If neither matches, the example prints `unpriced` and the event has no `total_cost_usd`.

- A registered name also prices its dated versions (`gpt-4.1-mini` prices `gpt-4.1-mini-2025-04-14`), never a longer model name.
- Events carry no prompt or answer text.
- A failing provider call still sends `ai_response_received` with `response_status: error`; the script prints one line, flushes the RudderStack client and exits with code 1.

## Test against the mocks

```bash
uv run pytest -m e2e tests/e2e/test_examples.py -k cost_estimation
```

Checks cost against the registered rates and printed `estimate_cost` value. The mock test uses
`OPENAI_MODEL=example-unpriced-model`, a fictitious model with no registered or bundled price.

## Test live

Export `OPENAI_API_KEY`:

```bash
uv run pytest -m live tests/e2e/test_examples.py -k cost_estimation
```

## Validate

In the source's **Live Events** view in RudderStack (or the tests above):

| Event | Count | Notes |
| --- | --- | --- |
| `ai_user_prompt_created` | 1 | `feature: cost_example`, no `prompt_text` |
| `ai_response_received` | 1 | `response_status: success`; `total_cost_usd` equal to the `Cost on <model>` line the script prints, with `total_cost_source`; `usage_breakdown[0]` with `provider: openai`, the served `model`, token counts and the same `cost_usd` and `cost_source`. The source is `registered` or `default`; an unpriced `OPENAI_MODEL` omits both cost fields and their sources. |
