# LiteLLM proxy with a fallback

The OpenAI client against a [LiteLLM proxy](https://docs.litellm.ai/docs/simple_proxy), wrapped with `wrap_openai(client, provider="litellm")`. It asks for a model group that fails over to another model. The proxy runs the fallback, so the app makes one request and one call is reported:

- `model` is the deployment that served it (the `x-litellm-model-name` header; the body's `model` is the group the app asked for), and `provider` its vendor prefix (`openai/qwen3:1.7b` -> `openai`);
- `requested_model` (on `usage_breakdown`) is the group the app asked for;
- `cost_usd` is the proxy's `x-litellm-response-cost` (or `usage.cost` in a stream), ahead of any registered price.

For the LiteLLM SDK in-process (`litellm.completion`), see [`litellm-quickstart`](../litellm-quickstart).

## Run

Start a LiteLLM proxy with a fallback, for example (`config.yaml`, as in `tests/litellm/config.yaml`):

```yaml
model_list:
  - model_name: unavailable-model
    litellm_params: { model: openai/not-pulled, api_base: http://localhost:11434/v1, api_key: ollama }
  - model_name: qwen3:1.7b
    litellm_params: { model: openai/qwen3:1.7b, api_base: http://localhost:11434/v1, api_key: ollama }
litellm_settings:
  fallbacks: [{ unavailable-model: [qwen3:1.7b] }]
```

then:

```bash
cp .env.example .env    # LITELLM_BASE_URL, LITELLM_API_KEY, LITELLM_MODEL, RUDDERSTACK_*
uv run main.py
```

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_litellm_proxy.py -m e2e -k litellm_proxy
```

From the repository root: replays `spec/fixtures/cassettes/examples/node-litellm-proxy.json` (shared with the Node.js SDK's `examples/litellm-proxy`; synthetic, from LiteLLM's documented response headers) through the real OpenAI client and checks every event field against it. A second test answers with a 429 and checks the error event.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | The question | `feature: litellm_proxy_example`, `prompt_text` |
| `ai_response_received` | The answer the fallback served | `llm_call_count: 1`, `primary_provider: openai`, `primary_model: openai/qwen3:1.7b`, `usage_breakdown[0].requested_model: unavailable-model`, `total_cost_usd` from `x-litellm-response-cost` |
| `ai_response_received` | 429 from the proxy | `response_status: error`, `error_type: rate_limit`; the script exits with code 1 |

No live test.

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
