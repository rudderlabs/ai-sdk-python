# Azure OpenAI

Streams one answer from an Azure deployment with `wrap_openai(AzureOpenAI(...), provider="azure.ai.openai", stream_usage=True)`. Events include its usage and the base model Azure reports.

A reported base model can be `gpt-4o-mini-2024-07-18`. `configure(azure_deployment_models={deployment: base_model})` prices deployment names when the response omits a model. The base model's price is in `prices.py`.

## Run

See [Setup](../README.md#setup).

Set `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_ENDPOINT`. `AZURE_OPENAI_DEPLOYMENT` optionally selects the deployment. `AZURE_OPENAI_BASE_MODEL` optionally supplies its base model. `AZURE_OPENAI_API_VERSION` optionally selects the API version.

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_openai_providers.py -m e2e -k azure_openai
```

Replays `spec/fixtures/cassettes/examples/node-azure-openai.json` through `AzureOpenAI`. Includes the leading prompt-filter chunk with an empty model. Checks each event field and cost. Also checks a 429 `insufficient_quota` error.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | The question | `feature: azure_openai_example`, `prompt_text` |
| `ai_response_received` | The streamed answer | `primary_provider: azure.ai.openai`, `primary_model` is the base model Azure reports (not the deployment name), the streamed call's tokens, `total_cost_usd` from the base model's price |
| `ai_response_received` | 429 from Azure | `response_status: error`, `error_type: rate_limit`; the script exits with code 1 |

Live test against your Azure resource. Requires `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_ENDPOINT`:

```bash
uv run pytest tests/e2e/test_examples_openai_providers.py -m live -k azure_openai
```
