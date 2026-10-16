# Azure OpenAI

`wrap_openai(AzureOpenAI(...), provider="azure.ai.openai", stream_usage=True)`: one streamed answer from a deployment, with its usage. Events carry the model Azure reports (the deployment's base model, e.g. `gpt-4o-mini-2024-07-18`); `configure(azure_deployment_models={deployment: base_model})` prices a call by its deployment name when a response names no model. The base model's price is in `prices.py`; no prices ship with the library.

## Run

```bash
cp .env.example .env    # AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT; optionally AZURE_OPENAI_DEPLOYMENT
uv run python main.py
```

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_openai_providers.py -m e2e -k azure_openai
```

From the repository root: replays `spec/fixtures/cassettes/examples/node-azure-openai.json` (including Azure's leading prompt-filter chunk with an empty model) through the real `AzureOpenAI` client and checks every event field and the cost against it. A second test answers with a 429 `insufficient_quota` and checks the error event.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | The question | `feature: azure_openai_example`, `prompt_text` |
| `ai_response_received` | The streamed answer | `primary_provider: azure.ai.openai`, `primary_model` is the base model Azure reports (not the deployment name), the streamed call's tokens, `total_cost_usd` from the base model's price |
| `ai_response_received` | 429 from Azure | `response_status: error`, `error_type: rate_limit`; the script exits with code 1 |

Against your Azure resource, through the recording proxy, with the events checked against that recording (skipped without `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_ENDPOINT`):

```bash
uv run pytest tests/e2e/test_examples_openai_providers.py -m live -k azure_openai
```

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
