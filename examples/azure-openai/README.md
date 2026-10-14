# Azure OpenAI

`wrap_openai(AzureOpenAI(...), provider="azure.ai.openai", stream_usage=True)`: one streamed answer from a deployment, with its usage. Events carry the model Azure reports (the deployment's base model, e.g. `gpt-4o-mini-2024-07-18`); `configure(azure_deployment_models={deployment: base_model})` prices a call by its deployment name when a response names no model. The base model's price is in `prices.py`; no prices ship with the library.

```bash
cp .env.example .env    # AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT; optionally AZURE_OPENAI_DEPLOYMENT
uv run python main.py
```

`uv run pytest tests/e2e/test_examples_openai_providers.py -m e2e` replays `spec/fixtures/cassettes/examples/node-azure-openai.json` (including Azure's leading prompt-filter chunk with an empty model) through the real `AzureOpenAI` client and checks every event field and the cost against it.
