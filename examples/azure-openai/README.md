# Azure OpenAI

`wrap_openai(AzureOpenAI(...), provider="azure.ai.openai", stream_usage=True)`: one streamed answer with its usage. Events keep the deployment name as the model; `configure(azure_deployment_models={deployment: model})` maps it to the base model only to find the registered `azure.ai.openai` price. No prices or deployment guesses ship with the library.

```bash
cp .env.example .env    # AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_DEPLOYMENT
uv run python main.py
```

`uv run pytest tests/e2e/test_examples_openai_providers.py -m e2e` replays `spec/fixtures/cassettes/examples/node-azure-openai.json` (including Azure's leading prompt-filter chunk with an empty model) through the real `AzureOpenAI` client and checks every event field against it.
