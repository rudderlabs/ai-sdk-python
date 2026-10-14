# OpenRouter quickstart

Runs OpenRouter through the OpenAI-compatible client. The emitted answer uses OpenRouter's `usage.cost` ahead of a registered model price and retains requested/served routing metadata.

```bash
cp .env.example .env
set -a; source .env; set +a
uv run --project examples/openrouter-quickstart python examples/openrouter-quickstart/main.py
```

Set `OPENROUTER_API_KEY`, `RUDDERSTACK_WRITE_KEY`, and `RUDDERSTACK_DATA_PLANE_URL`. `OPENROUTER_MODEL` defaults to a free model. Repository E2E tests point this example at the local mock API; the optional live workflow runs it when the key exists.
