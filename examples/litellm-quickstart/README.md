# LiteLLM fallback quickstart

Instruments Python's global `litellm.completion` and exercises a real LiteLLM fallback. The first local model is expected to fail and `LITELLM_FALLBACK_MODEL` serves the answer; telemetry records the logical completion once.

```bash
cp .env.example .env
set -a; source .env; set +a
uv run --project examples/litellm-quickstart python examples/litellm-quickstart/main.py
```

Point `LITELLM_PROXY_URL` at the OpenAI-compatible endpoint used by the configured models (for example a LiteLLM proxy backed by Ollama), and set the RudderStack variables. The tier-1 repository E2E test uses its deterministic local model server and verifies both fallback requests, the served model, and one recorded LLM call.
