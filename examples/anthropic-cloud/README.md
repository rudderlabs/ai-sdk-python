# Anthropic on Bedrock and Vertex AI

Claude Haiku 4.5 through the Anthropic SDK's own cloud clients, `AnthropicBedrock` (InvokeModel) or `AnthropicVertex` (rawPredict): one answer, then one streamed answer (`messages.stream()`). `wrap_anthropic(client, provider=...)` reports the calls as `aws.bedrock` or `gcp.vertex_ai`, and one price registered for `claude-haiku-4-5` matches both the Bedrock inference profile and the Vertex model ID (see `prices.py`).

```bash
cp .env.example .env    # ANTHROPIC_CLOUD=bedrock or vertex, and that cloud's settings
uv run python main.py
```

- Bedrock: a Bedrock API key (`AWS_BEARER_TOKEN_BEDROCK`) and `AWS_REGION`; `BEDROCK_MODEL_ID` overrides the model.
- Vertex AI: `ANTHROPIC_VERTEX_PROJECT_ID` and `CLOUD_ML_REGION`; credentials from Application Default Credentials, or an access token in `ANTHROPIC_VERTEX_ACCESS_TOKEN`; `VERTEX_MODEL_ID` overrides the model.

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
