# LiteLLM quickstart

Instruments the LiteLLM SDK with `instrument_litellm()` and makes one `litellm.completion` call with `fallbacks=`: the first model fails, the fallback answers. The answer is one call, from the model that served it, with `requested_model` naming the one asked for. Cost is LiteLLM's `response_cost` when it prices the model, else a registered price, else omitted.

## Run

```bash
cp .env.example .env    # RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL; optionally LITELLM_BASE_URL, LITELLM_API_KEY, LITELLM_MODEL, LITELLM_FALLBACK_MODEL
uv run python main.py
```

It is not a workspace member: LiteLLM 1.83.1 and later require `openai<3`, and the other examples use openai 3. `uv run` gives it its own environment. By default it calls a LiteLLM proxy on `http://127.0.0.1:4000` in front of Ollama (`tests/litellm/config.yaml`, as CI runs it), with `openai/not-a-model` failing and `openai/qwen3:1.7b` answering.

## Test without keys

```bash
uv sync --no-default-groups --group litellm
uv run --no-sync pytest tests/e2e/test_examples.py -m e2e -k litellm
```

From the repository root. The test needs the `litellm` dependency group (openai 2) and is skipped without it; the sync replaces the workspace environment, so re-sync the default one afterwards. The local mock server answers `LITELLM_MODEL` (`openai/mock-overloaded`) with a 500 and `LITELLM_FALLBACK_MODEL` (`openai/gpt-4o-mini`) with a reply; the test checks both requests were sent and the event reports one call. There is no provider-error test: the fallback answers, so no error reaches the app.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Start of the interaction | `feature: litellm_quickstart`, `prompt_text` |
| `ai_response_received` | After the fallback answers | `response_status: success`, `llm_call_count: 1` although LiteLLM sent two requests, `primary_provider: openai`, `primary_model` the served model, `usage_breakdown[0].requested_model` the failed model, `response_text` |

Both events have `userId: user_42`, the forwarded `anonymousId`, and `context.wrapperLibrary.integration: litellm`.

No live test against a hosted API (`-m live` skips it). Against a LiteLLM proxy on `127.0.0.1:4000` backed by Ollama with `qwen3:1.7b`, recorded through a proxy and checked against the served model's usage:

```bash
uv run --no-sync pytest tests/e2e/test_local_models.py -m litellm -k litellm_sdk_fallback
```

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
