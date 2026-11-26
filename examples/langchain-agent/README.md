# LangChain agent

Tracks a LangChain `create_agent` agent named `support` with `RudderStackCallbackHandler`. Its `lookup_order` tool works with Anthropic `ChatAnthropic` or OpenAI `ChatOpenAI`.

`ai_interaction` attaches the prompt and answer text. Without it, the handler opens an interaction per run using the run's `metadata`. The handler also works with LangGraph and Deep Agents.

## Run

See [Setup](../README.md#setup).

Set the API key for your chosen provider. `ANTHROPIC_MODEL` and `OPENAI_MODEL` optionally override its model.

`LLM_PROVIDER` selects `anthropic` or `openai`. It defaults to Anthropic when `ANTHROPIC_API_KEY` is set. Set `OPENAI_API_KEY` for OpenAI.

## Test without keys

```bash
uv run pytest tests/e2e/test_examples.py -m e2e -k langchain-agent
```

Runs both providers and replays `spec/fixtures/cassettes/examples/python-langchain-agent-openai.json` for OpenAI. Checks each event field. Also checks delivery of a 429 error before exit code 1.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Start of the interaction | `feature: support_agent`, `intent: refund_status`, `prompt_text` |
| `ai_response_received` | After the agent run | `response_status: success`, all model calls of the run (`llm_call_count` >= 2, `tool_call_count` >= 1), `primary_provider` (`anthropic` or `openai`), `usage_breakdown` entries with `agent_name: support`, `response_text` |
| `ai_response_received` (provider error) | A failed call | `response_status: error`, `error_type: rate_limit` |

Both events have `userId: user_42`, the forwarded `anonymousId`, and `context.wrapperLibrary.integration: langchain`.

Against the real APIs (Anthropic run skipped without `ANTHROPIC_API_KEY`; OpenAI run recorded through a proxy and checked against that recording, skipped without `OPENAI_API_KEY`):

```bash
uv run pytest tests/e2e/test_examples.py -m live -k langchain-agent
```
