# LangChain agent

A LangChain `create_agent` agent named `support` with a `lookup_order` tool, on Anthropic (`ChatAnthropic`) or OpenAI (`ChatOpenAI`), tracked by `RudderStackCallbackHandler`. The app wraps the run in `ai_interaction` to attach the prompt and answer text; without one, the handler opens an interaction per run from the run's `metadata`. The same handler works for LangGraph graphs and Deep Agents.

## Run

```bash
cp .env.example .env    # RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL, ANTHROPIC_API_KEY or OPENAI_API_KEY; optionally LLM_PROVIDER, ANTHROPIC_MODEL, OPENAI_MODEL
uv run python main.py
```

`LLM_PROVIDER=anthropic|openai` picks the provider; it defaults to Anthropic when `ANTHROPIC_API_KEY` is set.

## Test without keys

```bash
uv run pytest tests/e2e/test_examples.py -m e2e -k langchain-agent
```

From the repository root: runs the example on both providers against the local mock server, replays `spec/fixtures/cassettes/examples/python-langchain-agent-openai.json` (OpenAI) and checks every event field against it, and checks that a provider 429 still delivers the error event before the script exits with code 1.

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

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
