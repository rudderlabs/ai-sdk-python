# OpenAI Agents SDK

A `triage` agent hands "Where is order 1234?" off to an `orders` specialist, which calls the `lookup_order` tool (a `returns` specialist with `start_return` handles return requests). `tracked_run()` from `rudderstack.ai.openai_agents` records the whole multi-agent run as one interaction; the `SQLiteSession` ID becomes its `conversation_id`. `tool_breakdown` is on, so the answer lists each agent's tool calls.

## Run

```bash
cp .env.example .env    # OPENAI_API_KEY, RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL
uv run python main.py
```

Optional: `OPENAI_MODEL` (default `gpt-4.1-mini`), `OPENAI_BASE_URL` for an OpenAI-compatible endpoint, `OPENAI_AGENTS_API` (`responses`, the default for api.openai.com, or `chat_completions`, the default for other endpoints).

## Test without keys

```bash
uv run pytest tests/e2e/test_examples.py -m e2e -k openai_agents
```

From the repository root: the mock LLM server replays `spec/fixtures/cassettes/openai-agents-triage-responses.json` (Responses API) and `spec/fixtures/cassettes/openai-agents-triage-chat.json` (Chat Completions), shared with the Node.js SDK, and every `ai_response_received` field in the cassette's `expected` block is checked.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Before the first model call | `feature: support_agent`, `prompt_text: Where is order 1234?`, `userId: user_42`, `conversation_id` = the session ID |
| `ai_response_received` | When the run ends | `response_status: success`, `llm_call_count: 3` (triage once, orders twice), `tool_call_count: 2`, `primary_model`, `primary_provider: openai`, `usage_breakdown` rows per `agent_name` (`triage`, `orders`), `tool_breakdown` (`orders` / `lookup_order` with `duration_ms`, `triage` / `transfer_to_orders`), same `conversation_id` as the prompt |

Against the real API, with the mock data plane (skipped without `OPENAI_API_KEY`; checks `response_status: success`, `llm_call_count >= 2` and a `triage` row in `usage_breakdown`):

```bash
uv run pytest tests/e2e/test_examples.py -m live -k openai_agents
```

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
