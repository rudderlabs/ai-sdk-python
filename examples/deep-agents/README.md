# Deep Agents example (Claude and Gemini)

A support desk built with [Deep Agents](https://github.com/langchain-ai/deepagents) (`deepagents` on PyPI) on two providers. One `RudderStackCallbackHandler` reports every model call and tool run, both subagents included, in one `ai_response_received`. The Node.js SDK has the same example (`examples/deep-agents` in [`ai-sdk-node`](https://github.com/rudderlabs/ai-sdk-node)).

| Agent | Role | Model | Tools |
| --- | --- | --- | --- |
| `support` | Orchestrator (`create_deep_agent(name="support")`); answers the customer | Anthropic `claude-haiku-4-5` (`ChatAnthropic`) | `task` (and the Deep Agents file tools) |
| `researcher` | Subagent for policy questions | Gemini `gemini-3.5-flash-lite` (`ChatGoogleGenerativeAI` from `langchain-google-genai`) | `search_docs`: canned help-center text about refunds |
| `billing` | Subagent for invoice questions | Anthropic `claude-haiku-4-5` | `lookup_invoice`: canned JSON for `INV-42` (a duplicated plan line) |

The user turn is _"My invoice INV-42 looks wrong and I want to know how refunds work."_ The `support` agent calls `task` for `billing` and `researcher`, each subagent calls its tool and answers, and `support` replies to the customer.

The researcher is a compiled subagent (`{"name", "description", "runnable": create_agent(...)}`) with only `search_docs`, as in the Node.js example, where Gemini rejects the JSON schema of the file tools Deep Agents gives a plain subagent. `billing` is a plain subagent.

## Events

`ai_user_prompt_created`, then one `ai_response_received` with:

- `userId`, `anonymousId` and `conversation_id` set explicitly through `ai_context`; `prompt_text` and `response_text` (`capture_content=True`).
- `primary_provider` / `primary_model`: the last successful call, the `support` agent's answer on Claude.
- `usage_breakdown`: one row per agent with its `provider` (`anthropic` or `gcp.gemini`, LangChain's label for the Gemini API), `model`, `call_count`, input, output, cached and reasoning tokens and `cost_usd`.
- `tool_breakdown` (`tool_breakdown=True`): one row per agent and tool, `task` on `support`, `search_docs` on `researcher` and `lookup_invoice` on `billing`; the subagents' rows carry `parent_tool: "task"`.
- Totals (`llm_call_count`, `total_input_tokens`, `total_output_tokens`, `total_cached_input_tokens`, `total_reasoning_tokens` when reported, `total_cost_usd`, `tool_call_count`): the sums of those rows.

Prices are registered for both models (`register_price`), so every row and the total carry a cost. The Gemini price is registered for provider `gcp.gemini`, the label LangChain calls carry.

The example prints each model call's provider usage (LangChain's `usage_metadata`) as it happens, then the `ai_response_received` rows and totals it sends, then the answer:

```
model call  support anthropic  usage_metadata={"input_tokens": 3626, "output_tokens": 204, ...}
model call  researcher google_genai  usage_metadata={"input_tokens": 81, "output_tokens": 20, ...}
...
ai_response_received
  usage  support  anthropic claude-haiku-4-5-20251001  calls=2 input=7728 output=313 ... cost_usd=0.009293
  usage  billing  anthropic claude-haiku-4-5-20251001  calls=2 input=6505 output=214 ... cost_usd=0.007575
  usage  researcher  gcp.gemini gemini-3.5-flash-lite  calls=2 input=248 output=79 ... cost_usd=0.0002719
  tool   billing  lookup_invoice  calls=1  parent_tool=task
  tool   researcher  search_docs  calls=1  parent_tool=task
  tool   support  task  calls=2
  total  calls=6 input=14481 output=606 cached=0 reasoning=0 tools=4 cost_usd=0.0171399 ...
```

## Run

From the repository root (`uv sync --all-packages --all-extras` once):

```sh
cd examples/deep-agents
cp .env.example .env    # fill in ANTHROPIC_API_KEY, GOOGLE_API_KEY, RUDDERSTACK_WRITE_KEY and RUDDERSTACK_DATA_PLANE_URL
uv run python main.py
```

`GOOGLE_API_KEY` is the Gemini API key (from Google AI Studio). `langchain-google-genai` reads `GOOGLE_API_KEY`, else `GEMINI_API_KEY`; the [`google-genai-quickstart`](../google-genai-quickstart) example, on the Google Gen AI SDK, reads `GEMINI_API_KEY`. Set `ANTHROPIC_MODEL` or `GEMINI_MODEL` to use other models; register their prices too.

## What the example shows besides tracking

- **Identity:** `USER_ID`, `ANONYMOUS_ID` and `CONVERSATION_ID` are placeholders; in your app pass your user ID, the `anonymousId` your browser SDK generated (`rudderanalytics.getAnonymousId()`) and your chat thread ID.
- **Content capture is on** (`capture_content=True`). The library default is off; review for PII before enabling it in production.
- **Agent names:** the root agent's `name`, each plain subagent's `name` and the compiled subagent's `create_agent(name=...)` reach the handler as `lc_agent_name` run metadata.

## Tests

- `uv run pytest -m e2e tests/e2e/test_examples_agents.py -k deep_agents` (no keys) replays the run recorded from the real Anthropic and Gemini APIs, [`spec/fixtures/cassettes/examples/python-deep-agents.json`](../../spec/fixtures/cassettes/examples/python-deep-agents.json), through the local mock LLM server and derives every expected value from the recording: which agent made each call (Gemini calls are the researcher's; Claude calls after `support` asks for `billing` are billing's up to its final answer), each row's provider, model, tokens and cost (registered prices x recorded usage), the tool rows with their `parent_tool`, and totals equal to the rows' sums.
- `uv run pytest -m live -k deep_agents` runs the example against both real APIs behind the recording proxy and applies the same checks to the new recording. It needs `ANTHROPIC_API_KEY` and `GOOGLE_API_KEY` and is skipped, with the missing key named, when either is unset. The nightly live workflow runs it.
