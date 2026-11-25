# Deep Agents (Claude and Gemini)

A support desk built with [Deep Agents](https://github.com/langchain-ai/deepagents) (`deepagents` on PyPI) on two providers. One `RudderStackCallbackHandler` reports every model call and tool run, both subagents included, in one `ai_response_received`. The Node.js SDK has the same example (`examples/deep-agents` in [`ai-sdk-node`](https://github.com/rudderlabs/ai-sdk-node)).

| Agent | Role | Model | Tools |
| --- | --- | --- | --- |
| `support` | Orchestrator (`create_deep_agent(name="support")`); answers the customer | Anthropic `claude-haiku-4-5` (`ChatAnthropic`) | `task` (and the Deep Agents file tools) |
| `researcher` | Subagent for policy questions | Gemini `gemini-3.5-flash-lite` (`ChatGoogleGenerativeAI` from `langchain-google-genai`) | `search_docs`: canned help-center text about refunds |
| `billing` | Subagent for invoice questions | Anthropic `claude-haiku-4-5` | `lookup_invoice`: canned JSON for `INV-42` (a duplicated plan line) |

The user turn is _"My invoice INV-42 looks wrong and I want to know how refunds work."_ The `support` agent calls `task` for `billing` and `researcher`, each subagent calls its tool and answers, and `support` replies to the customer.

The researcher is a compiled subagent (`{"name", "description", "runnable": create_agent(...)}`) with only `search_docs`, as in the Node.js example, where Gemini rejects the JSON schema of the file tools Deep Agents gives a plain subagent. `billing` is a plain subagent. Agent names (the root's `name`, each plain subagent's `name`, the compiled subagent's `create_agent(name=...)`) reach the handler as `lc_agent_name` run metadata.

## Run

From the repository root (`uv sync --locked --all-packages --all-extras --no-extra litellm --no-extra all --no-extra crewai` once):

```bash
cd examples/deep-agents
cp .env.example .env    # ANTHROPIC_API_KEY, GOOGLE_API_KEY, RUDDERSTACK_WRITE_KEY, RUDDERSTACK_DATA_PLANE_URL
uv run python main.py
```

`GOOGLE_API_KEY` is the Gemini API key (from Google AI Studio). `langchain-google-genai` reads `GOOGLE_API_KEY`, else `GEMINI_API_KEY`; the [`google-genai-quickstart`](../google-genai-quickstart) example, on the Google Gen AI SDK, reads `GEMINI_API_KEY`. Set `ANTHROPIC_MODEL` or `GEMINI_MODEL` to use other models; register their prices too. Prices are registered for both models (`register_price`); the Gemini price is registered for provider `gcp.gemini`, the label LangChain calls carry.

`USER_ID`, `ANONYMOUS_ID` and `CONVERSATION_ID` are placeholders; in your app pass your user ID, the `anonymousId` your browser SDK generated (`rudderanalytics.getAnonymousId()`) and your chat thread ID.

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

## Test without keys

```bash
uv run pytest tests/e2e/test_examples_agents.py -m e2e -k deep_agents
```

From the repository root: replays [`spec/fixtures/cassettes/examples/python-deep-agents.json`](../../spec/fixtures/cassettes/examples/python-deep-agents.json), recorded from the real Anthropic and Gemini APIs, through the mock LLM server, and derives every expected value from the recording: which agent made each call (Gemini calls are the researcher's; Claude calls after `support` asks for `billing` are billing's up to its final answer), each row's provider, model, tokens and cost (registered prices x recorded usage), the tool rows with their `parent_tool`, and totals equal to the rows' sums.

## Validate

| Event | When | Key properties to check |
| --- | --- | --- |
| `ai_user_prompt_created` | Before the first model call | `conversation_id: support-thread-1001`, `feature: support_desk`, `prompt_text`; `userId` / `anonymousId` from `ai_context`; `context.wrapperLibrary.integration: langchain` |
| `ai_response_received` | Once, after `support` answers | `primary_provider` / `primary_model` (the `support` answer on Claude); `usage_breakdown`: one row per agent (`support`, `billing`, `researcher`) with `provider` (`anthropic` or `gcp.gemini`), `model`, `call_count`, token fields and `cost_usd`; `tool_breakdown`: `task` on `support`, `lookup_invoice` on `billing` and `search_docs` on `researcher`, the subagent rows with `parent_tool: task`; `llm_call_count`, `total_input_tokens`, `total_output_tokens`, `total_cached_input_tokens`, `total_reasoning_tokens` (when reported), `total_cost_usd` and `tool_call_count` equal the rows' sums; `response_text` |

Against both real APIs, through the recording proxy, with the events checked against that recording (skipped, with the missing key named, without `ANTHROPIC_API_KEY` or `GOOGLE_API_KEY`):

```bash
uv run pytest tests/e2e/test_examples_agents.py -m live -k deep_agents
```

Content capture is on, so events carry prompt and answer text. The library default is off: review for PII before enabling it in production.
