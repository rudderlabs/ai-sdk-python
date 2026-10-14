# Events reference

All events are RudderStack `track` calls. The JSON Schema is [`spec/ai-events-v0.2.schema.json`](../spec/ai-events-v0.2.schema.json); [`spec/rudderstack-catalog/`](../spec/rudderstack-catalog) holds the same events as a RudderStack data catalog and tracking plan. The Node.js SDK sends identical events, pinned by [`spec/fixtures/conformance-v0.2.json`](../spec/fixtures/conformance-v0.2.json).

- [Common properties](#common-properties)
- [`ai_user_prompt_created`](#ai_user_prompt_created)
- [`ai_response_received`](#ai_response_received)
- [`tool_breakdown`](#tool_breakdown)
- [`ai_user_action`](#ai_user_action)
- [`ai_interaction_classified`](#ai_interaction_classified)
- [`ai_llm_response_received`](#ai_llm_response_received)
- [Declared tool events](#declared-tool-events)
- [`context.wrapperLibrary`](#contextwrapperlibrary)
- [Cost](#cost)
- [Warehouse column types](#warehouse-column-types)

`ai_otel_span` (tracing) is described in [tracing.md](tracing.md#ai_otel_span).

## Common properties

Every event has `conversation_id` and `interaction_id`, plus `feature` when set. IDs the SDK mints (`interaction_id`, and `conversation_id` when you give none) are UUID v4 strings; IDs you pass are used as given. Optional properties are sent only when set, never as `null` or an empty value.

`userId` / `anonymousId` come from the interaction, `ai_context` or the request's cookies ([Identity](../README.md#identity)). An event without either is sent with `anonymousId: "ai_system"`.

**Run fields** (on the prompt, per-call and response events; `ai_user_action` carries `account_id` and `on_behalf_of`):

| Property | Notes |
| --- | --- |
| `account_id` | Customer, workspace or tenant the work is for. A property only: no group call is made. |
| `on_behalf_of` | The person who requested or owns the work. Not the actor: `userId` stays unset on `ai_task` runs. |
| `trigger_source` | Why the run started: `schedule`, `webhook`, `slack`, `queue`, `agent`, `api`, `user`, or your own value. |
| `task_name` | The job or task being run, e.g. `alert-triage`. |
| `parent_interaction_id` | The interaction that started this one (agent hand-offs, sub-tasks). |

## `ai_user_prompt_created`

Sent for user-triggered interactions (not `ai_task`, not calls outside an interaction). It is held until the first model call starts (or the interaction ends), so it carries the same integration tag as the answer; it keeps its original timestamp.

```json
{
  "conversation_id": "7d1f3c2a-9b4e-4c8d-a6f1-2e5b8c9d0a3f",
  "interaction_id": "0b6e2f4a-3c1d-4e7f-9a8b-5c6d7e8f9a0b",
  "feature": "support_chat",
  "input_method": "text",
  "intent": "refund_status"
}
```

Optional: `input_method`, `intent` (set before the first model call), `prompt_text` (content capture only, masked).

## `ai_response_received`

One per answer. Example: an OpenAI tool loop with two model calls, priced with a registered price.

```json
{
  "conversation_id": "7d1f3c2a-9b4e-4c8d-a6f1-2e5b8c9d0a3f",
  "interaction_id": "0b6e2f4a-3c1d-4e7f-9a8b-5c6d7e8f9a0b",
  "feature": "support_chat",
  "response_status": "success",
  "trigger": "user",
  "primary_model": "gpt-4.1-mini",
  "primary_provider": "openai",
  "latency_ms": 1840,
  "llm_call_count": 2,
  "tool_call_count": 1,
  "total_input_tokens": 60,
  "total_output_tokens": 24,
  "total_tokens": 84,
  "total_cached_input_tokens": 0,
  "total_cost_usd": 0.000063,
  "finish_reason": "stop",
  "intent": "refund_status",
  "outcome": "resolved",
  "usage_breakdown": [
    {
      "provider": "openai",
      "model": "gpt-4.1-mini",
      "call_count": 2,
      "input_tokens": 60,
      "output_tokens": 24,
      "cached_input_tokens": 0,
      "total_tokens": 84,
      "cost_usd": 0.000063
    }
  ],
  "trace_id": "lf-trace-91b2"
}
```

| Property | Notes |
| --- | --- |
| `response_status` | `success`, `error`, `timeout`, `cancelled` or `paused` (a LangGraph run stopped at `interrupt()` to wait for a human; the resumed run reports the same `interaction_id` without a new prompt event). The last call decides: a failed call followed by a successful retry is `success`. An exception leaving `ai_interaction` sets it from the exception. A stream closed before it completed is `cancelled`. |
| `error_type` | On non-success: `rate_limit` (every HTTP 429, including OpenAI's `insufficient_quota`), `timeout` (also HTTP 408 and 504), `cancelled`, `auth_error`, `invalid_request`, `connection_error`, `api_error`, or a framework value (e.g. `max_turns`). A completed OpenAI call that refused, was content-filtered or was cut off is a success, visible through `finish_reason`; only `chat.completions.parse()` raising on it gives `length` or `content_filter`. An error from a retry wrapper (tenacity's `RetryError`) or one raised while handling another maps to the error behind it. |
| `trigger` | `user`, or `system` for `ai_task` runs and calls without identity. |
| `primary_model`, `primary_provider` | The model set with `set_primary_model()`, else the last successful call's (the main agent's for the Claude Agent SDK); when no call succeeded, the last attempted call's. Providers use OpenTelemetry `gen_ai.provider.name` values. |
| `latency_ms`, `time_to_first_token_ms` | From the start of the interaction. |
| `llm_call_count`, `tool_call_count` | `tool_call_count` counts every tool the model invoked, provider-hosted ones included (Anthropic `server_tool_use` / `mcp_tool_use`, OpenAI Responses `web_search_call`, `file_search_call`, `code_interpreter_call`, `mcp_call`...). A tool call seen by two integrations counts once (by its tool call ID). |
| `total_input_tokens` | Includes cached and cache-write tokens, for every provider. |
| `total_cached_input_tokens` | Cache reads. |
| `total_cache_write_tokens` | Cache writes. This is additive detail; writes remain included in `total_input_tokens`. |
| `total_reasoning_tokens` | The reasoning or thinking tokens the provider reported: OpenAI `reasoning_tokens` (Chat Completions and Responses, and OpenAI-compatible gateways that send it), Gemini `thoughts_token_count`, and LangChain's reasoning counts. Part of the output tokens, so totals and cost already include them. A reported `0` is sent; a provider that reports no separate count (Anthropic, Bedrock, the Claude Agent SDK) has no field. Sums the calls that reported one. `usage_breakdown` entries and `ai_llm_response_received` carry `reasoning_tokens` by the same rule. |
| `total_cost_usd` | Sum of the priced calls; sent only when every successful call was priced. See [Cost](#cost). |
| `usage_breakdown` | One entry per agent, provider and model. `call_count`, the token fields and `cost_usd` sum to the matching totals; `error_count` counts failed calls, retries included. How agents are named: [multi-agent](../README.md#multi-agent). |
| `tool_breakdown` | Opt-in; see below. |
| `intent`, `outcome`, `trace_id` | Set by your app (`set_intent()`, `set_outcome()`, `set_trace_id()`), free-form strings. With tracing, `trace_id` defaults to the trace of the first span started inside the interaction. |
| `response_text` | Content capture only, masked. |
| custom | `interaction.end(extra_properties=...)` adds your own properties; SDK-owned names are ignored. |

## `tool_breakdown`

With `configure(tool_breakdown=True)` (or `ai_interaction(tool_breakdown=True)` / `ai_task(..., tool_breakdown=True)`), `ai_response_received` carries one entry per agent, MCP server, tool and parent tool, sorted in that order:

```json
"tool_breakdown": [
  {
    "agent_name": "researcher",
    "mcp_server": "orders",
    "tool_name": "lookup_order",
    "parent_tool": "Task",
    "call_count": 3,
    "error_count": 1,
    "error_types": {"timeout": 1},
    "duration_ms": 412,
    "measured_count": 2,
    "max_duration_ms": 300
  },
  {"agent_name": "support", "tool_name": "web_search", "call_count": 2}
]
```

| Key | Meaning |
| --- | --- |
| `agent_name` | Agent or subagent that made the call, when known. |
| `mcp_server` | MCP server, when known. Flat `mcp__server__tool` names are split into server and tool (a server the integration reports separately wins). |
| `tool_name` | Built-in OpenAI Responses tools are named by type (`web_search_call` is `web_search`); a call whose name was never seen is `unknown`. |
| `parent_tool` | The tool that launched a Claude Agent SDK subagent (`Task` / `Agent`), on that subagent's tools. Its duration includes theirs. |
| `call_count` | Calls of that agent/server/tool/parent identity; entries sum to `tool_call_count`. |
| `error_count` | Calls known to have failed. Present only when the outcome of at least one call is known; never `0` for "unknown". |
| `error_types` | Failed calls by safe fixed category: `rate_limit`, `timeout`, `cancelled`, `denied`, `auth_error`, `invalid_request`, `connection_error`, or `api_error`. Raw exception/provider text is never sent. |
| `duration_ms` | Sum of measured execution times, even when only some calls were measured. Nested call durations are inclusive. |
| `measured_count` | Number of calls represented by `duration_ms`; compare with `call_count` for measurement coverage. |
| `max_duration_ms` | Slowest measured call. |

| Integration | Failure observed | Duration observed |
| --- | --- | --- |
| OpenAI | no (tool messages carry no error flag) | no (your app runs the tools) |
| Anthropic | yes: `tool_result.is_error` in the next request of the same answer | no |
| LangChain, LangGraph, Deep Agents | yes: `on_tool_error` or a `ToolMessage` with `status="error"` | yes |
| Claude Agent SDK | yes for client tools (`tool_result.is_error`) | yes for client tools |
| OpenAI Agents SDK | yes for local function tools (the SDK's default failure output) | yes for local function tools |
| Tracing (`product_events=True`) | yes: tool span status `ERROR` | yes |

Hand-instrumented tools report with `interaction.record_tool_call(tool_call_ids=[...], tool_names=[...])` and `interaction.record_tool_result(tool_call_id, error=..., error_type=..., duration_ms=...)`. Tool inputs and outputs are never sent.

## Nested task rollups

Each `ai_task` sends its own `ai_response_received`; nothing is added into the parent's totals, so summing every event of a run tree counts each call once. A nested task sets `parent_interaction_id` to the interaction that started it (and keeps its `conversation_id`), so `interaction_id` and `parent_interaction_id` form the tree. Per-step totals for one run, in SQL over the `ai_response_received` table:

```sql
WITH RECURSIVE run_tree AS (
  SELECT interaction_id FROM ai_response_received WHERE interaction_id = '<root interaction_id>'
  UNION ALL
  SELECT r.interaction_id
  FROM ai_response_received r
  JOIN run_tree t ON r.parent_interaction_id = t.interaction_id
)
SELECT r.task_name,
       COUNT(*)              AS runs,
       SUM(r.total_tokens)   AS total_tokens,
       SUM(r.total_cost_usd) AS total_cost_usd
FROM ai_response_received r
JOIN run_tree t ON r.interaction_id = t.interaction_id
GROUP BY r.task_name;
```

Drop the `GROUP BY` for the whole run's total. `parent_tool` in `tool_breakdown` is nesting inside one interaction (a subagent's tools under the tool that launched it), not this cross-interaction tree.

## `ai_user_action`

```json
{
  "conversation_id": "7d1f3c2a-9b4e-4c8d-a6f1-2e5b8c9d0a3f",
  "interaction_id": "0b6e2f4a-3c1d-4e7f-9a8b-5c6d7e8f9a0b",
  "action_type": "feedback_given",
  "action_details": {"feedback_type": "thumbs", "feedback_value": true}
}
```

`action_type` is one of `feedback_given`, `feedback_retracted`, `copied_response`, `shared`, `reported`, `regenerated` (another value is sent with a warning). `action_details.feedback_type` and `feedback_text` must be strings; a value of another type is dropped with a warning. `feedback_text` is sent only with content capture on (the active interaction's setting wins over the global one), masked. An empty `action_details` is omitted.

## `ai_interaction_classified`

Sent by the [intent classifier](../README.md#intent-classification), after `ai_response_received`.

```json
{
  "conversation_id": "7d1f3c2a-9b4e-4c8d-a6f1-2e5b8c9d0a3f",
  "interaction_id": "0b6e2f4a-3c1d-4e7f-9a8b-5c6d7e8f9a0b",
  "feature": "support_chat",
  "trigger": "user",
  "intent": "refund_request",
  "outcome": "resolved",
  "classifier": "model",
  "classifier_model": "claude-haiku-4-5",
  "classifier_duration_ms": 640,
  "classifier_cost_usd": 0.00042
}
```

| Property | Value |
| --- | --- |
| `intent` | One of the configured `intents`, else `other`. |
| `outcome` | One of `outcomes`, else `unclear`. |
| `intent_summary` | Opt-in: one sentence of at most 25 words and 280 characters on what the user tried to do, masked, withheld when it still matches a sensitive pattern. Treat it as personal data. |
| `classifier` | `model` or `custom` (your `classify` function). |
| `classifier_model`, `classifier_duration_ms` | The classifier's own model and latency. |
| `classifier_cost_usd` | Only when the classifier model is priced. Never added to `total_cost_usd`. |

The envelope (IDs, `trigger`, run fields, identity, `context`) is the interaction's.

- **Labels.** `intent` is one of `intents`, else `other`; `outcome` one of `outcomes`, else `unclear`. They share names with the app-set `intent` / `outcome`, so queries can coalesce them.
- **Input.** The prompt, the final answer, the tool names (never arguments or results) and the most recent earlier messages, within a fixed 12,000-character budget. The text goes only to your own provider.
- **Isolation and cost.** One extra small model call per answer, on your key, never tracked as an AI event or counted in the interaction. `classifier_cost_usd` is sent when the classifier model is priced.
- **Async clients** run on the event loop that ends the interaction. Where no loop runs (a sync route in a thread pool, a worker), the classification is skipped with a warning: use a sync client there.
- **No text.** An interaction with neither prompt nor answer text is skipped; the first one logs a warning (classification needs prompt or answer text).
- **Failures and load.** A timeout, unparseable reply or a `classify` that raises sends nothing; the first of each kind logs a warning. 16 classifications run at once and 1,000 wait; beyond that, work is dropped with a warning (at most once a minute). An invalid `classifier` logs a warning and leaves classification off.

## `ai_llm_response_received`

Off by default (`configure(emit_llm_calls=True)`). One per model call, for debugging; totals belong on `ai_response_received`, so do not sum both.

```json
{
  "conversation_id": "7d1f3c2a-9b4e-4c8d-a6f1-2e5b8c9d0a3f",
  "interaction_id": "0b6e2f4a-3c1d-4e7f-9a8b-5c6d7e8f9a0b",
  "provider": "openai",
  "model": "gpt-4.1-mini",
  "input_tokens": 25,
  "output_tokens": 12,
  "total_tokens": 37,
  "cached_input_tokens": 0,
  "cost_usd": 0.00003025,
  "response_id": "chatcmpl-9x2...",
  "finish_reason": "tool_calls"
}
```

The Claude Agent SDK reports usage per model, not per call, so there it sends one per model.

## Declared tool events

Events you name in `configure(event_rules=...)`. Each call of a named tool sends its event once: when its result or outcome is known, else when the interaction ends.

| Property | Value |
| --- | --- |
| `tool_name` | The tool's name. |
| `tool_call_id` | The provider's tool call ID, when the call has one. |
| `tool_status` | `success`, `error` or `unknown` (what each integration observes: see [`tool_breakdown`](#tool_breakdown)). |
| `tool_duration_ms` | Measured execution time, rounded; only when measured. |
| `agent_name` | The agent that made the call, when known. |
| envelope | `conversation_id`, `interaction_id`, `feature`, `trigger`, run fields, identity and `context`, like the standard events. |
| custom | What `properties(args, result)` returns, minus SDK-owned names. |

A `properties()` that raises still sends the event without custom properties; a `when()` that raises sends nothing. A tool result arrives with the next model request, so a call made outside an interaction (or one model call per HTTP request) ends before its result is seen: `tool_status: unknown`, `result=None`.

## `context.wrapperLibrary`

Every event carries `context.wrapperLibrary` next to the RudderStack client's `context.library`:

```json
{
  "library": {"name": "analytics-python", "version": "2.1.9"},
  "wrapperLibrary": {"name": "rudderstack-ai", "version": "<version>", "integration": "openai", "specVersion": "0.2.0"}
}
```

`integration` is the first integration that reported into the interaction: `openai`, `anthropic`, `langchain`, `claude-agent-sdk`, `tracing` (calls from spans), or `manual` (`track_action`, hand-recorded calls). A library built on top of this one can set its own tag with `context={"wrapperLibrary": {...}}`; it is nested as `wrapperLibrary.wrapperLibrary`. A `context` given to an interaction or `track_action` replaces the `ai_context` one for those events.

## Cost

No price table ships with the package. Cost is resolved in this order:

1. **Framework-reported**: the Claude Agent SDK's `total_cost_usd` / per-model `costUSD` (minus the previous turn's usage on a multi-turn session).
2. **Your prices**: `register_price()`, `register_prices()` or `configure(prices=...)`, in USD per 1M tokens. A name matches a model exactly (case-insensitive) or followed by a version suffix (`-2025-04-14`, `-20251001`, `-0613`, `-v2`, `:0`, `@20241022`, `-latest`): `gpt-4.1-mini` prices `gpt-4.1-mini-2025-04-14`, and `gpt-4o` never prices `gpt-4o-mini`. The longest match wins, and a price registered with `provider=` beats one for any provider.
3. **None**: the event carries tokens only.

```python
from rudderstack.ai import register_price

register_price(
    "claude-haiku-4-5",
    input_per_mtok=1.00,  # your rates
    output_per_mtok=5.00,
    cached_input_per_mtok=0.10,  # cache reads; default: the input rate
    cache_write_per_mtok=1.25,  # default: the input rate
    cache_write_1h_per_mtok=2.00,  # Anthropic one-hour cache writes; default: cache_write_per_mtok
    provider="anthropic",
)
```

`register_price` raises `ValueError` for an empty model name or a negative, infinite or NaN rate; `clear_prices()` empties the registry; `estimate_cost(provider, model, input_tokens, output_tokens, ...)` returns what the SDK would charge for a call, or `None`.

The SDK never sends a cost it does not know: an unpriced, failed or cancelled call keeps its tokens but has no `cost_usd` and adds nothing to the totals. `total_cost_usd` is sent only when every successful call was priced, so a partial total never understates spend. Costs are rounded half-up to 8 decimals.

## Warehouse column types

RudderStack warehouse destinations create a column with the type of the first value they load and never change it: a whole number (a real cost of `0` from a free model) makes an integer column, and later decimal costs in it are truncated. A tracking plan validates events but does not set column types.

1. **Before the first events**, create the tables from the catalog: `rudder-cli validate -l spec/rudderstack-catalog`, then `rudder-cli apply -l spec/rudderstack-catalog`, and connect the tracking plan to your source.
2. **Fix a cost column that is already an integer** (`total_cost_usd`, `cost_usd`, `classifier_cost_usd`), then let RudderStack pick up the change (it caches the warehouse schema for up to 12 hours). Costs already loaded lost their decimals; replay them from the source if you need them.

| Warehouse | Fix |
| --- | --- |
| PostgreSQL | `ALTER TABLE ai_response_received ALTER COLUMN total_cost_usd TYPE double precision;` |
| BigQuery | `ALTER TABLE ai_response_received ALTER COLUMN total_cost_usd SET DATA TYPE NUMERIC;` |
| ClickHouse | `ALTER TABLE ai_response_received MODIFY COLUMN total_cost_usd Nullable(Float64);` |
| Snowflake, Redshift, Databricks | Types cannot change in place: add a `double precision` / `DOUBLE` column, copy the values, drop the old column and rename the new one. |
