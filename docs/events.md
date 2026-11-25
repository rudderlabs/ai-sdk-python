# Events reference

All events are RudderStack `track` calls. The JSON Schema is [`spec/ai-events-v0.4.schema.json`](../spec/ai-events-v0.4.schema.json); [`spec/rudderstack-catalog/`](../spec/rudderstack-catalog) holds the same events as a RudderStack data catalog and tracking plan. Conformance is pinned by [`spec/fixtures/conformance-v0.4.json`](../spec/fixtures/conformance-v0.4.json).

Every event's `properties` stay within 30,000 serialized bytes, since RudderStack rejects an event over 32 KiB. An event over that budget first drops `output_text` and `output_tool_calls` that overflow without the input, then shortens a call's `input_messages` (oldest after the system prompt), then loses its captured text (`output_text`, `output_tool_calls`, `response_text`, `prompt_text`, `action_details.feedback_text`), then `tool_breakdown` and `usage_breakdown` entries from the end, so its metrics still arrive. A [declared tool event](#declared-tool-events) over it (on chat integrations or an MCP server) is sent without its `properties()` output. The budget covers the `mcp_*` events too.

- [Common properties](#common-properties)
- [`ai_user_prompt_created`](#ai_user_prompt_created)
- [`ai_response_received`](#ai_response_received)
- [`tool_breakdown`](#tool_breakdown)
- [`ai_user_action`](#ai_user_action)
- [`ai_interaction_classified`](#ai_interaction_classified)
- [`ai_interaction_scored`](#ai_interaction_scored)
- [`ai_llm_response_received`](#ai_llm_response_received)
- [Declared tool events](#declared-tool-events)
- [MCP server events](#mcp-server-events)
- [`context.wrapperLibrary`](#contextwrapperlibrary)
- [Cost](#cost)
- [Warehouse column types](#warehouse-column-types)

`ai_otel_span` (tracing) is described in [tracing.md](tracing.md#ai_otel_span).

## Common properties

Every event has `conversation_id` and `interaction_id`, plus `feature` and `surface` when set. IDs the SDK mints are UUID v4 strings; IDs you pass are used as given. With `one_shot=True` and no explicit or context `conversation_id`, a one-shot feature uses its `interaction_id` as `conversation_id`. The default still mints a separate conversation ID. Optional properties are sent only when set, never as `null` or an empty value, except unknown `provider` and `model` on `ai_llm_response_received`, which are `null`. The schema's `source`, `prompt_source`, `suggestion_id`, `prompt_length`, `agent_name` and `mode` (on the prompt), `context_item_count`, `context_item_types`, `client_error_kind` and `time_to_first_render_ms` belong to client copies of the events, sent by a web or mobile app; the SDK never sends them. Client-only events (assistant, conversation, suggestion, feedback-request, agent-selection and limit events, and tool events for tools the client runs) are in [`spec/ai-client-events-v0.2.schema.json`](../spec/ai-client-events-v0.2.schema.json).

An event kept by [sampling](events.md#sampling) also carries `sample_rate`, `ai_*` and `mcp_*` alike.

`userId` / `anonymousId` come from the interaction, `ai_context` or the request's cookies ([Identity](api.md#identity)). An event without either is sent with `anonymousId: "ai_system"`.

`surface` is where the user met the AI: `web`, `mobile`, `slack`, `teams`, `email`, `chatgpt_app`, `claude_app`, `ide`, `api` or `other`. Set it on `ai_context`, `ai_interaction`, `start_interaction`, `ai_task`, `track_action` or `track_score`; the SDK cannot tell. An interaction's own value wins over the context's, and an invalid one is not sent (with a warning).

**Run fields** (on the prompt, per-call and response events; `ai_user_action` carries `account_id` and `on_behalf_of`):

| Property | Notes |
| --- | --- |
| `account_id` | Customer, workspace or tenant the work is for. A property only: no group call is made. |
| `on_behalf_of` | The person who requested or owns the work. Not the actor: `userId` stays unset on `ai_task` runs. |
| `trigger_source` | Why the run started: `schedule`, `webhook`, `slack`, `queue`, `agent`, `api`, `user`, or your own value. |
| `trigger_event_id` | The ID of the update that started the run, e.g. the `event_id` of an MCP Events delivery (with `trigger_source="mcp_event"`). |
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

Optional: `input_method`, `intent` (set before the first model call), `attachment_count` and `attachment_types` (`image`, `audio`, `video`, `pdf`, or `file` for anything else; each kind once; never names or content), `prompt_text` (content capture only, masked).

## `ai_response_received`

- **One event per answer segment.** However many model calls, agents and tool steps an answer takes, you get one `ai_response_received` with its totals: tokens, cost, latency, models, tool calls, status. The prompt, the answer and later feedback share an `interaction_id`; every event carries `conversation_id`.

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
  "total_cache_write_tokens": 0,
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
      "cache_write_tokens": 0,
      "error_count": 0,
      "total_tokens": 84,
      "cost_usd": 0.000063
    }
  ],
  "trace_id": "lf-trace-91b2"
}
```

| Property | Notes |
| --- | --- |
| `response_status` | `success`, `error`, `timeout`, `cancelled`, `paused` (the run waits for something outside it; see `pause_reason`) or `incomplete` (it stopped at a cap: max turns, the output-token limit, a cost budget; `error_type` names it). The last call decides: a failed call followed by a successful retry is `success`; a last answer cut off at the output-token limit (Chat Completions `finish_reason` `length`, Responses `incomplete_details.reason` `max_output_tokens`, Anthropic and Claude Agent SDK `stop_reason` `max_tokens`, Bedrock Converse `stopReason` `max_tokens`, Gemini `MAX_TOKENS`) is `incomplete` with `error_type` `length`, and a filtered one (`finish_reason` `content_filter`, which Bedrock `guardrail_intervened` / `content_filtered` and Gemini `SAFETY`, `RECITATION`, `PROHIBITED_CONTENT`, a blocked prompt and the like become) is `error` with `error_type` `content_filter`; either call stays priced. An exception leaving `ai_interaction` sets it from the exception. A stream closed before it completed is `cancelled`. |
| `pause_reason` | With `paused` only: `approval` (OpenAI Agents SDK interruptions), `human_input` (LangGraph `interrupt()`), `deferred_tool` (Claude Agent SDK deferred tool), `auth_required` or `other` (the default). The resumed run reports the same `interaction_id` without a new prompt event. |
| `error_type` | On non-success: `rate_limit` (every HTTP 429, including OpenAI's `insufficient_quota`), `timeout` (also HTTP 408 and 504), `cancelled`, `auth_error`, `invalid_request`, `connection_error`, `api_error` (the provider or its API failed), `app_error` (the turn failed in the app's own code, with no model call failing: an error the SDK cannot tie to a provider), or an integration value: `length` (also when the OpenAI SDK's `parse()` raises on it), `max_turns` (Claude Agent SDK, OpenAI Agents SDK) and `max_budget_usd` (Claude Agent SDK), all three `incomplete`; `content_filter`, `guardrail_trip` (OpenAI Agents SDK), the Claude Agent SDK's `during_execution` and `max_structured_output_retries`, and `no_result` (its CLI exited without a result). A generic `error` / `app_error` outcome marker preserves the latest unresolved provider failure's status and error type; a more specific error or a non-error app status still overrides it. A successful later call clears the earlier failure. An error from a retry wrapper (tenacity's `RetryError`) or one raised while handling another maps to the error behind it. |
| `client_disconnected` | `true` when a bound stream was closed or cancelled before it finished, the ASGI middleware saw the client disconnect, or `end(client_disconnected=True)`; never sent as `false`. Not a status. |
| `end_reason` | Set only when the SDK ended the interaction itself, always with `response_status: incomplete`: `ttl_expired` when it stayed open longer than `limits.interaction_ttl_ms` (default one hour), `shutdown` when `shutdown()` found it still open. Calls recorded before keep their usage. |
| `trigger` | `user`, or `system` for `ai_task` runs and calls without identity. |
| `primary_model`, `primary_provider` | The model set with `set_primary_model()`, else the last successful call's (the main agent's for the Claude Agent SDK); when no call succeeded, the last attempted call's. Claude model names strip cloud/vendor prefixes, deployment versions and snapshot dates (including Vertex `@` dates); `claude-sonnet-5` and `claude-sonnet-5-5` remain distinct. Pricing and usage snapshots retain deployed IDs. OpenAI and Gemini names are unchanged. See [Providers](#providers). |
| `latency_ms`, `time_to_first_token_ms` | From the start of the interaction. |
| `llm_call_count`, `tool_call_count` | `tool_call_count` counts every tool the model invoked, provider-hosted ones included (Anthropic `server_tool_use` / `mcp_tool_use`, OpenAI Responses `web_search_call`, `file_search_call`, `code_interpreter_call`, `mcp_call`...; Gemini `executable_code` parts as `code_execution`). A tool call seen by two integrations counts once (by its tool call ID). |
| `total_input_tokens`, `total_output_tokens`, `total_tokens` | Input includes cached and cache-write tokens, for every provider. A `cancelled` answer with no recorded call has no token totals (its usage is unknown). |
| `total_cached_input_tokens` | Cache reads. |
| `total_cache_write_tokens` | Cache writes. This is additive detail; writes remain included in `total_input_tokens`. |
| `total_reasoning_tokens` | The reasoning or thinking tokens the provider reported: OpenAI `reasoning_tokens` (Chat Completions and Responses, OpenAI-compatible gateways and LiteLLM when they send it, the OpenAI Agents SDK), Gemini `thoughts_token_count`, Anthropic `output_tokens_details.thinking_tokens` (extended thinking), Claude Agent SDK `modelUsage` `thinkingTokens`, and LangChain's reasoning counts. Part of the output tokens, so totals and cost already include them. A reported `0` is sent; a call without a separate count (Anthropic without `thinking_tokens`, Bedrock, a Claude Agent SDK CLI that does not record it) has no field: the SDK never estimates one. Sums the calls that reported one. `usage_breakdown` entries and `ai_llm_response_received` carry `reasoning_tokens` by the same rule. |
| `total_cost_usd` | Sum of the priced calls; sent only when every successful call was priced. See [Cost](#cost). |
| `usage_breakdown` | One entry per agent, call purpose, provider, model, requested model and service tier. `call_count`, the token fields and `cost_usd` sum to the matching totals; `error_count` counts failed calls, retries included. Entries also carry `requested_model` (the model the app asked for, when a router or fallback served another one; not for a dated version of it), `service_tier`, `cache_write_1h_tokens` (Anthropic one-hour cache writes), `server_tool_call_count` and `server_tool_cost_usd` when there are any (see [Cost](#cost)); `ai_llm_response_received` carries the same per call. How agents are named: [multi-agent](events.md#multi-agent). |
| `tool_breakdown` | Opt-in; see below. |
| `intent`, `outcome`, `trace_id` | Set by your app (`set_intent()`, `set_outcome()`, `set_trace_id()`), free-form strings. `trace_id` is sent only when you pass one (`trace_id=`, `set_trace_id()`) or opt in to taking it from spans with the [tracing span processor](tracing.md#joined-to-the-product-events)'s `link_trace_id=True`. A value you pass always wins. |
| `response_text` | Content capture only, masked. |
| custom | `interaction.end(extra_properties=...)` adds your own properties; SDK-owned names are ignored. |

Client `ai_response_received` copies accept `incomplete` when the app rendered a partial terminal answer. Preserve the server status on that rendered copy; a client that closed before observing the answer cannot report it. The additive enum change keeps the client schema filename at v0.2, following the existing spec versioning convention.

### Providers

`provider` and `primary_provider` use OpenTelemetry `gen_ai.provider.name` values: `openai`, `anthropic`, `aws.bedrock` (Bedrock), `gcp.gemini` (Google Gen AI with the Gemini API) or `gcp.vertex_ai` (Google Gen AI with a Vertex AI client), `azure.ai.openai`, and so on. A `provider` you pass to a wrapper is sent as given. Framework labels are normalised with the shared table, [`spec/fixtures/providers-v0.1.json`](../spec/fixtures/providers-v0.1.json) (`google_genai` → `gcp.gemini`, `bedrock` → `aws.bedrock`, `mistralai` → `mistral`). No integration sends the pre-0.5.0 labels `google` and `google.vertex`; they remain only as price aliases (see [Cost](#cost)). A gateway or router call (`openrouter`, `litellm`, `gateway`) whose served model has a vendor prefix (`openai/gpt-4o`) is reported under that vendor (`openai`); Claude `model` values use the canonical family name; other models keep the full served name.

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
| OpenAI | yes: top-level boolean `successful: false` ([tool output failures](integrations.md#tool-output-failures)) | no (your app runs the tools) |
| Anthropic | yes: `tool_result.is_error` in the next request of the same answer | no |
| Bedrock Converse | yes: `toolResult.status` `error` in the next request of the same answer | no |
| Google Gen AI | yes: a `function_response` with an `error` key in the next request of the same answer | no |
| LiteLLM | yes: top-level boolean `successful: false` ([tool output failures](integrations.md#tool-output-failures)) | no (your app runs the tools) |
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

```python
def feedback(user_id: str, chat_id: str, interaction_id: str, thumbs_up: bool) -> None:
    track_action(
        "feedback_given",
        interaction_id=interaction_id,
        conversation_id=chat_id,
        user_id=user_id,
        action_details={"feedback_type": "thumbs", "feedback_value": thumbs_up},
    )
```

Return `interaction.id` with the answer, then report what the user did with it through `track_action()` ([quick start](../README.md#quickstart)). Action types: `feedback_given`, `feedback_retracted`, `feedback_dismissed`, `copied_response`, `shared`, `exported`, `reported`, `regenerated`, `accepted`, `rejected`, `edited` (the user kept an AI suggestion unchanged, discarded it, or kept it after changing it) and `clicked_through` (with `card_kind` / `target_type` in `action_details`). `feedback_retracted` clears the interaction's feedback, so the latest `feedback_given` / `feedback_retracted` per `interaction_id` is the final state. `conversation_id` is required (argument or `ai_context`); without it the event is dropped with a warning. For a one-shot interaction, pass its ID as both. `feedback_text` is sent only with content capture on. When the client app (web or mobile) sends its own copy (`source: client`), `configure(server_feedback=False)` turns the server copy off.

```json
{
  "conversation_id": "7d1f3c2a-9b4e-4c8d-a6f1-2e5b8c9d0a3f",
  "interaction_id": "0b6e2f4a-3c1d-4e7f-9a8b-5c6d7e8f9a0b",
  "action_type": "feedback_given",
  "action_details": {"feedback_type": "thumbs", "feedback_value": true}
}
```

`action_type` is one of `feedback_given`, `feedback_retracted`, `feedback_dismissed`, `copied_response`, `shared`, `exported`, `reported`, `regenerated`, `accepted`, `rejected`, `edited`, `reverted` (the user kept an AI suggestion unchanged, discarded it, kept it after changing it, or undid an accepted suggestion) or `clicked_through` (another value is sent with a warning). `exported` uses `action_details.destination`, a snake_case label such as `download`, `dashboard`, `agent` or `ide` (1-64 ASCII characters: a lowercase letter first, then lowercase letters, digits or underscores). `feedback_retracted` clears the feedback: the latest `feedback_given` or `feedback_retracted` per `interaction_id` is the final state. `track_action` needs `interaction_id` and a `conversation_id` (its own or `ai_context`'s); without them the event is dropped with a warning. `action_details.feedback_type`, `feedback_text`, `card_kind` and `target_type` (for `clicked_through`; never a URL) must be non-empty strings; any other value is dropped with a warning. `feedback_text` is sent only with content capture on (the active interaction's setting wins over the global one), masked. An empty `action_details` is omitted. `surface` falls back to `ai_context`. The server copy never carries `source`; when the browser sends its own (`source: client`), `configure(server_feedback=False)` stops `track_action`.

## `ai_interaction_classified`

Opt-in. After each answer, your own model client labels the interaction with one of your intents and an outcome, sent as one `ai_interaction_classified`. Nothing waits for it. `intent` can always be `other` and `outcome` `unclear` (an off-list or missing label), even when your lists leave them out. To send labels from your own pipeline (any interaction, including errored ones), call `track_classification(interaction_id=..., conversation_id=..., intent=..., outcome=...)`: [details](events.md#send-your-own-classification).

```python
import anthropic

rudderstack.ai.configure(
    classifier={
        "client": anthropic.Anthropic(),  # or AsyncAnthropic, OpenAI, AsyncOpenAI: your key, your provider
        "model": "claude-haiku-4-5",
        "intents": ["refund_request", "order_status", "bug_report"],
        "outcomes": ["resolved", "partial", "unresolved", "escalated", "unsupported", "unclear"],  # optional; the default
        "intent_summary": False,  # optional: a one-sentence masked summary
        "timeout_ms": 5000,  # optional
    }
)
# Or your own function (sync or async; it receives a rudderstack.ai.Turn): {"classify": fn, ...}
```

One label per interaction you open (`ai_interaction`, `start_interaction`) that succeeded; errors and cancelled answers are skipped. Interactions an integration opens on its own are not classified: a wrapped call outside any interaction, a LangChain run outside one, a `tracked_query` turn outside one. To label them, wrap the request in `ai_interaction`, or pass `classify=True` to `tracked_query` / `tracked_messages` / `record_claude_result`. Tasks: `ai_task(..., classify=True)`. Opt one interaction out with `ai_interaction(classify=False)`. `flush()` / `aflush()` wait for pending classifications before flushing. Labels, input, cost, async clients, failures and limits: [docs/events.md](events.md#ai_interaction_classified).

Sent by the [intent classifier](events.md#ai_interaction_classified), after `ai_response_received`, or by your own code with [`track_classification()`](#send-your-own-classification).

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
| `outcome` | One of `outcomes` (default `resolved`, `partial`, `unresolved`, `escalated`, `unsupported`, `unclear`), else `unclear`. |
| `intent_summary` | Opt-in: one sentence of at most 25 words and 280 characters on what the user tried to do, masked, withheld when it still matches a sensitive pattern. Treat it as personal data. |
| `classifier` | `model` or `custom` (your `classify` function). |
| `classifier_model`, `classifier_duration_ms` | The classifier's own model and latency. |
| `classifier_cost_usd` | Only when the classifier model is priced. Never added to `total_cost_usd`. |

The envelope (IDs, `trigger`, run fields, identity, `context`) is the interaction's.

- **Labels.** `intent` is one of `intents`, else `other`; `outcome` one of `outcomes`, else `unclear`. So `other` and `unclear` are always possible values, even when they are not in your lists: handle them in queries and dashboards. They share names with the app-set `intent` / `outcome`, so queries can coalesce them.
- **Which interactions.** One classification per interaction you open (`ai_interaction`, `start_interaction`) that succeeded. Interactions an integration opens on its own are not classified: a wrapped call outside any interaction, a LangChain handler run outside one, a `tracked_query` or `tracked_run` turn outside one; to label them, wrap them in `ai_interaction`, or pass `classify=True` to `tracked_query` / `record_claude_result` or `tracking={"classify": True}` to `tracked_run`. Off inside `ai_task` unless `ai_task(..., classify=True)`; `ai_interaction(classify=False)` turns it off for one interaction.
- **Input.** The prompt, the final answer, the tool names (never arguments or results) and the most recent earlier messages, within a fixed 12,000-character budget. The text goes only to your own provider.
- **Isolation and cost.** One extra small model call per answer, on your key, never tracked as an AI event or counted in the interaction. `classifier_cost_usd` is sent when the classifier model is priced.
- **Async clients** run on the event loop that ends the interaction. Where no loop runs (a sync route in a thread pool, a worker), the classification is skipped with a warning: use a sync client there.
- **No text.** An interaction with neither prompt nor answer text is skipped; the first one logs a warning (classification needs prompt or answer text).
- **Failures and load.** A timeout, unparseable reply or a `classify` that raises sends nothing; the first of each kind logs a warning. 16 classifications run at once and 1,000 wait; beyond that, work is dropped with a warning (at most once a minute). An invalid `classifier` logs a warning and leaves classification off.

### Send your own classification

When your own pipeline labels turns (a post-turn summarizer, a judge that also covers errored or cancelled turns), send the label with `track_classification()`:

```python
from rudderstack.ai import track_classification

track_classification(
    interaction_id=interaction_id,
    conversation_id=conversation_id,
    intent="refund_request",
    outcome="resolved",
    intent_summary="Asked for a refund on a damaged order.",
    classifier="custom",
    classifier_model="claude-haiku-4-5",
    classifier_duration_ms=640,
    classifier_cost_usd=0.00042,
)
```

- **Required:** `interaction_id`, `conversation_id` (or `ai_context`'s) and a non-empty `intent`, plus `outcome`. Without the IDs (non-empty strings) or the intent, or with a non-string `outcome`, nothing is sent and the first such call logs a warning. It never raises.
- **Optional:** `intent_summary`, `classifier` (`model` by default, or `custom`; anything else is dropped with a warning), `classifier_model`, `classifier_duration_ms` (non-negative, rounded to an integer), `classifier_cost_usd` (finite, at least 0), `trigger`, and the identity and context options of `track_score()` (`user_id`, `anonymous_id`, `account_id`, `on_behalf_of`, `feature`, `surface`, `agent_version`, `variant`, `analytics`, `context`), each falling back to `ai_context`. An invalid `classifier`, `classifier_duration_ms` or `classifier_cost_usd` is left out (`classifier` defaults to `model`) and the first one logs a warning; an invalid `trigger` or an empty `classifier_model` is left out silently.
- **Labels** follow the configured `classifier` like the hook's: an `outcome` outside `outcomes` (the default list without a classifier) is sent as `unclear`, and with `intents` configured an off-list `intent` as `other`. `intent_summary` is masked, capped at 280 characters and withheld when it still matches a sensitive pattern.
- **Any interaction:** it needs no open interaction, works for ones that errored, were cancelled or have ended, and never changes the interaction's `total_cost_usd`. `sample_rates` apply to it like any event.

## `ai_interaction_scored`

Production evaluation, opt-in: `configure(evaluator=fn)` runs your function after each successful answer, in the background, and sends one `ai_interaction_scored` per score it returns (`{"evaluation_name": "groundedness", "score_value": 0.9, "evaluator": "model"}`). Scores from elsewhere, such as a human review, go through `track_score(interaction_id=..., conversation_id=..., evaluation_name=..., score_value=..., evaluator="human")`. An `explanation` is sent only with content capture on, masked and capped at 280 characters. Details: [docs/events.md](events.md#ai_interaction_scored).

One per score of an answer: from `configure(evaluator=...)` after each successful answer, or from `track_score()` for scores from elsewhere (a human review, an offline judge).

```json
{
  "conversation_id": "7d1f3c2a-9b4e-4c8d-a6f1-2e5b8c9d0a3f",
  "interaction_id": "0b6e2f4a-3c1d-4e7f-9a8b-5c6d7e8f9a0b",
  "feature": "support_chat",
  "trigger": "user",
  "evaluation_name": "groundedness",
  "score_value": 0.82,
  "score_label": "pass",
  "evaluator": "model",
  "sampled": true
}
```

| Property | Value |
| --- | --- |
| `evaluation_name` | What was scored. Required. |
| `score_value`, `score_label` | At least one: a finite number, a non-empty label. |
| `evaluator` | `model` (an LLM judge), `code` (a deterministic check) or `human`. Required. |
| `sampled` | `true` when the interaction was picked by sampling. |
| `explanation` | Content capture only: masked, at most 280 characters. Treat it as personal data. |

```python
from rudderstack.ai import configure, track_score


def judge(turn):  # an EvaluationTurn: prompt, answer, tool_names, history; sync or async
    return {"evaluation_name": "groundedness", "score_value": 0.9, "evaluator": "model"}


configure(evaluator=judge)
track_score(
    interaction_id=iid, conversation_id=cid, evaluation_name="helpfulness", score_value=4, evaluator="human"
)
```

The evaluator runs in the background after `ai_response_received`, for every answer that succeeded (`ai_task` runs too), with a 5-second timeout; it shares the classifier's queue, so `flush()` waits for it. Its own model calls are never tracked. Its scores carry the answer's `context.wrapperLibrary.integration`; `track_score` scores carry `manual`. A score without its required fields is dropped with a warning; an evaluator that raises sends nothing.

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
  "cache_write_tokens": 0,
  "cost_usd": 0.00003025,
  "response_id": "chatcmpl-9x2...",
  "finish_reason": "tool_calls"
}
```

- Always: the interaction's IDs and run fields, `provider` and `model` (`null` when unknown), `input_tokens`, `output_tokens`, `total_tokens`, `cached_input_tokens`, `cache_write_tokens`.
- When known: `agent_name`, `requested_model`, `reasoning_tokens`, `cache_write_1h_tokens`, `service_tier`, `server_tool_call_count`, `server_tool_cost_usd`, `cost_usd`, `response_id`, `finish_reason`, `error_type`.
- `call_index`: the 1-based order of the call in its interaction, across pauses and resumes. A report with `call_count` n takes n places, so the next call starts n later; a call folded past `limits.max_calls_per_interaction` keeps its own number. Always sent (it is not content). `span_id` joins a provider wrapper call to its `ai_otel_span` when `emit_spans=True`. Overflow aggregates omit it. Google GenAI automatic function calling emits one span for the logical request and its AFC turns; only the final product report carries the ID. Python combines those turns in that final call event. Framework integrations do not emit wrapper spans. Separate invocations with the same response ID each emit a span; the deduplicated call event carries the first invocation's ID.
- With both `emit_llm_calls` and `capture_content` (opt-in, personal data): `input_messages` (everything sent on the call: system prompt, history, tool results, in the OpenTelemetry GenAI `[{"role", "parts"}]` shape), `input_truncated`, `output_text` and `output_tool_calls` (`[{"name", "arguments"?}]`, JSON-string arguments parsed). Sent by every provider wrapper and framework integration and by tracing `product_events` spans; with `record_call` pass `input_messages`, `output_text` and `output_tool_calls`. A failed or cut-off call still sends its input and the output that arrived; the schema has no flag for a cut-off output.
- Messages use roles `system`, `user`, `assistant` and `tool`; parts are `text`, `reasoning`, `tool_call` (`id`, `name`, `arguments`), `tool_call_response` (`id`, `response`), `uri` (`modality`, `uri`) and `blob` (`modality`, `mime_type`, never the bytes). Tool definitions are not sent.
- Masking is the same as `prompt_text` (built-ins, then your `redact` hook) on every string in messages and tool arguments. A string over 32,000 code points is shortened first (`input_truncated` true); if the hook fails or drops a string, the whole field (`input_messages` with `input_truncated`, `output_text` or `output_tool_calls`) is left out.
- Size: the event stays within 30,000 bytes. Over it, `output_text` and `output_tool_calls` that fit nowhere go first; then the oldest messages after the leading system messages are dropped (the last message always stays), then the longest string loses its tail; `input_truncated` is true. Calls folded past `max_calls_per_interaction` send no content. Tool results and media remove native bytes: native byte buffers are removed from nested containers after app serializers run (including native object/model fields); cyclic edges are omitted, `data:` URIs become `data:<media type>` and base64 payloads of media objects are dropped; media is `image`, `audio`, `video` or `document`, with `file` parts for provider-held file IDs. A pending call in a pause snapshot keeps its `call_index` and `span_id`; restoring it never replays the span.

Capture accepts any callable `model_dump`, including duck-typed objects. Pydantic v2 uses `model_dump(mode="python", warnings=False)` and v1 uses `.dict()`. Serialization runs before byte stripping, so `@field_serializer` on bytes, bytearray, memoryview and nested byte fields can return text. Raw bytes in the result are stripped; serializer text, including base64 or hex, follows the existing masking and capture controls, with spans on or off. Content capture uses Python-mode serializers; MCP v1 callback conversion also invokes JSON-mode serializers.

Each serializer runs once per value per report: a provider call, tool call or result, manual span, or MCP response. Repeated references in that report share a pass; events, spans and sizes reuse its detached output, so a LangChain or Claude Agent SDK model span and its call event run it once. Streamed chunks run once each as they arrive. OpenAI Agents spans and call events come from separate callbacks, so each runs the serializer for its own report. Pause keeps detached rule outcomes when base includes them; snapshots continue omitting already-sent call and tool content. Later reports serialize the value again and see its current state. Reports retain no new references to app objects. A failing serializer, a failure walking its output, or re-entry while it runs produces JSON `null` for a nested value. A top-level field that does not permit null, including `input_messages`, `output_text` and `output_tool_calls`, is omitted; its fields are never walked and the event is still sent without surfacing an exception to the app.

MCP result content is captured from the response the client received, after it is successfully written; a failed write captures no result content. A layer that replaces the response is captured as delivered when it is middleware above the SDK or a send wrapper ahead of an in-memory stream; a rewrite below any other transport is outside what the SDK can observe. Rules and `classify_tool_error` still get the handler's result. Where the SDK sees only the hand-off to the transport's stream (in-process and custom transports), the write is complete when the stream accepts the response; over stdio and HTTP it waits for the bytes. MCP v1 rule inputs keep base's JSON-mode shape, converted before the write, as in previous versions. Event timestamps and `duration_ms` are the handler's completion time, not the write's.

Callbacks, rules, error classification, request controls and app return values keep base's inputs. Provider content projections and classifier/evaluator text read the resolved view. Manual span attributes at End and span context at start use capture even with content capture off; OTel attribute paths keep their existing byte stripping. Capture runs outside SDK locks inside the existing callback guard: Pause is refused from callbacks; Python's existing End behavior remains.

Known restore limit: JSON restore drops captured content from calls still waiting for a twin; in-process resume retains it. This pre-existing gap is tracked separately.

Known counter limits: serializers an app serializer calls itself, including nested Pydantic dumps, are outside the SDK's count.


A call reported twice (a repeated response ID, or the same call from a wrapper and a span) is sent once. When the other report arrives after the call's event was sent, totals and `usage_breakdown` merge it, but the sent event is not updated. The Claude Agent SDK reports usage per model, not per call, so there it sends one per model.

## Declared tool events

Rules turn tool calls into your own product events (`save_memory` → `memory_captured`), next to the standard events:

```python
rudderstack.ai.configure(
    event_rules={
        "tools": {
            "save_memory": "memory_captured",
            "create_ticket": rudderstack.ai.ToolRule(
                event="ticket_created",
                properties=lambda args, result: {"priority": args.get("priority")},
                when=lambda args, result: result is not None,
            ),
        }
    }
)
```

A rule is an event name or a `ToolRule` (or a mapping with `event`, `properties`, `when`). `args` is what the model passed (decoded JSON), `result` what the tool returned or your app sent back to the model, `None` when unseen. Each call sends its event once, when its result is known or when the interaction ends (`tool_status: unknown`). Wrap the whole tool loop in one `ai_interaction` to get results. Names starting with `ai_` or `mcp_` are reserved; a malformed rule raises at `configure()`.

Events you name in `configure(event_rules=...)`. Each call of a named tool sends its event once: when its result or outcome is known, else when the interaction ends.

`args` is the call's arguments as the integration saw them (JSON text is parsed); `result` is what the integration saw of the tool's output. Neither is sent unless `properties(args, result)` returns it. What `properties` returns is sent unmasked: pass free text, such as a user's comment, through [`mask_text`](api.md#privacy-and-masking) first.

| Property | Value |
| --- | --- |
| `tool_name` | The tool's name. |
| `tool_call_id` | The provider's tool call ID, when the call has one. |
| `tool_status` | `success`, `error`, `denied` or `unknown` (what each integration observes: see [`tool_breakdown`](#tool_breakdown)). |
| `tool_duration_ms` | Measured execution time, rounded; only when measured. |
| `agent_name` | The agent that made the call, when known. |
| envelope | `conversation_id`, `interaction_id`, `feature`, `trigger`, run fields, identity and `context`, like the standard events. |
| custom | What `properties(args, result)` returns, minus SDK-owned names. |

A `properties()` that raises still sends the event without custom properties; a `when()` that raises sends nothing. A tool result arrives with the next model request, so a call made outside an interaction (or one model call per HTTP request) ends before its result is seen: `tool_status: unknown`, `result=None`.

## MCP server events

An MCP server wrapped with `rudderstack.ai.mcp.wrap_mcp_server` sends its own events, tagged `integration: "mcp"`: `mcp_client_seen`, `mcp_tool_called`, `mcp_elicitation_completed`, `mcp_resource_read`, `mcp_prompt_used`, `mcp_feedback_submitted` (opt-in), `mcp_capability_requested` (deprecated; use `feedback_requests` / FeedbackRequests), declared tool events from its own `event_rules`, and, with the experimental MCP Events helpers, `mcp_event_subscription_changed` and `mcp_event_delivered`. They follow the same 30,000-byte budget. Fields, options and how each signal is derived: [docs/mcp.md](mcp.md#events).

## `context.wrapperLibrary`

Every event carries `context.wrapperLibrary` next to the RudderStack client's `context.library`:

```json
{
  "library": {"name": "analytics-python", "version": "2.1.9"},
  "wrapperLibrary": {"name": "rudderstack-ai", "version": "<version>", "integration": "openai", "specVersion": "0.4.0"}
}
```

`integration` is the first integration that reported into the interaction: `openai`, `anthropic`, `bedrock`, `google-genai`, `langchain`, `claude-agent-sdk`, `openai-agents`, `litellm`, `mcp` (MCP server events), `tracing` (calls from spans), or `manual` (`track_action`, `track_score`, hand-recorded calls). A library built on top of this one can set its own tag with `context={"wrapperLibrary": {...}}`; it is nested as `wrapperLibrary.wrapperLibrary`. A `context` given to an interaction or `track_action` replaces the `ai_context` one for those events.

## Cost

No price table ships with the package. Cost is resolved in this order:

1. **Framework- or gateway-reported**: the Claude Agent SDK's `total_cost_usd` / per-model `costUSD` (minus the previous turn's usage on a multi-turn session); OpenRouter's and a LiteLLM proxy's `usage.cost`, the LiteLLM proxy's `x-litellm-response-cost` header, and the LiteLLM SDK's `response_cost`. A reported cost counts only as a finite number `>= 0` or a decimal string of one, and then wins over your prices.
2. **Your prices**: `register_price()`, `register_prices()` or `configure(prices=...)`, in USD per 1M tokens. A name matches a model exactly (case-insensitive) or followed by a version suffix (`-2025-04-14`, `-20251001`, `-0613`, `-v2`, `:0`, `@20241022`, `-latest`): `gpt-4.1-mini` prices `gpt-4.1-mini-2025-04-14`, and `gpt-4o` never prices `gpt-4o-mini`. A router's vendor-prefixed name (`openai/gpt-4o`) also matches by its last segment. The longest match wins; on a tie, a price registered for the call's provider beats one for its alias (`google` prices `gcp.gemini`, `google.vertex` prices `gcp.vertex_ai`), which beats one for any provider; then the full name beats the shortened one. Bedrock inference-profile and vendor prefixes and Azure deployment names: [Cloud model IDs and pricing](events.md#cloud-model-ids-and-pricing).
3. **None**: the event carries tokens only.

Registered prices also apply, per call:

- **Service tier.** `service_tier` is what the provider reports, normalised: OpenAI `default`/`auto` are `standard`, `priority` is `fast`, `scale` is `other`; Anthropic `priority` (committed capacity) is `other`, fast mode (`usage.speed`) is `fast`; any unknown tier is `other`. `tier_multipliers={"batch": 0.5, "flex": 0.5, "fast": 2}` scales the token cost; a tier without one costs 1x.
- **Long context.** `long_context={"threshold_tokens": 200_000, "input_per_mtok": ..., "output_per_mtok": ...}` prices every token of a call with more input tokens than the threshold; its cache rates default to its own input rate. The tier multiplier still applies.
- **Server tools.** Provider-hosted tools billed per call are counted by kind (Anthropic `usage.server_tool_use`, OpenAI Responses `web_search_call`, `file_search_call`, `code_interpreter_call`, `image_generation_call`). `server_tool_per_call={"web_search": 0.01}` adds their fees to the cost, as `server_tool_cost_usd`, only when every kind the call used has a fee. A provider- or framework-reported cost gets no fees added.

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

`register_price` raises `ValueError` for an empty model name, a negative, infinite or NaN rate, multiplier or fee, an unknown tier or an invalid `long_context`; `clear_prices()` empties the registry (the Azure deployment mapping stays); `estimate_cost(provider, model, input_tokens, output_tokens, ...)` returns what the SDK would charge for a call, or `None`.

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

Client events for web and mobile SDKs, including additions since v0.4: [client-events.md](client-events.md).

## Paused segments and ai_task_started

Since v0.4. Every pause emits `ai_response_received` with `response_status: paused`, `pause_reason` and that segment's totals. Resumes share the same `interaction_id`. Only the final answer includes `pause_count` (positive integer) and `total_paused_ms` (nonnegative integer, excluded from segment latency). Summing segment tokens and costs counts each call once. Client copies may report a rendered `paused` status; usage and pause counters remain server-owned.

`configure(emit_task_started=True)` optionally emits `ai_task_started` before a new task's work. Properties: `conversation_id`, `interaction_id`, `task_name`, supplied `trigger_source` and `parent_interaction_id`, plus background fields. It is off by default and never emitted on a resume. The initial integration is `manual`. A started run without a final answer is in flight or abandoned; a paused answer identifies a wait.

See [Pauses and resumes](api.md#pauses-and-resumes) and the [shared contract](../spec/PAUSE-RESUME.md).

### Cloud model IDs and pricing

No prices ship with the SDK, and cloud providers name models their own way. A registered base-model price also covers:

- Bedrock model IDs (provider `aws.bedrock` only): a leading cross-region inference profile (`us.`, `us-gov.`, `eu.`, `apac.`, `jp.`, `au.`, `in.`, `global.`) and then the vendor prefix (`anthropic.`, `amazon.`, `meta.`...) are stripped for the lookup, so `claude-sonnet-4-5` prices `us.anthropic.claude-sonnet-4-5-20250929-v1:0` and `nova-pro` prices `amazon.nova-pro-v1:0`.
- Vertex AI revisions: `claude-sonnet-4-5@20250929` matches `claude-sonnet-4-5` through the usual version-suffix rule.
- Gemini: every integration reports `gcp.gemini` for the Gemini API and `gcp.vertex_ai` for Vertex AI, which are priced separately, so register each provider you call. `google` and `google.vertex` (the labels before 0.5.0) are accepted aliases: a price for `google` prices `gcp.gemini`, one for `google.vertex` prices `gcp.vertex_ai`.
- Routers: a vendor-prefixed name (`openai/gpt-4o`) is priced by the bare name (`gpt-4o`) on any provider.

Azure OpenAI deployment names are yours to choose, so they are never guessed. Map them:

```python
from rudderstack.ai import configure, register_price

register_price("gpt-4o", input_per_mtok=2.5, output_per_mtok=10)
configure(azure_deployment_models={"support-prod": "gpt-4o"})
```

The mapping applies to calls with provider `azure.ai.openai` and only to the price lookup: events keep the deployment name. Each call replaces the previous mapping (`None` or `{}` clears it); `clear_prices()` leaves it in place. The suffix rule still never prices another model of the family: `claude-sonnet-4-5` does not price `anthropic.claude-sonnet-4-5-mini-v1:0`. A price with no provider prices every provider; on equal names, a price for the call's provider beats one for its alias, which beats one with no provider.

### Tool breakdown

`configure(tool_breakdown=True)` (or per run: `ai_interaction(tool_breakdown=True)`) adds one entry per agent and tool identity to `ai_response_received`. Entries include measured-only duration totals, maxima and coverage, fixed error categories, MCP server/tool splits and nested `parent_tool` where integrations expose them. Tool names only, never inputs or outputs. Details: [docs/events.md](events.md#tool_breakdown).

### Multi-agent

`usage_breakdown` has one entry per agent, call purpose, provider, served model, differing requested model and service tier, and `tool_breakdown` one per agent, MCP server, tool and parent tool, so the same model or tool used by several agents stays apart. Agents are named by:

- LangChain / LangGraph: `agent_name` / `lc_agent_name` run metadata (Deep Agents subagents set it), an `agent:<name>` tag, the parent run's agent, the handler's `agent_name`, else the root run's name (a LangGraph graph or Deep Agents agent).
- Claude Agent SDK: a subagent's calls and tools take the `subagent_type` of the `Task` / `Agent` call that launched it, and its tools carry that call's name as `parent_tool`; calls and tools without a derived subagent name use the run's `agent_name`, when supplied. Each model's tokens and cost still add up to the SDK's `modelUsage`: a subagent's answer, which is not streamed, counts from its tool result's usage; when the streamed messages still fall short, the main loop keeps the result's own usage and the subagents share the rest, and a model's cost is split between its agents by Claude's price ratios.
- `record_call` and `record_tool_call`: the `agent_name` you pass.

Every `usage_breakdown` entry has `cache_write_tokens` (summed in `total_cache_write_tokens`) and `error_count` (failed calls, retries included). Nested `ai_task`s report separately; roll a run tree up by `parent_interaction_id` ([query](events.md#nested-task-rollups)).

### Event summary

| Event | When |
| --- | --- |
| `ai_user_prompt_created` | A user-triggered interaction starts (sent with its first model call) |
| `ai_response_received` | The interaction ends: totals, status, models, cost, `usage_breakdown` |
| `ai_user_action` | `track_action()`: feedback, copy, share, report, regenerate, accept, reject, edit, click-through |
| `ai_interaction_classified` | The classifier or `track_classification()` labelled the interaction (opt-in) |
| `ai_interaction_scored` | An evaluator or `track_score()` scored the interaction (opt-in) |
| `ai_llm_response_received` | One per model call (opt-in, `emit_llm_calls=True`; do not sum it with the totals). Carries `call_index` and, with `emit_spans`, the matching `span_id` (overflow aggregates omit it); with `capture_content` also `input_messages`, `input_truncated`, `output_text` and `output_tool_calls` (personal data, masked like `prompt_text`; see [docs/events.md](events.md#ai_llm_response_received)) |
| your declared tool events | One per call of a tool named in `event_rules` |
| `mcp_*` | From a wrapped MCP server ([MCP servers](mcp.md#setup)) |

Every event carries `conversation_id`, `interaction_id`, `feature` and `surface` (where the user met the AI: `web`, `slack`, `api`...; set it on `ai_context` or the interaction) when set, and `context.wrapperLibrary` with the integration and `specVersion`. Property tables, sample payloads, cost rules and warehouse column types: [docs/events.md](events.md). Load [`spec/rudderstack-catalog/`](../spec/rudderstack-catalog) as a tracking plan before the first events arrive, so cost columns are created as decimals.

Every event's `properties` stay within 30,000 serialized bytes, since RudderStack rejects an event over 32 KiB. An event over that budget first drops `output_text` and `output_tool_calls` that overflow without the input, then shortens a call's `input_messages` (oldest after the system prompt), then loses its captured text (`output_text`, `output_tool_calls`, `response_text`, `prompt_text`, `action_details.feedback_text`), then `tool_breakdown` and `usage_breakdown` entries from the end, so its metrics still arrive; a declared tool event (chat or MCP) is sent without its `properties()` output.

### Sampling

`sample_rates` cuts the volume of high-frequency events, such as `ai_llm_response_received` and `mcp_tool_called`, at the source:

```python
rudderstack.ai.configure(sample_rates={"ai_llm_response_received": 0.1, "mcp_tool_called": 0.05})
```

- **What is kept.** An event with a rate below 1 is sent for that share of interactions. The draw is a hash of `interaction_id`, so every sampled event of one interaction is kept or dropped together, and an interaction kept at a lower rate is also kept at every higher one. An event without an `interaction_id` (`mcp_client_seen`) is drawn at random.
- **The stamp.** A kept event carries `sample_rate` (`0.1`); weight each row by `1 / sample_rate` to estimate totals. Events without a rate below 1 carry none.
- **The default.** Events you do not list are all sent. Leave `ai_response_received` out: cost totals, answer counts and the client/server gap need every answer, and its `llm_call_count`, `tool_call_count` and token totals still count the calls whose own events were sampled out. You can list it; then every metric built on it is an estimate.
- **Scope.** It applies to the events the SDK sends through `track` (product, declared tool and MCP events). `ai_otel_span` events from tracing follow your OpenTelemetry sampler and the processor's `filter`.
- **Validation.** Rates replace the previous ones; `None` clears them. A non-numeric rate raises `TypeError`; a rate outside 0 to 1 or an empty event name raises `ValueError`; either way nothing changes.

Sampling runs before the event reaches your RudderStack client, so it works with any client version. A `before_enqueue` hook on the client (where your rudder-sdk-python version has one) still sees every event the SDK sends, `sample_rate` included, and stays the place for app-wide drop and edit rules. A hook that drops some of the sampled events itself makes `sample_rate` overstate what arrived: sample in `sample_rates`, not in the hook.

## Credits publication

Credits retries preserve the newest retained call usage and metadata when a hook re-enters and matches a twin. The published credits belong to that same usage and metadata. Snapshot outcome hints prefer canonical keys even when their value is null; legacy aliases are read only if the canonical key is absent.

## Callback publication

| Callback family | Python |
| --- | --- |
| Classifier/evaluator | Turn copied, work scheduled after response publication |

## Credit callbacks

| Callback family | Python |
| --- | --- |
| Credit/pricing | Callable pricing hooks run outside `_lock` |
