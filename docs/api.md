# API reference

Public API. Functions and classes have detailed docstrings and type hints (`py.typed`).
Arguments without a default are required. Keyword-only arguments follow `*`.

## `rudderstack.ai`

### Privacy and masking

See [Privacy](privacy.md).

### Functions and types

| Name | Signature |
| --- | --- |
| `configure` | `configure(*, analytics=<unset>, prices=None, default_prices=<unset>, prefer_registered_prices=<unset>, credits=<unset>, azure_deployment_models=<unset>, capture_content=<unset>, emit_spans=<unset>, emit_llm_calls=<unset>, emit_task_started=<unset>, tool_breakdown=<unset>, identity_from_cookies=<unset>, redact=<unset>, event_rules=<unset>, classifier=<unset>, evaluator=<unset>, server_feedback=<unset>, on_error=<unset>, limits=<unset>, flush_on_exit=<unset>, sample_rates=<unset>)`: see [Configuration](#configuration). `None` clears `analytics`, `event_rules`, `classifier` and `evaluator`. Raises `TypeError` for a wrong-typed `redact`, `azure_deployment_models`, `evaluator`, `on_error`, `sample_rates` or tool rule, `ValueError` for an invalid tool rule (event names starting with `ai_` or `mcp_` are reserved) or a sample rate outside 0 to 1 |
| `span` | `span(name=..., operation=..., attributes=None)`: a sync or async context manager for `execute_tool`, `retrieval` and `invoke_agent`. Returns a `SpanHandle` with `trace_id`, `span_id`, `set_attributes()` and idempotent `end()`. Errors propagate unchanged. Requires `emit_spans=True`; otherwise a no-op with empty IDs. See [tracing](tracing.md#sdk-wrapper-and-manual-spans). |
| `ai_context` | `with ai_context(*, user_id=None, anonymous_id=None, conversation_id=None, feature=None, analytics=None, context=None, account_id=None, agent_version=None, variant=None, on_behalf_of=None, request=None, cookies=None, surface=None)`: yields an `AIContext` |
| `ai_interaction` | `with` / `async with ai_interaction(*, user_id, anonymous_id, conversation_id, one_shot=False, feature, intent, trace_id, input_method, prompt_text, emit_prompt=True, interaction_id, analytics, capture_content, context, trigger="user", account_id, agent_version, variant, on_behalf_of, trigger_source, task_name, parent_interaction_id, tool_breakdown, request, cookies, identity_from_cookies, classify, surface, trigger_event_id, attachment_count, attachment_types, resume)`: yields an `Interaction`; every argument defaults to `None` unless shown |
| `start_interaction` | `start_interaction(*, input_method=None, prompt_text=None, emit_prompt=True, trigger="user", **fields)`: the `ai_interaction` arguments, as an `Interaction` that is not active; use `activate()` and `end()` |
| `ai_task` | `ai_task(task_name, *, flush=None | bool | {"timeout": seconds}, parent_interaction_id=<current interaction>, account_id, agent_version, variant, on_behalf_of, trigger_source, user_id, anonymous_id, conversation_id, one_shot=False, interaction_id, feature, intent, trace_id, analytics, capture_content, context, tool_breakdown, classify=False, surface, trigger_event_id, resume)`: other arguments default to `None`; an `AITask` (`with`, `async with`, decorator) yielding an `Interaction`. `parent_interaction_id=None` opts out of chaining; `flush=None` flushes the client on exit unless the task is chained to a running interaction; the classification and flush wait at most 2 s together (`flush={"timeout": seconds}` changes it) |
| `Interaction` | `.id` (also `.interaction_id`), `.conversation_id`, `.analytics`, `.ended` and the identity and run fields as attributes; `.set_intent(intent)`, `.set_outcome(outcome)`, `.set_trace_id(trace_id)`, `.set_primary_model(model, provider=None)`, `.emit_prompt(*, input_method=None, prompt_text=None, attachment_count=None, attachment_types=None)` (with `emit_prompt=False`), `.record_call(...)`, `.record_tool_call(...)`, `.record_tool_result(...)`, `.bind(stream)` (sync or async iterable; the interaction ends when it is consumed), `with .activate()`, `.end(*, status=None, error_type=None, response_text=None, trace_id=None, extra_properties=None, pause_reason=None, block_reason=None, client_disconnected=None) -> dict \| None` (the sent properties; `None` when already ended) |
| `Interaction.record_call` | `record_call(*, provider, model, requested_model=None, input_tokens=0, output_tokens=0, reasoning_tokens=None, cached_input_tokens=0, cache_write_tokens=0, cache_write_1h_tokens=0, cost_usd=None, call_count=1, error_count=None, agent_name=None, response_id=None, finish_reason=None, error_type=None, usage_known=True, started_ns=None, ended_ns=None, output_text=None, integration=None, service_tier=None, server_tool_calls=None, credits=None, call_purpose=None, fallback_used=None, byok=None, first_token_ns=None, input_messages=None, output_tool_calls=None) -> bool`: `input_tokens` includes cached and cache-write tokens; `cost_usd` wins over registered and default prices unless the [registered-price override](events.md#cost) applies; `False` when the `response_id` was already reported or the interaction has ended |
| `Interaction.usage` | `usage() -> InteractionUsage`: a read-only snapshot of this segment's usage and cost, with a tuple of `InteractionUsageEntry` values. Both types are exported from `rudderstack.ai`. |
| `Interaction.record_tool_call` | `record_tool_call(count=1, *, tool_call_ids=None, tool_names=None, tool_args=None, agent_name=None, mcp_servers=None, parent_tools=None, parent_tool=None, span=False, started_ns=None)`: a call already counted under the same ID is not counted again; `tool_args` only reach declared tool events' callbacks |
| `Interaction.record_tool_result` | `record_tool_result(tool_call_id, *, error=None, error_type=None, duration_ms=None, result=<unset>) -> bool`: `False` when no call of this interaction has that ID; `result` only reaches declared tool events' callbacks |
| `track_action` | `track_action(action_type, *, interaction_id, conversation_id=None, action_details=None, user_id=None, anonymous_id=None, analytics=None, context=None, account_id=None, agent_version=None, variant=None, on_behalf_of=None, surface=None)`: one `ai_user_action`; never raises |
| `track_score` | `track_score(*, interaction_id, evaluation_name, evaluator, score_value=None, score_label=None, conversation_id=None, sampled=None, explanation=None, user_id=None, anonymous_id=None, feature=None, surface=None, trigger=None, account_id=None, agent_version=None, variant=None, on_behalf_of=None, analytics=None, context=None)`: one `ai_interaction_scored`; never raises |
| `track_classification` | `track_classification(*, interaction_id, intent, outcome, conversation_id=None, intent_summary=None, classifier="model", classifier_model=None, classifier_duration_ms=None, classifier_cost_usd=None, user_id=None, anonymous_id=None, feature=None, surface=None, trigger=None, account_id=None, agent_version=None, variant=None, on_behalf_of=None, analytics=None, context=None)`: one `ai_interaction_classified` for a label from your own pipeline, for any interaction; never raises |
| `flush`, `aflush` | `flush(timeout=None) -> bool`, `await aflush(timeout=None) -> bool`. See [Serverless and workers](#serverless-and-workers). |
| `shutdown`, `ashutdown` | `shutdown(timeout=None) -> bool`, `await ashutdown(timeout=None) -> bool`: safe to call more than once. `shutdown()` never raises; `ashutdown()` lets task cancellation propagate. See [Serverless and workers](#serverless-and-workers). |
| `propagate` | `propagate(fn)`: `fn` run with the current interaction and context, for thread pools and `run_in_executor` |
| `join_interaction` | `join_interaction(interaction_id, *, parent_span_id=None)`: a sync or async context manager that runs its block in the interaction open in this process under that ID, for code outside its context (a callback library, an in-process job queue, a bare thread). Wrapper calls, `span()` and integrations in the block report into it, and it wins over any current interaction; the block gets the `Interaction` (or `None`). The block runs in the joined run's own context (its identity, analytics client, an adapter's included, account, agent version, variant, conversation and session, also one read from its own cookies or request), never the caller's. A framework run (LangChain, OpenAI Agents) started in the block counts for the joined interaction even when its parent run belongs to another one, and only there; its span keeps its framework parent and trace. An interaction activated inside the block (a nested `ai_interaction`, `ai_task` or `activate()`) owns the framework runs and spans started in it instead, under its own capture policy. Work of an OpenAI Agents run that is already tracked (its own model calls) keeps counting for that run; an interaction activated inside that run (in a tool, with or without a join) owns the sub-agent work started in it, under its own capture policy. With `emit_spans`, `parent_span_id` (a span handle's `span_id`, even of a span that already ended) parents the SDK spans started directly in the block, in the interaction's trace, ahead of the current SDK or OpenTelemetry parent. An unknown, paused or ended ID, or a malformed `parent_span_id`, logs a warning at most once a minute per kind (a usage problem, so not `on_error`, which reports SDK failures); the block then runs in the current context (or without the parent). Never raises; exceptions from the block propagate unchanged. `parent_span_id` is ignored with spans off |
| `current_context`, `current_interaction` | the active `AIContext` / `Interaction`, or `None` |
| `register_price`, `register_prices`, `clear_prices` | See [Cost](events.md#cost). |
| `estimate_cost` | See [Cost](events.md#cost). |
| `Price`, `LongContextPrice` | See [Cost](events.md#cost). |
| `Classifier`, `Turn` | `Classifier(client=None, model=None, intents=None, outcomes=("resolved", "partial", "unresolved", "escalated", "unsupported", "unclear"), intent_summary=False, timeout_ms=5000, classify=None)`; `Turn`: what `classify` receives (`interaction_id`, `conversation_id`, `prompt`, `answer`, `tool_names`, `history`, `intents`, `outcomes`) |
| `EvaluateFn`, `EvaluationTurn` | the `evaluator` type and what it receives: `interaction_id`, `conversation_id`, `prompt`, `answer`, `tool_names`, `history` |
| `ToolRule` | `ToolRule(event, properties=None, when=None)`: a declared tool event rule; `properties(args, result)` and `when(args, result)` |
| `AIContext`, `AITask`, `InteractionScope` | what `ai_context`, `ai_task` and `ai_interaction` return |
| `AnalyticsClient` | protocol: anything with the RudderStack Python SDK's `track()` (the `rudderstack.analytics` module or a `Client`) |
| `ActionType`, `ResponseStatus`, `PauseReason`, `Surface`, `Trigger` | `Literal` types of `action_type`, `response_status`, `pause_reason`, `surface` and `trigger` |
| `Limits`, `DEFAULT_LIMITS` | `Limits(max_open_interactions=10000, interaction_ttl_ms=3600000, max_calls_per_interaction=1000, max_map_entries=10000)`: past `max_open_interactions` open or paused interactions new ones run untracked (a paused run keeps its slot until it ends or the app drops it and it is garbage-collected, and resuming it, or restoring its snapshot while it is alive, always succeeds); an interaction open past `interaction_ttl_ms` is ended as `incomplete` with `end_reason: ttl_expired` (checked when interactions start); past `max_calls_per_interaction` model and tool calls still count in the totals, `usage_breakdown` and `tool_breakdown`, and a tool call's outcome and measured duration still count in its `tool_breakdown` entry, whether they are reported immediately after the call or later under its ID (the newest that many folded IDs of the segment are kept for this). Declared tool events are not sent past it. A tool call past it with an ID and no outcome is still kept, up to as many again, in case a pause waits on it: when carried through a pause, its later outcome matches, it counts once in the segment that runs it, and it can send its declared event, so at most twice that many tool calls are kept; each integration map drops its oldest entries past `max_map_entries`. The retirement log keeps each ID's last end, up to `max_map_entries` IDs. A span that gets its interaction ID late is dropped if interactions with more than this many different IDs end while it is open. Each is reported as `limit_reached` |
| `ErrorKind`, `ErrorInfo`, `OnError`, `RudderStackAIError` | `ErrorInfo` is `{"kind", "where"}` with optional `reason`. See [Troubleshooting](#troubleshooting). |
| `classify_error` | `classify_error(error: BaseException) -> str`: the SDK’s recorded interaction `error_type`, including `app_error` for unrecognised application errors; see the table below |
| `error_type_for_exception`, `status_for_exception` | the spec `error_type` / `response_status` of an exception, for custom integrations |
| `unwrap` | `unwrap(client)`: the original client of a wrapped one (or the client itself) |
| `LIBRARY_NAME`, `SPEC_VERSION`, `SYSTEM_ANONYMOUS_ID`, `__version__` | `"rudderstack-ai"`, `"0.4.0"`, `"ai_system"`, the package version |

## Integrations

See [integration entry points](../README.md#integrations), [MCP options](mcp.md#options) and [tracing types](tracing.md#public-types).

## Environment

See [Troubleshooting](#troubleshooting) for `RUDDERSTACK_AI_DEBUG`.

## Deprecated

Working, removed in 1.0: the `Interaction` methods `adopt_analytics`, `note_integration`, `flush_prompt`, `record_span_call`, `note_outcome`, `note_client_disconnected`, `mark_first_token`, `track_stream`, `untrack_stream`; `start_interaction(integration=...)`; `rudderstack.ai.tracing.AnalyticsClient`, `__version__`, `CONTENT_*`, `is_content_attribute`, `is_content_event`.

## Interaction fields

See [migration](migration.md#upgrading-to-ai-events-spec-v04) for spec versions.
Pass `agent_version` and `variant` to `ai_context`, interactions, tasks, actions, or scores.
Use `interaction.end(status="blocked", block_reason="policy")` to decline an answer,
`interaction.set_confidence("high")` for app confidence, and `interaction.record_compaction()`
to count context compactions. `interaction.accept_output()` marks the latest call's output as accepted although it stopped at the output token cap, so that cap no longer makes the answer `incomplete` or turns a later `app_error` into `length`; the call keeps its `finish_reason`, and a later call that hits the cap counts again. A human handoff uses `outcome="escalated"` and a declared tool event.
See [classification](events.md#ai_interaction_classified) for default outcomes.

Provider wrappers accept `call_purpose`, `fallback_used`, and `byok`; manual `record_call` accepts
them too. Usage is grouped by call purpose as well as agent, provider, model, and service tier.
Observed call boundaries produce per-call `latency_ms` and streamed `time_to_first_token_ms`.
Manual integrations can supply `started_ns`, `ended_ns`, and `first_token_ns` using wall-clock
nanoseconds. Unknown boundaries stay absent. With valid call timing (`started_ns` supplied and
`first_token_ns` within the call's start/end boundaries), a successful call's `first_token_ns`
also sets the answer's `time_to_first_token_ms` (earliest wins).

Declared tool events include `mcp_server` and the UTF-8 `result_size_bytes` of observed results,
without copying result content. Report `error=True, error_type="denied"` to emit `tool_status="denied"`.
Context-window overflow maps to the open `error_type` value `context_limit`.

## Pauses and resumes

Since v0.4. `interaction.pause(reason="approval")` emits a paused segment and returns a JSON-ready snapshot. `interaction.resume()` continues in process; model/tool calls recorded while paused also resume it. `end(status="paused", pause_reason="approval")` remains resumable and returns the emitted properties. Final ends are idempotent.

`pause()` called from the same interaction's SDK callback on the same thread and asyncio task returns `None` and reports `pause_refused` with `reason: in_callback` to `on_error` (one warning without it). Credits/retries, analytics track, redactors, content getters/serializers, and event rules are covered. The interaction is unchanged and credits are kept; pause never raises. `on_error`, application/task code, and callbacks for other interactions may pause normally. Another thread waits up to 5 s for pricing, including retries and capture. Expiry refuses with `reason: pricing_in_flight`, leaving late credits in the open segment. Hooks are synchronous. There is no async pause API. An event-loop thread that would wait refuses immediately with `pricing_in_flight`.

Persist the snapshot with the job state and pass `resume=` to `ai_task`, `ai_interaction` or `start_interaction` after a worker restart:

```python
with ai_task("refund-approval", trigger_source="queue", resume=db.load(job_id)) as task:
    answer = client.messages.create(**params)
    if needs_approval:
        db.save(job_id, task.pause(reason="approval"))
```

IDs and identity continue without another prompt or task-started event. Each response counts only its segment's calls, tokens and cost. The final response adds `pause_count` and `total_paused_ms`. Normal returns leave a paused run paused. Errors finalize it. Paused runs outlive TTL and shutdown. A call reported before and after a pause (manual `record_call` or a late span) counts once only if both reports have the same response ID. Otherwise it counts again. Counting across pauses is not exactly-once. See [task-started events](events.md#paused-segments-and-ai_task_started).

A pending tool counts in the segment that runs it. A pause waits on it if it has a tool-call ID, no outcome, and no later model call by its agent. Without `agent_name`, the tool belongs to the preceding model call's agent. The snapshot carries it. The paused answer omits it from `tool_call_count`, `tool_breakdown` and declared tool events. Execution or `record_tool_result()` after resume counts it and sends its declared event once, with the real outcome. If still unresolved at final end, it counts there as `unknown`. A run that never resumes or ends while paused never counts it or sends its event. An outcome recorded while paused counts in the final segment. After a JSON restore, `event_rules` `when` and `properties` see tool arguments only if the execution record repeats them. Snapshots carry no arguments or results. If you use only provider wrappers and never record tool results, pausing after tools run but before the next model call counts those tools only in the resumed answer. They never count if the run never resumes. A tool call counted in a paused segment (for example as `unknown`) and reported again after the resume counts once: the later `record_tool_call` or `record_tool_result` adds no count and no declared event, and the event keeps the paused segment's outcome, as a late result already does. A repeated report still resumes a paused run. Snapshots carry these IDs in `counted_tool_ids`, newest `max_calls_per_interaction` kept; a repeat without a tool-call ID, or a call folded past that limit, still counts again.

See [Sampling](events.md#sampling) for paused segments and restored workers.

Snapshot outcome hints prefer canonical keys even when their value is null; legacy aliases are read only if the canonical key is absent.

A paused snapshot includes an opaque `pause_token` identifying that specific pause. Restoring it in the process that paused it takes over that pause's slot while the paused object is alive, and reconnects the saved contexts of an integration (LangChain's saved run callbacks) to the restored run, also after the paused object was garbage-collected; a process remembers the tokens of at most `max_open_interactions` collected pauses, oldest dropped first. Two paused runs that reuse an ID never restore into each other's registration, also while another live run has the same ID, conversation and identity. Every other snapshot, one without the token included, restores as an independent interaction under normal admission limits. While the app still holds the paused object after the restored run ends, an OpenTelemetry span that names the ID from outside the interaction's context is dropped from product events. The token is never sent in analytics events.

A snapshot also keeps what an in-process resume keeps for the next segment's events. Its `context` is the interaction's message `context` in the JSON form events send it (a number JSON cannot represent, such as NaN, becomes `null`), without `library`; an outer layer's `wrapperLibrary` stays in it, and left out entirely from 32,768 bytes of compact UTF-8 JSON, which no event can carry. Its `session_id` is the session read from the RudderStack cookies. On restore, the live `context` of the restoring call (or its `ai_context`'s) wins per key at every event, so later changes to that object are sent, and the snapshot's fills only the keys it does not set; the session becomes `context.sessionId` unless the merged context sets one. `library` is never restored, and each event's own `wrapperLibrary` names this SDK, with an outer layer's nested inside it as in process. A call whose event is still pending at the pause keeps its stored, already-masked `input_messages`, `input_truncated`, `output_text` and `output_tool_calls`, fitted to the event size limit as its event would be; the restored event sends them only when the restoring interaction captures call content. Content must have the event's shape (messages with a string `role` and parts with a string `type`, tool calls with a string `name`), otherwise the snapshot is not restored. A snapshot without these keys restores as before.

Snapshots never contain clients, and no content other than that of pending calls. Configure resumed workers separately and serialize approval deliveries per job. See the shared [snapshot contract](../spec/PAUSE-RESUME.md) and [approval-loop example](../examples/approval-loop).

`classify_error` matches recorded interaction errors, follows causes and retry wrappers,
and distinguishes provider from application failures:

| Error signal | `error_type` |
| --- | --- |
| RateLimitError, ThrottlingException, HTTP 429 | `rate_limit` |
| TimeoutError, HTTP 408/504 | `timeout` |
| AbortError, cancellation | `cancelled` |
| AuthenticationError, HTTP 401/403 | `auth_error` |
| BadRequestError, HTTP 400/422 | `invalid_request` |
| Context-length code or a context-window overflow message on a bad request | `context_limit` |
| APIConnectionError | `connection_error` |
| MaxTurnsExceeded | `max_turns` |
| LengthFinishReasonError | `length` |
| ContentFilterFinishReasonError | `content_filter` |
| HTTP 500 or another unrecognised provider error | `api_error` |
| Unrecognised application exception | `app_error` |

A generic `status="error", error_type="app_error"` passed to `Interaction.end` or `note_outcome` preserves the latest unresolved provider classification (for example, `timeout` / `timeout` or `error` / `rate_limit`). More specific error markers and non-error statuses retain their override behavior; a later successful call clears the earlier failure.

## Interaction lifecycle

Everything inside one `ai_interaction` becomes one answer. A call reported by two integrations
(a wrapped client used by LangChain, a wrapper plus a tracing span) counts once.
See [integration selection](../README.md#integrations).

- **One `ai_interaction` per user turn**, not per conversation. Pass your chat thread's ID as `conversation_id`. A one-shot feature with no thread (a Generate button, a suggested fix) sets `one_shot=True`: without an explicit or context conversation ID, `conversation_id` is the interaction's ID. The default still mints a separate conversation ID. Resending the history on every turn is fine: usage is counted per model call, not from the history.
- **Streaming responses**: a route that returns a stream must keep the interaction open until the stream ends. Pass the generator through `interaction.bind()` ([example](integrations.md#streaming-from-a-route-handler)).
- **Thread pools**: `ThreadPoolExecutor` and `loop.run_in_executor` do not copy context; wrap the function with `rudderstack.ai.propagate(fn)` (`asyncio.to_thread` copies it).
- **A call outside any interaction** still sends its own `ai_response_received` (`trigger: user` when identity is in context, else `system`), but no prompt event and no classification.

What each integration tracks and its edge cases: [docs/integrations.md](integrations.md).

Pydantic AI and Google ADK can build product events from their native spans: [Frameworks through OpenTelemetry](tracing.md#frameworks-through-opentelemetry).

## Identity

Events need a `userId` or an `anonymousId`. Pass them explicitly, set them once per request with `with ai_context(user_id=..., conversation_id=..., feature=...):` (every interaction, wrapped call and `track_action` inside uses them), or let the request middleware read them from the RudderStack JavaScript SDK's cookies. `ai_context` uses `contextvars`, so concurrent requests and asyncio tasks never mix. Nested contexts inherit what they do not set.

### Request middleware

When the page runs the RudderStack JavaScript SDK (v3), its cookies arrive with every same-origin request. The middleware wraps each request in `ai_context(request=...)`, so events carry the browser's `anonymousId` and session without any identity plumbing. When the page does not run the JavaScript SDK (or for API-only clients), the cookies are absent and the middleware does nothing.

| Framework | Setup |
| --- | --- |
| FastAPI / Starlette (any ASGI app, HTTP and WebSocket) | `app.add_middleware(AIContextMiddleware)`; call `configure()` in the app's lifespan or at import |
| Django (sync and async) | `"rudderstack.ai.middleware.DjangoAIContextMiddleware"` in `MIDDLEWARE`; call `configure()` in an `AppConfig.ready()` |
| Flask | `init_flask(app)` in the app factory, after `configure()` |

All three are in `rudderstack.ai.middleware`, which imports no framework. Without middleware, pass the request (Starlette, Django, Flask/Werkzeug, an ASGI scope, a WSGI environ or a header mapping) or the cookies (a `Cookie` header or a name-to-value map, e.g. from a queue message) yourself: `ai_interaction(request=request)` or `ai_interaction(cookies={"rl_anonymous_id": anonymous_id})`.

| Cookie | Becomes | Rule |
| --- | --- | --- |
| `rl_anonymous_id` | `anonymousId` | unless set explicitly |
| `rl_session` | `context.sessionId` | while the session is active; never `sessionStart` |
| `rl_user_id` | `userId` | fallback only: ignored when a `user_id` or `anonymous_id` is set explicitly or in `ai_context` |

**Precedence:** arguments of the interaction (or `track_action`), then `ai_context` values, then cookies. A `context={"sessionId": ...}` you set wins too. Only these three cookies are read; unreadable cookies are skipped. A WebSocket keeps its handshake's cookies for its whole life.

**Cookies are client-supplied.** The `rl_*` values are unverified: use them to attribute events, never to authorize a request.

**Stale `rl_user_id` after logout.** The JavaScript SDK keeps `rl_user_id` until the page calls `rudderanalytics.reset()`, so on a shared browser it can name the previous user. Pass the server's own `user_id` (or an `anonymous_id` for a logged-out visitor) whenever you know it, call `reset()` on logout, or turn the fallback off with `configure(identity_from_cookies=False)` (per interaction: `identity_from_cookies=False`).

Legacy v1.1 cookies (`RudderEncrypt:`) are not supported; upgrade the browser SDK to v3.

## Background agents

Use `ai_task` for LLM work no user is waiting on: a scheduled job, a webhook or queue worker, a Slack bot, a sub-agent. It is a `system`-triggered interaction: no prompt event, one `ai_response_received` per run.

```python
from rudderstack.ai import ai_context, ai_task

with ai_context(account_id=workspace.id):
    with ai_task("alert-triage", on_behalf_of=alert.owner_id, trigger_source="schedule") as run:
        summary = summarise(alert)  # wrapped clients report into the run
        run.set_outcome("resolved")
```

Use `with`, `async with` or `@ai_task("nightly-digest")` on a sync or async function. Each call is its own run.

- **Actor vs beneficiary.** The actor is the system: `userId` stays unset (`anonymousId: ai_system`), and the request's identity and cookies are never used, so machine activity never counts as a person's. Put the customer in `account_id` and the person the work is for in `on_behalf_of`. For multi-tenant bots and cron jobs, also pass a stable workspace-specific `anonymous_id` and explicit `conversation_id`; otherwise the shared `ai_system` ID merges unrelated machine traffic in identity-based analytics. Spans inside a task never carry the person's identity either.
- **Chaining.** Inside another interaction or task, a task is chained to it: `parent_interaction_id` and `conversation_id` are the current interaction's, and `trigger_source` defaults to `agent`. Pass `parent_interaction_id="..."` to link a run started elsewhere (e.g. from a queue message), or `None` to start a new chain.
- **Flush.** A task not chained to a running interaction flushes on exit. `async with` awaits it. Pass `flush=False` in a long-lived worker and flush at shutdown; `flush=True` makes a chained task flush too.
- **Classification** is off for tasks; `ai_task(..., classify=True)` turns it on, and the task waits for the label before flushing (inside an event loop, use `async with` for that).

## Serverless and workers

The RudderStack client sends events from a background queue. Before a short-lived process or handler exits, flush:

```python
import rudderstack.ai


def handler(event: object, context: object) -> object:  # AWS Lambda
    try:
        return run_agent(event)
    finally:
        rudderstack.ai.flush()  # inside an event loop: await rudderstack.ai.aflush()
```

With content capture's `error_message` policy on, a failed request's event waits for its response write. On serverless platforms, call `rudderstack.ai.flush()` after the ASGI adapter has returned the response (for example, after Mangum's handler returns), not inside the tool or request handler:

```python
response = mangum_handler(event, context)
rudderstack.ai.flush()
```

Flush waits for in-flight terminal span reporting within its deadline. `flush()` returns `True` when everything finished in time and no client's `flush()` raised, else `False`. It waits for pending classifications and evaluations, then drains every RudderStack client the SDK has used (the configured one and those passed to contexts, interactions, wrappers and tracing) until its queue is empty, all within one deadline: 10 seconds, or `flush(timeout=...)`. It never raises, never ends open interactions, and returns `False` (reported as `flush_timeout`) when the deadline came first, so a data plane that never answers cannot hang the handler. Because it drains your client's queue, your own `client.flush()` afterwards has nothing left to fail on: when your client's `flush()` raises, the SDK passes your client's error, unchanged, to `on_error` as `flush_failed` (from `flush()`, `shutdown()`, `ai_task` and `tracing.force_flush()`, including an error raised after the deadline), and `flush()`, `shutdown()` and `force_flush()` return `False`, so handle flush errors there ([Troubleshooting](api.md#troubleshooting)). rudder-sdk-python reports delivery errors to its own `on_error` as before. With tracing, also call `tracing.force_flush()` (or use `processor="simple"`), since spans wait in the span processor's batch.

A non-chained `ai_task` flushes for you: its classification (when opted in) and the flush share a 2 second deadline (`ai_task(..., flush={"timeout": 5})` changes it), and a plain `with` inside a running event loop flushes on a thread without waiting.

**Long-running servers.** On shutdown, call `shutdown()`: it stops starting new classifications and evaluations, ends every interaction still open as `response_status: incomplete` with `end_reason: shutdown`, then flushes. It never closes your client, and the SDK installs no signal handlers:

```python
import signal

signal.signal(signal.SIGTERM, lambda *_: rudderstack.ai.shutdown())  # or in your framework's shutdown hook
```

**Scripts that just end.** With `flush_on_exit` (on by default), an `atexit` hook flushes for at most 2 seconds when events were sent since the last flush. It runs before the RudderStack client's own exit hook, which sends only the batch in progress. `configure(flush_on_exit=False)` turns it off.

See [limits](#functions-and-types), [delivery](performance.md#delivery) and [overhead](performance.md#overhead).

## Configuration

| Option | Default | |
| --- | --- | --- |
| `analytics` | none | Your RudderStack client (the `rudderstack.analytics` module or a `Client`). An interaction, `ai_context` or integration client wins. |
| `prices` | none | USD per 1M tokens (`{"gpt-4.1-mini": {"input_per_mtok": 0.40, "output_per_mtok": 1.60}}`), merged into the registry. Matching registry rates override the bundled list prices. |
| `capture_content` | `False` | Send prompt, response and feedback text (masked); or per kind, see [Content capture](privacy.md#capture-policy). |
| `emit_llm_calls` | `False` | Also send `ai_llm_response_received` per model call. |
| `emit_spans` | `False` | Send provider wrapper chat spans and manual `span()` operations, independently of `emit_llm_calls`; see [tracing](tracing.md#sdk-wrapper-and-manual-spans). |
| `tool_breakdown` | `False` | Add `tool_breakdown` to `ai_response_received`. |
| `identity_from_cookies` | `True` | Read the JavaScript SDK's cookies from a request. |
| `redact` | built-in masking | A `(text) -> str` hook run after masking, or `False` to turn masking off. |
| `event_rules` | none | `{"tools": {name: rule}}`: declared tool events. |
| `classifier` | none | Intent classification: `{client, model, intents, ...}` or `{classify, ...}`. |
| `evaluator` | none | `(turn) -> score(s)`, sync or async: sends `ai_interaction_scored` after each successful answer. |
| `server_feedback` | `True` | `False` stops `track_action()` when the client app sends its own `ai_user_action`. |
| `azure_deployment_models` | none | `{deployment: model}`: price Azure OpenAI deployments as that model ([Cloud model IDs](events.md#cloud-model-ids-and-pricing)). |
| `on_error` | one warning per kind | `(error, {"kind", "where"})`: told about every failure the SDK contained ([Troubleshooting](api.md#troubleshooting)). |
| `flush_on_exit` | `True` | Flush for at most 2 s at interpreter exit when events were sent since the last flush. |
| `sample_rates` | none | `{event_name: rate}`: send that share of each event, keyed on `interaction_id`; kept events carry `sample_rate` ([Sampling](events.md#sampling)). |
| `limits` | see [Limits](api.md) | `Limits(...)` or `{"max_open_interactions": ...}`: memory caps (10,000 open interactions, a 1 h interaction TTL, 1,000 stored calls per interaction, 10,000 entries per integration map). |

`configure()` changes only the options you pass; `None` clears `analytics`, `event_rules`, `classifier`, `evaluator` and `azure_deployment_models`, and restores the default `redact`. See [Cost](events.md#cost) for prices.

`limits` is a `Limits` or a mapping of some of its fields, merged into the current ones (`None` restores the defaults); each must be a positive integer.

## Troubleshooting

| Symptom | Cause |
| --- | --- |
| No events, warning "no RudderStack client" | `configure(analytics=...)` was not called before the first event. |
| Events missing in a script, worker or Lambda | The process exited before the client's queue was sent: `flush()` (or `shutdown()` in a server). |
| Every model call is its own `ai_response_received` | Calls run outside `ai_interaction`: in a thread pool (use `propagate`), in a stream that outlives the interaction (use `bind()`; a warning names the interaction), or with the LangChain handler on a model instead of the run config. |
| No cost | No reported cost and no matching registered or default price, or usage is unknown ([Cost](events.md#cost)). A compatible endpoint that rejects `stream_options` sends no usage for streamed calls. |
| Cost column holds whole numbers | The warehouse created it as an integer: [docs/events.md](events.md#warehouse-column-types). |
| No `ai_interaction_classified` | The interaction was opened by an integration, the answer did not succeed, or an async client ran without an event loop (warning). |
| Prompt event arrives late | It is held until the first model call starts, so it carries that call's integration tag. |
| `register_tracing()` raises `RuntimeError` | The global provider is not an SDK `TracerProvider`, or already has a RudderStack processor. Use `create_span_processor()`. |

Set `RUDDERSTACK_AI_DEBUG` to any non-empty value (`1`, even `0`; it is read on every log call) to log everything tracking drops or ignores at debug level on the `rudderstack.ai` and `rudderstack.ai.tracing` loggers: through your logging handlers when you configured any, else to stderr prefixed `[rudderstack-ai]`. Errors are logged by type only, never their message or traceback; event payloads and captured text are never logged. A warning about an option value outside its list (a surface, confidence, status, pause or block reason, or action type) names its type only, never the value. A value the RudderStack client would drop with a warning that prints it (an exception, an object) is left out of the event first, and the client is handed plain values, never your objects to read again. Debug output can name spans and tools and repeat messages the SDK itself wrote, so text your code puts into a span name, or into an SDK error it changes and re-raises, can appear there. Without it, warnings still go the same way (most once each), and `logging.getLogger("rudderstack.ai").setLevel(logging.DEBUG)` turns on the debug records through your own handlers. Tracking never raises into your code.

Tracking failures are contained: your call, your result and your exception are never changed. Each one is reported once per kind as a warning, or to your hook:

```python
def on_error(error: BaseException, info: rudderstack.ai.ErrorInfo) -> None:
    metrics.increment("rudderstack_ai.error", tags={"kind": info["kind"], "where": info["where"]})


rudderstack.ai.configure(on_error=on_error)  # at most one call per kind per minute
```

Kinds: `internal` (an SDK bug or a value it could not handle), `user_callback` (your `redact`, classifier, evaluator, event-rule or `identify` function raised; the documented fallback is used), `credits_unstable` (pricing changed during all three credits attempts), `pause_refused` (the interaction is unchanged; optional `reason` is `in_callback` or `pricing_in_flight`), `limit_reached` (a memory cap or the client's queue dropped data), `redaction_timeout`, `flush_timeout`, `flush_failed` (your RudderStack client's own `flush()` raised; the error passed is your client's, unchanged) and `client_outdated`. `RudderStackAIError` is the error passed for a problem without an exception of its own. A hook that raises is ignored.

## Tracking guarantees

Clients are wrapped, not patched (except LiteLLM, whose module functions are patched in place: `instrument_litellm()`); the SDK never throws into your LLM call or `flush()` (its own errors are logged), and provider errors reach your code unchanged. Delivery errors from the RudderStack client are handled by that client: pass its `on_error` callback to observe them (an exception raised from the client's own consumer thread is not the SDK's to catch). Server-side only.

## Callback safety

Calls accepted during pause finalization belong to the closing segment. Calls accepted
during delivery belong to the next segment. Each accepted call is emitted and counted once.

See [Pauses and resumes](#pauses-and-resumes) for response-ID-dependent cross-pause deduplication.

User hooks and analytics client methods can re-enter tracking from another thread or goroutine.

A wrapped stream or LangChain model call that another thread is still reporting when `end()` or `pause()` runs reports first. `end()` and `pause()` wait for it only while that report runs, at most 5 s in total, also on an event-loop thread. Off the event loop, `pause()` can wait 5 s for pricing and then 5 s for streams. Known limits: a report that blocks on the thread running `end()` or `pause()` (a callback that hands either to another thread and joins it, or that waits on the event loop calling it) waits out the 5 s. A call not yet recorded by then is dropped after `end()`; after `pause()`, it is a new call that resumes the run in the next segment. Ends by the SDK (TTL expiry, `shutdown()`) do not wait, so such a call can still be dropped there. The LangChain handler ends each interaction it opened that sat idle for 10 minutes this way, inside the next run's callback, so that callback can wait up to 5 s per such interaction. With spans on, a model call's chat span can still go out cancelled when `end()` or `pause()` lands just as the call's callback starts, before it has set the span's outcome; the call itself is recorded.

### Middleware entry points

| Name | Signature |
| --- | --- |
| `rudderstack.ai.middleware` | `AIContextMiddleware(app)` (ASGI), `DjangoAIContextMiddleware(get_response)`, `init_flask(app)` (returns `app`) |
