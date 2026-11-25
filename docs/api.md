# API reference

Public names only. Every function and class has a docstring with the details; the package ships type hints (`py.typed`). Arguments shown without a default are required; keyword-only arguments follow `*`.

## `rudderstack.ai`

### Privacy and masking

`mask_text(text: str) -> str | None` applies the same built-in patterns to text you send yourself, such as free text a [declared tool event](events.md#declared-tool-events) rule's `properties` returns: the SDK sends those as returned. It ignores `configure(redact=...)` and the hooks; `None` means the text is over 32,000 code points, which you should not send.

### Functions and types

| Name | Signature |
| --- | --- |
| `configure` | `configure(*, analytics=<unset>, prices=None, credits=<unset>, azure_deployment_models=<unset>, capture_content=<unset>, emit_spans=<unset>, emit_llm_calls=<unset>, emit_task_started=<unset>, tool_breakdown=<unset>, identity_from_cookies=<unset>, redact=<unset>, event_rules=<unset>, classifier=<unset>, evaluator=<unset>, server_feedback=<unset>, on_error=<unset>, limits=<unset>, flush_on_exit=<unset>, sample_rates=<unset>)`: only the arguments you pass change. Defaults: no client, `capture_content=False`, `emit_spans=False` (wrapper/manual spans, independent of call events), `emit_llm_calls=False`, `emit_task_started=False`, `tool_breakdown=False`, `identity_from_cookies=True`, built-in masking (`redact=None` restores it, `False` turns it off, a `(text) -> str` runs after it), `server_feedback=True`. `prices` adds to the registered prices. `event_rules={"tools": {name: rule}}`. `classifier` is a `Classifier` or its fields as a mapping. `evaluator` is a function `(EvaluationTurn) -> score \| [score] \| None` (sync or async, 5 s timeout). `server_feedback=False` stops `track_action`. `on_error(error, {"kind", "where"})` is told about every failure the SDK contained (at most once per kind per minute; one that raises is ignored); without it, one warning per kind, never the error's message. `limits` is a `Limits` or a mapping of some of its fields, merged into the current ones (`None` restores the defaults); each must be a positive integer. `flush_on_exit=True` (default) flushes for at most 2 s at interpreter exit when events were sent since the last flush. `sample_rates={event: rate}` sends that share (0 to 1) of each listed event, drawn on `interaction_id`, with `sample_rate` on kept events; it replaces the previous rates (`None` clears them). `azure_deployment_models={deployment: model}` prices Azure OpenAI deployments (provider `azure.ai.openai`) as that model, replaces the previous mapping (`None` / `{}` clears it) and is kept by `clear_prices()`. `None` clears `analytics`, `event_rules`, `classifier` and `evaluator`. Raises `TypeError` for a wrong-typed `redact`, `azure_deployment_models`, `evaluator`, `on_error`, `sample_rates` or tool rule, `ValueError` for an invalid tool rule (event names starting with `ai_` or `mcp_` are reserved) or a sample rate outside 0 to 1 |
| `span` | `span(name=..., operation=..., attributes=None)`: a sync or async context manager for `execute_tool`, `retrieval` and `invoke_agent`. Returns a `SpanHandle` with `trace_id`, `span_id`, `set_attributes()` and idempotent `end()`. Errors propagate unchanged. Requires `emit_spans=True`; otherwise a no-op with empty IDs. See [tracing](tracing.md#sdk-wrapper-and-manual-spans). |
| `ai_context` | `with ai_context(*, user_id=None, anonymous_id=None, conversation_id=None, feature=None, analytics=None, context=None, account_id=None, agent_version=None, variant=None, on_behalf_of=None, request=None, cookies=None, surface=None)`: yields an `AIContext` |
| `ai_interaction` | `with` / `async with ai_interaction(*, user_id, anonymous_id, conversation_id, one_shot=False, feature, intent, trace_id, input_method, prompt_text, emit_prompt=True, interaction_id, analytics, capture_content, context, trigger="user", account_id, agent_version, variant, on_behalf_of, trigger_source, task_name, parent_interaction_id, tool_breakdown, request, cookies, identity_from_cookies, classify, surface, trigger_event_id, attachment_count, attachment_types, resume)`: yields an `Interaction`; every argument defaults to `None` unless shown |
| `start_interaction` | `start_interaction(*, input_method=None, prompt_text=None, emit_prompt=True, trigger="user", **fields)`: the `ai_interaction` arguments, as an `Interaction` that is not active; use `activate()` and `end()` |
| `ai_task` | `ai_task(task_name, *, flush=None | bool | {"timeout": seconds}, parent_interaction_id=<current interaction>, account_id, agent_version, variant, on_behalf_of, trigger_source, user_id, anonymous_id, conversation_id, one_shot=False, interaction_id, feature, intent, trace_id, analytics, capture_content, context, tool_breakdown, classify=False, surface, trigger_event_id, resume)`: other arguments default to `None`; an `AITask` (`with`, `async with`, decorator) yielding an `Interaction`. `parent_interaction_id=None` opts out of chaining; `flush=None` flushes the client on exit unless the task is chained to a running interaction; the classification and flush wait at most 2 s together (`flush={"timeout": seconds}` changes it) |
| `Interaction` | `.id` (also `.interaction_id`), `.conversation_id`, `.analytics`, `.ended` and the identity and run fields as attributes; `.set_intent(intent)`, `.set_outcome(outcome)`, `.set_trace_id(trace_id)`, `.set_primary_model(model, provider=None)`, `.emit_prompt(*, input_method=None, prompt_text=None, attachment_count=None, attachment_types=None)` (with `emit_prompt=False`), `.record_call(...)`, `.record_tool_call(...)`, `.record_tool_result(...)`, `.bind(stream)` (sync or async iterable; the interaction ends when it is consumed), `with .activate()`, `.end(*, status=None, error_type=None, response_text=None, trace_id=None, extra_properties=None, pause_reason=None, block_reason=None, client_disconnected=None) -> dict \| None` (the sent properties; `None` when already ended) |
| `Interaction.record_call` | `record_call(*, provider, model, requested_model=None, input_tokens=0, output_tokens=0, reasoning_tokens=None, cached_input_tokens=0, cache_write_tokens=0, cache_write_1h_tokens=0, cost_usd=None, call_count=1, error_count=None, agent_name=None, response_id=None, finish_reason=None, error_type=None, usage_known=True, started_ns=None, ended_ns=None, output_text=None, integration=None, service_tier=None, server_tool_calls=None, credits=None, call_purpose=None, fallback_used=None, byok=None, first_token_ns=None, input_messages=None, output_tool_calls=None) -> bool`: `input_tokens` includes cached and cache-write tokens; `cost_usd` wins over registered prices; `False` when the `response_id` was already reported or the interaction has ended |
| `Interaction.record_tool_call` | `record_tool_call(count=1, *, tool_call_ids=None, tool_names=None, tool_args=None, agent_name=None, mcp_servers=None, parent_tools=None, parent_tool=None, span=False, started_ns=None)`: a call already counted under the same ID is not counted again; `tool_args` only reach declared tool events' callbacks |
| `Interaction.record_tool_result` | `record_tool_result(tool_call_id, *, error=None, error_type=None, duration_ms=None, result=<unset>) -> bool`: `False` when no call of this interaction has that ID; `result` only reaches declared tool events' callbacks |
| `track_action` | `track_action(action_type, *, interaction_id, conversation_id=None, action_details=None, user_id=None, anonymous_id=None, analytics=None, context=None, account_id=None, agent_version=None, variant=None, on_behalf_of=None, surface=None)`: one `ai_user_action`; never raises |
| `track_score` | `track_score(*, interaction_id, evaluation_name, evaluator, score_value=None, score_label=None, conversation_id=None, sampled=None, explanation=None, user_id=None, anonymous_id=None, feature=None, surface=None, trigger=None, account_id=None, agent_version=None, variant=None, on_behalf_of=None, analytics=None, context=None)`: one `ai_interaction_scored`; never raises |
| `track_classification` | `track_classification(*, interaction_id, intent, outcome, conversation_id=None, intent_summary=None, classifier="model", classifier_model=None, classifier_duration_ms=None, classifier_cost_usd=None, user_id=None, anonymous_id=None, feature=None, surface=None, trigger=None, account_id=None, agent_version=None, variant=None, on_behalf_of=None, analytics=None, context=None)`: one `ai_interaction_classified` for a label from your own pipeline, for any interaction; never raises |
| `flush`, `aflush` | `flush(timeout=None) -> bool`, `await aflush(timeout=None) -> bool` (inside an event loop): wait for pending classifications and evaluations, then drain every RudderStack client the SDK used until its queue is empty, all within one deadline of `timeout` seconds (default 10). Does not end open interactions. `True` when everything finished in time and no client's `flush()` raised, else `False` (reported as `flush_timeout`, or as `flush_failed` with the client's own error); never raises |
| `shutdown`, `ashutdown` | `shutdown(timeout=None) -> bool`, `await ashutdown(timeout=None) -> bool`: end every open interaction as `incomplete` with `end_reason: shutdown`, then `flush(timeout)`. Never closes the client; safe to call more than once; never raises |
| `propagate` | `propagate(fn)`: `fn` run with the current interaction and context, for thread pools and `run_in_executor` |
| `current_context`, `current_interaction` | the active `AIContext` / `Interaction`, or `None` |
| `register_price`, `register_prices`, `clear_prices` | `register_price(model, *, input_per_mtok, output_per_mtok, cached_input_per_mtok=None, cache_write_per_mtok=None, cache_write_1h_per_mtok=None, provider=None, tier_multipliers=None, long_context=None, server_tool_per_call=None)` (raises `ValueError` for an empty model, a negative, infinite or NaN rate, multiplier or fee, an unknown tier or an invalid `long_context`); `register_prices({model: kwargs or Price})`; `clear_prices()` empties the registry and keeps the Azure deployment mapping. Matching rules: [Cost](events.md#cost) |
| `estimate_cost` | `estimate_cost(provider, model, input_tokens, output_tokens, cached_input_tokens=0, cache_write_tokens=0, cache_write_1h_tokens=0, *, service_tier=None, server_tool_calls=None) -> float \| None`: the cost the SDK would send for one call; `None` when the model has no registered price |
| `Price`, `LongContextPrice` | `Price(input_per_mtok, output_per_mtok, cached_input_per_mtok=None, cache_write_per_mtok=None, cache_write_1h_per_mtok=None, tier_multipliers=None, long_context=None, server_tool_per_call=None)`; `LongContextPrice(threshold_tokens, input_per_mtok, output_per_mtok, cached_input_per_mtok=None, cache_write_per_mtok=None, cache_write_1h_per_mtok=None)` |
| `Classifier`, `Turn` | `Classifier(client=None, model=None, intents=None, outcomes=("resolved", "partial", "unresolved", "escalated", "unsupported", "unclear"), intent_summary=False, timeout_ms=5000, classify=None)`; `Turn`: what `classify` receives (`interaction_id`, `conversation_id`, `prompt`, `answer`, `tool_names`, `history`, `intents`, `outcomes`) |
| `EvaluateFn`, `EvaluationTurn` | the `evaluator` type and what it receives: `interaction_id`, `conversation_id`, `prompt`, `answer`, `tool_names`, `history` |
| `ToolRule` | `ToolRule(event, properties=None, when=None)`: a declared tool event rule; `properties(args, result)` and `when(args, result)` |
| `AIContext`, `AITask`, `InteractionScope` | what `ai_context`, `ai_task` and `ai_interaction` return |
| `AnalyticsClient` | protocol: anything with the RudderStack Python SDK's `track()` (the `rudderstack.analytics` module or a `Client`) |
| `ActionType`, `ResponseStatus`, `PauseReason`, `Surface`, `Trigger` | `Literal` types of `action_type`, `response_status`, `pause_reason`, `surface` and `trigger` |
| `Limits`, `DEFAULT_LIMITS` | `Limits(max_open_interactions=10000, interaction_ttl_ms=3600000, max_calls_per_interaction=1000, max_map_entries=10000)`: past `max_open_interactions` open or paused interactions new ones run untracked (a paused run keeps its slot until it ends, and resuming it always succeeds); an interaction open past `interaction_ttl_ms` is ended as `incomplete` with `end_reason: ttl_expired` (checked when interactions start); past `max_calls_per_interaction` model and tool calls still count in the totals, `usage_breakdown` and `tool_breakdown`, but tool outcomes and declared tool events are dropped, even if the outcome is reported immediately after the call or a later outcome in the same segment matches a retained ID. A tool call past it with an ID and no outcome is still kept, up to as many again, in case a pause waits on it: when carried through a pause, its later outcome matches, it counts once in the segment that runs it, and it can send its declared event, so at most twice that many tool calls are kept; each integration map drops its oldest entries past `max_map_entries`. Each is reported as `limit_reached` |
| `ErrorKind`, `ErrorInfo`, `OnError`, `RudderStackAIError` | what `on_error` receives: `ErrorInfo` is `{"kind", "where"}` with optional `reason`; `ErrorKind` is `internal` (an SDK bug or a value it could not handle), `user_callback` (your redact, classifier, evaluator, event-rule or identify function raised), `credits_unstable` (pricing changed during all three credits attempts), `pause_refused` (the interaction is unchanged; optional `reason` is `in_callback` or `pricing_in_flight`), `limit_reached`, `redaction_timeout`, `flush_timeout`, `flush_failed` (a RudderStack client's `flush()` raised; the error is the client's) or `client_outdated`; `RudderStackAIError` is the error passed for a problem without an exception of its own |
| `classify_error` | `classify_error(error: BaseException) -> str`: the SDK’s recorded interaction `error_type`, including `app_error` for unrecognised application errors; see the table below |
| `error_type_for_exception`, `status_for_exception` | the spec `error_type` / `response_status` of an exception, for custom integrations |
| `unwrap` | `unwrap(client)`: the original client of a wrapped one (or the client itself) |
| `LIBRARY_NAME`, `SPEC_VERSION`, `SYSTEM_ANONYMOUS_ID`, `__version__` | `"rudderstack-ai"`, `"0.4.0"`, `"ai_system"`, the package version |

## Integrations

| Name | Signature |
| --- | --- |
| `rudderstack.ai.openai.wrap_openai` | `wrap_openai(client, *, analytics=None, provider="openai", stream_usage=None)` |
| `rudderstack.ai.anthropic.wrap_anthropic` | `wrap_anthropic(client, *, analytics=None, provider="anthropic")` |
| `rudderstack.ai.google_genai.wrap_google_genai` | `wrap_google_genai(client, *, analytics=None, provider=None)`: tracks `models.generate_content(_stream)` and chats' `send_message(_stream)`, sync and async; `provider` defaults to `gcp.gemini`, or `gcp.vertex_ai` for a Vertex AI client |
| `rudderstack.ai.bedrock.wrap_bedrock` | `wrap_bedrock(client, *, analytics=None)`: tracks a boto3 `bedrock-runtime` client's `converse` and `converse_stream` (provider `aws.bedrock`); `.unwrapped` is the original client |
| `rudderstack.ai.litellm.instrument_litellm` | `instrument_litellm(module=None, *, analytics=None)`: tracks every `completion` / `acompletion` call (repeated calls are no-ops); returns the module |
| `rudderstack.ai.litellm.uninstrument_litellm` | `uninstrument_litellm(module=None)`: restores the module's own functions |
| `rudderstack.ai.langchain.RudderStackCallbackHandler` | `RudderStackCallbackHandler(*, analytics=None, emit_prompt=True, trigger="user", agent_name=None)` |
| `rudderstack.ai.openai_agents.tracked_run` | `async tracked_run(starting_agent, input, *, tracking=None, **run_kwargs)`: `Runner.run` as one interaction. `tracking` takes the interaction fields plus `analytics`, `interaction` (report into this one) and `provider` (default `openai`); `run_kwargs` go to the runner unchanged (`hooks` are composed with ours) |
| `rudderstack.ai.openai_agents.tracked_run_sync` | `tracked_run_sync(starting_agent, input, *, tracking=None, **run_kwargs)`: `Runner.run_sync` |
| `rudderstack.ai.openai_agents.tracked_run_streamed` | `tracked_run_streamed(starting_agent, input, *, tracking=None, **run_kwargs)`: `Runner.run_streamed`; ends with `stream_events()` |
| `rudderstack.ai.openai_agents.RudderStackRunHooks` | `RudderStackRunHooks(interaction, *, provider="openai", hooks=None)`: the run hooks the helpers install |
| `rudderstack.ai.openai_agents.rudderstack_mcp_tool_meta` | `rudderstack_mcp_tool_meta(resolver=None)`: an MCP server `tool_meta_resolver` adding to `tools/call` `_meta` inside a tracked run: `com.rudderstack/interaction_id`; `com.rudderstack/trace_id` when the run has a `trace_id`; the active span's `traceparent` only when a `link_trace_id=True` span processor linked that `trace_id` and the span is in that trace. Keys from your own `resolver` (sync or async) win |
| `rudderstack.ai.openai_agents.register_openai_agents_tracing` | `register_openai_agents_tracing() -> RudderStackAgentsTraceProcessor`: registers (once) the trace processor that records the model calls of agents used as tools; the run helpers call it |
| `rudderstack.ai.openai_agents.RudderStackAgentsTraceProcessor` | `RudderStackAgentsTraceProcessor()`: that trace processor; needs Agents SDK tracing on (the default) |
| `rudderstack.ai.claude_agent_sdk.tracked_query` | `tracked_query(*, prompt, options=None, transport=None, analytics=None, usage_baseline=None, on_usage_snapshot=None, require_interaction=False, **interaction_fields)`: async generator of the SDK's messages |
| `rudderstack.ai.claude_agent_sdk.tracked_messages` | `tracked_messages(messages, *, analytics=None, prompt_text=None, usage_baseline=None, resumed=False, on_usage_snapshot=None, require_interaction=False, **interaction_fields)`: async generator of the same messages |
| `rudderstack.ai.claude_agent_sdk.record_claude_result` | `record_claude_result(result, interaction=None, *, calls_by_model=None, primary_model=None, usage_baseline=None, end=True, **interaction_fields) -> dict \| None` |
| `rudderstack.ai.claude_agent_sdk.usage_snapshot` | `usage_snapshot(result)`: the session's cumulative usage, for the next turn's `usage_baseline` |
| `rudderstack.ai.mcp.wrap_mcp_server` | `wrap_mcp_server(server, *, analytics=None, identify=None, event_rules=None, request_context=None, client_seen_window=timedelta(hours=24), capture_content=None, capability_requests=False, mcp_events=False)`: an `mcp` 2.x `MCPServer` or low-level `Server`, or an `mcp` 1.x `FastMCP` or low-level `Server`; returns the server. `identify(auth)` (sync or async) returns any of `user_id`, `anonymous_id`, `account_id`, `oauth_client_id`, `token_scopes`, `auth_method`, `country`; `request_context` defaults to off (`None`): `True` or an options dict (including `{}`), e.g. `{"intents": [...], "user_sentiment": True}`, opts in; `False`, `None` or omitted leaves schemas and arguments unchanged; `capability_requests` is `True`, a list of capabilities or `{"capabilities": [...]}`. Raises `TypeError` / `ValueError` for an invalid server or option ([docs/mcp.md](mcp.md#options)) |
| `rudderstack.ai.mcp.track_mcp_event_subscription` | `track_mcp_event_subscription(server, *, action, subscription_id, event_name, arguments=None, delivery_mode=None, ttl_ms=None, resumed_from_cursor=None, history_truncated=None, failure_reason=None, auth=None, user_id=None, account_id=None, client_name=None, mcp_session_id=None)`: experimental, needs `mcp_events=True`; `action` is `created`, `refreshed`, `unsubscribed`, `revoked`, `expired` or `callback_failed` |
| `rudderstack.ai.mcp.wrap_mcp_event_sender` | `wrap_mcp_event_sender(server, sender)`: experimental, needs `mcp_events=True`; the wrapped sender |
| `rudderstack.ai.middleware` | `AIContextMiddleware(app)` (ASGI), `DjangoAIContextMiddleware(get_response)`, `init_flask(app)` (returns `app`) |

## `rudderstack.ai.tracing`

| Name | Signature |
| --- | --- |
| `register_tracing` | `register_tracing(analytics=None, *, tracer_provider=None, resource=None, set_global=True, processor="batch", propagate_identity=True, product_events=False, batch_config=None, link_trace_id=False, **exporter_options) -> TracingHandle`: raises `ValueError` without a client, `RuntimeError` when the provider already has a RudderStack processor or the global provider is not an SDK `TracerProvider` |
| `create_span_processor` | `create_span_processor(analytics=None, *, processor="batch", propagate_identity=True, product_events=False, batch_config=None, link_trace_id=False, **exporter_options) -> RudderStackSpanProcessor`. `link_trace_id=True` sets an interaction's `trace_id` from the first span started inside it when the app passed none |
| `RudderStackSpanProcessor` | `RudderStackSpanProcessor(exporter, *, processor="batch", propagate_identity=True, product_events=False, batch_config=None, link_trace_id=False)`; `.force_flush(timeout_millis=30000)`, `.shutdown()` |
| `RudderStackSpanExporter` | `RudderStackSpanExporter(analytics=None, *, capture_content=None, export_all_spans=False, filter=None, resolve_identity=None, max_event_bytes=32000, event_name="ai_otel_span", extra_properties=None)`; its keyword arguments are the `exporter_options` |
| `TracingHandle` | `.tracer_provider`, `.span_processor`, `.exporter`, `.owns_provider`, `.force_flush(timeout_millis=30000)`, `.shutdown()` |
| `is_ai_span`, `default_resolve_identity` | the default span filter and identity resolver |
| `BatchConfig`, `ExporterOptions`, `Identity`, `IdentityResolver`, `SpanFilter`, `ExtraProperties`, `ProcessorKind` | option types: `BatchConfig` has `max_queue_size`, `schedule_delay_millis`, `max_export_batch_size`, `export_timeout_millis`; `Identity` has `user_id`, `anonymous_id`; `ProcessorKind` is `"batch"` or `"simple"` |
| `IDENTITY_ATTRIBUTES`, `SCHEMA_VERSION`, `DEFAULT_EVENT_NAME`, `DEFAULT_MAX_EVENT_BYTES` | `("user.id", "session.id")`, `"0.1"`, `"ai_otel_span"`, `32000` |

## Environment

`RUDDERSTACK_AI_DEBUG`: any non-empty value logs, at debug level, everything tracking drops or ignores, on the `rudderstack.ai` and `rudderstack.ai.tracing` loggers (through your logging handlers when you have any, else to stderr prefixed `[rudderstack-ai]`). It is read on every log call, so it can be turned on in a running process. Errors are logged by type only, never their message or traceback.

## Deprecated

Working, removed in 1.0: the `Interaction` methods `adopt_analytics`, `note_integration`, `flush_prompt`, `record_span_call`, `note_outcome`, `note_client_disconnected`, `mark_first_token`, `track_stream`, `untrack_stream`; `start_interaction(integration=...)`; `rudderstack.ai.tracing.AnalyticsClient`, `__version__`, `CONTENT_*`, `is_content_attribute`, `is_content_event`.

## Server fields added since v0.4

The SDK emits specVersion `0.4.0`; the migration checker accepts both 0.3.0 and 0.4.0 captures.
Pass `agent_version` and `variant` to `ai_context`, interactions, tasks, actions, or scores.
Use `interaction.end(status="blocked", block_reason="policy")` to decline an answer,
`interaction.set_confidence("high")` for app confidence, and `interaction.record_compaction()`
to count context compactions. `interaction.accept_output()` marks the latest call's output as accepted although it stopped at the output token cap, so that cap no longer makes the answer `incomplete` or turns a later `app_error` into `length`; the call keeps its `finish_reason`, and a later call that hits the cap counts again. A human handoff uses `outcome="escalated"` and a declared tool event.
The default outcomes also include `unsupported`.

`configure(credits=price_call)` accepts a function taking `CreditCall` and returning a finite
nonnegative amount or `None`. It runs after USD pricing for successful calls with known usage.
`record_call(credits=...)` overrides the hook. Totals and usage entries omit credits if any
successful call has no credit price; cancelled calls contribute no credits.
`track_limit_reached("credits", feature="support_bot", user_id="u")` sends an app usage limit.
Provider rate limits remain `error_type="rate_limit"`.

The credits hook must be side-effect free and idempotent: it can run more than once for one call if usage or pricing metadata changes while it runs, through re-entrant enrichment inside the hook or concurrent enrichment from another thread/goroutine. After 3 attempts, continued changes omit the call's credits and report `credits_unstable` through the error hook (with `where: credits`), distinct from a throwing hook's `user_callback`.

Provider wrappers accept `call_purpose`, `fallback_used`, and `byok`; manual `record_call` accepts
them too. Usage is grouped by call purpose as well as agent, provider, model, and service tier.
Observed call boundaries produce per-call `latency_ms` and streamed `time_to_first_token_ms`.
Manual integrations can supply `started_ns`, `ended_ns`, and `first_token_ns` using wall-clock
nanoseconds. Unknown boundaries stay absent.

Declared tool events include `mcp_server` and the UTF-8 `result_size_bytes` of observed results,
without copying result content. Report `error=True, error_type="denied"` to emit `tool_status="denied"`.
Context-window overflow maps to the open `error_type` value `context_limit`.

## Pauses and resumes

Since v0.4. `interaction.pause(reason="approval")` emits a paused segment and returns a JSON-ready snapshot. `interaction.resume()` continues in process; model/tool calls recorded while paused also resume it. `end(status="paused", pause_reason="approval")` remains resumable and returns the emitted properties. Final ends are idempotent.

`pause()` called from the same interaction's SDK callback on the same thread and asyncio task returns `None` and reports `pause_refused` with `reason: in_callback` to `on_error` (one warning without it). Credits/retries, analytics track, redactors, content getters/serializers, and event rules are covered. The interaction is unchanged and credits are kept; pause never raises. `on_error`, application/task code, and callbacks for other interactions may pause normally. Another thread waits on a condition for pricing, including retries/capture, for an internal 5 s bound; expiry refuses with `reason: pricing_in_flight`, leaving late credits in the open segment. Hooks are synchronous and there is no async pause API: an event-loop thread that would wait refuses immediately with `pricing_in_flight` so other tasks can progress.

Persist the snapshot with the job state and pass `resume=` to `ai_task`, `ai_interaction` or `start_interaction` after a worker restart:

```python
with ai_task("refund-approval", trigger_source="queue", resume=db.load(job_id)) as task:
    answer = client.messages.create(**params)
    if needs_approval:
        db.save(job_id, task.pause(reason="approval"))
```

The same IDs and identity continue, without another prompt or task-started event. Each response counts only its segment's calls, tokens and cost; the final response adds `pause_count` and `total_paused_ms`. Returning normally leaves a paused run paused; errors still finalize it. Paused runs outlive TTL and shutdown. A call counted before a pause and reported again after the resume (a manual `record_call`, a late span) is deduplicated only when both reports carry the same response ID; otherwise it counts again, so counting is not exactly-once across a pause. `configure(emit_task_started=True)` sends `ai_task_started` before a new task's work, off by default.

A tool call the pause waits on, such as one awaiting approval, counts in the segment that runs it. It waits when it has a tool-call ID, no outcome yet, and its agent made no model call after it (a tool without its own `agent_name` belongs to the agent of the model call recorded before it). The paused answer leaves it out of `tool_call_count` and `tool_breakdown` and sends no declared tool event for it; the snapshot carries it. When its execution or `record_tool_result()` is recorded after the resume, it counts once with its real outcome and its declared event is sent once; still unresolved at the final end, it counts there as `unknown`. A run that never resumes, or that ends while still paused, never counts it: `end()` while paused leaves it out and sends no event for it, while one whose outcome was recorded while paused counts in the final segment. Two costs: after a JSON restore, `event_rules` `when` and `properties` see the tool's arguments only if the execution record repeats them, because snapshots carry no arguments or results; and an app that only uses provider wrappers (it never records tool results) and pauses after tools ran but before the next model call sees those tools counted only in the resumed answer, or never if the run is not resumed.

Paused answers are unsampled by default. With `sample_rates`, kept events carry `sample_rate`; every segment and JSON restore uses the same draw on `interaction_id`. Configure resumed workers with the same rates.

Snapshots contain metadata, never content or clients. Configure resumed workers separately and serialize approval deliveries per job. See the shared [snapshot contract](../spec/PAUSE-RESUME.md) and [approval-loop example](../examples/approval-loop).

`tracked_query` and `tracked_messages` call `on_usage_snapshot` exactly once at stream close,
after unfinished-turn cleanup:
save the latest fresh result's snapshot; delete the persisted baseline on `None` when the run ends
without a result, or its last result is cancelled or empty; an error result that reports usage is still
a valid baseline. A run that throws or has an unfinished later turn also delivers `None`.
Each accepted streaming-input prompt needs a result: the snapshot stays stale until no accepted
prompts remain unanswered, even before any user message or assistant output.
Sync and async callbacks are accepted; async callbacks run without delaying stream close.
Callback failures go to `on_error` as `user_callback`.
An early `break` needs `contextlib.aclosing` (see the [example in the README](integrations.md#claude-agent-sdk))
or an explicit `await stream.aclose()` for cleanup and the callback to run promptly.
Without an outer interaction, each run opens its own; `require_interaction=True` instead
warns once and passes through untracked if none is current. Fully consume tracked streams
before ending the interaction, or pass an explicit status. Ending an unread provider stream
records an empty `cancelled` answer; `interaction.bind(stream)` defers the end until consumption.

Custom/extra properties named `prompt_text`, `response_text`, `feedback_text`, `intent_summary`,
`explanation`, `call_reason` or `capability_detail` are dropped when content capture is off,
with one warning per name through the SDK's existing warn-once mechanism.

`classify_error` uses the same classifier as recorded interaction errors, follows causes and
retry wrappers, and distinguishes provider failures from application failures. The shared
Shared case table, [classify-errors-v0.1.json](../spec/fixtures/classify-errors-v0.1.json),
is covered through the public API in `tests/test_classify_error.py`:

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

A generic `status="error", error_type="app_error"` passed to `Interaction.end` or `note_outcome` preserves the latest unresolved provider classification (for example, `timeout` / `timeout` or `error` / `rate_limit`). More specific error markers and non-error statuses retain their override behavior; a later successful call clears the earlier failure. Custom SDK-owned property names are reserved regardless of casing, camelCase, PascalCase, hyphens or spaces.

## Interaction lifecycle

Use one integration per call path. Everything inside one `ai_interaction` becomes one answer, and a call reported by two integrations (a wrapped client used by LangChain, a wrapper plus a tracing span) is counted once.

Rules that apply to every chat app:

- **Cost precedence:** use the provider or gateway's reported cost first, then a registered model price; omit cost when neither is known.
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

It works as `with`, `async with` or a decorator (`@ai_task("nightly-digest")`, sync or async; each call is its own run).

- **Actor vs beneficiary.** The actor is the system: `userId` stays unset (`anonymousId: ai_system`), and the request's identity and cookies are never used, so machine activity never counts as a person's. Put the customer in `account_id` and the person the work is for in `on_behalf_of`. For multi-tenant bots and cron jobs, also pass a stable workspace-specific `anonymous_id` and explicit `conversation_id`; otherwise the shared `ai_system` ID merges unrelated machine traffic in identity-based analytics. Spans inside a task never carry the person's identity either.
- **Chaining.** Inside another interaction or task, a task is chained to it: `parent_interaction_id` and `conversation_id` are the current interaction's, and `trigger_source` defaults to `agent`. Pass `parent_interaction_id="..."` to link a run started elsewhere (e.g. from a queue message), or `None` to start a new chain.
- **Flush.** A task that is not chained to a running interaction flushes on exit (`async with` awaits it), so a cron job or Lambda delivers its events before it stops. Pass `flush=False` in a long-lived worker and flush at shutdown; `flush=True` makes a chained task flush too.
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

`flush()` waits for pending classifications and evaluations, then drains every RudderStack client the SDK has used (the configured one and those passed to contexts, interactions, wrappers and tracing) until its queue is empty, all within one deadline: 10 seconds, or `flush(timeout=...)`. It never raises, never ends open interactions, and returns `False` (reported as `flush_timeout`) when the deadline came first, so a data plane that never answers cannot hang the handler. Because it drains your client's queue, your own `client.flush()` afterwards has nothing left to fail on: when your client's `flush()` raises, the SDK passes your client's error, unchanged, to `on_error` as `flush_failed` (from `flush()`, `shutdown()`, `ai_task` and `tracing.force_flush()`, including an error raised after the deadline), and `flush()`, `shutdown()` and `force_flush()` return `False`, so handle flush errors there ([Troubleshooting](api.md#troubleshooting)). rudder-sdk-python reports delivery errors to its own `on_error` as before. With tracing, also call `tracing.force_flush()` (or use `processor="simple"`), since spans wait in the span processor's batch.

A non-chained `ai_task` flushes for you: its classification (when opted in) and the flush share a 2 second deadline (`ai_task(..., flush={"timeout": 5})` changes it), and a plain `with` inside a running event loop flushes on a thread without waiting.

**Long-running servers.** On shutdown, call `shutdown()`: it stops starting new classifications and evaluations, ends every interaction still open as `response_status: incomplete` with `end_reason: shutdown`, then flushes. It never closes your client, and the SDK installs no signal handlers:

```python
import signal

signal.signal(signal.SIGTERM, lambda *_: rudderstack.ai.shutdown())  # or in your framework's shutdown hook
```

**Scripts that just end.** With `flush_on_exit` (on by default), an `atexit` hook flushes for at most 2 seconds when events were sent since the last flush. It runs before the RudderStack client's own exit hook, which sends only the batch in progress. `configure(flush_on_exit=False)` turns it off.

**Production.** Tracking failures are contained and reported through `on_error` ([Troubleshooting](api.md#troubleshooting)). Memory is capped by `limits` ([Configuration](api.md#configuration)): past a cap new interactions run untracked, and an interaction left open for an hour is ended as `incomplete` with `end_reason: ttl_expired`. For bursty traffic, size the client: `upload_size` (events per request, 100 by default) and `max_queue_size` (10,000; past it events are dropped, reported as `limit_reached`).

**Overhead.** The SDK adds about 0.4 ms to an interaction with one wrapped model call on a 2-core CI runner (0.15 ms on a laptop), against hundreds of milliseconds for the model call itself, and about 0.2 ms to an MCP `tools/call`. Content capture adds a few milliseconds of masking. [Budget, measurements, load test and limits](performance.md).

## Configuration

| Option | Default | |
| --- | --- | --- |
| `analytics` | none | Your RudderStack client (the `rudderstack.analytics` module or a `Client`). A client passed to an interaction, `ai_context` or integration wins. |
| `prices` | none | USD per 1M tokens (`{"gpt-4.1-mini": {"input_per_mtok": 0.40, "output_per_mtok": 1.60}}`), merged into the registry. Your rates; none ship with the package. |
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

`configure()` changes only the options you pass; `None` clears `analytics`, `event_rules`, `classifier`, `evaluator` and `azure_deployment_models`, and restores the default `redact`. **Prices** match a model exactly or followed by a version suffix (`-2025-04-14`, `-20251001`, `-0613`, `-v2`, `:0`, `@20241022`, `-latest`): `gpt-4o` prices `gpt-4o-2024-08-06`, never `gpt-4o-mini`. A price can also carry `tier_multipliers` (by `service_tier`), `long_context` rates and `server_tool_per_call` fees ([Cost](events.md#cost)). The full API is in [docs/api.md](api.md); every public function has a docstring and type hints.

## Troubleshooting

| Symptom | Cause |
| --- | --- |
| No events, warning "no RudderStack client" | `configure(analytics=...)` was not called before the first event. |
| Events missing in a script, worker or Lambda | The process exited before the client's queue was sent: `flush()` (or `shutdown()` in a server). |
| Every model call is its own `ai_response_received` | Calls run outside `ai_interaction`: in a thread pool (use `propagate`), in a stream that outlives the interaction (use `bind()`; a warning names the interaction), or with the LangChain handler on a model instead of the run config. |
| No cost | No price registered for the model, or the name does not match ([Configuration](api.md#configuration)). A compatible endpoint that rejects `stream_options` sends no usage for streamed calls. |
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

Kinds: `internal` (an SDK bug or a value it could not handle), `user_callback` (your `redact`, classifier, evaluator, event-rule or `identify` function raised; the documented fallback is used), `credits_unstable` (pricing changed during all three credits attempts), `pause_refused` (the interaction is unchanged; optional `reason` is `in_callback` or `pricing_in_flight`), `limit_reached` (a memory cap or the client's queue dropped data), `redaction_timeout`, `flush_timeout`, `flush_failed` (your RudderStack client's own `flush()` raised; the error passed is your client's, unchanged) and `client_outdated`. A hook that raises is ignored.

## Tracking guarantees

- **Never in the way.** Clients are wrapped, not patched (except LiteLLM, whose module functions are patched in place: `instrument_litellm()`); the SDK never throws into your LLM call or `flush()` (its own errors are logged), and provider errors reach your code unchanged. Delivery errors from the RudderStack client are handled by that client: pass its `on_error` callback to observe them (an exception raised from the client's own consumer thread is not the SDK's to catch). Server-side only.

## Callback safety

Interaction state publication must finish before application code runs. Pausing keeps its
in-progress guard active through finalization, redaction, tool events and delivery. Calls
accepted during finalization belong to the closing segment; calls accepted during delivery
belong to the next segment. Each accepted call is emitted and counted once.

See [Pauses and resumes](#pauses-and-resumes) for response-ID-dependent cross-pause deduplication.

| Callback family | Python |
| --- | --- |
| Error handlers | Notice detached under `_lock`, reported outside it |
| Redactors | Prompt/response masking outside `_lock` |
| Adapter finalizers | Streams detached under `_lock`, finalized outside it |
| Tool filters/properties | Fired flag set under `_lock`, hooks outside it |
| Transport/delivery/flush | Prompt detached before `_send`; `track` and flush outside `_lock` |
| Identity/trace/disconnect/error classification | Startup/request state or outside `_lock` |

For approvals and human input, `task.pause(reason="approval")` emits a paused segment and returns a JSON snapshot. Restore it with `ai_task("job", resume=snapshot)` in another worker, or call `task.resume()` in process. The final segment includes `pause_count` and `total_paused_ms`. `configure(emit_task_started=True)` exposes newly started tasks. See [Pauses and resumes](api.md#pauses-and-resumes) and the [approval loop](../examples/approval-loop).

`pause()` called from the same interaction's SDK callback on the same thread and asyncio task returns `None` and reports `pause_refused` with `reason: in_callback` to `on_error` (one warning without it). Credits/retries, analytics track, redactors, content getters/serializers, and event rules are covered. The interaction is unchanged and credits are kept; pause never raises. `on_error`, application/task code, and callbacks for other interactions may pause normally. Another thread waits on a condition for pricing, including retries/capture, for an internal 5 s bound; expiry refuses with `reason: pricing_in_flight`, leaving late credits in the open segment. Hooks are synchronous and there is no async pause API: an event-loop thread that would wait refuses immediately with `pricing_in_flight` so other tasks can progress.

User hooks and analytics client methods run after the SDK releases its bookkeeping locks, so a callback can re-enter tracking from another thread or goroutine. Credits hooks must still be side-effect free and idempotent because pricing may retry. Flush waits for in-flight terminal span reporting within its deadline.
