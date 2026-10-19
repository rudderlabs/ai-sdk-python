# API reference

Public names only. Every function and class has a docstring with the details; the package ships type hints (`py.typed`).

## `rudderstack.ai`

| Name | Signature |
| --- | --- |
| `configure` | `configure(*, analytics=..., prices=None, capture_content=..., emit_llm_calls=..., tool_breakdown=..., identity_from_cookies=..., redact=..., event_rules=..., classifier=..., evaluator=..., server_feedback=..., azure_deployment_models=...)`; `evaluator` is a function `(EvaluationTurn) -> score | [score] | None` (sync or async, 5 s timeout); `server_feedback=False` stops `track_action`; `azure_deployment_models={deployment: model}` prices Azure OpenAI deployments (provider `azure.ai.openai`) as that model, replaces the previous mapping (`None` / `{}` clears it), raises `TypeError` unless every entry is a non-empty string pair, and is kept by `clear_prices()` |
| `ai_context` | `ai_context(*, user_id=None, anonymous_id=None, conversation_id=None, feature=None, analytics=None, context=None, account_id=None, on_behalf_of=None, request=None, cookies=None, surface=None)` |
| `ai_interaction` | `with` / `async with ai_interaction(*, user_id, anonymous_id, conversation_id, feature, intent, trace_id, input_method, prompt_text, interaction_id, analytics, capture_content, context, trigger="user", account_id, on_behalf_of, trigger_source, task_name, parent_interaction_id, tool_breakdown, request, cookies, identity_from_cookies, classify, surface, trigger_event_id, attachment_count, attachment_types)`; every argument defaults to `None` unless shown |
| `start_interaction` | `start_interaction(*, input_method=None, prompt_text=None, emit_prompt=True, trigger="user", **interaction_fields)`: an `Interaction` that is not active; use `activate()` and `end()` |
| `ai_task` | `ai_task(task_name, *, flush=None, parent_interaction_id=<current interaction>, account_id, on_behalf_of, trigger_source, user_id, anonymous_id, conversation_id, interaction_id, feature, intent, trace_id, analytics, capture_content, context, tool_breakdown, classify=False, surface, trigger_event_id)`: an `AITask` (`with`, `async with`, decorator) |
| `Interaction` | `.id`, `.set_intent()`, `.set_outcome()`, `.set_trace_id()`, `.set_primary_model()`, `.record_call(..., service_tier=None, server_tool_calls=None)`, `.record_tool_call(..., agent_name=None, mcp_servers=None, parent_tools=None, parent_tool=None)`, `.record_tool_result(..., error=None, error_type=None, duration_ms=None)`, `.bind()`, `.activate()`, `.end(*, status=None, error_type=None, response_text=None, trace_id=None, extra_properties=None, pause_reason=None, client_disconnected=None)` |
| `track_action` | `track_action(action_type, *, interaction_id, conversation_id=None, action_details=None, user_id=None, anonymous_id=None, analytics=None, context=None, account_id=None, on_behalf_of=None, surface=None)` |
| `track_score` | `track_score(*, interaction_id, evaluation_name, evaluator, score_value=None, score_label=None, conversation_id=None, sampled=None, explanation=None, user_id=None, anonymous_id=None, feature=None, surface=None, trigger=None, account_id=None, on_behalf_of=None, analytics=None, context=None)`: one `ai_interaction_scored` |
| `flush`, `aflush` | `flush(timeout=None) -> bool`, `await aflush(timeout=None) -> bool` |
| `propagate` | `propagate(fn)`: `fn` run with the current interaction and context, for thread pools |
| `current_context`, `current_interaction` | the active `AIContext` / `Interaction`, or `None` |
| `register_price`, `register_prices`, `clear_prices` | `register_price(model, *, input_per_mtok, output_per_mtok, cached_input_per_mtok=None, cache_write_per_mtok=None, cache_write_1h_per_mtok=None, provider=None, tier_multipliers=None, long_context=None, server_tool_per_call=None)`; `register_prices({model: price})` |
| `estimate_cost` | `estimate_cost(provider, model, input_tokens, output_tokens, cached_input_tokens=0, cache_write_tokens=0, cache_write_1h_tokens=0, *, service_tier=None, server_tool_calls=None) -> float \| None` |
| `EvaluateFn`, `EvaluationTurn` | the `evaluator` type and what it receives: `interaction_id`, `conversation_id`, `prompt`, `answer`, `tool_names`, `history` |
| `Classifier`, `Turn` | `Classifier(client=None, model=None, intents=None, outcomes=(...), intent_summary=False, timeout_ms=5000, classify=None)`; `Turn`: what `classify` receives |
| `ToolRule` | `ToolRule(event, properties=None, when=None)` |
| `Price`, `LongContextPrice` | `Price(input_per_mtok, output_per_mtok, cached_input_per_mtok=None, cache_write_per_mtok=None, cache_write_1h_per_mtok=None, tier_multipliers=None, long_context=None, server_tool_per_call=None)`; `LongContextPrice(threshold_tokens, input_per_mtok, output_per_mtok, cached_input_per_mtok=None, cache_write_per_mtok=None, cache_write_1h_per_mtok=None)` |
| `ResponseStatus`, `PauseReason`, `Surface` | `Literal` types of `response_status`, `pause_reason` and `surface` |
| `error_type_for_exception`, `status_for_exception` | the spec `error_type` / `response_status` of an exception, for custom integrations |
| `unwrap` | `unwrap(client)`: the original client of a wrapped one |
| `LIBRARY_NAME`, `SPEC_VERSION`, `SYSTEM_ANONYMOUS_ID`, `__version__` | `"rudderstack-ai"`, `"0.3.0"`, `"ai_system"`, the package version |

## Integrations

| Name | Signature |
| --- | --- |
| `rudderstack.ai.openai.wrap_openai` | `wrap_openai(client, *, analytics=None, provider="openai", stream_usage=None)` |
| `rudderstack.ai.anthropic.wrap_anthropic` | `wrap_anthropic(client, *, analytics=None, provider="anthropic")` |
| `rudderstack.ai.google_genai.wrap_google_genai` | `wrap_google_genai(client, *, analytics=None, provider=None)`: tracks `models.generate_content(_stream)` and chats' `send_message(_stream)`, sync and async |
| `rudderstack.ai.litellm.instrument_litellm` | `instrument_litellm(module=None, *, analytics=None)`: tracks every `completion` / `acompletion` call (repeated calls are no-ops); returns the module |
| `rudderstack.ai.litellm.uninstrument_litellm` | `uninstrument_litellm(module=None)`: restores the module's own functions |
| `rudderstack.ai.bedrock.wrap_bedrock` | `wrap_bedrock(client, *, analytics=None)`: tracks a boto3 `bedrock-runtime` client's `converse` and `converse_stream`; `.unwrapped` is the original client |
| `rudderstack.ai.langchain.RudderStackCallbackHandler` | `RudderStackCallbackHandler(*, analytics=None, emit_prompt=True, trigger="user", agent_name=None)` |
| `rudderstack.ai.openai_agents.tracked_run` | `async tracked_run(starting_agent, input, *, tracking=None, **run_kwargs)`: `Runner.run` as one interaction |
| `rudderstack.ai.openai_agents.tracked_run_sync` | `tracked_run_sync(starting_agent, input, *, tracking=None, **run_kwargs)`: `Runner.run_sync` |
| `rudderstack.ai.openai_agents.tracked_run_streamed` | `tracked_run_streamed(starting_agent, input, *, tracking=None, **run_kwargs)`: `Runner.run_streamed`; ends with `stream_events()` |
| `rudderstack.ai.openai_agents.RudderStackRunHooks` | `RudderStackRunHooks(interaction, *, provider="openai", hooks=None)`: the run hooks the helpers install |
| `rudderstack.ai.openai_agents.rudderstack_mcp_tool_meta` | `rudderstack_mcp_tool_meta(resolver=None)`: an MCP server `tool_meta_resolver` adding `com.rudderstack/interaction_id` (and `traceparent`) to `tools/call` `_meta` inside a tracked run |
| `rudderstack.ai.openai_agents.register_openai_agents_tracing` | `register_openai_agents_tracing()`: registers (once) and returns the trace processor that records agents used as tools |
| `rudderstack.ai.claude_agent_sdk.tracked_query` | `tracked_query(*, prompt, options=None, transport=None, analytics=None, usage_baseline=None, **interaction_fields)` |
| `rudderstack.ai.claude_agent_sdk.tracked_messages` | `tracked_messages(messages, *, analytics=None, prompt_text=None, usage_baseline=None, resumed=False, **interaction_fields)` |
| `rudderstack.ai.claude_agent_sdk.record_claude_result` | `record_claude_result(result, interaction=None, *, calls_by_model=None, primary_model=None, usage_baseline=None, end=True, **interaction_fields)` |
| `rudderstack.ai.claude_agent_sdk.usage_snapshot` | `usage_snapshot(result)`: the session's cumulative usage, for the next turn's `usage_baseline` |
| `rudderstack.ai.mcp.wrap_mcp_server` | `wrap_mcp_server(server, *, analytics=None, identify=None, event_rules=None, request_context=None, client_seen_window=timedelta(hours=24), capture_content=None, capability_requests=False, mcp_events=False)`: an `mcp` 2.x `MCPServer` or low-level `Server`, or an `mcp` 1.x `FastMCP` or low-level `Server`; returns the server ([docs/mcp.md](mcp.md)) |
| `rudderstack.ai.mcp.track_mcp_event_subscription` | `track_mcp_event_subscription(server, *, action, subscription_id, event_name, arguments=None, delivery_mode=None, ttl_ms=None, resumed_from_cursor=None, history_truncated=None, failure_reason=None, auth=None, user_id=None, account_id=None, client_name=None, mcp_session_id=None)`: experimental |
| `rudderstack.ai.mcp.wrap_mcp_event_sender` | `wrap_mcp_event_sender(server, sender)`: experimental; the wrapped sender |
| `rudderstack.ai.middleware` | `AIContextMiddleware(app)` (ASGI), `DjangoAIContextMiddleware(get_response)`, `init_flask(app)` |

## `rudderstack.ai.tracing`

| Name | Signature |
| --- | --- |
| `register_tracing` | `register_tracing(analytics=None, *, tracer_provider=None, resource=None, set_global=True, processor="batch", propagate_identity=True, product_events=False, batch_config=None, link_trace_id=False, **exporter_options) -> TracingHandle` |
| `create_span_processor` | `create_span_processor(analytics=None, *, processor="batch", propagate_identity=True, product_events=False, batch_config=None, link_trace_id=False, **exporter_options) -> RudderStackSpanProcessor` |
| `RudderStackSpanExporter` | `RudderStackSpanExporter(analytics=None, *, capture_content=None, export_all_spans=False, filter=None, resolve_identity=None, max_event_bytes=32000, event_name="ai_otel_span", extra_properties=None)` |
| `is_ai_span`, `default_resolve_identity` | the default span filter and identity resolver |
| `IDENTITY_ATTRIBUTES`, `SCHEMA_VERSION`, `DEFAULT_EVENT_NAME`, `DEFAULT_MAX_EVENT_BYTES` | constants |

Deprecated (working, removed in 1.0): the `Interaction` methods `adopt_analytics`, `note_integration`, `flush_prompt`, `record_span_call`, `note_outcome`, `mark_first_token`, `track_stream`, `untrack_stream`; `start_interaction(integration=...)`; `rudderstack.ai.tracing.AnalyticsClient`, `__version__`, `CONTENT_*`, `is_content_attribute`, `is_content_event`.
