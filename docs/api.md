# API reference

Public names only. Every function and class has a docstring with the details; the package ships type hints (`py.typed`).

## `rudderstack.ai`

| Name | Signature |
| --- | --- |
| `configure` | `configure(*, analytics=..., prices=None, capture_content=..., emit_llm_calls=..., tool_breakdown=..., identity_from_cookies=..., redact=..., event_rules=..., classifier=...)` |
| `ai_context` | `ai_context(*, user_id=None, anonymous_id=None, conversation_id=None, feature=None, analytics=None, context=None, account_id=None, on_behalf_of=None, request=None, cookies=None)` |
| `ai_interaction` | `with` / `async with ai_interaction(*, user_id, anonymous_id, conversation_id, feature, intent, trace_id, input_method, prompt_text, interaction_id, analytics, capture_content, context, trigger="user", account_id, on_behalf_of, trigger_source, task_name, parent_interaction_id, tool_breakdown, request, cookies, identity_from_cookies, classify)`; every argument defaults to `None` unless shown |
| `start_interaction` | `start_interaction(*, input_method=None, prompt_text=None, emit_prompt=True, trigger="user", **interaction_fields)`: an `Interaction` that is not active; use `activate()` and `end()` |
| `ai_task` | `ai_task(task_name, *, flush=None, parent_interaction_id=<current interaction>, account_id, on_behalf_of, trigger_source, user_id, anonymous_id, conversation_id, interaction_id, feature, intent, trace_id, analytics, capture_content, context, tool_breakdown, classify=False)`: an `AITask` (`with`, `async with`, decorator) |
| `Interaction` | `.id`, `.set_intent()`, `.set_outcome()`, `.set_trace_id()`, `.set_primary_model()`, `.record_call()`, `.record_tool_call()`, `.record_tool_result()`, `.bind()`, `.activate()`, `.end()` |
| `track_action` | `track_action(action_type, *, interaction_id, conversation_id=None, action_details=None, user_id=None, anonymous_id=None, analytics=None, context=None, account_id=None, on_behalf_of=None)` |
| `flush`, `aflush` | `flush(timeout=None) -> bool`, `await aflush(timeout=None) -> bool` |
| `propagate` | `propagate(fn)`: `fn` run with the current interaction and context, for thread pools |
| `current_context`, `current_interaction` | the active `AIContext` / `Interaction`, or `None` |
| `register_price`, `register_prices`, `clear_prices` | `register_price(model, *, input_per_mtok, output_per_mtok, cached_input_per_mtok=None, cache_write_per_mtok=None, cache_write_1h_per_mtok=None, provider=None)`; `register_prices({model: price})` |
| `estimate_cost` | `estimate_cost(provider, model, input_tokens, output_tokens, cached_input_tokens=0, cache_write_tokens=0, cache_write_1h_tokens=0) -> float \| None` |
| `Classifier`, `Turn` | `Classifier(client=None, model=None, intents=None, outcomes=(...), intent_summary=False, timeout_ms=5000, classify=None)`; `Turn`: what `classify` receives |
| `ToolRule` | `ToolRule(event, properties=None, when=None)` |
| `Price` | `Price(input_per_mtok, output_per_mtok, cached_input_per_mtok=None, cache_write_per_mtok=None, cache_write_1h_per_mtok=None)` |
| `error_type_for_exception`, `status_for_exception` | the spec `error_type` / `response_status` of an exception, for custom integrations |
| `unwrap` | `unwrap(client)`: the original client of a wrapped one |
| `LIBRARY_NAME`, `SPEC_VERSION`, `SYSTEM_ANONYMOUS_ID`, `__version__` | `"rudderstack-ai"`, `"0.2.0"`, `"ai_system"`, the package version |

## Request identity and middleware

Request identity can come from explicit `user_id` / `anonymous_id` arguments, an `ai_context`, or the RudderStack JavaScript SDK's cookies, in that precedence order. A `context={"sessionId": ...}` supplied by the app also wins over cookies.

`AIContextMiddleware`, `DjangoAIContextMiddleware` and `init_flask` read same-origin browser cookies automatically. Without middleware, pass a Starlette, Django or Flask/Werkzeug request, an ASGI scope, a WSGI environ, a header mapping, a raw `Cookie` header or a cookie mapping to `ai_interaction(request=...)` / `ai_interaction(cookies=...)`.

| Cookie | Becomes | Rule |
| --- | --- | --- |
| `rl_anonymous_id` | `anonymousId` | unless set explicitly |
| `rl_session` | `context.sessionId` | while active; never `sessionStart` |
| `rl_user_id` | `userId` | fallback only when no identity was supplied |

Only these cookies are read; unreadable cookies and legacy v1.1 `RudderEncrypt:` cookies are skipped. A WebSocket retains its handshake cookies. Because the JavaScript SDK retains `rl_user_id` until `rudderanalytics.reset()`, pass server-known identity and call `reset()` on logout, or disable fallback with `configure(identity_from_cookies=False)`.

## Intent classification

Classification runs once for each successful interaction your app opens. Integration-owned wrapped calls, LangChain runs and Claude Agent SDK turns are excluded unless enclosed in `ai_interaction` or passed `classify=True`; tasks also require `ai_task(..., classify=True)`. Set `classify=False` on one interaction to opt out.

Labels are constrained to configured `intents` / `outcomes`, falling back to `other` / `unclear`. Input includes the prompt, final answer, tool names and recent messages within 12,000 characters; tool arguments and results are excluded. The extra provider call is isolated from tracing and product-event totals, while `classifier_cost_usd` is included when its model has a registered price.

Async classifiers run on the event loop that ends the interaction; use a sync client in workers without one. Interactions without text, failed/cancelled answers, timeouts, invalid responses and classifier failures emit no label. At most 16 calls run and 1,000 queue; excess work is dropped with a rate-limited warning. `flush()` / `aflush()` wait for pending classifications.

## Streaming route lifecycle

A route that returns a stream must keep the interaction active until the body finishes. Bind the generator before leaving the interaction block:

```python
from collections.abc import AsyncIterator

from fastapi.responses import StreamingResponse


@app.post("/chat")
async def chat(body: ChatRequest) -> StreamingResponse:
    with ai_interaction(user_id=body.user_id, conversation_id=body.chat_id) as interaction:

        async def tokens() -> AsyncIterator[str]:
            stream = await client.chat.completions.create(
                model="gpt-4.1-mini", messages=body.messages, stream=True
            )
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        body_stream = interaction.bind(tokens())
    return StreamingResponse(body_stream, headers={"x-interaction-id": interaction.id})
```

`bind()` also accepts sync generators for Django's `StreamingHttpResponse` and Flask's `Response(stream_with_context(...))`. The interaction ends when iteration finishes; a consumer disconnect marks it `cancelled`, while a never-consumed stream sends no answer.

## Masking reference

Built-in masking runs by default for captured text (`prompt_text`, `response_text`, `action_details.feedback_text`), classifier `intent_summary` and captured span content. The rules are shared with the Node.js SDK through [`spec/fixtures/redaction-v0.1.json`](https://github.com/rudderlabs/ai-sdk-python/blob/main/spec/fixtures/redaction-v0.1.json) and replace matches with fixed tokens:

| Pattern | Replaced by | Notes |
| --- | --- | --- |
| Email addresses | `[email]` | Includes common Unicode local parts and domains. |
| Phone numbers | `[phone]` | International `+` forms, US shapes and two-group forms such as `98765 43210`; only digit counts in the supported shapes are accepted. |
| Payment card numbers | `[card]` | 13-19 digit candidates with spaces or dashes are masked only when Luhn-valid; non-card order numbers are left alone. |
| IPv4 and IPv6 addresses | `[ip]` | Valid IPv4 octets and IPv6 forms are masked; some version-like IPv4 strings can match because they share the same shape. |
| US Social Security numbers | `[ssn]` | `AAA-GG-SSSS` shapes with invalid area, group or serial ranges are left alone. |
| IBANs | `[iban]` | 15-34 alphanumerics, with optional spaces, masked only when the ISO 7064 mod-97 checksum is valid. |
| API keys and tokens | `[secret]` | Includes `sk-`, `sk_live_` / `rk_live_`, `AIza`, `xox?-`, `gh?_`, `AKIA` / `ASIA`, JWTs and `Bearer` tokens. |
| Passwords and secret values | `[secret]` | Passwords in URLs keep the URL prefix and mask only the password; `api_key=`, `access_token=`, `auth_token=`, `client_secret=`, `secret_key=`, `token:`, `password=`, `passwd=` and `pwd=` mask only the value. |

Limits: these patterns catch fixed shapes only. Names, postal addresses and free-form IDs are not caught; some phone shapes are missed, and an order number shaped like a supported phone number may be masked. Text over 32,000 characters is not scanned: the field is withheld. If a custom `redact` hook raises or returns a non-string, the field is also dropped, so unmasked text is never sent.

## Integrations

| Name | Signature |
| --- | --- |
| `rudderstack.ai.openai.wrap_openai` | `wrap_openai(client, *, analytics=None, provider="openai", stream_usage=None)` |
| `rudderstack.ai.anthropic.wrap_anthropic` | `wrap_anthropic(client, *, analytics=None, provider="anthropic")` |
| `rudderstack.ai.langchain.RudderStackCallbackHandler` | `RudderStackCallbackHandler(*, analytics=None, emit_prompt=True, trigger="user", agent_name=None)` |
| `rudderstack.ai.claude_agent_sdk.tracked_query` | `tracked_query(*, prompt, options=None, transport=None, analytics=None, usage_baseline=None, **interaction_fields)` |
| `rudderstack.ai.claude_agent_sdk.tracked_messages` | `tracked_messages(messages, *, analytics=None, prompt_text=None, usage_baseline=None, resumed=False, **interaction_fields)` |
| `rudderstack.ai.claude_agent_sdk.record_claude_result` | `record_claude_result(result, interaction=None, *, calls_by_model=None, primary_model=None, usage_baseline=None, end=True, **interaction_fields)` |
| `rudderstack.ai.claude_agent_sdk.usage_snapshot` | `usage_snapshot(result)`: the session's cumulative usage, for the next turn's `usage_baseline` |
| `rudderstack.ai.middleware` | `AIContextMiddleware(app)` (ASGI), `DjangoAIContextMiddleware(get_response)`, `init_flask(app)` |

## `rudderstack.ai.tracing`

| Name | Signature |
| --- | --- |
| `register_tracing` | `register_tracing(analytics=None, *, tracer_provider=None, resource=None, set_global=True, processor="batch", propagate_identity=True, product_events=False, batch_config=None, **exporter_options) -> TracingHandle` |
| `create_span_processor` | `create_span_processor(analytics=None, *, processor="batch", propagate_identity=True, product_events=False, batch_config=None, **exporter_options) -> RudderStackSpanProcessor` |
| `RudderStackSpanExporter` | `RudderStackSpanExporter(analytics=None, *, capture_content=None, export_all_spans=False, filter=None, resolve_identity=None, max_event_bytes=32000, event_name="ai_otel_span", extra_properties=None)` |
| `is_ai_span`, `default_resolve_identity` | the default span filter and identity resolver |
| `IDENTITY_ATTRIBUTES`, `SCHEMA_VERSION`, `DEFAULT_EVENT_NAME`, `DEFAULT_MAX_EVENT_BYTES` | constants |

Deprecated (working, removed in 1.0): the `Interaction` methods `adopt_analytics`, `note_integration`, `flush_prompt`, `record_span_call`, `note_outcome`, `mark_first_token`, `track_stream`, `untrack_stream`; `start_interaction(integration=...)`; `rudderstack.ai.tracing.AnalyticsClient`, `__version__`, `CONTENT_*`, `is_content_attribute`, `is_content_event`.

## Known limitations

- OpenAI `with_streaming_response`, streamed `with_raw_response`, and non-streamed `responses.create(background=True)` are not tracked; use `record_call` when the result is available.
- Streamed LangChain `ChatOpenAI` calls have no provider response ID because langchain-openai replaces it with a run ID.
- An aborted Claude Agent SDK run is reported as successful on versions whose `ResultMessage` has no `terminal_reason`.
- Provider `.stream()` helpers are observed through private SDK attributes. A future rename leaves calls functional but untracked; the latest-version CI job guards this.
- Python has no Vercel AI SDK; `flush()` has the async counterpart `aflush()`; and the Python Claude Agent SDK parser removes `mcp_tool_use` blocks before this package sees them.

## Upgrading from 0.2.0

No API was removed. Behavior changes:

- Captured prompt, response, feedback, and span content is masked; `configure(redact=False)` restores unmasked 0.2.0 output.
- A registered model price applies only to that model and dated/versioned variants, so register `gpt-4o-mini` separately from `gpt-4o`.
- Cost rounds half-up to eight decimals for Node parity instead of Python's previous half-even behavior.
- LangChain provider labels use OpenTelemetry names: `amazon_bedrock` → `aws.bedrock`, `google_vertexai` → `gcp.vertex_ai`, `google_genai` → `gcp.gemini`, and `azure` → `azure.ai.openai`.
- Tracing adds identity only to AI spans and never to spans inside `ai_task`.
- OpenAI streamed chat requests usage automatically only from api.openai.com; compatible endpoints opt in with `stream_usage=True`.
- Chained `ai_task` runs no longer flush by default; pass `flush=True` to restore it.
- Missing-client and invalid-status cases now warn instead of silently dropping events.

Deprecated names listed above remain available until 1.0. New features include cookie middleware, intent classification, declared tool events and breakdowns, masking, flush helpers, context propagation, cost estimation, bulk price registration, and error helpers.
