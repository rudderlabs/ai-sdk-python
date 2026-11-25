# Tracing reference

`rudderstack.ai.tracing` needs the `tracing` extra (`pip install "rudderstack-ai[tracing]==0.15.0"`), which `all` does not include; importing it without the extra raises an `ImportError` that names it. Wrapper and manual spans need no OpenTelemetry SDK; they use an active OpenTelemetry API context when that optional API is importable. Each finished AI span becomes one `ai_otel_span` track event, sent through your RudderStack client, with the complete span as an OTLP/JSON payload. Use it to analyse spans in the warehouse or forward them to an OTLP endpoint through a RudderStack destination; skip it if product events are all you need.

| | Product events | Tracing |
| --- | --- | --- |
| What you get | One `ai_response_received` per answer, with totals, intent and outcome | One event per OpenTelemetry span (LLM call, tool call, chain step, agent) |
| Source | Wrappers, the LangChain handler, `tracked_query` | Any OpenTelemetry instrumentation |
| Use it for | Product analytics, audiences, feedback joined to answers | Latency and token analysis in the warehouse, forwarding to LLM observability tools |

## Choose a setup

- **Product analytics, not debugging.** The events land next to your other product events, keyed to the same `userId`, so you can build funnels, retention and audiences ("users whose refund questions went unresolved"). It complements tracing tools (Langfuse, LangSmith, Braintrust, APM): set `trace_id` to join the two, or export your OpenTelemetry spans through the same pipe ([Advanced: OpenTelemetry export](tracing.md#choose-a-setup)).

| Setup | Turn on | You get |
| --- | --- | --- |
| Product only (default) | Wrappers or framework integrations inside `ai_interaction` | `ai_response_received` and the other product events; no spans |
| Traces only | Your OpenTelemetry instrumentation and `register_tracing()` | One `ai_otel_span` per AI span; no product events unless you pass `product_events=True` |
| Both | `configure(emit_spans=True)` with your wrappers/integrations | Product events plus one `ai_otel_span` per model call, tool, retrieval and agent step; no OpenTelemetry SDK needed |

```python
# Product only
configure(analytics=analytics)
client = wrap_openai(OpenAI())
with ai_interaction(user_id=user_id, conversation_id=conversation_id):
    client.responses.create(model=model, input=prompt)

# Traces only: keep your instrumentation (opentelemetry-instrumentation-openai-v2, OpenInference, OpenLLMetry, ...)
tracing = register_tracing(analytics)

# Both: one flag on the product setup
configure(analytics=analytics, emit_spans=True)
client = wrap_openai(OpenAI())
with ai_interaction(user_id=user_id, conversation_id=conversation_id):
    client.responses.create(model=model, input=prompt)
```

Already exporting OpenTelemetry spans and adding `emit_spans`? Keep the processor: each model call is still sent once ([one span per call](#one-span-per-call-with-the-span-processor)). Examples: [`openai-quickstart`](../examples/openai-quickstart) (product only; `EMIT_SPANS=1` for both) and [`tracing-openai`](../examples/tracing-openai) (traces only).

## SDK wrapper and manual spans

`configure(emit_spans=True)` emits exactly one `ai_otel_span` per logical invocation through OpenAI, Anthropic, Bedrock and Google GenAI provider wrappers. The flag defaults off and is independent of `emit_llm_calls`. No new dependency or OpenTelemetry SDK installation is needed. A chat span starts at request entry and covers SDK retries and stream-usage fallback. Success, errors, early break, abort, unread streams and missing terminal events finish once. Spans use direct tracking, bypass product-event sampling, and still emit beyond the call-retention cap. Product usage and pending events are admitted before span transport; a failing transport or `on_error` cannot change their totals or order. Span setup, capture, normalization and transport failures are contained and reported through `on_error` or warnings; provider calls and manual callbacks still run. Context is copied with the safe normalizer. Only the invocation's own completion can claim its span ID; auxiliary callback reports and internal resends cannot.

```python
from rudderstack.ai import configure, span

configure(analytics=analytics, emit_spans=True)
with span(
    name="lookup_order",
    operation="execute_tool",
    attributes={"gen_ai.tool.name": "lookup_order"},
) as handle:
    result = lookup_order()
    handle.set_attributes({"app.order_found": result is not None})
```

The same helper supports `async with`; operations are `execute_tool`, `retrieval` and `invoke_agent`. Errors are recorded and re-raised unchanged. Handles expose `trace_id`, `span_id`, `set_attributes()` and idempotent `end()`. With the flag off, the helper returns a no-op handle with empty IDs.

Nesting uses `contextvars`: the nearest active, unfinished SDK span is a parent only when it belongs to the same interaction. A new interaction or `ai_task(parent_interaction_id=None)` inside another interaction's span falls back to the active OpenTelemetry context, else its own trace. Wrapper spans are active while provider work executes, including AFC tools and stream advancement, without leaking across concurrent calls or stream yields. With no SDK parent, a valid active OpenTelemetry API context supplies the trace and parent if the API is importable. Otherwise each interaction lazily allocates one random nonzero W3C trace, persisted as `sdk_trace_id` across JSON pause/resume. There is no interaction root span. These internal IDs do not change application `trace_id` or `link_trace_id` semantics.

Span ownership, identity, client, capture policy, trace and parent are captured when provider work starts: context entry for stream managers, and awaiting for deferred async calls. Span identity and conversation come from that owning interaction. A standalone manual span captures identity from the start context, including cookie identity; without identity it uses `ai_system`, the same fallback as product events. Ending or parsing under another user's context cannot change them.

SDK spans carry `context.wrapperLibrary.integration: "tracing"`, span schema v0.1 and OTLP `rudderstack.span_source: "wrapper"`, `"manual"` or `"integration"`. Chat spans contain `gen_ai.operation.name: "chat"`, provider, requested/served model, available usage, response ID, finish reasons and status/error. The shared OTel-independent builder handles OTLP encoding, masking, sensitive-attribute stripping and truncation for both SDK spans and the tracing exporter. Content follows `capture_content`, including when `emit_llm_calls=False`, and is masked once with the current masking pipeline and redact hook. Bytes nested in mappings, lists, tuples, sets, dataclasses and objects are stripped; primitive mapping keys are stringified, other keys dropped, sets become arrays, cyclic edges are omitted, and unsupported array items become null placeholders. Ordinary numeric dictionaries remain dictionaries. Pydantic models use Pydantic JSON serialization on both spans-on and spans-off content paths (`model_dump(mode="json")` for v2, JSON serialization for v1-style models): `Field(exclude=True)` values are omitted and `SecretStr` / `SecretBytes` values are masked. On main, with spans on, excluded fields and `SecretStr` values reached events; this fixes a released leak.

Retained `ai_llm_response_received` events carry the matching `span_id`, including delayed pending events and JSON-restored events. Overflow aggregates omit it; spans still emit. Restoring pending events never replays a span. A call settling after its interaction ended emits with its original interaction, trace and parent; its product event remains dropped. Two invocations returning the same response ID emit separate spans while the deduplicated product call joins the first one.

Known limit: duplicate-identity restores across tenants may lose a follow-up call; they never cross tenants.
Known limit: a span that starts while its interaction ID is ambiguous across live tenants, or unresolved, is dropped from product events; it is never resolved again and never reaches another tenant. Duplicate-identity snapshot restores never take over another tenant's paused object.
- Known limit: a detached span (no interaction in its context) that names an interaction ID reused across tenants can reach the wrong tenant when a paused original stays in use after its snapshot is restored, or when the ID is set after the span starts and every interaction with that ID ends before the span does. Give each tenant its own interaction IDs, or start such spans from the interaction's context.

New spans started after an ambient interaction ended use the current context's identity and analytics client, without capturing that ended interaction's trace, parent or interaction ID. Calls that started while the interaction was open retain their original owner when they settle later. `flush()` / `aflush()` and `shutdown()` / `ashutdown()` finish every still-pending wrapper span exactly once as unread/cancelled, including a streaming response that arrived after its interaction ended and was never read, closed or aborted. A terminal already observed completes with its known usage, including during pending cleanup. Completion runs on a background thread when draining, so a blocking analytics enqueue cannot exceed the flush or shutdown deadline. They do not read or close the stream body. Cancelling the owning async task finishes its span even while the provider decoder is blocked. Observer setup or response extraction failures finish the span with error status; an unsupported stream-helper shape finishes with unknown usage. The provider's return value is preserved.

Google GenAI AFC is a provider visibility limit: one span covers the logical request and all its AFC turns. Python reports the turns together in the final product call; that report carries the span ID, and earlier reports, if any, cannot carry it. The final response exposes only final-turn usage, so combined AFC usage remains unknown unless the streamed SDK supplies it.

With `emit_spans=True`, OpenAI and Anthropic `with_raw_response` paths finish only the span, without parsing the body or recording product calls, usage or content. With spans off, OpenAI non-streaming raw responses retain their existing parsing and product events, and product content keeps its existing normalization. Wrapper recognition is shared across import aliases and independently vendored copies in the same interpreter; wrapping an existing proxy uses its original client. Stream helpers and `with_streaming_response` managers start provider work on context entry; a manager never entered sends no request or span. Streamed `with_raw_response` and `with_streaming_response` managers emit when the HTTP response settles, without consuming its body: status and `http.response.status_code` are available, usage/content are not. Re-reading or parsing that response cannot emit another span.

### One span per call with the span processor

When `emit_spans` and a RudderStack span processor (`register_tracing` or `create_span_processor`) both see a model call, the SDK span is the one sent when it has an analytics client and its mandatory core fits the span size budget with room for completion timing and status. Otherwise the OTel span exports normally, and the SDK span follows its ordinary delivery path.

- An OpenTelemetry model-call span (the conventions [below](#product-events-from-spans): GenAI `chat` / `text_completion` / `generate_content`, OpenInference `LLM`, older OpenLLMetry `llm.request.type`) that starts inside any active wrapper call or integration chat ancestor in the current interaction is dropped by every RudderStack processor using a shared coverage mark. Manual tool, retrieval and agent middleware do not hide the call ancestor; ancestry stops at the interaction boundary. Other processors receive it unchanged. Exported descendants of a covered OTel model span keep their span IDs in the SDK owner’s trace; direct children use the SDK owner as parent, and deeper parent links stay intact. APM spans and user callbacks keep the original OTel data. Span-built product events still count the call once.
- For an active, still-recording model-call span observed by a processor outside an SDK call in the same open interaction, the first SDK call that starts directly inside it takes its place. The SDK span adopts its trace ID, span ID and parent span ID, and fixes the interaction's SDK trace, including pause snapshots. It sends normally through the SDK's own path; `ai_llm_response_received.span_id` carries the adopted ID. Later direct SDK calls inside that OTel span are ordinary children of that ID. Every RudderStack processor synchronously drops the replaced OTel span at end using a mark shared across processors, kept as long as the span lives and never evicted. The mark is shared by every copy of the package loaded in the process. If the OTel span ends on another thread before the SDK call takes its IDs, it is exported as usual and the SDK span is sent as its child under an ID of its own; a span is never sent by both. Filters, sampling, batching, tracing-client failures and processor shutdown do not decide SDK call delivery. Streaming completion can send the adopted SDK span after the OTel span ended.
- An outer model-call span with no SDK call inside is exported normally. A newer SDK span in between prevents adoption; the innermost active SDK span decides by start order.

The trade-off: RudderStack receives SDK attributes and the SDK call's timing under the OTel span's IDs, rather than the application's span attributes and timing. Non-RudderStack processors (APM) receive the original OTel span unchanged. No SDK attributes are copied onto it; usual processor identity tagging still applies.

Matching uses active context nesting, never times or model names. Limits:

- An SDK span that replaced or covered an OTel span sheds optional fields in this order after ordinary string truncation: (1) content span/resource/scope attributes and events identified by [`span-content-keys-v0.1.json`](../spec/fixtures/span-content-keys-v0.1.json), OTLP `status.message` and property `status_message`; (2) all other optional span attributes, resource/scope attributes, events, links, optional `gen_ai` entries and properties, and span `droppedAttributesCount`, `droppedEventsCount`, `droppedLinksCount`. Each group sheds largest compact-JSON UTF-8 value first; ties follow the [shared delivery rule](../spec/fixtures/FIXTURE-FORMAT.md#sdk-span-delivery-budget). The message identity/context, span IDs/name/kind/timing/status, session/interaction/conversation IDs, OTLP envelope/scope and core GenAI summary are never shed. Core span attribute keys, when present at admission, are `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.system`, `gen_ai.request.model`, `gen_ai.conversation.id`, `rudderstack.interaction_id`, `rudderstack.span_source`, `user.id`, `rudderstack.anonymous_id`. String shortening or shedding sets `truncated: true`; an ordinary oversized non-dedup span still drops.
- When RudderStack processors replace an OTel model span, the SDK span is the one kept; if the SDK's own client fails to deliver, that span is lost, as the call's product events are.
- If an earlier processor or admission hook already sent a child under an OTel model’s original IDs before RudderStack observed that parent, keep the original OTel parent as well as the SDK span. Buffered children still resolve to the SDK owner at export.
- Instrumentations that never make their span current cannot be matched.
- With two copies of the package loaded in one process, coverage and replacement work only when the copy making the SDK call also has a RudderStack processor registered; another copy's processor doesn't see that copy's active calls.
- An OpenAI Agents generation or response whose start callback arrives after a child reserved its ID repoints that reservation and unsent children only if no child was sent. If any child was already sent, it keeps the reserved ID, clears the replacement mark and sends normally; the OTel span also exports, preserving both trees.
- The bare `RudderStackSpanExporter` has no start hook; use the processor.
- A span is classified when it starts: model-call attributes added later cannot enable adoption. A recording unsampled span observed at start is eligible.
- Ended spans, ended interactions and spans observed in another interaction never adopt.

Python platform limits: UTC datetimes always serialize with millisecond precision and `Z`, regardless of `emit_spans`, in captured product-event content and spans. Python naive datetimes, non-UTC offsets, dates and times retain `isoformat()`. Python can raise only `BaseException` instances; a non-exception raise becomes Python's `TypeError`, which is recorded and re-raised unchanged. Dicts collapse equal keys such as `True` and `1` before capture and require hashable keys; the SDK cannot reconstruct lost entries. A custom `Mapping` preserving those entries retains both as `"true"` and `"1"`. Cancelling the owning async task finishes an unread stream span even outside an interaction, without reading or closing its body. Async early break does not reliably close an iterator immediately on Python; use `contextlib.aclosing`, close the stream, or end the interaction to finish its span promptly. Event sizing uses the RudderStack Python client's JSON serialization (including escaping/whitespace), enforcing the SDK event byte budget. Python floats use OTLP `doubleValue`, including integral floats; integers use `intValue` within the signed 64-bit range and `doubleValue` outside it, regardless of `emit_spans`.

## Set up

**Your app already uses OpenTelemetry** (Langfuse, Braintrust, Arize, Traceloop, Honeycomb, the distro): add the RudderStack span processor next to your vendor's. Use the processor, not only the exporter: the processor tags spans as they start (identity, `rudderstack.interaction_id`) and, with `link_trace_id=True`, gives the interaction its `trace_id`.

```python
from opentelemetry.sdk.trace import TracerProvider
from rudderstack.ai.tracing import create_span_processor

tracer_provider = TracerProvider()
tracer_provider.add_span_processor(create_span_processor())  # client and capture_content from configure()
```

With the Traceloop SDK: `Traceloop.init(processor=[create_span_processor(), *your_processors])`.

`register_tracing()` adds the processor to `tracer_provider=` when you pass one, else (with `set_global=True`, the default) to the global SDK `TracerProvider` your vendor or the distro already set. The returned handle's `shutdown()` then leaves that provider running. It raises `RuntimeError` when the global provider is not an SDK `TracerProvider`, or when the provider already has a RudderStack processor (reuse the first handle).

**No OpenTelemetry yet**: `register_tracing()` creates a `TracerProvider` (with `resource=`), makes it global unless `set_global=False`, and adds the processor:

```python
from opentelemetry.instrumentation.openai_v2 import OpenAIInstrumentor
from opentelemetry.sdk.resources import Resource
from rudderstack.ai.tracing import register_tracing

tracing = register_tracing(resource=Resource.create({"service.name": "chat-api"}))
OpenAIInstrumentor().instrument(tracer_provider=tracing.tracer_provider)
# ...
tracing.shutdown()  # exports pending spans and flushes the RudderStack client
```

`rudderstack.ai.flush()` also flushes the tracing client, but not spans still queued in the batch processor: call `tracing.force_flush()` for those.

**Exporter only** (`BatchSpanProcessor(RudderStackSpanExporter())`): raw spans without the join. Spans get no `interaction_id` and no identity from `ai_context`, and `ai_response_received` gets no `trace_id`.

**Serverless**: `processor="simple"` exports spans as they end; call `tracing.force_flush()` before the handler returns.

**gunicorn `--preload`**: the batch processor's export thread does not survive `fork()`, so call `register_tracing()` in each worker, from gunicorn's `post_fork(server, worker)` hook, not at import time.

Tested instrumentations ([`examples/`](../examples)): `opentelemetry-instrumentation-openai-v2` (`tracing-openai`), `openinference-instrumentation-langchain` (`tracing-langchain-openinference`), openai-v2 with `opentelemetry-instrumentation-fastapi` and `opentelemetry-processor-baggage` (`tracing-fastapi-chat`), `opentelemetry-instrumentation-anthropic` (`chat-app` with `RUDDERSTACK_TRACING=1`).

## Joined to the product events

An AI span that starts inside `ai_context` or `ai_interaction` gets, unless it already has them:

| Attribute | From |
| --- | --- |
| `user.id` | the interaction's `user_id`; outside one, the context's, else the `rl_user_id` cookie (only when the context sets neither ID) |
| `rudderstack.anonymous_id` | the interaction's `anonymous_id`; outside one, the context's, else the `rl_anonymous_id` cookie |
| `session.id` | the `rl_session` cookie |
| `gen_ai.conversation.id` | the interaction's or context's `conversation_id` |
| `rudderstack.interaction_id` | the active interaction's ID |

Other spans (HTTP, database) get none of them. A span that becomes an AI span after it started (OpenInference sets its kind later) gets them when it ends. Spans inside an `ai_task` never carry the requesting person's identity, not even from a parent span. Spans join the answer on `interaction_id`. With `link_trace_id=True` on the processor (`register_tracing` or `create_span_processor`), the interaction also adopts the first span's trace ID as its `trace_id` unless you set one (`trace_id=` or `set_trace_id()`), so `ai_response_received.trace_id` matches the spans' `trace_id`. Off by default: `trace_id` is then sent only when you pass one. MCP tool calls from the OpenAI Agents SDK follow the same rule through `rudderstack_mcp_tool_meta()`: they carry the interaction's `trace_id` when it has one, and the W3C `traceparent` only with `link_trace_id=True`; without either, neither the answer nor its MCP tool calls have a `trace_id` ([MCP joins](mcp.md#joining-the-calling-agent)).

## Product events from spans

If your model calls are already instrumented with OpenTelemetry (OpenLLMetry, OpenInference, the official GenAI instrumentations), `product_events=True` builds the interaction's product events from the spans, without a provider wrapper:

```python
tracing = register_tracing(product_events=True)
AnthropicInstrumentor().instrument(tracer_provider=tracing.tracer_provider)

with ai_interaction(user_id=user_id, conversation_id=chat_id):  # the interaction is still required
    reply = anthropic_client.messages.create(...)  # a plain client: its span is the call
```

| Span | Counts as |
| --- | --- |
| `gen_ai.operation.name` `chat`, `text_completion` or `generate_content` | one model call |
| `openinference.span.kind` `LLM` | one model call |
| `llm.request.type` `chat` or `completion` without `gen_ai.operation.name` (older OpenLLMetry) | one model call |
| `gen_ai.operation.name` `execute_tool`, `openinference.span.kind` `TOOL` | one tool call |
| `traceloop.span.kind = "tool"` (Traceloop / OpenLLMetry) | one tool call, name from `traceloop.entity.name` |
| anything else | nothing |

The first convention a span carries decides. A recorded call carries provider, model (response, else request), tokens (cache reads and writes included), response ID, cost from your prices, finish reason, and `time_to_first_token_ms` when the span has `gen_ai.response.time_to_first_chunk` (or `gen_ai.client.operation.time_to_first_chunk`). A span with status `ERROR` is a failed call, unpriced, its `error_type` from `http.response.status_code`, `error.type` or the exception event. With content capture on and no `response_text` given to `end()`, `response_text` is the output of the last successful LLM span. Calls from spans carry `integration: "tracing"` when they are the interaction's first, and the events go to the tracing setup's client. Spans outside an interaction, ending after it, or naming an interaction not open in this process produce no product events.

Span mapping rules (; shared cases in [`tracing-product-events-v0.1.json`](../spec/fixtures/tracing-product-events-v0.1.json)):

- Nested model calls: skip a model-call span only when a retained descendant model-call span in the same trace carries a response ID or usage attributes, and either has a response ID or shares any exact response/request model name with an overlapping time window (inclusive endpoints). The parent must have no response ID or the same response ID as that descendant; different response IDs keep both calls even when the model and time window match. A descendant with no usage attributes and no response ID never suppresses its richer parent; explicit zero token counts are usage evidence. A failed parent is skipped only for a failed descendant with the same model and overlapping window; a successful fallback never removes its failure. Keep the descendant. This includes descendants through non-model spans. Nesting alone is insufficient: different or unknown models without a response ID remain separate calls.
- OpenInference prep spans: skip an `openinference.span.kind = "LLM"` model-call span only if it has no token-usage attributes in any supported convention (including input, output and cache counts; zero counts are usage), no response ID, no output messages or text (including tool-only output), and status other than `ERROR`; another unrelated model-call span with usage (neither ancestor nor descendant) must share its interaction and trace and start between this span's start minus **1 ms** and the interaction end, inclusive. This covers overlapping calls and later LlamaIndex `_prepare_chat_with_tools` / `achat` root siblings in either end order. A lone span, a failed span, or usage in another trace/interaction cannot trigger this rule.
- Counting at End: every model-call span records immediately, retaining internal trace/span IDs, parent/ancestor IDs, raw request/response model, response ID, timing, usage/output presence, ERROR status and OpenInference LLM kind. These tags never appear in product or exported span events. After interaction finalizers, the interaction's synchronous end path applies both rules once to recorded span calls, before pending call events, totals, costs, breakdowns, primary model and answer selection. Skipped calls cannot provide evidence. Cycles are handled conservatively so a group retains a call. A call whose event was already emitted by an earlier adapter match is kept and counted, even if later spans make it redundant; published call events must agree with answer totals. Remaining pending calls close skipped positions in `call_index`. Processor/SDK flush and processor shutdown do not settle or hold model calls. At `maxCallsPerInteraction`, folded calls count conservatively and cannot provide individual span evidence; non-model ancestry is bounded by `maxMapEntries`.
- Pause/resume: pause finalizes and filters its segment before publishing its totals and pending calls, then clears that segment's calls and ancestry. Its calls do not count again after resume. Calls recorded during call/tool delivery passes before totals are captured join the paused segment. Calls accepted after capture remain pending for the next segment before the pause snapshot is returned. Those pending calls carry the same internal tags, including resolved ancestors through non-model spans, in `pending_calls[].span_source`; JSON restoration retains and validates them, so End can apply the rules across resume. Older snapshots without tags count conservatively.
- Cache writes: `gen_ai.usage.cache_write.input_tokens` takes precedence over `gen_ai.usage.cache_creation.input_tokens`, then `gen_ai.usage.cache_creation_input_tokens`, then `llm.token_count.prompt_details.cache_write`. Use the first valid nonnegative integer, including zero. Map it once to `cache_write_tokens` and apply the same cache-write price as cache creation; never sum aliases.
- Provider API IDs: product calls map only `anthropic.messages` → `anthropic`, `openai.chat` / `openai.responses` → `openai`, and `google.generative-ai` → `gcp.gemini`. The provider aliases are documented in [`providers-v0.1.json`](../spec/fixtures/providers-v0.1.json). Apply this explicit allow-list after the existing lowercase step; never split arbitrary names at a dot. `aws.bedrock`, `gcp.vertex_ai`, `gcp.gemini`, `azure.ai.openai`, `azure.ai.inference` and unknown dotted names stay unchanged. Raw OTLP provider attributes and the GenAI provider summary keep the reported label.
- Semantic Kernel: when `gen_ai.response.finish_reasons` is absent, read singular `gen_ai.response.finish_reason`. Strip the prefix through the last dot and lowercase the value: `FinishReason.STOP` / `STOP` → `stop`, `LENGTH` → `length`, `TOOL_CALLS` → `tool_calls`, `CONTENT_FILTER` → `content_filter`, case-insensitively. Unknown suffixes are lowercased too. Existing plural values keep their precedence and spelling.
- Traceloop / OpenLLMetry: after GenAI and OpenInference classification, `traceloop.span.kind = "tool"` identifies one `execute_tool` execution. Read the tool name from `traceloop.entity.name` after `gen_ai.tool.name` / `tool.name`, and arguments/result from `traceloop.entity.input` / `traceloop.entity.output` after the existing tool content keys. Successful and failed executions count in `tool_breakdown`; these entity content keys follow `capture_content` and masking. The default AI-span filter also exports these tools and attaches interaction context when they start.
- Mirascope native ops: parse `mirascope.response.usage` only if it is a JSON string of at most 64 KiB (65,536 UTF-8 bytes). Ignore malformed JSON, non-object JSON and invalid counts without throwing. Mirascope 2.8.2's `serialize_mirascope_usage` writes `input_tokens`, `output_tokens`, `cache_read_tokens`, `cache_write_tokens`, `reasoning_tokens` and `total_tokens`; map only the first four as independent fallbacks after existing GenAI and OpenInference usage keys. Zero counts are valid and existing counts win. Input tokens already include cache reads/writes; do not add them again. Ignore reasoning/total counts rather than deriving missing usage. Cache counts use registered cache pricing.

OpenLLMetry Anthropic instrumentation 0.63.0 can overcount streamed output before emitting the span: it adds cumulative message-delta usage to message-start usage. The mapper copies the output count directly, without summing deltas or total-token attributes. Streamed output from that version can read one token high; it's an upstream issue.

A call reported by both a wrapper and a span counts once: by response ID, otherwise the closest call from the other source with the same provider and a compatible model (equal, or one extends the other) whose time window overlaps within a millisecond, keeping the wrapper's token counts. A tool span without a call ID completes the same tool's call a wrapper counted instead of adding one.

## Frameworks through OpenTelemetry

Use the framework's instrumentation with `product_events=True` and keep one `ai_interaction` open until the run, including its stream, finishes. These setups were verified with Anthropic `claude-haiku-4-5`, tool execution, streaming, cache reads and writes, and provider errors. Register prices for your model; none ship with the SDK:

```python
from rudderstack.ai import ai_interaction, configure, register_price
from rudderstack.ai.tracing import register_tracing

configure(analytics=analytics, tool_breakdown=True)
register_price(
    "claude-haiku-4-5",
    provider="anthropic",
    input_per_mtok=1,
    output_per_mtok=5,
    cached_input_per_mtok=0.1,
    cache_write_per_mtok=1.25,
)
```

### Pydantic AI

Use [Pydantic AI's native instrumentation](https://ai.pydantic.dev/logfire/#using-an-alternative-observability-backend); no separate instrumentor is needed.

```sh
pip install "rudderstack-ai[tracing]==0.13.0" "pydantic-ai-slim[anthropic]==2.68.0" "anthropic==2.8.0"
```

```python
import os
from pydantic_ai import Agent, InstrumentationSettings

os.environ["ANTHROPIC_OPEN_TELEMETRY"] = "false"
tracing = register_tracing(analytics, product_events=True)
Agent.instrument_all(InstrumentationSettings(include_content=False))
agent = Agent("anthropic:claude-haiku-4-5", tools=[lookup_weather])
```

Keep `include_content=False`: Pydantic AI's default puts the conversation and answer on its agent spans (`pydantic_ai.all_messages`, `final_result`), which the SDK's content controls strip or mask. Disable the Anthropic SDK's own spans before creating clients to avoid overlapping instrumentation. Pass the same conversation ID to Pydantic AI and the interaction:

```python
with ai_interaction(user_id=user_id, conversation_id=chat_id):
    result = await agent.run(question, conversation_id=chat_id)
```

For streaming, consume `agent.run_stream(question, conversation_id=chat_id)` and its `stream_text()` inside the interaction. Native agent spans contain aggregate usage but do not count as additional model calls.

### Google ADK

Use [ADK's native tracing](https://google.github.io/adk-docs/observability/) and its [LiteLLM model wrapper](https://google.github.io/adk-docs/agents/models/) for Anthropic; no separate instrumentor is needed.

```sh
pip install "rudderstack-ai[tracing]==0.13.0" "google-adk==2.14.1" "litellm==1.109.1"
```

```python
import os
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm

os.environ["ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS"] = "false"
tracing = register_tracing(analytics, product_events=True)
agent = Agent(name="weather", model=LiteLlm(model="anthropic/claude-haiku-4-5"), tools=[lookup_weather])
```

Set `ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false` before ADK starts tracing: with the legacy telemetry schema (`ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN=1`), ADK otherwise puts prompts and responses on its spans, which the SDK's content controls strip or mask. Use the ADK session's ID as `conversation_id`, because native spans already carry it. After creating the session and runner:

```python
with ai_interaction(user_id=user_id, conversation_id=session.id):
    async for event in runner.run_async(user_id=user_id, session_id=session.id, new_message=message):
        ...
```

For streaming, pass `run_config=RunConfig(streaming_mode=StreamingMode.SSE)` and consume every event inside the interaction. ADK reports the requested model for LiteLLM calls; these runs verified a single Anthropic model, without routing or fallbacks. Agent spans do not add model calls.

## Options

`RudderStackSpanExporter(analytics=None, **options)`, `create_span_processor(analytics=None, processor="batch", propagate_identity=True, product_events=False, batch_config=None, link_trace_id=False, **options)` and `register_tracing(analytics=None, tracer_provider=None, resource=None, set_global=True, processor="batch", propagate_identity=True, product_events=False, batch_config=None, link_trace_id=False, **options)`:

| Option | Default | Meaning |
| --- | --- | --- |
| `analytics` | `configure()`'s client | Your RudderStack client. `ValueError` at registration when there is none, `TypeError` when it has no `track`. |
| `capture_content` | `configure()`'s value | Keep prompt and completion content (masked); per kind with `{"spans": {"messages", "tool_calls", "http"}}`, see [content capture](privacy.md#capture-policy). |
| `export_all_spans` | `False` | Export every span, not only AI spans. |
| `filter` | `None` | `(span) -> bool`; wins over `export_all_spans` and `is_ai_span`. |
| `resolve_identity` | `None` | `(span) -> {"user_id": ..., "anonymous_id": ...}`; falls back to the default when it returns neither or raises. |
| `max_event_bytes` | `32000` | Size limit per event. |
| `event_name` | `"ai_otel_span"` | Track event name. |
| `extra_properties` | `None` | A mapping or `(span) -> mapping`; never overrides the event's own properties. |
| `processor` | `"batch"` | Processor/setup only. `"batch"` or `"simple"`. |
| `propagate_identity` | `True` | Processor/setup only. A starting AI span inherits `user.id` / `session.id` from its nearest parent that has them (not inside `ai_task`). |
| `product_events` | `False` | Processor/setup only. See [above](#product-events-from-spans). |
| `link_trace_id` | `False` | Processor/setup only. Set the interaction's `trace_id` from the first span started inside it, when the app passed none. Off by default: `trace_id` is the app's own tracing ID. |
| `batch_config` | `None` (SDK defaults) | Processor/setup only. `BatchSpanProcessor` tuning: `max_queue_size`, `schedule_delay_millis`, `max_export_batch_size`, `export_timeout_millis`. |
| `tracer_provider`, `resource`, `set_global` | `None`, `None`, `True` | Setup only. Provider to add the processor to; resource of a new provider; reuse the global SDK provider, else make the new one global. |

`register_tracing` returns a `TracingHandle` with `tracer_provider`, `span_processor`, `exporter`, `owns_provider` (whether it created the provider), `force_flush()` and `shutdown()` (shuts the provider down only when it owns it, else just the processor). The processor's `force_flush()` and `shutdown()` first wait for pending intent classifications, then flush the RudderStack client; neither closes it.

**Which spans are exported** (`is_ai_span`): spans with any `gen_ai.*` attribute, an `openinference.span.kind` attribute, `traceloop.span.kind = "tool"` or an `ai.operationId` attribute. Parents such as HTTP spans are not exported, but `parent_span_id` still points at them.

**Identity**: `userId` from `user.id`, then `traceloop.association.properties.user_id`; `anonymousId` from `rudderstack.anonymous_id`, `session.id`, `traceloop.association.properties.session_id`, else the trace ID (each looked up on the span, then its resource). Outside `ai_context`, OpenInference's `using_attributes(user_id=..., session_id=...)`, Langfuse's `propagate_attributes(...)` or Traceloop's `set_association_properties(...)` set them.

**Errors** never raise into your app; they are logged on the `rudderstack.ai.tracing` logger.

## `ai_otel_span`

Schema: [`spec/ai-otel-span-v0.1.schema.json`](../spec/ai-otel-span-v0.1.schema.json), pinned across both SDKs by [`spec/fixtures/tracing-conformance-v0.1.json`](../spec/fixtures/tracing-conformance-v0.1.json). `messageId` is `<trace_id>-<span_id>`, so retries de-duplicate; `timestamp` is the span end time.

| Property | Notes |
| --- | --- |
| `schema_version` | `"0.1"` |
| `trace_id`, `span_id`, `parent_span_id` | lowercase hex; `parent_span_id` is `null` for root spans |
| `span_name`, `span_kind` | `span_kind`: `internal`, `server`, `client`, `producer`, `consumer` |
| `start_time`, `end_time`, `duration_ms` | ISO 8601 UTC with milliseconds; duration with microsecond precision |
| `status_code`, `status_message` | `unset`, `ok` or `error`; message only when set and content capture is on |
| `session_id`, `interaction_id`, `conversation_id` | from `session.id`, `rudderstack.interaction_id`, `gen_ai.conversation.id` |
| `gen_ai` | GenAI spans only: `provider_name`, `operation_name`, `request_model`, `response_model`, `input_tokens`, `output_tokens`, `finish_reasons`, `conversation_id` |
| `truncated` | `true` when attribute values were shortened to fit |
| `otlp` | a complete OTLP/JSON `ExportTraceServiceRequest` holding this one span |

`context.wrapperLibrary` is `{"name": "rudderstack-ai", "version": "<version>", "integration": "tracing"}`. `properties.otlp` can be posted unchanged with `Content-Type: application/json` to any OTLP/HTTP `/v1/traces` endpoint (CI checks every payload against a real OpenTelemetry Collector).

## Privacy

With content capture off (the default), the exporter removes these before export.

It also drops the span status description and `exception.message` / `exception.stacktrace` on exception events, keeping the status code, `exception.type` and other exception attributes; with capture on, the error text is kept and masked. Known content-key stripping, masking/redaction and always-stripped keys apply to span, event, resource, instrumentation scope and link attributes; app-defined custom attributes remain outside these rules.

| | Removed |
| --- | --- |
| Attribute keys | `gen_ai.input.messages`, `gen_ai.output.messages`, `gen_ai.system_instructions`, `gen_ai.tool.call.arguments`, `gen_ai.tool.call.result`, `gen_ai.retrieval.documents`, `gen_ai.retrieval.query.text`; `input.value`, `output.value`, `llm.prompt_template.template`, `llm.prompt_template.variables`, `reranker.query`; Vercel AI SDK `ai.response.*` text, objects, tool calls and files, `ai.toolCall.args`, `ai.toolCall.result`, `ai.request.text`, `ai.value(s)`, `ai.embedding(s)`, `ai.documents`, `ai.ranking`, `ai.decision.*`, `ai.response.providerMetadata`; OpenLLMetry `traceloop.entity.input`, `traceloop.entity.output`; Pydantic AI (its default `include_content=True`) `pydantic_ai.all_messages`, `all_messages_events`, `final_result`, `tool_arguments`, `tool_response`, `pydantic_ai.tool.deferral.metadata`, `pydantic_ai.decision.state` / `.questions` / `.route_questions` / `.answers`, `model_request_parameters`, `model_settings`, `embedding_settings`; tool definitions `gen_ai.tool.definitions`; Mirascope `mirascope.response.messages`, `mirascope.response.content`, `mirascope.trace.arg_values`, `mirascope.trace.output`, `mirascope.annotation.reasoning`; Eve `ai.response.tool_calls` |
| Attribute keys on one scope | `prompt` and `inputs` on spans from the `pydantic-ai` instrumentation scope, and Mirascope's `error.message` on its `mirascope.llm` and `mirascope.ops` scopes, masked like `exception.message`, and Eve's `agent.session.title` and `agent.channel.delivery.input` on its `eve.agent` scope (`SCOPED_CONTENT_ATTRIBUTE_KEYS`; a custom Mirascope tracer name doesn't match) |
| Attribute prefixes | `gen_ai.prompt`, `gen_ai.completion`, `llm.input_messages`, `llm.output_messages`, `llm.prompts`, `retrieval.documents`, `embedding.embeddings`, `reranker.input_documents`, `reranker.output_documents`, `ai.prompt` |
| Events | `gen_ai.choice`, `gen_ai.client.inference.operation.details`, `gen_ai.<role>.message` |

Pydantic AI's `metadata` (run metadata your app passes) and `gen_ai.agent.description` (written by your app) are exported as they are; keep personal data out of them.

With content capture on, every string in these attributes and events is masked like `prompt_text` (same patterns and `redact` hook); a value the hook withholds removes its attribute. Request headers (`ai.request.headers.*`, `http.request.header.*`, `http.response.header.*`), client addresses (`client.address`, `network.peer.address`, `http.client_ip`, `net.peer.ip`), user agents (`user_agent.original`, `http.user_agent`) and URL queries (`url.query`) are never exported. URLs (`url.full`, `url.path`, `http.url`, `http.target`) are kept and masked only with `capture_content={"spans": {"http": True}}`; query strings and fragments are removed (`http.route` is kept), also on the HTTP spans `export_all_spans` sends. Identity attributes are never removed; everything else your instrumentation records is exported, so use `filter` or a span processor to drop anything else sensitive.

## Size limits

SDK spans and the exporter keep the event the SDK builds, including properties, track context and identity, within `max_event_bytes` (default 32,000 bytes). The analytics client may add its own small envelope fields (`type`, `channel`, `library`, `integrations`, timestamps); those additions are outside this budget. It measures the SDK event using the RudderStack Python client's JSON serialization and, while it is over `max_event_bytes`, shortens the longest attribute string in `otlp` (appending `...[truncated]`, never below 256 bytes) and sets `truncated: true`. A span that still does not fit is dropped with a warning.

## Compatibility

| | Supported | Tested in CI |
| --- | --- | --- |
| `opentelemetry-api` / `-sdk` / `-exporter-otlp-proto-common` | `>=1.30.0,<2` | 1.30.0 and latest |


With `emit_spans=True`, framework integrations emit spans with
`rudderstack.span_source: integration`. LangChain chains use `invoke_agent`, model
runs use `chat`, tools use `execute_tool`, and retrievers use `retrieval`; parents
follow `parent_run_id`. Inline callbacks enter the invocation context before model
or tool execution, including LangChain batch/runnable executors that copy
`contextvars`. Pass the handler in the invocation configuration to observe the
whole tree. A manual `span()` inside a standalone run inherits its interaction,
trace and parent. OpenAI Agents follows SDK `parent_id`, including late parents,
handoffs, agents used as tools, function tools, generation/response spans, and
structural/custom nodes. Agents SDK tracing must be enabled.

Integration model spans own their calls. Wrapped provider clients executing in
these model contexts enrich the same span ID instead of emitting another model
span. Wrappers inside a chain, tool or agent emit children. This deduplication
requires framework context; explicit-ID fallback for lost context is out of scope.
Inputs, outputs, tool arguments/results and retrieved documents require
`capture_content`. With spans off, ordinary product events retain their behavior.

Claude queries emit a `Claude query` root with `invoke_agent` per query turn.
Task/Agent launches emit subagent `invoke_agent` spans; models and tools follow
`parent_tool_use_id`. Background Task IDs remain parents across query results and
later turns until completion or stream close. The CLI owns provider execution, so
spans time message observations rather than unseen provider requests. Streamed
message starts and repeated assistant fragments share a model span by message ID.
Model turns settle at the next turn, subagent completion or query result. An
unobserved launch attaches to the query root. A subagent answer exposed only as
tool-result usage gets a model span under its launch; matching input/cache usage
joins the last streamed model turn. A result without a message stream cannot
reconstruct this tree.

Python supports LangChain, OpenAI Agents SDK and Claude Agent SDK;
LangGraph and Deep Agents are covered through LangChain. The shared integration fixture is run by Python for all supported
frameworks; Python executor cases live alongside it without changing the shared
language-neutral fixture.

## Advanced: OpenTelemetry export

Three setups: product only (the default), traces only (your OpenTelemetry instrumentation and `register_tracing()`), or both (`configure(emit_spans=True)`); see [choose a setup](tracing.md#choose-a-setup). With `emit_spans` and the span processor together, each model call is still sent as one span.

`rudderstack.ai.tracing` (the `tracing` extra) sends each AI span from your OpenTelemetry instrumentation to RudderStack as one `ai_otel_span` event, or, with `register_tracing(product_events=True)`, builds the product events from spans instead of wrapping clients. Add `create_span_processor()` next to your vendor's processor, or let `register_tracing()` set one up. The span events join `ai_response_received` on `interaction_id`; `trace_id` is set from the spans only when you register the processor with `link_trace_id=True` ([the join](tracing.md#joined-to-the-product-events)). Options, event shape and limits: [docs/tracing.md](tracing.md).
