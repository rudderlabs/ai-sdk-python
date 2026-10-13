# rudderstack-ai

[![CI](https://github.com/rudderlabs/ai-sdk-python/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/rudderlabs/ai-sdk-python/actions/workflows/ci.yml)

Product analytics for the AI features in your Python backend. `rudderstack-ai` wraps your OpenAI or Anthropic client, LangChain / LangGraph / Deep Agents runs, or Claude Agent SDK queries, and sends standard [AI events (spec v0.2)](https://github.com/rudderlabs/ai-sdk-python/blob/main/spec/ai-events-v0.2.schema.json) through the RudderStack client you already use.

- **One event per answer.** However many model calls, agents or tool steps an answer takes, you get one `ai_response_received` with its totals: tokens, cost, latency, models, tool calls, status.
- **Joinable.** The prompt, the answer and later feedback share an `interaction_id`, and every event carries `conversation_id`. Your app adds `intent` and `outcome`, so you can build audiences such as "users whose refund questions went unresolved".
- **Never in the way.** The original client is not modified, tracking errors are swallowed, and provider errors reach your code unchanged.
- **Private by default.** Prompt, answer and feedback text are sent only if you turn on content capture.
- **Traces too, if you want them.** `rudderstack.ai.tracing` sends your OpenTelemetry AI spans as `ai_otel_span` events through the same client, joined to the product events by `trace_id` and `interaction_id`.

Server-side only: events are emitted where the model calls happen. The Node.js counterpart is [`@rudderstack/ai`](https://github.com/rudderlabs/ai-sdk-node); both emit identical events.

## Use cases

One package, three ways to use it. Each costs nothing for the others: OpenTelemetry is installed and imported only with the `tracing` extra.

**Product events only.** One `ai_response_received` per answer, from a wrapped client.

```python
# pip install "rudderstack-ai[openai]"
rudderstack.ai.configure(analytics=rudder_analytics)
client = wrap_openai(OpenAI())
with ai_interaction(user_id=user.id, conversation_id=chat.id):
    client.chat.completions.create(model="gpt-4.1-mini", messages=messages)
```

**Tracing only.** Any OpenTelemetry instrumentation; each AI span becomes one `ai_otel_span` event (see [Tracing](#tracing)).

```python
# pip install "rudderstack-ai[tracing]" opentelemetry-instrumentation-openai-v2
from rudderstack.ai.tracing import register_tracing

tracing = register_tracing(rudder_analytics)
OpenAIInstrumentor().instrument(tracer_provider=tracing.tracer_provider)
```

**Both, joined.** Spans started inside an interaction carry its `interaction_id` and identity, and the interaction's `ai_response_received.trace_id` is the spans' trace id.

```python
# pip install "rudderstack-ai[anthropic,tracing]" opentelemetry-instrumentation-anthropic
rudderstack.ai.configure(analytics=rudder_analytics)
tracing = register_tracing()  # client and capture_content from configure()
AnthropicInstrumentor().instrument(tracer_provider=tracing.tracer_provider)
client = wrap_anthropic(Anthropic())
with ai_interaction(user_id=user.id, conversation_id=chat.id):
    client.messages.create(model="claude-haiku-4-5", max_tokens=1024, messages=messages)
```

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Identity from the browser](#identity-from-the-browser)
- [Background agents](#background-agents)
- [Configuration](#configuration)
- [Events](#events)
- [Privacy and content capture](#privacy-and-content-capture)
- [Cost](#cost)
- [Adoption tag: `context.wrapperLibrary`](#adoption-tag-contextwrapperlibrary)
- [Tracing](#tracing)
- [Compatibility](#compatibility)
- [Limitations](#limitations)
- [Examples](#examples)

## Install

Python 3.12 or later. Install the extra for each library you use:

```bash
pip install "rudderstack-ai[openai]"            # or: uv add "rudderstack-ai[openai]"
pip install "rudderstack-ai[anthropic]"
pip install "rudderstack-ai[langchain]"         # LangChain, LangGraph, Deep Agents
pip install "rudderstack-ai[claude-agent-sdk]"
pip install "rudderstack-ai[tracing]"           # OpenTelemetry spans (rudderstack.ai.tracing)
pip install "rudderstack-ai[all]"
```

The package has no dependencies of its own; the `tracing` extra adds `opentelemetry-api`, `opentelemetry-sdk` and `opentelemetry-exporter-otlp-proto-common`. It sends events through your RudderStack Python SDK client ([`rudder-sdk-python`](https://github.com/rudderlabs/rudder-sdk-python)) and never creates one. Both packages share the `rudderstack` namespace: `rudderstack.analytics` and `rudderstack.ai`.

## Quick start

Configure once at startup with your existing client, either the module or a `Client` instance:

```python
import rudderstack.analytics as rudder_analytics
import rudderstack.ai

rudder_analytics.write_key = "<WRITE_KEY>"
rudder_analytics.dataPlaneUrl = "<DATA_PLANE_URL>"

rudderstack.ai.configure(analytics=rudder_analytics)
```

If the events load into a warehouse, also set up the [tracking plan and cost column types](#warehouse-column-types).

### OpenAI

`chat.completions.create` / `parse` / `stream` and `responses.create` / `parse` / `stream`, sync and async, streaming or not.

```python
from openai import OpenAI
from rudderstack.ai import ai_context, ai_interaction
from rudderstack.ai.openai import wrap_openai

client = wrap_openai(OpenAI())

with ai_context(user_id=user.id, conversation_id=chat.id, feature="support_bot"):
    with ai_interaction(intent="refund_request") as interaction:
        reply = client.chat.completions.create(model="gpt-4.1-mini", messages=messages)
        interaction.set_outcome("resolved")

return {"answer": reply.choices[0].message.content, "interaction_id": interaction.id}
```

`AzureOpenAI` and OpenAI-compatible endpoints work the same way; pass `provider="azure.ai.openai"` (or `openrouter`, `vllm`...) to label them.

### Anthropic

`messages.create` (including `stream=True`), `messages.parse` and the `messages.stream()` helper, plus the same under `beta.messages`; sync and async.

```python
from anthropic import Anthropic
from rudderstack.ai import ai_interaction
from rudderstack.ai.anthropic import wrap_anthropic

client = wrap_anthropic(Anthropic())

with ai_interaction(user_id=user.id, conversation_id=chat.id, feature="writer"):
    with client.messages.stream(model="claude-haiku-4-5", max_tokens=1024, messages=messages) as stream:
        for text in stream.text_stream:
            print(text, end="")
```

For `AnthropicBedrock` or `AnthropicVertex`, pass `provider="aws.bedrock"` or `provider="gcp.vertex_ai"`.

### LangChain, LangGraph and Deep Agents

One callback handler. Subagent usage is attributed by agent name.

```python
from rudderstack.ai.langchain import RudderStackCallbackHandler

handler = RudderStackCallbackHandler()

result = agent.invoke(
    {"messages": messages},
    config={
        "callbacks": [handler],
        "metadata": {"user_id": user.id, "conversation_id": chat.id, "intent": "refund_request"},
    },
)
```

Without an active `ai_interaction`, the handler opens one per root run and reads identity from the run `metadata` (`user_id`, `anonymous_id`, `conversation_id`, `interaction_id`, `feature`, `intent`, `trace_id`). Inside an `ai_interaction`, it reports into that interaction instead.

### Claude Agent SDK

`tracked_query` is a drop-in for `claude_agent_sdk.query()`. Cost and per-model usage come from the SDK's final `ResultMessage`.

```python
from rudderstack.ai import ai_context
from rudderstack.ai.claude_agent_sdk import tracked_query

with ai_context(user_id=user.id, conversation_id=chat.id):
    async for message in tracked_query(prompt=question, options=options, feature="ops_agent"):
        ...
```

With `ClaudeSDKClient`, wrap its response stream: `async for message in tracked_messages(client.receive_response()): ...`, or map a result yourself with `record_claude_result(result_message)`.

**Multi-turn sessions.** On a resumed session (`options.resume`) and on every later turn of a `ClaudeSDKClient`, the SDK reports `model_usage` and `total_cost_usd` for the whole session so far. Store `usage_snapshot(result_message)` with the session and pass it to the next turn, so each event covers that turn alone:

```python
from rudderstack.ai.claude_agent_sdk import tracked_query, usage_snapshot

async for message in tracked_query(
    prompt=question,
    options=ClaudeAgentOptions(resume=session.id),
    usage_baseline=session.usage,  # None on the first turn
):
    if isinstance(message, ResultMessage):
        session.usage = usage_snapshot(message)  # JSON-serialisable
```

Without a baseline, a resumed `tracked_query` counts the turn's tokens from the turn itself and prices them with your registered prices; with no price registered it sends no cost rather than the session's. Subagents' output tokens can then be undercounted (the SDK streams their messages with the stream-start count), and models the SDK only restored from the transcript are left out.

### Feedback

Return `interaction.id` with the answer, and send feedback from your server:

```python
from rudderstack.ai import track_action

track_action(
    "feedback_given",
    interaction_id=body.interaction_id,
    conversation_id=body.conversation_id,
    user_id=user.id,
    action_details={"feedback_type": "thumbs", "feedback_value": False},
)
```

Action types: `feedback_given`, `feedback_retracted`, `copied_response`, `shared`, `reported`, `regenerated`. When a user takes their feedback back, send `feedback_retracted` with the same `feedback_type` (and the retracted `feedback_value`, for context): it clears the interaction's feedback, so the latest `feedback_given` or `feedback_retracted` per `interaction_id` is the final state. `conversation_id` is required (from the argument or the current `ai_context`); without it the event is dropped with a warning.

## How it works

- **`ai_context`** sets identity once per request: `user_id`, `anonymous_id`, `conversation_id`, `feature`, and optionally a client and extra track `context`. It uses `contextvars`, so concurrent requests and asyncio tasks don't mix. Nested contexts inherit what they don't set.
- **`ai_interaction`** is one prompt and one answer. Every instrumented model call inside it is aggregated, and `ai_response_received` is sent when the block exits. An exception leaving the block sets the status (`error`, `timeout` or `cancelled`) and is re-raised unchanged.
- **Adapters** (`wrap_openai`, `wrap_anthropic`, the LangChain handler, `tracked_query`) only report calls into the active interaction. Calls are de-duplicated on the provider response ID, so a wrapped client used by LangChain with the handler attached is counted once.
- **Calls outside an interaction** still produce a valid event of their own: `trigger: "user"` when identity is in context, otherwise `trigger: "system"` with `anonymousId: "ai_system"` and a minted `conversation_id`. The SDK never invents an `anonymousId` when a `userId` is set: read the browser SDK's cookies ([Identity from the browser](#identity-from-the-browser)) to stitch profiles. No prompt event is sent for them.
- **The prompt event is held** until the first model call starts (or the interaction ends), so it goes through the same client and carries the same integration tag as the answer. It keeps its original timestamp.

### Streaming to the browser

When a handler returns a stream, the interaction must stay open until the stream ends. Pass the generator through `interaction.bind()`:

```python
from fastapi.responses import StreamingResponse

with ai_interaction(user_id=user.id, conversation_id=chat.id) as interaction:

    async def tokens():
        stream = await client.chat.completions.create(model="gpt-4.1-mini", messages=messages, stream=True)
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    body = interaction.bind(tokens())
return StreamingResponse(body, headers={"x-interaction-id": interaction.id})
```

A provider stream that is closed or abandoned before it completes counts as a cancelled call, so the answer is `cancelled` when that was the last call; a stream passed to `bind()` and closed early by the client ends the interaction as `cancelled`. For OpenAI chat streams, the wrapper asks for usage in the final chunk (`stream_options.include_usage`) and hides that extra chunk unless you requested it yourself.

### Intent, outcome and trace ID

```python
with ai_interaction(
    user_id=u, conversation_id=c, intent="refund_request", trace_id=langfuse_trace_id
) as interaction:
    ...
    interaction.set_intent("order_status")  # known only later: goes on the response event
    interaction.set_outcome("escalated")
    interaction.set_trace_id(trace_id)
```

`intent` given at the start goes on the prompt and response events; `outcome` and `trace_id` go on `ai_response_received`. All are free-form strings. `trace_id` links the interaction to Langfuse, LangSmith or an OpenTelemetry trace. With [tracing](#tracing) registered, the first span started inside the interaction sets `trace_id` for you, unless you set one.

### Manual instrumentation

For a client without an adapter, report calls yourself:

```python
with ai_interaction(user_id=u, conversation_id=c) as interaction:
    result = my_llm.generate(prompt)
    interaction.record_call(
        provider="acme",
        model="acme-large",
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        response_id=result.id,
        finish_reason=result.stop_reason,
    )
    interaction.end(response_text=result.text)  # optional: end early, with the answer (content capture only)
```

For frameworks with their own lifecycle hooks, `start_interaction()` creates an interaction without entering it; wrap work in `interaction.activate()` and call `interaction.end()`.

## Identity from the browser

When the page runs the RudderStack JavaScript SDK (v3), its cookies arrive with every same-origin request. The SDK reads them so server-side AI events carry the browser's `anonymousId` and session, with no identity plumbing in your app.

**Middleware** (`rudderstack.ai.middleware`; no extra, and importing it imports no framework) covers every interaction, adapter call and `track_action` in the request:

```python
from rudderstack.ai.middleware import AIContextMiddleware, DjangoAIContextMiddleware, init_flask

app.add_middleware(AIContextMiddleware)  # Starlette / FastAPI (any ASGI app; HTTP and WebSocket)

MIDDLEWARE = [..., "rudderstack.ai.middleware.DjangoAIContextMiddleware"]  # Django settings (sync and async)

init_flask(app)  # Flask: before_request / teardown_request hooks
```

A WebSocket connection keeps the cookies of its handshake for its whole life: a session that expires meanwhile stays on its events until the client reconnects.

**`request`**: pass the incoming request (Starlette, Django, Flask or Werkzeug, an ASGI scope, a WSGI environ, or a mapping of headers) to `ai_interaction`, `start_interaction` or `ai_context`:

```python
with ai_interaction(request=request, user_id=user.id) as interaction:
    ...
```

**`cookies`**: a raw `Cookie` header or a name → value map, for queues, WebSockets or apps that read cookies elsewhere:

```python
with ai_interaction(cookies={"rl_anonymous_id": anonymous_id, "rl_session": session}):
    ...
```

| Cookie | Becomes | Rule |
| --- | --- | --- |
| `rl_anonymous_id` | `anonymousId` | Unless set explicitly |
| `rl_session` | `context.sessionId` | The session ID only (a number, as the JavaScript SDK sends it); never `sessionStart`; none once its `expiresAt` has passed |
| `rl_user_id` | `userId` | Fallback only: not used when you (or `ai_context`) set a `user_id` or an `anonymous_id` |

Only these three cookies are read and kept; other cookies of the request never are. `rl_user_id` stays in the browser after logout unless your page calls the JavaScript SDK's `reset()`, so on a shared browser it can name the previous user: pass the server's own `user_id` (or an `anonymous_id` for a logged-out visitor) when you know it, or set `identity_from_cookies=False`.

- **Precedence:** explicit interaction arguments, then explicit `ai_context` values, then cookies. A `context["sessionId"]` you set yourself wins too.
- **Unreadable cookies** are skipped silently (debug log on the `rudderstack.ai` logger); tracking never raises.
- **`ai_task` never reads cookies**, even inside a request that has them: background runs never act as the person.
- **Opt out** with `configure(identity_from_cookies=False)`, or per interaction with `identity_from_cookies=False` (which also overrides a global `False` with `True`). `request` and `cookies` are then ignored for identity.
- **Decoding** is a port of `getDecryptedValue` from [`@rudderstack/analytics-js-cookies`](https://www.npmjs.com/package/@rudderstack/analytics-js-cookies), checked against a fixture generated with that package. Legacy v1.1 SDK cookies (`RudderEncrypt:`, AES) are not supported; upgrade the browser SDK to v3.

## Background agents

Use `ai_task` for LLM work no user is waiting on: a scheduled job, a webhook or queue worker, a Slack-triggered bot, or a sub-agent another agent hands work to. It is a `system`-triggered interaction: no `ai_user_prompt_created`, one `ai_response_received` per run.

```python
from rudderstack.ai import ai_context, ai_task

with ai_context(account_id=workspace.id):  # set once for the whole worker
    with ai_task("alert-triage", on_behalf_of=alert.owner_id, trigger_source="schedule") as run:
        summary = summarise(alert)  # wrapped clients report into the run
        run.set_outcome("resolved")
```

It works as `with`, `async with` or a decorator (`@ai_task("nightly-digest")`, sync or async; each call is its own run).

- **Actor vs beneficiary.** The actor of a background run is the system: `userId` stays unset (`anonymousId` is `ai_system`) and an `ai_context` `user_id`, `anonymous_id` or `conversation_id` is not used, so machine activity never counts as a person's activity. Put the customer in `account_id` and the human the work is for in `on_behalf_of`. Pass `user_id=` only for a service identity of your own.
- **Chaining.** Inside another interaction or task, a task is chained to it: `parent_interaction_id` is the current interaction's ID, `conversation_id` its conversation and `trigger_source` defaults to `agent`. It also inherits `account_id` and `on_behalf_of`. Pass `parent_interaction_id="..."` to link a run started elsewhere (e.g. from a queue message), or `parent_interaction_id=None` to start a new chain.
- **Flush.** On exit, success or error, the task ends and then calls the RudderStack client's `flush()` (awaited under `async with`), so a cron job, worker or Lambda delivers its events before it stops. Pass `flush=False` for nested tasks or long-lived workers. A failing flush is logged, never raised; errors from your code propagate unchanged and mark the run `error`, as with `ai_interaction`.

`ai_interaction` and `start_interaction` accept the same fields (`account_id`, `on_behalf_of`, `trigger_source`, `task_name`, `parent_interaction_id`) without the defaults, and `track_action` takes `account_id` and `on_behalf_of` for late feedback on a background run. See [`examples/background-agent`](examples/background-agent).

## Configuration

```python
import rudderstack.ai

rudderstack.ai.configure(
    analytics=rudder_analytics,  # global fallback client
    prices={
        "gpt-4.1-mini": {"input_per_mtok": 0.25, "output_per_mtok": 2.00, "cached_input_per_mtok": 0.025}
    },
    capture_content=False,  # prompt_text, response_text, feedback_text
    emit_llm_calls=False,  # also send one ai_llm_response_received per model call
    tool_breakdown=False,  # add calls, failures and duration per tool name to ai_response_received
    identity_from_cookies=True,  # anonymousId, context.sessionId and a fallback userId from browser cookies
    redact=None,  # extra masking hook for opt-in text, after the built-in patterns; False turns masking off
    event_rules=None,  # {"tools": {...}}: declared tool events
    classifier=None,  # intent classification with your own model client or classify function
)
```

`configure()` changes only the arguments you pass; `prices` are merged into the registered prices (call `clear_prices()` to start over). The prices above are placeholders: use your own rates.

| Option | Default | Description |
| --- | --- | --- |
| `analytics` | `None` | RudderStack client used when nothing more specific is set. |
| `prices` | none | Per-model prices in USD per 1M tokens, merged into the registry (see [Cost](#cost)). |
| `capture_content` | `False` | Send prompt, response and feedback text. |
| `emit_llm_calls` | `False` | Also send `ai_llm_response_received` for each model call. Totals belong on `ai_response_received`; don't sum both. |
| `tool_breakdown` | `False` | Add [`tool_breakdown`](#tool-breakdown) to `ai_response_received`. `ai_interaction(tool_breakdown=...)` and `ai_task(tool_breakdown=...)` override it per run. |
| `identity_from_cookies` | `True` | Read the RudderStack JavaScript SDK's cookies on a request (see [Identity from the browser](#identity-from-the-browser)). |
| `classifier` | `None` | [Intent classification](#intent-classification). An invalid value logs a warning and leaves it off. |
| `event_rules` | `None` | `{"tools": {tool_name: rule}}`: [declared tool events](#declared-tool-events). |
| `redact` | built-in patterns | A `(text) -> str` hook run after the built-in [masking](#masking), or `False` to send opt-in text unmasked. `None` restores the default. |

**Which client is used.** `ai_interaction(analytics=...)` > `ai_context(analytics=...)` > the adapter's `analytics=` (`wrap_openai(client, analytics=...)`, `RudderStackCallbackHandler(analytics=...)`, `tracked_query(analytics=...)`) > `configure(analytics=...)`. With no client anywhere, events are dropped with a debug log.

**Logging.** The package logs to the `rudderstack.ai` logger: warnings for dropped `ai_user_action` events, debug messages for swallowed tracking errors.

**Serverless.** The RudderStack client sends events from a background queue. In AWS Lambda and similar runtimes, call `rudderstack.ai.flush()` before the handler returns (`ai_task` does this for you): it waits for pending classifications, then flushes every client the SDK used (the configured one and any passed to a wrapper, context or interaction).

### API reference

| Name | Signature |
| --- | --- |
| `configure` | `configure(*, analytics=..., prices=None, capture_content=..., emit_llm_calls=..., tool_breakdown=..., identity_from_cookies=..., redact=..., event_rules=..., classifier=...)` |
| `ToolRule` | `ToolRule(event, properties=None, when=None)`: one [declared tool event](#declared-tool-events) rule |
| `register_price` | `register_price(model, *, input_per_mtok, output_per_mtok, cached_input_per_mtok=None, cache_write_per_mtok=None, provider=None)` |
| `clear_prices` | `clear_prices()` |
| `ai_context` | `ai_context(*, user_id=None, anonymous_id=None, conversation_id=None, feature=None, analytics=None, context=None, account_id=None, on_behalf_of=None, request=None, cookies=None)` |
| `ai_interaction` | `with` / `async with ai_interaction(*, user_id=None, anonymous_id=None, conversation_id=None, feature=None, intent=None, trace_id=None, input_method=None, prompt_text=None, interaction_id=None, analytics=None, capture_content=None, context=None, trigger="user", account_id=None, on_behalf_of=None, trigger_source=None, task_name=None, parent_interaction_id=None, tool_breakdown=None, request=None, cookies=None, identity_from_cookies=None, classify=None)` |
| `ai_task` | `ai_task(task_name, *, flush=True, parent_interaction_id=<current>, account_id=None, on_behalf_of=None, trigger_source=None, user_id=None, anonymous_id=None, conversation_id=None, interaction_id=None, feature=None, intent=None, trace_id=None, analytics=None, capture_content=None, context=None, tool_breakdown=None, classify=False)`: an `AITask` (`with`, `async with`, decorator) |
| `start_interaction` | `start_interaction(*, input_method=None, prompt_text=None, emit_prompt=True, trigger="user", **interaction_fields)` |
| `Interaction` | `.id`, `.set_intent()`, `.set_outcome()`, `.set_trace_id()`, `.set_primary_model()`, `.record_call()`, `.record_tool_call()`, `.record_tool_result()`, `.bind()`, `.activate()`, `.end()` |
| `track_action` | `track_action(action_type, *, interaction_id, conversation_id=None, action_details=None, user_id=None, anonymous_id=None, analytics=None, context=None, account_id=None, on_behalf_of=None)` |
| `current_context`, `current_interaction` | the active `AIContext` / `Interaction`, or `None` |
| `rudderstack.ai.middleware` | `AIContextMiddleware(app)` (ASGI), `DjangoAIContextMiddleware(get_response)`, `init_flask(app)` |
| `unwrap` | `unwrap(client)`: the original client of a wrapped one |
| `propagate` | `propagate(fn)`: `fn` run with the current interaction and `ai_context`, for `ThreadPoolExecutor` / `run_in_executor`, which don't copy context (`asyncio.to_thread` does) |
| `estimate_cost`, `register_prices` | `estimate_cost(provider, model, input_tokens, output_tokens, cached_input_tokens=0, cache_write_tokens=0, cache_write_1h_tokens=0)`; `register_prices({model: price})` |
| `error_type_for_exception`, `status_for_exception` | the spec `error_type` / `response_status` of an exception, for custom adapters (`record_call(error_type=...)`) |
| `LIBRARY_NAME`, `SYSTEM_ANONYMOUS_ID` | `"rudderstack-ai"`, `"ai_system"` (the `anonymousId` of events without identity) |
| `flush`, `aflush` | `flush(timeout=None) -> bool`, `await aflush(timeout=None) -> bool`: wait for pending [classifications](#intent-classification), then flush every RudderStack client the SDK used |
| `Classifier`, `Turn` | `Classifier(client=None, model=None, intents=None, outcomes=(...), intent_summary=False, timeout_ms=5000, classify=None)`; `Turn`: what `classify` receives |
| `rudderstack.ai.openai.wrap_openai` | `wrap_openai(client, *, analytics=None, provider="openai", stream_usage=None)`: streamed chat calls ask for usage (`stream_options.include_usage`) when `stream_usage=True`, or when it is unset and the client talks to api.openai.com; set it to `True` for a compatible endpoint that supports it (otherwise streamed calls there stay unpriced), `False` never to ask |
| `rudderstack.ai.anthropic.wrap_anthropic` | `wrap_anthropic(client, *, analytics=None, provider="anthropic")` |
| `rudderstack.ai.langchain.RudderStackCallbackHandler` | `RudderStackCallbackHandler(*, analytics=None, emit_prompt=True, trigger="user", agent_name=None)` |
| `rudderstack.ai.claude_agent_sdk.tracked_query` | `tracked_query(*, prompt, options=None, transport=None, analytics=None, usage_baseline=None, **interaction_fields)` |
| `rudderstack.ai.claude_agent_sdk.tracked_messages` | `tracked_messages(messages, *, analytics=None, prompt_text=None, usage_baseline=None, resumed=False, **interaction_fields)`: same, for any message stream |
| `rudderstack.ai.claude_agent_sdk.record_claude_result` | `record_claude_result(result, interaction=None, *, calls_by_model=None, primary_model=None, usage_baseline=None, end=True, **interaction_fields)` |
| `rudderstack.ai.claude_agent_sdk.usage_snapshot` | `usage_snapshot(result)`: the session's cumulative usage, for the next turn's `usage_baseline` |

Every public function and class has a docstring with the details; the package ships type hints (`py.typed`).

## Events

All events are `track` calls. Every event has `conversation_id` and `interaction_id`, plus `feature` when set; the spec version travels in `context.wrapperLibrary.specVersion`. IDs the SDK mints (`interaction_id`, and `conversation_id` when you don't give one) are UUID v4 strings; IDs you pass are used as given. The JSON Schema is in [`spec/ai-events-v0.2.schema.json`](https://github.com/rudderlabs/ai-sdk-python/blob/main/spec/ai-events-v0.2.schema.json); use it in a tracking plan.

**Run fields** (optional, sent only when set, never `null`). The prompt, per-call and response events of an interaction carry all five; `ai_user_action` carries `account_id` and `on_behalf_of`.

| Property | Notes |
| --- | --- |
| `account_id` | Customer, workspace or tenant the work is for. Sent as a property only: no group ID is set. |
| `on_behalf_of` | The human who requested or owns the work. Not the actor: `userId` stays unset on `ai_task` runs. |
| `trigger_source` | Why the run started: `schedule`, `webhook`, `slack`, `queue`, `agent`, `api`, `user`, or your own value. |
| `task_name` | The job or task being run, e.g. `alert-triage`. |
| `parent_interaction_id` | The interaction that started this one (agent hand-offs, sub-tasks). |

### `ai_user_prompt_created`

```json
{
  "conversation_id": "7d1f3c2a-9b4e-4c8d-a6f1-2e5b8c9d0a3f",
  "interaction_id": "0b6e2f4a-3c1d-4e7f-9a8b-5c6d7e8f9a0b",
  "feature": "support_chat",
  "input_method": "text",
  "intent": "refund_status"
}
```

Optional: `input_method`, `intent`, `prompt_text` (content capture only).

### `ai_response_received`

One per answer: an OpenAI tool loop with two model calls, priced with a registered price:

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
| `response_status` | `success`, `error`, `timeout` or `cancelled`. The last call decides: a failed call followed by a successful retry is `success`; a last call that failed is `error`, or `timeout` / `cancelled` when it timed out or was cancelled (including a stream closed before it completed). |
| `error_type` | On non-success: `rate_limit` (every HTTP 429, including OpenAI's `insufficient_quota`), `timeout` (also HTTP 408 and 504), `cancelled`, `auth_error`, `invalid_request`, `connection_error`, `api_error`, or a framework value (e.g. `max_turns`). A failed OpenAI Responses object (`status: failed`) is `api_error`. |
| `trigger` | `user`, or `system` for `ai_task` runs and calls without identity. |
| `primary_model`, `primary_provider` | The model set with `set_primary_model()` (until a later successful call), else the model of the last successful call (the main agent's model for the Claude Agent SDK); when no call succeeded, the model of the last attempted call. Providers use OTel `gen_ai.provider.name` values. |
| `latency_ms`, `time_to_first_token_ms` | From the start of the interaction. |
| `llm_call_count`, `tool_call_count` | `tool_call_count` counts every tool the model invoked, provider-hosted ones included: Anthropic `tool_use`, `server_tool_use` and `mcp_tool_use` blocks; OpenAI function calls and Responses built-in tool calls (`web_search_call`, `file_search_call`, `code_interpreter_call`, `mcp_call`...). A tool call reported by both a provider wrapper and the LangChain handler counts once (matched by its tool call ID). |
| `total_input_tokens` | Includes cached and cache-write tokens, for every provider. |
| `total_cached_input_tokens` | Cache reads. |
| `total_cost_usd` | Sum of the priced calls; only when every successful call was priced. |
| `usage_breakdown` | One entry per agent, provider and model, with `call_count` and `total_tokens`. Entries sum to the totals. `agent_name` appears for agent frameworks. |
| `tool_breakdown` | Opt-in: one entry per tool name. See [Tool breakdown](#tool-breakdown). |
| `intent`, `outcome`, `trace_id` | Set by your app. |
| `response_text` | Content capture only. |
| custom | `interaction.end(extra_properties=...)` adds your own properties; SDK-owned names (every property above, plus `prompt_text` / `input_method` and the run fields) are ignored. |

### Tool breakdown

With `configure(tool_breakdown=True)` (or `ai_interaction(tool_breakdown=True)` / `ai_task(..., tool_breakdown=True)` for one run), `ai_response_received` carries one entry per tool name, sorted by name, so you can see which tools fail, are slow or appear in thumbs-down answers per customer, plan or feature. Off by default: without it nothing changes on the wire.

```json
"tool_breakdown": [
  { "tool_name": "lookup_order", "call_count": 3, "error_count": 1, "duration_ms": 412 },
  { "tool_name": "web_search", "call_count": 2 }
]
```

| Key | Meaning |
| --- | --- |
| `tool_name` | The tool's name. Built-in OpenAI Responses tools are named by type (`web_search_call` is `web_search`); a call whose name was never seen is `unknown`. |
| `call_count` | Calls of that tool. Built from the same de-duplicated calls as `tool_call_count`, so the entries always sum to it. |
| `error_count` | Calls known to have failed. Present only when the outcome of at least one call of that tool is known; calls with an unknown outcome are not counted, and it is never `0` for "unknown". |
| `duration_ms` | Sum of the measured execution times. Present only when every call of that tool was measured: never partial, never estimated from the gaps between model calls. |

What each integration observes:

| Integration | Name | Failure | Duration |
| --- | --- | --- | --- |
| OpenAI (Chat Completions, Responses) | yes | no: tool messages and `function_call_output` carry no error flag | no: your app runs the tools |
| Anthropic | yes | yes: `tool_result.is_error` in the next request of the same answer | no: your app runs the tools |
| LangChain, LangGraph, Deep Agents | yes | yes: `on_tool_error`, or a returned `ToolMessage` with `status="error"` | yes: tool start to end |
| Claude Agent SDK | yes | yes: `tool_result.is_error` (client tools; server tools such as web search: unknown) | yes: `tool_use` to its `tool_result` in the message stream (client tools) |
| Tracing (`product_events=True`) | yes: `gen_ai.tool.name`, `tool.name` | yes: tool span status `ERROR` | yes: tool span start to end |

The same tool call seen by two sources (a provider wrapper and the LangChain handler, or a wrapper and a tool span) counts once by its tool call ID, and each source adds what it observed: the name, the outcome (a failure from any source sticks) and the first measured duration. Hand-instrumented tools report with `interaction.record_tool_call(tool_call_ids=[...], tool_names=[...])` and `interaction.record_tool_result(tool_call_id, error=..., duration_ms=...)`.

Tool names only: inputs, arguments and outputs are never sent, with or without content capture.

### Declared tool events

Rules in code turn tool calls into your own product events: `save_memory` becomes `memory_captured`, `open_pr` becomes `pr_opened`. Nothing else in the app changes, and the standard events are sent as before.

```python
rudderstack.ai.configure(
    analytics=rudder_analytics,
    event_rules={
        "tools": {
            "save_memory": "memory_captured",
            "create_ticket": {
                "event": "ticket_created",
                "properties": lambda args, result: {"priority": args["priority"]},
                "when": lambda args, result: not (isinstance(result, dict) and result.get("is_error")),
            },
        }
    },
)
```

A rule is an event name, or a mapping (or `rudderstack.ai.ToolRule`) with `event` and optional `properties(args, result)` and `when(args, result)` callables. `args` is what the model passed to the tool (decoded JSON), `result` what your app sent back to the model (or the tool returned, for LangChain, the Claude Agent SDK and tool spans), `None` when unseen.

Every call of a named tool sends its event once (per tool call ID, from the same de-duplicated calls as `tool_call_count`): as soon as its result or outcome is known, else when the interaction ends, with `tool_status: "unknown"`.

| Property | Value |
| --- | --- |
| `tool_name` | The tool's name. |
| `tool_call_id` | The provider's tool call ID; absent when the call has none. |
| `tool_status` | `success`, `error` or `unknown`; what each integration observes is in the table under [Tool breakdown](#tool-breakdown). |
| `tool_duration_ms` | Measured execution time, rounded; only when measured, never `0` for unknown. |
| `agent_name` | The agent that made the call, when the integration knows it (the LangChain handler's agent name, or `record_tool_call(agent_name=...)`). |
| envelope | `conversation_id`, `interaction_id`, `feature`, `trigger` and the run fields, plus the interaction's identity and `context`, like the standard events. |
| custom | Only what `properties()` returns, minus SDK-owned names (every name above and every `ai_response_received` property). Tool arguments and results are never copied otherwise. |

`when()` filters calls at the source. A `properties()` that raises still sends the event, without custom properties; a `when()` that raises sends nothing (debug log). A tool's result arrives with the next model request, so a call made outside any interaction (or one model call per HTTP request) ends before its result is seen: its event goes out with `tool_status: unknown` and `result=None`. Wrap the whole tool loop in `ai_interaction` to get results. Event names starting with `ai_` are reserved for the spec, and `configure()` raises `ValueError` for them and for malformed rules. `event_rules=None` clears the rules. Works with every integration that reports tool calls: the provider wrappers, LangChain, the Claude Agent SDK and tracing `product_events`; hand-instrumented tools pass `tool_args=[...]` to `record_tool_call` and `result=` to `record_tool_result`.

### Intent classification

Opt-in. After each answer, the SDK labels the interaction with your own model client and intent and outcome lists from your code, and sends the labels as one `ai_interaction_classified`. Nothing waits for it: `ai_response_received` is sent first, and the classification runs in the background.

```python
import anthropic

rudderstack.ai.configure(
    analytics=rudder_analytics,
    classifier={
        "client": anthropic.Anthropic(),  # or AsyncAnthropic, OpenAI, AsyncOpenAI; your key and provider
        "model": "claude-haiku-4-5",
        "intents": ["refund_request", "order_status", "bug_report"],  # required
        "outcomes": ["resolved", "partial", "unresolved", "unclear"],  # optional, the default
        "intent_summary": False,  # optional opt-in
        "timeout_ms": 5000,  # optional
    },
)

# Escape hatch: your own classifier, sync or async. It receives a rudderstack.ai.Turn.
rudderstack.ai.configure(
    classifier={"classify": lambda turn: {"intent": my_intent(turn.prompt), "outcome": "resolved"}}
)
```

`classifier` also takes a `rudderstack.ai.Classifier`. With `classify`, `intents`, `outcomes` and `timeout_ms` are optional; `client` and `model` are not allowed. `classifier=None` turns it off.

**Getting labels.** Only explicit interactions are classified: `ai_interaction(...)` / `start_interaction(...)` (and the interactions the LangChain handler and `tracked_query` open), plus `ai_task(..., classify=True)`. A wrapped-client call made outside any interaction is never classified (an agent loop would otherwise cost one classification per model call): wrap the request in `ai_interaction` to get its labels.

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
| `intent` | One of `intents`, else `other`. The same name as the app-set `intent` on the prompt and answer events, so queries can coalesce them (the app-set value wins). |
| `outcome` | One of `outcomes`, else `unclear`. The same name as the app-set `outcome` on `ai_response_received`. |
| `intent_summary` | Opt-in (`intent_summary: True`, or returned by `classify`): one sentence of at most 25 words and 280 characters on what the user tried to do, [masked](#masking); withheld when it still matches a sensitive pattern. Treat it as personal data, like `prompt_text`. |
| `classifier` | `model` or `custom`. |
| `classifier_model`, `classifier_duration_ms` | For cost and latency tracking. |
| `classifier_cost_usd` | Only when the model is priced ([Cost](#cost)). Never added to the interaction's `total_cost_usd`. |
| envelope | The interaction's IDs, `trigger` and run fields, identity and `context` (`context.sessionId` included). |

- **When.** One classification per interaction, after `ai_response_received`. Only answers with `response_status: success` are classified (not `error`, `timeout` or `cancelled`), and only when the SDK saw a prompt or an answer. Inside `ai_task` it is off by default (no person typed a prompt): `ai_task(..., classify=True)` turns it on, and `async with ai_task(...)` waits for its label before flushing (a plain `with` inside an event loop does not block the loop: it warns instead). Other system-triggered interactions are off by default too; `ai_interaction(classify=...)` overrides per interaction.
- **Input.** The prompt, the final answer, the tool names (never arguments or results) and the most recent earlier messages of the request, within one fixed 12,000-character cap (start and end kept). Not configurable. Prompt and answer come from `ai_interaction(prompt_text=...)` / `end(response_text=...)` when given, otherwise from what the wrappers and the LangChain handler saw, with or without content capture; they never leave your process except to your own provider.
- **Prompt.** The turn is fenced as untrusted data; the model must reply with JSON only, from closed lists, and is told never to copy names, IDs or values. No sampling: every eligible interaction is classified; gate with `classify` to classify fewer.
- **Isolation.** The classifier's own model call is never tracked: a wrapped client is unwrapped, and the call runs outside any interaction with tracking suppressed, so it adds no AI event, no count to the interaction, and its spans are neither exported nor turned into product events.
- **Failure.** A timeout, an unparseable reply, a rejected model call or a `classify` that raises sends no event; the first of each kind logs a warning. At most 16 classifications run at once and 1,000 more wait; beyond that, work is dropped with a warning (at most one a minute). A sync `classify` can't be interrupted: enforce your own timeout in it.
- **Async clients.** An async client (or `async def classify`) runs on the event loop that ends the interaction. Where no loop runs (a sync route in a thread pool, a worker), it is skipped with a warning rather than run on a throwaway loop that would share your client's connection pool: pass a sync client there.
- **Shutdown.** `rudderstack.ai.flush()` (`await rudderstack.ai.aflush()` inside an event loop) waits for pending classifications, by default up to the classifier's timeout plus a second, then flushes every RudderStack client the SDK used.
- **Cost.** One extra small model call per answer, on your key.

### `ai_user_action`

```json
{
  "conversation_id": "7d1f3c2a-9b4e-4c8d-a6f1-2e5b8c9d0a3f",
  "interaction_id": "0b6e2f4a-3c1d-4e7f-9a8b-5c6d7e8f9a0b",
  "action_type": "feedback_given",
  "action_details": {"feedback_type": "thumbs", "feedback_value": true}
}
```

`action_details.feedback_type` and `feedback_text` must be strings; a value of another type is dropped with a warning.

### `ai_llm_response_received` (optional)

Off by default (`emit_llm_calls=True`). One per model call, for debugging:

```json
{
  "conversation_id": "7d1f3c2a-9b4e-4c8d-a6f1-2e5b8c9d0a3f",
  "interaction_id": "0b6e2f4a-3c1d-4e7f-9a8b-5c6d7e8f9a0b",
  "feature": "support_chat",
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

## Privacy and content capture

By default no free text leaves your server: `prompt_text`, `response_text` and `action_details.feedback_text` are stripped. `configure(capture_content=True)` turns all three on; `ai_interaction(capture_content=True)` turns on prompt and response text for that interaction only (`track_action` follows the active interaction's setting when it runs inside one, else the global one). Treat captured text as personal data. (The examples turn it on so you can see the fields.) The opt-in `tool_breakdown` carries tool names and counts only, never tool inputs or outputs; a declared tool event carries only what its `properties()` returns.

Where the text comes from: `prompt_text` from `ai_interaction(prompt_text=...)` or the `tracked_query` prompt; `response_text` from `interaction.end(response_text=...)` or the Claude Agent SDK result (successful runs only); `feedback_text` from `track_action(action_details=...)`.

### Masking

Opt-in text (`prompt_text`, `response_text`, `action_details.feedback_text`, the classifier's `intent_summary` and captured span content in `ai_otel_span`) is masked before it is sent, on by default:

| Pattern | Replaced by |
| --- | --- |
| Email addresses (incl. non-ASCII letters) | `[email]` |
| Phone numbers: `+` and 9 to 15 digits, `(555) 123-4567` / `555-123-4567` shapes with 10 to 12 digits, or `98765 43210` | `[phone]` |
| Payment cards: 13 to 19 digits, spaces or dashes allowed, Luhn-valid only | `[card]` |
| IPv4 and IPv6 addresses | `[ip]` |
| US Social Security numbers (`123-45-6789`, valid areas only) | `[ssn]` |
| IBANs (with or without spaces, checksum-valid only) | `[iban]` |
| API keys and tokens: `sk-...` (OpenAI, Anthropic `sk-ant-`), Stripe `sk_live_`/`rk_live_`, Google `AIza...`, Slack `xox?-`, GitHub `gh?_`, AWS `AKIA`/`ASIA` key IDs, JWTs, `Bearer <token>`, passwords in URLs (`scheme://user:<password>@`), and `api_key=` / `token:` / `password=`-style values | `[secret]` |

Text longer than 32,000 characters is not scanned: with masking on, that field is withheld.

```python
rudderstack.ai.configure(redact=lambda text: my_ner.mask_names(text))  # runs after the built-ins
rudderstack.ai.configure(redact=False)  # opt out: send opt-in text as captured
```

A `redact` hook that raises or returns a non-string drops that field from the event, so unmasked text is never sent. The patterns are shared with the Node.js SDK through `spec/fixtures/redaction-v0.1.json`, so both SDKs mask the same text the same way.

Limits: patterns catch fixed shapes only. Names, postal addresses and free-form IDs are not caught (use a `redact` hook for those); phone numbers in other shapes are missed; a card number directly followed by a space and another digit is left alone; and an order number shaped like a phone number is masked as `[phone]`.

### AI analytics without personal data in events

AI events carry IDs and metrics only: conversation and interaction IDs, models, tokens, latency, cost and status. Prompt, answer and feedback text is opt-in (`capture_content`), and no traits or email are copied into events. Identify users with the same RudderStack client's `identify` call, so the `users` and `identifies` tables stay the one governed place for personal data and a deletion request only has to touch that profile. The `userId` on every AI event joins each prompt, answer, cost and feedback to that profile, ready for segments and activation through Audiences or Reverse ETL.

## Cost

No price table ships with the package: list prices change and many teams pay negotiated rates. Cost is resolved in this order:

1. **Framework-reported.** The Claude Agent SDK's `total_cost_usd` / per-model `costUSD` (minus the `usage_baseline` on a multi-turn session).
2. **Your prices.** `register_price()` or `configure(prices=...)` (merged; `clear_prices()` empties the registry), in USD per 1M tokens. A name matches exactly or followed by a version suffix (`-2025-04-14`, `-20251001`, `-0613`, `-v2`, `:0`, `@20241022`, `-latest`), so `gpt-4.1-mini` also prices `gpt-4.1-mini-2025-04-14` but `gpt-4o` never prices `gpt-4o-mini`. The longest matching name wins, and a price registered with `provider=` wins over one for any provider. `cache_write_1h_per_mtok` prices Anthropic one-hour cache writes (default: `cache_write_per_mtok`).
3. **None.** Events carry tokens only.

`register_price` raises `ValueError` for an empty model name or a negative, infinite or NaN rate.

```python
from rudderstack.ai import register_price

register_price(
    "claude-haiku-4-5",
    input_per_mtok=1.00,
    output_per_mtok=5.00,  # your rates
    cached_input_per_mtok=0.10,
    cache_write_per_mtok=1.25,
    provider="anthropic",
)
```

Cached input defaults to the input rate when `cached_input_per_mtok` is not given; the same goes for cache writes.

The SDK never sends a cost it doesn't know: an unpriced, failed or cancelled call keeps its tokens but has no `cost_usd` and adds nothing to totals. `total_cost_usd` is the sum of the priced calls, sent only when every successful call was priced, so a partial total never understates spend. A real priced `0` is sent as `0`.

### Warehouse column types

RudderStack warehouse destinations create a column with the type of the first value they load, and never change it: a whole number such as `0` (or `0.0`, which arrives as the same number) makes an integer column, and later decimal costs in it are truncated to whole numbers. That is why the SDK never sends a placeholder `0` for an unknown cost, but a real cost of `0` (a free model) arriving first still makes an integer column. A tracking plan does not change this: it validates events but does not set column types.

1. **Validate with the tracking plan.** [`spec/rudderstack-catalog/`](https://github.com/rudderlabs/ai-sdk-python/tree/main/spec/rudderstack-catalog) holds the AI events as a RudderStack data catalog and tracking plan, with costs typed as decimal `number`s: `rudder-cli validate -l spec/rudderstack-catalog`, then `rudder-cli apply -l spec/rudderstack-catalog`, and connect the tracking plan to your source.
2. **Fix a cost column that is already an integer** (`total_cost_usd`, and `cost_usd` on `ai_llm_response_received`), then let RudderStack pick up the schema change (it caches the warehouse schema for up to 12 hours). Costs already loaded into it lost their decimals; replay them from the source if you need them.

| Warehouse | Fix |
| --- | --- |
| PostgreSQL | `ALTER TABLE ai_response_received ALTER COLUMN total_cost_usd TYPE double precision;` |
| BigQuery | `ALTER TABLE ai_response_received ALTER COLUMN total_cost_usd SET DATA TYPE NUMERIC;` |
| ClickHouse | `ALTER TABLE ai_response_received MODIFY COLUMN total_cost_usd Nullable(Float64);` |
| Snowflake, Redshift, Databricks | Types cannot change in place: add a `double precision` / `DOUBLE` column, copy the values, drop the old column and rename the new one. |

## Adoption tag: `context.wrapperLibrary`

Every event carries `context.wrapperLibrary` beside the core SDK's `context.library`, so RudderStack can see which integration produced it:

```json
{
  "library": {"name": "analytics-python", "version": "2.1.9"},
  "wrapperLibrary": {"name": "rudderstack-ai", "version": "0.1.0", "integration": "openai", "specVersion": "0.2.0"}
}
```

`integration` is the first adapter that reported into the interaction: `openai`, `anthropic`, `langchain`, `claude-agent-sdk`, or `manual` (`track_action`, or an interaction with only hand-recorded calls). If a library built on top of this one sets its own tag with `context={"wrapperLibrary": {...}}` (on `ai_context`, `ai_interaction` or `track_action`), it is nested inside ours as `wrapperLibrary.wrapperLibrary`; other keys of that `context` are passed through. A `context` given to `ai_interaction` or `track_action` replaces the `ai_context` one for those events. Tracing events (`ai_otel_span`) carry `{"name": "rudderstack-ai", "version": ..., "integration": "tracing"}`, without `specVersion`: their schema version is `properties.schema_version`.

## Tracing

`rudderstack.ai.tracing` (the `tracing` extra) is an OpenTelemetry span processor and exporter. Keep your normal OpenTelemetry instrumentation (the official GenAI instrumentations, OpenInference, OpenLLMetry); each finished AI span becomes one `ai_otel_span` track event, sent through your RudderStack client. Events land in your warehouse, and because each one embeds a complete OTLP payload, a RudderStack destination can forward it verbatim to Langfuse, Braintrust or any OTLP `/v1/traces` endpoint.

| | Product events | Tracing |
| --- | --- | --- |
| What you get | One `ai_response_received` per answer, with totals, intent and outcome | One event per OpenTelemetry span (LLM call, tool call, chain step, agent) |
| Source | Wrappers around OpenAI, Anthropic, LangChain, Claude Agent SDK clients | Any OpenTelemetry instrumentation |
| Use it for | Product analytics, audiences, feedback joined to answers | Debugging, latency and token analysis in the warehouse, forwarding to LLM observability tools |

Importing `rudderstack.ai.tracing` without the extra raises an `ImportError` that names it.

### Set up

**Your app already uses OpenTelemetry** (Langfuse, Braintrust, Arize, Traceloop, Honeycomb, the OpenTelemetry distro): add the RudderStack span processor to your `TracerProvider`, next to your vendor's. Both see every span; each exports what it wants. Use the processor, not just the exporter: the processor tags spans as they start (identity, `rudderstack.interaction_id`) and gives the interaction its `trace_id`, which is the join to the product events.

```python
from rudderstack.ai.tracing import create_span_processor

tracer_provider.add_span_processor(create_span_processor())  # client and capture_content from configure()
```

With Langfuse, which adds its processor to the provider you pass:

```python
from langfuse import Langfuse
from openinference.instrumentation.anthropic import AnthropicInstrumentor
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

tracer_provider = TracerProvider()
langfuse = Langfuse(tracer_provider=tracer_provider)  # keys from LANGFUSE_* environment variables
tracer_provider.add_span_processor(create_span_processor())
trace.set_tracer_provider(tracer_provider)
AnthropicInstrumentor().instrument(tracer_provider=tracer_provider)
```

Any instrumentation works the same way. OpenInference (Arize, Phoenix): `openinference.instrumentation.<library>.<Library>Instrumentor().instrument(tracer_provider=tracer_provider)`. OpenLLMetry: the bare packages likewise (`opentelemetry.instrumentation.anthropic.AnthropicInstrumentor`), or with the Traceloop SDK, pass ours with your other processors:

```python
from traceloop.sdk import Traceloop

Traceloop.init(processor=[create_span_processor(), *your_processors])
```

If your vendor or the distro already set the global SDK `TracerProvider`, `register_tracing()` adds the processor to it and returns a handle whose `shutdown()` leaves that provider running. It raises `RuntimeError` when the global provider is not an SDK `TracerProvider` (add `create_span_processor()` to the provider your instrumentation uses instead) or already has a RudderStack processor. This differs from the Node.js SDK, whose `registerTracing()` throws on an existing provider because OpenTelemetry JS providers take processors only at construction.

**No OpenTelemetry yet**: `register_tracing()` creates a `TracerProvider`, makes it global and adds the processor:

```python
from opentelemetry.instrumentation.openai_v2 import OpenAIInstrumentor
from opentelemetry.sdk.resources import Resource
from rudderstack.analytics import Client

import rudderstack.ai
from rudderstack.ai.tracing import register_tracing

rudderstack.ai.configure(analytics=Client("<WRITE_KEY>", host="<DATA_PLANE_URL>"))
tracing = register_tracing(resource=Resource.create({"service.name": "chat-api"}))
OpenAIInstrumentor().instrument(tracer_provider=tracing.tracer_provider)

# ... use the OpenAI client as usual ...

tracing.shutdown()  # exports pending spans and flushes the RudderStack client
```

**Exporter only** (`BatchSpanProcessor(RudderStackSpanExporter())`, for example in a vendor's exporter list): raw spans without the join. Spans get no `interaction_id`, no identity from `ai_context` and no parent-to-child identity, and `ai_response_received` gets no `trace_id`. Identity comes only from the span's own attributes, else the trace id.

Serverless (AWS Lambda, Cloud Run jobs): use `processor="simple"` so spans are exported as they end, and call `tracing.force_flush()` before the handler returns.

Anything that emits OpenTelemetry spans works. Tested in [`examples/`](https://github.com/rudderlabs/ai-sdk-python/tree/main/examples):

| Instrumentation | Package | Example |
| --- | --- | --- |
| OpenAI (official GenAI semconv) | `opentelemetry-instrumentation-openai-v2` | `tracing-openai` |
| LangChain (OpenInference) | `openinference-instrumentation-langchain` | `tracing-langchain-openinference` |
| FastAPI app with per-user attribution | openai-v2 + `opentelemetry-instrumentation-fastapi` + `opentelemetry-processor-baggage` | `tracing-fastapi-chat` |
| Anthropic (OpenLLMetry), joined to product events | `opentelemetry-instrumentation-anthropic` | `chat-app` with `RUDDERSTACK_TRACING=1` |

### Joined to the product events

An AI span (see "Which spans are exported" under [Configuration](#configuration-1)) that starts inside `ai_context` or `ai_interaction` gets, unless it already has them:

| Attribute | From |
| --- | --- |
| `user.id` | the interaction's `user_id`; outside an interaction, the context's, else the `rl_user_id` cookie when the context sets no identity |
| `rudderstack.anonymous_id` | the interaction's `anonymous_id`; outside an interaction, the context's, else the `rl_anonymous_id` cookie |
| `session.id` | the `rl_session` cookie's id |
| `gen_ai.conversation.id` | the interaction's or context's `conversation_id` |
| `rudderstack.interaction_id` | the active interaction's `id` |

Other spans (HTTP, database) get none of them, so they stay as their instrumentation made them and never become exportable; a span that becomes an AI span after it started (OpenInference sets its kind later) gets them when it ends. Spans inside an `ai_task` never carry the requesting person's identity, not even from a parent span.

The interaction also adopts the span's trace id as its `trace_id` when none was set, so `ai_response_received.trace_id` equals the spans' `trace_id` and every span carries `interaction_id`. A `trace_id` you set yourself is never overwritten. No extra API: it works with the `ai_context` / `ai_interaction` you already have.

### Product events from spans

With `product_events=True` (default off), the spans build the interaction's product events, so you can instrument the model calls with OpenTelemetry only, without a provider wrapper:

```python
tracing = register_tracing(product_events=True)
AnthropicInstrumentor().instrument(tracer_provider=tracing.tracer_provider)

with ai_interaction(prompt_text=question) as turn:  # explicit mode: the interaction is still required
    reply = anthropic_client.messages.create(...)  # a plain client: its span is the call
```

Each LLM-call span that ends while its interaction (named by `rudderstack.interaction_id`) is still open is recorded as one call on it, exactly as a wrapper would report it: `ai_response_received` gets its model, provider, tokens (cache reads and writes included), cost from your registered prices, finish reason, status and `error_type`, and `time_to_first_token_ms` when the span has `gen_ai.response.time_to_first_chunk`; `emit_llm_calls` adds one `ai_llm_response_received` per span. With content capture on and no `response_text` given to `end()`, `response_text` is the output text of the last successful LLM-call span. Prompt text never comes from spans, and `ai_user_prompt_created` / `ai_user_action` are unchanged. Calls from spans carry `context.wrapperLibrary.integration: "tracing"` (the first reporter of an interaction tags it, as with mixed wrappers).

| Span | Counts as |
| --- | --- |
| `gen_ai.operation.name` `chat`, `text_completion` or `generate_content` (GenAI semantic conventions, current OpenLLMetry) | one model call |
| `openinference.span.kind` `LLM` (OpenInference) | one model call |
| `llm.request.type` `chat` or `completion`, without `gen_ai.operation.name` (older OpenLLMetry) | one model call |
| `gen_ai.operation.name` `execute_tool`, `openinference.span.kind` `TOOL` | one tool call, counted once per `gen_ai.tool.call.id` / `tool_call.id` / `tool.id` |
| anything else (agent, chain, workflow, embedding, HTTP spans) | nothing |

The first convention a span carries decides. A failed span (status `ERROR`) is a failed call, with no cost; its `error_type` comes from `http.response.status_code`, `error.type` or the exception event (429 is `rate_limit`, 408 / 504 or a timeout error `timeout`, an abort or cancellation `cancelled`). Spans outside an interaction, spans that end after it ended and spans naming an interaction not open in this process produce no product events (implicit mode is not supported).

**Double reporting.** When a wrapper (or the LangChain handler) and an instrumentation both report the same call, it counts once: by the provider's response id when both have it, otherwise when the two reports come from the same provider and their time windows overlap (each report matches at most one other). Two calls that both have different response ids, or that don't overlap, are two calls. OpenInference spans carry no response id, so they rely on the time window.

### Configuration

`RudderStackSpanExporter(analytics=None, **options)`, `create_span_processor(analytics=None, processor="batch", propagate_identity=True, product_events=False, batch_config=None, **options)` and `register_tracing(analytics=None, tracer_provider=None, resource=None, set_global=True, processor="batch", propagate_identity=True, product_events=False, batch_config=None, **options)` take the same options:

| Option | Default | Meaning |
| --- | --- | --- |
| `analytics` | `configure()`'s client | A `rudderstack.analytics.Client` (or the `rudderstack.analytics` module, or anything with `track(...)` and `flush()`). Without it and without a `configure(analytics=...)` client, `ValueError` at registration. |
| `capture_content` | `configure()`'s value (`False`) | Keep prompt and completion content. Off: the attributes and events listed under [Tracing privacy](#tracing-privacy) are removed before export. An explicit value wins. |
| `export_all_spans` | `False` | Export every span, not only AI spans. |
| `filter` | `None` | `(span) -> bool`. Takes precedence over `export_all_spans` and the default filter (`is_ai_span`). |
| `resolve_identity` | `None` | `(span) -> {"user_id": ..., "anonymous_id": ...}`. When it returns neither id (or raises), the default resolver is used. |
| `max_event_bytes` | `32000` | Size limit per event; see [Size limits](#size-limits). |
| `event_name` | `"ai_otel_span"` | Track event name. |
| `extra_properties` | `None` | Extra event properties: a mapping, or `(span) -> mapping`. Never overrides the event's own properties. |

`processor`: `"batch"` (background `BatchSpanProcessor`) or `"simple"` (`SimpleSpanProcessor`). `propagate_identity` (processor and `register_tracing` only, default `True`): a starting AI span inherits `user.id` / `session.id` from its nearest parent that has them (an HTTP root span included) when it lacks them; inside an `ai_task` nothing is inherited. `batch_config` (processor and `register_tracing` only): `BatchSpanProcessor` tuning (`max_queue_size`, `schedule_delay_millis`, `max_export_batch_size`, `export_timeout_millis`). `product_events` (processor and `register_tracing` only, default `False`): see [Product events from spans](#product-events-from-spans). `register_tracing` returns a `TracingHandle` with `tracer_provider`, `span_processor`, `exporter`, `force_flush()` and `shutdown()`; `shutdown()` shuts the provider down only if `register_tracing` created it. The processor's `force_flush()` and `shutdown()` first wait for pending intent classifications, then flush the RudderStack client. Neither `shutdown()` closes your RudderStack client; call `analytics.shutdown()` yourself at exit.

**Which spans are exported.** By default (`is_ai_span`), spans with any `gen_ai.*` attribute (OpenTelemetry GenAI semantic conventions), an `openinference.span.kind` attribute (OpenInference), or an `ai.operationId` attribute (Vercel AI SDK). Parents such as HTTP server spans are not exported, but `parent_span_id` still points at them.

**Identity.** Track events need `userId` or `anonymousId`. The default resolver reads, each from the span, then from its resource, first match wins:

| Event field | Attributes, in order |
| --- | --- |
| `userId` | `user.id`, `traceloop.association.properties.user_id` |
| `anonymousId` | `rudderstack.anonymous_id`, `session.id`, `traceloop.association.properties.session_id`, else the trace id |

The trace-id fallback puts every span of a trace on one anonymous profile. Inside `ai_context` the span processor sets `user.id` and `rudderstack.anonymous_id` for you unless the span has them (see above); it also copies `user.id` and `session.id` from parent to child AI spans (`propagate_identity`), so setting them on the request's root span is enough. The bare exporter does neither. Outside `ai_context`, the vendors' own APIs work: OpenInference's `using_attributes(user_id=..., session_id=...)` and Langfuse's `propagate_attributes(user_id=..., session_id=...)` set `user.id` / `session.id`; Traceloop's `set_association_properties({"user_id": ..., "session_id": ...})` sets the `traceloop.association.properties.*` keys. Or use baggage plus `BaggageSpanProcessor` (see `tracing-fastapi-chat`).

**Errors.** Nothing raises into your app. Failures are logged on the `rudderstack.ai.tracing` logger; a failing `track` call yields a failed export result.

### `ai_otel_span`

One `track` event per span; schema: [`spec/ai-otel-span-v0.1.schema.json`](https://github.com/rudderlabs/ai-sdk-python/blob/main/spec/ai-otel-span-v0.1.schema.json). Both SDKs emit identical events, pinned by [`spec/fixtures/tracing-conformance-v0.1.json`](https://github.com/rudderlabs/ai-sdk-python/blob/main/spec/fixtures/tracing-conformance-v0.1.json). `messageId` is `<trace_id>-<span_id>`, so retries de-duplicate; `timestamp` is the span end time.

| Property | Type | Notes |
| --- | --- | --- |
| `schema_version` | `"0.1"` | |
| `trace_id`, `span_id` | hex string | 32 and 16 lowercase hex characters |
| `parent_span_id` | hex string or `null` | `null` for root spans |
| `span_name` | string | |
| `span_kind` | `internal` \| `server` \| `client` \| `producer` \| `consumer` | |
| `start_time`, `end_time` | ISO 8601 string | UTC, millisecond precision |
| `duration_ms` | number | microsecond precision |
| `status_code` | `unset` \| `ok` \| `error` | |
| `status_message` | string | only when set |
| `session_id` | string | from `session.id` (span, then resource) |
| `interaction_id` | string | from `rudderstack.interaction_id`: the `interaction_id` of the AI events this span belongs to |
| `conversation_id` | string | from `gen_ai.conversation.id` |
| `gen_ai` | object | only on GenAI spans, see below |
| `truncated` | boolean | `true` when attribute values were shortened to fit |
| `otlp` | object | complete OTLP/JSON `ExportTraceServiceRequest` holding this one span |

`gen_ai` summarises OpenTelemetry GenAI semantic-convention attributes; every field is optional:

| Field | Attribute |
| --- | --- |
| `provider_name` | `gen_ai.provider.name`, falling back to legacy `gen_ai.system` |
| `operation_name` | `gen_ai.operation.name` |
| `request_model`, `response_model` | `gen_ai.request.model`, `gen_ai.response.model` |
| `input_tokens`, `output_tokens` | `gen_ai.usage.input_tokens` / `output_tokens`, falling back to legacy `prompt_tokens` / `completion_tokens` |
| `finish_reasons` | `gen_ai.response.finish_reasons` |
| `conversation_id` | `gen_ai.conversation.id` |

OpenInference attributes (`llm.model_name`, `llm.token_count.*`) are not summarised; they are in `otlp`.

`context.wrapperLibrary` is `{"name": "rudderstack-ai", "version": "<version>", "integration": "tracing"}`; `context.library` stays the RudderStack client's own. The RudderStack client adds `integrations`, `channel` and `sentAt`, and writes `"userId": null` when there is no user id (the schema allows null as long as one id is a string).

Example (a GenAI chat span inside an interaction; `otlp` shortened):

```json
{
  "type": "track",
  "event": "ai_otel_span",
  "userId": "user_123",
  "anonymousId": "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c",
  "messageId": "4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7",
  "timestamp": "2025-10-09T08:53:22.500Z",
  "properties": {
    "schema_version": "0.1",
    "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736",
    "span_id": "00f067aa0ba902b7",
    "parent_span_id": null,
    "span_name": "chat gpt-5",
    "span_kind": "client",
    "start_time": "2025-10-09T08:53:20.000Z",
    "end_time": "2025-10-09T08:53:22.500Z",
    "duration_ms": 2500.25,
    "status_code": "ok",
    "interaction_id": "0b6e2f4a-3c1d-4e7f-9a8b-5c6d7e8f9a0b",
    "conversation_id": "7d1f3c2a-9b4e-4c8d-a6f1-2e5b8c9d0a3f",
    "gen_ai": {
      "provider_name": "openai",
      "operation_name": "chat",
      "request_model": "gpt-5",
      "input_tokens": 120,
      "output_tokens": 48,
      "finish_reasons": ["stop"],
      "conversation_id": "7d1f3c2a-9b4e-4c8d-a6f1-2e5b8c9d0a3f"
    },
    "truncated": false,
    "otlp": {"resourceSpans": [{"resource": {"attributes": []}, "scopeSpans": [{"scope": {}, "spans": [{"...": "..."}]}]}]}
  },
  "context": {
    "wrapperLibrary": {"name": "rudderstack-ai", "version": "0.1.1", "integration": "tracing"},
    "library": {"name": "analytics-python", "version": "2.1.9"}
  }
}
```

### Tracing privacy

Content capture follows `configure(capture_content=...)` (off by default) unless you pass `capture_content=` to the tracing setup. With it off, the exporter removes these attributes from the span and its events, and drops these events entirely, before export. The lists are identical in the Node.js SDK.

| | Removed |
| --- | --- |
| Attribute keys | GenAI: `gen_ai.input.messages`, `gen_ai.output.messages`, `gen_ai.system_instructions`, `gen_ai.tool.call.arguments`, `gen_ai.tool.call.result`, `gen_ai.retrieval.documents`, `gen_ai.retrieval.query.text`. OpenInference: `input.value`, `output.value`, `llm.prompt_template.template`, `llm.prompt_template.variables`, `reranker.query`. Vercel AI SDK: `ai.response.text`, `ai.response.object`, `ai.response.reasoning`, `ai.response.toolCalls`, `ai.response.files`, `ai.toolCall.args`, `ai.toolCall.result`, `ai.request.text`, `ai.value`, `ai.values`, `ai.embedding`, `ai.embeddings`, `ai.documents`, `ai.ranking`, `ai.decision.state`, `ai.decision.questions`, `ai.decision.answers`, `ai.response.providerMetadata` |
| Attribute prefixes | `gen_ai.prompt`, `gen_ai.completion` (legacy), `llm.input_messages`, `llm.output_messages`, `llm.prompts`, `retrieval.documents`, `embedding.embeddings`, `reranker.input_documents`, `reranker.output_documents`, `ai.prompt` |
| Events | `gen_ai.choice`, `gen_ai.client.inference.operation.details`, `gen_ai.<role>.message` |

With content capture on, every string these attributes and events carry is [masked](#masking) like `prompt_text`, by the same patterns and `redact` hook; a value the hook withholds removes its attribute. Request headers (`ai.request.headers.*`) are never exported.

The identity attributes `user.id`, `rudderstack.anonymous_id`, `rudderstack.interaction_id` and `gen_ai.conversation.id` are never removed. Everything else your instrumentation records (model names, token counts, URLs, custom attributes) is exported. Most instrumentations also only record content when you opt in (for example `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` for the official ones; OpenLLMetry records it unless `TRACELOOP_TRACE_CONTENT=false`). Use `filter` or a span processor to drop anything else sensitive.

### Size limits

RudderStack rejects events over 32 KiB. The exporter measures each event as the RudderStack Python client serialises it (with spaces and `\u` escapes) and, while it is over `max_event_bytes` (default 32,000, leaving room for the fields the RudderStack client adds), shortens the longest attribute string value in `otlp` (resource, span, events, links) to fit, appending `...[truncated]`, never below 256 bytes. The event then has `truncated: true`. A span that still does not fit is dropped with a warning.

### Forwarding the OTLP payload

`properties.otlp` is a standard OTLP/JSON `ExportTraceServiceRequest` (hex ids, nanosecond timestamps as strings, integer `kind` and `status.code`), built with the official OTLP protobuf encoder. Posting it unchanged with `Content-Type: application/json` to any OTLP/HTTP `/v1/traces` endpoint (OpenTelemetry Collector, Langfuse, Braintrust, Honeycomb, ...) recreates the span; CI checks every payload against a real OpenTelemetry Collector. In the warehouse, query the summary columns, or unnest `otlp` for any attribute.

## Compatibility

| | Supported | Tested in CI |
| --- | --- | --- |
| Python | 3.12+ | 3.12, 3.13, 3.14 |
| `openai` | `>=2.0.0,<4` | 2.0.0 (lowest), latest 3.x |
| `anthropic` | `>=1.0.0,<2` | 1.0.0 (lowest), latest 1.x |
| `langchain-core` | `>=1.2.0,<2` | 1.2.0 (lowest), latest 1.x; LangGraph 1.x and Deep Agents 0.7 with the latest |
| `claude-agent-sdk` | `>=0.2.82,<0.3` | 0.2.82 (lowest), latest 0.2.x |
| `opentelemetry-api` / `-sdk` / `-exporter-otlp-proto-common` (`tracing`) | `>=1.30.0,<2` | 1.30.0 (lowest), latest 1.x |
| `rudder-sdk-python` | 2.x (any object with its `track()` signature) | 2.1.9 |

CI runs the test suite with the lowest and the highest versions each range allows.

## Limitations

- Not tracked: a non-streamed OpenAI `responses.create(background=True)` (only queued at that point; no outcome or usage yet), `with_streaming_response`, and a streamed `with_raw_response` call. Use `ai_interaction` + `record_call` for those. Tracked: non-streamed `with_raw_response` calls, `beta.chat.completions`, `beta.responses.create` and Anthropic's `beta.messages.tool_runner()`.
- A streamed LangChain `ChatOpenAI` call has no `response_id` on `ai_llm_response_received`: langchain-openai replaces the provider's id of streamed chunks with its own run id (the Node.js SDK keeps it).
- The `.stream()` helpers are observed by swapping the helper's private raw stream. If a future SDK renames it, the call still works but goes untracked; CI's latest-versions job catches this.
- An async stream abandoned with `break` outside any interaction is reported when it is closed or garbage-collected. Inside an interaction it is closed out as a cancelled call when the interaction ends. Close async streams (`await stream.close()` or `async with`) to release the connection.
- A stream passed to `interaction.bind()` must be consumed, or the response event is never sent.
- The LangChain handler's own interactions (opened from run `metadata`) are not visible to `wrap_openai` / `wrap_anthropic` clients called inside the run, since callbacks can't set the caller's context. When you combine a wrapped client with the handler, wrap the run in `ai_interaction` so both report into one interaction.
- A wrapped client is a proxy: attribute access, `with_options()` and type hints behave like the original, but `isinstance(wrapped, OpenAI)` is `False`. Pass `unwrap(wrapped)` to code that checks the class.
- MCP traffic is out of scope.

## Examples

[`examples/`](https://github.com/rudderlabs/ai-sdk-python/tree/main/examples) has a runnable app per integration, three tracing apps (`tracing-*`) and a full-stack chat app (FastAPI, Anthropic and the RudderStack JavaScript SDK; `RUDDERSTACK_TRACING=1` adds joined spans). Each runs against the real APIs with your keys, or offline against the bundled mock server.

## Contributing and security

See [CONTRIBUTING.md](https://github.com/rudderlabs/ai-sdk-python/blob/main/CONTRIBUTING.md) and [SECURITY.md](https://github.com/rudderlabs/ai-sdk-python/blob/main/SECURITY.md). Releases: [RELEASING.md](https://github.com/rudderlabs/ai-sdk-python/blob/main/RELEASING.md).

## License

[MIT](https://github.com/rudderlabs/ai-sdk-python/blob/main/LICENSE.md)
