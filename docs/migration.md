# Migration

## Checking a migration

Moving AI events your app already sends through RudderStack to this SDK? The `check` extra adds a migration check; production code never imports it. Record the events while you drive the app, once per switch setting. In the test or harness, make the recorder the app's own RudderStack client where the app builds it, before the app calls `configure()` and reads its switches, so legacy calls and switch-off runs are recorded too:

```python
from rudderstack.ai.testing import Recorder

app.analytics = Recorder("events.jsonl")  # wherever the app's rudderstack.analytics client comes from
```

The recorder creates the file in the current folder, where it's easy to commit by accident: record outside the repo (for example in a temp folder) or add the capture file to `.gitignore`.

```bash
pip install "rudderstack-ai[check]==0.15.0"
python -m rudderstack.ai.check events.jsonl --expect-legacy chatTurnCompleted \
  --feature support_bot --surface web --user-id demo_user_1 --expect-joins
python -m rudderstack.ai.check legacy-off.jsonl --absent chatTurnCompleted
python -m rudderstack.ai.check ai-off.jsonl --no-ai-events --expect-legacy chatTurnCompleted
python -m rudderstack.ai.check what-changes ai-off.jsonl events.jsonl  # redacted before/after diff for the PR
```

`check` validates every event against the spec this version emits (and client copies against the client-event schema), and checks that legacy events keep sending (`--expect-legacy`) or stop when their switch is off (`--absent`, counted by provenance: events without `context.wrapperLibrary`, so an AI event with the same name does not count), that no AI event is sent with the AI switch off (`--no-ai-events`), client/server joins in both directions (`--expect-joins`, feedback copies per action type included, honouring `--client-opt-out client_prompt|client_response|client_feedback|server_feedback`, `--feedback-endpoint` and `--client-surface` for surfaces with a browser client), that app-caught failures are not reported as success (`--failed-interaction <id>`), plus identity (`--user-id`, `--expect-session`, and `--mcp-user-id` or `--mcp-anonymous` for MCP servers), content capture and MCP flags (`--help`). Exit code 0 passes, 1 fails, 2 is bad usage or an unreadable file.

## Upgrading to AI events spec v0.4

Events carry `specVersion` `0.4.0`. The server schema and conformance fixture are now `ai-events-v0.4.schema.json` and `conformance-v0.4.json`. The client schema remains `ai-client-events-v0.2.schema.json`, following the v0.3 release precedent. The migration checker accepts both 0.3.0 and 0.4.0 captures.

- **One-shot and client events**: opt into `one_shot=True` for interactions without a thread. Client events cover prompts, suggestions, feedback, exports, conversation and agent controls, limits and declared tools on web and mobile.
- **Server fields**: blocked answers, denied tools, confidence, credits, per-call timing and purpose, fallback and BYOK flags, agent versions, variants, MCP result sizes, compaction and `context_limit` errors.
- **Sampling**: `sample_rates` controls each event; kept events carry `sample_rate`. Events of one interaction share a stable draw. Answers are unsampled by default.
- **Pause/resume**: paused and final answer segments share an interaction ID, including after JSON restore. Final answers carry pause counts and total paused time. Optional `ai_task_started` fires once per new background run.

## Upgrading to 0.7.0

No API was removed.

- **`app_error`**: an answer that fails in your own code after a successful model call has `error_type: app_error`, not `api_error`. An error from a model call, or one that carries a provider signal (HTTP status, provider error code or provider error class), keeps its type. Update queries that count `api_error` as all failures.
- **Usage on failed streams**: a streamed call that fails partway keeps the tokens it already reported and still counts in `llm_call_count` (unpriced). A Claude Agent SDK run that ends without a result counts the calls its assistant messages reported.
- **MCP**: a request that sends `"_meta": null` is now tracked like one without `_meta`.

## Upgrading from 0.4.0 to 0.5.0

No API was removed. Events follow spec v0.3 (`context.wrapperLibrary.specVersion` `0.3.0`): that release used `ai-events-v0.3.schema.json` and `conformance-v0.3.json`; the current [schema](../spec/ai-events-v0.4.schema.json) and [conformance fixture](../spec/fixtures/conformance-v0.4.json) are v0.4. No field was renamed or removed, and every new field is optional. Behaviour changes:

- **Statuses.** An answer whose last call was cut off at the output-token limit (`finish_reason: length`, Anthropic's, Bedrock's and the Claude Agent SDK's `max_tokens`, Gemini's `MAX_TOKENS`) is `response_status: incomplete` with `error_type: length`, and a filtered one (`content_filter`) is `error`; in 0.4.0 a completed call was `success` whatever its `finish_reason`. The call keeps its tokens and cost. A run stopped at a turn or budget cap (`max_turns`, `max_budget_usd`) is `incomplete`, no longer `error`; `status_for_exception()` follows the same rules.
- `paused` answers carry `pause_reason` (`approval`, `human_input`, `deferred_tool`, `auth_required`, else `other`).
- **`trace_id` from spans is opt-in.** In 0.4.0 the tracing span processor set it from the first span started inside the interaction; now `trace_id` is sent only when you pass one (`trace_id=`, `set_trace_id()`) or register the processor with `link_trace_id=True` (`register_tracing(link_trace_id=True)` or `create_span_processor(link_trace_id=True)`). A value you pass always wins.
- **Google provider labels.** `wrap_google_genai` reports `gcp.gemini` (was `google`) and `gcp.vertex_ai` (was `google.vertex`), the names LangChain, LiteLLM and the Claude Agent SDK already sent. Update dashboards and filters on `provider` / `primary_provider`.
- **Gemini API and Vertex AI prices are separate.** Prices registered for `google` and `google.vertex` keep working (they price `gcp.gemini` and `gcp.vertex_ai`). If your Vertex AI calls relied on a price registered for `google`, also register it with `provider="gcp.vertex_ai"` ([Cloud model IDs and pricing](events.md#cloud-model-ids-and-pricing)).
- **OpenAI Agents SDK:** a Responses API run cut off at the output-token limit is `incomplete` with `error_type: length` and keeps its last call's usage (was `api_error` without it). A response item reported `incomplete` is `finish_reason: length` (was `incomplete`), and a `failed` one is a failed call.
- **MCP `_meta`:** `rudderstack_mcp_tool_meta()` sends `com.rudderstack/trace_id` when the interaction has a `trace_id`, and `traceparent` only when `link_trace_id=True` linked it and the active span is in that trace (before: `traceparent` whenever an OpenTelemetry span was active).
- **Event size.** An event over the 30,000-byte properties budget is trimmed ([Events](events.md#common-properties)) instead of being sent whole (rudder-sdk-python before 2.1.4 refuses a message over 32 KiB); a declared tool event is sent without its `properties()` output.
- `flush()` and `aflush()` wait at most 10 seconds for the RudderStack clients; a non-chained `ai_task` shares a 2-second deadline between classification and client flushing. `flush()` returns `False` when one did not finish.
- The `all` extra no longer installs `tracing`: add `rudderstack-ai[tracing]` if you export spans.
- Declared tool event names starting with `mcp_` are rejected, like `ai_`.
- The classifier's default `outcomes` add `escalated`.
- Masking also catches PEM private keys and Google `ya29.` tokens.
- Claude Agent SDK calls carry `reasoning_tokens` when the CLI records `thinkingTokens`.
- LangChain with Gemini: Gemini finish reasons are mapped as for Google Gen AI: `MAX_TOKENS` is `length` (an `incomplete` answer), `SAFETY` and the other blocked reasons `content_filter` (an `error`); before, both answers were `success`.
- An OpenAI Responses or Anthropic stream that ends without its final event keeps the tokens seen so far (unpriced) on its failed call.

New in 0.5.0: [MCP servers](mcp.md#setup), [scores](events.md#ai_interaction_scored) (`evaluator`, `track_score`), `surface`, prompt attachments, the `accepted` / `rejected` / `edited` / `clicked_through` actions, `server_feedback`, service tiers, long-context and server-tool prices, and `RUDDERSTACK_AI_DEBUG`.

## Upgrading from 0.2.0

No API removals. Behaviour changes:

- **Masking is on.** Captured `prompt_text`, `response_text` and `feedback_text` (and captured span content in `ai_otel_span`) arrive masked. `configure(redact=False)` restores the 0.2.0 output.
- **Price matching is stricter.** A registered name prices only that model and its dated or versioned variants, no longer any model it is a prefix of. Register each model family you use (`gpt-4o-mini` separately from `gpt-4o`).
- **Cost rounding** is half-up at 8 decimals (0.2.0 rounded half-to-even): about 1% of values differ by 1e-8.
- **LangChain providers** use OpenTelemetry names: `amazon_bedrock` → `aws.bedrock`, `google_vertexai` → `gcp.vertex_ai`, `google_genai` → `gcp.gemini`, `azure` → `azure.ai.openai`. Update prices registered with `provider=` and dashboards grouped by provider.
- **Tracing identity** (`user.id`, `rudderstack.anonymous_id`) is added only to AI spans, and never to spans inside `ai_task`.
- **`ai_task` chained inside another interaction** no longer flushes by default (`flush=True` restores it).
- A missing RudderStack client logs a warning (once) instead of a debug message; `end(status=...)` with an invalid status derives the status and warns instead of dropping the event.
See [Deprecated APIs](api.md#deprecated).

New since 0.2.0: identity from cookies and `rudderstack.ai.middleware`, intent classification, declared tool events, tool breakdown, masking, `flush()` / `aflush()`, `propagate()`, `estimate_cost()`, `register_prices()`, error helpers. See the [changelog](../CHANGELOG.md).

## Model-name filters

Exact model values change in `primary_model`, per-call `model` and `usage_breakdown[].model` across integrations. Claude IDs are lowercased and repeatedly stripped of cloud profile and Anthropic vendor prefixes, Bedrock versions, Vertex `@` suffixes and eight-digit date stamps. `-latest` and other aliases remain distinct. Update exact-value filters and dashboard joins to the canonical family name (for example, `us.anthropic.claude-opus-5` → `claude-opus-5`), and combine historical deployment-specific groups when comparing totals. Other providers' IDs remain unchanged; pricing and credit hooks receive the raw ID.
