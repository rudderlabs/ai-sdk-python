# Conformance fixture format (`conformance-v0.2.json`)

One JSON file, shared by the Node.js (`@rudderstack/ai`) and Python (`rudderstack-ai`) SDKs. Each SDK has a driver that runs every scenario and compares the events it emits with `expected`. Keys are snake_case; drivers map them to their own option names (camelCase in Node.js).

```json
{
  "fixture_version": 1,
  "spec_version": "0.2.0",
  "description": "...",
  "scenarios": [
    { "name": "...", "description": "...", "config": {}, "replies": {}, "steps": [], "expected": [], "exact_numbers"?: true }
  ]
}
```

## Per scenario

Start each scenario from a clean state: a fresh in-memory RudderStack client set as the global client, `capture_content`, `emit_llm_calls` and `tool_breakdown` from `config` (all default `false`), `identity_from_cookies` from `config` (default `true`), `redact` from `config` (default `true`: built-in masking, no hook), an empty price table, and an empty reply queue on the mock LLM server. Claude session ids are unique per scenario, so the SDKs' in-process session usage map needs no reset.

### `config`

`{ "capture_content"?: boolean, "emit_llm_calls"?: boolean, "tool_breakdown"?: boolean, "identity_from_cookies"?: boolean, "redact"?: boolean, "event_rules"?: { "tools": { <tool name>: <rule> } }, "classifier"?: { "intents"?, "outcomes"?, "classify": { "intent"?, "outcome"?, "intent_summary"? } | "throw", "delay_ms"? } }`, passed to `configure`.

A tool rule is an event name (string) or `{ "event", "properties_args"?, "properties"?, "when"? }`, mapped to a real rule as follows: `properties_args: [keys]` is `properties(args, result) = { key: args[key] for each key }` (a missing key is sent as absent, not null); `properties: "throw"` raises instead; `when: "never"` returns false; `when: "throw"` raises. Without `event_rules` there are no rules.

`classifier` is passed as `configure(classifier={classify, intents, outcomes})` (no client or model: the scenarios classify with a deterministic `classify` function). `classify` as an object means `classify(turn)` returns exactly those fields (`intent_summary` as `intentSummary` in Node.js); `"throw"` means it raises. With `delay_ms`, the function returns its result (or raises) after that many milliseconds (Node.js: a promise; Python: an async function when a loop runs, otherwise it sleeps in the worker). Without `classifier`, classification is off.

### `replies`

Exact provider replies, queued per route and served in order, one per request:

| Route | Endpoint |
| --- | --- |
| `openai.chat` | `POST /v1/chat/completions` |
| `openai.responses` | `POST /v1/responses` |
| `anthropic.messages` | `POST /v1/messages` |

Each reply is one of:

- `{ "status"?: number, "json": any }`: a JSON body (`status` defaults to 200).
- `{ "status"?: number, "sse": [{ "event"?: string, "data": any }] }`: a `text/event-stream` body; each entry becomes `event: <event>\ndata: <data>\n\n`, with `data` JSON-encoded unless it is a string (`"[DONE]"`).
- `{ "hang": true }`: accept the request and never answer (the client times out or aborts).
- `sse` with `"hang_after": true`: send the listed events, then keep the connection open without ending it (the client aborts or times out mid-stream).

Replies are complete and fixed; drivers must not rely on any default mock behaviour. Chat streams always end with a usage chunk (`choices: []`), as the API does when `stream_options.include_usage` is set; the SDKs request it.

### Clients

Provider clients point at the mock (`OPENAI_BASE_URL` = `<mock>/v1`, Anthropic base URL = `<mock>`), use any API key, and have **retries disabled** (`maxRetries` / `max_retries` = 0). LangChain steps use a `ChatOpenAI` on the same mock.

### `steps`

Run in order. Ops:

| `op` | Fields | Meaning |
| --- | --- | --- |
| `interaction` | `options`, `steps`, `expect_error`? | Run `steps` inside `aiInteraction(options)` / `ai_interaction(**options)`. Option keys: `user_id`, `anonymous_id`, `conversation_id`, `feature`, `intent`, `trace_id`, `input_method`, `prompt_text`, `trigger`, `account_id`, `on_behalf_of`, `trigger_source`, `task_name`, `parent_interaction_id`, `tool_breakdown`, `cookies` (a `Cookie` header string or a name-to-value map, passed as is), `identity_from_cookies`, `classify`. With `expect_error`, the interaction raises and the driver swallows the error. After the step the driver awaits the SDK's `flush()`, so classifications land before the next step. |
| `task` | `task_name`, `options`, `steps`, `expect_error`? | Run `steps` inside `aiTask(task_name, options)` / `ai_task(task_name, **options)`. Option keys as for `interaction` minus `trigger`, `task_name` and the prompt keys; `parent_interaction_id` may be `null` (opt out of chaining). Becomes the current interaction, like `interaction`. The driver awaits `flush()` after it, as for `interaction`. |
| `context` | `values`, `steps` | Run `steps` inside `aiContext(values)` / `ai_context(**values)`. Keys: `user_id`, `anonymous_id`, `conversation_id`, `feature`, `account_id`, `on_behalf_of`, `context`, `cookies`. A top-level `context` step (not nested in an `interaction` or `task`) is followed by the SDK's `flush()`, as for `interaction`. |
| `call` | `api`, `params`, `consume`?, `timeout_ms`?, `abort_after_ms`?, `expect_error`? | One call through the SDK's wrapped client. `params` is the request body as passed to the client. `api`: `openai.chat` (`chat.completions.create`), `openai.responses` (`responses.create`), `anthropic.messages` (`messages.create`), `anthropic.messages.stream` (the `messages.stream()` helper: iterate it, then read the final message). Streams (`params.stream: true`, and the helper) are iterated to the end, or with `consume: "first_chunk"` the driver stops after the first chunk (`break`). `timeout_ms` sets the client request timeout; `abort_after_ms` aborts the request (AbortSignal / task cancellation) after that delay; an abort mid-stream (`params.stream: true`) may end the stream quietly (the Anthropic Node.js SDK does) or raise (a cancelled Python task): without `expect_error`, drivers swallow an abort or cancellation error raised while consuming such a stream. Other aborts raise as usual. `during: [steps]` (streams only): after the first chunk arrives, the driver runs these steps, then keeps consuming. With `expect_error`, the call raises and the driver swallows the error inside the interaction. |
| `raise` | `message` | Raise an application error (a plain `Error` / `Exception`) inside the current interaction. |
| `set_intent` / `set_outcome` | `value` | On the current interaction. |
| `end` | `response_text`?, `extra_properties`?, `status`? | End the current interaction now, with that response text, extra (custom) properties and status (passed as is, also when it is not a valid status). |
| `record_call` | `provider`, `model`, `input_tokens`?, `output_tokens`?, `cached_input_tokens`?, `cache_write_tokens`?, `cost_usd`?, `call_count`?, `error_count`?, `agent_name`?, `response_id`?, `finish_reason`?, `error_type`?, `usage_known`? | `recordCall` / `record_call` on the current interaction with those fields (camelCase in Node.js). |
| `record_tool_call` | `count`?, `calls`? | `recordToolCall` / `record_tool_call` on the current interaction. Each call may have `id`, `name`, `mcp_server`, `parent_tool`, `agent_name`, `error`, `error_type`, `duration_ms`, `args` or `result`. |
| `record_tool_result` | `id`, `result` | `recordToolResult` / `record_tool_result`; result may have `error`, `error_type`, `duration_ms` or `result`. |
| `track_action` | `options` | `trackAction` / `track_action` with `action_type`, `interaction_id`, `conversation_id`?, `user_id`?, `anonymous_id`?, `action_details`?, `account_id`?, `on_behalf_of`?. `interaction_id: "$last"` means the ID of the most recently started interaction or task in this scenario. |
| `register_price` | `model`, `input_per_mtok`, `output_per_mtok`, `cached_input_per_mtok`?, `cache_write_per_mtok`?, `cache_write_1h_per_mtok`?, `provider`? | Register one price. |
| `configure_prices` | `prices` (`{ model: price }`) | `configure(prices=...)`: merged into the registered prices. |
| `clear_prices` | | Empty the price table. |
| `langchain_tool` | `name`, `tool_call_id`?, `fail`? | Run a LangChain tool named `name` (no arguments; returns `"ok"`, or with `fail` raises a plain error) with one `RudderStackCallbackHandler()`. With `tool_call_id`, invoke it with a tool call `{ name, args: {}, id: tool_call_id, type: "tool_call" }`, so the handler gets that ID; without one, invoke it with `{}`. With `fail`, the driver swallows the error inside the interaction. |
| `langchain_invoke` | `model`, `input`, `metadata`?, `tags`?, `handler`?, `ls_provider`?, `run_name`? | `ChatOpenAI(model).invoke(input)` with one `RudderStackCallbackHandler` (options from `handler`: `emit_prompt`, `trigger`, `agent_name`) and the given run `metadata` / `tags`. With `run_name`, the model is invoked inside a root `RunnableLambda` with that run name (as in a LangGraph graph), passing the config on. With `ls_provider`, the model reports that value as its LangSmith provider (`ls_provider` in the run metadata LangChain builds; a `ChatOpenAI` subclass overriding `getLsParams` / `_get_ls_params`). |
| `langchain_stream` | as `langchain_invoke`, plus `consume`? | Same model and handler, streamed: `model.stream(input, config)` iterated to the end, or with `consume: "first_chunk"` stopped after the first chunk (`break`). |
| `claude_messages` | `prompt`, `options`?, `tracking`?, `frames` | The Claude Agent SDK integration (`trackedQuery(params, tracking)` / `tracked_query(prompt=..., options=..., **tracking)`) over a scripted transport that emits `frames` (raw `stream-json` messages as the `claude` CLI prints them: `system`, `assistant`, `user`, `stream_event`, `result`) instead of starting the CLI. `prompt` is a string, or `null` for streaming input: the prompt is then an async iterable the driver controls, and a frame `{ "type": "prompt", "text": "..." }` means the app's iterable yields one user message with that text at that point (the transport reads it before emitting the next frame); prompt frames are never emitted as messages. `options` are query options: `resume` (a session id), `continue` (`continue_conversation`), `fork_session`. `tracking` holds interaction option keys as for `interaction` plus `usage_baseline` (`{ "modelUsage": {...}, "total_cost_usd": n }`, the CLI's result shape). Every message is consumed. Inside an `interaction` it reports into it. |

## `expected` and normalisation

`expected` lists every track call the scenario must produce, in emission order. Before comparing, normalise each emitted message to:

```json
{ "event": "...", "userId"?: "...", "anonymousId"?: "...", "properties": {}, "context": {} }
```

- Keep only `event`, `userId`, `anonymousId` (omit when unset or null), `properties` and `context`. Drop every other envelope field (`messageId`, `timestamp`, `originalTimestamp`, `sentAt`, `type`, `integrations`, ...).
- `context`: drop `library`; in `context.wrapperLibrary` drop the top-level `name` and `version` (each SDK sends its own) and keep `specVersion` and `integration`; a nested outer `wrapperLibrary` is kept as is.
- IDs minted by the SDK are UUID v4 strings. An `interaction_id` or `parent_interaction_id` that is a UUID v4 becomes `$int1`, `$int2`, ... (one shared map; within an event `interaction_id` is mapped first) and a `conversation_id` that is one becomes `$conv1`, ..., numbered in order of first appearance within the scenario. Other (caller-supplied) IDs are compared literally.
- `latency_ms`, `time_to_first_token_ms`, `tool_duration_ms` and `classifier_duration_ms`, when present with a number >= 0, become `"<number>"`; so do `duration_ms` and `max_duration_ms` in each `tool_breakdown` entry. Present vs absent still matters.

Then compare:

- Objects by key set and values; key order is ignored. A missing or extra key is a difference.
- Arrays by length and position.
- Numbers by value with a relative tolerance of 1e-9 (`0` equals `0.0`); with `"exact_numbers": true` on the scenario, numbers must be exactly equal.
- Everything else strictly.

Each emitted event must also validate against `spec/ai-events-v0.2.schema.json` (the drivers' usual schema check); a declared tool event (a name not starting with `ai_`, carrying `tool_status`) against `$defs/declared_tool_event`.

## Rules the expected events encode

- No `spec_version` property: every event carries `context.wrapperLibrary.specVersion: "0.2.0"` on the SDK's own level.
- Minted `interaction_id` and fallback `conversation_id` values are UUID v4; the SDK never invents an `anonymousId` when a `userId` is set (`ai_system` only when there is no identity).
- Every `usage_breakdown` entry has `total_tokens` (input + output).

- The last model call decides the status: a failed final call gives `response_status: error` (or `timeout` / `cancelled`) and its `error_type`, even after earlier successes; a successful retry is a success. An error raised out of the interaction sets the status from that error.
- The held `ai_user_prompt_created` is sent when the first model call starts: an intent set before that is on it, one set during or after the first call only on `ai_response_received`.
- Empty strings for `user_id`, `anonymous_id`, `conversation_id` and `feature` (interaction and `track_action` options) are absent: the context's value applies.
- `primary_model` / `primary_provider`: the last successful call; when no call succeeded (an error, timeout or cancelled answer), the last attempted call.
- A stream closed before it completed (`break`, abort) is a cancelled call: `error_type: cancelled`, tokens seen so far, no `cost_usd`; the answer is `cancelled` when it was the last call.
- No cost the SDK does not know: failed and cancelled calls carry no `cost_usd` (unless a framework reported one) and add nothing to totals; a priced `0` is sent. `total_cost_usd` (and an entry's `cost_usd`) is the sum of the priced calls, sent only when at least one call is priced and every successful call is.
- A failed Responses API response keeps its usage; its per-call event has `finish_reason: failed` and `error_type: api_error`.
- `tool_call_count` counts every tool the model invoked, including Anthropic `server_tool_use` / `mcp_tool_use` and Responses API `*_call` items.
- Prices: a registered name prices a model with exactly that name, or that name followed by a version suffix (dates `-YYYY-MM-DD` / `-YYYYMMDD`, `-NNN` / `-NNNN`, `-v<n>[.<n>]`, `:<tag>`, `@<version>`, `-latest`, in any sequence), never another model of the family (`gpt-4o` does not price `gpt-4o-mini`). The longest matching name wins, a provider-specific price beats a generic one for the same name, `configure(prices)` merges. Costs are rounded half-up to 8 decimals. `cache_write_1h_per_mtok` prices Anthropic 1-hour cache writes (`cache_creation.ephemeral_1h_input_tokens`), defaulting to `cache_write_per_mtok`.
- LangChain outside an interaction: the handler opens a `user`-triggered interaction (prompt event included) with identity from run metadata; `agent_name` from `agent_name` / `lc_agent_name` metadata or an `agent:<name>` tag.
- Claude Agent SDK `modelUsage` rows whose model has no assistant message and ran no subagent (a subagent tool result's `resolvedModel`) in a tracked stream are internal CLI bookkeeping calls: they do not contribute to `llm_call_count`, tokens, cost or `usage_breakdown`. The primary model's row is always kept. A turn with a subagent whose model is unknown, and standalone result mapping (no message stream), keep every reported row.
- Background fields (`account_id`, `on_behalf_of`, `trigger_source`, `task_name`, `parent_interaction_id`) are on every event of an interaction when set (`ai_user_action`: `account_id`, `on_behalf_of`), never null or empty, and SDK-owned: extra properties with those names are ignored. `account_id` / `on_behalf_of` fall back to the context.
- `aiTask`: `trigger: system`, no prompt event, never the enclosing `userId` / `anonymousId`. Without `parent_interaction_id` it chains to the current interaction (and takes its `conversation_id`); an explicit one wins (no conversation inherited); `null` opts out. `trigger_source` defaults to `agent` whenever there is a parent. Otherwise `conversation_id` is minted (the context's is not used).
- `tool_breakdown` (opt-in) is one entry per agent/MCP server/tool/parent combination, built from the same de-duplicated calls as `tool_call_count`, so the `call_count`s sum to it. Flat `mcp__server__tool` names split into `mcp_server` and `tool_name`; unnamed calls are `unknown`.
- `error_count` counts known failures. `error_types` uses only `rate_limit`, `timeout`, `cancelled`, `denied`, `auth_error`, `invalid_request`, `connection_error` and `api_error`; unknown categories become `api_error`, never raw messages.
- `duration_ms` sums measured durations even with partial coverage; `measured_count` is that coverage and `max_duration_ms` the maximum. Nested durations with `parent_tool` are inclusive.
- Entries sort by `agent_name`, `mcp_server`, `tool_name`, `parent_tool` (absent sorts as empty), in UTF-16 code-unit order. An explicit `mcp_server` wins over the one in an `mcp__server__tool` name; `error_type` only categorises a call that failed (`error: true`). A tool span without a provider ID completes an earlier call of the same tool and MCP server whose agent and parent tool match or are unknown on either side.
- Claude Agent SDK attribution: a subagent's messages (`parent_tool_use_id` set) take the `subagent_type` input of the `Task` / `Agent` call that launched them (else the message's own `subagent_type`, which the Python SDK does not expose); main-loop messages have no `agent_name`. Their tools carry that `agent_name` and `parent_tool`, the launching call's tool name when it was seen. Each model's turn totals are split over its (agent, loop) groups: as observed when they add up, else each token kind in proportion to what was observed (largest remainders); the model's cost is split by Claude price ratios (input 1, cache read 0.1, cache write 1.25, output 5), the last group (the main loop when present) taking the rest, so entries always add up to `modelUsage`. A query that neither resumes nor continues a session never treats its first result as cumulative.
- Identity from cookies (RudderStack JavaScript SDK v3): `rl_anonymous_id` → `anonymousId`, `rl_user_id` → `userId` (fallback only: not when any explicit or context `user_id` or `anonymous_id` is set), the `rl_session` object's `id` → `context.sessionId` (a number; `sessionStart` is never sent; none when its numeric `expiresAt` is in the past). Explicit interaction options > `aiContext` values > cookies. Unreadable cookies are skipped. `identity_from_cookies: false` (global, or per interaction, which wins) ignores cookies, also for a `track_action` inside that interaction. `aiTask` never reads cookies.
- Opt-in text (`prompt_text`, `response_text`, `action_details.feedback_text`) is masked by the built-in patterns by default, exactly as `spec/fixtures/redaction-v0.1.json` specifies (`[email]`, `[phone]`, `[card]`, `[ip]`, `[secret]`, `[ssn]`, `[iban]`); text over 32000 code points is withheld (not sent). `redact: false` sends it unmasked.
- `ai_user_action`: `action_details` is omitted when nothing is left in it (for example only a `feedback_text` that capture is off for).
- Declared tool events: one track event per tool call of a tool with a rule, named by the rule, at most once per call (the same de-duplicated calls as `tool_call_count`). It is sent as soon as the call is settled (its outcome, or an output without an outcome, is seen: an Anthropic `tool_result`, an OpenAI `role: tool` message or Responses `*_call_output` item in a later request of the interaction, a LangChain tool end/error), otherwise when the interaction ends, just before `ai_response_received`. Properties: the rule's `properties()` output first, then the interaction's IDs and background fields, `trigger`, `agent_name` (when the call has one), `tool_name`, `tool_call_id` (the provider's ID; absent for calls without one, such as a LangChain tool run without a tool call), `tool_status` (`success` / `error` from the outcome, else `unknown`) and `tool_duration_ms` (measured only, rounded; never `0` with `unknown`). SDK-owned names in `properties()` output are dropped. `when()` false or raising sends nothing; `properties()` raising sends the event without custom properties. Arguments and results are never sent otherwise.
- Intent classification (`classifier` configured): each interaction that ends with `response_status: success` and has classification on sends one `ai_interaction_classified`. On by default only for interactions the app opens itself (`aiInteraction` / `startInteraction`) with `trigger: user`; off for `aiTask` unless the task option `classify: true`, and off for interactions an integration opens on its own (a call outside any interaction, a LangChain handler run, a Claude query turn) unless that integration is given `classify: true`; the interaction option `classify: false` opts out. It is sent after its `ai_response_received`, never before and never blocking it. Properties: the interaction's IDs and background fields, `trigger`, `intent` (the classifier's value when it is one of `intents`, any non-empty string when no `intents` are configured, else `other`), `outcome` (one of `outcomes`, default `resolved`, `partial`, `unresolved`, `unclear`; else `unclear`), `intent_summary` (from `classify` whenever it returns one; from a model client only with `intent_summary: true`; masked like other text, then whitespace collapsed, cut to the first sentence, at most 25 words and 280 characters (code points), and withheld when it still matches a pattern or masking fails), `classifier` (`custom` for `classify`, `model` for a model client), `classifier_model` (model only), `classifier_duration_ms`, `classifier_cost_usd` (model only, when priced; never added to `total_cost_usd`). A raising or timed-out classifier, or an unparseable reply, sends nothing.

# Cookie fixture format (`cookies-v3.json`)

Generated by `scripts/generate-cookies-fixture.mjs` with `@rudderstack/analytics-js-cookies`; both SDKs must reproduce it exactly.

- `values[]`: `{ name, description, raw, decoded }`. `raw` is a cookie value as it appears in a `Cookie` header. Decoding: URL-decode it (`decodeURIComponent`; invalid percent-encoding or invalid UTF-8 → unreadable, and `+` stays `+`); an empty result is unreadable; with the `RS_ENC_v3_` prefix, base64-decode the rest (Node's `Buffer` rules: missing padding is fine) to UTF-8; then `JSON.parse`. Any failure gives `null`.
- `identities[]`: `{ name, description, cookies, expected }`. `cookies` is a header string or a name-to-value map. A header splits on `;`; each segment splits on its first `=`, name and value trimmed; segments without `=` or with an empty name are skipped; a repeated name keeps the last value. Map values are decoded the same way. `expected` has `anonymous_id` / `user_id` when the decoded value is a non-empty string, and `session_id` when `rl_session` decodes to an object whose `id` is a positive integer number (a safe integer).
