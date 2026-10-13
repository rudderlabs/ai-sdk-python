# Conformance fixture format (`conformance-v0.2.json`)

One JSON file, shared by the Node.js (`@rudderstack/ai`) and Python (`rudderstack-ai`) SDKs. Each SDK has a driver that runs every scenario and compares the events it emits with `expected`. Keys are snake_case; drivers map them to their own option names (camelCase in Node.js).

```json
{
  "fixture_version": 1,
  "spec_version": "0.2.0",
  "description": "...",
  "scenarios": [
    { "name": "...", "description": "...", "config": {}, "replies": {}, "steps": [], "expected": [] }
  ]
}
```

## Per scenario

Start each scenario from a clean state: a fresh in-memory RudderStack client set as the global client, `capture_content`, `emit_llm_calls` and `tool_breakdown` from `config` (all default `false`), `identity_from_cookies` from `config` (default `true`), `redact` from `config` (default `true`: built-in masking, no hook), an empty price table, and an empty reply queue on the mock LLM server.

### `config`

`{ "capture_content"?: boolean, "emit_llm_calls"?: boolean, "tool_breakdown"?: boolean, "identity_from_cookies"?: boolean, "redact"?: boolean, "event_rules"?: { "tools": { <tool name>: <rule> } }, "classifier"?: { "intents"?, "outcomes"?, "intent_summary"? }, "classify"?: { "intent"?, "outcome"?, "intent_summary"? } | "throw" }`, passed to `configure`.

A tool rule is an event name (string) or `{ "event", "properties_args"?, "properties"?, "when"? }`, mapped to a real rule as follows: `properties_args: [keys]` is `properties(args, result) = { key: args[key] for each key }` (a missing key is sent as absent, not null); `properties: "throw"` raises instead; `when: "never"` returns false; `when: "throw"` raises. Without `event_rules` there are no rules.

`classifier` is passed as `configure(classifier=...)` (no client or model: the scenarios classify with `classify`). `classify` is the deterministic classifier: an object means `classify(turn)` returns exactly those fields (`intent_summary` as `intentSummary` in Node.js); `"throw"` means it raises. Without either, classification is off.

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

Replies are complete and fixed; drivers must not rely on any default mock behaviour. Chat streams always end with a usage chunk (`choices: []`), as the API does when `stream_options.include_usage` is set; the SDKs request it.

### Clients

Provider clients point at the mock (`OPENAI_BASE_URL` = `<mock>/v1`, Anthropic base URL = `<mock>`), use any API key, and have **retries disabled** (`maxRetries` / `max_retries` = 0). LangChain steps use a `ChatOpenAI` on the same mock.

### `steps`

Run in order. Ops:

| `op` | Fields | Meaning |
| --- | --- | --- |
| `interaction` | `options`, `steps`, `expect_error`? | Run `steps` inside `aiInteraction(options)` / `ai_interaction(**options)`. Option keys: `user_id`, `anonymous_id`, `conversation_id`, `feature`, `intent`, `trace_id`, `input_method`, `prompt_text`, `trigger`, `account_id`, `on_behalf_of`, `trigger_source`, `task_name`, `parent_interaction_id`, `tool_breakdown`, `cookies` (a `Cookie` header string or a name-to-value map, passed as is), `identity_from_cookies`, `classify`. With `expect_error`, the interaction raises and the driver swallows the error. After the step the driver awaits the SDK's `flush()`, so classifications land before the next step. |
| `task` | `task_name`, `options`, `steps`, `expect_error`? | Run `steps` inside `aiTask(task_name, options)` / `ai_task(task_name, **options)`. Option keys as for `interaction` minus `trigger`, `task_name` and the prompt keys; `parent_interaction_id` may be `null` (opt out of chaining). Becomes the current interaction, like `interaction`. The driver awaits `flush()` after it, as for `interaction`. |
| `context` | `values`, `steps` | Run `steps` inside `aiContext(values)` / `ai_context(**values)`. Keys: `user_id`, `anonymous_id`, `conversation_id`, `feature`, `account_id`, `on_behalf_of`, `context`, `cookies`. |
| `call` | `api`, `params`, `consume`?, `timeout_ms`?, `abort_after_ms`?, `expect_error`? | One call through the SDK's wrapped client. `params` is the request body as passed to the client. `api`: `openai.chat` (`chat.completions.create`), `openai.responses` (`responses.create`), `anthropic.messages` (`messages.create`), `anthropic.messages.stream` (the `messages.stream()` helper: iterate it, then read the final message). Streams (`params.stream: true`, and the helper) are iterated to the end, or with `consume: "first_chunk"` the driver stops after the first chunk (`break`). `timeout_ms` sets the client request timeout; `abort_after_ms` aborts the request (AbortSignal / task cancellation) after that delay. With `expect_error`, the call raises and the driver swallows the error inside the interaction. |
| `raise` | `message` | Raise an application error (a plain `Error` / `Exception`) inside the current interaction. |
| `set_intent` / `set_outcome` | `value` | On the current interaction. |
| `end` | `response_text`?, `extra_properties`? | End the current interaction now, with that response text and extra (custom) properties. |
| `track_action` | `options` | `trackAction` / `track_action` with `action_type`, `interaction_id`, `conversation_id`?, `user_id`?, `anonymous_id`?, `action_details`?, `account_id`?, `on_behalf_of`?. `interaction_id: "$last"` means the ID of the most recently started interaction or task in this scenario. |
| `register_price` | `model`, `input_per_mtok`, `output_per_mtok`, `cached_input_per_mtok`?, `cache_write_per_mtok`?, `provider`? | Register one price. |
| `configure_prices` | `prices` (`{ model: price }`) | `configure(prices=...)`: merged into the registered prices. |
| `clear_prices` | | Empty the price table. |
| `langchain_tool` | `name`, `tool_call_id`?, `fail`? | Run a LangChain tool named `name` (no arguments; returns `"ok"`, or with `fail` raises a plain error) with one `RudderStackCallbackHandler()`. With `tool_call_id`, invoke it with a tool call `{ name, args: {}, id: tool_call_id, type: "tool_call" }`, so the handler gets that ID; without one, invoke it with `{}`. With `fail`, the driver swallows the error inside the interaction. |
| `langchain_invoke` | `model`, `input`, `metadata`?, `tags`?, `handler`? | `ChatOpenAI(model).invoke(input)` with one `RudderStackCallbackHandler` (options from `handler`: `emit_prompt`, `trigger`, `agent_name`) and the given run `metadata` / `tags`. |

## `expected` and normalisation

`expected` lists every track call the scenario must produce, in emission order. Before comparing, normalise each emitted message to:

```json
{ "event": "...", "userId"?: "...", "anonymousId"?: "...", "properties": {}, "context": {} }
```

- Keep only `event`, `userId`, `anonymousId` (omit when unset or null), `properties` and `context`. Drop every other envelope field (`messageId`, `timestamp`, `originalTimestamp`, `sentAt`, `type`, `integrations`, ...).
- `context`: drop `library`; in `context.wrapperLibrary` drop the top-level `name` and `version` (each SDK sends its own) and keep `specVersion` and `integration`; a nested outer `wrapperLibrary` is kept as is.
- IDs minted by the SDK are UUID v4 strings. An `interaction_id` or `parent_interaction_id` that is a UUID v4 becomes `$int1`, `$int2`, ... (one shared map; within an event `interaction_id` is mapped first) and a `conversation_id` that is one becomes `$conv1`, ..., numbered in order of first appearance within the scenario. Other (caller-supplied) IDs are compared literally.
- `latency_ms`, `time_to_first_token_ms`, `tool_duration_ms` and `classifier_duration_ms`, when present with a number >= 0, become `"<number>"`; so does `duration_ms` in each `tool_breakdown` entry. Present vs absent still matters.

Then compare:

- Objects by key set and values; key order is ignored. A missing or extra key is a difference.
- Arrays by length and position.
- Numbers by value with a relative tolerance of 1e-9 (`0` equals `0.0`).
- Everything else strictly.

Each emitted event must also validate against `spec/ai-events-v0.2.schema.json` (the drivers' usual schema check); a declared tool event (a name not starting with `ai_`, carrying `tool_status`) against `$defs/declared_tool_event`.

## Rules the expected events encode

- No `spec_version` property: every event carries `context.wrapperLibrary.specVersion: "0.2.0"` on the SDK's own level.
- Minted `interaction_id` and fallback `conversation_id` values are UUID v4; the SDK never invents an `anonymousId` when a `userId` is set (`ai_system` only when there is no identity).
- Every `usage_breakdown` entry has `total_tokens` (input + output).

- The last model call decides the status: a failed final call gives `response_status: error` (or `timeout` / `cancelled`) and its `error_type`, even after earlier successes; a successful retry is a success. An error raised out of the interaction sets the status from that error.
- An intent set before the first model call is on the held `ai_user_prompt_created` too.
- `primary_model` / `primary_provider`: the last successful call; when no call succeeded (an error, timeout or cancelled answer), the last attempted call.
- A stream closed before it completed (`break`, abort) is a cancelled call: `error_type: cancelled`, tokens seen so far, no `cost_usd`; the answer is `cancelled` when it was the last call.
- No cost the SDK does not know: failed and cancelled calls carry no `cost_usd` (unless a framework reported one) and add nothing to totals; a priced `0` is sent. `total_cost_usd` (and an entry's `cost_usd`) is the sum of the priced calls, sent only when at least one call is priced and every successful call is.
- A failed Responses API response keeps its usage; its per-call event has `finish_reason: failed` and `error_type: api_error`.
- `tool_call_count` counts every tool the model invoked, including Anthropic `server_tool_use` / `mcp_tool_use` and Responses API `*_call` items.
- Prices: longest prefix wins, a provider-specific price beats a generic one for the same model, `configure(prices)` merges.
- LangChain outside an interaction: the handler opens a `user`-triggered interaction (prompt event included) with identity from run metadata; `agent_name` from `agent_name` / `lc_agent_name` metadata or an `agent:<name>` tag.
- Background fields (`account_id`, `on_behalf_of`, `trigger_source`, `task_name`, `parent_interaction_id`) are on every event of an interaction when set (`ai_user_action`: `account_id`, `on_behalf_of`), never null or empty, and SDK-owned: extra properties with those names are ignored. `account_id` / `on_behalf_of` fall back to the context.
- `aiTask`: `trigger: system`, no prompt event, never the enclosing `userId` / `anonymousId`. Without `parent_interaction_id` it chains to the current interaction (and takes its `conversation_id`); an explicit one wins (no conversation inherited); `null` opts out. `trigger_source` defaults to `agent` whenever there is a parent. Otherwise `conversation_id` is minted (the context's is not used).
- `tool_breakdown` (opt-in: `configure(tool_breakdown)`, overridden per interaction or task) is one entry per tool name, sorted by `tool_name`, built from the same de-duplicated calls as `tool_call_count`, so the `call_count`s sum to it. A call reported without a name is `unknown`. Absent when off or when no tool was called; a custom `tool_breakdown` property is ignored.
- `error_count` counts calls known to have failed and is present only when the outcome of at least one call of that tool is known. An Anthropic call's outcome comes from the `tool_result` block a later request in the same interaction sends back (`is_error: true` is a failure); a LangChain tool run's from its end or error callback. Chat Completions calls never have a known outcome.
- `duration_ms` is the sum of measured execution times (LangChain tool runs), rounded to whole milliseconds, present only when every call of that tool was measured.
- Identity from cookies (RudderStack JavaScript SDK v3): `rl_anonymous_id` → `anonymousId`, `rl_user_id` → `userId` (fallback only), the `rl_session` object's `id` → `context.sessionId` (a number; `sessionStart` is never sent). Explicit interaction options > `aiContext` values > cookies. Unreadable cookies are skipped. `identity_from_cookies: false` (global, or per interaction, which wins) ignores cookies, also for a `track_action` inside that interaction. `aiTask` never reads cookies.
- Opt-in text (`prompt_text`, `response_text`, `action_details.feedback_text`) is masked by the built-in patterns by default, exactly as `spec/fixtures/redaction-v0.1.json` specifies (`[email]`, `[phone]`, `[card]`, `[ip]`, `[secret]`). `redact: false` sends it unmasked.
- Declared tool events: one track event per tool call of a tool with a rule, named by the rule, at most once per call (the same de-duplicated calls as `tool_call_count`). It is sent as soon as the call is settled (its outcome, or an output without an outcome, is seen: an Anthropic `tool_result`, an OpenAI `role: tool` message or Responses `*_call_output` item in a later request of the interaction, a LangChain tool end/error), otherwise when the interaction ends, just before `ai_response_received`. Properties: the rule's `properties()` output first, then the interaction's IDs and background fields, `trigger`, `agent_name` (when the call has one), `tool_name`, `tool_call_id` (the provider's ID; absent for calls without one, such as a LangChain tool run without a tool call), `tool_status` (`success` / `error` from the outcome, else `unknown`) and `tool_duration_ms` (measured only, rounded; never `0` with `unknown`). SDK-owned names in `properties()` output are dropped. `when()` false sends nothing; `when()` or `properties()` raising sends the event without custom properties. Arguments and results are never sent otherwise.
- Intent classification (`classifier` / `classify` configured): each interaction that ends with `response_status: success` and has classification on (default for `trigger: user`, off for `aiTask` unless the task option `classify: true`; the interaction option `classify: false` opts out) sends one `ai_interaction_classified` after its `ai_response_received`, never before and never blocking it. Properties: the interaction's IDs and background fields, `trigger`, `intent` (the classifier's value when it is one of `intents`, any non-empty string when no `intents` are configured, else `other`), `outcome` (one of `outcomes`, default `resolved`, `partial`, `unresolved`, `unclear`; else `unclear`), `intent_summary` (from `classify` whenever it returns one; from a model client only with `intent_summary: true`; whitespace collapsed, cut to the first sentence, at most 25 words and 280 characters, masked like other text, and withheld when it still matches a pattern or masking fails), `classifier` (`custom` for `classify`, `model` for a model client), `classifier_model` (model only), `classifier_duration_ms`, `classifier_cost_usd` (model only, when priced; never added to `total_cost_usd`). A raising or timed-out classifier, or an unparseable reply, sends nothing.

# Cookie fixture format (`cookies-v3.json`)

Generated by `scripts/generate-cookies-fixture.mjs` with `@rudderstack/analytics-js-cookies`; both SDKs must reproduce it exactly.

- `values[]`: `{ name, description, raw, decoded }`. `raw` is a cookie value as it appears in a `Cookie` header. Decoding: URL-decode it (`decodeURIComponent`; invalid percent-encoding or invalid UTF-8 → unreadable, and `+` stays `+`); an empty result is unreadable; with the `RS_ENC_v3_` prefix, base64-decode the rest (Node's `Buffer` rules: missing padding is fine) to UTF-8; then `JSON.parse`. Any failure gives `null`.
- `identities[]`: `{ name, description, cookies, expected }`. `cookies` is a header string or a name-to-value map. A header splits on `;`; each segment splits on its first `=`, name and value trimmed; segments without `=` or with an empty name are skipped; a repeated name keeps the last value. Map values are decoded the same way. `expected` has `anonymous_id` / `user_id` when the decoded value is a non-empty string, and `session_id` when `rl_session` decodes to an object whose `id` is a positive integer number (a safe integer).
