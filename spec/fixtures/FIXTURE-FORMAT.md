# Conformance fixture format (`conformance-v0.4.json`)

One JSON file, shared by the Node.js (`@rudderstack/ai`) and Python (`rudderstack-ai`) SDKs. Each SDK has a driver that runs every scenario and compares the events it emits with `expected`. Keys are snake_case; drivers map them to their own option names (camelCase in Node.js).

```json
{
  "fixture_version": 1,
  "spec_version": "0.4.0",
  "description": "...",
  "scenarios": [
    { "name": "...", "description": "...", "config": {}, "replies": {}, "steps": [], "expected": [], "default_prices"?: [], "exact_numbers"?: true, "per_call_content"?: true }
  ]
}
```

## Per scenario

Start each scenario from a clean state: a fresh in-memory RudderStack client set as the global client, `capture_content`, `emit_llm_calls`, `emit_task_started` and `tool_breakdown` from `config` (all default `false`), `identity_from_cookies` from `config` (default `true`), `redact` from `config` (default `true`: built-in masking, no hook), `azure_deployment_models` from `config` (`azureDeploymentModels` in Node.js), `default_prices` from `config` (default `true`; `defaultPrices` in Node.js), `prefer_registered_prices` from `config` (default `false`; `preferRegisteredPrices` in Node.js), an empty registered price table, a default price table of the scenario's `default_prices` (an array of entries in the shape of `model-prices-v1.json`: `provider`, `model`, `input_per_mtok`, `output_per_mtok` and the optional rates of `register_price`; SDK-7666; empty when absent, so scenarios never depend on the shipped list prices), no Azure deployment mapping, and an empty reply queue on the mock LLM server. Claude session ids are unique per scenario, so the SDKs' in-process session usage map needs no reset.

### `config`

`{ "capture_content"?: boolean | <policy>, "emit_llm_calls"?: boolean, "emit_spans"?: boolean, "emit_task_started"?: boolean, "tool_breakdown"?: boolean, "identity_from_cookies"?: boolean, "redact"?: boolean, "default_prices"?: boolean, "prefer_registered_prices"?: boolean, "azure_deployment_models"?: { <deployment>: <base model> }, "event_rules"?: { "tools": { <tool name>: <rule> } }, "classifier"?: { "intents"?, "outcomes"?, "classify": { "intent"?, "outcome"?, "intent_summary"? } | "throw", "delay_ms"? }, "server_feedback"?: boolean, "evaluator"?: { "scores": [<score>] } | "throw", "credits"?: { "by_model": { <model>: <credits> } } | "throw" }`, passed to `configure`.

A tool rule is an event name (string) or `{ "event", "properties_args"?, "properties"?, "when"? }`, mapped to a real rule as follows: `properties_args: [keys]` is `properties(args, result) = { key: args[key] for each key }` (a missing key is sent as absent, not null); `properties: "throw"` raises instead; `when: "never"` returns false; `when: "throw"` raises. Without `event_rules` there are no rules.

A `capture_content` policy is an object with snake_case keys (`default`, `answer_text`, `llm_calls`, `spans`, `feedback_text`, `score_explanation`, `intent_summary`, `call_reason`, `error_message`; `spans` is a boolean or `{ default, messages, tool_calls, http }`), mapped to the SDK's own option (camelCase in Node.js). Interaction and task `options` may carry `capture_content` in the same form. How levels resolve is fixed by `capture-policy-v0.1.json`.

`capture-policy-v0.1.json` has its own sections: `resolution` (levels to the resolved flags), `invalid` (objects every level must reject), `invalid_at_call_site` (an invalid object in interaction or task options, `level: "interaction" | "task"`, must throw a type error from the call that opens it, before any event), `custom_properties` and `spans`. Any case may carry `not_applicable: { <sdk>: <reason> }` (`node`, `python`, `go`): that SDK's runner reports the case as not applicable, with the reason, instead of running it; other SDKs must run it. Go marks the invalid-object cases not applicable because its types enforce booleans and unknown keys don't compile.

`classifier` is passed as `configure(classifier={classify, intents, outcomes})` (no client or model: the scenarios classify with a deterministic `classify` function). `classify` as an object means `classify(turn)` returns exactly those fields (`intent_summary` as `intentSummary` in Node.js); `"throw"` means it raises. With `delay_ms`, the function returns its result (or raises) after that many milliseconds (Node.js: a promise; Python: an async function when a loop runs, otherwise it sleeps in the worker). Without `classifier`, classification is off.

`server_feedback` (default `true`) is `configure(serverFeedback)` / `server_feedback`. `evaluator` is an evaluator function that returns exactly the listed scores for every turn (each score's keys snake_case: `evaluation_name`, `score_value`?, `score_label`?, `evaluator`, `sampled`?, `explanation`?; camelCased in Node.js), or raises with `"throw"`. Without `evaluator`, evaluation is off.

`credits` is the credits hook (`configure({ credits })` / `configure(credits=...)` / `Options.Credits`): it returns `by_model[call.model]` for every call it is asked about, and no credits for a model not listed; `"throw"` means it raises. Without `credits`, there is no hook.

### `replies`

Exact provider replies, queued per route and served in order, one per request:

| Route                | Endpoint                                                                                                                                    |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `openai.chat`        | `POST /v1/chat/completions`                                                                                                                 |
| `openai.responses`   | `POST /v1/responses`                                                                                                                        |
| `anthropic.messages` | `POST /v1/messages`                                                                                                                         |
| `google.generate`    | `POST .../models/<model>:generateContent` (Gemini API `/v1beta/models/...`, Vertex AI express mode `/v1beta1/publishers/google/models/...`) |
| `google.stream`      | `POST .../models/<model>:streamGenerateContent?alt=sse`                                                                                     |

Each reply is one of:

- `{ "status"?: number, "headers"?: { <name>: <value> }, "json": any }`: a JSON body (`status` defaults to 200), with those extra response headers (a gateway's `x-litellm-response-cost`, `x-litellm-model-name`).
- `{ "status"?: number, "headers"?: { <name>: <value> }, "sse": [{ "event"?: string, "data": any }] }`: a `text/event-stream` body; each entry becomes `event: <event>\ndata: <data>\n\n`, with `data` JSON-encoded unless it is a string (`"[DONE]"`).
- `{ "hang": true }`: accept the request and never answer (the client times out or aborts).
- `sse` with `"hang_after": true`: send the listed events, then keep the connection open without ending it (the client aborts or times out mid-stream).

Replies are complete and fixed; drivers must not rely on any default mock behaviour. Chat streams always end with a usage chunk (`choices: []`), as the API does when `stream_options.include_usage` is set; the SDKs request it on every host.

### Clients

Provider clients point at the mock (`OPENAI_BASE_URL` = `<mock>/v1`, Anthropic and Google Gen AI base URL = `<mock>`), use any API key, and have **retries disabled** (`maxRetries` / `max_retries` = 0; the Google Gen AI clients do not retry by default). The `google.vertex.*` calls use a Vertex AI client in express mode (`vertexai: true` with an API key and no project), so no Google Cloud credentials are needed. LangChain steps use a `ChatOpenAI` on the same mock, or a `ChatAnthropic` with `provider: "anthropic"`.

### `steps`

Run in order. Ops:

| `op`                         | Fields                                                                                                                                                                                                                                                 | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `interaction`                | `options`, `steps`, `expect_error`?                                                                                                                                                                                                                    | Run `steps` inside `aiInteraction(options)` / `ai_interaction(**options)`. Option keys: `user_id`, `anonymous_id`, `conversation_id`, `feature`, `intent`, `trace_id`, `input_method`, `prompt_text`, `trigger`, `account_id`, `on_behalf_of`, `trigger_source`, `task_name`, `parent_interaction_id`, `tool_breakdown`, `cookies` (a `Cookie` header string or a name-to-value map, passed as is), `identity_from_cookies`, `classify`, `surface`, `trigger_event_id`, `attachment_count`, `attachment_types`, `agent_version`, `variant`, `resume` (the `save_as` name of a paused snapshot, parsed back from its JSON string and passed as the `resume` option; or an inline snapshot object, passed as is, for hand-written snapshots). With `expect_error`, the interaction raises and the driver swallows the error. After the step the driver awaits the SDK's `flush()`, so classifications land before the next step.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `task`                       | `task_name`, `options`, `steps`, `expect_error`?                                                                                                                                                                                                       | Run `steps` inside `aiTask(task_name, options)` / `ai_task(task_name, **options)`. Option keys as for `interaction` minus `trigger`, `task_name` and the prompt keys; `parent_interaction_id` may be `null` (opt out of chaining). Becomes the current interaction, like `interaction`. The driver awaits `flush()` after it, as for `interaction`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `context`                    | `values`, `steps`                                                                                                                                                                                                                                      | Run `steps` inside `aiContext(values)` / `ai_context(**values)`. Keys: `user_id`, `anonymous_id`, `conversation_id`, `feature`, `surface`, `account_id`, `on_behalf_of`, `agent_version`, `variant`, `context`, `cookies`. A top-level `context` step (not nested in an `interaction` or `task`) is followed by the SDK's `flush()`, as for `interaction`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `call`                       | `api`, `params`, `provider`?, `response`?, `stream`?, `request_id`?, `error`?, `stream_error`?, `consume`?, `timeout_ms`?, `abort_after_ms`?, `wrap_twice`?, `call_options`?, `expect_error`?                                                                           | One call through the SDK's wrapped client. `params` is the request body as passed to the client. `api`: `openai.chat` (`chat.completions.create`), `openai.responses` (`responses.create`), `anthropic.messages` (`messages.create`), `anthropic.messages.stream` (the `messages.stream()` helper: iterate it, then read the final message), `google.generate` / `google.stream` (`models.generateContent` / `models.generateContentStream` of a Gemini API client; `params` are their parameters: `model`, `contents`, `config`), `google.vertex.generate` / `google.vertex.stream` (the same on a Vertex AI client), `bedrock.converse`, `bedrock.converse_stream` (see [Bedrock calls](#bedrock-calls)). `provider` (Anthropic and OpenAI APIs): the wrapper is created with that provider label, as for the Bedrock and Vertex Anthropic clients (`wrapAnthropic(client, { provider })` / `wrap_anthropic(client, provider=...)`, e.g. `aws.bedrock`, `gcp.vertex_ai`) or an OpenAI client pointed at a gateway (`wrapOpenAI(client, { provider })` / `wrap_openai(client, provider=...)`, e.g. `openrouter`, `litellm`); the request still goes to the mock. Streams (`params.stream: true`, `bedrock.converse_stream`, and the helper) are iterated to the end, or with `consume: "first_chunk"` the driver stops after the first chunk (`break`). `timeout_ms` sets the client request timeout; `abort_after_ms` aborts the request (AbortSignal / task cancellation) after that delay; an abort mid-stream (`params.stream: true`) may end the stream quietly (the Anthropic Node.js SDK does) or raise (a cancelled Python task): without `expect_error`, drivers swallow an abort or cancellation error raised while consuming such a stream. Other aborts raise as usual. `during: [steps]` (streams only): after the first chunk arrives, the driver runs these steps, then keeps consuming. `call_options` (`{ call_purpose?, fallback_used?, byok? }`): the wrapper is created with those options (`wrapOpenAI(client, { callPurpose, fallbackUsed, byok })` / `wrap_openai(client, call_purpose=..., fallback_used=..., byok=...)`, and the same for the other wrappers). `wrap_twice: true`: the call goes through the SDK's wrapper applied to an already wrapped client (`wrapOpenAI(wrapOpenAI(client))`), as when a library wraps the app's client again. With `expect_error`, the call raises and the driver swallows the error inside the interaction. |
| `raise`                      | `message`, `retry_error`?                                                                                                                                                                                                                              | Raise an application error (a plain `Error` / `Exception`) inside the current interaction. With `retry_error: { status }`, raise instead the retry wrapper a retry library throws when it gives up, its last attempt an error with that HTTP status (`status` / `status_code`), not chained to it: Node.js the AI SDK's `RetryError` (`lastError`), Python tenacity's `RetryError` (`last_attempt`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `set_intent` / `set_outcome` / `set_confidence` | `value`                                                                                                                                                                                                                                                | On the current interaction (`setConfidence` / `set_confidence` for `set_confidence`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `record_compaction` | `count`? | `recordCompaction(count)` / `record_compaction(count)` on the current interaction (default 1). |
| `end`                        | `response_text`?, `extra_properties`?, `status`?, `error_type`?, `pause_reason`?, `block_reason`?, `client_disconnected`?                                                                                                                                                                                                       | End the current interaction now, with that response text, extra (custom) properties, status (passed as is, also when it is not a valid status), error type, pause reason, block reason and `client_disconnected` (`clientDisconnected` in Node.js).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `shutdown` | | `await shutdown()` / `shutdown()`: ends every open interaction (the current one too) as `response_status: incomplete` with `end_reason: shutdown`, then flushes. The interaction's own end afterwards sends nothing. |
| `pause` | `reason`?, `response_text`?, `extra_properties`?, `save_as`? | `pause({ reason, responseText, extraProperties })` / `pause(reason=..., response_text=..., extra_properties=...)` on the current interaction. With `save_as`, the snapshot it returns is serialised to a JSON string and kept under that name, as a store would keep it; `drop_keys` (SDK-6798) first deletes those top-level keys from the saved snapshot (`["call_sequence"]` checks that a snapshot without it restarts `call_index` at 1). |
| `resume` | | `resume()` on the current interaction (in process). |
| `record_call`                | `provider`, `model`, `requested_model`?, `input_tokens`?, `output_tokens`?, `reasoning_tokens`?, `cached_input_tokens`?, `cache_write_tokens`?, `cache_write_1h_tokens`?, `service_tier`?, `server_tool_calls`? (a kind-to-count map, keys kept as is), `cost_usd`?, `call_count`?, `error_count`?, `agent_name`?, `response_id`?, `finish_reason`?, `error_type`?, `usage_known`?, `credits`?, `call_purpose`?, `fallback_used`?, `byok`?, `timing`?, `input_messages`? (GenAI messages), `output_text`?, `output_tool_calls`? (SDK-6798) | `recordCall` / `record_call` on the current interaction with those fields (camelCase in Node.js). `timing: { duration_ms, first_token_ms? }` is a call the integration timed: it ended now (`endedAt` / `ended_at`), started `duration_ms` earlier, and its first streamed output came `first_token_ms` after the start (`firstTokenAt` / `first_token_at`; epoch ms in Node.js and Python, `time.Time` in Go).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `record_tool_call`           | `count`?, `calls`?                                                                                                                                                                                                                                     | `recordToolCall` / `record_tool_call` on the current interaction. Each call may have `id`, `name`, `mcp_server`, `parent_tool`, `agent_name`, `error`, `error_type`, `duration_ms`, `args` or `result`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `record_tool_result`         | `id`, `result`                                                                                                                                                                                                                                         | `recordToolResult` / `record_tool_result`; result may have `error`, `error_type`, `duration_ms` or `result`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `track_action`               | `options`                                                                                                                                                                                                                                              | `trackAction` / `track_action` with `action_type`, `interaction_id`, `conversation_id`?, `user_id`?, `anonymous_id`?, `action_details`?, `account_id`?, `on_behalf_of`?, `surface`?, `agent_version`?, `variant`?. `interaction_id: "$last"` means the ID of the most recently started interaction or task in this scenario.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `track_score` | `options` | `trackScore` / `track_score` with `interaction_id`, `conversation_id`?, `evaluation_name`, `score_value`?, `score_label`?, `evaluator`, `sampled`?, `explanation`?, `trigger`?, `user_id`?, `anonymous_id`?, `feature`?, `surface`?, `account_id`?, `on_behalf_of`?, `agent_version`?, `variant`?. `"$last"` as `interaction_id` or `conversation_id` means those of the most recently started interaction or task. |
| `track_limit_reached` | `options` | `trackLimitReached` / `track_limit_reached` with `limit_type`, `feature`?, `interaction_id`?, `conversation_id`?, `user_id`?, `anonymous_id`?, `account_id`?, `on_behalf_of`?, `surface`?, `agent_version`?, `variant`?. |
| `register_price`             | `model`, `input_per_mtok`, `output_per_mtok`, `cached_input_per_mtok`?, `cache_write_per_mtok`?, `cache_write_1h_per_mtok`?, `provider`?, `tier_multipliers`? (tier to multiplier), `long_context`? (`{ threshold_tokens, input_per_mtok, output_per_mtok, cached_input_per_mtok?, cache_write_per_mtok?, cache_write_1h_per_mtok? }`, keys camelCased in Node.js), `server_tool_per_call`? (kind to USD, keys kept as is)                                                                                                               | Register one price.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `configure_prices`           | `prices` (`{ model: price }`)                                                                                                                                                                                                                          | `configure(prices=...)`: merged into the registered prices.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `clear_prices`               |                                                                                                                                                                                                                                                        | Empty the price table.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `langchain_tool`             | `name`, `tool_call_id`?, `fail`?, `inner`?                                                                                                                                                                                                             | Run a LangChain tool named `name` (no arguments; returns `"ok"`, or with `fail` raises a plain error) with one `RudderStackCallbackHandler()`. With `tool_call_id`, invoke it with a tool call `{ name, args: {}, id: tool_call_id, type: "tool_call" }`, so the handler gets that ID; without one, invoke it with `{}`. With `fail`, the driver swallows the error inside the interaction. With `inner` (`{ name, agent_name? }`), the tool first runs a nested no-argument tool `inner.name` with its own config (as a Deep Agents `task` runs a subagent), with `lc_agent_name: inner.agent_name` in the run metadata when given.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `langchain_invoke`           | `model`, `input`, `provider`?, `metadata`?, `tags`?, `handler`?, `ls_provider`?, `run_name`?                                                                                                                                                           | `ChatOpenAI(model).invoke(input)` (with `provider: "anthropic"`, `ChatAnthropic(model)`) with one `RudderStackCallbackHandler` (options from `handler`: `emit_prompt`, `trigger`, `agent_name`) and the given run `metadata` / `tags`. With `run_name`, the model is invoked inside a root `RunnableLambda` with that run name (as in a LangGraph graph), passing the config on. With `ls_provider`, the model reports that value as its LangSmith provider (`ls_provider` in the run metadata LangChain builds; a `ChatOpenAI` subclass overriding `getLsParams` / `_get_ls_params`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `langchain_stream`           | as `langchain_invoke`, plus `consume`?, `abort_after_ms`?                                                                                                                                                                                              | Same model and handler, streamed: `model.stream(input, config)` iterated to the end, or with `consume: "first_chunk"` stopped after the first chunk (`break`). With `abort_after_ms`, the run is aborted after that delay (Node.js: an `AbortSignal` in the config; Python: the task iterating `model.astream` is cancelled) and the driver swallows the abort.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `langchain_retrieve`         | as `langchain_invoke`, plus `model_calls`?                                                                                                                                                                                                             | A retriever, invoked with `input` and the handler config, that calls the same model `model_calls` times (default 1) with the retriever run's child callbacks (as multi-query retrievers do), then returns no documents.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `langchain_multi_prompt_run` | `model`, `prompts`, `ls_provider`?, `candidates`? | Drive one `RudderStackCallbackHandler()` directly with one model run over several prompts, as a batching integration reports it: `handleChatModelStart` / `on_chat_model_start` with one empty message list per prompt and metadata `{ ls_provider (default "openai"), ls_model_name: model }`, then `handleLLMEnd` / `on_llm_end` with one generation list per prompt, each `candidates` (default 1) chat generations whose `AIMessage` carries `usage_metadata` `{ input_tokens, output_tokens, total_tokens }` from that prompt (`total_tokens` defaults to `input_tokens + output_tokens`), plus `output_token_details: { reasoning }` when the prompt has `reasoning`. |
| `langchain_late_callbacks` | `model`, `metadata` | Drive one `RudderStackCallbackHandler()` directly: root chain run `root` starts (no parent, run metadata `metadata`); model run `model` (parent `root`, metadata `{ ls_provider: "openai", ls_model_name: model }`) starts and ends with one generation whose `AIMessage` carries `usage_metadata` `{ input_tokens: 10, output_tokens: 2, total_tokens: 12 }`; `root` ends. Then, late: model run `late-model` (parent `root`, usage 5 / 1), chain run `late-chain` (parent `root`) starts, model run `late-grandchild` (parent `late-chain`, usage 5 / 1), `late-chain` ends. |
| `openai_agents_run`          | `agents`, `input`, `api`?, `stream`?, `session_id`?, `tracking`?, `expect_error`?                                                                                                                                                                      | One OpenAI Agents SDK run through the integration (`trackedRun(runner, agent, input, options, tracking)` / `tracked_run(agent, input, tracking=..., **options)`; with `stream: true`, `trackedRunStreamed` / `tracked_run_streamed`, every event consumed). `agents` lists `{ name, model, tools?, hosted_tools?, handoffs?, agent_tools?, input_guardrail? }`; the first is the starting agent, and `handoffs` / `agent_tools` name agents later in the list. Each agent has instructions `"Conformance fixture agent."` and its `model` as a string, resolved by an `OpenAIProvider` on a client pointed at the mock: Responses API, or Chat Completions with `api: "chat"`. `tools` are function tools without parameters returning `{"tool":"<name>","ok":true}` (JSON); a name starting with `fail_` raises instead, and one starting with `raise_` raises with the SDK's tool error handling off (Node.js `errorFunction: null`, Python `failure_error_function=None`), so the error ends the run. `hosted_tools: ["web_search"]` adds the hosted web search tool. `agent_tools` adds each named agent as a tool (`asTool({ toolName: name })` / `as_tool(name, ...)`). `input_guardrail: "trip"` adds an input guardrail that runs before the model (not in parallel) and trips. `session_id` passes an in-memory session with that ID (`MemorySession` / `SQLiteSession`). `tracking` holds interaction option keys as for `interaction`, plus `provider`. Agents SDK tracing is enabled with no exporter. With `expect_error`, the run raises and the driver swallows the error.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `claude_messages`            | `prompt`, `options`?, `tracking`?, `frames`                                                                                                                                                                                                            | The Claude Agent SDK integration (`trackedQuery(params, tracking)` / `tracked_query(prompt=..., options=..., **tracking)`) over a scripted transport that emits `frames` (raw `stream-json` messages as the `claude` CLI prints them: `system`, `assistant`, `user`, `stream_event`, `result`) instead of starting the CLI. `prompt` is a string, or `null` for streaming input: the prompt is then an async iterable the driver controls, and a frame `{ "type": "prompt", "text": "..." }` means the app's iterable yields one user message with that text at that point (the transport reads it before emitting the next frame); prompt frames are never emitted as messages. `options` are query options: `resume` (a session id), `continue` (`continue_conversation`), `fork_session`. `tracking` holds interaction option keys as for `interaction` plus `usage_baseline` (`{ "modelUsage": {...}, "total_cost_usd": n }`, the CLI's result shape). Every message is consumed. Inside an `interaction` it reports into it.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |

### Bedrock calls

`bedrock.converse` and `bedrock.converse_stream` run against an in-memory fake Bedrock Runtime client (no mock server), wrapped with `wrapBedrock` / `wrap_bedrock`. The fake answers from the step:

- `params`: the Converse request (`modelId`, `messages`, `toolConfig`, ...), with the same field names in both SDKs. Node.js sends it as `client.send(new ConverseCommand(params))` / `new ConverseStreamCommand(params)` (the fake receives the real command objects); Python calls `client.converse(**params)` / `client.converse_stream(**params)`.
- `response` (`bedrock.converse`): the Converse output body, returned as is.
- `stream` (`bedrock.converse_stream`): the event objects the response's `stream` yields, in order (`messageStart`, `contentBlockStart`, `contentBlockDelta`, `contentBlockStop`, `messageStop`, `metadata`), each as the SDKs yield it (`{ "contentBlockDelta": { "contentBlockIndex": 0, "delta": { "text": "..." } } }`).
- `request_id`: the AWS request ID on the response: Node.js `$metadata.requestId`, Python `ResponseMetadata.RequestId`. Without it the response has none.
- `error`: `{ "code", "status", "message" }`: the call raises instead of answering. Node.js: `new <code>({ message, $metadata: { httpStatusCode: status } })` with the SDK's exception class of that name (`ThrottlingException`, `ValidationException`, ...). Python: `botocore.exceptions.ClientError({"Error": {"Code": code, "Message": message}, "ResponseMetadata": {"HTTPStatusCode": status}}, "Converse")` (`"ConverseStream"` for the stream API).
- `stream_error`: `{ "code", "message" }`: raised while iterating, after the listed `stream` events, as the SDKs raise modeled stream exceptions. Node.js: `new <code>({ message, $metadata: {} })` thrown from the async iterator; Python: `botocore.exceptions.EventStreamError({"Error": {"Code": code, "Message": message}}, "ConverseStream")` raised from the iterator.

## `expected` and normalisation

`expected` lists every track call the scenario must produce, in emission order. Before comparing, normalise each emitted message to:

```json
{ "event": "...", "userId"?: "...", "anonymousId"?: "...", "properties": {}, "context": {} }
```

- Keep only `event`, `userId`, `anonymousId` (omit when unset or null), `properties` and `context`. Drop every other envelope field (`messageId`, `timestamp`, `originalTimestamp`, `sentAt`, `type`, `integrations`, ...).
- `context`: drop `library`; in `context.wrapperLibrary` drop the top-level `name` and `version` (each SDK sends its own) and keep `specVersion` and `integration`; a nested outer `wrapperLibrary` is kept as is.
- IDs minted by the SDK are UUID v4 strings. An `interaction_id` or `parent_interaction_id` that is a UUID v4 becomes `$int1`, `$int2`, ... (one shared map; within an event `interaction_id` is mapped first) and a `conversation_id` that is one becomes `$conv1`, ..., numbered in order of first appearance within the scenario. Other (caller-supplied) IDs are compared literally.
- `call_index` (SDK-6798): unless the scenario sets `"per_call_content": true`, delete `call_index` from every `ai_llm_response_received` before comparing, so scenarios from before it need not list it. Scenarios named `per_call_content_*` set it and list `call_index`, `input_messages`, `input_truncated`, `output_text` and `output_tool_calls` (see [docs/events.md](../../docs/events.md#ai_llm_response_received)).
- `output_tool_calls` `id` (SDK-7547): mock providers mint random tool-call IDs, so unless the scenario sets `"exact_tool_call_ids": true`, a non-empty string `id` in an `output_tool_calls` entry of `ai_llm_response_received` becomes `"<id>"`. Present vs absent still matters.
- `latency_ms`, `time_to_first_token_ms`, `tool_duration_ms` `classifier_duration_ms` and `total_paused_ms`, when present with a number >= 0, become `"<number>"`; so do `duration_ms` and `max_duration_ms` in each `tool_breakdown` entry. Present vs absent still matters. With scenario `exact_call_timing: true`, the LLM event keeps numeric latency and TTFT so synthetic `record_call.timing` durations are compared exactly. Interaction durations are still normalised.

Then compare:

- Objects by key set and values; key order is ignored. A missing or extra key is a difference.
- Arrays by length and position.
- Numbers by value with a relative tolerance of 1e-9 (`0` equals `0.0`); with `"exact_numbers": true` on the scenario, numbers must be exactly equal.
- Everything else strictly.

Each emitted event must also validate against `spec/ai-events-v0.4.schema.json` (the drivers' usual schema check); a declared tool event (a name not starting with `ai_`, carrying `tool_status`) against `$defs/declared_tool_event`.

## Per-call content rules (SDK-6798)

`ai_llm_response_received` content (`input_messages`, `input_truncated`, `output_text`, `output_tool_calls`) is built in this order. Every SDK must reproduce the `per_call_content_*` scenarios and the tracing `per_call_content_*` cases from these rules alone.

1. **Gate.** Only with `emit_llm_calls` and `capture_content` both on (the interaction's own `capture_content` wins) and the interaction not ended or untracked: content is not built, and the `redact` hook not run, otherwise. Only `call_index` is sent without it. Streamed text is buffered only up to the 32,000 code-point cap.
2. **`call_index`.** 1 plus the sum of `call_count` of every call reported earlier in the interaction (default `call_count` 1), across pauses; a pause snapshot carries it as `call_sequence` (written with `emit_llm_calls` when above 0; absent means a restored run restarts at 1). A report merged into an earlier report of the same call (wrapper and span twin) keeps the first report's index, and a twin with a larger `call_count` adds the difference to the counter. A call folded past `limits.max_calls_per_interaction` keeps the index of the first call it stands for and sends no content. A pending call in a pause snapshot carries its own `call_index` (written with `emit_llm_calls`), so it sends it after restoration.
3. **Part shapes.** Modality is `image`, `audio` or `video` from the media type (`image/png`), else `document` (PDFs, text and any other file); the GenAI semconv names no document modality, so this is the SDK convention. Parts: `text`, `reasoning`, `tool_call`, `tool_call_response`, `uri` (`modality`, `uri`, `mime_type`?), `blob` (`modality`, `mime_type`?, never bytes) and `file` (`modality`, `mime_type`?, `file_id`: a file the provider holds by ID, e.g. an OpenAI `file_id` or an Anthropic `source.type: "file"`). Audio formats map to `audio/<format>` (`mp3` is `audio/mpeg`). An Anthropic `text` source is a `text` part, a `content` source maps its blocks. A part kind with no mapping is `{ "type": <provider type name> }`. A tool result's content blocks are mapped with the same rules: text only is one string, otherwise the list of parts; a single Bedrock `json` block is its value.
4. **Binary content sanitization.** With spans on and off, capture uses the app's own serializer (`toJSON` in Node, python-mode `model_dump` in Python, `MarshalJSON` / `MarshalText` with `encoding/json` precedence in Go) before content projection. Raw bytes in its result are stripped; serializer text, including base64, is sent as is under the existing masking and capture controls. A failing serializer becomes JSON `null` without walking its fields. See the serializer-capture fixture below for report lifetime and counter semantics. Before anything else, values are copied to plain JSON: a value that refers back to an object on its own path (a cycle) or sits deeper than 64 levels (counted from the messages or tool-calls list) is left out (its key or array element is dropped), a big integer becomes its decimal string, a date its ISO string, and functions, symbols and undefined are left out; if building a content field still fails, only that field is left out and the call is still sent. After mapping, every message part and tool argument goes through one sanitiser, whatever produced it: (a) a byte array is deleted from its object or array (native byte buffers, an object whose keys are all decimal integers with values 0 to 255, e.g. a JSON-serialised byte array, and `{ "type": "Buffer", "data": [0..255, ...] }`); (b) a string starting with a `data:` URI (`data:[<media type>][;params],`, any case) becomes `data:<media type>` (the payload is cut); (c) an object with a `mime_type`, `mimeType`, `media_type`, `mediaType` or `source_type` key, or whose `type` is `image`, `audio`, `video`, `document`, `file`, `media`, `blob`, `image-data`, `file-data`, `input_audio`, `input_image` or `input_file`, loses its `data`, `bytes`, `base64` and `b64_json` keys. Objects without those markers keep a `data` key. A `uri` part whose `uri` is a `data:` URI becomes a `blob` part (its `mime_type`, else the URI's media type), and a `blob` part loses its `content`.
5. **Per-string cap.** Every string longer than 32,000 code points (`MAX_MASKED_CODE_POINTS`) is cut to its first 32,000 code points, and `input_truncated` is true. This runs before masking.
6. **Masking.** Every string in messages and tool arguments goes through the same masking as `prompt_text` (built-ins, then the `redact` hook). If the hook fails or withholds one string, the whole field is left out (`input_messages` together with `input_truncated`, or `output_tool_calls`); `output_text` is left out on its own.
7. **Tool arguments.** A JSON-string `arguments` is parsed to its JSON value; a string that is not valid JSON (a cut-off stream) stays a string. Calls without a name are skipped. A call's `id` (SDK-7547) is kept when it is a non-empty string and left out otherwise; it is capped and masked like the arguments and, when kept, counts as one value of the capture budget, after `name` and before `arguments`.
8. **Event size.** After the SDK's other properties are added (sampling stamp included), the measure is the compact JSON (`JSON.stringify`, no spaces, key order as emitted) of the event `properties`, in UTF-8 bytes, against the 30,000-byte cap. If over, in this order, stopping as soon as it fits:
   1. While `properties` without `input_messages` and `input_truncated` is still over the cap, delete `output_text`, then `output_tool_calls`. If the event now fits, stop (`input_truncated` unchanged).
   2. Set `input_truncated` to true. `over` is bytes over the cap.
   3. Drop messages: starting right after the leading run of `system` messages, delete the oldest message, subtract its compact JSON bytes + 1 (the comma) from `over`, and repeat while `over` > 0 and more than one message remains after that run. The last message always stays (when every message is `system`, none is dropped).
   4. Shorten: while `over` > 0, pick the string to cut among the string values found under any `content`, `response` or `arguments` key (at any depth) of the remaining messages. Strings of messages with a role other than `system` are chosen first; strings of `system` messages only when no other string has a character left. The longest (in code points) wins; on a tie the first in message order, then in document order. Remove code points from its end one at a time, subtracting each one's UTF-8 bytes inside a compact JSON string (a character JSON escapes counts its escape), until `over` <= 0 or the string is empty. Repeat with the next pick.
   5. If every candidate is empty and `over` is still > 0, delete `input_messages` and `input_truncated`.
   6. If the event is still over, delete `output_text`, `output_tool_calls`, `response_text`, `prompt_text` in that order until it fits, then `action_details.feedback_text`, then `tool_breakdown` and `usage_breakdown` entries from the end.
   An event that fits keeps all content and sets `input_truncated` only from rule 4.

## Rules the expected events encode

- No `spec_version` property: every event carries `context.wrapperLibrary.specVersion: "0.4.0"` on the SDK's own level.
- Minted `interaction_id` and fallback `conversation_id` values are UUID v4; the SDK never invents an `anonymousId` when a `userId` is set (`ai_system` only when there is no identity).
- Every `usage_breakdown` entry has `total_tokens` (input + output).
- `reasoning_tokens` (per call and per `usage_breakdown` entry) and `total_reasoning_tokens` are provider-reported reasoning tokens, a subset of output tokens (never added to them again, never more than them when the call's output tokens are above 0; a call with no output total, or 0, keeps its reported reasoning count). A reported `0` is sent; a provider or call that reports no count (Bedrock, an Anthropic response without `output_tokens_details`, a failed call) has no field, never an estimate or `0`. Anthropic: `usage.output_tokens_details.thinking_tokens` (Messages API extended thinking; already inside `output_tokens`, the last streamed value wins); Claude Agent SDK: `modelUsage[model].thinkingTokens` (already inside `outputTokens`; a turn delta like the other counters, split over a model's agents in proportion to their output tokens; absent on CLI versions that do not record it, and then no field), and an entry or answer has one when at least one of its calls reports a count (the sum of those).
- Google Gen AI: input = `promptTokenCount` (which includes `cachedContentTokenCount`) + `toolUsePromptTokenCount`; output = `candidatesTokenCount` + `thoughtsTokenCount`, and `thoughtsTokenCount` is also `reasoning_tokens`; so input + output = `totalTokenCount`. `cachedContentTokenCount` is `cached_input_tokens`. Streamed `usageMetadata` is a running total: the last value wins, never a sum. Tool calls come from the `functionCall` parts (Gemini reports `STOP` for them too). `finish_reason` is normalised as for Bedrock: `STOP` is `stop` (`tool_calls` when a part calls a function), `MAX_TOKENS` is `length`, the safety, recitation, blocklist, prohibited-content and SPII reasons are `content_filter`, and so is a blocked prompt (`promptFeedback.blockReason`, a success with no candidates); other values pass through. Provider `gcp.gemini` (Gemini API) or `gcp.vertex_ai` (Vertex AI), the OpenTelemetry `gen_ai.provider.name` values every integration sends, priced separately (see Prices).

- The last model call decides the status: a failed final call gives `response_status: error` (or `timeout` / `cancelled`) and its `error_type`, even after earlier successes; a successful retry is a success. An error raised out of the interaction sets the status from that error.
- The held `ai_user_prompt_created` is sent when the first model call starts: an intent set before that is on it, one set during or after the first call only on `ai_response_received`.
- Empty strings for `user_id`, `anonymous_id`, `conversation_id` and `feature` (interaction and `track_action` options) are absent: the context's value applies.
- `primary_model` / `primary_provider`: the last successful call; when no call succeeded (an error, timeout or cancelled answer), the last attempted call.
- A stream closed before it completed (`break`, abort) is a cancelled call: `error_type: cancelled`, tokens seen so far, no `cost_usd`; the answer is `cancelled` when it was the last call.
- Cost precedence: a cost the provider, gateway or framework reported wins (OpenRouter and the LiteLLM proxy's `usage.cost`, else the LiteLLM proxy's `x-litellm-response-cost` header; a number, or a decimal string such as `"1.5e-05"`; null, blank or negative is no cost), then a registered price, then a default price (the default table, list prices that only match their own provider and its same-service label), otherwise no cost. With `prefer_registered_prices: true`, a registered price replaces a reported cost when the call's token usage is known (some tokens counted); a default price never does. Every `cost_usd`, `total_cost_usd` and `classifier_cost_usd` is sent with `cost_source`, `total_cost_source` or `classifier_cost_source`: `reported`, `registered` or `default`. A sum takes the least certain source among the calls it adds up (`default`, then `registered`, then `reported`).
- No cost the SDK does not know: failed and cancelled calls carry no `cost_usd` and add nothing to totals unless a framework reported a cost; a priced `0` is sent. `total_cost_usd` (and an entry's `cost_usd`) is the sum of the priced calls, sent only when at least one call is priced and every successful call is; with `prefer_registered_prices: true`, a registered price replaces the reported cost of a failed call whose usage is known.
- A failed Responses API response keeps its usage; its per-call event has `finish_reason: failed` and `error_type: api_error`.
- `finish_reason` uses Chat Completions' terms on both OpenAI APIs: a completed Responses API output with only tool calls (no message) is `tool_calls`; `incomplete` with `max_output_tokens` is `length` (other reasons as sent, e.g. `content_filter`); a refusal (Chat `message.refusal`, a Responses `refusal` content part) is `refusal`; a streamed Chat refusal keeps the wire's `finish_reason`.
- A completed call is a success whatever its `finish_reason`: a refusal, a content filter, or output cut off at `length` (structured or not) is billed and returned, so it is visible through `finish_reason`, not through `response_status`. Only an exception the app gets fails the answer: the OpenAI parse helpers throwing `LengthFinishReasonError` / `ContentFilterFinishReasonError` give `response_status: error` with `error_type` `length` / `content_filter`, and the call keeps its usage and price.
- A non-streamed Responses API request with `background: true` is only queued: it passes through untracked (no call, and no interaction of its own).
- Streamed chat requests carry `stream_options.include_usage` on every host; a request the host rejects with HTTP 400 or 422 that names the parameter or carries no error code is sent once more as the app wrote it, and only that request is recorded. A coded rejection (a content filter, a prompt too long) is never resent.
- An error is mapped through retry and framework wrappers to the error that caused it (`lastError` / `cause`; Python: tenacity `last_attempt`, `__cause__`, then the implicit `__context__`).
- A call seen by two wrappers (a client wrapped twice) is recorded once: a failed call by the first wrapper that sees the error, and a repeated response adds no tool calls.
- LangChain: a model run's usage is the sum over its prompts (the first generation of each); chunk usage adds up, as LangChain merges chunks; a cancelled or aborted model run keeps the usage streamed so far (unpriced). A retriever run attaches like a chain run: a root retriever run owns its answer. A tool run inside another tool run (a Deep Agents subagent inside `task`) has that enclosing tool as `parent_tool` in `tool_breakdown`, unless run metadata `parent_tool` names one. A Gemini model's (provider `gcp.gemini` / `gcp.vertex_ai`) own finish reasons map as for Google Gen AI (`STOP` `stop`, `MAX_TOKENS` `length`, the safety and other blocked reasons `content_filter`), read from `response_metadata.finish_reason`, else the generation info's `finish_reason` / `finishReason`.
- `tool_call_count` counts every tool the model invoked, including Anthropic `server_tool_use` / `mcp_tool_use` and Responses API `*_call` items.
- Gateways and routers (shared table: `spec/fixtures/providers-v0.1.json`): a call through `openrouter`, `litellm` or `gateway` whose model has a vendor prefix (`openai/gpt-4o`) is reported under that vendor (`openai`), with the full name in `model`. The served model is the response's `model`, or the LiteLLM proxy's `x-litellm-model-name` header when present (its body `model` is the alias the app asked for). `requested_model` is the request's model, sent on `ai_llm_response_received` and `usage_breakdown` entries only when the served model differs from it beyond a vendor prefix or version suffix (`gpt-4o` served as `openai/gpt-4o-2024-08-06` sends none). Bedrock's `[region.]anthropic.` prefix and `-v<n>:<n>` suffix, and Vertex's `@<date>` (read as `-<date>`), are the same model as Anthropic's ID (`us.anthropic.claude-haiku-4-5-20251001-v1:0` or `claude-haiku-4-5@20251001` served as `claude-haiku-4-5-20251001` sends none). A streamed chat completion's final usage chunk may carry one choice with an empty delta that repeats `finish_reason` (OpenRouter): it is the same call's finish, not another one.
- Prices: a registered name prices a model with exactly that name, or that name followed by a version suffix (dates `-YYYY-MM-DD` / `-YYYYMMDD`, `-NNN` / `-NNNN`, `-v<n>[.<n>]`, `:<tag>`, `@<version>`, `-latest`, in any sequence), never another model of the family (`gpt-4o` does not price `gpt-4o-mini`). A model with a vendor prefix also matches by the name after its last `/` (`openai/gpt-4o-2024-08-06` as `gpt-4o`; the full name wins a tie). A provider-specific price matches only its provider and the labels naming the same service: `gcp.gemini` and its alias `google` (the Gemini API), `gcp.vertex_ai` and its alias `google.vertex` (Vertex AI), so a price registered under an alias prices the calls; the Gemini API and Vertex AI never share prices. The longest matching name wins, then a price for the call's own provider, then one for a same-service label, then a generic one; `configure(prices)` merges. The default table is matched by the same rules but searched only when no registered price matches, so a registered price wins whatever the name lengths; its entries all name a provider and match no other (an `openai` default price does not price the same model name from `groq`). Costs are rounded half-up to 8 decimals. `cache_write_1h_per_mtok` prices Anthropic 1-hour cache writes (`cache_creation.ephemeral_1h_input_tokens`), defaulting to `cache_write_per_mtok`.
- Cloud model IDs: for provider `aws.bedrock` the model is matched as sent, then without a leading inference-profile prefix (`us.`, `us-gov.`, `eu.`, `apac.`, `jp.`, `au.`, `in.`, `global.`), then without its vendor prefix (up to the first `.`: `anthropic.`, `amazon.`, ...); the longest registered name wins, then a provider-specific price, then the earlier (more literal) form. No other provider has prefixes stripped. Vertex `claude-...@<revision>` matches through the `@<version>` suffix. For provider `azure.ai.openai` a deployment name in `azure_deployment_models` is priced as its base model; events keep the deployment name; nothing is inferred without a mapping.
- Bedrock Converse: `input_tokens` = `inputTokens + cacheReadInputTokens + cacheWriteInputTokens` (AWS `inputTokens` excludes the cache), `cached_input_tokens` = `cacheReadInputTokens`, cache writes priced at `cache_write_per_mtok`; streams take usage only from the `metadata` event. `finish_reason` from `stopReason`: `end_turn` / `stop_sequence` → `stop`, `tool_use` → `tool_calls`, `max_tokens` → `length`, `guardrail_intervened` / `content_filtered` → `content_filter`, anything else as sent. `response_id` is the AWS request ID, `model` the request `modelId`. A stream that ends without `messageStop` is a failed `api_error` call. A failed stream call (an exception while iterating, or no `messageStop`) keeps the `response_id` and counts the tools seen so far; it ends an interaction the wrapper opened itself, never one the app opened. Error types: a name or code containing `throttling` is `rate_limit`, `accessdenied` `auth_error`, `validationexception` `invalid_request` (case-insensitive), otherwise the HTTP status decides as for other providers.
- LangChain outside an interaction: the handler opens a `user`-triggered interaction (prompt event included) with identity from run metadata; `agent_name` from `agent_name` / `lc_agent_name` metadata or an `agent:<name>` tag.
- Claude Agent SDK `modelUsage` rows whose model has no assistant message and ran no subagent (a subagent tool result's `resolvedModel`) in a tracked stream are internal CLI bookkeeping calls: they do not contribute to `llm_call_count`, tokens, cost or `usage_breakdown`. The primary model's row is always kept. A turn with a subagent whose model is unknown, and standalone result mapping (no message stream), keep every reported row.
- Background fields (`account_id`, `on_behalf_of`, `trigger_source`, `task_name`, `parent_interaction_id`) are on every event of an interaction when set (`ai_user_action`: `account_id`, `on_behalf_of`), never null or empty, and SDK-owned: extra properties with those names are ignored. `account_id` / `on_behalf_of` fall back to the context.
- `aiTask`: `trigger: system`, no prompt event, never the enclosing `userId` / `anonymousId`. Without `parent_interaction_id` it chains to the current interaction (and takes its `conversation_id`); an explicit one wins (no conversation inherited); `null` opts out. `trigger_source` defaults to `agent` whenever there is a parent. Otherwise `conversation_id` is minted (the context's is not used).
- Pauses (Since v0.4): `end(status: paused)` is equivalent to `pause()`. `pause()` sends `ai_response_received` with `response_status: paused`, `pause_reason` (default `other`) and the totals of the calls since the start or the last resume only; the next segment starts from zero. A model or tool call recorded while paused resumes the interaction. Pausing a paused interaction, or one that ended, sends nothing. `aiInteraction` / `aiTask` leave an interaction paused when their body returns (an error still ends it); `end()` while paused ends it. The final answer of an interaction that paused adds `pause_count` and `total_paused_ms`; paused answers have neither. A `resume` snapshot continues the same interaction: its IDs, identity and background fields win over the options, and no prompt event or `ai_task_started` is sent. Response-ID deduplication survives pauses and JSON restoration: snapshots retain bounded `seen_response_ids` provider/ID pairs. Pause flushes adapter finalization before producing its snapshot, marks itself paused before callbacks emit events, and ignores reentrant ends during that transition. Normal bound-stream completion and stale TTL/shutdown selections leave a paused interaction resumable. Reentrant pauses never wait on their own callbacks. Writes accepted after segment capture remain pending for the next segment; snapshots carry `pending_calls` and `pending_tools` across JSON restoration without replaying call events (see `pause-pending-usage-v0.1.json`).
- `ai_task_started` (`emit_task_started`): one per `aiTask` run, sent when it starts with the run's IDs and background fields (no `trigger`), tagged `manual` before any call; never on a resume.
- `tool_breakdown` (opt-in) is one entry per agent/MCP server/tool/parent combination, built from the same de-duplicated calls as `tool_call_count`, so the `call_count`s sum to it. Flat `mcp__server__tool` names split into `mcp_server` and `tool_name`; unnamed calls are `unknown`.
- `error_count` counts known failures. `error_types` uses only `rate_limit`, `timeout`, `cancelled`, `denied`, `auth_error`, `invalid_request`, `connection_error` and `api_error`; unknown categories become `api_error`, never raw messages.
- `duration_ms` sums measured durations even with partial coverage; `measured_count` is that coverage and `max_duration_ms` the maximum. Nested durations with `parent_tool` are inclusive.
- Entries sort by `agent_name`, `mcp_server`, `tool_name`, `parent_tool` (absent sorts as empty), in UTF-16 code-unit order. An explicit `mcp_server` wins over the one in an `mcp__server__tool` name; `error_type` only categorises a call that failed (`error: true`). A tool span without a provider ID completes an earlier call of the same tool and MCP server whose agent and parent tool match or are unknown on either side.
- Claude Agent SDK attribution: a subagent's messages (`parent_tool_use_id` set) take the `subagent_type` input of the `Task` / `Agent` call that launched them (else the message's own `subagent_type`, which the Python SDK does not expose); main-loop messages have no `agent_name`. Their tools carry that `agent_name` and `parent_tool`, the launching call's tool name when it was seen. A finished subagent's last call (its answer) is not streamed: when the launching call's tool result (`tool_use_result`) carries `usage`, that call counts as one more call of the subagent on its `resolvedModel` (unless its input side equals the subagent's last streamed message, the same call). Each model's turn totals are split over its (agent, loop) groups: as observed when they add up; else the main loop keeps `result.usage` (exact) and the other groups share the rest, when none of it goes negative; else each token kind in proportion to what was observed (largest remainders); the model's cost is split by Claude price ratios (input 1, cache read 0.1, cache write 1.25, output 5), the last group (the main loop when present) taking the rest, so entries always add up to `modelUsage`. A query that neither resumes nor continues a session never treats its first result as cumulative.
- OpenAI Agents SDK: one run is one interaction (it joins an active one). Every model response is one call attributed to the agent that made it (`agent_name`), with the agent's configured model name; a nested run of an agent used as a tool reports the model name from its trace span. `finish_reason` is `stop` for a completed response; a response cut off at the output-token limit (Responses `status: incomplete` with `incomplete_details.reason: max_output_tokens`, Chat Completions `finish_reason: length`) is `length`, never the raw `incomplete` status, and keeps its usage even though the Agents SDK raises on the Responses case; the run is then `response_status: incomplete` with `error_type: length`, as for other providers (Chat `content_filter` is kept as sent). Model-requested tools (function, hosted, handoffs as `transfer_to_<agent>`) are tool calls; a local function tool's execution adds its outcome (the Agents SDK's "An error occurred while running the tool." output is a failure) and duration. A guardrail tripwire is `response_status: error` with `error_type: guardrail_trip`. A provider error fails the call in flight and the run; calls before it keep their usage. The session ID is the `conversation_id` unless one is given.
- Bedrock: a call's tool outcome comes from the `toolResult` block a later request in the same interaction sends back (`status: "error"` is a failure).
- Identity from cookies (RudderStack JavaScript SDK v3): `rl_anonymous_id` → `anonymousId`, `rl_user_id` → `userId` (fallback only: not when any explicit or context `user_id` or `anonymous_id` is set), the `rl_session` object's `id` → `context.sessionId` (a number; `sessionStart` is never sent; none when its numeric `expiresAt` is in the past). Explicit interaction options > `aiContext` values > cookies. Unreadable cookies are skipped. `identity_from_cookies: false` (global, or per interaction, which wins) ignores cookies, also for a `track_action` inside that interaction. `aiTask` never reads cookies.
- Opt-in text (`prompt_text`, `response_text`, `action_details.feedback_text`) is masked by the built-in patterns by default, exactly as `spec/fixtures/redaction-v0.1.json` specifies (`[email]`, `[phone]`, `[card]`, `[ip]`, `[secret]`, `[ssn]`, `[iban]`); text over 32000 code points is withheld (not sent). `redact: false` sends it unmasked.
- `ai_user_action`: `action_details` is omitted when nothing is left in it (for example only a `feedback_text` that capture is off for).
- Declared tool events: one track event per tool call of a tool with a rule, named by the rule, at most once per call (the same de-duplicated calls as `tool_call_count`). It is sent as soon as the call is settled (its outcome, or an output without an outcome, is seen: an Anthropic `tool_result`, an OpenAI `role: tool` message or Responses `*_call_output` item in a later request of the interaction, a LangChain tool end/error), otherwise when the interaction ends, just before `ai_response_received`. Properties: the rule's `properties()` output first, then the interaction's IDs and background fields, `trigger`, `agent_name` (when the call has one), `tool_name`, `tool_call_id` (the provider's ID; absent for calls without one, such as a LangChain tool run without a tool call), `tool_status` (`success` / `error` from the outcome, else `unknown`) and `tool_duration_ms` (measured only, rounded; never `0` with `unknown`). SDK-owned names in `properties()` output are dropped. `when()` false or raising sends nothing; `properties()` raising sends the event without custom properties, and so does `properties()` output that takes the event's properties over the 30,000-byte budget (serialized JSON, UTF-8), which otherwise applies to every event, `mcp_*` included: over it, captured text goes first (`response_text`, `prompt_text`, an elicitation's `requested_fields`, `action_details.feedback_text`), then `tool_breakdown` and `usage_breakdown` entries from the end. Arguments and results are never sent otherwise.
- Intent classification (`classifier` configured): each interaction that ends with `response_status: success` and has classification on sends one `ai_interaction_classified`. On by default only for interactions the app opens itself (`aiInteraction` / `startInteraction`) with `trigger: user`; off for `aiTask` unless the task option `classify: true`, and off for interactions an integration opens on its own (a call outside any interaction, a LangChain handler run, a Claude query turn) unless that integration is given `classify: true`; the interaction option `classify: false` opts out. It is sent after its `ai_response_received`, never before and never blocking it. Properties: the interaction's IDs and background fields, `trigger`, `intent` (the classifier's value when it is one of `intents`, any non-empty string when no `intents` are configured, else `other`), `outcome` (one of `outcomes`, default `resolved`, `partial`, `unresolved`, `unclear`; else `unclear`), `intent_summary` (from `classify` whenever it returns one; from a model client only with `intent_summary: true`; masked like other text, then whitespace collapsed, cut to the first sentence, at most 25 words and 280 characters (code points), and withheld when it still matches a pattern or masking fails), `classifier` (`custom` for `classify`, `model` for a model client), `classifier_model` (model only), `classifier_duration_ms`, `classifier_cost_usd` (model only, when priced; never added to `total_cost_usd`) with `classifier_cost_source`. A raising or timed-out classifier, or an unparseable reply, sends nothing.

## MCP rules

The fixture steps cannot drive an MCP server, so these rules are written here and each SDK's own MCP tests cover them.

- `call_index` counts the reported `mcp_tool_called` events of a scope (the MCP session, whether or not its ID is sent as `mcp_session_id`, else a caller-sent `interaction_id`) from 0, with no gaps. On 2026-07-28 a `tools/call` answered with `resultType: "input_required"` sends no `mcp_tool_called`; it takes the scope's next position, and the retry that carries `inputResponses` for one of its elicitations keeps that position (`call_index` and `ms_since_previous_call`) instead of taking a new one, and has no `retry_count`. A call, then an elicited call: `call_index` 0, then 1 (never 2). A retry whose `input_required` leg this process does not know (expired or answered elsewhere) is counted as a new call.
- `mcp_session_id` (`mcp-session-id-v0.1.json`): the session ID the server transport issued, as is; else a client-sent `Mcp-Session-Id` header only when it is a UUID or 32 hex digits, not all zeros. A header that fails is never sent, but still scopes `call_index` and other in-process session state. Which IDs count as issued depends on the transport, so each SDK's MCP tests cover that per transport, including the non-UUID IDs that go-sdk and mcp-go issue.
- `mcp_session_id` with no session (`mcp-derived-session-v0.1.json`): each case runs its steps in order against fresh per-process state, with the step's `at_ms` as the clock. `@label` stands for a UUID the SDK mints: the same label within a case is the same UUID. Which client name, identity and `_meta` a real request yields is covered by each SDK's MCP tests.
- `argument_keys` (`mcp_tool_called`, `mcp_event_subscription_changed`), `client_capabilities` and `requested_fields` (`mcp-requested-fields-v0.1.json`) are sorted by Unicode code point (UTF-8 byte order; `B`, `a`, `b`, `\uFF5E`, `\u{1F600}`), not the client's order, then capped at 100 names. JavaScript's default `sort` compares UTF-16 code units and puts `\u{1F600}` before `\uFF5E`.
- `mcp_event_delivered`: a delivery without a `subscription_id` or an `event_id` (absent, not a string, or empty after trimming) sends nothing and logs one warning per process; the app's sender still runs and its result or error is returned unchanged. It is never sent with `unknown` for either ID. `mcp_event_subscription_changed` likewise sends nothing without a `subscription_id` or `event_name`.

# Cookie fixture format (`cookies-v3.json`)

Generated by `scripts/generate-cookies-fixture.mjs` with `@rudderstack/analytics-js-cookies`; both SDKs must reproduce it exactly.

- `values[]`: `{ name, description, raw, decoded }`. `raw` is a cookie value as it appears in a `Cookie` header. Decoding: URL-decode it (`decodeURIComponent`; invalid percent-encoding or invalid UTF-8 → unreadable, and `+` stays `+`); an empty result is unreadable; with the `RS_ENC_v3_` prefix, base64-decode the rest (Node's `Buffer` rules: missing padding is fine) to UTF-8; then `JSON.parse`. Any failure gives `null`.
- `identities[]`: `{ name, description, cookies, expected }`. `cookies` is a header string or a name-to-value map. A header splits on `;`; each segment splits on its first `=`, name and value trimmed; segments without `=` or with an empty name are skipped; a repeated name keeps the last value. Map values are decoded the same way. `expected` has `anonymous_id` / `user_id` when the decoded value is a non-empty string, and `session_id` when `rl_session` decodes to an object whose `id` is a positive integer number (a safe integer).

## Additions since v0.4 (SDK-5989)

`one_shot` is an interaction/task option: `oneShot` in Node.js, `one_shot` in Python, `OneShot` in Go. It defaults to false. Without an explicit or context conversation ID, true uses `interaction_id` as the required `conversation_id`; otherwise the SDK still generates a separate conversation ID. Explicit IDs and inherited chat/task conversations keep their existing precedence. The one-shot conformance scenarios test generated and custom IDs, explicit/context precedence, and the unchanged chat default.

The migration fixtures cover client events and fields since v0.4, web/mobile surfaces, actionable suggestions, scoped feedback and declared client tool events, including invalid properties. The server schema and emitted spec version are v0.4; the client schema remains v0.2. The migration checker accepts both 0.3.0 and 0.4.0 captures.

### SDK-5990 review regressions

The `v04_review_*` scenarios cover custom server fields, nested version scopes, provider context-limit errors and null tool results. Newly added server fields from app extra properties survive when the SDK leaves them unset; computed SDK values win when present, including zero credits. An explicit JSON null result is four UTF-8 bytes and settles the tool call; an omitted result stays absent. Go integrations carry observed-result presence through the internal hook bridge. For manual Go reports, `Result: nil` retains its existing absent meaning; `json.RawMessage("null")` represents explicit JSON null.

`context-errors-v0.1.json` fixes provider messages, codes and HTTP precedence across all three SDKs. `twin-credits-v0.1.json` fixes credits after wrapper/span merging in both report orders, including unknown usage and zero or unavailable credits. Node and Python run those twin cases; Go also merges `rudderotel` product-event spans with their wrapper twins, but does not run this fixture.

- `buffer_call` (Since v0.4): takes the same fields as `record_call`, but registers adapter finalization to report the call at the next pause or end. Used to check JSON snapshot handoff of buffered usage.

- Pause review operations (Since v0.4): `buffer_call.reenter_end` makes its adapter finalizer reenter `end(error)`; `bind_paused` consumes a bound stream that pauses and yields an approval (Node.js/Python only); `pause_on_shutdown_selection` arranges a pause after shutdown selection but before finalization, exercising the stale selection guard.

`pause-pending-usage-v0.1.json` also has `cross_sdk`, run by all three SDKs: `snapshots` (`written_by`, `snapshot`: the same two pending calls as each SDK writes them, plus the Python and Go encodings from before SDK-6111 and explicit `timestamp-epoch-ms` / `timestamp-rfc3339` entries that differ only in timestamps), `reports` (`source`: `"wrapper"` or `"span"`, `provider`, `model`, `input_tokens`, `output_tokens`, `started_ms`, `ended_ms`) and `expected` (`response`: a subset of the final `ai_response_received`; `call_events`: a subset of each `ai_llm_response_received`, in order). Restore each snapshot with `emitLlmCalls` on, record the reports and end; each SDK also checks that it still writes its own entry's `pending_calls`, `primary` and `outcome_hint`. Node/Python entries write epoch-ms timestamps; Go writes RFC3339Nano UTC text. All drivers restore both encodings and assert the same timing, ordering and counts. Current entries use the canonical selection objects; legacy entries use Python's positional lists. Restore and merge in both report orders; primary model/provider and the outcome must match `expected.response`.

## Audit normalization fixture

`audit-normalisation-v0.1.json` supplements conformance scenarios with direct helper inputs and wrapper/span reports that the scenario operations cannot express. It has `fixture_version: 1`, `spec_version: "0.4.0"` and arrays of cases, each with `input` and `expected`:

- `property_names`: input is an original custom key; expected gives `normalized`, `content` (dropped when capture is off) and `reserved` (cannot spoof an emitted SDK field even with capture on). Test content warnings twice and require one warning naming the original key. Set `agent_version: "v1"` for optional-field checks; `scope: "tool"` checks a declared search tool with a known result size. Unrelated custom names retain their spelling in emitted properties.
- `canonical_models`: input is a raw model ID; expected is the canonical ID. Assert helper, primary override, per-call model and breakdown model. A raw-ID price of input/output 2/4 per million with 1000/500 tokens yields USD 0.004; a raw-ID credit hook returns 7. Normalization must not change inputs to pricing or hooks.
- `calls`: input has `provider`, ordered `reports` (optional model/response ID/report-specific provider, wrapper/span source, tokens and optional epoch-millisecond window), optional raw-ID `prices` and `credits`. Record in order with no response IDs. Expected gives primary model, counts, totals and ordered model/call-count `groups`. Router providers resolve before grouping. Opposite sources and overlapping windows deduplicate equivalent canonical IDs; separate calls group without deduplicating, and distinct families/aliases never match.
  Adapter-specific cases carry `adapter: "claude-agent-sdk"` and are Node.js/Python only; Go must skip them because it has no Claude Agent SDK adapter. Their input replaces `reports` with raw SDK `messages` and a `resumed` flag. Consume every message through the Claude Agent SDK adapter without a baseline, within one interaction. With `standalone: true`, pass only the last message (the `result`) to `recordClaudeResult` / `record_claude_result` for that interaction instead, with no message stream and no primary model. Apply the same raw-ID `prices` and `credits`, and assert the same expected fields. Each raw usage row contributes its own call count; resumed usage is priced and credited per deployed ID before emitted rows group canonically. The credit hook must receive each raw ID once and return its configured credits multiplied by the reported call count.
- `statuses`: input is an ordered list of `call`, `hint`, `note` and `end` operations; call fields are `error_type`/`finish_reason`, markers are `status`/`error_type`. `hint` and `note` map to outcome hints, and `end` supplies explicit final options. Otherwise end normally after the steps. Expected is the exact response status and optional error type (absence matters). A later call invalidates earlier outcome hints, preserving existing marker-before-call behavior; explicit end options apply at finalization. Generic app errors preserve the latest provider/finish classification, while newer success or specific hints replace older ones and explicit non-generic app outcomes win.


`claude_turn_edges` covers Node/Python Claude adapter ordering and model memory across results. Each entry has `name`, `input.messages` (the same raw SDK message encoding as the adapter `calls` cases), `input.reverse_range` (start inclusive, end exclusive: reverse these messages for the other arrival order), and `expected.credit_calls` / `reverse_credit_calls` (ordered `[raw_model, agent_name_or_null, input_tokens]` tuples) plus `expected.response` (a subset of the final response). Configure a hook returning 1 and call events, start from an in-process resume or a JSON-restored empty pause snapshot, and consume the whole stream with an explicit empty usage baseline (`modelUsage` / `model_usage`: `{}`, `total_cost_usd`: 0). This isolates group ordering from inferred prior usage. Assert hook order, emitted call-token order and response fields in both arrival orders. Go has no Claude adapter and does not run these cases.

## emit-spans-v0.1.json

Language-neutral inputs for wrapper and manual spans; `fixture_version: 1`, span schema `0.1`, product spec `0.4.0`. Each `scenarios` entry contains `config` (`emit_spans`, `emit_llm_calls`, `capture_content`, default false), `clock.start_ms` (epoch milliseconds), `ids.trace_ids` (nonzero lowercase 32-hex IDs) and `ids.span_ids` (nonzero lowercase 16-hex IDs). Drivers consume trace IDs only for a new SDK trace and span IDs in request/manual entry order. Each interaction uses fixed identity `u`, interaction ID `fixture-interaction`, conversation ID `fixture-conversation`.

`steps` are recursive: `kind: "chat"` uses the provider (`openai`, `anthropic`, `aws.bedrock`, `gcp.gemini`) and model `m`, with input `hello`, output `answer` and 2 input / 1 output tokens. `kind: "span"` uses `name`, `operation` and optional `attributes` and child `steps`. Each step advances the clock by `advance_ms` after its children (or during a wrapper's provider response), then settles. `error` makes it throw that error unchanged. `attempt_durations_ms` replaces `advance_ms`: internal SDK attempts are simulated inside one provider request, advancing the clock by their sum. `afc_turns` adds that many Google automatic function-call/result pairs before the final response; they share one span and final product report.

`expected_spans` is in emission order. Match the listed properties and decoded OTLP attributes, permitting additional standard metadata. `expected_call_span_ids` is in product-call event order: an ID joins the span; null means the field must be omitted. Both spans and product events must validate against their unchanged JSON schemas.

Portable container descriptors use `$container`: `bytes` with byte `values`; `map` with `[key, value]` `entries`; `set` with `values`; `class` with `fields`; `bigint` with decimal string `value`; `symbol` for a nonportable key; and `cycle` with `value` and `self_key` (add a reference to that value itself). Drivers materialize the runtime containers before capture. These descriptors never appear on the wire. Strip native byte buffers/views, the serialized byte-buffer shape `{ "type": "Buffer", "data": [byte, ...] }` and cyclic edges; keep ordinary leaves and numeric-keyed objects, including numeric-valued Maps. Unsupported function, symbol and undefined array entries become null placeholders; cyclic array edges are omitted. Stringify string/number/boolean/bigint Map keys with `String()` (booleans lowercase), drop object/symbol keys, and turn Maps into objects and Sets into arrays. The `portable-containers` case must decode to `{ "1": "[email]", "2": "two", "true": ["keep"], "cycle": { "text": "keep" }, "class": { "text": "[email]" }, "numeric": { "1": 7, "2": 8 } }`.

Conformance scenarios with `config.emit_spans` normalize span IDs to `$span1`, `$span2`, etc., in emission order, using the same symbols on joined call events; trace IDs normalize to `$trace1`, etc. Span summaries retain source, GenAI attributes, parent IDs and status; times normalize to `<number>`. Pause snapshots optionally carry internal `sdk_trace_id` and pending-call `span_id`. Restoring pending events never replays a span.

## integration-spans-v0.1.json

Language-neutral framework lifecycle observations, with `fixture_version: 1`, span
schema `0.1` and product event spec `0.4.0`. Each scenario names its `integration`,
ordered `steps`, `execution` metadata and `expected_spans` in emission order. Run
IDs are symbolic driver inputs; drivers map them to their emitted W3C span IDs.
`start` has `run_id`, `operation`, `name` and optional `parent_run_id`; `end` has
`run_id` and optional `error`; `token` is a streaming observation. A returned tool
failure uses `tool_status_error: true`. Expected spans may specify `status_code`.
Vercel starts optionally list `tool_calls` / `tool_results` with symbolic tool `id`
and `name`, translated to response parts and the later step prompt. Operation names
are `invoke_agent`, `chat`, `execute_tool`, `retrieval`. Drivers translate these
observations into their native framework callbacks or messages. The fixture never
requires JavaScript classes, SDK-specific ID syntax or promise objects.

All scenarios run with spans on and content off/on. Expect each listed operation,
parent link, `rudderstack.span_source: integration` and valid span wire events;
content off must omit the driver's sentinel `private`. Roots without a parent use
null `parent_run_id`. An enclosing SDK span may be added by a driver-specific test.
Parallel starts precede either end; streaming uses the same start/end lifecycle
with optional token observations. Claude translates agent starts to Task/Agent
blocks and descendant parents to `parent_tool_use_id`; repeated assistant message
IDs share a model span. Agents handoff names select handoff spans. Vercel steps
have no expected tool execution spans: middleware cannot observe local executions.

`execution.mode` currently uses `async`; ports may add `thread_pool` or `goroutine`
and `worker_id` on steps without changing span/parent expectations. A port skips
integrations unavailable in that language: Vercel is Node-only, Python supports
the other three, and Go has no framework integrations. Future scenarios may add
`wrapper_call` observations to assert context deduplication and `error` endings.

Node's recorded `test/fixtures/integration-spans-off-main.json` compares product
JSON bytes at every callback checkpoint, before interaction end and before/after
flush, against the recorded `origin/main` commit. Regenerate intentionally with
`node scripts/generate-integration-spans-off-fixture.mjs <git-ref>`. The recorder
uses a Git archive, not a worktree, and installed pinned dependencies. IDs and the
clock are fixed driver inputs; `wrapperLibrary.version` becomes `<sdk-version>` so
release changes do not invalidate recorded bytes. No span await is added when
spans are off; the LangChain synchronous tracer protocol is disabled in that case.

## span-dedup-v0.1.json

One `ai_otel_span` per model call when SDK spans (`emitSpans`) and the RudderStack span processor both see it, with `fixture_version: 2`, span schema `0.1` and product event spec `0.4.0`. Each scenario has `emit_spans`, optional `processor: "simple" | "batch"` (default `simple`), an optional `requires: "integration"` (drivers without framework integrations skip it), a `tree` of nested scopes, `expected_spans`, `call_span` and `other_processors_see`. Run every scenario with `emitLlmCalls` on, the processor and a second plain processor on one provider, and a context manager that makes started spans active.

Tree nodes have a `kind`, a `label` and optional `children`, run in order inside the node's scope:

- `interaction`: an interaction whose `userId` is the label;
- `wrapper`: one provider wrapper call for model `label`; children run inside the provider request, as an instrumentation would;
- `otel`: an active OpenTelemetry span named `label` with `gen_ai.operation.name` set to `operation`; `end_before_children: true` ends it before its children run while its context stays active; `legacy: true` sets only the older OpenLLMetry `llm.request.type: "chat"`, a model call the default export filter does not export but a direct SDK call can still replace; `child_before_processor: { label, operation }` starts and ends a child synchronously in an earlier processor’s `onStart`, with the model active;
- `manual`: a `span()` named `label` with `operation`;
- `agents_delayed_model`: an OpenAI Agents `generation` or `response` (named by `label`) inside a surrounding OTel span; delay its start callback until function children reserve the model ID. `child_state` is `sent`, `unsent` or `mixed`; run `lookup`, and also `second` for mixed. Release the model start while `lookup` remains open for unsent, after `lookup` ends for sent, or while `second` is open after `lookup` ended for mixed. These cases require integration support.
- `integration`: an integration span named `label` with `operation`, its children running in its context; `framework_parent` names an earlier integration span passed as its explicit framework parent.

`expected_spans` lists every exported `ai_otel_span` by label (a wrapper span's `chat <model>` name maps to its model label) with the label of its parent span, or `null` for a root. An expected span may have `replaces: "o"`: assert its trace ID, span ID and parent span ID equal OTel span `o`'s, while its name, attributes and timing belong to the SDK call. Do not export `o` to RudderStack; the plain processor still receives it unchanged. Later direct SDK calls are children of the replacement. Exported descendants of a covered inner OTel model span retain their span IDs in the SDK owner trace; direct children use the SDK owner span ID as parent, deeper parent IDs remain unchanged, including completion after OTel/SDK end. Plain processors and user callbacks receive the original OTel spans. If an earlier processor or admission hook already sent a child under an original OTel model parent before coverage was committed, retain that OTel parent too; buffered children resolve coverage at export. `call_span` is the label of the span whose ID every `ai_llm_response_received.span_id` carries, or `null` when no call event carries one. It may also be an ordered array of labels for successive call events, such as `["w", "later"]`. `other_processors_see` lists the OpenTelemetry spans the plain processor receives: deduplication never hides a span from other processors.

### SDK span delivery budget

An SDK span that replaced or covered an OTel span is admitted only when its mandatory core plus 96 UTF-8 bytes for completion fits the compact-JSON message budget (default 32000 bytes). The core captured at admission is never shed (optional keys arriving later are not added to that core):

- Message: `event`, `userId` / `anonymousId` when present, `messageId`, `timestamp`, all `context` (including `wrapperLibrary`).
- Properties: `schema_version`, `trace_id`, `span_id`, `parent_span_id`, `span_name`, `span_kind`, `start_time`, `end_time`, `duration_ms`, `status_code`, `session_id` / `interaction_id` / `conversation_id` when present, `truncated`, `otlp`; `gen_ai` retains `operation_name`, `provider_name`, `request_model`, `conversation_id` when present. Other properties already present at admission are core too.
- OTLP: `resourceSpans` / `scopeSpans` / `spans` structure, resource/scope schema URLs when present, scope name/version, span `traceId`, `spanId`, `parentSpanId` / `traceState` when present, `name`, `kind`, `startTimeUnixNano`, `endTimeUnixNano`, `status.code`, and the `attributes`, `events`, `links`, resource `attributes` containers. Span attribute keys never shed: `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.system`, `gen_ai.request.model`, `gen_ai.conversation.id`, `rudderstack.interaction_id`, `rudderstack.span_source`, `user.id`, `rudderstack.anonymous_id` (when present at admission).

After ordinary longest-string OTLP truncation (down to a 256-byte UTF-8 prefix plus `...[truncated]`, only when shorter), if still oversized, remove whole optional candidates in this order, stopping as soon as the message fits:

1. Content span/resource/scope attributes and content events (keys/names in `span-content-keys-v0.1.json`, including its scope rules), OTLP `status.message`, and property `status_message`, largest first by each candidate's compact-JSON UTF-8 bytes.
2. All other non-core span attributes; all non-content resource/scope attributes, events and links; non-core `gen_ai` entries and properties; span `droppedAttributesCount`, `droppedEventsCount`, `droppedLinksCount`, largest first by the same measure.

Equal sizes use collection order: span attributes, resource attributes, scope attributes, events, links, OTLP status message, property status message, `gen_ai` entries, extra properties, then the three dropped-count fields in the order above. Keyed collections use ascending UTF-8 key order; events/links retain array order. Attributes/events/links are measured as complete OTLP entries; other candidates as their values. If completion enlarged core values beyond the budget after all candidates are removed, restore admitted core values, retaining current IDs, parent, start/end timing, duration, status code, `messageId` and `timestamp`. Core OTLP string values may be truncated, but admitted core keys remain. `properties.truncated` is true whenever strings were shortened or shedding/core restoration ran; otherwise false. Non-dedup spans still drop if ordinary truncation cannot make them fit.

Budget scenarios additionally allow `capture_content`, interaction-node `anonymous_id` / `conversation_id`, and SDK model-emitter (`integration`) node `start_time_ms` / `end_time_ms`, `initial_attributes` and `completion_attributes` (literal values or `{ "repeat": <number>, "count": <integer> }` for fixed numeric arrays), and expected-span `attribute_keys` (exact sorted OTLP span keys), `shed_attribute_keys` (ordered removed keys) and `truncated`. Drivers check the core and delivery budget; the fixtures cover successive shedding frontiers. These are additive fields within fixture version 2; span schemas and spec versions are unchanged.

## explicit-context-v0.1.json

Joining an open interaction, and optionally a parent SDK span, by ID where the SDK's context is lost, with `fixture_version: 1`, span schema `0.1` and product event spec `0.4.0`. Each scenario has `emit_spans`, ordered `steps` and `expected`. Steps run in order, each child inside its parent's scope:

- `interaction`: an interaction whose `userId` is the label; it ends after its children;
- `lost`: children run with no interaction, context or SDK span, as on a bare worker thread, a callback library or a goroutine on a fresh context;
- `join`: the join API with the ID of interaction `interaction` (`"unknown"` is an ID no interaction has) and, when present, the span ID of manual span `parent` (`"invalid"` is the malformed ID `xyz`; with spans off, pass whatever the no-op handle returns);
- `manual`: a `span()` named `label` with operation `execute_tool`;
- `wrapper`: one provider wrapper call for model `label`;
- `framework_run`: a framework integration run named `label` (a chain run, or with `model: true` one model run reporting one call), started inside the current scope with `parent` naming an earlier `framework_run` as its framework parent run. Scenarios with it have `requires: "integration"`; drivers without framework integrations skip them.

`expected.answers` is the `llm_call_count` summed over each labelled interaction's `ai_response_received`; `other_answers` counts `ai_response_received` events of any other interaction. `warnings` is the number of join warnings, with each warning kind re-armed before the scenario. `spans` lists every exported `ai_otel_span` by label (a wrapper span's `chat <model>` name maps to its model label) with its parent's label, or `null` for a root; every exported span belongs to its `interaction` label when given, else to the first interaction in `answers`. A framework run started inside a join counts for the joined interaction, while its span keeps its framework parent.

## Tool output failure fixture

`tool-output-failure-v0.1.json` is shared byte for byte by Node.js and Python. It has `fixture_version: 1`, `spec_version: "0.4.0"` and `cases` with `name`, `output` (the tool's returned value), optional `framework_failure: true` (the adapter's own failure flag is set, with no category: Anthropic `is_error`, Bedrock `status: "error"`, a LangChain `ToolMessage` with `status: "error"`, a Gemini `error` key) and `expected` (`error`, and `error_type: "api_error"` only for a vendor failure). A framework failure keeps the adapter's outcome: the convention is not applied, so its declared tool event carries no `error_type`. Drivers skip `framework_failure` cases on adapters with no failure flag, such as OpenAI Chat Completions and Responses. A JSON string stays a string in the fixture; drivers must not pre-parse it.

Inspect only a plain object with top-level boolean `successful: false`, or a string that parses to such an object. Before parsing strings, require the string after leading whitespace to start with `{` and contain `successful`. Arrays, nested failures (including inner results of `COMPOSIO_MULTI_EXECUTE_TOOL`), `successful: "false"`, true, missing keys, null and malformed or non-JSON strings do not signal a failure. Preserve framework failure signals and their categories; never count one call twice. Drivers should assert the helper's classification and run the cases through a framework adapter, checking declared tool events and `tool_breakdown`. Other outputs retain the adapter's original outcome and result content. Deferred declared tool events preserve the vendor category across pause/resume in optional `pending_tools[].rule_outcome.error_type: "api_error"`, after raw output is discarded.

## Client queue full fixture

`client-queue-full-v0.1.json` (`fixture_version: 1`) covers events sent while the RudderStack client's queue is full. Each case has `name`, `path`, `capacity`, `expected` (Node.js and Python) and `expected_go`.

The driver sets a fake client as the global client. It accepts `capacity` events and never drains during the case. Past that, the Node.js and Python fakes refuse each event the way their real clients do: rudder-sdk-python's `track` returns `(False, msg)`, and rudder-sdk-node drops it when `queue.length >= maxInternalQueueSize`. The Go fake blocks in `Enqueue` until the driver makes room, as analytics-go does on a full queue, so Go never refuses.

`path` selects what the case sends:

* `interaction`: one manual interaction for user `u` with prompt `hello`, ended with answer `answer`. It sends `ai_user_prompt_created`, then `ai_response_received`.
* `span`: with `emit_spans` on and no interaction, one manual span named `step` with operation `execute_tool`. It sends one `ai_otel_span`.
* `tracing`: the tracing exporter, with `export_all_spans` on, exports one ended OTel span named `step`. It sends one `ai_otel_span`.

`delivered` lists the event names the client accepted, in order. `errors` lists the onError kinds, in order; each `limit_reached` here has where `track`. The driver lifts the once-a-minute onError limit, so `errors` holds one `limit_reached` per refused event and none for an accepted one.

## Pause segments fixture

`pause-segments-v0.1.json` is shared byte for byte by Node.js, Python and Go, and all three run it. Each case starts a fresh interaction with `config` (`emit_llm_calls`, `capture_content`: boolean, `max_calls_per_interaction`: integer, `event_rules.tools`: tool name to declared event name), runs `steps` in order and checks `expected`.

Steps: `record_call` (`provider`, `model`, `input_tokens`?, `started_ms`?, `ended_ms`?, `output_text`?, `agent_name`?, `source`?: `"span"` reports it as a tracing span, otherwise as a wrapper call; `span_id`?, `parent_span_id`?: with `source: "span"`, the span's ID and its parent's in one trace, so the nested-span rule applies, with usage evidence when `input_tokens` is given); `record_tool_call` (`calls`: `{ id?, name, agent_name?, result?, error?, error_type?, duration_ms?, local_id? }`, recorded with their outcome when `result` or `error` is given; `error_type` is the failure category, such as `denied`; `duration_ms` is the measured duration; `local_id: true` marks `id` as a framework's local run key rather than a provider tool-call ID: Node.js `localId`, Python an ID prefixed `langchain:`); `record_tool_result` (`id`, `result`?, `error`?, `error_type`?, `duration_ms`?: reports the outcome of the tool call recorded under `id`, through the SDK's record-tool-result API); `on_event` (`event`, `steps`: runs `steps` once, synchronously, inside delivery of the next track event with that name, as an analytics client's callback would); `on_redact` (`text`, `steps`: runs `steps` once inside response redaction of matching text, then returns that text unchanged); `pause` (`json`?: serialise the snapshot to a JSON string and continue in a new interaction resumed from it); `resume` (in process); `end` (`status`?: the final status passed to end, such as `cancelled`).

`config.credits` optionally sets `per_input_token` and `byok_multiplier`: the hook returns input tokens times the rate, times the multiplier when BYOK is true. `on_hook` is an ordered list of step lists: invocation N runs list N once inside the hook, before returning that invocation's price; empty lists skip an invocation. These deliberately side-effecting fixture hooks test re-entrant enrichment and exhaustion. `record_call` also accepts `response_id`, `byok`, `error_type`, `call_purpose` and report-supplied `credits`. `expected.errors` lists error-hook kinds in order; `expected.call_credits` optionally lists each call event's credits (`null` means omitted, and total credits must also be omitted from every segment).

`expected.segments` lists every `ai_response_received` in order, each matched as a subset. `expected.call_events` lists the `input_tokens` of every `ai_llm_response_received` in order. `expected.tool_events` lists every declared tool event (any track event not starting with `ai_`) in order as `{ event, tool_call_id, tool_status }`, an absent property as `null`.

### Native content containers (SDK-6942)

`conformance-v0.4.json.native_content_cases` extends the per-call binary cases with native values JSON cannot represent. Each case has `name`, `input`, and the common stripped `expected` value. A driver recursively constructs `input`: `binary` creates a native buffer (the spelling selects bytes, bytearray, memoryview, ArrayBuffer or DataView where supported); `construct_as` chooses each language's native object built from `fields`; `cycle: true` replaces its `nested` field with itself; `entries` builds a map with native keys; `set` builds a native collection. Ordinary arrays and objects recurse. Python v1 models run when installed; Node class/frozen instances and Go exported structs/pointers/embedded structs are the portable equivalents. Native-container cases use plain models or structs when their expected output tests field traversal. Serializer-specific cases live in `serializer-capture-v0.1.json`: with spans on and off, resolve the app serializer before stripping raw bytes; keep serializer text under the existing masking and capture controls. Drivers exercise per-call fields and span attributes/events, retaining safe fields and dropping binary/cyclic edges.

`pause-pending-usage-v0.1.json.cross_sdk.aggregate_report_order` (SDK-6942) uses the same snapshot/expected pattern for the aggregate + intervening-record variant. Its Python legacy snapshot omits optional `report_sequence`; all drivers restore it, merge `second` with the wrapper, then record `third` and compare primary model, outcome, call count and token sums. A reader must reconstruct report order independently of `call_count`.

`pause-pending-usage-v0.1.json.cross_sdk.validation` lists `{ name, snapshot, expected }` cases. Restore and end without recording new usage; `expected.kept_id` checks whether the snapshot ID survives and `expected.response` is a subset of the response. Invalid snapshots must start a fresh interaction with zero held usage. JSON null in an optional pending field is invalid. `cross_sdk.roundtrip` contains actual current and released writer `snapshots` (`written_by`, `snapshot`), a common `expected.response` subset and `expected.absent_response_fields`. Enable tool breakdown, restore, end twice, and assert one response with the same ID and totals; the second end must not count anything again.


`pause-segments-v0.1.json` cases may include `sdks`, an array of applicable drivers (`node`, `python`, `go`); omitted means all SDKs. A `pause` step with `refused: true` asserts the not-paused return and unchanged pause state; optional `reason` names the expected refusal. JSON restoration is attempted only after an accepted pause. `expected.errors` lists error kinds and `expected.error_reasons` lists their corresponding reasons. Existing callback-pricing cases now assert refusal while keeping the final credits and call count.

A JSON `pause` step may include `pending_call_overrides` (fields to replace in its single pending call after the JSON round trip) and `pending_call_omit` (keys to remove before restoration). Drivers assert exactly one pending call before applying either. These fields exercise stored snapshots that ordinary recording does not produce, including retained credits with `credits_explicit: false` and legacy calls without that marker. A cancelled repeat that adds metadata retains credits only when explicit; a legacy pending call with credits and no marker restores those credits as explicit. A failed repeat without new metadata ignores late credits and preserves its retained amount. `record_call` steps also accept `agent_name` and `fallback_used` for metadata enrichment.

Message context and pending content (SDK-6945, SDK-7019): `config.context` is the interaction's message context option, and `config.cookies` a raw `Cookie` header passed to the interaction with identity from cookies on. `record_call` also accepts `input_messages` and `output_tool_calls`, reported with the call like `output_text`. After the JSON round trip, and before any override or omission, a JSON `pause` step checks `snapshot_match` against the snapshot and `pending_call_match` against its single pending call (asserting exactly one): each key must deep-equal the snapshot's, `null` meaning the key is absent. `snapshot_omit` lists top-level keys to remove before restoration. `resume_context` is passed as the restoring interaction's context, and `resume_capture_content` as its content capture setting. `expected.segment_contexts` lines up with `expected.segments`, and `expected.call_event_contexts` with `expected.call_events`: each entry lists keys of that event's message context with their values, `null` meaning the key is absent. `expected.call_event_properties` lines up with `expected.call_events` in the same way, for call-event properties.

For Python/Go, `config.pricing_wait_ms` shortens the private 5 s test seam. The `pricing_wait` operation starts a `record_call` (its `provider`, `model`, `input_tokens`) on another thread/goroutine, parks its credits hook, calls pause until the bound expires, asserts refusal and no pause, then releases pricing and joins the worker. Its late credits must reach the still-open segment. This case declares `sdks: ["python", "go"]`; Node cannot have synchronous pricing in flight on another caller.

## capture-budget-v0.1.json (SDK-7232)

Content capture bounds total work as well as depth. One captured value (a span's message context, a content field, a span attribute, a tool argument or result, custom properties) keeps at most `max_nodes` = 100,000 values. The walk goes depth first in document order. The captured value counts first, then each value counts when the walk reaches it, including one it then leaves out (a cycle, a value past the depth cap, bytes, a function, an entry whose key is left out). A kept value referenced from several places counts at each place, so a graph of shared references costs what its JSON would; a value left out counts once, where the walk first reaches it. A value the budget cut short is never reused for another captured value of the same report: that one captures it again within its own budget, and an app serializer still runs once per report. Once the budget is spent, the walk stops: every later value is left out like a value past the depth cap (its key or array element is dropped, with no `null` placeholder), and the containers already reached keep what they hold. A mapping the budget cut that its keys mark as media (as the binary sanitiser reads them) or as a serialised byte buffer (`type` is `Buffer`) also loses its `data`, `bytes`, `base64` and `b64_json` keys, since a marker may be among the values left out. Runtime objects that are not data are left out before any app serializer they expose is called. When an SDK projects a content field (output text, tool arguments) out of a provider response, that response is read within its own budget of 64 × `max_nodes` values, shared by all the projections of one captured value, and only the projected value counts against `max_nodes`. Every pass over a captured value, including copies and size measures, stays within the same budget. Runtime objects that are not data are left out like functions, without being walked: Python modules, frames, code objects, tracebacks, generators and coroutines, as well as functions and classes in every SDK. In Go, a function or channel type with its own JSON or text marshaler is encoded through it, as encoding/json does.

Each case has `name`, `input`, and either `expected` or `expected_nodes` with `expected_sha256`: the SHA-256 of the captured value as compact JSON with object keys sorted, in UTF-8. A driver builds `input` and `expected` recursively. `{ "$repeat": v, "times": k }` is an array holding the one built `v` k times, the same value rather than copies. `{ "$nest": v, "width": w, "depth": d }` wraps the built `v` d times, each time in an array of `w` references to the level below; with `"keys": [...]` in place of `width`, each level is an object whose keys all refer to the level below. Ordinary arrays and objects recurse. Cases nest at most 30 levels, so only the budget cuts them. The driver captures the built value on its own, with the capture used for a span's message context (Python `strip_binary`, Node `captureValue`, Go `captureContent`), and compares the result. This fixture is shared byte for byte by every SDK.

`result_size_cases` pass `input` to a tool as its plain result (no app serializer). The tool's `result_size_bytes` must equal `result_size_bytes`: the UTF-8 size of the whole result as compact JSON, whatever its size, with a value referenced from several places counted at each place. Only captured content is budgeted: the size, like every field that isn't captured content (status, signals, rule inputs), is computed from the whole result exactly as without the budget.


## app-value-cycles-v0.1.json

Message context and custom properties the app passes keep everything except cyclic edges and containers nested past `max_depth` = 64 levels, which are left out as content capture leaves them out; the event is sent. This covers interaction, task and inherited context, `extraProperties` on end and pause, the context and `actionDetails` of `trackAction`, the context of `trackScore`, `trackClassification` and `trackLimitReached`, the tracing exporter's extra properties, and the context a pause snapshot carries. One walk of such a map also reaches at most 100,000 values, as content capture does: each value counts at each place it is referenced, the map's own values and left-out cyclic edges included, and values past that are left out like values past the depth cap. A map that reaches that bound is far over the 32 KiB event limit unless most of what it counted is left out anyway, such as references back to its own containers or a large value with no JSON form; then the values after them are left out too. No case here reaches it. Byte stripping and app serializers do not apply, and every other value is sent as before.

The map the app passes is level 1, and the walk starts there. A container at level 65 or deeper is left out, and so is a reference to a container on its own path from that map (a cycle); its key or array element is dropped, with no `null` placeholder. A scalar inside a kept container is kept. A value referenced from several places is not a cycle and is kept at each place. Where an SDK merges maps (inherited context, context set when restoring a snapshot), each key's value is walked with the map that supplied it as its level 1.

Each case has `name`, `input` (the map the app passes) and `expected` (what events carry for those keys). A driver builds both recursively, iteratively where a case nests deeply: `{ "$up": k }` is a reference to the container k levels above it (1 is the container that holds it; the input map is the outermost); `{ "$same": "x", "value": v }` places the built `v` and names it, and a later `{ "$same": "x" }` places that same value again, not a copy; `{ "$nest": v, "keys": [...], "depth": d }` and `{ "$nest": v, "width": w, "depth": d }` are as in capture-budget-v0.1.json. Ordinary arrays and objects recurse. Run every case for each of `targets`:

- `context`: pass `input` as the interaction context, record one model call, pause, then resume from the snapshot's JSON form and end. Every event's context without `wrapperLibrary` equals `expected`, and so does the snapshot's `context`.
- `extra_properties`: pass `input` as the extra properties of a pause and of the final end. Each `ai_response_received` carries `expected`'s keys with `expected`'s values.

No case may stop the app, throw from an SDK call or lose an event.

## serializer-capture-v0.1.json (SDK-6948)

This language-neutral fixture is shared byte for byte by Node, Python and Go.
It describes the capture contract, not a change to event schemas. The top level
has `version: "0.1"`, `description`, `cases`, `base_parity_guards` and
`base_parity_guards_note`. Guard entries have `id`, `title` and
`source_report_path`, relative to the SDK-6948 handover directory. Reviews run
the parked accounting repros base-vs-head; they are not serializer cases and
drivers need no handover files at runtime.

Every driver must run every case whose `applies_to` includes its SDK and must
fail on an unknown applicable case id. An unimplemented scenario, descriptor or
expectation also fails. Do not silently skip a case because an optional adapter,
dependency, GC facility or fixture handler is unavailable: supply the fixture's
test environment or report a failing prerequisite. SDKs left out of a case must
each have a nonempty one-line reason in `not_applicable`; applicable SDKs cannot
also be marked not applicable. Case ids are unique. Groups are `P` (privacy),
`S` (dispatch), `N` (counts), `M` (mutation), `I` (identity), `C`
(classification), `B` (Bedrock), `H` (heap), `L` (lifecycle) and `D` (docs).

### Case fields and observations

Each case has `id`, `group`, `title`, `applies_to` (a nonempty subset of
`["node", "python", "go"]`), `not_applicable`, `config`, `setup` and `expect`.
`config` uses the existing snake_case fixture options, including
`capture_content`, `emit_llm_calls`, `emit_spans`, `redact` and
`max_calls_per_interaction` (mapped to the SDK's limits option). Each case starts
with a fresh interaction, recorder and counters. Disable retries, classifiers,
evaluators and credits unless the scenario explicitly needs them. Drain delivery
before checking final events, without moving capture from its report point.

`setup.scenario` names the operation the driver implements; other setup fields
are its literal inputs. `value`, `fields`, `serialized`, `arguments`, `result`,
`attributes` and `chunks` recursively materialize descriptors before being
passed to SDK APIs. A driver must exercise the real capture/report path, not
manufacture an expected event from a serialization helper. Runtime-specific
scenario names describe capabilities, not implementation code shared between
languages. `mode`/`callback_mode` selects the native synchronous or asynchronous
equivalent (Go uses a coordinated goroutine); `stream` selects the stream path.
The declared event named in setup must be installed as a real tool rule. Default
mode is synchronous, default stream is false and default provider is OpenAI Chat.

Optional `expect_by_sdk: { <sdk>: <expect overrides> }` shallowly overrides
`expect` for the named SDK (`node`, `python`, `go`). Each supplied observation
replaces its entire default value, including `decoded` or `serializer_calls`;
all other default assertions remain required. Resolve overrides before running
a scenario or comparing outputs.

For `report_sinks`, optional `setup.sinks_by_sdk: { <sdk>: [<sink>, ...] }`
replaces `setup.sinks` for that SDK. Check only those named sinks in
`expect.decoded`; every other expectation still applies. Node and Python omit
pause snapshot content (other than the stored content of a call whose event is
still pending) and manual span events, and direct tool reports create
no tool spans. Their drivers must assert that Pause runs no serializer; resume
before checking an event for a tool the pause waits on. Go keeps its existing
snapshot, tool span and span event checks.

`expect` is a set of required assertions, not illustrative output. Drivers
collect the following observations from real SDK outputs and callbacks:

- `decoded`: exact JSON equality at the named observation, after decoding
  compact JSON strings and OTLP AnyValues. `captured_value` is the value at the
  tested site: a normalized message with `role` and `parts`, tool response, tool arguments, span attribute,
  event attribute or MCP result. It is not the whole provider envelope.
  Span expectations using `attributes` are subset assertions for SDK-generated
  attributes, with exact equality of every listed value; other decoded objects
  are exact. Never turn an absent field into null to make an assertion pass.
- Sink names (`call_event`, `wrapper_span`, `otlp`, `tool_event_input`,
  `tool_event_output`, `tool_span_input`, `tool_span_output`,
  `rule_properties_input`, `rule_properties_output`, `span_attribute`,
  `span_event`, `pause_snapshot`) extract the tested value from each actual
  sink. Call/tool names in other cases extract the corresponding input,
  output or arguments. `context.custom` extracts the custom span context.
- `never_emitted`: every listed string must be absent from all assembled
  product events, declared tool events, normalized spans, OTLP messages and
  persisted snapshots, including their final analytics transport JSON. Check
  the actual serialization, with the app's global prototype modifications
  removed only after capture. `provider_never_received` checks provider request
  bytes separately. App callbacks may receive hidden original values.
- `absent_paths` and `snapshot_absent_paths`: listed fields must be absent,
  including within every member of an array. `call`, `response`, `span`, `tool`
  and `mcp` select the corresponding emitted payload; `span.content` means all
  content attributes/events governed by the capture policy. A snapshot path is
  checked on the real snapshot, without adding fixture-only fields.
- `serializer_calls`: exact SDK-initiated invocation counts per named object,
  field serializer or marshaler method. `before_write`, `after_write` and
  `during_restore` are counts at those checkpoints; `after_write` is the total
  capture count by write release. `serializer_keys`, `model_dump_modes`,
  `hook_inputs` and `consumer_text` are ordered actual callback observations.
  `result_size` is the emitted `result_size_bytes`, measured as UTF-8 text for
  strings and compact JSON for other resolved values, before byte stripping
  as base did; `{"public":"capture-1"}` is 22 bytes.
- `event_counts` counts each named event exactly. `llm_call_count`,
  `error_type`, `tool_status` and `response_status` read their actual emitted
  fields. `matches_encoding_json` compares against a separate native Go JSON
  serialization using fresh receiver counters.
- `callbacks` selects only the current SDK's expected entry. Assert actual
  object identity, class methods, decoded shapes and numeric runtime types;
  never infer identity from JSON equality. `base_mcp_values` means the same
  shape the released MCP API supplies (Python v1 JSON-mode, v2's base shape).
  App identity flags, chunk counts, exception identity and `app_exception`
  observe the app-facing call; null means no exception, not a null exception.
- `pause_accepted`, `error_hook` and `interaction_ended_in_callback` check the
  real lifecycle state and ordered error-hook observations.
- `heap_growth_lt_mib` gives strict ceilings on post-GC live heap growth at
  `before_end` and `after_end`; 1 MiB is 1,048,576 bytes. `alive_weak_refs` and
  `retained_buffer_mib` are exact counts and amounts, never tolerances.
- Documentation expectations count `unbacked_behavior_lines`,
  `stale_claim_count` and `missing_required_contracts`; all must be zero.

### Serializer descriptors

Reuse the `$container` vocabulary above (`bytes`, `map`, `set`, `class`,
`bigint`, `symbol`, `cycle`) and `native_content_cases` vocabulary (`binary`,
`construct_as`, `fields`, `cycle`, `entries`, `set`). Ordinary arrays and
objects recurse. Add these app-owned runtime values:

- `throwing_serializer`: `fields` are private native fields. Its own `toJSON`,
  `model_dump` or `MarshalJSON` throws/returns an error. Go `failure` may be
  `error`, `panic`, `invalid_json`, `text_error` or `text_panic`; the latter two
  use `MarshalText`. Failure produces JSON null and never walks `fields`.
  `P2-throwing-serializer-placeholder` must decode span `input.value` to null
  and must never emit `HIDDEN_CANARY`.
- `hiding_serializer`: materialize `fields` on the native value; its serializer
  returns `serialized`, ignoring all other fields. An exact string
  `{field:text}` in the template reads the current native `text` field, so
  mutation cases observe state at the report's capture point.
- `counting_serializer`: like `hiding_serializer`, but increment a counter on
  every SDK invocation and substitute `{n}` in `serialized` string leaves with
  the decimal counter, starting at 1. A second call is visible as `capture-2`.
  Objects use native identity (Go pointers); scenario `receiver: "by_value"`
  instead constructs Go value receivers, including non-comparable fields.
- `byte_field_serializer`: Python model `fields` include a native `binary`
  field named by `field`. Its ordinary `@field_serializer` returns `serialized`
  for that field. Do not exclude the field before python-mode `model_dump`.
- `throwing_getter_output`: the native serializer returns `serialized` plus
  a property named `throwing_key` whose access raises. The entire captured value
  becomes null; no partial returned object or original fields are emitted.

Go marshaler descriptors encode `serialized` to valid JSON (or text for Text
scenarios); the marshaler's transport `[]byte` is JSON, not captured raw content.
For a raw-byte **result** test Go emits the existing serialized Buffer shape
`{"type":"Buffer","data":[byte,...]}` for a byte descriptor; it cannot return a
native byte object from `MarshalJSON`. A Go marshaler that encodes bytes to an
ordinary base64 string preserves that text. Node checks native buffers before
`Buffer.toJSON`; Python strips native bytes/views after serialization. These
descriptors and their counters never appear on the wire.

### Counter semantics and capture lifetime

Count once per value in each report, across every sink of that report: call
event, wrapper span, OTLP, tool event, `result_size`, rule-returned properties
and pause snapshot. A report is a provider call, tool call, tool result, manual
span or MCP response. The same app object in a later report runs again, even
within one interaction or in an ignored repeat/twin report. Both twin arrival
orders therefore have two capture passes for two reports and one accounted
provider call. `report_values` observes each pass at its capture point (a
test-only observer may read detached report output); it does not require both
values to be emitted in a deduplicated event. Consumers of one report must all
reuse that report's result.

The pass memo is local to that report; shared objects within it run once.
Go pointers, maps and slices have identity; Go by-value receivers run once per
occurrence, like `encoding/json`, even if two copies have equal fields.
Serializer calls made by app serializers themselves (nested Pydantic dumps,
`json.Marshal` inside `MarshalJSON`, or a `toJSON` calling another `toJSON`) are
outside the SDK invocation count. There is no interaction-wide identity cache.
Re-entry while a serializer is running produces null. No SDK lock may be held
while an app serializer executes; capture enters the existing callback guard.

Capture happens where base reports content, before the app can mutate it and
before a retained slot can keep its raw receiver. Manual attributes/events are
captured at span End; context at span start. Only payload builders read the
detached output. Request controls, rules, classifiers for errors, stream chunks,
app results and OTel hooks keep their base inputs. Capture off still resolves a
value when base needs size or classifier/evaluator text, but stores no content.
OTel attributes admitted by native validation contain primitives rather than
app serializer objects; hand-built tracing reports exercise the report path,
not a claim that native OTel setters admit arbitrary objects.

Pause/JSON restore reuses detached data that base already persists, including
pending tool rule output. Snapshots carry provider per-call content only for a
call whose event is still pending, as the stored, already serialized copy
([Paused runs](../PAUSE-RESUME.md)); restoring it invokes no serializer. In-process
pause retains detached content; JSON restore tests compare persisted pending
tool values and already emitted content, with zero new serializer invocations.

### Named scenario operations

`capture_site` embeds `value` at `site`, records through that public API/adapter,
then ends the scope and reads the corresponding output. Provider message sites
test whole-message serialization before projection; history tool results test
the serialized output rather than raw `output` fields. Responses custom tools
and Agents fallbacks extract `input` only from the resolved value. Tool sites
install a `lookup` rule and use `looked_up` where requested. Span attributes and
events place the value under `input.value`; context uses `custom`. MCP uses a
successful write release before capture. `manual_span` supplies the exact span,
clock and ids from setup. `framework_report` sends one framework-native report
through its normal hook. `redaction_hook` records its incoming masked string;
`turn_consumers` records classifier/evaluator text. `exporter_hook` with
`hook: "span_error_type"` calls the built-in error mapper on the original span;
it does not install a custom hook. Original exporter callback identity is
covered by I4.

`node_json_key` positions a fresh serializer at root, object field `value`,
array index 0 or tool `arguments`, returning `{ "key": key }`; a non-string key
throws. `node_prototype_serializer` temporarily installs the specified prototype
method and restores it in a finally block. `go_marshaler_precedence` creates a
value Text receiver and pointer JSON receiver; pointer struct/array fields and
slice elements are addressable, while unaddressable struct/array values are not.
`go_time` captures native `time.Time`. `python_field_serializer` nests under
`child` when requested; `python_duck_model_dump` uses a non-Pydantic object with
a python-mode `model_dump` method.

`report_sinks` uses the **same instance** at each requested site in a single
report, including a rule returning that instance. `tool_result_size` reports
one result and reads its emitted size and rule properties. `separate_tool_reports`
uses one instance in a tool call, result and subsequent provider report, giving
three independent counts; Go callbacks retain their base decoded input even
when setup's rule explicitly returns the original instance from its closure.
`shared_value` places two references/occurrences inside one report, using the
specified receiver/container shape. `serializer_reentry` captures the running
value in a nested manual report. `twin_reports` and `repeat_reports` use matching
response ids, observing capture outputs before normal admission/merge.

`mcp_write` holds a transport write and samples the SDK counter before and after
successful release or failure. Success, error-content and error-structured-content
paths are separate. Counters exclude serialization done by the transport itself;
use a write observer/transport that records messages without invoking serializers
to measure SDK timing. Failed writes have no captured result content. Native MCP
adapters must also preserve base rule/classification shapes.
`python_mcp_v1_rules` preserves the base pre-write JSON-mode conversion of
datetime and bytes for callbacks. `setup.base_conversion: "pre_write_json_mode"`
declares that conversion separately from capture: `expect.base_serializer_calls`
counts base calls before/after the write, while `expect.serializer_calls` counts
only additional telemetry calls. `expect.model_dump_modes` lists the base dump
modes in invocation order. Capture uses the delivered wire message and adds no
post-write serializer call.
An explicit `adapter` selects that SDK's MCP v1/v2 or Go SDK/mcp-go integration.
`python_nested_dumps` reports a parent model that dumps its child internally,
then reports the same child separately, distinguishing app-internal invocations
from SDK-initiated ones.

`mutation` performs setup steps in order; both the request list and app fields
are mutable, but captured output is detached. `provider_tool_rules` tests the
provider's tool-argument callback and result-class method `getOrder`, using
identity/class filters where base supplies native objects and map filters where
base supplies decoded maps. `mcp_callback_inputs` checks `when`, `properties`
or `classifyToolError`; the Node original has id 7 even though its serializer
hides it. `app_result_identity`, `vercel_stream_identity`, `agents_hook_identity`
and `exporter_hook` assert native identity through the app-facing APIs.

`vercel_stream_error` delivers native APICallError/AbortError error parts, with
the real-provider/replacement-middleware sibling when specified.
`native_error_classification` constructs the SDK's native provider exception
for the requested category, with classification metadata on its prototype or
non-enumerable/native fields. `mcp_classification` uses `isError`,
`_meta["com.rudderstack/http_status"]` or structured `status`/`statusCode` from
the original input; `is_error` alone has no HTTP status. The serializer hides
that signal. `function_tool_classification` reports original `successful:false`.

`bedrock_document` uses a real Smithy document serializer in Go, preserving
`document:"-"` for arguments, results, nested/pointer structures, multi-block
results and ConverseStream history. `captured_value` selects the tested JSON
block, including within a nested result or among multiple blocks.
`bedrock_callback_shapes` constructs the native equivalent of the requested
result shape (plain maps where the SDK has no typed Smithy document), invokes
the rule with `quantity:3` and `{ "ok": true }`, and asserts one event/no panic.

`receiver_heap` records the specified fresh receivers/buffers, retains the
interaction, forces GC at both checkpoints and measures live memory. For
`keep_app_values:true`, measure bytes strongly reachable from SDK retained
roots, excluding only app-owned paths, not bytes also retained by the SDK;
use the runtime heap profiler/retainer graph or a cycle-safe reachability walk
of quiescent SDK roots. Do not subtract all caller buffers
blindly, which would hide the leak. `keep_app_values:false` drops all caller
references and measures ordinary live heap growth from a post-GC baseline.
Go weak pointers/finalizers and Node/Python weak refs supply liveness assertions.
`serializer_output_heap` produces a new object with a 1 MiB raw buffer inside
each serializer; retain its receiver, but only weak refs to output objects.
Go uses byte-containing serialized output buffers and weak/finalizer probes
at the serializer return boundary. Strip before storing; no output buffer
may survive capture. Ensure allocation/GC helpers do not keep accidental locals.

`late_provider_response` starts a held provider request, ends its interaction
and then releases the response. The Google typed config and OpenAI typed/dict
tool choices use native control values; they must not initialize telemetry
capture before the provider request. A late wrapper span preserves answer,
response id, finish reason and usage. `late_manual_span` ends the interaction
before its already-open manual span. `pause_restore` pauses and resumes the
real interaction in process or from JSON; inspect persisted tool output as
described above. `serializer_pause`/`serializer_end` invoke the lifecycle action
inside the serializer and check the existing callback behavior: Python permits
End while still capturing the outstanding manual span; Pause remains refused.
For `request_control_timing`, `setup.serializer_calls_scope: "telemetry"`
restricts `serializer_calls.sdk_before_provider` and
`pause_accepted_before_provider` to telemetry capture. Existing request-control
reads (including Python's typed `tool_choice` conversion) are outside this
count and keep their existing callback behavior.

`cancelled_stream`
reads one chunk then cancels without a tracing twin; parked twin/credit
accounting belongs exclusively to `base_parity_guards`.

`documentation_contract` audits serializer behaviour lines in the listed
existing documents (recursing under `docs/`). Each positive behaviour claim
must have an applicable executable case with a corresponding assertion;
cross-SDK statements may reference the applicable dispatch cases from each SDK.
The contract named by setup must be documented somewhere in that document set,
not repeated in every file. Known limits must state app-internal serializer
invocations and, in Go docs, Go by-value occurrence semantics. Reject claims of spans-on
field walking, pre-serializer byte exclusion, interaction-wide once-only caches,
serializer-failure omission or pre-write MCP capture. Missing optional document
paths are ignored only if the required contract is documented elsewhere. These
are expectations for the later documentation task, not SDK code in this fixture.

Go marshalers can return only JSON or text, so base64 text a marshaler emits is
sent as text under the existing masking and capture controls. The P3 raw-bytes
cases wrap payloads in media-shaped objects (`mime_type` plus `data`) so all
SDKs check the existing media sanitiser, including Go's JSON boundary.


### Round-1 capture boundaries and schema validity

`schema_omission` reports a failing serializer (`setup.value`) as the top-level
call field named by `setup.field` (`input_messages`, `output_text` or
`output_tool_calls`). Its schema disallows null, so `expect.absent_paths` checks
omission. Report `setup.nested_value` alongside the failed root in the same call: use
input_messages[0].parts[0].response when output_tool_calls fails, otherwise
output_tool_calls[0].arguments. Also report it through a declared tool rule
returning `{nested: result}`. `expect.decoded.nested_null` reads the call sibling
and must be JSON null; the declared rule must preserve null too.
`expect.invalid_event_count` counts events rejected by the unchanged schemas.
The call, wrapper span and declared tool event must survive both failures.

`request_handoff` passes the serializer-bearing `setup.value` as an OpenAI Chat
request's user content. `mode` and `stream` select real native return/stream
paths. Sample `expect.provider_input` at provider entry without invoking its
serializer. After sending, mutate the value's `text` to `setup.mutation` before
completion or stream consumption (inside the provider before returning for a
synchronous call). `decoded.call_input`, `wrapper_input` and `otlp_input` extract
the captured user text from actual events/spans. All keep the handoff value,
and the serializer counter remains one. One provider report includes request
capture at handoff and response capture at completion; repeated references to
the same value across those boundaries reuse one serializer result, as fixed
by N1-provider-call-spans-{false,true}.

`mcp_delivered` uses `setup.adapter` and a native write path. Middleware replaces
`setup.original` with `setup.replacement` before delivery. `setup.outcome` is
`result` (structured result value) or `error` (isError content text).
`decoded.delivered` reads the client's actual wire message; `decoded.captured`
reads the declared rule's result property or the MCP event's error message.
Both must equal the replacement. Callback/classification inputs retain their
base identities; captured callback return values must map to delivered content.
Adapter-specific cases state reasons for other SDKs and have native siblings.

`mcp_handler_duration` uses a controlled epoch-millisecond `setup.clock` with
`start_ms`, `handler_ms`, `write_ms`, `serializer_ms` and `following_wait_ms`.
Complete the first handler after `handler_ms`, delay its write by `write_ms`,
and optionally delay wire serialization by `serializer_ms`. Start the next
call after `following_wait_ms` and finish it after `handler_ms`. Outcomes are
`success`, `error` and `slow_serializer`. `expect.duration_ms`, `timestamp_ms`
and `declared_timestamp_ms` read the first MCP event and declared event;
`ms_since_previous_call` reads the second MCP event. Handler completion fixes
both timestamps and duration; write/serialization time belongs to the gap.

`python_mcp_v1_callback_conversion` materializes a v1 model with a JSON-only
serializer returning `setup.json_only_value`, while python mode returns
`setup.python_mode_value`. `consumer` selects `when`, `properties` or
`classify_tool_error`; `signal` selects `status`, `statusCode` or `meta` with
`setup.status` (401). Preserve base pre-write JSON conversion, callback
`decoded.callback_value`, delivered `decoded.captured_value`, and auth_error
classification. Count base conversion separately from telemetry as above.
Slow JSON conversion is also covered by the Python-v1 handler-duration case.

Documentation cases accept `setup.documents_by_sdk`, `case_ids_by_sdk` and
`claims_by_sdk`. These map SDK names to document paths, executable backing ids
and required regular-expression strings, respectively, replacing the default
fields for that SDK. Audit each SDK's own claims; the behavior changelog is
`spec/CHANGELOG.md`, since root CHANGELOG.md is release-please generated.
Python JSON restoration of a pending tool deliberately omits its arguments:
the L3 Python override expects the base callback's null after JSON restore;
in-process resume retains the original value. Restore must still roundtrip JSON,
check the snapshot omissions and invoke no serializer while restoring.

## tool-rule-properties-v0.1.json (SDK-7553, SDK-7692, SDK-7696)

Shared byte for byte by Node, Python and Go. A tool-rule property is the value
the rule returned, as it is after the rule ran, captured under the normal
capture rules (stripping, masking, serializer calls and limits), so the rule's
deletions and changes apply, in objects and lists alike. A direct report that
held a payload the SDK strips, such as a media object's data, is the exception:
it sends the copies captured when the values were reported, without the rule's
changes. Node and Go do this for every reported object. Python does it for the
arguments object as a whole; it reads nested objects and lists as the rule left
them, and leaves out a dictionary's payload when the rule removed its marker.
From the first such payload captured in an interaction, rules that run later in
that interaction are resolved the same way, even for calls without a payload;
rules that already ran are unaffected.
On an observed MCP write, a handler value the
rule left unchanged sends what the client received: an object key by key (a key
the rule changed or added is sent only when it matches what the client
received, one it deleted is left out, one middleware added is sent), a list
whole when every item can be kept. A handler object or list with nothing
delivered behind it, one reached separately from its list, or one reached by
two paths is left out without suppressing its parent or siblings. A string in
the rule's output that equals a handler string the client received nowhere in
the response, or a string the rule deleted or changed in a handler object it
returned, is left out wherever it appears: its key, list item or property is
dropped. App serializers keep the existing capture behaviour.

Top level: `version: "0.1"`, `description`, `cases`. Each case has `id`,
`group` (`A` deletions, `B` content policy, `M` MCP delivery, `S` size),
`title`, `applies_to`, `not_applicable`, `config`, `setup` and `expect`, with
the rules of `serializer-capture-v0.1.json` for unknown ids, applicability and
reasons. Each case starts with a fresh interaction and recorder. When `config`
has no `capture_content`, run the case twice, with `capture_content` true and
false; both runs must meet `expect`. `emit_spans` is off unless `config` says
otherwise.

The rule is installed for tool `lookup` and sends event `looked_up`. It has no
`when`. Its `properties` callback applies `setup.edits` in order to its live
inputs, then returns `setup.returns`.

- `direct_report` records one `lookup` call with `setup.arguments` through the
  SDK's direct tool report API, with `setup.result` as its result when given,
  and ends the interaction.
- `mcp_observed` serves `lookup` on the adapters and observed transports the
  driver's `mcp_delivered` scenario uses. The handler returns a result whose
  structured content is `setup.handler` (one materialization, kept for the
  `handler` root) and whose content is one text block with its JSON.
  Middleware replaces the structured content with `setup.delivered`, and the
  text with its JSON, before delivery.

Descriptors, materialized before use: `{ "$bytes": <base64> }` is native bytes;
`{ "$string": { "repeat", "count" } }` is `repeat` repeated `count` times;
`{ "$same": "arguments" }` as `setup.result` is the arguments object itself.

References: `{ "$ref": "<root>.<path>" }` is the live object at that path,
where `root` is `arguments` (the callback's arguments), `result` (the
structured content of the callback's result argument) or `handler` (the
handler's returned structured content, reached by closure). Path segments are
separated by dots; a numeric segment is a list index. `{ "$copy": <ref path>,
"without": [<key>] }` is a new shallow copy of that object without the keys.

Edits mutate the referenced live object in place: `delete` removes `key`;
`set` sets `key` to `value` (materialized); `remove_index` removes item `index`
from the list; `replace_items` overwrites every item of the list with the
items of `value`, which has the same length.

`expect.properties` is the exact set of rule properties on the decoded
`looked_up` event: every listed key with an equal value, and no other key from
`setup.returns`. A missing key means the property is left out. In every case,
no emitted event or span may contain the string `PRIVATE_CANARY`.
