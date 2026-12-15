# Privacy

## Capture policy

**Sent by default:** IDs (`userId`, `anonymousId`, `conversation_id`, `interaction_id`), the fields you set (`feature`, `intent`, `outcome`, run fields), models, providers, token counts, cost, latency, status, error categories, tool names and counts. **Omitted by default:** prompt, answer and feedback text, tool arguments and results; these follow the capture policy below. **Never sent:** request headers, cookies other than those in the [identity cookie table](api.md#identity), traits or emails.

**Content capture.** `configure(capture_content=True)` adds `prompt_text`, `response_text` and `action_details.feedback_text`, and, with `emit_llm_calls`, each call's `input_messages`, `output_text` and `output_tool_calls`; `ai_interaction(capture_content=True)` turns it on for one interaction. `prompt_text` comes from `ai_interaction(prompt_text=...)` or the `tracked_query` prompt; `response_text` from `interaction.end(response_text=...)` or the Claude Agent SDK result. Treat captured text as personal data. With capture off, content-named custom properties are dropped regardless of camelCase, PascalCase, hyphens, spaces or casing; unrelated properties such as `promptLength` are kept. SDK-owned names are reserved under the same normalization even with capture on.

**Per kind.** `capture_content` also takes a mapping that turns kinds on one at a time; unset kinds take `default`, then the level above:

```python
configure(capture_content={"default": False, "call_reason": True, "error_message": True})
with ai_interaction(user_id="u", capture_content={"llm_calls": False}):  # the rest follows configure()
    ...
```

| Key | Sends |
| --- | --- |
| `default` | Every key not set at this level (not `intent_summary` or `spans["http"]`), and MCP `requested_fields`. |
| `answer_text` | `prompt_text` and `response_text`. |
| `llm_calls` | `input_messages`, `input_truncated`, `output_text` and `output_tool_calls` (with `emit_llm_calls`). |
| `spans` | Span content: a bool for all kinds but `http`, or `{"default", "messages", "tool_calls", "http"}`, see below. |
| `feedback_text` | `feedback_text` (`track_action`, MCP `submit_feedback`) and `capability_detail`. |
| `score_explanation` | Score `explanation`. |
| `intent_summary` | `intent_summary`, only when set: `False` drops it; unset keeps the classifier's own `intent_summary`. |
| `call_reason` | MCP `call_reason`, and its field in `request_context`. |
| `error_message` | MCP `error_message`. |

`spans` covers the [tracing exporter](tracing.md) and SDK spans: `messages` is prompt, completion, instruction, retrieval and error text, `gen_ai.*.message` and `gen_ai.choice` events and the status message; `tool_calls` is tool arguments and results, and all message content on a tool-execution span (`gen_ai.operation.name: execute_tool` or OpenInference `TOOL`) except error text; unset kinds take `spans["default"]`, then `default`. `http: True` (off unless set) keeps `url.path` and `url.full` / `http.url` / `http.target` without the query string, masked. `url.query`, the user agent, client addresses and headers are never sent.

Levels, most general first: `configure()`, then the interaction or task (it resolves when it starts), the MCP wrapper, or the tracing exporter (both read `configure()` on each request or export). A bool at any level sets every kind at that level, as before: `True` and `False` behave exactly as in earlier versions. Custom properties named like a content field follow that field's key. Masking and length caps always apply. In the mapping form, an unknown key or a non-bool value raises `TypeError`; any other value is read with `bool()` as before, with a warning when it is not a bool.

**Media URLs.** A `uri` part of `input_messages` (an image or file given by URL) is sent without its query string and fragment: a presigned URL (`X-Amz-Signature`, an Azure SAS `sig`) carries a short-lived credential there. The URL is masked before it is cut; where a value masking hides runs past the `?`, the whole URL is sent as `[secret]`. To tell, the built-in patterns run first on the parts before and after the `?`, so a redact hook never sees part of a value they hide whole; otherwise the hook also masks each part on its own and should give the same output for the same text. This holds for every integration, for the messages you pass to `record_call`, and for the SDK's own spans; a `data:` URI part becomes a `blob` part without the bytes. A URL inside text, tool arguments or results, or other span content the SDK does not build as parts (such as another instrumentation's attributes) is sent as written, masked. A pending call restored from a pause snapshot an earlier version saved sends the URL it stored: the cut applies to newly captured content.

## Masking

**Masking** is on by default for all captured text, the classifier's `intent_summary` and captured span content:

| Pattern | Replaced by |
| --- | --- |
| Email addresses | `[email]` |
| Phone numbers (international `+` form, US shapes, `98765 43210`) | `[phone]` |
| Payment card numbers (Luhn-valid) | `[card]` |
| IPv4 and IPv6 addresses | `[ip]` |
| US Social Security numbers | `[ssn]` |
| IBANs (checksum-valid) | `[iban]` |
| PEM private keys, API keys and tokens (`sk-`, `sk_live_`, `rk_live_`, `AIza`, `ya29.`, `gsk_`, `xai-`, `hf_`, `xox?-`, `gh?_`, `AKIA`/`ASIA`, JWTs, `Bearer`), passwords in URLs, `api_key=` / `token:` / `password=` values | `[secret]` |

Limits: patterns catch fixed shapes only. Names, postal addresses and free-form IDs are not caught, some phone shapes are missed, and an order number shaped like a phone number is masked. Text over 32,000 characters is not scanned: the field is withheld. Masking sees through zero-width and other invisible format characters and through fullwidth and other compatibility forms (`４１５-５５５-０１００`, `jane.doe＠example.com`); the mask covers the value's own characters, and text that is not masked is sent exactly as written. Compatibility forms come from your Python version's (`unicodedata`) Unicode tables, so a character newer than those tables is not folded.

**The `redact` hook** runs after the built-in patterns, for what they cannot catch:

```python
rudderstack.ai.configure(redact=lambda text: my_ner.mask_names(text))
rudderstack.ai.configure(redact=False)  # opt out of masking entirely
```

A hook that raises or returns a non-string drops the field, so unmasked text is never sent. `redact=None` restores the default.

## Serialization

Capture accepts any callable `model_dump`, including duck-typed objects. Pydantic v2 uses `model_dump(mode="python", warnings=False)` and v1 uses `.dict()`; `Field(exclude=True)` values are omitted and `SecretStr` / `SecretBytes` values are masked. Serialization runs before byte stripping, so `@field_serializer` on bytes, bytearray, memoryview and nested byte fields can return text. Raw bytes in the result are stripped; serializer text, including base64 or hex, follows the existing masking and capture controls, with spans on or off. Content capture uses Python-mode serializers; MCP v1 callback conversion also invokes JSON-mode serializers.

Each serializer runs once per value per report: a provider call, tool call or result, manual span, or MCP response. Repeated references in that report share a pass; events, spans and sizes reuse its detached output, so a LangChain or Claude Agent SDK model span and its call event run it once. Streamed chunks run once each as they arrive. OpenAI Agents spans and call events come from separate callbacks, so each runs the serializer for its own report.

[Declared tool rule properties](events.md#declared-tool-events) reuse existing report copies, including [MCP delivered copies](mcp.md#declared-tool-events), without rerunning their serializers. For mappings that correspond key for key, `properties()` can remove a reported key or replace its value with a built-in string, number, boolean, or `None`. Replacements pass through the SDK's content policy. Other changes, added keys, list items, and fields inside serializer output retain the report-time copy. Copying a stripped payload into another nested string property can send it, just as returning it as a top-level string property can.

`Interaction.pause()` keeps detached rule outcomes already retained by the interaction; snapshots continue omitting already-sent call and tool content. Later reports serialize the value again and see its current state. Reports retain no new references to app objects.

A failing serializer, a failure walking its output, or re-entry while it runs produces JSON `null` for a nested value. A top-level field that does not permit null, including `input_messages`, `output_text` and `output_tool_calls`, is omitted; its fields are never walked and the event is still sent without surfacing an exception to the app.

Callbacks, rules, error classification, request controls and app return values keep their original inputs.

Provider content projections and classifier/evaluator text read the resolved view. Manual span attributes at end and span context at start use capture even with content capture off; OTel attribute paths keep their existing byte stripping.

`Interaction.pause()` is refused from callbacks; callbacks can still call `Interaction.end()`.

See [callback safety](api.md#callback-safety).

With content capture on, a pause snapshot carries the stored content of a call whose event is still pending (already masked, as that event sends it): treat persisted snapshots as personal data. Whatever the capture settings, a snapshot also stores the message context and the session ID.

Known counter limits: serializers an app serializer calls itself, including nested Pydantic dumps, are outside the SDK's count.

## Python serialization limits

Python platform limits: UTC datetimes always serialize with millisecond precision and `Z`, regardless of `emit_spans`, in captured product-event content and spans. Python naive datetimes, non-UTC offsets, dates and times retain `isoformat()`. Dicts collapse equal keys such as `True` and `1` before capture and require hashable keys; the SDK cannot reconstruct lost entries. A custom `Mapping` preserving those entries retains both as `"true"` and `"1"`. Python floats use OTLP `doubleValue`, including integral floats; integers use `intValue` within the signed 64-bit range and `doubleValue` outside it, regardless of `emit_spans`.

Bytes nested in mappings, lists, tuples, sets, dataclasses and objects are stripped; primitive mapping keys are stringified, other keys dropped, sets become arrays, cyclic edges are omitted, and unsupported array items become null placeholders. Ordinary numeric dictionaries remain dictionaries. See [Serialization](#serialization) for Pydantic models.

## Span privacy

With content capture off (the default), the exporter removes these before export.

It also drops the span status description and `exception.message` / `exception.stacktrace` on exception events, keeping the status code, `exception.type` and other exception attributes; with capture on, the error text is kept and masked. Known content-key stripping, masking/redaction and always-stripped keys apply to span, event, resource, instrumentation scope and link attributes; app-defined custom attributes remain outside these rules.

| | Removed |
| --- | --- |
| Attribute keys | `gen_ai.input.messages`, `gen_ai.output.messages`, `gen_ai.system_instructions`, `gen_ai.tool.call.arguments`, `gen_ai.tool.call.result`, `gen_ai.retrieval.documents`, `gen_ai.retrieval.query.text`; `input.value`, `output.value`, `llm.prompt_template.template`, `llm.prompt_template.variables`, `reranker.query`; Vercel AI SDK `ai.response.*` text, objects, tool calls and files, `ai.toolCall.args`, `ai.toolCall.result`, `ai.request.text`, `ai.value(s)`, `ai.embedding(s)`, `ai.documents`, `ai.ranking`, `ai.decision.*`, `ai.response.providerMetadata`; OpenLLMetry `traceloop.entity.input`, `traceloop.entity.output`; Pydantic AI (its default `include_content=True`) `pydantic_ai.all_messages`, `all_messages_events`, `final_result`, `tool_arguments`, `tool_response`, `pydantic_ai.tool.deferral.metadata`, `pydantic_ai.decision.state` / `.questions` / `.route_questions` / `.answers`, `model_request_parameters`, `model_settings`, `embedding_settings`; tool definitions `gen_ai.tool.definitions`; Mirascope `mirascope.response.messages`, `mirascope.response.content`, `mirascope.trace.arg_values`, `mirascope.trace.output`, `mirascope.annotation.reasoning`; Eve `ai.response.tool_calls` |
| Attribute keys on one scope | `prompt` and `inputs` on spans from the `pydantic-ai` instrumentation scope, and Mirascope's `error.message` on its `mirascope.llm` and `mirascope.ops` scopes, masked like `exception.message`, and Eve's `agent.session.title` and `agent.channel.delivery.input` on its `eve.agent` scope (a custom Mirascope tracer name doesn't match) |
| Attribute prefixes | `gen_ai.prompt`, `gen_ai.completion`, `llm.input_messages`, `llm.output_messages`, `llm.prompts`, `retrieval.documents`, `embedding.embeddings`, `reranker.input_documents`, `reranker.output_documents`, `ai.prompt` |
| Events | `gen_ai.choice`, `gen_ai.client.inference.operation.details`, `gen_ai.<role>.message` |

Pydantic AI's `metadata` (run metadata your app passes) and `gen_ai.agent.description` (written by your app) are exported as they are; keep personal data out of them.

With content capture on, every string in these attributes and events is masked like `prompt_text` (same patterns and `redact` hook); a value the hook withholds removes its attribute. Request headers (`ai.request.headers.*`, `http.request.header.*`, `http.response.header.*`), client addresses (`client.address`, `network.peer.address`, `http.client_ip`, `net.peer.ip`), user agents (`user_agent.original`, `http.user_agent`) and URL queries (`url.query`) are never exported. URLs (`url.full`, `url.path`, `http.url`, `http.target`) are kept and masked only with `capture_content={"spans": {"http": True}}`; query strings and fragments are removed (`http.route` is kept), also on the HTTP spans `export_all_spans` sends. Identity attributes are never removed; everything else your instrumentation records is exported, so use `filter` or a span processor to drop anything else sensitive.

## Masking utilities

`mask_text(text: str) -> str | None` applies the same built-in patterns to text you send yourself, such as free text a [declared tool event](events.md#declared-tool-events) rule's `properties` returns: the SDK sends those as returned. It ignores `configure(redact=...)` and the hooks; `None` means the text is over 32,000 code points, which you should not send.

See [delivered result content](mcp.md#delivered-result-content) for MCP capture after a successful write.

## Custom properties

App context and extra properties silently omit cyclic edges, containers beyond 64 levels (counting each app map as level 1) and values past the first 100,000 one map reaches (a shared reference counts at each place, and so does a left-out cyclic edge), dropping only the affected key or array element; shared references and all other values keep their existing encoding. A map that is mostly left-out values can lose the values after them even when its event is small, the cookie `sessionId` included. When that cut leaves out a media map's marker (its `type`, `mime_type` or similar key), spans and the pause snapshot leave out its `data`, `bytes`, `base64` and `b64_json` too.

Custom/extra properties named `prompt_text`, `response_text`, `feedback_text`, `intent_summary`,
`explanation`, `call_reason` or `capability_detail` are dropped when content capture is off,
with one warning per name.

Custom SDK-owned property names are reserved regardless of casing, camelCase, PascalCase, hyphens or spaces.
