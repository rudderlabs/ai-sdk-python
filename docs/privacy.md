# Privacy

## Capture policy

**Sent by default:** IDs (`userId`, `anonymousId`, `conversation_id`, `interaction_id`), the fields you set (`feature`, `intent`, `outcome`, run fields), models, providers, token counts, cost, latency, status, error categories, tool names and counts. **Never sent:** prompt, answer and feedback text (unless content capture is on), tool arguments and results, request headers, any cookie other than the three above, traits or emails.

**Content capture.** `configure(capture_content=True)` adds `prompt_text`, `response_text` and `action_details.feedback_text`, and, with `emit_llm_calls`, each call's `input_messages`, `output_text` and `output_tool_calls`; `ai_interaction(capture_content=True)` turns it on for one interaction. `prompt_text` comes from `ai_interaction(prompt_text=...)` or the `tracked_query` prompt; `response_text` from `interaction.end(response_text=...)` or the Claude Agent SDK result. Treat captured text as personal data. With capture off, content-named custom properties are dropped regardless of camelCase, PascalCase, hyphens, spaces or casing; unrelated properties such as `promptLength` are kept. SDK-owned names are reserved under the same normalization even with capture on.

Captured content honours app serializers before stripping raw bytes: callable `model_dump` uses python mode (Pydantic v1 uses `.dict()`), and byte-field serializers can send text. Each value runs once per report (a provider call, tool call or result, manual span or MCP response), with detached output shared by that report's events, spans and sizes; streamed chunks run once each, and a later report runs the value again. Failures produce JSON `null`, without a field walk or an exception in your app. MCP result content is captured from the response the client received, after a successful write; MCP v1 keeps its earlier JSON-mode conversion for rules and `classify_tool_error`. Callbacks, rules, classification and request controls keep their previous inputs. Serializers an app serializer calls itself are outside the SDK's count. [Serializer behavior and limits](events.md#ai_llm_response_received).

**Per kind.** `capture_content` also takes a mapping that turns kinds on one at a time; unset kinds take `default`, then the level above:

```python
configure(capture_content={"default": False, "call_reason": True, "error_message": True})
with ai_interaction(user_id="u", capture_content={"llm_calls": False}):  # the rest follows configure()
    ...
```

| Key | Sends |
| --- | --- |
| `default` | Every key not set at this level (not `intent_summary` or `spans["http"]`). |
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

**Masking** is on by default for all captured text, the classifier's `intent_summary` and captured span content:

| Pattern | Replaced by |
| --- | --- |
| Email addresses | `[email]` |
| Phone numbers (international `+` form, US shapes, `98765 43210`) | `[phone]` |
| Payment card numbers (Luhn-valid) | `[card]` |
| IPv4 and IPv6 addresses | `[ip]` |
| US Social Security numbers | `[ssn]` |
| IBANs (checksum-valid) | `[iban]` |
| PEM private keys, API keys and tokens (`sk-`, `sk_live_`, `rk_live_`, `AIza`, `ya29.`, `xox?-`, `gh?_`, `AKIA`/`ASIA`, JWTs, `Bearer`), passwords in URLs, `api_key=` / `token:` / `password=` values | `[secret]` |

Limits: patterns catch fixed shapes only. Names, postal addresses and free-form IDs are not caught, some phone shapes are missed, and an order number shaped like a phone number is masked. Text over 32,000 characters is not scanned: the field is withheld.

**The `redact` hook** runs after the built-in patterns, for what they cannot catch:

```python
rudderstack.ai.configure(redact=lambda text: my_ner.mask_names(text))
rudderstack.ai.configure(redact=False)  # opt out of masking entirely
```

A hook that raises or returns a non-string drops the field, so unmasked text is never sent. `redact=None` restores the default. The patterns follow the shared fixture ([`spec/fixtures/redaction-v0.1.json`](../spec/fixtures/redaction-v0.1.json)).

`rudderstack.ai.mask_text(text)` applies the built-ins to text you send yourself, such as a declared tool event's `properties`, which are sent as returned.

- **Private by default.** Events carry IDs and metrics. Prompt, answer and feedback text are sent only when you turn on content capture, and are then masked.

## Serialization callbacks

| Callback family | Python |
| --- | --- |
| JSON serialization hooks | Event encoding outside `_lock` |
