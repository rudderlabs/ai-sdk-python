# MCP servers

`rudderstack.ai.mcp` tracks an MCP server built on either line of the official [`mcp`](https://pypi.org/project/mcp/) package, 1.x or 2.x: which AI clients call it, which tools they call, whether calls succeed, and for which customer. The agents are the users. Events are sent from the server. By default they never carry tool arguments (see the opt-in `resolve_tool_name`), results, resource contents, prompt text or elicitation answers.

- [Setup](#setup)
- [Package lines](#package-lines)
- [Options](#options)
- [Exports](#exports)
- [Events](#events)
- [Protocol versions](#protocol-versions)
- [Identity](#identity)
- [Auth providers](#auth-providers)
- [Joining the calling agent](#joining-the-calling-agent)
- [Agent-reported context](#agent-reported-context)
- [Declared tool events](#declared-tool-events)
- [Feedback: submit_feedback](#feedback-submit_feedback)
- [Unmet demand: request_capability](#unmet-demand-request_capability)
- [MCP Events (experimental)](#mcp-events-experimental)
- [Limits](#limits)

## Setup

Install the `mcp` extra (`pip install "rudderstack-ai[mcp]"`, `mcp>=1.30.0,<3`, so an app already on 1.x keeps it); the module itself imports without it. Call `wrap_mcp_server` once, before serving. It returns the same server; tools, resources and prompts stay untouched.

```python
from mcp.server.mcpserver import MCPServer
from rudderstack.ai.mcp import wrap_mcp_server

server = MCPServer("workspace-mcp", version="1.4.0")
# @server.tool() list_destinations, create_audience, ...


def identify(auth):  # the verified AccessToken, or None over stdio
    if auth is None:
        return {}
    return {"user_id": auth.subject, "account_id": (auth.claims or {}).get("workspace_id")}


wrap_mcp_server(
    server,
    analytics=rudder_analytics,
    identify=identify,
    event_rules={"tools": {"create_audience": "audience_created"}},
    request_context={"intents": ["debug_delivery", "build_audience"]},
)
server.run("stdio")  # or: server.run("streamable-http")
rudder_analytics.flush()
```

Wrapping a server again replaces its options and keeps its state. Tracking never changes a request's outcome: a failure inside it is logged at debug level (`RUDDERSTACK_AI_DEBUG=1` shows it) and the request goes on. Flush the RudderStack client when the process stops: after `server.run("stdio")` returns, and in the HTTP app's lifespan shutdown, as [`examples/mcp-server`](../examples/mcp-server/server.py) does.

**State is in memory, per server name, per process.** The `mcp_client_seen` window, the call counters (`call_index`, `retry_count`, `ms_since_previous_call`) and what the server learned (tool schemas, resource names, pending `input_required` elicitations) belong to the server name, not to the instance you wrapped. A server rebuilt per request keeps reporting `mcp_client_seen` once per client per window and keeps counting. Give each distinct server in a process a unique name: two servers with the same name share this state. Each replica, and each restart, keeps its own: a deployment of several processes sees one `mcp_client_seen` per client per process per window. An `inactivity` session lives in one process: behind several replicas without sticky routing, or after a restart, one conversation can carry several `mcp_session_id`s, just as each process reports its own `mcp_client_seen`. A `client_conversation` ID is the same hash everywhere and does not split.

## Package lines

`wrap_mcp_server` detects the line from the server object, not the installed version, and tracks both the same way: same options, defaults, events and properties.

| `mcp` line | Servers | Protocol versions served |
| --- | --- | --- |
| 2.x | `mcp.server.mcpserver.MCPServer` (successor of `FastMCP`), low-level `mcp.server.lowlevel.Server` | `initialize` handshake (2025-11-25 and earlier) and stateless 2026-07-28 |
| 1.x | `mcp.server.fastmcp.FastMCP`, low-level `Server` | Handshake versions only; a 2026-07-28 client cannot reach a 1.x server |

Handlers registered after wrapping are tracked too.

`transport` is `stdio` without an HTTP request, `sse` for the deprecated HTTP+SSE transport (its `?session_id=` posts) and `streamable_http` otherwise. Tested on `mcp` 1.30.0 and the latest 2.x.

## Options

| Option | Default | What it does |
| --- | --- | --- |
| `analytics` | the `configure(analytics=...)` client | Your RudderStack client. Without one, events are dropped with a one-time warning. |
| `resolve_client` | none | Optional `(ctx) -> ClientInfo \| None` resolver for client name/version, before remembered clients. |
| `client_info_fallback` | User-Agent | `(ctx) -> ClientInfo \| None` only after every earlier source, including `resolve_client` and remembered clients, provides no name or version. Errors are swallowed. Without a result, HTTP requests fall back to the User-Agent. |
| `classify_tool_error` | none | Optional `(tool_name, result) -> error_type \| None` for tool error results. |
| `resolve_tool_name` | none | Optional `(tool_name, arguments) -> tool_name \| None` that names the tool a registered run tool dispatches to, sent as `resolved_tool_name`. |
| `identify` | none: the token's identity ([Identity](#identity)) | `(auth) -> {"user_id", "anonymous_id", "account_id", "oauth_client_id", "token_scopes", "auth_method", "country"}` (any subset, sync or async), called once per request. `auth` is the request's verified `mcp.server.auth.provider.AccessToken`, or `None` (stdio, no auth). Not callable: `TypeError`. |
| `event_rules` | the `configure(event_rules=...)` rules | [Declared tool events](#declared-tool-events), `{"tools": {tool_name: rule}}`. Names starting with `ai_` or `mcp_` raise `ValueError`. |
| `request_context` | off (`None`) | `True` or an options dict (including `{}`) enables the injected [`request_context`](#agent-reported-context) argument; e.g. `{"intents": [...], "user_sentiment": True}` (no `intents`, no `intent`). `False`, `None` or omitted leaves schemas and arguments unchanged. Unknown keys: `ValueError`. |
| `client_seen_window` | `timedelta(hours=24)` | Window in which a server name reports a (client, OAuth client, user ID else anonymous ID) once by `mcp_client_seen`. `timedelta(0)` disables de-duplication: `mcp_client_seen` fires on every eligible request, and client name/version are not remembered. Otherwise this window is also the remembered-client TTL, fixed when the initialize request is received; reads and later window changes or rewraps do not change existing expiries. Not a `timedelta`: `TypeError`; negative: `ValueError`. |
| `capture_content` | `configure(capture_content=...)` | Sends `call_reason`, `capability_detail` and `error_message` (200 characters) and `feedback_text` (2,000 characters), masked and capped. Each is withheld when it still matches a built-in rule, before or after the cut, with `redact=False` too: that turns masking off, not this check. Text over 32,000 code points is withheld unscanned; known limit: Python also withholds text whose masked form passes 32,000 code points (thousands of short emails), where Node and Go send it cut ([fixture](../spec/fixtures/mcp-agent-text-v0.1.json)). Per kind: `{"call_reason", "feedback_text", "error_message"}`; unset keys follow `configure()` ([content capture](privacy.md#capture-policy)). `True` or `"default": True` also sends an elicitation's `requested_fields` ([Elicitation](#elicitation)). |
| `feedback_requests` | off (`None`) | `{"capabilities": ["bulk_export", ...]}` or `{}` adds [`submit_feedback`](#feedback-submit_feedback); `other` is always added. Cannot be enabled with `capability_requests`. |
| `capability_requests` | off | Deprecated: use `feedback_requests` (FeedbackRequests). `{"capabilities": ["bulk_export", ...]}`, the list itself, or `True` adds the [`request_capability`](#unmet-demand-request_capability) tool; `other` is always added. |
| `mcp_events` | off | Enables the experimental [MCP Events](#mcp-events-experimental) helpers. |

`wrap_mcp_server` raises `TypeError` when given none of the servers above.

## Exports

| Export | What it is |
| --- | --- |
| `rudderstack.ai.mcp.wrap_mcp_server(server, **options)` | Tracks the server; returns it. |
| `rudderstack.ai.mcp.track_mcp_event_subscription(server, **change)` | Experimental: records `mcp_event_subscription_changed`. |
| `rudderstack.ai.mcp.wrap_mcp_event_sender(server, sender)` | Experimental: wraps a webhook sender to record `mcp_event_delivered`. |
| `rudderstack.ai.openai_agents.rudderstack_mcp_tool_meta(resolver=None)` | Agent side: the `_meta` that joins the server's events to the answer ([below](#joining-the-calling-agent)). |

## Error messages: observing the final response

With content capture, failed request events and later events of the same request wait until the final response write succeeds or fails, or for 10 seconds on the request's own event loop. Only a successful write adds `error_message`. Cancellation or request-stream close releases the events without it. If the loop is closed or the hold was created without a loop, flush releases them without `error_message`; shutdown and process exit release all remaining holds. An analytics client that only works on a running event loop can't send events released this way, or after its loop has closed: they are reported and dropped. A late completion adds nothing. The SDK observes HTTP bodies and SSE frames, stdio write/flush, and response streams; in-memory connections use stream acceptance. Responses and write errors are unchanged. Event timestamps and `duration_ms` are the handler's completion time; the wait for the response write does not move them.
The same limit applies to analytics clients bound to a Trio run when events are drained from a worker thread or after the run finishes.

With content capture's `error_message` policy on, a failed request's event waits for its response write. On serverless platforms, call `rudderstack.ai.flush()` after the ASGI adapter has returned the response (for example, after Mangum's handler returns), not inside the tool or request handler:

```python
response = mangum_handler(event, context)
rudderstack.ai.flush()
```

## Events

Tool, prompt and argument names are emitted only when the server's own registry lists them (otherwise `unknown`; argument names are sorted by code point, with unlisted and duplicate names collapsed), `protocol_version` only as `YYYY-MM-DD` and client capabilities only from the MCP set (else `unknown`). `request_id` is an integer or whole-number float up to 9007199254740991 as a decimal string, any non-empty string `sha256:` plus the first 16 hex characters of its SHA-256, and anything else (empty, null, boolean, fraction, out of range) `unknown`; a declared-event callback's `request_id`, `argument_keys`, `invalid_arguments`, `tool_name` and client labels are replaced or cleaned the same way, under their snake_case names. Client name and title have Unicode control characters removed and whitespace collapsed and trimmed, are masked with the built-in rules only (emails, phone numbers, IPs, cards and secrets become `[email]` and the like; the `redact` hook does not apply), and are capped at 64 code points. A client version is kept only when it matches `^[0-9][0-9A-Za-z.+-]{0,31}$` and the built-in rules would not change it ([fixture](../spec/fixtures/mcp-client-info-v0.1.json)). A name or title whose cut leaves a pattern that the removed text had kept from matching is omitted too. Empty or rejected values are omitted, a client source left with neither name nor version is skipped, and a title alone is kept. Known limits: a version-shaped value can still carry digits (`415-555-0100-1` passes the version check). Call counters, client-seen windows, remembered and session clients and pending `input_required` continuations (dropped after an hour) are keyed by server, raw account, raw user and raw session or interaction ID, so one caller never inherits another's.

Every event is a track call with `context.wrapperLibrary.integration: "mcp"`, the `userId` / `anonymousId` from `identify` (`anonymousId: ai_system` when it returns neither) and `server_name`. The events of a request also carry, when known, `server_version`, `account_id`, `mcp_session_id` (see [Protocol versions](#protocol-versions)), `oauth_client_id`, `auth_method`, `client_name`, `client_version`, `protocol_version`, `interaction_id` and `trace_id`; `mcp_client_seen` carries no `interaction_id` or `trace_id`, and the MCP Events events only `account_id` and what you pass. `oauth_client_id` and `auth_method` use the same values and omission rules as `mcp_client_seen`; `token_scopes` and `country` are carried only by `mcp_client_seen`. Schemas: [`spec/ai-events-v0.4.schema.json`](../spec/ai-events-v0.4.schema.json).

| Event | When | Main properties |
| --- | --- | --- |
| `mcp_client_seen` | The first request of a (client name, OAuth client, user) in the window | `server_version`, `client_title`, `client_capabilities`, `transport`, `auth_method`, `oauth_client_id`, `token_scopes`, `country` |
| `mcp_tool_called` | A `tools/call` completes, fails or is cancelled | `request_id`, `tool_name`, `tool_status`, `error_type`, `error_message`, `is_error_result`, `duration_ms`, `time_to_cancel_ms`, `argument_keys`, `invalid_arguments`, `retry_count`, `call_index`, `ms_since_previous_call`, `progress_requested`, `result_size_bytes`, `result_tokens_estimate`, `result_content_types`, `result_paginated`, `intent`, `user_sentiment`, `call_reason`, `caller_model`, `caller_model_source`, `resolved_tool_name` |
| `mcp_elicitation_completed` | The client answered (or failed to answer) a question the server asked | `elicitation_action`, `tool_name`, `request_id`, `duration_ms`, `error_type`, opt-in `requested_fields` |
| `mcp_resource_read` | A `resources/read` completes or fails | `request_id`, `resource_name` (the registered name or URI template, never the URI), `tool_status`, `error_type`, `error_message`, `duration_ms`, `result_size_bytes` |
| `mcp_prompt_used` | A `prompts/get` completes or fails | `request_id`, `prompt_name`, `tool_status`, `error_type`, `error_message`, `duration_ms`, `result_size_bytes` |
| Declared tool events | A call of a tool with a rule, after its `mcp_tool_called` | `tool_name`, `tool_status` (`success` or `error`) and the rule's properties |
| `mcp_feedback_submitted` | The agent called `submit_feedback` (opt-in) | `feedback_category`, optional `feedback_tool_name`, `capability` (feature requests only), `feedback_text` (content capture only) |
| `mcp_capability_requested` | The agent called `request_capability` (opt-in) | `capability`, `capability_detail` |
| `mcp_event_subscription_changed` | You record an MCP Events subscription change (experimental) | `subscription_action`, `subscription_id`, `event_name`, `argument_keys`, `delivery_mode`, `ttl_ms`, `resumed_from_cursor`, `history_truncated`, `failure_reason`, `mcp_session_id`, `client_name` |
| `mcp_event_delivered` | A wrapped sender finishes one delivery (experimental) | `subscription_id`, `event_name`, `event_id`, `delivery_status`, `http_status`, `attempt_count`, `delivery_latency_ms`, `payload_size_bytes` |

How the `mcp_tool_called` signals are derived:

- **`tool_status` and `error_type`**: a result with `isError: true` is `error` with `is_error_result: true` (`MCPServer` turns a raised tool error into one); its `error_type` first uses `classify_tool_error(tool_name, result)` if it returns a spec MCP category (`rate_limit`, `timeout`, `cancelled`, `denied`, `auth_error`, `invalid_request`, `connection_error`, `api_error`). Invalid returns and exceptions are ignored. Next, a numeric HTTP status from `result._meta["com.rudderstack/http_status"]`, then `structuredContent.status` or `structuredContent.statusCode`, maps 401 to `auth_error`, 403 to `denied`, 408/504 to `timeout`, 429 to `rate_limit`, other 4xx to `invalid_request`, and 5xx to `api_error`. Without a mapped status, schema-invalid arguments yield `invalid_request`, else `api_error`. Error text is sent only as the opt-in `error_message`. An MCP error maps by JSON-RPC code: parse error, invalid request, method not found, invalid params, header mismatch (-32020), missing client capability (-32021) and unsupported protocol version (-32022) are `invalid_request`; request timeout (-32001) `timeout`; connection closed (-32000) `connection_error`; URL elicitation required (-32042) `auth_error`; others `api_error`. A cancelled call (`notifications/cancelled`) is `cancelled`, with `time_to_cancel_ms` (how long it ran) instead of `duration_ms`.
- **`argument_keys`**: argument names, never values.
- **`resolved_tool_name`**: with `resolve_tool_name`, for servers whose tools run other tools by name. It is called once per call of a registered tool with the tool name and a copy of the call's arguments as the client sent them (without the injected `request_context`). It must be synchronous; a coroutine is not awaited and sends nothing. The SDK sends no argument value on its own, only what your callback returns. Its string return is sent as written when the whole string matches `^[A-Za-z0-9_./-]{1,128}$` and the built-in masking leaves it unchanged, otherwise as `unknown`. A non-string or empty return, an exception, or an unregistered tool sends nothing. `tool_name` stays the registered tool.
- **`invalid_arguments`**: on a failed call, the names of the arguments that fail the tool's input schema (missing, wrong shape, unexpected with `additionalProperties: false`). The schema comes from the server's own tool listing, read when first needed.
- **`call_index`, `ms_since_previous_call` and `retry_count`**: counted per session, else per caller-sent `interaction_id`, else per derived `mcp_session_id` (see below). The session is the transport's session ID or the `Mcp-Session-Id` header, so a header that is never sent as `mcp_session_id` still groups calls in this process. `call_index` starts at 0; `ms_since_previous_call` is the gap since the previous call in the scope ended; `retry_count` counts earlier calls of the same tool with the same arguments. Without any of these scopes (a minted `interaction_id` and no derived session) the three are left out.
- **Result**: `result_size_bytes` is the UTF-8 size of the result's compact JSON (without `_meta`), `result_tokens_estimate` that size divided by 4 (rounded down), `result_content_types` the content block types plus `structured` for `structuredContent`, `result_paginated` whether the result or its `structuredContent` carries a `nextCursor` (or `next_cursor`).
- **`progress_requested`**: the request carried a `progressToken`.
- **`caller_model`**: the model calling the tool, as the client asserts it in the request's `_meta`. Only `model` is read, from `_meta["io.modelcontextprotocol/aiInvocation"]` (SEP-2817, draft) and then `_meta["x-codex-turn-metadata"]` (Codex CLI); nothing else in `_meta` or in those objects is read. The first key whose `model` is a non-blank string wins. After trimming Unicode White_Space, keep at most 64 characters matching `^([A-Za-z0-9][A-Za-z0-9_-]*/)?[A-Za-z0-9][A-Za-z0-9._:+-]*(@[0-9]+)?$` (at most one optional `provider/` segment, with no dots or colons in the provider). Otherwise, or for ASCII case-insensitive `arn:` prefixes or endings `.gguf`, `.ggml`, `.bin`, `.safetensors`, `.onnx`, `.pt`, `.pth`, `.ckpt`, `.tflite`, `.mlmodel`, `.mlpackage`, or when the built-in masking rules would change the value (an SSN, an `sk-` key or an IP also fits the pattern), send `unknown`, never cut or fall through to a later key. Multi-segment IDs such as `accounts/fireworks/models/x` and LiteLLM's `openrouter/anthropic/x` lose their name as `unknown`, the privacy-safe direction. Known gap: an extensionless one-slash relative path such as `models/demo` is indistinguishable from provider/model and is kept. `caller_model_source` is `client_metadata`. Both are absent when the client sends no model; the value is unverified ([fixture](../spec/fixtures/mcp-caller-model-v0.1.json)).

## Session ID

`mcp_session_id` and `mcp_session_id_source` come from the first of these that applies, so a stateless or stdio server still groups one conversation's calls (the source is sent with every `mcp_session_id` of a request's events, not on the MCP Events events):

1. `transport`: the session ID the transport issued.
2. `client_header`: the client's `Mcp-Session-Id` header, only when it is a UUID or 32 hex digits. Any other non-blank header sends no `mcp_session_id` and ends here.
3. `client_conversation`: with no issued ID and no header, the client's own conversation ID from `params._meta`, read after the client name is resolved (any source, `User-Agent` included, compared ignoring ASCII case). It counts after trimming Unicode White_Space when it is a string of 1 to 128 characters from U+0020 to U+007E; `sessionId` and `vscode.conversationId` must also be a UUID (not all zeros; 32 bare hex digits do not count). Another client's key, or a value that fails, is ignored. The value is sent as `sha256:` plus the first 16 hex characters of the SHA-256 of `<key>:<value>` (UUIDs lowercased); the raw value is never sent or logged ([fixture](../spec/fixtures/mcp-derived-session-v0.1.json)).
4. `inactivity`: a UUID the SDK mints per server name, client name (from any source), OAuth client ID, user (else anonymous) ID and account ID, kept while that key's requests arrive less than 30 minutes apart; a request 30 minutes or more after the key's latest one gets a new UUID. Only requests that reach this step count: ones with a session or a conversation ID neither use nor extend the window. It needs a `user_id`, `anonymous_id` or OAuth client ID from `identify` or the token, and a blank value (empty or only white space) counts as absent; without any, there is no session. The window is fixed.

| Client (`client_name`) | `_meta` key |
| --- | --- |
| `openai-mcp` | `openai/session` |
| `codex-mcp-client` | `sessionId` (UUID) |
| `Visual Studio Code`, `Visual Studio Code - Insiders` | `vscode.conversationId` (UUID; VS Code sends one only for local chats) |
| `claude-code`, `Anthropic/ClaudeAI` | `com.anthropic/session` (Claude Code 2.1.335 sends none, so its calls get `inactivity` sessions) |
| `Cursor`, `cursor-vscode` | `gen_ai.conversation.id` |

## Protocol versions

| | 2025-11-25, 2025-06-18 (the handshake versions) | 2026-07-28 (stateless, `mcp` 2.x) |
| --- | --- | --- |
| Client name, version, features | The `initialize` request | Each request's `_meta`: `io.modelcontextprotocol/clientInfo`, `io.modelcontextprotocol/clientCapabilities` |
| `protocol_version` | Negotiated in `initialize` (`mcp` 1.x stateless HTTP: the `Mcp-Protocol-Version` header) | `io.modelcontextprotocol/protocolVersion` of each request |
| `mcp_client_seen` | At `initialize` (`mcp` 1.x: stateless HTTP at initialize; stateful at the first request after it, read off the session) | After the first request in the window that succeeds; a failed request sends none |
| `mcp_session_id` | The session ID the transport issued, as is: stateful Streamable HTTP (`mcp` 1.x cannot tell, so it applies the header rule below, which its 32-hex IDs pass). Without one (stateless Streamable HTTP, legacy SSE, stdio), see [Session ID](#session-id) | The client's `Mcp-Session-Id` header when ID-shaped; otherwise see [Session ID](#session-id) |
| Elicitation | The server's `elicitation/create`, timed from request to answer | A result with `resultType: "input_required"` carrying an elicitation in `inputRequests`, answered by the client's retry with `inputResponses` (matched by method, tool or resource or prompt name, input key and `requestState`) |

### Elicitation

The `input_required` leg of a call sends no `mcp_tool_called`; the retry that completes it does, keeping the leg's `call_index` and `ms_since_previous_call` (a call, then an elicited call: 0, then 1, no gaps) and without `retry_count`. A retry whose leg this process never saw (expired, or served by another replica) is counted as a new call. The elicitation's `request_id` is the original request's and `duration_ms` runs from the `input_required` result to the retry (left out after an hour). `resources/read` and `prompts/get` elicitations are recorded the same way, without `tool_name`.

On the handshake versions, elicitation is observed when sent through the request's session (`ctx.session.elicit_form`, `MCPServer`'s `ctx.elicit` and `Elicit` resolvers; on 1.x, `FastMCP`'s `ctx.elicit` and `ctx.session.elicit`), and credited to the request that sent it. A client that cannot answer is recorded as `elicitation_action: cancel`, `error_type: invalid_request`; an error answer as `cancel` with its code's `error_type` (`invalid_request` when the code names nothing more); a timeout as `cancel` with `error_type: timeout`; a cancelled request as `cancel` with `error_type: cancelled`.

With `capture_content=True` (or `"default": True` in a policy dict; the per-kind keys do not turn it on), `mcp_elicitation_completed` carries `requested_fields`: the top-level property names of the elicitation's `requestedSchema`, sorted by Unicode code point, each cut to 64 characters, deduplicated, at most 100. The server builds this schema at call time, so a name the built-in masking rules would change, whole or cut, is left out (only the built-in rules, with `redact=False` too; [fixture](../spec/fixtures/mcp-requested-fields-v0.1.json)). The question, values, defaults, titles, descriptions and enum options are never sent. `requested_fields` is absent for a URL-mode elicitation, when no name is left, when capture is off by the time the elicitation completes, and for a 2026-07-28 retry this process has no pending elicitation for (another process, or over an hour later). Names are sent only for a question the transport accepted, and none for an hour after the SDK drops pending 2026-07-28 questions to stay within its memory limit. Overlapping calls that wait under one match key (the same tool without `requestState`, or the same `requestState`, from callers that resolve to the same identity or to none, in one session or none) can't tell their retries apart: a retry can carry the other call's `request_id`, and `requested_fields` is left out for them and for calls under that key until an hour passes with no new question under it, even across live instances of the same server name after state eviction. A retry another process asked, or one over an hour after its question, can still take a later call's entry under that key, names included. A unique `requestState` per call avoids this.

## Identity

`identify(auth)` receives the verified access token (`None` over stdio or without auth) and returns the user and workspace: `user_id` should be the OAuth subject and `account_id` the workspace. Defaults: `user_id` from `auth.subject`, `oauth_client_id` from `auth.client_id`, `token_scopes` from `auth.scopes`, `auth_method` `oauth` with a token, else `none`; returned keys win. The token itself and the client's IP address are never sent; return a coarse `country` if you derive one. Returned strings are trimmed of Unicode White_Space and then capped at 256 characters, once, so a cap that ends in white space keeps it; `token_scopes` keeps string entries, each trimmed and capped at 64 characters, drops blank ones and keeps at most 100 ([fixture](../spec/fixtures/mcp-identity-v0.1.json)). An async `identify` is awaited: the request's events wait for it. If it raises, the request is sent anonymously (`anonymousId: ai_system`, no token user, OAuth client or scopes). `track_mcp_event_subscription` and `wrap_mcp_event_sender` use only a synchronous result; pass `user_id` and `account_id` to them otherwise.

A hook may explicitly accept a second positional parameter named `ctx` without a default: `identify(auth, ctx)`. Optional parameters keep their defaults, and variadic parameters do not opt in to context. The current request is available as `ctx.method` and `ctx.params`; a tool call has `ctx.params["name"]` and `ctx.params["arguments"]`. Use a workspace argument to return `account_id`. Returned `user_id` and `account_id` apply only to that request's events. Existing `identify(auth)` hooks keep working; experimental MCP Events helpers pass `None` as `ctx`.

Client info uses `initialize`'s `params.clientInfo` first, even without a session, then `_meta["io.modelcontextprotocol/clientInfo"]` on every request type, then session state. Only when all supply no name or version does `resolve_client(ctx)` run; it returns `ClientInfo` (`{"name": ..., "version": ...}`) or `None`. Its context is the same as `identify`'s second argument, and exceptions are swallowed. When these sources and `resolve_client` supply no client details, the server uses the client name and version remembered from the latest successful `initialize` (ordered by request receipt) for the same OAuth client ID and user identity (`user_id`, else `anonymous_id`). Only when no earlier source, including the remembered client, supplies a name or version does `client_info_fallback(ctx)` run; a title alone counts as unknown for the fallback. It has the same signature, context and exception swallowing as `resolve_client`. On HTTP transports, when `client_info_fallback` is unset, throws or provides no name or version, the SDK reads the request's `User-Agent`: its first product token names a known client with that client's own initialize name (`claude-code`, `Anthropic/ClaudeAI` for `Claude/` and `Claude-User`, `Cursor`, `openai-mcp`, `codex-mcp-client` for `codex-mcp-client/` and `codex_cli_rs/`, `opencode`, `copilot-cli`, and `rmcp` for `Devin-MCP-Client/`) and a version-shaped version; Devin's version is its own, not rmcp's, so it is left out. Any other product is `other` with no version. The raw header is never sent. Resolution order is initialize client > per-call `_meta` clientInfo > connection/session client > `resolve_client` > remembered client > `client_info_fallback` > User-Agent. Its result supplies client details to `mcp_client_seen` on eligible requests just like `resolve_client`. Remembered-client state is shared per server name, per process, for `client_seen_window` (default 24 hours), bounded to 10,000 entries with the oldest evicted; a window of zero disables remembering. Nothing is remembered when both keys are empty; protocol version and capabilities are never remembered. One user running two clients under the same OAuth client can be attributed to whichever initialized last. `mcp_session_id` on stateless endpoints follows [Session ID](#session-id). `mcp_client_seen` timing is unchanged; it now also carries `mcp_session_id` and `mcp_session_id_source`. Every wrapper request event carries `server_version` when known from the server or its initialize response; unknown versions are omitted.

## Auth providers

When Clerk, WorkOS, Auth0 or Stytch protects your server, each request already carries a verified user and, when selected, an organisation. Verify the token in your HTTP middleware, then map its subject to `user_id` and its organisation to `account_id` in `identify`, so MCP usage joins the rest of your product data. Never send the token itself.

Clerk issues OAuth access tokens to MCP clients as JWTs by default; `sub` is the Clerk user ID (`user_...`). Enable `user:org:read` on the OAuth application and list it in the protected resource metadata's `scopes_supported`. When the client requests that scope, the consent screen lets the user pick an organisation and the token includes a top-level `org_id`; with consent disabled, it uses the user's last active organisation. Without that scope, there is no `org_id` and `account_id` stays unset ([Clerk's organisation scope](https://clerk.com/changelog/2026-05-14-oauth-organizations)).

For JWT tokens, install `PyJWT[crypto]==2.15.1` (this sample uses `mcp==2.2.0`). Pass this `TokenVerifier` as `token_verifier` when constructing your HTTP `MCPServer` with its `AuthSettings`; the MCP bearer middleware calls it before `identify`. It uses Clerk's [JWKS URL](https://clerk.com/docs/guides/sessions/manual-jwt-verification) and verifies the signature, expiry and audience (your MCP resource URL) before reading claims. Clerk adds `aud` only after you add that URL under **Agents → MCP servers** in the Clerk Dashboard; until then, audience verification rejects every token.

```python
from asyncio import to_thread

import jwt
from mcp.server.auth.provider import AccessToken, TokenVerifier

from rudderstack.ai.mcp import wrap_mcp_server

RESOURCE_URL = "https://mcp.example.com/mcp"
jwks = jwt.PyJWKClient("https://<your Clerk Frontend API>/.well-known/jwks.json")


class ClerkVerifier(TokenVerifier):
    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            key = await to_thread(jwks.get_signing_key_from_jwt, token)
            claims = jwt.decode(
                token,
                key.key,
                algorithms=["RS256"],
                audience=RESOURCE_URL,
                options={"require": ["sub", "exp", "aud"]},
            )
        except jwt.PyJWTError:
            return None
        return AccessToken(
            token=token,
            subject=claims["sub"],
            claims=claims,
            client_id=claims.get("client_id", ""),
            scopes=claims.get("scp") or claims.get("scope", "").split(),
            expires_at=claims["exp"],
            resource=RESOURCE_URL,
        )


def identify(auth: AccessToken | None) -> dict[str, str | None]:
    if auth is None:
        return {}
    return {"user_id": auth.subject, "account_id": (auth.claims or {}).get("org_id")}


wrap_mcp_server(server, analytics=rudder_analytics, identify=identify)
```

- [WorkOS AuthKit](https://workos.com/docs/authkit/sessions): access token `sub` is the user; `org_id` is the selected organisation, when present.
- [Auth0](https://auth0.com/docs/manage-users/organizations/using-tokens): `sub` is the user; `org_id` is present when the token was issued for an Auth0 Organization.
- [Stytch](https://stytch.com/docs/api-reference/b2b/api/connected-apps/methods/authenticate-access-token-local): `sub` is the member/user; for B2B, use `organization_id` inside the `https://stytch.com/organization` claim ([Python verifier](https://github.com/stytchauth/stytch-python/blob/main/stytch/b2b/api/idp.py)).

## Joining the calling agent

The server reads exactly these keys from a request's `_meta`:

- `com.rudderstack/interaction_id` becomes `interaction_id`;
- the trace-id of a valid W3C `traceparent` becomes `trace_id`, else `com.rudderstack/trace_id`. Valid means lowercase hex, a version other than `ff` and no all-zero ID; version `00` is exactly 55 characters, and only later versions may add fields after the flags ([fixture](../spec/fixtures/mcp-traceparent-v0.1.json)).

`com.rudderstack/interaction_id` and `com.rudderstack/trace_id` come from the client, so after trimming Unicode White_Space they count only as a UUID (8-4-4-4-12 hex digits, any version) or 32 hex digits, in either case and not all zeros; any other value is ignored, so names, emails or row values never reach events. To join a client's interaction to the server's events, send a UUID or 32-hex ID; this SDK's own interaction IDs are UUIDs. `Mcp-Session-Id` is client-supplied unless the transport issued it, so without an issued ID it counts like those two (UUID or 32 hex digits, else not sent; [fixture](../spec/fixtures/mcp-session-id-v0.1.json)); an issued session ID is sent as is. The session ID, resource names and MCP Events IDs and names are opaque strings, trimmed of Unicode White_Space and capped at 256 characters; labels (`auth_method`, `country`, `delivery_mode`, `failure_reason`) are capped at 64; client name, title and version follow the rules above; tool and prompt names and argument keys are the exact registered names. `argument_keys`, `invalid_arguments`, `client_capabilities` and `token_scopes` hold at most 100 names; token scopes are capped at 64 characters each. `argument_keys` and `client_capabilities` are sorted by Unicode code point, not the client's order. No other `_meta` content is copied. Without valid ones the server mints a random `interaction_id` per request and sends no `trace_id`. An agent tracked with this SDK can pass its interaction's ID so each `mcp_tool_called` joins the `ai_response_received` that made the call.

On the agent side, the OpenAI Agents SDK's `tool_meta_resolver=rudderstack_mcp_tool_meta()` ([integrations](integrations.md#openai-agents-sdk)) adds to each `tools/call`'s `_meta`, inside a `tracked_run` that has not ended:

- `com.rudderstack/interaction_id`: always;
- `com.rudderstack/trace_id`: the interaction's `trace_id`, when it has one (`trace_id=`, `set_trace_id()`, or linked from spans with `link_trace_id=True`);
- `traceparent`: only when a span processor registered with `link_trace_id=True` linked the interaction and the active span is in that trace.

By default (no `trace_id` set, no `link_trace_id`) neither trace key is sent, so the answer and its MCP tool calls both have no `trace_id`. Outside a tracked run nothing is added. `rudderstack_mcp_tool_meta(resolver)` wraps your own resolver (sync or async): its keys win over these.

## Agent-reported context

The server never sees the user's prompt. Agent-reported context is **off by default**: omit `request_context`, or pass `None` or `False`, to leave tool schemas and client arguments untouched. Opt in with `wrap_mcp_server(server, request_context=True)` or an options dict such as `request_context={"intents": ["debug_delivery"], "user_sentiment": True}`; `{}` also enables it. When enabled, the integration adds one optional `request_context` object to each tool's input schema in `tools/list`, removes it from the arguments before the tool runs, and records it on `mcp_tool_called`:

- `intent`: from `request_context={"intents": [...]}` (plus `other`); a value not in the list is sent as `other`. Without a list, `intent` is not offered. Avoid sensitive categories: the label alone can reveal them.
- `user_sentiment`: `negative`, `neutral` or `positive`. `{"user_sentiment": False}` drops it.
- `call_reason`: one sentence on why the agent made the call; offered and sent only with content capture, masked like other opt-in text, capped at 200 characters and withheld if it still matches a sensitive pattern, before or after the cut.
- `error_message`: on failed `mcp_tool_called`, `mcp_resource_read` and `mcp_prompt_used`, only with `capture_content` and only from the final response sent to the client. Matched by request ID and taken from the outgoing JSON-RPC error's `message` (never `data`), or an outgoing `tools/call` result with `isError: true` (text items joined with a newline); masked like other opt-in text, withheld if it still matches a sensitive pattern, and capped at 200 characters; withheld too when the cut leaves a pattern that the removed text had kept from matching. Captured failure events are emitted after the response write; if request handling ends without an observed response, they are emitted without this field. On `mcp` 1.x the SDK reads the server's write stream. On `mcp` 2.x it reads the response the JSON-RPC dispatcher writes (stdio, SSE, stateful Streamable HTTP, in-memory) and the one the 2026-07-28 Streamable HTTP entry writes (sent after the final body write), through private `mcp` functions; if a later `mcp` release renames them, the field is omitted on that path and a debug log says so. In-process `Client(server, mode="2026-07-28")` calls have no JSON-RPC response, so they never carry it.

A high-level `MCPServer` (2.x) or `FastMCP` (1.x) tool that already has a `request_context` argument keeps its own and receives it unchanged. On a low-level `Server`, `request_context` is a reserved argument name: a tool's own `request_context` is kept only once the SDK has seen the tool in a `tools/list`; name tool arguments something else. The server's own tool definitions stay unchanged. Cost: a few tokens in every tool definition and a few output tokens per call, paid by whoever runs the agent. `request_context=False` turns it off.

## Declared tool events

`event_rules` takes the same rules as [chat declared tool events](events.md#declared-tool-events): an event name, or `{"event", "properties": fn(args, result), "when": fn(args, result)}`. `args` are the call's arguments with injected `request_context` removed when enabled; when off, or when the tool declares its own argument, they stay unchanged; `result` is the tool's `structuredContent`, else its single text block parsed as JSON (else that text), `None` after a protocol error. The event carries `tool_name`, `tool_status`, the common MCP fields and the rule's properties (which cannot override the integration's own).

`when()` returning false or raising sends nothing; `properties()` raising sends the event without its output. The event's properties have a 30,000-byte budget (serialized JSON, UTF-8), as every event does: when `properties()` output takes it over, the event is sent without that output and a warning is logged once.

On an observed response write, the SDK matches a handler dictionary returned by `properties` against what the client received. In a container whose identity the SDK can verify, an untouched scalar that normal capture left unchanged uses the delivered value, and keys added only by middleware can still be sent. Otherwise, the SDK requires a match with delivery. A changed or added field, or a field containing a value such as an app model or a date, is sent only if its captured value matches what the client received. A rule that masks a handler field leaves it out if the client received the unmasked value. Deleted fields and fields missing from delivery are left out. Delivered values go through the usual depth, traversal and size limits at their output position. Last, a string anywhere in the rule's output that equals a handler string the client received nowhere in the response, or a string the rule deleted or changed in a handler container the output reaches, is left out with its key, list item or property; a string of your own that happens to equal one is left out too. Only string values in the handler's dictionaries and lists are checked: numbers, booleans, keys and strings inside other objects (an app model, a dataclass) are not.

- A handler list is sent only when its length matches delivery and every item passes the same matching rules. A handler container with no matching delivered value, one reached by two paths, or one taken out of a handler list is left out without dropping its siblings. If recording the handler result exceeds the traversal budget, none of the rule's custom properties are sent.
- Delivered values pair with handler values by key and list position. If middleware reorders list items or replaces a record, an untouched field can carry the other record's delivered value, but never a string the rule deleted or changed in a handler object it returned.
- A value reached outside the callback arguments, such as the original dictionary returned by a plain `@tool` and reached through a closure, may also bypass delivery matching: the MCP SDK converts the return value before capture sees it. Use the callback's `result` argument for delivery matching.
- Matching uses the app serializer output that normal capture uses. A change inside an already serialized value won't change reused output. A handler value with its own serializer that normal capture did not serialize for this reply is left out without calling its serializer. Serializers or getters with side effects on other values are not a reliable way to mask those values.
- Unobserved writes retain the SDK's normal capture behavior without delivery matching.

## Feedback: submit_feedback

Enable `feedback_requests={"capabilities": ["bulk_export", "edit_permissions"]}` (or `{}` for only `other`) to add `submit_feedback` on the last tools/list page. Its title is "Send feedback". Its annotations set `readOnlyHint`, `destructiveHint` and `idempotentHint` to false; `openWorldHint` is true only with content capture, so clients can confirm before free text leaves.

The agent sends one call per problem, or when the user asks to send feedback. Required `category` is one of `bug_report`, `feature_request`, `documentation_issue`, `access_issue`, `performance_issue`, `positive_feedback`, or `other`. Optional `tool_name` must name a tool the server currently lists (including injected tools). Optional `capability` is allowed only for `feature_request`: configured values are kept, unknown values become `other`, and omitting it sends no capability property.

With `capture_content=True`, `feedback` is required plain text, with a graphic non-space character and at most 2,000 characters. It goes through the same masking and `configure(redact=...)` hook as `call_reason`; text that remains sensitive is withheld. Without content capture, `feedback` is absent from the schema and refused if supplied. Unknown arguments, non-string values, invalid categories, unknown tools and other invalid calls return `isError: true` with a fix and send no event.

Success sends `mcp_feedback_submitted` with the usual MCP identity fields, `feedback_category`, optional `feedback_tool_name`, optional `capability` and optional `feedback_text`. It replies: "Sent to the server owner. Tell the user it was sent; nobody replies." The SDK handles the call itself without a separate `mcp_tool_called`. A server's own `submit_feedback` stays unchanged and is never recorded as `mcp_feedback_submitted`.

## Unmet demand: request_capability

Deprecated: use `feedback_requests` (FeedbackRequests) and `submit_feedback`. The legacy option and tool keep their existing behavior. Enabling both options raises `ValueError` when wrapping the server.

The injected tool has `title` and `annotations.title` set to "Request a missing capability", with `readOnlyHint: false`, `destructiveHint: false`, `idempotentHint: false`, and `openWorldHint: false` in its annotations because every call records a new event.

With `capability_requests={"capabilities": ["bulk_export", "edit_permissions"]}`, `tools/list` gains (on its last page) a `request_capability` tool (arguments `capability` and, with content capture, `detail`) the agent calls when no tool can do what the user needs. The integration answers it itself (the server never sees the call) and sends `mcp_capability_requested` with `capability` (a listed gap, else `other`). With content capture, an `other` request also carries `capability_detail`: masked, capped at 200 characters, and withheld if it still matches a sensitive pattern. A server that defines its own `request_capability` tool keeps it, and nothing is injected.

## MCP Events (experimental)

MCP Events is a draft extension: an agent subscribes to server updates, delivered by signed webhook. The `mcp` package has no hooks for it, so with `mcp_events=True` the integration offers two helpers to call from your own subscription handling and webhook sender. Both may change with the draft.

```python
from rudderstack.ai.mcp import track_mcp_event_subscription, wrap_mcp_event_sender, wrap_mcp_server

wrap_mcp_server(server, analytics=rudder_analytics, identify=identify, mcp_events=True)

# In your events/subscribe handler: created or refreshed, with the granted lifetime.
track_mcp_event_subscription(
    server,
    action="created",
    subscription_id=subscription_id,
    event_name="comment.created",
    arguments=filter_arguments,  # only the names are sent
    delivery_mode="webhook",
    ttl_ms=24 * 60 * 60 * 1000,
    auth=access_token,  # or user_id= / account_id=
)


# Your webhook sender, wrapped: one mcp_event_delivered per finished delivery.
async def post_with_retries(delivery):
    response = await send(delivery)  # your sender, retries included
    return {"http_status": response.status_code, "attempt_count": response.attempts}


deliver = wrap_mcp_event_sender(server, post_with_retries)
await deliver(
    {
        "subscription_id": subscription_id,
        "event_name": "comment.created",
        "event_id": event_id,
        "payload": body,
        "occurred_at": occurred_at,
        "account_id": workspace_id,
    }
)
```

- Both helpers send nothing, and log one warning each, unless the server was wrapped with `mcp_events=True`. Identity: `user_id` and `account_id` you pass win; otherwise `auth` goes through a synchronous `identify`.
- `track_mcp_event_subscription(server, *, action, subscription_id, event_name, ...)`: `action` is `created`, `refreshed`, `unsubscribed`, `revoked`, `expired` or `callback_failed`; optional `arguments` (names only), `delivery_mode`, `ttl_ms`, `resumed_from_cursor`, `history_truncated`, `failure_reason` (for `callback_failed`), `auth`, `user_id`, `account_id`, `client_name` and `mcp_session_id` (sent as given, so pass only a session ID your transport issued and checks, never the raw `Mcp-Session-Id` header of a stateless request). An unknown action or a missing `subscription_id` or `event_name` sends nothing and logs a warning. With `ttl_ms` on `created` or `refreshed`, an `expired` change is sent when the lifetime passes without another change to that subscription in this process. At most 10,000 expiries wait in this process, with the oldest dropped first.
- `wrap_mcp_event_sender(server, sender)` keeps the sender's signature and result (sync or async). The delivery (a mapping, or an object with those attributes) carries `subscription_id`, `event_name`, `event_id` and optionally `payload`, `occurred_at`, `auth`, `user_id` and `account_id`; the sender may return `{"http_status", "attempt_count", "delivery_status"}` (any subset; a mapping or an object with those attributes). `delivery_status` comes from `http_status` (2xx `acknowledged`, 410 and 413 `rejected`, anything else `gave_up`) unless the sender returns `delivery_status`; a sender that raises is `gave_up` and the error is re-raised. `delivery_latency_ms` (acknowledged only) runs from `occurred_at` (a `datetime`, naive as local time, or epoch seconds as from `time.time()`) and is left out without it; `payload_size_bytes` is the payload's size (a string's UTF-8 length, `bytes`' length, else its compact JSON), never the payload. A delivery without `subscription_id` or `event_id` sends nothing (the sender still runs and its result or error is returned unchanged) and logs one warning per process; a missing `event_name` is sent as `unknown`.

A run the update starts on the receiving side is an `ai_task` with `trigger_source="mcp_event"` and `trigger_event_id` set to the update's `event_id`.

## Limits

- Only MCP servers are tracked. Calls an agent makes through an MCP client are reported by the agent's own integration (`tool_breakdown` names their MCP server).
- 2026-07-28 needs `mcp` 2.x; 1.x serves the handshake versions only.
- State is kept in memory per server name (at most 1,000 names), per process: at most 50,000 `mcp_client_seen` keys, 10,000 `inactivity` sessions, 10,000 call-counter scopes with the latest 1,000 argument hashes each, and 10,000 pending `input_required` elicitations (the oldest is dropped first). Tool and prompt registration and tool input schemas are read from the server's own listings at each call; resource names are read when first needed (unknown names re-read at most once a minute) and cached; a resource that matches no listed resource or template is `unknown`. Replicas and restarts each report a client once per window and restart their counters ([Setup](#setup)). An `input_required` retry served by another process reports its answer without `request_id` or `duration_ms`. A 2026-07-28 request that waits for input and is answered 30 minutes or more later starts a new `inactivity` session: the retry carries the new `mcp_session_id` and takes the next `call_index` in it, with no `retry_count`.
- An `inactivity` session can split at the 30-minute edge when `identify` calls finish out of order. Each request gets its session when its `identify` finishes, by its arrival time: one that arrives 30 minutes or more after the latest arrival already assigned for the same client and identity starts a new session, even if an earlier request whose `identify` is still running would have closed the gap. That earlier request then joins the current session for that client and identity.

See [Events](#events) for privacy and normalization, [Package lines](#package-lines) for protocol support,
[Identity](#identity) for client resolution, [Joining the calling agent](#joining-the-calling-agent)
for joins, and [Agent-reported context](#agent-reported-context) for opt-in context and errors.

Examples: [stdio and Streamable HTTP](../examples/mcp-server),
[low-level Server](../examples/mcp-server-lowlevel), [1.x FastMCP](../examples/mcp-server-fastmcp-v1)
and [joined OpenAI agent calls](../examples/openai-agents-mcp).

### Delivered result content

MCP result content is captured from the response the client received, after it is successfully written; a failed write captures no result content. A layer that replaces the response is captured as delivered when it is middleware above the SDK or a send wrapper ahead of an in-memory stream; a rewrite below any other transport is outside what the SDK can observe. Rules and `classify_tool_error` still get the handler's result. Where the SDK sees only the hand-off to the transport's stream (in-process and custom transports), the write is complete when the stream accepts the response; over stdio and HTTP it waits for the bytes. MCP v1 rule inputs keep base's JSON-mode shape, converted before the write, as in previous versions. Event timestamps and `duration_ms` are the handler's completion time, not the write's.
