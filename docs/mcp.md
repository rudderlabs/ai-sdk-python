# MCP server reference

`rudderstack.ai.mcp` needs the official `mcp` package: the `mcp` extra (`pip install "rudderstack-ai[mcp]"`) allows `mcp>=1.30.0,<3`, so an app already on 1.x keeps it. The module itself imports without it. The Node.js SDK's `wrapMcpServer` has the same options (camelCase there) and sends the same events.

`wrap_mcp_server(server, ...)` returns the server and tracks it on either line of the package, detected from the object:

- `mcp` 2.x: an `mcp.server.mcpserver.MCPServer` (the successor of `FastMCP`) or a low-level `mcp.server.lowlevel.Server`. One middleware is appended to `server.middleware`.
- `mcp` 1.x: an `mcp.server.fastmcp.FastMCP` or a 1.x low-level `Server`. 1.x has no middleware, so each request handler the server dispatches to runs through the same one (handlers registered after wrapping included). Same events, options and payloads.

Call it once, before serving; wrapping again replaces the options and keeps the state (see [Limits](#limits)). Tools, resources and prompts stay untouched, and tracking never changes a request's outcome: a failure inside it is logged at debug level and the request goes on. Flush the RudderStack client when the process stops (after `server.run("stdio")` returns; in the HTTP app's lifespan shutdown, as [`examples/mcp-server`](../examples/mcp-server/server.py) does).

## Options

| Option | Default | |
| --- | --- | --- |
| `analytics` | the `configure(analytics=...)` client | Your RudderStack client. |
| `identify` | the token's identity | `(auth) -> {"user_id", "anonymous_id", "account_id", "oauth_client_id", "token_scopes", "auth_method", "country"}` (any subset, sync or async), called once per request. `auth` is the request's verified `mcp.server.auth.provider.AccessToken`, or `None` (stdio, no auth). |
| `event_rules` | the `configure(event_rules=...)` rules | Declared tool events, `{"tools": {tool_name: rule}}`. Names starting with `ai_` or `mcp_` raise `ValueError`. |
| `request_context` | on | `{"intents": [...], "user_sentiment": True}` for the injected `request_context` argument; `False` turns it off. |
| `client_seen_window` | `timedelta(hours=24)` | Window in which a (client, OAuth client, user) is reported once by `mcp_client_seen`, per server name, per process ([Limits](#limits)). |
| `capture_content` | `configure(capture_content=...)` | Sends `call_reason` and `capability_detail`, masked and capped at 200 characters. |
| `capability_requests` | off | `{"capabilities": ["bulk_export", ...]}` (or the list, or `True`) adds the `request_capability` tool. |
| `mcp_events` | off | Enables the experimental [MCP Events](#mcp-events-experimental) helpers. |

## Events

Every event is a track call with `context.wrapperLibrary.integration: "mcp"` and, when known, `server_name`, `account_id`, `mcp_session_id`, `client_name`, `client_version`, `protocol_version`, `interaction_id` and `trace_id`. Schemas: [`spec/ai-events-v0.3.schema.json`](../spec/ai-events-v0.3.schema.json).

| Event | When |
| --- | --- |
| `mcp_client_seen` | The first request of a (client name, OAuth client, user) in the window (on 2026-07-28, once that request succeeded): `server_version`, `client_title`, `client_capabilities`, `transport`, `auth_method`, `oauth_client_id`, `token_scopes`, `country` |
| `mcp_tool_called` | A `tools/call` completes, fails or is cancelled |
| `mcp_elicitation_completed` | The client answered (or failed to answer) a question the server asked: `elicitation_action`, `tool_name`, `request_id`, `duration_ms`, `error_type` |
| `mcp_resource_read` | A `resources/read` completes or fails: `resource_name` is the registered name or URI template, never the URI |
| `mcp_prompt_used` | A `prompts/get` completes or fails: `prompt_name` |
| Declared tool events | A call of a tool with a rule: `tool_name`, `tool_status` and the rule's properties |
| `mcp_capability_requested` | The agent called `request_capability` (opt-in) |
| `mcp_event_subscription_changed`, `mcp_event_delivered` | Experimental, from the MCP Events helpers |

How the `mcp_tool_called` signals are derived:

- **`tool_status` and `error_type`**: a result with `isError: true` is `error` with `is_error_result: true` (`MCPServer` turns a raised tool error into one); its `error_type` is `invalid_request` when arguments failed the schema, else `api_error`. An MCP error maps by JSON-RPC code: parse error, invalid request, method not found and invalid params are `invalid_request`, request timeout `timeout`, connection closed `connection_error`, others `api_error`. A cancelled call (`notifications/cancelled`) is `cancelled` with `time_to_cancel_ms`.
- **`argument_keys`**, **`invalid_arguments`**: argument names, never values; like `client_capabilities` and `token_scopes`, at most 100 names of at most 64 characters each.
- **`invalid_arguments`**: on a failed call, the names of the arguments that fail the tool's input schema (missing, wrong shape, unexpected with `additionalProperties: false`). The schema comes from the server's own tool listing.
- **`call_index`, `ms_since_previous_call` and `retry_count`**: counted per `mcp_session_id`, else per caller-sent `interaction_id`. `call_index` starts at 0; `ms_since_previous_call` is the gap since the previous call in the scope ended; `retry_count` counts earlier calls of the same tool with the same arguments (a SHA-256 hash of their canonical JSON). See [Limits](#limits) for where this state lives. With a minted `interaction_id` the three are left out.
- **Result**: `result_size_bytes` is the UTF-8 size of the result's compact JSON (without `_meta`), `result_tokens_estimate` that size divided by 4 (rounded down), `result_content_types` the content block types plus `structured` for `structuredContent`, `result_paginated` whether the result or its `structuredContent` carries a `nextCursor` (or `next_cursor`). Never the result.
- **`progress_requested`**: the request carried a `progressToken`.

## Protocol versions

`mcp` 2.x serves both columns. `mcp` 1.x serves the handshake versions only (2025-11-25, 2025-06-18 and older); a 2026-07-28 client cannot reach a 1.x server.

| | 2025-11-25, 2025-06-18 (the handshake versions) | 2026-07-28 (stateless) |
| --- | --- | --- |
| Client name, version, features | The `initialize` request | Each request's `_meta`: `io.modelcontextprotocol/clientInfo`, `io.modelcontextprotocol/clientCapabilities` |
| `protocol_version` | Negotiated in `initialize` | `io.modelcontextprotocol/protocolVersion` of each request |
| `mcp_client_seen` | At `initialize` (`mcp` 1.x: at the first request after it, read off the session) | After the first request in the window that succeeds; a failed request sends none |
| `mcp_session_id` | The `Mcp-Session-Id` (Streamable HTTP) | Absent |
| Elicitation | The server's `elicitation/create`, timed from request to answer | A result with `resultType: "input_required"` carrying an elicitation in `inputRequests`, answered by the client's retry with `inputResponses` (matched by `requestState` and input key) |

The `input_required` leg of a call sends no `mcp_tool_called`; the retry that completes it does, with the first leg's `call_index` and without `retry_count`. The elicitation's `request_id` is the original request's and `duration_ms` runs from the `input_required` result to the retry. A client that cannot answer an elicitation is recorded as `elicitation_action: cancel`, `error_type: invalid_request`; a timeout as `cancel` with `error_type: timeout`.

`transport` is `stdio` without an HTTP request, `sse` for the deprecated HTTP+SSE transport (its `?session_id=` posts) and `streamable_http` otherwise.

## Identity

`identify(auth)` receives the verified access token (`None` over stdio or without auth) and returns the user and workspace: `user_id` should be the OAuth subject and `account_id` the workspace. Defaults: `user_id` from `auth.subject`, `oauth_client_id` from `auth.client_id`, `token_scopes` from `auth.scopes`, `auth_method` `oauth` with a token, else `none`. The token itself and the client's IP address are never sent; return a coarse `country` if you derive one. If `identify` raises, the request (or MCP Events call) is sent anonymously: `anonymousId: ai_system`, without the token's user, OAuth client or scopes.

## Joining the calling agent

The server reads exactly these keys from a request's `_meta`:

- `com.rudderstack/interaction_id` becomes `interaction_id`;
- the W3C `traceparent` trace-id becomes `trace_id`, else `com.rudderstack/trace_id`.

Values are opaque strings capped at 256 characters; no other `_meta` content is copied. Without them the server mints a random `interaction_id` per request and sends no `trace_id`. An agent tracked with this SDK can pass its interaction's ID so each `mcp_tool_called` joins the `ai_response_received` that made the call.

## Agent-reported context

The server never sees the user's prompt. To learn why a tool was called, the integration adds one optional `request_context` object to each tool's input schema in `tools/list`, removes it from the arguments before the tool runs, and records it on `mcp_tool_called`:

- `intent`: from `request_context={"intents": [...]}` (plus `other`); a value not in the list is sent as `other`. Without a list, `intent` is not offered. Avoid sensitive categories: the label alone can reveal them.
- `user_sentiment`: `negative`, `neutral` or `positive`. `{"user_sentiment": False}` drops it.
- `call_reason`: one sentence on why the agent made the call; offered and sent only with content capture, masked like other opt-in text, capped at 200 characters and withheld if it still matches a sensitive pattern.

A tool that already has a `request_context` argument keeps its own and receives it unchanged. The schema is added to copies of the tool definitions. Cost: a few tokens in every tool definition and a few output tokens per call, paid by whoever runs the agent.

## Declared tool events

`event_rules` takes the same rules as [chat declared tool events](events.md): an event name, or `{"event", "properties": fn(args, result), "when": fn(args, result)}`. `args` are the call's arguments without `request_context`; `result` is the tool's `structuredContent`, else its single text block parsed as JSON (`None` after a protocol error). The event carries `tool_name`, `tool_status`, the common MCP fields and the rule's properties (which cannot override the integration's own).

## Unmet demand: request_capability

With `capability_requests={"capabilities": ["bulk_export", "edit_permissions"]}`, `tools/list` gains a read-only `request_capability` tool (arguments `capability` and, with content capture, `detail`) the agent calls when no tool can do what the user needs. The integration answers it itself (the server never sees the call) and sends `mcp_capability_requested` with `capability` (a listed gap, else `other`). With content capture, an `other` request also carries `capability_detail`: masked, capped at 200 characters, and withheld if it still matches a sensitive pattern. A server that defines its own `request_capability` tool keeps it, and nothing is injected.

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

- `track_mcp_event_subscription` actions: `created`, `refreshed`, `unsubscribed`, `revoked`, `expired`, `callback_failed` (with `failure_reason`). An unknown action or a missing `subscription_id` or `event_name` sends nothing and logs a warning. With `ttl_ms` on `created` or `refreshed`, an `expired` change is sent when the lifetime passes without a refresh, unsubscribe or revoke in this process; one background thread keeps at most 10,000 pending expiries, dropping the oldest first.
- `wrap_mcp_event_sender` keeps the sender's signature and result (sync or async). `delivery_status` comes from `http_status` (2xx `acknowledged`, 410 and 413 `rejected`, anything else `gave_up`) unless the sender returns `delivery_status`; a sender that raises is `gave_up` and the error is re-raised. `delivery_latency_ms` (acknowledged only) runs from `occurred_at`, and is left out without it; `payload_size_bytes` is the payload's size, never the payload. A delivery missing `subscription_id`, `event_name` or `event_id` sends nothing and logs a warning.
- Without `mcp_events=True` both do nothing and log one warning each.

A run the update starts on the receiving side is an `ai_task` with `trigger_source="mcp_event"` and `trigger_event_id` set to the update's `event_id`.

## Limits

- Only MCP servers are tracked. Calls an agent makes through an MCP client are reported by the agent's own integration (`tool_breakdown` names their MCP server).
- `mcp` 2.x and 1.x (tested: 1.30.0 and the latest 2.x). 1.x serves the handshake protocol versions only.
- State is in memory, per server name, per process: the `mcp_client_seen` window, the call counters (`call_index`, `retry_count`, `ms_since_previous_call`), argument hashes, tool schemas, pending `input_required` elicitations and subscription expiries (bounded, oldest first; at most 1,000 server names). Servers wrapped under one name share it: a server rebuilt per request keeps counting, and wrapping a server again keeps it. Give each distinct server a unique name, or their clients and counters merge. Nothing is shared between replicas or restarts: each replica and each restart emits its own `mcp_client_seen` and starts its counters at 0. An `input_required` retry served by another process reports its answer without `request_id` or `duration_ms`.
- Elicitation on the handshake versions is observed when sent through the request's session (`ctx.session.elicit_form`, `MCPServer`'s `ctx.elicit` and `Elicit` resolvers; on 1.x, `FastMCP`'s `ctx.elicit` and `ctx.session.elicit`), and credited to the request that sent it.
