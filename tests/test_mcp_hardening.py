"""Wire text and caller isolation in the middleware shared by MCP 1.x and 2.x."""

from types import SimpleNamespace

import pytest

from conftest import reset
from rudderstack.ai import mcp as rmcp


class Analytics:
    def __init__(self):
        self.events = []

    def track(self, **event):
        self.events.append(event)

    def properties(self, name):
        return [e["properties"] for e in self.events if e["event"] == name]


@pytest.fixture
def wrapped():
    reset()
    analytics = Analytics()
    server = SimpleNamespace(name="hardening-mcp", middleware=[])
    rmcp.wrap_mcp_server(server, analytics=analytics)
    mw = rmcp._installed(server)
    tools = [
        {
            "name": "echo",
            "inputSchema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "additionalProperties": False,
            },
        },
        {"name": "empty"},
    ]

    async def listing(*args):
        return tools

    mw._list = listing
    yield server, mw, analytics, tools
    reset()


def context(name="echo", arguments=None, request_id="req-1", *, info=None, session=None, meta=None):
    return SimpleNamespace(
        method="tools/call",
        request_id=request_id,
        session=None,
        request=SimpleNamespace(headers={"mcp-session-id": session}) if session else None,
        params={
            "name": name,
            "arguments": arguments or {},
            "_meta": {
                rmcp.META_CLIENT_INFO: info or {},
                **(meta or {}),
            },
        },
    )


async def error_result(ctx):
    return {"isError": True, "content": []}


@pytest.mark.parametrize(
    ("name", "expected"), [("jane.doe@acme.com", "unknown"), ("echo", "echo"), ("empty", "empty")]
)
async def test_registered_tool_names_only(wrapped, name, expected):
    _, mw, analytics, _ = wrapped
    await mw(context(name, {"text": "hi"}), error_result)
    assert analytics.properties("mcp_tool_called")[0]["tool_name"] == expected


async def test_registration_checked_at_call_time(wrapped):
    _, mw, analytics, tools = wrapped
    await mw(context(), error_result)
    tools.clear()
    await mw(context(), error_result)
    assert [p["tool_name"] for p in analytics.properties("mcp_tool_called")] == ["echo", "unknown"]


async def test_tool_listing_reads_all_pages_and_stops_repeated_cursors():
    cursors = []

    async def fetch(cursor):
        cursors.append(cursor)
        return {"tools": [{"name": "first" if cursor is None else "second"}], "nextCursor": "page2"}

    assert await rmcp._listing_pages(fetch, "tools") == [{"name": "first"}, {"name": "second"}]
    assert cursors == [None, "page2"]


async def test_argument_names_sanitized_and_deduplicated(wrapped):
    _, mw, analytics, _ = wrapped
    await mw(context(arguments={"text": 7, "jane.doe@acme.com": 1, "zzz": 2}), error_result)
    call = analytics.properties("mcp_tool_called")[0]
    assert call["argument_keys"] == ["unknown", "text"]  # sort the original names first
    assert call["invalid_arguments"] == ["text", "unknown"]  # validation order retained


@pytest.mark.parametrize("name", ["missing", "empty"])
async def test_no_properties_means_unknown_argument_names(wrapped, name):
    _, mw, analytics, _ = wrapped
    await mw(context(name, {"secret": 1, "other": 2}), error_result)
    assert analytics.properties("mcp_tool_called")[0]["argument_keys"] == ["unknown"]


@pytest.mark.parametrize(
    ("request_id", "expected"),
    [
        ("SELECT email FROM customers", "sha256:409abf7beb528a87"),
        ("req-1", "req-1"),
        (7, "7"),
        (0, "0"),
        (10**70, str(10**70)),
        ("a" * 65, "sha256:635361c48bb9eab1"),
        ("a" * 64, "a" * 64),
        ("", None),
        ("req\n", "sha256:8f3c9fbc306a57f2"),
        (True, "sha256:b5bea41b6c623f7c"),
        (7.0, "7"),
        (1.5, "sha256:9f29a130438b8117"),
        (None, None),
        ("a._:-Z09", "a._:-Z09"),
    ],
)
@pytest.mark.parametrize("method", ["tools/call", "resources/read", "prompts/get"])
async def test_request_ids_are_safe_and_protocol_id_unchanged(wrapped, request_id, expected, method):
    _, mw, analytics, _ = wrapped
    ctx = context(request_id=request_id)
    ctx.method = method
    req = await mw._request(ctx)
    if method == "tools/call":
        await mw._tools_call(ctx, error_result, req)
    else:
        mw._read_or_used(req, method == "resources/read", "registered", {}, None)
    event = {
        "tools/call": "mcp_tool_called",
        "resources/read": "mcp_resource_read",
        "prompts/get": "mcp_prompt_used",
    }[method]
    call = analytics.properties(event)[0]
    assert call.get("request_id") == expected
    assert ("request_id" in call) == (expected is not None)
    assert ctx.request_id == request_id


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("\u0007bad\n  name", "bad name"),
        ("x" * 100, "x" * 64),
        ("😀" * 100, "😀" * 64),
        ("x" * 63 + " tail", "x" * 63 + " "),
        ("\u0085\t  ", None),
    ],
)
async def test_client_labels_cleaned_on_every_event_and_when_remembered(wrapped, raw, expected):
    _, mw, analytics, _ = wrapped
    mw.identify = lambda auth: {"user_id": "u1", "oauth_client_id": "oauth"}
    info = {"name": raw, "title": raw, "version": raw}
    ctx = context(info=info)
    ctx.method = "initialize"
    ctx.params = {"clientInfo": info}
    req = await mw._request(ctx)
    mw._remember_client(req)
    mw._client_seen(req)
    seen = analytics.properties("mcp_client_seen")[0]
    for key in ("client_name", "client_title", "client_version"):
        assert seen.get(key) == expected
        assert (key in seen) == (expected is not None)
    req = await mw._request(context())
    assert req.client_name == expected and req.client_version == expected
    await mw(context(info=info), error_result)
    assert analytics.properties("mcp_tool_called")[0].get("client_name") == expected


@pytest.mark.parametrize("scope", ["session", "interaction"])
@pytest.mark.parametrize(
    "identities",
    [
        [{"user_id": "u1"}, {"user_id": "u2"}, {"user_id": "u1"}],
        [
            {"user_id": "u1", "account_id": "a1"},
            {"user_id": "u1", "account_id": "a2"},
            {"user_id": "u1", "account_id": "a1"},
        ],
    ],
)
async def test_counters_isolated_by_user_and_account(wrapped, scope, identities):
    _, mw, analytics, _ = wrapped
    users = iter(identities)
    mw.identify = lambda auth: next(users)
    for _ in identities:
        await mw(
            context(
                session="shared" if scope == "session" else None, meta={rmcp.META_INTERACTION_ID: "shared"}
            ),
            error_result,
        )
    assert [(p["call_index"], p["retry_count"]) for p in analytics.properties("mcp_tool_called")] == [
        (0, 0),
        (0, 0),
        (1, 1),
    ]


async def test_counters_scoped_by_uncapped_ids(wrapped):
    _, mw, analytics, _ = wrapped
    users = iter([{"user_id": "u" * 300 + "a"}, {"user_id": "u" * 300 + "b"}])
    mw.identify = lambda auth: next(users)
    for _ in range(2):
        await mw(context(session="shared"), error_result)
    assert [p["call_index"] for p in analytics.properties("mcp_tool_called")] == [0, 0]


async def test_declared_event_needs_a_registered_tool(wrapped):
    server, mw, analytics, _ = wrapped
    rmcp.wrap_mcp_server(server, analytics=analytics, event_rules={"tools": {"ghost": {"event": "Ghosted"}}})
    installed = rmcp._installed(server)
    installed._list = mw._list
    await installed(context(name="ghost"), error_result)
    assert analytics.properties("Ghosted") == []


async def test_declared_events_sanitize_reserved_copies(wrapped):
    server, mw, analytics, _ = wrapped
    rmcp.wrap_mcp_server(
        server,
        analytics=analytics,
        event_rules={
            "tools": {
                "echo": {
                    "event": "Echoed",
                    "properties": lambda args, result: {
                        "argument_keys": ["jane.doe@acme.com", "text"],
                        "invalid_arguments": ["jane.doe@acme.com", "jane.doe@acme.com"],
                        "request_id": "SELECT email FROM customers",
                        "client_title": "\u0007bad\n  name",
                    },
                }
            }
        },
    )
    installed = rmcp._installed(server)
    installed._list = mw._list
    await installed(context(arguments={"text": "hi"}), error_result)
    event = analytics.properties("Echoed")[0]
    assert event["argument_keys"] == ["unknown", "text"]
    assert event["invalid_arguments"] == ["unknown"]
    assert event["request_id"] == "sha256:409abf7beb528a87"
    assert event["client_title"] == "bad name"


@pytest.mark.parametrize(
    "identities",
    [
        [{"user_id": "u1"}, {"user_id": "u2"}],
        [{"user_id": "u1", "account_id": "a1"}, {"user_id": "u1", "account_id": "a2"}],
    ],
)
async def test_pending_elicitations_isolated_by_caller(wrapped, identities):
    _, mw, analytics, _ = wrapped
    users = iter([*identities, *identities])
    mw.identify = lambda auth: next(users)
    for index in range(2):
        ctx = context(request_id=f"original-{index}", session="shared")
        req = await mw._request(ctx)
        result = {
            "resultType": "input_required",
            "requestState": "shared",
            "inputRequests": {"shared": {"method": "elicitation/create"}},
        }
        await mw._tools_call(ctx, lambda ctx, result=result: return_result(result), req)
    for _ in range(2):
        ctx = context(session="shared")
        ctx.params.update(requestState="shared", inputResponses={"shared": {"action": "accept"}})
        await mw(ctx, error_result)
    elicited = analytics.properties("mcp_elicitation_completed")
    assert [p["request_id"] for p in elicited] == ["original-0", "original-1"]
    assert [p["call_index"] for p in analytics.properties("mcp_tool_called")] == [0, 0]


async def return_result(result):
    return result


async def test_registered_names_are_kept_exactly(wrapped):
    _, mw, analytics, tools = wrapped
    name, argument = "tool" + "x" * 256, "argument" + "x" * 64
    tools[:] = [{"name": name, "inputSchema": {"properties": {argument: {}}}}]
    await mw(context(name, {argument: 1}), error_result)
    call = analytics.properties("mcp_tool_called")[0]
    assert call["tool_name"] == name and call["argument_keys"] == [argument]


def test_subscription_names_and_client_label_sanitized(wrapped):
    server, _, analytics, _ = wrapped
    rmcp.wrap_mcp_server(server, analytics=analytics, mcp_events=True)
    rmcp.track_mcp_event_subscription(
        server,
        action="created",
        subscription_id="sub",
        event_name="update",
        arguments=["jane.doe@acme.com", "extra"],
        client_name="\u0007bad\n  name",
    )
    event = analytics.properties("mcp_event_subscription_changed")[0]
    assert event["argument_keys"] == ["unknown"] and event["client_name"] == "bad name"
