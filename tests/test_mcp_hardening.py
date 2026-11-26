"""Wire text and caller isolation in the middleware shared by MCP 1.x and 2.x."""

import asyncio
from types import SimpleNamespace

import pytest

from conftest import reset
from join_ids import ia
from mcp_transport_support import blocked_listing as blocked_listing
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


def context(
    name="echo", arguments=None, request_id="req-1", *, info=None, session=None, meta=None, issued=None
):
    return SimpleNamespace(
        method="tools/call",
        request_id=request_id,
        session=SimpleNamespace(_connection=SimpleNamespace(session_id=issued)) if issued else None,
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


@pytest.mark.parametrize("name", ["echo", rmcp.CAPABILITY_TOOL, rmcp.FEEDBACK_TOOL])
async def test_schema_lookup_cancellation_propagates_without_running_tool(wrapped, name):
    _, mw, analytics, _ = wrapped
    mw.capabilities = ("bulk_export",)
    mw.feedback_capabilities = ("bulk_export",)
    listing_started = asyncio.Event()
    called = []

    slow_listing = blocked_listing(listing_started)

    async def run_tool(ctx):
        called.append(ctx)
        return {"content": []}

    mw._list = slow_listing
    task = asyncio.create_task(mw(context(name, session="cancel-schema"), run_tool))
    try:
        await asyncio.wait_for(listing_started.wait(), timeout=5)
    finally:
        task.cancel("schema lookup cancelled")
        with pytest.raises(asyncio.CancelledError, match="schema lookup cancelled"):
            await task
    assert called == []
    calls = analytics.properties("mcp_tool_called")
    if name == "echo":
        (call,) = calls
        assert (call["tool_name"], call["tool_status"], call["error_type"]) == (
            "unknown",
            "error",
            "cancelled",
        )
        assert (call["call_index"], call["retry_count"]) == (0, 0)
        assert "time_to_cancel_ms" in call and "duration_ms" not in call
    else:
        assert calls == []  # SDK-handled tools do not become ordinary counted calls.


@pytest.mark.parametrize("name", [rmcp.CAPABILITY_TOOL, rmcp.FEEDBACK_TOOL])
@pytest.mark.parametrize("has_schema", [False, True], ids=["no-schema", "schema"])
async def test_native_tool_schema_lookup_cancellation_counts_between_successes(wrapped, name, has_schema):
    _, mw, analytics, tools = wrapped
    mw.capabilities = ("bulk_export",)
    mw.feedback_capabilities = ("bulk_export",)
    tool = {"name": name}
    if has_schema:
        tool["inputSchema"] = {"type": "object", "properties": {}}
    tools.append(tool)
    listing = mw._list
    listing_started = asyncio.Event()
    called = []

    async def run_tool(ctx):
        called.append(ctx.params["name"])
        return {"content": []}

    slow_listing = blocked_listing(listing_started)

    await mw(context(name, request_id="first", session="native-cancel"), run_tool)
    mw._list = slow_listing
    task = asyncio.create_task(mw(context(name, request_id="cancelled", session="native-cancel"), run_tool))
    try:
        await asyncio.wait_for(listing_started.wait(), timeout=5)
    finally:
        task.cancel("native schema lookup cancelled")
        with pytest.raises(asyncio.CancelledError, match="native schema lookup cancelled"):
            await task
    mw._list = listing
    await mw(context(name, request_id="last", session="native-cancel"), run_tool)

    assert called == [name, name]
    calls = analytics.properties("mcp_tool_called")
    assert [(p["tool_status"], p["call_index"], p["retry_count"]) for p in calls] == [
        ("success", 0, 0),
        ("error", 1, 1),
        ("success", 2, 2),
    ]
    first, cancelled, last = calls
    assert (first["tool_name"], cancelled["tool_name"], last["tool_name"]) == (name, "unknown", name)
    assert cancelled["error_type"] == "cancelled"
    assert "time_to_cancel_ms" in cancelled and "duration_ms" not in cancelled
    assert cancelled["ms_since_previous_call"] >= 0
    assert analytics.properties("mcp_feedback_submitted") == []
    assert analytics.properties("mcp_capability_requested") == []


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
    assert call["invalid_arguments"] == ["unknown", "text"]  # sorted the same way


@pytest.mark.parametrize("name", ["missing", "empty"])
async def test_no_properties_means_unknown_argument_names(wrapped, name):
    _, mw, analytics, _ = wrapped
    await mw(context(name, {"secret": 1, "other": 2}), error_result)
    assert analytics.properties("mcp_tool_called")[0]["argument_keys"] == ["unknown"]


@pytest.mark.parametrize(
    ("request_id", "expected"),
    [
        ("SELECT email FROM customers", "sha256:409abf7beb528a87"),
        ("req-1", "sha256:9456bdfa12ea7695"),
        (7, "7"),
        (0, "0"),
        (10**70, "unknown"),
        (2**53 - 1, "9007199254740991"),
        (-(2**53 - 1), "-9007199254740991"),
        (2**53, "unknown"),
        (-7, "-7"),
        (-0.0, "0"),
        (1e21, "unknown"),
        (float("inf"), "unknown"),
        ({"id": 1}, "unknown"),
        ("a" * 65, "sha256:635361c48bb9eab1"),
        ("a" * 64, "sha256:ffe054fe7ae0cb6d"),
        ("", "unknown"),
        ("req\n", "sha256:8f3c9fbc306a57f2"),
        (True, "unknown"),
        (7.0, "7"),
        (1.5, "unknown"),
        (None, "unknown"),
        ("a._:-Z09", "sha256:653f14bf62ac5e9e"),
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
    assert call["request_id"] == expected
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
    for key in ("client_name", "client_title"):
        assert seen.get(key) == expected
        assert (key in seen) == (expected is not None)
    assert "client_version" not in seen  # none of these is version-shaped
    req = await mw._request(context())
    assert req.client_name == expected and req.client_version is None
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
                session="shared" if scope == "session" else None,
                meta={rmcp.META_INTERACTION_ID: ia("shared")},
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
    # the callback's value is replaced by the request's
    assert event["request_id"] == "sha256:9456bdfa12ea7695"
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
    assert [p["request_id"] for p in elicited] == ["sha256:3b4ab22577de6b49", "sha256:cdf872b8ea076f0d"]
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
        client_name="\u0007bad\n  jane.doe@acme.com",
    )
    event = analytics.properties("mcp_event_subscription_changed")[0]
    assert event["argument_keys"] == ["unknown"] and event["client_name"] == "bad [email]"


# --------------------------------------------------------------------------- rules v2


def native_ctx(method, **params):
    return SimpleNamespace(method=method, request_id="req-1", session=None, request=None, params=params)


async def test_protocol_version_is_a_date_or_unknown(wrapped):
    _, mw, analytics, _ = wrapped
    for version in ("2025-11-25", "evil", "2025-11-25\n", "v2025-11-25", 20251125):
        await mw(context(meta={rmcp.META_PROTOCOL_VERSION: version}), error_result)
    seen = [p["protocol_version"] for p in analytics.properties("mcp_tool_called")]
    assert seen == ["2025-11-25", "unknown", "unknown", "unknown", "unknown"]


def test_capability_names_are_known_or_unknown():
    assert rmcp._capability_names({"elicitation": {}, "jane.doe@acme.com": {}, "roots": {}}) == [
        "elicitation",
        "unknown",
        "roots",
    ]
    assert rmcp._capability_names({"a@b.c": {}, "d@e.f": {}}) == ["unknown"]


async def test_prompt_names_come_from_the_prompt_registry(wrapped):
    _, mw, analytics, _ = wrapped
    asked = []

    async def prompts(ctx, method, api, key):
        asked.append((method, api, key))
        return [{"name": "audit"}]

    mw._list = prompts
    for name in ("audit", "jane.doe@acme.com"):
        ctx = native_ctx("prompts/get", name=name)
        await mw._resource_or_prompt(ctx, return_result_of({}), await mw._request(ctx))
    assert [p["prompt_name"] for p in analytics.properties("mcp_prompt_used")] == ["audit", "unknown"]
    assert asked[0] == ("prompts/list", "list_prompts", "prompts")


def return_result_of(result):
    async def call_next(ctx):
        return result

    return call_next


async def test_prompt_listing_reads_every_page():
    pages = {None: ("first", "page2"), "page2": ("second", None)}
    cursors = []

    async def fetch(cursor):
        cursors.append(cursor)
        name, following = pages[cursor]
        return {"prompts": [{"name": name}], **({"nextCursor": following} if following else {})}

    assert await rmcp._listing_pages(fetch, "prompts") == [{"name": "first"}, {"name": "second"}]
    assert cursors == [None, "page2"]


async def test_argument_order_probe(wrapped):
    _, mw, analytics, tools = wrapped
    number = {"type": "integer"}
    tools.append(
        {
            "name": "pair",
            "inputSchema": {
                "type": "object",
                "properties": {"a": number, "z": number},
                "additionalProperties": False,
            },
        }
    )
    await mw(context("pair", {"z": 1, "a": 2, "evil": 3}), return_result_of({"isError": False}))
    await mw(context("pair", {"z": "x", "a": "y", "evil": 3}), error_result)
    ok, bad = analytics.properties("mcp_tool_called")
    assert ok["argument_keys"] == ["a", "unknown", "z"] and "invalid_arguments" not in ok
    assert bad["argument_keys"] == ["a", "unknown", "z"]
    assert bad["invalid_arguments"] == ["a", "unknown", "z"]


async def test_invalid_arguments_only_on_an_error_result_not_an_exception(wrapped):
    _, mw, analytics, _ = wrapped

    async def raises(ctx):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        await mw(context(arguments={"text": 7}), raises)
    await mw(context(arguments={"text": 7}), error_result)
    raised, returned = analytics.properties("mcp_tool_called")
    assert "invalid_arguments" not in raised
    assert returned["invalid_arguments"] == ["text"]


async def test_numeric_and_string_ids_are_separate_concurrent_requests(wrapped):
    _, mw, analytics, _ = wrapped
    gate = asyncio.Event()

    async def slow(ctx):
        await gate.wait()
        return {"isError": False}

    async def release():
        await asyncio.sleep(0.01)
        gate.set()

    await asyncio.gather(mw(context(request_id=7), slow), mw(context(request_id="7"), slow), release())
    ids = [p["request_id"] for p in analytics.properties("mcp_tool_called")]
    assert ids == ["7", "sha256:7902699be42c8a8e"]


async def test_declared_callback_properties_are_cleaned_and_canonical(wrapped):
    server, mw, analytics, _ = wrapped
    forged = {
        "argumentKeys": ["jane.doe@acme.com", "text"],
        "invalid-arguments": "jane.doe@acme.com",
        "Client_Title": "\u0007bad\n  jane.doe@acme.com",
        "clientVersion": "x" * 100,
        "clientname": "rule-agent",
        "CLIENTVERSION": "9.9.9",
        "toolName": "forged",
        "RequestId": "forged-id",
        "keep_me": 1,
    }
    rmcp.wrap_mcp_server(
        server,
        analytics=analytics,
        event_rules={"tools": {"echo": {"event": "Echoed", "properties": lambda args, result: forged}}},
    )
    installed = rmcp._installed(server)
    installed._list = mw._list
    await installed(context(arguments={"text": "hi"}, request_id=42), error_result)
    event = analytics.properties("Echoed")[0]
    assert event["argument_keys"] == ["unknown", "text"]
    assert event["invalid_arguments"] == ["unknown"]
    assert event["client_title"] == "bad [email]"
    assert event["request_id"] == "42" and event["tool_name"] == "echo" and event["keep_me"] == 1
    assert not {"argumentKeys", "invalid-arguments", "Client_Title", "toolName", "RequestId"} & set(event)
    # Reserved, whatever the spelling: the request sent no client, so none is sent.
    assert "client_name" not in event and "client_version" not in event
    assert "jane.doe" not in str(event)


async def test_client_source_with_no_valid_name_or_version_is_skipped(wrapped):
    _, mw, _, _ = wrapped
    mw.client_info_fallback = lambda ctx: {"name": "app-client", "version": "3"}
    # Too long to mask, and not a version: the request's clientInfo counts as not given.
    req = await mw._request(context(info={"name": "a" * 32001, "version": "jane.doe@acme.com"}))
    assert (req.client_name, req.client_version) == ("app-client", "3")
    req = await mw._request(context(info={"name": "agent", "version": "jane.doe@acme.com"}))
    assert (req.client_name, req.client_version) == ("agent", None)


async def test_title_only_client_info_keeps_its_title(wrapped):
    _, mw, analytics, _ = wrapped
    req = await mw._request(context(info={"title": "  Claude \u0007Desktop "}))
    assert (req.client_name, req.client_title, req.client_version) == (None, "Claude Desktop", None)
    mw._client_seen(req)
    assert analytics.properties("mcp_client_seen")[0]["client_title"] == "Claude Desktop"


async def test_state_keyed_by_session_ids_identical_in_their_first_300_chars(wrapped):
    _, mw, analytics, _ = wrapped
    for suffix in ("a", "b"):
        await mw(context(issued="s" * 300 + suffix), error_result)
    calls = analytics.properties("mcp_tool_called")
    assert [p["call_index"] for p in calls] == [0, 0]
    assert all(len(p["mcp_session_id"]) == rmcp.ID_MAX_CHARS for p in calls)


async def test_state_keyed_by_rejected_headers_identical_in_their_first_300_chars(wrapped):
    _, mw, analytics, _ = wrapped
    for suffix in ("a", "b"):
        await mw(context(session="not an id " * 30 + suffix), error_result)
    calls = analytics.properties("mcp_tool_called")
    assert [p["call_index"] for p in calls] == [0, 0]
    assert all("mcp_session_id" not in p for p in calls)


async def test_issued_session_id_wins_over_a_differing_header(wrapped):
    _, mw, analytics, _ = wrapped
    issued = "7a1d3c52-9e0b-4f6a-8d24-5b6c7e8f9012"
    await mw(context(issued=issued, session="6f1c2a8e-3b4d-4c5e-9f60-718293a4b5c6"), error_result)
    assert analytics.properties("mcp_tool_called")[0]["mcp_session_id"] == issued


async def test_session_header_is_trimmed_when_it_is_an_id(wrapped):
    _, mw, analytics, _ = wrapped
    await mw(context(session="  6f1c2a8e-3b4d-4c5e-9f60-718293a4b5c6\t"), error_result)
    assert (
        analytics.properties("mcp_tool_called")[0]["mcp_session_id"] == "6f1c2a8e-3b4d-4c5e-9f60-718293a4b5c6"
    )


async def test_client_seen_window_is_per_account(wrapped):
    _, mw, analytics, _ = wrapped
    accounts = iter(["a1", "a2", "a1"])
    mw.identify = lambda auth: {"user_id": "u1", "account_id": next(accounts)}
    for _ in range(3):
        req = await mw._request(context(info={"name": "claude"}))
        mw._client_seen(req)
    assert [p["account_id"] for p in analytics.properties("mcp_client_seen")] == ["a1", "a2"]


async def test_caller_never_inherits_another_callers_session_client(wrapped):
    _, mw, analytics, _ = wrapped
    session = SimpleNamespace(
        client_params=SimpleNamespace(client_info={"name": "alice-client"}, capabilities=None)
    )
    users = iter(["alice", "bob", "alice"])
    mw.identify = lambda auth: {"user_id": next(users)}
    for _ in range(3):
        ctx = context()
        ctx.params["_meta"] = {}
        ctx.session = session
        await mw(ctx, error_result)
    assert [p.get("client_name") for p in analytics.properties("mcp_tool_called")] == [
        "alice-client",
        None,
        "alice-client",
    ]


def input_required(state="shared"):
    return {
        "resultType": "input_required",
        "requestState": state,
        "inputRequests": {"q": {"method": "elicitation/create"}},
    }


async def leg(mw, session, request_id):
    ctx = context(request_id=request_id, session=session)
    await mw._tools_call(ctx, return_result_of(input_required()), await mw._request(ctx))


async def answer(mw, session):
    ctx = context(session=session)
    ctx.params.update(requestState="shared", inputResponses={"q": {"action": "accept"}})
    await mw(ctx, error_result)


async def test_continuation_from_another_session_is_never_consumed(wrapped):
    _, mw, analytics, _ = wrapped
    await leg(mw, "session-1", "original-1")
    await answer(mw, "session-2")
    await answer(mw, "session-1")
    elicited = analytics.properties("mcp_elicitation_completed")
    assert [p.get("request_id") for p in elicited] == [None, "sha256:cdf872b8ea076f0d"]
    assert "duration_ms" not in elicited[0] and "duration_ms" in elicited[1]


async def test_expired_continuation_is_ignored(wrapped, monkeypatch):
    _, mw, analytics, _ = wrapped
    now = [1000.0]
    monkeypatch.setattr(rmcp, "_monotonic", lambda: now[0])
    await leg(mw, "session-1", "original-1")
    now[0] += rmcp._PENDING_TTL_S + 1
    await answer(mw, "session-1")
    (elicited,) = analytics.properties("mcp_elicitation_completed")
    assert "request_id" not in elicited and "duration_ms" not in elicited
    assert [p["call_index"] for p in analytics.properties("mcp_tool_called")] == [1]  # a new call


async def test_anonymous_callers_in_one_account_keep_separate_state(wrapped):
    _, mw, analytics, _ = wrapped
    callers = iter(
        [{"account_id": "a1", "anonymous_id": "anon-a"}, {"account_id": "a1", "anonymous_id": "anon-b"}]
    )
    mw.identify = lambda auth: next(callers)
    ctx = context(request_id="original-a")
    result = {"resultType": "input_required", "inputRequests": {"q": {"method": "elicitation/create"}}}
    await mw._tools_call(ctx, return_result_of(result), await mw._request(ctx))

    answered = context(request_id="answer-b")
    answered.params.update(inputResponses={"q": {"action": "accept"}})
    await mw(answered, error_result)

    elicited = analytics.properties("mcp_elicitation_completed")
    assert [p.get("request_id") for p in elicited] != [rmcp._request_id("original-a")]
    assert "duration_ms" not in elicited[0]


async def test_anonymous_callers_counters_are_independent_and_uncapped(wrapped):
    _, mw, analytics, _ = wrapped
    callers = iter([{"anonymous_id": "a" * 300 + "1"}, {"anonymous_id": "a" * 300 + "2"}])
    mw.identify = lambda auth: next(callers)
    for _ in range(2):
        await mw(context(session="shared"), error_result)
    assert [p["call_index"] for p in analytics.properties("mcp_tool_called")] == [0, 0]


async def test_known_user_keeps_one_state_across_anonymous_ids(wrapped):
    _, mw, analytics, _ = wrapped
    callers = iter([{"user_id": "u1", "anonymous_id": "anon-a"}, {"user_id": "u1", "anonymous_id": "anon-b"}])
    mw.identify = lambda auth: next(callers)
    for _ in range(2):
        await mw(context(session="shared"), error_result)
    assert [p["call_index"] for p in analytics.properties("mcp_tool_called")] == [0, 1]


@pytest.mark.parametrize("max_chars", [rmcp.TEXT_MAX_CHARS, rmcp.FEEDBACK_MAX_CHARS])
def test_agent_text_cut_never_exposes_a_pattern(max_chars):
    # call_reason, capability_detail and feedback_text: the text past the cut kept the phone from matching.
    head = "x" * (max_chars - 13)
    assert rmcp._Middleware._masked(head + " 415-555-0100-9", max_chars) is None
    assert rmcp._Middleware._masked(head + " 415-555-0100", max_chars + 10) == head + " [phone]"


def test_protocol_version_takes_ascii_digits_only():
    fullwidth = "".join(chr(0xFF10 + int(c)) if c.isdigit() else c for c in "2025-06-18")
    assert rmcp._protocol_version("2025-06-18") == "2025-06-18"
    assert rmcp._protocol_version(fullwidth) == "unknown"
