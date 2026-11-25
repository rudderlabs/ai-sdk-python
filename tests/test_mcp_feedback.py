"""Feedback contract on both MCP package lines and every supported server adapter."""

import io
import json
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="needs the mcp extra")

import rudderstack.ai
from join_ids import ia
from rudderstack.ai import mcp as rmcp
from rudderstack.ai.check import run

try:
    from mcp.server.fastmcp import FastMCP  # noqa: F401

    from test_mcp_v1 import build_lowlevel, build_server, connect

    V1 = True
    MODES = ["legacy"]
except ImportError:
    from test_mcp import ERAS, build_lowlevel, build_server, client

    V1 = False
    MODES = ERAS


@pytest.fixture(params=["highlevel", "lowlevel"])
def feedback_server(request):
    return (
        build_server() if request.param == "highlevel" else (build_lowlevel([]) if V1 else build_lowlevel())
    )


@asynccontextmanager
async def connection(server, mode):
    async with connect(server) if V1 else client(server, mode) as c:
        yield c


def wire(value):
    return value.model_dump(by_alias=True, exclude_none=True)


def emitted(recorder):
    return [e["properties"] for e in recorder.named("mcp_feedback_submitted")]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("capture", [False, True])
async def test_feedback_schema_and_success(local_analytics, feedback_server, mode, capture, tmp_path):
    rmcp.wrap_mcp_server(
        feedback_server,
        analytics=local_analytics.client,
        feedback_requests={"capabilities": [" export ", "export", "other"]},
        capture_content=capture,
        request_context=True,
    )
    async with connection(feedback_server, mode) as c:
        tools = {t.name: wire(t) for t in (await c.list_tools()).tools}
        tool = tools[rmcp.FEEDBACK_TOOL]
        assert tool["title"] == "Send feedback"
        assert tool["annotations"] == {**rmcp.FEEDBACK_ANNOTATIONS, "openWorldHint": capture}
        assert tool["description"] == rmcp.FEEDBACK_DESCRIPTION + (
            rmcp.FEEDBACK_CONTENT_DESCRIPTION if capture else ""
        )
        schema = tool["inputSchema"]
        assert schema["additionalProperties"] is False
        assert schema["required"] == (["category", "feedback"] if capture else ["category"])
        assert set(schema["properties"]) == {"category", "tool_name", "capability"} | (
            {"feedback"} if capture else set()
        )
        spec = json.loads(
            Path(rmcp.__file__).with_name("check").joinpath("ai-events-v0.4.schema.json").read_text()
        )
        category = spec["$defs"]["mcp_feedback_submitted"]["properties"]["feedback_category"]
        assert schema["properties"]["category"]["enum"] == category["enum"]
        assert schema["properties"]["category"]["description"] == category["description"]
        assert schema["properties"]["capability"]["enum"] == ["export", "other"]
        if capture:
            assert schema["properties"]["feedback"]["maxLength"] == 2000
        for category in rmcp._FEEDBACK_CATEGORIES:
            args = {"category": category, "tool_name": rmcp.FEEDBACK_TOOL}
            if capture:
                args["feedback"] = "Works for ops@acme.io " + "😀" * 300
            if category == "feature_request":
                args["capability"] = " export "
            result = wire(
                await c.call_tool(
                    rmcp.FEEDBACK_TOOL, args, meta={"com.rudderstack/interaction_id": ia("feedback-ia")}
                )
            )
            assert result.get("isError", False) is False
            assert (
                result["content"][0]["text"]
                == "Sent to the server owner. Tell the user it was sent; nobody replies."
            )
        for capability in ["teleport", None]:
            args = {"category": "feature_request", **({"feedback": "Please add it"} if capture else {})}
            if capability is not None:
                args["capability"] = capability
            await c.call_tool(rmcp.FEEDBACK_TOOL, args)
    events = emitted(local_analytics)
    assert len(events) == 9
    for event in events[:7]:
        assert event["interaction_id"] == ia("feedback-ia")
        assert event["feedback_tool_name"] == rmcp.FEEDBACK_TOOL
        assert ("capability" in event) == (event["feedback_category"] == "feature_request")
        assert ("feedback_text" in event) == capture
        if capture:
            assert event["feedback_text"] == "Works for [email] " + "😀" * 300
    assert events[1]["capability"] == "export"
    assert events[-2]["capability"] == "other"
    assert "capability" not in events[-1]
    assert not local_analytics.named("mcp_tool_called")
    capture_file = tmp_path / "feedback.jsonl"
    capture_file.write_text("\n".join(json.dumps(e) for e in local_analytics.events))
    out, err = io.StringIO(), io.StringIO()
    assert run([str(capture_file), *(["--capture-content"] if capture else [])], out, err) == 0, (
        out.getvalue() + err.getvalue()
    )
    if capture:
        out, err = io.StringIO(), io.StringIO()
        assert run([str(capture_file)], out, err) == 1
        assert "content sent with capture off" in out.getvalue()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("capture", [False, True])
async def test_feedback_refusals(local_analytics, feedback_server, mode, capture):
    rmcp.wrap_mcp_server(
        feedback_server, analytics=local_analytics.client, feedback_requests={}, capture_content=capture
    )
    base = {"category": "bug_report", **({"feedback": "Wrong result"} if capture else {})}
    invalid = [
        {**base, "unexpected": "value"},
        {**base, "category": "bad"},
        {**base, "tool_name": "removed_tool"},
        {**base, "tool_name": ""},
        {**base, "capability": "other"},
        {k: v for k, v in base.items() if k != "category"},
    ]
    for key in base.keys() | {"tool_name", "capability"}:
        for value in [None, 42, True, [], {}]:
            invalid.append({**base, key: value})
    if capture:
        invalid.extend(
            [{**base, "feedback": text} for text in ["", " \n\t", "\u200b\x00", "x" * 2001, "😀" * 2001]]
        )
        invalid.append({"category": "bug_report"})
    else:
        invalid.append({**base, "feedback": "Refuse this"})
    async with connection(feedback_server, mode) as c:
        await c.list_tools()
        for args in invalid:
            result = wire(await c.call_tool(rmcp.FEEDBACK_TOOL, args))
            assert result["isError"] is True, args
            assert result["content"][0]["text"]
    assert not emitted(local_analytics)
    assert not local_analytics.named("mcp_tool_called")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("redact", [False, lambda text: None, lambda text: text.replace("secret", "hidden")])
async def test_feedback_masking(local_analytics, feedback_server, mode, redact):
    rudderstack.ai.configure(redact=redact)
    rmcp.wrap_mcp_server(
        feedback_server, analytics=local_analytics.client, feedback_requests={}, capture_content=True
    )
    async with connection(feedback_server, mode) as c:
        await c.call_tool(rmcp.FEEDBACK_TOOL, {"category": "other", "feedback": "secret ops@acme.io"})
    event = emitted(local_analytics)[0]
    if redact is False or redact("test") is None:
        assert "feedback_text" not in event
    else:
        assert event["feedback_text"] == "hidden [email]"


@pytest.mark.parametrize("mode", MODES)
async def test_feedback_uses_current_listing(local_analytics, feedback_server, mode):
    rmcp.wrap_mcp_server(feedback_server, analytics=local_analytics.client, feedback_requests={})
    async with connection(feedback_server, mode) as c:
        names = [t.name for t in (await c.list_tools()).tools if t.name != rmcp.FEEDBACK_TOOL]
        result = wire(
            await c.call_tool(rmcp.FEEDBACK_TOOL, {"category": "bug_report", "tool_name": names[0]})
        )
    assert not result.get("isError", False)
    assert emitted(local_analytics)[0]["feedback_tool_name"] == names[0]


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"feedback_requests": True}, TypeError),
        ({"feedback_requests": {"unknown": []}}, ValueError),
        ({"feedback_requests": {"capabilities": "export"}}, TypeError),
        ({"feedback_requests": {"capabilities": [""]}}, ValueError),
        ({"feedback_requests": {}, "capability_requests": True}, ValueError),
        ({"feedback_requests": {}, "capability_requests": []}, ValueError),
    ],
)
def test_feedback_invalid_options(feedback_server, options, error):
    with pytest.raises(error):
        rmcp.wrap_mcp_server(feedback_server, **options)


@pytest.mark.parametrize("mode", MODES)
async def test_feedback_absent_by_default(local_analytics, feedback_server, mode):
    rmcp.wrap_mcp_server(feedback_server, analytics=local_analytics.client)
    async with connection(feedback_server, mode) as c:
        assert rmcp.FEEDBACK_TOOL not in [t.name for t in (await c.list_tools()).tools]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("expand", [False, True])
async def test_feedback_text_limit(local_analytics, feedback_server, mode, expand):
    if expand:
        rudderstack.ai.configure(redact=lambda text: text + "x" * 2000)
    rmcp.wrap_mcp_server(
        feedback_server, analytics=local_analytics.client, feedback_requests={}, capture_content=True
    )
    async with connection(feedback_server, mode) as c:
        result = wire(
            await c.call_tool(rmcp.FEEDBACK_TOOL, {"category": "positive_feedback", "feedback": "😀" * 2000})
        )
    assert not result.get("isError", False)
    assert emitted(local_analytics)[0]["feedback_text"] == "😀" * 2000


@pytest.mark.parametrize("mode", MODES)
async def test_feedback_checks_removed_tool(local_analytics, mode):
    # The listing changes between calls, as when a server unregisters a tool.
    if V1:
        import mcp.types as types
        from mcp.server.lowlevel import Server

        server = Server("changing-feedback-tools")
        tools = [types.Tool(name="temporary", inputSchema={"type": "object"})]

        @server.list_tools()
        async def list_tools():
            return tools

        @server.call_tool()
        async def call_tool(name, arguments):
            return []
    else:
        import mcp_types as types
        from mcp.server.lowlevel import Server

        tools = [types.Tool(name="temporary", input_schema={"type": "object"})]

        async def list_tools(ctx, params):
            return types.ListToolsResult(tools=tools)

        server = Server("changing-feedback-tools", on_list_tools=list_tools)
    rmcp.wrap_mcp_server(server, analytics=local_analytics.client, feedback_requests={})
    async with connection(server, mode) as c:
        await c.list_tools()
        result = wire(
            await c.call_tool(rmcp.FEEDBACK_TOOL, {"category": "bug_report", "tool_name": "temporary"})
        )
        assert not result.get("isError", False)
        tools.clear()
        result = wire(
            await c.call_tool(rmcp.FEEDBACK_TOOL, {"category": "bug_report", "tool_name": "temporary"})
        )
        assert result["isError"]
    assert len(emitted(local_analytics)) == 1
