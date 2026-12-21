"""Shared resolved_tool_name fixture and resolve_tool_name on mcp_tool_called."""

import asyncio
import json
import re
from pathlib import Path

import httpx
import pytest

pytest.importorskip("mcp", reason="needs the mcp extra")

from rudderstack.ai import mcp as rmcp
from test_mcp_request_identity import V1, build, serve_http

FIXTURE = json.loads(
    (Path(__file__).parents[1] / "spec/fixtures/mcp-resolved-tool-name-v0.1.json").read_text()
)


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["name"])
def test_resolved_tool_name(case):
    assert rmcp._resolved_tool_name(case["returned"]) == case["expected"]


def test_pattern_matches_shared_fixture():
    assert rmcp._RESOLVED_TOOL_NAME.pattern == FIXTURE["pattern"]
    assert rmcp._RESOLVED_TOOL_NAME.flags == re.UNICODE  # no flags beyond the str default


async def post(local_analytics, name, arguments, *, tools=(), tracked=True, **options):
    server = build(local_analytics, **options)
    for tool in tools:
        server.tool()(tool)
    app = (
        server.streamable_http_app()
        if V1
        else server.streamable_http_app(stateless_http=True, json_response=True)
    )
    headers = {"accept": "application/json, text/event-stream", "mcp-protocol-version": "2025-11-25"}
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"arguments": arguments} if name is None else {"name": name, "arguments": arguments},
    }
    with serve_http(app) as url:
        async with httpx.AsyncClient(base_url=url, headers=headers) as http:
            response = await http.post("/mcp", json=body)
            assert response.status_code == 200
    return local_analytics.one("mcp_tool_called")["properties"] if tracked else None


async def test_names_the_tool_behind_a_run_tool(local_analytics):
    seen = []

    def resolve(name, arguments):
        seen.append((name, arguments))
        return "calibrate_start"

    props = await post(local_analytics, "add", {"a": 1, "b": 2}, resolve_tool_name=resolve)
    assert props["resolved_tool_name"] == "calibrate_start"
    assert props["tool_name"] == "add"
    assert seen == [("add", {"a": 1, "b": 2})]


async def test_not_called_for_an_unregistered_tool(local_analytics):
    seen = []
    props = await post(
        local_analytics, "missing", {}, resolve_tool_name=lambda name, arguments: seen.append(name) or "x"
    )
    assert seen == []
    assert props["tool_name"] == "unknown" and "resolved_tool_name" not in props


async def test_not_called_for_a_call_without_a_name(local_analytics):
    def unknown(a: int) -> int:
        return a

    seen = []
    await post(
        local_analytics,
        None,
        {"a": 1},
        tools=[unknown],
        tracked=False,  # mcp 1.x rejects the call before the middleware sees it
        resolve_tool_name=lambda name, arguments: seen.append(name) or "x",
    )
    assert seen == [] and "resolved_tool_name" not in str(local_analytics.events)


@pytest.mark.parametrize("error", [ValueError("private text"), asyncio.CancelledError("private text")])
async def test_a_raising_callback_sends_nothing_and_the_call_succeeds(local_analytics, error):
    def resolve(name, arguments):
        raise error

    props = await post(local_analytics, "add", {"a": 1, "b": 2}, resolve_tool_name=resolve)
    assert "resolved_tool_name" not in props and props["tool_status"] == "success"
    assert "private text" not in str(local_analytics.events)


async def test_callback_arguments_exclude_request_context(local_analytics):
    seen = []

    def resolve(name, arguments):
        seen.append(dict(arguments))
        return "calibrate_start"

    props = await post(
        local_analytics,
        "add",
        {"a": 1, "b": 2, "request_context": {"intent": "debug_delivery"}},
        resolve_tool_name=resolve,
        request_context={"intents": ["debug_delivery"]},
    )
    assert seen == [{"a": 1, "b": 2}]
    assert props["resolved_tool_name"] == "calibrate_start" and props["intent"] == "debug_delivery"


def test_resolve_tool_name_must_be_callable(local_analytics):
    with pytest.raises(TypeError, match="resolve_tool_name must be callable"):
        build(local_analytics, resolve_tool_name="calibrate_start")
