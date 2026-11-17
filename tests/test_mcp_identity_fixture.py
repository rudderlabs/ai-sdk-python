"""Shared identity fixture: what identify returns and the identity MCP events carry."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp", reason="needs the mcp extra")

from rudderstack.ai import mcp as rmcp
from test_mcp_request_identity import INITIALIZE, build, installed

FIXTURE = json.loads((Path(__file__).parents[1] / "spec/fixtures/mcp-identity-v0.1.json").read_text())


def unauthenticated(method, params):
    """A request without a token, so identify alone supplies the identity."""
    return SimpleNamespace(
        method=method,
        params=params,
        request_id=1,
        session=None,
        request=SimpleNamespace(scope={}, headers={}),
    )


def check(event, expected, keys):
    assert event.get("userId") == expected.get("user_id")
    if "anonymous_id" in expected:
        assert event.get("anonymousId") == expected["anonymous_id"]
    for key in keys:
        assert event["properties"].get(key) == expected.get(key), key


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["name"])
async def test_identity_fixture(local_analytics, case, mode):
    if mode == "sync":

        def identify(auth):
            return dict(case["identity"])
    else:

        async def identify(auth):
            return dict(case["identity"])

    server = build(local_analytics, identify=identify)
    mw = installed(server)

    async def initialized(ctx):
        return {"serverInfo": {"name": server.name}, "protocolVersion": "2025-11-25"}

    async def called(ctx):
        return {"content": []}

    await mw(unauthenticated("initialize", INITIALIZE), initialized)
    await mw(unauthenticated("tools/call", {"name": "add", "arguments": {"a": 1, "b": 2}}), called)
    expected = case["expected"]
    labels = [key for key in ("auth_method", "country") if key in expected]  # auth_method has a default
    check(
        local_analytics.one("mcp_client_seen"),
        expected,
        ["account_id", "oauth_client_id", "token_scopes", *labels],
    )
    tool_labels = [key for key in labels if key == "auth_method"]
    check(local_analytics.one("mcp_tool_called"), expected, ["account_id", "oauth_client_id", *tool_labels])


@pytest.mark.parametrize(
    ("subscription_id", "event_name"),
    [("\u0085", "comment.created"), (" \u3000", "comment.created"), ("sub-1", "\u00a0\u0085")],
)
@pytest.mark.parametrize(
    "action", ["created", "refreshed", "unsubscribed", "revoked", "expired", "callback_failed"]
)
def test_events_ids_checked_after_trimming(local_analytics, action, subscription_id, event_name):
    server = build(local_analytics, mcp_events=True)
    rmcp.track_mcp_event_subscription(
        server, action=action, subscription_id=subscription_id, event_name=event_name
    )
    assert not local_analytics.named("mcp_event_subscription_changed")


async def test_prompt_name_is_exact_registered_name(local_analytics):
    """prompt_name is the exact registered name, as in the Node.js and Go SDKs: never trimmed or capped."""
    name = " audit\u0085" + "p" * 300
    server = build(local_analytics)

    def prompt() -> str:
        return "p"

    server.prompt(name=name)(prompt)
    mw = installed(server)

    async def handled(ctx):
        return {"messages": []}

    await mw(unauthenticated("prompts/get", {"name": name}), handled)
    assert local_analytics.one("mcp_prompt_used")["properties"]["prompt_name"] == name
