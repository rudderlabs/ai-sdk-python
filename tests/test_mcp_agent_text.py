"""Shared fixture: call_reason, capability_detail and feedback_text as an MCP server sends them."""

import json
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="needs the mcp extra")

import rudderstack.ai
from rudderstack.ai import mcp as rmcp

FIXTURE = json.loads((Path(__file__).parents[1] / "spec/fixtures/mcp-agent-text-v0.1.json").read_text())


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["name"])
def test_agent_text(local_analytics, case):
    if case["redaction"] == "off":
        rudderstack.ai.configure(redact=False)
    max_chars = FIXTURE["max_chars"][case["field"]]
    assert rmcp._Middleware._masked(case["text"], max_chars) == case["expected"]


def test_fixture_limits_match():
    assert FIXTURE["max_chars"] == {
        "call_reason": rmcp.TEXT_MAX_CHARS,
        "capability_detail": rmcp.TEXT_MAX_CHARS,
        "feedback_text": rmcp.FEEDBACK_MAX_CHARS,
    }
