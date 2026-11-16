"""Shared traceparent fixture: trace_id from an MCP request's _meta.traceparent."""

import json
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="needs the mcp extra")

from rudderstack.ai import mcp as rmcp

FIXTURE = json.loads((Path(__file__).parents[1] / "spec/fixtures/mcp-traceparent-v0.1.json").read_text())


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["name"])
def test_trace_id_from_traceparent(case):
    assert rmcp._trace_id({rmcp.META_TRACEPARENT: case["traceparent"]}) == case["expected"]


def test_ignored_traceparent_falls_back_to_rudderstack_trace_id():
    meta = {rmcp.META_TRACEPARENT: "ff-" + "1" * 32 + "-" + "2" * 16 + "-01", rmcp.META_TRACE_ID: "t-1"}
    assert rmcp._trace_id(meta) == "t-1"
