"""Shared fixture: interaction_id and trace_id from an MCP request's _meta."""

import json
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="needs the mcp extra")

from rudderstack.ai import mcp as rmcp

FIXTURE = json.loads((Path(__file__).parents[1] / "spec/fixtures/mcp-traceparent-v0.1.json").read_text())


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["name"])
def test_meta_join_keys(case):
    # As _request reads them.
    meta = rmcp._mapping(case["meta"])
    got = {
        "interaction_id": rmcp._join_id(meta.get(rmcp.META_INTERACTION_ID)),
        "trace_id": rmcp._trace_id(meta),
    }
    assert {k: v for k, v in got.items() if v is not None} == case["expected"]
