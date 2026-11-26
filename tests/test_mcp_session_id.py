"""Shared fixture: mcp_session_id from the issued session ID and the Mcp-Session-Id header."""

import json
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="needs the mcp extra")

from rudderstack.ai import mcp as rmcp

FIXTURE = json.loads((Path(__file__).parents[1] / "spec/fixtures/mcp-session-id-v0.1.json").read_text())


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["name"])
def test_session_id(case):
    assert rmcp._session_id(case["issued"], case["header"]) == case["expected"]
