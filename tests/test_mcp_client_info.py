"""Shared fixture: client_name, client_title and client_version on MCP events."""

import json
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="needs the mcp extra")

from rudderstack.ai import mcp as rmcp

FIXTURE = json.loads((Path(__file__).parents[1] / "spec/fixtures/mcp-client-info-v0.1.json").read_text())


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["name"])
def test_client_values(case):
    check = rmcp._client_version if case["field"] == "client_version" else rmcp._client_text
    assert check(case["value"]) == case["expected"]


def test_fixture_constants_match():
    assert FIXTURE["version_pattern"] == rmcp._CLIENT_VERSION.pattern
    assert FIXTURE["max_chars"] == rmcp.LABEL_MAX_CHARS
