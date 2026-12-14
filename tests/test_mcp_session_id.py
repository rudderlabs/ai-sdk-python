"""Shared fixture: mcp_session_id from the issued session ID and the Mcp-Session-Id header."""

import json
import re
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="needs the mcp extra")

from rudderstack.ai import mcp as rmcp

DERIVED = json.loads((Path(__file__).parents[1] / "spec/fixtures/mcp-derived-session-v0.1.json").read_text())
FIXTURE = json.loads((Path(__file__).parents[1] / "spec/fixtures/mcp-session-id-v0.1.json").read_text())


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["name"])
def test_session_id(case):
    assert rmcp._session_id(case["issued"], case["header"]) == case["expected"]


MINTED = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


@pytest.mark.parametrize("case", DERIVED["cases"], ids=lambda case: case["name"])
def test_derived_session(case):
    states: dict[str, rmcp._ServerState] = {}
    labels: dict[str, str] = {}
    for step in case["steps"]:
        identity = rmcp._Identity()
        for key in ("user_id", "anonymous_id", "account_id", "oauth_client_id"):
            if step[key] is not None:
                identity.set_id(key, step[key])
        state = states.setdefault(step["server_name"], rmcp._ServerState())
        session, source = rmcp._derive_session(
            state,
            step["server_name"],
            identity,
            step["client_name"],
            step["meta"] or {},
            step["issued"],
            step["header"],
            step["at_ms"],
        )
        assert source == step["expected_source"]
        expected = step["expected_session"]
        if expected is not None and expected.startswith("@"):
            assert MINTED.fullmatch(session)
            assert labels.setdefault(expected, session) == session
            assert [k for k, v in labels.items() if v == session] == [expected]
        else:
            assert session == expected
