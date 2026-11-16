"""Shared caller-model fixture and caller_model on mcp_tool_called."""

import json
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="needs the mcp extra")

from rudderstack.ai import mcp as rmcp
from test_mcp_client_user_agent import call

FIXTURE = json.loads((Path(__file__).parents[1] / "spec/fixtures/mcp-caller-model-v0.1.json").read_text())


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["name"])
def test_caller_model(case):
    assert rmcp._caller_model(rmcp._mapping(case["meta"])) == (case["expected"] or {})


def test_keys_and_bound_match_shared_fixture():
    assert FIXTURE["meta_keys"] == [rmcp.META_AI_INVOCATION, rmcp.META_CODEX_TURN]
    assert FIXTURE["max_length"] == rmcp.LABEL_MAX_CHARS


async def test_codex_model_and_nothing_else_from_its_metadata(local_analytics):
    props = await call(
        local_analytics,
        "codex_cli_rs/0.167.0",
        meta={
            rmcp.META_CODEX_TURN: {
                "model": "gpt-5.2-codex",
                "workspaces": {"/Users/jane.doe/src/app": {"has_changes": True}},
            },
            rmcp.META_AI_INVOCATION: {"userIntent": "refund my order"},
        },
    )
    assert (props["caller_model"], props["caller_model_source"]) == ("gpt-5.2-codex", "client_metadata")
    sent = json.dumps(local_analytics.events)
    assert "jane.doe" not in sent and "refund my order" not in sent


async def test_stays_off_the_declared_tool_event(local_analytics):
    props = await call(
        local_analytics,
        "claude-code/2.1.322",
        meta={rmcp.META_AI_INVOCATION: {"model": "claude-opus-4-5"}},
        event_rules={"tools": {"add": "numbers_added"}},
    )
    assert props["caller_model"] == "claude-opus-4-5"
    assert "caller_model" not in local_analytics.one("numbers_added")["properties"]


async def test_absent_without_a_model(local_analytics):
    props = await call(local_analytics, "claude-code/2.1.322")
    assert "caller_model" not in props and "caller_model_source" not in props
