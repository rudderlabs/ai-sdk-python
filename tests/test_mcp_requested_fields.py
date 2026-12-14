"""Shared fixture: requested_fields of an elicitation as an MCP server sends them."""

import json
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="needs the mcp extra")

import rudderstack.ai
from rudderstack.ai import mcp as rmcp

FIXTURE = json.loads(
    (Path(__file__).parents[1] / "spec/fixtures/mcp-requested-fields-v0.1.json").read_text(encoding="utf-8")
)


def test_fixture_limits_match():
    assert (FIXTURE["max_chars"], FIXTURE["max_items"]) == (rmcp.LABEL_MAX_CHARS, rmcp.LIST_MAX_ITEMS)


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["name"])
def test_requested_fields(case):
    assert rmcp._requested_fields({"params": case["params"]}) == case["expected"]


def test_only_the_built_in_rules_run(local_analytics):
    params = {"requestedSchema": {"properties": {"ann@example.com": {}, "ok": {}}}}
    rudderstack.ai.configure(redact=False)
    assert rmcp._requested_fields({"params": params}) == ["ok"]
    rudderstack.ai.configure(redact=lambda text: "hooked")
    assert rmcp._requested_fields({"params": params}) == ["ok"]


def test_a_name_over_32000_code_points_is_left_out():
    params = {"requestedSchema": {"properties": {"a" * 32_001: {}, "ok": {}}}}
    assert rmcp._requested_fields({"params": params}) == ["ok"]


def test_a_failing_mapping_gives_no_names():
    class Failing(dict):
        def __iter__(self):
            raise RuntimeError("app mapping")

    assert rmcp._requested_fields({"params": {"requestedSchema": {"properties": Failing(ok={})}}}) is None

    class FailingRequest(dict):
        def get(self, *args):
            raise RuntimeError("app mapping")

    assert rmcp._requested_fields(FailingRequest(params={})) is None
