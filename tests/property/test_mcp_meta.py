"""Property tests for the MCP ``_meta`` join: the only request data the server wrapper reads."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterator
from typing import Any

import pytest

pytest.importorskip("mcp.server.mcpserver", reason="needs the mcp extra")

from hypothesis import assume, given
from hypothesis import strategies as st
from mcp import Client
from property_support import Collect, json_value, spec_errors

import rudderstack.ai
from conftest import reset
from perf_fakes import mcp_server
from rudderstack.ai import mcp as rmcp
from rudderstack.ai._mcp_meta import INTERACTION_ID_META, TRACE_ID_META, mcp_meta
from rudderstack.ai.mcp import wrap_mcp_server

JOIN_KEYS = {INTERACTION_ID_META, TRACE_ID_META, "traceparent"}


def hex_field(length: int) -> st.SearchStrategy[str]:
    return st.text(alphabet="0123456789abcdef", min_size=length, max_size=length).filter(
        lambda s: s.strip("0") != ""
    )


traceparent = st.tuples(hex_field(32), hex_field(16), st.sampled_from(["00", "01"])).map(
    lambda t: (t[0], f"00-{t[0]}-{t[1]}-{t[2]}")
)
# IDs as an agent sends them: non-empty, no surrounding space, within the cap.
ids = st.uuids().map(str) | st.text(min_size=1, max_size=rmcp.ID_MAX_CHARS).filter(
    lambda s: s.strip() == s and s != ""
)
# Anything a client could put in `_meta`, sometimes with the keys the join reads. progressToken is a
# typed MCP field: the MCP SDK itself rejects a request whose token is not a string or number.
any_meta = st.builds(
    lambda rest, keys: {k: v for k, v in {**rest, **keys}.items() if k != "progressToken"},
    st.dictionaries(st.text(), json_value, max_size=6),
    st.fixed_dictionaries(
        {},
        optional={
            INTERACTION_ID_META: ids | json_value,
            TRACE_ID_META: hex_field(32) | json_value,
            "traceparent": traceparent.map(lambda t: t[1]) | st.text(),
        },
    ),
)


def join(meta: dict[str, Any]) -> tuple[str | None, str | None]:
    """``interaction_id`` and ``trace_id`` as ``wrap_mcp_server`` reads them from a request's ``_meta``."""
    return rmcp._cap(meta.get(INTERACTION_ID_META)), rmcp._trace_id(meta)


@given(any_meta)
def test_join_returns_only_bounded_non_empty_ids(meta: dict[str, Any]) -> None:
    for value in join(meta):
        assert value is None or (isinstance(value, str) and 0 < len(value) <= rmcp.ID_MAX_CHARS)


@given(st.text() | traceparent.map(lambda t: t[1]))
def test_reads_a_trace_id_from_a_traceparent_only_in_the_w3c_shape(value: str) -> None:
    trace = rmcp._trace_id({"traceparent": value})
    assert trace is None or re.fullmatch(r"(?!0{32})[0-9a-f]{32}", trace)


def w3c_field(length: int) -> st.SearchStrategy[str]:
    """A valid field, the same in uppercase, or all zeros."""
    return hex_field(length) | hex_field(length).map(str.upper) | st.just("0" * length)


@pytest.mark.xfail(
    strict=True,
    reason="SDK-6930: Python reads uppercase, version ff and all-zero parent IDs, and rejects later "
    "versions' extra fields (https://linear.app/rudderstack/issue/SDK-6930)",
)
@given(
    st.sampled_from(["00", "01", "ff", "FF"]) | w3c_field(2),
    w3c_field(32),
    w3c_field(16),
    w3c_field(2),
    st.sampled_from(["", "-", "-extra"]),
)
def test_reads_the_trace_id_exactly_when_a_traceparent_is_valid_w3c(
    version: str, trace: str, parent: str, flags: str, rest: str
) -> None:
    # The W3C rule: lowercase hex, not version ff, neither ID all zeros; version 00 is exactly 55
    # characters, and only later versions may add fields after the flags. Node.js and Go read 00 with
    # extra fields today (SDK-6930), so that case is left out.
    assume(version != "00" or rest == "")
    lower = all(f == f.lower() for f in (version, trace, parent, flags))
    valid = lower and version != "ff" and trace.strip("0") != "" and parent.strip("0") != ""
    assert rmcp._trace_id({"traceparent": f"{version}-{trace}-{parent}-{flags}{rest}"}) == (
        trace if valid else None
    )


@given(traceparent, json_value)
def test_prefers_a_valid_traceparent_over_the_trace_id_key(tp: tuple[str, str], other: Any) -> None:
    assert rmcp._trace_id({"traceparent": tp[1], TRACE_ID_META: other}) == tp[0]


class _Interaction:
    def __init__(self, interaction_id: str, trace_id: str | None) -> None:
        self.id = interaction_id
        self.trace_id = trace_id


@given(
    ids,
    st.none() | hex_field(32),
    st.dictionaries(st.text().filter(lambda k: k not in JOIN_KEYS), json_value, max_size=4),
)
def test_round_trips_the_ids_an_agent_sends_keeping_the_callers_keys(
    interaction_id: str, trace_id: str | None, existing: dict[str, Any]
) -> None:
    meta = mcp_meta(_Interaction(interaction_id, trace_id), existing)  # type: ignore[arg-type]
    assert meta is not None
    assert join(meta) == (interaction_id, trace_id)
    assert all(meta[k] == v for k, v in existing.items())


@pytest.fixture(scope="module")
def wrapped() -> Iterator[tuple[Any, Collect]]:
    analytics = Collect()
    server = mcp_server("property-mcp")
    wrap_mcp_server(server, analytics=analytics)
    yield server, analytics
    reset()


@given(meta=any_meta)
def test_wrap_mcp_server_returns_the_result_unchanged_and_sends_one_conforming_event(
    wrapped: tuple[Any, Collect], meta: dict[str, Any]
) -> None:
    server, analytics = wrapped

    async def call() -> Any:
        async with Client(server) as client:
            analytics.events.clear()
            return await client.call_tool("lookup_order", {"order": "A-1"}, meta=meta)  # type: ignore[arg-type]

    rudderstack.ai.configure(capture_content=False, emit_spans=False)
    result = asyncio.run(call())
    assert [getattr(c, "text", None) for c in result.content] == ["A-1: shipped"]
    called = analytics.named("mcp_tool_called")
    assert len(called) == 1
    interaction_id, trace_id = join(meta)
    # Without one from the client, the server mints its own.
    assert (
        called[0]["interaction_id"] == interaction_id
        if interaction_id
        else re.fullmatch(r"[0-9a-f-]{36}", called[0]["interaction_id"])
    )
    assert called[0].get("trace_id") == trace_id
    assert spec_errors(analytics.events) == []
