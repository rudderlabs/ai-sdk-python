"""Fields that aren't captured content equal main's, computed as main did, shared graphs included."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from rudderstack.ai._call_content import (
    _NULL,
    _Budget,
    _Pass,
    _uncut,
    byte_free,
    capture_properties,
    whole_budget,
)
from rudderstack.ai._span_event import _SUMMARY_KEYS, _read
from rudderstack.ai.mcp import _content_types, _mapping, _paginated, _result_size, _signal_view


def shared(levels: int) -> dict[str, Any]:
    value: dict[str, Any] = {"leaf": "x"}
    for _ in range(levels):
        value = {"a": value, "b": value}  # 2**levels paths, small enough for main to expand
    return value


class Dumps(BaseModel):
    rows: list[Any]


def broken() -> Any:
    class Broken:
        def model_dump(self) -> Any:
            raise ValueError("no")

    return Broken()


RESULTS: dict[str, Any] = {
    "plain": {"content": [{"type": "text", "text": "hi"}], "structuredContent": {"nextCursor": "p2"}},
    "shared_meta": {"content": [{"type": "text", "text": "x"}], "_meta": shared(12)},
    "shared_structured": {"content": [], "structuredContent": {"deep": shared(12), "next_cursor": "c"}},
    "shared_blocks": {"content": [{"type": "image", "data": "QUJD" * 50, "mimeType": "image/png"}] * 3000},
    "over_budget_rows": {
        "content": [{"type": "text", "text": "x"}],
        "structuredContent": {"rows": [[0] * 270] * 1000},
    },
    "serialized": {"content": [{"type": "resource", "resource": Dumps(rows=[[1, 2]] * 60_000)}]},
    "failed_serializer": {"content": [{"type": "text", "text": "x"}], "structuredContent": broken()},
    "data_uri_cursor": {"content": [], "nextCursor": "data:text/plain;base64,QUJD"},
    "dropped": {"content": [{"type": "text", "text": "x"}, print], "structuredContent": print},
    "tuples_and_keys": {
        "content": ({"type": "text"}, {"type": "audio"}),
        "structuredContent": {1: "a", None: "b"},
    },
    "unicode": {
        "content": [{"type": "text", "text": "héllo ✓" * 1000}],
        "structuredContent": {"nextCursor": ""},
    },
}


def main_nulls(value: Any) -> Any:
    """Main's ``null_values``: no budget."""
    if value is _NULL:
        return None
    if isinstance(value, dict):
        return {k: main_nulls(v) for k, v in value.items()}
    if isinstance(value, list):
        return [main_nulls(v) for v in value]
    return value


def main_resolve(value: Any) -> Any:
    return _uncut(_Pass(), value)  # main's resolve had no budget


@pytest.mark.parametrize("result", RESULTS.values(), ids=RESULTS.keys())
def test_mcp_result_fields_equal_mains(result: Any) -> None:
    capture, copied = _Pass(), _Budget()
    resolved = capture.resolve(result)
    cut = bool(capture.cut) or bool(byte_free(resolved, copied) is not None and copied.cut)
    whole = _uncut(capture, result) if cut else resolved
    view = _signal_view(whole) if cut else _mapping(byte_free(resolved))

    main = main_resolve(result)
    main_copy = _mapping(byte_free(main, whole_budget()))
    main_body = {k: v for k, v in _mapping(main_nulls(main)).items() if k != "_meta"}
    main_size = len(json.dumps(main_body, separators=(",", ":"), ensure_ascii=False, default=str).encode())

    assert _result_size(_mapping(whole)) == main_size
    assert _content_types(view) == _content_types(main_copy)
    assert _paginated(view) == _paginated(main_copy)


TOOL_RESULTS = {
    **RESULTS,
    "model": Dumps(rows=[[1, 2]] * 60_000),
    "shared_model": Dumps(rows=[shared(12)] * 3),
}


@pytest.mark.parametrize("result", TOOL_RESULTS.values(), ids=TOOL_RESULTS.keys())
def test_tool_rule_result_size_equals_mains(result: Any) -> None:
    capture = _Pass()
    resolved = _uncut(capture, result)
    # Main sized the raw result unless its own serializer ran, and recorded no size when json.dumps failed.
    target = main_nulls(resolved) if id(result) in capture.serialized else result
    try:
        expected: int | None = len(json.dumps(target, ensure_ascii=False, separators=(",", ":")).encode())
    except (TypeError, ValueError):
        expected = None
    assert capture_properties({}, result, True)[1] == expected


ATTRIBUTES: dict[str, dict[str, Any]] = {
    "summary_only": {"gen_ai.usage.input_tokens": 7, "gen_ai.request.model": "m"},
    "large_neighbour": {"app.rows": tuple(range(200_000)), "gen_ai.usage.output_tokens": 3},
    "shared_neighbour": {"app.deep": shared(12), "gen_ai.response.finish_reasons": ("stop", "length")},
    "data_uri": {"gen_ai.request.model": "data:text/plain;base64,QUJD", "gen_ai.system": "openai"},
    "dropped_plural": {"gen_ai.response.finish_reasons": b"x", "gen_ai.response.finish_reason": "STOP"},
}


@pytest.mark.parametrize("attributes", ATTRIBUTES.values(), ids=ATTRIBUTES.keys())
def test_span_summary_reads_equal_mains(attributes: dict[str, Any]) -> None:
    main = byte_free(attributes, whole_budget())  # main copied the whole map
    expected = {k: main[k] for k in _SUMMARY_KEYS if k in main}
    assert _read(SimpleNamespace(attributes=attributes), _SUMMARY_KEYS) == expected
