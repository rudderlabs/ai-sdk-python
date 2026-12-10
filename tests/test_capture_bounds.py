"""Content capture stays within its bounds whatever the app hands it."""

from __future__ import annotations

import codecs
import functools
import hashlib
import itertools
import json
import sys
import time
import tracemalloc
import types
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

import rudderstack.ai as ai
from rudderstack.ai._call_content import (
    MAX_NODES,
    Projection,
    _json_size,
    _plain_or_none,
    _product_plain_or_none,
    _tool_calls_of,
    capture_attributes,
    capture_properties,
    capture_value,
    null_values,
    strip_binary,
)


def nodes(value: Any) -> int:
    if isinstance(value, dict):
        return 1 + sum(nodes(v) for v in value.values())
    if isinstance(value, list):
        return 1 + sum(nodes(v) for v in value)
    return 1


RUNAWAY = 20  # baselines; every run here takes at most 5


@functools.cache
def baseline(traced: bool) -> float:
    """Seconds to capture MAX_NODES plain values, best of three, timed as :func:`bounded` times a run.

    A slow runtime, coverage or a busy runner slows this as much as the run it is compared with.
    """
    value = [[i] for i in range(MAX_NODES // 2 - 1)]  # 99,999 values: nothing is cut
    times = []
    for _ in range(3):
        if traced:
            tracemalloc.start()
        started = time.perf_counter()
        try:
            strip_binary(value)
        finally:
            if traced:
                tracemalloc.stop()
        times.append(time.perf_counter() - started)
    return min(times)


def bounded(run: Callable[[], Any], *, mib: int) -> Any:
    """Within ``mib`` of traced memory; the time cap, RUNAWAY baselines, is loose: it only fails a runaway."""
    limit = RUNAWAY * baseline(traced=True)
    tracemalloc.start()
    started = time.perf_counter()
    try:
        result = run()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert time.perf_counter() - started < limit
    assert peak < mib * 2**20
    return result


def test_module_in_interaction_context_is_left_out(analytics: Any) -> None:
    ai.configure(emit_spans=True)
    interaction = ai.start_interaction(user_id="u", context={"tenant": "t", "lib": codecs})

    def run() -> None:
        with interaction.activate(), ai.span(name="lookup", operation="retrieval"):
            pass

    bounded(run, mib=4)
    interaction.end()
    context = analytics.one("ai_otel_span")["context"]
    assert context["tenant"] == "t"
    assert "lib" not in context


class Graph:
    def __init__(self, children: list[Any]) -> None:
        self.children = children


class Fan(Mapping[int, Any]):
    """Builds a new child on every read, so no two reads share an object."""

    reads = 0

    def __getitem__(self, key: int) -> Any:
        Fan.reads += 1
        return Fan()

    def __iter__(self) -> Iterator[int]:
        return iter(range(8))

    def __len__(self) -> int:
        return 8


class Endless(Sequence[int]):
    """Claims ten items but never raises IndexError, so iteration never ends on its own."""

    reads = 0

    def __getitem__(self, index: Any) -> Any:
        Endless.reads += 1
        return index

    def __len__(self) -> int:
        return 10


def shared_graph() -> Graph:
    graph = Graph([])
    for _ in range(40):
        graph = Graph([graph] * 4)  # 41 objects, 4**40 paths
    return graph


class OddKeys(Mapping[Any, Any]):
    """Endless tuple keys, which a portable capture leaves out."""

    reads = 0

    def __getitem__(self, key: Any) -> Any:
        OddKeys.reads += 1
        return key

    def __iter__(self) -> Iterator[Any]:
        return ((i,) for i in itertools.count())

    def __len__(self) -> int:
        return 10


def shared_tuples() -> tuple[Any, ...]:
    value: tuple[Any, ...] = ()
    for _ in range(40):
        value = (value, value)
    return value


def shared_dicts() -> dict[str, Any]:
    value: dict[str, Any] = {}
    for _ in range(40):
        value = {"a": value, "b": value}  # 41 dicts, 2**40 paths
    return value


def _wrappers() -> list[dict[str, Any]]:
    data = [0] * 25_000
    return [{"type": "Buffer", "data": data} for _ in range(70_000)]  # distinct wrappers, one data list


WALKS: dict[str, Callable[[], Any]] = {
    "shared": lambda: strip_binary(shared_graph()),
    "generated": lambda: strip_binary(Fan()),
    "endless": lambda: strip_binary(Endless()),
    "product": lambda: _product_plain_or_none(shared_graph()),
    "null_values": lambda: null_values(shared_dicts()),
    "properties": lambda: capture_properties({"result": shared_dicts()}, shared_dicts(), True)[0],
    "odd_keys": lambda: strip_binary(OddKeys()),
    "result_size": lambda: capture_properties({}, shared_tuples(), True)[0],
    "raw_generated_result": lambda: capture_properties({}, Fan(), True)[0],
    "shared_buffers": lambda: strip_binary([{"type": "Buffer", "data": [0] * 25_000}] * 70_000),
    "shared_buffer_data": lambda: strip_binary(_wrappers()),
    "tool_calls": lambda: _tool_calls_of([{"name": "t", "arguments": ["v"] * 90_000}] * 50, _plain_or_none),
    "product_tool_calls": lambda: _tool_calls_of(
        [{"name": "t", "arguments": ["v"] * 90_000}] * 50, _product_plain_or_none
    ),
}


@pytest.mark.parametrize("walk", WALKS.values(), ids=WALKS.keys())
def test_wide_deep_graph_keeps_at_most_max_nodes(walk: Callable[[], Any]) -> None:
    Fan.reads = Endless.reads = OddKeys.reads = 0
    assert nodes(bounded(walk, mib=48)) <= MAX_NODES
    # Each read of a generated value is kept by the budget or ends the loop of a container that was kept.
    assert Fan.reads + Endless.reads + OddKeys.reads <= 2 * MAX_NODES


class Dumped:
    calls = 0

    def model_dump(self) -> dict[str, Any]:
        Dumped.calls += 1
        return {"text": "tail"}


@pytest.mark.parametrize("make", [lambda: ["tail"], Dumped], ids=["list", "serializer"])
def test_a_root_the_budget_cut_leaves_later_roots_whole(make: Callable[[], Any]) -> None:
    Dumped.calls = 0
    shared = make()
    out = capture_attributes({"large": ["v"] * (MAX_NODES - 2) + [shared], "small": shared})
    assert out["large"][-1] in ([], {})
    assert out["small"] == ({"text": "tail"} if isinstance(shared, Dumped) else ["tail"])
    assert Dumped.calls == (1 if isinstance(shared, Dumped) else 0)


class SharedDump:
    def model_dump(self) -> list[Any]:
        return [[0] * 270] * 1000  # one list at 1,000 places: 271,001 values once expanded


def test_a_serialized_result_is_sized_whole_as_without_the_budget() -> None:
    # The size isn't captured content, so the budget never shortens it.
    assert capture_properties({}, SharedDump(), True)[1] == compact([[0] * 270] * 1000)
    assert capture_properties({}, [[0] * 270] * 1000, True)[1] == compact([[0] * 270] * 1000)


def test_tool_calls_without_arguments_keep_their_budget() -> None:
    calls = _tool_calls_of([{"name": "t"}] * 40_000)  # 80,001 values: within the budget
    assert len(calls) == 40_000


def test_a_tool_call_id_counts_one_value_of_the_budget() -> None:
    calls = _tool_calls_of([{"id": "c", "name": "t"}] * 33_334)  # the field, then 3 values a call
    assert len(calls) == 33_333
    assert calls[-1] == {"id": "c", "name": "t"}


class ToolUse:
    def model_dump(self) -> dict[str, Any]:
        return {"content": [{"input": {"vals": list(range(60_000))}}]}


def test_a_projection_counts_only_what_it_projects() -> None:
    out = capture_value(Projection(ToolUse(), lambda r: r["content"][0]["input"]))
    assert len(out["vals"]) == 60_000  # within the budget, as before


@pytest.mark.parametrize("padding", [["x"] * 100_000, [["x"] * 1_000] * 200], ids=["resolve", "copy"])
def test_a_media_mapping_the_budget_cut_loses_its_payload(padding: list[Any]) -> None:
    value = {"base64": "PAYLOAD", "padding": padding, "type": "image"}  # the marker comes after the cut
    for out in (strip_binary(value), _product_plain_or_none(value)):
        assert "base64" not in out and "padding" in out


class FreshRows(list[Any]):
    """Builds new rows on every iteration, so their ids can come round again."""

    def __iter__(self) -> Iterator[Any]:
        return iter([["x" * (i % 7 + 1)] * (i % 5) for i in range(40)])


def test_json_size_of_values_built_while_read() -> None:
    assert _json_size(FreshRows()) == compact(list(FreshRows()))


def test_a_buffer_the_budget_cut_before_its_type_loses_its_bytes() -> None:
    out = strip_binary({"content": {"data": [65] * MAX_NODES, "type": "Buffer"}})
    assert out == {"content": {}}


def test_a_module_with_model_dump_is_left_out() -> None:
    module = types.ModuleType("exported")
    module.model_dump = lambda: {"secret": "value"}  # type: ignore[attr-defined]
    assert strip_binary({"keep": 1, "module": module}) == {"keep": 1}


def test_a_projection_reads_past_a_large_field_of_its_source() -> None:
    source = {"unused": [0] * MAX_NODES, "text": "tail"}
    assert capture_value(Projection(source, lambda r: r.get("text"))) == "tail"  # as base


def test_sibling_projections_share_one_source_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    import rudderstack.ai._call_content as call_content

    monkeypatch.setattr(call_content, "MAX_SOURCE_NODES", 1_000)
    reads = []
    source = {"rows": list(range(5_000))}  # over the source budget, so never memoised

    def project(r: Any) -> Any:
        reads.append(len(r["rows"]))
        return len(r["rows"])

    capture_value([Projection(source, project) for _ in range(5)])
    assert reads[0] == 998 and sum(reads) == 998  # one source walk between the siblings, not five


def test_a_large_span_attribute_leaves_the_usage_summary_whole() -> None:
    # The summary isn't captured content, so it reads the attributes whole, as without the budget.
    from types import SimpleNamespace

    from rudderstack.ai._span_event import gen_ai_summary

    attributes = {
        "app.rows": tuple(range(100_005)),
        "gen_ai.usage.input_tokens": 7,
        "gen_ai.request.model": "m",
    }
    summary = gen_ai_summary(SimpleNamespace(attributes=attributes))
    assert summary["input_tokens"] == 7 and summary["request_model"] == "m"


def test_the_copy_pass_reports_a_cut_the_resolve_pass_did_not_make() -> None:
    from rudderstack.ai._call_content import _Budget, _Pass, byte_free

    capture, copied = _Pass(), _Budget()
    resolved = capture.resolve({"_meta": {"rows": [[0] * 270] * 1000}, "content": [{"type": "text"}]})
    assert not capture.cut  # the rows are shared, so resolving them stays within the budget
    assert "content" not in byte_free(resolved, copied) and copied.cut  # copying them does not


def test_budget_spent_before_an_odd_key_keeps_the_prefix() -> None:
    value = {**{f"k{i}": i for i in range(MAX_NODES - 1)}, (1,): "odd"}
    assert len(_product_plain_or_none(value)) == MAX_NODES - 1
    assert _product_plain_or_none({"k": 1, (1,): "odd"}) is None


@pytest.mark.parametrize("emit_spans", [False, True])
def test_wide_deep_graph_in_call_content_is_bounded(analytics: Any, emit_spans: bool) -> None:
    ai.configure(emit_spans=emit_spans, emit_llm_calls=True, capture_content=True)
    interaction = ai.start_interaction(user_id="u", emit_prompt=False)
    limit = RUNAWAY * baseline(traced=False)
    started = time.perf_counter()  # memory is covered per walk above; tracemalloc here only slows it
    interaction.record_call(
        provider="openai", model="m", output_tool_calls=[{"name": "lookup", "arguments": shared_graph()}]
    )
    assert time.perf_counter() - started < limit
    interaction.end()
    assert analytics.named("ai_llm_response_received")


@pytest.mark.parametrize("emit_spans", [False, True])
def test_budget_changes_only_captured_content(analytics: Any, prices: None, emit_spans: bool) -> None:
    ai.configure(emit_spans=emit_spans, emit_llm_calls=True, capture_content=True)
    for arguments in ({"q": "small"}, shared_graph()):
        with ai.ai_interaction(user_id="u", emit_prompt=False) as interaction:
            interaction.record_call(
                provider="openai",
                model="gpt-4o-mini",
                input_tokens=1200,
                output_tokens=300,
                cached_input_tokens=200,
                output_tool_calls=[{"name": "lookup", "arguments": arguments}],
            )
    varying = {"conversation_id", "interaction_id", "latency_ms", "output_tool_calls"}
    for name, tokens, cost in (
        ("ai_llm_response_received", "input_tokens", "cost_usd"),
        ("ai_response_received", "total_input_tokens", "total_cost_usd"),
    ):
        small, capped = (
            {k: v for k, v in e["properties"].items() if k not in varying} for e in analytics.named(name)
        )
        assert small == capped
        assert small[tokens] == 1200 and small[cost] > 0


async def _coroutine() -> None:
    pass


def test_non_data_objects_are_left_out_like_functions() -> None:
    try:
        raise ValueError
    except ValueError as error:
        trace = error.__traceback__
    frame = sys._getframe()
    coroutine = _coroutine()
    opaque = {
        "module": codecs,
        "class": Graph,
        "function": nodes,
        "method": [].append,
        "frame": frame,
        "code": frame.f_code,
        "traceback": trace,
        "generator": (x for x in ()),
        "coroutine": coroutine,
    }
    try:
        assert strip_binary({"keep": 1, **opaque}) == {"keep": 1}
        assert strip_binary(list(opaque.values())) == [None] * len(opaque)
    finally:
        coroutine.close()


BUDGET = json.loads((Path(__file__).parents[1] / "spec/fixtures/capture-budget-v0.1.json").read_text())


def build(v: Any) -> Any:
    """Fixture descriptors: ``$repeat`` and ``$nest`` refer to one built value from many places."""
    if isinstance(v, list):
        return [build(x) for x in v]
    if not isinstance(v, dict):
        return v
    if "$repeat" in v:
        return [build(v["$repeat"])] * v["times"]
    if "$nest" in v:
        value = build(v["$nest"])
        for _ in range(v["depth"]):
            value = dict.fromkeys(v["keys"], value) if "keys" in v else [value] * v["width"]
        return value
    return {k: build(x) for k, x in v.items()}


def test_budget_fixture_names_max_nodes() -> None:
    assert BUDGET["max_nodes"] == MAX_NODES


@pytest.mark.parametrize("case", BUDGET["cases"], ids=lambda c: c["name"])
def test_capture_budget_fixture(case: dict[str, Any]) -> None:
    out = strip_binary(build(case["input"]))
    if "expected" in case:
        assert out == build(case["expected"])
    else:
        assert nodes(out) == case["expected_nodes"]
        text = json.dumps(out, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        assert hashlib.sha256(text.encode()).hexdigest() == case["expected_sha256"]


@pytest.mark.parametrize("case", BUDGET["result_size_cases"], ids=lambda c: c["name"])
def test_result_size_fixture(analytics: Any, case: dict[str, Any]) -> None:
    ai.configure(event_rules={"tools": {"lookup": "looked_up"}})
    with ai.ai_interaction(user_id="u") as interaction:
        interaction.record_tool_call(tool_call_ids=["1"], tool_names=["lookup"])
        interaction.record_tool_result("1", result=build(case["input"]))
    assert analytics.one("looked_up")["properties"]["result_size_bytes"] == case["result_size_bytes"]


def compact(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())


def test_json_size_adds_a_shared_value_at_every_place() -> None:
    shared = {"k": "vé", "n": [1, 2.5, None]}
    value = {"a": shared, "b": [shared, shared, (shared,)], 1: shared}
    assert _json_size(value) == compact(value)
    deep = shared_dicts()
    assert _json_size(deep) == 13 * 2**40 - 11  # level n is 11 + 2 * level n-1 bytes, from {} at 2


def test_json_size_raises_where_json_does() -> None:
    cycle: list[Any] = []
    cycle.append(cycle)
    for value in (cycle, {(1,): 1}, [b"x"], {"d": time}):
        with pytest.raises((ValueError, TypeError)):
            _json_size(value)


_leaves = st.none() | st.booleans() | st.integers() | st.floats() | st.text()
_keys = st.text() | st.integers() | st.floats() | st.booleans() | st.none()
_values = st.recursive(
    _leaves,
    lambda inner: st.lists(inner) | st.tuples(inner, inner) | st.dictionaries(_keys, inner),
    max_leaves=40,
)


@given(_values)
def test_json_size_equals_the_compact_json_length(value: Any) -> None:
    assert _json_size(value) == compact(value)


def _deep_size(levels: int) -> int:
    size = 2  # {}
    for _ in range(levels):
        size = 11 + 2 * size  # {"a":…,"b":…}
    return size


def test_an_mcp_result_is_sized_and_read_without_expanding_it() -> None:
    from rudderstack.ai._call_content import _Budget, _Pass, byte_free
    from rudderstack.ai.mcp import _content_types, _mapping, _paginated, _result_size, _signal_view

    def run() -> tuple[int, list[str], bool]:
        result = {
            "content": [{"type": "text", "text": "x"}],
            "structuredContent": {"deep": shared_dicts(), "nextCursor": "p2"},
            "_meta": shared_dicts(),
        }
        capture, copied = _Pass(), _Budget()
        whole = capture.resolve(result)  # shared, so this pass fits: only the copy is cut
        byte_free(whole, copied)
        assert copied.cut
        view = _signal_view(whole)
        return _result_size(_mapping(whole)), _content_types(view), _paginated(view)

    size, types, paginated = bounded(run, mib=48)  # the budgeted copy itself
    head = len('{"content":[{"type":"text","text":"x"}],"structuredContent":{"deep":')
    assert size == head + _deep_size(40) + len(',"nextCursor":"p2"}}')
    assert types == ["text", "structured"] and paginated


def test_a_span_summary_never_copies_an_attribute_it_does_not_read() -> None:
    from types import SimpleNamespace

    from rudderstack.ai._span_event import gen_ai_summary

    span = SimpleNamespace(attributes={"app.deep": shared_dicts(), "gen_ai.usage.input_tokens": 7})
    assert bounded(lambda: gen_ai_summary(span), mib=4)["input_tokens"] == 7


def test_a_classifier_sees_the_newest_messages_past_the_budget(analytics: Any) -> None:
    # A classifier's input isn't captured content, so it gets every message, as without the budget.
    from callback_support import recording_classifier

    seen: list[Any] = []
    ai.configure(classifier={"classify": recording_classifier(seen)}, capture_content=True)
    messages = [{"role": "user", "parts": [{"type": "text", "content": f"m{i}"}]} for i in range(40_000)]
    with ai.ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="m", input_messages=messages, output_text="done")
    assert ai.flush(5)
    assert [m["content"] for m in seen[0].history[-2:]] == ["m39997", "m39998"]  # m39999 is the prompt


def test_a_streamed_delta_view_keeps_its_text_past_the_budget(analytics: Any) -> None:
    # The stream reads text from this view, so a large field before the text can't hide it.
    from rudderstack.ai._intercept import BaseStreamObserver

    class Delta:
        def model_dump(self) -> dict[str, Any]:
            return {"padding": [0] * 100_005, "content": "tail"}

    ai.configure(emit_llm_calls=True, capture_content=True)
    with ai.ai_interaction(user_id="u") as interaction:
        observer = BaseStreamObserver(interaction, False, "m", "openai")
        assert observer.shown(Delta())["content"] == "tail"


class EndlessList(list[int]):
    """Non-empty, but iterating it never ends."""

    def __iter__(self) -> Iterator[int]:
        return itertools.count()


def test_an_endless_raw_result_is_not_sized(monkeypatch: pytest.MonkeyPatch) -> None:
    import rudderstack.ai._call_content as call_content

    monkeypatch.setattr(call_content, "MAX_SOURCE_NODES", 10_000)  # the same stop, reached sooner
    assert bounded(lambda: capture_properties({}, EndlessList([1]), True)[1], mib=48) is None


def test_each_tool_call_s_arguments_are_their_own_captured_value(analytics: Any) -> None:
    from rudderstack.ai import ToolRule

    ai.configure(
        capture_content=True,
        emit_llm_calls=True,
        redact=False,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties=lambda a, r: {"input": a})}},
    )
    interaction = ai.start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(
        tool_call_ids=["big", "small"],
        tool_names=["fill", "lookup"],
        tool_args=[[0] * 100_005, {"q": "tail"}],
    )
    interaction.record_tool_result("small", result="ok", error=False)
    interaction.end()
    assert analytics.one("looked_up")["properties"]["input"] == {"q": "tail"}
