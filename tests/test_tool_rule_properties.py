"""Shared tool-rule property fixture and Python capture regressions."""

import asyncio
import base64
import collections
import copy
import gc
import hashlib
import importlib
import itertools
import json
import random
import tracemalloc
import weakref
from collections import OrderedDict, UserDict
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel, Field, PrivateAttr, RootModel, SecretStr, field_serializer

from rudderstack.ai import ToolRule, _call_content, configure, start_interaction
from rudderstack.ai._call_content import MAX_NODES, Projection
from serializer_support import Hiding

FIXTURE_PATH = Path(__file__).parents[1] / "spec/fixtures/tool-rule-properties-v0.1.json"
FIXTURE = json.loads(FIXTURE_PATH.read_bytes())
CANARY = "PRIVATE_CANARY"
KNOWN_CASE_IDS = frozenset(
    [
        "A1-delete-nested-key",
        "A2-two-properties-share-a-report",
        "A3-result-is-the-arguments-object",
        "A5-rule-built-object",
        "A7-refilled-list",
        "A8-changed-scalar-and-replaced-child",
        "A9-masked-nested-value",
        "B1-marker-deleted-map-python",
        "B1-marker-deleted-list-item-python",
        "B2-marker-added-data-replaced",
        "B4-list-item-removed",
        "M1-deleted-key-through-handler",
        "M1-deleted-key-through-result",
        "M2-middleware-replaced-object",
        "M4-masked-field-through-handler",
        "M4-masked-field-through-result",
        "M10-rule-masks-handler-field",
        "M10-rule-masks-result-field",
        "M11-rule-change-keeps-middleware-mask",
        "M12-unchanged-handler-list",
        "M5-dropped-list-item",
        "M6-replaced-list-item",
        "M7-under-dropped-item",
        "M7-under-item-replaced-by-string",
        "M7-under-removed-key",
        "M8-first-item-removed",
        "M9-bytes-first-list",
        "M20-middleware-added-key",
        "M21-reordered-list-keeps-rule-deletion",
        "M22-masked-scalar-copied-out",
        "S1-fits-after-deletions",
    ]
)
MCP_ADAPTERS = ["python_mcp_v1", "python_mcp_v2"]  # as the serializer fixture's mcp_delivered scenario


def materialize(value):
    """A fixture value with its descriptors made native."""
    if isinstance(value, list):
        return [materialize(v) for v in value]
    if not isinstance(value, dict):
        return value
    if "$bytes" in value:
        return base64.b64decode(value["$bytes"])
    if "$string" in value:
        return value["$string"]["repeat"] * value["$string"]["count"]
    return {k: materialize(v) for k, v in value.items()}


def at(roots, path):
    """The live object at ``<root>.<path>``; a numeric segment is a list index."""
    root, *segments = path.split(".")
    value = roots[root]
    for segment in segments:
        value = value[int(segment)] if isinstance(value, list) else value[segment]
    return value


def rule_for(setup, roots):
    """The fixture's rule: applies the edits to its live inputs, then returns ``setup.returns``."""

    def returned(value):
        if isinstance(value, dict) and "$ref" in value:
            return at(roots, value["$ref"])
        if isinstance(value, dict) and "$copy" in value:
            return {k: v for k, v in at(roots, value["$copy"]).items() if k not in value["without"]}
        return materialize(value)

    def properties(args, result):
        roots.update(arguments=args, result=result)
        for edit in setup["edits"]:
            target = at(roots, edit["ref"])
            if edit["op"] == "delete":
                del target[edit["key"]]
            elif edit["op"] == "set":
                target[edit["key"]] = materialize(edit["value"])
            elif edit["op"] == "remove_index":
                del target[edit["index"]]
            elif edit["op"] == "replace_items":
                target[:] = materialize(edit["value"])
            else:
                raise AssertionError(f"unknown edit: {edit['op']}")
        return {name: returned(value) for name, value in setup["returns"].items()}

    return ToolRule("looked_up", properties=properties)


def direct_report(setup):
    arguments = materialize(setup["arguments"])
    configure(event_rules={"tools": {"lookup": rule_for(setup, {})}})
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[arguments])
    if "result" in setup:
        same = setup["result"] == {"$same": "arguments"}
        interaction.record_tool_result("t", result=arguments if same else materialize(setup["result"]))
    interaction.end()


def mcp_wire(structured):
    text = json.dumps(structured, default=str)
    return {"isError": False, "content": [{"type": "text", "text": text}], "structuredContent": structured}


def serve_observed(adapter, monkeypatch, rule, structured, delivered):
    """One observed tools/call: the handler returns ``structured``, a later layer delivers ``delivered``."""
    import serializer_capture_mcp as driver

    v1 = adapter == "python_mcp_v1"
    middleware = driver._middleware(monkeypatch, v1, rule)

    async def handler(request):
        return driver._served(v1, mcp_wire(structured))

    asyncio.run(driver.serve(middleware, v1, 1, handler, mcp_wire(delivered), lambda: None))


def mcp_observed(setup, adapter, monkeypatch):
    roots = {"handler": materialize(setup["handler"])}
    rule = rule_for(setup, roots)
    serve_observed(adapter, monkeypatch, rule, roots["handler"], materialize(setup["delivered"]))


def runs():
    for case in FIXTURE["cases"]:
        if "python" not in case["applies_to"]:
            continue
        captures = [True, False]
        adapters = MCP_ADAPTERS if case["setup"]["scenario"] == "mcp_observed" else [None]
        for capture in captures:
            for adapter in adapters:
                name = f"{case['id']}-capture_{'on' if capture else 'off'}"
                yield pytest.param(case, capture, adapter, id=f"{name}-{adapter}" if adapter else name)


@pytest.mark.parametrize(("case", "capture", "adapter"), list(runs()))
def test_tool_rule_properties_fixture(analytics, monkeypatch, case, capture, adapter):
    assert case["id"] in KNOWN_CASE_IDS, f"unknown applicable case: {case['id']}"
    setup, expected = case["setup"], case["expect"]["properties"]
    configure(capture_content=capture, emit_spans=case["config"].get("emit_spans", False))
    if setup["scenario"] == "direct_report":
        direct_report(setup)
    elif setup["scenario"] == "mcp_observed":
        mcp_observed(setup, adapter, monkeypatch)
    else:
        raise AssertionError(f"unknown applicable scenario: {setup['scenario']}")
    properties = analytics.one("looked_up")["properties"]
    assert {k: properties[k] for k in setup["returns"] if k in properties} == expected
    assert CANARY not in json.dumps(analytics.events)


def test_tool_rule_properties_fixture_rejects_unknown_applicable_id():
    case = {"id": "unknown-python-case", "applies_to": ["python"]}
    with pytest.raises(AssertionError, match="unknown applicable case: unknown-python-case"):
        test_tool_rule_properties_fixture(None, None, case, True, None)


def test_every_fixture_case_runs_or_says_why():
    assert hashlib.sha256(FIXTURE_PATH.read_bytes()).hexdigest() == (
        "a336c52eb1e3fc11b4e547d37c10dbcb3a2544c97e2b03df022848b0db789506"
    )
    for case in FIXTURE["cases"]:
        assert "python" in case["applies_to"] or case["not_applicable"].get("python"), case["id"]


# ------------------------------------------------------------------ Python-only rows


@pytest.mark.parametrize("capture", [True, False], ids=["capture_on", "capture_off"])
@pytest.mark.parametrize("adapter", [None, *MCP_ADAPTERS], ids=["direct", *MCP_ADAPTERS])
def test_added_media_marker_strips_unchanged_payload_from_captured_list(
    analytics, monkeypatch, capture, adapter
):
    configure(capture_content=capture)
    content = {"items": [{"data": "aGVsbG8=", "label": "captured", "keep": True}]}
    root = "result" if adapter else "arguments"
    setup = {
        "edits": [
            {"op": "set", "ref": f"{root}.items.0", "key": "mime_type", "value": "image/png"},
            {"op": "set", "ref": f"{root}.items.0", "key": "label", "value": "live"},
            {"op": "delete", "ref": f"{root}.items.0", "key": "keep"},
        ],
        "returns": {"items": {"$ref": f"{root}.items"}},
    }
    if adapter:
        mcp_observed({**setup, "handler": content, "delivered": content}, adapter, monkeypatch)
    else:
        direct_report({**setup, "arguments": content})
    props = analytics.one("looked_up")["properties"]
    if adapter:
        assert props["items"] == [{}]
    else:
        assert props["items"] == [{"mime_type": "image/png", "label": "live"}]


def report(properties, args, result=None, *, when=None, capture=True, emit_spans=False, **reported):
    """One direct tool report of ``lookup``; the rule's event is ``looked_up``."""
    configure(
        capture_content=capture,
        emit_spans=emit_spans,
        event_rules={"tools": {"lookup": ToolRule("looked_up", when=when, properties=properties)}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args], **reported)
    if result is not None:
        interaction.record_tool_result("t", result=result)
    interaction.end()


def test_a_deleted_required_dataclass_field_does_not_send_its_captured_value(analytics):
    @dataclass
    class Person:
        name: str
        private: str

    def properties(args, result):
        person = args["person"]
        delattr(person, "private")
        return {"person": person}

    report(properties, {"person": Person("Ada", CANARY)})
    assert analytics.one("looked_up")["properties"]["person"] in (None, {"name": "Ada"})


@pytest.mark.parametrize(
    ("key", "sibling", "size"),
    [("sibling", "x" * 200, 233), ("large_list", [0] * 100_005, 200_045)],
    ids=["grown-string", "over-budget-list"],
)
def test_result_size_of_an_echo_uses_the_reported_siblings(analytics, monkeypatch, key, sibling, size):
    dumps = []

    class Serialized:
        def model_dump(self, **kwargs):
            dumps.append(1)
            return {"ok": 10}

    configure(event_rules={"tools": {"lookup": ToolRule("looked_up", properties=lambda a, r: {"input": a})}})
    echo = {"nested": Serialized(), key: "x" if isinstance(sibling, str) else sibling.copy()}
    args = {"echo": echo}
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    if isinstance(sibling, str):
        budget = _call_content._Budget
        monkeypatch.setattr(
            _call_content, "_Budget", lambda values=MAX_NODES: budget(3 if values == MAX_NODES else values)
        )
    echo[key] = sibling
    interaction.record_tool_result("t", result=echo)
    interaction.end()
    assert analytics.one("looked_up")["properties"].get("result_size_bytes") == size
    assert len(dumps) == 2


@pytest.mark.parametrize("returned", [OrderedDict, MappingProxyType], ids=lambda kind: kind.__name__)
def test_a_deleted_key_is_not_sent_whatever_mapping_the_rule_returns(analytics, returned):
    def properties(args, result):
        del args["user"]["ssn"]
        return returned({"input": args, "person": args["user"]})

    report(properties, {"user": {"name": "Ada", "ssn": "123-45-6789"}})
    properties = analytics.one("looked_up")["properties"]
    assert properties["person"] == {"name": "Ada"}
    assert properties["input"] == {"user": {"name": "Ada"}}


def test_a_replaced_argument_slot_is_captured_by_its_own_identity(analytics):
    def properties(args, result):
        args["slot"] = {"mime_type": "image/png", "data": "new"}
        return {"slot": args["slot"]}

    report(properties, {"slot": {"data": CANARY}})
    assert analytics.one("looked_up")["properties"]["slot"] == {"mime_type": "image/png"}


def test_a_partially_captured_argument_object_keeps_its_payload_stripped(analytics, monkeypatch):
    budget = _call_content._Budget
    monkeypatch.setattr(_call_content, "_Budget", lambda values=MAX_NODES: budget(min(values, 16)))
    slot = {"mime_type": "image/png", "data": CANARY, "label": "old", **dict.fromkeys(map(str, range(20)), 0)}

    def properties(args, result):
        args["slot"].clear()
        args["slot"].update(label="new", data=CANARY)
        return {"slot": args["slot"]}

    report(properties, {"slot": slot})
    assert analytics.one("looked_up")["properties"]["slot"] == {"label": "new"}


def test_a_result_without_a_report_time_copy_is_sent_as_the_rule_left_it(analytics):
    def properties(args, result):
        result["user"]["name"] = "Grace"
        del result["user"]["ssn"]
        result["items"][:] = ["c"]
        return {"output": result, "person": result["user"]}

    report(properties, {}, {"user": {"name": "Ada", "ssn": "123-45-6789"}, "items": ["a", "b"]})
    properties = analytics.one("looked_up")["properties"]
    assert properties["output"] == {"user": {"name": "Grace"}, "items": ["c"]}
    assert properties["person"] == {"name": "Grace"}


def test_a_serializer_lookup_that_fails_once_is_read_once(analytics):
    class Flaky:
        reads = 0

        @property
        def model_dump(self):
            Flaky.reads += 1
            if Flaky.reads == 1:
                raise ValueError("private getter")
            return lambda **kwargs: {"private": CANARY}

    value = Flaky()
    report(lambda args, result: {"picked": args}, value)
    assert Flaky.reads == 1
    assert analytics.one("looked_up")["properties"].get("picked") is None
    assert CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
def test_nested_argument_lookup_failure_stays_null(analytics, capture, emit_spans):
    reads, dumps = [], []

    class Flaky:
        @property
        def model_dump(self):
            reads.append(True)
            if len(reads) == 1:
                raise ValueError("private getter")
            return self.serialize

        def serialize(self):
            dumps.append(True)
            return CANARY

    report(lambda args, result: {"picked": args}, {"child": Flaky()}, capture=capture, emit_spans=emit_spans)
    assert reads == [True]
    assert dumps == []
    assert analytics.one("looked_up")["properties"]["picked"] == {"child": None}
    assert CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
def test_reused_argument_id_cannot_replay_seed(analytics, monkeypatch, capture, emit_spans):
    """Force the ID reuse without depending on the interpreter's allocator."""
    dumps = []

    class Model:
        __slots__ = ("value",)

        def __init__(self, value):
            self.value = value

        def model_dump(self):
            dumps.append(self.value)
            return self.value

    class WeakModel(Model):
        __slots__ = ("__weakref__",)

    class SlottedModel(Model):
        __slots__ = ()

    args = {"child": Model(CANARY), "slotted": SlottedModel("PUBLIC"), "weak": WeakModel("PUBLIC")}
    recycled = object()

    def identity(value):
        return id(recycled) if type(value) is Model else id(value)

    monkeypatch.setattr(_call_content, "id", identity, raising=False)

    def properties(args, result):
        del args["child"]
        args["other"] = Model("PUBLIC")
        return {"picked": args}

    report(properties, args, args, capture=capture, emit_spans=emit_spans)
    assert analytics.one("looked_up")["properties"]["picked"] == {"weak": "PUBLIC"}
    assert dumps == [CANARY, "PUBLIC", "PUBLIC", "PUBLIC", "PUBLIC", "PUBLIC"]
    assert CANARY not in json.dumps(analytics.events)


@dataclass
class _ArgumentField:
    child: Any


class _ArgumentModel(BaseModel):
    child: Any


_ARGUMENT_SHAPES = [
    pytest.param(lambda value: value, id="dict-value"),
    pytest.param(lambda value: [value], id="list-item"),
    pytest.param(lambda value: (value,), id="tuple-item"),
    pytest.param(lambda value: [{"child": value}], id="dict-in-list"),
    pytest.param(lambda value: _ArgumentField(value), id="dataclass-field"),
    pytest.param(lambda value: _ArgumentModel(child=value), id="pydantic-field"),
    pytest.param(lambda value: [_ArgumentField([value])], id="list-field-in-list"),
]


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
@pytest.mark.parametrize("shape", _ARGUMENT_SHAPES)
@pytest.mark.parametrize("fresh", [False, True], ids=["direct", "fresh-container"])
@pytest.mark.parametrize("slots", [(), ("__weakref__",)], ids=["no-weakref", "weakref"])
def test_argument_lookup_failure_matrix(analytics, capture, emit_spans, shape, fresh, slots):
    reads, dumps = [], []

    class Flaky:
        __slots__ = slots

        @property
        def model_dump(self):
            reads.append(True)
            if len(reads) == 1:
                raise ValueError("private getter")
            return self.serialize

        def serialize(self):
            dumps.append(True)
            return CANARY

    value = Flaky()
    report(
        lambda args, result: {"picked": {"items": [value]} if fresh else value},
        {"child": shape(value)},
        capture=capture,
        emit_spans=emit_spans,
    )
    assert CANARY not in json.dumps(analytics.events)
    assert analytics.one("looked_up")["properties"]["picked"] == ({"items": [None]} if fresh else None)
    assert reads == [True]
    assert dumps == []


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
def test_argument_lookup_failure_survives_a_shared_report_memo(analytics, capture, emit_spans):
    reads = []

    class Flaky:
        @property
        def model_dump(self):
            reads.append(True)
            if len(reads) == 1:
                raise ValueError("private getter")
            return lambda: CANARY

    value = Flaky()
    rule = ToolRule("looked_up", properties=lambda args, result: {"picked": args["items"][0]})
    configure(capture_content=capture, emit_spans=emit_spans, event_rules={"tools": {"lookup": rule}})
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(
        tool_call_ids=["first", "second"],
        tool_names=["other", "lookup"],
        tool_args=[{"child": value}, {"items": [value]}],
    )
    interaction.end()
    assert CANARY not in json.dumps(analytics.events)
    assert analytics.one("looked_up")["properties"]["picked"] is None
    assert reads == [True]


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
@pytest.mark.parametrize("shape", _ARGUMENT_SHAPES)
@pytest.mark.parametrize("weak", [False, True], ids=["no-weakref", "weakref"])
def test_argument_serializer_identity_matrix(analytics, monkeypatch, capture, emit_spans, shape, weak):
    dumps = []

    class Model:
        __slots__ = ("value",)

        def __init__(self, value):
            self.value = value

        def model_dump(self):
            dumps.append(self.value)
            return self.value

    class WeakModel(Model):
        __slots__ = ("__weakref__",)

    kind = WeakModel if weak else Model
    recycled = object()
    original = kind("PUBLIC")
    private = kind(CANARY)
    monkeypatch.setattr(
        _call_content,
        "id",
        lambda value: id(recycled) if type(value) is kind and value is not original else id(value),
        raising=False,
    )
    args = {"stable": shape(original), "items": [shape(private)]}
    del private

    def properties(args, result):
        args["items"].clear()
        original.value = "PRIVATE"
        replacement = kind("PUBLIC")
        args["items"].append(shape(replacement))
        return {"picked": {"stable": original, "items": [replacement], "label": "PUBLIC"}}

    report(properties, args, capture=capture, emit_spans=emit_spans)
    assert "PRIVATE" not in json.dumps(analytics.events)
    assert analytics.one("looked_up")["properties"]["picked"] == {
        "items": [None],
        "label": "PUBLIC",
    }
    assert dumps == ["PUBLIC", CANARY]


def test_a_serializer_s_byte_buffer_is_released_before_when(analytics):
    class Big(bytearray):
        pass

    made, alive = [], []

    class Blob:
        def model_dump(self, **kwargs):
            big = Big(1 << 20)
            made.append(weakref.ref(big))
            return big

    def when(args, result):
        gc.collect()
        alive.extend(ref() is not None for ref in made)
        return True

    report(lambda args, result: {"input": args}, {"blob": Blob()}, "ok", when=when)
    assert alive == [False]
    assert len(analytics.named("looked_up")) == 1


def test_a_list_of_one_shared_object_is_captured_in_linear_time(analytics):
    from test_capture_bounds import bounded

    args = {"items": [{}] * 4000}
    bounded(lambda: report(lambda a, r: {"input": a, "items": a["items"]}, args), mib=8)
    properties = analytics.one("looked_up")["properties"]
    assert properties["items"] == properties["input"]["items"] == [{}] * 4000


@pytest.mark.parametrize("output", ["dict", "list"])
def test_serializers_sharing_one_output_keep_main_s_memory(analytics, output):
    from test_capture_bounds import bounded

    shared = {str(i): i for i in range(25_000)} if output == "dict" else list(range(50_000))

    class Serialized:
        def model_dump(self, **kwargs):
            return shared

    args = {"values": [Serialized() for _ in range(128)]}
    bounded(lambda: report(lambda a, r: {"input": a, "values": a["values"]}, args), mib=16)
    assert len(analytics.named("looked_up")) == 1


def test_a_key_past_the_budget_of_a_self_referencing_map_stays_out(analytics):
    args = {}
    args["a"] = [args] * 100_000
    args["z"] = {"secret": CANARY}
    report(lambda a, r: {"input": a}, args)
    assert "z" not in analytics.one("looked_up")["properties"].get("input", {})
    assert CANARY not in json.dumps(analytics.events)


def test_a_result_reported_before_its_tool_name_keeps_its_serializer_projection(analytics):
    block = Hiding({"output": {"public": "ok", "kept": "yes"}}, output={"private": CANARY})

    def properties(args, result):
        result.clear()  # the stored projection is another object's view: these keys don't prune it
        return {"output": result}

    configure(
        capture_content=True, event_rules={"tools": {"lookup": ToolRule("looked_up", properties=properties)}}
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"])
    interaction.record_tool_result(
        "t", result={"private": CANARY}, _capture_result=Projection(block, lambda shown: shown["output"])
    )
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"])
    interaction.end()
    assert analytics.one("looked_up")["properties"]["output"] == {"public": "ok", "kept": "yes"}
    assert CANARY not in json.dumps(analytics.events)


def test_arguments_projected_from_a_provider_response_keep_their_report_time_view(analytics):
    block = Hiding({"input": {"q": "shown"}}, input={"s": CANARY})

    def properties(args, result):
        del args["s"]  # known limit: the view is another object's, so the deletion isn't matched to it
        return {"input": args}

    report(properties, {"s": CANARY}, _capture_args=[Projection(block, lambda shown: shown["input"])])
    assert analytics.one("looked_up")["properties"]["input"] == {"q": "shown"}
    assert CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_a_rejecting_when_reads_nothing_more_of_the_result(analytics, monkeypatch, adapter):
    """A 1.5 MB result with an 18-level shared graph: pairing and the delivered copy wait for when()."""
    from rudderstack.ai import mcp as rmcp

    graph = {"leaf": "x"}
    for _ in range(18):
        graph = {"a": graph, "b": graph}
    structured = {"text": "x" * 1_500_000, "graph": graph}
    reads, properties_ran = [], []
    rule_result = rmcp._rule_result
    monkeypatch.setattr(rmcp, "_rule_result", lambda result: reads.append(1) or rule_result(result))
    rule = ToolRule(
        "looked_up", when=lambda args, result: False, properties=lambda a, r: properties_ran.append(1) or {}
    )
    serve_observed(adapter, monkeypatch, rule, structured, {"text": "delivered"})
    assert len(analytics.named("mcp_tool_called")) == 1 and analytics.named("looked_up") == []
    assert len(reads) == 1 and not properties_ran  # only the result when() was given


@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_a_record_past_the_budget_omits_the_whole_bag(analytics, monkeypatch, adapter):
    structured = {"items": [{"id": i} for i in range(60_000)]}
    structured["items"][-1]["note"] = CANARY
    delivered = {"items": [{"id": i} for i in range(60_000)]}
    rule = ToolRule("looked_up", properties=lambda a, r: {"late": structured["items"][-1], "count": 1})
    serve_observed(adapter, monkeypatch, rule, structured, delivered)
    properties = analytics.one("looked_up")["properties"]
    assert "late" not in properties and "count" not in properties
    assert CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_a_path_does_not_prevent_an_independent_rule_property(analytics, monkeypatch, adapter):
    structured = {"path": Path("example.txt")}
    rule = ToolRule("looked_up", properties=lambda a, r: {"built": {"count": 1}})
    serve_observed(adapter, monkeypatch, rule, structured, {"path": "example.txt"})
    assert analytics.one("looked_up")["properties"].get("built") == {"count": 1}


@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_only_omits_the_withheld_object_from_its_parent(analytics, monkeypatch, adapter):
    structured = {"items": [{"id": "a"}, {"id": "b", "note": CANARY}], "kept": {"k": 1}}
    delivered = {"items": [{"id": "a"}], "kept": {"k": 1}}

    def properties(args, result):
        dropped = structured["items"][1]
        return {"wrapped": {"inner": [dropped]}, "kept": structured["kept"], "built": {"k": 2}}

    serve_observed(adapter, monkeypatch, ToolRule("looked_up", properties=properties), structured, delivered)
    properties = analytics.one("looked_up")["properties"]
    assert properties["wrapped"] == {"inner": []}
    assert properties["kept"] == {"k": 1} and properties["built"] == {"k": 2}
    assert CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_an_object_at_two_paths_is_withheld(analytics, monkeypatch, adapter):
    shared = {"id": "s"}
    structured = {"gone": {"inner": shared, "note": CANARY}, "keep": shared}
    delivered = {"keep": {"id": "s-delivered"}}

    def properties(args, result):
        return {"shared": structured["gone"]["inner"], "gone": structured["gone"]}

    serve_observed(adapter, monkeypatch, ToolRule("looked_up", properties=properties), structured, delivered)
    properties = analytics.one("looked_up")["properties"]
    assert "shared" not in properties and "gone" not in properties
    assert CANARY not in json.dumps(analytics.events)


def test_mcp_v1_reads_the_handler_root_only_once_before_when(analytics, monkeypatch):
    import serializer_capture_mcp as driver

    reads = []
    result = driver._served(True, mcp_wire({"safe": "ok"}))

    class Envelope:
        @property
        def root(self):
            reads.append("root")
            return result

    def when(args, result):
        reads.append("when")
        return False

    async def handler(request):
        return Envelope()

    rule = ToolRule("looked_up", when=when, properties=lambda a, r: {"value": r})
    middleware = driver._middleware(monkeypatch, True, rule)
    asyncio.run(driver.serve(middleware, True, 1, handler, mcp_wire({"safe": "ok"}), lambda: None))
    assert reads == ["root", "when"]
    assert not analytics.named("looked_up")


@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("accept", [True, False])
def test_mcp_when_does_not_pin_unverified_removed_containers(
    analytics, monkeypatch, adapter, capture, accept
):
    class Payload(BaseModel):
        label: str = "old"

    structured = {"items": [[Payload()]]}
    witness = weakref.ref(structured["items"][0][0])
    retained = []
    fresh = [{"id": "new", "note": str(i)} for i in range(64)]
    custom = {"fresh": fresh}

    def remove(result):
        structured["items"].clear()
        result["items"].clear()
        retained.append(witness() is not None)

    def when(args, result):
        if not accept:
            remove(result)
        return accept

    def properties(args, result):
        remove(result)
        return custom

    delivered = {"items": [["old-delivered"]]}
    configure(capture_content=capture)
    rule = ToolRule("looked_up", properties=properties, when=when)
    serve_observed(adapter, monkeypatch, rule, structured, delivered)
    assert retained == [False]
    assert witness() is None
    if accept:
        props = analytics.one("looked_up")["properties"]
        assert props["fresh"] == fresh
    else:
        assert not analytics.named("looked_up")


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
@pytest.mark.parametrize("serialized", [False, True])
def test_unobserved_mcp_capture(analytics, monkeypatch, adapter, capture, serialized):
    import serializer_capture_mcp as driver

    calls = []

    class Model:
        label = "before"

        def model_dump(self):
            calls.append(self.label)
            return {"label": self.label}

    configure(capture_content=capture)
    v1 = adapter == "python_mcp_v1"
    structured = {"img": Model() if serialized else {"mime_type": "image/png", "data": CANARY}}

    def properties(args, result):
        if serialized:
            result["img"].label = "after"
        else:
            del result["img"]["mime_type"]
        return {"picked": result["img"]}

    middleware = driver._middleware(monkeypatch, v1, ToolRule("looked_up", properties=properties))

    async def call():
        request = SimpleNamespace(
            method="tools/call",
            request_id=1,
            params=driver._Params().model_dump(),
            session=None,
            request=None,
            protocol_version="2025-11-25",
        )

        async def next_call(ctx):
            return mcp_wire(structured)

        await middleware._tools_call(None, next_call, await middleware._request(request))

    asyncio.run(call())
    assert analytics.one("looked_up")["properties"]["picked"] == (
        {"label": "before"} if serialized else {"mime_type": "image/png"}
    )
    assert calls == (["before"] if serialized else [])


@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_returning_the_result_mapping_keeps_the_delivered_root(analytics, monkeypatch, adapter):
    rule = ToolRule("looked_up", properties=lambda args, result: result)
    serve_observed(adapter, monkeypatch, rule, {"value": CANARY, "removed": {}}, {"value": "public"})
    props = analytics.one("looked_up")["properties"]
    assert props["value"] == "public" and "removed" not in props


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_scalar_delivery_keeps_the_alias_without_merging(analytics, monkeypatch, capture, adapter):
    import serializer_capture_mcp as driver
    from rudderstack.ai._tool_rule_capture import HandlerRecord

    def unexpected_merge(*args):
        pytest.fail("scalar delivery should not merge containers")

    monkeypatch.setattr(HandlerRecord, "capture", unexpected_merge)
    configure(capture_content=capture)
    v1 = adapter == "python_mcp_v1"
    middleware = driver._middleware(
        monkeypatch, v1, ToolRule("looked_up", lambda args, result: {"picked": result})
    )

    async def handler(request):
        return driver._served(v1, {"content": [{"type": "text", "text": CANARY}]})

    delivered = {"content": [{"type": "text", "text": "MASKED"}]}
    asyncio.run(driver.serve(middleware, v1, 1, handler, delivered, lambda: None))
    assert analytics.one("looked_up")["properties"]["picked"] == "MASKED"


def test_a_live_media_marker_still_strips_a_reported_child(analytics):
    def properties(args, result):
        args["blob"]["mime_type"] = "image/png"
        return {"picture": args["blob"]}

    report(properties, {"blob": {"data": CANARY}})
    assert "data" not in analytics.one("looked_up")["properties"]["picture"]


def test_a_rejecting_rule_without_properties_does_not_hold_removed_arguments(analytics):
    class Blob(bytearray):
        pass

    args = {"child": {"blob": Blob(1 << 20)}}
    blob = weakref.ref(args["child"]["blob"])
    alive = []

    def when(args, result):
        alive.append(blob() is not None)
        return False

    configure(
        capture_content=True,
        event_rules={
            "tools": {"lookup": ToolRule("looked_up", when=when), "other": ToolRule("other", properties=dict)}
        },
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    del args["child"]
    interaction.record_tool_result("t", result="ok")
    interaction.end()
    assert alive == [False]


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
@pytest.mark.parametrize("edit", [False, True])
def test_shallow_copy_keeps_a_serialized_media_marker(analytics, capture, emit_spans, edit):
    args = {"photo": {"type": RootModel[str]("image"), "data": "aGVsbG8=", "label": "Ada"}}

    def properties(args, result):
        if edit:
            args["photo"]["type"].root = "text"
        return {"picked": dict(args["photo"])}

    report(properties, args, "ok", capture=capture, emit_spans=emit_spans)

    expected = {"type": "text" if edit else "image", "label": "Ada"}
    if edit:
        expected["data"] = "aGVsbG8="  # the rule removed the marker, so the text goes out, as before
    assert analytics.one("looked_up")["properties"]["picked"] == expected
    assert ("aGVsbG8=" in json.dumps(analytics.events)) is edit


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
def test_shallow_copy_omits_the_payload_when_its_marker_serializer_failed(analytics, capture, emit_spans):
    calls = []

    class Marker:
        def model_dump(self):
            calls.append(True)
            if len(calls) == 1:
                raise ValueError("unavailable marker")
            return "image"

    args = {"photo": {"type": Marker(), "data": CANARY, "label": "PUBLIC"}}

    report(
        lambda args, result: {"picked": dict(args["photo"])},
        args,
        "ok",
        capture=capture,
        emit_spans=emit_spans,
    )

    assert analytics.one("looked_up")["properties"]["picked"] == {"label": "PUBLIC"}
    assert calls == [True]


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
@pytest.mark.parametrize("transform", [False, True])
def test_rule_keeps_a_directly_selected_argument_model(analytics, capture, emit_spans, transform):
    calls = []

    class Person(BaseModel):
        name: str

        @field_serializer("name")
        def serialize(self, value):
            calls.append(value)
            return value.upper() if transform else value

    def properties(args, result):
        return {"person": args["user"], "nested": [args["user"]]}

    report(properties, {"user": Person(name="Ada")}, "ok", capture=capture, emit_spans=emit_spans)

    props = analytics.one("looked_up")["properties"]
    expected = {"name": "ADA" if transform else "Ada"}
    assert props["person"] == expected
    assert props["nested"] == [expected]
    assert calls == ["Ada", "Ada"]


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
def test_directly_selected_argument_model_sends_the_rules_mask(analytics, capture, emit_spans):
    class Person(BaseModel):
        name: str
        details: dict[str, Any]
        photo: dict[str, Any]
        copied: Any = "PUBLIC"

    def properties(args, result):
        user = args["user"]
        user.name = "[REDACTED]"
        del user.details["ssn"]
        user.copied = list(user.photo["data"])
        user.photo["type"] = "text"
        return {"person": user, "nested": [user]}

    person = Person(
        name=CANARY, details={"ssn": CANARY, "id": 1}, photo={"type": "image", "data": b"PRIVATE"}
    )
    report(properties, {"user": person}, "ok", capture=capture, emit_spans=emit_spans)

    props = analytics.one("looked_up")["properties"]
    assert props["person"] == {
        "name": "[REDACTED]",
        "details": {"id": 1},
        "photo": {"type": "text"},
        "copied": list(b"PRIVATE"),  # the rule copied it out, as before
    }
    assert props["nested"] == [props["person"]]


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
def test_deleted_dataclass_field_does_not_replace_the_argument_child_with_null(
    analytics, capture, emit_spans
):
    @dataclass
    class Person:
        name: str
        private: str

    def properties(args, result):
        del args["user"].private
        return {"picked": args}

    report(properties, {"user": Person("Ada", CANARY)}, "ok", capture=capture, emit_spans=emit_spans)

    assert analytics.one("looked_up")["properties"]["picked"] == {"user": {"name": "Ada"}}


def test_serializer_scalars_in_stripped_media_are_not_scanned_before_when(analytics, monkeypatch):
    uri = "data:image/png;base64," + "a" * 1_000_000
    regex = _call_content._DATA_URI
    scans = []

    class Serialized:
        def model_dump(self):
            return uri

    class Pattern:
        def match(self, value):
            if value is uri:
                scans.append(value)
            return regex.match(value)

    monkeypatch.setattr(_call_content, "_DATA_URI", Pattern())
    before_when = []

    def when(args, result):
        before_when.append(len(scans))
        return False

    report(
        lambda args, result: {},
        {"mime_type": "image/png", "data": [Serialized() for _ in range(64)]},
        when=when,
    )
    assert before_when == [0]


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("edit", ["mask", "cycle", "subclass", "bytes", "budget", "mixed"])
def test_main_parity_for_live_capture(analytics, capture, edit):
    child = {"id": "ok", "note": CANARY} if edit == "mask" else {"id": "ok"}
    if edit == "cycle":
        child["link"] = {"note": CANARY}

    def properties(args, result):
        if edit == "mask":
            child["note"] = SecretStr(CANARY)
        elif edit == "cycle":
            child["link"] = child
        elif edit == "subclass":
            args["items"][0] = OrderedDict(mime_type="image/png", data=CANARY)
            return {"picked": args["items"]}
        elif edit == "bytes":
            args["items"][0]["mime_type"] = "image/png"
            return {"picked": args["items"]}
        elif edit == "budget":
            child["extra"] = [b"a"] * 100_000
            return {"picked": child, "witness": CANARY}
        elif edit == "mixed":
            return OrderedDict(
                picked=[{"mime_type": "image/png", "data": CANARY}, {"data": "order-1"}],
                buffer={"type": "Buffer", "data": [256]},
            )
        return {"picked": child}

    items = [{"data": "aGVsbG8="}, b"abc"] if edit == "bytes" else [{"data": CANARY}]
    report(properties, {"child": child, "items": items}, capture=capture)
    props = analytics.one("looked_up")["properties"]
    assert "witness" not in props
    assert (
        props["picked"]
        == {
            "mask": {"id": "ok", "note": "**********"},
            "cycle": {"id": "ok"},
            "subclass": [{"mime_type": "image/png"}],
            "bytes": [{"mime_type": "image/png"}],
            "budget": {"id": "ok", "extra": []},
            "mixed": [{"mime_type": "image/png"}, {"data": "order-1"}],
        }[edit]
    )
    if edit == "mixed":
        assert props["buffer"] == {"type": "Buffer", "data": [256]}
    assert CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("capture", [True, False])
def test_main_parity_for_rejecting_gate(analytics, capture):
    reads = []

    class Meta(type):
        def __eq__(cls, other):
            reads.append("equality")
            return cls is other

    class Big(bytearray):
        pass

    class Child(metaclass=Meta):
        def __init__(self):
            self.payload = Big(1 << 20)

        def model_dump(self):
            reads.append("dump")
            return {"data": self.payload}

    args = {"child": Child()}
    ref = weakref.ref(args["child"])
    payload_ref = weakref.ref(args["child"].payload)

    def when(args, result):
        gc.collect()
        reads.append(("when", ref() is None, payload_ref() is None))
        return False

    configure(
        capture_content=capture,
        event_rules={"tools": {"lookup": ToolRule("looked_up", when=when, properties=lambda a, r: {})}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    del args["child"]
    interaction.record_tool_result("t", result="ok")
    interaction.end()
    assert reads == ["dump", ("when", True, True)]
    assert not analytics.named("looked_up")


@pytest.mark.parametrize("capture", [True, False])
def test_main_parity_for_echo_size_and_serializer_calls(analytics, capture):
    calls = []

    class Model:
        def model_dump(self):
            calls.append(1)
            return {"value": 0}

    child = {"id": 1}
    args = {"echo": child, "object": Model()}

    def properties(args, result):
        child["id"] = 123456789
        return {"input": args}

    report(properties, args, args, capture=capture)
    assert calls == [1, 1]
    assert analytics.one("looked_up")["properties"]["result_size_bytes"] == 46


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
@pytest.mark.parametrize(
    "edit", ["add-marker", "delivered-marker-removed", "str-subclass-value", "str-subclass-matches"]
)
def test_main_parity_for_mcp_media_and_opaque_scalars(analytics, monkeypatch, capture, adapter, edit):
    class String(str):
        pass

    row = {"id": 1, "data": CANARY}
    delivered = {"id": 1, "data": CANARY}
    if edit == "delivered-marker-removed":
        row["mime_type"] = "image/png"
    elif edit == "str-subclass-value":
        delivered["data"] = "masked"
    elif edit == "str-subclass-matches":
        delivered["data"] = "rule"

    def properties(args, result):
        if edit == "add-marker":
            row[String("mime_type")] = "image/png"
        elif edit in ("str-subclass-value", "str-subclass-matches"):
            row["data"] = String("rule")
        return {"picked": row}

    configure(capture_content=capture)
    serve_observed(
        adapter, monkeypatch, ToolRule("looked_up", properties=properties), {"row": row}, {"row": delivered}
    )
    picked = analytics.one("looked_up")["properties"]["picked"]
    assert picked == ({"id": 1, "data": "rule"} if edit == "str-subclass-matches" else {"id": 1})
    assert CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("capture", [True, False])
def test_v1_rule_does_not_serialize_the_handler_envelope_again(analytics, monkeypatch, capture):
    import serializer_capture_mcp as driver

    calls = []

    class Result(BaseModel):
        structuredContent: dict
        content: list = []
        isError: bool = False

        def model_dump(self, **kwargs):
            calls.append(kwargs.get("mode"))
            return super().model_dump(**kwargs)

    envelope = Result(structuredContent={"value": "handler"})

    async def handler(request):
        return envelope

    configure(capture_content=capture)
    rule = ToolRule("looked_up", properties=lambda a, r: {"envelope": envelope})
    middleware = driver._middleware(monkeypatch, True, rule)
    asyncio.run(driver.serve(middleware, True, 1, handler, mcp_wire({"value": "public"}), lambda: None))
    assert calls == ["json"]
    assert "envelope" not in analytics.one("looked_up")["properties"]


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_observed_rule_does_not_serialize_a_directly_selected_handler_child(
    analytics, monkeypatch, capture, emit_spans, adapter
):
    calls = []

    class Person(BaseModel):
        name: str

        @field_serializer("name")
        def serialize(self, value):
            calls.append(value)
            return value

    person = Person(name="PRIVATE")
    rule = ToolRule("looked_up", properties=lambda args, result: {"picked": person, "label": "PUBLIC"})
    configure(capture_content=capture, emit_spans=emit_spans)
    serve_observed(adapter, monkeypatch, rule, {"user": person}, {"user": {"name": "PUBLIC"}})

    props = analytics.one("looked_up")["properties"]
    assert props["label"] == "PUBLIC" and "picked" not in props
    assert calls == (["PRIVATE"] if adapter == "python_mcp_v1" else [])
    assert "PRIVATE" not in json.dumps(analytics.events)


@pytest.mark.parametrize("capture", [True, False])
def test_main_parity_for_nested_argument_echo(analytics, capture):
    args = {"img": {"mime_type": "image/png", "data": CANARY}}

    def properties(args, result):
        del args["img"]["mime_type"]
        return {"picked": args}

    report(properties, args, {"echo": args}, capture=capture)
    assert "data" not in analytics.one("looked_up")["properties"]["picked"]["img"]
    assert CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("capture", [True, False])
def test_main_parity_when_the_tool_name_arrives_after_its_arguments(analytics, capture):
    def properties(args, result):
        del args["img"]["mime_type"]
        return {"picked": args}

    configure(capture_content=capture, event_rules={"tools": {"lookup": ToolRule("looked_up", properties)}})
    args = {"img": {"mime_type": "image/png", "data": CANARY}}
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_args=[args])
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"])
    interaction.record_tool_result("t", result="ok")
    interaction.end()
    assert analytics.one("looked_up")["properties"]["picked"] == {"img": {"mime_type": "image/png"}}
    assert CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_when_cannot_reassign_a_detached_list_item(analytics, monkeypatch, capture, adapter):
    saved = {"note": CANARY}
    structured = {"items": [saved, {"note": "public"}]}

    def when(args, result):
        structured["items"][0] = None
        result["items"][0] = None
        return True

    configure(capture_content=capture)
    rule = ToolRule("looked_up", when=when, properties=lambda a, r: {"saved": saved, "items": r["items"]})
    serve_observed(adapter, monkeypatch, rule, structured, {"items": [{"note": "public"}]})
    assert analytics.one("looked_up")["properties"].keys().isdisjoint({"saved", "items"})


def test_mcp_rejecting_gate_releases_record_without_running_app_code(analytics, monkeypatch):
    from rudderstack.ai._tool_rule_capture import HandlerRecord

    reads = []

    class Key(str):
        def __hash__(self):
            reads.append("hash")
            return str.__hash__(self)

    class Child:
        @property
        def __class__(self):
            reads.append("class")
            return type(self)

    child = Child()
    ref = weakref.ref(child)
    row = {Key("child"): child}
    del child
    tracked = []
    visit = HandlerRecord._visit

    def track(record, *args):
        tracked.append(weakref.ref(record))
        return visit(record, *args)

    monkeypatch.setattr(HandlerRecord, "_visit", track)

    def when(args, result):
        assert reads == ["hash"]
        assert tracked and tracked[0]() is not None
        row.clear()
        assert ref() is not None
        return False

    rule = ToolRule("looked_up", when=when, properties=lambda a, r: {"forbidden": True})
    serve_observed("python_mcp_v2", monkeypatch, rule, {"row": row}, {"row": {"child": "public"}})
    assert not analytics.named("looked_up")
    assert all(ref() is None for ref in tracked) and ref() is None


@pytest.mark.parametrize("capture", [True, False])
def test_mcp_opaque_entry_not_captured_at_delivery_is_omitted(analytics, monkeypatch, capture):
    calls = []

    class Profile:
        def model_dump(self):
            calls.append(1)
            return {"name": CANARY}

    row = {"id": 1, "profile": Profile()}
    configure(capture_content=capture)
    rule = ToolRule("looked_up", properties=lambda a, r: {"picked": row})
    delivered = {"row": {"id": 1, "profile": {"name": "public"}}}
    serve_observed("python_mcp_v2", monkeypatch, rule, {"row": row}, delivered)
    assert calls == []
    assert analytics.one("looked_up")["properties"]["picked"] == {"id": 1}


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_keeps_strenum_media_stripped(analytics, monkeypatch, capture, adapter):
    class Kind(StrEnum):
        IMAGE = "image"

    row = {"id": 1, "type": Kind.IMAGE, "data": f"{CANARY} "}
    previous = []

    def properties(args, result):
        del row["type"]
        row["data"] = row["data"].strip()
        previous.append(result["img"])
        result["img"] = row
        return {"picked": result}

    configure(capture_content=capture)
    serve_observed(
        adapter,
        monkeypatch,
        ToolRule("looked_up", properties=properties),
        {"img": row},
        {
            "img": {"id": 1},
        },
    )
    assert analytics.one("looked_up")["properties"]["picked"] == {"img": {"id": 1}}


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
@pytest.mark.parametrize("delivered_only", [False, True])
def test_mcp_delivery_obeys_depth_at_output_position(
    analytics, monkeypatch, capture, adapter, delivered_only
):
    def properties(args, result):
        for _ in range(62):
            result = {"child": result}
        return {"picked": result}

    handler = {"detail": "PUBLIC"}
    delivered = {"detail": {"label": CANARY}}
    if delivered_only:
        delivered = {**handler, "extra": delivered["detail"]}
    configure(capture_content=capture)
    serve_observed(adapter, monkeypatch, ToolRule("looked_up", properties=properties), handler, delivered)
    picked = analytics.one("looked_up")["properties"]["picked"]
    for _ in range(62):
        picked = picked["child"]
    assert picked == (handler if delivered_only else {})


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
@pytest.mark.parametrize("captured_model", [True, False])
def test_mcp_unchanged_model_does_not_drop_siblings(analytics, monkeypatch, capture, adapter, captured_model):
    class Model(BaseModel):
        label: str

    model = Model(label="before")
    handler = {"img": {"model": model, "after": "PUBLIC"}}
    delivered = {"img": {"model": model if captured_model else {"label": "before"}, "after": "PUBLIC"}}
    configure(capture_content=capture)
    rule = ToolRule("looked_up", properties=lambda args, result: {"picked": handler["img"], "other": 1})
    serve_observed(adapter, monkeypatch, rule, handler, delivered)
    props = analytics.one("looked_up")["properties"]
    expected = {"after": "PUBLIC"}
    if captured_model:
        expected["model"] = {"label": "before"}
    assert props["picked"] == expected and props["other"] == 1


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_datetime_is_omitted_if_it_differs_from_delivery(analytics, monkeypatch, capture, adapter):
    handler = {"img": {"at": datetime(2025, 1, 1, tzinfo=UTC), "id": 1}}
    delivered = {"img": {"at": "MASKED", "id": 1}}
    configure(capture_content=capture)
    rule = ToolRule("looked_up", properties=lambda args, result: {"picked": handler["img"]})
    serve_observed(adapter, monkeypatch, rule, handler, delivered)
    assert analytics.one("looked_up")["properties"]["picked"] == {"id": 1}


def test_mcp_delivery_expansion_cannot_exceed_the_capture_budget(analytics, monkeypatch):
    from rudderstack.ai import _tool_rule_capture

    monkeypatch.setattr(_tool_rule_capture, "_Budget", lambda: _call_content._Budget(20))
    items = ["handler"] * 12
    rule = ToolRule("looked_up", properties=lambda a, r: {"within": items, "over": [items, items]})
    delivered = {"items": ["public"] * 12}
    serve_observed("python_mcp_v2", monkeypatch, rule, {"items": items}, delivered)
    props = analytics.one("looked_up")["properties"]
    assert props["within"] == delivered["items"] and props["over"] == []


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
@pytest.mark.parametrize("marked_side", ["both", "handler", "delivered"])
def test_mcp_overwriting_a_previously_stripped_payload(analytics, monkeypatch, capture, adapter, marked_side):
    handler = {"img": {"mime_type": "image/png", "data": "YXNkZg=="}}
    delivered = {"img": dict(handler["img"])}
    if marked_side == "handler":
        del delivered["img"]["mime_type"]
    if marked_side == "delivered":
        del handler["img"]["mime_type"]
        handler["img"]["id"] = delivered["img"]["id"] = 1

    def properties(args, result):
        result["img"].pop("mime_type", None)
        result["img"]["data"] = "aGVsbG8="
        return {"picked": result}

    configure(capture_content=capture)
    serve_observed(adapter, monkeypatch, ToolRule("looked_up", properties=properties), handler, delivered)
    assert analytics.one("looked_up")["properties"]["picked"] == {
        "img": {"id": 1, "mime_type": "image/png"} if marked_side == "delivered" else {}
    }


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize(
    "transport", ["memory", "stdio", "sse", "legacy-json", "legacy-sse", "modern-json", "modern-sse"]
)
async def test_mcp_intersects_media_after_the_actual_transport_write(analytics, capture, transport):
    from rudderstack.ai import mcp as rmcp
    from test_mcp_error_message import V1, types

    if V1 and transport.startswith("modern-"):
        pytest.skip("modern HTTP requires MCP 2.x")
    module = importlib.import_module("mcp.server.fastmcp" if V1 else "mcp.server.mcpserver")
    server = (module.FastMCP if V1 else module.MCPServer)("sticky-media")
    original = {"img": {"mime_type": "image/png", "data": "YXNkZg=="}}

    @server.tool()
    def lookup() -> types.CallToolResult:
        return types.CallToolResult(
            content=[], **{"structuredContent" if V1 else "structured_content": original}
        )

    def properties(args, result):
        del result["img"]["mime_type"]
        result["img"]["data"] = "aGVsbG8="
        return {"picked": result}

    rmcp.wrap_mcp_server(
        server, capture_content=capture, event_rules={"tools": {"lookup": ToolRule("looked_up", properties)}}
    )
    received = await _call_tool_over_transport(server, transport, mcp_wire({"img": dict(original["img"])}))
    structured = received.structuredContent if V1 else received.structured_content
    assert structured == {"img": {"mime_type": "image/png", "data": "YXNkZg=="}}
    assert analytics.one("looked_up")["properties"]["picked"] == {"img": {}}


@pytest.mark.parametrize("capture", [True, False], ids=["capture_on", "capture_off"])
@pytest.mark.parametrize(
    "transport",
    ["memory", "stdio", "sse", "legacy-json", "legacy-sse", "modern-json", "modern-sse"],
)
async def test_mcp_normalized_key_collision_keeps_matching_fields(analytics, capture, transport):
    from rudderstack.ai import mcp as rmcp
    from test_mcp_error_message import V1, types

    if V1 and transport.startswith("modern-"):
        pytest.skip("transport requires MCP 2.x")
    module = importlib.import_module("mcp.server.fastmcp" if V1 else "mcp.server.mcpserver")
    server = (module.FastMCP if V1 else module.MCPServer)("normalized-keys")
    delivered = {"1": "different", "2": "matching", "keep": True}

    @server.tool()
    def lookup() -> types.CallToolResult:
        return types.CallToolResult(
            content=[], **{"structuredContent" if V1 else "structured_content": dict(delivered)}
        )

    def properties(args, result):
        result[1] = CANARY
        result[2] = "matching"
        return {"picked": result}

    rmcp.wrap_mcp_server(
        server, capture_content=capture, event_rules={"tools": {"lookup": ToolRule("looked_up", properties)}}
    )
    received = await _call_tool_over_transport(server, transport, mcp_wire(delivered))
    assert (received.structuredContent if V1 else received.structured_content) == delivered
    assert analytics.one("looked_up")["properties"]["picked"] == {"2": "matching", "keep": True}
    assert CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("case", ["empty", "empty_edited", "grown"])
async def test_mcp_matches_replaced_write(analytics, monkeypatch, capture, case):
    from rudderstack.ai import _tool_rule_capture
    from rudderstack.ai import mcp as rmcp
    from test_serializer_mcp_delivery import V1, connect_replacing, structured_server

    handler = {
        "empty": {},
        "empty_edited": {},
        "grown": {"keep": {"nested": "visible"}},
    }[case]
    delivered = {"only_middleware": "visible"} if not handler else handler.copy()
    if case == "empty_edited":
        delivered["edited"] = CANARY
    names_visited = 0
    name = _tool_rule_capture._name

    def counted(key):
        nonlocal names_visited
        if type(key) is str and key.startswith("noise_"):
            names_visited += 1
        return name(key)

    monkeypatch.setattr(_tool_rule_capture, "_name", counted)

    def properties(args, result):
        if case == "grown":
            result.update((f"noise_{index}", index) for index in range(MAX_NODES * 2))
        elif case == "empty_edited":
            result["edited"] = "redacted"
        return {"picked": result}

    server = structured_server(handler)
    rmcp.wrap_mcp_server(
        server, capture_content=capture, event_rules={"tools": {"lookup": ToolRule("looked_up", properties)}}
    )
    async with connect_replacing(server, mcp_wire(delivered)) as (client, wrapper):
        wrapper.armed = True
        received = await client.call_tool("lookup", {})
    assert (received.structuredContent if V1 else received.structured_content) == delivered
    expected = {"only_middleware": "visible"} if case == "empty_edited" else delivered
    assert analytics.one("looked_up")["properties"]["picked"] == expected
    assert names_visited <= MAX_NODES


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize(
    ("marker", "data", "expected"),
    [
        ({"type": "image"}, CANARY, {"label": "public"}),
        ({"mime_type": "image/png"}, CANARY, {"label": "public"}),
        ({"type": "Buffer"}, [1, 2, 3], None),
        ({"type": "Buffer"}, "ordinary text", {"label": "public", "data": "ordinary text"}),
    ],
)
async def test_middleware_only_payload_obeys_the_rule_edited_media_marker(
    analytics, capture, marker, data, expected
):
    from rudderstack.ai import mcp as rmcp
    from test_serializer_mcp_delivery import V1, connect_replacing, structured_server

    handler = {"row": {"label": "public"}}
    delivered = {"row": {"label": "public", "data": data}}

    def properties(args, result):
        result["row"].update(marker)
        return {"picked": result, "row": result["row"], "sibling": "safe"}

    server = structured_server(handler)
    rmcp.wrap_mcp_server(
        server, capture_content=capture, event_rules={"tools": {"lookup": ToolRule("looked_up", properties)}}
    )
    async with connect_replacing(server, mcp_wire(delivered)) as (client, wrapper):
        wrapper.armed = True
        received = await client.call_tool("lookup", {})
    assert (received.structuredContent if V1 else received.structured_content) == delivered
    props = analytics.one("looked_up")["properties"]
    assert props["sibling"] == "safe"
    if expected is None:
        assert props["picked"] == {} and "row" not in props
    else:
        assert props["picked"] == {"row": expected}
        assert props["row"] == expected


@pytest.mark.parametrize("accepted", [False, True])
async def test_mcp_rule_does_not_refingerprint_aliased_long_text(analytics, monkeypatch, accepted):
    from rudderstack.ai import _tool_rule_capture
    from rudderstack.ai import mcp as rmcp
    from test_mcp_error_message import connect
    from test_serializer_mcp_delivery import structured_server

    shared = "z" * (1 << 20)
    fingerprints = []
    fingerprint = _tool_rule_capture._text

    def counted(value):
        if len(value) == len(shared):
            fingerprints.append(len(value))
        return fingerprint(value)

    monkeypatch.setattr(_tool_rule_capture, "_text", counted)
    server = structured_server({"items": [shared] * 32})
    property_reads = []

    def properties(args, result):
        property_reads.append(True)
        return {"picked": result["items"]}

    rule = ToolRule("looked_up", properties, when=lambda *_: accepted)
    rmcp.wrap_mcp_server(server, capture_content=False, event_rules={"tools": {"lookup": rule}})
    async with connect(server, "legacy") as client:
        await client.call_tool("lookup", {})
    assert bool(analytics.named("looked_up")) is accepted
    assert property_reads == ([True] if accepted else [])
    assert analytics.one("mcp_tool_called")["properties"]["result_size_bytes"] > 32 * len(shared)
    assert sum(fingerprints) <= (3 if accepted else 2) * len(shared)


async def _call_tool_over_transport(server, transport, replacement=None):
    from test_serializer_mcp_delivery import V1, connect_replacing

    low = server._mcp_server if V1 else server._lowlevel_server
    if transport == "memory":
        async with connect_replacing(low, replacement) as (client, wrapper):
            wrapper.armed = replacement is not None
            return await client.call_tool("lookup", {})
    elif transport == "stdio":
        return await _call_tool_over_stdio(low)
    else:
        serve_http = importlib.import_module("test_mcp_v1" if V1 else "mcp_support").serve_http
        if transport == "sse":
            from mcp.client.session import ClientSession
            from mcp.client.sse import sse_client

            with serve_http(server.sse_app()) as url:
                async with sse_client(f"{url}/sse") as streams, ClientSession(*streams) as client:
                    await client.initialize()
                    return await client.call_tool("lookup", {})
        else:
            json_response = transport.endswith("-json")
            if V1:
                from mcp.client.session import ClientSession
                from mcp.client.streamable_http import streamable_http_client

                server.settings.json_response = json_response
                with serve_http(server.streamable_http_app()) as url:
                    async with streamable_http_client(f"{url}/mcp") as streams:
                        async with ClientSession(*streams[:2]) as client:
                            await client.initialize()
                            return await client.call_tool("lookup", {})
            else:
                from mcp import Client

                mode = "2026-07-28" if transport.startswith("modern-") else "legacy"
                with serve_http(server.streamable_http_app(json_response=json_response)) as url:
                    async with Client(f"{url}/mcp", mode=mode) as client:
                        return await client.call_tool("lookup", {})


async def _call_tool_over_stdio(server):
    import anyio
    from mcp.server.stdio import stdio_server

    from mcp_transport_support import input_stream, json_output
    from test_mcp_error_message import types

    input_send, input_read = anyio.create_memory_object_stream(10)
    output_send, output_read = anyio.create_memory_object_stream(10)
    async with anyio.create_task_group() as group:
        async with stdio_server(
            stdin=input_stream(input_read)(), stdout=json_output(output_send)()
        ) as streams:
            group.start_soon(server.run, *streams, server.create_initialization_options())
            await input_send.send(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 0,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-11-25",
                            "capabilities": {},
                            "clientInfo": {"name": "test", "version": "1"},
                        },
                    }
                )
                + "\n"
            )
            assert (await output_read.receive())["id"] == 0
            await input_send.send('{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
            await input_send.send(
                '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"lookup","arguments":{}}}\n'
            )
            with anyio.fail_after(3):
                response = await output_read.receive()
            group.cancel_scope.cancel()
    return types.CallToolResult.model_validate(response["result"])


@pytest.mark.parametrize("capture", [True, False])
def test_argument_field_beyond_snapshot_budget_stays_out_after_rule_deletion(analytics, capture):
    args = {"prefix": [b"x"] * 100_000, "secret": CANARY}

    def properties(args, result):
        del args["prefix"]
        return {"picked": args}

    report(properties, args, capture=capture)
    assert analytics.one("looked_up")["properties"]["picked"] == {"prefix": []}


@pytest.mark.parametrize("capture", [True, False])
async def test_mcp_rejecting_when_does_not_retain_the_handler_envelope(analytics, capture):
    from test_mcp_error_message import V1, Server, connect

    if V1:
        pytest.skip("the MCP 1.x dispatcher itself still owns the envelope at write time")
    from mcp_types import CallToolResult, ListToolsResult, Tool

    from rudderstack.ai import mcp as rmcp

    class Blob(bytearray):
        pass

    class Result(CallToolResult):
        _blob: Blob = PrivateAttr(default_factory=lambda: Blob(1 << 20))

    refs = []
    alive = []

    async def handler(*args):
        result = Result(content=[], structured_content={"value": "handler"})
        refs.append(weakref.ref(result._blob))
        return result

    async def list_tools(*args):
        return ListToolsResult(tools=[Tool(name="lookup", input_schema={"type": "object"})])

    def when(args, result):
        alive.append(refs[0]() is not None)
        return False

    configure(capture_content=capture)
    server = Server("retention", on_call_tool=handler, on_list_tools=list_tools)
    rmcp.wrap_mcp_server(
        server, event_rules={"tools": {"lookup": ToolRule("looked_up", when=when, properties=dict)}}
    )
    async with connect(server, "legacy") as client:
        await client.call_tool("lookup", {})
    assert alive == [False]
    assert not analytics.named("looked_up")


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("edit", ["bytes", "delete", "remove-serializer", "add"])
def test_direct_list_uses_opaque_values_by_identity(analytics, capture, edit):
    calls = []

    class Model:
        def __init__(self, value):
            self.value = value

        def model_dump(self):
            calls.append(self.value)
            return {"id": self.value}

    keep = Model("KEEP")
    items = [Model("DELETED"), keep] if edit == "delete" else [b"x", keep] if edit == "bytes" else [keep]

    def properties(args, result):
        if edit == "delete":
            args["items"].pop(0)
        elif edit == "remove-serializer":
            keep.model_dump = None
            keep.value = CANARY
        elif edit == "add":
            args["items"].append(Model("ADDED"))
        return {"picked": args}

    report(properties, {"items": items}, capture=capture)
    expected, expected_calls = {
        "bytes": ([{"id": "KEEP"}], ["KEEP"]),
        "delete": ([{"id": "KEEP"}], ["DELETED", "KEEP"]),
        "remove-serializer": ([{"id": "KEEP"}], ["KEEP"]),
        "add": ([{"id": "KEEP"}, {"id": "ADDED"}], ["KEEP", "ADDED"]),
    }[edit]
    assert analytics.one("looked_up")["properties"]["picked"] == {"items": expected}
    assert calls == expected_calls


@pytest.mark.parametrize("capture", [True, False])
def test_picking_a_changed_nested_model_does_not_replay_its_input_snapshot(analytics, capture):
    class Model(BaseModel):
        label: Any

    def properties(args, result):
        args["child"].label = SecretStr(CANARY)
        return {"picked": args["child"]}

    report(properties, {"child": Model(label=CANARY)}, capture=capture)
    assert analytics.one("looked_up")["properties"]["picked"] == {"label": "**********"}
    assert CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("capture", [True, False])
def test_rule_reuses_serializer_output_for_argument_root(analytics, capture):
    calls = []

    class Model:
        label = CANARY

        def model_dump(self):
            calls.append(self.label)
            return {"label": self.label}

    def properties(args, result):
        args.label = "MASKED"
        return {"picked": args}

    report(properties, Model(), capture=capture)
    assert analytics.one("looked_up")["properties"]["picked"] == {"label": CANARY}
    assert calls == [CANARY]


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("parts", [60_000, 100_000])
def test_rule_serializes_live_output_without_exceeding_main_budget(analytics, capture, parts):
    calls = []

    class Model:
        def model_dump(self):
            calls.append(True)
            return {"parts": [b"x"] * parts}

    def properties(args, result):
        if parts == 60_000:
            return {"picked": args["child"], "other": [b"x"] * 50_000, "tail": CANARY}
        return {"picked": args, "tail": CANARY}

    report(properties, {"child": Model()}, capture=capture)
    props = analytics.one("looked_up")["properties"]
    actual = {key: props[key] for key in ("picked", "other", "tail") if key in props}
    if parts == 60_000:
        assert actual == {"picked": {"parts": []}, "other": []}
    else:
        assert actual == {"picked": {"child": {"parts": []}}, "tail": CANARY}
    assert calls == [True] * (2 if parts == 60_000 else 1)  # as before this change


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("kind", ["model", "wrapper", "scalar-wrapper"])
def test_rule_captures_slotted_argument_values(analytics, capture, kind):
    from pydantic.v1 import BaseModel as V1Model

    class Model(V1Model):
        __slots__ = ()
        label: str = "PUBLIC"

    @dataclass(slots=True)
    class Wrapper:
        model: Model

    @dataclass(slots=True)
    class ScalarWrapper:
        label: str = "PUBLIC"

    child = {"model": Model(), "wrapper": Wrapper(Model()), "scalar-wrapper": ScalarWrapper()}[kind]
    report(lambda args, result: {"picked": args["child"]}, {"child": child}, capture=capture)
    props = analytics.one("looked_up")["properties"]
    if kind == "model":
        assert "picked" not in props
    else:
        assert props["picked"] == ({} if kind == "wrapper" else {"label": "PUBLIC"})


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("transport", ["memory", "stdio", "http"])
async def test_rejecting_mcp_gate_does_not_pin_an_opaque_structured_child(analytics, capture, transport):
    from rudderstack.ai import mcp as rmcp
    from test_mcp_error_message import V1, connect, types

    module = importlib.import_module("mcp.server.fastmcp" if V1 else "mcp.server.mcpserver")
    server = (module.FastMCP if V1 else module.MCPServer)("retention")

    class Item(BaseModel):
        value: str

    raw = {"nested": {"item": Item(value="PUBLIC")}}
    ref = weakref.ref(raw["nested"]["item"])
    alive = []
    called = []

    @server.tool()
    def lookup() -> types.CallToolResult:
        return types.CallToolResult(content=[], **{"structuredContent" if V1 else "structured_content": raw})

    def when(args, result):
        raw.clear()
        result.clear()
        gc.collect()
        alive.append(ref() is not None)
        return False

    def properties(args, result):
        called.append(True)
        return {}

    rmcp.wrap_mcp_server(
        server,
        capture_content=capture,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties, when)}},
    )
    low = server._mcp_server if V1 else server._lowlevel_server
    if transport == "memory":
        async with connect(low, "legacy") as client:
            await client.call_tool("lookup", {})
    elif transport == "stdio":
        await _call_tool_over_stdio(low)
    elif V1:
        from mcp.client.session import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        from test_mcp_v1 import serve_http

        server.settings.json_response = True
        with serve_http(server.streamable_http_app()) as url:
            async with streamable_http_client(f"{url}/mcp") as streams, ClientSession(*streams[:2]) as client:
                await client.initialize()
                await client.call_tool("lookup", {})
    else:
        from mcp import Client

        from mcp_support import serve_http

        with serve_http(server.streamable_http_app(json_response=True)) as url:
            async with Client(f"{url}/mcp", mode="legacy") as client:
                await client.call_tool("lookup", {})
    assert not called and not analytics.named("looked_up")
    assert alive == [V1 and transport == "memory"]


@pytest.mark.parametrize("capture", [True, False])
async def test_mcp_fresh_property_does_not_walk_the_delivered_row(analytics, monkeypatch, capture):
    from rudderstack.ai import mcp as rmcp
    from test_serializer_mcp_delivery import connect_replacing, structured_server

    delivered = {"row": {"id": 1, "pad": [0] * 10}}
    walked = []
    returned = []
    byte_free = _call_content.byte_free

    def watch(value, *args, **kwargs):
        if returned and type(value) is dict and value == delivered:
            walked.append(value)
        return byte_free(value, *args, **kwargs)

    def properties(args, result):
        returned.append(True)
        return {"fresh": 1}

    monkeypatch.setattr(_call_content, "byte_free", watch)
    server = structured_server({"row": {"id": 1, "pad": [], "data": "before"}})
    rmcp.wrap_mcp_server(
        server, capture_content=capture, event_rules={"tools": {"lookup": ToolRule("looked_up", properties)}}
    )
    async with connect_replacing(server, mcp_wire(delivered)) as (client, wrapper):
        wrapper.armed = True
        await client.call_tool("lookup", {})
    assert analytics.one("looked_up")["properties"]["fresh"] == 1
    assert not walked


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_tuple_mismatch_omits_the_containing_list(analytics, monkeypatch, capture, adapter):
    handler = {"items": [(1, 2)]}
    delivered = {"items": [[1, 3]]}
    rule = ToolRule("looked_up", properties=lambda args, result: {"picked": handler["items"]})
    configure(capture_content=capture)
    serve_observed(adapter, monkeypatch, rule, handler, delivered)
    assert "picked" not in analytics.one("looked_up")["properties"]


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("name_first", [True, False])
def test_a_tool_named_in_a_separate_report_keeps_its_argument_snapshot(analytics, capture, name_first):
    args = {"id": 1}

    def properties(args, result):
        args["id"] = 2
        return {"picked": args}

    configure(capture_content=capture, event_rules={"tools": {"lookup": ToolRule("looked_up", properties)}})
    interaction = start_interaction(user_id="u", emit_prompt=False)
    reports = [{"tool_names": ["lookup"]}, {"tool_args": [args]}]
    for details in reports if name_first else reversed(reports):
        interaction.record_tool_call(tool_call_ids=["t"], **details)
    interaction.record_tool_result("t", result="ok")
    interaction.end()
    assert analytics.one("looked_up")["properties"]["picked"] == {"id": 1}


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("marker", ["image", "Buffer"])
@pytest.mark.parametrize("outcome", ["success", "error", "timeout", "cancelled", "empty", "unknown"])
def test_rule_cannot_revive_a_stripped_object_payload(analytics, capture, marker, outcome):
    @dataclass(slots=True)
    class Part:
        type: str
        data: Any

    class NativePart:
        def __init__(self, kind, data):
            self.type = kind
            self.data = data

    buffer = marker == "Buffer"
    data = [1, 2, 3] if buffer else CANARY
    args = {"parts": [Part(marker, data), NativePart(marker, data)]}

    def properties(args, result):
        allocations = {str(index): {"hold": index} for index in range(64)}
        for part in args["parts"]:
            part.type = "text"
        return {"picked": args, "count": len(allocations)}

    configure(capture_content=capture, event_rules={"tools": {"lookup": ToolRule("looked_up", properties)}})
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    if outcome in {"error", "timeout", "cancelled"}:
        interaction.record_tool_result("t", error=True, error_type=outcome)
    elif outcome != "unknown":
        interaction.record_tool_result("t", result=None if outcome == "empty" else "ok")
    interaction.end()
    props = analytics.one("looked_up")["properties"]
    assert props["picked"] == {"parts": [] if buffer else [{"type": "image"}] * 2}


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("echo", ["unrelated", "child", "root", "wrapper"])
def test_rule_argument_serializers_keep_their_snapshot_when_result_aliases_them(analytics, capture, echo):
    reads = []

    class Model:
        value = "before"

        def model_dump(self):
            reads.append(self.value)
            return {"value": self.value}

    child = Model()
    args = {"child": child}
    result = {"unrelated": "ok", "child": child, "root": args, "wrapper": {"echo": args}}[echo]

    def properties(args, result):
        return {"input": args, "other_input": {"nested": args}}

    configure(capture_content=capture, event_rules={"tools": {"lookup": ToolRule("looked_up", properties)}})
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    child.value = "after"
    interaction.record_tool_result("t", result=result)
    interaction.end()
    props = analytics.one("looked_up")["properties"]
    expected_input = {"child": {"value": "before"}}
    assert props["input"] == expected_input
    assert props["other_input"] == {"nested": expected_input}
    expected_sizes = {
        "unrelated": 2,
        "child": len('{"value":"after"}'),
        "root": len('{"child":{"value":"after"}}'),
    }
    assert props.get("result_size_bytes") == expected_sizes.get(echo)
    assert reads == (["before", "after"] if echo in {"child", "root"} else ["before"])


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("mapping", [dict, UserDict, type("DictSubclass", (dict,), {})])
@pytest.mark.parametrize("marker", [{"type": "Buffer"}, {"type": "image"}, {"mime_type": "image/png"}])
def test_rule_cannot_revive_a_stripped_mapping_payload(analytics, capture, mapping, marker):
    buffer = marker.get("type") == "Buffer"
    args = {"nested": mapping({**marker, "data": [1, 2, 3] if buffer else CANARY})}

    def properties(args, result):
        del args["nested"][next(iter(marker))]
        if buffer:
            args["nested"]["data"] = CANARY
        return {"picked": args}

    report(properties, args, capture=capture)
    assert analytics.one("looked_up")["properties"]["picked"] == ({} if buffer else {"nested": marker})


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("kind", ["mapping", "scalar", "null"])
def test_batched_arguments_only_seed_reachable_serializers(analytics, capture, kind):
    class Item:
        def __init__(self, value):
            self.value = value

        def model_dump(self):
            if kind == "mapping":
                return {"value": self.value}
            return None if kind == "null" else "original" if self.value >= 0 else "edited"

    def properties(args, result):
        args["item"].value = -1
        return {"picked": args}

    configure(
        capture_content=capture,
        event_rules={
            "tools": {"lookup": ToolRule("looked_up", properties, when=lambda args, result: result == "ok")}
        },
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    ids = [str(index) for index in range(32)]
    shared = Item(value=100)
    interaction.record_tool_call(
        tool_call_ids=ids,
        tool_names=["lookup"] * len(ids),
        tool_args=[{"item": Item(value=index), "shared": shared} for index in range(len(ids))],
    )
    assert [len(interaction._tool_calls_by_id[tool_id].opaque_args) for tool_id in ids] == [2] * len(ids)
    interaction.record_tool_result(ids[-1], result="ok")
    interaction.end()
    expected = {
        "mapping": {"item": {"value": 31}, "shared": {"value": 100}},
        "scalar": {"item": "original", "shared": "original"},
        "null": {"item": None, "shared": None},
    }
    assert analytics.one("looked_up")["properties"]["picked"] == expected[kind]


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
@pytest.mark.parametrize("later_alias", [False, True])
def test_mcp_withheld_alias_still_charges_for_delivered_nodes(
    analytics, monkeypatch, capture, adapter, later_alias
):
    from rudderstack.ai import _tool_rule_capture

    monkeypatch.setattr(_tool_rule_capture, "_Budget", lambda: _call_content._Budget(20))
    handler = {"items": ["handler"], "next": ["handler"]}
    delivered = {"items": ["public"] * 14, "next": ["visible"] * 12}

    def properties(args, result):
        result["items"].clear()
        if later_alias:
            return {"first": True, "picked": result["items"], "later": result["next"]}
        return {"first": True, "picked": result["items"], "later": [1, 2, 3, 4]}

    configure(capture_content=capture)
    serve_observed(adapter, monkeypatch, ToolRule("looked_up", properties=properties), handler, delivered)
    props = analytics.one("looked_up")["properties"]
    assert props["first"] is True and "picked" not in props
    assert len(props.get("later", [])) < 4


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
@pytest.mark.parametrize("mask", [False, True])
def test_mcp_opaque_values_must_match_delivery(analytics, monkeypatch, capture, adapter, mask):
    class Payload(BaseModel):
        data: bytes

    class Label(BaseModel):
        label: str | SecretStr

    label = Label(label=CANARY)
    payload = label if mask else Payload(data=b"PRIVATE_CANARY")
    row = {"id": 1, "payload": payload}

    def properties(args, result):
        if mask:
            label.label = SecretStr(CANARY)
        return {"picked": row}

    configure(capture_content=capture)
    serve_observed(
        adapter,
        monkeypatch,
        ToolRule("looked_up", properties=properties),
        {"row": row},
        {"row": {"id": 1, "payload": payload.model_dump(mode="json")}},
    )
    props = analytics.one("looked_up")["properties"]
    assert CANARY not in json.dumps(analytics.events)
    assert props["picked"] == {"id": 1}


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_text_delivery_charges_before_stripping(analytics, monkeypatch, capture, adapter):
    import serializer_capture_mcp as driver

    configure(capture_content=capture)
    v1 = adapter == "python_mcp_v1"
    rule = ToolRule(
        "looked_up", lambda args, result: {"prefix": [None] * 20, "picked": result, "tail": CANARY}
    )
    middleware = driver._middleware(monkeypatch, v1, rule)

    async def handler(request):
        return driver._served(v1, mcp_wire({"label": "handler"}))

    text = json.dumps({"label": "delivered", "mime_type": "image/png", "data": [0] * 99_990})
    asyncio.run(
        driver.serve(middleware, v1, 1, handler, {"content": [{"type": "text", "text": text}]}, lambda: None)
    )
    props = analytics.one("looked_up")["properties"]
    assert props["picked"] == {"label": "delivered", "mime_type": "image/png"}
    assert "tail" not in props and CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_rejecting_gate_does_not_convert_recorded_keys(analytics, monkeypatch, capture, adapter):
    from rudderstack.ai import _tool_rule_capture

    conversions = []
    convert = _tool_rule_capture._key

    def watch(value):
        conversions.append(value)
        return convert(value)

    monkeypatch.setattr(_tool_rule_capture, "_key", watch)
    configure(capture_content=capture)
    rule = ToolRule("looked_up", properties=lambda *_: {"forbidden": CANARY}, when=lambda *_: False)
    serve_observed(adapter, monkeypatch, rule, {"row": {1: CANARY}}, {"row": {"1": "public"}})
    assert not analytics.named("looked_up") and not conversions
    assert CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_rule_without_properties_does_not_resolve_delivery(analytics, monkeypatch, capture, adapter):
    import serializer_capture_mcp as driver
    from rudderstack.ai import mcp as rmcp

    reads = []
    rule_result = rmcp._rule_result
    monkeypatch.setattr(rmcp, "_rule_result", lambda result: reads.append(result) or rule_result(result))
    configure(capture_content=capture)
    v1 = adapter == "python_mcp_v1"
    middleware = driver._middleware(monkeypatch, v1, ToolRule("looked_up", when=lambda *_: True))

    async def handler(request):
        return driver._served(v1, {"content": []})

    asyncio.run(driver.serve(middleware, v1, 1, handler, mcp_wire({"label": CANARY}), lambda: None))
    assert len(reads) == 1
    analytics.one("looked_up")
    assert CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_text_buffer_charges_before_stripping(analytics, monkeypatch, capture, adapter):
    import serializer_capture_mcp as driver

    configure(capture_content=capture)
    v1 = adapter == "python_mcp_v1"
    rule = ToolRule("looked_up", lambda args, result: {"picked": result})
    middleware = driver._middleware(monkeypatch, v1, rule)

    async def handler(request):
        return driver._served(v1, mcp_wire({"pad": [], "tail": "handler"}))

    text = json.dumps({"pad": {"type": "Buffer", "data": [0] * 100_000}, "tail": CANARY})
    asyncio.run(
        driver.serve(middleware, v1, 1, handler, {"content": [{"type": "text", "text": text}]}, lambda: None)
    )
    props = analytics.one("looked_up")["properties"]
    assert "tail" not in props.get("picked", {}) and CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_omits_list_descendant_without_omitting_its_sibling(analytics, monkeypatch, capture, adapter):
    configure(capture_content=capture)
    rule = ToolRule(
        "looked_up", lambda args, result: {"picked": {"summary": "ok", "row": result["items"][0]}}
    )
    structured = {"items": [{"id": 1}]}
    serve_observed(adapter, monkeypatch, rule, structured, structured)
    assert analytics.one("looked_up")["properties"]["picked"] == {"summary": "ok"}


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_matches_strenum_keys(analytics, monkeypatch, capture, adapter):
    class Key(StrEnum):
        NAME = "name"

    configure(capture_content=capture)
    raw = {"row": {Key.NAME: "Ada"}}
    rule = ToolRule("looked_up", lambda args, result: {"picked": raw["row"]})
    serve_observed(adapter, monkeypatch, rule, raw, {"row": {"name": "Ada", "tier": "gold"}})
    assert analytics.one("looked_up")["properties"]["picked"] == {"name": "Ada", "tier": "gold"}


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize(
    "transport",
    ["memory", "stdio", "sse", "legacy-json", "legacy-sse", "modern-json", "modern-sse"],
)
async def test_mcp_replaced_write_does_not_serialize_omitted_model(
    analytics, monkeypatch, capture, transport
):
    from rudderstack.ai import mcp as rmcp
    from test_mcp_error_message import V1, types

    if V1 and transport.startswith("modern-"):
        pytest.skip("transport requires MCP 2.x")
    calls = []

    class Payload(BaseModel):
        public: str = "not delivered"

        @field_serializer("public")
        def serialize(self, value, info):
            calls.append(info.mode)
            return value

    module = importlib.import_module("mcp.server.fastmcp" if V1 else "mcp.server.mcpserver")
    server = (module.FastMCP if V1 else module.MCPServer)("replaced-model")
    delivered = {"base": True}

    @server.tool()
    def lookup() -> types.CallToolResult:
        return types.CallToolResult(
            content=[], **{"structuredContent" if V1 else "structured_content": delivered}
        )

    def properties(args, result):
        assert isinstance(result["model"], Payload)
        return {"picked": result}

    if V1:
        from rudderstack.ai import _mcp_v1

        wire = _mcp_v1._wire

        def add_model(result):
            wired = wire(result)
            if wired.get("structuredContent") == delivered:
                wired["structuredContent"] = {**delivered, "model": Payload()}
            return wired

        monkeypatch.setattr(_mcp_v1, "_wire", add_model)
    elif transport != "memory":

        async def replace(ctx, call_next):
            result = await call_next(ctx)
            if ctx.method == "tools/call":
                return {**result, "structuredContent": delivered}
            return result

        server.middleware.append(replace)

    rmcp.wrap_mcp_server(
        server, capture_content=capture, event_rules={"tools": {"lookup": ToolRule("looked_up", properties)}}
    )
    if not V1:

        async def add_model(ctx, call_next):
            result = await call_next(ctx)
            if ctx.method == "tools/call":
                result["structuredContent"] = {**delivered, "model": Payload()}
            return result

        server.middleware.append(add_model)

    received = await _call_tool_over_transport(server, transport, mcp_wire(delivered))
    assert (received.structuredContent if V1 else received.structured_content) == delivered
    assert calls == []
    assert analytics.one("looked_up")["properties"]["picked"] == delivered


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("payload_kind", ["structured", "text"])
async def test_reused_mcp_row_id_does_not_merge_delivered_fields(analytics, capture, payload_kind):
    await _check_mcp_fresh_row(analytics, capture, payload_kind, replace=False)


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("payload_kind", ["structured", "text"])
async def test_mcp_row_replacement_does_not_merge_delivered_fields(analytics, capture, payload_kind):
    await _check_mcp_fresh_row(analytics, capture, payload_kind, replace=True)


async def _check_mcp_fresh_row(analytics, capture, payload_kind, *, replace):
    from test_serializer_mcp_delivery import V1, Server, connect_replacing, types

    if V1:
        pytest.skip("MCP 2.x middleware")
    from rudderstack.ai import mcp as rmcp

    async def list_tools(*args):
        return types.ListToolsResult(tools=[types.Tool(name="lookup", input_schema={"type": "object"})])

    async def handler(*args):
        if payload_kind == "structured":
            return types.CallToolResult(content=[], structured_content={"row": {"id": 1}})
        return types.CallToolResult(content=[types.TextContent(type="text", text='{"row": {"id": 1}}')])

    async def outer(ctx, call_next):
        result = await call_next(ctx)
        if ctx.method == "tools/call":
            if payload_kind == "structured":
                return {**result, "structuredContent": {"row": {"id": 1, "extra": "delivered"}}}
            return {
                **result,
                "content": [{"type": "text", "text": '{"row": {"id": 1, "extra": "delivered"}}'}],
            }
        return result

    def properties(args, result):
        if replace:
            result["row"] = {"id": 1}
            return {"picked": result["row"]}
        del result["row"]
        return {"picked": {"id": 1}}

    server = Server("row-identity", on_call_tool=handler, on_list_tools=list_tools)
    server.middleware.append(outer)
    rule = ToolRule("looked_up", properties=properties)
    rmcp.wrap_mcp_server(server, capture_content=capture, event_rules={"tools": {"lookup": rule}})
    async with connect_replacing(server, None) as (client, _):
        received = await client.call_tool("lookup", {})
    delivered = (
        received.structured_content if payload_kind == "structured" else json.loads(received.content[0].text)
    )
    assert delivered == {"row": {"id": 1, "extra": "delivered"}}
    assert analytics.one("looked_up")["properties"]["picked"] == {"id": 1}


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
@pytest.mark.parametrize(
    "shape",
    [
        "object",
        "nested-object",
        "structured-list",
        "structured-rebuilt-list",
        "text-object",
        "text-list",
        "text-rebuilt-list",
        "several",
        "mixed",
    ],
)
@pytest.mark.parametrize("during_when", [True, False], ids=["during-when", "during-properties"])
def test_mcp_delivery_pin_matrix(analytics, monkeypatch, capture, emit_spans, adapter, shape, during_when):
    import serializer_capture_mcp as driver
    from rudderstack.ai import _tool_rule_capture

    v1 = adapter == "python_mcp_v1"
    rebuilt = "rebuilt" in shape
    row = {"id": "PUBLIC"}
    replacement = [row] if rebuilt else row
    observed = []
    recycled = object()

    def identity(value):
        if value is replacement or any(value is before for before in observed):
            return id(recycled)
        return id(value)

    visit = _tool_rule_capture.HandlerRecord._visit

    def observe(self, value, *args):
        if type(value) is type(replacement) and value == replacement:
            observed.append(value)
        return visit(self, value, *args)

    monkeypatch.setattr(_tool_rule_capture.HandlerRecord, "_visit", observe)
    monkeypatch.setattr(_tool_rule_capture, "id", identity, raising=False)
    monkeypatch.setattr(_call_content, "id", identity, raising=False)

    def wire(row):
        if shape in {"object", "text-object"}:
            value = {"row": row}
        elif shape == "nested-object":
            value = {"nested": {"row": row}}
        else:
            value = [{"rows": [row]}]
        if not shape.startswith("text") and shape not in {"several", "mixed"}:
            return {"content": [], "structuredContent": value}
        blocks = [{"type": "text", "text": json.dumps(value)}]
        if shape == "several":
            blocks.append({"type": "text", "text": "PUBLIC"})
        elif shape == "mixed":
            blocks.append({"type": "image", "data": "AA==", "mimeType": "image/png"})
        return {"content": blocks}

    def replace(result):
        if result is None:
            return
        if shape in {"object", "text-object"}:
            parent, key = result, "row"
        elif shape == "nested-object":
            parent, key = result["nested"], "row"
        elif rebuilt:
            parent, key = result[0], "rows"
        else:
            parent, key = result[0]["rows"], 0
        parent[key] = replacement

    def when(args, result):
        if during_when:
            replace(result)
        return True

    def properties(args, result):
        if not during_when:
            replace(result)
        return {"picked": result}

    original = dict(row)
    configure(capture_content=capture, emit_spans=emit_spans)
    middleware = driver._middleware(
        monkeypatch, v1, ToolRule("looked_up", properties=properties, when=when if during_when else None)
    )

    async def handler(request):
        if v1 and shape.startswith("structured-"):
            return wire(original)
        return driver._served(v1, wire(original))

    asyncio.run(driver.serve(middleware, v1, 1, handler, wire({**original, "extra": CANARY}), lambda: None))
    assert CANARY not in json.dumps(analytics.events)
    expected = wire(row)
    if shape.startswith("text"):
        picked = json.loads(expected["content"][0]["text"])
    else:
        picked = expected.get("structuredContent")
    if rebuilt:
        picked = [{}]
    assert analytics.one("looked_up")["properties"]["picked"] == picked


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("transport", ["memory", "in_process"])
async def test_mcp_v2_reuses_middleware_model_capture(analytics, capture, transport):
    from test_serializer_mcp_delivery import V1, connect_replacing, structured_server

    if V1:
        pytest.skip("MCP 2.x middleware")
    from mcp import Client

    from rudderstack.ai import mcp as rmcp

    calls = []

    class Payload(BaseModel):
        public: str

        @field_serializer("public")
        def serialize(self, value, info):
            calls.append(info.mode)
            return value

    async def inner(ctx, call_next):
        result = await call_next(ctx)
        if ctx.method == "tools/call":
            result["structuredContent"]["model"] = Payload(public="ok")
        return result

    server = structured_server({"base": True})
    rule = ToolRule("looked_up", lambda args, result: {"picked": result["model"]})
    rmcp.wrap_mcp_server(server, capture_content=capture, event_rules={"tools": {"lookup": rule}})
    server.middleware.append(inner)
    if transport == "memory":
        async with connect_replacing(server, None) as (client, _):
            await client.call_tool("lookup", {})
    else:
        async with Client(server, mode="auto") as client:
            await client.call_tool("lookup", {})
    assert calls == ["python", "json"]
    assert analytics.one("looked_up")["properties"]["picked"] == {"public": "ok"}


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("payload_kind", ["model", "media", "key"])
async def test_mcp_v2_releases_raw_child_before_outer_middleware(analytics, capture, payload_kind):
    from test_serializer_mcp_delivery import V1, Server, connect_replacing, types

    if V1:
        pytest.skip("MCP 2.x middleware")
    from rudderstack.ai import mcp as rmcp

    class Payload(BaseModel):
        public: str = "ok"
        private: bytes = Field(default=b"x" * (1 << 20), exclude=True)

    refs, alive, gates = [], [], []

    def large_text():
        return "x" * (2 << 20)

    async def handler(*args):
        if payload_kind == "media":
            payload = {"type": "image", "data": large_text()}
        elif payload_kind == "key":
            payload = {large_text(): "discarded"}
        else:
            payload = Payload()
            refs.append(weakref.ref(payload))
        return types.CallToolResult(content=[], structured_content={"nested": {"child": payload}})

    async def list_tools(*args):
        return types.ListToolsResult(tools=[types.Tool(name="lookup", input_schema={"type": "object"})])

    async def outer(ctx, call_next):
        result = await call_next(ctx)
        if ctx.method == "tools/call":
            if payload_kind != "model":
                alive.append(
                    any(
                        trace.size >= 2 << 20
                        and trace.traceback[0].filename == __file__
                        and trace.traceback[0].lineno == large_text.__code__.co_firstlineno + 1
                        for trace in tracemalloc.take_snapshot().traces
                    )
                )
            else:
                alive.append(refs[0]() is not None)
        return result

    async def replace(ctx, call_next):
        result = await call_next(ctx)
        if ctx.method == "tools/call":
            return {"content": [], "structuredContent": {"visible": True}}
        return result

    def when(args, result):
        gates.append(True)
        return False

    server = Server("retention", on_call_tool=handler, on_list_tools=list_tools)
    server.middleware.append(outer)
    rule = ToolRule("looked_up", lambda *_: {}, when=when)
    rmcp.wrap_mcp_server(server, capture_content=capture, event_rules={"tools": {"lookup": rule}})
    if payload_kind != "model":
        server.middleware.append(replace)
    tracing = payload_kind != "model" and not tracemalloc.is_tracing()
    if tracing:
        tracemalloc.start()
    try:
        async with connect_replacing(server, None) as (client, _):
            received = await client.call_tool("lookup", {})
    finally:
        if tracing:
            tracemalloc.stop()
    if payload_kind != "model":
        assert received.structured_content == {"visible": True}
    assert alive == [False] and gates == [True]
    assert not analytics.named("looked_up")


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("marker", [{"type": "Buffer"}, {"type": "image"}])
def test_a_result_sharing_a_nested_argument_keeps_its_payload_stripped(analytics, capture, marker):
    buffer = marker["type"] == "Buffer"
    nested = UserDict({**marker, "data": [1, 2, 3] if buffer else CANARY})
    args = {"nested": nested}

    def properties(args, result):
        args["nested"]["type"] = "text"
        return {"picked": args}

    report(properties, args, {"echo": nested}, capture=capture)
    picked = analytics.one("looked_up")["properties"].get("picked", {})
    assert CANARY not in json.dumps(picked)
    assert picked.get("nested", {}).get("data") != [1, 2, 3]


@pytest.mark.parametrize("capture", [True, False])
def test_a_rejecting_rule_with_properties_does_not_hold_removed_arguments(analytics, capture):
    class Blob(bytearray):
        pass

    args = {"child": {"blob": Blob(1 << 20)}}
    blob = weakref.ref(args["child"]["blob"])
    alive = []

    def when(args, result):
        gc.collect()
        alive.append(blob() is not None)
        return False

    configure(
        capture_content=capture,
        event_rules={
            "tools": {"lookup": ToolRule("looked_up", when=when, properties=lambda a, r: {"input": a})}
        },
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    del args["child"]
    interaction.record_tool_result("t", result="ok")
    interaction.end()
    assert alive == [False]


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
@pytest.mark.parametrize("shape", ["map", "list", "row"])
@pytest.mark.parametrize("editor", ["application", "rule"])
def test_argument_uri_sends_its_saved_copy_after_prefix_removal(
    analytics, capture, emit_spans, shape, editor
):
    @dataclass
    class Row:
        uri: str

    uri = f"data:image/png;base64,{CANARY}"
    args = {"value": {"map": uri, "list": [uri], "row": [Row(uri)]}[shape], "label": "PUBLIC"}

    def strip_prefix():
        if shape == "map":
            args["value"] = args["value"].split(",", 1)[1]
        elif shape == "list":
            args["value"][0] = args["value"][0].split(",", 1)[1]
        else:
            row = args["value"][0]
            row.uri = row.uri.split(",", 1)[1]

    def properties(args, result):
        if editor == "rule":
            strip_prefix()
        return {"picked": args}

    configure(
        capture_content=capture,
        emit_spans=emit_spans,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties=properties)}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    if editor == "application":
        strip_prefix()
    interaction.record_tool_result("t", result="ok")
    interaction.end()

    kept = "data:image/png"
    value = {"map": kept, "list": [kept], "row": [{"uri": kept}]}[shape]
    assert analytics.one("looked_up")["properties"]["picked"] == {"value": value, "label": "PUBLIC"}
    assert CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_observed_media_payload_moved_by_middleware_stays_stripped(
    analytics, monkeypatch, capture, emit_spans, adapter
):
    handler = {"value": [{"type": "image", "base64": CANARY, "label": "PUBLIC"}]}
    delivered = {"value": [{"type": "image", "moved": CANARY, "label": "PUBLIC"}]}
    configure(capture_content=capture, emit_spans=emit_spans)
    serve_observed(
        adapter,
        monkeypatch,
        ToolRule("looked_up", lambda args, result: {"picked": handler}),
        handler,
        delivered,
    )
    assert analytics.one("looked_up")["properties"]["picked"] == {
        "value": [{"type": "image", "label": "PUBLIC"}]
    }
    assert CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
@pytest.mark.parametrize("marker", ["image", "audio", "file"])
def test_argument_media_payload_moved_to_sibling_is_sent_as_the_rule_placed_it(
    analytics, capture, emit_spans, marker
):
    args = {"part": {"type": marker, "base64": CANARY, "label": "PUBLIC"}}

    def properties(args, result):
        part = args["part"]
        args["moved"] = part.pop("base64")
        return {"picked": dict(args), "label": "PUBLIC"}

    report(properties, args, "ok", capture=capture, emit_spans=emit_spans)

    props = analytics.one("looked_up")["properties"]
    assert props["picked"] == {"part": {"type": marker, "label": "PUBLIC"}, "moved": CANARY}
    assert props["label"] == "PUBLIC"
    assert json.dumps(analytics.events).count(CANARY) == 1  # only where the rule put it


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
@pytest.mark.parametrize("shape", ["dict", "list"])
def test_text_a_rule_moves_out_of_a_payload_is_sent_as_the_rule_placed_it(
    analytics, capture, emit_spans, shape
):
    inner = {"private": CANARY}
    payload = inner if shape == "dict" else [inner]
    args = {"part": {"type": "image", "data": payload, "label": "PUBLIC"}}

    def properties(args, result):
        part = args["part"]
        moved = part.pop("data")
        copied_text = (" " + inner["private"])[1:]
        return {"picked": {"moved": moved, "copied": [copied_text], "label": part["label"]}}

    report(properties, args, "ok", capture=capture, emit_spans=emit_spans)

    picked = analytics.one("looked_up")["properties"]["picked"]
    assert picked == {"moved": payload, "copied": [CANARY], "label": "PUBLIC"}
    assert json.dumps(analytics.events).count(CANARY) == 2  # only the two places the rule put it


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
def test_uri_argument_list_sends_its_saved_copy_when_resized(analytics, capture, emit_spans):
    uri = f"data:image/png;base64,{CANARY}"
    args = {"items": [uri, "PUBLIC"]}
    configure(
        capture_content=capture,
        emit_spans=emit_spans,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties=lambda args, _: {"picked": args})}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    body = uri.partition(",")[2]
    args["items"][:] = ["PUBLIC", body, body]
    args["moved"] = body
    interaction.record_tool_result("t", result="ok")
    interaction.end()

    picked = analytics.one("looked_up")["properties"]["picked"]
    assert picked == {"items": ["data:image/png", "PUBLIC"]}
    assert CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
def test_a_media_model_the_rule_unmarks_sends_its_fields(analytics, capture, emit_spans):
    calls = []

    class Part(BaseModel):
        type: str = "image"
        data: str = CANARY
        label: str = "PUBLIC"

        @field_serializer("label")
        def dump_label(self, label):
            calls.append(label)
            return label

    def properties(args, result):
        args["part"].type = "text"
        return {"picked": args["part"]}

    report(properties, {"part": Part()}, "ok", capture=capture, emit_spans=emit_spans)

    picked = analytics.one("looked_up")["properties"]["picked"]
    assert picked == {"data": CANARY, "label": "PUBLIC", "type": "text"}
    assert calls == ["PUBLIC", "PUBLIC"]
    assert json.dumps(analytics.events).count(CANARY) == 1


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
@pytest.mark.parametrize("placement", ["root", "nested", "separate"])
def test_failed_argument_serializer_can_recover_in_result_report(analytics, capture, emit_spans, placement):
    calls = []

    class Recovering:
        def model_dump(self):
            calls.append(True)
            if len(calls) == 1:
                raise ValueError("not ready")
            return {"ok": True}

    value = Recovering()
    report(
        lambda args, result: {"picked": value, "nested": {"value": value}},
        value if placement == "root" else {"value": value},
        "ok" if placement == "separate" else value,
        capture=capture,
        emit_spans=emit_spans,
    )

    props = analytics.one("looked_up")["properties"]
    assert props["picked"] == {"ok": True}
    assert props["nested"] == {"value": {"ok": True}}
    assert props["result_size_bytes"] == (2 if placement == "separate" else len('{"ok":true}'))
    assert calls == [True, True]


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
@pytest.mark.parametrize("shape", [tuple, type("ListSubclass", (list,), {})])
@pytest.mark.parametrize("envelope", [True, False])
@pytest.mark.parametrize("changed", [True, False])
def test_observed_non_plain_rows_require_a_delivery_match(
    analytics, monkeypatch, capture, emit_spans, adapter, shape, envelope, changed
):
    rows = shape([{"type": "image", "data": CANARY, "label": "PUBLIC"}])

    class Envelope:
        def model_dump(self):
            return {"rows": rows}

    configure(capture_content=capture, emit_spans=emit_spans)
    serve_observed(
        adapter,
        monkeypatch,
        ToolRule("looked_up", properties=lambda args, result: {"picked": Envelope() if envelope else rows}),
        {"rows": rows},
        {"rows": [{"type": "image", "data": CANARY, "label": "DELIVERED" if changed else "PUBLIC"}]},
    )

    props = analytics.one("looked_up")["properties"]
    expected = [{"type": "image", "label": "PUBLIC"}]
    if changed:
        assert props.get("picked") == ({} if envelope else None)
    else:
        assert props["picked"] == ({"rows": expected} if envelope else expected)
    assert CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
def test_a_withheld_buffer_does_not_shift_a_public_list_sibling(analytics, capture, emit_spans):
    def properties(args, result):
        del args["items"][0]["type"]
        return {"picked": dict(args)}

    args = {"items": [{"type": "Buffer", "data": [65, 66, 67]}, {"label": "PUBLIC"}]}
    report(properties, args, "ok", capture=capture, emit_spans=emit_spans)

    assert analytics.one("looked_up")["properties"]["picked"] == {"items": [{}, {"label": "PUBLIC"}]}


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("emit_spans", [True, False])
@pytest.mark.parametrize("kind", [bytes, bytearray, memoryview])
def test_rule_cannot_move_decoded_argument_buffer_to_a_sibling(analytics, capture, emit_spans, kind):
    def properties(args, result):
        args["moved"] = bytes(args.pop("value")).decode()
        return {"picked": args}

    report(
        properties,
        {"value": kind(CANARY.encode()), "label": "PUBLIC"},
        "ok",
        capture=capture,
        emit_spans=emit_spans,
        when=lambda args, result: True,
    )

    assert analytics.one("looked_up")["properties"]["picked"] == {"label": "PUBLIC"}
    assert CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("editor", ["application", "rule"])
@pytest.mark.parametrize("placement", ["sibling", "fresh"])
@pytest.mark.parametrize(
    ("operation", "transform"),
    [
        ("bytes", lambda value: bytes(value).decode()),
        ("bytearray", lambda value: bytearray(value).decode()),
        ("list", list),
        ("copy", lambda value: copy.copy(value).decode()),
        ("deepcopy", lambda value: copy.deepcopy(value).decode()),
        ("append", lambda value: [*value, 33]),
        ("slice", lambda value: list(value[1:-1])),
        ("reencode", lambda value: base64.urlsafe_b64encode(base64.b64decode(value)).decode().rstrip("=")),
    ],
)
def test_copied_argument_media_payload_is_sent_only_where_the_rule_put_it(
    analytics, capture, emit_spans, editor, placement, operation, transform
):
    payload = (
        base64.b64encode(CANARY.encode()).decode() if operation == "reencode" else bytearray(CANARY.encode())
    )
    args = {"part": {"type": "image", "data": payload}, "label": "PUBLIC"}

    def move(root):
        root["moved"] = transform(root["part"].pop("data"))

    def properties(root, result):
        if editor == "rule":
            move(root)
        if placement == "fresh":
            root = {key: root[key] for key in ("label", "moved")}
        return {"picked": root}

    configure(
        analytics=analytics,
        capture_content=capture,
        emit_spans=emit_spans,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties=properties)}},
    )
    run = start_interaction(user_id="u", emit_prompt=False)
    run.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    if editor == "application":
        move(args)
    run.record_tool_result("t", result="ok")
    run.end()

    expected = {"label": "PUBLIC"}
    if placement == "sibling":
        expected["part"] = {"type": "image"}
    else:  # text the app or rule derived from the payload is not one itself
        expected["moved"] = transform(payload)
    assert analytics.one("looked_up")["properties"]["picked"] == expected


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
def test_argument_payload_fingerprint_does_not_call_app_buffer(analytics, capture, emit_spans):
    calls = []

    class AppBuffer(bytearray):
        def __buffer__(self, flags):
            calls.append(flags)
            return memoryview(CANARY.encode())

    def when(args, result):
        assert calls == []
        return True

    report(
        lambda args, result: {"picked": args},
        {"part": {"type": "image", "data": AppBuffer(CANARY.encode())}, "label": "PUBLIC"},
        "ok",
        when=when,
        capture=capture,
        emit_spans=emit_spans,
    )

    assert calls == []
    picked = analytics.one("looked_up")["properties"]["picked"]
    assert picked == {"part": {"type": "image"}, "label": "PUBLIC"}


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
def test_disjoint_payload_pairs_do_not_hide_bbox(analytics, capture, emit_spans):
    args = {"media": {"type": "image", "data": bytes([10, 20, 0, 20, 90, 0, 90, 120])}}
    report(
        lambda args, result: {"bbox": [10, 20, 90, 120]}, args, "ok", capture=capture, emit_spans=emit_spans
    )

    assert analytics.one("looked_up")["properties"]["bbox"] == [10, 20, 90, 120]


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("live_args", [False, True])
def test_deleted_argument_payload_stays_hidden_after_label(analytics, capture, emit_spans, live_args):
    args = {"list": ["PUBLIC"], "media": {"type": "image", "data": b"PRIVATE"}}
    configure(
        analytics=analytics,
        capture_content=capture,
        emit_spans=emit_spans,
        event_rules={
            "tools": {
                "lookup": ToolRule(
                    "looked_up",
                    when=(lambda args, _: True) if live_args else None,
                    properties=lambda args, _: {"picked": args},
                )
            }
        },
    )
    run = start_interaction(user_id="u", emit_prompt=False)
    run.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    args["list"].extend(args["media"]["data"])
    del args["media"]
    run.record_tool_result("t", result="ok")
    run.end()

    picked = analytics.one("looked_up")["properties"]["picked"]
    assert picked["list"] == ["PUBLIC"]


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("position", ["first", "middle", "last", "several", "nested"])
def test_copied_padded_numbers_in_fresh_list_match_main(analytics, capture, emit_spans, position):
    class ByteInt(int):
        pass

    args = {"media": {"type": "image", "data": b"PRIVATE"}}

    def properties(args, result):
        copied = [254, *map(ByteInt, args["media"]["data"][1:-1]), 253]
        items = {
            "first": ["PUBLIC", *copied],
            "middle": [*copied[:3], "PUBLIC", *copied[3:]],
            "last": [*copied, "PUBLIC"],
            "several": ["PUBLIC", *copied[:3], "PUBLIC", *copied[3:], "PUBLIC"],
            "nested": ["PUBLIC", copied],
        }[position]
        return {"picked": {"list": items, "label": "PUBLIC"}}

    report(properties, args, "ok", capture=capture, emit_spans=emit_spans)

    assert analytics.one("looked_up")["properties"]["picked"] == {
        "label": "PUBLIC",
        "list": {
            "first": ["PUBLIC", 254, 82, 73, 86, 65, 84, 253],
            "middle": [254, 82, 73, "PUBLIC", 86, 65, 84, 253],
            "last": [254, 82, 73, 86, 65, 84, 253, "PUBLIC"],
            "several": ["PUBLIC", 254, 82, 73, "PUBLIC", 86, 65, 84, 253, "PUBLIC"],
            "nested": ["PUBLIC", [254, 82, 73, 86, 65, 84, 253]],
        }[position],
    }


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
def test_large_image_keeps_snapshot_and_fresh_numeric_lists(analytics, capture, emit_spans):
    image = random.Random(7553).randbytes(20_000)
    args = {"media": {"type": "image", "data": image}, "bbox": [10, 20, 90, 120]}

    report(
        lambda args, _: {"picked": args, "bbox": args["bbox"], "fresh": [255, 255, 255]},
        args,
        "ok",
        capture=capture,
        emit_spans=emit_spans,
    )

    props = analytics.one("looked_up")["properties"]
    assert props["picked"] == {"media": {"type": "image"}, "bbox": [10, 20, 90, 120]}
    assert props["bbox"] == [10, 20, 90, 120]
    assert props["fresh"] == [255, 255, 255]


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("payload_kind", ["native", "base64", "uri"])
@pytest.mark.parametrize("replace", [False, True])
def test_arguments_beside_a_payload_send_their_saved_copy_and_nested_objects_are_live(
    analytics, capture, emit_spans, payload_kind, replace
):
    image = random.Random(7553).randbytes(20_000)
    encoded = base64.b64encode(image).decode()
    media = {"type": "image", "data": image if payload_kind == "native" else encoded}
    if payload_kind == "uri":
        media = "data:image/png;base64," + encoded
    args = {"nested": {"bbox": [10, 20, 90, 120]}, "media": media}

    def properties(args, result):
        added = list(image[:7])
        args["derived"] = added
        args["nested"]["fresh"] = [255, 255, 255]
        return {"picked": args, "derived": added, "nested": args["nested"]}

    configure(
        capture_content=capture,
        emit_spans=emit_spans,
        event_rules={"tools": {"lookup": ToolRule("looked_up", when=lambda *_: True, properties=properties)}},
    )
    run = start_interaction(user_id="u", emit_prompt=False)
    run.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    if replace:
        args["nested"]["bbox"][0] = 64
    args["nested"]["bbox"].extend(image[:7])
    args["late"] = "PUBLIC"
    run.record_tool_result("t", result="ok")
    run.end()

    bbox = [64 if replace else 10, 20, 90, 120, *image[:7]]
    props = analytics.one("looked_up")["properties"]
    assert props["picked"] == {
        "media": "data:image/png" if payload_kind == "uri" else {"type": "image"},
        "nested": {"bbox": [10, 20, 90, 120]},
    }
    assert props["derived"] == list(image[:7])
    assert props["nested"] == {"bbox": bbox, "fresh": [255, 255, 255]}


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("mask", ["***", "[REDACTED]", None, "", "S***T", 0, False, "replacement"])
def test_edits_to_an_argument_object_beside_a_payload_are_not_sent(analytics, capture, emit_spans, mask):
    args = {
        "media": {"type": "image", "data": b"PRIVATE"},
        "email": "SECRET",
        "number": 123456,
        "nested": {"email": "SECRET"},
        "object": {"email": "SECRET"},
        "item": ["SECRET", "b"],
        "list": ["SECRET"],
    }

    original = {key: copy.deepcopy(value) for key, value in args.items() if key != "media"}

    def properties(args, _):
        args["email"] = args["number"] = args["object"] = args["list"] = mask
        args["nested"]["email"] = args["item"][0] = mask
        return {"picked": args}

    report(properties, args, "ok", capture=capture, emit_spans=emit_spans)

    picked = analytics.one("looked_up")["properties"]["picked"]
    assert picked == {"media": {"type": "image"}, **original}


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize(
    ("order", "style"),
    [
        ((1, 2), "original"),
        ((0, 2), "original"),
        ((1, 0, 2), "original"),
        ((2, 1, 0), "original"),
        ((1, 2), "shallow"),
        ((1,), "equal"),
        ((1, 2), "nested"),
        ((1, 0, 2), "nested"),
        ((1, 0, 2), "mask"),
    ],
)
def test_reordered_rows_beside_a_payload_send_the_saved_copy(analytics, capture, emit_spans, order, style):
    rows = [
        {"id": "a", "bbox": [10, 5, 90, 50]},
        {"id": "b", "bbox": [10, 20, 90, 120]},
        {"id": "c", "bbox": [1, 2, 3, 4]},
    ]
    if style == "nested":
        rows = [row["bbox"] for row in rows]
    expected = copy.deepcopy(rows)

    def properties(args, _):
        chosen = [args["rows"][index] for index in order]
        if style == "shallow":
            chosen = [dict(row) for row in chosen]
        if style == "equal":
            chosen = copy.deepcopy(chosen)
        if style == "mask":
            chosen[0]["id"] = "MASKED"
        args["rows"] = chosen
        return {"picked": args}

    report(
        properties,
        {"rows": rows, "media": {"type": "image", "data": b"PRIVATE"}},
        "ok",
        capture=capture,
        emit_spans=emit_spans,
    )
    assert analytics.one("looked_up")["properties"]["picked"]["rows"] == expected


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("with_media", [False, True])
@pytest.mark.parametrize(
    ("target", "mask"),
    [("email", "[REDACTED]"), ("email", None), ("email", 0), ("email", "S***T"), ("user", "[REDACTED]")],
)
def test_snapshot_masks_depend_on_stripping(analytics, capture, emit_spans, with_media, target, mask):
    args = {"user": {"email": "SECRET", "k": 1}}
    media = {"media": {"type": "image"}} if with_media else {}
    if with_media:
        args.update(media={"type": "image", "data": b"PRIVATE"})

    def properties(args, _):
        (args if target == "user" else args["user"])[target] = mask
        return {"picked": args}

    report(properties, args, "ok", capture=capture, emit_spans=emit_spans)
    expected = {"user": {"email": mask, "k": 1} if target == "email" else mask}
    if with_media:  # the call-start copy of the arguments goes out
        expected = {"user": {"email": "SECRET", "k": 1}}
    assert analytics.one("looked_up")["properties"]["picked"] == {**media, **expected}


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("axis", ["picked-first", "user-first", "marker", "echo", "mime", "reject"])
def test_snapshot_review_cases(analytics, capture, emit_spans, axis):
    calls = []

    class User:
        field = "PRIVATE"

        def model_dump(self):
            calls.append("user")
            return {"field": "MASKED"}

    args = {"media": {"type": "image", "data": b"OTHER"}, "user": {"field": "SECRET"}}
    expected = {
        "picked": {"media": {"type": "image"}, "user": {"field": "SECRET"}},
        "user": {"field": "MASKED"},
    }
    result = "ok"
    if axis == "marker":
        args["blob"] = {"data": "public-data"}
        expected = {
            "picked": {
                "media": {"type": "image"},
                "user": {"field": "SECRET"},
                "blob": {"data": "public-data"},
            },
            "blob": {"mime_type": "image/png"},
        }
    elif axis == "echo":
        args["media"]["data"] = list(b"PRIVATE")
        result = args
        expected = {"picked": {"media": {"data": list(b"PRIVATE")}, "user": {"field": "SECRET"}}}
    elif axis == "mime":
        args["fmt"] = RootModel[str]("image/png")
        expected = {"built": {"mime_type": "image/jpeg"}}
    elif axis == "reject":
        payload = {"type": "image", "data": b"x" * (1024 * 1024)}
        args = {"photos": [payload] * 1024}

    def properties(args, _):
        if axis == "marker":
            args["blob"].update(mime_type="image/png", data="PRIVATE")
            return {"picked": args, "blob": args["blob"]}
        if axis == "echo":
            args["media"] = copy.deepcopy(args["media"])
            del args["media"]["type"]
            return {"picked": args}
        if axis == "mime":
            args["fmt"].root = "image/jpeg"
            return {"built": {"mime_type": args["fmt"], "data": "UFJJVkFURQ=="}}
        args["user"] = User()
        pairs = [("picked", args), ("user", args["user"])]
        return dict(reversed(pairs) if axis == "user-first" else pairs)

    report(
        properties,
        args,
        result,
        capture=capture,
        emit_spans=emit_spans,
        when=(lambda *_: False) if axis == "reject" else None,
    )
    if axis == "reject":
        assert calls == []
        assert not any(event["event"] == "looked_up" for event in analytics.events)
    else:
        props = analytics.one("looked_up")["properties"]
        assert {key: props[key] for key in expected} == expected
        assert calls == (["user"] if axis in {"picked-first", "user-first"} else [])


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
def test_replacements_in_an_argument_object_beside_a_payload_are_not_sent(analytics, capture, emit_spans):
    args = {
        "media": {"type": "image", "data": b"PRIVATE"},
        "scalar": "SECRET",
        "object": {"email": "SECRET"},
        "same_length": [1, 2, 3],
        "shorter": [1, {"a": 1}, "b"],
        "longer": ["a", "b", "c"],
        "nested": {"email": "SECRET", "public": "PUBLIC"},
    }

    original = copy.deepcopy({key: value for key, value in args.items() if key != "media"})

    def properties(args, _):
        args["scalar"] = list(b"PRIVATE")
        args["object"] = ["PUBLIC"]
        args["same_length"][:] = [1, 7, 3]
        del args["shorter"][0]
        args["longer"][:] = ["new", "a", "c", "new"]
        del args["nested"]["email"]
        args["nested"]["late"] = "PRIVATE"
        return {"picked": args}

    report(properties, args, "ok", capture=capture, emit_spans=emit_spans)

    picked = analytics.one("looked_up")["properties"]["picked"]
    assert picked == {"media": {"type": "image"}, **original}


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("source", [b"P", b"PU"])
def test_short_payload_prefix_does_not_hide_public_label(analytics, capture, emit_spans, source):
    report(
        lambda args, _: {"picked": args},
        {"media": {"type": "image", "data": source}, "list": ["PUBLIC"]},
        "ok",
        capture=capture,
        emit_spans=emit_spans,
    )
    assert analytics.one("looked_up")["properties"]["picked"]["list"] == ["PUBLIC"]


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("wrapped", ["int", "bytes"])
def test_appended_byte_subclasses_do_not_bypass_argument_snapshot(analytics, capture, emit_spans, wrapped):
    class ByteInt(int):
        pass

    class ByteString(bytes):
        pass

    args = {"list": ["PUBLIC"], "media": {"type": "image", "data": b"PRIVATE"}}
    configure(
        analytics=analytics,
        capture_content=capture,
        emit_spans=emit_spans,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties=lambda args, _: {"picked": args})}},
    )
    run = start_interaction(user_id="u", emit_prompt=False)
    run.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    payload = args["media"]["data"]
    copied = list(map(ByteInt, payload)) if wrapped == "int" else [ByteString(payload)]
    args["list"].extend([254, *copied, 253])
    run.record_tool_result("t", result="ok")
    run.end()

    assert analytics.one("looked_up")["properties"]["picked"] == {
        "list": ["PUBLIC"],
        "media": {"type": "image"},
    }


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("emit_spans", [False, True])
def test_replacement_bytes_do_not_hide_snapshotted_public_label(analytics, capture, emit_spans):
    args = {"media": {"type": "image", "data": b"PRIVATE"}, "label": "PUBLIC"}
    configure(
        analytics=analytics,
        capture_content=capture,
        emit_spans=emit_spans,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties=lambda args, _: {"picked": args})}},
    )
    run = start_interaction(user_id="u", emit_prompt=False)
    run.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    args["media"]["data"] = b"PUBLIC"
    run.record_tool_result("t", result="ok")
    run.end()

    assert analytics.one("looked_up")["properties"]["picked"] == {
        "label": "PUBLIC",
        "media": {"type": "image"},
    }


_PAYLOAD = "PRIVATE-PAYLOAD"
_NESTED = {
    "object": (lambda a: a["row"], lambda a: a["row"]),
    "list": (lambda a: a["tags"], lambda a: a["tags"]),
    "list-row": (lambda a: a["rows"][1], lambda a: a["rows"][1]),
    "fresh": (lambda a: a["row"], lambda a: {"inside": [a["row"]]}),
    "sliced": (lambda a: a["rows"][1], lambda a: a["rows"][1:]),
}
_WRITTEN = {
    "payload": lambda: _PAYLOAD,
    "clone": lambda: "".join(list(_PAYLOAD)),
    "fragment": lambda: _PAYLOAD[2:],
    "mask": lambda: "[REDACTED]",
    "number": lambda: 41,
}


def _nested_args(where):
    media = {"type": "image", "data": _PAYLOAD}
    args = {
        "row": {"label": "PUBLIC", "keep": "kept", "drop": "dropped"},
        "tags": ["PUBLIC", "kept"],
        "rows": [{"label": "first"}, {"label": "PUBLIC", "keep": "kept", "drop": "dropped"}],
        "media": media,
    }
    if where == "none":
        del args["media"]
    elif where == "same-object":
        args["row"]["media"] = args["rows"][1]["media"] = media
    elif where == "after-large":
        args = {"large": {"type": "image", "data": "L" * 40_000}, **args}
    return args


def _write(target, value):
    if isinstance(target, list):
        target[0] = value
    else:
        target["label"] = value


@pytest.mark.parametrize("editor", ["app", "rule"])
@pytest.mark.parametrize("where", ["elsewhere", "same-object", "after-large", "none"])
@pytest.mark.parametrize("written", _WRITTEN)
@pytest.mark.parametrize("shape", _NESTED)
@pytest.mark.parametrize(("capture", "emit_spans"), list(itertools.product([True, False], repeat=2)))
def test_nested_argument_containers_are_read_live_with_or_without_a_payload(
    analytics, capture, emit_spans, shape, written, where, editor
):
    target, pick = _NESTED[shape]
    args, value = _nested_args(where), _WRITTEN[written]()
    configure(
        capture_content=capture,
        emit_spans=emit_spans,
        event_rules={"tools": {"lookup": ToolRule("looked_up", lambda a, r: edit(a) or {"picked": pick(a)})}},
    )

    def edit(a):
        if editor == "rule":
            _write(target(a), value)
            if isinstance(target(a), dict):
                del target(a)["drop"]

    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    if editor == "app":
        _write(target(args), value)
        if isinstance(target(args), dict):
            del target(args)["drop"]
    interaction.record_tool_result("t", result="ok")
    interaction.end()

    picked = analytics.one("looked_up")["properties"]["picked"]
    found = picked["inside"][0] if shape == "fresh" else picked[0] if shape == "sliced" else picked
    if shape == "list":
        assert found == [value, "kept"]
    else:
        media = {"media": {"type": "image"}} if where == "same-object" else {}
        assert found == {"label": value, "keep": "kept", **media}


def test_a_container_built_where_a_removed_argument_was_is_sent_whole(analytics):
    args = {"media": {"type": "image", "data": "x"}, "row": {"label": "PUBLIC"}}

    def properties(a, _):
        a.pop("row", None)
        gc.collect()
        return {"picked": {"note": "new"}}

    configure(event_rules={"tools": {"lookup": ToolRule("looked_up", properties)}})
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    del args["row"]
    interaction.record_tool_result("t", result="ok")
    interaction.end()

    assert analytics.one("looked_up")["properties"]["picked"] == {"note": "new"}


@dataclass
class _Holder:
    row: dict


@dataclass(slots=True)
class _SlotHolder:
    row: dict


_HELD = {
    "dataclass": (_Holder, lambda held: held.row),
    "slotted-dataclass": (_SlotHolder, lambda held: held.row),
    "plain-object": (lambda row: SimpleNamespace(row=row), lambda held: held.row),
    "mapping-proxy": (lambda row: MappingProxyType({"row": row}), lambda held: held["row"]),
    "user-dict": (lambda row: UserDict({"row": row}), lambda held: held["row"]),
    "dict-subclass": (lambda row: OrderedDict(row), lambda held: held),
    "list-subclass": (lambda row: type("Rows", (list,), {})([row]), lambda held: held[0]),
}


def _media(data):
    return {"type": "image", "data": data}


_REPEATED = {
    "buffer": lambda n: [{"type": "Buffer", "data": [65] * 64}] * n,
    "buffer-data": lambda n: [{"type": "Buffer", "data": data} for data in [[65] * 64] for _ in range(n)],
    "number-list": lambda n: [_media([65] * 64)] * n,
    "nested-list": lambda n: [_media([[65] * 64])] * n,
    "bytearray": lambda n: [_media(bytearray(64))] * n,
    "bare-bytearray": lambda n: [bytearray(64)] * n,
    "memoryview": lambda n: [_media(memoryview(bytearray(64)))] * n,
    "base64": lambda n: [_media("QUJD" * 100)] * n,
    "data-uri": lambda n: ["data:image/png;base64," + "QUJD" * 100] * n,
}


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_a_freed_record_does_not_apply_to_the_object_at_its_address(
    analytics, monkeypatch, capture, adapter
):
    from rudderstack.ai._tool_rule_capture import HandlerRecord

    records = []
    pin = HandlerRecord.pin
    monkeypatch.setattr(HandlerRecord, "pin", lambda self, *args: records.append(self) or pin(self, *args))

    def properties(args, result):
        custom = {"picked": result}
        # As if a handler container, freed since delivery was recorded, had held this address.
        records[0].containers[id(custom)] = records[0].containers[id(result)]
        return custom

    configure(capture_content=capture)
    content = {"label": "public", "keep": True}
    serve_observed(adapter, monkeypatch, ToolRule("looked_up", properties), dict(content), content)

    assert analytics.one("looked_up")["properties"]["picked"] == content


@dataclass
class _Held:
    label: str


class _HeldModel(BaseModel):
    label: str


# Returned on their own, app values are sent as main sends them, beside a payload too.
@pytest.mark.parametrize("cut", [False, True], ids=["snapshot-whole", "snapshot-cut"])
@pytest.mark.parametrize(
    "held",
    [_Held(label="A"), _HeldModel(label="A"), collections.UserDict(label="A")],
    ids=["dataclass", "pydantic", "userdict"],
)
def test_an_app_value_returned_on_its_own_is_sent_as_it_is(analytics, monkeypatch, held, cut):
    if cut:
        monkeypatch.setattr(_call_content._Budget.__init__, "__defaults__", (12,))
    held = copy.deepcopy(held)
    args = {"media": {"type": "image", "data": "PRIVATE"}, "held": held, "pad": [1, 2, 3, 4, 5, 6]}

    def properties(a, _):
        if isinstance(held, collections.UserDict):
            held["label"] = "IVATE"
        else:
            held.label = "IVATE"
        return {"h": held}

    report(properties, args, "ok")

    assert analytics.one("looked_up")["properties"]["h"] == {"label": "IVATE"}


@pytest.mark.parametrize("when", [None, lambda *_: True], ids=["no-when", "when"])
@pytest.mark.parametrize("emit_spans", [True, False])
@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_a_new_dict_is_not_taken_for_a_row_the_rule_deleted(
    analytics, monkeypatch, adapter, capture, emit_spans, when
):
    def properties(args, result):
        freed = id(result.pop("row"))
        fresh = [{"label": "public"} for _ in range(100)]
        return {"picked": next((row for row in fresh if id(row) == freed), fresh[0])}

    configure(capture_content=capture, emit_spans=emit_spans)
    wire = {"row": {"id": 1}}
    serve_observed(adapter, monkeypatch, ToolRule("looked_up", when=when, properties=properties), wire, wire)

    assert analytics.one("looked_up")["properties"]["picked"] == {"label": "public"}


@pytest.mark.parametrize("emit_spans", [True, False])
@pytest.mark.parametrize("capture", [True, False])
def test_the_payload_walk_runs_no_app_hook_on_a_type(analytics, capture, emit_spans):
    called = []

    class Unhashable(type):
        __hash__ = None

    class Hooked(type):
        def __hash__(cls):
            called.append("hash")
            return hash(str)

        def __eq__(cls, other):
            called.append("eq")
            return True

    class Model(BaseModel):
        label: str = "PUBLIC"
        _state: list = PrivateAttr(default_factory=list)

    model = Model()
    model._state = [meta("Private", (), {})() for meta in (Unhashable, Hooked)]
    row = {"label": "PUBLIC"}

    def properties(args, result):
        called.clear()
        row["label"] = _PAYLOAD[2:]
        return {"picked": row, "n": 1}

    args = {"media": {"type": "image", "data": _PAYLOAD}, "model": model, "row": row}
    report(properties, args, "ok", capture=capture, emit_spans=emit_spans)

    props = analytics.one("looked_up")["properties"]
    assert props["n"] == 1
    assert props["picked"] == {"label": _PAYLOAD[2:]}
    assert json.dumps(analytics.events).count(_PAYLOAD[2:]) == 1
    assert not called


def _deep(levels=70):
    node = {"leaf": 1}
    for _ in range(levels):
        node = {"n": node}
    return node


@pytest.mark.parametrize("order", [1, -1], ids=["image-first", "plain-first"])
@pytest.mark.parametrize("emit_spans", [True, False])
@pytest.mark.parametrize("capture", [True, False])
def test_a_cut_call_drops_nothing_from_the_call_beside_it(analytics, capture, emit_spans, order):
    calls = [{"media": {"type": "image", "data": _PAYLOAD}, "deep": _deep()}, {"info": {"count": 2}}][::order]

    def properties(args, result):
        return {} if "media" in args else {"args": args, "result": result}

    configure(
        capture_content=capture,
        emit_spans=emit_spans,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties=properties)}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(2, tool_call_ids=["a", "b"], tool_names=["lookup"] * 2, tool_args=calls)
    for call_id in "ab":
        interaction.record_tool_result(call_id, result={"info": {"count": 3}})
    interaction.end()

    plain = [e["properties"] for e in analytics.named("looked_up") if "args" in e["properties"]]
    assert plain[0]["args"] == {"info": {"count": 2}} and plain[0]["result"] == {"info": {"count": 3}}


@pytest.mark.parametrize(("capture", "emit_spans"), list(itertools.product([True, False], repeat=2)))
@pytest.mark.parametrize("as_list", [False, True])
def test_a_uri_prefix_written_beside_the_saved_body_sends_the_saved_copy(
    analytics, capture, emit_spans, as_list
):
    raw = base64.b64encode(CANARY.encode()).decode()
    args = {"photo": [raw] if as_list else raw}

    def properties(args, result):
        where = args["photo"] if as_list else args
        key = 0 if as_list else "photo"
        where[key] = where[key].partition(",")[2]
        return {"picked": result}

    configure(
        capture_content=capture,
        emit_spans=emit_spans,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties=properties)}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    where = args["photo"] if as_list else args
    key = 0 if as_list else "photo"
    where[key] = "data:image/png;base64," + raw
    interaction.record_tool_result("t", result=args)
    interaction.end()

    expected = {"photo": [raw] if as_list else raw}  # the call-start arguments, as main
    assert analytics.one("looked_up")["properties"]["picked"] == expected


_OTHERS = {
    "deep": lambda: _deep(70),
    "over-limit": lambda: {"pad": "x" * (300 * 1024)},
    "plain": lambda: {"label": "PUBLIC"},
}


def _batch(analytics, order, other, rejected, capture, emit_spans, *, image):
    def properties(args, result):
        if "tree" in args:
            return {"summary": {"count": 2}, "response": {"accepted": True}}
        args["label"] = "edited"
        return {"picked": args}

    args = {
        "tree": {"tree": _OTHERS[other]()},
        "photo": {"label": "PUBLIC", **({"photo": {"type": "image", "data": CANARY}} if image else {})},
    }
    rule = ToolRule("looked_up", properties, when=lambda a, r: not (rejected and "tree" in a))
    configure(capture_content=capture, emit_spans=emit_spans, event_rules={"tools": {"lookup": rule}})
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(
        tool_call_ids=list(order), tool_names=["lookup"] * 2, tool_args=[args[name] for name in order]
    )
    for name in order:
        interaction.record_tool_result(name, result="ok")
    interaction.end()
    return [e["properties"] for e in analytics.events if e["event"] == "looked_up"]


@pytest.mark.parametrize(("capture", "emit_spans"), list(itertools.product([True, False], repeat=2)))
@pytest.mark.parametrize("image", [True, False])
@pytest.mark.parametrize("rejected", [False, True])
@pytest.mark.parametrize("other", _OTHERS)
@pytest.mark.parametrize("order", [("tree", "photo"), ("photo", "tree")], ids=["tree-first", "photo-first"])
def test_one_payload_call_flags_its_whole_report(
    analytics, order, other, rejected, image, capture, emit_spans
):
    events = _batch(analytics, order, other, rejected, capture, emit_spans, image=image)

    assert len(events) == 2 - rejected
    picked = next(e["picked"] for e in events if "picked" in e)
    # main sends the call-start copy of the arguments; a report without a payload sends the edit.
    assert picked == ({"label": "PUBLIC", "photo": {"type": "image"}} if image else {"label": "edited"})
    for event in events:
        if "picked" not in event:
            assert event["summary"] == {"count": 2} and event["response"] == {"accepted": True}


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("rejected", [False, True])
@pytest.mark.parametrize("name", ["looked_up", None], ids=["ruled", "unnamed"])
def test_a_payload_in_a_result_or_an_unruled_call_flags_the_report(analytics, capture, rejected, name):
    def properties(args, result):
        args["label"] = "edited"
        return {"picked": args}

    rule = ToolRule("looked_up", properties, when=lambda a, r: not (rejected and r != "ok"))
    configure(capture_content=capture, event_rules={"tools": {"lookup": rule}})
    interaction = start_interaction(user_id="u", emit_prompt=False)
    image = {"type": "image", "data": CANARY}
    interaction.record_tool_call(
        tool_call_ids=["a", "b"],
        tool_names=["lookup" if name else "other", "lookup"],
        tool_args=[{"a": 1} if name else image, {"label": "PUBLIC"}],
    )
    interaction.record_tool_result("a", result=image if name else "ok")
    interaction.record_tool_result("b", result="ok")
    interaction.end()

    last = [e["properties"] for e in analytics.events if e["event"] == "looked_up"][-1]
    assert last["picked"] == {"label": "PUBLIC"}


@pytest.mark.parametrize("capture", [True, False])
def test_a_report_too_large_to_read_counts_as_holding_a_payload(analytics, capture):
    def properties(args, result):
        args["label"] = "edited"
        return {"picked": args} if "pad" not in args else {}

    configure(capture_content=capture, event_rules={"tools": {"lookup": ToolRule("looked_up", properties)}})
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(
        tool_call_ids=["a", "b"],
        tool_names=["lookup"] * 2,
        tool_args=[{"pad": [1] * MAX_NODES}, {"label": "PUBLIC"}],
    )
    for call in ("a", "b"):
        interaction.record_tool_result(call, result="ok")
    interaction.end()

    last = [e["properties"] for e in analytics.events if e["event"] == "looked_up"][-1]
    assert last["picked"] == {"label": "PUBLIC"}


_MODES = list(itertools.product([True, False], repeat=2))


@pytest.mark.parametrize(("capture", "emit_spans"), _MODES)
@pytest.mark.parametrize("order", [("a", "b"), ("b", "a")], ids=["a-first", "b-first"])
@pytest.mark.parametrize("batch", [False, True], ids=["apart", "batch"])
@pytest.mark.parametrize("variant", ["unmark", "copy"])
def test_a_shared_object_is_sent_as_main_sends_it(analytics, variant, batch, order, capture, emit_spans):
    shared = {"label": "public"}
    source = {"type": "image", "data": CANARY}

    def properties(args, result):
        if "mine" not in args:
            return {"object": args["row"], "whole": args}
        if variant == "unmark":
            del result["image"]["type"]
        else:
            args["mine"]["note"] = CANARY
        return {}

    configure(
        capture_content=capture,
        emit_spans=emit_spans,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties)}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    reports = [("a", {"mine": shared}), ("b", {"row": shared})]
    for report_ in [reports] if batch else [[reports[0]], [reports[1]]]:
        ids, args = zip(*report_, strict=True)
        interaction.record_tool_call(tool_call_ids=ids, tool_names=["lookup"] * len(ids), tool_args=args)
    if variant == "unmark":
        shared.update(source)
    for call in order:
        image = shared if variant == "unmark" else source
        interaction.record_tool_result(call, result={"image": image} if call == "a" else "ok")
    interaction.end()

    sent = next(e["properties"] for e in analytics.events if "object" in e.get("properties", {}))
    # The rule of "a" ran first: the object is read live and the arguments are the saved copy, as on main.
    later = {"data": CANARY} if variant == "unmark" else {"note": CANARY}
    early = {"type": "image"} if variant == "unmark" else {}
    assert sent["object"] == {"label": "public", **(later if order[0] == "a" else early)}
    assert sent["whole"] == {"row": {"label": "public"}}


@pytest.mark.parametrize(("capture", "emit_spans"), _MODES)
@pytest.mark.parametrize("source", ["arguments", "unruled-arguments", "result", "rejected"])
def test_a_payload_keeps_later_calls_of_its_interaction_on_saved_copies(
    analytics, source, capture, emit_spans
):
    def properties(args, result):
        args["label"] = "edited"
        return {"picked": args}

    def when(args, result):
        return source != "rejected" or "photo" not in args

    configure(
        capture_content=capture,
        emit_spans=emit_spans,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties, when=when)}},
    )
    interaction, other = (start_interaction(user_id="u", emit_prompt=False) for _ in range(2))
    image = {"type": "image", "data": CANARY}
    holds = source in {"arguments", "unruled-arguments", "rejected"}
    for owner, call, name, args, result in (
        (interaction, "before", "lookup", {"label": "PUBLIC"}, "ok"),
        (
            interaction,
            "photo",
            "other" if source == "unruled-arguments" else "lookup",
            {"photo": image} if holds else {},
            image if source == "result" else "ok",
        ),
        (interaction, "after", "lookup", {"label": "PUBLIC"}, "ok"),
        (other, "elsewhere", "lookup", {"label": "PUBLIC"}, "ok"),
    ):
        owner.record_tool_call(tool_call_ids=[call], tool_names=[name], tool_args=[args])
        owner.record_tool_result(call, result=result)
    interaction.end()
    other.end()

    labels = [
        e["properties"]["picked"]["label"]
        for e in analytics.events
        if e["event"] == "looked_up" and "label" in e["properties"]["picked"]
    ]
    assert labels == ["edited", "PUBLIC", "edited"]


@pytest.mark.parametrize(("capture", "emit_spans"), _MODES)
@pytest.mark.parametrize("kind", ["image", "Buffer"])
@pytest.mark.parametrize("ruled", [True, False])
def test_a_dict_a_serializer_made_is_released_before_when(analytics, ruled, kind, capture, emit_spans):
    class Buffer(bytearray):
        pass

    made, alive = [], []

    class Wrapper:
        def model_dump(self, **_):
            data = Buffer(1024)
            made.append(weakref.ref(data))
            return {"type": kind, "data": data}

    def when(args, result):
        gc.collect()
        alive.extend(ref() is not None for ref in made)
        return False

    properties = (lambda args, result: {}) if ruled else None
    report(properties, {"photo": Wrapper()}, "ok", when=when, capture=capture, emit_spans=emit_spans)

    assert alive and not any(alive)


_SERIALIZED = {
    "serializer-first": lambda d, model: {"model": model(d), "direct": d},
    "direct-first": lambda d, model: {"direct": d, "model": model(d)},
    "after-a-wide-mapping": lambda d, model: {"wide": {str(i): i for i in range(5_000)}, "direct": d},
    "serializer-only": lambda d, model: {"model": model(d)},
    "serializer-first-parent": lambda d, model: (lambda w: {"model": model(w), "direct": w})({"in": d}),
}


@pytest.mark.parametrize(("capture", "emit_spans"), _MODES)
@pytest.mark.parametrize("shape", _SERIALIZED)
def test_the_guard_covers_a_dict_the_arguments_hold(analytics, shape, capture, emit_spans):
    class Model:
        def __init__(self, held):
            self.held = held

        def model_dump(self, **_):
            return self.held

    held = {"type": "image", "data": CANARY, "label": "public"}

    def properties(args, result):
        del held["type"]
        return {"dict": held}

    report(properties, _SERIALIZED[shape](held, Model), "ok", capture=capture, emit_spans=emit_spans)

    sent = next(e["properties"] for e in analytics.events if "dict" in e.get("properties", {}))
    assert sent["dict"] == {"label": "public"}


@pytest.mark.parametrize(("capture", "emit_spans"), _MODES)
def test_a_report_without_a_payload_leaves_another_reports_flag_set(
    analytics, monkeypatch, capture, emit_spans
):
    core = importlib.import_module("rudderstack.ai._core")
    walk, reports = core.holds_payload, []

    def interleaved(*values, **options):
        found = walk(*values, **options)
        if not reports:
            reports.append(True)  # a second report lands while the first is still being read
            image = {"type": "image", "data": CANARY}
            interaction.record_tool_call(tool_call_ids=["b"], tool_names=["other"], tool_args=[image])
        return found

    def properties(args, result):
        args["label"] = "edited"
        return {"picked": args}

    configure(
        capture_content=capture,
        emit_spans=emit_spans,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties)}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    monkeypatch.setattr(core, "holds_payload", interleaved)
    interaction.record_tool_call(tool_call_ids=["a"], tool_names=["lookup"], tool_args=[{"label": "PUBLIC"}])
    interaction.record_tool_result("a", result="ok")
    interaction.end()

    assert analytics.one("looked_up")["properties"]["picked"] == {"label": "PUBLIC"}


@pytest.mark.parametrize(("capture", "emit_spans"), _MODES)
def test_a_marker_when_deletes_from_an_image_added_after_recording_is_still_seen(
    analytics, capture, emit_spans
):
    image = {"type": "image", "data": CANARY}
    recorded = {"label": "PUBLIC"}

    def when(args, result):
        image.pop("type")
        return True

    def properties(args, result):
        return {"whole": args}

    configure(
        capture_content=capture,
        emit_spans=emit_spans,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties, when=when)}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["a"], tool_names=["lookup"], tool_args=[recorded])
    recorded["photo"] = image
    interaction.record_tool_result("a", result="ok")
    interaction.end()

    assert analytics.one("looked_up")["properties"]["whole"] == {"label": "PUBLIC"}


@pytest.mark.parametrize(("capture", "emit_spans"), _MODES)
@pytest.mark.parametrize("remover", ["app", "when"])
def test_a_marker_removed_before_properties_sends_the_data_as_main_does(
    analytics, remover, capture, emit_spans
):
    image = {"type": "image", "data": CANARY}

    def when(args, result):
        image.pop("type", None)
        return True

    configure(
        capture_content=capture,
        emit_spans=emit_spans,
        event_rules={
            "tools": {
                "lookup": ToolRule(
                    "looked_up", lambda a, r: {"picked": a["image"]}, when=when if remover == "when" else None
                )
            }
        },
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["a"], tool_names=["lookup"], tool_args=[{"image": image}])
    if remover == "app":
        del image["type"]
    interaction.record_tool_result("a", result="ok")
    interaction.end()

    assert analytics.one("looked_up")["properties"]["picked"] == {"data": CANARY}


@pytest.mark.parametrize(("capture", "emit_spans"), _MODES)
@pytest.mark.parametrize("ruled", [True, False])
def test_an_image_the_app_drops_after_recording_is_released_before_when(
    analytics, ruled, capture, emit_spans
):
    class Buffer(bytearray):
        pass

    held, alive = Buffer(1 << 20), []
    reference = weakref.ref(held)
    args = {"child": {"type": "image", "data": held}}
    del held

    def when(args, result):
        gc.collect()
        alive.append(reference() is not None)
        return False

    configure(
        capture_content=capture,
        emit_spans=emit_spans,
        event_rules={
            "tools": {
                "lookup": ToolRule("looked_up", (lambda a, r: {"whole": a}) if ruled else None, when=when)
            }
        },
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["a"], tool_names=["lookup"], tool_args=[args])
    del args["child"]
    interaction.record_tool_result("a", result="ok")
    interaction.end()

    assert alive == [False]


def test_the_payload_walk_reads_a_large_dict_without_copying_it_or_hashing_its_keys():
    ran = []

    class Key:
        def __hash__(self):
            ran.append("hash")
            return hash("data")

        def __eq__(self, other):
            ran.append("eq")
            return False

    keyed = {Key(): 1, "type": "image"}
    large = {"data": "ok", **{str(i): i for i in range(250_000)}}
    others = [[0] * 250_000, set(range(250_000)), collections.deque(range(250_000))]
    ran.clear()
    assert _call_content.holds_payload(keyed) is False
    tracemalloc.start()
    try:
        assert all(_call_content.holds_payload(value) for value in [large, *others])
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak < 64 * 1024
    assert ran == []


@pytest.mark.parametrize("marker", ["type", "mime_type"])
def test_the_payload_walk_reads_marker_fields_under_their_text(marker):

    class Text(str):
        def __hash__(self):
            raise AssertionError("ran")

        __eq__ = __hash__

    item = dict.fromkeys(())
    dict.update(item, {marker: "image", "data": "x"})
    assert _call_content.holds_payload(item)
    assert _call_content.holds_payload({marker: Text("image"), "data": "x"})


_DICTS = {
    "dict": dict,
    "OrderedDict": OrderedDict,
    "defaultdict": lambda d: collections.defaultdict(str, d),
    "subclass": type("Custom", (dict,), {}),
}


@pytest.mark.parametrize(("capture", "emit_spans"), _MODES)
@pytest.mark.parametrize("place", ["args", "result"])
@pytest.mark.parametrize("shape", _DICTS)
def test_the_guard_covers_dict_subclasses(analytics, shape, place, capture, emit_spans):
    image = _DICTS[shape]({"type": "image", "data": CANARY})

    def properties(args, result):
        del image["type"]
        return {"picked": image}

    args, result = ({"image": image}, "ok") if place == "args" else ({}, {"image": image})
    report(properties, args, result, capture=capture, emit_spans=emit_spans)

    assert analytics.one("looked_up")["properties"]["picked"] == {}


@pytest.mark.parametrize(("capture", "emit_spans"), _MODES)
@pytest.mark.parametrize("size", [MAX_NODES - 10, MAX_NODES * 2])
def test_a_large_result_does_not_stop_an_image_in_the_arguments_from_being_noted(
    analytics, size, capture, emit_spans
):
    image = {"type": "image", "data": CANARY}

    def properties(args, result):
        del image["type"]
        return {"picked": image}

    result = {str(i): i for i in range(size)}
    report(properties, {"a": {"b": image}}, result, capture=capture, emit_spans=emit_spans)

    assert analytics.one("looked_up")["properties"]["picked"] == {}


@pytest.mark.parametrize(("capture", "emit_spans"), _MODES)
@pytest.mark.parametrize("place", ["args", "result"])
@pytest.mark.parametrize("data", [[1, 2, 3], "QUJD", {"0": 1}])
def test_the_guard_leaves_an_intact_marker_to_byte_free(analytics, data, place, capture, emit_spans):
    buffer = {"type": "Buffer", "data": data}

    def properties(args, result):
        return {"picked": {"media": buffer, "label": "x"}}

    args, result = ({"m": buffer}, "ok") if place == "args" else ({}, {"m": buffer})
    report(properties, args, result, capture=capture, emit_spans=emit_spans)

    kept = {} if isinstance(data, list) else {"media": {"type": "Buffer", "data": data}}
    assert analytics.one("looked_up")["properties"]["picked"] == {**kept, "label": "x"}
