"""Shared tool-rule property fixture: captured values minus the keys a rule deleted."""

import asyncio
import base64
import gc
import json
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest
from pydantic import BaseModel, PrivateAttr

from rudderstack.ai import ToolRule, _call_content, configure, start_interaction
from rudderstack.ai._call_content import MAX_NODES, Projection
from serializer_support import Hiding

FIXTURE = json.loads((Path(__file__).parents[1] / "spec/fixtures/tool-rule-properties-v0.1.json").read_text())
CANARY = "PRIVATE_CANARY"
KNOWN_CASE_IDS = frozenset(
    [
        "A1-delete-nested-key",
        "A2-two-properties-share-a-report",
        "A3-result-is-the-arguments-object",
        "A5-rule-built-object",
        "A7-refilled-list",
        "A8-changed-scalar-and-replaced-child",
        "B1-marker-deleted-map",
        "B1-marker-deleted-list-item",
        "B2-marker-added-data-replaced",
        "B4-list-item-removed",
        "M1-deleted-key-through-handler",
        "M1-deleted-key-through-result",
        "M2-middleware-replaced-object",
        "M4-masked-field-through-handler",
        "M4-masked-field-through-result",
        "M5-dropped-list-item",
        "M6-replaced-list-item",
        "M7-under-dropped-item",
        "M7-under-item-replaced-by-string",
        "M7-under-removed-key",
        "M8-first-item-removed",
        "M9-bytes-first-list",
        "M20-middleware-added-key",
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
        captures = (
            [case["config"]["capture_content"]] if "capture_content" in case["config"] else [True, False]
        )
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
    assert analytics.one("looked_up")["properties"]["items"] == [{"label": "captured", "keep": True}]


def report(properties, args, result=None, *, when=None, **reported):
    """One direct tool report of ``lookup``; the rule's event is ``looked_up``."""
    configure(
        capture_content=True,
        event_rules={"tools": {"lookup": ToolRule("looked_up", when=when, properties=properties)}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args], **reported)
    if result is not None:
        interaction.record_tool_result("t", result=result)
    interaction.end()


class Plain:
    def __init__(self, **fields):
        self.__dict__.update(fields)


class Image(BaseModel):
    mime_type: str
    data: str


@pytest.mark.parametrize("shape", [SimpleNamespace, Plain, Image], ids=["namespace", "plain", "pydantic"])
def test_deleting_a_media_marker_from_a_reported_object_keeps_its_payload_out(analytics, shape):
    def properties(args, result):
        del args["image"].mime_type
        return {"picture": args["image"]}

    report(properties, {"image": shape(mime_type="image/png", data=CANARY)})
    assert CANARY not in json.dumps(analytics.events)
    # A model's attributes aren't read again, so its report-time copy is sent whole.
    expected = {"mime_type": "image/png"} if shape is Image else {}
    assert analytics.one("looked_up")["properties"]["picture"] == expected


def test_a_deleted_attribute_of_a_reported_object_is_not_sent(analytics):
    def properties(args, result):
        del args.user.ssn
        return {"input": args, "person": args.user}

    report(properties, SimpleNamespace(user=Plain(name="Ada", ssn="123-45-6789")))
    properties = analytics.one("looked_up")["properties"]
    assert properties["input"] == {"user": {"name": "Ada"}}
    assert properties["person"] == {"name": "Ada"}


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


def test_a_buffer_whose_marker_the_rule_deletes_stays_stripped(analytics):
    def properties(args, result):
        buffer = args["buffer"]
        del buffer["type"]
        return {"picked": buffer}

    report(properties, {"buffer": {"type": "Buffer", "data": [1, 2, 3]}})
    assert "picked" not in analytics.one("looked_up")["properties"]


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


def test_a_partially_captured_argument_object_is_left_out(analytics, monkeypatch):
    budget = _call_content._Budget
    monkeypatch.setattr(_call_content, "_Budget", lambda values=MAX_NODES: budget(min(values, 16)))
    slot = {"mime_type": "image/png", "data": CANARY, "label": "old", **dict.fromkeys(map(str, range(20)), 0)}

    def properties(args, result):
        args["slot"].clear()
        args["slot"].update(label="new", data=CANARY)
        return {"slot": args["slot"]}

    report(properties, {"slot": slot})
    assert "slot" not in analytics.one("looked_up")["properties"]


@pytest.mark.parametrize("properties", [None, lambda args, result: {}])
def test_argument_pairing_does_not_run_without_properties(analytics, monkeypatch, properties):
    reads = []
    own_state = _call_content._own_state

    def when(args, result):
        monkeypatch.setattr(
            _call_content, "_own_state", lambda value: reads.append(value) or own_state(value)
        )
        return True

    report(properties, {"node": {"key": "value"}}, when=when)
    assert analytics.named("looked_up") and not reads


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


@pytest.mark.parametrize("site", ["root", "nested"])
def test_a_serializer_lookup_that_fails_once_is_read_once(analytics, site):
    class Flaky:
        reads = 0

        @property
        def model_dump(self):
            Flaky.reads += 1
            if Flaky.reads == 1:
                raise ValueError("private getter")
            return lambda **kwargs: {"private": CANARY}

    value = Flaky()
    pick = (lambda args: args) if site == "root" else (lambda args: args["value"])
    report(lambda args, result: {"picked": pick(args)}, value if site == "root" else {"value": value})
    assert Flaky.reads == 1
    assert analytics.one("looked_up")["properties"].get("picked") is None
    assert CANARY not in json.dumps(analytics.events)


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
    assert len(made) == 1 and alive == [False]
    assert len(analytics.named("looked_up")) == 1


def test_a_shared_graph_is_pruned_in_linear_work(monkeypatch):
    child = {"leaf": "x"}
    for _ in range(20):
        child = {"a": child, "b": child}
    args = {"drop": CANARY, "tree": child}
    captured, copies = _call_content.capture_arguments(args, _call_content._Pass(), keep_identities=True)
    visits = []
    own_state = _call_content._own_state
    monkeypatch.setattr(_call_content, "_own_state", lambda value: visits.append(1) or own_state(value))
    del args["drop"]
    custom, _ = _call_content.capture_properties(
        {"input": args, "tree": args["tree"]},
        None,
        False,
        arguments=args,
        captured_arguments=captured,
        argument_copies=copies,
    )
    assert "drop" not in custom["input"] and custom["input"]["tree"]["a"]
    # Each live object pairs once; the pruned copy is the tree main already built, within its budget.
    assert 0 < len(visits) <= MAX_NODES + 100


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
    assert "input" not in analytics.one("looked_up")["properties"]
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
def test_mcp_an_object_past_the_pairing_budget_is_left_out(analytics, monkeypatch, adapter):
    structured = {"items": [{"id": i} for i in range(60_000)]}
    structured["items"][-1]["note"] = CANARY
    delivered = {"items": [{"id": i} for i in range(60_000)]}
    rule = ToolRule("looked_up", properties=lambda a, r: {"late": structured["items"][-1], "count": 1})
    serve_observed(adapter, monkeypatch, rule, structured, delivered)
    properties = analytics.one("looked_up")["properties"]
    assert "late" not in properties and properties["count"] == 1
    assert CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_a_path_does_not_prevent_an_independent_rule_property(analytics, monkeypatch, adapter):
    structured = {"path": Path("example.txt")}
    rule = ToolRule("looked_up", properties=lambda a, r: {"built": {"count": 1}})
    serve_observed(adapter, monkeypatch, rule, structured, {"path": "example.txt"})
    assert analytics.one("looked_up")["properties"].get("built") == {"count": 1}


@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_a_property_that_reaches_a_withheld_object_is_left_out(analytics, monkeypatch, adapter):
    structured = {"items": [{"id": "a"}, {"id": "b", "note": CANARY}], "kept": {"k": 1}}
    delivered = {"items": [{"id": "a"}], "kept": {"k": 1}}

    def properties(args, result):
        dropped = structured["items"][1]
        return {"wrapped": {"inner": [dropped]}, "kept": structured["kept"], "built": {"k": 2}}

    serve_observed(adapter, monkeypatch, ToolRule("looked_up", properties=properties), structured, delivered)
    properties = analytics.one("looked_up")["properties"]
    assert "wrapped" not in properties
    assert properties["kept"] == {"k": 1} and properties["built"] == {"k": 2}
    assert CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_an_object_on_a_paired_and_a_withheld_path_is_paired(analytics, monkeypatch, adapter):
    shared = {"id": "s"}
    structured = {"gone": {"inner": shared, "note": CANARY}, "keep": shared}
    delivered = {"keep": {"id": "s-delivered"}}

    def properties(args, result):
        return {"shared": structured["gone"]["inner"], "gone": structured["gone"]}

    serve_observed(adapter, monkeypatch, ToolRule("looked_up", properties=properties), structured, delivered)
    properties = analytics.one("looked_up")["properties"]
    assert properties["shared"] == {"id": "s-delivered"} and "gone" not in properties
    assert CANARY not in json.dumps(analytics.events)


@pytest.mark.parametrize("field", ["secret", "_private"])
def test_mcp_withholds_a_serializer_nodes_original_fields(analytics, monkeypatch, field):
    dumps, getters = [], []

    class Node(BaseModel):
        secret: dict
        _private: dict = PrivateAttr(default_factory=lambda: {"note": CANARY})

        @property
        def __class__(self):
            getters.append(1)
            return type(self)

        def model_dump(self, **kwargs):
            dumps.append(1)
            return {"public": "ok"}

    secret = {"note": CANARY}
    structured = {"node": Node(secret=secret)}
    secret = getattr(structured["node"], field)
    rule = ToolRule("looked_up", properties=lambda a, r: {"picked": secret, "built": {"count": 1}})
    serve_observed("python_mcp_v2", monkeypatch, rule, structured, {"node": {"public": "ok"}})
    properties = analytics.one("looked_up")["properties"]
    assert "picked" not in properties and properties["built"] == {"count": 1}
    assert not dumps and not getters


def test_mcp_pairing_does_not_read_class_getters():
    reads = []

    class Node:
        @property
        def __class__(self):
            reads.append(1)
            return type(self)

    _call_content.pair_copies(_call_content._Pass(), [({"node": Node()}, {"node": {}})], {})
    assert not reads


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


def test_mcp_pairing_checks_the_budget_before_copying_entries(monkeypatch):
    reads = []
    key = _call_content._key
    monkeypatch.setattr(_call_content, "_key", lambda value: reads.append(value) or key(value))
    handler = dict.fromkeys(range(400_000), 1)
    assert not _call_content.pair_copies(_call_content._Pass(), [(handler, {})], {})
    assert len(reads) <= MAX_NODES


def test_mcp_shared_property_graph_is_scanned_once(analytics, monkeypatch):
    withheld = {"note": CANARY}
    graph = {"withheld": withheld, **{str(index): {} for index in range(3000)}}
    visits = []
    own_state = _call_content._own_state
    monkeypatch.setattr(_call_content, "_own_state", lambda value: visits.append(1) or own_state(value))
    rule = ToolRule("looked_up", properties=lambda a, r: {f"pick{index}": graph for index in range(100)})
    serve_observed("python_mcp_v2", monkeypatch, rule, {"gone": withheld}, {"safe": "ok"})
    assert len(visits) < 4000
    assert "pick0" not in analytics.one("looked_up")["properties"]


@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_a_new_object_at_a_freed_handler_object_s_address_is_sent_as_itself(
    analytics, monkeypatch, adapter
):
    structured = {"items": [{"id": "old", "note": "n"}]}

    def properties(args, result):
        structured["items"].clear()  # frees the paired item unless the pairing holds it
        result["items"].clear()
        return {"fresh": [{"id": "new", "note": str(i)} for i in range(64)]}

    delivered = {"items": [{"id": "old-delivered", "note": "n"}]}
    serve_observed(adapter, monkeypatch, ToolRule("looked_up", properties=properties), structured, delivered)
    fresh = analytics.one("looked_up")["properties"]["fresh"]
    assert fresh == [{"id": "new", "note": str(i)} for i in range(64)]


def test_mcp_an_unobserved_write_sends_the_handler_s_value_without_deleted_keys(analytics, monkeypatch):
    import serializer_capture_mcp as driver

    pytest.importorskip("mcp_types", reason="needs mcp 2.x")
    structured = {"user": {"name": "Ada", "ssn": "123-45-6789", "plan": "handler"}}

    def properties(args, result):
        del result["user"]["ssn"]
        return {"person": result["user"]}

    middleware = driver._middleware(monkeypatch, False, ToolRule("looked_up", properties=properties))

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
    assert analytics.one("looked_up")["properties"]["person"] == {"name": "Ada", "plan": "handler"}


@pytest.mark.parametrize("adapter", MCP_ADAPTERS)
def test_mcp_returning_the_result_mapping_keeps_the_delivered_root(analytics, monkeypatch, adapter):
    rule = ToolRule("looked_up", properties=lambda args, result: result)
    serve_observed(adapter, monkeypatch, rule, {"value": CANARY, "removed": {}}, {"value": "public"})
    props = analytics.one("looked_up")["properties"]
    assert props["value"] == "public" and "removed" not in props


def test_a_live_media_marker_still_strips_a_reported_child(analytics):
    def properties(args, result):
        args["blob"]["mime_type"] = "image/png"
        return {"picture": args["blob"]}

    report(properties, {"blob": {"data": CANARY}})
    assert "data" not in analytics.one("looked_up")["properties"]["picture"]


def test_deletion_budget_exhaustion_omits_only_the_affected_property(analytics):
    def properties(args, result):
        child = args["child"]
        del child["old"]
        child.update(dict.fromkeys(map(str, range(100_001)), "x" * 128))
        return {"child": child, "safe": "yes"}

    report(properties, {"child": {"old": CANARY}})
    props = analytics.one("looked_up")["properties"]
    assert "child" not in props and props["safe"] == "yes"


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


def test_ordered_dict_pairing_does_not_call_instance_methods(analytics):
    reads = []
    args = OrderedDict(value={})
    args.values = lambda: reads.append("values") or OrderedDict.values(args)

    def properties(args, result):
        args.items = lambda: reads.append("items") or OrderedDict.items(args)
        return {"input": args}

    report(properties, args)
    assert not reads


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
