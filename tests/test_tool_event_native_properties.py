"""Native binary values never reach declared tool event properties."""

from __future__ import annotations

import gc
import json
import weakref
from collections import UserDict
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from rudderstack.ai import configure, start_interaction

CANARY = b"PRIVATE_6942"
BINARIES = {"bytes": bytes, "bytearray": bytearray, "memoryview": memoryview}


@dataclass
class Data:
    keep: Any
    raw: Any


class Plain:
    def __init__(self, keep: Any, raw: Any) -> None:
        self.keep, self.raw = keep, raw


class Slots:
    __slots__ = ("keep", "raw")

    def __init__(self, keep: Any, raw: Any) -> None:
        self.keep, self.raw = keep, raw


class InheritedSlots(Slots):
    __slots__ = ("__dict__",)


def pydantic_v2(keep: Any, raw: Any) -> Any:
    from pydantic import create_model

    return create_model("P2", keep=(Any, ...), raw=(Any, ...))(keep=keep, raw=raw)


def pydantic_v1(keep: Any, raw: Any) -> Any:
    v1 = pytest.importorskip("pydantic.v1")
    return v1.create_model("P1", keep=(Any, ...), raw=(Any, ...))(keep=keep, raw=raw)


def cyclic(keep: Any, raw: Any) -> Any:
    value = SimpleNamespace(keep=keep, raw=raw)
    value.self = value
    return value


SHAPES = {
    "dataclass": Data,
    "namespace": SimpleNamespace,
    "dict_object": Plain,
    "slots": Slots,
    "inherited_slots": InheritedSlots,
    "pydantic_v2": pydantic_v2,
    "pydantic_v1": pydantic_v1,
    "cyclic": cyclic,
    # A namespace inside a dataclass inside a list inside a dict.
    "nested": lambda keep, raw: {"outer": [Data(keep=SimpleNamespace(keep=keep, raw=raw), raw=raw)]},
}


def payload(shape: str, binary: str) -> Any:
    return SHAPES[shape](keep="ok", raw=BINARIES[binary](CANARY))


@pytest.mark.parametrize("binary", BINARIES)
@pytest.mark.parametrize("shape", SHAPES)
def test_declared_tool_event_properties(analytics: Any, shape: str, binary: str) -> None:
    configure(
        capture_content=True,
        event_rules={
            "tools": {
                "lookup": {
                    "event": "lookup_done",
                    "properties": lambda args, result: {"args": args, "result": result},
                }
            }
        },
    )
    i = start_interaction(user_id="u", emit_prompt=False)
    i.record_tool_call(tool_call_ids=["t1"], tool_names=["lookup"], tool_args=[payload(shape, binary)])
    i.record_tool_result("t1", error=False, result=payload(shape, binary))
    i.end()
    p = analytics.one("lookup_done")["properties"]
    assert "PRIVATE_6942" not in json.dumps(analytics.events)
    expected = {"outer": [{"keep": {"keep": "ok"}}]} if shape == "nested" else {"keep": "ok"}
    assert p["args"] == p["result"] == expected


def tool_rule(properties, *, when=None, capture_content=True):
    configure(
        capture_content=capture_content,
        event_rules={"tools": {"lookup": {"event": "lookup_done", "properties": properties, "when": when}}},
    )
    return start_interaction(user_id="u", emit_prompt=False)


def test_rule_returns_arguments_after_deletion(analytics):
    def properties(args, result):
        del args["ssn"], args["nested"]["ssn"]
        return {"input": args}

    interaction = tool_rule(properties)
    args = {"ssn": "PRIVATE_CANARY", "nested": {"ssn": "PRIVATE_CANARY", "name": "Ada"}}
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    interaction.record_tool_result("t", result="ok")
    interaction.end()
    assert analytics.one("lookup_done")["properties"]["input"] == {"nested": {"name": "Ada"}}


def test_rule_preserves_report_list_budget(analytics):
    interaction = tool_rule(lambda args, result: {"input": args})
    args = {"burn": {"mime_type": "image/png", "data": [0] * 99_990}, "items": list(range(10))}
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    interaction.record_tool_result("t", result="ok")
    interaction.end()
    assert analytics.one("lookup_done")["properties"]["input"] == {
        "burn": {"mime_type": "image/png"},
        "items": [0, 1, 2, 3],
    }


def test_rule_uses_first_report_media_marker_read(analytics):
    reads = []
    before_when = []

    class ChangingType(dict):
        def get(self, key, default=None):
            if key == "type":
                reads.append(key)
                return "image" if len(reads) == 1 else "ordinary"
            return super().get(key, default)

    def when(args, result):
        before_when.append(len(reads))
        return True

    interaction = tool_rule(lambda args, result: {"input": args}, when=when)
    args = ChangingType(data="CANARY", burn={"mime_type": "image/png", "data": [0] * 100_000})
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    interaction.record_tool_result("t", result="ok")
    interaction.end()
    assert (before_when, analytics.one("lookup_done")["properties"]["input"]) == (
        [1],
        {"burn": {"mime_type": "image/png"}},
    )


def test_rule_captures_unseen_serializer_list_items(analytics):
    class Arguments:
        def model_dump(self):
            return {"items": [{"left": 1}, {"right": 2}]}

    interaction = tool_rule(lambda args, result: {"input": args})
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[Arguments()])
    interaction.record_tool_result("t", result="ok")
    interaction.end()
    assert analytics.one("lookup_done")["properties"]["input"] == {"items": [{"left": 1}, {"right": 2}]}


def test_rule_keeps_public_data_with_stripped_mapping_type(analytics):
    interaction = tool_rule(lambda args, result: {"input": args})
    args = UserDict({"type": b"x", "data": "public"})
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    interaction.record_tool_result("t", result="ok")
    interaction.end()
    assert analytics.one("lookup_done")["properties"]["input"] == {"data": "public"}


@pytest.mark.parametrize("mapping", [UserDict, dict])
@pytest.mark.parametrize("data", [[65, 66, 67], [256]], ids=["buffer", "not-buffer"])
def test_rule_classifies_buffer_with_unreported_marker(analytics, mapping, data):
    def properties(args, result):
        args.update(type="Buffer", data=data)
        return {"input": args}

    interaction = tool_rule(properties)
    interaction.record_tool_call(
        tool_call_ids=["t"], tool_names=["lookup"], tool_args=[mapping(data="public")]
    )
    interaction.record_tool_result("t", result="ok")
    interaction.end()
    props = analytics.one("lookup_done")["properties"]
    if data == [256]:
        assert props["input"] == {"data": data}
    else:
        assert "input" not in props


@pytest.mark.parametrize("late_name", [True, False], ids=["late-name", "serializer"])
def test_rule_keeps_report_cut_argument_keys(analytics, late_name):
    class Arguments(UserDict):
        def model_dump(self):
            return {"burn": {"mime_type": "image/png", "data": [0] * 99_995}, "tail": "HIDDEN"}

    interaction = tool_rule(lambda args, result: args)
    serializer = Arguments()
    args = serializer.model_dump() if late_name else serializer
    interaction.record_tool_call(
        tool_call_ids=["t"], tool_names=[None if late_name else "lookup"], tool_args=[args]
    )
    interaction.record_tool_result("t", result="ok")
    if late_name:
        interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"])
    interaction.end()
    props = analytics.one("lookup_done")["properties"]
    assert props["burn"] == {"mime_type": "image/png"}
    assert "tail" not in props


def test_unnamed_result_serializes_at_report_before_when(analytics):
    calls = []

    class Result:
        value = 1

        def model_dump(self):
            calls.append(("dump", self.value))
            return {"value": self.value}

    def when(args, result):
        calls.append(("when", result.value))
        return True

    interaction = tool_rule(lambda args, result: {"output": result}, when=when)
    result = Result()
    interaction.record_tool_call(tool_call_ids=["t"])
    interaction.record_tool_result("t", result=result, _capture_result=result)
    at_report = calls.copy()
    result.value = 22
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"])
    interaction.end()
    props = analytics.one("lookup_done")["properties"]
    assert (at_report, calls, props["result_size_bytes"], props["output"]) == (
        [("dump", 1)],
        [("dump", 1), ("when", 22), ("dump", 22)],
        11,
        {"value": 22},
    )


def test_argument_capture_precedes_id_conversion_and_rule_lookup(analytics):
    calls = []

    class Arguments:
        value = 1

        def model_dump(self):
            calls.append(("dump", self.value))
            return {"value": self.value}

    class ToolID(str):
        def __str__(self):
            calls.append("id str")
            args.value = 22
            return super().__str__()

    class ToolName(str):
        def __hash__(self):
            calls.append("name hash")
            return super().__hash__()

    args = Arguments()
    interaction = tool_rule(lambda args, result: {"input": args})
    interaction.record_tool_call(
        tool_call_ids=[ToolID("t")], tool_names=[ToolName("lookup")], tool_args=[args]
    )
    assert calls == [("dump", 1), "id str"]
    interaction.record_tool_result("t", result="ok")
    interaction.end()


class TrackedDump:
    def __init__(self):
        self.outputs = []

    def model_dump(self):
        output = UserDict({"name": "public"})
        self.outputs.append(weakref.ref(output))
        return output


@pytest.mark.parametrize("late_name", [False, True], ids=["named", "late-name"])
def test_unmatched_tool_rule_retains_no_guide(analytics, late_name):
    interaction = tool_rule(lambda args, result: {"input": args})
    args, result = TrackedDump(), TrackedDump()
    interaction.record_tool_call(
        tool_call_ids=["t"], tool_names=[None if late_name else "other"], tool_args=[args]
    )
    if late_name:
        assert args.outputs[0]() is not None
        interaction.record_tool_call(tool_call_ids=["t"], tool_names=["other"])
    assert args.outputs and all(ref() is None for ref in args.outputs)
    interaction.record_tool_result("t", result=result, _capture_result=result)
    assert not result.outputs


@pytest.mark.parametrize("finish", ["end", "pause"])
def test_unnamed_tool_call_releases_guides_on_segment_end(analytics, finish):
    interaction = tool_rule(lambda args, result: {"input": args, "output": result})
    args, result = TrackedDump(), TrackedDump()
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=[None], tool_args=[args])
    interaction.record_tool_result("t", result=result, _capture_result=result)
    assert args.outputs[0]() is not None and result.outputs[0]() is not None

    assert getattr(interaction, finish)() is not None
    gc.collect()

    assert [ref() for ref in args.outputs + result.outputs] == [None, None]


def test_fired_tool_rule_releases_guides(analytics):
    interaction = tool_rule(lambda args, result: {"input": args, "output": result})
    args, result, replacement = TrackedDump(), TrackedDump(), TrackedDump()
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    assert args.outputs[0]() is not None
    interaction.record_tool_result("t", result=result, _capture_result=result)
    interaction.record_tool_call(
        tool_call_ids=["t"], tool_names=["lookup"], tool_args=[replacement], _replace_args=True
    )
    assert analytics.one("lookup_done")["properties"]["output"] == {"name": "public"}
    assert result.outputs and replacement.outputs
    assert all(ref() is None for ref in args.outputs + result.outputs + replacement.outputs)


def test_rule_preserves_report_omissions_after_list_reorder(analytics):
    class Label:
        def model_dump(self):
            return "kept label"

    def properties(args, result):
        attachment = args["attachments"][0]
        del attachment["mime_type"]
        attachment["new"] = "not reported"
        args["attachments"].reverse()
        return {"input": args, "attachment": attachment}

    interaction = tool_rule(properties)
    args = {
        "attachments": [{"mime_type": "image/png", "data": "PRIVATE", "name": "photo"}, {"other": 1}, Label()]
    }
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    interaction.record_tool_result("t", result="ok")
    interaction.end()
    props = analytics.one("lookup_done")["properties"]
    assert props["input"] == {"attachments": ["kept label", {"other": 1}, {"name": "photo"}]}
    assert props["attachment"] == {"name": "photo"}


def test_rule_applies_content_policy_to_regenerated_serializer_lists(analytics):
    class Attachments:
        def model_dump(self):
            return {"items": [item.copy() for item in items]}

    def properties(args, result):
        for item in items:
            item["new"] = "fresh"
        items.reverse()
        return {"input": args}

    interaction = tool_rule(properties)
    items = [{"mime_type": "image/png", "data": "PRIVATE", "name": name} for name in ("left", "right")]
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[Attachments()])
    interaction.record_tool_result("t", result="ok")
    interaction.end()
    assert analytics.one("lookup_done")["properties"]["input"] == {
        "items": [{"mime_type": "image/png", "name": name, "new": "fresh"} for name in ("right", "left")]
    }


@pytest.mark.parametrize("shape", ["buffer", "uri", "list"])
def test_rule_preserves_report_redaction(analytics, shape):
    def properties(args, result):
        if shape == "buffer":
            del args["type"]
        elif shape == "list":
            del args["items"][0]["type"]
            args["items"].reverse()
        else:
            args["uri"] = "PRIVATE_PAYLOAD"
        return {"input": args}

    interaction = tool_rule(properties)
    buffer = {"type": "Buffer", "data": [1, 2]}
    args, expected = {
        "buffer": (buffer, None),
        "uri": ({"uri": "data:image/png,PRIVATE_PAYLOAD"}, {"uri": "data:image/png"}),
        "list": ({"items": [buffer, "keep"]}, {"items": ["keep"]}),
    }[shape]
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    interaction.record_tool_result("t", result="ok")
    interaction.end()
    assert analytics.one("lookup_done")["properties"]["input"] == expected


def test_rule_captures_aliased_input_and_output_using_result_report(analytics):
    def properties(args, result):
        assert args is result
        result["name"] = "after"
        return {"input": args, "output": result}

    interaction = tool_rule(properties)
    args = {"name": "before"}
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    args["sum"] = 3
    interaction.record_tool_result("t", result=args)
    interaction.end()
    props = analytics.one("lookup_done")["properties"]
    assert props["input"] == props["output"] == {"name": "after", "sum": 3}


def test_rule_does_not_mutate_result_before_sizing(analytics):
    shared = [0] * 100_000

    class Result:
        def model_dump(self):
            shared.append(0)
            return shared

    interaction = tool_rule(lambda args, result: {"output": result})
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"])
    interaction.record_tool_result("t", result=Result())
    interaction.end()
    assert len(shared) == 100_002
    assert analytics.one("lookup_done")["properties"]["result_size_bytes"] == 200_003


@pytest.mark.parametrize("disabled", [False, True], ids=["post-report-key", "disabled-content"])
def test_rule_skips_ineligible_values_before_serializing(analytics, disabled):
    reads = []

    class Counted:
        def model_dump(self):
            reads.append("dump")
            return [0] * 100_000 if not disabled else "safe"

    def properties(args, result):
        if disabled:
            return {"output_text": args}
        name = args.pop("name")
        args.update(new=Counted(), name=name)
        return {"input": args}

    interaction = tool_rule(properties, capture_content=not disabled)
    args = {"value": Counted()} if disabled else {"name": "Ada"}
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    interaction.record_tool_result("t", result="ok")
    interaction.end()
    props = analytics.one("lookup_done")["properties"]
    if disabled:
        assert "output_text" not in props
        assert reads == ["dump"]
    else:
        assert not reads
        assert props["input"] == {"name": "Ada"}


def test_rule_returns_refilled_result(analytics):
    def properties(args, result):
        result[:] = ["new"]
        return {"output": result}

    interaction = tool_rule(properties)
    result = ["old"]
    interaction.record_tool_call(tool_call_ids=["t"])
    interaction.record_tool_result("t", result=result, _capture_result=result)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"])
    interaction.end()
    assert analytics.one("lookup_done")["properties"]["output"] == ["new"]


@pytest.mark.parametrize("root", ["arguments", "result"])
def test_rule_cannot_restore_reported_media_payload_or_add_keys(analytics, root):
    def properties(args, result):
        value = args if root == "arguments" else result
        del value["media"]["mime_type"]
        value["media"]["name"] = "after"
        value["media"]["new"] = "not reported"
        value["new"] = "not reported"
        return {"value": value}

    interaction = tool_rule(properties)
    value = {"media": {"mime_type": "image/png", "data": "PRIVATE_CANARY", "name": "before"}}
    if root == "arguments":
        interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[value])
        interaction.record_tool_result("t", result="ok")
    else:
        interaction.record_tool_call(tool_call_ids=["t"])
        interaction.record_tool_result("t", result=value, _capture_result=value)
        interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"])
    interaction.end()
    assert analytics.one("lookup_done")["properties"]["value"] == {"media": {"name": "after"}}


def test_rule_keeps_projection_reported_before_tool_name(analytics):
    interaction = tool_rule(lambda args, result: {"output": result})
    interaction.record_tool_call(tool_call_ids=["t"])
    interaction.record_tool_result(
        "t", result={"value": "PRIVATE_CANARY"}, _capture_result={"value": "PUBLIC"}
    )
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"])
    interaction.end()
    assert analytics.one("lookup_done")["properties"]["output"] == {"value": "PUBLIC"}


def test_rule_retries_argument_serializer_lookup(analytics):
    class Serializer:
        @property
        def model_dump(self):
            if not ready:
                raise AttributeError("not ready")
            return lambda: "PUBLIC"

    ready = False

    def properties(args, result):
        nonlocal ready
        ready = True
        return {"input": args}

    interaction = tool_rule(properties)
    interaction.record_tool_call(
        tool_call_ids=["t"], tool_names=["lookup"], tool_args=[{"value": Serializer()}]
    )
    interaction.record_tool_result("t", result="ok")
    interaction.end()
    assert analytics.one("lookup_done")["properties"]["input"] == {"value": "PUBLIC"}
