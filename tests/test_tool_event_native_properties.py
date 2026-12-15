"""Native binary values never reach declared tool event properties."""

from __future__ import annotations

import json
import tracemalloc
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


def tool_rule(properties, *, when=None):
    configure(
        capture_content=True,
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


@pytest.mark.parametrize("attempt", range(5))
def test_rule_does_not_reuse_freed_serializer_identity(analytics, attempt):
    class Slotted:
        __slots__ = ("value",)

        def model_dump(self):
            return self.value

    original = Slotted()
    original.value = "PRIVATE_CANARY"
    address = id(original)
    args = {"child": original}
    del original
    reused = []

    def properties(args, result):
        del args["child"]
        candidates = [Slotted() for _ in range(256)]
        replacement = next((candidate for candidate in candidates if id(candidate) == address), candidates[0])
        reused.append(id(replacement) == address)
        replacement.value = "PUBLIC"
        return {"output": replacement}

    interaction = tool_rule(properties)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    interaction.record_tool_result("t", result="ok")
    interaction.end()
    if reused == [False]:
        pytest.skip("allocator did not reuse the freed slot")
    assert analytics.one("lookup_done")["properties"]["output"] == "PUBLIC"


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


def test_report_does_not_retain_large_serializer_outputs_before_rule(analytics):
    class Serializer:
        def model_dump(self):
            return shared

    shared = [0] * 50_000
    interaction = tool_rule(lambda args, result: {}, when=lambda args, result: False)
    args = {str(index): Serializer() for index in range(128)}
    tracemalloc.start()
    try:
        interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
        retained, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    interaction.record_tool_result("t", result="ok")
    interaction.end()
    assert retained < 2 * 1024 * 1024
