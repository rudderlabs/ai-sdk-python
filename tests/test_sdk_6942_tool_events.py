"""SDK-6942: native bytes inside attribute-bearing objects never reach declared tool event properties."""

from __future__ import annotations

import json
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
