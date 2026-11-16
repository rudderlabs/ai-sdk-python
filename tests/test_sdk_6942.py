"""SDK-6942 native container parity; keep safe fields, remove bytes before serializers."""

import json
from dataclasses import make_dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from rudderstack.ai import configure, start_interaction
from rudderstack.ai._call_content import strip_binary
from rudderstack.ai._span_otlp import encode_span

CASES = json.loads((Path(__file__).parents[1] / "spec/fixtures/conformance-v0.4.json").read_text())[
    "native_content_cases"
]


def build(v):
    if isinstance(v, list):
        return [build(x) for x in v]
    if not isinstance(v, dict):
        return v
    if "binary" in v:
        raw = b"PRIVATE_BINARY_CANARY"
        return (
            bytearray(raw)
            if v["binary"] == "bytearray"
            else memoryview(raw)
            if v["binary"] != "bytes"
            else raw
        )
    if "entries" in v:
        return {build(k): build(x) for k, x in v["entries"]}
    if "set" in v:
        # Python bytearray is unhashable; native immutable buffers cover set leaves.
        return {bytes(x) if isinstance(x, bytearray) else x for x in map(build, v["set"])}
    if "construct_as" not in v:
        return {k: build(x) for k, x in v.items()}
    fields = build(v["fields"])
    kind = v["construct_as"]["python"]
    if kind in ("dataclass", "frozen_dataclass"):
        cls = make_dataclass("Payload", [(k, object) for k in fields], frozen=kind == "frozen_dataclass")
        result = cls(**fields)
    elif kind.startswith("pydantic"):
        if kind == "pydantic_v1":
            from pydantic.v1 import create_model
        else:
            from pydantic import create_model
        cls = create_model("Payload", **dict.fromkeys(fields, (object, ...)))
        result = cls(**fields)
        if kind == "pydantic_v2":
            # A model serializer must never get the opportunity to turn binary into text.
            cls.model_dump = lambda self: {k: str(x) for k, x in vars(self).items()}
    elif kind in ("slots", "dict_slots"):
        base = type("Base", (), {"__slots__": ("raw",)})
        cls = type(
            "Payload",
            (base,),
            {"__slots__": ("nested", "__dict__") if kind == "dict_slots" else ("keep", "nested")},
        )
        result = cls()
        for k, x in fields.items():
            setattr(result, k, x)
    else:
        cls = SimpleNamespace if kind == "namespace" else type("Payload", (), {})
        result = cls(**fields) if kind == "namespace" else cls()
        if kind != "namespace":
            result.__dict__.update(fields)
    if v.get("cycle"):
        result.nested = result
    return result


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
@pytest.mark.parametrize("emit_spans", [False, True])
def test_native_content_containers(analytics, case, emit_spans):
    configure(emit_spans=emit_spans, emit_llm_calls=True, capture_content=True)
    value = build(case["input"])
    expected = case["expected"]
    assert strip_binary(value) == expected
    i = start_interaction(user_id="u", emit_prompt=False)
    i.record_call(
        provider="openai",
        model="m",
        input_messages=[{"role": "tool", "parts": [{"type": "tool_call_response", "response": value}]}],
        output_tool_calls=[{"name": "lookup", "arguments": value}],
        output_text=value,
    )
    i.end()
    p = analytics.named("ai_llm_response_received")[-1]["properties"]
    assert p["input_messages"][0]["parts"][0]["response"] == expected
    assert p["output_tool_calls"][0]["arguments"] == expected
    assert "output_text" not in p

    def span(content):
        return SimpleNamespace(
            instrumentation_scope=SimpleNamespace(name="test", version=None),
            attributes={"gen_ai.input.messages": content},
            get_span_context=lambda: SimpleNamespace(trace_id=1, span_id=2),
            name="chat",
            kind=SimpleNamespace(value=0),
            start_time=1,
            end_time=2,
            parent=None,
            links=[],
            events=[SimpleNamespace(name="gen_ai.content", timestamp=1, attributes={"content": content})],
            resource=SimpleNamespace(attributes={}),
            status=SimpleNamespace(status_code=SimpleNamespace(value=0), description=None),
        )

    encoded = encode_span(span(value), capture_content=True)
    assert encoded == encode_span(span(expected), capture_content=True)
    assert "PRIVATE_BINARY_CANARY" not in json.dumps([analytics.events, encoded])
