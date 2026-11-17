"""Pydantic privacy survives content capture and export through the real analytics client."""

import json
from dataclasses import dataclass
from typing import Any

import pytest

from rudderstack.ai import configure, start_interaction


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize(
    "shape", ["model", "nested", "list", "dict", "tuple", "frozen", "dataclass", "secrets"]
)
def test_pydantic_content_privacy(analytics: Any, emit_spans: bool, version: int, shape: str) -> None:
    if version == 1:
        from pydantic.v1 import BaseModel, Field, SecretBytes, SecretStr
    else:
        from pydantic import BaseModel, Field, SecretBytes, SecretStr

    class Payload(BaseModel):
        public: str = "visible"
        excluded: str = Field(default="EXCLUDED_CANARY", exclude=True)
        password: SecretStr = SecretStr("PASSWORD_CANARY")
        token: SecretBytes = SecretBytes(b"TOKEN_CANARY")
        binary: bytes = b"BINARY_CANARY"

    class Nested(BaseModel):
        child: Payload

    if shape == "frozen":
        if version == 1:
            Payload.__config__.frozen = True
        else:
            Payload.model_config["frozen"] = True
    value: Any = Payload()
    safe: Any = {"public": "visible", "password": "**********", "token": "**********"}
    if shape == "nested":
        value, safe = Nested(child=value), {"child": safe}
    elif shape == "list":
        value, safe = [value], [safe]
    elif shape == "dict":
        value, safe = {"item": value}, {"item": safe}
    elif shape == "tuple":
        value, safe = (value,), [safe]
    elif shape == "dataclass":

        @dataclass
        class Data:
            binary: bytes
            keep: str

        class WithData(BaseModel):
            data: Data

        value, safe = WithData(data=Data(b"BINARY_CANARY", "ok")), {"data": {"keep": "ok"}}
    elif shape == "secrets":
        value, safe = [value.password, {"token": value.token}], ["**********", {"token": "**********"}]
    configure(emit_spans=emit_spans, emit_llm_calls=True, capture_content=True)
    i = start_interaction(user_id="u", emit_prompt=False)
    from test_emit_spans import intercepted

    intercepted(
        lambda **_: {
            "input_messages": [
                {"role": "tool", "parts": [{"type": "tool_call_response", "response": value}]}
            ],
            "output_tool_calls": [{"name": "lookup", "arguments": value}],
        }
    )(model="m")
    i.end()
    events = analytics.events
    serialized = json.dumps(events)
    for canary in ("EXCLUDED_CANARY", "PASSWORD_CANARY", "TOKEN_CANARY", "BINARY_CANARY", "_secret_value"):
        assert canary not in serialized
    p = analytics.one("ai_llm_response_received")["properties"]
    assert p["input_messages"][0]["parts"][0]["response"] == safe
    assert p["output_tool_calls"][0]["arguments"] == safe
    if emit_spans:
        assert analytics.named("ai_otel_span")


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("redact", [False, True])
@pytest.mark.parametrize("shape", ["root", "root_list", "root_dict", "nested_root", "computed"])
def test_pydantic_native_byte_roots(analytics, emit_spans, redact, shape):
    from pydantic import BaseModel, RootModel, computed_field

    from rudderstack.ai import span
    from rudderstack.ai._call_content import strip_binary

    class Computed(BaseModel):
        label: str = "ok"

        @computed_field
        @property
        def blob(self) -> bytes:
            return b"CUSTOMER_BINARY_SECRET"

    class Envelope(BaseModel):
        data: RootModel[bytes]

    values = {
        "root": (RootModel[bytes](b"CUSTOMER_BINARY_SECRET"), None),
        "root_list": (RootModel[list[bytes]]([b"CUSTOMER_BINARY_SECRET"]), []),
        "root_dict": (RootModel[dict[str, bytes]]({"payload": b"CUSTOMER_BINARY_SECRET"}), {}),
        "nested_root": (Envelope(data=RootModel[bytes](b"CUSTOMER_BINARY_SECRET")), {}),
        "computed": (Computed(), {"label": "ok"}),
    }
    value, safe = values[shape]
    configure(emit_spans=emit_spans, emit_llm_calls=True, capture_content=True, redact=redact)
    i = start_interaction(user_id="u", emit_prompt=False)
    i.record_call(
        provider="openai", model="gpt-4o", output_tool_calls=[{"name": "lookup", "arguments": value}]
    )
    i.end()
    if emit_spans:
        with span(name="lookup", operation="execute_tool", attributes={"gen_ai.tool.call.arguments": value}):
            pass
        assert analytics.named("ai_otel_span")
    assert "CUSTOMER_BINARY_SECRET" not in json.dumps(analytics.events)
    assert strip_binary(value) == safe
    call = analytics.one("ai_llm_response_received")["properties"]["output_tool_calls"][0]
    assert call.get("arguments") == safe
