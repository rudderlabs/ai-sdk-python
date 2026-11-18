"""Pydantic privacy survives content capture and export through the real analytics client."""

import json
from base64 import b64encode
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

from rudderstack.ai import configure, start_interaction
from test_emit_spans import attrs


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


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("version", [1, 2])
def test_pydantic_json_encoders_never_encode_native_bytes(analytics, emit_spans, version):
    from rudderstack.ai import span

    encoded = []

    def encode(value):
        encoded.append(value)
        return {"label": value.label, "encoded": value.payload.hex()}

    if version == 1:
        from pydantic.v1 import BaseModel

        class Payload(BaseModel):
            data: SimpleNamespace

            class Config:
                arbitrary_types_allowed = True
                json_encoders: ClassVar = {SimpleNamespace: encode}

    else:
        from pydantic import BaseModel, ConfigDict
        from pydantic.warnings import PydanticDeprecatedSince20

        with pytest.warns(PydanticDeprecatedSince20, match="json_encoders"):

            class Payload(BaseModel):
                model_config = ConfigDict(
                    arbitrary_types_allowed=True, json_encoders={SimpleNamespace: encode}
                )
                data: SimpleNamespace

    binary = b"CUSTOMER_BINARY_CANARY"
    value = Payload(data=SimpleNamespace(label="safe", payload=binary))
    safe = {"data": {"label": "safe"}}
    messages = [
        {"role": "assistant", "parts": [{"type": "tool_call", "name": "lookup", "arguments": value}]},
        {"role": "tool", "parts": [{"type": "tool_call_response", "response": value}]},
    ]
    configure(emit_spans=emit_spans, emit_llm_calls=True, capture_content=True, redact=False)
    i = start_interaction(user_id="u", emit_prompt=False)
    i.record_call(
        provider="openai",
        model="gpt-4o",
        input_messages=messages,
        output_tool_calls=[{"name": "lookup", "arguments": value}],
    )
    i.end()
    if emit_spans:
        with span(name="lookup", operation="execute_tool", attributes={"gen_ai.tool.call.arguments": value}):
            pass
        spans = analytics.named("ai_otel_span")
        assert spans
        assert attrs(spans[-1])["gen_ai.tool.call.arguments"] == safe
    call = analytics.one("ai_llm_response_received")["properties"]
    assert call["input_messages"][0]["parts"][0]["arguments"] == safe
    assert call["input_messages"][1]["parts"][0]["response"] == safe
    assert call["output_tool_calls"][0]["arguments"] == safe
    assert not encoded
    exported = json.dumps(analytics.events)
    for canary in (binary.decode(), binary.hex(), b64encode(binary).decode()):
        assert canary not in exported


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("shape", ["model", "computed"])
@pytest.mark.parametrize("encoding", ["hex", "base64"])
def test_pydantic_app_serializer_text_is_preserved(analytics, emit_spans, shape, encoding):
    from pydantic import BaseModel, computed_field, field_serializer, model_serializer

    from rudderstack.ai import span

    binary = b"CUSTOMER_BINARY_CANARY"

    def encode(value):
        return value.hex() if encoding == "hex" else b64encode(value).decode()

    class Model(BaseModel):
        payload: bytes = binary
        label: str = "safe"

        @model_serializer
        def serialize(self):
            return {"label": self.label, "encoded": encode(self.payload)}

    class Computed(BaseModel):
        label: str = "safe"

        @computed_field
        @property
        def payload(self) -> bytes:
            return binary

        @field_serializer("payload")
        def serialize(self, value):
            return encode(value)

    value = Model() if shape == "model" else Computed()
    safe = {"label": "safe", "encoded" if shape == "model" else "payload": encode(binary)}
    configure(emit_spans=emit_spans, emit_llm_calls=True, capture_content=True, redact=False)
    i = start_interaction(user_id="u", emit_prompt=False)
    i.record_call(
        provider="openai", model="gpt-4o", output_tool_calls=[{"name": "lookup", "arguments": value}]
    )
    i.end()
    if emit_spans:
        with span(name="lookup", operation="execute_tool", attributes={"gen_ai.tool.call.arguments": value}):
            pass
        spans = analytics.named("ai_otel_span")
        assert spans
        assert attrs(spans[-1])["gen_ai.tool.call.arguments"] == safe
    call = analytics.one("ai_llm_response_received")["properties"]
    assert call["output_tool_calls"][0]["arguments"] == safe
