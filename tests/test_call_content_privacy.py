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
