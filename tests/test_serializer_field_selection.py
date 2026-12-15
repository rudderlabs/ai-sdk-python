"""Serializer capture preserves native field selection and pending tool content."""

from dataclasses import dataclass

import pytest

from rudderstack.ai import _call_content as content
from rudderstack.ai import configure, start_interaction
from serializer_support import counting_payload as counting_payload


class FailingSerializer:
    def model_dump(self, **kwargs):
        raise ValueError("private")


@pytest.mark.parametrize("spans", [False, True])
def test_capture_off_without_consumers_never_serializes(analytics, spans):
    class Value:
        calls = 0

        def model_dump(self, **kwargs):
            self.calls += 1
            return {"public": True}

    configure(capture_content=False, emit_spans=spans, emit_llm_calls=True)
    value = Value()
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[value])
    interaction.record_tool_result("t", result=value, error=False)
    interaction.record_call(provider="openai", model="m", output_tool_calls=[{"arguments": value}])
    interaction.end()
    assert value.calls == 0


@pytest.mark.parametrize("spans", [False, True])
def test_root_argument_failure_keeps_null_in_call_and_wrapper(analytics, spans):
    from rudderstack.ai._intercept import build_interceptor
    from rudderstack.ai.openai import _chat_input_messages, _record_chat_completion
    from test_emit_spans import attrs

    configure(capture_content=True, emit_spans=spans, emit_llm_calls=True, redact=False)
    response = {
        "model": "m",
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {"id": "t", "function": {"name": "lookup", "arguments": FailingSerializer()}}
                    ]
                }
            }
        ],
    }
    wrapped = build_interceptor(
        provider="openai",
        integration="openai",
        analytics=None,
        on_response=_record_chat_completion("openai"),
        input_messages=_chat_input_messages,
        make_observer=lambda *a: None,
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    with interaction.activate():
        wrapped(lambda **kw: response)(model="m", messages=[])
    interaction.end()
    calls = analytics.one("ai_llm_response_received")["properties"]["output_tool_calls"]
    assert calls[0]["arguments"] is None
    if spans:
        messages = attrs(analytics.one("ai_otel_span"))["gen_ai.output.messages"]
        assert messages[0]["parts"][0]["arguments"] is None


@pytest.mark.parametrize("spans", [False, True])
@pytest.mark.parametrize("field", ["input_messages", "output_text", "output_tool_calls"])
def test_root_call_content_failure_omits_nonnullable_field(spans, field):
    configure(emit_spans=spans)
    values = {"input_messages": None, "output_text": None, "output_tool_calls": None}
    values[field] = FailingSerializer()
    captured = content.capture_call_content(**values, mask=lambda text: text)
    assert captured is None


def test_native_fields_keep_base_selection():
    @dataclass
    class Data:
        public: int
        hidden: bytes

    class Slotted:
        __slots__ = ("__fields_set__", "public")

        def __init__(self):
            self.public = 1
            self.__fields_set__ = ["native"]

    assert content.strip_binary(Data(1, b"private")) == {"public": 1}
    assert content.strip_binary(Slotted()) == {"public": 1, "__fields_set__": ["native"]}


@pytest.mark.parametrize("spans", [False, True])
def test_pending_tool_rule_recaptures_returned_arguments_after_resume(analytics, spans):
    from rudderstack.ai import ToolRule

    Value = counting_payload()

    configure(
        capture_content=True,
        emit_spans=spans,
        redact=False,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties=lambda a, r: {"input": a})}},
    )
    value = Value()
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[value])
    assert interaction.pause() is not None
    assert not analytics.named("looked_up")
    assert value.calls == 1
    interaction.resume()
    assert value.calls == 1
    interaction.end()
    assert analytics.one("looked_up")["properties"]["input"] == {"public": 2}
    assert value.calls == 2
    segments = [e["properties"] for e in analytics.named("ai_response_received")]
    assert [p["tool_call_count"] for p in segments] == [0, 1]


def test_default_model_capture_keeps_base_field_selection():
    from pydantic import BaseModel, Field, PrivateAttr

    class Model(BaseModel):
        public: int = Field(alias="renamed")
        hidden: str = Field(exclude=True)
        optional: str | None = None
        _private: str = PrivateAttr(default="private")

    value = Model(renamed=1, hidden="private")
    assert content.strip_binary(value) == {"public": 1, "optional": None}
