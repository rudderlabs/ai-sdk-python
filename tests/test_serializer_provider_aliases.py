"""Provider report aliases share the request handoff capture through completion."""

import asyncio
import json

import pytest

from rudderstack.ai import configure, start_interaction
from rudderstack.ai._core import _call_details
from rudderstack.ai._intercept import BaseStreamObserver, build_interceptor
from rudderstack.ai.openai import _chat_input_messages, _record_chat_completion


@pytest.mark.parametrize("spans", [False, True], ids=["spans-off", "spans-on"])
@pytest.mark.parametrize("mode", ["sync", "async", "stream", "async-stream"])
@pytest.mark.parametrize("occurrences", [1, 2], ids=["single-request", "repeated-request"])
@pytest.mark.parametrize("mutate", [False, True], ids=["unchanged", "mutated-after-handoff"])
def test_provider_request_response_alias_captured_once(analytics, spans, mode, occurrences, mutate):
    configure(capture_content=True, emit_llm_calls=True, emit_spans=spans, redact=False)

    class Value:
        calls = 0
        text = "handoff"

        def model_dump(self, **kwargs):
            self.calls += 1
            return {"public": self.calls, "text": self.text}

    value = Value()
    response_only = Value()
    response = {
        "id": "r",
        "model": "m",
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        "choices": [
            {
                "message": {
                    "content": "answer",
                    "tool_calls": [
                        {"id": "t", "function": {"name": "lookup", "arguments": value}},
                        {"id": "u", "function": {"name": "lookup", "arguments": response_only}},
                    ],
                }
            }
        ],
    }
    request = {
        "model": "m",
        "messages": [{"role": "tool", "tool_call_id": "t", "content": value}] * occurrences,
        "stream": "stream" in mode,
    }
    memos = []

    def handoff():
        assert value.calls == 1
        assert response_only.calls == 0
        capture = _call_details.get()["content_capture"]
        assert capture.memo[id(value)][0] is value
        memos.append(capture)
        response_only.text = "completion"
        if mutate:
            value.text = "after"

    class Observer(BaseStreamObserver):
        def finish(self, status, exc):
            _record_chat_completion("openai")(self.interaction, response, "m", self.started_ns, request)

    wrapped = build_interceptor(
        provider="openai",
        integration="fixture",
        analytics=None,
        on_response=_record_chat_completion("openai"),
        input_messages=_chat_input_messages,
        make_observer=lambda i, ephemeral, model, *a: Observer(i, ephemeral, model, "openai"),
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    if "async" in mode:

        async def original(**kwargs):
            handoff()
            if request["stream"]:

                async def chunks():
                    assert value.calls == 1
                    assert memos[0].memo
                    yield response

                return chunks()
            return response

        async def invoke():
            with interaction.activate():
                result = await wrapped(original)(**request)
                if request["stream"]:
                    assert [chunk async for chunk in result] == [response]
                else:
                    assert result is response

        asyncio.run(invoke())
    else:

        def original(**kwargs):
            handoff()
            if request["stream"]:

                def chunks():
                    assert value.calls == 1
                    assert memos[0].memo
                    yield response

                return chunks()
            return response

        with interaction.activate():
            result = wrapped(original)(**request)
            if request["stream"]:
                assert list(result) == [response]
            else:
                assert result is response
    interaction.end()
    assert value.calls == response_only.calls == 1
    assert memos[0].memo == {}
    assert memos[0].serialized == set()
    props = analytics.one("ai_llm_response_received")["properties"]
    expected = {"public": 1, "text": "handoff"}
    assert [m["parts"][0]["response"] for m in props["input_messages"]] == [expected] * occurrences
    assert props["output_tool_calls"][0]["arguments"] == expected
    assert props["output_tool_calls"][1]["arguments"] == {"public": 1, "text": "completion"}
    if spans:
        from test_emit_spans import attrs

        span = attrs(analytics.one("ai_otel_span"))
        assert span["gen_ai.input.messages"] == props["input_messages"]
        assert "after" not in json.dumps(span)
    # A later report gets its own pass, even with the same app identity.
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_call(
        provider="openai", model="m", output_tool_calls=[{"name": "lookup", "arguments": value}]
    )
    interaction.end()
    assert value.calls == 2


@pytest.mark.parametrize("spans", [False, True], ids=["spans-off", "spans-on"])
@pytest.mark.parametrize("mode", ["sync", "async", "stream", "async-stream"])
def test_provider_failure_releases_handoff_capture(analytics, spans, mode):
    configure(capture_content=True, emit_llm_calls=True, emit_spans=spans, redact=False)
    memos = []

    class Value:
        calls = 0

        def model_dump(self, **kwargs):
            self.calls += 1
            return {"public": self.calls}

    value = Value()
    failure = ValueError("provider failed")

    def fail():
        capture = _call_details.get()["content_capture"]
        assert capture.memo[id(value)][0] is value
        memos.append(capture)
        raise failure

    wrapped = build_interceptor(
        provider="openai",
        integration="fixture",
        analytics=None,
        on_response=_record_chat_completion("openai"),
        input_messages=_chat_input_messages,
        make_observer=lambda i, ephemeral, model, *a: BaseStreamObserver(i, ephemeral, model, "openai"),
    )
    request = {
        "model": "m",
        "messages": [{"role": "tool", "tool_call_id": "t", "content": value}],
        "stream": "stream" in mode,
    }
    interaction = start_interaction(user_id="u", emit_prompt=False)
    if "async" in mode:

        async def original(**kwargs):
            if request["stream"]:

                async def chunks():
                    fail()
                    yield None

                return chunks()
            return fail()

        async def invoke():
            with interaction.activate():
                result = await wrapped(original)(**request)
                if request["stream"]:
                    async for _ in result:
                        pass

        with pytest.raises(ValueError, match="provider failed") as exc:
            asyncio.run(invoke())
    else:

        def original(**kwargs):
            if request["stream"]:

                def chunks():
                    fail()
                    yield None

                return chunks()
            return fail()

        def invoke():
            with interaction.activate():
                result = wrapped(original)(**request)
                if request["stream"]:
                    list(result)

        with pytest.raises(ValueError, match="provider failed") as exc:
            invoke()
    interaction.end()
    assert exc.value is failure
    assert value.calls == 1
    assert memos[0].memo == {}
    assert memos[0].serialized == set()


@pytest.mark.parametrize("spans", [False, True], ids=["spans-off", "spans-on"])
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("adapter", ["google", "litellm"])
def test_provider_adapter_alias_reuses_handoff_capture(analytics, spans, mode, adapter):
    from rudderstack.ai.google_genai import _interceptor
    from rudderstack.ai.litellm import _wrap

    configure(capture_content=True, emit_llm_calls=True, emit_spans=spans, redact=False)

    class Value:
        calls = 0
        role = "user"
        text = content = "handoff"

        def model_dump(self, **kwargs):
            self.calls += 1
            return {"role": self.role, "text": self.text, "content": self.content}

    value = Value()
    if adapter == "google":
        request = {"model": "m", "contents": [value]}
        response = {
            "candidates": [{"content": {"parts": [value]}}],
            "usage_metadata": {"prompt_token_count": 1, "candidates_token_count": 1},
        }
        wrap = _interceptor(None, "google", stream=False)
    else:
        request = {"model": "m", "messages": [value]}
        response = {
            "choices": [{"message": value}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

        def wrap(original):
            return _wrap(original, None)

    def handoff():
        assert value.calls == 1
        value.text = value.content = "after"
        return response

    interaction = start_interaction(user_id="u", emit_prompt=False)
    if mode == "async":

        async def original(**kwargs):
            return handoff()

        async def invoke():
            with interaction.activate():
                assert await wrap(original)(**request) is response

        asyncio.run(invoke())
    else:

        def original(**kwargs):
            return handoff()

        with interaction.activate():
            assert wrap(original)(**request) is response
    interaction.end()
    assert value.calls == 1
    props = analytics.one("ai_llm_response_received")["properties"]
    assert props["input_messages"][0]["parts"][0]["content"] == "handoff"
    assert props["output_text"] == "handoff"
