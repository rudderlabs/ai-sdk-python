"""Captured streamed IDs follow serializers while bookkeeping keeps provider IDs."""

import json
from types import ModuleType, SimpleNamespace

import pytest

from rudderstack.ai import ai_interaction, configure
from serializer_support import Hiding

HIDDEN = "HIDDEN_ID_CANARY"


class Counted(Hiding):
    calls = 0

    def model_dump(self, **kwargs):
        self.calls += 1
        if self._shown == "failure":
            raise ValueError("serializer failed")
        return self._shown


def stream_call(provider, stream):
    """Use the public wrappers with the provider's ordinary stream surface."""
    from rudderstack.ai.anthropic import wrap_anthropic
    from rudderstack.ai.bedrock import wrap_bedrock
    from rudderstack.ai.google_genai import wrap_google_genai
    from rudderstack.ai.openai import wrap_openai

    if provider == "litellm":
        from rudderstack.ai.litellm import instrument_litellm

        module = ModuleType("litellm")
        module.completion = module.acompletion = module.responses = module.aresponses = stream
        return instrument_litellm(module).completion(model="m", messages=[], stream=True)
    if provider == "chat":
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=stream)))
        return wrap_openai(client, stream_usage=False).chat.completions.create(
            model="m", messages=[], stream=True
        )
    if provider == "responses":
        return wrap_openai(SimpleNamespace(responses=SimpleNamespace(create=stream))).responses.create(
            model="m", input=[], stream=True
        )
    if provider == "anthropic":
        return wrap_anthropic(SimpleNamespace(messages=SimpleNamespace(create=stream))).messages.create(
            model="m", messages=[], stream=True
        )
    if provider == "bedrock":
        client = SimpleNamespace(converse_stream=lambda **kw: {"stream": stream(**kw)})
        return wrap_bedrock(client).converse_stream(modelId="m", messages=[])["stream"]
    client = SimpleNamespace(models=SimpleNamespace(generate_content_stream=stream))
    return wrap_google_genai(client).models.generate_content_stream(model="m", contents=[])


def chunks_for(provider, view):
    """The holder carrying the ID has its own app serializer."""
    tool = {"id": HIDDEN, "name": "lookup", "args": {}}
    shown_id = {} if view in ("dropped", "failure") else {"id": "visible-id" if view == "replaced" else 42}
    if provider in ("chat", "litellm"):
        native = {"index": 0, "id": HIDDEN, "function": {"name": "lookup", "arguments": "{}"}}
        shown = {**native, **shown_id}
        if not shown_id:
            shown.pop("id")
        holder = Counted({"tool_calls": [shown]}, tool_calls=[native])
        chunks = [
            {"id": "r", "choices": [{"index": 0, "delta": holder}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        ]
    elif provider == "responses":
        native = {"type": "function_call", "call_id": HIDDEN, "name": "lookup", "arguments": "{}"}
        shown = {k: v for k, v in native.items() if k != "call_id"}
        if shown_id:
            shown["call_id"] = shown_id["id"]
        holder = Counted(shown, **native)
        chunks = [{"type": "response.output_item.added", "item": holder}]
    elif provider == "anthropic":
        native = {"type": "tool_use", "id": HIDDEN, "name": "lookup", "input": {}}
        shown = {k: v for k, v in native.items() if k != "id"} | shown_id
        holder = Counted(shown, **native)
        chunks = [
            {"type": "content_block_start", "index": 0, "content_block": holder},
            {"type": "message_stop"},
        ]
    elif provider == "bedrock":
        native = {"toolUse": {"toolUseId": HIDDEN, "name": "lookup"}}
        shown_tool = {"name": "lookup"}
        if shown_id:
            shown_tool["toolUseId"] = shown_id["id"]
        holder = Counted({"toolUse": shown_tool}, **native)
        chunks = [
            {"contentBlockStart": {"contentBlockIndex": 0, "start": holder}},
            {"messageStop": {"stopReason": "tool_use"}},
        ]
    else:
        shown = {k: v for k, v in tool.items() if k != "id"} | shown_id
        holder = Counted({"function_call": shown}, function_call=tool)
        chunks = [{"candidates": [{"content": {"parts": [holder]}, "finish_reason": "STOP"}]}]
    if view == "failure":
        holder._shown = "failure"
    return holder, chunks


@pytest.mark.parametrize("provider", ["chat", "responses", "anthropic", "bedrock", "google", "litellm"])
@pytest.mark.parametrize("view", ["dropped", "replaced", "invalid", "failure"])
@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("outcome", ["success", "error"])
def test_stream_ids_use_serializer_view(analytics, provider, view, capture, outcome):
    configure(capture_content=capture, emit_llm_calls=True, tool_breakdown=True)
    holder, chunks = chunks_for(provider, view)
    error = TimeoutError("stream timed out") if outcome == "timeout" else RuntimeError("stream failed")

    def stream(**kwargs):
        if outcome == "empty":
            return
        yield chunks[0]
        if outcome in ("error", "timeout"):
            raise error
        yield from chunks[1:]

    with ai_interaction(user_id="u") as interaction:
        result = stream_call(provider, stream)
        if outcome in ("error", "timeout"):
            with pytest.raises(type(error)) as caught:
                list(result)
            assert caught.value is error
        elif outcome == "cancelled":
            assert next(result) is chunks[0]
            result.close()
        else:
            assert list(result) == ([] if outcome == "empty" else chunks)
        if outcome != "empty":
            interaction.record_tool_call(tool_call_ids=[HIDDEN], tool_names=["lookup"])
    assert HIDDEN not in json.dumps(analytics.events)
    assert holder.calls == (1 if capture and outcome != "empty" else 0)
    for event in analytics.named("ai_llm_response_received"):
        captured = event["properties"].get("output_tool_calls") or []
        if capture and outcome != "empty":
            assert len(captured) == 1
            assert captured[0].get("id") == ("visible-id" if view == "replaced" else None)
        else:
            assert captured == []
    assert analytics.one("ai_response_received")["properties"].get("tool_call_count", 0) == (
        0 if outcome == "empty" else 1
    )
