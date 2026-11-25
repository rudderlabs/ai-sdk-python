"""Held tool arguments, capture-off gates and failed-stream content under app serializers."""

import gc
import json
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import UUID

import pytest

from rudderstack.ai import ToolRule, configure, start_interaction

HIDDEN, VISIBLE = "HIDDEN_CANARY", "visible"


class Order:
    def total(self):
        return 6


def build_args():
    return {"order": Order(), "at": datetime(2026, 11, 18, tzinfo=UTC), "raw": b"abc"}


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("path", ["result", "end", "pause"])
def test_pending_tool_arguments_stay_the_apps_objects_for_rules(analytics, capture, path):
    seen = []

    def properties(args, result):
        order = args["order"]
        seen.append((isinstance(order, Order), isinstance(args["at"], datetime), args["raw"]))
        return {"total": order.total() if isinstance(order, Order) else None}

    configure(
        capture_content=capture,
        redact=False,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties=properties)}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[build_args()])
    gc.collect()  # nothing but the interaction holds the arguments now
    if path == "pause":
        interaction.pause()
        interaction.resume()
    if path != "end":
        interaction.record_tool_result("t", result={"ok": 1})
    interaction.end()
    assert seen == [(True, True, b"abc")]
    assert analytics.one("looked_up")["properties"]["total"] == 6


class CountingMessage:
    """A ToolMessage-like object: its serializer counts runs."""

    runs = 0

    def __init__(self, content):
        self.content, self.status = content, "success"

    def model_dump(self, **kwargs):
        type(self).runs += 1
        return {"content": VISIBLE}


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("adapter", ["langchain", "agents", "claude"])
def test_capture_off_spans_on_runs_no_serializer_for_unused_tool_output(analytics, adapter, capture):
    CountingMessage.runs = 0
    configure(capture_content=capture, emit_llm_calls=True, emit_spans=True, redact=False)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    output = CountingMessage("private")
    if adapter == "langchain":
        from rudderstack.ai.langchain import RudderStackCallbackHandler

        handler = RudderStackCallbackHandler(emit_prompt=False)
        run = UUID(int=2)
        with interaction.activate():
            handler.on_tool_start({"name": "lookup"}, "q", run_id=run, parent_run_id=None, name="lookup")
            handler.on_tool_end(output, run_id=run)
    elif adapter == "agents":
        from rudderstack.ai.openai_agents import RudderStackAgentsTraceProcessor, _Tracking

        processor = RudderStackAgentsTraceProcessor()
        with interaction.activate():
            tracking = _Tracking("private", None, {})
            tracking.enter()
            sdk = SimpleNamespace(
                span_id="f1",
                parent_id=None,
                trace_id="t",
                started_at=None,
                ended_at=None,
                error=None,
                span_data=SimpleNamespace(type="function", name="lookup", input="q", output=output),
            )
            processor.on_span_start(sdk)
            processor.on_span_end(sdk)
            tracking.exit()
            tracking.finish(SimpleNamespace(final_output="done", interruptions=[]))
            processor.on_trace_end(SimpleNamespace(trace_id="t"))
    else:
        from claude_agent_sdk import ToolResultBlock, ToolUseBlock

        from rudderstack.ai._claude_spans import ClaudeIntegrationSpans

        spans = ClaudeIntegrationSpans()
        block = ToolResultBlock(tool_use_id="tu", content=output)
        user = SimpleNamespace(
            type="user", parent_tool_use_id=None, tool_use_result=None, content=[block], message=None
        )
        use = SimpleNamespace(
            type="assistant",
            parent_tool_use_id=None,
            message=None,
            message_id="a1",
            id="a1",
            model="m",
            usage=None,
            content=[ToolUseBlock(id="tu", name="lookup", input={})],
        )
        spans.start(interaction)
        spans.observe(interaction, use)
        spans.observe(interaction, user)
    interaction.end()
    if capture:  # control: the adapter does read the output when the span captures content
        assert CountingMessage.runs >= 1
        return
    assert CountingMessage.runs == 0
    assert "private" not in json.dumps(analytics.events)


@pytest.mark.parametrize("spans", [False, True])
@pytest.mark.parametrize("failed", [False, True])
def test_agents_model_span_output_is_read_when_the_span_ends(analytics, spans, failed):
    """A nested model span's output is captured at its end; a later change to the app's object stays out."""
    from rudderstack.ai.openai_agents import RudderStackAgentsTraceProcessor, _Tracking

    configure(capture_content=True, emit_llm_calls=True, emit_spans=spans, redact=False)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    processor = RudderStackAgentsTraceProcessor()
    usage = {"input_tokens": 2, "output_tokens": 1}
    output = [{"role": "assistant", "content": "SENT"}]

    def span(span_id, parent, data, error=None):
        return SimpleNamespace(
            span_id=span_id,
            parent_id=parent,
            trace_id="t",
            started_at=None,
            ended_at=None,
            error=error,
            span_data=data,
        )

    with interaction.activate():
        tracking = _Tracking("private", None, {})
        tracking.enter()
        tool = span("f1", None, SimpleNamespace(type="function", name="lookup", input="q", output="done"))
        model = span(
            "g1",
            "f1",
            SimpleNamespace(type="generation", name="g", model="m", input=[], output=output, usage=usage),
            error={"message": "boom"} if failed else None,
        )
        processor.on_span_start(tool)
        processor.on_span_start(model)
        processor.on_span_end(model)
        output[0]["content"] = "PRIVATE_ADDED"  # the app's object changes after the span ended
        processor.on_span_end(tool)
        tracking.exit()
        tracking.finish(SimpleNamespace(final_output="done", interruptions=[]))
        processor.on_trace_end(SimpleNamespace(trace_id="t"))
    interaction.end()
    events = json.dumps(analytics.events)
    assert "SENT" in events
    assert "PRIVATE_ADDED" not in events


class Hiding:
    """A block whose app serializer shows VISIBLE where its native fields hold HIDDEN."""

    def __init__(self, shown, **native):
        self.__dict__.update(native)
        self._shown = shown

    def model_dump(self, **kwargs):
        return self._shown


@pytest.mark.parametrize("provider", ["anthropic", "openai_chat", "openai_responses", "bedrock"])
def test_tool_result_parts_go_through_the_app_serializer(analytics, provider):
    from rudderstack.ai import anthropic, bedrock, openai
    from rudderstack.ai._intercept import request_input

    configure(capture_content=True, emit_llm_calls=True, redact=False)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    if provider == "anthropic":
        build = anthropic._input_messages
        part = Hiding(
            {"type": "tool_result", "tool_use_id": "t", "content": VISIBLE},
            type="tool_result",
            tool_use_id="t",
            content=HIDDEN,
        )
        kwargs = {"messages": [{"role": "user", "content": [part]}]}
    elif provider == "openai_chat":
        build = openai._chat_input_messages
        part = Hiding(
            {"role": "tool", "tool_call_id": "t", "content": VISIBLE},
            role="tool",
            tool_call_id="t",
            content=HIDDEN,
        )
        kwargs = {"messages": [part]}
    elif provider == "openai_responses":
        build = openai._responses_input_messages
        part = Hiding(
            {"type": "function_call_output", "call_id": "t", "output": VISIBLE},
            type="function_call_output",
            call_id="t",
            output=HIDDEN,
        )
        kwargs = {"input": [part]}
    else:
        build = bedrock._input_messages
        part = Hiding(
            {"toolUseId": "t", "content": [{"text": VISIBLE}]}, toolUseId="t", content=[{"text": HIDDEN}]
        )
        kwargs = {"messages": [{"role": "user", "content": [{"toolResult": part}]}]}
    captured = request_input(interaction, build, kwargs)
    interaction.record_call(provider="p", model="m", input_tokens=1, output_tokens=1, input_messages=captured)
    interaction.end()
    events = json.dumps(analytics.events)
    assert HIDDEN not in events
    assert VISIBLE in events


def test_failed_responses_stream_tool_call_item_goes_through_the_app_serializer(analytics):
    from rudderstack.ai import openai

    configure(capture_content=True, emit_llm_calls=True, emit_spans=True, redact=False)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    observer = openai._ResponsesStreamObserver(interaction, False, "gpt-4o", "openai", {})
    observer.started_ns = 1
    item = Hiding(
        {"type": "function_call", "call_id": "c", "name": "lookup", "arguments": json.dumps({"q": VISIBLE})},
        type="function_call",
        call_id="c",
        name="lookup",
        arguments=json.dumps({"secret": HIDDEN}),
    )
    observer.on_chunk({"type": "response.output_item.added", "item": item})
    observer.on_chunk({"type": "response.output_item.done", "item": item})
    observer.finish("error", RuntimeError("stream broke"))
    interaction.end()
    events = json.dumps(analytics.events)
    assert HIDDEN not in events
    assert VISIBLE in events


def streamed_tool_chunks(provider):
    shown_args = json.dumps({"q": VISIBLE})
    hidden_args = json.dumps({"secret": HIDDEN})
    if provider == "anthropic":
        block = Hiding(
            {"type": "tool_use", "id": "c", "name": "lookup", "input": {}},
            type="tool_use",
            id="c",
            name="lookup",
            input={},
        )
        delta = Hiding(
            {"type": "input_json_delta", "partial_json": shown_args},
            type="input_json_delta",
            partial_json=hidden_args,
        )
        return [
            {"type": "content_block_start", "index": 0, "content_block": block},
            {"type": "content_block_delta", "index": 0, "delta": delta},
        ]
    if provider in ("openai_chat", "litellm"):
        call = Hiding(
            {"index": 0, "id": "c", "function": {"name": "lookup", "arguments": shown_args}},
            index=0,
            id="c",
            function={"name": "lookup", "arguments": hidden_args},
        )
        return [{"id": "r", "model": "m", "choices": [{"index": 0, "delta": {"tool_calls": [call]}}]}]
    if provider == "bedrock":
        use = Hiding({"input": shown_args}, input=hidden_args)
        return [
            {
                "contentBlockStart": {
                    "contentBlockIndex": 0,
                    "start": {"toolUse": {"toolUseId": "c", "name": "lookup"}},
                }
            },
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"toolUse": use}}},
        ]
    call = Hiding(
        {"id": "c", "name": "lookup", "args": {"q": VISIBLE}}, id="c", name="lookup", args={"secret": HIDDEN}
    )
    part = Hiding(
        {"function_call": {"id": "c", "name": "lookup", "args": {"q": VISIBLE}}}, function_call=call
    )
    return [{"candidates": [{"content": {"role": "model", "parts": [part]}}]}]


@pytest.mark.parametrize("provider", ["anthropic", "openai_chat", "litellm", "bedrock", "google"])
@pytest.mark.parametrize("rules", [False, True])
def test_streamed_tool_calls_go_through_the_app_serializer(analytics, provider, rules):
    from rudderstack.ai import anthropic, bedrock, google_genai, litellm, openai

    configure(
        capture_content=True,
        emit_llm_calls=True,
        redact=False,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties=lambda a, r: {"input": a})}}
        if rules
        else None,
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    if provider == "anthropic":
        observer = anthropic._MessagesStreamObserver(interaction, False, "claude", "anthropic", {})
    elif provider == "openai_chat":
        observer = openai._ChatStreamObserver(interaction, False, "gpt-4o", "openai", False, {})
    elif provider == "litellm":
        observer = litellm._StreamObserver(interaction, False, "gpt-4o", 1, False, {})
    elif provider == "bedrock":
        observer = bedrock._ConverseStreamObserver(interaction, False, "m")
    else:
        observer = google_genai._GoogleStreamObserver(interaction, False, "gemini", "gcp.gemini")
    observer.started_ns = 1
    for chunk in streamed_tool_chunks(provider):
        observer.on_chunk(chunk)
    observer.finish("error", RuntimeError("stream broke"))
    interaction.end()
    events = json.dumps(analytics.events)
    assert HIDDEN not in events
    assert VISIBLE in events
