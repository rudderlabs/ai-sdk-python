"""One capture pass per report: the call event and its span share one serializer run."""

import json
from types import SimpleNamespace
from uuid import UUID

import pytest

from rudderstack.ai import configure, start_interaction

RUNS = []


def nxt():
    RUNS.append(1)
    return f"capture-{len(RUNS)}"


def span_attr(analytics, key, name_filter=None):
    from test_emit_spans import attrs

    out = []
    for e in analytics.events:
        if e["event"] != "ai_otel_span":
            continue
        a = attrs(e)
        if key in a and (name_filter is None or name_filter(a)):
            out.append(a[key])
    return out


def test_wrapper_span_bedrock(analytics):
    from rudderstack.ai.bedrock import wrap_bedrock
    from test_bedrock import FakeBedrock

    class Text(dict):
        def model_dump(self, **kw):
            return {"text": nxt()}

    configure(capture_content=True, emit_llm_calls=True, emit_spans=True, redact=False)
    RUNS.clear()
    i = start_interaction(user_id="u", emit_prompt=False)
    with i.activate():
        wrap_bedrock(FakeBedrock()).converse(
            modelId="m", messages=[{"role": "user", "content": [Text(text="x")]}]
        )
    i.end()
    call = analytics.one("ai_llm_response_received")["properties"]["input_messages"]
    spans = span_attr(analytics, "gen_ai.input.messages")
    assert len(RUNS) == 1 and spans == [call]


def test_langchain_span_and_call(analytics):
    from langchain_core.messages import HumanMessage
    from langchain_core.outputs import Generation, LLMResult

    from rudderstack.ai.langchain import RudderStackCallbackHandler

    class Human(HumanMessage):
        def model_dump(self, **kw):
            return {"type": "human", "content": nxt()}

    class Gen(Generation):
        def model_dump(self, **kw):
            return {"text": nxt()}

    configure(capture_content=True, emit_llm_calls=True, emit_spans=True, redact=False)
    RUNS.clear()
    h = RudderStackCallbackHandler(emit_prompt=False)
    i = start_interaction(user_id="u", emit_prompt=False)
    rid = UUID(int=1)
    with i.activate():
        h.on_chat_model_start(
            {},
            [[Human("x")]],
            run_id=rid,
            parent_run_id=None,
            invocation_params={"model": "m"},
            metadata={"ls_provider": "openai"},
        )
        h.on_llm_end(
            LLMResult(
                generations=[[Gen(text="y")]],
                llm_output={"token_usage": {"prompt_tokens": 2, "completion_tokens": 1}},
            ),
            run_id=rid,
        )
    i.end()
    props = analytics.one("ai_llm_response_received")["properties"]
    span_in = span_attr(analytics, "gen_ai.input.messages")
    span_out = span_attr(analytics, "gen_ai.output.messages")
    assert span_in == [props["input_messages"]]
    assert json.dumps(span_out).count(props["output_text"]) == 1
    assert len(RUNS) == 2  # one input, one output


def test_claude_agent_sdk_span_and_call(analytics):
    import asyncio

    from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock

    from rudderstack.ai.claude_agent_sdk import tracked_messages

    class Block(TextBlock):
        def model_dump(self, **kw):
            return {"type": "text", "text": nxt()}

    configure(capture_content=True, emit_llm_calls=True, emit_spans=True, redact=False)
    RUNS.clear()
    usage = {"input_tokens": 2, "output_tokens": 1}
    msgs = [
        AssistantMessage(
            content=[Block("NATIVE_TEXT")], model="m", message_id="a1", usage=usage, parent_tool_use_id=None
        ),
        ResultMessage(
            subtype="success",
            is_error=False,
            session_id="s",
            result="done",
            usage=usage,
            num_turns=1,
            total_cost_usd=0,
            duration_ms=0,
            duration_api_ms=0,
            model_usage={},
        ),
    ]

    async def gen():
        for m in msgs:
            yield m

    async def main():
        i = start_interaction(user_id="u", emit_prompt=False)
        with i.activate():
            async for _ in tracked_messages(gen()):
                pass
        i.end()

    asyncio.run(main())
    assert "NATIVE_TEXT" not in json.dumps(analytics.events)
    assert len(RUNS) == 1


@pytest.mark.parametrize("spans", [False, True])
async def test_claude_tracked_query_span_and_call(analytics, monkeypatch, spans):
    """Real tracked_query over the SDK's scripted CLI transport, with a counting TextBlock serializer."""
    import claude_agent_sdk

    from test_per_call_content_claude_agent_sdk import assistant, result, run

    def dump(self, **kw):
        return {"type": "text", "text": nxt()}

    monkeypatch.setattr(claude_agent_sdk.TextBlock, "model_dump", dump, raising=False)
    configure(capture_content=True, emit_llm_calls=True, emit_spans=spans, redact=False)
    RUNS.clear()
    await run([assistant("m1", [{"type": "text", "text": "NATIVE_TEXT"}]), result(10, 5)], prompt="hello")
    calls = analytics.named("ai_llm_response_received")
    call = calls[0]["properties"].get("output_text") if calls else None
    spans_out = span_attr(analytics, "gen_ai.output.messages")
    assert "NATIVE_TEXT" not in json.dumps(analytics.events)
    assert len(RUNS) == 1
    if spans:
        assert json.dumps(spans_out).count(call) == 1


@pytest.mark.parametrize("spans", [False, True])
async def test_claude_tool_arguments_use_the_block_serializer(analytics, monkeypatch, spans):
    """A tool_use block serializer hides ``input``: neither the tool span nor the tool event carries it."""
    import claude_agent_sdk

    from rudderstack.ai import ToolRule
    from test_per_call_content_claude_agent_sdk import assistant, result, run, tool_result

    def dump(self, **kw):
        return {"type": "tool_use", "id": self.id, "name": self.name, "input": {"orderId": "visible"}}

    monkeypatch.setattr(claude_agent_sdk.ToolUseBlock, "model_dump", dump, raising=False)
    block = {"type": "tool_use", "id": "tu_1", "name": "lookup_order", "input": {"orderId": "HIDDEN_CANARY"}}
    configure(
        capture_content=True,
        emit_llm_calls=True,
        emit_spans=spans,
        redact=False,
        event_rules={
            "tools": {"lookup_order": ToolRule("looked_up", properties=lambda args, res: {"input": args})}
        },
    )
    await run([assistant("m1", [block]), tool_result("tu_1", "shipped"), result(10, 5)])
    assert "HIDDEN_CANARY" not in json.dumps(analytics.events)
    assert analytics.one("looked_up")["properties"]["input"] == {"orderId": "visible"}
    if spans:
        assert span_attr(analytics, "gen_ai.tool.call.arguments") == [{"orderId": "visible"}]


async def test_agents_span_and_call_event_serialize_separately(analytics):
    """Known limit: the Agents SDK reports the model call (run hooks) and its span (tracing) separately."""
    from rudderstack.ai.openai_agents import RudderStackAgentsTraceProcessor, RudderStackRunHooks, _Tracking

    class Item:
        def model_dump(self, **kw):
            return {"role": "user", "content": nxt()}

    configure(capture_content=True, emit_llm_calls=True, emit_spans=True, redact=False)
    RUNS.clear()
    item = Item()
    usage = {"input_tokens": 2, "output_tokens": 1}
    processor = RudderStackAgentsTraceProcessor()
    i = start_interaction(user_id="u", emit_prompt=False)
    hooks = RudderStackRunHooks(i)
    ctx, agent = SimpleNamespace(), SimpleNamespace(name="a", model="m")
    with i.activate():
        tracking = _Tracking("private", None, {})
        tracking.enter()
        sdk = SimpleNamespace(
            span_id="g1",
            parent_id=None,
            trace_id="t",
            started_at=None,
            ended_at=None,
            error=None,
            span_data=SimpleNamespace(
                type="generation",
                name="gen",
                model="m",
                input=[item],
                output=[{"id": "r", "model": "m", "usage": usage}],
                usage=usage,
            ),
        )
        processor.on_span_start(sdk)
        await hooks.on_llm_start(ctx, agent, None, [item])
        await hooks.on_llm_end(ctx, agent, SimpleNamespace(output=[], usage=None, response_id="r"))
        processor.on_span_end(sdk)
        tracking.exit()
        tracking.finish(SimpleNamespace(final_output="done", interruptions=[]))
        processor.on_trace_end(SimpleNamespace(trace_id="t"))
    i.end()
    assert len(RUNS) == 2
