"""Framework fixture conformance, context propagation and wrapper joining."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from jsonschema import Draft202012Validator

import rudderstack.ai as ai
from integration_spans_driver import SUPPORTED, deterministic, mapped, run
from test_emit_spans import attrs


def _agents_has_task_and_turn_spans() -> bool:
    # openai-agents 0.14.0 added runner task/workflow and turn spans. Before
    # that release the trace is a container, not a span; generations parent to agents.
    return tuple(map(int, version("openai-agents").split(".")[:2])) >= (0, 14)


@pytest.mark.parametrize("case", SUPPORTED, ids=[s["name"] for s in SUPPORTED])
@pytest.mark.parametrize("capture", [False, True])
async def test_shared_fixture(case: Any, capture: bool) -> None:
    result = await run(case, capture)
    assert mapped(result, case) == case["expected_spans"]
    schema = json.loads((Path(__file__).parents[1] / "spec/ai-otel-span-v0.1.schema.json").read_text())
    validator = Draft202012Validator(schema)
    for event in result["events"]:
        validator.validate(
            {
                "type": "track",
                "event": event["event"],
                "properties": event["properties"],
                "context": event["context"],
                "messageId": event["message_id"],
                "userId": event.get("user_id"),
                "anonymousId": event.get("anonymous_id"),
                "timestamp": event["timestamp"].isoformat(),
            }
        )
        assert attrs(event)["rudderstack.span_source"] == "integration"
    assert ("private" in json.dumps(result["events"], default=str)) is capture


async def test_driver_rejects_swapped_siblings() -> None:
    case = SUPPORTED[0]
    result = await run(case, False)
    assert mapped(result, case, swap=True) != case["expected_spans"]


@pytest.mark.parametrize("case", SUPPORTED, ids=[s["name"] for s in SUPPORTED])
@pytest.mark.parametrize("capture", [False, True])
async def test_spans_off_bytes_match_main(case: Any, capture: bool) -> None:
    baseline = json.loads((Path(__file__).parent / "fixtures/integration-spans-off-main.json").read_text())
    with deterministic():
        actual = await run(case, capture, spans=False)
    assert json.dumps(actual, sort_keys=True) == json.dumps(
        baseline[f"{case['name']}/capture={capture}"], sort_keys=True
    )


def test_agents_generation_inside_langchain_joins_wrapper(analytics: Any) -> None:
    from agents import set_trace_processors, set_tracing_disabled
    from agents.tracing import generation_span, trace
    from langchain_core.runnables import RunnableLambda

    from rudderstack.ai.langchain import RudderStackCallbackHandler
    from rudderstack.ai.openai_agents import register_openai_agents_tracing
    from test_emit_spans import intercepted

    ai.configure(emit_spans=True, emit_llm_calls=True)
    set_tracing_disabled(False)
    processor = register_openai_agents_tracing()
    set_trace_processors([processor])

    def execute(value: Any) -> Any:
        with generation_span(model="m"):
            return intercepted(
                lambda **kw: {"response_id": "response", "input_tokens": 2, "output_tokens": 1}
            )(model="m")

    try:
        with ai.ai_interaction(user_id="u"), trace("nested"):
            RunnableLambda(execute).invoke("hello", config={"callbacks": [RudderStackCallbackHandler()]})
        spans = analytics.named("ai_otel_span")
        models = [e for e in spans if e["properties"]["gen_ai"]["operation_name"] == "chat"]
        assert len(models) == 1
        assert len(spans) == 2
        model = models[0]
        assert attrs(model)["rudderstack.span_source"] == "integration"
        assert attrs(model)["gen_ai.response.id"] == "response"
        assert attrs(model)["gen_ai.usage.input_tokens"] == 2
        assert attrs(model)["gen_ai.usage.output_tokens"] == 1
        assert (
            analytics.one("ai_llm_response_received")["properties"]["span_id"]
            == model["properties"]["span_id"]
        )
    finally:
        processor.shutdown()
        set_trace_processors([])


@pytest.mark.parametrize("capture", [False, True])
def test_agents_response_id_without_sensitive_trace_data(capture: bool, analytics: Any) -> None:
    from agents import set_trace_processors, set_tracing_disabled
    from agents.tracing import response_span, trace

    from rudderstack.ai.openai_agents import register_openai_agents_tracing

    ai.configure(emit_spans=True, capture_content=capture)
    set_tracing_disabled(False)
    processor = register_openai_agents_tracing()
    set_trace_processors([processor])
    try:
        with ai.ai_interaction(user_id="u"), trace("redacted"):
            with response_span() as sdk:
                # The installed Responses model retains only this ID when sensitive tracing is off.
                sdk.span_data._response_id = "resp-redacted"
                assert sdk.span_data.response is None
                assert not hasattr(sdk.span_data, "response_id")
        event = analytics.one("ai_otel_span")
        assert attrs(event)["gen_ai.response.id"] == "resp-redacted"
        assert "gen_ai.input.messages" not in attrs(event)
        assert "gen_ai.output.messages" not in attrs(event)
    finally:
        processor.shutdown()
        set_trace_processors([])


def test_manual_span_in_standalone_chain(analytics: Any) -> None:
    from langchain_core.runnables import RunnableLambda

    from rudderstack.ai.langchain import RudderStackCallbackHandler

    ai.configure(emit_spans=True)

    def execute(value: Any) -> Any:
        with ai.span(name="manual", operation="execute_tool"):
            return value

    assert (
        RunnableLambda(execute).invoke("answer", config={"callbacks": [RudderStackCallbackHandler()]})
        == "answer"
    )
    spans = {e["properties"]["span_name"]: e["properties"] for e in analytics.named("ai_otel_span")}
    manual, root = spans["manual"], spans["execute"]
    assert manual["parent_span_id"] == root["span_id"]
    assert manual["trace_id"] == root["trace_id"]
    assert manual["interaction_id"] == root["interaction_id"]
    assert manual["interaction_id"]


def wrapped_model() -> Any:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from pydantic import PrivateAttr

    from test_emit_spans import intercepted

    class WrappedModel(BaseChatModel):
        _sequence: Any = PrivateAttr(default_factory=lambda: iter(range(1, 10000)))

        @property
        def _llm_type(self) -> str:
            return "fixture"

        def _get_ls_params(self, stop: Any = None, **kwargs: Any) -> Any:
            return {"ls_provider": "openai", "ls_model_name": "m", "ls_model_type": "chat"}

        def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:
            rid = f"response-{next(self._sequence)}"
            response = intercepted(
                lambda **k: {
                    "response_id": rid,
                    "input_tokens": 2,
                    "output_tokens": 1,
                    "output_text": "answer",
                }
            )(model="m", messages=messages)
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="answer", id=rid))],
                llm_output={"id": response["response_id"]},
            )

    return WrappedModel()


@pytest.mark.parametrize("mode", ["batch", "parallel", "async_batch"])
async def test_real_langchain_executors_join_wrappers(mode: str, analytics: Any) -> None:
    from langchain_core.runnables import RunnableLambda, RunnableParallel

    from rudderstack.ai.langchain import RudderStackCallbackHandler

    ai.configure(emit_spans=True, emit_llm_calls=True)
    model = wrapped_model()
    config = {"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}}

    def execute(value: Any) -> Any:
        return model.invoke(value)

    chain = RunnableLambda(execute)
    with ai.ai_interaction(user_id="u"):
        with ai.span(name="outer", operation="invoke_agent"):
            if mode == "batch":
                results = chain.batch(["one", "two"], config=config)
                assert len(results) == 2
            elif mode == "parallel":
                results = RunnableParallel(left=chain, right=chain).invoke("input", config=config)
                assert set(results) == {"left", "right"}
            else:
                results = await chain.abatch(["one", "two"], config=config)
                assert len(results) == 2
    spans = analytics.named("ai_otel_span")
    models = [e for e in spans if e["properties"]["gen_ai"]["operation_name"] == "chat"]
    assert len(models) == 2
    by_id = {e["properties"]["span_id"]: e for e in spans}
    for event in models:
        assert attrs(event)["rudderstack.span_source"] == "integration"
        assert attrs(event)["gen_ai.usage.input_tokens"] == 2
        assert by_id[event["properties"]["parent_span_id"]]["properties"]["span_name"] == "execute"
    assert {e["properties"]["span_id"] for e in analytics.named("ai_llm_response_received")} == {
        e["properties"]["span_id"] for e in models
    }


def test_standalone_langchain_model_owns_wrapped_call(analytics: Any) -> None:
    from rudderstack.ai.langchain import RudderStackCallbackHandler

    ai.configure(emit_spans=True, emit_llm_calls=True)
    assert (
        wrapped_model()
        .invoke("hello", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}})
        .content
        == "answer"
    )
    assert len(analytics.named("ai_otel_span")) == 1
    assert len(analytics.named("ai_response_received")) == 1
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1


@pytest.mark.parametrize(
    "capture_content", [True, {"default": True, "spans": {"messages": True, "tool_calls": False}}]
)
def test_langchain_span_keeps_the_input_its_wrapped_provider_masked(
    capture_content: Any, analytics: Any
) -> None:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    from rudderstack.ai.langchain import RudderStackCallbackHandler
    from test_emit_spans import intercepted

    parts = [
        {"type": "uri", "modality": "image", "uri": "https://example.com/MASKME.png"},
        {"type": "text", "content": "hi"},
    ]

    class ImageModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "fixture"

        def _get_ls_params(self, stop: Any = None, **kwargs: Any) -> Any:
            return {"ls_provider": "openai", "ls_model_name": "m", "ls_model_type": "chat"}

        def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:
            intercepted(
                lambda **k: {
                    "response_id": "r",
                    "output_text": "answer",
                    "input_messages": [{"role": "user", "parts": parts}],
                }
            )(model="m")
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="answer", id="r"))],
                llm_output={"id": "r"},
            )

    seen: list[str] = []
    errors: list[Any] = []

    def redact(text: str) -> str:
        seen.append(text)
        return f"{text}!" if text.startswith("hi") else text.replace("MASKME", "[redacted?]")

    ai.configure(
        emit_spans=True,
        emit_llm_calls=True,
        capture_content=capture_content,
        redact=redact,
        on_error=lambda *args: errors.append(args),
    )
    with ai.ai_interaction(user_id="u", emit_prompt=False):
        ImageModel().invoke("hello", config={"callbacks": [RudderStackCallbackHandler()]})
    sent = [
        {
            "role": "user",
            "parts": [
                {"type": "uri", "modality": "image", "uri": "https://example.com/[redacted?].png"},
                {"type": "text", "content": "hi!"},
            ],
        }
    ]
    assert analytics.one("ai_llm_response_received")["properties"]["input_messages"] == sent
    chat = next(
        e for e in analytics.named("ai_otel_span") if e["properties"]["gen_ai"]["operation_name"] == "chat"
    )
    assert attrs(chat)["gen_ai.input.messages"] == sent
    # The span sends the wrapper's masked messages as set: the hook never sees its own output.
    assert [t for t in seen if "redacted" in t or "hi!" in t] == []
    assert errors == []


@pytest.mark.parametrize("manual", [False, True])
def test_agents_late_parent_and_trace_identity(manual: bool, analytics: Any) -> None:
    import contextlib
    from types import SimpleNamespace

    from rudderstack.ai.openai_agents import RudderStackAgentsTraceProcessor

    ai.configure(emit_spans=True)
    processor = RudderStackAgentsTraceProcessor()

    def sdk(rid: str, parent: str | None) -> Any:
        return SimpleNamespace(
            trace_id="sdk-trace",
            span_id=rid,
            parent_id=parent,
            started_at="2026-01-01T00:00:00+00:00",
            ended_at="2026-01-01T00:00:01+00:00",
            span_data=SimpleNamespace(type="agent", name=rid),
            error=None,
            previous_span=SimpleNamespace(span_id="unrelated"),
        )

    with (
        ai.ai_interaction(user_id="u"),
        ai.span(name="outer", operation="retrieval") if manual else contextlib.nullcontext(),
    ):
        child, parent = sdk("child", "parent"), sdk("parent", None)
        processor.on_span_start(child)
        processor.on_span_end(child)
        processor.on_span_start(parent)
        processor.on_span_end(parent)
        processor.on_trace_end(SimpleNamespace(trace_id="sdk-trace"))
    spans = {e["properties"]["span_name"]: e["properties"] for e in analytics.named("ai_otel_span")}
    child, parent = spans["child"], spans["parent"]
    assert child["parent_span_id"] == parent["span_id"]
    assert child["trace_id"] == parent["trace_id"]
    assert parent.get("parent_span_id") == (spans["outer"]["span_id"] if manual else None)
    assert parent["duration_ms"] == 1000
    assert not processor._integration_spans.spans
    assert len(processor._integration_spans.ids) == 2
    processor.shutdown()
    assert not processor._integration_spans.ids


@pytest.mark.parametrize("delay", ["none", "start", "end", "both"])
async def test_real_agents_generation_joins_wrapper_and_manual_span(delay: str, analytics: Any) -> None:
    from agents import Agent, Model, ModelResponse, set_trace_processors, set_tracing_disabled
    from agents.tracing import generation_span
    from agents.usage import Usage
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    from rudderstack.ai.openai_agents import register_openai_agents_tracing, tracked_run
    from test_emit_spans import intercepted

    class WrappedModel(Model):
        async def get_response(self, *args: Any, **kwargs: Any) -> Any:
            with generation_span(model="m") as sdk:
                with ai.span(name="inside", operation="retrieval"):
                    pass
                intercepted(lambda **k: {"response_id": "response", "input_tokens": 2, "output_tokens": 1})(
                    model="m"
                )
                sdk.span_data.usage = {"input_tokens": 2, "output_tokens": 1}
                return ModelResponse(
                    output=[
                        ResponseOutputMessage(
                            id="msg",
                            role="assistant",
                            status="completed",
                            type="message",
                            content=[
                                ResponseOutputText(
                                    text="answer", type="output_text", annotations=[], logprobs=[]
                                )
                            ],
                        )
                    ],
                    usage=Usage(requests=1, input_tokens=2, output_tokens=1, total_tokens=3),
                    response_id="response",
                )

        async def stream_response(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError
            yield

    ai.configure(emit_spans=True, emit_llm_calls=True)
    set_tracing_disabled(False)
    processor = register_openai_agents_tracing()
    held: list[Any] = []

    class DelayedProcessor:
        def on_trace_start(self, sdk: Any) -> None:
            processor.on_trace_start(sdk)

        def on_trace_end(self, sdk: Any) -> None:
            processor.on_trace_end(sdk)

        def on_span_start(self, sdk: Any) -> None:
            if sdk.span_data.type != "generation" and delay in ("start", "both"):
                held.append(lambda: processor.on_span_start(sdk))
            else:
                processor.on_span_start(sdk)

        def on_span_end(self, sdk: Any) -> None:
            if sdk.span_data.type != "generation" and delay in ("end", "both"):
                held.append(lambda: processor.on_span_end(sdk))
            else:
                processor.on_span_end(sdk)

        def shutdown(self) -> None:
            processor.shutdown()

        def force_flush(self) -> None:
            processor.force_flush()

    set_trace_processors([DelayedProcessor()])
    try:
        result = await tracked_run(
            Agent(name="agent", model=WrappedModel()), "hello", tracking={"user_id": "u"}
        )
        assert result.final_output == "answer"
        for callback in held:
            callback()
        spans = analytics.named("ai_otel_span")
        models = [e for e in spans if e["properties"]["gen_ai"]["operation_name"] == "chat"]
        assert len(models) == 1
        model = models[0]["properties"]
        by_name = {e["properties"]["span_name"]: e["properties"] for e in spans}
        agent = by_name["agent"]
        if _agents_has_task_and_turn_spans():
            assert len(spans) == 5
            workflow, turn = [by_name[name] for name in ("Agent workflow", "turn")]
            assert workflow.get("parent_span_id") is None
            assert agent["parent_span_id"] == workflow["span_id"]
            assert turn["parent_span_id"] == agent["span_id"]
            assert model["parent_span_id"] == turn["span_id"]
        else:
            assert len(spans) == 3
            assert agent.get("parent_span_id") is None
            assert model["parent_span_id"] == agent["span_id"]
        assert all(e["properties"]["status_code"] == "ok" for e in spans)
        manual = next(e["properties"] for e in spans if e["properties"]["span_name"] == "inside")
        assert manual["parent_span_id"] == model["span_id"]
        assert manual["interaction_id"] == model["interaction_id"]
        assert analytics.one("ai_llm_response_received")["properties"]["span_id"] == model["span_id"]
    finally:
        processor.shutdown()
        set_trace_processors([])


@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize("status", ["completed", "failed", "stopped", "missing"])
async def test_claude_background_parent_across_query_turns(owned: bool, status: str, analytics: Any) -> None:
    import contextlib

    from claude_agent_sdk import (
        AssistantMessage,
        ResultMessage,
        SystemMessage,
        ToolResultBlock,
        ToolUseBlock,
        UserMessage,
    )

    from rudderstack.ai.claude_agent_sdk import tracked_messages

    ai.configure(emit_spans=True, capture_content=True)
    result = ResultMessage(
        subtype="success",
        duration_ms=0,
        duration_api_ms=0,
        is_error=False,
        num_turns=1,
        session_id="session",
        usage={},
        result="answer",
        model_usage={},
    )

    async def messages() -> Any:
        yield AssistantMessage(
            content=[ToolUseBlock(id="task", name="Task", input={"subagent_type": "worker"})],
            message_id="main",
            model="main-model",
        )
        yield UserMessage(
            content=[ToolResultBlock(tool_use_id="task", content="background")],
            tool_use_result={"detachedToolCall": True},
        )
        yield result
        yield AssistantMessage(
            content=[], model="worker-model", message_id="later", parent_tool_use_id="task"
        )
        if status != "missing":
            yield SystemMessage(subtype="task_notification", data={"tool_use_id": "task", "status": status})
        yield result

    with contextlib.nullcontext() if owned else ai.ai_interaction(user_id="u"):
        results = 0
        async for observed in tracked_messages(messages(), user_id="u"):
            if isinstance(observed, ResultMessage):
                results += 1
                if results == 1:
                    assert not any(
                        e["properties"]["span_name"] == "worker" for e in analytics.named("ai_otel_span")
                    )
    spans = analytics.named("ai_otel_span")
    worker = next(e["properties"] for e in spans if e["properties"]["span_name"] == "worker")
    later = next(e["properties"] for e in spans if e["properties"]["span_name"] == "chat worker-model")
    assert later["parent_span_id"] == worker["span_id"]
    assert later["trace_id"] == worker["trace_id"]
    assert sum(e["properties"]["span_name"] == "worker" for e in spans) == 1
    assert len(analytics.named("ai_response_received")) == (2 if owned else 1)
    assert worker["status_code"] == later["status_code"] == ("ok" if status == "completed" else "error")
    if status != "completed":
        assert worker["status_message"] == ("cancelled" if status in ("missing", "stopped") else status)


@pytest.mark.parametrize("matching_usage", [False, True])
def test_claude_unstreamed_subagent_answer(matching_usage: bool, analytics: Any) -> None:
    from rudderstack.ai._claude_spans import ClaudeIntegrationSpans

    ai.configure(emit_spans=True)
    with ai.ai_interaction(user_id="u") as interaction:
        observer = ClaudeIntegrationSpans()
        observer.observe(
            interaction,
            {
                "type": "assistant",
                "message": {
                    "id": "main",
                    "model": "m",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "task",
                            "name": "Task",
                            "input": {"subagent_type": "worker"},
                        }
                    ],
                },
            },
        )
        if matching_usage:
            observer.observe(
                interaction,
                {
                    "type": "assistant",
                    "parent_tool_use_id": "task",
                    "message": {
                        "id": "sub",
                        "model": "m",
                        "usage": {"input_tokens": 2, "output_tokens": 1},
                        "content": [],
                    },
                },
            )
        observer.observe(
            interaction,
            {
                "type": "user",
                "message": {"content": [{"type": "tool_result", "tool_use_id": "task", "content": "answer"}]},
                "tool_use_result": {"resolvedModel": "m", "usage": {"input_tokens": 2, "output_tokens": 1}},
            },
        )
        observer.observe(interaction, {"type": "result", "is_error": False})
    spans = analytics.named("ai_otel_span")
    worker = next(e["properties"] for e in spans if e["properties"]["span_name"] == "worker")
    answers = [e for e in spans if e["properties"].get("parent_span_id") == worker["span_id"]]
    assert len(answers) == 1
    assert attrs(answers[0])["gen_ai.usage.input_tokens"] == 2


def test_span_transport_failure_never_raises(analytics: Any) -> None:
    from uuid import uuid4

    from rudderstack.ai.langchain import RudderStackCallbackHandler

    original = analytics.track

    def track(**event: Any) -> Any:
        if event["event"] == "ai_otel_span":
            raise RuntimeError("span transport")
        return original(**event)

    analytics.track = track
    ai.configure(emit_spans=True, on_error=lambda *args: None)
    handler = RudderStackCallbackHandler()
    rid = uuid4()
    with ai.ai_interaction(user_id="u"):
        handler.on_chain_start({}, {}, run_id=rid)
        handler.on_chain_end("answer", run_id=rid)
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "success"


def test_joined_wrapper_content_masked_once(analytics: Any) -> None:
    from agents import set_trace_processors, set_tracing_disabled
    from agents.tracing import generation_span, trace

    from rudderstack.ai.openai_agents import register_openai_agents_tracing
    from test_emit_spans import intercepted

    ai.configure(emit_spans=True, capture_content=True, redact=lambda text: f"masked({text})")
    set_tracing_disabled(False)
    processor = register_openai_agents_tracing()
    set_trace_processors([processor])
    try:
        with ai.ai_interaction(user_id="u"):
            with trace("test"):
                with generation_span(model="m"):
                    intercepted(
                        lambda **kw: {"input_tokens": 2, "output_tokens": 1, "output_text": "answer"}
                    )(model="m")
        model = next(
            e
            for e in analytics.named("ai_otel_span")
            if e["properties"]["gen_ai"]["operation_name"] == "chat"
        )
        content = attrs(model)["gen_ai.output.messages"]
        assert "masked(answer)" in json.dumps(content)
        assert "masked(masked(answer))" not in json.dumps(content)
    finally:
        processor.shutdown()
        set_trace_processors([])


async def test_real_agents_handoff_and_agent_as_tool_tree(analytics: Any) -> None:
    from agents import Agent, set_trace_processors, set_tracing_disabled
    from agents.tracing import generation_span

    from rudderstack.ai.openai_agents import register_openai_agents_tracing, tracked_run
    from test_openai_agents import ScriptedModel, call, message

    class TracedModel(ScriptedModel):
        async def get_response(self, *args: Any, **kwargs: Any) -> Any:
            with generation_span(model="m") as sdk:
                result = await super().get_response(*args, **kwargs)
                sdk.span_data.usage = {"input_tokens": 10, "output_tokens": 4}
                sdk.span_data.output = [{"id": result.response_id, "model": "m"}]
                return result

    worker = Agent(name="worker", model=TracedModel(message("worker-response")))
    request = call("tool-response", "worker_tool", "call-worker")
    request.output[0].arguments = '{"input":"hello"}'
    specialist = Agent(
        name="specialist",
        model=TracedModel(request, message("final-response")),
        tools=[worker.as_tool(tool_name="worker_tool", tool_description="Run worker")],
    )
    triage = Agent(
        name="triage",
        model=TracedModel(call("handoff-response", "transfer_to_specialist", "handoff")),
        handoffs=[specialist],
    )
    ai.configure(emit_spans=True)
    set_tracing_disabled(False)
    processor = register_openai_agents_tracing()
    set_trace_processors([processor])
    try:
        result = await tracked_run(triage, "hello", tracking={"user_id": "u"})
        assert result.final_output == "done"
        spans = analytics.named("ai_otel_span")
        models = [e for e in spans if e["properties"]["gen_ai"]["operation_name"] == "chat"]
        assert len(models) == 4
        by_id = {e["properties"]["span_id"]: e["properties"] for e in spans}
        worker_span = next(e["properties"] for e in spans if e["properties"]["span_name"] == "worker")
        worker_model = next(e for e in models if attrs(e).get("gen_ai.response.id") == "worker-response")
        if _agents_has_task_and_turn_spans():
            workflow = by_id[worker_span["parent_span_id"]]
            assert workflow["span_name"] == "Agent workflow"
            assert by_id[workflow["parent_span_id"]]["span_name"] == "worker_tool"
            turn = by_id[worker_model["properties"]["parent_span_id"]]
            assert turn["span_name"] == "turn"
            assert turn["parent_span_id"] == worker_span["span_id"]
        else:
            assert by_id[worker_span["parent_span_id"]]["span_name"] == "worker_tool"
            assert worker_model["properties"]["parent_span_id"] == worker_span["span_id"]
            assert not any(e["properties"]["span_name"] in ("Agent workflow", "turn") for e in spans)
        assert any(e["properties"]["span_name"] == "handoff" for e in spans)
        assert all(attrs(e)["rudderstack.span_source"] == "integration" for e in spans)
        # Run and turn totals include sub-agents: on those spans they would repeat the calls' tokens.
        with_usage = [e for e in spans if "input_tokens" in e["properties"]["gen_ai"]]
        assert len(with_usage) == len(models)
        assert all(e["properties"]["gen_ai"]["operation_name"] == "chat" for e in with_usage)
    finally:
        processor.shutdown()
        set_trace_processors([])


@pytest.mark.parametrize(
    "nested", [None, "tool", "guardrail", "instructions", "hook run", "hook call", "direct call"]
)
async def test_agents_run_totals_stay_without_model_call_usage(nested: str | None, analytics: Any) -> None:
    from agents import (
        Agent,
        GuardrailFunctionOutput,
        InputGuardrail,
        RunHooks,
        Runner,
        set_trace_processors,
        set_tracing_disabled,
    )
    from agents.tracing import generation_span

    from rudderstack.ai.openai_agents import register_openai_agents_tracing, tracked_run
    from test_openai_agents import ScriptedModel, call, message

    if not _agents_has_task_and_turn_spans():
        pytest.skip("no run span before openai-agents 0.14")

    class TracedModel(ScriptedModel):
        async def get_response(self, *args: Any, **kwargs: Any) -> Any:
            with generation_span(model="m", usage={"input_tokens": 3, "output_tokens": 1}):
                return await super().get_response(*args, **kwargs)

    # A custom model without its own generation span: the run totals are its calls' only usage.
    agent = Agent(name="a", model=ScriptedModel(message("r")))
    worker = Agent(name="worker", model=TracedModel(message("w")))
    if nested == "guardrail":

        async def check(*_: Any) -> Any:
            await Runner.run(worker, "hi")
            return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)

        agent.input_guardrails = [InputGuardrail(guardrail_function=check)]
    if nested == "instructions":

        async def instructions(_context: Any, _agent: Any) -> str:
            return str((await Runner.run(worker, "hi")).final_output)

        agent.instructions = instructions
    if nested == "direct call":

        async def direct(_context: Any, _agent: Any) -> str:
            await TracedModel(message("d")).get_response()
            return "Help"

        agent.instructions = direct

    class Hooks(RunHooks[Any]):
        async def on_llm_start(self, *_: Any) -> None:
            if nested == "hook run":
                await Runner.run(worker, "hi")
            elif nested == "hook call":
                with generation_span(model="m", usage={"input_tokens": 3, "output_tokens": 1}):
                    pass

    if nested == "tool":
        request = call("t", "worker_tool", "call-worker")
        request.output[0].arguments = '{"input":"hello"}'
        tool = worker.as_tool(tool_name="worker_tool", tool_description="Run worker")
        agent = Agent(name="a", model=ScriptedModel(request, message("r")), tools=[tool])
    ai.configure(emit_spans=True)
    set_tracing_disabled(False)
    processor = register_openai_agents_tracing()
    set_trace_processors([processor])
    try:
        await tracked_run(agent, "hi", hooks=Hooks(), tracking={"user_id": "u"})
        spans = [e["properties"] for e in analytics.named("ai_otel_span")]
        [root] = [s for s in spans if s["span_name"] == "Agent workflow" and not s["parent_span_id"]]
        assert root["gen_ai"]["input_tokens"] > 0
    finally:
        processor.shutdown()
        set_trace_processors([])


async def test_a_tracked_run_inside_a_model_keeps_its_totals(analytics: Any) -> None:
    from agents import Agent, set_trace_processors, set_tracing_disabled
    from agents.tracing import generation_span

    from rudderstack.ai.openai_agents import register_openai_agents_tracing, tracked_run
    from test_openai_agents import ScriptedModel, message

    if not _agents_has_task_and_turn_spans():
        pytest.skip("no run span before openai-agents 0.14")

    async def direct(_context: Any, _agent: Any) -> str:
        with generation_span(model="m", usage={"input_tokens": 3, "output_tokens": 1}):
            return "Help"

    inner = Agent(name="inner", instructions=direct, model=ScriptedModel(message("i")))

    class Delegating(ScriptedModel):
        async def get_response(self, *args: Any, **kwargs: Any) -> Any:
            await tracked_run(inner, "hi", tracking={"user_id": "inner"})
            return await super().get_response(*args, **kwargs)

    ai.configure(emit_spans=True)
    set_tracing_disabled(False)
    processor = register_openai_agents_tracing()
    set_trace_processors([processor])
    try:
        await tracked_run(
            Agent(name="outer", model=Delegating(message("o"))), "hi", tracking={"user_id": "u"}
        )
        runs = [
            s
            for e in analytics.named("ai_otel_span")
            if (s := e["properties"])["span_name"] == "Agent workflow"
        ]
        assert [bool(s["gen_ai"].get("input_tokens")) for s in runs] == [True, True]
    finally:
        processor.shutdown()
        set_trace_processors([])


async def test_agents_reused_span_id_never_hangs(analytics: Any) -> None:
    from rudderstack.ai._agents_spans import AgentsIntegrationSpans

    spans = AgentsIntegrationSpans()
    data = SimpleNamespace(type="generation", usage={"input_tokens": 1}, name=None)
    sdk = SimpleNamespace(trace_id="t", span_id="s", parent_id="s", span_data=data, error=None)
    sdk.started_at = sdk.ended_at = None
    ai.configure(emit_spans=True)
    with ai.ai_interaction(user_id="u"):
        spans.start(sdk)
        spans.end(sdk)
    spans.close()
    assert analytics.named("ai_otel_span")


def test_agents_lazy_context_before_start_notification(analytics: Any) -> None:
    from agents import set_trace_processors, set_tracing_disabled
    from agents.tracing import generation_span, trace

    from rudderstack.ai.openai_agents import register_openai_agents_tracing
    from test_emit_spans import intercepted

    ai.configure(emit_spans=True)
    set_tracing_disabled(False)
    processor = register_openai_agents_tracing()
    # Deliberately withhold start notifications; resolution must be synchronous.
    set_trace_processors([])
    try:
        with ai.ai_interaction(user_id="u"):
            with trace("lazy"):
                with generation_span(model="m") as sdk:
                    intercepted(lambda **kw: {"input_tokens": 2, "output_tokens": 1})(model="m")
                processor.on_span_end(sdk)
        assert len(analytics.named("ai_otel_span")) == 1
        assert attrs(analytics.one("ai_otel_span"))["rudderstack.span_source"] == "integration"
    finally:
        processor.shutdown()
        set_trace_processors([])


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("outer", ["manual", "wrapper", "integration"])
def test_agents_root_inherits_active_sdk_span(outer: str, lazy: bool, analytics: Any) -> None:
    from agents import set_trace_processors, set_tracing_disabled
    from agents.tracing import generation_span, trace

    from rudderstack.ai import _span
    from rudderstack.ai.openai_agents import register_openai_agents_tracing
    from test_emit_spans import intercepted

    ai.configure(emit_spans=True)
    set_tracing_disabled(False)
    processor = register_openai_agents_tracing()
    set_trace_processors([] if lazy else [processor])

    def execute() -> dict[str, int]:
        with trace("nested"), generation_span(model="m") as sdk:
            if lazy:
                assert processor._integration_spans.resolve() is not None
        processor.on_span_end(sdk)
        return {"input_tokens": 2, "output_tokens": 1}

    try:
        with ai.ai_interaction(user_id="u") as interaction:
            if outer == "wrapper":
                intercepted(lambda **kw: execute())(model="outer")
            elif outer == "integration":
                parent = _span.begin_integration(interaction, "outer", "invoke_agent")
                with _span.activate(parent):
                    execute()
                _span.finish_integration(parent)
            else:
                with ai.span(name="outer", operation="retrieval"):
                    execute()
        spans = [e["properties"] for e in analytics.named("ai_otel_span")]
        assert len(spans) == 2
        root = next(s for s in spans if s["span_name"] == "generation")
        parent = next(s for s in spans if s is not root)
        assert root["trace_id"] == parent["trace_id"]
        assert root["parent_span_id"] == parent["span_id"]
    finally:
        processor.shutdown()
        set_trace_processors([])


@pytest.mark.parametrize("lazy", [False, True])
def test_agents_root_inherits_active_otel_span(lazy: bool, analytics: Any) -> None:
    pytest.importorskip("opentelemetry.sdk.trace")
    from agents import set_trace_processors, set_tracing_disabled
    from agents.tracing import generation_span, trace
    from opentelemetry.sdk.trace import TracerProvider

    from rudderstack.ai.openai_agents import register_openai_agents_tracing

    ai.configure(emit_spans=True)
    set_tracing_disabled(False)
    processor = register_openai_agents_tracing()
    set_trace_processors([] if lazy else [processor])
    tracer = TracerProvider().get_tracer("app")
    try:
        with ai.ai_interaction(user_id="u"), tracer.start_as_current_span("request") as outer:
            with trace("nested"), generation_span(model="m") as sdk:
                if lazy:
                    assert processor._integration_spans.resolve() is not None
            processor.on_span_end(sdk)
        root = analytics.one("ai_otel_span")["properties"]
        context = outer.get_span_context()
        assert root["trace_id"] == f"{context.trace_id:032x}"
        assert root["parent_span_id"] == f"{context.span_id:016x}"
    finally:
        processor.shutdown()
        set_trace_processors([])


@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("notification", [False, True])
@pytest.mark.parametrize("status", ["completed", "failed", "killed"])
async def test_claude_background_settles_on_terminal_update(
    owned: bool, typed: bool, notification: bool, status: str, analytics: Any
) -> None:
    import contextlib

    import claude_agent_sdk
    from claude_agent_sdk import (
        AssistantMessage,
        ResultMessage,
        SystemMessage,
        TaskStartedMessage,
        ToolResultBlock,
        ToolUseBlock,
        UserMessage,
    )

    # Older SDKs within the supported range deliver task_updated only as a SystemMessage.
    task_updated_message = getattr(claude_agent_sdk, "TaskUpdatedMessage", None)
    if typed and task_updated_message is None:
        pytest.skip("claude-agent-sdk has no TaskUpdatedMessage")

    from rudderstack.ai.claude_agent_sdk import tracked_messages

    ai.configure(emit_spans=True, capture_content=True)

    async def messages() -> Any:
        yield AssistantMessage(
            content=[ToolUseBlock(id="launch", name="Task", input={"subagent_type": "worker"})],
            message_id="main",
            model="main-model",
        )
        data = {"task_id": "background-id", "tool_use_id": "launch"}
        if typed:
            yield TaskStartedMessage(
                subtype="task_started", data=data, **data, description="worker", uuid="uuid", session_id="s"
            )
        else:
            yield SystemMessage(subtype="task_started", data=data)
        yield UserMessage(
            content=[ToolResultBlock(tool_use_id="launch", content="background")],
            tool_use_result={"detachedToolCall": True},
        )
        yield AssistantMessage(
            content=[], model="worker-model", message_id="child", parent_tool_use_id="launch"
        )
        yield ResultMessage(
            subtype="success",
            duration_ms=0,
            duration_api_ms=0,
            is_error=False,
            num_turns=1,
            session_id="s",
            usage={},
            result="answer",
            model_usage={},
        )
        for update_status in ("pending", "running", "paused", status, status):
            data = {"task_id": "background-id", "patch": {"status": update_status}}
            if typed:
                assert task_updated_message is not None
                yield task_updated_message(subtype="task_updated", data=data, **data)
            else:
                yield SystemMessage(subtype="task_updated", data=data)
            worker = [
                e["properties"]
                for e in analytics.named("ai_otel_span")
                if e["properties"]["span_name"] == "worker"
            ]
            assert len(worker) == (1 if update_status == status else 0)
            if worker:
                assert worker[0]["status_code"] == ("ok" if status == "completed" else "error")
                if status != "completed":
                    assert worker[0]["status_message"] == ("cancelled" if status == "killed" else status)
        if notification:
            yield SystemMessage(
                subtype="task_notification", data={"tool_use_id": "launch", "status": "failed"}
            )

    with contextlib.nullcontext() if owned else ai.ai_interaction(user_id="u"):
        async for _ in tracked_messages(messages(), user_id="u"):
            pass
    spans = [e["properties"] for e in analytics.named("ai_otel_span")]
    worker = [s for s in spans if s["span_name"] == "worker"]
    child = [s for s in spans if s["span_name"] == "chat worker-model"]
    assert len(worker) == len(child) == 1
    assert worker[0]["status_code"] == child[0]["status_code"] == ("ok" if status == "completed" else "error")
    assert child[0]["parent_span_id"] == worker[0]["span_id"]


def test_langchain_capture_with_product_calls_disabled(analytics: Any) -> None:
    from rudderstack.ai.langchain import RudderStackCallbackHandler

    ai.configure(emit_spans=True, capture_content=True, emit_llm_calls=False, redact=False)
    wrapped_model().invoke(
        "private", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}}
    )
    event = analytics.one("ai_otel_span")
    assert "private" in json.dumps(attrs(event)["gen_ai.input.messages"])
    assert "answer" in json.dumps(attrs(event)["gen_ai.output.messages"])
    assert not analytics.named("ai_llm_response_received")


def test_claude_typed_server_tool_observation(analytics: Any) -> None:
    from claude_agent_sdk import AssistantMessage, ServerToolUseBlock

    from rudderstack.ai._claude_spans import ClaudeIntegrationSpans

    ai.configure(emit_spans=True)
    with ai.ai_interaction(user_id="u") as interaction:
        observer = ClaudeIntegrationSpans()
        observer.observe(
            interaction,
            AssistantMessage(
                model="m",
                message_id="msg",
                content=[ServerToolUseBlock(id="web", name="web_search", input={"query": "private"})],
            ),
        )
        observer.finish(interaction)
    tool = next(e for e in analytics.named("ai_otel_span") if e["properties"]["span_name"] == "web_search")
    assert tool["properties"]["gen_ai"]["operation_name"] == "execute_tool"
    assert "private" not in json.dumps(tool)


@pytest.mark.parametrize("order", ["start-first", "end-first", "root-first"])
def test_agents_late_ancestors_after_interaction_and_trace_end(order: str, analytics: Any) -> None:
    from types import SimpleNamespace

    from rudderstack.ai.openai_agents import RudderStackAgentsTraceProcessor

    ai.configure(emit_spans=True)
    processor = RudderStackAgentsTraceProcessor()

    def sdk(name: str, parent: str | None) -> Any:
        return SimpleNamespace(
            trace_id="late-trace",
            span_id=name,
            parent_id=parent,
            started_at="2026-01-01T00:00:00+00:00",
            ended_at="2026-01-01T00:00:01+00:00",
            span_data=SimpleNamespace(type="agent", name=name),
            error=None,
        )

    try:
        with ai.ai_interaction(user_id="u"):
            child = sdk("child", "parent")
            processor.on_span_start(child)
            processor.on_span_end(child)
            processor.on_trace_end(SimpleNamespace(trace_id="late-trace"))
        ancestors = [sdk("parent", "root"), sdk("root", None)]
        if order == "root-first":
            ancestors.reverse()
        for ancestor in ancestors:
            if order != "end-first":
                processor.on_span_start(ancestor)
            processor.on_span_end(ancestor)
            processor.on_span_start(ancestor)
            processor.on_span_end(ancestor)
        tree = [e["properties"] for e in analytics.named("ai_otel_span")]
        assert len(tree) == 3
        by_name = {s["span_name"]: s for s in tree}
        assert by_name["child"]["parent_span_id"] == by_name["parent"]["span_id"]
        assert by_name["parent"]["parent_span_id"] == by_name["root"]["span_id"]
        assert by_name["root"].get("parent_span_id") is None
        assert len({s["trace_id"] for s in tree}) == len({s["interaction_id"] for s in tree}) == 1
        assert all(s["status_code"] == "ok" for s in tree)
        assert not processor._integration_spans.spans
    finally:
        processor.shutdown()
    assert not processor._integration_spans.ids


@pytest.mark.parametrize(
    ("owned", "closure"),
    [
        (True, "return"),
        (False, "return"),
        (True, "source-error"),
        (False, "source-error"),
        (False, "interaction-end"),
    ],
)
async def test_claude_unfinished_background_closure(closure: str, owned: bool, analytics: Any) -> None:
    import contextlib

    from claude_agent_sdk import AssistantMessage, ResultMessage, ToolResultBlock, ToolUseBlock, UserMessage

    from rudderstack.ai.claude_agent_sdk import tracked_messages

    ai.configure(emit_spans=True, capture_content=True)
    failure = RuntimeError("source failed")

    async def messages() -> Any:
        yield AssistantMessage(
            content=[ToolUseBlock(id="task", name="Task", input={"subagent_type": "worker"})],
            message_id="main",
            model="m",
        )
        yield UserMessage(
            content=[ToolResultBlock(tool_use_id="task", content="background")],
            tool_use_result={"detachedToolCall": True},
        )
        yield AssistantMessage(content=[], model="worker-model", message_id="sub", parent_tool_use_id="task")
        yield ResultMessage(
            subtype="success",
            duration_ms=0,
            duration_api_ms=0,
            is_error=False,
            num_turns=1,
            session_id="session",
            usage={},
            result="answer",
            model_usage={},
        )
        raise failure

    with contextlib.nullcontext() if owned else ai.ai_interaction(user_id="u") as interaction:
        tracked = tracked_messages(messages(), user_id="u")
        try:
            for _ in range(4):
                await anext(tracked)
            assert not any(
                e["properties"]["span_name"] in ("worker", "chat worker-model")
                for e in analytics.named("ai_otel_span")
            )
            if closure == "interaction-end":
                interaction.end()
                assert (
                    next(
                        e["properties"]
                        for e in analytics.named("ai_otel_span")
                        if e["properties"]["span_name"] == "worker"
                    )["status_message"]
                    == "cancelled"
                )
            elif closure == "source-error":
                with pytest.raises(RuntimeError, match="source failed") as caught:
                    await anext(tracked)
                assert caught.value is failure
        finally:
            await tracked.aclose()
    for name in ("worker", "chat worker-model"):
        spans = [
            e["properties"] for e in analytics.named("ai_otel_span") if e["properties"]["span_name"] == name
        ]
        assert len(spans) == 1
        assert spans[0]["status_code"] == "error"
        assert spans[0]["status_message"] == "cancelled"


@pytest.mark.parametrize("ending", ["trace", "interaction"])
def test_agents_completed_sdk_span_before_delayed_end(ending: str, analytics: Any) -> None:
    from types import SimpleNamespace

    from rudderstack.ai.openai_agents import RudderStackAgentsTraceProcessor

    ai.configure(emit_spans=True)
    processor = RudderStackAgentsTraceProcessor()
    sdk = SimpleNamespace(
        trace_id="delayed-end",
        span_id="agent",
        parent_id=None,
        started_at="2026-01-01T00:00:00+00:00",
        ended_at=None,
        span_data=SimpleNamespace(type="agent", name="agent"),
        error=None,
    )
    try:
        with ai.ai_interaction(user_id="u"):
            processor.on_span_start(sdk)
            sdk.ended_at = "2026-01-01T00:00:01+00:00"
            if ending == "trace":
                processor.on_trace_end(SimpleNamespace(trace_id=sdk.trace_id))
        processor.on_span_end(sdk)
        event = analytics.one("ai_otel_span")["properties"]
        assert event["status_code"] == "ok"
        assert event["duration_ms"] == 1000
    finally:
        processor.shutdown()


def test_agents_ended_trace_reservations_are_bounded(analytics: Any) -> None:
    from types import SimpleNamespace

    from rudderstack.ai.openai_agents import RudderStackAgentsTraceProcessor

    ai.configure(emit_spans=True, limits={"max_map_entries": 4}, on_error=lambda *args: None)
    processor = RudderStackAgentsTraceProcessor()
    try:
        for i in range(8):
            with ai.ai_interaction(user_id="u"):
                sdk = SimpleNamespace(
                    trace_id=f"trace-{i}",
                    span_id=f"child-{i}",
                    parent_id=f"parent-{i}",
                    started_at=None,
                    ended_at=None,
                    span_data=SimpleNamespace(type="agent", name="child"),
                    error=None,
                )
                processor.on_span_start(sdk)
                processor.on_span_end(sdk)
                processor.on_trace_end(SimpleNamespace(trace_id=sdk.trace_id))
            assert 0 < len(processor._integration_spans.ids) <= 4
            assert not processor._integration_spans.spans
    finally:
        processor.shutdown()
    assert not processor._integration_spans.ids
