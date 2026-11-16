"""Real DSPy Tools, ReAct and native calls against the mock model API."""

import asyncio
import contextvars
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

import rudderstack.ai
from rudderstack.ai import ai_interaction
from rudderstack.ai._core import suppress_tracking
from rudderstack.ai.dspy import instrument_dspy, uninstrument_dspy
from rudderstack.ai.litellm import instrument_litellm, uninstrument_litellm

# DSPy has its own pinned group; ordinary installations need no DSPy import.
dspy = pytest.importorskip("dspy", reason="needs the dspy dependency group")
from dspy.utils.callback import BaseCallback  # noqa: E402
from dspy.utils.parallelizer import ParallelExecutor  # noqa: E402

pytestmark = [
    pytest.mark.filterwarnings("ignore::DeprecationWarning:litellm.*"),
    pytest.mark.filterwarnings("ignore::pydantic.warnings.PydanticDeprecatedSince211"),
]


def lookup(query: str) -> str:
    """Look up a value."""
    return f"secret result {query}"


def broken(query: str) -> str:
    """Fail to look up a value."""
    raise TimeoutError("secret failure")


@pytest.fixture
def instrumented(analytics):
    original = list(dspy.settings.callbacks)
    instrument_dspy()
    rudderstack.ai.configure(tool_breakdown=True)
    yield
    uninstrument_dspy()
    dspy.configure(callbacks=original)


def reply(server, text=None, calls=None, index=0):
    server.script(
        "chat",
        {
            "json": {
                "id": f"chatcmpl-dspy-{index}",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls" if calls else "stop",
                        "message": {
                            "role": "assistant",
                            "content": text,
                            **({"tool_calls": calls} if calls else {}),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
            }
        },
    )


def lm(server):
    return dspy.LM(
        "openai/gpt-4o-mini",
        engine="litellm",
        api_base=server.openai_base_url,
        api_key="sk-test",
        cache=False,
        num_retries=0,
    )


def selection(name):
    return (
        f"[[ ## next_thought ## ]]\nUse {name}\n[[ ## next_tool_name ## ]]\n{name}\n"
        "[[ ## next_tool_args ## ]]\n"
        + ("{}" if name == "finish" else '{"query": "secret query"}')
        + "\n[[ ## completed ## ]]"
    )


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_react_tools_outcomes_and_model_calls(analytics, server, instrumented, capture, mode):
    rudderstack.ai.configure(capture_content=capture, emit_llm_calls=True)
    instrument_litellm()
    try:
        for index, name in enumerate(("lookup", "broken", "finish")):
            reply(server, selection(name), index=index)
        reply(
            server,
            "[[ ## reasoning ## ]]\nDone\n[[ ## answer ## ]]\nsecret answer\n[[ ## completed ## ]]",
            index=3,
        )
        program = dspy.ReAct("question -> answer", tools=[lookup, broken], max_iters=3)
        with ai_interaction(user_id="u"), dspy.context(lm=lm(server), adapter=dspy.ChatAdapter()):
            result = (
                program(question="secret prompt")
                if mode == "sync"
                else await program.acall(question="secret prompt")
            )
        assert result.answer == "secret answer"
    finally:
        uninstrument_litellm()
    p = analytics.one("ai_response_received")["properties"]
    assert (p["tool_call_count"], p["llm_call_count"]) == (2, 4)
    assert len(analytics.named("ai_llm_response_received")) == 4
    tools = {t["tool_name"]: t for t in p["tool_breakdown"]}
    assert set(tools) == {"lookup", "broken"}
    assert tools["lookup"]["error_count"] == 0 and tools["broken"]["error_count"] == 1
    assert tools["broken"]["error_types"] == {"timeout": 1}
    assert all(t["measured_count"] == 1 and t["duration_ms"] >= 0 for t in tools.values())
    if not capture:
        assert "secret" not in json.dumps(analytics.events)


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("function", [lookup, broken])
def test_native_requested_tool_joins_execution(analytics, server, instrumented, capture, function):
    rudderstack.ai.configure(
        capture_content=capture,
        tool_breakdown=True,
        redact=lambda text: text.replace("secret", "MASK"),
        event_rules={
            "tools": {
                function.__name__: {
                    "event": "looked_up",
                    "properties": lambda args, result: {"query": (args or {}).get("query"), "answer": result},
                }
            }
        },
    )
    instrument_litellm()

    class Native(dspy.Signature):
        question: str = dspy.InputField()
        tools: list[dspy.Tool] = dspy.InputField()
        tool_calls: dspy.ToolCalls = dspy.OutputField()

    try:
        reply(
            server,
            calls=[
                {
                    "id": "call-provider",
                    "type": "function",
                    "function": {"name": function.__name__, "arguments": '{"query": "secret query"}'},
                }
            ],
        )
        tool = dspy.Tool(function)
        with (
            ai_interaction(user_id="u"),
            dspy.context(lm=lm(server), adapter=dspy.ChatAdapter(use_native_function_calling=True)),
        ):
            pred = dspy.Predict(Native)(question="secret prompt", tools=[tool])
            call = pred.tool_calls.tool_calls[0]
            assert call.id == "call-provider"
            if function is broken:
                with pytest.raises(RuntimeError, match="Error executing tool"):
                    call.execute({tool.name: tool})
            else:
                assert "secret result" in call.execute({tool.name: tool})
    finally:
        uninstrument_litellm()
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["tool_call_count"]) == (1, 1)
    assert p["tool_breakdown"][0]["error_count"] == int(function is broken)
    assert p["tool_breakdown"][0]["measured_count"] == 1
    assert "secret" not in json.dumps(analytics.events)
    if capture:
        properties = analytics.one("looked_up")["properties"]
        assert properties["query"] == "MASK query"
        assert properties["answer"] == (None if function is broken else "MASK result MASK query")
        assert properties["tool_call_id"] == "call-provider"


@pytest.mark.parametrize("capture", [False, True])
def test_tool_content_uses_shared_masking(analytics, instrumented, capture):
    rudderstack.ai.configure(
        capture_content=capture,
        redact=lambda text: text.replace("secret", "MASK"),
        event_rules={
            "tools": {
                "lookup": {
                    "event": "looked_up",
                    "properties": lambda args, result: {"query": (args or {}).get("query"), "answer": result},
                }
            }
        },
    )
    with ai_interaction(user_id="u"):
        dspy.Tool(lookup)(query="secret query")
    text = json.dumps(analytics.events)
    assert "secret" not in text
    if capture:
        p = analytics.one("looked_up")["properties"]
        assert p["query"] == "MASK query" and p["answer"] == "MASK result MASK query"
    else:
        assert "MASK" not in text


def test_idempotence_preserves_app_callbacks_and_disables_copies(analytics):
    seen = []

    class AppCallback(BaseCallback):
        def on_tool_start(self, call_id, instance, inputs):
            seen.append(inputs)

    original = list(dspy.settings.callbacks)
    app = AppCallback()
    dspy.configure(callbacks=[app])
    try:
        instrument_dspy()
        installed = list(dspy.settings.callbacks)
        instrument_dspy()
        assert dspy.settings.callbacks == installed and installed[0] is app
        uninstrument_dspy()
        uninstrument_dspy()
        assert dspy.settings.callbacks == [app]
        with ai_interaction(user_id="u"), dspy.context(callbacks=installed):
            dspy.Tool(lookup)(query="secret query")
        assert len(seen) == 1
        assert analytics.one("ai_response_received")["properties"]["tool_call_count"] == 0
    finally:
        uninstrument_dspy()
        dspy.configure(callbacks=original)


def test_outside_interaction_suppression_and_real_finish(analytics, instrumented):
    tool = dspy.Tool(lookup)
    tool(query="secret query")
    assert analytics.events == []
    with ai_interaction(user_id="u"):
        with suppress_tracking():
            tool(query="secret query")
        dspy.Tool(lookup, name="finish")(query="secret query")
    p = analytics.one("ai_response_received")["properties"]
    assert p["tool_call_count"] == 1 and p["tool_breakdown"][0]["tool_name"] == "finish"


def test_concurrent_programs_have_separate_interactions(analytics, instrumented):
    barrier = threading.Barrier(2)

    class Program(dspy.Module):
        def forward(self, label):
            barrier.wait(timeout=10)
            return dspy.Tool(lookup, name=label)(query=label)

    def run(label):
        with ai_interaction(user_id=label):
            return Program()(label=label)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert len(list(pool.map(run, ("left", "right")))) == 2
    events = analytics.named("ai_response_received")
    assert len(events) == 2
    for event in events:
        p = event["properties"]
        assert p["tool_call_count"] == 1
        assert p["tool_breakdown"][0]["tool_name"] == event["userId"]


async def test_async_tool_and_asyncify_propagate_context(analytics, instrumented):
    async def async_lookup(query: str) -> str:
        await asyncio.sleep(0)
        return query

    class Program(dspy.Module):
        def forward(self):
            return dspy.Tool(lookup)(query="secret query")

    with ai_interaction(user_id="u"):
        assert await dspy.Tool(async_lookup).acall(query="secret query") == "secret query"
        await dspy.asyncify(Program())()
    p = analytics.one("ai_response_received")["properties"]
    assert p["tool_call_count"] == 2
    assert all(t["error_count"] == 0 for t in p["tool_breakdown"])


def test_parallel_executor_does_not_borrow_parent_interaction(analytics, instrumented):
    executor = ParallelExecutor(num_threads=2, disable_progress_bar=True)
    tool = dspy.Tool(lookup)
    with ai_interaction(user_id="parent"):
        assert executor.execute(lambda query: tool(query=query), ["one", "two"]) == [
            "secret result one",
            "secret result two",
        ]
    assert analytics.one("ai_response_received")["properties"]["tool_call_count"] == 0


def test_parallel_executor_explicit_context_propagation(analytics, instrumented):
    executor = ParallelExecutor(num_threads=2, disable_progress_bar=True)
    with ai_interaction(user_id="parent"):
        contexts = [contextvars.copy_context() for _ in range(2)]
        executor.execute(lambda ctx: ctx.run(dspy.Tool(lookup), query="secret query"), contexts)
    assert analytics.one("ai_response_received")["properties"]["tool_call_count"] == 2


def test_join_with_withheld_arguments_drops_requested_content(analytics, instrumented):
    def withhold(text):
        raise ValueError("redaction failed")

    rudderstack.ai.configure(
        capture_content=True,
        redact=withhold,
        event_rules={
            "tools": {
                "lookup": {
                    "event": "looked_up",
                    "properties": lambda args, result: {"args": args, "result": result},
                }
            }
        },
    )
    with ai_interaction(user_id="u") as interaction:
        interaction.record_tool_call(
            tool_call_ids=["provider"], tool_names=["lookup"], tool_args=[{"query": "secret query"}]
        )
        dspy.Tool(lookup)(query="secret query")
    properties = analytics.one("looked_up")["properties"]
    assert properties["args"] is None and properties["result"] is None
    assert properties["tool_call_id"] == "provider"
    assert "secret" not in json.dumps(analytics.events)


def test_repeated_same_name_executions_claim_requests_once(analytics, instrumented):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_tool_call(tool_call_ids=["one", "two"], tool_names=["lookup", "lookup"])
        for _ in range(3):
            dspy.Tool(lookup)(query="secret query")
    p = analytics.one("ai_response_received")["properties"]
    assert p["tool_call_count"] == 3
    assert p["tool_breakdown"][0]["error_count"] == 0
    assert p["tool_breakdown"][0]["measured_count"] == 3
