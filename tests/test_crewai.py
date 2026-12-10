"""Real CrewAI native providers, crews and event bus against the mock Anthropic API."""

import asyncio
import importlib
import json
import pathlib
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

import rudderstack.ai
from callback_support import blocking_event_handler as blocking_event_handler
from rudderstack.ai import ai_interaction
from rudderstack.ai.anthropic import wrap_anthropic
from rudderstack.ai.crewai import flush, instrument_crewai, uninstrument_crewai
from serializer_support import Hiding

core = pytest.importorskip("crewai_core.token_manager", reason="needs the crewai dependency group")
_credentials = pathlib.Path("/tmp/sdk-6909-test-credentials")
_credentials.mkdir(exist_ok=True)
# CrewAI initializes credentials even with tracing disabled. Redirect only storage.
with pytest.MonkeyPatch.context() as storage_patch:
    storage_patch.setattr(core.TokenManager, "_get_secure_storage_path", staticmethod(lambda: _credentials))
    crewai = importlib.import_module("crewai")
events = importlib.import_module("crewai.events")
bus = events.crewai_event_bus
pytestmark = [
    pytest.mark.filterwarnings("ignore:function_calling_llm is deprecated:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore::DeprecationWarning:crewai.*"),
]

REPLY = {
    "id": "msg-crew",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-4-5",
    "content": [{"type": "text", "text": "Final Answer: hello"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {
        "input_tokens": 10,
        "output_tokens": 4,
        "cache_read_input_tokens": 20,
        "cache_creation_input_tokens": 30,
    },
}


@pytest.fixture
def instrumented(monkeypatch):
    monkeypatch.setattr(core.TokenManager, "_get_secure_storage_path", staticmethod(lambda: _credentials))
    monkeypatch.setenv("CREWAI_TRACING_ENABLED", "false")
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    monkeypatch.setenv("CREWAI_DISABLE_TELEMETRY", "true")
    instrument_crewai()
    yield
    uninstrument_crewai()


def llm(server, **kwargs):
    return crewai.LLM(
        model="anthropic/claude-haiku-4-5", api_key="test-key", base_url=server.url, max_tokens=128, **kwargs
    )


def crew(server, role="Writer"):
    agent = crewai.Agent(
        role=role, goal="Say hello", backstory="You greet people", llm=llm(server), verbose=False, max_iter=2
    )
    task = crewai.Task(description="Say hello", expected_output="A greeting", agent=agent)
    return crewai.Crew(agents=[agent], tasks=[task], tracing=False, verbose=False)


def emit(source, event):
    future = bus.emit(source, event)
    if future is not None:
        future.result(timeout=10)


def completed(call_id="c", **kwargs):
    return events.LLMCallCompletedEvent(
        call_id=call_id,
        response="secret answer",
        call_type="llm_call",
        model="claude-haiku-4-5",
        **kwargs,
    )


def test_native_llm_usage_cache_content_off_and_cost(analytics, server, prices, instrumented):
    server.script("messages", {"json": REPLY})
    rudderstack.ai.configure(emit_llm_calls=True)
    with ai_interaction(user_id="u"):
        assert llm(server).call("secret prompt") == "Final Answer: hello"
        assert flush()
    p = analytics.one("ai_response_received")["properties"]
    assert (
        p["primary_provider"],
        p["llm_call_count"],
        p["total_input_tokens"],
        p["total_output_tokens"],
        p["total_cached_input_tokens"],
        p["total_cache_write_tokens"],
    ) == ("anthropic", 1, 60, 4, 20, 30)
    assert p["finish_reason"] == "stop"
    assert p["total_cost_usd"] == pytest.approx((10 + 20 * 0.1 + 30 * 1.25 + 4 * 5) / 1e6)
    text = json.dumps(analytics.events)
    assert "secret prompt" not in text and "Final Answer: hello" not in text
    call = analytics.one("ai_llm_response_received")["properties"]
    assert call["response_id"] == "msg-crew"
    assert call["latency_ms"] >= 0


def test_real_crew_opens_one_interaction(analytics, server, instrumented):
    server.script("messages", {"json": REPLY})
    crew(server).kickoff()
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1


@pytest.mark.parametrize("mode", ["threads", "kickoff_async", "akickoff"])
async def test_concurrent_crews_have_no_cross_talk(analytics, server, instrumented, mode):
    crews = [crew(server, "Alpha"), crew(server, "Beta")]

    # Each real request gets its own response ID even when both calls overlap.
    def run(index):
        with ai_interaction(user_id=f"user-{index}", interaction_id=f"run-{index}"):
            crews[index].kickoff()

    async def arun(index):
        with ai_interaction(user_id=f"user-{index}", interaction_id=f"run-{index}"):
            await getattr(crews[index], mode)()

    if mode == "threads":
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run, range(2)))
    else:
        await asyncio.gather(arun(0), arun(1))
    answers = analytics.named("ai_response_received")
    assert len(answers) == 2
    for answer in answers:
        p = answer["properties"]
        index = int(answer["userId"].split("-")[-1])
        assert p["interaction_id"] == f"run-{index}"
        assert p["llm_call_count"] == 1
        assert {b["agent_name"] for b in p["usage_breakdown"]} == {("Alpha", "Beta")[index]}


def test_detached_event_does_not_use_another_threads_interaction(analytics, instrumented):
    with ai_interaction(user_id="u"):
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(
                emit, SimpleNamespace(provider="anthropic"), completed(usage={"input_tokens": 99})
            ).result()
        flush()
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 0


@pytest.mark.parametrize("mode", ["native-only", "litellm+crewai", "wrapper+crewai"])
def test_python_dedupe_fixture(analytics, server, instrumented, mode):
    fixture = json.loads((pathlib.Path(__file__).parent / "fixtures" / "crewai-dedupe.json").read_text())
    server.script("messages", {"json": REPLY})
    native = llm(server)
    if mode == "wrapper+crewai":
        native._client = wrap_anthropic(native._get_sync_client())
    if mode == "litellm+crewai":
        from rudderstack.ai.litellm import instrument_litellm, uninstrument_litellm

        instrument_litellm()
        native = crewai.LLM(
            model="anthropic/claude-haiku-4-5",
            is_litellm=True,
            api_key="test",
            api_base=server.url,
            max_tokens=128,
        )
    try:
        with ai_interaction(user_id="u"):
            native.call("hi")
            flush()
        p = analytics.one("ai_response_received")["properties"]
        for key, value in fixture[mode].items():
            assert p[key] == value
    finally:
        if mode == "litellm+crewai":
            uninstrument_litellm()


@pytest.mark.parametrize(
    ("provider", "usage", "expected"),
    [
        ("openai", {"prompt_tokens": 20, "completion_tokens": 4, "cached_prompt_tokens": 10}, (20, 4, 10, 0)),
        (
            "anthropic",
            {"input_tokens": 60, "output_tokens": 4, "cached_prompt_tokens": 20, "cache_creation_tokens": 30},
            (60, 4, 20, 30),
        ),
        (
            "gemini",
            {
                "prompt_token_count": 20,
                "completion_tokens": 8,
                "reasoning_tokens": 4,
                "cached_prompt_tokens": 10,
            },
            (20, 8, 10, 0),
        ),
        (
            "bedrock",
            {"inputTokens": 10, "outputTokens": 4, "cacheReadInputTokens": 20, "cacheWriteInputTokens": 30},
            (60, 4, 20, 30),
        ),
    ],
)
def test_native_provider_usage_shapes(analytics, instrumented, provider, usage, expected):
    with ai_interaction(user_id="u"):
        emit(SimpleNamespace(provider=provider), completed(usage=usage))
        flush()
    p = analytics.one("ai_response_received")["properties"]
    assert (
        p["total_input_tokens"],
        p["total_output_tokens"],
        p.get("total_cached_input_tokens", 0),
        p.get("total_cache_write_tokens", 0),
    ) == expected
    assert p["primary_provider"] == {"gemini": "gcp.gemini", "bedrock": "aws.bedrock"}.get(provider, provider)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ("Error code: 401 - invalid x-api-key", "auth_error"),
        ("Error code: 404 - model missing", "api_error"),
        ("Error code: 429 - overloaded", "rate_limit"),
        ("Error code: 400 - prompt is too long", "context_limit"),
        ("APIConnectionError", "connection_error"),
        ("unstructured failure", "api_error"),
    ],
)
def test_failed_event_coarse_classifier(analytics, instrumented, error, expected):
    with ai_interaction(user_id="u"):
        emit(SimpleNamespace(provider="anthropic"), events.LLMCallFailedEvent(call_id="bad", error=error))
        flush()
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["response_status"], p["error_type"]) == (1, "error", expected)


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("outcome", ["success", "error", "failure", "cache"])
def test_tool_events(analytics, instrumented, capture, outcome):
    rudderstack.ai.configure(
        tool_breakdown=True,
        capture_content=capture,
        event_rules={
            "tools": {"lookup": {"event": "looked_up", "properties": lambda a, r: {"args": a, "result": r}}}
        },
    )
    start = datetime.now(UTC)
    fields = {"tool_name": "lookup", "tool_args": {"query": "secret tool"}, "agent_role": "Researcher"}
    with ai_interaction(user_id="u"):
        started = events.ToolUsageStartedEvent(**fields, timestamp=start)
        emit(None, started)
        if outcome == "error":
            emit(None, events.ToolUsageErrorEvent(**fields, error=ValueError("secret exception")))
        else:
            failure = None
            if outcome == "failure":
                from crewai.tools.tool_failure import ToolFailure

                failure = ToolFailure(message="secret failure")
            emit(
                None,
                events.ToolUsageFinishedEvent(
                    **fields,
                    started_at=start,
                    finished_at=start + timedelta(milliseconds=12),
                    from_cache=outcome == "cache",
                    output="secret result",
                    failure=failure,
                ),
            )
        flush()
    p = analytics.one("ai_response_received")["properties"]
    assert p["tool_call_count"] == 1
    tool = p["tool_breakdown"][0]
    assert tool["tool_name"] == "lookup"
    declared = analytics.one("looked_up")["properties"]
    assert declared["tool_status"] == ("error" if outcome in ("error", "failure") else "success")
    if outcome != "error":
        assert declared["tool_duration_ms"] == pytest.approx(0 if outcome == "cache" else 12)
    if not capture:
        assert "secret" not in json.dumps(analytics.events)


def test_content_uses_core_masking(analytics, server, instrumented):
    rudderstack.ai.configure(
        capture_content=True, emit_llm_calls=True, redact=lambda text: text.replace("secret", "MASK")
    )
    server.script("messages", {"json": {**REPLY, "content": [{"type": "text", "text": "secret answer"}]}})
    with ai_interaction(user_id="u"):
        llm(server).call("secret prompt")
        flush()
    text = json.dumps(analytics.events)
    assert "secret" not in text
    assert "MASK prompt" in text and "MASK answer" in text


def test_idempotence_and_removal(analytics, server, instrumented):
    original = crewai.Crew.kickoff
    instrument_crewai()
    assert crewai.Crew.kickoff is original
    uninstrument_crewai()
    uninstrument_crewai()
    with ai_interaction(user_id="u"):
        emit(SimpleNamespace(provider="anthropic"), completed(usage={"input_tokens": 99}))
        assert flush()
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 0


def test_pairing_survives_an_intermediate_flush(analytics, instrumented):
    rudderstack.ai.configure(emit_llm_calls=True)
    now = datetime.now(UTC)
    source = SimpleNamespace(provider="anthropic")
    with ai_interaction(user_id="u"):
        emit(source, events.LLMCallStartedEvent(call_id="paired", timestamp=now, messages="prompt"))
        flush()
        emit(
            source,
            completed(
                call_id="paired",
                timestamp=now + timedelta(milliseconds=25),
                response_id="paired-response",
                usage={"input_tokens": 10},
            ),
        )
        flush()
    assert analytics.one("ai_llm_response_received")["properties"]["latency_ms"] == 25


@pytest.mark.parametrize("first", ["wrapper", "bus"])
def test_response_dedupe_in_either_order(analytics, instrumented, first):
    with ai_interaction(user_id="u") as interaction:

        def wrapper():
            interaction.record_call(
                provider="anthropic",
                model="claude-haiku-4-5",
                response_id="same",
                input_tokens=10,
                output_tokens=4,
            )

        if first == "wrapper":
            wrapper()
        emit(
            SimpleNamespace(provider="anthropic"),
            completed(
                response_id="same", usage={"input_tokens": 10, "output_tokens": 4}, agent_role="Writer"
            ),
        )
        flush()
        if first == "bus":
            wrapper()
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 1
    assert p["usage_breakdown"][0]["agent_name"] == "Writer"


def test_native_wrapper_failure_is_not_counted_twice(analytics, server, instrumented):
    server.script(
        "messages",
        {
            "status": 401,
            "json": {"type": "error", "error": {"type": "authentication_error", "message": "invalid key"}},
        },
    )
    native = llm(server)
    native._client = wrap_anthropic(native._get_sync_client())
    with ai_interaction(user_id="u"):
        with pytest.raises(Exception, match="invalid key"):
            native.call("hi")
        flush()
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["error_type"]) == (1, "auth_error")


def test_automatic_crew_retry_flushes_failure_and_success(analytics, server, instrumented):
    server.script(
        "messages",
        {
            "status": 401,
            "json": {"type": "error", "error": {"type": "authentication_error", "message": "invalid key"}},
        },
    )
    # CrewAI retries the failed request. Both attempts count; the final success
    # determines the answer status, as in the other integrations.
    crew(server).kickoff()
    assert rudderstack.ai.current_interaction() is None
    p = analytics.one("ai_response_received")["properties"]
    assert (p["response_status"], p["llm_call_count"]) == ("success", 2)
    assert p["usage_breakdown"][0]["error_count"] == 1


def test_agent_and_flow_direct_flush(analytics, server, instrumented):
    from crewai.flow.flow import Flow, start

    for label in ("agent", "flow"):
        server.script("messages", {"json": {**REPLY, "id": label}})
        with ai_interaction(user_id=label):
            if label == "agent":
                crew(server).agents[0].kickoff("Say hello")
            else:

                class Greeting(Flow):
                    @start()
                    def greet(self):
                        return llm(server).call("Say hello")

                Greeting(tracing=False).kickoff()
            flush()
    answers = analytics.named("ai_response_received")
    assert len(answers) == 2
    assert all(a["properties"]["llm_call_count"] == 1 for a in answers)


def test_native_stream_usage(analytics, server, instrumented):
    with ai_interaction(user_id="u"):
        assert isinstance(llm(server, stream=True).call("Say hello"), str)
        flush()
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 1 and p["total_input_tokens"] > 0 and p["total_output_tokens"] > 0
    assert server.requests[-1]["stream"] is True


@pytest.mark.parametrize(
    ("source", "model", "expected"),
    [
        (SimpleNamespace(), "anthropic/claude-haiku-4-5", "anthropic"),
        (type("Native", (), {"__module__": "crewai.llms.providers.gemini.completion"})(), "x", "gcp.gemini"),
    ],
)
def test_provider_fallbacks(analytics, instrumented, source, model, expected):
    with ai_interaction(user_id="u"):
        emit(
            source,
            events.LLMCallCompletedEvent(
                call_id="fallback",
                model=model,
                response="hi",
                call_type="llm_call",
                usage={"prompt_tokens": 10},
            ),
        )
        flush()
    assert analytics.one("ai_response_received")["properties"]["primary_provider"] == expected


def test_tool_failure_detected_and_finished_count_once(analytics, server, instrumented):
    from crewai.tools.tool_failure import ToolFailure, ToolFailurePolicy

    rudderstack.ai.configure(tool_breakdown=True)
    failure = ToolFailure(message="service failed")
    agent = crew(server).agents[0]
    from crewai.tools import tool

    @tool
    def lookup() -> str:
        """Look up a value."""
        return "failed"

    fields = {"tool_name": "lookup", "tool_args": {}, "agent_id": str(agent.id), "agent_role": agent.role}
    now = datetime.now(UTC)
    with ai_interaction(user_id="u"):
        emit(lookup, events.ToolUsageStartedEvent(**fields))
        emit(
            agent, events.ToolFailureDetectedEvent(**fields, failure=failure, policy=ToolFailurePolicy.RAISE)
        )
        emit(
            lookup,
            events.ToolUsageFinishedEvent(
                **fields, started_at=now, finished_at=now, output="failed", failure=failure
            ),
        )
        flush()
    p = analytics.one("ai_response_received")["properties"]
    assert p["tool_call_count"] == 1
    assert p["tool_breakdown"][0]["error_count"] == 1


def test_suppression_and_preserving_a_later_patch(analytics, instrumented, monkeypatch):
    from rudderstack.ai._core import suppress_tracking

    with ai_interaction(user_id="u"), suppress_tracking():
        emit(SimpleNamespace(provider="anthropic"), completed(usage={"input_tokens": 99}))
        flush()

    def replacement(self):
        return "replacement"

    monkeypatch.setattr(crewai.Crew, "kickoff", replacement)
    uninstrument_crewai()
    assert crewai.Crew.kickoff is replacement
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 0


def test_crew_exception_propagates_and_owned_interaction_ends(analytics, server, instrumented):
    def fail(inputs):
        raise ValueError("kickoff callback failed")

    target = crew(server)
    target.before_kickoff_callbacks = [fail]
    with pytest.raises(ValueError, match="kickoff callback failed"):
        target.kickoff()
    assert rudderstack.ai.current_interaction() is None
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "error"


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("mode", ["call", "acall"])
async def test_available_function_result_is_not_a_model_call(analytics, server, instrumented, wrapped, mode):
    reply = {
        **REPLY,
        "content": [{"type": "tool_use", "id": "tool-native", "name": "lookup", "input": {"city": "Paris"}}],
        "stop_reason": "tool_use",
    }
    server.script("messages", {"json": reply})
    native = llm(server)
    if wrapped:
        slot = "_async_client" if mode == "acall" else "_client"
        client = native._get_async_client() if mode == "acall" else native._get_sync_client()
        setattr(native, slot, wrap_anthropic(client))
    with ai_interaction(user_id="u"):
        result = getattr(native, mode)(
            "Weather?",
            tools=[
                {
                    "name": "lookup",
                    "description": "Weather",
                    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
                }
            ],
            available_functions={"lookup": lambda city: "sunny"},
        )
        if mode == "acall":
            result = await result
        assert result == "sunny"
        flush()
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["total_input_tokens"], p["total_output_tokens"], p["tool_call_count"]) == (
        1,
        60,
        4,
        1,
    )
    assert len(server.requests) == 1


@pytest.mark.parametrize(("mode", "wrapped_slot"), [("acall", "_client"), ("call", "_async_client")])
async def test_failure_uses_only_serving_client(analytics, server, instrumented, mode, wrapped_slot):
    server.script(
        "messages",
        {
            "status": 401,
            "json": {"type": "error", "error": {"type": "authentication_error", "message": "invalid key"}},
        },
    )
    native = llm(server)
    getter = native._get_sync_client if wrapped_slot == "_client" else native._get_async_client
    setattr(native, wrapped_slot, wrap_anthropic(getter()))
    with ai_interaction(user_id="u"):
        if mode == "acall":
            with pytest.raises(Exception, match="invalid key"):
                await native.acall("hi")
        else:
            with pytest.raises(Exception, match="invalid key"):
                native.call("hi")
        flush()
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["error_type"]) == (1, "auth_error")


def test_completed_events_survive_map_limit_before_flush(analytics, server, instrumented):
    rudderstack.ai.configure(limits={"max_map_entries": 2})
    native = llm(server)
    with ai_interaction(user_id="u"):
        for index in range(8):
            emit(
                native,
                completed(
                    call_id=str(index), response_id=str(index), usage={"input_tokens": 10, "output_tokens": 4}
                ),
            )
        flush()
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["total_input_tokens"], p["total_output_tokens"]) == (8, 80, 32)


@pytest.mark.parametrize("execute", [False, True])
@pytest.mark.parametrize("capture", [False, True])
def test_native_requested_tools_count_and_join_execution(analytics, server, instrumented, execute, capture):
    rudderstack.ai.configure(capture_content=capture, tool_breakdown=True)
    server.script(
        "messages",
        {
            "json": {
                **REPLY,
                "content": [
                    {"type": "tool_use", "id": "tool-request", "name": "lookup", "input": {"city": "Paris"}}
                ],
                "stop_reason": "tool_use",
            }
        },
    )
    native = llm(server)
    agent = crew(server).agents[0]
    with ai_interaction(user_id="u"):
        response = native.call(
            "Weather?",
            tools=[{"name": "lookup", "description": "Weather", "input_schema": {"type": "object"}}],
            from_agent=agent,
        )
        assert response[0].name == "lookup"
        if execute:
            native._handle_tool_execution(
                "lookup", {"city": "Paris"}, {"lookup": lambda city: "sunny"}, from_agent=agent
            )
        flush()
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["tool_call_count"]) == (1, 1)
    assert p["tool_breakdown"][0]["tool_name"] == "lookup"


@pytest.mark.parametrize("mode", ["kickoff", "kickoff_async", "akickoff"])
async def test_kickoff_does_not_wait_for_application_completed_handler(
    analytics, server, instrumented, monkeypatch, mode
):
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()

    blocked = blocking_event_handler(entered, release, finished)

    import rudderstack.ai._core as sdk_core

    answers = []
    note_answer = sdk_core.Interaction._note_answer

    def capture_answer(interaction, text):
        answers.append(text)
        note_answer(interaction, text)

    monkeypatch.setattr(sdk_core.Interaction, "_note_answer", capture_answer)
    rudderstack.ai.configure(capture_content=True, emit_llm_calls=True)
    server.script("messages", {"json": REPLY})
    bus.on(events.CrewKickoffCompletedEvent)(blocked)
    try:
        target = crew(server)
        target.after_kickoff_callbacks = [lambda output: output.model_copy(update={"raw": "final greeting"})]
        if mode == "kickoff":
            result = await asyncio.wait_for(asyncio.to_thread(target.kickoff), timeout=2)
        else:
            result = await asyncio.wait_for(getattr(target, mode)(), timeout=2)
        assert result.raw == "final greeting"
        assert answers[-1] == result.raw
        assert await asyncio.to_thread(entered.wait, 2)
        assert not finished.is_set()
        p = analytics.one("ai_response_received")["properties"]
        assert (p["response_status"], p["llm_call_count"]) == ("success", 1)
        assert (p["total_input_tokens"], p["total_output_tokens"]) == (60, 4)
        assert analytics.one("ai_llm_response_received")["properties"]["response_id"] == "msg-crew"
    finally:
        release.set()
        await asyncio.to_thread(bus.flush)
        bus.off(events.CrewKickoffCompletedEvent, blocked)
    assert finished.is_set()


def test_direct_agent_flush_does_not_wait_for_application_handler(analytics, server, instrumented):
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()

    blocked = blocking_event_handler(entered, release, finished)

    server.script("messages", {"json": REPLY})
    rudderstack.ai.configure(emit_llm_calls=True)
    bus.on(events.LiteAgentExecutionCompletedEvent)(blocked)
    try:
        with ai_interaction(user_id="agent"):
            crew(server).agents[0].kickoff("Say hello")
            assert entered.wait(2)
            assert flush()
            assert not finished.is_set()
        p = analytics.one("ai_response_received")["properties"]
        assert (p["response_status"], p["llm_call_count"]) == ("success", 1)
        assert (p["total_input_tokens"], p["total_output_tokens"]) == (60, 4)
        assert analytics.one("ai_llm_response_received")["properties"]["response_id"] == "msg-crew"
    finally:
        release.set()
        bus.flush()
        bus.off(events.LiteAgentExecutionCompletedEvent, blocked)
    assert finished.is_set()


@pytest.mark.parametrize("mode", ["kickoff", "akickoff"])
async def test_sdk_wait_timeout_preserves_success(analytics, server, instrumented, monkeypatch, mode):
    import rudderstack.ai.crewai as integration

    server.script("messages", {"json": REPLY})
    monkeypatch.setattr(integration, "flush", lambda: False)
    target = crew(server)
    if mode == "kickoff":
        result = await asyncio.to_thread(target.kickoff)
    else:
        result = await target.akickoff()
    assert result.raw == "hello"
    p = analytics.one("ai_response_received")["properties"]
    assert (p["response_status"], p["llm_call_count"]) == ("success", 1)


async def test_flush_waits_only_for_own_interaction_and_is_bounded(analytics, instrumented, monkeypatch):
    import rudderstack.ai.crewai as integration

    entered, release = threading.Event(), threading.Event()
    handle = integration._handle_event

    def blocked(source, event):
        entered.set()
        release.wait()
        handle(source, event)

    monkeypatch.setattr(integration, "_handle_event", blocked)
    with ai_interaction(user_id="own", interaction_id="own"):
        worker = asyncio.create_task(
            asyncio.to_thread(emit, SimpleNamespace(provider="anthropic"), completed())
        )
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            with ai_interaction(user_id="other", interaction_id="other"):
                assert await asyncio.wait_for(asyncio.to_thread(flush), timeout=0.5)
            assert not await asyncio.wait_for(asyncio.to_thread(flush), timeout=2)
        finally:
            release.set()
            await worker
        assert flush()
    own = next(a for a in analytics.named("ai_response_received") if a["userId"] == "own")
    assert own["properties"]["llm_call_count"] == 1


async def test_async_kickoff_flush_does_not_block_loop(analytics, server, instrumented, monkeypatch):
    import rudderstack.ai.crewai as integration

    entered, release = threading.Event(), threading.Event()
    real_flush = integration.flush
    timed_out = []

    def waiting_flush():
        entered.set()
        timed_out.append(not release.wait(0.5))
        return real_flush()

    monkeypatch.setattr(integration, "flush", waiting_flush)

    async def heartbeat():
        assert await asyncio.to_thread(entered.wait, 2)
        release.set()

    await asyncio.gather(crew(server).akickoff(), heartbeat())
    assert timed_out == [False]
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1


@pytest.mark.parametrize("api", ["completions", "responses"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_openai_available_function_records_real_request(analytics, server, instrumented, api, wrapped):
    from rudderstack.ai.openai import wrap_openai

    if api == "completions":
        reply = {
            "id": "chatcmpl-local",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-local",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": "{}"},
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
        }
        route = "chat"
    else:
        reply = {
            "id": "resp-local",
            "object": "response",
            "created_at": 1,
            "model": "gpt-4o-mini",
            "status": "completed",
            "output": [
                {
                    "id": "fc-local",
                    "type": "function_call",
                    "call_id": "call-local",
                    "name": "lookup",
                    "arguments": "{}",
                    "status": "completed",
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14},
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
        route = "responses"
    server.script(route, {"json": reply})
    native = crewai.LLM(model="openai/gpt-4o-mini", api=api, api_key="test", base_url=server.url)
    if wrapped:
        native._client = wrap_openai(native._get_sync_client())
    with ai_interaction(user_id="u"):
        assert (
            native.call(
                "Look it up",
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "description": "Look up a value",
                            "parameters": {"type": "object"},
                        },
                    }
                ],
                available_functions={"lookup": lambda: "found"},
            )
            == "found"
        )
        flush()
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["total_input_tokens"], p["total_output_tokens"], p["tool_call_count"]) == (
        1,
        10,
        4,
        1,
    )


def test_gemini_tool_request_keeps_the_function_call_id(analytics, instrumented):
    rudderstack.ai.configure(emit_llm_calls=True, capture_content=True)
    part = {"function_call": {"id": "g1", "name": "lookup", "args": {"city": "Paris"}}}
    event = events.LLMCallCompletedEvent(
        call_id="c",
        response=[part],
        call_type="tool_call",
        model="gemini-2.5-flash",
        usage={"prompt_token_count": 2},
    )
    with ai_interaction(user_id="u"):
        emit(SimpleNamespace(provider="gemini"), event)
        flush()
    p = analytics.one("ai_llm_response_received")["properties"]
    assert p["output_tool_calls"] == [{"id": "g1", "name": "lookup", "arguments": {"city": "Paris"}}]


def test_gemini_tool_request_captures_the_serializer_id(analytics, instrumented):
    rudderstack.ai.configure(emit_llm_calls=True, capture_content=True)
    call = {"name": "lookup", "args": {"city": "Paris"}}
    part = Hiding(
        {"function_call": {**call, "id": "display-id"}}, function_call={**call, "id": "provider-id"}
    )
    event = events.LLMCallCompletedEvent(
        call_id="c",
        response=[part],
        call_type="tool_call",
        model="gemini-2.5-flash",
        usage={"prompt_token_count": 2},
    )
    with ai_interaction(user_id="u"):
        emit(SimpleNamespace(provider="gemini"), event)
        flush()
    p = analytics.one("ai_llm_response_received")["properties"]
    assert p["output_tool_calls"] == [{"id": "display-id", "name": "lookup", "arguments": {"city": "Paris"}}]
