"""Claude Managed Agents: the shared fixture through ``track_session_events``.

Cassette streams replay the recorded session through the real Anthropic client (only the network is
replaced); the other streams feed the fixture's events as dicts.
"""

import asyncio
import contextlib
import json
import logging
import threading
import time
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Any

import anthropic
import httpx2
import pytest

import rudderstack.ai
from rudderstack.ai import (
    _classify,
    ai_context,
    ai_interaction,
    claude_managed_agents,
    register_price,
    start_interaction,
)
from rudderstack.ai._core import suppress_tracking
from rudderstack.ai.claude_managed_agents import atrack_session_events, track_session_events

SPEC = Path(__file__).resolve().parents[1] / "spec" / "fixtures"
FIXTURE = json.loads((SPEC / "claude-managed-agents-v0.1.json").read_text())
VOLATILE = {"interaction_id", "latency_ms", "total_paused_ms"}  # differ between runs
SCENARIOS = {s["name"]: s for s in FIXTURE["scenarios"]}


def _clear_sessions() -> None:
    claude_managed_agents._paused_turns.clear()
    claude_managed_agents._borrowed_turns.clear()
    claude_managed_agents._seen_events.clear()
    claude_managed_agents._child_threads.clear()
    claude_managed_agents._child_tools.clear()


@pytest.fixture(autouse=True)
def _forget_sessions() -> Iterator[None]:
    """Each test reads its sessions afresh and leaves no session state or paused answer behind."""
    _clear_sessions()
    yield
    _clear_sessions()


class _ShiftedClock:
    """The time module, ``later`` seconds ahead."""

    def __init__(self, later: float) -> None:
        self._later = later

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)

    def time(self) -> float:
        return time.time() + self._later

    def time_ns(self) -> int:
        return time.time_ns() + int(self._later * 1e9)

    def monotonic(self) -> float:
        return time.monotonic() + self._later


def _shift_clock(monkeypatch: pytest.MonkeyPatch, later: float) -> _ShiftedClock:
    """Moves the clock of the code under test only: other threads keep the real one."""
    clock = _ShiftedClock(later)
    monkeypatch.setattr(rudderstack.ai._core, "time", clock)
    monkeypatch.setattr(claude_managed_agents, "time", clock)
    return clock


def cassette_client(name: str) -> anthropic.Anthropic:
    """A real Anthropic client whose transport serves the cassette by method and path, in order."""
    queue = list(json.loads((SPEC / "cassettes" / name).read_text())["interactions"])

    def handle(request: httpx2.Request) -> httpx2.Response:
        for i, item in enumerate(queue):
            if item["request"]["method"] == request.method and item["request"]["path"] == request.url.path:
                response = queue.pop(i)["response"]
                break
        else:
            return httpx2.Response(404, text="not recorded")
        if "events" in response:
            body = "".join(
                (f"event: {e['event']}\n" if e.get("event") else "") + f"data: {json.dumps(e['payload'])}\n\n"
                for e in response["events"]
            )
        else:
            body = json.dumps(response["body"])
        return httpx2.Response(response["status"], headers=response["headers"], content=body.encode())

    return anthropic.Anthropic(
        api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handle))
    )


def consume(stream: dict[str, Any], options: dict[str, Any]) -> None:
    """Feeds one stream to the adapter, the way an app reads it."""
    tracking = dict(options)
    if "cassette" in stream:
        client = cassette_client(stream["cassette"])
        session = client.beta.sessions.create(agent="agent_x", environment_id="env_x")
        tracking["session"] = session
        source: Any = client.beta.sessions.events.stream(session.id)
    else:
        source = stream["events"]
    with contextlib.closing(track_session_events(source, **tracking)) as events:
        for read, _ in enumerate(events, 1):
            if stream.get("stop_after") is not None and read >= stream["stop_after"]:
                break


def run(scenario: dict[str, Any]) -> None:
    opts = scenario.get("options") or {}
    rudderstack.ai.configure(
        tool_breakdown=opts.get("tool_breakdown") is True,
        capture_content=opts.get("capture_content") is True,
        **({"limits": {"max_map_entries": opts["max_map_entries"]}} if "max_map_entries" in opts else {}),
    )
    price = FIXTURE["price"]
    register_price(
        price["model"],
        provider=price["provider"],
        input_per_mtok=price["input_per_mtok"],
        output_per_mtok=price["output_per_mtok"],
        cached_input_per_mtok=price["cached_input_per_mtok"],
        cache_write_per_mtok=price["cache_write_per_mtok"],
    )
    options: dict[str, Any] = {"user_id": "user_1"}
    if "session" not in opts or opts["session"] is not None:
        options["session"] = FIXTURE["session"]
    if opts.get("caller") != "interaction":
        for stream in scenario["streams"]:
            consume(stream, options)
        rudderstack.ai.flush()
        return
    # Every stream is read inside one caller interaction, ended without a status after the last.
    streams = list(scenario["streams"])
    resume: dict[str, Any] | None = None
    while streams:
        opened = (
            {"resume": resume}
            if resume is not None
            else {"user_id": "user_1", "conversation_id": FIXTURE["session"].get("id")}
        )
        with ai_interaction(**opened) as caller:
            resume = None
            while streams:
                stream = streams.pop(0)
                consume(stream, options)
                # The caller pauses its interaction and restores it from the JSON snapshot.
                if stream.get("caller") == "pause_restore":
                    resume = json.loads(json.dumps(caller.pause()))
                    break
    rudderstack.ai.flush()


def stable(scenario: dict[str, Any], properties: dict[str, Any]) -> dict[str, Any]:
    no_conversation = (scenario.get("options") or {}).get("session", "") is None
    return {
        k: v
        for k, v in properties.items()
        if k not in VOLATILE and not (k == "conversation_id" and no_conversation)
    }


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_fixture(analytics, caplog, name):
    scenario = SCENARIOS[name]
    # Warn-once keys the scenario must warn under, once each, with a fragment of the warning's text.
    for warning in scenario.get("warnings", []):
        _classify._warned.discard(warning["key"])
    run(scenario)
    for warning in scenario.get("warnings", []):
        warned = [
            r for r in caplog.records if r.levelno == logging.WARNING and warning["text"] in r.getMessage()
        ]
        assert len(warned) == 1, warning["key"]
    events = analytics.events
    assert analytics.integrations() == ["claude-managed-agents"] * len(events)
    assert [e["event"] for e in events] == [e["event"] for e in scenario["expected"]]
    ids: dict[str, str] = {}
    for got, want in zip(events, scenario["expected"], strict=True):
        assert stable(scenario, got["properties"]) == want["properties"], want["event"]
        label, interaction_id = want.get("interaction"), got["properties"]["interaction_id"]
        if label in ids:
            assert interaction_id == ids[label]
        elif label:
            assert interaction_id not in ids.values()
            ids[label] = interaction_id


def test_async_stream_matches_the_sync_one(analytics):
    scenario = SCENARIOS["custom_tool_pause_resume"]
    rudderstack.ai.configure(tool_breakdown=True)

    async def feed(events: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        for event in events:
            yield event

    async def main() -> None:
        for stream in scenario["streams"]:
            async for _ in atrack_session_events(
                feed(stream["events"]), session={**FIXTURE["session"], "id": "sesn_async"}, user_id="user_1"
            ):
                pass

    asyncio.run(main())
    rudderstack.ai.flush()
    assert analytics.names() == ["ai_user_prompt_created", "ai_response_received", "ai_response_received"]
    first, final = analytics.named("ai_response_received")
    assert first["properties"]["response_status"] == "paused"
    assert final["properties"]["response_status"] == "success"
    assert final["properties"]["interaction_id"] == first["properties"]["interaction_id"]


def test_reports_into_the_active_interaction_without_ending_it(analytics):
    events = SCENARIOS["two_turns"]["streams"][0]["events"]
    with ai_interaction(user_id="u"):
        for _ in track_session_events(events, session={**FIXTURE["session"], "id": "sesn_borrowed"}):
            pass
        rudderstack.ai.flush()
        assert analytics.names() == ["ai_user_prompt_created"]
    rudderstack.ai.flush()
    response = analytics.one("ai_response_received")["properties"]
    assert response["llm_call_count"] == 2
    assert response["response_status"] == "success"


def test_failing_stream_passes_events_and_ends_the_turn_as_an_error(analytics):
    events = SCENARIOS["text_turn_capture"]["streams"][0]["events"]

    def failing():
        yield from events[:3]
        raise anthropic.APIConnectionError(request=httpx2.Request("GET", "https://api.anthropic.com"))

    seen: list[dict[str, Any]] = []

    def read() -> None:
        seen.extend(track_session_events(failing(), session={**FIXTURE["session"], "id": "sesn_failing"}))

    with pytest.raises(anthropic.APIConnectionError):
        read()
    rudderstack.ai.flush()
    assert seen == events[:3]
    response = analytics.one("ai_response_received")["properties"]
    assert response["response_status"] == "error"
    assert response["error_type"] == "connection_error"


def test_invalid_capture_content_raises_at_the_call_site(analytics):
    with pytest.raises(TypeError, match="capture_content"):
        track_session_events([], capture_content={"answer": True})


def test_counts_every_tool_past_the_call_cap(analytics):
    rudderstack.ai.configure(tool_breakdown=True, limits={"max_calls_per_interaction": 2})
    at = "2026-11-16T10:00:0{}.000Z".format
    tools = [
        {
            "id": f"sevt_cap_tool_{n}",
            "type": "agent.tool_use",
            "name": "bash",
            "input": {"c": "x" * 1000},
            "processed_at": at(2),
        }
        for n in range(5)
    ]
    events = [
        {"id": "sevt_cap_1", "type": "user.message", "content": [], "processed_at": at(1)},
        *tools,
        {
            "id": "sevt_cap_2",
            "type": "session.status_idle",
            "stop_reason": {"type": "end_turn"},
            "processed_at": at(3),
        },
    ]
    for _ in track_session_events(events, session={"id": "sesn_cap"}):
        pass
    rudderstack.ai.flush()
    assert analytics.one("ai_response_received")["properties"]["tool_call_count"] == 5


def test_integral_float_tokens_count_as_in_nodejs(analytics):
    usage = {"input_tokens": 100.0, "output_tokens": 4.0}
    events = [
        {"id": "sevt_f_1", "type": "user.message", "content": [], "processed_at": "2026-11-16T10:00:01Z"},
        {"id": "sevt_f_2", "type": "span.model_request_end", "is_error": False, "model_usage": usage},
        {"id": "sevt_f_3", "type": "session.status_idle", "stop_reason": {"type": "end_turn"}},
    ]
    for _ in track_session_events(events, session={"id": "sesn_float"}):
        pass
    rudderstack.ai.flush()
    response = analytics.one("ai_response_received")["properties"]
    assert (response["total_input_tokens"], response["total_output_tokens"]) == (100, 4)


def test_closing_the_tracked_stream_closes_its_source(analytics):
    closed: list[str] = []
    events = SCENARIOS["text_turn_capture"]["streams"][0]["events"]

    def source():
        try:
            yield from events
        finally:
            closed.append("sync")

    async def asource():
        try:
            for event in events:
                yield event
        finally:
            closed.append("async")

    tracked = track_session_events(source(), session={"id": "sesn_close"})
    next(tracked)
    tracked.close()

    async def main() -> None:
        atracked = atrack_session_events(asource(), session={"id": "sesn_aclose"})
        await anext(atracked)
        await atracked.aclose()

    asyncio.run(main())
    assert closed == ["sync", "async"]


def test_sums_calls_past_the_call_cap(analytics):
    rudderstack.ai.configure(limits={"max_calls_per_interaction": 2})
    at = "2026-11-16T10:00:01.000Z"
    usage = {"input_tokens": 10, "output_tokens": 1}
    calls = [
        {
            "id": f"sevt_fold_{n}",
            "type": "span.model_request_end",
            "is_error": False,
            "model_usage": usage,
            "processed_at": at,
        }
        for n in range(5)
    ]
    events = [
        {"id": "sevt_fold_u", "type": "user.message", "content": [], "processed_at": at},
        *calls,
        {
            "id": "sevt_fold_i",
            "type": "session.status_idle",
            "stop_reason": {"type": "end_turn"},
            "processed_at": at,
        },
    ]
    for _ in track_session_events(events, session={"id": "sesn_fold"}):
        pass
    rudderstack.ai.flush()
    response = analytics.one("ai_response_received")["properties"]
    assert (response["llm_call_count"], response["total_input_tokens"], response["total_output_tokens"]) == (
        5,
        50,
        5,
    )


def test_tracks_nothing_inside_the_sdks_own_work(analytics):
    events = SCENARIOS["text_turn_capture"]["streams"][0]["events"]

    async def asource():
        for event in events:
            yield event

    async def main() -> None:
        with suppress_tracking():
            async for _ in atrack_session_events(asource(), session={"id": "sesn_asuppressed"}):
                pass

    with suppress_tracking():
        for _ in track_session_events(events, session={"id": "sesn_suppressed"}):
            pass
    asyncio.run(main())
    rudderstack.ai.flush()
    assert analytics.names() == []


def test_closing_before_the_first_read_closes_the_source(analytics):
    class Stream:
        closed = False

        def __iter__(self):
            return iter([])

        def close(self) -> None:
            self.closed = True

    class AsyncStream:
        closed = False

        def __aiter__(self):
            raise AssertionError("never read")

        async def close(self) -> None:
            self.closed = True

    stream, astream = Stream(), AsyncStream()
    tracked = track_session_events(stream, session={"id": "sesn_unread"})
    tracked.close()  # type: ignore[attr-defined]

    async def main() -> None:
        atracked = atrack_session_events(astream, session={"id": "sesn_aunread"})
        await atracked.aclose()  # type: ignore[attr-defined]

    asyncio.run(main())
    assert (stream.closed, astream.closed) == (True, True)
    assert list(tracked) == []


def test_keeps_a_turn_in_the_answer_it_opened_in(analytics):
    events = SCENARIOS["text_turn_capture"]["streams"][0]["events"]
    tracked = track_session_events(events, session={"id": "sesn_owner"})
    next(tracked)
    next(tracked)
    with ai_interaction(user_id="caller") as caller:
        for _ in tracked:
            pass
        caller.end(status="success")
    rudderstack.ai.flush()
    responses = [e["properties"] for e in analytics.events if e["event"] == "ai_response_received"]
    assert [r["llm_call_count"] for r in responses] == [1, 0]


def test_prices_each_call_past_the_call_cap_on_its_own(analytics):
    rudderstack.ai.configure(limits={"max_calls_per_interaction": 2})
    register_price(
        "claude-long",
        provider="anthropic",
        input_per_mtok=1,
        output_per_mtok=1,
        long_context={"threshold_tokens": 200_000, "input_per_mtok": 2, "output_per_mtok": 2},
    )
    at = "2026-11-16T10:00:01.000Z"
    calls = [
        {
            "id": f"sevt_long_{n}",
            "type": "span.model_request_end",
            "is_error": False,
            "model_usage": {"input_tokens": 150_000, "output_tokens": 0},
            "processed_at": at,
        }
        for n in range(5)
    ]
    events = [
        {"id": "sevt_long_u", "type": "user.message", "content": [], "processed_at": at},
        *calls,
        {
            "id": "sevt_long_i",
            "type": "session.status_idle",
            "stop_reason": {"type": "end_turn"},
            "processed_at": at,
        },
    ]
    for _ in track_session_events(events, session={"id": "sesn_long"}, model="claude-long"):
        pass
    rudderstack.ai.flush()
    response = analytics.one("ai_response_received")["properties"]
    assert (response["llm_call_count"], response["total_cost_usd"]) == (5, 0.75)


def test_settles_tools_recorded_past_the_call_cap(analytics):
    rudderstack.ai.configure(tool_breakdown=True, limits={"max_calls_per_interaction": 2})
    at = "2026-11-16T10:00:0{}.000Z".format
    uses = [
        {
            "id": f"sevt_spill_t{n}",
            "type": "agent.tool_use",
            "name": "bash",
            "input": {},
            "processed_at": at(1),
        }
        for n in range(3)
    ]
    results = [
        {
            "id": f"sevt_spill_r{n}",
            "type": "agent.tool_result",
            "tool_use_id": f"sevt_spill_t{n}",
            "is_error": n == 0,
            "processed_at": at(2),
        }
        for n in range(3)
    ]
    events = [
        {"id": "sevt_spill_u", "type": "user.message", "content": [], "processed_at": at(1)},
        *uses,
        *results,
        {
            "id": "sevt_spill_i",
            "type": "session.status_idle",
            "stop_reason": {"type": "end_turn"},
            "processed_at": at(3),
        },
    ]
    for _ in track_session_events(events, session={"id": "sesn_spill"}):
        pass
    rudderstack.ai.flush()
    response = analytics.one("ai_response_received")["properties"]
    assert response["tool_call_count"] == 3
    assert (response["tool_breakdown"][0]["call_count"], response["tool_breakdown"][0]["error_count"]) == (
        3,
        1,
    )


def test_id_less_tools_expose_no_local_id(analytics):
    rudderstack.ai.configure(capture_content=True)
    at = "2026-11-16T10:00:01.000Z"
    events = [
        {"id": "sevt_noid_u", "type": "user.message", "content": [], "processed_at": at},
        {"type": "agent.tool_use", "name": "bash", "input": {}, "processed_at": at},
        {
            "id": "sevt_noid_i",
            "type": "session.status_idle",
            "stop_reason": {"type": "end_turn"},
            "processed_at": at,
        },
    ]
    for _ in track_session_events(events, session={"id": "sesn_noid"}):
        pass
    rudderstack.ai.flush()
    assert "local:" not in json.dumps(analytics.events)


def test_keeps_a_resumed_segment_read_from_history_to_its_own_latency(analytics, monkeypatch):
    first, second = SCENARIOS["custom_tool_pause_resume"]["streams"]
    session = {"id": "sesn_history", "agent": {"model": "claude-haiku-5-5"}}
    for _ in track_session_events(first["events"], session=session):
        pass
    _shift_clock(monkeypatch, 60.0)
    for _ in track_session_events(second["events"], session=session):
        pass
    monkeypatch.undo()
    rudderstack.ai.flush()
    final = [e["properties"] for e in analytics.events if e["event"] == "ai_response_received"][-1]
    # The segment ran 610 ms on the server (01.810 -> 02.420); the rest of the minute was paused. Real time
    # spent reading adds to either, so only the lower bounds are exact.
    assert 605 <= final["latency_ms"] <= 610 + 1000
    assert 60_000 - 610 - 5 <= final["total_paused_ms"] <= 60_000 - 610 + 1000


def _model_calls(prefix: str, count: int) -> list[dict[str, Any]]:
    return [
        {
            "id": f"sevt_{prefix}_{n}",
            "type": "span.model_request_end",
            "is_error": False,
            "model_usage": {"input_tokens": 1, "output_tokens": 1},
            "processed_at": f"2026-11-16T10:00:0{n}.000Z",
        }
        for n in range(1, count + 1)
    ]


def test_waits_for_the_event_being_read_when_a_hook_closes_the_stream(analytics, monkeypatch):
    rudderstack.ai.configure(limits={"max_calls_per_interaction": 2})
    user = {
        "id": "sevt_hook_u",
        "type": "user.message",
        "content": [],
        "processed_at": "2026-11-16T10:00:00.000Z",
    }
    tracked = track_session_events([user, *_model_calls("hook", 3)], session={"id": "sesn_hook_close"})
    track = analytics.client.track

    def hooked(*args: Any, **kwargs: Any) -> Any:
        result = track(*args, **kwargs)
        if "ai_user_prompt_created" in (*args, *kwargs.values()):
            tracked.close()  # the spill at the second call opens the answer: its prompt hook stops reading
        return result

    monkeypatch.setattr(analytics.client, "track", hooked)
    for _ in tracked:
        pass
    rudderstack.ai.flush()
    responses = [e["properties"] for e in analytics.named("ai_response_received")]
    assert len(responses) == 1
    assert (responses[0]["response_status"], responses[0]["llm_call_count"]) == ("cancelled", 2)


class _ThrowingSession:
    @property
    def id(self) -> str:
        raise RuntimeError("getter failed")

    def model_dump(self) -> dict[str, Any]:
        raise RuntimeError("model_dump failed")


def test_leaves_the_events_untracked_when_an_option_getter_throws(analytics):
    events = SCENARIOS["text_turn_capture"]["streams"][0]["events"]
    assert list(track_session_events(events, session=_ThrowingSession())) == events

    async def read() -> list[dict[str, Any]]:
        async def feed() -> AsyncIterator[dict[str, Any]]:
            for event in events:
                yield event

        return [e async for e in atrack_session_events(feed(), session=_ThrowingSession())]

    assert asyncio.run(read()) == events
    rudderstack.ai.flush()
    assert analytics.events == []


def test_keeps_a_waiting_tool_out_of_a_spill_so_the_resumed_segment_counts_it(analytics):
    rudderstack.ai.configure(tool_breakdown=True, limits={"max_calls_per_interaction": 1})
    first, second = SCENARIOS["custom_tool_error_after_resume"]["streams"]
    session = {"id": "sesn_spill_pause", "agent": {"model": "claude-haiku-5-5"}}
    for stream in (first, second):
        for _ in track_session_events(stream["events"], session=session):
            pass
    rudderstack.ai.flush()
    responses = [e["properties"] for e in analytics.named("ai_response_received")]
    assert [r["tool_call_count"] for r in responses] == [0, 1]
    (breakdown,) = responses[1]["tool_breakdown"]
    assert (breakdown["call_count"], breakdown["error_count"], breakdown["duration_ms"]) == (1, 1, 1600)


def test_keeps_a_history_turns_latency_after_a_spill(analytics):
    rudderstack.ai.configure(limits={"max_calls_per_interaction": 2})
    at = "2026-11-16T10:00:0{}.000Z".format
    events = [
        {"id": "sevt_hist_u", "type": "user.message", "content": [], "processed_at": at(0)},
        *_model_calls("hist", 5),
        {
            "id": "sevt_hist_i",
            "type": "session.status_idle",
            "stop_reason": {"type": "end_turn"},
            "processed_at": at(6),
        },
    ]
    for _ in track_session_events(events, session={"id": "sesn_hist_spill"}):
        pass
    rudderstack.ai.flush()
    assert 5990 <= analytics.one("ai_response_received")["properties"]["latency_ms"] < 6500


def test_keeps_a_resumed_history_segments_latency_after_a_spill(analytics, monkeypatch):
    rudderstack.ai.configure(limits={"max_calls_per_interaction": 1})
    first, second = SCENARIOS["custom_tool_pause_resume"]["streams"]
    session = {"id": "sesn_hist_resume_spill", "agent": {"model": "claude-haiku-5-5"}}
    for _ in track_session_events(first["events"], session=session):
        pass
    _shift_clock(monkeypatch, 60.0)
    for _ in track_session_events(second["events"], session=session):
        pass
    monkeypatch.undo()
    rudderstack.ai.flush()
    final = [e["properties"] for e in analytics.events if e["event"] == "ai_response_received"][-1]
    # Real reading time adds to either figure, so only the lower bounds are exact.
    assert 605 <= final["latency_ms"] <= 610 + 1000
    assert 60_000 - 610 - 5 <= final["total_paused_ms"] <= 60_000 - 610 + 1000


def test_ends_a_turn_the_apps_own_exception_stopped_as_app_error(analytics):
    events = SCENARIOS["text_turn_capture"]["streams"][0]["events"]

    def failing():
        yield from events[:3]
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        for _ in track_session_events(failing(), session={"id": "sesn_app_error"}):
            pass
    rudderstack.ai.flush()
    response = analytics.one("ai_response_received")["properties"]
    assert (response["response_status"], response["error_type"]) == ("error", "app_error")


def test_keeps_a_turn_in_the_ai_context_it_opened_in(analytics, make_client):
    client_a, client_b = make_client(), make_client()
    events = SCENARIOS["text_turn_capture"]["streams"][0]["events"]
    tracked = track_session_events(events, session={"id": "sesn_context"})
    with ai_context(user_id="a", analytics=client_a.client):
        next(tracked)
        next(tracked)
    with ai_context(user_id="b", analytics=client_b.client):
        for _ in tracked:
            pass
    rudderstack.ai.flush()
    assert client_a.names() == ["ai_user_prompt_created", "ai_response_received"]
    assert [e["userId"] for e in client_a.events] == ["a", "a"]
    assert client_b.events == []


def test_async_keeps_a_turn_in_the_ai_context_it_opened_in(analytics, make_client):
    client_a, client_b = make_client(), make_client()
    events = SCENARIOS["text_turn_capture"]["streams"][0]["events"]

    async def feed() -> AsyncIterator[dict[str, Any]]:
        for event in events:
            yield event

    async def main() -> None:
        tracked = atrack_session_events(feed(), session={"id": "sesn_context_async"})

        async def first() -> None:
            with ai_context(user_id="a", analytics=client_a.client):
                await anext(tracked)
                await anext(tracked)

        async def rest() -> None:
            with ai_context(user_id="b", analytics=client_b.client):
                async for _ in tracked:
                    pass

        await asyncio.create_task(first())
        await asyncio.create_task(rest())

    asyncio.run(main())
    rudderstack.ai.flush()
    assert client_a.names() == ["ai_user_prompt_created", "ai_response_received"]
    assert [e["userId"] for e in client_a.events] == ["a", "a"]
    assert client_b.events == []


def test_records_a_borrowed_answers_work_as_it_arrives_so_the_callers_pause_holds_it(analytics):
    rudderstack.ai.configure(tool_breakdown=True)
    source = SCENARIOS["custom_tool_pause_resume"]["streams"][0]["events"]
    # running, user, request start, request end, tool use: the idle is never read.
    tracked = track_session_events(source[:5], session={**FIXTURE["session"], "id": "sesn_borrowed_pause"})
    with ai_interaction(user_id="u") as interaction:
        for _ in range(5):
            next(tracked)
        snapshot = interaction.pause()
        tracked.close()
    rudderstack.ai.flush()
    (paused,) = [e["properties"] for e in analytics.named("ai_response_received")]
    assert paused["response_status"] == "paused"
    # The custom tool waits on the app: it counts in the segment that resumes the pause.
    assert (paused["llm_call_count"], paused["tool_call_count"]) == (1, 0)
    assert (paused["total_input_tokens"], paused["total_output_tokens"]) == (30, 8)
    # The paused segment holds the call; restoring the snapshot counts nothing twice.
    resumed = start_interaction(resume=snapshot)
    resumed.end(status="success")
    rudderstack.ai.flush()
    last = analytics.named("ai_response_received")[-1]["properties"]
    assert (last["llm_call_count"], last["tool_call_count"], last["total_input_tokens"]) == (0, 1, 0)


@pytest.mark.parametrize(
    "ending",
    [
        {"type": "session.status_idle", "stop_reason": {"type": "budget_reached"}},
        {"type": "session.status_terminated"},
        {"type": "session.deleted"},
    ],
)
def test_opens_a_turn_for_an_ending_event_right_after_running(analytics, ending):
    events = [
        {"id": "e1", "type": "session.status_running", "processed_at": "2026-11-16T10:00:00.000Z"},
        {"id": "e2", "processed_at": "2026-11-16T10:00:01.000Z", **ending},
    ]
    for _ in track_session_events(events, session={"id": f"sesn_empty_{ending['type']}"}):
        pass
    rudderstack.ai.flush()
    assert analytics.names()[-1] == "ai_response_received"
    assert len(analytics.named("ai_response_received")) == 1


_RUNNING_ONLY = {"id": "e_run", "type": "session.status_running", "processed_at": "2026-11-16T10:00:01.000Z"}


def test_ends_the_turn_of_a_running_session_whose_stream_stops_before_any_other_event(analytics):
    for _ in track_session_events([_RUNNING_ONLY], session={"id": "sesn_only_eof"}):
        pass

    def failing() -> Iterator[dict[str, Any]]:
        yield {**_RUNNING_ONLY, "id": "e_run2"}
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        for _ in track_session_events(failing(), session={"id": "sesn_only_fail"}):
            pass
    rudderstack.ai.flush()
    assert [
        (e["properties"]["response_status"], e["properties"]["error_type"])
        for e in analytics.named("ai_response_received")
    ] == [("cancelled", "cancelled"), ("error", "app_error")]


def test_async_ends_the_turn_of_a_running_session_whose_stream_stops_before_any_other_event(analytics):
    async def eof() -> AsyncIterator[dict[str, Any]]:
        yield _RUNNING_ONLY

    async def failing() -> AsyncIterator[dict[str, Any]]:
        yield {**_RUNNING_ONLY, "id": "e_run2"}
        raise RuntimeError("boom")

    async def main() -> None:
        async for _ in atrack_session_events(eof(), session={"id": "sesn_aonly_eof"}):
            pass
        with pytest.raises(RuntimeError, match="boom"):
            async for _ in atrack_session_events(failing(), session={"id": "sesn_aonly_fail"}):
                pass

    asyncio.run(main())
    rudderstack.ai.flush()
    assert [
        (e["properties"]["response_status"], e["properties"]["error_type"])
        for e in analytics.named("ai_response_received")
    ] == [("cancelled", "cancelled"), ("error", "app_error")]


@pytest.mark.parametrize("how", ["pause", "end"])
def test_keeps_primary_model_when_the_caller_stops_right_after_a_grader_cycle(analytics, how):
    events = SCENARIOS["grader_then_failed_call"]["streams"][0]["events"]
    before_idle = [e for e in events if e["type"] != "session.status_idle"]
    with ai_interaction(user_id="u") as caller:
        for _ in track_session_events(
            before_idle, session={**FIXTURE["session"], "id": f"sesn_grader_{how}"}
        ):
            pass
        if how == "pause":
            caller.pause()
        else:
            caller.end(status="success")
    rudderstack.ai.flush()
    (response,) = [e["properties"] for e in analytics.named("ai_response_received")]
    assert response["primary_model"] == "claude-haiku-5-5"


def test_gives_a_spilled_denial_its_wait_and_a_refused_tool_none(analytics):
    rudderstack.ai.configure(tool_breakdown=True, limits={"max_calls_per_interaction": 1})
    first, second = SCENARIOS["denied_after_wait"]["streams"]
    session = {"id": "sesn_denied_spill", "agent": {"model": "claude-haiku-5-5"}}
    for stream in (first, second):
        for _ in track_session_events(stream["events"], session=session):
            pass
    rudderstack.ai.flush()
    last = [e["properties"] for e in analytics.named("ai_response_received")][-1]
    (breakdown,) = last["tool_breakdown"]
    assert breakdown["error_types"] == {"denied": 1}
    assert breakdown["duration_ms"] == 10_000


def test_gives_a_tool_the_permission_policy_refused_up_front_no_duration(analytics):
    rudderstack.ai.configure(tool_breakdown=True)
    at = "2026-11-16T10:00:0{}.000Z".format
    events = [
        {"id": "e1", "type": "session.status_running", "processed_at": at(0)},
        {"id": "e2", "type": "user.message", "processed_at": at(1), "content": []},
        {
            "id": "e3",
            "type": "agent.tool_use",
            "processed_at": at(2),
            "name": "bash",
            "evaluated_permission": "deny",
        },
        {
            "id": "e4",
            "type": "session.status_idle",
            "processed_at": at(3),
            "stop_reason": {"type": "end_turn"},
        },
    ]
    for _ in track_session_events(events, session={"id": "sesn_refused"}):
        pass
    rudderstack.ai.flush()
    assert analytics.one("ai_response_received")["properties"]["tool_breakdown"] == [
        {"tool_name": "bash", "call_count": 1, "error_count": 1, "error_types": {"denied": 1}}
    ]


async def _afeed(events: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
    for event in events:
        yield event


def _sse(event: dict[str, Any]) -> bytes:
    return f"event: message\ndata: {json.dumps(event)}\n\n".encode()


_WAITING_USER = {
    "id": "sevt_wait_u",
    "type": "user.message",
    "content": [],
    "processed_at": "2026-11-16T10:00:00.000Z",
}


class _WaitingBody(httpx2.SyncByteStream):
    """An SSE body that sends one event, then waits like a socket read until the response closes."""

    def __init__(self) -> None:
        self.reading = threading.Event()
        self.closed = threading.Event()

    def __iter__(self) -> Iterator[bytes]:
        yield _sse(_WAITING_USER)
        self.reading.set()
        self.closed.wait(10)

    def close(self) -> None:
        self.closed.set()


class _AsyncWaitingBody(httpx2.AsyncByteStream):
    """Async :class:`_WaitingBody`."""

    def __init__(self) -> None:
        self.reading = asyncio.Event()
        self.closed = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield _sse(_WAITING_USER)
        self.reading.set()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self.closed.wait(), 10)

    async def aclose(self) -> None:
        self.closed.set()


def _waiting_response(body: httpx2.SyncByteStream | httpx2.AsyncByteStream) -> httpx2.MockTransport:
    return httpx2.MockTransport(
        lambda _: httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=body)
    )


def test_closing_from_another_thread_while_a_read_waits_on_an_sdk_stream_releases_it(analytics):
    errors: list[Any] = []
    rudderstack.ai.configure(on_error=lambda *args: errors.append(args))
    body = _WaitingBody()
    client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=_waiting_response(body)))
    stream = client.beta.sessions.events.stream("sesn_wait")
    tracked = track_session_events(stream, session={"id": "sesn_wait"})
    next(tracked)
    with ThreadPoolExecutor(2) as pool:
        rest = pool.submit(list, tracked)
        assert body.reading.wait(5)
        pool.submit(tracked.close).result(timeout=5)  # type: ignore[attr-defined]  # does not wait for the read
        assert rest.result(timeout=5) == []  # closing the SDK stream's response ends the read
    rudderstack.ai.flush()
    assert errors == []  # the running iterator is left to the closed response, not reported
    assert analytics.names() == ["ai_user_prompt_created", "ai_response_received"]
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "cancelled"


def test_aclosing_while_a_read_waits_on_an_sdk_stream_releases_it(analytics):
    errors: list[Any] = []
    rudderstack.ai.configure(on_error=lambda *args: errors.append(args))

    async def main() -> list[Any]:
        body = _AsyncWaitingBody()
        client = anthropic.AsyncAnthropic(
            api_key="test", http_client=httpx2.AsyncClient(transport=_waiting_response(body))
        )
        stream = await client.beta.sessions.events.stream("sesn_await")
        tracked = atrack_session_events(stream, session={"id": "sesn_await"})
        await anext(tracked)

        async def drain() -> list[Any]:
            return [event async for event in tracked]

        rest = asyncio.create_task(drain())
        await body.reading.wait()
        await asyncio.wait_for(tracked.aclose(), 5)  # type: ignore[attr-defined]  # does not wait for the read
        return await asyncio.wait_for(rest, 5)  # closing the SDK stream's response ends the read

    assert asyncio.run(main()) == []
    rudderstack.ai.flush()
    assert errors == []
    assert analytics.names() == ["ai_user_prompt_created", "ai_response_received"]
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "cancelled"


def test_settles_tools_across_a_reconnect_in_the_same_caller_interaction(analytics):
    rudderstack.ai.configure(tool_breakdown=True)
    streams = [s["events"] for s in SCENARIOS["custom_tool_error_after_resume"]["streams"]]
    model = {"model": "claude-haiku-5-5"}
    with ai_interaction(user_id="u") as caller:
        for events in streams:
            for _ in track_session_events(events, session={"id": "sesn_borrowed_reconnect", "agent": model}):
                pass
        caller.end(status="success")

    async def main() -> None:
        with ai_interaction(user_id="u") as caller:
            for events in streams:
                session = {"id": "sesn_borrowed_reconnect_async", "agent": model}
                async for _ in atrack_session_events(_afeed(events), session=session):
                    pass
            caller.end(status="success")

    asyncio.run(main())
    rudderstack.ai.flush()
    responses = [e["properties"] for e in analytics.named("ai_response_received")]
    assert len(responses) == 2
    for response in responses:
        (breakdown,) = response["tool_breakdown"]
        assert (breakdown["call_count"], breakdown["error_count"], breakdown["duration_ms"]) == (1, 1, 1600)


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("explicit", [False, True], ids=["ambient", "explicit"])
def test_resumes_a_paused_answer_read_inside_another_callers_interaction_as_itself(
    analytics, explicit, is_async
):
    rudderstack.ai.configure(tool_breakdown=True)
    streams = [s["events"] for s in SCENARIOS["custom_tool_pause_resume"]["streams"]]
    session = {**FIXTURE["session"], "id": f"sesn_resume_owner_{explicit}_{is_async}"}

    def read(events: list[dict[str, Any]], options: dict[str, Any]) -> None:
        if is_async:

            async def main() -> None:
                async for _ in atrack_session_events(_afeed(events), **options):
                    pass

            asyncio.run(main())
        else:
            for _ in track_session_events(events, **options):
                pass

    with ai_context(user_id="owner"):
        read(streams[0], {"session": session})
    with ai_interaction(user_id="other", emit_prompt=False) as caller:
        # Why: an explicit interaction and an ambient one must both leave the paused answer's turn alone.
        read(streams[1], {"session": session, **({"interaction": caller} if explicit else {})})
        caller.end(status="success")
    rudderstack.ai.flush()
    responses = analytics.named("ai_response_received")
    own = [r for r in responses if r["userId"] == "owner"]
    assert [r["properties"]["response_status"] for r in own] == ["paused", "success"]
    assert len({r["properties"]["interaction_id"] for r in own}) == 1
    assert [r["properties"]["tool_call_count"] for r in own] == [0, 1]
    assert [r["properties"]["tool_call_count"] for r in responses if r["userId"] == "other"] == [0]


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_keeps_the_options_nested_objects_as_they_were_when_the_stream_was_wrapped(analytics, is_async):
    rudderstack.ai.configure(identity_from_cookies=True)
    events = SCENARIOS["text_turn_capture"]["streams"][0]["events"]
    capture_content = {"default": False}
    cookies = {"rl_anonymous_id": "%22original%22"}
    attachment_types = ["image"]
    options: dict[str, Any] = {
        "session": {"id": f"sesn_nested_options_{is_async}"},
        "capture_content": capture_content,
        "cookies": cookies,
        "attachment_count": 1,
        "attachment_types": attachment_types,
    }
    tracked = (
        atrack_session_events(_afeed(events), **options)
        if is_async
        else track_session_events(events, **options)
    )
    capture_content["default"] = True
    cookies["rl_anonymous_id"] = "%22later%22"
    attachment_types[0] = "audio"
    if is_async:

        async def drain() -> None:
            async for _ in tracked:  # type: ignore[union-attr]
                pass

        asyncio.run(drain())
    else:
        for _ in tracked:  # type: ignore[union-attr]
            pass
    rudderstack.ai.flush()
    assert [e["anonymousId"] for e in analytics.events] == ["original", "original"]
    assert analytics.named("ai_user_prompt_created")[0]["properties"]["attachment_types"] == ["image"]
    response = analytics.named("ai_response_received")[0]["properties"]
    assert "prompt_text" not in response and "response_text" not in response


def _drain(tracked: Any, is_async: bool) -> None:
    if is_async:

        async def drain() -> None:
            async for _ in tracked:
                pass

        asyncio.run(drain())
    else:
        for _ in tracked:
            pass


def _wrap(events: list[dict[str, Any]], is_async: bool, **options: Any) -> Any:
    if is_async:
        return atrack_session_events(_afeed(events), **options)
    return track_session_events(events, **options)


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("cookies", MappingProxyType({"rl_anonymous_id": "%22cookie%22"})),
        ("context", MappingProxyType({"plan": MappingProxyType({"tier": "pro"})})),
        ("capture_content", MappingProxyType({"default": False})),
    ],
    ids=["cookies", "context", "capture_content"],
)
def test_accepts_immutable_option_mappings(analytics, is_async, option, value):
    rudderstack.ai.configure(identity_from_cookies=True)
    events = SCENARIOS["text_turn_capture"]["streams"][0]["events"]
    session = {"id": f"sesn_immutable_{option}_{is_async}_{id(value)}"}
    _drain(_wrap(events, is_async, session=session, **{option: value}), is_async)
    rudderstack.ai.flush()
    assert len(analytics.named("ai_response_received")) == 1


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("integration", ["claude-managed-agents", "custom-adapter"])
def test_keeps_a_given_integration_option(analytics, is_async, integration):
    events = SCENARIOS["text_turn_capture"]["streams"][0]["events"]
    session = {"id": f"sesn_integration_{integration}_{is_async}"}
    _drain(_wrap(events, is_async, session=session, integration=integration), is_async)
    rudderstack.ai.flush()
    responses = analytics.named("ai_response_received")
    assert len(responses) == 1
    assert responses[0]["context"]["wrapperLibrary"]["integration"] == integration


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("last", "fields"),
    [
        ("session.status_running", {}),
        ("session.status_rescheduled", {}),
        (
            "session.error",
            {"error": {"type": "unknown_error", "message": "x", "retry_status": {"type": "terminal"}}},
        ),
    ],
)
def test_keeps_server_latency_up_to_a_last_event(analytics, is_async, last, fields):
    def at(ms: int) -> str:
        return (
            (datetime(2026, 11, 16, 10, tzinfo=UTC) + timedelta(milliseconds=ms))
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )

    events = [
        {"id": "sevt_last_r", "type": "session.status_running", "processed_at": at(0)},
        {"id": "sevt_last_u", "type": "user.message", "content": [], "processed_at": at(0)},
        {"id": "sevt_last_s", "type": "span.model_request_start", "processed_at": at(1000)},
        {"id": "sevt_last_x", "type": last, **fields, "processed_at": at(3000)},
    ]
    _drain(_wrap(events, is_async, session={"id": f"sesn_last_{last}_{is_async}"}), is_async)
    rudderstack.ai.flush()
    # Real time spent reading adds a little to the 3000 ms the events span.
    assert 3000 <= analytics.named("ai_response_received")[0]["properties"]["latency_ms"] < 3500


_LATE_USER = {"id": "sevt_late_u", "type": "user.message", "content": []}
_LATE_CALL = {
    "id": "sevt_late_c",
    "type": "span.model_request_end",
    "is_error": False,
    "model_usage": {"input_tokens": 1, "output_tokens": 1},
}


def test_opens_no_answer_for_a_read_that_resolves_after_close(analytics):
    rudderstack.ai.configure(limits={"max_calls_per_interaction": 1})
    reading, gate = threading.Event(), threading.Event()

    def source() -> Iterator[dict[str, Any]]:
        yield {**_LATE_USER}
        reading.set()
        gate.wait(10)
        yield {**_LATE_CALL}

    tracked = track_session_events(source(), session={"id": "sesn_late_read"})
    next(tracked)
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(next, tracked)
        assert reading.wait(5)
        tracked.close()  # type: ignore[attr-defined]
        gate.set()
        assert pending.result(timeout=5)["id"] == "sevt_late_c"  # passed on, unobserved
    rudderstack.ai.flush()
    assert analytics.names() == ["ai_user_prompt_created", "ai_response_received"]


def test_async_opens_no_answer_for_a_read_that_resolves_after_close(analytics):
    rudderstack.ai.configure(limits={"max_calls_per_interaction": 1})

    async def main() -> dict[str, Any]:
        reading, gate = asyncio.Event(), asyncio.Event()

        async def source() -> AsyncIterator[dict[str, Any]]:
            yield {**_LATE_USER, "id": "sevt_alate_u"}
            reading.set()
            await gate.wait()
            yield {**_LATE_CALL, "id": "sevt_alate_c"}

        tracked = atrack_session_events(source(), session={"id": "sesn_alate_read"})
        await anext(tracked)
        pending = asyncio.ensure_future(anext(tracked))
        await reading.wait()
        await tracked.aclose()  # type: ignore[attr-defined]
        gate.set()
        return await asyncio.wait_for(pending, 5)

    assert asyncio.run(main())["id"] == "sevt_alate_c"  # passed on, unobserved
    rudderstack.ai.flush()
    assert analytics.names() == ["ai_user_prompt_created", "ai_response_received"]


def test_ends_a_turn_a_stream_timeout_stopped_with_the_timeout_status(analytics):
    events = SCENARIOS["text_turn_capture"]["streams"][0]["events"]

    def timeout() -> anthropic.APITimeoutError:
        return anthropic.APITimeoutError(request=httpx2.Request("GET", "https://api.anthropic.com"))

    def failing() -> Iterator[dict[str, Any]]:
        yield from events[:3]
        raise timeout()

    async def afailing() -> AsyncIterator[dict[str, Any]]:
        async for event in _afeed(events[:3]):
            yield event
        raise timeout()

    async def aread() -> None:
        async for _ in atrack_session_events(afailing(), session={"id": "sesn_atimeout"}):
            pass

    with pytest.raises(anthropic.APITimeoutError):
        for _ in track_session_events(failing(), session={"id": "sesn_timeout"}):
            pass
    with pytest.raises(anthropic.APITimeoutError):
        asyncio.run(aread())
    rudderstack.ai.flush()
    responses = [e["properties"] for e in analytics.named("ai_response_received")]
    assert [(r["response_status"], r["error_type"]) for r in responses] == [("timeout", "timeout")] * 2


def test_backdates_a_segment_restored_from_a_snapshot_like_one_resumed_in_process(analytics, monkeypatch):
    first = start_interaction(user_id="u")
    snapshot = json.loads(json.dumps(first.pause()))
    clock = _shift_clock(monkeypatch, 60.0)
    restored = start_interaction(user_id="u", resume=snapshot)
    restored._backdate(clock.time_ns() - 10 * 10**9)
    restored.end(status="success")
    monkeypatch.undo()
    rudderstack.ai.flush()
    final = analytics.named("ai_response_received")[-1]["properties"]
    # Real time between the calls adds to either figure, so only the lower bounds are exact.
    assert 10_000 <= final["latency_ms"] <= 10_000 + 1000
    assert 50_000 - 5 <= final["total_paused_ms"] <= 50_000 + 1000


def test_keeps_at_most_max_map_entries_event_ids_for_the_whole_process(analytics):
    events = SCENARIOS["text_turn_capture"]["streams"][0]["events"]
    # One session's events fit; a second session's push the first one's oldest out.
    rudderstack.ai.configure(limits={"max_map_entries": len(events) + 2})
    for session_id in ("sesn_ids_a", "sesn_ids_b", "sesn_ids_a"):
        for _ in track_session_events(events, session={"id": session_id}):
            pass
    rudderstack.ai.flush()
    assert len([e for e in analytics.events if e["event"] == "ai_response_received"]) == 3


def test_ends_a_turn_whose_stream_ended_after_a_terminal_session_error_as_that_error(analytics):
    first, second = (s["events"] for s in SCENARIOS["paused_then_error"]["streams"])
    terminal = [e for e in second if e["type"] == "session.error"]
    # Fresh: the error ends the stream mid-turn. Resumed: a paused session's later stream.
    for _ in track_session_events([*first[:2], *terminal], session={"id": "sesn_eof_fresh"}):
        pass
    for events in (first, terminal):
        for _ in track_session_events(events, session={"id": "sesn_eof_resumed"}):
            pass
    rudderstack.ai.flush()
    responses = [e["properties"] for e in analytics.named("ai_response_received")]
    assert [(r["response_status"], r.get("error_type")) for r in responses] == [
        ("error", "connection_error"),
        ("paused", None),
        ("error", "connection_error"),
    ]


def test_keeps_a_history_turns_latency_when_the_reader_falls_behind_after_a_spill(analytics, monkeypatch):
    rudderstack.ai.configure(limits={"max_calls_per_interaction": 1})
    at = "2026-11-16T10:00:0{}.000Z".format

    def stalled() -> Iterator[dict[str, Any]]:
        yield {"id": "sevt_stall_u", "type": "user.message", "content": [], "processed_at": at(0)}
        yield from _model_calls("stall", 1)
        _shift_clock(monkeypatch, 60.0)  # the app reads the rest a minute later
        yield {
            "id": "sevt_stall_i",
            "type": "session.status_idle",
            "stop_reason": {"type": "end_turn"},
            "processed_at": at(2),
        }

    for _ in track_session_events(stalled(), session={"id": "sesn_stall"}):
        pass
    monkeypatch.undo()
    rudderstack.ai.flush()
    # The turn ran 2 s on the server; real reading time adds to it, so only the lower bound is exact.
    assert 2000 - 5 <= analytics.one("ai_response_received")["properties"]["latency_ms"] <= 2000 + 1000


def test_closes_the_source_once_after_it_ended_or_failed(analytics):
    closed: list[str] = []

    class Source:
        def __init__(self, name: str, fail: bool) -> None:
            self.name, self.fail = name, fail

        def __iter__(self):
            return self

        def __next__(self):
            if self.fail:
                raise RuntimeError("read failed")
            raise StopIteration

        def close(self) -> None:
            closed.append(self.name)

    class AsyncSource(Source):
        def __aiter__(self):
            return self

        async def __anext__(self):
            if self.fail:
                raise RuntimeError("read failed")
            raise StopAsyncIteration

        async def aclose(self) -> None:
            closed.append(self.name)

    ended = track_session_events(Source("ended", False), session={"id": "sesn_eof_close"})
    assert list(ended) == []
    ended.close()  # type: ignore[attr-defined]
    ended.close()  # type: ignore[attr-defined]
    failed = track_session_events(Source("failed", True), session={"id": "sesn_fail_close"})
    with pytest.raises(RuntimeError):
        next(failed)
    failed.close()  # type: ignore[attr-defined]

    async def main() -> None:
        aended = atrack_session_events(AsyncSource("aended", False), session={"id": "sesn_eof_aclose"})
        assert [e async for e in aended] == []
        await aended.aclose()  # type: ignore[attr-defined]
        await aended.aclose()  # type: ignore[attr-defined]

    asyncio.run(main())
    assert closed == ["ended", "failed", "aended"]


def _echo_stream() -> list[dict[str, Any]]:
    at = "2026-11-16T10:00:0{}.000Z".format
    return [
        {"id": "sevt_echo_u", "type": "user.message", "content": [], "processed_at": at(3)},
        {"id": "sevt_echo_r", "type": "session.status_running", "processed_at": at(3)},
        {
            "id": "sevt_echo_c",
            "type": "span.model_request_end",
            "is_error": False,
            "model_usage": {"input_tokens": 1, "output_tokens": 1},
            "processed_at": at(4),
        },
        {
            "id": "sevt_echo_i",
            "type": "session.status_idle",
            "stop_reason": {"type": "end_turn"},
            "processed_at": at(5),
        },
    ]


def _assert_prompt_ended_pause(analytics) -> None:
    rudderstack.ai.flush()
    responses = [e["properties"] for e in analytics.named("ai_response_received")]
    assert len(analytics.named("ai_user_prompt_created")) == 2
    assert len({r["interaction_id"] for r in responses}) == 2
    assert [r["response_status"] for r in responses] == ["paused", "cancelled", "success"]


def test_a_prompt_after_a_pause_ends_the_paused_answer_in_the_async_stream(analytics):
    first = SCENARIOS["custom_tool_pause_resume"]["streams"][0]["events"]
    session = {"id": "sesn_aecho", "agent": {"model": "claude-haiku-5-5"}}

    async def feed(events: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        for event in events:
            yield event

    async def main() -> None:
        for events in (first, _echo_stream()):
            async for _ in atrack_session_events(feed(events), session=session):
                pass

    asyncio.run(main())
    _assert_prompt_ended_pause(analytics)


def test_knows_a_subagent_thread_from_its_cross_posted_events_alone(analytics):
    at = "2026-11-16T10:00:01.000Z"
    turn = [
        {"id": "sevt_kid_u", "type": "user.message", "content": [], "processed_at": at},
        {
            "id": "sevt_kid_s",
            "type": "agent.thinking",
            "session_thread_id": "sthr_kid",
            "processed_at": at,
        },
        {"id": "sevt_kid_x", "type": "user.interrupt", "session_thread_id": "sthr_kid", "processed_at": at},
        {
            "id": "sevt_kid_i",
            "type": "session.status_idle",
            "stop_reason": {"type": "end_turn"},
            "processed_at": at,
        },
    ]
    # A subagent's custom tool, answered without naming its thread, after the turn ended.
    after = [
        {
            "id": "ctu_kid",
            "type": "agent.custom_tool_use",
            "name": "lookup",
            "input": {},
            "session_thread_id": "sthr_kid",
            "processed_at": at,
        },
        {
            "id": "sevt_kid_a",
            "type": "user.custom_tool_result",
            "custom_tool_use_id": "ctu_kid",
            "content": [],
            "processed_at": at,
        },
    ]
    for events in (turn, after):
        for _ in track_session_events(events, session={"id": "sesn_kid"}):
            pass
    rudderstack.ai.flush()
    assert [e["properties"]["response_status"] for e in analytics.named("ai_response_received")] == [
        "success"
    ]


def test_opens_no_second_answer_when_the_caller_ends_its_interaction_mid_turn(analytics):
    at = "2026-11-16T10:00:01.000Z"
    events = [
        {"id": "sevt_end_u", "type": "user.message", "content": [], "processed_at": at},
        {
            "id": "sevt_end_c",
            "type": "span.model_request_end",
            "is_error": False,
            "model_usage": {"input_tokens": 1, "output_tokens": 1},
            "processed_at": at,
        },
        {
            "id": "sevt_end_i",
            "type": "session.status_idle",
            "stop_reason": {"type": "end_turn"},
            "processed_at": at,
        },
    ]
    tracked = track_session_events(events, session={"id": "sesn_caller_end"})
    with ai_interaction(user_id="u") as caller:
        next(tracked)
        caller.end(status="success")
    for _ in tracked:
        pass
    rudderstack.ai.flush()
    (response,) = analytics.named("ai_response_received")
    assert response["properties"]["llm_call_count"] == 0


def test_keeps_a_turn_in_the_ai_context_its_running_event_was_read_in(analytics, make_client):
    client_a, client_b = make_client(), make_client()
    events = SCENARIOS["text_turn_capture"]["streams"][0]["events"]
    assert events[0]["type"] == "session.status_running"
    tracked = track_session_events(events, session={"id": "sesn_running_owner"})
    with ai_context(user_id="a", analytics=client_a.client):
        next(tracked)
    with ai_context(user_id="b", analytics=client_b.client):
        for _ in tracked:
            pass
    rudderstack.ai.flush()
    assert client_a.names() == ["ai_user_prompt_created", "ai_response_received"]
    assert client_b.events == []


def test_async_keeps_a_turn_in_the_ai_context_its_running_event_was_read_in(analytics, make_client):
    client_a, client_b = make_client(), make_client()
    events = SCENARIOS["text_turn_capture"]["streams"][0]["events"]

    async def feed() -> AsyncIterator[dict[str, Any]]:
        for event in events:
            yield event

    async def main() -> None:
        tracked = atrack_session_events(feed(), session={"id": "sesn_running_owner_async"})
        with ai_context(user_id="a", analytics=client_a.client):
            await anext(tracked)
        with ai_context(user_id="b", analytics=client_b.client):
            async for _ in tracked:
                pass

    asyncio.run(main())
    rudderstack.ai.flush()
    assert client_a.names() == ["ai_user_prompt_created", "ai_response_received"]
    assert client_b.events == []


def test_reads_a_tool_result_as_the_anthropic_wrapper_does_vendor_failures_included(analytics):
    rudderstack.ai.configure(tool_breakdown=True)
    at = "2026-11-16T10:00:01.000Z"
    failure = [{"type": "text", "text": '{"successful":false,"temperature":21}'}]
    events = [
        {"id": "sevt_vendor_u", "type": "user.message", "content": [], "processed_at": at},
        {"id": "sevt_vendor_t", "type": "agent.tool_use", "name": "weather", "input": {}, "processed_at": at},
        {
            "id": "sevt_vendor_r",
            "type": "agent.tool_result",
            "tool_use_id": "sevt_vendor_t",
            "is_error": False,
            "content": failure,
            "processed_at": at,
        },
        {
            "id": "sevt_vendor_i",
            "type": "session.status_idle",
            "stop_reason": {"type": "end_turn"},
            "processed_at": at,
        },
    ]
    for _ in track_session_events(events, session={"id": "sesn_vendor"}):
        pass
    rudderstack.ai.flush()
    (breakdown,) = analytics.one("ai_response_received")["properties"]["tool_breakdown"]
    assert (breakdown["tool_name"], breakdown["call_count"], breakdown["error_count"]) == ("weather", 1, 1)


def test_raises_the_sources_cleanup_failure_from_close(analytics):
    event = {"id": "sevt_cleanup", "type": "session.status_running"}

    class Source:
        def __iter__(self):
            return self

        def __next__(self):
            return event

        def close(self) -> None:
            raise RuntimeError("customer cleanup failed")

    class AsyncSource:
        def __aiter__(self):
            return self

        async def __anext__(self):
            return event

        async def aclose(self) -> None:
            raise RuntimeError("customer cleanup failed")

    tracked = track_session_events(Source(), session={"id": "sesn_cleanup"})
    next(tracked)
    with pytest.raises(RuntimeError, match="customer cleanup failed"):
        tracked.close()  # type: ignore[attr-defined]

    async def main() -> None:
        atracked = atrack_session_events(AsyncSource(), session={"id": "sesn_acleanup"})
        await anext(atracked)
        with pytest.raises(RuntimeError, match="customer cleanup failed"):
            await atracked.aclose()  # type: ignore[attr-defined]

    asyncio.run(main())


def test_closes_a_generator_once_after_a_close_that_came_during_its_read(analytics):
    finished: list[str] = []
    reading, release = threading.Event(), threading.Event()
    event = {"id": "sevt_busy", "type": "session.status_running"}

    def generator() -> Iterator[dict[str, Any]]:
        try:
            yield event
            reading.set()
            release.wait(5)
            yield event
        finally:
            finished.append("sync")

    tracked = track_session_events(generator(), session={"id": "sesn_busy"})
    next(tracked)
    with ThreadPoolExecutor(1) as pool:
        read = pool.submit(next, tracked)
        assert reading.wait(5)
        tracked.close()  # type: ignore[attr-defined]  # the generator is running: nothing to close yet
        assert finished == []
        release.set()
        read.result(timeout=5)
    tracked.close()  # type: ignore[attr-defined]
    tracked.close()  # type: ignore[attr-defined]
    assert finished == ["sync"]

    async def agenerator() -> AsyncIterator[dict[str, Any]]:
        try:
            yield event
            await areading.wait()  # a read that waits
            yield event
        finally:
            finished.append("async")

    async def main() -> None:
        atracked = atrack_session_events(agenerator(), session={"id": "sesn_abusy"})
        await anext(atracked)
        rest = asyncio.create_task(anext(atracked))
        await asyncio.sleep(0.05)
        await atracked.aclose()  # type: ignore[attr-defined]  # the generator is running: nothing to close yet
        assert finished == ["sync"]
        areading.set()
        await rest
        await atracked.aclose()  # type: ignore[attr-defined]
        await atracked.aclose()  # type: ignore[attr-defined]

    areading = asyncio.Event()
    asyncio.run(main())
    assert finished == ["sync", "async"]


def test_keeps_the_capture_policy_a_turn_opened_with_when_the_caller_changes_it(analytics):
    events = SCENARIOS["text_turn_capture"]["streams"][0]["events"]
    policy: dict[str, Any] = {"default": False}
    tracked = track_session_events(events, session={"id": "sesn_policy_frozen"}, capture_content=policy)
    next(tracked)
    next(tracked)  # the user.message opens the turn
    policy["default"] = True
    for _ in tracked:
        pass
    rudderstack.ai.flush()
    assert len(analytics.named("ai_response_received")) == 1
    dumped = json.dumps(analytics.events)
    assert "prompt_text" not in dumped
    assert "response_text" not in dumped


def test_carries_a_tool_the_session_waits_on_across_the_pause_built_in_tools_too(analytics):
    rudderstack.ai.configure(tool_breakdown=True)

    def at(ms: int) -> str:
        return f"2026-11-16T10:00:{ms // 1000:02d}.{ms % 1000:03d}Z"

    first = [
        {"id": "sevt_wait_u", "type": "user.message", "content": [], "processed_at": at(0)},
        {
            "id": "sevt_wait_t",
            "type": "agent.tool_use",
            "name": "bash",
            "input": {},
            "evaluated_permission": "allow",
            "processed_at": at(100),
        },
        {
            "id": "sevt_wait_i",
            "type": "session.status_idle",
            "stop_reason": {"type": "requires_action", "event_ids": ["sevt_wait_t"]},
            "processed_at": at(200),
        },
    ]
    second = [
        {
            "id": "sevt_wait_r",
            "type": "user.tool_result",
            "tool_use_id": "sevt_wait_t",
            "is_error": True,
            "processed_at": at(2100),
        },
        {
            "id": "sevt_wait_e",
            "type": "session.status_idle",
            "stop_reason": {"type": "end_turn"},
            "processed_at": at(2200),
        },
    ]
    session = {"id": "sesn_wait_builtin"}
    for events in (first, second):
        for _ in track_session_events(events, session=session):
            pass
    rudderstack.ai.flush()
    responses = [e["properties"] for e in analytics.named("ai_response_received")]
    assert [r["tool_call_count"] for r in responses] == [0, 1]
    (breakdown,) = responses[1]["tool_breakdown"]
    assert breakdown["tool_name"] == "bash"
    assert (breakdown["call_count"], breakdown["error_count"], breakdown["duration_ms"]) == (1, 1, 2000)


def test_keeps_a_resumed_segments_latency_when_history_is_read_back_to_back(analytics):
    first, second = SCENARIOS["custom_tool_pause_resume"]["streams"]
    session = {"id": "sesn_back_to_back", "agent": {"model": "claude-haiku-5-5"}}
    for stream in (first, second):
        for _ in track_session_events(stream["events"], session=session):
            pass
    rudderstack.ai.flush()
    final = [e["properties"] for e in analytics.named("ai_response_received")][-1]
    # The resumed segment ran 610 ms on the server; the pause between the reads was ~0.
    assert 605 <= final["latency_ms"] < 1000
    assert final["total_paused_ms"] >= 0


def test_keeps_a_tools_outcome_across_the_callers_own_pause_and_resume(analytics):
    rudderstack.ai.configure(tool_breakdown=True)

    def at(ms: int) -> str:
        return f"2026-11-16T10:00:{ms // 1000:02d}.{ms % 1000:03d}Z"

    first = [
        {"id": "sevt_cp_u", "type": "user.message", "content": [], "processed_at": at(0)},
        {
            "id": "sevt_cp_t",
            "type": "agent.custom_tool_use",
            "name": "lookup",
            "input": {},
            "processed_at": at(100),
        },
        {
            "id": "sevt_cp_i",
            "type": "session.status_idle",
            "stop_reason": {"type": "requires_action", "event_ids": ["sevt_cp_t"]},
            "processed_at": at(200),
        },
    ]
    second = [
        {
            "id": "sevt_cp_r",
            "type": "user.custom_tool_result",
            "custom_tool_use_id": "sevt_cp_t",
            "is_error": True,
            "content": [],
            "processed_at": at(2100),
        },
        {
            "id": "sevt_cp_e",
            "type": "session.status_idle",
            "stop_reason": {"type": "end_turn"},
            "processed_at": at(2200),
        },
    ]
    session = {"id": "sesn_caller_pause"}
    with ai_interaction(user_id="u") as caller:
        for _ in track_session_events(first, session=session):
            pass
        caller.pause()
        caller.resume()
        for _ in track_session_events(second, session=session):
            pass
        caller.end(status="success")
    rudderstack.ai.flush()
    final = [e["properties"] for e in analytics.named("ai_response_received")][-1]
    (breakdown,) = final["tool_breakdown"]
    assert breakdown["tool_name"] == "lookup"
    assert (breakdown["call_count"], breakdown["error_count"], breakdown["duration_ms"]) == (1, 1, 2000)


class _BlockedDump:
    """An SDK event whose conversion to a dict waits until released."""

    def __init__(self, event: dict[str, Any], converting: threading.Event, release: threading.Event) -> None:
        self._event, self._converting, self._release = event, converting, release

    def model_dump(self, **_: Any) -> dict[str, Any]:
        self._converting.set()
        self._release.wait(10)
        return self._event


def _assert_closed_turn_stays_closed(analytics: Any, tracked: Any) -> None:
    rudderstack.ai.flush()
    # The close ended the one turn; the event converted after it opened no second answer.
    assert analytics.names() == ["ai_user_prompt_created", "ai_response_received"]
    assert tracked._tracker._turn is None


def test_observes_nothing_for_an_event_converted_after_the_stream_closed(analytics):
    rudderstack.ai.configure(limits={"max_calls_per_interaction": 1})
    converting, release = threading.Event(), threading.Event()
    blocked = _BlockedDump({**_LATE_CALL, "id": "sevt_dump_c"}, converting, release)
    tracked = track_session_events(
        iter([{**_LATE_USER, "id": "sevt_dump_u"}, blocked]), session={"id": "sesn_dump"}
    )
    next(tracked)
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(next, tracked)
        assert converting.wait(5)
        tracked.close()  # type: ignore[attr-defined]
        release.set()
        assert pending.result(timeout=5) is blocked
    _assert_closed_turn_stays_closed(analytics, tracked)


def test_async_observes_nothing_for_an_event_converted_after_the_stream_closed(analytics):
    rudderstack.ai.configure(limits={"max_calls_per_interaction": 1})
    converting, release = threading.Event(), threading.Event()
    blocked = _BlockedDump({**_LATE_CALL, "id": "sevt_adump_c"}, converting, release)

    async def source() -> AsyncIterator[Any]:
        yield {**_LATE_USER, "id": "sevt_adump_u"}
        yield blocked

    tracked = atrack_session_events(source(), session={"id": "sesn_adump"})

    # The conversion blocks its thread, so the read runs in one with its own loop.
    async def read() -> Any:
        await anext(tracked)
        return await anext(tracked)

    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(asyncio.run, read())
        assert converting.wait(5)
        asyncio.run(tracked.aclose())  # type: ignore[attr-defined]
        release.set()
        assert pending.result(timeout=5) is blocked
    _assert_closed_turn_stays_closed(analytics, tracked)


def _policy_turn(prefix: str) -> list[dict[str, Any]]:
    at = "2026-11-16T10:00:0{}.000Z".format
    return [
        {"id": f"{prefix}_r", "type": "session.status_running", "processed_at": at(0)},
        {
            "id": f"{prefix}_u",
            "type": "user.message",
            "content": [{"type": "text", "text": "customer-secret"}],
            "processed_at": at(1),
        },
        {
            "id": f"{prefix}_a",
            "type": "agent.message",
            "content": [{"type": "text", "text": "answer-secret"}],
            "processed_at": at(2),
        },
        {
            "id": f"{prefix}_i",
            "type": "session.status_idle",
            "stop_reason": {"type": "end_turn"},
            "processed_at": at(3),
        },
    ]


def _assert_nothing_captured(analytics: Any) -> None:
    rudderstack.ai.flush()
    assert len(analytics.named("ai_response_received")) == 2
    dumped = json.dumps(analytics.events)
    assert "customer-secret" not in dumped
    assert "answer-secret" not in dumped


def test_keeps_the_capture_policy_in_force_when_the_turn_started_also_global_defaults(analytics):
    # The caller's policy object changes after the running event started the turn.
    policy = {"default": False}
    by_option = track_session_events(
        _policy_turn("sevt_pol"), session={"id": "sesn_policy_running"}, capture_content=policy
    )
    next(by_option)
    policy["default"] = True
    for _ in by_option:
        pass
    # The global setting changes after the prompt event, with no stream policy.
    by_config = track_session_events(_policy_turn("sevt_cfg"), session={"id": "sesn_policy_global"})
    next(by_config)
    next(by_config)
    rudderstack.ai.configure(capture_content=True)
    try:
        for _ in by_config:
            pass
    finally:
        rudderstack.ai.configure(capture_content=False)
    _assert_nothing_captured(analytics)


def test_async_keeps_the_capture_policy_in_force_when_the_turn_started_also_global_defaults(analytics):
    async def read() -> None:
        policy = {"default": False}
        by_option = atrack_session_events(
            _afeed(_policy_turn("sevt_apol")), session={"id": "sesn_apolicy_running"}, capture_content=policy
        )
        await anext(by_option)
        policy["default"] = True
        async for _ in by_option:
            pass
        by_config = atrack_session_events(
            _afeed(_policy_turn("sevt_acfg")), session={"id": "sesn_apolicy_global"}
        )
        await anext(by_config)
        await anext(by_config)
        rudderstack.ai.configure(capture_content=True)
        try:
            async for _ in by_config:
                pass
        finally:
            rudderstack.ai.configure(capture_content=False)

    asyncio.run(read())
    _assert_nothing_captured(analytics)


@pytest.mark.parametrize("cap", [1, 2])
def test_carries_a_built_in_tool_a_pause_names_after_the_call_cap(analytics, cap):
    rudderstack.ai.configure(tool_breakdown=True, limits={"max_calls_per_interaction": cap})
    at = lambda ms: datetime.fromtimestamp(1_794_045_600 + ms / 1000, UTC).isoformat()  # noqa: E731
    first = [
        {"id": "sevt_cap_u", "type": "user.message", "content": [], "processed_at": at(0)},
        {
            "id": "sevt_cap_c",
            "type": "span.model_request_end",
            "is_error": False,
            "model_usage": {"input_tokens": 1, "output_tokens": 1},
            "processed_at": at(50),
        },
        {
            "id": "sevt_cap_t",
            "type": "agent.tool_use",
            "name": "bash",
            "input": {},
            "evaluated_permission": "allow",
            "processed_at": at(100),
        },
        {
            "id": "sevt_cap_i",
            "type": "session.status_idle",
            "stop_reason": {"type": "requires_action", "event_ids": ["sevt_cap_t"]},
            "processed_at": at(200),
        },
    ]
    second = [
        {
            "id": "sevt_cap_r",
            "type": "user.tool_result",
            "tool_use_id": "sevt_cap_t",
            "is_error": True,
            "processed_at": at(2100),
        },
        {
            "id": "sevt_cap_e",
            "type": "session.status_idle",
            "stop_reason": {"type": "end_turn"},
            "processed_at": at(2200),
        },
    ]
    session = {"id": f"sesn_cap_builtin_{cap}"}
    for events in (first, second):
        for _ in track_session_events(events, session=session):
            pass
    rudderstack.ai.flush()
    responses = [e["properties"] for e in analytics.named("ai_response_received")]
    assert [r["tool_call_count"] for r in responses] == [0, 1]
    (breakdown,) = responses[1]["tool_breakdown"]
    assert (breakdown["tool_name"], breakdown["call_count"], breakdown["error_count"]) == ("bash", 1, 1)
    assert breakdown["duration_ms"] == 2000


def _shape(recorder: Any) -> list[tuple[str, list[str]]]:
    rudderstack.ai.flush()
    return [(e["event"], sorted(e["properties"])) for e in recorder.events]


def test_sends_the_same_events_in_the_same_order_and_with_the_same_fields_as_an_ai_interaction_run(
    analytics,
):
    rudderstack.ai.configure(capture_content=True)
    at = "2026-11-16T10:00:0{}.000Z".format
    events = [
        {"id": "sevt_par_r", "type": "session.status_running", "processed_at": at(0)},
        {
            "id": "sevt_par_u",
            "type": "user.message",
            "content": [{"type": "text", "text": "Hi"}],
            "processed_at": at(1),
        },
        {"id": "sevt_par_s", "type": "span.model_request_start", "processed_at": at(2)},
        {
            "id": "sevt_par_a",
            "type": "agent.message",
            "content": [{"type": "text", "text": "Hello"}],
            "processed_at": at(3),
        },
        {
            "id": "sevt_par_e",
            "type": "span.model_request_end",
            "is_error": False,
            "model_request_start_id": "sevt_par_s",
            "model_usage": {"input_tokens": 10, "output_tokens": 2},
            "processed_at": at(4),
        },
        {
            "id": "sevt_par_i",
            "type": "session.status_idle",
            "stop_reason": {"type": "end_turn"},
            "processed_at": at(5),
        },
    ]
    for _ in track_session_events(
        events, session={"id": "sesn_parity", "agent": {"model": "claude-haiku-5-5"}}, user_id="u"
    ):
        pass
    via_adapter = _shape(analytics)
    with ai_interaction(user_id="u", conversation_id="sesn_parity", prompt_text="Hi") as run:
        run.record_call(
            provider="anthropic",
            model="claude-haiku-5-5",
            input_tokens=10,
            output_tokens=2,
            output_text="Hello",
        )
        run.end(status="success", response_text="Hello")
    assert via_adapter == _shape(analytics)[len(via_adapter) :]


def _settings_turn(prefix: str, first: str) -> list[dict[str, Any]]:
    at = "2026-11-16T10:00:0{}.000Z".format
    return [
        {"id": f"{prefix}_f", "type": first, "processed_at": at(0)},
        *_policy_turn(prefix)[1:],
    ]


@pytest.mark.parametrize("is_async", [False, True])
def test_resolves_every_setting_when_the_turn_starts_at_its_running_event(analytics, is_async):
    rudderstack.ai.configure(identity_from_cookies=False)

    async def read(tracked: Any, between: Any = None) -> None:
        first = await anext(tracked)
        if between is not None:
            between()
        async for _ in tracked:
            pass
        assert first

    def run(tracked: Any, between: Any = None) -> None:
        if not is_async:
            next(tracked)
            if between is not None:
                between()
            for _ in tracked:
                pass
        else:
            asyncio.run(read(tracked, between))

    def track(events: list[dict[str, Any]], **options: Any) -> Any:
        if is_async:
            return atrack_session_events(_afeed(events), **options)
        return track_session_events(events, **options)

    cookies = "rl_anonymous_id=%22cookie-secret%22"
    # Capture and cookie identity turned on after the turn's first event: neither applies to it.
    for first in ("session.status_running", "agent.thinking"):
        tracked = track(
            _settings_turn(f"sevt_start_{first}", first),
            session={"id": f"sesn_start_{first}"},
            cookies=cookies,
        )

        def turn_on() -> None:
            rudderstack.ai.configure(capture_content=True, identity_from_cookies=True)

        try:
            run(tracked, turn_on)
        finally:
            rudderstack.ai.configure(capture_content=False, identity_from_cookies=False)
    # The options as given: the caller's policy mapping changing later has no effect.
    policy = {"default": False}
    tracked = track(
        _settings_turn("sevt_start_emit", "session.status_running"),
        session={"id": "sesn_start_emit"},
        capture_content=policy,
        emit_prompt=False,
    )
    policy["default"] = True
    run(tracked)
    rudderstack.ai.flush()
    assert len(analytics.named("ai_response_received")) == 3
    assert len(analytics.named("ai_user_prompt_created")) == 2
    dumped = json.dumps(analytics.events)
    assert "customer-secret" not in dumped
    assert "answer-secret" not in dumped
    assert "cookie-secret" not in dumped


def test_keeps_a_requests_state_across_a_reconnect_in_the_callers_interaction(analytics):
    rudderstack.ai.configure(emit_llm_calls=True)

    def at(ms: int) -> str:
        return datetime.fromtimestamp(1_794_045_600 + ms / 1000, UTC).isoformat()

    first = [
        {"id": "sevt_rq_u", "type": "user.message", "content": [], "processed_at": at(0)},
        {"id": "sevt_rq_s", "type": "span.model_request_start", "processed_at": at(100)},
        {
            "id": "sevt_rq_x",
            "type": "session.error",
            "error": {
                "type": "model_rate_limited_error",
                "message": "slow down",
                "retry_status": {"type": "retrying"},
            },
            "processed_at": at(200),
        },
    ]
    second = [
        {
            "id": "sevt_rq_e",
            "type": "span.model_request_end",
            "is_error": True,
            "model_request_start_id": "sevt_rq_s",
            "model_usage": {"input_tokens": 0, "output_tokens": 0},
            "processed_at": at(2100),
        },
        {
            "id": "sevt_rq_i",
            "type": "session.status_idle",
            "stop_reason": {"type": "end_turn"},
            "processed_at": at(2200),
        },
    ]
    session = {"id": "sesn_request_state", "agent": {"model": "claude-haiku-5-5"}}
    with ai_interaction(user_id="u") as caller:
        for events in (first, second):
            for _ in track_session_events(events, session=session):
                pass
        caller.end(status="success")
    rudderstack.ai.flush()
    (call,) = [e["properties"] for e in analytics.named("ai_llm_response_received")]
    assert (call["error_type"], call["latency_ms"]) == ("rate_limit", 2000)


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_keeps_a_requests_output_across_a_reconnect_when_its_start_was_not_read(analytics, is_async):
    rudderstack.ai.configure(emit_llm_calls=True, capture_content=True)

    def at(ms: int) -> str:
        return datetime.fromtimestamp(1_794_045_600 + ms / 1000, UTC).isoformat()

    first = [
        {
            "id": "sevt_rt_u",
            "type": "user.message",
            "content": [{"type": "text", "text": "Q"}],
            "processed_at": at(0),
        },
        {
            "id": "sevt_rt_a",
            "type": "agent.message",
            "content": [{"type": "text", "text": "Hi"}],
            "processed_at": at(100),
        },
    ]
    second = [
        {
            "id": "sevt_rt_e",
            "type": "span.model_request_end",
            "is_error": False,
            "model_usage": {"input_tokens": 10, "output_tokens": 2},
            "processed_at": at(200),
        },
        {
            "id": "sevt_rt_i",
            "type": "session.status_idle",
            "stop_reason": {"type": "end_turn"},
            "processed_at": at(300),
        },
    ]
    session = {"id": f"sesn_reconnect_text_{is_async}", "agent": {"model": "claude-haiku-5-5"}}
    if is_async:

        async def main() -> None:
            with ai_interaction(user_id="u") as caller:
                for events in (first, second):
                    async for _ in atrack_session_events(_afeed(events), session=session):
                        pass
                caller.end(status="success")

        asyncio.run(main())
    else:
        with ai_interaction(user_id="u") as caller:
            for events in (first, second):
                for _ in track_session_events(events, session=session):
                    pass
            caller.end(status="success")
    rudderstack.ai.flush()
    outputs = [e["properties"].get("output_text") for e in analytics.named("ai_llm_response_received")]
    assert outputs == ["Hi"]


def test_times_an_outcome_grader_cycle_from_its_start_event(analytics):
    rudderstack.ai.configure(emit_llm_calls=True)

    def at(ms: int) -> str:
        return datetime.fromtimestamp(1_794_045_600 + ms / 1000, UTC).isoformat()

    events = [
        {"id": "sevt_gr_u", "type": "user.message", "content": [], "processed_at": at(0)},
        {
            "id": "sevt_gr_s",
            "type": "span.outcome_evaluation_start",
            "outcome_id": "o1",
            "iteration": 0,
            "processed_at": at(100),
        },
        {
            "id": "sevt_gr_e",
            "type": "span.outcome_evaluation_end",
            "outcome_evaluation_start_id": "sevt_gr_s",
            "outcome_id": "o1",
            "iteration": 0,
            "result": "satisfied",
            "usage": {"input_tokens": 5, "output_tokens": 1},
            "processed_at": at(2100),
        },
        {
            "id": "sevt_gr_i",
            "type": "session.status_idle",
            "stop_reason": {"type": "end_turn"},
            "processed_at": at(2200),
        },
    ]
    for _ in track_session_events(events, session={"id": "sesn_grader_time"}):
        pass
    rudderstack.ai.flush()
    latencies = [e["properties"]["latency_ms"] for e in analytics.named("ai_llm_response_received")]
    assert latencies == [2000]


def test_carries_a_tool_already_recorded_at_the_call_cap_when_a_pause_names_it(analytics):
    # The tool is in the core before the pause; its result after the pause still settles it there.
    rudderstack.ai.configure(
        tool_breakdown=True, limits={"max_calls_per_interaction": 2, "max_map_entries": 1}
    )

    def at(ms: int) -> str:
        return datetime.fromtimestamp(1_794_045_600 + ms / 1000, UTC).isoformat()

    first = [
        {"id": "sevt_rec_u", "type": "user.message", "content": [], "processed_at": at(0)},
        # A request's tool uses follow its end, as the session stream sends them.
        {
            "id": "sevt_rec_c",
            "type": "span.model_request_end",
            "is_error": False,
            "model_usage": {"input_tokens": 1, "output_tokens": 1},
            "processed_at": at(50),
        },
        {"id": "sevt_rec_h", "type": "agent.tool_use", "name": "held", "input": {}, "processed_at": at(100)},
        {"id": "sevt_rec_t", "type": "agent.tool_use", "name": "bash", "input": {}, "processed_at": at(150)},
        # The full draft buffer records held when bash arrives; one more tool records bash into the
        # core before the pause.
        {
            "id": "sevt_rec_spill",
            "type": "agent.tool_use",
            "name": "spill",
            "input": {},
            "processed_at": at(175),
        },
        {
            "id": "sevt_rec_i",
            "type": "session.status_idle",
            "stop_reason": {"type": "requires_action", "event_ids": ["sevt_rec_t"]},
            "processed_at": at(200),
        },
    ]
    second = [
        {
            "id": "sevt_rec_r",
            "type": "user.tool_result",
            "tool_use_id": "sevt_rec_t",
            "is_error": True,
            "processed_at": at(2000),
        },
        {
            "id": "sevt_rec_e",
            "type": "session.status_idle",
            "stop_reason": {"type": "end_turn"},
            "processed_at": at(2100),
        },
    ]
    session = {"id": "sesn_recorded_pause"}
    for events in (first, second):
        for _ in track_session_events(events, session=session):
            pass
    rudderstack.ai.flush()
    bash = [
        t
        for r in analytics.named("ai_response_received")
        for t in r["properties"].get("tool_breakdown", [])
        if t["tool_name"] == "bash"
    ]
    # Counted once across the segments, with its outcome.
    assert sum(t["call_count"] for t in bash) == 1
    assert sum(t.get("error_count", 0) for t in bash) == 1


def test_counts_a_denied_tool_without_an_event_id(analytics):
    rudderstack.ai.configure(tool_breakdown=True)
    at = "2026-11-16T10:00:0{}.000Z".format
    events = [
        {"id": "sevt_den_u", "type": "user.message", "content": [], "processed_at": at(0)},
        {
            "type": "agent.tool_use",
            "name": "bash",
            "input": {},
            "evaluated_permission": "deny",
            "processed_at": at(1),
        },
        {
            "id": "sevt_den_i",
            "type": "session.status_idle",
            "stop_reason": {"type": "end_turn"},
            "processed_at": at(2),
        },
    ]
    for _ in track_session_events(events, session={"id": "sesn_denied_no_id"}):
        pass
    rudderstack.ai.flush()
    (breakdown,) = analytics.one("ai_response_received")["properties"]["tool_breakdown"]
    assert (breakdown["tool_name"], breakdown["call_count"], breakdown["error_count"]) == ("bash", 1, 1)
    assert breakdown["error_types"] == {"denied": 1}


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_keeps_the_requests_cookies_as_they_were_when_the_stream_was_wrapped(analytics, is_async):
    rudderstack.ai.configure(identity_from_cookies=True)
    events = SCENARIOS["text_turn_capture"]["streams"][0]["events"]

    class Request:
        def __init__(self) -> None:
            self.headers = {"cookie": "rl_anonymous_id=%22original%22"}

    request = Request()
    session = {"id": f"sesn_request_cookies_{is_async}"}
    tracked = _wrap(events, is_async, session=session, request=request)
    request.headers["cookie"] = "rl_anonymous_id=%22later%22"
    _drain(tracked, is_async)
    rudderstack.ai.flush()
    assert [e["anonymousId"] for e in analytics.events] == ["original", "original"]


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("running", ["session.status_running", "session.status_rescheduled"])
def test_pauses_a_turn_whose_running_event_is_followed_by_requires_action(analytics, is_async, running):
    def at(ms: int) -> str:
        return (
            (datetime(2026, 11, 16, 10, tzinfo=UTC) + timedelta(milliseconds=ms))
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )

    def stream(tag: str, start: int) -> list[dict[str, Any]]:
        return [
            {"id": f"sevt_rp_r{tag}_{running}", "type": running, "processed_at": at(start)},
            {
                "id": f"sevt_rp_i{tag}_{running}",
                "type": "session.status_idle",
                "stop_reason": {"type": "requires_action", "event_ids": ["sevt_child_tool"]},
                "processed_at": at(start + 200),
            },
        ]

    session = {"id": f"sesn_running_pause_{running}_{is_async}"}
    _drain(_wrap(stream("1", 0), is_async, session=session), is_async)
    _drain(_wrap(stream("2", 1000), is_async, session=session), is_async)
    rudderstack.ai.flush()
    responses = [e["properties"] for e in analytics.named("ai_response_received")]
    assert [r["response_status"] for r in responses] == ["paused", "paused"]
    assert len({r["interaction_id"] for r in responses}) == 1
    # The segment ran 200 ms on the server; real time spent reading adds to it: only the lower bound is exact.
    assert 190 <= responses[0]["latency_ms"] <= 200 + 1000


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_keeps_a_tuple_in_the_context_as_it_was_when_the_stream_was_wrapped(analytics, is_async):
    nested = {"plan": "original"}
    events = SCENARIOS["text_turn_capture"]["streams"][0]["events"]
    session = {"id": f"sesn_tuple_context_{is_async}"}
    tracked = _wrap(events, is_async, session=session, context={"items": (nested,)})
    nested["plan"] = "later"
    _drain(tracked, is_async)
    rudderstack.ai.flush()
    assert analytics.events
    for e in analytics.events:
        assert e["context"]["items"][0]["plan"] == "original"


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_ignores_a_resume_snapshot_each_turn_is_its_own_answer(analytics, is_async):
    snapshot = start_interaction(user_id="u", emit_prompt=False).pause()
    assert snapshot is not None
    events = SCENARIOS["text_turn_capture"]["streams"][0]["events"]
    for name in ("a", "b"):
        session = {"id": f"sesn_resume_{name}_{is_async}"}
        _drain(_wrap(events, is_async, session=session, resume=snapshot), is_async)
    rudderstack.ai.flush()
    answers = [e["properties"] for e in analytics.named("ai_response_received")]
    ids = [a["interaction_id"] for a in answers if a["response_status"] == "success"]
    assert len(ids) == 2
    assert len({*ids, snapshot["interaction_id"]}) == 3


_BLOCKING_OPTIONS = {
    "user_id": "u",
    "session": {"id": "blocking-regression"},
    "model": "claude-haiku-5-5",
}


def _blocking_idle(ids: list[str]) -> dict[str, Any]:
    return {"type": "session.status_idle", "stop_reason": {"type": "requires_action", "event_ids": ids}}


def _blocking_reply(kind: str, tool_id: str, event_id: str | None = None) -> dict[str, Any]:
    if kind == "confirmation":
        return {
            "type": "user.tool_confirmation",
            "id": event_id or f"reply-{tool_id}",
            "tool_use_id": tool_id,
            "result": "allow",
        }
    return {
        "type": "user.tool_result" if kind == "tool" else "user.custom_tool_result",
        "id": event_id or f"reply-{tool_id}",
        "tool_use_id" if kind == "tool" else "custom_tool_use_id": tool_id,
        "content": [{"type": "text", "text": "done"}],
    }


def _blocking_opening(kinds: list[str]) -> list[dict[str, Any]]:
    return [
        {"type": "user.message", "id": "prompt"},
        {
            "type": "span.model_request_end",
            "id": "model",
            "model_usage": {"input_tokens": 10, "output_tokens": 2},
        },
        *[
            {
                "type": "agent.custom_tool_use" if kind == "custom" else "agent.tool_use",
                "id": f"tool-{i}",
                "name": f"tool_{i}",
                "evaluated_permission": "ask" if kind == "confirmation" else "allow",
            }
            for i, kind in enumerate(kinds)
        ],
        _blocking_idle([f"tool-{i}" for i in range(len(kinds))]),
    ]


_REPLY_KINDS = ["confirmation", "custom", "tool"]
# Every ordered pair of reply kinds, as "first+second".
_REPLY_PAIRS = [f"{first}+{second}" for first in _REPLY_KINDS for second in _REPLY_KINDS]


def _blocking_reason(kind: str) -> str:
    return "approval" if kind == "confirmation" else "deferred_tool"


async def _blocking_stream(events: list[dict[str, Any]], end: str = "clean") -> None:
    failure = RuntimeError("stream disconnected")

    async def source() -> AsyncIterator[dict[str, Any]]:
        for event in events:
            yield event
        if end == "failed":
            raise failure

    async def read() -> None:
        async with contextlib.aclosing(atrack_session_events(source(), **_BLOCKING_OPTIONS)) as tracked:
            count = 0
            async for _ in tracked:
                count += 1
                if end == "closed" and count == len(events):
                    break

    if end == "failed":
        with pytest.raises(RuntimeError, match="stream disconnected") as caught:
            await read()
        assert caught.value is failure
    else:
        await read()


def _blocking_carried(owner: str) -> Any:
    turns = (
        claude_managed_agents._paused_turns if owner == "adapter" else claude_managed_agents._borrowed_turns
    )
    return turns.get(_BLOCKING_OPTIONS["session"]["id"])


def _blocking_tracker() -> Any:
    return claude_managed_agents._SessionTracker(
        session=_BLOCKING_OPTIONS["session"],
        model=_BLOCKING_OPTIONS["model"],
        agent_name=None,
        analytics=None,
        interaction=None,
        conversation_id=None,
        options={"user_id": _BLOCKING_OPTIONS["user_id"]},
    )


def _blocking_counted_once(analytics: Any, count: int = 2) -> None:
    rudderstack.ai.flush()
    responses = [e["properties"] for e in analytics.named("ai_response_received")]
    assert len({r["interaction_id"] for r in responses}) == 1
    assert all(r["response_status"] in ("paused", "success") for r in responses)
    assert responses[-1]["response_status"] == "success"
    for key, expected in {
        "tool_call_count": count,
        "llm_call_count": 1,
        "total_input_tokens": 10,
        "total_output_tokens": 2,
    }.items():
        assert sum(r.get(key, 0) for r in responses) == expected, key
    assert len(analytics.named("ai_user_prompt_created")) == 1


@pytest.mark.parametrize("owner", ["adapter", "interaction"])
@pytest.mark.parametrize("kind", _REPLY_PAIRS)
@pytest.mark.parametrize("order", ["forward", "reverse"])
@pytest.mark.parametrize("end", ["clean", "closed", "failed"])
async def test_blocking_split_replies(analytics, owner, kind, order, end):
    rudderstack.ai.configure(tool_breakdown=True, limits=None)
    kinds = kind.split("+")
    first, second = (0, 1) if order == "forward" else (1, 0)
    with ai_interaction(user_id="u") if owner == "interaction" else contextlib.nullcontext():
        initial = [*_blocking_opening(kinds), _blocking_reply(kinds[first], f"tool-{first}")]
        await _blocking_stream(initial, end)
        # The remaining call keeps the turn waiting, including for caller-owned answers.
        carried = _blocking_carried(owner)
        if owner == "adapter":
            assert analytics.named("ai_response_received")[-1]["properties"]["response_status"] == "paused"
        assert carried is not None
        assert carried.state.waiting == _blocking_reason(kinds[second])
        assert list(carried.state.outstanding) == [f"tool-{second}"]
        # Replayed history must not record tools, replies or model usage a second time.
        await _blocking_stream(
            [
                *initial,
                _blocking_reply(kinds[second], f"tool-{second}"),
                {"type": "session.status_running"},
                {"type": "session.status_idle", "stop_reason": {"type": "end_turn"}},
            ]
        )
    _blocking_counted_once(analytics)


# An approved call runs only after the reconnect: its result there keeps its outcome and time,
# as an app reply does.
@pytest.mark.parametrize("owner", ["adapter", "interaction"])
@pytest.mark.parametrize("kind", _REPLY_PAIRS)
@pytest.mark.parametrize("order", ["forward", "reverse"])
@pytest.mark.parametrize("end", ["clean", "closed", "failed"])
async def test_blocking_results_after_split_replies_keep_their_outcome(analytics, owner, kind, order, end):
    rudderstack.ai.configure(tool_breakdown=True, limits=None)
    kinds = kind.split("+")
    first, second = (0, 1) if order == "forward" else (1, 0)

    def at(ms: int) -> str:
        return f"2026-11-16T10:00:{ms // 1000:02d}.{ms % 1000:03d}Z"

    def timed(event: dict[str, Any], ms: int) -> dict[str, Any]:
        return {**event, "processed_at": at(ms)}

    # An app reply is the call's error result; a confirmation lets the agent run it later.
    def answer(i: int, ms: int) -> dict[str, Any]:
        reply = _blocking_reply(kinds[i], f"tool-{i}")
        return timed(reply if kinds[i] == "confirmation" else {**reply, "is_error": True}, ms)

    ran = [
        timed(
            {"type": "agent.tool_result", "id": f"ran-{i}", "tool_use_id": f"tool-{i}", "is_error": True},
            1500,
        )
        for i, k in enumerate(kinds)
        if k == "confirmation"
    ]
    with ai_interaction(user_id="u") if owner == "interaction" else contextlib.nullcontext():
        initial = [timed(e, 100 if "tool_use" in e["type"] else 0) for e in _blocking_opening(kinds)]
        await _blocking_stream([*initial, answer(first, 600)], end)
        await _blocking_stream(
            [
                answer(second, 1000),
                timed({"type": "session.status_running", "id": "running"}, 1100),
                *ran,
                timed(
                    {"type": "session.status_idle", "id": "done", "stop_reason": {"type": "end_turn"}}, 1600
                ),
            ]
        )
    _blocking_counted_once(analytics)
    breakdown = [
        t for e in analytics.named("ai_response_received") for t in e["properties"].get("tool_breakdown", [])
    ]
    for i in (0, 1):
        reply_at = 600 if i == first else 1000
        assert [
            (t["call_count"], t.get("error_count"), t.get("duration_ms"))
            for t in breakdown
            if t["tool_name"] == f"tool_{i}"
        ] == [(1, 1, (1500 if kinds[i] == "confirmation" else reply_at) - 100)], f"tool_{i}"


# A reconnect that missed the session-wide transition still reads the threads' own statuses.
@pytest.mark.parametrize("owner", ["adapter", "interaction"])
@pytest.mark.parametrize("kind", ["session.thread_status_running", "session.thread_status_rescheduled"])
@pytest.mark.parametrize("thread", ["child", "primary"])
async def test_blocking_thread_status_is_resumption_evidence(analytics, owner, kind, thread):
    rudderstack.ai.configure(tool_breakdown=True, limits=None)
    with ai_interaction(user_id="u") if owner == "interaction" else contextlib.nullcontext():
        initial = _blocking_opening(["custom", "custom"])
        initial[2]["session_thread_id"] = "child"
        await _blocking_stream([*initial, _blocking_reply("custom", "tool-0")])
        # tool-1 was answered while disconnected; the session went on running.
        await _blocking_stream(
            [
                {
                    "type": kind,
                    "id": "thread-status",
                    "session_thread_id": "child" if thread == "child" else "sthr_main",
                }
            ]
        )
        if owner == "interaction":
            carried = _blocking_carried(owner)
            assert carried is not None
            assert carried.state.waiting is None
            assert len(carried.state.outstanding) == 0
    assert len(claude_managed_agents._paused_turns) == 0
    statuses = [e["properties"]["response_status"] for e in analytics.named("ai_response_received")]
    assert statuses[-1] == "cancelled"
    assert ("paused" in statuses) == (owner == "adapter")


def _recorded(kind: str, p: str) -> list[dict[str, Any]]:
    """A turn's start in the recorded order: session running, primary thread running, then the prompt."""
    return [
        {"type": "session.status_running", "id": f"{p}-running"},
        {"type": kind, "id": f"{p}-thread", "session_thread_id": "sthr_main"},
        {"type": "user.message", "id": f"{p}-prompt", "content": [{"type": "text", "text": f"{p} prompt"}]},
        {
            "type": "span.model_request_end",
            "id": f"{p}-model",
            "model_usage": {"input_tokens": 10, "output_tokens": 2},
        },
    ]


def _end_turn(p: str) -> dict[str, Any]:
    return {"type": "session.status_idle", "id": f"{p}-done", "stop_reason": {"type": "end_turn"}}


@pytest.mark.parametrize("kind", ["session.thread_status_running", "session.thread_status_rescheduled"])
async def test_blocking_thread_status_before_the_prompt_leaves_the_prompt_to_the_evaluator(analytics, kind):
    prompts: list[str | None] = []

    def evaluator(turn: Any) -> list[Any]:
        prompts.append(turn.prompt)
        return []

    rudderstack.ai.configure(limits=None, evaluator=evaluator)
    await _blocking_stream([*_recorded(kind, "one"), _end_turn("one")])
    assert rudderstack.ai.flush(5)
    assert prompts == ["one prompt"]


@pytest.mark.parametrize("kind", ["session.thread_status_running", "session.thread_status_rescheduled"])
async def test_blocking_thread_status_before_a_new_prompt_leaves_a_cancelled_caller_turn_behind(
    analytics, kind
):
    rudderstack.ai.configure(limits=None)
    with ai_interaction(user_id="u"):
        await _blocking_stream(
            [*_recorded(kind, "one"), {"type": "user.interrupt", "id": "one-interrupt"}, _end_turn("one")]
        )
        await _blocking_stream([*_recorded(kind, "two"), _end_turn("two")])
    rudderstack.ai.flush()
    (response,) = [e["properties"] for e in analytics.named("ai_response_received")]
    assert (response["response_status"], response["llm_call_count"]) == ("success", 2)


# A turn that finished cancelled is over: the next turn starts fresh, also when its stream opened
# after its prompt was sent, so it has no prompt echo.
@pytest.mark.parametrize("statuses", [True, False], ids=["running statuses first", "a call first"])
async def test_blocking_a_finished_interrupted_caller_turn_leaves_the_next_one_alone(analytics, statuses):
    rudderstack.ai.configure(limits=None)
    with ai_interaction(user_id="u"):
        await _blocking_stream(
            [
                *_recorded("session.thread_status_running", "one"),
                {"type": "user.interrupt", "id": "one-interrupt"},
                _end_turn("one"),
            ]
        )
        await _blocking_stream(
            [
                *(_recorded("session.thread_status_running", "two")[:2] if statuses else []),
                {
                    "type": "span.model_request_end",
                    "id": "two-model",
                    "model_usage": {"input_tokens": 10, "output_tokens": 2},
                },
                _end_turn("two"),
            ]
        )
    rudderstack.ai.flush()
    (response,) = [e["properties"] for e in analytics.named("ai_response_received")]
    assert (response["response_status"], response["llm_call_count"]) == ("success", 2)


# A caller that restores its paused interaction from JSON (in this process or another) has none of
# the adapter's own record of its tools; their results still settle them in its interaction.
@pytest.mark.parametrize("kind", ["custom", "tool", "confirmation", "deny"])
@pytest.mark.parametrize("where", ["same process", "another process"])
async def test_blocking_results_after_a_json_restore_settle_their_tool(analytics, where, kind):
    rudderstack.ai.configure(tool_breakdown=True, limits=None)
    with ai_interaction(user_id="u") as caller:
        await _blocking_stream(_blocking_opening(["confirmation" if kind == "deny" else kind]))
        snapshot = caller.pause()
    if where == "another process":
        _clear_sessions()
    restored = json.loads(json.dumps(snapshot))
    if kind == "deny":
        answer = {"type": "user.tool_confirmation", "id": "deny-0", "tool_use_id": "tool-0", "result": "deny"}
    elif kind == "confirmation":
        answer = _blocking_reply("confirmation", "tool-0")
    else:
        answer = {**_blocking_reply(kind, "tool-0"), "is_error": True}
    ran = {"type": "agent.tool_result", "id": "ran-0", "tool_use_id": "tool-0", "is_error": True}
    with ai_interaction(resume=restored):
        await _blocking_stream(
            [
                answer,
                # A result for a tool the interaction never had changes nothing.
                {**_blocking_reply("custom", "tool-9"), "is_error": True},
                {"type": "session.status_running", "id": "running"},
                *([ran] if kind == "confirmation" else []),
                _end_turn("restored"),
            ]
        )
    rudderstack.ai.flush()
    responses = [e["properties"] for e in analytics.named("ai_response_received")]
    assert [r["response_status"] for r in responses] == ["paused", "success"]
    breakdown = [t for r in responses for t in r.get("tool_breakdown", [])]
    assert [(t["tool_name"], t["call_count"], t.get("error_count")) for t in breakdown] == [("tool_0", 1, 1)]


# System context goes with the turn it is sent with and reaches the stream before that turn's
# prompt: it opens no turn, so the prompt keeps its text.
_SYSTEM = {"type": "system.message", "id": "system", "content": [{"type": "text", "text": "Answer briefly."}]}


@pytest.mark.parametrize(
    "first", [True, False], ids=["before the running statuses", "after the running statuses"]
)
async def test_blocking_a_system_message_leaves_the_prompt_its_text(analytics, first):
    rudderstack.ai.configure(limits=None, capture_content=True)
    running, thread, *rest = _recorded("session.thread_status_running", "one")
    await _blocking_stream(
        [*([_SYSTEM, running, thread] if first else [running, thread, _SYSTEM]), *rest, _end_turn("one")]
    )
    rudderstack.ai.flush()
    prompts = [e["properties"].get("prompt_text") for e in analytics.named("ai_user_prompt_created")]
    assert prompts == ["one prompt"]
    (response,) = [e["properties"] for e in analytics.named("ai_response_received")]
    assert (response["response_status"], response["llm_call_count"]) == ("success", 1)


async def test_blocking_a_system_message_alone_opens_no_answer(analytics):
    rudderstack.ai.configure(limits=None)
    await _blocking_stream([_SYSTEM])
    rudderstack.ai.flush()
    assert analytics.events == []


async def test_blocking_a_system_message_before_a_prompt_after_a_pause_leaves_the_paused_answer_to_end(
    analytics,
):
    rudderstack.ai.configure(limits=None, capture_content=True)
    await _blocking_stream(_blocking_opening(["custom"]))
    await _blocking_stream([_SYSTEM, *_recorded("session.thread_status_running", "two"), _end_turn("two")])
    rudderstack.ai.flush()
    responses = [e["properties"] for e in analytics.named("ai_response_received")]
    assert [r["response_status"] for r in responses] == ["paused", "cancelled", "success"]
    assert len({r["interaction_id"] for r in responses}) == 2
    assert analytics.named("ai_user_prompt_created")[-1]["properties"]["prompt_text"] == "two prompt"


# While the session waits, system context trails a tool result in the same request.
async def test_blocking_a_system_message_that_trails_a_tool_result_continues_the_paused_answer(analytics):
    rudderstack.ai.configure(limits=None)
    await _blocking_stream(_blocking_opening(["custom"]))
    await _blocking_stream(
        [
            _blocking_reply("custom", "tool-0"),
            _SYSTEM,
            {"type": "session.status_running", "id": "two-running"},
            {
                "type": "span.model_request_end",
                "id": "two-model",
                "model_usage": {"input_tokens": 10, "output_tokens": 2},
            },
            _end_turn("two"),
        ]
    )
    rudderstack.ai.flush()
    responses = [e["properties"] for e in analytics.named("ai_response_received")]
    assert [r["response_status"] for r in responses] == ["paused", "success"]
    assert len({r["interaction_id"] for r in responses}) == 1
    assert len(analytics.named("ai_user_prompt_created")) == 1


# An app can answer a call as soon as its event arrives; the idle that lists it still follows,
# and waits on nothing that was answered.
@pytest.mark.parametrize("owner", ["adapter", "interaction"])
@pytest.mark.parametrize("kind", _REPLY_KINDS)
@pytest.mark.parametrize("thread", ["primary", "child"])
@pytest.mark.parametrize("end", ["clean", "closed", "failed"])
async def test_blocking_a_call_answered_before_its_idle_does_not_pause(analytics, owner, kind, thread, end):
    rudderstack.ai.configure(limits=None)
    events = _blocking_opening([kind])
    if thread == "child":
        events[2]["session_thread_id"] = "child"
    listed = events.pop()
    with ai_interaction(user_id="u") if owner == "interaction" else contextlib.nullcontext():
        await _blocking_stream([*events, _blocking_reply(kind, "tool-0"), listed], end)
        carried = claude_managed_agents._borrowed_turns.get(_BLOCKING_OPTIONS["session"]["id"])
        assert carried is None or carried.state.waiting is None
        assert carried is None or len(carried.state.outstanding) == 0
    assert len(claude_managed_agents._paused_turns) == 0
    rudderstack.ai.flush()
    statuses = [e["properties"]["response_status"] for e in analytics.named("ai_response_received")]
    assert "paused" not in statuses


def test_blocking_an_idle_that_lists_an_answered_and_an_unanswered_call_waits_on_the_unanswered_one(
    analytics,
):
    rudderstack.ai.configure(limits=None)
    tracker = _blocking_tracker()
    events = _blocking_opening(["custom", "confirmation"])
    listed = events.pop()
    for event in [*events, _blocking_reply("custom", "tool-0"), listed]:
        tracker.observe(event)
    assert tracker._turn is not None
    assert tracker._turn.state.waiting == "approval"
    assert list(tracker._turn.state.outstanding) == ["tool-1"]
    tracker.close()


def test_blocking_an_idle_that_lists_no_calls_still_waits_on_the_app(analytics):
    rudderstack.ai.configure(limits=None)
    tracker = _blocking_tracker()
    for event in [*_blocking_opening([]), _blocking_idle([])]:
        tracker.observe(event)
    assert tracker._turn is not None
    assert tracker._turn.state.waiting == "other"
    tracker.close()


# A subagent's call can arrive after the idle that lists it: it is the call the session waits on,
# not evidence that it runs again, and the pause takes its reason.
@pytest.mark.parametrize("owner", ["adapter", "interaction"])
@pytest.mark.parametrize("kind", ["confirmation", "custom", "mcp"])
@pytest.mark.parametrize("end", ["clean", "closed", "failed"])
async def test_blocking_a_call_that_arrives_after_its_idle_keeps_the_wait(analytics, owner, kind, end):
    rudderstack.ai.configure(limits=None)
    call: dict[str, Any] = (
        {"type": "agent.custom_tool_use", "id": "late", "name": "late_tool"}
        if kind == "custom"
        else {
            "type": "agent.mcp_tool_use" if kind == "mcp" else "agent.tool_use",
            "id": "late",
            "name": "late_tool",
            "evaluated_permission": "ask",
        }
    )
    reason = "deferred_tool" if kind == "custom" else "approval"
    with ai_interaction(user_id="u") if owner == "interaction" else contextlib.nullcontext():
        await _blocking_stream(
            [
                *_recorded("session.thread_status_running", "one"),
                {"type": "session.thread_created", "id": "child-created", "session_thread_id": "child"},
                {
                    "type": "session.thread_status_idle",
                    "id": "child-idle",
                    "session_thread_id": "child",
                    "stop_reason": {"type": "requires_action", "event_ids": ["late"]},
                },
                _blocking_idle(["late"]),
                {**call, "session_thread_id": "child"},
            ],
            end,
        )
        carried = _blocking_carried(owner)
        assert carried is not None
        assert carried.state.waiting == reason
        assert list(carried.state.outstanding) == ["late"]
        reply = (
            {"type": "user.custom_tool_result", "id": "late-reply", "custom_tool_use_id": "late"}
            if kind == "custom"
            else {
                "type": "user.tool_confirmation",
                "id": "late-reply",
                "tool_use_id": "late",
                "result": "allow",
            }
        )
        await _blocking_stream(
            [
                reply,
                {"type": "session.status_running", "id": "two-running"},
                {
                    "type": "span.model_request_end",
                    "id": "two-model",
                    "model_usage": {"input_tokens": 10, "output_tokens": 2},
                },
                _end_turn("two"),
            ]
        )
    rudderstack.ai.flush()
    responses = [e["properties"] for e in analytics.named("ai_response_received")]
    assert len({r["interaction_id"] for r in responses}) == 1
    assert [(r["response_status"], r.get("pause_reason")) for r in responses] == (
        [("paused", reason), ("success", None)] if owner == "adapter" else [("success", None)]
    )
    assert sum(r.get("llm_call_count", 0) for r in responses) == 2
    assert len(analytics.named("ai_user_prompt_created")) == 1


@pytest.mark.parametrize("owner", ["adapter", "interaction"])
@pytest.mark.parametrize("kind", _REPLY_PAIRS)
@pytest.mark.parametrize("extra", ["duplicate", "unrelated", "second idle", "empty reconnect"])
async def test_blocking_outstanding_replies(analytics, owner, kind, extra):
    rudderstack.ai.configure(tool_breakdown=True, limits=None)
    kinds = kind.split("+")
    with ai_interaction(user_id="u") if owner == "interaction" else contextlib.nullcontext():
        initial = [*_blocking_opening(kinds), _blocking_reply(kinds[0], "tool-0")]
        if extra == "duplicate":
            initial.append(_blocking_reply(kinds[0], "tool-0", "duplicate"))
        if extra == "unrelated":
            initial.append(_blocking_reply(kinds[0], "unknown"))
        # A later idle naming only the new call must retain the older outstanding call.
        if extra == "second idle":
            initial.append(_blocking_idle(["tool-2"]))
        await _blocking_stream(initial)
        if extra == "empty reconnect":
            await _blocking_stream([_blocking_reply(kinds[0], "unknown")])
        carried = _blocking_carried(owner)
        assert carried is not None
        assert carried.state.waiting == _blocking_reason(kinds[1])
        if extra == "second idle":
            await _blocking_stream([_blocking_reply(kinds[1], "tool-1")])
            still_waiting = _blocking_carried(owner)
            assert still_waiting is not None
            assert still_waiting.state.waiting == "other"
        await _blocking_stream(
            [
                _blocking_reply(kinds[1], "tool-2" if extra == "second idle" else "tool-1"),
                {"type": "session.status_idle", "stop_reason": {"type": "end_turn"}},
            ]
        )
    _blocking_counted_once(analytics)


@pytest.mark.parametrize("owner", ["adapter", "interaction"])
@pytest.mark.parametrize("kind", _REPLY_PAIRS)
async def test_blocking_child_replies(analytics, owner, kind):
    rudderstack.ai.configure(tool_breakdown=True, limits=None)
    kinds = kind.split("+")
    with ai_interaction(user_id="u") if owner == "interaction" else contextlib.nullcontext():
        initial = _blocking_opening(kinds)
        initial[2]["session_thread_id"] = "child"
        await _blocking_stream([*initial, _blocking_reply(kinds[0], "tool-0")])
        carried = _blocking_carried(owner)
        assert carried is not None
        assert list(carried.state.outstanding) == ["tool-1"]
        await _blocking_stream(
            [
                _blocking_reply(kinds[1], "tool-1"),
                {"type": "session.status_idle", "stop_reason": {"type": "end_turn"}},
            ]
        )
    _blocking_counted_once(analytics, 1)


@pytest.mark.parametrize("kind", _REPLY_PAIRS)
def test_blocking_all_replies_clear_waiting_without_running(analytics, kind):
    rudderstack.ai.configure(limits=None)
    kinds = kind.split("+")
    tracker = _blocking_tracker()
    for event in _blocking_opening(kinds):
        tracker.observe(event)
    tracker.observe(_blocking_reply(kinds[1], "tool-1"))
    assert tracker._turn is not None
    assert tracker._turn.state.waiting == _blocking_reason(kinds[0])
    tracker.observe(_blocking_reply(kinds[0], "tool-0"))
    assert tracker._turn.state.waiting is None
    assert len(tracker._turn.state.outstanding) == 0
    tracker.close()
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "cancelled"
    assert len(claude_managed_agents._paused_turns) == 0


@pytest.mark.parametrize(
    "kind",
    [
        "session.status_running",
        "session.status_rescheduled",
        "session.thread_status_running",
        "session.thread_status_rescheduled",
        "agent.thinking",
        "span.model_request_start",
        "event_start",
    ],
)
async def test_blocking_resumed_work_clears_wait_on_reconnect(analytics, kind):
    rudderstack.ai.configure(limits=None)
    await _blocking_stream([*_blocking_opening(["custom", "custom"]), _blocking_reply("custom", "tool-0")])
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "paused"
    tracker = _blocking_tracker()
    tracker.observe(
        {"type": kind, "event": {"id": "preview", "type": "agent.message"}}
        if kind == "event_start"
        else {"type": kind, "session_thread_id": "sthr_main"}
        if kind.startswith("session.thread_")
        else {"type": kind}
    )
    # A running status may defer opening until the next event.
    if tracker._turn is None:
        tracker.observe(_blocking_reply("custom", "unknown"))
    assert tracker._turn is not None
    assert tracker._turn.state.waiting is None
    assert len(tracker._turn.state.outstanding) == 0
    tracker.close()
    responses = [e["properties"] for e in analytics.named("ai_response_received")]
    assert [r["response_status"] for r in responses] == ["paused", "cancelled"]
    assert len({r["interaction_id"] for r in responses}) == 1


@pytest.mark.parametrize("kind", _REPLY_KINDS)
def test_blocking_child_replies_advance_an_open_turn_clock(analytics, kind):
    rudderstack.ai.configure(limits=None)
    tracker = _blocking_tracker()
    initial = _blocking_opening([kind])
    initial[2]["session_thread_id"] = "child"

    def at(ms: int) -> str:
        return f"2026-11-16T10:00:{ms // 1000:02d}.{ms % 1000:03d}Z"

    for event in initial:
        tracker.observe({**event, "processed_at": at(0)})
    tracker.observe({**_blocking_reply("custom", "unknown"), "processed_at": at(500)})
    tracker.observe({**_blocking_reply(kind, "tool-0"), "processed_at": at(2500)})
    assert tracker._turn is not None
    assert tracker._turn.last_at == int(datetime(2026, 11, 16, 10, tzinfo=UTC).timestamp() * 1000) + 2500
    tracker.close()
    response = analytics.one("ai_response_received")["properties"]
    # Real time spent reading adds to the 2500 ms the child reply moved the clock to.
    assert 2495 <= response["latency_ms"] <= 2500 + 1000
    assert response["tool_call_count"] == 0


@pytest.mark.parametrize(
    "kind",
    [
        "user.interrupt",
        "system.message",
        "span.model_request_end",
        "span.outcome_evaluation_start",
        "span.outcome_evaluation_end",
        "span.outcome_evaluation_ongoing",
    ],
)
def test_blocking_preserves_outstanding_calls_without_resumption_evidence(analytics, kind):
    rudderstack.ai.configure(limits=None)
    tracker = _blocking_tracker()
    for event in _blocking_opening(["custom", "custom"]):
        tracker.observe(event)
    tracker.observe({"type": kind})
    assert tracker._turn is not None
    assert list(tracker._turn.state.outstanding) == ["tool-0", "tool-1"]
    assert tracker._turn.state.waiting == "deferred_tool"
    tracker.close()


@pytest.mark.parametrize("kind", _REPLY_KINDS)
@pytest.mark.parametrize(
    "evidence",
    [
        "agent.tool_use",
        "agent.thinking",
        "span.model_request_start",
        "event_start",
        "session.thread_status_running",
        "session.thread_status_rescheduled",
    ],
)
async def test_blocking_child_resumption(analytics, kind, evidence):
    rudderstack.ai.configure(limits=None)
    await _blocking_stream(_blocking_opening(["custom", "custom"]))
    tracker = _blocking_tracker()
    tracker.observe(_blocking_reply("custom", "tool-0"))
    child_call = {
        "type": "agent.custom_tool_use" if kind == "custom" else "agent.tool_use",
        "id": "child-call",
        "session_thread_id": "child",
        "name": "child_tool",
        "evaluated_permission": "ask" if kind == "confirmation" else "allow",
    }
    tracker.observe({"type": "session.thread_created", "session_thread_id": "child"})
    if evidence == "event_start":
        tracker.observe(
            {
                "type": evidence,
                "event": {"type": "agent.message", "id": "preview-child", "session_thread_id": "child"},
            }
        )
    else:
        tracker.observe(
            {"type": evidence, "id": "child-evidence", "session_thread_id": "child", "name": "evidence_tool"}
        )
    assert tracker._turn is not None
    assert len(tracker._turn.state.outstanding) == 0
    tracker.observe(child_call)
    tracker.observe(_blocking_idle(["child-call"]))
    tracker.observe(_blocking_reply(kind, "child-call"))
    assert tracker._turn.state.waiting is None
    assert len(tracker._turn.state.outstanding) == 0
    tracker.close()
    responses = [e["properties"] for e in analytics.named("ai_response_received")]
    assert [r["response_status"] for r in responses] == ["paused", "cancelled"]
    assert sum(r.get("tool_call_count", 0) for r in responses) == 2


def test_blocking_bounds_ordinary_outstanding_calls_at_max_map_entries(analytics):
    rudderstack.ai.configure(limits={"max_map_entries": 2})
    tracker = _blocking_tracker()
    for event in _blocking_opening(["custom", "custom", "custom"]):
        tracker.observe(event)
    assert tracker._turn is not None
    assert list(tracker._turn.state.outstanding) == ["tool-1", "tool-2"]
    tracker.observe(_blocking_reply("custom", "tool-0"))
    assert len(tracker._turn.state.outstanding) == 2
    tracker.observe(_blocking_reply("custom", "tool-1"))
    tracker.observe(_blocking_reply("custom", "tool-2"))
    assert tracker._turn.state.waiting is None
    tracker.close()


@pytest.mark.parametrize("kind", ["session.deleted", "session.status_terminated", "session.status_idle"])
def test_blocking_clears_outstanding_calls_at_final_end(analytics, kind):
    rudderstack.ai.configure(limits=None)
    tracker = _blocking_tracker()
    for event in _blocking_opening(["custom"]):
        tracker.observe(event)
    turn = tracker._turn
    assert turn is not None
    tracker.observe({"type": kind, "stop_reason": {"type": "end_turn"}})
    assert turn.state.waiting is None
    assert len(turn.state.outstanding) == 0


def _whole_event(kind: str, **extra: Any) -> dict[str, Any]:
    return {"type": kind, **extra}


def _whole_call(**extra: Any) -> dict[str, Any]:
    return _whole_event(
        "span.model_request_end", model_usage={"input_tokens": 10, "output_tokens": 2}, **extra
    )


def _whole_idle(kind: str = "end_turn", event_ids: list[str] | None = None) -> dict[str, Any]:
    return _whole_event("session.status_idle", stop_reason={"type": kind, "event_ids": event_ids or []})


def _across_whole_state(
    analytics, path, asynchronous, first, second, check, changed=None, control_first=None
):
    """Check both an uninterrupted control and a split, through sync and async public streams."""
    rudderstack.ai.configure(emit_llm_calls=True, capture_content=True, tool_breakdown=True)
    register_price("claude-haiku-5-5", provider="anthropic", input_per_mtok=1, output_per_mtok=2)
    register_price("different-model", provider="anthropic", input_per_mtok=100, output_per_mtok=200)
    options = {"session": {"id": "whole-state"}, "model": "claude-haiku-5-5", "agent_name": "original"}

    async def feed(events):
        for event in events:
            yield event

    def consume_events(events, opts):
        if asynchronous:

            async def read():
                async with contextlib.aclosing(atrack_session_events(feed(events), **opts)) as tracked:
                    async for _ in tracked:
                        pass

            asyncio.run(read())
        else:
            consume({"events": events}, opts)

    for split in (False, True):
        _clear_sessions()
        before = len(analytics.events)

        def read(split=split):
            if split:
                consume_events(first + ([_whole_idle("requires_action")] if path == "pause" else []), options)
                consume_events(second, {**options, **(changed or {})})
            else:
                consume_events((control_first if control_first is not None else first) + second, options)

        if path == "reconnect":
            with ai_interaction(user_id="u"):
                read()
        else:
            read()
        check(analytics.events[before:])


def _whole_properties(events, name):
    return [e["properties"] for e in events if e["event"] == name]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("ending", "outcome"),
    [
        (_whole_idle(), {"response_status": "success"}),
        (_whole_event("session.status_terminated"), {"response_status": "success"}),
        (
            _whole_event(
                "session.error",
                error={"type": "mcp_authentication_failed_error", "retry_status": {"type": "terminal"}},
            ),
            {"response_status": "error", "error_type": "auth_error"},
        ),
        (_whole_idle("refusal"), {"response_status": "error", "error_type": "content_filter"}),
        (_whole_idle("budget_reached"), {"response_status": "incomplete", "error_type": "max_budget_usd"}),
        (_whole_idle("retries_exhausted"), {"response_status": "error", "error_type": "api_error"}),
    ],
    ids=["end_turn", "terminated", "terminal error", "refusal", "budget_reached", "retries_exhausted"],
)
def test_carried_event_borrowed_ending_only(analytics, asynchronous, ending, outcome):
    def check(events):
        response = _whole_properties(events, "ai_response_received")[-1]
        assert response.items() >= {**outcome, "llm_call_count": 1}.items()

    _across_whole_state(
        analytics, "reconnect", asynchronous, [_whole_event("user.message"), _whole_call()], [ending], check
    )


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("path", ["reconnect", "pause"])
def test_carried_event_requires_action_only_preserves_approval_across(analytics, path, asynchronous):
    def check(events):
        response = _whole_properties(events, "ai_response_received")[-1]
        assert response["response_status"] == "paused"
        assert response["pause_reason"] == "approval"

    _across_whole_state(
        analytics,
        path,
        asynchronous,
        [
            _whole_event("user.message"),
            _whole_call(),
            _whole_event("agent.tool_use", id="approval", name="tool", evaluated_permission="ask"),
        ],
        [_whole_idle("requires_action", ["approval"])],
        check,
    )


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("path", ["reconnect", "pause"])
@pytest.mark.parametrize("kind", ["agent.tool_use", "agent.custom_tool_use"])
@pytest.mark.parametrize("running", [False, True])
def test_carried_event_child_blocking_before_primary_events_across(
    analytics, path, kind, running, asynchronous
):
    def check(events):
        response = _whole_properties(events, "ai_response_received")[-1]
        assert response["response_status"] == "paused"
        assert response["pause_reason"] == (
            "deferred_tool" if kind == "agent.custom_tool_use" else "approval"
        )

    _across_whole_state(
        analytics,
        path,
        asynchronous,
        [_whole_event("user.message"), _whole_call()],
        [
            *([_whole_event("session.status_running")] if running else []),
            _whole_event(
                kind,
                id="child-blocking",
                session_thread_id="child",
                evaluated_permission="ask",
                name="child tool",
            ),
            _whole_event("agent.thinking"),
            _whole_idle("requires_action", ["child-blocking"]),
        ],
        check,
    )


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("path", ["reconnect", "pause"])
@pytest.mark.parametrize("start", ["user.message", "session.status_running", "session.status_rescheduled"])
def test_carried_event_retry_before_request_start_or_output_across(analytics, path, start, asynchronous):
    def check(events):
        assert _whole_properties(events, "ai_llm_response_received")[-1]["error_type"] == "rate_limit"

    error = _whole_event(
        "session.error", error={"type": "model_rate_limited_error", "retry_status": {"type": "retrying"}}
    )
    _across_whole_state(
        analytics,
        path,
        asynchronous,
        [_whole_event(start), error],
        [_whole_call(is_error=True), _whole_idle()],
        check,
        control_first=[
            _whole_event(start),
            _whole_event("span.model_request_start", id="control-start"),
            error,
        ],
    )


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_carried_event_retry_only_opening_restores_borrowed_state(analytics, asynchronous):
    def check(events):
        assert _whole_properties(events, "ai_llm_response_received")[-1]["error_type"] == "rate_limit"

    _across_whole_state(
        analytics,
        "reconnect",
        asynchronous,
        [_whole_event("user.message"), _whole_event("span.model_request_start", id="request")],
        [
            _whole_event(
                "session.error",
                error={"type": "model_rate_limited_error", "retry_status": {"type": "retrying"}},
            ),
            _whole_call(is_error=True, model_request_start_id="request"),
            _whole_idle(),
        ],
        check,
    )


@pytest.mark.parametrize("borrowed", [False, True])
def test_metadata_leaves_carried_state_unopened(analytics, borrowed):
    interaction = start_interaction(emit_prompt=False) if borrowed else None
    first = _whole_tracker("metadata", interaction)
    first.observe(_whole_event("user.message"))
    first.observe(_whole_idle("requires_action"))
    first.close()
    second = _whole_tracker("metadata", interaction)
    for kind in ["session.updated", "session.usage", "session.thread_created"]:
        second.observe(_whole_event(kind, session_thread_id="child"))
        assert second._turn is None
    second.close()
    entries = claude_managed_agents._borrowed_turns if borrowed else claude_managed_agents._paused_turns
    assert "metadata" in entries
    if interaction is not None:
        interaction.end()


def test_an_ending_in_another_interaction_cannot_adopt_borrowed_state(analytics):
    owner = start_interaction(emit_prompt=False)
    first = _whole_tracker("different-owner", owner)
    first.observe(_whole_event("user.message"))
    first.observe(_whole_call())
    first.close()
    other = start_interaction(emit_prompt=False)
    second = _whole_tracker("different-owner", other)
    second.observe(_whole_idle())
    assert second._turn is None
    assert claude_managed_agents._borrowed_turns["different-owner"].interaction is owner
    second.close()
    other.end()
    owner.end()


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("path", ["reconnect", "pause"])
def test_request_keeps_starting_model_and_agent_across(analytics, path, asynchronous):
    def check(events):
        calls = _whole_properties(events, "ai_llm_response_received")
        assert len(calls) == 1
        assert calls[0]["model"] == "claude-haiku-5-5"
        assert calls[0]["agent_name"] == "original"
        assert calls[0]["cost_usd"] == 0.000014

    _across_whole_state(
        analytics,
        path,
        asynchronous,
        [_whole_event("user.message"), _whole_event("span.model_request_start", id="request")],
        [_whole_call(model_request_start_id="request"), _whole_idle()],
        check,
        {"model": "different-model", "agent_name": "replacement"},
    )


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("path", ["reconnect", "pause"])
def test_interrupt_survives(analytics, path, asynchronous):
    def check(events):
        assert _whole_properties(events, "ai_response_received")[-1]["response_status"] == "cancelled"

    _across_whole_state(
        analytics,
        path,
        asynchronous,
        [_whole_event("user.message"), _whole_event("user.interrupt")],
        [_whole_call(), _whole_idle()],
        check,
    )


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("path", ["reconnect", "pause"])
def test_grader_keeps_primary_model_across(analytics, path, asynchronous):
    def check(events):
        responses = _whole_properties(events, "ai_response_received")
        assert responses[-1]["primary_model"] == "claude-haiku-5-5"
        assert sum(p.get("compaction_count", 0) for p in responses) == 1
        assert sum(p["llm_call_count"] for p in responses) == 2

    _across_whole_state(
        analytics,
        path,
        asynchronous,
        [
            _whole_event("user.message"),
            _whole_call(),
            _whole_event("agent.thread_context_compacted"),
            _whole_event("span.outcome_evaluation_start", id="grader"),
        ],
        [
            _whole_event(
                "span.outcome_evaluation_end",
                outcome_evaluation_start_id="grader",
                usage={"input_tokens": 100},
            ),
            _whole_idle(),
        ],
        check,
    )


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("path", ["reconnect", "pause"])
def test_retry_error_without_request_start_survives(analytics, path, asynchronous):
    def check(events):
        assert _whole_properties(events, "ai_llm_response_received")[-1]["error_type"] == "rate_limit"

    first = [
        _whole_event("user.message"),
        _whole_event("agent.message", content=[{"type": "text", "text": "partial"}]),
        _whole_event(
            "session.error", error={"type": "model_rate_limited_error", "retry_status": {"type": "retrying"}}
        ),
    ]
    # The control reads the start; the split stream joins mid-request, as in Node.
    control = [first[0], _whole_event("span.model_request_start", id="uninterrupted-start"), *first[1:]]
    _across_whole_state(
        analytics,
        path,
        asynchronous,
        first,
        [_whole_call(is_error=True), _whole_idle()],
        check,
        control_first=control,
    )


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("path", ["reconnect", "pause"])
def test_subagent_approval_alone_survives(analytics, path, asynchronous):
    def check(events):
        assert _whole_properties(events, "ai_response_received")[-1]["pause_reason"] == "approval"

    _across_whole_state(
        analytics,
        path,
        asynchronous,
        [
            _whole_event("user.message"),
            _whole_event(
                "agent.tool_use",
                id="child-tool",
                session_thread_id="child",
                evaluated_permission="ask",
                name="approval",
            ),
        ],
        [_whole_event("agent.thinking"), _whole_idle("requires_action", ["child-tool"])],
        check,
    )


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_tool_keeps_starting_agent_across_pause(analytics, asynchronous):
    def check(events):
        tools = [
            t for p in _whole_properties(events, "ai_response_received") for t in p.get("tool_breakdown", [])
        ]
        assert len(tools) == 1
        assert tools[0]["agent_name"] == "original"
        assert tools[0]["tool_name"] == "lookup"
        assert tools[0]["call_count"] == 1
        assert tools[0].get("error_count", 0) == 0

    _across_whole_state(
        analytics,
        "pause",
        asynchronous,
        [
            _whole_event("user.message"),
            _whole_event("agent.custom_tool_use", id="tool", name="lookup", input={}),
        ],
        [_whole_event("user.custom_tool_result", custom_tool_use_id="tool", content="done"), _whole_idle()],
        check,
        {"agent_name": "replacement"},
    )


def _whole_tracker(session="inspect", interaction=None):
    return claude_managed_agents._SessionTracker(
        session={"id": session},
        model=None,
        agent_name=None,
        analytics=None,
        interaction=interaction,
        conversation_id=None,
        options={},
    )


def test_covers_every_real_opened_turn_field_with_state_or_the_explicit_stream_local_list(analytics):
    from dataclasses import fields

    tracker = _whole_tracker()
    tracker.observe(_whole_event("user.message"))
    turn = tracker._turn
    assert turn is not None
    locals_ = set(claude_managed_agents._STREAM_LOCAL_TURN_KEYS)
    assert {f.name for f in fields(turn)} == {"state", *locals_}
    assert {f.name for f in fields(turn.state)} == {
        "continuation",
        "prompted",
        "prompt_text",
        "starts",
        "model_error",
        "request_text",
        "calls",
        "tools",
        "recorded",
        "waiting",
        "outstanding",
        "answered",
        "blocking",
        "answer",
        "interrupted",
        "error_type",
        "compactions",
        "prompt_sent",
        "last_model",
        "has_grader",
        "request_seen",
    }
    assert not locals_.intersection(f.name for f in fields(turn.state))
    tracker.close()


def test_bounds_carried_entries_and_every_turn_state_map_and_evicts_the_oldest(analytics):
    rudderstack.ai.configure(limits={"max_map_entries": 2})
    tracker = _whole_tracker()
    tracker.observe(_whole_event("user.message"))
    turn = tracker._turn
    assert turn is not None
    for entries in (
        turn.state.starts,
        turn.state.recorded,
        turn.state.blocking,
        turn.state.outstanding,
        turn.state.tools,
    ):
        for key in ("oldest", "middle", "newest"):
            entries[key] = None
        assert list(entries) == ["middle", "newest"]
        entries.clear()  # synthetic values must not be consumed by normal flush
    for key in ("oldest", "middle", "newest"):
        turn.state.answered.add(key)
    assert list(turn.state.answered) == ["middle", "newest"]
    tracker.close()
    _clear_sessions()
    for borrowed in (False, True):
        interaction = start_interaction(emit_prompt=False) if borrowed else None
        for session in ("oldest", "middle", "newest"):
            tracker = _whole_tracker(session, interaction)
            tracker.observe(_whole_event("user.message"))
            tracker.observe(_whole_idle("requires_action"))
            tracker.close()
        entries = claude_managed_agents._borrowed_turns if borrowed else claude_managed_agents._paused_turns
        assert list(entries) == ["middle", "newest"]
        if interaction is not None:
            interaction.end()
        _clear_sessions()


def test_full_tool_buffer_flushes_before_oldest_draft_is_lost(analytics):
    rudderstack.ai.configure(limits={"max_map_entries": 2}, tool_breakdown=True)
    tracker = _whole_tracker()
    tracker.observe(_whole_event("user.message"))
    turn = tracker._turn
    assert turn is not None
    for key in ("oldest", "middle", "newest"):
        tracker.observe(_whole_event("agent.custom_tool_use", id=key, name=key))
        assert len(turn.state.tools) <= 2
    assert list(turn.state.tools) == ["newest"]
    assert list(turn.state.recorded) == ["oldest", "middle"]
    tracker.observe(_whole_idle())
    assert {
        t["tool_name"]
        for p in _whole_properties(analytics.events, "ai_response_received")
        for t in p.get("tool_breakdown", [])
    } == {
        "oldest",
        "middle",
        "newest",
    }


# Names and expectations mirror Node commit 7c9b5ec, through both installed SDK parsers.
_PREVIEW_CASES = [
    ("fresh_off", "preview-only fresh turn (capture false), buffered control"),
    ("fresh_on", "preview-only fresh turn (capture true), buffered control"),
    ("resume", "previews after a pause resume the answer, buffered control"),
    ("interrupt", "interrupt before the buffered message has no answer or call text"),
    (
        "replace_pause",
        "previews then buffered message record only buffered text without double counting",
    ),
    (
        "replace_stream",
        "previews and buffered message in one stream record only buffered output",
    ),
    ("end", "preview-only output is absent on end, buffered control"),
    ("error", "preview-only output is absent on error, buffered control"),
    ("close", "preview-only output is absent on close, buffered control"),
    ("thinking", "thinking previews open a turn without answer text, buffered control"),
    ("dedup", "preview IDs do not mark buffered events as read, buffered control"),
    ("bounds", "carries preview-opened state through pause without storing preview text"),
    ("redaction", "only buffered text uses capture and redaction rules"),
]


def _preview_start(event_id="message", kind="agent.message"):
    return {"type": "event_start", "event": {"type": kind, "id": event_id}}


def _preview_delta(value, event_id="message"):
    return {
        "type": "event_delta",
        "event_id": event_id,
        "delta": {"type": "content_delta", "index": 0, "content": {"type": "text", "text": value}},
    }


def _preview_message(value, event_id="message"):
    return {"type": "agent.message", "id": event_id, "content": [{"type": "text", "text": value}]}


def _preview_stream(events, asynchronous, stop_after=None):
    """Exercise event_deltas with real SDK models and mocked SSE, without network access."""
    options = {"user_id": "u", "session": {"id": "previews"}, "model": "claude-haiku-5-5"}

    def handle(request):
        assert request.url.params.get_list("event_deltas[]") == ["agent.message", "agent.thinking"]
        body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())

    if asynchronous:

        async def read():
            async with anthropic.AsyncAnthropic(
                api_key="test",
                http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)),
            ) as client:
                source = await client.beta.sessions.events.stream(
                    "previews", event_deltas=["agent.message", "agent.thinking"]
                )
                async with contextlib.aclosing(atrack_session_events(source, **options)) as tracked:
                    count = 0
                    async for event in tracked:
                        assert hasattr(event, "model_dump")
                        count += 1
                        if count == stop_after:
                            break

        asyncio.run(read())
    else:
        with anthropic.Anthropic(
            api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handle))
        ) as client:
            source = client.beta.sessions.events.stream(
                "previews", event_deltas=["agent.message", "agent.thinking"]
            )
            with contextlib.closing(track_session_events(source, **options)) as tracked:
                for count, event in enumerate(tracked, 1):
                    assert hasattr(event, "model_dump")
                    if count == stop_after:
                        break


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("case", [c[0] for c in _PREVIEW_CASES], ids=[c[1] for c in _PREVIEW_CASES])
def test_preview_events(analytics, asynchronous, case):
    rudderstack.ai.configure(
        capture_content=case != "fresh_off",
        emit_llm_calls=True,
        **({"redact": lambda _: "masked"} if case == "redaction" else {}),
        **({"limits": {"max_map_entries": 2}} if case == "bounds" else {}),
    )

    def stream(events, stop_after=None):
        _preview_stream(events, asynchronous, stop_after)

    for preview in [True] if case == "bounds" else [False, True]:
        _clear_sessions()
        before = len(analytics.events)

        def properties(name, before=before):
            return _whole_properties(analytics.events[before:], name)

        def output(value, preview=preview):
            return [_preview_start(), _preview_delta(value)] if preview else [_preview_message(value)]

        if case in ("fresh_off", "fresh_on"):
            stream(
                [_preview_start(), _preview_delta("partial"), _preview_delta(" answer")]
                if preview
                else [_preview_message("partial answer")]
            )
            assert len(properties("ai_user_prompt_created")) == 1
            assert len(properties("ai_response_received")) == 1
            response = properties("ai_response_received")[0]
            assert response["response_status"] == "cancelled"
            assert response.get("response_text") == (
                "partial answer" if case == "fresh_on" and not preview else None
            )
        elif case == "resume":
            stream([_whole_event("user.message"), _whole_idle("requires_action")])
            stream(output("resumed"), stop_after=2 if preview else 1)
            responses = properties("ai_response_received")
            assert [r["response_status"] for r in responses] == ["paused", "cancelled"]
            assert responses[1]["interaction_id"] == responses[0]["interaction_id"]
            assert responses[1].get("response_text") == (None if preview else "resumed")
            assert len(properties("ai_user_prompt_created")) == 1
        elif case == "interrupt":
            stream(
                [
                    _whole_event("user.message"),
                    _whole_event("span.model_request_start", id="request"),
                    *output("partial"),
                    _whole_event("user.interrupt"),
                    _whole_call(is_error=True, model_request_start_id="request"),
                    _whole_idle(),
                ]
            )
            response = properties("ai_response_received")[-1]
            assert response["response_status"] == "cancelled"
            assert response.get("response_text") == (None if preview else "partial")
            assert [p.get("output_text") for p in properties("ai_llm_response_received")] == [
                None if preview else "partial"
            ]
        elif case in ("replace_pause", "bounds"):
            value = "partial" if case == "bounds" else "preview-only text"
            stream([*output(value if preview else "complete"), _whole_idle("requires_action")])
            assert len(properties("ai_response_received")) == 1
            carried = claude_managed_agents._paused_turns["previews"].state
            if preview:
                assert carried.answer is None
                assert carried.request_text is None
                assert not hasattr(carried, "provisional")
            stream([_preview_message("complete"), _whole_call(), _whole_idle()])
            assert properties("ai_response_received")[-1]["response_text"] == "complete"
            assert [p.get("output_text") for p in properties("ai_llm_response_received")] == ["complete"]
            if case == "bounds":
                tracker = _whole_tracker()
                for event_id in ("oldest", "middle", "newest"):
                    tracker.observe(_preview_start(event_id))
                    tracker.observe(_preview_delta("x" * 40_000, event_id))
                assert not hasattr(tracker._turn.state, "provisional")
                assert tracker._turn.state.answer is None
                assert tracker._turn.state.request_text is None
                tracker.close()
        elif case == "replace_stream":
            tracker = _whole_tracker("previews")
            if preview:
                tracker.observe(_preview_start())
                tracker.observe(_preview_delta("preview-only text"))
                assert not hasattr(tracker._turn.state, "provisional")
                assert tracker._turn.state.answer is None
                assert tracker._turn.state.request_text is None
            tracker.observe(_preview_message("complete"))
            tracker.observe(_whole_call())
            tracker.observe(_whole_idle())
            tracker.close()
            assert properties("ai_response_received")[-1]["response_text"] == "complete"
            assert [p.get("output_text") for p in properties("ai_llm_response_received")] == ["complete"]
        elif case in ("end", "error", "close"):
            ending = (
                [_whole_idle()]
                if case == "end"
                else [
                    _whole_event(
                        "session.error",
                        error={
                            "type": "mcp_authentication_failed_error",
                            "retry_status": {"type": "terminal"},
                        },
                    )
                ]
                if case == "error"
                else []
            )
            stream([*output("partial"), *ending])
            response = properties("ai_response_received")[-1]
            assert response.get("response_text") == (None if preview else "partial")
            assert (
                response["response_status"]
                == {"end": "success", "error": "error", "close": "cancelled"}[case]
            )
        elif case == "thinking":
            stream(
                [_preview_start("thinking", "agent.thinking")]
                if preview
                else [_whole_event("agent.thinking", id="thinking")]
            )
            assert len(properties("ai_user_prompt_created")) == 1
            assert len(properties("ai_response_received")) == 1
            assert properties("ai_response_received")[0].get("response_text") is None
        elif case == "dedup":
            stream(
                [
                    *(
                        [
                            {**_preview_start(), "id": "message"},
                            {**_preview_delta("partial"), "id": "message"},
                        ]
                        if preview
                        else []
                    ),
                    _preview_message("complete"),
                    _preview_message("complete"),
                    _whole_call(),
                    _whole_idle(),
                ]
            )
            assert properties("ai_response_received")[-1]["response_text"] == "complete"
            assert [p.get("output_text") for p in properties("ai_llm_response_received")] == ["complete"]
        elif case == "redaction":
            stream([*output("private"), _whole_call(), _whole_idle()])
            assert properties("ai_response_received")[-1].get("response_text") == (
                None if preview else "masked"
            )
            assert properties("ai_llm_response_received")[0].get("output_text") == (
                None if preview else "masked"
            )
            assert "private" not in json.dumps(analytics.events[before:])


# Node 437d241 stream endings, including Python's cancellation and SDK exception kinds.
_STREAM_ENDINGS = [
    "clean EOF",
    "CancelledError",
    "GeneratorExit",
    "KeyboardInterrupt",
    "TimeoutError",
    "APITimeoutError",
    "APIConnectionError",
    "APIStatusError",
    "RuntimeError",
]


def _stream_failure(ending):
    request = httpx2.Request("GET", "https://api.anthropic.com")
    if ending == "APITimeoutError":
        return anthropic.APITimeoutError(request=request)
    if ending == "APIConnectionError":
        return anthropic.APIConnectionError(message="stream failed", request=request)
    if ending == "APIStatusError":
        return anthropic.APIStatusError(
            "stream failed", response=httpx2.Response(500, request=request), body=None
        )
    return {
        "CancelledError": asyncio.CancelledError,
        "GeneratorExit": GeneratorExit,
        "KeyboardInterrupt": KeyboardInterrupt,
        "TimeoutError": TimeoutError,
        "RuntimeError": RuntimeError,
    }[ending]("stream failed")


def _read_stream_ending(events, ending, asynchronous, **options):
    failure = None if ending == "clean EOF" else _stream_failure(ending)

    def source():
        yield from events
        if failure is not None:
            raise failure

    async def asource():
        for event in events:
            yield event
        if failure is not None:
            raise failure

    tracked = (
        atrack_session_events(asource(), **options)
        if asynchronous
        else track_session_events(source(), **options)
    )
    if failure is None:
        _drain(tracked, asynchronous)
    else:
        with pytest.raises(type(failure)) as caught:
            _drain(tracked, asynchronous)
        assert caught.value is failure


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("borrowed", [False, True], ids=["owned", "borrowed"])
@pytest.mark.parametrize("ending", _STREAM_ENDINGS)
def test_pauses_a_waiting_answer_across_stream_endings(
    analytics, monkeypatch, asynchronous, borrowed, ending
):
    """pauses a waiting answer across %s (borrowed %s)"""
    rudderstack.ai.configure(tool_breakdown=True, limits=None)
    session = {**FIXTURE["session"], "id": f"sesn_wait_{ending}_{borrowed}_{asynchronous}"}
    first = [
        {"id": "wait_running", "type": "session.status_running"},
        {"id": "wait_prompt", "type": "user.message", "content": []},
        _whole_call(id="wait_call", is_error=False),
        {"id": "wait_tool", "type": "agent.custom_tool_use", "name": "lookup", "input": {}},
        {"id": "wait_idle", **_whole_idle("requires_action", ["wait_tool"])},
    ]
    second = [
        {
            "id": "wait_result",
            "type": "user.custom_tool_result",
            "custom_tool_use_id": "wait_tool",
            "is_error": True,
        },
        {"id": "wait_end", **_whole_idle()},
    ]

    def read():
        _read_stream_ending(first, ending, asynchronous, session=session)
        rudderstack.ai.flush()

    def finish():
        _drain(_wrap(second, asynchronous, session=session), asynchronous)

    if borrowed:
        with ai_interaction(user_id="u") as caller:
            hints = []
            original = caller.note_outcome

            def note(*args):
                hints.append(args)
                original(*args)

            monkeypatch.setattr(caller, "note_outcome", note)
            read()
            assert hints[-1] == ("paused", None, "deferred_tool")
            assert not analytics.named("ai_response_received")
            finish()
    else:
        read()
        response = analytics.one("ai_response_received")["properties"]
        assert response["response_status"] == "paused"
        assert response["tool_call_count"] == 0
        finish()
    rudderstack.ai.flush()
    responses = _whole_properties(analytics.events, "ai_response_received")
    assert [r["response_status"] for r in responses] == (["success"] if borrowed else ["paused", "success"])
    assert len({r["interaction_id"] for r in responses}) == 1
    assert sum(r["tool_call_count"] for r in responses) == 1
    (tool,) = responses[-1]["tool_breakdown"]
    assert (tool["tool_name"], tool["call_count"], tool["error_count"]) == ("lookup", 1, 1)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("ending", _STREAM_ENDINGS)
def test_carries_an_unfinished_caller_turn_across_stream_endings_and_replay(analytics, asynchronous, ending):
    """carries an unfinished caller turn across %s and replay"""
    rudderstack.ai.configure(tool_breakdown=True, capture_content=True, emit_llm_calls=True, limits=None)
    first = [
        {"id": "carry_prompt", "type": "user.message", "content": []},
        _whole_call(id="carry_call", is_error=False),
        {"id": "carry_tool", "type": "agent.tool_use", "name": "bash", "input": {}},
        {"id": "carry_start", "type": "span.model_request_start"},
        _preview_message("carried output", "carry_text"),
    ]
    session = FIXTURE["session"]
    with ai_interaction(user_id="u"):
        _read_stream_ending(first, ending, asynchronous, session=session)
        _drain(
            _wrap(
                [
                    *first,
                    {
                        "id": "carry_result",
                        "type": "agent.tool_result",
                        "tool_use_id": "carry_tool",
                        "is_error": True,
                    },
                    _whole_event(
                        "span.model_request_end",
                        id="carry_call_end",
                        is_error=False,
                        model_request_start_id="carry_start",
                        model_usage={"input_tokens": 5, "output_tokens": 1},
                    ),
                    {"id": "carry_end", **_whole_idle()},
                ],
                asynchronous,
                session=session,
            ),
            asynchronous,
        )
        assert not claude_managed_agents._borrowed_turns
    rudderstack.ai.flush()
    response = analytics.one("ai_response_received")["properties"]
    assert (response["response_status"], response["llm_call_count"], response["tool_call_count"]) == (
        "success",
        2,
        1,
    )
    (tool,) = response["tool_breakdown"]
    assert (tool["tool_name"], tool["call_count"], tool["error_count"]) == ("bash", 1, 1)
    assert (
        _whole_properties(analytics.events, "ai_llm_response_received")[-1]["output_text"] == "carried output"
    )


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_cancels_a_primary_thread_interrupt_after_the_cassette_thread_statuses(analytics, asynchronous):
    cassette = json.loads((SPEC / "cassettes" / "claude-managed-agents-tools.json").read_text())
    events = [e["payload"] for i in cassette["interactions"] for e in i["response"].get("events", [])]
    idle = next(i for i, e in enumerate(events) if e["type"] == "session.thread_status_idle")
    primary = events[idle]["session_thread_id"]
    assert events[1]["type"] == "session.thread_status_running"
    assert events[1]["session_thread_id"] == primary
    _drain(
        _wrap(
            [
                *events[: idle + 1],
                {"id": "primary_interrupt", "type": "user.interrupt", "session_thread_id": primary},
                {"id": "primary_end", **_whole_idle()},
            ],
            asynchronous,
            session=FIXTURE["session"],
        ),
        asynchronous,
    )
    rudderstack.ai.flush()
    response = analytics.one("ai_response_received")["properties"]
    assert (response["response_status"], response["error_type"]) == ("cancelled", "cancelled")


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("option", "context", "session_id", "expected"),
    [
        ("option", "context", "session", "option"),
        (None, "context", "session", "context"),
        (None, None, "session", "session"),
        (None, None, None, None),
    ],
)
def test_resolves_conversation_ids_in_order(analytics, asynchronous, option, context, session_id, expected):
    def read():
        _drain(
            _wrap(
                SCENARIOS["two_turns"]["streams"][0]["events"],
                asynchronous,
                conversation_id=option,
                session={"id": session_id} if session_id else None,
                model=FIXTURE["price"]["model"],
            ),
            asynchronous,
        )
        rudderstack.ai.flush()

    with ai_context(conversation_id=context):
        read()
    ids = [r["conversation_id"] for r in _whole_properties(analytics.events, "ai_response_received")]
    assert len(ids) == 2
    assert ids[0] == expected if expected else isinstance(ids[0], str) and bool(ids[0])
    assert ids[1] == ids[0]
    if expected is None:
        read()
        next_ids = [
            r["conversation_id"] for r in _whole_properties(analytics.events, "ai_response_received")
        ][2:]
        assert len(next_ids) == 2
        assert next_ids[0] != ids[0]
        assert next_ids[1] == next_ids[0]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("kind", "error_type"),
    [
        ("billing_error", "rate_limit"),
        ("credential_host_unreachable_error", "connection_error"),
        ("repository_forbidden_error", "auth_error"),
    ],
)
def test_maps_session_errors(analytics, asynchronous, kind, error_type):
    """maps session %s to %s"""
    _drain(
        _wrap(
            [
                {"id": "mapping_prompt", "type": "user.message", "content": []},
                {"id": "mapping_error", "type": "session.error", "error": {"type": kind}},
                {"id": "mapping_idle", **_whole_idle("retries_exhausted")},
            ],
            asynchronous,
            session=FIXTURE["session"],
        ),
        asynchronous,
    )
    rudderstack.ai.flush()
    response = analytics.one("ai_response_received")["properties"]
    assert (response["response_status"], response["error_type"]) == ("error", error_type)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "path",
    [
        "fresh",
        "interrupted",
        "ended",
        "errored",
        "closed",
        "paused-then-resumed",
        "caller-interaction",
        "spill",
    ],
)
def test_never_records_preview_text(analytics, asynchronous, path):
    rudderstack.ai.configure(
        capture_content=True,
        emit_llm_calls=True,
        **({"limits": {"max_calls_per_interaction": 1}} if path == "spill" else {}),
    )

    def previews(suffix):
        unindexed = _preview_delta(f"preview-unindexed-{suffix}", f"message-{suffix}")
        del unindexed["delta"]["index"]
        start = _preview_start(f"message-{suffix}")
        start["event"]["content"] = [{"type": "text", "text": f"preview-start-{suffix}"}]
        return [
            start,
            _preview_delta(f"preview-message-{suffix}", f"message-{suffix}"),
            unindexed,
            _preview_start(f"thinking-{suffix}", "agent.thinking"),
            _preview_delta(f"preview-thinking-{suffix}", f"thinking-{suffix}"),
        ]

    def run():
        if path == "paused-then-resumed":
            _preview_stream(
                [*previews("paused"), _whole_call(), _whole_idle("requires_action")], asynchronous
            )
            _preview_stream([*previews("resumed"), _whole_call(), _whole_idle()], asynchronous)
            answers = _whole_properties(analytics.events, "ai_response_received")
            assert [r["response_status"] for r in answers] == ["paused", "success"]
            assert answers[1]["interaction_id"] == answers[0]["interaction_id"]
        else:
            events = [
                *previews(path),
                *([_whole_event("user.interrupt")] if path == "interrupted" else []),
                _whole_call(**({"is_error": True} if path == "interrupted" else {})),
                *([_whole_idle()] if path in ("ended", "interrupted", "spill") else []),
                *(
                    [
                        _whole_event(
                            "session.error",
                            error={
                                "type": "model_request_failed_error",
                                "retry_status": {"type": "terminal"},
                            },
                        )
                    ]
                    if path == "errored"
                    else []
                ),
            ]
            _preview_stream(events, asynchronous, len(events) if path == "closed" else None)

    if path == "caller-interaction":
        with ai_interaction(user_id="u"):
            run()
    else:
        run()
    rudderstack.ai.flush()
    assert len(analytics.named("ai_user_prompt_created")) == 1
    assert analytics.named("ai_response_received")
    assert analytics.named("ai_llm_response_received")
    assert "preview-" not in json.dumps(analytics.events)
    for event in analytics.events:
        assert "response_text" not in event["properties"]
        assert "output_text" not in event["properties"]
