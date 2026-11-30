"""Pending tools count and emit their declared events once in the resumed segment."""

import json
import logging
import math
import threading
import time

import pytest

from conftest import continue_from_pause as continue_from_pause
from rudderstack.ai import Interaction, _core, configure, start_interaction

MODES = ["in-process", "json"]


def call(interaction, agent_name=None, input_tokens=10):
    interaction.record_call(
        provider="openai", model="gpt-4o", input_tokens=input_tokens, agent_name=agent_name
    )


def tool(interaction, tool_call_id, name, **kwargs):
    interaction.record_tool_call(tool_call_ids=[tool_call_id], tool_names=[name], **kwargs)


def portable(snapshot):
    return json.loads(json.dumps(snapshot))


def segments(analytics):
    return [e["properties"] for e in analytics.named("ai_response_received")]


def tool_counts(analytics):
    return [p["tool_call_count"] for p in segments(analytics)]


def tool_events(analytics, event):
    return [
        (e["properties"].get("tool_call_id"), e["properties"]["tool_status"]) for e in analytics.named(event)
    ]


continued = continue_from_pause(portable)


@pytest.mark.parametrize("mode", MODES)
def test_is_counted_once_after_resume_with_its_declared_event_fired_once(analytics, mode):
    configure(event_rules={"tools": {"approve_me": {"event": "Approved"}}}, tool_breakdown=True)
    first = start_interaction(user_id="u")
    call(first)
    tool(first, "call_1", "approve_me")
    i = continued(first, mode)
    tool(i, "call_1", "approve_me")
    i.record_tool_result("call_1", result="ok", error=False)
    call(i, input_tokens=20)
    i.end()
    assert tool_counts(analytics) == [0, 1]
    assert "tool_breakdown" not in segments(analytics)[0]
    assert segments(analytics)[1]["tool_breakdown"] == [
        {"tool_name": "approve_me", "call_count": 1, "error_count": 0}
    ]
    assert tool_events(analytics, "Approved") == [("call_1", "success")]


@pytest.mark.parametrize("mode", MODES)
def test_counts_a_denied_execution_once_with_its_error_after_resume(analytics, mode):
    configure(event_rules={"tools": {"approve_me": {"event": "Approved"}}}, tool_breakdown=True)
    first = start_interaction(user_id="u")
    call(first)
    tool(first, "call_1", "approve_me")
    i = continued(first, mode)
    tool(i, "call_1", "approve_me")
    i.record_tool_result("call_1", error=True, error_type="denied")
    i.end()
    assert tool_counts(analytics) == [0, 1]
    assert segments(analytics)[1]["tool_breakdown"] == [
        {"tool_name": "approve_me", "call_count": 1, "error_count": 1, "error_types": {"denied": 1}}
    ]
    assert tool_events(analytics, "Approved") == [("call_1", "denied")]


@pytest.mark.parametrize("mode", MODES)
def test_merges_a_record_tool_result_after_resume_into_the_carried_tool(analytics, mode):
    configure(event_rules={"tools": {"approve_me": {"event": "Approved"}}})
    first = start_interaction(user_id="u")
    call(first)
    tool(first, "call_1", "approve_me")
    i = continued(first, mode)
    i.record_tool_result("call_1", result="ok", error=False, duration_ms=5)
    i.end()
    assert tool_counts(analytics) == [0, 1]
    assert tool_events(analytics, "Approved") == [("call_1", "success")]


@pytest.mark.parametrize("mode", MODES)
def test_counts_a_tool_still_unresolved_at_the_resumed_end_there_as_unknown(analytics, mode):
    configure(event_rules={"tools": {"approve_me": {"event": "Approved"}}})
    first = start_interaction(user_id="u")
    call(first)
    tool(first, "call_1", "approve_me")
    i = continued(first, mode)
    i.end()
    assert tool_counts(analytics) == [0, 1]
    assert tool_events(analytics, "Approved") == [("call_1", "unknown")]


@pytest.mark.parametrize("mode", MODES)
def test_counts_a_tool_from_an_agents_earlier_call_at_pause_and_carries_one_from_its_latest_call(
    analytics, mode
):
    configure(event_rules={"tools": {"lookup": {"event": "Looked Up"}}})
    first = start_interaction(user_id="u")
    call(first, "researcher")
    tool(first, "early", "lookup")
    call(first, "researcher")
    tool(first, "late", "lookup")
    i = continued(first, mode)
    assert tool_events(analytics, "Looked Up") == [("early", "unknown")]
    tool(i, "late", "lookup")
    i.record_tool_result("late", result="ok", error=False)
    i.end()
    assert tool_counts(analytics) == [1, 1]
    assert tool_events(analytics, "Looked Up") == [("early", "unknown"), ("late", "success")]


@pytest.mark.parametrize("mode", MODES)
def test_inherits_the_previous_calls_agent_and_is_re_evaluated_at_a_second_pause(analytics, mode):
    configure(event_rules={"tools": {"search": {"event": "Searched"}}})
    first = start_interaction(user_id="u")
    call(first, "researcher")
    # No agent of its own: the researcher's, so the planner's later call leaves it pending.
    tool(first, "r1", "search")
    call(first, "planner")
    second = continued(first, mode)
    assert tool_counts(analytics) == [0]
    call(second, "planner")
    third = continued(second, mode)
    # Still no later researcher call: carried again.
    assert tool_counts(analytics) == [0, 0]
    call(third, "researcher")
    third.pause()
    # The researcher moved on without running it: counted at this pause, as unknown.
    assert tool_counts(analytics) == [0, 0, 1]
    assert tool_events(analytics, "Searched") == [("r1", "unknown")]


@pytest.mark.parametrize("mode", MODES)
def test_runs_its_declared_rules_when_it_settles_after_resume_not_at_pause(analytics, mode):
    when_calls = []
    properties_calls = []

    def when(args, result):
        when_calls.append((args, result))
        return True

    def properties(args, result):
        properties_calls.append((args, result))
        return {
            "query": args.get("q", "none") if isinstance(args, dict) else "none",
            "kind": type(result).__name__,
        }

    configure(
        event_rules={"tools": {"search": {"event": "Searched", "when": when, "properties": properties}}}
    )
    first = start_interaction(user_id="u")
    call(first)
    tool(first, "call_1", "search", tool_args=[{"q": "raw-query"}])
    snapshot = first.pause()
    assert when_calls == []
    assert properties_calls == []
    assert len(snapshot["pending_tools"]) == 1
    assert "rule_outcome" not in snapshot["pending_tools"][0]
    assert "raw-query" not in json.dumps(snapshot)
    i = first
    if mode == "in-process":
        first.resume()
    else:
        i = start_interaction(resume=portable(snapshot))
    tool(i, "call_1", "search")
    i.record_tool_result("call_1", result="ok", error=False)
    i.end()
    assert len(when_calls) == 1
    # Snapshots carry no arguments: after a JSON restore only the execution record's are seen.
    sent = analytics.one("Searched")["properties"]
    assert sent["query"] == ("raw-query" if mode == "in-process" else "none")
    assert sent["kind"] == "str"
    assert sent["tool_status"] == "success"


@pytest.mark.parametrize("mode", MODES)
def test_counts_tools_without_an_id_or_with_an_outcome_at_pause_as_before(analytics, mode):
    configure(event_rules={"tools": {"lookup": {"event": "Looked Up"}}})
    first = start_interaction(user_id="u")
    call(first)
    first.record_tool_call(tool_call_ids=[None, "done"], tool_names=["lookup", "lookup"])
    first.record_tool_result("done", result="ok", error=False)
    i = continued(first, mode)
    i.end()
    assert tool_counts(analytics) == [2, 0]
    assert tool_events(analytics, "Looked Up") == [("done", "success"), (None, "unknown")]


continued_fresh = continue_from_pause(portable)


def on_first_paused_response(monkeypatch, interaction, fn):
    """Runs ``fn`` once, inside delivery of the first paused response, as a transport callback can."""
    send = interaction._send
    done = []

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_response_received" and not done:
            done.append(True)
            fn()

    monkeypatch.setattr(interaction, "_send", deliver)


@pytest.mark.parametrize("mode", MODES)
def test_a_duration_only_result_recorded_while_paused_ends_the_wait(analytics, mode):
    configure(event_rules={"tools": {"approve_me": {"event": "Approved"}}})
    first = start_interaction(user_id="u")
    call(first)
    tool(first, "call_1", "approve_me")
    first.pause()
    first.record_tool_result("call_1", duration_ms=5)
    i = continued_fresh(first, mode)
    i.pause()
    assert tool_counts(analytics) == [0, 1]
    assert tool_events(analytics, "Approved") == [("call_1", "unknown")]


@pytest.mark.parametrize("mode", MODES)
def test_a_duration_only_result_recorded_during_paused_delivery_ends_the_wait(analytics, monkeypatch, mode):
    configure(event_rules={"tools": {"approve_me": {"event": "Approved"}}})
    first = start_interaction(user_id="u")
    call(first)
    tool(first, "call_1", "approve_me")
    on_first_paused_response(monkeypatch, first, lambda: first.record_tool_result("call_1", duration_ms=5))
    i = continued_fresh(first, mode)
    i.pause()
    assert tool_counts(analytics) == [0, 1]
    assert tool_events(analytics, "Approved") == [("call_1", "unknown")]


def result_rule():
    """``when`` passes only the real result, so an outcome frozen without it suppresses the event."""
    calls = []

    def when(args, result):
        calls.append(result)
        return result == "raw-result"

    configure(event_rules={"tools": {"search": {"event": "Searched", "when": when}}})
    return calls


@pytest.mark.parametrize("mode", MODES)
def test_rules_run_when_a_tool_recorded_unresolved_during_paused_delivery_settles_after_resume(
    analytics, monkeypatch, mode
):
    when_calls = result_rule()
    first = start_interaction(user_id="u")
    call(first)
    on_first_paused_response(monkeypatch, first, lambda: tool(first, "late", "search"))
    i = continued_fresh(first, mode)
    assert when_calls == []
    i.record_tool_result("late", result="raw-result", error=False)
    i.end()
    assert tool_counts(analytics) == [0, 1]
    assert tool_events(analytics, "Searched") == [("late", "success")]
    assert when_calls == ["raw-result"]


@pytest.mark.parametrize("mode", MODES)
def test_rules_are_frozen_with_the_result_when_an_awaited_tool_settles_during_paused_delivery(
    analytics, monkeypatch, mode
):
    when_calls = result_rule()
    first = start_interaction(user_id="u")
    call(first)
    tool(first, "call_1", "search")
    on_first_paused_response(
        monkeypatch, first, lambda: first.record_tool_result("call_1", result="raw-result", error=False)
    )
    snapshot = first.pause()
    assert "raw-result" not in json.dumps(snapshot)
    i = continued_fresh(first, mode)
    i.end()
    assert tool_counts(analytics) == [0, 1]
    assert tool_events(analytics, "Searched") == [("call_1", "success")]
    assert when_calls == ["raw-result"]


@pytest.mark.parametrize("mode", MODES)
def test_rules_are_frozen_with_the_result_of_a_tool_settled_while_paused_for_a_later_snapshot(
    analytics, mode
):
    when_calls = result_rule()
    first = start_interaction(user_id="u")
    call(first)
    tool(first, "call_1", "search")
    first.pause()
    # Held: the run is still paused.
    first.record_tool_result("call_1", result="raw-result", error=False)
    assert when_calls == []
    assert "raw-result" not in json.dumps(first.pause())
    i = continued_fresh(first, mode)
    i.end()
    assert tool_counts(analytics) == [0, 1]
    assert tool_events(analytics, "Searched") == [("call_1", "success")]
    assert when_calls == ["raw-result"]


WHERE = ["first segment", "after a JSON restore"]


def started(where):
    first = start_interaction(user_id="u")
    if where == "first segment":
        return first
    return start_interaction(resume=portable(first.pause()))


def later_counts(analytics, where):
    return tool_counts(analytics)[0 if where == "first segment" else 1 :]


def timed(interaction, start_ms, *, span=False, agent_name=None):
    fields = {
        "provider": "openai",
        "model": "gpt-4o",
        "input_tokens": 10,
        "started_ns": start_ms * 1_000_000,
        "ended_ns": (start_ms + 100) * 1_000_000,
        "agent_name": agent_name,
    }
    if span:
        interaction.record_span_call(**fields)
    else:
        interaction.record_call(**fields)


@pytest.mark.parametrize("where", WHERE)
@pytest.mark.parametrize("order", ["tool after", "tool before"])
def test_a_repeat_of_a_response_id_that_names_the_agent_moves_the_call_and_its_tools_to_it(
    analytics, where, order
):
    configure(event_rules={"tools": {"search": {"event": "Searched"}}})
    i = started(where)
    i.record_call(provider="openai", model="gpt-4o", input_tokens=10, response_id="resp_1")
    if order == "tool before":
        tool(i, "s1", "search")
    # A framework reports the same response again and knows the agent.
    i.record_call(
        provider="openai", model="gpt-4o", input_tokens=10, response_id="resp_1", agent_name="researcher"
    )
    if order == "tool after":
        tool(i, "s1", "search")
    call(i, "researcher")
    i.pause()
    # The researcher moved on: the pause does not wait on its tool.
    assert later_counts(analytics, where) == [1]
    assert tool_events(analytics, "Searched") == [("s1", "unknown")]


@pytest.mark.parametrize("where", WHERE)
def test_a_twin_that_names_the_agent_leaves_a_tool_of_an_earlier_agentless_call_waiting(analytics, where):
    configure()
    i = started(where)
    timed(i, 1000)
    tool(i, "s1", "search")
    timed(i, 3000)
    # The second call turns out to be the planner's: no agentless call follows the tool.
    timed(i, 3000, span=True, agent_name="planner")
    i.pause()
    assert later_counts(analytics, where) == [0]
    i.record_tool_result("s1", error=False)
    i.end()
    assert later_counts(analytics, where) == [0, 1]


@pytest.mark.parametrize("where", WHERE)
def test_a_twin_recorded_while_a_pause_settles_its_tool_events_ends_the_wait_before_the_totals(
    analytics, monkeypatch, where
):
    configure(event_rules={"tools": {"search": {"event": "Searched"}, "lookup": {"event": "Looked Up"}}})
    i = started(where)
    tool(i, "s1", "search", agent_name="researcher")
    timed(i, 1000)
    i.record_tool_call(tool_names=["lookup"])
    send = i._send

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        # The span twin names the researcher for the call after its tool, in the last callback.
        if event == "Looked Up":
            timed(i, 1000, span=True, agent_name="researcher")

    monkeypatch.setattr(i, "_send", deliver)
    i.pause()
    assert later_counts(analytics, where) == [2]
    assert tool_events(analytics, "Searched") == [("s1", "unknown")]


@pytest.mark.parametrize("mode", MODES)
def test_a_call_from_another_thread_after_a_tool_pass_still_fires_the_tool_the_pause_counts(analytics, mode):
    """Each call ends a wait after the pass that skipped its tool; the totals and the events agree."""
    raced = set()

    def concurrently(agent):
        if agent not in raced:
            raced.add(agent)
            thread = threading.Thread(target=lambda: call(i, agent, 20))
            thread.start()
            thread.join()
        return True

    configure(
        event_rules={
            "tools": {
                "lookup": {"event": "Looked Up", "when": lambda args, result: concurrently("researcher")},
                "search": {"event": "Searched", "when": lambda args, result: concurrently("planner")},
                "plan": {"event": "Planned"},
            }
        }
    )
    i = start_interaction(user_id="u")
    call(i, "researcher")
    tool(i, "s1", "search", agent_name="researcher")
    tool(i, "p1", "plan", agent_name="planner")
    i.record_tool_call(tool_names=["lookup"])
    i = continued(i, mode)
    assert tool_counts(analytics) == [3]
    assert tool_events(analytics, "Searched") == [("s1", "unknown")]
    assert tool_events(analytics, "Planned") == [("p1", "unknown")]
    i.end()
    assert tool_counts(analytics) == [3, 0]
    assert len(analytics.named("Planned")) == 1


def capped():
    configure(
        limits={"max_calls_per_interaction": 1},
        event_rules={"tools": {"approve_me": {"event": "Approved"}, "lookup": {"event": "Looked Up"}}},
        tool_breakdown=True,
        on_error=lambda error, info: None,
    )


def capped_start():
    """One settled tool fills the cap; the next one is recorded past it."""
    i = start_interaction(user_id="u")
    call(i)
    tool(i, "done", "lookup")
    i.record_tool_result("done", result="ok", error=False)
    return i


@pytest.mark.parametrize("mode", MODES)
def test_a_tool_past_the_cap_is_carried_when_the_pause_waits_on_it_and_counted_once(analytics, mode):
    capped()
    first = capped_start()
    tool(first, "wait", "approve_me")
    i = continued(first, mode)
    tool(i, "wait", "approve_me")
    i.record_tool_result("wait", result="ok", error=False)
    i.end()
    assert tool_counts(analytics) == [1, 1]
    # Carried into a segment with room: an ordinary tool there, with its event.
    assert tool_events(analytics, "Approved") == [("wait", "success")]


@pytest.mark.parametrize("mode", MODES)
def test_a_tool_past_the_cap_is_counted_at_pause_without_an_event_when_its_agent_made_a_later_call(
    analytics, mode
):
    capped()
    first = capped_start()
    tool(first, "wait", "approve_me")
    call(first)
    i = continued(first, mode)
    i.end()
    assert tool_counts(analytics) == [2, 0]
    assert analytics.named("Approved") == []


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("ran", ["record", "span", "result", "duration"])
def test_a_tool_past_the_cap_is_counted_once_when_it_runs_in_the_segment_that_recorded_it(
    analytics, mode, ran
):
    capped()
    first = capped_start()
    tool(first, "wait", "approve_me")
    if ran == "record":
        tool(first, "wait", "approve_me")
    elif ran == "span":
        first.record_tool_call(tool_names=["approve_me"], span=True)
    elif ran == "result":
        first.record_tool_result("wait", result="ok", error=False)
    else:
        first.record_tool_result("wait", duration_ms=5)
    # A repeated record alone is not an execution: the pause still waits on the tool.
    expected = [1, 1] if ran == "record" else [2, 0]
    i = continued(first, mode)
    i.end()
    assert tool_counts(analytics) == expected
    if ran != "record":
        # Past the cap its outcome and measured duration count, with no event.
        outcome = {
            "span": {},
            "result": {"error_count": 0},
            "duration": {"duration_ms": 5, "max_duration_ms": 5, "measured_count": 1},
        }[ran]
        breakdown = segments(analytics)[0]["tool_breakdown"]
        assert len(breakdown) == 2
        assert {"tool_name": "approve_me", "call_count": 1, **outcome} in breakdown
        assert analytics.named("Approved") == []


@pytest.mark.parametrize("mode", MODES)
def test_a_tool_past_the_cap_recorded_during_paused_delivery_stays_past_it(analytics, monkeypatch, mode):
    capped()
    first = start_interaction(user_id="u")
    call(first)

    def late():
        tool(first, "kept", "lookup")
        tool(first, "wait", "approve_me")

    on_first_paused_response(monkeypatch, first, late)
    second = continued(first, mode)
    second.record_tool_result("kept", error=False)
    third = continued(second, mode)
    # No event while past the cap; the next pause waits on it and carries it.
    assert tool_counts(analytics) == [0, 1]
    third.record_tool_result("wait", error=False)
    third.end()
    assert tool_counts(analytics) == [0, 1, 1]
    assert tool_events(analytics, "Looked Up") == [("kept", "success")]
    assert tool_events(analytics, "Approved") == [("wait", "success")]


def test_a_tool_past_the_cap_is_never_counted_when_the_run_ends_while_paused(analytics):
    capped()
    first = capped_start()
    tool(first, "wait", "approve_me")
    first.pause()
    first.end()
    assert tool_counts(analytics) == [1, 0]


def test_a_tool_past_the_cap_counts_as_unknown_at_the_end_of_the_segment_that_recorded_it(analytics):
    capped()
    first = capped_start()
    tool(first, "wait", "approve_me")
    first.end()
    assert tool_counts(analytics) == [2]
    assert analytics.named("Approved") == []


@pytest.mark.parametrize("mode", MODES)
def test_an_unsettled_tool_keeps_its_rules_for_its_result_when_a_paused_run_is_snapshotted_again(
    analytics, mode
):
    when_calls = result_rule()
    i = start_interaction(user_id="u")
    call(i)
    tool(i, "call_1", "search")
    i.pause()
    # Seen, so no longer waited on, but without an outcome yet.
    i.record_tool_result("call_1", duration_ms=5)
    i = continued_fresh(i, mode)
    assert when_calls == []
    i.record_tool_result("call_1", result="raw-result", error=False)
    i.end()
    assert tool_counts(analytics) == [0, 1]
    assert tool_events(analytics, "Searched") == [("call_1", "success")]


def test_never_counts_a_pending_tool_of_a_run_that_is_not_resumed(analytics):
    configure(event_rules={"tools": {"approve_me": {"event": "Approved"}}})
    i = start_interaction(user_id="u")
    call(i)
    tool(i, "call_1", "approve_me")
    snapshot = i.pause()
    assert tool_counts(analytics) == [0]
    assert analytics.named("Approved") == []
    [pending] = snapshot["pending_tools"]
    assert (pending["tool_call_id"], pending["tool_name"], pending["settled"]) == (
        "call_1",
        "approve_me",
        False,
    )


@pytest.mark.parametrize("status", [None, "cancelled", "error"])
def test_never_counts_a_tool_the_pause_still_waits_on_when_the_run_ends_while_paused(analytics, status):
    configure(event_rules={"tools": {"approve_me": {"event": "Approved"}}}, tool_breakdown=True)
    i = start_interaction(user_id="u")
    call(i)
    tool(i, "call_1", "approve_me")
    i.pause()
    i.end(status=status)
    assert tool_counts(analytics) == [0, 0]
    assert "tool_breakdown" not in segments(analytics)[1]
    assert analytics.named("Approved") == []


def test_counts_a_tool_settled_while_paused_and_not_one_still_waited_on_when_the_run_ends_paused(analytics):
    configure(event_rules={"tools": {"approve_me": {"event": "Approved"}}})
    i = start_interaction(user_id="u")
    call(i)
    i.record_tool_call(tool_call_ids=["denied", "waiting"], tool_names=["approve_me", "approve_me"])
    i.pause()
    i.record_tool_result("denied", error=True, error_type="denied")
    i.end(status="cancelled")
    assert tool_counts(analytics) == [0, 1]
    assert tool_events(analytics, "Approved") == [("denied", "denied")]


def restored_without_agent_key(agent_name=None):
    first = start_interaction(user_id="u")
    call(first, "planner")
    tool(first, "call_1", "approve_me", agent_name=agent_name)
    snapshot = portable(first.pause())
    assert len(snapshot["pending_tools"]) == 1
    del snapshot["pending_tools"][0]["agent_key"]
    return start_interaction(resume=snapshot)


def test_snapshot_written_before_agent_key_restores_its_pending_tool_and_counts_it_once_with_its_outcome(
    analytics,
):
    configure(event_rules={"tools": {"approve_me": {"event": "Approved"}}})
    i = restored_without_agent_key()
    i.record_tool_result("call_1", error=False)
    i.end()
    assert tool_counts(analytics) == [0, 1]
    assert tool_events(analytics, "Approved") == [("call_1", "success")]


def test_snapshot_written_before_agent_key_keys_a_pending_tool_by_its_own_agent_name(analytics):
    i = restored_without_agent_key("planner")
    # The planner's next call settles its wait, so a later pause counts the tool.
    call(i, "planner")
    i.pause()
    assert tool_counts(analytics) == [0, 1]


def test_writes_an_empty_agent_key_for_an_agentless_tool_that_was_given_an_agent_later(analytics):
    configure()
    i = start_interaction(user_id="u")
    call(i)
    tool(i, "keyless", "approve_me")
    tool(i, "keyless", "approve_me", agent_name="researcher")
    tool(i, "plain", "approve_me")
    tool(i, "own", "approve_me", agent_name="planner")
    tools = portable(i.pause())["pending_tools"]
    assert [(t["tool_call_id"], t.get("agent_name"), t.get("agent_key")) for t in tools] == [
        ("keyless", "researcher", ""),
        # The key equals what restore falls back to: left out.
        ("plain", None, None),
        ("own", "planner", "planner"),
    ]


def test_recording_the_awaited_tool_resumes_the_paused_run(analytics):
    """As in Node.js, a record merged into a carried tool resumes the run, like any record."""
    configure()
    interaction = start_interaction(user_id="u")
    call(interaction)
    tool(interaction, "call_1", "approve_me")
    interaction.pause()
    tool(interaction, "call_1", "approve_me")
    assert not interaction.paused
    interaction.record_tool_result("call_1", error=False)
    interaction.pause()
    assert tool_counts(analytics) == [0, 1]


def test_holds_the_declared_event_of_a_tool_settled_while_paused(analytics):
    """As in Node.js, the event waits for the run to go on; a run never resumed sends nothing."""
    configure(event_rules={"tools": {"approve_me": {"event": "Approved"}}})
    interaction = start_interaction(user_id="u")
    call(interaction)
    tool(interaction, "call_1", "approve_me")
    interaction.pause()
    interaction.record_tool_result("call_1", error=False)
    assert analytics.named("Approved") == []
    interaction.end()
    assert tool_events(analytics, "Approved") == [("call_1", "success")]
    assert tool_counts(analytics) == [0, 1]


@pytest.mark.parametrize("cap", [1, 3])
@pytest.mark.parametrize("mode", MODES)
def test_approval_tool_flood_is_bounded_at_twice_the_cap(analytics, cap, mode):
    configure(limits={"max_calls_per_interaction": cap}, tool_breakdown=True)
    first = start_interaction(user_id="u")
    call(first)
    flood = 20 * cap
    for n in range(flood):
        tool(first, f"wait{n}", "approve_me")
    snapshot = first.pause()
    assert len(snapshot["pending_tools"]) == 2 * cap
    assert len(first.pause()["pending_tools"]) == 2 * cap
    assert tool_counts(analytics) == [flood - 2 * cap]
    if mode == "json":
        i = start_interaction(resume=portable(snapshot))
    else:
        first.resume()
        i = first
    for n in range(2 * cap):
        i.record_tool_result(f"wait{n}", result="ok", error=False)
    i.end()
    assert tool_counts(analytics) == [flood - 2 * cap, 2 * cap]
    assert sum(tool_counts(analytics)) == flood


def tool_events_by_id(analytics, event):
    counts = {}
    for tool_call_id, _ in tool_events(analytics, event):
        counts[tool_call_id] = counts.get(tool_call_id, 0) + 1
    return counts


def counted_unknown(interaction, tool_call_id="c1", name="approve_me"):
    """A tool with an ID and no result, then a later model call by its agent: pause counts it as unknown."""
    tool(interaction, tool_call_id, name)
    call(interaction)


def report_again(interaction, tool_call_id="c1", name="approve_me"):
    tool(interaction, tool_call_id, name)
    interaction.record_tool_result(tool_call_id, result="ok", error=False)


@pytest.mark.parametrize("mode", MODES)
def test_a_tool_reported_again_after_a_resume_counts_once(analytics, mode):
    configure(event_rules={"tools": {"approve_me": {"event": "Approved"}}})
    first = start_interaction(user_id="u")
    counted_unknown(first)
    i = continued(first, mode)
    report_again(i)
    i.end()
    assert tool_events(analytics, "Approved") == [("c1", "unknown")]
    assert sum(tool_counts(analytics)) == 1


def test_a_tool_reported_again_while_paused_resumes_the_run_without_counting_again(analytics):
    configure(event_rules={"tools": {"approve_me": {"event": "Approved"}}})
    i = start_interaction(user_id="u")
    counted_unknown(i)
    i.pause()
    report_again(i)
    assert i._paused_at is None
    i.end()
    assert tool_events(analytics, "Approved") == [("c1", "unknown")]
    assert sum(tool_counts(analytics)) == 1


@pytest.mark.parametrize("mode", MODES)
def test_a_result_reported_alone_after_a_pause_stays_ignored(analytics, mode):
    configure(event_rules={"tools": {"approve_me": {"event": "Approved"}}})
    first = start_interaction(user_id="u")
    counted_unknown(first)
    i = continued(first, mode)
    assert not i.record_tool_result("c1", result="ok", error=False)
    i.end()
    assert tool_events(analytics, "Approved") == [("c1", "unknown")]


def test_a_tool_reported_again_without_a_pause_merges(analytics):
    configure(event_rules={"tools": {"approve_me": {"event": "Approved"}}})
    i = start_interaction(user_id="u")
    counted_unknown(i)
    report_again(i)
    i.end()
    assert tool_events(analytics, "Approved") == [("c1", "success")]
    assert sum(tool_counts(analytics)) == 1


def test_a_counted_tool_does_not_hide_the_rest_of_a_report(analytics):
    configure(event_rules={"tools": {"approve_me": {"event": "Approved"}}})
    first = start_interaction(user_id="u")
    counted_unknown(first)
    i = continued(first, "in-process")
    i.record_tool_call(tool_call_ids=["c1", "c2"], tool_names=["approve_me", "approve_me"])
    i.record_tool_result("c2", result="ok", error=False)
    i.end()
    assert tool_events_by_id(analytics, "Approved") == {"c1": 1, "c2": 1}
    assert sum(tool_counts(analytics)) == 2


def test_a_snapshot_without_counted_tool_ids_counts_a_repeat_again(analytics):
    configure(event_rules={"tools": {"approve_me": {"event": "Approved"}}})
    first = start_interaction(user_id="u")
    counted_unknown(first)
    snapshot = portable(first.pause())
    assert snapshot["counted_tool_ids"] == ["c1"]
    del snapshot["counted_tool_ids"]
    i = start_interaction(resume=snapshot)
    report_again(i)
    i.end()
    assert tool_events(analytics, "Approved") == [("c1", "unknown"), ("c1", "success")]


def test_counted_tool_ids_are_omitted_when_empty_and_written_again_while_paused(analytics):
    i = start_interaction(user_id="u")
    call(i)
    assert "counted_tool_ids" not in i.pause()
    i.resume()
    counted_unknown(i)
    snapshot = i.pause()
    assert snapshot["counted_tool_ids"] == ["c1"]
    assert i.pause()["counted_tool_ids"] == ["c1"]
    assert portable(snapshot)["counted_tool_ids"] == ["c1"]
    i.end()


@pytest.mark.parametrize("mode", MODES)
def test_only_the_newest_counted_tool_ids_are_remembered(analytics, mode):
    configure(
        event_rules={"tools": {"approve_me": {"event": "Approved"}}},
        limits={"max_calls_per_interaction": 2},
    )
    first = start_interaction(user_id="u")
    for n in (1, 2, 3):
        counted_unknown(first, f"c{n}")
        first.pause()
        first.resume()
    i = continued(first, mode)
    for n in (1, 2, 3):
        report_again(i, f"c{n}")
    i.end()
    assert tool_events_by_id(analytics, "Approved") == {"c1": 2, "c2": 1, "c3": 1}


def test_a_tool_past_the_cap_leaves_no_counted_id_a_known_limit(analytics):
    configure(limits={"max_calls_per_interaction": 3}, on_error=lambda error, info: None)
    first = start_interaction(user_id="u")
    for n in range(10):
        counted_unknown(first, f"t{n}")
    first.pause()
    # Only stored records count; a folded tool keeps no ID, so a repeat after resume counts again.
    assert list(first._counted_tool_ids) == ["t3", "t4", "t5"]  # t6..t9 folded: not remembered


def test_a_restore_keeps_the_newest_counted_tool_ids_under_its_own_limit(analytics):
    configure(event_rules={"tools": {"approve_me": {"event": "Approved"}}})
    first = start_interaction(user_id="u")
    for n in (1, 2, 3):
        counted_unknown(first, f"c{n}")
        first.pause()
        first.resume()
    snapshot = portable(first.pause())
    assert snapshot["counted_tool_ids"] == ["c1", "c2", "c3"]
    configure(limits={"max_calls_per_interaction": 2})
    i = start_interaction(resume=snapshot)
    for n in (1, 2, 3):
        report_again(i, f"c{n}")
    i.end()
    assert tool_events_by_id(analytics, "Approved") == {"c1": 2, "c2": 1, "c3": 1}


def test_a_restore_that_falls_back_forgets_the_rejected_snapshots_counted_tool_ids(analytics, monkeypatch):
    first = start_interaction(user_id="u")
    counted_unknown(first)
    snapshot = portable(first.pause())

    def boom(self):
        raise RuntimeError("restore failed")

    monkeypatch.setattr(Interaction, "_restart_order", boom)
    i = start_interaction(resume=snapshot)
    monkeypatch.undo()
    assert i.id != first.id
    report_again(i)
    i.end()
    assert tool_counts(analytics)[-1] == 1


@pytest.mark.parametrize("bad", [None, "c1", {"c1": 1}, [""], [1], ["c1", None]])
def test_malformed_counted_tool_ids_start_a_fresh_interaction(analytics, caplog, bad):
    first = start_interaction(user_id="u")
    counted_unknown(first)
    snapshot = portable(first.pause())
    snapshot["counted_tool_ids"] = bad
    with caplog.at_level(logging.WARNING, logger="rudderstack.ai"):
        resumed = start_interaction(resume=snapshot)
    assert resumed.id != first.id and "resume" in caplog.text
    resumed.end()


def test_tools_reported_again_while_pausing_and_resuming_count_once(analytics):
    workers = 40
    configure(event_rules={"tools": {"approve_me": {"event": "Approved"}}})
    interaction = start_interaction(user_id="u")
    call(interaction)
    running = threading.Barrier(workers + 1)
    cycles = [0]

    def work(n):
        running.wait()
        tool(interaction, f"c{n}", "approve_me")
        recorded = cycles[0]
        while cycles[0] < recorded + 2:  # a whole model call, pause and resume goes by
            time.sleep(0)
        report_again(interaction, f"c{n}")

    threads = [threading.Thread(target=work, args=(n,)) for n in range(workers)]
    for t in threads:
        t.start()
    running.wait()
    while any(t.is_alive() for t in threads):
        call(interaction)
        interaction.pause()
        interaction.resume()
        cycles[0] += 1
    for t in threads:
        t.join(timeout=10)
    interaction.end()
    assert tool_events_by_id(analytics, "Approved") == {f"c{n}": 1 for n in range(workers)}
    assert sum(tool_counts(analytics)) == workers


def test_a_tool_known_only_by_a_local_span_key_is_not_written_to_the_snapshot(analytics):
    i = start_interaction(user_id="u")
    i.record_tool_call(tool_call_ids=["span:abc"], tool_names=["approve_me"], span=True)
    call(i)
    i.record_tool_call(tool_call_ids=["c1"], tool_names=["approve_me"])
    call(i)
    assert i.pause()["counted_tool_ids"] == ["c1"]
    i.end()


def test_writes_a_folded_group_with_its_outcome_totals_into_the_snapshot(analytics, monkeypatch):
    configure(limits={"max_calls_per_interaction": 1}, tool_breakdown=True, on_error=lambda error, info: None)
    i = start_interaction(user_id="u")
    call(i)

    def late():  # recorded while the paused response is delivered, so the snapshot carries them
        tool(i, "b", "lookup")
        i.record_tool_result("b", error=True, duration_ms=100)
        tool(i, "c", "lookup")  # no outcome when recorded: kept past the cap, as a pause may wait on it
        i.record_tool_result("c", error=True, error_type="denied", duration_ms=200)
        tool(i, "d", "lookup")  # folded
        i.record_tool_result("d", error=False, duration_ms=300)

    on_first_paused_response(monkeypatch, i, late)
    snapshot = portable(i.pause())
    kept, group = [p for p in snapshot["pending_tools"] if p.get("overflow")]
    assert kept["tool_call_id"] == "c"
    # Settled, it restores into its folded group, so its outcome is written as that group's totals.
    assert {k: kept[k] for k in ("error_count", "error_types", "total_duration_ms", "settled")} == {
        "error_count": 1,
        "error_types": {"denied": 1},
        "total_duration_ms": 200,
        "settled": True,
    }
    assert not {"error", "error_type", "duration_ms"} & kept.keys()
    assert {k: group.get(k) for k in ("tool_name", "call_count", "error_count", "measured_count")} == {
        "tool_name": "lookup",
        "call_count": 1,
        "error_count": 0,
        "measured_count": 1,
    }
    assert group["total_duration_ms"] == group["max_duration_ms"] == 300
    assert not {"error", "error_type", "duration_ms", "error_types"} & group.keys()
    restored = start_interaction(resume=snapshot)
    restored.end()
    assert segments(analytics)[-1]["tool_breakdown"] == [
        {
            "tool_name": "lookup",
            "call_count": 3,
            "error_count": 2,
            "error_types": {"api_error": 1, "denied": 1},
            "duration_ms": 600,
            "max_duration_ms": 300,
            "measured_count": 3,
        }
    ]


def delivery_time_run(monkeypatch):
    """With max_calls_per_interaction 1: "b" stored with a failure, "c" kept past the cap with a denial,
    "d" folded with a timeout and "e" folded without an outcome, all while the paused response is delivered.
    """
    configure(limits={"max_calls_per_interaction": 1}, tool_breakdown=True, on_error=lambda error, info: None)
    i = start_interaction(user_id="u")
    call(i)

    def late():
        tool(i, "b", "lookup")
        i.record_tool_result("b", error=True, duration_ms=100)
        tool(i, "c", "lookup")
        i.record_tool_result("c", error=True, error_type="denied", duration_ms=200)
        tool(i, "d", "lookup")
        i.record_tool_result("d", error=True, error_type="timeout", duration_ms=300)
        tool(i, "e", "lookup")

    on_first_paused_response(monkeypatch, i, late)
    return portable(i.pause())


# delivery_time_run's snapshot as 0.16.0 (main at b8f4f42) wrote it: the outcomes of "c" and "d" dropped.
SNAPSHOT_0_16_0 = {
    "interaction_id": "a16fde1e-6d69-41dc-b21e-b2fb8b46d8f2",
    "conversation_id": "a26519f1-007a-46e7-94de-99a1de6b8c62",
    "trigger": "user",
    "pause_count": 1,
    "total_paused_ms": 0,
    "paused_at": 1796036314655,
    "user_id": "u",
    "pending_tools": [
        {
            "tool_name": "lookup",
            "raw_name": "lookup",
            "tool_call_id": "b",
            "call_count": 1,
            "error": True,
            "error_type": "api_error",
            "duration_ms": 100,
            "settled": True,
            "fired": False,
            "span_matched": False,
            "result_seen": True,
        },
        {
            "tool_name": "lookup",
            "raw_name": "lookup",
            "tool_call_id": "c",
            "call_count": 1,
            "settled": True,
            "fired": False,
            "span_matched": False,
            "overflow": True,
        },
        {
            "tool_name": "lookup",
            "raw_name": "lookup",
            "tool_call_id": "d",
            "call_count": 2,
            "settled": True,
            "fired": True,
            "span_matched": False,
            "overflow": True,
        },
    ],
}


def test_a_snapshot_from_0_16_0_restores_its_groups_without_outcomes_and_routes_no_ids(analytics):
    configure(limits={"max_calls_per_interaction": 1}, tool_breakdown=True, on_error=lambda error, info: None)
    i = start_interaction(resume=portable(SNAPSHOT_0_16_0))
    assert i.id == SNAPSHOT_0_16_0["interaction_id"]
    # Folded IDs are not written, so a later outcome for one finds nothing to add to.
    assert [i.record_tool_result(t, error=True, duration_ms=1) for t in ("c", "d", "e")] == [False] * 3
    i.end()
    assert segments(analytics)[-1]["tool_breakdown"] == [
        {
            "tool_name": "lookup",
            "call_count": 4,  # "c" and the group of "d" and "e" fold into one identity
            "error_count": 1,
            "error_types": {"api_error": 1},
            "duration_ms": 100,
            "max_duration_ms": 100,
            "measured_count": 1,
        }
    ]


# The released 0.16.0 reader's pending-tool fields (main at b8f4f42), frozen.
PENDING_TOOL_FIELDS_0_16_0 = (
    ("tool_name", "name", "s"),
    ("raw_name", "raw_name", "s"),
    ("tool_call_id", "call_id", "s"),
    ("agent_name", "agent_name", "s"),
    ("agent_key", "agent_key", "s"),
    ("mcp_server", "mcp_server", "s"),
    ("parent_tool", "parent_tool", "s"),
    ("call_count", "calls", "i"),
    ("error", "error", "pb"),
    ("error_type", "error_type", "s"),
    ("duration_ms", "duration_ms", "pf"),
    ("settled", "resolved", "b"),
    ("fired", "fired", "b"),
    ("span_matched", "span_matched", "b"),
    ("structured_candidate", "structured_candidate", "pb"),
    ("result_seen", "result_seen", "pb"),
    ("tool_event_emitted", "tool_event_emitted", "pb"),
)


def restore_tools_as_0_16_0(records):
    """0.16.0's pending_tools path: it validates and restores its own fields only, ignoring other keys,
    and keeps the last overflow record of an identity."""
    for p in records:
        for key, _, kind in PENDING_TOOL_FIELDS_0_16_0:
            if key == "span_matched" or key not in p:
                continue
            v = p[key]
            if kind == "s":
                assert isinstance(v, str), key
            elif kind.endswith("b"):
                assert isinstance(v, bool), key
            elif kind.endswith("i"):
                assert _core._snapshot_integer(v), key
            else:
                assert isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) and v >= 0
        assert isinstance(p.get("overflow", False), bool)
    stored, folded = [], {}
    for p in records:
        t = _core._ToolCall(**_core._restore_pending_record(p, PENDING_TOOL_FIELDS_0_16_0))
        if p.get("overflow") is True and not (t.call_id and not t.resolved):
            folded[(t.agent_name, t.mcp_server, t.name, t.parent_tool)] = t
        else:
            stored.append(t)
    return [*stored, *folded.values()]


def test_a_new_snapshot_parses_in_the_0_16_0_reader_without_group_outcomes(analytics, monkeypatch):
    snapshot = delivery_time_run(monkeypatch)
    group = snapshot["pending_tools"][-1]
    assert {k: group[k] for k in ("tool_call_id", "call_count", "overflow")} == {
        "tool_call_id": "d",
        "call_count": 2,
        "overflow": True,
    }
    totals = ("error_count", "error_types", "measured_count", "total_duration_ms", "max_duration_ms")
    assert {k: group[k] for k in totals} == {
        "error_count": 1,
        "error_types": {"timeout": 1},
        "measured_count": 1,
        "total_duration_ms": 300,
        "max_duration_ms": 300,
    }
    tools = restore_tools_as_0_16_0(snapshot["pending_tools"])
    assert (tools[-1].calls, tools[-1].error, tools[-1].duration_ms) == (2, None, None)
    # As 0.16.0 restores its own snapshots: the group replaces "c", and its outcomes are not read.
    assert _core._tool_breakdown(tools) == [
        {
            "tool_name": "lookup",
            "call_count": 3,
            "error_count": 1,
            "error_types": {"api_error": 1},
            "duration_ms": 100,
            "max_duration_ms": 100,
            "measured_count": 1,
        }
    ]


def test_a_new_snapshot_restores_its_group_outcomes_and_routes_no_ids(analytics, monkeypatch):
    i = start_interaction(resume=delivery_time_run(monkeypatch))
    assert [i.record_tool_result(t, error=True, duration_ms=1) for t in ("c", "d", "e")] == [False] * 3
    i.end()
    assert segments(analytics)[-1]["tool_breakdown"] == [
        {
            "tool_name": "lookup",
            "call_count": 4,
            "error_count": 3,
            "error_types": {"api_error": 1, "denied": 1, "timeout": 1},
            "duration_ms": 600,
            "max_duration_ms": 300,
            "measured_count": 3,
        }
    ]


def test_writes_a_settled_tool_kept_past_the_cap_as_group_totals_that_0_16_0_ignores(analytics, monkeypatch):
    configure(limits={"max_calls_per_interaction": 1}, tool_breakdown=True, on_error=lambda error, info: None)
    i = start_interaction(user_id="u")
    call(i)

    def late():  # recorded while the paused response is delivered, so the snapshot carries them
        tool(i, "x", "lookup")
        tool(i, "y", "lookup")  # no outcome when recorded: kept past the cap, as a pause may wait on it
        i.record_tool_result("y", error=True, duration_ms=100)

    on_first_paused_response(monkeypatch, i, late)
    snapshot = portable(i.pause())
    (kept,) = [p for p in snapshot["pending_tools"] if p["tool_call_id"] == "y"]
    totals = ("error_count", "error_types", "measured_count", "total_duration_ms", "max_duration_ms")
    assert {k: kept[k] for k in ("overflow", "settled", *totals)} == {
        "overflow": True,
        "settled": True,
        "error_count": 1,
        "error_types": {"api_error": 1},
        "measured_count": 1,
        "total_duration_ms": 100,
        "max_duration_ms": 100,
    }
    assert not {"error", "error_type", "duration_ms"} & kept.keys()
    # 0.16.0 reads no outcome for it, as none was written before; it never adds it to later folded calls.
    (old,) = [t for t in restore_tools_as_0_16_0(snapshot["pending_tools"]) if t.call_id == "y"]
    assert (old.error, old.error_type, old.duration_ms) == (None, None, None)
    restored = start_interaction(resume=snapshot)
    for t in ("z", "w"):
        tool(restored, t, "lookup")
        restored.record_tool_result(t, error=False)
    restored.end()
    assert segments(analytics)[-1]["tool_breakdown"] == [
        {
            "tool_name": "lookup",
            "call_count": 4,
            "error_count": 1,
            "error_types": {"api_error": 1},
            "duration_ms": 100,
            "max_duration_ms": 100,
            "measured_count": 1,
        }
    ]
