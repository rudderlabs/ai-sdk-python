"""Memory limits: every store is capped, and reaching a cap is reported as ``limit_reached``."""

from __future__ import annotations

from typing import Any

import pytest

from conftest import schema_errors
from perf_fakes import NullAnalytics as NullAnalytics
from rudderstack.ai import (
    DEFAULT_LIMITS,
    ErrorInfo,
    Limits,
    _bounded,
    _core,
    ai_interaction,
    configure,
    start_interaction,
)


@pytest.fixture
def errors() -> Any:
    seen: list[ErrorInfo] = []
    configure(on_error=lambda error, info: seen.append(info))
    yield seen
    configure(on_error=None, limits=None)


def response(analytics: Any) -> dict[str, Any]:
    return analytics.named("ai_response_received")[-1]["properties"]


# --------------------------------------------------------------------------- spec: end_reason


def test_end_reason_is_shutdown_or_ttl_expired_only_on_an_incomplete_answer():
    base = {"interaction_id": "i", "conversation_id": "c", "trigger": "user"}
    for reason in ("shutdown", "ttl_expired"):
        props = {**base, "response_status": "incomplete", "end_reason": reason}
        assert schema_errors("ai_response_received", props) == []
    bad = {**base, "response_status": "incomplete", "end_reason": "other"}
    assert schema_errors("ai_response_received", bad)
    success = {**base, "response_status": "success", "end_reason": "shutdown"}
    assert schema_errors("ai_response_received", success)


def test_end_reason_is_never_taken_from_extra_properties(analytics):
    start_interaction(user_id="u").end(extra_properties={"end_reason": "shutdown"})
    assert "end_reason" not in response(analytics)


# --------------------------------------------------------------------------- config


def test_limits_default_merge_and_reset(analytics, errors):
    assert _core._config.limits == DEFAULT_LIMITS
    assert (
        Limits(
            max_open_interactions=10_000,
            interaction_ttl_ms=3_600_000,
            max_calls_per_interaction=1_000,
            max_map_entries=10_000,
        )
        == DEFAULT_LIMITS
    )
    configure(limits={"max_open_interactions": 5})
    assert _core._config.limits == Limits(max_open_interactions=5)
    configure(limits=Limits(max_map_entries=7))
    assert _core._config.limits == Limits(max_map_entries=7)
    configure(limits=None)
    assert _core._config.limits == DEFAULT_LIMITS


@pytest.mark.parametrize("bad", [0, -1, 1.5, float("nan"), "10", True])
def test_a_limit_that_is_not_a_positive_integer_is_rejected(analytics, errors, bad):
    with pytest.raises(TypeError):
        configure(limits={"max_map_entries": bad})
    assert _core._config.limits == DEFAULT_LIMITS


def test_an_unknown_limit_is_rejected(analytics, errors):
    with pytest.raises(TypeError):
        configure(limits={"max_everything": 1})


# --------------------------------------------------------------------------- max_open_interactions


def test_interactions_past_the_cap_run_untracked(analytics, errors):
    configure(limits={"max_open_interactions": 2})
    open_ = [start_interaction(user_id="u"), start_interaction(user_id="u")]
    refused = start_interaction(user_id="u")
    assert len(_core._open_interactions) == 2
    assert errors == [{"kind": "limit_reached", "where": "maxOpenInteractions"}]
    assert refused.record_call(provider="openai", model="gpt-4o-mini") is False
    assert refused.end() is None
    with ai_interaction(user_id="u") as body:
        ran = True
    assert ran and body.end() is None
    assert analytics.events == []
    # Open interactions keep their data; ending one makes room.
    open_[0].record_call(provider="openai", model="gpt-4o-mini", input_tokens=3)
    open_[0].end()
    assert response(analytics)["total_input_tokens"] == 3
    with ai_interaction(user_id="u"):
        pass
    assert len(analytics.named("ai_response_received")) == 2
    open_[1].end()


# --------------------------------------------------------------------------- interaction_ttl_ms


def test_an_interaction_open_past_the_ttl_ends_incomplete(analytics, errors):
    configure(limits={"interaction_ttl_ms": 1000})
    stale = start_interaction(user_id="u", emit_prompt=False)
    stale.record_call(provider="openai", model="gpt-4o-mini", input_tokens=5)
    stale._started -= 1.001  # opened over a second ago
    _core._next_sweep = 0.0
    fresh = start_interaction(user_id="u")
    assert stale.ended and not fresh.ended
    props = response(analytics)
    assert props["interaction_id"] == stale.id
    assert props["response_status"] == "incomplete"
    assert props["end_reason"] == "ttl_expired"
    assert props["total_input_tokens"] == 5
    assert {"kind": "limit_reached", "where": "interactionTtlMs"} in errors
    assert id(stale) not in _core._open_interactions
    fresh.end()


def test_the_ttl_check_also_runs_when_an_interaction_ends(analytics, errors):
    configure(limits={"interaction_ttl_ms": 1000})
    stale = start_interaction(user_id="u", emit_prompt=False)
    other = start_interaction(user_id="u", emit_prompt=False)
    stale._started -= 1.001
    _core._next_sweep = 0.0
    other.end()
    assert stale.ended
    assert [e["properties"].get("end_reason") for e in analytics.named("ai_response_received")] == [
        None,
        "ttl_expired",
    ]


# --------------------------------------------------------------------------- max_calls_per_interaction


def test_totals_keep_growing_past_the_call_cap(analytics, errors):
    configure(
        limits={"max_calls_per_interaction": 2},
        prices={"gpt-4o-mini": {"input_per_mtok": 1, "output_per_mtok": 1}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False, tool_breakdown=True)
    for _ in range(3):
        interaction.record_call(provider="openai", model="gpt-4o-mini", input_tokens=10)
    interaction.record_call(provider="anthropic", model="claude-x", input_tokens=1, error_type="rate_limit")
    interaction.record_tool_call(tool_call_ids=["t1"], tool_names=["a"])
    interaction.record_tool_call(tool_call_ids=["t2"], tool_names=["a"])
    # No ID: nothing a pause could wait on, so it is folded (one with an ID and no outcome is kept).
    interaction.record_tool_call(tool_names=["b"])
    assert len(interaction._calls) == 2
    assert len(interaction._tool_calls) == 2
    assert errors == [{"kind": "limit_reached", "where": "maxCallsPerInteraction"}]
    interaction.end()
    p = response(analytics)
    assert p["response_status"] == "error"
    assert p["error_type"] == "rate_limit"
    assert p["llm_call_count"] == 4
    assert p["total_input_tokens"] == 31
    assert p["tool_call_count"] == 3
    assert p["primary_model"] == "gpt-4o-mini"
    assert p["total_cost_usd"] == pytest.approx(30 / 1e6, abs=1e-12)
    groups = {
        (g["model"], g["call_count"], g["input_tokens"], g["error_count"]) for g in p["usage_breakdown"]
    }
    assert groups == {("gpt-4o-mini", 3, 30, 0), ("claude-x", 1, 1, 1)}
    tools = {(t["tool_name"], t["call_count"]) for t in p["tool_breakdown"]}
    assert tools == {("a", 2), ("b", 1)}


def test_outcomes_and_durations_of_tool_calls_past_the_cap_count_in_tool_breakdown(analytics, errors):
    configure(limits={"max_calls_per_interaction": 1})
    interaction = start_interaction(user_id="u", emit_prompt=False, tool_breakdown=True)
    for tool_call_id, error, duration_ms in (("t1", False, None), ("t2", True, 5), ("t3", True, 7)):
        interaction.record_tool_call(tool_call_ids=[tool_call_id], tool_names=["a"])
        interaction.record_tool_result(tool_call_id, error=error, duration_ms=duration_ms)
    interaction.end()
    assert response(analytics)["tool_breakdown"] == [
        {
            "tool_name": "a",
            "call_count": 3,
            "error_count": 2,
            "error_types": {"api_error": 2},
            "duration_ms": 12,
            "max_duration_ms": 7,
            "measured_count": 2,
        }
    ]


def test_a_successful_call_past_the_cap_still_decides_the_status(analytics, errors):
    configure(limits={"max_calls_per_interaction": 1})
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_call(provider="openai", model="m1", error_type="rate_limit")
    interaction.record_call(provider="openai", model="m2", finish_reason="stop")
    interaction.end()
    p = response(analytics)
    assert p["response_status"] == "success"
    assert p["primary_model"] == "m2"
    assert p["finish_reason"] == "stop"
    assert "total_cost_usd" not in p


# --------------------------------------------------------------------------- bounded maps


def test_a_bounded_map_evicts_the_oldest_and_reports(analytics, errors):
    configure(limits={"max_map_entries": 2})
    store: _bounded.BoundedDict[str, int] = _bounded.BoundedDict("test.map")
    store["a"] = 1
    store["b"] = 2
    store["a"] = 1  # refreshed: b is now the oldest
    store["c"] = 3
    assert list(store) == ["a", "c"]
    seen: _bounded.BoundedSet[str] = _bounded.BoundedSet("test.set")
    for item in ("x", "y", "z"):
        seen.add(item)
    assert list(seen) == ["y", "z"]
    assert "x" not in seen
    seen.discard("y")
    assert list(seen) == ["z"]
    assert errors == [{"kind": "limit_reached", "where": "test.map"}]


def test_remembered_clients_are_capped(analytics, errors):
    configure(limits={"max_map_entries": 2})
    _core._clients.clear()

    Client = NullAnalytics

    clients = [Client() for _ in range(3)]
    for client in clients:
        _core.note_client(client)
    assert _core.remembered_clients() == clients[1:]
    assert errors == [{"kind": "limit_reached", "where": "clients"}]
    _core.note_client(clients[0])  # remembered again when the SDK next sends through it
    assert _core.remembered_clients() == [clients[2], clients[0]]


def test_a_full_classifier_queue_is_a_limit(analytics, errors, monkeypatch):
    from rudderstack.ai import _classify

    monkeypatch.setattr(_classify, "MAX_QUEUED", -_classify.MAX_IN_FLIGHT)
    configure(classifier={"classify": lambda turn: {"intent": "a", "outcome": "resolved"}, "intents": ["a"]})
    with ai_interaction(user_id="u", prompt_text="hi"):
        pass
    assert {"kind": "limit_reached", "where": "classifier.queue"} in errors


def test_a_paused_run_keeps_its_slot_and_resumes_in_process_and_from_a_snapshot(analytics, errors):
    configure(limits={"max_open_interactions": 1})
    a = start_interaction(user_id="u", emit_prompt=False)
    snapshot = a.pause()
    assert a.paused and id(a) not in _core._open_interactions
    b = start_interaction(user_id="u", emit_prompt=False)
    assert b.record_call(provider="openai", model="gpt-4o-mini") is False
    assert errors == [{"kind": "limit_reached", "where": "maxOpenInteractions"}]
    # Resuming a counted run always succeeds, in process and from its snapshot.
    a.resume()
    assert not a.paused and _core._open_interactions[id(a)] is a
    snapshot = a.pause()
    assert snapshot is not None
    restored = start_interaction(user_id="u", resume=snapshot, emit_prompt=False)
    assert restored.record_call(provider="openai", model="gpt-4o-mini") is True
    assert len(errors) == 1
    # A snapshot of a run this process does not count is admitted normally.
    foreign = start_interaction(
        user_id="u", resume={**snapshot, "interaction_id": "other"}, emit_prompt=False
    )
    assert foreign.record_call(provider="openai", model="gpt-4o-mini") is False
    restored.end()
    assert start_interaction(user_id="u", emit_prompt=False).record_call(provider="openai", model="m") is True


def test_a_replayed_folded_span_counts_once_and_leaves_a_pending_call_waiting(analytics, errors):
    configure(limits={"max_calls_per_interaction": 1})
    interaction = start_interaction(user_id="u", emit_prompt=False, tool_breakdown=True)
    interaction.record_tool_call(tool_call_ids=["stored"], tool_names=["a"])
    interaction.record_tool_result("stored", error=False)
    # Past the cap, a tool span folds and its local key routes its result.
    interaction.record_tool_call(tool_call_ids=["span:x"], tool_names=["a"], span=True)
    interaction.record_tool_result("span:x", error=True, duration_ms=100)
    # A wrapper's call of the same tool, retained past the cap and still waiting.
    interaction.record_tool_call(tool_call_ids=["pending"], tool_names=["a"])
    # The folded span reported again: it must reach its group, not the waiting call.
    interaction.record_tool_call(tool_call_ids=["span:x"], tool_names=["a"], span=True)
    interaction.record_tool_result("span:x", error=True, duration_ms=300)
    snapshot = interaction.pause()
    assert snapshot is not None
    assert [t.get("tool_call_id") for t in snapshot.get("pending_tools", [])] == ["pending"]
    interaction.end()
    assert analytics.named("ai_response_received")[0]["properties"]["tool_breakdown"] == [
        {
            "tool_name": "a",
            "call_count": 2,
            "error_count": 1,
            "error_types": {"api_error": 1},
            "duration_ms": 100,
            "max_duration_ms": 100,
            "measured_count": 1,
        }
    ]


def test_a_past_cap_failure_counts_once_when_its_category_reports_the_call_again(analytics, errors):
    configure(limits={"max_calls_per_interaction": 1})
    interaction = start_interaction(user_id="u", emit_prompt=False, tool_breakdown=True)
    for tool_call_id in ("t1", "t2", "t3"):
        interaction.record_tool_call(tool_call_ids=[tool_call_id], tool_names=["a"])
    interaction.record_tool_result("t1", error=False)

    class Reentrant(str):
        reentered = False

        def __hash__(self) -> int:
            if not Reentrant.reentered:
                Reentrant.reentered = True
                interaction.record_tool_result("t3", error=True, error_type="timeout")
            return str.__hash__(self)

    interaction.record_tool_result("t3", error=True, error_type=Reentrant("denied"))
    interaction.end()
    assert response(analytics)["tool_breakdown"] == [
        {"tool_name": "a", "call_count": 3, "error_count": 1, "error_types": {"denied": 1}}
    ]


def test_a_past_cap_failure_reported_again_after_its_category_raised_counts_once(analytics, errors):
    configure(limits={"max_calls_per_interaction": 1})
    interaction = start_interaction(user_id="u", emit_prompt=False, tool_breakdown=True)
    for tool_call_id in ("t1", "t2", "t3"):
        interaction.record_tool_call(tool_call_ids=[tool_call_id], tool_names=["a"])
    interaction.record_tool_result("t1", error=False)

    class Raising(str):
        def __hash__(self) -> int:
            raise RuntimeError("boom")

    interaction.record_tool_result("t3", error=True, error_type=Raising("denied"))
    interaction.record_tool_result("t3", error=True, error_type="denied")
    interaction.end()
    assert response(analytics)["tool_breakdown"] == [
        {"tool_name": "a", "call_count": 3, "error_count": 1, "error_types": {"denied": 1}}
    ]
