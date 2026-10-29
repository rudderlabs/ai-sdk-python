"""Per-event sampling: configure(sample_rates=...)."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest

import rudderstack.ai
from rudderstack.ai import _core, _sample, ai_interaction, track_limit_reached
from rudderstack.ai.check._schema import CLIENT_FILE, SPEC_FILE, Schemas, bundled, load_schema

FIXTURE = json.loads(
    (pathlib.Path(__file__).resolve().parents[1] / "spec" / "fixtures" / "sampling-v0.1.json").read_text()
)
KEPT = "3f2c9a4e-8b1d-4c6f-9e2a-7d5b1c0e4a93"  # bucket 0.39
DROPPED = "11111111-1111-4111-8111-111111111111"  # bucket 0.74


def answer(interaction_id: str, calls: int = 1) -> None:
    with ai_interaction(user_id="u", interaction_id=interaction_id) as interaction:
        for _ in range(calls):
            interaction.record_call(provider="openai", model="gpt-4o-mini", input_tokens=5, output_tokens=5)


def tool_called(interaction_id: str) -> dict[str, Any]:
    return {
        "server_name": "s",
        "interaction_id": interaction_id,
        "request_id": "r",
        "tool_name": "t",
        "tool_status": "success",
    }


def emit(analytics: Any, event: str, properties: dict[str, Any]) -> None:
    _core._emit(analytics.client, event, "u", None, properties, integration="mcp", context=None)


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: f"{c['interaction_id']}@{c['rate']}")
def test_shared_fixture(analytics, case):
    assert _sample.bucket(case["interaction_id"]) == case["hash"] / 2**32
    rudderstack.ai.configure(emit_llm_calls=True, sample_rates={"ai_llm_response_received": case["rate"]})
    answer(case["interaction_id"])
    assert len(analytics.named("ai_llm_response_received")) == (1 if case["keep"] else 0)


def test_limit_events_are_sampled_by_interaction_and_validate_sample_rate(analytics):
    rudderstack.ai.configure(sample_rates={"ai_limit_reached": 0.1})
    for interaction_id in ("interaction-ü-✓", "i1"):
        track_limit_reached(user_id="u", limit_type="credits", interaction_id=interaction_id)
    properties = analytics.one("ai_limit_reached")["properties"]
    assert properties["interaction_id"] == "interaction-ü-✓"
    assert properties["sample_rate"] == 0.1
    server, client = load_schema(bundled(SPEC_FILE)), load_schema(bundled(CLIENT_FILE))
    schemas = Schemas(
        server, client, {server["$id"]: bundled(SPEC_FILE), client["$id"]: bundled(CLIENT_FILE)}
    )
    assert schemas.errors(server, "ai_limit_reached", properties) == []
    for sample_rate in (0, -0.1, 1.1, "0.1"):
        assert schemas.errors(server, "ai_limit_reached", {**properties, "sample_rate": sample_rate})


def test_account_wide_limit_events_are_sampled_at_random(analytics, monkeypatch):
    draws = iter([0.4, 0.6])
    monkeypatch.setattr(_sample.random, "random", lambda: next(draws))
    rudderstack.ai.configure(sample_rates={"ai_limit_reached": 0.5})
    for _ in range(2):
        track_limit_reached(user_id="u", limit_type="credits")
    assert analytics.one("ai_limit_reached")["properties"] == {"limit_type": "credits", "sample_rate": 0.5}


def test_kept_events_carry_sample_rate(analytics):
    rudderstack.ai.configure(emit_llm_calls=True, sample_rates={"ai_llm_response_received": 0.1})
    answer("interaction-ü-✓")  # bucket 0.0175
    assert analytics.one("ai_llm_response_received")["properties"]["sample_rate"] == 0.1


def test_no_sample_rate_without_a_rate_or_at_rate_1(analytics):
    rudderstack.ai.configure(emit_llm_calls=True, sample_rates={"ai_user_prompt_created": 1})
    answer("i1")
    assert analytics.events
    assert all("sample_rate" not in e["properties"] for e in analytics.events)


def test_ai_response_received_is_unsampled_by_default(analytics):
    rudderstack.ai.configure(
        emit_llm_calls=True, sample_rates={"ai_llm_response_received": 0, "mcp_tool_called": 0}
    )
    answer("i1")
    assert analytics.named("ai_llm_response_received") == []
    assert "sample_rate" not in analytics.one("ai_response_received")["properties"]
    assert len(analytics.named("ai_user_prompt_created")) == 1


def test_sampling_preserves_one_shot_server_fields_and_credit_totals(analytics):
    rudderstack.ai.configure(
        emit_llm_calls=True,
        credits=lambda call: 2,
        sample_rates={"ai_llm_response_received": 0.5},
    )
    for interaction_id in (KEPT, DROPPED):
        with ai_interaction(
            user_id="u", interaction_id=interaction_id, one_shot=True, agent_version="v2", variant="control"
        ) as interaction:
            for _ in range(3):
                interaction.record_call(
                    provider="openai", model="gpt-4o-mini", input_tokens=5, output_tokens=5
                )
    calls = analytics.named("ai_llm_response_received")
    assert len(calls) == 3
    for event in calls:
        properties = event["properties"]
        assert properties["interaction_id"] == properties["conversation_id"] == KEPT
        assert properties["credits"] == 2
        assert properties["agent_version"] == "v2"
        assert properties["variant"] == "control"
        assert properties["sample_rate"] == 0.5
    responses = analytics.named("ai_response_received")
    assert len(responses) == 2
    for event in responses:
        properties = event["properties"]
        assert properties["conversation_id"] == properties["interaction_id"]
        assert properties["total_credits"] == properties["usage_breakdown"][0]["credits"] == 6
        assert properties["llm_call_count"] == 3
        assert "sample_rate" not in properties


def test_one_interactions_sampled_events_stay_together(analytics):
    rudderstack.ai.configure(emit_llm_calls=True, sample_rates={"ai_llm_response_received": 0.5})
    answer(KEPT, 3)
    answer(DROPPED, 3)
    kept = analytics.named("ai_llm_response_received")
    assert len(kept) == 3
    assert {e["properties"]["interaction_id"] for e in kept} == {KEPT}
    assert len(analytics.named("ai_response_received")) == 2


def test_keeps_roughly_the_configured_share():
    rates = _sample.sample_rates_of({"ai_llm_response_received": 0.2})
    kept = sum(
        _sample.sample("ai_llm_response_received", {"interaction_id": f"interaction-{n}"}, rates) is not None
        for n in range(2000)
    )
    assert 0.17 < kept / 2000 < 0.23


def test_events_without_an_interaction_id_are_drawn_at_random(analytics, monkeypatch):
    draws = iter([0.4, 0.6])
    monkeypatch.setattr(_sample.random, "random", lambda: next(draws))
    rudderstack.ai.configure(sample_rates={"mcp_client_seen": 0.5})
    emit(analytics, "mcp_client_seen", {"server_name": "s"})
    emit(analytics, "mcp_client_seen", {"server_name": "s"})
    assert [e["properties"].get("sample_rate") for e in analytics.named("mcp_client_seen")] == [0.5]


def test_mcp_tool_called_is_sampled_by_interaction_id(analytics):
    rudderstack.ai.configure(sample_rates={"mcp_tool_called": 0.1})
    emit(analytics, "mcp_tool_called", tool_called("interaction-ü-✓"))
    emit(analytics, "mcp_tool_called", tool_called("i1"))
    assert [e["properties"]["interaction_id"] for e in analytics.named("mcp_tool_called")] == [
        "interaction-ü-✓"
    ]


def test_the_callers_properties_are_unchanged(analytics):
    rudderstack.ai.configure(sample_rates={"mcp_tool_called": 0.5})
    properties = tool_called(KEPT)
    emit(analytics, "mcp_tool_called", properties)
    assert analytics.one("mcp_tool_called")["properties"]["sample_rate"] == 0.5
    assert "sample_rate" not in properties


def test_ai_response_received_can_be_sampled_when_asked(analytics):
    rudderstack.ai.configure(sample_rates={"ai_response_received": 0.5})
    answer(KEPT)
    answer(DROPPED)
    assert [e["properties"]["sample_rate"] for e in analytics.named("ai_response_received")] == [0.5]


def test_rates_are_replaced_and_none_clears_them(analytics):
    rudderstack.ai.configure(emit_llm_calls=True, sample_rates={"ai_llm_response_received": 0})
    rudderstack.ai.configure(sample_rates={"ai_user_prompt_created": 0})
    answer("i1")
    assert len(analytics.named("ai_llm_response_received")) == 1
    assert analytics.named("ai_user_prompt_created") == []
    rudderstack.ai.configure(sample_rates=None)
    answer("i1")
    assert len(analytics.named("ai_user_prompt_created")) == 1


@pytest.mark.parametrize(
    ("rates", "error"),
    [
        ({"mcp_tool_called": 1.5}, ValueError),
        ({"mcp_tool_called": -0.1}, ValueError),
        ({"mcp_tool_called": float("nan")}, ValueError),
        ({"mcp_tool_called": "0.5"}, TypeError),
        ({"mcp_tool_called": True}, TypeError),
        ({"": 0.5}, ValueError),
        ([0.5], TypeError),
    ],
)
def test_invalid_rates_raise_and_change_nothing(analytics, rates, error):
    rudderstack.ai.configure(emit_llm_calls=True, sample_rates={"ai_llm_response_received": 0})
    with pytest.raises(error):
        rudderstack.ai.configure(sample_rates=rates, capture_content=True)
    assert not _core._config.capture_content
    answer("i1")
    assert analytics.named("ai_llm_response_received") == []


@pytest.mark.parametrize("rates", [{}, {"ai_response_received": 1}])
def test_review_app_sample_rate_is_discarded(analytics, rates):
    rudderstack.ai.configure(sample_rates=rates)
    properties = {"sample_rate": 0.1, "custom": "kept"}
    with ai_interaction(user_id="u") as interaction:
        interaction.end(extra_properties=properties)
    assert "sample_rate" not in analytics.one("ai_response_received")["properties"]
    assert properties == {"sample_rate": 0.1, "custom": "kept"}


def test_review_json_roundtrip_preserves_sampling_bucket():
    interaction_id = "\ud800\udc00"
    restored = json.loads(json.dumps(interaction_id))
    assert _sample.bucket(interaction_id) == _sample.bucket(restored)


def test_review_declared_tool_sampling_stamp_fits_budget(analytics):
    rudderstack.ai.configure(sample_rates={"saved": 0.5})
    props = {"interaction_id": KEPT, "tool_name": "save", "blob": ""}
    props["blob"] = "x" * (30000 - _core._properties_bytes(props))
    assert _core._properties_bytes(props) == 30000
    fitted = _core.fit_tool_event_properties("saved", props, ["blob", "sample_rate"])
    emit(analytics, "saved", fitted)
    sent = analytics.one("saved")["properties"]
    assert _core._properties_bytes(sent) <= 30000
    assert sent["sample_rate"] == 0.5
    assert "blob" not in sent


@pytest.mark.parametrize("lone", [chr(0xD800), chr(0xDFFF)])
def test_unpaired_surrogate_hashes_as_replacement_character(lone):
    # Node's UTF-8 encoder and Go's string conversion both turn a lone surrogate into U+FFFD.
    assert _sample.bucket(f"a{lone}b") == _sample.bucket(f"a{chr(0xFFFD)}b")


def test_response_extras_share_the_budget_with_sample_rate(analytics):
    def end_with(blob: str, rate: float | None) -> dict[str, Any]:
        rudderstack.ai.configure(sample_rates={"ai_response_received": rate} if rate else {})
        i = rudderstack.ai.start_interaction(user_id="u", emit_prompt=False, interaction_id=KEPT)
        i.end(extra_properties={"blob": blob})
        return analytics.named("ai_response_received")[-1]["properties"]

    base = _core._properties_bytes(end_with("", None))
    blob = "x" * (_core.MAX_PROPERTIES_BYTES - base)
    unsampled = end_with(blob, None)
    assert _core._properties_bytes(unsampled) == _core.MAX_PROPERTIES_BYTES
    assert unsampled["blob"] == blob
    sampled = end_with(blob, 0.5)
    assert "blob" not in sampled
    assert sampled["sample_rate"] == 0.5
    assert sampled["response_status"] == "success"
    assert _core._properties_bytes(sampled) <= _core.MAX_PROPERTIES_BYTES


@pytest.mark.parametrize("interaction_id", [KEPT, DROPPED])
@pytest.mark.parametrize("sample_answers", [False, True])
def test_sampling_stays_consistent_across_pauses_and_json_restore(
    analytics, monkeypatch, interaction_id, sample_answers
):
    def unexpected_random_draw():
        pytest.fail("segments with an interaction_id must use its deterministic sampling draw")

    monkeypatch.setattr(_sample.random, "random", unexpected_random_draw)
    rates = {"ai_llm_response_received": 0.5}
    if sample_answers:
        rates["ai_response_received"] = 0.5
    rudderstack.ai.configure(emit_llm_calls=True, sample_rates=rates)
    with ai_interaction(user_id="u", interaction_id=interaction_id, one_shot=True) as interaction:
        interaction.record_call(provider="openai", model="gpt-4o-mini", input_tokens=5, output_tokens=5)
        interaction.pause(reason="approval")
        interaction.resume()
        interaction.record_call(provider="openai", model="gpt-4o-mini", input_tokens=5, output_tokens=5)
        snapshot = interaction.pause(reason="human_input")
    assert snapshot is not None
    with ai_interaction(resume=json.loads(json.dumps(snapshot))) as restored:
        assert restored.id == restored.conversation_id == interaction_id
        restored.record_call(provider="openai", model="gpt-4o-mini", input_tokens=5, output_tokens=5)
    calls = analytics.named("ai_llm_response_received")
    responses = analytics.named("ai_response_received")
    assert len(calls) == (3 if interaction_id == KEPT else 0)
    assert len(responses) == (3 if not sample_answers or interaction_id == KEPT else 0)
    for event in calls + responses:
        properties = event["properties"]
        assert properties["interaction_id"] == interaction_id
        if event["event"] == "ai_llm_response_received" or sample_answers:
            assert properties["sample_rate"] == 0.5
        else:
            assert "sample_rate" not in properties
    if responses:
        assert [e["properties"]["response_status"] for e in responses] == ["paused", "paused", "success"]
        assert [e["properties"]["llm_call_count"] for e in responses] == [1, 1, 1]
        assert responses[-1]["properties"]["pause_count"] == 2
