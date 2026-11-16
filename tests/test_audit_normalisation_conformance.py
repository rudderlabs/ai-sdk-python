"""Run the canonical Node audit fixture through Python helpers and emitted events."""

import json
from pathlib import Path

import pytest
from claude_agent_sdk._internal.message_parser import parse_message

from rudderstack.ai import ai_interaction, configure, register_price, track_action
from rudderstack.ai._core import _property_name
from rudderstack.ai._providers import canonical_model
from rudderstack.ai.claude_agent_sdk import record_claude_result, tracked_messages

FIXTURE = json.loads(
    (Path(__file__).resolve().parents[1] / "spec/fixtures/audit-normalisation-v0.1.json").read_text()
)


@pytest.mark.parametrize("case", FIXTURE["property_names"], ids=lambda case: case["input"])
def test_property_names(analytics, caplog, case):
    key, expected = case["input"], case["expected"]
    assert _property_name(key) == expected["normalized"]
    for _ in range(2):
        track_action(
            user_id="u",
            conversation_id="c",
            interaction_id="i",
            action_type="feedback_given",
            action_details={key: "private"},
        )
    for event in analytics.named("ai_user_action"):
        assert (key in event["properties"].get("action_details", {})) == (not expected["content"])
    warnings = [r for r in caplog.records if f"custom property {key} " in r.getMessage()]
    assert len(warnings) == (1 if expected["content"] else 0)
    configure(
        capture_content=True,
        event_rules={"tools": {"search": {"event": "searched", "properties": lambda a, r: {key: "private"}}}},
    )
    with ai_interaction(user_id="u", agent_version="v1") as interaction:
        if case.get("scope") == "tool":
            interaction.record_tool_call(tool_call_ids=["t"], tool_names=["search"])
            interaction.record_tool_result("t", error=False, result="ok")
        interaction.end(extra_properties={key: "private"})
    event_name = "searched" if case.get("scope") == "tool" else "ai_response_received"
    properties = analytics.one(event_name)["properties"]
    assert (properties.get(key) == "private") == (not expected["reserved"])


@pytest.mark.parametrize("case", FIXTURE["canonical_models"], ids=lambda case: case["input"])
def test_canonical_models(analytics, case):
    raw, expected = case["input"], case["expected"]
    assert canonical_model(raw) == expected
    register_price(raw, input_per_mtok=2, output_per_mtok=4)
    configure(emit_llm_calls=True, credits=lambda call: 7 if call.model == raw else None)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider=None, model=raw, input_tokens=1000, output_tokens=500)
        interaction.set_primary_model(raw)
    properties = analytics.one("ai_response_received")["properties"]
    assert properties["primary_model"] == expected
    assert properties["total_cost_usd"] == pytest.approx(0.004)
    assert properties["total_credits"] == 7
    assert [row["model"] for row in properties["usage_breakdown"]] == [expected]
    assert analytics.one("ai_llm_response_received")["properties"]["model"] == expected


@pytest.mark.parametrize(
    "case", [case for case in FIXTURE["calls"] if not case.get("adapter")], ids=lambda case: case["name"]
)
def test_calls(analytics, case):
    inputs, expected = case["input"], case["expected"]
    for model, price in inputs.get("prices", {}).items():
        register_price(model, **price)
    configure(emit_llm_calls=True, credits=lambda call: inputs.get("credits", {}).get(call.model))
    with ai_interaction(user_id="u") as interaction:
        for report in inputs["reports"]:
            options = {k: v for k, v in report.items() if k not in {"source", "started_at", "ended_at"}}
            options.setdefault("provider", inputs["provider"])
            options.setdefault("model", None)
            for field in ("started", "ended"):
                if f"{field}_at" in report:
                    options[f"{field}_ns"] = int(report[f"{field}_at"] * 1_000_000)
            if report["source"] == "span":
                interaction.record_span_call(**options)
            else:
                interaction.record_call(integration="anthropic", **options)
    properties = analytics.one("ai_response_received")["properties"]
    for key, value in expected.items():
        if key not in {"call_events", "groups"}:
            wanted = pytest.approx(value) if isinstance(value, float) else value
            assert properties[key] == wanted, key
    assert len(analytics.named("ai_llm_response_received")) == expected["call_events"]
    assert [
        {"model": row.get("model"), "call_count": row["call_count"]} for row in properties["usage_breakdown"]
    ] == expected["groups"]


@pytest.mark.parametrize(
    "case",
    [case for case in FIXTURE["calls"] if case.get("adapter") == "claude-agent-sdk"],
    ids=lambda case: case["name"],
)
async def test_claude_agent_sdk_calls(analytics, case):
    inputs, expected = case["input"], case["expected"]
    credited_models = []
    for model, price in inputs.get("prices", {}).items():
        register_price(model, **price)

    def credits(call):
        credited_models.append(call.model)
        per_call = inputs.get("credits", {}).get(call.model)
        return None if per_call is None else per_call * call.call_count

    configure(emit_llm_calls=True, credits=credits)

    async def messages():
        for message in inputs["messages"]:
            yield parse_message(message)

    with ai_interaction(user_id="u") as interaction:
        if inputs.get("standalone"):
            record_claude_result(parse_message(inputs["messages"][-1]), interaction, end=False)
        else:
            async for _ in tracked_messages(messages(), resumed=inputs["resumed"]):
                pass
    properties = analytics.one("ai_response_received")["properties"]
    for key, value in expected.items():
        if key not in {"call_events", "groups"}:
            wanted = pytest.approx(value) if isinstance(value, float) else value
            assert properties[key] == wanted, key
    calls = analytics.named("ai_llm_response_received")
    assert len(calls) == expected["call_events"]
    assert sorted(credited_models) == sorted(inputs["credits"])
    assert [
        {"model": row.get("model"), "call_count": row["call_count"]} for row in properties["usage_breakdown"]
    ] == expected["groups"]
    assert all(event["properties"]["model"] == expected["primary_model"] for event in calls)


@pytest.mark.parametrize("case", FIXTURE["statuses"], ids=lambda case: case["name"])
def test_statuses(analytics, case):
    with ai_interaction(user_id="u") as interaction:
        for step in case["input"]:
            options = {k: v for k, v in step.items() if k != "op"}
            if step["op"] == "call":
                interaction.record_call(provider=None, model="m", **options)
            elif step["op"] == "end":
                interaction.end(**options)
            else:
                interaction.note_outcome(**options)
    properties = analytics.one("ai_response_received")["properties"]
    assert {key: properties[key] for key in ("response_status", "error_type") if key in properties} == case[
        "expected"
    ]
