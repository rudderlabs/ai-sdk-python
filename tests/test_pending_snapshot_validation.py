import json
from pathlib import Path

import pytest

from rudderstack.ai import _core, configure, start_interaction

CROSS_SDK = json.loads(
    (Path(__file__).parents[1] / "spec/fixtures/pause-pending-usage-v0.1.json").read_text()
)["cross_sdk"]


@pytest.mark.parametrize("case", CROSS_SDK["validation"], ids=lambda case: case["name"])
def test_shared_pending_validation(analytics, case):
    snapshot = json.loads(json.dumps(case["snapshot"]))
    interaction = start_interaction(resume=snapshot)
    assert (interaction.id == snapshot["interaction_id"]) == case["expected"]["kept_id"]
    interaction.end()
    response = analytics.named("ai_response_received")[-1]["properties"]
    for key, value in case["expected"]["response"].items():
        assert response[key] == value


@pytest.mark.parametrize("entry", CROSS_SDK["roundtrip"]["snapshots"], ids=lambda entry: entry["written_by"])
def test_shared_call_and_tool_roundtrip(analytics, entry):
    configure(emit_llm_calls=True, tool_breakdown=True)
    snapshot = json.loads(json.dumps(entry["snapshot"]))
    interaction = start_interaction(resume=snapshot)
    assert interaction.id == snapshot["interaction_id"]
    interaction.end()
    interaction.end()
    responses = analytics.named("ai_response_received")
    assert len(responses) == 1
    response = responses[0]["properties"]
    expected = CROSS_SDK["roundtrip"]["expected"]
    for key, value in expected["response"].items():
        assert response[key] == value
    for key in expected["absent_response_fields"]:
        assert key not in response


@pytest.mark.parametrize(
    ("array", "field"),
    [
        ("pending_calls", "input_tokens"),
        ("pending_calls", "credits"),
        ("pending_tools", "call_count"),
        ("pending_tools", "duration_ms"),
    ],
)
@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True, "12", None])
def test_malformed_pending_numbers_reject_the_whole_snapshot(analytics, array, field, value):
    snapshot = json.loads(json.dumps(CROSS_SDK["validation"][0]["snapshot"]))
    snapshot["pending_calls"][0].pop("started_at")
    snapshot[array][0][field] = value
    interaction = start_interaction(resume=snapshot)
    assert interaction.id != snapshot["interaction_id"]
    interaction.end()
    response = analytics.named("ai_response_received")[-1]["properties"]
    assert response["llm_call_count"] == response["tool_call_count"] == 0


@pytest.mark.parametrize(
    ("array", "fields", "flags"),
    [
        (
            "pending_calls",
            _core._PENDING_CALL_FIELDS,
            (
                "last",
                "last_ok",
                "history_only",
                "unpriced",
                "fees_unknown",
                "report_sequence",
                "started_at",
                "ended_at",
            ),
        ),
        ("pending_tools", _core._PENDING_TOOL_FIELDS, ("overflow",)),
    ],
)
def test_each_portable_field_rejects_a_wrong_type(array, fields, flags):
    for key in [*(field[0] for field in fields if field[0] != "span_matched"), *flags]:
        assert not _core._snapshot_extensions_valid({array: [{key: []}]}), key
