"""Custom properties cannot bypass the content capture setting; dropped names warn once."""

import json
from pathlib import Path

import pytest

from rudderstack.ai import ai_interaction, configure, start_interaction, track_action

CONTENT_NAMES = [
    "prompt_text",
    "response_text",
    "feedback_text",
    "intent_summary",
    "explanation",
    "call_reason",
    "capability_detail",
    "error_message",
    "input_messages",
    "output_text",
    "output_tool_calls",
]


def variants(name):
    words = name.split("_")
    return sorted(
        {
            name,
            name.upper(),
            words[0] + "".join(word.title() for word in words[1:]),
            "".join(word.title() for word in words),
            "-".join(words),
            " ".join(words),
            "--".join(words),
            "  ".join(words),
            ".".join(words),
            "_-.  _".join(words),
            "__" + name + "__",
            "__" + "-".join(word.title() for word in words) + "__",
        }
    )


CONTENT_FIELDS = [variant for name in CONTENT_NAMES for variant in variants(name)]


@pytest.mark.parametrize("name", CONTENT_FIELDS)
@pytest.mark.parametrize("path", ["end", "pause", "tool", "action"])
def test_custom_content_property_dropped_warns_once(analytics, caplog, name, path):
    configure(
        event_rules={
            "tools": {"save": {"event": "saved", "properties": lambda args, result: {name: "secret"}}}
        }
    )
    for _ in range(2):
        with ai_interaction(user_id="u") as interaction:
            if path == "end":
                interaction.end(extra_properties={name: "secret", "safe": 7})
            elif path == "pause":
                interaction.pause(extra_properties={name: "secret", "safe": 7})
            elif path == "tool":
                interaction.record_tool_call(tool_call_ids=["t"], tool_names=["save"])
                interaction.record_tool_result("t", result="ok")
            else:
                track_action(
                    "feedback_given",
                    interaction_id=interaction.id,
                    conversation_id=interaction.conversation_id,
                    action_details={name: "secret", "feedback_type": "positive"},
                )
    for event in analytics.events:
        props = event["properties"]
        assert name not in props and name not in props.get("action_details", {})
    warnings = [
        r.message for r in caplog.records if r.levelname == "WARNING" and "custom property" in r.message
    ]
    assert warnings == [f"rudderstack.ai: custom property {name} was dropped because content capture is off"]
    assert "secret" not in caplog.text


def test_content_capture_on_does_not_warn_about_custom_content(analytics, caplog):
    with ai_interaction(user_id="u", capture_content=True) as interaction:
        interaction.end(response_text="answer", extra_properties={"response_text": "override"})
    assert analytics.one("ai_response_received")["properties"]["response_text"] == "answer"
    assert "custom property" not in caplog.text


@pytest.mark.parametrize("name", CONTENT_FIELDS)
def test_restored_paused_tool_outcome_filters_and_warns(analytics, caplog, name):
    configure(event_rules={"tools": {"late-tool": {"event": "searched"}}})
    snapshot = json.loads(
        (Path(__file__).parents[1] / "spec/fixtures/pause-pending-usage-v0.1.json").read_text()
    )["snapshot"]
    snapshot["pending_tools"][0]["rule_outcome"]["properties"] = {name: "private", "label": "kept"}
    interaction = start_interaction(resume=snapshot, capture_content=False)
    interaction.end(status="success")
    properties = analytics.one("searched")["properties"]
    assert properties["label"] == "kept"
    assert name not in properties
    assert any(name in r.message and r.levelname == "WARNING" for r in caplog.records)
    assert "private" not in caplog.text


def test_content_warning_rearms_with_classifier_configure(analytics, caplog):
    for config in ({}, {"capture_content": False}, {"classifier": None}):
        configure(**config)
        with ai_interaction(user_id="u") as interaction:
            interaction.end(extra_properties={"explanation": "private"})
    warnings = [r for r in caplog.records if r.levelname == "WARNING" and "custom property" in r.message]
    assert len(warnings) == 2


@pytest.mark.parametrize("name", CONTENT_FIELDS)
@pytest.mark.parametrize("capture", [False, True])
def test_content_name_variants_follow_capture_setting(name, capture):
    from rudderstack.ai._core import _drop_custom_content

    props = {name: "private", "promptLength": 5, "cardKinds": ["summary"]}
    filtered = _drop_custom_content(props, capture)
    assert (name in filtered) is capture
    assert filtered["promptLength"] == 5
    assert filtered["cardKinds"] == ["summary"]


@pytest.mark.parametrize(
    "name",
    [
        "PrimaryModel",
        "primaryModel",
        "primary-model",
        "primary model",
        "primary--model",
        "primary  model",
        "primary.model",
        "__primary_model__",
        "_-Primary-._Model-_",
        "RESPONSE_STATUS",
        "responseStatus",
        "usageBreakdown",
        "InteractionID",
    ],
)
@pytest.mark.parametrize("path", ["end", "pause", "tool"])
@pytest.mark.parametrize("capture", [False, True])
def test_reserved_property_variants_cannot_shadow_sdk_fields(analytics, name, path, capture):
    configure(
        event_rules={"tools": {"save": {"event": "saved", "properties": lambda args, result: {name: "fake"}}}}
    )
    with ai_interaction(user_id="u", capture_content=capture) as interaction:
        if path == "end":
            interaction.end(extra_properties={name: "fake", "promptLength": 5, "cardKinds": ["summary"]})
        elif path == "pause":
            interaction.pause(extra_properties={name: "fake", "promptLength": 5, "cardKinds": ["summary"]})
        else:
            interaction.record_tool_call(tool_call_ids=["t"], tool_names=["save"])
            interaction.record_tool_result("t", result="ok")
    assert all(name not in event["properties"] for event in analytics.events)
    if path != "tool":
        props = analytics.one("ai_response_received")["properties"]
        assert props["promptLength"] == 5 and props["cardKinds"] == ["summary"]


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ("promptText", "prompt_text"),
        ("PromptText", "prompt_text"),
        ("HTTPStatus", "http_status"),
        ("HTTP2Status", "http2_status"),
        ("prompt--text", "prompt_text"),
        ("prompt  text", "prompt_text"),
        ("Prompt-Text", "prompt_text"),
        ("__prompt_text__", "prompt_text"),
        ("primary--model", "primary_model"),
        ("...", ""),
    ],
)
def test_warehouse_property_names(original, expected):
    from rudderstack.ai._core import _property_name

    assert _property_name(original) == expected


def test_unrelated_properties_keep_original_names(analytics, caplog):
    safe = {"promptLength": 5, "promptSource": "user", "responseTimeMs": 7, "cardKinds": ["summary"]}
    with ai_interaction(user_id="u") as interaction:
        interaction.end(extra_properties=safe)
    props = analytics.one("ai_response_received")["properties"]
    assert {key: props[key] for key in safe} == safe
    assert "custom property" not in caplog.text


def test_content_warnings_are_per_original_key(analytics, caplog):
    names = ["prompt--text", "prompt  text", "Prompt-Text", "__prompt_text__"]
    for _ in range(2):
        with ai_interaction(user_id="u") as interaction:
            interaction.end(extra_properties=dict.fromkeys(names, "private"))
    warnings = [r.message for r in caplog.records if "custom property" in r.message]
    assert warnings == [
        f"rudderstack.ai: custom property {name} was dropped because content capture is off" for name in names
    ]
