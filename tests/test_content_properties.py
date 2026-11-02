"""Custom properties cannot bypass the content capture setting; dropped names warn once."""

import pytest

from rudderstack.ai import ai_interaction, configure, track_action

CONTENT_FIELDS = [
    "prompt_text",
    "response_text",
    "feedback_text",
    "intent_summary",
    "explanation",
    "call_reason",
    "capability_detail",
]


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
