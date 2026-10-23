"""Failure containment: SDK failures never reach host code, and are reported through ``on_error``."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest

import rudderstack.ai
from rudderstack.ai import (
    ErrorInfo,
    RudderStackAIError,
    _core,
    _errors,
    ai_interaction,
    ai_task,
    configure,
    start_interaction,
    track_action,
)


class Boom(Exception):
    """An SDK failure carrying something secret in its message."""


SECRET = "sk-secret-in-message"


def boom(*args: Any, **kwargs: Any) -> Any:
    raise Boom(SECRET)


@pytest.fixture
def errors() -> Any:
    seen: list[tuple[BaseException, ErrorInfo]] = []
    configure(on_error=lambda error, info: seen.append((error, info)))
    yield seen
    configure(on_error=None)


# --------------------------------------------------------------------------- the hook


def test_on_error_gets_the_error_and_its_kind_and_step(analytics, errors):
    _errors.report("internal", "somewhere", Boom(SECRET))
    assert len(errors) == 1
    error, info = errors[0]
    assert isinstance(error, Boom)
    assert info == {"kind": "internal", "where": "somewhere"}


def test_on_error_is_called_once_per_kind_per_minute(analytics, errors, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(_errors.time, "monotonic", lambda: now[0])
    _errors.report("internal", "a", Boom())
    _errors.report("internal", "b", Boom())
    _errors.report("user_callback", "c", Boom())
    assert [i["where"] for _, i in errors] == ["a", "c"]
    now[0] += _errors.ON_ERROR_EVERY_S
    _errors.report("internal", "d", Boom())
    assert [i["where"] for _, i in errors] == ["a", "c", "d"]


def test_a_raising_on_error_is_ignored(analytics):
    configure(on_error=boom)
    try:
        _errors.report("internal", "x", Boom())  # no raise
    finally:
        configure(on_error=None)


def test_on_error_must_be_callable():
    with pytest.raises(TypeError):
        configure(on_error="nope")  # type: ignore[arg-type]


def test_without_on_error_one_warning_per_kind_never_the_message(analytics, caplog):
    caplog.set_level(logging.DEBUG, logger="rudderstack.ai")
    _errors.report("internal", "step.one", Boom(SECRET))
    _errors.report("internal", "step.two", Boom(SECRET))
    _errors.report("limit_reached", "limits", RudderStackAIError("max_open_interactions reached"))
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == [
        "rudderstack.ai: step.one failed (Boom) [internal]; your code is unaffected",
        "rudderstack.ai: max_open_interactions reached [limit_reached]; your code is unaffected",
    ]
    assert SECRET not in caplog.text


def test_configuring_on_error_again_rearms_the_warnings(analytics, caplog):
    _errors.report("internal", "a", Boom())
    configure(on_error=None)
    _errors.report("internal", "b", Boom())
    assert sum(r.levelno == logging.WARNING for r in caplog.records) == 2


def test_the_public_types_are_exported():
    assert rudderstack.ai.RudderStackAIError is RudderStackAIError
    assert {"ErrorInfo", "ErrorKind", "OnError", "RudderStackAIError"} <= set(rudderstack.ai.__all__)


# --------------------------------------------------------------------------- the user's error wins


def test_a_failing_end_never_replaces_the_users_error(analytics, errors, monkeypatch):
    monkeypatch.setattr(_core.Interaction, "_send", boom)
    with pytest.raises(ValueError, match="the user's"), ai_interaction(user_id="u"):
        raise ValueError("the user's")
    assert [i["kind"] for _, i in errors] == ["internal"]


def test_a_failing_end_never_raises_out_of_a_successful_block(analytics, errors, monkeypatch):
    monkeypatch.setattr(_core.Interaction, "_send", boom)
    with ai_interaction(user_id="u") as interaction:
        pass
    assert interaction.ended
    assert errors[0][1]["kind"] == "internal"


async def test_a_failing_end_never_replaces_the_users_error_async(analytics, errors, monkeypatch):
    monkeypatch.setattr(_core.Interaction, "_build_response_properties", boom)
    with pytest.raises(ValueError, match="the user's"):
        async with ai_interaction(user_id="u"):
            raise ValueError("the user's")
    assert errors


def test_a_failing_task_end_never_replaces_the_users_error(analytics, errors, monkeypatch):
    monkeypatch.setattr(_core.Interaction, "_send", boom)
    with pytest.raises(ValueError, match="the user's"), ai_task("job", flush=False):
        raise ValueError("the user's")


def test_a_failing_bound_stream_end_keeps_the_items_and_the_users_error(analytics, errors, monkeypatch):
    monkeypatch.setattr(_core.Interaction, "_send", boom)

    def stream():
        yield "a"
        raise ValueError("the user's")

    interaction = start_interaction(user_id="u")
    seen: list[str] = []
    with pytest.raises(ValueError, match="the user's"):
        seen.extend(interaction.bind(stream()))
    assert seen == ["a"]


# --------------------------------------------------------------------------- start


def test_a_failing_start_runs_the_body_untracked(analytics, errors, monkeypatch):
    monkeypatch.setattr(_core, "valid_surface", boom)
    with ai_interaction(user_id="u", prompt_text="hi") as interaction:
        assert interaction.record_call(provider="openai", model="m") is False
        interaction.set_intent("x")
        interaction.record_tool_call(tool_names=["t"])
    assert interaction.end() is None
    assert analytics.events == []
    assert errors[0][1] == {"kind": "internal", "where": "interaction.start"}


def test_a_failing_start_returns_an_untracked_interaction(analytics, errors, monkeypatch):
    monkeypatch.setattr(_core, "_cookie_identity", boom)
    interaction = start_interaction(user_id="u")
    assert interaction.id and interaction.conversation_id
    assert interaction.end() is None
    assert analytics.events == []


# --------------------------------------------------------------------------- bad input


def test_record_call_with_bad_input_never_raises(analytics, errors):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider=object(), model=123)  # type: ignore[arg-type]
        interaction.record_call(provider="openai", model="m", input_tokens=5)
    event = analytics.one("ai_response_received")
    assert event["properties"]["total_input_tokens"] == 5


def test_record_tool_call_with_bad_ids_never_raises(analytics, errors):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_tool_call(tool_call_ids=[123, None], tool_names=[object(), "t"])  # type: ignore[list-item]
        interaction.record_tool_result(456)  # type: ignore[arg-type]
    assert analytics.one("ai_response_received")


def test_a_raising_track_is_reported_as_internal(analytics, errors, monkeypatch):
    monkeypatch.setattr(analytics.client, "track", boom)
    with ai_interaction(user_id="u"):
        pass
    assert errors[0][1] == {"kind": "internal", "where": "track"}


def test_track_action_with_a_raising_client_never_raises(analytics, errors, monkeypatch):
    monkeypatch.setattr(analytics.client, "track", boom)
    track_action("copied_response", interaction_id="i", conversation_id="c")
    assert errors


# --------------------------------------------------------------------------- user callbacks


def test_a_raising_redact_hook_is_a_user_callback(analytics, errors):
    configure(redact=boom, capture_content=True)
    with ai_interaction(user_id="u", prompt_text="hello"):
        pass
    prompt = analytics.one("ai_user_prompt_created")
    assert "prompt_text" not in prompt["properties"]
    assert errors[0][1] == {"kind": "user_callback", "where": "redact"}


def test_raising_event_rule_callbacks_are_user_callbacks(analytics, errors):
    configure(event_rules={"tools": {"t": {"event": "t_used", "when": boom}}})
    with ai_interaction(user_id="u") as interaction:
        interaction.record_tool_call(tool_call_ids=["c1"], tool_names=["t"])
        interaction.record_tool_result("c1", error=False)
    assert analytics.named("t_used") == []
    assert errors[0][1] == {"kind": "user_callback", "where": "event_rules.when"}


def test_a_raising_event_rule_properties_is_a_user_callback(analytics, errors):
    configure(event_rules={"tools": {"t": {"event": "t_used", "properties": boom}}})
    with ai_interaction(user_id="u") as interaction:
        interaction.record_tool_call(tool_call_ids=["c1"], tool_names=["t"])
        interaction.record_tool_result("c1", error=False)
    assert len(analytics.named("t_used")) == 1
    assert errors[0][1] == {"kind": "user_callback", "where": "event_rules.properties"}


def test_a_raising_classifier_is_a_user_callback_without_its_message(analytics, errors):
    configure(classifier={"classify": boom, "intents": ["a"]})
    with ai_interaction(user_id="u", prompt_text="hi"):
        pass
    assert rudderstack.ai.flush(5)
    assert errors[0][1] == {"kind": "user_callback", "where": "classifier"}


def test_a_raising_evaluator_is_a_user_callback(analytics, errors):
    configure(evaluator=boom)
    with ai_interaction(user_id="u", prompt_text="hi"):
        pass
    assert rudderstack.ai.flush(5)
    assert errors[0][1] == {"kind": "user_callback", "where": "evaluator"}


def test_a_failing_classification_send_stays_on_its_thread(analytics, errors, monkeypatch):
    configure(classifier={"classify": lambda turn: {"intent": "a", "outcome": "resolved"}, "intents": ["a"]})
    with ai_interaction(user_id="u", prompt_text="hi") as interaction:
        pass
    monkeypatch.setattr(_core.Interaction, "_send", boom)
    handle = interaction._classification
    assert handle is not None
    assert rudderstack.ai.flush(5)
    assert handle.exception() is None  # type: ignore[union-attr]


async def test_a_failing_async_classification_send_is_retrieved(analytics, errors, monkeypatch):
    async def classify(turn: Any) -> dict[str, str]:
        return {"intent": "a", "outcome": "resolved"}

    configure(classifier={"classify": classify, "intents": ["a"]})
    with ai_interaction(user_id="u", prompt_text="hi") as interaction:
        pass
    monkeypatch.setattr(_core.Interaction, "_send", boom)
    task = interaction._classification
    assert isinstance(task, asyncio.Task)
    await asyncio.wait([task])
    assert task.exception() is None
