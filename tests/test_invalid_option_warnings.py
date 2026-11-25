"""Shared with the Node.js and Go SDKs: the same options, free text and an exception."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pytest

from rudderstack.ai import start_interaction, track_action


def _pause_reason(bad: Any) -> None:
    start_interaction(user_id="u").end(status="paused", pause_reason=bad)
    start_interaction(user_id="u").pause(reason=bad)


OPTIONS: dict[str, Callable[[Any], Any]] = {
    "invalid surface": lambda bad: start_interaction(user_id="u", surface=bad).end(),
    "invalid confidence": lambda bad: start_interaction(user_id="u").set_confidence(bad),
    "invalid status": lambda bad: start_interaction(user_id="u").end(status=bad),
    "invalid pause reason": _pause_reason,
    "invalid block reason": lambda bad: start_interaction(user_id="u").end(
        status="blocked", block_reason=bad
    ),
    "non-standard action_type": lambda bad: track_action(bad, interaction_id="i", conversation_id="c"),
}


@pytest.mark.parametrize("option", list(OPTIONS))
def test_an_invalid_option_value_is_logged_by_type_only(analytics, monkeypatch, caplog, option):
    monkeypatch.setenv("RUDDERSTACK_AI_DEBUG", "1")  # repeats log at debug level
    caplog.set_level(logging.DEBUG, logger="rudderstack.ai")  # other loggers (the client's) at WARNING
    for bad in ("my order 8812 never arrived", RuntimeError("card 4111 1111 1111 1111 declined")):
        OPTIONS[option](bad)
    analytics.server.reset()  # a non-standard action_type is sent as given, outside the spec
    assert option in caplog.text
    assert "8812" not in caplog.text
    assert "4111" not in caplog.text


def test_a_non_string_action_type_drops_the_action(analytics, caplog):
    track_action(RuntimeError("card 4111 declined"), interaction_id="i", conversation_id="c")  # type: ignore[arg-type]
    assert analytics.events == []
    assert "action_type of type RuntimeError is not a string" in caplog.text


def test_an_unhashable_surface_or_status_is_ignored_not_fatal(analytics):
    start_interaction(user_id="u", surface=["web"]).end()  # type: ignore[arg-type]
    start_interaction(user_id="u").end(status={"s": "x"})  # type: ignore[arg-type]
    first, second = (e["properties"] for e in analytics.named("ai_response_received"))
    assert "surface" not in first
    assert second["response_status"] == "success"
