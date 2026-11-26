"""An event stays within 32 KiB as the RudderStack client sends it (shared with the Node.js and Go SDKs)."""

from __future__ import annotations

import json

import pytest

from rudderstack.ai import configure, start_interaction

LIMIT = 32 * 1024
BIG_CONTEXT = {"traits": {"bio": "x" * 9000}}
ANSWERS = {"emoji": "😀" * 6000, "cjk": "漢" * 9000}


def _wire_bytes(message: dict) -> int:
    message = {k: v for k, v in message.items() if k != "_write_key"}  # the mock's own tag
    return len(json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode())


@pytest.mark.parametrize("kind", list(ANSWERS))
def test_an_answer_with_a_large_context_is_sent_within_32_kib(analytics, kind):
    configure(analytics=analytics.client, capture_content=True)
    start_interaction(user_id="u", context=BIG_CONTEXT).end(response_text=ANSWERS[kind])
    assert analytics.named("ai_response_received")
    assert all(_wire_bytes(m) <= LIMIT for m in analytics.events), [_wire_bytes(m) for m in analytics.events]


@pytest.mark.parametrize("kind", list(ANSWERS))
def test_an_answer_that_fits_is_sent_unchanged(analytics, kind):
    configure(analytics=analytics.client, capture_content=True)
    start_interaction(user_id="u").end(response_text=ANSWERS[kind])
    assert analytics.one("ai_response_received")["properties"]["response_text"] == ANSWERS[kind]


def test_an_event_keeps_its_place_when_only_an_outer_wrapper_library_is_too_large(analytics):
    start_interaction(user_id="u", context={"wrapperLibrary": {"name": "outer", "note": "x" * 40000}}).end()
    for name in ("ai_user_prompt_created", "ai_response_received"):
        wrapper = analytics.one(name)["context"]["wrapperLibrary"]
        assert wrapper["name"] == "rudderstack-ai"
        assert "wrapperLibrary" not in wrapper
