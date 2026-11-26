"""An event stays within 32 KiB as the RudderStack client sends it, by Node's measure (compact UTF-8 JSON)."""

from __future__ import annotations

import json
from decimal import Decimal

import pytest

from rudderstack.ai import configure, start_interaction
from rudderstack.ai._core import _emit

LIMIT = 32 * 1024
BIG_CONTEXT = {"traits": {"bio": "x" * 9000}}
ANSWERS = {"emoji": "😀" * 6000, "cjk": "漢" * 9000}


def _wire_bytes(message: dict) -> int:
    message = {k: v for k, v in message.items() if k != "_write_key"}  # the mock's own tag
    return len(
        json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode(errors="backslashreplace")
    )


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


class LongOnceDecoded:
    """Short as ``str()``, which sizes properties before ``client_safe``; long once decoded for the client."""

    def __str__(self) -> str:
        return "short"

    def decode(self, *_: object) -> str:
        return "d" * 33_000


def test_a_value_that_grows_when_decoded_is_sized_as_sent(analytics):
    start_interaction(user_id="u").end(extra_properties={"note": LongOnceDecoded()})
    assert all(_wire_bytes(m) <= LIMIT for m in analytics.events), [_wire_bytes(m) for m in analytics.events]


def test_a_lone_surrogate_does_not_exempt_an_event_from_the_budget(analytics):
    # json.dumps keeps a lone surrogate (from surrogateescape decoding) that strict UTF-8 can't encode.
    start_interaction(user_id="u").end(extra_properties={"note": "\ud800" + "y" * 40_000})
    assert all(_wire_bytes(m) <= LIMIT for m in analytics.events), [_wire_bytes(m) for m in analytics.events]


@pytest.mark.parametrize("note", [b"\x00" * 5500, {b"\x00" * 5500}], ids=["bytes", "set of bytes"])
def test_control_bytes_are_sized_as_the_client_sends_them(analytics, note):
    # str(b"\x00") is 4 characters; the client sends the decoded "\u0000", 6.
    start_interaction(user_id="u").end(extra_properties={"note": note})
    assert all(_wire_bytes(m) <= LIMIT for m in analytics.events), [_wire_bytes(m) for m in analytics.events]


def test_decimals_are_sized_as_the_floats_the_client_sends(analytics):
    # str(Decimal("1E+15")) is 5 characters; the client sends 1000000000000000.0, 18.
    start_interaction(user_id="u").end(extra_properties={"note": [Decimal("1E+15")] * 3000})
    assert all(_wire_bytes(m) <= LIMIT for m in analytics.events), [_wire_bytes(m) for m in analytics.events]


def test_a_lone_surrogate_in_input_messages_is_trimmed_not_sent_oversized(analytics):
    text = "y" * 25_000 + "\ud800"  # trimming starts at the end, so it meets the surrogate first
    _emit(
        analytics.client,
        "size_probe",
        "u",
        None,
        {"input_messages": [{"role": "user", "parts": [{"type": "text", "content": text}]}]},
        integration=None,
        context={"traits": {"bio": "x" * 10_000}},
    )
    assert analytics.named("size_probe")
    assert all(_wire_bytes(m) <= LIMIT for m in analytics.events), [_wire_bytes(m) for m in analytics.events]


def test_an_outer_wrapper_library_too_large_is_left_out_and_the_event_kept(analytics):
    start_interaction(user_id="u", context={"wrapperLibrary": {"name": "outer", "note": "x" * 40000}}).end()
    for name in ("ai_user_prompt_created", "ai_response_received"):
        wrapper = analytics.one(name)["context"]["wrapperLibrary"]
        assert wrapper["name"] == "rudderstack-ai"
        assert "wrapperLibrary" not in wrapper
