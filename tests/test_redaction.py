"""PII masking of opt-in text fields: built-in patterns, the ``redact`` hook and the shared fixture."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest

import rudderstack.ai
from rudderstack.ai import ai_interaction, start_interaction, track_action
from rudderstack.ai._core import redact_text
from rudderstack.ai._redact import (
    _FOLD,
    _FOLD_CACHE_MAX,
    FORMAT_CHARACTERS,
    RULES,
    _engine,
    _spans,
    _union,
    has_sensitive,
    mask_builtin,
)

FIXTURE = json.loads(
    (pathlib.Path(__file__).resolve().parents[1] / "spec" / "fixtures" / "redaction-v0.1.json").read_text()
)
CASES: list[dict[str, Any]] = FIXTURE["cases"]


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_shared_fixture(case):
    repeat = case.get("repeat", 1)
    expected = None if case["expected"] is None else case["expected"] * repeat
    assert mask_builtin(case["input"] * repeat) == expected


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_public_mask_text_shared_fixture(case):
    repeat = case.get("repeat", 1)
    expected = None if case["expected"] is None else case["expected"] * repeat
    assert rudderstack.ai.mask_text(case["input"] * repeat) == expected


@pytest.mark.parametrize("redaction_off", [True, False], ids=["redaction-off", "hook-set"])
def test_public_mask_text_ignores_settings_and_hooks(redaction_off):
    seen: list[str] = []

    def hook(text: str) -> str:
        seen.append(text)
        return "hook output"

    rudderstack.ai.configure(redact=False if redaction_off else hook)
    assert rudderstack.ai.mask_text("Ana: ana@example.com") == "Ana: [email]"
    assert seen == []


def test_public_mask_text_limit_counts_code_points():
    email = " ana@example.com"
    text = "😀" * (32_000 - len(email)) + email
    assert len(text) == 32_000
    assert rudderstack.ai.mask_text(text) == "😀" * (32_000 - len(email)) + " [email]"
    assert rudderstack.ai.mask_text(text + "😀") is None


def test_lone_surrogate_stays_inside_a_secret_value():
    assert rudderstack.ai.mask_text("token=abcd\ud800efgh pwd=ab\udc00cd") == "token=[secret] pwd=[secret]"


def test_rules_are_the_shared_pattern_sources():
    """Both SDKs compile the same strings, in the same order, with the same tokens and checks."""
    ours = [
        {"name": r.name, "pattern": r.pattern.pattern, "token": r.token}
        | ({"check": r.check} if r.check else {})
        | ({"keep_group": 1} if r.keep_group else {})
        for r in RULES
    ]
    assert ours == FIXTURE["rules"]


def test_format_characters_are_the_shared_list():
    assert list(FORMAT_CHARACTERS) == FIXTURE["format_characters"]


FULLWIDTH = {chr(c): chr(c + 0xFEE0) for c in range(0x21, 0x7F)} | {" ": "\u3000"}
INSERTED = ["\u200b", "\u00ad", "\ufeff", "\U000e0020"]


def _variants(text: str):
    """The text, then with a format character inserted at each position or one character written fullwidth."""
    yield text
    for i in range(len(text) + 1):
        for ch in INSERTED:
            yield text[:i] + ch + text[i:]
        if i < len(text) and text[i] in FULLWIDTH:
            yield text[:i] + FULLWIDTH[text[i]] + text[i + 1 :]


def _apply(text: str, spans: list[tuple[int, int, str]]) -> str:
    out, pos = [], 0
    for s, e, token in spans:
        out += (text[pos:s], token)
        pos = e
    return "".join(out) + text[pos:]


def test_masking_never_unmasks_what_the_string_engine_masks():
    """Own-view spans reproduce the string engine, and the merged result covers every one of them."""
    checked = 0
    for case in CASES:
        if "repeat" in case:
            continue
        for variant in _variants(case["input"]):
            checked += 1
            own = _spans(variant, None)
            assert _apply(variant, own) == _engine(variant), ascii(variant)
            merged = _union(variant) or own
            covered = {p for s, e, _ in merged for p in range(s, e)}
            assert {p for s, e, _ in own for p in range(s, e)} <= covered, ascii(variant)
    assert checked > 20_000


def test_masking_is_linear_on_adversarial_input():
    import time

    started = time.monotonic()
    mask_builtin("a." * 15_000 + "@" + "-" * 15_000)
    mask_builtin("-----BEGIN PRIVATE KEY-----" * 1_100)
    mask_builtin("-" * 31_000)
    mask_builtin("1234567890" * 3_100)
    mask_builtin("sk-" * 10_000)
    mask_builtin(("a" * 1_000 + "@") * 30)
    mask_builtin(("a" * 1_000 + "://") * 30)
    mask_builtin('{"api_key":"x", "password":"y", "field":0}=' * 700)
    assert time.monotonic() - started < 1


def test_the_size_cap_withholds_masked_fields_only(analytics):
    big = "a" * 32_001
    rudderstack.ai.configure(capture_content=True)
    interaction = start_interaction(prompt_text=big)
    interaction.end(response_text="ok")
    assert "prompt_text" not in analytics.one("ai_user_prompt_created")["properties"]
    rudderstack.ai.configure(redact=False)
    assert redact_text(big) == big  # unmasked text has no cap (the event size budget still applies)


def test_has_sensitive():
    assert has_sensitive("mail me at ana@example.com")
    assert not has_sensitive("order 1234 shipped")


PROMPT = "I'm ana@example.com, card 4111 1111 1111 1111"
MASKED = "I'm [email], card [card]"


def test_on_by_default_for_every_text_field(analytics):
    rudderstack.ai.configure(capture_content=True)
    with ai_interaction(prompt_text=PROMPT) as interaction:
        interaction.end(response_text="Reach me at +1 415 555 0100")
        track_action(
            "feedback_given",
            interaction_id=interaction.id,
            conversation_id=interaction.conversation_id,
            action_details={"feedback_type": "text", "feedback_text": "key sk-abcdefghijklmnop1234"},
        )
    assert analytics.one("ai_user_prompt_created")["properties"]["prompt_text"] == MASKED
    assert analytics.one("ai_response_received")["properties"]["response_text"] == "Reach me at [phone]"
    details = analytics.one("ai_user_action")["properties"]["action_details"]
    assert details["feedback_text"] == "key [secret]"


def test_hook_runs_after_the_builtins(analytics):
    seen: list[str] = []

    def redact(text: str) -> str:
        seen.append(text)
        return text.replace("Ana", "[name]")

    rudderstack.ai.configure(capture_content=True, redact=redact)
    interaction = start_interaction(prompt_text="Ana here: ana@example.com")
    interaction.end(response_text="Hi Ana")
    assert seen == ["Ana here: [email]", "Hi Ana"]
    assert analytics.one("ai_user_prompt_created")["properties"]["prompt_text"] == "[name] here: [email]"
    assert analytics.one("ai_response_received")["properties"]["response_text"] == "Hi [name]"


def test_a_failing_hook_drops_the_field(analytics):
    def redact(text: str) -> str:
        raise RuntimeError("ner down")

    rudderstack.ai.configure(capture_content=True, redact=redact)
    interaction = start_interaction(prompt_text=PROMPT)
    interaction.end(response_text="ok")
    assert "prompt_text" not in analytics.one("ai_user_prompt_created")["properties"]
    assert "response_text" not in analytics.one("ai_response_received")["properties"]


def test_a_hook_returning_a_non_string_drops_the_field(analytics):
    rudderstack.ai.configure(capture_content=True, redact=lambda text: None)
    interaction = start_interaction(prompt_text=PROMPT)
    interaction.end()
    assert "prompt_text" not in analytics.one("ai_user_prompt_created")["properties"]


def test_false_opts_out(analytics):
    rudderstack.ai.configure(capture_content=True, redact=False)
    interaction = start_interaction(prompt_text=PROMPT)
    interaction.end()
    assert analytics.one("ai_user_prompt_created")["properties"]["prompt_text"] == PROMPT


def test_none_restores_the_builtins(analytics):
    rudderstack.ai.configure(capture_content=True, redact=False)
    rudderstack.ai.configure(redact=None)
    interaction = start_interaction(prompt_text=PROMPT)
    interaction.end()
    assert analytics.one("ai_user_prompt_created")["properties"]["prompt_text"] == MASKED


def test_nothing_is_sent_without_content_capture(analytics):
    interaction = start_interaction(prompt_text=PROMPT)
    interaction.end(response_text="x")
    assert "prompt_text" not in analytics.one("ai_user_prompt_created")["properties"]


def test_invalid_redact_is_rejected():
    with pytest.raises(TypeError):
        rudderstack.ai.configure(redact="yes")  # type: ignore[arg-type]


def test_fold_cache_stays_bounded():
    # Many distinct non-ASCII code points, each followed by a format character so the folded view is built.
    text = "".join(chr(cp) + "\u200b" for cp in range(0x4E00, 0x4E00 + _FOLD_CACHE_MAX + 500))
    for start in range(0, len(text), 30_000):
        mask_builtin(text[start : start + 30_000])
    assert len(_FOLD) <= _FOLD_CACHE_MAX
    assert mask_builtin("\u9fa5\u200b4111 1111 1111 1111") == "\u9fa5\u200b[card]"
