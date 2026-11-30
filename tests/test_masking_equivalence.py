"""Differential and starter soundness checks against main's whole-text scanner."""

from __future__ import annotations

import random
import re
from dataclasses import replace
from itertools import chain, islice
from re import _parser
from unittest.mock import Mock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import _masking_reference as reference
from rudderstack.ai import _redact as redact
from test_redaction import CASES, FULLWIDTH, INSERTED, _variants

FIXTURE_TEXTS = [case["input"] for case in CASES if "repeat" not in case]
LITERALS = [
    "-----BEGIN PRIVATE KEY-----",
    "Bearer ",
    "eyJ",
    "sk-",
    "rk_live_",
    "AIza",
    "ya29.",
    "xoxb-",
    "ghp_",
    "AKIA",
    "api_key=",
    "password:",
    "GB82",
    "123-45-6789-",
    "4111 1111 1111 1111 1",
    "+1 415 555 0100",
    "1.2.3.4",
    "::1",
    "@",
    "://",
    "user:pw@",
]
ALPHABET = [
    *"0123456789 -.:@/+()_=\"'abcdefABCDEFxyzKIAS\t\nghpskeyJ",
    "é",
    "一",
    "😀",
    *"👩‍💻",
    *FULLWIDTH.values(),
    *INSERTED,
]


def _generated():
    rng = random.Random(6931)
    pieces = FIXTURE_TEXTS + LITERALS
    for _ in range(50_000):
        yield "".join(
            rng.choice(pieces)
            if rng.random() < 0.3
            else "".join(rng.choice(ALPHABET) for _ in range(rng.randint(0, 12)))
            for _ in range(rng.randint(1, 8))
        )


def _equivalent(text: str) -> None:
    assert redact.mask_builtin(text) == reference.mask_builtin(text), ascii(text)
    assert redact._spans(text, None) == reference._spans(text, None), ascii(text)
    folded = text.translate(redact._FOLD)
    origin = lambda: redact._origin(text, folded)  # noqa: E731 - exercise lazy source mapping in both scanners
    assert redact._spans(folded, origin) == reference._spans(folded, origin), ascii(text)


def _sound(text: str, matched: set[str]) -> None:
    for view in {text, text.translate(redact._FOLD)}:
        for rule in redact.RULES:
            starter = redact._STARTS[rule.name]
            start = starter.bind() if isinstance(starter, redact._Before) else starter
            for p in range(len(view)):
                if rule.pattern.match(view, p) is not None:
                    matched.add(rule.name)
                    assert start(view, p) == p, (rule.name, p, ascii(view))


def test_fixture_variants_are_byte_identical():
    matched: set[str] = set()
    for case in CASES:
        text = case["input"] * case.get("repeat", 1)
        if "repeat" in case:
            assert redact.mask_builtin(text) == reference.mask_builtin(text)
            continue
        for variant in _variants(text):
            _equivalent(variant)
            _sound(variant, matched)


def test_seeded_corpus_is_byte_identical_and_starters_are_sound():
    matched: set[str] = set()
    for text in chain(FIXTURE_TEXTS, _generated()):
        _equivalent(text)
        _sound(text, matched)
    assert matched == {rule.name for rule in redact.RULES}


@given(
    st.lists(
        st.one_of(
            st.text(st.sampled_from(ALPHABET), max_size=30),
            st.text(st.sampled_from(ALPHABET), max_size=30),
            st.sampled_from(LITERALS + FIXTURE_TEXTS),
        ),
        max_size=10,
    ).map("".join)
)
@settings(max_examples=500, deadline=None, derandomize=True)
def test_weighted_alphabet_is_byte_identical(text):
    _equivalent(text)


def test_patterns_are_nonempty_and_match_keeps_lookbehind_context():
    for rule in redact.RULES:
        assert _parser.parse(rule.pattern.pattern).getwidth()[0] >= 1
    pattern = re.compile(r"(?<!a)b")
    assert pattern.match("ab", 1) is None
    assert pattern.match("cb", 1) is not None
    rule = next(rule for rule in redact.RULES if rule.name == "openai_anthropic_key")
    assert list(redact._matches(rule, "ask-abcdefghijklmnop")) == []
    assert [m.start() for m in redact._matches(rule, " sk-abcdefghijklmnop")] == [1]


def test_low_retry_limit_falls_back_without_changing_output(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(redact, "_failed_limit", lambda _: 1)
    rule = next(rule for rule in redact.RULES if rule.name == "openai_anthropic_key")
    pattern = Mock(wraps=rule.pattern)
    text = "sk-sk- sk-abcdefghijklmnop"
    assert [m.span() for m in redact._matches(replace(rule, pattern=pattern), text)] == [
        m.span() for m in rule.pattern.finditer(text)
    ]
    pattern.finditer.assert_called_once_with(text, 1)
    for text in chain(FIXTURE_TEXTS, islice(_generated(), 5_000)):
        _equivalent(text)


def test_rejected_anchors_count_toward_the_retry_limit(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(redact, "_failed_limit", lambda _: 3)
    rule = next(rule for rule in redact.RULES if rule.name == "email")
    pattern = Mock(wraps=rule.pattern)
    text = "@" * 100
    assert list(redact._matches(replace(rule, pattern=pattern), text)) == []
    assert pattern.match.call_count == 3
    pattern.finditer.assert_called_once_with(text, 3)


def test_short_and_long_texts_are_both_covered():
    lengths = [len(text) for text in chain(FIXTURE_TEXTS, islice(_generated(), 5_000))]
    assert min(lengths) < redact._SHORT <= max(lengths)
