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


def _letter_only_iban() -> str:
    # An all-letter BBAN leaves exactly the two check digits for the IBAN gate to count.
    country, bban = "GB", "ABCDEFGHIJKLMNOPQR"
    rearranged = bban + country + "00"
    remainder = int("".join(str(int(ch, 36)) for ch in rearranged)) % 97
    return f"{country}{98 - remainder:02d}{bban}"


# Build PEM headers in pieces so secret scanners do not flag these synthetic fixtures.
POSITIVE_EXAMPLES = [
    ("pem_private_key-spaced", "-----BEGIN" + " PRIVATE KEY-----abcd-----END PRIVATE KEY-----"),
    ("pem_private_key-rsa", "-----BEGIN" + " RSA PRIVATE KEY-----abcd-----END RSA PRIVATE KEY-----"),
    ("pem_private_key-unspaced", "-----BEGIN" + "PRIVATE KEY-----abcd-----ENDPRIVATE KEY-----"),
    ("bearer-lower", "bearer abcdefghijklmnop"),
    ("bearer-upper", "Bearer abcdefghijklmnop"),
    ("bearer-tab", "Bearer\tabcdefghijklmnop"),
    ("jwt", "eyJabc.eyJdef.abcdefgh"),
    ("openai_anthropic_key", "sk-abcdefghijklmnop"),
    *[
        (f"stripe_key-{kind}-{mode}", f"{kind}_{mode}_abcdefghij")
        for kind in ("sk", "rk")
        for mode in ("live", "test")
    ],
    ("google_api_key", "AIza" + "a" * 35),
    ("google_oauth_token", "ya29." + "a" * 20),
    *[(f"slack_token-{prefix}", f"xox{prefix}-abcdefghij") for prefix in "abposr"],
    *[(f"github_token-{prefix}", f"gh{prefix}_" + "a" * 20) for prefix in "pousr"],
    *[(f"aws_access_key-{prefix}", prefix + "A" * 16) for prefix in ("AKIA", "ASIA")],
    ("groq_api_key", "gsk_" + "a" * 52),
    ("xai_api_key", "xai-" + "a" * 80),
    ("huggingface_token", "hf_" + "a" * 34),
    ("key_after_underscore", "_hf_" + "a" * 34),
    ("url_password", "https://user:abcdef@host.invalid"),
    ("email-ascii", "ana@example.com"),
    ("email-unicode", "\u00c0na@example.com"),
    ("ipv4-minimum", "1.2.3.4"),
    ("ipv6-full", "2001:0db8:85a3:0000:0000:8a2e:0370:7334"),
    ("ipv6-full-letters", "abcd:abcd:abcd:abcd:abcd:abcd:abcd:abcd"),
    ("ipv6-loopback", "::1"),
    ("ipv6-link-local", "fe80::1"),
    ("iban-minimum", _letter_only_iban()),
    ("iban-spaced", "GB82 WEST 1234 5698 7654 32"),
    ("us_ssn", "123-45-6789"),
    ("us_ssn_trailing_hyphen", "123-45-6789-"),
    ("card-minimum", "4222222222222"),
    ("card-spaced", "4111 1111 1111 1111"),
    ("card-hyphenated", "4111-1111-1111-1111"),
    # The entire number fails Luhn, leaving these exclusively to card_trailing_group.
    ("card_trailing_group-minimum", "4222222222222 1"),
    ("card_trailing_group-two-digits", "4222222222222-12"),
    ("phone-plus-minimum", "+123 456 789"),
    ("phone-plus-parenthesized", "+12 (345) 6789"),
    ("phone-plus-hyphenated", "+12-345-6789"),
    ("phone-parenthesized", "(415) 555-0100"),
    ("phone-separated", "415-555-0100"),
    ("phone-four-six", "1234 567890"),
    ("phone-five-five", "12345-67890"),
    ("phone-five-six", "12345 678901"),
    ("phone-twelve-digits", "(1234) 5678-9012"),
    ("phone-parenthesized-hyphen", "(415)-555-0100"),
    ("phone-dotted", "123.1234.1234"),
    ("phone-dot-then-hyphen", "12.1234-1234"),
    ("phone-five-six-dotted", "11234.123456"),
    ("phone-plus-dotted-parenthesized", "+12.(1234).12345"),
    ("email-local-lowest", "\u00c0@x.co"),
    ("email-local-highest", "\ud7ff@x.co"),
]
KEYWORDS = [
    "apikey",
    "api_key",
    "api-key",
    "accesstoken",
    "access_token",
    "access-token",
    "authtoken",
    "auth_token",
    "auth-token",
    "clientsecret",
    "client_secret",
    "client-secret",
    "secretkey",
    "secret_key",
    "secret-key",
    "token",
    "password",
    "passwd",
    "pwd",
]
for keyword in KEYWORDS:
    mixed = "".join(ch.upper() if i % 2 == 0 else ch for i, ch in enumerate(keyword))
    for case, key in enumerate((mixed, mixed.swapcase())):
        for form, template in enumerate(("{}=abcdef", "{} : abcdef", '"{}" = "abcdef"', "'{}' : 'abcdef'")):
            POSITIVE_EXAMPLES.append((f"key_value_secret-{keyword}-{case}-{form}", template.format(key)))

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
    "gsk_",
    "xai-",
    "hf_",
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
] + [text for _, text in POSITIVE_EXAMPLES]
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
    for _ in range(30_000):
        yield "".join(
            rng.choice(pieces)
            if rng.random() < 0.3
            else "".join(rng.choice(ALPHABET) for _ in range(rng.randint(0, 12)))
            for _ in range(rng.randint(4, 12))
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


@pytest.mark.parametrize(
    "example", [text for _, text in POSITIVE_EXAMPLES], ids=[name for name, _ in POSITIVE_EXAMPLES]
)
@pytest.mark.parametrize("position", ["prefix", "suffix", "middle"])
def test_positive_examples_are_masked_on_starter_path(example: str, position: str):
    # No digits or anchors in the padding: total digit counts sit exactly at the rule's minimum.
    filler = " neutral filler " * (redact._SHORT // 16 + 1)
    text = {"prefix": example + filler, "suffix": filler + example, "middle": filler + example + filler}[
        position
    ]
    assert len(text) >= redact._SHORT
    expected = reference.mask_builtin(text)
    assert expected != text, ascii(text)
    assert redact.mask_builtin(text) == expected, ascii(text)
    _equivalent(text)
    _sound(text, set())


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
    generated_lengths = [len(text) for text in _generated()]
    lengths = [*map(len, FIXTURE_TEXTS), *generated_lengths]
    assert min(lengths) < redact._SHORT <= max(lengths)
    assert len(generated_lengths) >= 30_000
    assert sum(length >= redact._SHORT for length in generated_lengths) >= len(generated_lengths) // 2
