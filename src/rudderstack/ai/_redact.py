r"""Built-in masking of opt-in text (prompt, response, feedback text, ``intent_summary``) and span content.

The rules are shared with the Node.js SDK through ``spec/fixtures/redaction-v0.1.json``, which lists the exact
pattern sources both SDKs compile: no ``\b``, ``\d``, ``\w`` or flags, because ``re`` makes those
Unicode-aware and JavaScript does not; boundaries are explicit ASCII classes instead. Every pattern is
linear-time (no nested quantifiers that can backtrack over the same text).

Not caught: names, postal addresses, free-form IDs and anything else without a fixed shape.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

MAX_CHARS = 32_000
"""Longer text is not masked (scanning it would cost too much): the field is withheld instead."""

TOKENS = {
    "email": "[email]",
    "phone": "[phone]",
    "card": "[card]",
    "ip": "[ip]",
    "secret": "[secret]",
    "ssn": "[ssn]",
    "iban": "[iban]",
}


def _digits(s: str) -> str:
    return re.sub("[^0-9]", "", s)


def _luhn(match: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(_digits(match))):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _ipv6(match: str) -> bool:
    """Exactly 8 groups, or fewer with a single ``::``."""
    if not re.search("[0-9A-Fa-f]", match):
        return False
    halves = match.split("::")
    if len(halves) > 2:
        return False
    parts = [p for half in halves if half != "" for p in half.split(":")]
    if any(p == "" for p in parts):
        return False
    return len(parts) <= 7 if len(halves) == 2 else len(parts) == 8


def _phone(match: str) -> bool:
    n = len(_digits(match))
    return 9 <= n <= 15 if match.startswith("+") else 10 <= n <= 12


def _ssn(match: str) -> bool:
    """A US SSN can't have area 000, 666 or 900-999, group 00 or serial 0000."""
    area, group, serial = match.split("-")
    return area not in ("000", "666") and area[0] != "9" and group != "00" and serial != "0000"


def _iban(match: str) -> bool:
    """15-34 alphanumerics and ISO 7064 mod-97 == 1."""
    compact = match.replace(" ", "")
    if not 15 <= len(compact) <= 34:
        return False
    rearranged = compact[4:] + compact[:4]
    return int("".join(str(int(ch, 36)) for ch in rearranged)) % 97 == 1


_CHECKS: dict[str, Callable[[str], bool]] = {
    "luhn": _luhn,
    "ipv6": _ipv6,
    "phone": _phone,
    "ssn": _ssn,
    "iban": _iban,
}


@dataclass(frozen=True)
class Rule:
    """One masking rule: a match becomes ``TOKENS[token]`` (after group 1 with ``keep_group``)."""

    name: str
    pattern: re.Pattern[str]
    token: str
    check: str | None = None
    keep_group: bool = False


def _rule(name: str, pattern: str, token: str, *, check: str | None = None, keep_group: bool = False) -> Rule:
    return Rule(name, re.compile(pattern), token, check, keep_group)


# Applied in this order; each replaces matches in the output of the previous one.
RULES: tuple[Rule, ...] = (
    # The body stops at the next `-----`, so an unterminated key is masked to there and never rescanned.
    _rule(
        "pem_private_key",
        r"-----BEGIN[A-Z0-9 ]*PRIVATE KEY-----(?:[^-]|-(?!----))*(?:-----END[A-Z0-9 ]*PRIVATE KEY-----)?",
        "secret",
    ),
    _rule("bearer", r"(?<![A-Za-z0-9_-])[Bb]earer[ \t]+[A-Za-z0-9._~+/-]{16,}=*", "secret"),
    _rule("jwt", r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+", "secret"),
    _rule("openai_anthropic_key", r"(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{16,}", "secret"),
    _rule("stripe_key", r"(?<![A-Za-z0-9_-])(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{10,}", "secret"),
    _rule("google_api_key", r"(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_-]{35}(?![0-9A-Za-z_-])", "secret"),
    _rule("google_oauth_token", r"(?<![A-Za-z0-9_-])ya29\.[0-9A-Za-z_-]{20,}", "secret"),
    _rule("slack_token", r"(?<![A-Za-z0-9_-])xox[abposr]-[A-Za-z0-9-]{10,}", "secret"),
    _rule("github_token", r"(?<![A-Za-z0-9_-])gh[pousr]_[A-Za-z0-9]{20,}", "secret"),
    _rule("aws_access_key", r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Za-z0-9])", "secret"),
    _rule(
        "url_password",
        r"((?<![A-Za-z0-9+.-])[A-Za-z][A-Za-z0-9+.-]*://[^ \t\r\n:/@]*:)[^ \t\r\n/@]+(?=@)",
        "secret",
        keep_group=True,
    ),
    _rule(
        "key_value_secret",
        "((?<![A-Za-z0-9_-])(?:[Aa][Pp][Ii][_-]?[Kk][Ee][Yy]|[Aa][Cc][Cc][Ee][Ss][Ss][_-]?[Tt][Oo][Kk][Ee][Nn]|[Aa][Uu][Tt][Hh][_-]?[Tt][Oo][Kk][Ee][Nn]|[Cc][Ll][Ii][Ee][Nn][Tt][_-]?[Ss][Ee][Cc][Rr][Ee][Tt]|[Ss][Ee][Cc][Rr][Ee][Tt][_-]?[Kk][Ee][Yy]|[Tt][Oo][Kk][Ee][Nn]|[Pp][Aa][Ss][Ss][Ww][Oo][Rr][Dd]|[Pp][Aa][Ss][Ss][Ww][Dd]|[Pp][Ww][Dd])[\"']?[ \\t]*[:=][ \\t]*[\"']?)[^ \\t\\r\\n\"'&,;]{4,}",  # noqa: E501 - the shared source, verbatim
        "secret",
        keep_group=True,
    ),
    _rule(
        "email",
        r"(?<![A-Za-z0-9._%+\u00C0-\uD7FF-])[A-Za-z0-9._%+\u00C0-\uD7FF-]+@[A-Za-z0-9\u00C0-\uD7FF-]+(?:\.[A-Za-z0-9\u00C0-\uD7FF-]+)*\.[A-Za-z\u00C0-\uD7FF]{2,}",
        "email",
    ),
    _rule(
        "ipv4",
        r"(?<![A-Za-z0-9.])(?:(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\.){3}(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])(?![0-9]|\.[0-9])",
        "ip",
    ),
    _rule(
        "ipv6",
        r"(?<![A-Za-z0-9:.])(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?![A-Za-z0-9:])",
        "ip",
        check="ipv6",
    ),
    _rule(
        "iban",
        r"(?<![A-Za-z0-9])[A-Z]{2}[0-9]{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?(?![A-Za-z0-9])",
        "iban",
        check="iban",
    ),
    _rule("us_ssn", r"(?<![0-9-])[0-9]{3}-[0-9]{2}-[0-9]{4}(?![0-9-])", "ssn", check="ssn"),
    _rule("card", r"(?<![0-9])[0-9](?:[ -]?[0-9]){12,18}(?![0-9])", "card", check="luhn"),
    _rule(
        "phone",
        r"(?<![A-Za-z0-9+])(?<![0-9][ .-])(?:\+[0-9]{1,3}(?:[ .-]?(?:\([0-9]{1,4}\)|[0-9]{1,4})){2,6}|(?:\([0-9]{2,4}\)[ .-]?|[0-9]{2,4}[ .-])[0-9]{3,4}[ .-][0-9]{3,4}|[0-9]{4,5}[ .-][0-9]{5,6})(?![0-9A-Za-z]|[ .-][0-9])",  # noqa: E501 - the shared source, verbatim
        "phone",
        check="phone",
    ),
)


def _replace(rule: Rule) -> Callable[[re.Match[str]], str]:
    check = _CHECKS[rule.check] if rule.check else None
    token = TOKENS[rule.token]

    def replace(match: re.Match[str]) -> str:
        kept = match[1] if rule.keep_group else ""
        value = match[0][len(kept) :]
        return match[0] if check is not None and not check(value) else kept + token

    return replace


_REPLACERS = [(rule.pattern, _replace(rule)) for rule in RULES]


def mask_builtin(text: str) -> str | None:
    """Replace emails, phone numbers, cards, IPs, SSNs, IBANs and keys or tokens with tokens.

    ``None`` when the text is longer than :data:`MAX_CHARS` code points: the field is withheld.
    """
    if len(text) > MAX_CHARS:
        return None
    for pattern, replace in _REPLACERS:
        text = pattern.sub(replace, text)
    return text


def has_sensitive(text: str) -> bool:
    """Whether any built-in pattern matches ``text`` (or it is too long to check)."""
    return mask_builtin(text) != text


def _mask_tree(value: object, mask: Callable[[str], str | None]) -> object:
    """Every nested string through ``mask``; a withheld string (``None``) drops the whole value."""
    if isinstance(value, str):
        return mask(value)
    if isinstance(value, list | tuple):
        items: list[object] = []
        for item in value:
            masked = _mask_tree(item, mask)
            if masked is None and item is not None:
                return None
            items.append(masked)
        return items
    if isinstance(value, dict):
        entries: dict[object, object] = {}
        for key, item in value.items():
            masked = _mask_tree(item, mask)
            if masked is None and item is not None:
                return None
            entries[key] = masked
        return entries
    return value


def mask_value(value: object, mask: Callable[[str], str | None]) -> object:
    """Mask a portable, binary-free tree, without following self references."""
    from ._call_content import byte_free as strip_binary

    return _mask_tree(strip_binary(value), mask)
