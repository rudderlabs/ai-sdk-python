r"""Built-in masking of opt-in text (prompt, response, feedback text and ``intent_summary``).

The patterns are shared with the Node.js SDK through ``spec/fixtures/redaction-v0.1.json``: no ``\b``,
``\d``, ``\w`` or flags, because ``re`` makes those Unicode-aware and JavaScript does not; boundaries
are explicit ASCII classes instead.

Not caught: names, postal addresses, free-form IDs and anything else without a fixed shape.
"""

from __future__ import annotations

import re
from collections.abc import Callable

_START = "(?<![A-Za-z0-9_-])"
# Letters a mail address may use beyond ASCII (no astral characters, so both SDKs agree on them).
_U = "\u00c0-\ud7ff"
_OCTET = "(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"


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


_Rule = tuple[re.Pattern[str], str, Callable[[str], bool] | None]

# Applied in this order; each replaces matches in the output of the previous one.
_RULES: list[_Rule] = [
    (re.compile(f"{_START}[Bb]earer[ \\t]+[A-Za-z0-9._~+/-]{{16,}}=*"), "[secret]", None),
    (re.compile(f"{_START}eyJ[A-Za-z0-9_-]+\\.eyJ[A-Za-z0-9_-]+\\.[A-Za-z0-9_-]+"), "[secret]", None),
    (re.compile(f"{_START}sk-[A-Za-z0-9_-]{{16,}}"), "[secret]", None),
    (re.compile(f"{_START}xox[abposr]-[A-Za-z0-9-]{{10,}}"), "[secret]", None),
    (re.compile(f"{_START}gh[pousr]_[A-Za-z0-9]{{20,}}"), "[secret]", None),
    (re.compile("(?<![A-Za-z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Za-z0-9])"), "[secret]", None),
    (
        re.compile(f"[A-Za-z0-9._%+{_U}-]+@[A-Za-z0-9{_U}-]+(?:\\.[A-Za-z0-9{_U}-]+)*\\.[A-Za-z{_U}]{{2,}}"),
        "[email]",
        None,
    ),
    (re.compile(f"(?<![A-Za-z0-9.])(?:{_OCTET}\\.){{3}}{_OCTET}(?![0-9]|\\.[0-9])"), "[ip]", None),
    (
        re.compile("(?<![A-Za-z0-9:.])(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?![A-Za-z0-9:])"),
        "[ip]",
        _ipv6,
    ),
    (re.compile("(?<![0-9])[0-9](?:[ -]?[0-9]){12,18}(?![0-9])"), "[card]", _luhn),
    (
        re.compile(
            "(?<![A-Za-z0-9+])(?<![0-9][ .-])"
            "(?:\\+[0-9]{1,3}(?:[ .-]?(?:\\([0-9]{1,4}\\)|[0-9]{1,4})){2,6}"
            "|(?:\\([0-9]{2,4}\\)[ .-]?|[0-9]{2,4}[ .-])[0-9]{3,4}[ .-][0-9]{3,4})"
            "(?![0-9A-Za-z]|[ .-][0-9])"
        ),
        "[phone]",
        _phone,
    ),
]


def mask_builtin(text: str) -> str:
    """Replace emails, phone numbers, payment cards, IP addresses and API keys/tokens with tokens."""
    out = text
    for pattern, token, check in _RULES:
        out = pattern.sub(lambda m, t=token, c=check: t if c is None or c(m[0]) else m[0], out)  # type: ignore[misc]
    return out


def has_sensitive(text: str) -> bool:
    """Whether any built-in pattern matches ``text``."""
    return mask_builtin(text) != text
