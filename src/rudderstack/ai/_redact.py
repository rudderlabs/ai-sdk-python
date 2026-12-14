r"""Built-in masking of opt-in text (prompt, response, feedback text, ``intent_summary``) and span content.

The rules are shared with the Node.js SDK through ``spec/fixtures/redaction-v0.1.json``, which lists the exact
pattern sources both SDKs compile: no ``\b``, ``\d``, ``\w`` or flags, because ``re`` makes those
Unicode-aware and JavaScript does not; boundaries are explicit ASCII classes instead. Every pattern is
linear-time (no nested quantifiers that can backtrack over the same text). Starters skip directly to
possible match positions; bounded retries fall back to a whole-text scan, keeping near misses linear.

The rules also run over a folded view of the text (format characters dropped, every other code point replaced
by its own NFKC form), and the output masks the union of both views' replacements, so a value split by a
zero-width space or written in fullwidth forms is masked while text that is not masked is sent as written.

Not caught: names, postal addresses, free-form IDs and anything else without a fixed shape.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import accumulate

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


def _card_trailing_group(match: str) -> bool:
    """Ends in a space or hyphen and 1-2 digits, and what precedes that is a Luhn-valid 13+ digit number."""
    m = re.search("[ -][0-9]{1,2}$", match)
    if m is None:
        return False
    head = match[: m.start()]
    return len(_digits(head)) >= 13 and _luhn(head)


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
    "card_trailing_group": _card_trailing_group,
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
        "((?<![A-Za-z0-9_-])(?:[Aa][Pp][Ii][_-]?[Kk][Ee][Yy]|[Aa][Cc][Cc][Ee][Ss][Ss][_-]?[Tt][Oo][Kk][Ee][Nn]|[Aa][Uu][Tt][Hh][_-]?[Tt][Oo][Kk][Ee][Nn]|[Cc][Ll][Ii][Ee][Nn][Tt][_-]?[Ss][Ee][Cc][Rr][Ee][Tt]|[Ss][Ee][Cc][Rr][Ee][Tt][_-]?[Kk][Ee][Yy]|[Tt][Oo][Kk][Ee][Nn]|[Pp][Aa][Ss][Ss][Ww][Oo][Rr][Dd]|[Pp][Aa][Ss][Ss][Ww][Dd]|[Pp][Ww][Dd])[\"']?[ \\t]*[:=][ \\t]*[\"']?)(?:[\\uD800-\\uDBFF][\\uDC00-\\uDFFF]|[\\uD800-\\uDBFF](?![\\uDC00-\\uDFFF])|(?<![\\uD800-\\uDBFF])[\\uDC00-\\uDFFF]|[^ \\t\\r\\n\"'&,;\\uD800-\\uDFFF]){4,}",  # noqa: E501 - the shared source, verbatim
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
    # Runs after phone and card, so it only takes an SSN with a lone trailing hyphen they did not take.
    _rule(
        "us_ssn_trailing_hyphen", r"(?<![0-9-])[0-9]{3}-[0-9]{2}-[0-9]{4}(?=-(?![0-9]))", "ssn", check="ssn"
    ),
    # Last, so a phone number keeps `[phone]`; takes a card whose last group is one or two digits.
    _rule(
        "card_trailing_group",
        r"(?<![0-9])[0-9](?:[ -]?[0-9]){12,18}(?![0-9])",
        "card",
        check="card_trailing_group",
    ),
    # AI provider keys added after the rules above, so nothing those rules mask changes.
    _rule("groq_api_key", r"(?<![A-Za-z0-9_-])gsk_[A-Za-z0-9]{52,}", "secret"),
    _rule("xai_api_key", r"(?<![A-Za-z0-9_-])xai-[A-Za-z0-9_]{80,}", "secret"),
    _rule("huggingface_token", r"(?<![A-Za-z0-9_-])hf_[A-Za-z0-9]{34,}", "secret"),
    # The key rules above, after one `_` that follows none of [A-Za-z0-9_-] (a key in Markdown emphasis).
    # Last, so nothing the rules above mask changes.
    _rule(
        "key_after_underscore",
        r"(?<=_)(?<![A-Za-z0-9_-]_)(?:[Bb]earer[ \t]+[A-Za-z0-9._~+/-]{16,}=*|eyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+|sk-[A-Za-z0-9_-]{16,}|(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{10,}|AIza[0-9A-Za-z_-]{35}(?![0-9A-Za-z-]|_[0-9A-Za-z_-])|ya29\.[0-9A-Za-z_-]{20,}|xox[abposr]-[A-Za-z0-9-]{10,}|gh[pousr]_[A-Za-z0-9]{20,}|gsk_[A-Za-z0-9]{52,}|xai-[A-Za-z0-9_]{80,}|hf_[A-Za-z0-9]{34,})",  # noqa: E501 - the shared source, verbatim
        "secret",
    ),
)


# Unicode 17.0 category Cf, as the fixture's `format_characters`: code points or `first-last` ranges.
FORMAT_CHARACTERS = (
    "00AD",
    "0600-0605",
    "061C",
    "06DD",
    "070F",
    "0890-0891",
    "08E2",
    "180E",
    "200B-200F",
    "202A-202E",
    "2060-2064",
    "2066-206F",
    "FEFF",
    "FFF9-FFFB",
    "110BD",
    "110CD",
    "13430-1343F",
    "1BCA0-1BCA3",
    "1D173-1D17A",
    "E0001",
    "E0020-E007F",
)


def _format_ranges() -> list[tuple[int, int]]:
    out = []
    for item in FORMAT_CHARACTERS:
        first, _, last = item.partition("-")
        out.append((int(first, 16), int(last or first, 16)))
    return out


_FORMAT_RANGES = _format_ranges()
_FORMAT_RE = re.compile("[" + "".join(f"{chr(a)}-{chr(b)}" for a, b in _FORMAT_RANGES) + "]")


_FOLD_CACHE_MAX = 8192
"""Code points the fold table remembers; later ones are recomputed on each lookup, so memory stays bounded."""


class _Fold(dict[int, str]):
    """`str.translate` table: format characters vanish, every other code point becomes its own NFKC form."""

    def __missing__(self, cp: int) -> str:
        out = "" if _FORMAT_RE.match(chr(cp)) else unicodedata.normalize("NFKC", chr(cp))
        if len(self) < _FOLD_CACHE_MAX:
            self[cp] = out
        return out


_FOLD = _Fold()


def _replace(rule: Rule) -> Callable[[re.Match[str]], str]:
    check = _CHECKS[rule.check] if rule.check else None
    token = TOKENS[rule.token]

    def replace(match: re.Match[str]) -> str:
        kept = match[1] if rule.keep_group else ""
        value = match[0][len(kept) :]
        return match[0] if check is not None and not check(value) else kept + token

    return replace


class _Lit:
    """Every rule match contains the literal at this offset, so its occurrences cover all starts."""

    def __init__(self, literal: str, offset: int = 0) -> None:
        self.literal, self.offset = literal, offset

    def __call__(self, text: str, pos: int) -> int:
        found = text.find(self.literal, pos + self.offset)
        return found - self.offset if found >= 0 else -1


class _Fwd:
    """The finder accepts a prefix of every rule match at the offset, so no start is skipped."""

    def __init__(self, source: str, offset: int = 0) -> None:
        self.search, self.offset = re.compile(source).search, offset

    def __call__(self, text: str, pos: int) -> int:
        match = self.search(text, pos + self.offset)
        return match.start() - self.offset if match else -1


class _Before:
    """Every match starts with this run before an anchor; its lookbehind forbids starts inside the run."""

    def __init__(self, anchor: str, run: str, hi: int | None = None) -> None:
        self.anchor = re.compile(anchor).search
        self.run = re.compile(f"{run}*" if hi is None else f"{run}{{0,{hi + 1}}}").match

    def bind(self) -> Callable[[str, int], int]:
        """Give one scan a lazy reversed view, without retaining input on the shared starter."""
        reversed_text: str | None = None

        def start(text: str, pos: int) -> int:
            nonlocal reversed_text
            q, n = pos, len(text)
            while (anchor := self.anchor(text, q)) is not None:
                a = anchor.start()
                if reversed_text is None:
                    reversed_text = text[::-1]
                # Reading at most to pos - 1 rejects runs starting earlier and keeps repeated anchors linear.
                run = self.run(reversed_text, n - a, n - max(pos - 1, 0))
                assert run is not None
                k = run.end() - (n - a)
                s = a - k
                # Any run length is returned: the pattern rejects a bad one and the retry limit counts it.
                if s >= pos:
                    return s
                q = a + 1
            return -1

        return start


_STARTS: dict[str, _Lit | _Fwd | _Before] = {
    "pem_private_key": _Lit("-----BEGIN"),
    "bearer": _Lit("earer", 1),
    "jwt": _Lit("eyJ"),
    "openai_anthropic_key": _Lit("sk-"),
    "stripe_key": _Lit("k_", 1),
    "google_api_key": _Lit("AIza"),
    "google_oauth_token": _Lit("ya29."),
    "slack_token": _Lit("xox"),
    "github_token": _Fwd(r"gh[pousr]_"),
    "aws_access_key": _Lit("IA", 2),
    "url_password": _Before("://", "[A-Za-z0-9+.-]"),
    "key_value_secret": _Fwd(
        r"[ACPSTacpst](?<![A-Za-z0-9_-][ACPSTacpst])"
        r"(?:[Pp][Ii]|[Cc][Cc]|[Uu][Tt]|[Ll][Ii]|[Ee][Cc]|[Oo][Kk]|[Aa][Ss]|[Ww][Dd])"
    ),
    "email": _Before("@", r"[A-Za-z0-9._%+\u00C0-\uD7FF-]"),
    "ipv4": _Fwd(r"[0-9](?<![A-Za-z0-9.][0-9])[0-9]{0,2}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]"),
    "ipv6": _Before(":[0-9A-Fa-f]{0,4}:", "[0-9A-Fa-f]", 4),
    "iban": _Fwd(r"[0-9](?<=(?<![A-Za-z0-9])[A-Z]{2}[0-9])[0-9]", 2),
    "us_ssn": _Fwd(r"[0-9](?<![0-9-][0-9])[0-9]{2}-[0-9]{2}-[0-9]{4}"),
    "card": _Fwd(r"[0-9](?<![0-9][0-9])(?:[ -]?[0-9]){12}"),
    "phone": _Fwd(
        r"[0-9+(](?<![A-Za-z0-9+][0-9+(])(?<![0-9][ .-][0-9+(])"
        r"(?:(?<=\+)[0-9]{1,3}(?:[ .-]?(?:\([0-9]{1,4}\)|[0-9]{1,4})){2}"
        r"|(?<=\()[0-9]{2,4}\)[ .-]?[0-9]{3,4}[ .-][0-9]{3,4}"
        r"|(?<=[0-9])(?:[0-9]{1,3}[ .-][0-9]{3,4}[ .-][0-9]{3,4}|[0-9]{3,4}[ .-][0-9]{5,6}))"
    ),
    "us_ssn_trailing_hyphen": _Fwd(r"[0-9](?<![0-9-][0-9])[0-9]{2}-[0-9]{2}-[0-9]{4}-"),
    "card_trailing_group": _Fwd(r"[0-9](?<![0-9][0-9])(?:[ -]?[0-9]){12}"),
    "groq_api_key": _Lit("gsk_"),
    "xai_api_key": _Lit("xai-"),
    "huggingface_token": _Lit("hf_"),
    "key_after_underscore": _Fwd(r"(?<=_)(?<![A-Za-z0-9_-]_)"),
}
_MIN_DIGITS = {
    "ipv4": 4,
    "iban": 2,
    "us_ssn": 9,
    "us_ssn_trailing_hyphen": 9,
    "card": 13,
    "card_trailing_group": 13,
    "phone": 9,
}
# Single characters use fast membership scans; literal starters already perform their own pre-check.
_REQUIRED: dict[str, tuple[str, ...]] = {
    "stripe_key": ("_",),
    "github_token": ("_",),
    "url_password": ("@",),
    "key_value_secret": (":", "="),
    "email": ("@",),
    "ipv4": (".",),
    "ipv6": (":",),
    "us_ssn": ("-",),
    "us_ssn_trailing_hyphen": ("-",),
}
# Text a match must contain: a short view's whole-text scan checks it first, as before starters.
_NEEDS: dict[str, tuple[str, ...]] = {
    "pem_private_key": ("-----BEGIN",),
    "bearer": ("earer",),
    "jwt": ("eyJ",),
    "openai_anthropic_key": ("sk-",),
    "stripe_key": ("_live_", "_test_"),
    "google_api_key": ("AIza",),
    "google_oauth_token": ("ya29.",),
    "slack_token": ("xox",),
    "github_token": ("ghp_", "gho_", "ghu_", "ghs_", "ghr_"),
    "aws_access_key": ("AKIA", "ASIA"),
    "url_password": ("://",),
    "key_value_secret": (":", "="),
    "email": ("@",),
    "ipv4": (".",),
    "ipv6": (":",),
    "us_ssn": ("-",),
    "us_ssn_trailing_hyphen": ("-",),
    "groq_api_key": ("gsk_",),
    "xai_api_key": ("xai-",),
    "huggingface_token": ("hf_",),
    "key_after_underscore": ("_",),
}
_SCANNERS = [
    (
        rule,
        _replace(rule),
        _REQUIRED.get(rule.name, ()),
        _MIN_DIGITS.get(rule.name, 0),
        _CHECKS[rule.check] if rule.check else None,
        TOKENS[rule.token],
        _NEEDS.get(rule.name, ()),
    )
    for rule in RULES
]
_SUBS = [(rule.pattern.sub, replace) for rule, replace, *_ in _SCANNERS]


_SHORT = 64
"""Texts shorter than this are scanned whole by each rule, which costs less there than finding starts."""


def _failed_limit(text: str) -> int:
    """Cap Python retries so crafted near misses cost at most a bounded scan plus finditer."""
    return max(16, len(text) // 64)


def _matches(rule: Rule, text: str) -> Iterator[re.Match[str]]:
    """Yield the same nonempty, leftmost-first matches as finditer, preserving lookbehind context."""
    starter = _STARTS[rule.name]
    start = starter.bind() if isinstance(starter, _Before) else starter
    match = rule.pattern.match
    pos = failed = 0
    limit = _failed_limit(text)
    while (p := start(text, pos)) >= 0:
        m = match(text, p)
        if m is None:
            pos = p + 1
            failed += 1
            if failed >= limit:
                yield from rule.pattern.finditer(text, pos)
                return
        else:
            yield m
            pos = m.end()


_Origin = Callable[[], Callable[[int], int] | None]
"""Lazily gives a view's map from its character index to the source character index (None: identity)."""


_Token = tuple[int, int, int, int, int, str]


def _locate(starts: list[int], toks: list[_Token], shifts: list[int], p: int) -> tuple[int, int]:
    """(token index, -1) when char ``p`` is in a token, else (-1, its base index)."""
    i = bisect_right(starts, p) - 1
    if i >= 0 and p < toks[i][1]:
        return i, -1
    return -1, p - (shifts[i] if i >= 0 else 0)


def _spans(cur: str, origin: _Origin | None) -> list[tuple[int, int, str]]:
    """Runs the rules over a view like the string engine and returns its final replacements as source spans.

    A replacement is a token ``(cur start, cur end, base chars replaced, source start, source end, text)`` in
    the current string; characters outside tokens are base characters, one source character each. A match
    replaces exactly its own range, so a later rule can cut a token (the pieces keep its source span).
    """
    toks: list[_Token] = []
    src: Callable[[int], int] | None = None
    resolved = False
    short = len(cur) < _SHORT
    digits = 0 if short else sum(map(cur.count, "0123456789"))
    for rule, _, needs, minimum, check, token, literals in _SCANNERS:
        if short:
            if literals and not any(n in cur for n in literals):
                continue
        elif digits < minimum or (needs and not any(n in cur for n in needs)):
            continue
        cuts: list[tuple[int, int, str]] = []
        for m in rule.pattern.finditer(cur) if short else _matches(rule, cur):
            kept = len(m[1]) if rule.keep_group else 0
            if check is None or check(m[0][kept:]):
                cuts.append((m.start() + kept, m.end(), token))
        if not cuts:
            continue
        if origin is not None and not resolved:
            resolved = True
            src = origin()
        starts = [t[0] for t in toks]
        shifts = list(accumulate(t[1] - t[0] - t[2] for t in toks))
        # Apply the cuts: new current string and token list.
        work = list(toks)
        pieces: list[str] = []
        out: list[_Token] = []
        pos = ti = delta = 0
        for a, b, text in cuts:
            while ti < len(work) and work[ti][1] <= a:
                t = work[ti]
                out.append((t[0] + delta, t[1] + delta, *t[2:]))
                ti += 1
            ia, ka = _locate(starts, toks, shifts, a)
            ib, kb = _locate(starts, toks, shifts, b - 1)
            s = toks[ia][3] if ia >= 0 else (src(ka) if src else ka)
            e = toks[ib][4] if ib >= 0 else (src(kb) if src else kb) + 1
            bl = b - a
            while ti < len(work) and work[ti][0] < b:
                t = work[ti]
                bl -= min(t[1], b) - max(t[0], a)
                kept_bl = t[2]
                if t[0] < a:
                    out.append((t[0] + delta, a + delta, kept_bl, *t[3:]))
                    kept_bl = 0
                if t[1] > b:
                    work[ti] = (b, t[1], kept_bl, *t[3:])
                    break
                bl += kept_bl
                ti += 1
            pieces.append(cur[pos:a])
            pieces.append(text)
            out.append((a + delta, a + delta + len(text), bl, s, e, text))
            delta += len(text) - (b - a)
            pos = b
        for t in work[ti:]:
            out.append((t[0] + delta, t[1] + delta, *t[2:]))
        pieces.append(cur[pos:])
        cur = "".join(pieces)
        toks = out
    return [(t[3], t[4], t[5]) for t in toks]


def _engine(text: str) -> str:
    if len(text) < _SHORT:
        for sub, replace in _SUBS:
            text = sub(replace, text)
        return text
    # Replacement tokens add no digits, so the initial count remains a safe upper bound for every rule.
    digits = sum(map(text.count, "0123456789"))
    for rule, replace, needs, minimum, _, _, _ in _SCANNERS:
        if digits < minimum or (needs and not any(n in text for n in needs)):
            continue
        pieces: list[str] = []
        pos = 0
        for m in _matches(rule, text):
            pieces.append(text[pos : m.start()])
            pieces.append(replace(m))
            pos = m.end()
        if pieces:
            pieces.append(text[pos:])
            text = "".join(pieces)
    return text


def _origin(text: str, folded: str) -> Callable[[int], int] | None:
    """Folded index -> source index, from the cheapest description the text allows."""
    removed = [m.start() for m in _FORMAT_RE.finditer(text)]
    if len(folded) == len(text) - len(removed):  # nothing expands
        if not removed:
            return None
        before = [r - i for i, r in enumerate(removed)]
        return lambda k: k + bisect_right(before, k)
    offsets = list(accumulate(map(len, map(_FOLD.__getitem__, map(ord, text))), initial=0))
    return lambda k: bisect_right(offsets, k) - 1


def _union(text: str) -> list[tuple[int, int, str]] | None:
    """Both views' replacements merged into disjoint source spans; None when the string engine decides."""
    folded = text.translate(_FOLD)
    if folded == text:
        return None
    folded_spans = _spans(folded, lambda: _origin(text, folded))
    if not folded_spans:
        return None
    parts = [(s, e, t, 0) for s, e, t in _spans(text, None)] + [(s, e, t, 1) for s, e, t in folded_spans]
    parts.sort(key=lambda p: (p[0], -p[1], p[3]))
    merged = [parts[0][:3]]
    for s, e, t, _ in parts[1:]:
        if s < merged[-1][1]:
            merged[-1] = (
                merged[-1][0],
                max(merged[-1][1], e),
                merged[-1][2],
            )  # the first part names the span
        else:
            merged.append((s, e, t))
    return merged


def mask_builtin(text: str) -> str | None:
    """Replace emails, phone numbers, cards, IPs, SSNs, IBANs and keys or tokens with tokens.

    ``None`` when the text is longer than :data:`MAX_CHARS` code points: the field is withheld.
    """
    if len(text) > MAX_CHARS:
        return None
    if text.isascii() or (unicodedata.is_normalized("NFKC", text) and _FORMAT_RE.search(text) is None):
        return _engine(text)
    spans = _union(text)
    if spans is None:
        return _engine(text)
    out: list[str] = []
    pos = 0
    for s, e, t in spans:
        out += (text[pos:s], t)
        pos = e
    out.append(text[pos:])
    return "".join(out)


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
