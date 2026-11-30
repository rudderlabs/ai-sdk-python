"""Main's masker, kept verbatim to detect changes in matching and span composition."""

from __future__ import annotations

import unicodedata
from bisect import bisect_right
from collections.abc import Callable
from itertools import accumulate

from rudderstack.ai._redact import _CHECKS, _FOLD, _FORMAT_RE, MAX_CHARS, RULES, TOKENS, _replace

_REPLACERS = [(rule.pattern, _replace(rule)) for rule in RULES]
# Text a match must contain, so the view scans can skip a rule without running its regex (about 20x cheaper).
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
}
_SCANNERS = [
    (
        rule.pattern,
        _CHECKS[rule.check] if rule.check else None,
        TOKENS[rule.token],
        rule.keep_group,
        _NEEDS.get(rule.name, ()),
    )
    for rule in RULES
]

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
    for pattern, check, token, keep, needs in _SCANNERS:
        if needs and not any(n in cur for n in needs):
            continue
        cuts: list[tuple[int, int, str]] = []
        for m in pattern.finditer(cur):
            kept = len(m[1]) if keep else 0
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
    for pattern, replace in _REPLACERS:
        text = pattern.sub(replace, text)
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
