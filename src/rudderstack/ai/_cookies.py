"""Identity from the RudderStack JavaScript SDK (v3) cookies on an incoming request.

The decoder is a port of ``getDecryptedValue`` from ``@rudderstack/analytics-js-cookies``. Legacy
v1.1 cookies (``RudderEncrypt:``, AES) are not supported: they read as unreadable and are skipped.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote

logger = logging.getLogger("rudderstack.ai")

ANONYMOUS_ID_COOKIE = "rl_anonymous_id"
SESSION_COOKIE = "rl_session"
USER_ID_COOKIE = "rl_user_id"
ENCRYPTION_PREFIX_V3 = "RS_ENC_v3_"

CookieSource = str | Mapping[str, Any]
"""A raw ``Cookie`` header, or a cookie name → value map."""

# Node's Buffer base64 decoder: standard and URL-safe alphabets.
_BASE64 = {c: i for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/")}
_BASE64 |= {"-": 62, "_": 63}
_MALFORMED_ESCAPE = re.compile(r"%(?![0-9A-Fa-f]{2})")
# What JavaScript's String.prototype.trim() removes.
_JS_WHITESPACE = (
    " \t\n\v\f\r\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000\ufeff"
)
_MAX_SAFE_INTEGER = 2**53 - 1


@dataclass(frozen=True)
class CookieIdentity:
    """What the JavaScript SDK's cookies say about the visitor."""

    anonymous_id: str | None = None
    user_id: str | None = None
    session_id: int | None = None


def _base64_decode(text: str) -> bytes:
    """``Buffer.from(text, 'base64')``: skips characters outside the alphabet and stops at ``=``."""
    out = bytearray()
    acc = bits = 0
    for char in text:
        if char == "=":
            break
        value = _BASE64.get(char)
        if value is None:
            continue
        acc = (acc << 6) | value
        bits += 6
        if bits >= 8:
            bits -= 8
            out.append((acc >> bits) & 0xFF)
            acc &= (1 << bits) - 1
    return bytes(out)


def _reject_constant(name: str) -> Any:
    raise ValueError(f"not JSON: {name}")  # JSON.parse rejects NaN and Infinity


def decrypt_value(value: Any) -> Any:
    """``getDecryptedValue``: a v3 cookie's JSON value (an unencrypted one is parsed as is), or ``None``."""
    if not isinstance(value, str):
        return None
    try:
        if value.startswith(ENCRYPTION_PREFIX_V3):
            value = _base64_decode(value[len(ENCRYPTION_PREFIX_V3) :]).decode("utf-8", "replace")
        return json.loads(value, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return None


def decode_uri_component(value: str) -> str | None:
    """``decodeURIComponent``; ``None`` for invalid percent-encoding or UTF-8."""
    if "%" not in value:
        return value
    if _MALFORMED_ESCAPE.search(value):
        return None
    try:
        return unquote(value, errors="strict")
    except UnicodeDecodeError:
        return None


def parse_cookie_header(header: str) -> dict[str, str]:
    """Name → raw value of a ``Cookie`` header; a repeated name keeps its last value, like the browser SDK."""
    cookies: dict[str, str] = {}
    for pair in header.split(";"):
        name, sep, value = pair.partition("=")
        name = name.strip(_JS_WHITESPACE)
        if sep and name:
            cookies[name] = value.strip(_JS_WHITESPACE)
    return cookies


def cookie_header(request: Any) -> str | None:
    """The ``Cookie`` header of a request, or ``None``.

    Reads Starlette, Django, Flask and Werkzeug requests, an ASGI scope, a WSGI environ or a header mapping.
    """
    if isinstance(request, Mapping):
        if isinstance(request.get("headers"), list | tuple):  # ASGI scope: [(b"name", b"value")]
            values = [v for k, v in request["headers"] if bytes(k).lower() == b"cookie"]
            return "; ".join(bytes(v).decode("latin-1") for v in values) or None
        if isinstance(request.get("HTTP_COOKIE"), str):  # WSGI environ
            return str(request["HTTP_COOKIE"]) or None
        return _header(request)
    headers = getattr(request, "headers", None)
    if headers is not None:
        found = _header(headers)
        if found:
            return found
    meta = getattr(request, "META", None)  # Django without .headers
    if isinstance(meta, Mapping) and isinstance(meta.get("HTTP_COOKIE"), str):
        return str(meta["HTTP_COOKIE"]) or None
    return None


def _header(headers: Any) -> str | None:
    getlist = getattr(headers, "getlist", None) or getattr(headers, "get_all", None)
    if callable(getlist):
        values = [str(v) for v in getlist("cookie") or getlist("Cookie") or []]
        if values:
            return "; ".join(values)
    getter = getattr(headers, "get", None)
    if callable(getter):
        for name in ("cookie", "Cookie"):
            value = getter(name)
            if isinstance(value, str) and value:
                return value
    if isinstance(headers, Mapping):  # a plain dict with any capitalisation
        for name, value in headers.items():
            if isinstance(name, str) and name.lower() == "cookie" and isinstance(value, str) and value:
                return value
    return None


def _string(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _passed(expires_at: Any) -> bool:
    """A numeric epoch-millisecond time in the past."""
    return (
        isinstance(expires_at, int | float)
        and not isinstance(expires_at, bool)
        and math.isfinite(expires_at)
        and expires_at < time.time() * 1000
    )


def _session_id(session: Any) -> int | None:
    """``rl_session``'s ``id`` if a positive safe integer: the JavaScript SDK's ``context.sessionId``.

    None once the session's numeric ``expiresAt`` (ms), or an enabled ``cutOff.expiresAt``, has passed: the
    browser starts a new one next.
    """
    if not isinstance(session, dict):
        return None
    cut_off = session.get("cutOff")
    if _passed(session.get("expiresAt")) or (
        isinstance(cut_off, dict) and cut_off.get("enabled") is True and _passed(cut_off.get("expiresAt"))
    ):
        return None
    sid = session.get("id")
    if isinstance(sid, float) and math.isfinite(sid) and sid.is_integer():
        sid = int(sid)  # JSON.parse reads 1.76e12 as an integer number too
    if isinstance(sid, bool) or not isinstance(sid, int) or not 0 < sid <= _MAX_SAFE_INTEGER:
        return None
    return sid


RUDDERSTACK_COOKIES = (ANONYMOUS_ID_COOKIE, USER_ID_COOKIE, SESSION_COOKIE)


def rudderstack_cookies(source: CookieSource) -> dict[str, Any]:
    """Only the JavaScript SDK's cookies of a header or map: nothing else of the request is kept."""
    cookies: Any = parse_cookie_header(source) if isinstance(source, str) else source
    if not isinstance(cookies, Mapping):  # a caller's wrong type: nothing to read
        return {}
    return {name: cookies[name] for name in RUDDERSTACK_COOKIES if name in cookies}


def read_identity(source: CookieSource | None) -> CookieIdentity | None:
    """The identity in the JavaScript SDK's cookies; ``None`` when none is readable. Never raises."""
    try:
        cookies = parse_cookie_header(source) if isinstance(source, str) else source
        if not isinstance(cookies, Mapping):
            return None

        def read(name: str) -> Any:
            raw = cookies.get(name)
            if not isinstance(raw, str) or not raw:
                return None
            decoded = decrypt_value(decode_uri_component(raw))
            if decoded is None:
                logger.debug("rudderstack.ai: unreadable %s cookie; ignored", name)
            return decoded

        identity = CookieIdentity(
            anonymous_id=_string(read(ANONYMOUS_ID_COOKIE)),
            user_id=_string(read(USER_ID_COOKIE)),
            session_id=_session_id(read(SESSION_COOKIE)),
        )
    except Exception:
        logger.debug("rudderstack.ai: failed to read the RudderStack cookies", exc_info=True)
        return None
    if identity == CookieIdentity():
        return None
    return identity
