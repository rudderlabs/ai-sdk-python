"""Failure reporting: contained SDK failures go to ``configure(on_error=...)``, or become warnings.

Nothing here raises. A default warning names the error's type, never its message (which can hold payloads
or credentials); only the SDK's own :class:`RudderStackAIError` prints its message.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import logging
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any, Literal, NotRequired, TypedDict, TypeVar, cast

logger = logging.getLogger("rudderstack.ai")

ErrorKind = Literal[
    "internal",
    "user_callback",
    "credits_unstable",
    "pause_refused",
    "limit_reached",
    "redaction_timeout",
    "flush_timeout",
    "flush_failed",
    "client_outdated",
]
"""What failed: ``internal`` (an SDK bug or a value it could not handle), ``user_callback`` (your redact,
classifier, evaluator or event-rule function raised), ``credits_unstable`` (pricing changed during
all three credits attempts), ``limit_reached`` (a memory cap refused or dropped
data), ``redaction_timeout``, ``flush_timeout`` (a flush or shutdown gave up waiting), ``flush_failed``
(your RudderStack client's own ``flush()`` raised: the error is your client's, passed on unchanged) and
``client_outdated`` (the RudderStack client is too old)."""


class ErrorInfo(TypedDict):
    """The second argument of ``on_error``: the failure kind and the SDK step that failed."""

    kind: ErrorKind
    where: str
    reason: NotRequired[str]


OnError = Callable[[BaseException, ErrorInfo], Any]
"""``configure(on_error=...)``: called at most once per kind per minute; one that raises is ignored."""

ON_ERROR_EVERY_S = 60.0
"""Shortest gap between two ``on_error`` calls of the same kind."""


class RudderStackAIError(Exception):
    """An error the SDK raises itself (a cap, a timeout): its message holds no user data."""


_handler: OnError | None = None
_reported: dict[str, float] = {}
_warned: set[str] = set()
_lock = threading.Lock()

_F = TypeVar("_F", bound=Callable[..., Any])


def set_handler(handler: OnError | None) -> None:
    """Install ``on_error`` (``None``: one warning per kind); every kind may fire again."""
    global _handler
    with _lock:
        _handler = handler
        _reported.clear()
        _warned.clear()


_deferred: contextvars.ContextVar[list[tuple[ErrorKind, str, BaseException, str | None]] | None] = (
    contextvars.ContextVar("rudderstack_ai_deferred_notices", default=None)
)


@contextlib.contextmanager
def defer_reports() -> Iterator[None]:
    """Detach notices during state mutation and deliver after the enclosing SDK lock is released."""
    if _deferred.get() is not None:
        yield
        return
    notices: list[tuple[ErrorKind, str, BaseException, str | None]] = []
    token = _deferred.set(notices)
    try:
        yield
    finally:
        _deferred.reset(token)
        for kind, where, error, reason in notices:
            report(kind, where, error, reason=reason)


def report(kind: ErrorKind, where: str, error: BaseException, *, reason: str | None = None) -> None:
    """Detach a contained failure during locked mutation, otherwise deliver it immediately."""
    notices = _deferred.get()
    if notices is not None:
        notices.append((kind, where, error, reason))
        return
    _deliver_report(kind, where, error, reason=reason)


def _deliver_report(kind: ErrorKind, where: str, error: BaseException, *, reason: str | None = None) -> None:
    """Report a contained failure: to ``on_error`` (rate-limited per kind), else one warning per kind.

    Never raises.
    """
    try:
        logger.debug("rudderstack.ai: %s in %s (%s)", kind, where, type(error).__name__)
        handler = _handler
        with _lock:
            if handler is None:
                if kind in _warned:
                    return
                _warned.add(kind)
            else:
                now = time.monotonic()
                last = _reported.get(kind)
                if last is not None and now - last < ON_ERROR_EVERY_S:
                    return
                _reported[kind] = now
        if handler is None:
            detail = (
                str(error)
                if isinstance(error, RudderStackAIError)
                else f"{where} failed ({type(error).__name__})"
            )
            logger.warning("rudderstack.ai: %s [%s]; your code is unaffected", detail, kind)
            return
        try:
            from ._core import _call_details, call_details

            details = dict(_call_details.get() or {})
            details.pop("wrapper_span", None)
            from ._callbacks import callback_sequence, caller, error_callback_entry, error_caller

            token = error_caller.set(caller())
            entry_token = error_callback_entry.set(next(callback_sequence))
            try:
                with call_details(details):
                    info: ErrorInfo = {"kind": kind, "where": where}
                    if reason is not None:
                        info["reason"] = reason
                    handler(error, info)
            finally:
                error_caller.reset(token)
                error_callback_entry.reset(entry_token)
        except Exception as exc:
            logger.debug("rudderstack.ai: on_error raised (%s); ignored", type(exc).__name__)
    except Exception:  # noqa: S110 - reporting must never be the failure
        pass


def report_sdk(kind: ErrorKind, where: str, message: str) -> None:
    """Report a problem with no exception of its own; ``message`` is SDK text, never user data."""
    report(kind, where, RudderStackAIError(message))


@contextlib.contextmanager
def guard(where: str, kind: ErrorKind = "internal") -> Iterator[None]:
    """Run SDK work in the block: a failure is reported, never raised."""
    try:
        yield
    except Exception as exc:
        report(kind, where, exc)


def guarded(where: str, default: Any = None) -> Callable[[_F], _F]:
    """Decorate SDK work: a failure is reported as ``internal`` and ``default`` returned."""

    def decorate(fn: _F) -> _F:
        @functools.wraps(fn)
        def run(*args: Any, **kwargs: Any) -> Any:
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                report("internal", where, exc)
                return default

        return cast(_F, run)

    return decorate
