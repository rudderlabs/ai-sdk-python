"""``RUDDERSTACK_AI_DEBUG``: log everything tracking drops or ignores, at debug level.

Any non-empty value turns it on, read on every log call. Records go through the app's logging when it
configured handlers, else to stderr prefixed ``[rudderstack-ai]``. Errors are logged by type only: never
their message or traceback, which can carry payloads or credentials.
"""

from __future__ import annotations

import logging
import os
import sys

DEBUG_ENV = "RUDDERSTACK_AI_DEBUG"
PREFIX = "[rudderstack-ai]"
_NAMES = ("rudderstack.ai", "rudderstack.ai.tracing")


def debug_enabled() -> bool:
    return bool(os.environ.get(DEBUG_ENV))


def exception_type_name(error_type: type[BaseException]) -> str:
    """Returns an exception type name even when its metaclass rejects the lookup."""
    try:
        return error_type.__name__
    except Exception:
        return "Exception"


def value_type_name(value: object) -> str:
    """An app argument's type name for a warning: never the value, which can carry customer content."""
    try:
        return type(value).__name__
    except Exception:
        return "object"


class _Logger(logging.Logger):
    """A logger whose debug level follows ``RUDDERSTACK_AI_DEBUG`` as well as its configured level."""

    def isEnabledFor(self, level: int) -> bool:
        if level == logging.DEBUG and debug_enabled():
            return not self.disabled and self.manager.disable < level
        return super().isEnabledFor(level)


class _ErrorTypeOnly(logging.Filter):
    """Replaces an attached exception with its type name."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.exc_info and record.exc_info[0] is not None:
            record.msg = f"{record.getMessage()} ({exception_type_name(record.exc_info[0])})"
            record.args = None
            record.exc_info = None
            record.exc_text = None
        return True


class _Fallback(logging.Handler):
    """Stands in for ``logging.lastResort`` while the app has no handlers, adding debug records."""

    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno < logging.WARNING and not debug_enabled():
            return
        if _app_handlers(logging.getLogger(record.name)):
            return
        try:
            sys.stderr.write(f"{PREFIX} {record.levelname} {record.getMessage()}\n")
        except Exception:
            self.handleError(record)


def _app_handlers(logger: logging.Logger) -> bool:
    current: logging.Logger | None = logger
    while current is not None:
        if any(not isinstance(h, _Fallback) for h in current.handlers):
            return True
        if not current.propagate:
            return False
        current = current.parent
    return False


def _install() -> None:
    errors = _ErrorTypeOnly()
    for name in _NAMES:
        logger = logging.getLogger(name)
        if type(logger) is logging.Logger:
            logger.__class__ = _Logger  # same instance: every module's reference follows the variable
        logger.addFilter(errors)
    root = logging.getLogger(_NAMES[0])
    if not any(isinstance(h, _Fallback) for h in root.handlers):
        root.addHandler(_Fallback())


_install()
