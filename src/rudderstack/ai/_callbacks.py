"""Caller-aware scopes for interaction callbacks and error-handler exemptions."""

import asyncio
import contextvars
import functools
import itertools
import threading
from collections.abc import Callable
from typing import Any


def caller() -> tuple[int, asyncio.Task[Any] | None]:
    """Identify a caller even when several tasks share one thread."""
    try:
        task = asyncio.current_task()
    except RuntimeError:
        task = None
    return threading.get_ident(), task


error_caller: contextvars.ContextVar[tuple[int, asyncio.Task[Any] | None] | None] = contextvars.ContextVar(
    "pause_error_caller", default=None
)


callback_sequence = itertools.count(1)
error_callback_entry: contextvars.ContextVar[int] = contextvars.ContextVar(
    "pause_error_callback_entry", default=0
)


def in_error_handler(entry: int = 0) -> bool:
    return error_caller.get() == caller() and entry <= error_callback_entry.get()


def sdk_callback[**P, T](fn: Callable[P, T]) -> Callable[P, T]:
    """Guard SDK evaluation, including user getters and serializers."""

    @functools.wraps(fn)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
        owner: Any = args[0]
        with owner._sdk_scope():
            return fn(*args, **kwargs)

    return wrapped


def sdk_pricing[**P, T](fn: Callable[P, T]) -> Callable[P, T]:
    """Keep the pricing reservation through capture, every retry, and publication."""

    @functools.wraps(fn)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
        owner: Any = args[0]
        with owner._sdk_scope(pricing=True):
            return fn(*args, **kwargs)

    return wrapped
