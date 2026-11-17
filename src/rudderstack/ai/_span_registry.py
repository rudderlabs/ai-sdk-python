"""Span dedup state shared by every copy of this package loaded in one process (SDK-6799 part 3).

A vendored copy, or a second version, runs its own RudderStack span processor over the same OTel spans.
The coverage and replacement marks, the end decision, the span ancestry and the start order therefore
live in one registry on the ``sys`` module, as the Node.js SDK shares them through a global symbol.
The registry holds only builtin and stdlib containers, and records read by attribute, so every copy
reads it alike; a change of shape takes a new name.

Locking rules, for every user of ``lock``:

- It is reentrant: garbage collection can run app code (a ``__del__`` that ends a span) on the thread
  that holds it.
- No finalizer or weakref callback takes it. A span's finalizer only appends to ``released``, which
  the next operation drains under the lock.
- No app callback runs under it.
"""

from __future__ import annotations

import collections
import itertools
import sys
import threading
import weakref
from typing import Any

NAME = "_rudderstack_ai_span_dedup_v1"


def shared() -> dict[str, Any]:
    """The process-wide registry, created by whichever copy asks first."""
    found: dict[str, Any] | None = getattr(sys, NAME, None)
    if found is None:
        # setdefault is atomic: two copies importing on two threads get the same registry.
        found = vars(sys).setdefault(
            NAME,
            {
                "lock": threading.RLock(),
                # Start order of SDK spans and observed OTel model-call spans, to tell nesting.
                "seq": itertools.count(1),
                # Observed OTel model-call spans, by live span and by span key.
                "calls": weakref.WeakKeyDictionary(),
                "calls_by_key": {},
                # Inner model-call spans an SDK call covers, by span key.
                "covered": set(),
                # OTel span ancestry, by live span and by span key.
                "nodes": weakref.WeakKeyDictionary(),
                "nodes_by_key": {},
                # Ended spans whose start no RudderStack processor has seen yet, oldest first.
                "awaiting_start": collections.OrderedDict(),
                # (table, key, value) of spans that are gone, appended by their finalizers.
                "released": collections.deque(),
            },
        )
    return found


_state = shared()
lock: Any = _state["lock"]
_released: collections.deque[tuple[Any, Any, Any]] = _state["released"]


def release_with(span: Any, table: Any, key: Any, value: Any = None) -> None:
    """Drop ``table[key]`` (while it is ``value``; a set drops ``key``) once ``span`` is gone.

    The finalizer is the queue's own ``append``: it takes no lock and cannot block, whichever thread
    or allocation the collector interrupts.
    """
    weakref.finalize(span, _released.append, (table, key, value))


def drain() -> None:
    """Apply the releases queued by finalizers. Call with ``lock`` held."""
    while _released:
        try:
            table, key, value = _released.popleft()
        except IndexError:  # another drain on this thread, from a collection, took it
            return
        if isinstance(table, set):
            table.discard(key)
        elif table.get(key) is value:
            del table[key]
