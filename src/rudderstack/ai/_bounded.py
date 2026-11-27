"""Memory limits (``configure(limits=...)``) and the bounded stores that enforce them."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields, replace
from typing import Any

from ._errors import report_sdk


@dataclass(frozen=True)
class Limits:
    """Memory limits, all configurable with ``configure(limits=...)``.

    Attributes:
        max_open_interactions: Interactions open or paused at once; past it new ones run untracked.
        interaction_ttl_ms: An interaction open longer than this is ended as ``incomplete``
            (``end_reason: ttl_expired``).
        max_calls_per_interaction: Model calls, and tool calls, stored per interaction; past it only the
            totals grow.
        max_map_entries: Entries in each integration map (MCP, OpenAI Agents, Claude Agent SDK, LangChain,
            tracing, remembered clients); past it the oldest go. The retirement log keeps each ID's
            last end, up to this many IDs. A span that gets its interaction ID late is dropped if
            interactions with more than this many different IDs end while it is open.
    """

    max_open_interactions: int = 10_000
    interaction_ttl_ms: int = 3_600_000
    max_calls_per_interaction: int = 1_000
    max_map_entries: int = 10_000


DEFAULT_LIMITS = Limits()

_limits = DEFAULT_LIMITS


def limits() -> Limits:
    """The configured limits."""
    return _limits


def limits_of(value: Limits | Mapping[str, Any] | None) -> Limits:
    """``configure(limits=...)`` validated and merged into the current limits; ``None``: the defaults.

    Raises:
        TypeError: Not a ``Limits`` or mapping, an unknown key, or a value that is not a positive integer.
    """
    if value is None:
        return DEFAULT_LIMITS
    if isinstance(value, Limits):
        updates = {f.name: getattr(value, f.name) for f in fields(Limits)}
        base = DEFAULT_LIMITS
    elif isinstance(value, Mapping):
        updates = dict(value)
        base = _limits
    else:
        raise TypeError("limits must be a Limits or a mapping")
    names = {f.name for f in fields(Limits)}
    for key, v in updates.items():
        if key not in names:
            raise TypeError(f"unknown limit {key!r}")
        if (
            isinstance(v, bool)
            or not isinstance(v, int | float)
            or not math.isfinite(v)
            or v != int(v)
            or v < 1
        ):
            raise TypeError(f"limits.{key} must be a positive integer")
    return replace(base, **{k: int(v) for k, v in updates.items()})


def set_limits(value: Limits) -> None:
    global _limits
    _limits = value


def _evicted(where: str, max_entries: int) -> None:
    report_sdk(
        "limit_reached", where, f"{where} reached limits.max_map_entries ({max_entries}); dropped its oldest"
    )


class BoundedDict[K, V](OrderedDict[K, V]):
    """A dict kept within ``limits.max_map_entries`` (read on every write).

    Setting a key makes it the newest; past the cap the oldest entries go, reported as ``limit_reached``.
    """

    def __init__(self, where: str, max_entries: int | None = None) -> None:
        super().__init__()
        self._where = where
        self._max = max_entries

    def __setitem__(self, key: K, value: V) -> None:
        self.report_eviction(self.set_silent(key, value))

    def set_silent(self, key: K, value: V) -> int | None:
        """Mutate without callbacks; return the exceeded cap for reporting outside a caller's lock."""
        if key in self:
            self.move_to_end(key)
        super().__setitem__(key, value)
        cap = self._max or _limits.max_map_entries
        if len(self) <= cap:
            return None
        while len(self) > cap:
            self.popitem(last=False)
        return cap

    def report_eviction(self, cap: int | None) -> None:
        """Report an eviction after the caller releases its synchronization lock."""
        if cap is not None:
            _evicted(self._where, cap)


class BoundedSet[T]:
    """A set kept within ``limits.max_map_entries``, as :class:`BoundedDict` (insertion ordered)."""

    def __init__(self, where: str, max_entries: int | None = None) -> None:
        self._items: BoundedDict[T, None] = BoundedDict(where, max_entries)

    def add(self, item: T) -> None:
        self._items[item] = None

    def add_silent(self, item: T) -> int | None:
        """Add without callbacks, returning an exceeded cap for later reporting."""
        return self._items.set_silent(item, None)

    def report_eviction(self, cap: int | None) -> None:
        """Report an eviction outside the caller's lock."""
        self._items.report_eviction(cap)

    def discard(self, item: T) -> None:
        self._items.pop(item, None)

    def clear(self) -> None:
        self._items.clear()

    def __contains__(self, item: object) -> bool:
        return item in self._items

    def __iter__(self) -> Iterator[T]:
        return iter(list(self._items))

    def __len__(self) -> int:
        return len(self._items)
