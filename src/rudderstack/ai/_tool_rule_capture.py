"""Identity records and delivered values for an observed MCP tool rule."""

from __future__ import annotations

import types
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import Any

from ._call_content import (
    _DROP,
    MAX_DEPTH,
    _Budget,
    _key,
    _Pass,
    byte_free,
)

_Entry = tuple[type, Any, str | None]


def handler_structured(handler: Any) -> Any:
    """Keep only the structured root, without invoking the envelope's application code."""
    state = handler
    if type(handler) is not dict:
        for cls in type.__dict__["__mro__"].__get__(type(handler)):
            slot = type.__dict__["__dict__"].__get__(cls).get("__dict__")
            if slot is not None:
                if (
                    type(slot) is not types.GetSetDescriptorType
                    and type(slot) is not types.MemberDescriptorType
                ):
                    return None
                state = slot.__get__(handler)
                break
    if type(state) is dict:
        budget = _Budget()
        for key, value in state.items():
            if not budget.take():
                return _DROP
            if type(key) is str and key in ("structuredContent", "structured_content"):
                return value
    return None


def _scalar(kind: type) -> bool:
    return kind is str or kind is int or kind is float or kind is bool or kind is type(None)


def _same(before: Any, after: Any) -> bool:
    kind = type(before)
    return before is after or (kind is type(after) and _scalar(kind) and before == after)


def _name(key: Any) -> str | None:
    kind = type(key)
    if _scalar(kind):
        return _key(key)
    if issubclass(kind, str):
        return str.__str__(key)
    return None


def _slot(kind: type, key: Any) -> str | int:
    return key if kind is list or type(key) is str else id(key)


def _entry(value: Any) -> _Entry:
    kind = type(value)
    return kind, value if _scalar(kind) else id(value), str.__str__(value) if issubclass(kind, str) else None


@dataclass
class _Container:
    kind: type
    path: tuple[str | int, ...]
    parent: _Container | None
    under_list: bool
    entries: dict[str | int, tuple[_Entry, _Entry]]
    ambiguous: bool = False

    def unplaced(self) -> bool:
        parent: _Container | None = self
        while parent is not None:
            if parent.ambiguous:
                return True
            parent = parent.parent
        return False


class HandlerRecord:
    def __init__(self, structured: Any) -> None:
        self.containers: dict[int, _Container] = {}
        self.budget = _Budget()
        self.fits = True
        self.add_root(structured)

    def add_root(self, root: Any) -> None:
        self.fits = self.fits and root is not _DROP and self._visit(root, (), None, self.budget)
        if not self.fits:
            self.containers.clear()

    def _visit(
        self,
        value: Any,
        path: tuple[str | int, ...],
        parent: _Container | None,
        budget: _Budget,
    ) -> bool:
        kind = type(value)
        if kind is not dict and kind is not list:
            return True
        if previous := self.containers.get(id(value)):
            previous.ambiguous |= previous.path != path
            return True
        if len(path) >= MAX_DEPTH:
            return False
        under_list = parent is not None and (parent.under_list or parent.kind is list)
        record = self.containers[id(value)] = _Container(kind, path, parent, under_list, {})
        items = value.items() if kind is dict else enumerate(value)
        for key, item in items:
            if not budget.take():
                return False
            segment = _slot(kind, key)
            record.entries[segment] = (_entry(key), _entry(item))
            if not self._visit(item, (*path, segment), record, budget):
                return False
        return True

    def at(self, root: Any, record: _Container) -> Any:
        parent = record.parent
        if parent is None:
            return root
        target = self.at(root, parent)
        if type(target) is dict:
            return target.get(_saved_name(parent.entries[record.path[-1]][0]), _DROP)
        return _DROP

    def capture(self, capture: _Pass, custom: Any, delivered: Callable[[], Any]) -> Any:
        @cache
        def detached() -> Any:
            position = _Budget()
            position.charge_buffers = True
            return byte_free(delivered(), position)

        def delivery(identity: int, depth: int, remaining: int) -> tuple[Any, int]:
            record = self.containers.get(identity)
            if record is None or record.under_list:
                return _DROP, remaining
            full = self.at(detached(), record)
            target = delivered() if record.parent is None else full
            position = _Budget()
            position.charge_buffers = True
            position.left = min(position.left, remaining)
            return (full, byte_free(target, position, depth=depth)), position.left

        def intersect(value: Any, target: Any, copy: Callable[[bool], Any]) -> Any:
            record = self.containers.get(id(value))
            if record is None or record.kind is not type(value):
                return copy(True)
            if record.under_list:
                return _DROP
            return self.match(record, value, copy(False), *target)

        capture.live, capture.origins = {}, {}
        capture.recorded = self.containers.keys()
        budget = _Budget()
        budget.delivery = delivery
        try:
            resolved = capture.resolve(custom)
            budget.origins = capture.origins
            return byte_free(resolved, budget, intersect=intersect)
        finally:
            capture.live = capture.origins = None
            capture.recorded = None

    def match(self, record: _Container, value: Any, live: Any, full: Any, target: Any) -> Any:
        if record.unplaced():
            return _DROP
        if type(value) is list and record.kind is list:
            if (
                type(full) is not list
                or type(target) is not list
                or not len(value) == len(live) == len(full) == len(target)
            ):
                return _DROP
            items = [
                self.member(record, index, raw, captured, whole, delivered)
                for index, (raw, captured, whole, delivered) in enumerate(
                    zip(value, live, full, target, strict=True)
                )
            ]
            return _DROP if any(item is _DROP for item in items) else items

        if (
            type(value) is not dict
            or record.kind is not dict
            or type(full) is not dict
            or type(target) is not dict
        ):
            return _DROP
        current = {_name(key): (key, raw) for key, raw in value.items()}
        before = {_saved_name(key) for key, _ in record.entries.values()}
        if len(current) != len(value) or not before & full.keys():
            return _DROP
        matched = {}
        for key, captured in live.items():
            name = str.__str__(key)
            if name in current and name in target and name in full:
                key, raw = current[name]
                item = self.member(record, key, raw, captured, full[name], target[name])
                if item is not _DROP:
                    matched[name] = item
        if None not in before and None not in current:
            matched.update(
                (name, item)
                for name, item in target.items()
                if name in full and name not in before and name not in current
            )
        return matched

    def member(self, record: _Container, key: Any, raw: Any, live: Any, full: Any, target: Any) -> Any:
        segment = _slot(record.kind, key)
        entry = record.entries.get(segment)
        if (
            entry is not None
            and _scalar(type(raw))
            and _same(raw, live)
            and _same_entry(entry[0], key)
            and _same_entry(entry[1], raw)
        ):
            return target
        child = self.containers.get(id(raw))
        if child is not None and child.kind is type(raw):
            if child.unplaced() or (child.under_list and record.kind is not list and not record.under_list):
                return _DROP
            if child.path == (*record.path, segment):
                return self.match(child, raw, live, full, target)
        return live if _equal(live, target) else _DROP


def _saved_name(entry: _Entry) -> str | None:
    kind, value, name = entry
    return name if name is not None else _name(value) if _scalar(kind) else None


def _same_entry(before: _Entry, value: Any) -> bool:
    kind, saved, _ = before
    return _same(saved, value) if _scalar(kind) else type(value) is kind and id(value) == saved


def _equal(live: Any, target: Any) -> bool:
    if type(live) is dict and type(target) is dict:
        return live.keys() == target.keys() and all(_equal(value, target[key]) for key, value in live.items())
    if type(live) is list and type(target) is list:
        return len(live) == len(target) and all(map(_equal, live, target))
    if type(target) is str and isinstance(live, str):
        return str.__str__(live) == target
    if type(target) is int and isinstance(live, int) and type(live) is not bool:
        return int.__int__(live) == target
    if type(target) is float and isinstance(live, float):
        return float.__float__(live) == target
    return _same(live, target)
