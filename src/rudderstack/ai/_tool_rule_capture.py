"""Identity records and delivered values for an observed MCP tool rule."""

from __future__ import annotations

import types
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, time
from functools import cache
from typing import Any

from ._call_content import (
    _DROP,
    _NO_REPLACEMENT,
    _PAYLOAD_KEYS,
    MAX_DEPTH,
    _Budget,
    _is_bytes,
    _key,
    _media_marker,
    _Pass,
    _plain,
    _without_payload,
    byte_free,
)

_WITHHELD = object()
_Entry = tuple[type, Any]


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
    return kind, value if _scalar(kind) else id(value)


@dataclass
class _Container:
    kind: type
    path: tuple[str | int, ...]
    member: str | int | None
    parent: _Container | None
    under_list: bool
    entries: dict[str | int, tuple[str | int | None, _Entry, _Entry]]
    marker: str | None = None
    ambiguous: bool = False

    def unplaced(self) -> bool:
        parent: _Container | None = self
        while parent is not None:
            if parent.ambiguous:
                return True
            parent = parent.parent
        return False


class HandlerRecord:
    def __init__(self, structured: Any, result: Any) -> None:
        self.containers: dict[int, _Container] = {}
        self.delivered: Callable[[], Any]
        budget = _Budget()
        self.fits = structured is not _DROP and all(
            self._visit(root, (), None, None, budget) for root in (structured, result)
        )
        if not self.fits:
            self.containers.clear()

    def _visit(
        self,
        value: Any,
        path: tuple[str | int, ...],
        member: str | int | None,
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
        record = self.containers[id(value)] = _Container(kind, path, member, parent, under_list, {})
        items = value.items() if kind is dict else enumerate(value)
        for key, item in items:
            if not budget.take():
                return False
            segment = _slot(kind, key)
            name = key if kind is list else _name(key)
            if name == "type" and issubclass(type(item), str):
                record.marker = str.__str__(item)
            record.entries[segment] = (name, _entry(key), _entry(item))
            if not self._visit(item, (*path, segment), name, record, budget):
                return False
        return True

    def at(self, record: _Container) -> Any:
        parent = record.parent
        return (
            self.delivered()
            if parent is None
            else _delivered_member(parent.kind, self.at(parent), record.member)
        )

    def replacement(self, source: int, key: Any, value: Any) -> Any:
        if _scalar(type(value)) or type(value) is dict or type(value) is list:
            return _NO_REPLACEMENT
        record = self.containers.get(source)
        if record is None:
            return _NO_REPLACEMENT
        entry = record.entries.get(_slot(record.kind, key))
        if entry is not None and _same_entry(entry[1], key) and _same_entry(entry[2], value):
            return _delivered_member(record.kind, self.at(record), entry[0])
        return _NO_REPLACEMENT

    def unchanged(self, value: Any) -> bool:
        record = self.containers.get(id(value))
        if record is None:
            return True
        if type(value) is not record.kind or record.unplaced():
            return False
        if (type(value) is not dict and type(value) is not list) or len(value) != len(record.entries):
            return False
        items = value.items() if type(value) is dict else enumerate(value)
        for key, item in items:
            entry = record.entries.get(_slot(record.kind, key))
            if (
                entry is None
                or not _same_entry(entry[1], key)
                or not _same_entry(entry[2], item)
                or not self.unchanged(item)
            ):
                return False
        return True

    def capture(self, capture: _Pass, custom: Any, delivered: Any) -> Any:
        @cache
        def detached() -> Any:
            return byte_free(delivered)

        self.delivered = detached
        capture.live, capture.origins = {}, {}
        capture.replacement = self.replacement
        losses: set[int] = set()
        capture.losses = losses
        budget = _Budget()
        delivered_budget = _Budget()
        costs: dict[int, int] = {}

        def cost(value: Any) -> int:
            if type(value) is not dict and type(value) is not list:
                return 1
            key = id(value)
            if key not in costs:
                costs[key] = 1 + sum(map(cost, value.values() if type(value) is dict else value))
            return costs[key]

        def charge(identity: int) -> int:
            record = self.containers.get(identity)
            return cost(self.at(record)) - 1 if record is not None else 0

        budget.charge = charge

        def merge(value: Any, paid: bool, depth: int, copy: Callable[[bool], Any]) -> Any:
            record = self.containers.get(id(value))
            if record is None:
                return copy(True)
            if not paid:
                return _WITHHELD
            target = self.at(record)
            if record.under_list or record.unplaced() or type(value) is not record.kind:
                return _WITHHELD
            if type(value) is list and type(target) is list:
                if not self.unchanged(value):
                    return _WITHHELD
                live = copy(False)
                return (
                    _plain(target, delivered_budget, depth=depth)
                    if _respects_stripping(value, live, target)
                    else _WITHHELD
                )
            if type(value) is not dict or type(target) is not dict:
                return _WITHHELD
            before = {name: (key, item) for name, key, item in record.entries.values()}
            if len(before) != len(record.entries) or not before.keys() & target.keys():
                return _WITHHELD
            if (
                record.marker == "Buffer"
                and (entry := before.get("data")) is not None
                and entry[1][0] is list
            ):
                payload = self.containers[entry[1][1]]
                if all(
                    issubclass(typ, int) and typ is not bool and (typ is not int or 0 <= item <= 255)
                    for _, _, (typ, item) in payload.entries.values()
                ):
                    return _WITHHELD
            live = copy(True)
            current = {_name(key): (key, item) for key, item in value.items()}
            if len(current) != len(value):
                return _WITHHELD
            merged = {}
            for key, captured in live.items():
                name = _name(key)
                entry = before.get(name)
                present = current.get(name)
                if (
                    entry is None
                    or present is None
                    or not _same_entry(entry[0], present[0])
                    or not _same_entry(entry[1], present[1])
                ):
                    merged[key] = captured
                elif name in target:
                    raw = present[1]
                    identity = id(raw)
                    if (
                        identity not in self.containers
                        and identity not in losses
                        and identity not in capture.cut
                    ):
                        normalized = capture.memo.get(identity, (raw, raw))[1]
                        if type(normalized) is dict or type(normalized) is list:
                            raw = normalized
                        if _preserved(raw, captured):
                            captured = _plain(target[name], delivered_budget, depth=depth + 1)
                    if captured is not _DROP:
                        merged[key] = captured
            if not capture.cut and not budget.cut:
                for key, item in target.items():
                    if key not in before and key not in current:
                        item = _plain(item, delivered_budget, depth=depth + 1)
                        if item is not _DROP:
                            merged[key] = item
            if _is_bytes(merged):
                return _WITHHELD
            media = any(
                _media_marker(node) for node in (before, {"type": record.marker}, target, live, merged)
            )
            return _without_payload(merged) if media else merged

        try:
            resolved = capture.resolve(custom)
            budget.origins = capture.origins
            result = byte_free(resolved, budget, merge=merge)
        finally:
            capture.live = capture.origins = capture.replacement = capture.losses = None
        merged_budget = _Budget()
        return (
            {key: value for key, value in result.items() if not _withheld(value, merged_budget)}
            if type(result) is dict
            else {}
        )


def _same_entry(before: _Entry, value: Any) -> bool:
    kind, saved = before
    return _same(saved, value) if _scalar(kind) else type(value) is kind and id(value) == saved


def _delivered_member(kind: type, target: Any, member: str | int | None) -> Any:
    if kind is list and type(target) is list and type(member) is int and member < len(target):
        return target[member]
    if kind is dict and type(target) is dict:
        return target.get(member, _DROP)
    return _DROP


def _preserved(original: Any, captured: Any) -> bool:
    if _same(original, captured) or (isinstance(original, date | time) and isinstance(captured, str)):
        return True
    if type(original) is dict and type(captured) is dict and len(original) == len(captured):
        return all(
            (name := _name(key)) in captured and _preserved(item, captured[name])
            for key, item in original.items()
        )
    if (
        (type(original) is list or type(original) is tuple)
        and type(captured) is list
        and len(original) == len(captured)
    ):
        return all(map(_preserved, original, captured))
    return False


def _respects_stripping(original: Any, captured: Any, delivered: Any) -> bool:
    if _preserved(captured, delivered):
        return True
    if (
        (type(original) is list or type(original) is tuple)
        and type(captured) is list
        and type(delivered) is list
    ):
        return len(original) == len(captured) and all(map(_respects_stripping, original, captured, delivered))
    if type(original) is dict and type(captured) is dict and type(delivered) is dict:
        for key, item in original.items():
            name = _name(key)
            if name in delivered and (
                name not in captured or not _respects_stripping(item, captured[name], delivered[name])
            ):
                return False
        return not (_media_marker(captured) and any(key in _PAYLOAD_KEYS for key in delivered))
    return _preserved(original, captured)


def _withheld(value: Any, budget: _Budget) -> bool:
    if value is _WITHHELD or not budget.take():
        return True
    if type(value) is dict:
        return any(_withheld(item, budget) for item in value.values())
    if type(value) is list:
        return any(_withheld(item, budget) for item in value)
    return False
