"""Identity records and delivered values for an observed MCP tool rule."""

from __future__ import annotations

import types
from collections.abc import Callable
from dataclasses import dataclass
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
    _without_payload,
    byte_free,
)

_WITHHELD = object()


def _handler_structured(handler: Any, budget: _Budget) -> Any:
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
        for key, value in state.items():
            if not budget.take():
                break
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


def _slot(container: Any, key: Any) -> str | int:
    return key if type(container) is list or type(key) is str else id(key)


@dataclass
class _Container:
    value: Any
    path: tuple[str | int, ...]
    member: Any
    parent: _Container | None
    under_list: bool
    entries: dict[str | int, tuple[Any, Any]]
    ambiguous: bool = False

    def unplaced(self) -> bool:
        parent: _Container | None = self
        while parent is not None:
            if parent.ambiguous:
                return True
            parent = parent.parent
        return False


class HandlerRecord:
    def __init__(self, handler: Any, result: Any) -> None:
        self.containers: dict[int, _Container] = {}
        self.delivered: Any = None
        budget = _Budget()
        structured = _handler_structured(handler, budget)
        self.fits = not budget.cut and all(
            self._visit(root, (), None, None, budget) for root in (structured, result)
        )
        if not self.fits:
            self.containers.clear()

    def _visit(
        self,
        value: Any,
        path: tuple[str | int, ...],
        member: Any,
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
        under_list = parent is not None and (parent.under_list or type(parent.value) is list)
        record = self.containers[id(value)] = _Container(value, path, member, parent, under_list, {})
        items = value.items() if kind is dict else enumerate(value)
        for key, item in items:
            if not budget.take():
                return False
            segment = _slot(value, key)
            record.entries[segment] = (key, item)
            if not self._visit(item, (*path, segment), key, record, budget):
                return False
        return True

    def at(self, record: _Container) -> Any:
        parent = record.parent
        return (
            self.delivered
            if parent is None
            else _delivered_member(parent.value, self.at(parent), record.member)
        )

    def replacement(self, source: int, key: Any, value: Any) -> Any:
        if _scalar(type(value)) or type(value) is dict or type(value) is list:
            return _NO_REPLACEMENT
        record = self.containers.get(source)
        if record is None:
            return _NO_REPLACEMENT
        entry = record.entries.get(_slot(record.value, key))
        if entry is not None and _same(entry[0], key) and entry[1] is value:
            return _delivered_member(record.value, self.at(record), key)
        return _NO_REPLACEMENT

    def unchanged(self, value: Any) -> bool:
        record = self.containers.get(id(value))
        if record is None:
            return True
        if record.unplaced() or len(value) != len(record.entries):
            return False
        items = value.items() if type(value) is dict else enumerate(value)
        for key, item in items:
            entry = record.entries.get(_slot(value, key))
            if (
                entry is None
                or not _same(entry[0], key)
                or not _same(entry[1], item)
                or not self.unchanged(item)
            ):
                return False
        return True

    def capture(self, capture: _Pass, custom: Any, delivered: Any) -> Any:
        self.delivered = delivered
        capture.live, capture.origins = {}, {}
        capture.replacement = self.replacement
        losses: set[int] = set()
        capture.losses = losses
        budget = _Budget()

        def merge(identity: int, copy: Callable[[bool], Any]) -> Any:
            record = self.containers.get(identity)
            if record is None:
                return copy(True)
            value = record.value
            target = self.at(record)
            if record.under_list or record.unplaced() or type(target) is not type(value):
                return _WITHHELD
            if type(value) is list:
                if not self.unchanged(value):
                    return _WITHHELD
                live = copy(False)
                return target if _respects_stripping(value, live, target) else _WITHHELD
            before = {_name(key): (key, item) for key, item in record.entries.values()}
            if len(before) != len(record.entries) or not before.keys() & target.keys():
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
                if entry is None or present is None or not all(map(_same, entry, present)):
                    merged[key] = captured
                elif name in target:
                    raw = present[1]
                    normalized = capture.memo.get(id(raw), (raw, raw))[1]
                    if (
                        (type(normalized) is dict or type(normalized) is list)
                        and id(raw) not in losses
                        and id(raw) not in capture.cut
                    ):
                        raw = normalized
                    if id(present[1]) in self.containers or not _preserved(raw, captured):
                        merged[key] = captured
                    else:
                        merged[key] = target[name]
            if not capture.cut and not budget.cut:
                for key, item in target.items():
                    if key not in before and key not in current:
                        merged[key] = item
            if _is_bytes(merged):
                return _WITHHELD
            return _without_payload(merged) if _media_marker(live) or _media_marker(merged) else merged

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


def _delivered_member(source: Any, target: Any, member: Any) -> Any:
    if type(source) is list and type(target) is list and member < len(target):
        return target[member]
    if type(source) is dict and type(target) is dict:
        return target.get(_name(member), _DROP)
    return _DROP


def _preserved(original: Any, captured: Any) -> bool:
    if _same(original, captured):
        return True
    if type(original) is dict and type(captured) is dict and len(original) == len(captured):
        return all(
            (name := _name(key)) in captured and _preserved(item, captured[name])
            for key, item in original.items()
        )
    if type(original) is list and type(captured) is list and len(original) == len(captured):
        return all(map(_preserved, original, captured))
    return False


def _respects_stripping(original: Any, captured: Any, delivered: Any) -> bool:
    if _preserved(original, captured) or _preserved(captured, delivered):
        return True
    if type(original) is list and type(captured) is list and type(delivered) is list:
        return len(original) == len(captured) == len(delivered) and all(
            map(_respects_stripping, original, captured, delivered)
        )
    if type(original) is dict and type(captured) is dict and type(delivered) is dict:
        for key, item in original.items():
            name = _name(key)
            if name in delivered and (
                name not in captured or not _respects_stripping(item, captured[name], delivered[name])
            ):
                return False
        return not (_media_marker(captured) and any(key in _PAYLOAD_KEYS for key in delivered))
    return False


def _withheld(value: Any, budget: _Budget) -> bool:
    if value is _WITHHELD or not budget.take():
        return True
    if type(value) is dict:
        return any(_withheld(item, budget) for item in value.values())
    if type(value) is list:
        return any(_withheld(item, budget) for item in value)
    return False
