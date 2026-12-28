"""Identity records and delivered values for an observed MCP tool rule."""

from __future__ import annotations

import types
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from itertools import islice
from typing import Any, cast
from weakref import ReferenceType, ref

from ._call_content import (
    _DROP,
    _MEDIA_KEYS,
    _MEDIA_TYPES,
    _PAYLOAD_KEYS,
    MAX_DEPTH,
    MAX_NODES,
    _Budget,
    _capture_equal,
    _is_bytes,
    _key,
    _media_marker,
    _Pass,
    byte_free,
)

_Name = str | bytes
_Slot = _Name | int
_Entry = tuple[type, Any, _Name | None]
_Visits = dict[int, tuple[int, dict[str, Any]]]
_INLINE_TEXT = 256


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


def _text(value: str) -> bytes:
    digest = sha256()
    for offset in range(0, len(value), 4096):
        digest.update(value[offset : offset + 4096].encode("utf-8", "surrogatepass"))
    return digest.digest()


class _Fingerprints:
    def __init__(self) -> None:
        self.texts: dict[int, tuple[str, bytes]] = {}

    def __call__(self, value: str) -> _Name:
        if str.__len__(value) <= _INLINE_TEXT:
            return str.__str__(value)
        identity = id(value)
        if identity not in self.texts:
            self.texts[identity] = (value, _text(str.__str__(value)))
        return self.texts[identity][1]


def _slot(kind: type, key: Any, fingerprint: _Fingerprints) -> _Slot:
    return key if kind is list else fingerprint(key) if type(key) is str else id(key)


def _entry(value: Any, fingerprint: _Fingerprints, *, key: bool = False) -> _Entry:
    kind = type(value)
    if kind is str:
        return kind, fingerprint(value), None
    name = fingerprint(value) if key and issubclass(kind, str) else None
    return kind, value if _scalar(kind) else id(value), name


@dataclass
class _Container:
    kind: type
    path: tuple[_Slot, ...]
    parent: _Container | None
    under_list: bool
    entries: dict[_Slot, tuple[_Entry, _Entry]]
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
        self.envelope: ReferenceType[Any] | None = None
        self.fits = True
        # Records reachable at report time. Others may be of freed objects, whose ids new ones can take.
        self.reached: set[int] = set()
        # Those of only plain data, held so that stays true through properties(). Holding one with an app
        # object would keep it alive past the rule's own delete, so that id is trusted unheld.
        self.held: dict[int, Any] = {}
        self.add_root(structured)

    @classmethod
    def from_envelope(cls, envelope: Any) -> HandlerRecord:
        """Observe the raw v1 result without keeping it alive until delivery."""
        record = cls(handler_structured(envelope))
        with suppress(TypeError):
            record.envelope = ref(envelope)
        return record

    def add_root(self, root: Any) -> None:
        self.fits = (
            self.fits and root is not _DROP and self._visit(root, (), None, self.budget, _Fingerprints())
        )
        if not self.fits:
            self.containers.clear()

    def _visit(
        self,
        value: Any,
        path: tuple[_Slot, ...],
        parent: _Container | None,
        budget: _Budget,
        fingerprint: _Fingerprints,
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
            segment = _slot(kind, key, fingerprint)
            record.entries[segment] = (_entry(key, fingerprint, key=True), _entry(item, fingerprint))
            if not self._visit(item, (*path, segment), record, budget, fingerprint):
                return False
        return True

    def at(
        self,
        root: Any,
        record: _Container,
        long_names: dict[int, dict[_Name, str]],
        fingerprint: _Fingerprints,
    ) -> Any:
        parent = record.parent
        if parent is None:
            return root
        target = self.at(root, parent, long_names, fingerprint)
        return self.field(target, _saved_name(parent.entries[record.path[-1]][0]), long_names, fingerprint)

    @staticmethod
    def field(
        target: Any, name: _Name | None, long_names: dict[int, dict[_Name, str]], fingerprint: _Fingerprints
    ) -> Any:
        if type(target) is dict:
            if isinstance(name, bytes):
                if id(target) not in long_names:
                    long_names[id(target)] = {
                        token: key for key in target if isinstance(token := fingerprint(key), bytes)
                    }
                name = long_names[id(target)].get(name)
            return target.get(name, _DROP)
        return _DROP

    def pin(self, root: Any, memo: dict[int, tuple[Any, Any]] | None) -> dict[int, Any]:
        """Pin live containers; after a user gate, an ID alone cannot prove a child survived."""
        pins: dict[int, Any] = {}
        budget, fingerprint = _Budget(), _Fingerprints()
        self._pin(root, (), pins, budget, fingerprint, memo, set())
        if self.envelope is not None and (envelope := self.envelope()) is not None:
            self._pin(handler_structured(envelope), (), pins, budget, fingerprint, memo, set())
        return pins

    def known(self, value: Any, fingerprint: _Fingerprints) -> _Container | None:
        """This object's record.

        A new object can take a freed one's id, so a record the report didn't reach applies only to an
        object that still shares a key or an item with it.
        """
        record = self.containers.get(id(value))
        if record is None or record.kind is not type(value):
            return None
        if id(value) in self.reached:
            return record
        if record.kind is dict:
            shared = any(
                _slot(dict, key, fingerprint) in record.entries
                for key in islice(cast(dict[Any, Any], value), MAX_NODES)
            )
        else:
            shared = any(
                index in record.entries and _same_entry(record.entries[index][1], item, fingerprint)
                for index, item in enumerate(islice(cast(list[Any], value), MAX_NODES))
            )
        return record if shared else None

    def _pin(
        self,
        value: Any,
        path: tuple[_Slot, ...],
        pins: dict[int, Any],
        budget: _Budget,
        fingerprint: _Fingerprints,
        memo: dict[int, tuple[Any, Any]] | None,
        seen: set[int],
    ) -> bool:
        """Whether ``value`` holds only plain data."""
        identity = id(value)
        record = self.containers.get(identity)
        kind = type(value)
        if record is None or record.kind is not kind:
            return False
        if identity in seen:
            return identity in self.held
        seen.add(identity)
        self.reached.add(identity)
        if record.path == path and (
            memo is None or ((captured := memo.get(identity)) is not None and captured[0] is value)
        ):
            pins[identity] = value
        items = value.items() if kind is dict else enumerate(value)
        plain = True
        for key, item in items:
            if not budget.take():
                return False
            if _scalar(type(item)) or type(item) is bytes:
                continue
            segment = _slot(kind, key, fingerprint) if id(item) in self.containers else None
            if segment is None or not self._pin(
                item, (*path, segment), pins, budget, fingerprint, memo, seen
            ):
                plain = False
        if plain:
            self.held[identity] = value
        return plain

    def capture(self, capture: _Pass, custom: Any, delivered: Callable[[], Any], pins: dict[int, Any]) -> Any:
        long_names: dict[int, dict[_Name, str]] = {}
        visits: _Visits = {}
        fingerprint = _Fingerprints()
        opaque: dict[int, tuple[_Container, _Name | None] | None] = {}
        for container in self.containers.values():
            for key, (kind, identity, _) in container.entries.values():
                if not _scalar(kind) and identity not in self.containers:
                    if identity in opaque or container.kind is not dict or container.under_list:
                        opaque[identity] = None
                    else:
                        opaque[identity] = (container, _saved_name(key))

        @cache
        def detached() -> Any:
            position = _Budget()
            position.charge_buffers = True
            return byte_free(delivered(), position)

        def delivery(identity: int, depth: int, remaining: int) -> tuple[Any, int]:
            record = self.containers.get(identity)
            if record is not None and not record.under_list:
                full = self.at(detached(), record, long_names, fingerprint)
                target = delivered() if record.parent is None else full
            elif (leaf := opaque.get(identity)) is not None and not leaf[0].unplaced():
                parent, name = leaf
                full = target = self.field(
                    self.at(detached(), parent, long_names, fingerprint), name, long_names, fingerprint
                )
            else:
                return _DROP, remaining
            position = _Budget()
            position.charge_buffers = True
            position.left = min(position.left, remaining)
            return (full, byte_free(target, position, depth=depth)), position.left

        def intersect(value: Any, target: Any, copy: Callable[[bool], Any]) -> Any:
            record = self.known(value, fingerprint)
            if record is None:
                # An exact container is never opaque: its id was a freed object's.
                if id(value) in opaque and type(value) is not dict and type(value) is not list:
                    if target is _DROP:
                        return _DROP
                    live = copy(False)
                    return live if _capture_equal(live, target[1]) else _DROP
                return copy(True)
            if record.under_list:
                return _DROP
            full, bounded = target
            return self.match(record, value, copy(False), full, bounded, visits, fingerprint, pins)

        capture.live, capture.origins = {}, {}
        recorded = set(self.containers).union(opaque)
        if self.envelope is not None and (envelope := self.envelope()) is not None:
            recorded.add(id(envelope))
        capture.recorded = recorded
        capture.mapping_visits = visits
        budget = _Budget()
        budget.delivery = delivery
        try:
            resolved = capture.resolve(custom)
            hidden = self.rule_texts(capture.origins or {}, visits, fingerprint)
            budget.origins = capture.origins
            matched = byte_free(resolved, budget, intersect=intersect)
            return self.guard(matched, hidden, detached, fingerprint)
        finally:
            capture.live = capture.origins = None
            capture.recorded = None
            capture.mapping_visits = None

    def rule_texts(
        self, origins: dict[int, tuple[Any, int]], visits: _Visits, fingerprint: _Fingerprints
    ) -> set[_Name]:
        """Recorded strings the rule deleted or changed in handler containers its output reaches."""
        texts: set[_Name] = set()
        removed: list[tuple[type, Any]] = []
        seen: set[int] = set()
        for pair, identity in origins.values():
            record = self.known(pair[1], fingerprint) if pair is not None else None
            if pair is None or record is None or identity in seen:
                continue
            seen.add(identity)
            raw: Any = pair[1]
            if record.kind is list:
                current = {index: raw[index] for index in record.entries if cast(int, index) < len(raw)}
            else:  # past what the walk visited counts as changed
                visited = visits.get(identity, (0, {}))[0]
                current = {_slot(dict, key, fingerprint): item for key, item in islice(raw.items(), visited)}
            for segment, (_, entry) in record.entries.items():
                if segment not in current or not _same_entry(entry, current[segment], fingerprint):
                    removed.append(entry[:2])
        seen.clear()
        while removed:  # a deleted or replaced child takes every string recorded beneath it
            kind, saved = removed.pop()
            if kind is str:
                texts.add(saved)
            elif (
                (child := self.containers.get(saved)) is not None and child.kind is kind and saved not in seen
            ):
                seen.add(saved)
                removed.extend(entry[:2] for _, entry in child.entries.values())
        return texts

    def guard(
        self, output: Any, hidden: set[_Name], delivered: Callable[[], Any], fingerprint: _Fingerprints
    ) -> Any:
        """Leave out strings the rule took out of handler values, or the client received nowhere."""
        handler = {
            entry[1]
            for record in self.containers.values()
            for _, entry in record.entries.values()
            if entry[0] is str
        }

        @cache
        def received() -> set[_Name]:
            texts: set[_Name] = set()
            pending = [delivered()]
            while pending:
                value = pending.pop()
                if isinstance(value, str):
                    texts.add(fingerprint(value))
                elif type(value) is dict or type(value) is list:
                    pending.extend(value.values() if type(value) is dict else value)
            return texts

        def keep(value: Any) -> Any:
            if isinstance(value, str):
                text = fingerprint(value)
                return _DROP if text in hidden or (text in handler and text not in received()) else value
            if type(value) is dict:
                return {key: out for key, item in value.items() if (out := keep(item)) is not _DROP}
            if type(value) is list:
                return [out for item in value if (out := keep(item)) is not _DROP]
            return value

        return keep(output) if type(output) is dict else output

    def match(
        self,
        record: _Container,
        value: Any,
        live: Any,
        full: Any,
        target: Any,
        visits: _Visits,
        fingerprint: _Fingerprints,
        pins: dict[int, Any],
    ) -> Any:
        if record.unplaced():
            return _DROP
        verified = pins.get(id(value)) is value
        if type(value) is list and record.kind is list:
            if (
                type(full) is not list
                or type(target) is not list
                or not len(value) == len(live) == len(full) == len(target)
            ):
                return _DROP
            items = [
                self.member(
                    record,
                    index,
                    raw,
                    captured,
                    whole,
                    delivered,
                    visits,
                    fingerprint,
                    pins,
                    verified=verified,
                )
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
        before = {_saved_name(key) for key, _ in record.entries.values()}
        if (record.parent is not None or before) and not any(fingerprint(key) in before for key in full):
            return _DROP
        current = {}
        visited, resolved = visits.get(id(value), (0, {}))
        unknown = visited < len(value)
        for key, raw in islice(value.items(), visited):
            name = _name(key)
            if name is None:
                unknown = True
            elif name in target:
                current[name] = (key, raw)
        matched = {}
        for key, captured in live.items():
            name = str.__str__(key)
            if name in current and name in target and name in full:
                key, raw = current[name]
                item = self.member(
                    record,
                    key,
                    raw,
                    captured,
                    full[name],
                    target[name],
                    visits,
                    fingerprint,
                    pins,
                    verified=verified,
                )
                if item is not _DROP:
                    matched[name] = item
        if verified and None not in before and not unknown:
            media = _media_marker(resolved)
            recorded_type = record.entries.get("type")
            if recorded_type is not None and recorded_type[1][0] is str:
                media |= recorded_type[1][1] in _MEDIA_TYPES
            media |= not _MEDIA_KEYS.isdisjoint(before)
            stripped = {
                entry[1]
                for key, entry in record.entries.values()
                if media and _saved_name(key) in _PAYLOAD_KEYS and entry[0] is str
            }
            for name, item in target.items():
                if name not in full or fingerprint(name) in before or name in current:
                    continue
                if name == "data" and _is_bytes({"type": resolved.get("type"), "data": item}):
                    return _DROP
                if isinstance(item, str) and fingerprint(item) in stripped:
                    continue
                if not (media and name in _PAYLOAD_KEYS):
                    matched[name] = item
        return matched

    def member(
        self,
        record: _Container,
        key: Any,
        raw: Any,
        live: Any,
        full: Any,
        target: Any,
        visits: _Visits,
        fingerprint: _Fingerprints,
        pins: dict[int, Any],
        *,
        verified: bool,
    ) -> Any:
        segment = _slot(record.kind, key, fingerprint)
        entry = record.entries.get(segment)
        if (
            verified
            and entry is not None
            and _scalar(type(raw))
            and _same(raw, live)
            and _same_entry(entry[0], key, fingerprint)
            and _same_entry(entry[1], raw, fingerprint)
        ):
            return target
        child = self.known(raw, fingerprint)
        if child is not None:
            if child.unplaced() or (child.under_list and record.kind is not list and not record.under_list):
                return _DROP
            if child.path == (*record.path, segment):
                return self.match(child, raw, live, full, target, visits, fingerprint, pins)
        return live if _capture_equal(live, target) else _DROP


def _saved_name(entry: _Entry) -> _Name | None:
    kind, value, name = entry
    if kind is str:
        return cast(_Name, value)
    return name if name is not None else _name(value) if _scalar(kind) else None


def _same_entry(before: _Entry, value: Any, fingerprint: _Fingerprints) -> bool:
    kind, saved, _ = before
    if type(value) is not kind:
        return False
    if type(value) is str:
        return fingerprint(value) == cast(_Name, saved)
    return _same(saved, value) if _scalar(kind) else id(value) == saved
