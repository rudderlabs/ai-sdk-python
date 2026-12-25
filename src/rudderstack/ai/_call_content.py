"""Per-call content of ``ai_llm_response_received``.

Input messages, output text and requested tool calls in the OpenTelemetry GenAI shapes. Opt-in:
``emit_llm_calls`` and ``capture_content``.
"""

from __future__ import annotations

import contextvars
import copy
import gc
import inspect
import json
import logging
import re
import sys
import types
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, field, fields, is_dataclass, replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from hashlib import blake2b
from itertools import compress, islice, repeat
from operator import is_, not_
from typing import Any
from weakref import ReferenceType, ref

from ._redact import MAX_CHARS, mask_builtin, mask_value

logger = logging.getLogger("rudderstack.ai")

GenAiMessage = dict[str, Any]
GenAiPart = dict[str, Any]
GenAiToolCall = dict[str, Any]
CallContent = dict[str, Any]
"""Masked content keyed as sent: ``input_messages``, ``input_truncated``, ``output_text``, ..."""


def parse_tool_value(value: Any) -> Any:
    """A JSON-encoded tool argument or result, parsed; anything else as is."""
    if not isinstance(value, str):
        return value

    def reject(_: str) -> Any:  # NaN and Infinity are not JSON
        raise ValueError

    try:
        return json.loads(value, parse_constant=reject)
    except (ValueError, RecursionError):
        return value


def _bytes(value: Any) -> int:
    dumped = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    return len(dumped.encode(errors="backslashreplace"))  # a lone surrogate counts as its escape, as in Node


_NULL: Any = object()  # serializer null, including failure; preserves an argument placeholder
_DROP: Any = object()  # a value that is not sent: native bytes, a cycle, too deep, or a map with odd keys
MAX_DEPTH = 64
MAX_NODES = 100_000
"""Values one captured value keeps, counted depth-first per place: shared references count each time."""
MAX_SOURCE_NODES = MAX_NODES * MAX_DEPTH
_MAX_HOLD_STEPS = 3_000  # a few milliseconds of looking for saved containers
"""Values the provider responses a captured value's projections read may hold together."""
_BYTES = (bytes, bytearray, memoryview)
# Runtime machinery, not data: left out like a function, never walked (a module reaches sys.modules).
_OPAQUE = (
    types.ModuleType,
    types.FrameType,
    types.CodeType,
    types.TracebackType,
    types.GeneratorType,
    types.CoroutineType,
    types.AsyncGeneratorType,
)
# Their referents are module globals and classes, not argument values.
_UNWALKED = (*_OPAQUE, types.FunctionType, types.MethodType, types.BuiltinFunctionType)


@dataclass(frozen=True, slots=True)
class _ArgumentOutput:
    identity: int
    value: Any
    witness: ReferenceType[Any] | None
    cost: int


_ArgumentSeeds = dict[int, _ArgumentOutput]
_ATOMS = frozenset((str, int, float, bool, type(None), bytes, bytearray))
_ATOM_IDS = frozenset(map(id, _ATOMS))  # asked by identity: hashing a type runs its metaclass
_ByteFingerprint = tuple[int, bytes | None]
_BASE64_URL = str.maketrans("+/", "-_")


def _byte_hash(value: memoryview) -> bytes:
    return blake2b(value, digest_size=16).digest()


def _base64_text(value: str) -> str:
    return value.rstrip("=").translate(_BASE64_URL)


@dataclass(slots=True)
class _ArgumentRestrictions:
    maps: dict[int, bool] = field(default_factory=dict)
    hidden_text: set[int] = field(default_factory=set)
    hidden_bytes: set[_ByteFingerprint] = field(default_factory=set)
    identities: dict[int, int] = field(default_factory=dict)
    removed: bool = False
    cut: bool = False  # the snapshot left containers out
    saved: dict[int, Any] = field(default_factory=dict)  # source container id -> its captured copy
    held: dict[int, Any] | None = None  # saved containers found again, so their ids are still theirs
    walk_cut: bool = False  # the walk that fills ``held`` stopped short

    def __bool__(self) -> bool:
        return bool(self.removed or self.maps)


def _argument_value(value: Any) -> Any:
    while type(value) is _ArgumentOutput:
        value = value.value
    return value


def _is_pydantic_model(value: Any) -> bool:
    module = sys.modules.get("pydantic.main")
    return module is not None and any(base is module.BaseModel for base in type(value).__mro__)


class _Budget:
    """What one captured value may still keep: the root counts itself, then each value a walk reaches."""

    def __init__(self, values: int = MAX_NODES) -> None:
        self.left = values - 1
        self.cut = False  # set once a value didn't fit
        self.buffers: dict[int, bool] | None = None
        self.origins: dict[int, tuple[Any, int]] | None = None
        self.copies: dict[int, tuple[Any, int, Any, Any]] = {}
        self.stripped: dict[int, bool] | None = None
        self.sticky: dict[int, bool] | None = None
        self.hidden_text: set[int] | None = None
        self.hidden_bytes: set[_ByteFingerprint] | None = None
        self.fingerprinted: dict[int, Any] = {}
        self.uris: dict[int, str] = {}  # data URIs whose body is indexed
        self.recorded: dict[int, Any] | None = None
        self.held: dict[int, Any] = {}
        self.walk_cut = False
        self.cut_snapshot = False  # a container without a snapshot may be one the capture left out
        self.returned: int | None = None  # the mapping the rule returned
        self.snapshot_identities: dict[int, int] = {}
        self.identities: dict[int, int] | None = None
        self.restrictions: _ArgumentRestrictions | None = None
        self.snapshot_copies: dict[tuple[int, int], tuple[Any, int]] | None = None
        self.in_arguments = False
        self.delivery: Callable[[int, int, int], tuple[Any, int]] | None = None
        self.charge_buffers = False
        self.opaque_seeds: _ArgumentSeeds | None = None

    def remember(self, source: Any, copy: Any, depth: int, before: int) -> None:
        if self.origins is not None and (origin := self.origins.get(id(source))) is not None:
            target = _DROP
            if self.delivery is not None:
                target, remaining = self.delivery(origin[1], depth, before)
                self.left = min(self.left, remaining)
            if copy is not None:
                self.copies[id(copy)] = (
                    None if self.stripped is not None else copy,
                    origin[1],
                    origin[0][1] if origin[0] is not None else None,
                    target,
                )

    def stripped_map(self, source: Any, *, drop: bool = False) -> None:
        if (
            self.stripped is not None
            and self.origins is not None
            and (origin := self.origins.get(id(_argument_value(source)))) is not None
        ):
            self.stripped[origin[1]] = drop or self.stripped.get(origin[1], False)

    def drops(self, value: Any) -> bool:
        if self.sticky is not None and self.origins is not None:
            origin = self.origins.get(id(value))
            return origin is not None and self.sticky.get(origin[1], False)
        return False

    def seen_payload(self, value: Any) -> bool:
        """Whether this object was already indexed; kept for the capture so its id stays unique."""
        if id(value) in self.fingerprinted:
            return True
        self.fingerprinted[id(value)] = value
        return False

    def hide_payload(self, value: Any, *, detached: bool = False) -> None:
        """Index already captured payload values without keeping their app containers alive."""
        if self.stripped is None or self.hidden_text is None:
            return
        pending = [_argument_value(value)]
        while pending:
            item = _argument_value(pending.pop())
            if isinstance(item, str):
                if str.__len__(item) <= MAX_CHARS and not self.seen_payload(item):
                    text = str.__str__(item)
                    self.hidden_text.add(hash(text))
                    self.hidden_text.add(hash(_base64_text(text)))
            elif type(item) is list or type(item) is dict:
                if self.seen_payload(item):  # one object at many places is indexed once
                    continue
                identity = id(item)
                if detached and (copy := self.copies.get(identity)) is not None:
                    self.stripped[copy[1]] = True
                elif not detached:
                    self.stripped_map(item, drop=True)
                if not isinstance(item, list):
                    pending.extend(item.values())
                elif len(item) <= MAX_CHARS and (run := _byte_run(item)) is not None:
                    self.hide_bytes(run)
                elif not _exact_ints(item):  # a longer run is past the cap, and ints hold nothing else
                    pending.extend(item)

    def hide_bytes(self, value: bytes | bytearray | memoryview) -> None:
        if self.hidden_bytes is None or self.stripped is None:
            return
        if self.restrictions is not None:
            self.restrictions.removed = True
        kind = type(value)
        if kind is not bytes and kind is not bytearray and kind is not memoryview:
            return
        if (kind is bytes or kind is bytearray) and len(value) > MAX_CHARS:
            return
        if self.seen_payload(value):
            return
        try:
            view = memoryview(value)
        except ValueError:
            return
        with view:
            if not 0 < view.nbytes <= MAX_CHARS:
                return
            if not view.c_contiguous:
                self.hidden_bytes.add((view.nbytes, None))
                return
            with view.cast("B") as data:
                self.hidden_bytes.add((len(data), _byte_hash(data)))

    def is_bytes(self, v: Any) -> bool:
        """:func:`_is_bytes`, scanning a shared ``Buffer`` data list once rather than at every place."""
        v = _argument_value(v)
        data = _buffer_data(v)
        if not isinstance(data, list):
            return isinstance(v, _BYTES)
        if self.buffers is None:
            self.buffers = {}
        if id(data) not in self.buffers:
            self.buffers[id(data)] = all(_is_byte(_argument_value(n)) for n in data)
        return self.buffers[id(data)]

    def take(self, values: int = 1) -> bool:
        """Count more values; ``False`` once they don't fit, so the walk stops and leaves the rest out."""
        if self.left < values:
            self.left, self.cut = 0, True
            return False
        self.left -= values
        return True


def _exact_ints(items: list[Any]) -> bool:
    return all(map(is_, map(type, items), repeat(int)))


def _byte_run(items: list[Any]) -> bytes | None:
    """The bytes a list of byte values spells, else ``None``."""
    if not items:
        return None
    if not _exact_ints(items):
        items = [_argument_value(n) for n in items]
        if not all(isinstance(n, int) and type(n) is not bool for n in items):
            return None
        items = [int.__int__(n) for n in items]
    try:
        return bytes(items)
    except ValueError:  # out of a byte's range
        return None


def _key(value: Any) -> str | None:
    """Primitive mapping keys with JavaScript String() spelling."""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value:
            return "NaN"
        if abs(value) == float("inf"):
            return "Infinity" if value > 0 else "-Infinity"
        if value == 0:
            return "0"
        text = repr(value)
        if 1e-6 <= abs(value) < 1e21:
            return (
                format(Decimal(text), "f").rstrip("0").rstrip(".")
                if "." in format(Decimal(text), "f")
                else format(Decimal(text), "f")
            )
        if "e" in text:
            mantissa, exponent = text.split("e")
            exp = int(exponent)
            return f"{mantissa.removesuffix('.0')}e{'+' if exp >= 0 else ''}{exp}"
        return text
    return None


class Projection:
    """Defer a content projection until the report's capture point."""

    def __init__(self, value: Any, project: Callable[[Any], Any], *, fallback: Any = _DROP) -> None:
        self.value, self.project, self.fallback = value, project, fallback


class _RunningSerializer:
    """A re-entry marker that expires even in contexts copied by app code."""

    def __init__(self, key: int) -> None:
        self.key, self.active = key, True


_running: contextvars.ContextVar[tuple[_RunningSerializer, ...]] = contextvars.ContextVar(
    "capture_serializers", default=()
)


class _Pass:
    """Identity memo owned by one report, including a provider call's handoff and completion."""

    def __init__(self, *, aliases: bool = False, portable: bool = True) -> None:
        self.aliases = aliases
        self.portable = portable
        self.memo: dict[int, tuple[Any, Any]] = {}
        self.path: set[int] = set()
        self.serialized: set[int] = set()
        self.budget = _Budget()
        self.sources: _Budget | None = None  # made when a root first projects
        self.nesting = 0
        self.whole = False  # see :func:`_uncut`
        self.cut: set[int] = set()  # containers this root's budget cut short: never memoised
        self.media_cut = False  # the root's own serialized map was media the budget cut, its marker maybe too
        self.truncated = False  # sticky for the report: a memo can hand back what an earlier root cut
        self.dumped: dict[int, tuple[Any, Any]] = {}  # their serializer output, so it runs once per report
        self.origins: dict[int, tuple[Any, int]] | None = None
        self.live: dict[int, tuple[Any, Any]] | None = None
        self.recorded: Set[int] | None = None
        self.mapping_visits: dict[int, tuple[int, dict[str, Any]]] | None = None
        self.stripped: dict[int, bool] | None = None
        self.alias: tuple[Any, Callable[[], Any]] | None = None
        self.kept_seeds: set[int] = set()
        self.track_argument_outputs = False
        self.argument_outputs: _ArgumentSeeds | None = None
        self.argument_seed: tuple[Any, _ArgumentSeeds, bool] | None = None

    def clear(self) -> None:
        """Release the app identities and detached outputs when the report completes."""
        self.memo.clear()
        self.serialized.clear()
        self.dumped.clear()

    def resolve(self, value: Any, depth: int = 0) -> Any:
        if not self.nesting:
            self.budget = whole_budget() if self.whole else _Budget()  # each root has its own
            self.sources = None
            self.cut.clear()
            self.media_cut = False
        self.nesting += 1
        try:
            return self._resolve(value, depth)
        except BaseException as exc:
            from ._errors import report

            report("internal", "content.capture", exc)
            self.serialized.add(id(value))
            resolved = self._argument_output(value, _NULL, 0)
            self.memo[id(value)] = (value, resolved)
            return resolved
        finally:
            self.nesting -= 1

    def _resolve(self, value: Any, depth: int = 0) -> Any:
        if value is _NULL:
            return _NULL
        key = id(value)
        plain_map = type(value) is dict
        mapping = plain_map
        live = self.live is not None and (plain_map or type(value) is list) and key not in self.kept_seeds
        memo = self.live if live and self.live is not None else self.memo
        model_seed = None
        if self.argument_seed is not None and (seed := self.argument_seed[1].get(key)) is not None:
            if depth >= MAX_DEPTH or key in self.path:
                return _DROP
            root, _, has_result = self.argument_seed
            verified = seed.witness is not None and seed.witness() is value
            in_arguments = id(root) in self.path
            if seed.value is _NULL or seed.value is None:
                if (
                    (current := self.memo.get(key)) is not None
                    and current[0] is value
                    and key in self.serialized
                ):
                    return current[1]
                if not has_result or not verified or value is root or in_arguments:
                    return seed.value
            else:
                if seed.value is not _DROP and (value is root or verified):
                    if in_arguments:
                        return seed.value
                    if (current := memo.get(key)) is not None and current[0] is value:
                        return current[1]
                if not verified or seed.value is _DROP or not _is_pydantic_model(value):
                    self.budget.take(seed.cost)
                    return _DROP
                model_seed = seed
        if key in memo:
            return memo[key][1]
        if not live and self.alias is not None and value is not None and value is self.alias[0]:
            alias, self.alias = self.alias, None
            try:
                resolved = self.resolve(alias[1]())
            finally:
                self.alias = alias
            self.memo[key] = (value, resolved)
            return resolved
        if isinstance(value, Projection):
            # The provider response a projection reads has its own, larger budget, shared by the root's
            # projections; only what it projects counts against the root's.
            if self.sources is None:
                self.sources = _Budget(MAX_SOURCE_NODES)
            budget, self.budget = self.budget, self.sources
            try:
                resolved = self.resolve(value.value, depth)
            finally:
                self.budget = budget
            projected = (
                value.fallback
                if value.fallback is not _DROP and id(value.value) not in self.serialized
                else value.project(resolved)
            )
            return self.resolve(projected, depth)
        if value is None or isinstance(value, str | bool | int | float | bytes | bytearray | memoryview):
            return value
        if isinstance(value, datetime | date | time | Decimal):
            return value
        if any(marker.key == key and marker.active for marker in _running.get()):
            return _NULL
        if key in self.path or depth >= MAX_DEPTH:
            self.truncated = self.truncated or depth >= MAX_DEPTH
            return _DROP
        if isinstance(value, _OPAQUE):  # before model_dump: a module's attribute is not its serializer
            return _DROP
        self.path.add(key)
        try:
            dump = getattr(value, "model_dump", None)
            if model_seed is not None and not callable(dump):
                self.budget.take(model_seed.cost)
                return _DROP
            legacy = not callable(dump) and isinstance(getattr(type(value), "__fields__", None), Mapping)
            if callable(dump) or legacy:
                before = self.budget.left
                if (
                    self.recorded is not None
                    and key not in self.dumped
                    and not self.recorded.isdisjoint(self.path)
                ):
                    return _DROP
                self.serialized.update(self.path)
                marker = _RunningSerializer(key)
                token = _running.set((*_running.get(), marker))
                try:
                    options: dict[str, Any] = {"by_alias": True, "exclude_none": True} if self.aliases else {}
                    if key in self.dumped:
                        state = self.dumped[key][1]
                    elif callable(dump):
                        options.update(mode="python", warnings=False)
                        try:
                            parameters: Mapping[str, inspect.Parameter] = inspect.signature(dump).parameters
                        except (ValueError, TypeError):
                            parameters = {}
                        if parameters and not any(p.kind == p.VAR_KEYWORD for p in parameters.values()):
                            options = {k: v for k, v in options.items() if k in parameters}
                        elif not parameters:
                            options = {}
                        state = dump(**options)
                    else:
                        state = value.dict(**options)
                    resolved = self.resolve(state, depth)
                    if key in self.cut:
                        self.dumped[key] = (value, state)
                    if resolved is _DROP or resolved is None:
                        resolved = _NULL
                except BaseException:
                    resolved = _NULL
                finally:
                    marker.active = False
                    _running.reset(token)
                if model_seed is not None:
                    detached = byte_free(resolved)
                    if not _capture_equal(detached, model_seed.value):
                        self.budget.take(max(0, model_seed.cost - (before - self.budget.left)))
                        resolved = _argument_snapshot(detached, model_seed.value, {}, {}, selected=True)
                resolved = self._argument_output(value, resolved, before - self.budget.left)
            elif isinstance(value, Mapping):
                mapping = True
                resolved = {}
                visited = 0
                unresolved_marker = False
                for k, v in value.items():
                    if not self.budget.take():
                        self.cut.update(self.path)
                        self.truncated = True
                        break
                    visited += 1
                    if not self.portable and (isinstance(k, bool) or not isinstance(k, str | int)):
                        return _DROP
                    key_text = _key(k) if self.portable else str(k)
                    if key_text is None:
                        continue
                    marker_seed = (
                        self.argument_seed[1].get(id(v))
                        if key_text == "type" and self.argument_seed is not None
                        else None
                    )
                    prior = marker_seed.value if marker_seed is not None else _DROP
                    if (prior is _NULL or prior is None) and id(v) not in self.serialized:
                        item = prior
                    else:
                        item = self.resolve(v, depth + 1)
                    if marker_seed is not None and self.argument_seed is not None:
                        if item is _DROP or item is _NULL or item is None:
                            unresolved_marker = True
                            if id(self.argument_seed[0]) not in self.path:
                                continue
                        elif type(prior) is str and (prior in _MEDIA_TYPES or prior == "Buffer"):
                            unresolved_marker |= not (
                                type(item) is str and (item in _MEDIA_TYPES or item == "Buffer")
                            )
                    if item is not _DROP:
                        resolved[key_text] = item
                    elif self.argument_seed is not None and key_text in _MEDIA_KEYS:
                        unresolved_marker = True
                if self.mapping_visits is not None and self.recorded is not None and key in self.recorded:
                    self.mapping_visits[key] = (visited, resolved)
                if key in self.cut and _is_media(value):
                    if self.stripped is not None:
                        self.stripped.setdefault(key, False)
                    resolved = _without_payload(resolved)
                    self.media_cut = self.media_cut or depth == 0
                if unresolved_marker:
                    resolved = _without_payload(resolved)
            elif isinstance(value, Sequence | set | frozenset):
                resolved = []
                for v in value:
                    if not self.budget.take():
                        self.cut.update(self.path)
                        self.truncated = True
                        break
                    item = self.resolve(v, depth + 1)
                    if item is not _DROP:
                        resolved.append(item)
                    elif (
                        self.portable
                        and not isinstance(v, _BYTES)
                        and id(v) not in self.path
                        and depth + 1 < MAX_DEPTH
                    ):
                        resolved.append(None)
            else:
                state = _object_state(
                    value,
                    omit_missing=self.argument_seed is not None and id(self.argument_seed[0]) in self.path,
                )
                resolved = self.resolve(state, depth) if state is not _DROP else _DROP
                mapping = type(resolved) is dict
            if self.origins is not None and (
                mapping
                or (self.alias is not None and type(value) is list)
                or (self.alias is None and type(resolved) is list)
                or (self.recorded is not None and key in self.recorded and type(resolved) is list)
            ):
                output = _argument_value(resolved)
                self.origins[id(output)] = ((output, value) if self.live is not None else None, key)
            if key not in self.cut:
                memo[key] = (value, resolved)
            return resolved
        finally:
            self.path.remove(key)

    def _argument_output(self, value: Any, resolved: Any, cost: int) -> Any:
        if not self.track_argument_outputs or type(value) is dict or type(value) is list:
            return resolved
        try:
            witness = ref(value)
        except TypeError:
            witness = None
        identity = id(value)
        output = _ArgumentOutput(identity, resolved, witness, cost)
        if self.argument_outputs is not None:
            fallback = _NULL if resolved is _NULL else _DROP
            self.argument_outputs.setdefault(identity, replace(output, value=fallback))
        return output


def _uncut(capture: _Pass, value: Any) -> Any:
    """``value`` resolved as main resolved it, for a field that isn't captured content (:func:`whole_budget`).

    The pass's memo and kept serializer outputs are reused, so this is a lookup when nothing was cut and
    no app serializer runs twice.
    """
    capture.whole = True
    try:
        return capture.resolve(value)
    finally:
        capture.whole = False


def _whole_result(capture: _Pass, source: Any, result: Any) -> Any:
    """The result as main resolved it, for its size, with the projection seed for ``result`` set aside."""
    seeded = capture.memo.pop(id(result), None)
    try:
        return _uncut(capture, source)
    finally:
        if seeded is not None:
            capture.memo[id(result)] = seeded


def whole_budget() -> _Budget:
    """The budget of a field that isn't captured content: it is main's value wherever main's work fits."""
    return _Budget(MAX_SOURCE_NODES)


def release_call_capture(details: dict[str, Any]) -> None:
    """Drop a provider report's handoff memo, including references held by scope copies."""
    capture = details.pop("content_capture", None)
    if capture is not None:
        capture.clear()


def capture_value(
    value: Any,
    project: Callable[[Any], Any] | None = None,
    *,
    capture: _Pass | None = None,
    budget: _Budget | None = None,
    restrictions: _ArgumentRestrictions | None = None,
    opaque_seeds: _ArgumentSeeds | None = None,
) -> Any:
    """Serialize once per identity, project, then detach and strip bytes in one report."""
    capture = capture or _Pass()
    capture.stripped = restrictions.maps if restrictions is not None else None
    capture.argument_outputs = opaque_seeds
    try:
        resolved = capture.resolve(value)
    finally:
        capture.stripped = None
        capture.argument_outputs = None
    if resolved is _DROP:
        return None
    if project is not None:
        resolved = project(resolved)
    if restrictions is not None:
        budget = budget or _Budget()
        restrictions.removed |= bool(restrictions.maps)
        budget.restrictions = restrictions
        budget.returned = id(value)  # the caller's wrapper, not an argument container
        budget.identities = restrictions.identities
        budget.snapshot_copies = {}
        budget.origins, budget.stripped = capture.origins, restrictions.maps
        budget.hidden_text = restrictions.hidden_text
        budget.hidden_bytes = restrictions.hidden_bytes
    if opaque_seeds is not None:
        budget = budget or _Budget()
        budget.opaque_seeds = opaque_seeds
    detached = byte_free(resolved, budget)
    if restrictions is not None and budget is not None:
        restrictions.cut |= budget.cut or capture.truncated
    return detached


def hold_containers(restrictions: _ArgumentRestrictions, snapshot: Any, arguments: Any, result: Any) -> None:
    """Hold the saved containers the arguments or the result still reach, so their ids stay theirs.

    One freed or not reached may share its id with a new object, so it is checked only while the two
    still share a key or an item. After a walk that stopped short, every id match is checked: a reused
    id then loses values, where a missed container would send them.
    """
    saved, held = restrictions.saved, {id(arguments): arguments}
    saved[id(arguments)] = snapshot
    restrictions.held = held
    try:
        # Breadth first and briefly: the app's containers are near the top, but it may link to any graph.
        pending, seen = [arguments, result], set[int]()
        steps, scan = _MAX_HOLD_STEPS, 10 * _MAX_HOLD_STEPS  # containers to visit, values to look at
        for item in pending:  # grows while it is walked
            kind = type(item)
            if id(kind) in _ATOM_IDS or id(item) in seen or issubclass(kind, (type, *_UNWALKED)):
                continue
            seen.add(id(item))
            if id(item) in saved and issubclass(kind, (dict, list, tuple)):
                held[id(item)] = item
            # What the object holds, without running its code: app values keep containers too.
            if issubclass(kind, dict):
                children: Any = dict.values(item)
            else:
                children = item if kind is list or kind is tuple else gc.get_referents(item)
            looked = list(islice(children, scan))
            scan -= len(looked)
            # Scalars cost no step, so a long list of numbers can't use up the visits.
            nested = list(
                compress(looked, map(not_, map(_ATOM_IDS.__contains__, map(id, map(type, looked)))))
            )
            pending.extend(nested[:steps])
            if len(looked) < len(children) or len(nested) > steps:
                restrictions.walk_cut = True
            steps = max(0, steps - len(nested))
    except Exception as exc:  # fail closed, and never lose the event: check every id match
        restrictions.walk_cut = True
        from ._errors import report

        report("internal", "content.capture", exc)


def capture_attributes(attributes: Mapping[str, Any], capture: _Pass | None = None) -> dict[str, Any]:
    """Capture a span's roots together; a hostile native attribute leaves only its own key out."""
    capture = capture or _Pass()
    out = {}
    for key, value in attributes.items():
        try:
            resolved = capture.resolve(value)
            if resolved is not _DROP:
                out[key] = byte_free(resolved)
        except Exception:
            logger.debug("rudderstack.ai: span attribute could not be captured", exc_info=True)
    return out


def projected_fields(value: Any, project: Callable[[Any], Mapping[str, Any]]) -> dict[str, Any]:
    """Read call output fields from one resolved source at the capture point."""

    def field(key: str) -> Projection:
        return Projection(value, lambda resolved: project(resolved).get(key))

    return {key: field(key) for key in ("output_text", "output_tool_calls")}


def capture_properties(
    properties: Any,
    result: Any,
    has_result: bool,
    *,
    arguments: Any = _DROP,
    captured_arguments: Any = None,
    projected_result: Any = _DROP,
    stored_result: Any = _DROP,
    restrictions: _ArgumentRestrictions | None = None,
    keep_argument_seed: bool = False,
    opaque_arguments: _ArgumentSeeds | None = None,
) -> tuple[Any, int | None]:
    """Detach a rule's output and measure its result using the same pass."""
    capture = _Pass()
    if (
        captured_arguments is not _DROP
        and arguments is not _DROP
        and arguments is not None
        and (not has_result or arguments is not result)
    ):
        capture.memo[id(arguments)] = (arguments, captured_arguments)
    source = result if projected_result is _DROP else projected_result
    if stored_result is not _DROP and result is not None:
        capture.memo[id(result)] = (result, stored_result[0])
    if restrictions:
        capture.origins = {}  # before the result pass, whose copies the rule pass can reuse
    resolved = capture.resolve(source) if has_result else None
    cut = has_result and bool(capture.cut)
    if projected_result is not _DROP and result is not None:
        capture.memo[id(result)] = (result, resolved)
    # A provider projection can hide fields, so it isn't a copy to bypass.
    if projected_result is not _DROP or stored_result is not _DROP:
        capture.kept_seeds.add(id(result))
    if keep_argument_seed:
        capture.kept_seeds.add(id(arguments))
    if (
        captured_arguments is not _DROP
        and type(properties) is dict
        and arguments is result
        and has_result
        and (keep_argument_seed or (type(arguments) is not dict and type(arguments) is not list))
    ):
        properties = {
            k: captured_arguments if v is arguments and k in {"input", "arguments", "tool_input"} else v
            for k, v in properties.items()
        }
    capture.live = {}
    capture.argument_seed = (arguments, opaque_arguments or {}, has_result)
    try:
        custom = capture.resolve(properties)
    finally:
        capture.live = None
        capture.argument_seed = None
    copied = None
    if restrictions is not None and capture.origins is not None:
        copied = _Budget()
        copied.origins, copied.sticky = capture.origins, restrictions.maps
        copied.hidden_text = restrictions.hidden_text
        copied.hidden_bytes = restrictions.hidden_bytes
        if restrictions.held is not None:
            copied.recorded, copied.held = restrictions.saved, restrictions.held
            copied.walk_cut = restrictions.walk_cut
            copied.cut_snapshot = restrictions.cut
            copied.returned = id(properties)
            copied.snapshot_identities = restrictions.identities
            copied.identities = {}
        capture.origins = None
    unchanged = projected_result is _DROP or (
        isinstance(projected_result, Projection) and id(projected_result.value) not in capture.serialized
    )
    raw = unchanged and stored_result is _DROP and id(result) not in capture.serialized
    if raw:
        resolved = result  # Preserve base sizing for values without app serializers.
    size = None
    if has_result:
        try:
            measured = resolved if raw or not cut else _whole_result(capture, source, result)
            # Stops past MAX_SOURCE_NODES, so an endless iterable can't keep it running: no size then.
            size = (
                len(measured.encode("utf-8"))
                if isinstance(measured, str)
                else _json_size(measured, limit=MAX_SOURCE_NODES)
            )
        except Exception:
            logger.debug("rudderstack.ai: tool result size could not be measured", exc_info=True)
    if stored_result is not _DROP:
        size = stored_result[1]
    detached = byte_free(custom, copied)
    return detached if isinstance(detached, Mapping) else {}, size


def null_values(value: Any, budget: _Budget | None = None) -> Any:
    """Replace internal null markers without changing JSON-mode bytes and dates."""
    budget = budget or _Budget()
    if value is _NULL:
        return None
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        for k, v in value.items():
            if not budget.take():
                break
            out[k] = null_values(v, budget)
        return out
    if isinstance(value, list):
        out_list = []
        for v in value:
            if not budget.take():
                break
            out_list.append(null_values(v, budget))
        return out_list
    return value


class TooLarge(ValueError):
    """A whole-value measure stopped at its limit."""


def _json_size(value: Any, default: Callable[[Any], Any] | None = None, limit: int | None = None) -> int:
    """UTF-8 bytes of ``value`` as compact JSON, :data:`_NULL` as ``null``; raises as ``json.dumps`` would.

    Each object's size is computed once and added at every place it appears, so the total equals the
    serialized length while shared references cost what they hold, not what they expand to.
    """
    sizes: dict[int, tuple[Any, int]] = {}  # holds each object, so its id can't be reused meanwhile
    path: set[int] = set()

    visits = [0]

    def size(v: Any) -> int:
        visits[0] += 1
        if limit is not None and visits[0] > limit:
            raise TooLarge("too large to measure")
        key = id(v)
        if key in sizes:
            return sizes[key][1]
        if v is _NULL:
            return 4
        if not isinstance(v, dict | list | tuple):
            n = len(json.dumps(v, ensure_ascii=False, default=default).encode())
            if isinstance(v, str):
                sizes[key] = (v, n)
            return n
        if key in path:
            raise ValueError("Circular reference detected")
        path.add(key)
        n = 1  # "{" or "[" here; each entry adds its separator, and the last one stands for the closer
        if isinstance(v, dict):
            for k, item in v.items():
                n += len(json.dumps(_json_key(k), ensure_ascii=False).encode()) + 2 + size(item)
        else:
            for item in v:
                n += 1 + size(item)
        path.discard(key)
        sizes[key] = (v, n if n > 1 else 2)
        return sizes[key][1]

    return size(value)


def _json_key(k: Any) -> str:
    """A mapping key as ``json.dumps`` spells it."""
    if isinstance(k, str):
        return k
    if isinstance(k, float):
        return json.dumps(k)
    if k is True or k is False or k is None:
        return json.dumps(k)
    if isinstance(k, int):
        return int.__repr__(k)
    raise TypeError(f"keys must be str, int, float, bool or None, not {type(k).__name__}")


def _object_state(value: Any, *, omit_missing: bool = False) -> Any:
    """Respect Pydantic's public representation; read native fields of other objects."""
    if callable(value) or isinstance(value, _OPAQUE):
        return _DROP
    if any(
        cls.__name__ in ("SecretStr", "SecretBytes") and cls.__module__.startswith("pydantic.")
        for cls in type(value).__mro__
    ):
        return "**********" if len(value) else ""
    if is_dataclass(value) and not isinstance(value, type):
        if omit_missing:
            return {
                field.name: item
                for field in fields(value)
                if (item := getattr(value, field.name, _DROP)) is not _DROP
            }
        return {f.name: getattr(value, f.name) for f in fields(value)}
    state = dict(vars(value)) if hasattr(value, "__dict__") else {}
    slots: set[str] = set()
    for cls in type(value).__mro__:
        declared = getattr(cls, "__slots__", ())
        slots.update((declared,) if isinstance(declared, str) else declared)
    slots.difference_update(("__dict__", "__weakref__"))
    if not isinstance(getattr(type(value), "model_fields", None), Mapping) and isinstance(
        getattr(type(value), "__fields__", None), Mapping
    ):
        slots.discard("__fields_set__")  # Pydantic v1 bookkeeping, never a public model field.
    for slot in sorted(slots):
        if hasattr(value, slot) and not slot.startswith("__pydantic_"):
            state[slot] = getattr(value, slot)
    return state if state or hasattr(value, "__dict__") or slots else _DROP


def _plain(value: Any, budget: _Budget, path: frozenset[int] = frozenset(), depth: int = 0) -> Any:
    if type(value) is _ArgumentOutput:
        if budget.opaque_seeds is not None and value.identity not in budget.opaque_seeds:
            budget.opaque_seeds[value.identity] = replace(
                value, value=_NULL if value.value is _NULL else _DROP
            )
        plain = _plain(value.value, budget, path, depth)
        if budget.opaque_seeds is not None and plain is not _DROP:
            return replace(value, value=plain)
        return plain
    cached = budget.snapshot_copies
    if (
        cached is not None
        and type(value) is dict
        and budget.origins is not None
        and id(value) in budget.origins
    ):
        return _snapshot_copy(value, budget, path, depth, cached)
    return _plain_value(value, budget, path, depth)


def _snapshot_copy(
    value: dict[str, Any],
    budget: _Budget,
    path: frozenset[int],
    depth: int,
    cached: dict[tuple[int, int], tuple[Any, int]],
) -> Any:
    """Reuse a complete detached map at the same depth, charging each occurrence."""
    key = (id(value), depth)
    if (entry := cached.get(key)) is not None and budget.left >= entry[1]:
        budget.take(entry[1])
        return entry[0]
    before = budget.left
    output = _plain_value(value, budget, path, depth)
    if not budget.cut and _media_marker(value):
        cached[key] = (output, before - budget.left)
    return output


def _plain_value(value: Any, budget: _Budget, path: frozenset[int], depth: int) -> Any:
    """Portable container tree: byte buffers and cyclic edges never become text."""
    if value is _NULL:
        return None
    if value is None or isinstance(value, str | bool | int | float):
        return value
    if isinstance(value, datetime | date | time):
        return (
            value.isoformat(timespec="milliseconds").removesuffix("+00:00") + "Z"
            if isinstance(value, datetime) and value.utcoffset() == timedelta(0)
            else value.isoformat()
        )
    if isinstance(value, _BYTES):
        budget.hide_bytes(value)
        return _DROP
    if id(value) in path or depth >= MAX_DEPTH:
        if depth >= MAX_DEPTH and budget.restrictions is not None:
            budget.restrictions.cut = True  # a memo can bring a container deeper than it was first read
        return _DROP
    if budget.sticky is not None and budget.drops(value):
        return _DROP
    inner = path | {id(value)}
    before = budget.left
    if isinstance(value, Mapping):
        if not budget.charge_buffers and budget.is_bytes(value):
            if budget.restrictions is not None:
                budget.restrictions.removed = True
            budget.stripped_map(value, drop=True)
            if isinstance(value, dict) and budget.stripped is not None:
                budget.hide_payload(_buffer_data(value))
            budget.remember(value, None, depth, before)
            return _DROP
        out: dict[str, Any] = {}
        media = budget.snapshot_copies is not None and isinstance(value, dict) and _media_marker(value)
        for k, v in value.items():
            if not budget.take():
                if _is_media(value):
                    budget.stripped_map(value)
                    if budget.restrictions is not None:
                        budget.restrictions.removed |= any(key in value for key in _PAYLOAD_KEYS)
                    out = _without_payload(out)
                break
            key = _key(k)
            if key is None:
                continue
            if media and key in _PAYLOAD_KEYS:
                budget.stripped_map(value)
                if isinstance(v, _BYTES):
                    budget.hide_bytes(v)
                    continue
                plain = _plain(v, budget, inner, depth + 1)
            else:
                plain = _plain(v, budget, inner, depth + 1)
            if plain is not _DROP:
                out[key] = plain
        if budget.charge_buffers and _is_bytes(out):
            return _DROP
        budget.remember(value, out, depth, before)
        return out
    if isinstance(value, Sequence | set | frozenset):
        out_list: list[Any] = []
        for item in value:
            if not budget.take():
                break
            if not budget.charge_buffers and budget.is_bytes(item):
                if budget.restrictions is not None:
                    budget.restrictions.removed = True
                budget.stripped_map(item, drop=True)
                if isinstance(item, dict) and budget.stripped is not None:
                    budget.hide_payload(_buffer_data(item))
                elif isinstance(item, _BYTES):
                    budget.hide_bytes(item)
                budget.remember(item, None, depth + 1, budget.left)
                continue
            if budget.drops(item) or id(item) in inner:
                continue
            plain = _plain(item, budget, inner, depth + 1)
            if plain is not _DROP:
                out_list.append(plain)
            elif depth + 1 < MAX_DEPTH and (not budget.charge_buffers or not budget.is_bytes(item)):
                out_list.append(None)
        budget.remember(value, out_list, depth, before)
        return out_list
    state = _object_state(value)
    return _plain(state, budget, inner, depth) if state is not _DROP else _DROP


def _plain_or_none(value: Any, budget: _Budget | None = None, *, depth: int = 0) -> Any:
    plain = _plain(value, budget or _Budget(), depth=depth)
    return None if plain is _DROP else plain


def _product_plain(value: Any, budget: _Budget, path: frozenset[int] = frozenset(), depth: int = 0) -> Any:
    """JSON-compatible copy: typed containers become dicts; unsupported objects are omitted.

    Omit native bytes, cycles, nesting beyond :data:`MAX_DEPTH`, and mappings with non-string/non-integer
    keys via :data:`_DROP`; containers lose omitted entries and integer keys become decimal strings.
    """
    if value is _NULL:
        return None
    if value is None or isinstance(value, str | bool | int | float):
        return value
    if isinstance(value, _BYTES):
        return _DROP
    if id(value) in path or depth >= MAX_DEPTH:
        return _DROP
    inner = path | {id(value)}
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not budget.take():
                return _without_payload(out) if _is_media(value) else out
            if isinstance(k, bool) or not isinstance(k, str | int):
                return _DROP
            plain = _product_plain(v, budget, inner, depth + 1)
            if plain is not _DROP:
                out[str(k)] = plain
        return out
    if isinstance(value, Sequence | set | frozenset):
        out_list = []
        for item in value:
            if not budget.take():
                break
            plain = _product_plain(item, budget, inner, depth + 1)
            if plain is not _DROP:
                out_list.append(plain)
        return out_list
    state = _object_state(value)
    if state is not _DROP:
        return _product_plain(state, budget, inner, depth)
    if isinstance(value, datetime | date | time | Decimal):
        return str(value)
    return _DROP


def _product_plain_or_none(value: Any, budget: _Budget | None = None) -> Any:
    plain = _product_plain(value, budget or _Budget())
    return None if plain is _DROP else plain


def _product_is_bytes(v: Any) -> bool:
    """Native byte buffers, ``{"0": 1, "1": 2}`` byte objects and ``{"type": "Buffer", "data": [...]}``."""
    if isinstance(v, bytes | bytearray | memoryview):
        return True
    if not isinstance(v, dict) or not v:
        return False
    if v.get("type") == "Buffer" and isinstance(v.get("data"), list):
        return all(_is_byte(n) for n in v["data"])
    return all(isinstance(k, str) and k.isascii() and k.isdigit() and _is_byte(n) for k, n in v.items())


def _product_strip_binary(value: Any) -> Any:
    return _product_strip_tree(strip_binary(value))


def _product_strip_tree(value: Any) -> Any:
    """Removes inline binary from any value.

    Byte arrays are deleted (from their object or list), a ``data:`` URI string becomes
    ``data:<media type>``, and an object that looks like media (a ``mime_type``, ``mimeType``,
    ``media_type``, ``mediaType`` or ``source_type`` key, or a media ``type``) loses its ``data``,
    ``bytes``, ``base64`` and ``b64_json`` keys.
    """
    if isinstance(value, str):
        uri = _DATA_URI.match(value)
        return f"data:{uri[1] or ''}" if uri else value
    if isinstance(value, list | tuple):
        return [_product_strip_tree(v) for v in value if not _product_is_bytes(v)]
    if isinstance(value, dict):
        media = any(k in _MEDIA_KEYS for k in value) or (
            isinstance(value.get("type"), str) and value["type"] in _MEDIA_TYPES
        )
        return {
            k: _product_strip_tree(v)
            for k, v in value.items()
            if not _product_is_bytes(v) and not (media and k in _PAYLOAD_KEYS)
        }
    return value


def _cap_strings(value: Any, hit: list[bool]) -> Any:
    """Shortens every string longer than the masking cap, so masking never withholds a long message."""
    if isinstance(value, str):
        if len(value) > MAX_CHARS:
            hit[0] = True
            return value[:MAX_CHARS]
        return value
    if isinstance(value, list):
        return [_cap_strings(v, hit) for v in value]
    if isinstance(value, dict):
        return {k: _cap_strings(v, hit) for k, v in value.items()}
    return value


def data_uri_mime(uri: str) -> str | None:
    """The media type of a ``data:`` URI (``data:image/png;base64,...``), when it names one."""
    match = re.match(r"data:([^;,]*)", uri, re.IGNORECASE)
    return (match[1] if match else "") or None


def _cut_uri(raw: str, masked: str, mask: Callable[[str], str | None] | None) -> str | None:
    """A masked URI without its query string and fragment.

    The URI's part before the first ``?`` or ``#``, masked on its own, when masking the rest on its own
    as well gives the masked URI. Otherwise a masked value runs across the cut and the URI is sent as
    ``[secret]``. ``None`` when masking withholds either part.
    """
    at = re.search(r"[?#]", raw)
    if at is None:
        return masked
    if mask is None:
        return raw[: at.start()]
    from ._core import _config

    head, rest = raw[: at.start()], raw[at.start() :]
    # Built-in patterns first, so the redact hook never sees a piece of a value they hide whole.
    if _config.redact is not False and (mask_builtin(head) or "") + (
        mask_builtin(rest) or ""
    ) != mask_builtin(raw):
        return "[secret]"
    masked_head, masked_rest = mask(head), mask(rest)
    if masked_head is None or masked_rest is None:
        return None
    return masked_head if masked_head + masked_rest == masked else "[secret]"


def without_uri_queries(raw: Any, masked: Any, mask: Callable[[str], str | None] | None) -> Any:
    """Masked messages with each ``uri`` part's URL cut at its query string and fragment.

    ``raw`` is the same messages before masking: it says which parts are ``uri`` parts (a redact hook
    can change ``type``). ``None`` when masking withholds a cut URL, as for any withheld string.
    """
    if not isinstance(raw, list) or not isinstance(masked, list):
        return masked
    out = []
    for i, m in enumerate(masked):
        r = raw[i] if i < len(raw) else None
        if not (isinstance(m, dict) and isinstance(m.get("parts"), list)):
            out.append(m)
            continue
        raw_parts = r.get("parts") if isinstance(r, dict) else None
        raw_parts = raw_parts if isinstance(raw_parts, list) else []
        parts = []
        for j, p in enumerate(m["parts"]):
            rp = raw_parts[j] if j < len(raw_parts) else None
            if (
                isinstance(p, dict)
                and isinstance(p.get("uri"), str)
                and isinstance(rp, dict)
                and rp.get("type") == "uri"
                and isinstance(rp.get("uri"), str)
            ):
                uri = _cut_uri(rp["uri"], p["uri"], mask)
                if uri is None:
                    return None
                p = {**p, "uri": uri}
            parts.append(p)
        out.append({**m, "parts": parts})
    return out


def _inline_free(part: GenAiPart) -> GenAiPart:
    """A part never carries inline bytes: ``blob`` loses its ``content``, a ``data:`` URI becomes a blob."""
    if part["type"] == "blob":
        return {k: v for k, v in part.items() if k != "content"}
    uri = part.get("uri")
    if part["type"] == "uri" and isinstance(uri, str) and uri[:5].lower() == "data:":
        mime = part.get("mime_type")
        rest = {k: v for k, v in part.items() if k not in ("uri", "mime_type", "type")}
        mime = mime if isinstance(mime, str) and mime else data_uri_mime(uri)
        return {**rest, "type": "blob", **({"mime_type": mime} if mime else {})}
    return part


_DATA_URI = re.compile(r"data:([a-z0-9!#$&^_.+-]+/[a-z0-9!#$&^_.+-]+)?(;[^,]*)?,", re.IGNORECASE)
_PAYLOAD_KEYS = frozenset({"data", "bytes", "base64", "b64_json"})
_MEDIA_KEYS = frozenset({"mime_type", "mimeType", "media_type", "mediaType", "source_type"})
_MEDIA_TYPES = frozenset(
    {
        "image",
        "audio",
        "video",
        "document",
        "file",
        "media",
        "blob",
        "image-data",
        "file-data",
        "input_audio",
        "input_image",
        "input_file",
    }
)


def _is_byte(n: Any) -> bool:
    return isinstance(n, int) and not isinstance(n, bool) and 0 <= n <= 255


def _is_media(v: Mapping[Any, Any]) -> bool:
    """A mapping whose keys mark it as media or a serialized ``Buffer``, as :func:`byte_free` reads them."""
    kind = _argument_value(v.get("type"))
    return any(k in v for k in _MEDIA_KEYS) or (
        isinstance(kind, str) and (kind in _MEDIA_TYPES or kind == "Buffer")
    )


def _media_marker(v: dict[Any, Any]) -> bool:
    if any(k in _MEDIA_KEYS for k in v):
        return True
    kind = _argument_value(v.get("type"))
    return isinstance(kind, str) and kind in _MEDIA_TYPES


def _without_payload(v: dict[str, Any]) -> dict[str, Any]:
    """A media mapping the budget cut: its marker may be among what was left out, so its payload goes too."""
    return {k: x for k, x in v.items() if k not in _PAYLOAD_KEYS}


def _buffer_data(value: Any) -> Any:
    if isinstance(value, dict) and _argument_value(value.get("type")) == "Buffer":
        return _argument_value(value.get("data"))
    return None


def _is_bytes(v: Any) -> bool:
    """Native byte buffers and ``{"type": "Buffer", "data": [...]}``."""
    v = _argument_value(v)
    if isinstance(v, bytes | bytearray | memoryview):
        return True
    if not isinstance(v, dict) or not v:
        return False
    data = _buffer_data(v)
    return isinstance(data, list) and all(_is_byte(_argument_value(n)) for n in data)


_Intersect = Callable[[Any, Any, Callable[[bool], Any]], Any]


def _strip_binary(
    value: Any, budget: _Budget | None, intersect: _Intersect | None, merging: bool = True
) -> Any:
    if type(value) is _ArgumentOutput:
        output = _strip_binary(value.value, budget, intersect, merging)
        if budget is not None and budget.opaque_seeds is not None:
            budget.opaque_seeds[value.identity] = replace(value, value=output)
        return output
    if isinstance(value, str):
        if (
            budget is not None
            and budget.hidden_text is not None
            and budget.stripped is None
            and not budget.in_arguments
        ):
            text = str.__str__(value)
            if hash(text) in budget.hidden_text:
                return _DROP
            if budget.hidden_bytes and len(text) <= MAX_CHARS:
                with memoryview(text.encode(errors="surrogatepass")) as encoded:
                    length = len(encoded)
                    if (length, None) in budget.hidden_bytes or (
                        length,
                        _byte_hash(encoded),
                    ) in budget.hidden_bytes:
                        return _DROP
        uri = _DATA_URI.match(value)
        if uri and budget is not None and budget.restrictions is not None:
            budget.restrictions.removed = True
            if budget.hidden_text is not None and id(value) not in budget.uris:
                budget.uris[id(value)] = value
                budget.hidden_text.add(hash(str.__str__(value)[uri.end() :]))
        return f"data:{uri[1] or ''}" if uri else value
    if not isinstance(value, list | dict):
        return value
    media = isinstance(value, dict) and _media_marker(value)
    origin = budget.copies.get(id(value)) if budget is not None else None
    if budget is not None and origin is not None:
        if isinstance(value, dict) and budget.sticky is not None and origin[1] in budget.sticky:
            media = True
        if merging and intersect is not None:
            return intersect(
                origin[2],
                origin[3],
                lambda descend: _strip_binary_children(value, media, budget, intersect, descend),
            )
        if budget.recorded is not None and not budget.in_arguments:  # else an outer snapshot covers it
            entry = budget.recorded.get(origin[1])
            # An app value's own output is sent as it is; the containers inside it are still checked.
            app_value = origin[2] is not None and not isinstance(origin[2], dict | list | tuple)
            if (
                not app_value
                and entry is not None
                and (budget.walk_cut or origin[1] in budget.held or _shares(value, entry))
            ):
                budget.in_arguments = True
                try:
                    live = _strip_binary_children(value, media, budget, intersect, merging)
                finally:
                    budget.in_arguments = False
                return _argument_snapshot(live, entry, budget.identities or {}, budget.snapshot_identities)
            if budget.cut_snapshot and origin[1] != budget.returned and not app_value:
                return _containers_only(_strip_binary_children(value, media, budget, intersect, merging))
    output = _strip_binary_children(value, media, budget, intersect, merging)
    if origin is not None and budget is not None and budget.identities is not None:
        budget.identities[id(output)] = origin[1]
        restrictions = budget.restrictions
        if restrictions is not None and origin[1] != budget.returned and isinstance(output, dict | list):
            restrictions.saved.setdefault(origin[1], output)
    return output


def _shares(value: Any, snapshot: Any) -> bool:
    """Whether an object found at a saved id still has a key or a list item of that snapshot."""
    if type(value) is dict and type(snapshot) is dict:
        return not value.keys().isdisjoint(snapshot)
    return type(value) is list and type(snapshot) is list and any(map(_capture_equal, value, snapshot))


def _containers_only(value: Any) -> Any:
    """What an unverified container may still send: the containers in it, each already checked."""
    if type(value) is dict:
        out = {k: v for k, v in value.items() if type(v) is dict or type(v) is list}
        return out or _DROP
    items = [v for v in value if type(v) is dict or type(v) is list]
    return items or _DROP


def _strip_binary_children(
    value: list[Any] | dict[str, Any],
    media: bool,
    budget: _Budget | None,
    intersect: _Intersect | None,
    merging: bool,
) -> Any:
    if isinstance(value, list):
        return [
            out
            for item in value
            if not _is_bytes(item) and (out := _strip_binary(item, budget, intersect, merging)) is not _DROP
        ]
    if media and budget is not None and budget.stripped is not None:
        for key, item in value.items():
            if key in _PAYLOAD_KEYS:
                if budget.restrictions is not None:
                    budget.restrictions.removed = True
                budget.hide_payload(item, detached=True)
    return {
        key: out
        for key, item in value.items()
        if not _is_bytes(item)
        and not (media and key in _PAYLOAD_KEYS)
        and (out := _strip_binary(item, budget, intersect, merging)) is not _DROP
    }


def byte_free(
    value: Any,
    budget: _Budget | None = None,
    *,
    depth: int = 0,
    intersect: _Intersect | None = None,
) -> Any:
    """Remove native buffers, cyclic edges, media payloads and data URI bodies."""
    return _strip_binary(_plain_or_none(value, budget, depth=depth), budget, intersect)


def _capture_equal(live: Any, target: Any) -> bool:
    """Compare detached captures without encoding them or calling app equality."""
    if type(live) is dict and type(target) is dict:
        return live.keys() == target.keys() and all(
            _capture_equal(value, target[key]) for key, value in live.items()
        )
    if type(live) is list and type(target) is list:
        return len(live) == len(target) and all(map(_capture_equal, live, target))
    if type(target) is str and isinstance(live, str):
        return str.__str__(live) == target
    if type(target) is int and isinstance(live, int) and type(live) is not bool:
        return int.__int__(live) == target
    if type(target) is float and isinstance(live, float):
        return float.__float__(live) == target
    return live is target


def _argument_snapshot(
    live: Any,
    snapshot: Any,
    live_ids: dict[int, int],
    snapshot_ids: dict[int, int],
    *,
    selected: bool = False,
) -> Any:
    """Verify positions in the argument snapshot without returning its old values."""
    if type(live) is dict:
        if type(snapshot) is not dict:
            return _DROP
        return {
            key: child
            for key, item in live.items()
            if key in snapshot
            and (child := _argument_snapshot(item, snapshot[key], live_ids, snapshot_ids, selected=selected))
            is not _DROP
        }
    if type(live) is not list:
        return live if selected or _capture_equal(live, snapshot) else _DROP
    if type(snapshot) is not list:
        return _DROP
    pairs = (
        zip(live, snapshot, strict=True)
        if selected and len(live) == len(snapshot)
        else _argument_list_pairs(live, snapshot, live_ids, snapshot_ids, selected=selected)
    )
    return [
        child
        for item, saved in pairs
        if (
            not selected
            or type(item) is bool
            or not isinstance(item, int | float)
            or _capture_equal(item, saved)
        )
        and (child := _argument_snapshot(item, saved, live_ids, snapshot_ids, selected=selected)) is not _DROP
    ]


def _argument_list_key(value: Any, *, selected: bool = False) -> tuple[type, Any]:
    if selected and (type(value) is dict or type(value) is list):
        return type(value), None
    if type(value) is dict:
        return dict, frozenset((key, _argument_list_key(child)) for key, child in value.items())
    if type(value) is list:
        return list, tuple(map(_argument_list_key, value))
    if isinstance(value, str):
        return str, str.__str__(value)
    if isinstance(value, float):
        return float, float.__float__(value)
    if isinstance(value, int) and type(value) is not bool:
        return int, int.__int__(value)
    return type(value), value


def _argument_list_pairs(
    live: list[Any],
    snapshot: list[Any],
    live_ids: dict[int, int],
    snapshot_ids: dict[int, int],
    *,
    selected: bool,
) -> Iterator[tuple[Any, Any]]:
    identities: dict[int, deque[int]] = {}
    for index, item in enumerate(snapshot):
        if (identity := snapshot_ids.get(id(item))) is not None:
            identities.setdefault(identity, deque()).append(index)
    paired: dict[int, int] = {}
    used: set[int] = set()
    for index, item in enumerate(live):
        if (identity := live_ids.get(id(item))) is not None and (matches := identities.get(identity)):
            paired[index] = matches.popleft()
            used.add(paired[index])
    equal: dict[tuple[type, Any], deque[int]] = {}
    for index, item in enumerate(snapshot):
        if index not in used:
            equal.setdefault(_argument_list_key(item, selected=selected), deque()).append(index)
    next_index = 0
    for index, item in enumerate(live):
        if index in paired or not (matches := equal.get(_argument_list_key(item, selected=selected))):
            continue
        while selected and matches and matches[0] < next_index:
            matches.popleft()
        if matches:
            matched = paired[index] = matches.popleft()
            used.add(matched)
            next_index = matched + 1
    for index, item in enumerate(live):
        if index in paired:
            yield item, snapshot[paired[index]]
        elif (
            not selected
            and len(live) == len(snapshot)
            and index not in used
            and (type(item) is dict or type(item) is list)
        ):
            yield item, snapshot[index]


def strip_binary(value: Any) -> Any:
    """Capture a standalone value; telemetry reports should capture all their roots together."""
    return capture_value(value)


def _well_formed(messages: Any) -> list[GenAiMessage]:
    """Messages as ``{role, parts: [{type, ...}]}``; anything else is skipped."""
    if not isinstance(messages, list):
        return []
    out: list[GenAiMessage] = []
    for m in messages:
        if (
            not isinstance(m, dict)
            or not isinstance(m.get("role"), str)
            or not isinstance(m.get("parts"), list)
        ):
            continue
        parts = [
            _inline_free(p) for p in m["parts"] if isinstance(p, dict) and isinstance(p.get("type"), str)
        ]
        out.append({**m, "role": m["role"], "parts": parts})
    return out


def _tool_calls_of(output_tool_calls: Any, plain: Callable[..., Any] = _plain_or_none) -> list[GenAiToolCall]:
    calls: list[GenAiToolCall] = []
    if not isinstance(output_tool_calls, list | tuple):
        return calls
    budget = _Budget()  # one for the field, so calls sharing a large argument can't multiply it
    for t in output_tool_calls:
        if not budget.take():
            break
        if not isinstance(t, Mapping) or not isinstance(t.get("name"), str) or t["name"] == "":
            continue
        call_id = {"id": t["id"]} if isinstance(t.get("id"), str) and t["id"] != "" else {}
        if not budget.take(1 + len(call_id) + (t.get("arguments") is not None)):  # name, id, any arguments
            break
        arguments = plain(t.get("arguments"), budget)
        if arguments is None:
            calls.append(
                {**call_id, "name": t["name"], **({"arguments": None} if t.get("arguments") is _NULL else {})}
            )
        else:
            # Parsed JSON is capped too; a copied value is already plain, so it isn't walked twice.
            parsed = plain(parse_tool_value(arguments), budget) if isinstance(arguments, str) else arguments
            calls.append({**call_id, "name": t["name"], **({} if parsed is None else {"arguments": parsed})})
    return calls


def capture_call_content(
    input_messages: Any,
    output_text: Any,
    output_tool_calls: Any,
    mask: Callable[[str], str | None],
    *,
    resolved_content: Callable[[Any, Any], None] | None = None,
    whole_inputs: bool = False,
    store: bool = True,
) -> CallContent | None:
    """The call's content as it will be sent.

    Strings past the masking cap are shortened, then every string is masked like ``prompt_text``. A field
    with a withheld string (hook failure) is left out whole.
    """
    from ._core import _call_details, _config

    capture: _Pass = (_call_details.get() or {}).get("content_capture") or _Pass(portable=_config.emit_spans)
    capture.portable = _config.emit_spans

    cuts: list[bool] = []

    def resolve(value: Any, whole: bool = False) -> Any:
        try:
            out = _uncut(capture, value) if whole else capture.resolve(value)
            cuts.append(bool(capture.cut))
            return out
        except Exception:
            logger.debug("rudderstack.ai: content field could not be captured", exc_info=True)
            cuts.append(False)
            return None

    raw = (input_messages, output_text)
    input_messages, output_text, output_tool_calls = map(
        resolve, (input_messages, output_text, output_tool_calls)
    )
    if resolved_content is not None:
        # A classifier's or evaluator's input isn't captured content: with one configured, a field the
        # budget cut is handed over as main resolved it.
        resolved_content(
            *(
                resolve(value, True) if whole_inputs and cut else kept
                for value, kept, cut in zip(raw, (input_messages, output_text), cuts, strict=False)
            )
        )
    if not store:
        return None
    plain = _plain_or_none if _config.emit_spans else _product_plain_or_none
    strip = strip_binary if _config.emit_spans else _product_strip_binary
    content: CallContent = {}
    # Content must never break the call: a field that fails to build is left out.
    try:
        messages = _well_formed(plain(input_messages))
        if messages:
            hit = [False]
            capped = _cap_strings(strip(messages), hit)
            masked = mask_value(capped, mask)
            if masked is not None:
                masked = without_uri_queries(capped, masked, mask)
            if masked is not None:
                content["input_messages"] = masked
                if hit[0]:
                    content["input_truncated"] = True
    except Exception:
        logger.debug("rudderstack.ai: input_messages left out (could not be built)", exc_info=True)
    try:
        if isinstance(output_text, str) and output_text != "":
            text = mask(output_text[:MAX_CHARS])
            if text is not None:
                content["output_text"] = text
    except Exception:
        logger.debug("rudderstack.ai: output_text left out (could not be built)", exc_info=True)
    try:
        calls = _tool_calls_of(output_tool_calls, plain)
        if calls:
            masked_calls = mask_value(_cap_strings(strip(calls), [False]), mask)
            if masked_calls is not None:
                content["output_tool_calls"] = masked_calls
    except Exception:
        logger.debug("rudderstack.ai: output_tool_calls left out (could not be built)", exc_info=True)
    return content or None


_CONTENT_KEYS = ("content", "response", "arguments")
_Leaf = tuple[Any, Any, int, bool]  # holder, key, code points, in a system message


def _leaves(value: Any, out: list[_Leaf], system: bool, in_content: bool = False) -> None:
    """Strings under a ``content``, ``response`` or ``arguments`` key, at any depth."""

    def visit(holder: Any, key: Any) -> None:
        v = holder[key]
        content = in_content or (isinstance(key, str) and key in _CONTENT_KEYS)
        if isinstance(v, str):
            if content:
                out.append((holder, key, len(v), system))
        elif isinstance(v, list | dict):
            _leaves(v, out, system, content)

    if isinstance(value, list):
        for i in range(len(value)):
            visit(value, i)
    elif isinstance(value, dict):
        for key in list(value):
            visit(value, key)


def _json_bytes(ch: str) -> int:
    """UTF-8 bytes one code point takes inside a compact JSON string (escapes counted)."""
    return len(json.dumps(ch, ensure_ascii=False).encode(errors="backslashreplace")) - 2


def trim_input_messages(messages: list[GenAiMessage], over: int) -> list[GenAiMessage] | None:
    """Input messages within ``over`` bytes of the budget (the event's compact JSON, in UTF-8 bytes).

    1. The oldest messages after the leading ``system`` ones go, one at a time, each saving its compact
       JSON bytes + 1; the last message always stays.
    2. Then the longest content string loses its tail, only as many code points as their encoded bytes
       need to cover ``over``. Ties go to the first in message order. Strings of ``system`` messages are
       shortened only when no other string has anything left to cut.

    ``None`` when every string is empty and it still does not fit.
    """
    kept = list(messages)
    first = next((i for i, m in enumerate(kept) if m.get("role") != "system"), len(kept))
    end = first
    while over > 0 and len(kept) > end + 1:
        over -= _bytes(kept[end]) + 1
        end += 1
    del kept[first:end]  # one cut: a pop per message is quadratic in long histories
    if over <= 0:
        return kept
    copied = copy.deepcopy(kept)
    leaves: list[_Leaf] = []
    for m in copied:
        _leaves(m, leaves, m.get("role") == "system")
    # Each cut empties its string or ends the trim, and no other length changes, so one stable sort gives
    # the order picking the longest each time would: non-system first, then longest, ties in message order.
    order = sorted((leaf for leaf in leaves if leaf[2]), key=lambda leaf: (leaf[3], -leaf[2]))
    for holder, key, _, _ in order:
        chars = list(holder[key])
        while chars and over > 0:
            over -= _json_bytes(chars.pop())
        holder[key] = "".join(chars)
        if over <= 0:
            return copied
    return None


# Shared builders keep request parts consistent across integrations; masking and caps happen later.


def message(role: str, parts: list[GenAiPart]) -> GenAiMessage:
    """``{role, parts}``; a message without parts is left out by :func:`messages`."""
    return {"role": role, "parts": parts}


def messages(items: Sequence[GenAiMessage | None]) -> list[GenAiMessage]:
    """Messages that have at least one part, in order."""
    return [m for m in items if m is not None and m["parts"]]


def text_part(content: Any) -> list[GenAiPart]:
    """A text part; empty and non-string text gives no part."""
    return [{"type": "text", "content": content}] if isinstance(content, str) and content != "" else []


def reasoning_part(content: Any) -> list[GenAiPart]:
    return [{"type": "reasoning", "content": content}] if isinstance(content, str) and content != "" else []


def tool_call_part(call_id: Any, name: Any, args: Any = None) -> list[GenAiPart]:
    """A tool call the model made earlier; JSON-string ``arguments`` are parsed."""
    if not isinstance(name, str) or name == "":
        return []
    part: GenAiPart = {"type": "tool_call"}
    if isinstance(call_id, str) and call_id != "":
        part["id"] = call_id
    part["name"] = name
    if args is not None:
        part["arguments"] = parse_tool_value(args)
    return [part]


def tool_response_part(call_id: Any, response: Any = None) -> GenAiPart:
    """A tool result sent back to the model; ``response`` is kept as the provider sent it."""
    part: GenAiPart = {"type": "tool_call_response"}
    if isinstance(call_id, str) and call_id != "":
        part["id"] = call_id
    if response is not None:
        part["response"] = response
    return part


def uri_part(modality: str, uri: Any, mime_type: Any = None) -> list[GenAiPart]:
    if not isinstance(uri, str) or uri == "":
        return []
    if uri[:5].lower() == "data:":  # inline data: the kind only, never the bytes
        return [blob_part(modality, mime_type or data_uri_mime(uri))]
    part: GenAiPart = {"type": "uri", "modality": modality, "uri": uri}
    if isinstance(mime_type, str) and mime_type:
        part["mime_type"] = mime_type
    return [part]


def blob_part(modality: str, mime_type: Any = None) -> GenAiPart:
    """Inline binary (base64 images, audio, files): its kind only, never the bytes."""
    part: GenAiPart = {"type": "blob", "modality": modality}
    if isinstance(mime_type, str) and mime_type:
        part["mime_type"] = mime_type
    return part


def modality_of(mime_type: Any) -> str:
    """``image``, ``audio`` or ``video`` from a media type (``image/png``), else ``document``."""
    top = mime_type.split("/")[0] if isinstance(mime_type, str) else None
    return top if top in ("image", "audio", "video") else "document"


def audio_mime(fmt: Any) -> str | None:
    """``audio/<format>`` for an audio format name (``mp3`` is ``audio/mpeg``)."""
    if not isinstance(fmt, str) or fmt == "":
        return None
    fmt = fmt.lower()
    return f"audio/{'mpeg' if fmt == 'mp3' else fmt}"


def file_ref_part(modality: str, file_id: Any, mime_type: Any = None) -> list[GenAiPart]:
    """A file the provider holds, by its ID: ``{"type": "file", "modality", "mime_type"?, "file_id"}``."""
    if not isinstance(file_id, str) or file_id == "":
        return []
    part: GenAiPart = {"type": "file", "modality": modality}
    if isinstance(mime_type, str) and mime_type:
        part["mime_type"] = mime_type
    part["file_id"] = file_id
    return [part]


def response_of(parts: list[GenAiPart]) -> Any:
    """A tool result built from parts: text only is one string, anything else the list of parts."""
    if all(p["type"] == "text" for p in parts):
        return "".join(p["content"] for p in parts)
    return parts


def other_part(kind: Any) -> list[GenAiPart]:
    """A part the SDK does not map: its type name only."""
    return [{"type": kind}] if isinstance(kind, str) and kind != "" else []


def tool_calls(tools: Sequence[Mapping[str, Any]]) -> list[GenAiToolCall]:
    """Tool calls the model requested, as ``output_tool_calls``; JSON-string arguments are parsed."""
    out: list[GenAiToolCall] = []
    for t in tools:
        if not t.get("name"):
            continue
        call: GenAiToolCall = {"id": t["id"]} if isinstance(t.get("id"), str) and t["id"] != "" else {}
        call["name"] = t["name"]
        if t.get("args") is not None:
            call["arguments"] = parse_tool_value(t["args"])
        out.append(call)
    return out
