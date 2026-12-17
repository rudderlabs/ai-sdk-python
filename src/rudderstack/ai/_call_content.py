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
import types
import weakref
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import fields, is_dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import Any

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


class _Budget:
    """What one captured value may still keep: the root counts itself, then each value a walk reaches."""

    def __init__(self, values: int = MAX_NODES) -> None:
        self.left = values - 1
        self.cut = False  # set once a value didn't fit
        self.buffers: dict[int, bool] | None = None

    def is_bytes(self, v: Any) -> bool:
        """:func:`_is_bytes`, scanning a shared ``Buffer`` data list once rather than at every place."""
        data = v.get("data") if isinstance(v, dict) and v.get("type") == "Buffer" else None
        if not isinstance(data, list):
            return _is_bytes(v)
        if self.buffers is None:
            self.buffers = {}
        if id(data) not in self.buffers:
            self.buffers[id(data)] = all(_is_byte(n) for n in data)
        return self.buffers[id(data)]

    def take(self, values: int = 1) -> bool:
        """Count more values; ``False`` once they don't fit, so the walk stops and leaves the rest out."""
        if self.left < values:
            self.left, self.cut = 0, True
            return False
        self.left -= values
        return True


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
        self.argument_cuts: dict[int, tuple[Any, Any]] | None = None
        self.media_cut = False  # the root's own serialized map was media the budget cut, its marker maybe too
        self.dumped: dict[int, tuple[Any, Any]] = {}  # their serializer output, so it runs once per report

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
            self.memo[id(value)] = (value, _NULL)
            return _NULL
        finally:
            self.nesting -= 1

    def _resolve(self, value: Any, depth: int = 0) -> Any:
        if value is _NULL:
            return _NULL
        if id(value) in self.memo:
            return self.memo[id(value)][1]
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
        key = id(value)
        if any(marker.key == key and marker.active for marker in _running.get()):
            return _NULL
        if key in self.path or depth >= MAX_DEPTH:
            return _DROP
        if key in self.memo:
            return self.memo[key][1]
        if isinstance(value, _OPAQUE):  # before model_dump: a module's attribute is not its serializer
            return _DROP
        self.path.add(key)
        try:
            dump = getattr(value, "model_dump", None)
            legacy = not callable(dump) and isinstance(getattr(type(value), "__fields__", None), Mapping)
            if callable(dump) or legacy:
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
            elif isinstance(value, Mapping):
                resolved = {}
                for k, v in value.items():
                    if not self.budget.take():
                        self.cut.update(self.path)
                        break
                    if not self.portable and (isinstance(k, bool) or not isinstance(k, str | int)):
                        return _DROP
                    key_text = _key(k) if self.portable else str(k)
                    if key_text is None:
                        continue
                    item = self.resolve(v, depth + 1)
                    if item is not _DROP:
                        resolved[key_text] = item
                if key in self.cut and _is_media(value):
                    resolved = _without_payload(resolved)
                    self.media_cut = self.media_cut or depth == 0
            elif isinstance(value, Sequence | set | frozenset):
                resolved = []
                for v in value:
                    if not self.budget.take():
                        self.cut.update(self.path)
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
                state = _object_state(value)
                resolved = self.resolve(state, depth) if state is not _DROP else _DROP
            if key not in self.cut:
                self.memo[key] = (value, resolved)
            elif self.argument_cuts is not None:
                self.argument_cuts[key] = (value, resolved)
            return resolved
        finally:
            self.path.remove(key)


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
) -> Any:
    """Serialize once per identity, project, then detach and strip bytes in one report."""
    resolved = (capture or _Pass()).resolve(value)
    if resolved is _DROP:
        return None
    if project is not None:
        resolved = project(resolved)
    return byte_free(resolved, budget)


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


def capture_arguments(
    value: Any, capture: _Pass, *, keep_identities: bool
) -> tuple[Any, dict[int, tuple[Any, Any]] | None]:
    """Keep report-time copies keyed by their original containers, not by a later live path."""
    if not keep_identities:
        return capture_value({"value": value}, capture=capture).get("value"), None
    cuts: dict[int, tuple[Any, Any]] = {}
    capture.argument_cuts = cuts
    try:
        resolved = capture.resolve({"value": value})
    finally:
        capture.argument_cuts = None
    copies = _ArgumentCopies()
    budget = _Budget()
    pending = [iter((value,))]
    seen = set()
    while pending:
        live = next(pending[-1], _DROP)
        if live is _DROP:
            pending.pop()
            continue
        if not budget.take():
            break
        key = id(live)
        if key in seen or _leaf(live):
            continue
        seen.add(key)
        entry = capture.memo.get(key) or cuts.get(key)
        children = _children(live)
        if entry is not None:
            if children is not None and type(entry[1]) in (dict, list):
                copies.add(live, entry[1], live)
            elif _has_serializer(live):
                with suppress(TypeError):
                    copies.add(live, entry[1], weakref.ref(live))
        if children and len(pending) < MAX_DEPTH:
            pending.append(iter(children))
    detached = byte_free(resolved, copies=copies)
    return detached.get("value"), copies.kept


def capture_properties(
    properties: Any,
    result: Any,
    has_result: bool,
    *,
    arguments: Any = _DROP,
    captured_arguments: Any = None,
    own_arguments: bool = False,
    argument_copies: Mapping[int, tuple[Any, Any]] | None = None,
    projected_result: Any = _DROP,
    stored_result: Any = _DROP,
) -> tuple[Any, int | None]:
    """Detach a rule's output and measure its result using the same pass.

    ``own_arguments``: ``captured_arguments`` is the arguments' own copy, not another object's view.
    """
    capture = _Pass()
    seeded = arguments is not _DROP and arguments is not None and (not has_result or arguments is not result)
    if seeded:
        capture.memo[id(arguments)] = (arguments, captured_arguments)
    source = result if projected_result is _DROP else projected_result
    if stored_result is not _DROP and result is not None:
        capture.memo[id(result)] = (result, stored_result[0])
    resolved = capture.resolve(source) if has_result else None
    cut = has_result and bool(capture.cut)
    if projected_result is not _DROP and result is not None:
        capture.memo[id(result)] = (result, resolved)
    returned = properties
    # Named tool input is a sink of the argument report, even when a tool returns its argument object.
    if type(properties) is dict and arguments is result and has_result:
        properties = {
            k: captured_arguments if v is arguments and k in {"input", "arguments", "tool_input"} else v
            for k, v in properties.items()
        }
    state = _rule_state(returned) if not (type(returned) is dict and not returned) else None
    if seeded and state and argument_copies:
        for key, (origin, detached) in argument_copies.items():
            live = origin() if type(origin) is weakref.ReferenceType else origin
            if live is not None:
                capture.memo.setdefault(key, (live, detached))
    custom = capture.resolve(properties)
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
    detached = byte_free(custom)
    if not isinstance(detached, Mapping):
        return {}, size
    if not state:
        return detached, size
    # A projected or stored copy is another object's view: the live object's keys say nothing about it.
    views = set()
    if not own_arguments:
        views.add(id(arguments))
    if projected_result is not _DROP or stored_result is not _DROP:
        views.add(id(result))
    prune_deleted(detached, returned, stop=views)
    return detached, size


_LEAVES = (str, bool, int, float, *_BYTES, datetime, date, time, Decimal)
_DICTS = (dict, OrderedDict, defaultdict, types.MappingProxyType)
# What makes main read an object through more than its attribute dict.
_NOT_OWN = frozenset(
    (
        "__getattr__",
        "__getattribute__",
        "__slots__",
        "__call__",
        "__dataclass_fields__",
        "__fields__",
        "model_dump",
    )
)


def _leaf(value: Any) -> bool:
    return value is None or issubclass(type(value), _LEAVES)


def _class_dicts(cls: type) -> Iterator[Mapping[str, Any]]:
    return (type.__dict__["__dict__"].__get__(base) for base in type.__dict__["__mro__"].__get__(cls)[:-1])


def _instance_state(value: Any) -> dict[Any, Any] | None:
    """Read the native attribute dict without invoking an application descriptor or getter."""
    for names in _class_dicts(type(value)):
        if "__dict__" in names:
            slot = names["__dict__"]
            if type(slot) is types.GetSetDescriptorType or type(slot) is types.MemberDescriptorType:
                state = slot.__get__(value)
                if type(state) is dict:
                    return state
            break
    return None


def _has_serializer(value: Any) -> bool:
    cls = type(value)
    if type(cls) is type and cls in (dict, list, tuple, defaultdict, types.MappingProxyType):
        return False
    state = _instance_state(value)
    return (state is not None and "model_dump" in state) or any(
        "model_dump" in names or "__fields__" in names for names in _class_dicts(cls)
    )


def _own_state(value: Any) -> Mapping[Any, Any] | None:
    """A dict, or the attribute dict of an object main reads only through it; ``None`` for anything else.

    Found without running app code: no serializer, ``__getattr__``, descriptor or slot is asked.
    """
    cls = type(value)
    if type(cls) is not type:
        return None
    if cls is types.MappingProxyType:
        referents = gc.get_referents(value)
        return referents[0] if len(referents) == 1 and type(referents[0]) is dict else None
    if cls in _DICTS:
        return None if _has_serializer(value) else value
    if any(not _NOT_OWN.isdisjoint(names) for names in _class_dicts(cls)):
        return None
    state = _instance_state(value)
    return state if state is not None and "model_dump" not in state else None


def _rule_state(value: Any) -> Mapping[Any, Any] | None:
    cls = type(value)
    return _own_state(value) if type(cls) is type and cls in _DICTS else None


def _sequence(value: Any) -> bool:
    return type(value) is list or type(value) is tuple


def _children(value: Any) -> Collection[Any] | None:
    if type(value) is list or type(value) is tuple:
        return value
    state = _own_state(value)
    return state.values() if state is not None else None


def _entries(state: Mapping[Any, Any], budget: _Budget) -> dict[str, Any] | None:
    """:func:`_own_state` under the keys the capture gives it; ``None`` when a key may run app code."""
    out: dict[str, Any] = {}
    for k, v in state.items():
        if not budget.take():
            break
        if type(k) is str:
            out[k] = v
        elif type(k) in (int, float, bool):
            out[str(_key(k))] = v
        elif k is not None:
            return None
    return out


def pair_copies(
    capture: _Pass,
    roots: Sequence[tuple[Any, Any, Any]],
    had: dict[int, tuple[Any, frozenset[str]]] | None = None,
) -> bool:
    """Pair handler containers with their delivered copies, using wire indices before stripping."""
    memo = capture.memo
    budget = _Budget()
    pending: list[tuple[Any, Any, Any]] = []
    paired: set[int] = set()
    withheld: list[Any] = []
    complete = True

    def place(live: Any, captured: Any, wire: Any) -> None:
        key = id(live)
        if key in paired:
            return
        kind = list if _sequence(live) else dict
        if type(captured) is kind and type(wire) is kind:
            paired.add(key)
            memo[key] = (live, captured)
            pending.append((live, captured, wire))
        else:
            withheld.append(live)

    def withhold_values(children: Iterable[Any]) -> None:
        for child in children:
            if not budget.take():
                break
            if not _leaf(child):
                withheld.append(child)

    def wire_buffer(value: Any) -> bool | None:
        if type(value) is not dict:
            return issubclass(type(value), _BYTES)
        data = value.get("data") if value.get("type") == "Buffer" else None
        if type(data) is not list:
            return False
        if id(data) not in (budget.buffers or ()) and not budget.take(len(data)):
            return None
        return budget.is_bytes(value)

    def withhold_children(live: Any) -> None:
        nonlocal complete
        if type(live) is set or type(live) is frozenset:
            withhold_values(live)
            return
        children = _children(live)
        if children is not None:
            withhold_values(children)
            return
        if not _has_serializer(live):
            complete = False
            return
        state = _instance_state(live)
        if state is not None:
            withhold_values(state.values())
        for names in _class_dicts(type(live)):
            if "__slots__" not in names:
                continue
            for slot in names.values():
                if not budget.take():
                    return
                if type(slot) is types.MemberDescriptorType:
                    with suppress(AttributeError):
                        child = slot.__get__(live)
                        if not _leaf(child):
                            withheld.append(child)

    for live, captured, wire in roots:
        if _leaf(live):
            memo[id(live)] = (live, captured)
        else:
            place(live, captured, wire)
    while pending and not budget.cut:
        live, captured, wire = pending.pop()
        if _sequence(live):
            if len(wire) != len(live):
                withhold_children(live)
                continue
            copies = iter(captured)
            stripped = len(wire) != len(captured)
            for child, sent in zip(live, wire, strict=True):
                if not budget.take():
                    break
                buffer = wire_buffer(sent) if stripped else False
                if buffer is None:
                    break
                copied = _DROP if buffer else next(copies, _DROP)
                if not _leaf(child):
                    place(child, copied, sent)
            continue
        state = _own_state(live)
        if state is None:
            withhold_children(live)
            continue
        entries = _entries(state, budget)
        if entries is None:
            complete = False
            continue
        if had is not None:
            had[id(live)] = (live, frozenset(entries))
        for key, child in entries.items():
            if not _leaf(child):
                place(child, captured.get(key, _DROP), wire.get(key, _DROP))
    while withheld and not budget.cut:
        live = withheld.pop()
        identity = id(live)
        if identity not in paired:
            paired.add(identity)
            memo[identity] = (live, _DROP)
            withhold_children(live)
    return complete and not budget.cut


def omit_unplaced(capture: _Pass, properties: Mapping[Any, Any], complete: bool) -> Mapping[Any, Any]:
    """Scan the whole rule once and propagate withheld descendants back to the properties reaching them."""
    state = _rule_state(properties)
    if not state:
        return properties
    budget = _Budget()
    parents: dict[int, list[int]] = {}
    omitted: set[int] = set()
    pending = []
    for value in state.values():
        if not budget.take():
            break
        if not _leaf(value):
            pending.append(value)

    seen = set()
    while pending and not budget.cut:
        value = pending.pop()
        key = id(value)
        if key in seen:
            continue
        seen.add(key)
        placed = capture.memo.get(key)
        if placed is not None:
            if placed[1] is _DROP:
                omitted.add(key)
            continue
        if not complete:
            omitted.add(key)
            continue
        for child in _children(value) or ():
            if not budget.take():
                break
            if not _leaf(child):
                parents.setdefault(id(child), []).append(key)
                pending.append(child)

    affected = list(omitted)
    while affected:
        for parent in parents.get(affected.pop(), ()):
            if parent not in omitted:
                omitted.add(parent)
                affected.append(parent)
    if not omitted and not budget.cut:
        return properties
    kept = {}
    for index, (key, value) in enumerate(state.items()):
        if index >= MAX_NODES - 1:
            break
        placed = capture.memo.get(id(value))
        if id(value) not in omitted and (
            not budget.cut or _leaf(value) or (placed is not None and placed[1] is not _DROP)
        ):
            kept[key] = value
    return kept


def prune_deleted(
    captured: Any,
    live: Any,
    had: Mapping[int, tuple[Any, frozenset[str]]] | None = None,
    stop: Collection[int] = (),
) -> None:
    """Remove from ``captured``, a rule's detached properties, the keys the rule deleted from ``live``.

    ``captured`` is a tree, so each of its objects is pruned once, against the live object at its path:
    dicts and plain objects by key, lists by index when both are as long. Serializer output, models and
    the objects in ``stop`` stay as captured. ``had`` limits a paired object to the keys it had when it
    was paired, so a key only its copy has stays.
    """
    pending = [(captured, live)]
    budget = _Budget()
    by_identity: dict[int, dict[str, Any] | None] = {}
    while pending:
        captured, live = pending.pop()
        if id(live) in stop:
            continue
        if type(captured) is list:
            if _sequence(live) and len(live) == len(captured):
                pending.extend(zip(captured, live, strict=True))
            continue
        if type(captured) is not dict:
            continue
        identity = id(live)
        if identity not in by_identity:
            state = _own_state(live)
            known_entries = _entries(state, budget) if state is not None and not budget.cut else None
            by_identity[identity] = None if budget.cut else known_entries
        entries = by_identity[identity]
        if entries is None:
            continue
        known = had.get(id(live)) if had else None
        for key in [k for k in captured if k not in entries and (known is None or k in known[1])]:
            del captured[key]
        pending.extend(
            (v, entries[k]) for k, v in captured.items() if k in entries and type(v) in (dict, list)
        )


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


def _object_state(value: Any) -> Any:
    """Respect Pydantic's public representation; read native fields of other objects."""
    if callable(value) or isinstance(value, _OPAQUE):
        return _DROP
    if any(
        cls.__name__ in ("SecretStr", "SecretBytes") and cls.__module__.startswith("pydantic.")
        for cls in type(value).__mro__
    ):
        return "**********" if len(value) else ""
    if is_dataclass(value) and not isinstance(value, type):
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


class _ArgumentCopies:
    """Match original containers to the copies that actually survive both stripping passes."""

    def __init__(self) -> None:
        self.sources: dict[int, dict[int, Any]] = {}
        self.origins: dict[int, tuple[Any, dict[int, Any]]] = {}
        self.kept: dict[int, tuple[Any, Any]] = {}

    def add(self, live: Any, resolved: Any, origin: Any) -> None:
        if type(resolved) in (dict, list):
            self.sources.setdefault(id(resolved), {})[id(live)] = origin
        else:
            self.kept[id(live)] = (origin, byte_free(resolved))

    def mark(self, source: Any, plain: Any) -> None:
        sources = self.sources.get(id(source))
        if sources is not None:
            self.origins[id(plain)] = (plain, sources)

    def keep(self, plain: Any, detached: Any) -> None:
        origin = self.origins.get(id(plain))
        if origin is not None:
            sources = origin[1]
            for key, live in sources.items():
                self.kept[key] = (live, detached)
            sources.clear()


def _plain(
    value: Any,
    budget: _Budget,
    path: frozenset[int] = frozenset(),
    depth: int = 0,
    copies: _ArgumentCopies | None = None,
) -> Any:
    """Portable container tree: byte buffers and cyclic edges never become text."""
    if value is _NULL:
        return None
    if value is None or isinstance(value, str | bool | int | float):
        return value
    if isinstance(value, datetime | date | time):
        if isinstance(value, datetime) and value.utcoffset() == timedelta(0):
            return value.isoformat(timespec="milliseconds").removesuffix("+00:00") + "Z"
        return value.isoformat()
    if isinstance(value, _BYTES) or id(value) in path or depth >= MAX_DEPTH:
        return _DROP
    inner = path | {id(value)}
    if isinstance(value, Mapping):
        if budget.is_bytes(value):
            return _DROP
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not budget.take():
                if _is_media(value):
                    out = _without_payload(out)
                break
            key = _key(k)
            if key is None:
                continue
            plain = _plain(v, budget, inner, depth + 1, copies)
            if plain is not _DROP:
                out[key] = plain
        if copies is not None:
            copies.mark(value, out)
        return out
    if isinstance(value, Sequence | set | frozenset):
        out_list = []
        for item in value:
            if not budget.take():
                break
            if budget.is_bytes(item) or id(item) in inner:
                continue
            plain = _plain(item, budget, inner, depth + 1, copies)
            if plain is not _DROP:
                out_list.append(plain)
            elif depth + 1 < MAX_DEPTH:
                out_list.append(None)
        if copies is not None:
            copies.mark(value, out_list)
        return out_list
    state = _object_state(value)
    return _plain(state, budget, inner, depth) if state is not _DROP else _DROP


def _plain_or_none(value: Any, budget: _Budget | None = None) -> Any:
    plain = _plain(value, budget or _Budget())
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
    kind = v.get("type")
    return any(k in v for k in _MEDIA_KEYS) or (
        isinstance(kind, str) and (kind in _MEDIA_TYPES or kind == "Buffer")
    )


def _without_payload(v: dict[str, Any]) -> dict[str, Any]:
    """A media mapping the budget cut: its marker may be among what was left out, so its payload goes too."""
    return {k: x for k, x in v.items() if k not in _PAYLOAD_KEYS}


def _is_bytes(v: Any) -> bool:
    """Native byte buffers, ``{"0": 1, "1": 2}`` byte objects and ``{"type": "Buffer", "data": [...]}``."""
    if isinstance(v, bytes | bytearray | memoryview):
        return True
    if not isinstance(v, dict) or not v:
        return False
    if v.get("type") == "Buffer" and isinstance(v.get("data"), list):
        return all(_is_byte(n) for n in v["data"])
    return False


def byte_free(value: Any, budget: _Budget | None = None, *, copies: _ArgumentCopies | None = None) -> Any:
    """Remove native buffers, cyclic edges, media payloads and data URI bodies."""

    def walk(v: Any) -> Any:
        if isinstance(v, str):
            uri = _DATA_URI.match(v)
            return f"data:{uri[1] or ''}" if uri else v
        if isinstance(v, list):
            detached_list = [walk(item) for item in v if not _is_bytes(item)]
            if copies is not None:
                copies.keep(v, detached_list)
            return detached_list
        if isinstance(v, dict):
            media = any(k in _MEDIA_KEYS for k in v) or (
                isinstance(v.get("type"), str) and v["type"] in _MEDIA_TYPES
            )
            detached = {
                k: walk(item)
                for k, item in v.items()
                if not _is_bytes(item) and not (media and k in _PAYLOAD_KEYS)
            }
            if copies is not None:
                copies.keep(v, detached)
            return detached
        return v

    plain = _plain(value, budget or _Budget(), copies=copies)
    return walk(None if plain is _DROP else plain)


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
