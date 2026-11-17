"""OTel span ancestry shared by RudderStack processors (SDK-6799 part 3).

A covered inner model-call span is dropped; its exported descendants go out in the SDK owner's trace,
its direct children under the owner span. A child already sent under a model span's original IDs keeps
that parent: the model span is then not covered. The app's spans are never changed.
"""

from __future__ import annotations

import copy
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import SpanContext

from .. import _span_registry
from .._bounded import _evicted, limits

Key = tuple[int, int]


@dataclass(eq=False)
class OtelSpanNode:
    """An OTel span a RudderStack processor saw start."""

    parent: OtelSpanNode | None = None
    owner: Any = None
    """The SDK call covering this span: its subtree exports under that call."""
    published: bool = False
    """A child already went out under this span's original IDs."""


@dataclass(eq=False)
class Delivery:
    """An exporter's view of one ended span: its node, once a processor saw it start."""

    node: OtelSpanNode | None = None
    raw_sent: bool = False


# Shared by every loaded copy of this package (see _span_registry for the lock's rules).
_shared = _span_registry.shared()
_lock = _span_registry.lock
# By live span (start hooks) and by span key (end hooks get another object); kept while the span lives.
_nodes: Any = _shared["nodes"]
_nodes_by_key: dict[Key, Any] = _shared["nodes_by_key"]
# Spans an earlier processor ended inside their own start hook, before a RudderStack processor saw them
# start. Capped at limits.max_map_entries: the check and the insert are one step under the lock.
_awaiting_start: OrderedDict[Key, list[Any]] = _shared["awaiting_start"]


def _key(span: Any) -> Key:
    context = span.get_span_context()
    return (context.trace_id, context.span_id)


def _node(span: Any, key: Key) -> Any:
    node = _nodes.get(span)
    if node is None:
        node = _nodes[span] = OtelSpanNode()
        _nodes_by_key[key] = node
        _span_registry.release_with(span, _nodes_by_key, key, node)
    return node


def observe(span: Any, parent: Any) -> None:
    """Record ``span``'s effective app parent: the span active in its start context, when it is the parent."""
    expected = getattr(span, "parent", None)
    key = _key(span)
    parent_key = None
    if parent is not None and expected is not None:
        context = parent.get_span_context()
        if context.span_id == expected.span_id and context.trace_id == expected.trace_id:
            parent_key = (context.trace_id, context.span_id)
    with _lock:
        _span_registry.drain()
        node = _node(span, key)
        if parent_key is not None:
            node.parent = _node(parent, parent_key)
        for delivery in _awaiting_start.pop(key, None) or ():
            delivery.node = node
            if delivery.raw_sent and node.parent is not None:
                node.parent.published = True


def cover(span: Any, owner: Any) -> None:
    """``span`` is covered by the SDK call ``owner``: its descendants export under that call."""
    key = _key(span)
    with _lock:
        _span_registry.drain()
        _node(span, key).owner = owner


def published(span: Any) -> bool:
    """Whether a child already went out under ``span``'s original IDs."""
    with _lock:
        node = _nodes.get(span)
        return node is not None and node.published


def delivery(span: ReadableSpan) -> Delivery:
    """What an exporter needs to send ``span``, resolved at export (a batch exports later)."""
    key = _key(span)
    cap = limits().max_map_entries
    evicted = False
    with _lock:
        _span_registry.drain()
        node = _nodes_by_key.get(key)
        result = Delivery(node)
        if node is None:
            waiting = _awaiting_start.get(key)
            if waiting is None:
                _awaiting_start[key] = [result]
                while len(_awaiting_start) > cap:
                    _awaiting_start.popitem(last=False)
                    evicted = True
            else:
                waiting.append(result)
    if evicted:  # reported outside the lock: on_error is the app's callback
        _evicted("tracing.awaitingStart", cap)
    return result


def project(span: ReadableSpan, delivery: Delivery) -> ReadableSpan:
    """``span`` as RudderStack sends it: a covered ancestor's subtree moves to its SDK owner's trace."""
    with _lock:
        node = delivery.node
        current, seen, owner = node, set(), None
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            if current.owner is not None:
                owner = current.owner
                break
            current = current.parent
        parent_covered = node is not None and node.parent is not None and node.parent.owner is not None
    context = span.get_span_context()
    if owner is None or context is None:
        return span
    trace_id = int(owner.trace_id, 16)
    original = span.parent
    parent_id = int(owner.span_id, 16) if parent_covered else original.span_id if original else None
    projected = copy.copy(span)
    projected._context = SpanContext(
        trace_id, context.span_id, context.is_remote, context.trace_flags, context.trace_state
    )
    projected._parent = (
        SpanContext(trace_id, parent_id, False, context.trace_flags, context.trace_state)
        if parent_id is not None
        else None
    )
    return projected


def note_sent(span: ReadableSpan, delivery: Delivery, message: dict[str, Any]) -> None:
    """A span sent under its original IDs: its parent can no longer be covered."""
    properties = message["properties"]
    context = span.get_span_context()
    parent = f"{span.parent.span_id:016x}" if span.parent else None
    if (
        context is None
        or properties.get("trace_id") != f"{context.trace_id:032x}"
        or properties.get("parent_span_id") != parent
    ):
        return
    with _lock:
        if delivery.node is None:
            delivery.raw_sent = True
        elif delivery.node.parent is not None:
            delivery.node.parent.published = True
