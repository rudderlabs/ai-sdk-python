"""The SDK span delivery budget shared by every SDK (FIXTURE-FORMAT.md, "SDK span delivery budget")."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from typing import Any

from ._span_content import is_content_attribute, is_content_event
from ._span_event import message_size, truncate_to_minimum

JsonDict = dict[str, Any]

_MANDATORY_ATTRIBUTES = frozenset(
    {
        "gen_ai.operation.name",
        "gen_ai.provider.name",
        "gen_ai.system",
        "gen_ai.request.model",
        "gen_ai.conversation.id",
        "rudderstack.interaction_id",
        "rudderstack.span_source",
        "user.id",
        "rudderstack.anonymous_id",
    }
)
_MANDATORY_SUMMARY = frozenset({"operation_name", "provider_name", "request_model", "conversation_id"})
_DROPPED_COUNTS = ("droppedAttributesCount", "droppedEventsCount", "droppedLinksCount")
_COMPLETION_KEYS = (
    "trace_id",
    "span_id",
    "parent_span_id",
    "start_time",
    "end_time",
    "duration_ms",
    "status_code",
)

SPAN_COMPLETION_RESERVE_BYTES = 96
"""Space for completion's duration/status and a parent ID assigned by delayed integrations."""


def _parts(message: JsonDict) -> tuple[JsonDict, JsonDict, JsonDict]:
    resource = message["properties"]["otlp"]["resourceSpans"][0]
    scope = resource["scopeSpans"][0]
    return resource, scope, scope["spans"][0]


def _compact_size(value: Any) -> int:
    """Compact-JSON UTF-8 bytes: the shared measure that orders shedding candidates in every SDK."""
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode())


def mandatory_span_core(message: JsonDict) -> JsonDict:
    """One definition of the core admitted before suppression and retained during shedding."""
    core = copy.deepcopy(message)
    properties = core["properties"]
    properties.pop("status_message", None)
    summary = properties.get("gen_ai")
    if isinstance(summary, dict):
        for key in [k for k in summary if k not in _MANDATORY_SUMMARY]:
            del summary[key]
    resource, scope, span = _parts(core)
    span["attributes"] = [a for a in span["attributes"] if a["key"] in _MANDATORY_ATTRIBUTES]
    span["events"] = []
    span["links"] = []
    for key in _DROPPED_COUNTS:
        span.pop(key, None)
    span["status"].pop("message", None)
    resource["resource"]["attributes"] = []
    scope["scope"].pop("attributes", None)
    truncate_to_minimum(core)
    properties["truncated"] = True
    return core


def shed_span_attributes(message: JsonDict, admitted: JsonDict, max_bytes: int) -> None:
    """Remove whole optional fields until ``message`` fits, never the admitted core.

    Content first, then other optional fields; each group is largest compact-JSON value first. Equal
    sizes retain collection order; keyed collections use UTF-8 key order.
    """
    core = copy.deepcopy(admitted)
    properties = message["properties"]
    resource, scope, span = _parts(message)
    _, _, core_span = _parts(core)
    admitted_keys = {a["key"] for a in core_span["attributes"]}
    summary = properties.setdefault("gen_ai", {})
    core_summary = core["properties"].get("gen_ai") or {}
    properties["truncated"] = True
    scope_name = scope["scope"].get("name")

    candidates: list[tuple[bool, int, Callable[[], None]]] = []

    def pop_key(holder: JsonDict, key: str) -> Callable[[], None]:
        def remove() -> None:
            holder.pop(key, None)

        return remove

    def drop_from(values: list[Any], item: Any) -> Callable[[], None]:
        def remove() -> None:
            values[:] = [v for v in values if v is not item]

        return remove

    def attributes(values: list[JsonDict], mandatory: bool = False) -> None:
        for entry in sorted(values, key=lambda e: e["key"].encode()):
            if not (mandatory and entry["key"] in admitted_keys):
                candidates.append(
                    (
                        is_content_attribute(entry["key"], scope_name),
                        _compact_size(entry),
                        drop_from(values, entry),
                    )
                )

    attributes(span["attributes"], mandatory=True)
    attributes(resource["resource"]["attributes"])
    if "attributes" in scope["scope"]:
        attributes(scope["scope"]["attributes"])
    for event in list(span["events"]):
        candidates.append(
            (is_content_event(event["name"]), _compact_size(event), drop_from(span["events"], event))
        )
    for link in list(span["links"]):
        candidates.append((False, _compact_size(link), drop_from(span["links"], link)))
    if "message" in span["status"]:
        candidates.append(
            (True, _compact_size(span["status"]["message"]), pop_key(span["status"], "message"))
        )
    if "status_message" in properties:
        candidates.append(
            (True, _compact_size(properties["status_message"]), pop_key(properties, "status_message"))
        )
    for key in sorted(summary, key=str.encode):
        if key not in core_summary:
            candidates.append((False, _compact_size(summary[key]), pop_key(summary, key)))
    for key in sorted(properties, key=str.encode):
        if key not in core["properties"]:
            candidates.append((False, _compact_size(properties[key]), pop_key(properties, key)))
    for key in _DROPPED_COUNTS:
        if key in span:
            candidates.append((False, _compact_size(span[key]), pop_key(span, key)))
    candidates.sort(key=lambda c: (not c[0], -c[1]))  # stable: equal sizes keep collection order
    for _, _, remove in candidates:
        if message_size(message) <= max_bytes:
            break
        remove()
    if message_size(message) <= max_bytes:
        return
    # Enrichment can change mandatory request values too. Retain their admitted values after
    # exhausting optional fields; IDs, completion timing and status stay current.
    for key in _COMPLETION_KEYS:
        if key in properties:
            core["properties"][key] = properties[key]
        else:
            core["properties"].pop(key, None)
    for key in ("traceId", "spanId", "startTimeUnixNano", "endTimeUnixNano"):
        core_span[key] = span[key]
    if span.get("parentSpanId"):
        core_span["parentSpanId"] = span["parentSpanId"]
    else:
        core_span.pop("parentSpanId", None)
    core_span["status"] = {"code": span["status"]["code"]}
    core["messageId"] = message["messageId"]
    core["timestamp"] = message["timestamp"]
    message.update(core)
