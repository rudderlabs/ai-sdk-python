"""OTLP/JSON encoding of a single span."""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING, Any

from google.protobuf.json_format import MessageToDict
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans

from ._content import is_content_attribute, is_content_event

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import ReadableSpan

JsonDict = dict[str, Any]


def _hex(value: str) -> str:
    # The protobuf JSON mapping writes bytes as base64; OTLP/JSON requires hex trace and span ids.
    return base64.b64decode(value).hex()


def _attributes(holder: JsonDict, *, strip: bool) -> None:
    attributes = holder.get("attributes", [])
    holder["attributes"] = (
        [kv for kv in attributes if not is_content_attribute(kv["key"])] if strip else attributes
    )


def encode_span(span: ReadableSpan, *, capture_content: bool) -> JsonDict:
    """Encode ``span`` as an OTLP/JSON ``ExportTraceServiceRequest`` holding only that span.

    Uses the official OTLP protobuf encoder and the protobuf JSON mapping, then applies the
    OTLP/JSON rules (integer enums, hex ids) and the field shape shared with the Node SDK:
    ``attributes``/``events``/``links`` and ``status.code`` always present, no ``flags``.
    """
    request: JsonDict = MessageToDict(encode_spans([span]), use_integers_for_enums=True)
    resource_spans: JsonDict = request["resourceSpans"][0]
    resource_spans["resource"].setdefault("attributes", [])
    otlp_span: JsonDict = resource_spans["scopeSpans"][0]["spans"][0]
    for key in ("traceId", "spanId", "parentSpanId"):
        if key in otlp_span:
            otlp_span[key] = _hex(otlp_span[key])
    otlp_span.pop("flags", None)

    strip = not capture_content
    _attributes(otlp_span, strip=strip)
    events = otlp_span.get("events", [])
    if strip:
        events = [e for e in events if not is_content_event(e.get("name", ""))]
    for event in events:
        _attributes(event, strip=strip)
    otlp_span["events"] = events
    links = otlp_span.get("links", [])
    for link in links:
        link["traceId"] = _hex(link["traceId"])
        link["spanId"] = _hex(link["spanId"])
        link.pop("flags", None)
        link.setdefault("attributes", [])
    otlp_span["links"] = links
    status = otlp_span.pop("status", {})
    otlp_span["status"] = {
        "code": status.get("code", 0),
        **({"message": status["message"]} if status.get("message") else {}),
    }
    return request
