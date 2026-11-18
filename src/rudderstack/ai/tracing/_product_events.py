"""Product events from spans (``product_events=True``, explicit mode).

A finished LLM-call span tagged with an open interaction's ``rudderstack.interaction_id`` is recorded
as a call on that interaction, as if a provider wrapper had reported it; a tool span counts a tool
call. Spans outside an interaction produce no product events. Mirrors the Node.js SDK
(``src/tracing/product-events.ts``); ``spec/fixtures/tracing-product-events-v0.1.json`` pins both.
"""

from __future__ import annotations

import json
import logging
import math
import re
from typing import TYPE_CHECKING, Any, Literal

from opentelemetry.trace import StatusCode

from .._core import error_type_for, product_span_owner
from .._structured_output import forced_tool_name
from .._tool_results import parse_tool_output, tool_result_outcome
from ._call_content import span_call_content, span_tool_messages
from ._event import INTERACTION_ID_ATTRIBUTE, as_count, as_string, gen_ai_summary
from ._exporter import INTEGRATION
from ._span_source import span_source

if TYPE_CHECKING:
    from collections.abc import Mapping

    from opentelemetry.sdk.trace import ReadableSpan

    from .._core import AnalyticsClient, Interaction

logger = logging.getLogger("rudderstack.ai.tracing")

LLM_OPERATIONS = frozenset({"chat", "text_completion", "generate_content"})
"""GenAI ``gen_ai.operation.name`` values of one model request (not agents, tools or embeddings)."""
OPENLLMETRY_LLM_REQUEST_TYPES = frozenset({"chat", "completion"})
"""Older OpenLLMetry ``llm.request.type`` values of one model request."""

# AI SDK v7 @ai-sdk/anthropic 4.0.89 / @ai-sdk/openai 4.0.103 src/*-provider.ts;
# google.generative-ai is documented in spec/fixtures/providers-v0.1.json.
# Only these API IDs are aliases: dotted semconv and unknown providers stay intact.
API_PROVIDERS = {
    "anthropic.messages": "anthropic",
    "openai.chat": "openai",
    "openai.responses": "openai",
    "google.generative-ai": "gcp.gemini",
}

SpanRole = Literal["llm", "tool"]
_CONTENT_TEXT = re.compile(r"^llm\.output_messages\.0\.message\.contents\.(\d+)\.message_content\.text$")


def span_role(span: ReadableSpan) -> SpanRole | None:
    """Whether a span is one model call, one tool call or neither.

    The first convention decides: GenAI, OpenInference, Traceloop tools, then older OpenLLMetry.
    """
    a = span.attributes or {}
    operation = as_string(a.get("gen_ai.operation.name"))
    if operation is not None:
        if operation in LLM_OPERATIONS:
            return "llm"
        return "tool" if operation == "execute_tool" else None
    kind = as_string(a.get("openinference.span.kind"))
    if kind is not None:
        kind = kind.upper()
        return "llm" if kind == "LLM" else "tool" if kind == "TOOL" else None
    if a.get("traceloop.span.kind") == "tool":
        return "tool"
    request_type = as_string(a.get("llm.request.type"))
    if request_type is not None:
        return "llm" if request_type in OPENLLMETRY_LLM_REQUEST_TYPES else None
    return None


def record_span(
    span: ReadableSpan,
    analytics: AnalyticsClient | None,
    owner: Interaction | None = None,
    *,
    resolve_owner: bool = True,
) -> None:
    """Record a finished LLM-call or tool span into the open interaction it names.

    Use the owner retained at span start when supplied; a changed ID never redirects it. Spans without
    a start-time ID may resolve a late ID at end only to a unique live owner. Set ``resolve_owner=False``
    when the processor has already decided ownership, including an unresolved start-time ID.
    Other spans, and spans of unknown or ended interactions, are ignored.
    """
    role = span_role(span)
    if role is None:
        return
    a = span.attributes or {}
    interaction_id = as_string(a.get(INTERACTION_ID_ATTRIBUTE))
    if interaction_id is None:
        return
    if owner is not None and owner.id != interaction_id:
        return
    interaction = owner
    if interaction is None and resolve_owner:
        interaction = product_span_owner(interaction_id)
    if interaction is None or not interaction.accepts_span_calls:
        logger.debug("span %r of an unknown or ended interaction (%s) ignored", span.name, interaction_id)
        return
    # Like Node and Go, a tool-only interaction still reports through the processor's client.
    interaction.adopt_analytics(analytics)
    if role == "tool":
        # Without a call ID the span's own ID keys the call: unique, so it is still always counted.
        tool_call_id = _first_string(a, "gen_ai.tool.call.id", "tool_call.id", "tool.id") or (
            f"span:{span.context.span_id:016x}" if span.context is not None else None
        )
        name = _first_string(a, "gen_ai.tool.name", "tool.name", "traceloop.entity.name")
        # Arguments and result only reach declared tool events' callbacks, never an event.
        args = _decoded(
            a, "gen_ai.tool.call.arguments", "input.value", "ai.toolCall.args", "traceloop.entity.input"
        )
        interaction.record_tool_call(
            tool_call_ids=[tool_call_id],
            tool_names=[name],
            tool_args=[args],
            agent_name=_first_string(a, "gen_ai.agent.name", "agent.name"),
            mcp_servers=[_first_string(a, "gen_ai.tool.mcp.server", "mcp.server.name")],
            parent_tool=_first_string(a, "gen_ai.tool.parent.name", "tool.parent.name"),
            span=True,
            started_ns=span.start_time,
        )
        if tool_call_id and span.start_time is not None and span.end_time is not None:
            interaction.record_tool_result(
                tool_call_id,
                # A finished span's outcome is known: ERROR on failure, otherwise left unset.
                **tool_result_outcome(
                    result_parsed=True,
                    error=span.status.status_code == StatusCode.ERROR,
                    error_type=(
                        span_error_type(span) if span.status.status_code == StatusCode.ERROR else None
                    ),
                    duration_ms=(span.end_time - span.start_time) / 1e6,
                    **(
                        {
                            "result": parse_tool_output(
                                _first_string(
                                    a,
                                    "gen_ai.tool.call.result",
                                    "output.value",
                                    "ai.toolCall.result",
                                    "traceloop.entity.output",
                                )
                            )
                        }
                        if any(
                            key in a
                            for key in (
                                "gen_ai.tool.call.result",
                                "output.value",
                                "ai.toolCall.result",
                                "traceloop.entity.output",
                            )
                        )
                        else {}
                    ),
                ),
            )
        return
    interaction.note_integration(INTEGRATION)
    start = span.start_time or 0
    ttft = _seconds(a.get("gen_ai.response.time_to_first_chunk"))
    if ttft is None:
        ttft = _seconds(a.get("gen_ai.client.operation.time_to_first_chunk"))
    # Built only when the event will carry content; core masks and caps it.
    content: dict[str, Any] = {}
    if interaction.captures_span_call_content:
        content["input_messages"], content["output_tool_calls"] = span_call_content(span)
    fields = call_fields(span)
    output = output_text(a)
    interaction.record_span_call(
        span_source=span_source(span, fields, output),
        started_ns=start,
        ended_ns=span.end_time or start,
        output_text=output,
        first_token_ns=None if ttft is None else start + round(ttft * 1e9),
        **fields,
        **content,
    )

    # Read the original request attributes before tracing's content privacy filtering.
    invocation = _mirascope_usage(a.get("llm.invocation_parameters"))
    choice = a.get(
        "gen_ai.request.tool_choice", a.get("gen_ai.request.toolChoice", a.get("ai.prompt.toolChoice"))
    )
    forced = forced_tool_name(invocation) or forced_tool_name(
        {"tool_choice": _mirascope_usage(choice) or choice}
    )
    if forced or interaction.has_structured_tools:
        inputs, outputs = span_tool_messages(span)
        for message in inputs:
            for part in message["parts"]:
                if part.get("type") == "tool_call_response" and isinstance(part.get("id"), str):
                    interaction.record_tool_result(
                        part["id"], **tool_result_outcome(result=part.get("response"), error=False)
                    )
        for message in outputs:
            for part in message["parts"]:
                if forced and part.get("type") == "tool_call" and part.get("name") == forced:
                    interaction.record_tool_call(
                        tool_call_ids=[part.get("id")],
                        tool_names=[forced],
                        tool_args=[part.get("arguments")],
                        _structured_tool_name=forced,
                    )


def call_fields(span: ReadableSpan) -> dict[str, Any]:
    """:meth:`~rudderstack.ai.Interaction.record_call` arguments from a span.

    From GenAI semconv (incl. OpenLLMetry) and OpenInference attributes.
    """
    a = span.attributes or {}
    g = gen_ai_summary(span)
    usage = _mirascope_usage(a.get("mirascope.response.usage"))
    provider = g.get("provider_name") or _first_string(a, "llm.provider", "llm.system")
    provider = provider.lower() if provider else None
    input_tokens = g.get("input_tokens", as_count(a.get("llm.token_count.prompt")))
    output_tokens = g.get("output_tokens", as_count(a.get("llm.token_count.completion")))
    if input_tokens is None:
        input_tokens = as_count(usage.get("input_tokens"))
    if output_tokens is None:
        output_tokens = as_count(usage.get("output_tokens"))
    return {
        # Lower-cased: older OpenLLMetry says "Anthropic", wrappers "anthropic" (response-id de-duplication).
        "provider": API_PROVIDERS.get(provider, provider) if provider else None,
        "model": g.get("response_model")
        or _first_string(a, "llm.response.model_name", "llm.model_name")
        or g.get("request_model")
        or _first_string(a, "llm.request.model_name"),
        "requested_model": g.get("request_model") or _first_string(a, "llm.request.model_name"),
        "input_tokens": input_tokens or 0,
        "output_tokens": output_tokens or 0,
        # Semconv names, then older OpenLLMetry's, then OpenInference's.
        "cached_input_tokens": _first_count(
            a,
            "gen_ai.usage.cache_read.input_tokens",
            "gen_ai.usage.cache_read_input_tokens",
            "llm.token_count.prompt_details.cache_read",
            fallback=usage.get("cache_read_tokens"),
        ),
        "cache_write_tokens": _first_count(
            a,
            "gen_ai.usage.cache_write.input_tokens",
            "gen_ai.usage.cache_creation.input_tokens",
            "gen_ai.usage.cache_creation_input_tokens",
            "llm.token_count.prompt_details.cache_write",
            fallback=usage.get("cache_write_tokens"),
        ),
        "response_id": as_string(a.get("gen_ai.response.id")),
        "finish_reason": (g.get("finish_reasons") or [None])[0]
        or _first_string(a, "llm.finish_reason", "gen_ai.completion.0.finish_reason"),
        "error_type": span_error_type(span) if span.status.status_code == StatusCode.ERROR else None,
        "agent_name": _first_string(a, "gen_ai.agent.name", "agent.name"),
        "usage_known": input_tokens is not None or output_tokens is not None,
    }


def span_error_type(span: ReadableSpan) -> str:
    """Spec ``error_type`` of a failed span: HTTP status, ``error.type``, then the exception event's type."""
    a = span.attributes or {}
    error_type = as_string(a.get("error.type"))
    exceptions = [e for e in span.events if e.name == "exception"]
    exception_type = (
        as_string((exceptions[-1].attributes or {}).get("exception.type")) if exceptions else None
    )
    code = as_string(a.get("http.response.status_code")) or error_type
    status = int(code) if code is not None and code.isdigit() else None  # semconv allows a code as error.type
    return error_type_for(" ".join(n for n in (error_type, exception_type) if n), status)


def output_text(a: Mapping[str, Any]) -> str | None:
    """An LLM span's answer text: ``gen_ai.output.messages``, older OpenLLMetry, then OpenInference."""
    return _gen_ai_output_text(a.get("gen_ai.output.messages")) or (
        as_string(a.get("gen_ai.completion.0.content")) or _open_inference_output_text(a)
    )


def _gen_ai_output_text(value: object) -> str | None:
    """Text parts of GenAI ``gen_ai.output.messages`` (a JSON string)."""
    if not isinstance(value, str):
        return None
    try:
        messages = json.loads(value)
    except ValueError:
        return None
    if not isinstance(messages, list):
        return None
    texts = [
        part["content"]
        for message in messages
        if isinstance(message, dict) and isinstance(message.get("parts"), list)
        for part in message["parts"]
        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("content"), str)
    ]
    return "".join(texts) if texts else None


def _open_inference_output_text(a: Mapping[str, Any]) -> str | None:
    """OpenInference output text: ``message.content``, else the ``message.contents.N`` text parts."""
    content = as_string(a.get("llm.output_messages.0.message.content"))
    if content is not None:
        return content
    parts = sorted((int(m[1]), key) for key in a if (m := _CONTENT_TEXT.match(key)))
    texts = [text for _, key in parts if (text := as_string(a[key])) is not None]
    if texts:
        return "".join(texts)
    return as_string(a.get("output.value")) if a.get("output.mime_type") == "text/plain" else None


def _first_string(a: Mapping[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = as_string(a.get(key))
        if value is not None:
            return value
    return None


def _decoded(a: Mapping[str, Any], *keys: str) -> Any:
    """The first of ``keys`` present, JSON-decoded when it is JSON."""
    value = _first_string(a, *keys)
    if value is None:
        return None
    try:
        return json.loads(value)
    except ValueError:
        return value


def _mirascope_usage(value: object) -> dict[str, Any]:
    """Mirascope 2.8.2 serialize_mirascope_usage: bounded UTF-8 JSON, never inferred totals."""
    try:
        if not isinstance(value, str) or len(value) > 65536 or len(value.encode("utf-8")) > 65536:
            return {}
        usage = json.loads(value, parse_constant=_invalid_json_constant)
        return usage if isinstance(usage, dict) else {}
    except Exception:
        return {}


def _invalid_json_constant(value: str) -> Any:
    """Reject Python's NaN/Infinity extensions, matching JSON.parse."""
    raise ValueError(f"Invalid JSON constant: {value}")


def _first_count(a: Mapping[str, Any], *keys: str, fallback: object = None) -> int:
    for key in keys:
        count = as_count(a.get(key))
        if count is not None:
            return count
    return as_count(fallback) or 0


def _seconds(value: object) -> float | None:
    """A non-negative finite number of seconds."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None
