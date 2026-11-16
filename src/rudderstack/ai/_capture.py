"""Content capture policy: ``capture_content`` as a boolean or a per-feature mapping (SDK-6888).

Per key, a level's key beats its ``default``; a key not set falls through to the level above (global,
then interaction, MCP wrapper or tracing exporter); nothing set is off. A boolean ``b`` is
``{"default": b}``. ``intent_summary`` and ``spans.http`` count only where set. Masking and length
caps always apply. ``spec/fixtures/capture-policy-v0.1.json`` fixes the rules for every SDK.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypedDict

logger = logging.getLogger("rudderstack.ai")


class SpanCapture(TypedDict, total=False):
    """Which kinds of span content the tracing exporter and SDK spans keep (masked)."""

    default: bool
    """Kinds not set here: message and tool-call content. Not URLs: ``http`` must be set itself."""
    messages: bool
    """Prompt/completion text, system instructions, retrieval, error text and message/choice events."""
    tool_calls: bool
    """``gen_ai.tool.call.arguments`` and ``gen_ai.tool.call.result``."""
    http: bool
    """``url.path``, and ``url.full`` / ``http.url`` / ``http.target`` without the query string."""


class CaptureContent(TypedDict, total=False):
    """Per-feature content capture; unset keys fall through to the level above."""

    default: bool
    """Features not set at this level."""
    answer_text: bool
    """``prompt_text`` and ``response_text``."""
    llm_calls: bool
    """Per-call ``input_messages``, ``output_text`` and ``output_tool_calls``."""
    spans: bool | SpanCapture
    """Span content; a boolean sets every kind except ``http``."""
    feedback_text: bool
    """``feedback_text`` and ``capability_detail``."""
    score_explanation: bool
    """Score ``explanation``."""
    intent_summary: bool
    """``intent_summary``. Only this key gates it; unset keeps it sent as before the policy."""
    call_reason: bool
    """MCP ``call_reason``."""
    error_message: bool
    """MCP ``error_message``."""


_FEATURES = ("answer_text", "llm_calls", "feedback_text", "score_explanation", "call_reason", "error_message")
_POLICY_KEYS = frozenset({"default", "spans", "intent_summary", *_FEATURES})
_SPAN_KEYS = frozenset({"default", "messages", "tool_calls", "http"})
_warned = False


@dataclass(frozen=True)
class SpanKinds:
    """Span content kinds kept, as resolved."""

    messages: bool = False
    tool_calls: bool = False
    http: bool = False


@dataclass(frozen=True)
class ResolvedCapture:
    """The policy in force for one interaction, MCP request or exported span."""

    answer_text: bool = False
    llm_calls: bool = False
    feedback_text: bool = False
    score_explanation: bool = False
    call_reason: bool = False
    error_message: bool = False
    intent_summary: bool | None = None
    """``None``: not set at any level, so ``intent_summary`` is sent as before the policy."""
    fallback: bool = False
    """The ``default`` chain alone, for custom properties named ``intent_summary``."""
    spans: SpanKinds = SpanKinds()

    @property
    def any(self) -> bool:
        """Any text feature on: the old boolean meaning."""
        return (
            self.answer_text
            or self.llm_calls
            or self.feedback_text
            or self.score_explanation
            or self.call_reason
            or self.error_message
            or self.intent_summary is True
            or self.spans.messages
            or self.spans.tool_calls
            or self.spans.http
        )


def _check_keys(value: Mapping[Any, Any], keys: frozenset[str], where: str) -> None:
    for key, v in value.items():
        if key not in keys:
            raise TypeError(f"{where}.{key} is not a capture_content option")
        if key == "spans" and where == "capture_content":
            continue
        # None too: leave a key out to inherit, as None would otherwise fall through to `default`.
        if not isinstance(v, bool):
            raise TypeError(f"{where}.{key} must be a boolean")


def capture_content_of(value: Any) -> bool | CaptureContent | None:
    """``capture_content`` as one level (``None`` = not set).

    A mapping is validated (``TypeError`` for an unknown key or a non-boolean value); anything else is
    coerced with ``bool()``, as before the mapping form, with a warning when it was not a boolean.
    """
    global _warned
    if value is None:
        return None
    if not isinstance(value, Mapping):
        if not isinstance(value, bool) and not _warned:
            _warned = True
            logger.warning(
                "rudderstack.ai: capture_content %s read as %s; pass a boolean or a mapping",
                type(value).__name__,
                bool(value),
            )
        return bool(value)
    _check_keys(value, _POLICY_KEYS, "capture_content")
    spans = value.get("spans", False)
    if not isinstance(spans, bool):
        if not isinstance(spans, Mapping):
            raise TypeError("capture_content.spans must be a boolean or a mapping")
        _check_keys(spans, _SPAN_KEYS, "capture_content.spans")
    # A copy, spans included: later changes to the caller's mappings must not alter installed settings.
    copy = dict(value)
    if isinstance(spans, Mapping):
        copy["spans"] = dict(spans)
    return copy  # type: ignore[return-value]


def _walk(levels: Sequence[Any], pick: Any) -> bool | None:
    """First set value walking from the most specific level up."""
    for level in reversed(levels):
        if level is None:
            continue
        v = pick(level)
        if v is not None:
            return bool(v)
    return None


def _flag(value: Any) -> bool | None:
    return None if value is None else bool(value)


def _feature(name: str) -> Any:
    def pick(level: Any) -> bool | None:
        if isinstance(level, bool):
            return level
        v = level.get(name)
        return _flag(v if v is not None else level.get("default"))

    return pick


def _span_kind(kind: str) -> Any:
    def pick(level: Any) -> bool | None:
        if isinstance(level, bool):
            return level
        spans = level.get("spans")
        if isinstance(spans, bool):
            return spans
        if isinstance(spans, Mapping):
            for v in (spans.get(kind), spans.get("default")):
                if v is not None:
                    return bool(v)
        return _flag(level.get("default"))

    return pick


def _http(level: Any) -> bool | None:
    if isinstance(level, bool):
        return None
    spans = level.get("spans")
    return spans.get("http") if isinstance(spans, Mapping) else None


def resolve_capture(raw: Sequence[Any]) -> ResolvedCapture:
    """Resolves ``capture_content`` levels, most general first (``[global, interaction]``, ...)."""
    # Any non-mapping value is read with bool(), as before the mapping form.
    levels = [None if v is None else v if isinstance(v, Mapping) else bool(v) for v in raw]

    def get(name: str) -> bool:
        return _walk(levels, _feature(name)) or False

    return ResolvedCapture(
        answer_text=get("answer_text"),
        llm_calls=get("llm_calls"),
        feedback_text=get("feedback_text"),
        score_explanation=get("score_explanation"),
        call_reason=get("call_reason"),
        error_message=get("error_message"),
        intent_summary=_walk(levels, lambda lv: None if isinstance(lv, bool) else lv.get("intent_summary")),
        fallback=_walk(levels, lambda lv: lv if isinstance(lv, bool) else lv.get("default")) or False,
        spans=SpanKinds(
            messages=_walk(levels, _span_kind("messages")) or False,
            tool_calls=_walk(levels, _span_kind("tool_calls")) or False,
            http=_walk(levels, _http) or False,
        ),
    )


NO_CAPTURE = ResolvedCapture()


def captures_field(capture: ResolvedCapture, field: str) -> bool:
    """Content property name (snake_case) to the policy that gates it."""
    if field in ("prompt_text", "response_text"):
        return capture.answer_text
    if field in ("feedback_text", "capability_detail"):
        return capture.feedback_text
    if field == "explanation":
        return capture.score_explanation
    if field == "intent_summary":
        return capture.fallback if capture.intent_summary is None else capture.intent_summary
    if field == "call_reason":
        return capture.call_reason
    if field == "error_message":
        return capture.error_message
    if field in ("input_messages", "output_text", "output_tool_calls"):
        return capture.llm_calls
    return capture.any
