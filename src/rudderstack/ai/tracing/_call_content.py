"""Model-call span content for ``product_events``; core masks, caps and gates the result.

Shared mapping: Node.js SDK ``src/tracing/call-content.ts``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from .._call_content import (
    GenAiMessage,
    GenAiPart,
    GenAiToolCall,
    blob_part,
    message,
    messages,
    other_part,
    reasoning_part,
    text_part,
    tool_call_part,
    tool_response_part,
    uri_part,
)
from ._event import as_string

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import ReadableSpan

_ROLES = {"developer": "system", "instructions": "system", "model": "assistant", "ai": "assistant"}
_ROLES |= {"function": "tool", "human": "user"}
_INDEX = re.compile(r"^\d+$")


def _first(*values: Any) -> Any:
    """The first value that is not ``None`` (JavaScript ``??``)."""
    return next((v for v in values if v is not None), None)


def _role_of(role: Any) -> str | None:
    """Provider role names onto the four GenAI roles."""
    if not isinstance(role, str) or role == "":
        return None
    r = role.lower()
    return _ROLES.get(r, r)


def _reject_constant(_: str) -> Any:
    """NaN and Infinity are not JSON."""
    raise ValueError


def _parsed(value: Any) -> Any:
    """A JSON-string attribute parsed; sequences of JSON strings (one per message) too."""
    if isinstance(value, str):
        try:
            return json.loads(value, parse_constant=_reject_constant)
        except (ValueError, RecursionError):
            return None
    if isinstance(value, list | tuple):
        return [_parsed(v) if isinstance(v, str) else v for v in value]
    return value


def _modality(value: Any) -> str:
    return value if isinstance(value, str) and value else "image"


def _gen_ai_part(p: Any) -> list[GenAiPart]:
    """One GenAI semconv part (``{type, content | id, name, arguments | modality, uri ...}``)."""
    if isinstance(p, str):
        return text_part(p)
    if not isinstance(p, dict):
        return []
    kind = p.get("type")
    if kind == "text":
        return text_part(_first(p.get("content"), p.get("text")))
    if kind in ("reasoning", "thinking"):
        return reasoning_part(_first(p.get("content"), p.get("text")))
    if kind == "tool_call":
        return tool_call_part(p.get("id"), p.get("name"), p.get("arguments"))
    if kind == "tool_call_response":
        return [tool_response_part(p.get("id"), _first(p.get("response"), p.get("result")))]
    if kind == "uri":
        return uri_part(_modality(p.get("modality")), p.get("uri"), p.get("mime_type"))
    if kind == "blob":
        return [blob_part(_modality(p.get("modality")), p.get("mime_type"))]
    return other_part(kind)


def _legacy_tool_calls(value: Any) -> list[GenAiPart]:
    """Tool calls of the older ``{role, content, tool_calls}`` shape (OpenAI-style or flat)."""
    if not isinstance(value, list):
        return []
    out: list[GenAiPart] = []
    for t in value:
        if not isinstance(t, dict):
            continue
        fn = t["function"] if isinstance(t.get("function"), dict) else t
        out += tool_call_part(t.get("id"), fn.get("name"), fn.get("arguments"))
    return out


def _content_parts(content: Any) -> list[GenAiPart]:
    """Text of a ``content`` that is a string or a list of ``{type: 'text', text | content}`` blocks."""
    if isinstance(content, str):
        return text_part(content)
    if isinstance(content, list):
        return [part for p in content for part in _gen_ai_part(p)]
    return []


def _gen_ai_message(m: Any) -> GenAiMessage | None:
    """One message of ``gen_ai.input.messages`` / ``gen_ai.output.messages``, in either shape."""
    if not isinstance(m, dict):
        return None
    role = _role_of(m.get("role")) or "assistant"
    if isinstance(m.get("parts"), list):
        return message(role, [part for p in m["parts"] for part in _gen_ai_part(p)])
    if role == "tool" and m.get("content") is not None:
        return message(role, [tool_response_part(m.get("tool_call_id"), m["content"])])
    return message(role, _content_parts(m.get("content")) + _legacy_tool_calls(m.get("tool_calls")))


def _gen_ai_messages(value: Any) -> list[GenAiMessage]:
    parsed = _parsed(value)
    return messages([_gen_ai_message(m) for m in parsed]) if isinstance(parsed, list) else []


def _indexes(a: Mapping[str, Any], prefix: str) -> list[int]:
    """Sorted distinct N of the attribute keys ``<prefix>.N...``."""
    found: set[int] = set()
    head = f"{prefix}."
    for key in a:
        if key.startswith(head):
            n = key[len(head) :].split(".", 1)[0]
            if _INDEX.match(n):
                found.add(int(n))
    return sorted(found)


def _legacy_message(a: Mapping[str, Any], base: str, n: int) -> GenAiMessage | None:
    """Legacy ``gen_ai.prompt.N.*`` / ``gen_ai.completion.N.*`` (OpenLLMetry) message ``n``."""
    at = f"{base}.{n}"
    role = _role_of(a.get(f"{at}.role")) or ("assistant" if base.endswith("completion") else "user")
    content = a.get(f"{at}.content")
    if role == "tool" and content is not None:
        return message(role, [tool_response_part(a.get(f"{at}.tool_call_id"), content)])
    calls = [
        part
        for i in _indexes(a, f"{at}.tool_calls")
        for part in tool_call_part(
            a.get(f"{at}.tool_calls.{i}.id"),
            a.get(f"{at}.tool_calls.{i}.name"),
            a.get(f"{at}.tool_calls.{i}.arguments"),
        )
    ]
    return message(role, text_part(as_string(content)) + calls)


def _open_inference_message(a: Mapping[str, Any], base: str, n: int) -> GenAiMessage | None:
    """OpenInference ``llm.{input,output}_messages.N.message.*`` message ``n``."""
    at = f"{base}.{n}.message"
    role = _role_of(a.get(f"{at}.role")) or ("assistant" if "output" in base else "user")
    content = a.get(f"{at}.content")
    if role == "tool":
        response = _first(content, a.get(f"{at}.contents.0.message_content.text"))
        return message(role, [tool_response_part(a.get(f"{at}.tool_call_id"), response)])
    blocks: list[GenAiPart] = []
    for i in _indexes(a, f"{at}.contents"):
        c = f"{at}.contents.{i}.message_content"
        kind = as_string(a.get(f"{c}.type"))
        if kind == "image":
            blocks += uri_part("image", a.get(f"{c}.image.image.url"))
        elif kind is None or kind == "text":
            blocks += text_part(a.get(f"{c}.text"))
        else:
            blocks += other_part(kind)
    calls: list[GenAiPart] = []
    for i in _indexes(a, f"{at}.tool_calls"):
        t = f"{at}.tool_calls.{i}.tool_call"
        calls += tool_call_part(
            a.get(f"{t}.id"), a.get(f"{t}.function.name"), a.get(f"{t}.function.arguments")
        )
    return message(role, text_part(as_string(content)) + blocks + calls)


def _input_of(a: Mapping[str, Any]) -> list[GenAiMessage]:
    """Input messages from the first convention the span carries: GenAI, legacy, then OpenInference."""
    if gen_ai := _gen_ai_messages(a.get("gen_ai.input.messages")):
        return gen_ai
    if legacy := messages([_legacy_message(a, "gen_ai.prompt", n) for n in _indexes(a, "gen_ai.prompt")]):
        return legacy
    return messages(
        [_open_inference_message(a, "llm.input_messages", n) for n in _indexes(a, "llm.input_messages")]
    )


def _output_of(a: Mapping[str, Any]) -> list[GenAiMessage]:
    """Output messages in the same order of conventions; the first choice only for the indexed ones."""
    if gen_ai := _gen_ai_messages(a.get("gen_ai.output.messages")):
        return gen_ai
    if legacy := messages([_legacy_message(a, "gen_ai.completion", 0)]):
        return legacy
    return messages([_open_inference_message(a, "llm.output_messages", 0)])


def _system_instructions(value: Any) -> GenAiMessage | None:
    """``gen_ai.system_instructions``: a string, or a JSON list of parts (or ``{type, content}``)."""
    parsed = _parsed(value) if isinstance(value, str) else None
    source = parsed if isinstance(parsed, list | dict) else value
    parts = (
        [part for p in source for part in _gen_ai_part(p)]
        if isinstance(source, list | tuple)
        else _gen_ai_part(source)
    )
    return message("system", parts)


def span_call_content(span: ReadableSpan) -> tuple[list[GenAiMessage], list[GenAiToolCall]]:
    """``(input_messages, output_tool_calls)`` of a model-call span. Call only when capturing."""
    a = span.attributes or {}
    input_messages = _input_of(a)
    system = _system_instructions(a.get("gen_ai.system_instructions"))
    # A system message already leading the input is the same prompt; do not repeat it.
    lead = (
        [system]
        if system and system["parts"] and not (input_messages and input_messages[0]["role"] == "system")
        else []
    )
    tool_calls: list[GenAiToolCall] = []
    for m in _output_of(a):
        for p in m["parts"]:
            if p.get("type") == "tool_call" and isinstance(p.get("name"), str):
                tool_calls.append(
                    {
                        **({"id": p["id"]} if "id" in p else {}),
                        "name": p["name"],
                        **({"arguments": p["arguments"]} if "arguments" in p else {}),
                    }
                )
    return lead + input_messages, tool_calls


def span_tool_messages(span: ReadableSpan) -> tuple[list[GenAiMessage], list[GenAiMessage]]:
    """Tool identities and outcomes for accounting, regardless of content capture."""
    a = span.attributes or {}
    return _input_of(a), _output_of(a)
