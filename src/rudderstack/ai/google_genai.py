"""Google Gen AI (``google-genai``) integration, for the Gemini API and Vertex AI.

Input is prompt + tool-use prompt (prompt already includes cached tokens); output is candidates +
thoughts. Thoughts also appear as reasoning tokens, so input + output matches Google's total
without pricing anything twice.
"""

from __future__ import annotations

import copy
import functools
import inspect
from collections.abc import Callable, Iterable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, cast

from ._call_content import (
    Projection,
    blob_part,
    message,
    messages,
    modality_of,
    other_part,
    reasoning_part,
    text_part,
    tool_call_part,
    tool_calls,
    tool_response_part,
    uri_part,
)
from ._core import AnalyticsClient, Interaction, _call_details, safe_call
from ._intercept import BaseStreamObserver, build_interceptor, get, shown_child
from ._providers import gemini_finish_reason
from ._proxy import ClientProxy, Interceptor, Path
from ._tool_results import tool_result_outcome

__all__ = ["wrap_google_genai"]

INTEGRATION = "google-genai"


def _field(obj: Any, snake: str, camel: str) -> Any:
    """A field of an SDK object (snake_case) or of a raw JSON dict (camelCase)."""
    value = get(obj, snake)
    return get(obj, camel) if value is None else value


def _count(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        return 0
    return round(value)


@dataclass
class _Usage:
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int | None
    cached_input_tokens: int

    def __add__(self, other: _Usage) -> _Usage:
        reasoning = (
            None
            if self.reasoning_tokens is None and other.reasoning_tokens is None
            else (self.reasoning_tokens or 0) + (other.reasoning_tokens or 0)
        )
        return _Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            reasoning,
            self.cached_input_tokens + other.cached_input_tokens,
        )


def _sum(a: _Usage | None, b: _Usage | None) -> _Usage | None:
    return b if a is None else a if b is None else a + b


def _usage(usage: Any) -> _Usage | None:
    if usage is None:
        return None
    thoughts = _field(usage, "thoughts_token_count", "thoughtsTokenCount")
    return _Usage(
        _count(_field(usage, "prompt_token_count", "promptTokenCount"))
        + _count(_field(usage, "tool_use_prompt_token_count", "toolUsePromptTokenCount")),
        _count(_field(usage, "candidates_token_count", "candidatesTokenCount")) + _count(thoughts),
        None if thoughts is None else _count(thoughts),
        _count(_field(usage, "cached_content_token_count", "cachedContentTokenCount")),
    )


def _parts(content: Any) -> list[Any]:
    return list(get(content, "parts") or [])


def _response_parts(response: Any) -> list[Any]:
    return [
        part for candidate in get(response, "candidates") or [] for part in _parts(get(candidate, "content"))
    ]


def _enum(value: Any) -> str | None:
    raw = getattr(value, "value", value)
    return str(raw) if raw else None


def _finish_reason(response: Any, called_tool: bool) -> str | None:
    """Gemini's finish reason as a spec ``finish_reason``; unknown values pass through.

    Gemini says ``STOP`` for a function call too, so a call in the parts makes it ``tool_calls``.
    A blocked prompt (no candidates, a ``prompt_feedback.block_reason``) is ``content_filter``.
    """
    candidates = get(response, "candidates") or []
    raw = _enum(_field(candidates[0], "finish_reason", "finishReason")) if candidates else None
    if raw is None:
        blocked = _field(_field(response, "prompt_feedback", "promptFeedback"), "block_reason", "blockReason")
        return "content_filter" if _enum(blocked) else None
    if raw == "STOP" and called_tool:
        return "tool_calls"
    return gemini_finish_reason(raw)


# Gemini's hosted code execution tool: each ``executable_code`` part is one call it ran.
CODE_EXECUTION = "code_execution"


def _executable_code(part: Any) -> Any:
    return _field(part, "executable_code", "executableCode")


def _has_call(parts: Iterable[Any]) -> bool:
    return any(_function_call(part) is not None for part in parts)


def _text(parts: Iterable[Any]) -> str:
    """Answer text, without thought summaries."""
    return "".join(get(part, "text") or "" for part in parts if not get(part, "thought"))


def _function_call(part: Any) -> Any:
    return _field(part, "function_call", "functionCall")


def _function_response_value(response: Any) -> Any:
    body = get(response, "response") or {}
    error = get(body, "error")
    return error if error is not None else (get(body, "output") if "output" in body else body)


def _record_function_responses(
    interaction: Interaction, parts: Iterable[Any], calls: Iterable[Any] = ()
) -> None:
    """A function response's outcome: Google's convention is an ``error`` key for a failure.

    Automatic function calling leaves the call's ID out of its response: it is taken from ``calls``,
    the parts of the model turn answered, by name in order.
    """
    unanswered = [call for p in calls if (call := _function_call(p)) is not None]
    for part in parts:
        response = _field(part, "function_response", "functionResponse")
        if response is None:
            continue
        call_id = get(response, "id")
        if call_id is None:
            answered = next((c for c in unanswered if get(c, "name") == get(response, "name")), None)
            if answered is not None:
                unanswered.remove(answered)
                call_id = get(answered, "id")
        body = get(response, "response") or {}
        error = get(body, "error")
        output = get(body, "output")
        interaction.record_tool_result(
            call_id,
            _tool_name=get(response, "name"),
            _capture_result=Projection(response, _function_response_value),
            **tool_result_outcome(
                error=error is not None,
                result=error if error is not None else (output if "output" in body else body),
            ),
        )


def _request_parts(value: Any) -> list[Any]:
    """The ``parts`` of request contents: a string, a part, a content, or a list of those."""
    if isinstance(value, list | tuple):
        return [part for item in value for part in _request_parts(item)]
    if value is None or isinstance(value, str):
        return []
    parts = get(value, "parts")
    return list(parts) if isinstance(parts, list) else [value]


# Part fields that qualify another field instead of being a part kind.
_PART_META = {"thought", "thought_signature", "video_metadata", "media_resolution"}


def _part_kind(part: Any) -> str | None:
    """The first set field of a part nothing above maps, camelCase as Node reports it."""
    if isinstance(part, dict):
        keys = [k for k, v in part.items() if v is not None]
    else:
        fields = getattr(type(part), "model_fields", {})
        keys = [k for k in fields if get(part, k) is not None]
    for key in keys:
        snake = "".join(f"_{c.lower()}" if c.isupper() else c for c in key)
        if snake not in _PART_META:
            head, *rest = str(key).split("_")
            return str(head + "".join(w.capitalize() for w in rest))
    return None


def _input_part(part: Any) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """One request part as GenAI parts, or a function response to send as its own ``tool`` message."""
    if isinstance(part, str):
        return text_part(part), None
    if part is None:
        return [], None
    text = get(part, "text")
    if isinstance(text, str):
        return (reasoning_part(text) if get(part, "thought") is True else text_part(text)), None
    if (call := _function_call(part)) is not None:
        return tool_call_part(get(call, "id"), get(call, "name"), get(call, "args")), None
    if (response := _field(part, "function_response", "functionResponse")) is not None:
        return [], tool_response_part(get(response, "id"), get(response, "response"))
    if (blob := _field(part, "inline_data", "inlineData")) is not None:
        mime = _field(blob, "mime_type", "mimeType")
        return [blob_part(modality_of(mime), mime)], None
    if (file := _field(part, "file_data", "fileData")) is not None:
        mime = _field(file, "mime_type", "mimeType")
        return uri_part(modality_of(mime), _field(file, "file_uri", "fileUri"), mime), None
    return other_part(_part_kind(part)), None


def _part_messages(role: str, parts: list[Any]) -> list[dict[str, Any]]:
    """Parts under ``role``; a function response is its own ``tool`` message, in order."""
    out: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal current
        if current:
            out.append(message(role, current))
        current = []

    for part in parts:
        mapped, response = _input_part(part)
        if response is not None:
            flush()
            out.append(message("tool", [response]))
        else:
            current.extend(mapped)
    flush()
    return out


def _has_parts(value: Any) -> bool:
    return not isinstance(value, str) and isinstance(get(value, "parts"), list)


def _content_messages(value: Any) -> list[dict[str, Any]]:
    """Request contents (a string, a part, a content, or a list of those) as messages.

    Like the SDK, a list of strings and parts is one user turn.
    """
    if isinstance(value, list | tuple):
        if any(_has_parts(v) for v in value):
            return [m for v in value for m in _content_messages(v)]
        return _part_messages("user", list(value))
    if _has_parts(value):
        return _part_messages("assistant" if get(value, "role") == "model" else "user", get(value, "parts"))
    return _part_messages("user", [value])


def _input_messages(system: Any, *turns: Any) -> list[dict[str, Any]]:
    """The conversation sent on the call's first request: system instruction, history, the new turn."""
    lead = [] if system is None else [message("system", m["parts"]) for m in _content_messages(system)]
    return messages([*lead, *(m for turn in turns for m in _content_messages(turn))])


def _record_request(interaction: Interaction, kwargs: dict[str, Any]) -> None:
    _record_function_responses(interaction, _request_parts(_request(kwargs)))


def _note_input(interaction: Interaction, kwargs: dict[str, Any], chat: Any = None) -> None:
    """Keep the request as the call's ``input_messages`` in the call scope, where ``record_call`` reads it."""
    details = _call_details.get()
    if details is None or not interaction.captures_wrapper_content:
        return
    config = kwargs.get("config")
    system = _field(config, "system_instruction", "systemInstruction")
    history: Any = None
    if chat is not None:  # a chat sends its curated history before the new message
        history = list(chat.get_history(curated=True))
        if system is None:
            system = _field(get(chat, "_config"), "system_instruction", "systemInstruction")
    from ._call_content import _Pass, capture_value

    with interaction._sdk_scope():
        capture = _Pass()
        if "wrapper_span" in details or "invocation_span" in details:
            details["content_capture"] = capture
        details["input_messages"] = capture_value(
            [system, history, _request(kwargs)], lambda v: _input_messages(*v), capture=capture
        )


def _request(kwargs: dict[str, Any]) -> Any:
    return kwargs.get("contents", kwargs.get("message"))


def _afc_turns(response: Any) -> list[tuple[Any, Any]]:
    """The model turns automatic function calling ran before the final response.

    They are the trailing (model ``function_call``, user ``function_response``) pairs of its
    history. Earlier turns are the caller's own contents (chat history included) and were
    counted when they happened.
    """
    return _trailing_turns(
        list(_field(response, "automatic_function_calling_history", "automaticFunctionCallingHistory") or [])
    )


def _trailing_turns(history: list[Any]) -> list[tuple[Any, Any]]:
    turns: list[tuple[Any, Any]] = []
    i = len(history) - 2
    while i >= 0:
        call, result = history[i], history[i + 1]
        if not any(_function_call(p) is not None for p in _parts(call)):
            break
        if not any(_field(p, "function_response", "functionResponse") is not None for p in _parts(result)):
            break
        turns.insert(0, (call, result))
        i -= 2
    return turns


def _record_response(
    provider: str, afc_turns: Callable[[Any], list[tuple[Any, Any]]] = _afc_turns
) -> Callable[[Interaction, Any, str | None, int, dict[str, Any]], None]:
    def record(
        interaction: Interaction,
        response: Any,
        requested_model: str | None,
        started_ns: int,
        _kwargs: dict[str, Any] | None = None,
    ) -> None:
        usage = _usage(_field(response, "usage_metadata", "usageMetadata"))
        turns = afc_turns(response)
        parts = _response_parts(response)
        interaction._note_answer(_text(parts))
        calls = [
            (get(call, "id"), get(call, "name"), get(call, "args"))
            if (call := _function_call(part)) is not None
            else (None, CODE_EXECUTION, None)
            for part in _call_parts(turns, parts)
        ]

        def shown_args(part: Any, position: int, shown: Any) -> Any:
            """``part``'s call arguments as the response's serializers show it; ``None`` if left out."""
            found = shown_child(
                _call_parts(afc_turns(shown), _response_parts(shown)), part, position, _call_id
            )
            return get(_function_call(found), "args")

        recorded = interaction.record_call(
            output_text=Projection(response, lambda r: _text(_response_parts(r)) or None),
            # With automatic function calling: the final text and every call it made.
            output_tool_calls=Projection(
                response,
                lambda r: tool_calls(
                    [
                        {"id": get(c, "id"), "name": get(c, "name"), "args": get(c, "args")}
                        if (c := _function_call(p)) is not None
                        else {"name": CODE_EXECUTION}
                        for p in [*(p for call, _ in afc_turns(r) for p in _parts(call)), *_response_parts(r)]
                        if _function_call(p) is not None or _executable_code(p) is not None
                    ]
                ),
            )
            if interaction.captures_wrapper_content
            else None,
            provider=provider,
            model=_field(response, "model_version", "modelVersion") or requested_model,
            requested_model=requested_model,
            input_tokens=usage.input_tokens if usage else 0,
            output_tokens=usage.output_tokens if usage else 0,
            reasoning_tokens=usage.reasoning_tokens if usage else None,
            cached_input_tokens=usage.cached_input_tokens if usage else 0,
            # Automatic function calling made more requests; only the last one's usage is returned.
            call_count=len(turns) + 1,
            usage_known=usage is not None and not turns,
            response_id=_field(response, "response_id", "responseId"),
            finish_reason=_finish_reason(response, _has_call(parts)),
            started_ns=started_ns,
        )
        if not recorded:
            return
        if calls:
            interaction.record_tool_call(
                tool_call_ids=[c[0] for c in calls],
                tool_names=[c[1] for c in calls],
                tool_args=[c[2] for c in calls],
                _capture_args=[
                    Projection(response, functools.partial(shown_args, part, position))
                    for position, part in enumerate(_call_parts(turns, parts))
                ],
            )
        for call, result in turns:
            _record_function_responses(interaction, _parts(result), _parts(call))

    return record


def _apply_partial_arg(args: dict[str, Any], partial: Any) -> None:
    """Sets a streamed argument at a ``$.a.b`` path; strings that continue are appended."""
    path = _field(partial, "json_path", "jsonPath")
    keys = path[2:].split(".") if isinstance(path, str) and path.startswith("$.") else []
    if not keys or "" in keys:
        return
    value: Any = None
    for snake, camel in (
        ("string_value", "stringValue"),
        ("number_value", "numberValue"),
        ("bool_value", "boolValue"),
    ):
        if (value := _field(partial, snake, camel)) is not None:
            break
    else:
        if _field(partial, "null_value", "nullValue") is None:
            return
    target = args
    for key in keys[:-1]:
        nxt = target.get(key)
        if not isinstance(nxt, dict):
            nxt = target[key] = {}
        target = nxt
    current = target.get(keys[-1])
    target[keys[-1]] = current + value if isinstance(value, str) and isinstance(current, str) else value


_SENT = "google_genai_sent"  # call details key: the call's _Sent
_GENERATE = (":generateContent", ":streamGenerateContent")


@dataclass
class _Sent:
    """The requests google-genai sent for one call; automatic function calling sends one per round."""

    count: int = 0
    first: int | None = None  # contents in the first request
    turns: list[tuple[Any, Any]] = field(default_factory=list)  # rounds the latest request sent back

    @property
    def calls(self) -> list[Any]:
        return [call for content, _ in self.turns for p in _parts(content) if (call := _function_call(p))]

    def sending(self, request_dict: Any) -> None:
        contents = list(get(request_dict, "contents") or [])
        if self.first is None:
            self.first = len(contents)
        else:
            self.turns = _trailing_turns(contents[self.first :])
        self.count += 1

    def record_results(self, interaction: Interaction) -> None:
        """The function responses of the rounds sent: what the call's tools returned."""
        for call, result in self.turns:
            _record_function_responses(interaction, _parts(result), _parts(call))


# The call whose automatic function calling tools are running: their requests aren't its rounds.
_running_tools: ContextVar[_Sent | None] = ContextVar("rudderstack_google_genai_running_tools", default=None)


def _track_requests() -> None:
    """Note each request google-genai sends during a tracked call (patched once per process)."""
    from google.genai import _extra_utils
    from google.genai._api_client import BaseApiClient

    def sending(path: Any, request_dict: Any) -> None:
        sent = (_call_details.get() or {}).get(_SENT)
        if (
            sent is not None
            and sent is not _running_tools.get()
            and str(path).split("?", 1)[0].endswith(_GENERATE)
        ):
            sent.sending(request_dict)

    def tracked(original: Callable[..., Any]) -> Callable[..., Any]:
        if inspect.iscoroutinefunction(original):

            @functools.wraps(original)
            async def send_async(
                self: Any, http_method: Any, path: Any, request_dict: Any, *a: Any, **k: Any
            ) -> Any:
                safe_call(sending, path, request_dict)
                return await original(self, http_method, path, request_dict, *a, **k)

            send: Any = send_async
        else:

            @functools.wraps(original)
            def send(self: Any, http_method: Any, path: Any, request_dict: Any, *a: Any, **k: Any) -> Any:
                safe_call(sending, path, request_dict)
                return original(self, http_method, path, request_dict, *a, **k)

        send._rudderstack = True
        return cast(Callable[..., Any], send)

    def tools(original: Callable[..., Any]) -> Callable[..., Any]:
        if inspect.iscoroutinefunction(original):

            @functools.wraps(original)
            async def run_async(*a: Any, **k: Any) -> Any:
                token = _running_tools.set((_call_details.get() or {}).get(_SENT))
                try:
                    return await original(*a, **k)
                finally:
                    _running_tools.reset(token)

            run: Any = run_async
        else:

            @functools.wraps(original)
            def run(*a: Any, **k: Any) -> Any:
                token = _running_tools.set((_call_details.get() or {}).get(_SENT))
                try:
                    return original(*a, **k)
                finally:
                    _running_tools.reset(token)

        run._rudderstack = True
        return cast(Callable[..., Any], run)

    for owner, names, wrap in (
        (BaseApiClient, ("request", "request_streamed", "async_request", "async_request_streamed"), tracked),
        (_extra_utils, ("get_function_response_parts", "get_function_response_parts_async"), tools),
    ):
        for name in names:
            original = getattr(owner, name)
            if not getattr(original, "_rudderstack", False):
                setattr(owner, name, wrap(original))


def _failed_calls(interaction: Interaction, details: dict[str, Any]) -> int:
    """A failed call's model calls: one per request sent, with the function calls of earlier rounds."""
    sent = details.get(_SENT)
    if sent is None or sent.count < 2:
        return 1
    if sent.calls:
        interaction.record_tool_call(
            tool_call_ids=[get(c, "id") for c in sent.calls],
            tool_names=[get(c, "name") for c in sent.calls],
            tool_args=[get(c, "args") for c in sent.calls],
        )
        sent.record_results(interaction)
    return int(sent.count)


class _GoogleStreamObserver(BaseStreamObserver):
    """Gemini stream usage is a running total for the request: the last value wins, never a sum.

    Content after a finish reason starts the next AFC request; add its usage to earlier requests.
    Older SDKs expose unstreamed function requests in later chunks' history: count them with unknown usage.
    """

    def __init__(self, interaction: Interaction, ephemeral: bool, model: str | None, provider: str) -> None:
        super().__init__(interaction, ephemeral, model, provider)
        self._done: _Usage | None = None
        self._current: _Usage | None = None
        self._request_finished = False
        self._request_called_tool = False
        self.afc_enabled = True
        self._open: int | None = None  # the tool call whose arguments are still streaming
        self._history_turns: list[tuple[Any, Any]] = []

    def on_chunk(self, chunk: Any) -> bool:
        parts = _response_parts(chunk)
        # A usage-only chunk after the finish still belongs to the finished request.
        if self._request_finished and parts:
            self._done = _sum(self._done, self._current)
            self._current = None
            self.call_count += 1
            self._request_finished = False
            self._request_called_tool = False
        self.model = _field(chunk, "model_version", "modelVersion") or self.model
        self.response_id = _field(chunk, "response_id", "responseId") or self.response_id
        self._current = _usage(_field(chunk, "usage_metadata", "usageMetadata")) or self._current
        for part in parts:
            text = get(part, "text")
            call = _function_call(part)
            if text or call is not None:
                self.note_first_token()
            shown = self.shown(part) if text or call is not None else part  # one serializer pass per part
            if text and not get(part, "thought"):
                self.add_text(get(shown, "text"))
            if call is not None:
                self._note_call(call, _function_call(shown))
            elif _executable_code(part) is not None:
                self.tool_call_ids.append(None)
                self.tool_names.append(CODE_EXECUTION)
                self.tool_args.append(None)
        if _has_call(parts):
            self._request_called_tool = True
        reason = _finish_reason(chunk, self._request_called_tool)
        if reason:
            self.finish_reason = reason
            self._request_finished = True
        turns = _afc_turns(chunk)
        if len(turns) > len(self._history_turns):
            self._history_turns = turns
        total = _sum(self._done, self._current)
        if total is not None:
            self.input_tokens = total.input_tokens
            self.output_tokens = total.output_tokens
            self.reasoning_tokens = total.reasoning_tokens
            self.cached_input_tokens = total.cached_input_tokens
        return True

    def stream_complete(self) -> bool:
        """Only the current AFC request's terminal can complete the stream."""
        return self._request_finished and not (self.afc_enabled and self._request_called_tool)

    def finish(self, status: str | None, exc: BaseException | None) -> None:
        handle = self.details.get("wrapper_span")
        if status is None and not self.stream_complete() and handle is not None and handle.span_id:
            status, exc = "error", RuntimeError("incomplete stream: no final response")
        unseen = len(self._history_turns) + 1 - self.call_count
        if unseen > 0:
            for content, _ in self._history_turns[:unseen]:
                for part in _parts(content):
                    if (call := _function_call(part)) is not None:
                        self.tool_call_ids.append(get(call, "id"))
                        if self.interaction.captures_wrapper_content:
                            shown = _function_call(self.shown(part))
                            self.tool_shown_ids[len(self.tool_call_ids) - 1] = get(shown, "id")
                        self.tool_names.append(get(call, "name"))
                        self.tool_args.append(get(call, "args"))
            self.call_count += unseen
            self.usage_complete = False
        sent = self.details.get(_SENT)
        if status == "error" and sent is not None and sent.count > self.call_count:
            # Every request sent is a call: the failed one, and rounds the SDK read without yielding.
            unseen_calls = sent.calls[len(self.tool_call_ids) :]
            for call in unseen_calls:
                self.tool_call_ids.append(get(call, "id"))
                self.tool_names.append(get(call, "name"))
                self.tool_args.append(get(call, "args"))
            self.usage_complete = self.usage_complete and not unseen_calls
            self.call_count = sent.count
        super().finish(status, exc)

    def record_tool_results(self) -> None:
        sent = self.details.get(_SENT)
        if sent is not None and len(sent.turns) >= len(self._history_turns):
            sent.record_results(self.interaction)
        else:
            for call, result in self._history_turns:
                _record_function_responses(self.interaction, _parts(result), _parts(call))

    def _note_call(self, call: Any, shown: Any = None) -> None:
        """Vertex can stream one call's arguments over several parts (``will_continue``).

        Nameless parts continue the open call; other parts start a call.
        Assemble serializer-visible ``shown`` arguments separately.
        """
        if self._open is not None and not get(call, "name"):
            index = self._open
        else:
            index = len(self.tool_call_ids)
            self.tool_call_ids.append(None)
            self.tool_names.append(None)
            self.tool_args.append(None)
        self.tool_call_ids[index] = self.tool_call_ids[index] or get(call, "id")
        if index not in self.tool_shown_ids and get(shown, "id"):  # the first ID shown, as tool_call_id
            self.tool_shown_ids[index] = get(shown, "id")
        self.tool_names[index] = self.tool_names[index] or get(call, "name")
        args = _assembled_args(call, self.tool_args[index])
        if args is not None:
            self.tool_args[index] = args
            self.tool_shown[index] = _assembled_args(shown, self.tool_shown.get(index))
        self._open = index if _field(call, "will_continue", "willContinue") else None


def _call_parts(turns: list[tuple[Any, Any]], parts: list[Any]) -> list[Any]:
    """The parts that record a tool call: automatic function calling's turns first, then the response's."""
    return [
        p
        for p in [*(p for call, _ in turns for p in _parts(call)), *parts]
        if _function_call(p) is not None or _executable_code(p) is not None
    ]


def _call_id(part: Any) -> Any:
    return get(_function_call(part), "id")


def _assembled_args(call: Any, prior: Any) -> Any:
    """A call's ``args``, or its ``partial_args`` applied to a copy of the arguments assembled so far.

    Never mutates ``prior``: the native and captured accumulators, and the app's response, may share it.
    """
    args = get(call, "args")
    partials = _field(call, "partial_args", "partialArgs")
    if args is None and isinstance(partials, list | tuple) and partials:
        args = copy.deepcopy(prior) if isinstance(prior, dict) else {}
        for partial in partials:
            _apply_partial_arg(args, partial)
    return args


def _make_observer(
    provider: str,
) -> Callable[[Interaction, bool, str | None, Any, dict[str, Any]], _GoogleStreamObserver]:
    def make(
        interaction: Interaction,
        ephemeral: bool,
        model: str | None,
        _: Any,
        _kwargs: dict[str, Any] | None = None,
    ) -> _GoogleStreamObserver:
        observer = _GoogleStreamObserver(interaction, ephemeral, model, provider)
        config = get(_kwargs, "config")
        afc = _field(config, "automatic_function_calling", "automaticFunctionCalling")
        tools = get(config, "tools")
        observer.afc_enabled = not get(afc, "disable", False) and (
            tools is None or any(callable(tool) for tool in tools)
        )
        observer.input_messages = (_call_details.get() or {}).get("input_messages")
        return observer

    return make


def _interceptor(
    analytics: AnalyticsClient | None,
    provider: str,
    *,
    stream: bool,
    chat_model: str | None = None,
    afc_turns: Callable[[Any], list[tuple[Any, Any]]] = _afc_turns,
    chat: Any = None,
) -> Interceptor:
    from ._structured_output import forced_tool_name

    def forced(kwargs: dict[str, Any]) -> str | None:
        # Python chat sends config if truthy, otherwise its stored config; an override replaces it.
        config = kwargs.get("config") or get(chat, "_config")
        tools = _field(kwargs, "toolConfig", "tool_config")
        if tools is None:
            tools = _field(config, "toolConfig", "tool_config")
        return forced_tool_name({"toolConfig": tools})

    def on_request(interaction: Interaction, kwargs: dict[str, Any]) -> None:
        _record_request(interaction, kwargs)
        safe_call(_note_input, interaction, kwargs, chat)
        details = _call_details.get()
        if details is not None:
            details[_SENT] = _Sent()  # runs in the call's own details

    return build_interceptor(
        provider=provider,
        integration=INTEGRATION,
        analytics=analytics,
        on_response=_record_response(provider, afc_turns),
        make_observer=_make_observer(provider),
        on_request=on_request,
        forced_tool=forced,
        is_stream=lambda _: stream,
        request=_request,
        model=lambda kwargs: kwargs.get("model") or chat_model,
        failed_calls=_failed_calls,
    )


def _chat_method(analytics: AnalyticsClient | None, provider: str, chat: Any, *, stream: bool) -> Interceptor:
    """A chat's ``send_message`` / ``send_message_stream``.

    The chat runs automatic function calling itself, one ``generate_content`` per request with no
    history on the final response, so its turns are the ones this call added to the chat history.
    A positional message is passed by keyword.
    """
    before = [0]

    def chat_turns(_: Any) -> list[tuple[Any, Any]]:
        added = list(chat.get_history(curated=False))[before[0] :]
        if added and get(added[-1], "role") == "model":
            added = added[:-1]  # the final answer
        return _trailing_turns(added)

    interceptor = _interceptor(
        analytics, provider, stream=stream, chat_model=get(chat, "_model"), afc_turns=chat_turns, chat=chat
    )

    def wrap(original: Callable[..., Any]) -> Callable[..., Any]:
        tracked = interceptor(original)

        def call(*args: Any, **kwargs: Any) -> Any:
            if args and "message" not in kwargs:
                kwargs = {"message": args[0], **kwargs}
                args = args[1:]
            before[0] = safe_call(lambda: len(chat.get_history(curated=False))) or 0
            return tracked(*args, **kwargs)

        call.__wrapped__ = tracked  # type: ignore[attr-defined]
        call.__doc__ = original.__doc__
        return call

    return wrap


def _chats_create(analytics: AnalyticsClient | None, provider: str) -> Interceptor:
    def interceptor(original: Callable[..., Any]) -> Callable[..., Any]:
        def create(*args: Any, **kwargs: Any) -> Any:
            chat = original(*args, **kwargs)
            methods: dict[Path, Interceptor] = {
                ("send_message",): _chat_method(analytics, provider, chat, stream=False),
                ("send_message_stream",): _chat_method(analytics, provider, chat, stream=True),
            }
            from ._core import _call_details
            from ._intercept import scoped_interceptor

            details = dict(_call_details.get() or {})
            methods = {path: scoped_interceptor(method, details) for path, method in methods.items()}
            return ClientProxy(chat, methods)

        create.__wrapped__ = original  # type: ignore[attr-defined]
        create.__doc__ = original.__doc__
        return create

    return interceptor


def wrap_google_genai[ClientT](
    client: ClientT,
    *,
    analytics: AnalyticsClient | None = None,
    provider: str | None = None,
    call_purpose: str | None = None,
    fallback_used: bool | None = None,
    byok: bool | None = None,
) -> ClientT:
    """Return a tracked view of a ``google.genai.Client``, for the Gemini API or Vertex AI.

    Tracks ``models.generate_content``, ``models.generate_content_stream`` and the ``send_message`` /
    ``send_message_stream`` of chats from ``chats.create``, sync and async (``client.aio``), including
    function calls (parallel ones and automatic function calling). ``embed_content`` and every other
    method pass through untracked.

    Args:
        call_purpose: App-set purpose of calls; included in usage grouping.
        fallback_used: Whether the app selected a fallback model or provider.
        byok: Whether calls use the end customer's provider key.
        client: The client to wrap. It is not modified.
        analytics: RudderStack client for calls made through this wrapper when no interaction or
            context names one.
        provider: Provider label sent as ``provider``. Defaults to ``gcp.gemini``, or ``gcp.vertex_ai``
            for a Vertex AI client.
    """
    safe_call(_track_requests)
    label = provider or ("gcp.vertex_ai" if getattr(client, "vertexai", False) is True else "gcp.gemini")
    generate = _interceptor(analytics, label, stream=False)
    stream = _interceptor(analytics, label, stream=True)
    chats = _chats_create(analytics, label)
    interceptors: dict[Path, Interceptor] = {}
    for prefix in ((), ("aio",)):
        interceptors[(*prefix, "models", "generate_content")] = generate
        interceptors[(*prefix, "models", "generate_content_stream")] = stream
        interceptors[(*prefix, "chats", "create")] = chats
    from ._intercept import scoped_interceptor

    details = {"call_purpose": call_purpose, "fallback_used": fallback_used, "byok": byok}
    interceptors = {
        path: scoped_interceptor(interceptor, details) for path, interceptor in interceptors.items()
    }
    return cast(ClientT, ClientProxy(client, interceptors))
