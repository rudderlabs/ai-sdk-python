"""DSPy tool callbacks; model calls are tracked separately by ``instrument_litellm``.

Register at startup, then run programs inside an explicit ``ai_interaction``.
Callbacks use only the interaction in the executing context, never DSPy settings
or callback ancestry to recover an interaction from another thread.
"""

from __future__ import annotations

import importlib
import threading
import time
import weakref
from typing import Any

from . import _core
from ._bounded import BoundedDict
from ._call_content import capture_value
from ._core import Interaction, current_interaction, safe_call
from ._redact import mask_value
from ._tool_results import tool_result_outcome

__all__ = ["instrument_dspy", "uninstrument_dspy"]

_lock = threading.RLock()
_callback: Any = None
_settings_get: Any = None


def _finish_sentinel(instance: Any) -> bool:
    # Preserve real application tools named finish. ReAct creates this lambda
    # inside its constructor; its callback has no parent Module instance.
    function = getattr(instance, "func", None)
    return (
        getattr(instance, "name", None) == "finish"
        and getattr(function, "__module__", None) == "dspy.predict.react"
        and getattr(function, "__qualname__", None) == "ReAct.__init__.<locals>.<lambda>"
    )


def _langchain_owns(instance: Any) -> bool:
    # DSPy's adapter closes over the actual BaseTool. Only delegate when the
    # RudderStack handler is present in its own or inherited invocation config.
    function = getattr(instance, "func", None)
    if (
        function is None
        or getattr(function, "__module__", None) != "dspy.utils.langchain_tool"
        or getattr(function, "__qualname__", None) != "convert_langchain_tool.<locals>.func"
    ):
        return False
    from langchain_core.runnables.config import ensure_config

    from .langchain import RudderStackCallbackHandler

    closure = dict(zip(function.__code__.co_freevars, function.__closure__ or (), strict=True))
    cell = closure.get("tool")
    if cell is None:
        return False
    tool = cell.cell_contents
    for callbacks in (getattr(tool, "callbacks", None), ensure_config().get("callbacks")):
        handlers = callbacks if isinstance(callbacks, list) else getattr(callbacks, "handlers", [])
        if any(
            isinstance(handler, RudderStackCallbackHandler) and not getattr(handler, "ignore_tool", False)
            for handler in handlers
        ):
            return True
    return False


class _Tools:
    def __init__(self) -> None:
        self.enabled = True
        self.starts: BoundedDict[str, tuple[weakref.ReferenceType[Interaction], int, int, str]] = BoundedDict(
            "dspy.tool_starts"
        )

    def start(self, call_id: str, instance: Any, inputs: dict[str, Any]) -> None:
        interaction = current_interaction()
        if (
            not self.enabled
            or interaction is None
            or interaction.ended
            or _core._suppressed.get()
            or _finish_sentinel(instance)
            or _langchain_owns(instance)
        ):
            return
        started = time.perf_counter_ns()
        name = getattr(instance, "name", None)
        raw_args = inputs.get("kwargs")
        record_id = "span:dspy:" + call_id
        with interaction._sdk_scope():
            args = (
                capture_value(raw_args, lambda r: mask_value(r, _core.redact_text))
                if interaction.capture_content
                else None
            )
        # Requests retain arguments for tool rules even with capture disabled.
        # Compare those to execution inputs before masking; retain no extra content.
        with interaction._lock:
            # The core stores mcp__server__tool requests as (tool, server); compare the same way.
            tool, server = _core._normalise_tool(name, None)
            requests = [
                c
                for c in interaction._tool_calls
                if c.name == tool and c.mcp_server == server and c.call_id is not None
            ]
            pending = [c for c in requests if not c.resolved and not c.span_matched]
            matches = [c for c in pending if c.args == raw_args] if len(requests) > 1 else pending
            matched = matches[0] if len(matches) == 1 else None
            if matched is not None and matched.call_id:
                record_id = matched.call_id
                matched.span_matched = True  # reserved here: recording happens outside the lock
            interaction.note_integration("dspy")
        interaction.record_tool_call(
            tool_call_ids=[record_id],
            tool_names=[name],
            tool_args=[args],
            _capture_args=[args],
            # Ambiguous executions get their own outcome, never a guessed ID.
            span=not pending or matched is not None,
            started_ns=time.time_ns(),
            _replace_args=True,
        )
        with _lock:
            self.starts[call_id] = (weakref.ref(interaction), threading.get_ident(), started, record_id)

    def end(self, call_id: str, outputs: Any, exception: BaseException | None) -> None:
        with _lock:
            start = self.starts.pop(call_id, None)
        interaction = current_interaction()
        if (
            not self.enabled
            or start is None
            or interaction is None
            or interaction is not start[0]()
            or threading.get_ident() != start[1]
            or interaction.ended
            or _core._suppressed.get()
        ):
            return
        # Classify on the original output (a successful: false result fails), then apply content policy.
        outcome: dict[str, Any] = tool_result_outcome(
            error=exception is not None,
            error_type=_core.error_type_for_exception(exception) if exception is not None else None,
            duration_ms=max(0, (time.perf_counter_ns() - start[2]) / 1_000_000),
            result=outputs,
        )
        if interaction.capture_content:
            with interaction._sdk_scope():
                outcome["result"] = capture_value(outputs, lambda r: mask_value(r, _core.redact_text))
        else:
            outcome.pop("result", None)
        interaction.record_tool_result(start[3], **outcome)


def instrument_dspy() -> None:
    """Append our global DSPy tool callback once, preserving application callbacks.

    Call from the thread/task that owns ``dspy.configure`` at startup. Only tool
    executions in an active interaction are recorded; no interaction is opened.
    Context callback overrides keep their application semantics; our callback is
    added at DSPy's settings.get dispatch boundary until uninstrumentation.
    Pair with ``instrument_litellm`` and ``dspy.LM(engine="litellm")`` for model calls.
    """
    global _callback, _settings_get
    dspy = importlib.import_module("dspy")
    settings = importlib.import_module("dspy.dsp.utils.settings")
    base = importlib.import_module("dspy.utils.callback").BaseCallback
    with _lock:
        if _callback is not None:
            return
        tools = _Tools()

        class Callback(base):  # type: ignore[misc, valid-type]
            def on_tool_start(self, call_id: str, instance: Any, inputs: dict[str, Any]) -> None:
                safe_call(tools.start, call_id, instance, inputs)

            def on_tool_end(self, call_id: str, outputs: Any, exception: BaseException | None = None) -> None:
                safe_call(tools.end, call_id, outputs, exception)

        callback = Callback()
        callback.tools = tools
        dspy.settings.configure(callbacks=[*settings.main_thread_config["callbacks"], callback])
        original_get = settings.Settings.get

        def get(instance: Any, key: str, default: Any = None) -> Any:
            value = original_get(instance, key, default)
            # with_callbacks reads settings.get: context overrides REPLACE the
            # global list in DSPy 3.4.1/3.5.0. Add only ours, without changing
            # contextual lists or restoring app callbacks intentionally replaced.
            if key == "callbacks" and tools.enabled and not any(c is callback for c in value):
                return [*value, callback]
            return value

        _settings_get = original_get
        settings.Settings.get = get
        _callback = callback


def uninstrument_dspy() -> None:
    """Remove only our callback; callbacks copied into worker settings become inactive.

    Call from the same settings owner thread/task used for instrumentation.
    """
    global _callback, _settings_get
    with _lock:
        if _callback is None:
            return
        dspy = importlib.import_module("dspy")
        settings = importlib.import_module("dspy.dsp.utils.settings")
        dspy.settings.configure(
            callbacks=[c for c in settings.main_thread_config["callbacks"] if c is not _callback]
        )
        settings.Settings.get = _settings_get
        _settings_get = None
        _callback.tools.enabled = False
        _callback.tools.starts.clear()
        _callback = None
