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
from ._core import Interaction, current_interaction, safe_call
from ._redact import mask_value

__all__ = ["instrument_dspy", "uninstrument_dspy"]

_lock = threading.RLock()
_callback: Any = None


def _finish_sentinel(instance: Any) -> bool:
    # Preserve real application tools named finish. ReAct creates this lambda
    # inside its constructor; its callback has no parent Module instance.
    function = getattr(instance, "func", None)
    return (
        getattr(instance, "name", None) == "finish"
        and getattr(function, "__module__", None) == "dspy.predict.react"
        and getattr(function, "__qualname__", None) == "ReAct.__init__.<locals>.<lambda>"
    )


class _Tools:
    def __init__(self) -> None:
        self.enabled = True
        self.starts: BoundedDict[str, tuple[weakref.ReferenceType[Interaction], int, int]] = BoundedDict(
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
        ):
            return
        started = time.perf_counter_ns()
        with _lock:
            self.starts[call_id] = (weakref.ref(interaction), threading.get_ident(), started)
        interaction.note_integration("dspy")
        interaction.record_tool_call(
            tool_call_ids=["span:dspy:" + call_id],
            tool_names=[getattr(instance, "name", None)],
            # DSPy's **kwargs method is bound as {"kwargs": actual_arguments}.
            tool_args=[
                mask_value(inputs.get("kwargs"), _core.redact_text) if interaction.capture_content else None
            ],
            span=True,
            started_ns=time.time_ns(),
            replace_args=True,
        )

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
        interaction.record_tool_result(
            "span:dspy:" + call_id,
            error=exception is not None,
            error_type=_core.error_type_for_exception(exception) if exception is not None else None,
            duration_ms=max(0, (time.perf_counter_ns() - start[2]) / 1_000_000),
            **({"result": mask_value(outputs, _core.redact_text)} if interaction.capture_content else {}),
        )


def instrument_dspy() -> None:
    """Append our global DSPy tool callback once, preserving application callbacks.

    Call from the thread/task that owns ``dspy.configure`` at startup. Only tool
    executions in an active interaction are recorded; no interaction is opened.
    Pair with ``instrument_litellm`` and ``dspy.LM(engine="litellm")`` for model calls.
    """
    global _callback
    dspy = importlib.import_module("dspy")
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
        dspy.settings.configure(callbacks=[*dspy.settings.callbacks, callback])
        _callback = callback


def uninstrument_dspy() -> None:
    """Remove only our callback; callbacks copied into worker settings become inactive.

    Call from the same settings owner thread/task used for instrumentation.
    """
    global _callback
    with _lock:
        if _callback is None:
            return
        dspy = importlib.import_module("dspy")
        dspy.settings.configure(callbacks=[c for c in dspy.settings.callbacks if c is not _callback])
        _callback.tools.enabled = False
        _callback.tools.starts.clear()
        _callback = None
