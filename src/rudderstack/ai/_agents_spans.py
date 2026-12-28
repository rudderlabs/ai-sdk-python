"""OpenAI Agents tracing spans, reserved by SDK trace and span identity."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from agents.tracing import get_current_span

from . import _core, _span
from ._bounded import BoundedDict, BoundedSet
from ._intercept import get


def timestamp(value: Any) -> int | None:
    """Parse ISO timestamps to nanoseconds; non-string values yield ``None``."""
    if isinstance(value, str):
        return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1e9)
    return None


@dataclass
class _Reservation:
    """A bounded ID and destination retained for delayed ancestor callbacks."""

    id: str
    interaction: _core.Interaction | None
    """None when a joined child reserved it: the parent's own start decides its interaction."""
    span: _span.SpanHandle | None = None
    parent_id: str | None = None
    """The framework parent of the span that took it: reservations outlive finished spans."""
    call_usage: bool = False
    """A model call of this span's own run reported its token usage."""
    run_call: bool = False
    """Started by the runner's own model call, not by one the app makes in a hook or callback."""


class AgentsIntegrationSpans:
    """Framework context resolved from the SDK's current span, never callback order."""

    def __init__(self) -> None:
        self.spans: BoundedDict[tuple[str, str], _span.SpanHandle] = BoundedDict("agents.integration.spans")
        self.parents: BoundedDict[tuple[str, str], str | None] = BoundedDict("agents.integration.parents")
        self.ids: BoundedDict[tuple[str, str], _Reservation] = BoundedDict("agents.integration.ids")
        self.sdk_spans: BoundedDict[tuple[str, str], Any] = BoundedDict("agents.integration.sdkSpans")
        self.finalizers: BoundedDict[tuple[str, str], Callable[[], None]] = BoundedDict(
            "agents.integration.finalizers"
        )
        self.ended_traces: BoundedSet[str] = BoundedSet("agents.integration.endedTraces")
        self.interactions: BoundedDict[str, _core.Interaction] = BoundedDict(
            "agents.integration.interactions"
        )
        self.starting: set[tuple[str, str]] = set()

    def enable(self) -> None:
        _span._integration_resolvers.add(self.resolve)

    def resolve(self) -> _span.SpanHandle | None:
        current = get_current_span()
        if current is None:
            return None
        key = (current.trace_id, current.span_id)
        if key in self.starting:
            return None
        if key not in self.spans:
            self.start(current)
        return self.spans.get(key)

    def span_id(self, key: tuple[str, str], interaction: _core.Interaction | None) -> str:
        if key not in self.ids:
            self.ids[key] = _Reservation(_span.new_span_id(), interaction)
        return self.ids[key].id

    def start(self, sdk: Any) -> None:
        key = (sdk.trace_id, sdk.span_id)
        if key in self.starting:
            return
        self.starting.add(key)
        try:
            self._start(sdk)
        finally:
            self.starting.discard(key)

    def _start(self, sdk: Any) -> None:
        key = (sdk.trace_id, sdk.span_id)
        if key in self.spans:
            return
        reserved = self.ids.get(key)
        if reserved and reserved.span and reserved.span.ended:
            return
        # Work of a tracked run counts for that run. Other spans started inside join_interaction count
        # there, without moving their trace's owner; an interaction activated inside the join (a child
        # scope or task) owns them instead, as it does inside a trace another interaction owns. One
        # activated inside a tracked run owns the work started in it, with or without a join, and never
        # moves the trace's owner either; so does the interaction a plain run in a tool or guardrail
        # started in.
        from .openai_agents import (
            _hook_execution,
            _legacy_model_owner,
            _processor,
            _run_state,
            running_interaction,
            work_owner,
        )

        run_owner, run_interaction = work_owner(sdk)
        # A hook's, tool's or guardrail's own provider call is not the run's: a join there wins.
        if get(sdk.span_data, "type") in ("generation", "response") and (
            _hook_execution.get() or (_processor is not None and _processor._in_tool_work(sdk))
        ):
            run_owner = run_interaction = None
        if run_interaction is not None and run_owner is None:
            return  # activated inside the run but ended: nowhere to count it, never in the run
        explicit = run_owner if run_owner is not run_interaction else None
        scope = _core._join_var.get()
        joined, outer = scope if scope is not None else (None, None)
        current = _core.current_interaction()
        active = current if current is not None and not current.ended else None
        joins = (reserved is None or reserved.interaction is None) and run_interaction is None
        joins = joins and joined is not None and not joined.ended and active is joined
        guest = explicit or (joined if joins else None)
        # The trace keeps its owner: a joined span seen first takes the interaction it was entered from.
        trace_owner = self.interactions.get(sdk.trace_id) or (
            outer if joins else run_interaction if explicit else None
        )
        interaction = (
            guest or (reserved.interaction if reserved else None) or run_owner or active or trace_owner
        )
        if interaction is None:
            return
        owner = trace_owner if guest else interaction
        if owner is not None:
            self.interactions[sdk.trace_id] = owner
        data = sdk.span_data
        kind = get(data, "type")
        operation = (
            "chat"
            if kind in ("generation", "response")
            else "execute_tool"
            if kind == "function"
            else "invoke_agent"
        )
        parent_id = get(sdk, "parent_id")
        parent = self.spans.get((sdk.trace_id, parent_id)) if parent_id else _span.active_parent(interaction)
        run = _run_state(run_interaction) or _run_state(interaction)
        attrs = {
            "gen_ai.request.model": get(data, "model"),
            "gen_ai.provider.name": (run.provider if run else "openai") if operation == "chat" else None,
            "gen_ai.tool.name": get(data, "name") if kind == "function" else None,
            "gen_ai.agent.name": get(data, "name") if kind == "agent" else None,
        }
        if interaction.captures_span_content:
            attrs["gen_ai.input.messages"] = get(data, "input")
        handle = _span.begin_integration(
            interaction,
            get(data, "name") or get(data, "to_agent") or kind,
            operation,
            parent,
            attrs,
            timestamp(get(sdk, "started_at")),
            root=parent is None,
            allow_ended_interaction=True,
        )
        if handle is None:
            return
        # Adopt OTel IDs unless an exported child requires the reservation under its late OTel parent.
        # Keep original IDs when the OTel span was dropped.
        if handle.otel_replaced:
            reserved = self.ids.get(key)
            if reserved is None:
                self.ids[key] = _Reservation(handle.span_id, interaction)
            elif any(
                child_key[0] == sdk.trace_id
                and child.parent_id == sdk.span_id
                and child.span is not None
                and child.span.ended
                for child_key, child in self.ids.items()
            ) and _span.release_otel_call(handle.otel_replacement):
                handle.parent_span_id, handle.span_id = handle.span_id, reserved.id
                handle.otel_replaced, handle.otel_replacement = False, None
            else:
                for child_key, child in self.spans.items():
                    if child_key[0] == sdk.trace_id and self.parents.get(child_key) == sdk.span_id:
                        child.parent_span_id = handle.span_id
                reserved.id = handle.span_id
        else:
            handle.span_id = self.span_id(key, interaction)
        self.ids[key].span = handle
        self.ids[key].parent_id = parent_id
        # Models are observed in tracked runs only.
        tracked = running_interaction()
        self.ids[key].run_call = tracked is None or _legacy_model_owner.get() is _run_state(tracked)
        # A model span that took an OTel span's IDs keeps that span's parent too.
        if handle.otel_replaced:
            pass
        elif parent_id:
            # A joined or explicitly owned span never decides its not-yet-seen parent's interaction.
            handle.parent_span_id = self.span_id((sdk.trace_id, parent_id), None if guest else interaction)
        elif parent is not None:
            handle.parent_span_id = parent.span_id
        # A joined or explicitly owned span whose framework parent is not seen yet stays in its trace
        # owner's trace; an adopted OTel identity takes precedence.
        if guest and trace_owner is not None and parent_id and parent is None and not handle.otel_replaced:
            with trace_owner._lock:
                if trace_owner._sdk_trace_id is None:
                    trace_owner._sdk_trace_id = _span.new_trace_id()
                handle.trace_id = trace_owner._sdk_trace_id
        # Otherwise keep the parent begin_integration took from an active OpenTelemetry span, like Node.
        self.spans[key], self.parents[key] = handle, parent_id
        self.sdk_spans[key] = sdk
        handle.detach_from_interaction()
        self.finalizers[key] = _span.before_interaction_end(
            interaction,
            lambda: (
                self._record(sdk) if get(sdk, "ended_at") else _span.finish_integration(handle, "cancelled")
            ),
        )
        for child_key, child in self.spans.items():
            if child_key[0] == sdk.trace_id and self.parents.get(child_key) == sdk.span_id:
                child.parent = handle
        self.enable()
        if sdk.trace_id in self.ended_traces and get(sdk, "ended_at"):
            self.end(sdk)

    def end(self, sdk: Any) -> None:
        key = (sdk.trace_id, sdk.span_id)
        if key not in self.spans:
            self.start(sdk)
        self._record(sdk)
        if sdk.trace_id in self.ended_traces:
            self._forget(key)
            if not self.spans:
                _span._integration_resolvers.discard(self.resolve)

    def _record(self, sdk: Any) -> None:
        handle = self.spans.get((sdk.trace_id, sdk.span_id))
        if handle is None:
            return
        data = sdk.span_data
        output = get(data, "output")
        response = (
            get(data, "response")
            if get(data, "type") == "response"
            else output[0]
            if isinstance(output, list) and output
            else None
        )
        usage = get(response, "usage") or get(data, "usage")
        # Task and turn spans carry totals that include sub-agents. They repeat what their run's
        # model calls reported, and are kept only when none did.
        reserved = self.ids.get((sdk.trace_id, sdk.span_id))
        if get(data, "type") in ("generation", "response"):
            if reserved and not reserved.run_call:
                reserved = None
            while usage and reserved and reserved.parent_id:
                above = (sdk.trace_id, reserved.parent_id)
                kind = get(get(self.sdk_spans.get(above), "span_data"), "type")
                # Stop at a tool call or guardrail, or once the run's own task span is marked: a
                # nested run's usage says nothing about its parent's own calls.
                if kind in ("function", "guardrail"):
                    break
                reserved = self.ids.get(above)
                if reserved is None or reserved.call_usage:
                    break
                reserved.call_usage = True
                if kind == "task":
                    break
        elif reserved and reserved.call_usage:
            usage = None
        from .openai_agents import _usage_fields

        fields = _usage_fields(usage)
        attrs = {
            "gen_ai.usage.input_tokens": fields.get("input_tokens") if usage else None,
            "gen_ai.usage.output_tokens": fields.get("output_tokens") if usage else None,
            "gen_ai.response.model": get(response, "model"),
            "gen_ai.response.id": get(response, "id")
            or get(data, "response_id")
            or get(data, "_response_id"),
        }
        if handle.capture_content:
            attrs.update(
                {
                    "gen_ai.input.messages": get(data, "input"),
                    "gen_ai.output.messages": get(data, "response") or output,
                }
            )
        handle.set_attributes(attrs)
        # A failed span stays failed even when its error message can't be read.
        failure = _span._read(lambda: get(sdk, "error"))
        error = _span._read(lambda: get(failure, "message"))
        if error is None and failure is not None:
            error = "error"
        if (
            get(data, "type") == "function"
            and isinstance(output, str)
            and output.startswith("An error occurred while running the tool.")
        ):
            error = error or "tool_error"
        detach = self.finalizers.pop((sdk.trace_id, sdk.span_id), None)
        if detach:
            detach()
        _span.finish_integration(handle, error, timestamp(get(sdk, "ended_at")))

    def _forget(self, key: tuple[str, str]) -> None:
        detach = self.finalizers.pop(key, None)
        if detach:
            detach()
        self.spans.pop(key, None)
        self.parents.pop(key, None)
        self.sdk_spans.pop(key, None)

    def close(self, trace_id: str | None = None) -> None:
        for key, handle in list(self.spans.items()):
            if trace_id is None or key[0] == trace_id:
                sdk = self.sdk_spans.get(key)
                if trace_id is not None and sdk and get(sdk, "ended_at"):
                    self._record(sdk)
                else:
                    _span.finish_integration(handle, "cancelled")
                self._forget(key)
        if trace_id is None:
            self.ids.clear()
            self.interactions.clear()
            self.ended_traces.clear()
        else:
            # Late ancestors reuse IDs and their destination until bounded eviction.
            self.ended_traces.add(trace_id)
        if not self.spans:
            _span._integration_resolvers.discard(self.resolve)
