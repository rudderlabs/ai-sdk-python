"""Portable internal span evidence and Node's end-time counting rules."""

from __future__ import annotations

import math
from collections.abc import Generator
from typing import Any, Literal, NotRequired, Protocol, TypedDict


class SpanSource(TypedDict):
    """Counting inputs attached only to retained span-sourced calls, never events."""

    traceId: str
    spanId: str
    parentSpanId: NotRequired[str]
    responseId: NotRequired[str]
    requestModel: NotRequired[str]
    responseModel: NotRequired[str]
    start: float
    end: float
    usage: bool
    output: bool
    error: bool
    llm: bool
    ancestors: list[str]
    ancestorsComplete: NotRequired[bool]


def valid_span_source(value: Any) -> bool:
    """Validate JSON-restored evidence identically to Node."""
    return (
        isinstance(value, dict)
        and all(isinstance(value.get(k), str) for k in ("traceId", "spanId"))
        and all(
            k not in value or isinstance(value[k], str)
            for k in ("parentSpanId", "responseId", "requestModel", "responseModel")
        )
        and all(
            isinstance(value.get(k), int | float)
            and not isinstance(value[k], bool)
            and math.isfinite(value[k])
            and value[k] >= 0
            for k in ("start", "end")
        )
        and all(isinstance(value.get(k), bool) for k in ("usage", "output", "error", "llm"))
        and isinstance(value.get("ancestors"), list)
        and all(isinstance(v, str) for v in value["ancestors"])
        and ("ancestorsComplete" not in value or isinstance(value["ancestorsComplete"], bool))
    )


class SpanCall(Protocol):
    """Recorded call fields needed by the rules."""

    span_source: SpanSource | None
    call_event_emitted: bool
    from_span: bool
    matched: bool


Decision = Literal["keep", "skip", "cycle"]


def is_skippable_span_call(call: SpanCall) -> bool:
    """Only pure span reports can be skipped; wrappers, integrations and merged twins stay."""
    return (
        call.span_source is not None and call.from_span and not call.matched and not call.call_event_emitted
    )


def skipped_span_calls(calls: list[SpanCall], ended_at: float) -> set[int]:
    """Resolve retained evidence before its users, without Python recursion."""
    tagged = [(i, c.span_source) for i, c in enumerate(calls) if c.span_source is not None]
    decisions: dict[int, Decision] = {}
    visiting: set[int] = set()

    def descendant(child: SpanSource, parent: SpanSource) -> bool | None:
        if child["traceId"] != parent["traceId"]:
            return False
        if parent["spanId"] in child["ancestors"]:
            return True
        if child.get("ancestorsComplete") or any(v in parent["ancestors"] for v in child["ancestors"]):
            return False
        return None

    def decide(index: int) -> Generator[int, Decision | None, Decision]:
        node = calls[index].span_source
        if node is None or not is_skippable_span_call(calls[index]):
            return "keep"
        for other, evidence in tagged:
            if other == index or evidence["traceId"] != node["traceId"]:
                continue
            prep = (
                node["llm"]
                and not node["usage"]
                and not node.get("responseId")
                and not node["output"]
                and not node["error"]
                and evidence["usage"]
                and node["start"] - 1 <= evidence["start"] <= ended_at
                and descendant(evidence, node) is False
                and descendant(node, evidence) is False
            )
            models = {v for v in (node.get("requestModel"), node.get("responseModel")) if v}
            same_model = any(
                v is not None and v in models
                for v in (evidence.get("requestModel"), evidence.get("responseModel"))
            )
            overlaps = evidence["start"] <= node["end"] and node["start"] <= evidence["end"]
            nested = (
                descendant(evidence, node) is True
                and (not node.get("responseId") or node.get("responseId") == evidence.get("responseId"))
                and (bool(evidence.get("responseId")) or evidence["usage"])
                and (
                    evidence["error"] and same_model and overlaps
                    if node["error"]
                    else bool(evidence.get("responseId")) or (same_model and overlaps)
                )
            )
            if (prep or nested) and (yield other) == "keep":
                return "skip"
        return "keep"

    for index, _ in tagged:
        if index in decisions or not is_skippable_span_call(calls[index]):
            continue
        visiting.add(index)
        stack = [(index, decide(index))]
        result: Decision | None = None
        while stack:
            current, frame = stack[-1]
            try:
                dependency = frame.send(result)
            except StopIteration as done:
                result = done.value
                visiting.remove(current)
                decisions[current] = result
                stack.pop()
                continue
            if not is_skippable_span_call(calls[dependency]):
                result = "keep"
            elif dependency in decisions:
                result = decisions[dependency]
            elif dependency in visiting:
                result = "cycle"
            else:
                visiting.add(dependency)
                stack.append((dependency, decide(dependency)))
                result = None
    return {index for index, decision in decisions.items() if decision == "skip"}
