"""Regression coverage for filtered app values and restored context precedence."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from contextlib import ExitStack
from typing import Any

import pytest

import rudderstack.ai as ai


class Raises(dict[str, Any]):
    reads = 0

    def items(self) -> Any:
        self.reads += 1
        raise ValueError("app getter failed")


@pytest.mark.parametrize(
    ("slot", "key", "capture"),
    [
        ("end", "feedback_text", False),
        ("pause", "feedback_text", False),
        ("action", "feedback_text", False),
        ("action", "feedback_type", True),
        ("end", "response_status", False),
        ("pause", "response_status", False),
        ("trace", "span_id", False),
        ("trace_callback", "span_id", False),
    ],
)
def test_filtered_values_are_never_walked(analytics: Any, slot: str, key: str, capture: bool) -> None:
    errors: list[Any] = []
    ai.configure(capture_content=capture, on_error=lambda exc, info: errors.append(info))
    value = Raises(secret="private")
    props: dict[str, Any] = {key: value, "keep": "x"}
    props["self"] = props
    if slot == "action":
        ai.track_action(
            "feedback_given", user_id="u", interaction_id="i", conversation_id="c", action_details=props
        )
    elif slot.startswith("trace"):
        pytest.importorskip("opentelemetry.sdk", reason="needs the tracing extra")
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor

        from rudderstack.ai.tracing import RudderStackSpanExporter

        provider = TracerProvider()
        exporter = RudderStackSpanExporter(
            analytics, extra_properties=(lambda _span: props) if slot == "trace_callback" else props
        )
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        try:
            with provider.get_tracer("test").start_as_current_span(
                "call", attributes={"gen_ai.operation.name": "chat"}
            ):
                pass
        finally:
            provider.shutdown()
    else:
        run = ai.start_interaction(user_id="u", emit_prompt=False)
        getattr(run, slot)(extra_properties=props)
    assert value.reads == 0
    assert errors == []
    [event] = analytics.events
    sent = event["properties"]["action_details"] if slot == "action" else event["properties"]
    assert sent["keep"] == "x"
    assert "self" not in sent  # The original app map, before filtering, is the walk's root.
    assert key not in sent or isinstance(sent[key], str)


def app_context(event: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in event["context"].items() if k not in ("library", "wrapperLibrary")}


@pytest.mark.parametrize("only_session", [False, True])
@pytest.mark.parametrize("source", ["stored", "live"])
def test_cut_session_keeps_cookie_hidden(analytics: Any, only_session: bool, source: str) -> None:
    cookies = {"rl_session": '{"id":1760342400123}'}
    original = ai.start_interaction(user_id="u", emit_prompt=False, cookies=cookies)
    snapshot = original.pause()
    assert snapshot is not None
    expected = {} if only_session else {"keep": "x"}
    context = dict(expected)
    context["sessionId"] = context
    if source == "stored":
        snapshot["context"] = context
    start = len(analytics.events)
    restored = ai.start_interaction(resume=snapshot, context=context if source == "live" else None)
    assert restored.id == original.id
    again = restored.pause()
    assert again is not None
    assert again.get("context", {}) == expected
    assert "session_id" not in again
    later = ai.start_interaction(resume=json.loads(json.dumps(again)), cookies=cookies)
    assert later.id == original.id
    final = later.pause()
    assert final is not None
    assert final.get("context", {}) == expected
    assert "session_id" not in final
    events = analytics.events[start:]
    assert events
    assert all(app_context(event) == expected for event in events)


@pytest.mark.parametrize("key", ["sessionId", "tenant"])
@pytest.mark.parametrize("only_cut_key", [False, True])
def test_nested_restore_does_not_resurrect_shadowed_values(
    analytics: Any, key: str, only_cut_key: bool
) -> None:
    outer = ai.start_interaction(
        user_id="u", emit_prompt=False, context={key: "STALE", "stored": "s"}
    ).pause()
    inner = ai.start_interaction(user_id="u", emit_prompt=False, context={"inner": "i"}).pause()
    assert outer is not None and inner is not None
    live: dict[str, Any] = {} if only_cut_key else {"live": "l"}
    live[key] = live
    start = len(analytics.events)
    with (
        ai.ai_interaction(resume=inner, context=live),
        ai.ai_task("child", resume=outer, flush=False) as child,
    ):
        ai.track_action("copied_response", interaction_id=child.id, conversation_id=child.conversation_id)
    events = analytics.events[start:]
    assert events
    assert all(key not in app_context(event) for event in events)
    assert app_context(events[0]) == {"inner": "i", "stored": "s", **({} if only_cut_key else {"live": "l"})}


class CountMap(Mapping[str, str]):
    def __init__(self) -> None:
        self.reads = 0
        self.iterations = 0
        self.value = "first"

    def __iter__(self) -> Iterator[str]:
        self.iterations += 1
        return iter(["value"])

    def __len__(self) -> int:
        return 1

    def __getitem__(self, key: str) -> str:
        self.reads += 1
        if key != "value":
            raise KeyError(key)
        return self.value


@pytest.mark.parametrize("depth", [4, 8])
def test_nested_restore_reads_live_map_once_per_emit(analytics: Any, depth: int) -> None:
    snapshots = [
        ai.start_interaction(user_id="u", emit_prompt=False, context={f"fill{n}": n}).pause()
        for n in range(depth)
    ]
    root = CountMap()
    with ExitStack() as stack:
        stack.enter_context(ai.ai_context(user_id="u", context=root))
        for snapshot in snapshots:
            assert snapshot is not None
            run = stack.enter_context(ai.ai_interaction(resume=snapshot))
        for value in ("first", "changed"):
            root.value = value
            root.reads = root.iterations = 0
            ai.track_action("copied_response", interaction_id=run.id, conversation_id=run.conversation_id)
            assert root.reads == 1
            assert root.iterations == 1
            assert app_context(analytics.events[-1]) == {
                "value": value,
                **{f"fill{n}": n for n in range(depth)},
            }
