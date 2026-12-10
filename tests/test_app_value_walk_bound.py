"""One walk of an app map reaches at most the capture node budget, so shared references stay cheap."""

from __future__ import annotations

import json
import time
from collections import UserDict
from collections.abc import Iterator, Mapping
from typing import Any

import pytest

import rudderstack.ai as ai
from rudderstack.ai import _json_safe
from rudderstack.ai._call_content import MAX_NODES
from rudderstack.ai._json_safe import app_map
from test_cyclic_app_values import record_call

# Unbounded, this graph takes minutes; bounded, well under a second. Loose for loaded CI runners.
LIMIT_SECONDS = 5


def shared_graph(depth: int = 30) -> dict[str, Any]:
    """Each level references the next twice and the deepest is cyclic: 2**depth places to reach."""
    leaf: dict[str, Any] = {"x": 1}
    leaf["self"] = leaf
    level = leaf
    for _ in range(depth):
        level = {"a": level, "b": level}
    return {"keep": "x", "graph": level}


@pytest.mark.parametrize("status", ["success", "error", "timeout", "cancelled", "incomplete"])
@pytest.mark.parametrize("target", ["context", "extra_properties"])
def test_shared_reference_graph_is_sent_in_bounded_time(analytics: Any, target: str, status: str) -> None:
    ai.configure(emit_llm_calls=True)
    values = shared_graph()
    started = time.perf_counter()
    run = ai.start_interaction(user_id="u", context=values if target == "context" else None)
    record_call(run)
    run.end(status=status, extra_properties=values if target == "extra_properties" else None)
    assert time.perf_counter() - started < LIMIT_SECONDS
    assert analytics.names() == ["ai_user_prompt_created", "ai_llm_response_received", "ai_response_received"]


def test_walk_stops_once_the_bound_is_reached(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0
    bounded = _json_safe._bounded

    def counted(*args: Any) -> Any:
        nonlocal calls
        calls += 1
        return bounded(*args)

    monkeypatch.setattr(_json_safe, "_bounded", counted)
    values: dict[str, Any] = {}
    values["refs"] = [values] * 300_000
    values["more"] = [values] * 300_000
    assert app_map(values) == {"refs": []}
    assert calls <= MAX_NODES + 2


class _Lazy(Mapping[str, Any]):
    """Reads each field when the walk advances to it; the ``failing`` field raises."""

    def __init__(self, keys: list[str], failing: str = "past") -> None:
        self._keys = keys
        self._failing = failing
        self.read: list[str] = []

    def __getitem__(self, key: str) -> Any:
        if key not in self._keys:
            raise KeyError(key)
        self.read.append(key)
        if key == self._failing:
            raise LookupError("read past the bound")
        return key

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)


class _LazyDict(dict[str, Any]):
    """A ``dict`` that fetches each value when it is read, ``items()`` included; the ``failing`` field raises."""

    def __init__(self, keys: list[str], failing: str) -> None:
        super().__init__(dict.fromkeys(keys))
        self._failing = failing
        self.read: list[str] = []

    def __getitem__(self, key: str) -> Any:
        if not dict.__contains__(self, key):
            raise KeyError(key)
        self.read.append(key)
        if key == self._failing:
            raise LookupError("read past the bound")
        return key

    def get(self, key: str, default: Any = None) -> Any:
        return self[key] if dict.__contains__(self, key) else default

    def items(self) -> Any:
        return ((key, self[key]) for key in self)

    def values(self) -> Any:
        return (self[key] for key in self)


class _Items(list[Any]):
    """Records each element the walk advances to."""

    read: list[Any]

    def __iter__(self) -> Iterator[Any]:
        for item in super().__iter__():
            self.read.append(item)
            yield item


@pytest.mark.parametrize("nested", [False, True], ids=["root", "nested"])
def test_walk_never_reads_the_first_value_past_the_bound(
    analytics: Any, monkeypatch: pytest.MonkeyPatch, nested: bool
) -> None:
    monkeypatch.setattr(_json_safe, "MAX_NODES", 2)
    items = _Items(["a", "past"])
    items.read = []
    context: Mapping[str, Any] = {"items": items} if nested else _Lazy(["a", "b", "past"])
    run = ai.start_interaction(user_id="u", context=context)
    run.end()
    assert analytics.names() == ["ai_user_prompt_created", "ai_response_received"]
    read = items.read if nested else context.read  # type: ignore[attr-defined]
    assert "past" not in read


@pytest.mark.parametrize("third", ["past", "sessionId", "card_kind"])
@pytest.mark.parametrize("kind", ["mapping", "dict_subclass"])
@pytest.mark.parametrize(
    "path", ["resumed", "pause", "end_extra_properties", "action_details", "cookie_session"]
)
def test_no_read_past_the_bound(
    analytics: Any, monkeypatch: pytest.MonkeyPatch, path: str, kind: str, third: str
) -> None:
    monkeypatch.setattr(_json_safe, "MAX_NODES", 2)
    lazy: Any = _Lazy(["a", "b", third], third) if kind == "mapping" else _LazyDict(["a", "b", third], third)
    cookies = {"rl_session": '{"id":1760342400123}'}
    if path == "resumed":
        snapshot = json.loads(json.dumps(ai.start_interaction(user_id="u", context={"s": 1}).pause()))
        ai.start_interaction(resume=snapshot, context=lazy, cookies=cookies).end()
    elif path == "pause":
        assert ai.start_interaction(user_id="u", context=lazy).pause()["context"] == {"a": "a", "b": "b"}
    elif path == "end_extra_properties":
        ai.start_interaction(user_id="u").end(extra_properties=lazy)
    elif path == "action_details":
        ai.track_action(
            "feedback_given", interaction_id="i", conversation_id="c", user_id="u", action_details=lazy
        )
        assert analytics.events[-1]["properties"]["action_details"] == {"a": "a", "b": "b"}
    else:
        ai.start_interaction(user_id="u", context=lazy, cookies=cookies).end()
        assert {"a": "a", "b": "b"}.items() <= analytics.events[-1]["context"].items()
    if path != "pause":
        assert analytics.names()[-1] == (
            "ai_user_action" if path == "action_details" else "ai_response_received"
        )
    assert third not in lazy.read


class _Flipping(Mapping[str, Any]):
    """``feedback_type`` reads as a string once, then as a number."""

    reads = 0

    def __getitem__(self, key: str) -> Any:
        if key != "feedback_type":
            raise KeyError(key)
        self.reads += 1
        return "thumbs" if self.reads == 1 else 2

    def __iter__(self) -> Iterator[str]:
        return iter(["feedback_type"])

    def __len__(self) -> int:
        return 1


def test_action_detail_is_validated_as_read_once(analytics: Any) -> None:
    details = _Flipping()
    ai.track_action(
        "feedback_given", interaction_id="i", conversation_id="c", user_id="u", action_details=details
    )
    assert analytics.events[-1]["properties"]["action_details"] == {"feedback_type": "thumbs"}
    assert details.reads == 1


@pytest.mark.parametrize("cut", ["self_reference", "bound_inside_last_key"])
def test_span_keeps_ordinary_fields_of_a_fully_walked_app_mapping(
    analytics: Any, monkeypatch: pytest.MonkeyPatch, cut: str
) -> None:
    monkeypatch.setattr(_json_safe, "MAX_NODES", 50)
    ai.configure(emit_spans=True)
    context: UserDict[str, Any] = UserDict({"data": "ORDINARY"})
    if cut == "self_reference":
        context["self"] = context
    else:
        context["refs"] = [context] * (_json_safe.MAX_NODES + 10)
    run = ai.start_interaction(user_id="u", context=context, cookies={"rl_session": '{"id":1760342400123}'})
    with run.activate(), ai.span(name="s", operation="execute_tool"):
        pass
    run.end()
    spans = [e for e in analytics.events if e["event"] == "ai_otel_span"]
    assert len(spans) == 1
    assert spans[0]["context"]["data"] == "ORDINARY"


def _media_past_the_bound(payload: Any, marker: dict[str, Any]) -> dict[str, Any]:
    """The payload counts first; back-references then use up the bound before the media marker."""
    media: dict[str, Any] = {"data": payload}
    media["pad"] = [media] * (_json_safe.MAX_NODES + 10)
    media.update(marker)
    return media


@pytest.mark.parametrize(
    ("payload", "marker"),
    [
        ("PRIVATE_MEDIA_SENTINEL", {"type": "image"}),
        ("PRIVATE_MEDIA_SENTINEL", {"mimeType": "image/png"}),
        (list(b"PRIVATE"), {"type": "Buffer"}),
    ],
    ids=["type", "mime_key", "buffer"],
)
@pytest.mark.parametrize("path", ["cookie_session", "resumed"])
def test_span_drops_payload_whose_marker_the_bound_cut(
    analytics: Any, monkeypatch: pytest.MonkeyPatch, path: str, payload: Any, marker: dict[str, Any]
) -> None:
    monkeypatch.setattr(_json_safe, "MAX_NODES", 50)
    ai.configure(emit_spans=True)
    cookies = {"rl_session": '{"id":1760342400123}'} if path == "cookie_session" else None
    run = ai.start_interaction(
        user_id="u", context={"media": _media_past_the_bound(payload, marker)}, cookies=cookies
    )
    if path == "resumed":
        run = ai.start_interaction(resume=json.loads(json.dumps(run.pause())))
    with run.activate(), ai.span(name="s", operation="execute_tool"):
        pass
    run.end()
    spans = [e for e in analytics.events if e["event"] == "ai_otel_span"]
    assert len(spans) == 1
    assert json.dumps(payload) not in json.dumps(spans[0])
