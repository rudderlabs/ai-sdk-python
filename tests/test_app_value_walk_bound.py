"""One walk of an app map reaches at most the capture node budget, so shared references stay cheap."""

from __future__ import annotations

import json
import time
from collections import UserDict
from collections.abc import Iterator, Mapping
from typing import Any

import pytest

import rudderstack.ai as ai
from rudderstack.ai import _call_content, _json_safe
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


def _value(key: str) -> Any:
    """A lazy map's value: ``feedback_type`` reads as a number, which action details reject."""
    return 1 if key == "feedback_type" else key


class _Lazy(Mapping[str, Any]):
    """Reads each field when the walk advances to it; the ``failing`` field raises."""

    def __init__(self, keys: list[str], failing: str | None = "past") -> None:
        self._keys = keys
        self._failing = failing
        self.read: list[str] = []

    def __getitem__(self, key: str) -> Any:
        if key not in self._keys:
            raise KeyError(key)
        self.read.append(key)
        if key == self._failing:
            raise LookupError("getter failed")
        return _value(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)


class _LazyDict(dict[str, Any]):
    """A ``dict`` that fetches each value as it is read, ``items()`` too; the ``failing`` field raises."""

    def __init__(self, keys: list[str], failing: str | None) -> None:
        super().__init__(dict.fromkeys(keys))
        self._failing = failing
        self.read: list[str] = []

    def __getitem__(self, key: str) -> Any:
        if not dict.__contains__(self, key):
            raise KeyError(key)
        self.read.append(key)
        if key == self._failing:
            raise LookupError("getter failed")
        return _value(key)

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


_COOKIES = {"rl_session": '{"id":1760342400123}'}
_COOKIE_SESSION = 1760342400123


@pytest.mark.parametrize("failing", [0, 1, 2, 3, None])
@pytest.mark.parametrize("session_at", [0, 1, 2, 3, None])
@pytest.mark.parametrize("kind", ["mapping", "dict_subclass"])
@pytest.mark.parametrize("path", ["event", "pause", "resumed", "end_extra_properties", "action_details"])
def test_every_getter_position_against_the_bound_and_session_check(
    analytics: Any,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    kind: str,
    session_at: int | None,
    failing: int | None,
) -> None:
    """A getter raising at each position, with ``sessionId`` at each position, under a two-value bound.

    No value past the bound is read, and the session check reads none. A getter past the bound changes
    nothing; one within it loses that map, and never lets the cookie session replace the app's own.
    """
    monkeypatch.setattr(_json_safe, "MAX_NODES", 2)
    keys = ["feedback_type", "b", "card_kind", "d"]
    if session_at is not None:
        keys = [*keys[:session_at], "sessionId", *keys[session_at:]][:4]
    lazy: Any = (_Lazy if kind == "mapping" else _LazyDict)(keys, None if failing is None else keys[failing])
    walked = failing is None or failing >= 2  # a failing getter past the bound is never called
    kept = {k: _value(k) for k in keys[:2]} if walked else {}
    app_values = {k: v for k, v in kept.items() if k != "sessionId"}
    # The app's own session, when its map has the key (cut or lost with the map: none); else the cookie's.
    session = kept.get("sessionId") if "sessionId" in keys else _COOKIE_SESSION
    sent: list[dict[str, Any]] = []
    if path == "event":
        ai.start_interaction(user_id="u", context=lazy, cookies=_COOKIES).end()
        sent = [e["context"] for e in analytics.events if e["event"] == "ai_response_received" and walked]
        assert len(sent) == walked
    elif path == "pause":
        snapshot = ai.start_interaction(user_id="u", context=lazy, cookies=_COOKIES).pause()
        assert snapshot is not None
        assert snapshot.get("context") == (kept or None)
        assert ("session_id" in snapshot) == ("sessionId" not in keys or "sessionId" in kept)
        ai.start_interaction(resume=json.loads(json.dumps(snapshot))).end()
        sent = [analytics.events[-1]["context"]]
        assert analytics.events[-1]["event"] == "ai_response_received"
    elif path == "resumed":
        stored = ai.start_interaction(user_id="u", context={"s": 1}, cookies=_COOKIES).pause()
        ai.start_interaction(resume=json.loads(json.dumps(stored)), context=lazy).end()
        if walked:
            sent = [analytics.events[-1]["context"]]
            assert sent[0]["s"] == 1
    elif path == "end_extra_properties":
        ai.start_interaction(user_id="u").end(extra_properties=lazy)
        if walked:
            assert kept.items() <= analytics.events[-1]["properties"].items()
    else:
        ai.track_action(
            "feedback_given", interaction_id="i", conversation_id="c", user_id="u", action_details=lazy
        )
        if walked:
            details = {k: v for k, v in kept.items() if k != "feedback_type"}  # a number: rejected
            assert analytics.events[-1]["event"] == "ai_user_action"
            assert analytics.events[-1]["properties"].get("action_details") == (details or None)
    for context in sent:
        assert {k: context[k] for k in keys if k in context and k != "sessionId"} == app_values
        assert context.get("sessionId") == session
    # Reads stop at the bound, or at the getter that failed; the session check adds none.
    assert set(lazy.read) <= set(keys[: 2 if failing is None else min(2, failing + 1)])


class _City(dict[str, Any]):
    """A dict subclass with its own serializer, which span capture calls."""

    dumps = 0

    def model_dump(self, **_: Any) -> dict[str, Any]:
        type(self).dumps += 1
        return {"display": "Madrid"}


def _span_context_of(shape: str) -> Any:
    if shape == "nested":
        return {"city": _City(name="madrid")}
    if shape == "at_the_limit":  # the last entry takes the walk's last value
        return {"city": _City(name="madrid", codes=[0] * (_json_safe.MAX_NODES - 3))}
    if shape == "root":
        return _City(name="madrid")
    return {"a": 1, "sessionId": "app"}


@pytest.mark.parametrize("resumed", [False, True])
@pytest.mark.parametrize("shape", ["nested", "at_the_limit", "root", "app_session"])
def test_span_context_is_captured_the_same_with_or_without_a_cookie_session(
    analytics: Any, monkeypatch: pytest.MonkeyPatch, shape: str, resumed: bool
) -> None:
    """Span capture serializes the app's own objects; a cookie session only adds ``sessionId``."""
    ai.configure(emit_spans=True)
    sent = []
    for cookies in (None, _COOKIES):
        monkeypatch.setattr(_City, "dumps", 0)
        if resumed:  # the snapshot saves one context key and, with the cookie, its session
            paused = ai.start_interaction(user_id="u", context={"s": 1}, cookies=cookies).pause()
            run = ai.start_interaction(resume=json.loads(json.dumps(paused)), context=_span_context_of(shape))
        else:
            run = ai.start_interaction(user_id="u", context=_span_context_of(shape), cookies=cookies)
        with run.activate(), ai.span(name="s", operation="execute_tool"):
            pass
        run.end()
        sent.append([e for e in analytics.events if e["event"] == "ai_otel_span"][-1]["context"])
        assert _City.dumps == (0 if shape == "app_session" else 1)
    plain, with_cookie = sent
    assert plain.get("s") == (1 if resumed else None)
    if shape == "app_session":
        assert with_cookie == plain
        assert plain["sessionId"] == "app"
    else:
        assert with_cookie == {**plain, "sessionId": _COOKIE_SESSION}
        assert (plain if shape == "root" else plain["city"])["display"] == "Madrid"


@pytest.mark.parametrize("marker_side", ["saved", "live", "live_past_the_limit", "live_type_past_the_limit"])
def test_resumed_span_strips_a_payload_the_merged_context_marks_as_media(
    analytics: Any, monkeypatch: pytest.MonkeyPatch, marker_side: str
) -> None:
    """Marker and payload come from different sides of the merge; the live serializer runs once."""
    monkeypatch.setattr(_City, "dumps", 0)
    ai.configure(emit_spans=True)
    marker: dict[str, Any] = {"mime_type": "image/png"}
    saved: dict[str, Any] = {"data": "iVBORw0KGgo" * 20}
    live: dict[str, Any] = {"city": _City(name="madrid")}
    if marker_side == "saved":
        saved = marker
    else:
        if marker_side != "live":
            # A small span capture limit: the city, its field and two values capture leaves out (functions)
            # fill it, so the marker is cut while the merged map still has room for the saved payload.
            monkeypatch.setattr(_call_content._Budget.__init__, "__defaults__", (5,))
            live.update(f1=len, f2=len)
            if marker_side == "live_type_past_the_limit":
                marker = {"type": "image"}
        live.update(marker)
    paused = ai.start_interaction(user_id="u", context=saved).pause()
    run = ai.start_interaction(resume=json.loads(json.dumps(paused)), context=live)
    with run.activate(), ai.span(name="s", operation="execute_tool"):
        pass
    run.end()
    [span] = [e for e in analytics.events if e["event"] == "ai_otel_span"]
    assert "data" not in span["context"]
    assert span["context"].get("mime_type") == (None if "past_the_limit" in marker_side else "image/png")
    assert span["context"]["city"] == {"display": "Madrid"}
    assert _City.dumps == 1


def test_resumed_span_keeps_a_saved_field_the_live_serializer_leaves_unmarked(analytics: Any) -> None:
    """The live map's ``type`` isn't in its serializer's output and nothing was cut: ``data`` is a field."""
    _City.dumps = 0
    ai.configure(emit_spans=True)
    paused = ai.start_interaction(user_id="u", context={"data": "station name"}).pause()
    run = ai.start_interaction(
        resume=json.loads(json.dumps(paused)), context=_City(type="city", name="madrid")
    )
    with run.activate(), ai.span(name="s", operation="execute_tool"):
        pass
    run.end()
    [span] = [e for e in analytics.events if e["event"] == "ai_otel_span"]
    assert {k: span["context"].get(k) for k in ("display", "data", "type")} == {
        "display": "Madrid",
        "data": "station name",
        "type": None,
    }
    assert _City.dumps == 1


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
