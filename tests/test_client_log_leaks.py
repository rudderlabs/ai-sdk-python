"""Shared with the Node.js and Go SDKs: the RudderStack client's own log never shows an app value."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from datetime import datetime, timedelta, tzinfo
from decimal import Decimal
from enum import Enum
from typing import Any, NamedTuple

import pytest

from rudderstack.ai import configure, start_interaction, track_action
from rudderstack.ai._json_safe import client_safe

SECRET = "my order 8812 never arrived"


class Opaque:
    """No JSON form; printing it shows the secret."""

    def __str__(self) -> str:
        return SECRET

    __repr__ = __str__


class NoDecoder(Opaque):
    decode = None  # present but not callable: clean() fails on it with TypeError


class BadDecoder(Opaque):
    def decode(self, *_: Any) -> str:
        raise TypeError("no")


class OnceDecoder(Opaque):
    """Decodes the first time only: the client must not be the one to call it."""

    calls = 0

    def decode(self, *_: Any) -> str:
        self.calls += 1
        if self.calls > 1:
            raise TypeError("again")
        return "decoded"


class DecodesToObject(Opaque):
    def decode(self, *_: Any) -> Any:
        return {"inner": Opaque()}


class Proxy(Opaque):
    """Answers every attribute, so each decode returns another proxy."""

    def __getattr__(self, name: str) -> Any:
        return lambda *_: Proxy()


class NoDecoderBytes(bytes):
    decode = None  # clean() fails on it with TypeError and logs its bytes


class NoDecoderBytearray(bytearray):
    decode = None


class NoFloatDecimal(Decimal):
    """clean() calls float() on any Decimal; a TypeError there drops the key and logs the value."""

    def __float__(self) -> float:
        raise TypeError("no")

    def __str__(self) -> str:
        return SECRET

    __repr__ = __str__


class DecodesToSelf(Opaque):
    def decode(self, *_: Any) -> Any:
        return self


class LaterDatetime(datetime):
    def isoformat(self, *_: Any, **__: Any) -> str:
        return "2020-01-01T00:00:00"


class Color(Enum):
    RED = "red"


class Pair(NamedTuple):
    a: int
    b: int


class SecondReadDict(dict):  # type: ignore[type-arg]
    """Plain text on its first read, an exception after: what was checked must be what is sent."""

    def __init__(self) -> None:
        super().__init__(note="kept")
        self.reads = 0

    def _read(self) -> dict[str, Any]:
        self.reads += 1
        return {"note": "kept" if self.reads == 1 else RuntimeError(SECRET)}

    def items(self) -> Any:
        return self._read().items()

    def values(self) -> Any:
        return self._read().values()


def _logged(caplog: pytest.LogCaptureFixture) -> str:
    # The client's records at WARNING and above (its DEBUG prints every payload by design), and the SDK's.
    return "\n".join(
        r.getMessage()
        for r in caplog.records
        if r.levelno >= logging.WARNING or r.name.startswith("rudderstack.ai")
    )


UNENCODABLE: dict[str, Callable[[Any], Any]] = {
    "an ID": lambda bad: track_action("copied_response", interaction_id="i", conversation_id=bad),
    "feature": lambda bad: start_interaction(user_id="u", feature=bad).end(),
    "context": lambda bad: start_interaction(user_id="u", context={"traits": {"note": bad}}).end(),
    "action_details": lambda bad: track_action(
        "feedback_given", interaction_id="i", conversation_id="c", action_details={"extra": bad}
    ),
    "extra_properties in a list": lambda bad: start_interaction(user_id="u").end(
        extra_properties={"tags": ["kept", bad]}
    ),
}


@pytest.mark.parametrize("slot", list(UNENCODABLE))
@pytest.mark.parametrize(
    "bad",
    [
        RuntimeError(SECRET),
        Opaque(),
        NoDecoder(),
        BadDecoder(),
        OnceDecoder(),
        DecodesToObject(),
        Proxy(),
        NoDecoderBytes(SECRET.encode()),
        NoDecoderBytearray(SECRET.encode()),
        NoFloatDecimal(1),
        DecodesToSelf(),
        b"\xff" + SECRET.encode(),
    ],
    ids=[
        "exception",
        "object",
        "decode-none",
        "decode-raises",
        "decode-once",
        "decodes-to-object",
        "proxy",
        "bytes-subclass",
        "bytearray-subclass",
        "decimal-subclass",
        "decodes-to-self",
        "invalid-utf8",
    ],
)
def test_an_unencodable_value_never_reaches_the_clients_log(analytics, monkeypatch, caplog, slot, bad):
    monkeypatch.setenv("RUDDERSTACK_AI_DEBUG", "1")
    caplog.set_level(logging.DEBUG, logger="rudderstack.ai")
    UNENCODABLE[slot](bad)
    analytics.server.reset()  # a dropped ID leaves an event outside the spec; only the logs are under test
    assert SECRET not in _logged(caplog)
    assert "8812" not in _logged(caplog)


@pytest.mark.parametrize("slot", list(UNENCODABLE))
def test_a_container_is_read_once_for_the_client(analytics, monkeypatch, caplog, slot):
    monkeypatch.setenv("RUDDERSTACK_AI_DEBUG", "1")
    caplog.set_level(logging.DEBUG, logger="rudderstack.ai")
    UNENCODABLE[slot](SecondReadDict())
    analytics.server.reset()
    assert "8812" not in _logged(caplog)


@pytest.mark.parametrize("scalar", [str, int, float, bool, type(None)])
@pytest.mark.parametrize("shape", ["value", "dict", "list"])
@pytest.mark.parametrize("error_type", [None, "api_error", "cancelled", "timeout", "empty_result"])
def test_scalar_checks_never_trust_metaclass_equality(
    analytics, monkeypatch, caplog, scalar, shape, error_type
):
    comparisons = []

    class ScalarEquality(type):
        __hash__ = type.__hash__

        def __eq__(cls, other):
            if any(other is builtin for builtin in (str, int, float, bool, type(None))):
                comparisons.append(other)
            return other is scalar

    class AppDict(dict, metaclass=ScalarEquality):
        pass

    bad = AppDict(kept="safe", private=Opaque())
    value = {"dict": {"nested": bad}, "list": [bad]}.get(shape, bad)
    expected = {"dict": {"nested": {"kept": "safe"}}, "list": [{"kept": "safe"}]}.get(shape, {"kept": "safe"})
    monkeypatch.setenv("RUDDERSTACK_AI_DEBUG", "1")
    caplog.set_level(logging.DEBUG, logger="rudderstack.ai")
    configure(emit_llm_calls=True)
    interaction = start_interaction(user_id="u", context={"traits": {"extra": value}})
    assert interaction.record_call(provider="openai", model="m", error_type=error_type)
    interaction.end(extra_properties={"extra": value})

    assert analytics.names() == ["ai_user_prompt_created", "ai_llm_response_received", "ai_response_received"]
    for event in analytics.events:
        assert event["context"]["traits"]["extra"] == expected
    assert analytics.one("ai_response_received")["properties"]["extra"] == expected
    assert SECRET not in _logged(caplog)
    assert not comparisons


class NoItemsDict(dict):  # type: ignore[type-arg]
    def items(self) -> Any:
        raise TypeError("no items")


def test_a_value_failing_with_type_error_loses_only_its_key(analytics):
    # clean() catches a TypeError per key, so only that key goes, not the event.
    start_interaction(user_id="u", context={"traits": {"bad": NoItemsDict(a=1), "plan": "pro"}}).end()
    assert analytics.one("ai_response_received")["context"]["traits"] == {"plan": "pro"}


def test_an_unencodable_value_is_dropped_where_the_client_drops_it(analytics, caplog):
    bad = RuntimeError(SECRET)
    start_interaction(user_id="u").end(
        extra_properties={
            "ok": 1,
            "bad": bad,
            "nested": {"a": 1, "b": bad},
            "listed": [1, bad],
            "dicts": [{"a": 1, "b": bad}],
            "decode_raises": BadDecoder(),
        }
    )
    props = analytics.one("ai_response_received")["properties"]
    assert props["ok"] == 1
    assert props["nested"] == {"a": 1}
    assert props["dicts"] == [{"a": 1}]
    assert "bad" not in props
    assert "listed" not in props
    assert "decode_raises" not in props
    assert "ai_response_received had a value with no JSON form; left it out" in caplog.text


def test_values_the_client_takes_are_sent_as_it_sends_them(analytics):
    start_interaction(user_id="u").end(
        extra_properties={
            "enum": Color.RED,
            "tuple": (1, 2),
            "set": {3},
            "pair": Pair(1, 2),
            "decimal": type("SubDecimal", (Decimal,), {})("1.5"),
            "when": type("SubDatetime", (datetime,), {})(2020, 1, 2),
        }
    )
    props = analytics.one("ai_response_received")["properties"]
    assert props["enum"] == "red"
    assert props["tuple"] == [1, 2]
    assert props["set"] == [3]
    assert props["pair"] == [1, 2]
    assert props["decimal"] == 1.5
    assert props["when"] == "2020-01-02T00:00:00"


class AppZone(tzinfo):
    def utcoffset(self, _: Any) -> timedelta:
        return timedelta(hours=1)


@pytest.mark.parametrize(
    "when",
    [LaterDatetime(2020, 1, 1), datetime(2020, 1, 1, tzinfo=AppZone())],
    ids=["datetime-subclass", "app-tzinfo"],
)
def test_the_client_gets_a_datetime_as_text_when_formatting_it_runs_app_code(when):
    # The client's serializer calls isoformat() again, where a raise is logged with its message.
    handed: list[Any] = []

    class Client:
        def track(self, **kwargs: Any) -> None:
            handed.append(kwargs["properties"].get("when"))

        def flush(self) -> None:
            pass

    configure(analytics=Client())
    start_interaction(user_id="u").end(extra_properties={"when": when})
    assert handed[-1] == when.isoformat()


def test_plain_fields_are_handed_over_as_they_are():
    fields = {"a": [1, {"b": "c"}], "d": None}
    assert client_safe("e", fields) is fields


# case -> (event, outcome, run); the outcomes are shared with the Node.js and Go SDKs.
OVERSIZED: dict[str, tuple[str, str, Callable[[], Any]]] = {
    "action_details": (
        "ai_user_action",
        "dropped",  # nothing in it the SDK may trim, as in Node.js (Go also drops the details)
        lambda: track_action(
            "feedback_given", interaction_id="i", conversation_id="c", action_details={"notes": SECRET * 1500}
        ),
    ),
    "context": (
        "ai_response_received",
        "sent",  # without the app's context
        lambda: start_interaction(user_id="u", context={"traits": {"bio": SECRET * 1500}}).end(),
    ),
    "user ID": (
        "ai_user_action",
        "dropped",
        lambda: track_action(
            "copied_response", interaction_id="i", conversation_id="c", user_id=SECRET * 1300
        ),
    ),
    "text that fits once the context goes": (
        "ai_response_received",
        "sent",  # keeps its text
        lambda: start_interaction(user_id="u", context={"traits": {"bio": SECRET * 1200}}).end(
            response_text="a" * 8000
        ),
    ),
    "prompt text and context": (
        "ai_user_prompt_created",
        "sent",  # without prompt_text
        lambda: start_interaction(
            user_id="u", prompt_text=SECRET * 1100, context={"traits": {"plan": SECRET * 120}}
        ).end(),
    ),
}


@pytest.mark.parametrize("case", list(OVERSIZED))
def test_an_oversized_event_never_reaches_the_clients_log(analytics, monkeypatch, caplog, case):
    event, outcome, run = OVERSIZED[case]
    configure(analytics=analytics.client, capture_content=True)
    monkeypatch.setenv("RUDDERSTACK_AI_DEBUG", "1")
    caplog.set_level(logging.DEBUG, logger="rudderstack.ai")
    run()
    sent = analytics.named(event)
    assert "8812" not in _logged(caplog)
    if outcome == "dropped":
        assert not sent
        assert f"{event} was over 32 KiB after trimming; dropped it" in caplog.text
        return
    message = sent[0]
    wire = {k: v for k, v in message.items() if k != "_write_key"}  # the mock's own tag
    assert len(json.dumps(wire, ensure_ascii=False, separators=(",", ":")).encode()) <= 32 * 1024
    if case == "context":
        assert "traits" not in message["context"]
    if case == "text that fits once the context goes":
        assert message["properties"]["response_text"] == "a" * 8000
    if case == "prompt text and context":
        assert "prompt_text" not in message["properties"]


def test_a_decodable_value_is_sent_decoded(analytics):
    start_interaction(user_id="u").end(extra_properties={"note": OnceDecoder()})
    assert analytics.one("ai_response_received")["properties"]["note"] == "decoded"
