"""Shared with the Node.js and Go SDKs: the RudderStack client's own log never shows an app value."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pytest

from rudderstack.ai import configure, start_interaction, track_action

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


def test_an_unencodable_value_is_dropped_where_the_client_drops_it(analytics):
    bad = RuntimeError(SECRET)
    start_interaction(user_id="u").end(
        extra_properties={
            "ok": 1,
            "bad": bad,
            "nested": {"a": 1, "b": bad},
            "listed": [1, bad],
            "dicts": [{"a": 1, "b": bad}],
        }
    )
    props = analytics.one("ai_response_received")["properties"]
    assert props["ok"] == 1
    assert props["nested"] == {"a": 1}
    assert props["dicts"] == [{"a": 1}]
    assert "bad" not in props
    assert "listed" not in props


OVERSIZED: dict[str, Callable[[], Any]] = {
    "action_details": lambda: track_action(
        "feedback_given", interaction_id="i", conversation_id="c", action_details={"notes": SECRET * 1500}
    ),
    "context": lambda: start_interaction(user_id="u", context={"traits": {"bio": SECRET * 1500}}).end(),
    "user ID": lambda: track_action(
        "copied_response", interaction_id="i", conversation_id="c", user_id=SECRET * 1300
    ),
    "prompt text and context": lambda: start_interaction(
        user_id="u", prompt_text=SECRET * 1100, context={"traits": {"plan": SECRET * 120}}
    ).end(),
}


@pytest.mark.parametrize("case", list(OVERSIZED))
def test_an_oversized_event_never_reaches_the_clients_log(analytics, monkeypatch, caplog, case):
    configure(analytics=analytics.client, capture_content=True)
    monkeypatch.setenv("RUDDERSTACK_AI_DEBUG", "1")
    caplog.set_level(logging.DEBUG, logger="rudderstack.ai")
    OVERSIZED[case]()
    analytics.server.reset()
    assert "8812" not in _logged(caplog)


def test_a_decodable_value_is_sent_decoded(analytics):
    start_interaction(user_id="u").end(extra_properties={"note": OnceDecoder()})
    assert analytics.one("ai_response_received")["properties"]["note"] == "decoded"
