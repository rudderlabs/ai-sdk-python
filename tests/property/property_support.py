"""Shared pieces of the property tests: the Hypothesis profiles, a recording client, wire checks and
the recorded streams in spec/fixtures/cassettes. The Node.js twin is test/property/support.ts."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st

from conftest import conformance_errors, reset

# A fixed derandomized run in CI, so a red run reproduces; fresh examples locally, with the failing
# one printed. HYPOTHESIS_PROFILE picks a profile; HYPOTHESIS_MAX_EXAMPLES raises the count.
_EXAMPLES = int(os.environ.get("HYPOTHESIS_MAX_EXAMPLES", "100"))
settings.register_profile(
    "ci",
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=_EXAMPLES,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile(
    "dev", deadline=None, max_examples=_EXAMPLES, suppress_health_check=[HealthCheck.too_slow]
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE") or ("ci" if os.environ.get("CI") else "dev"))

CASSETTES = Path(__file__).resolve().parents[2] / "spec" / "fixtures" / "cassettes"


class Collect:
    """A RudderStack client that keeps each message as the data plane would receive it."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def track(
        self, *, event: str, properties: dict[str, Any], context: dict[str, Any], **kwargs: Any
    ) -> None:
        self.events.append(
            {
                "event": event,
                "properties": properties,
                "context": context,
                "userId": kwargs.get("user_id"),
                "anonymousId": kwargs.get("anonymous_id"),
            }
        )

    def named(self, name: str) -> list[dict[str, Any]]:
        return [e["properties"] for e in self.events if e["event"] == name]


def spec_errors(events: list[dict[str, Any]]) -> list[str]:
    """Spec violations across ``events`` as they go over the wire (strict JSON); empty when all conform."""
    errors = []
    for event in events:
        try:
            wire = json.loads(json.dumps(event, allow_nan=False, default=str))
        except ValueError as exc:  # NaN or Infinity: not JSON, the data plane rejects the batch
            errors.append(f"{event['event']}: {exc}")
            continue
        errors += [f"{event['event']}: {e}" for e in conformance_errors(wire)]
    return errors


def sse_body(cassette: str, index: int = 0) -> bytes:
    """The SSE body of a recorded streamed response in ``spec/fixtures/cassettes/``."""
    events = json.loads((CASSETTES / cassette).read_text())["interactions"][index]["response"]["events"]

    def data(payload: Any) -> str:
        return payload if isinstance(payload, str) else json.dumps(payload, separators=(",", ":"))

    return "".join(
        (f"event: {e['event']}\n" if e.get("event") else "") + f"data: {data(e['payload'])}\n\n"
        for e in events
    ).encode()


def pieces(body: bytes, cuts: list[int]) -> list[bytes]:
    """``body`` split at the byte offsets ``cuts``."""
    points = sorted({min(len(body), max(0, c)) for c in cuts})
    out, start = [], 0
    for end in [*points, len(body)]:
        if end > start:
            out.append(body[start:end])
        start = end
    return out


def streaming(body: bytes, cuts: list[int], http: Any = httpx) -> Any:
    """A transport answering every request with ``body`` as an event stream delivered in pieces.

    ``http`` is the HTTP package the provider SDK uses: ``httpx``, or ``httpx2`` for Anthropic."""

    def handle(_request: Any) -> Any:
        return http.Response(
            200, headers={"content-type": "text/event-stream"}, content=iter(pieces(body, cuts))
        )

    return http.MockTransport(handle)


def answering(body: Any, http: Any = httpx) -> Any:
    """A transport answering every request with ``body`` as JSON (``http`` as in :func:`streaming`)."""
    return http.MockTransport(lambda _request: http.Response(200, json=body))


def cuts_in(length: int) -> st.SearchStrategy[list[int]]:
    """Byte offsets inside a body of ``length`` bytes."""
    return st.lists(st.integers(min_value=1, max_value=max(1, length - 1)), max_size=40)


# Values a provider could put where a token count belongs: counts, zero, negatives, fractions,
# numbers past 2^53, strings, booleans, None, lists and objects. Magnitudes stay below 1e15, so sums
# of several fields cannot overflow: no provider reports such counts.
odd_number: st.SearchStrategy[Any] = st.one_of(
    st.integers(min_value=0, max_value=2_000_000),
    st.integers(min_value=-1_000_000, max_value=-1),
    st.floats(min_value=-1e15, max_value=1e15, allow_nan=False),
    st.sampled_from([2**53, 2**53 + 2, 0]),
    st.text(max_size=8),
    st.booleans(),
    st.none(),
    st.lists(st.integers(min_value=0), max_size=3),
    st.dictionaries(st.text(max_size=4), st.integers(min_value=0), max_size=3),
)

json_value: st.SearchStrategy[Any] = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False, allow_infinity=False) | st.text(),
    lambda children: st.lists(children, max_size=3) | st.dictionaries(st.text(), children, max_size=3),
    max_leaves=8,
)


def outcome(run: Callable[[], Any]) -> Any:
    """What the app sees: the value, or the error's class and message."""
    try:
        return {"value": run()}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def stable(properties: dict[str, Any]) -> dict[str, Any]:
    """Event properties without the fields that differ between two runs of the same call."""
    return {k: v for k, v in properties.items() if k != "interaction_id" and not k.endswith("_ms")}


def non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def chunks(stream: Iterator[Any]) -> dict[str, Any]:
    """Every chunk of a provider SDK stream the app got, as plain data, and the error that ended the
    stream early, if any."""
    out: list[Any] = []
    try:
        for c in stream:
            out.append(c.model_dump(mode="json", warnings=False) if hasattr(c, "model_dump") else c)
    except Exception as exc:
        return {"chunks": out, "error": f"{type(exc).__name__}: {exc}"}
    return {"chunks": out}


@pytest.fixture(scope="module", autouse=True)
def _restore() -> Iterator[None]:
    yield
    reset()
