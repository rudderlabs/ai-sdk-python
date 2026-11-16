"""Property tests for stream parsing, seeded from the recorded streams in spec/fixtures/cassettes:
however the bytes are split, the app and the data plane see the same thing; however a stream is cut
short or corrupted, the app sees exactly what the provider SDK alone gives it."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import httpx
import pytest
from hypothesis import given
from hypothesis import strategies as st
from property_support import Collect, chunks, cuts_in, outcome, spec_errors, sse_body, stable, streaming

import rudderstack.ai
from conftest import reset
from rudderstack.ai import ai_interaction


@dataclass
class Case:
    name: str
    body: bytes
    consume: Callable[[Any, bool], dict[str, Any]]
    """Streams one request through a transport on a raw (``False``) or wrapped client; returns the chunks."""


def _openai(transport: Any, wrapped: bool) -> Any:
    openai = pytest.importorskip("openai")
    from rudderstack.ai.openai import wrap_openai

    client = openai.OpenAI(
        api_key="p",
        base_url="http://property.invalid/v1",
        max_retries=0,
        http_client=httpx.Client(transport=transport),
    )
    return wrap_openai(client) if wrapped else client


def _chat(transport: Any, wrapped: bool) -> dict[str, Any]:
    # The recorded stream ends with a usage chunk; without asking for it, the wrapper (which asks on
    # the app's behalf) would rightly hide that chunk from the app.
    return chunks(
        _openai(transport, wrapped).chat.completions.create(
            model="gpt-4.1-mini",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            stream_options={"include_usage": True},
        )
    )


def _responses(transport: Any, wrapped: bool) -> dict[str, Any]:
    return chunks(_openai(transport, wrapped).responses.create(model="gpt-4.1-mini", input="hi", stream=True))


def _anthropic(transport: Any, wrapped: bool) -> dict[str, Any]:
    anthropic = pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")  # the HTTP package Anthropic's SDK uses
    from rudderstack.ai.anthropic import wrap_anthropic

    client = anthropic.Anthropic(
        api_key="p",
        base_url="http://property.invalid",
        max_retries=0,
        http_client=httpx2.Client(transport=transport),
    )
    return chunks(
        (wrap_anthropic(client) if wrapped else client).messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=64,
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
    )


def _http(case: Case) -> Any:
    return pytest.importorskip("httpx2") if case.name == "anthropic" else httpx


CASES = [
    Case("openai-chat", sse_body("examples/node-openai.json"), _chat),
    Case("openai-responses", sse_body("examples/node-openai-responses.json"), _responses),
    Case("anthropic", sse_body("examples/node-anthropic.json"), _anthropic),
]
analytics = Collect()


@pytest.fixture(scope="module", autouse=True)
def _restore() -> Iterator[None]:
    yield
    reset()


def seen() -> list[Any]:
    return [[e["event"], stable(e["properties"])] for e in analytics.events]


def tracked(case: Case, body: bytes, cuts: list[int]) -> Any:
    """One wrapped stream inside an interaction, with the body delivered in pieces split at ``cuts``."""

    def run() -> dict[str, Any]:
        with ai_interaction(user_id="u", conversation_id="c"):
            return case.consume(streaming(body, cuts, _http(case)), True)

    return outcome(run)


@pytest.fixture(autouse=True)
def _configure() -> None:
    rudderstack.ai.configure(analytics=analytics, capture_content=False, emit_spans=False)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_same_chunks_and_events_however_the_bytes_are_split(case: Case) -> None:
    analytics.events.clear()
    whole = tracked(case, case.body, [])
    assert "value" in whole and "error" not in whole["value"], whole
    events = seen()
    assert events

    @given(cuts_in(len(case.body)))
    def split(cuts: list[int]) -> None:
        analytics.events.clear()
        assert tracked(case, case.body, cuts) == whole
        assert seen() == events
        assert spec_errors(analytics.events) == []

    split()


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_a_cut_or_corrupted_stream_passes_through_as_the_provider_sdk_alone_gives_it(case: Case) -> None:
    @given(
        st.integers(min_value=0, max_value=len(case.body)), st.binary(max_size=64), cuts_in(len(case.body))
    )
    def cut(keep: int, junk: bytes, cuts: list[int]) -> None:
        body = case.body[:keep] + junk
        raw = outcome(lambda: case.consume(streaming(body, cuts, _http(case)), False))
        analytics.events.clear()
        assert tracked(case, body, cuts) == raw
        assert len(analytics.named("ai_response_received")) == 1
        assert spec_errors(analytics.events) == []

    cut()
