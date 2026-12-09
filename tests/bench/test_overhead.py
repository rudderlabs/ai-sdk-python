"""Per-interaction and per-MCP-call overhead: ``uv run pytest -m bench tests/bench``."""

from __future__ import annotations

import itertools
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("openai")
pytest.importorskip("mcp.server.mcpserver", reason="needs the mcp extra")

from bench_harness import Result, Scenario, ameasure, measure, report
from mcp import Client

import rudderstack.ai
from conftest import reset
from perf_fakes import CHAT_PARAMS, CJK_TEXT, EMOJI_TEXT, LONG_PROMPT, NullAnalytics, fake_openai, mcp_server
from rudderstack.ai import ai_interaction
from rudderstack.ai.mcp import wrap_mcp_server
from rudderstack.ai.openai import wrap_openai

pytestmark = pytest.mark.bench

STREAM_CHUNKS = 100
USER: dict[str, Any] = {"user_id": "bench-user", "conversation_id": "bench-conversation"}
results: list[Result] = []
MEMORY_BUDGET: dict[str, int] = json.loads((Path(__file__).parent / "memory_budget.json").read_text())


@pytest.fixture(scope="module", autouse=True)
def _report() -> Iterator[None]:
    yield
    if results:
        sys.__stdout__.write(f"\n{report(results)}\n")

    reset()


def record(result: Result) -> None:
    """Keeps the result for the report and, with BENCH_GATE=1, checks its memory ceiling."""
    results.append(result)
    if os.environ.get("BENCH_GATE") == "1":
        ceiling = MEMORY_BUDGET[result.id]
        assert result.peak_overhead_bytes <= ceiling, (
            f"{result.id}: {result.peak_overhead_bytes} B extra peak memory per op, "
            f"over memory_budget.json ({ceiling})"
        )


def settings(
    *, capture_content: bool = False, emit_spans: bool = False, emit_llm_calls: bool = False
) -> None:
    rudderstack.ai.configure(
        analytics=NullAnalytics(),
        capture_content=capture_content,
        emit_spans=emit_spans,
        emit_llm_calls=emit_llm_calls,
        flush_on_exit=False,
    )


def openai_scenario(scenario_id: str, what: str, *, long: bool = False, text: str | None = None) -> Scenario:
    """``long``: the 4 KB prompt and answer; ``text``: that text as both prompt and answer instead."""
    prompt = text or LONG_PROMPT
    answer: bool | str = text or long
    raw = fake_openai(long_answer=answer)
    wrapped = wrap_openai(fake_openai(long_answer=answer))
    params = {**CHAT_PARAMS, "messages": [{"role": "user", "content": prompt}]} if long else CHAT_PARAMS
    start = {**USER, "prompt_text": prompt} if long else USER

    def sdk() -> None:
        with ai_interaction(**start):
            wrapped.chat.completions.create(**params)

    return Scenario(scenario_id, what, sdk=sdk, baseline=lambda: raw.chat.completions.create(**params))


def stream_scenario(scenario_id: str, what: str) -> Scenario:
    raw = fake_openai(stream_chunks=STREAM_CHUNKS)
    wrapped = wrap_openai(fake_openai(stream_chunks=STREAM_CHUNKS))

    def consume(client: Any) -> None:
        # Ask for usage on both sides: the fake always sends it, and the wrapper would otherwise hide it.
        for _ in client.chat.completions.create(
            **CHAT_PARAMS, stream=True, stream_options={"include_usage": True}
        ):
            pass

    def sdk() -> None:
        with ai_interaction(**USER):
            consume(wrapped)

    return Scenario(
        scenario_id, what, sdk=sdk, baseline=lambda: consume(raw), units=("chunk", STREAM_CHUNKS), scale=0.2
    )


def test_interaction_manual() -> None:
    settings()

    def sdk() -> None:
        with ai_interaction(**USER) as interaction:
            interaction.record_call(provider="openai", model="gpt-4.1-mini", input_tokens=12, output_tokens=5)

    record(measure(Scenario("interaction/manual", "ai_interaction with one record_call", sdk=sdk)))


def test_interaction_app_context() -> None:
    settings()
    context = {f"key_{i}": {"a": i, "b": f"value-{i}", "c": [1, 2, 3], "d": {"e": True}} for i in range(50)}

    def sdk() -> None:
        with ai_interaction(**USER, context=context) as interaction:
            interaction.record_call(provider="openai", model="gpt-4.1-mini", input_tokens=12, output_tokens=5)

    what = "ai_interaction with one record_call and a 50-key nested context"
    record(measure(Scenario("interaction/app-context", what, sdk=sdk)))


def test_interaction_openai() -> None:
    settings()
    record(measure(openai_scenario("interaction/openai", "one wrapped chat completion")))


def test_interaction_openai_stream() -> None:
    settings()
    scenario = stream_scenario(
        "interaction/openai-stream", f"one streamed chat completion, {STREAM_CHUNKS} chunks"
    )
    record(measure(scenario))


def test_interaction_openai_content() -> None:
    settings(capture_content=True, emit_llm_calls=True)
    what = "4 KB prompt and answer, capture_content and emit_llm_calls on, all text masked"
    record(measure(openai_scenario("interaction/openai+content", what, long=True)))


def test_interaction_openai_content_cjk() -> None:
    settings(capture_content=True, emit_llm_calls=True)
    what = "interaction/openai+content with CJK text with fullwidth punctuation"
    record(measure(openai_scenario("interaction/openai+content-cjk", what, long=True, text=CJK_TEXT)))


def test_interaction_openai_content_emoji() -> None:
    settings(capture_content=True, emit_llm_calls=True)
    what = "interaction/openai+content with emoji with ZWJ sequences"
    record(measure(openai_scenario("interaction/openai+content-emoji", what, long=True, text=EMOJI_TEXT)))


def test_interaction_openai_spans() -> None:
    settings(emit_spans=True)
    record(measure(openai_scenario("interaction/openai+spans", "interaction/openai with emit_spans")))


def test_interaction_openai_stream_spans() -> None:
    settings(emit_spans=True)
    scenario = stream_scenario("interaction/openai-stream+spans", "interaction/openai-stream with emit_spans")
    record(measure(scenario))


async def test_mcp_tools_call() -> None:
    settings()
    server = mcp_server("bench-mcp")
    wrap_mcp_server(server, analytics=NullAnalytics())
    n = itertools.count()
    async with Client(mcp_server("bench-plain")) as plain, Client(server) as wrapped:

        async def call(client: Client) -> Any:
            # A new interaction ID per call, as from an agent answering many users.
            meta = {"com.rudderstack/interaction_id": f"00000000-0000-4000-8000-{next(n):012d}"}
            return await client.call_tool("lookup_order", {"order": "A-1"}, meta=meta)  # type: ignore[arg-type]

        scenario = Scenario(
            "mcp/tools-call",
            "one tools/call through wrap_mcp_server, in-memory transport",
            sdk=lambda: call(wrapped),
            baseline=lambda: call(plain),
        )
        record(await ameasure(scenario))
