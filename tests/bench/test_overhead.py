"""Per-interaction and per-MCP-call overhead: ``uv run pytest -m bench tests/bench``.

BENCH_OPS and BENCH_BATCHES scale it; ``-k`` picks scenarios. The same scenario IDs run in the
Node.js and Go SDKs. Timings are only reported. With BENCH_GATE=1 (CI), each scenario's extra peak
memory per op must stay within memory_budget.json: measured on CPython 3.12 plus 25%, as
tracemalloc's byte counts repeat from run to run. Raise a ceiling only for a change that needs it.
"""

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
from perf_fakes import CHAT_PARAMS, LONG_PROMPT, NullAnalytics, fake_openai, mcp_server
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


def openai_scenario(scenario_id: str, what: str, *, long: bool = False) -> Scenario:
    raw = fake_openai(long_answer=long)
    wrapped = wrap_openai(fake_openai(long_answer=long))
    params = {**CHAT_PARAMS, "messages": [{"role": "user", "content": LONG_PROMPT}]} if long else CHAT_PARAMS
    start = {**USER, "prompt_text": LONG_PROMPT} if long else USER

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

    results.append(measure(Scenario("interaction/manual", "ai_interaction with one record_call", sdk=sdk)))


def test_interaction_openai() -> None:
    settings()
    results.append(measure(openai_scenario("interaction/openai", "one wrapped chat completion")))


def test_interaction_openai_stream() -> None:
    settings()
    scenario = stream_scenario(
        "interaction/openai-stream", f"one streamed chat completion, {STREAM_CHUNKS} chunks"
    )
    results.append(measure(scenario))


def test_interaction_openai_content() -> None:
    settings(capture_content=True, emit_llm_calls=True)
    what = "4 KB prompt and answer, capture_content and emit_llm_calls on, all text masked"
    results.append(measure(openai_scenario("interaction/openai+content", what, long=True)))


def test_interaction_openai_spans() -> None:
    settings(emit_spans=True)
    results.append(measure(openai_scenario("interaction/openai+spans", "interaction/openai with emit_spans")))


def test_interaction_openai_stream_spans() -> None:
    settings(emit_spans=True)
    scenario = stream_scenario("interaction/openai-stream+spans", "interaction/openai-stream with emit_spans")
    results.append(measure(scenario))


async def test_mcp_tools_call() -> None:
    settings()
    server = mcp_server("bench-mcp")
    wrap_mcp_server(server, analytics=NullAnalytics())
    n = itertools.count()
    async with Client(mcp_server("bench-plain")) as plain, Client(server) as wrapped:

        async def call(client: Client) -> Any:
            # A new interaction ID per call, as from an agent answering many users.
            meta = {"com.rudderstack/interaction_id": f"bench-{next(n)}"}
            return await client.call_tool("lookup_order", {"order": "A-1"}, meta=meta)  # type: ignore[arg-type]

        scenario = Scenario(
            "mcp/tools-call",
            "one tools/call through wrap_mcp_server, in-memory transport",
            sdk=lambda: call(wrapped),
            baseline=lambda: call(plain),
        )
        results.append(await ameasure(scenario))


@pytest.mark.skipif(
    os.environ.get("BENCH_GATE") != "1", reason="set BENCH_GATE=1 to check memory_budget.json"
)
def test_extra_peak_memory_within_budget() -> None:
    """Runs last: the scenarios above that ran stay within their memory ceilings."""
    over = {r.id: r.peak_overhead_bytes for r in results if r.peak_overhead_bytes > MEMORY_BUDGET[r.id]}
    assert not over, f"extra peak memory per op over memory_budget.json: {over}"
