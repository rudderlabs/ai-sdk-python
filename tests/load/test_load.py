"""Sustained load: concurrent interactions (wrapped OpenAI calls, tool calls, streams, provider
errors) and MCP tools/call requests, each from a new interaction, through the real RudderStack client
to a local data plane. Phase 1 has a healthy data plane, phase 2 one that answers HTTP 500.

Run with ``uv run pytest -m load tests/load -s``; LOAD_SECONDS (phase 1; phase 2 runs half as long),
LOAD_RATE (interactions per second, each followed by one MCP call) and LOAD_WORKERS scale it. Phase 1
also waits while the RudderStack client's queue is half full: a fast runner outruns the client's one
upload thread, and the client then drops events, which says nothing about this SDK. Phase 2 lets the
queue fill, and every event must be delivered, refused by the full queue, or lost after the client's
retries. The same workload runs in the Node.js and Go SDKs.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import logging
import os
import platform
import sys
import time
from collections import Counter
from collections.abc import AsyncIterator
from typing import Any

import pytest

pytest.importorskip("openai")
pytest.importorskip("mcp.server.mcpserver", reason="needs the mcp extra")

from load_data_plane import CountingDataPlane
from mcp import Client
from rudderstack.analytics.client import Client as RudderClient

import rudderstack.ai
from conftest import reset
from perf_fakes import CHAT_PARAMS, TOOLS, fake_async_openai, mcp_server
from rudderstack.ai import _core, ai_interaction
from rudderstack.ai import mcp as rmcp
from rudderstack.ai.mcp import wrap_mcp_server
from rudderstack.ai.openai import wrap_openai

pytestmark = pytest.mark.load

SECONDS = float(os.environ.get("LOAD_SECONDS", "30"))
WORKERS = int(os.environ.get("LOAD_WORKERS", "200"))
# The same target as the Node.js and Go SDKs; one CPython process reaches less, and the run checks
# every event it did send.
RATE = float(os.environ.get("LOAD_RATE", "500"))
# Lowered from 10,000 so a short run fills the MCP maps and evicts from them.
MAX_MAP_ENTRIES = 2_000
# Allowed growth of live memory blocks from the end of warm-up to the end of the run, after a full GC.
BLOCK_GROWTH = 1.25
BLOCK_SLACK = 50_000
SERVER = "load-mcp"
EVENTS = {
    "prompts": "ai_user_prompt_created",
    "responses": "ai_response_received",
    "mcp_calls": "mcp_tool_called",
}


class _Client(RudderClient):
    """The RudderStack client, counting by event name what its full queue refused."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.refused: Counter[str] = Counter()

    def track(self, *args: Any, **kwargs: Any) -> Any:
        result = super().track(*args, **kwargs)
        if result[0] is False:
            self.refused[kwargs.get("event", "")] += 1
        return result


def _hold_nothing(record: logging.LogRecord) -> bool:
    """pytest keeps every log record until the test ends, and the memory bound counts what they hold.
    Drops the client's warning per refused event (_Client counts them) and keeps its other records as
    text, without the exception that references the failed batch."""
    if record.msg == "analytics-python queue is full":
        return False
    record.msg, record.args, record.exc_info = record.getMessage(), (), None
    return True


def live_blocks() -> int:
    gc.collect()
    return sys.getallocatedblocks()


async def test_memory_stays_bounded_and_every_event_arrives() -> None:
    plane = CountingDataPlane()
    lost: Counter[str] = Counter()
    client = _Client(
        write_key="LOAD_WRITE_KEY",
        host=plane.url,
        upload_size=100,
        max_retries=2,
        # A batch still failing after its retries.
        on_error=lambda _error, batch: lost.update(str(m.get("event", "")) for m in batch),
    )
    # The client's own logger; the SDK logs under rudderstack.ai, which this filter doesn't see.
    logging.getLogger("rudderstack").addFilter(_hold_nothing)
    # Released however the test ends, so a failed assertion or worker leaves nothing running.
    try:
        errors: Counter[str] = Counter()
        rudderstack.ai.configure(
            analytics=client,
            flush_on_exit=False,
            limits={"max_map_entries": MAX_MAP_ENTRIES},
            on_error=lambda _error, info: errors.update([info["kind"]]),
        )
        openai = wrap_openai(fake_async_openai(stream_chunks=20, fail_every=50))
        seq = 0
        done = Counter[str]()

        async def turn(n: int) -> str | None:
            interaction_id = None
            try:
                with ai_interaction(
                    user_id=f"user-{n % 50_000}", conversation_id=f"c-{n % 5_000}"
                ) as interaction:
                    interaction_id = interaction.id
                    if n % 10 == 0:
                        async for _ in await openai.chat.completions.create(**CHAT_PARAMS, stream=True):
                            pass
                        return interaction_id
                    first = await openai.chat.completions.create(**CHAT_PARAMS, tools=TOOLS)
                    message = first.choices[0].message
                    calls = message.tool_calls or []
                    await openai.chat.completions.create(
                        **{
                            **CHAT_PARAMS,
                            "messages": [
                                *CHAT_PARAMS["messages"],
                                message.model_dump(exclude_none=True),
                                *[
                                    {"role": "tool", "tool_call_id": c.id, "content": "shipped"}
                                    for c in calls[:1]
                                ],
                            ],
                        },
                        tools=TOOLS,
                    )
            except Exception:  # every 50th provider request fails with 429
                pass
            return interaction_id

        async def phase(
            seconds: float, sessions: list[Client], warmup: Any = None, *, keep_up: bool = False
        ) -> float:
            nonlocal seq
            started = time.monotonic()
            until = started + seconds
            next_slot = started
            warmed = False

            async def worker(session: Client) -> None:
                nonlocal seq, next_slot, warmed
                while True:
                    # Recheck pacing and the deadline after sleeping; claim a slot only when starting,
                    # keeping actual starts at least 1 / RATE apart even after a scheduler stall.
                    now = time.monotonic()
                    if now >= until:
                        return
                    if now < next_slot:
                        await asyncio.sleep(next_slot - now)
                        continue
                    if keep_up and client.queue.qsize() > client.queue.maxsize // 2:
                        next_slot = now + 0.01  # all workers wait for the client to catch up
                        continue
                    next_slot = now + 1 / RATE
                    n = seq
                    seq += 1
                    interaction_id = await turn(n)
                    done["interactions"] += 1
                    meta = {"com.rudderstack/interaction_id": interaction_id} if interaction_id else None
                    await session.call_tool("lookup_order", {"order": f"A-{n % 100}"}, meta=meta)  # type: ignore[arg-type]
                    done["mcp_calls"] += 1
                    if warmup and not warmed and time.monotonic() - started > seconds / 4:
                        warmed = True
                        warmup()

            # A TaskGroup cancels and waits for the other workers when one fails.
            async with asyncio.TaskGroup() as group:
                for s in sessions:
                    group.create_task(worker(s))
            return time.monotonic() - started

        # One MCP server per connection, all with one name: their state is shared, as when a server is
        # rebuilt per request.
        servers = []
        for _ in range(WORKERS):
            server = mcp_server(SERVER)
            wrap_mcp_server(server)
            servers.append(server)
        warm_blocks = 0

        def warmup() -> None:
            nonlocal warm_blocks
            # Counted as at the end, with the queue drained and the sessions open, so neither queued
            # events nor session state hide growth.
            assert rudderstack.ai.flush(timeout=60)
            warm_blocks = live_blocks()

        async with _sessions(servers) as sessions:
            phase1 = await phase(SECONDS, sessions, warmup, keep_up=True)
            sent1 = Counter(done)
            assert rudderstack.ai.flush(timeout=60)
            delivered1 = {key: plane.counts[event] for key, event in EVENTS.items()}
            events1 = sum(plane.counts.values())
            refused1 = sum(client.refused.values())
            client.refused.clear()
            lost.clear()

            plane.failing = True
            phase2 = await phase(SECONDS / 2, sessions)
            plane.failing = False
            recovered = rudderstack.ai.flush(timeout=60)
            end_blocks = live_blocks()
        state = rmcp._states.get(SERVER)
        assert state is not None
        maps = {
            "mcp.scopes": len(state.scopes),
            "mcp.argHashes": len(state.arg_hashes),
            "mcp.clientSeen": len(state.seen),
            "mcp.clients": len(state.clients),
            "mcp.servers": len(rmcp._states),
            "mcp.inputRequired": len(state.pending),
            "mcp.toolSchemas": len(state.listing._tools),
            "mcp.nativeContext": len(state.listing._native_context),
            "mcp.resources": len(state.listing._resources),
            "mcp.resourceTemplates": len(state.listing._templates),
            "mcp.validators": len(state.listing._validators),
            "mcp.expiries": len(rmcp._expiries._due),
        }
        p2 = done["interactions"] - sent1["interactions"]
        sent2 = {"prompts": p2, "responses": p2, "mcp_calls": done["mcp_calls"] - sent1["mcp_calls"]}
        accounted2 = {
            key: plane.counts[event] - delivered1[key] + client.refused[event] + lost[event]
            for key, event in EVENTS.items()
        }
        summary = "\n".join(
            [
                f"### Python load test (python {platform.python_version()}, {WORKERS} workers, "
                f"{RATE:.0f} interactions/s target)",
                "",
                "| Phase | Seconds | Interactions | MCP calls | Interactions/s | Data plane |",
                "| --- | --- | --- | --- | --- | --- |",
                f"| 1 healthy | {phase1:.0f} | {sent1['interactions']} | {sent1['mcp_calls']} | "
                f"{sent1['interactions'] / phase1:.0f} | {delivered1['prompts']} prompts, "
                f"{delivered1['responses']} answers, "
                f"{delivered1['mcp_calls']} tool calls delivered, {events1} events in all; "
                f"{refused1} refused by the full client queue |",
                f"| 2 HTTP 500 | {phase2:.0f} | {p2} | {sent2['mcp_calls']} | "
                f"{p2 / phase2:.0f} | {plane.rejected_batches} batches rejected; "
                f"{sum(client.refused.values())} events refused by the full client queue, "
                f"{sum(lost.values())} lost after retries |",
                "",
                f"Live memory blocks after GC: {warm_blocks} after warm-up, {end_blocks} at the end. "
                f"Open interactions at the end: {len(_core._open_interactions)}. "
                f"MCP map sizes (cap {MAX_MAP_ENTRIES}): {maps}. "
                f"Contained errors: {dict(errors)}.",
                "",
            ]
        )
        _publish(summary)

        assert delivered1 == {
            "prompts": sent1["interactions"],
            "responses": sent1["interactions"],
            "mcp_calls": sent1["mcp_calls"],
        }
        assert plane.rejected_batches > 0, "phase 2 never reached a failing data plane"
        assert recovered, "flush after the data plane recovered"
        assert accounted2 == sent2, (
            "each phase-2 event is delivered, refused by the full queue or lost after retries"
        )
        assert len(_core._open_interactions) == 0
        assert len(_core._paused_interactions) == 0
        assert all(size <= MAX_MAP_ENTRIES for size in maps.values()), maps
        if done["mcp_calls"] > MAX_MAP_ENTRIES:
            assert maps["mcp.scopes"] == MAX_MAP_ENTRIES, maps
            assert maps["mcp.argHashes"] == MAX_MAP_ENTRIES, maps
        assert errors["internal"] == 0, "no SDK step may fail"
        assert end_blocks <= warm_blocks * BLOCK_GROWTH + BLOCK_SLACK
    finally:
        logging.getLogger("rudderstack").removeFilter(_hold_nothing)
        client.shutdown()
        plane.close()
        reset()


def _publish(summary: str) -> None:
    sys.__stdout__.write(f"\n{summary}\n")
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(path, "a", encoding="utf-8") as f:
            f.write(summary + "\n")


@contextlib.asynccontextmanager
async def _sessions(servers: list[Any]) -> AsyncIterator[list[Client]]:
    """One in-memory MCP client per server; all that opened are closed, even if a later one fails."""
    async with contextlib.AsyncExitStack() as stack:
        yield [await stack.enter_async_context(Client(s)) for s in servers]
