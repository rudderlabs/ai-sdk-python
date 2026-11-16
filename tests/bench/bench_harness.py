"""A small benchmark runner, the Python twin of the Node.js SDK's ``bench/harness.ts``.

Baseline and SDK batches run interleaved, so drift on a shared runner hits both. Per-op wall time
comes from individual samples (p50, p99), CPU time from ``time.process_time_ns`` per batch.
Allocation pressure is reported as extra GC runs per 10k ops, and, from a separate pass under
``tracemalloc``, as the extra peak memory one op needs and the memory still held per op afterwards.
"""

from __future__ import annotations

import gc
import json
import os
import platform
import statistics
import sys
import time
import tracemalloc
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

OPS = int(os.environ.get("BENCH_OPS", "1000"))
BATCHES = int(os.environ.get("BENCH_BATCHES", "10"))
# tracemalloc slows every allocation down: the memory pass runs fewer ops.
MEMORY_OPS = int(os.environ.get("BENCH_MEMORY_OPS", "100"))


@dataclass
class Scenario:
    id: str
    what: str
    sdk: Callable[[], Any]
    """The operation with the SDK; for ``ameasure``, a coroutine function."""
    baseline: Callable[[], Any] | None = None
    """The same work without the SDK; absent when the SDK call is the whole operation."""
    units: tuple[str, int] | None = None
    """Divides the overhead into a per-unit figure (stream chunks)."""
    scale: float = 1.0
    """Ops per batch relative to BENCH_OPS, for slow scenarios."""


@dataclass
class Result:
    id: str
    what: str
    baseline_p50_us: float | None
    sdk_p50_us: float
    sdk_p99_us: float
    overhead_p50_us: float
    overhead_cpu_us: float
    per_unit: dict[str, Any] | None
    extra_gc_per_10k: float
    peak_overhead_bytes: int
    retained_bytes_per_op: int


class _GcCounter:
    """Counts collections while ``side`` is set; gc callbacks run synchronously, so attribution is exact."""

    def __init__(self) -> None:
        self.side: str | None = None
        self.runs = {"baseline": 0, "sdk": 0}

    def __call__(self, phase: str, _info: dict[str, Any]) -> None:
        if phase == "start" and self.side:
            self.runs[self.side] += 1


def _quantile(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))] if s else 0.0


class _Samples:
    def __init__(self) -> None:
        self.wall: dict[str, list[float]] = {"baseline": [], "sdk": []}
        self.cpu: dict[str, list[float]] = {"baseline": [], "sdk": []}


def _ops(scenario: Scenario) -> int:
    return max(10, round(OPS * scenario.scale))


def _result(
    scenario: Scenario, s: _Samples, gcs: _GcCounter, ops: int, memory: dict[str, tuple[float, float]]
) -> Result:
    base = scenario.baseline is not None
    p50 = {k: statistics.median(v) if v else 0.0 for k, v in s.wall.items()}
    cpu = {k: statistics.median(v) if v else 0.0 for k, v in s.cpu.items()}
    per_10k = {k: gcs.runs[k] / (ops * BATCHES) * 10_000 for k in gcs.runs}
    overhead = p50["sdk"] - p50["baseline"]
    return Result(
        id=scenario.id,
        what=scenario.what,
        baseline_p50_us=round(p50["baseline"], 1) if base else None,
        sdk_p50_us=round(p50["sdk"], 1),
        sdk_p99_us=round(_quantile(s.wall["sdk"], 0.99), 1),
        overhead_p50_us=round(overhead, 1),
        overhead_cpu_us=round(cpu["sdk"] - cpu["baseline"], 1),
        per_unit={"name": scenario.units[0], "overhead_us": round(overhead / scenario.units[1], 3)}
        if scenario.units
        else None,
        extra_gc_per_10k=round(per_10k["sdk"] - per_10k["baseline"], 1),
        peak_overhead_bytes=round(memory["sdk"][0] - (memory["baseline"][0] if base else 0)),
        retained_bytes_per_op=max(0, round(memory["sdk"][1])),
    )


def _memory(run_op: Callable[[], None], ops: int) -> tuple[float, float]:
    """Median extra peak memory of one op, and memory still held per op after a second round."""
    gc.collect()
    tracemalloc.start()
    try:
        peaks = []
        for _ in range(ops):
            before, _peak = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            run_op()
            _current, peak = tracemalloc.get_traced_memory()
            peaks.append(peak - before)
        gc.collect()
        held, _ = tracemalloc.get_traced_memory()
        for _ in range(ops):
            run_op()
        gc.collect()
        after, _ = tracemalloc.get_traced_memory()
        return statistics.median(peaks), (after - held) / ops
    finally:
        tracemalloc.stop()


def measure(scenario: Scenario) -> Result:
    """Measures a synchronous scenario."""
    ops, s, gcs = _ops(scenario), _Samples(), _GcCounter()

    def batch(side: str, op: Callable[[], Any]) -> None:
        # Start each batch collected, so one side's garbage is not collected in the other's batch.
        gc.collect()
        cpu0 = time.process_time_ns()
        gcs.side = side
        for _ in range(ops):
            t = time.perf_counter_ns()
            op()
            s.wall[side].append((time.perf_counter_ns() - t) / 1000)
        gcs.side = None
        s.cpu[side].append((time.process_time_ns() - cpu0) / ops / 1000)

    for _ in range(ops):
        if scenario.baseline:
            scenario.baseline()
        scenario.sdk()
    gc.callbacks.append(gcs)
    try:
        for _ in range(BATCHES):
            if scenario.baseline:
                batch("baseline", scenario.baseline)
            batch("sdk", scenario.sdk)
    finally:
        gc.callbacks.remove(gcs)
    memory = {"sdk": _memory(scenario.sdk, MEMORY_OPS)}
    if scenario.baseline:
        memory["baseline"] = _memory(scenario.baseline, MEMORY_OPS)
    return _result(scenario, s, gcs, ops, memory)


async def ameasure(scenario: Scenario) -> Result:
    """Measures an asynchronous scenario, inside the running event loop."""
    ops, s, gcs = _ops(scenario), _Samples(), _GcCounter()

    async def batch(side: str, op: Callable[[], Awaitable[Any]]) -> None:
        gc.collect()
        cpu0 = time.process_time_ns()
        gcs.side = side
        for _ in range(ops):
            t = time.perf_counter_ns()
            await op()
            s.wall[side].append((time.perf_counter_ns() - t) / 1000)
        gcs.side = None
        s.cpu[side].append((time.process_time_ns() - cpu0) / ops / 1000)

    async def amemory(op: Callable[[], Awaitable[Any]]) -> tuple[float, float]:
        gc.collect()
        tracemalloc.start()
        try:
            peaks = []
            for _ in range(MEMORY_OPS):
                before, _peak = tracemalloc.get_traced_memory()
                tracemalloc.reset_peak()
                await op()
                _current, peak = tracemalloc.get_traced_memory()
                peaks.append(peak - before)
            gc.collect()
            held, _ = tracemalloc.get_traced_memory()
            for _ in range(MEMORY_OPS):
                await op()
            gc.collect()
            after, _ = tracemalloc.get_traced_memory()
            return statistics.median(peaks), (after - held) / MEMORY_OPS
        finally:
            tracemalloc.stop()

    for _ in range(ops):
        if scenario.baseline:
            await scenario.baseline()
        await scenario.sdk()
    gc.callbacks.append(gcs)
    try:
        for _ in range(BATCHES):
            if scenario.baseline:
                await batch("baseline", scenario.baseline)
            await batch("sdk", scenario.sdk)
    finally:
        gc.callbacks.remove(gcs)
    memory = {"sdk": await amemory(scenario.sdk)}
    if scenario.baseline:
        memory["baseline"] = await amemory(scenario.baseline)
    return _result(scenario, s, gcs, ops, memory)


def _cpu() -> str:
    """The CPU model and core count, for reading the numbers."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            model = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        model = platform.processor() or "unknown CPU"
    return f"{model}, {os.cpu_count()} cores"


def report(results: list[Result]) -> str:
    """Writes the results as JSON (BENCH_OUT) and a Markdown table to the terminal and the job summary."""
    out = Path(os.environ.get("BENCH_OUT", Path(__file__).parent / "results" / "python.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    runtime = f"python {platform.python_version()}"
    where = f"{sys.platform}-{platform.machine()}"
    out.write_text(
        json.dumps(
            {"runtime": runtime, "platform": where, "cpu": _cpu(), "results": [asdict(r) for r in results]},
            indent=2,
        )
        + "\n"
    )
    dash = "\N{EN DASH}"
    rows = [
        " | ".join(
            str(x)
            for x in (
                r.id,
                dash if r.baseline_p50_us is None else r.baseline_p50_us,
                r.sdk_p50_us,
                r.sdk_p99_us,
                r.overhead_p50_us,
                r.overhead_cpu_us,
                f"{r.per_unit['overhead_us']} per {r.per_unit['name']}" if r.per_unit else dash,
                r.extra_gc_per_10k,
                r.peak_overhead_bytes,
                r.retained_bytes_per_op,
            )
        )
        for r in results
    ]
    table = "\n".join(
        [
            f"### Python SDK overhead ({runtime}, {where}, {_cpu()})",
            "",
            "| Scenario | Baseline p50 µs | With SDK p50 µs | With SDK p99 µs | Overhead p50 µs "
            "| Overhead CPU µs | Per unit µs | Extra GC per 10k ops | Extra peak B/op "
            "| Retained B/op |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            *[f"| {row} |" for row in rows],
            "",
        ]
    )
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(table + "\n")
    return table
