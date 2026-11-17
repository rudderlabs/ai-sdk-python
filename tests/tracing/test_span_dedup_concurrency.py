"""SDK-6799 review: an end racing adoption, collections under the registry lock, two loaded copies."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import threading
from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from test_span_dedup import MODEL, source

import rudderstack.ai as ai
from rudderstack.ai import _span
from rudderstack.ai._span import begin_integration, finish_integration
from rudderstack.ai.tracing import create_span_processor
from test_emit_spans import intercepted

KINDS = ["wrapper", "wrapper_async", "stream", "stream_async", "integration"]
PROCESSORS = [("simple",), ("batch",), ("simple", "batch"), ("batch", "simple")]


def _provider(analytics: Any, kinds: tuple[str, ...]) -> tuple[TracerProvider, InMemorySpanExporter]:
    provider = TracerProvider()
    for kind in kinds:
        provider.add_span_processor(create_span_processor(analytics.client, processor=kind))
    apm = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(apm))
    return provider, apm


def _on_another_thread(work: Any) -> None:
    thread = threading.Thread(target=work)
    thread.start()
    thread.join(10)
    assert not thread.is_alive()


async def _sdk_call(kind: str, interaction: Any, inside: Any = lambda: None) -> None:
    """One SDK model call: a provider wrapper (sync or async, streamed or not) or a framework model run."""
    result = {"response_id": "r1", "input_tokens": 1, "output_tokens": 1}

    def chunks() -> Any:
        yield "chunk"

    async def achunks() -> Any:
        yield "chunk"

    def respond(**kwargs: Any) -> Any:
        inside()
        return chunks() if kwargs.get("stream") else result

    async def arespond(**kwargs: Any) -> Any:
        inside()
        return achunks() if kwargs.get("stream") else result

    if kind == "wrapper":
        intercepted(respond)(model="gpt-4o-mini")
    elif kind == "wrapper_async":
        await intercepted(arespond)(model="gpt-4o-mini")
    elif kind == "stream":
        for _ in intercepted(respond)(model="gpt-4o-mini", stream=True):
            pass
    elif kind == "stream_async":
        async for _ in await intercepted(arespond)(model="gpt-4o-mini", stream=True):
            pass
    else:
        model = begin_integration(interaction, "integration model", "chat")
        inside()
        finish_integration(model)


def _end_during_recording_check(span: Any, window: int) -> list[str]:
    """End ``span`` on another thread while its ``window``-th ``is_recording()`` answer is in flight.

    The adopting thread is held at the check until the other thread's ``end()``, and every processor's
    end hook, has returned; it then gets the answer read before the end, as a preempted thread would.
    """
    original = span.is_recording
    calls, hit = 0, []

    def is_recording() -> bool:
        nonlocal calls
        answer: bool = original()
        calls += 1
        if calls == window:
            thread = threading.Thread(target=span.end)
            thread.start()
            thread.join(10)
            hit.append("hung" if thread.is_alive() else "ended")
        return answer

    span.is_recording = is_recording
    return hit


def _spans(analytics: Any) -> list[dict[str, Any]]:
    return [e["properties"] for e in analytics.named("ai_otel_span")]


@pytest.mark.parametrize("window", [1, 2])
@pytest.mark.parametrize("processors", PROCESSORS, ids="+".join)
@pytest.mark.parametrize("kind", KINDS)
async def test_an_end_that_wins_the_race_exports_the_original_and_the_call_keeps_its_own_id(
    analytics: Any, kind: str, processors: tuple[str, ...], window: int
) -> None:
    ai.configure(emit_spans=True)
    provider, apm = _provider(analytics, processors)
    with ai.ai_interaction(user_id="u") as interaction:
        outer = provider.get_tracer("app").start_span("chat outer", attributes=MODEL)
        hit = _end_during_recording_check(outer, window)
        with trace.use_span(outer, end_on_exit=False):
            await _sdk_call(kind, interaction)
    assert hit == ["ended"]  # the window was reached, and the end did not wait for the adoption
    assert provider.force_flush()
    outer_id = f"{outer.get_span_context().span_id:016x}"
    spans = _spans(analytics)
    [sdk] = [s for s in spans if source(s) is not None]
    originals = [s for s in spans if source(s) is None]
    # Every processor exported the original; the SDK span is its child, under an ID of its own.
    assert [s["span_id"] for s in originals] == [outer_id] * len(processors)
    assert sdk["span_id"] != outer_id
    assert sdk["parent_span_id"] == outer_id
    assert len(apm.get_finished_spans()) == 1
    provider.shutdown()


@pytest.mark.parametrize("processors", PROCESSORS, ids="+".join)
@pytest.mark.parametrize("kind", KINDS)
async def test_an_adoption_that_wins_the_race_is_dropped_by_every_processor(
    analytics: Any, kind: str, processors: tuple[str, ...]
) -> None:
    ai.configure(emit_spans=True)
    provider, apm = _provider(analytics, processors)
    with ai.ai_interaction(user_id="u") as interaction:
        outer = provider.get_tracer("app").start_span("chat outer", attributes=MODEL)
        with trace.use_span(outer, end_on_exit=False):
            await _sdk_call(kind, interaction, lambda: _on_another_thread(outer.end))
    assert provider.force_flush()
    [sdk] = _spans(analytics)
    assert source(sdk) is not None
    assert sdk["span_id"] == f"{outer.get_span_context().span_id:016x}"
    assert len(apm.get_finished_spans()) == 1
    provider.shutdown()


@pytest.mark.parametrize("processors", [("simple",), ("simple", "batch")], ids="+".join)
@pytest.mark.parametrize("kind", ["wrapper", "integration"])
async def test_adoption_racing_end_never_loses_or_duplicates(
    analytics: Any, kind: str, processors: tuple[str, ...]
) -> None:
    """Unsynchronized threads, as Go's TestSpanDedupAdoptionRacingEndNeverLosesOrDuplicates."""
    ai.configure(emit_spans=True)
    provider, apm = _provider(analytics, processors)
    tracer = provider.get_tracer("app")
    rounds = 30
    outers = []
    for _ in range(rounds):
        outer = tracer.start_span("chat outer", attributes=MODEL)
        outers.append(outer)
        start = threading.Barrier(2)

        def end(outer: Any = outer, start: Any = start) -> None:
            start.wait(10)
            outer.end()

        thread = threading.Thread(target=end)
        thread.start()
        with ai.ai_interaction(user_id="u") as interaction, trace.use_span(outer, end_on_exit=False):
            start.wait(10)
            await _sdk_call(kind, interaction)
        thread.join(10)
        assert not thread.is_alive()
    assert provider.force_flush()
    spans = _spans(analytics)
    for outer in outers:
        context = outer.get_span_context()
        outer_id = f"{context.span_id:016x}"
        mine = [s for s in spans if s["trace_id"] == f"{context.trace_id:032x}"]
        [sdk] = [s for s in mine if source(s) is not None]
        originals = [s["span_id"] for s in mine if source(s) is None]
        if sdk["span_id"] == outer_id:
            assert originals == []
        else:
            assert originals == [outer_id] * len(processors)
    assert len(apm.get_finished_spans()) == rounds
    provider.shutdown()


def test_the_end_decision_and_adoption_exclude_each_other(analytics: Any) -> None:
    """One entry, one lock: an ended span is never adopted, and a dropped one is never given back."""
    ai.configure(emit_spans=True)
    provider, _ = _provider(analytics, ("simple",))
    tracer = provider.get_tracer("app")
    with ai.ai_interaction(user_id="u"):
        exported, adopted, returned = (tracer.start_span(n, attributes=MODEL) for n in "abc")
    owners = {}
    for span in (exported, adopted, returned):
        context = span.get_span_context()
        owners[span] = _span._otel_calls_by_key[(context.trace_id, context.span_id)]
    owners[adopted].replaced = owners[returned].replaced = True
    assert _span.release_otel_call(owners[returned])  # still open: its IDs go back
    for span in (exported, adopted, returned):
        span.end()
    assert [owners[s].ended for s in (exported, adopted, returned)] == [True, True, True]
    assert not _span.release_otel_call(owners[adopted])  # every processor already dropped it
    assert owners[adopted].replaced
    assert provider.force_flush()
    assert sorted(s["span_name"] for s in _spans(analytics)) == ["a", "c"]
    provider.shutdown()


def _run(code: str, timeout: int = 180) -> subprocess.CompletedProcess[str]:
    """A fresh interpreter: a hang there fails here, by faulthandler's deadline or this timeout."""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


# One interaction with a dedup scenario, a collection forced after every possible number of allocations.
# The garbage is a cycle holding spans the registry knows, so their finalizers and weakref callbacks run
# wherever the collector fires: inside a start hook, an end hook, adoption or export. "reenter" adds an
# object whose __del__ starts and ends a model-call span, as app code can.
GC_SWEEP = """
import faulthandler, gc, json, sys, time
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
import rudderstack.ai as ai
from rudderstack.ai import _span
from rudderstack.ai.tracing import create_span_processor

SHAPE, GARBAGE, PROCESSOR = sys.argv[1:4]
MODEL = {"gen_ai.operation.name": "chat"}
TOOL = {"gen_ai.operation.name": "execute_tool"}


class Client:
    def __init__(self):
        self.names = []

    def track(self, **message):
        if message["event"] == "ai_otel_span":
            self.names.append(message["properties"]["span_name"])

    def flush(self, *args, **kwargs):
        return True


class Reenter:
    def __del__(self):
        tracer.start_span("from __del__", attributes=MODEL).end()


client = Client()
ai.configure(analytics=client, emit_spans=True)
provider = TracerProvider()
provider.add_span_processor(create_span_processor(client, processor=PROCESSOR))
tracer = provider.get_tracer("app")
collections = []
gc.callbacks.append(lambda phase, info: collections.append(phase) if phase == "start" else None)


def litter(interaction):
    # An observed model-call span, and a covered one with a child, all ended and unreachable.
    observed = tracer.start_span("litter observed", attributes=MODEL)
    observed.end()
    handle = _span.begin_wrapper(interaction, time.time_ns(), model="litter")
    with _span.activate(handle):
        covered = tracer.start_span("litter covered", attributes=MODEL)
        with trace.use_span(covered, end_on_exit=True):
            tracer.start_span("litter child", attributes=TOOL).end()
    _span.finish_wrapper(handle, interaction, {"model": "litter"})
    cycle = [observed, covered]
    if GARBAGE == "reenter":
        cycle.append(Reenter())
    cycle.append(cycle)


def scenario(interaction):
    if SHAPE == "adopt":  # the SDK call takes the enclosing model-call span's IDs
        outer = tracer.start_span("otel model", attributes=MODEL)
        with trace.use_span(outer, end_on_exit=False):
            handle = _span.begin_wrapper(interaction, time.time_ns(), model="m")
            _span.finish_wrapper(handle, interaction, {"model": "m"})
        outer.end()
        return ["chat m"]
    # cover: the SDK call covers an inner model-call span, whose child is sent under the SDK call
    handle = _span.begin_wrapper(interaction, time.time_ns(), model="m")
    with _span.activate(handle):
        with tracer.start_as_current_span("otel model", attributes=MODEL):
            tracer.start_span("tool", attributes=TOOL).end()
    _span.finish_wrapper(handle, interaction, {"model": "m"})
    return ["chat m", "tool"]


offset = swept = 0
while True:
    faulthandler.dump_traceback_later(20, exit=True)  # a deadlock ends the process, with its stack
    gc.disable()
    gc.collect()
    with ai.ai_interaction(user_id="u") as interaction:
        litter(interaction)
        provider.force_flush()
        del client.names[:], collections[:]
        gc.set_threshold(gc.get_count()[0] + offset, 1_000_000, 1_000_000)
        gc.enable()
        expected = scenario(interaction)
        provider.force_flush()
        gc.disable()
    fired = bool(collections)
    sent = sorted(n for n in client.names if n != "from __del__")
    assert sent == sorted(expected), (offset, sent)
    if not fired:
        break  # the scenario allocates less than this: every point has been tried
    swept += 1
    offset += 1
faulthandler.cancel_dump_traceback_later()
provider.shutdown()
print(json.dumps({"swept": swept}))
"""


@pytest.mark.parametrize("processor", ["simple", "batch"])
@pytest.mark.parametrize("garbage", ["spans", "reenter"])
@pytest.mark.parametrize("shape", ["adopt", "cover"])
def test_a_collection_at_any_allocation_never_hangs_or_changes_what_is_sent(
    shape: str, garbage: str, processor: str
) -> None:
    result = subprocess.run(
        [sys.executable, "-c", GC_SWEEP, shape, garbage, processor],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert json.loads(result.stdout.splitlines()[-1])["swept"] > 50


def test_no_finalizer_takes_the_registry_lock(analytics: Any) -> None:
    """A span's release is queued without the lock, even while another thread holds it, and applied later."""
    import gc

    ai.configure(emit_spans=True)
    provider, apm = _provider(analytics, ("simple",))
    with ai.ai_interaction(user_id="u"):
        span = provider.get_tracer("app").start_span("chat outer", attributes=MODEL)
    context = span.get_span_context()
    key = (context.trace_id, context.span_id)
    span.end()
    apm.clear()
    assert key in _span._otel_calls_by_key
    held, done = threading.Event(), threading.Event()

    def hold() -> None:
        with _span._otel_calls_lock:
            held.set()
            done.wait(10)

    holder = threading.Thread(target=hold)
    holder.start()
    assert held.wait(10)
    try:
        finished = threading.Event()

        def collect() -> None:
            nonlocal span
            del span
            gc.collect()
            finished.set()

        collector = threading.Thread(target=collect)
        collector.start()
        assert finished.wait(10), "a finalizer waited for the registry lock"
    finally:
        done.set()
        holder.join(10)
    assert not _span.end_otel_call(key)  # the next operation applies the queued release
    assert key not in _span._otel_calls_by_key
    provider.shutdown()


# The same source loaded twice, as a vendored copy is: each copy configures itself and adds its own
# RudderStack processor. The SDK call belongs to the first copy.
COPIES = """
import importlib, importlib.util, itertools, json, pathlib, sys, time
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
import rudderstack.ai as ai
from rudderstack.ai import _span
from rudderstack.ai.tracing import create_span_processor

root = pathlib.Path(ai.__file__).parent
spec = importlib.util.spec_from_file_location(
    "vendored_ai", root / "__init__.py", submodule_search_locations=[str(root)]
)
vendor = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = vendor
spec.loader.exec_module(vendor)
vendor_tracing = importlib.import_module("vendored_ai.tracing")
vendor_span = importlib.import_module("vendored_ai._span")
assert vendor_span is not _span and vendor_span.SpanHandle is not _span.SpanHandle
MODEL = {"gen_ai.operation.name": "chat"}


class Client:
    def __init__(self):
        self.events = []

    def track(self, **message):
        if message["event"] == "ai_otel_span":
            self.events.append(message["properties"])

    def flush(self, *args, **kwargs):
        return True


results = []
kinds = ("simple", "batch")
for shape, reverse, first, second in itertools.product(("inner", "outer"), (False, True), kinds, kinds):
    client = Client()
    ai.configure(analytics=client, emit_spans=True)
    vendor.configure(analytics=client, emit_spans=True)
    provider = TracerProvider()
    processors = [
        create_span_processor(client, processor=first),
        vendor_tracing.create_span_processor(client, processor=second),
    ]
    for processor in processors[::-1] if reverse else processors:
        provider.add_span_processor(processor)
    tracer = provider.get_tracer("app")
    with ai.ai_interaction(user_id="u") as interaction:
        if shape == "inner":
            handle = _span.begin_wrapper(interaction, time.time_ns(), model="m")
            with _span.activate(handle):
                with tracer.start_as_current_span("otel model", attributes=MODEL):
                    tracer.start_span("tool", attributes={"gen_ai.operation.name": "execute_tool"}).end()
            _span.finish_wrapper(handle, interaction, {"model": "m"})
        else:
            with tracer.start_as_current_span("otel model", attributes=MODEL) as outer:
                handle = _span.begin_wrapper(interaction, time.time_ns(), model="m")
                _span.finish_wrapper(handle, interaction, {"model": "m"})
    assert provider.force_flush()
    sdk = next(e for e in client.events if e["span_name"] == "chat m")
    results.append(
        {
            "id": f"{shape}-{'vendored' if reverse else 'installed'}-first-{first}-{second}",
            "names": sorted(e["span_name"] for e in client.events),
            "calls": len({e["span_id"] for e in client.events if e["span_name"] != "tool"}),
            "tools_under_the_sdk_call": [
                e["trace_id"] == sdk["trace_id"] and e["parent_span_id"] == sdk["span_id"]
                for e in client.events
                if e["span_name"] == "tool"
            ],
        }
    )
    provider.shutdown()
one = getattr(vendor_span, "_shared", 1) is getattr(_span, "_shared", 2)
print(json.dumps({"one_registry": one, "results": results}))
"""


@pytest.fixture(scope="module")
def copies() -> dict[str, Any]:
    result = _run(COPIES)
    assert result.returncode == 0, result.stderr[-4000:]
    loaded: dict[str, Any] = json.loads(result.stdout.splitlines()[-1])
    return loaded


def test_two_loaded_copies_share_one_registry(copies: dict[str, Any]) -> None:
    assert copies["one_registry"]
    assert len(copies["results"]) == 16


@pytest.mark.parametrize("second", ["simple", "batch"])
@pytest.mark.parametrize("first", ["simple", "batch"])
@pytest.mark.parametrize("order", ["installed-first", "vendored-first"])
@pytest.mark.parametrize("shape", ["inner", "outer"])
def test_both_copies_processors_drop_the_span_an_sdk_call_covers_or_replaces(
    copies: dict[str, Any], shape: str, order: str, first: str, second: str
) -> None:
    [result] = [r for r in copies["results"] if r["id"] == f"{shape}-{order}-{first}-{second}"]
    # One span for the call, from the SDK. A covered span's child goes out from each copy's processor
    # (two processors, as two of one copy would send it), both times under the SDK call.
    assert result["names"] == ["chat m"] + (["tool", "tool"] if shape == "inner" else [])
    assert result["calls"] == 1
    assert result["tools_under_the_sdk_call"] == ([True, True] if shape == "inner" else [])
