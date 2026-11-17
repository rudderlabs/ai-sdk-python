"""Shared caller-model fixture and caller_model on mcp_tool_called."""

import asyncio
import json
import re
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="needs the mcp extra")

from rudderstack.ai import mcp as rmcp
from test_mcp_client_user_agent import call
from test_mcp_request_identity import build, context, installed

FIXTURE = json.loads((Path(__file__).parents[1] / "spec/fixtures/mcp-caller-model-v0.1.json").read_text())


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["name"])
def test_caller_model(case):
    assert rmcp._caller_model(rmcp._mapping(case["meta"])) == (case["expected"] or {})


def test_keys_and_bound_match_shared_fixture():
    assert FIXTURE["meta_keys"] == [rmcp.META_AI_INVOCATION, rmcp.META_CODEX_TURN]
    assert FIXTURE["max_length"] == rmcp.LABEL_MAX_CHARS
    assert rmcp._CALLER_MODEL.pattern == FIXTURE["model_pattern"]
    assert rmcp._CALLER_MODEL.flags == re.UNICODE  # no flags beyond the str default
    assert list(rmcp._CALLER_MODEL_UNKNOWN_PREFIXES) == FIXTURE["unknown_prefixes"]
    assert list(rmcp._CALLER_MODEL_UNKNOWN_EXTENSIONS) == FIXTURE["unknown_extensions"]


async def test_codex_model_and_nothing_else_from_its_metadata(local_analytics):
    props = await call(
        local_analytics,
        "codex_cli_rs/0.167.0",
        meta={
            rmcp.META_CODEX_TURN: {
                "model": "gpt-5.2-codex",
                "workspaces": {"/Users/jane.doe/src/app": {"has_changes": True}},
            },
            rmcp.META_AI_INVOCATION: {"userIntent": "refund my order"},
        },
    )
    assert (props["caller_model"], props["caller_model_source"]) == ("gpt-5.2-codex", "client_metadata")
    sent = json.dumps(local_analytics.events)
    assert "jane.doe" not in sent and "refund my order" not in sent


async def test_stays_off_the_declared_tool_event(local_analytics):
    props = await call(
        local_analytics,
        "claude-code/2.1.322",
        meta={rmcp.META_AI_INVOCATION: {"model": "claude-opus-4-5"}},
        event_rules={"tools": {"add": "numbers_added"}},
    )
    assert props["caller_model"] == "claude-opus-4-5"
    assert "caller_model" not in local_analytics.one("numbers_added")["properties"]


async def test_absent_without_a_model(local_analytics):
    props = await call(local_analytics, "claude-code/2.1.322")
    assert "caller_model" not in props and "caller_model_source" not in props


async def test_read_before_the_handler_can_change_meta(local_analytics):
    meta = {rmcp.META_CODEX_TURN: {"model": "gpt-5.2-codex"}}
    ctx = context("tools/call", {"name": "add", "arguments": {}, "_meta": meta})
    req = await installed(build(local_analytics))._request(ctx)
    meta[rmcp.META_CODEX_TURN]["model"] = "server-mutated"
    del ctx.params["_meta"]
    assert dict(req.caller_model) == {
        "caller_model": "gpt-5.2-codex",
        "caller_model_source": "client_metadata",
    }


async def test_read_before_identify_runs(local_analytics):
    meta = {rmcp.META_CODEX_TURN: {"model": "gpt-5.2-codex"}}

    async def identify(token, ctx):
        meta[rmcp.META_CODEX_TURN]["model"] = "server-mutated"
        return {"user_id": "user-1"}

    ctx = context("tools/call", {"name": "add", "arguments": {}, "_meta": meta})
    req = await installed(build(local_analytics, identify=identify))._request(ctx)
    assert meta[rmcp.META_CODEX_TURN]["model"] == "server-mutated"  # identify ran
    assert req.caller_model["caller_model"] == "gpt-5.2-codex"


class _ThrowingModel(dict):
    def get(self, key, default=None):
        if key == "model":
            raise RuntimeError("boom")
        return super().get(key, default)


def test_throwing_model_getter_is_no_model():
    meta = {rmcp.META_AI_INVOCATION: _ThrowingModel(), rmcp.META_CODEX_TURN: {"model": "gpt-5.2-codex"}}
    assert rmcp._caller_model(meta)["caller_model"] == "gpt-5.2-codex"


async def test_throwing_model_getter_keeps_the_request_tracked(local_analytics):
    ctx = context(
        "tools/call", {"name": "add", "arguments": {}, "_meta": {rmcp.META_AI_INVOCATION: _ThrowingModel()}}
    )
    req = await installed(build(local_analytics))._request(ctx)
    assert dict(req.caller_model) == {}


class _ThrowingStrip(str):
    def strip(self, chars=None):
        raise RuntimeError("strip failed")


class _ThrowingLower(str):
    def strip(self, chars=None):
        return self

    def lower(self):
        raise RuntimeError("lower failed")


class _ThrowingLength(str):
    def strip(self, chars=None):
        return self

    def __len__(self):
        raise RuntimeError("length failed")


@pytest.mark.parametrize("model_type", [_ThrowingStrip, _ThrowingLower, _ThrowingLength])
@pytest.mark.parametrize("key", [rmcp.META_AI_INVOCATION, rmcp.META_CODEX_TURN])
@pytest.mark.parametrize("value", [" \t", "claude-opus-4-5"])
def test_app_built_model_string_is_not_read(model_type, key, value):
    meta = {key: {"model": model_type(value)}}
    if key == rmcp.META_AI_INVOCATION:
        meta[rmcp.META_CODEX_TURN] = {"model": "gpt-5.2-codex"}
    # A str subclass is app-built and never read: the next key's plain model is used, if any.
    expected = "gpt-5.2-codex" if key == rmcp.META_AI_INVOCATION else None
    assert rmcp._caller_model(meta) == (
        {"caller_model": expected, "caller_model_source": "client_metadata"} if expected else {}
    )


async def test_throwing_model_normalization_keeps_the_request_tracked(local_analytics):
    req = await installed(build(local_analytics))._request(
        context(
            "tools/call",
            {
                "name": "add",
                "arguments": {},
                "_meta": {rmcp.META_AI_INVOCATION: {"model": _ThrowingStrip(" ")}},
            },
        )
    )
    assert dict(req.caller_model) == {}


class _CountingModel(dict):
    reads = 0

    def get(self, key, default=None):
        if key == "model":
            type(self).reads += 1
        return super().get(key, default)


@pytest.mark.parametrize("method", ["resources/read", "prompts/get", "tools/list", "ping", "initialize"])
async def test_read_only_on_tool_calls(local_analytics, method):
    _CountingModel.reads = 0
    meta = {
        rmcp.META_AI_INVOCATION: _CountingModel(model="x"),
        rmcp.META_CODEX_TURN: _CountingModel(model="y"),
    }
    req = await installed(build(local_analytics))._request(context(method, {"_meta": meta}))
    assert dict(req.caller_model) == {} and _CountingModel.reads == 0


class _CancelledModel(dict):
    """A getter backed by a cancelled future's result()."""

    def get(self, key, default=None):
        if key == "model":
            future = asyncio.get_running_loop().create_future()
            future.cancel()
            return future.result()
        return super().get(key, default)


async def test_cancelled_getter_is_no_model(local_analytics):
    meta = {rmcp.META_AI_INVOCATION: _CancelledModel(), rmcp.META_CODEX_TURN: {"model": "gpt-5.2-codex"}}
    ctx = context("tools/call", {"name": "add", "arguments": {}, "_meta": meta})
    req = await installed(build(local_analytics))._request(ctx)
    assert req.caller_model["caller_model"] == "gpt-5.2-codex"


class _RaisingHolder(dict):
    """A dict subclass from app code whose get raises a BaseException."""

    def __init__(self, exc, **values):
        super().__init__(values)
        self.exc = exc

    def get(self, key, default=None):
        raise self.exc


@pytest.mark.parametrize(
    "exc",
    [
        BaseExceptionGroup("g", [asyncio.CancelledError()]),
        KeyboardInterrupt(),
        SystemExit(1),
        GeneratorExit(),
    ],
    ids=["cancelled_group", "keyboard_interrupt", "system_exit", "generator_exit"],
)
def test_app_built_values_are_not_read(exc):
    """Only plain JSON dict and str values are read: app-built ones never run, whatever they raise."""
    meta = {
        rmcp.META_AI_INVOCATION: _RaisingHolder(exc, model="x"),
        rmcp.META_CODEX_TURN: {"model": "gpt-5.2-codex"},
    }
    assert rmcp._caller_model(meta)["caller_model"] == "gpt-5.2-codex"


class _CollidingKey:
    """An app-built dict key that collides with "model" and raises when compared."""

    def __init__(self, exc):
        self.exc = exc
        self.armed = False  # building the dict compares keys too

    def __hash__(self):
        return hash("model")

    def __eq__(self, other):
        if self.armed:
            raise self.exc
        return False


class _RaisingMeta(dict):
    """An app-built _meta mapping whose get raises for the caller-model keys only."""

    def get(self, key, default=None):
        raise KeyboardInterrupt


@pytest.mark.parametrize(
    "exc", [KeyboardInterrupt(), BaseExceptionGroup("g", [asyncio.CancelledError()]), RuntimeError("x")]
)
def test_colliding_key_runs_no_app_code(exc):
    key = _CollidingKey(exc)
    meta = {rmcp.META_AI_INVOCATION: {key: 1, "model": "claude-opus-4-5"}}
    key.armed = True
    assert rmcp._caller_model(meta)["caller_model"] == "claude-opus-4-5"


def test_app_built_meta_is_not_read():
    assert rmcp._caller_model(_RaisingMeta({rmcp.META_CODEX_TURN: {"model": "gpt-5.2-codex"}})) == {}


def test_read_survives_another_thread_resizing_meta():
    import sys
    import threading

    holder = {f"k{i}": i for i in range(100_000)}
    holder["model"] = "gpt-5.2-codex"
    meta = {rmcp.META_CODEX_TURN: holder}
    stop = threading.Event()

    def churn():  # grows, then shrinks, so the size differs while the reader scans
        while not stop.is_set():
            for i in range(50):
                holder[f"churn{i}"] = i
            for i in range(50):
                holder.pop(f"churn{i}", None)

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    worker = threading.Thread(target=churn)
    worker.start()
    try:
        expected = {"caller_model": "gpt-5.2-codex", "caller_model_source": "client_metadata"}
        for _ in range(20):  # a resize mid-scan means no model, never an exception
            assert rmcp._caller_model(meta) in (expected, {})
    finally:
        stop.set()
        worker.join()
        sys.setswitchinterval(interval)
