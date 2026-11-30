"""Excluded context values are never walked; retained values use the supplying map as their root."""

from collections.abc import Callable, Iterator
from typing import Any

import pytest

import rudderstack.ai as ai
from conftest import reset
from rudderstack.ai._core import _RestoredContext


class Raises(dict[str, Any]):
    reads = 0

    def items(self) -> Any:
        self.reads += 1
        raise ValueError("excluded context value was read")


class MemoryClient:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.after_track: Callable[[], None] = lambda: None

    def track(self, **kwargs: Any) -> bool:
        self.events.append(kwargs)
        self.after_track()
        return True

    def flush(self) -> None:
        pass


@pytest.fixture
def client() -> Iterator[MemoryClient]:
    reset()
    memory = MemoryClient()
    ai.configure(analytics=memory)
    yield memory
    reset()


def test_snapshot_library_value_is_never_walked(client: MemoryClient) -> None:
    ignored = Raises(secret="private")
    context = {"tenant": "kept", "sessionId": "APP", "library": {}}
    run = ai.start_interaction(user_id="u", emit_prompt=False, context=context)
    # Replace library after pause delivery, before the snapshot captures the live context.
    client.after_track = lambda: context.update(library=ignored)
    snapshot = run.pause()
    assert snapshot is not None
    assert snapshot["context"] == {"tenant": "kept", "sessionId": "APP"}
    assert ignored.reads == 0
    assert len(client.events) == 1


def test_restore_library_value_is_never_walked(
    client: MemoryClient, caplog: pytest.LogCaptureFixture
) -> None:
    original = ai.start_interaction(user_id="u", emit_prompt=False)
    snapshot = original.pause()
    assert snapshot is not None
    ignored = Raises(secret="private")
    snapshot["context"] = {"tenant": "kept", "library": ignored}
    restored = ai.start_interaction(resume=snapshot, emit_prompt=False)
    restored.end()
    assert restored.id == original.id
    assert client.events[-1]["context"]["tenant"] == "kept"
    assert "library" not in client.events[-1]["context"]
    assert ignored.reads == 0
    assert "starting a new interaction" not in caplog.text


@pytest.mark.parametrize("path", ["snapshot", "restore", "merge"])
def test_filtered_context_keeps_original_cycle_and_depth_root(client: MemoryClient, path: str) -> None:
    at_limit: dict[str, Any] = {"scalar": "kept"}
    for _ in range(62):
        at_limit = {"inner": at_limit}
    beyond_limit = {"cut": at_limit}
    context: dict[str, Any] = {
        "tenant": "kept",
        "library": {},
        "at_limit": at_limit,
        "beyond_limit": beyond_limit,
    }
    context["self"] = context
    if path == "merge":
        result = _RestoredContext(context, {"library": "live"}).merged()
        result.pop("library")
    else:
        run = ai.start_interaction(
            user_id="u", emit_prompt=False, context=context if path == "snapshot" else None
        )
        snapshot = run.pause()
        assert snapshot is not None
        if path == "snapshot":
            result = snapshot["context"]
        else:
            snapshot["context"] = context
            restored = ai.start_interaction(resume=snapshot, emit_prompt=False)
            assert restored.id == run.id
            restored.end()
            result = dict(client.events[-1]["context"])
            result.pop("wrapperLibrary")
    assert set(result) == {"tenant", "at_limit", "beyond_limit"}
    assert result["tenant"] == "kept"
    assert result["at_limit"] == at_limit
    node = result["beyond_limit"]["cut"]
    for _ in range(61):
        node = node["inner"]
    assert node == {}


@pytest.mark.parametrize("live_cycle", [False, True])
def test_shadowed_stored_context_value_is_never_walked(live_cycle: bool) -> None:
    ignored = Raises(secret="private")
    stored = {"tenant": ignored, "keep": "stored"}
    live: dict[str, Any] = {"tenant": "live"}
    if live_cycle:
        live["tenant"] = live
    result = _RestoredContext(stored, live).merged()
    assert result == ({"keep": "stored"} if live_cycle else {"tenant": "live", "keep": "stored"})
    assert ignored.reads == 0
