"""A run's start never holds the handler's lock while an interaction ends or user code runs.

Starting a root run starts an interaction, which can end others (TTL, ``max_open_interactions``); ending
one with an open model call takes the handler's lock to detach that call.
"""

import threading
from uuid import uuid4

import pytest

from rudderstack.ai import _core, configure, start_interaction
from rudderstack.ai.langchain import RudderStackCallbackHandler


class Ender:
    """A value whose ``str()`` ends an interaction, as user code in run metadata may."""

    def __init__(self, end):
        self.end = end

    def __str__(self):
        self.end()
        return "v"


class EndingClient:
    """An analytics client whose ``track`` ends another interaction, then delivers."""

    def __init__(self, client, end):
        self.client, self.end = client, end

    def track(self, *args, **kwargs):
        self.end()
        return self.client.track(*args, **kwargs)


def open_call(handler):
    """A root run the handler owns, with a model call in flight: its interaction."""
    root = uuid4()
    handler.on_chain_start({}, {}, run_id=root, metadata={"user_id": "u"})
    handler.on_chat_model_start(
        {},
        [[]],
        run_id=uuid4(),
        parent_run_id=root,
        metadata={"ls_provider": "openai"},
        invocation_params={"model": "gpt-4o"},
    )
    return handler._runs[root].interaction


@pytest.mark.parametrize("trigger", ["ttl", "cap", "on_error", "track", "metadata"])
def test_a_root_run_that_ends_an_interaction_with_an_open_call_does_not_hang(analytics, monkeypatch, trigger):
    configure(emit_llm_calls=True)
    handler = RudderStackCallbackHandler()
    first = open_call(handler)
    ended = threading.Event()

    def end_first():
        if not ended.is_set():
            ended.set()
            first.end()

    metadata = {"user_id": "v"}
    if trigger in ("ttl", "cap"):
        configure(limits={"interaction_ttl_ms": 1000, "max_open_interactions": 1 if trigger == "cap" else 10})
        first._started -= 1.001
        # The cap's forced sweep runs whatever the once-a-second throttle says.
        monkeypatch.setattr(_core, "_next_sweep", 0.0 if trigger == "ttl" else float("inf"))
    elif trigger == "on_error":
        configure(
            limits={"max_open_interactions": 1},
            on_error=lambda error, info: info.get("where") == "maxOpenInteractions" and end_first(),
        )
    elif trigger == "track":
        configure(limits={"interaction_ttl_ms": 1000})
        stale = start_interaction(
            user_id="s", emit_prompt=False, analytics=EndingClient(analytics.client, end_first)
        )
        stale._started -= 1.001
        monkeypatch.setattr(_core, "_next_sweep", 0.0)
    else:
        metadata["user_id"] = Ender(end_first)

    root = uuid4()
    # Daemon: a regression deadlocks it for good.
    starter = threading.Thread(
        target=handler.on_chain_start,
        args=({}, {}),
        kwargs={"run_id": root, "metadata": metadata},
        daemon=True,
    )
    starter.start()
    starter.join(5)
    assert not starter.is_alive(), "the root run's start hung on the handler's lock"
    assert first.ended
    handler.on_chain_end({}, run_id=root)
    call = next(
        e["properties"]
        for e in analytics.named("ai_llm_response_received")
        if e["properties"]["interaction_id"] == first.id
    )
    assert call["error_type"] == "cancelled"
    response = next(
        e["properties"]
        for e in analytics.named("ai_response_received")
        if e["properties"]["interaction_id"] == first.id
    )
    assert response["llm_call_count"] == 1
    if trigger in ("ttl", "cap"):
        assert (response["response_status"], response["end_reason"]) == ("incomplete", "ttl_expired")


def test_a_model_run_whose_parent_ends_while_it_starts_is_not_kept(analytics):
    """Its parent's interaction ends (here from its metadata, as from another thread) before it is added."""
    handler = RudderStackCallbackHandler()
    root = uuid4()
    handler.on_chain_start({}, {}, run_id=root, metadata={"user_id": "u"})
    parent = handler._runs[root].interaction
    child = uuid4()
    handler.on_chat_model_start(
        {},
        [[]],
        run_id=child,
        parent_run_id=root,
        metadata={"ls_provider": "openai", "agent_name": Ender(parent.end)},
        invocation_params={"model": "gpt-4o"},
    )
    assert parent.ended
    assert child not in handler._runs, "an ended interaction can't finish its open call, so the run stays"
    assert not parent._open_streams
