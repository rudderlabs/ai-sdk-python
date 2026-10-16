"""Background agents: the run fields and ai_task."""

import asyncio
import threading
from typing import Any

import pytest

import rudderstack.ai
from rudderstack.ai import _core
from rudderstack.ai import ai_context, ai_interaction, ai_task, current_interaction, track_action

FIELDS = {
    "account_id": "acct_1",
    "on_behalf_of": "user_7",
    "trigger_source": "webhook",
    "task_name": "alert-triage",
    "parent_interaction_id": "int_parent",
}


def record(interaction: rudderstack.ai.Interaction) -> None:
    interaction.record_call(provider="anthropic", model="claude-haiku-4-5", input_tokens=10, output_tokens=5)


def test_interaction_fields_go_on_every_event(analytics):
    rudderstack.ai.configure(emit_llm_calls=True)
    with ai_interaction(user_id="u", **FIELDS) as interaction:
        record(interaction)
    names = analytics.names()
    assert names == ["ai_user_prompt_created", "ai_llm_response_received", "ai_response_received"]
    for event in analytics.events:
        assert {k: event["properties"].get(k) for k in FIELDS} == FIELDS


def test_unset_and_empty_fields_are_omitted(analytics):
    with ai_interaction(user_id="u", account_id="", on_behalf_of=None):
        pass
    for event in analytics.events:
        assert not FIELDS.keys() & event["properties"].keys()


def test_context_account_and_owner_apply_to_all_events(analytics):
    with ai_context(account_id="acct_ctx", on_behalf_of="owner_ctx", conversation_id="c1"):
        with ai_interaction(user_id="u") as interaction:
            record(interaction)
        with ai_interaction(user_id="u", account_id="acct_explicit"):
            pass
        track_action("feedback_given", interaction_id=interaction.id)
    accounts = [e["properties"]["account_id"] for e in analytics.events]
    assert accounts == ["acct_ctx", "acct_ctx", "acct_explicit", "acct_explicit", "acct_ctx"]
    assert all(e["properties"]["on_behalf_of"] == "owner_ctx" for e in analytics.events)


def test_start_interaction_accepts_the_fields(analytics):
    interaction = rudderstack.ai.start_interaction(trigger="system", **FIELDS)
    interaction.end()
    p = analytics.one("ai_response_received")["properties"]
    assert {k: p[k] for k in FIELDS} == FIELDS


def test_track_action_on_background_run(analytics):
    track_action(
        "feedback_given",
        interaction_id="int_bg",
        conversation_id="conv_bg",
        account_id="acct_1",
        on_behalf_of="user_7",
        user_id="user_7",
        action_details={"feedback_type": "thumbs", "feedback_value": True},
    )
    event = analytics.one("ai_user_action")
    assert event["userId"] == "user_7"
    assert event["properties"]["account_id"] == "acct_1"
    assert event["properties"]["on_behalf_of"] == "user_7"


def test_owned_fields_ignored_in_custom_properties(analytics):
    with ai_interaction(user_id="u", account_id="acct_1") as interaction:
        interaction.end(extra_properties={"account_id": "spoofed", "task_name": "spoofed", "custom": 1})
    p = analytics.one("ai_response_received")["properties"]
    assert p["account_id"] == "acct_1" and "task_name" not in p and p["custom"] == 1


def test_task_basic(analytics):
    with ai_task("alert-triage") as task:
        record(task)
        assert current_interaction() is task
    assert current_interaction() is None
    event = analytics.one("ai_response_received")
    p = event["properties"]
    assert analytics.names() == ["ai_response_received"]
    assert p["trigger"] == "system" and p["task_name"] == "alert-triage"
    assert p["response_status"] == "success"
    assert not {"trigger_source", "parent_interaction_id", "account_id", "on_behalf_of"} & p.keys()
    assert event.get("userId") is None and event["anonymousId"] == "ai_system"


def test_task_with_account_and_owner(analytics):
    with ai_task("digest", account_id="acct_1", on_behalf_of="user_7", trigger_source="schedule"):
        pass
    event = analytics.one("ai_response_received")
    p = event["properties"]
    assert (p["account_id"], p["on_behalf_of"], p["trigger_source"]) == ("acct_1", "user_7", "schedule")
    assert event.get("userId") is None


def test_task_nested_auto_parent(analytics):
    with ai_task("parent", conversation_id="conv_p") as parent, ai_task("child") as child:
        assert current_interaction() is child
    child_p, parent_p = (e["properties"] for e in analytics.named("ai_response_received"))
    assert child_p["parent_interaction_id"] == parent.id
    assert child_p["conversation_id"] == "conv_p"
    assert child_p["trigger_source"] == "agent"
    assert "parent_interaction_id" not in parent_p and "trigger_source" not in parent_p


def test_task_inside_user_interaction_chains_to_it(analytics):
    with ai_interaction(user_id="u", conversation_id="conv_u") as outer, ai_task("sub", trigger_source="api"):
        pass
    child = analytics.named("ai_response_received")[0]["properties"]
    assert child["parent_interaction_id"] == outer.id and child["conversation_id"] == "conv_u"
    assert child["trigger_source"] == "api"  # explicit wins


def test_task_explicit_parent_and_opt_out(analytics):
    with ai_task("parent", conversation_id="conv_p"):
        with ai_task("explicit", parent_interaction_id="int_upstream"):
            pass
        with ai_task("detached", parent_interaction_id=None):
            pass
    explicit, detached, _ = (e["properties"] for e in analytics.named("ai_response_received"))
    assert explicit["parent_interaction_id"] == "int_upstream"
    assert explicit["trigger_source"] == "agent"
    assert "parent_interaction_id" not in detached and "trigger_source" not in detached
    assert detached["conversation_id"] != "conv_p"


def test_task_error_propagates(analytics):
    class Boom(Exception):
        pass

    error = Boom("nope")
    with pytest.raises(Boom) as raised, ai_task("failing"):
        raise error
    assert raised.value is error
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error" and p["error_type"] == "api_error"


class FlushRecorder:
    """Wraps a real client and records flush() calls."""

    def __init__(self, client: Any, fail: bool = False, coroutine: bool = False) -> None:
        self.client = client
        self.flushes = 0
        self.fail = fail
        self.coroutine = coroutine

    def track(self, *args: Any, **kwargs: Any) -> Any:
        return self.client.track(*args, **kwargs)

    def flush(self) -> Any:
        if self.coroutine:
            return self._aflush()
        self.flushes += 1
        if self.fail:
            raise RuntimeError("flush failed")
        return None

    async def _aflush(self) -> None:
        await asyncio.sleep(0)
        self.flushes += 1


def test_task_flushes_on_success_and_error(analytics):
    client = FlushRecorder(analytics.client)
    with ai_task("t", analytics=client):
        pass
    with pytest.raises(ValueError, match="x"), ai_task("t", analytics=client):
        raise ValueError("x")
    with ai_task("t", analytics=client, flush=False):
        pass
    assert client.flushes == 2


def test_a_task_chained_inside_an_interaction_does_not_flush_by_default(analytics):
    """The enclosing request flushes once; a sub-agent's flush would block it on every nested task."""
    client = FlushRecorder(analytics.client)
    with ai_interaction(user_id="u"):
        with ai_task("sub", analytics=client):
            pass
        with ai_task("sub", analytics=client, flush=True):
            pass
        with ai_task("detached", analytics=client, parent_interaction_id=None):
            pass
    assert client.flushes == 2


def test_a_task_started_after_its_interaction_ended_flushes(analytics):
    """Nobody else flushes for an ended interaction (a streamed body, a serverless handler)."""
    client = FlushRecorder(analytics.client)
    with ai_interaction(user_id="u") as interaction:
        interaction.end()
        with ai_task("after", analytics=client) as task:
            pass
    assert client.flushes == 1
    assert task.parent_interaction_id == interaction.id


def test_task_flush_failure_is_swallowed(analytics, caplog):
    client = FlushRecorder(analytics.client, fail=True)
    with ai_task("t", analytics=client):
        pass
    assert client.flushes == 1
    assert analytics.one("ai_response_received")


class HungFlush(FlushRecorder):
    """A client whose flush() never returns, like rudder-sdk-python against a hung data plane."""

    def __init__(self, client: Any) -> None:
        super().__init__(client)
        self.release = threading.Event()

    def flush(self) -> Any:
        self.release.wait()


async def test_a_hung_client_flush_never_blocks_a_task_or_flush(analytics, monkeypatch):
    monkeypatch.setattr(_core, "CLIENT_FLUSH_TIMEOUT", 0.05)
    client = HungFlush(analytics.client)
    try:
        with ai_task("t", analytics=client):
            pass
        async with ai_task("t", analytics=client):
            pass
        assert rudderstack.ai.flush(timeout=0) is False
        assert await rudderstack.ai.aflush(timeout=0) is False
    finally:
        client.release.set()
    assert analytics.names() == ["ai_response_received", "ai_response_received"]


def test_task_flush_without_flush_method(analytics):
    with ai_task("t", analytics=analytics):  # Recorder has no flush()
        pass
    assert analytics.one("ai_response_received")


async def test_task_async_context_manager_awaits_async_flush(analytics):
    client = FlushRecorder(analytics.client, coroutine=True)
    async with ai_task("t", analytics=client) as task:
        await asyncio.sleep(0)
        record(task)
        assert current_interaction() is task
    assert client.flushes == 1
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1


async def test_task_async_nested_and_error(analytics):
    async def job() -> None:
        async with ai_task("parent") as parent:
            async with ai_task("child"):
                pass
            raise KeyError(parent.id)

    with pytest.raises(KeyError) as raised:
        await job()
    parent_id = raised.value.args[0]
    child, outer = (e["properties"] for e in analytics.named("ai_response_received"))
    assert child["parent_interaction_id"] == parent_id
    assert outer["response_status"] == "error"


def test_task_as_sync_decorator(analytics):
    @ai_task("decorated", account_id="acct_1")
    def job(x: int) -> int:
        current = current_interaction()
        assert current is not None
        record(current)
        return x * 2

    assert job(2) == 4
    assert job(3) == 6
    ids = {e["properties"]["interaction_id"] for e in analytics.named("ai_response_received")}
    assert len(ids) == 2  # a fresh interaction per call


async def test_task_as_async_decorator(analytics):
    @ai_task("decorated")
    async def job() -> str:
        await asyncio.sleep(0)
        current = current_interaction()
        assert current is not None
        return current.id

    first = await job()
    p = analytics.one("ai_response_received")["properties"]
    assert p["interaction_id"] == first and p["task_name"] == "decorated"


def test_task_never_takes_identity_or_conversation_from_the_context(analytics):
    with ai_context(user_id="alice", anonymous_id="anon", conversation_id="conv_ctx", account_id="acct"):
        with ai_task("t"):
            with ai_interaction() as nested:  # the task's body runs without the person's identity
                pass
        with ai_task("explicit", user_id="svc_bot"):
            pass
    nested_event, task_event, explicit = analytics.named("ai_response_received")
    assert task_event.get("userId") is None and task_event["anonymousId"] == "ai_system"
    assert task_event["properties"]["conversation_id"] != "conv_ctx"
    assert task_event["properties"]["account_id"] == "acct"
    assert nested_event.get("userId") is None and nested.conversation_id != "conv_ctx"
    assert explicit["userId"] == "svc_bot"


def test_nested_task_inherits_account_owner_and_minted_conversation(analytics):
    with ai_task("parent", account_id="acct_1", on_behalf_of="user_7"), ai_task("child"):
        pass
    child, parent = (e["properties"] for e in analytics.named("ai_response_received"))
    assert (child["account_id"], child["on_behalf_of"]) == ("acct_1", "user_7")
    assert child["conversation_id"] == parent["conversation_id"]


def test_track_action_inside_a_task_inherits_its_account(analytics):
    with ai_task("t", account_id="acct_1", conversation_id="c") as task:
        track_action("shared", interaction_id=task.id, conversation_id="c")
    assert analytics.one("ai_user_action")["properties"]["account_id"] == "acct_1"


def test_ai_interaction_accepts_a_system_trigger(analytics):
    with ai_interaction(trigger="system", task_name="manual-run"):
        pass
    assert analytics.names() == ["ai_response_received"]
    assert analytics.one("ai_response_received")["properties"]["trigger"] == "system"


def test_sync_task_cannot_await_an_async_flush(analytics, caplog):
    client = FlushRecorder(analytics.client, coroutine=True)
    with caplog.at_level("WARNING", logger="rudderstack.ai"), ai_task("t", analytics=client):
        pass
    assert client.flushes == 0
    assert "async with" in caplog.text
    assert analytics.one("ai_response_received")


def test_track_action_inside_a_task_uses_the_tasks_identity_and_conversation(analytics):
    with ai_context(user_id="person", conversation_id="person-conv"):
        with ai_task("job", user_id="svc", conversation_id="conv-task", parent_interaction_id=None) as task:
            track_action("copied_response", interaction_id=task.id)
    action = analytics.one("ai_user_action")
    assert action["userId"] == "svc" and action["properties"]["conversation_id"] == "conv-task"


async def test_one_task_object_shared_by_concurrent_runs(analytics):
    task = ai_task("shared")

    async def run(n: int) -> str:
        async with task as interaction:
            await asyncio.sleep(0.01 * n)
            interaction.record_call(provider="openai", model="m", input_tokens=n, output_tokens=0)
            return interaction.id

    ids = await asyncio.gather(run(1), run(2))
    events = analytics.named("ai_response_received")
    assert len(events) == 2 and len(set(ids)) == 2
    assert sorted(e["properties"]["total_input_tokens"] for e in events) == [1, 2]


async def test_decorated_async_generator_is_one_run_for_the_whole_iteration(analytics):
    @ai_task("streamer")
    async def stream():
        for n in (1, 2):
            current_interaction().record_call(provider="openai", model="m", input_tokens=n, output_tokens=0)
            yield n

    assert [n async for n in stream()] == [1, 2]
    [event] = analytics.named("ai_response_received")
    assert event["properties"]["llm_call_count"] == 2


def test_decorated_generator_is_one_run_for_the_whole_iteration(analytics):
    @ai_task("gen")
    def gen():
        for n in (1, 2):
            current_interaction().record_call(provider="openai", model="m", input_tokens=n, output_tokens=0)
            yield n

    assert list(gen()) == [1, 2]
    [event] = analytics.named("ai_response_received")
    assert event["properties"]["llm_call_count"] == 2
