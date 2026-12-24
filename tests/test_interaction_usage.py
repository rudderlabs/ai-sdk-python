import time
from dataclasses import asdict
from threading import Event, Thread

from rudderstack.ai import _core, configure, start_interaction


def assert_usage_matches(interaction, props):
    usage = asdict(interaction.usage())
    entries = [
        {key: value for key, value in entry.items() if value is not None} for entry in usage.pop("breakdown")
    ]
    assert entries == props.get("usage_breakdown", [])
    for field in (
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "cached_input_tokens",
        "cache_write_tokens",
    ):
        assert usage.pop(field) == props.get(field if field == "total_tokens" else f"total_{field}", 0)
    assert usage.pop("call_count") == props.get("llm_call_count", 0)
    assert usage == {field: props.get(f"total_{field}") for field in usage}


def test_usage_is_a_segment_snapshot(analytics):
    from rudderstack.ai import InteractionUsage, InteractionUsageEntry

    configure(default_prices=False, limits={"max_calls_per_interaction": 1})

    def run(read):
        interaction = start_interaction(user_id="u", emit_prompt=False)
        interaction.record_call(
            provider="openai", model="m", input_tokens=10, output_tokens=2, agent_name="agent", cost_usd=0.5
        )
        if read:
            first = interaction.usage()
            assert isinstance(first, InteractionUsage)
            assert (first.call_count, first.total_tokens, first.cost_usd) == (1, 12, 0.5)
            assert not analytics.named("ai_response_received")
        interaction.record_call(provider="openai", model="m", input_tokens=3, call_purpose="tool")
        if read:
            second = interaction.usage()
            assert (second.call_count, second.total_tokens, second.cost_usd) == (2, 15, None)
            agent, tool = second.breakdown
            assert isinstance(agent, InteractionUsageEntry)
            assert (agent.agent_name, agent.call_purpose, agent.cost_usd) == ("agent", None, 0.5)
            assert (tool.agent_name, tool.call_purpose, tool.cost_usd) == (None, "tool", None)
            assert first.call_count == 1
        props = interaction.end()
        assert_usage_matches(interaction, props)
        return {
            key: value
            for key, value in props.items()
            if key not in {"interaction_id", "conversation_id", "latency_ms"}
        }

    assert run(True) == run(False)

    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_call(provider="openai", model="m", input_tokens=8)
    assert interaction.usage().input_tokens == 8
    interaction.pause()
    assert interaction.usage() == InteractionUsage()
    interaction.record_call(provider="openai", model="m", input_tokens=4)
    assert interaction.usage().input_tokens == 4
    assert_usage_matches(interaction, interaction.end())


def test_usage_filters_parent_span_without_consuming_it(analytics, monkeypatch):
    interaction = start_interaction(user_id="u", emit_prompt=False)
    for span_id, parent, tokens in [("parent", None, 0), ("child", "bridge", 10)]:
        assert interaction.record_span_call(
            provider="openai",
            model="m",
            input_tokens=tokens,
            started_ns=100_000_000,
            ended_ns=110_000_000,
            span_source={
                "traceId": "trace",
                "spanId": span_id,
                "requestModel": "m",
                "start": 100,
                "end": 110,
                "usage": bool(tokens),
                "output": False,
                "error": False,
                "llm": True,
                "ancestors": [],
                **({"parentSpanId": parent} if parent else {}),
            },
        )
    interaction.record_span_ancestry("trace", "bridge", "parent")
    before = [(call, dict(call.span_source)) for call in interaction._calls]
    assert len(before) == 2
    usage = interaction.usage()
    assert (usage.call_count, usage.input_tokens) == (1, 10)
    assert [(call, call.span_source) for call in interaction._calls] == before
    during_end = []
    monkeypatch.setattr(interaction, "flush_prompt", lambda: during_end.append(interaction.usage()))
    assert_usage_matches(interaction, interaction.end())
    assert during_end == [usage]


def test_usage_after_end_does_not_filter_span_calls_again(analytics, monkeypatch):
    interaction = start_interaction(user_id="u", emit_prompt=False)
    now = time.time_ns() // 1_000_000
    # The sibling's clock runs ahead, so end() keeps both calls.
    for span_id, start, tokens in [("prep", now, 0), ("sibling", now + 60_000, 10)]:
        assert interaction.record_span_call(
            provider="openai",
            model="m",
            input_tokens=tokens,
            started_ns=start * 1_000_000,
            ended_ns=(start + 1) * 1_000_000,
            span_source={
                "traceId": "trace",
                "spanId": span_id,
                "requestModel": "m",
                "start": start,
                "end": start + 1,
                "usage": bool(tokens),
                "output": False,
                "error": False,
                "llm": True,
                "ancestors": [],
            },
        )
    props = interaction.end()
    assert props["llm_call_count"] == 2
    monkeypatch.setattr(_core.time, "time_ns", lambda: (now + 120_000) * 1_000_000)
    assert_usage_matches(interaction, props)


def test_usage_does_not_wait_for_pricing_or_run_callbacks(analytics):
    entered, release = Event(), Event()
    callback_reads = []
    interaction = start_interaction(user_id="u", emit_prompt=False)

    def credits(call):
        callback_reads.append(interaction.usage().call_count)
        entered.set()
        assert release.wait(5)
        return 2

    configure(credits=credits)
    worker = Thread(
        target=interaction.record_call,
        kwargs={"provider": "openai", "model": "m", "input_tokens": 5},
        daemon=True,
    )
    worker.start()
    try:
        assert entered.wait(5)
        assert interaction.usage().call_count == 0
        assert callback_reads == [0]
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    assert interaction.usage().credits == 2
    assert_usage_matches(interaction, interaction.end())


def test_usage_keeps_entries_the_event_dropped_to_fit(analytics, monkeypatch):
    monkeypatch.setattr(_core, "MAX_MESSAGE_BYTES", 1000)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    for index in range(5):
        interaction.record_call(provider="openai", model="m", input_tokens=1, agent_name=f"agent-{index}")
    interaction.end()
    props = analytics.one("ai_response_received")["properties"]
    assert len(props.get("usage_breakdown", [])) < 5
    assert len(interaction.usage().breakdown) == 5
    assert interaction.usage().input_tokens == 5
