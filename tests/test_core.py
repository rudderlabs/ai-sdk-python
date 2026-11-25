import asyncio
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime
from typing import Any

import pytest

import rudderstack.ai
from conftest import SCHEMA, assert_conforms
from rudderstack.ai import (
    __version__,
    ai_context,
    ai_interaction,
    ai_task,
    current_context,
    current_interaction,
    register_price,
    start_interaction,
    track_action,
)
from rudderstack.ai._core import (
    error_type_for_exception,
    mark_recorded,
    resolve_interaction_for_call,
    status_for_exception,
    wrapper_context,
)


@pytest.mark.parametrize("emit_llm_calls", [False, True])
def test_end_tool_hook_rejects_manual_model_call(analytics, emit_llm_calls) -> None:
    accepted = []

    def hook(*_args):
        accepted.append(interaction.record_call(provider="openai", model="model", input_tokens=1))
        return True

    rudderstack.ai.configure(
        emit_llm_calls=emit_llm_calls,
        event_rules={"tools": {"lookup": {"event": "lookup_done", "when": hook}}},
    )
    interaction = start_interaction(user_id="u")
    interaction.record_tool_call(tool_names=["lookup"])
    interaction.end()
    assert accepted == [False]
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 0
    assert not analytics.named("ai_llm_response_received")


def test_response_token_totals_are_declared_in_the_public_schema() -> None:
    response_props = SCHEMA["$defs"]["ai_response_received"]["properties"]
    usage_props = SCHEMA["$defs"]["usage_entry"]["properties"]
    for total, breakdown in {
        "total_input_tokens": "input_tokens",
        "total_output_tokens": "output_tokens",
        "total_tokens": "total_tokens",
        "total_cached_input_tokens": "cached_input_tokens",
        "total_cache_write_tokens": "cache_write_tokens",
    }.items():
        assert response_props[total]["type"] == "integer"
        assert response_props[total]["minimum"] == 0
        assert usage_props[breakdown]["type"] == "integer"
        assert usage_props[breakdown]["minimum"] == 0


def test_multi_model_interaction_emits_one_event_with_breakdown(analytics, prices):
    with ai_context(user_id="user_42", conversation_id="conv_1", feature="support_bot"):
        with ai_interaction(input_method="text") as interaction:
            interaction.record_call(
                provider="openai",
                model="gpt-4o-mini",
                input_tokens=1000,
                output_tokens=100,
                agent_name="planner",
            )
            interaction.record_call(
                provider="openai",
                model="gpt-4o-mini",
                input_tokens=900,
                output_tokens=110,
                agent_name="planner",
            )
            interaction.record_call(
                provider="anthropic",
                model="claude-sonnet-4-5-20250929",
                input_tokens=3580,
                output_tokens=430,
                cached_input_tokens=3200,
                agent_name="writer",
                finish_reason="end_turn",
            )
            interaction.record_tool_call(2)

    prompt = analytics.one("ai_user_prompt_created")
    response = analytics.one("ai_response_received")
    p = response["properties"]
    assert prompt["properties"]["interaction_id"] == p["interaction_id"]
    assert prompt["properties"]["input_method"] == "text"
    assert response["userId"] == "user_42"
    assert "spec_version" not in p and p["feature"] == "support_bot"
    assert response["context"]["wrapperLibrary"]["specVersion"] == "0.4.0"
    assert p["response_status"] == "success" and p["trigger"] == "user"
    assert p["llm_call_count"] == 3 and p["tool_call_count"] == 2
    assert p["primary_model"] == "claude-sonnet-4-5" and p["primary_provider"] == "anthropic"
    assert p["total_input_tokens"] == 5480 and p["total_output_tokens"] == 640
    assert p["total_tokens"] == 5480 + 640
    assert p["total_cached_input_tokens"] == 3200
    assert p["total_cache_write_tokens"] == 0
    assert p["finish_reason"] == "end_turn"
    assert p["latency_ms"] >= 0
    # totals equal the sum of the breakdown (spec rule 3)
    assert len(p["usage_breakdown"]) == 2
    assert round(sum(e["cost_usd"] for e in p["usage_breakdown"]), 8) == p["total_cost_usd"]
    planner = next(e for e in p["usage_breakdown"] if e.get("agent_name") == "planner")
    assert planner["call_count"] == 2 and planner["input_tokens"] == 1900
    assert planner["total_tokens"] == 1900 + 210
    assert all(e["total_tokens"] == e["input_tokens"] + e["output_tokens"] for e in p["usage_breakdown"])


def test_no_prices_means_tokens_only(analytics):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="gpt-4o", input_tokens=10, output_tokens=5)
    p = analytics.one("ai_response_received")["properties"]
    assert "total_cost_usd" not in p and "cost_usd" not in p["usage_breakdown"][0]
    assert "agent_name" not in p["usage_breakdown"][0]
    assert p["total_tokens"] == 15


def test_register_price_matches_dated_model_and_provider(analytics):
    register_price("gpt-4o", input_per_mtok=2.0, output_per_mtok=8.0, cached_input_per_mtok=1.0)
    register_price("gpt-4o", input_per_mtok=1.0, output_per_mtok=1.0, provider="azure.ai.openai")
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(
            provider="openai",
            model="gpt-4o-2024-08-06",
            input_tokens=1_000_000,
            output_tokens=1_000_000,
            cached_input_tokens=500_000,
        )
        interaction.record_call(
            provider="azure.ai.openai", model="gpt-4o", input_tokens=1_000_000, output_tokens=1_000_000
        )
    breakdown = analytics.one("ai_response_received")["properties"]["usage_breakdown"]
    by_provider = {e["provider"]: e["cost_usd"] for e in breakdown}
    assert by_provider["openai"] == pytest.approx(0.5 * 2 + 0.5 * 1 + 8)
    assert by_provider["azure.ai.openai"] == pytest.approx(2.0)


def test_price_objects_and_cache_write_rate(analytics):
    rudderstack.ai.configure(
        prices={
            "claude-x": rudderstack.ai.Price(
                input_per_mtok=1.0, output_per_mtok=2.0, cache_write_per_mtok=4.0
            )
        }
    )
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(
            provider="anthropic",
            model="claude-x",
            input_tokens=3_000_000,
            output_tokens=0,
            cache_write_tokens=1_000_000,
        )
    p = analytics.one("ai_response_received")["properties"]
    assert p["total_cost_usd"] == pytest.approx(2.0 + 4.0)
    assert p["total_cache_write_tokens"] == 1_000_000
    assert p["usage_breakdown"][0]["cache_write_tokens"] == 1_000_000


def test_total_cost_omitted_when_any_call_unpriced(analytics):
    rudderstack.ai.configure(prices={"gpt-4o": {"input_per_mtok": 2.5, "output_per_mtok": 10}})
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="gpt-4o", input_tokens=10, output_tokens=5)
        interaction.record_call(provider="acme", model="in-house-llm", input_tokens=10, output_tokens=5)
    p = analytics.one("ai_response_received")["properties"]
    assert "total_cost_usd" not in p
    priced = [e for e in p["usage_breakdown"] if "cost_usd" in e]
    assert len(priced) == 1 and priced[0]["model"] == "gpt-4o"


def test_unknown_usage_is_unpriced_not_zero(analytics):
    register_price("gpt-4o", input_per_mtok=2.5, output_per_mtok=10)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="gpt-4o", usage_known=False)
    assert "total_cost_usd" not in analytics.one("ai_response_received")["properties"]


def test_failed_calls_carry_no_cost(analytics):
    # A warehouse types a column from its first value; a 0 (or 0.0) makes cost columns integer.
    rudderstack.ai.configure(emit_llm_calls=True)
    register_price("m", input_per_mtok=1, output_per_mtok=1)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="m", error_type="rate_limit")
    calls = analytics.named("ai_llm_response_received")
    p = analytics.one("ai_response_received")["properties"]
    assert "cost_usd" not in calls[0]["properties"]
    assert "total_cost_usd" not in p and "cost_usd" not in p["usage_breakdown"][0]


def test_failed_calls_do_not_hide_the_priced_total(analytics):
    register_price("m", input_per_mtok=1_000_000, output_per_mtok=1_000_000)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="m", error_type="rate_limit")
        interaction.record_call(provider="openai", model="m", input_tokens=2, output_tokens=1)
        interaction.record_call(provider="openai", model="m", error_type="cancelled")
    p = analytics.one("ai_response_received")["properties"]
    assert p["total_cost_usd"] == 3.0 and p["usage_breakdown"][0]["cost_usd"] == 3.0
    assert p["usage_breakdown"][0]["error_count"] == 2


def test_framework_cost_of_a_failed_call_is_kept(analytics):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="anthropic", model="m", error_type="max_turns", cost_usd=0.02)
    assert analytics.one("ai_response_received")["properties"]["total_cost_usd"] == 0.02


def test_a_real_zero_cost_is_kept(analytics):
    register_price("free-model", input_per_mtok=0, output_per_mtok=0)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="free-model", input_tokens=10, output_tokens=5)
    assert analytics.one("ai_response_received")["properties"]["total_cost_usd"] == 0


def test_a_framework_cost_of_integer_zero_is_sent_as_a_float(analytics):
    """The first value types the warehouse column: an int 0 would make it integer."""
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(
            provider="anthropic", model="gw", input_tokens=10, output_tokens=5, cost_usd=0
        )
    props = analytics.one("ai_response_received")["properties"]
    assert props["total_cost_usd"] == 0 and isinstance(props["total_cost_usd"], float)
    assert isinstance(props["usage_breakdown"][0]["cost_usd"], float)


def test_framework_cost_wins_over_registered_price(analytics):
    register_price("claude-opus-4-1", input_per_mtok=100, output_per_mtok=100)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(
            provider="anthropic", model="claude-opus-4-1", input_tokens=10, output_tokens=5, cost_usd=0.01
        )
    assert analytics.one("ai_response_received")["properties"]["total_cost_usd"] == 0.01


def test_intent_outcome_and_trace_id(analytics):
    with ai_interaction(user_id="u", intent="refund_request", trace_id="trace-1") as interaction:
        interaction.set_outcome("resolved")
    prompt = analytics.one("ai_user_prompt_created")["properties"]
    p = analytics.one("ai_response_received")["properties"]
    assert prompt["intent"] == "refund_request" and p["intent"] == "refund_request"
    assert p["outcome"] == "resolved" and p["trace_id"] == "trace-1"
    assert "outcome" not in prompt and "trace_id" not in prompt


def test_set_intent_before_first_call_goes_on_held_prompt(analytics):
    with ai_interaction(user_id="u") as interaction:
        interaction.set_intent("refund_request")
        resolve_interaction_for_call()
    assert analytics.one("ai_user_prompt_created")["properties"]["intent"] == "refund_request"


def test_configure_prices_merges_and_clear_prices_resets(analytics):
    rudderstack.ai.configure(prices={"gpt-4o": {"input_per_mtok": 1, "output_per_mtok": 1}})
    rudderstack.ai.configure(prices={"gpt-4o-mini": {"input_per_mtok": 2, "output_per_mtok": 2}})
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(
            provider="openai", model="gpt-4o-2024-08-06", input_tokens=1_000_000, output_tokens=0
        )
        interaction.record_call(
            provider="openai", model="gpt-4o-mini-2024-07-18", input_tokens=1_000_000, output_tokens=0
        )
    costs = [e["cost_usd"] for e in analytics.one("ai_response_received")["properties"]["usage_breakdown"]]
    assert costs == [1.0, 2.0]  # both registrations kept; each prices its own versions
    rudderstack.ai.clear_prices()
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="gpt-4o", input_tokens=1, output_tokens=1)
    assert "total_cost_usd" not in analytics.named("ai_response_received")[-1]["properties"]


def test_set_intent_after_prompt_goes_on_response_only(analytics):
    with ai_interaction(user_id="u") as interaction:
        resolve_interaction_for_call()  # first model call starts: prompt is sent
        interaction.set_intent("order_status")
        interaction.set_trace_id("trace-2")
    assert "intent" not in analytics.one("ai_user_prompt_created")["properties"]
    p = analytics.one("ai_response_received")["properties"]
    assert p["intent"] == "order_status" and p["trace_id"] == "trace-2"


def test_identity_kwargs_on_ai_interaction_without_context(analytics):
    with ai_interaction(user_id="user_7", anonymous_id="anon_7", conversation_id="conv_7") as interaction:
        assert interaction.interaction_id == interaction.id
    for event in analytics.events:
        assert event["userId"] == "user_7" and event["anonymousId"] == "anon_7"
        assert event["properties"]["conversation_id"] == "conv_7"
        assert event["properties"]["interaction_id"] == interaction.id


def test_custom_interaction_id_and_minted_conversation_id(analytics):
    with ai_interaction(user_id="u", interaction_id="int_custom"):
        pass
    p = analytics.one("ai_response_received")["properties"]
    assert p["interaction_id"] == "int_custom"  # caller-supplied IDs are kept as given
    assert str(uuid.UUID(p["conversation_id"], version=4)) == p["conversation_id"]


def test_minted_ids_are_uuid4(analytics):
    with ai_interaction(user_id="u") as interaction:
        pass
    for value in (interaction.id, interaction.conversation_id):
        assert str(uuid.UUID(value, version=4)) == value


def test_no_anonymous_id_is_invented_when_user_id_is_set(analytics):
    with ai_interaction(user_id="u"):
        pass
    assert all(e.get("anonymousId") is None for e in analytics.events)


def test_nested_context_inherits_fields():
    with ai_context(user_id="u1", conversation_id="c1", feature="f1"):
        with ai_context(feature="f2"):
            ctx = current_context()
            assert ctx is not None
            assert (ctx.user_id, ctx.conversation_id, ctx.feature) == ("u1", "c1", "f2")
        assert current_context().feature == "f1"
    assert current_context() is None


def test_emit_llm_calls_is_off_by_default_and_opt_in(analytics, prices):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(
            provider="openai",
            model="gpt-4o-mini",
            input_tokens=10,
            output_tokens=5,
            response_id="chatcmpl-1",
            finish_reason="stop",
        )
    assert analytics.named("ai_llm_response_received") == []

    rudderstack.ai.configure(emit_llm_calls=True)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(
            provider="openai",
            model="gpt-4o-mini",
            input_tokens=10,
            output_tokens=5,
            response_id="chatcmpl-2",
            finish_reason="stop",
            agent_name="writer",
        )
        interaction.record_call(provider="openai", model="gpt-4o-mini", error_type="rate_limit")
    calls = analytics.named("ai_llm_response_received")
    assert len(calls) == 2
    first = calls[0]["properties"]
    assert first["interaction_id"] == interaction.id and first["response_id"] == "chatcmpl-2"
    assert first["total_tokens"] == 15 and first["agent_name"] == "writer" and "cost_usd" in first
    assert calls[1]["properties"]["error_type"] == "rate_limit"
    assert analytics.names()[-4:] == [
        "ai_user_prompt_created",
        "ai_llm_response_received",
        "ai_llm_response_received",
        "ai_response_received",
    ]


def test_exception_inside_interaction_sets_error_status_and_reraises(analytics):
    class RateLimitError(Exception):
        pass

    with pytest.raises(RateLimitError), ai_interaction(user_id="u"):
        raise RateLimitError("slow down")
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error" and p["error_type"] == "rate_limit"


def test_failed_call_then_successful_retry_is_success(analytics):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="gpt-4o", error_type="rate_limit")
        interaction.record_call(provider="openai", model="gpt-4o", input_tokens=10, output_tokens=5)
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "success" and p["llm_call_count"] == 2
    assert "error_type" not in p


def test_final_call_failing_after_a_successful_step_is_an_error(analytics):
    with ai_interaction(user_id="u") as interaction:  # app caught the error and showed an apology
        interaction.record_call(provider="openai", model="planner", input_tokens=10, output_tokens=5)
        interaction.record_call(provider="openai", model="writer", error_type="api_error")
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error" and p["error_type"] == "api_error"
    assert p["primary_model"] == "planner"


def test_final_call_timing_out_is_a_timeout(analytics):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="m", error_type="timeout")
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "timeout" and "total_cost_usd" not in p  # cost unknown: not $0


def test_cancelled_calls_are_never_priced(analytics):
    register_price("m", input_per_mtok=1, output_per_mtok=1)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="m", error_type="cancelled")
    p = analytics.one("ai_response_received")["properties"]
    assert "total_cost_usd" not in p and "cost_usd" not in p["usage_breakdown"][0]


def test_final_call_cancelled_is_cancelled(analytics):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="m", input_tokens=1, output_tokens=1)
        interaction.record_call(provider="openai", model="m", error_type="cancelled")
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "cancelled" and p["error_type"] == "cancelled"


async def test_cancelled_call_caught_inside_interaction_is_cancelled(analytics):
    async def call():
        await asyncio.sleep(10)

    with ai_interaction(user_id="u") as interaction:
        task = asyncio.ensure_future(call())
        await asyncio.sleep(0)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError as exc:
            interaction.record_call(provider="openai", model="m", error_type=error_type_for_exception(exc))
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "cancelled"


def test_failed_answer_reports_the_attempted_model(analytics):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="first", error_type="rate_limit")
        interaction.record_call(provider="anthropic", model="second", error_type="api_error")
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error"
    assert p["primary_model"] == "second" and p["primary_provider"] == "anthropic"  # the last attempt


def test_failed_last_call_after_a_success_keeps_the_successful_model(analytics):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="ok", input_tokens=1, output_tokens=1)
        interaction.record_call(provider="anthropic", model="failed", error_type="api_error")
    assert analytics.one("ai_response_received")["properties"]["primary_model"] == "ok"


def test_tool_calls_with_ids_are_counted_once_across_adapters(analytics):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_tool_call(tool_call_ids=["call_1", "call_2"])  # provider adapter
        interaction.record_tool_call(tool_call_ids=["call_1"])  # framework callback, same call
        interaction.record_tool_call(tool_call_ids=[None])  # no ID: always counted
        interaction.record_tool_call()
    assert analytics.one("ai_response_received")["properties"]["tool_call_count"] == 4


def test_set_primary_model_overrides_default(analytics):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="a", input_tokens=1, output_tokens=1)
        interaction.record_call(provider="openai", model="b", input_tokens=1, output_tokens=1)
        interaction.set_primary_model("a", "openai")
    assert analytics.one("ai_response_received")["properties"]["primary_model"] == "a"


def test_orphan_call_without_identity_is_system_triggered_and_conformant(analytics):
    interaction, ephemeral = resolve_interaction_for_call()
    assert ephemeral
    interaction.record_call(provider="openai", model="gpt-4o-mini", input_tokens=5, output_tokens=5)
    interaction.end()
    event = analytics.one("ai_response_received")
    assert event["properties"]["trigger"] == "system"
    assert event["anonymousId"] == "ai_system"


def test_orphan_call_with_identity_in_context_is_user_triggered(analytics):
    with ai_context(user_id="u"):
        interaction, ephemeral = resolve_interaction_for_call()
    interaction.end()
    assert ephemeral and analytics.one("ai_response_received")["properties"]["trigger"] == "user"


def test_dedupe_on_provider_response_id(analytics):
    with ai_interaction(user_id="u") as interaction:
        assert interaction.record_call(
            provider="openai", model="gpt-4o", input_tokens=1, output_tokens=1, response_id="chatcmpl-1"
        )
        assert not interaction.record_call(
            provider="openai", model="gpt-4o", input_tokens=1, output_tokens=1, response_id="chatcmpl-1"
        )
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1


def test_duplicate_report_adds_agent_name_to_the_first(analytics):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(
            provider="openai", model="m", input_tokens=1, output_tokens=1, response_id="r1"
        )
        interaction.record_call(
            provider="openai",
            model="m",
            input_tokens=1,
            output_tokens=1,
            response_id="r1",
            agent_name="planner",
        )
    (entry,) = analytics.one("ai_response_received")["properties"]["usage_breakdown"]
    assert entry["agent_name"] == "planner" and entry["call_count"] == 1


def test_end_is_idempotent_and_late_calls_are_ignored(analytics):
    interaction = start_interaction(user_id="u")
    assert interaction.end() is not None
    assert interaction.end(status="error") is None
    assert interaction.ended
    assert not interaction.record_call(provider="openai", model="m", input_tokens=1, output_tokens=1)
    assert len(analytics.named("ai_response_received")) == 1


def test_invalid_status_is_derived_from_the_calls_with_a_warning(analytics, caplog):
    """A typo in status must not lose the answer, nor turn a success into an error."""
    interaction = start_interaction(user_id="u")
    interaction.record_call(provider="openai", model="m", input_tokens=3, output_tokens=2)
    with caplog.at_level("WARNING", logger="rudderstack.ai"):
        props = interaction.end(status="failed", error_type="oops")  # type: ignore[arg-type]
    assert props is not None and props["response_status"] == "success" and "error_type" not in props
    assert analytics.one("ai_response_received")["properties"]["total_tokens"] == 5
    assert any("invalid status" in r.getMessage() for r in caplog.records if r.levelname == "WARNING")
    failing = start_interaction(user_id="u")
    failing.record_call(provider="openai", model="m", error_type="rate_limit")
    props = failing.end(status="bogus", error_type="oops")  # type: ignore[arg-type]
    assert props is not None and (props["response_status"], props["error_type"]) == ("error", "oops")


def test_system_trigger_skips_prompt(analytics):
    interaction = start_interaction(user_id="u", trigger="system")
    interaction.end()
    assert analytics.names() == ["ai_response_received"]


def test_extra_properties_and_response_text(analytics):
    interaction = start_interaction(user_id="u", capture_content=True)
    interaction.end(response_text="hello", extra_properties={"region": "eu"}, trace_id="t-9")
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_text"] == "hello" and p["region"] == "eu" and p["trace_id"] == "t-9"


def test_bound_sync_stream_ends_when_stream_finishes_not_when_block_exits(analytics):
    def generate():
        current_interaction().record_call(
            provider="openai", model="gpt-4o-mini", input_tokens=50, output_tokens=20
        )
        yield "hello "
        yield "world"

    with ai_interaction(user_id="u") as interaction:
        stream = interaction.bind(generate())
    assert analytics.named("ai_response_received") == []  # handler returned, stream not consumed
    assert current_interaction() is None
    assert "".join(stream) == "hello world"
    p = analytics.one("ai_response_received")["properties"]
    assert p["total_output_tokens"] == 20 and p["response_status"] == "success"


def test_bound_stream_closed_early_is_cancelled(analytics):
    def generate():
        yield "a"
        yield "b"

    interaction = start_interaction(user_id="u")
    stream = interaction.bind(generate())
    next(stream)
    stream.close()
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "cancelled"


def test_closing_a_bound_stream_closes_its_source(analytics):
    closed = []

    def generate():
        try:
            yield "a"
            yield "b"
        finally:
            closed.append(True)

    stream = start_interaction(user_id="u").bind(generate())
    next(stream)
    stream.close()
    assert closed == [True]


async def test_closing_a_bound_async_stream_closes_its_source(analytics):
    closed = []

    async def generate():
        try:
            yield "a"
            yield "b"
        finally:
            closed.append(True)

    stream = start_interaction(user_id="u").bind(generate())
    await anext(stream)
    await stream.aclose()
    assert closed == [True]


def test_bound_stream_error_is_reraised_with_status(analytics):
    def generate():
        yield "a"
        raise TimeoutError("upstream")

    interaction = start_interaction(user_id="u")
    with pytest.raises(TimeoutError):
        list(interaction.bind(generate()))
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "timeout"


async def test_bound_async_stream(analytics):
    async def generate():
        current_interaction().record_call(
            provider="anthropic", model="claude-haiku-4-5", input_tokens=10, output_tokens=3
        )
        yield "x"
        await asyncio.sleep(0)
        yield "y"

    interaction = start_interaction(user_id="u")
    chunks = [c async for c in interaction.bind(generate())]
    assert chunks == ["x", "y"]
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1


async def test_bound_async_stream_closed_early_and_failing(analytics):
    async def generate():
        yield "x"
        raise ConnectionError("reset")

    stream = start_interaction(user_id="u").bind(generate())
    assert await anext(stream) == "x"
    await stream.aclose()
    with pytest.raises(ConnectionError):
        async for _ in start_interaction(user_id="u").bind(generate()):
            pass
    statuses = [e["properties"]["response_status"] for e in analytics.named("ai_response_received")]
    errors = [e["properties"].get("error_type") for e in analytics.named("ai_response_received")]
    assert statuses == ["cancelled", "error"] and errors[1] == "connection_error"


async def test_concurrent_async_interactions_do_not_mix(analytics):
    async def handle(user):
        with ai_interaction(user_id=user) as interaction:
            await asyncio.sleep(0)
            current_interaction().record_call(provider="openai", model="m", input_tokens=1, output_tokens=1)
            await asyncio.sleep(0)
        return interaction.id

    ids = await asyncio.gather(*(handle(f"u{i}") for i in range(5)))
    events = analytics.named("ai_response_received")
    assert sorted(e["properties"]["interaction_id"] for e in events) == sorted(ids)
    assert all(e["properties"]["llm_call_count"] == 1 for e in events)


def test_track_action_server_side(analytics):
    with ai_context(user_id="user_42", conversation_id="conv_1"):
        track_action(
            "feedback_given",
            interaction_id="int_1",
            action_details={
                "feedback_type": "thumbs",
                "feedback_value": False,
                "feedback_text": "wrong answer",
            },
        )
    event = analytics.one("ai_user_action")
    assert event["userId"] == "user_42"
    assert event["properties"]["action_type"] == "feedback_given"
    assert event["properties"]["action_details"] == {"feedback_type": "thumbs", "feedback_value": False}


def test_track_action_keeps_feedback_text_with_capture_on(analytics):
    rudderstack.ai.configure(capture_content=True)
    track_action(
        "feedback_given",
        interaction_id="i",
        conversation_id="c",
        user_id="u",
        action_details={"feedback_text": "great"},
    )
    assert analytics.one("ai_user_action")["properties"]["action_details"] == {"feedback_text": "great"}


def test_track_action_omits_action_details_left_empty(analytics):
    track_action(
        "feedback_given", interaction_id="i", conversation_id="c", action_details={"feedback_text": "meh"}
    )
    assert "action_details" not in analytics.one("ai_user_action")["properties"]


def test_track_action_without_conversation_id_is_dropped_not_raised(analytics, caplog):
    track_action("copied_response", interaction_id="int_1", user_id="u")
    assert analytics.events == []
    assert "conversation_id" in caplog.text


def test_track_action_non_standard_type_warns_but_sends(local_analytics, caplog):
    track_action("bookmarked", interaction_id="i", conversation_id="c", analytics=local_analytics.client)
    assert "non-standard action_type" in caplog.text
    assert local_analytics.names() == ["ai_user_action"]
    local_analytics.server.reset()  # not a spec value: keep it out of the conformance check


def test_feedback_retraction_is_a_standard_action(analytics, caplog):
    details = {"feedback_type": "thumbs", "feedback_value": True}
    track_action(
        "feedback_retracted", interaction_id="i", conversation_id="c", user_id="u", action_details=details
    )
    assert "non-standard" not in caplog.text
    assert analytics.one("ai_user_action")["properties"] == {
        "conversation_id": "c",
        "interaction_id": "i",
        "action_type": "feedback_retracted",
        "action_details": details,
    }


def test_content_capture_is_opt_in(analytics):
    with ai_interaction(user_id="u", prompt_text="secret prompt") as interaction:
        interaction.record_call(provider="openai", model="gpt-4o", input_tokens=1, output_tokens=1)
    assert "prompt_text" not in analytics.one("ai_user_prompt_created")["properties"]

    rudderstack.ai.configure(capture_content=True)
    with ai_interaction(user_id="u", prompt_text="hello"):
        pass
    assert analytics.named("ai_user_prompt_created")[-1]["properties"]["prompt_text"] == "hello"


# ---------------------------------------------------------------- analytics resolution


def test_resolution_order_explicit_then_context_then_adapter_then_global(analytics, make_client):
    explicit, ctx_client, adapter = make_client(), make_client(), make_client()

    with ai_context(user_id="u", analytics=ctx_client.client), ai_interaction(analytics=explicit.client):
        resolve_interaction_for_call(analytics=adapter.client)
    assert explicit.names() == ["ai_user_prompt_created", "ai_response_received"]

    with ai_context(user_id="u", analytics=ctx_client.client), ai_interaction():
        resolve_interaction_for_call(analytics=adapter.client)
    assert len(ctx_client.events) == 2

    with ai_interaction(user_id="u"):
        resolve_interaction_for_call(analytics=adapter.client)
    assert len(adapter.events) == 2

    with ai_interaction(user_id="u") as interaction:
        pass
    assert analytics.one("ai_response_received")["properties"]["interaction_id"] == interaction.id


def test_held_prompt_keeps_its_creation_time(analytics):
    with ai_interaction(user_id="u") as interaction:
        time.sleep(0.2)
        interaction.record_call(provider="openai", model="m", input_tokens=1, output_tokens=1)
    prompt = datetime.fromisoformat(analytics.one("ai_user_prompt_created")["timestamp"])
    response = datetime.fromisoformat(analytics.one("ai_response_received")["timestamp"])
    assert (response - prompt).total_seconds() >= 0.15


def test_prompt_waits_for_adapter_client_then_flushes_first(local_analytics):
    with ai_interaction(user_id="u", intent="refund_request") as interaction:
        assert local_analytics.events == []  # no client known yet: prompt is held
        resolve_interaction_for_call(analytics=local_analytics.client)
        assert local_analytics.names() == ["ai_user_prompt_created"]
        interaction.record_call(provider="openai", model="m", input_tokens=1, output_tokens=1)
    assert local_analytics.names() == ["ai_user_prompt_created", "ai_response_received"]
    for event in local_analytics.events:
        assert_conforms(event)


def test_no_client_anywhere_warns_once(local_analytics, caplog):
    with caplog.at_level("WARNING", logger="rudderstack.ai"):
        for _ in range(2):
            with ai_interaction(user_id="u") as interaction:
                interaction.record_call(provider="openai", model="m", input_tokens=1, output_tokens=1)
    assert local_analytics.server.events == []
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1 and "no RudderStack client" in warnings[0].getMessage()


def test_tracking_errors_never_reach_the_caller_and_warn_once(local_analytics, caplog):
    secret = "rk_live_SECRET_SHOULD_NOT_APPEAR"

    class Broken:
        def track(self, *args, **kwargs):
            raise AssertionError(f"Authorization: Basic {secret}")

    with caplog.at_level("WARNING", logger="rudderstack.ai"):
        with ai_interaction(user_id="u", analytics=Broken()) as interaction:
            interaction.record_call(provider="openai", model="m", input_tokens=1, output_tokens=1)
        track_action("shared", interaction_id=interaction.id, conversation_id="c", analytics=Broken())
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1 and "AssertionError" in warnings[0].getMessage()
    assert secret not in caplog.text and "Authorization" not in caplog.text


def test_flush_errors_are_reported_never_raised_or_logged_verbatim(caplog):
    secret = "rk_live_SECRET_SHOULD_NOT_APPEAR"

    class Broken:
        def track(self, *args, **kwargs):
            pass

        def flush(self):
            raise RuntimeError(f"Authorization: Basic {secret}")

    rudderstack.ai.configure(analytics=Broken())
    with caplog.at_level("DEBUG", logger="rudderstack.ai"):
        assert rudderstack.ai.flush() is False  # reported as flush_failed, never raised
    assert "flush failed (RuntimeError) [flush_failed]" in caplog.text
    assert secret not in caplog.text and "Authorization" not in caplog.text


def test_write_key_setup_mode_does_not_exist():
    with pytest.raises(TypeError):
        rudderstack.ai.configure(write_key="wk", data_plane_url="https://dp.example.com")  # type: ignore[call-arg]


def test_module_level_rudderstack_analytics_works_as_client(server):
    import rudderstack.analytics as rudder_analytics

    rudder_analytics.write_key = "module-wk"
    rudder_analytics.dataPlaneUrl = server.url
    rudder_analytics.sync_mode = True
    rudder_analytics.default_client = None
    try:
        rudderstack.ai.configure(analytics=rudder_analytics)
        with ai_interaction(user_id="u", conversation_id="c"):
            pass
    finally:
        rudderstack.ai.configure(analytics=None)
        rudder_analytics.default_client = None
    events = [e for e in server.events if e["_write_key"] == "module-wk"]
    assert [e["event"] for e in events] == ["ai_user_prompt_created", "ai_response_received"]


# ---------------------------------------------------------------- adoption tagging


def test_every_event_carries_wrapper_library(analytics):
    with ai_interaction(user_id="u", conversation_id="c") as interaction:
        pass
    track_action("shared", interaction_id=interaction.id, conversation_id="c", user_id="u")
    assert analytics.integrations() == ["manual"] * 3
    context = analytics.events[0]["context"]
    assert context["wrapperLibrary"] == {
        "name": "rudderstack-ai",
        "version": __version__,
        "integration": "manual",
        "specVersion": "0.4.0",
    }
    assert all("spec_version" not in e["properties"] for e in analytics.events)
    assert context["library"]["name"] == "analytics-python"  # the core SDK's tag is untouched


def test_existing_wrapper_library_is_nested(analytics):
    outer = {"name": "acme-copilot-kit", "version": "2.0.0"}
    with ai_context(
        user_id="u", conversation_id="c", context={"wrapperLibrary": outer, "app": {"build": "7"}}
    ):
        track_action("shared", interaction_id="int_1")
        with ai_interaction():
            pass
    for event in analytics.events:
        assert event["context"]["wrapperLibrary"]["wrapperLibrary"] == outer  # outer level kept as is
        assert event["context"]["wrapperLibrary"]["name"] == "rudderstack-ai"
        assert event["context"]["wrapperLibrary"]["specVersion"] == "0.4.0"  # on our level only
        assert event["context"]["app"] == {"build": "7"}


def test_context_parameter_on_interaction_and_action(analytics):
    outer = {"name": "acme-copilot-kit", "version": "2.0.0"}
    with ai_context(user_id="u", conversation_id="c", context={"app": {"build": "7"}}):
        with ai_interaction(context={"wrapperLibrary": outer, "locale": "fr"}):
            pass
        track_action(
            "shared", interaction_id="i", context={"wrapperLibrary": outer, "page": {"path": "/chat"}}
        )
    for event in analytics.events:
        context = event["context"]
        assert "app" not in context  # a call-level context replaces the ai_context one (as in Node.js)
        assert context["wrapperLibrary"]["name"] == "rudderstack-ai"
        assert context["wrapperLibrary"]["wrapperLibrary"] == outer
    prompt, response, action = analytics.events
    assert prompt["context"]["locale"] == response["context"]["locale"] == "fr"
    assert action["context"]["page"] == {"path": "/chat"}


def test_wrapper_context_does_not_mutate_input():
    base = {"wrapperLibrary": {"name": "outer"}}
    out = wrapper_context("openai", base)
    assert base == {"wrapperLibrary": {"name": "outer"}}
    assert out["wrapperLibrary"]["integration"] == "openai"


def test_integration_is_the_first_adapter_to_record(analytics):
    rudderstack.ai.configure(emit_llm_calls=True)
    with ai_interaction(user_id="u") as interaction:
        resolve_interaction_for_call(integration="langchain")
        resolve_interaction_for_call(integration="openai")
        interaction.record_call(provider="openai", model="m", input_tokens=1, output_tokens=1)
    assert analytics.integrations() == ["langchain"] * 3  # prompt was held until the first call


def test_prompt_held_until_first_call_even_with_explicit_client(local_analytics):
    with ai_interaction(user_id="u", analytics=local_analytics.client) as interaction:
        assert local_analytics.events == []  # held, as in Node.js
        resolve_interaction_for_call(integration="openai")
        assert local_analytics.names() == ["ai_user_prompt_created"]
        interaction.record_call(provider="openai", model="m", input_tokens=1, output_tokens=1)
    assert local_analytics.integrations() == ["openai", "openai"]


def test_prompt_held_with_context_client_and_manual_record_call(local_analytics):
    with (
        ai_context(user_id="u", analytics=local_analytics.client),
        ai_interaction(intent="refund_request") as i,
    ):
        assert local_analytics.events == []
        i.record_call(provider="openai", model="m", input_tokens=1, output_tokens=1)
        assert local_analytics.names() == ["ai_user_prompt_created"]
    assert local_analytics.events[0]["properties"]["intent"] == "refund_request"


# ---------------------------------------------------------------- error mapping (same rules as Node.js)


def _real_errors() -> list[Any]:
    """The provider SDKs' own exception classes, built as they build them from an HTTP exchange."""
    import anthropic
    import httpx
    import openai

    cases: list[Any] = []
    for sdk in (openai, anthropic):
        request = httpx.Request("POST", "https://api.example.com/v1/x")

        def status(cls: Any, code: int, sdk: Any = sdk, request: Any = request) -> Any:
            return cls("failed", response=httpx.Response(code, request=request), body=None)

        name = sdk.__name__
        cases += [
            pytest.param(status(sdk.RateLimitError, 429), "rate_limit", "error", id=f"{name}-429"),
            pytest.param(status(sdk.AuthenticationError, 401), "auth_error", "error", id=f"{name}-401"),
            pytest.param(status(sdk.PermissionDeniedError, 403), "auth_error", "error", id=f"{name}-403"),
            pytest.param(status(sdk.BadRequestError, 400), "invalid_request", "error", id=f"{name}-400"),
            pytest.param(
                status(sdk.UnprocessableEntityError, 422), "invalid_request", "error", id=f"{name}-422"
            ),
            pytest.param(status(sdk.InternalServerError, 500), "api_error", "error", id=f"{name}-500"),
            pytest.param(status(sdk.APIStatusError, 504), "timeout", "timeout", id=f"{name}-504"),
            pytest.param(sdk.APITimeoutError(request=request), "timeout", "timeout", id=f"{name}-timeout"),
            pytest.param(
                sdk.APIConnectionError(request=request), "connection_error", "error", id=f"{name}-connection"
            ),
        ]
    return cases


@pytest.mark.parametrize(
    ("exc", "kind", "status"),
    [
        *_real_errors(),
        pytest.param(TimeoutError(), "timeout", "timeout", id="TimeoutError"),
        pytest.param(asyncio.CancelledError(), "cancelled", "cancelled", id="CancelledError"),
        pytest.param(KeyboardInterrupt(), "cancelled", "cancelled", id="KeyboardInterrupt"),
        pytest.param(ValueError(), "api_error", "error", id="ValueError"),
    ],
)
def test_error_mapping(exc, kind, status):
    assert error_type_for_exception(exc) == kind
    assert status_for_exception(exc) == status


# ---------------------------------------------------------------- parity with @rudderstack/ai


def test_extra_properties_never_override_sdk_owned_names(analytics):
    interaction = start_interaction(user_id="u", capture_content=False)
    interaction.record_call(provider="openai", model="m", input_tokens=1, output_tokens=1)
    interaction.end(
        response_text="secret",
        extra_properties={
            "response_status": "bogus",
            "response_text": "x",
            "prompt_text": "y",
            "region": "eu",
        },
    )
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "success" and p["region"] == "eu"
    assert "response_text" not in p and "prompt_text" not in p


@pytest.mark.parametrize("status_code", [408, 504])
def test_gateway_timeouts_map_to_timeout(status_code):
    import httpx
    import openai

    request = httpx.Request("POST", "https://api.openai.com/v1/x")
    exc = openai.APIStatusError("gateway", response=httpx.Response(status_code, request=request), body=None)
    assert error_type_for_exception(exc) == "timeout"
    assert status_for_exception(exc) == "timeout"


def test_response_ids_are_deduplicated_per_provider(analytics):
    with ai_interaction(user_id="u") as interaction:
        assert interaction.record_call(
            provider="openai", model="m", input_tokens=1, output_tokens=1, response_id="r1"
        )
        assert interaction.record_call(
            provider="anthropic", model="m", input_tokens=1, output_tokens=1, response_id="r1"
        )
        assert not interaction.record_call(
            provider="openai", model="m", input_tokens=1, output_tokens=1, response_id="r1"
        )
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 2


def test_a_later_successful_call_replaces_an_explicit_primary_model(analytics):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="a", input_tokens=1, output_tokens=1)
        interaction.set_primary_model("explicit", "acme")
        interaction.record_call(provider="openai", model="b", input_tokens=1, output_tokens=1)
    p = analytics.one("ai_response_received")["properties"]
    assert p["primary_model"] == "b" and p["primary_provider"] == "openai"


def test_explicitly_cancelled_answer_has_error_type(analytics):
    start_interaction(user_id="u").end(status="cancelled")
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "cancelled" and p["error_type"] == "cancelled"


def test_feedback_text_follows_the_active_interaction_capture_setting(analytics):
    with ai_interaction(user_id="u", conversation_id="c", capture_content=True) as interaction:
        track_action(
            "feedback_given",
            interaction_id=interaction.id,
            conversation_id="c",
            user_id="u",
            action_details={"feedback_text": "great"},
        )
    assert analytics.one("ai_user_action")["properties"]["action_details"] == {"feedback_text": "great"}


def test_wrong_typed_feedback_fields_are_dropped(analytics, caplog):
    rudderstack.ai.configure(capture_content=True)
    track_action(
        "feedback_given",
        interaction_id="i",
        conversation_id="c",
        user_id="u",
        action_details={"feedback_type": 1, "feedback_text": ["x"], "feedback_value": 5},
    )
    assert analytics.one("ai_user_action")["properties"]["action_details"] == {"feedback_value": 5}
    assert "must be a string" in caplog.text


def test_invalid_framework_cost_falls_back_to_registered_price(analytics):
    register_price("m", input_per_mtok=1_000_000, output_per_mtok=0)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="m", input_tokens=1, output_tokens=0, cost_usd=-1.0)
        interaction.record_call(
            provider="openai", model="m", input_tokens=1, output_tokens=0, cost_usd=float("nan")
        )
    assert analytics.one("ai_response_received")["properties"]["total_cost_usd"] == 2.0


def test_bad_counts_are_ignored(analytics):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(
            provider="openai",
            model="m",
            input_tokens=float("nan"),
            output_tokens=-5,
            call_count=0,
            response_id="",
        )
        interaction.record_tool_call(-3)
        interaction.record_tool_call(tool_call_ids=[""])
    p = analytics.one("ai_response_received")["properties"]
    assert p["total_tokens"] == 0 and p["llm_call_count"] == 1 and p["tool_call_count"] == 1


def test_interaction_context_replaces_the_ai_context_one(analytics):
    with ai_context(user_id="u", conversation_id="c", context={"app": {"build": "7"}}):
        with ai_interaction(context={"page": {"path": "/chat"}}):
            pass
    for event in analytics.events:
        assert "app" not in event["context"] and event["context"]["page"] == {"path": "/chat"}


async def test_ai_interaction_works_with_async_with(analytics):
    async with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="m", input_tokens=1, output_tokens=1)
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1


def test_propagate_carries_the_interaction_into_executor_threads(analytics):
    from concurrent.futures import ThreadPoolExecutor

    def call(n: int) -> None:
        rudderstack.ai.current_interaction().record_call(  # type: ignore[union-attr]
            provider="openai", model="m", input_tokens=n, output_tokens=0
        )

    with ai_interaction(user_id="u"), ThreadPoolExecutor(2) as pool:
        list(pool.map(rudderstack.ai.propagate(call), [1, 2]))
    assert analytics.one("ai_response_received")["properties"]["total_input_tokens"] == 3


def test_empty_agent_name_and_finish_reason_are_absent(analytics):
    rudderstack.ai.configure(emit_llm_calls=True)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="m", agent_name="", finish_reason="")
        interaction.record_call(provider="openai", model="m")
    call = analytics.named("ai_llm_response_received")[0]["properties"]
    assert "agent_name" not in call and "finish_reason" not in call
    response = analytics.one("ai_response_received")["properties"]
    assert len(response["usage_breakdown"]) == 1 and "finish_reason" not in response


def test_public_helpers():
    from rudderstack.ai import (
        LIBRARY_NAME,
        SYSTEM_ANONYMOUS_ID,
        error_type_for_exception,
        estimate_cost,
        register_prices,
        status_for_exception,
    )

    assert (LIBRARY_NAME, SYSTEM_ANONYMOUS_ID) == ("rudderstack-ai", "ai_system")
    assert error_type_for_exception(TimeoutError()) == "timeout"
    assert status_for_exception(TimeoutError()) == "timeout"
    register_prices({"m": {"input_per_mtok": 1, "output_per_mtok": 1}})
    assert estimate_cost("openai", "m", 1_000_000, 0) == 1.0
    rudderstack.ai.clear_prices()


# ------------------------------------------------------------------ one call from a wrapper and a span

MS = 1_000_000


def span_call(interaction, start_ms, end_ms, **fields):
    base = {"provider": "openai", "model": "gpt-4o-2024-08-06", "input_tokens": 10, "output_tokens": 5}
    return interaction.record_span_call(started_ns=start_ms * MS, ended_ns=end_ms * MS, **{**base, **fields})


def adapter_call(interaction, start_ms, end_ms, **fields):
    base = {"provider": "openai", "model": "gpt-4o", "input_tokens": 100, "output_tokens": 50}
    return interaction._record(started_ns=start_ms * MS, ended_ns=end_ms * MS, **{**base, **fields})


def test_twins_need_compatible_models(analytics):
    with ai_interaction(user_id="u") as interaction:
        adapter_call(interaction, 1000, 2000)
        assert span_call(interaction, 1000, 2000)  # gpt-4o-2024-08-06 extends gpt-4o: the same call
        adapter_call(interaction, 3000, 4000, model="gpt-4o")
        assert span_call(interaction, 3000, 4000, model="o3")  # another model: another call
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 3


def test_twins_match_with_one_millisecond_slack(analytics):
    with ai_interaction(user_id="u") as interaction:
        adapter_call(interaction, 1000, 2000)
        assert span_call(interaction, 2001, 2500)  # starts 1 ms after the adapter's call ended
        adapter_call(interaction, 5000, 6000)
        assert span_call(interaction, 6002, 6500)


def test_the_closest_window_wins(analytics):
    with ai_interaction(user_id="u") as interaction:
        adapter_call(interaction, 1000, 5000, input_tokens=1)
        adapter_call(interaction, 2000, 4000, input_tokens=2)
        span_call(interaction, 2000, 4000)  # overlaps both; the second is the same window
        span_call(interaction, 1000, 5000)
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 2 and p["total_input_tokens"] == 3


def test_the_kept_record_takes_the_adapters_usage_and_fills_gaps(analytics):
    with ai_interaction(user_id="u") as interaction:
        span_call(interaction, 1000, 2000, response_id=None, finish_reason=None)
        adapter_call(interaction, 1000, 2000, response_id="chatcmpl-1", finish_reason="stop", agent_name="a")
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["total_input_tokens"], p["total_output_tokens"]) == (1, 100, 50)
    assert p["finish_reason"] == "stop"
    assert p["usage_breakdown"][0]["agent_name"] == "a"


def test_an_unknown_usage_takes_the_twins(analytics):
    with ai_interaction(user_id="u") as interaction:
        adapter_call(interaction, 1000, 2000, input_tokens=0, output_tokens=0, usage_known=False)
        span_call(interaction, 1000, 2000)
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["total_input_tokens"]) == (1, 10)


def test_a_model_call_after_its_interaction_ended_gets_its_own_chained_answer(analytics, caplog):
    """I-8: e.g. a streaming response body still calling the model after end(); warned once per process."""
    rudderstack.ai._core._late_call_warned = False
    with caplog.at_level("WARNING", logger="rudderstack.ai"):
        with ai_interaction(user_id="u") as interaction:
            interaction.end()
            for _ in range(2):
                late, ephemeral = resolve_interaction_for_call()
                assert ephemeral and late is not interaction
                late.record_call(provider="openai", model="m", input_tokens=1, output_tokens=1)
                late.end()
    _, *later = analytics.named("ai_response_received")
    assert len(later) == 2
    assert all(e["properties"]["parent_interaction_id"] == interaction.id for e in later)
    assert all(e["properties"]["llm_call_count"] == 1 for e in later)
    warnings = [r for r in caplog.records if "after its ai_interaction ended" in r.getMessage()]
    assert len(warnings) == 1 and warnings[0].levelname == "WARNING"


def test_record_call_takes_an_end_time_output_text_and_integration(analytics):
    seen: list[rudderstack.ai.Turn] = []
    rudderstack.ai.configure(classifier={"classify": lambda turn: seen.append(turn) or {"intent": "x"}})
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(
            provider="acme",
            model="m",
            started_ns=1_000,
            ended_ns=2_000,
            output_text="the answer",
            integration="acme-sdk",
        )
    rudderstack.ai.flush(5)
    assert seen[0].answer == "the answer"
    event = analytics.one("ai_response_received")
    assert event["context"]["wrapperLibrary"]["integration"] == "acme-sdk"
    assert interaction._calls[0].ended_ns == 2_000


def test_an_unspecific_error_follows_its_cause():
    from rudderstack.ai import error_type_for_exception

    outer = RuntimeError("tool loop failed")
    outer.__cause__ = TimeoutError("read timed out")
    assert error_type_for_exception(outer) == "timeout"
    assert error_type_for_exception(RuntimeError("plain")) == "api_error"


def test_an_unspecific_error_follows_a_retry_wrapper_or_the_error_it_handled():
    """Retry wrappers raise their own error: follow it to the provider's (parity with Node's lastError)."""
    import tenacity

    from rudderstack.ai import error_type_for_exception

    limited = Exception("rate limited")
    limited.status_code = 429  # type: ignore[attr-defined]
    attempt = tenacity.Future(3)
    attempt.set_exception(limited)
    assert error_type_for_exception(tenacity.RetryError(attempt)) == "rate_limit"

    class GaveUp(Exception):
        pass

    def give_up(suppress: bool) -> BaseException:
        try:
            try:
                raise TimeoutError("read timed out")
            except TimeoutError:
                if suppress:
                    raise GaveUp("retries exhausted") from None
                raise GaveUp("retries exhausted")  # noqa: B904 - an implicit __context__ is the case under test
        except GaveUp as exc:
            return exc

    assert error_type_for_exception(give_up(suppress=False)) == "timeout"
    assert error_type_for_exception(give_up(suppress=True)) == "api_error"


@pytest.mark.parametrize(
    ("name", "kind"),
    [("LengthFinishReasonError", "length"), ("ContentFilterFinishReasonError", "content_filter")],
)
def test_parse_helper_finish_errors_name_the_reason(name, kind):
    from rudderstack.ai import error_type_for_exception

    assert error_type_for_exception(type(name, (Exception,), {})()) == kind


@pytest.mark.parametrize("value", ["1", "0", ""])  # any non-empty value turns it on
def test_rudderstack_ai_debug_logs_every_drop_at_debug_level(value):
    script = (
        "from rudderstack.ai import ai_interaction\n"
        "for _ in range(2):\n"
        "    with ai_interaction(user_id='u'):\n"
        "        pass\n"
    )
    env = {**os.environ, "RUDDERSTACK_AI_DEBUG": value}
    result = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True
    )
    debug = "[rudderstack-ai] DEBUG rudderstack.ai: no RudderStack client"
    assert (debug in result.stderr) is bool(value)
    assert "no RudderStack client" in result.stderr  # the first drop warns either way


def test_rudderstack_ai_debug_is_read_on_every_log_call_and_logs_errors_by_type(monkeypatch, caplog):
    import logging

    logger = logging.getLogger("rudderstack.ai")
    caplog.handler.setLevel(logging.DEBUG)  # the logger keeps its default (WARNING) level
    logger.debug("hidden")
    monkeypatch.setenv("RUDDERSTACK_AI_DEBUG", "1")
    try:
        raise RuntimeError("secret payload")
    except RuntimeError:
        logger.debug("rudderstack.ai: tracking error (ignored)", exc_info=True)
    messages = [r.getMessage() for r in caplog.records]
    assert messages == ["rudderstack.ai: tracking error (ignored) (RuntimeError)"]
    assert "secret payload" not in caplog.text


# ---------------------------------------------------------------- app_error


def _app_errors() -> list[Any]:
    import anthropic
    import httpx
    import openai
    from botocore.exceptions import ClientError
    from google.genai import errors as genai_errors

    request = httpx.Request("POST", "https://api.example.com/v1/x")
    recorded = RuntimeError("stream decode failed")
    mark_recorded(recorded)  # a wrapped call failed with it: its error_type stands
    coded = Exception("quota")
    coded.code = "insufficient_quota"  # type: ignore[attr-defined]
    named = Exception("server")
    named.code = "server_error"  # type: ignore[attr-defined]
    wrapped_cause = ValueError("handled")
    wrapped_cause.__cause__ = openai.APIError("stream error", request=request, body=None)
    return [
        pytest.param(ValueError("app bug"), "app_error", id="ValueError"),
        pytest.param(RuntimeError("app bug"), "app_error", id="RuntimeError"),
        pytest.param(TimeoutError(), "timeout", id="TimeoutError"),
        pytest.param(asyncio.CancelledError(), "cancelled", id="CancelledError"),
        pytest.param(
            openai.InternalServerError("x", response=httpx.Response(500, request=request), body=None),
            "api_error",
            id="openai-500",
        ),
        pytest.param(openai.APIError("x", request=request, body=None), "api_error", id="openai-APIError"),
        pytest.param(
            anthropic.APIError("x", request=request, body=None), "api_error", id="anthropic-APIError"
        ),
        pytest.param(
            ClientError({"Error": {"Code": "ServiceFailure"}}, "Converse"), "api_error", id="botocore"
        ),
        pytest.param(genai_errors.APIError(500, {}), "api_error", id="google-genai"),
        pytest.param(wrapped_cause, "api_error", id="provider-error-as-cause"),
        pytest.param(named, "app_error", id="unknown-code-without-provider-evidence"),
        pytest.param(coded, "rate_limit", id="rate-limit-code"),
        pytest.param(recorded, "api_error", id="recorded-call-error"),
    ]


@pytest.mark.parametrize(("exc", "kind"), _app_errors())
def test_an_exception_ending_an_interaction_is_app_error_unless_a_provider_or_call_is_behind_it(
    analytics, exc, kind
):
    with pytest.raises(type(exc)), ai_interaction(user_id="u"):
        raise exc
    p = analytics.one("ai_response_received")["properties"]
    assert p["error_type"] == kind
    assert error_type_for_exception(exc) == ("api_error" if kind == "app_error" else kind)  # unchanged


def test_an_app_error_after_a_successful_model_call_is_app_error(analytics):
    def review(interaction):
        interaction.record_call(provider="openai", model="m", input_tokens=1, output_tokens=1)
        raise ValueError("context review failed")

    with pytest.raises(ValueError, match="context review"), ai_interaction(user_id="u") as interaction:
        review(interaction)
    p = analytics.one("ai_response_received")["properties"]
    assert (p["response_status"], p["error_type"], p["llm_call_count"]) == ("error", "app_error", 1)


def test_a_wrapped_calls_rate_limit_propagating_stays_rate_limit(analytics, server):
    import openai

    from rudderstack.ai.openai import wrap_openai

    client = wrap_openai(openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0))
    with pytest.raises(openai.RateLimitError), ai_interaction(user_id="u"):
        client.chat.completions.create(model="mock-rate-limited", messages=[])
    assert analytics.one("ai_response_received")["properties"]["error_type"] == "rate_limit"


def test_an_unwrapped_provider_500_stays_api_error(analytics, server):
    import openai

    client = openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0)
    with pytest.raises(openai.InternalServerError), ai_interaction(user_id="u"):
        client.chat.completions.create(model="mock-overloaded", messages=[])
    assert analytics.one("ai_response_received")["properties"]["error_type"] == "api_error"


def test_an_explicit_error_type_is_used_as_given(analytics):
    interaction = start_interaction(user_id="u")
    interaction.end(status="error", error_type="api_error")
    assert analytics.one("ai_response_received")["properties"]["error_type"] == "api_error"


def test_a_task_and_a_bound_stream_failing_in_app_code_are_app_error(analytics):
    with pytest.raises(ValueError, match="job failed"), ai_task("job"):
        raise ValueError("job failed")

    def answer():
        yield "partial"
        raise ValueError("render failed")

    interaction = start_interaction(user_id="u")
    with pytest.raises(ValueError, match="render failed"):
        list(interaction.bind(answer()))
    assert [e["properties"]["error_type"] for e in analytics.named("ai_response_received")] == [
        "app_error",
        "app_error",
    ]


@pytest.mark.parametrize("attribute", ["status_code", "status"])
def test_a_status_on_the_errors_response_is_a_provider_signal(analytics, attribute):
    class Response:
        pass

    class HTTPStatusError(Exception):
        pass

    response = Response()
    setattr(response, attribute, 503)
    error = HTTPStatusError("Server error '503 Service Unavailable'")
    error.response = response  # type: ignore[attr-defined]
    with pytest.raises(HTTPStatusError), ai_interaction(user_id="u"):
        raise error
    assert analytics.one("ai_response_received")["properties"]["error_type"] == "api_error"


def test_an_httpx_raise_for_status_error_is_api_error(analytics):
    import httpx

    request = httpx.Request("GET", "https://api.example.com/v1/x")
    response = httpx.Response(502, request=request)
    with pytest.raises(httpx.HTTPStatusError), ai_interaction(user_id="u"):
        response.raise_for_status()
    assert analytics.one("ai_response_received")["properties"]["error_type"] == "api_error"


def _group_member_errors() -> list[Any]:
    import httpx
    import openai

    recorded = RuntimeError("model call failed")
    mark_recorded(recorded)
    provider = openai.APIError("x", request=httpx.Request("POST", "https://api.example.com"), body=None)
    rate_limited = openai.RateLimitError(
        "slow down",
        response=httpx.Response(429, request=httpx.Request("POST", "https://api.example.com")),
        body=None,
    )
    mark_recorded(rate_limited)
    return [
        pytest.param(recorded, "api_error", id="recorded"),
        pytest.param(rate_limited, "rate_limit", id="recorded-429"),
        pytest.param(provider, "api_error", id="provider"),
        pytest.param(ValueError("app bug"), "app_error", id="app"),
    ]


@pytest.mark.parametrize(("error", "kind"), _group_member_errors())
async def test_an_error_out_of_a_task_group_keeps_its_members_provenance(analytics, error, kind):
    async def fail() -> None:
        raise error

    async def run() -> None:
        async with asyncio.TaskGroup() as group:
            group.create_task(fail())

    with pytest.raises(ExceptionGroup):
        async with ai_interaction(user_id="u"):
            await run()
    assert analytics.one("ai_response_received")["properties"]["error_type"] == kind


def test_a_self_nested_exception_group_is_walked_once():
    from rudderstack.ai._core import answer_error_type_for_exception

    inner = ValueError("app bug")
    group = ExceptionGroup("outer", [inner])
    inner.__context__ = group  # a cycle through the group
    assert answer_error_type_for_exception(group) == "app_error"


@pytest.mark.parametrize("own_id", [None, "turn_1"])
def test_one_shot_uses_interaction_id(analytics, own_id):
    with ai_interaction(user_id="u", interaction_id=own_id, one_shot=True) as interaction:
        assert interaction.conversation_id == interaction.id
    for event in analytics.events:
        assert event["properties"]["conversation_id"] == interaction.id


def test_one_shot_task_uses_interaction_id(analytics):
    with ai_task("digest", one_shot=True) as task:
        assert task.conversation_id == task.id


@pytest.mark.parametrize("action", ["feedback_dismissed", "exported", "reverted"])
def test_v04_actions_are_standard(analytics, caplog, action):
    track_action(action, interaction_id="i", conversation_id="c", user_id="u")
    assert "non-standard" not in caplog.text
    assert analytics.one("ai_user_action")["properties"]["action_type"] == action
