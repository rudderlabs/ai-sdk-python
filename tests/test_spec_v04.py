"""Spec v0.4 core behaviour: statuses, pause reasons, surface, attachments, cost detail, scores."""

from __future__ import annotations

import logging
from typing import Any

import pytest

import rudderstack.ai
from callback_support import disconnect_app as disconnect_app
from rudderstack.ai import (
    SPEC_VERSION,
    LongContextPrice,
    ai_context,
    ai_interaction,
    ai_task,
    configure,
    estimate_cost,
    flush,
    register_price,
    status_for_exception,
    track_action,
    track_classification,
    track_score,
)
from rudderstack.ai._mcp_meta import active_traceparent, mcp_meta
from rudderstack.ai._providers import normalize_service_tier
from rudderstack.ai.middleware import AIContextMiddleware


def response(analytics: Any) -> dict[str, Any]:
    props: dict[str, Any] = analytics.one("ai_response_received")["properties"]
    return props


def call(finish_reason: str) -> dict[str, Any]:
    return {
        "provider": "openai",
        "model": "gpt-4o-mini",
        "input_tokens": 5,
        "output_tokens": 5,
        "finish_reason": finish_reason,
    }


def test_sends_spec_version_0_4_0(analytics):
    with ai_interaction(user_id="u"):
        pass
    assert SPEC_VERSION == "0.4.0"
    assert analytics.one("ai_response_received")["context"]["wrapperLibrary"]["specVersion"] == "0.4.0"


# --------------------------------------------------------------------------- response status


@pytest.mark.parametrize("finish_reason", ["length", "max_tokens"])
def test_a_last_answer_cut_off_at_the_limit_is_incomplete(analytics, finish_reason):
    with ai_interaction(user_id="u") as i:
        i.record_call(**call(finish_reason))
    p = response(analytics)
    assert (p["response_status"], p["error_type"]) == ("incomplete", "length")
    assert p["finish_reason"] == finish_reason


def test_a_filtered_last_answer_is_an_error(analytics):
    with ai_interaction(user_id="u") as i:
        i.record_call(**call("content_filter"))
    p = response(analytics)
    assert (p["response_status"], p["error_type"]) == ("error", "content_filter")


def test_a_later_call_that_finished_normally_succeeds(analytics):
    with ai_interaction(user_id="u") as i:
        i.record_call(**call("length"))
        i.record_call(**call("stop"))
    p = response(analytics)
    assert p["response_status"] == "success"
    assert "error_type" not in p


def test_caps_map_to_incomplete():
    class MaxTurnsExceededError(Exception):
        pass

    class LengthFinishReasonError(Exception):
        pass

    class ContentFilterFinishReasonError(Exception):
        pass

    assert status_for_exception(MaxTurnsExceededError()) == "incomplete"
    assert status_for_exception(LengthFinishReasonError()) == "incomplete"
    assert status_for_exception(ContentFilterFinishReasonError()) == "error"


def test_end_accepts_incomplete(analytics):
    with ai_interaction(user_id="u") as i:
        i.end(status="incomplete", error_type="max_budget_usd")
    p = response(analytics)
    assert (p["response_status"], p["error_type"]) == ("incomplete", "max_budget_usd")


# --------------------------------------------------------------------------- pause_reason


def test_pause_reason_is_sent_with_paused(analytics):
    with ai_interaction(user_id="u") as i:
        i.end(status="paused", pause_reason="approval")
    p = response(analytics)
    assert (p["response_status"], p["pause_reason"]) == ("paused", "approval")


def test_pause_reason_defaults_to_other_and_an_invalid_one_becomes_other(analytics, caplog):
    with ai_interaction(user_id="u") as i:
        i.end(status="paused")
    with caplog.at_level(logging.WARNING, logger="rudderstack.ai"), ai_interaction(user_id="u") as i:
        i.end(status="paused", pause_reason="lunch")  # type: ignore[arg-type]
    reasons = [e["properties"]["pause_reason"] for e in analytics.named("ai_response_received")]
    assert reasons == ["other", "other"]
    assert "invalid pause reason" in caplog.text


def test_pause_reason_comes_from_a_hint_and_never_without_paused(analytics):
    with ai_interaction(user_id="u") as i:
        i.note_outcome("paused", None, "human_input")
    with ai_interaction(user_id="u") as i:
        i.end(status="success", pause_reason="approval")
    paused, ok = (e["properties"] for e in analytics.named("ai_response_received"))
    assert (paused["response_status"], paused["pause_reason"]) == ("paused", "human_input")
    assert "pause_reason" not in ok


def test_customer_properties_never_override_the_new_sdk_fields(analytics):
    reserved = {
        "pause_reason": "approval",
        "surface": "web",
        "source": "client",
        "client_disconnected": True,
        "attachment_count": 3,
        "attachment_types": ["image"],
        "trigger_event_id": "e",
    }
    with ai_interaction(user_id="u") as i:
        i.end(extra_properties={**reserved, "plan": "pro"})
    p = response(analytics)
    assert p["plan"] == "pro"
    assert not set(reserved) & set(p)


# --------------------------------------------------------------------------- surface


def test_surface_is_on_every_event_of_the_interaction(analytics):
    configure(
        emit_llm_calls=True,
        event_rules={"tools": {"create_ticket": "ticket_created"}},
        classifier={"classify": lambda turn: {"intent": "x", "outcome": "resolved"}},
    )
    with ai_context(surface="slack"), ai_interaction(user_id="u", prompt_text="hi") as i:
        i.record_call(provider="openai", model="m", input_tokens=1, output_tokens=1)
        i.record_tool_call(tool_call_ids=["t1"], tool_names=["create_ticket"])
        i.record_tool_result("t1", error=False)
        i.end(response_text="done")
        track_action("copied_response", interaction_id=i.id, conversation_id=i.conversation_id)
        track_score(
            interaction_id=i.id,
            conversation_id=i.conversation_id,
            evaluation_name="helpfulness",
            score_value=1,
            evaluator="human",
        )
    flush()
    # The classification runs in the background, so it may land before the action.
    assert sorted(analytics.names()) == [
        "ai_interaction_classified",
        "ai_interaction_scored",
        "ai_llm_response_received",
        "ai_response_received",
        "ai_user_action",
        "ai_user_prompt_created",
        "ticket_created",
    ]
    assert {e["properties"]["surface"] for e in analytics.events} == {"slack"}


def test_the_interaction_surface_wins_and_an_invalid_one_is_not_sent(analytics, caplog):
    with ai_context(surface="web"):
        with ai_interaction(user_id="u", surface="ide"):
            pass
        with caplog.at_level(logging.WARNING, logger="rudderstack.ai"):
            with ai_interaction(user_id="u", surface="fax"):  # type: ignore[arg-type]
                pass
    ide, none = (e["properties"] for e in analytics.named("ai_response_received"))
    assert ide["surface"] == "ide"
    assert "surface" not in none
    assert "invalid surface" in caplog.text


def test_a_task_carries_surface_and_trigger_event_id(analytics):
    with ai_task("triage", trigger_source="mcp_event", trigger_event_id="evt_1", surface="api", flush=False):
        pass
    p = response(analytics)
    assert (p["trigger_source"], p["trigger_event_id"], p["surface"]) == ("mcp_event", "evt_1", "api")


# --------------------------------------------------------------------------- attachments


def test_attachments_are_deduped_and_unknown_kinds_become_file(analytics):
    with ai_interaction(
        user_id="u", attachment_count=4, attachment_types=["image", "PDF", "image", "spreadsheet", "docx"]
    ):
        pass
    prompt = analytics.one("ai_user_prompt_created")["properties"]
    assert (prompt["attachment_count"], prompt["attachment_types"]) == (4, ["image", "pdf", "file"])
    assert "attachment_count" not in response(analytics)


def test_a_zero_attachment_count_is_kept_and_invalid_ones_left_out(analytics):
    with ai_interaction(user_id="u", attachment_count=0):
        pass
    with ai_interaction(user_id="u", attachment_count=-2, attachment_types=[]):
        pass
    zero, invalid = (e["properties"] for e in analytics.named("ai_user_prompt_created"))
    assert zero["attachment_count"] == 0
    assert "attachment_count" not in invalid
    assert "attachment_types" not in invalid


# --------------------------------------------------------------------------- client_disconnected


def test_a_bound_stream_closed_before_it_finishes_is_a_disconnect(analytics):
    def chunks() -> Any:
        yield "a"
        yield "b"

    with ai_interaction(user_id="u") as i:
        stream = i.bind(chunks())
    next(stream)
    stream.close()
    p = response(analytics)
    assert (p["response_status"], p["client_disconnected"]) == ("cancelled", True)


async def test_a_cancelled_async_bound_stream_is_a_disconnect(analytics):
    import asyncio

    async def chunks() -> Any:
        yield "a"
        await asyncio.sleep(10)
        yield "b"

    async with ai_interaction(user_id="u") as i:
        stream = i.bind(chunks())

    async def consume() -> None:
        async for _ in stream:
            pass

    task = asyncio.ensure_future(consume())
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert response(analytics)["client_disconnected"] is True


def test_client_disconnected_is_absent_when_finished_and_can_be_set_from_end(analytics):
    with ai_interaction(user_id="u"):
        pass
    with ai_interaction(user_id="u") as i:
        i.end(client_disconnected=True)
    done, gone = (e["properties"] for e in analytics.named("ai_response_received"))
    assert "client_disconnected" not in done
    assert gone["client_disconnected"] is True


async def test_the_asgi_middleware_reports_a_client_that_went_away(analytics):
    app = disconnect_app

    async def receive() -> dict[str, Any]:
        return {"type": "http.disconnect"}

    async def send(message: Any) -> None:
        pass

    await AIContextMiddleware(app)({"type": "http", "headers": []}, receive, send)
    assert response(analytics)["client_disconnected"] is True


async def test_the_asgi_middleware_sends_nothing_for_a_client_still_there(analytics):
    app = disconnect_app

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: Any) -> None:
        pass

    await AIContextMiddleware(app)({"type": "http", "headers": []}, receive, send)
    assert "client_disconnected" not in response(analytics)


# --------------------------------------------------------------------------- ai_user_action


@pytest.mark.parametrize("action_type", ["accepted", "rejected", "edited", "clicked_through"])
def test_new_action_types_need_no_warning(analytics, caplog, action_type):
    with caplog.at_level(logging.WARNING, logger="rudderstack.ai"):
        track_action(action_type, interaction_id="i", conversation_id="c", surface="web")
    assert not caplog.records
    assert analytics.one("ai_user_action")["properties"] == {
        "conversation_id": "c",
        "interaction_id": "i",
        "surface": "web",
        "action_type": action_type,
    }


def test_card_kind_and_target_type_are_kept_and_invalid_ones_dropped(analytics):
    track_action(
        "clicked_through",
        interaction_id="i",
        conversation_id="c",
        action_details={"card_kind": "source_card", "target_type": "doc"},
    )
    track_action(
        "clicked_through",
        interaction_id="i",
        conversation_id="c",
        action_details={"card_kind": "", "target_type": 7},
    )
    ok, bad = (e["properties"] for e in analytics.named("ai_user_action"))
    assert ok["action_details"] == {"card_kind": "source_card", "target_type": "doc"}
    assert "action_details" not in bad


def test_server_feedback_off_sends_nothing_and_never_a_source(analytics):
    configure(server_feedback=False)
    track_action("feedback_given", interaction_id="i", conversation_id="c")
    assert analytics.events == []
    configure(server_feedback=True)
    track_action("feedback_given", interaction_id="i", conversation_id="c")
    assert "source" not in analytics.one("ai_user_action")["properties"]


def test_mcp_prefixed_tool_events_are_rejected():
    with pytest.raises(ValueError, match="ai_ or mcp_ are reserved"):
        configure(event_rules={"tools": {"t": "mcp_tool_called"}})


def test_escalated_is_a_default_outcome(analytics):
    configure(classifier={"classify": lambda turn: {"intent": "refund", "outcome": "escalated"}})
    with ai_interaction(user_id="u", prompt_text="refund") as i:
        i.end(response_text="passing you to a person")
    flush()
    assert analytics.one("ai_interaction_classified")["properties"]["outcome"] == "escalated"


# --------------------------------------------------------------------------- track_score


def test_track_score_sends_the_score_fields(analytics):
    with ai_context(account_id="acme", feature="support_bot"):
        track_score(
            interaction_id="i",
            conversation_id="c",
            evaluation_name="groundedness",
            score_value=0.82,
            score_label="pass",
            evaluator="model",
            sampled=True,
            trigger="user",
            user_id="u",
        )
    event = analytics.one("ai_interaction_scored")
    assert event["userId"] == "u"
    assert event["properties"] == {
        "conversation_id": "c",
        "interaction_id": "i",
        "feature": "support_bot",
        "account_id": "acme",
        "trigger": "user",
        "evaluation_name": "groundedness",
        "score_value": 0.82,
        "score_label": "pass",
        "evaluator": "model",
        "sampled": True,
    }


def test_track_score_drops_an_invalid_score_with_a_warning(analytics, caplog):
    base: dict[str, Any] = {"interaction_id": "i", "conversation_id": "c", "evaluator": "code"}
    with caplog.at_level(logging.WARNING, logger="rudderstack.ai"):
        track_score(**{**base, "interaction_id": ""}, evaluation_name="x", score_value=1)
        track_score(**base, evaluation_name="", score_value=1)
        track_score(**{**base, "evaluator": "robot"}, evaluation_name="x", score_value=1)
        track_score(**base, evaluation_name="x", score_value=float("nan"))
    assert analytics.events == []
    assert len(caplog.records) == 4


def test_the_explanation_needs_content_capture_and_is_masked_and_capped(analytics):
    score: dict[str, Any] = {
        "interaction_id": "i",
        "conversation_id": "c",
        "evaluation_name": "policy",
        "score_label": "fail",
        "evaluator": "model",
        "explanation": f"Mentions jane@example.com {'x' * 400}",
    }
    track_score(**score)
    configure(capture_content=True)
    track_score(**score)
    off, on = (e["properties"] for e in analytics.named("ai_interaction_scored"))
    assert "explanation" not in off
    assert on["explanation"].startswith("Mentions [email] ")
    assert len(on["explanation"]) == 280


# --------------------------------------------------------------------------- track_classification

IDS: dict[str, Any] = {"interaction_id": "i", "conversation_id": "c"}


def test_track_classification_sends_every_field(analytics):
    with ai_context(account_id="acme", feature="support_bot", agent_version="1.2"):
        track_classification(
            **IDS,
            intent="refund_request",
            outcome="resolved",
            intent_summary="Wants a refund for order 123.",
            classifier="custom",
            classifier_model="claude-haiku-4-5",
            classifier_duration_ms=640.4,
            classifier_cost_usd=0.00042,
            trigger="user",
            user_id="u",
            surface="web",
        )
    event = analytics.one("ai_interaction_classified")
    assert event["userId"] == "u"
    assert event["properties"] == {
        "conversation_id": "c",
        "interaction_id": "i",
        "feature": "support_bot",
        "surface": "web",
        "account_id": "acme",
        "agent_version": "1.2",
        "trigger": "user",
        "intent": "refund_request",
        "outcome": "resolved",
        "intent_summary": "Wants a refund for order 123.",
        "classifier": "custom",
        "classifier_model": "claude-haiku-4-5",
        "classifier_duration_ms": 640,
        "classifier_cost_usd": 0.00042,
        "classifier_cost_source": "reported",
    }


def test_track_classification_minimal_defaults_to_the_model_classifier(analytics):
    track_classification(**IDS, intent="billing", outcome="partial")
    props = analytics.one("ai_interaction_classified")["properties"]
    assert props == {
        "conversation_id": "c",
        "interaction_id": "i",
        "intent": "billing",
        "outcome": "partial",
        "classifier": "model",
    }


def test_track_classification_labels_follow_the_configured_lists(analytics):
    configure(classifier={"classify": lambda turn: None, "intents": ["billing"], "outcomes": ["done"]})
    track_classification(**IDS, intent="billing", outcome="done")
    track_classification(**IDS, intent="weather", outcome="resolved")
    kept, off_list = (e["properties"] for e in analytics.named("ai_interaction_classified"))
    assert (kept["intent"], kept["outcome"]) == ("billing", "done")
    assert (off_list["intent"], off_list["outcome"]) == ("other", "unclear")


def test_track_classification_uses_the_default_outcomes_and_any_intent_without_a_classifier(analytics):
    track_classification(**IDS, intent="anything", outcome="escalated")
    track_classification(**IDS, intent="anything", outcome="bogus")
    track_classification(**IDS, intent="anything", outcome="unsupported")
    props = [e["properties"] for e in analytics.named("ai_interaction_classified")]
    assert [p["intent"] for p in props] == ["anything"] * 3
    assert [p["outcome"] for p in props] == ["escalated", "unclear", "unsupported"]


def test_track_classification_masks_and_caps_the_summary(analytics):
    track_classification(
        **IDS, intent="a", outcome="resolved", intent_summary="Mail jane@example.com now. Then more."
    )
    track_classification(**IDS, intent="a", outcome="resolved", intent_summary="x" * 400)
    masked, capped = (e["properties"] for e in analytics.named("ai_interaction_classified"))
    assert masked["intent_summary"] == "Mail [email] now."
    assert len(capped["intent_summary"]) == 280


def test_track_classification_withholds_a_summary_that_still_matches_a_sensitive_pattern(analytics):
    configure(redact=False)  # unmasked, so the pattern survives to the withholding check
    track_classification(**IDS, intent="a", outcome="resolved", intent_summary="Refund to ana@example.com")
    assert "intent_summary" not in analytics.one("ai_interaction_classified")["properties"]


def test_track_classification_drops_missing_ids_and_empty_intent_with_one_warning(analytics, caplog):
    with caplog.at_level(logging.WARNING, logger="rudderstack.ai"):
        track_classification(interaction_id="", conversation_id="c", intent="a", outcome="resolved")
        track_classification(interaction_id="i", conversation_id="", intent="a", outcome="resolved")
        track_classification(**IDS, intent="", outcome="resolved")
        track_classification(**IDS, intent="", outcome="resolved")
    assert analytics.events == []
    assert [r.levelno for r in caplog.records].count(logging.WARNING) == 2  # ids, intent: once each


def test_track_classification_drops_invalid_optional_fields(analytics, caplog):
    with caplog.at_level(logging.WARNING, logger="rudderstack.ai"):
        track_classification(
            **IDS,
            intent="a",
            outcome="resolved",
            classifier="robot",  # type: ignore[arg-type]
            classifier_duration_ms=-1,
            classifier_cost_usd=float("nan"),
            classifier_model="",
            trigger="bot",  # type: ignore[arg-type]
        )
        track_classification(**IDS, intent="a", outcome="resolved", classifier_cost_usd=-0.1)
    props = [e["properties"] for e in analytics.named("ai_interaction_classified")]
    assert all(
        p
        == {
            "conversation_id": "c",
            "interaction_id": "i",
            "intent": "a",
            "outcome": "resolved",
            "classifier": "model",
        }
        for p in props
    )
    assert any("classifier" in r.getMessage() for r in caplog.records)


def test_track_classification_merges_ambient_context_and_explicit_options_win(analytics):
    with ai_context(
        user_id="ambient",
        conversation_id="ctx-conv",
        feature="f",
        account_id="a",
        on_behalf_of="boss",
        variant="v",
    ):
        track_classification(interaction_id="i", intent="a", outcome="resolved", account_id="explicit")
    event = analytics.one("ai_interaction_classified")
    assert event["userId"] == "ambient"
    assert event["properties"] == {
        "conversation_id": "ctx-conv",
        "interaction_id": "i",
        "feature": "f",
        "account_id": "explicit",
        "on_behalf_of": "boss",
        "variant": "v",
        "intent": "a",
        "outcome": "resolved",
        "classifier": "model",
    }


def test_track_classification_uses_the_explicit_analytics_client(local_analytics):
    track_classification(**IDS, intent="a", outcome="resolved", user_id="u", analytics=local_analytics.client)
    assert local_analytics.one("ai_interaction_classified")["userId"] == "u"


def test_track_classification_follows_sample_rates(analytics):
    configure(sample_rates={"ai_interaction_classified": 0})
    track_classification(**IDS, intent="a", outcome="resolved")
    assert analytics.events == []


def test_track_classification_never_changes_total_cost_usd_and_needs_no_open_interaction(analytics):
    register_price("gpt-4o-mini", input_per_mtok=1, output_per_mtok=1)
    with ai_interaction(user_id="u") as i:
        i.record_call(**call("stop"))
        track_classification(
            interaction_id=i.id,
            conversation_id=i.conversation_id,
            intent="a",
            outcome="resolved",
            classifier_cost_usd=5,
        )
        id_, conv = i.id, i.conversation_id
    before = response(analytics).get("total_cost_usd")
    track_classification(interaction_id=id_, conversation_id=conv, intent="a", outcome="unresolved")
    track_classification(interaction_id="other", conversation_id="c2", intent="a", outcome="unclear")
    assert len(analytics.named("ai_interaction_classified")) == 3
    assert response(analytics).get("total_cost_usd") == before


def test_track_classification_works_for_an_errored_interaction(analytics):
    with ai_interaction(user_id="u") as i:
        id_, conv = i.id, i.conversation_id
        i.end(status="error", error_type="app_error")
    track_classification(interaction_id=id_, conversation_id=conv, intent="a", outcome="unresolved")
    assert analytics.one("ai_interaction_classified")["properties"]["interaction_id"] == id_


# --------------------------------------------------------------------------- evaluator


def test_the_evaluator_scores_successful_answers(analytics, caplog):
    turns: list[Any] = []

    def evaluate(turn: Any) -> Any:
        turns.append(turn)
        return [
            {"evaluation_name": "groundedness", "score_value": 0.9, "evaluator": "model"},
            {"evaluation_name": "format", "score_label": "pass", "evaluator": "code", "sampled": False},
            {"evaluation_name": "", "score_value": 1, "evaluator": "code"},
        ]

    configure(evaluator=evaluate)
    with caplog.at_level(logging.WARNING, logger="rudderstack.ai"):
        with ai_interaction(user_id="u", prompt_text="q", surface="web") as i:
            i.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"])
            i.end(response_text="a")
        with ai_interaction(user_id="u") as i:
            i.end(status="error", error_type="api_error")
        flush()
    assert [(t.prompt, t.answer, t.tool_names, t.history) for t in turns] == [("q", "a", ["lookup"], [])]
    scores = [e["properties"] for e in analytics.named("ai_interaction_scored")]
    assert [(s["evaluation_name"], s["evaluator"], s["surface"], s["trigger"]) for s in scores] == [
        ("groundedness", "model", "web", "user"),
        ("format", "code", "web", "user"),
    ]
    assert scores[0]["score_value"] == 0.9
    assert (scores[1]["score_label"], scores[1]["sampled"]) == ("pass", False)
    assert "evaluation_name is required" in caplog.text


async def test_the_evaluator_never_fails_the_answer_and_scores_tasks(analytics, caplog):
    def broken(turn: Any) -> Any:
        raise RuntimeError("judge down")

    configure(evaluator=broken)
    with caplog.at_level(logging.WARNING, logger="rudderstack.ai"):
        async with ai_task("job", flush=False):
            pass
        await rudderstack.ai.aflush()
    assert analytics.names() == ["ai_response_received"]
    assert "evaluator failed (RuntimeError) [user_callback]" in caplog.text

    async def judge(turn: Any) -> Any:
        return {"evaluation_name": "ok", "score_value": 1, "evaluator": "code"}

    configure(evaluator=judge)
    async with ai_task("job"):
        pass
    assert analytics.one("ai_interaction_scored")["properties"]["trigger"] == "system"


def test_the_evaluator_must_be_a_function():
    with pytest.raises(TypeError, match="evaluator must be a function"):
        configure(evaluator="judge")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- service tier and cost detail


def test_provider_tiers_are_normalised():
    assert normalize_service_tier("openai", "default") == "standard"
    assert normalize_service_tier("openai", "auto") == "standard"
    assert normalize_service_tier("openai", "flex") == "flex"
    assert normalize_service_tier("openai", "priority") == "fast"
    assert normalize_service_tier("openai", "scale") == "other"
    assert normalize_service_tier("anthropic", "priority") == "other"
    assert normalize_service_tier("anthropic", "batch") == "batch"
    assert normalize_service_tier("anthropic", "FAST") == "fast"
    assert normalize_service_tier("openai", "") is None
    assert normalize_service_tier("openai", None) is None


def test_tier_multipliers_long_context_rates_and_server_tool_fees(analytics):
    register_price(
        "m",
        input_per_mtok=2,
        output_per_mtok=10,
        tier_multipliers={"flex": 0.5, "fast": 2},
        long_context={"threshold_tokens": 200_000, "input_per_mtok": 4, "output_per_mtok": 20},
        server_tool_per_call={"web_search": 0.01},
    )
    assert estimate_cost("openai", "m", 100_000, 0) == 0.2
    assert estimate_cost("openai", "m", 100_000, 0, service_tier="flex") == 0.1
    assert estimate_cost("openai", "m", 100_000, 0, service_tier="fast") == 0.4
    assert estimate_cost("openai", "m", 100_000, 0, service_tier="batch") == 0.2
    # Above the threshold every token uses the long-context rates.
    assert estimate_cost("openai", "m", 300_000, 1_000) == 1.22
    assert estimate_cost("openai", "m", 0, 0, server_tool_calls={"web_search": 3}) == 0.03
    # A kind without a fee leaves the fees out.
    assert estimate_cost("openai", "m", 0, 0, server_tool_calls={"web_search": 3, "web_fetch": 1}) == 0


def test_long_context_cache_rates_default_to_its_own_input_rate(analytics):
    register_price(
        "m",
        input_per_mtok=1,
        output_per_mtok=1,
        cached_input_per_mtok=0.1,
        long_context=LongContextPrice(threshold_tokens=10, input_per_mtok=4, output_per_mtok=4),
    )
    # 20 input tokens, 10 of them cached: all at the long-context input rate.
    assert estimate_cost("openai", "m", 20, 0, 10) == 0.00008


@pytest.mark.parametrize(
    ("price", "message"),
    [
        ({"tier_multipliers": {"turbo": 2}}, "unknown service tier"),
        ({"long_context": {"threshold_tokens": -1, "input_per_mtok": 1, "output_per_mtok": 1}}, "threshold"),
        ({"server_tool_per_call": {"web_search": -1}}, "server_tool_per_call"),
        ({"tier_multipliers": {"batch": float("inf")}}, "tier_multipliers"),
        ({"long_context": {"threshold_tokens": 1, "input_per_mtok": 1}}, "output_per_mtok"),
    ],
)
def test_invalid_pricing_detail_is_rejected(price, message):
    with pytest.raises(ValueError, match=message):
        register_price("m", input_per_mtok=1, output_per_mtok=1, **price)


def test_tier_one_hour_writes_and_server_tools_per_call_and_breakdown_entry(analytics):
    configure(
        emit_llm_calls=True,
        prices={
            "claude-x": {
                "input_per_mtok": 3,
                "output_per_mtok": 15,
                "cache_write_per_mtok": 3.75,
                "cache_write_1h_per_mtok": 6,
                "provider": "anthropic",
                "tier_multipliers": {"batch": 0.5},
                "server_tool_per_call": {"web_search": 0.01},
            }
        },
    )
    base: dict[str, Any] = {
        "provider": "anthropic",
        "model": "claude-x",
        "input_tokens": 1_000,
        "output_tokens": 100,
    }
    with ai_interaction(user_id="u") as i:
        i.record_call(
            **base,
            service_tier="standard",
            cache_write_tokens=500,
            cache_write_1h_tokens=200,
            server_tool_calls={"web_search": 2},
        )
        i.record_call(**base, service_tier="standard")
        i.record_call(**base, service_tier="batch")
    first = analytics.named("ai_llm_response_received")[0]["properties"]
    assert first["service_tier"] == "standard"
    assert first["cache_write_1h_tokens"] == 200
    assert (first["server_tool_call_count"], first["server_tool_cost_usd"]) == (2, 0.02)
    # 500 uncached at 3, 300 5-minute writes at 3.75, 200 1-hour writes at 6, 100 out at 15, plus 0.02.
    assert first["cost_usd"] == 0.025325
    standard, batch = response(analytics)["usage_breakdown"]
    assert (standard["call_count"], standard["service_tier"], standard["cache_write_1h_tokens"]) == (
        2,
        "standard",
        200,
    )
    assert (standard["server_tool_call_count"], standard["server_tool_cost_usd"]) == (2, 0.02)
    assert (batch["call_count"], batch["service_tier"], batch["cost_usd"]) == (1, "batch", 0.00225)
    assert "cache_write_1h_tokens" not in batch
    assert "server_tool_call_count" not in batch


def test_a_provider_reported_cost_gets_no_fee(analytics):
    configure(
        emit_llm_calls=True,
        prices={"m": {"input_per_mtok": 1, "output_per_mtok": 1, "server_tool_per_call": {"web_search": 1}}},
    )
    with ai_interaction(user_id="u") as i:
        i.record_call(
            provider="openai",
            model="m",
            input_tokens=1,
            output_tokens=1,
            cost_usd=0.5,
            server_tool_calls={"web_search": 1},
        )
    p = analytics.one("ai_llm_response_received")["properties"]
    assert (p["cost_usd"], p["server_tool_call_count"]) == (0.5, 1)
    assert "server_tool_cost_usd" not in p


# --------------------------------------------------------------------------- outbound MCP _meta


def test_mcp_meta_carries_the_interaction_id_and_keeps_caller_keys(analytics):
    with ai_interaction(user_id="u") as i:
        mine = {"com.rudderstack/interaction_id": "mine", "other": 1}
        assert mcp_meta(i, mine) == mine
        assert mcp_meta(i) == {"com.rudderstack/interaction_id": i.id}
    assert active_traceparent() is None
    assert mcp_meta(None) is None


# --------------------------------------------------------------------------- event size budget


def _size(p: dict[str, Any]) -> int:
    import json

    return len(json.dumps(p, ensure_ascii=False, separators=(",", ":")).encode())


def test_an_event_within_the_budget_is_unchanged():
    from rudderstack.ai._core import fit_properties

    p = {"response_text": "short", "total_tokens": 3}
    assert fit_properties("ai_response_received", p) is p


def test_text_goes_first_then_breakdown_entries_and_the_metrics_stay(analytics):
    from rudderstack.ai._core import MAX_PROPERTIES_BYTES, fit_properties

    def entry(i: int) -> dict[str, Any]:
        return {"tool_name": str(i).ljust(200, "x"), "call_count": 1}

    p: dict[str, Any] = {
        "response_status": "success",
        "total_tokens": 42,
        "response_text": "a" * 20_000,
        "tool_breakdown": [entry(i) for i in range(200)],
        "usage_breakdown": [{"provider": "openai", "model": "gpt-4.1-mini", "call_count": 1}],
    }
    fitted = fit_properties("ai_response_received", p)
    assert _size(fitted) <= MAX_PROPERTIES_BYTES
    assert "response_text" not in fitted
    assert (fitted["response_status"], fitted["total_tokens"]) == ("success", 42)
    assert 0 < len(fitted["tool_breakdown"]) < 200 and fitted["tool_breakdown"][0] == entry(0)
    assert fitted["usage_breakdown"] == p["usage_breakdown"]
    assert len(p["tool_breakdown"]) == 200  # the caller's dict is not changed


def test_feedback_text_is_dropped_from_action_details(analytics):
    from rudderstack.ai._core import fit_properties

    p = {
        "action_type": "feedback_given",
        "action_details": {"feedback_type": "text", "feedback_text": "b" * 31_000},
    }
    assert fit_properties("ai_user_action", p) == {
        "action_type": "feedback_given",
        "action_details": {"feedback_type": "text"},
    }


def test_requested_fields_needing_too_much_escaping_are_dropped(analytics):
    from rudderstack.ai._core import fit_properties

    p = {
        "elicitation_action": "decline",
        "requested_fields": [str(i).ljust(64, "\u0001") for i in range(100)],
    }
    assert fit_properties("mcp_elicitation_completed", p) == {"elicitation_action": "decline"}


def test_a_custom_requested_fields_property_on_another_event_is_kept(analytics):
    from rudderstack.ai._core import fit_properties

    p = {"requested_fields": ["kept"], "action_details": {"feedback_text": "x" * 40_000}}
    assert fit_properties("ai_feedback_submitted", p) == {"requested_fields": ["kept"], "action_details": {}}


@pytest.mark.parametrize("bundled", [False, True])
def test_review_sample_rate_zero_fails_v04_schema(bundled):
    import json
    from pathlib import Path

    from jsonschema import Draft202012Validator

    path = (
        Path(__file__).parents[1]
        / ("src/rudderstack/ai/check" if bundled else "spec")
        / "ai-events-v0.4.schema.json"
    )
    schema = json.loads(path.read_text())
    validator = Draft202012Validator(schema["$defs"]["sample_rate"])
    assert not validator.is_valid(0)
    assert validator.is_valid(0.5)


def test_track_classification_drops_non_string_ids_and_outcome_with_one_warning_each(analytics, caplog):
    with caplog.at_level(logging.WARNING, logger="rudderstack.ai"):
        track_classification(interaction_id=1, conversation_id="c", intent="a", outcome="resolved")  # type: ignore[arg-type]
        track_classification(interaction_id="i", conversation_id=2, intent="a", outcome="resolved")  # type: ignore[arg-type]
        track_classification(**IDS, intent="a", outcome=None)  # type: ignore[arg-type]
        track_classification(**IDS, intent="a", outcome=3)  # type: ignore[arg-type]
    assert analytics.events == []
    assert [r.levelno for r in caplog.records].count(logging.WARNING) == 2  # ids, outcome: once each


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.49999999999999994, 0),
        (4503599627370497, 4503599627370497),
        (4503599627370497.0, 4503599627370497),
        (2.5, 3),
        (0.5, 1),
        (1.4999999999999998, 1),
        (1e300, int(1e300)),
    ],
)
def test_track_classification_rounds_duration_like_math_round(analytics, value, expected):
    track_classification(**IDS, intent="a", outcome="resolved", classifier_duration_ms=value)
    sent = analytics.one("ai_interaction_classified")["properties"]["classifier_duration_ms"]
    assert sent == expected
    assert isinstance(sent, int)


def test_track_classification_omits_values_that_overflow_float_conversion(analytics, caplog):
    with caplog.at_level(logging.WARNING, logger="rudderstack.ai"):
        track_classification(
            **IDS, intent="a", outcome="resolved", classifier_cost_usd=10**400, classifier_duration_ms=10**400
        )
        track_classification(**IDS, intent="a", outcome="resolved", classifier_cost_usd=10**400)
    for event in analytics.named("ai_interaction_classified"):
        assert "classifier_cost_usd" not in event["properties"]
        assert "classifier_duration_ms" not in event["properties"]
    assert len(analytics.named("ai_interaction_classified")) == 2
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(messages) == 2  # cost, duration: once each
    assert not any("internal" in m.lower() for m in messages)


def test_track_classification_sends_a_blank_summary_through_the_redactor(analytics):
    configure(redact=lambda text: "[redacted]" if not text.strip() else text)
    track_classification(**IDS, intent="a", outcome="resolved", intent_summary="   ")
    assert analytics.one("ai_interaction_classified")["properties"]["intent_summary"] == "[redacted]"
