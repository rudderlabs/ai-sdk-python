"""Shared audit rules A-C, including canonical grouping and report-order regressions."""

import pytest

from rudderstack.ai import ai_interaction, configure, register_price
from rudderstack.ai._providers import canonical_model
from rudderstack.ai.claude_agent_sdk import _model_ids_match

CLAUDE_IDS = [
    ("us.anthropic.claude-opus-5", "claude-opus-5"),
    ("anthropic.claude-haiku-4-5-20251001-v1:0", "claude-haiku-4-5"),
    ("claude-sonnet-4-5@20250929", "claude-sonnet-4-5"),
    ("Claude-Opus-5", "claude-opus-5"),
    ("claude-3-5-sonnet-latest", "claude-3-5-sonnet-latest"),
    ("claude-sonnet-5", "claude-sonnet-5"),
    ("claude-sonnet-5-5", "claude-sonnet-5-5"),
    ("us.anthropic.eu.anthropic.claude-opus-5-20260101-v2:3:4", "claude-opus-5"),
    ("anthropic.claude-opus-5-v1:0-20260101", "claude-opus-5"),
    ("claude-opus-5-20260101@version_2-v1:0", "claude-opus-5"),
    ("claude-opus-5@v2@20260101", "claude-opus-5"),
    ("ANTHROPIC.US.CLAUDE-OPUS-5:2", "claude-opus-5"),
    ("anthropic/claude-opus-5-20260101", "claude-opus-5"),
    ("projects/p/locations/l/publishers/anthropic/models/Claude-Opus-5@v2", "claude-opus-5"),
    ("claude-opus-5-latest-20260101-v1:0", "claude-opus-5-latest"),
    ("claude-opus-5-preview", "claude-opus-5-preview"),
    # These suffixes are aliases, outside the shared rules' date and Bedrock version patterns.
    ("claude-opus-5-2026-01-01", "claude-opus-5-2026-01-01"),
    ("claude-opus-5-v1.2", "claude-opus-5-v1.2"),
    ("claude-opus-5-1234567", "claude-opus-5-1234567"),
]


@pytest.mark.parametrize(("raw", "expected"), CLAUDE_IDS)
def test_canonical_models_are_idempotent_and_emitted_everywhere(analytics, raw, expected):
    assert canonical_model(raw) == expected
    assert canonical_model(expected) == expected
    configure(emit_llm_calls=True)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="anthropic", model=raw, cost_usd=0.02)
        interaction.set_primary_model(raw, "anthropic")
    props = analytics.one("ai_response_received")["properties"]
    assert props["primary_model"] == expected
    assert props["usage_breakdown"][0]["model"] == expected
    assert analytics.one("ai_llm_response_received")["properties"]["model"] == expected


@pytest.mark.parametrize("prefix", ["us.", "us-gov.", "eu.", "apac.", "jp.", "au.", "in.", "global."])
@pytest.mark.parametrize("vendor", ["anthropic.", ""])
def test_all_pricing_profile_prefixes(prefix, vendor):
    assert canonical_model(prefix + vendor + "Claude-Opus-5:0") == "claude-opus-5"


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "",
        "gpt-4.1-mini-2025-04-14",
        "GPT-4.1",
        "Gemini-Pro@20260101",
        "us.anthropic.GPT-4:0",
        "openai/GPT-4",
    ],
)
def test_non_claude_ids_are_byte_unchanged(raw):
    assert canonical_model(raw) == raw


@pytest.mark.parametrize("cap", [100, 1])
def test_equivalent_models_share_breakdown_and_overflow_groups(analytics, cap):
    configure(limits={"max_calls_per_interaction": cap})
    with ai_interaction(user_id="u") as interaction:
        for model in ["us.anthropic.claude-opus-5-20260101-v1:0", "claude-opus-5@v2", "Claude-Opus-5"]:
            interaction.record_call(provider="aws.bedrock", model=model, input_tokens=10, cost_usd=0.01)
    props = analytics.one("ai_response_received")["properties"]
    assert props["primary_model"] == "claude-opus-5"
    assert props["llm_call_count"] == 3
    assert len(props["usage_breakdown"]) == 1
    row = props["usage_breakdown"][0]
    assert (row["model"], row["call_count"], row["input_tokens"], row["cost_usd"]) == (
        "claude-opus-5",
        3,
        30,
        0.03,
    )
    if cap == 1:
        assert len(interaction._overflow) == 1


def test_families_and_aliases_stay_distinct_in_groups(analytics):
    models = ["claude-sonnet-5", "claude-sonnet-5-5", "claude-3-5-sonnet", "claude-3-5-sonnet-latest"]
    with ai_interaction(user_id="u") as interaction:
        for model in models:
            interaction.record_call(provider="anthropic", model=model)
    rows = analytics.one("ai_response_received")["properties"]["usage_breakdown"]
    assert [row["model"] for row in rows] == models
    assert not _model_ids_match(models[0], models[1])
    # Usage aliases match independently of the strict emitted grouping above.
    assert _model_ids_match(models[2], models[3])


@pytest.mark.parametrize(
    ("alias", "observed", "matches"),
    [
        ("claude-sonnet-4-5-latest", "claude-sonnet-4-5-20250929", True),
        ("claude-3-5-sonnet", "claude-3-5-sonnet-v2@20241022", True),
        ("claude-opus-5", "claude-opus-5-2026-01-01-v1.2-latest", True),
        ("claude-opus-5", "us.anthropic.claude-opus-5-123-v2:0", True),
        ("claude-opus-5", "projects/p/models/CLAUDE-OPUS-5-1234", True),
        ("claude-opus-5", "ANTHROPIC.US.CLAUDE-OPUS-5:2", False),
        ("claude-opus-5", "claude-opus-5-preview", False),
    ],
)
def test_usage_alias_matching_is_independent_of_emitted_canonicalisation(alias, observed, matches):
    assert _model_ids_match(alias, observed) is matches


@pytest.mark.parametrize("provider", ["aws.bedrock", "openrouter"])
@pytest.mark.parametrize("span_first", [False, True])
@pytest.mark.parametrize("second_canonical", [False, True])
@pytest.mark.parametrize("reentrant", [False, True])
def test_span_wrapper_matching_canonicalizes_both_reports(
    analytics, provider, span_first, second_canonical, reentrant
):
    raw = "us.anthropic.claude-opus-5-20260101-v1:0"
    if provider == "openrouter":
        raw = "anthropic/claude-opus-5-20260101"
    second = "claude-opus-5" if second_canonical else raw
    second_provider = "anthropic" if provider == "openrouter" and second_canonical else provider
    seen = []
    entered = False

    def report(model, routed_provider, from_span):
        return interaction._record(
            provider=routed_provider,
            model=model,
            from_span=from_span,
            started_ns=1_000_000_000,
            ended_ns=1_010_000_000,
            input_tokens=10,
            output_tokens=5,
            cost_usd=0.02,
        )

    def credits(call):
        nonlocal entered
        seen.append(call.model)
        if reentrant and not entered:
            entered = True
            report(second, second_provider, not span_first)
        return 1

    configure(emit_llm_calls=True, credits=credits)
    with ai_interaction(user_id="u") as interaction:
        report(raw, provider, span_first)
        if not reentrant:
            report(second, second_provider, not span_first)
        assert len(interaction._calls) == 1
        assert interaction._calls[0].model == "claude-opus-5"
        assert interaction._calls[0].matched
    props = analytics.one("ai_response_received")["properties"]
    assert (
        props["llm_call_count"],
        props["total_input_tokens"],
        props["total_output_tokens"],
        props["total_cost_usd"],
    ) == (1, 10, 5, 0.02)
    assert analytics.one("ai_llm_response_received")["properties"]["model"] == "claude-opus-5"
    # As in Node.js: a twin merged into a wrapper that came first is priced on the wrapper's raw model;
    # a report priced on its own (span first, or recorded from inside the hook) keeps its model.
    assert seen == [raw, second if span_first or reentrant else raw]


def test_exact_raw_pricing_precedes_canonical_price(analytics, prices):
    raw = "us.anthropic.claude-opus-5-20260101-v1:0"
    register_price("claude-opus-5", provider="aws.bedrock", input_per_mtok=1, output_per_mtok=1)
    register_price(raw, provider="aws.bedrock", input_per_mtok=9, output_per_mtok=9)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="aws.bedrock", model=raw, input_tokens=1_000_000)
    props = analytics.one("ai_response_received")["properties"]
    assert props["primary_model"] == "claude-opus-5"
    assert props["total_cost_usd"] == 9


FINISHES = [
    ("max_tokens", "incomplete", "length"),
    ("length", "incomplete", "length"),
    ("content_filter", "error", "content_filter"),
]


@pytest.mark.parametrize(("finish", "status", "kind"), FINISHES)
@pytest.mark.parametrize("marker", ["note", "end"])
@pytest.mark.parametrize("before", [False, True])
def test_generic_app_error_preserves_finish_reason(analytics, finish, status, kind, marker, before):
    with ai_interaction(user_id="u") as interaction:
        if before:
            interaction.note_outcome("error", "app_error")
        interaction.record_call(provider="anthropic", model="claude-opus-5", finish_reason=finish)
        if marker == "end":
            interaction.end(status="error", error_type="app_error")
        else:
            interaction.note_outcome("error", "app_error")
    props = analytics.one("ai_response_received")["properties"]
    assert (props["response_status"], props["error_type"]) == (status, kind)


@pytest.mark.parametrize(("finish", "status", "kind"), FINISHES)
def test_later_success_clears_finish_failure_and_stale_hint(analytics, finish, status, kind):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="anthropic", model="claude-opus-5", finish_reason=finish)
        interaction.note_outcome(status, kind)
        interaction.record_call(provider="anthropic", model="claude-opus-5", finish_reason="stop")
    props = analytics.one("ai_response_received")["properties"]
    assert props["response_status"] == "success"
    assert "error_type" not in props


@pytest.mark.parametrize("source", ["call", "hint"])
@pytest.mark.parametrize(
    ("status", "kind"),
    [("success", None), ("error", "rate_limit"), ("incomplete", "length"), ("cancelled", "cancelled")],
)
def test_latest_provider_or_finish_hint_wins(analytics, source, status, kind):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="anthropic", model="claude-opus-5", error_type="timeout")
        interaction.note_outcome("timeout", "timeout")
        if source == "hint":
            interaction.note_outcome(status, kind)
        else:
            interaction.record_call(provider="anthropic", model="claude-opus-5", error_type=kind)
        interaction.note_outcome("error", "app_error")
    props = analytics.one("ai_response_received")["properties"]
    expected = ("error", "app_error") if status == "success" else (status, kind)
    assert (props["response_status"], props.get("error_type")) == expected


@pytest.mark.parametrize("failure", ["timeout", "max_tokens", "content_filter"])
@pytest.mark.parametrize("marker", ["note", "end"])
@pytest.mark.parametrize(
    ("status", "kind"),
    [
        ("success", None),
        ("cancelled", "cancelled"),
        ("incomplete", "max_turns"),
        ("blocked", None),
        ("error", "specific_app_error"),
    ],
)
def test_explicit_app_status_wins(analytics, failure, marker, status, kind):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(
            provider="anthropic",
            model="claude-opus-5",
            error_type="timeout" if failure == "timeout" else None,
            finish_reason=None if failure == "timeout" else failure,
        )
        if marker == "note":
            interaction.note_outcome(status, kind)
        else:
            interaction.end(status=status, error_type=kind)
    props = analytics.one("ai_response_received")["properties"]
    assert (props["response_status"], props.get("error_type")) == (status, kind)


@pytest.mark.parametrize("status", ["success", "cancelled", "incomplete", "blocked", "error"])
def test_app_markers_before_later_success_keep_existing_behavior(analytics, status):
    with ai_interaction(user_id="u") as interaction:
        interaction.note_outcome(status, "app_error" if status == "error" else None)
        interaction.record_call(provider="anthropic", model="claude-opus-5")
    props = analytics.one("ai_response_received")["properties"]
    assert props["response_status"] == "success"
    assert "error_type" not in props


@pytest.mark.parametrize("kind", ["timeout", "rate_limit", "api_error", "cancelled", "length"])
def test_provider_error_precedes_finish_reason(analytics, kind):
    with ai_interaction(user_id="u") as interaction:
        interaction.note_outcome("error", "app_error")
        interaction.record_call(
            provider="anthropic", model="claude-opus-5", error_type=kind, finish_reason="max_tokens"
        )
        interaction.end(status="error", error_type="app_error")
    props = analytics.one("ai_response_received")["properties"]
    expected = kind if kind in {"timeout", "cancelled"} else "incomplete" if kind == "length" else "error"
    assert (props["response_status"], props["error_type"]) == (expected, kind)


@pytest.mark.parametrize("reverse", [False, True])
async def test_agent_groups_equivalent_raw_ids_without_losing_calls_or_pricing(analytics, reverse):
    from uuid import uuid4

    from rudderstack.ai.claude_agent_sdk import tracked_query
    from test_claude_agent_sdk import ScriptedCLITransport, assistant, result_frame

    models = ["us.anthropic.claude-opus-5-20260101-v1:0", "claude-opus-5@20260101"]
    if reverse:
        models.reverse()
    script = [
        assistant(f"m{index}", model, [{"type": "text", "text": "Done"}])
        for index, model in enumerate(models)
    ]
    script.append(
        result_frame(
            session_id=str(uuid4()),
            modelUsage={"claude-opus-5": {"inputTokens": 30, "outputTokens": 10, "costUSD": 0.02}},
            usage={"input_tokens": 30, "output_tokens": 10},
            total_cost_usd=0.02,
        )
    )
    with ai_interaction(user_id="u"):
        async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script)):
            pass
    props = analytics.one("ai_response_received")["properties"]
    assert props["primary_model"] == "claude-opus-5"
    assert (props["llm_call_count"], props["total_input_tokens"], props["total_cost_usd"]) == (2, 30, 0.02)
    assert {row["provider"] for row in props["usage_breakdown"]} == {"aws.bedrock", "gcp.vertex_ai"}
    assert len(props["usage_breakdown"]) == 2


def test_agent_call_counts_keep_each_raw_pricing_id():
    from rudderstack.ai.claude_agent_sdk import _Counts

    counts = _Counts({"us.anthropic.claude-opus-5-v1:0": 1, "Claude-Opus-5": 2})
    counts.add("claude-opus-5@20260101", streamed=True)
    assert dict(counts) == {
        "us.anthropic.claude-opus-5-v1:0": 1,
        "Claude-Opus-5": 2,
        "claude-opus-5@20260101": 1,
    }
    # Only a streamed assistant message names an API model ID; caller-supplied counts do not.
    assert dict(counts.models) == {"claude-opus-5@20260101": "claude-opus-5@20260101"}
    counts.add("claude-opus-5-20250101")
    assert counts["claude-opus-5-20250101"] == 1
    assert counts["claude-opus-5@20260101"] == 1
    counts.clear()
    assert not counts and not counts.models


def test_agent_cumulative_baseline_does_not_match_renamed_raw_model(analytics):
    from rudderstack.ai.claude_agent_sdk import record_claude_result

    old = "us.anthropic.claude-opus-5-20260101-v1:0"
    new = "global.anthropic.claude-opus-5-20260201-v2:0"
    baseline = {
        "model_usage": {old: {"inputTokens": 10, "outputTokens": 5, "costUSD": 0.01}},
        "total_cost_usd": 0.01,
    }
    result = {
        "model_usage": {new: {"inputTokens": 30, "outputTokens": 10, "costUSD": 0.03}},
        "total_cost_usd": 0.03,
        "usage": {"input_tokens": 20, "output_tokens": 5},
    }
    props = record_claude_result(result, usage_baseline=baseline, user_id="u")
    assert (
        props["primary_model"],
        props["total_input_tokens"],
        props["total_output_tokens"],
        props["total_cost_usd"],
    ) == ("claude-opus-5", 30, 10, 0.03)


@pytest.mark.parametrize("baseline_has_both", [False, True])
def test_agent_raw_rows_subtract_their_own_baselines(analytics, baseline_has_both):
    from rudderstack.ai.claude_agent_sdk import record_claude_result

    old = "claude-sonnet-4-5-20250929"
    new = "claude-sonnet-4-5-20251001"
    previous = {old: {"inputTokens": 10, "outputTokens": 5, "costUSD": 0.01}}
    if baseline_has_both:
        previous[new] = {"inputTokens": 20, "outputTokens": 5, "costUSD": 0.02}
    credited_models = []

    def credits(call):
        credited_models.append(call.model)
        return call.call_count

    configure(emit_llm_calls=True, credits=credits)
    props = record_claude_result(
        {
            "model_usage": {
                old: {"inputTokens": 30, "outputTokens": 10, "costUSD": 0.03},
                new: {"inputTokens": 50, "outputTokens": 15, "costUSD": 0.05},
            },
            "total_cost_usd": 0.08,
            "usage": {"input_tokens": 20, "output_tokens": 5},
        },
        usage_baseline={"model_usage": previous},
        calls_by_model={old: 1, new: 1},
        user_id="u",
    )
    assert props["total_input_tokens"] == (50 if baseline_has_both else 70)
    assert props["total_output_tokens"] == (15 if baseline_has_both else 20)
    assert props["total_cost_usd"] == pytest.approx(0.05 if baseline_has_both else 0.07)
    assert props["llm_call_count"] == props["total_credits"] == 2
    assert len(props["usage_breakdown"]) == 1
    assert sorted(credited_models) == sorted([old, new])
    assert len(analytics.named("ai_llm_response_received")) == 2


def test_agent_raw_result_rows_group_canonically_after_counting(analytics):
    from rudderstack.ai.claude_agent_sdk import record_claude_result

    props = record_claude_result(
        {
            "model_usage": {
                "us.anthropic.claude-opus-5-20260101-v1:0": {
                    "inputTokens": 10,
                    "outputTokens": 5,
                    "costUSD": 0.01,
                },
                "global.anthropic.claude-opus-5-20260201-v1:0": {
                    "inputTokens": 20,
                    "outputTokens": 5,
                    "costUSD": 0.02,
                },
            },
            "total_cost_usd": 0.03,
        },
        user_id="u",
    )
    assert len(props["usage_breakdown"]) == 1
    assert props["llm_call_count"] == 2
    assert (props["total_input_tokens"], props["total_output_tokens"], props["total_cost_usd"]) == (
        30,
        10,
        0.03,
    )
