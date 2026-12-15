import json
import math
import time
from importlib.resources import files
from pathlib import Path

import pytest

import rudderstack.ai
from rudderstack.ai._pricing import (
    _set_default_prices,
    clear_prices,
    estimate_cost,
    lookup_price,
    price_call,
    register_price,
)
from rudderstack.ai._providers import routed_model


def setup_function():
    clear_prices()
    rudderstack.ai.configure(azure_deployment_models=None)


def teardown_function():
    clear_prices()
    rudderstack.ai.configure(azure_deployment_models=None, capture_content=False, default_prices=True)


def default_entry(model="test-model", provider="openai", **overrides):
    return {"provider": provider, "model": model, "input_per_mtok": 2, "output_per_mtok": 4, **overrides}


def test_bundled_price_table_matches_the_spec():
    spec = Path(__file__).resolve().parents[1] / "spec" / "model-prices-v1.json"
    assert files(rudderstack.ai).joinpath(spec.name).read_bytes() == spec.read_bytes()


def test_uses_default_prices_only_when_enabled():
    _set_default_prices([default_entry()])
    rudderstack.ai.configure(default_prices=False)
    assert estimate_cost("openai", "test-model", 1_000_000, 0) is None
    register_price("test-model", input_per_mtok=3, output_per_mtok=0)
    assert estimate_cost("openai", "test-model", 1_000_000, 0) == 3
    clear_prices()
    rudderstack.ai.configure(default_prices=None)
    assert estimate_cost("openai", "test-model", 1_000_000, 0) == 2


def test_default_table_is_lazy_cached_and_can_be_disabled(monkeypatch, tmp_path):
    table = tmp_path / "model-prices-v1.json"
    monkeypatch.setattr(rudderstack.ai._pricing, "files", lambda _: tmp_path)
    _set_default_prices()
    table.write_text('{"prices":[{"provider":"openai","model":"m","input_per_mtok":1,"output_per_mtok":0}]}')
    assert estimate_cost("openai", "m", 1_000_000, 0) == 1
    table.write_text('{"prices":[]}')
    assert estimate_cost("openai", "m", 1_000_000, 0) == 1
    _set_default_prices([])
    assert estimate_cost("openai", "m", 1_000_000, 0) is None


def test_missing_default_table_records_unpriced_calls(analytics, monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(rudderstack.ai._pricing, "files", lambda _: tmp_path)
    _set_default_prices()
    rudderstack.ai.configure(emit_llm_calls=True)
    with rudderstack.ai.ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="m", input_tokens=1_000_000)

    response = analytics.one("ai_response_received")["properties"]
    call = analytics.one("ai_llm_response_received")["properties"]
    assert response["llm_call_count"] == 1 and response["total_input_tokens"] == 1_000_000
    assert "total_cost_usd" not in response and "total_cost_source" not in response
    assert "cost_usd" not in call and "cost_source" not in call
    (tmp_path / "model-prices-v1.json").write_text(
        '{"prices":[{"provider":"openai","model":"m","input_per_mtok":1,"output_per_mtok":0}]}'
    )
    assert estimate_cost("openai", "m", 1_000_000, 0) is None
    warnings = [record for record in caplog.records if record.name == "rudderstack.ai"]
    [warning] = warnings
    assert warning.levelname == "WARNING" and "model-prices-v1.json" in warning.getMessage()


@pytest.mark.parametrize("registered", [False, True])
def test_version_suffix_rejects_trailing_newline(registered):
    _set_default_prices([default_entry()])
    if registered:
        register_price("test-model", input_per_mtok=3, output_per_mtok=0)
    assert estimate_cost("openai", "test-model-2026-12-15", 1_000_000, 0) == (3 if registered else 2)
    assert estimate_cost("openai", "test-model-2026-12-15\n", 1_000_000, 0) is None


def test_default_lookup_alias_versions_tags_and_registered_precedence():
    _set_default_prices(
        [
            default_entry(provider="gcp.gemini", input_per_mtok=3),
            default_entry(provider="google"),
            default_entry("test-model-20260620", "google", input_per_mtok=5),
            default_entry("test-model:exact", "google", input_per_mtok=6),
            default_entry("bad", "google", input_per_mtok=-1),
            default_entry("null", "google", cached_input_per_mtok=None),
            default_entry("bad-context", "google", long_context=None),
            default_entry("anon", ""),
            None,
        ]
    )
    assert estimate_cost("google", "router/test-model", 1_000_000, 0) == 2
    assert estimate_cost("gcp.gemini", "test-model", 1_000_000, 0) == 3
    assert estimate_cost("gcp.gemini", "test-model-20260620-v2", 1_000_000, 0) == 5
    assert estimate_cost("google", "test-model:exact", 1_000_000, 0) == 6
    for model in ("test-model:free", "test-model-mini", "bad", "null", "bad-context"):
        assert estimate_cost("google", model, 1_000_000, 0) is None
    assert estimate_cost("gcp.vertex_ai", "test-model", 1_000_000, 0) is None
    assert estimate_cost(None, "anon", 1_000_000, 0) is None
    register_price("test-model", input_per_mtok=9, output_per_mtok=0)
    assert price_call("google", "test-model-20260620-v2", 1_000_000, 0) == (9, None, "registered")
    assert estimate_cost("google", "test-model:free", 1_000_000, 0) == 9


def test_default_lookup_cloud_candidates_and_cost_details():
    _set_default_prices(
        [
            default_entry("vendor.test-model-v2:0", "aws.bedrock"),
            default_entry("us.vendor.test-model-v2:0", "aws.bedrock", input_per_mtok=3),
            default_entry(
                provider="azure.ai.openai",
                tier_multipliers={"batch": 0.5},
                long_context={
                    "threshold_tokens": 900_000,
                    "input_per_mtok": 10,
                    "output_per_mtok": 8,
                    "cached_input_per_mtok": 2,
                    "cache_write_per_mtok": 4,
                    "cache_write_1h_per_mtok": 6,
                },
                server_tool_per_call={"web_search": 0.5},
            ),
        ]
    )
    rudderstack.ai.configure(azure_deployment_models={"alias": "test-model"})
    assert estimate_cost("aws.bedrock", "us.vendor.test-model-v2:0", 1_000_000, 0) == 3
    assert estimate_cost("aws.bedrock", "eu.vendor.test-model-v2:0", 1_000_000, 0) == 2
    assert price_call(
        "azure.ai.openai",
        "alias",
        1_000_000,
        1_000_000,
        200_000,
        400_000,
        200_000,
        service_tier="batch",
        server_tool_calls={"web_search": 2},
    ) == (8.2, 1, "default")


@pytest.mark.parametrize(
    ("prefer", "registered", "default", "fields", "expected"),
    [
        (True, True, False, {}, (0.007, "registered")),
        (False, True, False, {}, (0.5, "reported")),
        (True, False, False, {}, (0.5, "reported")),
        (True, False, True, {}, (0.5, "reported")),
        (True, True, False, {"input_tokens": 0, "output_tokens": 0}, (0.5, "reported")),
        (True, True, False, {"usage_known": False}, (0.5, "reported")),
        (True, True, False, {"error_type": "api_error"}, (0.007, "registered")),
        (True, True, False, {"error_type": "api_error", "cost_usd": None}, (None, None)),
        (True, False, True, {"error_type": "api_error"}, (0.5, "reported")),
        (True, True, False, {"error_type": "cancelled", "cost_usd": None}, (None, None)),
        (True, True, False, {"error_type": "cancelled"}, (0.5, "reported")),
    ],
)
def test_prefer_registered_prices(analytics, prefer, registered, default, fields, expected):
    credits = []
    rudderstack.ai.configure(
        prefer_registered_prices=prefer,
        emit_llm_calls=True,
        credits=lambda call: credits.append((call.cost_usd, call.cost_source)),
    )
    if registered:
        register_price("test-model", input_per_mtok=5, output_per_mtok=20)
    if default:
        _set_default_prices([default_entry()])
    usage = {"input_tokens": 1000, "output_tokens": 100, "cost_usd": 0.5, **fields}
    with rudderstack.ai.ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="test-model", **usage)
    call = analytics.one("ai_llm_response_received")["properties"]
    response = analytics.one("ai_response_received")["properties"]
    assert (call.get("cost_usd"), call.get("cost_source")) == expected
    assert (response.get("total_cost_usd"), response.get("total_cost_source")) == expected
    breakdown = response["usage_breakdown"][0]
    assert (breakdown.get("cost_usd"), breakdown.get("cost_source")) == expected
    assert credits == ([] if fields.get("error_type") or fields.get("usage_known") is False else [expected])


@pytest.mark.parametrize("span_first", [True, False])
@pytest.mark.parametrize(
    ("error_type", "span_cost", "wrapper_cost", "tokens", "expected"),
    [
        (None, 0.5, None, (1000, 100), (0.007, "registered")),
        (None, 0.5, None, (0, 0), (0.5, "reported")),
        ("api_error", None, 0.5, (1000, 100), (0.007, "registered")),
        ("api_error", None, None, (1000, 100), (None, None)),
    ],
)
def test_prefer_registered_prices_on_twins(
    analytics, span_first, error_type, span_cost, wrapper_cost, tokens, expected
):
    credits = []
    rudderstack.ai.configure(
        prefer_registered_prices=True,
        credits=lambda call: credits.append((call.cost_usd, call.cost_source)),
    )
    register_price("test-model", input_per_mtok=5, output_per_mtok=20)
    call = {"provider": "openai", "model": "test-model", "response_id": "twin"}
    span = {"from_span": True, "usage_known": False, "cost_usd": span_cost}
    input_tokens, output_tokens = tokens
    wrapper = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "error_type": error_type,
        "cost_usd": wrapper_cost,
    }
    if error_type and wrapper_cost is None:
        span.update(usage_known=True, input_tokens=input_tokens, output_tokens=output_tokens)
    with rudderstack.ai.ai_interaction(user_id="u") as interaction:
        for report in (span, wrapper) if span_first else (wrapper, span):
            interaction._record(**call, **report)
    response = analytics.one("ai_response_received")["properties"]
    assert response["llm_call_count"] == 1
    assert (response.get("total_cost_usd"), response.get("total_cost_source")) == expected
    breakdown = response["usage_breakdown"][0]
    assert (breakdown.get("cost_usd"), breakdown.get("cost_source")) == expected
    if error_type is None:
        assert credits[-1] == expected
    elif wrapper_cost is not None:
        assert credits == []


@pytest.mark.parametrize("span_first", [True, False], ids=["span-first", "wrapper-first"])
@pytest.mark.parametrize("scenario", ["cancelled", "zero-tokens", "dated-model", "missing-model"])
def test_prefer_registered_prices_rechecks_merged_twin(analytics, span_first, scenario):
    rudderstack.ai.configure(prefer_registered_prices=True, emit_llm_calls=True)
    dated_model = "test-model-2025-01-01"
    register_price(dated_model, input_per_mtok=5, output_per_mtok=0)
    _set_default_prices([default_entry()])
    span = {
        "model": dated_model,
        "from_span": True,
        "input_tokens": 1000,
        "cost_usd": 0.5,
    }
    wrapper = {"model": dated_model, "input_tokens": 1000}
    if scenario == "cancelled":
        wrapper.update(error_type="cancelled", usage_known=False, input_tokens=0)
    elif scenario == "zero-tokens":
        wrapper.update(input_tokens=0)
    elif scenario == "missing-model":
        wrapper.update(model=None)
    else:
        wrapper.update(model="test-model")

    first, second = (span, wrapper) if span_first else (wrapper, span)
    emits_after_merge = span_first or scenario == "cancelled"
    with rudderstack.ai.ai_interaction(user_id="u") as interaction:
        interaction._record(provider="openai", response_id="twin", started_ns=time.time_ns(), **first)
        assert len(analytics.named("ai_llm_response_received")) == (0 if emits_after_merge else 1)
        interaction._record(provider="openai", response_id="twin", started_ns=time.time_ns(), **second)
    expected = (0.005, "registered") if scenario == "missing-model" else (0.5, "reported")
    response = analytics.one("ai_response_received")["properties"]
    assert response["llm_call_count"] == 1
    assert (response["total_cost_usd"], response["total_cost_source"]) == expected
    breakdown = response["usage_breakdown"][0]
    assert breakdown["model"] == (first["model"] or second["model"])
    assert (breakdown["cost_usd"], breakdown["cost_source"]) == expected
    assert breakdown["input_tokens"] == (0 if scenario == "zero-tokens" else 1000)
    call = analytics.one("ai_llm_response_received")["properties"]
    if emits_after_merge:
        assert (call["model"], call["cost_usd"], call["cost_source"]) == (first["model"], *expected)


@pytest.mark.parametrize("span_first", [True, False], ids=["span-first", "wrapper-first"])
def test_prefer_registered_prices_uses_retained_failed_twin_usage(analytics, span_first):
    rudderstack.ai.configure(prefer_registered_prices=True, emit_llm_calls=True)
    register_price(
        "test-model",
        input_per_mtok=5,
        output_per_mtok=0,
        tier_multipliers={"fast": 2},
        server_tool_per_call={"web_search": 0.01},
    )
    span = {
        "from_span": True,
        "input_tokens": 10,
        "cost_usd": 0.5,
        "server_tool_calls": {"web_search": 1},
        "service_tier": "standard",
    }
    wrapper = {
        "input_tokens": 1000,
        "cost_usd": 0.6,
        "server_tool_calls": {"web_search": 2},
        "service_tier": "priority",
    }
    first, second = (span, wrapper) if span_first else (wrapper, span)
    with rudderstack.ai.ai_interaction(user_id="u") as interaction:
        for report in (first, second):
            interaction._record(
                provider="openai",
                model="test-model",
                response_id="twin",
                error_type="api_error",
                started_ns=time.time_ns(),
                **report,
            )

    cost, tokens, tools, fee = (0.01005, 10, 1, 0.01) if span_first else (0.03, 1000, 2, 0.02)
    response = analytics.one("ai_response_received")["properties"]
    assert response["llm_call_count"] == 1
    assert (response["total_cost_usd"], response["total_cost_source"]) == (cost, "registered")
    call = analytics.one("ai_llm_response_received")["properties"]
    records = [*response["usage_breakdown"], call] if span_first else response["usage_breakdown"]
    for record in records:
        assert (record["cost_usd"], record["cost_source"]) == (cost, "registered")
        assert record["input_tokens"] == tokens
        assert record["server_tool_call_count"] == tools
        assert record["server_tool_cost_usd"] == fee


@pytest.mark.parametrize("span_first", [True, False], ids=["span-first", "wrapper-first"])
def test_prefer_registered_prices_ignores_discarded_failed_twin_tier(analytics, span_first):
    rudderstack.ai.configure(prefer_registered_prices=True)
    register_price(
        "test-model",
        input_per_mtok=1.5,
        output_per_mtok=0,
        tier_multipliers={"fast": 2},
        server_tool_per_call={"web_search": 0.25},
    )
    span = {"from_span": True, "usage_known": False, "cost_usd": 0.5, "service_tier": "fast"}
    wrapper = {"input_tokens": 1_000_000, "cost_usd": 0.6, "server_tool_calls": {"web_search": 1}}
    with rudderstack.ai.ai_interaction(user_id="u") as interaction:
        for report in (span, wrapper) if span_first else (wrapper, span):
            interaction._record(
                provider="openai", model="test-model", response_id="twin", error_type="api_error", **report
            )

    response = analytics.one("ai_response_received")["properties"]
    assert response["llm_call_count"] == 1
    assert (response["total_cost_usd"], response["total_cost_source"]) == (1.75, "registered")
    usage = response["usage_breakdown"][0]
    assert (usage["cost_usd"], usage["service_tier"], usage["server_tool_cost_usd"]) == (1.75, "fast", 0.25)


@pytest.mark.parametrize("span_first", [True, False], ids=["span-first", "wrapper-first"])
@pytest.mark.parametrize("restore", [False, True], ids=["in-process", "json-restore"])
def test_prefer_registered_prices_keeps_twin_credits_consistent_after_pause(
    analytics, monkeypatch, span_first, restore
):
    rudderstack.ai.configure(
        prefer_registered_prices=True, credits=lambda call: 2 if call.service_tier == "fast" else 1
    )
    register_price("test-model", input_per_mtok=5, output_per_mtok=0, tier_multipliers={"fast": 2})
    interaction = rudderstack.ai.start_interaction(user_id="u")
    call = {"provider": "openai", "model": "test-model", "response_id": "twin"}
    send = interaction._send

    def during_pause(event, props, timestamp=None):
        if event == "ai_response_received" and props["response_status"] == "paused":
            span = {"from_span": True, "input_tokens": 1000}
            wrapper = {"usage_known": False, "cost_usd": 0.5, "service_tier": "priority"}
            for report in (span, wrapper) if span_first else (wrapper, span):
                interaction._record(**call, **report)
        return send(event, props, timestamp)

    monkeypatch.setattr(interaction, "_send", during_pause)
    snapshot = interaction.pause()
    if restore:
        interaction = rudderstack.ai.start_interaction(resume=json.loads(json.dumps(snapshot)))
    interaction.resume()
    assert not interaction.record_call(**call, agent_name="agent")
    interaction.end()

    response = analytics.named("ai_response_received")[-1]["properties"]
    assert response["llm_call_count"] == 1
    assert (response["total_cost_usd"], response["total_cost_source"], response["total_credits"]) == (
        0.005,
        "registered",
        2,
    )
    usage = response["usage_breakdown"][0]
    assert (usage["agent_name"], usage["service_tier"], usage["input_tokens"]) == ("agent", "fast", 1000)


def test_restore_prefer_registered_prices_with_option_off(analytics, monkeypatch):
    rudderstack.ai.configure(prefer_registered_prices=True)
    register_price("test-model", input_per_mtok=5, output_per_mtok=20)
    interaction = rudderstack.ai.start_interaction(user_id="u")
    track = analytics.client.track

    def during_pause(*args, **kwargs):
        track(*args, **kwargs)
        if kwargs["properties"].get("response_status") == "paused":
            interaction.record_call(
                provider="openai",
                model="test-model",
                input_tokens=1000,
                output_tokens=100,
                error_type="api_error",
                cost_usd=0.5,
            )

    with monkeypatch.context() as patch:
        patch.setattr(analytics.client, "track", during_pause)
        snapshot = interaction.pause()
    assert "reported_cost" not in snapshot["pending_calls"][0]
    rudderstack.ai.configure(prefer_registered_prices=False)
    rudderstack.ai.start_interaction(resume=json.loads(json.dumps(snapshot))).end()
    response = analytics.named("ai_response_received")[-1]["properties"]
    assert (response["total_cost_usd"], response["total_cost_source"]) == (0.007, "registered")
    breakdown = response["usage_breakdown"][0]
    assert (breakdown["cost_usd"], breakdown["cost_source"]) == (0.007, "registered")


def test_credits_hook_receives_each_cost_source(analytics):
    sources = []

    def credits(call):
        sources.append((call.cost_usd, call.cost_source))

    rudderstack.ai.configure(credits=credits, emit_llm_calls=True)
    _set_default_prices([default_entry()])
    with rudderstack.ai.ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="test-model", input_tokens=1_000_000)
        register_price("test-model", input_per_mtok=3, output_per_mtok=0)
        interaction.record_call(provider="openai", model="test-model", input_tokens=1_000_000)
        interaction.record_call(provider="openai", model="test-model", cost_usd=0)
        interaction.record_call(provider="openai", model="unknown")
        interaction.record_call(provider="openai", model="test-model", error_type="api_error")
    assert sources == [(2, "default"), (3, "registered"), (0, "reported"), (None, None)]
    calls = [event["properties"] for event in analytics.named("ai_llm_response_received")]
    assert [call.get("cost_source") for call in calls] == ["default", "registered", "reported", None, None]
    assert "total_cost_source" not in analytics.one("ai_response_received")["properties"]


@pytest.mark.parametrize("source", ["registered", "default"])
def test_breakdown_and_total_use_least_certain_priced_call(analytics, source):
    rudderstack.ai.configure(emit_llm_calls=True)
    _set_default_prices([default_entry()])
    if source == "registered":
        register_price("test-model", input_per_mtok=2, output_per_mtok=4)
    call = {"provider": "openai", "model": "test-model", "input_tokens": 1_000_000}
    with rudderstack.ai.ai_interaction(user_id="u") as interaction:
        interaction.record_call(**call, cost_usd=3, error_type="api_error")
        interaction.record_call(**call)
        interaction.record_call(**call, error_type="cancelled")
    reported, estimated, cancelled = analytics.named("ai_llm_response_received")
    assert reported["properties"]["cost_source"] == "reported"
    assert estimated["properties"]["cost_source"] == source
    assert "cost_source" not in cancelled["properties"]
    props = analytics.one("ai_response_received")["properties"]
    assert props["total_cost_usd"] == props["usage_breakdown"][0]["cost_usd"] == 5
    assert props["total_cost_source"] == props["usage_breakdown"][0]["cost_source"] == source


@pytest.mark.parametrize("span_first", [False, True])
@pytest.mark.parametrize("registered", [False, True])
@pytest.mark.parametrize("wrapper_usage", [False, True])
@pytest.mark.parametrize("span_reports_cost", [False, True])
def test_reported_twin_wins_over_estimates_with_credits(
    analytics, span_first, registered, wrapper_usage, span_reports_cost
):
    _set_default_prices([default_entry()])
    if registered:
        register_price("test-model", input_per_mtok=3, output_per_mtok=0)
    rudderstack.ai.configure(credits=lambda call: call.input_tokens if call.cost_source == "reported" else 1)
    call = {"provider": "openai", "model": "test-model", "started_ns": 100, "ended_ns": 200}
    with rudderstack.ai.ai_interaction(user_id="u") as interaction:
        span = {"from_span": True, "cost_usd": 0 if span_reports_cost else None, "input_tokens": 10}
        wrapper = {
            "usage_known": wrapper_usage,
            "input_tokens": 1000 if wrapper_usage else 0,
            "cost_usd": None if span_reports_cost else 0,
        }
        for report in (span, wrapper) if span_first else (wrapper, span):
            interaction._record(**call, **report)
    props = analytics.one("ai_response_received")["properties"]
    assert props["total_cost_source"] == props["usage_breakdown"][0]["cost_source"] == "reported"
    assert props["total_cost_usd"] == 0
    assert props["total_credits"] == props["total_input_tokens"] == (1000 if wrapper_usage else 10)


def test_reentrant_reported_twin_keeps_its_credits(analytics):
    _set_default_prices([default_entry()])
    call = {"provider": "openai", "model": "test-model", "response_id": "twin"}
    with rudderstack.ai.ai_interaction(user_id="u") as interaction:

        def credits(basis):
            if basis.cost_source == "default":
                interaction._record(**call, from_span=True, cost_usd=7)
            return basis.cost_usd

        rudderstack.ai.configure(credits=credits)
        interaction.record_call(**call, input_tokens=1_000_000)
    props = analytics.one("ai_response_received")["properties"]
    assert props["total_cost_source"] == "reported"
    assert props["total_cost_usd"] == props["total_credits"] == 7


def test_exact_and_versioned_names_match_case_insensitively():
    register_price("gpt-4", input_per_mtok=1, output_per_mtok=1)
    register_price("gpt-4o", input_per_mtok=2, output_per_mtok=2)
    register_price("gpt-4o-mini", input_per_mtok=3, output_per_mtok=3)
    assert lookup_price("openai", "gpt-4o-2024-08-06").input_per_mtok == 2
    assert lookup_price("openai", "GPT-4o-mini").input_per_mtok == 3
    assert lookup_price("openai", "gpt-4-turbo") is None


def test_provider_specific_beats_any_provider_and_other_providers_do_not_match():
    register_price("m", input_per_mtok=1, output_per_mtok=1)
    register_price("m", input_per_mtok=5, output_per_mtok=5, provider="Azure.AI.OpenAI")
    register_price("x", input_per_mtok=9, output_per_mtok=9, provider="acme")
    assert lookup_price("azure.ai.openai", "m").input_per_mtok == 5
    assert lookup_price("openai", "m").input_per_mtok == 1
    assert lookup_price("openai", "x") is None


def test_gemini_api_and_vertex_are_priced_separately_each_shared_with_langchains_label():
    register_price("gemini-2.5-flash", input_per_mtok=1, output_per_mtok=2, provider="google")
    for provider in ("google", "gcp.gemini"):
        assert lookup_price(provider, "gemini-2.5-flash-001").output_per_mtok == 2
    for provider in ("google.vertex", "gcp.vertex_ai", "openai"):
        assert lookup_price(provider, "gemini-2.5-flash-001") is None
    register_price("gemini-2.5-flash", input_per_mtok=3, output_per_mtok=6, provider="gcp.vertex_ai")
    assert lookup_price("google.vertex", "gemini-2.5-flash").output_per_mtok == 6
    assert lookup_price("google", "gemini-2.5-flash").output_per_mtok == 2
    # The call's own provider beats its alias.
    register_price("gemini-2.5-flash", input_per_mtok=3, output_per_mtok=4, provider="gcp.gemini")
    assert lookup_price("gcp.gemini", "gemini-2.5-flash").output_per_mtok == 4
    assert lookup_price("google", "gemini-2.5-flash").output_per_mtok == 2


def test_no_model_or_no_price_is_none():
    assert lookup_price("openai", None) is None
    assert estimate_cost("openai", "unknown", 10, 10) is None


def test_cached_and_cache_write_rates_default_to_input_rate():
    register_price("m", input_per_mtok=2, output_per_mtok=4)
    # 1M total input of which 0.5M cached and 0.25M cache writes, all at the input rate
    assert estimate_cost(None, "m", 1_000_000, 1_000_000, 500_000, 250_000) == 6.0


@pytest.mark.parametrize("bad", [-1.0, math.nan, math.inf, -math.inf])
@pytest.mark.parametrize(
    "field", ["input_per_mtok", "output_per_mtok", "cached_input_per_mtok", "cache_write_per_mtok"]
)
def test_invalid_rates_are_rejected(field, bad):
    rates = {"input_per_mtok": 1.0, "output_per_mtok": 1.0, field: bad}
    with pytest.raises(ValueError, match=field):
        register_price("m", **rates)
    assert lookup_price(None, "m") is None


def test_empty_model_is_rejected():
    with pytest.raises(ValueError, match="model"):
        register_price("", input_per_mtok=1, output_per_mtok=1)


@pytest.mark.parametrize(("tokens", "cost"), [(1, 8e-8), (21, 1.58e-6), (3, 2.3e-7)])
def test_costs_round_half_up_like_node(tokens, cost):
    """Math.round(n * 1e8) / 1e8, not banker's rounding: both SDKs send the same number."""
    register_price("m", input_per_mtok=0.075, output_per_mtok=0)
    assert estimate_cost(None, "m", tokens, 0) == cost


def test_round_half_up_vectors():
    from rudderstack.ai._pricing import round_half_up

    assert [round_half_up(x) for x in (0.5, 1.5, 2.5, 2.4999, 0.0)] == [1, 2, 3, 2, 0]


@pytest.mark.parametrize(
    ("registered", "model", "matches"),
    [
        ("gpt-4o", "gpt-4o", True),
        ("gpt-4o", "gpt-4o-2024-08-06", True),
        ("gpt-4o", "gpt-4o-mini", False),
        ("gpt-4.1", "gpt-4.1-nano", False),
        ("o1", "o1-mini", False),
        ("claude-sonnet-4", "claude-sonnet-4-5", False),
        ("claude-3-5-sonnet", "claude-3-5-sonnet-v2@20241022", True),
        ("anthropic.claude-3-5-sonnet-20240620", "anthropic.claude-3-5-sonnet-20240620-v1:0", True),
        ("gpt-4", "gpt-4-0613", True),
        ("gemini-1.5-pro", "gemini-1.5-pro-002", True),
        ("claude-haiku-4-5", "claude-haiku-4-5-20251001", True),
        ("gpt-4o", "gpt-4o-latest", True),
        ("gpt-4o", "gpt-4o:ft-acme", True),
        ("gpt-4", "gpt-4-turbo", False),
    ],
)
def test_a_price_covers_versions_of_its_model_never_other_models(registered, model, matches):
    register_price(registered, input_per_mtok=1, output_per_mtok=1)
    assert (lookup_price("openai", model) is not None) is matches


@pytest.mark.parametrize(
    ("requested", "served", "routed"),
    [
        ("gpt-4o", "gpt-4o-2024-08-06", None),
        ("openai/gpt-4o", "openai/gpt-4o-mini", "openai/gpt-4o"),
        ("gpt-4", "gpt-4-turbo", "gpt-4"),
        ("claude-sonnet-4", "claude-sonnet-4-5", "claude-sonnet-4"),
        ("anthropic/claude-3-5-sonnet", "anthropic/claude-3-5-sonnet-v2@20241022", None),
    ],
)
def test_routed_model_suppresses_only_version_suffixes_not_family_changes(requested, served, routed):
    assert routed_model(requested, served) == routed


def test_vendor_prefixed_models_match_bare_prices_without_overmatching():
    register_price("gpt-4o", input_per_mtok=1, output_per_mtok=1)
    register_price("gpt-4o-2024-08-06", input_per_mtok=2, output_per_mtok=2)
    assert lookup_price("openai", "openai/gpt-4o").input_per_mtok == 1
    assert lookup_price("openai", "openai/gpt-4o-2024-08-06-v1").input_per_mtok == 2
    assert lookup_price("openai", "openai/gpt-4o-mini") is None
    assert lookup_price("openai", "accounts/fireworks/models/gpt-4o").input_per_mtok == 1  # last segment


def test_vendor_prefixed_models_match_provider_specific_bare_prices():
    register_price("claude-sonnet-4", input_per_mtok=1, output_per_mtok=1)
    register_price("claude-sonnet-4", input_per_mtok=3, output_per_mtok=3, provider="anthropic")
    assert lookup_price("anthropic", "anthropic/claude-sonnet-4").input_per_mtok == 3


def test_the_longest_matching_name_wins():
    register_price("gpt-4o", input_per_mtok=1, output_per_mtok=1)
    register_price("gpt-4o-2024-08-06", input_per_mtok=2, output_per_mtok=2)
    assert lookup_price(None, "gpt-4o-2024-08-06-v1").input_per_mtok == 2


@pytest.mark.parametrize("prefix", ["", "us.", "us-gov.", "eu.", "apac.", "jp.", "au.", "in.", "global."])
def test_bedrock_ids_match_the_base_model(prefix):
    register_price("claude-sonnet-4-5", input_per_mtok=3, output_per_mtok=15)
    model = f"{prefix}anthropic.claude-sonnet-4-5-20250929-v2:0"
    assert lookup_price("aws.bedrock", model).input_per_mtok == 3


def test_vertex_revision_matches_the_base_model_without_overmatching():
    register_price("claude-sonnet-4", input_per_mtok=3, output_per_mtok=15)
    assert lookup_price("gcp.vertex_ai", "claude-sonnet-4@20250929").input_per_mtok == 3
    assert lookup_price("gcp.vertex_ai", "claude-sonnet-4-5@20250929") is None


def test_cloud_normalisation_preserves_provider_specific_precedence():
    register_price("claude-sonnet-4-5", input_per_mtok=1, output_per_mtok=1)
    register_price("claude-sonnet-4-5", input_per_mtok=2, output_per_mtok=2, provider="aws.bedrock")
    price = lookup_price("aws.bedrock", "us.anthropic.claude-sonnet-4-5-20250929-v2:0")
    assert price.input_per_mtok == 2


def test_azure_deployment_mapping_prices_only_azure_calls():
    register_price("gpt-4o", input_per_mtok=2, output_per_mtok=8)
    rudderstack.ai.configure(azure_deployment_models={"Support-Prod": "GPT-4o"})
    assert lookup_price("Azure.AI.OpenAI", "support-prod").input_per_mtok == 2
    assert lookup_price("openai", "support-prod") is None


def test_azure_deployment_mapping_replaces_and_clears():
    register_price("gpt-4o", input_per_mtok=2, output_per_mtok=8)
    register_price("gpt-4.1", input_per_mtok=3, output_per_mtok=8)
    rudderstack.ai.configure(azure_deployment_models={"a": "gpt-4o"})
    rudderstack.ai.configure(azure_deployment_models={"b": "gpt-4.1"})
    assert lookup_price("azure.ai.openai", "a") is None
    assert lookup_price("azure.ai.openai", "b").input_per_mtok == 3
    rudderstack.ai.configure(capture_content=False)  # not passed: unchanged
    assert lookup_price("azure.ai.openai", "b") is not None
    rudderstack.ai.configure(azure_deployment_models={})
    assert lookup_price("azure.ai.openai", "b") is None
    rudderstack.ai.configure(azure_deployment_models={"b": "gpt-4.1"})
    rudderstack.ai.configure(azure_deployment_models=None)
    assert lookup_price("azure.ai.openai", "b") is None


def test_clear_prices_keeps_the_azure_deployment_mapping():
    rudderstack.ai.configure(azure_deployment_models={"support-prod": "gpt-4o"})
    clear_prices()
    register_price("gpt-4o", input_per_mtok=2, output_per_mtok=8)
    assert lookup_price("azure.ai.openai", "support-prod") is not None


@pytest.mark.parametrize("mapping", [{"": "gpt-4o"}, {"d": ""}, {"d": 4}, {1: "gpt-4o"}, ["d"]])
def test_invalid_azure_deployment_mapping_changes_nothing(mapping):
    rudderstack.ai.configure(azure_deployment_models={"keep": "gpt-4o"}, capture_content=False)
    with pytest.raises(TypeError):
        rudderstack.ai.configure(azure_deployment_models=mapping, capture_content=True)
    assert rudderstack.ai._core._config.capture_content is False  # validated before any change
    register_price("gpt-4o", input_per_mtok=2, output_per_mtok=8)
    assert lookup_price("azure.ai.openai", "keep") is not None


def test_one_hour_cache_writes_have_their_own_rate():
    register_price(
        "m", input_per_mtok=1, output_per_mtok=0, cache_write_per_mtok=2, cache_write_1h_per_mtok=4
    )
    # 1M cache writes, 0.25M of them for one hour; no uncached input
    assert estimate_cost(None, "m", 1_000_000, 0, 0, 1_000_000, 250_000) == 0.75 * 2 + 0.25 * 4
    register_price("n", input_per_mtok=1, output_per_mtok=0, cache_write_per_mtok=2)
    assert estimate_cost(None, "n", 1_000_000, 0, 0, 1_000_000, 250_000) == 2.0  # defaults to the write rate
