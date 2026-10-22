import math

import pytest

import rudderstack.ai
from rudderstack.ai._pricing import clear_prices, estimate_cost, lookup_price, register_price
from rudderstack.ai._providers import routed_model


def setup_function():
    clear_prices()
    rudderstack.ai.configure(azure_deployment_models=None)


def teardown_function():
    clear_prices()
    rudderstack.ai.configure(azure_deployment_models=None, capture_content=False)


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
