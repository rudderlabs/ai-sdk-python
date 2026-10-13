import math

import pytest

from rudderstack.ai._pricing import clear_prices, estimate_cost, lookup_price, register_price


def setup_function():
    clear_prices()


def teardown_function():
    clear_prices()


def test_longest_prefix_and_exact_match_win():
    register_price("gpt-4", input_per_mtok=1, output_per_mtok=1)
    register_price("gpt-4o", input_per_mtok=2, output_per_mtok=2)
    register_price("gpt-4o-mini", input_per_mtok=3, output_per_mtok=3)
    assert lookup_price("openai", "gpt-4o-2024-08-06").input_per_mtok == 2
    assert lookup_price("openai", "GPT-4o-mini").input_per_mtok == 3
    assert lookup_price("openai", "gpt-4-turbo").input_per_mtok == 1


def test_provider_specific_beats_any_provider_and_other_providers_do_not_match():
    register_price("m", input_per_mtok=1, output_per_mtok=1)
    register_price("m", input_per_mtok=5, output_per_mtok=5, provider="Azure.AI.OpenAI")
    register_price("x", input_per_mtok=9, output_per_mtok=9, provider="acme")
    assert lookup_price("azure.ai.openai", "m").input_per_mtok == 5
    assert lookup_price("openai", "m").input_per_mtok == 1
    assert lookup_price("openai", "x") is None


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
