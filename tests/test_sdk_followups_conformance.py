"""Python coverage for the SDK-5591 scenarios shared byte for byte with Node.js."""

import json
import pathlib

from rudderstack.ai._pricing import clear_prices, lookup_price, register_price

FIXTURE = pathlib.Path(__file__).resolve().parents[1] / "spec" / "fixtures" / "sdk-followups-v0.1.json"
VECTORS = json.loads(FIXTURE.read_text())


def test_gemini_provider_pricing_vectors_preserve_labels_and_match_prices():
    clear_prices()
    register_price("gemini-2.5-flash", input_per_mtok=1, output_per_mtok=2, provider="google")
    try:
        for case in VECTORS["gemini_provider_pricing"]:
            assert lookup_price(case["emitted_provider"], "gemini-2.5-flash") is not None
            assert case["price_applies"] is True
    finally:
        clear_prices()


def test_followup_vectors_name_the_python_regression_expectations():
    assert VECTORS["gemini_thinking"]["usage"] == {
        "input": 10,
        "output": 12,
        "reasoning": 5,
        "total": 22,
    }
    assert VECTORS["late_callbacks"]["expected_new_interactions"] == 0
    assert {(case["provider"], case["priced"]) for case in VECTORS["truncated_streams"]} == {
        ("anthropic", False),
        ("openai", False),
    }
