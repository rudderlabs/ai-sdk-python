"""The provider alias table shared with the Node.js SDK (spec/fixtures/providers-v0.1.json)."""

import json
from pathlib import Path

import pytest

from rudderstack.ai._providers import (
    PROVIDER_ALIASES,
    ROUTERS,
    normalize_provider,
    reported_cost,
    routed_model,
    router_vendor,
)

FIXTURE = json.loads((Path(__file__).parents[1] / "spec" / "fixtures" / "providers-v0.1.json").read_text())


def test_the_table_is_the_shared_fixture():
    assert FIXTURE["aliases"] == PROVIDER_ALIASES
    assert set(FIXTURE["routers"]) == ROUTERS


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: repr(c["input"]))
def test_shared_cases(case):
    assert normalize_provider(case["input"]) == case["expected"]


@pytest.mark.parametrize("case", FIXTURE["router_cases"], ids=lambda c: f"{c['provider']}:{c['model']}")
def test_shared_router_cases(case):
    assert router_vendor(case["provider"], case["model"]) == case["expected"]


@pytest.mark.parametrize(
    "case", FIXTURE["requested_model_cases"], ids=lambda c: f"{c['requested']}:{c['served']}"
)
def test_shared_requested_model_cases(case):
    assert routed_model(case["requested"], case["served"]) == case["expected"]


@pytest.mark.parametrize(
    ("provider", "model", "expected"),
    [
        ("openrouter", "anthropic/claude-sonnet-4.5", "anthropic"),
        ("litellm", "bedrock/anthropic.claude-sonnet-4-5", "aws.bedrock"),
        ("gateway", "google/gemini-2.5-flash", "google"),  # an emitted value, never renamed
        ("litellm", "fast", "litellm"),  # an alias without a vendor keeps the router's name
        ("openai", "anthropic/claude", "openai"),  # only routers take the model's vendor
        ("OpenRouter", "openai/gpt-4o", "openai"),
    ],
)
def test_a_router_reports_the_vendor_of_its_prefixed_model(provider, model, expected):
    assert router_vendor(provider, model) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0, 0.0), (0.0123, 0.0123), ("1.5e-05", 1.5e-05), (" 0.42 ", 0.42), ("0", 0.0)]
    + [(v, None) for v in (None, "", " ", "n/a", "-1", -1, "nan", "inf", float("inf"), True, "1_0", [])],
)
def test_reported_cost(value, expected):
    assert reported_cost(value) == expected
