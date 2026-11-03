"""Public error categories, using the same fixture as the Node SDK."""

import asyncio
import json
from pathlib import Path

import pytest

from rudderstack.ai import ai_interaction, classify_error

CASES = json.loads((Path(__file__).parents[1] / "spec/fixtures/classify-errors-v0.1.json").read_text())[
    "cases"
]


def exception(fields):
    name = fields.get("name", "Error")
    if name == "APIError":
        import httpx
        from openai import APIError

        error = APIError(
            fields.get("message", "failure"), request=httpx.Request("GET", "https://example.test"), body=None
        )
    else:
        error = type(name, (Exception,), {})(fields.get("message", "failure"))
    for key, value in fields.items():
        if key not in {"name", "message", "cause", "lastError"}:
            setattr(error, key, value)
    if "cause" in fields:
        error.__cause__ = exception(fields["cause"])
    if "lastError" in fields:
        error.lastError = exception(fields["lastError"])
    return error


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_classify_error_matches_recorded_error_table(analytics, case):
    error = exception(case["error"])
    assert classify_error(error) == case["expected"]
    with pytest.raises(type(error)), ai_interaction(user_id="u"):
        raise error
    assert analytics.one("ai_response_received")["properties"]["error_type"] == case["expected"]


@pytest.mark.parametrize(
    "error", [TimeoutError(), asyncio.CancelledError(), GeneratorExit(), KeyboardInterrupt()]
)
def test_classify_error_builtin_exceptions(error):
    assert classify_error(error) == ("timeout" if isinstance(error, TimeoutError) else "cancelled")


def test_classify_error_follows_cause():
    error = RuntimeError("retry exhausted")
    error.__cause__ = type("RateLimitError", (Exception,), {})()
    assert classify_error(error) == "rate_limit"


@pytest.mark.parametrize("link", ["__cause__", "lastError"])
@pytest.mark.parametrize("depth", [99, 100])
def test_classify_error_chain_limit(link, depth):
    error = type("RateLimitError", (Exception,), {})()
    for _ in range(depth):
        wrapper = RuntimeError("retry")
        setattr(wrapper, link, error)
        error = wrapper
    assert classify_error(error) == ("rate_limit" if depth == 99 else "app_error")


def test_classify_error_is_public():
    import rudderstack.ai

    assert "classify_error" in rudderstack.ai.__all__


@pytest.mark.parametrize(
    "error",
    [
        OSError(5, "I/O error"),
        FileNotFoundError(2, "missing"),
        TypeError("invalid argument"),
        ValueError("bad value"),
        RuntimeError("failure"),
    ],
)
@pytest.mark.parametrize("code", [None, "ENOENT", "ERR_INVALID_ARG_TYPE", "runtime_failure", 123])
def test_native_runtime_errors_stay_app_error(analytics, error, code):
    if code is not None:
        error.code = code
    assert classify_error(error) == "app_error"
    with pytest.raises(type(error)), ai_interaction(user_id="u"):
        raise error
    assert analytics.one("ai_response_received")["properties"]["error_type"] == "app_error"
