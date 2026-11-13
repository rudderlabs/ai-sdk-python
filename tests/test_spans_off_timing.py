"""Spans-off wrappers preserve immediate product-call publication."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

import rudderstack.ai as ai
from rudderstack.ai.anthropic import wrap_anthropic
from rudderstack.ai.bedrock import wrap_bedrock
from rudderstack.ai.google_genai import wrap_google_genai
from rudderstack.ai.openai import wrap_openai


@pytest.mark.parametrize(
    ("provider", "async_call"),
    [
        (p, a)
        for p in ("openai", "responses", "anthropic", "bedrock", "google")
        for a in (False, True)
        if p != "bedrock" or not a
    ],
)
async def test_failed_wrapper_emits_call_before_end(analytics: Any, provider: str, async_call: bool) -> None:
    ai.configure(emit_llm_calls=True, emit_spans=False)
    error = ValueError("provider failure")

    def fail(**kwargs: Any) -> Any:
        raise error

    async def afail(**kwargs: Any) -> Any:
        fail(**kwargs)

    original = afail if async_call else fail
    if provider in ("openai", "responses"):
        methods = SimpleNamespace(create=original)
        wrapped = wrap_openai(SimpleNamespace(chat=SimpleNamespace(completions=methods), responses=methods))
        call = (wrapped.responses if provider == "responses" else wrapped.chat.completions).create
    elif provider == "anthropic":
        call = wrap_anthropic(SimpleNamespace(messages=SimpleNamespace(create=original))).messages.create
    elif provider == "bedrock":
        call = wrap_bedrock(SimpleNamespace(converse=original)).converse
    else:
        call = wrap_google_genai(
            SimpleNamespace(models=SimpleNamespace(generate_content=original))
        ).models.generate_content

    with ai.ai_interaction(user_id="u", emit_prompt=False) as owner:
        if async_call:
            with pytest.raises(ValueError, match="provider failure") as caught:
                await call(model="m")
        else:
            with pytest.raises(ValueError, match="provider failure") as caught:
                call(model="m")
        assert caught.value is error
        assert analytics.names() == ["ai_llm_response_received"]
        assert analytics.one("ai_llm_response_received")["properties"]["error_type"] == "api_error"

        # A failed call must not hold subsequent successful calls behind it either.
        owner.record_call(provider="openai", model="m", input_tokens=1, output_tokens=1)
        assert analytics.names() == ["ai_llm_response_received", "ai_llm_response_received"]

    assert analytics.names() == [
        "ai_llm_response_received",
        "ai_llm_response_received",
        "ai_response_received",
    ]
