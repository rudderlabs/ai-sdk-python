import asyncio

import pytest

import rudderstack.ai
from rudderstack.ai import ai_interaction


def _classify(_turn):
    return {"intent": "support", "outcome": "answered"}


def test_sync_lambda_boundary_flushes_response_and_classification(analytics):
    rudderstack.ai.configure(classifier={"classify": _classify})

    def handler():
        try:
            with ai_interaction(user_id="u", prompt_text="hi") as interaction:
                interaction.record_call(provider="openai", model="gpt-4.1", input_tokens=2, output_tokens=1)
                interaction.end(response_text="hello")
        finally:
            assert rudderstack.ai.flush()

    handler()
    assert analytics.names() == [
        "ai_user_prompt_created",
        "ai_response_received",
        "ai_interaction_classified",
    ]


def test_sync_lambda_boundary_flushes_provider_exception(analytics):
    rudderstack.ai.configure(classifier={"classify": _classify})

    def handler():
        try:
            with ai_interaction(user_id="u", prompt_text="hi") as interaction:
                interaction.record_call(provider="openai", model="gpt-4.1", error_type="rate_limit")
                raise RuntimeError("provider failed")
        finally:
            assert rudderstack.ai.flush()

    with pytest.raises(RuntimeError):
        handler()
    assert analytics.names() == [
        "ai_user_prompt_created",
        "ai_response_received",
        "ai_interaction_classified",
    ]
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "error"


async def test_async_lambda_boundary_aflushes_response_and_classification(analytics):
    async def classify(_turn):
        await asyncio.sleep(0)
        return {"intent": "support", "outcome": "answered"}

    rudderstack.ai.configure(classifier={"classify": classify})

    async def handler():
        try:
            with ai_interaction(user_id="u", prompt_text="hi") as interaction:
                interaction.record_call(provider="openai", model="gpt-4.1", input_tokens=2, output_tokens=1)
                interaction.end(response_text="hello")
        finally:
            assert await rudderstack.ai.aflush()

    await handler()
    assert analytics.names() == [
        "ai_user_prompt_created",
        "ai_response_received",
        "ai_interaction_classified",
    ]


async def test_async_lambda_boundary_aflushes_provider_exception(analytics):
    async def classify(_turn):
        await asyncio.sleep(0)
        return {"intent": "support", "outcome": "answered"}

    rudderstack.ai.configure(classifier={"classify": classify})

    async def handler():
        try:
            with ai_interaction(user_id="u", prompt_text="hi") as interaction:
                interaction.record_call(provider="openai", model="gpt-4.1", error_type="rate_limit")
                raise RuntimeError("provider failed")
        finally:
            assert await rudderstack.ai.aflush()

    with pytest.raises(RuntimeError):
        await handler()
    assert analytics.names() == [
        "ai_user_prompt_created",
        "ai_response_received",
        "ai_interaction_classified",
    ]
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "error"
