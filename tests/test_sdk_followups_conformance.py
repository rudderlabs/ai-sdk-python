"""The SDK-5591 follow-up scenarios of spec/fixtures/sdk-followups-v0.1.json, shared with Node.js."""

from __future__ import annotations

import json
import pathlib
import uuid
from typing import Any

import anthropic
import openai
import pytest
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from mock_server import _sse
from rudderstack.ai import ai_interaction, clear_prices, register_price
from rudderstack.ai._pricing import lookup_price
from rudderstack.ai.anthropic import wrap_anthropic
from rudderstack.ai.langchain import RudderStackCallbackHandler
from rudderstack.ai.openai import wrap_openai

FIXTURE = pathlib.Path(__file__).resolve().parents[1] / "spec" / "fixtures" / "sdk-followups-v0.1.json"
VECTORS = json.loads(FIXTURE.read_text())


@pytest.mark.parametrize("vector", VECTORS["gemini_provider_pricing"], ids=lambda v: v["name"])
def test_gemini_provider_labels_share_google_prices(vector):
    clear_prices()
    try:
        register_price(
            "gemini-2.5-flash", input_per_mtok=1, output_per_mtok=2, provider=vector["registered_provider"]
        )
        assert (lookup_price(vector["emitted_provider"], "gemini-2.5-flash") is not None) is vector[
            "price_applies"
        ]
    finally:
        clear_prices()


class _Gemini(GenericFakeChatModel):
    def _get_ls_params(self, stop: Any = None, **kwargs: Any) -> Any:
        return {**super()._get_ls_params(stop=stop, **kwargs), "ls_provider": "google_genai"}


def test_langchain_gemini_thinking_tokens(analytics):
    # langchain-google-genai's output_tokens already include the thinking tokens: counted once.
    usage = VECTORS["gemini_thinking"]["usage"]
    reply = AIMessage(
        content="ok",
        usage_metadata={
            "input_tokens": usage["input"],
            "output_tokens": usage["output"],
            "total_tokens": usage["total"],
            "output_token_details": {"reasoning": usage["reasoning"]},
        },
        response_metadata={"model_name": "gemini-2.5-flash"},
    )
    _Gemini(messages=iter([reply])).invoke(
        "q", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}}
    )
    p = analytics.one("ai_response_received")["properties"]
    assert p["primary_provider"] == "gcp.gemini"
    assert (p["total_input_tokens"], p["total_output_tokens"]) == (usage["input"], usage["output"])
    assert (p["total_reasoning_tokens"], p["total_tokens"]) == (usage["reasoning"], usage["total"])


def test_late_langchain_callbacks_open_no_interaction(analytics):
    handler = RudderStackCallbackHandler()
    parent = uuid.uuid4()
    handler.on_chain_start({}, {}, run_id=parent, metadata={"user_id": "u"})
    handler.on_chain_end({}, run_id=parent)
    before = len(analytics.named("ai_response_received"))
    child = uuid.uuid4()
    handler.on_chat_model_start(
        {}, [[]], run_id=child, parent_run_id=parent, metadata={"ls_provider": "openai"}
    )
    handler.on_llm_end(type("Result", (), {"generations": [], "llm_output": None})(), run_id=child)
    chain = uuid.uuid4()
    handler.on_chain_start({}, {}, run_id=chain, parent_run_id=parent)
    handler.on_chain_end({}, run_id=chain)
    expected = before + VECTORS["late_callbacks"]["expected_new_interactions"]
    assert len(analytics.named("ai_response_received")) == expected


def _anthropic_stream(usage: dict[str, int]) -> str:
    """message_start and message_delta, then EOF: no message_stop."""
    written = usage.get("cache_write", 0)
    message = {
        "id": "msg-truncated",
        "type": "message",
        "role": "assistant",
        "model": "claude-test",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage["input"] - written - usage["cached"],
            "cache_creation_input_tokens": written,
            "cache_read_input_tokens": usage["cached"],
            "output_tokens": 1,
        },
    }
    return _sse(
        [
            ("message_start", {"type": "message_start", "message": message}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": usage["output"]},
                },
            ),
        ]
    )


def _responses_stream(usage: dict[str, int]) -> str:
    """response.created carrying usage, then EOF: no terminal event."""
    response = {
        "id": "resp-truncated",
        "object": "response",
        "created_at": 1,
        "model": "gpt-4.1",
        "status": "in_progress",
        "output": [],
        "usage": {
            "input_tokens": usage["input"],
            "output_tokens": usage["output"],
            "total_tokens": usage["input"] + usage["output"],
            "input_tokens_details": {"cached_tokens": usage["cached"]},
            "output_tokens_details": {"reasoning_tokens": usage.get("reasoning", 0)},
        },
    }
    return _sse([("response.created", {"type": "response.created", "response": response})])


@pytest.mark.parametrize("vector", VECTORS["truncated_streams"], ids=lambda v: v["name"])
def test_truncated_streams_keep_partial_usage(analytics, server, vector):
    register_price("claude-test", input_per_mtok=3, output_per_mtok=15, cache_write_per_mtok=3.75)
    register_price("gpt-4.1", input_per_mtok=2, output_per_mtok=8)
    usage = vector["usage"]
    with ai_interaction(user_id="u"):
        if vector["provider"] == "anthropic":
            server.script("messages", {"sse": _anthropic_stream(usage)})
            client = wrap_anthropic(anthropic.Anthropic(api_key="test", base_url=server.url, max_retries=0))
            list(client.messages.create(model="claude-test", max_tokens=10, messages=[], stream=True))
        else:
            server.script("responses", {"sse": _responses_stream(usage)})
            client = wrap_openai(openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0))
            list(client.responses.create(model="gpt-4.1", input="hi", stream=True))
    p = analytics.one("ai_response_received")["properties"]
    assert (p["response_status"], p["error_type"]) == (vector["status"], vector["error_type"])
    assert (p["total_input_tokens"], p["total_output_tokens"]) == (usage["input"], usage["output"])
    assert p["total_cached_input_tokens"] == usage["cached"]
    if "cache_write" in usage:
        assert p.get("total_cache_write_tokens", 0) == usage["cache_write"]
    if "reasoning" in usage:
        assert p.get("total_reasoning_tokens", 0) == usage["reasoning"]
    assert ("total_cost_usd" in p) is vector["priced"]
