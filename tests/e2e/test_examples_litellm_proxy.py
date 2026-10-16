"""The LiteLLM proxy example: wrap_openai(provider="litellm") against a replayed proxy response.

``-m e2e`` replays spec/fixtures/cassettes/examples/node-litellm-proxy.json (shared with the Node.js SDK's
examples/litellm-proxy): one call to a model group the proxy failed over, named by its
``x-litellm-model-name`` header and priced by its ``x-litellm-response-cost``.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from test_examples import ANONYMOUS_ID, assert_valid
from test_examples_openai_providers import provider_error, replayed

from assert_events import assert_cassette_events
from mock_server import RATE_LIMITED, MockServer

ANSWER = ["ai_user_prompt_created", "ai_response_received"]


@pytest.fixture(scope="module")
def data_plane() -> Iterator[MockServer]:
    with MockServer() as server:
        yield server


def proxy_env(server: MockServer) -> dict[str, str]:
    """The mock as the proxy, asked for the example's default model group."""
    return {"LITELLM_BASE_URL": server.openai_base_url, "LITELLM_MODEL": "unavailable-model"}


@pytest.mark.e2e
def test_litellm_proxy(data_plane):
    """The fallback the proxy served is one call, from the served deployment, at the proxy's cost."""
    events, cassette, requests = replayed(
        data_plane, "litellm-proxy", "node-litellm-proxy", 2, proxy_env(data_plane)
    )
    assert [e["event"] for e in events] == ANSWER
    assert_valid(events, "openai")
    assert all(e["anonymousId"] == ANONYMOUS_ID for e in events)
    # x-litellm-model-name: openai/qwen3:1.7b, reported under its vendor prefix.
    assert_cassette_events(events, cassette, "openai")
    answer = events[1]["properties"]
    assert (answer["llm_call_count"], answer["total_cost_usd"]) == (1, 0)
    row = answer["usage_breakdown"][0]
    assert (row["model"], row["requested_model"]) == ("openai/qwen3:1.7b", "unavailable-model")
    (request,) = requests
    assert (request["_path"], request["model"]) == ("/v1/chat/completions", "unavailable-model")


@pytest.mark.e2e
def test_litellm_proxy_provider_error(data_plane):
    """A 429 from the proxy: exit 1 with one line, and the error event is still delivered."""
    env = proxy_env(data_plane) | {"LITELLM_MODEL": RATE_LIMITED}
    answer = provider_error(data_plane, "litellm-proxy", env)
    assert (answer["response_status"], answer["error_type"]) == ("error", "rate_limit")
