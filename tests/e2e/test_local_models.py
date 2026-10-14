"""Examples against a local model (``-m ollama``, ``-m litellm``), checked against the recorded responses.

Need Ollama on 127.0.0.1:11434 with qwen3:1.7b and, for ``litellm``, LiteLLM on 127.0.0.1:4000
(tests/litellm/config.yaml). CI starts both: .github/actions/setup-ollama and setup-litellm.
"""

from __future__ import annotations

import pytest
from test_examples import check_recorded_example, events_for, example_env, run_script

from cassettes import RecordingProxy, provider_facts

MODEL = "qwen3:1.7b"
# qwen3 answers without a multi-minute thinking phase on CPU runners.
NO_THINKING = ("/chat/completions", {"reasoning_effort": "none"})


@pytest.mark.ollama
@pytest.mark.parametrize("example", ["openai-quickstart", "langchain-agent"])
def test_example_against_ollama(server, example):
    env = {"OPENAI_API_KEY": "ollama", "OPENAI_MODEL": MODEL}
    check_recorded_example(server, example, "OPENAI", "http://127.0.0.1:11434", env, override=NO_THINKING)


@pytest.mark.litellm
def test_anthropic_example_through_litellm(server):
    env = {"ANTHROPIC_API_KEY": "litellm", "ANTHROPIC_MODEL": MODEL}
    check_recorded_example(server, "anthropic-quickstart", "ANTHROPIC", "http://127.0.0.1:4000", env)


@pytest.mark.litellm
def test_litellm_sdk_fallback_through_the_proxy(server):
    """The LiteLLM SDK example: the proxy rejects the first model, the fallback answers; one call."""
    pytest.importorskip("litellm.main", reason="needs the litellm dependency group (uv sync --group litellm)")
    write_key = "wk_litellm_fallback"
    with RecordingProxy("http://127.0.0.1:4000") as proxy:
        env = example_env(server, write_key, False, "LITELLM") | {
            "LITELLM_BASE_URL": proxy.url,
            "LITELLM_API_KEY": "litellm",
            "LITELLM_MODEL": "openai/not-a-model",
            "LITELLM_FALLBACK_MODEL": f"openai/{MODEL}",
        }
        result = run_script("litellm-quickstart", env)
        cassette = proxy.cassette(env)
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    failed, served = provider_facts(cassette)  # LiteLLM sent both requests
    assert (failed["status"], served["status"]) == ("error", "success")
    events = events_for(server, write_key, 2)
    assert [e["event"] for e in events] == ["ai_user_prompt_created", "ai_response_received"]
    answer = events[1]["properties"]
    assert (answer["response_status"], answer["llm_call_count"]) == ("success", 1)
    assert answer["primary_model"] == served["model"]
    assert (answer["total_input_tokens"], answer["total_output_tokens"]) == (
        served["usage"]["input"],
        served["usage"]["output"],
    )
    assert answer["usage_breakdown"][0]["requested_model"] == "openai/not-a-model"
