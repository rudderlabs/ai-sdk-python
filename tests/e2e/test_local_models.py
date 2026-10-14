"""Examples against a local model (``-m ollama``, ``-m litellm``), checked against the recorded responses.

Need Ollama on 127.0.0.1:11434 with qwen3:1.7b and, for ``litellm``, LiteLLM on 127.0.0.1:4000
(tests/litellm/config.yaml). CI starts both: .github/actions/setup-ollama and setup-litellm.
"""

from __future__ import annotations

import pytest
from test_examples import check_recorded_example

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
