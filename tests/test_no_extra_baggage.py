"""Tracing costs nothing to apps that only send product events: no OpenTelemetry install, import or load.

Each check runs in a fresh interpreter, so modules already imported by other tests can't hide an import.
"""

import subprocess
import sys
import textwrap

import pytest

from conftest import has_tracing_extra

# The integration module, and the provider package it is used with.
INTEGRATIONS = {
    "rudderstack.ai": None,
    "rudderstack.ai.crewai": None,
    "rudderstack.ai.openai": "openai",
    "rudderstack.ai.anthropic": "anthropic",
    "rudderstack.ai.langchain": "langchain_core",
    "rudderstack.ai.claude_agent_sdk": "claude_agent_sdk",
    "rudderstack.ai.claude_managed_agents": None,
    "rudderstack.ai.mcp": "mcp",
    "rudderstack.ai.dspy": None,
}
EXTRA_HINT = "pip install 'rudderstack-ai[tracing]'"

# An import hook that makes the tracing extra look uninstalled, even where the dev environment has it.
# opentelemetry-api stays importable: some provider SDKs (claude-agent-sdk) depend on it themselves.
BLOCK_TRACING_EXTRA = """
import importlib.abc
import sys

class _NoTracingExtra(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.startswith(("opentelemetry.sdk", "opentelemetry.exporter", "opentelemetry.proto")):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None

sys.meta_path.insert(0, _NoTracingExtra())
"""


def run(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.mark.parametrize("module", INTEGRATIONS)
def test_imports_without_the_tracing_extra(module):
    result = run(f"{BLOCK_TRACING_EXTRA}\nimport {module}\nprint('ok')")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


@pytest.mark.parametrize(("module", "provider"), INTEGRATIONS.items())
def test_imports_load_no_opentelemetry(module, provider):
    # Some provider SDKs import opentelemetry-api themselves: only what our import adds counts.
    result = run(f"""
        import sys
        {f"import {provider}" if provider else ""}
        before = {{m for m in sys.modules if m.startswith("opentelemetry")}}
        import {module}
        added = sorted(m for m in sys.modules if m.startswith("opentelemetry") and m not in before)
        assert not added, added
        assert "rudderstack.ai.tracing" not in sys.modules
        print("ok")
    """)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_tracing_without_the_extra_names_it():
    result = run(f"""{BLOCK_TRACING_EXTRA}
try:
    import rudderstack.ai.tracing
except ImportError as exc:
    print(exc)
""")
    assert result.returncode == 0, result.stderr
    assert EXTRA_HINT in result.stdout


@pytest.mark.skipif(has_tracing_extra(), reason="checks an environment installed without the tracing extra")
def test_tracing_without_the_extra_installed():
    with pytest.raises(ImportError, match=r"rudderstack-ai\[tracing\]"):
        import rudderstack.ai.tracing  # noqa: F401


def test_dspy_integration_import_does_not_load_dspy():
    result = run("import sys; import rudderstack.ai.dspy; assert 'dspy' not in sys.modules")
    assert result.returncode == 0, result.stderr
