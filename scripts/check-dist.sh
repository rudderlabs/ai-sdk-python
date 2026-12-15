#!/usr/bin/env bash
# Check built distributions in dist/: metadata, wheel contents, and that the wheel
# installs next to rudder-sdk-python as one `rudderstack` namespace.
set -euo pipefail

cd "$(dirname "$0")/.."
shopt -s nullglob
wheels=(dist/*.whl)
sdists=(dist/*.tar.gz)
[[ ${#wheels[@]} -eq 1 && ${#sdists[@]} -eq 1 ]] || { echo "expected one wheel and one sdist in dist/" >&2; exit 1; }
wheel=${wheels[0]}
sdist=${sdists[0]}

# Release tooling (pinned in the `release` dependency group) in its own environment.
export UV_PROJECT_ENVIRONMENT=.venv-release
uv sync --locked --only-group release --quiet
uv run --no-sync twine check --strict dist/*
uv run --no-sync check-wheel-contents "$wheel"

contents=$(python3 -m zipfile -l "$wheel")
for required in rudderstack/ai/__init__.py rudderstack/ai/py.typed rudderstack/ai/openai.py \
  rudderstack/ai/litellm.py rudderstack/ai/middleware.py rudderstack/ai/_cookies.py \
  rudderstack/ai/tracing/__init__.py rudderstack/ai/tracing/_exporter.py rudderstack/ai/testing.py \
  rudderstack/ai/check/__main__.py rudderstack/ai/check/ai-events-v0.4.schema.json \
  rudderstack/ai/check/ai-client-events-v0.2.schema.json rudderstack/ai/model-prices-v1.json; do
  grep -qE "^${required}[[:space:]]" <<<"$contents" || { echo "wheel is missing $required" >&2; exit 1; }
done
if ! grep -qE '\.dist-info/licenses/THIRD-PARTY-NOTICES[[:space:]]' <<<"$contents"; then
  echo "wheel is missing THIRD-PARTY-NOTICES" >&2
  exit 1
fi
if grep -qE '^rudderstack/__init__.py[[:space:]]' <<<"$contents"; then
  echo "wheel must not ship rudderstack/__init__.py: it would shadow rudder-sdk-python" >&2
  exit 1
fi
# Listing captured first: `grep -q` exiting early would SIGPIPE tar and, with pipefail, hide a match.
sdist_contents=$(tar -tzf "$sdist")
if ! grep -qE '/THIRD-PARTY-NOTICES$' <<<"$sdist_contents"; then
  echo "sdist is missing THIRD-PARTY-NOTICES" >&2
  exit 1
fi
if grep -qE '/src/rudderstack/__init__.py$' <<<"$sdist_contents"; then
  echo "sdist must not ship src/rudderstack/__init__.py" >&2
  exit 1
fi

# Fresh environment: our wheel plus the core SDK must share the namespace, and without the
# tracing extra nothing loads (or needs) OpenTelemetry.
smoke=$(mktemp -d)
trap 'rm -rf "$smoke"' EXIT
uv venv --quiet "$smoke/venv"
uv pip install --quiet --python "$smoke/venv" "$wheel" rudder-sdk-python==2.1.9
"$smoke/venv/bin/python" - <<'PY'
import importlib.metadata

import rudderstack
import rudderstack.ai
import rudderstack.analytics

assert getattr(rudderstack, "__file__", None) is None, "rudderstack must be an implicit namespace package"
assert rudderstack.ai.__version__ == importlib.metadata.version("rudderstack-ai")
print(f"rudderstack-ai {rudderstack.ai.__version__} and rudder-sdk-python share the rudderstack namespace")

import sys

import rudderstack.ai.anthropic
import rudderstack.ai.litellm  # the integration module imports without the optional LiteLLM package
import rudderstack.ai.middleware  # no web framework installed: it must not need one
import rudderstack.ai.openai

assert not [m for m in sys.modules if m.startswith("opentelemetry")], "OpenTelemetry loaded without tracing"
try:
    import rudderstack.ai.tracing
except ImportError as exc:
    assert "rudderstack-ai[tracing]" in str(exc), exc
else:
    raise AssertionError("rudderstack.ai.tracing imported without the tracing extra")
print("without the tracing extra: no OpenTelemetry installed or loaded")
PY
# The migration check names its extra until it is installed, then checks a capture with the bundled schemas.
if "$smoke/venv/bin/python" -m rudderstack.ai.check spec/fixtures/migration-check/pass.jsonl 2>"$smoke/err"; then
  echo "rudderstack.ai.check ran without the check extra" >&2
  exit 1
fi
grep -q "rudderstack-ai\[check\]" "$smoke/err" || { cat "$smoke/err" >&2; exit 1; }
uv pip install --quiet --python "$smoke/venv" "${wheel}[check]"
"$smoke/venv/bin/python" -m rudderstack.ai.check spec/fixtures/migration-check/pass.jsonl \
  --expect-legacy chatTurnCompleted --expect-joins | tail -n 1
uv pip install --quiet --python "$smoke/venv" "${wheel}[tracing]"
"$smoke/venv/bin/python" -c 'import rudderstack.ai.tracing as t; print(f"with the tracing extra: {t.__name__} {t.__version__}")'
echo "dist checks passed"
