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
for required in rudderstack/ai/__init__.py rudderstack/ai/py.typed rudderstack/ai/openai.py; do
  grep -qE "^${required}[[:space:]]" <<<"$contents" || { echo "wheel is missing $required" >&2; exit 1; }
done
if grep -qE '^rudderstack/__init__.py[[:space:]]' <<<"$contents"; then
  echo "wheel must not ship rudderstack/__init__.py: it would shadow rudder-sdk-python" >&2
  exit 1
fi
# Listing captured first: `grep -q` exiting early would SIGPIPE tar and, with pipefail, hide a match.
sdist_contents=$(tar -tzf "$sdist")
if grep -qE '/src/rudderstack/__init__.py$' <<<"$sdist_contents"; then
  echo "sdist must not ship src/rudderstack/__init__.py" >&2
  exit 1
fi

# Fresh environment: our wheel plus the core SDK must share the namespace.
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
PY
echo "dist checks passed"
