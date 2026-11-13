"""Record spans-off product events from the fetched origin/main with installed provider SDKs.

Run with the project's Python environment; the source under test is extracted from Git,
so this never records feature-branch behavior as the baseline.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import tempfile
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _unversioned(value: object) -> object:
    # Release-please bumps the package version; tests substitute the running one for this placeholder.
    if isinstance(value, dict):
        out = {k: _unversioned(v) for k, v in value.items()}
        if out.get("name") == "rudderstack-ai" and "version" in out:
            out["version"] = "<sdk-version>"
        return out
    if isinstance(value, list):
        return [_unversioned(v) for v in value]
    return value


def main() -> None:
    """Extract main's source and run the deterministic provider matrix against it."""
    archive = subprocess.run(
        ["git", "archive", "origin/main", "src"],  # noqa: S607 - Git on PATH
        cwd=ROOT,
        check=True,
        capture_output=True,
    ).stdout
    with tempfile.TemporaryDirectory(prefix="sdk-6799-main-") as directory:
        with tarfile.open(fileobj=BytesIO(archive)) as tree:
            tree.extractall(directory, filter="data")
        env = {**os.environ, "PYTHONPATH": str(Path(directory) / "src")}
        result = subprocess.run(  # noqa: S603 - fixed local test driver
            [sys.executable, str(ROOT / "tests/emit_spans_differential.py")],
            cwd=directory,
            env=env,
            check=True,
            capture_output=True,
        )
        outputs = []
        cases = {}
        for name, events in json.loads(result.stdout).items():
            if events not in outputs:
                outputs.append(events)
            cases[name] = outputs.index(events)
        compatibility = subprocess.run(  # noqa: S603 - fixed local test driver
            [sys.executable, str(ROOT / "tests/emit_spans_differential.py"), "--compatibility"],
            cwd=directory,
            env=env,
            check=True,
            capture_output=True,
        )
        revision = subprocess.run(
            ["git", "rev-parse", "origin/main"],  # noqa: S607 - Git on PATH
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        fixture = {
            "origin_main": revision,
            "cases": cases,
            "outputs": outputs,
            **json.loads(compatibility.stdout),
        }
        (ROOT / "tests/fixtures/emit-spans-off-main.json").write_text(
            json.dumps(_unversioned(fixture), indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
