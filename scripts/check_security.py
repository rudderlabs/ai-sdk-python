"""Fail on high or critical advisories in the locked dependencies of each published extra.

The package has no runtime dependencies, so every extra is audited on its own: `uv export` writes the
extra's locked versions (no dev or test groups) and osv-scanner checks them against OSV. The threshold
matches the Node SDK's `npm run check:security`. Run with osv-scanner on PATH:

    uv run --no-project scripts/check_security.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RANK = {"LOW": 1, "MODERATE": 2, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
LABEL = {1: "LOW", 2: "MODERATE", 3: "HIGH", 4: "CRITICAL"}
# An advisory with no severity at all blocks too, so a person decides.
BLOCKING = {"HIGH", "CRITICAL", "UNKNOWN"}
# Each extra's locked versions, without the dev and test groups (Node's --omit=dev).
EXPORT = [
    "uv", "export", "--frozen", "--no-dev", "--no-default-groups", "--no-emit-project",
    "--no-hashes", "--no-header", "--no-annotate", "--format", "requirements-txt",
]  # fmt: skip

# Advisories this lock can't avoid yet. A skip matches the package, its locked version, the exact alias
# group osv-scanner reports (so an unrelated advisory joining the group isn't hidden) and the fixed versions
# OSV lists across that group when the skip was added: once a fix appears or changes, the skip stops applying.
_CHROMADB = (
    "crewai extra only: the crewai test group pins crewai 1.15.39, which requires chromadb, and chromadb has "
    "no patched release. Remove once that group moves to crewai 1.15.42 or later, where chromadb is optional."
)
_CHROMADB_GROUPS = [
    ["GHSA-f4j7-r4q5-qw2c", "PYSEC-2026-311"],
    ["GHSA-36p7-vc44-83pf", "PYSEC-2026-3814"],
    ["GHSA-2wm9-hf6c-p5cr", "PYSEC-2026-3813"],
    ["GHSA-xph7-9rjv-w5fr", "PYSEC-2026-3815"],
]
_ORJSON = (
    "all, dspy and langchain extras only, through dspy, langsmith and langgraph-sdk; rudderstack-ai "
    "never imports orjson itself. orjson 3.13.0 is the latest release and these advisories list no fix. "
    "Remove once orjson ships one and the lock moves to it."
)
SKIPS: list[dict[str, Any]] = [
    *(
        {"ids": ids, "package": "chromadb", "version": "1.5.9", "fixed": [], "note": _CHROMADB}
        for ids in _CHROMADB_GROUPS
    ),
    *(
        {"ids": [pysec], "package": "orjson", "version": "3.13.0", "fixed": [], "note": _ORJSON}
        for pysec in ["PYSEC-2026-4403", "PYSEC-2026-4404", "PYSEC-2026-4405", "PYSEC-2026-4406"]
    ),
    {
        "ids": ["GHSA-v4x8-3wr5-3wq8"],
        "package": "filelock",
        "version": "3.32.7",
        "fixed": ["4.2.1"],
        "note": (
            "Locked only for Python 3.15+ in the crewai resolution, where the crewai test group's "
            "litellm 1.105.3 pin (the only litellm crewai's litellm extra allows) requires filelock<4; "
            "Python 3.12 to 3.14 lock filelock 4.2.4. Remove once crewai allows a litellm that permits "
            "filelock 4.2.1 or later and that group moves to it."
        ),
    },
]


def normalize(name: str) -> str:
    """PEP 503 name normalization, so osv-scanner and skip names compare equal."""
    return re.sub(r"[-_.]+", "-", name).lower()


def extras() -> list[str]:
    """Every published extra, from pyproject.toml."""
    with open(ROOT / "pyproject.toml", "rb") as file:
        return sorted(tomllib.load(file)["project"]["optional-dependencies"])


def severity(group: dict[str, Any], records: list[dict[str, Any]]) -> str:
    """The GitHub advisory label (npm audit's source), else osv-scanner's CVSS score, else UNKNOWN."""
    labels = [
        str((record.get("database_specific") or {}).get("severity", "")).upper()
        for record in records
        if record.get("id") in group["ids"]
    ]
    ranks = [RANK[label] for label in labels if label in RANK]
    if ranks:
        return LABEL[max(ranks)]
    try:
        score = float(group["max_severity"])
    except (KeyError, TypeError, ValueError):
        return "UNKNOWN"
    return "CRITICAL" if score >= 9 else "HIGH" if score >= 7 else "MODERATE" if score >= 4 else "LOW"


def fixed_versions(record: dict[str, Any], package: str) -> list[str]:
    """The versions an OSV record lists as fixing the advisory for this package."""
    return sorted(
        {
            event["fixed"]
            for affected in record.get("affected") or []
            if normalize(str((affected.get("package") or {}).get("name", ""))) == package
            for range_ in affected.get("ranges") or []
            for event in range_.get("events") or []
            if "fixed" in event
        }
    )


def skip_for(package: str, version: str, group: dict[str, Any], records: list[dict[str, Any]]) -> Any:
    """The skip that still applies to this advisory group, if any."""
    # A fix listed by any alias in the group (PYSEC, CVE) ends the skip, not only one on the skipped GHSA.
    group_records = [record for record in records if record.get("id") in group["ids"]]
    fixed = sorted({version for record in group_records for version in fixed_versions(record, package)})
    for skip in SKIPS:
        if (skip["package"], skip["version"]) != (package, version) or sorted(skip["ids"]) != sorted(
            group["ids"]
        ):
            continue
        if fixed == sorted(skip["fixed"]):
            return skip
    return None


def findings(report: Any, extra_of: dict[str, str]) -> tuple[list[dict[str, Any]], list[str]]:
    """Blocking advisories, one per package version and advisory group, and the skip messages."""
    if not isinstance(report, dict) or not isinstance(report.get("results", []), list):
        raise ValueError("osv-scanner did not return a valid report")
    found: dict[tuple[str, str, tuple[str, ...]], dict[str, Any]] = {}
    messages: set[str] = set()
    for result in report.get("results", []):
        path = (result.get("source") or {}).get("path") if isinstance(result, dict) else None
        packages = result.get("packages") if isinstance(result, dict) else None
        if not isinstance(path, str) or not isinstance(packages, list):
            raise ValueError("osv-scanner returned an invalid result")
        extra = extra_of.get(path, path)
        for entry in packages:
            if not isinstance(entry, dict):
                raise ValueError("osv-scanner returned an invalid package entry")
            info = entry.get("package") or {}
            records, groups = entry.get("vulnerabilities"), entry.get("groups")
            name, version = info.get("name"), info.get("version")
            if not (isinstance(name, str) and isinstance(version, str)):
                raise ValueError("osv-scanner returned a package without a name or version")
            if not (isinstance(records, list) and isinstance(groups, list)):
                raise ValueError(f"osv-scanner returned an invalid entry for {name}")
            package = normalize(name)
            for group in groups:
                if not isinstance(group, dict) or not isinstance(group.get("ids"), list) or not group["ids"]:
                    raise ValueError(f"osv-scanner returned an invalid advisory group for {name}")
                level = severity(group, records)
                if level not in BLOCKING:
                    continue
                skip = skip_for(package, version, group, records)
                if skip is not None:
                    messages.add(
                        f"{', '.join(skip['ids'])} was skipped for {package} {version}: {skip['note']}"
                    )
                    continue
                ids = tuple(sorted(group["ids"]))
                summary = next((r.get("summary", "") for r in records if r.get("id") in ids), "")
                finding = found.setdefault(
                    (package, version, ids),
                    {
                        "package": package,
                        "version": version,
                        "severity": level,
                        "ids": ids,
                        "summary": summary,
                    },
                )
                finding.setdefault("extras", set()).add(extra)
    return list(found.values()), sorted(messages)


def main() -> int:
    """Export each extra, scan the exports, print the findings and return the exit code."""
    try:
        with tempfile.TemporaryDirectory() as tmp:
            extra_of: dict[str, str] = {}
            for extra in extras():
                path = Path(tmp) / extra / "requirements.txt"
                path.parent.mkdir()
                export = [*EXPORT, "--extra", extra, "--output-file", str(path)]
                # Fixed argv, no shell; the extra names come from pyproject.toml.
                result = subprocess.run(export, cwd=ROOT, capture_output=True, text=True)  # noqa: S603
                if result.returncode != 0:
                    raise RuntimeError(f"uv export --extra {extra} failed: {result.stderr.strip()}")
                extra_of[str(path.resolve())] = extra
            # The exports are complete pinned lists: no transitive resolution through deps.dev.
            command = ["osv-scanner", "scan", "source", "--format", "json", "--no-resolve"]
            for path_name in extra_of:
                command += ["--lockfile", path_name]
            scan = subprocess.run(command, capture_output=True, text=True)  # noqa: S603 - fixed argv
            # 0: no advisories, 1: advisories found; anything else is a scanner error.
            if scan.returncode not in (0, 1):
                raise RuntimeError(f"osv-scanner exited {scan.returncode}: {scan.stderr.strip()}")
            # It exits 1 whenever it finds advisories, even when it also logged a failed extraction.
            if "Error during extraction" in scan.stderr:
                raise RuntimeError(f"osv-scanner reported an error: {scan.stderr.strip()}")
            blocking, messages = findings(json.loads(scan.stdout), extra_of)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Security audit failed: {error}", file=sys.stderr)
        return 1
    for message in messages:
        print(message)
    for finding in blocking:
        print(
            f"{finding['package']} {finding['version']} ({finding['severity']}) in "
            f"[{', '.join(sorted(finding['extras']))}]: {', '.join(finding['ids'])}: {finding['summary']}",
            file=sys.stderr,
        )
    return 1 if blocking else 0


if __name__ == "__main__":
    sys.exit(main())
