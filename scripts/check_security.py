"""Fail on high, critical or unrated advisories in any lockfile in the repository.

osv-scanner reads every lockfile under the repository root, dev, test and example graphs included, and
checks the locked versions against OSV. The ecosystem's own audit (npm audit, NuGetAudit, govulncheck)
runs as before; this adds one threshold across the AI SDK repos. The same script runs in ai-sdk-node,
ai-sdk-python, ai-sdk-go and ai-sdk-dotnet: change the copies together, apart from ROOT, SKIPS and this
usage line. Run with osv-scanner on PATH:

    uv run --no-project scripts/check_security.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RANK = {"LOW": 1, "MODERATE": 2, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
LABEL = {1: "LOW", 2: "MODERATE", 3: "HIGH", 4: "CRITICAL"}
# An advisory with no severity at all blocks too, so a person decides.
BLOCKING = {"HIGH", "CRITICAL", "UNKNOWN"}

# Advisories a lockfile can't avoid yet. A skip matches the package, its locked version, the exact alias
# group osv-scanner reports (so an unrelated advisory joining the group isn't hidden) and the fixed versions
# OSV lists across that group when the skip was added: once a fix appears or changes, the skip stops applying.
_ORJSON = (
    "Through dspy, langsmith and langgraph-sdk; rudderstack-ai never imports orjson itself. orjson 3.13.0 "
    "is the latest release and these advisories list no fix. Remove once orjson ships one and the lock "
    "moves to it."
)
_ORJSON_4406 = (
    "Through dspy, langsmith and langgraph-sdk; rudderstack-ai never imports orjson itself. OSV lists only "
    "an upstream fix commit; orjson 3.13.0 is still the latest release. Remove once orjson releases the fix "
    "and the lock moves to it."
)
SKIPS: list[dict[str, Any]] = [
    {"ids": ids, "package": "orjson", "version": "3.13.0", "fixed": [], "note": _ORJSON}
    for ids in [
        ["GHSA-8w9h-qcf8-jg86", "PYSEC-2026-4403"],
        ["GHSA-gxwc-9pfr-x84p", "PYSEC-2026-4404"],
        ["PYSEC-2026-4405"],
    ]
] + [
    {
        "ids": ["GHSA-x24x-6cph-g679", "PYSEC-2026-4406"],
        "package": "orjson",
        "version": "3.13.0",
        "fixed": ["506b3fa44aee9c6e2eb09255270a7d40a5fd5e45"],
        "note": _ORJSON_4406,
    }
]


def normalize(name: str) -> str:
    """PEP 503 name normalization, so osv-scanner and skip names compare equal."""
    return re.sub(r"[-_.]+", "-", name).lower()


def severity(group: dict[str, Any], records: list[dict[str, Any]]) -> str:
    """The GitHub advisory label, else osv-scanner's CVSS score, else UNKNOWN."""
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
        if (normalize(skip["package"]), skip["version"]) != (package, version) or sorted(
            skip["ids"]
        ) != sorted(group["ids"]):
            continue
        if fixed == sorted(skip["fixed"]):
            return skip
    return None


def findings(report: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Blocking advisories, one per package version and advisory group, and the skip messages."""
    if not isinstance(report, dict) or not isinstance(report.get("results"), list):
        raise ValueError("osv-scanner did not return a valid report")
    found: dict[tuple[str, str, tuple[str, ...]], dict[str, Any]] = {}
    messages: set[str] = set()
    for result in report.get("results", []):
        path = (result.get("source") or {}).get("path") if isinstance(result, dict) else None
        packages = result.get("packages") if isinstance(result, dict) else None
        if not isinstance(path, str) or not isinstance(packages, list):
            raise ValueError("osv-scanner returned an invalid result")
        lockfile = os.path.relpath(path, ROOT)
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
                    messages.add(f"{', '.join(skip['ids'])} was skipped for {name} {version}: {skip['note']}")
                    continue
                ids = tuple(sorted(group["ids"]))
                summary = next((r.get("summary", "") for r in records if r.get("id") in ids), "")
                finding = found.setdefault(
                    (package, version, ids),
                    {"package": name, "version": version, "severity": level, "ids": ids, "summary": summary},
                )
                finding.setdefault("lockfiles", set()).add(lockfile)
    return list(found.values()), sorted(messages)


def main() -> int:
    """Scan every lockfile, print the findings and return the exit code."""
    # Lockfiles hold complete pinned graphs: no transitive resolution through deps.dev for manifests.
    # Advisories only: Go call analysis would need a toolchain and repeats govulncheck.
    command = [
        "osv-scanner",
        "scan",
        "source",
        "--recursive",
        "--no-resolve",
        "--no-call-analysis=go",
        "--format",
        "json",
        str(ROOT),
    ]
    try:
        scan = subprocess.run(command, capture_output=True, text=True)  # noqa: S603 - fixed argv
        # 0: no advisories, 1: advisories found; anything else is a scanner error.
        if scan.returncode not in (0, 1):
            raise RuntimeError(f"osv-scanner exited {scan.returncode}: {scan.stderr.strip()}")
        # It exits 1 whenever it finds advisories, even when it also logged a failed extraction.
        if "Error during extraction" in scan.stderr:
            raise RuntimeError(f"osv-scanner reported an error: {scan.stderr.strip()}")
        blocking, messages = findings(json.loads(scan.stdout))
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Security audit failed: {error}", file=sys.stderr)
        return 1
    for message in messages:
        print(message)
    for finding in blocking:
        print(
            f"{finding['package']} {finding['version']} ({finding['severity']}) in "
            f"[{', '.join(sorted(finding['lockfiles']))}]: {', '.join(finding['ids'])}: {finding['summary']}",
            file=sys.stderr,
        )
    return 1 if blocking else 0


if __name__ == "__main__":
    sys.exit(main())
