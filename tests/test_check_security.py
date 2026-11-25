"""The dependency audit's filter (scripts/check_security.py), fed osv-scanner JSON reports."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from typing import Any

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "check_security", Path(__file__).resolve().parents[1] / "scripts" / "check_security.py"
)
assert _SPEC is not None and _SPEC.loader is not None
check_security = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(check_security)

PATH = "/tmp/audit/crewai/requirements.txt"


def record(
    vid: str, package: str, *, label: str | None = None, fixed: list[str] | None = None
) -> dict[str, Any]:
    events: list[dict[str, str]] = [{"introduced": "0"}, *({"fixed": v} for v in fixed or [])]
    entry: dict[str, Any] = {
        "id": vid,
        "summary": f"{vid} summary",
        "affected": [{"package": {"name": package, "ecosystem": "PyPI"}, "ranges": [{"events": events}]}],
    }
    if label is not None:
        entry["database_specific"] = {"severity": label}
    return entry


def report(name: str, version: str, records: list[dict[str, Any]], **group: Any) -> dict[str, Any]:
    package = {
        "package": {"name": name, "version": version, "ecosystem": "PyPI"},
        "vulnerabilities": records,
        "groups": [{"ids": [r["id"] for r in records], **group}],
    }
    return {"results": [{"source": {"path": PATH, "type": "lockfile"}, "packages": [package]}]}


def run(data: Any) -> tuple[list[dict[str, Any]], list[str]]:
    return check_security.findings(data, {PATH: "crewai"})


@pytest.mark.parametrize(
    ("label", "blocks"), [("CRITICAL", True), ("HIGH", True), ("MODERATE", False), ("LOW", False)]
)
def test_blocks_high_and_critical_advisories_only(label: str, blocks: bool) -> None:
    found, messages = run(report("example", "1.0.0", [record("GHSA-aaaa-bbbb-cccc", "example", label=label)]))
    assert bool(found) is blocks and messages == []
    if blocks:
        assert found[0]["severity"] == label and found[0]["extras"] == {"crewai"}


def test_the_highest_label_in_an_alias_group_wins() -> None:
    records = [record("GHSA-aaaa-bbbb-cccc", "example", label="MODERATE"), record("PYSEC-2026-1", "example")]
    records[1]["database_specific"] = {"severity": "CRITICAL"}
    assert run(report("example", "1.0.0", records))[0][0]["severity"] == "CRITICAL"


@pytest.mark.parametrize(
    ("score", "expected"), [("9.8", "CRITICAL"), ("7.0", "HIGH"), ("6.9", None), (None, "UNKNOWN")]
)
def test_without_a_label_the_cvss_score_decides_and_no_severity_blocks(
    score: str | None, expected: str | None
) -> None:
    extra = {} if score is None else {"max_severity": score}
    found, _ = run(report("example", "1.0.0", [record("PYSEC-2026-1", "example")], **extra))
    assert (found[0]["severity"] if found else None) == expected


def test_a_skip_matches_its_exact_advisory_package_and_version() -> None:
    skip = check_security.SKIPS[0]
    advisory = record(skip["id"], skip["package"], label="CRITICAL", fixed=skip["fixed"])
    found, messages = run(report(skip["package"], skip["version"], [advisory]))
    assert found == []
    assert messages == [f"{skip['id']} was skipped for {skip['package']} {skip['version']}: {skip['note']}"]
    # Another version of the same package is still reported.
    assert run(report(skip["package"], "0.0.1", [advisory]))[0]


def test_a_skip_stops_applying_once_osv_lists_a_different_fix() -> None:
    skip = check_security.SKIPS[0]
    advisory = record(skip["id"], skip["package"], label="CRITICAL", fixed=[*skip["fixed"], "99.0.0"])
    found, messages = run(report(skip["package"], skip["version"], [advisory]))
    assert [f["ids"] for f in found] == [(skip["id"],)] and messages == []


def test_a_skip_stops_applying_once_an_alias_lists_a_fix() -> None:
    skip = check_security.SKIPS[0]
    advisory = record(skip["id"], skip["package"], label="CRITICAL", fixed=skip["fixed"])
    alias = record("PYSEC-2026-1", skip["package"], fixed=[*skip["fixed"], "99.0.0"])
    found, messages = run(report(skip["package"], skip["version"], [advisory, alias]))
    assert [f["ids"] for f in found] == [tuple(sorted([skip["id"], "PYSEC-2026-1"]))] and messages == []


def test_findings_are_reported_once_with_every_extra() -> None:
    data = report("example", "1.0.0", [record("GHSA-aaaa-bbbb-cccc", "example", label="HIGH")])
    second = {
        "source": {"path": "/tmp/audit/all/requirements.txt"},
        "packages": data["results"][0]["packages"],
    }
    data["results"].append(second)
    found, _ = check_security.findings(data, {PATH: "crewai", "/tmp/audit/all/requirements.txt": "all"})
    assert len(found) == 1 and found[0]["extras"] == {"crewai", "all"}


@pytest.mark.parametrize(
    "data",
    [
        None,
        {"results": "x"},
        {"results": [{"packages": []}]},
        {"results": [{"source": {"path": PATH}, "packages": [{"package": {"name": "x"}}]}]},
        {"results": [{"source": {"path": PATH}, "packages": [{"package": {"name": "x", "version": "1"}}]}]},
        {"results": [{"source": {"path": PATH}, "packages": [
            {"package": {"name": "x", "version": "1"}, "vulnerabilities": [], "groups": [{"ids": []}]}
        ]}]},
    ],
)  # fmt: skip
def test_an_invalid_report_fails_instead_of_passing(data: Any) -> None:
    with pytest.raises(ValueError, match="osv-scanner"):
        run(data)


def test_an_empty_report_passes() -> None:
    assert run({"results": []}) == ([], [])


def test_every_skip_names_an_exact_advisory_package_version_and_removal_note() -> None:
    for skip in check_security.SKIPS:
        assert re.fullmatch(r"GHSA(-[23456789cfghjmpqrvwx]{4}){3}", skip["id"])
        assert skip["package"] == check_security.normalize(skip["package"])
        assert re.fullmatch(r"\d+(\.\d+)+", skip["version"])
        assert isinstance(skip["fixed"], list) and "Remove" in skip["note"]
