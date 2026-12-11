"""The dependency audit (scripts/check_security.py): its filter over osv-scanner JSON, and main()'s guards."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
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


def skipped_group(skip: dict[str, Any], *, fixed: list[str] | None = None) -> list[dict[str, Any]]:
    """The records of a skip's alias group: the GHSA (with its label) and any aliases."""
    first, *aliases = skip["ids"]
    group = [record(first, skip["package"], label="CRITICAL", fixed=skip["fixed"])]
    return group + [record(alias, skip["package"], fixed=fixed or skip["fixed"]) for alias in aliases]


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


def test_the_github_label_wins_over_the_cvss_score() -> None:
    # npm audit goes by the advisory's label, so a MODERATE advisory with a high CVSS score doesn't block.
    data = report(
        "example", "1.0.0", [record("GHSA-aaaa-bbbb-cccc", "example", label="MODERATE")], max_severity="9.8"
    )
    assert run(data) == ([], [])


@pytest.mark.parametrize(
    ("score", "expected"), [("9.8", "CRITICAL"), ("7.0", "HIGH"), ("6.9", None), (None, "UNKNOWN")]
)
def test_without_a_label_the_cvss_score_decides_and_no_severity_blocks(
    score: str | None, expected: str | None
) -> None:
    extra = {} if score is None else {"max_severity": score}
    found, _ = run(report("example", "1.0.0", [record("PYSEC-2026-1", "example")], **extra))
    assert (found[0]["severity"] if found else None) == expected


@pytest.mark.parametrize("skip", check_security.SKIPS, ids=lambda skip: skip["ids"][0])
def test_a_skip_matches_its_exact_group_package_and_version(skip: dict[str, Any]) -> None:
    found, messages = run(report(skip["package"], skip["version"], skipped_group(skip)))
    assert found == []
    assert messages == [
        f"{', '.join(skip['ids'])} was skipped for {skip['package']} {skip['version']}: {skip['note']}"
    ]


def test_a_skip_does_not_cover_another_version_or_package() -> None:
    skip = check_security.SKIPS[0]
    assert run(report(skip["package"], "0.0.1", skipped_group(skip)))[0]
    assert run(report("other-package", skip["version"], skipped_group(skip)))[0]


def test_a_skip_does_not_cover_an_unrelated_advisory_joining_its_group() -> None:
    skip = check_security.SKIPS[0]
    records = [*skipped_group(skip), record("GHSA-zzzz-zzzz-zzzz", skip["package"], label="CRITICAL")]
    found, messages = run(report(skip["package"], skip["version"], records))
    assert len(found) == 1 and "GHSA-zzzz-zzzz-zzzz" in found[0]["ids"] and messages == []


def test_a_skip_stops_applying_once_osv_lists_a_different_fix() -> None:
    skip = check_security.SKIPS[0]
    records = skipped_group(skip)
    records[0] = record(skip["ids"][0], skip["package"], label="CRITICAL", fixed=[*skip["fixed"], "99.0.0"])
    found, messages = run(report(skip["package"], skip["version"], records))
    assert [f["ids"] for f in found] == [tuple(sorted(skip["ids"]))] and messages == []


def test_a_skip_stops_applying_once_an_alias_lists_a_fix() -> None:
    skip = next(skip for skip in check_security.SKIPS if len(skip["ids"]) > 1)
    records = skipped_group(skip, fixed=[*skip["fixed"], "99.0.0"])
    found, messages = run(report(skip["package"], skip["version"], records))
    assert [f["ids"] for f in found] == [tuple(sorted(skip["ids"]))] and messages == []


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


def test_every_skip_names_an_exact_advisory_group_package_version_and_removal_note() -> None:
    for skip in check_security.SKIPS:
        # PyPI advisories with no GHSA record yet (orjson) group under their PYSEC id alone.
        assert re.fullmatch(r"GHSA(-[23456789cfghjmpqrvwx]{4}){3}|PYSEC-\d{4}-\d+", skip["ids"][0])
        assert skip["package"] == check_security.normalize(skip["package"])
        assert re.fullmatch(r"\d+(\.\d+)+", skip["version"])
        assert isinstance(skip["fixed"], list) and "Remove" in skip["note"]


class FakeRun:
    """Stands in for subprocess.run: uv export passes unless told not to; osv-scanner returns a set scan."""

    def __init__(
        self, *, export_code: int = 0, scan_code: int = 0, stderr: str = "", scan: Any = None
    ) -> None:
        self.export_code, self.scan_code, self.stderr, self.scan = export_code, scan_code, stderr, scan
        self.scanner_argv: list[str] = []

    def __call__(self, argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if argv[0] == "uv":
            return subprocess.CompletedProcess(argv, self.export_code, "", "lock is stale")
        self.scanner_argv = argv
        paths = [argv[i + 1] for i, arg in enumerate(argv) if arg == "--lockfile"]
        scan = self.scan(paths[0]) if callable(self.scan) else self.scan
        return subprocess.CompletedProcess(
            argv, self.scan_code, json.dumps(scan or {"results": []}), self.stderr
        )


def main_with(monkeypatch: pytest.MonkeyPatch, fake: FakeRun) -> int:
    monkeypatch.setattr(check_security.subprocess, "run", fake)
    return int(check_security.main())


def test_main_scans_every_extra_without_transitive_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeRun()
    assert main_with(monkeypatch, fake) == 0
    assert "--no-resolve" in fake.scanner_argv
    assert fake.scanner_argv.count("--lockfile") == len(check_security.extras())


@pytest.mark.parametrize(
    ("fake", "message"),
    [
        (FakeRun(export_code=2), "uv export --extra"),
        (FakeRun(scan_code=127, stderr="failed"), "osv-scanner exited 127"),
        (
            FakeRun(scan_code=1, stderr="Error during extraction: (extracting as python/requirements) boom"),
            "boom",
        ),
    ],
)
def test_main_fails_when_export_or_the_scanner_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], fake: FakeRun, message: str
) -> None:
    assert main_with(monkeypatch, fake) == 1
    assert message in capsys.readouterr().err


def test_main_fails_on_a_blocking_finding_and_passes_on_a_skipped_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def scan_with(records: list[dict[str, Any]], package: str, version: str) -> Any:
        def build(path: str) -> Any:
            data = report(package, version, records)
            data["results"][0]["source"]["path"] = path
            return data

        return build

    blocking = [record("GHSA-aaaa-bbbb-cccc", "example", label="HIGH")]
    assert main_with(monkeypatch, FakeRun(scan_code=1, scan=scan_with(blocking, "example", "1.0.0"))) == 1
    assert "example 1.0.0 (HIGH)" in capsys.readouterr().err
    skip = check_security.SKIPS[0]
    fake = FakeRun(scan_code=1, scan=scan_with(skipped_group(skip), skip["package"], skip["version"]))
    assert main_with(monkeypatch, fake) == 0
    assert "was skipped for" in capsys.readouterr().out
