"""Environment checks and event assertions shared by example tests."""

import os
from collections.abc import Iterator
from typing import Any

import pytest

from conftest import conformance_errors
from mock_server import MockServer


def require_env(*names: str) -> dict[str, str]:
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(summary, "a", encoding="utf-8") as out:
                out.write(f"- skipped: no {', '.join(missing)}\n")
        pytest.skip(f"{', '.join(missing)} not set")
    return {name: os.environ[name] for name in names}


def assert_conform(events: list[dict[str, Any]]) -> None:
    for event in events:
        assert not conformance_errors(event), (event["event"], conformance_errors(event))


@pytest.fixture(scope="module")
def data_plane() -> Iterator[MockServer]:
    with MockServer() as server:
        yield server
