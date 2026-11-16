"""The span content lists match the shared list every SDK checks."""

from __future__ import annotations

import json
from pathlib import Path

from rudderstack.ai._span_content import (
    CONTENT_ATTRIBUTE_KEYS,
    CONTENT_ATTRIBUTE_PREFIXES,
    CONTENT_EVENT_NAME_PATTERN,
    CONTENT_EVENT_NAMES,
    HTTP_URL_ATTRIBUTE_KEYS,
    SCOPED_CONTENT_ATTRIBUTE_KEYS,
    TOOL_CALL_CONTENT_ATTRIBUTE_KEYS,
    is_content_attribute,
)

FIXTURE = json.loads(
    (Path(__file__).parents[2] / "spec" / "fixtures" / "span-content-keys-v0.1.json").read_text(
        encoding="utf-8"
    )
)


def test_lists_match_the_shared_fixture() -> None:
    assert list(CONTENT_ATTRIBUTE_KEYS) == FIXTURE["attributeKeys"]
    assert list(CONTENT_ATTRIBUTE_PREFIXES) == FIXTURE["attributePrefixes"]
    assert {scope: list(keys) for scope, keys in SCOPED_CONTENT_ATTRIBUTE_KEYS.items()} == FIXTURE[
        "scopedAttributeKeys"
    ]
    assert list(CONTENT_EVENT_NAMES) == FIXTURE["eventNames"]
    assert CONTENT_EVENT_NAME_PATTERN.pattern == FIXTURE["eventNamePattern"]
    assert list(TOOL_CALL_CONTENT_ATTRIBUTE_KEYS) == FIXTURE["toolCallAttributeKeys"]
    assert list(HTTP_URL_ATTRIBUTE_KEYS) == FIXTURE["httpAttributeKeys"]


def test_scoped_keys_are_content_only_on_their_scope() -> None:
    assert is_content_attribute("prompt", "pydantic-ai")
    assert not is_content_attribute("prompt")
    assert not is_content_attribute("prompt", "other")
