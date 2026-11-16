"""The shared function-tool output failure convention."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

# Bound decoding work even when tool content capture is disabled.
_TOOL_OUTPUT_PARSE_LIMIT = 65_536


def _too_long(value: str) -> bool:
    """Measure in UTF-16 code units, as Node's ``String.length`` does, so both SDKs bound alike."""
    return (
        len(value) > _TOOL_OUTPUT_PARSE_LIMIT
        or len(value.encode("utf-16-le", "surrogatepass")) // 2 > _TOOL_OUTPUT_PARSE_LIMIT
    )


def parse_tool_output(value: Any) -> Any:
    """Decode an original tool output once, as event rules received it before the convention.

    Only the convention's own parse of a string it would otherwise not decode is size-capped.
    """
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except (ValueError, RecursionError):
        return value


def tool_result_outcome(*, result_parsed: bool = False, **outcome: Any) -> dict[str, Any]:
    """Classify top-level boolean ``successful: false``, preserving framework failures.

    Only JSON object candidates containing the convention key are decoded here. The original result,
    duration and identity remain available to tool event callbacks. Callers that already decoded the
    original output must set ``result_parsed`` so a decoded string is never parsed again.
    """
    if outcome.get("error"):
        return outcome
    value = outcome.get("result")
    if isinstance(value, str):
        if result_parsed or _too_long(value):
            return outcome
        stripped = value.lstrip()
        if not stripped.startswith("{") or "successful" not in stripped:
            return outcome
        try:
            value = json.loads(stripped)
        except (ValueError, RecursionError):
            return outcome
    if isinstance(value, Mapping) and value.get("successful") is False:
        return {**outcome, "error": True, "error_type": "api_error", "_tool_output_error": True}
    return outcome
