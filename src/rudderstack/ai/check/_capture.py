"""Reading JSONL captures, with the same rules in every AI SDK's checker."""

import json
import re
from typing import Any

EXTRA_HINT = "rudderstack.ai.check needs the `check` extra: pip install 'rudderstack-ai[check]'"
_LINE_BREAK = re.compile(r"\r\n|\r|\n")


class CaptureError(Exception):
    """A capture, schema or dependency the checker cannot use: exit code 2."""


def _no_constant(name: str) -> Any:
    raise ValueError(name)  # NaN and Infinity are not JSON


def load(path: str) -> list[dict[str, Any]]:
    """Every JSON object in a JSONL file, in order; blank lines are skipped."""
    try:
        with open(path, "rb") as f:
            text = f.read().decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise CaptureError(f"{path}: cannot read file") from exc
    messages = []
    for number, line in enumerate(_LINE_BREAK.split(text), 1):
        if not line.strip(" \t\f\v"):
            continue
        try:
            message = json.loads(line, parse_constant=_no_constant)
        except ValueError as exc:
            raise CaptureError(f"{path}:{number}: not valid JSON") from exc
        if not isinstance(message, dict):
            raise CaptureError(f"{path}:{number}: not a JSON object")
        messages.append(message)
    return messages


def obj(value: Any) -> dict[str, Any]:
    """The value if it is a JSON object, else an empty one: malformed fields read as absent."""
    return value if isinstance(value, dict) else {}


def tracks(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Track calls with an event name; messages without ``type`` are track calls."""
    return [
        m
        for m in messages
        if m.get("type", "track") == "track" and isinstance(m.get("event"), str) and m["event"]
    ]
