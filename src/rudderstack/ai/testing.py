"""A RudderStack client that records every call to a JSONL file, for ``python -m rudderstack.ai.check``.

Use it in the harness or test that drives your app, never in production. Make it the app's own RudderStack
client where the app builds that client (its factory, module or dependency injection; in tests, the existing
mock or override), before the app calls :func:`rudderstack.ai.configure` and reads its switches. Then the AI
events, the app's legacy calls and the captures with a switch off all go through it. Calling ``configure()``
with a recorder after the app started would miss the legacy calls::

    from rudderstack.ai.testing import Recorder

    app.analytics = Recorder("events.jsonl")  # wherever the app's rudderstack.analytics client comes from
"""

import json
import threading
from typing import Any

__all__ = ["Recorder"]

# rudder-sdk-python's Client parameter order, so positional calls record the same keys as keyword calls.
_TAIL = ("context", "timestamp", "anonymous_id", "integrations", "message_id")
_PARAMS = {
    "track": ("user_id", "event", "properties", *_TAIL),
    "identify": ("user_id", "traits", *_TAIL),
    "page": ("user_id", "category", "name", "properties", *_TAIL),
    "screen": ("user_id", "category", "name", "properties", *_TAIL),
    "group": ("user_id", "group_id", "traits", *_TAIL),
    "alias": ("previous_id", "user_id", "context", "timestamp", "integrations", "message_id"),
}


class Recorder:
    """Stands in for a ``rudderstack.analytics`` client: appends each call as one ``{"type": ..., ...}`` line.

    Lines are written as calls arrive, so a crash still leaves a capture. Thread-safe.
    """

    def __init__(self, path: str = "events.jsonl") -> None:
        self.path = path
        self._lock = threading.Lock()
        # a run that sends nothing (AI switch off, new install) still leaves a capture; never truncated, and a
        # capture without a final line break gets one, so the next record starts its own line
        with open(path, "ab+") as f:
            f.seek(0, 2)
            if f.tell():
                f.seek(-1, 2)
                if f.read(1) not in (b"\n", b"\r"):
                    f.write(b"\n")

    def _record(
        self, kind: str, args: tuple[Any, ...], message: dict[str, Any]
    ) -> tuple[bool, dict[str, Any]]:
        names = _PARAMS[kind]
        if len(args) > len(names):
            raise TypeError(f"Recorder.{kind} takes at most {len(names)} arguments")
        given = {**dict(zip(names, args, strict=False)), **message}
        # the method names the type; identities are stringified, as rudder-sdk-python does before sending
        fields = {k: v for k, v in given.items() if v is not None and k != "type"}
        for key in ("user_id", "anonymous_id"):
            if key in fields:
                fields[key] = str(fields[key])
        recorded = {"type": kind, **fields}
        line = json.dumps(recorded, default=str)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        return True, recorded  # what rudder-sdk-python returns for a queued message

    def track(self, *args: Any, **message: Any) -> tuple[bool, dict[str, Any]]:
        """Record a track call."""
        return self._record("track", args, message)

    def identify(self, *args: Any, **message: Any) -> tuple[bool, dict[str, Any]]:
        """Record an identify call."""
        return self._record("identify", args, message)

    def page(self, *args: Any, **message: Any) -> tuple[bool, dict[str, Any]]:
        """Record a page call."""
        return self._record("page", args, message)

    def screen(self, *args: Any, **message: Any) -> tuple[bool, dict[str, Any]]:
        """Record a screen call."""
        return self._record("screen", args, message)

    def group(self, *args: Any, **message: Any) -> tuple[bool, dict[str, Any]]:
        """Record a group call."""
        return self._record("group", args, message)

    def alias(self, *args: Any, **message: Any) -> tuple[bool, dict[str, Any]]:
        """Record an alias call."""
        return self._record("alias", args, message)

    def flush(self) -> None:
        """Writes are unbuffered: nothing to send."""

    def join(self) -> None:
        """Nothing runs in the background."""

    def shutdown(self) -> None:
        """Nothing to close."""
