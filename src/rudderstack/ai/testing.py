"""A RudderStack client that records events to a JSONL file, for ``python -m rudderstack.ai.check``.

Use it in the harness or test that drives your app, never in production::

    from rudderstack.ai import configure
    from rudderstack.ai.testing import Recorder

    configure(analytics=Recorder("events.jsonl"))
"""

import json
import threading
from typing import Any

__all__ = ["Recorder"]


class Recorder:
    """Appends every track call to a JSONL file, one ``{"type": "track", ...}`` object per line."""

    def __init__(self, path: str = "events.jsonl") -> None:
        self.path = path
        self._lock = threading.Lock()

    def track(self, *args: Any, **message: Any) -> None:
        """Record one track call (rudder-sdk-python keyword arguments: ``user_id``, ``event``, ...)."""
        if args:
            raise TypeError("Recorder.track takes keyword arguments only, as rudderstack-ai passes them")
        line = json.dumps({"type": "track", **message}, default=str)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def flush(self) -> None:
        """Writes are unbuffered: nothing to send."""
