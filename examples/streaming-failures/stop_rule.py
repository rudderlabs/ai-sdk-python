"""When the simulated user presses stop, shared with the tests that cut the recorded stream there.

Once the second parallel tool call starts streaming its input, or at the final ``message_delta`` when the
model made fewer calls.
"""

from collections.abc import Callable
from typing import Any


def _get(event: Any, key: str) -> Any:
    return event.get(key) if isinstance(event, dict) else getattr(event, key, None)


def stop_rule() -> Callable[[Any], bool]:
    tool_blocks: list[Any] = []

    def stops_here(event: Any) -> bool:
        kind = _get(event, "type")
        if kind == "content_block_start" and _get(_get(event, "content_block"), "type") == "tool_use":
            tool_blocks.append(_get(event, "index"))
        if (
            kind == "content_block_delta"
            and _get(_get(event, "delta"), "type") == "input_json_delta"
            and len(tool_blocks) >= 2
            and _get(event, "index") == tool_blocks[1]
        ):
            return True
        return bool(kind == "message_delta")

    return stops_here
