"""Stream lifecycle fakes shared by completion and pause tests."""

import asyncio
from typing import Any


def stream_manager(stream):
    class Manager:
        def __enter__(self) -> Any:
            return stream

        def __exit__(self, *args: Any) -> None:
            pass

        async def __aenter__(self) -> Any:
            return stream

        async def __aexit__(self, *args: Any) -> None:
            pass

    return Manager


def blocked_raw_stream(blocked, aborted):
    class Raw:
        async def __aiter__(self) -> Any:
            blocked.set()
            await asyncio.Event().wait()
            yield None

        async def close(self) -> None:
            aborted.set()

    return Raw


def recorded_chunks(reads):
    async def chunks() -> Any:
        reads.append(True)
        yield "chunk"

    return chunks


def buffered_stream(source, reenter):
    class BufferedStream:
        def finish_cancelled(self):
            if source == "finalizer":
                reenter()

    return BufferedStream


def blocked_close(closed):
    async def close(self) -> None:
        closed.append(True)
        await asyncio.Event().wait()

    return close
