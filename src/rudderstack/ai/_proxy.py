"""Wrap provider clients and streams without monkeypatching.

:class:`ClientProxy` delegates every attribute to the real client and swaps in
interceptors only at specific paths (e.g. ``("chat", "completions", "create")``).
The original client is never modified, so Langfuse, Datadog or any other
instrumentation on the same SDK keeps working.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any, cast

from ._core import Interaction, logger, safe_call
from ._span import finish_wrapper, wrapper_details

Path = tuple[str, ...]
Interceptor = Callable[[Callable[..., Any]], Callable[..., Any]]

_REWRAP = ("with_options", "copy")  # these return a new client: keep it instrumented


class ClientProxy:
    """Attribute-forwarding proxy that instruments selected method paths."""

    __slots__ = ("_interceptors", "_path", "_rewrap", "_target")

    def __init__(
        self,
        target: Any,
        interceptors: dict[Path, Interceptor],
        path: Path = (),
        rewrap: Callable[[Any], Any] | None = None,
    ) -> None:
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_path", path)
        object.__setattr__(self, "_interceptors", interceptors)
        # Wraps a client that with_options() / copy() returns (default: the same interceptors).
        object.__setattr__(self, "_rewrap", rewrap or (lambda client: ClientProxy(client, interceptors)))

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._target, name)
        if not self._path and name in _REWRAP:
            return _rewrapping(attr, self._rewrap)
        path = (*self._path, name)
        if path in self._interceptors:
            return self._interceptors[path](attr)
        if any(key[: len(path)] == path for key in self._interceptors):
            return ClientProxy(attr, self._interceptors, path)
        return attr

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._target, name, value)

    def __dir__(self) -> list[str]:
        return dir(self._target)

    def __repr__(self) -> str:
        return f"<rudderstack.ai wrapped {self._target!r}>"

    def __enter__(self) -> ClientProxy:
        self._target.__enter__()
        return self

    def __exit__(self, *exc_info: Any) -> Any:
        return self._target.__exit__(*exc_info)

    async def __aenter__(self) -> ClientProxy:
        await self._target.__aenter__()
        return self

    async def __aexit__(self, *exc_info: Any) -> Any:
        return await self._target.__aexit__(*exc_info)

    @property
    def unwrapped(self) -> Any:
        """The original client."""
        return self._target


def unwrap[T](client: T) -> T:
    """Return the original client of a wrapped one (or the client itself)."""
    return cast(T, client.unwrapped) if isinstance(client, ClientProxy) else client


def _rewrapping(method: Callable[..., Any], rewrap: Callable[[Any], Any]) -> Callable[..., Any]:
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return rewrap(method(*args, **kwargs))

    return wrapper


class StreamObserver:
    """Per-stream state. Subclasses implement :meth:`on_chunk` and :meth:`finish`."""

    def on_chunk(self, chunk: Any) -> bool:
        """Inspect a chunk. Return ``False`` to hide it from the caller."""
        return True

    def finish(self, status: str | None, exc: BaseException | None) -> None:
        """Report the stream: ``status`` is ``None`` (completed), ``cancelled`` or ``error``."""
        raise NotImplementedError


class _StreamProxyBase:
    def __init__(self, stream: Any, observer: StreamObserver, interaction: Interaction | None) -> None:
        self._stream = stream
        self._observer = observer
        self._done = False
        self._owner_task: asyncio.Task[Any] | None = None
        self._interaction = interaction
        if interaction is not None:
            interaction.track_stream(self)

    def _finish(self, status: str | None, exc: BaseException | None = None) -> None:
        if not self._done:
            self._done = True
            if self._owner_task is not None:
                self._owner_task.remove_done_callback(self._task_done)
                self._owner_task = None
            if self._interaction is not None:
                safe_call(self._interaction.untrack_stream, self)
            details = getattr(self._observer, "details", None) or {}
            with wrapper_details(details, completion=True):
                safe_call(self._observer.finish, status, exc)
            handle = details.get("wrapper_span")
            if handle is not None and not handle.ended:
                safe_call(self._finish_span, handle)
                handle._end("span_capture_error", failed=True)

    def _task_done(self, task: asyncio.Task[Any]) -> None:
        self._owner_task = None
        if task.cancelled() and not self._done:
            handle = (getattr(self._observer, "details", None) or {}).get("wrapper_span")
            if handle is not None and not handle.ended:
                safe_call(self._finish_span, handle, "cancelled")
                handle._end("cancelled", failed=True)

    def _finish_span(self, handle: Any, error_type: str = "span_capture_error") -> None:
        finish_wrapper(
            handle,
            handle.interaction,
            {
                "provider": getattr(self._observer, "provider", None),
                "model": getattr(self._observer, "model", None),
                "error_type": error_type,
                "usage_known": False,
            },
        )

    def finish_cancelled(self) -> None:
        """Report the stream as cancelled if it hasn't finished (called when its interaction ends)."""
        self._finish("cancelled")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


class SyncStreamProxy(_StreamProxyBase):
    """Wraps a provider's sync stream; reports on completion, early close (``cancelled``) or error."""

    def __init__(self, stream: Any, observer: StreamObserver, interaction: Interaction | None = None) -> None:
        super().__init__(stream, observer, interaction)
        self._iterator: Iterator[Any] | None = None

    def __iter__(self) -> Iterator[Any]:
        # A fresh generator: CPython closes it as soon as a `for` loop breaks, so an
        # abandoned stream is reported as cancelled right away.
        try:
            with wrapper_details(getattr(self._observer, "details", None)):
                iterator = iter(self._stream)
            while True:
                with wrapper_details(getattr(self._observer, "details", None)):
                    try:
                        chunk = next(iterator)
                    except StopIteration:
                        break
                    visible = safe_call(self._observer.on_chunk, chunk) is not False
                if visible:
                    yield chunk
        except GeneratorExit:
            self._finish("cancelled")
            # The caller stopped early: release the HTTP response too.
            closer = getattr(self._stream, "close", None)
            if closer is not None:
                with wrapper_details(getattr(self._observer, "details", None)):
                    safe_call(closer)
            raise
        except BaseException as exc:
            self._finish("error", exc)
            raise
        else:
            self._finish(None)

    def __next__(self) -> Any:
        if self._iterator is None:
            self._iterator = iter(self)
        return next(self._iterator)

    def __enter__(self) -> SyncStreamProxy:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying stream; reports it as cancelled if unfinished."""
        try:
            closer = getattr(self._stream, "close", None)
            if closer is not None:
                with wrapper_details(getattr(self._observer, "details", None)):
                    closer()
        finally:
            self._finish("cancelled")


class AsyncStreamProxy(_StreamProxyBase):
    """Async counterpart of :class:`SyncStreamProxy`."""

    def __init__(self, stream: Any, observer: StreamObserver, interaction: Interaction | None = None) -> None:
        super().__init__(stream, observer, interaction)
        self._iterator: AsyncIterator[Any] | None = None
        handle = (getattr(observer, "details", None) or {}).get("wrapper_span")
        if handle is not None and handle.span_id:
            with contextlib.suppress(RuntimeError):
                self._owner_task = asyncio.current_task()
            if self._owner_task is not None:
                self._owner_task.add_done_callback(self._task_done)

    async def _iterate(self) -> AsyncIterator[Any]:
        try:
            with wrapper_details(getattr(self._observer, "details", None)):
                iterator = aiter(self._stream)
            while True:
                with wrapper_details(getattr(self._observer, "details", None)):
                    try:
                        chunk = await anext(iterator)
                    except StopAsyncIteration:
                        break
                    visible = safe_call(self._observer.on_chunk, chunk) is not False
                if visible:
                    yield chunk
        except GeneratorExit:
            self._finish("cancelled")
            # The caller closed the iterator early: release the HTTP response too.
            closer = getattr(self._stream, "close", None)
            if closer is not None:
                try:
                    with wrapper_details(getattr(self._observer, "details", None)):
                        result = closer()
                        if inspect.isawaitable(result):
                            await result
                except Exception:
                    logger.debug("rudderstack.ai: failed to close stream", exc_info=True)
            raise
        except BaseException as exc:
            self._finish("error", exc)
            raise
        else:
            self._finish(None)

    def __aiter__(self) -> AsyncIterator[Any]:
        if self._iterator is None:
            self._iterator = self._iterate()
        return self._iterator

    async def __anext__(self) -> Any:
        return await anext(self.__aiter__())

    async def __aenter__(self) -> AsyncStreamProxy:
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.close()

    async def close(self) -> None:
        """Close the underlying stream; reports it as cancelled if unfinished."""
        try:
            closer = getattr(self._stream, "close", None)
            if closer is not None:
                with wrapper_details(getattr(self._observer, "details", None)):
                    result = closer()
                    if inspect.isawaitable(result):
                        await result
        finally:
            self._finish("cancelled")


def is_async_stream(obj: Any) -> bool:
    """Whether a provider stream is async."""
    return hasattr(obj, "__aiter__")
