"""``mcp`` 2.x: observe the final JSON-RPC response of each tracked request, for ``error_message``.

Server middleware can still replace an error after the SDK's middleware sees it, so a failed request's
event waits for the response the client receives, matched by request id. Two private paths write them:

- the stream path (stdio, SSE, stateful Streamable HTTP, in-memory): ``JSONRPCDispatcher._handle_request``
  runs one request in its own task and answers it through ``JSONRPCDispatcher._write``;
- the modern (2026-07-28) Streamable HTTP entry: ``_streamable_http_modern.handle_modern_request`` (also
  bound in ``streamable_http_manager``) builds the response with ``_to_jsonrpc_response``; the event goes
  out after the final ASGI body write.

Each request installs a :class:`_ResponseCapture` in the task's context; the middleware runs inline in that
task and holds its failure event there. Events always go out when the request ends, without
``error_message`` if no response was seen. A path whose private names are missing is left alone, and the
field stays out on it.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import logging
from collections.abc import Awaitable, Callable
from typing import Any, cast

from .mcp import _response, _ResponseCapture, delivering

logger = logging.getLogger("rudderstack.ai")

_TRACKED = {"tools/call", "resources/read", "prompts/get"}
_PATCHED = "__rudderstack_ai_observed__"
_installed = False


def install() -> None:
    """Patch both response paths once per process. Never raises."""
    global _installed
    if _installed:
        return
    _installed = True
    try:
        _install_stream()
    except Exception:
        logger.debug("rudderstack.ai: cannot observe MCP responses on the stream path", exc_info=True)
    try:
        _install_modern()
    except Exception:
        logger.debug("rudderstack.ai: cannot observe MCP responses on modern HTTP", exc_info=True)


def _missing(where: str, *names: str) -> None:
    logger.debug(
        "rudderstack.ai: %s lacks %s; error_message is left out on this path", where, ", ".join(names)
    )


def _install_stream() -> None:
    module = importlib.import_module("mcp.shared.jsonrpc_dispatcher")
    dispatcher = getattr(module, "JSONRPCDispatcher", None)
    handle = getattr(dispatcher, "_handle_request", None)
    write = getattr(dispatcher, "_write", None)
    if dispatcher is None or not callable(handle) or not callable(write):
        _missing(
            "mcp.shared.jsonrpc_dispatcher", "JSONRPCDispatcher._handle_request", "JSONRPCDispatcher._write"
        )
        return
    if getattr(handle, _PATCHED, False):
        return

    @functools.wraps(handle)
    async def observed_request(self: Any, *args: Any, **kwargs: Any) -> Any:
        req = args[0] if args else kwargs.get("req")
        method = getattr(req, "method", None)
        if method not in _TRACKED:
            return await handle(self, *args, **kwargs)
        capture = _ResponseCapture(
            getattr(req, "id", None), method, dispatch=args[1] if len(args) > 1 else kwargs.get("dctx")
        )
        capture.writer = self
        writes = getattr(getattr(self, "_write_stream", None), "writes", None)
        if method == "tools/call" and writes is not None:
            writes.track(capture)
        token = _response.set(capture)
        try:
            return await handle(self, *args, **kwargs)
        finally:
            if not capture.deferred:
                capture.flush()
            _response.reset(token)

    @functools.wraps(write)
    async def observed_write(self: Any, message: Any, *args: Any, **kwargs: Any) -> Any:
        capture = _response.get()
        # Only the dispatcher that opened the capture: an in-memory peer's task can inherit the context.
        if capture is None or capture.writer is not self or not capture.matches(message):
            return await write(self, message, *args, **kwargs)
        capture.snapshot(message)
        try:
            with delivering(capture):
                out = await write(self, message, *args, **kwargs)
        except BaseException:
            capture.flush()
            raise
        if not capture.deferred:
            capture.flush(True)
        return out

    setattr(observed_request, _PATCHED, True)
    setattr(observed_write, _PATCHED, True)
    dispatcher._handle_request = observed_request
    dispatcher._write = observed_write


def _dispatch_of(coro: Any) -> Any:
    """The dispatch context ``serve_one`` was called with (an unstarted coroutine's arguments)."""
    try:
        return inspect.getcoroutinelocals(coro).get("dctx")
    except Exception:
        return None


def _install_modern() -> None:
    module = importlib.import_module("mcp.server._streamable_http_modern")
    manager = importlib.import_module("mcp.server.streamable_http_manager")
    respond = getattr(module, "_to_jsonrpc_response", None)
    serve = getattr(module, "handle_modern_request", None)
    if (
        not callable(respond)
        or not callable(serve)
        or getattr(manager, "handle_modern_request", None) is not serve
    ):
        _missing(
            "mcp.server._streamable_http_modern",
            "_to_jsonrpc_response",
            "handle_modern_request (as streamable_http_manager uses it)",
        )
        return
    if getattr(respond, _PATCHED, False):
        return
    serve = cast(Callable[..., Awaitable[Any]], serve)
    respond = cast(Callable[..., Awaitable[Any]], respond)

    @functools.wraps(serve)
    async def observed_request(*args: Any, **kwargs: Any) -> Any:
        # The ASGI send is the last argument: the event waits for the final body to go out.
        send = kwargs["send"] if "send" in kwargs else args[-1]
        capture = _ResponseCapture(None)

        async def observed_send(message: Any) -> None:
            final = message.get("type") == "http.response.body" and not message.get("more_body", False)
            try:
                await send(message)
            except BaseException:
                capture.flush()
                raise
            if final:
                capture.flush(True)

        if "send" in kwargs:
            kwargs["send"] = observed_send
        else:
            args = (*args[:-1], observed_send)
        token = _response.set(capture)
        try:
            return await serve(*args, **kwargs)
        finally:
            capture.flush()  # no-op once the final write flushed it
            _response.reset(token)

    @functools.wraps(respond)
    async def observed_response(request_id: Any, coro: Awaitable[Any], *args: Any, **kwargs: Any) -> Any:
        capture = _response.get()
        if capture is None or capture.closed or capture.request_id is not None:
            return await respond(request_id, coro, *args, **kwargs)
        # The method is unknown here; the middleware records it when it holds an event.
        capture.request_id, capture.dispatch = request_id, _dispatch_of(coro)
        message = await respond(request_id, coro, *args, **kwargs)
        if (capture.pending or capture.result_jobs) and capture.matches(message):
            capture.snapshot(message)
        return message

    setattr(observed_request, _PATCHED, True)
    setattr(observed_response, _PATCHED, True)
    # Private names, checked above.
    setattr(module, "_to_jsonrpc_response", observed_response)  # noqa: B010
    setattr(module, "handle_modern_request", observed_request)  # noqa: B010
    setattr(manager, "handle_modern_request", observed_request)  # noqa: B010
