"""``mcp`` 2.x: observe final JSON-RPC responses for ``error_message``, matched by request ID.

Streams use ``JSONRPCDispatcher._handle_request`` and ``JSONRPCDispatcher._write``. Modern HTTP uses
``_streamable_http_modern.handle_modern_request`` (also bound in ``streamable_http_manager``) and
``_to_jsonrpc_response``; events wait for the final ASGI body write because middleware can replace errors.
Task-local ``_ResponseCapture`` holds failure events until request end, omitting ``error_message``
when no response was seen. Paths with missing private hooks are left alone and omit the field.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import logging
from collections.abc import Awaitable, Callable
from typing import Any, cast

from .mcp import _WANTED, _observe_elicitation_write, _response, _ResponseCapture, delivering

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
    try:
        _install_handler_result()
    except Exception:
        logger.debug("rudderstack.ai: cannot read MCP tool handler results", exc_info=True)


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
            with _observe_elicitation_write(message, getattr(self, "_write_stream", None)):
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


def _install_handler_result() -> None:
    """Leave a tool handler's own result on the capture that asked for it, before it is serialized."""
    runner = getattr(importlib.import_module("mcp.server.runner"), "ServerRunner", None)
    serialize = getattr(runner, "_serialize", None)
    if runner is None or not callable(serialize):
        logger.debug(
            "rudderstack.ai: mcp.server.runner lacks ServerRunner._serialize; "
            "a rule's picks from a tool handler's own objects are not matched to the response"
        )
        return
    if getattr(serialize, _PATCHED, False):
        return

    @functools.wraps(serialize)
    def observed_serialize(self: Any, *args: Any, **kwargs: Any) -> Any:
        capture = _response.get()
        if capture is not None and capture.handler is _WANTED:
            capture.handler = args[2] if len(args) > 2 else kwargs.get("result")
        return serialize(self, *args, **kwargs)

    setattr(observed_serialize, _PATCHED, True)
    runner._serialize = observed_serialize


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
        if (capture.pending or capture.result_jobs or capture.input_keys is not None) and capture.matches(
            message
        ):
            capture.snapshot(message)
        return message

    setattr(observed_request, _PATCHED, True)
    setattr(observed_response, _PATCHED, True)
    setattr(module, "_to_jsonrpc_response", observed_response)  # noqa: B010
    setattr(module, "handle_modern_request", observed_request)  # noqa: B010
    setattr(manager, "handle_modern_request", observed_request)  # noqa: B010
