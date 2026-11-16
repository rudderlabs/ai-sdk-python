"""``mcp`` 2.x: observe the final JSON-RPC response of each tracked request, for ``error_message``.

Server middleware can still replace an error after the SDK's middleware sees it, so a failed request's
event waits for the response the client receives, matched by request id. Two private paths write them:

- the stream path (stdio, SSE, stateful Streamable HTTP, in-memory): ``JSONRPCDispatcher._handle_request``
  runs one request in its own task and answers it through ``JSONRPCDispatcher._write``;
- the modern (2026-07-28) Streamable HTTP entry: ``_streamable_http_modern._to_jsonrpc_response``.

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
from collections.abc import Awaitable
from typing import Any

from .mcp import _response, _ResponseCapture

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
        token = _response.set(capture)
        try:
            return await handle(self, *args, **kwargs)
        finally:
            capture.flush()  # no-op once the response write flushed it
            _response.reset(token)

    @functools.wraps(write)
    async def observed_write(self: Any, message: Any, *args: Any, **kwargs: Any) -> Any:
        capture = _response.get()
        if capture is None or not capture.matches(message):
            return await write(self, message, *args, **kwargs)
        try:
            out = await write(self, message, *args, **kwargs)
        except BaseException:
            capture.flush()
            raise
        capture.flush(message)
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
    respond = getattr(module, "_to_jsonrpc_response", None)
    if not callable(respond):
        _missing("mcp.server._streamable_http_modern", "_to_jsonrpc_response")
        return
    if getattr(respond, _PATCHED, False):
        return

    @functools.wraps(respond)
    async def observed_response(request_id: Any, coro: Awaitable[Any], *args: Any, **kwargs: Any) -> Any:
        # The method is unknown here; the middleware records it when it holds an event.
        capture = _ResponseCapture(request_id, dispatch=_dispatch_of(coro))
        token = _response.set(capture)
        message: Any = None
        try:
            message = await respond(request_id, coro, *args, **kwargs)
            return message
        finally:
            capture.flush(message if message is not None and capture.matches(message) else None)
            _response.reset(token)

    setattr(observed_response, _PATCHED, True)
    setattr(module, "_to_jsonrpc_response", observed_response)  # noqa: B010 (private name, checked above)
