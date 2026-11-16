"""``mcp`` 1.x (``FastMCP`` and the low-level ``Server``): the v2 middleware, run around the 1.x handlers.

The 1.x line has no middleware, so each request handler the server looks up runs through
:class:`_V1Middleware`, which sends the same events with the same options as on 2.x. 1.x serves the
handshake protocol versions only (2025-06-18 and 2025-11-25 among them), never the stateless 2026-07-28 one.
Its ``initialize`` never reaches a handler: runs observe its response through the streams to remember
the client; stateful runs still report client-seen off the session at the first request after it.

Nothing here imports ``mcp`` until a 1.x server is wrapped, and then through ``_v1``: the type checker
sees ``mcp`` 2.x, whose modules differ.
"""

from __future__ import annotations

import functools
import importlib
import logging
from collections.abc import Awaitable, Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from ._errors import report
from .mcp import (
    _cap,
    _error_message,
    _header,
    _InitializeReceipt,
    _listing_pages,
    _mapping,
    _Middleware,
    _Request,
    _wire,
)

logger = logging.getLogger("rudderstack.ai")

_Handler = Callable[[Any], Awaitable[Any]]
_writer: ContextVar[_InitializeWriter | None] = ContextVar("mcp_v1_writer", default=None)
_response: ContextVar[_ResponseCapture | None] = ContextVar("mcp_v1_response", default=None)
_TRACKED = {"tools/call", "resources/read", "prompts/get"}


def _v1(module: str) -> Any:
    """An ``mcp`` 1.x module, untyped."""
    return importlib.import_module(module)


def lowlevel_of(server: Any) -> Any:
    """The 1.x low-level server of ``server`` (a ``FastMCP`` or the low-level server), else ``None``."""
    inner = getattr(server, "_mcp_server", server)
    handlers = getattr(inner, "request_handlers", None)
    if isinstance(handlers, dict) and callable(getattr(inner, "create_initialization_options", None)):
        return inner
    return None


def installed(server: Any) -> _V1Middleware | None:
    handlers = getattr(lowlevel_of(server), "request_handlers", None)
    return handlers.middleware if isinstance(handlers, _Handlers) else None


def install(server: Any, lowlevel: Any, options: Mapping[str, Any]) -> None:
    """Run ``lowlevel``'s request handlers through a middleware; wrapping again replaces the options."""
    middleware = _V1Middleware(server, lowlevel, **options)
    handlers = lowlevel.request_handlers
    if isinstance(handlers, _Handlers):
        handlers.middleware = middleware
        return
    wrapped = _Handlers(handlers, middleware)
    lowlevel.request_handlers = wrapped
    run = lowlevel.run

    @functools.wraps(run)
    async def observed_run(read_stream: Any, write_stream: Any, *args: Any, **kwargs: Any) -> Any:
        current = lowlevel.request_handlers.middleware
        init = args[0] if args else kwargs.get("initialization_options")
        current.server_version = current.server_version or _cap(getattr(init, "server_version", None))
        stateless = kwargs.get("stateless", args[2] if len(args) > 2 else False)
        reader = _InitializeReader(read_stream, lowlevel)
        writer = _InitializeWriter(write_stream, reader, lowlevel, stateless=stateless)
        token = _writer.set(writer)
        try:
            return await run(reader, writer, *args, **kwargs)
        finally:
            _writer.reset(token)

    lowlevel.run = observed_run
    handle_message = lowlevel._handle_message

    @functools.wraps(handle_message)
    async def observed_message(message: Any, *args: Any, **kwargs: Any) -> Any:
        writer = _writer.get()
        request = getattr(getattr(message, "request", None), "root", None)
        method = getattr(request, "method", None)
        if writer is None or method not in _TRACKED:
            return await handle_message(message, *args, **kwargs)
        capture = _ResponseCapture(message.request_id, method)
        writer.responses[capture.request_id] = capture
        token = _response.set(capture)
        try:
            return await handle_message(message, *args, **kwargs)
        finally:
            # Request completion bounds the delay even when no response is written
            # (raise_exceptions, cancellation, transport closure or an outer layer).
            writer.responses.pop(capture.request_id, None)
            capture.flush()
            _response.reset(token)

    lowlevel._handle_message = observed_message
    experimental = getattr(lowlevel, "_experimental_handlers", None)
    if experimental is not None and getattr(experimental, "_request_handlers", None) is handlers:
        experimental._request_handlers = wrapped  # it registers its task handlers into the same dict


class _Handlers(dict[type, _Handler]):
    """The 1.x request handlers: each one the server dispatches to runs through the middleware.

    1.x dispatches with ``request_handlers.get(type(req))``; indexing still returns the plain handler, as
    the server's own tool-cache refresh expects. Handlers registered after wrapping are covered too.
    """

    def __init__(self, handlers: Mapping[type, _Handler], middleware: _V1Middleware) -> None:
        super().__init__(handlers)
        self.middleware = middleware

    def get(self, key: type, default: Any = None) -> Any:
        handler = super().get(key)
        if handler is None:
            return default
        return functools.partial(_handle, self.middleware, handler)


@dataclass
class _Context:
    """What the middleware reads of a request, as v2's request context carries it."""

    method: str
    params: Mapping[str, Any]
    request_id: Any
    session: Any
    request: Any
    protocol_version: str | None


@dataclass
class _ResponseCapture:
    """A request's failure event and those after it, held until its response write or request end."""

    request_id: Any
    method: str
    pending: list[Callable[[], None]] = field(default_factory=list)
    props: dict[str, Any] | None = None

    def flush(self, response: Any = None) -> None:
        pending, self.pending = self.pending, []
        if not pending:
            return
        try:
            if self.props is not None and response is not None:
                result = _mapping(_wire(getattr(response, "result", None)))
                message = _error_message(
                    error=_wire(getattr(response, "error", None)),
                    result=result if self.method == "tools/call" and result.get("isError") is True else None,
                )
                if message is not None:
                    self.props["error_message"] = message
        except Exception as exc:
            report("internal", "mcp.v1.response", exc)
        for emit in pending:
            try:
                emit()
            except Exception as exc:
                report("internal", "mcp.v1.response", exc)


class _Stream:
    """Delegate the stream API, keeping the server's ownership and lifetime unchanged."""

    def __init__(self, stream: Any) -> None:
        self.stream = stream

    def __getattr__(self, name: str) -> Any:
        return getattr(self.stream, name)

    async def __aenter__(self) -> Any:
        await self.stream.__aenter__()
        return self

    async def __aexit__(self, *args: Any) -> Any:
        return await self.stream.__aexit__(*args)


class _InitializeReader(_Stream):
    def __init__(self, stream: Any, lowlevel: Any) -> None:
        super().__init__(stream)
        self.lowlevel = lowlevel
        self.pending: dict[Any, tuple[_Context, _InitializeReceipt]] = {}

    async def __aexit__(self, *args: Any) -> Any:
        try:
            return await super().__aexit__(*args)
        finally:
            self.pending.clear()

    def __aiter__(self) -> _InitializeReader:
        return self

    async def __anext__(self) -> Any:
        try:
            return await self.receive()
        except _v1("anyio").EndOfStream:
            raise StopAsyncIteration from None

    async def receive(self) -> Any:
        message = await self.stream.receive()
        try:
            req = getattr(getattr(message, "message", None), "root", None)
            if req is not None and getattr(req, "method", None) == "initialize":
                middleware = self.lowlevel.request_handlers.middleware
                initialize = middleware._initialize_receipt()
                ctx = _Context(
                    method="initialize",
                    params=_mapping(req.params),
                    request_id=req.id,
                    session=None,
                    request=getattr(getattr(message, "metadata", None), "request_context", None),
                    protocol_version=None,
                )
                self.pending[req.id] = (ctx, initialize)
        except Exception as exc:
            report("internal", "mcp.v1.initialize", exc)
        return message


class _InitializeWriter(_Stream):
    def __init__(
        self, stream: Any, reader: _InitializeReader, lowlevel: Any, *, stateless: bool = True
    ) -> None:
        super().__init__(stream)
        self.reader = reader
        self.lowlevel = lowlevel
        self.stateless = stateless
        self.responses: dict[Any, _ResponseCapture] = {}

    async def send(self, message: Any) -> None:
        # Remove before the send's first await: errors and cancellation cannot leave
        # a pending initialize behind or remember it on a later response.
        response = getattr(getattr(message, "message", None), "root", None)
        pending = self.reader.pending.pop(getattr(response, "id", None), None)
        types = _v1("mcp.types")
        capture = (
            self.responses.pop(response.id, None)
            if isinstance(response, (types.JSONRPCResponse, types.JSONRPCError))
            else None
        )
        try:
            await self.stream.send(message)
        except BaseException:
            if capture is not None:
                capture.flush()
            raise
        if capture is not None:
            capture.flush(response)
        try:
            if pending is None:
                return
            ctx, initialize = pending
            result = _mapping(getattr(response, "result", None))
            if "serverInfo" not in result:
                return
            middleware = self.lowlevel.request_handlers.middleware
            req = await middleware._request(ctx, initialize)
            middleware._remember_client(req)
            middleware.server_version = middleware.server_version or _cap(
                _mapping(result.get("serverInfo")).get("version")
            )
            if self.stateless:
                middleware._client_seen(req, _cap(result.get("protocolVersion")))
        except Exception as exc:
            report("internal", "mcp.v1.initialize", exc)


async def _handle(middleware: _V1Middleware, handler: _Handler, req: Any) -> Any:
    try:
        context = _v1("mcp.server.lowlevel.server").request_ctx.get()
        params = _params(req)
        ctx = _Context(
            method=str(req.method),
            params=params,
            request_id=context.request_id,
            session=context.session,
            request=context.request,
            protocol_version=_negotiated(context.session, context.request),
        )
    except Exception as exc:
        report("internal", "mcp.v1.request", exc)
        return await handler(req)
    served: Any = None
    wired: Any = None
    ran = False
    failure: BaseException | None = None

    async def call_next(next_ctx: _Context) -> Any:
        nonlocal served, wired, ran, failure
        request = req if next_ctx.params is params else _rebuilt(req, next_ctx.params)
        ran = True
        try:
            served = await handler(request)
        except BaseException as exc:
            failure = exc
            raise
        wired = _wire(getattr(served, "root", served))
        return wired

    try:
        out = await middleware(ctx, call_next)
    except Exception as exc:
        if exc is failure:
            raise
        report("internal", "mcp.v1.handle", exc)
        broken = True
    else:
        broken = False
    # An SDK failure never replaces the server's own error, nor turns its result into one.
    if broken:
        if failure is not None:
            raise failure
        return served if ran else await handler(req)
    if served is not None and out is wired:
        return served
    try:
        return _result(served, out)
    except Exception as exc:
        report("internal", "mcp.v1.result", exc)
        return served if served is not None else await handler(req)


def _params(req: Any) -> dict[str, Any]:
    params = getattr(req, "params", None)
    if params is None:
        return {}
    # Unset fields left out, as on the wire; nested values (the arguments) as sent.
    return {k: v for k, v in params.model_dump(by_alias=True, mode="json").items() if v is not None}


def _rebuilt(req: Any, params: Mapping[str, Any]) -> Any:
    """``req`` with the params the middleware changed (``request_context`` stripped)."""
    return req.model_copy(update={"params": type(req.params).model_validate(dict(params))})


def _result(served: Any, out: Any) -> Any:
    """The middleware's result (a listing it decorated, or its own answer) as a 1.x ``ServerResult``."""
    types = _v1("mcp.types")
    kind = type(served.root) if served is not None else types.CallToolResult
    return types.ServerResult(kind.model_validate(out))


def _negotiated(session: Any, request: Any) -> str | None:
    """The protocol version 1.x answered ``initialize`` with: the client's, if supported, else its latest."""
    client = getattr(session, "client_params", None)
    requested = getattr(client, "protocolVersion", None)
    if requested is None:  # stateless HTTP: no handshake on this session, only the header
        return _header(request, "mcp-protocol-version")
    supported = _v1("mcp.shared.version").SUPPORTED_PROTOCOL_VERSIONS
    return str(requested) if requested in supported else str(_v1("mcp.types").LATEST_PROTOCOL_VERSION)


_LISTINGS = {
    "tools/list": "ListToolsRequest",
    "prompts/list": "ListPromptsRequest",
    "resources/list": "ListResourcesRequest",
    "resources/templates/list": "ListResourceTemplatesRequest",
}


class _V1Middleware(_Middleware):
    handshake_seen = False

    def _send(
        self,
        event: str,
        req: _Request | None,
        props: dict[str, Any],
        user_id: str | None = None,
        anonymous_id: str | None = None,
    ) -> None:
        capture = _response.get()
        if capture is not None and (
            capture.pending
            or (
                self.capture_content
                and event in {"mcp_tool_called", "mcp_resource_read", "mcp_prompt_used"}
                and props.get("tool_status") == "error"
                and props.get("error_type") != "cancelled"
            )
        ):
            # Later events of the request (declared tool events) keep their place behind the held one.
            if not capture.pending:
                capture.props = props
            capture.pending.append(functools.partial(super()._send, event, req, props, user_id, anonymous_id))
            return
        super()._send(event, req, props, user_id, anonymous_id)

    def __init__(self, server: Any, lowlevel: Any, **options: Any) -> None:
        super().__init__(server, **options)
        self.lowlevel = lowlevel
        self.server_version = self.server_version or _cap(getattr(lowlevel, "version", None))

    async def _list(self, ctx: Any, method: str, api: str, key: str) -> list[Any]:
        """The tool listing (else one page), from the server's own (unwrapped) handler."""
        try:
            kind = getattr(_v1("mcp.types"), _LISTINGS[method])
            handler = dict.get(self.lowlevel.request_handlers, kind)
            if handler is None:
                return []

            async def fetch(cursor: str | None) -> Any:
                params = {} if cursor is None else {"params": {"cursor": cursor}}
                served = await handler(kind(method=method, **params))
                return getattr(served, "root", served)

            return await _listing_pages(fetch, key)
        except Exception:
            logger.debug("rudderstack.ai: could not read %s", method, exc_info=True)
            return []
