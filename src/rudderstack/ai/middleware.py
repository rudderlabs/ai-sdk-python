"""Request middleware: every interaction in a request takes the browser's identity from its cookies.

Each one wraps the request in :func:`~rudderstack.ai.ai_context` with the request, so interactions get
``anonymousId``, ``context.sessionId`` and a fallback ``userId`` from the RudderStack JavaScript SDK
(v3) cookies. Explicit values still win, and :func:`~rudderstack.ai.ai_task` never reads them.

The ASGI middleware also watches for the client disconnecting: an interaction that ends after it sends
``client_disconnected: true``. WSGI servers (Django, Flask) don't report a disconnect.

Importing this module imports no web framework.

* Starlette / FastAPI: ``app.add_middleware(AIContextMiddleware)``
* Django: ``"rudderstack.ai.middleware.DjangoAIContextMiddleware"`` in ``MIDDLEWARE``
* Flask: ``init_flask(app)``
"""

from __future__ import annotations

import contextlib
import inspect
from collections.abc import Awaitable, Callable, Iterator, MutableMapping
from typing import Any

from ._core import RequestState, ai_context, request_state
from ._errors import guard, report

__all__ = ["AIContextMiddleware", "DjangoAIContextMiddleware", "init_flask"]

_Scope = MutableMapping[str, Any]
_ASGIApp = Callable[[_Scope, Any, Any], Awaitable[None]]
_Manager = Callable[[], contextlib.AbstractContextManager[Any]]


def _open(where: str, *managers: _Manager) -> contextlib.ExitStack:
    """Enter the request's context; when that fails the request runs untracked, never fails."""
    scope = contextlib.ExitStack()
    with guard(where):
        for manager in managers:
            scope.enter_context(manager())
    return scope


@contextlib.contextmanager
def _request(where: str, *managers: _Manager) -> Iterator[None]:
    scope = _open(where, *managers)
    try:
        yield  # the app's own exceptions pass through unchanged
    finally:
        with guard(where):
            scope.close()


class AIContextMiddleware:
    """ASGI middleware (Starlette, FastAPI or any ASGI app) for HTTP and WebSocket requests."""

    def __init__(self, app: _ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: _Scope, receive: Any, send: Any) -> None:
        """Run the request inside :func:`~rudderstack.ai.ai_context`; other scopes pass through."""
        if scope.get("type") not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        state = RequestState()

        async def watched() -> Any:
            message = await receive()
            if isinstance(message, dict) and message.get("type") in (
                "http.disconnect",
                "websocket.disconnect",
            ):
                state.disconnected = True
            return message

        with _request("middleware.asgi", lambda: ai_context(request=scope), lambda: request_state(state)):
            await self.app(scope, watched, send)


class DjangoAIContextMiddleware:
    """Django middleware, sync and async."""

    sync_capable = True
    async_capable = True

    def __init__(self, get_response: Callable[[Any], Any]) -> None:
        self.get_response = get_response
        self._async = inspect.iscoroutinefunction(get_response)
        if self._async:
            inspect.markcoroutinefunction(self)  # Django then awaits this middleware

    def __call__(self, request: Any) -> Any:
        """Run the request inside :func:`~rudderstack.ai.ai_context`."""
        if self._async:
            return self._acall(request)
        with _request("middleware.django", lambda: ai_context(request=request)):
            return self.get_response(request)

    async def _acall(self, request: Any) -> Any:
        with _request("middleware.django", lambda: ai_context(request=request)):
            return await self.get_response(request)


_FLASK_SCOPE = "_rudderstack_ai_context"


def init_flask[AppT](app: AppT) -> AppT:
    """Register ``before_request`` / ``teardown_request`` hooks on a Flask app (or blueprint).

    Returns:
        The app, for chaining.
    """

    def enter() -> None:
        from flask import g, request

        setattr(g, _FLASK_SCOPE, _open("middleware.flask", lambda: ai_context(request=request)))

    def leave(_: BaseException | None) -> None:
        from flask import g

        scope = g.pop(_FLASK_SCOPE, None)
        if scope is None:
            return
        try:
            scope.close()
        except ValueError:  # torn down in another contextvars context; the request's context ends anyway
            pass
        except Exception as exc:
            report("internal", "middleware.flask", exc)

    flask_app: Any = app  # a Flask app or blueprint; Flask is not a dependency
    flask_app.before_request(enter)
    flask_app.teardown_request(leave)
    return app
