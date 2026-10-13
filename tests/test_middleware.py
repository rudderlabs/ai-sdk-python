"""Request middleware (rudderstack.ai.middleware) in real Starlette, FastAPI, Django and Flask apps."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from typing import Any

import django
import pytest
from django.conf import settings
from django.http import HttpRequest, HttpResponse, JsonResponse
from django.urls import path

from rudderstack.ai import ai_interaction, ai_task, current_context, track_action
from rudderstack.ai._cookies import cookie_header
from rudderstack.ai.middleware import AIContextMiddleware, DjangoAIContextMiddleware, init_flask
from test_cookies import ANON, BROWSER

SESSION_ID = 1728000000123


def ids(event: dict[str, Any]) -> tuple[Any, Any, Any]:
    return event.get("userId"), event.get("anonymousId"), event["context"].get("sessionId")


def answer() -> dict[str, str]:
    """A request handler's work: one interaction, one action, one background task."""
    with ai_interaction(conversation_id="c1") as turn:
        pass
    track_action("feedback_given", interaction_id=turn.id, conversation_id="c1")
    with ai_task("follow-up", parent_interaction_id=None):
        pass
    return {"interaction_id": turn.id}


def assert_stitched(analytics: Any) -> None:
    names = analytics.names()
    assert names == [
        "ai_user_prompt_created",
        "ai_response_received",
        "ai_user_action",
        "ai_response_received",
    ]
    user_events, task = analytics.events[:3], analytics.events[3]
    assert {ids(e) for e in user_events} == {("browser_user", ANON, SESSION_ID)}
    assert ids(task) == (None, "ai_system", None)  # a background task never acts as the visitor
    assert current_context() is None  # nothing leaks out of the request


# --------------------------------------------------------------------------- Starlette / FastAPI


def starlette_app() -> Any:
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route, WebSocketRoute
    from starlette.websockets import WebSocket

    async def chat(_: Any) -> JSONResponse:
        return JSONResponse(answer())

    def sync_chat(_: Any) -> JSONResponse:  # runs in a thread pool, with a copy of the context
        return JSONResponse(answer())

    async def socket(websocket: WebSocket) -> None:
        await websocket.accept()
        await websocket.send_json(answer())
        await websocket.close()

    app = Starlette(
        routes=[Route("/chat", chat), Route("/sync-chat", sync_chat), WebSocketRoute("/ws", socket)]
    )
    app.add_middleware(AIContextMiddleware)
    return app


@pytest.mark.parametrize("route", ["/chat", "/sync-chat"])
def test_starlette(analytics, route):
    from starlette.testclient import TestClient

    with TestClient(starlette_app()) as client:
        assert client.get(route, headers={"cookie": BROWSER}).status_code == 200
    assert_stitched(analytics)


def test_starlette_websocket(analytics):
    from starlette.testclient import TestClient

    with (
        TestClient(starlette_app()) as client,
        client.websocket_connect("/ws", headers={"cookie": BROWSER}) as ws,
    ):
        ws.receive_json()
    assert_stitched(analytics)


def test_fastapi(analytics):
    pytest.importorskip("fastapi", reason="installed with the examples (uv sync --all-packages)")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()
    app.add_middleware(AIContextMiddleware)
    app.get("/chat")(lambda: answer())
    with TestClient(app) as client:
        assert client.get("/chat", headers={"cookie": BROWSER}).status_code == 200
    assert_stitched(analytics)


async def test_asgi_lifespan_passes_through():
    seen: list[str] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        seen.append(scope["type"])
        assert current_context() is None

    await AIContextMiddleware(app)({"type": "lifespan"}, None, None)
    assert seen == ["lifespan"]


# --------------------------------------------------------------------------- Django


def django_chat(_: HttpRequest) -> HttpResponse:
    return JsonResponse(answer())


async def django_async_chat(_: HttpRequest) -> HttpResponse:
    return JsonResponse(answer())


urlpatterns = [path("chat", django_chat), path("async-chat", django_async_chat)]


@pytest.fixture(scope="module")
def django_app() -> None:
    if not settings.configured:
        settings.configure(
            SECRET_KEY="test-only",
            ROOT_URLCONF=__name__,
            ALLOWED_HOSTS=["testserver"],
            MIDDLEWARE=["rudderstack.ai.middleware.DjangoAIContextMiddleware"],
            INSTALLED_APPS=[],
        )
        django.setup()


def test_django_request_shape(django_app):
    request = HttpRequest()
    request.META["HTTP_COOKIE"] = "a=1"
    assert cookie_header(request) == "a=1"


def test_django(analytics, django_app):
    from django.test import Client

    assert Client().get("/chat", HTTP_COOKIE=BROWSER).status_code == 200
    assert_stitched(analytics)


async def test_django_async(analytics, django_app):
    from django.test import AsyncClient

    response = await AsyncClient().get("/async-chat", headers={"cookie": BROWSER})
    assert response.status_code == 200
    assert_stitched(analytics)


async def test_django_middleware_is_awaitable_in_async_mode():
    async def get_response(request: Any) -> str:
        return "ok"

    middleware = DjangoAIContextMiddleware(get_response)
    import inspect

    assert inspect.iscoroutinefunction(middleware)
    assert await middleware({"HTTP_COOKIE": BROWSER}) == "ok"


# --------------------------------------------------------------------------- Flask


def test_flask(analytics):
    from flask import Flask

    app = Flask(__name__)
    assert init_flask(app) is app
    app.get("/chat")(answer)
    # use_cookies=False: the client's own cookie jar would replace the header.
    response = app.test_client(use_cookies=False).get("/chat", headers={"Cookie": BROWSER})
    assert response.status_code == 200
    assert_stitched(analytics)


# --------------------------------------------------------------------------- imports


def test_importing_loads_no_web_framework():
    code = textwrap.dedent("""
        import sys
        import rudderstack.ai
        import rudderstack.ai.middleware
        frameworks = ("starlette", "fastapi", "django", "flask", "werkzeug", "asgiref")
        loaded = sorted(m for m in sys.modules if m.split(".")[0] in frameworks)
        assert not loaded, loaded
        print("ok")
    """)
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
