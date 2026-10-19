"""Django app: DjangoAIContextMiddleware takes each request's identity from the browser SDK's cookies.

One view answers with a wrapped OpenAI client. Its events carry the browser's ``anonymousId`` and
``context.sessionId`` (and ``userId`` as a fallback) from the RudderStack JavaScript SDK cookies.
Run: ``uv run main.py``, then POST to http://127.0.0.1:8000/api/chat (or $PORT).
"""

import atexit
import json
import os
import secrets
import sys
from pathlib import Path

import openai
import rudderstack.analytics as rudder_analytics
from django.conf import settings
from django.core.management import execute_from_command_line
from django.http import HttpRequest, JsonResponse
from django.urls import path
from django.views.decorators.http import require_POST
from dotenv import load_dotenv
from openai import OpenAI

from rudderstack.ai import ai_interaction, configure, flush, register_price
from rudderstack.ai.openai import wrap_openai

load_dotenv(Path(__file__).with_name(".env"))

# Your existing RudderStack setup; rudderstack-ai sends its events through it.
rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True)
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
# No prices ship with rudderstack-ai: register yours (USD per 1M tokens) to get total_cost_usd.
register_price(MODEL, input_per_mtok=0.15, output_per_mtok=0.6, cached_input_per_mtok=0.075)
client = wrap_openai(OpenAI())  # reads OPENAI_API_KEY, and OPENAI_BASE_URL when set
atexit.register(flush)  # deliver queued events when the server stops

settings.configure(
    SECRET_KEY=secrets.token_urlsafe(),  # no sessions or signed cookies in this demo
    ROOT_URLCONF=__name__,
    ALLOWED_HOSTS=["127.0.0.1", "localhost"],
    # Every request runs inside ai_context(request=...): interactions read its rl_* cookies.
    MIDDLEWARE=["rudderstack.ai.middleware.DjangoAIContextMiddleware"],
    INSTALLED_APPS=[],
)


@require_POST
def chat(request: HttpRequest) -> JsonResponse:
    question = json.loads(request.body)["message"]
    # Identity comes from the cookies. With authentication, pass user_id=<the signed-in user's ID>:
    # the rl_user_id cookie is only a fallback, set by the browser.
    try:
        with ai_interaction(feature="django_chat", prompt_text=question) as interaction:
            reply = client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": question}]
            )
            answer = reply.choices[0].message.content or ""
            interaction.end(response_text=answer)
    except openai.OpenAIError as exc:
        # The interaction already recorded the failure (response_status "error"); just report it.
        return JsonResponse({"error": f"AI request failed: {type(exc).__name__}"}, status=502)
    return JsonResponse({"answer": answer, "interaction_id": interaction.id})


urlpatterns = [path("api/chat", chat)]

if __name__ == "__main__":
    port = os.getenv("PORT", "8000")
    execute_from_command_line([sys.argv[0], "runserver", f"127.0.0.1:{port}", "--noreload"])
