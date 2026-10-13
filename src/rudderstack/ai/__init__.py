"""RudderStack AI events: product analytics for AI features, through your RudderStack client.

Every answer your app gives produces one ``ai_response_received`` with totals, however many
model calls, agents or tool steps it took, joined to the prompt and to later feedback by
``interaction_id``. Events follow the AI events spec v0.2.

Core API (this module): :func:`configure`, :func:`register_price`, :func:`ai_context`,
:func:`ai_interaction`, :func:`ai_task`, :func:`start_interaction`, :func:`track_action`, :func:`flush`.

Integrations (import explicitly; each needs its extra installed):

* ``rudderstack.ai.openai``: :func:`~rudderstack.ai.openai.wrap_openai`
* ``rudderstack.ai.anthropic``: :func:`~rudderstack.ai.anthropic.wrap_anthropic`
* ``rudderstack.ai.langchain``: :class:`~rudderstack.ai.langchain.RudderStackCallbackHandler`
* ``rudderstack.ai.claude_agent_sdk``: :func:`~rudderstack.ai.claude_agent_sdk.tracked_query`

Request middleware (no extra; imports no framework): ``rudderstack.ai.middleware`` for Starlette/FastAPI,
Django and Flask, taking the browser's identity from the RudderStack JavaScript SDK's cookies.
"""

from ._classify import Classifier, Turn
from ._core import (
    SPEC_VERSION,
    ActionType,
    AIContext,
    AITask,
    AnalyticsClient,
    Interaction,
    ResponseStatus,
    ToolRule,
    Trigger,
    aflush,
    ai_context,
    ai_interaction,
    ai_task,
    configure,
    current_context,
    current_interaction,
    flush,
    shutdown,
    start_interaction,
    track_action,
)
from ._pricing import Price, clear_prices, register_price
from ._proxy import unwrap
from ._version import __version__

__all__ = [
    "SPEC_VERSION",
    "AIContext",
    "AITask",
    "ActionType",
    "AnalyticsClient",
    "Classifier",
    "Interaction",
    "Price",
    "ResponseStatus",
    "ToolRule",
    "Trigger",
    "Turn",
    "__version__",
    "aflush",
    "ai_context",
    "ai_interaction",
    "ai_task",
    "clear_prices",
    "configure",
    "current_context",
    "current_interaction",
    "flush",
    "register_price",
    "shutdown",
    "start_interaction",
    "track_action",
    "unwrap",
]
