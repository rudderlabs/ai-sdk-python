"""RudderStack AI events: product analytics for AI features, through your RudderStack client.

Every answer your app gives produces one ``ai_response_received`` with totals, however many
model calls, agents or tool steps it took, joined to the prompt and to later feedback by
``interaction_id``. Events follow the AI events spec v0.4.

Core API (this module): :func:`configure`, :func:`register_price`, :func:`ai_context`,
:func:`ai_interaction`, :func:`ai_task`, :func:`start_interaction`, :func:`track_action`,
:func:`track_classification`, :func:`track_score`, :func:`mask_text`, :func:`flush`, :func:`shutdown`.

Integrations (import explicitly; each needs its extra installed):

* ``rudderstack.ai.openai``: :func:`~rudderstack.ai.openai.wrap_openai`
* ``rudderstack.ai.anthropic``: :func:`~rudderstack.ai.anthropic.wrap_anthropic`
* ``rudderstack.ai.bedrock``: :func:`~rudderstack.ai.bedrock.wrap_bedrock`
* ``rudderstack.ai.google_genai``: :func:`~rudderstack.ai.google_genai.wrap_google_genai`
* ``rudderstack.ai.langchain``: :class:`~rudderstack.ai.langchain.RudderStackCallbackHandler`
* ``rudderstack.ai.claude_agent_sdk``: :func:`~rudderstack.ai.claude_agent_sdk.tracked_query`
* ``rudderstack.ai.openai_agents``: :func:`~rudderstack.ai.openai_agents.tracked_run`
* ``rudderstack.ai.litellm``: :func:`~rudderstack.ai.litellm.instrument_litellm`

Request middleware (no extra; imports no framework): ``rudderstack.ai.middleware`` for Starlette/FastAPI,
Django and Flask, taking the browser's identity from the RudderStack JavaScript SDK's cookies.
"""

from ._bounded import DEFAULT_LIMITS, Limits
from ._capture import CaptureContent, SpanCapture
from ._classify import Classifier, EvaluateFn, EvaluationTurn, Turn
from ._core import (
    SPEC_VERSION,
    SYSTEM_ANONYMOUS_ID,
    ActionType,
    AIContext,
    AITask,
    AnalyticsClient,
    BlockReason,
    Confidence,
    Interaction,
    InteractionScope,
    InteractionUsage,
    InteractionUsageEntry,
    PauseReason,
    ResponseStatus,
    Surface,
    ToolRule,
    Trigger,
    aflush,
    ai_context,
    ai_interaction,
    ai_task,
    ashutdown,
    classify_error,
    configure,
    current_context,
    current_interaction,
    error_type_for_exception,
    flush,
    mask_text,
    propagate,
    shutdown,
    start_interaction,
    status_for_exception,
    track_action,
    track_classification,
    track_limit_reached,
    track_score,
)
from ._core import (
    WRAPPER_NAME as LIBRARY_NAME,
)
from ._errors import ErrorInfo, ErrorKind, OnError, RudderStackAIError
from ._join import join_interaction
from ._pricing import (
    CreditCall,
    CreditsFn,
    LongContextPrice,
    Price,
    clear_prices,
    estimate_cost,
    register_price,
    register_prices,
)
from ._proxy import unwrap
from ._span import SpanHandle, span
from ._version import __version__

__all__ = [
    "DEFAULT_LIMITS",
    "LIBRARY_NAME",
    "SPEC_VERSION",
    "SYSTEM_ANONYMOUS_ID",
    "AIContext",
    "AITask",
    "ActionType",
    "AnalyticsClient",
    "BlockReason",
    "CaptureContent",
    "Classifier",
    "Confidence",
    "CreditCall",
    "CreditsFn",
    "ErrorInfo",
    "ErrorKind",
    "EvaluateFn",
    "EvaluationTurn",
    "Interaction",
    "InteractionScope",
    "InteractionUsage",
    "InteractionUsageEntry",
    "Limits",
    "LongContextPrice",
    "OnError",
    "PauseReason",
    "Price",
    "ResponseStatus",
    "RudderStackAIError",
    "SpanCapture",
    "SpanHandle",
    "Surface",
    "ToolRule",
    "Trigger",
    "Turn",
    "__version__",
    "aflush",
    "ai_context",
    "ai_interaction",
    "ai_task",
    "ashutdown",
    "classify_error",
    "clear_prices",
    "configure",
    "current_context",
    "current_interaction",
    "error_type_for_exception",
    "estimate_cost",
    "flush",
    "join_interaction",
    "mask_text",
    "propagate",
    "register_price",
    "register_prices",
    "shutdown",
    "span",
    "start_interaction",
    "status_for_exception",
    "track_action",
    "track_classification",
    "track_limit_reached",
    "track_score",
    "unwrap",
]
