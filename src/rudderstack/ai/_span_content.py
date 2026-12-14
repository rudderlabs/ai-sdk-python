"""Which span attributes and events carry prompt, completion or error text.

These lists are identical in the Node.js SDK (``@rudderstack/ai/tracing``); change both together.
"""

from __future__ import annotations

import re

CONTENT_ATTRIBUTE_KEYS: tuple[str, ...] = (
    # Exception text is content in every attribute location, including non-exception events.
    "exception.message",
    "exception.stacktrace",
    # OpenTelemetry GenAI semantic conventions
    "gen_ai.input.messages",
    "gen_ai.output.messages",
    "gen_ai.system_instructions",
    "gen_ai.tool.call.arguments",
    "gen_ai.tool.call.result",
    "gen_ai.retrieval.documents",
    "gen_ai.retrieval.query.text",
    "anthropic.tool_result.content",
    # OpenInference
    "input.value",
    "output.value",
    "llm.prompt_template.template",
    "llm.prompt_template.variables",
    "reranker.query",
    # Vercel AI SDK
    "ai.response.text",
    "ai.response.object",
    "ai.response.reasoning",
    "ai.response.toolCalls",
    "ai.response.files",
    "ai.response.providerMetadata",
    "ai.toolCall.args",
    "ai.toolCall.result",
    "ai.request.text",
    "ai.value",
    "ai.values",
    "ai.embedding",
    "ai.embeddings",
    "ai.documents",
    "ai.ranking",
    "ai.decision.state",
    "ai.decision.questions",
    "ai.decision.answers",
    # OpenLLMetry (Traceloop) workflow and task spans
    "traceloop.entity.input",
    "traceloop.entity.output",
    # Pydantic AI (instrumentation v1-v5; tool keys before v3, gen_ai.tool.call.* after)
    "pydantic_ai.all_messages",
    "all_messages_events",
    "final_result",
    "tool_arguments",
    "tool_response",
    "pydantic_ai.tool.deferral.metadata",
    "pydantic_ai.decision.state",
    "pydantic_ai.decision.questions",
    "pydantic_ai.decision.route_questions",
    "pydantic_ai.decision.answers",
    "model_request_parameters",
    "model_settings",
    "embedding_settings",
    # Tool descriptions and schemas (GenAI semconv: opt-in, may be sensitive)
    "gen_ai.tool.definitions",
    # Mirascope ops: request and response messages, traced call arguments and outputs, annotations
    "mirascope.response.messages",
    "mirascope.response.content",
    "mirascope.trace.arg_values",
    "mirascope.trace.output",
    "mirascope.annotation.reasoning",
    # Vercel AI SDK snake_case tool calls (Eve)
    "ai.response.tool_calls",
)
"""Known content keys removed from span, event, resource, scope and link attributes unless capture is on.

Deprecated as a ``rudderstack.ai.tracing`` export: internal, removed in 1.0.
"""

CONTENT_ATTRIBUTE_PREFIXES: tuple[str, ...] = (
    # Legacy GenAI semconv: gen_ai.prompt.0.content, gen_ai.completion.0.content, ...
    "gen_ai.prompt",
    "gen_ai.completion",
    # OpenInference
    "llm.input_messages",
    "llm.output_messages",
    "llm.prompts",
    "retrieval.documents",
    "embedding.embeddings",
    "reranker.input_documents",
    "reranker.output_documents",
    # Vercel AI SDK: ai.prompt, ai.prompt.messages, ai.prompt.tools, ai.prompt.toolChoice
    "ai.prompt",
)
"""Attribute key prefixes (plain ``startswith``) holding content.

Deprecated as a ``rudderstack.ai.tracing`` export: internal, removed in 1.0.
"""

OUTPUT_ATTRIBUTE_KEYS: frozenset[str] = frozenset(
    name
    for name in CONTENT_ATTRIBUTE_KEYS
    if name.startswith("ai.response.")
    or name
    in {
        "gen_ai.output.messages",
        "gen_ai.tool.call.result",
        "output.value",
        "ai.toolCall.result",
        "ai.value",
        "ai.values",
        "ai.embedding",
        "ai.embeddings",
        "ai.ranking",
        "ai.decision.answers",
        "traceloop.entity.output",
        "pydantic_ai.all_messages",
        "all_messages_events",
        "final_result",
        "tool_response",
        "pydantic_ai.decision.answers",
        "mirascope.response.messages",
        "mirascope.response.content",
        "mirascope.trace.output",
        "mirascope.annotation.reasoning",
    }
)
"""Supported output content keys, shared with the privacy content key list."""

OUTPUT_ATTRIBUTE_PREFIXES: tuple[str, ...] = tuple(
    prefix
    for prefix in CONTENT_ATTRIBUTE_PREFIXES
    if prefix
    in {"gen_ai.completion", "llm.output_messages", "embedding.embeddings", "reranker.output_documents"}
)
"""Supported output content prefixes, shared with the privacy content prefix list."""

CONTENT_EVENT_NAMES: tuple[str, ...] = (
    "gen_ai.choice",
    "gen_ai.client.inference.operation.details",
)
"""Span events dropped entirely unless capture is on.

Deprecated as a ``rudderstack.ai.tracing`` export: internal, removed in 1.0.
"""

CONTENT_EVENT_NAME_PATTERN = re.compile(r"^gen_ai\..+\.message$")
"""Span events named ``gen_ai.<role>.message`` (user, system, assistant, tool) are dropped too.

Deprecated as a ``rudderstack.ai.tracing`` export: internal, removed in 1.0.
"""

SCOPED_CONTENT_ATTRIBUTE_KEYS: dict[str, tuple[str, ...]] = {
    # Pydantic AI image generation prompts and embedding inputs
    "pydantic-ai": ("prompt", "inputs"),
    # Mirascope's native error text (its default tracer names); handled like exception.message
    "mirascope.llm": ("error.message",),
    "mirascope.ops": ("error.message",),
    # Eve agent spans: the session title and a channel's delivered input come from the user's message
    "eve.agent": ("agent.session.title", "agent.channel.delivery.input"),
}
"""Generic attribute keys that are content only on spans from the named instrumentation scope."""

_KEYS = frozenset(CONTENT_ATTRIBUTE_KEYS)

NEVER_EXPORTED_ATTRIBUTE_PREFIXES: tuple[str, ...] = (
    "ai.request.headers.",
    "http.request.header.",
    "http.response.header.",
)
"""Attribute key prefixes removed from every span, with or without content capture (request headers)."""

NEVER_EXPORTED_ATTRIBUTE_KEYS: frozenset[str] = frozenset(
    {
        "client.address",
        "http.client_ip",
        "net.peer.ip",
        "network.peer.address",
        "user_agent.original",
        "http.user_agent",
        "url.full",
        "url.path",
        "url.query",
        "http.url",
        "http.target",
    }
)
"""Attribute keys removed from every span: the client's address, user agent and full URLs (with
``export_all_spans``, HTTP server spans carry them). ``http.route`` stays."""


TOOL_CALL_CONTENT_ATTRIBUTE_KEYS: tuple[str, ...] = (
    "gen_ai.tool.call.arguments",
    "gen_ai.tool.call.result",
    "anthropic.tool_result.content",
    "ai.toolCall.args",
    "ai.toolCall.result",
    "tool_arguments",
    "tool_response",
)
"""Content keys of the ``tool_calls`` span kind (``capture_content["spans"]["tool_calls"]``): tool
arguments and results. Every other content key and content event is the ``messages`` kind. Identical
in every SDK (``span-content-keys-v0.1.json`` ``toolCallAttributeKeys``)."""

HTTP_URL_ATTRIBUTE_KEYS: tuple[str, ...] = ("url.path", "url.full", "http.url", "http.target")
"""Always-stripped keys kept with ``capture_content["spans"]["http"]``: ``url.path`` as is, the full
URLs with the query string (and fragment) cut. Identical in every SDK (``httpAttributeKeys``)."""


def is_never_exported(key: str) -> bool:
    """Whether the attribute ``key`` is removed from every span, whatever content capture says."""
    return key in NEVER_EXPORTED_ATTRIBUTE_KEYS or key.startswith(NEVER_EXPORTED_ATTRIBUTE_PREFIXES)


def is_content_attribute(key: str, scope: str | None = None) -> bool:
    """Whether the attribute ``key`` holds prompt, completion or error text on a span from ``scope``.

    Deprecated as a ``rudderstack.ai.tracing`` export: internal, removed in 1.0.
    """
    return (
        key in _KEYS
        or key.startswith(CONTENT_ATTRIBUTE_PREFIXES)
        or (scope is not None and key in SCOPED_CONTENT_ATTRIBUTE_KEYS.get(scope, ()))
    )


def is_content_event(name: str) -> bool:
    """Whether the span event ``name`` carries content and is dropped entirely.

    Deprecated as a ``rudderstack.ai.tracing`` export: internal, removed in 1.0.
    """
    return name in CONTENT_EVENT_NAMES or CONTENT_EVENT_NAME_PATTERN.search(name) is not None
