"""Which span attributes and events carry prompt or completion content.

These lists are identical in the Node.js SDK (``@rudderstack/ai/tracing``); change both together.
"""

from __future__ import annotations

import re

CONTENT_ATTRIBUTE_KEYS: tuple[str, ...] = (
    # OpenTelemetry GenAI semantic conventions
    "gen_ai.input.messages",
    "gen_ai.output.messages",
    "gen_ai.system_instructions",
    "gen_ai.tool.call.arguments",
    "gen_ai.tool.call.result",
    "gen_ai.retrieval.documents",
    "gen_ai.retrieval.query.text",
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
    "ai.response.providerMetadata",
)
"""Attribute keys holding content, removed (from spans and span events) unless capture is on.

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

_KEYS = frozenset(CONTENT_ATTRIBUTE_KEYS)

NEVER_EXPORTED_ATTRIBUTE_PREFIXES: tuple[str, ...] = ("ai.request.headers.",)
"""Attribute key prefixes removed from every span, with or without content capture (request headers)."""


def is_content_attribute(key: str) -> bool:
    """Whether the attribute ``key`` holds prompt or completion content.

    Deprecated as a ``rudderstack.ai.tracing`` export: internal, removed in 1.0.
    """
    return key in _KEYS or key.startswith(CONTENT_ATTRIBUTE_PREFIXES)


def is_content_event(name: str) -> bool:
    """Whether the span event ``name`` carries content and is dropped entirely.

    Deprecated as a ``rudderstack.ai.tracing`` export: internal, removed in 1.0.
    """
    return name in CONTENT_EVENT_NAMES or CONTENT_EVENT_NAME_PATTERN.search(name) is not None
