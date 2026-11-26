"""Compatibility imports for the OTel-independent span policy."""

from .._span_event import (  # noqa: I001
    ANONYMOUS_ID_ATTRIBUTE as ANONYMOUS_ID_ATTRIBUTE,
    CONVERSATION_ID_ATTRIBUTE as CONVERSATION_ID_ATTRIBUTE,
    INTERACTION_ID_ATTRIBUTE as INTERACTION_ID_ATTRIBUTE,
    SCHEMA_VERSION as SCHEMA_VERSION,
    TRUNCATION_SUFFIX as TRUNCATION_SUFFIX,
    as_count as as_count,
    as_string as as_string,
    default_resolve_identity as default_resolve_identity,
    gen_ai_summary as gen_ai_summary,
    is_ai_span as is_ai_span,
    message_size as message_size,
    truncate_to_fit as truncate_to_fit,
)
