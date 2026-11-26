"""Compatibility imports for the OTel-independent span policy."""

from .._span_content import (  # noqa: I001
    CONTENT_ATTRIBUTE_KEYS as CONTENT_ATTRIBUTE_KEYS,
    CONTENT_ATTRIBUTE_PREFIXES as CONTENT_ATTRIBUTE_PREFIXES,
    CONTENT_EVENT_NAME_PATTERN as CONTENT_EVENT_NAME_PATTERN,
    CONTENT_EVENT_NAMES as CONTENT_EVENT_NAMES,
    NEVER_EXPORTED_ATTRIBUTE_KEYS as NEVER_EXPORTED_ATTRIBUTE_KEYS,
    is_content_attribute as is_content_attribute,
    is_content_event as is_content_event,
)
