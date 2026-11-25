"""Client-sent interaction IDs count only as UUIDs or 32 hex digits: readable test labels as fixed UUIDs."""

import uuid


def ia(label: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"rudderstack-ai-test:{label}"))
