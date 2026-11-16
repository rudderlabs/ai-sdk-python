"""Recognize a forced single named tool, independently of framework markers."""

from collections.abc import Mapping
from typing import Any


def _object(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    dump = getattr(value, "model_dump", None)
    return dump(by_alias=True, exclude_none=True) if callable(dump) else {}


def _name(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def forced_tool_name(request: Any) -> str | None:
    """Return the request's forced name, or None for automatic/unnamed choices."""
    r = _object(request)
    choice = _object(r.get("tool_choice", r.get("toolChoice")))
    if choice.get("type") == "function":
        return _name(_object(choice.get("function")).get("name", choice.get("name")))
    if choice.get("type") == "tool":
        return _name(choice.get("name", choice.get("toolName")))
    config = _object(r.get("config"))
    tools = _object(
        r.get("toolConfig", r.get("tool_config", config.get("toolConfig", config.get("tool_config"))))
    )
    bedrock = _name(_object(_object(tools.get("toolChoice")).get("tool")).get("name"))
    if bedrock:
        return bedrock
    gemini = _object(tools.get("functionCallingConfig", tools.get("function_calling_config")))
    allowed = gemini.get("allowedFunctionNames", gemini.get("allowed_function_names"))
    return (
        _name(allowed[0])
        if gemini.get("mode") == "ANY" and isinstance(allowed, list) and len(allowed) == 1
        else None
    )
