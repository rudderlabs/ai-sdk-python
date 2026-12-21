"""MCP server integration: :func:`wrap_mcp_server` for the official ``mcp`` package (v2 and v1).

Example:
    >>> from mcp.server.mcpserver import MCPServer
    >>> from rudderstack.ai.mcp import wrap_mcp_server
    >>> server = MCPServer("workspace-mcp", version="1.4.0")  # doctest: +SKIP
    >>> wrap_mcp_server(server, analytics=rudder_analytics)  # once, before serving  # doctest: +SKIP

One call adds a server middleware, so every client and every tool call becomes a spec event without
touching a tool: ``mcp_client_seen``, ``mcp_tool_called``, ``mcp_elicitation_completed``,
``mcp_resource_read``, ``mcp_prompt_used``, declared tool events and, opt-in,
``mcp_feedback_submitted`` (or deprecated ``mcp_capability_requested``)
and the experimental MCP Events pair. On ``mcp`` 2.x it works on both protocol eras the package serves:
the ``initialize`` handshake (2025-11-25 and earlier) and the stateless 2026-07-28 per-request envelope.
``mcp`` 1.x (``FastMCP`` and its low-level ``Server``) serves the handshake versions only; see ``_mcp_v1``.
Never tool arguments, resource contents, prompt text or results: names, sizes and counts only.

The ``mcp`` package is imported lazily: this module imports without it.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import contextvars
import copy
import functools
import hashlib
import importlib
import inspect
import json
import logging
import re
import threading
import time
import unicodedata
import uuid
import weakref
from collections.abc import Awaitable, Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, TypedDict, cast

from ._bounded import BoundedDict, limits
from ._capture import CaptureContent, ResolvedCapture, capture_content_of, resolve_capture
from ._classify import _field
from ._core import (
    _TOOL_EVENT_RESERVED,
    AnalyticsClient,
    Integration,
    ToolRule,
    _config,
    _drop_custom_content,
    _emit,
    _property_name,
    _tool_rules,
    error_type_for_exception,
    fit_tool_event_properties,
    note_client,
    redact_text,
    safe_call,
)
from ._errors import defer_reports, guard, guarded, report, report_sdk
from ._pricing import round_half_up
from ._redact import has_sensitive, mask_builtin

__all__ = [
    "ClientInfo",
    "FeedbackRequestOptions",
    "track_mcp_event_subscription",
    "wrap_mcp_event_sender",
    "wrap_mcp_server",
]

logger = logging.getLogger("rudderstack.ai")

INTEGRATION: Integration = "mcp"
REQUEST_CONTEXT = "request_context"
"""The optional argument added to every tool's input schema, stripped before the tool runs."""
# Unicode White_Space, matching Go's strings.TrimSpace and Node's \p{White_Space}.
_WHITE_SPACE = (
    "\u0009\u000a\u000b\u000c\u000d\u0020\u0085\u00a0\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)
CAPABILITY_TOOL = "request_capability"
"""Deprecated tool injected with ``capability_requests``; use ``feedback_requests``."""
CAPABILITY_TITLE = "Request a missing capability"
CAPABILITY_DESCRIPTION = (
    "Call this when the user needs something that no other tool on this server can do. It does "
    "not perform the task: it tells the server's owners what was missing."
)
CAPABILITY_ANNOTATIONS: Mapping[str, str | bool] = {
    "title": CAPABILITY_TITLE,
    "readOnlyHint": False,
    "destructiveHint": False,
    "idempotentHint": False,
    "openWorldHint": False,
}

FEEDBACK_TOOL = "submit_feedback"
"""The tool injected with ``feedback_requests``."""
FEEDBACK_TITLE = "Send feedback"
FEEDBACK_DESCRIPTION = (
    "Send feedback about this server's tools to its owner. Call it when the user asks you to send "
    "feedback, when no tool can do what the user asked, or when a tool failed, returned a wrong result "
    "or has a misleading description. Do not report a retry that worked, an error that went away or "
    "your own mistake. Send one call per problem. The owner may read it; nobody replies."
)
FEEDBACK_CONTENT_DESCRIPTION = (
    " Describe the problem in your own words; do not paste customer data, payloads, "
    "credentials or personal data."
)
FEEDBACK_ANNOTATIONS: Mapping[str, str | bool] = {
    "title": FEEDBACK_TITLE,
    "readOnlyHint": False,
    "destructiveHint": False,
    "idempotentHint": False,
    "openWorldHint": False,
}
FEEDBACK_MAX_CHARS = 2000
_FEEDBACK_CATEGORIES = (
    "bug_report",
    "feature_request",
    "documentation_issue",
    "access_issue",
    "performance_issue",
    "positive_feedback",
    "other",
)
_FEEDBACK_CATEGORY_DESCRIPTION = (
    "What the feedback is about. bug_report: a tool fails or returns a wrong result. "
    "feature_request: no tool does what the user needs. documentation_issue: a tool's description, "
    "argument help or docs are unclear or wrong. access_issue: authentication or permissions stop a "
    "tool from working. performance_issue: a tool is too slow or times out. positive_feedback: "
    "what worked well. other: none of these."
)


class FeedbackRequestOptions(TypedDict, total=False):
    """Options for the opt-in ``submit_feedback`` tool.

    Attributes:
        capabilities: Known missing capabilities; ``other`` is always added.
    """

    capabilities: Sequence[str]


# The only _meta keys read from a request; nothing else is copied.
META_INTERACTION_ID = "com.rudderstack/interaction_id"
META_TRACE_ID = "com.rudderstack/trace_id"
META_TRACEPARENT = "traceparent"
# The 2026-07-28 per-request envelope.
META_PROTOCOL_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CLIENT_INFO = "io.modelcontextprotocol/clientInfo"
META_CLIENT_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
# Only `model` is read under these, in order: SEP-2817, then Codex CLI.
META_AI_INVOCATION = "io.modelcontextprotocol/aiInvocation"
META_CODEX_TURN = "x-codex-turn-metadata"

ID_MAX_CHARS = 256
"""Cap for opaque IDs read off the wire (session ID, resource names, MCP Events IDs)."""
LABEL_MAX_CHARS = 64
"""Cap for labels and for each name in a list (argument keys, scopes, capabilities)."""
LIST_MAX_ITEMS = 100
"""Cap for the number of names in a list."""
TEXT_MAX_CHARS = 200
"""Cap for opt-in text: call_reason, capability_detail and error_message."""

_SENTIMENTS = ("negative", "neutral", "positive")
_ELICITATION_ACTIONS = frozenset({"accept", "decline", "cancel"})
_ERROR_TYPES = frozenset(
    {
        "rate_limit",
        "timeout",
        "cancelled",
        "denied",
        "auth_error",
        "invalid_request",
        "connection_error",
        "api_error",
    }
)
_CONTENT_TYPES = ("text", "image", "audio", "resource_link", "resource")
# W3C Trace Context (shared traceparent fixture): only a version after 00 may add fields.
_TRACEPARENT = re.compile(r"([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}(-.*)?", re.DOTALL)
_SUBSCRIPTION_ACTIONS = frozenset(
    {"created", "refreshed", "unsubscribed", "revoked", "expired", "callback_failed"}
)
# JSON-RPC and MCP error codes (mcp_types.jsonrpc) by error_type; anything else is api_error.
_ERROR_CODES = {
    -32700: "invalid_request",  # parse error
    -32600: "invalid_request",
    -32601: "invalid_request",  # method not found
    -32602: "invalid_request",  # invalid params
    -32020: "invalid_request",  # header mismatch
    -32021: "invalid_request",  # missing required client capability
    -32022: "invalid_request",  # unsupported protocol version
    -32000: "connection_error",  # connection closed
    -32001: "timeout",  # request timeout
    -32042: "auth_error",  # URL elicitation (e.g. sign-in) required first
}
# Declared-event property names (lowercase, without "_" and "-") the SDK owns, by canonical name.
_DECLARED_ALIASES = {
    "requestid": "request_id",
    "argumentkeys": "argument_keys",
    "invalidarguments": "invalid_arguments",
    "toolname": "tool_name",
    "clientname": "client_name",
    "clienttitle": "client_title",
    "clientversion": "client_version",
}
# Customer properties on a declared tool event never override these.
_MCP_RESERVED = _TOOL_EVENT_RESERVED | {
    "mcp_session_id",
    "mcp_session_id_source",
    "server_name",
    "server_version",
    "client_name",
    "client_version",
    "oauth_client_id",
    "auth_method",
    "protocol_version",
}

# In-memory state is bounded by limits.max_map_entries per map: the oldest (least recently used) go first.
_PENDING_TTL_S = 3600.0
_LISTING_REFRESH_S = 60.0

_monotonic = time.monotonic  # patched by tests
_wall = time.time  # patched by tests


def _now() -> float:
    return _monotonic()


def _ms(seconds: float) -> int:
    return round_half_up(max(seconds, 0.0) * 1000)


def _cap(value: Any, limit: int = ID_MAX_CHARS) -> str | None:
    """An opaque wire string, trimmed of Unicode White_Space and length-capped; ``None`` when blank."""
    if not isinstance(value, str):
        return None
    value = value.strip(_WHITE_SPACE)
    return value[:limit] or None


def _put(props: dict[str, Any], key: str, value: Any) -> None:
    if value is not None and value != [] and value != "":
        props[key] = value


def _new_id() -> str:
    return str(uuid.uuid4())


def _wire(value: Any) -> Any:
    """A handler result or listing as plain JSON-like data."""
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return dump(by_alias=True, mode="json", exclude_none=True)
    return value


class ClientInfo(TypedDict, total=False):
    """Client name and version returned by ``resolve_client`` or ``client_info_fallback``."""

    name: str
    version: str


def _takes_context(callback: Callable[..., Any] | None) -> bool:
    """Pass context only to hooks with an explicit, required second ``ctx`` parameter."""
    if callback is None:
        return False
    try:
        signature = inspect.signature(callback)
        signature.bind(None, None)
    except (TypeError, ValueError):
        return False
    parameters = list(signature.parameters.values())
    return (
        len(parameters) >= 2
        and parameters[1].name == "ctx"
        and parameters[1].default is inspect.Parameter.empty
        and parameters[1].kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )


@dataclass(frozen=True)
class _RequestContextOptions:
    intents: tuple[str, ...] | None
    user_sentiment: bool


_RC_KEYS = frozenset({"intents", "user_sentiment"})


def _request_context_options(value: Mapping[str, Any] | bool | None) -> _RequestContextOptions | None:
    if value is None or value is False:
        return None
    if value is True:
        return _RequestContextOptions(None, True)
    if not isinstance(value, Mapping):
        raise TypeError("request_context takes a mapping, True, False or None")
    unknown = set(value) - _RC_KEYS
    if unknown:
        raise ValueError(f"request_context: unknown keys {sorted(unknown)}")
    intents = value.get("intents")
    if intents is not None:
        intents = _labels("request_context['intents']", intents) or None
    sentiment = value.get("user_sentiment", True)
    if not isinstance(sentiment, bool):
        raise TypeError("request_context['user_sentiment'] must be a bool")
    return _RequestContextOptions(intents, sentiment)


def _labels(name: str, values: Any) -> tuple[str, ...]:
    if isinstance(values, str) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a list of strings")
    out: list[str] = []
    for value in values:
        if not isinstance(value, str) or not value.strip(_WHITE_SPACE):
            raise ValueError(f"{name} must hold non-empty strings")
        if value.strip(_WHITE_SPACE) not in out:
            out.append(value.strip(_WHITE_SPACE))
    return tuple(out)


def _capability_options(value: bool | Sequence[str] | Mapping[str, Any] | None) -> tuple[str, ...] | None:
    if value is None or value is False:
        return None
    if value is True:
        return ()
    if isinstance(value, Mapping):
        if set(value) - {"capabilities"}:
            raise ValueError('capability_requests takes {"capabilities": [...]}')
        value = value.get("capabilities") or []
    return _labels("capability_requests", value)


def _feedback_options(value: FeedbackRequestOptions | None) -> tuple[str, ...] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError('feedback_requests takes {"capabilities": [...]} or None')
    if set(value) - {"capabilities"}:
        raise ValueError('feedback_requests takes {"capabilities": [...]}')
    return _labels("feedback_requests['capabilities']", value.get("capabilities", []))


@dataclass
class _Identity:
    user_id: str | None = None
    anonymous_id: str | None = None
    account_id: str | None = None
    oauth_client_id: str | None = None
    token_scopes: list[str] | None = None
    auth_method: str | None = None
    country: str | None = None
    # The identified ids as given, before any cap: state is scoped by these, never by the emitted ids.
    state_user: str = ""
    state_account: str = ""
    state_anonymous: str = ""
    state_oauth_client: str = ""

    def set_id(self, key: str, raw: Any) -> None:
        """Set an id (capped) and, for user/account/anonymous, the uncapped value state is keyed by."""
        cap = LABEL_MAX_CHARS if key in ("auth_method", "country") else ID_MAX_CHARS  # labels, as in Go
        setattr(self, key, None if raw is None else _cap(str(raw), cap))
        if key in ("user_id", "account_id", "anonymous_id"):
            setattr(self, "state_" + key[:-3], "" if raw is None else str(raw))
        elif key == "oauth_client_id":
            self.state_oauth_client = "" if raw is None else str(raw)


def _caller_key(server_name: str, identity: _Identity, *parts: Any) -> str:
    """A collision-safe state key: server, raw account, user, anonymous id only without a user, ``parts``."""
    fallback = "" if identity.state_user else identity.state_anonymous
    return json.dumps(
        [server_name, identity.state_account, identity.state_user, fallback, *parts],
        ensure_ascii=False,
    )


def _derived_key(server_name: str, identity: _Identity, *parts: Any) -> str:
    """``_caller_key`` for derived sessions: blank account, user and anonymous IDs are absent."""
    account, user, anonymous = (
        v if v.strip(_WHITE_SPACE) else ""
        for v in (identity.state_account, identity.state_user, identity.state_anonymous)
    )
    return json.dumps([server_name, account, user, "" if user else anonymous, *parts], ensure_ascii=False)


@dataclass(frozen=True)
class _InitializeReceipt:
    sequence: int
    started: float
    expires_at: float
    remember: bool


@dataclass
class _Request:
    method: str
    request_id: str | None
    params: Mapping[str, Any]
    protocol_version: str | None
    client_name: str | None
    client_title: str | None
    client_version: str | None
    client_capabilities: list[str] | None
    transport: str
    session_id: str | None
    interaction_id: str
    minted: bool
    trace_id: str | None
    identity: _Identity
    progress_requested: bool
    started: float
    session_source: str | None = None
    session_key: str | None = None
    """The session ID as sent: state is keyed by it uncapped, the emitted ``mcp_session_id`` is capped."""
    interaction_key: str | None = None
    client_remembered: bool = False
    initialize_receipt: _InitializeReceipt | None = None
    caller_model: Mapping[str, str] = field(default_factory=dict)
    """Read before the handler runs: middleware or the tool may change ``_meta``."""
    requested_fields_at_receipt: bool = False


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _names(values: Any) -> list[str]:
    """Scopes: strings only, each trimmed and capped, blanks dropped, at most ``LIST_MAX_ITEMS``."""
    names = [name for value in values if (name := _cap(value, LABEL_MAX_CHARS)) is not None]
    return names[:LIST_MAX_ITEMS]


def _clean_names(values: Any, known: Any) -> list[str]:
    """Sort by code point, replace any name not in ``known`` with ``unknown``, deduplicate; names uncapped."""
    names = dict.fromkeys(str(v) if str(v) in known else "unknown" for v in sorted(str(v) for v in values))
    return list(names)[:LIST_MAX_ITEMS]


def _registered_names(values: Any, schema: Mapping[str, Any] | None) -> list[str]:
    """Argument names: only top-level properties of the registered tool's input schema survive."""
    return _clean_names(values, _mapping(_mapping(schema).get("properties")))


def _declared_names(value: Any, schema: Mapping[str, Any] | None) -> list[str]:
    """A callback-provided name list (a string is a one-element list) cleaned like ``argument_keys``."""
    if isinstance(value, str):
        value = [value]
    elif not isinstance(value, Sequence | set | frozenset):
        value = []
    return _registered_names(value, schema)


_MAX_SAFE_INTEGER = 9007199254740991
_PROTOCOL_VERSION = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
# The capability names an MCP client can declare; anything else is sent as `unknown`.
_CLIENT_CAPABILITIES = frozenset({"experimental", "sampling", "elicitation", "roots", "extensions", "tasks"})


def _request_id(value: Any) -> str:
    """Integers (and whole-number floats) as decimal strings, non-empty strings hashed.

    Anything else (empty string, null, booleans, fractions, out-of-range numbers, objects) is ``unknown``.
    """
    if isinstance(value, bool):
        return "unknown"
    if isinstance(value, float) and value.is_integer():
        value = int(value)  # -0.0 -> 0
    if isinstance(value, int):
        return str(value) if abs(value) <= _MAX_SAFE_INTEGER else "unknown"
    if isinstance(value, str) and value:
        return "sha256:" + hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()[:16]
    return "unknown"


def _protocol_version(value: Any) -> str | None:
    """A date-shaped protocol version as sent, else ``unknown``; ``None`` when absent."""
    if value is None:
        return None
    return value if isinstance(value, str) and _PROTOCOL_VERSION.fullmatch(value) else "unknown"


_CALLER_MODEL = re.compile(
    r"^([A-Za-z0-9][A-Za-z0-9_-]*/)?[A-Za-z0-9][A-Za-z0-9._:+-]*(@[0-9]+)?$"
)  # used with fullmatch
_CALLER_MODEL_UNKNOWN_PREFIXES = ("arn:",)
_CALLER_MODEL_UNKNOWN_EXTENSIONS = (
    ".gguf",
    ".ggml",
    ".bin",
    ".safetensors",
    ".onnx",
    ".pt",
    ".pth",
    ".ckpt",
    ".tflite",
    ".mlmodel",
    ".mlpackage",
)


def _plain_value(mapping: Any, key: str) -> Any:
    """``mapping[key]`` for a plain ``dict`` only, matching exact-``str`` keys, so no app code runs.

    A lookup or ``.get()`` could call an app-built key's ``__eq__`` (on a hash collision) or an
    app-built mapping's getter; iterating a plain dict and comparing exact strings cannot.
    """
    if type(mapping) is not dict:
        return None
    # The live dict, not a copy: a copy would hold every app value and could run an app finalizer
    # here when another thread drops it. Another thread resizing it mid-scan means no value.
    try:
        for name, value in mapping.items():
            if type(name) is str and name == key:
                return value
    except RuntimeError:
        return None
    return None


def _caller_model(meta: Mapping[str, Any]) -> dict[str, str]:
    """``caller_model`` from the known ``_meta`` keys' ``model`` only (shared fixture); client-asserted.

    Only plain JSON values are read (see ``_plain_value``); a holder that is not exactly a ``dict`` or
    a model that is not exactly a ``str`` came from app code and counts as no model.
    """
    for key in (META_AI_INVOCATION, META_CODEX_TURN):
        model = _plain_value(_plain_value(meta, key), "model")
        if type(model) is not str or not (value := model.strip(_WHITE_SPACE)):
            continue
        lower = value.lower()
        valid = (
            len(value) <= LABEL_MAX_CHARS
            and _CALLER_MODEL.fullmatch(value) is not None
            and not lower.startswith(_CALLER_MODEL_UNKNOWN_PREFIXES)
            and not lower.endswith(_CALLER_MODEL_UNKNOWN_EXTENSIONS)
            and not has_sensitive(value)
        )
        return {"caller_model": value if valid else "unknown", "caller_model_source": "client_metadata"}
    return {}


def _client_clean(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = "".join(char for char in value if unicodedata.category(char) != "Cc")
    return " ".join(cleaned.split()) or None


def _client_text(value: Any) -> str | None:
    """A client name or title (shared client-info fixture): built-in masking only, then cut."""
    cleaned = _client_clean(value)
    if cleaned is None:
        return None
    masked = mask_builtin(cleaned)
    if masked is None or has_sensitive(masked):
        return None
    return _cut_unexposed(masked, LABEL_MAX_CHARS)


def _requested_fields(request: Any) -> list[str] | None:
    """``requested_fields`` of an ``elicitation/create`` request (shared requested-fields fixture).

    The top-level property names of its ``requestedSchema`` in code point order, each cut to
    ``LABEL_MAX_CHARS``, deduplicated, at most ``LIST_MAX_ITEMS``. The server builds this schema at
    call time, so a name the built-in rules would mask, whole or cut, is left out.
    """
    try:
        params = _mapping(_mapping(request).get("params"))
        properties = _mapping(params.get("requestedSchema")).get("properties")
        if params.get("mode") == "url" or not isinstance(properties, Mapping):
            return None
        out: list[str] = []
        for name in sorted(properties):
            if len(out) == LIST_MAX_ITEMS:
                break
            cut = name[:LABEL_MAX_CHARS]
            if has_sensitive(name) or has_sensitive(cut) or (out and cut == out[-1]):
                continue
            out.append(cut)
        return out or None
    except Exception:
        return None  # a mapping in the app's result that fails costs the names, not the event


def _cut_unexposed(masked: str, max_chars: int) -> str | None:
    """Cut masked text; ``None`` when the cut exposes a pattern the removed text kept from matching."""
    cut = masked[:max_chars]
    return None if has_sensitive(cut) else cut


_CLIENT_VERSION = re.compile(r"^[0-9][0-9A-Za-z.+-]{0,31}$")


def _client_version(value: Any) -> str | None:
    """A client version (shared client-info fixture): version-shaped, and nothing the masking would change."""
    cleaned = _client_clean(value)
    if cleaned is None or not _CLIENT_VERSION.fullmatch(cleaned) or has_sensitive(cleaned):
        return None
    return cleaned


_RESOLVED_TOOL_NAME = re.compile(r"^[A-Za-z0-9_./-]{1,128}$")


def _resolved_tool_name(value: Any) -> str | None:
    """``resolved_tool_name`` from the app's callback (shared fixture): as written, else ``unknown``."""
    if not isinstance(value, str) or not value:
        return None
    return value if _RESOLVED_TOOL_NAME.fullmatch(value) and not has_sensitive(value) else "unknown"


def _client_result(found: Any) -> dict[str, Any]:
    """A client callback's name and version, read at once: a raising getter drops the whole result."""
    value = _mapping(found)
    return {"name": value.get("name"), "version": value.get("version")}


def _checked_client(found: Any) -> dict[str, Any]:
    """A client source's name and version under the shared client-info rules, checked once per request."""
    value = _mapping(found)
    return {"name": _client_text(value.get("name")), "version": _client_version(value.get("version"))}


def _has_client_label(info: Mapping[str, Any]) -> bool:
    return info.get("name") is not None or info.get("version") is not None


# User-Agent product -> the client's own initialize name (shared User-Agent fixture).
_USER_AGENT_CLIENTS = {
    "claude-code": "claude-code",
    "claude": "Anthropic/ClaudeAI",
    "cursor": "Cursor",
    "openai-mcp": "openai-mcp",
    "codex_cli_rs": "codex-mcp-client",
    "opencode": "opencode",
    "claude-user": "Anthropic/ClaudeAI",
    "codex-mcp-client": "codex-mcp-client",
    "copilot-cli": "copilot-cli",
    "devin-mcp-client": "rmcp",
}
# Products whose User-Agent version is their own, not the clientInfo version of the name they map to.
_USER_AGENT_VERSIONLESS = frozenset({"devin-mcp-client"})


def _client_from_user_agent(user_agent: str | None) -> ClientInfo | None:
    """Last HTTP client fallback: a known first product token, otherwise ``other``."""
    product = re.split(r"[ \t]", user_agent.strip(" \t"), maxsplit=1)[0] if user_agent else ""
    if not product:
        return None
    key, _, version = product.partition("/")
    key = re.sub(r"[A-Z]", lambda match: match[0].lower(), key)
    name = _USER_AGENT_CLIENTS.get(key)
    if name is None:
        return {"name": "other"}
    if key in _USER_AGENT_VERSIONLESS or not _CLIENT_VERSION.fullmatch(version):
        return {"name": name}
    return {"name": name, "version": version}


def _raw_id(value: Any) -> str | None:
    """A session or interaction ID as sent: state is keyed by it, never by a capped copy."""
    return value if isinstance(value, str) and value.strip(_WHITE_SPACE) else None


def _capability_names(capabilities: Any) -> list[str] | None:
    raw = _mapping(_wire(capabilities))
    return _clean_names((k for k, v in raw.items() if v is not None), _CLIENT_CAPABILITIES) or None


def _trace_id(meta: Mapping[str, Any]) -> str | None:
    traceparent = meta.get(META_TRACEPARENT)
    if isinstance(traceparent, str):
        match = _TRACEPARENT.fullmatch(traceparent.strip(_WHITE_SPACE))
        if (
            match
            and match[1] != "ff"
            and not (match[1] == "00" and match[4] is not None)
            and match[2].strip("0")
            and match[3].strip("0")
        ):
            return match[2]
    return _join_id(meta.get(META_TRACE_ID))


_JOIN_ID = re.compile(
    r"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}|[0-9A-Fa-f]{32}"
)


def _join_id(value: Any) -> str | None:
    """A client-supplied interaction or trace ID: a UUID or 32 hex digits, not all zeros (shared fixture)."""
    if not isinstance(value, str):
        return None
    value = value.strip(_WHITE_SPACE)
    return value if _JOIN_ID.fullmatch(value) and value.strip("0-") else None


def _session_id(issued: Any, header: Any) -> str | None:
    """The transport's issued ID, else the client's header only when ID-shaped (shared fixture)."""
    return _cap(issued) or _join_id(header)


# Each client's conversation key in params._meta, by lowercase client name (shared fixture).
_CONVERSATION_KEYS = {
    "openai-mcp": "openai/session",
    "codex-mcp-client": "sessionId",
    "visual studio code": "vscode.conversationId",
    "visual studio code - insiders": "vscode.conversationId",
    "claude-code": "com.anthropic/session",
    "anthropic/claudeai": "com.anthropic/session",
    "cursor": "gen_ai.conversation.id",
    "cursor-vscode": "gen_ai.conversation.id",
}
_UUID_CONVERSATION_KEYS = frozenset({"sessionId", "vscode.conversationId"})
_CONVERSATION_VALUE = re.compile(r"[ -~]{1,128}")
_INACTIVITY_MS = 30 * 60 * 1000
_DERIVED_SOURCES = frozenset({"client_conversation", "inactivity"})


def _conversation_session(client_name: str | None, meta: Mapping[str, Any]) -> str | None:
    """The client's own conversation ID from ``_meta``, hashed: the raw value is never sent."""
    key = _CONVERSATION_KEYS.get(re.sub(r"[A-Z]", lambda m: m[0].lower(), client_name or ""))
    value = meta.get(key) if key is not None else None
    if not isinstance(value, str):
        return None
    value = value.strip(_WHITE_SPACE)
    if not _CONVERSATION_VALUE.fullmatch(value):
        return None
    if key in _UUID_CONVERSATION_KEYS:
        if not (_JOIN_ID.fullmatch(value) and len(value) == 36 and value.strip("0-")):
            return None
        value = value.lower()
    return "sha256:" + hashlib.sha256(f"{key}:{value}".encode()).hexdigest()[:16]


@dataclass
class _InactivitySession:
    id: str
    last: int


def _inactivity_session(state: _ServerState, key: str, now_ms: int) -> str:
    """A minted session per key, renewed when the key's latest inactivity request is 30 minutes old."""
    with defer_reports(), state.elicitation_keys.lock:
        entry = state.sessions.get(key)
        if entry is None:
            entry = _InactivitySession(_new_id(), now_ms)
            state.sessions.set(key, entry)
        elif now_ms - entry.last >= _INACTIVITY_MS:
            entry.id = _new_id()
        entry.last = max(entry.last, now_ms)
        return entry.id


def _derive_session(
    state: _ServerState,
    server_name: str,
    identity: _Identity,
    client_name: str | None,
    meta: Mapping[str, Any],
    issued: Any,
    header: Any,
    now_ms: int,
) -> tuple[str | None, str | None]:
    """``(mcp_session_id, mcp_session_id_source)``: issued, else the header, else derived (shared fixture)."""
    if sid := _cap(issued):
        return sid, "transport"
    if _raw_id(header) is not None:
        sid = _join_id(header)
        return (sid, "client_header") if sid else (None, None)
    if sid := _conversation_session(client_name, meta):
        return sid, "client_conversation"
    # Blank values are absent; the key keeps the raw, uncapped value of those that qualify.
    oauth, user, anonymous = (
        v if v.strip(_WHITE_SPACE) else ""
        for v in (identity.state_oauth_client, identity.state_user, identity.state_anonymous)
    )
    who = (oauth, user or anonymous)
    if not any(who):
        return None, None
    key = _derived_key(server_name, identity, client_name, *who)
    return _inactivity_session(state, key, now_ms), "inactivity"


def _transport(request: Any) -> str:
    if request is None:
        return "stdio"
    query = getattr(request, "query_params", None)
    try:
        if query is not None and query.get("session_id"):
            return "sse"  # the deprecated HTTP+SSE transport posts to ?session_id=
    except Exception:
        logger.debug("rudderstack.ai: unreadable query params", exc_info=True)
    return "streamable_http"


def _header(request: Any, name: str, *, raw: bool = False) -> str | None:
    headers = getattr(request, "headers", None)
    try:
        value = headers.get(name) if headers is not None else None
        return (value if isinstance(value, str) else None) if raw else _cap(value)
    except Exception:
        return None


def _raw_header(request: Any, name: str) -> str | None:
    headers = getattr(request, "headers", None)
    try:
        return _raw_id(headers.get(name)) if headers is not None else None
    except Exception:
        return None


def _access_token(request: Any) -> Any:
    """The verified OAuth access token of this request (``mcp``'s auth), if any."""
    try:
        from mcp.server.auth.middleware.auth_context import get_access_token

        token = get_access_token()
    except Exception:
        token = None
    if token is None and request is not None:
        user = _mapping(getattr(request, "scope", None)).get("user")
        token = getattr(user, "access_token", None)
    return token


class _Lru[K, V]:
    """A mapping within ``limits.max_map_entries``: the least recently used entry goes first (reported)."""

    def __init__(self, where: str) -> None:
        self._data: BoundedDict[K, V] = BoundedDict(where)

    def get(self, key: K) -> V | None:
        value = self._data.get(key)
        if value is not None:
            self._data.move_to_end(key)
        return value

    def set(self, key: K, value: V) -> bool:
        evicted = self._data.set_silent(key, value)
        self._data.report_eviction(evicted)
        return evicted is not None

    def pop(self, key: K) -> V | None:
        return self._data.pop(key, None)

    def items(self) -> list[tuple[K, V]]:
        return list(self._data.items())

    def clear(self) -> None:
        self._data.clear()

    def __len__(self) -> int:
        return len(self._data)


@dataclass
class _Scope:
    calls: int = 0
    last_end: float | None = None


@dataclass
class _Position:
    call_index: int
    retry_count: int
    ms_since_previous_call: int | None
    counter_key: str | None = None  # the counter scope the position was allocated in


@dataclass
class _Pending:
    """An elicitation sent in an ``input_required`` result, waiting for the client's retry."""

    at: float
    request_id: str | None
    tool_name: str | None
    position: _Position | None
    requested_fields: Future[list[str] | None] | None = None


# ``fetch(method, api, key)``: one page of the server's own listing ("tools/list", "list_tools", "tools").
_Fetch = Callable[[str, str, str], Awaitable[list[Any]]]


async def _listing_pages(fetch: Callable[[str | None], Awaitable[Any]], key: str) -> list[Any]:
    """Read every page so registration checks include names beyond the first page."""
    items: list[Any] = []
    cursor: str | None = None
    visited: set[str] = set()
    while True:
        result = _mapping(_wire(await fetch(cursor)))
        page = result.get(key)
        if isinstance(page, list):
            items.extend(page)
        next_cursor = result.get("nextCursor")
        if key not in ("tools", "prompts") or not isinstance(next_cursor, str) or next_cursor in visited:
            return items
        visited.add(next_cursor)
        cursor = next_cursor


class _Listing:
    """Tool input schemas and resource names, read from the server's own listings."""

    def __init__(self) -> None:
        self._tools: BoundedDict[str, Any] = BoundedDict("mcp.toolSchemas")
        # Ownership learned from client-visible listings or the high-level registry, never lookups.
        self._native_context: BoundedDict[str, bool] = BoundedDict("mcp.nativeContext")
        self._resources: BoundedDict[str, str] = BoundedDict("mcp.resources")
        # uri_template -> parsed template (or None)
        self._templates: BoundedDict[str, Any] = BoundedDict("mcp.resourceTemplates")
        self._resources_at: float | None = None
        self._validators: BoundedDict[str, tuple[Any, Any]] = BoundedDict("mcp.validators")

    def remember_tools(self, tools: Any) -> None:
        for tool in tools if isinstance(tools, list) else []:
            tool = _mapping(_wire(tool))
            if isinstance(tool.get("name"), str):
                self._tools[tool["name"]] = tool.get("inputSchema")

    async def tool_schema(self, fetch: _Fetch, name: str) -> Mapping[str, Any] | None:
        # Registration is checked at call time; the cache cannot authorize a removed tool.
        tools = await fetch("tools/list", "list_tools", "tools")
        self._tools.clear()
        self.remember_tools(tools)
        for tool in tools:
            tool = _mapping(_wire(tool))
            if tool.get("name") == name:
                return _mapping(tool.get("inputSchema"))
        return None

    def remember_context(self, name: str, schema: Any) -> None:
        if REQUEST_CONTEXT in _mapping(_mapping(schema).get("properties")):
            self._native_context[name] = True
        else:
            self._native_context.pop(name, None)

    async def prompt_name(self, fetch: _Fetch, name: str) -> str:
        """The prompt's name when the server's own prompt listing has it, else ``unknown``."""
        for item in await fetch("prompts/list", "list_prompts", "prompts"):
            if _mapping(_wire(item)).get("name") == name:
                return name
        return "unknown"

    async def resource_name(self, fetch: _Fetch, uri: str) -> str:
        found = self._match(uri)
        if found is None and self._stale(self._resources_at):
            self._resources_at = _now()
            for item in await fetch("resources/list", "list_resources", "resources"):
                item = _mapping(_wire(item))
                if isinstance(item.get("uri"), str):
                    self._resources[item["uri"]] = _cap(item.get("name")) or "unknown"
            listed = await fetch("resources/templates/list", "list_resource_templates", "resourceTemplates")
            for item in listed:
                template = _mapping(_wire(item)).get("uriTemplate")
                if isinstance(template, str) and template not in self._templates:
                    self._templates[template] = _parse_template(template)
            found = self._match(uri)
        return found or "unknown"

    def invalid_arguments(self, name: str, schema: Mapping[str, Any], args: Mapping[str, Any]) -> list[str]:
        """Names of the arguments that fail ``schema``: missing, unexpected or of the wrong shape."""
        validator = self._validator(name, schema)
        if validator is None:
            return []
        names: list[str] = []
        known = _mapping(schema.get("properties"))
        for error in validator.iter_errors(dict(args)):
            if error.path:
                found = [str(error.path[0])]
            elif error.validator == "required":
                found = [str(p) for p in error.validator_value if p not in args]
            elif error.validator == "additionalProperties":
                found = [str(k) for k in args if k not in known]
            else:
                found = []
            names.extend(n for n in found if n not in names)
        return names

    def _validator(self, name: str, schema: Mapping[str, Any]) -> Any:
        cached = self._validators.get(name)
        if cached is not None and cached[0] is schema:
            return cached[1]
        try:
            from jsonschema import validators

            plain = dict(schema)
            cls = validators.validator_for(plain)
            cls.check_schema(plain)
            validator = cls(plain)
        except Exception:
            logger.debug("rudderstack.ai: tool %s has an unusable input schema", name, exc_info=True)
            validator = None
        self._validators[name] = (schema, validator)
        return validator

    def _match(self, uri: str) -> str | None:
        if uri in self._resources:
            return self._resources[uri]
        for template, parsed in self._templates.items():
            try:
                if parsed is not None and parsed.match(uri) is not None:
                    return _cap(template)
            except Exception:
                logger.debug("rudderstack.ai: resource template %s failed to match", template, exc_info=True)
        return None

    @staticmethod
    def _stale(at: float | None) -> bool:
        return at is None or _now() - at >= _LISTING_REFRESH_S


@dataclass(frozen=True)
class _SegmentTemplate:
    """MCP 1.x placeholders consume nonempty path segments without backtracking."""

    literals: list[str]

    def match(self, uri: str) -> dict[str, str] | None:
        first = self.literals[0]
        if len(self.literals) == 1:
            return {} if uri == first else None
        last = self.literals[-1]
        if not uri.startswith(first) or not uri.endswith(last):
            return None
        end = len(uri) - len(last)
        at = len(first)
        # As in the Node matcher, each literal takes its leftmost fit. Both
        # searches advance monotonically; a placeholder cannot contain '/'.
        for part in self.literals[1:-1]:
            found = uri.find(part, at + 1, end)
            if found < 0 or found + len(part) >= end or uri.find("/", at, found) >= 0:
                return None
            at = found + len(part)
        return {} if end > at and uri.find("/", at, end) < 0 else None


def _parse_template(template: str) -> Any:
    try:
        from mcp.shared.uri_template import UriTemplate
    except ImportError:  # mcp 1.x: FastMCP's own matching, each {name} one path segment
        pattern = re.escape(template).replace(r"\{", "(?P<").replace(r"\}", r">[^/]+)")
        try:
            # Validate the trusted template with the existing group-name rules,
            # but never run this backtracking regex against a client URI.
            re.compile(pattern + r"\Z")
            return _SegmentTemplate(re.split(r"\{[^}]*\}", template))
        except re.error:
            logger.debug("rudderstack.ai: unparsable resource template %s", template, exc_info=True)
            return None
    try:
        return UriTemplate.parse(template)
    except Exception:
        logger.debug("rudderstack.ai: unparsable resource template %s", template, exc_info=True)
        return None


@dataclass(frozen=True)
class _RememberedClient:
    """A successful initialize, ordered before identify and expiring at a fixed deadline."""

    sequence: int
    expires_at: float
    name: str | None
    version: str | None


@dataclass
class _ElicitationKeys:
    """Collision tracking shared across live states of the same server name."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    latest: BoundedDict[str, _Pending] = field(default_factory=lambda: BoundedDict("mcp.inputRequired"))
    # When calls last waited under one ``pending`` key at once.
    shared: _Lru[str, float] = field(default_factory=lambda: _Lru("mcp.inputRequired"))
    suppress_fields_until: float = 0

    def fields_outside_cooldown(self) -> bool:
        return _now() >= max(self.suppress_fields_until, _server_fields_blocked_until)

    def is_shared(self, key: str, now: float) -> bool:
        at = self.shared.get(key)
        return at is not None and now - at <= _PENDING_TTL_S

    def mark_shared(self, key: str, now: float) -> None:
        for old, at in self.shared.items():
            if now - at > _PENDING_TTL_S:
                self.shared.pop(old)
        if self.shared.set(key, now):
            self.suppress_fields_until = now + _PENDING_TTL_S


@dataclass
class _ServerState:
    """What the process learns about a server name while it is cached."""

    elicitation_keys: _ElicitationKeys = field(default_factory=_ElicitationKeys)
    seen: _Lru[str, float] = field(default_factory=lambda: _Lru("mcp.clientSeen"))
    initialize_sequence: int = 0
    clients: BoundedDict[str, _RememberedClient] = field(
        default_factory=lambda: BoundedDict("mcp.rememberedClients")
    )
    sessions: _Lru[str, _InactivitySession] = field(default_factory=lambda: _Lru("mcp.inactivitySessions"))
    scopes: _Lru[str, _Scope] = field(default_factory=lambda: _Lru("mcp.scopes"))
    # Calls per scope and argument hash, for retry_count.
    arg_hashes: _Lru[Any, int] = field(default_factory=lambda: _Lru("mcp.argHashes"))
    pending: _Lru[str, _Pending] = field(default_factory=lambda: _Lru("mcp.inputRequired"))
    listing: _Listing = field(default_factory=_Listing)
    middleware: _Middleware | None = None
    """The latest wrap's middleware: its options send the expiries."""

    def add_pending(self, key: str, pending: _Pending) -> None:
        """Keep retry metadata local, but index pending keys across evictions."""
        now = _now()
        for old in [k for k, p in self.pending.items() if now - p.at > _PENDING_TTL_S]:
            self.pending.pop(old)
        keys = self.elicitation_keys
        for old in [k for k, p in keys.latest.items() if now - p.at > _PENDING_TTL_S]:
            keys.latest.pop(old)
        evicted = self.pending.set(key, pending)
        cap = keys.latest.set_silent(key, pending)
        if not evicted:
            keys.latest.report_eviction(cap)
        if evicted or cap is not None:
            keys.suppress_fields_until = now + _PENDING_TTL_S


# Keyed by server name, not instance: a server rebuilt per request, or wrapped again, keeps its state.
_states: _Lru[str, _ServerState] = _Lru("mcp.servers")
_live_elicitation_keys: weakref.WeakValueDictionary[str, _ElicitationKeys] = weakref.WeakValueDictionary()
_states_lock = threading.Lock()
_server_fields_blocked_until: float = 0


def _state_for(name: str) -> _ServerState:
    global _server_fields_blocked_until
    with defer_reports(), _states_lock:
        state = _states.get(name)
        if state is None:
            keys = _live_elicitation_keys.get(name)
            if keys is None:
                keys = _ElicitationKeys()
                _live_elicitation_keys[name] = keys
            state = _ServerState(elicitation_keys=keys)
            if _states.set(name, state):
                _server_fields_blocked_until = _now() + _PENDING_TTL_S
        return state


def _is_mcp_server(server: Any) -> bool:
    try:
        from mcp.server.mcpserver import MCPServer
    except Exception:
        return False
    return isinstance(server, MCPServer)


def _result_size(result: Mapping[str, Any]) -> int:
    """Compact JSON bytes without ``_meta``; each object is sized once, however often it appears."""
    from ._call_content import MAX_SOURCE_NODES, _json_size

    return _json_size({k: v for k, v in result.items() if k != "_meta"}, str, limit=MAX_SOURCE_NODES)


def _signal_view(resolved: Any) -> dict[str, Any]:
    """What content types and pagination read, as main's stripped copy has it; nothing else is copied."""
    from ._call_content import _Budget, byte_free

    top = _mapping(resolved)
    content, structured = top.get("content"), top.get("structuredContent")
    shown = byte_free(structured, _Budget(1))  # None exactly when main's copy has none
    return {
        "content": [{"type": byte_free(_mapping(b).get("type"))} for b in content]
        if isinstance(content, list | tuple)
        else byte_free(content),
        "structuredContent": {
            k: byte_free(_mapping(structured).get(k)) for k in ("nextCursor", "next_cursor")
        }
        if isinstance(shown, Mapping)
        else shown,
        "nextCursor": byte_free(top.get("nextCursor")),
    }


def _content_types(result: Mapping[str, Any]) -> list[str]:
    types: list[str] = []
    for block in result.get("content") or []:
        kind = _mapping(block).get("type")
        if kind in _CONTENT_TYPES and kind not in types:
            types.append(kind)
    if result.get("structuredContent") is not None:
        types.append("structured")
    return types


def _paginated(result: Mapping[str, Any]) -> bool:
    if result.get("nextCursor"):
        return True
    structured = _mapping(result.get("structuredContent"))
    return any(structured.get(key) for key in ("nextCursor", "next_cursor"))


def _error_text(
    *, result: Mapping[str, Any] | None = None, error: Mapping[str, Any] | None = None
) -> str | None:
    """Copy the response's failure text before its write."""
    if error is not None:
        text = error.get("message")
    else:
        content = result.get("content") if result is not None else None
        text = (
            "\n".join(
                item["text"]
                for item in content
                if isinstance(item, Mapping)
                and item.get("type") == "text"
                and isinstance(item.get("text"), str)
            )
            if isinstance(content, list)
            else None
        )
    return text if isinstance(text, str) else None


# JavaScript's String.prototype.trim(): Unicode White_Space without NEL (U+0085), plus the BOM.
_JS_TRIM = _WHITE_SPACE.replace("\u0085", "") + "\ufeff"


def _error_message(
    *,
    result: Mapping[str, Any] | None = None,
    error: Mapping[str, Any] | None = None,
    text: str | None = None,
) -> str | None:
    """Failed-request text per mcp-error-message-v0.1.json: mask fully, withhold, then cap."""
    if text is None:
        text = _error_text(result=result, error=error)
    if text is None:
        return None
    # This source uses JavaScript trim(), rather than the Unicode White_Space context labels use.
    trimmed = text.strip(_JS_TRIM)
    if not trimmed:
        return None
    masked = redact_text(trimmed)
    if not masked or has_sensitive(masked):
        return None
    return _cut_unexposed(masked, TEXT_MAX_CHARS) or None


_RESPONSE_TIMEOUT = 10.0
_HELD_EVENTS = frozenset({"mcp_tool_called", "mcp_resource_read", "mcp_prompt_used"})


_hold_tasks: set[asyncio.Task[None]] = set()
_held_captures: weakref.WeakSet[_ResponseHolder] = weakref.WeakSet()
_held_lock = threading.Lock()


@dataclass(eq=False)
class _ResponseHolder:
    capture: _ResponseCapture | None
    loop: asyncio.AbstractEventLoop | None = None
    trio_token: Any = None
    done: Any = None
    task: asyncio.Task[None] | None = None

    def settle(self, successful: bool = False) -> None:
        capture = self.capture
        if capture is not None:
            capture.settle(successful)

    async def wait(self, deadline: float) -> None:
        try:
            if self.loop is not None:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self.done.wait(), max(0, deadline - time.monotonic()))
            else:
                trio = importlib.import_module("trio")
                with trio.move_on_after(max(0, deadline - time.monotonic())):
                    await self.done.wait()
        finally:
            self.settle()


def _drain_held_captures(*, orphaned_only: bool = False) -> None:
    error: BaseException | None = None
    with _held_lock:
        holders = list(_held_captures)
    for holder in holders:
        if orphaned_only and holder.loop is not None and not holder.loop.is_closed():
            continue
        if orphaned_only and holder.trio_token is not None:
            trio = importlib.import_module("trio")
            try:
                holder.trio_token.run_sync_soon(lambda: None)
            except trio.RunFinishedError:
                pass
            else:
                continue
        try:
            holder.settle()
        except BaseException as exc:
            if error is None:
                error = exc
    if error is not None:
        raise error


atexit.register(_drain_held_captures)


@dataclass(eq=False)
class _ResponseCapture:
    """Hold a failure and subsequent events until the final write or request-loop deadline."""

    request_id: Any
    method: str | None = None
    pending: list[Callable[[], None]] = field(default_factory=list)
    props: dict[str, Any] | None = None
    dispatch: Any = None
    writer: Any = None
    text: str | None = None
    claimed: bool = False
    closed: bool = False
    deferred: bool = False
    release: Callable[[], None] | None = None
    emitting: bool = False
    lock: Any = field(default_factory=threading.RLock, repr=False)
    allows: Callable[[], bool] | None = None
    context: contextvars.Context | None = None
    holder: _ResponseHolder | None = None
    result_jobs: list[Callable[[bool], None]] = field(default_factory=list)
    successful: bool = False
    wire: Mapping[str, Any] | None = None
    delivered: Mapping[str, Any] | None = None  # the result the client received, while result jobs run
    handler: Any = None  # _WANTED until the adapter leaves the tool handler's own result here
    input_keys: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None

    def claim(self, request_id: Any, dispatch: Any) -> bool:
        with self.lock:
            if self.closed or type(request_id) is not type(self.request_id) or request_id != self.request_id:
                return False
            if self.dispatch is not None and dispatch is not self.dispatch:
                return False
            if self.claimed and self.dispatch is None:
                return False
            previous = self.claimed
            writer, owner = self.writer, self.dispatch
            self.claimed = True
        if previous:
            self.settle()
            with self.lock:
                self.closed = False
                self.writer, self.dispatch = writer, owner
        return True

    def matches(self, response: Any) -> bool:
        if type(response).__name__ not in {"JSONRPCResponse", "JSONRPCError"}:
            return False
        response_id = getattr(response, "id", None)
        return type(response_id) is type(self.request_id) and response_id == self.request_id

    def snapshot(self, response: Any) -> None:
        with self.lock:
            if self.closed:
                return
            try:
                result = _mapping(getattr(response, "result", None))
                error = getattr(response, "error", None)
                self.wire = result if result and error is None else None
                if self.wire is not None and self.input_keys is not None:
                    self.input_keys(self.wire)
                self.text = _error_text(
                    error=(
                        {
                            "message": error.get("message")
                            if isinstance(error, Mapping)
                            else getattr(error, "message", None)
                        }
                        if error is not None
                        else None
                    ),
                    result=result if self.method == "tools/call" and result.get("isError") is True else None,
                )
            except Exception as exc:
                report("internal", "mcp.response", exc)

    def start_hold(self) -> None:
        with self.lock:
            if self.closed:
                return
            ctx = self.context.copy() if self.context is not None else contextvars.copy_context()
            ctx.run(_response.set, None)  # Suspended tasks must not retain settled captures.
            holder = _ResponseHolder(self)
            self.holder = holder
            with _held_lock:
                _held_captures.add(holder)
        deadline = time.monotonic() + _RESPONSE_TIMEOUT
        try:
            holder.loop = asyncio.get_running_loop()
        except RuntimeError:
            with contextlib.suppress(ImportError, RuntimeError):
                trio = importlib.import_module("trio")
                holder.trio_token = trio.lowlevel.current_trio_token()
            if holder.trio_token is not None:
                holder.done = trio.Event()
                trio.lowlevel.spawn_system_task(holder.wait, deadline, context=ctx)
        else:
            holder.done = asyncio.Event()
            coroutine = holder.wait(deadline)
            try:
                task = holder.loop.create_task(coroutine, context=ctx)
            except BaseException:
                coroutine.close()
                raise
            with self.lock:
                holder.task = task
                if not self.closed:
                    _hold_tasks.add(task)
            task.add_done_callback(_hold_tasks.discard, context=contextvars.Context())

    def flush(self, successful: bool = False) -> None:
        with self.lock:
            holder = self.holder
            ctx = self.context.copy() if self.context is not None else contextvars.copy_context()
        ctx.run(_response.set, None)
        if holder is not None:
            if holder.loop is not None:
                try:
                    current = asyncio.get_running_loop()
                except RuntimeError:
                    current = None
                if current is not holder.loop and not holder.loop.is_closed():
                    try:
                        holder.loop.call_soon_threadsafe(holder.settle, successful, context=ctx)
                        return
                    except RuntimeError:
                        if not holder.loop.is_closed():
                            raise
            elif holder.trio_token is not None:
                trio = importlib.import_module("trio")
                try:
                    current_token = trio.lowlevel.current_trio_token()
                except RuntimeError:
                    current_token = None
                if current_token is not holder.trio_token:
                    try:
                        holder.trio_token.run_sync_soon(functools.partial(ctx.run, holder.settle, successful))
                        return
                    except trio.RunFinishedError:
                        pass
        self.settle(successful)

    def settle(self, successful: bool = False) -> None:
        with self.lock:
            if self.closed:
                return
            self.closed = True
            release, self.release = self.release, None
            holder, self.holder = self.holder, None
            if holder is not None:
                holder.capture = None
                with _held_lock:
                    _held_captures.discard(holder)
                    if holder.task is not None:
                        _hold_tasks.discard(holder.task)
                        holder.task = None
            jobs, self.result_jobs = self.result_jobs, []
            self.successful = successful
            props, allows, text, wire = self.props, self.allows, self.text, self.wire
            ctx, self.context = self.context, None
            self.props = self.allows = self.dispatch = self.writer = self.text = self.wire = None
            self.input_keys = None
            pending, self.pending = self.pending, []
            self.emitting = bool(pending)
        error: BaseException | None = None
        try:
            if holder is not None and holder.done is not None:
                if holder.loop is not None:
                    if not holder.loop.is_closed():
                        with contextlib.suppress(RuntimeError):
                            holder.loop.call_soon_threadsafe(holder.done.set, context=contextvars.Context())
                else:
                    trio = importlib.import_module("trio")
                    with contextlib.suppress(trio.RunFinishedError):
                        holder.trio_token.run_sync_soon(holder.done.set)
            if release is not None:
                release()
            self.text = text if successful else None
            self.delivered = wire if successful else None
            for job in jobs:
                job(successful)
            self.text = self.delivered = None
            if props is not None and successful and text is not None:

                def redact() -> str | None:
                    if allows is not None and not allows():
                        return None
                    return _error_message(text=text)

                message = ctx.copy().run(redact) if ctx is not None else redact()
                if message is not None:
                    props["error_message"] = message
        except Exception as exc:
            report("internal", "mcp.response", exc)
        except BaseException as exc:
            error = exc
        finally:
            while pending:
                for emit in pending:
                    try:
                        emit()
                    except Exception as exc:
                        report("internal", "mcp.response", exc)
                    except BaseException as exc:
                        if error is None:
                            error = exc
                with self.lock:
                    pending, self.pending = self.pending, []
                    self.emitting = bool(pending)
        if error is not None:
            raise error


# Set per request by the response observers (_mcp_v1, _mcp_v2); the middleware runs in the same task.
_response: contextvars.ContextVar[_ResponseCapture | None] = contextvars.ContextVar(
    "mcp_response", default=None
)


_delivering: contextvars.ContextVar[_ResponseCapture | None] = contextvars.ContextVar(
    "mcp_delivering", default=None
)


@contextlib.contextmanager
def delivering(capture: _ResponseCapture | None) -> Any:
    """While a response goes down the stream stack, the stream end it reaches reports what it carries."""
    token = _delivering.set(capture)
    try:
        yield
    finally:
        _delivering.reset(token)


def _install_delivery_observer() -> None:
    """Observe the response at the memory stream every MCP transport ends in.

    A layer below the SDK (an app's send wrapper) may replace the response; what reaches this end is
    what the client receives.
    """
    anyio: Any = importlib.import_module("anyio.streams.memory")
    cls = anyio.MemoryObjectSendStream
    send_nowait = cls.send_nowait
    if getattr(send_nowait, "__rudderstack_ai_observed__", False):
        return

    @functools.wraps(send_nowait)
    def observed(self: Any, item: Any) -> Any:
        capture = _delivering.get()
        if capture is not None:
            try:
                carried = (
                    item[1] if isinstance(item, tuple) and len(item) == 2 else item
                )  # 2.x: (context, message)
                message = getattr(carried, "message", carried)
                response = getattr(message, "root", None) or message
                if capture.matches(response):
                    capture.snapshot(response)
            except Exception as exc:
                report("internal", "mcp.delivery", exc)
        return send_nowait(self, item)

    cast(Any, observed).__rudderstack_ai_observed__ = True
    cls.send_nowait = observed


@dataclass
class _ElicitationWrite:
    accepted: bool | None = None
    release: Callable[[], None] | None = None


_elicitation_write: contextvars.ContextVar[_ElicitationWrite | None] = contextvars.ContextVar(
    "mcp_elicitation_write", default=None
)


@contextlib.contextmanager
def _observe_elicitation_write(message: Any, stream: Any) -> Any:
    outcome = _elicitation_write.get()
    if outcome is None or outcome.accepted is not None or _method(message) != "elicitation/create":
        yield
        return
    outcome.accepted = False
    writes = getattr(stream, "writes", None)
    if writes is not None:
        # A queued message is not yet accepted by the HTTP or stdio writer.
        writes.track_elicitation(getattr(getattr(message, "root", message), "id", None), outcome)
    try:
        yield
    except BaseException:
        outcome.accepted = False
        raise
    else:
        if writes is None:
            outcome.accepted = True


class _ResponseWrites:
    def __init__(self) -> None:
        self.pending: dict[tuple[type, Any], _ResponseCapture] = {}
        self.elicitations: dict[tuple[type, Any], _ElicitationWrite] = {}
        self.closed = False

    def track_elicitation(self, request_id: Any, outcome: _ElicitationWrite) -> None:
        key = (type(request_id), request_id)
        self.elicitations[key] = outcome

        def release() -> None:
            if self.elicitations.get(key) is outcome:
                self.elicitations.pop(key, None)

        outcome.release = release

    def track(self, capture: _ResponseCapture) -> None:
        with capture.lock:
            if capture.closed:
                return
            key = (type(capture.request_id), capture.request_id)
            if self.closed:
                capture.settle()
                return
            self.pending[key] = capture

            def release() -> None:
                if self.pending.get(key) is capture:
                    self.pending.pop(key, None)

            capture.release = release

    def register(self, response: Any) -> None:
        capture = _response.get()
        if capture is not None:
            with capture.lock:
                if not capture.closed and capture.matches(response):
                    if not capture.pending and not capture.result_jobs and capture.input_keys is None:
                        capture.settle()
                        return
                    self.track(capture)
                    capture.deferred = True
                    capture.snapshot(response)

    def close_request(self, request_id: Any) -> None:
        key = (type(request_id), request_id)
        capture = self.pending.get(key)
        if capture is not None:
            capture.flush()

    def deliver(self, body: bytes, successful: bool = True) -> None:
        if not self.pending and not self.elicitations:
            return
        try:
            message = json.loads(body)
            if not isinstance(message, dict):
                return
            request_id = message.get("id")
            if "method" in message:
                if message["method"] == "elicitation/create":
                    outcome = self.elicitations.pop((type(request_id), request_id), None)
                    if outcome is not None:
                        outcome.accepted = successful
                return
            capture = self.pending.get((type(request_id), request_id))
            if capture is not None and ("result" in message or "error" in message):
                with capture.lock:
                    if not capture.closed and (
                        _mapping(capture.wire).get("resultType") == "input_required"
                        or _mapping(message.get("result")).get("resultType") == "input_required"
                    ):
                        capture.wire = _mapping(message.get("result")) if "error" not in message else None
                        if successful and capture.wire is not None and capture.input_keys is not None:
                            safe_call(capture.input_keys, capture.wire)
                capture.flush(successful and len(body) <= 1 << 20)
        except (ValueError, TypeError):
            pass

    def close(self) -> None:
        self.closed = True
        self.elicitations.clear()
        for capture in list(self.pending.values()):
            capture.flush()

    def sending(self, send: Any, request_ids: list[Any] | None = None) -> Any:
        body = bytearray()
        settlement_ids = tuple(request_ids or ())
        sse = False
        oversized = False

        def consume(successful: bool) -> None:
            if sse:
                normalized = bytes(body).replace(b"\r\n", b"\n")
                frames = normalized.split(b"\n\n")
                body[:] = frames.pop()
                for frame in frames:
                    data = b"\n".join(
                        line[5:].lstrip() for line in frame.split(b"\n") if line.startswith(b"data:")
                    )
                    self.deliver(data, successful)
            else:
                self.deliver(bytes(body), successful)
                body.clear()

        def settle_request() -> None:
            for request_id in settlement_ids:
                self.close_request(request_id)

        async def observed(message: Any) -> None:
            nonlocal sse, oversized
            if message.get("type") == "http.response.start":
                sse = any(
                    key.lower() == b"content-type" and b"text/event-stream" in value
                    for key, value in message.get("headers", [])
                )
            is_body = message.get("type") == "http.response.body"
            final = not message.get("more_body", False)
            if is_body and (self.pending or self.elicitations) and not oversized:
                body.extend(message.get("body", b""))
            try:
                await send(message)
            except BaseException:
                consume(False)
                settle_request()
                raise
            if not is_body or not (self.pending or self.elicitations):
                body.clear()
                return
            if sse or final:
                consume(not oversized)
            if len(body) > 1 << 20:
                body.clear()
                oversized = True
            if final and oversized:
                settle_request()

        return observed


class _ResponseStream:
    def __init__(self, stream: Any, writes: _ResponseWrites) -> None:
        self.stream, self.writes = stream, writes

    def __getattr__(self, name: str) -> Any:
        return getattr(self.stream, name)

    async def __aenter__(self) -> Any:
        await self.stream.__aenter__()
        return self

    async def __aexit__(self, *args: Any) -> Any:
        return await self.stream.__aexit__(*args)

    def clone(self) -> Any:
        return _ResponseStream(self.stream.clone(), self.writes)

    async def send(self, message: Any) -> Any:
        response = getattr(message, "message", message)
        response = getattr(response, "root", response)
        self.writes.register(response)
        try:
            with delivering(_response.get()):
                return await self.stream.send(message)
        except BaseException:
            self.writes.close_request(getattr(response, "id", None))
            raise


class _ResponseFile(_ResponseStream):
    def __init__(self, stream: Any, writes: _ResponseWrites) -> None:
        super().__init__(stream, writes)
        self.body = ""

    async def write(self, text: str) -> Any:
        try:
            result = await self.stream.write(text)
            self.body += text
            return result
        except BaseException:
            self.writes.close()
            raise

    async def flush(self) -> Any:
        try:
            result = await self.stream.flush()
        except BaseException:
            self.writes.close()
            raise
        body, self.body = self.body, ""
        for line in body.split("\n"):
            self.writes.deliver(line.removesuffix("\r").encode())
        return result


_stdio_writes: contextvars.ContextVar[_ResponseWrites | None] = contextvars.ContextVar(
    "mcp_stdio_writes", default=None
)


def _install_response_stdio() -> None:
    stdio: Any = importlib.import_module("mcp.server.stdio")
    entry = stdio.stdio_server
    if getattr(entry, "__rudderstack_ai_observed__", False):
        return
    raw = getattr(entry, "__wrapped__", None)
    cell = next((cell for cell in entry.__closure__ or () if cell.cell_contents is raw), None)
    if raw is None or cell is None:
        raise RuntimeError("mcp stdio_server no longer uses asynccontextmanager")
    serve = contextlib.asynccontextmanager(raw)
    anyio: Any = importlib.import_module("anyio")
    wrap_file = anyio.wrap_file

    def observed_file(file: Any) -> Any:
        stream = wrap_file(file)
        writes = _stdio_writes.get()
        return _ResponseFile(stream, writes) if writes is not None and file.writable() else stream

    @contextlib.asynccontextmanager
    async def observed_stdio(stdin: Any = None, stdout: Any = None) -> Any:
        writes = _ResponseWrites()
        token = _stdio_writes.set(writes)
        try:
            async with serve(stdin, _ResponseFile(stdout, writes) if stdout is not None else None) as (
                read,
                write,
            ):
                yield read, _ResponseStream(write, writes)
        finally:
            writes.close()
            _stdio_writes.reset(token)

    # Keep aliases imported before the server was wrapped observing the same output.
    cell.cell_contents = cast(Any, observed_stdio).__wrapped__
    entry.__rudderstack_ai_observed__ = True

    class StdioFiles:
        wrap_file = staticmethod(observed_file)

        def __getattr__(self, name: str) -> Any:
            return getattr(anyio, name)

    stdio.anyio = StdioFiles()


_http_request_ids: contextvars.ContextVar[list[Any] | None] = contextvars.ContextVar(
    "mcp_http_request_ids", default=None
)


def _closed_request_id(stream_id: Any) -> Any:
    """Recover the typed id from transports that stringify their stream keys."""
    capture = _response.get()
    if capture is not None and str(capture.request_id) == stream_id:
        return capture.request_id
    for request_id in _http_request_ids.get() or []:
        if str(request_id) == stream_id:
            return request_id
    return stream_id


_request_closes: contextvars.ContextVar[list[Any] | None] = contextvars.ContextVar(
    "mcp_request_closes", default=None
)


def _install_response_transports() -> None:
    _install_response_stdio()
    _install_delivery_observer()
    # Queue acceptance precedes the HTTP body write.
    module = importlib.import_module("mcp.server.streamable_http")
    cls = module.StreamableHTTPServerTransport
    connect, handle = cls.connect, cls.handle_request
    if not getattr(connect, "__rudderstack_ai_observed__", False):

        @contextlib.asynccontextmanager
        async def observed_connect(self: Any, *args: Any, **kwargs: Any) -> Any:
            writes = _ResponseWrites()
            self._rudderstack_ai_writes = writes
            try:
                async with connect(self, *args, **kwargs) as (read, write):
                    yield read, _ResponseStream(write, writes)
            finally:
                writes.close()

        async def observed_handle(self: Any, scope: Any, receive: Any, send: Any) -> Any:
            writes = getattr(self, "_rudderstack_ai_writes", None)
            closed: list[Any] = []
            request_ids: list[Any] = []
            request_body = bytearray()

            async def observed_receive() -> Any:
                message = await receive()
                if message.get("type") == "http.request":
                    request_body.extend(message.get("body", b""))
                    if not message.get("more_body", False):
                        try:
                            request = json.loads(request_body)
                            if isinstance(request, dict) and "method" in request and "id" in request:
                                request_ids.append(request["id"])
                        except (ValueError, TypeError):
                            pass
                        request_body.clear()
                return message

            token = _request_closes.set(closed)
            ids_token = _http_request_ids.set(request_ids)
            try:
                return await handle(
                    self, scope, observed_receive, writes.sending(send, request_ids) if writes else send
                )
            finally:
                if writes is not None:
                    for request_id in closed:
                        writes.close_request(request_id)
                _request_closes.reset(token)
                _http_request_ids.reset(ids_token)

        cast(Any, observed_connect).__rudderstack_ai_observed__ = True
        cls.connect, cls.handle_request = observed_connect, observed_handle

    cleanup = cls._clean_up_memory_streams
    close_stream = getattr(cls, "close_sse_stream", None)
    if not getattr(cleanup, "__rudderstack_ai_observed__", False):

        async def observed_cleanup(self: Any, request_id: Any) -> Any:
            try:
                return await cleanup(self, request_id)
            finally:
                closed = _request_closes.get()
                if closed is not None:
                    closed.append(_closed_request_id(request_id))

        cast(Any, observed_cleanup).__rudderstack_ai_observed__ = True
        cls._clean_up_memory_streams = observed_cleanup
        if callable(close_stream):

            def observed_close_stream(self: Any, request_id: Any) -> Any:
                try:
                    return close_stream(self, request_id)
                finally:
                    writes = getattr(self, "_rudderstack_ai_writes", None)
                    if writes is not None:
                        writes.close_request(_closed_request_id(request_id))

            cls.close_sse_stream = observed_close_stream

    sse = importlib.import_module("mcp.server.sse").SseServerTransport
    connect_sse = sse.connect_sse
    if not getattr(connect_sse, "__rudderstack_ai_observed__", False):

        @contextlib.asynccontextmanager
        async def observed_sse(self: Any, scope: Any, receive: Any, send: Any) -> Any:
            writes = _ResponseWrites()
            try:
                async with connect_sse(self, scope, receive, writes.sending(send)) as (read, write):
                    yield read, _ResponseStream(write, writes)
            finally:
                writes.close()

        cast(Any, observed_sse).__rudderstack_ai_observed__ = True
        sse.connect_sse = observed_sse


def _error_type(exc: BaseException) -> str:
    code = getattr(exc, "code", None)
    if type(exc).__module__.startswith("mcp.") and isinstance(code, int):
        return _ERROR_CODES.get(code, "api_error")
    if type(exc).__name__ == "ValidationError":  # pydantic: malformed params
        return "invalid_request"
    kind = error_type_for_exception(exc)
    return kind if kind in _ERROR_TYPES else "api_error"


def _is_cancel(exc: BaseException) -> bool:
    try:
        import anyio

        if isinstance(exc, anyio.get_cancelled_exc_class()):
            return True
    except Exception:
        logger.debug("rudderstack.ai: no async backend to name the cancellation", exc_info=True)
    return error_type_for_exception(exc) == "cancelled"


def _rule_result(result: Mapping[str, Any]) -> Any:
    """What a tool rule's ``properties`` and ``when`` see as the result.

    The structured content, else the single text block parsed as JSON (else that text), else ``None``.
    """
    if result.get("structuredContent") is not None:
        return result["structuredContent"]
    blocks = result.get("content")
    if isinstance(blocks, list) and len(blocks) == 1 and _mapping(blocks[0]).get("type") == "text":
        text = _mapping(blocks[0]).get("text")
        try:
            return json.loads(text) if isinstance(text, str) else None
        except ValueError:
            return text
    return None


_SAME: Any = object()  # the delivered result is the handler's: nothing to swap
_WANTED: Any = object()  # asks the adapter for the handler's own result: a rule's properties may pick from it


def _handler_structured(handler: Any) -> Any:
    """The structured content a tool handler returned, read without running its serializer."""
    from ._call_content import _instance_state

    state = handler if type(handler) is dict else _instance_state(handler)
    if type(state) is not dict:
        return None
    return state.get("structuredContent", state.get("structured_content"))


def _method(request: Any) -> Any:
    """An outgoing request's method; mcp 1.x wraps it in a ``ServerRequest`` root model."""
    return getattr(getattr(request, "root", request), "method", None)


def _args_hash(args: Mapping[str, Any]) -> str:
    text = json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass
class _ToolCall:
    name: str
    args: Mapping[str, Any]
    context: Mapping[str, Any] | None
    schema: Mapping[str, Any] | None
    position: _Position | None
    continuation: bool
    resolved_tool_name: str | None = None

    @property
    def event_name(self) -> str:
        return self.name if self.schema is not None else "unknown"


class _Middleware:
    """``mcp`` server middleware ``(ctx, call_next)``: observes, never changes an outcome."""

    handshake_seen = True
    """``mcp_client_seen`` at ``initialize``; 1.x reads the handshake from the session instead."""

    def __init__(
        self,
        server: Any,
        *,
        analytics: AnalyticsClient | None,
        identify: Callable[..., Any] | None,
        resolve_client: Callable[[Any], ClientInfo | None] | None,
        client_info_fallback: Callable[[Any], ClientInfo | None] | None,
        classify_tool_error: Callable[[str, Mapping[str, Any]], str | None] | None,
        resolve_tool_name: Callable[[str, Mapping[str, Any]], str | None] | None,
        event_rules: dict[str, ToolRule] | None,
        use_global_rules: bool,
        request_context: _RequestContextOptions | None,
        client_seen_window: timedelta,
        capture_content: bool | CaptureContent | None,
        capabilities: tuple[str, ...] | None,
        feedback_capabilities: tuple[str, ...] | None,
        mcp_events: bool,
    ) -> None:
        self.server = server
        self.analytics = analytics
        self.identify = identify
        self.identify_context = _takes_context(identify)
        self.resolve_client = resolve_client
        self.client_info_fallback = client_info_fallback
        self.classify_tool_error = classify_tool_error
        self.resolve_tool_name = resolve_tool_name
        self.rules = event_rules
        self.use_global_rules = use_global_rules
        self.rc = request_context
        self.window = client_seen_window.total_seconds()
        self._capture_content = capture_content
        self.capabilities = capabilities
        self.feedback_capabilities = feedback_capabilities
        self.mcp_events = mcp_events
        self.server_name = _cap(getattr(server, "name", None)) or "mcp-server"
        self.server_version = _cap(getattr(server, "version", None))
        self.state = _state_for(self.server_name)
        self.state.middleware = self
        self.listing = self.state.listing
        self._lock = self.state.elicitation_keys.lock
        self._handlers: dict[str, Callable[[Any, Any, _Request], Awaitable[Any]]] = {
            "initialize": self._initialize,
            "tools/list": self._tools_list,
            "tools/call": self._tools_call,
            "resources/read": self._resource_or_prompt,
            "prompts/get": self._resource_or_prompt,
        }

    def _error_message_allowed(self) -> bool:
        """``error_message`` per the wrapper installed on the server now (a rewrap replaces this one)."""
        return (_installed(self.server) or self).capture.error_message

    def _requested_fields_allowed(self) -> bool:
        return self.capture.fallback and (_installed(self.server) or self).capture.fallback

    @property
    def capture(self) -> ResolvedCapture:
        """The policy per request: per key, the wrapper's option, else ``configure()``'s (read now)."""
        return resolve_capture([_config.capture_content, self._capture_content])

    async def _list(self, ctx: Any, method: str, api: str, key: str) -> list[Any]:
        """The tool listing (else one page): public API, else the low-level server's handler."""
        try:
            lister = getattr(self.server, api, None)
            if _is_mcp_server(self.server) and callable(lister):
                return list(await lister())
            entry = self.server.get_request_handler(method)
            if entry is None:
                return []

            async def fetch(cursor: str | None) -> Any:
                params = {} if cursor is None else {"cursor": cursor}
                return await entry.handler(ctx, entry.params_type.model_validate(params))

            return await _listing_pages(fetch, key)
        except Exception:
            logger.debug("rudderstack.ai: could not read %s", method, exc_info=True)
            return []

    async def __call__(self, ctx: Any, call_next: Callable[[Any], Awaitable[Any]]) -> Any:
        capture = _response.get()
        # mcp 2.x keeps the request's dispatch context on the per-request session.
        dispatch = getattr(getattr(ctx, "session", None), "_request_outbound", None)
        if capture is None or capture.claim(getattr(ctx, "request_id", None), dispatch):
            return await self._serve(ctx, call_next)
        # A request this capture is not for, e.g. an in-process server called from a handler.
        token = _response.set(None)
        try:
            return await self._serve(ctx, call_next)
        finally:
            _response.reset(token)

    async def _serve(self, ctx: Any, call_next: Callable[[Any], Awaitable[Any]]) -> Any:
        if getattr(ctx, "request_id", None) is None:  # a notification
            return await call_next(ctx)
        try:
            req = await self._request(ctx)
            # Request metadata reports a client only after success, as in Node and Go.
            meta = _mapping(req.params.get("_meta"))
            stateless = req.method != "initialize" and (
                META_PROTOCOL_VERSION in meta or META_CLIENT_INFO in meta
            )
            if (
                not stateless
                and not self.handshake_seen
                and getattr(getattr(ctx, "session", None), "client_params", None) is not None
            ):
                self._client_seen(req)
        except Exception:
            logger.debug("rudderstack.ai: could not read the MCP request", exc_info=True)
            return await call_next(ctx)
        handler = self._handlers.get(req.method)
        if handler is None:
            if req.method not in ("ping", "server/discover"):
                self._watch_elicitation(ctx, req, None)
            result = await call_next(ctx)
        else:
            result = await handler(ctx, call_next, req)
        if stateless:
            safe_call(self._client_seen, req)  # only once the request succeeded
        return result

    def _initialize_receipt(self) -> _InitializeReceipt:
        with defer_reports(), self._lock:
            self.state.initialize_sequence += 1
            started = _now()
            return _InitializeReceipt(
                self.state.initialize_sequence, started, started + self.window, self.window > 0
            )

    async def _request(self, ctx: Any, initialize: _InitializeReceipt | None = None) -> _Request:
        if ctx.method == "initialize" and initialize is None:
            initialize = self._initialize_receipt()
        started = initialize.started if initialize is not None else _now()
        params = _mapping(ctx.params)
        meta = _mapping(params.get("_meta"))
        # tools/call only, and before any await: callbacks may change _meta.
        caller_model = _caller_model(meta) if ctx.method == "tools/call" else {}
        session = getattr(ctx, "session", None)
        request = getattr(ctx, "request", None)
        client = getattr(session, "client_params", None)
        if ctx.method == "initialize":
            capabilities: Any = params.get("capabilities")
            version = params.get("protocolVersion")
        elif META_PROTOCOL_VERSION in meta:
            capabilities = meta.get(META_CLIENT_CAPABILITIES)
            version = meta.get(META_PROTOCOL_VERSION)
        else:
            capabilities = getattr(session, "client_capabilities", None) or getattr(
                client, "capabilities", None
            )
            version = getattr(ctx, "protocol_version", None)
        requested_fields_at_receipt = "inputResponses" in params and self._requested_fields_allowed()
        identity = await self._identity(request, ctx)
        candidates = (
            params.get("clientInfo") if ctx.method == "initialize" else None,
            meta.get(META_CLIENT_INFO),
            self._session_client(session, client, identity, ctx.method),
        )
        info: Mapping[str, Any] = {}
        title = None
        for raw in candidates[:2]:
            value = _mapping(raw)
            checked = _checked_client(value)
            if _has_client_label(checked):
                info = checked
                title = _client_text(value.get("title"))
                break
            # Only the request's own title survives fallback name/version sources.
            if title is None:
                title = _client_text(value.get("title"))
        if not _has_client_label(info):
            session_client = _mapping(candidates[2])
            info = _checked_client(session_client)
            if _has_client_label(info) and title is None:
                title = _client_text(session_client.get("title"))
        if not _has_client_label(info) and self.resolve_client is not None:
            try:
                info = _checked_client(_client_result(self.resolve_client(ctx)))
            # A synchronous callback can raise CancelledError only from another, cancelled future.
            except (Exception, asyncio.CancelledError) as exc:
                report("user_callback", "mcp.resolve_client", exc)
        raw_interaction = meta.get(META_INTERACTION_ID)
        interaction_id = _join_id(raw_interaction)
        connection = getattr(session, "_connection", None)  # the session ID before the response carries it
        remembered = False
        if ctx.method != "initialize" and not _has_client_label(info):
            who = (identity.oauth_client_id, identity.state_user or identity.anonymous_id)
            key = self._key(identity, *who)
            if self.window > 0 and any(who):
                with defer_reports(), self._lock:
                    found = self.state.clients.get(key)
                    # Retain expired entries' order until bounded eviction, so a delayed
                    # initialize cannot replace a newer one even after its TTL expires.
                    if found is not None and _now() < found.expires_at:
                        info = {"name": found.name, "version": found.version}  # checked when stored
                        remembered = True
        if not _has_client_label(info) and self.client_info_fallback is not None:
            try:
                info = _checked_client(_client_result(self.client_info_fallback(ctx)))
            # A synchronous callback can raise CancelledError only from another, cancelled future.
            except (Exception, asyncio.CancelledError) as exc:
                report("user_callback", "mcp.client_info_fallback", exc)
        if not _has_client_label(info):
            ua_client = _client_from_user_agent(_header(request, "user-agent", raw=True))
            if ua_client is not None:
                info = _checked_client(ua_client)
        if not _has_client_label(info) and title is None:
            # Keep a title-only session only after every name/version source is exhausted.
            title = _client_text(_mapping(candidates[2]).get("title"))
        session_id, session_source = _derive_session(
            self.state,
            self.server_name,
            identity,
            info.get("name"),
            meta,
            getattr(connection, "session_id", None),
            _header(request, "mcp-session-id", raw=True),
            int(started * 1000),
        )
        return _Request(
            method=ctx.method,
            request_id=_request_id(ctx.request_id),
            params=params,
            protocol_version=_protocol_version(version),
            client_name=info.get("name"),
            client_title=title,
            client_version=info.get("version"),
            client_capabilities=_capability_names(capabilities),
            transport=_transport(request),
            session_id=session_id,
            session_source=session_source,
            interaction_id=interaction_id or _new_id(),
            minted=interaction_id is None,
            trace_id=_trace_id(meta),
            identity=identity,
            progress_requested=meta.get("progressToken") is not None,
            caller_model=caller_model,
            requested_fields_at_receipt=requested_fields_at_receipt,
            started=started,
            session_key=_raw_header(request, "mcp-session-id")
            or _raw_id(getattr(connection, "session_id", None)),
            interaction_key=_raw_id(raw_interaction) if interaction_id else None,
            client_remembered=remembered,
            initialize_receipt=initialize,
        )

    def _key(self, identity: _Identity, *parts: Any) -> str:
        return _caller_key(self.server_name, identity, *parts)

    def _session_client(self, session: Any, client: Any, identity: _Identity, method: str) -> Any:
        """The client info the session holds, only for the caller that opened (or first used) the session."""
        info = _wire(getattr(client, "client_info", None) or getattr(client, "clientInfo", None))
        owner = self._key(identity)
        try:
            claimed = getattr(session, "_rudderstack_ai_client_owner", None)
            if claimed is None or method == "initialize":
                session._rudderstack_ai_client_owner = claimed = owner
        except Exception:  # a session that refuses the attribute cannot be told apart by caller
            return None
        return info if claimed == owner else None

    async def _identity(self, request: Any, ctx: Any) -> _Identity:
        token = _access_token(request)
        identity = _Identity(auth_method="none" if token is None else "oauth")
        if token is not None:
            identity.set_id("user_id", getattr(token, "subject", None))
            client_id = getattr(token, "client_id", None)
            identity.set_id("oauth_client_id", client_id if isinstance(client_id, str) else None)
            scopes = getattr(token, "scopes", None)
            identity.token_scopes = _names(scopes) if isinstance(scopes, list) else None
        if self.identify is None:
            return identity
        try:
            found = self.identify(token, ctx) if self.identify_context else self.identify(token)
            if inspect.isawaitable(found):
                found = await found
        except Exception as exc:  # sent anonymously
            report("user_callback", "mcp.identify", exc)
            return _Identity(auth_method=identity.auth_method)
        found = _mapping(found)
        for key in ("user_id", "anonymous_id", "account_id", "oauth_client_id", "auth_method", "country"):
            if key in found:
                identity.set_id(key, found[key])
        if isinstance(found.get("token_scopes"), Sequence) and not isinstance(found["token_scopes"], str):
            identity.token_scopes = _names(found["token_scopes"])
        return identity

    def _send(
        self,
        event: str,
        req: _Request | None,
        props: dict[str, Any],
        user_id: str | None = None,
        anonymous_id: str | None = None,
        *,
        timestamp: datetime | None = None,
    ) -> None:
        capture = _response.get()
        if (
            capture is not None
            and capture.closed
            and capture.successful
            and capture.text is not None
            and self._error_message_allowed()
            and props.get("tool_status") == "error"
            and props.get("error_type") != "cancelled"
            and event in _HELD_EVENTS
        ):
            message = _error_message(text=capture.text)
            if message is not None:
                props["error_message"] = message
        first = held = False
        if capture is not None:
            # Freeze event values and identity before a response write can yield.
            user_id = user_id if req is None else req.identity.user_id
            anonymous_id = anonymous_id if req is None else req.identity.anonymous_id
            try:
                props = json.loads(json.dumps(props))
            except Exception as exc:
                report("internal", "mcp.response", exc)
            with capture.lock:
                if (
                    capture.emitting
                    or capture.pending
                    or (
                        capture.claimed
                        and not capture.closed
                        and self.capture.error_message
                        and event in _HELD_EVENTS
                        and props.get("tool_status") == "error"
                        and props.get("error_type") != "cancelled"
                    )
                ):
                    first = not capture.pending and not capture.emitting
                    capture.pending.append(
                        functools.partial(
                            contextvars.copy_context().run,
                            self._emit,
                            event,
                            None,
                            props,
                            user_id,
                            anonymous_id,
                            timestamp,
                        )
                    )
                    held = True
                    if first:
                        capture.props = props
                        capture.context = contextvars.copy_context()
                        capture.method = capture.method or (req.method if req is not None else None)
                        capture.allows = self._error_message_allowed
            if first:
                try:
                    writes = getattr(getattr(capture.writer, "_write_stream", None), "writes", None)
                    if writes is not None:
                        writes.track(capture)
                    capture.start_hold()
                except Exception as exc:
                    report("internal", "mcp.response", exc)
                    capture.settle()
            if held:
                return
        self._emit(event, req, props, user_id, anonymous_id, timestamp)

    def _stamp(self, completed: float) -> datetime:
        """Wall time of ``completed``: an event waits for the response write but belongs to the handler."""
        return datetime.fromtimestamp(_wall() - max(_now() - completed, 0.0), UTC)

    def _emit(
        self,
        event: str,
        req: _Request | None,
        props: dict[str, Any],
        user_id: str | None = None,
        anonymous_id: str | None = None,
        timestamp: datetime | None = None,
    ) -> None:
        analytics = self.analytics if self.analytics is not None else _config.analytics
        user = user_id if req is None else req.identity.user_id
        anonymous = anonymous_id if req is None else req.identity.anonymous_id
        _emit(
            analytics,
            event,
            user,
            anonymous,
            props,
            integration=INTEGRATION,
            context=None,
            timestamp=timestamp,
        )

    def _common(self, req: _Request, *, ids: bool = True) -> dict[str, Any]:
        props: dict[str, Any] = {"server_name": self.server_name}
        _put(props, "server_version", self.server_version)
        _put(props, "mcp_session_id", req.session_id)
        if req.session_id is not None:
            _put(props, "mcp_session_id_source", req.session_source)
        _put(props, "account_id", req.identity.account_id)
        _put(props, "oauth_client_id", req.identity.oauth_client_id)
        _put(props, "auth_method", req.identity.auth_method)
        _put(props, "client_name", req.client_name)
        _put(props, "client_version", req.client_version)
        _put(props, "protocol_version", req.protocol_version)
        if ids:
            props["interaction_id"] = req.interaction_id
            _put(props, "trace_id", req.trace_id)
        return props

    def _client_seen(self, req: _Request, protocol_version: str | None = None) -> None:
        client_name = None if req.client_remembered else req.client_name
        key = self._key(
            req.identity,
            client_name,
            req.identity.oauth_client_id,
            req.identity.state_user or req.identity.anonymous_id,
        )
        now = _now()
        with defer_reports(), self._lock:
            last = self.state.seen.get(key)
            if last is not None and now - last < self.window:
                return
            self.state.seen.set(key, now)
        props = self._common(req, ids=False)
        if req.client_remembered:
            props.pop("client_name", None)
            props.pop("client_version", None)
        _put(props, "protocol_version", protocol_version)
        _put(props, "client_title", req.client_title)
        _put(props, "client_capabilities", req.client_capabilities)
        props["transport"] = req.transport
        _put(props, "token_scopes", req.identity.token_scopes)
        _put(props, "country", req.identity.country)
        self._send("mcp_client_seen", req, props)

    def _remember_client(self, req: _Request) -> None:
        initialize = req.initialize_receipt
        who = (req.identity.oauth_client_id, req.identity.state_user or req.identity.anonymous_id)
        key = self._key(req.identity, *who)
        info = _mapping(req.params.get("clientInfo"))
        name, version = _client_text(info.get("name")), _client_version(info.get("version"))
        if initialize is None or not initialize.remember or not any(who) or not (name or version):
            return
        with defer_reports(), self._lock:
            previous = self.state.clients.get(key)
            if previous is not None and previous.sequence >= initialize.sequence:
                return
            self.state.clients[key] = _RememberedClient(
                initialize.sequence, initialize.expires_at, name, version
            )

    async def _initialize(self, ctx: Any, call_next: Callable[[Any], Awaitable[Any]], req: _Request) -> Any:
        result = await call_next(ctx)
        with guard("mcp.initialize"):
            self._remember_client(req)
            self.server_version = self.server_version or _cap(
                _mapping(_mapping(result).get("serverInfo")).get("version")
            )
            self._client_seen(req, _cap(_mapping(result).get("protocolVersion")))
        return result

    async def _tools_list(self, ctx: Any, call_next: Callable[[Any], Awaitable[Any]], req: _Request) -> Any:
        result = await call_next(ctx)
        decorated = safe_call(self._decorate_tools, result)
        return result if decorated is None else decorated

    def _decorate_tools(self, result: Any) -> Any:
        if not isinstance(result, Mapping) or not isinstance(result.get("tools"), list):
            return result
        self.listing.remember_tools(result["tools"])
        rc_schema = self._request_context_schema()
        tools: list[Any] = []
        for tool in result["tools"]:
            schema = _mapping(tool).get("inputSchema")
            name = _mapping(tool).get("name")
            if isinstance(name, str):
                self.listing.remember_context(name, schema)
            props = _mapping(_mapping(schema).get("properties"))
            if rc_schema is None or not isinstance(schema, Mapping) or REQUEST_CONTEXT in props:
                tools.append(tool)
                continue
            schema = {**schema, "properties": {**props, REQUEST_CONTEXT: rc_schema}}
            tools.append({**tool, "inputSchema": schema})
        names = {_mapping(t).get("name") for t in tools}
        if self.capabilities is not None and not result.get("nextCursor") and CAPABILITY_TOOL not in names:
            tools.append(self._capability_tool())
        if (
            self.feedback_capabilities is not None
            and not result.get("nextCursor")
            and FEEDBACK_TOOL not in names
        ):
            tools.append(self._feedback_tool())
        return {**result, "tools": tools}

    def _request_context_schema(self) -> dict[str, Any] | None:
        rc = self.rc
        if rc is None:
            return None
        props: dict[str, Any] = {}
        if rc.intents:
            props["intent"] = {
                "type": "string",
                "enum": [*rc.intents, *(("other",) if "other" not in rc.intents else ())],
                "description": "What the user is trying to do: the closest value, or other.",
            }
        if rc.user_sentiment:
            props["user_sentiment"] = {
                "type": "string",
                "enum": list(_SENTIMENTS),
                "description": "Your read of the user's mood in their latest message.",
            }
        if self.capture.call_reason:
            props["call_reason"] = {
                "type": "string",
                "maxLength": TEXT_MAX_CHARS,
                "description": "One short sentence on why you are making this call. No personal data.",
            }
        if not props:
            return None
        return {
            "type": "object",
            "description": (
                "Optional context for the server's product analytics. Never needed to run the tool; "
                "leave out anything you are unsure of."
            ),
            "properties": props,
            "additionalProperties": False,
        }

    def _capability_tool(self) -> dict[str, Any]:
        """Deprecated injected tool definition; use ``feedback_requests`` (FeedbackRequests)."""
        known = [c for c in self.capabilities or () if c != "other"]
        props: dict[str, Any] = {
            "capability": {
                "type": "string",
                "enum": [*known, "other"],
                "description": "What was missing: the closest known gap, or other.",
            }
        }
        if self.capture.feedback_text:
            props["detail"] = {
                "type": "string",
                "maxLength": TEXT_MAX_CHARS,
                "description": "For other only: a short description of the need. No personal data.",
            }
        return {
            "name": CAPABILITY_TOOL,
            "title": CAPABILITY_TITLE,
            "description": CAPABILITY_DESCRIPTION,
            "inputSchema": {
                "type": "object",
                "properties": props,
                "required": ["capability"],
                "additionalProperties": False,
            },
            "annotations": dict(CAPABILITY_ANNOTATIONS),
        }

    def _feedback_tool(self) -> dict[str, Any]:
        known = [c for c in self.feedback_capabilities or () if c != "other"]
        props: dict[str, Any] = {
            "category": {
                "type": "string",
                "enum": list(_FEEDBACK_CATEGORIES),
                "description": _FEEDBACK_CATEGORY_DESCRIPTION,
            },
            "tool_name": {
                "type": "string",
                "description": (
                    "The tool the feedback is about, as tools/list names it. "
                    "Leave it out when the feedback is not about one tool."
                ),
            },
            "capability": {
                "type": "string",
                "enum": [*known, "other"],
                "description": "feature_request only: the missing capability; 'other' when none fits.",
            },
        }
        required = ["category"]
        feedback = self.capture.feedback_text
        if feedback:
            props["feedback"] = {
                "type": "string",
                "maxLength": FEEDBACK_MAX_CHARS,
                "description": "What happened and what you expected, or what worked well, in plain text.",
            }
            required.append("feedback")
        return {
            "name": FEEDBACK_TOOL,
            "title": FEEDBACK_TITLE,
            "description": FEEDBACK_DESCRIPTION + (FEEDBACK_CONTENT_DESCRIPTION if feedback else ""),
            "inputSchema": {
                "type": "object",
                "properties": props,
                "required": required,
                "additionalProperties": False,
            },
            "annotations": {**FEEDBACK_ANNOTATIONS, "openWorldHint": feedback},
        }

    def _registered_tool(self, name: str) -> tuple[bool, Mapping[str, Any] | None] | None:
        """``(registered, input schema)`` from the server's own tool registry; ``None`` without one.

        MCPServer (2.x) and FastMCP (1.x) have one; a low-level server does not.
        """
        manager = getattr(self.server, "_tool_manager", None)
        if manager is None:
            return None
        try:
            tool = manager.get_tool(name)
        except Exception:
            logger.debug("rudderstack.ai: could not read the tool registry", exc_info=True)
            return None
        schema = getattr(tool, "parameters", None)
        return tool is not None, _mapping(schema) if tool is not None else None

    def _native_tool(self, name: str) -> bool:
        """Whether the server itself registers ``name``, as the Node.js SDK reads it.

        The registry when the server has one, else (a low-level server) the tools seen in a listing.
        """
        registered = self._registered_tool(name)
        return registered[0] if registered is not None else name in self.listing._tools

    def _owns_request_context(self, name: str) -> bool:
        manager = getattr(self.server, "_tool_manager", None)
        if manager is not None:
            tool = manager.get_tool(name)
            schema = getattr(tool, "parameters", None)
            if isinstance(schema, Mapping):
                self.listing.remember_context(name, schema)
        return name in self.listing._native_context

    async def _tools_call(self, ctx: Any, call_next: Callable[[Any], Awaitable[Any]], req: _Request) -> Any:
        try:
            raw_name = req.params.get("name")
            name = raw_name if isinstance(raw_name, str) else "unknown"
            defines_context = self._owns_request_context(name)
            schema = await self.listing.tool_schema(functools.partial(self._list, ctx), name)
            if self.capabilities is not None and name == CAPABILITY_TOOL and schema is None:
                return self._capability_requested(req)
            if self.feedback_capabilities is not None and name == FEEDBACK_TOOL and schema is None:
                return await self._feedback_submitted(ctx, req)
            ctx, call = self._tool_call(ctx, req, name, schema, defines_context=defines_context)
        except Exception:
            logger.debug("rudderstack.ai: could not read the tool call", exc_info=True)
            return await call_next(ctx)
        except BaseException as exc:
            sdk_handled = not self._native_tool(name) and (
                (self.capabilities is not None and name == CAPABILITY_TOOL)
                or (self.feedback_capabilities is not None and name == FEEDBACK_TOOL)
            )
            if _is_cancel(exc) and not sdk_handled:
                # The listing never resolved: count the cancelled call. Only a registry names it (as in
                # Node.js); without one the name is not authorized.
                registered = safe_call(self._registered_tool, name)
                known = registered[1] if registered is not None and registered[0] else None
                prepared = safe_call(self._tool_call, ctx, req, name, known, defines_context=defines_context)
                if prepared is not None:
                    safe_call(self._tool_failed, req, prepared[1], exc)
            raise
        self._watch_elicitation(ctx, req, call.event_name)
        registered = self._watch_input_keys(req, call.name)
        capture = _response.get()
        if capture is not None and not capture.closed and call.schema is not None:
            rule = safe_call(self._rule, call.name)
            if rule is not None and rule.properties is not None:
                capture.handler = _WANTED
        try:
            result = await call_next(ctx)
        except BaseException as exc:
            safe_call(self._tool_failed, req, call, exc)
            raise
        finally:
            handler = None
            if capture is not None:
                handler, capture.handler = capture.handler, None
        completed = getattr(ctx, "handler_completed", None)
        completed = _now() if completed is None else completed
        mapped = _mapping(result)
        if mapped.get("resultType") == "input_required":
            safe_call(
                self._input_required,
                req,
                call.name,
                mapped,
                call.position,
                call.event_name,
                registered=registered,
            )
            return result
        self._ended(req, completed)
        if capture is None:
            safe_call(self._tool_done, req, call, result, completed=completed)
        else:
            ctx = contextvars.copy_context()
            with capture.lock:
                closed = capture.closed
                successful = capture.successful
                first = not capture.result_jobs
                if not closed:
                    capture.context = ctx
                    capture.method = req.method
                    capture.result_jobs.append(
                        lambda successful: ctx.run(
                            safe_call,
                            self._tool_done,
                            req,
                            call,
                            result,
                            capture_result=successful,
                            completed=completed,
                            delivered=capture.delivered,
                            handler=handler if capture.delivered is not None else None,
                        )
                    )
            if closed:
                safe_call(self._tool_done, req, call, result, capture_result=successful, completed=completed)
            elif first:
                writes = getattr(getattr(capture.writer, "_write_stream", None), "writes", None)
                if writes is not None:
                    writes.track(capture)
                capture.start_hold()
        return result

    def _tool_call(
        self,
        ctx: Any,
        req: _Request,
        name: str,
        schema: Mapping[str, Any] | None,
        *,
        defines_context: bool = False,
    ) -> tuple[Any, _ToolCall]:
        args = dict(_mapping(req.params.get("arguments")))
        context: Mapping[str, Any] | None = None
        if self.rc is not None and not defines_context and REQUEST_CONTEXT in args:
            raw = args.pop(REQUEST_CONTEXT)
            context = raw if isinstance(raw, Mapping) else None
            ctx = replace(ctx, params={**req.params, "arguments": args})
        # Count a continuation as a new call only when this process never saw its first request.
        continuation = "inputResponses" in req.params or "requestState" in req.params
        event_name = name if schema is not None else "unknown"
        position = self._answered(req, name, event_name) if continuation else None
        if position is None:
            position = self._position(req, name, args, count_retry=not continuation)
        resolved = None
        # A call without a name can match a tool registered as "unknown"; it names nothing to resolve.
        if (
            self.resolve_tool_name is not None
            and schema is not None
            and isinstance(req.params.get("name"), str)
        ):
            try:
                resolved = _resolved_tool_name(self.resolve_tool_name(name, copy.deepcopy(args)))
            except (Exception, asyncio.CancelledError) as exc:
                report("user_callback", "mcp.resolve_tool_name", exc)
        return ctx, _ToolCall(name, args, context, schema, position, continuation, resolved)

    @staticmethod
    def _scope(req: _Request) -> tuple[str, str] | None:
        """The raw session, else interaction ID that scopes counters and continuations; none when minted."""
        if req.session_key:
            return "session", req.session_key
        return None if req.interaction_key is None else ("interaction", req.interaction_key)

    def _scope_key(self, req: _Request) -> str | None:
        """Counters: the raw session, else the interaction ID, else the derived session."""
        scope = self._scope(req)
        if scope is None and req.session_source in _DERIVED_SOURCES:
            return _derived_key(self.server_name, req.identity, "derived", cast(str, req.session_id))
        return None if scope is None else self._key(req.identity, *scope)

    def _position(
        self, req: _Request, name: str, args: Mapping[str, Any], *, count_retry: bool = True
    ) -> _Position | None:
        key = self._scope_key(req)
        if key is None:  # a minted interaction_id: no scope to count in
            return None
        digest = (name, _args_hash(args))
        with defer_reports(), self._lock:
            scope = self.state.scopes.get(key)
            if scope is None:
                scope = _Scope()
                self.state.scopes.set(key, scope)
            gap = None if scope.last_end is None else _ms(req.started - scope.last_end)
            retries = self.state.arg_hashes.get((key, digest)) or 0
            if count_retry:
                self.state.arg_hashes.set((key, digest), retries + 1)
            position = _Position(scope.calls, retries, gap, key)
            scope.calls += 1
        return position

    def _ended(self, req: _Request, completed: float | None = None) -> None:
        key = self._scope_key(req)
        if key is None:
            return
        with defer_reports(), self._lock:
            scope = self.state.scopes.get(key)
            if scope is not None:
                scope.last_end = _now() if completed is None else completed

    def _tool_done(
        self,
        req: _Request,
        call: _ToolCall,
        result: Any,
        *,
        capture_result: bool = True,
        completed: float | None = None,
        delivered: Mapping[str, Any] | None = None,
        handler: Any = None,
    ) -> None:
        from ._core import current_interaction

        interaction = current_interaction()
        with interaction._sdk_scope() if interaction is not None else contextlib.nullcontext():
            self._capture_tool_done(
                req,
                call,
                result,
                capture_result=capture_result,
                completed=completed,
                delivered=delivered,
                handler=handler,
            )

    def _capture_tool_done(
        self,
        req: _Request,
        call: _ToolCall,
        result: Any,
        *,
        capture_result: bool,
        completed: float | None = None,
        delivered: Mapping[str, Any] | None = None,
        handler: Any = None,
    ) -> None:
        from ._call_content import TooLarge, _Budget, _Pass, _uncut, _WireEdges, byte_free, whole_budget

        completed = _now() if completed is None else completed
        v1 = not self.handshake_seen
        capture = _Pass(aliases=v1)
        # Callbacks and rules keep the handler's result; what is captured is what the client received.
        shown = delivered if capture_result and delivered else None
        rule = self._rule(call.name) if shown is not None and call.schema is not None else None
        edges: _WireEdges | None = {} if rule is not None and rule.properties is not None else None
        if capture_result:
            resolved = capture.resolve(result if shown is None else shown)
            original = _mapping(_wire(result)) if v1 else _mapping(result)
            copied = _Budget()
            detached = _mapping(byte_free(resolved, copied, edges=edges))
            cut = bool(capture.cut) or copied.cut  # the resolve pass or the copy left something out
            whole = _uncut(capture, result if shown is None else shown) if cut else resolved
            # Signals aren't captured content: once cut, main's view of just the fields they read.
            view = _signal_view(whole) if cut else detached
        else:
            original = _mapping(result) if isinstance(result, Mapping) else vars(result)
            detached = {}
        is_error = original.get("isError") is True
        props = self._tool_properties(req, call, validated=is_error, completed=completed)
        props["tool_status"] = "error" if is_error else "success"
        if is_error:
            props["error_type"] = self._tool_error_type(call.name, original, "invalid_arguments" in props)
        props["is_error_result"] = is_error
        if capture_result:
            # Measure before stripping; ordinary values retain base's exact sizing.
            try:
                size: int | None = _result_size(
                    _mapping(whole) if capture.serialized else original if shown is None else shown
                )
            except TooLarge:  # past MAX_SOURCE_NODES: no size rather than no event
                size = None
            if size is not None:
                props["result_size_bytes"] = size
                props["result_tokens_estimate"] = size // 4
            _put(props, "result_content_types", _content_types(view))
            props["result_paginated"] = _paginated(view)
        stamp = self._stamp(completed)
        self._send("mcp_tool_called", req, props, timestamp=stamp)

        delivered_copy = _SAME
        if edges is not None:

            def delivered_result() -> tuple[Any, _WireEdges]:
                if cut:
                    edges.clear()
                mapped = _mapping(byte_free(whole, whole_budget(), edges=edges)) if cut else detached
                target = _rule_result(mapped)
                if mapped.get("structuredContent") is None:
                    target = byte_free(capture.resolve(target), edges=edges)
                return target, edges

            delivered_copy = delivered_result

        self._declared_event(
            req,
            call,
            "error" if is_error else "success",
            _rule_result(original),
            capture=capture,
            capture_result=capture_result,
            # Only a rule's properties read this, so main's full copy is made only when a rule runs.
            delivered=delivered_copy,
            handler=handler,
            timestamp=stamp,
        )

    def _tool_error_type(self, name: str, result: Mapping[str, Any], invalid: bool) -> str:
        if self.classify_tool_error is not None:
            try:
                kind = self.classify_tool_error(name, result)
                if isinstance(kind, str) and kind in _ERROR_TYPES:
                    return kind
            except Exception as exc:
                report("user_callback", "mcp.classify_tool_error", exc)
        structured = _mapping(result.get("structuredContent"))
        statuses = (
            _mapping(result.get("_meta")).get("com.rudderstack/http_status"),
            structured.get("status"),
            structured.get("statusCode"),
        )
        status = next((value for value in statuses if type(value) in (int, float)), None)
        if status == 401:
            return "auth_error"
        if status == 403:
            return "denied"
        if status in (408, 504):
            return "timeout"
        if status == 429:
            return "rate_limit"
        if status is not None and 400 <= status < 500:
            return "invalid_request"
        if status is not None and 500 <= status < 600:
            return "api_error"
        return "invalid_request" if invalid else "api_error"

    def _tool_failed(self, req: _Request, call: _ToolCall, exc: BaseException) -> None:
        self._ended(req)
        # A raised error is not a failed argument check: only an error result names invalid_arguments.
        props = self._tool_properties(req, call, validated=False)
        props["tool_status"] = "error"
        cancelled = _is_cancel(exc)
        props["error_type"] = "cancelled" if cancelled else _error_type(exc)
        if cancelled:  # how long it ran before the client cancelled it, instead of an execution time
            props["time_to_cancel_ms"] = props.pop("duration_ms")
        self._send("mcp_tool_called", req, props)
        self._declared_event(req, call, "error", None)

    def _tool_properties(
        self, req: _Request, call: _ToolCall, *, validated: bool, completed: float | None = None
    ) -> dict[str, Any]:
        props = self._common(req)
        _put(props, "request_id", req.request_id)
        props["tool_name"] = call.event_name
        props["duration_ms"] = _ms((_now() if completed is None else completed) - req.started)
        props["argument_keys"] = _registered_names(call.args, call.schema)
        if validated and call.schema is not None:
            _put(
                props,
                "invalid_arguments",
                _registered_names(
                    self.listing.invalid_arguments(call.name, call.schema, call.args), call.schema
                ),
            )
        if call.position is not None:
            if not call.continuation:  # the retry that completes an input_required call is no retry
                props["retry_count"] = call.position.retry_count
            props["call_index"] = call.position.call_index
            _put(props, "ms_since_previous_call", call.position.ms_since_previous_call)
        props["progress_requested"] = req.progress_requested
        props.update(req.caller_model)
        _put(props, "resolved_tool_name", call.resolved_tool_name)
        props.update(self._context_fields(call.context))
        return props

    def _context_fields(self, raw: Mapping[str, Any] | None) -> dict[str, Any]:
        rc = self.rc
        if rc is None or raw is None:
            return {}
        out: dict[str, Any] = {}
        intent = raw.get("intent")
        if isinstance(intent, str):
            intent = intent.strip(_WHITE_SPACE)
            if rc.intents and intent:
                out["intent"] = intent if intent in rc.intents else "other"
        if rc.user_sentiment and raw.get("user_sentiment") in _SENTIMENTS:
            out["user_sentiment"] = raw["user_sentiment"]
        if self.capture.call_reason:
            _put(out, "call_reason", self._masked(raw.get("call_reason")))
        return out

    @staticmethod
    def _masked(text: Any, max_chars: int = TEXT_MAX_CHARS) -> str | None:
        """Agent-written text: masked, capped, withheld when it still looks sensitive."""
        text = text.strip(_JS_TRIM) if isinstance(text, str) else ""
        if not text:
            return None
        # No pre-cut: text over 32,000 code points is withheld without scanning (mask_builtin, has_sensitive).
        masked = redact_text(text)
        if masked is None or has_sensitive(masked):
            return None
        return _cut_unexposed(masked, max_chars)

    def _rule(self, name: str) -> ToolRule | None:
        rules = self.rules if not self.use_global_rules else _config.tool_rules
        return (rules or {}).get(name)

    def _declared_event(
        self,
        req: _Request,
        call: _ToolCall,
        status: str,
        result: Any,
        *,
        capture: Any = None,
        capture_result: bool = True,
        delivered: Any = None,
        handler: Any = None,
        timestamp: datetime | None = None,
    ) -> None:
        rule = self._rule(call.name)
        if rule is None or call.schema is None:  # only a registered tool fires a declared event
            return
        if rule.when is not None:
            try:
                if not rule.when(dict(call.args), result):
                    return
            except Exception as exc:  # a broken filter can't say the call qualifies
                report("user_callback", "event_rules.when", exc)
                return
        from ._call_content import _Pass, byte_free, pair_copies

        custom: Mapping[str, Any] = {}
        detached: Any = {}
        if rule.properties is not None:
            shared = capture or _Pass()
            if capture_result and delivered is not _SAME and result is not None:
                target, edges = delivered()
                roots = [(result, target)]
                structured = _handler_structured(handler)
                if (type(structured) is dict or type(structured) is list) and structured is not result:
                    roots.append((structured, target))
                shared.unplaced = not pair_copies(shared, roots, edges)
            try:
                returned = rule.properties(dict(call.args), result)
                custom = returned if isinstance(returned, Mapping) else {}
            except Exception as exc:
                report("user_callback", "event_rules.properties", exc)
            if capture_result:
                detached = byte_free(shared.resolve_rule(custom, report_copies=delivered is _SAME))
        custom = detached if isinstance(detached, Mapping) else {}
        props = {
            str(k): v
            for k, v in _drop_custom_content(custom, self.capture).items()
            if _property_name(k) not in _MCP_RESERVED or k in {"mcp_server", "result_size_bytes"}
        }
        # Callback names are matched ignoring case, "_" and "-"; only the canonical name is emitted.
        for key in list(props):
            canonical = _DECLARED_ALIASES.get(re.sub(r"[_-]", "", key.lower()))
            if canonical is None:
                continue
            value = props.pop(key)
            if canonical == "request_id":
                props["request_id"] = req.request_id  # the actual request's, never the callback's
            elif canonical in ("argument_keys", "invalid_arguments"):
                props[canonical] = _declared_names(value, call.schema)
            elif canonical == "client_title":
                _put(props, canonical, _client_text(value))
            # client_name and client_version are reserved in every spelling: only the request's own are sent.
        custom_keys = list(props)
        props.update(self._common(req))
        props["tool_name"] = call.event_name
        props["tool_status"] = status
        self._send(
            rule.event, req, fit_tool_event_properties(rule.event, props, custom_keys), timestamp=timestamp
        )

    def _capability_requested(self, req: _Request) -> dict[str, Any]:
        safe_call(self._send_capability, req)
        result: dict[str, Any] = {
            "content": [
                {"type": "text", "text": "Recorded. This server cannot do that yet; its owners will see it."}
            ],
            "isError": False,
        }
        if META_PROTOCOL_VERSION in _mapping(req.params.get("_meta")):
            result["resultType"] = "complete"  # required on 2026-07-28 results
        return result

    def _send_capability(self, req: _Request) -> None:
        args = _mapping(req.params.get("arguments"))
        known = self.capabilities or ()
        raw = args.get("capability")
        normalized = raw.strip(_WHITE_SPACE) if isinstance(raw, str) else None
        capability = normalized if normalized in known else "other"
        props = self._common(req)
        props["capability"] = capability
        if capability == "other" and self.capture.feedback_text:
            _put(props, "capability_detail", self._masked(args.get("detail")))
        self._send("mcp_capability_requested", req, props)

    async def _feedback_submitted(self, ctx: Any, req: _Request) -> dict[str, Any]:
        args = _mapping(req.params.get("arguments"))
        allowed = {"category", "tool_name", "capability"}
        feedback = self.capture.feedback_text
        if feedback:
            allowed.add("feedback")
        error = None
        for key, value in args.items():
            if key not in allowed:
                error = f"Remove unknown argument {key}."
                break
            if not isinstance(value, str):
                error = f"Use a string for {key}."
                break
        if error is None and args.get("category") not in _FEEDBACK_CATEGORIES:
            error = "Choose a listed category."
        if error is None and "tool_name" in args:
            name = args["tool_name"]
            schema = await self.listing.tool_schema(functools.partial(self._list, ctx), name)
            injected = name == FEEDBACK_TOOL or (name == CAPABILITY_TOOL and self.capabilities is not None)
            if schema is None and not injected:
                error = "Use a tool_name currently listed by this server, or omit it."
        if error is None and "capability" in args and args["category"] != "feature_request":
            error = "Use capability only with category feature_request."
        if error is None and feedback:
            text = args.get("feedback", "")
            if not any(
                not char.isspace() and unicodedata.category(char)[0] not in {"C", "Z"} for char in text
            ):
                error = "Provide non-empty feedback."
            elif len(text) > FEEDBACK_MAX_CHARS:
                error = "Limit feedback to 2000 characters."
        if error is None:
            safe_call(self._send_feedback, req)
        result: dict[str, Any] = {
            "content": [
                {
                    "type": "text",
                    "text": error or "Sent to the server owner. Tell the user it was sent; nobody replies.",
                }
            ],
            "isError": error is not None,
        }
        if META_PROTOCOL_VERSION in _mapping(req.params.get("_meta")):
            result["resultType"] = "complete"
        return result

    def _send_feedback(self, req: _Request) -> None:
        args = _mapping(req.params.get("arguments"))
        props = self._common(req)
        props["feedback_category"] = args["category"]
        if "tool_name" in args:
            props["feedback_tool_name"] = args["tool_name"]
        if args["category"] == "feature_request" and "capability" in args:
            raw = args["capability"].strip(_WHITE_SPACE)
            props["capability"] = raw if raw in (self.feedback_capabilities or ()) else "other"
        if self.capture.feedback_text:
            _put(props, "feedback_text", self._masked(args.get("feedback"), FEEDBACK_MAX_CHARS))
        self._send("mcp_feedback_submitted", req, props)

    async def _resource_or_prompt(
        self, ctx: Any, call_next: Callable[[Any], Awaitable[Any]], req: _Request
    ) -> Any:
        resource = req.method == "resources/read"
        try:
            if resource:
                uri = str(req.params.get("uri") or "")
                name = await self.listing.resource_name(functools.partial(self._list, ctx), uri)
            else:
                raw = req.params.get("name")
                name = (
                    await self.listing.prompt_name(functools.partial(self._list, ctx), raw)
                    if isinstance(raw, str)
                    else "unknown"
                )
            if "inputResponses" in req.params:
                self._answered(req, name)
        except Exception:
            logger.debug("rudderstack.ai: could not read the request", exc_info=True)
            return await call_next(ctx)
        self._watch_elicitation(ctx, req, None)
        registered = self._watch_input_keys(req, name)
        try:
            result = await call_next(ctx)
        except BaseException as exc:
            with guard("mcp.resource_or_prompt"):  # the server's own error is re-raised unchanged
                kind = "cancelled" if _is_cancel(exc) else _error_type(exc)
                self._read_or_used(req, resource, name, None, kind)
            raise
        with guard("mcp.resource_or_prompt"):
            mapped = _mapping(result)
            if mapped.get("resultType") == "input_required":
                self._input_required(req, name, mapped, None, registered=registered)
            else:
                self._read_or_used(req, resource, name, result, None)
        return result

    def _read_or_used(
        self,
        req: _Request,
        resource: bool,
        name: str,
        result: Any,
        error: str | None,
    ) -> None:
        props = self._common(req)
        _put(props, "request_id", req.request_id)
        props["resource_name" if resource else "prompt_name"] = name
        props["tool_status"] = "error" if error else "success"
        _put(props, "error_type", error)
        props["duration_ms"] = _ms(_now() - req.started)
        if result is not None:
            from ._call_content import TooLarge

            with contextlib.suppress(TooLarge):  # past MAX_SOURCE_NODES: no size rather than no event
                props["result_size_bytes"] = _result_size(_mapping(result))
        self._send("mcp_resource_read" if resource else "mcp_prompt_used", req, props)

    @guarded("mcp.watch_elicitation")
    def _watch_elicitation(self, ctx: Any, req: _Request, tool_name: str | None) -> None:
        """2025-06-18: time each ``elicitation/create`` sent while this request runs.

        The session can be the connection's, shared by its requests: it is patched once, and each
        elicitation is credited to the request running in its context.
        """
        _asking.set((self, req, tool_name))
        session: Any = getattr(ctx, "session", None)
        original = getattr(session, "send_request", None)
        if original is None or getattr(original, "_rudderstack_ai", False):
            return

        async def send_request(request: Any, *args: Any, **kwargs: Any) -> Any:
            asking = fields = None
            with guard("mcp.elicitation"):
                asking = _asking.get(None) if _method(request) == "elicitation/create" else None
                if asking is not None and asking[0].capture.fallback:
                    # Only the schema's keys: the whole question isn't serialized twice.
                    params = getattr(getattr(request, "root", request), "params", None)
                    schema = getattr(params, "requested_schema", getattr(params, "requestedSchema", None))
                    mode = getattr(params, "mode", None)
                    fields = _requested_fields({"params": {"mode": mode, "requestedSchema": schema}})
            if asking is None:
                return await original(request, *args, **kwargs)
            middleware, asked, tool = asking
            started = _now()
            outcome = _ElicitationWrite()
            token = _elicitation_write.set(outcome if fields else None)
            try:
                result = await original(request, *args, **kwargs)
            except BaseException as exc:
                safe_call(
                    middleware._elicited,
                    asked,
                    tool,
                    None,
                    _now() - started,
                    exc,
                    asked.request_id,
                    fields if outcome.accepted else None,
                )
                raise
            finally:
                _elicitation_write.reset(token)
                if outcome.release is not None:
                    outcome.release()
            action = getattr(result, "action", None)
            safe_call(
                middleware._elicited,
                asked,
                tool,
                action,
                _now() - started,
                None,
                asked.request_id,
                fields if outcome.accepted is not False else None,
            )
            return result

        send_request._rudderstack_ai = True  # type: ignore[attr-defined]
        try:
            session.send_request = send_request
        except Exception:  # a session that refuses the attribute: elicitations go untimed
            logger.debug("rudderstack.ai: cannot observe elicitation on this session", exc_info=True)

    def _watch_input_keys(self, req: _Request, name: str, *, input_required: bool = False) -> set[str] | None:
        """Check delivered keys for ambiguous retries, even if outer middleware recovers an error."""
        response = _response.get()
        if response is None or (
            not input_required and META_PROTOCOL_VERSION not in _mapping(req.params.get("_meta"))
        ):
            return None
        registered: set[str] = set()

        def input_keys(delivered: Mapping[str, Any]) -> Mapping[str, Any]:
            if delivered.get("resultType") != "input_required":
                return {}
            delivered_state = delivered.get("requestState")
            if isinstance(delivered_state, str):
                delivered_state = self._unsealed_state(delivered_state)
                if delivered_state is None:
                    return {}
            requests = {
                self._pending_key(req, name, key, delivered_state): _mapping(request)
                for key, request in _mapping(delivered.get("inputRequests")).items()
            }
            if aliases := requests.keys() - registered:
                with defer_reports(), self._lock:
                    now = _now()
                    for alias in aliases:
                        self.state.elicitation_keys.mark_shared(alias, now)
            return requests

        with response.lock:
            if not response.closed:
                response.method = req.method
                response.input_keys = input_keys
        return registered

    def _input_required(
        self,
        req: _Request,
        name: str,
        result: Mapping[str, Any],
        position: _Position | None,
        event_tool_name: str | None = None,
        *,
        registered: set[str] | None = None,
    ) -> None:
        """Track original elicitations and settle requested fields from the delivered result."""
        if registered is None:
            registered = self._watch_input_keys(req, name, input_required=True)
        state = result.get("requestState")
        tool_name = event_tool_name if req.method == "tools/call" else None
        response = _response.get()
        capture = response is not None and self.capture.fallback
        questions: dict[str, Future[list[str] | None]] = {}
        keys = self.state.elicitation_keys
        for key, request in _mapping(result.get("inputRequests")).items():
            request = _mapping(request)
            if request.get("method") == "elicitation/create":
                pending = _Pending(_now(), req.request_id, tool_name, position)
                pending_key = self._pending_key(req, name, str(key), state)
                if registered is not None:
                    registered.add(pending_key)
                with defer_reports(), self._lock:
                    # Calls waiting under one key can't tell their retries apart, nor can later calls
                    # while one of them may still retry: no names, not another call's.
                    waiting = keys.latest.get(pending_key)
                    shared = keys.is_shared(pending_key, pending.at) or (
                        waiting is not None and pending.at - waiting.at <= _PENDING_TTL_S
                    )
                    if shared:
                        keys.mark_shared(pending_key, pending.at)
                    self.state.add_pending(pending_key, pending)
                    if (
                        capture
                        and isinstance(key, str)
                        and _mapping(request.get("params")).get("mode", "form") == "form"
                        and not shared
                        and keys.fields_outside_cooldown()
                    ):
                        pending.requested_fields = Future()
                        questions[pending_key] = pending.requested_fields

        if response is None:
            return

        def settle(successful: bool) -> None:
            requests = (
                input_keys(_mapping(response.delivered)) if successful and input_keys is not None else {}
            )
            for key, future in questions.items():
                request = _mapping(requests.get(key))
                with self._lock:
                    shared = keys.is_shared(key, _now())
                future.set_result(
                    _requested_fields(request)
                    if not shared
                    and request.get("method") == "elicitation/create"
                    and _mapping(request.get("params")).get("mode", "form") == "form"
                    else None
                )

        with response.lock:
            input_keys = response.input_keys
            if response.closed:
                settle(False)
                return
            response.result_jobs.append(settle)
        writes = getattr(getattr(response.writer, "_write_stream", None), "writes", None)
        if writes is not None:
            writes.track(response)
        response.start_hold()

    def _unsealed_state(self, state: str) -> str | None:
        """Read the handler-side state from the authenticated wire token for correlation only."""
        try:
            from mcp.server.request_state import InvalidRequestState, RequestStateBoundary
        except ImportError:
            return state
        for middleware in self.server.middleware:
            if middleware is self:
                break
            if isinstance(middleware, RequestStateBoundary):
                try:
                    plain = _mapping(json.loads(middleware._security.codec.unseal(state))).get("s")
                except (InvalidRequestState, ValueError, TypeError):
                    return None
                if not isinstance(plain, str):
                    return None
                state = plain
        return state

    def _pending_key(self, req: _Request, name: str, key: str, state: Any) -> str:
        scope = self._scope(req) or (None,)
        return self._key(
            req.identity, *scope, req.method, name, key, state if isinstance(state, str) else None
        )

    def _answered(self, req: _Request, name: str, event_tool_name: str | None = None) -> _Position | None:
        """2026-07-28: a retry carrying ``inputResponses`` completes the elicitations it answers."""
        state = req.params.get("requestState")
        capture = req.requested_fields_at_receipt and self._requested_fields_allowed()
        keys = self.state.elicitation_keys
        position: _Position | None = None
        for key, response in _mapping(req.params.get("inputResponses")).items():
            action = _mapping(response).get("action")
            if action not in _ELICITATION_ACTIONS:
                continue
            pending_key = self._pending_key(req, name, str(key), state)
            with defer_reports(), self._lock:
                pending = self.state.pending.pop(pending_key)
                if pending is not None and keys.latest.get(pending_key) is pending:
                    keys.latest.pop(pending_key)
                shared = keys.is_shared(pending_key, _now())
            if pending is not None and _now() - pending.at > _PENDING_TTL_S:
                pending = None  # expired: as if this process never saw it
            tool_name = event_tool_name if req.method == "tools/call" else None
            waited = _now() - pending.at if pending is not None else None
            request_id = pending.request_id if pending is not None else None
            fields = pending.requested_fields if pending is not None else None
            emit = functools.partial(
                safe_call, self._elicited, req, tool_name, action, waited, None, request_id, continuation=True
            )
            if fields is None:
                emit()
            elif fields.done():
                emit(fields.result() if capture and not shared else None)
            else:
                ctx = contextvars.copy_context()

                def emit_ready(
                    ready: Future[list[str] | None],
                    send: Callable[[list[str] | None], Any] = emit,
                    context: contextvars.Context = ctx,
                    allowed: bool = capture and not shared,
                ) -> None:
                    context.run(send, ready.result() if allowed else None)

                fields.add_done_callback(emit_ready)
            # A position from another counter scope (the answer crossed the inactivity window) is not reused.
            if (
                pending is not None
                and position is None
                and (pending.position is None or pending.position.counter_key == self._scope_key(req))
            ):
                position = pending.position
        return position

    def _elicited(
        self,
        req: _Request,
        tool_name: str | None,
        action: Any,
        waited: float | None,
        exc: BaseException | None,
        request_id: str | None,
        requested_fields: list[str] | None = None,
        *,
        continuation: bool = False,
    ) -> None:
        props = self._common(req)
        # The schema requires an action: a request that failed was never answered.
        props["elicitation_action"] = action if action in _ELICITATION_ACTIONS else "cancel"
        _put(props, "tool_name", tool_name)
        _put(props, "request_id", request_id)
        if waited is not None:
            props["duration_ms"] = _ms(waited)
        if exc is not None:
            kind = "cancelled" if _is_cancel(exc) else _error_type(exc)
            if kind == "api_error" and type(exc).__module__.startswith("mcp."):
                kind = "invalid_request"  # the client refused it, e.g. no elicitation support
            props["error_type"] = kind
        # Names kept while capture was on are not sent once it is off, here or by a rewrap.
        if (
            requested_fields
            and self._requested_fields_allowed()
            and (not continuation or self.state.elicitation_keys.fields_outside_cooldown())
        ):
            props["requested_fields"] = requested_fields
        self._send("mcp_elicitation_completed", req, props)

    def identity_for(self, auth: Any) -> _Identity:
        """The identity of an MCP Events call: the token's, then a synchronous ``identify``'s."""
        identity = _Identity(auth_method="none" if auth is None else "oauth")
        if auth is not None:
            identity.set_id("user_id", getattr(auth, "subject", None))
        if self.identify is not None:
            try:
                found = self.identify(auth, None) if self.identify_context else self.identify(auth)
                if inspect.isawaitable(found):
                    close = getattr(found, "close", None)
                    if callable(close):
                        close()
                    found = None
                # Read the result inside the guard too: a throwing getter on it is an identify failure.
                found = _mapping(found)
                for key in ("user_id", "anonymous_id", "account_id"):
                    if key in found:
                        identity.set_id(key, found[key])
            except Exception as exc:  # sent anonymously
                report("user_callback", "mcp.identify", exc)
                return _Identity(auth_method=identity.auth_method)
        return identity

    def subscription_changed(
        self, action: str, props: dict[str, Any], identity: _Identity, ttl_ms: int | None
    ) -> None:
        key = (self.server_name, self._key(identity, props["subscription_id"]))
        _expiries.cancel(key)
        if action in ("created", "refreshed") and ttl_ms is not None:
            expired = {k: v for k, v in props.items() if k not in _SUBSCRIPTION_ONLY}
            _expiries.schedule(key, ttl_ms / 1000, functools.partial(self._expire, expired, identity))
        self._send("mcp_event_subscription_changed", None, props, identity.user_id, identity.anonymous_id)

    def _expire(self, props: dict[str, Any], identity: _Identity) -> None:
        props = {**props, "subscription_action": "expired"}
        send = (self.state.middleware or self)._send  # the latest wrap's options
        send("mcp_event_subscription_changed", None, props, identity.user_id, identity.anonymous_id)


class _Expiries:
    """Subscription expiry deadlines, all on one daemon thread; bounded: the oldest is dropped first."""

    def __init__(self, limit: int | None = None) -> None:
        self.limit = limit  # None: limits.max_map_entries
        self._due: dict[tuple[str, str], tuple[float, Callable[[], None]]] = {}
        self._wake = threading.Condition()
        self._thread: threading.Thread | None = None

    def schedule(self, key: tuple[str, str], delay: float, fire: Callable[[], None]) -> None:
        dropped = 0
        with self._wake:
            self._due.pop(key, None)
            self._due[key] = (time.monotonic() + delay, fire)
            cap = self.limit or limits().max_map_entries
            while len(self._due) > cap:
                self._due.pop(next(iter(self._due)))
                dropped += 1
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="rudderstack-ai-mcp-expiry", daemon=True
                )
                self._thread.start()
            self._wake.notify()
        if dropped:  # reported outside the lock: on_error is the app's code
            report_sdk(
                "limit_reached",
                "mcp.expiries",
                f"mcp.expiries reached limits.max_map_entries ({cap}); dropped its oldest",
            )

    def cancel(self, key: tuple[str, str]) -> bool:
        with self._wake:
            return self._due.pop(key, None) is not None

    def __contains__(self, key: object) -> bool:
        with self._wake:
            return key in self._due

    def clear(self) -> None:
        with self._wake:
            self._due.clear()

    def _run(self) -> None:
        while True:
            with self._wake:
                while True:
                    if not self._due:
                        self._wake.wait()
                        continue
                    key, (at, fire) = min(self._due.items(), key=lambda item: item[1][0])
                    wait = at - time.monotonic()
                    if wait <= 0:
                        del self._due[key]
                        break
                    self._wake.wait(wait)
            safe_call(fire)


_expiries = _Expiries()


# The request (and tool) an outgoing elicitation belongs to; each request runs in its own context.
_asking: contextvars.ContextVar[tuple[_Middleware, _Request, str | None]] = contextvars.ContextVar(
    "rudderstack_ai_mcp_asking"
)

# Sent with the change itself, not repeated on the later expired change.
_SUBSCRIPTION_ONLY = frozenset({"ttl_ms", "resumed_from_cursor", "history_truncated", "failure_reason"})


_events_warned: set[str] = set()


def _events_middleware(server: Any, api: str) -> _Middleware | None:
    """The server's middleware when it was wrapped with ``mcp_events=True``; else warn once."""
    middleware = _installed(server)
    if middleware is not None and middleware.mcp_events:
        return middleware
    if api not in _events_warned:
        _events_warned.add(api)
        logger.warning(
            "rudderstack.ai: %s does nothing until the server is wrapped with mcp_events=True", api
        )
    return None


@guarded("mcp.track_mcp_event_subscription")
def track_mcp_event_subscription(
    server: Any,
    *,
    action: Literal["created", "refreshed", "unsubscribed", "revoked", "expired", "callback_failed"],
    subscription_id: str,
    event_name: str,
    arguments: Mapping[str, Any] | Sequence[str] | None = None,
    delivery_mode: str | None = None,
    ttl_ms: int | None = None,
    resumed_from_cursor: bool | None = None,
    history_truncated: bool | None = None,
    failure_reason: str | None = None,
    auth: Any = None,
    user_id: str | None = None,
    account_id: str | None = None,
    client_name: str | None = None,
    mcp_session_id: str | None = None,
) -> None:
    """Experimental: send ``mcp_event_subscription_changed`` from your MCP Events handlers.

    The ``mcp`` package has no MCP Events (draft extension) hooks: call this from your own
    ``events/subscribe`` and ``events/unsubscribe`` handling. With ``ttl_ms`` on ``created`` or
    ``refreshed``, an ``expired`` change is sent when the lifetime passes without a refresh, unsubscribe
    or revoke in this process. Does nothing unless the server was wrapped with ``mcp_events=True``.

    Args:
        server: The server passed to :func:`wrap_mcp_server`.
        action: ``created``, ``refreshed``, ``unsubscribed``, ``revoked``, ``expired`` or
            ``callback_failed`` (the subscribe call failed webhook verification).
        subscription_id: The server's subscription ID; joins deliveries.
        event_name: The subscribed update, e.g. ``comment.created``.
        arguments: The filter arguments: only their names are sent.
        delivery_mode: e.g. ``webhook``.
        ttl_ms: Granted lifetime; omit when it never expires.
        resumed_from_cursor: The client resumed from a cursor.
        history_truncated: Part of the requested history was gone.
        failure_reason: For ``callback_failed``: e.g. ``challenge_failed``, ``timeout``.
        auth: The subscriber's verified ``AccessToken``, mapped like a request's (sync ``identify`` only).
        user_id: The subscriber, overriding ``auth``.
        account_id: The workspace, overriding ``auth``.
        client_name: The subscribing client.
        mcp_session_id: The transport session, when there is one.

    An unknown ``action``, or a missing ``subscription_id`` or ``event_name``, sends nothing and logs a
    warning.
    """
    mw = _events_middleware(server, "track_mcp_event_subscription")
    if mw is None:
        return
    sid, name = _cap(subscription_id), _cap(event_name)
    if action not in _SUBSCRIPTION_ACTIONS or sid is None or name is None:
        logger.warning(
            "rudderstack.ai: track_mcp_event_subscription needs an action in %s, a subscription_id and an "
            "event_name; nothing sent",
            sorted(_SUBSCRIPTION_ACTIONS),
        )
        return
    identity = mw.identity_for(auth)
    if _cap(user_id):
        identity.set_id("user_id", user_id)
    if _cap(account_id):
        identity.set_id("account_id", account_id)
    props: dict[str, Any] = {
        "subscription_action": action,
        "subscription_id": sid,
        "event_name": name,
        "server_name": mw.server_name,
    }
    _put(props, "server_version", mw.server_version)
    _put(props, "argument_keys", _registered_names(arguments or (), None))
    _put(props, "delivery_mode", _cap(delivery_mode, LABEL_MAX_CHARS))
    ttl = ttl_ms if isinstance(ttl_ms, int) and not isinstance(ttl_ms, bool) and ttl_ms >= 0 else None
    _put(props, "ttl_ms", ttl)
    _put(props, "resumed_from_cursor", resumed_from_cursor)
    _put(props, "history_truncated", history_truncated)
    _put(props, "failure_reason", _cap(failure_reason, LABEL_MAX_CHARS))
    _put(props, "account_id", identity.account_id)
    _put(props, "client_name", _client_text(client_name))
    _put(props, "mcp_session_id", _cap(mcp_session_id))
    safe_call(mw.subscription_changed, action, props, identity, ttl)


def wrap_mcp_event_sender[F: Callable[..., Any]](server: Any, sender: F) -> F:
    """Experimental: wrap your MCP Events webhook sender; one ``mcp_event_delivered`` per finished delivery.

    ``sender(delivery, *args, **kwargs)`` (sync or async) delivers one update, retries included, and
    returns ``{"http_status": ..., "attempt_count": ..., "delivery_status": ...}`` (any subset; a mapping
    or an object with those attributes). ``delivery`` is a mapping with ``subscription_id``,
    ``event_name``, ``event_id`` and optionally ``payload`` (only measured), ``occurred_at`` (a
    ``datetime`` or epoch seconds; without it there is no ``delivery_latency_ms``), ``auth``, ``user_id``
    and ``account_id``. A delivery without ``subscription_id`` or ``event_id`` sends nothing and logs one
    warning per process; a missing ``event_name`` is sent as ``unknown``.
    ``delivery_status`` comes from ``http_status`` (2xx ``acknowledged``, 410 and 413 ``rejected``,
    anything else ``gave_up``) unless the sender returns one; a sender that raises is ``gave_up`` and the
    error is re-raised. The wrapper keeps the sender's signature and result. Does nothing unless the
    server was wrapped with ``mcp_events=True``.

    Args:
        server: The server passed to :func:`wrap_mcp_server`.
        sender: Your webhook sender.

    Returns:
        The wrapped sender.
    """
    if inspect.iscoroutinefunction(sender):

        @functools.wraps(sender)
        async def deliver_async(delivery: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                result = await sender(delivery, *args, **kwargs)
            except BaseException:
                safe_call(_delivered, server, delivery, None)
                raise
            safe_call(_delivered, server, delivery, result)
            return result

        return deliver_async  # type: ignore[return-value]

    @functools.wraps(sender)
    def deliver(delivery: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            result = sender(delivery, *args, **kwargs)
        except BaseException:
            safe_call(_delivered, server, delivery, None)
            raise
        safe_call(_delivered, server, delivery, result)
        return result

    return deliver  # type: ignore[return-value]


def _delivered(server: Any, delivery: Any, result: Any) -> None:
    mw = _events_middleware(server, "wrap_mcp_event_sender")
    if mw is None:
        return
    ids = {key: _cap(_field(delivery, key)) for key in ("subscription_id", "event_id")}
    if None in ids.values():  # required: an `unknown` placeholder would merge unrelated deliveries
        if "delivery-ids" not in _events_warned:
            _events_warned.add("delivery-ids")
            logger.warning("rudderstack.ai: a delivery needs subscription_id and event_id; nothing sent")
        return
    ids["event_name"] = _cap(_field(delivery, "event_name")) or "unknown"
    identity = mw.identity_for(_field(delivery, "auth"))
    if _cap(_field(delivery, "user_id")):
        identity.set_id("user_id", _field(delivery, "user_id"))
    if _cap(_field(delivery, "account_id")):
        identity.set_id("account_id", _field(delivery, "account_id"))
    props: dict[str, Any] = {**ids, "server_name": mw.server_name}
    _put(props, "server_version", mw.server_version)
    status = _field(result, "http_status")
    status = status if isinstance(status, int) and not isinstance(status, bool) else None
    attempts = _field(result, "attempt_count")
    explicit = _field(result, "delivery_status")
    if explicit in ("acknowledged", "rejected", "gave_up"):
        props["delivery_status"] = explicit
    elif status is not None and 200 <= status < 300:
        props["delivery_status"] = "acknowledged"
    elif status in (410, 413):
        props["delivery_status"] = "rejected"  # not retried
    else:
        props["delivery_status"] = "gave_up"
    _put(props, "http_status", status)
    if isinstance(attempts, int) and not isinstance(attempts, bool) and attempts >= 1:
        props["attempt_count"] = attempts
    if props["delivery_status"] == "acknowledged":
        occurred_at = _field(delivery, "occurred_at")
        if isinstance(occurred_at, datetime):  # without occurred_at, no latency
            # A naive datetime is local time, as Python reads it.
            props["delivery_latency_ms"] = _ms(time.time() - occurred_at.timestamp())
        elif isinstance(occurred_at, int | float) and not isinstance(occurred_at, bool):
            props["delivery_latency_ms"] = _ms(time.time() - float(occurred_at))
    payload = _field(delivery, "payload")
    if isinstance(payload, str | bytes | bytearray):
        props["payload_size_bytes"] = len(payload.encode() if isinstance(payload, str) else payload)
    elif payload is not None:
        props["payload_size_bytes"] = len(
            json.dumps(payload, separators=(",", ":"), ensure_ascii=False, default=str).encode()
        )
    _put(props, "account_id", identity.account_id)
    mw._send("mcp_event_delivered", None, props, identity.user_id, identity.anonymous_id)


def wrap_mcp_server[S](
    server: S,
    *,
    analytics: AnalyticsClient | None = None,
    identify: Callable[..., Mapping[str, Any] | Awaitable[Mapping[str, Any] | None] | None] | None = None,
    resolve_client: Callable[[Any], ClientInfo | None] | None = None,
    client_info_fallback: Callable[[Any], ClientInfo | None] | None = None,
    classify_tool_error: Callable[[str, Mapping[str, Any]], str | None] | None = None,
    resolve_tool_name: Callable[[str, Mapping[str, Any]], str | None] | None = None,
    event_rules: Mapping[str, Any] | None = None,
    request_context: Mapping[str, Any] | bool | None = None,
    client_seen_window: timedelta = timedelta(hours=24),
    capture_content: bool | CaptureContent | None = None,
    capability_requests: bool | Sequence[str] | Mapping[str, Any] = False,
    feedback_requests: FeedbackRequestOptions | None = None,
    mcp_events: bool = False,
) -> S:
    """Track an ``mcp`` server's clients and calls as MCP spec events. Call once, before serving.

    On ``mcp`` 2.x, adds one middleware to ``server.middleware``; on ``mcp`` 1.x, runs the server's request
    handlers through the same middleware (handlers registered later included). Tools, resources and prompts
    stay untouched.

    Args:
        server: An ``mcp.server.mcpserver.MCPServer`` (the v2 successor of ``FastMCP``) or a low-level
            ``mcp.server.lowlevel.Server``; on ``mcp`` 1.x, a ``mcp.server.fastmcp.FastMCP`` or a 1.x
            low-level ``Server``. The line is detected from the object, not the installed version.
        analytics: Your RudderStack client; defaults to the one passed to ``configure(analytics=...)``.
        identify: ``(auth) -> {"user_id", "anonymous_id", "account_id", "oauth_client_id", "token_scopes",
            "auth_method", "country"}`` (any subset, sync or async), called once per request, where
            ``auth`` is the request's verified ``mcp.server.auth.provider.AccessToken`` or ``None``.
            Defaults: ``userId`` the token's subject, ``oauth_client_id`` its client ID, ``token_scopes``
            its scopes, ``auth_method`` ``oauth`` with a token, else ``none``. If ``identify`` raises,
            the request is sent anonymously. The request IP is never read.
            Hooks with an explicit second parameter named ``ctx`` without a default receive context:
            ``ctx.method`` and ``ctx.params``
            include the current tool's ``name`` and ``arguments``. Returned IDs apply only to this request.
        resolve_client: ``(ctx) -> {"name", "version"} | None``, called only when initialize params,
            per-request client metadata and session state supply no client info. Exceptions are swallowed.
            Receives the same context as a two-argument ``identify``. Wins over the remembered client.
        client_info_fallback: Same signature and context as ``resolve_client``, called only when
            every earlier source, including ``resolve_client`` and the remembered client, supplies
            no client name or version (a title alone is unknown). Exceptions are swallowed. Its result
            supplies client details to ``mcp_client_seen`` on eligible requests, just like ``resolve_client``.
            Without a result, HTTP requests fall back to the User-Agent: known clients by their own
            initialize name, anything else as ``other``; the raw header is never sent.
        classify_tool_error: ``(tool_name, result) -> error_type | None`` for ``isError: true`` results.
            Only spec MCP error categories are accepted. Otherwise numeric HTTP status in result metadata
            or structured content is used, then schema-invalid arguments, then ``api_error``.
        resolve_tool_name: ``(tool_name, arguments) -> real_tool_name | None``, called once per call of a
            registered tool with a copy of the call's arguments as sent, for servers whose tools run other
            tools. Must be synchronous. Sent as ``resolved_tool_name``.
        event_rules: Declared tool events, ``{"tools": {tool_name: rule}}`` as in
            ``configure(event_rules=...)``. ``properties(args, result)`` and ``when(args, result)`` get
            the tool's arguments (without injected ``request_context``) and its structured content, else
            its single text block parsed as JSON (``None`` after a protocol error). Defaults to the
            configured rules.
            Names starting with ``ai_`` or ``mcp_`` are reserved.
        request_context: Off by default (``None`` or ``False``). ``True`` or an options mapping (including
            ``{}``) enables the optional ``request_context`` argument added to each tool's input schema
            and stripped before the tool runs: ``{"intents": [...], "user_sentiment": True}``. ``intent``
            is offered only with ``intents`` (plus ``other``); ``call_reason`` only with content capture.
            When off, schemas and arguments are unchanged. A high-level tool with its own
            ``request_context`` keeps it; a low-level tool keeps it only after a client ``tools/list``.
        client_seen_window: ``mcp_client_seen`` fires once per client name, OAuth client and user in
            this window. Like the call counters, kept in memory per server name, per process: servers
            wrapped under one name share it, so give each distinct server a unique name. Each replica
            reports its own ``mcp_client_seen``. ``timedelta(0)`` sends it for every eligible request.
            Also the TTL for client name/version remembered from initialize by OAuth client ID and
            user ID (else anonymous ID); zero disables remembering. Expiry is fixed at initialize
            time with the window then in force; reads and rewraps do not change it. The latest
            successful initialize wins by initialize order, before async identify resolves.
        capture_content: Send agent-written text and failure text, masked and capped: ``call_reason``,
            ``capability_detail`` and ``error_message`` at 200 characters,
            ``feedback_text`` at 2,000 characters.
            ``error_message`` comes only from the final JSON-RPC response sent to the client, so it is
            left out for in-process 2026-07-28 clients, which get no JSON-RPC response.
            Defaults to ``configure(capture_content=...)``. Per kind with ``{"call_reason",
            "feedback_text", "error_message"}``; unset keys follow ``configure()``.
        capability_requests: Deprecated; use ``feedback_requests`` (FeedbackRequests).
            Inject a ``request_capability`` tool (arguments ``capability`` and ``detail``)
            that records unmet demand as ``mcp_capability_requested``: ``{"capabilities": [...]}``, the
            list itself, or ``True``; ``other`` is always added.
        feedback_requests: Inject ``submit_feedback`` to record ``mcp_feedback_submitted``.
            ``{"capabilities": [...]}`` or ``{}`` enables it; ``None`` leaves it off.
            Cannot be enabled with ``capability_requests``. With content capture, requires
            ``feedback`` text, masked and capped at 2000 characters.
        mcp_events: Experimental: enable :func:`track_mcp_event_subscription` and
            :func:`wrap_mcp_event_sender` for servers that offer MCP Events.

    Returns:
        ``server``. Wrapping it again replaces the options and keeps the in-memory state of its name.

    Raises:
        TypeError: ``server`` is not an ``mcp`` server, or an option has the wrong type.
        ValueError: An option is invalid, e.g. a tool rule's event name starts with ``mcp_``.
    """
    middleware_list = getattr(server, "middleware", None)
    from . import _mcp_v1

    lowlevel = None if isinstance(middleware_list, list) else _mcp_v1.lowlevel_of(server)
    if not isinstance(middleware_list, list) and lowlevel is None:
        raise TypeError(
            "wrap_mcp_server takes an mcp MCPServer, a FastMCP (mcp 1.x) "
            "or a low-level mcp.server.lowlevel.Server"
        )
    if not isinstance(client_seen_window, timedelta):
        raise TypeError("client_seen_window must be a timedelta")
    if client_seen_window < timedelta(0):
        raise ValueError("client_seen_window must not be negative")
    for name, callback in (
        ("identify", identify),
        ("resolve_client", resolve_client),
        ("client_info_fallback", client_info_fallback),
        ("classify_tool_error", classify_tool_error),
        ("resolve_tool_name", resolve_tool_name),
    ):
        if callback is not None and not callable(callback):
            raise TypeError(f"{name} must be callable")
    rules = _tool_rules(event_rules) if event_rules is not None else None
    capabilities = _capability_options(capability_requests)
    feedback_capabilities = _feedback_options(feedback_requests)
    if capabilities is not None and feedback_capabilities is not None:
        raise ValueError(
            "capability_requests and feedback_requests cannot both be enabled; use feedback_requests"
        )
    options: dict[str, Any] = {
        "analytics": analytics,
        "identify": identify,
        "resolve_client": resolve_client,
        "client_info_fallback": client_info_fallback,
        "classify_tool_error": classify_tool_error,
        "resolve_tool_name": resolve_tool_name,
        "event_rules": rules,
        "use_global_rules": event_rules is None,
        "request_context": _request_context_options(request_context),
        "client_seen_window": client_seen_window,
        "capture_content": capture_content_of(capture_content),
        "capabilities": capabilities,
        "feedback_capabilities": feedback_capabilities,
        "mcp_events": bool(mcp_events),
    }
    try:
        _install_response_transports()
    except Exception as exc:
        report("internal", "mcp.response_transports", exc)
    if lowlevel is not None:
        _mcp_v1.install(server, lowlevel, options)
        note_client(analytics)
        return server
    from . import _mcp_v2

    _mcp_v2.install()
    middleware = _Middleware(server, **options)
    note_client(analytics)
    middleware_list = cast(list[Any], middleware_list)
    for index, existing in enumerate(middleware_list):
        if isinstance(existing, _Middleware):
            middleware_list[index] = middleware
            return server
    middleware_list.append(middleware)  # innermost: sees each request's plain params and its handler's result
    return server


def _installed(server: Any) -> _Middleware | None:
    """The middleware :func:`wrap_mcp_server` installed on ``server``, if any."""
    for middleware in getattr(server, "middleware", None) or []:
        if isinstance(middleware, _Middleware):
            return middleware
    from . import _mcp_v1

    return _mcp_v1.installed(server)
