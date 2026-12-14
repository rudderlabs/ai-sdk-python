"""The ``check`` command: validate a capture of AI events, legacy events and their joins.

Server events without ``context.wrapperLibrary`` were not sent by an AI SDK: they count as legacy events.
Every output line and exit code is shared with the Node.js and Go checkers through
``spec/fixtures/migration-check-v0.1.json``.
"""

import collections
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TextIO

from .._capture import captures_field, resolve_capture
from .._core import SPEC_VERSION
from ._capture import obj, tracks

if TYPE_CHECKING:
    from ._schema import Schemas

SDK_NAMES = (
    "@rudderstack/ai",
    "ai-sdk-dotnet",
    "ai-sdk-go",
    "rudderstack-ai",
)  # context.wrapperLibrary.name: Node.js, .NET, Go, Python
SPEC_EVENTS = {
    "ai_user_prompt_created",
    "ai_response_received",
    "ai_task_started",
    "ai_user_action",
    "ai_interaction_classified",
    "ai_interaction_scored",
    "ai_llm_response_received",
    "ai_limit_reached",
}
CLIENT_COPIES = {"ai_user_prompt_created", "ai_response_received", "ai_user_action"}
FAILURE_STATUSES = ("cancelled", "error", "incomplete", "timeout")  # what an app-caught failure may report
CLIENT_ONLY = {
    "ai_assistant_opened",
    "ai_assistant_closed",
    "ai_conversation_started",
    "ai_conversation_switched",
    "ai_conversation_renamed",
    "ai_conversation_deleted",
    "ai_conversation_pinned",
    "ai_conversation_shared",
    "ai_agent_selected",
    "ai_suggestion_shown",
    "ai_feedback_requested",
}
# feedback about a whole conversation or feature: its interaction_id is minted for it, no answer has it
SCOPED_FEEDBACK = ("conversation", "feature")
MCP_EVENTS = {
    "mcp_client_seen",
    "mcp_tool_called",
    "mcp_elicitation_completed",
    "mcp_capability_requested",
    "mcp_feedback_submitted",
    "mcp_resource_read",
    "mcp_prompt_used",
    "mcp_event_subscription_changed",
    "mcp_event_delivered",
}
# a standalone score carries a feature only when given; ai_otel_span (tracing) carries none by default
OPTIONAL_FEATURE = {"ai_interaction_scored", "ai_otel_span", "ai_limit_reached"}
REQUEST_CONTEXT_FIELDS = {
    "intent",
    "user_sentiment",
    "call_reason",
}  # what the SDK reads from request_context
KNOWN_EVENTS = (
    SPEC_EVENTS | MCP_EVENTS | CLIENT_ONLY | {"ai_otel_span"}
)  # ai_otel_span: rudderstack.ai.tracing
ANSWER_BOUND = (
    "ai_user_action",
    "ai_interaction_scored",
    "ai_interaction_classified",
    "ai_llm_response_received",
)
TRACING = ("tracing", "tracing/vercel-ai-sdk")  # integrations of span events, which carry no specVersion
TURN_EVENTS = {"ai_user_prompt_created", "ai_response_received"}  # the surface of a turn comes from these
# intent_summary is not here: the classifier's own option sends it unless the policy turns it off
CONTENT = {
    "prompt_text",
    "response_text",
    "explanation",
    "call_reason",
    "capability_detail",
    "error_message",
    "feedback_text",
    # Per-call content (llm_calls); input_truncated is a boolean marker and is not checked.
    "input_messages",
    "output_text",
    "output_tool_calls",
}
RAW_MCP = {
    "arguments",
    "args",
    "params",
    "result",
    "results",
    "content",
    "structuredContent",
    "uri",
    "request",
}
RUN_FIELDS = (
    "task_name",
    "trigger_source",
    "trigger_event_id",
    "conversation_id",
    "account_id",
    "on_behalf_of",
    "parent_interaction_id",
    "llm_call_count",
    "total_tokens",
)
MCP_CALL_FIELDS = (
    "server_name",
    "client_name",
    "protocol_version",
    "tool_name",
    "tool_status",
    "error_type",
    "intent",
    "user_sentiment",
)


@dataclass
class Options:
    """The ``check`` flags."""

    capture_content: bool = False
    capture_policy: Any = None
    """The plan's capture_content object, resolved below ``capture_content``."""
    expect_legacy: list[str] = field(default_factory=list)
    no_ai_events: bool = False
    absent: list[str] = field(default_factory=list)
    feature: list[str] = field(default_factory=list)
    surface: list[str] = field(default_factory=list)
    user_id: str | None = None
    mcp_user_id: str | None = None
    mcp_anonymous: bool = False
    expect_session: bool = False
    expect_joins: bool = False
    client_surface: list[str] = field(default_factory=list)
    client_opt_out: list[str] = field(default_factory=list)
    feedback_endpoint: list[str] = field(default_factory=list)
    failed_interaction: list[str] = field(default_factory=list)
    mcp_server: list[str] = field(default_factory=list)
    mcp_intent: list[str] = field(default_factory=list)


def _text(value: Any) -> str:
    return value if isinstance(value, str) else repr(value)


def _key(value: Any) -> str | None:
    """An interaction or conversation ID only when it is a non-empty string."""
    return value if isinstance(value, str) and value else None


def is_client_event(
    message: dict[str, Any], expect_legacy: list[str] | None = None, client_names: set[str] | None = None
) -> bool:
    """Recognize browser names and joined customer tools without merging legacy traffic."""
    name, props = message["event"], obj(message.get("properties"))
    wrapper = obj(obj(message.get("context")).get("wrapperLibrary"))
    tool = not name.startswith(("ai_", "mcp_")) and bool({"tool_name", "tool_status"} & props.keys())
    joined = {"conversation_id", "interaction_id"} <= props.keys()
    return props.get("source") == "client" and (
        name in CLIENT_COPIES | CLIENT_ONLY | {"ai_limit_reached"} | (client_names or set())
        or (tool and (joined or (not wrapper and name not in (expect_legacy or []))))
    )


def check(messages: list[dict[str, Any]], schemas: "Schemas", opts: Options, out: TextIO) -> int:
    """Print the report for ``messages``; returns 1 when a check fails, else 0."""
    spec, client = schemas.spec, schemas.client
    problems: list[str] = []
    mcp_intents: dict[str | None, set[str]] = collections.defaultdict(
        set
    )  # server (None: every one) -> intents
    for entry in opts.mcp_intent:
        server_name, _, intent_name = entry.rpartition(":")
        mcp_intents[server_name or None].add(intent_name)
    notes: list[str] = []
    events = tracks(messages)
    by_interaction: dict[str, collections.Counter[tuple[str, str]]] = collections.defaultdict(
        collections.Counter
    )
    conversations: dict[str, set[str]] = collections.defaultdict(set)
    names: collections.Counter[str] = collections.Counter()
    legacy: collections.Counter[str] = collections.Counter()
    clients_seen: collections.Counter[str] = collections.Counter()
    answers: dict[str, dict[str, Any]] = {}
    declared: collections.Counter[str] = collections.Counter()  # non-MCP declared tool events per interaction
    actions: dict[str, dict[str, collections.Counter[str]]] = collections.defaultdict(
        lambda: {"server": collections.Counter(), "client": collections.Counter()}
    )
    surfaces: dict[str, Any] = {}
    client_surfaces: dict[str, Any] = {}
    features: dict[str, Any] = {}  # a turn's feature, like its surface
    scopes: dict[str, dict[str, set[str]]] = collections.defaultdict(
        lambda: {"feature": set(), "surface": set()}
    )
    client_features: dict[str, Any] = {}
    runs: list[dict[str, Any]] = []
    tool_calls: list[dict[str, Any]] = []

    # Client schema names and declared tools count as browser AI traffic.
    browser_events = 0
    for i, m in enumerate(events):
        name, props = m["event"], obj(m.get("properties"))
        user = m.get("userId") or m.get("user_id")
        anon = m.get("anonymousId") or m.get("anonymous_id")
        context = obj(m.get("context"))
        w = obj(context.get("wrapperLibrary"))
        is_client = is_client_event(
            m, opts.expect_legacy, {d for d in client["$defs"] if d.startswith("ai_")}
        )
        if is_client:
            browser_events += 1
        where = f"#{i} {name}"
        # Provenance: only an AI SDK's wrapperLibrary marks an AI send; another adapter's tag is legacy,
        # unless the event uses an AI name not listed in --expect-legacy (then it fails the SDK-name check).
        ai_name = name in SPEC_EVENTS | MCP_EVENTS | CLIENT_ONLY
        foreign = w and w.get("name") not in SDK_NAMES and (not ai_name or name in opts.expect_legacy)
        if (not w or foreign) and not is_client:  # not sent through the AI SDK: legacy or other analytics
            legacy[name] += 1
            if (
                name in CLIENT_ONLY and name not in opts.expect_legacy
            ):  # browser-only: a missing source is the bug
                problems.append(
                    f"{where}: client-only event without source: client "
                    f"(pass --expect-legacy {name} if it is a legacy event)"
                )
            elif name in SPEC_EVENTS | MCP_EVENTS and name not in opts.expect_legacy:
                problems.append(
                    f"{where}: no context.wrapperLibrary (not sent by the AI SDK; "
                    f"pass --expect-legacy {name} if it is a legacy event)"
                )
            continue
        names[name] += 1
        is_mcp = name in MCP_EVENTS or (not is_client and w.get("integration") == "mcp")
        # a raw tracing span may carry a custom eventName; past the legacy branch, any other event with a
        # customer name was sent by an AI SDK as a declared tool event
        is_span = name == "ai_otel_span" or (
            not is_client and w.get("integration") in TRACING and name not in KNOWN_EVENTS
        )
        is_declared = not name.startswith(("ai_", "mcp_")) and not is_span
        if not user and not anon:  # the browser SDK sends anonymousId on every event
            problems.append(f"{where}: no userId or anonymousId")
        if not is_declared and not is_span and not is_client and name not in KNOWN_EVENTS:
            problems.append(f"{where}: not an AI events spec name (misspelled?)")
        if name in CLIENT_ONLY and not is_client:
            problems.append(f"{where}: client-only event without source: client")
        if is_client:  # client_names: the client schema's ai_* $defs (helper defs are not events)
            client_definition = (
                name if name.startswith("ai_") and name in client["$defs"] else "declared_tool_event"
            )
            problems += [
                f"{where} (client schema): {e}" for e in schemas.errors(client, client_definition, props)
            ]
        definition = ("mcp_declared_tool_event" if is_mcp else "declared_tool_event") if is_declared else name
        if name in SPEC_EVENTS | MCP_EVENTS or is_declared:  # client copies: spec and client schema
            if props.get("source") == "client" and name not in CLIENT_COPIES and not is_client:
                problems.append(f"{where}: source: client on an event the browser never sends")
            problems += [f"{where} (spec): {e}" for e in schemas.errors(spec, definition, props)]
        # wrapper metadata on every SDK event; tracing spans (ai_otel_span) carry no specVersion
        if (
            not is_client
            and w.get("integration") not in TRACING
            and w.get("specVersion") not in ("0.3.0", SPEC_VERSION)
        ):
            problems.append(f"{where}: context.wrapperLibrary.specVersion is {w.get('specVersion')!r}")
        if not is_client and w.get("name") not in SDK_NAMES:
            problems.append(
                f"{where}: context.wrapperLibrary.name is {w.get('name')!r}, not one of {list(SDK_NAMES)}"
            )
        # trackAction takes no feature, so server ai_user_action has none; MCP events have none either;
        # OPTIONAL_FEATURE events are checked only when they carry one
        optional_feature = (name in OPTIONAL_FEATURE or is_span) and "feature" not in props
        if (
            opts.feature
            and not is_mcp
            and not optional_feature
            and (is_client or name != "ai_user_action")
            and props.get("feature") not in opts.feature
        ):
            problems.append(f"{where}: feature {props.get('feature')!r} not in {opts.feature}")
        system = name != "ai_feedback_requested" and props.get("trigger") == "system"
        optional_surface = (
            name == "ai_user_action" and not is_client and "surface" not in props
        )  # trackAction
        if (
            opts.surface
            and not system
            and not optional_surface
            and (is_client or name in CLIENT_COPIES)
            and props.get("surface") not in opts.surface
        ):
            problems.append(f"{where}: surface {props.get('surface')!r} not in {opts.surface}")
        capture = resolve_capture([opts.capture_content, opts.capture_policy])
        leaked = {k for k in CONTENT & props.keys() if not captures_field(capture, k)}
        if not capture.feedback_text and "feedback_text" in obj(props.get("action_details")):
            leaked.add("feedback_text")
        if capture.intent_summary is False and "intent_summary" in props:
            leaked.add("intent_summary")
        if not capture.fallback and name == "mcp_elicitation_completed" and "requested_fields" in props:
            leaked.add("requested_fields")
        if leaked:
            problems.append(f"{where}: content sent with capture off: {sorted(leaked)}")
        if system and user:
            problems.append(f"{where}: system-triggered event carries userId {user!r}")
        if not system and not is_client and name in {"ai_user_prompt_created", "ai_response_received"}:
            if opts.user_id and not user:  # an anonymousId fallback hides broken user wiring
                problems.append(f"{where}: no userId, expected {opts.user_id!r}")
            elif opts.user_id and user != opts.user_id:
                problems.append(f"{where}: userId {user!r}, expected {opts.user_id!r}")
            if opts.expect_session and not context.get("sessionId"):
                problems.append(f"{where}: no context.sessionId (cookies not read?)")
        # feedback endpoints pass the real user or none (never a placeholder): only a present one is compared
        if opts.user_id and not is_client and name == "ai_user_action" and user and user != opts.user_id:
            problems.append(f"{where}: userId {user!r}, expected {opts.user_id!r}")
        if system and name == "ai_response_received" and not is_client:
            if not props.get("task_name"):
                notes.append(
                    f"{where}: system answer without task_name (a call outside any interaction or task?)"
                )
            runs.append(props)
        if is_mcp:
            # declared tool events carry the properties their rule chose; only SDK-owned events are guarded
            leaked = RAW_MCP & props.keys() if name in MCP_EVENTS else set()
            if leaked:
                problems.append(f"{where}: raw MCP payload keys {sorted(leaked)}")
            if opts.mcp_user_id and not user:
                problems.append(f"{where}: no userId, expected {opts.mcp_user_id!r} (identify not wired?)")
            elif opts.mcp_user_id and user != opts.mcp_user_id:
                problems.append(f"{where}: userId {user!r}, expected {opts.mcp_user_id!r}")
            if opts.mcp_anonymous and user:
                problems.append(f"{where}: userId {user!r} on an unauthenticated MCP server (expected none)")
            elif opts.mcp_anonymous and anon != "ai_system":
                problems.append(f"{where}: anonymousId {anon!r}, expected 'ai_system'")
            if opts.mcp_server and props.get("server_name") not in opts.mcp_server:
                problems.append(f"{where}: server_name {props.get('server_name')!r} not in {opts.mcp_server}")
            argument_keys = props.get("argument_keys")
            if isinstance(argument_keys, list) and "request_context" in argument_keys:
                # With injection off, or a native request_context argument, the SDK reads nothing from it.
                if REQUEST_CONTEXT_FIELDS & props.keys():
                    problems.append(f"{where}: request_context reached the tool (argument_keys)")
                else:
                    notes.append(
                        f"{where}: request_context in argument_keys "
                        "(fine if tool declares it or request_context is off)"
                    )
            server = props.get("server_name")
            allowed = (
                mcp_intents[None] | (mcp_intents[server] if isinstance(server, str) else set()) | {"other"}
            )
            intent = props.get("intent")
            if opts.mcp_intent and "intent" in props and not (isinstance(intent, str) and intent in allowed):
                problems.append(f"{where}: intent {intent!r} not in {server!r}'s list")
            if name == "mcp_client_seen":
                seen = (
                    props.get("server_name"),
                    props.get("client_name"),
                    props.get("oauth_client_id"),
                    user,
                )
                clients_seen[repr(seen)] += 1
            if name == "mcp_tool_called":
                tool_calls.append(props)
            continue  # MCP interaction_id joins the calling answer; it is not an answer of its own
        iid = _key(props.get("interaction_id"))
        if iid:
            # a paused run resumes under the same interaction_id: count only final answers
            paused = name == "ai_response_received" and props.get("response_status") == "paused"
            scoped = (
                name == "ai_user_action"
                and props.get("action_type") in ("feedback_given", "feedback_retracted", "feedback_dismissed")
                and obj(props.get("action_details")).get("feedback_scope") in SCOPED_FEEDBACK
            )
            label = " (paused)" if paused else " (scoped)" if scoped else ""
            by_interaction[iid][(name + label, "client" if is_client else "server")] += 1
            conversation = _key(props.get("conversation_id"))
            if conversation:
                conversations[iid].add(conversation)
            for key in ("feature", "surface"):  # every copy of a turn lands in the same dashboard segment
                value = props.get(key)
                if isinstance(value, str) and value:
                    scopes[iid][key].add(value)
            if is_declared:
                declared[iid] += 1
            action = props.get("action_type")
            if name == "ai_user_action" and isinstance(action, str):
                actions[iid]["client" if is_client else "server"][action] += 1
            for key, server_values, client_values in (
                ("surface", surfaces, client_surfaces),
                ("feature", features, client_features),
            ):
                if not is_client and props.get(key) and name in TURN_EVENTS:  # not later feedback
                    server_values[iid] = props[key]
                if is_client and props.get(key):
                    client_values.setdefault(iid, props[key])
            if name == "ai_response_received" and not is_client and (not paused or iid not in answers):
                answers[iid] = props

    # Server rows are the counted ones; client copies (source: client) sit alongside them, one per side.
    has_client_copies = any(
        (c[("ai_response_received", "client")] + c[("ai_response_received (paused)", "client")])
        or c[("ai_user_prompt_created", "client")]
        for c in by_interaction.values()
    )

    # Infer server feedback by exact turn scope; planned scopes may use wildcards, others are browser-only.
    def turn_scope(iid: str) -> tuple[str | None, str | None]:
        feature = features.get(iid) or client_features.get(iid)
        surface = surfaces.get(iid) or client_surfaces.get(iid)
        return (feature if isinstance(feature, str) else None, surface if isinstance(surface, str) else None)

    Scope = tuple[str | None, str | None]
    planned: dict[Scope, set[str]] = collections.defaultdict(set)
    inferred: dict[Scope, set[str]] = collections.defaultdict(set)
    for endpoint in opts.feedback_endpoint:
        *parts, action_type = endpoint.split(":")
        scope = [None] * (2 - len(parts)) + parts[-2:]
        planned[(scope[0] or None, scope[1] or None)].add(action_type)  # a part left out matches every turn
    for iid, sides in actions.items():
        inferred[turn_scope(iid)] |= set(sides["server"])  # exact scope, unknown parts included

    def server_actions(iid: str) -> set[str]:
        feature, surface = turn_scope(iid)
        matching = (acts for (f, s), acts in planned.items() if f in (None, feature) and s in (None, surface))
        return inferred[(feature, surface)].union(*matching)

    # --client-surface [feature:]surface: the turns that have a browser client
    client_scopes = [(f or None, s) for f, _, s in (c.rpartition(":") for c in opts.client_surface)]
    run_ids = {_key(r.get("interaction_id")) for r in runs}
    gap = problems.append if opts.expect_joins else notes.append
    for iid, c in by_interaction.items():
        # one browser copy per answer the browser rendered: a paused one and the resumed final one
        shown = max(1, c[("ai_response_received", "server")] + c[("ai_response_received (paused)", "server")])
        for side, limit in (("server", 1), ("client", shown)):
            count = c[("ai_response_received", side)] + (
                c[("ai_response_received (paused)", side)] if side == "client" else 0
            )
            if count > limit:
                at_most = "at most " if limit > 1 else ""
                problems.append(
                    f"interaction {iid}: {count} {side} ai_response_received (expected {at_most}{limit})"
                )
            if c[("ai_user_prompt_created", side)] > 1:
                count = c[("ai_user_prompt_created", side)]
                problems.append(
                    f"interaction {iid}: {count} {side} ai_user_prompt_created (expected at most 1)"
                )
        if c[("ai_user_prompt_created", "server")] and not (
            c[("ai_response_received", "server")] or c[("ai_response_received (paused)", "server")]
        ):
            problems.append(f"interaction {iid}: server prompt without a server ai_response_received")
        # exempt only a known server-only surface; an ID with no server event (stale browser ID) stays checked
        server_only = (
            opts.client_surface
            and iid in surfaces
            and not any(s == surfaces[iid] and f in (None, features.get(iid)) for f, s in client_scopes)
        )
        if (has_client_copies or opts.expect_joins) and iid not in run_ids and not server_only:
            if c[("ai_user_prompt_created", "client")] and not c[("ai_user_prompt_created", "server")]:
                gap(
                    f"interaction {iid}: client prompt with no server prompt "
                    "(request never reached the SDK, or a different ID)"
                )
            if (
                c[("ai_user_prompt_created", "server")]
                and not c[("ai_user_prompt_created", "client")]
                and "client_prompt" not in opts.client_opt_out
            ):
                gap(
                    f"interaction {iid}: server prompt with no client copy "
                    "(browser copy not sent, or a different ID)"
                )
            if (
                (c[("ai_response_received", "server")] or c[("ai_response_received (paused)", "server")])
                and not (
                    c[("ai_response_received", "client")] + c[("ai_response_received (paused)", "client")]
                )
                and "client_response" not in opts.client_opt_out
            ):
                gap(
                    f"interaction {iid}: server answer with no client copy "
                    "(not shown, client left, or client event lost)"
                )
            if (
                c[("ai_response_received", "client")] + c[("ai_response_received (paused)", "client")]
            ) and not (
                c[("ai_response_received", "server")] or c[("ai_response_received (paused)", "server")]
            ):  # the browser sends a success copy for an approval pause
                gap(
                    f"interaction {iid}: client answer with no server answer "
                    "(request never reached the SDK, or a different ID)"
                )
            for action in sorted(server_actions(iid)):
                server, browser = actions[iid]["server"][action], actions[iid]["client"][action]
                if server and not browser and "client_feedback" not in opts.client_opt_out:
                    gap(
                        f"interaction {iid}: server ai_user_action {action} with no client copy "
                        "(browser handler not wired?)"
                    )
                elif browser and not server and "server_feedback" not in opts.client_opt_out:
                    gap(
                        f"interaction {iid}: client ai_user_action {action} with no server copy "
                        "(endpoint not wired, or a different ID)"
                    )
                elif server != browser and not {"client_feedback", "server_feedback"} & set(
                    opts.client_opt_out
                ):
                    gap(
                        f"interaction {iid}: {server} server and {browser} client ai_user_action {action} "
                        "(one copy per side per click: one lost or sent twice)"
                    )
        # An opted-out copy was dropped from the plan, so sending it is a regression, not a gap.
        if "client_prompt" in opts.client_opt_out and c[("ai_user_prompt_created", "client")]:
            problems.append(f"interaction {iid}: client prompt copy sent, but the plan opts it out")
        if "client_response" in opts.client_opt_out and (
            c[("ai_response_received", "client")] + c[("ai_response_received (paused)", "client")]
        ):
            problems.append(f"interaction {iid}: client answer copy sent, but the plan opts it out")
        if "client_feedback" in opts.client_opt_out and any(
            actions[iid]["client"][a] for a in server_actions(iid)
        ):
            problems.append(f"interaction {iid}: client feedback copy sent, but the plan opts it out")
        if "server_feedback" in opts.client_opt_out and actions[iid]["server"].total():
            problems.append(
                f"interaction {iid}: server ai_user_action sent, but the plan opts it out (server_feedback)"
            )
        responses = sum(
            c[(e, side)]
            for e in ("ai_response_received", "ai_response_received (paused)")
            for side in ("server", "client")
        )
        # events bound to an answer: without one, the final answer was lost or sent under another ID
        for event in ANSWER_BOUND:
            if (c[(event, "server")] or c[(event, "client")]) and not responses:
                gap(f"interaction {iid}: {event} for an answer not in this capture")
        if declared[iid] and not responses:
            tools = sorted(n for (n, _) in c if not n.startswith(("ai_", "mcp_")))
            gap(f"interaction {iid}: declared tool event {tools} for an answer not in this capture")
        for key in ("feature", "surface"):
            if len(scopes[iid][key]) > 1:
                problems.append(f"interaction {iid}: several {key} values {sorted(scopes[iid][key])}")
        if len(conversations[iid]) > 1:
            problems.append(f"interaction {iid}: several conversation_id values {sorted(conversations[iid])}")

    for iid in opts.failed_interaction:
        answer = answers.get(iid)
        if answer is None:
            problems.append(f"failed interaction {iid}: no server ai_response_received")
        elif answer.get("response_status") not in FAILURE_STATUSES:
            problems.append(
                f"failed interaction {iid}: response_status {answer.get('response_status')!r}, "
                f"expected one of {list(FAILURE_STATUSES)}"
            )
        elif not answer.get("error_type"):
            problems.append(f"failed interaction {iid}: no error_type (end it with a status and error type)")

    for r in runs:
        parent = r.get("parent_interaction_id")
        if parent and _key(parent) not in by_interaction:
            notes.append(
                f"task {_text(r.get('task_name'))}: parent_interaction_id {_text(parent)} not in this capture"
            )
        print("run:", {k: r.get(k) for k in RUN_FIELDS}, file=out)

    for key, count in clients_seen.items():
        if count > 1:
            notes.append(
                f"mcp_client_seen {key}: {count} times in one window (several processes, or a restart?)"
            )
    for t in tool_calls:
        joined = _key(t.get("interaction_id")) in answers  # the calling answer, not any event sharing the ID
        print("mcp call:", {k: t.get(k) for k in MCP_CALL_FIELDS}, "joined" if joined else "", file=out)
    if tool_calls:
        named = sum(1 for t in tool_calls if t.get("client_name"))
        print(f"mcp client_name: on {named} of {len(tool_calls)} tool calls", file=out)

    for name in opts.expect_legacy:
        if not legacy[name]:
            problems.append(f"legacy event {name} was not sent (it must keep sending during migration)")
    for name in opts.absent:  # legacy provenance only: an AI event may share the legacy event's name
        if legacy[name]:
            problems.append(f"legacy {name} sent {legacy[name]} times; its switch is off")
    # browser AI events carry no wrapperLibrary: trackAi must follow the switch too
    sdk_events = sum(
        1 for m in events if obj(obj(m.get("context")).get("wrapperLibrary")).get("name") in SDK_NAMES
    )
    if opts.no_ai_events and sdk_events:
        problems.append(f"{sdk_events} AI SDK events sent with the AI events switch off")
    if opts.no_ai_events and browser_events:
        problems.append(
            f"{browser_events} browser AI events sent with the AI events switch off (trackAi not gated on it)"
        )
    if (
        opts.expect_joins and not opts.no_ai_events and not answers
    ):  # browser events alone hide the server side
        problems.append("no server ai_response_received captured (--expect-joins needs the server side)")
    if not opts.no_ai_events and not sdk_events and not browser_events:  # a silent recorder must not pass
        problems.append("no AI events captured (recorder not wired, or the AI events switch is off)")

    sdks: collections.Counter[str] = collections.Counter(
        repr(obj(obj(m.get("context")).get("wrapperLibrary")).get("name"))
        for m in events
        if obj(m.get("properties")).get("source") != "client"
        and obj(obj(m.get("context")).get("wrapperLibrary"))
    )
    print("events:", dict(names), file=out)
    print("legacy or other events (no wrapperLibrary):", dict(legacy), file=out)
    print("sdks:", "{" + ", ".join(f"{k}: {v}" for k, v in sdks.items()) + "}", file=out)
    print("interactions:", len(by_interaction), file=out)
    for n in notes:
        print("note:", n, file=out)
    for pr in problems:
        print("FAIL:", pr, file=out)
    print("RESULT:", "FAIL" if problems else "PASS", file=out)
    return 1 if problems else 0
