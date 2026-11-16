"""Migration check for apps that move their own AI events to rudderstack-ai.

Needs the ``check`` extra (``pip install 'rudderstack-ai[check]'``); production code never imports it::

    python -m rudderstack.ai.check events.jsonl --expect-legacy chatTurnCompleted --expect-joins
    python -m rudderstack.ai.check what-changes before.jsonl after.jsonl

``check`` validates a JSONL capture (written by :class:`rudderstack.ai.testing.Recorder`) against the AI
events spec this package emits and the browser-event schema, and checks legacy events, the AI events switch,
client/server joins and app-caught failures. Exit code 0: pass, 1: a check failed, 2: bad usage or an
unreadable file. ``what-changes`` prints a redacted before/after diff of two captures for a PR description.
The Node.js (``npx @rudderstack/ai check``) and Go (``aicheck``) checkers print the same lines.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any, NoReturn, TextIO

from .._capture import capture_content_of
from ._capture import EXTRA_HINT, CaptureError, load
from ._events import Options, check
from ._what_changes import what_changes

__all__ = ["main"]

USAGE = """\
usage: python -m rudderstack.ai.check <events.jsonl> [flags]
       python -m rudderstack.ai.check what-changes <before.jsonl> <after.jsonl>

check flags (repeat the list flags once per value):
  --spec <file>                 AI events spec schema (default: the one this SDK emits)
  --client-schema <file>        browser AI events schema (default: the one shipped with this SDK)
  --capture-content             the plan sets capture_content: true
  --capture-policy <json>       the plan's capture_content object, snake_case keys
                                ({"default": false, "call_reason": true}); over --capture-content
  --expect-legacy <event>       legacy event that must still be sent
  --absent <event>              legacy event that must not appear (its switch is off)
  --no-ai-events                captured with the AI events switch off: no AI event may appear
  --feature <value>             allowed feature values
  --surface <value>             allowed surface values
  --user-id <id>                userId expected on user-triggered server prompts and answers, and on server
                                feedback that carries one
  --mcp-user-id <id>            userId every MCP event carries: the authenticated subject
  --mcp-anonymous               the MCP server runs without auth: MCP events carry no userId and
                                anonymousId ai_system (not with --mcp-user-id)
  --expect-session              user-triggered server prompts and answers carry context.sessionId
  --expect-joins                the browser was driven with the server's IDs: every client/server gap fails
  --client-surface <[feature:]surface>
                                a surface (of one feature, or all) with a browser client: only its turns
                                need client copies
  --client-opt-out <copy>       client_prompt, client_response, client_feedback or server_feedback:
                                a copy the plan opts out of (fails if sent)
  --feedback-endpoint <[[feature:]surface:]type>
                                action_type with a planned endpoint: its browser copy needs a server one on
                                the turns of that feature and surface (all, when left out)
  --failed-interaction <id>     interaction the app failed and caught: its answer must report the failure
  --mcp-server <name>           allowed MCP server_name values
  --mcp-intent <[server:]intent>
                                allowed request_context intents (other is implied); without a server name
                                allowed on every server

exit code: 0 pass, 1 a check failed, 2 bad usage or an unreadable file
"""


OPT_OUTS = ["client_prompt", "client_response", "client_feedback", "server_feedback"]


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise _UsageError(message)


class _UsageError(Exception):
    pass


def _capture_policy(value: str) -> Any:
    """``--capture-policy`` JSON (snake_case keys, as in the AI events plan) as a capture policy."""
    try:
        return capture_content_of(json.loads(value))
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError(str(exc) or "invalid JSON") from exc


def _check_parser() -> argparse.ArgumentParser:
    p = _Parser(add_help=False, allow_abbrev=False)
    p.add_argument("events")
    p.add_argument("--spec")
    p.add_argument("--client-schema")
    for flag in ("--capture-content", "--no-ai-events", "--expect-session", "--expect-joins"):
        p.add_argument(flag, action="store_true")
    for flag in ("--expect-legacy", "--absent", "--feature", "--surface", "--failed-interaction"):
        p.add_argument(flag, action="append", default=[])
    p.add_argument("--client-surface", action="append", default=[])
    p.add_argument("--mcp-server", action="append", default=[])
    p.add_argument("--mcp-intent", action="append", default=[])
    p.add_argument("--client-opt-out", action="append", default=[], choices=OPT_OUTS)
    p.add_argument("--feedback-endpoint", action="append", default=[])
    p.add_argument("--user-id")
    p.add_argument("--capture-policy", type=_capture_policy)
    mcp_identity = p.add_mutually_exclusive_group()
    mcp_identity.add_argument("--mcp-user-id")
    mcp_identity.add_argument("--mcp-anonymous", action="store_true")
    return p


def run(argv: Sequence[str], out: TextIO, err: TextIO) -> int:
    """Run the checker with command-line arguments (without the program name); returns the exit code."""
    args = list(argv)
    if any(a in ("-h", "--help") for a in args):
        out.write(USAGE)
        return 0
    try:
        if args[:1] == ["what-changes"]:
            p = _Parser(add_help=False, allow_abbrev=False)
            p.add_argument("before")
            p.add_argument("after")
            paths = p.parse_args(args[1:])
            return what_changes(load(paths.before), load(paths.after), out)
        ns = _check_parser().parse_args(args)
        events = load(ns.events)
        try:  # jsonschema only here: what-changes and the package import work without the extra
            from ._schema import CLIENT_FILE, SPEC_FILE, Schemas, bundled, load_schema
        except ImportError as exc:  # pragma: no cover - covered in a subprocess without the extra
            raise CaptureError(EXTRA_HINT) from exc
        spec_path, client_path = ns.spec or bundled(SPEC_FILE), ns.client_schema or bundled(CLIENT_FILE)
        spec, client = load_schema(spec_path), load_schema(client_path)
        fields = {k: v for k, v in vars(ns).items() if k not in ("events", "spec", "client_schema")}
        schemas = Schemas(spec, client, {spec["$id"]: spec_path, client["$id"]: client_path})
        return check(events, schemas, Options(**fields), out)
    except _UsageError as exc:
        err.write(f"error: {exc}\n{USAGE}")
        return 2
    except CaptureError as exc:
        err.write(f"error: {exc}\n")
        return 2


def main() -> NoReturn:
    """Entry point of ``python -m rudderstack.ai.check``."""
    sys.exit(run(sys.argv[1:], sys.stdout, sys.stderr))
