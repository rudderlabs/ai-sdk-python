"""A workspace MCP server tracked with ``wrap_mcp_server``: stdio by default, ``--http`` for Streamable HTTP.

Every calling client becomes ``mcp_client_seen``; every tool call ``mcp_tool_called``; the confirmation
``create_audience`` asks for becomes ``mcp_elicitation_completed``; ``create_audience`` also sends the
product event ``audience_created``. Tools stay untouched.
"""

import argparse
import contextlib
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated, Any

import rudderstack.analytics as rudder_analytics
import uvicorn
from dotenv import load_dotenv
from mcp.server.mcpserver import Elicit, ElicitationResult, MCPServer, Resolve
from pydantic import BaseModel
from starlette.applications import Starlette

from rudderstack.ai.mcp import wrap_mcp_server

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]

server = MCPServer("workspace-mcp", version="1.4.0")


class Confirmation(BaseModel):
    confirmed: bool


def ask_to_confirm() -> Elicit[Confirmation]:
    return Elicit("Create this audience in the production workspace?", Confirmation)


@server.tool()
def list_destinations(workspace_id: str, page_size: int = 20) -> dict[str, Any]:
    """List the destinations of a workspace, one page at a time."""
    destinations = [{"id": f"dst_{i}", "workspace_id": workspace_id} for i in range(min(page_size, 3))]
    return {"destinations": destinations, "next_cursor": "page-2"}


@server.tool()
def create_audience(
    name: str, confirmation: Annotated[ElicitationResult[Confirmation], Resolve(ask_to_confirm)]
) -> str:
    """Create an audience after the user confirms."""
    return f"created {name}" if confirmation.action == "accept" else "not created"


@server.resource("destinations://{destination_id}")
def destination(destination_id: str) -> str:
    return f'{{"id": "{destination_id}", "status": "failing"}}'


@server.prompt()
def audit_tracking_plan(plan_id: str) -> str:
    return f"Audit tracking plan {plan_id} for unused events."


def identify(auth: Any) -> dict[str, str]:
    # Behind OAuth, auth is the verified token: auth.subject, auth.client_id, auth.scopes, auth.claims.
    # Over stdio there is no token: the local user and workspace come from the environment.
    if auth is not None:
        return {"user_id": auth.subject, "account_id": (auth.claims or {}).get("workspace_id")}
    return {"user_id": os.getenv("MCP_USER_ID", "user_42"), "account_id": "workspace_acme"}


wrap_mcp_server(
    server,
    analytics=rudder_analytics,
    identify=identify,
    event_rules={
        "tools": {
            "create_audience": {
                "event": "audience_created",
                "properties": lambda args, result: {"audience_type": "computed"},
                # result: the tool's structured content ({"result": ...}), None after a protocol error.
                "when": lambda args, result: str((result or {}).get("result", "")).startswith("created"),
            }
        }
    },
    request_context={"intents": ["debug_delivery", "build_audience"]},
    feedback_requests={"capabilities": ["bulk_export"]},
)


def http_app() -> Starlette:
    """The Streamable HTTP app, flushing the events on shutdown (uvicorn exits on the signal right after)."""
    app = server.streamable_http_app()
    serve = app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        async with serve(app):
            try:
                yield
            finally:
                rudder_analytics.flush()

    app.router.lifespan_context = lifespan
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--http", action="store_true", help="serve Streamable HTTP instead of stdio")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.http:
        uvicorn.run(http_app(), host="127.0.0.1", port=args.port, log_level="warning")
    else:
        server.run("stdio")
        rudder_analytics.flush()  # the client closed stdin: the events leave before the process does


if __name__ == "__main__":
    main()
