"""A ``FastMCP`` server (``mcp`` 1.x) tracked with ``wrap_mcp_server``: stdio by default, ``--http``.

The same tracking as on ``mcp`` 2.x: ``mcp_client_seen`` per client, ``mcp_tool_called`` per call, the
confirmation ``create_audience`` asks for as ``mcp_elicitation_completed``, the product event
``audience_created``, ``mcp_resource_read``, ``mcp_prompt_used`` and ``mcp_capability_requested``.
"""

import argparse
import contextlib
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import rudderstack.analytics as rudder_analytics
import uvicorn
from dotenv import load_dotenv
from mcp.server.fastmcp import Context, FastMCP
from pydantic import BaseModel
from starlette.applications import Starlette

from rudderstack.ai.mcp import wrap_mcp_server

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]

server = FastMCP("models-mcp")


class Confirmation(BaseModel):
    confirmed: bool


@server.tool()
def list_models(project_id: str) -> dict[str, Any]:
    """List the models of a project, one page at a time."""
    models = [{"id": f"model_{i}", "project_id": project_id} for i in range(3)]
    return {"models": models, "next_cursor": "page-2"}


@server.tool()
async def create_audience(name: str, ctx: Context) -> str:  # type: ignore[type-arg]
    """Create an audience after the user confirms."""
    answer = await ctx.elicit("Create this audience in the production workspace?", Confirmation)
    return f"created {name}" if answer.action == "accept" else "not created"


@server.resource("models://{model_id}")
def model(model_id: str) -> str:
    return f'{{"id": "{model_id}", "status": "stale"}}'


@server.prompt()
def explain_model(model_id: str) -> str:
    return f"Explain what model {model_id} computes."


def identify(auth: Any) -> dict[str, str]:
    # Behind OAuth, auth is the verified token; over stdio there is none: the local user from the environment.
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
                "when": lambda args, result: str((result or {}).get("result", "")).startswith("created"),
            }
        }
    },
    request_context={"intents": ["debug_model", "build_audience"]},
    feedback_requests={"capabilities": ["bulk_export"]},
)


def http_app() -> Starlette:
    """The Streamable HTTP app, flushing the events on shutdown."""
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
