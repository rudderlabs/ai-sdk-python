"""A low-level ``mcp.server.lowlevel.Server`` tracked with ``wrap_mcp_server``: stdio by default, ``--http``.

The handlers see raw requests; the tracking is the same as for ``MCPServer``: ``mcp_client_seen`` per
client, ``mcp_tool_called`` per call (a protocol error included), ``mcp_resource_read``, ``mcp_prompt_used``.
"""

import argparse
import contextlib
import json
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import anyio
import mcp_types as types
import rudderstack.analytics as rudder_analytics
import uvicorn
from dotenv import load_dotenv
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.shared.exceptions import MCPError
from starlette.applications import Starlette

from rudderstack.ai.mcp import wrap_mcp_server

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]

DESTINATION = {
    "type": "object",
    "properties": {"destination_id": {"type": "string"}},
    "required": ["destination_id"],
}
TOOLS = [
    types.Tool(
        name="get_delivery_status", description="Delivery status of a destination.", input_schema=DESTINATION
    ),
    types.Tool(
        name="replay_failed_events",
        description="Replay a destination's failed events.",
        input_schema=DESTINATION,
    ),
]


async def list_tools(ctx: Any, params: Any) -> types.ListToolsResult:
    return types.ListToolsResult(tools=TOOLS)


async def call_tool(ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
    destination_id = (params.arguments or {}).get("destination_id")
    if params.name == "replay_failed_events":
        # A protocol error: the call is still tracked, as tool_status "error".
        raise MCPError(code=types.INVALID_PARAMS, message=f"{destination_id} has no failed events")
    status = {"destination_id": destination_id, "status": "failing", "failed_events": 12}
    return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(status))])


async def list_templates(ctx: Any, params: Any) -> types.ListResourceTemplatesResult:
    template = types.ResourceTemplate(uri_template="deliveries://{destination_id}", name="delivery_log")
    return types.ListResourceTemplatesResult(resource_templates=[template])


async def read_resource(ctx: Any, params: types.ReadResourceRequestParams) -> types.ReadResourceResult:
    return types.ReadResourceResult(
        contents=[types.TextResourceContents(uri=params.uri, text="401 Unauthorized")]
    )


async def list_prompts(ctx: Any, params: Any) -> types.ListPromptsResult:
    return types.ListPromptsResult(prompts=[types.Prompt(name="triage_failure")])


async def get_prompt(ctx: Any, params: types.GetPromptRequestParams) -> types.GetPromptResult:
    text = f"Triage the failing destination {(params.arguments or {}).get('destination_id')}."
    message = types.PromptMessage(role="user", content=types.TextContent(type="text", text=text))
    return types.GetPromptResult(messages=[message])


server = Server(
    "delivery-mcp",
    version="0.3.0",
    on_list_tools=list_tools,
    on_call_tool=call_tool,
    on_list_resource_templates=list_templates,
    on_read_resource=read_resource,
    on_list_prompts=list_prompts,
    on_get_prompt=get_prompt,
)


def identify(auth: Any) -> dict[str, str]:
    # Over stdio there is no token: the local user and workspace come from the environment.
    if auth is not None:
        return {"user_id": auth.subject, "account_id": (auth.claims or {}).get("workspace_id")}
    return {"user_id": os.getenv("MCP_USER_ID", "user_42"), "account_id": "workspace_acme"}


wrap_mcp_server(
    server,
    analytics=rudder_analytics,
    identify=identify,
    request_context={"intents": ["debug_delivery"]},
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


async def serve_stdio() -> None:
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--http", action="store_true", help="serve Streamable HTTP instead of stdio")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.http:
        uvicorn.run(http_app(), host="127.0.0.1", port=args.port, log_level="warning")
    else:
        anyio.run(serve_stdio)
        rudder_analytics.flush()  # the client closed stdin: the events leave before the process does


if __name__ == "__main__":
    main()
