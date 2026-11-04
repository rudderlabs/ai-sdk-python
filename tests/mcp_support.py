"""Real ``mcp`` servers for tests/test_mcp*.py: an ``MCPServer``, a low-level ``Server``, an HTTP host."""

from __future__ import annotations

import contextlib
import socket
import threading
import time
from collections.abc import Iterator
from typing import Annotated, Any

import anyio
import mcp_types as types
import uvicorn
from mcp.server.lowlevel import Server
from mcp.server.mcpserver import Elicit, ElicitationResult, MCPServer, Resolve
from mcp.shared.exceptions import MCPError
from pydantic import BaseModel

CLIENT_INFO = types.Implementation(name="claude-ai", title="Claude", version="0.9.2")
INTERACTION = "com.rudderstack/interaction_id"


class Confirm(BaseModel):
    ok: bool


def confirm_audience() -> Elicit[Confirm]:
    return Elicit("Create this audience?", Confirm)


def build_server(name: str = "workspace-mcp", *, version: str = "1.4.0") -> MCPServer:
    """Tools, a static and a templated resource and a prompt, as a customer server would have."""
    server = MCPServer(name, version=version)

    @server.tool()
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    @server.tool()
    def broken(reason: str) -> str:
        """Always fails."""
        raise ValueError(f"cannot do {reason}")

    @server.tool()
    def list_destinations(workspace_id: str) -> dict[str, Any]:
        """One page of destinations."""
        return {"items": [workspace_id], "next_cursor": "page-2"}

    @server.tool()
    def create_audience(answer: Annotated[ElicitationResult[Confirm], Resolve(confirm_audience)]) -> str:
        """Create an audience after the user confirms."""
        return answer.action

    @server.tool()
    async def slow(seconds: float) -> str:
        """Sleep."""
        await anyio.sleep(seconds)
        return "done"

    @server.tool()
    def own_context(request_context: str) -> str:
        """A tool with its own request_context argument."""
        return request_context

    @server.resource("config://app", name="app_config")
    def config() -> str:
        return "debug=false"

    @server.resource("destinations://{destination_id}")
    def destination(destination_id: str) -> str:
        return f"destination {destination_id}"

    @server.prompt()
    def audit_tracking_plan(plan: str) -> str:
        return f"Audit {plan}"

    return server


def build_lowlevel(seen: list[dict[str, Any]] | None = None) -> Server[Any]:
    """A low-level server: handlers see the raw arguments (``seen``); ``boom`` raises an MCP error."""
    tools = [
        types.Tool(
            name="echo",
            input_schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        ),
        types.Tool(name="boom", input_schema={"type": "object", "properties": {}}),
        types.Tool(name="ask", input_schema={"type": "object", "properties": {}}),
    ]

    async def list_tools(ctx: Any, params: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=tools)

    async def call_tool(ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        if seen is not None:
            seen.append(dict(params.arguments or {}))
        if params.name == "boom":
            raise MCPError(code=types.INVALID_PARAMS, message="no such thing")
        if params.name == "ask":
            answer = await ctx.session.elicit_form("Proceed?", {"type": "object", "properties": {}})
            return types.CallToolResult(content=[types.TextContent(type="text", text=answer.action)])
        text = (params.arguments or {}).get("text")
        if not isinstance(text, str):
            return types.CallToolResult(
                content=[types.TextContent(type="text", text="text is required")], is_error=True
            )
        return types.CallToolResult(
            content=[
                types.TextContent(type="text", text=text),
                types.ImageContent(type="image", data="aGk=", mime_type="image/png"),
            ]
        )

    async def list_resources(ctx: Any, params: Any) -> types.ListResourcesResult:
        return types.ListResourcesResult(resources=[types.Resource(uri="memo://pinned", name="pinned_memo")])

    async def list_templates(ctx: Any, params: Any) -> types.ListResourceTemplatesResult:
        return types.ListResourceTemplatesResult(
            resource_templates=[types.ResourceTemplate(uri_template="memo://notes/{note_id}", name="note")]
        )

    async def read_resource(ctx: Any, params: types.ReadResourceRequestParams) -> types.ReadResourceResult:
        if "missing" in params.uri:
            raise MCPError(code=types.INVALID_PARAMS, message="not found")
        return types.ReadResourceResult(
            contents=[types.TextResourceContents(uri=params.uri, text="note body")]
        )

    async def list_prompts(ctx: Any, params: Any) -> types.ListPromptsResult:
        return types.ListPromptsResult(prompts=[types.Prompt(name="confirm_prompt")])

    async def get_prompt(
        ctx: Any, params: types.GetPromptRequestParams
    ) -> types.GetPromptResult | types.InputRequiredResult:
        """Asks the user first: an ``input_required`` round on 2026-07-28, ``elicitation/create`` before."""
        form = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
        if ctx.protocol_version == "2026-07-28":
            if not params.input_responses:
                question = types.ElicitRequestFormParams(message="Use it?", requested_schema=form)
                return types.InputRequiredResult(
                    input_requests={"use": types.ElicitRequest(params=question)}, request_state="round-1"
                )
            action = params.input_responses["use"].action  # type: ignore[union-attr]
        else:
            action = (await ctx.session.elicit_form("Use it?", form)).action
        message = types.PromptMessage(role="user", content=types.TextContent(type="text", text=action))
        return types.GetPromptResult(messages=[message])

    return Server(
        "lowlevel-mcp",
        version="2.0.0",
        on_list_tools=list_tools,
        on_call_tool=call_tool,
        on_list_resources=list_resources,
        on_list_resource_templates=list_templates,
        on_read_resource=read_resource,
        on_list_prompts=list_prompts,
        on_get_prompt=get_prompt,
    )


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextlib.contextmanager
def serve_http(app: Any) -> Iterator[str]:
    """Serve an ASGI app with uvicorn on a free local port; yields the base URL."""
    port = free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="on")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("uvicorn did not start")
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)
