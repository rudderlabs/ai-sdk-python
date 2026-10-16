"""OpenAI Agents SDK agent calling a tracked MCP server: the server's events join the agent's answers.

``rudderstack_mcp_tool_meta()`` puts each answer's ``interaction_id`` (and the app's ``traceparent``) in the
``_meta`` of every ``tools/call``; the server (``examples/mcp-server``, one process for the whole run)
reads them into its ``mcp_tool_called`` events.
"""

import asyncio
import os
import secrets
import sys
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import openai
import rudderstack.analytics as rudder_analytics
from agents import Agent, OpenAIProvider, RunConfig
from agents.mcp import MCPServerStdio
from dotenv import load_dotenv

from rudderstack.ai import configure, current_interaction
from rudderstack.ai.openai_agents import rudderstack_mcp_tool_meta, tracked_run

load_dotenv(Path(__file__).with_name(".env"))

rudder_analytics.write_key = os.environ["RUDDERSTACK_WRITE_KEY"]
rudder_analytics.dataPlaneUrl = os.environ["RUDDERSTACK_DATA_PLANE_URL"]
# Content capture is opt-in (off by default): review prompts and answers for PII before production use.
configure(analytics=rudder_analytics, capture_content=True)

BASE_URL = os.getenv("OPENAI_BASE_URL")
# OpenAI-compatible servers (Ollama, LiteLLM, vLLM) usually speak only Chat Completions.
API = os.getenv("OPENAI_AGENTS_API") or (
    "chat_completions" if BASE_URL and urlparse(BASE_URL).hostname != "api.openai.com" else "responses"
)
if API not in ("responses", "chat_completions"):
    sys.exit(f"OPENAI_AGENTS_API must be responses or chat_completions, got {API}")
provider = OpenAIProvider(
    api_key=os.environ["OPENAI_API_KEY"], base_url=BASE_URL, use_responses=API == "responses"
)
MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
SERVER = Path(__file__).resolve().parent.parent / "mcp-server" / "server.py"

ANONYMOUS_ID = "3f2b8c1e-7a4d-4e9b-b6c5-0d1e2f3a4b5c"  # placeholder: the browser SDK's anonymousId
USER_ID = "user_42"
QUESTIONS = ["Which destinations does workspace ws_1 have?", "List the destinations of workspace ws_2."]


def traceparent(context: Any) -> dict[str, str] | None:
    """The app's own trace as a W3C traceparent; with OpenTelemetry active the SDK adds it itself."""
    interaction = current_interaction()
    if interaction is None or not interaction.trace_id:
        return None
    return {"traceparent": f"00-{interaction.trace_id}-{secrets.token_hex(8)}-01"}


async def main() -> None:
    # One server process for the whole run, as a desktop client keeps a local server open.
    server = MCPServerStdio(
        params={"command": sys.executable, "args": [str(SERVER)], "env": dict(os.environ)},
        name="workspace-mcp",
        cache_tools_list=True,
        tool_meta_resolver=rudderstack_mcp_tool_meta(traceparent),
    )
    async with server:
        agent = Agent(
            name="workspace_assistant",
            instructions="Answer questions about RudderStack workspaces. Use list_destinations.",
            model=MODEL,
            mcp_servers=[server],
        )
        for question in QUESTIONS:
            result = await tracked_run(
                agent,
                question,
                tracking={
                    "user_id": USER_ID,
                    "anonymous_id": ANONYMOUS_ID,
                    "feature": "workspace_assistant",
                    "trace_id": uuid.uuid4().hex,  # your tracer's trace ID
                },
                run_config=RunConfig(model_provider=provider),
            )
            print(result.final_output)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except openai.OpenAIError as exc:
        # The interaction already recorded the failure (response_status "error"); just report it.
        print(f"OpenAI request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        rudder_analytics.flush()  # deliver queued events, including an error event, before exiting
