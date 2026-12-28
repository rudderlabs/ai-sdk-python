"""Live input (``RunInputQueue``), new in openai-agents 0.30."""

from __future__ import annotations

import asyncio
from typing import Any

import agents
import openai
import pytest
from agents import Agent, HostedMCPTool, ModelSettings, OpenAIProvider, RunConfig
from agents.exceptions import UserError

from conftest import Recorder
from rudderstack.ai.openai_agents import tracked_run, tracked_run_streamed
from test_openai_agents import ScriptedModel, message, tracing  # noqa: F401 - autouse: tracing never exports

if not hasattr(agents, "RunInputQueue"):
    pytest.skip("live input needs openai-agents 0.30", allow_module_level=True)
httpx2 = pytest.importorskip("httpx2")

TRACKING: Any = {"user_id": "u"}


class SteeredModel(ScriptedModel):
    """Receives a correction while its first request is open."""

    def __init__(self, queue: Any, mode: str) -> None:
        super().__init__(message("first"), message("second"))
        self.queue, self.mode, self.cancelled, self.requests = queue, mode, 0, 0

    def get_live_input_mode(self) -> Any:
        return self.mode

    async def get_response(self, *args: Any, **kwargs: Any) -> Any:
        self.requests += 1
        if self.requests == 1:
            self.queue.steer("use metric units")
            try:
                await asyncio.sleep(0.05)  # the runner cancels it only if the model allows steering
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
        return await super().get_response(*args, **kwargs)


async def _run(agent: Agent[Any], config: RunConfig, streamed: bool) -> None:
    if streamed:
        result = tracked_run_streamed(agent, "hi", tracking=TRACKING, run_config=config)
        async for _ in result.stream_events():
            pass
    else:
        await tracked_run(agent, "hi", tracking=TRACKING, run_config=config)


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize(("mode", "cancelled"), [("steer", 1), ("queue", 0)])
async def test_live_input_follows_the_models_mode(
    mode: str, cancelled: int, streamed: bool, analytics: Recorder
) -> None:
    queue = agents.RunInputQueue()
    model = SteeredModel(queue, mode)
    await _run(Agent(name="a", model=model), RunConfig(input_queue=queue), streamed)

    assert (model.requests, model.cancelled) == (2, cancelled)
    [response] = analytics.named("ai_response_received")
    props = response["properties"]
    # The Agents SDK never ends the cancelled request, so only its replacement counts.
    assert (props["response_status"], props["llm_call_count"]) == ("success", 2 - cancelled)


APPROVAL = {
    "type": "mcp_approval_request",
    "id": "mcpr_1",
    "name": "delete",
    "arguments": "{}",
    "server_label": "files",
}


def _client() -> openai.AsyncOpenAI:
    """A real client on a scripted transport: every request asks to approve a tool call."""

    def handle(_: Any) -> Any:
        body = {
            "id": "resp_1",
            "created_at": 0,
            "model": "gpt-test",
            "object": "response",
            "output": [APPROVAL],
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
            "status": "completed",
        }
        return httpx2.Response(200, json=body)

    http_client = openai.DefaultAsyncHttpx2Client(transport=httpx2.MockTransport(handle))
    return openai.AsyncOpenAI(api_key="FAKE", max_retries=0, http_client=http_client)


async def test_an_override_cannot_drop_a_tool_decision(analytics: Recorder) -> None:
    tool: Any = {
        "type": "mcp",
        "server_label": "files",
        "server_url": "https://example.com",
        "require_approval": "always",
    }
    agent = Agent(name="a", model="gpt-test", tools=[HostedMCPTool(tool_config=tool)])
    provider = OpenAIProvider(openai_client=_client(), use_responses=True)
    result = await tracked_run(agent, "hi", tracking=TRACKING, run_config=RunConfig(model_provider=provider))
    state = result.to_state()
    state.approve(result.interruptions[0])

    config = RunConfig(
        input_queue=agents.RunInputQueue(),
        model_provider=provider,
        model_settings=ModelSettings(extra_body={"input": []}),
    )
    # The runner only checks models it recognizes: tracking must not hide the model's class.
    with pytest.raises(UserError, match="Remove the input override"):
        await tracked_run(agent, state, tracking=TRACKING, run_config=config)
