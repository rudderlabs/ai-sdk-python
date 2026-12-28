"""Live input (``RunInputQueue``), new in openai-agents 0.30."""

from __future__ import annotations

import asyncio
from typing import Any

import agents
import httpx2
import openai
import pytest
from agents import Agent, AgentHooks, HostedMCPTool, ModelSettings, OpenAIProvider, RunConfig
from agents.exceptions import UserError

from conftest import Recorder
from rudderstack.ai.openai import wrap_openai
from rudderstack.ai.openai_agents import tracked_run, tracked_run_streamed
from test_openai_agents import ScriptedModel, message, tracing  # noqa: F401 - autouse: tracing never exports

if not hasattr(agents, "RunInputQueue"):
    pytest.skip("live input needs openai-agents 0.30", allow_module_level=True)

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
    # The cancelled request was sent, and may be billed: it counts as a call.
    assert (props["response_status"], props["llm_call_count"]) == ("success", 2)


OUTPUTS: dict[str, Any] = {
    "text": {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "ok", "annotations": []}],
    },
    "approval": {
        "type": "mcp_approval_request",
        "id": "mcpr_1",
        "name": "delete",
        "arguments": "{}",
        "server_label": "files",
    },
}


def _client(output: str, on_request: Any = None) -> openai.AsyncOpenAI:
    """A real client on a scripted transport: every request returns ``output``."""

    async def handle(_: httpx2.Request) -> httpx2.Response:
        if on_request is not None:
            await on_request()
        body = {
            "id": "resp_1",
            "created_at": 0,
            "model": "gpt-test",
            "object": "response",
            "output": [OUTPUTS[output]],
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
            "status": "completed",
        }
        return httpx2.Response(200, json=body)

    http_client = openai.DefaultAsyncHttpx2Client(transport=httpx2.MockTransport(handle))
    return openai.AsyncOpenAI(api_key="FAKE", max_retries=0, http_client=http_client)


@pytest.mark.parametrize("wrapped", [False, True])
async def test_a_steered_openai_request_counts_once(wrapped: bool, analytics: Recorder) -> None:
    queue = agents.RunInputQueue()
    requests = 0

    async def steer_first() -> None:
        nonlocal requests
        requests += 1
        if requests == 1:
            queue.steer("use metric units")
            await asyncio.sleep(5)  # cancelled by the runner

    client = _client("text", steer_first)
    provider = OpenAIProvider(openai_client=wrap_openai(client) if wrapped else client, use_responses=True)
    config = RunConfig(input_queue=queue, model_provider=provider)
    await tracked_run(Agent(name="a", model="gpt-test"), "hi", tracking=TRACKING, run_config=config)

    [response] = analytics.named("ai_response_received")
    assert (requests, response["properties"]["llm_call_count"]) == (2, 2)


@pytest.mark.parametrize("streamed", [False, True])
async def test_a_run_steered_before_its_request_counts_one_call(streamed: bool, analytics: Recorder) -> None:
    queue = agents.RunInputQueue()

    class SteerOnStart(AgentHooks[Any]):
        steered = False

        async def on_llm_start(self, *_: Any) -> None:
            if not self.steered:
                self.steered = True
                queue.steer("use metric units")

    agent = Agent(name="a", model=ScriptedModel(message("only")), hooks=SteerOnStart())
    await _run(agent, RunConfig(input_queue=queue), streamed)

    [response] = analytics.named("ai_response_received")
    assert response["properties"]["llm_call_count"] == 1


async def test_an_override_cannot_drop_a_tool_decision(analytics: Recorder) -> None:
    tool: Any = {
        "type": "mcp",
        "server_label": "files",
        "server_url": "https://example.com",
        "require_approval": "always",
    }
    agent = Agent(name="a", model="gpt-test", tools=[HostedMCPTool(tool_config=tool)])
    provider = OpenAIProvider(openai_client=_client("approval"), use_responses=True)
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
