"""Cross-SDK conformance: run every scenario of spec/fixtures/conformance-v0.4.json."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import pathlib
import re
import time
import uuid
from collections.abc import Iterator
from typing import Any

import anthropic
import openai
import pytest
from botocore.exceptions import ClientError, EventStreamError
from claude_agent_sdk import Transport
from google import genai
from rudderstack.analytics.client import Client

import rudderstack.ai
from conftest import conformance_errors, reset
from rudderstack.ai import (
    ai_context,
    ai_interaction,
    ai_task,
    clear_prices,
    register_price,
    track_action,
    track_limit_reached,
    track_score,
)
from rudderstack.ai._pricing import _set_default_prices
from rudderstack.ai._version import __version__
from rudderstack.ai.anthropic import wrap_anthropic
from rudderstack.ai.bedrock import wrap_bedrock
from rudderstack.ai.google_genai import wrap_google_genai
from rudderstack.ai.openai import wrap_openai
from test_interaction_usage import assert_usage_matches

FIXTURE = json.loads(
    (pathlib.Path(__file__).resolve().parents[1] / "spec" / "fixtures" / "conformance-v0.4.json").read_text()
)
ROUTES = {
    "openai.chat": "chat",
    "openai.responses": "responses",
    "anthropic.messages": "messages",
    "google.generate": "google.generate",
    "google.stream": "google.stream",
}
_UUID4 = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
MINTED = {"interaction_id": _UUID4, "conversation_id": _UUID4}  # SDK-minted IDs are UUID v4
# A parent ID shares the $intN names; within an event, interaction_id is named first.
ALIASED = {
    "interaction_id": "interaction_id",
    "parent_interaction_id": "interaction_id",
    "conversation_id": "conversation_id",
}


def to_reply(reply: dict[str, Any]) -> dict[str, Any]:
    if "sse" in reply:
        text = "".join(
            (f"event: {e['event']}\n" if e.get("event") else "")
            + f"data: {e['data'] if isinstance(e['data'], str) else json.dumps(e['data'])}\n\n"
            for e in reply["sse"]
        )
        return {
            "status": reply.get("status", 200),
            "sse": text,
            "hang_after": reply.get("hang_after", False),
            "headers": reply.get("headers"),
        }
    return reply


class BedrockEventStream:
    """botocore's EventStream surface: yields the step's events, then raises its ``stream_error``."""

    def __init__(self, events: list[dict[str, Any]], error: dict[str, Any] | None) -> None:
        self.events = events
        self.error = error

    def __iter__(self) -> Iterator[dict[str, Any]]:
        yield from self.events
        if self.error is not None:
            error = {"Code": self.error["code"], "Message": self.error["message"]}
            raise EventStreamError({"Error": error}, "ConverseStream")

    def close(self) -> None:
        pass


class FakeBedrock:
    """An in-memory boto3 bedrock-runtime client answering with the current ``call`` step."""

    def __init__(self) -> None:
        self.step: dict[str, Any] = {}

    def answer(self, operation: str, body: dict[str, Any]) -> dict[str, Any]:
        if error := self.step.get("error"):
            raise ClientError(
                {
                    "Error": {"Code": error["code"], "Message": error["message"]},
                    "ResponseMetadata": {"HTTPStatusCode": error["status"]},
                },
                operation,
            )
        if "request_id" in self.step:
            body["ResponseMetadata"] = {"RequestId": self.step["request_id"]}
        return body

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        return self.answer("Converse", dict(self.step.get("response", {})))

    def converse_stream(self, **kwargs: Any) -> dict[str, Any]:
        stream = BedrockEventStream(self.step.get("stream", []), self.step.get("stream_error"))
        return self.answer("ConverseStream", {"stream": stream})


class Driver:
    def __init__(self, server: Any, write_key: str) -> None:
        self.server = server
        self.write_key = write_key
        self.openai = wrap_openai(
            openai.AsyncOpenAI(api_key="sk-test", base_url=f"{server.url}/v1", max_retries=0)
        )
        self.anthropic = wrap_anthropic(
            anthropic.AsyncAnthropic(api_key="sk-test", base_url=server.url, max_retries=0)
        )
        self.google = wrap_google_genai(
            genai.Client(api_key="sk-test", http_options={"base_url": server.url})
        )
        # Vertex AI express mode (API key, no project) needs no Google Cloud credentials.
        self.google_vertex = wrap_google_genai(
            genai.Client(vertexai=True, api_key="sk-test", http_options={"base_url": server.url})
        )
        self.anthropic_providers: dict[str, Any] = {}  # wrap_anthropic(provider=...) per label
        self.openai_providers: dict[str, Any] = {}  # wrap_openai(provider=...) per label
        self.bedrock_raw = FakeBedrock()
        self.bedrock = wrap_bedrock(self.bedrock_raw)
        self.interactions: list[rudderstack.ai.Interaction] = []
        self.last_interaction_id: str | None = None
        self.last_conversation_id: str | None = None
        self.saved: dict[str, str] = {}  # pause snapshots by save_as name, as JSON, as a store would

    def run_options(self, step: dict[str, Any]) -> dict[str, Any]:
        """Interaction or task options, with ``resume`` naming a saved pause snapshot."""
        options = dict(step.get("options", {}))
        if isinstance(options.get("resume"), str):  # a saved name; an object is an inline snapshot
            options["resume"] = json.loads(self.saved[options["resume"]])
        return options

    async def close(self) -> None:
        await self.openai.close()
        await self.anthropic.close()
        self.google.close()
        self.google_vertex.close()
        for client in [*self.anthropic_providers.values(), *self.openai_providers.values()]:
            await client.close()

    async def run(self, steps: list[dict[str, Any]]) -> None:
        for step in steps:
            await getattr(self, f"op_{step['op']}")(step)

    async def op_interaction(self, step: dict[str, Any]) -> None:
        try:
            with ai_interaction(**self.run_options(step)) as interaction:
                self.interactions.append(interaction)
                self.last_interaction_id = interaction.id
                self.last_conversation_id = interaction.conversation_id
                try:
                    await self.run(step["steps"])
                finally:
                    self.interactions.pop()
        except BaseException:
            if not step.get("expect_error"):
                raise
        else:
            assert not step.get("expect_error"), "interaction was expected to raise"
        await rudderstack.ai.aflush()  # classifications land before the next step

    async def op_task(self, step: dict[str, Any]) -> None:
        try:
            async with ai_task(step["task_name"], **self.run_options(step)) as interaction:
                self.interactions.append(interaction)
                self.last_interaction_id = interaction.id
                self.last_conversation_id = interaction.conversation_id
                try:
                    await self.run(step["steps"])
                finally:
                    self.interactions.pop()
        except BaseException:
            if not step.get("expect_error"):
                raise
        else:
            assert not step.get("expect_error"), "task was expected to raise"
        await rudderstack.ai.aflush()

    async def op_context(self, step: dict[str, Any]) -> None:
        with ai_context(**step["values"]):
            await self.run(step["steps"])
        if not self.interactions:  # a top-level context: its calls' classifications land first
            await rudderstack.ai.aflush()

    async def op_call(self, step: dict[str, Any]) -> None:
        coro = self.call(step)
        try:
            if "abort_after_ms" in step:
                task = asyncio.ensure_future(coro)
                await asyncio.sleep(step["abort_after_ms"] / 1000)
                task.cancel()
                await task
            else:
                await coro
        except asyncio.CancelledError:
            # An abort mid-stream may raise (a cancelled task) or end quietly (Node.js): either is fine.
            mid_stream = "abort_after_ms" in step and step["params"].get("stream")
            if not (step.get("expect_error") or mid_stream):
                raise
        except BaseException:
            if not step.get("expect_error"):
                raise
        else:
            assert not step.get("expect_error"), "call was expected to raise"

    async def call(self, step: dict[str, Any]) -> None:
        api, params = step["api"], dict(step["params"])
        first_only = step.get("consume") == "first_chunk"
        if "timeout_ms" in step:
            params["timeout"] = step["timeout_ms"] / 1000
        during = step.get("during")
        openai_client, anthropic_client = self.openai, self.anthropic
        options = step.get("call_options") or {}
        if options:
            openai_client = wrap_openai(self.openai.unwrapped, **options)
            anthropic_client = wrap_anthropic(self.anthropic.unwrapped, **options)
        if step.get("wrap_twice"):  # a library wrapping the app's wrapped client again
            openai_client, anthropic_client = wrap_openai(openai_client), wrap_anthropic(anthropic_client)
        if api == "anthropic.messages.stream":
            async with anthropic_client.messages.stream(**params) as stream:
                async for _ in stream:
                    if during:
                        await self.run(during)
                        during = None
                    if first_only:
                        return
                await stream.get_final_message()
            return
        if api in {"google.generate", "google.vertex.generate", "google.stream", "google.vertex.stream"}:
            client = self.google_vertex if api.startswith("google.vertex") else self.google
            if options:
                client = wrap_google_genai(client.unwrapped, **options)
            if step.get("wrap_twice"):
                client = wrap_google_genai(client)
            if api.endswith(".stream"):
                result = client.models.generate_content_stream(**params)
                for _ in result:
                    if during:
                        await self.run(during)
                        during = None
                    if first_only:
                        break
            else:
                client.models.generate_content(**params)
            return
        bedrock_client = self.bedrock
        if api.startswith("bedrock."):
            if options:
                bedrock_client = wrap_bedrock(self.bedrock_raw, **options)
            if step.get("wrap_twice"):
                bedrock_client = wrap_bedrock(bedrock_client)
        if api == "bedrock.converse":
            self.bedrock_raw.step = step
            bedrock_client.converse(**params)
            return
        if api == "bedrock.converse_stream":
            self.bedrock_raw.step = step
            for _ in bedrock_client.converse_stream(**params)["stream"]:
                if during:
                    await self.run(during)
                    during = None
                if first_only:
                    break
            return
        if api == "anthropic.messages" and "provider" in step:
            provider = step["provider"]
            if provider not in self.anthropic_providers:
                self.anthropic_providers[provider] = wrap_anthropic(
                    anthropic.AsyncAnthropic(api_key="sk-test", base_url=self.server.url, max_retries=0),
                    provider=provider,
                )
            anthropic_client = self.anthropic_providers[provider]
            if options:
                anthropic_client = wrap_anthropic(anthropic_client.unwrapped, provider=provider, **options)
            if step.get("wrap_twice"):
                anthropic_client = wrap_anthropic(anthropic_client, provider=provider)
        if api.startswith("openai.") and "provider" in step:  # an OpenAI-compatible gateway's label
            provider = step["provider"]
            if provider not in self.openai_providers:
                self.openai_providers[provider] = wrap_openai(
                    openai.AsyncOpenAI(api_key="sk-test", base_url=f"{self.server.url}/v1", max_retries=0),
                    provider=provider,
                )
            openai_client = self.openai_providers[provider]
            if options:
                openai_client = wrap_openai(openai_client.unwrapped, provider=provider, **options)
            if step.get("wrap_twice"):
                openai_client = wrap_openai(openai_client, provider=provider)
        create = {
            "openai.chat": openai_client.chat.completions.create,
            "openai.responses": openai_client.responses.create,
            "anthropic.messages": anthropic_client.messages.create,
        }[api]
        result = await create(**params)
        if params.get("stream"):
            async for _ in result:
                if during:  # after the first chunk, before the rest is consumed
                    await self.run(during)
                    during = None
                if first_only:
                    break
            await result.close()

    async def op_raise(self, step: dict[str, Any]) -> None:
        retry = step.get("retry_error")
        if retry is None:
            raise Exception(step["message"])
        tenacity = pytest.importorskip("tenacity")
        # A retry wrapper that gave up: the provider's error is only its last attempt (not chained).
        attempt = tenacity.Future(1)
        error = Exception("provider error")
        error.status_code = retry["status"]  # type: ignore[attr-defined]
        attempt.set_exception(error)
        raise tenacity.RetryError(attempt)

    async def op_set_intent(self, step: dict[str, Any]) -> None:
        self.interactions[-1].set_intent(step["value"])

    async def op_set_outcome(self, step: dict[str, Any]) -> None:
        self.interactions[-1].set_outcome(step["value"])

    async def op_end(self, step: dict[str, Any]) -> None:
        self.interactions[-1].end(
            response_text=step.get("response_text"),
            extra_properties=step.get("extra_properties"),
            status=step.get("status"),
            error_type=step.get("error_type"),
            pause_reason=step.get("pause_reason"),
            block_reason=step.get("block_reason"),
            client_disconnected=step.get("client_disconnected"),
        )

    async def op_shutdown(self, step: dict[str, Any]) -> None:
        await rudderstack.ai.ashutdown()

    async def op_set_confidence(self, step: dict[str, Any]) -> None:
        self.interactions[-1].set_confidence(step["value"])

    async def op_record_compaction(self, step: dict[str, Any]) -> None:
        self.interactions[-1].record_compaction(step.get("count", 1))

    async def op_track_limit_reached(self, step: dict[str, Any]) -> None:
        options = dict(step["options"])
        if options.get("interaction_id") == "$last":
            options["interaction_id"] = self.last_interaction_id
        track_limit_reached(options.pop("limit_type", None), **options)

    async def op_pause(self, step: dict[str, Any]) -> None:
        paused = self.interactions[-1].pause(
            reason=step.get("reason"),
            response_text=step.get("response_text"),
            extra_properties=step.get("extra_properties"),
        )
        if "save_as" in step:
            self.saved[step["save_as"]] = json.dumps(
                {k: v for k, v in paused.items() if k not in step.get("drop_keys", [])}
            )

    async def op_resume(self, step: dict[str, Any]) -> None:
        self.interactions[-1].resume()

    async def op_record_call(self, step: dict[str, Any]) -> None:
        fields = {k: v for k, v in step.items() if k not in {"op", "timing"}}
        if timing := step.get("timing"):
            fields["ended_ns"] = time.time_ns()
            fields["started_ns"] = fields["ended_ns"] - int(timing["duration_ms"] * 1e6)
            if "first_token_ms" in timing:
                fields["first_token_ns"] = fields["started_ns"] + int(timing["first_token_ms"] * 1e6)
        self.interactions[-1].record_call(**fields)

    async def op_buffer_call(self, step: dict[str, Any]) -> None:
        interaction = self.interactions[-1]

        class BufferedStream:
            def finish_cancelled(self) -> None:
                interaction.record_call(**{k: v for k, v in step.items() if k not in ("op", "reenter_end")})
                if step.get("reenter_end"):
                    interaction.end(status="error")

        interaction.track_stream(BufferedStream())

    async def op_bind_paused(self, step: dict[str, Any]) -> None:
        interaction = self.interactions[-1]

        async def source():
            interaction.pause()
            yield "approval"

        async for _ in interaction.bind(source()):
            pass

    async def op_pause_on_shutdown_selection(self, step: dict[str, Any]) -> None:
        interaction = self.interactions[-1]
        original = interaction._end_by_sdk

        def selected(reason: str) -> None:
            interaction.pause()
            original(reason)

        interaction._end_by_sdk = selected

    async def op_record_tool_call(self, step: dict[str, Any]) -> None:
        calls = step.get("calls")
        if calls is None:
            self.interactions[-1].record_tool_call(count=step.get("count", 1))
            return
        for call in calls:
            tool_call_id = call.get("id")
            self.interactions[-1].record_tool_call(
                tool_call_ids=[tool_call_id],
                tool_names=[call.get("name")],
                tool_args=[call.get("args")],
                agent_name=call.get("agent_name"),
                mcp_servers=[call.get("mcp_server")],
                parent_tools=[call.get("parent_tool")],
            )
            result = {k: call[k] for k in ("error", "error_type", "duration_ms", "result") if k in call}
            if tool_call_id and result:
                self.interactions[-1].record_tool_result(tool_call_id, **result)

    async def op_record_tool_result(self, step: dict[str, Any]) -> None:
        self.interactions[-1].record_tool_result(step["id"], **step["result"])

    async def op_track_action(self, step: dict[str, Any]) -> None:
        options = dict(step["options"])
        if options.get("interaction_id") == "$last":
            options["interaction_id"] = self.last_interaction_id
        track_action(options.pop("action_type"), **options)

    async def op_track_score(self, step: dict[str, Any]) -> None:
        options = dict(step["options"])
        for key in ("interaction_id", "conversation_id"):
            if options.get(key) == "$last":
                options[key] = (
                    self.last_interaction_id if key == "interaction_id" else self.last_conversation_id
                )
        track_score(**options)

    async def op_register_price(self, step: dict[str, Any]) -> None:
        price = {k: v for k, v in step.items() if k != "op"}
        register_price(price.pop("model"), **price)

    async def op_configure_prices(self, step: dict[str, Any]) -> None:
        rudderstack.ai.configure(prices=step["prices"])

    async def op_clear_prices(self, step: dict[str, Any]) -> None:
        clear_prices()

    def langchain_model(self, step: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        from rudderstack.ai.langchain import RudderStackCallbackHandler

        config: dict[str, Any] = {"callbacks": [RudderStackCallbackHandler(**step.get("handler", {}))]}
        if "metadata" in step:
            config["metadata"] = step["metadata"]
        if "tags" in step:
            config["tags"] = step["tags"]
        if step.get("provider") == "anthropic":
            ChatAnthropic = pytest.importorskip("langchain_anthropic").ChatAnthropic
            return ChatAnthropic(
                model=step["model"], api_key="sk-test", base_url=self.server.url, max_retries=0
            ), config
        ChatOpenAI = pytest.importorskip("langchain_openai").ChatOpenAI  # absent in the lowest-versions run
        ls_provider = step.get("ls_provider")

        class Model(ChatOpenAI):  # type: ignore[misc, valid-type]
            def _get_ls_params(self, stop: Any = None, **kwargs: Any) -> Any:
                params = super()._get_ls_params(stop=stop, **kwargs)
                if ls_provider is not None:
                    params["ls_provider"] = ls_provider
                return params

        model = Model(model=step["model"], api_key="sk-test", base_url=f"{self.server.url}/v1", max_retries=0)
        return model, config

    async def op_langchain_invoke(self, step: dict[str, Any]) -> None:
        model, config = self.langchain_model(step)
        # Sync calls: langchain-openai caches its async HTTP client across event loops.
        if step.get("run_name"):
            from langchain_core.runnables import RunnableConfig, RunnableLambda

            # the model inside a named root runnable, as in a LangGraph graph or Deep Agents agent
            def run(text: str, config: RunnableConfig) -> Any:
                return model.invoke(text, config=config)

            RunnableLambda(run).with_config(run_name=step["run_name"]).invoke(step["input"], config=config)
        else:
            model.invoke(step["input"], config=config)

    async def op_langchain_stream(self, step: dict[str, Any]) -> None:
        model, config = self.langchain_model(step)
        if "abort_after_ms" in step:  # cancel the task iterating the async stream
            if step.get("provider") != "anthropic":
                pytest.fail("abort_after_ms needs an async client per model: only ChatAnthropic has one here")

            streaming = asyncio.Event()

            async def consume() -> None:
                try:
                    async for _ in model.astream(step["input"], config=config):
                        streaming.set()
                finally:
                    streaming.set()

            task = asyncio.ensure_future(consume())
            await streaming.wait()  # a slow first call must not be aborted before it streams
            await asyncio.sleep(step["abort_after_ms"] / 1000)
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            return
        for _ in model.stream(step["input"], config=config):
            if step.get("consume") == "first_chunk":
                break

    async def op_openai_agents_run(self, step: dict[str, Any]) -> None:
        from agents import (
            Agent,
            GuardrailFunctionOutput,
            InputGuardrail,
            OpenAIProvider,
            RunConfig,
            SQLiteSession,
            WebSearchTool,
            function_tool,
            set_trace_processors,
            set_tracing_disabled,
        )

        from rudderstack.ai.openai_agents import (
            register_openai_agents_tracing,
            tracked_run,
            tracked_run_streamed,
        )

        # Agents SDK tracing on but never exported: only RudderStack's processor.
        set_tracing_disabled(False)
        set_trace_processors([register_openai_agents_tracing()])

        def fixture_tool(name: str) -> Any:
            def run() -> str:
                if name.startswith(("fail_", "raise_")):
                    raise RuntimeError("tool failed")
                return json.dumps({"tool": name, "ok": True}, separators=(",", ":"))

            # raise_: the SDK's tool error handling off, so the error ends the run.
            handling = {"failure_error_function": None} if name.startswith("raise_") else {}
            return function_tool(
                run, name_override=name, description_override="Conformance fixture tool", **handling
            )

        async def trip(context: Any, agent: Any, input: Any) -> GuardrailFunctionOutput:
            return GuardrailFunctionOutput(output_info=None, tripwire_triggered=True)

        agents: dict[str, Any] = {}
        # Referenced agents come later in the list, so build from the end.
        for spec in reversed(step["agents"]):
            tools: list[Any] = [fixture_tool(name) for name in spec.get("tools", [])]
            tools += [WebSearchTool() for _ in spec.get("hosted_tools", [])]
            tools += [agents[name].as_tool(name, f"Ask {name}") for name in spec.get("agent_tools", [])]
            agents[spec["name"]] = Agent(
                name=spec["name"],
                instructions="Conformance fixture agent.",
                model=spec["model"],
                tools=tools,
                handoffs=[agents[name] for name in spec.get("handoffs", [])],
                input_guardrails=(
                    [InputGuardrail(guardrail_function=trip, name="fixture_guardrail", run_in_parallel=False)]
                    if spec.get("input_guardrail") == "trip"
                    else []
                ),
            )
        client = openai.AsyncOpenAI(api_key="sk-test", base_url=f"{self.server.url}/v1", max_retries=0)
        kwargs: dict[str, Any] = {
            "run_config": RunConfig(
                model_provider=OpenAIProvider(openai_client=client, use_responses=step.get("api") != "chat")
            )
        }
        if step.get("session_id"):
            kwargs["session"] = SQLiteSession(step["session_id"])
        start = agents[step["agents"][0]["name"]]
        tracking = step.get("tracking", {})
        try:
            if step.get("stream"):
                result = tracked_run_streamed(start, step["input"], tracking=tracking, **kwargs)
                async for _ in result.stream_events():
                    pass
            else:
                await tracked_run(start, step["input"], tracking=tracking, **kwargs)
        except Exception:
            if not step.get("expect_error"):
                raise
        # No assertion that it raised: whether the Agents SDK raises on an incomplete Responses
        # response depends on its version (0.20 returns it); the events are the same either way.
        finally:
            if "session" in kwargs:
                kwargs["session"].close()
            await client.close()

    async def op_langchain_retrieve(self, step: dict[str, Any]) -> None:
        from langchain_core.retrievers import BaseRetriever

        model, config = self.langchain_model(step)
        calls = step.get("model_calls", 1)

        class Retriever(BaseRetriever):
            """Asks the model, as multi-query and self-query retrievers do."""

            def _get_relevant_documents(self, query: str, *, run_manager: Any) -> list[Any]:
                for _ in range(calls):
                    model.invoke(query, config={"callbacks": run_manager.get_child()})
                return []

        Retriever().invoke(step["input"], config=config)

    async def op_langchain_multi_prompt_run(self, step: dict[str, Any]) -> None:
        """One model run over several prompts, as a batching integration reports it: one start, one end."""
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, LLMResult

        from rudderstack.ai.langchain import RudderStackCallbackHandler

        handler = RudderStackCallbackHandler()
        prompts = step["prompts"]
        run_id = uuid.uuid4()
        metadata = {"ls_provider": step.get("ls_provider", "openai"), "ls_model_name": step["model"]}
        handler.on_chat_model_start({}, [[] for _ in prompts], run_id=run_id, metadata=metadata)

        def candidates(prompt: dict[str, Any]) -> list[Any]:
            usage = {
                "input_tokens": prompt["input_tokens"],
                "output_tokens": prompt["output_tokens"],
                "total_tokens": prompt.get("total_tokens", prompt["input_tokens"] + prompt["output_tokens"]),
            }
            if "reasoning" in prompt:
                usage["output_token_details"] = {"reasoning": prompt["reasoning"]}
            message = AIMessage(content="ok", usage_metadata=usage)  # type: ignore[arg-type]
            return [ChatGeneration(message=message) for _ in range(step.get("candidates", 1))]

        handler.on_llm_end(LLMResult(generations=[candidates(p) for p in prompts]), run_id=run_id)

    async def op_langchain_late_callbacks(self, step: dict[str, Any]) -> None:
        """A root run, then descendants' callbacks after it ended: they must attach to nothing."""
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, LLMResult

        from rudderstack.ai.langchain import RudderStackCallbackHandler

        handler = RudderStackCallbackHandler()
        metadata = {"ls_provider": "openai", "ls_model_name": step["model"]}

        def model_run(run_id: uuid.UUID, parent: uuid.UUID, input_tokens: int, output_tokens: int) -> None:
            handler.on_chat_model_start({}, [[]], run_id=run_id, parent_run_id=parent, metadata=metadata)
            usage = {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            }
            message = AIMessage(content="ok", usage_metadata=usage)  # type: ignore[arg-type]
            result = LLMResult(generations=[[ChatGeneration(message=message)]])
            handler.on_llm_end(result, run_id=run_id, parent_run_id=parent)

        root, late_chain = uuid.uuid4(), uuid.uuid4()
        handler.on_chain_start({}, {}, run_id=root, metadata=step["metadata"])
        model_run(uuid.uuid4(), root, 10, 2)
        handler.on_chain_end({}, run_id=root)
        model_run(uuid.uuid4(), root, 5, 1)
        handler.on_chain_start({}, {}, run_id=late_chain, parent_run_id=root)
        model_run(uuid.uuid4(), late_chain, 5, 1)
        handler.on_chain_end({}, run_id=late_chain, parent_run_id=root)

    async def op_claude_messages(self, step: dict[str, Any]) -> None:
        import dataclasses

        from claude_agent_sdk import ClaudeAgentOptions, ResultMessage

        from rudderstack.ai.claude_agent_sdk import tracked_query

        fields = {f.name for f in dataclasses.fields(ResultMessage)}
        if "terminal_reason" not in fields and any("terminal_reason" in f for f in step["frames"]):
            pytest.skip(
                "this claude-agent-sdk drops terminal_reason, so an abort can't be told apart (documented)"
            )

        options = step.get("options", {})
        transport = FrameTransport(step["frames"], streaming=step["prompt"] is None)
        tracking = dict(step.get("tracking", {}))
        if "usage_baseline" in tracking:
            baseline = tracking.pop("usage_baseline")
            tracking["usage_baseline"] = {
                "model_usage": baseline.get("modelUsage"),
                "total_cost_usd": baseline.get("total_cost_usd"),
            }
        prompt = transport.prompts() if step["prompt"] is None else step["prompt"]
        query_options = ClaudeAgentOptions(
            resume=options.get("resume"),
            continue_conversation=bool(options.get("continue")),
            fork_session=bool(options.get("fork_session")),
        )
        async for _ in tracked_query(prompt=prompt, options=query_options, transport=transport, **tracking):
            pass

    async def op_langchain_tool(self, step: dict[str, Any]) -> None:
        from langchain_core.tools import StructuredTool

        from rudderstack.ai.langchain import RudderStackCallbackHandler

        inner = step.get("inner")
        nested = (
            StructuredTool.from_function(lambda: "ok", name=inner["name"], description=inner["name"])
            if inner
            else None
        )

        def run() -> str:
            if step.get("fail"):
                raise Exception("tool failed")  # the fixture's plain error
            if nested is not None:
                # The tool's own run config (callbacks, parent run) applies to the nested run.
                metadata = {"lc_agent_name": inner["agent_name"]} if inner.get("agent_name") else {}
                nested.invoke({}, config={"metadata": metadata})
            return "ok"

        tool = StructuredTool.from_function(run, name=step["name"], description=step["name"])
        tool_input: dict[str, Any] = {}
        if step.get("tool_call_id"):
            tool_input = {"name": step["name"], "args": {}, "id": step["tool_call_id"], "type": "tool_call"}
        try:
            await tool.ainvoke(tool_input, config={"callbacks": [RudderStackCallbackHandler()]})
        except Exception:
            if not step.get("fail"):
                raise


class FrameTransport(Transport):
    """The ``claude`` CLI's stream-JSON side, scripted: answers control requests, then plays ``frames``."""

    def __init__(self, frames: list[dict[str, Any]], *, streaming: bool) -> None:
        self.frames = frames
        self.streaming = streaming
        self.out: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self.prompt_queue: asyncio.Queue[str | None] = asyncio.Queue()
        self.user_written = asyncio.Event()
        self.player: asyncio.Task[None] | None = None
        self.ready = False

    async def connect(self) -> None:
        self.ready = True

    async def prompts(self) -> Any:
        while (text := await self.prompt_queue.get()) is not None:
            yield {"type": "user", "message": {"role": "user", "content": text}, "parent_tool_use_id": None}

    async def play(self) -> None:
        if not self.streaming:
            await self.user_written.wait()
        for frame in self.frames:
            if frame.get("type") == "prompt":
                self.user_written.clear()
                await self.prompt_queue.put(frame["text"])
                await self.user_written.wait()
                continue
            await self.out.put(frame)
        await self.prompt_queue.put(None)
        await self.out.put(None)

    async def write(self, data: str) -> None:
        message = json.loads(data)
        if message.get("type") == "control_request":
            response = {"subtype": "success", "request_id": message["request_id"], "response": {}}
            await self.out.put({"type": "control_response", "response": response})
            if self.player is None:
                self.player = asyncio.ensure_future(self.play())
        elif message.get("type") == "user":
            self.user_written.set()

    async def read_messages(self) -> Any:
        while (frame := await self.out.get()) is not None:
            yield frame

    async def close(self) -> None:
        self.ready = False
        if self.player is not None:
            self.player.cancel()

    def is_ready(self) -> bool:
        return self.ready

    async def end_input(self) -> None:
        pass


def normalise(
    events: list[dict[str, Any]],
    *,
    exact_durations: bool = False,
    exact_call_timing: bool = False,
    per_call_content: bool = False,
    exact_tool_call_ids: bool = False,
) -> list[dict[str, Any]]:
    aliases: dict[tuple[str, str], str] = {}
    counters = {"interaction_id": 0, "conversation_id": 0}

    def alias(key: str, value: Any) -> Any:
        if not isinstance(value, str) or not MINTED[key].match(value):
            return value
        # a one-shot interaction's conversation_id is its interaction_id
        if key == "conversation_id" and ("interaction_id", value) in aliases:
            return aliases[("interaction_id", value)]
        if (key, value) not in aliases:
            counters[key] += 1
            aliases[(key, value)] = f"${'int' if key == 'interaction_id' else 'conv'}{counters[key]}"
        return aliases[(key, value)]

    out = []
    span_ids: dict[str, str] = {}
    trace_ids: dict[str, str] = {}

    def span_symbol(value: Any) -> Any:
        if value is None:
            return None
        return span_ids.setdefault(value, f"$span{len(span_ids) + 1}")

    for event in events:
        props = dict(event["properties"])
        if event["event"] == "ai_otel_span":
            trace = trace_ids.setdefault(props["trace_id"], f"$trace{len(trace_ids) + 1}")
            encoded = props["otlp"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
            source = next(
                a["value"]["stringValue"]
                for a in encoded["attributes"]
                if a["key"] == "rudderstack.span_source"
            )
            out.append(
                {
                    "event": event["event"],
                    **({"userId": event["userId"]} if event.get("userId") else {}),
                    "properties": {
                        "interaction_id": alias("interaction_id", props["interaction_id"]),
                        "conversation_id": alias("conversation_id", props["conversation_id"]),
                        "trace_id": trace,
                        "span_id": span_symbol(props["span_id"]),
                        "parent_span_id": span_symbol(props["parent_span_id"]),
                        "span_name": props["span_name"],
                        "span_kind": props["span_kind"],
                        "status_code": props["status_code"],
                        "duration_ms": "<number>",
                        "gen_ai": props["gen_ai"],
                        "span_source": source,
                    },
                }
            )
            continue
        if props.get("span_id"):
            props["span_id"] = span_symbol(props["span_id"])
        for key, kind in ALIASED.items():
            if key in props:
                props[key] = alias(kind, props[key])
        # Legacy scenarios omit call_index; per_call_content scenarios include it.
        if not per_call_content and event["event"] == "ai_llm_response_received":
            props.pop("call_index", None)
        # Mock providers mint random tool-call IDs.
        if not exact_tool_call_ids and isinstance(props.get("output_tool_calls"), list):
            props["output_tool_calls"] = [
                {**t, "id": "<id>"} if isinstance(t.get("id"), str) and t["id"] else t
                for t in props["output_tool_calls"]
            ]
        for key in (
            "latency_ms",
            "time_to_first_token_ms",
            "tool_duration_ms",
            "classifier_duration_ms",
            "total_paused_ms",
        ):
            if (
                exact_call_timing
                and event["event"] == "ai_llm_response_received"
                and key in {"latency_ms", "time_to_first_token_ms"}
            ):
                continue
            if isinstance(props.get(key), int | float) and props[key] >= 0:
                props[key] = "<number>"
        # Measured tool durations vary run to run; span-derived ones are exact.
        if not exact_durations and isinstance(props.get("tool_breakdown"), list):
            props["tool_breakdown"] = [
                {
                    **e,
                    "duration_ms": "<number>",
                    "max_duration_ms": "<number>",
                }
                if isinstance(e.get("duration_ms"), int | float) and e["duration_ms"] >= 0
                else e
                for e in props["tool_breakdown"]
            ]
        context = {k: v for k, v in event["context"].items() if k != "library"}
        if "wrapperLibrary" in context:
            context["wrapperLibrary"] = {
                k: v for k, v in context["wrapperLibrary"].items() if k not in ("name", "version")
            }
        item: dict[str, Any] = {"event": event["event"], "properties": props, "context": context}
        for key in ("userId", "anonymousId"):
            if event.get(key) is not None:
                item[key] = event[key]
        out.append(item)
    return out


def differences(actual: Any, expected: Any, path: str = "$", *, exact: bool = False) -> list[str]:
    if isinstance(expected, dict) and isinstance(actual, dict):
        diffs = [f"{path}.{k}: missing" for k in expected.keys() - actual.keys()]
        diffs += [f"{path}.{k}: unexpected {actual[k]!r}" for k in actual.keys() - expected.keys()]
        for key in expected.keys() & actual.keys():
            diffs += differences(actual[key], expected[key], f"{path}.{key}", exact=exact)
        return diffs
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [f"{path}: length {len(actual)} != {len(expected)}"]
        return [
            d
            for i, (a, e) in enumerate(zip(actual, expected, strict=True))
            for d in differences(a, e, f"{path}[{i}]", exact=exact)
        ]
    numbers = (int, float)
    if isinstance(expected, numbers) and isinstance(actual, numbers) and not isinstance(expected, bool):
        tolerance = 0.0 if exact else 1e-9
        if not isinstance(actual, bool) and math.isclose(actual, expected, rel_tol=tolerance, abs_tol=0.0):
            return []
        return [f"{path}: {actual!r} != {expected!r}"]
    return (
        []
        if actual == expected and type(actual) is type(expected)
        else [f"{path}: {actual!r} != {expected!r}"]
    )


def event_rules(spec: dict[str, Any] | None) -> dict[str, Any] | None:
    """The fixture's tool rules as real ones (see FIXTURE-FORMAT.md)."""
    if spec is None:
        return None

    def fail(*_: Any) -> Any:
        raise RuntimeError("rule failed")

    def picker(keys: list[str]) -> Any:
        return lambda args, result: {k: args[k] for k in keys if isinstance(args, dict) and k in args}

    tools: dict[str, Any] = {}
    for name, rule in spec["tools"].items():
        if isinstance(rule, str):
            tools[name] = rule
            continue
        real: dict[str, Any] = {"event": rule["event"]}
        if "properties_args" in rule:
            real["properties"] = picker(rule["properties_args"])
        if rule.get("properties") == "throw":
            real["properties"] = fail
        if rule.get("when") == "never":
            real["when"] = lambda args, result: False
        elif rule.get("when") == "throw":
            real["when"] = fail
        tools[name] = real
    return {"tools": tools}


def classifier_config(config: dict[str, Any]) -> dict[str, Any] | None:
    """The fixture's classifier: its lists plus a deterministic classify function (see FIXTURE-FORMAT.md)."""
    spec = config.get("classifier")
    if spec is None:
        return None
    labels, delay = spec["classify"], spec.get("delay_ms")

    def result() -> Any:
        if labels == "throw":
            raise RuntimeError("classifier failed")
        return dict(labels)

    if delay is None:

        def classify(turn: Any) -> Any:
            return result()

    else:  # the driver's interactions end inside the event loop: an async function runs there

        async def classify(turn: Any) -> Any:
            await asyncio.sleep(delay / 1000)
            return result()

    return {**{k: v for k, v in spec.items() if k in ("intents", "outcomes")}, "classify": classify}


def evaluator_config(config: dict[str, Any]) -> Any:
    """The fixture's evaluator: its scores for every turn, or it raises (see FIXTURE-FORMAT.md)."""
    spec = config.get("evaluator")
    if spec is None:
        return None

    def evaluate(turn: Any) -> Any:
        if spec == "throw":
            raise RuntimeError("evaluator failed")
        return [dict(score) for score in spec["scores"]]

    return evaluate


def credits_config(config: dict[str, Any]) -> Any:
    """Build the shared fixture's deterministic credit pricing hook."""
    spec = config.get("credits")
    if spec is None:
        return None

    def price(call: Any) -> Any:
        if spec == "throw":
            raise RuntimeError("credits failed")
        return spec["by_model"].get(call.model)

    return price


# Shared scenarios a Python library cannot meet (documented in the README's platform differences).
PLATFORM_LIMITS = {
    "openai_agents_chat_length": "the Python Agents SDK drops a Chat Completions finish_reason "
    "(and a missing completion_tokens_details becomes reasoning_tokens 0) before hooks or spans see it",
}


@pytest.mark.filterwarnings("ignore:The model .* is deprecated:DeprecationWarning")  # fixture model names
@pytest.mark.parametrize("scenario", FIXTURE["scenarios"], ids=[s["name"] for s in FIXTURE["scenarios"]])
async def test_conformance(server, scenario, monkeypatch):
    if scenario["name"] in PLATFORM_LIMITS:
        pytest.skip(PLATFORM_LIMITS[scenario["name"]])
    write_key = f"wk_conf_{uuid.uuid4().hex[:8]}"
    client = Client(write_key=write_key, host=server.url, sync_mode=True, max_retries=0)
    reset()
    _set_default_prices(scenario.get("default_prices", []))
    config = scenario.get("config", {})
    rudderstack.ai.configure(
        analytics=client,
        credits=credits_config(config),
        capture_content=config.get("capture_content", False),
        emit_spans=config.get("emit_spans", False),
        emit_llm_calls=config.get("emit_llm_calls", False),
        emit_task_started=config.get("emit_task_started", False),
        tool_breakdown=config.get("tool_breakdown", False),
        identity_from_cookies=config.get("identity_from_cookies", True),
        default_prices=config.get("default_prices", True),
        prefer_registered_prices=config.get("prefer_registered_prices", False),
        redact=config.get("redact", True),
        event_rules=event_rules(config.get("event_rules")),
        classifier=classifier_config(config),
        evaluator=evaluator_config(config),
        server_feedback=config.get("server_feedback", True),
        azure_deployment_models=config.get("azure_deployment_models"),
    )
    for route, replies in scenario.get("replies", {}).items():
        server.script(ROUTES[route], *(to_reply(r) for r in replies))
    driver = Driver(server, write_key)
    final_interactions = []
    send = rudderstack.ai.Interaction._send

    def capture_response(interaction, event, props, timestamp=None):
        if event == "ai_response_received" and props["response_status"] != "paused":
            final_interactions.append(interaction)
        send(interaction, event, props, timestamp)

    monkeypatch.setattr(rudderstack.ai.Interaction, "_send", capture_response)
    try:
        await driver.run(scenario["steps"])
    finally:
        await driver.close()
        reset()
    emitted = [e for e in server.events if e.get("_write_key") == write_key]
    final_responses = [
        event["properties"]
        for event in emitted
        if event["event"] == "ai_response_received" and event["properties"]["response_status"] != "paused"
    ]
    for interaction, props in zip(final_interactions, final_responses, strict=True):
        if scenario["name"] == "v04_review_extra_fallback":  # the app supplies total_credits
            continue
        assert interaction.ended
        assert interaction.id == props["interaction_id"]
        assert_usage_matches(interaction, props)
    invalid = [(e["event"], errs) for e in emitted if (errs := conformance_errors(e))]
    assert not invalid, invalid
    expected = scenario["expected"]
    if scenario["name"] == "per_call_content_binary_never_sent" and not config.get("emit_spans"):
        # D25 preserves main's numeric byte-object treatment with spans disabled.
        expected = json.loads(
            (pathlib.Path(__file__).parent / "fixtures/emit-spans-off-main.json")
            .read_text()
            .replace("<sdk-version>", __version__)
        )["conformance"]
    diffs = differences(
        normalise(
            emitted,
            exact_call_timing=scenario.get("exact_call_timing", False),
            per_call_content=scenario.get("per_call_content", False),
            exact_tool_call_ids=scenario.get("exact_tool_call_ids", False),
        ),
        expected,
        exact=scenario.get("exact_numbers", False),
    )
    assert not diffs, "\n".join(diffs)


@pytest.mark.parametrize(
    ("api", "provider"),
    [
        ("google.generate", None),
        ("google.vertex.generate", None),
        ("google.stream", None),
        ("bedrock.converse", None),
        ("bedrock.converse_stream", None),
        ("openai.chat", "azure"),
        ("anthropic.messages", "bedrock"),
    ],
)
async def test_driver_passes_options_to_selected_client(monkeypatch, api, provider):
    from types import SimpleNamespace

    selected = []

    def wrapper(raw, **options):
        async def create(**kwargs):
            selected.append(options)

        def generate(**kwargs):
            selected.append(options)
            return iter(())

        def converse(**kwargs):
            selected.append(options)
            return {"stream": iter(())}

        return SimpleNamespace(
            unwrapped=raw,
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
            messages=SimpleNamespace(create=create),
            responses=SimpleNamespace(create=create),
            models=SimpleNamespace(generate_content=generate, generate_content_stream=generate),
            converse=converse,
            converse_stream=converse,
        )

    for name in ("wrap_openai", "wrap_anthropic", "wrap_google_genai", "wrap_bedrock"):
        monkeypatch.setattr(__import__(__name__), name, wrapper)
    driver = Driver(SimpleNamespace(url="http://localhost"), "test")
    step = {"api": api, "params": {}, "call_options": {"call_purpose": "answer", "byok": False}}
    if provider:
        step["provider"] = provider
    await driver.call(step)
    assert selected[0]["call_purpose"] == "answer"
    assert selected[0]["byok"] is False
    if provider:
        assert selected[0]["provider"] == provider
