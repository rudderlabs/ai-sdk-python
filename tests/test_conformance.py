"""Cross-SDK conformance: run every scenario of spec/fixtures/conformance-v0.2.json.

The fixture is shared byte for byte with the Node.js SDK (@rudderstack/ai); its format is
described next to it in spec/fixtures/FIXTURE-FORMAT.md. Each scenario runs
the real SDKs against the mock server with its exact replies; the emitted events are
normalised and compared with ``expected``.
"""

from __future__ import annotations

import asyncio
import json
import math
import pathlib
import re
import uuid
from typing import Any

import anthropic
import openai
import pytest
from rudderstack.analytics.client import Client

import rudderstack.ai
from conftest import conformance_errors, reset
from rudderstack.ai import ai_context, ai_interaction, ai_task, clear_prices, register_price, track_action
from rudderstack.ai.anthropic import wrap_anthropic
from rudderstack.ai.openai import wrap_openai

FIXTURE = json.loads(
    (pathlib.Path(__file__).resolve().parents[1] / "spec" / "fixtures" / "conformance-v0.2.json").read_text()
)
ROUTES = {"openai.chat": "chat", "openai.responses": "responses", "anthropic.messages": "messages"}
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
        return {"status": reply.get("status", 200), "sse": text}
    return reply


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
        self.interactions: list[rudderstack.ai.Interaction] = []
        self.last_interaction_id: str | None = None

    async def close(self) -> None:
        await self.openai.close()
        await self.anthropic.close()

    async def run(self, steps: list[dict[str, Any]]) -> None:
        for step in steps:
            await getattr(self, f"op_{step['op']}")(step)

    async def op_interaction(self, step: dict[str, Any]) -> None:
        try:
            with ai_interaction(**step.get("options", {})) as interaction:
                self.interactions.append(interaction)
                self.last_interaction_id = interaction.id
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
            async with ai_task(step["task_name"], **step.get("options", {})) as interaction:
                self.interactions.append(interaction)
                self.last_interaction_id = interaction.id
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
        if api == "anthropic.messages.stream":
            async with self.anthropic.messages.stream(**params) as stream:
                async for _ in stream:
                    if first_only:
                        return
                await stream.get_final_message()
            return
        create = {
            "openai.chat": self.openai.chat.completions.create,
            "openai.responses": self.openai.responses.create,
            "anthropic.messages": self.anthropic.messages.create,
        }[api]
        result = await create(**params)
        if params.get("stream"):
            async for _ in result:
                if first_only:
                    break
            await result.close()

    async def op_raise(self, step: dict[str, Any]) -> None:
        raise Exception(step["message"])

    async def op_set_intent(self, step: dict[str, Any]) -> None:
        self.interactions[-1].set_intent(step["value"])

    async def op_set_outcome(self, step: dict[str, Any]) -> None:
        self.interactions[-1].set_outcome(step["value"])

    async def op_end(self, step: dict[str, Any]) -> None:
        self.interactions[-1].end(
            response_text=step.get("response_text"),
            extra_properties=step.get("extra_properties"),
            status=step.get("status"),
        )

    async def op_record_call(self, step: dict[str, Any]) -> None:
        self.interactions[-1].record_call(**{k: v for k, v in step.items() if k != "op"})

    async def op_track_action(self, step: dict[str, Any]) -> None:
        options = dict(step["options"])
        if options.get("interaction_id") == "$last":
            options["interaction_id"] = self.last_interaction_id
        track_action(options.pop("action_type"), **options)

    async def op_register_price(self, step: dict[str, Any]) -> None:
        price = {k: v for k, v in step.items() if k != "op"}
        register_price(price.pop("model"), **price)

    async def op_configure_prices(self, step: dict[str, Any]) -> None:
        rudderstack.ai.configure(prices=step["prices"])

    async def op_clear_prices(self, step: dict[str, Any]) -> None:
        clear_prices()

    async def op_langchain_invoke(self, step: dict[str, Any]) -> None:
        ChatOpenAI = pytest.importorskip("langchain_openai").ChatOpenAI  # absent in the lowest-versions run

        from rudderstack.ai.langchain import RudderStackCallbackHandler

        model = ChatOpenAI(
            model=step["model"], api_key="sk-test", base_url=f"{self.server.url}/v1", max_retries=0
        )
        handler = RudderStackCallbackHandler(**step.get("handler", {}))
        config: dict[str, Any] = {"callbacks": [handler]}
        if "metadata" in step:
            config["metadata"] = step["metadata"]
        if "tags" in step:
            config["tags"] = step["tags"]
        # Sync invoke: langchain-openai caches its async HTTP client across event loops.
        model.invoke(step["input"], config=config)

    async def op_langchain_tool(self, step: dict[str, Any]) -> None:
        from langchain_core.tools import StructuredTool

        from rudderstack.ai.langchain import RudderStackCallbackHandler

        def run() -> str:
            if step.get("fail"):
                raise Exception("tool failed")  # the fixture's plain error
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


def normalise(events: list[dict[str, Any]], *, exact_durations: bool = False) -> list[dict[str, Any]]:
    aliases: dict[str, str] = {}
    counters = {"interaction_id": 0, "conversation_id": 0}

    def alias(key: str, value: Any) -> Any:
        if not isinstance(value, str) or not MINTED[key].match(value):
            return value
        if value not in aliases:
            counters[key] += 1
            aliases[value] = f"${'int' if key == 'interaction_id' else 'conv'}{counters[key]}"
        return aliases[value]

    out = []
    for event in events:
        props = dict(event["properties"])
        for key, kind in ALIASED.items():
            if key in props:
                props[key] = alias(kind, props[key])
        for key in ("latency_ms", "time_to_first_token_ms", "tool_duration_ms", "classifier_duration_ms"):
            if isinstance(props.get(key), int | float) and props[key] >= 0:
                props[key] = "<number>"
        # Measured tool durations vary run to run; span-derived ones are exact.
        if not exact_durations and isinstance(props.get("tool_breakdown"), list):
            props["tool_breakdown"] = [
                {**e, "duration_ms": "<number>"}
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


def differences(actual: Any, expected: Any, path: str = "$") -> list[str]:
    if isinstance(expected, dict) and isinstance(actual, dict):
        diffs = [f"{path}.{k}: missing" for k in expected.keys() - actual.keys()]
        diffs += [f"{path}.{k}: unexpected {actual[k]!r}" for k in actual.keys() - expected.keys()]
        for key in expected.keys() & actual.keys():
            diffs += differences(actual[key], expected[key], f"{path}.{key}")
        return diffs
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [f"{path}: length {len(actual)} != {len(expected)}"]
        return [
            d
            for i, (a, e) in enumerate(zip(actual, expected, strict=True))
            for d in differences(a, e, f"{path}[{i}]")
        ]
    numbers = (int, float)
    if isinstance(expected, numbers) and isinstance(actual, numbers) and not isinstance(expected, bool):
        if not isinstance(actual, bool) and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=0.0):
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


@pytest.mark.parametrize("scenario", FIXTURE["scenarios"], ids=[s["name"] for s in FIXTURE["scenarios"]])
async def test_conformance(server, scenario):
    write_key = f"wk_conf_{uuid.uuid4().hex[:8]}"
    client = Client(write_key=write_key, host=server.url, sync_mode=True, max_retries=0)
    reset()
    config = scenario.get("config", {})
    rudderstack.ai.configure(
        analytics=client,
        capture_content=config.get("capture_content", False),
        emit_llm_calls=config.get("emit_llm_calls", False),
        tool_breakdown=config.get("tool_breakdown", False),
        identity_from_cookies=config.get("identity_from_cookies", True),
        redact=config.get("redact", True),
        event_rules=event_rules(config.get("event_rules")),
        classifier=classifier_config(config),
    )
    for route, replies in scenario.get("replies", {}).items():
        server.script(ROUTES[route], *(to_reply(r) for r in replies))
    driver = Driver(server, write_key)
    try:
        await driver.run(scenario["steps"])
    finally:
        await driver.close()
        reset()
    emitted = [e for e in server.events if e.get("_write_key") == write_key]
    invalid = [(e["event"], errs) for e in emitted if (errs := conformance_errors(e))]
    assert not invalid, invalid
    diffs = differences(normalise(emitted), scenario["expected"])
    assert not diffs, "\n".join(diffs)
