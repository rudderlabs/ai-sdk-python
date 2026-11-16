"""Shared framework lifecycle driver and deterministic spans-off product snapshots.

Run against main with PYTHONPATH pointing at its src directory. Symbolic identities
come from framework inputs, independently of expected emission order.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID

from claude_agent_sdk import (
    AssistantMessage,
    ResultMessage,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.outputs import Generation, LLMResult

import rudderstack.ai as ai
from rudderstack.ai import _core
from rudderstack.ai.claude_agent_sdk import tracked_messages
from rudderstack.ai.langchain import RudderStackCallbackHandler
from rudderstack.ai.openai_agents import RudderStackAgentsTraceProcessor, _Tracking

CASES = json.loads((Path(__file__).parents[1] / "spec/fixtures/integration-spans-v0.1.json").read_text())[
    "scenarios"
]
SUPPORTED = [s for s in CASES if s["integration"] != "vercel-ai-sdk"]


def normalize(value: Any) -> Any:
    """Normalize only the installed wrapper version; clocks and IDs are driver inputs."""
    if isinstance(value, dict):
        return {
            k: "<sdk-version>" if k == "version" and "integration" in value else normalize(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [normalize(v) for v in value]
    return value


async def run(case: Any, capture: bool, *, spans: bool = True) -> dict[str, Any]:
    events: list[Any] = []
    observed: dict[str, str] = {}
    checkpoints: dict[str, Any] = {}
    ai.configure(
        analytics=SimpleNamespace(track=lambda **e: events.append(e), flush=lambda: None),
        emit_spans=spans,
        emit_llm_calls=True,
        capture_content=capture,
        redact=False,
    )
    h = RudderStackCallbackHandler()
    processor = RudderStackAgentsTraceProcessor()
    sdk_spans: dict[str, Any] = {}
    identifiers = {step["run_id"]: UUID(int=index + 1) for index, step in enumerate(case["steps"])}
    starts = {step["run_id"]: step for step in case["steps"] if step["kind"] == "start"}
    usage = {"input_tokens": 2, "output_tokens": 1}
    claude_messages: list[Any] = []
    with ai.ai_interaction(
        user_id="u", interaction_id="fixture-interaction", conversation_id="fixture-conversation"
    ):
        tracking = _Tracking("private", None, {}) if case["integration"] == "openai-agents" else None
        if tracking:
            tracking.enter()
        try:
            for index, step in enumerate(case["steps"]):
                rid, parent, op = step["run_id"], step.get("parent_run_id"), step.get("operation")
                name = f"{step.get('name')}:{rid}" if spans else step.get("name")
                model = f"fixture-model-{rid}" if spans else "m"
                if spans and step["kind"] == "start":
                    span_name = name
                    if case["integration"] == "langchain":
                        span_name = (
                            f"chat {model}" if op == "chat" else "retrieval" if op == "retrieval" else name
                        )
                    elif case["integration"] == "claude-agent-sdk":
                        span_name = f"chat {model}" if op == "chat" else name if parent else "Claude query"
                    if span_name in observed:
                        raise AssertionError(f"ambiguous framework identity: {span_name}")
                    observed[span_name] = rid
                if case["integration"] == "langchain":
                    kw = {"run_id": identifiers[rid], "parent_run_id": identifiers.get(parent)}
                    if step["kind"] == "start":
                        if op == "invoke_agent":
                            h.on_chain_start({}, {"input": "private"}, name=name, **kw)
                        elif op == "retrieval":
                            h.on_retriever_start({}, "private", **kw)
                        elif op == "execute_tool":
                            h.on_tool_start({"name": name}, '{"query":"private"}', **kw)
                        else:
                            h.on_chat_model_start(
                                {},
                                [[HumanMessage("private")]],
                                invocation_params={"model": model},
                                metadata={"ls_provider": "openai"},
                                **kw,
                            )
                    elif step["kind"] == "token":
                        h.on_llm_new_token("private", **kw)
                    else:
                        op = starts[rid]["operation"]
                        if op == "invoke_agent":
                            h.on_chain_end("private", **kw)
                        elif op == "retrieval":
                            h.on_retriever_end([{"page_content": "private"}], **kw)
                        elif op == "execute_tool":
                            output = (
                                ToolMessage(content="private", tool_call_id=rid, status="error")
                                if step.get("tool_status_error")
                                else "private"
                            )
                            h.on_tool_end(output, **kw)
                        else:
                            h.on_llm_end(
                                LLMResult(
                                    generations=[[Generation(text="private")]],
                                    llm_output={"token_usage": {"prompt_tokens": 2, "completion_tokens": 1}},
                                ),
                                **kw,
                            )
                elif case["integration"] == "openai-agents":
                    if step["kind"] == "start":
                        kind = (
                            "generation"
                            if op == "chat"
                            else "function"
                            if op == "execute_tool"
                            else "handoff"
                            if step["name"] == "handoff"
                            else "agent"
                        )
                        sdk = SimpleNamespace(
                            span_id=rid,
                            parent_id=parent,
                            trace_id="sdk-trace",
                            started_at=None,
                            ended_at=None,
                            error=None,
                            span_data=SimpleNamespace(
                                type=kind,
                                name=name,
                                model="m",
                                input=["private"],
                                output=[{"id": f"response-{rid}", "model": "m", "usage": usage}],
                                usage=usage,
                            ),
                        )
                        sdk_spans[rid] = sdk
                        processor.on_span_start(sdk)
                    else:
                        processor.on_span_end(sdk_spans[rid])
                else:
                    if step["kind"] == "start" and op == "chat":
                        claude_messages.append(
                            AssistantMessage(
                                content=[TextBlock("private")],
                                model=model,
                                message_id=rid,
                                usage=usage,
                                parent_tool_use_id=None if parent == "root" else parent,
                            )
                        )
                    elif step["kind"] == "start" and parent:
                        mid = "model" if parent == "root" else "sub-model"
                        claude_messages.append(
                            AssistantMessage(
                                content=[
                                    ToolUseBlock(
                                        id=rid,
                                        name=step["name"] if op == "invoke_agent" else name,
                                        input={
                                            "subagent_type": name if spans else "worker",
                                            "prompt": "private",
                                        },
                                    )
                                ],
                                model=f"fixture-model-{mid}" if spans else "m",
                                message_id=mid,
                                usage=usage,
                                parent_tool_use_id=None if parent == "root" else parent,
                            )
                        )
                    elif step["kind"] == "end" and rid != "root":
                        if starts[rid]["operation"] != "chat":
                            claude_messages.append(
                                UserMessage(
                                    content=[ToolResultBlock(tool_use_id=rid, content="private")],
                                    parent_tool_use_id=None
                                    if starts[rid]["parent_run_id"] == "root"
                                    else starts[rid]["parent_run_id"],
                                )
                            )
                    elif step["kind"] == "end" and rid == "root":
                        claude_messages.append(
                            ResultMessage(
                                subtype="success",
                                is_error=False,
                                session_id="session",
                                result="private",
                                usage=usage,
                                num_turns=2,
                                total_cost_usd=0,
                                duration_ms=0,
                                duration_api_ms=0,
                                model_usage={},
                            )
                        )
                checkpoints[f"step{index}"] = normalize(json.loads(json.dumps(events, default=str)))
            if claude_messages:

                async def messages() -> Any:
                    for message in claude_messages:
                        yield message

                async for _ in tracked_messages(messages()):
                    pass
            checkpoints["before_end"] = normalize(json.loads(json.dumps(events, default=str)))
        finally:
            if tracking:
                tracking.exit()
                tracking.finish(SimpleNamespace(final_output="private", interruptions=[]))
                processor.on_trace_end(SimpleNamespace(trace_id="sdk-trace"))
    checkpoints["before_flush"] = normalize(json.loads(json.dumps(events, default=str)))
    ai.flush()
    checkpoints["after_flush"] = normalize(json.loads(json.dumps(events, default=str)))
    if not spans:
        return checkpoints
    emitted = [e for e in events if e["event"] == "ai_otel_span"]
    return {"events": emitted, "observed": observed}


def mapped(result: Any, case: Any, *, swap: bool = False) -> list[Any]:
    """Map by observed framework identity, never by the expected list's position."""
    emitted = list(result["events"])
    if swap:
        siblings = [
            i for i, e in enumerate(emitted) if e["properties"]["gen_ai"]["operation_name"] == "execute_tool"
        ]
        if len(siblings) >= 2:
            first, second = siblings[:2]
            emitted[first], emitted[second] = emitted[second], emitted[first]
    ids = {e["properties"]["span_id"]: result["observed"][e["properties"]["span_name"]] for e in emitted}
    expected = {s["run_id"]: s for s in case["expected_spans"]}
    return [
        {
            "run_id": ids[e["properties"]["span_id"]],
            "parent_run_id": ids[e["properties"]["parent_span_id"]]
            if e["properties"].get("parent_span_id")
            else None,
            "operation": e["properties"]["gen_ai"]["operation_name"],
            **(
                {"status_code": e["properties"]["status_code"]}
                if "status_code" in expected[ids[e["properties"]["span_id"]]]
                else {}
            ),
        }
        for e in emitted
    ]


@contextlib.contextmanager
def deterministic() -> Any:
    """Fix all SDK clocks/IDs without changing asyncio's event-loop clock."""
    from unittest.mock import patch

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            return cls.fromtimestamp(100, tz)

    counter = iter(range(1, 10000))
    with (
        patch.object(_core, "datetime", FixedDatetime),
        patch.object(_core.time, "time", return_value=100.0),
        patch.object(_core.time, "perf_counter", return_value=100.0),
        patch.object(_core.time, "monotonic", return_value=100.0),
        patch.object(_core.time, "time_ns", return_value=100_000_000_000),
        patch.object(_core.time, "monotonic_ns", return_value=100_000_000_000),
        patch.object(_core, "_new_id", side_effect=lambda: str(UUID(int=next(counter)))),
    ):
        yield


async def matrix() -> Any:
    results = {}
    for case in SUPPORTED:
        for capture in (False, True):
            with deterministic():
                results[f"{case['name']}/capture={capture}"] = await run(case, capture, spans=False)
    return results


if __name__ == "__main__":
    sys.stdout.write(json.dumps(asyncio.run(matrix()), sort_keys=True, default=str) + "\n")
