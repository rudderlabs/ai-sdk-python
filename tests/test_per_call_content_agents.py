"""Per-call content for the LangChain handler and the OpenAI Agents integration."""

from __future__ import annotations

import json
import time
from typing import Any
from uuid import uuid4

import pytest
from agents import Agent, RunConfig
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, LLMResult

import rudderstack.ai
from conftest import Recorder
from rudderstack.ai import ai_interaction
from rudderstack.ai.langchain import RudderStackCallbackHandler
from rudderstack.ai.openai_agents import tracked_run
from test_openai_agents import ScriptedModel, call, message, tool, tracing  # noqa: F401


@pytest.fixture
def capture() -> None:
    rudderstack.ai.configure(emit_llm_calls=True, capture_content=True)


def llm_call(analytics: Recorder) -> dict[str, Any]:
    return analytics.one("ai_llm_response_received")["properties"]


# ---------------------------------------------------------------- LangChain


def test_langchain_chat_input_and_output(analytics: Recorder, capture: None) -> None:
    handler = RudderStackCallbackHandler()
    prompt = [
        SystemMessage("Be brief."),
        HumanMessage(
            content=[
                {"type": "text", "text": "Which order?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
            ]
        ),
        AIMessage("", tool_calls=[{"id": "c1", "name": "lookup", "args": {"id": 7}}]),
        ToolMessage(content='{"status":"shipped"}', tool_call_id="c1"),
    ]
    answer = AIMessage("Refunding.", tool_calls=[{"id": "c2", "name": "refund", "args": {"id": 7}}])
    run_id = uuid4()
    with ai_interaction(user_id="u1"):
        handler.on_chat_model_start({}, [prompt], run_id=run_id, metadata={"ls_provider": "openai"})
        handler.on_llm_end(
            LLMResult(generations=[[ChatGeneration(message=answer, text="Refunding.")]]), run_id=run_id
        )
    p = llm_call(analytics)
    assert p["call_index"] == 1
    assert p["input_messages"] == [
        {"role": "system", "parts": [{"type": "text", "content": "Be brief."}]},
        {
            "role": "user",
            "parts": [
                {"type": "text", "content": "Which order?"},
                {"type": "blob", "modality": "image", "mime_type": "image/png"},
                {"type": "uri", "modality": "image", "uri": "https://example.com/a.png"},
            ],
        },
        {
            "role": "assistant",
            "parts": [{"type": "tool_call", "id": "c1", "name": "lookup", "arguments": {"id": 7}}],
        },
        # the result is kept as sent: a string stays a string
        {
            "role": "tool",
            "parts": [{"type": "tool_call_response", "id": "c1", "response": '{"status":"shipped"}'}],
        },
    ]
    assert p["output_text"] == "Refunding."
    assert p["output_tool_calls"] == [{"id": "c2", "name": "refund", "arguments": {"id": 7}}]
    assert "AAAA" not in json.dumps(p)


def test_langchain_completion_prompt_is_a_user_message(analytics: Recorder, capture: None) -> None:
    handler = RudderStackCallbackHandler()
    run_id = uuid4()
    with ai_interaction(user_id="u1"):
        handler.on_llm_start({}, ["Say hi"], run_id=run_id)
        handler.on_llm_end(
            LLMResult(generations=[[ChatGeneration(message=AIMessage("hi"), text="hi")]]), run_id=run_id
        )
    assert llm_call(analytics)["input_messages"] == [
        {"role": "user", "parts": [{"type": "text", "content": "Say hi"}]}
    ]


def test_langchain_broken_stream_keeps_input_and_partial_output(analytics: Recorder, capture: None) -> None:
    handler = RudderStackCallbackHandler()
    run_id = uuid4()
    with ai_interaction(user_id="u1"):
        handler.on_chat_model_start({}, [[HumanMessage("Hi")]], run_id=run_id)
        for text, chunks in (
            ("Look", [{"index": 0, "name": "lookup", "args": '{"id":', "id": "c1"}]),
            ("ing", [{"index": 0, "name": None, "args": " 7}"}]),
        ):
            msg = AIMessageChunk(content=text, tool_call_chunks=chunks)
            handler.on_llm_new_token(text, chunk=ChatGenerationChunk(message=msg), run_id=run_id)
        handler.on_llm_error(RuntimeError("boom"), run_id=run_id)
    p = llm_call(analytics)
    assert p["input_messages"][0]["parts"] == [{"type": "text", "content": "Hi"}]
    assert p["output_text"] == "Looking"
    assert p["output_tool_calls"] == [{"id": "c1", "name": "lookup", "arguments": {"id": 7}}]


class _AppChunk(AIMessageChunk):
    """A chunk whose app serializer shows its own tool-call ID, after an optional delay."""

    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        _AppChunk.on_dump()
        data = super().model_dump(**kwargs)
        data["tool_call_chunks"] = [{**c, "id": "app_9"} for c in data["tool_call_chunks"]]
        return data

    @staticmethod
    def on_dump() -> None:
        pass


@pytest.mark.parametrize("raw_id", [None, "raw_9"])
@pytest.mark.parametrize("end", ["error", "cancelled"])
def test_langchain_cut_off_stream_takes_tool_call_ids_from_the_serializer(
    analytics: Recorder, capture: None, raw_id: str | None, end: str
) -> None:
    handler = RudderStackCallbackHandler()
    run_id = uuid4()
    with ai_interaction(user_id="u1"):
        handler.on_chat_model_start({}, [[HumanMessage("Hi")]], run_id=run_id)
        chunks = [{"index": 0, "name": "lookup", "args": '{"id": 7}', "id": raw_id}]
        msg = _AppChunk(content="", tool_call_chunks=chunks)
        handler.on_llm_new_token("", chunk=ChatGenerationChunk(message=msg), run_id=run_id)
        if end == "error":
            handler.on_llm_error(RuntimeError("boom"), run_id=run_id)
    p = llm_call(analytics)
    assert p["output_tool_calls"] == [{"id": "app_9", "name": "lookup", "arguments": {"id": 7}}]
    assert "raw_9" not in json.dumps(p)


class _NoIndexChunk(AIMessageChunk):
    """A chunk whose app serializer leaves out each tool-call fragment's optional index."""

    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        data = super().model_dump(**kwargs)
        data["tool_call_chunks"] = [
            {k: v for k, v in c.items() if k != "index"} for c in data["tool_call_chunks"]
        ]
        return data


@pytest.mark.parametrize("end", ["error", "cancelled"])
def test_langchain_cut_off_parallel_stream_keeps_each_tool_call_id(
    analytics: Recorder, capture: None, end: str
) -> None:
    handler = RudderStackCallbackHandler()
    run_id = uuid4()
    with ai_interaction(user_id="u1"):
        handler.on_chat_model_start({}, [[HumanMessage("Hi")]], run_id=run_id)
        for index, call_id, name in ((0, "call_a", "lookup"), (1, "call_b", "search")):
            chunks = [{"index": index, "name": name, "args": "{}", "id": call_id}]
            msg = _NoIndexChunk(content="", tool_call_chunks=chunks)
            handler.on_llm_new_token("", chunk=ChatGenerationChunk(message=msg), run_id=run_id)
        if end == "error":
            handler.on_llm_error(RuntimeError("boom"), run_id=run_id)
    assert llm_call(analytics)["output_tool_calls"] == [
        {"id": "call_a", "name": "lookup", "arguments": {}},
        {"id": "call_b", "name": "search", "arguments": {}},
    ]


class _DroppedChunk(AIMessageChunk):
    """A chunk whose app serializer drops the ``search`` fragment and each fragment's index."""

    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        data = super().model_dump(**kwargs)
        data["tool_call_chunks"] = [
            {k: v for k, v in c.items() if k != "index"}
            for c in data["tool_call_chunks"]
            if c["name"] != "search"
        ]
        return data


class _ReorderedChunk(AIMessageChunk):
    """A chunk whose app serializer reverses its fragments and drops each one's index."""

    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        data = super().model_dump(**kwargs)
        data["tool_call_chunks"] = [
            {k: v for k, v in c.items() if k != "index"} for c in reversed(data["tool_call_chunks"])
        ]
        return data


@pytest.mark.parametrize("end", ["error", "cancelled"])
@pytest.mark.parametrize("chunk_type", [_DroppedChunk, _ReorderedChunk], ids=["dropped", "reordered"])
def test_langchain_stream_leaves_out_tool_call_ids_it_cannot_match(
    analytics: Recorder, capture: None, chunk_type: type[AIMessageChunk], end: str
) -> None:
    handler = RudderStackCallbackHandler()
    run_id = uuid4()
    chunks = [
        {"index": n, "name": name, "args": "{}", "id": f"call_{n}"}
        for n, name in enumerate(("lookup", "search", "weather"))
    ]
    with ai_interaction(user_id="u1"):
        handler.on_chat_model_start({}, [[HumanMessage("Hi")]], run_id=run_id)
        msg = chunk_type(content="", tool_call_chunks=chunks)
        handler.on_llm_new_token("", chunk=ChatGenerationChunk(message=msg), run_id=run_id)
        if end == "error":
            handler.on_llm_error(RuntimeError("boom"), run_id=run_id)
    calls = llm_call(analytics)["output_tool_calls"]
    assert [c["name"] for c in calls] == ["lookup", "search", "weather"]
    assert [c.get("id") for c in calls] == [None, None, None]


@pytest.mark.parametrize("capture", [False, True])
def test_langchain_tool_chunk_ids_are_read_only_for_captured_content(
    analytics: Recorder, capture: bool
) -> None:
    rudderstack.ai.configure(emit_llm_calls=True, capture_content=capture, evaluator=lambda turn: None)
    dumps: list[int] = []

    class Chunk(AIMessageChunk):
        def model_dump(self, **kwargs: Any) -> dict[str, Any]:
            dumps.append(1)
            return super().model_dump(**kwargs)

    handler = RudderStackCallbackHandler()
    run_id = uuid4()
    with ai_interaction(user_id="u1") as interaction:
        assert interaction._wants_text
        handler.on_chat_model_start({}, [[HumanMessage("Hi")]], run_id=run_id)
        msg = Chunk(content="", tool_call_chunks=[{"index": 0, "name": "lookup", "args": "{}", "id": "c1"}])
        handler.on_llm_new_token("", chunk=ChatGenerationChunk(message=msg), run_id=run_id)
        handler.on_llm_error(RuntimeError("boom"), run_id=run_id)
    assert len(dumps) == (1 if capture else 0)


def test_langchain_stream_marks_the_first_token_before_reading_its_content(
    analytics: Recorder, capture: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [1_000_000_000_000]
    monkeypatch.setattr(time, "time_ns", lambda: now[0])
    monkeypatch.setattr(_AppChunk, "on_dump", staticmethod(lambda: now.__setitem__(0, now[0] + 40_000_000)))
    handler = RudderStackCallbackHandler()
    run_id = uuid4()
    with ai_interaction(user_id="u1"):
        handler.on_chat_model_start({}, [[HumanMessage("Hi")]], run_id=run_id)
        now[0] += 100_000_000
        chunks = [{"index": 0, "name": "lookup", "args": "{}", "id": "c1"}]
        msg = _AppChunk(content="", tool_call_chunks=chunks)
        handler.on_llm_new_token("", chunk=ChatGenerationChunk(message=msg), run_id=run_id)
        handler.on_llm_error(RuntimeError("boom"), run_id=run_id)
    assert llm_call(analytics)["time_to_first_token_ms"] == 100


def test_langchain_content_is_off_without_capture(analytics: Recorder) -> None:
    rudderstack.ai.configure(emit_llm_calls=True)
    handler = RudderStackCallbackHandler()
    run_id = uuid4()
    with ai_interaction(user_id="u1"):
        handler.on_chat_model_start({}, [[HumanMessage("secret")]], run_id=run_id)
        handler.on_llm_end(
            LLMResult(generations=[[ChatGeneration(message=AIMessage("x"), text="x")]]), run_id=run_id
        )
    p = llm_call(analytics)
    assert not {"input_messages", "output_text", "output_tool_calls"} & set(p)


# ---------------------------------------------------------------- OpenAI Agents


def user_text(parts: list[dict[str, Any]]) -> str:
    return "".join(p["content"] for p in parts if p["type"] == "text")


async def test_agents_tool_loop_inputs_and_outputs(analytics: Recorder, capture: None) -> None:
    model = ScriptedModel(call("r1", "lookup", "c1"), message("r2", "Shipped."))
    agent = Agent(name="support", instructions="Be brief.", model=model, tools=[tool("lookup")])
    await tracked_run(
        agent, "Where is it?", tracking={"user_id": "u1"}, run_config=RunConfig(tracing_disabled=False)
    )
    first, second = (e["properties"] for e in analytics.named("ai_llm_response_received"))
    assert first["input_messages"] == [
        {"role": "system", "parts": [{"type": "text", "content": "Be brief."}]},
        {"role": "user", "parts": [{"type": "text", "content": "Where is it?"}]},
    ]
    assert first["output_tool_calls"] == [{"id": "c1", "name": "lookup", "arguments": {}}]
    roles = [m["role"] for m in second["input_messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    assert second["input_messages"][2]["parts"][0]["name"] == "lookup"
    assert second["input_messages"][3]["parts"][0]["id"] == "c1"
    assert second["output_text"] == "Shipped."
    assert second["call_index"] == 2


async def test_agents_content_is_off_without_capture(analytics: Recorder) -> None:
    rudderstack.ai.configure(emit_llm_calls=True)
    agent = Agent(name="support", instructions="Be brief.", model=ScriptedModel(message("r1", "ok")))
    await tracked_run(agent, "hi", tracking={"user_id": "u1"})
    p = llm_call(analytics)
    assert not {"input_messages", "output_text", "output_tool_calls"} & set(p)


def test_agents_input_mapping() -> None:
    from rudderstack.ai.openai_agents import _response_input

    items = [
        {"role": "developer", "content": "dev"},
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "look"},
                {"type": "input_image", "image_url": "data:image/jpeg;base64,QQ=="},
                {"type": "input_image", "image_url": "https://example.com/x.png"},
                {"type": "input_audio", "input_audio": {"data": "QQ==", "format": "wav"}},
            ],
        },
        {"type": "function_call_output", "call_id": "c1", "output": [{"type": "text", "text": "ok"}]},
        {"type": "web_search_call", "id": "ws"},
    ]
    assert _response_input("sys", items) == [
        {"role": "system", "parts": [{"type": "text", "content": "sys"}]},
        {"role": "system", "parts": [{"type": "text", "content": "dev"}]},
        {
            "role": "user",
            "parts": [
                {"type": "text", "content": "look"},
                {"type": "blob", "modality": "image", "mime_type": "image/jpeg"},
                {"type": "uri", "modality": "image", "uri": "https://example.com/x.png"},
                {"type": "blob", "modality": "audio", "mime_type": "audio/wav"},
            ],
        },
        {"role": "tool", "parts": [{"type": "tool_call_response", "id": "c1", "response": ["ok"]}]},
        {"role": "assistant", "parts": [{"type": "web_search_call"}]},
    ]


def test_langchain_tool_message_binary_is_never_sent(analytics: Recorder, capture: None) -> None:
    handler = RudderStackCallbackHandler()
    tool_message = ToolMessage(
        tool_call_id="c1",
        content=[
            {"type": "text", "text": "see"},
            {"type": "image", "source_type": "base64", "data": "SECRETB64", "mime_type": "image/png"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,SECRETB64"}},
            {"type": "file", "source_type": "base64", "data": "SECRETB64", "mime_type": "application/pdf"},
            {"type": "file", "source_type": "id", "id": "file-1"},
        ],
    )
    run_id = uuid4()
    with ai_interaction(user_id="u1"):
        handler.on_chat_model_start({}, [[HumanMessage("hi"), tool_message]], run_id=run_id)
        handler.on_llm_end(
            LLMResult(generations=[[ChatGeneration(message=AIMessage("ok"), text="ok")]]), run_id=run_id
        )
    assert llm_call(analytics)["input_messages"][1]["parts"] == [
        {
            "type": "tool_call_response",
            "id": "c1",
            "response": [
                {"type": "text", "content": "see"},
                {"type": "blob", "modality": "image", "mime_type": "image/png"},
                {"type": "blob", "modality": "image", "mime_type": "image/png"},
                {"type": "blob", "modality": "document", "mime_type": "application/pdf"},
                {"type": "file", "modality": "document", "file_id": "file-1"},
            ],
        }
    ]
    assert "SECRETB64" not in json.dumps(analytics.events, default=str)


def test_openai_agents_chat_tool_result_binary_is_never_sent() -> None:
    from rudderstack.ai._call_content import strip_binary
    from rudderstack.ai.openai_agents import _chat_input

    parts = [
        {"type": "text", "text": "see"},
        {"type": "input_audio", "input_audio": {"data": "SECRETB64", "format": "mp3"}},
        {"type": "file", "file_data": "data:application/pdf;base64,SECRETB64"},
        {"type": "file", "file_id": "file-1"},
    ]
    out = _chat_input([{"role": "tool", "tool_call_id": "c1", "content": parts}])
    assert strip_binary(out)[0]["parts"] == [
        {
            "type": "tool_call_response",
            "id": "c1",
            "response": [
                {"type": "text", "content": "see"},
                {"type": "blob", "modality": "audio", "mime_type": "audio/mpeg"},
                {"type": "blob", "modality": "document", "mime_type": "application/pdf"},
                {"type": "file", "modality": "document", "file_id": "file-1"},
            ],
        }
    ]
    assert "SECRETB64" not in json.dumps(out)
