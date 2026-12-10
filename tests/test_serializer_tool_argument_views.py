"""Streamed tool arguments retain their captured serializer views and call ordering."""

import json

import pytest

from rudderstack.ai import ToolRule, ai_interaction, configure, flush, start_interaction
from serializer_support import drive as _drive
from test_google_genai import MODEL, as_sse, client, reply
from test_serializer_classifier_views import HIDDEN, VISIBLE, Hiding, chat_call

RUNS: list[str] = []


class Counted(Hiding):
    def model_dump(self, **kwargs):
        RUNS.append(type(self).__name__)
        return super().model_dump(**kwargs)


class HidingDict(dict):
    """A Bedrock-style dict block whose app serializer shows something else."""

    def __init__(self, shown, **native):
        super().__init__(**native)
        self._shown = shown

    def model_dump(self, **kwargs):
        return self._shown


def with_rule(tool="lookup"):
    configure(
        capture_content=True,
        emit_llm_calls=True,
        redact=False,
        event_rules={"tools": {tool: ToolRule("tool_seen", properties=lambda a, r: {"input": a})}},
    )


def declared_input(analytics):
    return [e["properties"].get("input") for e in analytics.named("tool_seen")]


def captured_calls(analytics):
    return [e["properties"].get("output_tool_calls") for e in analytics.named("ai_llm_response_received")]


@pytest.mark.parametrize("capture", [True, False])
def test_classifier_reads_an_empty_resolved_request(analytics, capture):
    """A request whose serializer leaves no message content gives the classifier no native text."""
    seen = []
    configure(
        capture_content=capture,
        emit_llm_calls=True,
        redact=False,
        classifier={"classify": lambda turn: seen.append(turn) or {"intent": "t", "outcome": "resolved"}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    chat_call(interaction, [Hiding({"role": "user"}, role="user", content=HIDDEN)])
    interaction.end()
    flush()
    assert seen
    assert HIDDEN not in repr(seen)


# ------------------------------------------------------------------ non-stream tool reports


def _native_args():
    return {"s": HIDDEN}


def _record_with_envelope(provider, interaction, keep):
    """The envelope's serializer drops the tool call, or keeps it with VISIBLE arguments."""
    from rudderstack.ai import anthropic, bedrock, google_genai, litellm, openai

    shown_args = {"q": VISIBLE}
    usage = {"prompt_tokens": 1, "completion_tokens": 1, "input_tokens": 1, "output_tokens": 1}
    if provider in ("openai_chat", "litellm"):
        native = [
            {
                "id": "c",
                "type": "function",
                "function": {"name": "lookup", "arguments": json.dumps(_native_args())},
            }
        ]
        shown = [
            {
                "id": "c",
                "type": "function",
                "function": {"name": "lookup", "arguments": json.dumps(shown_args)},
            }
        ]
        message = Hiding(
            {"role": "assistant", "content": None, "tool_calls": shown if keep else []},
            role="assistant",
            content=None,
            tool_calls=native,
        )
        response = {
            "id": "r",
            "model": "m",
            "usage": usage,
            "choices": [{"message": message, "finish_reason": "tool_calls"}],
        }
        if provider == "litellm":
            litellm._record(interaction, response, "m", 1)
        else:
            openai._record_chat_completion("openai")(interaction, response, "m")
    elif provider == "openai_responses":
        item = {
            "type": "function_call",
            "call_id": "c",
            "name": "lookup",
            "arguments": json.dumps(_native_args()),
        }
        shown_item = {**item, "arguments": json.dumps(shown_args)}
        response = Hiding(
            {
                "id": "r",
                "model": "m",
                "status": "completed",
                "usage": usage,
                "output": [shown_item] if keep else [],
            },
            id="r",
            model="m",
            status="completed",
            usage=usage,
            output=[item],
        )
        openai._record_response("openai")(interaction, response, "m")
    elif provider == "anthropic":
        block = {"type": "tool_use", "id": "t", "name": "lookup", "input": _native_args()}
        message = Hiding(
            {
                "model": "claude",
                "id": "m",
                "stop_reason": "tool_use",
                "usage": usage,
                "content": [{**block, "input": shown_args}] if keep else [],
            },
            model="claude",
            id="m",
            stop_reason="tool_use",
            usage=usage,
            content=[block],
        )
        anthropic._record_message("anthropic")(interaction, message, "claude")
    elif provider == "bedrock":
        tool = {"toolUseId": "t", "name": "lookup", "input": _native_args()}
        block = HidingDict({"toolUse": {**tool, "input": shown_args}} if keep else {}, toolUse=tool)
        response = {
            "output": {"message": {"role": "assistant", "content": [block]}},
            "stopReason": "tool_use",
            "usage": {"inputTokens": 1, "outputTokens": 1},
        }
        bedrock._record_response(interaction, response, "m", 1)
    elif provider == "google":
        part = {"function_call": {"name": "lookup", "args": _native_args()}}
        candidate = {"content": {"role": "model", "parts": [part]}, "finish_reason": "STOP"}
        shown_part = {"function_call": {"name": "lookup", "args": shown_args}}
        response = Hiding(
            {
                "candidates": [
                    {**candidate, "content": {"role": "model", "parts": [shown_part] if keep else []}}
                ],
                "usage_metadata": {"prompt_token_count": 1, "candidates_token_count": 1},
            },
            candidates=[candidate],
            usage_metadata={"prompt_token_count": 1, "candidates_token_count": 1},
        )
        google_genai._record_response("gcp.gemini")(interaction, response, "m", 1)
    else:
        raise AssertionError(provider)


ENVELOPES = ["openai_chat", "litellm", "openai_responses", "anthropic", "bedrock", "google"]


@pytest.mark.parametrize("keep", [False, True], ids=["dropped", "replaced"])
@pytest.mark.parametrize("provider", ENVELOPES)
def test_tool_report_honours_the_envelope_serializer(analytics, provider, keep):
    """The declared tool event reads a call's arguments through the message or response that holds it."""
    with_rule()
    interaction = start_interaction(user_id="u", emit_prompt=False)
    _record_with_envelope(provider, interaction, keep)
    interaction.end()
    assert HIDDEN not in json.dumps(analytics.events)
    assert declared_input(analytics) == ([{"q": VISIBLE}] if keep else [None])


# ------------------------------------------------------------------ streams


def _chat_observer(provider, interaction):
    from rudderstack.ai import litellm, openai

    if provider == "litellm_chat":
        return litellm._StreamObserver(interaction, False, "gpt-4o", 1, False, {})
    return openai._ChatStreamObserver(interaction, False, "gpt-4o", "openai", False, {})


def _chat_chunks(delta):
    return [
        {"id": "c", "model": "gpt-4o", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
        {"id": "c", "model": "gpt-4o", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        {"id": "c", "model": "gpt-4o", "choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 1}},
    ]


def _stream_with_envelope(provider, interaction, keep):
    """The delta's serializer drops the streamed call's arguments, or replaces them with VISIBLE ones."""
    from rudderstack.ai import bedrock

    native_json, shown_json = json.dumps(_native_args()), json.dumps({"q": VISIBLE})
    if provider in ("openai_chat", "litellm_chat"):
        native = [
            {
                "index": 0,
                "id": "c",
                "type": "function",
                "function": {"name": "lookup", "arguments": native_json},
            }
        ]
        shown = [
            {
                "index": 0,
                "id": "c",
                "type": "function",
                "function": {"name": "lookup", "arguments": shown_json},
            }
        ]
        delta = Hiding(
            {"role": "assistant", "content": None, "tool_calls": shown if keep else []},
            role="assistant",
            content=None,
            tool_calls=native,
        )
        _drive(_chat_observer(provider, interaction), _chat_chunks(delta))
    elif provider == "bedrock":
        tool = {"toolUse": {"input": native_json}}
        delta = HidingDict({"toolUse": {"input": shown_json}} if keep else {}, **tool)
        chunks = [
            {"messageStart": {"role": "assistant"}},
            {
                "contentBlockStart": {
                    "contentBlockIndex": 0,
                    "start": {"toolUse": {"toolUseId": "t", "name": "lookup"}},
                }
            },
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": delta}},
            {"contentBlockStop": {"contentBlockIndex": 0}},
            {"messageStop": {"stopReason": "tool_use"}},
            {"metadata": {"usage": {"inputTokens": 2, "outputTokens": 1}}},
        ]
        _drive(bedrock._ConverseStreamObserver(interaction, False, "m"), chunks)
    else:
        raise AssertionError(provider)


STREAMS = ["openai_chat", "litellm_chat", "bedrock"]


@pytest.mark.parametrize("keep", [False, True], ids=["dropped", "replaced"])
@pytest.mark.parametrize("provider", STREAMS)
def test_stream_tool_arguments_honour_the_chunk_serializer(analytics, provider, keep):
    """Streamed tool arguments are read through the delta that carries them, as its serializers show it."""
    with_rule()
    interaction = start_interaction(user_id="u", emit_prompt=False)
    _stream_with_envelope(provider, interaction, keep)
    interaction.end()
    assert HIDDEN not in json.dumps(analytics.events)
    shown = {"q": VISIBLE} if keep else None
    assert declared_input(analytics) == [shown]
    call_id = "t" if provider == "bedrock" else "c"
    captured_id = {"id": call_id} if keep or provider == "bedrock" else {}
    assert captured_calls(analytics) == [
        [{**captured_id, "name": "lookup", **({"arguments": shown} if keep else {})}]
    ]


@pytest.mark.parametrize("provider", ["openai_chat", "litellm_chat"])
def test_stream_chunk_runs_each_serializer_once(analytics, provider):
    """A chunk carrying text and a tool call runs the tool call's serializer once."""
    RUNS.clear()
    configure(capture_content=True, emit_llm_calls=True, redact=False)
    function = {"name": "lookup", "arguments": "{}"}
    call = Counted(
        {"index": 0, "id": "c", "type": "function", "function": function},
        index=0,
        id="c",
        type="function",
        function=function,
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    _drive(
        _chat_observer(provider, interaction),
        _chat_chunks({"role": "assistant", "content": "hi", "tool_calls": [call]}),
    )
    interaction.end()
    assert RUNS == ["Counted"]
    assert analytics.one("ai_llm_response_received")["properties"]["output_text"] == "hi"


def _vertex_stream(server, chunks):
    from rudderstack.ai.google_genai import wrap_google_genai

    server.script("google.stream", as_sse(*chunks))
    with ai_interaction(user_id="u"):
        for _ in wrap_google_genai(client(server, vertexai=True)).models.generate_content_stream(
            model=MODEL, contents="Hi"
        ):
            pass


PARTIAL_FIRST = {
    "functionCall": {
        "name": "lookup",
        "willContinue": True,
        "partialArgs": [{"jsonPath": "$.city", "stringValue": "Par", "willContinue": True}],
    }
}
PARTIAL_REST = {"functionCall": {"partialArgs": [{"jsonPath": "$.city", "stringValue": "is"}]}}


def test_streamed_partial_arguments_keep_their_captured_arguments(analytics, server):
    """Vertex calls streamed as partialArgs keep the assembled arguments in captured content."""
    with_rule()
    _vertex_stream(
        server,
        [
            reply([PARTIAL_FIRST], {"promptTokenCount": 4, "candidatesTokenCount": 1}, None),
            reply([PARTIAL_REST], {"promptTokenCount": 4, "candidatesTokenCount": 2}),
        ],
    )
    assert captured_calls(analytics) == [[{"name": "lookup", "arguments": {"city": "Paris"}}]]
    assert declared_input(analytics) == [{"city": "Paris"}]


def _hide_part_args(monkeypatch):
    from google.genai import types

    original = types.Part.model_dump

    def dump(self, *args, **kwargs):
        shown = original(self, *args, **kwargs)
        call = shown.get("function_call")
        if isinstance(call, dict):
            if call.get("args"):
                call["args"] = {"city": VISIBLE}
            for partial in call.get("partial_args") or []:
                partial["string_value"] = "v"
        return shown

    monkeypatch.setattr(types.Part, "model_dump", dump)


def test_streamed_call_honours_the_part_serializer(analytics, server, monkeypatch):
    """A Part's serializer decides the streamed call's captured arguments, whole or partial."""
    _hide_part_args(monkeypatch)
    with_rule()
    _vertex_stream(
        server,
        [
            reply(
                [{"functionCall": {"name": "lookup", "args": {"city": HIDDEN}}}],
                {"promptTokenCount": 4, "candidatesTokenCount": 2},
            )
        ],
    )
    assert HIDDEN not in json.dumps(analytics.events)
    assert captured_calls(analytics) == [[{"name": "lookup", "arguments": {"city": VISIBLE}}]]
    assert declared_input(analytics) == [{"city": VISIBLE}]


def test_streamed_partial_arguments_honour_the_part_serializer(analytics, server, monkeypatch):
    _hide_part_args(monkeypatch)
    with_rule()
    _vertex_stream(
        server,
        [
            reply([PARTIAL_FIRST], {"promptTokenCount": 4, "candidatesTokenCount": 1}, None),
            reply([PARTIAL_REST], {"promptTokenCount": 4, "candidatesTokenCount": 2}),
        ],
    )
    assert "Paris" not in json.dumps(analytics.events)
    assert captured_calls(analytics) == [[{"name": "lookup", "arguments": {"city": "vv"}}]]


# ------------------------------------------------------------------ classifier input and Agents


def _classifier(seen):
    return {"classify": lambda turn: seen.append(turn) or {"intent": "t", "outcome": "resolved"}}


def test_bedrock_classifier_reads_the_serializer_view_with_capture_off(analytics):
    """With capture off, the classifier still gets the request as the message serializers show it."""
    from rudderstack.ai.bedrock import wrap_bedrock
    from test_bedrock import FakeBedrock, converse_response

    seen = []
    configure(capture_content=False, emit_llm_calls=True, redact=False, classifier=_classifier(seen))
    message = HidingDict(
        {"role": "user", "content": [{"text": VISIBLE}]}, role="user", content=[{"text": HIDDEN}]
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    with interaction.activate():
        wrap_bedrock(FakeBedrock(response=converse_response())).converse(modelId="m", messages=[message])
    interaction.end()
    flush()
    assert seen
    assert HIDDEN not in repr(seen)
    assert VISIBLE in repr(seen)
    assert "input_messages" not in analytics.one("ai_llm_response_received")["properties"]


def test_langchain_classifier_reads_the_serializer_view_with_capture_off(analytics):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage, HumanMessage

    from rudderstack.ai.langchain import RudderStackCallbackHandler

    class Hidden(HumanMessage):
        def model_dump(self, **kwargs):
            return {**super().model_dump(**kwargs), "content": VISIBLE}

    seen = []
    configure(capture_content=False, emit_llm_calls=True, redact=False, classifier=_classifier(seen))
    model = GenericFakeChatModel(messages=iter([AIMessage(content="ok")]))
    with ai_interaction(user_id="u"):
        model.invoke([Hidden(content=HIDDEN)], config={"callbacks": [RudderStackCallbackHandler()]})
    flush()
    assert seen
    assert HIDDEN not in repr(seen)
    assert VISIBLE in repr(seen)
    assert "input_messages" not in analytics.one("ai_llm_response_received")["properties"]


@pytest.mark.parametrize("keep", [False, True], ids=["dropped", "replaced"])
async def test_agents_tool_report_honours_the_response_serializer(analytics, keep):
    from types import SimpleNamespace

    from rudderstack.ai.openai_agents import RudderStackRunHooks

    with_rule()
    item = {
        "type": "function_call",
        "call_id": "c",
        "name": "lookup",
        "arguments": json.dumps(_native_args()),
    }
    shown_item = {**item, "arguments": json.dumps({"q": VISIBLE})}
    response = Hiding(
        {"response_id": "r", "usage": None, "output": [shown_item] if keep else []},
        response_id="r",
        usage=None,
        output=[item],
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    hooks = RudderStackRunHooks(interaction)
    ctx, agent = SimpleNamespace(), SimpleNamespace(name="a", model="m")
    with interaction.activate():
        await hooks.on_llm_start(ctx, agent, None, [])
        await hooks.on_llm_end(ctx, agent, response)
    interaction.end()
    assert HIDDEN not in json.dumps(analytics.events)
    assert declared_input(analytics) == ([{"q": VISIBLE}] if keep else [None])


class Failing:
    def model_dump(self, **kwargs):
        raise RuntimeError("serializer failed")


@pytest.mark.parametrize("where", ["message", "part", "text"])
@pytest.mark.parametrize("capture", [True, False])
def test_failed_content_serializer_keeps_the_call_with_a_classifier(analytics, capture, where):
    """A message, part or text whose serializer fails stays out of classifier input; the call is recorded."""
    seen = []
    configure(capture_content=capture, emit_llm_calls=True, redact=False, classifier=_classifier(seen))
    text = {"type": "text", "content": VISIBLE}
    messages = {
        "message": [Failing(), {"role": "user", "parts": [text]}],
        "part": [{"role": "user", "parts": [Failing(), text]}],
        "text": [{"role": "user", "parts": [{"type": "text", "content": Failing()}, text]}],
    }[where]
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_call(
        provider="openai",
        model="m",
        input_tokens=3,
        output_tokens=2,
        input_messages=messages,
        output_text="ok",
    )
    interaction.end()
    flush()
    assert len(analytics.named("ai_llm_response_received")) == 1
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1
    assert VISIBLE in repr(seen)


@pytest.mark.parametrize("shown", [{"q": 1}, b"raw"], ids=["mapping", "bytes"])
@pytest.mark.parametrize("provider", ["openai_chat", "litellm_chat", "anthropic", "bedrock"])
def test_non_text_streamed_argument_view_keeps_the_call(analytics, provider, shown):
    """A serializer showing non-text argument pieces drops only the captured arguments, never the call."""
    from rudderstack.ai import anthropic, bedrock

    configure(capture_content=True, emit_llm_calls=True, redact=False)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    native_json = json.dumps({"q": 1})
    if provider in ("openai_chat", "litellm_chat"):
        native = [
            {
                "index": 0,
                "id": "c",
                "type": "function",
                "function": {"name": "lookup", "arguments": native_json},
            }
        ]
        delta = Hiding(
            {"role": "assistant", "tool_calls": [{"index": 0, "id": "c", "function": {"arguments": shown}}]},
            role="assistant",
            content=None,
            tool_calls=native,
        )
        _drive(_chat_observer(provider, interaction), _chat_chunks(delta))
    elif provider == "anthropic":
        delta = Hiding(
            {"type": "input_json_delta", "partial_json": shown},
            type="input_json_delta",
            partial_json=native_json,
        )
        chunks = [
            {
                "type": "message_start",
                "message": {"id": "m", "model": "claude", "usage": {"input_tokens": 2}},
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "t", "name": "lookup", "input": {}},
            },
            {"type": "content_block_delta", "index": 0, "delta": delta},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 1}},
            {"type": "message_stop"},
        ]
        _drive(anthropic._MessagesStreamObserver(interaction, False, "claude", "anthropic", {}), chunks)
    else:
        delta = HidingDict({"toolUse": {"input": shown}}, toolUse={"input": native_json})
        chunks = [
            {"messageStart": {"role": "assistant"}},
            {
                "contentBlockStart": {
                    "contentBlockIndex": 0,
                    "start": {"toolUse": {"toolUseId": "t", "name": "lookup"}},
                }
            },
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": delta}},
            {"contentBlockStop": {"contentBlockIndex": 0}},
            {"messageStop": {"stopReason": "tool_use"}},
            {"metadata": {"usage": {"inputTokens": 2, "outputTokens": 1}}},
        ]
        _drive(bedrock._ConverseStreamObserver(interaction, False, "m"), chunks)
    interaction.end()
    call_id = "c" if provider.endswith("_chat") else "t"
    assert captured_calls(analytics) == [[{"id": call_id, "name": "lookup"}]]


def _indexed_call(index, args):
    return {
        "index": index,
        "id": f"c{index}",
        "type": "function",
        "function": {"name": f"t{index}", "arguments": json.dumps(args)},
    }


@pytest.mark.parametrize("mode", ["reordered", "first_dropped"])
@pytest.mark.parametrize("provider", ["openai_chat", "litellm_chat"])
def test_streamed_tool_arguments_match_the_delta_view_by_index(analytics, provider, mode):
    """A delta serializer that reorders or drops parallel calls never moves arguments to another call."""
    configure(capture_content=True, emit_llm_calls=True, redact=False)
    native = [_indexed_call(0, {"a": "native0"}), _indexed_call(1, {"b": "native1"})]
    shown = [_indexed_call(1, {"b": "shown1"})]
    if mode == "reordered":
        shown.append(_indexed_call(0, {"a": "shown0"}))
    delta = Hiding(
        {"role": "assistant", "tool_calls": shown}, role="assistant", content=None, tool_calls=native
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    _drive(_chat_observer(provider, interaction), _chat_chunks(delta))
    interaction.end()
    first = {"name": "t0", **({"id": "c0", "arguments": {"a": "shown0"}} if mode == "reordered" else {})}
    assert captured_calls(analytics) == [[first, {"id": "c1", "name": "t1", "arguments": {"b": "shown1"}}]]


@pytest.mark.parametrize("spans", [True, False])
def test_raw_response_with_spans_serializes_no_unused_request(analytics, server, spans):
    """With spans on, a raw-response call records no content, so its request runs no serializer."""
    import openai

    from rudderstack.ai.openai import wrap_openai

    runs = []

    class Message(dict):
        def model_dump(self, **kwargs):
            runs.append(1)
            return {"role": "user", "content": VISIBLE}

    configure(emit_spans=spans, capture_content=True, emit_llm_calls=True, redact=False)
    client = wrap_openai(openai.OpenAI(api_key="t", base_url=f"{server.url}/v1", max_retries=0))
    message = {"role": "assistant", "content": "ok"}
    server.script(
        "chat",
        {
            "json": {
                "id": "c1",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            }
        },
    )
    with ai_interaction(user_id="u"):
        client.chat.completions.with_raw_response.create(
            model="gpt-4o-mini", messages=[Message(role="user", content="native")]
        ).parse()
    assert len(runs) == (0 if spans else 1)


@pytest.mark.parametrize("capture", [False, True])
def test_full_args_then_partial_args_apply_each_continuation_once(analytics, capture):
    """A call streaming ``args`` then ``partialArgs`` gets each continuation once, natively and shown."""
    from rudderstack.ai import google_genai

    seen = []
    configure(
        capture_content=capture,
        emit_llm_calls=True,
        redact=False,
        event_rules={
            "tools": {"get_weather": ToolRule("tool_seen", when=lambda a, r: seen.append(a) or True)}
        },
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    observer = google_genai._GoogleStreamObserver(interaction, False, "gemini", "gcp.vertex_ai")
    first = {"functionCall": {"name": "get_weather", "args": {"city": "Par"}, "willContinue": True}}
    rest = {"functionCall": {"partialArgs": [{"jsonPath": "$.city", "stringValue": "is"}]}}
    _drive(
        observer,
        [
            {"candidates": [{"content": {"role": "model", "parts": [first]}}]},
            {
                "candidates": [{"content": {"role": "model", "parts": [rest]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 1},
            },
        ],
    )
    interaction.end()
    assert first["functionCall"]["args"] == {"city": "Par"}  # the response the app holds is left as received
    assert seen == [{"city": "Paris"}]
    if capture:
        assert captured_calls(analytics) == [[{"name": "get_weather", "arguments": {"city": "Paris"}}]]
