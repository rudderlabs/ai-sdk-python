"""SDK spans apply content admission before capture: a dropped attribute never runs an app serializer."""

import json
from types import SimpleNamespace

import pytest

import rudderstack.ai as ai
from rudderstack.ai import configure, start_interaction
from rudderstack.ai._capture import SpanKinds
from rudderstack.ai._span_content import (
    CONTENT_ATTRIBUTE_KEYS,
    HTTP_URL_ATTRIBUTE_KEYS,
    TOOL_CALL_CONTENT_ATTRIBUTE_KEYS,
)
from test_emit_spans import attrs

RUNS: list[int] = []


class Value:
    def model_dump(self, **kwargs):
        RUNS.append(1)
        return {"text": "visible"}


POLICIES = {
    "off": False,
    "on": True,
    "messages_only": {"spans": {"messages": True, "tool_calls": False}},
    "tool_calls_only": {"spans": {"messages": False, "tool_calls": True}},
}
KEYS = ["gen_ai.input.messages", "gen_ai.tool.call.arguments", "gen_ai.retrieval.documents"]


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("site", ["start", "set_attributes"])
@pytest.mark.parametrize("operation", ["execute_tool", "retrieval", "invoke_agent"])
def test_manual_span_serializes_only_exported_content(analytics, operation, site, key, policy):
    """Capture off or a disabled kind: zero serializer runs, as on main. An exported value runs once."""
    RUNS.clear()
    configure(emit_spans=True, capture_content=POLICIES[policy])
    interaction = start_interaction(user_id="u", emit_prompt=False)
    with interaction.activate():
        with ai.span(
            name="op", operation=operation, attributes={key: Value()} if site == "start" else None
        ) as s:
            if site == "set_attributes":
                s.set_attributes({key: Value()})
    interaction.end()
    span = next(
        a for a in map(attrs, analytics.named("ai_otel_span")) if a.get("gen_ai.operation.name") == operation
    )
    exported = key in span
    assert len(RUNS) == (1 if exported else 0)
    if policy == "off":
        assert not exported
    if policy == "on":
        assert exported and "visible" in json.dumps(span[key])


def _encoded_keys(attributes, kinds):
    from rudderstack.ai._span_otlp import encode_span

    ns = SimpleNamespace
    span = ns(
        attributes=attributes,
        name="span",
        instrumentation_scope=ns(name="rudderstack-ai", version=None, attributes={}),
        get_span_context=lambda: ns(trace_id=1, span_id=2),
        parent=None,
        kind=ns(value=0, name="INTERNAL"),
        start_time=1,
        end_time=2,
        links=[],
        events=[],
        resource=ns(attributes={}),
        status=ns(status_code=ns(value=1), description=None),
    )
    encoded = encode_span(span, capture_content=kinds)
    own = encoded["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"]
    return {a["key"] for a in own}


KINDS = [
    SpanKinds(messages=m, tool_calls=t, http=h)
    for m in (False, True)
    for t in (False, True)
    for h in (False, True)
]


@pytest.mark.parametrize("tool_span", [False, True])
@pytest.mark.parametrize("kinds", KINDS, ids=repr)
def test_admission_matches_the_export(kinds, tool_span):
    """The pre-capture admission and the exporter keep exactly the same own attributes."""
    from rudderstack.ai._span_otlp import admits_attribute

    keys = {*CONTENT_ATTRIBUTE_KEYS, *TOOL_CALL_CONTENT_ATTRIBUTE_KEYS, *HTTP_URL_ATTRIBUTE_KEYS}
    keys |= {"http.user_agent", "gen_ai.request.model", "exception.message", "error.message"}
    attributes: dict[str, str] = dict.fromkeys(keys, "https://example.com/p")
    if tool_span:
        attributes["gen_ai.operation.name"] = "execute_tool"
    kept = _encoded_keys(attributes, kinds)
    for key in keys:
        assert (key in kept) == admits_attribute(key, kinds, "rudderstack-ai", tool_span), key


# Framework and wrapper spans capture some content before the span ends: each gate follows its own kind.
SIBLING_POLICIES = {
    "off": False,
    "on": True,
    "messages_only": {"spans": {"messages": True, "tool_calls": False}},
    "tool_calls_only": {"spans": {"messages": False, "tool_calls": True}},
}
LANGCHAIN_RUNS = {
    "off": {"AIMessage": 0, "ChatGeneration": 0, "HumanMessage": 0, "ToolMessage": 0},
    "on": {"AIMessage": 1, "ChatGeneration": 1, "HumanMessage": 1, "ToolMessage": 1},
    "messages_only": {"AIMessage": 1, "ChatGeneration": 1, "HumanMessage": 1, "ToolMessage": 0},
    "tool_calls_only": {"AIMessage": 0, "ChatGeneration": 0, "HumanMessage": 0, "ToolMessage": 1},
}


@pytest.mark.parametrize("policy", SIBLING_POLICIES)
def test_langchain_spans_serialize_only_exported_kinds(analytics, monkeypatch, policy):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration
    from langchain_core.runnables import RunnableLambda
    from langchain_core.tools import tool

    from rudderstack.ai.langchain import RudderStackCallbackHandler

    runs = dict.fromkeys(LANGCHAIN_RUNS["off"], 0)
    for cls in (AIMessage, ChatGeneration, HumanMessage, ToolMessage):
        original = cls.model_dump

        def counted(self, *args, _original=original, _name=cls.__name__, **kwargs):
            runs[_name] += 1
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(cls, "model_dump", counted)

    @tool
    def lookup(order_id: str) -> str:
        """Look up an order."""
        return f"order {order_id}"

    configure(emit_spans=True, emit_llm_calls=True, capture_content=SIBLING_POLICIES[policy])
    usage = {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8}
    model = GenericFakeChatModel(messages=iter([AIMessage(content="plan", usage_metadata=usage)]))

    def answer(question, config=None):
        model.invoke([HumanMessage(content="where?")])
        lookup.invoke({"type": "tool_call", "name": "lookup", "args": {"order_id": "7"}, "id": "tc1"})
        return "ok"

    RunnableLambda(answer).invoke(
        "q", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}}
    )
    assert runs == LANGCHAIN_RUNS[policy]


CLAUDE_RUNS = {"off": [], "on": ["text", "tool"], "messages_only": ["text", "tool"], "tool_calls_only": []}


@pytest.mark.parametrize("policy", SIBLING_POLICIES)
def test_claude_spans_serialize_only_exported_kinds(analytics, policy):
    import asyncio

    from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock, ToolUseBlock

    from rudderstack.ai.claude_agent_sdk import tracked_messages

    runs = []

    class Text(TextBlock):
        def model_dump(self, **kwargs):
            runs.append("text")
            return {"type": "text", "text": "visible"}

    class Tool(ToolUseBlock):
        def model_dump(self, **kwargs):
            runs.append("tool")
            return {"type": "tool_use", "id": self.id, "name": self.name, "input": {"q": "visible"}}

    configure(emit_spans=True, emit_llm_calls=True, capture_content=SIBLING_POLICIES[policy])
    usage = {"input_tokens": 2, "output_tokens": 1}
    messages = [
        AssistantMessage(
            content=[Text("native"), Tool(id="t1", name="lookup", input={"q": "native"})],
            model="m",
            message_id="a1",
            usage=usage,
            parent_tool_use_id=None,
        ),
        ResultMessage(
            subtype="success",
            is_error=False,
            session_id="s",
            result="done",
            usage=usage,
            num_turns=1,
            total_cost_usd=0,
            duration_ms=0,
            duration_api_ms=0,
            model_usage={},
        ),
    ]

    async def stream():
        for message in messages:
            yield message

    async def run():
        interaction = start_interaction(user_id="u", emit_prompt=False)
        with interaction.activate():
            async for _ in tracked_messages(stream()):
                pass
        interaction.end()

    asyncio.run(run())
    assert sorted(runs) == CLAUDE_RUNS[policy]


WRAPPER_RUNS = {"off": 0, "on": 1, "messages_only": 1, "tool_calls_only": 0}


@pytest.mark.parametrize("policy", SIBLING_POLICIES)
def test_wrapper_span_serializes_only_exported_kinds(analytics, policy):
    """A provider wrapper span's content is message content: a tool-calls-only policy serializes none."""
    from test_serializer_classifier_views import chat_call

    runs = []

    class Message:
        role, content = "user", "native"

        def model_dump(self, **kwargs):
            runs.append(1)
            return {"role": "user", "content": "visible"}

    configure(emit_spans=True, emit_llm_calls=True, capture_content=SIBLING_POLICIES[policy])
    interaction = start_interaction(user_id="u", emit_prompt=False)
    chat_call(interaction, [Message()])
    interaction.end()
    assert len(runs) == WRAPPER_RUNS[policy]


class Marker:
    def model_dump(self, **kwargs):
        RUNS.append(2)
        return "TOOL"


@pytest.mark.parametrize("policy", ["tool_calls_only", "messages_only"])
def test_serialized_tool_marker_classifies_the_span_like_the_export(analytics, policy):
    """A marker whose serializer shows ``TOOL`` makes a tool span for admission too, in the same pass."""
    RUNS.clear()
    configure(emit_spans=True, capture_content=POLICIES[policy])
    interaction = start_interaction(user_id="u", emit_prompt=False)
    with interaction.activate():
        attributes = {"openinference.span.kind": Marker(), "gen_ai.input.messages": Value()}
        with ai.span(name="op", operation="retrieval", attributes=attributes):
            pass
    interaction.end()
    span = next(
        a
        for a in map(attrs, analytics.named("ai_otel_span"))
        if a.get("gen_ai.operation.name") == "retrieval"
    )
    assert span["openinference.span.kind"] == "TOOL"
    # On a tool span, message content is the tool_calls kind.
    exported = policy == "tool_calls_only"
    assert ("gen_ai.input.messages" in span) is exported
    assert sorted(RUNS) == ([1, 2] if exported else [2])
