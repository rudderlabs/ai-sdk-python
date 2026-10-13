"""LangChain, LangGraph and Deep Agents runs through the real frameworks."""

import json

import openai
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool

from conftest import assert_conforms
from rudderstack.ai import ai_context, ai_interaction, register_price
from rudderstack.ai.langchain import RudderStackCallbackHandler
from rudderstack.ai.openai import wrap_openai


def ai(text, model, inp, out, cache_read=0, rid=None):
    return AIMessage(
        content=text,
        usage_metadata={
            "input_tokens": inp,
            "output_tokens": out,
            "total_tokens": inp + out,
            "input_token_details": {"cache_read": cache_read},
        },
        response_metadata={"model_name": model, "finish_reason": "stop", "id": rid},
    )


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order."""
    return f"order {order_id}: refunded"


def build_agent(run="1"):
    planner = GenericFakeChatModel(
        messages=iter([ai("look up order 7", "gpt-4o-mini", 800, 30, rid=f"chatcmpl-p{run}")])
    )
    writer = GenericFakeChatModel(
        messages=iter([ai("Your refund is done.", "gpt-4o", 1500, 60, 1024, rid=f"chatcmpl-w{run}")])
    )

    def answer(question, config=None):
        plan = planner.invoke(question, config={"metadata": {"agent_name": "planner"}})
        facts = lookup_order.invoke({"order_id": "7"})
        return writer.invoke(f"{plan.content}\n{facts}", config={"tags": ["agent:writer"]}).content

    return RunnableLambda(answer)


def test_agent_run_emits_one_event_per_answer(analytics):
    handler = RudderStackCallbackHandler()
    answer = build_agent().invoke(
        "where is my refund?",
        config={
            "callbacks": [handler],
            "metadata": {"user_id": "user_42", "conversation_id": "conv_9", "feature": "support_agent"},
        },
    )
    assert answer == "Your refund is done."
    prompt = analytics.one("ai_user_prompt_created")
    event = analytics.one("ai_response_received")
    assert_conforms(prompt)
    p = event["properties"]
    assert (
        event["userId"] == "user_42" and p["conversation_id"] == "conv_9" and p["feature"] == "support_agent"
    )
    assert p["llm_call_count"] == 2 and p["tool_call_count"] == 1
    assert p["primary_model"] == "gpt-4o"
    assert p["total_input_tokens"] == 2300 and p["total_cached_input_tokens"] == 1024
    by_agent = {e["agent_name"]: e for e in p["usage_breakdown"]}
    assert by_agent["planner"]["model"] == "gpt-4o-mini" and by_agent["writer"]["model"] == "gpt-4o"
    assert handler._runs == {}  # no leaked run state
    assert analytics.integrations() == ["langchain"] * 2


def test_bare_model_call_is_its_own_interaction(analytics):
    model = GenericFakeChatModel(messages=iter([ai("hi", "gpt-4o-mini", 10, 2)]))
    model.invoke(
        "hello",
        config={
            "callbacks": [RudderStackCallbackHandler()],
            "metadata": {"user_id": "u1", "conversation_id": "c1"},
        },
    )
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 1 and p["conversation_id"] == "c1"


def test_streaming_marks_first_token(analytics):
    model = GenericFakeChatModel(messages=iter([ai("hello there", "gpt-4o-mini", 10, 2)]))
    chunks = list(
        model.stream("hi", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}})
    )
    assert chunks
    assert "time_to_first_token_ms" in analytics.one("ai_response_received")["properties"]


async def test_async_run(analytics):
    with ai_interaction(user_id="u") as interaction:
        await build_agent().ainvoke("q", config={"callbacks": [RudderStackCallbackHandler()]})
    p = analytics.one("ai_response_received")["properties"]
    assert p["interaction_id"] == interaction.id and p["llm_call_count"] == 2


def test_reports_into_caller_owned_interaction(analytics):
    with (
        ai_context(user_id="user_42", conversation_id="conv_1"),
        ai_interaction(feature="chat") as interaction,
    ):
        build_agent().invoke("q", config={"callbacks": [RudderStackCallbackHandler()]})
        build_agent("2").invoke("q2", config={"callbacks": [RudderStackCallbackHandler()]})
    event = analytics.one("ai_response_received")  # still one answer: the caller owns the boundary
    assert event["properties"]["interaction_id"] == interaction.id
    assert event["properties"]["llm_call_count"] == 4


def test_same_provider_response_reported_twice_is_deduplicated(analytics):
    with ai_interaction(user_id="u"):
        build_agent("same").invoke("q", config={"callbacks": [RudderStackCallbackHandler()]})
        build_agent("same").invoke("q", config={"callbacks": [RudderStackCallbackHandler()]})
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 2


def test_chat_openai_with_wrapped_client_counts_each_call_once(analytics, server):
    ChatOpenAI = pytest.importorskip("langchain_openai").ChatOpenAI

    raw = openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0)
    model = ChatOpenAI(model="gpt-4o-mini", api_key="test", base_url=f"{server.url}/v1", max_retries=0)
    model.client = wrap_openai(raw).chat.completions  # both adapters see the same provider response
    with ai_interaction(user_id="u", conversation_id="c"):
        reply = model.invoke("hello", config={"callbacks": [RudderStackCallbackHandler()]})
    assert reply.content.startswith("Mock answer")
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 1 and p["primary_provider"] in ("openai", "OpenAI")
    assert p["total_input_tokens"] == 25 and p["total_output_tokens"] == 12


def test_tool_call_seen_by_provider_wrapper_and_handler_counts_once(analytics, server):
    tools = [{"type": "function", "function": {"name": "lookup_order", "parameters": {"type": "object"}}}]
    client = wrap_openai(openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0))
    handler = RudderStackCallbackHandler()
    with ai_interaction(user_id="u", conversation_id="c"):
        reply = client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "x"}], tools=tools
        )
        call = reply.choices[0].message.tool_calls[0]
        # The app runs the requested tool through LangChain with the handler attached.
        lookup_order.invoke(
            {"name": "lookup_order", "args": {"order_id": "7"}, "id": call.id, "type": "tool_call"},
            config={"callbacks": [handler]},
        )
        lookup_order.invoke({"order_id": "8"}, config={"callbacks": [handler]})  # no tool call ID
    assert analytics.one("ai_response_received")["properties"]["tool_call_count"] == 2


def test_chat_openai_against_mock_records_usage(analytics, server):
    ChatOpenAI = pytest.importorskip("langchain_openai").ChatOpenAI

    model = ChatOpenAI(model="gpt-4o-mini", api_key="test", base_url=f"{server.url}/v1", max_retries=0)
    model.invoke("hello", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}})
    p = analytics.one("ai_response_received")["properties"]
    assert p["primary_provider"] == "openai" and p["primary_model"] == "gpt-4o-mini"
    assert p["total_tokens"] == 37 and p["finish_reason"] == "stop"


def test_model_error_marks_interaction_failed(analytics, server):
    ChatOpenAI = pytest.importorskip("langchain_openai").ChatOpenAI

    model = ChatOpenAI(model="mock-rate-limited", api_key="test", base_url=f"{server.url}/v1", max_retries=0)
    with pytest.raises(openai.RateLimitError):
        model.invoke(
            "hello", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}}
        )
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error" and p["error_type"] == "rate_limit"


def test_plain_chat_model_with_adapter_client(local_analytics):
    model = GenericFakeChatModel(messages=iter([ai("hi", "gpt-4o-mini", 10, 2, rid="chatcmpl-x")]))
    handler = RudderStackCallbackHandler(analytics=local_analytics.client)
    with ai_interaction(user_id="u", conversation_id="c", intent="greeting") as interaction:
        model.invoke("hello", config={"callbacks": [handler]})
    assert local_analytics.names() == ["ai_user_prompt_created", "ai_response_received"]
    p = local_analytics.events[1]["properties"]
    assert p["interaction_id"] == interaction.id and p["intent"] == "greeting" and p["total_tokens"] == 12


def test_llm_output_token_usage_fallback(analytics):
    from langchain_core.language_models.fake import FakeListLLM

    class UsageLLM(FakeListLLM):
        def _generate(self, prompts, stop=None, run_manager=None, **kwargs):
            result = super()._generate(prompts, stop=stop, run_manager=run_manager, **kwargs)
            result.llm_output = {"token_usage": {"prompt_tokens": 7, "completion_tokens": 3}}
            return result

    UsageLLM(responses=["ok"]).invoke(
        "q", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}}
    )
    p = analytics.one("ai_response_received")["properties"]
    assert p["total_input_tokens"] == 7 and p["total_output_tokens"] == 3


def test_langgraph_graph(analytics):
    from typing import TypedDict

    graph_module = pytest.importorskip("langgraph.graph")
    END, START, StateGraph = graph_module.END, graph_module.START, graph_module.StateGraph

    planner = GenericFakeChatModel(messages=iter([ai("look up order 7", "gpt-4o-mini", 800, 30, rid="p1")]))
    writer = GenericFakeChatModel(messages=iter([ai("Your refund is done.", "gpt-4o", 1500, 60, rid="w1")]))

    class State(TypedDict, total=False):
        question: str
        plan: str
        answer: str

    def plan(state):
        return {"plan": planner.invoke(state["question"]).content}

    def facts_and_write(state):
        facts = lookup_order.invoke({"order_id": "7"})
        return {"answer": writer.invoke(f"{state['plan']}\n{facts}").content}

    graph = StateGraph(State)
    graph.add_node("planner", plan)
    graph.add_node("writer", facts_and_write)
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "writer")
    graph.add_edge("writer", END)
    app = graph.compile()

    out = app.invoke(
        {"question": "where is my refund?"},
        config={
            "callbacks": [RudderStackCallbackHandler()],
            "metadata": {"user_id": "user_42", "conversation_id": "conv_g", "intent": "refund_request"},
        },
    )
    assert out["answer"] == "Your refund is done."
    prompt = analytics.one("ai_user_prompt_created")["properties"]
    p = analytics.one("ai_response_received")["properties"]
    assert prompt["intent"] == "refund_request" and p["conversation_id"] == "conv_g"
    assert p["llm_call_count"] == 2 and p["tool_call_count"] == 1 and p["primary_model"] == "gpt-4o"


class ToolCallingFake(GenericFakeChatModel):
    """GenericFakeChatModel can't bind tools; agents need it to."""

    def bind_tools(self, tools, **kwargs):
        return self


def test_deep_agents_subagent_usage_is_attributed(analytics):
    create_deep_agent = pytest.importorskip("deepagents").create_deep_agent

    def call(name, args, cid):
        return [{"name": name, "args": args, "id": cid, "type": "tool_call"}]

    model = ToolCallingFake(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=call(
                        "task", {"description": "check order 7", "subagent_type": "researcher"}, "c0"
                    ),
                    usage_metadata={"input_tokens": 900, "output_tokens": 20, "total_tokens": 920},
                    response_metadata={"model_name": "gpt-4o", "id": "d1"},
                ),
                AIMessage(
                    content="",
                    tool_calls=call("lookup_order", {"order_id": "7"}, "c1"),
                    usage_metadata={"input_tokens": 300, "output_tokens": 10, "total_tokens": 310},
                    response_metadata={"model_name": "gpt-4o", "id": "d2"},
                ),
                ai("order 7 refunded", "gpt-4o", 350, 8, rid="d3"),
                ai("Your refund is done.", "gpt-4o", 1000, 15, rid="d4"),
            ]
        )
    )
    agent = create_deep_agent(
        model=model,
        tools=[lookup_order],
        system_prompt="be brief",
        name="support",
        subagents=[
            {
                "name": "researcher",
                "description": "looks things up",
                "system_prompt": "research",
                "tools": [lookup_order],
            }
        ],
    )
    with ai_interaction(user_id="u", conversation_id="c", feature="research_agent") as interaction:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": "refund?"}]},
            config={"callbacks": [RudderStackCallbackHandler()]},
        )
    assert result["messages"][-1].content == "Your refund is done."
    p = analytics.one("ai_response_received")["properties"]
    assert p["interaction_id"] == interaction.id and p["llm_call_count"] == 4
    assert p["tool_call_count"] == 2  # task + lookup_order
    by_agent = {e["agent_name"]: e for e in p["usage_breakdown"]}
    assert by_agent["support"]["call_count"] == 2 and by_agent["researcher"]["call_count"] == 2
    assert by_agent["researcher"]["input_tokens"] == 650


def test_chain_error_marks_interaction_failed(analytics):
    def boom(_):
        raise TimeoutError("upstream timed out")

    with pytest.raises(TimeoutError):
        RunnableLambda(boom).invoke(
            "q", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}}
        )
    assert analytics.one("ai_response_received")["properties"]["response_status"] == "timeout"


def test_root_tool_run_is_closed(analytics):
    handler = RudderStackCallbackHandler(emit_prompt=False, trigger="system")
    lookup_order.invoke({"order_id": "1"}, config={"callbacks": [handler]})
    p = analytics.one("ai_response_received")["properties"]
    assert p["tool_call_count"] == 1 and p["trigger"] == "system"
    assert handler._runs == {}


def test_retriever_runs_keep_the_tree(analytics):
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever

    class Docs(BaseRetriever):
        def _get_relevant_documents(self, query, *, run_manager):
            return [Document(page_content="refund policy")]

    model = GenericFakeChatModel(messages=iter([ai("ok", "gpt-4o-mini", 10, 2, rid="r1")]))
    chain = Docs() | RunnableLambda(lambda docs: model.invoke(docs[0].page_content).content)
    chain.invoke("q", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}})
    Docs().invoke("q", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}})
    events = analytics.named("ai_response_received")
    assert [e["properties"]["llm_call_count"] for e in events] == [1, 0]


def test_handler_owned_run_with_context_client_tags_prompt_too(local_analytics):
    model = GenericFakeChatModel(messages=iter([ai("hi", "gpt-4o-mini", 10, 2)]))
    with ai_context(user_id="u", analytics=local_analytics.client):
        model.invoke("hello", config={"callbacks": [RudderStackCallbackHandler()]})
    assert local_analytics.integrations() == ["langchain"] * 2


def test_failure_seen_by_provider_wrapper_and_handler_counts_once(analytics, server):
    from uuid import uuid4

    client = wrap_openai(openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0))
    handler = RudderStackCallbackHandler()
    run_id = uuid4()
    with ai_interaction(user_id="u"):
        # A LangChain chat model whose request goes through the wrapped client: both see the failure.
        handler.on_chat_model_start({}, [[]], run_id=run_id, metadata={"ls_provider": "openai"})
        try:
            client.chat.completions.create(model="mock-rate-limited", messages=[])
        except openai.RateLimitError as exc:
            handler.on_llm_error(exc, run_id=run_id)
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 1 and p["error_type"] == "rate_limit"


def test_handler_agent_name_is_the_fallback(analytics):
    model = GenericFakeChatModel(messages=iter([ai("hi", "gpt-4o-mini", 10, 2, rid="an1")]))
    tagged = GenericFakeChatModel(messages=iter([ai("hi", "gpt-4o-mini", 10, 2, rid="an2")]))
    handler = RudderStackCallbackHandler(agent_name="assistant")
    with ai_interaction(user_id="u"):
        model.invoke("q", config={"callbacks": [handler]})
        tagged.invoke("q", config={"callbacks": [handler], "tags": ["agent:triage"]})
    names = sorted(
        e["agent_name"] for e in analytics.one("ai_response_received")["properties"]["usage_breakdown"]
    )
    assert names == ["assistant", "triage"]  # metadata or tags win over the handler default


def _anthropic_sse(usage, output_tokens, text="cached answer"):
    events = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_cache1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-haiku-4-5-20251001",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {**usage, "output_tokens": 1},
                },
            },
        ),
        (
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        ),
        (
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                # The API repeats the cumulative usage (without the TTL breakdown) here.
                "usage": {
                    **{k: v for k, v in usage.items() if k != "cache_creation"},
                    "output_tokens": output_tokens,
                },
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)


HAIKU_PRICE = {
    "input_per_mtok": 1.0,
    "output_per_mtok": 5.0,
    "cached_input_per_mtok": 0.1,
    "cache_write_per_mtok": 1.25,
}
CACHE_USAGE = {"input_tokens": 10, "cache_read_input_tokens": 200, "cache_creation_input_tokens": 300}
CACHE_COST = (10 * 1.0 + 200 * 0.1 + 300 * 1.25 + 20 * 5.0) / 1e6


def test_chat_anthropic_stream_prices_cache_reads_and_writes(analytics, server):
    ChatAnthropic = pytest.importorskip("langchain_anthropic").ChatAnthropic
    register_price("claude-haiku-4-5", **HAIKU_PRICE)
    server.script("messages", {"sse": _anthropic_sse(CACHE_USAGE, 20)})
    model = ChatAnthropic(
        model="claude-haiku-4-5", api_key="test", base_url=server.url, max_retries=0, streaming=True
    )
    chunks = list(
        model.stream("hi", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}})
    )
    assert "".join(c.text for c in chunks) == "cached answer"
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 1  # usage repeated in message_start and message_delta, counted once
    assert p["total_input_tokens"] == 510 and p["total_cached_input_tokens"] == 200
    assert p["total_output_tokens"] == 20
    assert p["total_cost_usd"] == pytest.approx(CACHE_COST)


def test_chat_anthropic_cache_writes_split_by_ttl_are_priced_as_writes(analytics, server):
    ChatAnthropic = pytest.importorskip("langchain_anthropic").ChatAnthropic
    register_price("claude-haiku-4-5", **HAIKU_PRICE)
    # The current API splits cache writes by TTL; langchain-anthropic then reports cache_creation as 0.
    usage = {
        **CACHE_USAGE,
        "output_tokens": 20,
        "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 200},
    }
    message = {
        "id": "msg_ttl1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-4-5-20251001",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": usage,
    }
    server.script("messages", {"json": message})
    model = ChatAnthropic(model="claude-haiku-4-5", api_key="test", base_url=server.url, max_retries=0)
    model.invoke("hi", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}})
    p = analytics.one("ai_response_received")["properties"]
    assert p["total_input_tokens"] == 510 and p["total_cached_input_tokens"] == 200
    assert p["total_cost_usd"] == pytest.approx(CACHE_COST)


def test_chat_openai_stream_usage_with_cached_tokens(analytics, server):
    ChatOpenAI = pytest.importorskip("langchain_openai").ChatOpenAI
    base = {"id": "chatcmpl-c1", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o-mini"}
    chunks = [
        {
            **base,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
        },
        {**base, "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {
            **base,
            "choices": [],
            "usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 7,
                "total_tokens": 1207,
                "prompt_tokens_details": {"cached_tokens": 1024},
            },
        },
    ]
    sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    server.script("chat", {"sse": sse})
    model = ChatOpenAI(
        model="gpt-4o-mini", api_key="test", base_url=f"{server.url}/v1", max_retries=0, stream_usage=True
    )
    text = "".join(
        c.text
        for c in model.stream(
            "hi", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}}
        )
    )
    assert text == "hello"
    p = analytics.one("ai_response_received")["properties"]
    assert p["llm_call_count"] == 1
    assert p["total_input_tokens"] == 1200 and p["total_cached_input_tokens"] == 1024
    assert p["total_output_tokens"] == 7 and "time_to_first_token_ms" in p
