"""LangChain, LangGraph and Deep Agents runs through the real frameworks."""

import json

import openai
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool

import rudderstack.ai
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


def test_tools_a_subagent_runs_inside_a_tool_name_it_as_parent_tool(analytics):
    rudderstack.ai.configure(tool_breakdown=True)

    @tool
    def task() -> str:
        """Delegate to a subagent (a Deep Agents task): its tool runs are this run's children."""
        return lookup_order.invoke({"order_id": "7"}, config={"metadata": {"lc_agent_name": "researcher"}})

    with ai_interaction(user_id="u"):
        task.invoke({}, config={"callbacks": [RudderStackCallbackHandler(agent_name="root")]})
    rows = analytics.one("ai_response_received")["properties"]["tool_breakdown"]
    by_name = {r["tool_name"]: r for r in rows}
    assert by_name["lookup_order"]["agent_name"] == "researcher"
    assert by_name["lookup_order"]["parent_tool"] == "task"
    assert "parent_tool" not in by_name["task"]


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


def test_a_run_with_several_prompts_sums_their_usage(analytics):
    """One generation list per prompt (parity with Node.js); a prompt's candidates repeat its usage."""
    from uuid import uuid4

    from langchain_core.outputs import ChatGeneration, LLMResult

    def generations(inp, out):
        message = AIMessage(
            content="ok",
            usage_metadata={"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out},
        )
        return [ChatGeneration(message=message), ChatGeneration(message=message)]  # n=2 candidates

    handler = RudderStackCallbackHandler()
    run_id = uuid4()
    with ai_interaction(user_id="u"):
        handler.on_chat_model_start({}, [[], []], run_id=run_id, metadata={"ls_provider": "openai"})
        handler.on_llm_end(LLMResult(generations=[generations(10, 2), generations(20, 3)]), run_id=run_id)
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["total_input_tokens"], p["total_output_tokens"]) == (1, 30, 5)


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


def test_chat_anthropic_one_hour_cache_writes_use_their_rate(analytics, server):
    ChatAnthropic = pytest.importorskip("langchain_anthropic").ChatAnthropic
    register_price("claude-haiku-4-5", **HAIKU_PRICE, cache_write_1h_per_mtok=2.0)
    usage = {
        **CACHE_USAGE,
        "output_tokens": 20,
        "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 200},
    }
    message = {
        "id": "msg_ttl2",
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
    expected = (10 * 1.0 + 200 * 0.1 + 100 * 1.25 + 200 * 2.0 + 20 * 5.0) / 1e6
    assert p["total_cost_usd"] == pytest.approx(expected)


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


@pytest.mark.parametrize(
    ("ls_provider", "provider"),
    [
        ("amazon_bedrock", "aws.bedrock"),
        ("bedrock", "aws.bedrock"),
        ("google_vertexai", "gcp.vertex_ai"),
        ("google_genai", "gcp.gemini"),
        ("azure", "azure.ai.openai"),
        ("azure_openai", "azure.ai.openai"),
        ("openai", "openai"),
    ],
)
def test_ls_provider_maps_to_otel_provider_names(analytics, ls_provider, provider):
    class Labelled(GenericFakeChatModel):
        def _get_ls_params(self, stop=None, **kwargs):
            return {**super()._get_ls_params(stop=stop, **kwargs), "ls_provider": ls_provider}

    register_price("m1", input_per_mtok=1.0, output_per_mtok=1.0, provider=provider)
    Labelled(messages=iter([ai("hi", "m1", 10, 2)])).invoke(
        "q", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}}
    )
    p = analytics.one("ai_response_received")["properties"]
    assert p["primary_provider"] == provider
    assert p["total_cost_usd"] == pytest.approx(12 / 1e6)  # the provider-specific price applies


def _checkpointed_chat_graph(replies):
    graph_module = pytest.importorskip("langgraph.graph")
    from langgraph.checkpoint.memory import InMemorySaver

    model = GenericFakeChatModel(messages=iter(replies))

    def chat(state):
        return {"messages": [model.invoke(state["messages"])]}

    graph = graph_module.StateGraph(graph_module.MessagesState)
    graph.add_node("chat", chat)
    graph.add_edge(graph_module.START, "chat")
    graph.add_edge("chat", graph_module.END)
    return graph.compile(checkpointer=InMemorySaver())


def test_langgraph_thread_id_is_the_conversation(analytics):
    app = _checkpointed_chat_graph([ai("one", "gpt-4o-mini", 10, 2), ai("two", "gpt-4o-mini", 20, 2)])
    config = {
        "callbacks": [RudderStackCallbackHandler()],
        "metadata": {"user_id": "u"},
        "configurable": {"thread_id": "thread-42"},
    }
    app.invoke({"messages": [("user", "hi")]}, config=config)
    app.invoke({"messages": [("user", "again")]}, config=config)
    events = analytics.named("ai_response_received")
    assert [e["properties"]["conversation_id"] for e in events] == ["thread-42", "thread-42"]
    assert events[0]["properties"]["interaction_id"] != events[1]["properties"]["interaction_id"]


def test_explicit_conversation_id_wins_over_thread_id(analytics):
    app = _checkpointed_chat_graph([ai("one", "gpt-4o-mini", 10, 2)])
    app.invoke(
        {"messages": [("user", "hi")]},
        config={
            "callbacks": [RudderStackCallbackHandler()],
            "metadata": {"user_id": "u", "conversation_id": "conv-1"},
            "configurable": {"thread_id": "thread-42"},
        },
    )
    assert analytics.one("ai_response_received")["properties"]["conversation_id"] == "conv-1"


def test_resuming_an_interrupted_graph_sends_no_second_prompt(analytics):
    graph_module = pytest.importorskip("langgraph.graph")
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command, interrupt

    model = GenericFakeChatModel(messages=iter([ai("done", "gpt-4o-mini", 10, 2)]))

    def ask(state):
        approved = interrupt("approve?")
        return {"messages": [model.invoke(f"{state['messages'][-1].content} {approved}")]}

    graph = graph_module.StateGraph(graph_module.MessagesState)
    graph.add_node("ask", ask)
    graph.add_edge(graph_module.START, "ask")
    graph.add_edge("ask", graph_module.END)
    app = graph.compile(checkpointer=InMemorySaver())
    config = {
        "callbacks": [RudderStackCallbackHandler()],
        "metadata": {"user_id": "u"},
        "configurable": {"thread_id": "t-int"},
    }
    app.invoke({"messages": [("user", "refund?")]}, config=config)
    app.invoke(Command(resume="yes"), config=config)
    assert analytics.names() == ["ai_user_prompt_created", "ai_response_received", "ai_response_received"]
    paused, answered = (e["properties"] for e in analytics.named("ai_response_received"))
    # the interrupted run is paused, not a success; the resume answers
    assert (paused["response_status"], paused["llm_call_count"]) == ("paused", 0)
    assert paused["pause_reason"] == "human_input"
    assert "error_type" not in paused
    assert (answered["response_status"], answered["llm_call_count"]) == ("success", 1)


def test_interrupt_after_send_branches_and_a_subgraph_pauses_and_resumes_one_interaction(analytics):
    graph_module = pytest.importorskip("langgraph.graph")
    from typing import Annotated, TypedDict

    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command, Send, interrupt

    model = GenericFakeChatModel(
        messages=iter(
            [ai("a", "gpt-4o-mini", 10, 2), ai("b", "gpt-4o-mini", 10, 2), ai("ab", "gpt-4o-mini", 20, 3)]
        )
    )

    class Section(TypedDict):
        name: str
        drafts: Annotated[list[str], list.__add__]

    class State(TypedDict):
        drafts: Annotated[list[str], list.__add__]
        answer: str

    sub = graph_module.StateGraph(Section)
    sub.add_node("draft", lambda s: {"drafts": [model.invoke(s["name"]).content]})
    sub.add_edge(graph_module.START, "draft")
    sub.add_edge("draft", graph_module.END)
    section = sub.compile()

    def approve(_state):
        interrupt("approve?")
        return {}

    graph = graph_module.StateGraph(State)
    graph.add_node("section", lambda s: {"drafts": section.invoke({"name": s["name"]})["drafts"]})
    graph.add_node("approve", approve)
    graph.add_node("finish", lambda s: {"answer": model.invoke(" ".join(s["drafts"])).content})
    graph.add_conditional_edges(graph_module.START, lambda _s: [Send("section", {"name": n}) for n in "ab"])
    graph.add_edge("section", "approve")
    graph.add_edge("approve", "finish")
    graph.add_edge("finish", graph_module.END)
    app = graph.compile(checkpointer=InMemorySaver())
    config = {
        "callbacks": [RudderStackCallbackHandler()],
        "metadata": {"user_id": "u", "interaction_id": "turn-1"},
        "configurable": {"thread_id": "t-send"},
    }
    app.invoke({"drafts": []}, config=config)
    app.invoke(Command(resume=True), config=config)
    assert analytics.names() == ["ai_user_prompt_created", "ai_response_received", "ai_response_received"]
    paused, answered = (e["properties"] for e in analytics.named("ai_response_received"))
    assert (paused["interaction_id"], paused["response_status"], paused["llm_call_count"]) == (
        "turn-1",
        "paused",
        2,
    )
    assert (answered["interaction_id"], answered["response_status"], answered["llm_call_count"]) == (
        "turn-1",
        "success",
        1,
    )


def test_interrupt_inside_ai_interaction_is_paused_and_the_resume_sends_no_prompt(analytics):
    graph_module = pytest.importorskip("langgraph.graph")
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command, interrupt

    model = GenericFakeChatModel(
        messages=iter([ai("plan", "gpt-4o-mini", 10, 2), ai("done", "gpt-4o-mini", 20, 3)])
    )

    def plan(state):
        return {"messages": [model.invoke(state["messages"])]}

    def finish(state):
        interrupt("approve?")
        return {"messages": [model.invoke(state["messages"])]}

    graph = graph_module.StateGraph(graph_module.MessagesState)
    graph.add_node("plan", plan)
    graph.add_node("finish", finish)
    graph.add_edge(graph_module.START, "plan")
    graph.add_edge("plan", "finish")
    graph.add_edge("finish", graph_module.END)
    app = graph.compile(checkpointer=InMemorySaver())
    config = {"callbacks": [RudderStackCallbackHandler()], "configurable": {"thread_id": "t-app"}}
    with ai_interaction(user_id="u", conversation_id="t-app", interaction_id="turn-1", prompt_text="hi"):
        app.invoke({"messages": [("user", "hi")]}, config=config)
    with ai_interaction(user_id="u", conversation_id="t-app", interaction_id="turn-1", emit_prompt=False):
        app.invoke(Command(resume=True), config=config)
    assert analytics.names() == ["ai_user_prompt_created", "ai_response_received", "ai_response_received"]
    paused, answered = (e["properties"] for e in analytics.named("ai_response_received"))
    assert (paused["interaction_id"], paused["response_status"], paused["llm_call_count"]) == (
        "turn-1",
        "paused",
        1,
    )
    assert (answered["interaction_id"], answered["response_status"], answered["llm_call_count"]) == (
        "turn-1",
        "success",
        1,
    )


def test_streamed_tool_call_marks_first_token(analytics, server):
    ChatOpenAI = pytest.importorskip("langchain_openai").ChatOpenAI
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    model = ChatOpenAI(
        model="gpt-4o-mini", api_key="test", base_url=f"{server.url}/v1", max_retries=0, streaming=True
    ).bind_tools(tools)
    reply = model.invoke(
        "q", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}}
    )
    assert reply.tool_calls  # no text at all: only the tool call delta is a first token
    assert "time_to_first_token_ms" in analytics.one("ai_response_received")["properties"]


def test_empty_role_chunk_is_not_a_first_token(analytics):
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk

    class RoleOnly(GenericFakeChatModel):
        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            chunk = ChatGenerationChunk(message=AIMessageChunk(content="", usage_metadata=USAGE))
            if run_manager:
                run_manager.on_llm_new_token("", chunk=chunk)
            yield chunk

    list(
        RoleOnly(messages=iter([])).stream(
            "q", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}}
        )
    )
    assert "time_to_first_token_ms" not in analytics.one("ai_response_received")["properties"]


class ModelNamed(GenericFakeChatModel):
    """A chat model without ls_model_name: its invocation params name the model."""

    model: str = "fake-model-1"
    fail: bool = False

    def _get_ls_params(self, stop=None, **kwargs):
        params = super()._get_ls_params(stop=stop, **kwargs)
        params.pop("ls_model_name", None)
        return params

    @property
    def _identifying_params(self):
        return {"model": self.model}  # what LangChain passes as invocation_params, like real models

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.fail:
            raise ConnectionError("connection reset")
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def test_failed_call_names_the_model_from_invocation_params(analytics):
    with pytest.raises(ConnectionError):
        ModelNamed(messages=iter([]), fail=True).invoke(
            "q", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}}
        )
    p = analytics.one("ai_response_received")["properties"]
    assert p["primary_model"] == "fake-model-1" and p["error_type"] == "connection_error"


def test_response_id_and_finish_reason_fallbacks(analytics):
    from langchain_core.outputs import ChatGeneration, ChatResult

    rudderstack.ai.configure(emit_llm_calls=True)

    class Legacy(ModelNamed):
        message_id: str | None = None
        llm_id: str | None = None

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            message = AIMessage(content="ok", id=self.message_id, usage_metadata=USAGE)
            return ChatResult(
                generations=[ChatGeneration(message=message, generation_info={"finish_reason": "length"})],
                llm_output={"id": self.llm_id} if self.llm_id else None,
            )

    handler = RudderStackCallbackHandler()
    with ai_interaction(user_id="u"):
        Legacy(messages=iter([]), llm_id="chatcmpl-legacy").invoke("q", config={"callbacks": [handler]})
        Legacy(messages=iter([]), message_id="msg_provider_1").invoke("q", config={"callbacks": [handler]})
        Legacy(messages=iter([]), message_id="run-abc").invoke("q", config={"callbacks": [handler]})
    calls = [e["properties"] for e in analytics.named("ai_llm_response_received")]
    assert [c.get("response_id") for c in calls] == ["chatcmpl-legacy", "msg_provider_1", None]
    assert [c["finish_reason"] for c in calls] == ["length"] * 3
    assert [c["model"] for c in calls] == ["fake-model-1"] * 3


def test_empty_agent_name_and_finish_reason_are_absent(analytics):
    message = AIMessage(
        content="ok", usage_metadata=USAGE, response_metadata={"model_name": "m", "finish_reason": ""}
    )
    handler = RudderStackCallbackHandler(agent_name="")
    GenericFakeChatModel(messages=iter([message])).invoke(
        "q", config={"callbacks": [handler], "metadata": {"user_id": "u", "agent_name": ""}}
    )
    p = analytics.one("ai_response_received")["properties"]
    assert "finish_reason" not in p and "agent_name" not in p["usage_breakdown"][0]


USAGE = {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}


def test_handler_only_on_the_model_warns_once(analytics, caplog, monkeypatch):
    import rudderstack.ai.langchain as integration

    monkeypatch.setattr(integration, "_warned_detached", False)
    graph_module = pytest.importorskip("langgraph.graph")
    handler = RudderStackCallbackHandler()
    model = GenericFakeChatModel(
        messages=iter([ai("a", "gpt-4o-mini", 10, 2), ai("b", "gpt-4o-mini", 10, 2)]), callbacks=[handler]
    )

    def two_calls(state):
        model.invoke("one")
        model.invoke("two")
        return {}

    graph = graph_module.StateGraph(graph_module.MessagesState)
    graph.add_node("n", two_calls)
    graph.add_edge(graph_module.START, "n")
    graph.add_edge("n", graph_module.END)
    with caplog.at_level("WARNING", logger="rudderstack.ai"):
        graph.compile().invoke({"messages": [("user", "q")]})
    warnings = [r for r in caplog.records if "config" in r.getMessage() and r.levelname == "WARNING"]
    assert len(warnings) == 1  # once, not per call
    # Each model call stays its own interaction (the handler never sees the graph run end), as in Node.js.
    assert len(analytics.named("ai_response_received")) == 2


def test_wrapped_client_inside_handler_owned_graph_is_its_own_interaction(analytics, server):
    """Documented limitation: the handler can't make its interaction current for code inside the run."""
    graph_module = pytest.importorskip("langgraph.graph")
    client = wrap_openai(openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0))

    def answer(state):
        client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": "q"}])
        return {}

    graph = graph_module.StateGraph(graph_module.MessagesState)
    graph.add_node("answer", answer)
    graph.add_edge(graph_module.START, "answer")
    graph.add_edge("answer", graph_module.END)
    app = graph.compile()
    config = {"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}}
    app.invoke({"messages": [("user", "q")]}, config=config)
    assert [e["properties"]["llm_call_count"] for e in analytics.named("ai_response_received")] == [1, 0]
    analytics.server.reset()
    with ai_interaction(user_id="u"):  # the documented way to join them
        app.invoke({"messages": [("user", "q")]}, config=config)
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1


def test_model_and_stop_reason_from_additional_kwargs(analytics):
    message = AIMessage(
        content="ok",
        usage_metadata=USAGE,
        additional_kwargs={"model": "kw-model", "stop_reason": "max_tokens"},
    )
    ModelNamed(messages=iter([message])).invoke(
        "q", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}}
    )
    p = analytics.one("ai_response_received")["properties"]
    assert p["primary_model"] == "kw-model" and p["finish_reason"] == "max_tokens"


def _usage_streaming_model(**extra_usage):
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk

    class UsageFirst(GenericFakeChatModel):
        """Streams its usage with the first chunk, as some providers do."""

        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            usage = {
                "input_tokens": 50,
                "output_tokens": 1,
                "total_tokens": 51,
                "input_token_details": {"cache_read": 20},
                **extra_usage,
            }
            for text, chunk_usage in (("Hel", usage), ("lo", None)):
                chunk = ChatGenerationChunk(message=AIMessageChunk(content=text, usage_metadata=chunk_usage))
                if run_manager:
                    run_manager.on_llm_new_token(text, chunk=chunk)
                yield chunk

    return UsageFirst(messages=iter([]))


def test_model_stream_still_open_at_interaction_end_is_cancelled_with_usage_so_far(analytics):
    model = _usage_streaming_model()
    with ai_interaction(user_id="u"):
        stream = model.stream("q", config={"callbacks": [RudderStackCallbackHandler()]})
        next(stream)  # the app stops reading but keeps the stream open past the interaction
    stream.close()
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "cancelled" and p["error_type"] == "cancelled"
    assert p["llm_call_count"] == 1 and p["total_input_tokens"] == 50 and p["total_cached_input_tokens"] == 20


def test_model_stream_closed_early_keeps_usage_so_far(analytics):
    model = _usage_streaming_model()
    with ai_interaction(user_id="u"):
        for _ in model.stream("q", config={"callbacks": [RudderStackCallbackHandler()]}):
            break
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "cancelled" and p["llm_call_count"] == 1
    assert p["total_input_tokens"] == 50 and p["total_output_tokens"] == 1
    assert "total_reasoning_tokens" not in p  # unreported stays absent, never 0


@pytest.mark.parametrize(
    "details",
    [
        {"output_token_details": {"reasoning": 7}},
        {"output_token_details": {"reasoning_tokens": 7}},
        {"output_tokens_details": {"reasoning_tokens": 7}},
        {"completion_tokens_details": {"reasoning_tokens": 7}},
    ],
)
def test_model_stream_closed_early_keeps_reasoning_so_far(analytics, details):
    model = _usage_streaming_model(output_tokens=10, **details)
    with ai_interaction(user_id="u"):
        for _ in model.stream("q", config={"callbacks": [RudderStackCallbackHandler()]}):
            break
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "cancelled" and p["total_reasoning_tokens"] == 7


def test_handler_owned_interactions_are_not_classified(analytics):
    rudderstack.ai.configure(classifier={"classify": lambda turn: {"intent": "x", "outcome": "resolved"}})
    GenericFakeChatModel(messages=iter([ai("hi", "gpt-4o-mini", 10, 2)])).invoke(
        "q", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}}
    )
    rudderstack.ai.flush()
    assert analytics.names() == ["ai_user_prompt_created", "ai_response_received"]


def test_a_model_run_tagged_with_a_langgraph_node_warns_like_a_constructor_handler(
    analytics, caplog, monkeypatch
):
    """A model run LangGraph tagged with its node, outside any interaction the handler knows (as Node.js)."""
    import rudderstack.ai.langchain as integration

    monkeypatch.setattr(integration, "_warned_detached", False)
    model = GenericFakeChatModel(messages=iter([ai("a", "gpt-4o-mini", 10, 2)]))
    with caplog.at_level("WARNING", logger="rudderstack.ai"):
        model.invoke(
            "q", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"langgraph_node": "n"}}
        )
    assert [r for r in caplog.records if "config" in r.getMessage() and r.levelname == "WARNING"]


def test_a_failed_call_whose_cause_a_wrapper_recorded_is_not_counted_again(analytics):
    from langchain_core.language_models.chat_models import BaseChatModel

    from rudderstack.ai._core import mark_recorded

    class Failing(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "failing"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            inner = RuntimeError("provider down")
            mark_recorded(inner)  # what a wrapped provider client does
            raise ValueError("context overflow") from inner

    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="openai", model="m", error_type="api_error")
        with pytest.raises(ValueError, match="context overflow"):
            Failing().invoke("q", config={"callbacks": [RudderStackCallbackHandler()]})
    assert analytics.one("ai_response_received")["properties"]["llm_call_count"] == 1


def test_tool_call_count_counts_tool_runs_only(analytics):
    """Tool calls a model asks for are counted when a tool run executes them, not from the message."""
    message = AIMessage(
        content="",
        tool_calls=[{"name": "lookup_order", "args": {"order_id": "7"}, "id": "call_1", "type": "tool_call"}],
        usage_metadata=USAGE,
        response_metadata={"model_name": "gpt-4o-mini"},
    )
    GenericFakeChatModel(messages=iter([message])).invoke(
        "q", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}}
    )
    assert analytics.one("ai_response_received")["properties"]["tool_call_count"] == 0


def test_an_owned_interaction_untouched_for_ten_minutes_is_swept_as_cancelled(analytics, monkeypatch):
    """LangChain fires no callback when a consumer abandons a stream: a stale owned run is ended later."""
    import uuid

    import rudderstack.ai.langchain as integration

    now = [1000.0]
    monkeypatch.setattr(integration, "_clock", lambda: now[0])
    handler = RudderStackCallbackHandler()
    handler.on_chain_start({}, {}, run_id=uuid.uuid4(), metadata={"user_id": "u"})  # never ends
    now[0] += 9 * 60
    handler.on_chain_start({}, {}, run_id=uuid.uuid4(), metadata={"user_id": "u"})
    assert analytics.named("ai_response_received") == []  # not stale yet
    now[0] += 61
    handler.on_chain_start({}, {}, run_id=uuid.uuid4(), metadata={"user_id": "u"})
    [swept] = analytics.named("ai_response_received")
    assert swept["properties"]["response_status"] == "cancelled"
    now[0] += 30  # swept at most once a minute
    handler.on_chain_start({}, {}, run_id=uuid.uuid4(), metadata={"user_id": "u"})
    assert len(analytics.named("ai_response_received")) == 1


def test_open_runs_are_bounded(analytics):
    import uuid

    seen = []
    rudderstack.ai.configure(limits={"max_map_entries": 2}, on_error=lambda error, info: seen.append(info))
    handler = RudderStackCallbackHandler()
    with ai_interaction(user_id="u"):
        for _ in range(3):
            handler.on_chain_start({}, {}, run_id=uuid.uuid4())  # never end
    assert len(handler._runs) == 2
    assert seen == [{"kind": "limit_reached", "where": "langchain.runs"}]


def test_runs_of_an_interaction_the_app_ended_are_swept(analytics, monkeypatch):
    """App-owned runs whose callbacks never end are forgotten once the app ends their interaction."""
    import uuid

    import rudderstack.ai.langchain as integration

    now = [1000.0]
    monkeypatch.setattr(integration, "_clock", lambda: now[0])
    handler = RudderStackCallbackHandler()
    with ai_interaction(user_id="u"):
        handler.on_chain_start({}, {}, run_id=uuid.uuid4())  # never ends
    assert len(handler._runs) == 1
    now[0] += 61
    handler.on_chain_start({}, {}, run_id=uuid.uuid4(), metadata={"user_id": "u"})
    assert len(handler._runs) == 1  # only the new run


SECRET = "my card is 4111 1111 1111 1111"


class Frozen(Exception):
    """A provider error that takes no attributes, its message holding the prompt."""

    def __setattr__(self, name, value):
        raise AttributeError(name)


class LazyBody(Exception):
    """A provider error whose ``error`` property fails while parsing a body that holds the prompt."""

    @property
    def error(self):
        raise ValueError(f"unparsable body: {SECRET}")


def _failing_model(error):
    from langchain_core.language_models.chat_models import BaseChatModel

    class Failing(BaseChatModel):
        @property
        def _llm_type(self):
            return "failing"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise error

    return Failing()


@pytest.mark.parametrize("error", [Frozen(SECRET), LazyBody(SECRET)], ids=["frozen", "lazy-body"])
def test_a_failed_call_logs_the_error_type_only(analytics, caplog, error):
    with caplog.at_level("DEBUG"), pytest.raises(type(error)):
        _failing_model(error).invoke(
            "q", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}}
        )
    assert SECRET not in caplog.text  # neither our debug log nor LangChain's repr() of a callback error
    p = analytics.one("ai_response_received")["properties"]
    assert p["response_status"] == "error" and p["llm_call_count"] == 1


class _RateLimited(Exception):
    status_code = 429


def test_model_stream_failing_after_its_usage_keeps_that_usage(analytics):
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk

    class UsageThenRateLimited(GenericFakeChatModel):
        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            usage = {
                "input_tokens": 50,
                "output_tokens": 3,
                "total_tokens": 53,
                "input_token_details": {"cache_read": 20},
                "output_token_details": {"reasoning": 2},
            }
            chunk = ChatGenerationChunk(message=AIMessageChunk(content="Hel", usage_metadata=usage))
            if run_manager:
                run_manager.on_llm_new_token("Hel", chunk=chunk)
            yield chunk
            raise _RateLimited("slow down")

    rudderstack.ai.configure(emit_llm_calls=True)
    model = UsageThenRateLimited(messages=iter([]))
    with pytest.raises(_RateLimited), ai_interaction(user_id="u"):
        for _ in model.stream("q", config={"callbacks": [RudderStackCallbackHandler()]}):
            pass
    call = analytics.one("ai_llm_response_received")["properties"]
    assert (call["input_tokens"], call["output_tokens"], call["error_type"]) == (50, 3, "rate_limit")
    assert (call["cached_input_tokens"], call["reasoning_tokens"]) == (20, 2)
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["total_input_tokens"], p["error_type"]) == (1, 50, "rate_limit")


def test_a_chain_failing_in_app_code_is_app_error(analytics):
    def boom(_):
        raise ValueError("bad state")

    with pytest.raises(ValueError, match="bad state"):
        RunnableLambda(boom).invoke(
            "q", config={"callbacks": [RudderStackCallbackHandler()], "metadata": {"user_id": "u"}}
        )
    assert analytics.one("ai_response_received")["properties"]["error_type"] == "app_error"
