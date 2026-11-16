"""SDK-6911 shared recognition, lifecycle, wire payload and span parity."""

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

import rudderstack.ai as ai
from rudderstack.ai._core import call_details

FIXTURE = json.loads(
    (Path(__file__).resolve().parents[1] / "spec/fixtures/structured-output-v0.1.json").read_bytes()
)
REASON = "structured output: forced tool with no result"


def setup(c=None):
    ai.configure(
        tool_breakdown=True,
        emit_llm_calls=True,
        event_rules={
            "tools": {
                "Schema": {"event": "schema_done", "when": lambda a, r: False}
                if c and c.get("suppressed_event")
                else "schema_done",
                "lookup": "lookup_done",
            }
        },
    )


def exclusions(caplog):
    return [r.getMessage() for r in caplog.records if REASON in r.getMessage()]


def emit_tool_event(interaction, tool_id):
    # The fixture reports an event independently of a result or execution span.
    call = interaction._tool_calls_by_id[tool_id]
    call.error = False
    call.resolved = True
    interaction._fire_tool_event(call)


@pytest.mark.parametrize(
    "c",
    FIXTURE["cases"]
    + [
        variant
        for c in FIXTURE["lifecycle_cases"]
        for variant in (c, {**c, "name": f"{c['name']} on same instance", "in_process": True})
    ],
    ids=lambda c: c["name"],
)
def test_shared_lifecycle(analytics, caplog, c):
    from rudderstack.ai._structured_output import forced_tool_name

    caplog.set_level(logging.DEBUG, logger="rudderstack.ai")
    forced = forced_tool_name(c["request"])
    assert forced == c["expected"]["forced_tool"]
    setup(c)
    interaction = ai.start_interaction(user_id="u")
    interaction.record_call(provider="openai", model="gpt-4o", input_tokens=10, output_tokens=5)
    tool = c["response_tool"]
    fields = {"tool_call_ids": [tool.get("id")], "tool_names": [tool["name"]], "tool_args": [tool["args"]]}
    if not c.get("no_tool"):
        if c.get("emitted"):
            interaction.record_tool_call(**fields)
            emit_tool_event(interaction, tool["id"])
        with call_details({"forced_tool_name": forced}):
            interaction.record_tool_call(**fields)
    if c.get("result_before_pause"):
        interaction.record_tool_result(tool.get("id"), result=c["result"])
    if c.get("pause"):
        snapshot = interaction.pause(reason="approval")
        assert len(analytics.named("schema_done")) == int(bool(c.get("result_before_pause")))
        assert not exclusions(caplog)
        if c.get("result_before_pause"):
            assert not snapshot.get("pending_tools")
        else:
            assert len(snapshot["pending_tools"]) == 1
            assert snapshot["pending_tools"][0]["tool_call_id"] == tool["id"]
            assert snapshot["pending_tools"][0]["structured_candidate"] is True
            assert "args" not in snapshot["pending_tools"][0]
        if c.get("in_process"):
            interaction.resume()
        else:
            interaction = ai.start_interaction(resume=json.loads(json.dumps(snapshot)))
    if c.get("empty_result"):
        interaction.record_tool_result(tool["id"])
    if "result" in c and not c.get("result_before_pause"):
        kwargs = {"_tool_name": c["result_name"]} if c.get("result_name") else {}
        interaction.record_tool_result(tool.get("id"), result=c["result"], **kwargs)
    interaction.end()
    interaction.end()
    final = analytics.named("ai_response_received")[-1]["properties"]
    assert final["tool_call_count"] == c["expected"]["tool_call_count"]
    assert sum(t["call_count"] for t in final.get("tool_breakdown", [])) == final["tool_call_count"]
    if "segment_tool_call_counts" in c["expected"]:
        segments = [event["properties"] for event in analytics.named("ai_response_received")]
        counts = [segment["tool_call_count"] for segment in segments]
        breakdowns = [
            sum(tool["call_count"] for tool in segment.get("tool_breakdown", [])) for segment in segments
        ]
        assert (sum(counts), sum(breakdowns), counts, breakdowns) == (
            c["expected"]["total_tool_call_count"],
            c["expected"]["total_tool_call_count"],
            c["expected"]["segment_tool_call_counts"],
            c["expected"]["segment_tool_call_counts"],
        )
    assert (
        len(analytics.named("schema_done") + analytics.named("lookup_done")) == c["expected"]["tool_events"]
    )
    excluded = (
        not c.get("no_tool")
        and forced == tool["name"]
        and "result" not in c
        and not c.get("empty_result")
        and (not c.get("emitted") or c.get("suppressed_event"))
    )
    assert len(exclusions(caplog)) == int(bool(excluded))
    if excluded:
        assert tool["name"] in exclusions(caplog)[0] and tool["id"] in exclusions(caplog)[0]
    assert len(analytics.named("ai_llm_response_received")) == 1
    first = analytics.named("ai_response_received")[0]["properties"]
    assert (first["llm_call_count"], first["total_input_tokens"], first["total_output_tokens"]) == (1, 10, 5)


PROVIDERS = [c for c in FIXTURE["cases"] if c.get("provider") and c["provider"] != "vercel"]


def invoke(c, stream, asynchronous=False):
    from rudderstack.ai.anthropic import wrap_anthropic
    from rudderstack.ai.bedrock import wrap_bedrock
    from rudderstack.ai.google_genai import wrap_google_genai
    from rudderstack.ai.openai import wrap_openai

    response = iter(c["provider_stream"]) if stream else c["provider_response"]

    async def frames():
        for frame in c["provider_stream"]:
            yield frame

    async def acall(**kwargs):
        return frames() if stream else response

    def call(**kwargs):
        return response

    method = acall if asynchronous else call
    params = {"model": "gpt-4o", "messages": [], **c["request"], "stream": stream}
    if c["provider"] == "openai-chat":
        return wrap_openai(
            SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=method)))
        ).chat.completions.create(**params)
    if c["provider"] == "openai-responses":
        return wrap_openai(SimpleNamespace(responses=SimpleNamespace(create=method))).responses.create(
            **params
        )
    if c["provider"] == "anthropic":
        return wrap_anthropic(SimpleNamespace(messages=SimpleNamespace(create=method))).messages.create(
            **params
        )
    if c["provider"] == "bedrock":
        client = wrap_bedrock(
            SimpleNamespace(converse=lambda **k: response, converse_stream=lambda **k: {"stream": response})
        )
        result = getattr(client, "converse_stream" if stream else "converse")(
            **{"modelId": "claude-sonnet-4-5", "messages": [], **c["request"]}
        )
        return result["stream"] if stream else result
    client = wrap_google_genai(
        SimpleNamespace(models=SimpleNamespace(generate_content=method, generate_content_stream=method))
    )
    return getattr(client.models, "generate_content_stream" if stream else "generate_content")(
        **{"model": "gemini-2.5-flash", "contents": [], **c["request"]}
    )


@pytest.mark.parametrize("c", PROVIDERS, ids=lambda c: c["name"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_shared_provider_payloads(analytics, c, stream, asynchronous):
    if asynchronous and c["provider"] == "bedrock":
        pytest.skip("boto3 is synchronous")
    if stream and "provider_stream" not in c:
        pytest.skip("native response format fixture is non-streaming")
    setup()
    with ai.ai_interaction(user_id="u"):
        result = invoke(c, stream, asynchronous)
        if asynchronous:
            result = await result
        if stream:
            if asynchronous:
                async for _ in result:
                    pass
            else:
                list(result)
        else:
            assert result is c["provider_response"]
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["tool_call_count"], p["total_input_tokens"], p["total_output_tokens"]) == (
        1,
        0,
        10,
        5,
    )
    assert not p.get("tool_breakdown") and not analytics.named("schema_done")


@pytest.mark.parametrize("c", FIXTURE["span_cases"], ids=lambda c: c["name"])
def test_shared_spans(analytics, caplog, c):
    pytest.importorskip("opentelemetry.sdk", reason="needs the tracing extra")
    from opentelemetry.sdk.trace import ReadableSpan
    from opentelemetry.trace import SpanContext

    from rudderstack.ai.tracing._product_events import record_span

    setup()
    caplog.set_level(logging.DEBUG, logger="rudderstack.ai")
    with ai.ai_interaction(user_id="u") as interaction:
        for i, attributes in enumerate(
            [c["attributes"], *([c["result_attributes"]] if "result_attributes" in c else [])]
        ):
            span = ReadableSpan(
                name="chat",
                context=SpanContext(1, i + 1, False),
                start_time=1_000_000_000,
                end_time=1_100_000_000,
                attributes={
                    "rudderstack.interaction_id": interaction.id,
                    "gen_ai.operation.name": "chat",
                    "gen_ai.request.model": "gpt-4o",
                    "gen_ai.usage.input_tokens": 10,
                    "gen_ai.usage.output_tokens": 5,
                    **attributes,
                },
            )
            record_span(span, analytics.client)
    assert (
        analytics.one("ai_response_received")["properties"]["tool_call_count"]
        == c["expected_tool_call_count"]
    )
    assert len(analytics.named("schema_done")) == c["expected_tool_call_count"]
    assert len(exclusions(caplog)) == (0 if c["expected_tool_call_count"] or c.get("no_exclusion") else 1)


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_langchain_structured_output_through_provider_wrapper(analytics, server, asynchronous):
    pytest.importorskip("langchain_openai")
    import openai
    from langchain_openai import ChatOpenAI
    from pydantic import BaseModel

    from rudderstack.ai.langchain import RudderStackCallbackHandler
    from rudderstack.ai.openai import wrap_openai

    class Schema(BaseModel):
        """An answer."""

        answer: str

    setup()
    c = next(c for c in PROVIDERS if c["provider"] == "openai-chat")
    server.script("chat", {"json": c["provider_response"]})
    model = ChatOpenAI(model="gpt-4o", api_key="test", base_url=f"{server.url}/v1", max_retries=0)
    if asynchronous:
        raw = openai.AsyncOpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0)
        model.async_client = wrap_openai(raw).chat.completions
    else:
        raw = openai.OpenAI(api_key="test", base_url=f"{server.url}/v1", max_retries=0)
        model.client = wrap_openai(raw).chat.completions
    structured = model.with_structured_output(Schema, method="function_calling")
    with ai.ai_interaction(user_id="u"):
        config = {"callbacks": [RudderStackCallbackHandler()]}
        result = (
            await structured.ainvoke("answer", config=config)
            if asynchronous
            else structured.invoke("answer", config=config)
        )
        assert result.answer == "yes"
    p = analytics.one("ai_response_received")["properties"]
    assert (p["llm_call_count"], p["tool_call_count"], p["total_input_tokens"], p["total_output_tokens"]) == (
        1,
        0,
        10,
        5,
    )
    assert not analytics.named("schema_done")


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize("override", [False, True])
def test_gemini_python_config_and_chat_defaults(analytics, typed, chat, override):
    from google.genai import types

    from rudderstack.ai.google_genai import wrap_google_genai

    setup()
    c = next(c for c in PROVIDERS if c["provider"] == "gemini")
    config = {
        "tool_config": {"function_calling_config": {"mode": "ANY", "allowed_function_names": ["Schema"]}}
    }
    if typed:
        config = types.GenerateContentConfig(**config)
    response = c["provider_response"]
    if chat:
        owner = SimpleNamespace(
            _config=config,
            _model="gemini-2.5-flash",
            get_history=lambda **k: [],
            send_message=lambda **k: response,
            send_message_stream=lambda **k: iter([]),
        )
        client = wrap_google_genai(SimpleNamespace(chats=SimpleNamespace(create=lambda **k: owner)))
        method = client.chats.create(model="gemini-2.5-flash", config=config).send_message
        params = {"message": "answer"}
        if override:
            params["config"] = types.GenerateContentConfig(temperature=0.5) if typed else {"temperature": 0.5}
    else:
        client = wrap_google_genai(
            SimpleNamespace(models=SimpleNamespace(generate_content=lambda **k: response))
        )
        method = client.models.generate_content
        params = {"model": "gemini-2.5-flash", "contents": "answer", "config": config}
    with ai.ai_interaction(user_id="u"):
        assert method(**params) is response
    p = analytics.one("ai_response_received")["properties"]
    assert p["tool_call_count"] == int(chat and override) and p["llm_call_count"] == 1


@pytest.mark.parametrize(
    ("events", "outcome"),
    [(events, outcome) for events in [False, True] for outcome in ["result", "empty result", "span"]]
    + [(True, "emitted event")],
)
def test_outcome_before_candidate_recognition(analytics, events, outcome):
    ai.configure(tool_breakdown=True, event_rules={"tools": {"Schema": "schema_done"}} if events else None)
    interaction = ai.start_interaction(user_id="u")
    fields = {"tool_call_ids": ["schema"], "tool_names": ["Schema"]}
    interaction.record_tool_call(**fields)
    if outcome == "result":
        interaction.record_tool_result("schema", result={"ok": True})
    elif outcome == "empty result":
        interaction.record_tool_result("schema")
    elif outcome == "span":
        interaction.record_tool_call(**fields, span=True)
    else:
        emit_tool_event(interaction, "schema")
        assert len(analytics.named("schema_done")) == int(events)
    with call_details({"forced_tool_name": "Schema"}):
        interaction.record_tool_call(**fields)
    interaction.end()
    p = analytics.one("ai_response_received")["properties"]
    assert p["tool_call_count"] == 1
    assert p["tool_breakdown"][0]["call_count"] == 1
    assert len(analytics.named("schema_done")) == int(events)


@pytest.mark.parametrize("events", [False, True])
def test_span_recorded_before_candidate_call(analytics, events):
    ai.configure(tool_breakdown=True, event_rules={"tools": {"Schema": "schema_done"}} if events else None)
    interaction = ai.start_interaction(user_id="u")
    fields = {"tool_call_ids": ["schema"], "tool_names": ["Schema"]}
    interaction.record_tool_call(**fields, span=True)
    with call_details({"forced_tool_name": "Schema"}):
        interaction.record_tool_call(**fields)
    interaction.end()
    assert analytics.one("ai_response_received")["properties"]["tool_call_count"] == 1
    assert len(analytics.named("schema_done")) == int(events)
