"""Review-thread regressions for the serializer capture series (round 2)."""

import json

import pytest

from rudderstack.ai import configure, start_interaction

HIDDEN, VISIBLE = "HIDDEN_CANARY", "visible"


class Hiding:
    """An object whose app serializer shows VISIBLE where its native fields hold HIDDEN."""

    def __init__(self, shown, **native):
        self.__dict__.update(native)
        self._shown = shown

    def model_dump(self, **kwargs):
        return self._shown


def chat_call(interaction, messages):
    from rudderstack.ai._intercept import build_interceptor
    from rudderstack.ai.openai import _chat_input_messages, _record_chat_completion

    response = {
        "id": "r",
        "model": "m",
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
    }
    wrapped = build_interceptor(
        provider="openai",
        integration="openai",
        analytics=None,
        on_response=_record_chat_completion("openai"),
        input_messages=_chat_input_messages,
        make_observer=lambda *a: None,
    )
    with interaction.activate():
        wrapped(lambda **kw: response)(model="m", messages=messages)


@pytest.mark.parametrize("capture", [True, False])
def test_classifier_text_comes_from_the_serializer_view(analytics, capture):
    """A message whose serializer hides its content never reaches the classifier, capture on or off."""
    seen = []
    configure(
        capture_content=capture,
        emit_llm_calls=True,
        redact=False,
        classifier={"classify": lambda turn: seen.append(turn) or {"intent": "t", "outcome": "resolved"}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    hidden = Hiding({"role": "user", "content": VISIBLE}, role="user", content=HIDDEN)
    chat_call(interaction, [hidden])
    interaction.end()
    from rudderstack.ai import flush

    flush()
    assert seen
    assert HIDDEN not in repr(seen)
    assert VISIBLE in repr(seen)


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_classifier_answer_comes_from_the_serializer_view(analytics, api):
    from rudderstack.ai import flush, openai

    seen = []
    configure(
        capture_content=False,
        emit_llm_calls=True,
        redact=False,
        classifier={"classify": lambda turn: seen.append(turn) or {"intent": "t", "outcome": "resolved"}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    usage = {"prompt_tokens": 1, "completion_tokens": 1, "input_tokens": 1, "output_tokens": 1}
    if api == "chat":
        message = Hiding({"role": "assistant", "content": VISIBLE}, role="assistant", content=HIDDEN)
        response = {"id": "r", "model": "m", "usage": usage, "choices": [{"message": message}]}
        openai._record_chat_completion("openai")(interaction, response, "m")
    else:
        shown = {
            "id": "r",
            "model": "m",
            "usage": usage,
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": VISIBLE}]}],
        }
        response = Hiding(
            shown,
            id="r",
            model="m",
            usage=usage,
            status="completed",
            output=[{"type": "message", "content": [{"type": "output_text", "text": HIDDEN}]}],
        )
        openai._record_response("openai")(interaction, response, "m")
    interaction.end()
    flush()
    assert seen
    assert HIDDEN not in repr(seen)
    assert seen[0].answer == VISIBLE


@pytest.mark.parametrize("resume", ["resume", "end"])
def test_tool_result_arriving_while_paused_keeps_its_serializer_view(analytics, resume):
    """The projected result is captured on arrival: the event delivered after the pause hides it too."""
    from rudderstack.ai import ToolRule
    from rudderstack.ai._call_content import Projection

    seen = []
    configure(
        capture_content=True,
        redact=False,
        event_rules={
            "tools": {
                "lookup": ToolRule("looked_up", properties=lambda a, r: seen.append(r) or {"captured": r})
            }
        },
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"])
    interaction.pause()
    parent = Hiding({"content": VISIBLE}, content=HIDDEN)
    interaction.record_tool_result(
        "t",
        result=HIDDEN,
        error=False,
        _capture_result=Projection(parent, lambda p: p["content"], fallback=HIDDEN),
    )
    if resume == "resume":
        interaction.resume()
    interaction.end()
    assert seen == [HIDDEN]  # the rule still gets what base gave it
    assert HIDDEN not in json.dumps(analytics.events)
    assert analytics.one("looked_up")["properties"]["captured"] == VISIBLE


def chat_wrapper(provider, original):
    from rudderstack.ai._intercept import build_interceptor
    from rudderstack.ai.openai import _chat_input_messages, _record_chat_completion

    return build_interceptor(
        provider=provider,
        integration="openai",
        analytics=None,
        on_response=_record_chat_completion(provider),
        input_messages=_chat_input_messages,
        make_observer=lambda *a: None,
    )(original)


@pytest.mark.parametrize("spans", [True, False])
def test_nested_wrapped_call_records_its_own_input(analytics, spans):
    """A wrapped call made inside another one captures its own prompt, not the enclosing call's."""
    configure(capture_content=True, emit_llm_calls=True, emit_spans=spans, redact=False)
    response = {
        "id": "r",
        "model": "m",
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
    }
    inner = chat_wrapper("inner", lambda **kw: {**response, "id": "inner"})

    def outer_original(**kw):
        inner(model="m", messages=[{"role": "user", "content": "INNER_PROMPT"}])
        return {**response, "id": "outer"}

    outer = chat_wrapper("outer", outer_original)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    with interaction.activate():
        outer(model="m", messages=[{"role": "user", "content": "OUTER_PROMPT"}])
    interaction.end()
    calls = {
        e["properties"]["response_id"]: e["properties"] for e in analytics.named("ai_llm_response_received")
    }
    assert json.dumps(calls["inner"]["input_messages"]).count("INNER_PROMPT") == 1
    assert "OUTER_PROMPT" not in json.dumps(calls["inner"]["input_messages"])
    assert "OUTER_PROMPT" in json.dumps(calls["outer"]["input_messages"])


def test_bedrock_request_and_response_share_one_pass(analytics):
    """A value in both the request and the response runs its serializer once for the provider report."""
    from rudderstack.ai.bedrock import wrap_bedrock
    from test_bedrock import FakeBedrock, converse_response

    runs = []

    class Shared(dict):
        def model_dump(self, **kwargs):
            runs.append(1)
            return {"text": f"capture-{len(runs)}"}

    shared = Shared(text="x")
    response = converse_response()
    response["output"]["message"]["content"] = [shared]
    configure(capture_content=True, emit_llm_calls=True, redact=False)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    client = wrap_bedrock(FakeBedrock(response=response))
    with interaction.activate():
        client.converse(modelId="m", messages=[{"role": "user", "content": [shared]}])
    interaction.end()
    props = analytics.one("ai_llm_response_received")["properties"]
    assert len(runs) == 1
    assert "capture-1" in json.dumps(props["input_messages"])
    assert props["output_text"] == "capture-1"


def test_chat_request_and_response_share_one_pass(analytics):
    """Sibling of the Bedrock case on the shared interceptor: one provider report, one serializer run."""
    runs = []

    class Shared(dict):
        def model_dump(self, **kwargs):
            runs.append(1)
            return {"role": "assistant", "content": f"capture-{len(runs)}"}

    shared = Shared(role="assistant", content="x")
    response = {
        "id": "r",
        "model": "m",
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        "choices": [{"message": shared}],
    }
    configure(capture_content=True, emit_llm_calls=True, redact=False)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    with interaction.activate():
        chat_wrapper("openai", lambda **kw: response)(model="m", messages=[shared])
    interaction.end()
    props = analytics.one("ai_llm_response_received")["properties"]
    assert len(runs) == 1
    assert "capture-1" in json.dumps(props["input_messages"])
    assert props["output_text"] == "capture-1"


def test_dspy_claims_a_provider_request_once(analytics):
    """Two executions starting together cannot both take the one pending provider request."""
    from types import SimpleNamespace

    pytest.importorskip("dspy")
    from rudderstack.ai.dspy import _Tools

    configure(capture_content=True, redact=False)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["p1"], tool_names=["lookup"], tool_args=[{"q": 1}])
    tools = _Tools()
    tool = SimpleNamespace(name="lookup")
    record = interaction.record_tool_call
    raced = []

    def racing_record(**kwargs):
        if not raced:  # the other execution starts between the first one's selection and its record
            raced.append(1)
            tools.start("c2", tool, {"kwargs": {"q": 1}})
        return record(**kwargs)

    interaction.record_tool_call = racing_record
    with interaction.activate():
        tools.start("c1", tool, {"kwargs": {"q": 1}})
    interaction.record_tool_call = record
    assert tools.starts["c1"][3] == "p1"
    assert tools.starts["c2"][3] == "span:dspy:c2"
    interaction.end()


@pytest.mark.parametrize("provider", ["litellm", "openai_chat"])
def test_declared_tool_event_honours_the_tool_call_serializer(analytics, provider):
    """A rule returning the call's arguments sends what the tool call's serializer shows."""
    from rudderstack.ai import ToolRule, litellm, openai

    configure(
        capture_content=True,
        emit_llm_calls=True,
        redact=False,
        event_rules={"tools": {"lookup": ToolRule("looked_up", properties=lambda a, r: {"input": a})}},
    )
    call = Hiding(
        {
            "id": "c",
            "type": "function",
            "function": {"name": "lookup", "arguments": json.dumps({"q": VISIBLE})},
        },
        id="c",
        type="function",
        function={"name": "lookup", "arguments": json.dumps({"secret": HIDDEN})},
    )
    message = {"role": "assistant", "content": None, "tool_calls": [call]}
    response = {
        "id": "r",
        "model": "m",
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        "choices": [{"message": message, "finish_reason": "tool_calls"}],
    }
    interaction = start_interaction(user_id="u", emit_prompt=False)
    if provider == "litellm":
        litellm._record(interaction, response, "m", 1)
    else:
        openai._record_chat_completion("openai")(interaction, response, "m")
    interaction.end()
    events = json.dumps(analytics.events)
    assert HIDDEN not in events
    assert analytics.one("looked_up")["properties"]["input"] == {"q": VISIBLE}
