"""Serializer capture regressions and shared contract driver."""

import json
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict, field_serializer

from mcp_transport_support import checked_write as checked_write
from rudderstack.ai import _call_content as content
from serializer_support import counting_payload as counting_payload


@pytest.mark.parametrize("buffer", [bytes, bytearray, memoryview])
def test_byte_field_serializer_runs(buffer):
    class Payload(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True)
        payload: object

        @field_serializer("payload")
        def serialize(self, value):
            return "APP-TEXT"

    assert content.strip_binary(Payload(payload=buffer(b"secret"))) == {"payload": "APP-TEXT"}


def test_repeated_duck_serializer_runs_once():
    Payload = counting_payload()

    value = Payload()
    assert content.strip_binary([value, value]) == [{"public": 1}, {"public": 1}]
    assert value.calls == 1


def test_serializer_failure_is_null():
    class Payload:
        secret = "HIDDEN_CANARY"

        def model_dump(self, **kwargs):
            raise ValueError("broken")

    assert content.strip_binary({"value": Payload()}) == {"value": None}


FIXTURE = json.loads((Path(__file__).parents[1] / "spec/fixtures/serializer-capture-v0.1.json").read_text())
MODULE_SCENARIOS = {"shared_value", "python_duck_model_dump", "python_field_serializer"}


def build_descriptor(value, counts):
    if isinstance(value, list):
        return [build_descriptor(v, counts) for v in value]
    if not isinstance(value, dict):
        return value
    if "binary" in value:
        return {"bytes": bytes, "bytearray": bytearray, "memoryview": memoryview}[value["binary"]](
            b"PRIVATE_BINARY_CANARY"
        )
    kind = value.get("$container")
    if kind is None:
        return {k: build_descriptor(v, counts) for k, v in value.items()}
    if kind == "bytes":
        return bytes(value["values"])
    if kind == "cycle":
        result = build_descriptor(value["value"], counts)
        result[value["self_key"]] = result
        return result
    fields = build_descriptor(value.get("fields", {}), counts)
    if kind == "byte_field_serializer":

        class Payload(BaseModel):
            model_config = ConfigDict(arbitrary_types_allowed=True)
            payload: object

            @field_serializer("payload")
            def serialize(self, v):
                counts.append("python")
                return value["serialized"]

        return Payload(**fields)

    class Payload:
        def __init__(self):
            self.__dict__.update(fields)

        def model_dump(self, **kwargs):
            counts.append(kwargs["mode"])
            if kind == "throwing_serializer":
                raise ValueError("broken")
            if kind == "throwing_getter_output":

                class Broken(dict):
                    def items(self):
                        raise ValueError("getter")

                return Broken(public="visible")
            serialized_text = json.dumps(value["serialized"]).replace("{n}", str(len(counts)))
            import re

            serialized_text = re.sub(
                r"\{field:([^}]+)\}", lambda m: str(getattr(self, m[1])), serialized_text
            )
            serialized = json.loads(serialized_text)
            return build_descriptor(serialized, [])

    return Payload()


@pytest.mark.parametrize(
    "case",
    [
        c
        for c in FIXTURE["cases"]
        if "python" in c["applies_to"] and c["setup"]["scenario"] in MODULE_SCENARIOS
    ],
    ids=lambda c: c["id"],
)
def test_capture_module_fixture(case):
    counts = []
    setup = case["setup"]
    value = build_descriptor(setup["value"], counts)
    if setup["scenario"] == "shared_value":
        actual = content.capture_value([value] * setup["occurrences"])
        assert actual == case["expect"]["decoded"]["occurrences"]
    else:
        if setup.get("nested"):
            value = {"child": value}
        actual = content.capture_value(value)
        expected = case["expect"]["decoded"]["captured_value"]
        assert actual == expected
    assert counts == ["python"]


@pytest.mark.parametrize("spans", [False, True])
def test_provider_projection_reads_serializer_view(analytics, spans):
    from types import SimpleNamespace

    from rudderstack.ai import configure, start_interaction
    from rudderstack.ai.openai import _record_chat_completion

    counts = []
    request_message = build_descriptor(
        {
            "$container": "hiding_serializer",
            "fields": {"role": "user", "content": "HIDDEN_CANARY"},
            "serialized": {"role": "user", "content": "visible"},
        },
        counts,
    )
    response_message = build_descriptor(
        {
            "$container": "hiding_serializer",
            "fields": {"role": "assistant", "content": "HIDDEN_CANARY"},
            "serialized": {"role": "assistant", "content": "visible"},
        },
        counts,
    )
    response = SimpleNamespace(
        id="r",
        model="m",
        choices=[SimpleNamespace(message=response_message, finish_reason="stop")],
        usage=None,
    )
    configure(capture_content=True, emit_llm_calls=True, emit_spans=spans, redact=False)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    _record_chat_completion("openai")(interaction, response, "m", _request={"messages": [request_message]})
    interaction.end()
    props = analytics.one("ai_llm_response_received")["properties"]
    assert props["input_messages"][0]["parts"][0]["content"] == "visible"
    assert props["output_text"] == "visible"
    assert "HIDDEN_CANARY" not in json.dumps(analytics.events)
    assert counts == ["python", "python"]


@pytest.mark.parametrize("spans", [False, True])
def test_tool_size_and_rule_properties_share_pass(analytics, spans):
    from rudderstack.ai import ToolRule, configure, start_interaction

    counts = []
    result = build_descriptor(
        {
            "$container": "counting_serializer",
            "fields": {"secret": "HIDDEN_CANARY"},
            "serialized": {"public": "capture-{n}"},
        },
        counts,
    )
    received = []

    def properties(args, value):
        received.append(value)
        return {"custom": value}

    configure(
        capture_content=True,
        emit_llm_calls=True,
        emit_spans=spans,
        redact=False,
        event_rules={"tools": {"lookup": ToolRule(event="looked_up", properties=properties)}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"])
    interaction.record_tool_result("t", result=result, error=False)
    interaction.end()
    props = analytics.one("looked_up")["properties"]
    assert props["custom"] == {"public": "capture-1"}
    assert props["result_size_bytes"] == 22
    assert received == [result]
    assert counts == ["python"]


@pytest.mark.parametrize("success", [False, True])
@pytest.mark.parametrize("closure", ["none", "capture", "connection", "request", "during_handler"])
@pytest.mark.asyncio
async def test_mcp_capture_waits_for_write(analytics, monkeypatch, success, closure):
    from types import SimpleNamespace

    from rudderstack.ai import mcp as m

    counts = []
    value = build_descriptor(
        {
            "$container": "counting_serializer",
            "fields": {"secret": "HIDDEN_CANARY"},
            "serialized": {"public": "capture-{n}"},
        },
        counts,
    )
    mw = object.__new__(m._Middleware)
    call = SimpleNamespace(
        name="lookup", event_name="lookup", args={}, schema={}, position=None, continuation=False
    )
    req = SimpleNamespace(method="tools/call")
    monkeypatch.setattr(mw, "_owns_request_context", lambda name: False)
    mw.listing = SimpleNamespace(tool_schema=lambda *a: schema())

    async def schema():
        return {}

    monkeypatch.setattr(mw, "_tool_call", lambda *a, **kw: (a[0], call))
    monkeypatch.setattr(mw, "_watch_elicitation", lambda *a: None)
    monkeypatch.setattr(mw, "_ended", lambda req, completed=None: None)
    monkeypatch.setattr(mw, "_tool_properties", lambda *a, **kw: {})
    events = []
    monkeypatch.setattr(mw, "_send", lambda event, req, props, **kw: events.append(props))
    monkeypatch.setattr(mw, "_declared_event", lambda *a, **kw: None)
    mw.capabilities = mw.feedback_capabilities = None
    mw.use_global_rules, mw.rules = False, None
    req.params = {"name": "lookup"}
    writes = m._ResponseWrites()
    capture = m._ResponseCapture(1, "tools/call", claimed=True)
    capture.writer = SimpleNamespace(_write_stream=SimpleNamespace(writes=writes))
    if closure == "capture":
        capture.flush()
    elif closure == "connection":
        writes.close()
    elif closure == "request":
        writes.track(capture)
        writes.close_request(1)
    token = m._response.set(capture)
    try:

        async def next_call(ctx):
            if closure == "during_handler":
                writes.close()
            return {"content": [{"type": "text", "text": value}], "isError": False}

        result = await mw._tools_call(None, next_call, req)
        assert result["content"][0]["text"] is value
        assert counts == []
        capture.flush(success)
        assert counts == (["python"] if success and closure == "none" else [])
        assert len(events) == 1
    finally:
        m._response.reset(token)


@pytest.mark.parametrize("after_end", [False, True])
def test_manual_span_capture_and_failure_null(analytics, after_end):
    from rudderstack.ai import configure, span, start_interaction
    from test_emit_spans import attrs

    counts = []
    value = build_descriptor(
        {
            "$container": "counting_serializer",
            "fields": {"secret": "HIDDEN_CANARY"},
            "serialized": {"public": "capture-{n}"},
        },
        counts,
    )
    failed = build_descriptor(
        {"$container": "throwing_serializer", "fields": {"secret": "HIDDEN_CANARY"}}, []
    )
    configure(emit_spans=True, capture_content=True, redact=False)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    with (
        interaction.activate(),
        span(
            name="manual",
            operation="retrieval",
            attributes={"input.value": value, "output.value": value, "failed": failed},
        ),
    ):
        assert counts == []
        if after_end:
            interaction.end()
    interaction.end()
    actual = attrs(analytics.one("ai_otel_span"))
    assert actual["input.value"] == actual["output.value"] == {"public": "capture-1"}
    assert actual["failed"] is None
    assert counts == ["python"]


def test_span_context_capture_off_is_guarded(analytics):
    from rudderstack.ai import ai_context, configure, span, start_interaction

    errors = []
    configure(
        emit_spans=True, capture_content=False, redact=False, on_error=lambda exc, info: errors.append(info)
    )
    accepted = []

    class Context:
        secret = "PRIVATE_CONTEXT_CANARY"

        def model_dump(self, **kwargs):
            accepted.append(interaction.pause())
            return {"public": "safe"}

    with ai_context(context={"custom": Context()}):
        interaction = start_interaction(user_id="u", emit_prompt=False)
    with interaction.activate(), span(name="manual", operation="retrieval"):
        pass
    interaction.end()
    assert accepted == [None]
    assert analytics.one("ai_otel_span")["context"]["custom"] == {"public": "safe"}
    assert "PRIVATE_CONTEXT_CANARY" not in json.dumps(analytics.events)
    assert any(e["kind"] == "pause_refused" for e in errors)


KNOWN_CASE_IDS = frozenset(
    [
        "P1-request-message-spans-false",
        "P1-request-message-spans-true",
        "P1-hidden-tool-result-spans-false",
        "P1-hidden-tool-result-spans-true",
        "P1-response-spans-false",
        "P1-response-spans-true",
        "P1-tool-arguments-spans-false",
        "P1-tool-arguments-spans-true",
        "P1-tool-event-result-spans-false",
        "P1-tool-event-result-spans-true",
        "P1-responses-custom-tool-input-spans-false",
        "P1-responses-custom-tool-input-spans-true",
        "P1-agents-argument-fallback-spans-false",
        "P1-agents-argument-fallback-spans-true",
        "P1-manual-report-spans-false",
        "P1-manual-report-spans-true",
        "P1-mcp-result-spans-false",
        "P1-mcp-result-spans-true",
        "P1-manual-span-attribute",
        "P1-manual-span-event",
        "P1-manual-span-context-capture-off",
        "P1-inherited-span-context-capture-off",
        "P1-wrapper-span-context-capture-off",
        "P1-framework-openai-agents",
        "P1-framework-claude-agent",
        "P1-framework-langchain",
        "P1-framework-crewai",
        "P1-framework-dspy",
        "P2-throwing-serializer-placeholder",
        "P2-record-call-tool-arguments-spans-false",
        "P2-record-call-tool-arguments-spans-true",
        "P2-record-tool-result-spans-false",
        "P2-record-tool-result-spans-true",
        "P2-responses-custom-tool-input-spans-false",
        "P2-responses-custom-tool-input-spans-true",
        "P2-agents-argument-fallback-spans-false",
        "P2-agents-argument-fallback-spans-true",
        "P2-throwing-getter-output-manual-span-attribute",
        "P2-throwing-getter-output-record-call-tool-arguments",
        "P2-serializer-reentry",
        "P3-raw-bytes-spans-false",
        "P3-serializer-text-spans-false",
        "P3-raw-bytes-spans-true",
        "P3-serializer-text-spans-true",
        "P3-serializer-text-masked",
        "P3-serializer-redaction-hook",
        "P3-capture-off-no-content",
        "P1-request-message-spans-false-sync-stream",
        "P1-request-message-spans-false-async-nonstream",
        "P1-request-message-spans-false-async-stream",
        "P1-request-message-spans-true-sync-stream",
        "P1-request-message-spans-true-async-nonstream",
        "P1-request-message-spans-true-async-stream",
        "P1-response-spans-false-sync-stream",
        "P1-response-spans-false-async-nonstream",
        "P1-response-spans-false-async-stream",
        "P1-response-spans-true-sync-stream",
        "P1-response-spans-true-async-nonstream",
        "P1-response-spans-true-async-stream",
        "P1-request-anthropic-spans-false",
        "P1-request-anthropic-spans-true",
        "P1-request-google-spans-false",
        "P1-request-google-spans-true",
        "P1-request-bedrock-spans-false",
        "P1-request-bedrock-spans-true",
        "P1-tracing-message-spans-false",
        "P1-tracing-message-spans-true",
        "S3-field-serializer-bytes-direct-spans-false",
        "S3-field-serializer-bytes-direct-spans-true",
        "S3-field-serializer-bytes-nested-spans-false",
        "S3-field-serializer-bytes-nested-spans-true",
        "S3-field-serializer-bytearray-direct-spans-false",
        "S3-field-serializer-bytearray-direct-spans-true",
        "S3-field-serializer-bytearray-nested-spans-false",
        "S3-field-serializer-bytearray-nested-spans-true",
        "S3-field-serializer-memoryview-direct-spans-false",
        "S3-field-serializer-memoryview-direct-spans-true",
        "S3-field-serializer-memoryview-nested-spans-false",
        "S3-field-serializer-memoryview-nested-spans-true",
        "S3-duck-model-dump",
        "N1-provider-call-spans-false",
        "N1-provider-call-spans-true",
        "N1-tool-call-spans-false",
        "N1-tool-call-spans-true",
        "N1-tool-result-spans-false",
        "N1-tool-result-spans-true",
        "N1-manual-span-spans-true",
        "N1-tool-result-size-capture-false-spans-false",
        "N1-tool-result-size-capture-true-spans-false",
        "N1-tool-result-size-capture-false-spans-true",
        "N1-tool-result-size-capture-true-spans-true",
        "N1-separate-tool-call-result-provider-reports-spans-false",
        "N1-separate-tool-call-result-provider-reports-spans-true",
        "N2-shared-object-identity",
        "N2-shared-map-identity",
        "N2-shared-slice-identity",
        "N2-cycle-in-return",
        "N3-twins-wrapper-first-spans-false",
        "N3-twins-wrapper-first-spans-true",
        "N3-twins-span-first-spans-false",
        "N3-twins-span-first-spans-true",
        "N3-same-source-repeat",
        "N4-mcp-success-write-success-spans-false",
        "N4-mcp-success-write-success-spans-true",
        "N4-mcp-success-write-failure-spans-false",
        "N4-mcp-success-write-failure-spans-true",
        "N4-mcp-error-content-write-success-spans-false",
        "N4-mcp-error-content-write-success-spans-true",
        "N4-mcp-error-content-write-failure-spans-false",
        "N4-mcp-error-content-write-failure-spans-true",
        "N4-mcp-error-structured-content-write-success-spans-false",
        "N4-mcp-error-structured-content-write-success-spans-true",
        "N4-mcp-error-structured-content-write-failure-spans-false",
        "N4-mcp-error-structured-content-write-failure-spans-true",
        "N4-python-mcp-v1-json-mode-rules",
        "N4-adapter-python-mcp-v1",
        "N4-adapter-python-mcp-v2",
        "N2-python-parent-child-separate-reports-spans-false",
        "N2-python-parent-child-separate-reports-spans-true",
        "M1-mutate-after-return-spans-false",
        "M2-mutate-between-reports-spans-false",
        "M1-mutate-after-return-spans-true",
        "M2-mutate-between-reports-spans-true",
        "I1-anthropic-sync",
        "I1-anthropic-async",
        "I1-google-sync",
        "I1-google-async",
        "I1-openai-agents-sync",
        "I1-openai-agents-async",
        "I2-mcp-when",
        "I2-mcp-properties",
        "I2-mcp-classify-tool-error",
        "I3-app-result-sync",
        "I3-app-result-async",
        "I3-agents-hook-exception",
        "I4-exporter-filter",
        "I4-exporter-identity",
        "I4-exporter-extra-properties",
        "C2-prototype-context-limit",
        "C2-prototype-timeout",
        "C2-prototype-connection-error",
        "C2-non-enumerable-fields-context-limit",
        "C2-non-enumerable-fields-timeout",
        "C2-non-enumerable-fields-connection-error",
        "C3-mcp-is-error",
        "C3-mcp-meta-status",
        "C3-mcp-structured-status",
        "C3-tool-successful-false",
        "C4-span-error-type-original",
        "C4-classifier-evaluator-capture-text",
        "C4-classifier-evaluator-capture-off",
        "B2-callback-map-when",
        "B2-callback-map-properties",
        "B2-callback-struct-when",
        "B2-callback-struct-properties",
        "B2-callback-pointer-when",
        "B2-callback-pointer-properties",
        "B2-callback-typed_container-when",
        "B2-callback-typed_container-properties",
        "H1-input-pointer-spans-false",
        "H1-input-pointer-spans-true",
        "H1-arguments-pointer-spans-false",
        "H1-arguments-pointer-spans-true",
        "H1-arguments-map-spans-false",
        "H1-arguments-map-spans-true",
        "H1-arguments-slice-spans-false",
        "H1-arguments-slice-spans-true",
        "H1-manual-pointer-spans-true",
        "H2-serializer-output-cap-4-spans-false",
        "H2-serializer-output-cap-1000-spans-false",
        "H3-receiver-weak-refs-spans-false",
        "H2-serializer-output-cap-4-spans-true",
        "H2-serializer-output-cap-1000-spans-true",
        "H3-receiver-weak-refs-spans-true",
        "L1-late-google-typed-config-sync",
        "L1-late-google-typed-config-async",
        "L1-late-openai-chat-typed-tool-choice-sync",
        "L1-late-openai-chat-typed-tool-choice-async",
        "L1-late-openai-chat-dict-tool-choice-sync",
        "L1-late-openai-chat-dict-tool-choice-async",
        "L2-manual-span-after-end",
        "L3-pause-in-process",
        "L3-pause-json-restore",
        "L4-pause-from-provider-report",
        "L4-pause-from-tool-result",
        "L4-pause-from-manual-span",
        "L4-pause-from-span-context",
        "L4-pause-from-mcp-result",
        "L4-end-from-serializer",
        "L5-cancelled-openai-chat-spans-false",
        "L5-cancelled-openai-chat-spans-true",
        "L5-cancelled-openai-responses-spans-false",
        "L5-cancelled-openai-responses-spans-true",
        "L5-cancelled-anthropic-spans-false",
        "L5-cancelled-anthropic-spans-true",
        "L5-cancelled-google-spans-false",
        "L5-cancelled-google-spans-true",
        "L5-cancelled-bedrock-spans-false",
        "L5-cancelled-bedrock-spans-true",
        "L4-request-controls-not-captured-early",
        "D1-serializer",
        "D1-failure-null-no-field-walk",
        "D1-raw-bytes-and-serializer-text",
        "D1-per-report-counter",
        "D1-post-write-mcp",
        "D1-base-callback-inputs",
        "D1-known-counter-limits",
        "D1-no-stale-field-walk-claim",
        "P2-schema-omission-input_messages-spans-false",
        "P2-schema-omission-output_text-spans-false",
        "P2-schema-omission-output_tool_calls-spans-false",
        "P2-schema-omission-input_messages-spans-true",
        "P2-schema-omission-output_text-spans-true",
        "P2-schema-omission-output_tool_calls-spans-true",
        "M3-request-handoff-sync-nonstream-spans-false",
        "M3-request-handoff-async-nonstream-spans-false",
        "M3-request-handoff-sync-stream-spans-false",
        "M3-request-handoff-async-stream-spans-false",
        "M3-request-handoff-sync-nonstream-spans-true",
        "M3-request-handoff-async-nonstream-spans-true",
        "M3-request-handoff-sync-stream-spans-true",
        "M3-request-handoff-async-stream-spans-true",
        "M4-mcp-delivered-python_mcp_v1-result",
        "M4-mcp-delivered-python_mcp_v1-error",
        "L5-mcp-handler-duration-python_mcp_v1-success",
        "L5-mcp-handler-duration-python_mcp_v1-error",
        "L5-mcp-handler-duration-python_mcp_v1-slow_serializer",
        "M4-mcp-delivered-python_mcp_v2-result",
        "M4-mcp-delivered-python_mcp_v2-error",
        "L5-mcp-handler-duration-python_mcp_v2-success",
        "L5-mcp-handler-duration-python_mcp_v2-error",
        "L5-mcp-handler-duration-python_mcp_v2-slow_serializer",
        "N4-python-mcp-v1-json-only-when-status",
        "N4-python-mcp-v1-json-only-when-statusCode",
        "N4-python-mcp-v1-json-only-when-meta",
        "N4-python-mcp-v1-json-only-properties-status",
        "N4-python-mcp-v1-json-only-properties-statusCode",
        "N4-python-mcp-v1-json-only-properties-meta",
        "N4-python-mcp-v1-json-only-classify_tool_error-status",
        "N4-python-mcp-v1-json-only-classify_tool_error-statusCode",
        "N4-python-mcp-v1-json-only-classify_tool_error-meta",
    ]
)


def record_value(interaction, value, **kwargs):
    from_span = kwargs.pop("from_span", False)
    record = interaction.record_span_call if from_span else interaction.record_call
    if from_span:
        kwargs.update(started_ns=1, ended_ns=2)
    return record(
        provider="openai", model="m", output_tool_calls=[{"name": "lookup", "arguments": value}], **kwargs
    )


def call_value(analytics):
    return analytics.named("ai_llm_response_received")[-1]["properties"]["output_tool_calls"][0].get(
        "arguments"
    )


@pytest.mark.parametrize(
    "case",
    [c for c in FIXTURE["cases"] if "python" in c["applies_to"]],
    ids=lambda c: c["id"],
)
def test_shared_serializer_fixture(analytics, monkeypatch, case):
    assert case["id"] in KNOWN_CASE_IDS, f"unknown applicable case: {case['id']}"
    exercise_fixture(case, analytics, monkeypatch)


def test_shared_serializer_fixture_rejects_unknown_applicable_id():
    case = {"id": "unknown-python-case", "applies_to": ["python"]}
    with pytest.raises(AssertionError, match="unknown applicable case: unknown-python-case"):
        test_shared_serializer_fixture(None, None, case)


def invoke_provider_fixture(interaction, recorder, response, request, setup, build=None, entered=None):
    """Run the selected sync/async API and consume its stream through the real interceptor."""
    import asyncio

    from rudderstack.ai._intercept import BaseStreamObserver, build_interceptor
    from rudderstack.ai._span import wrapper_details

    class Observer(BaseStreamObserver):
        def finish(self, status, exc):
            with wrapper_details(self.details, completion=True):
                recorder(interaction, response, "m", 1, request)

    wrapped = build_interceptor(
        provider="openai",
        integration="fixture",
        analytics=None,
        on_response=recorder,
        input_messages=build,
        make_observer=lambda i, ephemeral, model, *a: Observer(i, ephemeral, model, "openai"),
    )
    streaming = setup.get("stream", False)
    params = {**request, "model": "m", "stream": streaming}
    if setup.get("mode") == "async":

        async def original(**kw):
            if entered is not None:
                entered(kw)
            if streaming:

                async def chunks():
                    yield response

                return chunks()
            return response

        async def invoke():
            with interaction.activate():
                result = await wrapped(original)(**params)
                if streaming:
                    assert [chunk async for chunk in result] == [response]
                else:
                    assert result is response

        asyncio.run(invoke())
    else:

        def original(**kw):
            if entered is not None:
                entered(kw)
            return iter([response]) if streaming else response

        with interaction.activate():
            result = wrapped(original)(**params)
            if streaming:
                assert list(result) == [response]
            else:
                assert result is response


def audit_documented_serializer_behavior(path, text):
    """Count serializer claims without a corresponding executable regression."""
    import re

    claims = {
        "capture accepts": "test_repeated_duck_serializer_runs_once",
        "pydantic v2 uses": "test_byte_field_serializer_runs",
        "serialization runs before": "test_byte_field_serializer_runs",
        "raw bytes in the result": "test_byte_field_serializer_runs",
        "content capture uses": "test_mcp1_json_only_serializer_keeps_base_callback_values",
        "each serializer runs once": "test_repeated_duck_serializer_runs_once",
        "repeated references": "test_tool_size_and_rule_properties_share_pass",
        "pause keeps detached": "test_pending_tool_rule_recaptures_after_resume",
        "`interaction.pause()` keeps detached": "test_pending_tool_rule_recaptures_after_resume",
        "later reports serialize": "test_shared_serializer_fixture",
        "reports retain no new references": "test_projected_answer_siblings_release_response",
        "a failing serializer": "test_accessor_siblings_isolate_null",
        "a top-level field": "test_root_serializer_failure_emits_schema_valid_call",
        "mcp result content is captured": "test_mcp_capture_waits_for_write",
        "mcp v1 has no app middleware": "test_mcp1_json_only_serializer_keeps_base_callback_values",
        "its rule inputs retain": "test_mcp1_json_serializer_callback_and_status_siblings",
        "transports without a write observer": "test_shared_serializer_fixture",
        "callbacks, rules": "test_hidden_parent_tool_results_keep_base_rule_inputs",
        "provider content projections": "test_projected_answer_siblings_release_response",
        "manual span attributes at end": "test_shared_serializer_fixture",
        "`interaction.pause()` is refused": "test_shared_serializer_fixture",
        "known counter limits": "test_shared_serializer_fixture",
        "captured content honours": "test_byte_field_serializer_runs",
        "each value runs once per report": "test_tool_size_and_rule_properties_share_pass",
        "failures produce json": "test_serializer_failure_is_null",
        "mcp captures results only": "test_mcp_capture_waits_for_write",
        "serializers called internally": "test_shared_serializer_fixture",
        "serializers an app serializer calls itself": "test_shared_serializer_fixture",
        "streamed chunks": "test_stream_delta_serializer",
        "openai agents spans": "test_agents_span_and_call_event_serialize_separately",
        "a layer that replaces": "test_send_wrapper_replacement_is_what_events_capture",
        "rules and `classify_tool_error` still get": "test_send_wrapper_replacement_is_what_events_capture",
        "mcp v1 rule inputs keep": "test_mcp1_json_serializer_callback_and_status_siblings",
        "event timestamps": "test_mcp_event_timestamps_stay_at_handler_completion",
        "where the sdk sees only": "test_mcp_capture_waits_for_write",
    }
    paragraphs = text.split("\n\n")
    if path == "docs/privacy.md":
        selected = [
            p
            for p in paragraphs
            if "Capture accepts any callable" in p
            or p.startswith(
                (
                    "Each serializer runs once",
                    "Pause keeps detached",
                    "`Interaction.pause()` keeps detached",
                    "A failing serializer",
                    "MCP result content is captured",
                    "Callbacks, rules, error classification",
                    "Provider content projections",
                    "`Interaction.pause()` is refused",
                    "Known counter limits:",
                )
            )
        ]
    else:
        start = next(i for i, p in enumerate(paragraphs) if "Capture accepts any callable" in p)
        selected = paragraphs[start : start + 4]
        selected += [p for p in paragraphs if p.startswith("Known counter limits:")]
    sources = "\n".join(p.read_text() for p in (Path(__file__).parent).glob("test_serializer*.py"))
    test_names = set(re.findall(r"^(?:async )?def (test_\w+)\(", sources, re.MULTILINE))
    unbacked = []
    for paragraph in selected:
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z\[])", paragraph):
            if sentence.startswith("["):
                continue
            backing = next(
                (test for prefix, test in claims.items() if sentence.lower().startswith(prefix)), None
            )
            if backing not in test_names:
                unbacked.append(sentence)
    return unbacked


STALE_CLAIMS = ("spans on inspects native fields first",)


def audit_declared_documents(setup):
    """Problems in the documents, claims, backing cases and stale locations a documentation case declares."""
    import re

    root = Path(__file__).parents[1]
    problems = []

    def files(entry):
        entry = "docs/privacy.md" if entry == "README.md" else entry
        found = sorted((root / entry).rglob("*.md")) if entry.endswith("/") else [root / entry]
        if entry == "docs/privacy.md":
            found.append(root / "docs/mcp.md")
        return [f for f in found if f.is_file()]

    claims = setup.get("claims_by_sdk", {}).get("python", [])
    for entry in setup.get("documents_by_sdk", {}).get("python") or setup["documents"]:
        texts = [f.read_text() for f in files(entry)]
        if not texts:
            problems.append(f"{entry}: no such document")
        for claim in [] if entry.startswith("spec/") else claims:
            if texts and not any(re.search(claim, t, re.S | re.I) for t in texts):
                problems.append(f"{entry}: claim {claim!r} missing")
    backing = {c["id"] for c in FIXTURE["cases"] if "python" in c["applies_to"]}
    for case_id in setup.get("case_ids_by_sdk", {}).get("python") or setup["case_ids"]:
        if case_id not in backing:
            problems.append(f"{case_id}: no applicable fixture case")
    for entry in setup.get("stale_locations", []):
        texts = [f.read_text() for f in files(entry)]
        if not texts:
            problems.append(f"{entry}: no such document")
        problems += [
            f"{entry}: stale claim {c!r}" for c in STALE_CLAIMS if any(c in t.lower() for t in texts)
        ]
    return problems


def exercise_fixture(case, analytics, monkeypatch):
    import asyncio
    import gc
    import tracemalloc
    import weakref
    from types import SimpleNamespace

    from rudderstack.ai import ToolRule, ai_context, configure, span, start_interaction
    from test_emit_spans import attrs

    setup = dict(case["setup"])
    expected = {**case["expect"], **case.get("expect_by_sdk", {}).get("python", {})}
    if setup["scenario"] == "report_sinks":
        setup["sinks"] = setup.get("sinks_by_sdk", {}).get("python", setup["sinks"])
        expected["decoded"] = {sink: expected["decoded"][sink] for sink in setup["sinks"]}
        if setup["report"] == "tool_call":
            expected["decoded"] = {sink: {"public": "capture-2"} for sink in setup["sinks"]}
            expected["serializer_calls"] = {"value": 2}
            expected["never_emitted"] = ["HIDDEN_CANARY"]
    case = {**case, "setup": setup, "expect": expected}
    scenario = setup["scenario"]
    config = dict(case["config"])
    cap = config.pop("max_calls_per_interaction", None)
    if cap is not None:
        config["limits"] = {"max_calls_per_interaction": cap}
    configure(**config)
    counts = []
    value = build_descriptor(setup.get("value"), counts)
    observed = None
    if scenario in MODULE_SCENARIOS:
        test_capture_module_fixture(case)
        return
    if scenario in {"capture_site", "framework_report", "redaction_hook"}:
        site = setup.get("site", "record_call_tool_arguments")
        if scenario == "framework_report":
            observed = exercise_framework_report(setup["framework"], value=value, analytics=analytics)
            assert observed == expected["decoded"]["captured_value"]
            assert "HIDDEN_CANARY" not in json.dumps(analytics.events)
            return
        if scenario == "redaction_hook":
            seen = []
            configure(redact=lambda text: seen.append(text) or setup["hook_return"])
            site = "manual_span_attribute"
        if site in {"manual_span_context", "inherited_span_context", "wrapper_span_context"}:
            with ai_context(context={setup["context_key"]: value}):
                interaction = start_interaction(user_id="u", emit_prompt=False)
            with interaction.activate(), span(name="retrieval", operation="retrieval"):
                pass
            interaction.end()
            assert (
                analytics.one("ai_otel_span")["context"][setup["context_key"]]
                == expected["decoded"]["context.custom"]
            )
        elif site == "manual_span_attribute":
            with (
                ai_context(user_id="u"),
                span(
                    name="retrieval",
                    operation="retrieval",
                    attributes={setup.get("attribute", "input.value"): value},
                ),
            ):
                pass
            observed = attrs(analytics.one("ai_otel_span"))[setup.get("attribute", "input.value")]
        elif site in {"record_tool_arguments", "record_tool_result"}:
            configure(
                event_rules={
                    "tools": {
                        "lookup": ToolRule(
                            "looked_up",
                            properties=lambda a, r: {"captured": a if site == "record_tool_arguments" else r},
                        )
                    }
                }
            )
            interaction = start_interaction(user_id="u", emit_prompt=False)
            interaction.record_tool_call(
                tool_call_ids=["t"],
                tool_names=["lookup"],
                tool_args=[value] if site == "record_tool_arguments" else None,
            )
            interaction.record_tool_result(
                "t", result=value if site == "record_tool_result" else None, error=False
            )
            interaction.end()
            observed = analytics.one("looked_up")["properties"]["captured"]
        elif site == "mcp_result":
            events = asyncio.run(exercise_mcp(value, analytics, monkeypatch))
            observed = events[-1][1]["captured"]
        elif site == "tracing_report_message":
            interaction = start_interaction(user_id="u", emit_prompt=False)
            interaction.record_span_call(
                provider="openai", model="m", started_ns=1, ended_ns=2, input_messages=[value]
            )
            interaction.end()
            observed = analytics.one("ai_llm_response_received")["properties"]["input_messages"][0]
        elif site in {
            "provider_request_message",
            "provider_response_message",
            "provider_history_tool_result",
            "tracing_message",
            "tracing_report_message",
        }:
            from rudderstack.ai.openai import _record_chat_completion

            request = (
                {"messages": [value]}
                if site != "provider_history_tool_result"
                else {"messages": [{"role": "tool", "tool_call_id": "t", "content": value}]}
            )
            response_message = (
                value if site == "provider_response_message" else {"role": "assistant", "content": "answer"}
            )
            response = SimpleNamespace(
                id="r",
                model="m",
                choices=[SimpleNamespace(message=response_message, finish_reason="stop")],
                usage=None,
            )
            interaction = start_interaction(user_id="u", emit_prompt=False)
            provider = setup.get("provider", "openai")
            if provider == "anthropic":
                from rudderstack.ai.anthropic import _input_messages

                projection = content.Projection(value, lambda v: _input_messages({"messages": [v]}))
                interaction.record_call(provider=provider, model="m", input_messages=projection)
            elif provider == "bedrock":
                from rudderstack.ai.bedrock import _input_messages

                projection = content.Projection(
                    value,
                    lambda v: _input_messages(
                        {"messages": [{"role": v["role"], "content": [{"text": v["content"]}]}]}
                    ),
                )
                interaction.record_call(provider="aws.bedrock", model="m", input_messages=projection)
            elif provider == "google":
                from rudderstack.ai.google_genai import _input_messages

                projection = content.Projection(
                    value,
                    lambda v: _input_messages(None, [{"role": v["role"], "parts": [{"text": v["content"]}]}]),
                )
                interaction.record_call(provider="gcp.gemini", model="m", input_messages=projection)
            else:
                from rudderstack.ai.openai import _chat_input_messages

                invoke_provider_fixture(
                    interaction,
                    _record_chat_completion("openai"),
                    response,
                    request,
                    setup,
                    _chat_input_messages,
                )
            interaction.end()
            props = analytics.one("ai_llm_response_received")["properties"]
            if site == "provider_history_tool_result":
                observed = props["input_messages"][0]["parts"][0]["response"]
            elif site == "provider_response_message":
                observed = {"role": "assistant", "parts": [{"type": "text", "content": props["output_text"]}]}
            else:
                observed = props["input_messages"][0]
        elif site in {"responses_custom_tool_input", "agents_argument_fallback"}:
            from rudderstack.ai.openai import _record_response
            from rudderstack.ai.openai_agents import _call_output

            response = {
                "id": "r",
                "model": "m",
                "status": "completed",
                "output": [{"type": "custom_tool_call", "call_id": "t", "name": "lookup", "input": value}],
            }
            interaction = start_interaction(user_id="u", emit_prompt=False)
            if site == "responses_custom_tool_input":
                _record_response("openai")(interaction, response, "m")
            else:
                interaction.record_call(
                    provider="openai", model="m", **content.projected_fields(response, _call_output)
                )
            interaction.end()
            observed = call_value(analytics)
        elif site == "record_call_tool_arguments":
            interaction = start_interaction(user_id="u", emit_prompt=False)
            record_value(interaction, value)
            interaction.end()
            if config.get("capture_content"):
                observed = call_value(analytics)
            else:
                assert "output_tool_calls" not in analytics.one("ai_llm_response_received")["properties"]
        else:
            raise AssertionError(f"unknown capture site: {site}")
        if "captured_value" in expected.get("decoded", {}):
            assert observed == expected["decoded"]["captured_value"]
        if scenario == "redaction_hook":
            assert seen == expected["hook_inputs"]
    elif scenario in {
        "manual_span",
        "late_manual_span",
        "serializer_end",
        "serializer_pause",
        "serializer_reentry",
    }:
        if scenario == "serializer_pause":
            errors, accepted = [], []
            configure(on_error=lambda exc, info: errors.append(info))
            interaction = start_interaction(user_id="u", emit_prompt=False)
            base_dump = value.model_dump

            def dump(**kw):
                accepted.append(interaction.pause())
                return base_dump(**kw)

            value.model_dump = dump
            site = setup["site"]
            if site == "provider_report":
                record_value(interaction, value)
                observed = call_value(analytics)
            elif site == "tool_result":
                configure(
                    event_rules={
                        "tools": {"lookup": ToolRule("looked_up", properties=lambda a, r: {"captured": r})}
                    }
                )
                interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"])
                interaction.record_tool_result("t", result=value, error=False)
                observed = analytics.one("looked_up")["properties"]["captured"]
            elif site == "mcp_result":
                with interaction.activate():
                    events = asyncio.run(exercise_mcp(value, analytics, monkeypatch))
                observed = events[-1][1]["captured"]
                expected["serializer_calls"] = {"value": 2}
            elif site == "span_context":
                interaction._track_context = {"custom": value}
                with interaction.activate(), span(name="retrieval", operation="retrieval"):
                    pass
                observed = analytics.one("ai_otel_span")["context"]["custom"]
            else:
                with (
                    interaction.activate(),
                    span(name="retrieval", operation="retrieval", attributes={"input.value": value}),
                ):
                    pass
                observed = attrs(analytics.one("ai_otel_span"))["input.value"]
            interaction.end()
            assert accepted == [None] * expected["serializer_calls"]["value"]
            assert any(e.get("kind") == "pause_refused" and e.get("reason") == "in_callback" for e in errors)
            assert observed == expected["decoded"]["captured_value"]
        elif scenario == "serializer_reentry":
            inner = []
            base_dump = value.model_dump

            def dump(**kw):
                inner.append(content.capture_value(value))
                return base_dump(**kw)

            value.model_dump = dump
            assert content.capture_value(value) == expected["decoded"]["outer"]
            assert inner == [None]
        else:
            if scenario == "manual_span":
                value = build_descriptor(setup["attributes"]["input.value"], counts)
                now = [setup["clock"]["start_ms"] * 1_000_000]
                from rudderstack.ai import _span

                monkeypatch.setattr(_span.time, "time_ns", lambda: now[0])
                monkeypatch.setattr(_span, "new_trace_id", lambda: setup["ids"]["trace_ids"][0])
                monkeypatch.setattr(_span, "new_span_id", lambda: setup["ids"]["span_ids"][0])
            interaction = start_interaction(user_id="u", emit_prompt=False)
            if scenario == "serializer_end":
                ended = []
                base_dump = value.model_dump

                def dump(**kw):
                    interaction.end()
                    ended.append(interaction.ended)
                    return base_dump(**kw)

                value.model_dump = dump
            with (
                interaction.activate(),
                span(
                    name=setup.get("name", "retrieval"),
                    operation="retrieval",
                    attributes={"input.value": value},
                ),
            ):
                if scenario == "late_manual_span":
                    interaction.end()
                if scenario == "manual_span":
                    now[0] += setup["advance_ms"] * 1_000_000
            interaction.end()
            actual = analytics.one("ai_otel_span")
            observed = attrs(actual)["input.value"]
            if scenario == "manual_span":
                assert actual["properties"]["duration_ms"] == expected["decoded"]["duration_ms"]
                assert actual["properties"]["trace_id"] == expected["decoded"]["trace_id"]
                assert observed is None
            else:
                assert observed == expected["decoded"]["captured_value"]
            if scenario == "serializer_end":
                assert ended == [expected["interaction_ended_in_callback"]]
    elif scenario in {
        "report_sinks",
        "tool_result_size",
        "separate_tool_reports",
        "mutation",
        "twin_reports",
        "repeat_reports",
        "pause_restore",
    }:
        interaction = start_interaction(user_id="u", emit_prompt=False)
        sink_values = {}

        def pause_without_capture():
            before = list(counts)
            snapshot = interaction.pause()
            assert counts == before, "Pause must not run a serializer"
            for canary in expected.get("never_emitted", []):
                assert canary not in json.dumps(snapshot)
            interaction.resume()
            return snapshot

        if (
            scenario in {"tool_result_size", "report_sinks"}
            and setup.get("report") != "provider_call"
            and setup.get("report") != "manual_span"
        ):
            configure(
                event_rules={
                    "tools": {
                        "lookup": ToolRule(
                            "looked_up",
                            properties=lambda a, r: {
                                "captured": a if setup.get("report") == "tool_call" else r
                            },
                        )
                    }
                }
            )
            interaction.record_tool_call(
                tool_call_ids=["t"],
                tool_names=["lookup"],
                tool_args=[value] if setup.get("report") == "tool_call" else None,
            )
            if setup.get("report") == "tool_call":
                interaction.record_tool_result("t", error=False)
            else:
                interaction.record_tool_result("t", result=value, error=False)
            if scenario == "report_sinks":
                pause_without_capture()
            props = analytics.one("looked_up")["properties"]
            suffix = "input" if setup.get("report") == "tool_call" else "output"
            sink_values[f"tool_event_{suffix}"] = props["captured"]
            sink_values[f"rule_properties_{suffix}"] = props["captured"]
            assert props["captured"] == {"public": "capture-2" if suffix == "input" else "capture-1"}
            if "result_size" in expected:
                assert props["result_size_bytes"] == expected["result_size"]
        elif scenario == "report_sinks" and setup["report"] == "manual_span":
            with (
                interaction.activate(),
                span(
                    name="retrieval",
                    operation="retrieval",
                    attributes={"input.value": value, "output.value": value},
                ),
            ):
                pass
            actual = attrs(analytics.one("ai_otel_span"))
            assert actual["input.value"] == actual["output.value"] == {"public": "capture-1"}
            sink_values["span_attribute"] = actual["input.value"]
            sink_values["otlp"] = actual["output.value"]
            pause_without_capture()
        elif scenario in {"twin_reports", "repeat_reports"}:
            reports = []
            original = content.capture_call_content

            def capture(*a, **kw):
                result = original(*a, **kw)
                reports.append(result["output_tool_calls"][0]["arguments"])
                return result

            monkeypatch.setattr(
                __import__("rudderstack.ai._core", fromlist=["capture_call_content"]),
                "capture_call_content",
                capture,
            )
            order = [False, True] if setup.get("order") == "wrapper_first" else [True, False]
            if scenario == "repeat_reports":
                order = [False, False]
            for from_span in order:
                record_value(interaction, value, response_id=setup["response_id"], from_span=from_span)
            assert reports == expected["decoded"]["report_values"]
            assert len(analytics.named("ai_llm_response_received")) == 1
        elif scenario == "mutation":
            record_value(interaction, value)
            assert call_value(analytics) == expected["decoded"].get(
                "call_input", expected["decoded"].get("call_inputs", [None])[0]
            )
            value.__dict__["text"] = "after"
            # The descriptor's serialized view mutates just as an app's serializer would.
            serialized_before = setup["value"]["serialized"]["text"]
            if serialized_before == "before":
                setup["value"]["serialized"]["text"] = "after"
            if case["id"].startswith("M2"):
                record_value(interaction, value)
                assert call_value(analytics) == expected["decoded"]["call_inputs"][1]
            assert analytics.named("ai_llm_response_received")[0]["properties"]["output_tool_calls"][0][
                "arguments"
            ] == {"text": "before"}
            setup["value"]["serialized"]["text"] = serialized_before
        elif scenario == "pause_restore":
            record_value(interaction, value)
            before = call_value(analytics)
            pending_counts = []
            pending = build_descriptor(setup["pending_tool_value"], pending_counts)
            configure(
                event_rules={
                    "tools": {"lookup": ToolRule("looked_up", properties=lambda a, r: {"captured": a})}
                }
            )
            interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[pending])
            snapshot = interaction.pause()
            assert pending_counts == ["python"]
            for path in expected["snapshot_absent_paths"]:
                section, key = path.split(".")
                assert all(key not in record for record in snapshot.get(section, []))
            if setup["handoff"] == "json_restore":
                snapshot = json.loads(json.dumps(snapshot))
                start_interaction(user_id="u", emit_prompt=False, resume=snapshot).end()
                assert pending_counts == ["python"]
                after_resume = expected["decoded"]["after_resume"]
            else:
                interaction.resume()
                assert pending_counts == ["python"]
                interaction.end()
                assert pending_counts == ["python", "python"]
                after_resume = {"public": "capture-2"}
                expected["never_emitted"] = ["HIDDEN_CANARY"]
            assert before == expected["decoded"]["before_pause"]
            assert analytics.one("looked_up")["properties"]["captured"] == after_resume
            assert counts == ["python"]
            if setup["handoff"] == "json_restore":
                # JSON restore drops pending arguments; an in-process resume keeps them for the rule.
                kept_counts = []
                kept = start_interaction(user_id="u", emit_prompt=False)
                kept.record_tool_call(
                    tool_call_ids=["t2"],
                    tool_names=["lookup"],
                    tool_args=[build_descriptor(setup["pending_tool_value"], kept_counts)],
                )
                kept.pause()
                kept.resume()
                assert kept_counts == ["python"]
                kept.end()
                assert kept_counts == ["python", "python"]
                assert analytics.named("looked_up")[-1]["properties"]["captured"] == {"public": "capture-2"}
                expected["never_emitted"] = ["HIDDEN_CANARY"]
        elif scenario == "separate_tool_reports":
            configure(
                event_rules={
                    "tools": {
                        "lookup": ToolRule("looked_up", properties=lambda a, r: {"input": a, "output": r})
                    }
                }
            )
            interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[value])
            interaction.record_tool_result("t", result=value, error=False)
            record_value(interaction, value)
            assert len(counts) == expected["serializer_calls"]["value"]
            props = analytics.one("looked_up")["properties"]
            assert props["input"] == expected["decoded"]["tool_output"]
            assert props["output"] == expected["decoded"]["tool_output"]
            assert call_value(analytics) == expected["decoded"]["call_arguments"]
        else:
            if setup.get("report") == "provider_call":
                from rudderstack.ai._intercept import build_interceptor
                from rudderstack.ai.openai import _chat_input_messages, _record_chat_completion

                response = {
                    "id": "r",
                    "model": "m",
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "tool_calls": [
                                    {"id": "t", "function": {"name": "lookup", "arguments": value}}
                                ],
                            }
                        }
                    ],
                }
                wrapped = build_interceptor(
                    provider="openai",
                    integration="openai",
                    analytics=None,
                    on_response=_record_chat_completion("openai"),
                    input_messages=_chat_input_messages,
                    make_observer=lambda *a: None,
                )

                def original(**kw):
                    return response

                with interaction.activate():
                    assert (
                        wrapped(original)(
                            model="m", messages=[{"role": "tool", "tool_call_id": "t", "content": value}]
                        )
                        is response
                    )
            else:
                record_value(interaction, value)
            detached = call_value(analytics)
            sink_values["call_event"] = detached
            if config.get("emit_spans"):
                actual = attrs(analytics.one("ai_otel_span"))
                calls = [
                    p
                    for m in actual["gen_ai.output.messages"]
                    for p in m["parts"]
                    if p["type"] == "tool_call"
                ]
                assert calls[0]["arguments"] == detached
                sink_values["wrapper_span"] = calls[0]["arguments"]
                sink_values["otlp"] = actual["gen_ai.input.messages"][0]["parts"][0]["response"]
                # attrs decodes the OTLP AnyValues, checking the encoding as well as the wrapper sink.
                assert actual["gen_ai.input.messages"][0]["parts"][0]["response"] == detached
            pause_without_capture()
            assert detached == {"public": "capture-1"}
        if scenario == "report_sinks":
            for sink, expected_value in expected["decoded"].items():
                assert sink in sink_values, f"unknown applicable sink: {sink}"
                assert sink_values[sink] == expected_value, sink
        interaction.end()
    elif scenario in {"mcp_write", "mcp_callback_inputs", "mcp_classification", "python_mcp_v1_rules"}:
        if scenario == "python_mcp_v1_rules":
            import serializer_capture_mcp as round1_mcp

            observed = asyncio.run(round1_mcp.json_mode_rules(setup, expected, analytics, monkeypatch))
            assert observed["rule_values"] == observed["captured"] == expected["decoded"]["rule_values"]
            events = [
                (e["event"], e["properties"])
                for e in analytics.events
                if e["event"] in {"mcp_tool_called", "looked_up"}
            ]
        else:
            complete = False
            seen = []
            consumer = setup.get("consumer")
            if scenario == "mcp_classification":

                class Result(dict):
                    def model_dump(self, **kw):
                        counts.append("python")
                        return {"structuredContent": {"public": True}}

                fields = {"isError": True, "structuredContent": {}}
                if setup["signal"] == "meta_status":
                    fields["_meta"] = {"com.rudderstack/http_status": setup["status"]}
                elif setup["signal"] == "structured_status":
                    fields["structuredContent"]["status"] = setup["status"]
                value, complete = Result(fields), True
            success = setup.get("write", "success") == "success"

            def before_write():
                assert counts == []
                assert seen == []

            events = asyncio.run(
                exercise_mcp(
                    value,
                    analytics,
                    monkeypatch,
                    success=success,
                    status="error" if consumer == "classify_tool_error" else setup.get("status", "success"),
                    v1=setup.get("adapter") == "python_mcp_v1",
                    complete=complete,
                    consumer=consumer,
                    seen=seen,
                    before_write=before_write,
                    adapter=setup.get("adapter"),
                )
            )
            assert len(events) == 2
            if not success:
                assert counts == [] and "captured" not in events[-1][1]
            elif scenario == "mcp_write" and setup.get("rule_returns_same_value"):
                assert counts == ["python", "python"]
                assert events[-1][1]["captured"] == {
                    "public": expected["decoded"]["rule_result"]["public"].replace("capture-1", "capture-2")
                }
            else:
                assert counts == ["python"]
                if "mcp_result" in expected.get("decoded", {}):
                    assert events[-1][1]["captured"] == expected["decoded"]["mcp_result"]
                if scenario == "mcp_callback_inputs":
                    assert events[-1][0] == "Lookup"
                    assert len(seen) == 1
                    if consumer == "classify_tool_error":
                        assert seen[0][0] == "lookup" and seen[0][1]["structuredContent"] is value
                    else:
                        assert seen[0][0] == {} and seen[0][1] is value
                if scenario == "mcp_classification":
                    assert events[0][1]["error_type"] == expected["error_type"]
                    assert events[0][1]["tool_status"] == expected["tool_status"]
    elif scenario in {"receiver_heap", "serializer_output_heap"}:
        refs = []

        class Receiver:
            def __init__(self):
                self.raw = bytes(setup.get("hidden_buffer_mib", 0) * (1 << 20))

            def model_dump(self, **kw):
                if scenario == "serializer_output_heap":
                    out = SimpleNamespace(
                        text="visible", raw=bytearray(setup["output_buffer_mib"] * (1 << 20))
                    )
                    refs.append(weakref.ref(out))
                    return out
                return setup.get("serializer_return", {"visible": True})

        values = [Receiver() for _ in range(setup.get("reports", 16))]
        receiver_refs = [weakref.ref(v) for v in values]
        interaction = start_interaction(user_id="u", emit_prompt=False)
        tracemalloc.start()
        baseline = tracemalloc.get_traced_memory()[0]
        for v in values:
            if setup.get("site", "").startswith("manual"):
                with (
                    interaction.activate(),
                    span(name="heap", operation="retrieval", attributes={"input.value": v}),
                ):
                    pass
            else:
                record_value(interaction, v)
        del v
        if not setup.get("keep_app_values", True):
            values.clear()
        for ended in [False, True]:
            if ended:
                interaction.end()
            for _ in range(setup["gc_rounds"]):
                gc.collect()
            growth = tracemalloc.get_traced_memory()[0] - baseline
            assert (
                growth
                < expected.get("heap_growth_lt_mib", {}).get("after_end" if ended else "before_end", 16) << 20
            )
            assert sum(ref() is not None for ref in refs) == expected.get("alive_weak_refs", {}).get(
                "after_end" if ended else "before_end", 0
            )
            if case["id"].startswith("H3"):
                values.clear()
                gc.collect()
                assert all(ref() is None for ref in receiver_refs)
        tracemalloc.stop()
    elif scenario in {"late_provider_response", "cancelled_stream", "agents_hook_identity"}:
        import serializer_capture_lifecycle as lifecycle

        if scenario == "agents_hook_identity":
            observed = asyncio.run(lifecycle.exercise_agents_callback_identity_and_exception(analytics))
            assert observed == expected["callback_arguments_same"]
        elif scenario == "cancelled_stream":
            provider = {"openai_chat": "openai-chat", "openai_responses": "openai-responses"}.get(
                setup["provider"], setup["provider"]
            )
            lifecycle.exercise_real_stream_cancel_with_tracing_twin(analytics, provider, config["emit_spans"])
        elif setup["mode"] == "sync":
            lifecycle.exercise_late_real_sync_completion(
                analytics, setup["provider"], setup["control"] != "dict_tool_choice"
            )
        elif setup["provider"] == "google":
            asyncio.run(lifecycle.exercise_late_real_google_completion(analytics))
        else:
            asyncio.run(
                lifecycle.exercise_late_real_openai_completion(
                    analytics, setup["control"] != "dict_tool_choice"
                )
            )
    elif scenario == "app_result_identity":
        from rudderstack.ai._intercept import build_interceptor

        interaction = start_interaction(user_id="u", emit_prompt=False)
        wrapped = build_interceptor(
            analytics=None,
            provider="openai",
            on_response=lambda i, r, *a: record_value(i, r),
            integration="openai",
            make_observer=lambda *a: None,
        )

        if setup["mode"] == "async":

            async def original(**kw):
                return value

            async def invoke():
                with interaction.activate():
                    return await wrapped(original)(model="m")

            result = asyncio.run(invoke())
        else:

            def original(**kw):
                return value

            with interaction.activate():
                result = wrapped(original)(model="m")
        assert (result is value) == expected["app_result_same"]
        interaction.end()
    elif scenario in {"provider_tool_rules", "bedrock_callback_shapes", "function_tool_classification"}:
        received = []
        args = setup.get("arguments", {"query": "order-1"})
        result = (
            build_descriptor(setup.get("result"), [])
            if scenario == "provider_tool_rules"
            else setup.get("result", value)
        )
        if scenario == "provider_tool_rules":
            result.getOrder = lambda: "order-1"

        def properties(a, r):
            received.append((a, r))
            return {"order": "order-1"}

        configure(
            event_rules={
                "tools": {
                    "lookup": ToolRule(
                        "looked_up" if scenario == "bedrock_callback_shapes" else "lookup_done",
                        properties=properties,
                    )
                }
            }
        )
        interaction = start_interaction(user_id="u", emit_prompt=False)
        if scenario == "provider_tool_rules":
            from rudderstack.ai._intercept import build_interceptor
            from rudderstack.ai.anthropic import _record_message
            from rudderstack.ai.bedrock import _record_response as bedrock_response
            from rudderstack.ai.google_genai import _record_response as google_response

            provider = setup["provider"]
            if provider == "anthropic":
                response = {
                    "id": "r",
                    "model": "m",
                    "content": [{"type": "tool_use", "id": "t", "name": "lookup", "input": args}],
                }
                recorder = _record_message(provider)
            elif provider == "openai_agents":
                from rudderstack.ai.openai_agents import RudderStackRunHooks

                response = {
                    "output": [{"type": "function_call", "call_id": "t", "name": "lookup", "arguments": args}]
                }
                hooks = RudderStackRunHooks(interaction)

                def recorder(i, response, *a):
                    hooks._record_response(SimpleNamespace(name="agent", model="m"), response)
            elif provider == "google":
                response = {
                    "responseId": "r",
                    "modelVersion": "m",
                    "candidates": [
                        {
                            "content": {
                                "parts": [{"functionCall": {"id": "t", "name": "lookup", "args": args}}]
                            }
                        }
                    ],
                }
                recorder = google_response("gcp.gemini")
            else:
                response = {
                    "output": {
                        "message": {
                            "content": [{"toolUse": {"toolUseId": "t", "name": "lookup", "input": args}}]
                        }
                    }
                }
                recorder = bedrock_response
            wrapped = build_interceptor(
                analytics=None,
                provider=provider,
                on_response=recorder,
                integration=provider,
                make_observer=lambda *a: None,
            )
            if setup["callback_mode"] == "async":

                async def original(**kw):
                    return response

                async def invoke():
                    with interaction.activate():
                        await wrapped(original)(model="m")

                asyncio.run(invoke())
            else:

                def original(**kw):
                    return response

                with interaction.activate():
                    wrapped(original)(model="m")
        else:
            interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
        if scenario == "function_tool_classification":
            from rudderstack.ai._tool_results import tool_result_outcome

            class Result(dict):
                def model_dump(self, **kw):
                    return {"successful": True}

            result = Result(successful=False)
            interaction.record_tool_result("t", **tool_result_outcome(result=result))
            assert analytics.one("lookup_done")["properties"]["tool_status"] == expected["tool_status"]
            assert analytics.one("lookup_done")["properties"]["error_type"] == expected["error_type"]
        elif scenario == "bedrock_callback_shapes":
            from rudderstack.ai.bedrock import _record_tool_results

            _record_tool_results(
                interaction,
                {
                    "messages": [
                        {"content": [{"toolResult": {"toolUseId": "t", "content": [{"json": result}]}}]}
                    ]
                },
            )
            assert len(received) == 1
            assert received[0][0] == expected["decoded"]["callback_arguments"]
            assert received[0][1] == expected["decoded"]["callback_result"]
            assert type(received[0][0]["quantity"]) is int
        else:
            interaction.record_tool_result("t", result=result, error=False)
            assert received[0][0] is args and received[0][1] is result
            assert result.getOrder() == "order-1"
            assert (
                analytics.one("lookup_done")["properties"]["order"]
                == expected["decoded"]["rule_properties"]["order"]
            )
        interaction.end()
    elif scenario == "native_error_classification":
        from rudderstack.ai._core import error_type_for_exception

        category = setup["category"]
        if category == "context_limit":
            error = type(
                "BadRequestError", (Exception,), {"status_code": 400, "code": "context_length_exceeded"}
            )()
        elif category == "timeout":
            error = TimeoutError()
        else:
            error = ConnectionError()
        error.model_dump = lambda **kw: {}
        assert error_type_for_exception(error) == expected["error_type"]
    elif scenario == "exporter_hook":
        pytest.importorskip("opentelemetry.sdk", reason="needs the tracing extra")
        from rudderstack.ai.tracing._exporter import RudderStackSpanExporter

        class NS(SimpleNamespace):
            pass

        native = NS(
            attributes={"gen_ai.operation.name": "retrieval", "custom": "visible"},
            name="retrieval",
            instrumentation_scope=NS(name="test", version=None),
            get_span_context=lambda: NS(trace_id=1, span_id=2),
            parent=None,
            kind=NS(value=0, name="INTERNAL"),
            start_time=1,
            end_time=2,
            links=[],
            events=[],
            resource=NS(attributes={}),
            status=NS(status_code=NS(value=1), description=None),
        )
        seen = []
        hook = setup["hook"]
        options = {"export_all_spans": True}
        if hook == "filter":
            options["filter"] = lambda s: seen.append(s) or True
        elif hook == "identity":
            options["resolve_identity"] = lambda s: seen.append(s) or {"user_id": "u"}
        elif hook == "extra_properties":
            options["extra_properties"] = lambda s: seen.append(s) or {}
        else:
            options["filter"] = lambda s: seen.append(s) or True
        exporter = RudderStackSpanExporter(analytics.client, **options)
        exporter.export([native])
        assert seen == [native] and seen[0] is native
        if hook == "span_error_type":
            from rudderstack.ai.tracing._product_events import span_error_type

            assert span_error_type(native) == expected["error_type"]
        assert len(analytics.named("ai_otel_span")) == 1
    elif scenario == "python_nested_dumps":
        child_calls = []

        class Child(BaseModel):
            def model_dump(self, **kw):
                child_calls.append(1)
                return {"text": f"pass-{len(child_calls)}"}

        child = Child()

        class Parent:
            def model_dump(self, **kw):
                counts.append("python")
                return {"child": child.model_dump(mode="python")}

        assert content.capture_value(Parent())["child"] == expected["decoded"]["parent_child"]
        assert content.capture_value(child) == expected["decoded"]["separate_child"]
        assert len(child_calls) == 2 and len(counts) == 1
    elif scenario == "turn_consumers":
        from rudderstack.ai import flush
        from rudderstack.ai.openai import _record_chat_completion

        seen = {"classifier": [], "evaluator": []}
        configure(
            classifier={
                "classify": lambda turn: (
                    seen["classifier"].append(turn.answer) or {"intent": "test", "outcome": "resolved"}
                )
            },
            evaluator=lambda turn: seen["evaluator"].append(turn.answer) or [],
        )
        interaction = start_interaction(user_id="u", emit_prompt=False)
        response = {
            "id": "r",
            "model": "m",
            "choices": [{"message": content.Projection(value, lambda v: {"content": v.get("text")})}],
        }
        _record_chat_completion("openai")(interaction, response, "m")
        assert interaction._answer_text == "visible"
        interaction.end()
        assert flush(timeout=5)
        assert seen == {consumer: [text] for consumer, text in expected["consumer_text"].items()}
    elif scenario == "request_control_timing":
        from rudderstack.ai._intercept import build_interceptor

        assert setup["serializer_calls_scope"] == "telemetry"
        interaction = start_interaction(user_id="u", emit_prompt=False)
        telemetry_calls, pause_accepted = [], []

        class Control:
            def __init__(self, serialized):
                self.serialized = serialized
                self.request_reads = 0

            def model_dump(self, **kw):
                # Request-control conversion uses no mode; capture uses mode="python".
                if "mode" in kw:
                    telemetry_calls.append(kw["mode"])
                    pause_accepted.append(interaction.pause() is not None)
                else:
                    self.request_reads += 1
                return self.serialized

        for control in setup["controls"]:
            if control == "typed_tool_choice":
                value = Control({"type": "function", "function": {"name": "answer"}})
                request = {"tool_choice": value}
            elif control == "typed_google_config":
                value = Control({"temperature": 0.1})
                request = {"config": value}
            else:
                raise AssertionError(f"unknown request control: {control}")

            def original(_request=request, _value=value, **kw):
                assert kw == _request
                assert len(telemetry_calls) == expected["serializer_calls"]["sdk_before_provider"]
                assert any(pause_accepted) == expected["pause_accepted_before_provider"]
                assert _value.request_reads == 1
                return {"answer": "visible"}

            wrapped = build_interceptor(
                analytics=None,
                provider="openai" if control == "typed_tool_choice" else "gcp.gemini",
                integration="fixture",
                on_response=lambda *a: None,
                make_observer=lambda *a: None,
            )
            with interaction.activate():
                assert wrapped(original)(**request) == {"answer": "visible"}
        interaction.end()
    elif scenario == "schema_omission":
        field = setup["field"]
        failing = build_descriptor(setup["value"], [])
        nested = build_descriptor(setup["nested_value"], [])
        configure(
            event_rules={"tools": {"lookup": ToolRule("looked_up", properties=lambda a, r: {"nested": r})}}
        )
        interaction = start_interaction(user_id="u", emit_prompt=False)
        fields = {
            "input_messages": [
                {"role": "tool", "parts": [{"type": "tool_call_response", "id": "t", "response": nested}]}
            ],
            "output_tool_calls": [{"name": "lookup", "arguments": nested}],
        }
        fields[field] = failing
        with interaction.activate():
            if config.get("emit_spans"):
                with span(
                    name="llm", operation="chat", attributes={"input.value": failing, "nested": nested}
                ):
                    interaction.record_call(provider="openai", model="m", **fields)
            else:
                interaction.record_call(provider="openai", model="m", **fields)
        interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"])
        interaction.record_tool_result("t", result=nested, error=False)
        interaction.end()
        props = analytics.one("ai_llm_response_received")["properties"]
        for path in expected["absent_paths"]:
            assert path.split(".")[1] not in props, path
        sibling = (
            props["input_messages"][0]["parts"][0]["response"]
            if field == "output_tool_calls"
            else props["output_tool_calls"][0]["arguments"]
        )
        assert sibling is expected["decoded"]["nested_null"]
        assert analytics.one("looked_up")["properties"]["nested"] is None
        assert len(analytics.invalid()) == expected["invalid_event_count"]
        if config.get("emit_spans"):
            actual = attrs(analytics.one("ai_otel_span"))
            assert actual["input.value"] is None and actual["nested"] is None
        analytics.invalid = list  # already asserted; the fixture teardown must not repeat it
    elif scenario == "request_handoff":
        from rudderstack.ai.openai import _chat_input_messages, _record_chat_completion

        response = SimpleNamespace(
            id="r",
            model="m",
            choices=[
                SimpleNamespace(message={"role": "assistant", "content": "answer"}, finish_reason="stop")
            ],
            usage=None,
        )
        provider_input = []

        def entered(kwargs):
            sent = kwargs["messages"][0]["content"]
            provider_input.append(sent.text)  # the field, never the serializer
            sent.text = setup["mutation"]

        interaction = start_interaction(user_id="u", emit_prompt=False)
        invoke_provider_fixture(
            interaction,
            _record_chat_completion("openai"),
            response,
            {"messages": [{"role": "user", "content": value}]},
            setup,
            _chat_input_messages,
            entered,
        )
        interaction.end()
        assert provider_input == [expected["provider_input"]]
        decoded = expected["decoded"]
        props = analytics.one("ai_llm_response_received")["properties"]
        assert props["input_messages"][0]["parts"][0]["content"] == decoded["call_input"]
        if "otlp_input" in decoded:
            actual = attrs(analytics.one("ai_otel_span"))
            assert actual["gen_ai.input.messages"][0]["parts"][0]["content"] == decoded["otlp_input"]
            assert decoded["wrapper_input"] == decoded["otlp_input"]
    elif scenario in {"mcp_delivered", "mcp_handler_duration", "python_mcp_v1_callback_conversion"}:
        import serializer_capture_mcp as round1_mcp

        observed = asyncio.run(round1_mcp.exercise(setup, expected, analytics, monkeypatch))
        for key in ("duration_ms", "timestamp_ms", "declared_timestamp_ms", "ms_since_previous_call"):
            if key in expected:
                assert observed[key] == expected[key], key
        if scenario != "mcp_handler_duration":
            for key, value in expected["decoded"].items():
                assert (
                    observed.get(key) if scenario == "mcp_delivered" else observed["decoded"][key]
                ) == value, key
        for key in ("error_type", "tool_status"):
            if key in expected:
                assert observed[key] == expected[key], key
    elif scenario == "documentation_contract":
        assert expected["stale_claim_count"] == 0
        assert expected["missing_required_contracts"] == 0
        assert audit_declared_documents(setup) == []
        terms = {
            "serializer": ("model_dump", ".dict()"),
            "failure_null_no_field_walk": ("null",),
            "raw_bytes_and_serializer_text": ("bytes", "text"),
            "per_report_counter": ("per report", "detached"),
            "post_write_mcp": ("mcp", "successful", "writ"),
            "base_callback_inputs": ("callbacks", "rules", "classification", "request controls"),
            "known_counter_limits": ("outside",),
            "no_stale_field_walk_claim": ("serializer",),
        }
        for path in ("docs/privacy.md", "spec/CHANGELOG.md"):
            document = (Path(__file__).parents[1] / path).read_text()
            if path == "docs/privacy.md":
                document += "\n\n" + (Path(__file__).parents[1] / "docs/mcp.md").read_text()
            if not path.startswith("spec/"):
                unbacked = audit_documented_serializer_behavior(path, document)
                assert len(unbacked) == expected["unbacked_behavior_lines"], unbacked
            text = document.lower()
            required = terms[setup["contract"].replace("-", "_")]
            if path.startswith("spec/"):
                required = tuple(
                    t for t in required if t not in {"request controls", "detached", "per report"}
                )
            for term in required:
                assert term in text, (path, term)
            if setup["contract"] == "failure-null-no-field-walk":
                assert "without a field walk" in text or "fields are never walked" in text, path
            assert "spans on inspects native fields first" not in text
    else:
        raise AssertionError(f"unknown applicable scenario: {scenario}")
    if scenario == "late_provider_response":
        actual = attrs(analytics.one("ai_otel_span"))
        decoded = {
            "span_output_text": actual["gen_ai.output.messages"][0]["parts"][0]["content"],
            "response_id": actual["gen_ai.response.id"],
            "finish_reasons": actual["gen_ai.response.finish_reasons"],
            "input_tokens": actual["gen_ai.usage.input_tokens"],
            "output_tokens": actual["gen_ai.usage.output_tokens"],
        }
        assert decoded == expected["decoded"]
    for event, count in expected.get("event_counts", {}).items():
        if scenario in {"mcp_write", "python_mcp_v1_rules", "mcp_callback_inputs"}:
            assert sum(name in {event, "Lookup"} for name, _ in events) == count
        else:
            assert len(analytics.named(event)) == count, event
    payload = json.dumps(analytics.events, default=str)
    for canary in expected.get("never_emitted", []):
        assert canary not in payload
    if "value" in expected.get("serializer_calls", {}) and scenario not in {
        "mutation",
        "separate_tool_reports",
        "twin_reports",
        "repeat_reports",
    }:
        assert len(counts) == expected["serializer_calls"]["value"]


async def exercise_mcp(
    value,
    analytics,
    monkeypatch,
    *,
    success=True,
    status="success",
    v1=False,
    complete=False,
    consumer=None,
    seen=None,
    before_write=None,
    adapter=None,
):
    from types import SimpleNamespace

    from rudderstack.ai import ToolRule
    from rudderstack.ai import mcp as m

    mw = object.__new__(m._Middleware)
    mw.handshake_seen = not v1
    mw.classify_tool_error = None
    mw._capture_content = True
    mw.use_global_rules = False
    if consumer is not None:

        def when(a, r):
            if consumer == "when":
                seen.append((a, r))
            return True

        def properties(a, r):
            if consumer == "properties":
                seen.append((a, r))
            return {"id": getattr(r, "id", -1)}

        if consumer == "classify_tool_error":
            mw.classify_tool_error = lambda name, r: seen.append((name, r)) or "api_error"
        mw.rules = {"lookup": ToolRule("Lookup", when=when, properties=properties)}
    else:
        mw.rules = {"lookup": ToolRule("looked_up", properties=lambda a, r: {"captured": r})}
    mw.capabilities = mw.feedback_capabilities = None
    call = SimpleNamespace(
        name="lookup", event_name="lookup", args={}, schema={}, position=None, continuation=False
    )
    req = SimpleNamespace(method="tools/call", params={"name": "lookup"}, request_id=1)
    monkeypatch.setattr(mw, "_owns_request_context", lambda name: False)

    async def schema(*args):
        return {}

    mw.listing = SimpleNamespace(tool_schema=schema)
    monkeypatch.setattr(mw, "_tool_call", lambda *a, **kw: (a[0], call))
    monkeypatch.setattr(mw, "_watch_elicitation", lambda *a: None)
    monkeypatch.setattr(mw, "_ended", lambda req, completed=None: None)
    monkeypatch.setattr(mw, "_tool_properties", lambda *a, **kw: {})
    monkeypatch.setattr(mw, "_common", lambda req: {})
    events = []
    monkeypatch.setattr(mw, "_send", lambda event, req, props, **kw: events.append((event, props)))

    async def next_call(ctx):
        return value if complete else {"isError": status != "success", "structuredContent": value}

    if adapter == "http":
        import importlib

        import mcp.types as types

        from rudderstack.ai import _mcp_v2

        modern = pytest.importorskip("mcp.server._streamable_http_modern", reason="needs mcp 2.x")
        manager = importlib.import_module("mcp.server.streamable_http_manager")

        async def respond(request_id, coro):
            await coro
            return types.JSONRPCResponse(jsonrpc="2.0", id=request_id, result={})

        async def serve(request_id, send):
            await modern._to_jsonrpc_response(request_id, mw._tools_call(None, next_call, req))
            await send({"type": "http.response.body", "body": b"{}"})

        async def send(message):
            assert message["type"] == "http.response.body"
            assert not events
            if before_write is not None:
                before_write()
            if not success:
                raise OSError("write failed")

        monkeypatch.setattr(modern, "_to_jsonrpc_response", respond)
        monkeypatch.setattr(modern, "handle_modern_request", serve)
        monkeypatch.setattr(manager, "handle_modern_request", serve)
        _mcp_v2._install_modern()
        try:
            await manager.handle_modern_request(1, send)
        except OSError:
            assert not success
        return events

    capture = m._ResponseCapture(1, "tools/call", claimed=True)
    token = m._response.set(capture)
    try:
        await mw._tools_call(None, next_call, req)
        assert events == []
        if before_write is not None:
            before_write()
        if adapter == "python_mcp_v1":
            import mcp.types as types

            from rudderstack.ai._mcp_v1 import _InitializeWriter

            class Stream:
                send = checked_write(events, success)

            writer = _InitializeWriter(Stream(), SimpleNamespace(pending={}), None)
            writer.responses[1] = capture
            wire = SimpleNamespace(
                message=SimpleNamespace(root=types.JSONRPCResponse(jsonrpc="2.0", id=1, result={}))
            )
            try:
                await writer.send(wire)
            except OSError:
                assert not success
        elif adapter == "python_mcp_v2":
            import mcp.types as types

            from rudderstack.ai import _mcp_v2

            class Dispatcher:
                async def _handle_request(self, *args):
                    pass

                _write = checked_write(events, success)

            monkeypatch.setattr(
                _mcp_v2,
                "importlib",
                SimpleNamespace(import_module=lambda name: SimpleNamespace(JSONRPCDispatcher=Dispatcher)),
            )
            _mcp_v2._install_stream()
            writer = Dispatcher()
            capture.writer = writer
            try:
                await writer._write(types.JSONRPCResponse(jsonrpc="2.0", id=1, result={}))
            except OSError:
                assert not success
        else:
            capture.flush(success)
        return events
    finally:
        m._response.reset(token)


@pytest.mark.parametrize("provider", ["openai_chat", "openai_responses", "anthropic", "bedrock"])
def test_hidden_parent_tool_results_keep_base_rule_inputs(analytics, provider):
    from rudderstack.ai import ToolRule, anthropic, bedrock, configure, openai, start_interaction

    class Hidden:
        def __init__(self, **fields):
            self.__dict__.update(fields)
            self.calls = 0

        def model_dump(self, **kw):
            self.calls += 1
            return {}

    seen = []
    configure(
        capture_content=True,
        event_rules={
            "tools": {
                "lookup": ToolRule("lookup_done", properties=lambda a, r: seen.append(r) or {"captured": r})
            }
        },
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"])
    hidden = "HIDDEN_CANARY"
    if provider == "openai_chat":
        parent = Hidden(role="tool", tool_call_id="t", content=hidden)
        openai._record_chat_tool_results(interaction, {"messages": [parent]})
    elif provider == "openai_responses":
        parent = Hidden(type="custom_tool_call_output", call_id="t", output=hidden)
        openai._record_response_tool_results(interaction, {"input": [parent]})
    elif provider == "anthropic":
        parent = Hidden(type="tool_result", tool_use_id="t", content=hidden)
        anthropic._record_tool_results(interaction, {"messages": [{"content": [parent]}]})
    else:
        parent = Hidden(toolUseId="t", content=[{"text": hidden}])
        bedrock._record_tool_results(interaction, {"messages": [{"content": [{"toolResult": parent}]}]})
    interaction.end()
    assert seen == [hidden]
    assert parent.calls == 1
    assert hidden not in json.dumps(analytics.events)


def test_hidden_google_function_response_keeps_original_classification(analytics):
    from rudderstack.ai import ToolRule, configure, start_interaction
    from rudderstack.ai.google_genai import _record_function_responses

    class Response:
        id = "t"
        name = "lookup"
        calls = 0

        def __init__(self):
            self.response = {"output": "HIDDEN_CANARY", "error": "HIDDEN_CANARY"}

        def model_dump(self, **kw):
            self.calls += 1
            return {"response": {"output": "visible"}}

    value, seen = Response(), []
    configure(
        capture_content=True,
        event_rules={
            "tools": {
                "lookup": ToolRule("lookup_done", properties=lambda a, r: seen.append(r) or {"captured": r})
            }
        },
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"])
    _record_function_responses(interaction, [{"function_response": value}])
    interaction.end()
    props = analytics.one("lookup_done")["properties"]
    assert seen == ["HIDDEN_CANARY"]
    assert props["tool_status"] == "error"
    assert props["captured"] == "visible"
    assert value.calls == 1
    assert "HIDDEN_CANARY" not in json.dumps(analytics.events)


def test_dspy_captures_original_before_base_masking(analytics):
    from types import SimpleNamespace

    from rudderstack.ai import ToolRule, configure, start_interaction
    from rudderstack.ai.dspy import _Tools

    calls = []

    class Result:
        secret = "HIDDEN_CANARY"

        def __init__(self):
            self.secret = "HIDDEN_CANARY"

        def model_dump(self, **kw):
            assert not interaction._lock._is_owned()
            calls.append(1)
            return {"public": "visible"}

    configure(
        capture_content=True,
        redact=False,
        event_rules={"tools": {"lookup": ToolRule("lookup_done", properties=lambda a, r: {"captured": r})}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    tools = _Tools()
    with interaction.activate():
        tools.start("t", SimpleNamespace(name="lookup"), {"kwargs": {}})
        tools.end("t", Result(), None)
    interaction.end()
    assert analytics.one("lookup_done")["properties"]["captured"] == {"public": "visible"}
    assert calls == [1]
    assert "HIDDEN_CANARY" not in json.dumps(analytics.events)


def exercise_framework_report(framework, value, analytics):
    from datetime import UTC, datetime
    from types import SimpleNamespace as NS
    from uuid import uuid4

    from rudderstack.ai import ToolRule, configure, start_interaction

    interaction = start_interaction(user_id="u", emit_prompt=False)
    if framework == "openai_agents":
        from rudderstack.ai.openai_agents import RudderStackRunHooks

        hooks = RudderStackRunHooks(interaction)
        hooks._record_response(
            NS(name="agent", model="m"),
            NS(output=[{"type": "custom_tool_call", "call_id": "t", "name": "lookup", "input": value}]),
        )
    elif framework == "langchain":
        from rudderstack.ai.langchain import RudderStackCallbackHandler

        handler = RudderStackCallbackHandler()
        run_id = uuid4()
        message = NS(
            type="ai",
            content="",
            tool_calls=[{"id": "t", "name": "lookup", "args": value}],
            usage_metadata=None,
            response_metadata={},
            additional_kwargs={},
            id="r",
        )
        with interaction.activate():
            handler.on_chat_model_start({}, [[]], run_id=run_id)
            handler.on_llm_end(
                NS(generations=[[NS(message=message, text="", generation_info={})]], llm_output={}),
                run_id=run_id,
            )
    elif framework == "claude_agent":
        from claude_agent_sdk import AssistantMessage, ToolUseBlock

        from rudderstack.ai.claude_agent_sdk import _Recorder

        recorder = _Recorder()
        recorder.observe(
            interaction,
            AssistantMessage(
                content=[ToolUseBlock(id="t", name="lookup", input=value)],
                model="m",
                message_id="r",
                usage={"input_tokens": 1, "output_tokens": 1},
            ),
        )
        recorder.record_unfinished(interaction)
    elif framework == "crewai":
        from rudderstack.ai.crewai import _handle_event

        event = NS(
            type="llm_call_completed",
            event_id="e",
            call_id="r",
            model="m",
            response=[{"id": "t", "function": {"name": "lookup", "arguments": value}}],
            usage={"input_tokens": 1},
            timestamp=datetime.now(UTC),
            messages=[],
            finish_reason="tool_calls",
            response_id="r",
        )
        with interaction.activate():
            _handle_event(NS(model="m"), event)
    elif framework == "dspy":
        from rudderstack.ai.dspy import _Tools

        configure(
            event_rules={"tools": {"lookup": ToolRule("looked_up", properties=lambda a, r: {"captured": r})}}
        )
        tools = _Tools()
        with interaction.activate():
            tools.start("t", NS(name="lookup"), {"kwargs": {}})
            tools.end("t", value, None)
        interaction.end()
        return analytics.one("looked_up")["properties"]["captured"]
    else:
        raise AssertionError(f"unknown framework: {framework}")
    interaction.end()
    return call_value(analytics)


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt, SystemExit])
def test_serializer_exception_never_escapes_and_size_is_null(analytics, error):
    from rudderstack.ai import ToolRule, configure, start_interaction

    class Payload:
        def __init__(self):
            self.secret = "HIDDEN_CANARY"

        def model_dump(self, **kw):
            raise error("serializer failed")

    configure(
        capture_content=True,
        event_rules={"tools": {"lookup": ToolRule("lookup_done", properties=lambda a, r: {"captured": r})}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"])
    interaction.record_tool_result("t", result=Payload(), error=False)
    interaction.end()
    props = analytics.one("lookup_done")["properties"]
    assert props["captured"] is None
    assert props["result_size_bytes"] == 4
    assert "HIDDEN_CANARY" not in json.dumps(analytics.events)


@pytest.mark.parametrize("spans", [False, True])
def test_langchain_request_detaches_at_model_start(analytics, spans):
    import weakref
    from types import SimpleNamespace as NS
    from uuid import uuid4

    from rudderstack.ai import configure, start_interaction
    from rudderstack.ai.langchain import RudderStackCallbackHandler

    class Message:
        type = "human"
        content = "before"

        def model_dump(self, **kwargs):
            return {"type": "human", "content": self.content}

    configure(capture_content=True, emit_llm_calls=True, emit_spans=spans, redact=False)
    interaction = start_interaction(user_id="u", emit_prompt=False)
    handler = RudderStackCallbackHandler()
    run_id = uuid4()
    value = Message()
    ref = weakref.ref(value)
    with interaction.activate():
        handler.on_chat_model_start({}, [[value]], run_id=run_id)
        value.content = "after"
        del value
        assert ref() is None
        handler.on_llm_end(
            NS(generations=[[NS(message=None, text="done", generation_info={})]], llm_output={}),
            run_id=run_id,
        )
    interaction.end()
    assert (
        analytics.one("ai_llm_response_received")["properties"]["input_messages"][0]["parts"][0]["content"]
        == "before"
    )


def test_adopted_wrapper_captures_context_once(analytics):
    pytest.importorskip("opentelemetry.sdk", reason="needs the tracing extra")
    from opentelemetry.sdk.trace import TracerProvider

    from rudderstack.ai import configure, start_interaction
    from rudderstack.ai._span import begin_wrapper, register_otel_call

    Context = counting_payload()

    configure(capture_content=True, emit_spans=True, redact=False)
    value = Context()
    interaction = start_interaction(user_id="u", emit_prompt=False, context={"value": value})
    provider = TracerProvider()
    with provider.get_tracer("test").start_as_current_span("chat") as otel:
        register_otel_call(otel, interaction.id)
        handle = begin_wrapper(interaction, 1, provider="openai", model="m")
        assert value.calls == 1
        assert handle.track_context == {"value": {"public": 1}}
        handle.end()
    interaction.end()
    provider.shutdown()


def test_serializer_reentry_guard_expires_in_copied_context():
    import contextvars

    contexts = []

    class Payload:
        calls = 0

        def model_dump(self, **kwargs):
            self.calls += 1
            contexts.append(contextvars.copy_context())
            return {"public": self.calls}

    value = Payload()
    assert content.capture_value(value) == {"public": 1}
    assert contexts[0].run(content.capture_value, value) == {"public": 2}
