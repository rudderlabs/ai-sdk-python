from __future__ import annotations

import json
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

import pytest
from langchain_core.messages import ToolMessage

import rudderstack.ai
from callback_support import paused_tool_delivery as paused_tool_delivery
from rudderstack.ai import ai_interaction
from rudderstack.ai.langchain import RudderStackCallbackHandler

FIXTURE = json.loads(
    (Path(__file__).resolve().parents[1] / "spec/fixtures/tool-output-failure-v0.1.json").read_text()
)

# Generate the large-output regression locally, keeping the shared Node fixture unchanged.
FIXTURE["cases"] += [
    {
        "name": "oversized object string",
        "output": '{"successful":false,"data":"' + "x" * 65_536 + '"}',
        "expected": {"error": False},
    },
]


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["name"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_fixture_langchain_results(analytics, case, wrapped):
    if case.get("framework_failure") and not wrapped:
        pytest.skip("a bare tool result carries no failure flag")
    seen = []
    rudderstack.ai.configure(
        tool_breakdown=True,
        event_rules={
            "tools": {"lookup": {"event": "lookup_done", "properties": lambda a, r: seen.append(r)}}
        },
    )
    output = case["output"]
    # ToolMessage accepts text or a list; encode mapping results as the framework does.
    content = json.dumps(output) if not isinstance(output, str | list) else output
    with ai_interaction():
        handler = RudderStackCallbackHandler()
        run_id = uuid4()
        handler.on_tool_start({"name": "lookup"}, "{}", run_id=run_id)
        handler.on_tool_end(
            ToolMessage(
                content=content,
                tool_call_id="call-1",
                status="error" if case.get("framework_failure") else "success",
            )
            if wrapped
            else output,
            run_id=run_id,
        )
    expected = case["expected"]
    event = analytics.one("lookup_done")["properties"]
    assert event["tool_status"] == ("error" if expected["error"] else "success")
    assert event.get("error_type") == expected.get("error_type")
    props = analytics.one("ai_response_received")["properties"]
    assert props["tool_call_count"] == 1
    entry = props["tool_breakdown"][0]
    assert entry["call_count"] == 1
    assert entry["error_count"] == int(expected["error"])
    assert entry.get("error_types") == ({"api_error": 1} if expected["error"] else None)
    assert seen == [content if wrapped else output]


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["name"])
def test_fixture_shared_helper(case):
    from rudderstack.ai._tool_results import tool_result_outcome

    output = case["output"]
    outcome = tool_result_outcome(result=output, error=case.get("framework_failure", False), duration_ms=12)
    assert outcome["error"] is case["expected"]["error"]
    assert outcome.get("error_type") == case["expected"].get("error_type")
    assert outcome["result"] is output
    assert outcome["duration_ms"] == 12


@pytest.mark.parametrize("error_type", ["denied", "timeout", None])
def test_framework_failure_keeps_category(error_type):
    from rudderstack.ai._tool_results import tool_result_outcome

    outcome = {"error": True, "error_type": error_type, "result": {"successful": False}}
    assert tool_result_outcome(**outcome) == outcome


def test_helper_accepts_mappings_and_requires_boolean_false():
    from types import MappingProxyType

    from rudderstack.ai._tool_results import tool_result_outcome

    assert tool_result_outcome(result=MappingProxyType({"successful": False}))["error"] is True
    for value in [0, None, "false", [], {}]:
        assert "error" not in tool_result_outcome(result={"successful": value})


def test_helper_skips_json_parsing_without_object_prefix_and_key(monkeypatch):
    from rudderstack.ai import _tool_results

    def unexpected_parse(value):
        pytest.fail("ineligible output reached json.loads")

    monkeypatch.setattr(_tool_results.json, "loads", unexpected_parse)
    for output in [
        '{"successful":true,"data":"' + "x" * 10_000_000 + '"}',
        "x" * 1_000_000,
        '[{"successful":false}]',
        '{"data":"' + "x" * 1_000_000 + '"}',
    ]:
        assert "error" not in _tool_results.tool_result_outcome(result=output)
    assert _tool_results.tool_result_outcome(error=True, result='{"successful":false}')["error"] is True


@pytest.mark.parametrize("path", ["chat", "responses", "anthropic", "bedrock", "gemini", "claude"])
@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["name"])
def test_fixture_provider_results(analytics, monkeypatch, path, case):
    import time

    from claude_agent_sdk import ToolResultBlock

    from rudderstack.ai.anthropic import _record_tool_results as anthropic_results
    from rudderstack.ai.bedrock import _record_tool_results as bedrock_results
    from rudderstack.ai.claude_agent_sdk import _Recorder
    from rudderstack.ai.google_genai import _record_function_responses
    from rudderstack.ai.openai import _record_chat_tool_results, _record_response_tool_results

    failed = case.get("framework_failure", False)
    if failed and path in {"chat", "responses"}:
        pytest.skip("OpenAI tool outputs carry no failure flag")
    seen = []
    rudderstack.ai.configure(
        tool_breakdown=True,
        event_rules={
            "tools": {"lookup": {"event": "lookup_done", "properties": lambda a, r: seen.append(r)}}
        },
    )
    output = case["output"]
    original_loads = json.loads
    parses = []

    def count_output_parses(value, *args, **kwargs):
        if isinstance(output, str) and value == output:
            parses.append(value)
        if output == json.dumps('{"successful":false}') and value == '{"successful":false}':
            pytest.fail("decoded string was parsed again")
        return original_loads(value, *args, **kwargs)

    monkeypatch.setattr(json, "loads", count_output_parses)
    with ai_interaction() as interaction:
        interaction.record_tool_call(tool_call_ids=["call-1"], tool_names=["lookup"])
        if path == "chat":  # LiteLLM uses this same request handler.
            _record_chat_tool_results(
                interaction, {"messages": [{"role": "tool", "tool_call_id": "call-1", "content": output}]}
            )
        elif path == "responses":
            _record_response_tool_results(
                interaction,
                {"input": [{"type": "function_call_output", "call_id": "call-1", "output": output}]},
            )
        elif path == "anthropic":
            anthropic_results(
                interaction,
                {
                    "messages": [
                        {
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "call-1",
                                    "content": output,
                                    "is_error": failed,
                                }
                            ]
                        }
                    ]
                },
            )
        elif path == "bedrock":
            bedrock_results(
                interaction,
                {
                    "messages": [
                        {
                            "content": [
                                {
                                    "toolResult": {
                                        "toolUseId": "call-1",
                                        "status": "error" if failed else "success",
                                        "content": [
                                            {
                                                "text": output
                                                if isinstance(output, str)
                                                else json.dumps(output)
                                            }
                                        ],
                                    }
                                }
                            ]
                        }
                    ]
                },
            )
        elif path == "gemini":
            _record_function_responses(
                interaction,
                # Google's failure convention is an error key in the response.
                [
                    {
                        "function_response": {
                            "id": "call-1",
                            "response": {"error" if failed else "output": output},
                        }
                    }
                ],
            )
        else:
            recorder = _Recorder()
            recorder.tool_started["call-1"] = time.monotonic_ns()
            recorder._tool_result(
                interaction, ToolResultBlock(tool_use_id="call-1", content=output, is_error=failed)
            )
    event = analytics.one("lookup_done")["properties"]
    expected = dict(case["expected"])
    if case["name"] == "oversized object string" and path != "gemini":
        # These paths decode the result for event rules, as before the convention, so the check reads it.
        expected = {"error": True, "error_type": "api_error"}
    assert event["tool_status"] == (
        "error" if expected["error"] else "unknown" if path in {"chat", "responses"} else "success"
    )
    assert event.get("error_type") == expected.get("error_type")
    entry = analytics.one("ai_response_received")["properties"]["tool_breakdown"][0]
    assert entry["call_count"] == 1
    assert entry.get("error_count") == (
        1 if expected["error"] else None if path in {"chat", "responses"} else 0
    )
    assert entry.get("error_types") == ({"api_error": 1} if expected["error"] else None)
    assert len(parses) <= 1
    decoded = output
    if isinstance(output, str) and path in {"chat", "responses", "anthropic", "bedrock", "claude"}:
        with suppress(ValueError):
            decoded = json.loads(output)
    assert seen == [decoded]


@pytest.mark.parametrize("restore", [False, True])
def test_vendor_event_category_survives_pause(analytics, monkeypatch, restore):
    from rudderstack.ai import start_interaction
    from rudderstack.ai._tool_results import tool_result_outcome

    rudderstack.ai.configure(tool_breakdown=True, event_rules={"tools": {"lookup": "lookup_done"}})
    interaction = start_interaction(user_id="u")
    send = interaction._send

    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_response_received" and props["response_status"] == "paused":
            interaction.record_tool_call(tool_call_ids=["late"], tool_names=["lookup"])
            interaction.record_tool_result(
                "late", **tool_result_outcome(result={"successful": False, "error": "raw-error"}, error=False)
            )

    monkeypatch.setattr(interaction, "_send", deliver)
    snapshot = interaction.pause()
    monkeypatch.setattr(interaction, "_send", send)
    assert "raw-error" not in json.dumps(snapshot)
    assert snapshot["pending_tools"][0]["rule_outcome"]["error_type"] == "api_error"
    if restore:
        interaction = start_interaction(resume=json.loads(json.dumps(snapshot)))
    interaction.end()
    event = analytics.one("lookup_done")["properties"]
    assert event["tool_status"] == "error"
    assert event["error_type"] == "api_error"


@pytest.mark.parametrize("restore", [False, True])
def test_failure_after_frozen_success_keeps_category(analytics, monkeypatch, restore):
    """A vendor failure merged after the rule outcome froze at pause still reports its category."""
    from rudderstack.ai import start_interaction
    from rudderstack.ai._tool_results import tool_result_outcome

    seen = []

    def properties(_args, result):
        seen.append(result)
        return {}

    rudderstack.ai.configure(
        tool_breakdown=True,
        event_rules={"tools": {"lookup": {"event": "lookup_done", "properties": properties}}},
    )
    interaction = start_interaction(user_id="u")
    send = interaction._send

    deliver = paused_tool_delivery(send, interaction, tool_result_outcome)

    monkeypatch.setattr(interaction, "_send", deliver)
    snapshot = interaction.pause()
    monkeypatch.setattr(interaction, "_send", send)
    assert "rule_outcome" in snapshot["pending_tools"][0]
    if restore:
        interaction = start_interaction(resume=json.loads(json.dumps(snapshot)))
    else:
        interaction.resume()
    interaction.record_tool_result("call-1", **tool_result_outcome(result={"successful": False}, error=False))
    interaction.end()
    event = analytics.one("lookup_done")["properties"]
    assert event["tool_status"] == "error"
    assert event["error_type"] == "api_error"
    assert seen == [{"successful": True}]
    breakdown = analytics.named("ai_response_received")[-1]["properties"]["tool_breakdown"]
    assert breakdown[0]["error_types"] == {"api_error": 1}


def test_failure_while_paused_survives_second_snapshot(analytics, monkeypatch):
    from rudderstack.ai import start_interaction
    from rudderstack.ai._tool_results import tool_result_outcome

    rudderstack.ai.configure(tool_breakdown=True, event_rules={"tools": {"lookup": "lookup_done"}})
    interaction = start_interaction(user_id="u")
    send = interaction._send

    deliver = paused_tool_delivery(send, interaction, tool_result_outcome)

    monkeypatch.setattr(interaction, "_send", deliver)
    assert interaction.pause() is not None
    monkeypatch.setattr(interaction, "_send", send)
    interaction.record_tool_result("call-1", **tool_result_outcome(result={"successful": False}, error=False))
    snapshot = interaction.pause()
    assert snapshot["pending_tools"][0]["rule_outcome"]["error_type"] == "api_error"
    interaction = start_interaction(resume=json.loads(json.dumps(snapshot)))
    interaction.end()
    event = analytics.one("lookup_done")["properties"]
    assert event["tool_status"] == "error"
    assert event["error_type"] == "api_error"


@pytest.mark.parametrize("length", [65_536, 65_537, 10_000_000])
@pytest.mark.parametrize("padding", [" ", "é"])
def test_helper_parse_limit(monkeypatch, length, padding):
    from rudderstack.ai import _tool_results

    prefix = '{"successful":false,"data":"'
    output = prefix + padding * (length - len(prefix) - 2) + '"}'
    original_loads = json.loads
    parsed = []

    def bounded_parse(value):
        assert len(value) <= 65_536
        parsed.append(value)
        return original_loads(value)

    monkeypatch.setattr(_tool_results.json, "loads", bounded_parse)
    outcome = _tool_results.tool_result_outcome(result=output)
    assert bool(outcome.get("error")) is (length == 65_536)
    assert len(parsed) == int(length == 65_536)
    assert outcome["result"] is output


def test_bedrock_json_block_string_is_not_reparsed(analytics):
    from rudderstack.ai.bedrock import _record_tool_results

    rudderstack.ai.configure(tool_breakdown=True)
    with ai_interaction() as interaction:
        interaction.record_tool_call(tool_call_ids=["call-1"], tool_names=["lookup"])
        _record_tool_results(
            interaction,
            {
                "messages": [
                    {
                        "content": [
                            {
                                "toolResult": {
                                    "toolUseId": "call-1",
                                    "status": "success",
                                    "content": [{"json": '{"successful":false}'}],
                                }
                            }
                        ]
                    }
                ]
            },
        )
    (row,) = analytics.named("ai_response_received")[0]["properties"]["tool_breakdown"]
    assert row["error_count"] == 0


def test_helper_limit_counts_utf16_code_units():
    from rudderstack.ai import _tool_results

    # Node's String.length counts an astral character as two units.
    prefix = '{"successful":false,"data":"'
    fits = prefix + "\U0001f600" * ((65_536 - len(prefix) - 2) // 2) + '"}'
    over = prefix + "\U0001f600" * 40_000 + '"}'
    assert _tool_results.tool_result_outcome(result=fits).get("error") is True
    assert "error" not in _tool_results.tool_result_outcome(result=over)


def test_helper_limit_counts_leading_whitespace(monkeypatch):
    from rudderstack.ai import _tool_results

    def unexpected_parse(value):
        pytest.fail("oversized original output reached json.loads")

    monkeypatch.setattr(_tool_results.json, "loads", unexpected_parse)
    output = " " * 65_536 + '{"successful":false}'
    assert "error" not in _tool_results.tool_result_outcome(result=output)


@pytest.mark.parametrize("output", ['{"successful":false}', '{"successful":false'])
def test_helper_never_reparses_decoded_strings(monkeypatch, output):
    from rudderstack.ai import _tool_results

    def unexpected_parse(value):
        pytest.fail("decoded output reached json.loads")

    monkeypatch.setattr(_tool_results.json, "loads", unexpected_parse)
    outcome = _tool_results.tool_result_outcome(result=output, result_parsed=True, error=False)
    assert outcome == {"result": output, "error": False}
