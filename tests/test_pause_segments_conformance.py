"""Shared fixture: which segment counts usage recorded while pause or end delivers events."""

import json
import threading
from pathlib import Path

import pytest

from rudderstack.ai import configure, start_interaction

FIXTURE = json.loads(
    (Path(__file__).parent.parent / "spec" / "fixtures" / "pause-segments-v0.1.json").read_text(
        encoding="utf-8"
    )
)


def assert_keys(got, want):
    """Each key of ``want`` deep-equals ``got``'s; ``None`` means the key is absent."""
    assert {k: got.get(k) for k in want} == want
    assert not [k for k, v in want.items() if v is None and k in got]


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["name"])
def test_pause_segments(analytics, monkeypatch, case):
    config = case["config"]
    if "sdks" in case and "python" not in case["sdks"]:
        pytest.skip("not applicable to Python")
    rules = config.get("event_rules")
    redactors = []
    errors = []
    error_reasons = []
    pricing_entered, pricing_release = threading.Event(), threading.Event()
    pricing_block = False
    attempts = 0

    def credits(call):
        nonlocal attempts
        if pricing_block:
            pricing_entered.set()
            assert pricing_release.wait(1)
        pricing = config["credits"]
        steps = pricing["on_hook"]
        invocation = attempts
        attempts += 1
        if invocation < len(steps):
            run(steps[invocation])
        return (
            call.input_tokens * pricing["per_input_token"] * (pricing["byok_multiplier"] if call.byok else 1)
        )

    def redact(text):
        for n, hook in enumerate(redactors):
            if hook["text"] == text:
                run(redactors.pop(n)["steps"])
                break
        return text

    configure(
        redact=redact,
        credits=credits if "credits" in config else None,
        on_error=lambda _error, info: (errors.append(info["kind"]), error_reasons.append(info.get("reason"))),
        emit_llm_calls=config.get("emit_llm_calls", False),
        emit_spans=config.get("emit_spans", False),
        capture_content=config.get("capture_content", False),
        tool_breakdown=config.get("tool_breakdown", False),
        **(
            {"limits": {"max_calls_per_interaction": config["max_calls_per_interaction"]}}
            if "max_calls_per_interaction" in config
            else {}
        ),
        **(
            {"event_rules": {"tools": {name: {"event": event} for name, event in rules["tools"].items()}}}
            if rules
            else {}
        ),
    )
    hooks = []
    local_ids = set()

    def tool_id(tool_call_id):
        return f"langchain:{tool_call_id}" if tool_call_id in local_ids else tool_call_id

    current = start_interaction(
        user_id="u", emit_prompt=False, context=config.get("context"), cookies=config.get("cookies")
    )

    def watch(interaction):
        send = interaction._send

        def deliver(event, props, timestamp=None):
            send(event, props, timestamp)
            for n, hook in enumerate(hooks):
                if hook["event"] == event:
                    run(hooks.pop(n)["steps"])
                    break

        monkeypatch.setattr(interaction, "_send", deliver)
        return interaction

    def run(steps):
        nonlocal current, pricing_block
        for step in steps:
            op = step["op"]
            if op == "record_call":
                fields = {
                    "provider": step["provider"],
                    "response_id": step.get("response_id"),
                    "byok": step.get("byok"),
                    "agent_name": step.get("agent_name"),
                    "fallback_used": step.get("fallback_used"),
                    "error_type": step.get("error_type"),
                    "call_purpose": step.get("call_purpose"),
                    "credits": step.get("credits"),
                    "model": step["model"],
                    "input_tokens": step.get("input_tokens", 0),
                    "started_ns": step["started_ms"] * 1_000_000 if "started_ms" in step else None,
                    "ended_ns": step["ended_ms"] * 1_000_000 if "ended_ms" in step else None,
                    "input_messages": step.get("input_messages"),
                    "output_tool_calls": step.get("output_tool_calls"),
                }
                if "span_id" in step:
                    fields["span_source"] = {
                        "traceId": "trace",
                        "spanId": step["span_id"],
                        **({"parentSpanId": step["parent_span_id"]} if "parent_span_id" in step else {}),
                        "requestModel": step["model"],
                        "start": step.get("started_ms", 0),
                        "end": step.get("ended_ms", 0),
                        "usage": "input_tokens" in step,
                        "output": "output_text" in step,
                        "error": False,
                        "llm": True,
                        "ancestors": [],
                    }
                if step.get("source") == "span":
                    current.record_span_call(**fields, output_text=step.get("output_text"))
                else:
                    current._record(**fields, output_text=step.get("output_text"))
            elif op == "pricing_wait":
                pricing_block = True
                current._pause_pricing_wait_s = config["pricing_wait_ms"] / 1000
                worker = threading.Thread(
                    target=current.record_call,
                    kwargs={
                        "provider": step["provider"],
                        "model": step["model"],
                        "input_tokens": step["input_tokens"],
                    },
                )
                worker.start()
                assert pricing_entered.wait(1)
                assert current.pause() is None
                assert not current.paused
                pricing_release.set()
                worker.join(1)
                assert not worker.is_alive()
                pricing_block = False
            elif op == "record_tool_call":
                for call in step["calls"]:
                    if call.get("local_id"):  # a framework's local run key, as the LangChain handler mints
                        local_ids.add(call["id"])
                    tool_call_id = tool_id(call.get("id"))
                    current.record_tool_call(
                        tool_call_ids=[tool_call_id],
                        tool_names=[call["name"]],
                        agent_name=call.get("agent_name"),
                    )
                    if "result" in call or "error" in call or "duration_ms" in call:
                        current.record_tool_result(
                            tool_call_id,
                            error=call.get("error"),
                            error_type=call.get("error_type"),
                            duration_ms=call.get("duration_ms"),
                            **({"result": call["result"]} if "result" in call else {}),
                        )
            elif op == "record_tool_result":
                current.record_tool_result(
                    tool_id(step["id"]),
                    error=step.get("error"),
                    error_type=step.get("error_type"),
                    duration_ms=step.get("duration_ms"),
                    **({"result": step["result"]} if "result" in step else {}),
                )
            elif op == "on_event":
                hooks.append(step)
            elif op == "on_redact":
                redactors.append(step)
            elif op == "pause":
                snapshot = current.pause()
                if step.get("refused"):
                    assert snapshot is None
                    assert not current.paused
                if step.get("json") and snapshot is not None:
                    stored = json.loads(json.dumps(snapshot))
                    assert_keys(stored, step.get("snapshot_match", {}))
                    if "pending_call_match" in step:
                        assert len(stored["pending_calls"]) == 1
                        assert_keys(stored["pending_calls"][0], step["pending_call_match"])
                    if "pending_call_overrides" in step or "pending_call_omit" in step:
                        assert len(stored["pending_calls"]) == 1
                        pending = stored["pending_calls"][0]
                        pending.update(step.get("pending_call_overrides", {}))
                        for key in step.get("pending_call_omit", []):
                            pending.pop(key, None)
                    for key in step.get("snapshot_omit", []):
                        stored.pop(key, None)
                    current = watch(
                        start_interaction(
                            resume=stored,
                            context=step.get("resume_context"),
                            capture_content=step.get("resume_capture_content"),
                        )
                    )
            elif op == "resume":
                current.resume()
            else:
                current.end(status=step.get("status"))

    watch(current)
    run(case["steps"])
    expected = case["expected"]
    segments = [e["properties"] for e in analytics.named("ai_response_received")]
    assert len(segments) == len(expected["segments"])
    for got, want in zip(segments, expected["segments"], strict=True):
        assert {k: got.get(k) for k in want} == want
    assert [e["properties"]["input_tokens"] for e in analytics.named("ai_llm_response_received")] == expected[
        "call_events"
    ]
    for name, key, section in (
        ("ai_response_received", "segment_contexts", "context"),
        ("ai_llm_response_received", "call_event_contexts", "context"),
        ("ai_llm_response_received", "call_event_properties", "properties"),
    ):
        if key in expected:
            sent = analytics.named(name)
            assert len(sent) == len(expected[key])
            for event, want in zip(sent, expected[key], strict=True):
                assert_keys(event.get(section) or {}, want)
    assert errors == expected.get("errors", [])
    if "error_reasons" in expected:
        assert error_reasons == expected["error_reasons"]
    if "call_credits" in expected:
        assert [
            e["properties"].get("credits") for e in analytics.named("ai_llm_response_received")
        ] == expected["call_credits"]
        if None in expected["call_credits"]:
            assert all("total_credits" not in segment for segment in segments)
    tools = [e for e in analytics.events if not e["event"].startswith("ai_")]
    assert [
        {
            "event": e["event"],
            "tool_call_id": e["properties"].get("tool_call_id"),
            "tool_status": e["properties"].get("tool_status"),
        }
        for e in tools
    ] == expected["tool_events"]
