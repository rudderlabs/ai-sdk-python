"""Restore aliases and authoritative twin pricing stay coherent across handoff."""

import json

import pytest

from rudderstack.ai import configure, start_interaction
from test_paused_call_delivery import MODES, WINDOW, Recorder, pending


@pytest.mark.parametrize(
    ("alias", "canonical"), [("error_type", "errorType"), ("pause_reason", "pauseReason")]
)
@pytest.mark.parametrize("mode", ["in-process", "json"])
def test_unused_outcome_alias(alias, canonical, mode):
    class Trap(dict):
        def get(self, key, *args):
            if key == alias:
                raise RuntimeError("UNUSED_ALIAS")
            return super().get(key, *args)

    recorder = Recorder()
    configure(analytics=recorder, emit_spans=False, credits=None)
    original = start_interaction(user_id="u")
    snapshot = original.pause()
    if mode == "json":
        snapshot = json.loads(json.dumps(snapshot))
    snapshot["outcome_hint"] = Trap(status="success", calls=0, **{canonical: None})
    restored = start_interaction(resume=snapshot)
    restored.end()
    assert restored.id == original.id


@pytest.mark.parametrize("mode", MODES)
def test_reentrant_wrapper_cannot_replace_merged_twin(mode):
    recorder = Recorder()
    armed = nested = False
    priced = []
    call = {**WINDOW, "response_id": "r"}

    def hook(basis):
        nonlocal nested
        priced.append((basis.input_tokens, basis.byok, basis.fallback_used))
        if armed and not nested:
            nested = True
            assert not interaction.record_call(**call, input_tokens=1000)
            interaction.record_span_call(**call, input_tokens=10, byok=True, fallback_used=True)
        return basis.input_tokens * (2 if basis.byok else 1)

    configure(analytics=recorder, emit_llm_calls=True, emit_spans=False, credits=hook)
    interaction = pending(
        recorder,
        mode,
        lambda target: target.record_span_call(**call, input_tokens=10, byok=False, fallback_used=False),
    )
    armed = True
    interaction.record_call(**call, input_tokens=100, byok=False, fallback_used=False)
    snapshot = interaction.pause()
    assert not snapshot.get("pending_calls")
    response = recorder.named("ai_response_received")[-1]
    assert response["total_input_tokens"] == 100
    assert response["total_credits"] == 200
    published = recorder.named("ai_llm_response_received")[-1]
    assert published["byok"] is True
    assert published["fallback_used"] is True
    assert published["input_tokens"] == 100
    assert published["credits"] == 200
    assert priced[-1] == (100, True, True)


@pytest.mark.parametrize("mode", MODES)
def test_capture_enrichment_prices_published_basis(mode):
    recorder = Recorder()
    call = {**WINDOW, "response_id": "r"}
    armed = False

    def redact(text):
        nonlocal armed
        if armed and text == "older":
            armed = False
            interaction.record_span_call(**call, input_tokens=10, byok=True, fallback_used=True)
        return text

    configure(
        analytics=recorder,
        emit_llm_calls=True,
        capture_content=True,
        redact=redact,
        credits=lambda basis: basis.input_tokens * (2 if basis.byok else 1),
    )
    interaction = pending(
        recorder,
        mode,
        lambda target: target.record_span_call(**call, input_tokens=10, byok=False, fallback_used=False),
    )
    armed = True
    interaction.record_call(**call, input_tokens=1000, output_text="older")
    interaction.end()
    published = recorder.named("ai_llm_response_received")[-1]
    assert published["byok"] is True
    assert published["fallback_used"] is True
    assert published["input_tokens"] == 1000
    assert published["credits"] == 2000
    assert recorder.named("ai_response_received")[-1]["total_credits"] == 2000


@pytest.mark.parametrize("alias", ["error_type", "pause_reason"])
def test_bad_used_outcome_alias_preserves_identity_and_pending_call(alias):
    class Trap(dict):
        def get(self, key, *args):
            if key == alias:
                raise RuntimeError("BAD_ALIAS")
            return super().get(key, *args)

    recorder = Recorder()
    configure(analytics=recorder, emit_llm_calls=True, credits=None)
    original = pending(
        recorder, "in-process", lambda target: target.record_span_call(**WINDOW, input_tokens=31)
    )
    snapshot = original._snapshot()
    snapshot["paused_at"] = 1
    snapshot["outcome_hint"] = Trap(status="success", calls=1)
    restored = start_interaction(resume=snapshot)
    restored.end()
    assert restored.id == original.id
    assert recorder.named("ai_response_received")[-1]["total_input_tokens"] == 31


@pytest.mark.parametrize("flag", ["byok", "fallback_used"])
@pytest.mark.parametrize("source", ["redactor", "getter"])
def test_capture_before_third_pricing_attempt(flag, source):
    recorder = Recorder()
    armed, attempts = False, 0
    errors = []
    call = {**WINDOW, "response_id": "budget"}

    def enrich():
        if armed:
            interaction.record_span_call(**call, input_tokens=10, **{flag: True})

    def credits(basis):
        nonlocal attempts
        if armed and basis.input_tokens == 100:
            attempts += 1
            if attempts < 3:
                interaction.record_span_call(**call, input_tokens=10, **{flag: not getattr(basis, flag)})
        return basis.input_tokens * (2 if getattr(basis, flag) else 1)

    def redact(text):
        if source == "redactor" and text == "late-change":
            enrich()
        return text

    class Message(dict):
        def items(self):
            if source == "getter":
                enrich()
            return super().items()

    configure(
        analytics=recorder,
        emit_llm_calls=True,
        capture_content=True,
        credits=credits,
        redact=redact,
        on_error=lambda _error, info: errors.append(info["kind"]),
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_span_call(**call, input_tokens=10, usage_known=False, **{flag: False})
    armed = True
    interaction.record_call(
        **call,
        input_tokens=100,
        output_text="late-change",
        input_messages=[Message(role="user", parts=[{"type": "text", "content": "prompt"}])],
    )
    armed = False
    interaction.end()
    assert attempts == 3
    assert errors == []
    published = recorder.named("ai_llm_response_received")[-1]
    assert published[flag] is True
    assert published["credits"] == 200
    assert recorder.named("ai_response_received")[-1]["total_credits"] == 200
