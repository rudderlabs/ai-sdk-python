import json

import pytest

from rudderstack.ai import configure, start_interaction


class Recorder:
    def __init__(self):
        self.events = []
        self.during_pause = None

    def track(self, *args, **kw):
        self.events.append(kw)
        if (
            kw["event"] == "ai_response_received"
            and kw["properties"]["response_status"] == "paused"
            and self.during_pause
        ):
            self.during_pause()

    def response(self):
        return [e["properties"] for e in self.events if e["event"] == "ai_response_received"][-1]


CALL = {
    "provider": "openai",
    "model": "gpt-4o",
    "response_id": "r",
    "input_tokens": 10,
    "started_ns": 100000000,
    "ended_ns": 110000000,
}


def pending(a, mode, c):
    i = start_interaction(user_id="u")
    if mode == "segment":
        i.record_span_call(**c)
        return i
    a.during_pause = lambda: i.record_span_call(**c)
    snapshot = i.pause()
    a.during_pause = None
    if mode == "json":
        i = start_interaction(resume=json.loads(json.dumps(snapshot)))
    else:
        i.resume()
    return i


@pytest.mark.parametrize("mode", ["segment", "in-process", "json"])
@pytest.mark.parametrize("field", ["call_purpose", "agent_name", "fallback_used", "byok"])
def test_authoritative_twin_uses_retained_metadata(mode, field):
    a = Recorder()
    value = True if field in ["fallback_used", "byok"] else "answer"
    configure(analytics=a, emit_llm_calls=True, credits=lambda c: 20 if getattr(c, field) == value else 10)
    i = pending(a, mode, {**CALL, field: value})
    i.record_call(**{**CALL, "input_tokens": 100})
    i.end()
    p = a.response()
    assert p["total_input_tokens"] == 100
    assert p["total_credits"] == 20, p
