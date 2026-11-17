import threading

import pytest

from rudderstack.ai import configure
from test_sdk6111_twin_pricing_metadata import CALL, Recorder, pending


@pytest.mark.parametrize("mode", ["segment", "in-process", "json"])
@pytest.mark.parametrize("blocked", [False, True])
def test_reentrant_enrichment_prices_authoritative_usage(mode, blocked):
    a = Recorder()
    inject = False
    entered = threading.Event()
    release = threading.Event()

    def hook(c):
        nonlocal inject
        if inject:
            inject = False
            if blocked:
                entered.set()
                assert release.wait(3)
            else:
                i.record_span_call(**CALL, call_purpose="answer")
        return None if c.input_tokens == 10 and c.call_purpose is None else c.input_tokens

    configure(analytics=a, emit_llm_calls=True, credits=hook)
    i = pending(a, mode, CALL)
    inject = True
    if blocked:
        t = threading.Thread(target=lambda: i.record_call(**{**CALL, "input_tokens": 100}))
        t.start()
        assert entered.wait(3)
        try:
            i.record_span_call(**CALL, call_purpose="answer")
        finally:
            release.set()
            t.join(3)
        assert not t.is_alive()
    else:
        i.record_call(**{**CALL, "input_tokens": 100})
    i.end()
    p = a.response()
    assert p["total_input_tokens"] == 100
    assert p["total_credits"] == 100, p
