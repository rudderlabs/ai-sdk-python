import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from rudderstack.ai import configure, start_interaction
from test_twin_pricing_metadata import CALL, Recorder, pending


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


@pytest.mark.parametrize("reported_cost", [None, 0.5])
def test_overlapping_span_first_twins_price_wrapper_usage(analytics, reported_cost):
    barrier = threading.Barrier(2, timeout=3)
    bases = []

    def hook(basis):
        bases.append((basis.input_tokens, basis.cost_usd, basis.cost_source))
        if basis.input_tokens == 10:
            barrier.wait()
            barrier.wait()
        return basis.input_tokens

    configure(emit_llm_calls=True, credits=hook, default_prices=False)
    interaction = start_interaction(user_id="u")
    with ThreadPoolExecutor(max_workers=1) as pool:
        span = pool.submit(interaction.record_span_call, **CALL, cost_usd=reported_cost)
        barrier.wait()
        try:
            assert interaction.record_call(**{**CALL, "input_tokens": 100})
        finally:
            barrier.wait()
        assert span.result(timeout=3)
    interaction.end()

    response = analytics.one("ai_response_received")["properties"]
    call = analytics.one("ai_llm_response_received")["properties"]
    group = response["usage_breakdown"][0]
    assert response["llm_call_count"] == 1
    assert response["total_input_tokens"] == group["input_tokens"] == call["input_tokens"] == 100
    assert response["total_credits"] == group["credits"] == call["credits"] == 100
    assert response.get("total_cost_usd") == group.get("cost_usd") == reported_cost
    if reported_cost is None:
        assert "cost_usd" not in call
    cost_source = "reported" if reported_cost is not None else None
    assert bases == [(10, reported_cost, cost_source), (100, reported_cost, cost_source)]


def test_reentrant_reported_span_prices_the_merged_basis(analytics):
    bases = []
    interaction = start_interaction(user_id="u")

    def hook(basis):
        bases.append((basis.input_tokens, basis.cost_usd, basis.cost_source))
        if len(bases) == 1:
            assert interaction.record_span_call(**CALL, cost_usd=0.5)
        return basis.input_tokens

    configure(emit_llm_calls=True, credits=hook, default_prices=False)
    assert interaction.record_call(**{**CALL, "input_tokens": 100})
    interaction.end()

    response = analytics.one("ai_response_received")["properties"]
    call = analytics.one("ai_llm_response_received")["properties"]
    group = response["usage_breakdown"][0]
    assert response["llm_call_count"] == 1
    assert response["total_credits"] == group["credits"] == call["credits"] == 100
    assert response["total_cost_usd"] == group["cost_usd"] == call["cost_usd"] == 0.5
    assert response["total_cost_source"] == group["cost_source"] == call["cost_source"] == "reported"
    assert bases == [(100, None, None), (100, 0.5, "reported")]


@pytest.mark.parametrize("span_credits", [None, 0])
@pytest.mark.parametrize("failure", ["raises", "invalid"])
def test_failed_wrapper_hook_drops_only_calculated_span_credits(analytics, span_credits, failure):
    bases = []

    def hook(basis):
        bases.append((basis.input_tokens, basis.cost_usd, basis.cost_source))
        if basis.input_tokens == 100:
            if failure == "raises":
                raise ValueError("cannot price wrapper usage")
            return -1
        return basis.input_tokens

    configure(emit_llm_calls=True, credits=hook, default_prices=False)
    interaction = start_interaction(user_id="u")
    assert interaction.record_span_call(**CALL, cost_usd=3, credits=span_credits)
    assert interaction.record_call(**{**CALL, "input_tokens": 100})
    interaction.end()

    response = analytics.one("ai_response_received")["properties"]
    call = analytics.one("ai_llm_response_received")["properties"]
    group = response["usage_breakdown"][0]
    assert response["total_input_tokens"] == group["input_tokens"] == call["input_tokens"] == 100
    assert response["total_cost_usd"] == group["cost_usd"] == call["cost_usd"] == 3
    if span_credits is None:
        assert bases == [(10, 3, "reported"), (100, 3, "reported")]
        assert "total_credits" not in response and "credits" not in group and "credits" not in call
    else:
        assert not bases
        assert response["total_credits"] == group["credits"] == call["credits"] == span_credits


@pytest.mark.parametrize("first", ["span-settled", "span-in-flight", "wrapper-in-flight"])
def test_twin_pricing_shares_credits_attempt_limit(analytics, first):
    bases = []
    errors = []
    interaction = start_interaction(user_id="u")
    wrapper = {**CALL, "input_tokens": 100}

    def hook(basis):
        bases.append((basis.input_tokens, basis.cost_usd, basis.byok))
        if first == "wrapper-in-flight" and len(bases) == 1:
            assert interaction.record_span_call(**CALL, cost_usd=0.5)
        elif first == "span-in-flight" and len(bases) == 1:
            assert interaction.record_call(**wrapper)
        elif basis.input_tokens == 100:
            assert not interaction.record_span_call(**CALL, byok=basis.byok is not True)
        return basis.input_tokens

    configure(
        emit_llm_calls=True,
        credits=hook,
        default_prices=False,
        on_error=lambda _error, info: errors.append((info["kind"], info["where"])),
    )
    if first != "wrapper-in-flight":
        assert interaction.record_span_call(**CALL, cost_usd=0.5)
    if first != "span-in-flight":
        assert interaction.record_call(**wrapper)
    interaction.end()

    response = analytics.one("ai_response_received")["properties"]
    call = analytics.one("ai_llm_response_received")["properties"]
    group = response["usage_breakdown"][0]
    first_basis = (100, None, None) if first == "wrapper-in-flight" else (10, 0.5, None)
    expected_bases = [first_basis, (100, 0.5, None), (100, 0.5, True)]
    if first == "span-settled":
        expected_bases.append((100, 0.5, False))
    assert bases == expected_bases
    assert errors == [("credits_unstable", "credits")]
    assert response["total_cost_usd"] == group["cost_usd"] == call["cost_usd"] == 0.5
    assert "total_credits" not in response and "credits" not in group and "credits" not in call


def test_settled_enrichments_do_not_spend_the_twin_budget(analytics):
    bases = []
    errors = []

    def hook(basis):
        bases.append((basis.input_tokens, basis.byok))
        return basis.input_tokens

    configure(
        emit_llm_calls=True,
        credits=hook,
        default_prices=False,
        on_error=lambda _error, info: errors.append(info["kind"]),
    )
    interaction = start_interaction(user_id="u")
    assert interaction.record_span_call(**CALL, cost_usd=0.5)
    for byok in (True, False, True):
        assert not interaction.record_span_call(**CALL, byok=byok)
    assert interaction.record_call(**{**CALL, "input_tokens": 100})
    interaction.end()

    response = analytics.one("ai_response_received")["properties"]
    call = analytics.one("ai_llm_response_received")["properties"]
    assert bases == [(10, None), (10, True), (10, False), (10, True), (100, True)]
    assert not errors
    assert response["total_credits"] == response["usage_breakdown"][0]["credits"] == call["credits"] == 100


def test_falsey_credits_hook_is_not_called(analytics):
    attempts = []

    class FalseyHook:
        def __bool__(self):
            return False

        def __call__(self, basis):
            attempts.append(basis)
            return 7

    configure(emit_llm_calls=True, credits=FalseyHook())
    interaction = start_interaction(user_id="u")
    assert interaction.record_call(**CALL)
    interaction.end()

    response = analytics.one("ai_response_received")["properties"]
    call = analytics.one("ai_llm_response_received")["properties"]
    assert not attempts
    assert "total_credits" not in response and "credits" not in response["usage_breakdown"][0]
    assert "credits" not in call


@pytest.mark.parametrize("report_order", ["span-first", "wrapper-first"])
@pytest.mark.parametrize("end_timing", ["after-pricing", "during-merged-hook", "after-first-hook"])
def test_overlapping_twins_count_once_at_full_cap(analytics, report_order, end_timing):
    first_entered, first_release = threading.Event(), threading.Event()
    merged_entered, merged_release = threading.Event(), threading.Event()
    bases = []

    def hook(basis):
        bases.append((basis.input_tokens, basis.cost_usd))
        if len(bases) == 1:
            first_entered.set()
            assert first_release.wait(5)
        else:
            merged_entered.set()
            assert merged_release.wait(5)
        return basis.input_tokens

    during_end = []

    def redact(text):
        during_end.append(interaction.usage())
        return text

    configure(
        emit_llm_calls=True,
        credits=hook,
        limits={"max_calls_per_interaction": 1},
        capture_content=True,
        redact=redact,
    )
    interaction = start_interaction(user_id="u")
    filler = {**CALL, "response_id": "filler", "input_tokens": 1}
    assert interaction.record_call(**filler, credits=1)
    span_report = (interaction.record_span_call, {**CALL, "cost_usd": 0.5})
    wrapper_report = (interaction.record_call, {**CALL, "input_tokens": 100})
    first_report, twin_report = (
        (span_report, wrapper_report) if report_order == "span-first" else (wrapper_report, span_report)
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        first_future = pool.submit(first_report[0], **first_report[1])
        try:
            assert first_entered.wait(5)
            twin_future = pool.submit(twin_report[0], **twin_report[1])
            assert merged_entered.wait(5)
            if end_timing == "after-first-hook":
                first_release.set()
                assert first_future.result(timeout=5)
            snapshot = interaction.usage()
            if end_timing != "after-pricing":
                interaction.end(response_text="answer")
                assert during_end and all(usage == snapshot for usage in during_end)
                assert snapshot == interaction.usage()
        finally:
            first_release.set()
            merged_release.set()
        assert first_future.result(timeout=5)
        assert twin_future.result(timeout=5)
    if end_timing == "after-pricing":
        interaction.end()

    response = analytics.one("ai_response_received")["properties"]
    first, merged = [event["properties"] for event in analytics.named("ai_llm_response_received")]
    (group,) = response["usage_breakdown"]
    assert bases == [(10, 0.5) if report_order == "span-first" else (100, None), (100, 0.5)]
    assert response["llm_call_count"] == 2 and response["total_input_tokens"] == 101
    assert group["input_tokens"] == 101
    assert (snapshot.call_count, snapshot.input_tokens, snapshot.credits) == (2, 101, None)
    assert first["credits"] == first["input_tokens"] == 1
    assert merged["input_tokens"] == 100 and merged["cost_usd"] == 0.5
    if end_timing != "after-pricing":
        assert "credits" not in merged and "total_credits" not in response
        assert "credits" not in group
    else:
        assert merged["credits"] == 100 and response["total_credits"] == group["credits"] == 101


@pytest.mark.parametrize("twin", [False, True])
@pytest.mark.parametrize("failure", ["invalid", "raises"])
def test_failing_hook_stops_after_reentrant_enrichment(analytics, twin, failure):
    bases = []
    errors = []
    interaction = start_interaction(user_id="u")

    def hook(basis):
        bases.append((basis.input_tokens, basis.cost_usd, basis.byok))
        if len(bases) == 2:
            assert not interaction.record_span_call(**CALL, byok=True)
            if failure == "raises":
                raise ValueError("cannot price this basis")
            return -1
        return basis.input_tokens

    configure(emit_llm_calls=True, credits=hook, on_error=lambda _error, info: errors.append(info["kind"]))
    assert interaction.record_span_call(**CALL, cost_usd=0.50)
    if twin:
        assert interaction.record_call(**{**CALL, "input_tokens": 100})
    else:
        assert not interaction.record_span_call(**CALL, agent_name="planner")
    interaction.end()

    response = analytics.one("ai_response_received")["properties"]
    call = analytics.one("ai_llm_response_received")["properties"]
    (group,) = response["usage_breakdown"]
    assert bases == [(10, 0.50, None), (100 if twin else 10, 0.50, None)]
    assert errors == ["user_callback"]
    assert response["total_cost_usd"] == group["cost_usd"] == call["cost_usd"] == 0.50
    assert "total_credits" not in response and "credits" not in group and "credits" not in call


def test_cap_slot_freed_by_error_handler_does_not_reprice(analytics):
    interaction = start_interaction(user_id="u")
    attempts = []
    snapshots = []

    def hook(basis):
        attempts.append(basis.input_tokens)
        if len(attempts) == 1:
            raise ValueError("cannot price this basis")
        return 7

    configure(
        emit_llm_calls=True,
        credits=hook,
        limits={"max_calls_per_interaction": 1},
        on_error=lambda _error, info: (
            snapshots.append(interaction.pause()) if info["kind"] == "user_callback" else None
        ),
    )
    assert interaction.record_call(**CALL, credits=5)
    assert interaction.record_call(**{**CALL, "response_id": "next", "input_tokens": 20})
    interaction.end()

    assert len(snapshots) == 1 and snapshots[0] is not None
    assert attempts == [20]
    paused, final = [event["properties"] for event in analytics.named("ai_response_received")]
    first, second = [event["properties"] for event in analytics.named("ai_llm_response_received")]
    assert paused["total_credits"] == first["credits"] == 5
    assert final["llm_call_count"] == 1 and second["response_id"] == "next"
    assert (
        "total_credits" not in final
        and "credits" not in final["usage_breakdown"][0]
        and "credits" not in second
    )


@pytest.mark.parametrize("interrupt", ["end", "same-source"])
def test_unmatched_report_is_not_admitted_during_its_hook(analytics, interrupt):
    entered, release = threading.Event(), threading.Event()

    def hook(basis):
        entered.set()
        assert release.wait(5)
        return basis.input_tokens

    configure(emit_llm_calls=True, credits=hook, limits={"max_calls_per_interaction": 1})
    interaction = start_interaction(user_id="u")
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(interaction.record_call, **CALL)
        try:
            assert entered.wait(5)
            if interrupt == "same-source":
                assert interaction.record_call(**{**CALL, "input_tokens": 20}, credits=5)
            interaction.end()
        finally:
            release.set()
        assert not pending.result(timeout=5)

    response = analytics.one("ai_response_received")["properties"]
    if interrupt == "end":
        assert response["llm_call_count"] == 0
        assert not analytics.named("ai_llm_response_received")
    else:
        call = analytics.one("ai_llm_response_received")["properties"]
        assert response["llm_call_count"] == call["call_index"] == 1
        assert response["total_credits"] == call["credits"] == 5
        assert response["total_input_tokens"] == call["input_tokens"] == 20


@pytest.mark.parametrize("mode", ["same-source", "twin", "twin-with-overflow"])
def test_ready_events_keep_order_when_delivery_starts_a_reprice(analytics, mode):
    entered, release = threading.Event(), threading.Event()
    delivered = []
    twin = mode != "same-source"

    def hook(basis):
        if basis.byok or (twin and basis.cost_usd == 0.5):
            entered.set()
            assert release.wait(5)
        if twin and basis.cost_usd == 0.5:
            return 2 * basis.input_tokens
        return basis.input_tokens

    class Client:
        def track(self, *args, **kwargs):
            if kwargs["event"] == "ai_llm_response_received":
                props = kwargs["properties"]
                delivered.append(props)
                if props["response_id"] == "a":
                    worker = (
                        pool.submit(
                            interaction.record_span_call, **{**second, "input_tokens": 10}, cost_usd=0.5
                        )
                        if twin
                        else pool.submit(interaction.record_call, **second, byok=True)
                    )
                    workers.append(worker)
                    assert entered.wait(5)
            return analytics.track(*args, **kwargs)

    configure(analytics=Client(), emit_llm_calls=True, credits=hook, default_prices=False)
    if mode == "twin-with-overflow":
        configure(limits={"max_calls_per_interaction": 2})
    interaction = start_interaction(user_id="u")
    first, second, third = ({**CALL, "response_id": key} for key in ("a", "b", "c"))
    first["model"] = "first-model"
    second["input_tokens"] = 100
    third["model"] = "third-model"
    workers = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            assert interaction.record_span_call(**first)
            assert interaction.record_call(**second)
            assert interaction.record_call(**third)
            assert not delivered
            assert interaction.record_call(**first)
            assert [props["response_id"] for props in delivered] == (["a"] if twin else ["a", "b", "c"])
            if not twin:
                assert "credits" not in delivered[1]
        finally:
            release.set()
        assert workers[0].result(timeout=5) is twin
    assert [props["response_id"] for props in delivered] == ["a", "b", "c"]
    interaction.end()
    if twin:
        response = analytics.one("ai_response_received")["properties"]
        group = next(group for group in response["usage_breakdown"] if group["model"] == second["model"])
        assert delivered[1]["cost_usd"] == group["cost_usd"] == 0.5
        assert delivered[1]["credits"] == group["credits"] == 200
