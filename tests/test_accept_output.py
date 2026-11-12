import pytest

from rudderstack.ai import ai_interaction, ai_task, configure

CAPPED = {"provider": "anthropic", "model": "m", "finish_reason": "max_tokens"}
NORMAL = {"provider": "anthropic", "model": "m", "finish_reason": "end_turn"}
FILTERED = {"provider": "openai", "model": "m", "finish_reason": "content_filter"}
RATE_LIMITED = {"provider": "openai", "model": "m", "error_type": "rate_limit", "finish_reason": "length"}
APP_ERROR = {"status": "error", "error_type": "app_error"}


@pytest.mark.parametrize(
    ("before", "accept", "after", "end", "expected"),
    [
        ([CAPPED], False, [], APP_ERROR, ("incomplete", "length")),
        ([CAPPED], False, [], {}, ("incomplete", "length")),
        ([CAPPED], True, [], APP_ERROR, ("error", "app_error")),
        ([CAPPED], True, [], {}, ("success", None)),
        ([CAPPED], True, [CAPPED], APP_ERROR, ("incomplete", "length")),
        ([CAPPED], True, [NORMAL], {}, ("success", None)),
        ([FILTERED], True, [], {}, ("error", "content_filter")),
        ([RATE_LIMITED], True, [], APP_ERROR, ("error", "rate_limit")),
        ([], True, [CAPPED], {}, ("incomplete", "length")),
    ],
    ids=[
        "unaccepted cap then app error",
        "unaccepted cap derived",
        "accepted cap then app error",
        "accepted cap derived",
        "later cap counts again",
        "later success stays success",
        "content filter is not a cap",
        "provider error is kept",
        "accept before any call",
    ],
)
def test_accept_output(analytics, before, accept, after, end, expected):
    with ai_interaction(user_id="u") as interaction:
        for call in before:
            interaction.record_call(**call)
        if accept:
            interaction.accept_output()
        for call in after:
            interaction.record_call(**call)
        interaction.end(**end)
    props = analytics.one("ai_response_received")["properties"]
    assert (props["response_status"], props.get("error_type")) == expected


def test_accept_output_keeps_the_call_finish_reason(analytics):
    configure(emit_llm_calls=True)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(**CAPPED)
        interaction.accept_output()
    assert analytics.one("ai_llm_response_received")["properties"]["finish_reason"] == "max_tokens"


def test_task_accepted_cap_then_failure_is_app_error(analytics):
    def job() -> None:
        with ai_task("job") as task:
            task.record_call(**CAPPED)
            task.accept_output()
            raise Exception("downstream lookup failed")

    with pytest.raises(Exception, match="downstream lookup failed"):
        job()
    props = analytics.one("ai_response_received")["properties"]
    assert (props["response_status"], props["error_type"]) == ("error", "app_error")
