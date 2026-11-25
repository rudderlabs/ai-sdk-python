"""Callback fakes shared by reentry, classification and delivery tests."""

from typing import Any

from rudderstack.ai import Turn, ai_interaction


def paused_tool_delivery(send, interaction, tool_result_outcome):
    def deliver(event, props, timestamp=None):
        send(event, props, timestamp)
        if event == "ai_response_received" and props["response_status"] == "paused":
            interaction.record_tool_call(tool_call_ids=["call-1"], tool_names=["lookup"])
            interaction.record_tool_result(
                "call-1", **tool_result_outcome(result={"successful": True}, error=False)
            )

    return deliver


def recording_classifier(seen):
    def classify(turn: Turn) -> dict[str, Any]:
        seen.append(turn)
        return {"intent": "order_status", "outcome": "resolved"}

    return classify


def blocking_event_handler(entered, release, finished):
    def blocked(source, event):
        entered.set()
        release.wait()
        finished.set()

    return blocked


def query_tool(query: str) -> str:
    if query == "B":
        raise TimeoutError("B timed out")
    return query


def reentrant_redactor(source, reenter):
    def redact(text):
        if source == "redactor":
            reenter()
        return text

    return redact


async def disconnect_app(scope: Any, receive: Any, send: Any) -> None:
    await receive()
    with ai_interaction(user_id="u"):
        pass


def blocking_classifier(release):
    def blocked(turn: Turn) -> dict[str, Any]:
        release.wait(5)
        return {"intent": "order_status", "outcome": "resolved"}

    return blocked


def late_flush(release):
    def flush(self) -> None:
        release.wait()
        raise self.error

    return flush


def callback_redactor(callback):
    def redact(text):
        callback()
        return text

    return redact


def callback_price(callback):
    def credits(_):
        callback()
        return 1

    return credits


def callback_properties(callback):
    def properties(*_):
        callback()
        return {}

    return properties
