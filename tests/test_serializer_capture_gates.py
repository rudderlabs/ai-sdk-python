"""ID-only stream reads require content capture, even with text consumers enabled."""

from types import SimpleNamespace

import pytest

from rudderstack.ai import ai_interaction, configure
from rudderstack.ai.bedrock import wrap_bedrock
from rudderstack.ai.google_genai import wrap_google_genai
from serializer_support import Hiding


class Counted(Hiding):
    """Counts its serializer's runs, on it or a copy of it."""

    runs = 0

    def model_dump(self, **kwargs):
        Counted.runs += 1
        return self._shown


@pytest.mark.parametrize("provider", ["bedrock", "google"])
@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("outcome", ["success", "error", "empty"])
def test_id_only_serializers_require_capture(analytics, provider, capture, outcome):
    configure(capture_content=capture, emit_llm_calls=True, evaluator=lambda turn: None)
    Counted.runs = 0
    if provider == "bedrock":
        holder = Counted(
            {"toolUse": {"toolUseId": "shown", "name": "lookup"}},
            toolUse={"toolUseId": "native", "name": "lookup"},
        )
        chunks = [
            {"contentBlockStart": {"contentBlockIndex": 0, "start": holder}},
            {"messageStop": {"stopReason": "tool_use"}},
        ]
    else:
        holder = Counted(
            {"function_call": {"id": "shown", "name": "lookup", "args": {}}},
            function_call={"id": "native", "name": "lookup", "args": {}},
        )
        chunks = [
            {
                "candidates": [{"content": {"parts": [{"text": "done"}]}, "finish_reason": "STOP"}],
                "automatic_function_calling_history": [
                    {"role": "model", "parts": [holder]},
                    {"role": "user", "parts": [{"function_response": {"name": "lookup", "response": {}}}]},
                ],
            }
        ]
    error = TimeoutError("stream timed out") if outcome == "timeout" else RuntimeError("stream failed")

    def stream(**kwargs):
        if outcome == "empty":
            return
        yield chunks[0]
        if outcome in ("error", "timeout"):
            raise error
        yield from chunks[1:]

    with ai_interaction(user_id="u") as interaction:
        assert interaction._wants_text
        if provider == "bedrock":
            client = SimpleNamespace(converse_stream=lambda **kw: {"stream": stream(**kw)})
            result = wrap_bedrock(client).converse_stream(modelId="m", messages=[])["stream"]
        else:
            client = SimpleNamespace(models=SimpleNamespace(generate_content_stream=stream))
            result = wrap_google_genai(client).models.generate_content_stream(model="m", contents=[])
        if outcome in ("error", "timeout"):
            with pytest.raises(type(error)) as caught:
                list(result)
            assert caught.value is error
        elif outcome == "cancelled":
            assert next(result) is chunks[0]
            result.close()
        else:
            assert list(result) == ([] if outcome == "empty" else chunks)
        if outcome != "empty":
            interaction.record_tool_call(tool_call_ids=["native"], tool_names=["lookup"])

    assert Counted.runs == (1 if capture and outcome != "empty" else 0)
    for event in analytics.named("ai_llm_response_received"):
        tools = event["properties"].get("output_tool_calls")
        if capture and outcome != "empty":
            assert tools[0]["id"] == "shown"
        else:
            assert tools is None
    assert analytics.one("ai_response_received")["properties"].get("tool_call_count", 0) == (
        0 if outcome == "empty" else 1
    )
