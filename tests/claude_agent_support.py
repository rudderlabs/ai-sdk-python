"""Messages shared by Claude Agent adapter tests."""


def result():
    from claude_agent_sdk import ResultMessage

    return ResultMessage(
        subtype="success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=False,
        num_turns=1,
        session_id="s",
        total_cost_usd=0.01,
        usage={"input_tokens": 5, "output_tokens": 2},
    )


def messages(frames):
    from claude_agent_sdk._internal.message_parser import parse_message

    async def messages():
        for frame in frames:
            yield parse_message(frame)

    return messages
