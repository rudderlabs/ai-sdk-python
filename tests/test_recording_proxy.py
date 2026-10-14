"""The recording proxy, with the mock LLM server as upstream and the real provider clients."""

from __future__ import annotations

import anthropic
import httpx
import openai

from cassettes import RecordingProxy, provider_facts


def test_records_json_and_streamed_calls(server):
    override = ("/chat/completions", {"reasoning_effort": "none"})
    with RecordingProxy(server.url, override) as proxy:
        oai = openai.OpenAI(api_key="sk-mock", base_url=f"{proxy.url}/v1", max_retries=0)
        reply = oai.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
        stream = oai.chat.completions.create(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            stream_options={"include_usage": True},
        )
        text = "".join(c.choices[0].delta.content or "" for c in stream if c.choices)
        claude = anthropic.Anthropic(api_key="sk-ant-mock", base_url=proxy.url, max_retries=0)
        with claude.messages.stream(
            model="c", max_tokens=10, messages=[{"role": "user", "content": "hi"}]
        ) as s:
            final = s.get_final_message()
        cassette = proxy.cassette({"OPENAI_API_KEY": "sk-mock-not-recorded"})

    # The clients still work through the proxy.
    assert reply.choices[0].message.content == "Mock answer: hi"
    assert text.strip() == "Mock answer: hi"
    assert final.content[0].type == "text" and final.usage.output_tokens == 12
    # The override reaches the upstream on its route only.
    assert [r.get("reasoning_effort") for r in server.requests] == ["none", "none", None]

    assert cassette["synthetic"] is False and cassette["recorded_at"]
    assert [i["request"] for i in cassette["interactions"]] == [
        {"method": "POST", "path": "/v1/chat/completions"},
        {"method": "POST", "path": "/v1/chat/completions"},
        {"method": "POST", "path": "/v1/messages"},
    ]
    assert cassette["interactions"][1]["response"]["events"][-1] == {"payload": "[DONE]"}
    assert cassette["interactions"][2]["response"]["events"][1] == {
        "event": "ping",
        "payload": {"type": "ping"},
    }
    chat = {"input": 25, "output": 12, "cached": 8, "cache_write": 0, "reasoning": 4}
    assert provider_facts(cassette) == [
        {
            "api": "openai.chat",
            "status": "success",
            "model": "m",
            "finish_reason": "stop",
            "usage": chat,
            "tools": [],
        },
        {
            "api": "openai.chat",
            "status": "success",
            "model": "m",
            "finish_reason": "stop",
            "usage": chat,
            "tools": [],
        },
        {
            "api": "anthropic.messages",
            "status": "success",
            "model": "c",
            "finish_reason": "end_turn",
            "usage": {"input": 49, "output": 12, "cached": 16, "cache_write": 8, "reasoning": 0},
            "tools": [],
        },
    ]


def test_streams_without_buffering(server):
    server.script("chat", {"sse": 'data: {"first": true}\n\n', "hang_after": True})
    with RecordingProxy(server.url) as proxy:
        body = {"model": "m", "messages": [], "stream": True}
        with httpx.stream("POST", f"{proxy.url}/v1/chat/completions", json=body, timeout=10) as response:
            first = next(response.iter_lines())  # arrives while the upstream stream is still open
            server.reset()  # ends the upstream stream
    assert first == 'data: {"first": true}'
