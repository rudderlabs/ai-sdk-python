"""Per-call content and ``call_index`` on ``ai_llm_response_received``, via ``record_call``."""

from __future__ import annotations

import copy
import json
import time
from typing import Any
from uuid import UUID

import pytest

from rudderstack.ai import _core, ai_interaction, configure, start_interaction
from rudderstack.ai._call_content import _bytes, _json_bytes, _leaves, trim_input_messages, uri_part

CALL: dict[str, Any] = {"provider": "openai", "model": "gpt-4o-mini", "input_tokens": 10, "output_tokens": 5}
CONTENT_FIELDS = ("input_messages", "input_truncated", "output_text", "output_tool_calls")


def text(role: str, content: str) -> dict[str, Any]:
    return {"role": role, "parts": [{"type": "text", "content": content}]}


def llm_events(analytics: Any) -> list[dict[str, Any]]:
    return [e["properties"] for e in analytics.named("ai_llm_response_received")]


def size(properties: dict[str, Any]) -> int:
    return len(json.dumps(properties, ensure_ascii=False, separators=(",", ":")).encode())


def test_call_index_counts_from_one_by_call_count(analytics: Any) -> None:
    configure(emit_llm_calls=True)
    with ai_interaction(user_id="u") as i:
        i.record_call(**CALL, response_id="a")
        i.record_call(**CALL, response_id="b", call_count=3)
        i.record_call(**CALL, response_id="c")
    events = llm_events(analytics)
    assert [p["call_index"] for p in events] == [1, 2, 5]
    for p in events:
        assert not set(CONTENT_FIELDS) & p.keys()


def test_no_call_event_without_emit_llm_calls(analytics: Any) -> None:
    configure(capture_content=True)
    with ai_interaction(user_id="u") as i:
        i.record_call(**CALL, input_messages=[text("user", "hi")], output_text="yo-secret")
    assert analytics.named("ai_llm_response_received") == []
    assert "yo-secret" not in json.dumps(analytics.events)


def test_call_index_continues_after_pause_and_resume(analytics: Any) -> None:
    configure(emit_llm_calls=True)
    i = start_interaction(user_id="u")
    i.record_call(**CALL, response_id="a")
    i.pause()
    i.resume()
    i.record_call(**CALL, response_id="b")
    i.end()
    assert [p["call_index"] for p in llm_events(analytics)] == [1, 2]


def test_call_index_continues_after_a_json_restored_pause(analytics: Any) -> None:
    configure(emit_llm_calls=True)
    first = start_interaction(user_id="u")
    first.record_call(**CALL, response_id="a")
    snapshot = json.loads(json.dumps(first.pause()))
    assert snapshot["call_sequence"] == 1
    second = start_interaction(resume=snapshot)
    second.record_call(**CALL, response_id="b")
    second.end()
    assert [p["call_index"] for p in llm_events(analytics)] == [1, 2]


def test_snapshot_has_no_call_sequence_without_emit_llm_calls(analytics: Any) -> None:
    i = start_interaction(user_id="u")
    i.record_call(**CALL)
    assert "call_sequence" not in i.pause()


def test_content_is_sent_with_both_flags(analytics: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True)
    messages = [text("system", "Be brief."), text("user", "Where is my order?")]
    with ai_interaction(user_id="u") as i:
        i.record_call(
            **CALL,
            input_messages=messages,
            output_text="Checking.",
            output_tool_calls=[{"name": "lookup", "arguments": '{"order":"1"}'}, {"name": "noop"}],
        )
    (p,) = llm_events(analytics)
    assert p["call_index"] == 1
    assert p["input_messages"] == messages
    assert p["output_text"] == "Checking."
    assert p["output_tool_calls"] == [{"name": "lookup", "arguments": {"order": "1"}}, {"name": "noop"}]
    assert "input_truncated" not in p


def test_capture_content_off_sends_only_call_index(analytics: Any) -> None:
    configure(emit_llm_calls=True)
    with ai_interaction(user_id="u") as i:
        i.record_call(
            **CALL,
            input_messages=[text("user", "secret")],
            output_text="secret",
            output_tool_calls=[{"name": "lookup"}],
        )
    (p,) = llm_events(analytics)
    assert p["call_index"] == 1
    assert not set(CONTENT_FIELDS) & p.keys()
    assert "secret" not in json.dumps(analytics.events)


def test_the_interactions_own_capture_content_wins(analytics: Any) -> None:
    configure(emit_llm_calls=True)
    with ai_interaction(user_id="u", capture_content=True) as i:
        i.record_call(**CALL, output_text="visible")
    assert llm_events(analytics)[0]["output_text"] == "visible"


def test_every_string_is_masked_like_prompt_text(analytics: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True)
    with ai_interaction(user_id="u") as i:
        i.record_call(
            **CALL,
            input_messages=[
                text("user", "mail me at ann@example.com"),
                {
                    "role": "assistant",
                    "parts": [
                        {
                            "type": "tool_call",
                            "id": "t1",
                            "name": "send",
                            "arguments": {"to": "bob@example.com"},
                        }
                    ],
                },
            ],
            output_text="sent to cy@example.com",
            output_tool_calls=[{"name": "send", "arguments": {"to": "di@example.com"}}],
        )
    assert "@example.com" not in json.dumps(analytics.events)
    (p,) = llm_events(analytics)
    assert p["output_text"] == "sent to [email]"
    assert p["output_tool_calls"] == [{"name": "send", "arguments": {"to": "[email]"}}]


def test_a_failed_redaction_withholds_the_field(analytics: Any) -> None:
    def redact(t: str) -> str:
        if "boom" in t:
            raise ValueError("hook failed")
        return t

    configure(emit_llm_calls=True, capture_content=True, redact=redact, on_error=lambda *_: None)
    with ai_interaction(user_id="u") as i:
        i.record_call(
            **CALL,
            input_messages=[text("user", "ok"), text("user", "boom")],
            output_text="fine",
            output_tool_calls=[{"name": "f", "arguments": {"q": "boom"}}],
        )
    (p,) = llm_events(analytics)
    assert p["output_text"] == "fine"
    assert not {"input_messages", "input_truncated", "output_tool_calls"} & p.keys()


def test_calls_past_the_cap_send_no_content(analytics: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True, limits={"max_calls_per_interaction": 1})
    with ai_interaction(user_id="u") as i:
        i.record_call(**CALL, response_id="a", output_text="one")
        i.record_call(**CALL, response_id="b", output_text="two")
        i.record_call(**CALL, response_id="c", output_text="three")
    events = llm_events(analytics)
    assert [(p["call_index"], p.get("output_text")) for p in events] == [(1, "one"), (2, None), (3, None)]


def test_a_twin_with_more_calls_moves_the_index_on(analytics: Any) -> None:
    configure(emit_llm_calls=True)
    with ai_interaction(user_id="u") as i:
        times = {"started_ns": 1_000_000_000, "ended_ns": 2_000_000_000}
        i.record_span_call(**CALL, response_id="twin", **times)
        i.record_call(**CALL, response_id="twin", call_count=3, **times)
        i.record_call(**CALL, response_id="next")
    assert [p["call_index"] for p in llm_events(analytics)] == [1, 4]


def run_sized(analytics: Any, messages: list[dict[str, Any]], output: str | None = None) -> dict[str, Any]:
    configure(emit_llm_calls=True, capture_content=True)
    with ai_interaction(user_id="u") as i:
        i.record_call(**CALL, input_messages=messages, output_text=output)
    return llm_events(analytics)[0]


def test_content_that_fits_is_not_truncated(analytics: Any) -> None:
    p = run_sized(analytics, [text("system", "S"), text("user", "U")], "out")
    assert len(p["input_messages"]) == 2
    assert "input_truncated" not in p


def test_oldest_messages_after_the_system_prompt_go_first(analytics: Any) -> None:
    history = [
        text("system", "SYSTEM"),
        *[text("assistant" if n % 2 else "user", f"{n}:{'x' * 4000}") for n in range(9)],
        text("user", "LAST"),
    ]
    p = run_sized(analytics, history, "out")
    kept = p["input_messages"]
    assert p["input_truncated"] is True
    assert kept[0]["parts"][0]["content"] == "SYSTEM"
    assert kept[-1]["parts"][0]["content"] == "LAST"
    middle = [int(m["parts"][0]["content"].split(":")[0]) for m in kept[1:-1]]
    assert 0 < len(middle) < 9
    assert middle == list(range(9 - len(middle), 9))
    assert size(p) <= _core.MAX_PROPERTIES_BYTES


def test_shortening_cuts_only_the_excess_bytes(analytics: Any) -> None:
    p = run_sized(analytics, [text("system", "S"), text("user", "a" * 40_000)])
    assert size(p) == _core.MAX_PROPERTIES_BYTES
    assert p["input_truncated"] is True


def test_multibyte_text_is_cut_by_its_encoded_size(analytics: Any) -> None:
    p = run_sized(analytics, [text("system", "S"), text("user", "€" * 20_000)])
    assert _core.MAX_PROPERTIES_BYTES - 3 < size(p) <= _core.MAX_PROPERTIES_BYTES


def test_the_system_prompt_is_shortened_last(analytics: Any) -> None:
    p = run_sized(analytics, [text("system", "s" * 25_000), text("user", "u" * 25_000)])
    system, user = p["input_messages"]
    assert len(system["parts"][0]["content"]) == 25_000
    assert len(user["parts"][0]["content"]) < 5_000


def test_output_text_goes_before_the_input_is_sacrificed(analytics: Any) -> None:
    p = run_sized(analytics, [text("system", "S"), text("user", "U")], "x" * 31_000)
    assert "output_text" not in p
    assert len(p["input_messages"]) == 2
    assert "input_truncated" not in p


def test_a_string_over_the_masking_cap_is_shortened(analytics: Any) -> None:
    p = run_sized(analytics, [text("user", "y" * 40_000)])
    assert p["input_truncated"] is True
    assert 0 < len(p["input_messages"][0]["parts"][0]["content"]) <= 32_000


def tool_call(arguments: Any) -> dict[str, Any]:
    return {"type": "tool_call", "id": "c1", "name": "lookup", "arguments": arguments}


def tool_response(response: Any) -> dict[str, Any]:
    return {"type": "tool_call_response", "id": "c1", "response": response}


def trim_one_cut_at_a_time(messages: list[Any], over: int) -> list[Any] | None:
    """The trim as first written (a pop per message, every string re-collected per cut): the reference."""

    def longest(pool: list[Any]) -> Any:
        best = None
        for leaf in pool:
            if leaf[2] > (best[2] if best else 0):
                best = leaf
        return best

    kept = list(messages)
    first = next((i for i, m in enumerate(kept) if m.get("role") != "system"), len(kept))
    while over > 0 and len(kept) > first + 1:
        dropped = kept.pop(first)
        over -= _bytes(dropped) + 1
    if over <= 0:
        return kept
    copied = copy.deepcopy(kept)
    while over > 0:
        leaves: list[Any] = []
        for m in copied:
            _leaves(m, leaves, m.get("role") == "system")
        target = longest([leaf for leaf in leaves if not leaf[3]]) or longest(leaves)
        if target is None:
            return None
        holder, key, _, _ = target
        chars = list(holder[key])
        while chars and over > 0:
            over -= _json_bytes(chars.pop())
        holder[key] = "".join(chars)
    return copied


TRIM_CASES: dict[str, list[dict[str, Any]]] = {
    "history": [
        text("system", "rules é😀"),
        text("system", 'tie\n"<'),
        text("user", "first <q>"),
        {
            "role": "assistant",
            "parts": [tool_call({"q": "ties", "deep": {"content": ["a\u2028b", "\x01x"]}})],
        },
        {"role": "tool", "parts": [tool_response({"rows": ["éé", "😀"], "content": "tie4"})]},
        text("system", "mid <\u2028>"),
        {
            "role": "user",
            "parts": [{"type": "text", "content": "last é"}, {"type": "reasoning", "content": "tie4"}],
        },
    ],
    "one message": [
        text("system", "sys1"),
        text("system", "sys2 😀"),
        {
            "role": "user",
            "parts": [
                {"type": "text", "content": 'say "hi"\n'},
                tool_response({"rows": ["ab", "cd", "é\x1f"], "content": {"inner": "x<y"}}),
                tool_call({"arguments": "😀😀", "response": ["\u2028\u2028", "ab"]}),
                {"type": "data", "note": "not content", "payload": {"response": ["deep", "ab"]}},
            ],
        },
    ],
    "only system": [text("system", "ab"), text("system", "é😀\n"), text("system", "cd")],
}


@pytest.mark.parametrize("name", list(TRIM_CASES))
def test_trimming_matches_the_one_cut_at_a_time_reference(name: str) -> None:
    messages = TRIM_CASES[name]
    overs = range(-1, _bytes(messages) + 2)  # nothing cut, mid-string and boundary cuts, then nothing left
    got = [trim_input_messages(copy.deepcopy(messages), over) for over in overs]
    want = [trim_one_cut_at_a_time(copy.deepcopy(messages), over) for over in overs]
    assert [over for over, g, w in zip(overs, got, want, strict=True) if g != w] == []
    assert got[0] == messages
    assert got[-1] is None


def test_trimming_twenty_thousand_short_strings_takes_one_pass() -> None:
    response = ["v"] * 20_000
    messages = [{"role": "user", "parts": [{"type": "text", "content": "hi"}, tool_response(response)]}]
    started = time.perf_counter()
    fitted = trim_input_messages(messages, 2 + 10_000)
    assert time.perf_counter() - started < 2
    assert fitted is not None
    hi, tool = fitted[0]["parts"]
    assert hi["content"] == ""  # the longest goes first
    assert tool["response"] == [""] * 10_000 + ["v"] * 10_000  # ties go in message order
    assert response == ["v"] * 20_000


def test_data_uris_never_reach_the_event(analytics: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True)
    parts = [
        {"type": "uri", "modality": "image", "uri": "data:image/png;base64,SECRETBYTES"},
        {
            "type": "uri",
            "modality": "image",
            "uri": "DATA:image/jpeg;base64,MORESECRET",
            "mime_type": "image/x",
        },
        {"type": "blob", "modality": "image", "mime_type": "image/png", "content": "BLOBSECRET"},
        {"type": "uri", "modality": "image", "uri": "https://example.com/a.png"},
    ]
    with ai_interaction(user_id="u") as i:
        i.record_call(**CALL, input_messages=[{"role": "user", "parts": parts}])
    out = json.dumps(analytics.events, separators=(",", ":"))
    for leaked in ("SECRETBYTES", "MORESECRET", "BLOBSECRET", "base64"):
        assert leaked not in out
    assert '"type":"blob","modality":"image","mime_type":"image/png"' in out
    assert '"mime_type":"image/x"' in out
    assert "https://example.com/a.png" in out


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        ("data:image/png;base64,AAAA", [{"type": "blob", "modality": "image", "mime_type": "image/png"}]),
        ("https://x/y.png", [{"type": "uri", "modality": "image", "uri": "https://x/y.png"}]),
    ],
)
def test_uri_part_turns_a_data_uri_into_a_blob(uri: str, expected: list[dict[str, Any]]) -> None:
    assert uri_part("image", uri) == expected


S3 = (
    "https://bucket.s3.amazonaws.com/a.png?X-Amz-Algorithm=AWS4-HMAC-SHA256"
    "&X-Amz-Credential=SECRETCRED&X-Amz-Signature=SECRETSIG"
)
SAS = "https://acct.blob.core.windows.net/c/doc.pdf?sv=2025-01-05&sp=r&sig=SECRETSIG#page=2"
# A masked value runs past the `?`: the URI is masked whole.
SPANNING = [
    "https://u:pa?ss@h/a.png",
    "https://example.com/password=abc?x",
    "https://example.com/password=abc?x=1&sig=SECRETSIG",
    "https://example.com/password=abcd?x&sig=SECRETSIG",
]
SPANNING_SENT = ["[secret]"] * len(SPANNING)


def test_uri_parts_lose_query_string_and_fragment(analytics: Any) -> None:
    # Presigned media URLs carry credentials in the query string; the cut follows masking.
    configure(emit_llm_calls=True, capture_content=True)
    parts = [
        {"type": "uri", "modality": "image", "uri": S3},
        {"type": "uri", "modality": "document", "uri": SAS, "mime_type": "application/pdf"},
        {"type": "uri", "modality": "video", "uri": "gs://b/v.mp4#t=10"},
        {"type": "uri", "modality": "image", "uri": "DATA:image/png;base64,SECRETSIG"},
        *({"type": "uri", "modality": "image", "uri": u} for u in SPANNING),
    ]
    with ai_interaction(user_id="u") as i:
        i.record_call(**CALL, input_messages=[{"role": "user", "parts": parts}])
    out = json.dumps(analytics.events)
    for leaked in ("SECRET", "X-Amz", "sig="):
        assert leaked not in out
    assert llm_events(analytics)[0]["input_messages"] == [
        {
            "role": "user",
            "parts": [
                {"type": "uri", "modality": "image", "uri": "https://bucket.s3.amazonaws.com/a.png"},
                {
                    "type": "uri",
                    "modality": "document",
                    "uri": "https://acct.blob.core.windows.net/c/doc.pdf",
                    "mime_type": "application/pdf",
                },
                {"type": "uri", "modality": "video", "uri": "gs://b/v.mp4"},
                {"type": "blob", "modality": "image", "mime_type": "image/png"},
                *({"type": "uri", "modality": "image", "uri": u} for u in SPANNING_SENT),
            ],
        }
    ]


def test_redact_hook_changing_the_part_type_does_not_stop_the_cut(analytics: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True, redact=lambda t: "link" if t == "uri" else t)
    with ai_interaction(user_id="u") as i:
        parts = [{"type": "uri", "modality": "image", "uri": S3}]
        i.record_call(**CALL, input_messages=[{"role": "user", "parts": parts}])
    out = json.dumps(analytics.events)
    assert "SECRET" not in out and "X-Amz" not in out
    assert llm_events(analytics)[0]["input_messages"] == [
        {
            "role": "user",
            "parts": [{"type": "link", "modality": "image", "uri": "https://bucket.s3.amazonaws.com/a.png"}],
        }
    ]


def test_uri_masked_whole_when_hook_token_matches_raw_text_before_the_query(analytics: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True, redact=lambda t: t.replace("[secret]", "abc?MASKED"))
    with ai_interaction(user_id="u") as i:
        parts = [{"type": "uri", "modality": "image", "uri": "https://u:abc?tail@h/a.png"}]
        i.record_call(**CALL, input_messages=[{"role": "user", "parts": parts}])
    assert llm_events(analytics)[0]["input_messages"] == [
        {"role": "user", "parts": [{"type": "uri", "modality": "image", "uri": "[secret]"}]}
    ]


def test_redact_hook_sees_no_piece_of_a_value_the_built_in_patterns_hide(analytics: Any) -> None:
    seen: list[str] = []

    def redact(text: str) -> str:
        seen.append(text)
        return text

    configure(emit_llm_calls=True, capture_content=True, redact=redact)
    with ai_interaction(user_id="u") as i:
        parts = [{"type": "uri", "modality": "image", "uri": u} for u in SPANNING]
        i.record_call(**CALL, input_messages=[{"role": "user", "parts": parts}])
    assert [t for t in seen if t.startswith(("https:", "?"))] == [
        "https://u:[secret]@h/a.png",
        "https://example.com/password=[secret]",
        "https://example.com/password=[secret]&sig=SECRETSIG",
        "https://example.com/password=[secret]&sig=SECRETSIG",
    ]


def test_input_messages_left_out_when_hook_withholds_uri_before_query(analytics: Any) -> None:
    def redact(text: str) -> str:
        if text == "https://example.com/a.png":
            raise ValueError("withheld")
        return text

    configure(emit_llm_calls=True, capture_content=True, redact=redact, on_error=lambda *_: None)
    with ai_interaction(user_id="u") as i:
        parts = [{"type": "uri", "modality": "image", "uri": "https://example.com/a.png?sig=SECRETSIG"}]
        i.record_call(**CALL, input_messages=[{"role": "user", "parts": parts}], output_text="kept")
    (call,) = llm_events(analytics)
    assert "input_messages" not in call
    assert call["output_text"] == "kept"


def test_sdk_spans_cut_uris_after_masking(analytics: Any) -> None:
    # LangChain spans carry the parts uri_part built; they are masked and cut at export.
    from langchain_core.messages import HumanMessage
    from langchain_core.outputs import Generation, LLMResult

    from rudderstack.ai.langchain import RudderStackCallbackHandler
    from test_emit_spans import attrs

    configure(emit_llm_calls=True, emit_spans=True, capture_content=True)
    h = RudderStackCallbackHandler(emit_prompt=False)
    i = start_interaction(user_id="u", emit_prompt=False)
    rid = UUID(int=1)
    blocks = [{"type": "image_url", "image_url": {"url": u}} for u in (S3, SAS, *SPANNING)]
    with i.activate():
        h.on_chat_model_start(
            {},
            [[HumanMessage(content=blocks)]],
            run_id=rid,
            parent_run_id=None,
            invocation_params={"model": "m"},
            metadata={"ls_provider": "openai"},
        )
        h.on_llm_end(LLMResult(generations=[[Generation(text="y")]]), run_id=rid)
    i.end()
    out = json.dumps(analytics.events)
    for leaked in ("SECRET", "X-Amz", "sig="):
        assert leaked not in out
    uris = [
        "https://bucket.s3.amazonaws.com/a.png",
        "https://acct.blob.core.windows.net/c/doc.pdf",
        *SPANNING_SENT,
    ]
    spans = [attrs(e) for e in analytics.events if e["event"] == "ai_otel_span"]
    span_in = next(a["gen_ai.input.messages"] for a in spans if "gen_ai.input.messages" in a)
    assert [p["uri"] for p in span_in[0]["parts"]] == uris
    assert [p["uri"] for p in llm_events(analytics)[0]["input_messages"][0]["parts"]] == uris


def test_pending_call_records_keep_call_index() -> None:
    configure(emit_llm_calls=True)
    i = start_interaction(user_id="u")
    i.record_call(**CALL, response_id="a", call_count=2)
    i.record_call(**CALL, response_id="b")
    record = _core._pending_record(i._calls[1], _core._PENDING_CALL_FIELDS)
    assert record["call_index"] == 3
    snapshot = json.loads(json.dumps(i.pause()))
    snapshot["pending_calls"] = [{**record, "matched": True, "call_event_pending": False}]
    restored = start_interaction(resume=snapshot)
    assert [c.call_index for c in restored._calls] == [3]


def test_no_content_is_built_or_redacted_after_the_interaction_ended(analytics: Any) -> None:
    seen: list[str] = []

    def redact(text: str) -> str:
        seen.append(text)
        return text

    configure(emit_llm_calls=True, capture_content=True, redact=redact)
    i = start_interaction(user_id="u")
    i.end()
    seen.clear()
    assert i.record_call(**CALL, output_text="late") is False
    assert seen == []


def test_streamed_text_buffering_stops_at_the_masking_cap(analytics: Any) -> None:
    from rudderstack.ai._intercept import BaseStreamObserver

    configure(emit_llm_calls=True, capture_content=True)
    i = start_interaction(user_id="u")
    observer = BaseStreamObserver(i, False, "gpt-4o-mini", "openai")
    for _ in range(50):
        observer.add_text("z" * 1_000)
    assert sum(len(t) for t in observer.text_parts) == 32_000
    i.end()


def test_native_bytes_never_become_strings(analytics: Any) -> None:
    from pydantic import BaseModel

    class Result(BaseModel):
        payload: bytes
        label: str

    configure(emit_llm_calls=True, capture_content=True)
    parts = [
        {"type": "tool_call_response", "id": "t", "response": {"payload": b"PRIVATE", "keep": "ok"}},
        {"type": "tool_call_response", "id": "u", "response": Result(payload=b"PRIVATE", label="l")},
        {
            "type": "tool_call_response",
            "id": "v",
            "response": [bytearray(b"PRIVATE"), memoryview(b"PRIVATE"), "ok"],
        },
        {"type": "text", "content": "hi", "extra": b"PRIVATE"},
    ]
    with ai_interaction(user_id="u") as i:
        i.record_call(
            **CALL,
            input_messages=[{"role": "tool", "parts": parts}],
            output_tool_calls=[
                {"name": "f", "arguments": {"payload": b"PRIVATE", "n": 1}},
                {"name": "g", "arguments": b"PRIVATE"},
            ],
        )
    (p,) = llm_events(analytics)
    assert "PRIVATE" not in json.dumps(analytics.events)
    responses = [part.get("response") for part in p["input_messages"][0]["parts"]]
    assert responses[:3] == [{"keep": "ok"}, {"label": "l"}, ["ok"]]
    assert p["output_tool_calls"] == [{"name": "f", "arguments": {"n": 1}}, {"name": "g"}]


def cyclic() -> dict[str, Any]:
    d: dict[str, Any] = {"keep": "ok"}
    d["self"] = d
    return d


def deep(levels: int) -> Any:
    value: Any = "bottom"
    for _ in range(levels):
        value = {"n": value}
    return value


def test_a_self_referencing_value_never_escapes_record_call(analytics: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True)
    loop: list[Any] = ["x"]
    loop.append(loop)
    with ai_interaction(user_id="u") as i:
        assert i.record_call(
            **CALL,
            input_messages=[
                {"role": "tool", "parts": [{"type": "tool_call_response", "id": "t", "response": cyclic()}]},
                {"role": "tool", "parts": [{"type": "tool_call_response", "id": "u", "response": loop}]},
            ],
            output_text="fine",
            output_tool_calls=[{"name": "f", "arguments": cyclic()}],
        )
    (p,) = llm_events(analytics)
    assert p["input_messages"][0]["parts"][0]["response"] == {"keep": "ok"}
    assert p["input_messages"][1]["parts"][0]["response"] == ["x"]
    assert p["output_tool_calls"] == [{"name": "f", "arguments": {"keep": "ok"}}]
    assert p["output_text"] == "fine"


def depth_of(value: Any) -> int:
    if isinstance(value, dict):
        return 1 + max((depth_of(v) for v in value.values()), default=0)
    if isinstance(value, list):
        return 1 + max((depth_of(v) for v in value), default=0)
    return 0


def test_values_nested_deeper_than_64_levels_are_cut_off(analytics: Any) -> None:
    configure(emit_llm_calls=True, capture_content=True)
    with ai_interaction(user_id="u") as i:
        assert i.record_call(
            **CALL,
            input_messages=[
                {
                    "role": "tool",
                    "parts": [{"type": "tool_call_response", "id": "t", "response": deep(5_000)}],
                }
            ],
            output_tool_calls=[{"name": "f", "arguments": json.dumps(deep(200))}],
        )
    (p,) = llm_events(analytics)
    assert 0 < depth_of(p["input_messages"][0]["parts"][0]["response"]) <= 64
    assert 0 < depth_of(p["output_tool_calls"][0]["arguments"]) <= 64


def test_primitive_dict_keys_are_stringified_and_other_keys_are_dropped(analytics: Any) -> None:
    configure(emit_spans=True, emit_llm_calls=True, capture_content=True)
    with ai_interaction(user_id="u") as i:
        i.record_call(
            **CALL,
            input_messages=[
                {
                    "role": "tool",
                    "parts": [
                        {"type": "tool_call_response", "id": "a", "response": {"s": 1, 2: "two"}},
                        {"type": "tool_call_response", "id": "b", "response": {None: 1}},
                        {"type": "tool_call_response", "id": "c", "response": {(1, 2): 1}},
                        {
                            "type": "tool_call_response",
                            "id": "d",
                            "response": {"outer": {1.5: "x"}, "k": "v"},
                        },
                    ],
                }
            ],
        )
    (p,) = llm_events(analytics)
    responses = [part.get("response") for part in p["input_messages"][0]["parts"]]
    assert responses == [{"s": 1, "2": "two"}, {}, {}, {"outer": {"1.5": "x"}, "k": "v"}]


def test_a_failing_content_field_is_dropped_not_raised(analytics: Any, monkeypatch: Any) -> None:
    from rudderstack.ai import _call_content

    def boom(*_: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(_call_content, "strip_binary", boom)
    configure(emit_llm_calls=True, capture_content=True)
    with ai_interaction(user_id="u") as i:
        assert i.record_call(
            **CALL,
            input_messages=[text("user", "hi")],
            output_text="kept",
            output_tool_calls=[{"name": "f", "arguments": {"a": 1}}],
        )
    (p,) = llm_events(analytics)
    assert p["output_text"] == "kept"
    assert not {"input_messages", "output_tool_calls"} & p.keys()
