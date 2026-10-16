"""Identity from the RudderStack JavaScript SDK (v3) cookies: decoding, reading requests, precedence."""

from __future__ import annotations

import base64
import json
import pathlib
from typing import Any
from urllib.parse import quote

import pytest

import rudderstack.ai
from rudderstack.ai import ai_context, ai_interaction, ai_task, configure, start_interaction, track_action
from rudderstack.ai._cookies import (
    cookie_header,
    decode_uri_component,
    decrypt_value,
    parse_cookie_header,
    read_identity,
)
from rudderstack.ai._core import resolve_interaction_for_call

FIXTURE = pathlib.Path(__file__).resolve().parents[1] / "spec" / "fixtures" / "cookies-v3.json"

ANON = "b7a1f0e2-5c3d-4e8f-9a6b-1c2d3e4f5a6b"
SESSION = {"id": 1728000000123, "expiresAt": 4102444800000, "timeout": 1800000, "autoTrack": True}


def encrypt(value: Any) -> str:
    """What the JavaScript SDK stores: ``RS_ENC_v3_`` + base64 of the JSON value."""
    text = json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    return "RS_ENC_v3_" + base64.b64encode(text.encode()).decode()


def cookie(name: str, value: Any) -> str:
    """One ``name=value`` pair as the browser sends it (``encodeURIComponent``)."""
    return f"{name}={quote(encrypt(value), safe="-_.!~*'()")}"


BROWSER = "; ".join(
    [
        "_ga=GA1.1.123",
        cookie("rl_anonymous_id", ANON),
        cookie("rl_session", SESSION),
        cookie("rl_user_id", "browser_user"),
        "theme=dark",
    ]
)


# --------------------------------------------------------------------------- decoding


def test_decrypts_v3_values():
    assert decrypt_value(encrypt(ANON)) == ANON
    assert decrypt_value(encrypt(SESSION)) == SESSION
    assert decrypt_value(encrypt("é ✓")) == "é ✓"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('"plain"', "plain"),  # unencrypted: parsed as JSON, as the npm package does
        ("1728000000123", 1728000000123),
        ("not-json", None),
        ("RS_ENC_v3_", None),
        ("RS_ENC_v3_!!!!", None),
        ("RS_ENC_v3_" + base64.b64encode(b"\xff\xfe").decode(), None),
        ("RudderEncrypt:U2FsdGVkX1+abc", None),  # legacy v1.1 (AES): not supported
        ("NaN", None),
        ("", None),
        (None, None),
    ],
)
def test_decrypt_edge_cases(raw, expected):
    assert decrypt_value(raw) == expected


def test_decodes_like_nodes_buffer():
    # Missing padding, URL-safe alphabet and stray characters, as Buffer.from(value, "base64") reads them.
    assert decrypt_value("RS_ENC_v3_" + base64.b64encode(b'"abc"').decode().rstrip("=")) == "abc"
    assert decrypt_value("RS_ENC_v3_" + base64.urlsafe_b64encode(b'"??>"').decode()) == "??>"
    assert decrypt_value("RS_ENC_v3_IkF\nCQyI=") == "ABC"


# spec/fixtures/cookies-v3.json is generated with @rudderstack/analytics-js-cookies and shared byte for byte.
COOKIE_FIXTURE = json.loads(FIXTURE.read_text())


@pytest.mark.parametrize("case", COOKIE_FIXTURE["values"], ids=[c["name"] for c in COOKIE_FIXTURE["values"]])
def test_shared_fixture_values(case):
    decoded = decode_uri_component(case["raw"])
    assert decrypt_value(decoded) == case["decoded"]


@pytest.mark.parametrize(
    "case", COOKIE_FIXTURE["identities"], ids=[c["name"] for c in COOKIE_FIXTURE["identities"]]
)
def test_shared_fixture_identities(case):
    identity = read_identity(case["cookies"])
    found = {k: v for k, v in vars(identity).items() if v is not None} if identity else {}
    assert found == case["expected"]
    assert all(type(found[k]) is type(v) for k, v in case["expected"].items())  # 1760342400123, not a float


def test_parses_cookie_headers():
    assert parse_cookie_header(' a=1;b = "2" ; c=x=y; flag; a=3; =x') == {"a": "3", "b": '"2"', "c": "x=y"}
    assert parse_cookie_header("") == {}


# --------------------------------------------------------------------------- reading requests


def test_reads_the_cookie_header_of_common_request_shapes():
    # Django's request: tests/test_middleware.py, which configures Django.
    from starlette.requests import Request
    from werkzeug.test import EnvironBuilder
    from werkzeug.wrappers import Request as WerkzeugRequest

    scope = {"type": "http", "headers": [(b"cookie", b"a=1"), (b"x", b"y"), (b"Cookie", b"b=2")]}
    assert cookie_header(scope) == "a=1; b=2"
    assert cookie_header(Request(scope)) == "a=1; b=2"
    assert cookie_header({"HTTP_COOKIE": "a=1"}) == "a=1"  # WSGI environ
    assert cookie_header({"Cookie": "a=1"}) == "a=1"
    assert cookie_header({"COOKIE": "a=1"}) == "a=1"
    environ = EnvironBuilder(headers={"Cookie": "a=1"}).get_environ()
    assert cookie_header(WerkzeugRequest(environ)) == "a=1"
    assert cookie_header({"type": "http", "headers": []}) is None
    assert cookie_header(object()) is None


def test_reads_identity_from_a_header_or_a_map():
    identity = read_identity(BROWSER)
    assert identity is not None
    assert (identity.anonymous_id, identity.user_id, identity.session_id) == (
        ANON,
        "browser_user",
        1728000000123,
    )
    as_map = read_identity({"rl_anonymous_id": encrypt(ANON), "rl_session": encrypt(SESSION)})
    assert as_map is not None
    assert (as_map.anonymous_id, as_map.user_id, as_map.session_id) == (ANON, None, 1728000000123)
    assert read_identity("theme=dark") is None
    assert read_identity({"rl_anonymous_id": 42}) is None


def test_skips_unreadable_cookies():
    identity = read_identity(f"rl_anonymous_id=garbage; rl_session=%E0%A4; {cookie('rl_user_id', 'u1')}")
    assert identity is not None
    assert (identity.anonymous_id, identity.session_id, identity.user_id) == (None, None, "u1")
    # A session without a usable id gives no sessionId (the JavaScript SDK sends `id || undefined`).
    for session in ({"id": 0}, {"id": True}, {"id": "1"}, {"id": 1.5}, {"id": 2**53}, {"expiresAt": 1}, [1]):
        assert read_identity(cookie("rl_session", session)) is None


# --------------------------------------------------------------------------- events


def ids(event: dict[str, Any]) -> tuple[Any, Any, Any]:
    return event.get("userId"), event.get("anonymousId"), event["context"].get("sessionId")


def test_cookies_give_anonymous_id_session_id_and_fallback_user_id(analytics):
    configure(emit_llm_calls=True)
    try:
        with ai_interaction(cookies=BROWSER) as turn:
            turn.record_call(provider="openai", model="gpt-4o-mini", input_tokens=3, output_tokens=2)
    finally:
        configure(emit_llm_calls=False)
    assert analytics.names() == ["ai_user_prompt_created", "ai_llm_response_received", "ai_response_received"]
    for event in analytics.events:
        assert ids(event) == ("browser_user", ANON, 1728000000123)
        assert event["context"]["wrapperLibrary"]["name"] == "rudderstack-ai"
    assert turn.session_id == 1728000000123


def test_request_option(analytics):
    with ai_interaction(request={"type": "http", "headers": [(b"cookie", BROWSER.encode())]}):
        pass
    assert {ids(e) for e in analytics.events} == {("browser_user", ANON, 1728000000123)}


def test_context_request_applies_to_interactions_and_actions(analytics):
    with ai_context(request={"HTTP_COOKIE": BROWSER}, conversation_id="c1"):
        with ai_interaction() as turn:
            pass
        track_action("feedback_given", interaction_id=turn.id)
    assert analytics.names() == ["ai_user_prompt_created", "ai_response_received", "ai_user_action"]
    assert {ids(e) for e in analytics.events} == {("browser_user", ANON, 1728000000123)}


def test_explicit_values_win(analytics):
    with ai_context(cookies=BROWSER, user_id="ctx_user"):
        with ai_interaction(anonymous_id="explicit_anon", context={"sessionId": 7, "locale": "fr"}):
            pass
        with ai_interaction(user_id="explicit_user"):
            pass
    first, second = analytics.named("ai_response_received")
    assert ids(first) == ("ctx_user", "explicit_anon", 7)
    assert first["context"]["locale"] == "fr"
    assert ids(second) == ("explicit_user", ANON, 1728000000123)


def test_user_id_cookie_is_only_a_fallback(analytics):
    with ai_interaction(cookies=BROWSER, user_id="signed_in"):
        pass
    assert {ids(e) for e in analytics.events} == {("signed_in", ANON, 1728000000123)}


def test_an_explicit_anonymous_visitor_never_gets_a_cookie_user_id(analytics):
    """A stale rl_user_id (no reset() after logout) must not put a logged-out visitor on the last user."""
    with ai_interaction(cookies=BROWSER, anonymous_id="server_anon"):
        pass
    with ai_context(anonymous_id="ctx_anon", cookies=BROWSER, conversation_id="c"):
        track_action("shared", interaction_id="i")
    assert {ids(e) for e in analytics.events} == {
        (None, "server_anon", 1728000000123),
        (None, "ctx_anon", 1728000000123),
    }


@pytest.mark.parametrize(
    ("session", "expected"),
    [
        ({"id": 1728000000123, "expiresAt": 1728001800123}, None),
        ({"id": 1728000000123, "expiresAt": 4102444800000}, 1728000000123),
        ({"id": 1728000000123}, 1728000000123),
    ],
    ids=["expired", "live", "no-expiry"],
)
def test_an_expired_session_gives_no_session_id(session, expected):
    identity = read_identity(cookie("rl_session", session))
    assert (identity.session_id if identity else None) == expected


def test_a_context_keeps_only_the_rudderstack_cookies():
    header = BROWSER + "; auth_token=s3cr3t; theme=dark"
    with ai_context(cookies=header) as ctx:
        assert set(ctx.cookies) == {"rl_anonymous_id", "rl_user_id", "rl_session"}


def test_interaction_cookies_replace_the_contexts(analytics):
    other = cookie("rl_anonymous_id", "other_anon")
    with ai_context(cookies=BROWSER), ai_interaction(cookies=other):
        pass
    assert {ids(e) for e in analytics.events} == {(None, "other_anon", None)}


def test_opt_out_globally(analytics):
    configure(identity_from_cookies=False)
    with ai_context(cookies=BROWSER):
        with ai_interaction():
            pass
        track_action("feedback_given", interaction_id="i1", conversation_id="c1")
    assert {ids(e) for e in analytics.events} == {(None, "ai_system", None)}


def test_opt_out_per_interaction_overrides_the_global_setting(analytics):
    with ai_interaction(cookies=BROWSER, identity_from_cookies=False):
        pass
    configure(identity_from_cookies=False)
    start_interaction(cookies=BROWSER, identity_from_cookies=True, emit_prompt=False).end()
    off, on = analytics.named("ai_response_received")
    assert ids(off) == (None, "ai_system", None)
    assert ids(on) == ("browser_user", ANON, 1728000000123)


async def test_ai_task_never_reads_cookies(analytics):
    with ai_context(cookies=BROWSER, user_id="ctx_user"), ai_interaction():
        async with ai_task("summarize"):
            pass
    task = analytics.named("ai_response_received")[0]
    assert task["properties"]["trigger"] == "system"
    assert ids(task) == (None, "ai_system", None)


def test_malformed_cookies_are_ignored(analytics):
    with ai_interaction(cookies="rl_anonymous_id=RS_ENC_v3_%%%; rl_session=RS_ENC_v3_e30=; rl_user_id"):
        pass
    assert {ids(e) for e in analytics.events} == {(None, "ai_system", None)}


def test_unreadable_request_is_ignored(analytics):
    class Broken:
        @property
        def headers(self) -> Any:
            raise RuntimeError("boom")

    with ai_interaction(request=Broken()):
        pass
    assert {ids(e) for e in analytics.events} == {(None, "ai_system", None)}


def test_a_call_outside_an_interaction_is_user_triggered_with_cookie_identity(analytics):
    with ai_context(cookies=BROWSER):
        interaction, ephemeral = resolve_interaction_for_call()
    assert ephemeral and interaction.trigger == "user" and interaction.anonymous_id == ANON
    interaction, _ = resolve_interaction_for_call()
    assert interaction.trigger == "system"


def test_events_validate_against_the_schema(analytics):
    with ai_interaction(cookies=BROWSER, conversation_id="c1") as turn:
        turn.record_call(provider="openai", model="gpt-4o-mini", input_tokens=1, output_tokens=1)
    assert analytics.events and not analytics.invalid()
    assert rudderstack.ai.SPEC_VERSION == "0.3.0"
