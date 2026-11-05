"""Regression coverage for the production audit's provider, status and model cases."""

import json
from pathlib import Path
from uuid import uuid4

import anthropic
import httpx
import pytest
from claude_agent_sdk import ClaudeAgentOptions

from rudderstack.ai import ai_interaction, configure
from rudderstack.ai.anthropic import wrap_anthropic
from rudderstack.ai.check import run
from rudderstack.ai.claude_agent_sdk import tracked_query
from test_claude_agent_sdk import ScriptedCLITransport, assistant, result_frame

CLOUDS = [
    ("CLAUDE_CODE_USE_BEDROCK", "aws.bedrock"),
    ("CLAUDE_CODE_USE_VERTEX", "gcp.vertex_ai"),
]


def interrupted_script():
    session = str(uuid4())
    return [
        {**assistant("m1", "claude-opus-5", [{"type": "text", "text": "Partial"}]), "session_id": session},
        result_frame(
            is_error=True,
            subtype="error_during_execution",
            session_id=session,
            total_cost_usd=0,
            usage={"input_tokens": 0, "output_tokens": 0},
            modelUsage={},
            stop_reason="interrupted",
        ),
    ]


@pytest.mark.parametrize(("flag", "provider"), CLOUDS)
@pytest.mark.parametrize("source", ["process", "query"])
@pytest.mark.parametrize("zeroed", [True, False])
async def test_interrupted_short_model_uses_query_environment(
    analytics, monkeypatch, flag, provider, source, zeroed
):
    for key, _ in CLOUDS:
        monkeypatch.delenv(key, raising=False)
    if source == "process":
        monkeypatch.setenv(flag, "1")
        options = None
    else:
        # The query's environment must take precedence over a conflicting process setting.
        other = next(key for key, _ in CLOUDS if key != flag)
        monkeypatch.setenv(other, "1")
        options = ClaudeAgentOptions(env={flag: "1"})
    script = interrupted_script()
    if not zeroed:
        script = script[:1]
    with ai_interaction(user_id="u"):
        async for _ in tracked_query(prompt="q", options=options, transport=ScriptedCLITransport(script)):
            pass
    props = analytics.one("ai_response_received")["properties"]
    assert props["primary_model"] == "claude-opus-5"
    assert props["primary_provider"] == provider
    if not zeroed:
        assert props["usage_breakdown"][0]["provider"] == provider


@pytest.mark.parametrize(("label", "provider"), [("bedrock", "aws.bedrock"), ("vertex", "gcp.vertex_ai")])
async def test_interrupted_turn_prefers_provider_already_seen_in_run(analytics, monkeypatch, label, provider):
    for key, _ in CLOUDS:
        monkeypatch.delenv(key, raising=False)
    script = interrupted_script()
    usage = {"inputTokens": 10, "outputTokens": 5, "costUSD": 0.02, "provider": label}
    first = result_frame(
        session_id=script[-1]["session_id"], modelUsage={"claude-opus-5": usage}, total_cost_usd=0.02
    )
    with ai_interaction(user_id="u"):
        async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport([first, *script])):
            pass
    assert analytics.one("ai_response_received")["properties"]["primary_provider"] == provider


@pytest.mark.parametrize("adapter", ["agent", "anthropic"])
@pytest.mark.parametrize(
    ("kind", "status"), [("timeout", "timeout"), ("rate_limit", "error"), ("api_error", "error")]
)
@pytest.mark.parametrize("marker", ["note", "end"])
async def test_app_error_preserves_provider_failure(analytics, monkeypatch, adapter, kind, status, marker):
    request = httpx.Request("POST", "https://example.test/messages")
    if kind == "timeout":
        error = anthropic.APITimeoutError(request=request)
    else:
        response = httpx.Response(429 if kind == "rate_limit" else 500, request=request)
        cls = anthropic.RateLimitError if kind == "rate_limit" else anthropic.InternalServerError
        error = cls("failure", response=response, body=None)
    with ai_interaction(user_id="u") as interaction:
        if adapter == "agent":
            transport = ScriptedCLITransport([])

            async def fail_connect():
                raise error

            # Older SDK readers stringify transport read failures, losing their provider type.
            # Connection failures reach the adapter unchanged on every supported SDK version.
            monkeypatch.setattr(transport, "connect", fail_connect)
            with pytest.raises(type(error)) as raised:
                async for _ in tracked_query(prompt="q", transport=transport):
                    pass
        else:
            raw = anthropic.Anthropic(api_key="test", max_retries=0)

            def fail(**kwargs):
                raise error

            raw.messages.create = fail
            client = wrap_anthropic(raw)
            with pytest.raises(type(error)) as raised:
                client.messages.create(model="claude-opus-5", max_tokens=1, messages=[])
            raw.close()
        assert raised.value is error
        if marker == "note":
            interaction.note_outcome("error", "app_error")
        else:
            interaction.end(status="error", error_type="app_error")
    props = analytics.one("ai_response_received")["properties"]
    assert (props["response_status"], props["error_type"]) == (status, kind)


@pytest.mark.parametrize("marker", ["note", "end"])
@pytest.mark.parametrize("later_success", [False, True])
def test_app_error_without_unresolved_provider_failure(analytics, marker, later_success):
    with ai_interaction(user_id="u") as interaction:
        if later_success:
            interaction.record_call(provider="anthropic", model="claude-opus-5", error_type="timeout")
            interaction.note_outcome("timeout", "timeout")
            interaction.record_call(provider="anthropic", model="claude-opus-5")
        if marker == "note":
            interaction.note_outcome("error", "app_error")
        else:
            interaction.end(status="error", error_type="app_error")
    props = analytics.one("ai_response_received")["properties"]
    assert (props["response_status"], props["error_type"]) == ("error", "app_error")


@pytest.mark.parametrize(
    ("status", "kind"), [("error", "specific_app_error"), ("success", None), ("paused", None)]
)
@pytest.mark.parametrize("marker", ["note", "end"])
def test_specific_app_outcome_still_overrides_provider_failure(analytics, status, kind, marker):
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="anthropic", model="claude-opus-5", error_type="timeout")
        interaction.note_outcome("timeout", "timeout")
        if marker == "note":
            interaction.note_outcome(status, kind)
        else:
            interaction.end(status=status, error_type=kind)
    props = analytics.one("ai_response_received")["properties"]
    assert props["response_status"] == status
    assert props.get("error_type") == kind


MODEL_IDS = [
    ("anthropic.claude-haiku-4-5-20251001-v1:0", "claude-haiku-4-5"),
    ("us.anthropic.claude-opus-5", "claude-opus-5"),
    ("eu.anthropic.claude-opus-5-v2:1", "claude-opus-5"),
    ("apac.anthropic.claude-sonnet-5-5", "claude-sonnet-5-5"),
    ("global.anthropic.claude-sonnet-5", "claude-sonnet-5"),
    ("claude-haiku-4-5@20251001", "claude-haiku-4-5"),
    ("projects/p/locations/l/publishers/anthropic/models/claude-haiku-4-5@20251001", "claude-haiku-4-5"),
    ("claude-sonnet-4-5-20250929", "claude-sonnet-4-5"),
    ("gpt-4.1-2025-04-14", "gpt-4.1-2025-04-14"),
    ("gemini-2.5-pro-preview-05-06", "gemini-2.5-pro-preview-05-06"),
]


@pytest.mark.parametrize(("deployed", "canonical"), MODEL_IDS)
def test_every_call_and_primary_override_emits_canonical_model(analytics, deployed, canonical):
    configure(emit_llm_calls=True)
    with ai_interaction(user_id="u") as interaction:
        interaction.record_call(provider="anthropic", model=deployed, cost_usd=0.02)
        interaction.set_primary_model(deployed, "anthropic")
    props = analytics.one("ai_response_received")["properties"]
    assert props["primary_model"] == canonical
    assert props["usage_breakdown"][0]["model"] == canonical
    assert props["total_cost_usd"] == 0.02
    assert analytics.one("ai_llm_response_received")["properties"]["model"] == canonical


@pytest.mark.parametrize(("deployed", "canonical"), MODEL_IDS[:8])
async def test_agent_model_ids_are_canonical(analytics, deployed, canonical):
    configure(emit_llm_calls=True)
    script = [
        assistant("a1", deployed, [{"type": "text", "text": "Done"}]),
        result_frame(
            session_id=str(uuid4()),
            modelUsage={deployed: {"inputTokens": 10, "outputTokens": 5, "costUSD": 0.02}},
            total_cost_usd=0.02,
        ),
    ]
    async for _ in tracked_query(prompt="q", transport=ScriptedCLITransport(script)):
        pass
    props = analytics.one("ai_response_received")["properties"]
    assert props["primary_model"] == canonical
    assert props["usage_breakdown"][0]["model"] == canonical
    assert analytics.one("ai_llm_response_received")["properties"]["model"] == canonical


def test_anthropic_bedrock_deployment_is_canonical_and_priced(analytics, prices):
    from test_anthropic import MESSAGE

    deployed = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    raw = anthropic.AnthropicBedrock(aws_access_key="test", aws_secret_key="test", aws_region="us-east-1")
    message = anthropic.types.Message.model_validate({**MESSAGE, "model": deployed})
    raw.messages.create = lambda **kwargs: message
    configure(emit_llm_calls=True)
    client = wrap_anthropic(raw, provider="aws.bedrock")
    with ai_interaction(user_id="u"):
        assert client.messages.create(model=deployed, max_tokens=1, messages=[]) is message
    raw.close()
    props = analytics.one("ai_response_received")["properties"]
    assert props["primary_model"] == "claude-haiku-4-5"
    assert props["primary_provider"] == "aws.bedrock"
    assert props["usage_breakdown"][0]["model"] == "claude-haiku-4-5"
    assert props["total_cost_usd"] > 0
    assert analytics.one("ai_llm_response_received")["properties"]["model"] == "claude-haiku-4-5"


def test_client_incomplete_passes_packaged_migration_checker(tmp_path):
    import io

    capture = json.loads(
        (Path(__file__).parents[1] / "spec/fixtures/migration-check/pass.jsonl").read_text().splitlines()[0]
    )
    capture["event"] = "ai_response_received"
    capture["properties"] = {
        "source": "client",
        "conversation_id": "c1",
        "interaction_id": "i1",
        "response_status": "incomplete",
    }
    path = tmp_path / "client.jsonl"
    path.write_text(json.dumps(capture) + "\n")
    out, err = io.StringIO(), io.StringIO()
    assert run([str(path)], out, err) == 0, out.getvalue() + err.getvalue()
