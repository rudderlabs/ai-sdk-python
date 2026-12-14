"""The migration check (python -m rudderstack.ai.check) and the recording client."""

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

import rudderstack.ai as ai
from rudderstack.ai.check import run
from rudderstack.ai.check._schema import CLIENT_FILE, SPEC_FILE, bundled
from rudderstack.ai.testing import Recorder

ROOT = Path(__file__).parents[1]
FIXTURES = ROOT / "spec" / "fixtures"
CASES = json.loads((FIXTURES / "migration-check-v0.1.json").read_text(encoding="utf-8"))["cases"]


def run_cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = run(list(argv), out, err)
    return code, out.getvalue(), err.getvalue()


def fixture_argv(case: dict) -> list[str]:
    paths = [str(FIXTURES / "migration-check" / f"{c}.jsonl") for c in case["captures"]]
    return (["what-changes"] if case["command"] == "what-changes" else []) + paths + case["args"]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_shared_fixture(case):
    code, out, err = run_cli(*fixture_argv(case))
    assert code == case["exit_code"], err
    if case["stdout"] is not None:
        assert out == case["stdout"]


@pytest.mark.parametrize("version", ["0_3_0", "0_4_0"])
def test_accepts_spec_version_captures(version):
    code, out, err = run_cli(str(FIXTURES / "migration-check" / f"spec_version_{version}.jsonl"))
    assert code == 0, err or out
    assert "context.wrapperLibrary.specVersion is" not in out
    assert "RESULT: PASS" in out


def test_the_fixtures_cover_every_flag():
    used = {a.split("=")[0] for c in CASES for a in c["args"] if a.startswith("--")}
    flags = {
        "--capture-content",
        "--expect-legacy",
        "--absent",
        "--no-ai-events",
        "--feature",
        "--surface",
        "--user-id",
        "--expect-session",
        "--expect-joins",
        "--client-opt-out",
        "--client-surface",
        "--feedback-endpoint",
        "--failed-interaction",
        "--mcp-server",
        "--mcp-intent",
    }
    assert flags <= used


def test_bundled_schemas_are_the_spec():
    assert Path(bundled(SPEC_FILE)).read_bytes() == (ROOT / "spec" / SPEC_FILE).read_bytes()
    assert Path(bundled(CLIENT_FILE)).read_bytes() == (ROOT / "spec" / CLIENT_FILE).read_bytes()
    assert json.loads(Path(bundled(SPEC_FILE)).read_text())["$id"].endswith(ai.SPEC_VERSION)


@pytest.mark.parametrize(("count", "keyword"), [(0, "minItems"), (1, None), (100, None), (101, "maxItems")])
def test_elicitation_requested_fields_array_bounds(tmp_path, count, keyword):
    fixture = FIXTURES / "migration-check" / "mcp_requested_fields.jsonl"
    tool_call, elicitation = fixture.read_text(encoding="utf-8").splitlines()
    event = json.loads(elicitation)
    event["properties"]["requested_fields"] = [f"field{index}" for index in range(count)]
    capture = tmp_path / "events.jsonl"
    capture.write_text(f"{tool_call}\n{json.dumps(event)}\n", encoding="utf-8")

    code, out, err = run_cli(str(capture), "--capture-content")
    assert code == (0 if keyword is None else 1), err or out
    if keyword is not None:
        assert [line for line in out.splitlines() if line.startswith("FAIL:")] == [
            f"FAIL: #1 mcp_elicitation_completed (spec): properties.requested_fields: fails {keyword}"
        ]


def test_schema_overrides(tmp_path):
    capture = str(FIXTURES / "migration-check" / "pass.jsonl")
    spec, client = str(ROOT / "spec" / SPEC_FILE), str(ROOT / "spec" / CLIENT_FILE)
    code, out, _ = run_cli(
        capture, "--spec", spec, "--client-schema", client, "--expect-legacy", "chatTurnCompleted"
    )
    assert code == 0, out
    broken = tmp_path / "broken.json"
    broken.write_text("[]")
    code, out, err = run_cli(capture, "--spec", str(broken))
    assert (code, out) == (2, "")
    assert err == f"error: {broken}: cannot read schema\n"
    no_dialect = tmp_path / "no-dialect.json"
    no_dialect.write_text('{"$id": "https://example.com/client", "$defs": {}}')
    empty_capture = str(FIXTURES / "migration-check" / "empty.jsonl")
    assert run_cli(empty_capture, "--no-ai-events", "--client-schema", str(no_dialect))[0] == 0
    no_defs = tmp_path / "no-defs.json"
    no_defs.write_text('{"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": "x"}')
    empty = str(FIXTURES / "migration-check" / "empty.jsonl")
    assert run_cli(empty, "--no-ai-events", "--client-schema", str(no_defs)) == (
        2,
        "",
        f"error: {no_defs}: cannot read schema\n",
    )
    code, _, err = run_cli(capture, "--client-schema", str(tmp_path / "missing.json"))
    assert code == 2
    assert "cannot read schema" in err


def test_client_schema_override_recognizes_new_event(tmp_path):
    schema = json.loads(Path(bundled(CLIENT_FILE)).read_text())
    schema["$defs"]["ai_custom_action"] = {"type": "object", "required": ["custom_field"]}
    override = tmp_path / "client.json"
    override.write_text(json.dumps(schema))
    capture = tmp_path / "events.jsonl"
    capture.write_text(
        json.dumps(
            {"type": "track", "event": "ai_custom_action", "userId": "u", "properties": {"source": "client"}}
        )
    )
    code, out, _ = run_cli(str(capture), "--client-schema", str(override))
    assert code == 1
    assert "missing required 'custom_field'" in out
    assert "legacy or other events (no wrapperLibrary): {}" in out


@pytest.mark.parametrize(
    ("event", "field"),
    [
        ("ai_conversation_pinned", "title"),
        ("ai_conversation_pinned", "name"),
        ("ai_conversation_shared", "title"),
        ("ai_conversation_shared", "name"),
        ("ai_conversation_shared", "share_link"),
    ],
)
def test_conversation_prohibited_fields(tmp_path, event, field):
    capture = tmp_path / "events.jsonl"
    capture.write_text(
        json.dumps(
            {
                "type": "track",
                "event": event,
                "userId": "u",
                "properties": {"source": "client", "conversation_id": "c", field: "secret"},
            }
        )
    )
    code, out, _ = run_cli(str(capture))
    assert code == 1
    assert "matches a schema it must not" in out


def test_help_and_usage_errors():
    code, out, _ = run_cli("--help")
    assert code == 0
    assert out.startswith("usage: python -m rudderstack.ai.check <events.jsonl> [flags]")
    code, out, err = run_cli("x.jsonl", "--expect-everything")
    assert (code, out) == (2, "")
    assert err.startswith("error: ") and "usage:" in err


def test_module_entry_point():
    capture = str(FIXTURES / "migration-check" / "empty.jsonl")
    done = subprocess.run(
        [sys.executable, "-m", "rudderstack.ai.check", capture, "--no-ai-events"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (done.returncode, done.stdout.splitlines()[-1]) == (0, "RESULT: PASS")


def test_check_imports_nothing_into_the_package():
    done = subprocess.run(
        [sys.executable, "-c", "import sys, rudderstack.ai; print('jsonschema' in sys.modules)"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == "False"


def test_recorder_capture_of_the_sdk_passes_the_check(tmp_path):
    path = tmp_path / "events.jsonl"
    ai.configure(analytics=Recorder(str(path)))
    try:
        with ai.ai_interaction(
            user_id="u1", feature="support_bot", surface="web", conversation_id="c1"
        ) as turn:
            turn.record_call(provider="openai", model="gpt-4o", input_tokens=10, output_tokens=5)
        ai.track_action(
            "copied_response", interaction_id=turn.interaction_id, user_id="u1", conversation_id="c1"
        )
        ai.flush()
    finally:
        ai.configure(analytics=None)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [m["type"] for m in lines] == ["track"] * len(lines)
    assert {m["event"] for m in lines} >= {"ai_user_prompt_created", "ai_response_received", "ai_user_action"}
    code, out, _ = run_cli(str(path), "--feature", "support_bot", "--surface", "web", "--user-id", "u1")
    assert code == 0, out


def test_recorder_creates_the_capture_and_never_truncates_it(tmp_path):
    path = tmp_path / "events.jsonl"
    Recorder(str(path))
    assert path.read_text() == ""  # a run that sends nothing still leaves a capture
    path.write_text('{"type": "track"}\n')
    Recorder(str(path))
    assert path.read_text() == '{"type": "track"}\n'


def test_recorder_stands_in_for_the_apps_client(tmp_path):
    path = tmp_path / "events.jsonl"
    rec = Recorder(str(path))
    assert rec.track("u1", "chatTurnCompleted", {"cost": 0.01}, None) == (
        True,
        {"type": "track", "user_id": "u1", "event": "chatTurnCompleted", "properties": {"cost": 0.01}},
    )
    rec.identify(user_id="u1", traits={"plan": "pro"})
    rec.page("u1", "docs", "Home")
    rec.screen(user_id="u1", name="Chat")
    rec.group("u1", "g1")
    rec.alias("a1", "u1")
    rec.flush()
    rec.join()
    rec.shutdown()
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert lines[0] == {
        "type": "track",
        "user_id": "u1",
        "event": "chatTurnCompleted",
        "properties": {"cost": 0.01},
    }
    assert [m["type"] for m in lines] == ["track", "identify", "page", "screen", "group", "alias"]
    assert lines[5] == {"type": "alias", "previous_id": "a1", "user_id": "u1"}
    with pytest.raises(TypeError):
        rec.alias(*range(7))


BLOCK_JSONSCHEMA = """
import importlib.abc, runpy, sys

class _NoCheckExtra(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("jsonschema", "referencing"):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None

sys.meta_path.insert(0, _NoCheckExtra())
sys.argv = ["rudderstack.ai.check", sys.argv[1]]
runpy.run_module("rudderstack.ai.check", run_name="__main__")
"""


def test_without_the_check_extra_the_command_names_it():
    capture = str(FIXTURES / "migration-check" / "pass.jsonl")
    done = subprocess.run(
        [sys.executable, "-c", BLOCK_JSONSCHEMA, capture], capture_output=True, text=True, check=False
    )
    assert (done.returncode, done.stdout) == (2, "")
    assert (
        done.stderr
        == "error: rudderstack.ai.check needs the `check` extra: pip install 'rudderstack-ai[check]'\n"
    )


@pytest.mark.parametrize(
    "definition",
    [
        {"pattern": "["},
        {"minItems": -1},
        {"maxItems": -1},
        {"minItems": 1.5},
        {"maxItems": 1.5},
    ],
)
def test_invalid_schema_override_exits_2(tmp_path, definition):
    bad = tmp_path / "bad-schema.json"
    bad.write_text(json.dumps({"$id": "https://example.com/c", "$defs": {"ai_user_action": definition}}))
    empty = str(FIXTURES / "migration-check" / "empty.jsonl")
    assert run_cli(empty, "--no-ai-events", "--client-schema", str(bad)) == (
        2,
        "",
        f"error: {bad}: cannot read schema\n",
    )


def test_additional_properties_skip_pattern_properties(tmp_path):
    schema = tmp_path / "pattern.json"
    schema.write_text(
        json.dumps(
            {
                "$id": "https://example.com/p",
                "$defs": {
                    "ai_user_action": {
                        "properties": {"source": {}, "a": {}},
                        "patternProperties": {"^x": {"type": "integer"}},
                        "additionalProperties": False,
                    }
                },
            }
        )
    )
    capture = tmp_path / "c.jsonl"
    capture.write_text(
        json.dumps({"event": "ai_user_action", "properties": {"source": "client", "xa": "s", "yb": 1}}) + "\n"
    )
    _, out, _ = run_cli(str(capture), "--client-schema", str(schema))
    fails = [line for line in out.splitlines() if "(client schema)" in line]
    assert fails == [
        "FAIL: #0 ai_user_action (client schema): properties.xa: not of type integer",
        "FAIL: #0 ai_user_action (client schema): properties: unexpected 'yb'",
    ]


@pytest.mark.parametrize(
    ("flag", "defs"),
    [("--spec", {}), ("--client-schema", {"ai_user_action": {"$ref": "#/$defs/missing"}})],
    ids=["missing definition", "dangling ref"],
)
def test_unresolvable_schema_override_exits_2(tmp_path, flag, defs):
    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps({"$id": "https://example.com/s", "$defs": defs}))
    capture = str(FIXTURES / "migration-check" / "pass.jsonl")
    assert run_cli(capture, flag, str(schema)) == (2, "", f"error: {schema}: cannot read schema\n")


@pytest.mark.parametrize("dialect", ["http://json-schema.org/draft-07/schema#", "foo"])
def test_schema_override_in_another_dialect_exits_2(tmp_path, dialect):
    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps({"$schema": dialect, "$id": "https://example.com/s", "$defs": {}}))
    empty = str(FIXTURES / "migration-check" / "empty.jsonl")
    assert run_cli(empty, "--no-ai-events", "--client-schema", str(schema)) == (
        2,
        "",
        f"error: {schema}: cannot read schema\n",
    )


def test_recorder_type_follows_the_method(tmp_path):
    path = tmp_path / "events.jsonl"
    Recorder(str(path)).track(type="page", event="chatTurnCompleted", user_id="u1")
    assert json.loads(path.read_text()) == {"type": "track", "event": "chatTurnCompleted", "user_id": "u1"}


@pytest.mark.parametrize("existing", ['{"event":"first"}', '{"event":"first"}\n', ""])
def test_recorder_starts_a_new_line_after_an_existing_capture(tmp_path, existing):
    path = tmp_path / "events.jsonl"
    path.write_text(existing)
    Recorder(str(path)).track(event="second", user_id="u1")
    lines = path.read_text().splitlines()
    assert [json.loads(line)["event"] for line in lines if line] == (["first"] if existing else []) + [
        "second"
    ]


def test_recorder_stringifies_identities_like_the_client(tmp_path):
    path = tmp_path / "events.jsonl"
    Recorder(str(path)).track(user_id=42, anonymous_id=7, event="chatTurnCompleted")
    assert json.loads(path.read_text()) == {
        "type": "track",
        "user_id": "42",
        "anonymous_id": "7",
        "event": "chatTurnCompleted",
    }


def test_documents_every_standard_user_action():
    schema = json.loads((ROOT / "spec" / SPEC_FILE).read_text())
    docs = (ROOT / "docs/events.md").read_text()
    for action in schema["$defs"]["ai_user_action"]["properties"]["action_type"]["enum"]:
        assert f"`{action}`" in docs


def test_review_client_tool_missing_name_is_ai(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text(
        json.dumps(
            {
                "type": "track",
                "event": "run_query",
                "userId": "u1",
                "properties": {
                    "source": "client",
                    "conversation_id": "c1",
                    "interaction_id": "i1",
                    "tool_status": "success",
                },
            }
        )
    )
    code, out, _ = run_cli(str(path), "--expect-legacy", "run_query", "--no-ai-events")
    assert code == 1
    assert "tool_name" in out
    assert "AI events" in out


def test_schema_helper_names_are_not_client_events(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text(
        json.dumps({"type": "track", "event": "common", "userId": "u1", "properties": {"source": "client"}})
    )
    code, out, _ = run_cli(str(path), "--expect-legacy", "common", "--no-ai-events")
    assert code == 0, out


def test_client_tool_named_like_a_helper_uses_declared_tool_event(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text(
        json.dumps(
            {
                "type": "track",
                "event": "common",
                "userId": "u1",
                "properties": {
                    "source": "client",
                    "conversation_id": "c1",
                    "interaction_id": "i1",
                    "tool_name": "t",
                    "tool_status": "success",
                    "arguments": {"q": 1},
                },
            }
        )
    )
    code, out, _ = run_cli(str(path))
    assert code == 1
    assert "(client schema)" in out


def test_review_client_tools_keep_legacy_diff_row():
    from rudderstack.ai.check._what_changes import what_changes

    events = [
        json.loads(line)
        for line in (FIXTURES / "migration-check" / "client_tool_legacy_valid_migration.jsonl")
        .read_text()
        .splitlines()
    ]
    out = io.StringIO()
    what_changes([events[-2]], events[-2:], out)
    assert "| `run_query` | unchanged | 1 | 1 |" in out.getvalue()
    assert "| `run_query (browser)` | new | 0 | 1 |" in out.getvalue()


def test_review_feedback_scope_does_not_exempt_acceptance(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text(
        json.dumps(
            {
                "type": "track",
                "event": "ai_user_action",
                "userId": "u1",
                "properties": {
                    "source": "client",
                    "conversation_id": "c1",
                    "interaction_id": "i1",
                    "action_type": "accepted",
                    "action_details": {"feedback_scope": "feature"},
                },
            }
        )
    )
    code, out, _ = run_cli(str(path), "--expect-joins")
    assert code == 1
    assert "ai_user_action for an answer not in this capture" in out


@pytest.mark.parametrize("action_type", [[], {}])
def test_malformed_action_type_reports_validation_failure(tmp_path, action_type):
    path = tmp_path / "events.jsonl"
    path.write_text(
        json.dumps(
            {
                "type": "track",
                "event": "ai_user_action",
                "userId": "u1",
                "properties": {
                    "source": "client",
                    "conversation_id": "c1",
                    "interaction_id": "i1",
                    "action_type": action_type,
                },
            }
        )
    )
    code, out, err = run_cli(str(path))
    assert code == 1, err
    assert "action_type" in out
    assert "RESULT" in out


def test_review_feedback_request_system_trigger_is_not_actor(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text(
        json.dumps(
            {
                "type": "track",
                "event": "ai_feedback_requested",
                "userId": "u1",
                "properties": {
                    "source": "client",
                    "trigger": "system",
                    "conversation_id": "c1",
                    "interaction_id": "i1",
                },
            }
        )
    )
    code, out, _ = run_cli(str(path))
    assert code == 0, out


def test_review_catalog_destination_limit():
    catalog = (ROOT / "spec/rudderstack-catalog/properties.yaml").read_text()
    assert "maxLength" not in catalog


@pytest.mark.parametrize("mode", ["joined", "duplicate", "opt-out"])
def test_review_paused_client_copies_are_accounted(tmp_path, mode):
    events = [
        json.loads(line)
        for line in (FIXTURES / "migration-check/v04_multi_pause_client_joins.jsonl").read_text().splitlines()
    ][:4]
    if mode == "duplicate":
        events.append(events[-1])
    path = tmp_path / "events.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in events))
    args = ["--expect-joins"]
    if mode == "opt-out":
        args += ["--client-opt-out", "client_response"]
    code, out, _ = run_cli(str(path), *args)
    assert code == (0 if mode == "joined" else 1), out
    if mode == "duplicate":
        assert "2 client ai_response_received" in out
    elif mode == "opt-out":
        assert "client answer copy sent, but the plan opts it out" in out


@pytest.mark.parametrize("capture", [False, True])
def test_error_message_requires_content_capture(tmp_path, capture):
    event = next(
        json.loads(line)
        for line in (FIXTURES / "migration-check/mcp_ok.jsonl").read_text().splitlines()
        if json.loads(line)["event"] == "mcp_tool_called"
    )
    event["properties"]["error_message"] = "Query failed"
    path = tmp_path / "error.jsonl"
    path.write_text(json.dumps(event) + "\n")
    args = [str(path)] + (["--capture-content"] if capture else [])
    code, out, err = run_cli(*args)
    assert code == (0 if capture else 1), out + err
    assert ("content sent with capture off: ['error_message']" in out) is (not capture)
