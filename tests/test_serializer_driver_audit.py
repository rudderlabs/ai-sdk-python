"""Mutation audits of applicable fixture handlers and representative behavior groups."""

import copy

import pytest

from test_serializer_capture import FIXTURE, exercise_fixture

SAMPLES = {}
for case in FIXTURE["cases"]:
    if "python" in case["applies_to"]:
        SAMPLES.setdefault(case["setup"]["scenario"], case)


def impossible(value):
    if isinstance(value, dict):
        return {key: impossible(item) for key, item in value.items()}
    if isinstance(value, list):
        return ["IMPOSSIBLE_EXPECTATION"]
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return 999
    return "IMPOSSIBLE_EXPECTATION"


@pytest.mark.parametrize("sample", list(SAMPLES.values()), ids=lambda c: c["id"])
def test_handler_rejects_impossible_contract(analytics, monkeypatch, sample):
    case = copy.deepcopy(sample)
    expected = {**case["expect"], **case.get("expect_by_sdk", {}).get("python", {})}
    for key in [
        "decoded",
        "event_counts",
        "error_type",
        "consumer_text",
        "app_result_same",
        "callback_arguments_same",
        "app_error_same",
        "heap_growth_lt_mib",
        "alive_weak_refs",
        "unbacked_behavior_lines",
        "serializer_calls",
    ]:
        if key in expected:
            expected[key] = impossible(expected[key])
            break
    else:
        raise AssertionError(f"No auditable expectation for {case['id']}")
    case["expect"] = expected
    case.pop("expect_by_sdk", None)
    with pytest.raises(AssertionError):
        exercise_fixture(case, analytics, monkeypatch)


BEHAVIOR_SAMPLES = {
    "P": "P1-request-message-spans-false",
    "S": "S3-field-serializer-bytes-direct-spans-false",
    "N": "N2-shared-object-identity",
    "M": "M2-mutate-between-reports-spans-true",
    "I": "I1-anthropic-sync",
    "C": "C2-prototype-context-limit",
    "B": "B2-callback-map-when",
    "H": "H3-receiver-collected-before-end",
    "L": "L1-late-openai-chat-dict-tool-choice-async",
    "D": "D1-serializer",
}
# Select the actual H3 case spelling from the shared fixture.
BEHAVIOR_SAMPLES["H"] = next(
    c["id"] for c in FIXTURE["cases"] if c["id"].startswith("H3") and "python" in c["applies_to"]
)


@pytest.mark.parametrize(("group", "case_id"), BEHAVIOR_SAMPLES.items())
def test_group_sample_detects_broken_behavior(analytics, monkeypatch, group, case_id):
    from pathlib import Path

    from rudderstack.ai import Interaction, _core, bedrock
    from rudderstack.ai import _call_content as content

    case = copy.deepcopy(next(c for c in FIXTURE["cases"] if c["id"] == case_id))
    if group in {"P", "S", "N"}:
        original = content._Pass._resolve

        def broken(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            if isinstance(result, str):
                return "BROKEN_CAPTURE"
            return result

        monkeypatch.setattr(content._Pass, "_resolve", broken)
    elif group in {"M", "L"}:
        original = _core.capture_call_content

        def broken(*args, **kwargs):
            result = original(*args, **kwargs)
            if result:
                if group == "L":
                    result["output_text"] = "BROKEN_CAPTURE"
                else:
                    result["output_tool_calls"][0]["arguments"] = {"text": "BROKEN_CAPTURE"}
            return result

        monkeypatch.setattr(_core, "capture_call_content", broken)
    elif group == "I":
        original = Interaction.record_tool_result

        def broken(self, tool_call_id, **kwargs):
            kwargs["result"] = {}
            return original(self, tool_call_id, **kwargs)

        monkeypatch.setattr(Interaction, "record_tool_result", broken)
    elif group == "C":
        monkeypatch.setattr(_core, "error_type_for_exception", lambda error: "api_error")
    elif group == "B":
        monkeypatch.setattr(bedrock, "_record_tool_results", lambda *a: None)
    elif group == "H":
        retained = []
        original = content._Pass.resolve

        def broken(self, value, *args, **kwargs):
            retained.append(value)
            return original(self, value, *args, **kwargs)

        monkeypatch.setattr(content._Pass, "resolve", broken)
    else:
        original = Path.read_text

        def broken(self, *args, **kwargs):
            text = original(self, *args, **kwargs)
            return text.replace("model_dump", "BROKEN_CAPTURE") if self.name == "privacy.md" else text

        monkeypatch.setattr(Path, "read_text", broken)
    with pytest.raises(AssertionError):
        exercise_fixture(case, analytics, monkeypatch)


@pytest.mark.parametrize(
    ("document", "paragraph_start"),
    [
        ("privacy.md", "Capture accepts any callable"),
        ("privacy.md", "`Interaction.pause()` keeps detached"),
        ("privacy.md", "A failing serializer"),
        ("privacy.md", "Provider content projections"),
        ("privacy.md", "`Interaction.pause()` is refused"),
        ("mcp.md", "MCP result content is captured"),
    ],
)
def test_documentation_rejects_unbacked_serializer_claim(analytics, monkeypatch, document, paragraph_start):
    from pathlib import Path

    original = Path.read_text

    def read(self, *args, **kwargs):
        text = original(self, *args, **kwargs)
        if self.name == document:
            paragraphs = text.split("\n\n")
            index = next(i for i, p in enumerate(paragraphs) if p.startswith(paragraph_start))
            paragraphs[index] += " Serializers are always thread-safe."
            text = "\n\n".join(paragraphs)
        return text

    monkeypatch.setattr(Path, "read_text", read)
    case = copy.deepcopy(next(c for c in FIXTURE["cases"] if c["id"] == "D1-serializer"))
    with pytest.raises(AssertionError, match="Serializers are always thread-safe"):
        exercise_fixture(case, analytics, monkeypatch)


@pytest.mark.parametrize("fault", ["document", "privacy_claim", "case", "stale"])
def test_documentation_case_rejects_declared_fault(analytics, monkeypatch, fault):
    """A declared document, claim, backing case or stale location that is wrong fails its case."""
    from pathlib import Path

    case_id = "D1-no-stale-field-walk-claim" if fault == "stale" else "D1-known-counter-limits"
    case = copy.deepcopy(next(c for c in FIXTURE["cases"] if c["id"] == case_id))
    setup = case["setup"]
    if fault == "document":
        setup["documents_by_sdk"]["python"].append("docs/NO-SUCH-DOCUMENT.md")
    elif fault == "case":
        setup["case_ids_by_sdk"]["python"] = ["NO-SUCH-CASE"]
    else:
        original = Path.read_text

        def read(self, *args, **kwargs):
            text = original(self, *args, **kwargs)
            if fault == "privacy_claim" and self.name == "privacy.md":
                return text.replace("calls itself", "calls")
            if fault == "stale" and self.name == "tracing.md":
                return text + "\n\nSpans on inspects native fields first.\n"
            return text

        monkeypatch.setattr(Path, "read_text", read)
    with pytest.raises(AssertionError):
        exercise_fixture(case, analytics, monkeypatch)
