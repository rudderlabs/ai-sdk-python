import weakref
from collections import UserDict
from time import perf_counter
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from rudderstack.ai import _call_content as content
from rudderstack.ai import configure, start_interaction


def invoke(analytics, args, properties, *, result=None, when=None, between=None, capture=False):
    configure(
        capture_content=capture,
        event_rules={"tools": {"lookup": {"event": "lookup_done", "properties": properties, "when": when}}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"], tool_args=[args])
    if between is not None:
        between(args)
    interaction.record_tool_result("t", result=result)
    interaction.end()
    if any(event["event"] == "lookup_done" for event in analytics.events):
        return analytics.one("lookup_done")["properties"]
    return None


@pytest.mark.parametrize("shape", ["namespace", "model", "list"])
def test_deleting_marker_cannot_restore_payload(analytics, shape):
    class Attachment(BaseModel):
        mime_type: str
        data: str

    fields = {"mime_type": "image/png", "data": "PRIVATE_CANARY"}
    if shape == "namespace":
        attachment = args = SimpleNamespace(**fields)
    else:
        attachment = Attachment(**fields)
        args = {"nested": attachment if shape == "model" else [attachment]}

    def properties(args, result):
        del attachment.mime_type
        return {"input": args}

    assert "PRIVATE_CANARY" not in repr(invoke(analytics, args, properties))


@pytest.mark.parametrize("capture", [False, True])
def test_aliased_input_keeps_report_stripping(analytics, capture):
    args = {"mime_type": "image/png", "data": "PRIVATE_CANARY"}

    def properties(args, result):
        del args["mime_type"]
        return {"input": args}

    assert "PRIVATE_CANARY" not in repr(invoke(analytics, args, properties, result=args, capture=capture))


def test_list_item_edit_keeps_report_placeholder(analytics):
    def properties(args, result):
        args["items"][0] = "PRIVATE_CANARY"
        return {"input": args}

    args = {"items": ["data:image/png;base64,PRIVATE_CANARY"]}
    assert invoke(analytics, args, properties)["input"] == {"items": ["data:image/png"]}


def test_when_does_not_retain_serialized_buffer(analytics):
    refs = []
    alive = []

    class Buffer(bytearray):
        pass

    class Arguments:
        def model_dump(self):
            buffer = Buffer(1 << 20)
            refs.append(weakref.ref(buffer))
            return {"buffer": buffer}

    def when(args, result):
        alive.extend(ref() is not None for ref in refs)
        return False

    invoke(analytics, Arguments(), None, when=when)
    assert alive == [False]


def test_repeated_aliases_do_not_repeat_report_walk(analytics):
    reads = []
    timing = []

    class Shared(dict):
        def items(self):
            reads.append("items")
            return super().items()

    def when(args, result):
        timing.append(perf_counter() - started)
        return False

    args = {"items": [Shared()] * 4000}
    started = perf_counter()
    content.capture_value({"value": args})
    baseline = perf_counter() - started
    reads.clear()
    started = perf_counter()
    invoke(analytics, args, lambda args, result: {}, when=when)
    assert reads == ["items"]
    assert timing[0] < max(0.25, baseline * 10)


@pytest.mark.parametrize("edit", ["delete", "mask", "null"])
def test_rule_changes_existing_keys_in_args_and_results(analytics, edit):
    def properties(args, result):
        for root in (args, result):
            for node in (root, root["nested"]):
                if edit == "delete":
                    del node["ssn"]
                else:
                    node["ssn"] = "***" if edit == "mask" else None
                node["added"] = "NEVER_SENT"
        return {"input": args, "output": result}

    def record():
        return {"ssn": "123-45-6789", "nested": {"ssn": "123-45-6789", "name": "Ada"}}

    props = invoke(analytics, record(), properties, result=record(), capture=True)
    expected = {"nested": {"name": "Ada"}}
    if edit != "delete":
        expected["ssn"] = expected["nested"]["ssn"] = "***" if edit == "mask" else None
    assert props["input"] == props["output"] == expected


def test_snapshot_compares_against_value_seen_by_properties(analytics):
    def properties(args, result):
        args["edited"] = "after"
        return {"input": args}

    def tool(args):
        args["untouched"] = "PRIVATE_LATER"
        args["edited"] = "ALSO_PRIVATE_LATER"
        args["late"] = "PRIVATE_ADDED"

    args = {"untouched": "public", "edited": "before"}
    assert invoke(analytics, args, properties, between=tool)["input"] == {
        "untouched": "public",
        "edited": "after",
    }


def test_rule_does_not_substitute_scalar_subclasses(analytics):
    class Boxed(str):
        def __eq__(self, other):
            pytest.fail("snapshot compared a non-built-in value")

    def properties(args, result):
        args["keep"] = Boxed("PRIVATE_CANARY")
        return {"input": args}

    assert invoke(analytics, {"keep": "public"}, properties)["input"] == {"keep": "public"}


def test_rule_edits_plain_attribute_and_mapping_storage(analytics):
    def properties(args, result):
        del args["namespace"].ssn, args["mapping"]["ssn"]
        args["namespace"].name = "Grace"
        args["mapping"]["name"] = "Grace"
        return {"input": args}

    args = {
        "namespace": SimpleNamespace(ssn="private", name="Ada"),
        "mapping": UserDict(ssn="private", name="Ada"),
    }
    assert invoke(analytics, args, properties)["input"] == {
        "namespace": {"name": "Grace"},
        "mapping": {"name": "Grace"},
    }


def test_rule_leaves_serializer_output_alone(analytics):
    calls = []
    shared = {"name": "before"}

    class Serializer:
        def model_dump(self):
            calls.append("dump")
            return shared

    def properties(args, result):
        shared["name"] = "after"
        return {"output": result}

    result = {"native": shared, "serialized": Serializer()}
    props = invoke(analytics, {}, properties, result=result, capture=True)
    assert props["output"] == {"native": {"name": "after"}, "serialized": {"name": "before"}}
    assert calls == ["dump"]


def test_rule_does_not_enter_reported_serializer_output_after_tool_mutation(analytics):
    def tool(args):
        del args["attachment"].model_dump

    def properties(args, result):
        args["attachment"].name = "PRIVATE_CANARY"
        del args["ssn"]
        return {"input": args}

    args = {
        "attachment": SimpleNamespace(name="report", model_dump=lambda: {"name": "report"}),
        "ssn": "remove",
    }
    assert invoke(analytics, args, properties, between=tool)["input"] == {"attachment": {"name": "report"}}


def test_rule_reapplies_json_content_policy(analytics):
    def properties(args, result):
        args["media"]["mime_type"] = "image/png"
        args["media"]["data"] = "PRIVATE_CANARY"
        args["uri"] = "data:image/png;base64,PRIVATE_CANARY"
        args["placeholder"] = "PRIVATE_CANARY"
        args["buffer"]["type"] = "Buffer"
        args["bytes"]["0"] = 99
        return {"input": args}

    args = {
        "media": {"mime_type": b"image/png", "data": "before"},
        "uri": "before",
        "placeholder": "data:image/png;base64,PRIVATE_CANARY",
        "buffer": {"type": "other", "data": [65, 66]},
        "bytes": {"0": "before", "1": 42},
    }
    assert invoke(analytics, args, properties)["input"] == {
        "media": {},
        "uri": "data:image/png",
        "placeholder": "data:image/png",
    }


def test_rule_does_not_restore_keys_cut_by_report_budget(analytics):
    def properties(args, result):
        args.update(keep="after", cut="PRIVATE_CANARY", added="PRIVATE_CANARY")
        return {"input": args, "output": result}

    def value():
        return {
            "keep": "before",
            "media": {"mime_type": "image/png", "data": [0] * content.MAX_NODES},
            "cut": "before",
        }

    props = invoke(analytics, value(), properties, result=value(), capture=True)
    assert props["input"] == {"keep": "after", "media": {"mime_type": "image/png"}}
    assert props["output"] == {"keep": "before", "media": {"mime_type": "image/png"}}


@pytest.mark.parametrize("matches", [True, False])
def test_snapshot_reads_no_app_code_and_runs_after_when(analytics, monkeypatch, matches):
    observed = []
    original = content._stored_items

    class StoredDict(dict):
        def keys(self):
            pytest.fail("snapshot called application keys()")

        def __getitem__(self, key):
            pytest.fail("snapshot called application __getitem__()")

    def watch(source, budget, keys=None):
        if type(source) is StoredDict:
            observed.append("storage")
        return original(source, budget, keys)

    def when(args, result):
        observed.append("when")
        return matches

    def properties(args, result):
        observed.append("properties")
        del args["ssn"]
        return {"input": args}

    monkeypatch.setattr(content, "_stored_items", watch)
    props = invoke(analytics, StoredDict(ssn="private", name="Ada"), properties, when=when)
    if matches:
        assert observed == ["when", "storage", "properties", "storage"]
        assert props["input"] == {"name": "Ada"}
    else:
        assert observed == ["when"]
        assert props is None


def test_rule_edits_stored_result_without_restoring_stripped_data(analytics):
    def properties(args, result):
        del result["media"]["mime_type"]
        result["media"].update(name="after", added="PRIVATE_CANARY")
        return {"output": result}

    configure(
        capture_content=True,
        event_rules={"tools": {"lookup": {"event": "lookup_done", "properties": properties}}},
    )
    interaction = start_interaction(user_id="u", emit_prompt=False)
    result = {"media": {"mime_type": "image/png", "data": "PRIVATE_CANARY", "name": "before"}}
    interaction.record_tool_call(tool_call_ids=["t"])
    interaction.record_tool_result("t", result=result, _capture_result=result)
    interaction.record_tool_call(tool_call_ids=["t"], tool_names=["lookup"])
    interaction.end()
    assert analytics.one("lookup_done")["properties"]["output"] == {"media": {"name": "after"}}
