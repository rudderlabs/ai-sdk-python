"""Keep the shared RudderStack catalog aligned with the server and client schemas."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
ALL_TYPES = {"string", "number", "integer", "boolean", "null", "array", "object"}


@dataclass
class Shape:
    types: set[str] = field(default_factory=set)
    enum: set[str] | None = None
    seen: bool = False

    def add(self, schema: dict[str, Any]) -> None:
        enum = None
        if "enum" in schema:
            enum = {json.dumps(value, sort_keys=True) for value in schema["enum"]}
        elif "const" in schema:
            enum = {json.dumps(schema["const"], sort_keys=True)}

        typ = schema.get("type")
        if isinstance(typ, str):
            types = {typ}
        elif isinstance(typ, list):
            types = set(typ)
        elif enum is None:
            types = ALL_TYPES
        else:
            types = set()
            for encoded in enum:
                value = json.loads(encoded)
                if isinstance(value, str):
                    types.add("string")
                elif isinstance(value, bool):
                    types.add("boolean")
                elif value is None:
                    types.add("null")
                else:
                    types.add("number")

        self.types.update(types)
        if not self.seen:
            self.enum = enum
        elif enum is None or self.enum is None:
            self.enum = None
        else:
            self.enum.update(enum)
        self.seen = True


def test_catalog_matches_schemas() -> None:
    # Shared properties describe the union across events; event-specific restrictions
    # remain in the schemas because catalog property refs cannot override enums.
    props: dict[str, Any] = {}
    custom: dict[str, Any] = {}
    events: dict[str, str] = {}
    rules: dict[str, Any] = {}
    files = sorted((ROOT / "spec/rudderstack-catalog").glob("*.yaml"))
    assert len(files) == 4, f"catalog YAML files: {files}"
    for path in files:
        spec = yaml.safe_load(path.read_text())["spec"]
        for prop in spec.get("properties", []):
            assert prop["id"] not in props, f"duplicate property ID {prop['id']}"
            assert all(p["name"] != prop["name"] for p in props.values()), (
                f"duplicate wire name {prop['name']}"
            )
            props[prop["id"]] = prop
        for typ in spec.get("types", []):
            custom[typ["id"]] = typ
        for event in spec.get("events", []):
            events[event["id"]] = event["name"]
        for rule in spec.get("rules", []):
            event_id = rule["event"].removeprefix("#event:")
            assert event_id not in rules, f"duplicate event rule {event_id}"
            rules[event_id] = rule.get("properties", [])

    def expand_type(typ: str) -> dict[str, Any]:
        if typ.startswith("#custom-type:"):
            type_id = typ.removeprefix("#custom-type:")
            assert type_id in custom, f"unresolved custom type {typ}"
            return custom[type_id]
        return {"type": typ}

    def check_refs(refs: list[dict[str, Any]]) -> None:
        seen = set()
        for ref in refs:
            prop = props.get(ref["property"].removeprefix("#property:"))
            assert prop is not None, f"unresolved property ref {ref['property']}"
            assert prop["name"] not in seen, f"duplicate property ref {ref['property']}"
            seen.add(prop["name"])
            check_refs(ref.get("properties", []))

    for event_id, refs in rules.items():
        assert events.get(event_id), f"unresolved event {event_id}"
        check_refs(refs)
    for typ in custom.values():
        check_refs(typ.get("properties", []))

    want: dict[str, Shape] = {}
    want_items: dict[str, Shape] = {}
    want_required: dict[str, bool] = {}
    actual_required: dict[str, bool] = {}
    errors: list[str] = []

    def check_schema(path: Path) -> None:
        doc = json.loads(path.read_text())

        def resolve(schema: dict[str, Any]) -> dict[str, Any]:
            out: dict[str, Any] = {}

            def merge(part: dict[str, Any]) -> None:
                for key, value in part.items():
                    if key == "properties":
                        out.setdefault(key, {}).update(value)
                    elif key == "required":
                        out.setdefault(key, []).extend(value)
                    else:
                        out[key] = value

            if "$ref" in schema:
                ref = schema["$ref"]
                assert ref.startswith("#/"), f"unsupported schema ref {ref}"
                target = doc
                for key in ref[2:].split("/"):
                    target = target[key.replace("~1", "/").replace("~0", "~")]
                merge(resolve(target))
            for part in schema.get("allOf", []):
                merge(resolve(part))
            merge(schema)
            return out

        def walk(schema: dict[str, Any], refs: list[dict[str, Any]], loc: str) -> None:
            schema = resolve(schema)
            attached = {props[ref["property"].removeprefix("#property:")]["name"]: ref for ref in refs}
            for name, ref in attached.items():
                key = f"{loc}.{name}"
                is_required = name in schema.get("required", [])
                want_required[key] = want_required.get(key, True) and is_required
                actual_required[key] = ref.get("required", False)
            for name, raw in schema.get("properties", {}).items():
                if name not in attached:
                    errors.append(f"{loc}.{name} missing catalog attachment")
                    continue
                ref = attached[name]
                prop = props[ref["property"].removeprefix("#property:")]
                schema_field = resolve(raw)
                want.setdefault(name, Shape()).add(schema_field)
                nested = expand_type(prop.get("type", "")).get("properties", [])
                if ref.get("properties"):
                    nested = ref["properties"]
                if isinstance(schema_field.get("items"), dict):
                    item = resolve(schema_field["items"])
                    want_items.setdefault(name, Shape()).add(item)
                    if not nested:
                        nested = expand_type(prop.get("item_type", "")).get("properties", [])
                    walk(item, nested, f"{loc}.{name}[]")
                else:
                    walk(schema_field, nested, f"{loc}.{name}")

        for name, raw in doc["$defs"].items():
            if not (name.startswith(("ai_", "mcp_")) or name == "declared_tool_event"):
                continue
            if name in {"mcp_fields", "mcp_error_type"}:
                continue
            if name not in rules:
                errors.append(f"{path.name}: missing event rule {name}")
                continue
            walk(raw, rules[name], name)

    for filename in ("ai-events-v0.4.schema.json", "ai-client-events-v0.2.schema.json"):
        check_schema(ROOT / "spec" / filename)

    # One catalog attachment serves both schemas, so require only their intersection.
    for loc, expected in want_required.items():
        if actual_required[loc] != expected:
            errors.append(f"{loc} required mismatch: want {expected}, got {actual_required[loc]}")

    def compare(loc: str, expected: Shape, prop: dict[str, Any]) -> None:
        base = expand_type(prop.get("type", ""))
        config = prop.get("config", {})
        if prop.get("type") and base.get("config"):
            config = base["config"]
        schema = {"type": prop.get("types") or base["type"]}
        if "enum" in config:
            schema["enum"] = config["enum"]
        actual = Shape()
        actual.add(schema)
        if expected != actual:
            errors.append(f"{loc} type/enum mismatch: want {expected}, got {actual}")

    for prop in props.values():
        name = prop["name"]
        if name in want:
            compare(name, want[name], prop)
        if name in want_items:
            compare(
                f"{name}[]",
                want_items[name],
                {"type": prop.get("item_type", ""), "types": prop.get("item_types", [])},
            )
    assert not errors, "\n".join(errors)
