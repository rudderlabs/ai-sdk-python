"""JSON Schema validation with one message per failed keyword, worded the same in every AI SDK's checker.

The validators differ between languages, so the checker words its own messages from the failing keyword,
the schema value and the instance location, and never echoes the captured value.
"""

import json
import re
from collections.abc import Iterator
from importlib import resources
from typing import Any

from ._capture import EXTRA_HINT, CaptureError

try:
    from jsonschema import Draft202012Validator, ValidationError
    from jsonschema.exceptions import SchemaError
    from referencing import Registry, Resource
    from referencing.exceptions import Unresolvable
    from referencing.jsonschema import DRAFT202012
except ImportError as exc:  # pragma: no cover - covered in a subprocess without the extra
    raise ImportError(EXTRA_HINT) from exc

DIALECT = "https://json-schema.org/draft/2020-12/schema"  # the only one the three SDKs' checkers implement
SPEC_FILE = "ai-events-v0.3.schema.json"
CLIENT_FILE = "ai-client-events-v0.2.schema.json"


def bundled(name: str) -> str:
    """Path of a schema shipped with the package."""
    return str(resources.files(__package__).joinpath(name))


class Schemas:
    """The spec and browser-event schemas, validating one ``$defs`` entry at a time."""

    def __init__(self, spec: dict[str, Any], client: dict[str, Any], paths: dict[str, str]) -> None:
        self.spec, self.client, self._paths = spec, client, paths
        self._registry: Registry[Any] = Registry().with_resources(
            # a schema without $schema is read as draft 2020-12, as the other SDKs' checkers do
            (s["$id"], Resource.from_contents(s, default_specification=DRAFT202012))
            for s in (spec, client)
        )
        self._validators: dict[tuple[str, str], Draft202012Validator] = {}

    def errors(self, schema: dict[str, Any], name: str, instance: Any) -> list[str]:
        """Sorted, distinct messages for ``instance`` against ``schema``'s ``$defs/<name>``."""
        key = (schema["$id"], name)
        if key not in self._validators:
            ref = {"$ref": f"{schema['$id']}#/$defs/{name}"}
            self._validators[key] = Draft202012Validator(ref, registry=self._registry)
        try:
            found = {m for e in self._validators[key].iter_errors(instance) for m in _messages(e)}
        except Unresolvable as exc:  # a missing $defs entry or a dangling $ref in an override
            raise CaptureError(f"{self._paths[schema['$id']]}: cannot read schema") from exc
        return sorted(found)


def load_schema(path: str) -> dict[str, Any]:
    """A schema file; the checker exits 2 when it cannot read one."""
    try:
        with open(path, encoding="utf-8") as f:
            schema = json.load(f)
    except (OSError, ValueError) as exc:
        raise CaptureError(f"{path}: cannot read schema") from exc
    if (
        not isinstance(schema, dict)
        or not isinstance(schema.get("$id"), str)
        or not isinstance(schema.get("$defs"), dict)
    ):
        raise CaptureError(f"{path}: cannot read schema")
    if schema.get("$schema", DIALECT) not in (DIALECT, DIALECT + "#"):  # other drafts read differently
        raise CaptureError(f"{path}: cannot read schema")
    try:  # an invalid schema (a bad pattern, say) fails here, not halfway through a capture
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise CaptureError(f"{path}: cannot read schema") from exc
    return schema


def location(path: Any) -> str:
    """``properties``, ``properties.usage_breakdown[0].model``: where in the event the error is."""
    return "properties" + "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in path)


def _types(value: Any) -> str:
    return " or ".join([value] if isinstance(value, str) else value)


def _messages(e: ValidationError) -> Iterator[str]:
    """The leaf errors: allOf, $ref, properties and if/then/else already yield their children."""
    at = location(e.absolute_path)
    keyword: Any = e.validator
    value: Any = e.validator_value
    instance: Any = e.instance
    if keyword == "required":
        for name in value:
            if isinstance(instance, dict) and name not in instance:
                yield f"{at}: missing required {name!r}"
    elif keyword == "additionalProperties":
        parent = e.schema if isinstance(e.schema, dict) else {}
        allowed, patterns = parent.get("properties", {}), parent.get("patternProperties", {})
        for name in instance:
            if name not in allowed and not any(re.search(p, name) for p in patterns):
                yield f"{at}: unexpected {name!r}"
    elif keyword == "type":
        yield f"{at}: not of type {_types(value)}"
    elif keyword == "enum":
        yield f"{at}: not one of {value!r}"
    elif keyword == "const":
        yield f"{at}: not {value!r}"
    elif keyword == "minLength":
        yield f"{at}: shorter than {value!r}"
    elif keyword == "maxLength":
        yield f"{at}: longer than {value!r}"
    elif keyword == "minimum":
        yield f"{at}: less than {value!r}"
    elif keyword == "exclusiveMinimum":
        yield f"{at}: not greater than {value!r}"
    elif keyword == "maximum":
        yield f"{at}: greater than {value!r}"
    elif keyword == "pattern":
        yield f"{at}: does not match {value!r}"
    elif keyword == "uniqueItems":
        yield f"{at}: items not unique"
    elif keyword == "not":
        yield f"{at}: matches a schema it must not"
    elif keyword == "anyOf":
        yield f"{at}: matches none of anyOf"
    elif keyword == "oneOf":
        yield f"{at}: does not match exactly one of oneOf"
    elif keyword is None:  # the false schema
        yield f"{at}: not allowed"
    else:
        yield f"{at}: fails {keyword}"
