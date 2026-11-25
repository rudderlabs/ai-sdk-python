"""No ``__name`` outside a class body: CPython 3.12.0-3.12.3 mangle it after a generic class (gh-119395)."""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "rudderstack" / "ai"
IDENTIFIER_FIELDS = {"id", "attr", "arg", "name", "asname"}


def _private(name: object) -> bool:
    return isinstance(name, str) and name.startswith("__") and not name.endswith("__")


def _outside_classes(node: ast.AST) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for field, value in ast.iter_fields(node):
        if field in IDENTIFIER_FIELDS and _private(value):
            found.append((getattr(node, "lineno", 0), str(value)))
        elif field == "names" and isinstance(value, list):  # global, nonlocal
            found.extend((getattr(node, "lineno", 0), name) for name in value if _private(name))
    for child in ast.iter_child_nodes(node):
        if isinstance(node, ast.ClassDef) and child in node.body:
            continue  # mangled on purpose; the class's bases and decorators are outside it
        found.extend(_outside_classes(child))
    return found


def test_no_private_names_outside_class_bodies() -> None:
    offenders = [
        f"{path.relative_to(PACKAGE)}:{line} {name}"
        for path in sorted(PACKAGE.rglob("*.py"))
        for line, name in _outside_classes(ast.parse(path.read_text(encoding="utf-8")))
    ]
    assert offenders == []
