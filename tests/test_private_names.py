"""No ``__name`` in the package: CPython 3.12.0-3.12.3 mangle it with the wrong class after a generic class.

gh-119395 (fixed in 3.12.4) mangles names after a generic class as if inside it, even outside any class, and a
generic class nested in a class body changes how the rest of that body is mangled.
"""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "rudderstack" / "ai"
IDENTIFIER_FIELDS = {"id", "attr", "arg", "name", "asname", "rest"}


def _private(name: object) -> bool:
    return isinstance(name, str) and name.startswith("__") and not name.endswith("__")


def _private_names(tree: ast.AST) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        for field, value in ast.iter_fields(node):
            if field in IDENTIFIER_FIELDS and _private(value):
                found.append((getattr(node, "lineno", 0), str(value)))
            elif field == "names" and isinstance(value, list):  # global, nonlocal
                found.extend((getattr(node, "lineno", 0), name) for name in value if _private(name))
    return found


def test_no_private_names() -> None:
    offenders = [
        f"{path.relative_to(PACKAGE)}:{line} {name}"
        for path in sorted(PACKAGE.rglob("*.py"))
        for line, name in _private_names(ast.parse(path.read_text(encoding="utf-8")))
    ]
    assert offenders == []
