"""Dependency rule: each layer imports only itself and layers inside it; inner layers use only stdlib and numpy."""

import ast
from pathlib import Path

import pytest

ROOT = Path("soilgsd")
ALLOWED = {
    "domain": {"domain"},
    "application": {"domain", "application"},
    "adapters": {"domain", "application", "adapters"},
    "interfaces": {"domain", "application", "adapters", "interfaces"},
}
# Third-party packages the inner layers may use; anything else there is a leak (PIL, scipy, sklearn, ...).
INNER_THIRD_PARTY = {"numpy"}
STDLIB = {
    "__future__", "abc", "argparse", "ast", "collections", "csv", "dataclasses", "enum", "functools", "hashlib",
    "itertools", "json", "math", "os", "pathlib", "random", "re", "statistics", "sys", "typing", "warnings",
}  # fmt: skip


def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


@pytest.mark.parametrize("layer", sorted(ALLOWED))
def test_layer_imports(layer):
    for path in (ROOT / layer).rglob("*.py"):
        for name in _imports(path):
            parts = name.split(".")
            if parts == ["soilgsd"]:
                assert layer == "interfaces", f"{path} imports the package root"  # only for __version__
            elif parts[0] == "soilgsd":
                assert parts[1] in ALLOWED[layer], f"{path} imports {name}"
            elif layer in {"domain", "application"}:
                assert parts[0] in STDLIB | INNER_THIRD_PARTY, f"{path} imports {name}"
