"""Static checks that keep randomness inside insbench.rng (invariant 2).

* The built-in ``hash()`` is salted per process and must never be used.
* The stdlib ``random`` module is global state and must never be used.
* Outside ``rng.py``, code may not touch ``numpy.random`` except to name the
  ``Generator`` type in annotations; generators come from ``insbench.rng``.
"""

import ast
from pathlib import Path

import pytest

import insbench

PACKAGE = Path(insbench.__file__).parent
SOURCES = sorted(PACKAGE.rglob("*.py"))
RNG_MODULE = PACKAGE / "rng.py"
ALLOWED_OUTSIDE_RNG = {"Generator"}


def dotted(node: ast.AST) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def violations(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    in_rng = path == RNG_MODULE
    found = []
    for node in ast.walk(tree):
        where = f"{path.name}:{getattr(node, 'lineno', '?')}"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "hash":
                found.append(f"{where}: built-in hash() is salted per process")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "random" or alias.name.startswith("random."):
                    found.append(f"{where}: stdlib random is global state")
                if alias.name == "numpy.random" and not in_rng:
                    found.append(f"{where}: import numpy.random only in rng.py")
        elif isinstance(node, ast.ImportFrom):
            if node.module == "random":
                found.append(f"{where}: stdlib random is global state")
            if node.module == "numpy.random" and not in_rng:
                names = {alias.name for alias in node.names}
                if not names <= ALLOWED_OUTSIDE_RNG:
                    found.append(f"{where}: import from numpy.random only in rng.py")
        elif isinstance(node, ast.Attribute):
            name = dotted(node)
            if name is None:
                continue
            for prefix in ("np.random.", "numpy.random."):
                if name.startswith(prefix) and name.count(".") == prefix.count("."):
                    member = name.removeprefix(prefix)
                    if member == "default_rng" or (
                        not in_rng and member not in ALLOWED_OUTSIDE_RNG
                    ):
                        found.append(f"{where}: {name}; use insbench.rng streams")
    return found


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: str(p.relative_to(PACKAGE)))
def test_randomness_only_through_rng(path):
    assert violations(path) == []


def test_checker_catches_violations(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text(
        "import random\n"
        "import numpy as np\n"
        "from numpy.random import default_rng\n"
        "x = hash('a')\n"
        "g = np.random.default_rng(0)\n"
        "np.random.seed(1)\n"
        "def f(g: np.random.Generator) -> None: ...\n",
        encoding="utf-8",
    )
    found = violations(bad)
    assert len(found) == 5
    assert not any("Generator" in v for v in found)
