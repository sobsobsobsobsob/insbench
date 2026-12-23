"""The modules that run without an install import only the standard library (spec §14.9.2).

Each module is imported in a new interpreter without site-packages, under a hook that refuses
every module outside the standard library but ``leaderboard``: ``numpy``, ``pandas``, ``scipy``
and ``insbench``, which a checkout of ``main`` could offer, are refused by name.
"""

import ast
import doctest
import importlib
import importlib.util
import subprocess
import sys

import pytest

from tests.leaderboard.conftest import ROOT

STDLIB_MODULES = (
    "leaderboard",
    "leaderboard.ledger",
    "leaderboard.quotas",
    "leaderboard.comments",
    "leaderboard.forge",
    "leaderboard.record",
    "leaderboard.sweep",
    "leaderboard.build_site",
)
"""The modules of the rule; those that do not exist yet are skipped. Add new ones here."""

CLOCKLESS_MODULES = ("ledger", "quotas", "comments")
"""The modules in which the time is always an argument."""

PROGRAM = """
import sys

class Refuse:
    def find_spec(self, name, path=None, target=None):
        top = name.partition(".")[0]
        if top != "leaderboard" and top not in sys.stdlib_module_names:
            raise ImportError("refused: " + name)
        return None

sys.meta_path.insert(0, Refuse())
sys.path.insert(0, sys.argv[1])
__import__(sys.argv[2])
"""


def run(module: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", "-S", "-c", PROGRAM, str(ROOT), module],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("module", STDLIB_MODULES)
def test_module_needs_only_the_standard_library(module):
    if importlib.util.find_spec(module) is None:
        pytest.skip(f"{module} does not exist yet")
    done = run(module)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("module", ["numpy", "pandas", "scipy", "insbench", "insbench.suite"])
def test_the_hook_refuses(module):
    done = run(module)
    assert done.returncode == 1
    assert f"refused: {module.partition('.')[0]}" in done.stderr


@pytest.mark.parametrize("module", CLOCKLESS_MODULES)
def test_module_reads_no_clock(module):
    tree = ast.parse((ROOT / "leaderboard" / f"{module}.py").read_text(encoding="utf-8"))
    names = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert names.isdisjoint({"now", "utcnow", "today", "monotonic", "perf_counter", "gmtime"})
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in node.names
    }
    assert "time" not in imported


@pytest.mark.parametrize("module", CLOCKLESS_MODULES)
def test_docstring_examples(module):
    # leaderboard/ is not among the testpaths of pytest, so its doctests run here.
    found = doctest.testmod(importlib.import_module(f"leaderboard.{module}"))
    assert found.failed == 0
