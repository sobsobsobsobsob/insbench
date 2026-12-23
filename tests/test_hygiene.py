"""Static checks of the sources, the pytest configuration and the workflows.

Randomness stays inside insbench.rng (invariant 2):

* The built-in ``hash()`` is salted per process and must never be used.
* The stdlib ``random`` module is global state and must never be used.
* Outside ``rng.py``, code may not touch ``numpy.random`` except to name the
  ``Generator`` type in annotations; generators come from ``insbench.rng``.

These three rules hold for the package and for ``tools/``, ``benchmarks/`` and
``leaderboard/`` (when it exists).

Secrets and hashes (D-165, D-183): in the package, ``hmac`` is imported only
in ``insbench/rng.py`` and ``insbench/suite/``, ``hashlib`` only there and in
``insbench/_digest.py``; ``secrets`` and ``os.urandom`` appear only in
``insbench/suite/_keys.py``, in the package and in every other source
directory. A rule about a file that does not exist yet passes vacuously.

Configuration (D-176, D-171): no pytest warning filter names a warning class
from insbench; no knob is named like a fixed column of ``list_levels()``.

Workflows (D-181, D-183, D-185): every file in ``.github/workflows/`` parses
as YAML, declares a top-level ``permissions`` block, and pins every remote
action to a full 40-character commit SHA; a workflow that names a key
environment (a name containing ``suite``, or an expression that may resolve to
one) uses no cache, no ``pull_request_target`` trigger and no checkout of
pull-request code.
"""

import ast
import re
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

import insbench
from insbench import list_levels
from insbench.config import KNOB_NAMES

PACKAGE = Path(insbench.__file__).parent
ROOT = PACKAGE.parent
OTHER_DIRECTORIES = ("tools", "benchmarks", "leaderboard")
"""Source directories outside the package that the randomness and key rules cover."""
SOURCES = sorted(PACKAGE.rglob("*.py"))
OTHER_SOURCES = sorted(
    path
    for name in OTHER_DIRECTORIES
    if (ROOT / name).is_dir()
    for path in (ROOT / name).rglob("*.py")
)
RNG_MODULE = PACKAGE / "rng.py"
ALLOWED_OUTSIDE_RNG = {"Generator"}
HMAC_ALLOWED = ("rng.py", "suite")
"""Where in the package ``hmac`` may be imported (D-165)."""
HASHLIB_ALLOWED = ("rng.py", "_digest.py", "suite")
"""Where in the package ``hashlib`` may be imported (D-165, D-161)."""
KEY_MODULE = "suite/_keys.py"
"""The only module that may draw key material (``secrets``, ``os.urandom``; D-165)."""
FIXED_COLUMNS = ("level", "name", "since", "available", "structure", "description")
"""The columns of ``list_levels()`` that are not knobs (D-171)."""
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.y*ml"))
ACTIONS = sorted((ROOT / ".github" / "actions").glob("*/action.y*ml"))
"""Composite actions of the repository: their remote actions are pinned too."""
SHA_PIN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(/[^@]*)?@[0-9a-f]{40}$")
PR_REF = re.compile(r"pull_request|refs/pull|head_ref|head\.sha|head\.ref|FETCH_HEAD")
GIT_CHECKOUT = re.compile(r"git\s+(checkout|switch|worktree\s+add)\b[^\n]*")


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


# --- randomness ------------------------------------------------------------------------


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


@pytest.mark.parametrize("path", OTHER_SOURCES, ids=relative)
def test_no_hidden_randomness_outside_the_package(path):
    assert violations(path) == []


def test_other_directories_are_scanned():
    assert any(path.parent.name == "tools" for path in OTHER_SOURCES)
    assert any(path.parent.name == "benchmarks" for path in OTHER_SOURCES)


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


# --- secrets and hashes ----------------------------------------------------------------


def imported_modules(path: Path) -> Iterator[tuple[str, int]]:
    """Yield (top-level module, line) of every import of a file, and ``os.urandom`` uses."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split(".")[0], node.lineno
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module.split(".")[0], node.lineno
            if node.module == "os" and any(alias.name == "urandom" for alias in node.names):
                yield "os.urandom", node.lineno
        elif isinstance(node, ast.Attribute) and dotted(node) == "os.urandom":
            yield "os.urandom", node.lineno


def inside(path: Path, package: Path, allowed: tuple[str, ...]) -> bool:
    return any(path == package / place or package / place in path.parents for place in allowed)


def key_violations(path: Path, package: Path = PACKAGE) -> list[str]:
    found = []
    in_package = package in path.parents
    for module, line in imported_modules(path):
        where = f"{path.name}:{line}"
        if module in ("secrets", "os.urandom") and path != package / KEY_MODULE:
            found.append(f"{where}: {module} only in insbench/suite/_keys.py (D-165)")
        if in_package and module == "hmac" and not inside(path, package, HMAC_ALLOWED):
            found.append(f"{where}: hmac only in insbench/rng.py and insbench/suite/ (D-165)")
        if in_package and module == "hashlib" and not inside(path, package, HASHLIB_ALLOWED):
            found.append(f"{where}: hashlib only in insbench/rng.py, _digest.py and suite/ (D-165)")
    return found


@pytest.mark.parametrize("path", SOURCES + OTHER_SOURCES, ids=relative)
def test_keys_and_hashes_only_where_allowed(path):
    assert key_violations(path) == []


def test_key_checker_catches_violations(tmp_path):
    fake = tmp_path / "insbench"
    (fake / "suite").mkdir(parents=True)
    bad = fake / "metrics.py"
    bad.write_text(
        "import hmac\nimport hashlib\nimport secrets\nimport os\nos.urandom(4)\n"
        "from os import urandom\n",
        encoding="utf-8",
    )
    assert len(key_violations(bad, fake)) == 5
    # Suite modules may use hmac and hashlib; only _keys.py may draw keys.
    good = fake / "suite" / "_build.py"
    good.write_text("import hmac\nimport hashlib\n", encoding="utf-8")
    assert key_violations(good, fake) == []
    keys = fake / "suite" / "_keys.py"
    keys.write_text("import secrets\nimport os\nos.urandom(4)\n", encoding="utf-8")
    assert key_violations(keys, fake) == []
    digest = fake / "_digest.py"
    digest.write_text("import hashlib\nimport hmac\n", encoding="utf-8")
    assert len(key_violations(digest, fake)) == 1
    outside = tmp_path / "tools.py"
    outside.write_text("import hashlib\nimport secrets\n", encoding="utf-8")
    assert [v.split(": ")[1] for v in key_violations(outside, fake)] == [
        "secrets only in insbench/suite/_keys.py (D-165)"
    ]


# --- configuration ---------------------------------------------------------------------


def filter_categories() -> list[str]:
    """Return the category of every pytest warning filter of pyproject.toml and the tests."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    entries = list(config["tool"]["pytest"]["ini_options"].get("filterwarnings", []))
    for path in sorted((ROOT / "tests").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and dotted(node.func) == "pytest.mark.filterwarnings"
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                entries.append(str(node.args[0].value))
    return [parts[2].strip() for entry in entries if len(parts := entry.split(":", 4)) > 2]


def test_no_warning_filter_names_an_insbench_category():
    # D-176: a filter by class from insbench would import insbench while pytest reads its
    # configuration (and fail before any test); filters go by message with a builtin category.
    categories = filter_categories()
    assert "UserWarning" in categories
    assert [c for c in categories if c.startswith("insbench")] == []


def test_knob_names_are_not_fixed_columns_of_list_levels():
    assert set(KNOB_NAMES).isdisjoint(FIXED_COLUMNS)
    columns = list(list_levels().columns)
    assert columns[: len(FIXED_COLUMNS)] == list(FIXED_COLUMNS)
    assert set(columns) == set(FIXED_COLUMNS) | set(KNOB_NAMES)


# --- workflows -------------------------------------------------------------------------


def load(path: Path) -> dict[Any, Any]:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(document, dict), path.name
    return document


def jobs(document: dict[Any, Any]) -> dict[str, Any]:
    return document.get("jobs") or {}


def steps(document: dict[Any, Any]) -> Iterator[dict[str, Any]]:
    for job in jobs(document).values():
        yield from job.get("steps") or []
    yield from (document.get("runs") or {}).get("steps") or []


def remote_uses(document: dict[Any, Any]) -> list[str]:
    found = [job["uses"] for job in jobs(document).values() if "uses" in job]
    found += [step["uses"] for step in steps(document) if "uses" in step]
    return [str(u) for u in found if not str(u).startswith(("./", "docker://"))]


def triggers(document: dict[Any, Any]) -> set[str]:
    # PyYAML reads the key `on` as the boolean True (YAML 1.1).
    on = document.get("on", document.get(True))
    if isinstance(on, str):
        return {on}
    return {str(name) for name in on or ()}


def environments(document: dict[Any, Any]) -> list[str]:
    names = []
    for job in jobs(document).values():
        environment = job.get("environment")
        if isinstance(environment, dict):
            environment = environment.get("name")
        if environment is not None:
            names.append(str(environment))
    return names


def is_key_environment(name: str) -> bool:
    """A name containing ``suite``, or an expression that may resolve to one."""
    return "suite" in name or "${{" in name


def local_actions(document: dict[Any, Any]) -> list[dict[Any, Any]]:
    found = []
    for step in steps(document):
        uses = str(step.get("uses", ""))
        if uses.startswith("./"):
            folder = ROOT / uses.removeprefix("./")
            found += [load(path) for path in sorted(folder.glob("action.y*ml"))]
    return found


def key_workflow_problems(document: dict[Any, Any]) -> list[str]:
    """Return the cache, trigger and checkout problems of a workflow (see the docstring)."""
    if not any(is_key_environment(name) for name in environments(document)):
        return []
    problems = []
    if "pull_request_target" in triggers(document):
        problems.append("trigger pull_request_target")
    for source in (document, *local_actions(document)):
        for step in steps(source):
            uses = str(step.get("uses", "")).split("@")[0]
            given = step.get("with") or {}
            if uses.startswith("actions/cache"):
                problems.append(f"cache: {uses}")
            if uses == "actions/setup-python" and given.get("cache"):
                problems.append("cache: actions/setup-python with cache")
            if uses == "astral-sh/setup-uv" and str(given.get("enable-cache")).lower() != "false":
                problems.append("cache: astral-sh/setup-uv without enable-cache: false")
            if uses == "actions/checkout" and PR_REF.search(str(given.get("ref", ""))):
                problems.append("checkout of a pull-request ref")
            for line in GIT_CHECKOUT.finditer(str(step.get("run", ""))):
                if PR_REF.search(line.group(0)):
                    problems.append("git checkout of a pull-request ref")
    return problems


@pytest.mark.skipif(
    (ROOT / "PKG-INFO").is_file(),
    reason="an unpacked sdist carries no .github/ (spec §14.13.6)",
)
def test_workflows_exist():
    assert {path.name for path in WORKFLOWS} >= {"ci.yml", "nightly.yml"}


@pytest.mark.parametrize("path", WORKFLOWS + ACTIONS, ids=relative)
def test_workflow_parses_and_pins_actions_by_sha(path):
    document = load(path)
    unpinned = [uses for uses in remote_uses(document) if not SHA_PIN.match(uses)]
    assert unpinned == [], "pin every remote action to a full commit SHA (D-181)"


@pytest.mark.parametrize("path", WORKFLOWS, ids=relative)
def test_workflow_declares_permissions(path):
    document = load(path)
    assert "permissions" in document
    assert triggers(document)


@pytest.mark.parametrize("path", WORKFLOWS, ids=relative)
def test_key_environments_have_no_cache_and_no_pull_request_code(path):
    assert key_workflow_problems(load(path)) == []


def test_workflow_checker_catches_violations():
    sha = "0123456789abcdef0123456789abcdef01234567"
    document = yaml.safe_load(
        f"""
on: [pull_request_target, push]
permissions: {{}}
jobs:
  score:
    environment: suite-2027-1
    steps:
      - uses: actions/checkout@{sha}  # v7
        with: {{ref: "${{{{ github.event.pull_request.head.sha }}}}"}}
      - uses: astral-sh/setup-uv@v8
      - uses: actions/cache@{sha}
      - run: git fetch origin pull/1/head && git checkout FETCH_HEAD
  other:
    uses: owner/repo/.github/workflows/x.yml@main
"""
    )
    assert remote_uses(document)[0] == "owner/repo/.github/workflows/x.yml@main"
    assert [u for u in remote_uses(document) if not SHA_PIN.match(u)] == [
        "owner/repo/.github/workflows/x.yml@main",
        "astral-sh/setup-uv@v8",
    ]
    assert key_workflow_problems(document) == [
        "trigger pull_request_target",
        "checkout of a pull-request ref",
        "cache: astral-sh/setup-uv without enable-cache: false",
        "cache: actions/cache",
        "git checkout of a pull-request ref",
    ]
    document["jobs"]["score"]["environment"] = {"name": "${{ vars.LEADERBOARD_ENV }}"}
    assert len(key_workflow_problems(document)) == 5
    document["jobs"]["score"]["environment"] = "pypi"
    assert key_workflow_problems(document) == []
