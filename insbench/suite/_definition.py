"""Suite definitions: the frozen task lists of the suites (internal; spec §14.4).

A *suite* is a frozen list of tasks, stored as
``insbench/suite/data/<suite>/definition.json`` (schema
``insbench.suite.definition/1``). `get_suite` loads and validates one;
`TaskSpec` describes one task (its cell, level, split and, for an open task,
its seeds; for a hidden task the recorded hash of its descriptor), and
`open_task` rebuilds an open task with `insbench.make_task`.

Validation messages are ``"definition of <suite>: <problem>"`` and never show
a key or a value of a hidden task.
"""

import difflib
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from insbench.config import KNOB_NAMES, resolve_knobs
from insbench.suite._keys import PRACTICE_KEY, descriptor_sha256, key_commitment
from insbench.suite._manifest import SuiteMismatch

__all__ = [
    "DEFINITION_SCHEMA",
    "OPEN_SEED_BLOCKS",
    "SAMPLE_STREAMS",
    "SuiteDefinition",
    "TaskSpec",
    "get_suite",
    "list_suites",
    "load_definition",
]

DEFINITION_SCHEMA: Final = "insbench.suite.definition/1"
"""The schema string of a definition."""
OPEN_SEED_BLOCKS: Final[Mapping[str, tuple[int, int]]] = MappingProxyType(
    {
        "suite-2027.1": (27_100_000, 27_199_999),
        "suite-practice": (27_900_000, 27_949_999),
        "suite-tiny": (27_950_000, 27_999_999),
    }
)
"""The seed block of the open tasks of each suite, bounds included (D-157)."""
SAMPLE_STREAMS: Final[Mapping[str, str]] = MappingProxyType(
    {"hidden": "hmac-sha256-v1", "open": "plain"}
)
"""The sample streams by visibility, fixed in schema 1 (D-160)."""
VISIBILITIES: Final = ("open", "hidden")
SPLIT_KINDS: Final = ("random", "out_of_time")

_TOP_KEYS: Final = frozenset(
    {
        "build",
        "cells",
        "generator",
        "key_commitment",
        "knob_names",
        "n_policies",
        "practice",
        "sample_streams",
        "schema",
        "suite",
        "targets",
        "tasks",
        "test_size",
    }
)
_CELL_KEYS: Final = frozenset(
    {"cell", "index", "level", "n_hidden", "n_open", "overrides", "split"}
)
_OPEN_TASK_KEYS: Final = frozenset({"cell", "dgp_seed", "seed", "task", "visibility", "world"})
_HIDDEN_TASK_KEYS: Final = frozenset({"cell", "descriptor_sha256", "task", "visibility", "world"})
_SUITE_NAME: Final = re.compile(r"suite-[a-z0-9][a-z0-9.]*")
_CELL_LABEL: Final = re.compile(r"[A-Z][A-Z0-9]{0,7}")
_HEX64: Final = re.compile(r"[0-9a-f]{64}")
_TEST_SIZE: Final = re.compile(r"0\.[0-9]*[1-9]")
_MAX_JSON_INTEGER: Final = 2**53
_DATA: Final = "data"


def _read_only(mapping: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType(dict(mapping))


@dataclass(frozen=True)
class TaskSpec:
    """One task of a suite (spec §14.4). Provisional (spec §14).

    A task is one world of a cell: one ``dgp_seed``, one sample seed, one
    split of one size. An open task publishes its seeds, its truth and its
    test labels; a hidden task publishes the training part and the
    unlabelled test part only, and its seeds derive from the suite's key.

    Attributes
    ----------
    suite : str
        The suite name.
    task : str
        The label, for example ``"L2-H03"``.
    cell : str
        The cell label, for example ``"L2"``.
    world : str
        The world label, for example ``"H03"``.
    visibility : str
        ``"open"`` or ``"hidden"``.
    level : int
        The level of the cell.
    split_kind : str
        ``"random"`` or ``"out_of_time"``.
    test_size : str
        The test share as a decimal string, ``"0.2"``.
    n_policies : int
        Policies of the task.
    overrides : mapping
        The cell's knob overrides, read-only.
    targets : tuple of str
        The scored targets.
    sample_streams : str
        ``"plain"`` (open) or ``"hmac-sha256-v1"`` (hidden).
    knob_names : tuple of str
        The knobs bound into the descriptor.
    build : int
        The build number of the definition.
    generator : str
        The declared insbench version of the builder.
    dgp_seed, seed : int or None
        The seeds of an open task; ``None`` for a hidden task.
    descriptor_sha256 : str or None
        The recorded descriptor hash of a hidden task; ``None`` for an open
        task.
    """

    suite: str
    task: str
    cell: str
    world: str
    visibility: str
    level: int
    split_kind: str
    test_size: str
    n_policies: int
    overrides: Mapping[str, object] = field(hash=False)  # a mapping proxy has no hash
    targets: tuple[str, ...]
    sample_streams: str
    knob_names: tuple[str, ...]
    build: int
    generator: str
    dgp_seed: int | None
    seed: int | None
    descriptor_sha256: str | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "overrides", _read_only(self.overrides))

    def __getstate__(self) -> dict[str, Any]:
        """Return the fields for pickle and copy, which cannot handle a mapping proxy."""
        return {**self.__dict__, "overrides": dict(self.overrides)}

    def __setstate__(self, state: Mapping[str, Any]) -> None:
        """Restore the fields, with read-only overrides."""
        self.__dict__.update(state)
        self.__dict__["overrides"] = _read_only(state["overrides"])

    def knobs(self) -> dict[str, object]:
        """Return the resolved knobs of the task, restricted to `knob_names`.

        Returns
        -------
        dict
            ``resolve_knobs(level, overrides).to_dict()`` restricted to the
            names of `knob_names`, in that order.

        Raises
        ------
        SuiteMismatch
            Of kind ``"descriptor"`` when a name of `knob_names` is not a knob
            of the running insbench.
        """
        if any(name not in KNOB_NAMES for name in self.knob_names):
            raise SuiteMismatch(self.task, "descriptor")
        resolved = resolve_knobs(self.level, dict(self.overrides)).to_dict()
        return {name: resolved[name] for name in self.knob_names}

    def descriptor(self) -> dict[str, object]:
        """Return the descriptor of the task (spec §14.5.2).

        Returns
        -------
        dict
            ``build``, ``generator`` (the recorded values), ``knobs_sha256``
            (of the canonical JSON of `knobs`), ``level``, ``n_policies``,
            ``sample_streams``, ``split`` (``kind`` and ``test_size``), ``suite``
            and ``task``.
        """
        return {
            "build": self.build,
            "generator": self.generator,
            "knobs_sha256": descriptor_sha256(self.knobs()),
            "level": self.level,
            "n_policies": self.n_policies,
            "sample_streams": self.sample_streams,
            "split": {"kind": self.split_kind, "test_size": self.test_size},
            "suite": self.suite,
            "task": self.task,
        }


@dataclass(frozen=True)
class SuiteDefinition:
    """A suite: its fixed parameters and its tasks (spec §14.4.1). Provisional (spec §14).

    Attributes
    ----------
    suite : str
        The suite name.
    practice : bool
        True for a practice suite (the public practice key only).
    n_policies : int
        Policies per task.
    test_size : str
        The test share as a decimal string.
    targets : tuple of str
        The scored targets.
    knob_names : tuple of str
        The knobs bound into the descriptors.
    build : int
        The build number.
    generator : str
        The declared insbench version of the builder.
    key_commitment : str or None
        The commitment of the suite's key, or ``None`` before it exists.
    cells : tuple of str
        The cell labels, in index order.
    tasks : tuple of TaskSpec
        The tasks, in definition order.
    """

    suite: str
    practice: bool
    n_policies: int
    test_size: str
    targets: tuple[str, ...]
    knob_names: tuple[str, ...]
    build: int
    generator: str
    key_commitment: str | None
    cells: tuple[str, ...]
    tasks: tuple[TaskSpec, ...]

    def task(self, label: str) -> TaskSpec:
        """Return the task with the given label.

        Raises
        ------
        ValueError
            If the suite has no such task.
        """
        for spec in self.tasks:
            if spec.task == label:
                return spec
        raise ValueError(f"unknown task {label!r} in {self.suite}")

    def select(
        self, *, cell: str | None = None, visibility: str | None = None
    ) -> tuple[TaskSpec, ...]:
        """Return the tasks of a cell and/or a visibility, in definition order.

        ``None`` means any value.

        Raises
        ------
        ValueError
            If `visibility` is not ``"open"``, ``"hidden"`` or None.
        """
        if visibility is not None and visibility not in VISIBILITIES:
            raise ValueError(f"visibility must be 'open', 'hidden' or None, got {visibility!r}")
        return tuple(
            spec
            for spec in self.tasks
            if (cell is None or spec.cell == cell)
            and (visibility is None or spec.visibility == visibility)
        )


def _problem(suite: object, text: str) -> ValueError:
    return ValueError(f"definition of {suite}: {text}")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_definition(document: object, directory: str | None = None) -> SuiteDefinition:
    """Validate a parsed ``definition.json`` and return the definition (spec §14.4.1).

    Parameters
    ----------
    document : object
        The parsed JSON.
    directory : str or None
        The name of the directory that holds the file; the suite name must
        equal it. ``None`` skips that rule.

    Returns
    -------
    SuiteDefinition

    Raises
    ------
    ValueError
        ``"definition of <suite>: <problem>"`` for the first broken rule.
    """
    if not isinstance(document, Mapping):
        raise _problem(directory, "not a JSON object")
    suite = document.get("suite")
    name = suite if isinstance(suite, str) else directory
    if document.get("schema") != DEFINITION_SCHEMA:
        raise _problem(name, f"the schema must be {DEFINITION_SCHEMA!r}")
    keys = set(document)
    if keys != _TOP_KEYS:
        missing, unknown = sorted(_TOP_KEYS - keys), sorted(keys - _TOP_KEYS)
        raise _problem(name, f"top-level keys differ (missing: {missing}; unknown: {unknown})")
    if not isinstance(suite, str) or _SUITE_NAME.fullmatch(suite) is None:
        raise _problem(name, "the suite name must match ^suite-[a-z0-9][a-z0-9.]*$")
    if directory is not None and suite != directory:
        raise _problem(suite, f"the suite name differs from its directory {directory!r}")
    practice = document["practice"]
    if not isinstance(practice, bool):
        raise _problem(suite, "practice must be true or false")
    n_policies = document["n_policies"]
    if not _is_int(n_policies) or n_policies < 2:
        raise _problem(suite, "n_policies must be an integer of at least 2")
    test_size = document["test_size"]
    if not isinstance(test_size, str) or _TEST_SIZE.fullmatch(test_size) is None:
        raise _problem(suite, "test_size must be a decimal string such as '0.2'")
    targets = document["targets"]
    if targets != ["frequency", "severity", "pure_premium"]:
        raise _problem(suite, "targets must be ['frequency', 'severity', 'pure_premium']")
    knob_names = document["knob_names"]
    if (
        not isinstance(knob_names, list)
        or not knob_names
        or not all(isinstance(knob, str) for knob in knob_names)
    ):
        raise _problem(suite, "knob_names must be a non-empty list of names")
    if len(set(knob_names)) != len(knob_names):
        raise _problem(suite, "knob_names repeats a name")
    build = document["build"]
    if not _is_int(build) or build < 1:
        raise _problem(suite, "build must be a positive integer")
    generator = document["generator"]
    if not isinstance(generator, str) or not generator:
        raise _problem(suite, "generator must be a version string")
    commitment = document["key_commitment"]
    if commitment is not None and (
        not isinstance(commitment, str) or _HEX64.fullmatch(commitment) is None
    ):
        raise _problem(suite, "key_commitment must be 64 lower-case hex or null")
    if practice != (commitment == key_commitment(PRACTICE_KEY, suite)):
        raise _problem(
            suite, "practice must be true exactly when key_commitment is that of the practice key"
        )
    if document["sample_streams"] != dict(SAMPLE_STREAMS):
        raise _problem(
            suite, "sample_streams must be {'hidden': 'hmac-sha256-v1', 'open': 'plain'}"
        )
    cells = _parse_cells(suite, document["cells"], knob_names)
    tasks = _parse_tasks(suite, document["tasks"], cells)
    common: dict[str, Any] = {
        "suite": suite,
        "test_size": test_size,
        "n_policies": n_policies,
        "targets": tuple(targets),
        "knob_names": tuple(knob_names),
        "build": build,
        "generator": generator,
    }
    specs = []
    for entry in tasks:
        cell = cells[entry["cell"]]
        visibility = entry["visibility"]
        specs.append(
            TaskSpec(
                task=entry["task"],
                cell=entry["cell"],
                world=entry["world"],
                visibility=visibility,
                level=cell["level"],
                split_kind=cell["split"],
                overrides=cell["overrides"],
                sample_streams=SAMPLE_STREAMS[visibility],
                dgp_seed=entry.get("dgp_seed"),
                seed=entry.get("seed"),
                descriptor_sha256=entry.get("descriptor_sha256"),
                **common,
            )
        )
    return SuiteDefinition(
        suite=suite,
        practice=practice,
        n_policies=n_policies,
        test_size=test_size,
        targets=tuple(targets),
        knob_names=tuple(knob_names),
        build=build,
        generator=generator,
        key_commitment=commitment,
        cells=tuple(cells),
        tasks=tuple(specs),
    )


def _parse_cells(suite: str, cells: object, knob_names: list[str]) -> dict[str, dict[str, Any]]:
    if not isinstance(cells, list) or not cells:
        raise _problem(suite, "cells must be a non-empty list")
    parsed: dict[str, dict[str, Any]] = {}
    for position, cell in enumerate(cells):
        if not isinstance(cell, Mapping) or set(cell) != _CELL_KEYS:
            raise _problem(suite, f"cell {position}: the keys of a cell differ")
        label = cell["cell"]
        if not isinstance(label, str) or _CELL_LABEL.fullmatch(label) is None:
            raise _problem(suite, f"cell {position}: the label must match ^[A-Z][A-Z0-9]{{0,7}}$")
        if label in parsed:
            raise _problem(suite, f"cell {label} occurs twice")
        if cell["index"] != position or not _is_int(cell["index"]):
            raise _problem(suite, f"cell {label}: index must equal its position {position}")
        if not _is_int(cell["level"]):
            raise _problem(suite, f"cell {label}: level must be an integer")
        if cell["split"] not in SPLIT_KINDS:
            raise _problem(suite, f"cell {label}: split must be 'random' or 'out_of_time'")
        overrides = cell["overrides"]
        if not isinstance(overrides, Mapping):
            raise _problem(suite, f"cell {label}: overrides must be an object")
        outside = sorted(key for key in overrides if key not in knob_names)
        if outside:
            raise _problem(suite, f"cell {label}: overrides outside knob_names: {outside}")
        for count in ("n_open", "n_hidden"):
            if not _is_int(cell[count]) or cell[count] < 0 or cell[count] > 99:
                raise _problem(suite, f"cell {label}: {count} must be an integer in 0..99")
        parsed[label] = dict(cell)
    return parsed


def _parse_tasks(
    suite: str, tasks: object, cells: Mapping[str, Mapping[str, Any]]
) -> list[Mapping[str, Any]]:
    if not isinstance(tasks, list):
        raise _problem(suite, "tasks must be a list")
    block = OPEN_SEED_BLOCKS.get(suite)
    expected = [
        (label, visibility, f"{letter}{world:02d}")
        for label, cell in cells.items()
        for visibility, letter, count in (
            ("open", "O", cell["n_open"]),
            ("hidden", "H", cell["n_hidden"]),
        )
        for world in range(1, count + 1)
    ]
    seen_labels: set[str] = set()
    seen_seeds: set[int] = set()
    for position, entry in enumerate(tasks):
        if not isinstance(entry, Mapping):
            raise _problem(suite, f"task {position}: not an object")
        label = entry.get("task")
        if not isinstance(label, str):
            raise _problem(suite, f"task {position}: the label must be a string")
        if label in seen_labels:
            raise _problem(suite, f"task {label} occurs twice")
        seen_labels.add(label)
        visibility = entry.get("visibility")
        if visibility not in VISIBILITIES:
            raise _problem(suite, f"task {label}: visibility must be 'open' or 'hidden'")
        wanted_keys = _OPEN_TASK_KEYS if visibility == "open" else _HIDDEN_TASK_KEYS
        if set(entry) != wanted_keys:
            raise _problem(
                suite,
                f"task {label}: an open task has both seeds and no descriptor_sha256, a hidden "
                "task the reverse",
            )
        if label != f"{entry['cell']}-{entry['world']}":
            raise _problem(suite, f"task {label}: the label must be <cell>-<world>")
        if visibility == "open":
            for field in ("dgp_seed", "seed"):
                value = entry[field]
                if not _is_int(value) or not 0 <= value < _MAX_JSON_INTEGER:
                    raise _problem(suite, f"task {label}: {field} must be an integer in [0, 2^53)")
                if block is None or not block[0] <= value <= block[1]:
                    raise _problem(suite, f"task {label}: {field} lies outside the suite's block")
                if value in seen_seeds:
                    raise _problem(suite, f"task {label}: a seed value occurs twice in the suite")
                seen_seeds.add(value)
        else:
            digest = entry["descriptor_sha256"]
            if not isinstance(digest, str) or _HEX64.fullmatch(digest) is None:
                raise _problem(suite, f"task {label}: descriptor_sha256 must be 64 lower-case hex")
    actual = [(entry["cell"], entry["visibility"], entry["world"]) for entry in tasks]
    if actual != expected:
        raise _problem(
            suite,
            "the tasks must be, per cell in cell order, exactly n_open open tasks O01... and "
            "n_hidden hidden tasks H01..., in this order",
        )
    return list(tasks)


def load_definition(path: str | os.PathLike[str]) -> SuiteDefinition:
    """Read and validate a ``definition.json`` file (spec §14.4.1).

    Parameters
    ----------
    path : str or os.PathLike
        The file; the suite name must equal the name of its directory.

    Returns
    -------
    SuiteDefinition

    Raises
    ------
    ValueError
        If the file is not valid JSON or breaks a rule of the schema.
    """
    location = Path(path)
    directory = location.parent.name
    try:
        document = json.loads(location.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        raise _problem(directory, "not valid JSON") from None
    return parse_definition(document, directory)


def definition_text(document: Mapping[str, Any]) -> str:
    """Return the text of a definition: indented JSON, sorted keys, ASCII, a final newline."""
    return json.dumps(document, indent=1, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"


def list_suites() -> tuple[str, ...]:
    """Return the names of the suites in the package data, sorted. Provisional (spec §14).

    Returns
    -------
    tuple of str
        The directories of ``insbench/suite/data/`` that hold a
        ``definition.json``.

    Examples
    --------
    >>> from insbench.suite import list_suites
    >>> "suite-tiny" in list_suites()
    True
    """
    data = resources.files("insbench.suite").joinpath(_DATA)
    if not data.is_dir():
        return ()
    return tuple(
        sorted(
            entry.name
            for entry in data.iterdir()
            if entry.is_dir() and entry.joinpath("definition.json").is_file()
        )
    )


def get_suite(name: str = "suite-2027.1") -> SuiteDefinition:
    """Return a suite definition from the package data. Provisional (spec §14).

    Parameters
    ----------
    name : str, default "suite-2027.1"
        The suite name.

    Returns
    -------
    SuiteDefinition

    Raises
    ------
    ValueError
        For an unknown name (the message lists the suites and the closest
        name) or a definition that breaks a rule of the schema.

    Examples
    --------
    >>> from insbench.suite import get_suite
    >>> tiny = get_suite("suite-tiny")
    >>> tiny.n_policies, len(tiny.tasks), tiny.task("L2-O01").level
    (2000, 12, 2)
    """
    suites = list_suites()
    if not isinstance(name, str) or name not in suites:
        available = ", ".join(repr(suite) for suite in suites)
        hint = ""
        if isinstance(name, str) and suites:
            closest = max(
                suites, key=lambda candidate: difflib.SequenceMatcher(None, name, candidate).ratio()
            )
            hint = f" (did you mean {closest!r}?)"
        raise ValueError(f"unknown suite {name!r}; available: {available}{hint}")
    entry = resources.files("insbench.suite").joinpath(_DATA, name, "definition.json")
    try:
        document = json.loads(entry.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        raise _problem(name, "not valid JSON") from None
    return parse_definition(document, name)
