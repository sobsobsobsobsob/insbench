"""Write or check the frozen manifest of the generated data of a major version (D-177, W1).

The manifest ``tests/golden/frozen_major_<major>.json`` holds, for every task
that the golden tests build (a *cell*), the column digests of
`insbench._digest` (D-161) of:

* ``data/...``: ``task.data`` (every column of ``X``, ``policy_id``,
  ``exposure``, ``claim_count``, ``start_date``) and ``claims/<column>``, its
  claims table;
* ``truth/<column>``: ``task.truth(task.data)``;
* ``split/<kind>/{train,test}/policy_id``: the policy ids of both parts of
  ``split("random")`` and, where the golden tests use it,
  ``split("out_of_time")`` (test share 0.2);
* ``clean/...``: ``task.clean_data(task.data)`` with its claims, for a task
  with data defects;

and ``card``, the JSON digest of ``task.card().to_dict()`` without
``insbench_version`` and ``numpy_version``. Within a major version the data
of every cell must stay equal (spec §14, D-176, D-177): exact columns bit for
bit, float columns at rtol 1e-10. ``tests/test_frozen.py`` rebuilds every
cell and compares.

The cells mirror ``tests/golden/test_golden_*.py`` (5,000 policies,
``seed`` 0, ``dgp_seed`` 0-2); ``tests/test_frozen.py`` checks that the two
lists agree.

Usage::

    python tools/frozen_manifest.py             # write; refuses to overwrite
    python tools/frozen_manifest.py --check     # compare with the written manifest
    python tools/frozen_manifest.py --new-major # overwrite (only when a major version starts)

Exit status: 0 on success, 1 when ``--check`` finds a difference, 2 on a
refusal.
"""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

import insbench
from insbench import Dataset, Task, make_task
from insbench._digest import column_digest, compare_column_digest, compare_json_digest, json_digest
from insbench.config import DEFECT_KNOBS, MISSING_MECHANISMS

SCHEMA = "insbench.frozen/1"
"""Schema of the manifest file."""
WRITTEN_FROM = "9b877de (v0.4 data)"
"""The commit whose data the manifest of major 1 records: the v0.4 merge (D-177)."""
ROOT = Path(__file__).resolve().parent.parent
"""The repository root."""
N_POLICIES = 5_000
"""Policies of every golden task."""
SEED = 0
"""Sample seed of every golden task."""
TEST_SIZE = 0.2
"""Test share of every recorded split."""
DESCRIPTION = "Write or check the frozen manifest of the generated data (D-177)."
"""Help text of the command line."""
VERSION_FIELDS = ("insbench_version", "numpy_version")
"""Card fields left out of the card digest: provenance, not data (DF §2.4.5)."""
FROZEN_SCHEMA_VERSION = 4
"""The card schema of the manifest of major 1; later cards are mapped back to it (D-193)."""
DRIFT = {"covariate_drift": 1.0, "concept_drift": 1.0, "inflation": 0.1}
"""Knobs of the drift timeline snapshots (``tests/golden/test_golden_timeline.py``)."""


class Cell(NamedTuple):
    """One task of the golden tests."""

    label: str
    """Name of the cell in the manifest."""
    level: int
    dgp_seed: int
    overrides: dict[str, Any]
    """Knob overrides on the level preset."""
    splits: tuple[str, ...]
    """Kinds of split whose policy ids are recorded."""
    sources: tuple[str, ...]
    """Golden files (stems) written from this task."""


def _default_cells() -> list[Cell]:
    cells = []
    for level in range(5):
        for dgp_seed in range(3):
            sources = [f"world_l{level}_d{dgp_seed}", f"severity_l{level}_d{dgp_seed}"]
            splits = ["random"]
            if level == 4:
                sources.append(f"corruption_l4_d{dgp_seed}")
            if level in (0, 2, 3) and dgp_seed == 0:
                sources.append(f"timeline_l{level}_default")
                splits.append("out_of_time")
            cells.append(
                Cell(f"l{level}_d{dgp_seed}", level, dgp_seed, {}, tuple(splits), tuple(sources))
            )
    return cells


def _override_cells() -> list[Cell]:
    severity: dict[str, tuple[int, dict[str, Any]]] = {
        "severity_lognormal_tail": (
            1,
            {
                "severity_family": "lognormal",
                "tail_prob": 0.05,
                "tail_alpha": 2.5,
                "freq_sev_dependence": 0.5,
                "frailty_var": 0.5,
            },
        ),
        "severity_gamma_tail": (
            2,
            {
                "severity_family": "gamma",
                "tail_prob": 0.05,
                "tail_alpha": 2.2,
                "freq_sev_dependence": -0.5,
            },
        ),
        "severity_targets": (0, {"target_sev": 750.0, "sev_signal_strength": 1.2}),
    }
    cells = [
        Cell(name, level, 0, overrides, ("random",), (name,))
        for name, (level, overrides) in severity.items()
    ]
    for mechanism in MISSING_MECHANISMS:
        name = f"missing_l3_{mechanism.lower()}"
        overrides = {"missing_rate": 0.2, "missing_mechanism": mechanism}
        cells.append(Cell(name, 3, 0, overrides, ("random",), (name,)))
    cells += [
        Cell("errors_l3", 3, 0, {"error_rate": 0.3}, ("random",), ("errors_l3",)),
        Cell(
            "duplicates_l2",
            2,
            0,
            {"duplicate_rate": 0.3, "error_rate": 0.05, "missing_rate": 0.1},
            ("random",),
            ("duplicates_l2",),
        ),
        Cell("exposure_l2", 2, 0, {"exposure_error_rate": 0.3}, ("random",), ("exposure_l2",)),
    ]
    for level in (0, 2, 3):
        name = f"timeline_l{level}_drift"
        cells.append(Cell(name, level, 0, dict(DRIFT), ("random", "out_of_time"), (name,)))
    return cells


CELLS: tuple[Cell, ...] = (*_default_cells(), *_override_cells())
"""Every task of the golden tests, once (27 cells)."""


def build_task(cell: Cell) -> Task:
    """Return the task of a cell."""
    overrides = dict(cell.overrides) or None
    return make_task(
        cell.level, n_policies=N_POLICIES, dgp_seed=cell.dgp_seed, seed=SEED, overrides=overrides
    )


def _dataset_columns(prefix: str, data: Dataset, claims: str) -> dict[str, Any]:
    columns: dict[str, Any] = {f"{prefix}/X/{name}": values for name, values in data.X.items()}
    columns[f"{prefix}/policy_id"] = data.policy_id
    columns[f"{prefix}/exposure"] = data.exposure
    columns[f"{prefix}/claim_count"] = data.claim_count
    if data.start_date is not None:
        columns[f"{prefix}/start_date"] = data.start_date
    if data.claims is not None:
        for name, values in data.claims.items():
            columns[f"{claims}/{name}"] = values
    return columns


def cell_columns(task: Task, cell: Cell) -> dict[str, Any]:
    """Return the recorded columns of a cell, by name (see the module docstring)."""
    data = task.data
    # The claims table sits beside the policy columns, as in the golden files.
    columns = _dataset_columns("data", data, "claims")
    for name, values in task.truth(data).items():
        columns[f"truth/{name}"] = values
    for kind in cell.splits:
        train, test = task.split(kind, TEST_SIZE)
        columns[f"split/{kind}/train/policy_id"] = train.policy_id
        columns[f"split/{kind}/test/policy_id"] = test.policy_id
    if any(task.knobs[knob] for knob in DEFECT_KNOBS):
        columns.update(_dataset_columns("clean", task.clean_data(data), "clean/claims"))
    return columns


def card_document(task: Task) -> dict[str, Any]:
    """Return ``task.card().to_dict()`` without the version fields, mapped back to schema 4.

    The mapping of D-193: the knob ``world_structure`` of v1.0 is dropped where it has
    its default ``"narrow"`` (at ``/knobs`` and ``/world/knobs``), and ``schema_version``
    is set to 4, so the card of a narrow task is compared with the card that the manifest
    of major 1 recorded.
    """
    document = task.card().to_dict()
    for name in VERSION_FIELDS:
        document.pop(name)
    for knobs in (document["knobs"], document["world"]["knobs"]):
        if knobs.get("world_structure") == "narrow":
            del knobs["world_structure"]
    document["schema_version"] = FROZEN_SCHEMA_VERSION
    return document


def cell_record(cell: Cell) -> dict[str, Any]:
    """Build the task of a cell and return its manifest entry."""
    task = build_task(cell)
    return {
        "cell": cell.label,
        "level": cell.level,
        "n_policies": N_POLICIES,
        "dgp_seed": cell.dgp_seed,
        "seed": SEED,
        "overrides": dict(cell.overrides),
        "splits": list(cell.splits),
        "sources": list(cell.sources),
        "columns": {name: column_digest(v) for name, v in cell_columns(task, cell).items()},
        "card": json_digest(card_document(task)),
    }


def compare_records(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> list[str]:
    """List the differences between two entries of one cell (empty if they match).

    Lines name the cell field or column and never show a data value.
    """
    problems = []
    for key in ("cell", "level", "n_policies", "dgp_seed", "seed", "overrides", "splits"):
        if expected.get(key) != actual.get(key):
            problems.append(f"{key}: differs")
    mine, theirs = expected["columns"], actual["columns"]
    missing = sorted(set(mine) - set(theirs))
    extra = sorted(set(theirs) - set(mine))
    if missing:
        problems.append(f"columns missing: {missing}")
    if extra:
        problems.append(f"unexpected columns: {extra}")
    for name in sorted(set(mine) & set(theirs)):
        problems += [f"{name}: {line}" for line in compare_column_digest(mine[name], theirs[name])]
    problems += [f"card: {line}" for line in compare_json_digest(expected["card"], actual["card"])]
    return problems


def major() -> int:
    """Return the major version of the running insbench."""
    return int(insbench.__version__.split(".")[0])


def manifest_path(number: int | None = None) -> Path:
    """Return the path of the manifest of a major version (the running one by default)."""
    return ROOT / "tests" / "golden" / f"frozen_major_{major() if number is None else number}.json"


def build_manifest() -> dict[str, Any]:
    """Return the manifest of the running code: header and one entry per cell."""
    return {
        "schema": SCHEMA,
        "major": major(),
        "written_from": WRITTEN_FROM,
        "cells": [cell_record(cell) for cell in CELLS],
    }


def _compact(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def render(manifest: Mapping[str, Any]) -> str:
    """Serialise a manifest with one line per column, so that a diff names the column."""
    lines = ["{"]
    for key in ("schema", "major", "written_from"):
        lines.append(f" {json.dumps(key)}: {json.dumps(manifest[key])},")
    lines.append(' "cells": [')
    cells = manifest["cells"]
    for index, cell in enumerate(cells):
        lines.append("  {")
        for key, value in cell.items():
            if key == "columns":
                continue
            lines.append(f"   {json.dumps(key)}: {_compact(value)},")
        names = list(cell["columns"])
        lines.append('   "columns": {')
        for position, name in enumerate(names):
            comma = "," if position < len(names) - 1 else ""
            digest = _compact(cell["columns"][name])
            lines.append(f"    {json.dumps(name)}: {digest}{comma}")
        lines.append("   }")
        lines.append("  }" + ("," if index < len(cells) - 1 else ""))
    lines += [" ]", "}", ""]
    return "\n".join(lines)


def read_manifest(path: Path) -> dict[str, Any]:
    """Read a manifest and check its header."""
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != SCHEMA:
        raise ValueError(f"{path.name}: schema {document.get('schema')!r} is not {SCHEMA!r}")
    return document


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line (see the module docstring)."""
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--out", type=Path, default=None, help="manifest path (default: major)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare with the written manifest")
    mode.add_argument(
        "--new-major", action="store_true", help="overwrite an existing manifest (new major)"
    )
    args = parser.parse_args(argv)
    path: Path = manifest_path() if args.out is None else args.out
    if args.check:
        expected = {cell["cell"]: cell for cell in read_manifest(path)["cells"]}
        failed = False
        for cell in CELLS:
            if cell.label not in expected:
                print(f"{cell.label}: not in {path.name}")
                failed = True
                continue
            for line in compare_records(expected[cell.label], cell_record(cell)):
                print(f"{cell.label}: {line}")
                failed = True
        print("differences found" if failed else f"{len(CELLS)} cells match {path.name}")
        return 1 if failed else 0
    if path.exists() and not args.new_major:
        print(
            f"refused: {path} exists; the data of a major version are frozen (D-177). "
            "Overwrite only when a new major version starts: --new-major",
            file=sys.stderr,
        )
        return 2
    manifest = build_manifest()
    path.write_text(render(manifest), encoding="utf-8")
    columns = sum(len(cell["columns"]) for cell in manifest["cells"])
    print(f"wrote {path}: {len(CELLS)} cells, {columns} columns (numpy {np.__version__})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
