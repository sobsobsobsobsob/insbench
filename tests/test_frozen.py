"""The data of major version 1 are frozen (D-177, W1 of spec §14.14; invariant 1).

``tests/golden/frozen_major_1.json`` holds the column digests (D-161,
`insbench._digest`) of every task of the golden tests, written by
``tools/frozen_manifest.py`` from the v0.4 data (9b877de). Each cell is
rebuilt here and compared: exact columns bit for bit, float columns at rtol
1e-10, the card without its version fields. The digest itself is tested at the
end of the module.
"""

import copy
import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import insbench
from insbench._digest import (
    canonical_bytes,
    column_digest,
    compare_column_digest,
    compare_json_digest,
    exact_digest,
    float_digest,
    json_digest,
    row_weights,
)
from tests.golden import (
    test_golden_corruption,
    test_golden_severity,
    test_golden_timeline,
    test_golden_worlds,
)

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("frozen_manifest", ROOT / "tools/frozen_manifest.py")
assert _spec is not None
assert _spec.loader is not None
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

MANIFEST_PATH = ROOT / "tests" / "golden" / "frozen_major_1.json"
MANIFEST: dict[str, Any] = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
RECORDS = {record["cell"]: record for record in MANIFEST["cells"]}
PROBLEM = re.compile(r"^[a-z0-9_/]+: [a-zA-Z0-9 .,*\-]+$")
"""The form of a digest problem: a field name and fixed text, never a data value."""


# --- the manifest ------------------------------------------------------------------------


def test_header():
    assert MANIFEST["schema"] == "insbench.frozen/1"
    assert MANIFEST["major"] == 1 == int(insbench.__version__.split(".")[0])
    assert MANIFEST["written_from"] == "9b877de (v0.4 data)"


def test_file_is_the_rendering_of_the_tool():
    # The committed bytes are exactly what the tool writes (a hand edit would show here).
    assert tool.render(MANIFEST) == MANIFEST_PATH.read_text(encoding="utf-8")


def test_manifest_lists_every_cell_once():
    labels = [record["cell"] for record in MANIFEST["cells"]]
    assert labels == [cell.label for cell in tool.CELLS]
    assert len(set(labels)) == len(labels) == 27


@pytest.mark.parametrize("cell", tool.CELLS, ids=lambda cell: cell.label)
def test_cell_is_unchanged(cell):
    problems = tool.compare_records(RECORDS[cell.label], tool.cell_record(cell))
    assert problems == [], f"cell {cell.label} changed (invariant 1, D-177):\n" + "\n".join(
        problems
    )


def _key(level: int, dgp_seed: int, seed: int, n_policies: int, overrides: Any) -> tuple:
    return level, dgp_seed, seed, n_policies, json.dumps(dict(overrides or {}), sort_keys=True)


def test_cells_are_the_tasks_of_the_golden_tests():
    w, s, c, t = (
        test_golden_worlds,
        test_golden_severity,
        test_golden_corruption,
        test_golden_timeline,
    )
    golden = set()
    for level in (*w.LEVELS, *w.LEVELS_V03, *w.LEVELS_V04):
        golden |= {_key(level, d, w.SEED, w.N_POLICIES, {}) for d in w.DGP_SEEDS}
    for level in (*s.LEVELS, 3, *s.LEVELS_V04):
        golden |= {_key(level, d, s.SEED, s.N_POLICIES, {}) for d in s.DGP_SEEDS}
    golden |= {_key(lv, 0, s.SEED, s.N_POLICIES, o) for lv, o in s.KNOB_CASES.values()}
    for mechanism in tool.MISSING_MECHANISMS:
        overrides = {**c.MISSING, "missing_mechanism": mechanism}
        golden.add(_key(3, c.DGP_SEED, c.SEED, c.N_POLICIES, overrides))
    golden.add(_key(3, c.DGP_SEED, c.SEED, c.N_POLICIES, c.ERRORS))
    golden.add(_key(2, c.DGP_SEED, c.SEED, c.N_POLICIES, c.DUPLICATES))
    golden.add(_key(2, c.DGP_SEED, c.SEED, c.N_POLICIES, c.EXPOSURE))
    for level in c.LEVELS_V04:
        golden |= {_key(level, d, c.SEED, c.N_POLICIES, {}) for d in c.DGP_SEEDS_V04}
    out_of_time = set()
    for level in t.LEVELS:
        for overrides in ({}, t.DRIFT):
            key = _key(level, t.DGP_SEED, t.SEED, t.N_POLICIES, overrides)
            golden.add(key)
            out_of_time.add(key)
    cells = {
        _key(x.level, x.dgp_seed, tool.SEED, tool.N_POLICIES, x.overrides): x for x in tool.CELLS
    }
    assert set(cells) == golden
    assert len(cells) == len(tool.CELLS)
    assert {key for key, x in cells.items() if "out_of_time" in x.splits} == out_of_time
    assert tool.TEST_SIZE == t.TEST_SIZE


def test_tool_refuses_to_overwrite(tmp_path, capsys):
    path = tmp_path / "frozen_major_1.json"
    path.write_text("{}", encoding="utf-8")
    assert tool.main(["--out", str(path)]) == 2
    assert path.read_text(encoding="utf-8") == "{}"
    assert "--new-major" in capsys.readouterr().err


def test_records_differ_by_field():
    record = RECORDS["severity_targets"]
    other = copy.deepcopy(record)
    other["seed"] = 1
    other["columns"].pop("data/exposure")
    other["columns"]["data/extra"] = other["columns"]["data/policy_id"]
    other["card"]["skeleton_sha256"] = "0" * 64
    problems = tool.compare_records(record, other)
    assert problems == [
        "seed: differs",
        "columns missing: ['data/exposure']",
        "unexpected columns: ['data/extra']",
        "card: skeleton_sha256: keys or non-float values differ",
    ]


# --- the comparison detects a change ------------------------------------------------------


@pytest.fixture(scope="module")
def severity_targets() -> dict[str, Any]:
    """The recorded columns of the cheapest cell, rebuilt."""
    cell = next(cell for cell in tool.CELLS if cell.label == "severity_targets")
    return tool.cell_columns(tool.build_task(cell), cell)


@pytest.mark.parametrize("name", ["data/claim_count", "data/X/area", "data/exposure"])
def test_one_changed_value_is_detected(severity_targets, name):
    expected = copy.deepcopy(RECORDS["severity_targets"]["columns"][name])
    values = severity_targets[name]
    assert compare_column_digest(expected, column_digest(values)) == []
    if isinstance(values, pd.Series) and isinstance(values.dtype, pd.CategoricalDtype):
        changed = values.astype(str).to_numpy(copy=True)
        changed[17] = next(v for v in values.cat.categories if v != changed[17])
    else:
        changed = np.array(values, copy=True)
        changed[17] = changed[17] + 1
    problems = compare_column_digest(expected, column_digest(changed))
    assert problems
    assert all(PROBLEM.match(line) for line in problems), problems


def test_a_permutation_of_a_float_column_is_detected(severity_targets):
    expected = RECORDS["severity_targets"]["columns"]["truth/lambda_true"]
    values = np.asarray(severity_targets["truth/lambda_true"])
    order = np.arange(values.size)
    order[[3, 4000]] = order[[4000, 3]]
    assert values[3] != values[4000]
    problems = compare_column_digest(expected, column_digest(values[order]))
    # Sum, moments, minimum and maximum do not see the order; the weighted sum does.
    assert problems == ["wsum: differs beyond 1e-10 * abssum"]


def test_a_changed_card_float_is_detected():
    task = tool.build_task(next(cell for cell in tool.CELLS if cell.label == "severity_targets"))
    document = tool.card_document(task)
    expected = RECORDS["severity_targets"]["card"]
    assert compare_json_digest(expected, json_digest(document)) == []
    assert "insbench_version" not in document
    assert "numpy_version" not in document
    document["knobs"]["target_sev"] = 751.0
    problems = compare_json_digest(expected, json_digest(document))
    assert problems
    assert all(line.startswith("floats/") for line in problems)


def test_the_card_is_compared_as_it_is_written():
    # The cards of insbench 1.0 have the layout of the manifest (schema 4, 29 knobs; D-217),
    # so nothing is mapped: only the two version strings are left out. The manifest holds a
    # card of every level.
    assert {cell.level for cell in tool.CELLS} == {0, 1, 2, 3, 4}
    task = tool.build_task(next(cell for cell in tool.CELLS if cell.label == "severity_targets"))
    card = task.card().to_dict()
    document = tool.card_document(task)
    assert {name: card.pop(name) for name in tool.VERSION_FIELDS}.keys().isdisjoint(document)
    assert document == card
    assert document["schema_version"] == 4
    assert len(document["knobs"]) == 29
    expected = RECORDS["severity_targets"]["card"]
    differs = ["skeleton_sha256: keys or non-float values differ"]
    assert compare_json_digest(expected, json_digest({**document, "schema_version": 5})) == differs
    more = {**document, "knobs": {**document["knobs"], "colour": "red"}}
    assert compare_json_digest(expected, json_digest(more)) == differs


# --- the digest -------------------------------------------------------------------------


def test_datetime_digest_ignores_the_unit():
    days = np.array(["2021-01-01", "2023-12-31", "NaT"], dtype="datetime64[D]")
    reference = canonical_bytes(days)
    assert reference.startswith(b"M8ns:")
    assert canonical_bytes(days.astype("datetime64[s]")) == reference
    assert canonical_bytes(pd.Series(days)) == reference
    assert canonical_bytes(days[::-1]) != reference
    assert column_digest(days)["kind"] == "exact"


def test_exact_digest_kinds():
    assert exact_digest(np.array([1, 2], dtype=np.int32)) == exact_digest([1, 2])
    assert column_digest(pd.Categorical(["a", "b"]))["kind"] == "exact"
    with pytest.raises(TypeError, match="not an exact column"):
        exact_digest(np.array([0.5]))
    with pytest.raises(TypeError, match="not an exact column"):
        column_digest(np.array([1 + 2j]))


def test_float_digest_fields():
    digest = float_digest(np.array([1.0, np.nan, -3.0, 2.0]))
    assert digest["n"] == 4
    assert digest["sum"] == 0.0
    assert digest["abssum"] == 6.0
    assert digest["sumsq"] == 14.0
    assert (digest["min"], digest["max"]) == (-3.0, 2.0)
    weights = row_weights(np.array([0, 2, 3]))
    assert digest["wsum"] == pytest.approx(1.0 * weights[0] - 3.0 * weights[1] + 2.0 * weights[2])
    assert digest == float_digest(pd.Series([1.0, None, -3.0, 2.0], dtype="Float64"))
    empty = float_digest(np.array([np.nan, np.nan]))
    assert (empty["min"], empty["max"], empty["sum"]) == (None, None, 0.0)
    assert compare_column_digest(empty, float_digest(np.array([np.nan, np.nan]))) == []
    assert compare_column_digest(empty, float_digest(np.array([np.nan, 1.0]))) == [
        "nan_sha256: NaN positions differ",
        "min: differs beyond rtol 1e-10",
        "max: differs beyond rtol 1e-10",
        "sumsq: differs beyond rtol 1e-10",
        "sum: differs beyond 1e-10 * abssum",
        "wsum: differs beyond 1e-10 * abssum",
    ]


def test_float_digest_refuses_infinite_values_and_matrices():
    with pytest.raises(ValueError, match="finite values"):
        float_digest(np.array([1.0, np.inf]))
    with pytest.raises(ValueError, match="finite moments"):
        float_digest(np.array([1e200, 1e200]))
    with pytest.raises(ValueError, match="one-dimensional"):
        float_digest(np.zeros((2, 2)))


def test_float_tolerance_is_relative():
    values = np.linspace(1.0, 2.0, 1000)
    digest = float_digest(values)
    assert compare_column_digest(digest, float_digest(values * (1 + 1e-12))) == []
    assert compare_column_digest(digest, float_digest(values * (1 + 1e-8))) != []


def test_column_comparison_reports_structure():
    a = column_digest(np.array([1.0, 2.0]))
    assert compare_column_digest(a, column_digest(np.array([1.0, 2.0, 3.0])))[0] == (
        "n: expected 2, got 3"
    )
    assert compare_column_digest(a, column_digest([1, 2])) == ["kind: expected float, got exact"]
    assert compare_column_digest({"kind": "x"}, {"kind": "x"}) == ["kind: unknown kind 'x'"]
    broken = {key: value for key, value in a.items() if key != "wsum"}
    assert compare_column_digest(a, broken) == ["fields missing: ['wsum']"]
    assert compare_column_digest(exact_digest([1]), exact_digest([2])) == ["sha256: values differ"]


def test_json_digest_is_independent_of_key_order_and_sees_structure():
    document = {"b": [1, 2.5, {"c": None, "d": True}], "a": "x", "e": 0.25}
    digest = json_digest(document)
    assert json_digest({"e": 0.25, "a": "x", "b": [1, 2.5, {"d": True, "c": None}]}) == digest
    assert digest["floats"]["n"] == 2
    # The floats follow the canonical (sorted-key) order: 2.5 under "b" comes before "e".
    assert digest["floats"] == float_digest(np.array([2.5, 0.25]))
    assert compare_json_digest(digest, json_digest({**document, "e": 1})) == [
        "skeleton_sha256: keys or non-float values differ",
        "floats/n: expected 2, got 1",
        "floats/nan_sha256: NaN positions differ",
        "floats/min: differs beyond rtol 1e-10",
        "floats/sumsq: differs beyond rtol 1e-10",
        "floats/sum: differs beyond 1e-10 * abssum",
        "floats/wsum: differs beyond 1e-10 * abssum",
    ]
    with pytest.raises(TypeError, match="not a JSON value"):
        json_digest({"a": {1, 2}})
    with pytest.raises(TypeError, match="string keys"):
        json_digest({1: "a"})
