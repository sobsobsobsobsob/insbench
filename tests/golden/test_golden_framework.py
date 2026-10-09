import json

import numpy as np
import pandas as pd
import pytest

from ._golden import FORMAT_VERSION, check_golden, compare, digest, snapshot

META = {"insbench": "test", "numpy": np.__version__}


def test_integer_digest_ignores_storage_dtype():
    values = [0, 3, 7, 120]
    expected = digest(np.array(values, dtype=np.int64))
    for dtype in (np.int8, np.int16, np.int32, np.uint8, np.uint16, np.uint64):
        assert digest(np.array(values, dtype=dtype)) == expected
    assert digest(pd.Series(values)) == expected


def test_integer_digest_depends_on_values_and_order():
    assert digest(np.array([1, 2, 3])) != digest(np.array([1, 2, 4]))
    assert digest(np.array([1, 2, 3])) != digest(np.array([3, 2, 1]))


def test_booleans_hash_like_integers():
    assert digest(np.array([True, False])) == digest(np.array([1, 0]))


def test_large_unsigned_values_are_supported():
    big = np.array([2**64 - 1, 5], dtype=np.uint64)
    assert digest(big) != digest(np.array([2**64 - 2, 5], dtype=np.uint64))


def test_categorical_digest_depends_only_on_values():
    values = ["B1", "B12", "B3", "B1"]
    reference = digest(pd.Categorical(values, categories=["B1", "B3", "B12"]))
    assert digest(pd.Categorical(values, categories=["B12", "B3", "B1", "B7"])) == reference
    assert digest(pd.Series(values, dtype="category")) == reference
    assert digest(np.array(values, dtype=object)) == reference
    assert digest(np.array(values)) == reference
    assert digest(pd.Series(values, dtype="string")) == reference
    assert digest(pd.Series(values)) == reference
    assert digest(pd.Categorical(["B1", "B12", "B3", "B3"])) != reference


def test_missing_labels_are_distinct_from_strings():
    assert digest(pd.Categorical(["a", None])) != digest(pd.Categorical(["a", "None"]))


def test_floats_are_not_exact_columns():
    with pytest.raises(TypeError, match="not an exact column"):
        digest(np.array([0.5]))


def test_snapshot_kinds():
    snap = snapshot(
        {
            "count": np.array([0, 1, 2]),
            "rate": np.array([0.1, 0.2, 0.3]),
            "area": pd.Categorical(["A", "B", "F"]),
            "density": pd.Series([1.0, 2.5, 30000.0]),
        }
    )
    assert {name: col["kind"] for name, col in snap.items()} == {
        "count": "exact",
        "rate": "float",
        "area": "exact",
        "density": "float",
    }
    assert snap["area"]["head"] == ["A", "B", "F"]


def test_float_tolerance():
    base = snapshot({"x": np.array([1.0, 2.0, np.nan])})
    close = snapshot({"x": np.array([1.0 * (1 + 5e-11), 2.0, np.nan])})
    far = snapshot({"x": np.array([1.0 * (1 + 5e-10), 2.0, np.nan])})
    moved_nan = snapshot({"x": np.array([1.0, np.nan, 2.0])})
    assert compare(base, close) == []
    assert compare(base, far) == [
        "x: 1 values differ beyond rtol=1e-10; first at index 0: 1.0 -> 1.0000000005"
    ]
    assert compare(base, moved_nan) == ["x: NaN positions differ"]


def test_exact_mismatch_shows_preview():
    problems = compare(snapshot({"n": np.array([0, 1])}), snapshot({"n": np.array([0, 2])}))
    assert problems == ["n: values differ (head [0, 1] -> [0, 2])"]


def test_structure_mismatches_are_reported():
    expected = snapshot({"a": np.array([1]), "b": np.array([1.0])})
    actual = snapshot({"a": np.array([1, 2]), "c": np.array([1.0])})
    assert compare(expected, actual) == [
        "missing columns: ['b']",
        "unexpected columns: ['c']",
        "a: expected exact[1], got exact[2]",
    ]


def test_round_trip_is_exact(tmp_path):
    path = tmp_path / "case.json"
    rng = np.random.Generator(np.random.PCG64DXSM(1))  # test data only
    columns = {
        "u": rng.random(500),
        "tiny": rng.random(10) * 1e-300,
        "k": rng.integers(0, 10, 500),
        "region": pd.Categorical(rng.choice(["R01", "R02"], 500)),
    }
    assert check_golden(path, columns, update=True, meta=META) == []
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["format_version"] == FORMAT_VERSION
    assert document["columns"]["u"]["values"] == columns["u"].tolist()
    assert check_golden(path, columns, update=False, meta=META) == []
    changed = {**columns, "k": columns["k"] + 1}
    assert len(check_golden(path, changed, update=False, meta=META)) == 1


def test_one_line_per_column(tmp_path):
    path = tmp_path / "case.json"
    check_golden(path, {"a": np.arange(100), "b": np.ones(100)}, update=True, meta=META)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert sum(line.startswith('  "a"') for line in lines) == 1
    assert len(lines) == 8


def test_missing_file_and_wrong_format(tmp_path):
    path = tmp_path / "absent.json"
    assert check_golden(path, {"a": np.arange(3)}, update=False, meta=META) == [
        "golden file absent.json does not exist; create it with pytest --update-golden"
    ]
    path.write_text(json.dumps({"format_version": 0, "columns": {}}), encoding="utf-8")
    assert check_golden(path, {"a": np.arange(3)}, update=False, meta=META) == [
        f"absent.json: format_version 0 != {FORMAT_VERSION}"
    ]
