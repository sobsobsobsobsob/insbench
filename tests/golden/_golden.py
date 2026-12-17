"""Golden-file snapshots for reproducibility checks (invariant 1).

A snapshot maps column names to arrays. Columns are compared in two ways:

* **exact** columns (integer, boolean, categorical, string) must match bit for
  bit. They are stored as a SHA-256 digest of a canonical byte form plus a short
  preview for debugging. The canonical form ignores the storage dtype (int32
  and int64 holding the same numbers hash the same) and, for categoricals, the
  category order and codes: only the values matter.
* **float** columns must match with ``rtol=1e-10`` (and identical NaN
  positions). They are stored in full as JSON numbers, which round-trip exactly,
  with NaN as null (v0.4: only the level-4 corruption files hold NaN).

Golden files live in ``tests/golden/data`` and are rewritten with
``pytest --update-golden``. Any rewrite that changes data must be recorded in
CHANGELOG.md under "Data changes".
"""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FORMAT_VERSION = 1
RTOL = 1e-10
DATA_DIR = Path(__file__).parent / "data"
PREVIEW = 5


def _is_float(values: Any) -> bool:
    if isinstance(values, pd.Series | pd.Categorical | pd.Index):
        return pd.api.types.is_float_dtype(values.dtype)
    return np.asarray(values).dtype.kind == "f"


def _labels(values: Any) -> list[str | None] | None:
    """String labels for categorical/string/object data, or None for numeric data."""
    if isinstance(values, pd.Categorical) or (
        isinstance(values, pd.Series | pd.Index) and isinstance(values.dtype, pd.CategoricalDtype)
    ):
        return [None if pd.isna(v) else str(v) for v in np.asarray(values, dtype=object)]
    if isinstance(values, pd.Series | pd.Index):
        if pd.api.types.is_string_dtype(values.dtype) or values.dtype == object:
            return [None if pd.isna(v) else str(v) for v in values]
        return None
    array = np.asarray(values)
    if array.dtype.kind in "OUS":
        return [None if v is None else str(v) for v in array.tolist()]
    return None


def canonical_bytes(values: Any) -> bytes:
    """Return a dtype-independent byte form of an exact column."""
    labels = _labels(values)
    if labels is not None:
        return b"str:" + json.dumps(labels, ensure_ascii=True, separators=(",", ":")).encode()
    array = np.asarray(values)
    if array.dtype.kind == "b":
        array = array.astype(np.int64)
    if array.dtype.kind == "u" and array.size and int(array.max()) > np.iinfo(np.int64).max:
        return b"u64:" + np.ascontiguousarray(array, dtype="<u8").tobytes()
    if array.dtype.kind in "iu":
        return b"i64:" + np.ascontiguousarray(array, dtype="<i8").tobytes()
    raise TypeError(f"not an exact column: dtype {array.dtype}")


def digest(values: Any) -> str:
    """SHA-256 of the canonical byte form of an exact column."""
    return hashlib.sha256(canonical_bytes(values)).hexdigest()


def snapshot(columns: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Build the JSON-ready snapshot of a set of columns."""
    out: dict[str, dict[str, Any]] = {}
    for name, values in columns.items():
        if _is_float(values):
            array = np.asarray(values, dtype=np.float64)
            # NaN is written as null (strict JSON, spec §13.11); compare reads null as NaN.
            # Columns without NaN are written exactly as before.
            floats = [None if value != value else value for value in array.tolist()]
            out[name] = {"kind": "float", "n": int(array.size), "values": floats}
        else:
            labels = _labels(values)
            head = labels[:PREVIEW] if labels is not None else np.asarray(values)[:PREVIEW].tolist()
            out[name] = {
                "kind": "exact",
                "n": len(values),
                "sha256": digest(values),
                "head": head,
            }
    return out


def compare(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> list[str]:
    """List the differences between two snapshots (empty if they match)."""
    problems = []
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing:
        problems.append(f"missing columns: {missing}")
    if extra:
        problems.append(f"unexpected columns: {extra}")
    for name in sorted(set(expected) & set(actual)):
        exp, act = expected[name], actual[name]
        if exp["kind"] != act["kind"] or exp["n"] != act["n"]:
            problems.append(
                f"{name}: expected {exp['kind']}[{exp['n']}], got {act['kind']}[{act['n']}]"
            )
        elif exp["kind"] == "exact":
            if exp["sha256"] != act["sha256"]:
                problems.append(f"{name}: values differ (head {exp['head']} -> {act['head']})")
        else:
            a = np.asarray(exp["values"], dtype=np.float64)
            b = np.asarray(act["values"], dtype=np.float64)
            if not np.array_equal(np.isnan(a), np.isnan(b)):
                problems.append(f"{name}: NaN positions differ")
                continue
            ok = np.isclose(b, a, rtol=RTOL, atol=0.0) | np.isnan(a)
            if not ok.all():
                i = int(np.flatnonzero(~ok)[0])
                problems.append(
                    f"{name}: {int((~ok).sum())} values differ beyond rtol={RTOL:g}; "
                    f"first at index {i}: {float(a[i])!r} -> {float(b[i])!r}"
                )
    return problems


def check_golden(
    path: Path, columns: Mapping[str, Any], *, update: bool, meta: Mapping[str, Any]
) -> list[str]:
    """Compare columns with a golden file, or rewrite the file when ``update`` is set."""
    actual = snapshot(columns)
    if update:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_render(actual, meta), encoding="utf-8")
        return []
    if not path.exists():
        return [f"golden file {path.name} does not exist; create it with pytest --update-golden"]
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("format_version") != FORMAT_VERSION:
        return [f"{path.name}: format_version {document.get('format_version')} != {FORMAT_VERSION}"]
    return compare(document["columns"], actual)


def _render(columns: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
    """Serialise with one line per column, so a diff shows which columns changed."""
    compact = {"separators": (",", ":")}
    body = ",\n".join(
        f"  {json.dumps(name)}: {json.dumps(column, **compact)}" for name, column in columns.items()
    )
    return (
        "{\n"
        f' "format_version": {FORMAT_VERSION},\n'
        f' "meta": {json.dumps(dict(meta), sort_keys=True)},\n'
        f' "columns": {{\n{body}\n }}\n'
        "}\n"
    )
