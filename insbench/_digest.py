"""Column digests for the frozen manifest and the suite manifests (internal; D-161, D-177).

A digest identifies the content of one column without storing it, so that a
manifest can prove that data have not changed (invariant 1, spec §14) while it
holds no data value.

* An **exact** column (integers, booleans, categorical or string labels,
  datetime64) is ``{"kind": "exact", "n": n, "sha256": h}``, where ``h`` is the
  SHA-256 of `canonical_bytes`: the storage dtype does not matter (``int32``
  and ``int64`` holding the same numbers give the same bytes; categoricals
  count by their labels, not their codes or category order).
* A **float** column is ``{"kind": "float", "n": n, "nan_sha256": ...,
  "abssum": ..., "sum": ..., "sumsq": ..., "min": ..., "max": ..., "wsum": ...}``:
  the SHA-256 of the NaN mask and moments of the non-NaN values. ``wsum`` is
  ``sum_i v_i w_i`` with ``w_i = ((i * 2654435761) mod 2**32) / 2**32`` for the
  row index ``i``, so a permutation of the rows changes it. Sums are computed
  with `math.fsum` (correctly rounded, hence independent of the summation
  order of a numpy build). Two float digests are equal (`compare_column_digest`)
  when ``n`` and ``nan_sha256`` are equal, ``min``, ``max`` and ``sumsq`` agree
  with a relative tolerance of `RTOL`, and ``sum`` and ``wsum`` differ by at
  most ``RTOL * max(abssum_a, abssum_b)``.
* A JSON document (a card) is ``{"skeleton_sha256": ..., "floats": ...}``
  (`json_digest`): the SHA-256 of its canonical JSON with every float replaced
  by the string ``"<float>"``, and the float digest of its floats in the order
  of the canonical JSON (sorted keys).

Problems are reported as text that names the field and never a data value.
This module uses the core dependencies and the standard library only.
"""

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

RTOL = 1e-10
"""Relative tolerance of a float digest comparison (the float tolerance of invariant 1)."""
WEIGHT_MULTIPLIER = 2654435761
"""Multiplier of the row weights of ``wsum`` (Knuth's multiplicative hash constant)."""
FLOAT_PLACEHOLDER = "<float>"
"""The string that replaces every float in the skeleton of a JSON digest."""
FLOAT_FIELDS = ("nan_sha256", "abssum", "sum", "sumsq", "min", "max", "wsum")
"""The fields of a float digest besides ``kind`` and ``n``."""


def exact_labels(values: Any) -> list[str | None] | None:
    """Return the labels of a categorical, string or object column, or None otherwise.

    Parameters
    ----------
    values : array-like
        A column: a numpy array, a pandas ``Series``, ``Index`` or
        ``Categorical``, or a sequence.

    Returns
    -------
    list of str or None, or None
        One label per row (``None`` for a missing value) for labelled data;
        ``None`` for numeric or datetime data.

    Examples
    --------
    >>> import pandas as pd
    >>> exact_labels(pd.Categorical(["b", None, "a"]))
    ['b', None, 'a']
    >>> exact_labels([1, 2]) is None
    True
    """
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
    """Return the dtype-independent byte form of an exact column.

    Labels (categorical, string, object) become ``b"str:"`` and their compact
    ASCII JSON list; booleans count as the integers 0 and 1; integers become
    little-endian int64 after ``b"i64:"`` (or uint64 after ``b"u64:"`` when a
    value exceeds the int64 range); datetime64 values become little-endian
    int64 nanoseconds since the epoch after ``b"M8ns:"`` (NaT as the smallest
    int64), whatever their unit.

    Parameters
    ----------
    values : array-like
        An exact column (see the module docstring).

    Returns
    -------
    bytes
        The canonical byte form.

    Raises
    ------
    TypeError
        If the column holds floats or another inexact type.

    Examples
    --------
    >>> import numpy as np
    >>> canonical_bytes(np.array([1, 2], dtype=np.int8)) == canonical_bytes([1, 2])
    True
    >>> canonical_bytes(["a", None])
    b'str:["a",null]'
    >>> day = np.array(["2021-03-04"], dtype="datetime64[D]")
    >>> canonical_bytes(day) == canonical_bytes(day.astype("datetime64[s]"))
    True
    """
    labels = exact_labels(values)
    if labels is not None:
        return b"str:" + json.dumps(labels, ensure_ascii=True, separators=(",", ":")).encode()
    array = np.asarray(values)
    if array.dtype.kind == "b":
        array = array.astype(np.int64)
    if array.dtype.kind == "u" and array.size and int(array.max()) > np.iinfo(np.int64).max:
        return b"u64:" + np.ascontiguousarray(array, dtype="<u8").tobytes()
    if array.dtype.kind in "iu":
        return b"i64:" + np.ascontiguousarray(array, dtype="<i8").tobytes()
    if array.dtype.kind == "M":
        nanoseconds = array.astype("datetime64[ns]").view(np.int64)
        return b"M8ns:" + np.ascontiguousarray(nanoseconds, dtype="<i8").tobytes()
    raise TypeError(f"not an exact column: dtype {array.dtype}")


def is_float_column(values: Any) -> bool:
    """Return whether a column is a float column (digested by `float_digest`).

    Parameters
    ----------
    values : array-like
        A column.

    Returns
    -------
    bool
        True for a float dtype (numpy or pandas, nullable included).

    Examples
    --------
    >>> is_float_column([0.5, 1.0]), is_float_column([1, 2])
    (True, False)
    """
    if isinstance(values, pd.Series | pd.Categorical | pd.Index):
        return bool(pd.api.types.is_float_dtype(values.dtype))
    return bool(np.asarray(values).dtype.kind == "f")


def exact_digest(values: Any) -> dict[str, Any]:
    """Return the digest of an exact column.

    Parameters
    ----------
    values : array-like
        An exact column (see `canonical_bytes`).

    Returns
    -------
    dict
        ``{"kind": "exact", "n": n, "sha256": hex}``.

    Raises
    ------
    TypeError
        If the column is not exact.

    Examples
    --------
    >>> digest = exact_digest([3, 1, 2])
    >>> digest["kind"], digest["n"], len(digest["sha256"])
    ('exact', 3, 64)
    """
    return {
        "kind": "exact",
        "n": len(values),
        "sha256": hashlib.sha256(canonical_bytes(values)).hexdigest(),
    }


def _float_array(values: Any) -> npt.NDArray[np.float64]:
    if isinstance(values, pd.Series | pd.Index):
        array = values.to_numpy(dtype=np.float64, na_value=np.nan)
    else:
        array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"a column must be one-dimensional, got {array.ndim} dimensions")
    return np.asarray(array, dtype=np.float64)


def row_weights(rows: npt.NDArray[np.integer[Any]]) -> npt.NDArray[np.float64]:
    """Return the weights ``w_i = ((i * 2654435761) mod 2**32) / 2**32`` of ``wsum``.

    Parameters
    ----------
    rows : numpy.ndarray of int
        Row indices, 0-based, below ``2**32``.

    Returns
    -------
    numpy.ndarray of float64
        One weight in [0, 1) per row index, exact in float64.

    Examples
    --------
    >>> import numpy as np
    >>> row_weights(np.array([0, 1])).tolist()
    [0.0, 0.6180339867714792]
    """
    product = rows.astype(np.uint64) * np.uint64(WEIGHT_MULTIPLIER)
    low = product & np.uint64(0xFFFFFFFF)
    return low.astype(np.float64) / 2.0**32


def float_digest(values: Any) -> dict[str, Any]:
    """Return the digest of a float column.

    Parameters
    ----------
    values : array-like
        A one-dimensional float column; NaN (or a pandas missing value) marks
        a missing entry.

    Returns
    -------
    dict
        ``{"kind": "float", "n", "nan_sha256", "abssum", "sum", "sumsq",
        "min", "max", "wsum"}`` over the non-NaN values; ``min`` and ``max``
        are None when every value is NaN.

    Raises
    ------
    ValueError
        If the column is not one-dimensional or a value or a moment is
        infinite.

    Examples
    --------
    >>> digest = float_digest([1.5, float("nan"), -2.0])
    >>> digest["n"], digest["sum"], digest["sumsq"], digest["min"], digest["max"]
    (3, -0.5, 6.25, -2.0, 1.5)
    """
    array = _float_array(values)
    missing = np.isnan(array)
    present = np.flatnonzero(~missing)
    kept = array[present]
    if not np.isfinite(kept).all():
        raise ValueError("a float digest needs finite values (or NaN for a missing value)")
    with np.errstate(over="ignore"):
        squares, weighted = kept * kept, kept * row_weights(present)
    if not (np.isfinite(squares).all() and np.isfinite(weighted).all()):
        raise ValueError("a float digest needs finite moments; the values are too large")
    # With finite squares every |v| is below 1.4e154, so no sum can overflow.
    abssum, total, sumsq, wsum = (
        math.fsum(part.tolist()) for part in (np.abs(kept), kept, squares, weighted)
    )
    digest: dict[str, Any] = {
        "kind": "float",
        "n": int(array.size),
        "nan_sha256": hashlib.sha256(missing.astype(np.uint8).tobytes()).hexdigest(),
        "abssum": abssum,
        "sum": total,
        "sumsq": sumsq,
        "min": float(np.min(kept)) if kept.size else None,
        "max": float(np.max(kept)) if kept.size else None,
        "wsum": wsum,
    }
    return digest


def column_digest(values: Any) -> dict[str, Any]:
    """Return the digest of a column: `float_digest` for floats, `exact_digest` otherwise.

    Parameters
    ----------
    values : array-like
        A one-dimensional column.

    Returns
    -------
    dict
        The digest (see the module docstring).

    Raises
    ------
    TypeError
        If the column is neither a float column nor an exact column.
    ValueError
        If a float column holds an infinite value.

    Examples
    --------
    >>> column_digest([0.25, 0.5])["kind"], column_digest(["a", "b"])["kind"]
    ('float', 'exact')
    """
    return float_digest(values) if is_float_column(values) else exact_digest(values)


def _close(a: object, b: object, scale: float) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if not isinstance(a, int | float) or not isinstance(b, int | float):
        return False
    return abs(float(a) - float(b)) <= RTOL * scale


def compare_column_digest(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> list[str]:
    """List the differences between two column digests (empty if they are equal).

    Parameters
    ----------
    expected, actual : mapping
        Digests from `column_digest`, for example one read from a manifest.

    Returns
    -------
    list of str
        One line per differing field, naming the field; no line shows a data
        value (kinds and lengths are shown).

    Examples
    --------
    >>> a = column_digest([1.0, 2.0, 3.0])
    >>> compare_column_digest(a, column_digest([1.0, 2.0, 3.0]))
    []
    >>> compare_column_digest(a, column_digest([3.0, 2.0, 1.0]))
    ['wsum: differs beyond 1e-10 * abssum']
    >>> compare_column_digest(a, column_digest([1, 2, 3]))
    ['kind: expected float, got exact']
    """
    kind, other = expected.get("kind"), actual.get("kind")
    if kind != other:
        return [f"kind: expected {kind}, got {other}"]
    if kind not in ("exact", "float"):
        return [f"kind: unknown kind {kind!r}"]
    problems = []
    if expected.get("n") != actual.get("n"):
        problems.append(f"n: expected {expected.get('n')}, got {actual.get('n')}")
    if kind == "exact":
        if expected.get("sha256") != actual.get("sha256"):
            problems.append("sha256: values differ")
        return problems
    missing = [name for name in FLOAT_FIELDS if name not in expected or name not in actual]
    if missing:
        return [*problems, f"fields missing: {missing}"]
    if expected["nan_sha256"] != actual["nan_sha256"]:
        problems.append("nan_sha256: NaN positions differ")
    for name in ("min", "max", "sumsq"):
        a, b = expected[name], actual[name]
        scale = max(abs(a), abs(b)) if a is not None and b is not None else 0.0
        if not _close(a, b, scale):
            problems.append(f"{name}: differs beyond rtol {RTOL:g}")
    scale = max(abs(expected["abssum"]), abs(actual["abssum"]))
    for name in ("sum", "wsum"):
        if not _close(expected[name], actual[name], scale):
            problems.append(f"{name}: differs beyond {RTOL:g} * abssum")
    return problems


def _skeleton(value: Any, floats: list[float]) -> Any:
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        floats.append(value)
        return FLOAT_PLACEHOLDER
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("a JSON document needs string keys")
        return {key: _skeleton(value[key], floats) for key in sorted(value)}
    if isinstance(value, list | tuple):
        return [_skeleton(item, floats) for item in value]
    raise TypeError(f"not a JSON value: {type(value).__name__}")


def json_digest(document: Any) -> dict[str, Any]:
    """Return the digest of a JSON document (for example ``card.to_dict()``).

    Parameters
    ----------
    document : JSON value
        Nested dicts (string keys), lists, strings, integers, floats,
        booleans and None.

    Returns
    -------
    dict
        ``{"skeleton_sha256": hex, "floats": float digest}``: the SHA-256 of
        the canonical JSON (sorted keys, compact separators, ASCII) with every
        float replaced by ``"<float>"``, and the `float_digest` of the floats
        in the order of that canonical JSON.

    Raises
    ------
    TypeError
        If the document holds anything but JSON values.
    ValueError
        If a float is infinite.

    Examples
    --------
    >>> digest = json_digest({"b": [1, 2.5], "a": "x"})
    >>> digest["floats"]["n"], digest["floats"]["sum"]
    (1, 2.5)
    >>> json_digest({"a": "x", "b": [1, 2.5]}) == digest
    True
    """
    floats: list[float] = []
    skeleton = _skeleton(document, floats)
    text = json.dumps(skeleton, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return {
        "skeleton_sha256": hashlib.sha256(text.encode("ascii")).hexdigest(),
        "floats": float_digest(np.array(floats, dtype=np.float64)),
    }


def compare_json_digest(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> list[str]:
    """List the differences between two JSON digests (empty if they are equal).

    Parameters
    ----------
    expected, actual : mapping
        Digests from `json_digest`.

    Returns
    -------
    list of str
        One line per differing field; no line shows a value of the document.

    Examples
    --------
    >>> a = json_digest({"rate": 0.1, "level": 2})
    >>> compare_json_digest(a, json_digest({"rate": 0.1, "level": 3}))
    ['skeleton_sha256: keys or non-float values differ']
    >>> compare_json_digest(a, json_digest({"rate": 0.2, "level": 2}))[-1]
    'floats/sum: differs beyond 1e-10 * abssum'
    """
    problems = []
    if expected.get("skeleton_sha256") != actual.get("skeleton_sha256"):
        problems.append("skeleton_sha256: keys or non-float values differ")
    floats = compare_column_digest(expected.get("floats", {}), actual.get("floats", {}))
    return problems + [f"floats/{line}" for line in floats]
