r"""The observation layer: data defects on top of the clean task (spec §13.3, v0.4).

A task with a positive defect knob (``missing_rate``, ``error_rate``,
``duplicate_rate`` or ``exposure_error_rate``) keeps its clean portfolio, its
truth, its counts and its claims, and hands out **observed records** derived
from the clean features :math:`x_i`, the clean day counts :math:`D_i` and the
start days :math:`k_i` by `observe` (step 13 of the pipeline). Nothing here
reads the counts, the frailty, the amounts, the claim times, the truth, the
world or the split, so the evaluation against the clean truth stays exact
(the oracle-safety argument of spec §13.3, D-135).

Order
-----
On the :math:`n` original records, in this order:

1. **input errors** (spec §13.4): cell :math:`(i, c)` of an eligible column
   (`ERROR_FORMS`) is selected iff :math:`u^\text{sel}_{ic} < \rho`, and takes
   the form :math:`f_{ic} = \min(K_c - 1, \lfloor K_c u^\text{form}_{ic}
   \rfloor)` of its column: a mistyped last digit folded back into the logical
   range (`substitute_digit`), a default, a sentinel, the density unit
   (``density / 100``) or the previous or next label (`shift_level`). The
   selections and the values read the **clean** ``X``. Errors never write NaN,
   ``inf`` or a label outside the category list;
2. **exposure artefacts** (spec §13.5): policy :math:`i` has one iff
   :math:`u^\text{sel}_i < \varepsilon`; ``full_term`` records 365 days and
   ``overlap`` records :math:`D_i + O_i` days, :math:`O_i = 1 + \min(82,
   \lfloor 83 u^\text{val}_i \rfloor)` (`recorded_days`). Artefacts only
   enlarge the exposure: :math:`1 \le D_i \le \tilde D_i \le 448`;
3. **missing values** (spec §13.6, `insbench.missingness`): the masks read the
   clean ``X`` and the start days, and a masked cell is NaN whatever its error,
   so the mask of the observed ``X`` is ``X.isna()``;
4. **duplicates** (spec §13.7): policy :math:`i` has one zero-claim copy iff
   :math:`u_i < \delta`. The copy repeats the observed record of steps 1-3 and
   has the id ``COPY_ID_OFFSET + i``; placing the copies is the task's job
   (`record_layout`).

Streams
-------
Every stream is a sub-stream of the sample root ``corruption`` (spec §13.2),
created only when it is used (D-024), in this order:
``corruption/errors/<column>`` for the eligible columns in ``X`` order
(:math:`\rho > 0`), ``corruption/exposure`` (:math:`\varepsilon > 0`),
``corruption/missing/<block>`` (:math:`p > 0`) and ``corruption/duplicates``
(:math:`\delta > 0`). An error or exposure stream spawns three children
(select, form, value) and draws one ``random(n)`` with each, even where a form
does not read it. Every draw has length :math:`n` and its :math:`i`-th value
belongs to policy :math:`i`, so the observed records are prefix-stable in
:math:`n`; every flag is :math:`\mathbb 1[u < \text{rate}]` on a uniform that
does not depend on the rate, so the defects are nested across their rates; and
each defect reads its own streams and the clean values only, so it does not
depend on the other defect knobs or on ``dgp_seed``.

This module imports none of `insbench.claims`, `insbench.severity`,
`insbench.metrics` and `insbench.world` (spec §13.3, D-143). It is not
exported from `insbench`.

Examples
--------
>>> from insbench.config import resolve_knobs
>>> from insbench.corruption import observe
>>> from insbench.portfolio import sample_exposure, sample_features
>>> from insbench.rng import sample_stream
>>> from insbench.timeline import days_at_risk, sample_start_days
>>> n = 1000
>>> X = sample_features(
...     lambda name: sample_stream(0, "features", name), n, dependence_strength=1.0
... )
>>> exposure = sample_exposure(
...     lambda name: sample_stream(0, "exposure", name), n, full_year_share=0.25
... )
>>> days, start_day = days_at_risk(exposure), sample_start_days(0, n)
>>> knobs = resolve_knobs(2, {"error_rate": 0.05, "missing_rate": 0.1, "duplicate_rate": 0.1})
>>> observed = observe(X, days, start_day, knobs=knobs, seed=0)
>>> observed.statistics.n_rows, observed.statistics.n_copies
(1098, 98)
>>> str(observed.X["licence_years"].dtype), int(observed.X["licence_years"].isna().sum())
('float64', 100)
>>> observe(X, days, start_day, knobs=resolve_knobs(2), seed=0) is None
True
"""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, TypeAlias

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from insbench.config import COPY_ID_OFFSET, DEFECT_KNOBS, Knobs
from insbench.geography import MAX_POSTCODES, MIN_POSTCODES, geometry
from insbench.missingness import (
    apply_missing,
    eligible_columns,
    missing_blocks,
    missing_masks,
    population_table,
)
from insbench.portfolio import (
    CATEGORIES,
    FEATURE_RANGE,
    FEATURES,
    NUMERIC_FEATURES,
    ORDERED_FEATURES,
    VEHICLE_MODEL_RANGE,
    _area_codes,
    vehicle_model_catalogue,
)
from insbench.rng import check_seed, sample_stream
from insbench.timeline import N_START_DAYS, YEAR_DAYS

__all__ = [
    "COPY_ID_OFFSET",
    "DEFECT_KNOBS",
    "DENSITY_DIVISOR",
    "ERROR_COLUMNS",
    "ERROR_DEFAULTS",
    "ERROR_FORMS",
    "ERROR_SENTINELS",
    "EXPOSURE_FORMS",
    "INCONSISTENCIES",
    "MAX_OVERLAP_DAYS",
    "MAX_RECORDED_DAYS",
    "ErrorCounts",
    "ExposureCounts",
    "MissingCounts",
    "Observed",
    "ObservedStatistics",
    "error_columns",
    "form_index",
    "has_defects",
    "inconsistencies",
    "observe",
    "out_of_range",
    "overlap_days",
    "record_layout",
    "recorded_days",
    "shift_level",
    "substitute_digit",
]

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]
BoolArray: TypeAlias = NDArray[np.bool_]

# --- constants (spec §13.4, §13.5; equal shares, defaults and the divisor are provisional) ---

ERROR_FORMS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "driver_age": ("substitution", "sentinel"),
        "licence_years": ("substitution",),
        "bonus_malus": ("substitution", "default"),
        "vehicle_age": ("substitution", "default", "sentinel"),
        "vehicle_power": ("substitution",),
        "vehicle_brand": ("wrong_level",),
        "fuel": ("wrong_level",),
        "region": ("wrong_level",),
        "density": ("unit",),
        "vehicle_model": ("wrong_level",),
        "postcode": ("wrong_level",),
    }
)
"""The columns eligible for input errors and their forms, in form order (spec §13.4).

A selected cell of column ``c`` takes the form with index
``form_index(u_form, len(ERROR_FORMS[c]))`` (equal shares *(prov.)*). The
form names are those of the card. ``area``, the ``aux_*`` columns and every
field outside ``X`` are never eligible.
"""

ERROR_COLUMNS: Final[tuple[str, ...]] = tuple(ERROR_FORMS)
"""The eligible columns of spec §13.4 in ``X`` order; ``vehicle_model`` and ``postcode``
only when present (`error_columns`)."""

ERROR_DEFAULTS: Final[Mapping[str, int]] = MappingProxyType({"bonus_malus": 100, "vehicle_age": 0})
"""The value of the form ``default`` *(prov.)*: the entry bonus-malus and a new vehicle."""

ERROR_SENTINELS: Final[Mapping[str, int]] = MappingProxyType({"driver_age": 99, "vehicle_age": 99})
"""The value of the form ``sentinel``, outside the logical range (freMTPL2's spikes, D-132)."""

DENSITY_DIVISOR: Final[float] = 100.0
"""The form ``unit`` of ``density``: people per hectare instead of per km² *(prov.)*."""

_SUBSTITUTION_COLUMNS: Final[tuple[str, ...]] = (
    "driver_age",
    "licence_years",
    "bonus_malus",
    "vehicle_age",
    "vehicle_power",
)

EXPOSURE_FORMS: Final[tuple[str, ...]] = ("full_term", "overlap")
"""The exposure-artefact forms, in form order (spec §13.5; equal shares *(prov.)*)."""

MAX_OVERLAP_DAYS: Final[int] = 83
"""Largest overlap :math:`O_i` of an ``overlap`` artefact; :math:`O_i` is uniform on 1..83."""

MAX_RECORDED_DAYS: Final[int] = YEAR_DAYS + MAX_OVERLAP_DAYS
r"""Largest recorded day count :math:`\tilde D_i` (448): a full year plus the largest overlap."""

INCONSISTENCIES: Final[tuple[str, ...]] = (
    "licence_above_age",
    "area_vs_density",
    "model_outside_brand",
    "postcode_outside_region",
)
"""The logical inconsistencies counted on the observed records (spec §13.4, §13.11)."""

_HIGH_CARDINALITY: Final[frozenset[str]] = frozenset({"vehicle_model", "postcode"})

# --- validation ----------------------------------------------------------------------


def _check_frame(X: object) -> pd.DataFrame:  # noqa: N803
    """Check that `X` looks like the clean features: columns, dtypes and values (spec §4, §12.3)."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"X must be a pandas DataFrame, got {type(X).__name__}")
    absent = [name for name in FEATURES if name not in X.columns]
    if absent:
        raise ValueError(f"X lacks the base features {absent}; observe needs all of {FEATURES}")
    missing_blocks(X.columns)  # every column is a feature of spec §4 or §12.3, none repeated
    for name in X.columns:  # a loop over columns, not over policies
        column = X[name]
        if bool(column.isna().any()):
            raise ValueError(
                f"X[{name!r}] has a missing value; observe needs the clean features, which "
                "have none"
            )
        if name in _SUBSTITUTION_COLUMNS:
            _check_integers(name, column)
        elif name in CATEGORIES:
            _check_categories(name, column, CATEGORIES[name], ordered=name in ORDERED_FEATURES)
        elif name in _HIGH_CARDINALITY:
            if not isinstance(column.dtype, pd.CategoricalDtype):
                raise TypeError(f"X[{name!r}] must be categorical, got dtype {column.dtype}")
            labels = _model_labels(column) if name == "vehicle_model" else _postcode_labels(column)
            _check_categories(name, column, labels, ordered=False)
        else:  # density and aux_*
            if column.dtype != np.float64:
                raise TypeError(f"X[{name!r}] must be float64, got dtype {column.dtype}")
            if name == "density":
                low, high = FEATURE_RANGE[name]
                values = column.to_numpy()
                if len(values) and not (values.min() >= low and values.max() <= high):
                    raise ValueError(
                        f"X['density'] must lie in [{low:g}, {high:g}] (its logical range)"
                    )
            elif len(column) and not bool(np.isfinite(column.to_numpy()).all()):
                raise ValueError(f"X[{name!r}] must be finite")
    return X


def _check_integers(name: str, column: pd.Series) -> None:
    if column.dtype != np.int64:
        raise TypeError(f"X[{name!r}] must be int64 (the clean integers), got dtype {column.dtype}")
    low, high = (int(bound) for bound in FEATURE_RANGE[name])
    values = column.to_numpy()
    if len(values) and not (int(values.min()) >= low and int(values.max()) <= high):
        raise ValueError(f"X[{name!r}] must lie in [{low}, {high}] (its logical range)")
    if name == "bonus_malus":  # the levels of the scale (spec §4.1), as the masks need them
        allowed = np.zeros(high + 1, dtype=np.bool_)
        allowed[np.array(population_table(name).support, dtype=np.int64)] = True
        if not bool(allowed[values].all()):
            bad = int(values[~allowed[values]][0])
            raise ValueError(
                f"X['bonus_malus'] has the value {bad}, which is not a level of the "
                "bonus-malus scale (spec §4.1)"
            )


def _check_categories(
    name: str, column: pd.Series, categories: tuple[str, ...], *, ordered: bool
) -> None:
    dtype = column.dtype
    if not isinstance(dtype, pd.CategoricalDtype):
        raise TypeError(f"X[{name!r}] must be categorical, got dtype {dtype}")
    if tuple(dtype.categories) != categories or bool(dtype.ordered) != ordered:
        raise ValueError(
            f"X[{name!r}] must have the clean categories ({len(categories)} labels, "
            f"ordered={ordered}), got {len(dtype.categories)} labels, ordered={dtype.ordered}"
        )


def _model_labels(column: pd.Series) -> tuple[str, ...]:
    dtype = column.dtype
    size = len(dtype.categories) if isinstance(dtype, pd.CategoricalDtype) else 0
    low, high = VEHICLE_MODEL_RANGE
    if not low <= size <= high:
        raise ValueError(
            f"X['vehicle_model'] must have the categories of a vehicle-model catalogue "
            f"({low} to {high} labels), got {size}"
        )
    return vehicle_model_catalogue(size).labels


def _postcode_labels(column: pd.Series) -> tuple[str, ...]:
    dtype = column.dtype
    size = len(dtype.categories) if isinstance(dtype, pd.CategoricalDtype) else 0
    if not MIN_POSTCODES <= size <= MAX_POSTCODES:
        raise ValueError(
            f"X['postcode'] must have the categories of a postcode table "
            f"({MIN_POSTCODES} to {MAX_POSTCODES} labels), got {size}"
        )
    return geometry(size).labels  # the category list of postcode_table(size)


def _check_day_array(values: object, name: str, n: int, low: int, high: int, what: str) -> IntArray:
    array = np.asarray(values)
    if array.dtype.kind not in "iu":
        raise TypeError(f"{name} must be an array of integers, got dtype {array.dtype}")
    if array.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), one per policy, got {array.shape}")
    if n and not (int(array.min()) >= low and int(array.max()) <= high):
        raise ValueError(f"{name} must be integers from {low} to {high} ({what})")
    return np.asarray(array, dtype=np.int64)


def _check_uniforms(values: ArrayLike, name: str) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got {array.ndim} dimensions")
    if array.size and not (float(np.min(array)) >= 0.0 and float(np.max(array)) < 1.0):
        raise ValueError(f"{name} must hold uniforms in [0, 1)")
    return array


def _same_size(name: str, values: NDArray[Any], size: int) -> None:
    if values.size != size:
        raise ValueError(f"{name} must have one value per policy ({size}), got {values.size}")


def _check_rate(value: object, name: str) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise TypeError(f"{name} must be a real number, got {value!r} ({type(value).__name__})")
    rate = float(value)
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return rate


# --- forms of the input errors (spec §13.4) ------------------------------------------


def form_index(uniform: ArrayLike, n_forms: int) -> IntArray:
    r"""Return the form index :math:`\min(K - 1, \lfloor K u \rfloor)` of each uniform.

    One IEEE product and a floor: each of the :math:`K` forms gets a share
    :math:`1/K` of :math:`[0, 1)` (equal shares *(prov.)*). The minimum never
    binds for :math:`K \le 83`, since :math:`\lfloor K (1 - 2^{-53}) \rfloor =
    K - 1`.

    Parameters
    ----------
    uniform : array-like of float
        Uniforms in ``[0, 1)``, one-dimensional: :math:`u^\text{form}`.
    n_forms : int
        The number of forms :math:`K`, at least 1.

    Returns
    -------
    numpy.ndarray
        int64 indices from 0 to ``n_forms - 1``.

    Raises
    ------
    TypeError
        If `n_forms` is not an integer.
    ValueError
        If `n_forms` is below 1, or `uniform` is not one-dimensional or not in
        ``[0, 1)``.

    Examples
    --------
    >>> from insbench.corruption import form_index
    >>> form_index([0.0, 0.33, 0.34, 0.67, 1 - 2**-53], 3).tolist()
    [0, 0, 1, 2, 2]
    """
    if isinstance(n_forms, bool | np.bool_) or not isinstance(n_forms, int | np.integer):
        raise TypeError(f"n_forms must be an int, got {type(n_forms).__name__}")
    k = int(n_forms)
    if k < 1:
        raise ValueError(f"n_forms must be at least 1, got {k}")
    u = _check_uniforms(uniform, "uniform")
    return np.minimum(k - 1, np.floor(k * u).astype(np.int64))


def substitute_digit(column: str, values: ArrayLike, uniform: ArrayLike) -> IntArray:
    r"""Mistype the last digit of integer values and fold the result into the logical range.

    For a value :math:`v` of a column with the logical range :math:`[lo, hi]`
    (``int(FEATURE_RANGE[column][0])`` and ``[1]``), in int64 arithmetic:
    :math:`b = v \bmod 10`, :math:`j = \min(8, \lfloor 9u \rfloor)`,
    :math:`b' = (b + 1 + j) \bmod 10`, :math:`v' = v - b + b'`; then
    :math:`v' - 10` if :math:`v' > hi` and :math:`v' + 10` if :math:`v' < lo`
    (spec §13.4). The nine values of :math:`j` give nine distinct values, each
    in :math:`[lo, hi]`, never :math:`v`, and within 9 of :math:`v`: a
    substitution is never a no-op.

    Parameters
    ----------
    column : str
        An integer column: ``driver_age``, ``licence_years``,
        ``bonus_malus``, ``vehicle_age`` or ``vehicle_power``.
    values : array-like of int
        Clean values in the logical range, one-dimensional.
    uniform : array-like of float
        :math:`u^\text{val}`, one uniform in ``[0, 1)`` per value.

    Returns
    -------
    numpy.ndarray
        int64 values :math:`v'`.

    Raises
    ------
    TypeError
        If `values` are not integers.
    ValueError
        If `column` has no substitution, a value is outside the logical range,
        or the arrays do not match.

    Examples
    --------
    >>> from insbench.corruption import substitute_digit
    >>> substitute_digit("vehicle_power", [15, 15, 4], [0.0, 0.99, 0.0]).tolist()
    [6, 14, 5]
    >>> substitute_digit("driver_age", [90] * 3, [0.0, 0.5, 0.99]).tolist()
    [81, 85, 89]
    """
    if column not in _SUBSTITUTION_COLUMNS:
        raise ValueError(
            f"{column!r} has no substitution form; expected one of "
            f"{', '.join(_SUBSTITUTION_COLUMNS)}"
        )
    v = np.asarray(values)
    if v.size and v.dtype.kind not in "iu":
        raise TypeError(f"values must be integers, got dtype {v.dtype}")
    v = v.astype(np.int64)
    if v.ndim != 1:
        raise ValueError(f"values must be one-dimensional, got {v.ndim} dimensions")
    u = _check_uniforms(uniform, "uniform")
    _same_size("uniform", u, v.size)
    low, high = (int(bound) for bound in FEATURE_RANGE[column])
    if v.size and not (int(v.min()) >= low and int(v.max()) <= high):
        raise ValueError(f"values of {column!r} must lie in [{low}, {high}]")
    digit = v % 10
    shift = np.minimum(8, np.floor(9 * u).astype(np.int64))
    out = v - digit + (digit + 1 + shift) % 10
    out = np.where(out > high, out - 10, out)
    return np.asarray(np.where(out < low, out + 10, out), dtype=np.int64)


def shift_level(codes: ArrayLike, uniform: ArrayLike, n_levels: int) -> IntArray:
    r"""Move each category code to the previous or the next label, cyclically.

    :math:`\gamma' = (\gamma + s) \bmod L` with :math:`s = -1` if
    :math:`u < 1/2` and :math:`s = +1` otherwise (spec §13.4, the form
    ``wrong_level``), computed as ``numpy.mod(codes.astype(int64) + s, L)``.
    For :math:`L \ge 2` the label always changes; for :math:`L = 3` it is
    uniform over the two other labels.

    Parameters
    ----------
    codes : array-like of int
        Category codes from 0 to ``n_levels - 1``, one-dimensional (pandas'
        code dtype does not matter).
    uniform : array-like of float
        :math:`u^\text{val}`, one uniform in ``[0, 1)`` per code.
    n_levels : int
        The number of categories :math:`L`, at least 2.

    Returns
    -------
    numpy.ndarray
        int64 codes from 0 to ``n_levels - 1``.

    Raises
    ------
    TypeError
        If `codes` are not integers or `n_levels` is not an integer.
    ValueError
        If `n_levels` is below 2, a code is outside ``0 .. n_levels - 1`` or
        the arrays do not match.

    Examples
    --------
    >>> from insbench.corruption import shift_level
    >>> shift_level([0, 0, 2, 2], [0.2, 0.7, 0.2, 0.7], 3).tolist()
    [2, 1, 1, 0]
    """
    if isinstance(n_levels, bool | np.bool_) or not isinstance(n_levels, int | np.integer):
        raise TypeError(f"n_levels must be an int, got {type(n_levels).__name__}")
    size = int(n_levels)
    if size < 2:
        raise ValueError(f"n_levels must be at least 2, got {size}")
    gamma = np.asarray(codes)
    if gamma.size and gamma.dtype.kind not in "iu":
        raise TypeError(f"codes must be integers, got dtype {gamma.dtype}")
    gamma = gamma.astype(np.int64)
    if gamma.ndim != 1:
        raise ValueError(f"codes must be one-dimensional, got {gamma.ndim} dimensions")
    u = _check_uniforms(uniform, "uniform")
    _same_size("uniform", u, gamma.size)
    if gamma.size and not (int(gamma.min()) >= 0 and int(gamma.max()) < size):
        raise ValueError(f"codes must lie in [0, {size - 1}]")
    step = np.where(u < 0.5, -1, 1).astype(np.int64)
    return np.asarray(np.mod(gamma + step, size), dtype=np.int64)


def error_columns(columns: Iterable[object]) -> tuple[str, ...]:
    """Return the columns eligible for input errors that are present, in the given order.

    ``driver_age``, ``licence_years``, ``bonus_malus``, ``vehicle_age``,
    ``vehicle_power``, ``vehicle_brand``, ``fuel``, ``region``, ``density``,
    then ``vehicle_model`` and ``postcode`` when present (spec §13.4): 9, 10 or
    11 columns of a task's ``X``. ``area`` and the ``aux_*`` columns are never
    eligible.

    Parameters
    ----------
    columns : iterable of str
        The columns of ``X``, in order.

    Returns
    -------
    tuple of str
        The present eligible columns, in the given order; the card's
        ``corruption["errors"]["columns"]``.

    Raises
    ------
    ValueError
        If a column is repeated or is not a feature of spec §4 or §12.3
        (`insbench.missingness.missing_blocks`).

    Examples
    --------
    >>> from insbench.corruption import error_columns
    >>> from insbench.portfolio import FEATURES
    >>> error_columns([*FEATURES, "postcode", "aux_01"])[-3:]
    ('region', 'density', 'postcode')
    """
    names = list(columns)
    missing_blocks(names)  # validates
    return tuple(str(name) for name in names if name in ERROR_FORMS)


def _form_values(
    column: str, form: str, clean: NDArray[Any], uniform: FloatArray, n_levels: int
) -> NDArray[Any]:
    """Return the erroneous values of one form on the selected cells (codes if categorical)."""
    if form == "substitution":
        return substitute_digit(column, clean, uniform)
    if form == "default":
        return np.full(clean.size, ERROR_DEFAULTS[column], dtype=np.int64)
    if form == "sentinel":
        return np.full(clean.size, ERROR_SENTINELS[column], dtype=np.int64)
    if form == "unit":
        return np.asarray(clean / DENSITY_DIVISOR, dtype=np.float64)  # one IEEE division
    return shift_level(clean, uniform, n_levels)  # wrong_level


@dataclass(frozen=True, eq=False)
class _ColumnErrors:
    """The input errors of one column, before missingness: no per-cell log is kept."""

    column: str
    selected: int  # cells with u_sel < rho, no-ops included
    changed: IntArray  # positions whose value differs from the clean value
    form: IntArray  # the form index of each changed position


def _column_errors(
    column: str,
    values: pd.Series,
    draws: tuple[FloatArray, FloatArray, FloatArray],
    rate: float,
) -> tuple[Any, _ColumnErrors]:
    """Apply the input errors of one column; return the new column (``None``: unchanged)."""
    select, form, value = draws
    forms = ERROR_FORMS[column]
    chosen = np.flatnonzero(select < rate)
    index = form_index(form[chosen], len(forms))
    dtype = values.dtype
    categorical = isinstance(dtype, pd.CategoricalDtype)
    n_levels = len(dtype.categories) if categorical else 0
    clean = (
        np.asarray(values.cat.codes.to_numpy(), dtype=np.int64)
        if categorical
        else values.to_numpy()
    )
    old = clean[chosen]
    new = old.copy()
    u = value[chosen]
    for k, name in enumerate(forms):  # a loop over the forms, not over policies
        rows = index == k
        if rows.any():
            new[rows] = _form_values(column, name, old[rows], u[rows], n_levels)
    differs = new != old
    record = _ColumnErrors(column, int(chosen.size), chosen[differs], index[differs])
    if not differs.any():
        return None, record
    out = clean.copy()
    out[chosen] = new
    if categorical:
        # The clean CategoricalDtype keeps the categories and the ordered flag (spec §13.4).
        return pd.Categorical.from_codes(out, dtype=dtype), record
    return out, record


# --- exposure artefacts (spec §13.5) -------------------------------------------------


def overlap_days(uniform: ArrayLike) -> IntArray:
    r"""Return the overlap :math:`O = 1 + \min(82, \lfloor 83 u \rfloor)` of ``overlap`` artefacts.

    :math:`O` is uniform on 1..83 (`MAX_OVERLAP_DAYS`), mean 42 days.

    Parameters
    ----------
    uniform : array-like of float
        :math:`u^\text{val}`, uniforms in ``[0, 1)``, one-dimensional.

    Returns
    -------
    numpy.ndarray
        int64 day counts from 1 to 83.

    Raises
    ------
    ValueError
        If `uniform` is not one-dimensional or not in ``[0, 1)``.

    Examples
    --------
    >>> from insbench.corruption import overlap_days
    >>> overlap_days([0.0, 0.5, 1 - 2**-53]).tolist()
    [1, 42, 83]
    """
    u = _check_uniforms(uniform, "uniform")
    span = MAX_OVERLAP_DAYS
    return np.asarray(1 + np.minimum(span - 1, np.floor(span * u).astype(np.int64)))


def recorded_days(
    days: ArrayLike,
    select: ArrayLike,
    form: ArrayLike,
    value: ArrayLike,
    *,
    rate: float,
) -> tuple[IntArray, IntArray]:
    r"""Return the recorded day counts :math:`\tilde D` and the artefact of each policy.

    Policy :math:`i` has an artefact iff :math:`u^\text{sel}_i < \varepsilon`,
    with the form :math:`f_i = \min(1, \lfloor 2 u^\text{form}_i \rfloor)`
    (`EXPOSURE_FORMS`): ``full_term`` records 365 days (a no-op at
    :math:`D_i = 365`) and ``overlap`` records :math:`D_i + O_i` days with
    :math:`O_i` = `overlap_days` of :math:`u^\text{val}_i` (spec §13.5).
    Without an artefact :math:`\tilde D_i = D_i`. Artefacts only enlarge:
    :math:`D_i \le \tilde D_i \le 448`.

    Parameters
    ----------
    days : array-like of int
        The clean day counts :math:`D_i`, from 1 to 365, one-dimensional.
    select, form, value : array-like of float
        :math:`u^\text{sel}`, :math:`u^\text{form}` and :math:`u^\text{val}`,
        uniforms in ``[0, 1)``, one per policy: the three spawned children of
        the stream ``corruption/exposure``.
    rate : float
        The ``exposure_error_rate`` :math:`\varepsilon`, in ``[0, 1]``.

    Returns
    -------
    recorded : numpy.ndarray
        int64 recorded day counts, from 1 to 448.
    artefact : numpy.ndarray
        int64 form index of each policy's artefact (0 ``full_term``,
        1 ``overlap``), -1 without one.

    Raises
    ------
    TypeError
        If `days` are not integers or `rate` is not a real number.
    ValueError
        If a value is out of range or the arrays do not match.

    Examples
    --------
    >>> from insbench.corruption import recorded_days
    >>> recorded, artefact = recorded_days(
    ...     [100, 365, 300, 200], [0.0, 0.0, 0.0, 0.9], [0.2, 0.2, 0.7, 0.7], [0.5] * 4,
    ...     rate=0.5,
    ... )
    >>> recorded.tolist(), artefact.tolist()
    ([365, 365, 342, 200], [0, 0, 1, -1])
    """
    epsilon = _check_rate(rate, "rate")
    clean = np.asarray(days)
    clean = _check_day_array(clean, "days", clean.size, 1, YEAR_DAYS, "the clean day counts")
    draws = [_check_uniforms(u, name) for u, name in ((select, "select"), (form, "form"))]
    overlap = overlap_days(value)
    for name, u in (("select", draws[0]), ("form", draws[1]), ("value", overlap)):
        _same_size(name, u, clean.size)
    artefact = np.where(draws[0] < epsilon, form_index(draws[1], len(EXPOSURE_FORMS)), -1)
    recorded = np.where(artefact == 0, YEAR_DAYS, clean)
    recorded = np.where(artefact == 1, clean + overlap, recorded)
    return np.asarray(recorded, dtype=np.int64), np.asarray(artefact, dtype=np.int64)


# --- counts on the observed records (spec §13.4, §13.11) ------------------------------


def out_of_range(X: pd.DataFrame) -> dict[str, int]:  # noqa: N803
    """Count the observed values outside the logical range of each numeric feature.

    A missing cell is not out of range. On observed records only the
    sentinels (``driver_age``, ``vehicle_age`` 99) and the density unit error
    (a clean density below 100) can be (spec §13.4).

    Parameters
    ----------
    X : pandas.DataFrame
        Observed features with the six columns of
        `insbench.portfolio.NUMERIC_FEATURES`.

    Returns
    -------
    dict of str to int
        Column (in `NUMERIC_FEATURES` order) to the number of rows whose value
        lies outside `insbench.portfolio.FEATURE_RANGE`.

    Raises
    ------
    TypeError
        If `X` is not a DataFrame.
    ValueError
        If `X` lacks a numeric feature.

    Examples
    --------
    >>> import pandas as pd
    >>> from insbench.corruption import out_of_range
    >>> X = pd.DataFrame({"driver_age": [99, 40], "licence_years": [1.0, float("nan")],
    ...                   "bonus_malus": [50, 230], "vehicle_age": [0, 99],
    ...                   "vehicle_power": [4, 15], "density": [0.5, 3.0]})
    >>> out_of_range(X)
    {'driver_age': 1, 'licence_years': 0, 'bonus_malus': 0, 'vehicle_age': 1, \
'vehicle_power': 0, 'density': 1}
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"X must be a pandas DataFrame, got {type(X).__name__}")
    absent = [name for name in NUMERIC_FEATURES if name not in X.columns]
    if absent:
        raise ValueError(f"X lacks the numeric features {absent}")
    counts: dict[str, int] = {}
    for name in NUMERIC_FEATURES:  # NaN compares False: a missing cell is not counted
        values = X[name].to_numpy(dtype=np.float64)
        low, high = FEATURE_RANGE[name]
        counts[name] = int(np.count_nonzero((values < low) | (values > high)))
    return counts


def _observed_codes(column: pd.Series) -> IntArray:
    """Category codes as int64, -1 for a missing cell."""
    return np.asarray(column.cat.codes.to_numpy(), dtype=np.int64)


def inconsistencies(X: pd.DataFrame) -> dict[str, int | None]:  # noqa: N803
    """Count the logical inconsistencies of observed records (spec §13.4).

    Each is counted where both cells are observed (not missing):

    * ``licence_above_age``: ``licence_years > driver_age - 18``;
    * ``area_vs_density``: ``area`` is not the area class of the observed
      ``density`` (the rule that built ``area``: thresholds 50, 200, 500,
      2000 and 10 000, a density below 50 is ``A``);
    * ``model_outside_brand``: the catalogue brand of ``vehicle_model`` is not
      ``vehicle_brand``; ``None`` without the column;
    * ``postcode_outside_region``: the region of ``postcode`` in
      `insbench.geography.postcode_table` is not ``region``; ``None`` without
      the column.

    The clean features have none of them; they arise from input errors.

    Parameters
    ----------
    X : pandas.DataFrame
        Features with the ten base columns, the clean dtypes (the four eligible
        integer columns may be float64 with NaN) and, optionally,
        ``vehicle_model`` and ``postcode`` with their clean categories.

    Returns
    -------
    dict of str to int or None
        The four counts, in the order of `INCONSISTENCIES`.

    Raises
    ------
    TypeError
        If `X` is not a DataFrame.
    ValueError
        If `X` lacks a base feature or an hc column has unexpected categories.

    Examples
    --------
    >>> import pandas as pd
    >>> from insbench.corruption import inconsistencies
    >>> from insbench.portfolio import CATEGORIES
    >>> X = pd.DataFrame({
    ...     "driver_age": [30, 30], "licence_years": [13.0, 12.0], "bonus_malus": [50, 50],
    ...     "vehicle_age": [1, 1], "vehicle_power": [6, 6],
    ...     "vehicle_brand": pd.Categorical(["B01", "B01"], list(CATEGORIES["vehicle_brand"])),
    ...     "fuel": pd.Categorical(["petrol"] * 2, list(CATEGORIES["fuel"])),
    ...     "region": pd.Categorical(["R01"] * 2, list(CATEGORIES["region"])),
    ...     "density": [1.5, 120.0],
    ...     "area": pd.Categorical(["C", "B"], list(CATEGORIES["area"]), ordered=True),
    ... })
    >>> inconsistencies(X)
    {'licence_above_age': 1, 'area_vs_density': 1, 'model_outside_brand': None, \
'postcode_outside_region': None}
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"X must be a pandas DataFrame, got {type(X).__name__}")
    absent = [name for name in FEATURES if name not in X.columns]
    if absent:
        raise ValueError(f"X lacks the base features {absent}")
    age = X["driver_age"].to_numpy(dtype=np.float64)
    licence = X["licence_years"].to_numpy(dtype=np.float64)
    observed = ~np.isnan(age) & ~np.isnan(licence)
    counts: dict[str, int | None] = {
        "licence_above_age": int(np.count_nonzero(observed & (licence > age - 18.0)))
    }
    density = X["density"].to_numpy(dtype=np.float64)
    area = _observed_codes(X["area"])
    observed = ~np.isnan(density) & (area >= 0)
    expected = _area_codes(np.where(observed, density, 1.0))
    counts["area_vs_density"] = int(np.count_nonzero(observed & (area != expected)))
    counts["model_outside_brand"] = None
    if "vehicle_model" in X.columns:
        column = X["vehicle_model"]
        catalogue = vehicle_model_catalogue(len(_model_labels(column)))
        _check_categories("vehicle_model", column, catalogue.labels, ordered=False)
        model = _observed_codes(column)
        brand = _observed_codes(X["vehicle_brand"])
        observed = (model >= 0) & (brand >= 0)
        model_brand = catalogue.brand_codes[np.where(observed, model, 0)]
        counts["model_outside_brand"] = int(np.count_nonzero(observed & (model_brand != brand)))
    counts["postcode_outside_region"] = None
    if "postcode" in X.columns:
        column = X["postcode"]
        _check_categories("postcode", column, _postcode_labels(column), ordered=False)
        # The region column of postcode_table(n), as codes (cached in the geometry).
        postcode_region = geometry(len(column.dtype.categories)).region
        postcode = _observed_codes(column)
        region = _observed_codes(X["region"])
        observed = (postcode >= 0) & (region >= 0)
        home = postcode_region[np.where(observed, postcode, 0)]
        counts["postcode_outside_region"] = int(np.count_nonzero(observed & (home != region)))
    return counts


# --- results -------------------------------------------------------------------------


@dataclass(frozen=True)
class MissingCounts:
    """Missing cells of the original records (spec §13.6, §13.11).

    Attributes
    ----------
    cells : int
        Missing eligible cells over the :math:`n` original records.
    eligible_cells : int
        :math:`n` times the number of eligible columns (every column but the
        anchors ``driver_age`` and ``region``).
    rows : int
        Original records with at least one missing cell.
    by_column : dict of str to int
        Eligible column, in ``X`` order, to its number of missing cells.

    Examples
    --------
    >>> from insbench.corruption import MissingCounts
    >>> counts = MissingCounts(cells=3, eligible_cells=20, rows=2, by_column={"fuel": 3})
    >>> counts.cells / counts.eligible_cells
    0.15
    """

    cells: int
    eligible_cells: int
    rows: int
    by_column: dict[str, int]


@dataclass(frozen=True)
class ErrorCounts:
    """Input errors of the original records, on their final observed values (spec §13.11).

    Attributes
    ----------
    changed_cells : dict of str to dict of str to int
        Eligible column (spec §13.4, ``X`` order) to form (in form order,
        `ERROR_FORMS`) to the number of cells whose final observed value is not
        missing and differs from the clean value. A no-op default or sentinel,
        and a changed cell that is later missing, do not count.
    out_of_range : dict of str to int
        The counts of `out_of_range` on the observed records.
    inconsistent : dict of str to int or None
        The counts of `inconsistencies` on the observed records.

    Examples
    --------
    >>> from insbench.corruption import ErrorCounts
    >>> ErrorCounts({"fuel": {"wrong_level": 2}}, {}, {}).changed_cells["fuel"]
    {'wrong_level': 2}
    """

    changed_cells: dict[str, dict[str, int]]
    out_of_range: dict[str, int]
    inconsistent: dict[str, int | None]


@dataclass(frozen=True)
class ExposureCounts:
    """Exposure artefacts that changed the recorded days, by form (spec §13.5, §13.11).

    Attributes
    ----------
    full_term : int
        Original records with a ``full_term`` artefact and :math:`D_i < 365`
        (a ``full_term`` artefact on a 365-day policy changes nothing).
    overlap : int
        Original records with an ``overlap`` artefact (never a no-op).

    Examples
    --------
    >>> from insbench.corruption import ExposureCounts
    >>> ExposureCounts(full_term=3, overlap=4)
    ExposureCounts(full_term=3, overlap=4)
    """

    full_term: int
    overlap: int


@dataclass(frozen=True)
class ObservedStatistics:
    r"""Typed defect counts of the observed records (spec §13.3, §13.11).

    The counts behind ``calibration["achieved"]["observed"]`` of the card
    (`to_dict`), over the :math:`n` original records unless stated; a block is
    ``None`` when its knob is 0. Never per-cell logs: which cells differ
    follows from comparing the observed with the clean data.

    Attributes
    ----------
    n_rows : int
        :math:`n_\text{rec} = n + n_\text{copy}`, the records of the observed
        data.
    n_copies : int
        :math:`n_\text{copy}`, the number of copy records.
    missing : MissingCounts or None
        ``None`` at ``missing_rate`` 0.
    errors : ErrorCounts or None
        ``None`` at ``error_rate`` 0.
    exposure : ExposureCounts or None
        ``None`` at ``exposure_error_rate`` 0.
    recorded_total_exposure : float
        :math:`\sum_r \tilde e_r` over the :math:`n_\text{rec}` records,
        copies included (``math.fsum``, so the order does not matter).
    selected_cells : dict of str to int
        Eligible column of spec §13.4 (``X`` order) to the number of originals
        with :math:`u^\text{sel} < \rho`, no-ops and later-missing cells
        included; empty at ``error_rate`` 0. Not in the card: for the tuning
        screen and the rate tests.
    selected_artefacts : int
        Policies with :math:`u^\text{sel} < \varepsilon`, no-ops included; 0
        at ``exposure_error_rate`` 0. Not in the card.

    Examples
    --------
    >>> from insbench.corruption import ObservedStatistics
    >>> stats = ObservedStatistics(
    ...     n_rows=12, n_copies=2, missing=None, errors=None, exposure=None,
    ...     recorded_total_exposure=6.0, selected_cells={}, selected_artefacts=0,
    ... )
    >>> stats.n_policies, stats.to_dict(n_claims=3)["recorded_frequency"]
    (10, 0.5)
    """

    n_rows: int
    n_copies: int
    missing: MissingCounts | None
    errors: ErrorCounts | None
    exposure: ExposureCounts | None
    recorded_total_exposure: float
    selected_cells: dict[str, int]
    selected_artefacts: int

    @property
    def n_policies(self) -> int:
        """The number of policies :math:`n`, the original records."""
        return self.n_rows - self.n_copies

    def to_dict(self, *, n_claims: int) -> dict[str, Any]:
        r"""Return ``calibration["achieved"]["observed"]`` of the card (spec §13.11).

        Parameters
        ----------
        n_claims : int
            :math:`\sum_r` ``claim_count`` over the records: the clean claim
            count of the policies (a copy has none).

        Returns
        -------
        dict
            Plain JSON values, keys in the order of spec §13.11: ``n_rows``,
            ``n_copies``; ``missing`` (``cell_share``, ``row_share``,
            ``by_column`` shares) or ``None``; ``errors`` (``changed_cells``,
            ``out_of_range``, ``inconsistent``) or ``None``; ``exposure``
            (``full_term``, ``overlap``, ``recorded_total_exposure``) or
            ``None``; ``recorded_frequency`` (``n_claims`` over
            `recorded_total_exposure`). Shares are counts over :math:`n` (over
            the eligible cells for ``cell_share``).

        Examples
        --------
        >>> from insbench.corruption import MissingCounts, ObservedStatistics
        >>> stats = ObservedStatistics(
        ...     n_rows=4, n_copies=0, errors=None, exposure=None,
        ...     missing=MissingCounts(cells=2, eligible_cells=8, rows=1,
        ...                           by_column={"bonus_malus": 1, "fuel": 1}),
        ...     recorded_total_exposure=2.0, selected_cells={}, selected_artefacts=0,
        ... )
        >>> stats.to_dict(n_claims=1)["missing"]
        {'cell_share': 0.25, 'row_share': 0.25, 'by_column': {'bonus_malus': 0.25, 'fuel': 0.25}}
        """
        claims = int(n_claims)
        n = self.n_policies
        missing = None
        if self.missing is not None:
            missing = {
                "cell_share": self.missing.cells / self.missing.eligible_cells,
                "row_share": self.missing.rows / n,
                "by_column": {name: count / n for name, count in self.missing.by_column.items()},
            }
        errors = None
        if self.errors is not None:
            errors = {
                "changed_cells": {
                    name: dict(forms) for name, forms in self.errors.changed_cells.items()
                },
                "out_of_range": dict(self.errors.out_of_range),
                "inconsistent": dict(self.errors.inconsistent),
            }
        exposure = None
        if self.exposure is not None:
            exposure = {
                "full_term": self.exposure.full_term,
                "overlap": self.exposure.overlap,
                "recorded_total_exposure": self.recorded_total_exposure,
            }
        return {
            "n_rows": self.n_rows,
            "n_copies": self.n_copies,
            "missing": missing,
            "errors": errors,
            "exposure": exposure,
            "recorded_frequency": claims / self.recorded_total_exposure,
        }


@dataclass(frozen=True, eq=False)
class Observed:
    r"""The observed records of the :math:`n` policies (spec §13.3); internal.

    Built by `observe`. Position :math:`i - 1` is policy :math:`i`'s original
    record; the copy of a policy with ``duplicated`` True repeats it with the
    id ``COPY_ID_OFFSET + i``, the recorded exposure and no claim
    (`record_layout`). Arrays are read-only.

    Attributes
    ----------
    X : pandas.DataFrame
        The observed features :math:`\tilde x`, :math:`n` rows: the clean
        columns in the clean order, built from the clean ``X`` with
        ``copy(deep=False)`` and only the changed columns replaced. At
        ``missing_rate`` > 0 the eligible integer columns are float64
        (`insbench.missingness.missing_dtypes`); every other dtype is the
        clean one. The mask of missing cells is ``X.isna()``.
    days : numpy.ndarray
        int64, shape ``(n,)``: the recorded day counts :math:`\tilde D_i`,
        from 1 to 448, at least the clean :math:`D_i`.
    exposure : numpy.ndarray
        float64, shape ``(n,)``: :math:`\tilde e_i = \tilde D_i / 365`, one
        IEEE division, as the clean exposure.
    duplicated : numpy.ndarray
        bool, shape ``(n,)``: the copy flags :math:`B_i`.
    statistics : ObservedStatistics
        The defect counts.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.config import resolve_knobs
    >>> from insbench.corruption import observe
    >>> from insbench.portfolio import sample_features
    >>> from insbench.rng import sample_stream
    >>> X = sample_features(
    ...     lambda name: sample_stream(0, "features", name), 500, dependence_strength=1.0
    ... )
    >>> days, start_day = np.full(500, 200), np.zeros(500, dtype=np.int64)
    >>> knobs = resolve_knobs(0, {"exposure_error_rate": 0.2})
    >>> observed = observe(X, days, start_day, knobs=knobs, seed=1)
    >>> observed.statistics.selected_artefacts, observed.statistics.exposure
    (103, ExposureCounts(full_term=53, overlap=50))
    >>> bool((observed.days >= days).all()), observed.X is X
    (True, False)
    """

    X: pd.DataFrame
    days: IntArray
    exposure: FloatArray
    duplicated: BoolArray
    statistics: ObservedStatistics

    @property
    def n_policies(self) -> int:
        """The number of policies :math:`n`."""
        return int(self.days.size)


def record_layout(duplicated: ArrayLike) -> tuple[IntArray, IntArray]:
    """Return the records of the observed data: each original followed by its copy, if any.

    Parameters
    ----------
    duplicated : array-like of bool
        The copy flags :math:`B_i` of the :math:`n` policies
        (`Observed.duplicated`).

    Returns
    -------
    position : numpy.ndarray
        int64, shape ``(n_rec,)``: the position ``i - 1`` of the policy of
        each record, non-decreasing.
    policy_id : numpy.ndarray
        int64, shape ``(n_rec,)``: ``i`` for an original record and
        ``COPY_ID_OFFSET + i`` for a copy (spec §13.7).

    Raises
    ------
    TypeError
        If `duplicated` is not a bool array.
    ValueError
        If `duplicated` is not one-dimensional, or a policy is duplicated and
        ``n`` is not below `COPY_ID_OFFSET`.

    Examples
    --------
    >>> from insbench.corruption import record_layout
    >>> position, policy_id = record_layout([False, True, False])
    >>> position.tolist(), policy_id.tolist()
    ([0, 1, 1, 2], [1, 2, 1000000002, 3])
    """
    flags = np.asarray(duplicated)
    if flags.dtype != np.bool_:
        raise TypeError(f"duplicated must be a bool array, got dtype {flags.dtype}")
    if flags.ndim != 1:
        raise ValueError(f"duplicated must be one-dimensional, got {flags.ndim} dimensions")
    n = flags.size
    if n >= COPY_ID_OFFSET and flags.any():
        raise ValueError(
            f"a task with copies must have fewer than {COPY_ID_OFFSET} policies (copies get the "
            f"ids {COPY_ID_OFFSET} + policy_id), got {n}"
        )
    position = np.repeat(np.arange(n, dtype=np.int64), 1 + flags.astype(np.int64))
    copy = np.zeros(position.size, dtype=np.bool_)
    copy[1:] = position[1:] == position[:-1]
    policy_id = position + 1 + np.where(copy, np.int64(COPY_ID_OFFSET), np.int64(0))
    return position, np.asarray(policy_id, dtype=np.int64)


# --- the observation layer -----------------------------------------------------------


def has_defects(knobs: Knobs) -> bool:
    """Return whether a task with these knobs is a defect task (spec §13, *Defaults*).

    Parameters
    ----------
    knobs : Knobs
        Resolved knobs.

    Returns
    -------
    bool
        True iff at least one of `DEFECT_KNOBS` is positive;
        ``missing_mechanism`` is not a defect knob.

    Raises
    ------
    TypeError
        If `knobs` is not a `insbench.config.Knobs`.

    Examples
    --------
    >>> from insbench.config import resolve_knobs
    >>> from insbench.corruption import has_defects
    >>> has_defects(resolve_knobs(3, {"missing_mechanism": "MNAR"}))
    False
    >>> has_defects(resolve_knobs(3, {"duplicate_rate": 0.01}))
    True
    """
    if not isinstance(knobs, Knobs):
        raise TypeError(f"knobs must be an insbench.config.Knobs, got {type(knobs).__name__}")
    return any(getattr(knobs, name) > 0.0 for name in DEFECT_KNOBS)


def _draws(seed: int, n: int, *path: str) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Draw ``random(n)`` once with each spawned child (select, form, value) of a stream."""
    select, form, value = sample_stream(seed, "corruption", *path).spawn(3)
    return select.random(n), form.random(n), value.random(n)


def _read_only(values: NDArray[Any]) -> NDArray[Any]:
    out = np.array(values, copy=True)
    out.setflags(write=False)
    return out


def _error_counts(
    records: tuple[_ColumnErrors, ...],
    masks: Mapping[str, BoolArray],
    block_of: Mapping[str, str],
    observed: pd.DataFrame,
) -> ErrorCounts:
    changed: dict[str, dict[str, int]] = {}
    for record in records:  # a loop over columns, not over policies
        forms = ERROR_FORMS[record.column]
        form = record.form
        block = block_of.get(record.column)
        if block is not None and block in masks:  # a changed cell later missing does not count
            form = form[~masks[block][record.changed]]
        counts = np.bincount(form, minlength=len(forms))
        changed[record.column] = {
            name: int(count) for name, count in zip(forms, counts, strict=True)
        }
    return ErrorCounts(
        changed_cells=changed,
        out_of_range=out_of_range(observed),
        inconsistent=inconsistencies(observed),
    )


def _missing_counts(
    masks: Mapping[str, BoolArray], block_of: Mapping[str, str], columns: tuple[str, ...], n: int
) -> MissingCounts:
    per_block = {name: int(np.count_nonzero(mask)) for name, mask in masks.items()}
    by_column = {name: per_block[block_of[name]] for name in columns}
    any_missing = np.zeros(n, dtype=np.bool_)
    for mask in masks.values():  # a loop over blocks, not over policies
        any_missing |= mask
    return MissingCounts(
        cells=sum(by_column.values()),
        eligible_cells=n * len(columns),
        rows=int(np.count_nonzero(any_missing)),
        by_column=by_column,
    )


def observe(
    X: pd.DataFrame,  # noqa: N803
    days: ArrayLike,
    start_day: ArrayLike,
    *,
    knobs: Knobs,
    seed: int,
) -> Observed | None:
    r"""Derive the observed records from the clean observables (spec §13.3, step 13).

    Returns ``None``, and creates no stream, iff the four defect knobs
    (`DEFECT_KNOBS`) are 0, whatever ``missing_mechanism`` is. Otherwise, on
    the :math:`n` original records: input errors (spec §13.4), exposure
    artefacts (spec §13.5), missing values (spec §13.6) and the copy flags
    (spec §13.7), in this order and with the streams of the module docstring.
    Policy :math:`i`'s records depend only on its clean
    :math:`(x_i, D_i, k_i)` and its own uniforms, so they are prefix-stable in
    :math:`n`, nested across each rate and independent of the other defect
    knobs.

    Parameters
    ----------
    X : pandas.DataFrame
        The **clean** features of step 4 (after any covariate-drift
        transport): the ten base features of `insbench.portfolio.FEATURES`
        with their clean dtypes, optionally ``vehicle_model``, ``postcode`` and
        ``aux_*`` columns, without a missing value. Not modified.
    days : array-like of int
        The clean day counts :math:`D_i` (``days_at_risk(exposure)``), from 1
        to 365, shape ``(n,)``.
    start_day : array-like of int
        The start days :math:`k_i`, from 0 to 1825, shape ``(n,)``.
    knobs : Knobs
        The resolved knobs; only the five observation knobs are read.
    seed : int
        The sample seed, in ``[0, 2**128)``.

    Returns
    -------
    Observed or None
        The observed records of the :math:`n` originals and the copy flags,
        or ``None`` without defects. It never reads the counts, the frailty,
        the amounts, the claim times, the truth, the world or the split.

    Raises
    ------
    TypeError
        If an argument has the wrong type, or a column of `X` an unexpected
        dtype.
    ValueError
        If `X` is not a clean feature frame (an unknown, repeated or absent
        column, a missing value, a value outside its logical range or support,
        unexpected categories), or `days` or `start_day` has the wrong shape or
        range, or `seed` is out of range.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.config import resolve_knobs
    >>> from insbench.corruption import observe
    >>> from insbench.portfolio import sample_features
    >>> from insbench.rng import sample_stream
    >>> X = sample_features(
    ...     lambda name: sample_stream(0, "features", name), 1000, dependence_strength=1.0
    ... )
    >>> days, start_day = np.full(1000, 365), np.zeros(1000, dtype=np.int64)
    >>> observed = observe(X, days, start_day, knobs=resolve_knobs(1, {"error_rate": 0.1}),
    ...                    seed=0)
    >>> observed.statistics.selected_cells["vehicle_age"]  # no-op defaults included
    112
    >>> observed.statistics.errors.changed_cells["vehicle_age"]
    {'substitution': 38, 'default': 35, 'sentinel': 34}
    >>> (observed.X.dtypes == X.dtypes).all()  # errors keep the schema
    np.True_
    """
    if not isinstance(knobs, Knobs):
        raise TypeError(f"knobs must be an insbench.config.Knobs, got {type(knobs).__name__}")
    sample_seed = check_seed(seed)
    frame = _check_frame(X)
    n = len(frame)
    clean_days = _check_day_array(days, "days", n, 1, YEAR_DAYS, "the clean day counts")
    start = _check_day_array(start_day, "start_day", n, 0, N_START_DAYS - 1, "the start days")
    if not has_defects(knobs):
        return None
    p, rho = knobs.missing_rate, knobs.error_rate
    delta, epsilon = knobs.duplicate_rate, knobs.exposure_error_rate

    # 1. Input errors: the selections and the values read the clean X.
    observed = frame.copy(deep=False)
    records: list[_ColumnErrors] = []
    for column in error_columns(frame.columns) if rho > 0.0 else ():  # X order
        values, record = _column_errors(
            column, frame[column], _draws(sample_seed, n, "errors", column), rho
        )
        if values is not None:
            observed[column] = values
        records.append(record)

    # 2. Exposure artefacts: read the clean days.
    artefact: IntArray | None = None
    recorded = clean_days
    if epsilon > 0.0:
        select, form, value = _draws(sample_seed, n, "exposure")
        recorded, artefact = recorded_days(clean_days, select, form, value, rate=epsilon)

    # 3. Missing values: the masks read the clean X and the start days; a masked cell is NaN
    # whatever its error.
    masks: dict[str, BoolArray] = {}
    if p > 0.0:
        mechanism = knobs.missing_mechanism
        masks = missing_masks(frame, start, rate=p, mechanism=mechanism, seed=sample_seed)
        observed = apply_missing(observed, masks, rate=p)

    # 4. Duplicates: the copy flags; a copy repeats the observed record of steps 1-3.
    if delta > 0.0:
        duplicated = sample_stream(sample_seed, "corruption", "duplicates").random(n) < delta
    else:
        duplicated = np.zeros(n, dtype=np.bool_)

    exposure = recorded / float(YEAR_DAYS)  # one IEEE division, as the clean exposure
    block_of = {
        name: block.name for block in missing_blocks(frame.columns) for name in block.columns
    }
    n_copies = int(np.count_nonzero(duplicated))
    statistics = ObservedStatistics(
        n_rows=n + n_copies,
        n_copies=n_copies,
        missing=(
            None
            if p == 0.0
            else _missing_counts(masks, block_of, eligible_columns(frame.columns), n)
        ),
        errors=(_error_counts(tuple(records), masks, block_of, observed) if rho > 0.0 else None),
        exposure=(
            None
            if artefact is None
            else ExposureCounts(
                full_term=int(np.count_nonzero((artefact == 0) & (recorded != clean_days))),
                overlap=int(np.count_nonzero(artefact == 1)),
            )
        ),
        recorded_total_exposure=math.fsum(np.concatenate((exposure, exposure[duplicated]))),
        selected_cells={record.column: record.selected for record in records},
        selected_artefacts=0 if artefact is None else int(np.count_nonzero(artefact >= 0)),
    )
    return Observed(
        X=observed,
        days=_read_only(recorded),
        exposure=_read_only(exposure),
        duplicated=_read_only(duplicated),
        statistics=statistics,
    )
