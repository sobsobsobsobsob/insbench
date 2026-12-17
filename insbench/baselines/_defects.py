"""The defect rules of the baselines (spec §13.9; D-127, D-141).

The observed data of a task with defects (spec §13.4-§13.6) carry missing
values (NaN in a numeric column, a missing category in a categorical),
*invalid* values (a sentinel age of 99, a density divided by 100) and
recorded exposures above one year. The baselines handle them internally, by
rules that act only on a cell or row that carries a defect, so on data
without defects (every task of levels 0-3, and every task with the defect
knobs at 0) every baseline gives its v0.3 results bit for bit. Duplicate
records are not detected: they are ordinary training rows.

The rules, applied at ``fit`` and at ``predict``:

1. **Invalid -> missing.** A value of one of the six
   `insbench.portfolio.NUMERIC_FEATURES` outside its
   `insbench.portfolio.FEATURE_RANGE` (inclusive bounds, +-inf included) is
   treated as missing (`invalid_mask`, `observed_numeric`). Clean data never
   trigger it. An extra numeric column (``aux_*``, a user's column) has no
   range: there NaN is missing and +-inf raises ``ValueError`` in the
   regressions, as in v0.3 (the LightGBM models read such a column as it
   is, +-inf included, also as in v0.3).
2. **Imputation values**, learned at ``fit`` on the rows the model fits
   (`learn_rules`): the lower median of the valid values of a numeric
   column (`lower_median`), the exposure-weighted mode of a schema
   categorical (`weighted_mode`, weights ``min(e, 1)``); a column without a
   valid training value raises ``ValueError`` naming it.
   `DefectRules.impute` applies them to every missing or invalid cell.
3. **High-cardinality columns** (``vehicle_model``, ``postcode``) are not
   imputed: a missing level takes its parent's effect (the flat design of
   `insbench.baselines._highcard` gives it a zero block row).
4. **Missing indicators** (regressions only): one 0/1 column
   ``missing[<col>]`` per used column with NaN among the training rows (not
   for invalid values), identical training vectors merged (the first name
   in ``X`` order kept), kept only with at least one training claim
   (`learn_rules`, `DefectRules.indicator_matrix`).
5. **Exposure capped at 1** wherever a baseline reads it:
   `capped_exposure` (`insbench.baselines._base`), which
   `insbench.baselines._base.training_arrays` applies.
6. **Unknown labels still raise** (`category_codes_or_missing`);
   `insbench.portfolio.category_codes` is unchanged and called only on
   values without missing cells.
7. **No warnings.** Nothing here warns.

Users: `PoissonGLM`, `PoissonGAM` and `GammaGLM` through
`insbench.baselines._regression.DefectDesign`, which wraps their v0.3 design;
`Null` through the capped exposure. The other baselines build on the same
functions: `PoissonGLMM` (its fixed part as the regressions, ``b = 0`` for a
missing hc level), the LightGBM models (rule 1, then NaN natively:
`observed_numeric`, `category_codes_or_missing`, `capped_exposure`).

The module reads no random numbers and uses no ``hash()``: candidate
indicators are grouped by the bytes of ``numpy.packbits`` and compared with
``numpy.array_equal``.
"""

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from insbench.baselines._base import (
    EXPOSURE_CAP,
    FloatArray,
    capped_exposure,
    extra_numeric_columns,
    numeric_values,
)
from insbench.portfolio import (
    CATEGORICAL_FEATURES,
    CATEGORIES,
    FEATURE_RANGE,
    HIGH_CARDINALITY_FEATURES,
    NUMERIC_FEATURES,
    category_codes,
)

BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]

__all__ = [
    "EXPOSURE_CAP",
    "DefectRules",
    "MissingIndicator",
    "capped_exposure",
    "category_codes_or_missing",
    "fsum_by_level",
    "indicator_name",
    "invalid_mask",
    "learn_rules",
    "lower_median",
    "observed_numeric",
    "used_columns",
    "weighted_mode",
]


# --- single columns --------------------------------------------------------------------


def indicator_name(column: str) -> str:
    """Return the name of the missing indicator of a column: ``"missing[<column>]"``.

    Examples
    --------
    >>> from insbench.baselines._defects import indicator_name
    >>> indicator_name("vehicle_age")
    'missing[vehicle_age]'
    """
    return f"missing[{column}]"


def _series(X: pd.DataFrame, name: str) -> Any:  # noqa: N803
    """Return the column `name` of `X` as a Series, or raise if it is repeated."""
    series = X[name]
    if isinstance(series, pd.DataFrame):
        raise ValueError(f"X must have exactly one column named {name!r}")
    return series


def _nan_mask(series: Any) -> BoolArray:
    """Return whether each value is missing: NaN, None or a missing category (not +-inf)."""
    return np.asarray(series.isna().to_numpy(dtype=np.bool_), dtype=np.bool_)


def _float_values(series: Any) -> FloatArray:
    """Return a numeric column as float64, a missing value as NaN."""
    return np.asarray(series.to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64)


def invalid_mask(name: str, values: npt.ArrayLike) -> BoolArray:
    """Rule 1: whether each value lies outside the logical range of its feature.

    For one of the six `insbench.portfolio.NUMERIC_FEATURES`, a value is
    invalid if it lies outside its `insbench.portfolio.FEATURE_RANGE`
    (inclusive bounds), +-inf included; NaN is missing, not invalid. A column
    without a range (``aux_*``, a user's column) has no invalid value.
    Clean data never have one, also under covariate drift: the transported
    features stay in their ranges (spec §13.9).

    Parameters
    ----------
    name : str
        The column.
    values : array_like
        Its values, convertible to float64.

    Returns
    -------
    numpy.ndarray
        bool, the shape of `values`.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.baselines._defects import invalid_mask
    >>> invalid_mask("vehicle_age", [0, 30, 99, np.nan])  # the sentinel 99 is invalid
    array([False, False,  True, False])
    >>> invalid_mask("density", [0.5, 1.0, np.inf])  # a unit error divides by 100
    array([ True, False,  True])
    >>> invalid_mask("aux_01", [1e300, -np.inf])
    array([False, False])
    """
    array = np.asarray(values, dtype=np.float64)
    if name not in FEATURE_RANGE:
        return np.zeros(array.shape, dtype=np.bool_)
    low, high = FEATURE_RANGE[name]
    return np.asarray((array < low) | (array > high), dtype=np.bool_)


def observed_numeric(X: pd.DataFrame, name: str, model: str) -> FloatArray:  # noqa: N803
    """Return a numeric column with every missing and invalid value as NaN (rule 1).

    For one of the six `insbench.portfolio.NUMERIC_FEATURES`, a missing value
    and a value outside its `insbench.portfolio.FEATURE_RANGE` (+-inf
    included) are NaN. Any other numeric column has no range: a missing value
    is NaN and an infinite value raises ``ValueError``. The LightGBM models
    read the six features through this function; an extra numeric column
    they read as it is, NaN and +-inf included, as in v0.3.

    Parameters
    ----------
    X : pandas.DataFrame
        The features.
    name : str
        A numeric column of `X`.
    model : str
        Name of the model, for messages.

    Returns
    -------
    numpy.ndarray
        float64 of shape ``(len(X),)``, a new array when a value was changed.

    Raises
    ------
    ValueError
        If `X` has the column twice, or a column without a range has an
        infinite value.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from insbench.baselines._defects import observed_numeric
    >>> X = pd.DataFrame({"driver_age": [25, 99, 40], "aux_01": [0.5, np.nan, 2.0]})
    >>> observed_numeric(X, "driver_age", "LightGBMPoisson")
    array([25., nan, 40.])
    >>> observed_numeric(X, "aux_01", "LightGBMPoisson")
    array([0.5, nan, 2. ])
    """
    if name not in FEATURE_RANGE:
        _series(X, name)
        return numeric_values(X, name, model, missing=True)
    values = _float_values(_series(X, name))
    invalid = invalid_mask(name, values)
    if invalid.any():
        values = np.where(invalid, np.nan, values)
    return values


def category_codes_or_missing(name: str, values: Any) -> IntArray:
    """Return the codes of a categorical feature, -1 for a missing value (rule 6).

    Like `insbench.portfolio.category_codes`, which is unchanged and still
    raises on a missing value: the code of a value is its position in
    ``CATEGORIES[name]``, and a label outside the list raises ``ValueError``
    with the same message. A missing value (NaN, None, a missing category)
    has the code -1. Without missing values the result is
    ``category_codes(name, values)`` itself.

    Parameters
    ----------
    name : str
        A categorical feature, a key of `insbench.portfolio.CATEGORIES`.
    values : array_like
        A pandas categorical (``Series`` or ``Categorical``) or an array of
        labels.

    Returns
    -------
    numpy.ndarray
        int64 codes; -1 for a missing value.

    Raises
    ------
    ValueError
        If `name` is not a categorical feature, or a value is not in the
        category list.

    Examples
    --------
    >>> import pandas as pd
    >>> from insbench.baselines._defects import category_codes_or_missing
    >>> category_codes_or_missing("fuel", pd.Categorical(["hybrid", None, "petrol"]))
    array([ 2, -1,  0])
    >>> category_codes_or_missing("fuel", ["diesel", "electric", None])  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    ValueError: 'fuel' has a value outside its category list: 'electric'; ...
    """
    data = values.array if isinstance(values, pd.Series) else values
    missing = np.asarray(pd.isna(data), dtype=np.bool_)
    if missing.ndim != 1 or not missing.any():
        return category_codes(name, values)
    if name not in CATEGORIES:
        return category_codes(name, values)  # raises: not a categorical feature
    levels = CATEGORIES[name]
    if isinstance(data, pd.Categorical) and tuple(data.categories) == levels:
        return np.asarray(data.codes, dtype=np.int64)
    codes = np.full(missing.shape, -1, dtype=np.int64)
    codes[~missing] = category_codes(name, np.asarray(data, dtype=object)[~missing])
    return codes


# --- imputation values -----------------------------------------------------------------


def lower_median(values: npt.ArrayLike) -> float:
    """Return the lower median: the ``ceil(m / 2)``-th smallest of ``m`` values (rule 2).

    Unweighted, one value per row, so it is a value the column takes (for
    an integer feature, an integer).

    Parameters
    ----------
    values : array_like
        At least one value, none NaN.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If there is no value.

    Examples
    --------
    >>> from insbench.baselines._defects import lower_median
    >>> lower_median([4, 1, 3, 2]), lower_median([5, 1, 3])
    (2.0, 3.0)
    """
    array = np.asarray(values, dtype=np.float64).ravel()
    if array.size == 0:
        raise ValueError("the lower median needs at least one value")
    rank = (array.size - 1) // 2  # 0-based position of the ceil(m / 2)-th smallest
    return float(np.partition(array, rank)[rank])


def fsum_by_level(codes: npt.ArrayLike, weights: npt.ArrayLike, n_levels: int) -> FloatArray:
    """Return the sum of the weights of every level, each an exactly rounded sum.

    The sum of a level is ``math.fsum`` of its rows' weights, so it does not
    depend on the order of the rows. `insbench.baselines._highcard.level_exposure`
    is this function.

    Parameters
    ----------
    codes : array_like
        Integer level of every row, from 0 to ``n_levels - 1``.
    weights : array_like
        Weight of every row, the same shape as `codes`.
    n_levels : int
        Number of levels.

    Returns
    -------
    numpy.ndarray
        float64 of shape ``(n_levels,)``; 0 for a level without rows.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.baselines._defects import fsum_by_level
    >>> fsum_by_level(np.array([2, 0, 2]), np.array([0.1, 0.5, 0.2]), 4)
    array([0.5, 0. , 0.3, 0. ])
    """
    levels = np.asarray(codes, dtype=np.intp)
    order = np.argsort(levels, kind="stable")
    bounds = np.searchsorted(levels[order], np.arange(n_levels + 1), side="left").tolist()
    values = np.asarray(weights, dtype=np.float64)[order].tolist()
    return np.array(
        [math.fsum(values[start:stop]) for start, stop in itertools.pairwise(bounds)],
        dtype=np.float64,
    )


def weighted_mode(codes: npt.ArrayLike, weights: npt.ArrayLike, n_levels: int) -> int:
    """Return the level with the largest total weight, the smallest code on a tie (rule 2).

    The total of a level is `fsum_by_level`, exactly rounded. The rules call
    it with the capped exposure ``min(e, 1)`` of the training rows with an
    observed level.

    Parameters
    ----------
    codes : array_like
        Integer level of every row, from 0 to ``n_levels - 1``; at least one.
    weights : array_like
        Positive weight of every row.
    n_levels : int
        Number of levels.

    Returns
    -------
    int
        The code of the mode.

    Raises
    ------
    ValueError
        If there is no row.

    Examples
    --------
    Levels 0 and 2 tie at 1.5 (exactly, whatever the order); the smaller
    code wins:

    >>> import numpy as np
    >>> from insbench.baselines._defects import weighted_mode
    >>> weighted_mode(np.array([2, 0, 2, 1, 0]), np.array([0.5, 1.0, 1.0, 1.0, 0.5]), 3)
    0
    """
    levels = np.asarray(codes, dtype=np.intp)
    if levels.size == 0:
        raise ValueError("the weighted mode needs at least one row")
    # argmax returns the first maximum: the smallest code on a tie.
    return int(np.argmax(fsum_by_level(levels, weights, n_levels)))


# --- the fitted rules ------------------------------------------------------------------


def used_columns(X: pd.DataFrame, *, high_cardinality: bool = True) -> tuple[str, ...]:  # noqa: N803
    """Return the columns of `X` that the regressions read, in the order of `X`.

    These are the six numeric features and the three schema categoricals
    (``vehicle_brand``, ``fuel``, ``region``) when present, every extra
    numeric column (`insbench.baselines._base.extra_numeric_columns`), and,
    with `high_cardinality`, the columns ``vehicle_model`` and ``postcode``.
    ``area`` and other columns are not read. A repeated name counts once.

    Examples
    --------
    >>> import pandas as pd
    >>> from insbench.baselines._defects import used_columns
    >>> X = pd.DataFrame(
    ...     {"area": ["A"], "aux_01": [0.5], "density": [80.0], "postcode": ["P00001"]}
    ... )
    >>> used_columns(X)
    ('aux_01', 'density', 'postcode')
    >>> used_columns(X, high_cardinality=False)
    ('aux_01', 'density')
    """
    wanted = {*NUMERIC_FEATURES, *CATEGORICAL_FEATURES, *extra_numeric_columns(X)}
    if high_cardinality:
        wanted.update(HIGH_CARDINALITY_FEATURES)
    out: list[str] = []
    for name in X.columns:  # a loop over columns
        if name in wanted and name not in out:
            out.append(name)
    return tuple(out)


@dataclass(frozen=True)
class MissingIndicator:
    """A kept missing indicator (rule 4): its name and the columns merged into it.

    Attributes
    ----------
    name : str
        ``"missing[<column>]"`` of the first merged column.
    columns : tuple of str
        The columns whose training NaN vectors are identical, in the order
        of ``X``; at least one. At ``predict`` the indicator is the NaN mask
        of the first one (`column`).

    Examples
    --------
    >>> from insbench.baselines._defects import MissingIndicator
    >>> indicator = MissingIndicator("missing[vehicle_age]", ("vehicle_age", "fuel"))
    >>> indicator.column
    'vehicle_age'
    """

    name: str
    columns: tuple[str, ...]

    @property
    def column(self) -> str:
        """The column whose NaN mask the indicator is at ``predict``: the first merged one."""
        return self.columns[0]


@dataclass(frozen=True, eq=False)
class DefectRules:
    """The fitted defect rules of a regression (rules 1, 2 and 4 of spec §13.9).

    Built by `learn_rules` at ``fit``; applied to the features at ``fit`` and
    at ``predict`` (`impute`, `indicator_matrix`). On data without missing or
    invalid values `impute` returns its argument unchanged, and without
    indicators the design is that of v0.3.

    Attributes
    ----------
    model : str
        Name of the model, for messages.
    imputed : mapping of str to float or str
        The imputation value of every column the rules impute, in the order
        of ``X``: a float for a numeric column, a label for a schema
        categorical. Not to be modified (a plain ``dict``, so that a fitted
        model pickles, as in v0.3).
    indicators : tuple of MissingIndicator
        The kept missing indicators, in the order of ``X`` of their first
        column.

    Examples
    --------
    Usually built by `learn_rules`; here by hand:

    >>> import numpy as np
    >>> import pandas as pd
    >>> from insbench.baselines._defects import DefectRules, MissingIndicator
    >>> rules = DefectRules(
    ...     "PoissonGLM",
    ...     {"driver_age": 40.0},
    ...     (MissingIndicator("missing[driver_age]", ("driver_age",)),),
    ... )
    >>> X = pd.DataFrame({"driver_age": [25.0, np.nan, 99.0]})  # 99 is invalid (rule 1)
    >>> rules.impute(X)[0]["driver_age"].tolist()
    [25.0, 40.0, 40.0]
    >>> rules.indicator_names, rules.indicator_matrix(X).ravel()
    (('missing[driver_age]',), array([0., 1., 0.]))
    """

    model: str
    imputed: Mapping[str, float | str]
    indicators: tuple[MissingIndicator, ...] = ()

    @property
    def indicator_names(self) -> tuple[str, ...]:
        """Names of the kept indicators, the design columns they add."""
        return tuple(indicator.name for indicator in self.indicators)

    @property
    def missing_columns(self) -> dict[str, tuple[str, ...]]:
        """The kept indicators with their merged columns: a new dict, name -> columns."""
        return {indicator.name: indicator.columns for indicator in self.indicators}

    def impute(self, X: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, BoolArray]]:  # noqa: N803
        """Replace every missing or invalid cell of the imputed columns by its value (rule 2).

        A numeric feature's missing and invalid cells (rule 1), an extra
        numeric column's NaN cells and a schema categorical's missing cells
        take the column's value of `imputed`. Columns of `imputed` that `X`
        lacks are skipped (the design reports them), and every other column
        is left as it is.

        Parameters
        ----------
        X : pandas.DataFrame
            Features.

        Returns
        -------
        features : pandas.DataFrame
            `X` itself (the same object) when no cell was replaced; otherwise
            a new frame with the changed columns replaced: a numeric one by
            float64 values, a categorical one by a ``Categorical`` over
            ``CATEGORIES[name]``.
        cells : dict of str to numpy.ndarray
            For every column with a replaced cell, the bool mask of those
            cells (rows of `X`).

        Raises
        ------
        ValueError
            If a categorical value is not in its category list, an extra
            numeric column has an infinite value, or `X` has a column twice.
        """
        replaced: dict[str, Any] = {}
        cells: dict[str, BoolArray] = {}
        for name, value in self.imputed.items():  # a loop over columns
            if name not in X.columns:
                continue
            series = _series(X, name)
            if name in CATEGORICAL_FEATURES:
                levels = CATEGORIES[name]
                codes = category_codes_or_missing(name, series)
                defective = codes < 0
                if defective.any():
                    filled = np.where(defective, levels.index(str(value)), codes)
                    replaced[name] = pd.Categorical.from_codes(
                        filled, dtype=pd.CategoricalDtype(list(levels))
                    )
            else:
                if name in FEATURE_RANGE:
                    values = _float_values(series)
                    defective = np.isnan(values) | invalid_mask(name, values)
                else:
                    values = numeric_values(X, name, self.model, missing=True)
                    defective = np.isnan(values)
                if defective.any():
                    replaced[name] = np.where(defective, float(value), values)
            if defective.any():
                cells[name] = defective
        if not replaced:
            return X, cells
        return X.assign(**replaced), cells

    def indicator_matrix(self, X: pd.DataFrame) -> FloatArray:  # noqa: N803
        """Return the kept indicators of `X`: column ``j`` is 1 where its column is NaN (rule 4).

        An invalid value (rule 1) gives 0: only a missing value counts.

        Parameters
        ----------
        X : pandas.DataFrame
            Features with the first column of every indicator.

        Returns
        -------
        numpy.ndarray
            float64 of shape ``(len(X), len(indicators))``, 0 or 1.

        Raises
        ------
        ValueError
            If `X` lacks the column of an indicator or has it twice.
        """
        lacking = [item.column for item in self.indicators if item.column not in X.columns]
        if lacking:
            raise ValueError(
                f"X lacks the columns {lacking} that {self.model} uses; "
                "predict needs the same feature columns as fit"
            )
        matrix = np.zeros((len(X), len(self.indicators)), dtype=np.float64)
        for position, indicator in enumerate(self.indicators):
            matrix[:, position] = _nan_mask(_series(X, indicator.column))
        return matrix


def _no_valid_value(model: str, name: str, rows: int) -> ValueError:
    what = "missing or outside its logical range" if name in FEATURE_RANGE else "missing"
    return ValueError(
        f"{model}.fit cannot impute the column {name!r} of X: none of the {rows:,} training "
        f"rows it fits has a valid value (every one is {what})"
    )


def learn_rules(
    X: pd.DataFrame,  # noqa: N803
    counts: npt.ArrayLike,
    exposure: npt.ArrayLike,
    *,
    model: str,
    rows: npt.ArrayLike | None = None,
    high_cardinality: bool = True,
) -> DefectRules:
    """Learn the imputation values and the missing indicators of a regression (spec §13.9).

    On the training rows the model fits (all rows, or `rows`; `GammaGLM`
    passes its claiming rows), for every column of `used_columns`, in the
    order of ``X``:

    * a numeric feature: the lower median (`lower_median`) of its valid
      values (rule 1: missing and out-of-range values excluded);
    * an extra numeric column: the lower median of its values that are not
      NaN (an infinite value raises ``ValueError``, as in v0.3);
    * ``vehicle_brand``, ``fuel``, ``region``: the exposure-weighted mode
      (`weighted_mode`) of the rows with an observed level, with the
      weights ``min(exposure, 1)`` (rule 5);
    * ``vehicle_model``, ``postcode``: nothing (rule 3);

    and, for each such column with at least one NaN among those rows, the
    0/1 vector ``[x is NaN]`` over them (rule 4; an invalid value gives no
    indicator). Identical vectors are merged: candidates are grouped in a
    ``dict`` keyed by ``numpy.packbits(v).tobytes()`` and compared with
    ``numpy.array_equal``, and the name ``missing[<col>]`` of the first
    column in ``X`` order is kept. An indicator is kept only if its rows
    hold at least one claim (``sum(counts[v]) >= 1``), which avoids
    separated columns. On data without missing values there is no
    indicator, and the imputation values change no output.

    Parameters
    ----------
    X : pandas.DataFrame
        Training features (string column names, checked by the caller).
    counts : array_like
        Claim counts of the rows of `X`.
    exposure : array_like
        Recorded exposures of the rows of `X`; capped at 1 here.
    model : str
        Name of the model, for messages.
    rows : array_like of bool, optional
        The rows the model fits, shape ``(len(X),)``; all by default.
    high_cardinality : bool, default True
        Whether the model reads ``vehicle_model`` and ``postcode``, which
        then may get an indicator (`GammaGLM` ignores them).

    Returns
    -------
    DefectRules

    Raises
    ------
    ValueError
        If a column the rules impute has no valid value among the rows, a
        categorical value is not in its category list, an extra numeric
        column has an infinite value, `X` has a used column twice, or the
        arrays do not have one entry per row.

    Examples
    --------
    The ``vehicle`` block of spec §13.6 is missing together, so its columns
    give one indicator, named after the first; ``bonus_malus`` is missing only
    on a row without claims, so its indicator is not kept:

    >>> import numpy as np
    >>> import pandas as pd
    >>> from insbench.baselines._defects import learn_rules
    >>> X = pd.DataFrame(
    ...     {
    ...         "bonus_malus": [50.0, np.nan, 100.0, 60.0],
    ...         "vehicle_age": [2.0, 7.0, np.nan, 99.0],
    ...         "fuel": pd.Categorical(["diesel", "petrol", None, "petrol"]),
    ...     }
    ... )
    >>> rules = learn_rules(X, [0, 0, 1, 1], [0.5, 1.0, 1.0, 1.2], model="PoissonGLM")
    >>> dict(rules.imputed)  # vehicle_age 99 is invalid: the median of 2 and 7 is 2
    {'bonus_malus': 60.0, 'vehicle_age': 2.0, 'fuel': 'petrol'}
    >>> rules.missing_columns
    {'missing[vehicle_age]': ('vehicle_age', 'fuel')}
    >>> features, cells = rules.impute(X)
    >>> features["vehicle_age"].tolist(), sorted(cells)
    ([2.0, 7.0, 2.0, 2.0], ['bonus_malus', 'fuel', 'vehicle_age'])
    >>> rules.indicator_matrix(X).ravel()  # the sentinel 99 gives no indicator
    array([0., 0., 1., 0.])
    """
    n = len(X)
    claims = np.asarray(counts, dtype=np.float64)
    weights = capped_exposure(exposure)
    if claims.shape != (n,) or weights.shape != (n,):
        raise ValueError(
            f"counts and exposure must have one entry per row of X ({n:,}), got shapes "
            f"{claims.shape} and {weights.shape}"
        )
    fit: BoolArray | None = None
    if rows is not None:
        fit = np.asarray(rows, dtype=np.bool_)
        if fit.shape != (n,):
            raise ValueError(f"rows must have shape ({n},), got {fit.shape}")
        claims, weights = claims[fit], weights[fit]

    def restricted(values: npt.NDArray[Any]) -> npt.NDArray[Any]:
        return values if fit is None else values[fit]

    imputed: dict[str, float | str] = {}
    candidates: list[tuple[str, BoolArray]] = []
    for name in used_columns(X, high_cardinality=high_cardinality):  # a loop over columns
        series = _series(X, name)
        if name in CATEGORICAL_FEATURES:
            codes = restricted(category_codes_or_missing(name, series))
            missing = codes < 0
            observed = ~missing
            if not observed.any():
                raise _no_valid_value(model, name, int(codes.size))
            levels = CATEGORIES[name]
            mode = weighted_mode(codes[observed], weights[observed], len(levels))
            imputed[name] = levels[mode]
        elif name in HIGH_CARDINALITY_FEATURES:
            missing = restricted(_nan_mask(series))
        else:
            if name in FEATURE_RANGE:
                values = restricted(_float_values(series))
                missing = np.isnan(values)
                valid = ~missing & ~invalid_mask(name, values)
            else:
                values = restricted(numeric_values(X, name, model, missing=True))
                missing = np.isnan(values)
                valid = ~missing
            if not valid.any():
                raise _no_valid_value(model, name, int(values.size))
            imputed[name] = lower_median(values[valid])
        if missing.any():
            candidates.append((name, missing))

    groups: list[tuple[list[str], BoolArray]] = []
    by_key: dict[bytes, list[int]] = {}  # packbits bytes -> positions in groups
    for name, vector in candidates:
        positions = by_key.setdefault(np.packbits(vector).tobytes(), [])
        for position in positions:
            if np.array_equal(groups[position][1], vector):
                groups[position][0].append(name)
                break
        else:
            positions.append(len(groups))
            groups.append(([name], vector))
    indicators = tuple(
        MissingIndicator(indicator_name(columns[0]), tuple(columns))
        for columns, vector in groups
        if bool((claims[vector] > 0.0).any())
    )
    return DefectRules(model=model, imputed=imputed, indicators=indicators)
