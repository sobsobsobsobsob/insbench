"""Additive Poisson model: the GLM with B-splines of the numeric features."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd

from insbench.baselines._base import (
    FloatArray,
    extra_numeric_columns,
    numeric_values,
    optional_import,
    require_columns,
)
from insbench.baselines._highcard import FlatDesign
from insbench.baselines._regression import BoolArray, DefectDesign, Design, PoissonRegression
from insbench.portfolio import (
    CATEGORICAL_FEATURES,
    CATEGORIES,
    DESIGN_COLUMNS,
    NUMERIC_FEATURES,
    category_codes,
    transform,
)

__all__ = ["DEFAULT_N_KNOTS", "TAIL_SHARE", "PoissonGAM", "spline_knots"]

DEFAULT_N_KNOTS: Final = 6
"""Largest number of interior knots of each spline."""

TAIL_SHARE: Final = 0.01
"""Share of the training policies beyond each boundary knot of a spline."""

_DEGREE: Final = 3
_MAX_KNOTS: Final = 50


@dataclass(frozen=True)
class _Spline:
    """A B-spline term: where its knots are and how many columns it owns."""

    name: str
    schema: bool
    """Whether `name` is a schema feature, which enters through its fixed transform."""

    lower: float
    upper: float
    knots: tuple[float, ...]
    degree: int

    @property
    def width(self) -> int:
        """Number of design columns: the B-spline basis without its first function."""
        return len(self.knots) + self.degree

    def basis(self, values: FloatArray) -> FloatArray:
        """Evaluate the basis; values beyond the boundary knots are clamped to them."""
        patsy = optional_import("patsy", "PoissonGAM")
        clamped = np.clip(values, self.lower, self.upper)
        return np.asarray(
            patsy.bs(
                clamped,
                knots=list(self.knots),
                degree=self.degree,
                include_intercept=False,
                lower_bound=self.lower,
                upper_bound=self.upper,
            ),
            dtype=np.float64,
        )


def _working_values(X: pd.DataFrame, name: str, schema: bool) -> FloatArray:  # noqa: N803
    """Return the variable a spline is a function of, before clamping."""
    values = numeric_values(X, name, "PoissonGAM")
    return transform(name, values) if schema else values


def spline_knots(
    values: FloatArray, n_knots: int = DEFAULT_N_KNOTS, tail_share: float = TAIL_SHARE
) -> tuple[float, float, tuple[float, ...], int]:
    """Choose the boundary knots, the interior knots and the degree of a spline.

    The rule uses the training values of one variable and nothing else (not
    the claims), and every knot is one of those values:

    1. **Boundary knots.** The lower boundary is the smallest training value
       with at least ``ceil(tail_share * n)`` policies at or below it, the
       upper boundary the largest one with as many at or above it. Values
       beyond a boundary are clamped to it, at fit and at predict time, so the
       fitted function is constant there. Each end of the spline is therefore
       supported by at least that many policies; with the boundaries at the
       minimum and the maximum, the outermost basis functions would rest on a
       handful of policies, often without a single claim, and their
       coefficients would run away.
    2. **Interior knots.** With ``u[0] < ... < u[D - 1]`` the distinct clamped
       values, the knots are the quantiles ``j / (n_knots + 1)``,
       ``j = 1..n_knots``, of the training values in ``[u[2], u[D - 3]]``: each
       is the smallest such value whose cumulative share reaches the level.
       Equal knots are merged, so there may be fewer than `n_knots`.
    3. **Degree.** Cubic, lowered to ``D - 1`` when there are fewer than four
       distinct clamped values.

    Leaving the two outermost distinct values on each side out of the
    quantiles keeps a point mass at a boundary (``bonus_malus``: about 64 % at
    its minimum) from absorbing the knots, and it makes the basis full rank by
    construction: the training values ``u[0]``, ``u[1]``, the knots,
    ``u[D - 2]`` and ``u[D - 1]`` interlace the knot sequence as the
    Schoenberg-Whitney conditions require, whatever the distribution of the
    values, including a variable with a few distinct values
    (``vehicle_power``).

    Parameters
    ----------
    values : numpy.ndarray
        Training values of the variable, finite, at least one.
    n_knots : int, default 6
        Largest number of interior knots, at least 0.
    tail_share : float, default 0.01
        Share of the policies beyond each boundary knot, in ``[0, 0.5)``.
        With 0 the boundaries are the minimum and the maximum.

    Returns
    -------
    lower : float
        Lower boundary knot.
    upper : float
        Upper boundary knot.
    knots : tuple of float
        Increasing interior knots, strictly between the boundaries.
    degree : int
        ``min(3, D - 1)``; 0 means that the clamped variable is constant, and
        the spline then has no column.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.baselines.gam import spline_knots
    >>> values = np.arange(1.0, 1001.0)
    >>> lower, upper, knots, degree = spline_knots(values, n_knots=3)
    >>> lower, upper, degree
    (10.0, 991.0, 3)
    >>> knots
    (256.0, 500.0, 745.0)
    """
    distinct, counts = np.unique(values, return_counts=True)
    n = int(values.size)
    need = max(1, math.ceil(tail_share * n))
    at_or_below = np.cumsum(counts)
    at_or_above = n - at_or_below + counts
    # tail_share < 0.5 keeps `need` at or below n / 2, so first <= last.
    first = int(np.argmax(at_or_below >= need))
    last = int(distinct.size - 1 - np.argmax(at_or_above[::-1] >= need))
    lower, upper = float(distinct[first]), float(distinct[last])
    support = distinct[first : last + 1]
    degree = min(_DEGREE, support.size - 1)
    inner = support[2:-2]
    if n_knots == 0 or inner.size == 0:
        return lower, upper, (), degree
    cumulative = np.cumsum(counts[first + 2 : last - 1])
    total = int(cumulative[-1])
    levels = np.arange(1, n_knots + 1, dtype=np.int64)
    # Rank of the quantile j / (n_knots + 1): ceil(j * total / (n_knots + 1)), in integers.
    ranks = (levels * total + n_knots) // (n_knots + 1)
    position = np.unique(np.searchsorted(cumulative, ranks, side="left"))
    return lower, upper, tuple(float(knot) for knot in inner[position]), degree


class _AdditiveDesign(Design):
    """Intercept, spline blocks of the numeric features, one-hot blocks, extra spline blocks.

    `imputed` maps a column to the mask of its imputed training cells (spec
    §13.9): the knots of its spline are placed on the other, valid observed
    values, and ``ceil(0.01 n)`` counts them.
    """

    def __init__(
        self,
        X: pd.DataFrame,  # noqa: N803
        n_knots: int,
        imputed: Mapping[str, BoolArray] | None = None,
    ) -> None:
        imputed = {} if imputed is None else imputed
        self.extra = extra_numeric_columns(X)
        clash = [name for name in self.extra if name in CATEGORIES or name == "intercept"]
        if clash:
            raise ValueError(f"X has the columns {clash}, whose names are taken by the design")
        self.used = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES, *self.extra)
        """Columns of X the design reads."""
        require_columns(X, self.used, "PoissonGAM")
        self.splines: dict[str, _Spline] = {}
        for name in (*NUMERIC_FEATURES, *self.extra):  # a loop over features
            schema = name in NUMERIC_FEATURES
            values = _working_values(X, name, schema)
            if name in imputed:  # the knots read the valid observed values only
                values = values[~imputed[name]]
            lower, upper, knots, degree = spline_knots(values, n_knots, TAIL_SHARE)
            self.splines[name] = _Spline(name, schema, lower, upper, knots, degree)
        columns = [DESIGN_COLUMNS[0]]
        self.slices: dict[str, slice] = {}
        for name in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES, *self.extra):
            if name in CATEGORIES:
                labels = [f"{name}[{level}]" for level in CATEGORIES[name][1:]]
            else:
                labels = [f"{name}[s{index}]" for index in range(1, self.splines[name].width + 1)]
            self.slices[name] = slice(len(columns), len(columns) + len(labels))
            columns.extend(labels)
        self.columns = tuple(columns)

    def matrix(self, X: pd.DataFrame) -> FloatArray:  # noqa: N803
        require_columns(X, self.used, "PoissonGAM")
        n = len(X)
        matrix = np.zeros((n, len(self.columns)), dtype=np.float64)
        matrix[:, 0] = 1.0
        for name, spline in self.splines.items():
            if spline.width:
                matrix[:, self.slices[name]] = spline.basis(_working_values(X, name, spline.schema))
        rows = np.arange(n)
        for name in CATEGORICAL_FEATURES:
            codes = category_codes(name, X[name])
            present = codes > 0  # the reference level has no column
            matrix[rows[present], self.slices[name].start + codes[present] - 1] = 1.0
        return matrix

    def linear_predictor(self, X: pd.DataFrame, params: FloatArray) -> FloatArray:  # noqa: N803
        require_columns(X, self.used, "PoissonGAM")
        out = np.full(len(X), params[0], dtype=np.float64)
        for name, spline in self.splines.items():
            values = _working_values(X, name, spline.schema)
            if spline.width:
                # The smooth is evaluated once per distinct value, so no basis matrix
                # with one row per policy is formed.
                distinct, inverse = np.unique(values, return_inverse=True)
                smooth = spline.basis(distinct).dot(params[self.slices[name]])
                out += smooth[inverse.ravel()]
        for name in CATEGORICAL_FEATURES:
            effect = np.concatenate(([0.0], params[self.slices[name]]))
            out += effect[category_codes(name, X[name])]
        return out


class PoissonGAM(PoissonRegression):
    """Additive Poisson model: the GLM with cubic B-splines of the numeric features.

    The model is ``claim_count ~ Poisson(exposure * exp(f_1(x_1) + ... ))``, an
    unpenalised regression spline fitted with statsmodels like `PoissonGLM`.
    Every numeric feature enters through a cubic B-spline basis (patsy ``bs``)
    of its fixed transform (``log(bonus_malus / 100)``, ``log(density)``, the
    others as they are); every other numeric column of ``X`` (the noise
    features ``aux_*``) through a spline of its values; ``vehicle_brand``,
    ``fuel`` and ``region`` through one-hot columns without their first
    level. ``area`` is not used. The design has an intercept, and each spline
    drops its first basis function, so the columns are linearly independent.

    The knots follow a fixed rule applied to the training values of each
    variable: boundary knots at the 1 % and 99 % quantiles, at most
    `n_knots` interior knots at quantiles of the values in between.
    They do not use the claims and do not try to match the knots of the truth,
    which are random in every world (D-022). Beyond the boundary knots the
    fitted function is constant: values are clamped, at fit and at predict
    time, so a prediction exists for every valid policy, also outside the
    range of the training data.

    The exposure is the offset ``log(exposure)`` when fitting; `predict`
    returns annual frequencies and does not use the exposure. Standard errors
    are robust (sandwich estimator HC0), as for `PoissonGLM`.

    **Data defects** (spec §13.9, D-127) are handled as in `PoissonGLM`:
    out-of-range values count as missing, missing values are imputed (the
    lower median of the valid training values, or the mode of a categorical
    weighted by ``min(exposure, 1)``), the design gains the missing
    indicators ``missing[<column>]`` after its own columns, and the offset is
    ``log(min(exposure, 1))``. The knots of a spline are placed on the valid
    observed training values only (missing and out-of-range values left
    out); imputed values are then clamped like any other. On data without
    defects these rules change nothing.

    Needs the ``baselines`` extra (statsmodels and patsy).

    Parameters
    ----------
    n_knots : int, default 6
        Largest number of interior knots of each spline, from 0 to 50. A
        spline with ``k`` interior knots has ``k + 3`` columns. A variable
        with few distinct values gets fewer knots, and a lower degree if it
        has fewer than four.

    Raises
    ------
    ImportError
        If statsmodels or patsy is not installed.
    TypeError
        If `n_knots` is not an integer.
    ValueError
        If `n_knots` is outside ``[0, 50]``.

    See Also
    --------
    PoissonGLM : The same model with linear effects.

    Notes
    -----
    A level of a categorical feature without training policies, and a level
    or a B-spline basis function whose training policies have no claims, are
    handled as in `PoissonGLM`: coefficient 0, NaN in `covariance`; the
    second case with a `RuntimeWarning` that names the columns. The other
    checks of `PoissonGLM` apply as well. A range of a numeric feature
    without claims that is covered only by the dropped first basis function
    of its spline acts like a reference level without claims: `fit` warns
    that the estimate may not exist. With many columns for the number of
    claims (a few thousand policies) that warning is common; the predictions
    for the policies it counts are unreliable.

    With a column ``vehicle_model`` or ``postcode`` in ``X`` the design gains
    the blocks of indicators of the flat `PoissonGLM`, after its own columns
    and with the same references (one level per brand or region), and the
    model is fitted by the same sparse Newton engine (spec §12.10, D-099);
    the columns must satisfy the same rules. Without them statsmodels fits
    the model.

    Examples
    --------
    At level 1 the truth has smooth effects that are not linear. The splines
    can follow them, the GLM cannot:

    >>> from insbench import make_task
    >>> from insbench.baselines import PoissonGAM, PoissonGLM
    >>> task = make_task(1, n_policies=20_000)
    >>> train, test = task.split()
    >>> gam, glm = PoissonGAM().fit(train), PoissonGLM().fit(train)
    >>> for model in (glm, gam):
    ...     print(model, round(task.evaluate(model.predict(test), on=test).score, 2))
    PoissonGLM() 0.78
    PoissonGAM(n_knots=6) 0.85
    >>> gam.converged, gam.n_iter < 20
    (True, True)

    The spline of the driver age has 6 interior knots between its two
    boundary knots, and 6 + 3 = 9 coefficients:

    >>> [round(knot) for knot in gam.knots["driver_age"]]
    [20, 30, 36, 42, 47, 54, 61, 79]
    >>> [name for name in gam.columns if name.startswith("driver_age")][-1]
    'driver_age[s9]'

    A categorical level reads as in the GLM: a coefficient on the log scale
    against the reference level, with its standard error, the root of the
    diagonal of the covariance.

    >>> estimate, error = gam.params["fuel[diesel]"], gam.std_errors["fuel[diesel]"]
    >>> round(float(estimate), 3), round(float(error), 3)
    (-0.065, 0.07)
    >>> bool(abs(error**2 - gam.covariance.loc["fuel[diesel]", "fuel[diesel]"]) < 1e-12)
    True
    """

    def __init__(self, *, n_knots: int = DEFAULT_N_KNOTS) -> None:
        if isinstance(n_knots, bool | np.bool_) or not isinstance(n_knots, int | np.integer):
            raise TypeError(f"n_knots must be an int, got {type(n_knots).__name__}")
        if not 0 <= n_knots <= _MAX_KNOTS:
            raise ValueError(f"n_knots must be between 0 and {_MAX_KNOTS}, got {n_knots}")
        super().__init__()
        optional_import("patsy", "PoissonGAM")
        self.n_knots = int(n_knots)

    def __repr__(self) -> str:
        return f"PoissonGAM(n_knots={self.n_knots})"

    def _learn_design(self, X: pd.DataFrame, imputed: Mapping[str, BoolArray]) -> Design:  # noqa: N803
        return _AdditiveDesign(X, self.n_knots, imputed)

    @property
    def knots(self) -> dict[str, tuple[float, ...]]:
        """Knots of each spline: lower boundary, interior knots, upper boundary.

        Keys are the numeric columns in the order of the design; values are on
        the scale the spline works on, that is after the fixed transform of a
        schema feature (``log(bonus_malus / 100)``, ``log(density)``).
        """
        design = self._fitted()[0]
        if isinstance(design, FlatDesign):  # the splines are in the v0.2 part
            design = design.base
        if isinstance(design, DefectDesign):  # the design before the missing indicators
            design = design.base
        if not isinstance(design, _AdditiveDesign):  # pragma: no cover - set by fit
            raise TypeError("the fitted design is not additive")
        return {
            name: (spline.lower, *spline.knots, spline.upper)
            for name, spline in design.splines.items()
        }
