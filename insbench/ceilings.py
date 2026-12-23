"""Class ceilings: the largest Score a model class can reach on a dataset (spec §9).

The ceiling of a model class ``C`` on a dataset ``D`` is the Score of the best
predictor in ``C``, judged against the truth::

    ceiling(C) = 1 - min_{f in C} Excess_D(f) / Excess_D(c*)

with ``Excess`` and the best constant ``c*`` of `insbench.metrics`. It
separates what a class *can* express from what a fitted model *does*
achieve. It is an in-sample optimum: the best member of the class is chosen
on ``D`` itself, from a class whose indicators and knots also come from
``D``. A model of the class fitted on other data stays below it by its
estimation error, which shrinks with the training size, plus any
approximation error of the model against the class (for ``PoissonGAM``, its
fixed-knot splines), which does not. The optimism of the in-sample optimum
grows as ``D`` shrinks: the additive ceiling exceeds the Score of the
additive model fitted on 200,000 policies by about 0.003 on a 40,000-policy
test part, about 0.01 on 10,000 policies and several hundredths on 2,000
(level 2, tuning worlds).
Ceilings describe the truth of a level; they are the criteria by which the
levels are defined (spec §9). Like the Score they are undefined (``NaN``)
when all true frequencies are equal.

Classes
-------
Both classes use the features of the truth only: ``area`` and the noise
features ``aux_*`` are not part of them.

* ``linear``: log-linear in the 39 columns of the linear design
  (`insbench.portfolio.linear_design`), the design of the ``PoissonGLM``
  baseline. Level 0 is log-linear in it, so its linear ceiling is 1.
* ``additive``: an intercept; an indicator of every distinct value present in
  the dataset of ``driver_age``, ``licence_years``, ``bonus_malus``,
  ``vehicle_age`` and ``vehicle_power`` (the most frequent value, the smallest
  one on a tie, is the reference and has no column); cubic B-splines of
  ``log(density)`` with `N_SPLINE_KNOTS` interior knots at quantiles of the
  policies' log density (equal knots merged, the first basis function
  dropped); one-hot ``vehicle_brand``, ``fuel`` and ``region`` without the
  first level of their category list (without the first level present, when
  that one is absent; absent levels have no column). It holds every
  additive function of the integer features and the categorical features,
  and a flexible one of the log density: about 275 columns on 40,000
  policies.

The linear class is contained in the additive one (indicators span every
function of an integer feature, cubic B-splines reproduce linear functions of
the log density), so the additive ceiling is never below the linear one. A
pairwise class is not computed: at ``interaction_order`` 2 the truth is a sum
of functions of pairs of features, so its pairwise ceiling would be 1 by
construction.

Minimiser
---------
For a class ``{exp(B theta)}`` with design ``B`` the minimiser of Excess is
the Kullback-Leibler projection of the true rate on the class:
``theta`` minimises ``sum_i e_i (mu_i - lambda_i log mu_i)`` with
``mu = exp(B theta)``. The objective is strictly convex in ``B theta`` and
coercive because every ``lambda_i > 0``, so the projection exists and is
unique (`kl_projection`):

* Columns that are zero on every policy (levels absent from the dataset) are
  dropped; so are columns that are linear combinations of others (for
  example the indicators of an extreme ``driver_age`` and an extreme
  ``licence_years`` held by the same single policy). The kept columns are
  chosen by a Cholesky factorisation with diagonal pivoting of the
  exposure-weighted Gram matrix ``B' diag(e) B``, scaled to unit diagonal,
  that stops at pivots below `RANK_TOLERANCE`. Dropping them does not change
  the class.
* The start is the least-squares fit of ``log lambda`` weighted by exposure.
  It is exact when the truth lies in the class (level 0 for both classes),
  and its weighted mean squared distance from ``log lambda`` is at most the
  weighted variance of ``log lambda`` (the constant is in the class). The
  first IRLS step (weights ``e lambda``) is a worse start when the rates
  spread over orders of magnitude: it extrapolates the small rates, and 3 of
  5,000 random small problems with log rates spread over [-6, 6] ended with a
  numerically singular Hessian from it, none from this start.
* Newton's method with step halving: the step is halved until the objective
  does not increase (the change is summed term by term with ``expm1``, so it
  is accurate however small it is). The iteration stops when the Newton
  step changes ``log mu`` by less than `STEP_TOLERANCE` on every policy,
  after applying that step, and raises ``RuntimeError`` if this does not
  happen within `MAX_ITERATIONS` iterations. The test is on the change of
  the linear predictor, not on the coefficients, so it does not depend on
  the scale of the columns: a column with tiny entries has a coefficient
  that rounding cannot pin down, while its contribution to ``log mu`` is
  settled. A handful of iterations is used at levels 0-2 (one or two at
  level 0, where the start is the truth up to rounding).

Numerical notes
---------------
Ceilings are diagnostics computed from the truth; they are not generated
data. They are not part of the card and not covered by the golden tests. The
computation is deterministic: the designs are sparse matrices whose products
are formed by scipy's single-threaded sparse routines; only the Cholesky
factorisations of the small Gram matrices (at most a few hundred columns) go
through LAPACK/BLAS. Excess is stationary at the minimiser, so the
convergence tolerance enters the ceilings only to second order: platforms and
row orders agree to rounding, far below 1e-9.

Cost (level 2, one laptop core for the sparse products): about 0.15 s for
40,000 policies, 0.75 s for 200,000 and 4.5 s for 1,000,000, dominated by
the sparse Gram products. The additive design holds at most 13 entries per
policy (12 bytes each), kept twice (``B`` and ``B'``); the peak memory above
the task is about 0.8 GB for 1,000,000 policies.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import linalg, sparse
from scipy.interpolate import BSpline
from scipy.linalg import lapack

from insbench import metrics
from insbench.portfolio import (
    CATEGORICAL_FEATURES,
    CATEGORIES,
    DESIGN_COLUMNS,
    NUMERIC_FEATURES,
    category_codes,
    transform,
)

__all__ = [
    "INTEGER_FEATURES",
    "MAX_ITERATIONS",
    "N_SPLINE_KNOTS",
    "RANK_TOLERANCE",
    "STEP_TOLERANCE",
    "Ceilings",
    "Projection",
    "additive_class_design",
    "class_ceilings",
    "kl_projection",
    "linear_class_design",
]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

INTEGER_FEATURES: Final[tuple[str, ...]] = (
    "driver_age",
    "licence_years",
    "bonus_malus",
    "vehicle_age",
    "vehicle_power",
)
"""Numeric features that the additive class represents by indicators of their values."""

N_SPLINE_KNOTS: Final[int] = 20
"""Interior knots of the cubic B-splines of ``log(density)`` in the additive class."""

STEP_TOLERANCE: Final[float] = 1e-10
"""Newton's method stops when the step changes ``log mu`` by less than this on every policy."""

MAX_ITERATIONS: Final[int] = 100
"""Newton iterations allowed before `kl_projection` gives up."""

RANK_TOLERANCE: Final[float] = 1e-10
"""Smallest pivot of the unit-diagonal Gram matrix for a column to be kept.

A pivot is ``1 - R**2`` of the column regressed (weighted, without centring)
on the columns kept before it. Columns that are exact linear combinations of
others give pivots of the order of the rounding error: the unit-diagonal
Gram matrices of both designs have eigenvalues of at most 4e-15 in absolute
value in those directions. On test parts of 80 to 200,000 policies at level
2 (dgp_seed 0-4) the smallest kept pivot was 6.5e-5 and the smallest other
eigenvalue 3e-5. The tolerance lies in the middle of that gap; LAPACK's
default (``p * eps``) gives the same ranks there.
"""

_SPLINE_DEGREE: Final[int] = 3
_MAX_TRIALS: Final[int] = 60  # step sizes 1, 1/2, ..., 2**-59: below any useful step


# --- result --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Ceilings:
    """The largest Score a linear and an additive model can reach on a dataset.

    Returned by ``Task.ceilings``. A ceiling is the Score of the best predictor
    of a model class, ``1 - min Excess / best_constant_excess``, computed from
    the truth (spec §9). It is the in-sample optimum of the class on the
    dataset: a model of the class fitted on other data stays below it by its
    estimation error plus any approximation error against the class, and the
    optimum itself overstates what unlimited training data would give by about
    0.003 on a 40,000-policy test part (more on small datasets). A model
    outside the class, such as a tree ensemble, may exceed it. All excesses are
    per unit of exposure, as in `insbench.Report`.

    Attributes
    ----------
    linear : float
        Ceiling of the log-linear class on the 39 columns of the linear design
        (the ``PoissonGLM`` design): 1 at level 0. ``NaN`` (undefined) when
        all true frequencies are equal.
    additive : float
        Ceiling of the additive class: any function of each integer feature,
        a cubic spline with 20 interior knots of the log density and one-hot
        categorical features. Never below `linear` (up to rounding). ``NaN``
        when all true frequencies are equal.
    best_constant_excess : float
        Excess of the best constant, the yardstick of both ceilings.
    linear_excess : float
        Smallest Excess of a predictor of the linear class.
    additive_excess : float
        Smallest Excess of a predictor of the additive class.
    n_policies : int
        Number of policies of the dataset.

    Notes
    -----
    Two objects compare equal when all their fields are equal, with an
    undefined value (``NaN``) equal to itself. Instances are immutable and not
    hashable. At ``interaction_order`` 2 the truth is a sum of functions of
    pairs of features, so a pairwise class would reach 1; ``1 - additive``
    is then the part of the attainable Score that only interactions carry.
    Neither class has the vehicle model, the postcode or the start date, so
    with vehicle-model and postcode effects (levels 3 and 4) or concept drift
    (level 4) ``1 - additive`` holds these too.

    Examples
    --------
    >>> from insbench import make_task
    >>> task = make_task(0, n_policies=2_000, dgp_seed=7, seed=42)
    >>> train, test = task.split()
    >>> ceilings = task.ceilings(on=test)
    >>> round(ceilings.linear, 9)  # level 0: the truth is log-linear
    1.0
    >>> ceilings.n_policies, bool(ceilings.additive >= ceilings.linear - 1e-12)
    (400, True)
    """

    linear: float
    additive: float
    best_constant_excess: float
    linear_excess: float
    additive_excess: float
    n_policies: int

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Ceilings):
            return NotImplemented
        return metrics._key(self) == metrics._key(other)

    def __repr__(self) -> str:
        return (
            f"Ceilings(n_policies={self.n_policies}, linear={self.linear:.4f}, "
            f"additive={self.additive:.4f}, best_constant_excess={self.best_constant_excess:.4g}, "
            f"linear_excess={self.linear_excess:.4g}, additive_excess={self.additive_excess:.4g})"
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the fields as JSON-ready Python types.

        Returns
        -------
        dict
            One entry per field, in field order; undefined values (``NaN``)
            are ``None``, so the result is valid strict JSON.

        Examples
        --------
        >>> from insbench import Ceilings
        >>> nan = float("nan")
        >>> Ceilings(nan, nan, 0.0, 0.0, 0.0, 1).to_dict()["linear"] is None
        True
        """
        return {
            "linear": metrics._plain(self.linear),
            "additive": metrics._plain(self.additive),
            "best_constant_excess": metrics._plain(self.best_constant_excess),
            "linear_excess": metrics._plain(self.linear_excess),
            "additive_excess": metrics._plain(self.additive_excess),
            "n_policies": int(self.n_policies),
        }


@dataclass(frozen=True, eq=False)
class Projection:
    """Result of `kl_projection`.

    Attributes
    ----------
    rate : numpy.ndarray
        ``exp(B theta)`` at the minimiser, one rate per policy.
    rank : int
        Number of columns kept: the rank of the design.
    n_iterations : int
        Newton iterations used.
    """

    rate: FloatArray
    rank: int
    n_iterations: int


# --- designs -------------------------------------------------------------------------


def _check_frame(X: pd.DataFrame) -> int:  # noqa: N803
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"X must be a pandas DataFrame, got {type(X).__name__}")
    missing = [name for name in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES) if name not in X]
    if missing:
        raise ValueError(f"X lacks the columns {missing} that the truth depends on")
    return len(X)


class _Slots:
    """A sparse design assembled row by row from slots.

    Every row has the same number of slots; a slot holds at most one entry of
    the row (a column index, or -1 for none, and a value). Columns are added
    in increasing order and the slots of a row are filled in that order, so
    the result is a canonical CSR matrix (sorted indices, no duplicates)
    built without coordinate lists. Zero values are not stored.
    """

    def __init__(self, n: int, n_slots: int) -> None:
        self.n = n
        self.width = 0
        self.names: list[str] = []
        self._index = np.int32 if n * n_slots < np.iinfo(np.int32).max else np.int64
        self._cols = np.full((n, n_slots), -1, dtype=self._index)
        self._vals = np.zeros((n, n_slots), dtype=np.float64)
        self._used = 0

    def _slot(self) -> int:
        slot = self._used
        self._used += 1
        return slot

    def column(self, name: str, values: FloatArray) -> None:
        """Add one column that may be non-zero on every row."""
        slot = self._slot()
        self._cols[:, slot] = self.width
        self._vals[:, slot] = values
        self.names.append(name)
        self.width += 1

    def indicators(self, name: str, codes: IntArray, labels: Sequence[str], reference: int) -> None:
        """Add a 0/1 column per level in `labels` except `reference`, in the order of `labels`."""
        slot = self._slot()
        levels = np.arange(len(labels), dtype=np.int64)
        offset = self.width + levels - (levels > reference)
        self._cols[:, slot] = np.where(codes != reference, offset[codes], -1)
        self._vals[:, slot] = 1.0
        self.names.extend(f"{name}[{label}]" for k, label in enumerate(labels) if k != reference)
        self.width += max(len(labels) - 1, 0)  # no level at all in an empty frame

    def basis(self, names: Sequence[str], matrix: sparse.csr_array, n_slots: int) -> None:
        """Add the columns of a sparse basis with at most `n_slots` entries per row."""
        counts = np.diff(matrix.indptr)
        if counts.size and int(counts.max()) > n_slots:  # pragma: no cover - B-spline property
            raise AssertionError("a row of the basis has more entries than slots")
        first = self._used
        rows = np.repeat(np.arange(self.n), counts)
        within = np.arange(matrix.nnz) - matrix.indptr[rows]
        self._cols[rows, first + within] = self.width + matrix.indices
        self._vals[rows, first + within] = matrix.data
        self._used += n_slots
        self.names.extend(names)
        self.width += len(names)

    def matrix(self) -> sparse.csr_array:
        """Return the design; the slots are released."""
        keep = (self._cols >= 0) & (self._vals != 0.0)
        indptr = np.zeros(self.n + 1, dtype=self._index)
        np.cumsum(np.count_nonzero(keep, axis=1), out=indptr[1:])
        indices, data = self._cols[keep], self._vals[keep]
        del self._cols, self._vals
        return sparse.csr_array((data, indices, indptr), shape=(self.n, self.width))


def linear_class_design(X: pd.DataFrame) -> tuple[sparse.csr_array, tuple[str, ...]]:  # noqa: N803
    """Return the linear design of the policies as a sparse matrix.

    Parameters
    ----------
    X : pandas.DataFrame
        Features with at least the numeric and categorical features of the
        truth; other columns are ignored.

    Returns
    -------
    design : scipy.sparse.csr_array
        float64, shape ``(len(X), 39)``: the matrix of
        `insbench.portfolio.linear_design`, entry by entry, without forming
        it densely. Columns of levels absent from `X` are zero.
    columns : tuple of str
        `insbench.portfolio.DESIGN_COLUMNS`.

    Raises
    ------
    TypeError
        If `X` is not a DataFrame.
    ValueError
        If a feature of the truth is missing or has a value outside the domain
        of its transform or its category list.

    Examples
    --------
    >>> import pandas as pd
    >>> from insbench.ceilings import linear_class_design
    >>> X = pd.DataFrame({"driver_age": [30, 50], "licence_years": [10, 5],
    ...                   "bonus_malus": [100, 50], "vehicle_age": [3, 0],
    ...                   "vehicle_power": [6, 7], "density": [100.0, 1.0],
    ...                   "vehicle_brand": ["B01", "B12"], "fuel": ["diesel", "petrol"],
    ...                   "region": ["R01", "R02"]})
    >>> design, columns = linear_class_design(X)
    >>> design.shape, design.nnz, columns[-1]
    ((2, 39), 14, 'region[R20]')
    """
    n = _check_frame(X)
    # In the order of DESIGN_COLUMNS: intercept, the t_j, the non-reference levels.
    slots = _Slots(n, 1 + len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES))
    slots.column("intercept", np.ones(n))
    for name in NUMERIC_FEATURES:
        slots.column(name, transform(name, X[name]))
    for name in CATEGORICAL_FEATURES:
        slots.indicators(name, category_codes(name, X[name]), CATEGORIES[name], 0)
    if tuple(slots.names) != DESIGN_COLUMNS:  # pragma: no cover - a schema change
        raise AssertionError("the linear design does not follow DESIGN_COLUMNS")
    return slots.matrix(), DESIGN_COLUMNS


def _spline_knots(x: FloatArray) -> FloatArray:
    """Full knot vector of the cubic B-splines of `x`, or an empty array if `x` is constant.

    The interior knots are the quantiles ``j / (N_SPLINE_KNOTS + 1)``,
    ``j = 1..N_SPLINE_KNOTS``, of `x`: the smallest value whose share of
    policies at or below it reaches the level. They are found by integer
    arithmetic on the sorted values, so they do not depend on the order of
    the policies. Equal knots are merged and knots at the ends are dropped.
    """
    ordered = np.sort(x)
    n = ordered.size
    lower, upper = float(ordered[0]), float(ordered[-1])
    if not upper > lower:
        return np.empty(0, dtype=np.float64)
    levels = np.arange(1, N_SPLINE_KNOTS + 1, dtype=np.int64)
    # ceil(j * n / (N + 1)) - 1, the 0-based position of the quantile j / (N + 1)
    positions = (levels * n + N_SPLINE_KNOTS) // (N_SPLINE_KNOTS + 1) - 1
    inner = np.unique(ordered[positions])
    inner = inner[(inner > lower) & (inner < upper)]
    ends = _SPLINE_DEGREE + 1
    return np.concatenate((np.full(ends, lower), inner, np.full(ends, upper)))


def additive_class_design(
    X: pd.DataFrame,  # noqa: N803
) -> tuple[sparse.csr_array, tuple[str, ...]]:
    """Return the design of the additive class on the policies of `X`.

    Parameters
    ----------
    X : pandas.DataFrame
        Features with at least the numeric and categorical features of the
        truth; other columns are ignored.

    Returns
    -------
    design : scipy.sparse.csr_array
        float64, one row per policy, in this column order: ``intercept``;
        for each of `INTEGER_FEATURES` an indicator ``<feature>[<value>]``
        of every distinct value present in `X` except the most frequent one
        (the smallest of them on a tie), values ascending; the cubic
        B-splines ``density[spline_<j>]`` of ``log(density)`` with knots from
        `_spline_knots`, without the first one (none if the log density is
        constant); for ``vehicle_brand``, ``fuel`` and ``region`` an
        indicator of every level present in `X` except the first present one
        in the order of `insbench.portfolio.CATEGORIES` (the first level of
        the list whenever it is present). No indicator is zero on every
        policy (a spline can be, when the log density takes only a few
        distinct values), and the columns depend on `X` as a set of
        policies, not on their order. The class is the same as with every
        level of the category lists; columns of absent levels would be zero.
    columns : tuple of str
        The column names.

    Raises
    ------
    TypeError
        If `X` is not a DataFrame.
    ValueError
        If a feature of the truth is missing or has a value outside the domain
        of its transform or its category list.

    Examples
    --------
    >>> import pandas as pd
    >>> from insbench.ceilings import additive_class_design
    >>> X = pd.DataFrame({"driver_age": [30, 50, 30], "licence_years": [10, 5, 10],
    ...                   "bonus_malus": [100, 50, 50], "vehicle_age": [3, 0, 3],
    ...                   "vehicle_power": [6, 6, 6], "density": [100.0, 1.0, 10.0],
    ...                   "vehicle_brand": ["B01", "B12", "B01"],
    ...                   "fuel": ["diesel", "petrol", "diesel"], "region": ["R01"] * 3})
    >>> design, columns = additive_class_design(X)
    >>> columns  # bonus_malus 50 and the other most frequent values are the references
    ... # doctest: +NORMALIZE_WHITESPACE
    ('intercept', 'driver_age[50]', 'licence_years[5]', 'bonus_malus[100]',
     'vehicle_age[0]', 'density[spline_02]', 'density[spline_03]',
     'density[spline_04]', 'density[spline_05]', 'vehicle_brand[B12]',
     'fuel[diesel]')
    >>> design.toarray()[:, :5]
    array([[1., 0., 0., 1., 0.],
           [1., 1., 1., 0., 1.],
           [1., 0., 0., 0., 0.]])
    """
    n = _check_frame(X)
    spline_slots = _SPLINE_DEGREE + 1  # non-zero B-splines at a point
    slots = _Slots(n, 1 + len(INTEGER_FEATURES) + spline_slots + len(CATEGORICAL_FEATURES))
    slots.column("intercept", np.ones(n))
    for name in INTEGER_FEATURES:
        values = np.asarray(X[name].to_numpy())
        transform(name, values)  # validates: finite, in the domain of t_j
        levels, codes, counts = np.unique(values, return_inverse=True, return_counts=True)
        labels = [str(level.item()) for level in levels]
        reference = int(np.argmax(counts)) if counts.size else 0  # first maximum: smallest value
        slots.indicators(name, codes.astype(np.int64).reshape(-1), labels, reference)
    x = transform("density", X["density"])
    knots = _spline_knots(x) if n else np.empty(0, dtype=np.float64)
    if knots.size:
        basis = sparse.csr_array(BSpline.design_matrix(x, knots, _SPLINE_DEGREE))
        names = [f"density[spline_{j:02d}]" for j in range(2, basis.shape[1] + 1)]
        slots.basis(names, sparse.csr_array(basis[:, 1:]), spline_slots)
    for name in CATEGORICAL_FEATURES:
        present, codes = np.unique(category_codes(name, X[name]), return_inverse=True)
        labels = [CATEGORIES[name][level] for level in present]
        slots.indicators(name, codes.astype(np.int64).reshape(-1), labels, 0)
    return slots.matrix(), tuple(slots.names)


# --- Kullback-Leibler projection -----------------------------------------------------


def _gram(design: sparse.csr_array, transposed: sparse.csr_array, weight: FloatArray) -> FloatArray:
    """Return ``B' diag(weight) B`` as a dense, exactly symmetric matrix.

    `transposed` is ``B'`` in CSR form; its column indices are the rows of
    ``B``. The weighted copy shares them, so only the values are new.
    """
    values = weight[transposed.indices]
    values *= transposed.data
    weighted = sparse.csr_array(
        (values, transposed.indices, transposed.indptr), shape=transposed.shape
    )
    gram = np.asarray((weighted @ design).toarray(), dtype=np.float64)
    return (gram + gram.T) / 2.0


def _independent(gram: FloatArray) -> IntArray:
    """Positions of a maximal set of linearly independent columns, ascending.

    Columns whose weighted norm is zero are dropped first; the rest are
    chosen by a Cholesky factorisation with diagonal pivoting of the Gram
    matrix scaled to unit diagonal, stopped at pivots below `RANK_TOLERANCE`.
    """
    diagonal = np.diag(gram)
    nonzero = np.flatnonzero(diagonal > 0.0).astype(np.int64)
    if nonzero.size == 0:
        return nonzero
    scale = 1.0 / np.sqrt(diagonal[nonzero])
    unit = gram[np.ix_(nonzero, nonzero)] * np.outer(scale, scale)
    _, pivots, rank, info = lapack.dpstrf(unit, tol=RANK_TOLERANCE)
    if info < 0:  # pragma: no cover - an argument error of the LAPACK call
        raise RuntimeError(f"LAPACK dpstrf failed with info={info}")
    chosen = np.sort(np.asarray(pivots[:rank], dtype=np.int64) - 1)
    return nonzero[chosen]


def _newton_step(gram: FloatArray, gradient: FloatArray) -> FloatArray:
    """Solve ``gram @ step = gradient`` by a Cholesky factorisation with unit-diagonal scaling."""
    scale = 1.0 / np.sqrt(np.diag(gram))
    try:
        factor = linalg.cho_factor(gram * np.outer(scale, scale), check_finite=True)
    except (linalg.LinAlgError, ValueError) as error:  # ValueError: not finite
        raise RuntimeError(
            f"the Hessian of the Kullback-Leibler projection is not positive definite: {error}"
        ) from None
    return np.asarray(linalg.cho_solve(factor, gradient * scale) * scale, dtype=np.float64)


def kl_projection(
    design: sparse.csr_array | FloatArray, lambda_true: FloatArray, exposure: FloatArray
) -> Projection:
    """Project the true rate on a log-linear class in the Kullback-Leibler sense.

    Finds ``mu = exp(design @ theta)`` that minimises
    ``sum_i e_i (mu_i - lambda_i log mu_i)``, equivalently the excess
    deviance ``Excess(mu)`` of `insbench.metrics`: the best predictor of the
    class, judged against the truth. See `insbench.ceilings` for the
    algorithm.

    Parameters
    ----------
    design : scipy.sparse.csr_array or numpy.ndarray
        The design ``B``, one row per policy. May be rank deficient; columns
        that are zero or linear combinations of others are dropped, which does
        not change the class.
    lambda_true : numpy.ndarray
        True rates, finite and ``> 0``, one per row of `design`.
    exposure : numpy.ndarray
        Exposures (weights), finite and ``> 0``.

    Returns
    -------
    Projection
        The minimising rate, the rank of the design and the number of
        Newton iterations.

    Raises
    ------
    ValueError
        If the shapes do not match, the dataset is empty, or a rate or an
        exposure is not finite and positive.
    RuntimeError
        If Newton's method does not converge within `MAX_ITERATIONS`
        iterations, or a Hessian is not positive definite in floating point.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.ceilings import kl_projection
    >>> design = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 1.0]])  # intercept, indicator
    >>> projection = kl_projection(design, np.array([0.1, 0.2, 0.4]), np.ones(3))
    >>> projection.rate.round(12), projection.rank
    (array([0.1, 0.3, 0.3]), 2)

    This class holds any rate per group of equal rows, so the projection is
    the exposure-weighted mean rate of each group, as for the best constant.
    """
    if (
        isinstance(design, sparse.csr_array)
        and design.dtype == np.float64
        and design.has_canonical_format
    ):
        matrix = design  # never modified below
    else:
        matrix = sparse.csr_array(design, dtype=np.float64, copy=True)
        matrix.sum_duplicates()
    lam = metrics._check_truth("lambda_true", lambda_true, None)
    e = metrics._check_truth("exposure", exposure, lam.size)
    if matrix.ndim != 2 or matrix.shape[0] != lam.size:
        raise ValueError(
            f"design must have one row per policy: shape {matrix.shape}, {lam.size:,} policies"
        )
    if not np.isfinite(matrix.data).all():
        raise ValueError("design must be finite")

    transposed = sparse.csr_array(matrix.T)
    full_gram = _gram(matrix, transposed, e)
    keep = _independent(full_gram)
    if keep.size == 0:
        raise ValueError("the design has no non-zero column: the class is empty")
    basis = matrix
    if keep.size < matrix.shape[1]:
        del transposed
        basis = sparse.csr_array(matrix[:, keep])
        transposed = sparse.csr_array(basis.T)

    # Start: least squares of log(lambda) weighted by exposure. An entry of the Gram matrix
    # depends only on its two columns, so the kept block is the Gram matrix of the kept ones.
    gram = full_gram[np.ix_(keep, keep)]
    theta = _newton_step(gram, transposed @ (e * np.log(lam)))
    eta = np.asarray(basis @ theta, dtype=np.float64)
    largest = math.inf
    with np.errstate(over="ignore"):
        for iteration in range(1, MAX_ITERATIONS + 1):
            mu = np.exp(eta)
            gradient = np.asarray(transposed @ (e * (mu - lam)), dtype=np.float64)
            step = _newton_step(_gram(basis, transposed, e * mu), gradient)
            change_eta = -np.asarray(basis @ step, dtype=np.float64)
            largest = float(np.max(np.abs(change_eta)))
            if largest < STEP_TOLERANCE:
                theta = theta - step
                rate = np.exp(np.asarray(basis @ theta, dtype=np.float64))
                return Projection(rate=rate, rank=int(keep.size), n_iterations=iteration)
            size = 1.0
            for _ in range(_MAX_TRIALS):
                trial = size * change_eta
                # Objective change, term by term: accurate however small the step.
                change = float(np.sum(e * (mu * np.expm1(trial) - lam * trial)))
                if change <= 0.0:
                    break
                size /= 2.0
            else:
                raise RuntimeError(
                    "the Kullback-Leibler projection found no step that decreases the "
                    f"objective at iteration {iteration}"
                )
            theta = theta - size * step
            eta = np.asarray(basis @ theta, dtype=np.float64)
    raise RuntimeError(
        f"the Kullback-Leibler projection did not converge in {MAX_ITERATIONS} Newton "
        f"iterations (last change of log mu {largest:.3g}, tolerance {STEP_TOLERANCE:g})"
    )


# --- ceilings ------------------------------------------------------------------------


def class_ceilings(
    X: pd.DataFrame,  # noqa: N803
    lambda_true: npt.ArrayLike,
    exposure: npt.ArrayLike,
) -> Ceilings:
    """Compute the linear and the additive ceiling of a set of policies.

    ``Task.ceilings`` calls this with the policies of a dataset of the task.

    Parameters
    ----------
    X : pandas.DataFrame
        Features with at least the numeric and categorical features of the
        truth (other columns are ignored), one row per policy.
    lambda_true : array_like
        True annual claim frequencies, finite and ``> 0``.
    exposure : array_like
        Exposures in years, finite and ``> 0``.

    Returns
    -------
    Ceilings
        Both ceilings and their excesses. When all true frequencies are equal
        the ceilings are ``NaN`` and every excess is 0 (the constant is in
        both classes); no projection is computed then.

    Raises
    ------
    TypeError
        If `X` is not a DataFrame or an array has a wrong dtype.
    ValueError
        If the lengths differ, there are no policies, or a value is out of
        its domain.
    RuntimeError
        If a projection does not converge (see `kl_projection`).

    Examples
    --------
    >>> import numpy as np
    >>> from insbench import make_task
    >>> from insbench.ceilings import class_ceilings
    >>> data = make_task(0, n_policies=1_000).data
    >>> age = data.X["driver_age"].to_numpy()
    >>> lam = 0.1 * np.exp(((age - 50) / 20) ** 2)  # a U-shaped truth in age only
    >>> ceilings = class_ceilings(data.X, lam, data.exposure)
    >>> bool(ceilings.linear < 0.9), round(ceilings.additive, 9)
    (True, 1.0)
    """
    lam = metrics._check_truth("lambda_true", lambda_true, None)
    e = metrics._check_truth("exposure", exposure, lam.size)
    n = _check_frame(X)
    if n != lam.size:
        raise ValueError(f"X has {n:,} rows but lambda_true has {lam.size:,} entries")

    total_exposure = float(np.sum(e))
    constant = metrics._best_constant(lam, float(np.sum(e * lam)), total_exposure)
    reference = metrics._excess(np.asarray(constant), lam, e, total_exposure)
    excess = {}
    # One design at a time, to keep the memory low. The linear design reads and validates
    # every feature the additive one reads, so an invalid X fails before any projection.
    for name, build in (("linear", linear_class_design), ("additive", additive_class_design)):
        design, _ = build(X)
        if reference > 0.0:
            rate = kl_projection(design, lam, e).rate
            excess[name] = metrics._excess(rate, lam, e, total_exposure)
        del design
    if not reference > 0.0:
        return Ceilings(math.nan, math.nan, reference, 0.0, 0.0, n)
    return Ceilings(
        linear=metrics._score(excess["linear"], reference),
        additive=metrics._score(excess["additive"], reference),
        best_constant_excess=reference,
        linear_excess=excess["linear"],
        additive_excess=excess["additive"],
        n_policies=n,
    )
