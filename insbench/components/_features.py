"""Feature access, the reference sample and spline functions (internal).

`FeatureView` turns a feature frame into validated arrays once, so that every
component reads the same transforms and category codes. `Reference` is the
reference sample ``R`` with the statistics the builders share. `Spline` is a
B-spline function of one transformed feature; it is the only curve type stored
in a world. `design_dot` evaluates a function that is linear in the columns of
the linear design without forming the design.

Everything here is evaluated with elementwise operations, so the value for one
policy never depends on the other policies in the frame.

The summaries that a world stores of its reference sample are computed here
too, for the frequency (`insbench.world`) and the severity
(`insbench.severity`) alike: `evaluate_components` (every component on a
view, after validating every feature of the truth), `linear_share` and
`additive_share` (the shares of spec §5.6) and `main_effect_summary` with
`check_main_effect_values` (the main effects of spec §5.6).
"""

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy import linalg, sparse
from scipy.interpolate import BSpline
from scipy.linalg import lapack

from insbench.ceilings import RANK_TOLERANCE, additive_class_design
from insbench.components._numerics import (
    FloatArray,
    IntArray,
    WorldError,
    frozen,
    moments,
    solve_centred,
    spread,
)
from insbench.portfolio import (
    CATEGORICAL_FEATURES,
    CATEGORIES,
    DESIGN_COLUMNS,
    DESIGN_SLICES,
    FEATURE_RANGE,
    NUMERIC_FEATURES,
    TRANSFORM_FORMULA,
    TRANSFORM_RANGE,
    category_codes,
    transform,
)

__all__ = [
    "GRID_FEATURES",
    "MAIN_EFFECT_POINTS",
    "MAIN_EFFECT_RANGE",
    "QUANTILE_LEVELS",
    "FeatureView",
    "Reference",
    "Spline",
    "additive_share",
    "check_main_effect_values",
    "design_coefficients",
    "design_dot",
    "evaluate_components",
    "linear_columns",
    "linear_share",
    "main_effect_summary",
    "spline_basis",
]

_TRUTH_FEATURES: Final[tuple[str, ...]] = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)

QUANTILE_LEVELS: Final[tuple[float, ...]] = (0.01, 0.25, 0.5, 0.75, 0.99)
"""Levels of the quantiles of the truth stored in a reference summary."""

MAIN_EFFECT_RANGE: Final[tuple[float, float]] = (0.01, 0.99)
"""Quantiles of ``R`` between which the main effects of a reference summary are measured."""

MAIN_EFFECT_POINTS: Final[int] = 201
"""Points of the grid on which the main effect of ``density`` is measured."""

GRID_FEATURES: Final[frozenset[str]] = frozenset({"density"})
"""Numeric features with continuous values; the others are integers."""


class FeatureView:
    """Validated transforms and category codes of a feature frame, computed once.

    Parameters
    ----------
    frame : pandas.DataFrame
        Features with at least the numeric and categorical features of the
        truth. Other columns (``area``, ``aux_*``) are never read.

    Raises
    ------
    TypeError
        If `frame` is not a DataFrame.
    ValueError
        If a feature of the truth is missing.

    Notes
    -----
    Values are validated when a feature is first read: numeric features must be
    finite and inside their logical range (`insbench.portfolio.FEATURE_RANGE`),
    categorical features must take values from their category lists.
    """

    def __init__(self, frame: pd.DataFrame) -> None:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"X must be a pandas DataFrame, got {type(frame).__name__}")
        missing = [name for name in _TRUTH_FEATURES if name not in frame.columns]
        if missing:
            raise ValueError(f"X lacks the columns {missing} needed by the truth")
        self._frame = frame
        self.n: int = len(frame)
        self._raw: dict[str, FloatArray] = {}
        self._t: dict[str, FloatArray] = {}
        self._codes: dict[str, IntArray] = {}

    @property
    def frame(self) -> pd.DataFrame:
        """The feature frame the view reads (not copied; never modified)."""
        return self._frame

    def raw(self, name: str) -> FloatArray:
        """Return the values of a numeric feature as float64, validated (read-only)."""
        if name not in self._raw:
            column: Any = self._frame[name]
            try:
                values = np.array(column, dtype=np.float64)
            except (TypeError, ValueError) as error:
                raise TypeError(f"values of {name!r} must be real numbers: {error}") from None
            if values.shape != (self.n,):
                raise ValueError(f"X must have exactly one column named {name!r}")
            low, high = FEATURE_RANGE[name]
            if self.n:
                if not np.isfinite(values).all():
                    raise ValueError(f"values of {name!r} must be finite")
                smallest, largest = float(np.min(values)), float(np.max(values))
                if smallest < low or largest > high:
                    bad = smallest if smallest < low else largest
                    raise ValueError(
                        f"values of {name!r} must lie in its range [{low:g}, {high:g}], got {bad!r}"
                    )
            values.setflags(write=False)
            self._raw[name] = values
        return self._raw[name]

    def t(self, name: str) -> FloatArray:
        """Return the transform ``t_j`` of a numeric feature (read-only)."""
        if name not in self._t:
            raw = self.raw(name)
            if TRANSFORM_FORMULA[name] == "x":
                self._t[name] = raw
            else:
                values = transform(name, raw)
                values.setflags(write=False)
                self._t[name] = values
        return self._t[name]

    def codes(self, name: str) -> IntArray:
        """Return the category codes of a categorical feature (read-only)."""
        if name not in self._codes:
            column: Any = self._frame[name]
            if getattr(column, "ndim", 1) != 1:
                raise ValueError(f"X must have exactly one column named {name!r}")
            codes = np.array(category_codes(name, column), dtype=np.int64)
            codes.setflags(write=False)
            self._codes[name] = codes
        return self._codes[name]


def design_dot(view: FeatureView, coef: FloatArray) -> FloatArray:
    """Evaluate ``linear_design(X)[0] @ coef`` without the design matrix.

    Parameters
    ----------
    view : FeatureView
        The policies.
    coef : numpy.ndarray
        One coefficient per column of `insbench.portfolio.DESIGN_COLUMNS`.

    Returns
    -------
    numpy.ndarray
        float64, one value per policy: the intercept, plus ``coef_j * t_j`` for
        each numeric feature, plus the coefficient of each policy's level of
        each categorical feature (zero for the reference level). Terms with a
        zero coefficient are skipped.
    """
    if coef.shape != (len(DESIGN_COLUMNS),):
        raise ValueError(f"coef must have shape ({len(DESIGN_COLUMNS)},), got {coef.shape}")
    out = np.full(view.n, coef[0], dtype=np.float64)
    for name in NUMERIC_FEATURES:
        slope = float(coef[DESIGN_SLICES[name].start])
        if slope != 0.0:
            out += slope * view.t(name)
    for name in CATEGORICAL_FEATURES:
        table = np.concatenate(([0.0], coef[DESIGN_SLICES[name]]))
        if table.any():
            out += table[view.codes(name)]
    return out


@dataclass(frozen=True, eq=False)
class Spline:
    """A B-spline function of one transformed feature, constant outside its interval.

    Parameters
    ----------
    feature : str
        Numeric feature whose transform ``t_j`` is the argument.
    degree : int
        3 (cubic) or 1 (piecewise linear).
    knots : array-like
        Full knot vector on the scale of ``t_j``, non-decreasing, with
        ``degree + 1`` equal knots at each end and strictly increasing knots
        in between. The base interval is ``[knots[0], knots[-1]]``.
    coef : array-like
        One coefficient per basis function: ``len(knots) - degree - 1`` values.

    Notes
    -----
    Arguments are clamped to the base interval, so the function is bounded by
    its coefficients for every input (the B-spline basis is non-negative and
    sums to one).

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.components import Spline
    >>> hat = Spline("vehicle_age", 1, [0.0, 0.0, 10.0, 30.0, 30.0], [1.0, 3.0, 2.0])
    >>> hat(np.array([-5.0, 0.0, 5.0, 10.0, 20.0, 99.0]))
    array([1. , 1. , 2. , 3. , 2.5, 2. ])
    """

    feature: str
    degree: int
    knots: FloatArray
    coef: FloatArray

    def __post_init__(self) -> None:
        if self.feature not in TRANSFORM_FORMULA:
            raise ValueError(f"{self.feature!r} is not a numeric feature of the truth")
        if isinstance(self.degree, bool) or self.degree not in (1, 3):
            raise ValueError(f"degree must be 1 or 3, got {self.degree!r}")
        knots, coef = frozen(self.knots), frozen(self.coef)
        k = self.degree
        if knots.ndim != 1 or coef.ndim != 1 or len(knots) != len(coef) + k + 1 or len(coef) <= k:
            raise ValueError(
                f"a spline of degree {k} needs len(knots) == len(coef) + {k + 1} and more than "
                f"{k} coefficients, got {len(knots)} knots and {len(coef)} coefficients"
            )
        if not (np.isfinite(knots).all() and np.isfinite(coef).all()):
            raise ValueError("knots and coefficients of a spline must be finite")
        inner = knots[k : len(knots) - k]
        clamped = (knots[: k + 1] == knots[0]).all() and (knots[-k - 1 :] == knots[-1]).all()
        if not (clamped and (np.diff(inner) > 0.0).all()):
            raise ValueError(
                f"knots of a spline need {k + 1} equal knots at each end and strictly "
                "increasing knots in between"
            )
        object.__setattr__(self, "knots", knots)
        object.__setattr__(self, "coef", coef)

    @property
    def lower(self) -> float:
        """Left end of the base interval."""
        return float(self.knots[0])

    @property
    def upper(self) -> float:
        """Right end of the base interval."""
        return float(self.knots[-1])

    def __call__(self, t: FloatArray) -> FloatArray:
        """Evaluate the function at values of ``t_j``."""
        clamped = np.clip(t, self.lower, self.upper)
        curve = BSpline(self.knots, self.coef, self.degree, extrapolate=False)
        return np.asarray(curve(clamped), dtype=np.float64)

    def shifted(self, delta: float) -> "Spline":
        """Return the function plus a constant (the basis sums to one)."""
        return Spline(self.feature, self.degree, self.knots, self.coef + delta)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready description.

        Returns
        -------
        dict
            ``feature``, ``transform`` (the formula of ``t_j``, for readers),
            ``degree``, ``knots`` and ``coefficients``.
        """
        return {
            "feature": self.feature,
            "transform": TRANSFORM_FORMULA[self.feature],
            "degree": self.degree,
            "knots": self.knots.tolist(),
            "coefficients": self.coef.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Spline":
        """Rebuild a spline from `to_dict` output."""
        return cls(data["feature"], data["degree"], data["knots"], data["coefficients"])


def spline_basis(knots: FloatArray, degree: int, t: FloatArray) -> FloatArray:
    """Evaluate every B-spline of a knot vector.

    Parameters
    ----------
    knots : numpy.ndarray
        Full knot vector, as for `Spline`.
    degree : int
        Degree of the B-splines.
    t : numpy.ndarray
        Arguments; clamped to the base interval.

    Returns
    -------
    numpy.ndarray
        Shape ``(len(t), len(knots) - degree - 1)``; the rows sum to one.
    """
    size = len(knots) - degree - 1
    curve = BSpline(knots, np.eye(size), degree, extrapolate=False)
    return np.asarray(curve(np.clip(t, knots[0], knots[-1])), dtype=np.float64)


class Reference:
    """The reference sample ``R`` and the statistics the component builders share.

    Parameters
    ----------
    features : pandas.DataFrame
        Features of the reference policies (no noise features).
    exposure : numpy.ndarray
        Their exposure in years.

    Raises
    ------
    WorldError
        If a numeric feature is (almost) constant on ``R`` or a level of a
        categorical feature does not occur in ``R``: the sample is too small
        to define the world.

    Notes
    -----
    ``centre`` and ``scale`` are the mean and the population standard deviation
    of every ``t_j`` on ``R``, in the order of `NUMERIC_FEATURES`.
    """

    def __init__(self, features: pd.DataFrame, exposure: FloatArray) -> None:
        self.view = FeatureView(features)
        self.n: int = self.view.n
        if exposure.shape != (self.n,):
            raise ValueError("exposure must have one value per reference policy")
        self.exposure = exposure
        centre, scale = [], []
        for name in NUMERIC_FEATURES:
            low, high = TRANSFORM_RANGE[name]
            mean, sd = spread(self.view.t(name), scale=high - low, what=f"the feature {name!r}")
            centre.append(mean)
            scale.append(sd)
        self.centre = frozen(centre)
        self.scale = frozen(scale)
        for name in CATEGORICAL_FEATURES:
            counts = np.bincount(self.view.codes(name), minlength=len(CATEGORIES[name]))
            if int(np.min(counts)) == 0:
                level = CATEGORIES[name][int(np.argmin(counts))]
                raise WorldError(
                    f"the reference sample of {self.n} policies has no policy with "
                    f"{name} = {level!r}; it is too small to define the world"
                )
        self._standardised: dict[str, FloatArray] = {}
        self._distinct: dict[str, tuple[FloatArray, IntArray]] = {}
        self._additive: _AdditiveFactor | None = None  # see additive_share

    def moments(self, name: str) -> tuple[float, float]:
        """Return mean and sd of ``t_j`` on ``R`` for a numeric feature."""
        index = NUMERIC_FEATURES.index(name)
        return float(self.centre[index]), float(self.scale[index])

    def standardised(self, name: str) -> FloatArray:
        """Return ``(t_j - mean) / sd`` on ``R`` for a numeric feature."""
        if name not in self._standardised:
            mean, sd = self.moments(name)
            self._standardised[name] = (self.view.t(name) - mean) / sd
        return self._standardised[name]

    def distinct(self, name: str) -> tuple[FloatArray, IntArray]:
        """Return the distinct raw values of a numeric feature on ``R`` and their counts.

        The values are raw (not transformed): for the integer features they
        are exact, so everything derived from them (knots, thresholds, which
        basis is used) is identical on every platform.
        """
        if name not in self._distinct:
            values, counts = np.unique(self.view.raw(name), return_counts=True)
            self._distinct[name] = (
                np.asarray(values, dtype=np.float64),
                np.asarray(counts, dtype=np.int64),
            )
        return self._distinct[name]


def linear_columns(reference: Reference, work: FloatArray, skip: Collection[str] = ()) -> list[str]:
    """Write the linear design on ``R``, without its intercept, into `work`.

    Parameters
    ----------
    reference : Reference
        The reference sample.
    work : numpy.ndarray
        Array of shape ``(n, >= number of columns)``; its first columns are
        overwritten.
    skip : collection of str
        Numeric features whose column is left out (because a spline basis of
        the same feature, which contains ``t_j``, is part of the design).

    Returns
    -------
    list of str
        Names of the columns written, a subset of
        `insbench.portfolio.DESIGN_COLUMNS` in order: the standardised
        ``t_j`` of each numeric feature, then the 0/1 columns of the
        non-reference levels. Any linear function of the design columns is a
        linear function of these and the intercept.
    """
    labels: list[str] = []
    for name in NUMERIC_FEATURES:
        if name in skip:
            continue
        work[:, len(labels)] = reference.standardised(name)
        labels.append(name)
    for name in CATEGORICAL_FEATURES:
        codes = reference.view.codes(name)
        for level in range(1, len(CATEGORIES[name])):  # a loop over levels
            work[:, len(labels)] = codes == level
            labels.append(DESIGN_COLUMNS[DESIGN_SLICES[name].start + level - 1])
    return labels


def design_coefficients(
    reference: Reference, labels: Sequence[str], coef: FloatArray, intercept: float
) -> FloatArray:
    """Convert a fit on `linear_columns` into coefficients of the linear design.

    Parameters
    ----------
    reference : Reference
        The reference sample (for the standardisation of the numeric columns).
    labels : sequence of str
        Column names returned by `linear_columns`.
    coef : numpy.ndarray
        One coefficient per label.
    intercept : float
        Intercept of the fit.

    Returns
    -------
    numpy.ndarray
        Shape ``(39,)``: coefficients on the raw columns of
        `insbench.portfolio.DESIGN_COLUMNS` (``t_j`` not standardised), for
        `design_dot`.
    """
    position = {name: index for index, name in enumerate(DESIGN_COLUMNS)}
    out = np.zeros(len(DESIGN_COLUMNS), dtype=np.float64)
    constant = float(intercept)
    for label, value in zip(labels, coef.tolist(), strict=True):
        if label in TRANSFORM_FORMULA:
            mean, sd = reference.moments(label)
            slope = value / sd
            out[position[label]] = slope
            constant -= slope * mean
        else:
            out[position[label]] = value
    out[0] = constant
    return out


def evaluate_components(
    view: FeatureView, components: Mapping[str, Callable[[FeatureView], FloatArray] | None]
) -> dict[str, FloatArray]:
    """Validate every feature of the truth and evaluate the components that are present.

    Parameters
    ----------
    view : FeatureView
        The policies.
    components : mapping of str to component or None
        The components by name, ``None`` for a component with zero weight.

    Returns
    -------
    dict of str to numpy.ndarray
        One entry per component that is not ``None``, in the order of
        `components`.

    Notes
    -----
    Every numeric and categorical feature of the truth is validated, also
    those that no present component reads (``inter`` reads only the features
    of its terms); the view caches what it read.
    """
    for name in NUMERIC_FEATURES:
        view.raw(name)
    for name in CATEGORICAL_FEATURES:
        view.codes(name)
    return {
        name: component(view) for name, component in components.items() if component is not None
    }


def linear_share(reference: Reference, eta: FloatArray) -> float:
    """Return the R^2 of a least-squares fit of `eta` on the linear design on ``R``."""
    width = len(DESIGN_COLUMNS) - 1
    work = np.empty((reference.n, width + 1), dtype=np.float64, order="F")
    labels = linear_columns(reference, work)
    work[:, width] = eta
    coef, intercept, _ = solve_centred(work, labels, what="the linear share of the truth")
    del work
    fit = design_coefficients(reference, labels, coef[:, 0], float(intercept[0]))
    residual = eta - design_dot(reference.view, fit)
    return 1.0 - moments(residual)[1] ** 2 / moments(eta)[1] ** 2


@dataclass(frozen=True, eq=False)
class _AdditiveFactor:
    """The additive class design on ``R`` and the pivoted Cholesky factor of its Gram matrix."""

    design: Any  # scipy.sparse array, n x p
    transposed: Any  # its transpose, CSR
    columns: IntArray  # the kept columns, in pivot order
    scale: FloatArray  # 1 / sqrt of their Gram diagonal
    upper: FloatArray  # P' A P = U' U on the kept columns, A scaled to unit diagonal


def _additive_factor(reference: Reference) -> _AdditiveFactor:
    """Return the factorisation of the additive class design of ``R``, computed once.

    It depends on the reference features only, so the frequency and the severity of a
    world share it (`Reference` caches it).
    """
    if reference._additive is None:
        design, _ = additive_class_design(reference.view.frame)
        transposed = sparse.csr_array(design.T)
        gram = np.asarray((transposed @ design).toarray(), dtype=np.float64)
        gram = (gram + gram.T) / 2.0
        diagonal = np.diag(gram)
        nonzero = np.flatnonzero(diagonal > 0.0)
        scale = 1.0 / np.sqrt(diagonal[nonzero])
        unit = gram[np.ix_(nonzero, nonzero)] * np.outer(scale, scale)
        factor, pivots, rank, info = lapack.dpstrf(unit, tol=RANK_TOLERANCE)
        if info < 0:  # pragma: no cover - an argument error of the LAPACK call
            raise RuntimeError(f"LAPACK dpstrf failed with info={info}")
        kept = np.asarray(pivots[:rank], dtype=np.int64) - 1
        reference._additive = _AdditiveFactor(
            design=design,
            transposed=transposed,
            columns=np.asarray(nonzero[kept], dtype=np.int64),
            scale=np.asarray(scale[kept], dtype=np.float64),
            # P' A P = U' U; the strict lower part of the factor is A's
            upper=np.triu(factor[:rank, :rank]),
        )
    return reference._additive


def additive_share(reference: Reference, eta: FloatArray) -> float:
    """Return the R^2 of a least-squares fit of `eta` on the additive class design on ``R``.

    The design is `insbench.ceilings.additive_class_design` of the reference features,
    sparse (at most 13 entries per row). The normal equations are formed from it, scaled
    to unit diagonal and factorised by a Cholesky factorisation with diagonal pivoting
    (LAPACK ``dpstrf``) that stops at pivots below `insbench.ceilings.RANK_TOLERANCE`;
    the columns after the stop are linear combinations of the kept ones and get a zero
    coefficient. The residual is evaluated from the design, not from the normal equations.
    The factorisation depends on ``R`` only and is computed once per `Reference`.
    """
    fit = _additive_factor(reference)
    target = eta - float(np.mean(eta))  # the design holds the intercept; this only helps rounding
    rhs = np.asarray(fit.transposed @ target, dtype=np.float64)[fit.columns] * fit.scale
    inner = linalg.solve_triangular(fit.upper, rhs, trans="T", check_finite=False)
    solution = linalg.solve_triangular(fit.upper, inner, check_finite=False)
    coef = np.zeros(fit.design.shape[1], dtype=np.float64)
    coef[fit.columns] = solution * fit.scale
    residual = target - np.asarray(fit.design @ coef, dtype=np.float64)
    return 1.0 - moments(residual)[1] ** 2 / moments(eta)[1] ** 2


def check_main_effect_values(feature: str, values: Any) -> FloatArray:
    """Validate the arguments of a main effect and return the values as float64.

    Parameters
    ----------
    feature : str
        Must be one of `insbench.portfolio.NUMERIC_FEATURES`.
    values : array-like
        One-dimensional raw values of the feature, finite and inside its
        logical range (`insbench.portfolio.FEATURE_RANGE`).

    Returns
    -------
    numpy.ndarray
        The values as a new float64 array.

    Raises
    ------
    ValueError
        If `feature` is not a numeric feature of the truth, `values` is not
        one-dimensional, or a value is not finite or outside the range.
    """
    if feature not in NUMERIC_FEATURES:
        raise ValueError(
            f"{feature!r} is not a numeric feature of the truth; expected one of "
            f"{', '.join(NUMERIC_FEATURES)}"
        )
    raw = np.array(values, dtype=np.float64)
    if raw.ndim != 1:
        raise ValueError(f"values must be one-dimensional, got shape {raw.shape}")
    low, high = FEATURE_RANGE[feature]
    if not (np.isfinite(raw).all() and (raw >= low).all() and (raw <= high).all()):
        raise ValueError(
            f"values of {feature!r} must be finite and lie in its range [{low:g}, {high:g}]"
        )
    return raw


def main_effect_summary(
    reference: Reference, curve: Callable[[str, FloatArray], FloatArray]
) -> dict[str, dict[str, float]]:
    """Summarise the main effect of each numeric feature between the 1 % and 99 % quantiles of R.

    Parameters
    ----------
    reference : Reference
        The reference sample.
    curve : callable
        ``curve(feature, raw_values)``: the main effect of a feature at raw
        values inside its logical range.

    Returns
    -------
    dict
        For each numeric feature, the ``log_range`` (largest minus smallest
        value of `curve` between the `MAIN_EFFECT_RANGE` quantiles of the
        feature on ``R``, ``inverted_cdf``) and the values ``argmin`` and
        ``argmax`` of the feature where it is smallest and largest. The curve
        is evaluated on the distinct values of ``R`` in that range for the
        integer features and on `MAIN_EFFECT_POINTS` geometrically spaced
        points for `GRID_FEATURES`.
    """
    out = {}
    for feature in NUMERIC_FEATURES:
        raw = reference.view.raw(feature)
        low, high = (
            float(value) for value in np.quantile(raw, MAIN_EFFECT_RANGE, method="inverted_cdf")
        )
        if feature in GRID_FEATURES:
            values = np.geomspace(low, high, MAIN_EFFECT_POINTS)
        else:
            distinct, _ = reference.distinct(feature)
            values = distinct[(distinct >= low) & (distinct <= high)]
        effect = curve(feature, values)
        out[feature] = {
            "log_range": float(np.max(effect) - np.min(effect)),
            "argmin": float(values[int(np.argmin(effect))]),
            "argmax": float(values[int(np.argmax(effect))]),
        }
    return out
