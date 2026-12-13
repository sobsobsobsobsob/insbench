"""Feature access, the reference sample and spline functions (internal).

`FeatureView` turns a feature frame into validated arrays once, so that every
component reads the same transforms and category codes. `Reference` is the
reference sample ``R`` with the statistics the builders share. `Spline` is a
B-spline function of one transformed feature; it is the only curve type stored
in a world. `design_dot` evaluates a function that is linear in the columns of
the linear design without forming the design.

Everything here is evaluated with elementwise operations, so the value for one
policy never depends on the other policies in the frame.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline

from insbench.components._numerics import FloatArray, IntArray, WorldError, frozen, spread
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
    "FeatureView",
    "Reference",
    "Spline",
    "design_coefficients",
    "design_dot",
    "linear_columns",
    "spline_basis",
]

_TRUTH_FEATURES: Final[tuple[str, ...]] = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)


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
