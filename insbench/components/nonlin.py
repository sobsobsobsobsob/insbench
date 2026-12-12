r"""Component ``nonlin``: smooth shapes and step functions, orthogonal to the linear design.

**Smooth part.** For ``driver_age``, ``vehicle_age``, ``bonus_malus`` and
``density`` a cubic B-spline :math:`f_j` of :math:`t_j` on the fixed logical
range of :math:`t_j` (arguments are clamped to it), with six interior knots that
are random per world. Its coefficients are the least-squares fit of an anchor
shape on a fine grid plus normal noise. **Step part** (only if ``step_share``
:math:`q > 0`). For ``driver_age``, ``vehicle_age`` and ``bonus_malus`` a
function :math:`s_j` that is constant on three segments of the feature.

**Standardisation and saturation** (D-027). The anchors have arbitrary units
and the features are skewed (64 % of the policies sit at bonus-malus 50, and a
standardised shape reaches +16 standard deviations at bonus-malus 230), so a
raw sum would let the units decide the mix and a handful of policies carry
most of the signal. Every summand is therefore standardised on the reference
sample, saturated, and standardised again before it is weighted:

.. math::

    \operatorname{sat}(v) = 3 \tanh(v / 3),
    \qquad
    \tilde f_j = \operatorname{std} \operatorname{sat}(\operatorname{std} f_j),
    \qquad
    \tilde s_j = \operatorname{std} \operatorname{sat}(\operatorname{std} s_j)

where :math:`\operatorname{std}` subtracts the mean and divides by the
standard deviation on the reference sample. :math:`\operatorname{sat}` is close
to the identity for the bulk (:math:`\operatorname{sat}(1) = 0.96`) and bounded
by 3 (`insbench.components._numerics.SATURATION`). It is applied to one
function of one feature at a time, so the component stays additive.

**Orthogonalisation** (spec §5.3, D-016).

.. math::

    g_\text{smooth} = \operatorname{std} \operatorname{res}\Big(
        \sum_j \omega_j \tilde f_j \,\Big|\, X_\text{lin}\Big),
    \qquad
    g_\text{step} = \operatorname{std} \operatorname{res}\Big(
        \sum_j \omega'_j \tilde s_j \,\Big|\, [X_\text{lin}, g_\text{smooth}]\Big)

.. math::

    z_\text{nonlin} = \operatorname{std}\big(\sqrt{1 - q}\, g_\text{smooth}
                                              + \sqrt{q}\, g_\text{step}\big)

The residualisation coefficients are stored, so :math:`z_\text{nonlin}` is a
function of the features of any policy. The saturation bounds the summands,
not the component: the linear fit that is subtracted grows with :math:`t_j`,
so the contribution of one feature to :math:`z_\text{nonlin}` can still reach
about ten standard deviations at the far end of its range (``bonus_malus`` and
``driver_age`` are typical). The component is additive, so these extremes add
up at a corner of several features: over the level 1 and 2 presets with
``dgp_seed`` 1 to 10, :math:`|z_\text{nonlin}|` reaches 17.1 on the box of valid
feature values against at most 9.6 on the reference sample, which covers the
full range of every numeric feature. See `insbench.world` for what this means
for :math:`\lambda`.

Step thresholds
---------------
The thresholds are values of the feature that occur in the reference sample,
on the raw scale, where the integer features are exact: a policy is in the
first segment if :math:`x \le a`, in the second if :math:`a < x \le b`, in the
third otherwise. `step_thresholds` takes them at two random quantile levels
and corrects for atoms so that every segment contains reference policies.

Least squares
-------------
Both residualisations use one QR factorisation of the linear design on the
reference sample (38 centred and scaled columns plus the intercept; it is full
rank because every level occurs and no numeric feature is a function of the
others). :math:`g_\text{smooth}` is orthogonal to that design, so the second
residualisation is the residual on the design followed by one projection on
:math:`g_\text{smooth}`. The anchor fit is a separate, small problem on the
grid (nine B-splines and an intercept). Every mean and standard deviation is
measured on the values that the evaluation code itself produces on the
reference sample.

Streams (world): ``nonlin/<feature>`` gives, in this order, six uniforms (the
knots), ten standard normals (the coefficient noise) and one uniform (the
weight); ``nonlin/steps_<feature>`` gives two uniforms (the quantile levels of
the thresholds), three standard normals (the levels) and one uniform (the
weight). The step streams are used only if ``step_share`` is positive.
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Final

import numpy as np

from insbench.components._features import (
    FeatureView,
    Reference,
    Spline,
    design_coefficients,
    design_dot,
    linear_columns,
    spline_basis,
)
from insbench.components._numerics import (
    FloatArray,
    IndexArray,
    IntArray,
    WorldError,
    frozen,
    moments,
    residual_scale,
    saturate,
    solve_centred,
    spread,
)
from insbench.portfolio import DESIGN_COLUMNS, TRANSFORM_RANGE
from insbench.rng import world_stream

__all__ = [
    "GRID_SIZE",
    "KNOT_MARGIN",
    "MIN_KNOT_GAP",
    "NOISE_SCALE",
    "N_KNOTS",
    "SMOOTH_FEATURES",
    "STEP_FEATURES",
    "STEP_QUANTILES",
    "WEIGHT_RANGE",
    "NonlinComponent",
    "SmoothShape",
    "StepShape",
    "anchor",
    "build_nonlin",
    "draw_knots",
    "fit_anchor",
    "step_thresholds",
]

SMOOTH_FEATURES: Final[tuple[str, ...]] = ("driver_age", "vehicle_age", "bonus_malus", "density")
"""Features with a smooth shape."""

STEP_FEATURES: Final[tuple[str, ...]] = ("driver_age", "vehicle_age", "bonus_malus")
"""Features with a step function (all integer valued)."""

N_KNOTS: Final[int] = 6
"""Interior knots of a smooth shape; the cubic spline has ``N_KNOTS + 4`` coefficients."""

KNOT_MARGIN: Final[float] = 0.05
"""Knots lie in the central ``1 - 2 * KNOT_MARGIN`` of the range of ``t_j``."""

MIN_KNOT_GAP: Final[float] = 0.02
"""Smallest distance between neighbouring knots, as a share of that central part."""

GRID_SIZE: Final[int] = 1001
"""Number of equally spaced points of the grid on which the anchor is fitted."""

NOISE_SCALE: Final[float] = 0.5
"""Coefficient noise in units of the standard deviation of the anchor coefficients."""

WEIGHT_RANGE: Final[tuple[float, float]] = (0.5, 1.5)
"""Range of the weights of the shapes (uniform)."""

STEP_QUANTILES: Final[tuple[float, float]] = (0.2, 0.8)
"""Range of the quantile levels of the two thresholds of a step function."""

_LN2: Final[float] = 0.6931471805599453
_DEGREE: Final[int] = 3


def _anchor_driver_age(t: FloatArray) -> FloatArray:
    late = np.maximum(0.0, (t - 70.0) / 20.0)
    return np.asarray(np.exp(-(t - 18.0) / 7.0) + 0.3 * late * late, dtype=np.float64)


def _anchor_vehicle_age(t: FloatArray) -> FloatArray:
    return np.asarray(-(1.0 - np.exp(-t / 4.0)), dtype=np.float64)


def _anchor_bonus_malus(t: FloatArray) -> FloatArray:
    # t = log(BM / 100), so log(BM / 50) = t + log 2.
    return np.asarray((t + _LN2) * (t + _LN2), dtype=np.float64)


def _anchor_density(t: FloatArray) -> FloatArray:
    return np.asarray(-np.exp(-t / 3.0), dtype=np.float64)


_ANCHORS: Final[Mapping[str, Callable[[FloatArray], FloatArray]]] = MappingProxyType(
    {
        "driver_age": _anchor_driver_age,
        "vehicle_age": _anchor_vehicle_age,
        "bonus_malus": _anchor_bonus_malus,
        "density": _anchor_density,
    }
)


def anchor(feature: str, t: FloatArray) -> FloatArray:
    r"""Evaluate the anchor shape of a smooth feature (spec §5.3).

    Parameters
    ----------
    feature : str
        One of `SMOOTH_FEATURES`.
    t : numpy.ndarray
        Values of the transform :math:`t_j`.

    Returns
    -------
    numpy.ndarray
        ``driver_age`` (:math:`t = A`):
        :math:`e^{-(A - 18)/7} + 0.3 \max(0, (A - 70)/20)^2`;
        ``vehicle_age`` (:math:`t = V`): :math:`-(1 - e^{-V/4})`;
        ``bonus_malus`` (:math:`t = \log(\text{BM}/100)`):
        :math:`\log(\text{BM}/50)^2 = (t + \log 2)^2`;
        ``density`` (:math:`t = \log D`): :math:`-e^{-t/3}`.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.components.nonlin import anchor
    >>> anchor("driver_age", np.array([18.0, 90.0])).round(4)
    array([1. , 0.3])
    """
    if feature not in _ANCHORS:
        raise ValueError(f"{feature!r} has no smooth shape; expected one of {SMOOTH_FEATURES}")
    return _ANCHORS[feature](np.asarray(t, dtype=np.float64))


def draw_knots(feature: str, uniforms: FloatArray) -> FloatArray:
    """Turn `N_KNOTS` uniforms into the full knot vector of a smooth shape.

    Parameters
    ----------
    feature : str
        One of `SMOOTH_FEATURES`.
    uniforms : numpy.ndarray
        `N_KNOTS` numbers in ``[0, 1)``.

    Returns
    -------
    numpy.ndarray
        Fourteen knots on the scale of ``t_j``: the ends of its logical range
        four times each and, between them, the interior knots. With sorted
        uniforms ``u_1 <= ... <= u_6`` the interior knots sit at the positions
        ``(k - 1) g + (1 - 5 g) u_k`` of the central 90 % of the range, ``g =
        MIN_KNOT_GAP``. This is the distribution of six sorted uniform points
        conditional on neighbours being at least ``g`` apart, so the knots are
        always distinct and well separated.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.components.nonlin import draw_knots
    >>> knots = draw_knots("vehicle_age", np.array([0.5, 0.5, 0.0, 1.0, 0.25, 0.75]))
    >>> knots[4:-4].round(3)
    array([ 1.5  ,  8.115, 14.73 , 15.27 , 21.885, 28.5  ])
    """
    low, high = TRANSFORM_RANGE[feature]
    ordered = np.sort(np.asarray(uniforms, dtype=np.float64))
    if ordered.shape != (N_KNOTS,):
        raise ValueError(f"expected {N_KNOTS} uniforms, got shape {ordered.shape}")
    position = MIN_KNOT_GAP * np.arange(N_KNOTS) + (1.0 - (N_KNOTS - 1) * MIN_KNOT_GAP) * ordered
    interior = low + (KNOT_MARGIN + (1.0 - 2.0 * KNOT_MARGIN) * position) * (high - low)
    return np.concatenate(([low] * (_DEGREE + 1), interior, [high] * (_DEGREE + 1)))


def fit_anchor(feature: str, knots: FloatArray) -> tuple[FloatArray, float]:
    """Fit the anchor shape of a feature by least squares on a fine grid.

    Parameters
    ----------
    feature : str
        One of `SMOOTH_FEATURES`.
    knots : numpy.ndarray
        Full knot vector from `draw_knots`.

    Returns
    -------
    coef : numpy.ndarray
        The ``N_KNOTS + 4`` B-spline coefficients closest to the anchor on
        `GRID_SIZE` equally spaced points of the logical range.
    condition : float
        Condition number of the least-squares problem.

    Notes
    -----
    The B-splines sum to one, so the design is an intercept and all B-splines
    but the last; the intercept is then added to every coefficient. The
    minimum knot distance keeps at least 18 grid points in every knot
    interval, which makes the design full rank and well conditioned.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.components import Spline
    >>> from insbench.components.nonlin import anchor, draw_knots, fit_anchor
    >>> knots = draw_knots("density", np.linspace(0.1, 0.9, 6))
    >>> coef, condition = fit_anchor("density", knots)
    >>> t = np.linspace(0.0, 10.0, 7)
    >>> error = Spline("density", 3, knots, coef)(t) - anchor("density", t)
    >>> bool(np.abs(error).max() < 1e-3), bool(condition < 100)
    (True, True)
    """
    low, high = TRANSFORM_RANGE[feature]
    grid = low + (high - low) * (np.arange(GRID_SIZE) / (GRID_SIZE - 1))
    basis = spline_basis(knots, _DEGREE, grid)
    size = basis.shape[1]
    work = np.empty((GRID_SIZE, size), dtype=np.float64, order="F")
    work[:, : size - 1] = basis[:, : size - 1]
    work[:, size - 1] = anchor(feature, grid)
    labels = [f"B-spline {index}" for index in range(size - 1)]
    coef, intercept, condition = solve_centred(work, labels, what=f"anchor fit of {feature!r}")
    return np.append(coef[:, 0], 0.0) + float(intercept[0]), condition


def step_thresholds(
    values: FloatArray, counts: IntArray, levels: tuple[float, float]
) -> tuple[float, float]:
    """Choose the two thresholds of a step function from the values on ``R``.

    Parameters
    ----------
    values : numpy.ndarray
        Distinct raw values of the feature on the reference sample, increasing.
    counts : numpy.ndarray
        Number of reference policies with each value.
    levels : tuple of 2 float
        Quantile levels ``q_1 <= q_2``.

    Returns
    -------
    tuple of 2 float
        Thresholds ``a < b``, both values of the feature that occur in ``R``.
        The step function is constant on ``x <= a``, ``a < x <= b`` and ``x >
        b``, and each of the three segments contains reference policies.

    Raises
    ------
    WorldError
        If the feature has fewer than three distinct values on ``R``.

    Notes
    -----
    ``a`` is the ``q_1`` quantile and ``b`` the ``q_2`` quantile (smallest
    value whose cumulative share reaches the level). Lumpy features need two
    corrections, made with integer arithmetic on the counts:

    * if both quantiles fall on the same value (an atom such as the 64 % of
      policies at bonus-malus 50), ``b`` becomes the ``q_2`` quantile of the
      policies above ``a``;
    * the thresholds are moved down as far as needed to leave at least one
      value above ``b`` and one value between ``a`` and ``b`` (inclusive).

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.components.nonlin import step_thresholds
    >>> values = np.array([50.0, 54.0, 57.0, 62.0, 100.0])
    >>> counts = np.array([64, 10, 10, 10, 6])
    >>> step_thresholds(values, counts, (0.3, 0.5))  # both quantiles are 50
    (50.0, 57.0)
    >>> step_thresholds(values, counts, (0.3, 0.7))
    (50.0, 54.0)
    """
    size = len(values)
    if size < 3:
        raise WorldError(
            f"a step function needs at least three distinct values on the reference sample, "
            f"got {size}"
        )
    cumulative = np.cumsum(counts)
    total = int(cumulative[-1])
    low, high = levels
    first = min(int(np.searchsorted(cumulative, low * total, side="left")), size - 3)
    second = int(np.searchsorted(cumulative, high * total, side="left"))
    if second <= first:
        below = int(cumulative[first])
        second = int(np.searchsorted(cumulative, below + high * (total - below), side="left"))
    second = min(max(second, first + 1), size - 2)
    return float(values[first]), float(values[second])


@dataclass(frozen=True, eq=False)
class SmoothShape:
    r"""One smooth shape of the ``nonlin`` component.

    Parameters
    ----------
    spline : Spline
        The shape :math:`f_j`: a cubic B-spline of :math:`t_j` on its logical
        range, with the world's knots and coefficients.
    mean, sd : float
        Mean and standard deviation of :math:`f_j` on the reference sample.
    centre, scale : float
        Mean and standard deviation, on the reference sample, of the saturated
        standardised shape :math:`\operatorname{sat}((f_j - \text{mean}) /
        \text{sd})`.
    weight : float
        :math:`\omega_j`, the weight of the saturated, standardised shape.
    condition : float
        Condition number of the anchor fit (diagnostic).
    """

    spline: Spline
    mean: float
    sd: float
    centre: float
    scale: float
    weight: float
    condition: float

    @property
    def feature(self) -> str:
        """The feature of the shape."""
        return self.spline.feature

    def saturated(self, view: FeatureView) -> FloatArray:
        """Evaluate the saturated standardised shape (before centring and scaling)."""
        return saturate((self.spline(view.t(self.feature)) - self.mean) / self.sd)

    def __call__(self, view: FeatureView) -> FloatArray:
        """Evaluate the weighted, saturated, standardised shape."""
        return (self.weight / self.scale) * (self.saturated(view) - self.centre)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready description (inverse: `from_dict`)."""
        return {
            "spline": self.spline.to_dict(),
            "mean": self.mean,
            "sd": self.sd,
            "centre": self.centre,
            "scale": self.scale,
            "weight": self.weight,
            "condition": self.condition,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SmoothShape":
        """Rebuild the shape from `to_dict` output."""
        return cls(
            spline=Spline.from_dict(data["spline"]),
            mean=float(data["mean"]),
            sd=float(data["sd"]),
            centre=float(data["centre"]),
            scale=float(data["scale"]),
            weight=float(data["weight"]),
            condition=float(data["condition"]),
        )


@dataclass(frozen=True, eq=False)
class StepShape:
    r"""One step function of the ``nonlin`` component.

    Parameters
    ----------
    feature : str
        One of `STEP_FEATURES`.
    thresholds : tuple of 2 float
        ``a < b`` on the raw scale of the feature (not transformed, so the
        comparison is exact for the integer features). The segments are ``x <=
        a``, ``a < x <= b`` and ``x > b``.
    levels : array-like
        Value of :math:`s_j` on each of the three segments.
    mean, sd : float
        Mean and standard deviation of :math:`s_j` on the reference sample.
    centre, scale : float
        Mean and standard deviation, on the reference sample, of the saturated
        standardised function.
    weight : float
        :math:`\omega'_j`, the weight of the saturated, standardised function.
    """

    feature: str
    thresholds: tuple[float, float]
    levels: FloatArray
    mean: float
    sd: float
    centre: float
    scale: float
    weight: float

    def __post_init__(self) -> None:
        if self.feature not in STEP_FEATURES:
            raise ValueError(f"{self.feature!r} has no step function")
        low, high = (float(value) for value in self.thresholds)
        levels = frozen(self.levels)
        if not low < high or levels.shape != (3,) or not np.isfinite(levels).all():
            raise ValueError(
                "a step function needs two increasing thresholds and three finite levels"
            )
        object.__setattr__(self, "thresholds", (low, high))
        object.__setattr__(self, "levels", levels)

    def segment(self, view: FeatureView) -> IndexArray:
        """Return the segment (0, 1 or 2) of every policy."""
        raw = view.raw(self.feature)
        low, high = self.thresholds
        return (raw > low).astype(np.intp) + (raw > high)

    def saturated_levels(self) -> FloatArray:
        """Return the saturated standardised value of each segment."""
        return saturate((self.levels - self.mean) / self.sd)

    def __call__(self, view: FeatureView) -> FloatArray:
        """Evaluate the weighted, saturated, standardised step function."""
        table = (self.weight / self.scale) * (self.saturated_levels() - self.centre)
        return np.asarray(table[self.segment(view)], dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready description (inverse: `from_dict`)."""
        return {
            "feature": self.feature,
            "thresholds": list(self.thresholds),
            "levels": self.levels.tolist(),
            "mean": self.mean,
            "sd": self.sd,
            "centre": self.centre,
            "scale": self.scale,
            "weight": self.weight,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StepShape":
        """Rebuild the function from `to_dict` output."""
        low, high = data["thresholds"]
        return cls(
            feature=data["feature"],
            thresholds=(float(low), float(high)),
            levels=frozen(data["levels"]),
            mean=float(data["mean"]),
            sd=float(data["sd"]),
            centre=float(data["centre"]),
            scale=float(data["scale"]),
            weight=float(data["weight"]),
        )


def _design_dict(coef: FloatArray) -> dict[str, float]:
    return dict(zip(DESIGN_COLUMNS, coef.tolist(), strict=True))


def _design_array(data: Mapping[str, Any]) -> FloatArray:
    return frozen([data[name] for name in DESIGN_COLUMNS])


@dataclass(frozen=True, eq=False)
class NonlinComponent:
    r"""The ``nonlin`` component of a world.

    Parameters
    ----------
    step_share : float
        :math:`q`, the variance share of the step part.
    smooth : tuple of SmoothShape
        The smooth shapes, in the order of `SMOOTH_FEATURES`.
    smooth_fit : array-like
        Least-squares fit of the weighted sum of the smooth shapes on the
        linear design: 39 coefficients on
        `insbench.portfolio.DESIGN_COLUMNS`.
    smooth_mean, smooth_sd : float
        Mean (zero up to rounding) and standard deviation of the residual on
        the reference sample; the standardised residual is
        :math:`g_\text{smooth}`.
    steps : tuple of StepShape
        The step functions, in the order of `STEP_FEATURES`; empty when
        ``step_share`` is zero.
    step_fit : array-like
        Fit of the weighted sum of the step functions on the linear design.
    step_on_smooth : float
        Its coefficient on :math:`g_\text{smooth}`.
    step_mean, step_sd : float
        Moments of the residual; the standardised residual is
        :math:`g_\text{step}`.
    mean, sd : float
        Moments of :math:`\sqrt{1-q}\, g_\text{smooth} + \sqrt{q}\,
        g_\text{step}` on the reference sample (0 and 1 up to rounding).
    condition : float
        Condition number of the linear design on the reference sample
        (diagnostic).

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.config import resolve_knobs
    >>> from insbench.portfolio import linear_design
    >>> from insbench.world import build_world
    >>> world = build_world(resolve_knobs(1), dgp_seed=7, n_ref=5_000)
    >>> X, _ = world.reference_sample()
    >>> z = world.components(X)["nonlin"]
    >>> bool(abs(z.mean()) < 1e-12), bool(abs(z.std() - 1.0) < 1e-12)
    (True, True)
    >>> bool(np.abs(linear_design(X)[0].T.dot(z) / len(z)).max() < 1e-9)  # orthogonal
    True
    >>> [shape.feature for shape in world.nonlin.smooth]
    ['driver_age', 'vehicle_age', 'bonus_malus', 'density']
    """

    step_share: float
    smooth: tuple[SmoothShape, ...]
    smooth_fit: FloatArray
    smooth_mean: float
    smooth_sd: float
    steps: tuple[StepShape, ...]
    step_fit: FloatArray
    step_on_smooth: float
    step_mean: float
    step_sd: float
    mean: float
    sd: float
    condition: float

    def __post_init__(self) -> None:
        put = object.__setattr__
        for name in ("smooth_fit", "step_fit"):
            values = frozen(getattr(self, name))
            if values.shape != (len(DESIGN_COLUMNS),) or not np.isfinite(values).all():
                raise ValueError(f"nonlin: {name} must hold one finite number per design column")
            put(self, name, values)
        put(self, "smooth", tuple(self.smooth))
        put(self, "steps", tuple(self.steps))
        if tuple(shape.feature for shape in self.smooth) != SMOOTH_FEATURES:
            raise ValueError(f"nonlin: smooth shapes must be those of {SMOOTH_FEATURES}")
        if not 0.0 <= self.step_share <= 1.0:
            raise ValueError("nonlin: step_share must be in [0, 1]")
        step_features = tuple(step.feature for step in self.steps)
        if step_features != (STEP_FEATURES if self.step_share > 0.0 else ()):
            raise ValueError("nonlin: step functions must be present exactly when step_share > 0")
        scales = (self.smooth_sd, self.step_sd, self.sd)
        if not all(math.isfinite(value) and value > 0.0 for value in scales):
            raise ValueError("nonlin: standard deviations must be positive")

    def smooth_part(self, view: FeatureView) -> FloatArray:
        r"""Evaluate :math:`g_\text{smooth}` for the policies of `view`."""
        total = np.zeros(view.n, dtype=np.float64)
        for shape in self.smooth:
            total += shape(view)
        return (total - design_dot(view, self.smooth_fit) - self.smooth_mean) / self.smooth_sd

    def step_part(self, view: FeatureView, smooth: FloatArray) -> FloatArray:
        r"""Evaluate :math:`g_\text{step}` given :math:`g_\text{smooth}`."""
        total = np.zeros(view.n, dtype=np.float64)
        for step in self.steps:
            total += step(view)
        total -= design_dot(view, self.step_fit)
        total -= self.step_on_smooth * smooth
        return (total - self.step_mean) / self.step_sd

    def __call__(self, view: FeatureView) -> FloatArray:
        r"""Evaluate :math:`z_\text{nonlin}` for the policies of `view`."""
        smooth = self.smooth_part(view)
        if not self.steps:
            return (smooth - self.mean) / self.sd
        q = self.step_share
        mixed = math.sqrt(1.0 - q) * smooth + math.sqrt(q) * self.step_part(view, smooth)
        return (mixed - self.mean) / self.sd

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready description (inverse: `from_dict`).

        Returns
        -------
        dict
            ``step_share``; ``smooth`` with the ``shapes`` (knots, spline
            coefficients, moments, weights), the ``fit`` on the linear design
            (one coefficient per design column) and the ``mean`` and ``sd`` of
            the residual; ``steps`` likewise, plus ``on_smooth``, or ``None``
            without step functions; ``mean``, ``sd`` and ``condition``.
        """
        steps = None
        if self.steps:
            steps = {
                "shapes": [step.to_dict() for step in self.steps],
                "fit": _design_dict(self.step_fit),
                "on_smooth": self.step_on_smooth,
                "mean": self.step_mean,
                "sd": self.step_sd,
            }
        return {
            "step_share": self.step_share,
            "smooth": {
                "shapes": [shape.to_dict() for shape in self.smooth],
                "fit": _design_dict(self.smooth_fit),
                "mean": self.smooth_mean,
                "sd": self.smooth_sd,
            },
            "steps": steps,
            "mean": self.mean,
            "sd": self.sd,
            "condition": self.condition,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NonlinComponent":
        """Rebuild the component from `to_dict` output."""
        smooth = data["smooth"]
        steps = data["steps"]
        zeros = frozen(np.zeros(len(DESIGN_COLUMNS)))
        return cls(
            step_share=float(data["step_share"]),
            smooth=tuple(SmoothShape.from_dict(shape) for shape in smooth["shapes"]),
            smooth_fit=_design_array(smooth["fit"]),
            smooth_mean=float(smooth["mean"]),
            smooth_sd=float(smooth["sd"]),
            steps=() if steps is None else tuple(StepShape.from_dict(s) for s in steps["shapes"]),
            step_fit=zeros if steps is None else _design_array(steps["fit"]),
            step_on_smooth=0.0 if steps is None else float(steps["on_smooth"]),
            step_mean=0.0 if steps is None else float(steps["mean"]),
            step_sd=1.0 if steps is None else float(steps["sd"]),
            mean=float(data["mean"]),
            sd=float(data["sd"]),
            condition=float(data["condition"]),
        )


def _draw_smooth(dgp_seed: int, reference: Reference, feature: str) -> SmoothShape:
    stream = world_stream(dgp_seed, "nonlin", feature)
    knots = draw_knots(feature, stream.random(N_KNOTS))
    anchor_coef, condition = fit_anchor(feature, knots)
    noise = stream.standard_normal(len(anchor_coef))
    coef = anchor_coef + NOISE_SCALE * moments(anchor_coef)[1] * noise
    weight = float(stream.uniform(*WEIGHT_RANGE))
    spline = Spline(feature, _DEGREE, knots, coef)
    mean, sd = spread(
        spline(reference.view.t(feature)),
        scale=float(np.abs(coef).max()),
        what=f"the smooth shape of {feature!r}",
    )
    draft = SmoothShape(
        spline=spline, mean=mean, sd=sd, centre=0.0, scale=1.0, weight=weight, condition=condition
    )
    centre, scale = spread(
        draft.saturated(reference.view),
        scale=1.0,
        what=f"the saturated smooth shape of {feature!r}",
    )
    return replace(draft, centre=centre, scale=scale)


def _draw_step(dgp_seed: int, reference: Reference, feature: str) -> StepShape:
    stream = world_stream(dgp_seed, "nonlin", f"steps_{feature}")
    low, high = STEP_QUANTILES
    first, second = np.sort(low + (high - low) * stream.random(2)).tolist()
    levels = frozen(stream.standard_normal(3))
    weight = float(stream.uniform(*WEIGHT_RANGE))
    values, counts = reference.distinct(feature)
    draft = StepShape(
        feature=feature,
        thresholds=step_thresholds(values, counts, (first, second)),
        levels=levels,
        mean=0.0,
        sd=1.0,
        centre=0.0,
        scale=1.0,
        weight=weight,
    )
    segment = draft.segment(reference.view)
    mean, sd = spread(
        levels[segment],
        scale=float(np.abs(levels).max()),
        what=f"the step function of {feature!r}",
    )
    draft = replace(draft, mean=mean, sd=sd)
    centre, scale = spread(
        draft.saturated_levels()[segment],
        scale=1.0,
        what=f"the saturated step function of {feature!r}",
    )
    return replace(draft, centre=centre, scale=scale)


def build_nonlin(dgp_seed: int, reference: Reference, step_share: float) -> NonlinComponent:
    """Draw the ``nonlin`` component of a world and orthogonalise it on the reference sample.

    Parameters
    ----------
    dgp_seed : int
        World seed; the streams ``nonlin/<feature>`` are used, and
        ``nonlin/steps_<feature>`` only if `step_share` is positive.
    reference : Reference
        The reference sample.
    step_share : float
        The knob ``step_share`` in ``[0, 1]``.

    Returns
    -------
    NonlinComponent
        ``z_nonlin`` has mean 0 and standard deviation 1 on the reference
        sample and is orthogonal there to every column of the linear design.

    Raises
    ------
    WorldError
        If a shape is (almost) constant, the shapes are (almost) linear, or the
        linear design is ill-conditioned on the reference sample.
    """
    view = reference.view
    smooth = tuple(_draw_smooth(dgp_seed, reference, name) for name in SMOOTH_FEATURES)
    steps: tuple[StepShape, ...] = ()
    if step_share > 0.0:
        steps = tuple(_draw_step(dgp_seed, reference, name) for name in STEP_FEATURES)

    n_targets = 2 if steps else 1
    width = len(DESIGN_COLUMNS) - 1
    work = np.empty((reference.n, width + n_targets), dtype=np.float64, order="F")
    labels = linear_columns(reference, work)
    smooth_sum = np.zeros(reference.n, dtype=np.float64)
    for shape in smooth:
        smooth_sum += shape(view)
    work[:, width] = smooth_sum
    step_sum = np.zeros(reference.n, dtype=np.float64)
    if steps:
        for step in steps:
            step_sum += step(view)
        work[:, width + 1] = step_sum
    coef, intercept, condition = solve_centred(work, labels, what="nonlin")
    del work

    zeros = frozen(np.zeros(len(DESIGN_COLUMNS)))
    component = NonlinComponent(
        step_share=float(step_share),
        smooth=smooth,
        smooth_fit=design_coefficients(reference, labels, coef[:, 0], float(intercept[0])),
        smooth_mean=0.0,
        smooth_sd=1.0,
        steps=steps,
        step_fit=design_coefficients(reference, labels, coef[:, 1], float(intercept[1]))
        if steps
        else zeros,
        step_on_smooth=0.0,
        step_mean=0.0,
        step_sd=1.0,
        mean=0.0,
        sd=1.0,
        condition=condition,
    )
    # Every constant is measured on the values the evaluation code itself produces.
    mean, sd = residual_scale(
        component.smooth_part(view),
        moments(smooth_sum)[1],
        what="the smooth part of the nonlin component",
    )
    component = replace(component, smooth_mean=mean, smooth_sd=sd)
    if steps:
        g_smooth = component.smooth_part(view)
        residual = component.step_part(view, g_smooth)
        on_smooth = float(np.mean(residual * g_smooth)) / float(np.mean(g_smooth * g_smooth))
        component = replace(component, step_on_smooth=on_smooth)
        mean, sd = residual_scale(
            component.step_part(view, g_smooth),
            moments(step_sum)[1],
            what="the step part of the nonlin component",
        )
        component = replace(component, step_mean=mean, step_sd=sd)
    mean, sd = spread(component(view), scale=1.0, what="the nonlin component")
    return replace(component, mean=mean, sd=sd)
