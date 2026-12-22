r"""Component ``nonlin``: monotone and U-shaped functions of single features, additive.

**Smooth part.** For ``driver_age``, ``vehicle_age``, ``bonus_malus`` and
``density`` a cubic B-spline :math:`f_j` of :math:`t_j` on the fixed logical
range of :math:`t_j` (arguments are clamped to it), with six interior knots that
are random per world. Its coefficients are the least-squares fit of an anchor
shape on a fine grid plus normal noise, put into the shape of the feature
(`SHAPES`): sorted for the increasing and decreasing features, a valley with a
convex right part for ``driver_age``. **Step part** (only if ``step_share``
:math:`q > 0`). For ``vehicle_age`` and ``bonus_malus`` a function :math:`s_j`
that is constant on three segments of the feature, with levels sorted in the
direction of the feature.

**Shape constraints.** A B-spline with a monotone coefficient sequence is
monotone (the variation-diminishing property: the derivative of a cubic
B-spline is a quadratic B-spline whose coefficients are the slopes of the
coefficient sequence against the Greville abscissae, see `greville`, and a
B-spline changes sign at most as often as its coefficients). The valley has
non-positive slopes up to its minimum and non-decreasing slopes after it, so
its derivative changes sign at most once, also after a linear function with a
non-positive slope is added to it, as the ``lin`` component does for
``driver_age``. `constrain` gives the rule.

**Standardisation and saturation** (D-027). The anchors have arbitrary units
and the features are skewed (64 % of the policies sit at bonus-malus 50), so a
raw sum would let the units decide the mix and a handful of policies carry
most of the signal. Every summand is therefore standardised on the reference
sample, saturated, and standardised again before it is weighted. The
saturation :math:`\operatorname{sat}(v) = 3 \tanh(v / 3)` acts on the
coefficients of the standardised function: for a step function they are its
three levels, for a spline its B-spline coefficients,

.. math::

    \tilde f_j = \operatorname{std} \sum_i \operatorname{sat}\Big(
        \frac{c_{ji} - \operatorname{mean}_R f_j}{\operatorname{sd}_R f_j}\Big) B_{ji},
    \qquad
    \tilde s_j = \operatorname{std} \operatorname{sat}(\operatorname{std} s_j)

where :math:`\operatorname{std}` subtracts the mean and divides by the
standard deviation on the reference sample. Since the B-splines are
non-negative and sum to one, the saturated function is bounded by 3
(`insbench.components._numerics.SATURATION`) like a saturated value, and since
:math:`\operatorname{sat}` is increasing, sorted coefficients stay sorted. It
is concave above zero, so the valley's right part loses its convexity; the
convex rebuild of `constrain` is applied to the saturated coefficients again.
(Saturating the values, :math:`\operatorname{sat}(\operatorname{std} f_j)`,
would keep the monotone shapes but not the valley: at the old-age end it
flattens the rise, and a linear term with a negative slope can then make the
risk fall again after it has risen.)

**Combination.** No residualisation (spec §5.3):

.. math::

    g_\text{smooth} = \operatorname{std} \sum_j \omega_j \tilde f_j,
    \qquad
    g_\text{step} = \operatorname{std} \sum_j \omega'_j \tilde s_j,
    \qquad
    z_\text{nonlin} = \operatorname{std}\big(\sqrt{1 - q}\, g_\text{smooth}
                                              + \sqrt{q}\, g_\text{step}\big)

:math:`z_\text{nonlin}` is additive, has mean 0 and standard deviation 1 on
the reference sample and is correlated with the linear design: a monotone
shape has a large linear part. Every factor in front of a summand is
non-negative, so each feature keeps its shape in :math:`z_\text{nonlin}`. The
linear effect of a feature in ``lin`` has the same direction
(`insbench.portfolio.LINEAR_SIGN`; negative for ``driver_age``), so the main
effect of every numeric feature has a guaranteed direction on its whole logical
range, at every knob setting: that of `SHAPES` for the four features here and
that of the linear sign for ``licence_years`` and ``vehicle_power``. The main
effect is the part of the truth from ``lin`` and ``nonlin``
(`insbench.world.World.main_effect`). For a feature in no interaction term it
is the whole effect of the feature, since ``inter`` depends only on the
features of its terms: the true frequency moves in the guaranteed direction
whenever only that feature changes. For a feature in a term the interaction
adds a part that depends on its partners, and the direction is that of the
additive part only.

Step thresholds
---------------
The thresholds are values of the feature that occur in the reference sample,
on the raw scale, where the integer features are exact: a policy is in the
first segment if :math:`x \le a`, in the second if :math:`a < x \le b`, in the
third otherwise. `step_thresholds` takes them at two random quantile levels
and corrects for atoms so that every segment contains reference policies.

Severity
--------
The same code builds the ``nonlin`` component of the true severity (spec
§10.3) with the severity shapes (`TARGET_SHAPES`): those of the frequency
except ``density``, which is ``"decreasing"`` with the anchor
:math:`+e^{-t/3}`, the frequency anchor negated. Knots, noise, weights, step
features, saturation and combination are as for the frequency; the main effect
of ``density`` on the log severity is non-increasing, which agrees with its
linear sign in the severity's ``lin`` component
(`insbench.components.lin.LINEAR_SIGNS`). A component, shape and step function
knows its target and checks on construction that its coefficients and levels
have the shapes of that target.

Streams (world): ``nonlin/<feature>`` gives, in this order, six uniforms (the
knots), ten standard normals (the coefficient noise) and one uniform (the
weight); ``nonlin/steps_<feature>`` gives two uniforms (the quantile levels of
the thresholds), three standard normals (the levels) and one uniform (the
weight). The step streams are used only if ``step_share`` is positive. The
severity uses ``sev_nonlin/<feature>`` and ``sev_nonlin/steps_<feature>``
with the same draws.

The concept-drift world (spec §12.8) builds its ``nonlin`` with the target
``"drift"``: the frequency's anchors and shapes, drawn from
``drift_nonlin/<feature>`` and ``drift_nonlin/steps_<feature>``.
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
    spline_basis,
)
from insbench.components._numerics import (
    SATURATION,
    FloatArray,
    IndexArray,
    IntArray,
    WorldError,
    check_target,
    frozen,
    moments,
    saturate,
    solve_centred,
    spread,
    stream_root,
)
from insbench.portfolio import TRANSFORM_RANGE
from insbench.rng import world_stream

__all__ = [
    "GRID_SIZE",
    "KNOT_MARGIN",
    "MIN_KNOT_GAP",
    "NOISE_SCALE",
    "N_KNOTS",
    "SEVERITY_SHAPES",
    "SHAPES",
    "SMOOTH_FEATURES",
    "SMOOTH_WEIGHT_RANGE",
    "STEP_FEATURES",
    "STEP_QUANTILES",
    "TARGET_SHAPES",
    "WEIGHT_RANGE",
    "NonlinComponent",
    "SmoothShape",
    "StepShape",
    "anchor",
    "build_nonlin",
    "constrain",
    "draw_knots",
    "fit_anchor",
    "greville",
    "step_thresholds",
    "valley_minimum",
]

SMOOTH_FEATURES: Final[tuple[str, ...]] = ("driver_age", "vehicle_age", "bonus_malus", "density")
"""Features with a smooth shape."""

STEP_FEATURES: Final[tuple[str, ...]] = ("vehicle_age", "bonus_malus")
"""Features with a step function (integer valued and monotone)."""

SHAPES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "driver_age": "valley",
        "vehicle_age": "decreasing",
        "bonus_malus": "increasing",
        "density": "increasing",
    }
)
"""Shape of each feature of ``nonlin``: ``"increasing"``, ``"decreasing"`` or ``"valley"``.

The valley is non-increasing up to its minimum and convex after it. The
directions agree with the signs of the linear effects
(`insbench.portfolio.LINEAR_SIGN`). These are the shapes of the frequency; see
`TARGET_SHAPES`.
"""

SEVERITY_SHAPES: Final[Mapping[str, str]] = MappingProxyType({**SHAPES, "density": "decreasing"})
"""Shape of each feature of the severity's ``nonlin`` (spec §10.3).

Those of `SHAPES` except ``density``, which lowers the severity; they agree
with `insbench.components.lin.SEVERITY_LINEAR_SIGN`.
"""

TARGET_SHAPES: Final[Mapping[str, Mapping[str, str]]] = MappingProxyType(
    {"frequency": SHAPES, "severity": SEVERITY_SHAPES, "drift": SHAPES}
)
"""Shapes of the features of ``nonlin`` for each component target.

The targets of the truth, and the drift world (spec §12.8), which has the
frequency's shapes.
"""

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
"""Range of the weights of the step functions and of most smooth shapes (uniform)."""

SMOOTH_WEIGHT_RANGE: Final[Mapping[str, tuple[float, float]]] = MappingProxyType(
    {
        "driver_age": (2.0, 3.0),
        "vehicle_age": WEIGHT_RANGE,
        "bonus_malus": WEIGHT_RANGE,
        "density": WEIGHT_RANGE,
    }
)
"""Range of the weight of each smooth shape (uniform); driver age is the main non-linear factor."""

STEP_QUANTILES: Final[tuple[float, float]] = (0.2, 0.8)
"""Range of the quantile levels of the two thresholds of a step function."""

_LN2: Final[float] = 0.6931471805599453
_DEGREE: Final[int] = 3


def _anchor_driver_age(t: FloatArray) -> FloatArray:
    late = np.maximum(0.0, (t - 30.0) / 60.0)
    return np.asarray(np.exp(-(t - 18.0) / 8.0) + late * late, dtype=np.float64)


def _anchor_vehicle_age(t: FloatArray) -> FloatArray:
    return np.asarray(-(1.0 - np.exp(-t / 2.5)), dtype=np.float64)


def _anchor_bonus_malus(t: FloatArray) -> FloatArray:
    # t = log(BM / 100), so log(BM / 50) = t + log 2.
    return np.asarray((t + _LN2) * (t + _LN2), dtype=np.float64)


def _anchor_density(t: FloatArray) -> FloatArray:
    return np.asarray(-np.exp(-t / 3.0), dtype=np.float64)


def _anchor_density_severity(t: FloatArray) -> FloatArray:
    return np.asarray(np.exp(-t / 3.0), dtype=np.float64)


_FREQUENCY_ANCHORS: Final[Mapping[str, Callable[[FloatArray], FloatArray]]] = MappingProxyType(
    {
        "driver_age": _anchor_driver_age,
        "vehicle_age": _anchor_vehicle_age,
        "bonus_malus": _anchor_bonus_malus,
        "density": _anchor_density,
    }
)

_ANCHORS: Final[Mapping[str, Mapping[str, Callable[[FloatArray], FloatArray]]]] = MappingProxyType(
    {
        "frequency": _FREQUENCY_ANCHORS,
        "severity": MappingProxyType({**_FREQUENCY_ANCHORS, "density": _anchor_density_severity}),
        "drift": _FREQUENCY_ANCHORS,
    }
)


def anchor(feature: str, t: FloatArray, *, target: str = "frequency") -> FloatArray:
    r"""Evaluate the anchor shape of a smooth feature (spec §5.3, §10.3).

    Parameters
    ----------
    feature : str
        One of `SMOOTH_FEATURES`.
    t : numpy.ndarray
        Values of the transform :math:`t_j`.
    target : str, default "frequency"
        ``"frequency"``, ``"severity"`` or ``"drift"`` (the frequency's
        directions).

    Returns
    -------
    numpy.ndarray
        ``driver_age`` (:math:`t = A`):
        :math:`e^{-(A - 18)/8} + \max(0, (A - 30)/60)^2`, a valley with
        its minimum at 41.7 and equal values (1.0) at 18 and 90;
        ``vehicle_age`` (:math:`t = V`): :math:`-(1 - e^{-V/2.5})`;
        ``bonus_malus`` (:math:`t = \log(\text{BM}/100)`):
        :math:`\log(\text{BM}/50)^2 = (t + \log 2)^2`;
        ``density`` (:math:`t = \log D`): :math:`-e^{-t/3}` for the frequency
        and :math:`+e^{-t/3}` for the severity. The other anchors are the same
        for both targets.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.components.nonlin import anchor
    >>> anchor("driver_age", np.array([18.0, 42.0, 90.0])).round(4)
    array([1.    , 0.0898, 1.0001])
    >>> anchor("density", np.array([0.0, 3.0]), target="severity").round(4)
    array([1.    , 0.3679])
    """
    anchors = _ANCHORS[check_target(target, drift=True)]
    if feature not in anchors:
        raise ValueError(f"{feature!r} has no smooth shape; expected one of {SMOOTH_FEATURES}")
    return anchors[feature](np.asarray(t, dtype=np.float64))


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


def fit_anchor(
    feature: str, knots: FloatArray, *, target: str = "frequency"
) -> tuple[FloatArray, float]:
    """Fit the anchor shape of a feature by least squares on a fine grid.

    Parameters
    ----------
    feature : str
        One of `SMOOTH_FEATURES`.
    knots : numpy.ndarray
        Full knot vector from `draw_knots`.
    target : str, default "frequency"
        ``"frequency"``, ``"severity"`` or ``"drift"``: which `anchor` is
        fitted.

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
    work[:, size - 1] = anchor(feature, grid, target=target)
    labels = [f"B-spline {index}" for index in range(size - 1)]
    coef, intercept, condition = solve_centred(work, labels, what=f"anchor fit of {feature!r}")
    return np.append(coef[:, 0], 0.0) + float(intercept[0]), condition


def greville(knots: FloatArray, degree: int = _DEGREE) -> FloatArray:
    """Return the Greville abscissae of a knot vector.

    Parameters
    ----------
    knots : numpy.ndarray
        Full knot vector, as for `insbench.components.Spline`.
    degree : int, default 3
        Degree of the B-splines.

    Returns
    -------
    numpy.ndarray
        One abscissa per B-spline: the mean of the knots ``i + 1`` to ``i +
        degree``. A B-spline with these values as coefficients is the identity
        ``t``, and the derivative of a B-spline of degree ``k`` is the
        B-spline of degree ``k - 1`` whose coefficients are the slopes ``(c_i -
        c_{i-1}) / (g_i - g_{i-1})`` of its coefficient sequence.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.components.nonlin import greville
    >>> greville(np.array([0.0, 0.0, 0.0, 0.0, 3.0, 6.0, 6.0, 6.0, 6.0])).tolist()
    [0.0, 1.0, 3.0, 5.0, 6.0]
    """
    knots = np.asarray(knots, dtype=np.float64)
    size = len(knots) - degree - 1
    window = np.lib.stride_tricks.sliding_window_view(knots[1 : size + degree], degree)
    return np.asarray(window.mean(axis=1), dtype=np.float64)


def valley_minimum(anchor_coef: FloatArray) -> int:
    """Return the position of a valley's minimum: the first index of the smallest anchor value."""
    return int(np.argmin(np.asarray(anchor_coef, dtype=np.float64)))


def _convex_rise(start: float, values: FloatArray, abscissae: FloatArray) -> FloatArray:
    """Rebuild the right part of a valley as a convex, non-decreasing sequence.

    `values` and `abscissae` run from the minimum (inclusive) to the end;
    `start` is the valley's floor, which replaces ``values[0]``. The
    increments of that path (absolute) become slopes against the abscissae,
    sorted ascending and laid out again from `start`; the rebuilt part is
    scaled so that it ends at the last of `values`, or stays flat at `start`
    if that is lower. Scaling to the net rise, not to the sum of the absolute
    increments, keeps the coefficient noise from inflating the rise; the net
    rise never exceeds that sum, so a positive rise always has a slope to
    scale.
    """
    gaps = np.diff(abscissae)
    path = np.concatenate(([start], np.asarray(values, dtype=np.float64)[1:]))
    increments = np.abs(np.diff(path))
    slopes = np.sort(increments / gaps)
    rebuilt = slopes * gaps
    total, laid_out = max(float(values[-1]) - start, 0.0), float(rebuilt.sum())
    if laid_out > 0.0:
        rebuilt *= total / laid_out
    return np.asarray(start + np.cumsum(rebuilt), dtype=np.float64)


def constrain(
    feature: str, coef: FloatArray, knots: FloatArray, minimum: int, *, target: str = "frequency"
) -> FloatArray:
    """Put B-spline coefficients into the shape of a feature (spec §5.3).

    Parameters
    ----------
    feature : str
        One of `SMOOTH_FEATURES`; its shape is ``TARGET_SHAPES[target][feature]``.
    coef : numpy.ndarray
        The coefficients (anchor fit plus noise).
    knots : numpy.ndarray
        Full knot vector of the spline.
    minimum : int
        For the valley, the position of its minimum (`valley_minimum` of the
        anchor coefficients); ignored otherwise.
    target : str, default "frequency"
        ``"frequency"``, ``"severity"`` or ``"drift"`` (the frequency's
        directions).

    Returns
    -------
    numpy.ndarray
        ``"increasing"``: `coef` sorted ascending; ``"decreasing"``: sorted
        descending. ``"valley"``: ``coef[: minimum + 1]`` sorted descending,
        and after the minimum a convex rise: the increments ``|c_i - c_{i-1}|``,
        ``i > minimum``, turned into slopes against the Greville abscissae
        (`greville`), sorted ascending and laid out again from the minimum,
        scaled so that the valley ends at ``coef[-1]`` (flat if that is below
        the minimum).

    Notes
    -----
    The slopes of the result against the Greville abscissae are the
    coefficients of the spline's derivative. For a valley they are
    non-positive up to the minimum and non-decreasing after it: the
    derivative changes sign at most once, from negative to positive, also when
    a linear function with a non-positive slope is added.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.components.nonlin import constrain
    >>> knots = np.array([0.0] * 4 + [1.0, 2.0, 3.0] + [4.0] * 4)
    >>> constrain("bonus_malus", np.array([3.0, 1.0, 2.0, 0.0, 5.0, 4.0, 6.0]), knots, 0)
    array([0., 1., 2., 3., 4., 5., 6.])
    >>> valley = constrain("driver_age", np.array([2.0, 3.0, 0.5, 0.0, 2.0, 2.5, 4.5]), knots, 3)
    >>> valley.round(3).tolist()  # convex after the minimum, ends at coef[-1] = 4.5
    [3.0, 2.0, 0.5, 0.0, 0.827, 2.296, 4.5]
    >>> constrain("density", np.array([1.0, 3.0, 2.0]), knots, 0, target="severity").tolist()
    [3.0, 2.0, 1.0]
    """
    shape = TARGET_SHAPES[check_target(target, drift=True)][feature]
    values = np.asarray(coef, dtype=np.float64)
    if shape == "increasing":
        return np.sort(values)
    if shape == "decreasing":
        return np.asarray(np.sort(values)[::-1], dtype=np.float64)
    if not 0 <= minimum < len(values):
        raise ValueError(f"the minimum of a valley must be a position in coef, got {minimum}")
    out = np.empty_like(values)
    out[: minimum + 1] = np.sort(values[: minimum + 1])[::-1]
    if minimum + 1 < len(values):
        abscissae = greville(knots)
        out[minimum + 1 :] = _convex_rise(
            float(out[minimum]), values[minimum:], abscissae[minimum:]
        )
    return out


def _has_shape(values: FloatArray, shape: str) -> bool:
    """Whether a sequence is non-decreasing, non-increasing or a valley (``shape``).

    A valley is non-increasing up to some position and non-decreasing after it.
    The comparisons are exact: `constrain` produces sorted coefficients and a
    cumulative sum of non-negative increments, and saturation and clipping keep
    the order.
    """
    steps = np.diff(values)
    if shape == "increasing":
        return bool((steps >= 0.0).all())
    if shape == "decreasing":
        return bool((steps <= 0.0).all())
    rising = np.flatnonzero(steps > 0.0)
    return bool(rising.size == 0 or (steps[int(rising[0]) :] >= 0.0).all())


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
        range, with the world's knots and the coefficients of `constrain`.
    mean, sd : float
        Mean and standard deviation of :math:`f_j` on the reference sample.
    saturated : Spline
        The saturated standardised shape: the same knots, coefficients
        :math:`\operatorname{sat}((c_i - \text{mean}) / \text{sd})` (for the
        valley rebuilt convex after the minimum once more), all inside
        :math:`(-3, 3)`.
    centre, scale : float
        Mean and standard deviation of `saturated` on the reference sample.
    weight : float
        :math:`\omega_j`, the weight of the standardised `saturated` shape.
    condition : float
        Condition number of the anchor fit (diagnostic).
    target : str, default "frequency"
        ``"frequency"``, ``"severity"`` or ``"drift"``. The coefficients of
        `spline` and of `saturated` must have the shape ``TARGET_SHAPES[target][feature]``.
    """

    spline: Spline
    mean: float
    sd: float
    saturated: Spline
    centre: float
    scale: float
    weight: float
    condition: float
    target: str = "frequency"

    def __post_init__(self) -> None:
        object.__setattr__(self, "target", check_target(self.target, drift=True))
        if self.spline.feature not in SMOOTH_FEATURES:
            raise ValueError(f"{self.spline.feature!r} has no smooth shape")
        same_basis = (
            self.saturated.feature == self.spline.feature
            and self.saturated.degree == self.spline.degree
            and np.array_equal(self.saturated.knots, self.spline.knots)
        )
        if not same_basis:
            raise ValueError("a smooth shape and its saturated version need the same knots")
        if not float(np.abs(self.saturated.coef).max()) <= SATURATION:
            raise ValueError(f"saturated coefficients must lie within +-{SATURATION:g}")
        shape = TARGET_SHAPES[self.target][self.feature]
        if not (_has_shape(self.spline.coef, shape) and _has_shape(self.saturated.coef, shape)):
            raise ValueError(
                f"the coefficients of the smooth shape of {self.feature!r} must be {shape} "
                f"for the {self.target}"
            )
        values = (self.mean, self.sd, self.centre, self.scale, self.weight)
        if not (all(math.isfinite(value) for value in values) and self.sd > 0 < self.scale):
            raise ValueError("the moments of a smooth shape must be finite with a positive sd")

    @property
    def feature(self) -> str:
        """The feature of the shape."""
        return self.spline.feature

    def value(self, t: FloatArray) -> FloatArray:
        """Evaluate the weighted, saturated, standardised shape at values of ``t_j``."""
        return (self.weight / self.scale) * (self.saturated(t) - self.centre)

    def __call__(self, view: FeatureView) -> FloatArray:
        """Evaluate the weighted, saturated, standardised shape for the policies of `view`."""
        return self.value(view.t(self.feature))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready description (inverse: `from_dict`)."""
        return {
            "spline": self.spline.to_dict(),
            "mean": self.mean,
            "sd": self.sd,
            "saturated": self.saturated.to_dict(),
            "centre": self.centre,
            "scale": self.scale,
            "weight": self.weight,
            "condition": self.condition,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, target: str = "frequency") -> "SmoothShape":
        """Rebuild the shape from `to_dict` output; `target` is that of its component."""
        return cls(
            spline=Spline.from_dict(data["spline"]),
            mean=float(data["mean"]),
            sd=float(data["sd"]),
            saturated=Spline.from_dict(data["saturated"]),
            centre=float(data["centre"]),
            scale=float(data["scale"]),
            weight=float(data["weight"]),
            condition=float(data["condition"]),
            target=target,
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
        Value of :math:`s_j` on each of the three segments, sorted in the
        direction of the feature (``TARGET_SHAPES[target]``).
    mean, sd : float
        Mean and standard deviation of :math:`s_j` on the reference sample.
    centre, scale : float
        Mean and standard deviation, on the reference sample, of the saturated
        standardised function.
    weight : float
        :math:`\omega'_j`, the weight of the saturated, standardised function.
    target : str, default "frequency"
        ``"frequency"``, ``"severity"`` or ``"drift"``; the step features
        have the same direction for all three.
    """

    feature: str
    thresholds: tuple[float, float]
    levels: FloatArray
    mean: float
    sd: float
    centre: float
    scale: float
    weight: float
    target: str = "frequency"

    def __post_init__(self) -> None:
        object.__setattr__(self, "target", check_target(self.target, drift=True))
        if self.feature not in STEP_FEATURES:
            raise ValueError(f"{self.feature!r} has no step function")
        low, high = (float(value) for value in self.thresholds)
        levels = frozen(self.levels)
        if not low < high or levels.shape != (3,) or not np.isfinite(levels).all():
            raise ValueError(
                "a step function needs two increasing thresholds and three finite levels"
            )
        shape = TARGET_SHAPES[self.target][self.feature]
        if not _has_shape(levels, shape):
            raise ValueError(
                f"the levels of the step function of {self.feature!r} must be sorted ({shape})"
            )
        object.__setattr__(self, "thresholds", (low, high))
        object.__setattr__(self, "levels", levels)

    def segment_of(self, raw: FloatArray) -> IndexArray:
        """Return the segment (0, 1 or 2) of every raw value of the feature."""
        low, high = self.thresholds
        return (raw > low).astype(np.intp) + (raw > high)

    def segment(self, view: FeatureView) -> IndexArray:
        """Return the segment (0, 1 or 2) of every policy."""
        return self.segment_of(view.raw(self.feature))

    def saturated_levels(self) -> FloatArray:
        """Return the saturated standardised value of each segment."""
        return saturate((self.levels - self.mean) / self.sd)

    def value(self, raw: FloatArray) -> FloatArray:
        """Evaluate the weighted, saturated, standardised step function at raw values."""
        table = (self.weight / self.scale) * (self.saturated_levels() - self.centre)
        return np.asarray(table[self.segment_of(raw)], dtype=np.float64)

    def __call__(self, view: FeatureView) -> FloatArray:
        """Evaluate the weighted, saturated, standardised step function for `view`."""
        return self.value(view.raw(self.feature))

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
    def from_dict(cls, data: Mapping[str, Any], *, target: str = "frequency") -> "StepShape":
        """Rebuild the function from `to_dict` output; `target` is that of its component."""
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
            target=target,
        )


@dataclass(frozen=True, eq=False)
class NonlinComponent:
    r"""The ``nonlin`` component of a world.

    Parameters
    ----------
    step_share : float
        :math:`q`, the nominal weight of the step part.
    smooth : tuple of SmoothShape
        The smooth shapes, in the order of `SMOOTH_FEATURES`.
    smooth_mean, smooth_sd : float
        Mean and standard deviation of the weighted sum of the smooth shapes
        on the reference sample; the standardised sum is
        :math:`g_\text{smooth}`.
    steps : tuple of StepShape
        The step functions, in the order of `STEP_FEATURES`; empty when
        ``step_share`` is zero.
    step_mean, step_sd : float
        Moments of the weighted sum of the step functions; the standardised
        sum is :math:`g_\text{step}`.
    mean, sd : float
        Moments of :math:`\sqrt{1-q}\, g_\text{smooth} + \sqrt{q}\,
        g_\text{step}` on the reference sample.
    target : str, default "frequency"
        ``"frequency"``, ``"severity"`` or ``"drift"``; every shape and step
        function must have the same target.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.config import resolve_knobs
    >>> from insbench.world import build_world
    >>> world = build_world(resolve_knobs(1), dgp_seed=7, n_ref=5_000)
    >>> X, _ = world.reference_sample()
    >>> z = world.components(X)["nonlin"]
    >>> bool(abs(z.mean()) < 1e-12), bool(abs(z.std() - 1.0) < 1e-12)
    (True, True)
    >>> [shape.feature for shape in world.nonlin.smooth]
    ['driver_age', 'vehicle_age', 'bonus_malus', 'density']
    >>> coef = world.nonlin.smooth[2].saturated.coef  # bonus_malus: increasing
    >>> bool((np.diff(coef) >= 0).all())
    True
    """

    step_share: float
    smooth: tuple[SmoothShape, ...]
    smooth_mean: float
    smooth_sd: float
    steps: tuple[StepShape, ...]
    step_mean: float
    step_sd: float
    mean: float
    sd: float
    target: str = "frequency"

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "target", check_target(self.target, drift=True))
        put(self, "smooth", tuple(self.smooth))
        put(self, "steps", tuple(self.steps))
        if tuple(shape.feature for shape in self.smooth) != SMOOTH_FEATURES:
            raise ValueError(f"nonlin: smooth shapes must be those of {SMOOTH_FEATURES}")
        targets = {shape.target for shape in self.smooth} | {step.target for step in self.steps}
        if targets != {self.target}:
            raise ValueError(f"nonlin: every shape and step function must be for the {self.target}")
        if not 0.0 <= self.step_share <= 1.0:
            raise ValueError("nonlin: step_share must be in [0, 1]")
        step_features = tuple(step.feature for step in self.steps)
        if step_features != (STEP_FEATURES if self.step_share > 0.0 else ()):
            raise ValueError("nonlin: step functions must be present exactly when step_share > 0")
        scales = (self.smooth_sd, self.step_sd, self.sd)
        if not all(math.isfinite(value) and value > 0.0 for value in scales):
            raise ValueError("nonlin: standard deviations must be positive")

    def _factors(self) -> tuple[float, float]:
        """Factors of the raw smooth and step sums in ``z_nonlin`` (both positive or zero)."""
        if not self.steps:
            return 1.0 / (self.smooth_sd * self.sd), 0.0
        q = self.step_share
        return (
            math.sqrt(1.0 - q) / (self.smooth_sd * self.sd),
            math.sqrt(q) / (self.step_sd * self.sd),
        )

    def smooth_part(self, view: FeatureView) -> FloatArray:
        r"""Evaluate :math:`g_\text{smooth}` for the policies of `view`."""
        total = np.zeros(view.n, dtype=np.float64)
        for shape in self.smooth:
            total += shape(view)
        return (total - self.smooth_mean) / self.smooth_sd

    def step_part(self, view: FeatureView) -> FloatArray:
        r"""Evaluate :math:`g_\text{step}` for the policies of `view`."""
        total = np.zeros(view.n, dtype=np.float64)
        for step in self.steps:
            total += step(view)
        return (total - self.step_mean) / self.step_sd

    def __call__(self, view: FeatureView) -> FloatArray:
        r"""Evaluate :math:`z_\text{nonlin}` for the policies of `view`."""
        smooth = self.smooth_part(view)
        if not self.steps:
            return (smooth - self.mean) / self.sd
        q = self.step_share
        mixed = math.sqrt(1.0 - q) * smooth + math.sqrt(q) * self.step_part(view)
        return (mixed - self.mean) / self.sd

    def main_effect(self, feature: str, raw: FloatArray, t: FloatArray) -> FloatArray:
        r"""Return the part of :math:`z_\text{nonlin}` that depends on one feature.

        Parameters
        ----------
        feature : str
            A numeric feature.
        raw, t : numpy.ndarray
            Raw values of the feature and their transforms :math:`t_j`.

        Returns
        -------
        numpy.ndarray
            The weighted shape and step function of `feature`, with the
            factors they have in :math:`z_\text{nonlin}`; zero for a feature
            without them. :math:`z_\text{nonlin}` is additive, so it is the sum
            of these parts over the features plus a constant.
        """
        smooth_factor, step_factor = self._factors()
        out = np.zeros(np.shape(raw), dtype=np.float64)
        for shape in self.smooth:
            if shape.feature == feature:
                out += smooth_factor * shape.value(t)
        for step in self.steps:
            if step.feature == feature:
                out += step_factor * step.value(raw)
        return out

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready description (inverse: `from_dict`).

        Returns
        -------
        dict
            ``target`` (only for the severity and the drift world; a
            description without it is a frequency component); ``step_share``; ``smooth`` with the
            ``shapes`` (knots, spline coefficients before and after
            saturation, moments, weights) and the ``mean`` and ``sd`` of their
            weighted sum; ``steps`` likewise, or ``None`` without step
            functions; ``mean`` and ``sd``.
        """
        steps = None
        if self.steps:
            steps = {
                "shapes": [step.to_dict() for step in self.steps],
                "mean": self.step_mean,
                "sd": self.step_sd,
            }
        head = {} if self.target == "frequency" else {"target": self.target}
        return head | {
            "step_share": self.step_share,
            "smooth": {
                "shapes": [shape.to_dict() for shape in self.smooth],
                "mean": self.smooth_mean,
                "sd": self.smooth_sd,
            },
            "steps": steps,
            "mean": self.mean,
            "sd": self.sd,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NonlinComponent":
        """Rebuild the component from `to_dict` output."""
        target = check_target(data.get("target", "frequency"), drift=True)
        smooth = data["smooth"]
        steps = data["steps"]
        return cls(
            step_share=float(data["step_share"]),
            smooth=tuple(SmoothShape.from_dict(shape, target=target) for shape in smooth["shapes"]),
            smooth_mean=float(smooth["mean"]),
            smooth_sd=float(smooth["sd"]),
            steps=()
            if steps is None
            else tuple(StepShape.from_dict(step, target=target) for step in steps["shapes"]),
            step_mean=0.0 if steps is None else float(steps["mean"]),
            step_sd=1.0 if steps is None else float(steps["sd"]),
            mean=float(data["mean"]),
            sd=float(data["sd"]),
            target=target,
        )


def _draw_smooth(dgp_seed: int, reference: Reference, feature: str, target: str) -> SmoothShape:
    stream = world_stream(dgp_seed, stream_root("nonlin", target), feature)
    knots = draw_knots(feature, stream.random(N_KNOTS))
    anchor_coef, condition = fit_anchor(feature, knots, target=target)
    noise = stream.standard_normal(len(anchor_coef))
    weight = float(stream.uniform(*SMOOTH_WEIGHT_RANGE[feature]))
    minimum = valley_minimum(anchor_coef)
    coef = anchor_coef + NOISE_SCALE * moments(anchor_coef)[1] * noise
    spline = Spline(
        feature, _DEGREE, knots, constrain(feature, coef, knots, minimum, target=target)
    )
    t = reference.view.t(feature)
    mean, sd = spread(
        spline(t),
        scale=float(np.abs(spline.coef).max()),
        what=f"the smooth shape of {feature!r}",
    )
    # sat is increasing, so sorted coefficients stay sorted; it is concave above zero, so
    # the right part of a valley is rebuilt convex once more (a no-op for monotone shapes).
    saturated_coef = constrain(
        feature, saturate((spline.coef - mean) / sd), knots, minimum, target=target
    )
    saturated = Spline(feature, _DEGREE, knots, np.clip(saturated_coef, -SATURATION, SATURATION))
    centre, scale = spread(
        saturated(t), scale=1.0, what=f"the saturated smooth shape of {feature!r}"
    )
    return SmoothShape(
        spline=spline,
        mean=mean,
        sd=sd,
        saturated=saturated,
        centre=centre,
        scale=scale,
        weight=weight,
        condition=condition,
        target=target,
    )


def _draw_step(dgp_seed: int, reference: Reference, feature: str, target: str) -> StepShape:
    stream = world_stream(dgp_seed, stream_root("nonlin", target), f"steps_{feature}")
    low, high = STEP_QUANTILES
    first, second = np.sort(low + (high - low) * stream.random(2)).tolist()
    levels = np.sort(stream.standard_normal(3))
    if TARGET_SHAPES[target][feature] == "decreasing":
        levels = levels[::-1]
    weight = float(stream.uniform(*WEIGHT_RANGE))
    values, counts = reference.distinct(feature)
    draft = StepShape(
        feature=feature,
        thresholds=step_thresholds(values, counts, (first, second)),
        levels=frozen(levels),
        mean=0.0,
        sd=1.0,
        centre=0.0,
        scale=1.0,
        weight=weight,
        target=target,
    )
    segment = draft.segment(reference.view)
    mean, sd = spread(
        draft.levels[segment],
        scale=float(np.abs(draft.levels).max()),
        what=f"the step function of {feature!r}",
    )
    draft = replace(draft, mean=mean, sd=sd)
    centre, scale = spread(
        draft.saturated_levels()[segment],
        scale=1.0,
        what=f"the saturated step function of {feature!r}",
    )
    return replace(draft, centre=centre, scale=scale)


def build_nonlin(
    dgp_seed: int, reference: Reference, step_share: float, *, target: str = "frequency"
) -> NonlinComponent:
    """Draw the ``nonlin`` component of a world and standardise it on the reference sample.

    Parameters
    ----------
    dgp_seed : int
        World seed; the streams ``nonlin/<feature>`` are used, and
        ``nonlin/steps_<feature>`` only if `step_share` is positive
        (``sev_nonlin/...`` for the severity, ``drift_nonlin/...`` for the
        drift world).
    reference : Reference
        The reference sample.
    step_share : float
        The knob ``step_share`` in ``[0, 1]``.
    target : str, default "frequency"
        ``"frequency"``, ``"severity"`` or ``"drift"``: the stream root, the
        anchors and the shapes (`TARGET_SHAPES`).

    Returns
    -------
    NonlinComponent
        ``z_nonlin`` is additive in the features, has mean 0 and standard
        deviation 1 on the reference sample, and every feature has the shape
        of ``TARGET_SHAPES[target]`` in it.

    Raises
    ------
    WorldError
        If a shape, a step function or a sum of them is (almost) constant on
        the reference sample.
    """
    target = check_target(target, drift=True)
    view = reference.view
    smooth = tuple(_draw_smooth(dgp_seed, reference, name, target) for name in SMOOTH_FEATURES)
    steps: tuple[StepShape, ...] = ()
    if step_share > 0.0:
        steps = tuple(_draw_step(dgp_seed, reference, name, target) for name in STEP_FEATURES)
    component = NonlinComponent(
        step_share=float(step_share),
        smooth=smooth,
        smooth_mean=0.0,
        smooth_sd=1.0,
        steps=steps,
        step_mean=0.0,
        step_sd=1.0,
        mean=0.0,
        sd=1.0,
        target=target,
    )
    # Every constant is measured on the values the evaluation code itself produces.
    largest = sum(shape.weight for shape in smooth)
    mean, sd = spread(
        component.smooth_part(view), scale=largest, what="the smooth part of the nonlin component"
    )
    component = replace(component, smooth_mean=mean, smooth_sd=sd)
    if steps:
        largest = sum(step.weight for step in steps)
        mean, sd = spread(
            component.step_part(view), scale=largest, what="the step part of the nonlin component"
        )
        component = replace(component, step_mean=mean, step_sd=sd)
    mean, sd = spread(component(view), scale=1.0, what="the nonlin component")
    return replace(component, mean=mean, sd=sd)
