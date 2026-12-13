r"""The world: everything that ``dgp_seed`` and the knobs determine (spec §3 and §5).

A world is built once per task and then evaluates the true annual claim
frequency of any policy without randomness:

.. math::

    \eta = \sqrt{w_\text{lin}}\, z_\text{lin} + \sqrt{w_\text{nonlin}}\, z_\text{nonlin}
           + \sqrt{w_\text{inter}}\, z_\text{inter},
    \qquad
    \tilde\eta = \eta / \operatorname{sd}_R(\eta),
    \qquad
    \log \lambda = \beta_0 + s\, \tilde\eta

Building a world draws the reference sample ``R`` (features and exposure from
the world streams ``ref/...``, no noise features) with the portfolio samplers,
draws the parameters of the components with a positive weight from their own
world streams, standardises the components on ``R`` (and orthogonalises
``inter`` to the additive functions of the features of its terms), and
calibrates :math:`\beta_0` so that the exposure-weighted mean
of :math:`\lambda` on ``R`` equals ``target_freq`` (D-021). The world depends on
``dgp_seed`` and the knobs of the truth only, never on ``seed``,
``n_policies`` or the portfolio knobs; components with zero weight are not
evaluated and their streams are not used (D-024).

The reference sample
--------------------
``R`` does not depend on any knob: it is drawn with the fixed
`REFERENCE_DEPENDENCE` and `REFERENCE_FULL_YEAR_SHARE` (the values of the
level presets). A task with another ``dependence_strength`` or
``full_year_share`` has the same truth function; only its portfolio differs,
a covariate shift. ``target_freq`` and ``signal_strength`` then hold exactly
on ``R`` and approximately on the portfolio.

Weights and shares
------------------
On ``R`` every component has mean 0 and standard deviation 1, but the
components are correlated: a monotone shape in :math:`z_\text{nonlin}` has a
large linear part, and :math:`z_\text{inter}` is orthogonal only to the
additive functions of the features of its own terms, not to
:math:`z_\text{lin}`, to :math:`z_\text{nonlin}` or to functions of the other
features, which are correlated with the features of the terms. The weights are
therefore nominal and :math:`\operatorname{Var}_R(\eta)` is not their sum.
``reference["shares"]`` holds what the weights do not, the shares of the
variance of :math:`\log\lambda` on ``R`` (equivalently of :math:`\eta`), from
two least-squares fits of :math:`\eta` on ``R``, each with an intercept:

* ``linear``: the :math:`R^2` on the linear design (the 39 columns of
  `insbench.portfolio.DESIGN_COLUMNS`);
* ``nonlinear``: the :math:`R^2` on the additive class design of
  `insbench.ceilings.additive_class_design` (an indicator of every value of
  each integer feature, cubic B-splines with 20 interior knots of the log
  density, one-hot categorical features) minus ``linear``: the part that an
  additive model holds and a linear one does not. The additive class contains
  the linear design, so this is not negative up to rounding;
* ``interaction``: 1 minus the additive :math:`R^2`, the part that no additive
  model of that class holds.

The three sum to 1 by definition. Without ``inter`` the truth is additive by
construction; the additive :math:`R^2` is then taken as 1 and not computed, so
``interaction`` is exactly 0 (the class would miss at most about 1e-5 of the
variance at level 1, from the smooth shape of the density, which it
approximates by its spline). With ``inter`` only :math:`z_\text{inter}` adds
something non-additive, and the additive class holds more than the basis that
``inter`` is orthogonal to (every function of the integer features, and the
functions of the other features), so ``interaction`` is at most
:math:`w_\text{inter} / \operatorname{Var}_R(\eta)`.

The additive fit uses the normal equations of the sparse design, solved by a
Cholesky factorisation with diagonal pivoting of the Gram matrix scaled to unit
diagonal that drops the columns that are linear combinations of others (pivots
below `insbench.ceilings.RANK_TOLERANCE`), as the class ceilings do; the
residual is then evaluated directly, so the :math:`R^2` is accurate to rounding
although the normal equations square the condition number. It adds about 0.12 s
to building a level-2 world on 200,000 policies.

Guards of the floating-point range
----------------------------------
The frequency is evaluated as

.. math::

    \lambda = \max\big(\exp(\beta_0 + \operatorname{clip}(s\, \tilde\eta,\
    \pm\texttt{LOG\_CLIP})),\ \texttt{MIN\_LAMBDA}\big)

which is finite and strictly positive for every policy with valid feature
values and every valid knob setting. Every summand of ``nonlin`` and every
term of ``inter`` is bounded by construction (D-027); ``lin`` is linear in the
features and the additive fit that ``inter`` subtracts is not bounded by the
saturation, so the frequency at a corner of the box of valid feature values
can exceed its range on ``R``. Measured with ``signal_strength = 0.6`` over
``dgp_seed`` 0 to 19 on the corners of the box (every numeric feature at an end
of its range, every combination of categorical levels): with the weights (0.1,
0.9, 0) the truth is additive and every main effect is largest at an end of its
range, so the corners hold the largest :math:`\lambda` of the whole box: 9.0, 90
times ``target_freq``, against at most 3.7 on ``R``; :math:`|z_\text{nonlin}|`
stays below 6.9 (6.5 on ``R``) and :math:`|z_\text{lin}|` reaches 8.5 (5.0 on
``R``). With the weights (0.3, 0.3, 0.4), :math:`|z_\text{inter}|` reaches 15.2
at the corners against at most 8.2 on ``R``, and the largest :math:`\lambda`
at the corners of a world has median 10.0 and range [2.4, 65.1]; in the world
with ``dgp_seed = 18`` the policy with driver_age 90, licence_years 0,
bonus_malus 230, vehicle_age 0, vehicle_power 15, density 30,000, brand B05,
diesel and region R06 has :math:`\lambda = 65.1` claims a year, 651 times
``target_freq``, against a maximum of 1.32 on ``R``. A product of three
factors in ``inter`` with ``signal_strength = 3`` reaches further. The clip
keeps the exponential from overflowing. It is hundreds of standard deviations
of :math:`\log\lambda` away for the level presets, also at these corners, and
has never been active on a reference sample (``reference["n_clipped"]`` counts
how often it is). The floor is the smallest positive normal float; it can be
reached only when ``target_freq`` is below about ``1e-170``, far below any
claim frequency.

:math:`\beta_0` is a float, so the exposure-weighted mean of :math:`\lambda` on
``R`` equals ``target_freq`` up to a relative error of about ``1e-16 * max(1,
|log(target_freq)|)``: ``1e-15`` for ordinary frequencies.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy import linalg, sparse
from scipy.linalg import lapack

from insbench.ceilings import RANK_TOLERANCE, additive_class_design
from insbench.components import (
    FeatureView,
    InterComponent,
    LinComponent,
    NonlinComponent,
    Reference,
    WorldError,
    build_inter,
    build_lin,
    build_nonlin,
)
from insbench.components._features import design_coefficients, design_dot, linear_columns
from insbench.components._numerics import FloatArray, moments, solve_centred, spread
from insbench.config import Knobs
from insbench.portfolio import (
    CATEGORICAL_FEATURES,
    DESIGN_COLUMNS,
    DESIGN_SLICES,
    FEATURE_RANGE,
    NUMERIC_FEATURES,
    sample_exposure,
    sample_features,
    transform,
)
from insbench.rng import check_seed, world_stream

__all__ = [
    "COMPONENTS",
    "LOG_CLIP",
    "MIN_LAMBDA",
    "MIN_N_REF",
    "N_REF",
    "REFERENCE_DEPENDENCE",
    "REFERENCE_FULL_YEAR_SHARE",
    "World",
    "WorldError",
    "build_world",
    "reference_sample",
]

N_REF: Final[int] = 200_000
"""Size of the reference sample ``R`` (spec §5.6)."""

MIN_N_REF: Final[int] = 1_000
"""Smallest reference sample accepted by the internal ``n_ref`` argument."""

REFERENCE_DEPENDENCE: Final[float] = 1.0
"""``dependence_strength`` of the reference sample, whatever the knob of the task (spec §5.6)."""

REFERENCE_FULL_YEAR_SHARE: Final[float] = 0.25
"""``full_year_share`` of the reference sample, whatever the knob of the task (spec §5.6)."""

LOG_CLIP: Final[float] = 300.0
r"""Bound on :math:`|s\, \tilde\eta|`, an overflow guard; see the module docstring."""

MIN_LAMBDA: Final[float] = float(np.finfo(np.float64).tiny)
"""Floor of the true frequency, the smallest positive normal float (about ``2.2e-308``)."""

COMPONENTS: Final[tuple[str, str, str]] = ("lin", "nonlin", "inter")
"""Names of the components, in the order of the knob ``weights``."""

_QUANTILES: Final[tuple[float, ...]] = (0.01, 0.25, 0.5, 0.75, 0.99)

_MAIN_EFFECT_RANGE: Final[tuple[float, float]] = (0.01, 0.99)
"""Quantiles of ``R`` between which ``reference["main_effects"]`` is measured."""

_MAIN_EFFECT_POINTS: Final[int] = 201
"""Points of the grid on which the main effect of ``density`` is measured."""

_GRID_FEATURES: Final[frozenset[str]] = frozenset({"density"})
"""Numeric features with continuous values; the others are integers."""


def _check_n_ref(n_ref: object) -> int:
    if isinstance(n_ref, bool | np.bool_) or not isinstance(n_ref, int | np.integer):
        raise TypeError(f"n_ref must be an int, got {type(n_ref).__name__}")
    if int(n_ref) < MIN_N_REF:
        raise ValueError(f"n_ref must be at least {MIN_N_REF}, got {int(n_ref)}")
    return int(n_ref)


def _check_knobs(knobs: object) -> Knobs:
    if not isinstance(knobs, Knobs):
        raise TypeError(
            f"knobs must be an insbench.config.Knobs (see resolve_knobs), "
            f"got {type(knobs).__name__}"
        )
    return knobs


def reference_sample(dgp_seed: int, *, n_ref: int = N_REF) -> tuple[pd.DataFrame, FloatArray]:
    """Draw the reference sample ``R`` of a world (spec §5.6).

    Parameters
    ----------
    dgp_seed : int
        World seed.
    n_ref : int, default 200,000
        Number of reference policies. Internal: the public path always uses
        the default; tests use smaller samples. A smaller sample is a prefix
        of a larger one.

    Returns
    -------
    features : pandas.DataFrame
        The ten features of `insbench.portfolio.FEATURES`, drawn by
        `insbench.portfolio.sample_features` with ``dependence_strength =
        REFERENCE_DEPENDENCE`` from the world streams ``ref/<feature>``; no
        noise features.
    exposure : numpy.ndarray
        Exposure in years, drawn by `insbench.portfolio.sample_exposure` with
        ``full_year_share = REFERENCE_FULL_YEAR_SHARE`` from
        ``ref/exposure/full`` and ``ref/exposure/partial``.

    Notes
    -----
    The sample depends on ``dgp_seed`` only, not on the knobs: the truth
    function of a world is the same whatever portfolio a task draws.

    Examples
    --------
    >>> from insbench.world import reference_sample
    >>> X, exposure = reference_sample(7, n_ref=2_000)
    >>> X.shape, exposure.shape
    ((2000, 10), (2000,))
    """
    seed = check_seed(dgp_seed, "dgp_seed")
    size = _check_n_ref(n_ref)
    features = sample_features(
        lambda name: world_stream(seed, "ref", name),
        size,
        dependence_strength=REFERENCE_DEPENDENCE,
    )
    exposure = sample_exposure(
        lambda name: world_stream(seed, "ref", "exposure", name),
        size,
        full_year_share=REFERENCE_FULL_YEAR_SHARE,
    )
    return features, exposure


def _frequency(beta_0: float, scaled: FloatArray) -> FloatArray:
    """Return ``max(exp(beta_0 + clip(scaled)), MIN_LAMBDA)``: finite and positive."""
    log_rate = beta_0 + np.clip(scaled, -LOG_CLIP, LOG_CLIP)
    with np.errstate(under="ignore"):  # an underflow is what the floor is for
        rate = np.exp(log_rate)
    return np.asarray(np.maximum(rate, MIN_LAMBDA), dtype=np.float64)


def _combine(parts: Mapping[str, FloatArray], weights: tuple[float, float, float]) -> FloatArray:
    """Return ``sum_k sqrt(w_k) z_k`` over the components that are present."""
    total: FloatArray | None = None
    for name, weight in zip(COMPONENTS, weights, strict=True):
        if name in parts:
            term = math.sqrt(weight) * parts[name]
            total = term if total is None else total + term
    if total is None:
        raise ValueError("a world needs at least one component with a positive weight")
    return total


def _main_effect(
    knobs: Knobs,
    lin: LinComponent | None,
    nonlin: NonlinComponent | None,
    sd_eta: float,
    feature: str,
    raw: FloatArray,
) -> FloatArray:
    """Return the ``lin`` and ``nonlin`` terms of a feature in ``log(lambda)``, plus a constant."""
    t = transform(feature, raw)
    out = np.zeros(len(raw), dtype=np.float64)
    if lin is not None:
        slope = float(lin.design_coefficients()[DESIGN_SLICES[feature].start])
        out += math.sqrt(knobs.w_lin) * slope * t
    if nonlin is not None:
        out += math.sqrt(knobs.w_nonlin) * nonlin.main_effect(feature, raw, t)
    return np.asarray((knobs.signal_strength / sd_eta) * out, dtype=np.float64)


@dataclass(frozen=True, eq=False)
class World:
    r"""A world: the true frequency as a function of the features.

    Build one with `build_world`; rebuild one from a card with `from_dict`.
    A world holds everything needed to evaluate the truth for any policy,
    without the reference sample and without random numbers.

    Parameters
    ----------
    knobs : Knobs
        The resolved knobs of the world.
    dgp_seed : int
        The world seed.
    n_ref : int
        Size of the reference sample the world was built on.
    lin, nonlin, inter : component or None
        The components; ``None`` for a component with zero weight.
    sd_eta : float
        :math:`\operatorname{sd}_R(\eta)`. Not 1 in general: ``lin`` and
        ``nonlin`` are correlated.
    beta_0 : float
        The intercept :math:`\beta_0`.
    reference : mapping
        Summary statistics on the reference sample: ``n``, ``total_exposure``,
        ``mean_exposure``, ``mean_lambda_weighted`` (exposure-weighted mean of
        :math:`\lambda`, equal to ``target_freq``), ``mean_lambda``,
        ``sd_log_lambda`` (equal to ``signal_strength``), ``min_lambda``,
        ``max_lambda``, ``lambda_quantiles``, ``expected_claim_share``
        (expected share of policies with at least one claim, given the
        frailty variance), ``largest_policy_share`` (largest share of one
        policy in the expected number of claims; a world where it is not
        small has a degenerate tail), ``shares`` (``linear``, ``nonlinear``
        and ``interaction``: shares of the variance of :math:`\log\lambda`
        on ``R`` measured by least squares, see the module docstring; each
        is in ``[0, 1]`` up to rounding and they sum to 1 by definition),
        ``main_effects`` and ``n_clipped`` (policies at the overflow guard).
        ``main_effects`` has, for each numeric feature, the ``log_range``
        (largest minus smallest value of `main_effect` between the 1 % and
        99 % quantiles of the feature on ``R``; on the distinct values of an
        integer feature, on 201 geometrically spaced points for ``density``)
        and the values of the feature where the main effect is smallest
        (``argmin``) and largest (``argmax``).

    Examples
    --------
    >>> from insbench.config import resolve_knobs
    >>> from insbench.world import build_world
    >>> world = build_world(resolve_knobs(2), dgp_seed=7, n_ref=5_000)
    >>> X, exposure = world.reference_sample()
    >>> lam = world.lambda_true(X)
    >>> round(float((exposure * lam).sum() / exposure.sum()), 12)  # target_freq
    0.1
    >>> sorted(world.components(X))
    ['inter', 'lin', 'nonlin']
    """

    knobs: Knobs
    dgp_seed: int
    n_ref: int
    lin: LinComponent | None
    nonlin: NonlinComponent | None
    inter: InterComponent | None
    sd_eta: float
    beta_0: float
    reference: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        knobs = _check_knobs(self.knobs)
        put(self, "dgp_seed", check_seed(self.dgp_seed, "dgp_seed"))
        put(self, "n_ref", _check_n_ref(self.n_ref))
        present = (self.lin is not None, self.nonlin is not None, self.inter is not None)
        expected = tuple(weight > 0.0 for weight in knobs.weights)
        if present != expected:
            raise ValueError(
                f"a world has exactly the components with a positive weight; weights "
                f"{knobs.weights} do not match the components present "
                f"{dict(zip(COMPONENTS, present, strict=True))}"
            )
        if self.nonlin is not None and self.nonlin.step_share != knobs.step_share:
            raise ValueError("the nonlin component does not match the knob step_share")
        if self.inter is not None and (self.inter.order, len(self.inter.terms)) != (
            knobs.interaction_order,
            knobs.n_interactions,
        ):
            raise ValueError(
                "the inter component does not match the knobs interaction_order and n_interactions"
            )
        put(self, "sd_eta", float(self.sd_eta))
        put(self, "beta_0", float(self.beta_0))
        if not (math.isfinite(self.sd_eta) and self.sd_eta > 0.0 and math.isfinite(self.beta_0)):
            raise ValueError("sd_eta must be positive and beta_0 finite")
        if not isinstance(self.reference, Mapping):
            raise TypeError(f"reference must be a mapping, got {type(self.reference).__name__}")
        put(self, "reference", _freeze(_plain(self.reference)))

    # --- evaluation ------------------------------------------------------------------

    def _parts(self, view: FeatureView) -> dict[str, FloatArray]:
        # Validate every feature of the truth, also those that no present component reads
        # (inter reads only the features of its terms); the view caches what it read.
        for name in NUMERIC_FEATURES:
            view.raw(name)
        for name in CATEGORICAL_FEATURES:
            view.codes(name)
        parts: dict[str, FloatArray] = {}
        if self.lin is not None:
            parts["lin"] = self.lin(view)
        if self.nonlin is not None:
            parts["nonlin"] = self.nonlin(view)
        if self.inter is not None:
            parts["inter"] = self.inter(view)
        return parts

    def components(self, X: pd.DataFrame) -> dict[str, FloatArray]:  # noqa: N803
        """Evaluate the components of the linear predictor.

        Parameters
        ----------
        X : pandas.DataFrame
            Features; see `lambda_true`.

        Returns
        -------
        dict of str to numpy.ndarray
            ``z_lin``, ``z_nonlin`` and ``z_inter`` under the keys ``"lin"``,
            ``"nonlin"`` and ``"inter"``, one float64 value per policy; a
            component with zero weight has no entry. On the reference sample
            each has mean 0 and standard deviation 1. The components are
            correlated: a monotone shape in ``nonlin`` has a large linear
            part, and ``inter``, a function of the features of its terms, is
            orthogonal only to the additive functions of those features
            (`insbench.components.inter`).

        Examples
        --------
        >>> from insbench.config import resolve_knobs
        >>> from insbench.world import build_world
        >>> world = build_world(resolve_knobs(2), dgp_seed=7, n_ref=5_000)
        >>> X, _ = world.reference_sample()
        >>> parts = world.components(X)
        >>> list(parts), [round(float(z.std()), 12) for z in parts.values()]
        (['lin', 'nonlin', 'inter'], [1.0, 1.0, 1.0])
        """
        return self._parts(FeatureView(X))

    def eta(self, X: pd.DataFrame) -> FloatArray:  # noqa: N803
        r"""Evaluate the standardised linear predictor :math:`\tilde\eta`.

        Parameters
        ----------
        X : pandas.DataFrame
            Features; see `lambda_true`.

        Returns
        -------
        numpy.ndarray
            :math:`\tilde\eta = \sum_k \sqrt{w_k} z_k / \operatorname{sd}_R(\eta)`,
            one float64 value per policy; standard deviation 1 on the
            reference sample.

        Examples
        --------
        >>> from insbench.config import resolve_knobs
        >>> from insbench.world import build_world
        >>> world = build_world(resolve_knobs(1), dgp_seed=7, n_ref=5_000)
        >>> X, _ = world.reference_sample()
        >>> round(float(world.eta(X).std()), 12)
        1.0
        """
        return _combine(self._parts(FeatureView(X)), self.knobs.weights) / self.sd_eta

    def lambda_true(self, X: pd.DataFrame) -> FloatArray:  # noqa: N803
        r"""Evaluate the true annual claim frequency :math:`\lambda`.

        Parameters
        ----------
        X : pandas.DataFrame
            Features with at least the columns ``driver_age``,
            ``licence_years``, ``bonus_malus``, ``vehicle_age``,
            ``vehicle_power``, ``density``, ``vehicle_brand``, ``fuel`` and
            ``region``. Other columns (``area``, ``aux_*``) are ignored: they
            never enter the truth.

        Returns
        -------
        numpy.ndarray
            float64, one value per policy in the order of the rows, finite and
            strictly positive: :math:`\lambda = \exp(\beta_0 + s\,
            \tilde\eta)`, with the guards of the floating-point range
            described in the module docstring. The value of a policy depends
            only on its own features, not on the other rows.

        Raises
        ------
        TypeError
            If `X` is not a DataFrame or a numeric feature is not numeric.
        ValueError
            If a column is missing, a numeric value is not finite or lies
            outside the logical range of its feature
            (`insbench.portfolio.FEATURE_RANGE`), or a categorical value is
            not in its category list.

        Examples
        --------
        >>> from insbench.config import resolve_knobs
        >>> from insbench.world import build_world
        >>> world = build_world(resolve_knobs(0), dgp_seed=7, n_ref=5_000)
        >>> X, _ = world.reference_sample()
        >>> lam = world.lambda_true(X.head(3))
        >>> lam.shape, bool((lam > 0).all())
        ((3,), True)
        """
        return _frequency(self.beta_0, self.knobs.signal_strength * self.eta(X))

    def linear_coefficients(self) -> FloatArray:
        r"""Return the log-linear coefficients of the truth (spec §8.4).

        Returns
        -------
        numpy.ndarray
            Shape ``(39,)``, in the order of
            `insbench.portfolio.DESIGN_COLUMNS`: the intercept
            :math:`\alpha`, the slopes :math:`\beta_j` of :math:`t_j` and the
            level effects :math:`\delta_{v,l}` relative to the reference
            levels. For every policy

            .. math::

                \log\lambda = X_\text{lin}(x)\, c
                    + \frac{s}{\operatorname{sd}_R \eta}\big(\sqrt{w_\text{nonlin}}\,
                    z_\text{nonlin}(x) + \sqrt{w_\text{inter}}\, z_\text{inter}(x)\big)

            With ``w_lin = 1`` this is the whole truth: ``log(lambda) =
            linear_design(X)[0] @ coefficients``, the values a correctly
            specified Poisson GLM estimates. Otherwise the slopes and level
            effects are those of the ``lin`` component alone, scaled by
            :math:`\sqrt{w_\text{lin}}` (zero when ``w_lin = 0``), and the
            intercept is the constant of that decomposition. They are not
            the log-linear part of the truth: ``nonlin`` has a linear part of
            its own (a monotone shape is largely linear), and none of them is
            a quantity a GLM estimates.

        Examples
        --------
        >>> import numpy as np
        >>> from insbench.config import resolve_knobs
        >>> from insbench.portfolio import linear_design
        >>> from insbench.world import build_world
        >>> world = build_world(resolve_knobs(0), dgp_seed=7, n_ref=5_000)
        >>> X, _ = world.reference_sample()
        >>> log_lam = linear_design(X)[0].dot(world.linear_coefficients())
        >>> bool(np.allclose(np.log(world.lambda_true(X)), log_lam, rtol=0, atol=1e-10))
        True
        """
        out = np.zeros(len(DESIGN_COLUMNS), dtype=np.float64)
        if self.lin is not None:
            factor = self.knobs.signal_strength * math.sqrt(self.knobs.w_lin) / self.sd_eta
            out += factor * self.lin.design_coefficients()
        out[0] += self.beta_0
        return out

    def reference_sample(self) -> tuple[pd.DataFrame, FloatArray]:
        """Draw the reference sample the world was built on.

        Returns
        -------
        features : pandas.DataFrame
            Features of the ``n_ref`` reference policies.
        exposure : numpy.ndarray
            Their exposure in years.

        See Also
        --------
        insbench.world.reference_sample : The underlying function.

        Examples
        --------
        >>> from insbench.config import resolve_knobs
        >>> from insbench.world import build_world
        >>> world = build_world(resolve_knobs(0), dgp_seed=7, n_ref=5_000)
        >>> X, exposure = world.reference_sample()
        >>> len(X), len(exposure)
        (5000, 5000)
        """
        return reference_sample(self.dgp_seed, n_ref=self.n_ref)

    def main_effect(self, feature: str, values: Any) -> FloatArray:
        r"""Evaluate the main effect of one numeric feature on the log frequency.

        Parameters
        ----------
        feature : str
            One of `insbench.portfolio.NUMERIC_FEATURES`.
        values : array-like
            One-dimensional raw values of the feature, inside its logical
            range (`insbench.portfolio.FEATURE_RANGE`).

        Returns
        -------
        numpy.ndarray
            The terms of `feature` in :math:`\log\lambda` from ``lin`` and
            ``nonlin``, up to a constant: :math:`s / \operatorname{sd}_R(\eta)`
            times :math:`\sqrt{w_\text{lin}}` times the linear term plus
            :math:`\sqrt{w_\text{nonlin}}` times the feature's shape and step
            function in :math:`z_\text{nonlin}`. Interactions are not
            included. Differences are log relativities. If `feature` is in no
            interaction term of the world (`InterComponent.features`;
            always without ``inter``), :math:`z_\text{inter}` does not depend
            on it, so two policies that differ only in `feature` differ by
            exactly this much in :math:`\log\lambda`, whatever their other
            features. If `feature` is in a term, the interaction adds a part
            that depends on the values of its partners in the term, and the
            ceteris-paribus effect of `feature` can have another size and
            even another direction than its main effect.

        Raises
        ------
        ValueError
            If `feature` is not a numeric feature of the truth or a value is
            not finite or outside the logical range.

        Notes
        -----
        The direction of every main effect is guaranteed on the whole logical
        range: non-decreasing for ``bonus_malus``, ``density`` and
        ``vehicle_power``, non-increasing for ``vehicle_age`` and
        ``licence_years``, and for ``driver_age`` non-increasing up to a
        minimum and non-decreasing after it (spec §5.3). For a feature in no
        interaction term this is the direction of the truth itself, for every
        policy; for a feature in a term it is the direction of the additive
        part only.

        Examples
        --------
        >>> import numpy as np
        >>> from insbench.config import resolve_knobs
        >>> from insbench.world import build_world
        >>> world = build_world(resolve_knobs(1), dgp_seed=7, n_ref=5_000)
        >>> effect = world.main_effect("bonus_malus", np.arange(50.0, 231.0))
        >>> bool((np.diff(effect) >= -1e-12).all())  # non-decreasing
        True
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
        return _main_effect(self.knobs, self.lin, self.nonlin, self.sd_eta, feature, raw)

    # --- serialisation ---------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Describe the world with JSON-ready values (inverse: `from_dict`).

        Returns
        -------
        dict
            Plain ``dict``, ``list``, ``str``, ``int``, ``float`` and ``None``:

            * ``dgp_seed``, ``n_ref``, ``knobs``;
            * ``sd_eta``, ``beta_0``, ``log_clip``;
            * ``components``: ``lin``, ``nonlin`` and ``inter``, each ``None``
              for a zero weight or the component's ``to_dict()``: coefficients
              and level effects, knots and spline coefficients, shape and step
              parameters, interaction terms with their weights and categorical
              scores, and every normalisation and residualisation constant;
            * ``linear_coefficients``: `linear_coefficients` by design column
              (derived; ignored by `from_dict`);
            * ``reference``: summary statistics on the reference sample.

            Floats survive ``json.dumps`` and ``json.loads`` exactly, so the
            rebuilt world gives bit-identical frequencies on the same machine.

        Examples
        --------
        >>> import json
        >>> from insbench.config import resolve_knobs
        >>> from insbench.world import World, build_world
        >>> world = build_world(resolve_knobs(2), dgp_seed=7, n_ref=5_000)
        >>> clone = World.from_dict(json.loads(json.dumps(world.to_dict())))
        >>> X, _ = world.reference_sample()
        >>> bool((clone.lambda_true(X) == world.lambda_true(X)).all()), clone == world
        (True, True)
        """
        return {
            "dgp_seed": self.dgp_seed,
            "n_ref": self.n_ref,
            "knobs": self.knobs.to_dict(),
            "sd_eta": self.sd_eta,
            "beta_0": self.beta_0,
            "log_clip": LOG_CLIP,
            "components": {
                "lin": None if self.lin is None else self.lin.to_dict(),
                "nonlin": None if self.nonlin is None else self.nonlin.to_dict(),
                "inter": None if self.inter is None else self.inter.to_dict(),
            },
            "linear_coefficients": dict(
                zip(DESIGN_COLUMNS, self.linear_coefficients().tolist(), strict=True)
            ),
            "reference": _plain(self.reference),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "World":
        """Rebuild a world from `to_dict` output, for example from a world card.

        Parameters
        ----------
        data : mapping
            Output of `to_dict`, possibly after a JSON round trip.

        Returns
        -------
        World
            A world whose `lambda_true` is bit-identical to the original's on
            the same machine and package version.

        Raises
        ------
        TypeError
            If `data` is not a mapping.
        ValueError
            If a key is missing, a value is invalid or inconsistent with the
            knobs, or the description was written with another overflow guard.

        Examples
        --------
        >>> from insbench.config import resolve_knobs
        >>> from insbench.world import World, build_world
        >>> world = build_world(resolve_knobs(0), dgp_seed=7, n_ref=5_000)
        >>> World.from_dict(world.to_dict()).beta_0 == world.beta_0
        True
        """
        if not isinstance(data, Mapping):
            raise TypeError(f"a world description must be a mapping, got {type(data).__name__}")
        try:
            if float(data["log_clip"]) != LOG_CLIP:
                raise ValueError(
                    f"the world description uses log_clip = {data['log_clip']!r}, this version "
                    f"of insbench uses {LOG_CLIP!r}"
                )
            parts = data["components"]
            lin, nonlin, inter = (parts[name] for name in COMPONENTS)
            return cls(
                knobs=Knobs.from_dict(data["knobs"]),
                dgp_seed=data["dgp_seed"],
                n_ref=data["n_ref"],
                lin=None if lin is None else LinComponent.from_dict(lin),
                nonlin=None if nonlin is None else NonlinComponent.from_dict(nonlin),
                inter=None if inter is None else InterComponent.from_dict(inter),
                sd_eta=data["sd_eta"],
                beta_0=data["beta_0"],
                reference=data["reference"],
            )
        except KeyError as error:
            raise ValueError(f"the world description lacks the key {error.args[0]!r}") from None

    def __eq__(self, other: object) -> bool:
        """Two worlds are equal if their descriptions are equal."""
        if not isinstance(other, World):
            return NotImplemented
        return self.to_dict() == other.to_dict()


def _plain(value: Any) -> Any:
    """Copy nested mappings and sequences into plain dicts and lists."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    return value


def _freeze(value: Any) -> Any:
    """Return a read-only version of plain nested dicts and lists (inverse: `_plain`).

    Dicts become ``MappingProxyType`` over a private dict and lists become tuples, at
    every depth; other values are returned as they are. `_plain` turns the result back
    into equal plain dicts and lists.
    """
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _linear_share(reference: Reference, eta: FloatArray) -> float:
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


def _additive_share(features: pd.DataFrame, eta: FloatArray) -> float:
    """Return the R^2 of a least-squares fit of `eta` on the additive class design on ``R``.

    The design is `insbench.ceilings.additive_class_design` of the reference features,
    sparse (at most 13 entries per row). The normal equations are formed from it, scaled
    to unit diagonal and factorised by a Cholesky factorisation with diagonal pivoting
    (LAPACK ``dpstrf``) that stops at pivots below `insbench.ceilings.RANK_TOLERANCE`;
    the columns after the stop are linear combinations of the kept ones and get a zero
    coefficient. The residual is evaluated from the design, not from the normal equations.
    """
    design, _ = additive_class_design(features)
    target = eta - float(np.mean(eta))  # the design holds the intercept; this only helps rounding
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
    upper = np.triu(factor[:rank, :rank])  # P' A P = U' U; the strict lower part is A's
    rhs = np.asarray(transposed @ target, dtype=np.float64)[nonzero[kept]] * scale[kept]
    inner = linalg.solve_triangular(upper, rhs, trans="T", check_finite=False)
    solution = linalg.solve_triangular(upper, inner, check_finite=False)
    coef = np.zeros(design.shape[1], dtype=np.float64)
    coef[nonzero[kept]] = solution * scale[kept]
    residual = target - np.asarray(design @ coef, dtype=np.float64)
    return 1.0 - moments(residual)[1] ** 2 / moments(eta)[1] ** 2


def _main_effects(
    reference: Reference,
    knobs: Knobs,
    lin: LinComponent | None,
    nonlin: NonlinComponent | None,
    sd_eta: float,
) -> dict[str, dict[str, float]]:
    """Summarise the main effect of each numeric feature between the 1 % and 99 % quantiles of R."""
    out = {}
    for feature in NUMERIC_FEATURES:
        raw = reference.view.raw(feature)
        low, high = (
            float(value) for value in np.quantile(raw, _MAIN_EFFECT_RANGE, method="inverted_cdf")
        )
        if feature in _GRID_FEATURES:
            values = np.geomspace(low, high, _MAIN_EFFECT_POINTS)
        else:
            distinct, _ = reference.distinct(feature)
            values = distinct[(distinct >= low) & (distinct <= high)]
        effect = _main_effect(knobs, lin, nonlin, sd_eta, feature, values)
        out[feature] = {
            "log_range": float(np.max(effect) - np.min(effect)),
            "argmin": float(values[int(np.argmin(effect))]),
            "argmax": float(values[int(np.argmax(effect))]),
        }
    return out


def build_world(knobs: Knobs, dgp_seed: int, *, n_ref: int = N_REF) -> World:
    """Build the world of a task from its knobs and ``dgp_seed``.

    Parameters
    ----------
    knobs : Knobs
        Resolved knobs, from `insbench.config.resolve_knobs`.
    dgp_seed : int
        World seed, in ``[0, 2**128)``.
    n_ref : int, default 200,000
        Size of the reference sample. Internal: the public path always uses
        the default, which is part of the definition of a world; tests pass a
        smaller value (at least 1,000) to build worlds quickly.

    Returns
    -------
    World
        The world. It does not depend on ``seed`` or ``n_policies``, and
        building it twice gives equal worlds.

    Raises
    ------
    TypeError
        If `knobs` is not a `Knobs` or `dgp_seed` or `n_ref` is not an integer.
    ValueError
        If `dgp_seed` is outside ``[0, 2**128)`` or `n_ref` is too small.
    WorldError
        If the reference sample cannot define the world: a level of a
        categorical feature is missing, a function has (near) zero variance,
        or a least-squares problem is ill-conditioned. This does not happen
        with the default reference sample; it is an internal error.

    See Also
    --------
    World : What a world holds and how to evaluate it.

    Examples
    --------
    >>> from insbench.config import resolve_knobs
    >>> from insbench.world import build_world
    >>> world = build_world(resolve_knobs(1), dgp_seed=7)
    >>> world.n_ref, round(world.reference["mean_lambda_weighted"], 9)
    (200000, 0.1)
    >>> shares = world.reference["shares"]  # level 1 has no interactions
    >>> list(shares), shares["interaction"]
    (['linear', 'nonlinear', 'interaction'], 0.0)
    >>> world == build_world(resolve_knobs(1), dgp_seed=7)
    True
    """
    knobs = _check_knobs(knobs)
    seed = check_seed(dgp_seed, "dgp_seed")
    features, exposure = reference_sample(seed, n_ref=n_ref)
    reference = Reference(features, exposure)
    view = reference.view
    w_lin, w_nonlin, w_inter = knobs.weights

    parts: dict[str, FloatArray] = {}
    lin = nonlin = inter = None
    if w_lin > 0.0:
        lin = build_lin(seed, reference)
        parts["lin"] = lin(view)
    if w_nonlin > 0.0:
        nonlin = build_nonlin(seed, reference, knobs.step_share)
        parts["nonlin"] = nonlin(view)
    if w_inter > 0.0:
        inter = build_inter(
            seed, reference, order=knobs.interaction_order, n_terms=knobs.n_interactions
        )
        parts["inter"] = inter(view)

    eta = _combine(parts, knobs.weights)
    _, sd_eta = spread(eta, scale=1.0, what="the linear predictor")
    unclipped = knobs.signal_strength * (eta / sd_eta)
    scaled = np.clip(unclipped, -LOG_CLIP, LOG_CLIP)
    # log of the exposure-weighted mean of exp(scaled), without overflow.
    peak = float(np.max(scaled))
    total_exposure = float(exposure.sum())
    with np.errstate(under="ignore"):  # terms far below the peak may underflow to zero
        relative = np.exp(scaled - peak)
    log_mean = peak + math.log(float(np.sum(exposure * relative)) / total_exposure)
    beta_0 = math.log(knobs.target_freq) - log_mean

    # Summary statistics. With a target frequency near the smallest float they underflow.
    with np.errstate(under="ignore"):
        rate = _frequency(beta_0, unclipped)
        expected = exposure * rate
        total_expected = float(expected.sum())
        # P(N = 0) = (1 + phi m)^(-1/phi) = exp(-m log1p(x) / x) with x = phi m; the ratio
        # log1p(x) / x is 1 - x / 2 to double precision below 1e-8, which keeps tiny and
        # subnormal frailty variances accurate (the power form rounds 1 + phi m to 1).
        x = knobs.frailty_var * expected
        small = x < 1e-8
        ratio = np.where(small, 1.0 - 0.5 * x, np.log1p(x) / np.where(small, 1.0, x))
        no_claim = np.exp(-expected * ratio)
        linear = _linear_share(reference, eta)
        # Without inter the truth is additive by construction (see the module docstring).
        additive = _additive_share(features, eta) if "inter" in parts else 1.0
        summary: dict[str, Any] = {
            "n": reference.n,
            "total_exposure": total_exposure,
            "mean_exposure": total_exposure / reference.n,
            "mean_lambda_weighted": total_expected / total_exposure,
            "mean_lambda": float(rate.mean()),
            "sd_log_lambda": moments(np.log(rate))[1],
            "min_lambda": float(np.min(rate)),
            "max_lambda": float(np.max(rate)),
            "lambda_quantiles": {
                f"{level:g}": float(value)
                for level, value in zip(_QUANTILES, np.quantile(rate, _QUANTILES), strict=True)
            },
            "expected_claim_share": 1.0 - float(no_claim.mean()),
            "largest_policy_share": float(np.max(expected)) / total_expected,
            "shares": {
                "linear": linear,
                "nonlinear": additive - linear,
                "interaction": 1.0 - additive,
            },
            "main_effects": _main_effects(reference, knobs, lin, nonlin, sd_eta),
            "n_clipped": int(np.count_nonzero(np.abs(unclipped) > LOG_CLIP)),
        }
    return World(
        knobs=knobs,
        dgp_seed=seed,
        n_ref=reference.n,
        lin=lin,
        nonlin=nonlin,
        inter=inter,
        sd_eta=sd_eta,
        beta_0=beta_0,
        reference=summary,
    )
