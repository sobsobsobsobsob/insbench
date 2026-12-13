r"""The world: everything that ``dgp_seed`` and the knobs determine (spec §3, §5 and §10.3).

A world is built once per task and then evaluates the true annual claim
frequency, the true mean claim amount and the true pure premium of any policy
without randomness. The frequency is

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

The severity part (`World.severity`, an `insbench.severity.SeverityWorld`) is
built after the frequency part on the same reference sample, by the same
component code with its own world streams (``sev_lin``, ``sev_nonlin``,
``sev_inter``) and the severity directions (``density`` lowers the severity),
and calibrated so that the claim-weighted mean of ``mu_true`` on ``R`` equals
``target_sev``. It does not change the frequency part: ``lambda_true``,
:math:`\beta_0` and the frequency components are the same for every value of
the severity knobs. `World.mu_true` and `World.pp_true` (``lambda_true *
mu_true``) evaluate it.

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
to building a level-2 world on 200,000 policies; the factorisation depends on
``R`` only and is shared with the shares of the severity. Building a level-2
world with its severity part takes about 0.75 s on one laptop core (0.43 s for
the frequency part alone).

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
from typing import Any, Final

import numpy as np
import pandas as pd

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
from insbench.components._features import (
    QUANTILE_LEVELS,
    additive_share,
    check_main_effect_values,
    evaluate_components,
    linear_share,
    main_effect_summary,
)
from insbench.components._numerics import (
    LOG_CLIP,
    MIN_NORMAL,
    FloatArray,
    combine,
    freeze,
    guarded_exp,
    log_mean_exp,
    moments,
    plain,
    spread,
)
from insbench.config import Knobs
from insbench.portfolio import (
    DESIGN_COLUMNS,
    DESIGN_SLICES,
    sample_exposure,
    sample_features,
    transform,
)
from insbench.rng import check_seed, world_stream
from insbench.severity import SeverityWorld, build_severity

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

# LOG_CLIP (300.0), the bound on |s * eta~|, is defined in insbench.components._numerics and
# shared with the severity; see the module docstring.

MIN_LAMBDA: Final[float] = MIN_NORMAL
"""Floor of the true frequency, the smallest positive normal float (about ``2.2e-308``)."""

COMPONENTS: Final[tuple[str, str, str]] = ("lin", "nonlin", "inter")
"""Names of the components, in the order of the knob ``weights``."""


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


def _weights(knobs: Knobs) -> dict[str, float]:
    return dict(zip(COMPONENTS, knobs.weights, strict=True))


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
        Summary statistics of the frequency on the reference sample: ``n``, ``total_exposure``,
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
    severity : SeverityWorld
        The severity part (`insbench.severity.SeverityWorld`), built on the
        same reference sample with the same knobs.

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
    >>> pp = world.pp_true(X)  # lambda_true * mu_true
    >>> round(float((exposure * pp).sum() / exposure.sum()), 6)  # target_freq * target_sev
    200.0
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
    severity: SeverityWorld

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
        for name, component in zip(COMPONENTS, (self.lin, self.nonlin, self.inter), strict=True):
            if component is not None and component.target != "frequency":
                raise ValueError(
                    f"the frequency needs frequency components; its {name} component is for "
                    f"the {component.target}"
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
        put(self, "reference", freeze(plain(self.reference)))
        if not isinstance(self.severity, SeverityWorld):
            raise TypeError(
                f"severity must be an insbench.severity.SeverityWorld, "
                f"got {type(self.severity).__name__}"
            )
        if self.severity.knobs != knobs:
            raise ValueError("the severity part of a world must have the knobs of the world")

    # --- evaluation ------------------------------------------------------------------

    def _parts(self, view: FeatureView) -> dict[str, FloatArray]:
        # Every feature of the truth is validated, also those that no present component reads.
        return evaluate_components(
            view, {"lin": self.lin, "nonlin": self.nonlin, "inter": self.inter}
        )

    def _lambda(self, view: FeatureView) -> FloatArray:
        eta = combine(self._parts(view), _weights(self.knobs)) / self.sd_eta
        return guarded_exp(self.beta_0, self.knobs.signal_strength * eta)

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
        return combine(self._parts(FeatureView(X)), _weights(self.knobs)) / self.sd_eta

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
        return self._lambda(FeatureView(X))

    def mu_true(self, X: pd.DataFrame) -> FloatArray:  # noqa: N803
        r"""Evaluate the true mean claim amount ``mu_true`` (spec §10.3).

        Parameters
        ----------
        X : pandas.DataFrame
            Features; see `lambda_true`.

        Returns
        -------
        numpy.ndarray
            float64, one value per policy, finite and strictly positive:
            :math:`\mu^0 (1 + \rho\varphi)`, the expected claim amount per
            expected claim (`insbench.severity.SeverityWorld.mu_true`).

        Raises
        ------
        TypeError, ValueError
            As `lambda_true`.

        Examples
        --------
        >>> from insbench.config import resolve_knobs
        >>> from insbench.world import build_world
        >>> world = build_world(resolve_knobs(0), dgp_seed=7, n_ref=5_000)
        >>> X, exposure = world.reference_sample()
        >>> claims = exposure * world.lambda_true(X)  # expected numbers of claims
        >>> round(float((claims * world.mu_true(X)).sum() / claims.sum()), 6)  # target_sev
        2000.0
        """
        return self.severity.mu_true(X)

    def pp_true(self, X: pd.DataFrame) -> FloatArray:  # noqa: N803
        r"""Evaluate the true pure premium ``pp_true = lambda_true * mu_true`` (spec §10.3).

        Parameters
        ----------
        X : pandas.DataFrame
            Features; see `lambda_true`.

        Returns
        -------
        numpy.ndarray
            float64, one value per policy: the expected total claim amount per
            year of exposure, :math:`\lambda\, \texttt{mu\_true}`, computed
            from the same values as `lambda_true` and `mu_true`.

        Raises
        ------
        TypeError, ValueError
            As `lambda_true`.

        Examples
        --------
        >>> from insbench.config import resolve_knobs
        >>> from insbench.world import build_world
        >>> world = build_world(resolve_knobs(1), dgp_seed=7, n_ref=5_000)
        >>> X, _ = world.reference_sample()
        >>> bool((world.pp_true(X) == world.lambda_true(X) * world.mu_true(X)).all())
        True
        """
        view = FeatureView(X)
        rate, mu = self._lambda(view), self.severity._mu_true(view)
        with np.errstate(under="ignore"):  # only far outside the range of an insurance truth
            return rate * mu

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
        raw = check_main_effect_values(feature, values)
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
            * ``reference``: summary statistics on the reference sample;
            * ``severity``: the severity part,
              `insbench.severity.SeverityWorld.to_dict`.

            Floats survive ``json.dumps`` and ``json.loads`` exactly, so the
            rebuilt world gives bit-identical frequencies and severities on the
            same machine.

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
        >>> bool((clone.mu_true(X) == world.mu_true(X)).all())
        True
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
            "reference": plain(self.reference),
            "severity": self.severity.to_dict(),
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
            A world whose `lambda_true`, `mu_true` and `pp_true` are
            bit-identical to the original's on the same machine and package
            version.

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
            knobs = Knobs.from_dict(data["knobs"])
            return cls(
                knobs=knobs,
                dgp_seed=data["dgp_seed"],
                n_ref=data["n_ref"],
                lin=None if lin is None else LinComponent.from_dict(lin),
                nonlin=None if nonlin is None else NonlinComponent.from_dict(nonlin),
                inter=None if inter is None else InterComponent.from_dict(inter),
                sd_eta=data["sd_eta"],
                beta_0=data["beta_0"],
                reference=data["reference"],
                severity=SeverityWorld.from_dict(data["severity"], knobs=knobs),
            )
        except KeyError as error:
            raise ValueError(f"the world description lacks the key {error.args[0]!r}") from None

    def __eq__(self, other: object) -> bool:
        """Two worlds are equal if their descriptions are equal."""
        if not isinstance(other, World):
            return NotImplemented
        return self.to_dict() == other.to_dict()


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
        The world, with its severity part. It does not depend on ``seed`` or
        ``n_policies``, and building it twice gives equal worlds. The
        frequency part does not depend on the severity knobs.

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
    >>> round(world.severity.reference["mean_mu_weighted"], 6)  # target_sev
    2000.0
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

    eta = combine(parts, _weights(knobs))
    _, sd_eta = spread(eta, scale=1.0, what="the linear predictor")
    unclipped = knobs.signal_strength * (eta / sd_eta)
    scaled = np.clip(unclipped, -LOG_CLIP, LOG_CLIP)
    # log of the exposure-weighted mean of exp(scaled), without overflow.
    total_exposure = float(exposure.sum())
    beta_0 = math.log(knobs.target_freq) - log_mean_exp(scaled, exposure)

    # Summary statistics. With a target frequency near the smallest float they underflow.
    with np.errstate(under="ignore"):
        rate = guarded_exp(beta_0, unclipped)
        expected = exposure * rate
        total_expected = float(expected.sum())
        # P(N = 0) = (1 + phi m)^(-1/phi) = exp(-m log1p(x) / x) with x = phi m; the ratio
        # log1p(x) / x is 1 - x / 2 to double precision below 1e-8, which keeps tiny and
        # subnormal frailty variances accurate (the power form rounds 1 + phi m to 1).
        x = knobs.frailty_var * expected
        small = x < 1e-8
        ratio = np.where(small, 1.0 - 0.5 * x, np.log1p(x) / np.where(small, 1.0, x))
        no_claim = np.exp(-expected * ratio)
        linear = linear_share(reference, eta)
        # Without inter the truth is additive by construction (see the module docstring).
        additive = additive_share(reference, eta) if "inter" in parts else 1.0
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
                for level, value in zip(
                    QUANTILE_LEVELS, np.quantile(rate, QUANTILE_LEVELS), strict=True
                )
            },
            "expected_claim_share": 1.0 - float(no_claim.mean()),
            "largest_policy_share": float(np.max(expected)) / total_expected,
            "shares": {
                "linear": linear,
                "nonlinear": additive - linear,
                "interaction": 1.0 - additive,
            },
            "main_effects": main_effect_summary(
                reference,
                lambda feature, raw: _main_effect(knobs, lin, nonlin, sd_eta, feature, raw),
            ),
            "n_clipped": int(np.count_nonzero(np.abs(unclipped) > LOG_CLIP)),
        }
    # The severity part, on the same reference sample with the claim weights e * lambda; it
    # uses its own streams, so the frequency part above does not depend on it.
    severity = build_severity(knobs, seed, reference, rate)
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
        severity=severity,
    )
