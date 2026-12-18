r"""The world: everything that ``dgp_seed`` and the knobs determine (spec §3, §5, §10.3, §12.6).

A world is built once per task and then evaluates the true annual claim
frequency, the true mean claim amount and the true pure premium of any policy
without randomness. The frequency is

.. math::

    \eta = \sum_{k \in \mathcal C:\, w_k > 0} \sqrt{w_k}\, z_k,
    \qquad
    \tilde\eta = \eta / \operatorname{sd}_R(\eta),
    \qquad
    \log \lambda = \beta_0 + s\, \tilde\eta

over the components :math:`\mathcal C` = ``lin``, ``nonlin``, ``inter``,
``vehicle_model`` and ``postcode`` (`COMBINE_ORDER`, the order in which they
are added), with the weights :math:`w_\text{lin}`, :math:`w_\text{nonlin}`,
:math:`w_\text{inter}` of the knob ``weights`` and the nominal weights
``vehicle_model_weight`` and ``postcode_weight`` of the two high-cardinality
components (`insbench.components.highcard`, `insbench.components.spatial`).
The five nominal weights sum to :math:`1 + w_\text{vm} + w_\text{pc}`
(D-084). At the presets of levels 0-2 the two new weights are 0: the
high-cardinality components are absent, and since they would be added last,
:math:`\eta`, :math:`\lambda` and every number of the world are those of v0.2,
bit for bit.

Building a world draws the reference sample ``R`` (features and exposure from
the world streams ``ref/...``, no noise features) with the portfolio samplers,
draws the parameters of the components with a positive weight from their own
world streams, standardises the components on ``R`` (orthogonalises ``inter``
to the additive functions of the features of its terms, and centres the
vehicle-model effects within the brand and the postcode field within the
region), and calibrates :math:`\beta_0` so that the exposure-weighted mean
of :math:`\lambda` on ``R`` equals ``target_freq`` (D-021). The world depends on
``dgp_seed`` and the knobs of the truth only, never on ``seed``,
``n_policies`` or the portfolio knobs; components with zero weight are not
evaluated and their streams are not used (D-024).

The severity part (`World.severity`, an `insbench.severity.SeverityWorld`) is
built after the frequency part on the same reference sample, by the same
component code with its own world streams (``sev_lin``, ``sev_nonlin``,
``sev_inter``, ``sev_highcard``, ``sev_spatial``) and the severity directions
(``density`` lowers the severity), and calibrated so that the claim-weighted
mean of ``mu_true`` on ``R`` equals ``target_sev``. It does not change the
frequency part: ``lambda_true``, :math:`\beta_0` and the frequency components
are the same for every value of the severity knobs. `World.mu_true` and
`World.pp_true` (``lambda_true * mu_true``) evaluate it.

Calendar time
-------------
Every policy has a period at risk :math:`[\tau_i, \tau_i + e_i)` in years since
2021-01-01 (`insbench.timeline`), and its truth is a period quantity (D-086,
spec §12.8): `World.lambda_period` is the expected annual frequency given the
features, the start and the exposure, `World.mu_period` the claim-weighted
mean severity over the period. `World.timeline` (a `Timeline`) holds the
calendar, the inflation :math:`r` and, for ``concept_drift`` :math:`\zeta > 0`,
the drift world (`ConceptDrift`, D-104): components ``lin``, ``nonlin`` and
``inter`` drawn again from the world streams ``drift_lin``, ``drift_nonlin``
and ``drift_inter`` with the frequency's directions (``inter`` with the base
world's terms), combined with the shared vehicle-model and postcode effects.
The log frequency then moves linearly in time,
:math:`\log\lambda(x, \tau) = a(x) + b(x)\tau` (`World.log_rate_coefficients`),
from the world above at :math:`\tau = 0` to a normalised mix of the two worlds
at the horizon, plus the level trend :math:`\kappa\zeta` per year
(`insbench.timeline.LEVEL_TREND`); ``target_freq`` and ``signal_strength`` hold
on ``R`` at both ends. Inflation multiplies ``mu_true`` by the mean price index
over the claim times of the period. `World.lambda_true`, `World.mu_true` and
`World.pp_true` stay the instantaneous truth at :math:`\tau = 0` without
inflation; with :math:`\zeta = r = 0` the period truth equals them bit for bit,
nothing of the drift world is built and no ``drift_*`` stream is used. The
base world, :math:`\beta_0`, its reference statistics and the severity part do
not depend on :math:`\zeta` or :math:`r`.

The reference sample
--------------------
``R`` does not depend on any portfolio knob: it is drawn with the fixed
`REFERENCE_DEPENDENCE` and `REFERENCE_FULL_YEAR_SHARE` (the values of the
level presets). A task with another ``dependence_strength`` or
``full_year_share`` has the same truth function; only its portfolio differs,
a covariate shift. ``target_freq`` and ``signal_strength`` then hold exactly
on ``R`` and approximately on the portfolio.

``R`` holds the ten base features and the exposure, bit for bit the same for
every knob value, and the high-cardinality columns that the truth reads
(D-084, spec §12.3): ``vehicle_model`` (stream ``ref/vehicle_model``) when
``vehicle_model_weight`` > 0 and ``postcode`` (stream ``ref/postcode``, at
``d = 1`` with ``R``'s own density position) when ``postcode_weight`` > 0. A
count whose weight is 0 adds nothing to ``R``: the column is then a redundant
feature of the portfolio, which the truth never reads. Levels of these columns
without a policy in ``R`` are allowed; every effect is the world's draw.

Weights and shares
------------------
On ``R`` every component has mean 0 and standard deviation 1, but the
components are correlated: a monotone shape in :math:`z_\text{nonlin}` has a
large linear part, and :math:`z_\text{inter}` is orthogonal only to the
additive functions of the features of its own terms, not to
:math:`z_\text{lin}`, to :math:`z_\text{nonlin}` or to functions of the other
features, which are correlated with the features of the terms. The weights are
therefore nominal and :math:`\operatorname{Var}_R(\eta)` is not their sum.
:math:`z_\text{vm}` is orthogonal on ``R`` to every function of the brand and
nearly uncorrelated with everything else, and :math:`z_\text{pc}` is
orthogonal to every function of the region and correlated with the density
only by chance, so :math:`\operatorname{Var}_R(\eta) \approx
\operatorname{Var}_R(\eta_2) + w_\text{vm} + w_\text{pc}` with :math:`\eta_2`
the base part. ``reference["shares"]`` holds what the weights do not, a
partition of the variance of :math:`\log\lambda` on ``R`` (equivalently of
:math:`\eta`) into five shares (`insbench.components._features.variance_shares`),
from least-squares fits of :math:`\eta` on ``R``, each with an intercept:

* ``linear``: the :math:`R^2` on the linear design (the 39 columns of
  `insbench.portfolio.DESIGN_COLUMNS`);
* ``nonlinear``: the :math:`R^2` on the additive class design :math:`A` of
  `insbench.ceilings.additive_class_design` (an indicator of every value of
  each integer feature, cubic B-splines with 20 interior knots of the log
  density, one-hot categorical base features) minus ``linear``: the part that
  an additive model holds and a linear one does not. The additive class
  contains the linear design, so this is not negative up to rounding;
* ``vehicle_model``: what :math:`z_\text{vm}` adds to :math:`A`, about
  :math:`w_\text{vm} / \operatorname{Var}_R(\eta)`; 0.0 without the
  component;
* ``postcode``: what :math:`z_\text{pc}` adds to :math:`A` and
  :math:`z_\text{vm}`, a little less than :math:`w_\text{pc} /
  \operatorname{Var}_R(\eta)` where :math:`A` holds a chance part of it
  through the density; 0.0 without the component;
* ``interaction``: 1 minus the :math:`R^2` on :math:`A` and the two
  high-cardinality columns, the part that neither an additive model of that
  class nor the two effects hold.

The five sum to 1 by definition. Without ``inter``, ``vehicle_model`` and
``postcode`` the truth is additive by construction; the additive :math:`R^2` is
then taken as 1 and not computed, so ``interaction`` is exactly 0 (the class
would miss at most about 1e-5 of the variance at level 1, from the smooth shape
of the density, which it approximates by its spline). With ``inter`` only
:math:`z_\text{inter}` adds something non-additive besides the two effects, and
the additive class holds more than the basis that ``inter`` is orthogonal to
(every function of the integer features, and the functions of the other
features), so ``interaction`` is at most about :math:`w_\text{inter} /
\operatorname{Var}_R(\eta)`. At levels 0-2 the three v0.2 shares are computed
by the operations of v0.2 and the two new ones are 0.0.

The additive fit uses the normal equations of the sparse design, solved by a
Cholesky factorisation with diagonal pivoting of the Gram matrix scaled to unit
diagonal that drops the columns that are linear combinations of others (pivots
below `insbench.ceilings.RANK_TOLERANCE`), as the class ceilings do; the
residual is then evaluated directly, so the :math:`R^2` is accurate to rounding
although the normal equations square the condition number. The two
high-cardinality columns are added by Frisch-Waugh-Lovell on that factor
(their residuals on :math:`A` and one projection each). It adds about 0.12 s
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
from collections.abc import Mapping, Sequence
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
    check_main_effect_values,
    evaluate_components,
    main_effect_summary,
    variance_shares,
)
from insbench.components._numerics import (
    COMBINE_ORDER,
    DRIFT_COMPONENTS,
    DRIFT_TARGET,
    HIGH_CARDINALITY_COMPONENTS,
    LOG_CLIP,
    MIN_NORMAL,
    FloatArray,
    combine,
    combine_weights,
    freeze,
    guarded_exp,
    log_mean_exp,
    moments,
    plain,
    spread,
)
from insbench.components.highcard import VehicleModelComponent, build_vehicle_model
from insbench.components.spatial import PostcodeComponent, build_postcode
from insbench.config import Knobs
from insbench.geography import (
    MAX_POSTCODES,
    MIN_POSTCODES,
)
from insbench.portfolio import (
    DESIGN_COLUMNS,
    DESIGN_SLICES,
    VEHICLE_MODEL_RANGE,
    sample_exposure,
    sample_features,
    transform,
)
from insbench.rng import check_seed, world_stream
from insbench.severity import (
    SeverityWorld,
    _check_parts,
    _check_structure,
    _Component,
    _correlation,
    _high_cardinality_from_dict,
    build_severity,
)
from insbench.timeline import (
    HORIZON,
    LEVEL_TREND,
    N_START_DAYS,
    ORIGIN,
    YEAR_DAYS,
    _check_real,
    _period,
    log_rate_coefficients,
    period_rate,
    period_severity,
)

__all__ = [
    "COMBINE_ORDER",
    "COMPONENTS",
    "DRIFT_REFERENCE_KEYS",
    "HIGH_CARDINALITY_COMPONENTS",
    "LOG_CLIP",
    "MIN_LAMBDA",
    "MIN_N_REF",
    "N_REF",
    "REFERENCE_DEPENDENCE",
    "REFERENCE_FULL_YEAR_SHARE",
    "ConceptDrift",
    "Timeline",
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
"""Names of the three base components, in the order of the knob ``weights``.

The two high-cardinality components follow them in `COMBINE_ORDER`, the order
in which the parts of the linear predictor are added (spec §12.6); their
weights are the knobs ``vehicle_model_weight`` and ``postcode_weight``.
"""

# COMBINE_ORDER (lin, nonlin, inter, vehicle_model, postcode) and HIGH_CARDINALITY_COMPONENTS
# (vehicle_model, postcode) are defined in insbench.components._numerics and shared with the
# severity.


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


def _check_count(value: object, name: str, low: int, high: int) -> int:
    """Validate a count of the reference sample: 0 (no column) or an integer in [low, high]."""
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    number = int(value)
    if number != 0 and not low <= number <= high:
        raise ValueError(f"{name} must be 0 or an integer from {low} to {high}, got {number}")
    return number


def reference_sample(
    dgp_seed: int, *, n_ref: int = N_REF, n_vehicle_models: int = 0, n_postcodes: int = 0
) -> tuple[pd.DataFrame, FloatArray]:
    """Draw the reference sample ``R`` of a world (spec §5.6, §12.3).

    Parameters
    ----------
    dgp_seed : int
        World seed.
    n_ref : int, default 200,000
        Number of reference policies. Internal: the public path always uses
        the default; tests use smaller samples. A smaller sample is a prefix
        of a larger one, high-cardinality columns included.
    n_vehicle_models : int, default 0
        0, or the size of the vehicle-model catalogue (24 to 2000): the
        sample then has the column ``vehicle_model``. A world passes its knob
        ``n_vehicle_models`` when ``vehicle_model_weight`` > 0, and 0
        otherwise.
    n_postcodes : int, default 0
        0, or the number of postcodes (200 to 5000): the sample then has the
        column ``postcode``. A world passes its knob ``n_postcodes`` when
        ``postcode_weight`` > 0, and 0 otherwise.

    Returns
    -------
    features : pandas.DataFrame
        The ten features of `insbench.portfolio.FEATURES`, drawn by
        `insbench.portfolio.sample_features` with ``dependence_strength =
        REFERENCE_DEPENDENCE`` from the world streams ``ref/<feature>``; no
        noise features and no dates. Then, in the order of ``X``,
        ``vehicle_model`` when `n_vehicle_models` > 0, drawn within each
        policy's brand by `insbench.portfolio.sample_vehicle_models` from
        ``ref/vehicle_model``, and ``postcode`` when `n_postcodes` > 0, drawn
        within each policy's region at ``d = 1`` from ``ref/postcode`` with
        the policy's own density position (the standard normal of its
        ``ref/density`` draw); the same values as
        `insbench.geography.reference_postcodes`.
    exposure : numpy.ndarray
        Exposure in years, drawn by `insbench.portfolio.sample_exposure` with
        ``full_year_share = REFERENCE_FULL_YEAR_SHARE`` from
        ``ref/exposure/full`` and ``ref/exposure/partial``.

    Raises
    ------
    TypeError
        If `dgp_seed`, `n_ref` or a count is not an integer.
    ValueError
        If `dgp_seed` is out of range, `n_ref` is below `MIN_N_REF`, or a
        count is neither 0 nor in its range.

    Notes
    -----
    The ten base columns and the exposure depend on ``dgp_seed`` and
    `n_ref` only, bit for bit the same for every count; a high-cardinality
    column depends on its count as well. No portfolio knob enters: the truth
    function of a world is the same whatever portfolio a task draws.

    Examples
    --------
    >>> from insbench.world import reference_sample
    >>> X, exposure = reference_sample(7, n_ref=2_000)
    >>> X.shape, exposure.shape
    ((2000, 10), (2000,))
    >>> wide, _ = reference_sample(7, n_ref=2_000, n_vehicle_models=400, n_postcodes=2_000)
    >>> list(wide.columns[10:]), bool(wide.iloc[:, :10].equals(X))
    (['vehicle_model', 'postcode'], True)
    """
    seed = check_seed(dgp_seed, "dgp_seed")
    size = _check_n_ref(n_ref)
    models = _check_count(n_vehicle_models, "n_vehicle_models", *VEHICLE_MODEL_RANGE)
    postcodes = _check_count(n_postcodes, "n_postcodes", MIN_POSTCODES, MAX_POSTCODES)

    def stream(name: str) -> np.random.Generator:
        return world_stream(seed, "ref", name)

    # The sampler of every portfolio, with the hc columns: vehicle_model from ref/vehicle_model
    # and, at d = 1, postcode from ref/postcode with each policy's own latent density normal Z
    # (spec §12.3, §12.5); without covariate drift. Each stream is created once, as for X.
    features = sample_features(
        stream,
        size,
        dependence_strength=REFERENCE_DEPENDENCE,
        n_vehicle_models=models,
        n_postcodes=postcodes,
    )
    exposure = sample_exposure(
        lambda name: world_stream(seed, "ref", "exposure", name),
        size,
        full_year_share=REFERENCE_FULL_YEAR_SHARE,
    )
    return features, exposure


def _reference_counts(knobs: Knobs) -> dict[str, int]:
    """Return the counts of a world's reference sample: those with a positive weight (D-084)."""
    return {
        "n_vehicle_models": knobs.n_vehicle_models if knobs.vehicle_model_weight > 0.0 else 0,
        "n_postcodes": knobs.n_postcodes if knobs.postcode_weight > 0.0 else 0,
    }


# --- calendar time and concept drift (spec §12.8, D-086, D-104, D-105) ----------------

DRIFT_REFERENCE_KEYS: Final[tuple[str, ...]] = (
    "mean_lambda_weighted_end",
    "mean_lambda_weighted_mid",
    "sd_log_lambda_mid",
    "n_clipped_end",
)
"""Keys of `ConceptDrift.reference`, the statistics of the drifting truth on ``R``."""


def _shared(knobs: Knobs) -> tuple[str, ...]:
    """Return the high-cardinality components of a world, shared by both ends of the drift."""
    weights = combine_weights(knobs)
    return tuple(name for name in HIGH_CARDINALITY_COMPONENTS if weights[name] > 0.0)


def _drift_parts(
    own: Mapping[str, FloatArray], base: Mapping[str, FloatArray], shared: tuple[str, ...]
) -> dict[str, FloatArray]:
    """Return the parts of the drift world's predictor in `COMBINE_ORDER` (spec §12.8).

    `own` holds the drift world's ``lin``, ``nonlin`` and ``inter``; the shared
    high-cardinality parts are the base world's values from `base`.
    """
    return {
        name: own[name] if name in own else base[name]
        for name in COMBINE_ORDER
        if name in own or name in shared
    }


def _mix(eta_0: FloatArray, eta_1: FloatArray, zeta: float) -> FloatArray:
    r"""Return :math:`m = (1 - \zeta)\tilde\eta_0 + \zeta\tilde\eta_1`, evaluated as written."""
    return (1.0 - zeta) * eta_0 + zeta * eta_1


def _instantaneous(intercept: FloatArray, slope: FloatArray, tau: float) -> FloatArray:
    r"""Return the instantaneous rate :math:`\lambda(x, \tau) = \exp(a + b\tau)`, floored."""
    with np.errstate(under="ignore"):
        return np.asarray(np.maximum(np.exp(intercept + slope * tau), MIN_LAMBDA), dtype=np.float64)


@dataclass(frozen=True, eq=False)
class ConceptDrift:
    r"""The concept-drift part of a world: the drift world and its constants (spec §12.8).

    With ``concept_drift`` :math:`\zeta > 0` the log frequency moves linearly in
    calendar time :math:`\tau` (years since `insbench.timeline.ORIGIN`) from the
    world's own predictor at :math:`\tau = 0` to a normalised mix with an
    independent drift world at the horizon :math:`T`, plus the level trend
    :math:`\kappa\zeta` per year:

    .. math::

        \log\lambda(x, \tau) = a(x) + b(x)\,\tau, \qquad
        a = \beta_0 + c_0, \qquad
        b = \kappa\zeta + \frac{(\beta_1 - \beta_0) + (c_1 - c_0)}{T},

    with :math:`c_0 = \operatorname{clip}(s\tilde\eta_0, \pm 300)` the scaled
    predictor of the world and :math:`c_1 = \operatorname{clip}(s
    \tilde\eta_\text{end}, \pm 300)`, :math:`\tilde\eta_\text{end} = m /
    \operatorname{sd}_R(m)`, :math:`m = (1 - \zeta)\tilde\eta_0 +
    \zeta\tilde\eta_1` and :math:`\tilde\eta_1 = \eta_1 /
    \operatorname{sd}_R(\eta_1)`. :math:`\eta_1` combines the drift world's
    components ``lin``, ``nonlin`` and ``inter`` (target ``"drift"``, streams
    ``drift_lin``, ``drift_nonlin``, ``drift_inter``; ``inter`` with the base
    world's terms) with the base world's vehicle-model and postcode
    components, which are shared, with the same weights. Build one with
    `build_world`; `World.from_dict` rebuilds it from a card.

    Parameters
    ----------
    concept_drift : float
        :math:`\zeta \in (0, 1]`, the knob ``concept_drift``.
    lin, nonlin, inter : component or None
        The drift world's components (``"target": "drift"``); ``None`` for a
        component with zero weight. ``inter`` has the base world's terms
        (`insbench.components.InterComponent.positions`).
    shared : tuple of str
        The high-cardinality components of the world (those of
        `HIGH_CARDINALITY_COMPONENTS` with a positive weight), shared by both
        ends of the drift.
    sd_eta : float
        :math:`\operatorname{sd}_R(\eta_1)`.
    rho : float
        :math:`\rho_{01} = \operatorname{corr}_R(\tilde\eta_0, \tilde\eta_1)`.
    mix_sd : float
        :math:`\operatorname{sd}_R(m)`.
    correlation_start_end : float
        :math:`c_\text{end} = \operatorname{corr}_R(\tilde\eta_0,
        \tilde\eta_\text{end})`, the correlation on ``R`` of the log
        frequencies at :math:`\tau = 0` and :math:`\tau = T`.
    beta_end : float
        :math:`\beta_1 = \log \texttt{target\_freq} - \log(\sum_R e\,
        \exp(c_1) / \sum_R e)`.
    kappa : float
        The level trend :math:`\kappa` per year at :math:`\zeta = 1`
        (`insbench.timeline.LEVEL_TREND` when built), :math:`|\kappa| \le 1`.
    reference : mapping
        Statistics on ``R`` (`DRIFT_REFERENCE_KEYS`): the exposure-weighted
        mean of the instantaneous frequency at :math:`\tau = T`
        (``mean_lambda_weighted_end``, :math:`\texttt{target\_freq}\,
        e^{\kappa\zeta T}` up to rounding) and at :math:`T/2`
        (``mean_lambda_weighted_mid``), the sd of its log at :math:`T/2`
        (``sd_log_lambda_mid``, :math:`s\sqrt{(1 + c_\text{end})/2}` where no
        clip is active) and the number of policies with :math:`|s
        \tilde\eta_\text{end}| > 300` (``n_clipped_end``).

    Raises
    ------
    TypeError, ValueError
        If a parameter is of the wrong kind or invalid.

    Examples
    --------
    >>> from dataclasses import replace
    >>> from insbench.config import resolve_knobs
    >>> from insbench.world import build_world
    >>> knobs = replace(resolve_knobs(2), concept_drift=1.0)
    >>> drift = build_world(knobs, dgp_seed=7, n_ref=5_000).timeline.concept_drift
    >>> drift.inter.target, drift.shared, drift.trend_per_year == drift.kappa
    ('drift', (), True)
    >>> -1.0 < drift.correlation_start_end < 1.0
    True
    """

    concept_drift: float
    lin: LinComponent | None
    nonlin: NonlinComponent | None
    inter: InterComponent | None
    shared: tuple[str, ...]
    sd_eta: float
    rho: float
    mix_sd: float
    correlation_start_end: float
    beta_end: float
    kappa: float
    reference: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        zeta = _check_real(self.concept_drift, "concept_drift")
        if not 0.0 < zeta <= 1.0:
            raise ValueError(f"a drift world needs concept_drift in (0, 1], got {zeta!r}")
        put(self, "concept_drift", zeta)
        for name, kind in (
            ("lin", LinComponent),
            ("nonlin", NonlinComponent),
            ("inter", InterComponent),
        ):
            component = getattr(self, name)
            if component is None:
                continue
            if not isinstance(component, kind):
                raise TypeError(
                    f"the drift {name} component must be a {kind.__name__}, "
                    f"got {type(component).__name__}"
                )
            if component.target != DRIFT_TARGET:
                raise ValueError(
                    f"the drift world needs components with the target 'drift'; its {name} "
                    f"component is for the {component.target}"
                )
        if self.lin is None and self.nonlin is None and self.inter is None:
            raise ValueError("a drift world needs at least one of lin, nonlin and inter")
        shared = tuple(self.shared)
        if shared != tuple(name for name in HIGH_CARDINALITY_COMPONENTS if name in shared):
            raise ValueError(
                f"shared must name distinct components of {HIGH_CARDINALITY_COMPONENTS} in "
                f"this order, got {shared!r}"
            )
        put(self, "shared", shared)
        for name in ("sd_eta", "rho", "mix_sd", "correlation_start_end", "beta_end", "kappa"):
            put(self, name, _check_real(getattr(self, name), name))
        if not (self.sd_eta > 0.0 and self.mix_sd > 0.0):
            raise ValueError("sd_eta and mix_sd of a drift world must be positive")
        for name in ("rho", "correlation_start_end"):
            if not -1.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} is a correlation, got {getattr(self, name)!r}")
        if not abs(self.kappa) <= 1.0:
            raise ValueError(f"kappa must satisfy |kappa| <= 1, got {self.kappa!r}")
        if not isinstance(self.reference, Mapping):
            raise TypeError(f"reference must be a mapping, got {type(self.reference).__name__}")
        put(self, "reference", freeze(plain(self.reference)))

    @property
    def trend_per_year(self) -> float:
        r"""The level trend :math:`\kappa\zeta` of the log frequency per year."""
        return self.kappa * self.concept_drift

    def _components(self) -> dict[str, _Component | None]:
        """Return the drift world's own components, ``None`` for an absent one."""
        return {"lin": self.lin, "nonlin": self.nonlin, "inter": self.inter}

    def end_predictor(
        self,
        view: FeatureView,
        base_parts: Mapping[str, FloatArray],
        eta_0: FloatArray,
        weights: Mapping[str, float],
    ) -> FloatArray:
        r"""Evaluate :math:`\tilde\eta_\text{end} = m / \operatorname{sd}_R(m)` (spec §12.8).

        Parameters
        ----------
        view : FeatureView
            The policies.
        base_parts : mapping of str to numpy.ndarray
            The base world's components on `view` (`World.components`); the
            shared high-cardinality parts are taken from here.
        eta_0 : numpy.ndarray
            The base world's :math:`\tilde\eta_0` on `view` (`World.eta`).
        weights : mapping of str to float
            The nominal weights (`insbench.components._numerics.combine_weights`).

        Returns
        -------
        numpy.ndarray
            One float64 value per policy; standard deviation 1 on ``R``.
        """
        own = evaluate_components(view, self._components())
        eta_1 = combine(_drift_parts(own, base_parts, self.shared), weights) / self.sd_eta
        return _mix(eta_0, eta_1, self.concept_drift) / self.mix_sd

    def to_dict(self) -> dict[str, Any]:
        """Describe the drift world with JSON-ready values (``world["timeline"]["concept_drift"]``).

        Returns
        -------
        dict
            ``components`` (``lin``, ``nonlin``, ``inter``: ``None`` for a zero
            weight, otherwise the component's description with ``"target":
            "drift"``; ``inter`` lists the reused whitelist positions as the
            ``index`` of its terms), ``shared``, ``sd_eta``, ``rho``,
            ``mix_sd``, ``correlation_start_end``, ``beta_end``, ``kappa``,
            ``trend_per_year`` and ``horizon_years`` (derived; ignored by
            `from_dict`, which checks ``shared`` against the knobs and
            ``horizon_years``), and ``reference``.
        """
        return {
            "components": {
                name: None if component is None else component.to_dict()
                for name, component in self._components().items()
            },
            "shared": list(self.shared),
            "sd_eta": self.sd_eta,
            "rho": self.rho,
            "mix_sd": self.mix_sd,
            "correlation_start_end": self.correlation_start_end,
            "beta_end": self.beta_end,
            "kappa": self.kappa,
            "trend_per_year": self.trend_per_year,
            "horizon_years": HORIZON,
            "reference": plain(self.reference),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, knobs: Knobs) -> "ConceptDrift":
        """Rebuild the drift world from `to_dict` output; nothing is drawn.

        Parameters
        ----------
        data : mapping
            Output of `to_dict`, possibly after a JSON round trip.
        knobs : Knobs
            The knobs of the world: ``concept_drift`` and the shared
            components come from them.

        Returns
        -------
        ConceptDrift

        Raises
        ------
        TypeError
            If `data` is not a mapping.
        ValueError
            If a key is missing or a value is invalid, ``shared`` does not name
            the high-cardinality components of `knobs`, or the description was
            written for another horizon.
        """
        if not isinstance(data, Mapping):
            raise TypeError(f"a drift description must be a mapping, got {type(data).__name__}")
        try:
            if float(data["horizon_years"]) != HORIZON:
                raise ValueError(
                    f"the drift description uses horizon_years = {data['horizon_years']!r}, "
                    f"this version of insbench uses {HORIZON!r}"
                )
            shared = _shared(knobs)
            if not isinstance(data["shared"], Sequence) or tuple(data["shared"]) != shared:
                raise ValueError(
                    f"the drift description shares {data['shared']!r}, the knobs give the "
                    f"high-cardinality components {list(shared)}"
                )
            parts = data["components"]
            lin, nonlin, inter = (parts[name] for name in DRIFT_COMPONENTS)
            return cls(
                concept_drift=knobs.concept_drift,
                lin=None if lin is None else LinComponent.from_dict(lin),
                nonlin=None if nonlin is None else NonlinComponent.from_dict(nonlin),
                inter=None if inter is None else InterComponent.from_dict(inter),
                shared=shared,
                sd_eta=data["sd_eta"],
                rho=data["rho"],
                mix_sd=data["mix_sd"],
                correlation_start_end=data["correlation_start_end"],
                beta_end=data["beta_end"],
                kappa=data["kappa"],
                reference=data["reference"],
            )
        except KeyError as error:
            raise ValueError(f"the drift description lacks the key {error.args[0]!r}") from None

    def __eq__(self, other: object) -> bool:
        """Two drift worlds are equal if their descriptions are equal."""
        if not isinstance(other, ConceptDrift):
            return NotImplemented
        return self.to_dict() == other.to_dict()


@dataclass(frozen=True, eq=False)
class Timeline:
    r"""The calendar of a world and the parts of its truth that depend on time (spec §12.8).

    Every policy has a start day :math:`k_i` (days since
    `insbench.timeline.ORIGIN`, 2021-01-01) among the
    `insbench.timeline.N_START_DAYS` days and :math:`D_i` days at risk; in
    years of `insbench.timeline.YEAR_DAYS` days its period is
    :math:`[\tau_i, \tau_i + e_i)` and ends by the horizon :math:`T`
    (`insbench.timeline.HORIZON`). The truth of a policy is the period average
    of the frequency and the claim-weighted mean severity over the period
    (`World.lambda_period`, `World.mu_period`, D-086).

    Parameters
    ----------
    concept_drift : ConceptDrift or None
        The drift world, ``None`` at ``concept_drift`` 0 (then nothing of it
        is built and the frequency does not depend on time).
    inflation : float
        The knob ``inflation`` :math:`r \in [0, 1]`: the price index is
        :math:`(1 + r)^t` with price level 1 at ``ORIGIN``.

    Examples
    --------
    >>> from insbench.config import resolve_knobs
    >>> from insbench.world import build_world
    >>> timeline = build_world(resolve_knobs(0), dgp_seed=7, n_ref=5_000).timeline
    >>> description = timeline.to_dict()
    >>> [description[key] for key in ("origin", "start_days", "year_days", "horizon_years")]
    ['2021-01-01', 1826, 365, 6.0]
    >>> description["concept_drift"], description["inflation"]
    (None, {'rate': 0.0, 'log_rate': 0.0})
    """

    concept_drift: ConceptDrift | None
    inflation: float

    def __post_init__(self) -> None:
        if self.concept_drift is not None and not isinstance(self.concept_drift, ConceptDrift):
            raise TypeError(
                f"concept_drift must be a ConceptDrift or None, "
                f"got {type(self.concept_drift).__name__}"
            )
        rate = _check_real(self.inflation, "inflation")
        if not 0.0 <= rate <= 1.0:
            raise ValueError(f"inflation must be in [0, 1], got {rate!r}")
        object.__setattr__(self, "inflation", rate)

    @property
    def log_inflation(self) -> float:
        r"""The continuous inflation rate :math:`\iota = \operatorname{log1p}(r)`."""
        return math.log1p(self.inflation)

    def to_dict(self) -> dict[str, Any]:
        r"""Describe the timeline with JSON-ready values (``world["timeline"]``, spec §12.8).

        Returns
        -------
        dict
            ``origin`` (``"2021-01-01"``), ``start_days`` (1826),
            ``year_days`` (365), ``horizon_years`` (6.0), ``concept_drift``
            (``None`` or `ConceptDrift.to_dict`) and ``inflation`` with the
            ``rate`` :math:`r` and the ``log_rate`` :math:`\iota` (derived;
            ignored by `from_dict`).
        """
        return {
            "origin": str(ORIGIN),
            "start_days": N_START_DAYS,
            "year_days": YEAR_DAYS,
            "horizon_years": HORIZON,
            "concept_drift": None if self.concept_drift is None else self.concept_drift.to_dict(),
            "inflation": {"rate": self.inflation, "log_rate": self.log_inflation},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, knobs: Knobs) -> "Timeline":
        """Rebuild the timeline from `to_dict` output against the knobs; nothing is drawn.

        Raises
        ------
        TypeError
            If `data` is not a mapping.
        ValueError
            If a key is missing or a value is invalid, or the calendar differs
            from that of this version of insbench.
        """
        if not isinstance(data, Mapping):
            raise TypeError(f"a timeline description must be a mapping, got {type(data).__name__}")
        try:
            calendar = {
                "origin": str(ORIGIN),
                "start_days": N_START_DAYS,
                "year_days": YEAR_DAYS,
                "horizon_years": HORIZON,
            }
            for key, value in calendar.items():
                if data[key] != value:
                    raise ValueError(
                        f"the timeline description uses {key} = {data[key]!r}, this version of "
                        f"insbench uses {value!r}"
                    )
            block = data["concept_drift"]
            return cls(
                concept_drift=None if block is None else ConceptDrift.from_dict(block, knobs=knobs),
                inflation=data["inflation"]["rate"],
            )
        except KeyError as error:
            raise ValueError(f"the timeline description lacks the key {error.args[0]!r}") from None

    def __eq__(self, other: object) -> bool:
        """Two timelines are equal if their descriptions are equal."""
        if not isinstance(other, Timeline):
            return NotImplemented
        return self.to_dict() == other.to_dict()


def _same_structure(
    drift: ConceptDrift,
    lin: LinComponent | None,
    nonlin: NonlinComponent | None,
    inter: InterComponent | None,
) -> bool:
    """Whether the drift world of a wide world has the base world's structure (spec §14.2.7)."""
    if drift.lin is not None and lin is not None:
        assert drift.lin.wide is not None
        assert lin.wide is not None
        if drift.lin.wide.to_dict() != lin.wide.to_dict():
            return False
    if drift.nonlin is not None and nonlin is not None:
        assert drift.nonlin.wide is not None
        assert nonlin.wide is not None
        ours, theirs = drift.nonlin.wide.to_dict(), nonlin.wide.to_dict()
        if (ours["candidate"], ours["anchors"]) != (theirs["candidate"], theirs["anchors"]):
            return False
    if drift.inter is not None and inter is not None:
        forms = [(term.to_dict().get("forms"), term.combine) for term in drift.inter.terms]
        if forms != [(term.to_dict().get("forms"), term.combine) for term in inter.terms]:
            return False
    return True


def _check_timeline(
    knobs: Knobs,
    timeline: object,
    inter: InterComponent | None,
    *,
    lin: LinComponent | None = None,
    nonlin: NonlinComponent | None = None,
) -> None:
    """Check that the timeline of a world matches its knobs and its components (spec §12.8).

    `lin`, `nonlin` and `inter` are the world's own: the drift world of a wide world must
    have their structure (spec §14.2.7).
    """
    if not isinstance(timeline, Timeline):
        raise TypeError(
            f"timeline must be an insbench.world.Timeline, got {type(timeline).__name__}"
        )
    if timeline.inflation != knobs.inflation:
        raise ValueError(
            f"the timeline has inflation {timeline.inflation!r}, the knob inflation is "
            f"{knobs.inflation!r}"
        )
    drift = timeline.concept_drift
    if (drift is None) != (knobs.concept_drift == 0.0):
        raise ValueError(
            f"a world has a drift world exactly when concept_drift > 0; concept_drift is "
            f"{knobs.concept_drift!r} and the drift world is "
            f"{'absent' if drift is None else 'present'}"
        )
    if drift is None:
        return
    if drift.concept_drift != knobs.concept_drift:
        raise ValueError(
            f"the drift world was built for concept_drift = {drift.concept_drift!r}, the knob "
            f"is {knobs.concept_drift!r}"
        )
    weights = combine_weights(knobs)
    present = {name: getattr(drift, name) is not None for name in DRIFT_COMPONENTS}
    if any(present[name] != (weights[name] > 0.0) for name in DRIFT_COMPONENTS):
        raise ValueError(
            f"the drift world has exactly the components lin, nonlin and inter with a positive "
            f"weight; weights {weights} do not match the components present {present}"
        )
    if drift.nonlin is not None and drift.nonlin.step_share != knobs.step_share:
        raise ValueError("the drift nonlin component does not match the knob step_share")
    terms = None if inter is None else (inter.order, inter.positions)
    if drift.inter is not None and (drift.inter.order, drift.inter.positions) != terms:
        raise ValueError(
            "the drift inter component must have the terms of the world's inter component "
            "(the same whitelist positions in the same order; spec §12.8)"
        )
    _check_structure(
        knobs,
        {"lin": drift.lin, "nonlin": drift.nonlin, "inter": drift.inter},
        owner="the drift world",
    )
    if knobs.world_structure == "wide" and not _same_structure(drift, lin, nonlin, inter):
        raise ValueError(
            "the drift world of a wide world must have the structure of the world: the same "
            "lin activity and level scales, nonlin candidate and anchors, and inter forms "
            "(spec §14.2.7)"
        )
    if drift.shared != _shared(knobs):
        raise ValueError(
            f"the drift world shares the high-cardinality components {_shared(knobs)} of the "
            f"knobs, got {drift.shared}"
        )


def _build_drift(
    knobs: Knobs,
    seed: int,
    reference: Reference,
    base_parts: Mapping[str, FloatArray],
    eta_0: FloatArray,
    beta_0: float,
    inter: InterComponent | None,
    *,
    lin: LinComponent | None = None,
    nonlin: NonlinComponent | None = None,
) -> ConceptDrift:
    """Build the drift world of spec §12.8 on the reference sample (only for concept_drift > 0).

    `lin`, `nonlin` and `inter` are the base world's components: the drift world of a
    wide world copies their structure (spec §14.2.7).
    """
    view = reference.view
    exposure = reference.exposure
    w_lin, w_nonlin, _ = knobs.weights
    zeta = knobs.concept_drift
    s = knobs.signal_strength
    structure = knobs.world_structure
    wide = structure == "wide"
    # The builders of the base world with the target "drift": the frequency's directions,
    # the streams drift_lin, drift_nonlin and drift_inter (D-104). A zero weight creates no
    # stream; the drift inter takes the base world's terms and selects nothing. With "wide"
    # the base world's structure is passed as `base` and copied (no new stream).
    drift_lin = None
    if w_lin > 0.0:
        drift_lin = build_lin(
            seed,
            reference,
            target=DRIFT_TARGET,
            world_structure=structure,
            base=lin if wide else None,
        )
    drift_nonlin = None
    if w_nonlin > 0.0:
        drift_nonlin = build_nonlin(
            seed,
            reference,
            knobs.step_share,
            target=DRIFT_TARGET,
            world_structure=structure,
            base=nonlin if wide else None,
        )
    drift_inter = None
    if inter is not None:
        drift_inter = build_inter(
            seed,
            reference,
            order=knobs.interaction_order,
            n_terms=knobs.n_interactions,
            target=DRIFT_TARGET,
            positions=inter.positions,
            world_structure=structure,
            base=inter if wide else None,
        )
    lin, nonlin = drift_lin, drift_nonlin
    shared = _shared(knobs)
    own = evaluate_components(view, {"lin": lin, "nonlin": nonlin, "inter": drift_inter})
    eta_1 = combine(_drift_parts(own, base_parts, shared), combine_weights(knobs))
    _, sd_1 = spread(eta_1, scale=1.0, what="the linear predictor of the drift world")
    # The same operations as ConceptDrift.end_predictor, so the values on R are those that
    # the world evaluates there.
    eta_1 = eta_1 / sd_1
    mix = _mix(eta_0, eta_1, zeta)
    _, mix_sd = spread(mix, scale=1.0, what="the mix of the world and the drift world")
    eta_end = mix / mix_sd
    unclipped = s * eta_end
    end = np.clip(unclipped, -LOG_CLIP, LOG_CLIP)
    beta_end = math.log(knobs.target_freq) - log_mean_exp(end, exposure)
    start = np.clip(s * eta_0, -LOG_CLIP, LOG_CLIP)
    intercept, slope = log_rate_coefficients(beta_0, beta_end, start, end, zeta, kappa=LEVEL_TREND)
    total_exposure = float(exposure.sum())
    with np.errstate(under="ignore"):
        rate_end = _instantaneous(intercept, slope, HORIZON)
        rate_mid = _instantaneous(intercept, slope, 0.5 * HORIZON)
        summary = {
            "mean_lambda_weighted_end": float((exposure * rate_end).sum()) / total_exposure,
            "mean_lambda_weighted_mid": float((exposure * rate_mid).sum()) / total_exposure,
            "sd_log_lambda_mid": moments(np.log(rate_mid))[1],
            "n_clipped_end": int(np.count_nonzero(np.abs(unclipped) > LOG_CLIP)),
        }
    return ConceptDrift(
        concept_drift=zeta,
        lin=lin,
        nonlin=nonlin,
        inter=drift_inter,
        shared=shared,
        sd_eta=sd_1,
        rho=_correlation(eta_0, eta_1),
        mix_sd=mix_sd,
        correlation_start_end=_correlation(eta_0, eta_end),
        beta_end=beta_end,
        kappa=LEVEL_TREND,
        reference=summary,
    )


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
    vehicle_model : insbench.components.highcard.VehicleModelComponent or None
        The vehicle-model component (spec §12.4); ``None`` when
        ``vehicle_model_weight`` is 0. Its catalogue has the knob's
        ``n_vehicle_models`` models.
    postcode : insbench.components.spatial.PostcodeComponent or None
        The postcode component (spec §12.5); ``None`` when
        ``postcode_weight`` is 0. It has the knobs' ``n_postcodes`` and
        ``spatial_range``.
    sd_eta : float
        :math:`\operatorname{sd}_R(\eta)`. Not 1 in general: ``lin`` and
        ``nonlin`` are correlated, and the nominal weights sum to :math:`1 +
        w_\text{vm} + w_\text{pc}`.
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
        small has a degenerate tail), ``shares`` (``linear``, ``nonlinear``,
        ``vehicle_model``, ``postcode`` and ``interaction``: shares of the
        variance of :math:`\log\lambda` on ``R`` measured by least squares,
        see the module docstring; each is in ``[0, 1]`` up to rounding, a
        share of an absent high-cardinality component is exactly 0.0, and
        they sum to 1 by definition),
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
    timeline : Timeline
        The calendar, the drift world (`ConceptDrift`, ``None`` at
        ``concept_drift`` 0) and the inflation (spec §12.8). The methods
        above evaluate the truth at :math:`\tau = 0` without inflation; the
        truth of a policy period is `lambda_period` and `mu_period`.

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
    vehicle_model: VehicleModelComponent | None
    postcode: PostcodeComponent | None
    sd_eta: float
    beta_0: float
    reference: Mapping[str, Any]
    severity: SeverityWorld
    timeline: Timeline

    def __post_init__(self) -> None:
        put = object.__setattr__
        knobs = _check_knobs(self.knobs)
        put(self, "dgp_seed", check_seed(self.dgp_seed, "dgp_seed"))
        put(self, "n_ref", _check_n_ref(self.n_ref))
        _check_parts(knobs, self._components(), target="frequency", owner="a world")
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
        _check_timeline(knobs, self.timeline, self.inter, lin=self.lin, nonlin=self.nonlin)

    # --- evaluation ------------------------------------------------------------------

    def _components(self) -> dict[str, _Component | None]:
        """Return the five components in `COMBINE_ORDER`, ``None`` for an absent one."""
        return {
            "lin": self.lin,
            "nonlin": self.nonlin,
            "inter": self.inter,
            "vehicle_model": self.vehicle_model,
            "postcode": self.postcode,
        }

    def _parts(self, view: FeatureView) -> dict[str, FloatArray]:
        # Every base feature of the truth is validated, also those that no present component
        # reads; a high-cardinality column is read and validated only by its component.
        return evaluate_components(view, self._components())

    def _eta(self, view: FeatureView) -> tuple[dict[str, FloatArray], FloatArray]:
        r"""Return the components and :math:`\tilde\eta_0` of the policies of `view`."""
        parts = self._parts(view)
        return parts, combine(parts, combine_weights(self.knobs)) / self.sd_eta

    def _lambda(self, view: FeatureView) -> FloatArray:
        _, eta = self._eta(view)
        return guarded_exp(self.beta_0, self.knobs.signal_strength * eta)

    def _coefficients(self, view: FeatureView) -> tuple[FloatArray, FloatArray]:
        """Return :math:`a` and :math:`b` of the policies of `view` (spec §12.8)."""
        parts, eta = self._eta(view)
        s = self.knobs.signal_strength
        start = np.clip(s * eta, -LOG_CLIP, LOG_CLIP)  # as in guarded_exp
        drift = self.timeline.concept_drift
        if drift is None:
            return self.beta_0 + start, np.zeros(view.n, dtype=np.float64)
        weights = combine_weights(self.knobs)
        end = np.clip(s * drift.end_predictor(view, parts, eta, weights), -LOG_CLIP, LOG_CLIP)
        return log_rate_coefficients(
            self.beta_0, drift.beta_end, start, end, drift.concept_drift, kappa=drift.kappa
        )

    def _period_truth(
        self, view: FeatureView, start: FloatArray, exposure: FloatArray, *, severity: bool
    ) -> tuple[FloatArray, FloatArray | None, FloatArray]:
        """Return the period frequency, the period severity (if asked) and the slopes."""
        if self.timeline.concept_drift is None:
            rate = self._lambda(view)  # no drift code runs (spec §12.8)
            slope = np.zeros(view.n, dtype=np.float64)
            drifting: FloatArray | None = None
        else:
            intercept, slope = self._coefficients(view)
            rate = period_rate(intercept, slope, start, exposure)
            drifting = slope
        mu = None
        if severity:
            mu = self.severity._mu_true(view)
            if self.timeline.inflation > 0.0:  # at r = 0, mu_true itself (spec §12.8)
                mu = period_severity(mu, start, exposure, self.timeline.inflation, drifting)
        return rate, mu, slope

    def components(self, X: pd.DataFrame) -> dict[str, FloatArray]:  # noqa: N803
        """Evaluate the components of the linear predictor.

        Parameters
        ----------
        X : pandas.DataFrame
            Features; see `lambda_true`.

        Returns
        -------
        dict of str to numpy.ndarray
            ``z_lin``, ``z_nonlin``, ``z_inter``, ``z_vm`` and ``z_pc`` under
            the keys ``"lin"``, ``"nonlin"``, ``"inter"``,
            ``"vehicle_model"`` and ``"postcode"``, in this order
            (`COMBINE_ORDER`), one float64 value per policy; a component with
            zero weight has no entry. On the reference sample each has mean 0
            and standard deviation 1. The components are correlated: a
            monotone shape in ``nonlin`` has a large linear part, and
            ``inter``, a function of the features of its terms, is orthogonal
            only to the additive functions of those features
            (`insbench.components.inter`). ``vehicle_model`` is orthogonal on
            the reference sample to every function of the brand, and
            ``postcode`` to every function of the region.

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
        return combine(self._parts(FeatureView(X)), combine_weights(self.knobs)) / self.sd_eta

    def lambda_true(self, X: pd.DataFrame) -> FloatArray:  # noqa: N803
        r"""Evaluate the true annual claim frequency :math:`\lambda`.

        Parameters
        ----------
        X : pandas.DataFrame
            Features with at least the columns ``driver_age``,
            ``licence_years``, ``bonus_malus``, ``vehicle_age``,
            ``vehicle_power``, ``density``, ``vehicle_brand``, ``fuel`` and
            ``region``; and ``vehicle_model`` when ``vehicle_model_weight``
            > 0, ``postcode`` when ``postcode_weight`` > 0. These two are
            validated against the catalogue of ``n_vehicle_models``
            (`insbench.portfolio.vehicle_model_catalogue`) and the labels of
            `insbench.geography.postcode_table` of ``n_postcodes``: a
            categorical with exactly these categories, or labels from the
            list. Whether a model belongs to the policy's brand, or a
            postcode to its region, is not checked, as ``licence_years <=
            driver_age - 18`` is not (spec §12.4, §12.5): the effect of the
            model or the postcode is used whatever the brand or the region
            says; task data are always nested. Other columns (``area``,
            ``aux_*``, a high-cardinality column whose weight is 0) are
            ignored: they never enter the truth.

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
            (`insbench.portfolio.FEATURE_RANGE`), or a categorical value
            (also of ``vehicle_model`` or ``postcode`` when they are read) is
            missing or not in its category list.

        Examples
        --------
        >>> from dataclasses import replace
        >>> from insbench.config import resolve_knobs
        >>> from insbench.world import build_world
        >>> world = build_world(resolve_knobs(0), dgp_seed=7, n_ref=5_000)
        >>> X, _ = world.reference_sample()
        >>> lam = world.lambda_true(X.head(3))
        >>> lam.shape, bool((lam > 0).all())
        ((3,), True)

        With a vehicle-model effect the column ``vehicle_model`` is required:

        >>> knobs = replace(resolve_knobs(0), n_vehicle_models=400, vehicle_model_weight=0.2)
        >>> world = build_world(knobs, dgp_seed=7, n_ref=5_000)
        >>> X, _ = world.reference_sample()
        >>> list(X.columns[-2:])
        ['area', 'vehicle_model']
        >>> world.lambda_true(X.drop(columns="vehicle_model"))
        Traceback (most recent call last):
        ...
        ValueError: X lacks the columns ['vehicle_model'] needed by the truth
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

    # --- the truth of a policy period (spec §12.8, D-086) ------------------------------

    def _period(
        self,
        X: pd.DataFrame,  # noqa: N803
        start: Any,
        exposure: Any,
    ) -> tuple[FeatureView, FloatArray, FloatArray]:
        view = FeatureView(X)
        tau, years = _period(start, exposure, view.n, "X")
        return view, tau, years

    def log_rate_coefficients(self, X: pd.DataFrame) -> tuple[FloatArray, FloatArray]:  # noqa: N803
        r"""Evaluate :math:`a(x)` and :math:`b(x)` of :math:`\log\lambda(x, \tau) = a + b\tau`.

        Internal (spec §12.8): the instantaneous log frequency of a policy at
        calendar time :math:`\tau` (years since `insbench.timeline.ORIGIN`),
        for :math:`\tau \in [0, T]`. The claim times and the frozen-time
        oracle of spec §12.12 use them.

        Parameters
        ----------
        X : pandas.DataFrame
            Features; see `lambda_true`.

        Returns
        -------
        a, b : numpy.ndarray
            float64, one value per policy. :math:`a = \beta_0 +
            \operatorname{clip}(s\tilde\eta_0, \pm 300)`, so
            :math:`\max(e^a, \texttt{MIN\_LAMBDA})` is `lambda_true`;
            :math:`b = \kappa\zeta + ((\beta_1 - \beta_0) + (c_1 - c_0)) / T`
            with the drift world (`ConceptDrift`), and exactly 0 at
            ``concept_drift`` 0.

        Raises
        ------
        TypeError, ValueError
            As `lambda_true`.

        Examples
        --------
        >>> import numpy as np
        >>> from dataclasses import replace
        >>> from insbench.config import resolve_knobs
        >>> from insbench.world import build_world
        >>> knobs = replace(resolve_knobs(1), concept_drift=0.5)
        >>> world = build_world(knobs, dgp_seed=7, n_ref=5_000)
        >>> X, _ = world.reference_sample()
        >>> a, b = world.log_rate_coefficients(X)
        >>> bool((np.maximum(np.exp(a), 2.0**-1022) == world.lambda_true(X)).all())
        True
        """
        return self._coefficients(FeatureView(X))

    def lambda_period(
        self,
        X: pd.DataFrame,  # noqa: N803
        start: Any,
        exposure: Any,
    ) -> FloatArray:
        r"""Evaluate the true annual frequency of each policy over its period (spec §12.8).

        Internal. The expected annual number of claims given the features, the
        start and the exposure (D-086): the mean of the instantaneous rate
        :math:`\exp(a_i + b_i\tau)` over the period :math:`[\tau_i, \tau_i +
        e_i)`,

        .. math::

            \lambda_{\text{true},i} = \exp(a_i + b_i\tau_i)\, \phi(b_i e_i),

        computed as :math:`\max(\exp L_i, \texttt{MIN\_LAMBDA})` with
        :math:`L_i = (a_i + b_i\tau_i) + \log\phi(b_i e_i)`
        (`insbench.timeline.period_rate`). At ``concept_drift`` 0 no drift
        code runs and the result is `lambda_true` bit for bit, whatever the
        period. A task passes :math:`\tau_i = k_i / 365` and :math:`e_i =
        D_i / 365`; the frozen-time oracle of spec §12.12 passes the mean start
        time :math:`\bar\tau` of the training part as a scalar `start`.

        Parameters
        ----------
        X : pandas.DataFrame
            Features; see `lambda_true`.
        start : array-like or float
            :math:`\tau_i`, the start in years since
            `insbench.timeline.ORIGIN`: finite and >= 0, one per row of `X`,
            or one value for every row.
        exposure : array-like
            :math:`e_i` in years, one per row of `X`, in ``(0, 1]``, with
            ``start + exposure <= T (1 + 1e-12)``, :math:`T` =
            `insbench.timeline.HORIZON`.

        Returns
        -------
        numpy.ndarray
            float64, one value per policy, finite and strictly positive.

        Raises
        ------
        TypeError
            If `X` is not a DataFrame or a value is not numeric.
        ValueError
            If the period is invalid (non-finite, a wrong length, ``start <
            0``, ``exposure`` outside ``(0, 1]`` or a period that ends after
            the horizon), or as `lambda_true`.

        Examples
        --------
        >>> import numpy as np
        >>> from dataclasses import replace
        >>> from insbench.config import resolve_knobs
        >>> from insbench.world import build_world
        >>> knobs = replace(resolve_knobs(0), concept_drift=1.0)
        >>> world = build_world(knobs, dgp_seed=7, n_ref=5_000)
        >>> X, exposure = world.reference_sample()
        >>> late = world.lambda_period(X, 5.0, exposure)  # periods starting in 2026
        >>> bool(abs(np.average(late, weights=exposure) / 0.1 - 1) > 0.1)  # the level trend
        True
        >>> early = world.lambda_period(X, np.zeros(len(X)), np.full(len(X), 1e-9))
        >>> bool(np.allclose(early, world.lambda_true(X), rtol=1e-6))  # the rate at 0
        True
        """
        view, tau, years = self._period(X, start, exposure)
        rate, _, _ = self._period_truth(view, tau, years, severity=False)
        return rate

    def mu_period(
        self,
        X: pd.DataFrame,  # noqa: N803
        start: Any,
        exposure: Any,
    ) -> FloatArray:
        r"""Evaluate the true mean claim amount of each policy over its period (spec §12.8).

        Internal. The claim-weighted mean severity over the period (D-086):
        with ``inflation`` :math:`r > 0` the amounts carry the price index
        :math:`(1 + r)^t` at their claim times, whose density on the period is
        :math:`\propto e^{b_i\tau}`, so

        .. math::

            \texttt{mu\_true}_i = \big(\mu^0_i (1 + \rho\varphi)\big)\cdot F_i,
            \qquad
            F_i = \exp(\iota\tau_i)\cdot
                \frac{\phi\big((b_i + \iota) e_i\big)}{\phi(b_i e_i)},

        :math:`\iota = \operatorname{log1p}(r)` and :math:`b_i = 0` at
        ``concept_drift`` 0 (`insbench.timeline.period_severity`). At
        :math:`r = 0` the result is `mu_true` bit for bit, whatever the period
        and ``concept_drift``.

        Parameters
        ----------
        X : pandas.DataFrame
            Features; see `lambda_true`.
        start, exposure
            The periods, as in `lambda_period`.

        Returns
        -------
        numpy.ndarray
            float64, one value per policy, finite and strictly positive.

        Raises
        ------
        TypeError, ValueError
            As `lambda_period`.

        Examples
        --------
        >>> import numpy as np
        >>> from dataclasses import replace
        >>> from insbench.config import resolve_knobs
        >>> from insbench.world import build_world
        >>> world = build_world(replace(resolve_knobs(0), inflation=0.1), dgp_seed=7, n_ref=5_000)
        >>> X, _ = world.reference_sample()
        >>> X = X.head(2)
        >>> ratio = world.mu_period(X, [0.0, 2.0], [1.0, 1.0]) / world.mu_true(X)
        >>> ratio.round(6).tolist()  # exp(iota tau) phi(iota e)
        [1.049206, 1.269539]
        """
        view, tau, years = self._period(X, start, exposure)
        mu = self.severity._mu_true(view)
        if self.timeline.inflation == 0.0:
            return mu
        slope = None if self.timeline.concept_drift is None else self._coefficients(view)[1]
        return period_severity(mu, tau, years, self.timeline.inflation, slope)

    def period_truth(
        self,
        X: pd.DataFrame,  # noqa: N803
        start: Any,
        exposure: Any,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        r"""Evaluate `lambda_period`, `mu_period` and the slopes :math:`b` in one pass.

        Internal: what a task needs (spec §12.3, steps 7, 9 and 10), with the
        features read and the components evaluated once.

        Parameters
        ----------
        X : pandas.DataFrame
            Features; see `lambda_true`.
        start, exposure
            The periods, as in `lambda_period`.

        Returns
        -------
        lambda_true, mu_true, slope : numpy.ndarray
            float64, one value per policy: bit for bit `lambda_period`,
            `mu_period` and the :math:`b` of `log_rate_coefficients` (zeros
            at ``concept_drift`` 0). ``pp_true`` is ``lambda_true * mu_true``.

        Raises
        ------
        TypeError, ValueError
            As `lambda_period`.

        Examples
        --------
        >>> from dataclasses import replace
        >>> from insbench.config import resolve_knobs
        >>> from insbench.world import build_world
        >>> knobs = replace(resolve_knobs(1), concept_drift=1.0, inflation=0.05)
        >>> world = build_world(knobs, dgp_seed=7, n_ref=5_000)
        >>> X, exposure = world.reference_sample()
        >>> lam, mu, slope = world.period_truth(X, 1.5, exposure)
        >>> bool((lam == world.lambda_period(X, 1.5, exposure)).all())
        True
        >>> bool((mu == world.mu_period(X, 1.5, exposure)).all())
        True
        >>> bool((slope == world.log_rate_coefficients(X)[1]).all())
        True
        """
        view, tau, years = self._period(X, start, exposure)
        rate, mu, slope = self._period_truth(view, tau, years, severity=True)
        assert mu is not None
        return rate, mu, slope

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
                    + \frac{s}{\operatorname{sd}_R \eta}
                    \sum_{k \ne \text{lin}} \sqrt{w_k}\, z_k(x),

            the sum over ``nonlin``, ``inter``, ``vehicle_model`` and
            ``postcode``. With ``w_lin = 1`` and no high-cardinality component
            this is the whole truth: ``log(lambda) = linear_design(X)[0] @
            coefficients``, the values a correctly specified Poisson GLM
            estimates. Otherwise the slopes and level effects are those of the
            ``lin`` component alone, scaled by :math:`\sqrt{w_\text{lin}}`
            and by :math:`s / \operatorname{sd}_R \eta` of this world (zero
            when ``w_lin = 0``), and the intercept is the constant of that
            decomposition (spec §12.6). They are not the log-linear part of the
            truth: ``nonlin`` has a linear part of its own (a monotone shape
            is largely linear), and none of them is a quantity a GLM
            estimates.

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
            Features of the ``n_ref`` reference policies: the ten base
            features, then ``vehicle_model`` when ``vehicle_model_weight`` >
            0 and ``postcode`` when ``postcode_weight`` > 0 (a count whose
            weight is 0 adds no column).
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
        return reference_sample(self.dgp_seed, n_ref=self.n_ref, **_reference_counts(self.knobs))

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
            on it, and the vehicle-model and postcode effects depend on the
            model and the postcode alone, so two policies that differ only in
            `feature` differ by exactly this much in :math:`\log\lambda`,
            whatever their other features. With these effects
            :math:`\operatorname{sd}_R(\eta)` is larger, so the main effects
            shrink by :math:`\operatorname{sd}_R(\eta_2) /
            \operatorname{sd}_R(\eta)` against the world without them
            (spec §12.6). If `feature` is in a term, the interaction adds a part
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

        In a world with ``world_structure = "wide"`` (spec §14.2.9) the
        direction of the main effect is guaranteed for ``driver_age`` (down to
        a minimum, then up) and ``bonus_malus`` (non-decreasing) only; any
        other feature may have no effect. Every active monotone shape still
        has its class and every active ``lin`` coefficient its sign; an
        inactive feature has a zero effect.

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
            * ``components``: ``lin``, ``nonlin``, ``inter``,
              ``vehicle_model`` and ``postcode``, in this order, each ``None``
              for a zero weight or the component's ``to_dict()``: coefficients
              and level effects, knots and spline coefficients, shape and step
              parameters, interaction terms with their weights and categorical
              scores, the model draws with their brand means and the postcode
              field with its region means (the blocks of spec §12.4 and §12.5,
              with ``"target": "frequency"``), and every normalisation and
              residualisation constant;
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
                name: None if component is None else component.to_dict()
                for name, component in self._components().items()
            },
            "timeline": self.timeline.to_dict(),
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

        Notes
        -----
        Nothing is drawn: the vehicle-model draws and the postcode fields are
        read from the description, and the components recompute their values
        from them with the operations of `build_world`.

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
            lin, nonlin, inter, vm, pc = (parts[name] for name in COMBINE_ORDER)
            knobs = Knobs.from_dict(data["knobs"])
            vehicle_model, postcode = _high_cardinality_from_dict(vm, pc, knobs)
            return cls(
                knobs=knobs,
                dgp_seed=data["dgp_seed"],
                n_ref=data["n_ref"],
                lin=None if lin is None else LinComponent.from_dict(lin),
                nonlin=None if nonlin is None else NonlinComponent.from_dict(nonlin),
                inter=None if inter is None else InterComponent.from_dict(inter),
                vehicle_model=vehicle_model,
                postcode=postcode,
                sd_eta=data["sd_eta"],
                beta_0=data["beta_0"],
                reference=data["reference"],
                severity=SeverityWorld.from_dict(data["severity"], knobs=knobs),
                timeline=Timeline.from_dict(data["timeline"], knobs=knobs),
            )
        except KeyError as error:
            raise ValueError(f"the world description lacks the key {error.args[0]!r}") from None

    def __eq__(self, other: object) -> bool:
        """Two worlds are equal if their descriptions are equal."""
        if not isinstance(other, World):
            return NotImplemented
        return self.to_dict() == other.to_dict()


def build_world(knobs: Knobs, dgp_seed: int, *, n_ref: int = N_REF) -> World:
    r"""Build the world of a task from its knobs and ``dgp_seed``.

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
        categorical base feature or a region is missing, a function has
        (near) zero variance, or a least-squares problem is ill-conditioned;
        or the torus covariance of the postcode field is not positive enough
        (spec §12.5). This does not happen with the default reference sample
        and valid knobs; it is an internal error.

    Notes
    -----
    The components are built in `COMBINE_ORDER`, each only at a positive
    weight and each from its own world streams: ``lin``, ``nonlin``,
    ``inter``, then ``highcard/vehicle_model/b01`` ... ``b12`` and
    ``spatial/field``; the severity part follows with the ``sev_`` streams.
    A high-cardinality count whose weight is 0 creates no stream and adds no
    column to the reference sample (D-024). With ``concept_drift`` > 0 the
    drift world (`ConceptDrift`) is built last, from ``drift_lin``,
    ``drift_nonlin`` and ``drift_inter/term_<kk>`` (the base world's terms;
    no selection is drawn); it changes nothing built before it. At
    ``concept_drift`` 0 no ``drift_*`` stream is used.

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
    (['linear', 'nonlinear', 'vehicle_model', 'postcode', 'interaction'], 0.0)
    >>> world == build_world(resolve_knobs(1), dgp_seed=7)
    True
    >>> round(world.severity.reference["mean_mu_weighted"], 6)  # target_sev
    2000.0

    With vehicle-model and postcode effects (the knobs of the level-3
    preset), each holds a share of the variance close to its nominal weight
    over :math:`\operatorname{Var}_R(\eta)`:

    >>> from dataclasses import replace
    >>> hc = {"n_vehicle_models": 400, "vehicle_model_weight": 0.15,
    ...       "n_postcodes": 2000, "postcode_weight": 0.15}
    >>> world = build_world(replace(resolve_knobs(2), **hc), dgp_seed=7, n_ref=20_000)
    >>> shares = world.reference["shares"]
    >>> [0.05 < shares[name] < 0.15 for name in ("vehicle_model", "postcode")]
    [True, True]
    >>> round(sum(shares.values()), 12), sorted(world.components(world.reference_sample()[0]))
    (1.0, ['inter', 'lin', 'nonlin', 'postcode', 'vehicle_model'])
    """
    knobs = _check_knobs(knobs)
    seed = check_seed(dgp_seed, "dgp_seed")
    features, exposure = reference_sample(seed, n_ref=n_ref, **_reference_counts(knobs))
    reference = Reference(features, exposure)
    view = reference.view
    w_lin, w_nonlin, w_inter = knobs.weights

    parts: dict[str, FloatArray] = {}
    lin = nonlin = inter = None
    # The knob world_structure picks the family of the structure (spec §14.2); with
    # "narrow" every call is that of v0.4, bit for bit.
    structure = knobs.world_structure
    if w_lin > 0.0:
        lin = build_lin(seed, reference, world_structure=structure)
        parts["lin"] = lin(view)
    if w_nonlin > 0.0:
        nonlin = build_nonlin(seed, reference, knobs.step_share, world_structure=structure)
        parts["nonlin"] = nonlin(view)
    if w_inter > 0.0:
        inter = build_inter(
            seed,
            reference,
            order=knobs.interaction_order,
            n_terms=knobs.n_interactions,
            world_structure=structure,
        )
        parts["inter"] = inter(view)
    # The high-cardinality parts come after inter (spec §12.6): without them eta is the sum
    # of v0.2, bit for bit.
    vehicle_model = postcode = None
    if knobs.vehicle_model_weight > 0.0:
        vehicle_model = build_vehicle_model(seed, reference, knobs.n_vehicle_models)
        parts["vehicle_model"] = vehicle_model(view)
    if knobs.postcode_weight > 0.0:
        postcode = build_postcode(
            seed, reference, n_postcodes=knobs.n_postcodes, spatial_range=knobs.spatial_range
        )
        parts["postcode"] = postcode(view)

    eta = combine(parts, combine_weights(knobs))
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
        # Without inter, vehicle_model and postcode the truth is additive by construction
        # (see the module docstring).
        shares = variance_shares(
            reference,
            eta,
            interaction="inter" in parts,
            high_cardinality={
                name: parts[name] for name in HIGH_CARDINALITY_COMPONENTS if name in parts
            },
        )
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
            "shares": shares,
            "main_effects": main_effect_summary(
                reference,
                lambda feature, raw: _main_effect(knobs, lin, nonlin, sd_eta, feature, raw),
            ),
            "n_clipped": int(np.count_nonzero(np.abs(unclipped) > LOG_CLIP)),
        }
    # The severity part, on the same reference sample with the claim weights e * lambda; it
    # uses its own streams, so the frequency part above does not depend on it.
    severity = build_severity(knobs, seed, reference, rate)
    # The drift world, only for concept_drift > 0 (D-024): its own streams, so nothing above
    # depends on it (spec §12.3, step 2).
    drift = None
    if knobs.concept_drift > 0.0:
        drift = _build_drift(
            knobs, seed, reference, parts, eta / sd_eta, beta_0, inter, lin=lin, nonlin=nonlin
        )
    return World(
        knobs=knobs,
        dgp_seed=seed,
        n_ref=reference.n,
        lin=lin,
        nonlin=nonlin,
        inter=inter,
        vehicle_model=vehicle_model,
        postcode=postcode,
        sd_eta=sd_eta,
        beta_0=beta_0,
        reference=summary,
        severity=severity,
        timeline=Timeline(concept_drift=drift, inflation=knobs.inflation),
    )
