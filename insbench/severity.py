r"""The true severity: the mean claim amount as a function of the features (spec §10.3, §12.6).

The severity part of a world is built like the frequency part
(`insbench.world`), on the same reference sample ``R``, with its own world
streams (``sev_lin``, ``sev_nonlin``, ``sev_inter``, ``sev_highcard``,
``sev_spatial``) and the severity directions: those of the frequency except
``density``, which lowers the severity (D-065). The level's ``weights``,
``step_share``, ``n_interactions`` and ``interaction_order`` apply to both
parts, and so do ``vehicle_model_weight`` and ``postcode_weight`` (D-108): the
severity's vehicle-model effects and postcode field are drawn independently of
the frequency's and built the same way, without a direction, so they add no
correlation between :math:`\log\lambda` and :math:`\log\mu`.

.. math::

    \eta^\text{sev} = \sum_{k \in \mathcal C:\, w_k > 0} \sqrt{w_k}\, z^\text{sev}_k,
    \qquad
    \tilde\eta^\text{sev} = \eta^\text{sev} / \operatorname{sd}_R(\eta^\text{sev}),
    \qquad
    \log \mu^0 = \gamma_0 + s_\text{sev}\, \tilde\eta^\text{sev}

with the guards of the frequency (`insbench.components._numerics.guarded_exp`:
a clip of :math:`s_\text{sev}\tilde\eta^\text{sev}` to :math:`\pm 300` and a
floor at the smallest normal float), and

.. math::

    \texttt{mu\_true} = \mu^0\, (1 + \rho\varphi),
    \qquad
    \texttt{pp\_true} = \lambda\, \texttt{mu\_true},

where :math:`\rho` is ``freq_sev_dependence`` and :math:`\varphi` the frailty
variance as the counts use it (`insbench.claims.dependence_factor`). A claim
of a policy has the expected amount :math:`\mu^0 \mathbb E[g]` given its
frailty, and claims arrive at a rate proportional to the frailty, so
``mu_true`` is the mean amount per expected claim, what a severity model
fitted on claims estimates (spec §10.4).

Calibration
-----------
:math:`\gamma_0` is chosen in closed form so that the claim-weighted mean of
``mu_true`` on ``R`` (weights :math:`e\lambda`, the expected number of
claims) equals ``target_sev``:

.. math::

    \gamma_0 = \log(\texttt{target\_sev}) - \log(1 + \rho\varphi)
    - \log \frac{\sum_R e\lambda\, \exp(s_\text{sev}\tilde\eta^\text{sev})}{\sum_R e\lambda},

with the logarithm of the sum shifted by its largest term
(`insbench.components._numerics.log_mean_exp`), as for :math:`\beta_0`. The
exposure-weighted mean of ``pp_true`` on ``R`` is then ``target_freq *
target_sev``, both up to rounding.

The world depends on ``dgp_seed`` and the knobs only, never on ``seed`` or
``n_policies``. The severity knobs (``target_sev``, ``sev_signal_strength``,
``freq_sev_dependence`` and, through :math:`\varphi`, ``frailty_var``) change
the severity part and nothing of the frequency part; ``severity_family``,
``tail_prob`` and ``tail_alpha`` change only the constants of the claim-size
distribution that the severity part records (`insbench.claims`).
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, TypeAlias

import numpy as np
import pandas as pd

from insbench import claims
from insbench.components import (
    FeatureView,
    InterComponent,
    LinComponent,
    NonlinComponent,
    Reference,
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
from insbench.portfolio import DESIGN_COLUMNS, DESIGN_SLICES, transform
from insbench.rng import check_seed

__all__ = ["CONSTANT_RTOL", "MIN_MU", "SeverityWorld", "build_severity"]

MIN_MU: Final[float] = MIN_NORMAL
r"""Floor of :math:`\mu^0`, the smallest positive normal float (about ``2.2e-308``).

Not reachable with valid knobs: :math:`\log\mu^0 \ge -616` because
``target_sev`` is at least ``1e-6`` and :math:`|s_\text{sev}\tilde\eta^\text{sev}|`
is clipped at 300.
"""

CONSTANT_RTOL: Final[float] = 1e-12
r"""Relative tolerance of the claim-size constants that depend on special functions.

`SeverityWorld` checks that a stored ``tail_threshold``, ``tail_normaliser`` and
``theta_moment`` agree with the values `insbench.claims` computes from the knobs
to this relative tolerance, not exactly: ``scipy.special`` may differ in the last
bits between versions and platforms, and the claims are drawn with the values
computed where they are drawn. ``dependence_factor`` (:math:`1 + \rho\varphi`,
IEEE arithmetic) and the body constants must match exactly.
"""

_TARGET: Final[str] = "severity"

_Component: TypeAlias = (
    LinComponent | NonlinComponent | InterComponent | VehicleModelComponent | PostcodeComponent
)


def _check_knobs(knobs: object) -> Knobs:
    if not isinstance(knobs, Knobs):
        raise TypeError(
            f"knobs must be an insbench.config.Knobs (see resolve_knobs), "
            f"got {type(knobs).__name__}"
        )
    return knobs


def _structure_of(component: object) -> str | None:
    """Return the family that drew a ``lin``, ``nonlin`` or ``inter`` component, else ``None``."""
    if isinstance(component, LinComponent | NonlinComponent):
        return "narrow" if component.wide is None else "wide"
    if isinstance(component, InterComponent):
        return "wide" if component.pairs == "wide" else "narrow"
    return None


def _check_structure(knobs: Knobs, components: Mapping[str, object], *, owner: str) -> None:
    """Check that ``lin``, ``nonlin`` and ``inter`` were drawn by the knob's family (spec §14.2).

    A wide ``lin`` or ``nonlin`` component carries its structure (``wide``), a wide
    ``inter`` component the pair list ``"wide"``; a narrow one neither. Shared by the
    frequency and severity parts and the drift world (`insbench.world`).
    """
    wrong = [
        name
        for name, component in components.items()
        if (family := _structure_of(component)) is not None and family != knobs.world_structure
    ]
    if wrong:
        raise ValueError(
            f"{owner} has world_structure {knobs.world_structure!r}, but its components "
            f"{wrong} were drawn by the other family"
        )


def _check_parts(
    knobs: Knobs, components: Mapping[str, _Component | None], *, target: str, owner: str
) -> None:
    """Check that the components of a frequency or severity part match the knobs (spec §12.6).

    `components` has the five names of `COMBINE_ORDER`. A component is present iff its
    weight is positive, has the `target`, and a high-cardinality component has the size
    (and the range) of the knobs. Shared by `insbench.world.World` (``owner`` "a world")
    and `SeverityWorld` (``owner`` "the severity").
    """
    weights = combine_weights(knobs)
    present = {name: components[name] is not None for name in COMBINE_ORDER}
    if any(present[name] != (weights[name] > 0.0) for name in COMBINE_ORDER):
        raise ValueError(
            f"{owner} has exactly the components with a positive weight; weights {weights} "
            f"do not match the components present {present}"
        )
    classes = (VehicleModelComponent, PostcodeComponent)
    for name, kind in zip(HIGH_CARDINALITY_COMPONENTS, classes, strict=True):
        component = components[name]
        if component is not None and not isinstance(component, kind):
            raise TypeError(
                f"the {name} component must be a {kind.__module__}.{kind.__name__}, "
                f"got {type(component).__name__}"
            )
    for name, part in components.items():
        if part is not None and part.target != target:
            raise ValueError(
                f"the {target} needs {target} components; its {name} component is for the "
                f"{part.target}"
            )
    _check_structure(knobs, components, owner=owner)
    vehicle_model, postcode = components["vehicle_model"], components["postcode"]
    if (
        isinstance(vehicle_model, VehicleModelComponent)
        and vehicle_model.n_vehicle_models != knobs.n_vehicle_models
    ):
        raise ValueError(
            f"the vehicle_model component has {vehicle_model.n_vehicle_models} models, the "
            f"knob n_vehicle_models is {knobs.n_vehicle_models}"
        )
    if isinstance(postcode, PostcodeComponent) and (
        postcode.n_postcodes,
        postcode.spatial_range,
    ) != (knobs.n_postcodes, knobs.spatial_range):
        raise ValueError(
            f"the postcode component has n_postcodes = {postcode.n_postcodes} and "
            f"spatial_range = {postcode.spatial_range!r}, the knobs "
            f"{knobs.n_postcodes} and {knobs.spatial_range!r}"
        )


def _high_cardinality_from_dict(
    vehicle_model: Any, postcode: Any, knobs: Knobs
) -> tuple[VehicleModelComponent | None, PostcodeComponent | None]:
    """Rebuild the high-cardinality blocks of a description against the knobs (no draws)."""
    return (
        None
        if vehicle_model is None
        else VehicleModelComponent.from_dict(
            vehicle_model, n_vehicle_models=knobs.n_vehicle_models
        ),
        None
        if postcode is None
        else PostcodeComponent.from_dict(
            postcode, n_postcodes=knobs.n_postcodes, spatial_range=knobs.spatial_range
        ),
    )


def _main_effect(
    knobs: Knobs,
    lin: LinComponent | None,
    nonlin: NonlinComponent | None,
    sd_eta: float,
    feature: str,
    raw: FloatArray,
) -> FloatArray:
    """Return the ``lin`` and ``nonlin`` terms of a feature in ``log(mu)``, plus a constant."""
    t = transform(feature, raw)
    out = np.zeros(len(raw), dtype=np.float64)
    if lin is not None:
        slope = float(lin.design_coefficients()[DESIGN_SLICES[feature].start])
        out += math.sqrt(knobs.w_lin) * slope * t
    if nonlin is not None:
        out += math.sqrt(knobs.w_nonlin) * nonlin.main_effect(feature, raw, t)
    return np.asarray((knobs.sev_signal_strength / sd_eta) * out, dtype=np.float64)


def _close(value: float, expected: float) -> bool:
    return math.isclose(value, expected, rel_tol=CONSTANT_RTOL, abs_tol=0.0)


@dataclass(frozen=True, eq=False)
class SeverityWorld:
    r"""The severity part of a world: the true mean claim amount as a function of the features.

    Built by `build_severity` (through `insbench.world.build_world`) and held
    by `insbench.world.World` as ``world.severity``; rebuilt from a card with
    `from_dict`. It evaluates ``mu_true`` for any policy without randomness
    and records the constants of the claim-size distribution (spec §10.4).

    Parameters
    ----------
    knobs : Knobs
        The resolved knobs of the world.
    lin, nonlin, inter : component or None
        The severity components (target ``"severity"``); ``None`` for a
        component with zero weight.
    vehicle_model : insbench.components.highcard.VehicleModelComponent or None
        The severity's vehicle-model component (target ``"severity"``, draws
        from ``sev_highcard``, independent of the frequency's); ``None`` when
        ``vehicle_model_weight`` is 0.
    postcode : insbench.components.spatial.PostcodeComponent or None
        The severity's postcode component (an independent field from
        ``sev_spatial``); ``None`` when ``postcode_weight`` is 0.
    sd_eta : float
        :math:`\operatorname{sd}_R(\eta^\text{sev})`.
    gamma_0 : float
        The intercept :math:`\gamma_0` of :math:`\log\mu^0`.
    gamma_shape, lognormal_sigma : float
        The body constants `insbench.claims.GAMMA_SHAPE` and
        `insbench.claims.LOGNORMAL_SIGMA` (both bodies have mean 1 and
        coefficient of variation 1).
    tail_threshold : float or None
        :math:`x_m = Q_B(1 - p)`, the start of the Pareto tail before
        normalisation (`insbench.claims.tail_threshold`); ``None`` when
        ``tail_prob`` is 0.
    tail_normaliser : float
        :math:`m`, the mean of the spliced claim size over the :math:`2^{52}`
        equally likely keys, the distribution that is sampled
        (`insbench.claims.tail_normaliser`); 1.0 without tail.
    theta_moment : float
        :math:`\mathbb E[\Theta^\rho]` (`insbench.claims.theta_moment`); 1.0
        when :math:`\varphi = 0` or :math:`\rho = 0`.
    dependence_factor : float
        :math:`1 + \rho\varphi` (`insbench.claims.dependence_factor`), the
        factor from :math:`\mu^0` to ``mu_true``.
    reference : mapping
        Summary statistics on the reference sample (spec §10.3):
        ``mean_mu_weighted`` (claim-weighted mean of ``mu_true``, equal to
        ``target_sev``), ``mean_mu``, ``sd_log_mu`` (equal to
        ``sev_signal_strength``), ``min_mu``, ``max_mu``, ``mu_quantiles``
        (1, 25, 50, 75 and 99 %), ``mean_pp_weighted`` (exposure-weighted mean
        of ``pp_true``, equal to ``target_freq * target_sev``),
        ``corr_log_lambda_log_mu`` (Pearson correlation of :math:`\log\lambda`
        and :math:`\log\mu` over ``R``; 0.0 when either is constant on ``R``),
        ``shares`` (the five keys of the frequency, for :math:`\eta^\text{sev}`
        with :math:`z^\text{sev}_\text{vm}` and :math:`z^\text{sev}_\text{pc}`)
        and ``main_effects`` (as for the frequency, for :math:`\log\mu` and
        with the severity directions) and ``n_clipped``.

    Raises
    ------
    TypeError
        If `knobs` is not a `Knobs` or `reference` is not a mapping.
    ValueError
        If the components do not match the weights, the level knobs or the
        severity target, a number is invalid, or a constant of the claim-size
        distribution disagrees with the knobs (see `CONSTANT_RTOL`).

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.config import resolve_knobs
    >>> from insbench.world import build_world
    >>> world = build_world(resolve_knobs(2), dgp_seed=7, n_ref=5_000)
    >>> severity = world.severity
    >>> X, exposure = world.reference_sample()
    >>> lam, mu = world.lambda_true(X), severity.mu_true(X)
    >>> round(float((exposure * lam * mu).sum() / (exposure * lam).sum()), 6)  # target_sev
    2000.0
    >>> round(float(np.log(mu).std()), 12)  # sev_signal_strength
    0.3
    >>> severity.family, severity.tail_threshold, severity.dependence_factor
    ('gamma', None, 1.0)
    """

    knobs: Knobs
    lin: LinComponent | None
    nonlin: NonlinComponent | None
    inter: InterComponent | None
    vehicle_model: VehicleModelComponent | None
    postcode: PostcodeComponent | None
    sd_eta: float
    gamma_0: float
    gamma_shape: float
    lognormal_sigma: float
    tail_threshold: float | None
    tail_normaliser: float
    theta_moment: float
    dependence_factor: float
    reference: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        knobs = _check_knobs(self.knobs)
        _check_parts(knobs, self._components(), target=_TARGET, owner="the severity")
        if self.nonlin is not None and self.nonlin.step_share != knobs.step_share:
            raise ValueError("the severity's nonlin component does not match the knob step_share")
        if self.inter is not None and (self.inter.order, len(self.inter.terms)) != (
            knobs.interaction_order,
            knobs.n_interactions,
        ):
            raise ValueError(
                "the severity's inter component does not match the knobs interaction_order "
                "and n_interactions"
            )
        numbers = (
            "sd_eta",
            "gamma_0",
            "gamma_shape",
            "lognormal_sigma",
            "tail_normaliser",
            "theta_moment",
            "dependence_factor",
        )
        for name in numbers:
            put(self, name, float(getattr(self, name)))
        if not (math.isfinite(self.sd_eta) and self.sd_eta > 0.0 and math.isfinite(self.gamma_0)):
            raise ValueError("severity: sd_eta must be positive and gamma_0 finite")
        self._check_constants(knobs)
        if not isinstance(self.reference, Mapping):
            raise TypeError(f"reference must be a mapping, got {type(self.reference).__name__}")
        put(self, "reference", freeze(plain(self.reference)))

    def _check_constants(self, knobs: Knobs) -> None:
        """Check the constants of the claim-size distribution against the knobs."""
        if (self.gamma_shape, self.lognormal_sigma) != (
            claims.GAMMA_SHAPE,
            claims.LOGNORMAL_SIGMA,
        ):
            raise ValueError(
                f"the severity was described with the body constants gamma_shape = "
                f"{self.gamma_shape!r} and lognormal_sigma = {self.lognormal_sigma!r}; this "
                f"version of insbench uses {claims.GAMMA_SHAPE!r} and {claims.LOGNORMAL_SIGMA!r}"
            )
        family, p, alpha = knobs.severity_family, knobs.tail_prob, knobs.tail_alpha
        threshold = claims.tail_threshold(family, p)
        if threshold is None:
            if self.tail_threshold is not None:
                raise ValueError("severity: tail_threshold must be None when tail_prob is 0")
        else:
            if self.tail_threshold is None:
                raise ValueError("severity: tail_threshold is missing although tail_prob > 0")
            object.__setattr__(self, "tail_threshold", float(self.tail_threshold))
            if not _close(self.tail_threshold, threshold):
                raise ValueError(
                    f"severity: tail_threshold {self.tail_threshold!r} does not match the knobs "
                    f"({threshold!r})"
                )
        derived = {
            "tail_normaliser": claims.tail_normaliser(family, p, alpha),
            "theta_moment": claims.theta_moment(knobs.frailty_var, knobs.freq_sev_dependence),
        }
        for name, value in derived.items():
            if not _close(getattr(self, name), value):
                raise ValueError(
                    f"severity: {name} {getattr(self, name)!r} does not match the knobs ({value!r})"
                )
        factor = claims.dependence_factor(knobs.frailty_var, knobs.freq_sev_dependence)
        if self.dependence_factor != factor:
            raise ValueError(
                f"severity: dependence_factor {self.dependence_factor!r} is not "
                f"1 + freq_sev_dependence * frailty_var = {factor!r}"
            )

    # --- the claim-size distribution (knobs) ---------------------------------------------

    @property
    def family(self) -> str:
        """The body of the claim-size distribution, the knob ``severity_family``."""
        return self.knobs.severity_family

    @property
    def tail_prob(self) -> float:
        """The probability of the Pareto tail, the knob ``tail_prob``."""
        return self.knobs.tail_prob

    @property
    def tail_alpha(self) -> float:
        """The Pareto index, the knob ``tail_alpha`` (used only when ``tail_prob`` > 0)."""
        return self.knobs.tail_alpha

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
        return evaluate_components(view, self._components())

    def _eta(self, view: FeatureView) -> FloatArray:
        return combine(self._parts(view), combine_weights(self.knobs)) / self.sd_eta

    def _mu0(self, view: FeatureView) -> FloatArray:
        return guarded_exp(self.gamma_0, self.knobs.sev_signal_strength * self._eta(view))

    def _mu_true(self, view: FeatureView) -> FloatArray:
        # Internal: also called by World.pp_true with the view of lambda_true.
        return self._mu0(view) * self.dependence_factor

    def components(self, X: pd.DataFrame) -> dict[str, FloatArray]:  # noqa: N803
        r"""Evaluate the components of the severity predictor.

        Parameters
        ----------
        X : pandas.DataFrame
            Features; see `insbench.world.World.lambda_true`.

        Returns
        -------
        dict of str to numpy.ndarray
            :math:`z^\text{sev}_\text{lin}`, :math:`z^\text{sev}_\text{nonlin}`,
            :math:`z^\text{sev}_\text{inter}`, :math:`z^\text{sev}_\text{vm}`
            and :math:`z^\text{sev}_\text{pc}` under the keys ``"lin"``,
            ``"nonlin"``, ``"inter"``, ``"vehicle_model"`` and ``"postcode"``,
            in this order; a component with zero weight has no entry. On the
            reference sample each has mean 0 and standard deviation 1.

        Examples
        --------
        >>> from insbench.config import resolve_knobs
        >>> from insbench.world import build_world
        >>> world = build_world(resolve_knobs(2), dgp_seed=7, n_ref=5_000)
        >>> X, _ = world.reference_sample()
        >>> parts = world.severity.components(X)
        >>> list(parts), [round(float(z.std()), 12) for z in parts.values()]
        (['lin', 'nonlin', 'inter'], [1.0, 1.0, 1.0])
        """
        return self._parts(FeatureView(X))

    def eta(self, X: pd.DataFrame) -> FloatArray:  # noqa: N803
        r"""Evaluate the standardised severity predictor :math:`\tilde\eta^\text{sev}`.

        Parameters
        ----------
        X : pandas.DataFrame
            Features; see `insbench.world.World.lambda_true`.

        Returns
        -------
        numpy.ndarray
            :math:`\sum_k \sqrt{w_k} z^\text{sev}_k / \operatorname{sd}_R(\eta^\text{sev})`
            over the components present, with the weights of the frequency
            (D-108), one float64 value per policy; standard deviation 1 on
            the reference sample.

        Examples
        --------
        >>> from insbench.config import resolve_knobs
        >>> from insbench.world import build_world
        >>> world = build_world(resolve_knobs(1), dgp_seed=7, n_ref=5_000)
        >>> X, _ = world.reference_sample()
        >>> round(float(world.severity.eta(X).std()), 12)
        1.0
        """
        return self._eta(FeatureView(X))

    def mu0(self, X: pd.DataFrame) -> FloatArray:  # noqa: N803
        r"""Evaluate :math:`\mu^0`, the scale of the claim amounts of a policy.

        Parameters
        ----------
        X : pandas.DataFrame
            Features; see `insbench.world.World.lambda_true`.

        Returns
        -------
        numpy.ndarray
            :math:`\max(\exp(\gamma_0 + \operatorname{clip}(s_\text{sev}
            \tilde\eta^\text{sev}, \pm 300)), \texttt{MIN\_MU})`, finite and
            strictly positive. A claim amount is :math:`\mu^0 Y g`
            (`insbench.claims.sample_claim_amounts`).

        Examples
        --------
        >>> import numpy as np
        >>> from insbench.config import resolve_knobs
        >>> from insbench.world import build_world
        >>> knobs = resolve_knobs(0, {"frailty_var": 0.5, "freq_sev_dependence": 0.4})
        >>> world = build_world(knobs, dgp_seed=7, n_ref=5_000)
        >>> X, _ = world.reference_sample()
        >>> severity = world.severity
        >>> severity.dependence_factor  # 1 + rho * phi
        1.2
        >>> bool((severity.mu_true(X) == 1.2 * severity.mu0(X)).all())
        True
        """
        return self._mu0(FeatureView(X))

    def mu_true(self, X: pd.DataFrame) -> FloatArray:  # noqa: N803
        r"""Evaluate the true mean claim amount ``mu_true``.

        Parameters
        ----------
        X : pandas.DataFrame
            Features; see `insbench.world.World.lambda_true`.

        Returns
        -------
        numpy.ndarray
            :math:`\mu^0 (1 + \rho\varphi)`, one float64 value per policy,
            finite and strictly positive: the expected amount per expected
            claim, what a severity model fitted on claims estimates. The value
            of a policy depends only on its own features. It is in money of
            2021-01-01: with ``inflation`` :math:`r > 0` the truth of a policy
            period is `insbench.world.World.mu_period`, this value times the
            mean price index over the claim times of the period (spec §12.8).

        Raises
        ------
        TypeError, ValueError
            As `insbench.world.World.lambda_true` for invalid features.

        Examples
        --------
        >>> from insbench.config import resolve_knobs
        >>> from insbench.world import build_world
        >>> world = build_world(resolve_knobs(0), dgp_seed=7, n_ref=5_000)
        >>> X, _ = world.reference_sample()
        >>> mu = world.severity.mu_true(X.head(3))
        >>> mu.shape, bool((mu > 0).all())
        ((3,), True)
        """
        return self._mu_true(FeatureView(X))

    def linear_coefficients(self) -> FloatArray:
        r"""Return the log-linear coefficients of the true severity (spec §10.3).

        Returns
        -------
        numpy.ndarray
            Shape ``(39,)``, in the order of
            `insbench.portfolio.DESIGN_COLUMNS`. For every policy

            .. math::

                \log\texttt{mu\_true} = X_\text{lin}(x)\, c
                    + \frac{s_\text{sev}}{\operatorname{sd}_R \eta^\text{sev}}
                    \sum_{k \ne \text{lin}} \sqrt{w_k}\, z^\text{sev}_k(x),

            the sum over ``nonlin``, ``inter``, ``vehicle_model`` and
            ``postcode``, with the intercept :math:`\gamma_0 + \log(1 +
            \rho\varphi)` plus the intercept of the scaled ``lin`` part. With
            ``w_lin = 1`` and no high-cardinality component this is the whole
            truth: ``log(mu_true) = linear_design(X)[0] @ coefficients``, the
            values a correctly specified gamma GLM with a log link estimates.
            Otherwise the slopes and level effects are those of the severity's
            ``lin`` component alone, scaled by :math:`s_\text{sev}\sqrt{w_\text{lin}}
            / \operatorname{sd}_R \eta^\text{sev}` (zero when ``w_lin = 0``).

        Examples
        --------
        >>> import numpy as np
        >>> from insbench.config import resolve_knobs
        >>> from insbench.portfolio import linear_design
        >>> from insbench.world import build_world
        >>> world = build_world(resolve_knobs(0), dgp_seed=7, n_ref=5_000)
        >>> X, _ = world.reference_sample()
        >>> log_mu = linear_design(X)[0].dot(world.severity.linear_coefficients())
        >>> bool(np.allclose(np.log(world.severity.mu_true(X)), log_mu, rtol=1e-12, atol=0))
        True
        """
        out = np.zeros(len(DESIGN_COLUMNS), dtype=np.float64)
        if self.lin is not None:
            factor = self.knobs.sev_signal_strength * math.sqrt(self.knobs.w_lin) / self.sd_eta
            out += factor * self.lin.design_coefficients()
        out[0] += self.gamma_0 + math.log(self.dependence_factor)
        return out

    def main_effect(self, feature: str, values: Any) -> FloatArray:
        r"""Evaluate the main effect of one numeric feature on the log severity.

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
            The terms of `feature` in :math:`\log\mu` from the severity's
            ``lin`` and ``nonlin``, up to a constant:
            :math:`s_\text{sev} / \operatorname{sd}_R(\eta^\text{sev})` times
            :math:`\sqrt{w_\text{lin}}` times the linear term plus
            :math:`\sqrt{w_\text{nonlin}}` times the feature's shape and step
            function. Interactions are not included. If `feature` is in no
            term of the severity's ``inter``, two policies that differ only in
            `feature` differ by exactly this much in :math:`\log\mu`.

        Raises
        ------
        ValueError
            If `feature` is not a numeric feature of the truth or a value is
            not finite or outside the logical range.

        Notes
        -----
        The severity directions are guaranteed on the whole logical range:
        non-decreasing for ``bonus_malus`` and ``vehicle_power``,
        non-increasing for ``vehicle_age``, ``licence_years`` and ``density``,
        and for ``driver_age`` non-increasing up to a minimum and
        non-decreasing after it (spec §10.3).

        Examples
        --------
        >>> import numpy as np
        >>> from insbench.config import resolve_knobs
        >>> from insbench.world import build_world
        >>> world = build_world(resolve_knobs(1), dgp_seed=7, n_ref=5_000)
        >>> effect = world.severity.main_effect("density", np.geomspace(1.0, 30_000.0, 50))
        >>> bool((np.diff(effect) <= 1e-12).all())  # density lowers the severity
        True
        """
        raw = check_main_effect_values(feature, values)
        return _main_effect(self.knobs, self.lin, self.nonlin, self.sd_eta, feature, raw)

    # --- serialisation ---------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Describe the severity part with JSON-ready values (inverse: `from_dict`).

        Returns
        -------
        dict
            Plain ``dict``, ``list``, ``str``, ``int``, ``float`` and ``None``
            (spec §10.6):

            * ``components``: ``lin``, ``nonlin``, ``inter``,
              ``vehicle_model`` and ``postcode``, in this order, each ``None``
              for a zero weight or the severity component's ``to_dict()``
              (with ``"target": "severity"``; the blocks of spec §12.4 and
              §12.5 for the two high-cardinality components, with their draws
              and field values);
            * ``sd_eta``, ``gamma_0``, ``log_clip``;
            * ``gamma_shape``, ``lognormal_sigma``, ``tail_threshold``
              (``None`` without tail), ``tail_normaliser``, ``theta_moment``,
              ``dependence_factor``;
            * ``linear_coefficients``: `linear_coefficients` by design column
              (derived; ignored by `from_dict`);
            * ``reference``: summary statistics on the reference sample.

            The knobs are not repeated: they are those of the world.

        Examples
        --------
        >>> import json
        >>> from insbench.config import resolve_knobs
        >>> from insbench.severity import SeverityWorld
        >>> from insbench.world import build_world
        >>> world = build_world(resolve_knobs(2), dgp_seed=7, n_ref=5_000)
        >>> data = json.loads(json.dumps(world.severity.to_dict()))
        >>> SeverityWorld.from_dict(data, knobs=world.knobs) == world.severity
        True
        """
        return {
            "components": {
                name: None if component is None else component.to_dict()
                for name, component in self._components().items()
            },
            "sd_eta": self.sd_eta,
            "gamma_0": self.gamma_0,
            "log_clip": LOG_CLIP,
            "gamma_shape": self.gamma_shape,
            "lognormal_sigma": self.lognormal_sigma,
            "tail_threshold": self.tail_threshold,
            "tail_normaliser": self.tail_normaliser,
            "theta_moment": self.theta_moment,
            "dependence_factor": self.dependence_factor,
            "linear_coefficients": dict(
                zip(DESIGN_COLUMNS, self.linear_coefficients().tolist(), strict=True)
            ),
            "reference": plain(self.reference),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, knobs: Knobs) -> "SeverityWorld":
        """Rebuild the severity part from `to_dict` output.

        Parameters
        ----------
        data : mapping
            Output of `to_dict`, possibly after a JSON round trip.
        knobs : Knobs
            The knobs of the world (``World.knobs``).

        Returns
        -------
        SeverityWorld
            A severity part whose `mu_true` is bit-identical to the
            original's on the same machine and package version.

        Raises
        ------
        TypeError
            If `data` is not a mapping or `knobs` is not a `Knobs`.
        ValueError
            If a key is missing, a component is not a severity component, a
            value is invalid or inconsistent with the knobs, or the
            description was written with another overflow guard. The
            high-cardinality blocks are rebuilt from their stored draws and
            field values; nothing is drawn.

        Examples
        --------
        >>> from insbench.config import resolve_knobs
        >>> from insbench.severity import SeverityWorld
        >>> from insbench.world import build_world
        >>> world = build_world(resolve_knobs(0), dgp_seed=7, n_ref=5_000)
        >>> clone = SeverityWorld.from_dict(world.severity.to_dict(), knobs=world.knobs)
        >>> clone.gamma_0 == world.severity.gamma_0
        True
        """
        if not isinstance(data, Mapping):
            raise TypeError(f"a severity description must be a mapping, got {type(data).__name__}")
        knobs = _check_knobs(knobs)
        try:
            if float(data["log_clip"]) != LOG_CLIP:
                raise ValueError(
                    f"the severity description uses log_clip = {data['log_clip']!r}, this "
                    f"version of insbench uses {LOG_CLIP!r}"
                )
            parts = data["components"]
            lin, nonlin, inter, vm, pc = (parts[name] for name in COMBINE_ORDER)
            for name, part in zip(COMBINE_ORDER, (lin, nonlin, inter, vm, pc), strict=True):
                if part is not None and (
                    not isinstance(part, Mapping) or part.get("target") != _TARGET
                ):
                    raise ValueError(
                        f"the severity description's {name} component is not marked "
                        f"'target': 'severity'"
                    )
            vehicle_model, postcode = _high_cardinality_from_dict(vm, pc, knobs)
            return cls(
                knobs=knobs,
                lin=None if lin is None else LinComponent.from_dict(lin),
                nonlin=None if nonlin is None else NonlinComponent.from_dict(nonlin),
                inter=None if inter is None else InterComponent.from_dict(inter),
                vehicle_model=vehicle_model,
                postcode=postcode,
                sd_eta=data["sd_eta"],
                gamma_0=data["gamma_0"],
                gamma_shape=data["gamma_shape"],
                lognormal_sigma=data["lognormal_sigma"],
                tail_threshold=data["tail_threshold"],
                tail_normaliser=data["tail_normaliser"],
                theta_moment=data["theta_moment"],
                dependence_factor=data["dependence_factor"],
                reference=data["reference"],
            )
        except KeyError as error:
            raise ValueError(f"the severity description lacks the key {error.args[0]!r}") from None

    def __eq__(self, other: object) -> bool:
        """Two severity parts are equal if their knobs and descriptions are equal."""
        if not isinstance(other, SeverityWorld):
            return NotImplemented
        return self.knobs == other.knobs and self.to_dict() == other.to_dict()


def _correlation(x: FloatArray, y: FloatArray) -> float:
    """Pearson correlation of `x` and `y`; 0.0 when either is constant (no linear relation)."""
    if np.ptp(x) == 0.0 or np.ptp(y) == 0.0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def build_severity(
    knobs: Knobs, dgp_seed: int, reference: Reference, lambda_ref: Any
) -> SeverityWorld:
    r"""Build the severity part of a world on its reference sample (spec §10.3, §12.6).

    Parameters
    ----------
    knobs : Knobs
        Resolved knobs, from `insbench.config.resolve_knobs`.
    dgp_seed : int
        World seed, in ``[0, 2**128)``; the streams ``sev_lin``,
        ``sev_nonlin``, ``sev_inter``, ``sev_highcard`` and ``sev_spatial``
        of the components with a positive weight are used, in this order.
    reference : insbench.components.Reference
        The reference sample of the world (`insbench.world.reference_sample`),
        with the high-cardinality columns of the components with a positive
        weight.
    lambda_ref : array-like
        The true frequency :math:`\lambda` of the reference policies (the
        frequency part of the same world), finite and strictly positive. With
        the exposure it gives the claim weights :math:`e\lambda`.

    Returns
    -------
    SeverityWorld
        With :math:`\gamma_0` such that the claim-weighted mean of
        ``mu_true`` on the reference sample equals ``target_sev``, and the
        reference statistics of spec §10.3.

    Raises
    ------
    TypeError
        If `knobs` is not a `Knobs`, `dgp_seed` is not an integer, or
        `reference` is not a `Reference`.
    ValueError
        If `dgp_seed` is out of range, `lambda_ref` does not hold one finite
        positive value per reference policy, or the reference sample lacks a
        high-cardinality column that a component with a positive weight
        reads.
    insbench.components.WorldError
        If the reference sample cannot define the severity (an internal
        error, as for the frequency).

    Examples
    --------
    >>> from insbench.components import Reference
    >>> from insbench.config import resolve_knobs
    >>> from insbench.severity import build_severity
    >>> from insbench.world import build_world
    >>> world = build_world(resolve_knobs(1), dgp_seed=7, n_ref=5_000)
    >>> X, exposure = world.reference_sample()
    >>> severity = build_severity(world.knobs, 7, Reference(X, exposure), world.lambda_true(X))
    >>> severity == world.severity
    True
    """
    knobs = _check_knobs(knobs)
    seed = check_seed(dgp_seed, "dgp_seed")
    if not isinstance(reference, Reference):
        raise TypeError(
            f"reference must be an insbench.components.Reference, got {type(reference).__name__}"
        )
    rate = np.array(lambda_ref, dtype=np.float64)
    if rate.shape != (reference.n,) or not (np.isfinite(rate).all() and (rate > 0.0).all()):
        raise ValueError(
            f"lambda_ref must hold one finite positive value per reference policy "
            f"({reference.n}), got shape {rate.shape}"
        )
    view = reference.view
    w_lin, w_nonlin, w_inter = knobs.weights
    # The knob world_structure picks the family of the severity's own structure, drawn from
    # the sev_ sub-streams (spec §14.2.7); with "narrow" every call is that of v0.4.
    structure = knobs.world_structure
    lin = (
        build_lin(seed, reference, target=_TARGET, world_structure=structure)
        if w_lin > 0.0
        else None
    )
    nonlin = (
        build_nonlin(seed, reference, knobs.step_share, target=_TARGET, world_structure=structure)
        if w_nonlin > 0.0
        else None
    )
    inter = (
        build_inter(
            seed,
            reference,
            order=knobs.interaction_order,
            n_terms=knobs.n_interactions,
            target=_TARGET,
            world_structure=structure,
        )
        if w_inter > 0.0
        else None
    )
    # The high-cardinality components: the same construction as the frequency's, with draws
    # from sev_highcard and sev_spatial, independent of the frequency (D-108).
    vehicle_model = (
        build_vehicle_model(seed, reference, knobs.n_vehicle_models, target=_TARGET)
        if knobs.vehicle_model_weight > 0.0
        else None
    )
    postcode = (
        build_postcode(
            seed,
            reference,
            n_postcodes=knobs.n_postcodes,
            spatial_range=knobs.spatial_range,
            target=_TARGET,
        )
        if knobs.postcode_weight > 0.0
        else None
    )
    components = {
        "lin": lin,
        "nonlin": nonlin,
        "inter": inter,
        "vehicle_model": vehicle_model,
        "postcode": postcode,
    }
    parts = evaluate_components(view, components)
    eta = combine(parts, combine_weights(knobs))
    _, sd_eta = spread(eta, scale=1.0, what="the severity predictor")
    unclipped = knobs.sev_signal_strength * (eta / sd_eta)
    scaled = np.clip(unclipped, -LOG_CLIP, LOG_CLIP)
    exposure = reference.exposure
    # The claim weights e * lambda, divided by the largest lambda: the means below do not
    # depend on a common factor, and this keeps the weights normal floats also when
    # target_freq is near the smallest float (log lambda spans at most 600 on R).
    weight = exposure * (rate / float(np.max(rate)))
    factor = claims.dependence_factor(knobs.frailty_var, knobs.freq_sev_dependence)
    gamma_0 = math.log(knobs.target_sev) - math.log(factor) - log_mean_exp(scaled, weight)

    with np.errstate(under="ignore"):
        mu = guarded_exp(gamma_0, unclipped) * factor
        pp = rate * mu
        log_mu = np.log(mu)
        log_lambda = np.log(rate)
        # Without inter and the high-cardinality components the truth is additive by
        # construction, as for the frequency (spec §12.6).
        shares = variance_shares(
            reference,
            eta,
            interaction=inter is not None,
            high_cardinality={
                name: parts[name] for name in HIGH_CARDINALITY_COMPONENTS if name in parts
            },
        )

        def curve(feature: str, raw: FloatArray) -> FloatArray:
            return _main_effect(knobs, lin, nonlin, sd_eta, feature, raw)

        summary: dict[str, Any] = {
            "mean_mu_weighted": float(np.sum(weight * mu)) / float(weight.sum()),
            "mean_mu": float(mu.mean()),
            "sd_log_mu": moments(log_mu)[1],
            "min_mu": float(np.min(mu)),
            "max_mu": float(np.max(mu)),
            "mu_quantiles": {
                f"{level:g}": float(value)
                for level, value in zip(
                    QUANTILE_LEVELS, np.quantile(mu, QUANTILE_LEVELS), strict=True
                )
            },
            "mean_pp_weighted": float(np.sum(exposure * pp)) / float(exposure.sum()),
            "corr_log_lambda_log_mu": _correlation(log_lambda, log_mu),
            "shares": shares,
            "main_effects": main_effect_summary(reference, curve),
            "n_clipped": int(np.count_nonzero(np.abs(unclipped) > LOG_CLIP)),
        }
    threshold = claims.tail_threshold(knobs.severity_family, knobs.tail_prob)
    return SeverityWorld(
        knobs=knobs,
        lin=lin,
        nonlin=nonlin,
        inter=inter,
        vehicle_model=vehicle_model,
        postcode=postcode,
        sd_eta=sd_eta,
        gamma_0=gamma_0,
        gamma_shape=claims.GAMMA_SHAPE,
        lognormal_sigma=claims.LOGNORMAL_SIGMA,
        tail_threshold=threshold,
        tail_normaliser=claims.tail_normaliser(
            knobs.severity_family, knobs.tail_prob, knobs.tail_alpha
        ),
        theta_moment=claims.theta_moment(knobs.frailty_var, knobs.freq_sev_dependence),
        dependence_factor=factor,
        reference=summary,
    )
