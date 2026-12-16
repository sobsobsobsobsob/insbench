r"""Component ``inter``: products of bounded factors, orthogonal to additive functions of them.

The world takes the first ``n_interactions`` entries of a world-specific
permutation of the whitelist of pairs or triples. Term :math:`k` is a product
of factors :math:`\phi_{kj}(x_j)`, one per feature of the term:

* a numeric factor is :math:`t_j` standardised on the reference sample and
  saturated, :math:`\phi = \operatorname{sat}((t_j - c_j) / \sigma_j)`;
* a categorical factor has one standard normal score per level; the scores
  are standardised on the reference sample (mean 0 and standard deviation 1
  over the policies) and saturated.

Every term has a sign :math:`\sigma_k = \pm 1`, drawn with probability one half
each, so that the data do not decide which combinations of extremes are risky.
A prior overrides the draw for one combination (provisional, spec §5.4): a
term with both ``driver_age`` and ``vehicle_power`` (`PRIOR_FEATURES`) uses
the reversed driver-age factor :math:`-\operatorname{sat}((t_j - c_j) /
\sigma_j)`, high for young drivers ("youth"), and :math:`\sigma_k = +1`. In
the pair (``driver_age``, ``vehicle_power``) a powerful car then raises the
risk more for a young driver: against a driver of mean age in a car of mean
power (where both factors are zero), a younger driver in a more powerful car
has the product :math:`y q > 0` of the two factors, and the term, an
increasing function :math:`T` of the product, gives the positive
difference-in-differences :math:`T(y q) - T(0)`. This holds for pairs only. In
the triple (``driver_age``, ``vehicle_power``, ``density``) the product has a
third factor, :math:`\operatorname{sat}` of the standardised log density,
which is negative for the policies whose log density is below its mean on the
reference sample, about half of them; for those the same contrast is negative,
so the sign of the age-power interaction flips with density. The triple
keeps this construction; the prior does not describe it.

:math:`\operatorname{sat}(v) = 3 \tanh(v / 3)` bounds every factor by 3 (D-027;
`insbench.components._numerics.SATURATION`). Without it a product of two or
three skewed factors is heavy-tailed: a few policies at the edge of the
feature space would carry most of the component. The product of each term is
standardised on the reference sample, saturated, and standardised again before
it is weighted:

.. math::

    p_k = \prod_{j \in k} \phi_{kj}(x_j),
    \qquad
    \tilde p_k = \operatorname{std} \operatorname{sat}(\operatorname{std} p_k),
    \qquad
    z_\text{inter} = \operatorname{std} \operatorname{res}\Big(
        \sum_k \sigma_k\, \omega''_k\, \tilde p_k \,\Big|\, [1,\ D,\ S]\Big)

(spec §5.4, D-016). The design holds additive functions of the features of
the selected terms and nothing else: the intercept, the one-hot columns
:math:`D` of the categorical features of the terms (without their reference
levels, as in the linear design) and an additive basis :math:`S` of every
numeric feature of the terms, which reproduces :math:`t_j`. Hence:

* :math:`z_\text{inter}` is a function of the features of its terms alone.
  Two policies that differ only in a feature that is in no term have the same
  :math:`z_\text{inter}`, so for such a feature the ceteris-paribus effect on
  :math:`\log\lambda` is exactly its main effect
  (`insbench.world.World.main_effect`).
* :math:`z_\text{inter}` is orthogonal on the reference sample to every
  additive function of its own features in that design: to every function of
  a categorical feature of a term, to every function of ``vehicle_power`` if
  it is in a term (its basis holds every function of its at most 12 values),
  and to the cubic splines of the other numeric features of the terms. No
  additive function of those features in that span captures any part of it.
* It is not orthogonal to the linear design, to :math:`z_\text{lin}` or to
  :math:`z_\text{nonlin}`: the features of a term are correlated with the
  other features, and a cubic spline with five knots does not hold every
  function of an integer feature. The shares of the variance of
  :math:`\log\lambda` are therefore measured (`insbench.world`), not derived
  from the weights.

The saturation acts on one term at a time, before the residualisation, so the
orthogonality is untouched.

The additive basis
------------------
For a numeric feature the basis is built from its distinct raw values on the
reference sample, which are exact for the integer features:

* at most `SATURATED_MAX` distinct values (``vehicle_power``): piecewise
  linear B-splines with a knot at every value. On the reference sample they
  are the indicators of the values, so the basis represents every function
  of the feature;
* otherwise cubic B-splines with `N_BASIS_KNOTS` interior knots, nine basis
  functions (eight degrees of freedom next to the intercept). The knots are
  values of the feature: the 1/6, ..., 5/6 quantiles of the policies strictly
  between the smallest and the largest value, moved up to the next unused
  value where an atom makes two quantiles coincide. Knots at distinct data
  values and at least nine distinct values make the basis full rank on the
  reference sample (Schoenberg-Whitney conditions).

The base interval is the range of the feature on the reference sample;
arguments are clamped to it. A categorical feature of a term is represented by
its one-hot columns, which hold every function of it.

Least squares
-------------
The design is full rank by construction: the intercept, the one-hot columns
of the categorical features of the terms without the reference level, and the
basis of every numeric feature of the terms without one basis function, the
one with the largest sum (the basis sums to the intercept). No column of a
feature outside the terms enters, and neither does :math:`z_\text{nonlin}`.
The fit is stored as a function of the features in the layout of the linear
design: coefficients on `insbench.portfolio.DESIGN_COLUMNS` (the intercept and
the level columns of the categorical features of the terms; zero for every
:math:`t_j` and for the level columns of the other categorical features) and
one spline per numeric feature of the terms, each shifted to mean zero on the
reference sample, which makes the stored coefficients independent of the
dropped function. `InterComponent` refuses a fit with a coefficient outside
the features of its terms.

Streams (world): ``inter/pairs`` or ``inter/triples`` gives one uniform per
whitelist entry, whose ranks are the permutation (so raising
``n_interactions`` keeps the terms selected before); ``inter/term_<kk>`` for
the ``kk``-th selected term (``kk`` counts the selected terms from 01, it is
not the whitelist position) gives one uniform (the weight), then one
standard normal per level of each categorical factor, in the order of the
factors, and then one uniform (the sign; drawn also when the prior fixes the
sign, so the positions in the stream do not depend on the rule). The
parameters and moments of a term depend only on the reference sample and on
its own stream, so raising ``n_interactions`` leaves the terms selected
before unchanged.

The same code builds the ``inter`` component of the true severity (spec §10.3),
with the same whitelists, prior, saturation and residualisation, from the
streams ``sev_inter/pairs`` or ``sev_inter/triples`` and ``sev_inter/term_<kk>``
with the same draws. Its terms, weights, signs and scores are therefore drawn
independently of those of the frequency.

The concept-drift world (spec §12.8, D-104) builds its ``inter`` with the
target ``"drift"`` and reuses the base world's selected terms (`build_inter`
with ``positions``): it draws no selection (there is no ``drift_inter/pairs``
or ``drift_inter/triples`` stream), and term ``kk`` draws its weight, scores
and sign from ``drift_inter/term_<kk>`` in the order of ``inter/term_<kk>``.
The additive basis is the base world's, since the features and the reference
sample are the same, so a feature in no term is in no term of either world.
"""

import math
from collections.abc import Mapping, Sequence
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
    spline_basis,
)
from insbench.components._numerics import (
    DRIFT_TARGET,
    FloatArray,
    IntArray,
    check_target,
    frozen,
    moments,
    residual_scale,
    saturate,
    solve_centred,
    spread,
    stream_root,
)
from insbench.portfolio import (
    CATEGORICAL_FEATURES,
    CATEGORIES,
    DESIGN_COLUMNS,
    DESIGN_SLICES,
    NUMERIC_FEATURES,
    transform,
)
from insbench.rng import world_stream

__all__ = [
    "N_BASIS_KNOTS",
    "PAIRS",
    "PRIOR_FEATURES",
    "SATURATED_MAX",
    "TRIPLES",
    "WEIGHT_RANGE",
    "WHITELISTS",
    "InterComponent",
    "InterTerm",
    "additive_basis",
    "build_inter",
    "select_terms",
]

PAIRS: Final[tuple[tuple[str, ...], ...]] = (
    ("driver_age", "vehicle_power"),
    ("density", "vehicle_age"),
    ("bonus_malus", "driver_age"),
    ("vehicle_age", "fuel"),
    ("driver_age", "density"),
    ("vehicle_power", "vehicle_brand"),
    ("licence_years", "bonus_malus"),
    ("region", "vehicle_age"),
)
"""Whitelist of plausible pairs (``interaction_order = 2``), spec §5.4."""

TRIPLES: Final[tuple[tuple[str, ...], ...]] = (
    ("driver_age", "vehicle_power", "density"),
    ("bonus_malus", "driver_age", "density"),
    ("vehicle_age", "fuel", "vehicle_power"),
    ("driver_age", "licence_years", "bonus_malus"),
)
"""Whitelist of plausible triples (``interaction_order = 3``), spec §5.4."""

WHITELISTS: Final[Mapping[int, tuple[tuple[str, ...], ...]]] = MappingProxyType(
    {2: PAIRS, 3: TRIPLES}
)
"""Whitelist for each ``interaction_order``."""

WEIGHT_RANGE: Final[tuple[float, float]] = (0.5, 1.5)
"""Range of the term weights (uniform)."""

PRIOR_FEATURES: Final[frozenset[str]] = frozenset({"driver_age", "vehicle_power"})
"""A term with both features has the youth factor of driver age and a positive sign (prior)."""

SATURATED_MAX: Final[int] = 12
"""Most distinct values for which a numeric feature gets one basis function per value."""

N_BASIS_KNOTS: Final[int] = 5
"""Interior knots of the cubic additive basis (nine basis functions)."""

_STREAM: Final[Mapping[int, str]] = MappingProxyType({2: "pairs", 3: "triples"})


def select_terms(
    dgp_seed: int, order: int, n_terms: int, *, target: str = "frequency"
) -> tuple[int, ...]:
    """Return the whitelist positions of the interaction terms of a world.

    Parameters
    ----------
    dgp_seed : int
        World seed; the stream ``inter/pairs`` or ``inter/triples`` is used
        (``sev_inter/...`` for the severity).
    order : int
        2 or 3.
    n_terms : int
        Number of terms, from 0 to the size of the whitelist.
    target : str, default "frequency"
        ``"frequency"`` or ``"severity"``: the stream root. The drift world
        selects nothing: it reuses the terms of the base world (spec §12.8).

    Returns
    -------
    tuple of int
        Zero-based positions in the whitelist, in order of selection. The
        selection is the start of one fixed permutation per world, so the
        terms for ``n_terms`` are the first terms for any larger number.

    Examples
    --------
    >>> from insbench.components.inter import select_terms
    >>> select_terms(7, 2, 5)[:3] == select_terms(7, 2, 3)
    True
    >>> sorted(select_terms(7, 3, 4))
    [0, 1, 2, 3]
    """
    if target == DRIFT_TARGET:
        raise ValueError(
            "the drift world selects no interaction terms: it reuses the base world's "
            "(build_inter with positions; spec §12.8)"
        )
    target = check_target(target)
    if order not in WHITELISTS:
        raise ValueError(f"interaction_order must be 2 or 3, got {order!r}")
    size = len(WHITELISTS[order])
    if not 0 <= n_terms <= size:
        raise ValueError(f"n_interactions must be from 0 to {size}, got {n_terms!r}")
    ranks = world_stream(dgp_seed, stream_root("inter", target), _STREAM[order]).random(size)
    return tuple(int(index) for index in np.argsort(ranks, kind="stable")[:n_terms])


def _quantile_indices(counts: IntArray) -> list[int]:
    """Positions of the interior knots among the distinct values (integer arithmetic)."""
    cumulative = np.cumsum(counts[1:-1])
    total = int(cumulative[-1])
    size = len(cumulative)
    chosen: list[int] = []
    previous = -1
    for number in range(1, N_BASIS_KNOTS + 1):
        target = -(-number * total // (N_BASIS_KNOTS + 1))  # ceil(number * total / 6)
        index = int(np.searchsorted(cumulative, target, side="left"))
        index = max(index, previous + 1)
        index = min(index, size - 1 - (N_BASIS_KNOTS - number))
        chosen.append(index + 1)
        previous = index
    return chosen


def additive_basis(reference: Reference, feature: str) -> tuple[int, FloatArray]:
    """Choose the additive basis of a numeric feature on the reference sample.

    Parameters
    ----------
    reference : Reference
        The reference sample.
    feature : str
        A numeric feature.

    Returns
    -------
    degree : int
        1 if the feature has at most `SATURATED_MAX` distinct values on the
        reference sample (one piecewise linear basis function per value),
        otherwise 3.
    knots : numpy.ndarray
        Full knot vector on the scale of ``t_j`` for `Spline`; see the module
        docstring for the rule.
    """
    values, counts = reference.distinct(feature)
    points = transform(feature, values)
    if len(values) <= SATURATED_MAX:
        return 1, np.concatenate((points[:1], points, points[-1:]))
    inner = points[_quantile_indices(counts)]
    return 3, np.concatenate(([points[0]] * 4, inner, [points[-1]] * 4))


@dataclass(frozen=True, eq=False)
class InterTerm:
    r"""One interaction term.

    Parameters
    ----------
    index : int
        Position of the term in the whitelist, counted from 1 as in spec §5.4.
    features : tuple of str
        The factors.
    weight : float
        :math:`\omega''_k`, the weight of the saturated, standardised product.
    sign : int
        :math:`\sigma_k`, +1 or -1: the term enters as
        :math:`\sigma_k \omega''_k \tilde p_k`.
    youth : bool
        Whether the ``driver_age`` factor is reversed (high for young
        drivers): :math:`-\operatorname{sat}((t - c) / \sigma)`. True exactly
        for the terms with both features of `PRIOR_FEATURES`, whose sign is
        then +1. In a pair this makes a powerful car riskier for a young
        driver; in the triple with ``density`` the direction flips where the
        log density is below its mean (see the module docstring).
    scores : mapping of str to array-like
        For each categorical factor, the score of every level, standardised to
        mean 0 and standard deviation 1 on the reference sample; the factor is
        the saturated score.
    mean, sd : float
        Mean and standard deviation of the product of the saturated factors on
        the reference sample.
    centre, scale : float
        Mean and standard deviation, on the reference sample, of the saturated
        standardised product.
    """

    index: int
    features: tuple[str, ...]
    weight: float
    sign: int
    youth: bool
    scores: Mapping[str, FloatArray]
    mean: float
    sd: float
    centre: float
    scale: float

    def __post_init__(self) -> None:
        features = tuple(self.features)
        known = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
        if len(features) not in WHITELISTS or any(name not in known for name in features):
            raise ValueError(f"inter: invalid factors {features!r}")
        if isinstance(self.sign, bool) or self.sign not in (-1, 1):
            raise ValueError(f"inter: the sign of a term must be +1 or -1, got {self.sign!r}")
        prior = set(features) >= PRIOR_FEATURES
        if self.youth is not prior or (prior and self.sign != 1):
            raise ValueError(
                f"inter: a term has the youth factor and sign +1 exactly when it holds "
                f"{sorted(PRIOR_FEATURES)}; got youth={self.youth!r}, sign={self.sign!r} "
                f"for {features!r}"
            )
        object.__setattr__(self, "sign", int(self.sign))
        scores = {}
        for name in features:
            if name in CATEGORIES:
                if name not in self.scores:
                    raise ValueError(f"inter: the term {features!r} lacks scores for {name!r}")
                values = frozen(self.scores[name])
                if values.shape != (len(CATEGORIES[name]),) or not np.isfinite(values).all():
                    raise ValueError(f"inter: scores of {name!r} need one finite number per level")
                scores[name] = values
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "scores", MappingProxyType(scores))
        moments_ok = all(
            math.isfinite(value) for value in (self.mean, self.sd, self.centre, self.scale)
        )
        if not (moments_ok and self.sd > 0.0 and self.scale > 0.0):
            raise ValueError("inter: the moments of a term must be finite with a positive sd")

    def value(self, product: FloatArray) -> FloatArray:
        """Return the signed, weighted, saturated, standardised term from its product of factors."""
        saturated = saturate((product - self.mean) / self.sd)
        return (self.sign * self.weight / self.scale) * (saturated - self.centre)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready description (inverse: `from_dict`)."""
        return {
            "index": self.index,
            "features": list(self.features),
            "weight": self.weight,
            "sign": self.sign,
            "youth": self.youth,
            "scores": {
                name: dict(zip(CATEGORIES[name], values.tolist(), strict=True))
                for name, values in self.scores.items()
            },
            "mean": self.mean,
            "sd": self.sd,
            "centre": self.centre,
            "scale": self.scale,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InterTerm":
        """Rebuild the term from `to_dict` output."""
        return cls(
            index=int(data["index"]),
            features=tuple(data["features"]),
            weight=float(data["weight"]),
            sign=int(data["sign"]),
            youth=bool(data["youth"]),
            scores={
                name: frozen([table[level] for level in CATEGORIES[name]])
                for name, table in data["scores"].items()
            },
            mean=float(data["mean"]),
            sd=float(data["sd"]),
            centre=float(data["centre"]),
            scale=float(data["scale"]),
        )


@dataclass(frozen=True, eq=False)
class InterComponent:
    r"""The ``inter`` component of a world.

    Parameters
    ----------
    order : int
        2 for pairs, 3 for triples.
    terms : tuple of InterTerm
        The selected terms, in order of selection.
    centre, scale : array-like
        Mean and standard deviation of every :math:`t_j` on the reference
        sample, in the order of `insbench.portfolio.NUMERIC_FEATURES`; they
        standardise the numeric factors.
    fit : array-like
        Additive fit of the weighted sum of products, the part that is linear
        in the design columns: 39 coefficients on
        `insbench.portfolio.DESIGN_COLUMNS`. Only the intercept and the level
        columns of the categorical features of the terms may be non-zero.
    splines : tuple of Spline
        Additive fit, one function per numeric feature of the terms, each with
        mean zero on the reference sample.
    mean, sd : float
        Mean (zero up to rounding) and standard deviation of the residual on
        the reference sample.
    condition : float
        Condition number of the additive design on the reference sample
        (diagnostic).
    target : str, default "frequency"
        ``"frequency"``, ``"severity"`` or ``"drift"`` (the concept-drift
        world, spec §12.8); the construction is the same for all three, only
        the streams differ.

    Raises
    ------
    ValueError
        If a parameter is invalid, or `fit` has a non-zero coefficient on a
        column of ``t_j`` or of a categorical feature in no term: the additive
        fit uses the features of the terms only, so that ``z_inter`` depends
        on nothing else.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.config import resolve_knobs
    >>> from insbench.world import build_world
    >>> world = build_world(resolve_knobs(2), dgp_seed=7, n_ref=5_000)
    >>> len(world.inter.terms), world.inter.order
    (3, 2)
    >>> world.inter.features  # z_inter depends on these features only
    ('driver_age', 'licence_years', 'bonus_malus', 'vehicle_power', 'density')
    >>> X, _ = world.reference_sample()
    >>> z = world.components(X)["inter"]
    >>> changed = world.components(X.assign(vehicle_age=30, vehicle_brand="B01"))["inter"]
    >>> bool(np.array_equal(z, changed))
    True
    """

    order: int
    terms: tuple[InterTerm, ...]
    centre: FloatArray
    scale: FloatArray
    fit: FloatArray
    splines: tuple[Spline, ...]
    mean: float
    sd: float
    condition: float
    target: str = "frequency"

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "target", check_target(self.target, drift=True))
        if self.order not in WHITELISTS:
            raise ValueError(f"inter: order must be 2 or 3, got {self.order!r}")
        put(self, "terms", tuple(self.terms))
        put(self, "splines", tuple(self.splines))
        whitelist = WHITELISTS[self.order]
        positions = [term.index for term in self.terms]
        if (
            not self.terms
            or len(set(positions)) != len(positions)
            or any(
                not 1 <= term.index <= len(whitelist) or term.features != whitelist[term.index - 1]
                for term in self.terms
            )
        ):
            raise ValueError(
                f"inter: the terms must be distinct entries of the order-{self.order} whitelist"
            )
        for name, size in (
            ("centre", len(NUMERIC_FEATURES)),
            ("scale", len(NUMERIC_FEATURES)),
            ("fit", len(DESIGN_COLUMNS)),
        ):
            values = frozen(getattr(self, name))
            if values.shape != (size,) or not np.isfinite(values).all():
                raise ValueError(f"inter: {name} must hold {size} finite numbers")
            put(self, name, values)
        if not (self.scale > 0.0).all():
            raise ValueError("inter: scale must be positive")
        if tuple(spline.feature for spline in self.splines) != self.basis_features:
            raise ValueError(
                f"inter: the additive fit needs one spline for each of {self.basis_features}"
            )
        allowed = {DESIGN_COLUMNS[0]} | {
            DESIGN_COLUMNS[index]
            for name in self.features
            if name in CATEGORIES
            for index in range(DESIGN_SLICES[name].start, DESIGN_SLICES[name].stop)
        }
        outside = [
            name
            for name, value in zip(DESIGN_COLUMNS, self.fit.tolist(), strict=True)
            if value != 0.0 and name not in allowed
        ]
        if outside:
            raise ValueError(
                f"inter: the additive fit may use only the features of the terms; it has "
                f"non-zero coefficients on {outside}"
            )
        if not (math.isfinite(self.mean) and math.isfinite(self.sd) and self.sd > 0.0):
            raise ValueError("inter: mean must be finite and sd positive")

    @property
    def positions(self) -> tuple[int, ...]:
        """Zero-based whitelist positions of the terms, in order of selection (`select_terms`).

        The drift world's ``inter`` has the positions of the base world's
        (spec §12.8); `build_inter` takes them as ``positions``.
        """
        return tuple(term.index - 1 for term in self.terms)

    @property
    def features(self) -> tuple[str, ...]:
        r"""Features of the terms, numeric then categorical, in the order of the linear design.

        :math:`z_\text{inter}` is a function of these features alone.
        """
        used = {name for term in self.terms for name in term.features}
        return tuple(name for name in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES) if name in used)

    @property
    def basis_features(self) -> tuple[str, ...]:
        """Numeric features of the terms, in the order of the linear design."""
        return tuple(name for name in self.features if name in NUMERIC_FEATURES)

    def raw(self, view: FeatureView) -> FloatArray:
        """Evaluate the signed, weighted sum of the saturated, standardised products."""
        factors: dict[str, FloatArray] = {}
        total = np.zeros(view.n, dtype=np.float64)
        for term in self.terms:
            product: FloatArray | None = None
            for name in term.features:
                if name in term.scores:
                    factor = saturate(term.scores[name])[view.codes(name)]
                else:
                    if name not in factors:
                        index = NUMERIC_FEATURES.index(name)
                        centre, scale = float(self.centre[index]), float(self.scale[index])
                        factors[name] = saturate((view.t(name) - centre) / scale)
                    factor = factors[name]
                    if term.youth and name == "driver_age":
                        factor = -factor
                product = factor if product is None else product * factor
            assert product is not None  # a term has at least two factors
            total += term.value(product)
        return total

    def __call__(self, view: FeatureView) -> FloatArray:
        r"""Evaluate :math:`z_\text{inter}` for the policies of `view`.

        Parameters
        ----------
        view : FeatureView
            The policies. Only the features of the terms (`features`) are
            read.

        Returns
        -------
        numpy.ndarray
            One value per policy.
        """
        total = self.raw(view)
        total -= design_dot(view, self.fit)  # reads only the features with a non-zero column
        for spline in self.splines:
            total -= spline(view.t(spline.feature))
        return (total - self.mean) / self.sd

    def basis(self, view: FeatureView) -> FloatArray:
        """Evaluate the additive basis :math:`S` for the policies of `view`.

        Returns
        -------
        numpy.ndarray
            Shape ``(n, number of basis functions)``: every basis function of
            every numeric feature of the terms (including the ones dropped from
            the least-squares design, so the columns of one feature sum to
            one).
        """
        blocks = [
            spline_basis(spline.knots, spline.degree, view.t(spline.feature))
            for spline in self.splines
        ]
        return np.concatenate(blocks, axis=1)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready description (inverse: `from_dict`).

        Returns
        -------
        dict
            ``target`` (only for the severity and the drift world; a
            description without it is a frequency component); ``order``;
            ``terms`` (whitelist position, factors, weight, sign, whether the
            driver-age factor is reversed, categorical scores, moments of the
            product); ``numeric`` (centre
            and scale of every ``t_j``); ``fit`` with ``linear`` (one
            coefficient per design column, zero outside the intercept and the
            level columns of the categorical features of the terms) and
            ``splines`` (one per numeric feature of the terms); ``mean``,
            ``sd`` and ``condition``.
        """
        head = {} if self.target == "frequency" else {"target": self.target}
        return head | {
            "order": self.order,
            "terms": [term.to_dict() for term in self.terms],
            "numeric": {
                name: {"centre": float(self.centre[index]), "scale": float(self.scale[index])}
                for index, name in enumerate(NUMERIC_FEATURES)
            },
            "fit": {
                "linear": dict(zip(DESIGN_COLUMNS, self.fit.tolist(), strict=True)),
                "splines": [spline.to_dict() for spline in self.splines],
            },
            "mean": self.mean,
            "sd": self.sd,
            "condition": self.condition,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InterComponent":
        """Rebuild the component from `to_dict` output."""
        numeric = data["numeric"]
        fit = data["fit"]
        return cls(
            order=int(data["order"]),
            terms=tuple(InterTerm.from_dict(term) for term in data["terms"]),
            centre=frozen([numeric[name]["centre"] for name in NUMERIC_FEATURES]),
            scale=frozen([numeric[name]["scale"] for name in NUMERIC_FEATURES]),
            fit=frozen([fit["linear"][name] for name in DESIGN_COLUMNS]),
            splines=tuple(Spline.from_dict(spline) for spline in fit["splines"]),
            mean=float(data["mean"]),
            sd=float(data["sd"]),
            condition=float(data["condition"]),
            target=data.get("target", "frequency"),
        )


def _draw_term(
    dgp_seed: int,
    reference: Reference,
    number: int,
    position: int,
    features: tuple[str, ...],
    target: str,
) -> InterTerm:
    stream = world_stream(dgp_seed, stream_root("inter", target), f"term_{number:02d}")
    weight = float(stream.uniform(*WEIGHT_RANGE))
    youth = set(features) >= PRIOR_FEATURES
    scores: dict[str, FloatArray] = {}
    product: FloatArray | None = None
    for name in features:
        if name in CATEGORIES:
            drawn = stream.standard_normal(len(CATEGORIES[name]))
            codes = reference.view.codes(name)
            mean, sd = spread(
                drawn[codes],
                scale=float(np.abs(drawn).max()),
                what=f"the scores of {name!r} in the interaction {features!r}",
            )
            scores[name] = frozen((drawn - mean) / sd)
            factor = saturate(scores[name])[codes]
        else:
            factor = saturate(reference.standardised(name))
            if youth and name == "driver_age":
                factor = -factor
        product = factor if product is None else product * factor
    assert product is not None
    # Drawn for every term, so the positions in the stream do not depend on the prior.
    drawn_sign = 1 if float(stream.random()) < 0.5 else -1
    sign = 1 if youth else drawn_sign
    mean, sd = spread(product, scale=1.0, what=f"the interaction {features!r}")
    centre, scale = spread(
        saturate((product - mean) / sd),
        scale=1.0,
        what=f"the saturated interaction {features!r}",
    )
    return InterTerm(
        index=position + 1,
        features=features,
        weight=weight,
        sign=sign,
        youth=youth,
        scores=scores,
        mean=mean,
        sd=sd,
        centre=centre,
        scale=scale,
    )


def _check_positions(positions: Sequence[int], order: int, n_terms: int) -> tuple[int, ...]:
    """Validate given whitelist positions of the terms (zero-based, in order of selection)."""
    if order not in WHITELISTS:
        raise ValueError(f"interaction_order must be 2 or 3, got {order!r}")
    size = len(WHITELISTS[order])
    if isinstance(positions, str | bytes) or not isinstance(positions, Sequence):
        raise TypeError(f"positions must be a sequence of int, got {type(positions).__name__}")
    chosen = tuple(positions)
    if any(isinstance(value, bool) or not isinstance(value, int | np.integer) for value in chosen):
        raise TypeError(f"positions must be a sequence of int, got {chosen!r}")
    values = tuple(int(value) for value in chosen)
    if (
        len(values) != n_terms
        or len(set(values)) != len(values)
        or not all(0 <= value < size for value in values)
    ):
        raise ValueError(
            f"positions must be {n_terms} distinct positions in the order-{order} whitelist "
            f"(0 to {size - 1}), got {values!r}"
        )
    return values


def _level_columns(reference: Reference, work: FloatArray, features: tuple[str, ...]) -> list[str]:
    """Write the 0/1 columns of the non-reference levels of `features` into `work`.

    Returns their names in `insbench.portfolio.DESIGN_COLUMNS`, in the order of the
    linear design.
    """
    labels: list[str] = []
    for name in features:
        codes = reference.view.codes(name)
        for level in range(1, len(CATEGORIES[name])):  # a loop over levels
            work[:, len(labels)] = codes == level
            labels.append(DESIGN_COLUMNS[DESIGN_SLICES[name].start + level - 1])
    return labels


def build_inter(
    dgp_seed: int,
    reference: Reference,
    *,
    order: int,
    n_terms: int,
    target: str = "frequency",
    positions: Sequence[int] | None = None,
) -> InterComponent:
    r"""Draw the ``inter`` component of a world and orthogonalise it on the reference sample.

    Parameters
    ----------
    dgp_seed : int
        World seed; the streams ``inter/pairs`` or ``inter/triples`` and
        ``inter/term_<kk>`` are used (``sev_inter/...`` for the severity,
        ``drift_inter/term_<kk>`` for the drift world).
    reference : Reference
        The reference sample.
    order : int
        The knob ``interaction_order``.
    n_terms : int
        The knob ``n_interactions``, at least 1.
    target : str, default "frequency"
        ``"frequency"``, ``"severity"`` or ``"drift"``: the stream root.
    positions : sequence of int or None, default None
        Zero-based whitelist positions of the terms, in order of selection,
        instead of a selection drawn by `select_terms`; `n_terms` distinct
        positions. Required for the target ``"drift"``, which reuses the base
        world's terms (`InterComponent.positions`, spec §12.8) and draws only
        their weights, scores and signs, from ``drift_inter/term_<kk>``.

    Returns
    -------
    InterComponent
        ``z_inter`` is a function of the features of the selected terms
        alone. It has mean 0 and standard deviation 1 on the reference sample
        and is orthogonal there to the additive functions of those features
        that the design holds: the one-hot columns of their categorical
        features and the additive basis of their numeric features. It is not
        orthogonal to the linear design or to the other components.

    Raises
    ------
    ValueError
        If `positions` is invalid, or missing for the target ``"drift"``.
    WorldError
        If a factor or product is (almost) constant, the additive design is
        ill-conditioned, or (almost) nothing of the products is left after the
        additive fit.

    Examples
    --------
    The drift world's ``inter`` has the terms of the base world, with new
    weights, scores and signs:

    >>> from insbench.components import Reference
    >>> from insbench.components.inter import build_inter
    >>> from insbench.world import reference_sample
    >>> reference = Reference(*reference_sample(7, n_ref=2_000))
    >>> base = build_inter(7, reference, order=2, n_terms=3)
    >>> drift = build_inter(
    ...     7, reference, order=2, n_terms=3, target="drift", positions=base.positions
    ... )
    >>> drift.positions == base.positions, drift.target
    (True, 'drift')
    >>> drift.terms[0].weight == base.terms[0].weight
    False
    """
    target = check_target(target, drift=True)
    if positions is None:
        if target == DRIFT_TARGET:
            raise ValueError(
                "the drift inter reuses the base world's terms: pass their whitelist "
                "positions (spec §12.8)"
            )
        chosen = select_terms(dgp_seed, order, n_terms, target=target)
    else:
        chosen = _check_positions(positions, order, n_terms)
    if not chosen:
        raise ValueError("the inter component needs at least one term")
    whitelist = WHITELISTS[order]
    terms = tuple(
        _draw_term(dgp_seed, reference, number, position, whitelist[position], target)
        for number, position in enumerate(chosen, start=1)
    )
    view = reference.view
    zeros = frozen(np.zeros(len(DESIGN_COLUMNS)))
    used = {name for term in terms for name in term.features}
    covered = tuple(name for name in NUMERIC_FEATURES if name in used)
    categorical = tuple(name for name in CATEGORICAL_FEATURES if name in used)
    bases = {name: additive_basis(reference, name) for name in covered}
    sizes = {name: len(knots) - degree - 1 for name, (degree, knots) in bases.items()}
    draft = InterComponent(
        order=order,
        terms=terms,
        centre=reference.centre,
        scale=reference.scale,
        fit=zeros,
        splines=tuple(
            Spline(name, bases[name][0], bases[name][1], np.zeros(sizes[name])) for name in covered
        ),
        mean=0.0,
        sd=1.0,
        condition=1.0,
        target=target,
    )
    products = draft.raw(view)

    # The additive functions of the term features: the level columns of the categorical
    # features and the basis of the numeric ones (which reproduces t_j), one function less
    # per feature; the intercept is added by the solver. Nothing of the other features.
    width = sum(len(CATEGORIES[name]) - 1 for name in categorical)
    width += sum(size - 1 for size in sizes.values())
    work = np.empty((reference.n, width + 1), dtype=np.float64, order="F")
    labels = _level_columns(reference, work, categorical)
    n_levels = len(labels)
    kept: dict[str, list[int]] = {}
    for name in covered:  # a loop over features
        degree, knots = bases[name]
        block = spline_basis(knots, degree, view.t(name))
        dropped = int(np.argmax(block.sum(axis=0)))
        kept[name] = [index for index in range(sizes[name]) if index != dropped]
        work[:, len(labels) : len(labels) + len(kept[name])] = block[:, kept[name]]
        labels.extend(f"{name}: basis function {index}" for index in kept[name])
    work[:, width] = products
    coef, intercept, condition = solve_centred(work, labels, what="inter")
    del work

    # Store the fit as a function of the features, every spline shifted to mean zero on R.
    fit = design_coefficients(reference, labels[:n_levels], coef[:n_levels, 0], float(intercept[0]))
    splines = []
    start = n_levels
    for name in covered:
        values = np.zeros(sizes[name], dtype=np.float64)
        values[kept[name]] = coef[start : start + len(kept[name]), 0]
        start += len(kept[name])
        spline = Spline(name, bases[name][0], bases[name][1], values)
        shift = float(np.mean(spline(view.t(name))))
        splines.append(spline.shifted(-shift))
        fit[0] += shift
    component = replace(draft, fit=fit, splines=tuple(splines), condition=condition)
    # The draft has mean 0 and sd 1, so this is the products minus their additive fit.
    mean, sd = residual_scale(component(view), moments(products)[1], what="the inter component")
    return replace(component, mean=mean, sd=sd)
