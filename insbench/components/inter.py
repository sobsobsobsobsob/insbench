r"""Component ``inter``: products of bounded factors, orthogonal to every additive function.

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
\sigma_j)`, high for young drivers ("youth"), and :math:`\sigma_k = +1`: a
powerful car raises the risk more for a young driver.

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
        \sum_k \sigma_k\, \omega''_k\, \tilde p_k \,\Big|\,
        [X_\text{lin},\ z_\text{nonlin},\ S]\Big)

(spec §5.4, D-016). :math:`S` holds an additive basis for every feature of the
selected terms, so the residual is a pure interaction: no additive model in
those features can represent it. The saturation acts on one term at a time,
before the residualisation, so that property is untouched.
:math:`z_\text{nonlin}` is part of the design only if the ``nonlin`` component
has a positive weight (D-024).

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
arguments are clamped to it. Categorical features need no extra columns: their
one-hot columns are in the linear design.

Least squares
-------------
The design is full rank by construction. Three kinds of redundant columns are
dropped: the column :math:`t_j` of every numeric feature with a basis (the
basis reproduces :math:`t_j`); one basis function per feature, the one with the
largest sum (the basis sums to the intercept); the one-hot columns of
:math:`S` (already in the linear design). The fit is stored as a function of
the features: coefficients on the linear design and one spline per feature,
each shifted to mean zero on the reference sample, which makes the stored
coefficients independent of the dropped function.

:math:`z_\text{nonlin}` is close to the span of the other columns when all its
features have a basis, so it is not put into the factorisation. The products
and :math:`z_\text{nonlin}` are both residualised on the well-conditioned
additive design, and the residual of the products is then made orthogonal to
the residual of :math:`z_\text{nonlin}`; this is the same projection.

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
"""

import math
from collections.abc import Mapping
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
    IntArray,
    frozen,
    moments,
    residual_scale,
    saturate,
    solve_centred,
    spread,
)
from insbench.portfolio import (
    CATEGORICAL_FEATURES,
    CATEGORIES,
    DESIGN_COLUMNS,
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


def select_terms(dgp_seed: int, order: int, n_terms: int) -> tuple[int, ...]:
    """Return the whitelist positions of the interaction terms of a world.

    Parameters
    ----------
    dgp_seed : int
        World seed; the stream ``inter/pairs`` or ``inter/triples`` is used.
    order : int
        2 or 3.
    n_terms : int
        Number of terms, from 0 to the size of the whitelist.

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
    if order not in WHITELISTS:
        raise ValueError(f"interaction_order must be 2 or 3, got {order!r}")
    size = len(WHITELISTS[order])
    if not 0 <= n_terms <= size:
        raise ValueError(f"n_interactions must be from 0 to {size}, got {n_terms!r}")
    ranks = world_stream(dgp_seed, "inter", _STREAM[order]).random(size)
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
        then +1.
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
        Additive fit of the weighted sum of products, linear part: 39
        coefficients on `insbench.portfolio.DESIGN_COLUMNS`.
    splines : tuple of Spline
        Additive fit, one function per numeric feature of the terms, each with
        mean zero on the reference sample.
    on_nonlin : float or None
        Coefficient of :math:`z_\text{nonlin}` in the fit; ``None`` if the
        world has no ``nonlin`` component.
    mean, sd : float
        Mean (zero up to rounding) and standard deviation of the residual on
        the reference sample.
    condition : float
        Condition number of the additive design on the reference sample
        (diagnostic).
    nonlin_share : float or None
        Share of the variance of :math:`z_\text{nonlin}` that the additive
        design does not reproduce (diagnostic); ``None`` without ``nonlin``.

    Examples
    --------
    >>> from insbench.config import resolve_knobs
    >>> from insbench.world import build_world
    >>> world = build_world(resolve_knobs(2), dgp_seed=7, n_ref=5_000)
    >>> X, _ = world.reference_sample()
    >>> parts = world.components(X)
    >>> bool(abs((parts["inter"] * parts["nonlin"]).mean()) < 1e-9)
    True
    >>> len(world.inter.terms), world.inter.order
    (3, 2)
    """

    order: int
    terms: tuple[InterTerm, ...]
    centre: FloatArray
    scale: FloatArray
    fit: FloatArray
    splines: tuple[Spline, ...]
    on_nonlin: float | None
    mean: float
    sd: float
    condition: float
    nonlin_share: float | None

    def __post_init__(self) -> None:
        put = object.__setattr__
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
        if not (math.isfinite(self.mean) and math.isfinite(self.sd) and self.sd > 0.0):
            raise ValueError("inter: mean must be finite and sd positive")

    @property
    def basis_features(self) -> tuple[str, ...]:
        """Numeric features of the terms, in the order of the linear design."""
        used = {name for term in self.terms for name in term.features}
        return tuple(name for name in NUMERIC_FEATURES if name in used)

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

    def __call__(self, view: FeatureView, z_nonlin: FloatArray | None = None) -> FloatArray:
        r"""Evaluate :math:`z_\text{inter}` for the policies of `view`.

        Parameters
        ----------
        view : FeatureView
            The policies.
        z_nonlin : numpy.ndarray, optional
            :math:`z_\text{nonlin}` of the same policies; required if the
            world has a ``nonlin`` component.

        Returns
        -------
        numpy.ndarray
            One value per policy.
        """
        total = self.raw(view)
        total -= design_dot(view, self.fit)
        for spline in self.splines:
            total -= spline(view.t(spline.feature))
        if self.on_nonlin is not None:
            if z_nonlin is None:
                raise ValueError("inter was orthogonalised against nonlin and needs z_nonlin")
            total -= self.on_nonlin * z_nonlin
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
            ``order``; ``terms`` (whitelist position, factors, weight, sign,
            whether the driver-age factor is reversed, categorical scores,
            moments of the product); ``numeric`` (centre
            and scale of every ``t_j``); ``fit`` with ``linear`` (one
            coefficient per design column), ``splines`` and ``on_nonlin``;
            ``mean``, ``sd``, ``condition`` and ``nonlin_share``.
        """
        return {
            "order": self.order,
            "terms": [term.to_dict() for term in self.terms],
            "numeric": {
                name: {"centre": float(self.centre[index]), "scale": float(self.scale[index])}
                for index, name in enumerate(NUMERIC_FEATURES)
            },
            "fit": {
                "linear": dict(zip(DESIGN_COLUMNS, self.fit.tolist(), strict=True)),
                "splines": [spline.to_dict() for spline in self.splines],
                "on_nonlin": self.on_nonlin,
            },
            "mean": self.mean,
            "sd": self.sd,
            "condition": self.condition,
            "nonlin_share": self.nonlin_share,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InterComponent":
        """Rebuild the component from `to_dict` output."""
        numeric = data["numeric"]
        fit = data["fit"]
        on_nonlin = fit["on_nonlin"]
        share = data["nonlin_share"]
        return cls(
            order=int(data["order"]),
            terms=tuple(InterTerm.from_dict(term) for term in data["terms"]),
            centre=frozen([numeric[name]["centre"] for name in NUMERIC_FEATURES]),
            scale=frozen([numeric[name]["scale"] for name in NUMERIC_FEATURES]),
            fit=frozen([fit["linear"][name] for name in DESIGN_COLUMNS]),
            splines=tuple(Spline.from_dict(spline) for spline in fit["splines"]),
            on_nonlin=None if on_nonlin is None else float(on_nonlin),
            mean=float(data["mean"]),
            sd=float(data["sd"]),
            condition=float(data["condition"]),
            nonlin_share=None if share is None else float(share),
        )


def _draw_term(
    dgp_seed: int, reference: Reference, number: int, position: int, features: tuple[str, ...]
) -> InterTerm:
    stream = world_stream(dgp_seed, "inter", f"term_{number:02d}")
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


def build_inter(
    dgp_seed: int,
    reference: Reference,
    *,
    order: int,
    n_terms: int,
    z_nonlin: FloatArray | None = None,
) -> InterComponent:
    r"""Draw the ``inter`` component of a world and orthogonalise it on the reference sample.

    Parameters
    ----------
    dgp_seed : int
        World seed; the streams ``inter/pairs`` or ``inter/triples`` and
        ``inter/term_<kk>`` are used.
    reference : Reference
        The reference sample.
    order : int
        The knob ``interaction_order``.
    n_terms : int
        The knob ``n_interactions``, at least 1.
    z_nonlin : numpy.ndarray, optional
        :math:`z_\text{nonlin}` on the reference sample if the world has a
        ``nonlin`` component.

    Returns
    -------
    InterComponent
        ``z_inter`` has mean 0 and standard deviation 1 on the reference
        sample and is orthogonal there to the linear design, to
        :math:`z_\text{nonlin}` and to the additive basis.

    Raises
    ------
    WorldError
        If a factor or product is (almost) constant, the additive design is
        ill-conditioned, or (almost) nothing of the products or of
        :math:`z_\text{nonlin}` is left after the additive fit.
    """
    chosen = select_terms(dgp_seed, order, n_terms)
    if not chosen:
        raise ValueError("the inter component needs at least one term")
    whitelist = WHITELISTS[order]
    terms = tuple(
        _draw_term(dgp_seed, reference, number, position, whitelist[position])
        for number, position in enumerate(chosen, start=1)
    )
    view = reference.view
    zeros = frozen(np.zeros(len(DESIGN_COLUMNS)))
    covered = tuple(
        name for name in NUMERIC_FEATURES if any(name in term.features for term in terms)
    )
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
        on_nonlin=None,
        mean=0.0,
        sd=1.0,
        condition=1.0,
        nonlin_share=None,
    )
    products = draft.raw(view)

    n_targets = 1 if z_nonlin is None else 2
    width = len(DESIGN_COLUMNS) - 1 - len(covered) + sum(size - 1 for size in sizes.values())
    work = np.empty((reference.n, width + n_targets), dtype=np.float64, order="F")
    labels = linear_columns(reference, work, skip=covered)
    n_linear = len(labels)
    kept: dict[str, list[int]] = {}
    for name in covered:  # a loop over features
        degree, knots = bases[name]
        block = spline_basis(knots, degree, view.t(name))
        dropped = int(np.argmax(block.sum(axis=0)))
        kept[name] = [index for index in range(sizes[name]) if index != dropped]
        work[:, len(labels) : len(labels) + len(kept[name])] = block[:, kept[name]]
        labels.extend(f"{name}: basis function {index}" for index in kept[name])
    work[:, width] = products
    if z_nonlin is not None:
        work[:, width + 1] = z_nonlin
    coef, intercept, condition = solve_centred(work, labels, what="inter")
    del work

    def fitted(target: int) -> tuple[FloatArray, list[Spline]]:
        """Return the additive fit of one target, every spline shifted to mean zero on R."""
        linear = design_coefficients(
            reference, labels[:n_linear], coef[:n_linear, target], float(intercept[target])
        )
        splines = []
        start = n_linear
        for name in covered:
            values = np.zeros(sizes[name], dtype=np.float64)
            values[kept[name]] = coef[start : start + len(kept[name]), target]
            start += len(kept[name])
            spline = Spline(name, bases[name][0], bases[name][1], values)
            shift = float(np.mean(spline(view.t(name))))
            splines.append(spline.shifted(-shift))
            linear[0] += shift
        return linear, splines

    fit, splines = fitted(0)
    on_nonlin: float | None = None
    nonlin_share: float | None = None
    if z_nonlin is not None:
        # The draft has mean 0 and sd 1, so this is the products minus their additive fit.
        residual = replace(draft, fit=fit, splines=tuple(splines))(view)
        nonlin_fit, nonlin_splines = fitted(1)
        outside = z_nonlin - design_dot(view, nonlin_fit)
        for spline in nonlin_splines:
            outside -= spline(view.t(spline.feature))
        total_sd = moments(z_nonlin)[1]
        _, outside_sd = residual_scale(
            outside, total_sd, what="the nonlin component, in the additive design of inter,"
        )
        nonlin_share = (outside_sd / total_sd) ** 2
        on_nonlin = float(np.mean(residual * outside)) / float(np.mean(outside * outside))
        fit = fit - on_nonlin * nonlin_fit
        splines = [
            Spline(a.feature, a.degree, a.knots, a.coef - on_nonlin * b.coef)
            for a, b in zip(splines, nonlin_splines, strict=True)
        ]
    component = replace(
        draft,
        fit=fit,
        splines=tuple(splines),
        on_nonlin=on_nonlin,
        condition=condition,
        nonlin_share=nonlin_share,
    )
    mean, sd = residual_scale(
        component(view, z_nonlin), moments(products)[1], what="the inter component"
    )
    return replace(component, mean=mean, sd=sd)
