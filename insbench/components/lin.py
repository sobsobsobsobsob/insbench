r"""Component ``lin``: linear effects of the numeric features, level effects of the others.

.. math::

    r_\text{lin}(x) = \sum_j b_j \frac{t_j(x) - c_j}{\sigma_j} + \sum_v \gamma_{v, x_v},
    \qquad
    z_\text{lin} = \frac{r_\text{lin} - \operatorname{mean}_R r_\text{lin}}
                        {\operatorname{sd}_R r_\text{lin}}

(spec §5.2). :math:`c_j` and :math:`\sigma_j` are the mean and standard
deviation of :math:`t_j` on the reference sample; they only put the six
numeric features on one scale. The coefficients carry plausible signs
(`LINEAR_SIGNS`) and random magnitudes; every level of a categorical feature,
the reference level included, gets a normal effect.

The same code builds the ``lin`` component of the true severity (spec §10.3):
its signs are those of the frequency except for ``density``, which lowers the
severity (`LINEAR_SIGNS` ``["severity"]``), and it draws from the streams
``sev_lin/...`` instead of ``lin/...``. The concept-drift world (spec §12.8)
builds its ``lin`` with the target ``"drift"``: the frequency's signs, drawn
from ``drift_lin/...``.

Streams (world, one per feature, so nothing shifts when a feature is added):
``lin/<numeric feature>`` gives one uniform, the magnitude of :math:`b_j`;
``lin/<categorical feature>`` gives one standard normal per level. The severity
uses ``sev_lin/<feature>`` and the drift world ``drift_lin/<feature>``, with the
same draws.

The wide family (``world_structure = "wide"``, spec §14.2.4) reads the same
streams with the same draws, the magnitude as ``uniform(0.0, 1.0)`` (the same
double), and maps it log-uniformly to `WIDE_COEFFICIENT_RANGE`. From the new
sub-streams ``<root>/<feature>/wide`` (two uniforms each, the nine truth
features in the order of the linear design, after the v0.4 streams) it draws
whether a feature acts (always for `insbench.components.shapes.CORE_FEATURES`,
otherwise with probability `insbench.components.shapes.WIDE_ACTIVITY`) and a
scale of the level effects of a categorical feature (`LEVEL_SCALE_RANGE`,
log-uniform; drawn and unused for a numeric feature). An inactive feature has
the effect ``+0.0``. The drift world of a wide world copies the activity and
the level scales of the base world (spec §14.2.7) and draws only what v0.4
draws.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Final

import numpy as np

from insbench.components._features import FeatureView, Reference
from insbench.components._numerics import FloatArray, check_target, frozen, spread, stream_root
from insbench.components.shapes import (
    CORE_FEATURES,
    WIDE_ACTIVITY,
    check_base,
    check_world_structure,
    log_uniform_at,
)
from insbench.portfolio import (
    CATEGORICAL_FEATURES,
    CATEGORIES,
    DESIGN_COLUMNS,
    DESIGN_SLICES,
    LINEAR_SIGN,
    NUMERIC_FEATURES,
)
from insbench.rng import world_stream

__all__ = [
    "COEFFICIENT_RANGE",
    "LEVEL_SCALE_RANGE",
    "LEVEL_SD",
    "LINEAR_SIGNS",
    "SEVERITY_LINEAR_SIGN",
    "WIDE_COEFFICIENT_RANGE",
    "LinComponent",
    "WideLin",
    "build_lin",
]

COEFFICIENT_RANGE: Final[tuple[float, float]] = (0.3, 1.0)
"""Range of the magnitude of a numeric coefficient :math:`b_j` (uniform)."""

WIDE_COEFFICIENT_RANGE: Final[tuple[float, float]] = (0.5, 1.0)
"""Range of :math:`|b_j|` in the wide family (log-uniform; spec §14.2.4; prov.)."""

LEVEL_SCALE_RANGE: Final[tuple[float, float]] = (0.5, 1.25)
"""Range of the scale :math:`s_v` of the level effects in the wide family (log-uniform; prov.)."""

_TRUTH_FEATURES: Final[tuple[str, ...]] = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)

LEVEL_SD: Final[Mapping[str, float]] = MappingProxyType(
    {"vehicle_brand": 0.25, "fuel": 0.20, "region": 0.30}
)
r"""Standard deviation :math:`\tau_v` of the level effects of each categorical feature."""

SEVERITY_LINEAR_SIGN: Final[Mapping[str, int]] = MappingProxyType({**LINEAR_SIGN, "density": -1})
"""Sign of the linear effect of ``t_j`` on the log severity (spec §10.3).

Those of the frequency (`insbench.portfolio.LINEAR_SIGN`) except ``density``:
claims in dense areas are more frequent but smaller.
"""

LINEAR_SIGNS: Final[Mapping[str, Mapping[str, int]]] = MappingProxyType(
    {"frequency": LINEAR_SIGN, "severity": SEVERITY_LINEAR_SIGN, "drift": LINEAR_SIGN}
)
"""Signs of the linear effects for each component target.

The targets of the truth, and the drift world (spec §12.8), which has the
frequency's signs.
"""


def _is_positive_zero(value: float) -> bool:
    """Whether `value` is ``+0.0`` (an inactive effect is never ``-0.0``)."""
    return value == 0.0 and math.copysign(1.0, value) > 0.0


@dataclass(frozen=True, eq=False)
class WideLin:
    r"""The structure of a wide ``lin`` component (spec §14.2.4).

    Parameters
    ----------
    active : mapping of str to bool
        :math:`a_f` for the nine truth features, in the order of the linear
        design; the features of `insbench.components.shapes.CORE_FEATURES`
        are always active.
    level_scale : mapping of str to float
        :math:`s_v > 0` for the three categorical features.

    Raises
    ------
    TypeError, ValueError
        If a field is of the wrong kind, a key is missing or unexpected, a
        core feature is inactive or a scale is not positive and finite.
    """

    active: Mapping[str, bool]
    level_scale: Mapping[str, float]

    def __post_init__(self) -> None:
        if not isinstance(self.active, Mapping) or not isinstance(self.level_scale, Mapping):
            raise TypeError("lin: active and level_scale of a wide component must be mappings")
        if set(self.active) != set(_TRUTH_FEATURES) or len(self.active) != len(_TRUTH_FEATURES):
            raise ValueError(f"lin: active needs exactly the features {_TRUTH_FEATURES}")
        if not all(isinstance(self.active[name], bool | np.bool_) for name in _TRUTH_FEATURES):
            raise TypeError("lin: the activity of a feature must be a bool")
        active = {name: bool(self.active[name]) for name in _TRUTH_FEATURES}
        inactive_core = [name for name in CORE_FEATURES if not active[name]]
        if inactive_core:
            raise ValueError(f"lin: the core features {inactive_core} must be active")
        scales = set(self.level_scale)
        if scales != set(CATEGORICAL_FEATURES) or len(self.level_scale) != len(scales):
            raise ValueError(f"lin: level_scale needs exactly the features {CATEGORICAL_FEATURES}")
        level_scale = {}
        for name in CATEGORICAL_FEATURES:
            value = self.level_scale[name]
            if isinstance(value, bool) or not isinstance(value, int | float | np.floating):
                raise TypeError(f"lin: the level scale of {name!r} must be a real number")
            if not (math.isfinite(float(value)) and float(value) > 0.0):
                raise ValueError(f"lin: the level scale of {name!r} must be positive and finite")
            level_scale[name] = float(value)
        object.__setattr__(self, "active", MappingProxyType(active))
        object.__setattr__(self, "level_scale", MappingProxyType(level_scale))

    def to_dict(self) -> dict[str, Any]:
        """Return the card key ``"wide"`` of a wide component (inverse: `from_dict`)."""
        return {"active": dict(self.active), "level_scale": dict(self.level_scale)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "WideLin":
        """Rebuild the structure from `to_dict` output."""
        return cls(active=dict(data["active"]), level_scale=dict(data["level_scale"]))


@dataclass(frozen=True, eq=False)
class LinComponent:
    r"""The ``lin`` component of a world.

    Parameters
    ----------
    coefficients : array-like
        :math:`b_j` for the numeric features, in the order of
        `insbench.portfolio.NUMERIC_FEATURES`; the sign is included.
    centre, scale : array-like
        :math:`c_j` and :math:`\sigma_j`: mean and standard deviation of
        :math:`t_j` on the reference sample, same order.
    level_effects : mapping of str to array-like
        :math:`\gamma_v`: one effect per level of ``vehicle_brand``, ``fuel``
        and ``region``, in the order of the category lists.
    mean, sd : float
        Mean and standard deviation of :math:`r_\text{lin}` on the reference
        sample.
    target : str, default "frequency"
        ``"frequency"``, ``"severity"`` or ``"drift"`` (the concept-drift
        world, spec §12.8). The sign of every numeric coefficient must be
        that of ``LINEAR_SIGNS[target]``.
    wide : WideLin or None, default None
        The structure of a component of the wide family (spec §14.2.4);
        ``None`` for the narrow family of v0.1-v0.4. In a wide component an
        inactive numeric feature has the coefficient ``+0.0`` and an inactive
        categorical feature the level effects ``+0.0``; an active coefficient
        has the sign of its target.

    Raises
    ------
    ValueError
        If a parameter is invalid, a numeric coefficient does not have the
        sign of its target, or an inactive feature of a wide component has an
        effect other than ``+0.0``.

    Examples
    --------
    >>> from insbench.config import resolve_knobs
    >>> from insbench.world import build_world
    >>> world = build_world(resolve_knobs(0), dgp_seed=7, n_ref=5_000)
    >>> X, _ = world.reference_sample()
    >>> z = world.components(X)["lin"]
    >>> bool(abs(z.mean()) < 1e-12), bool(abs(z.std() - 1.0) < 1e-12)
    (True, True)
    >>> bool(world.lin.coefficients[0] < 0)  # driver_age lowers the risk
    True
    """

    coefficients: FloatArray
    centre: FloatArray
    scale: FloatArray
    level_effects: Mapping[str, FloatArray]
    mean: float
    sd: float
    target: str = "frequency"
    wide: WideLin | None = None

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "target", check_target(self.target, drift=True))
        if self.wide is not None and not isinstance(self.wide, WideLin):
            raise TypeError(f"lin: wide must be a WideLin or None, got {type(self.wide).__name__}")
        size = len(NUMERIC_FEATURES)
        for name in ("coefficients", "centre", "scale"):
            values = frozen(getattr(self, name))
            if values.shape != (size,) or not np.isfinite(values).all():
                raise ValueError(f"lin: {name} must hold {size} finite numbers")
            put(self, name, values)
        if not (self.scale > 0.0).all():
            raise ValueError("lin: scale must be positive")
        signs = LINEAR_SIGNS[self.target]
        active = None if self.wide is None else self.wide.active
        wrong = [
            name
            for name, value in zip(NUMERIC_FEATURES, self.coefficients.tolist(), strict=True)
            if (active is None or active[name]) and np.sign(value) != signs[name]
        ]
        if wrong:
            raise ValueError(f"lin: the coefficients of {wrong} lack the {self.target} signs")
        effects = {}
        for name in CATEGORICAL_FEATURES:
            if name not in self.level_effects:
                raise ValueError(f"lin: level_effects lacks {name!r}")
            values = frozen(self.level_effects[name])
            if values.shape != (len(CATEGORIES[name]),) or not np.isfinite(values).all():
                raise ValueError(
                    f"lin: level_effects[{name!r}] must hold one finite number per level"
                )
            effects[name] = values
        put(self, "level_effects", MappingProxyType(effects))
        if active is not None:
            values_of = dict(zip(NUMERIC_FEATURES, self.coefficients.tolist(), strict=True))
            nonzero = [
                name
                for name in _TRUTH_FEATURES
                if not active[name]
                and not all(
                    _is_positive_zero(value)
                    for value in (
                        [values_of[name]] if name in values_of else effects[name].tolist()
                    )
                )
            ]
            if nonzero:
                raise ValueError(
                    f"lin: the inactive features {nonzero} of a wide component must have the "
                    f"effect +0.0"
                )
        put(self, "mean", float(self.mean))
        put(self, "sd", float(self.sd))
        if not (np.isfinite(self.mean) and np.isfinite(self.sd) and self.sd > 0.0):
            raise ValueError("lin: mean must be finite and sd positive")

    def raw(self, view: FeatureView) -> FloatArray:
        r"""Evaluate :math:`r_\text{lin}` for the policies of `view`."""
        out = np.zeros(view.n, dtype=np.float64)
        for index, name in enumerate(NUMERIC_FEATURES):
            out += float(self.coefficients[index]) * (
                (view.t(name) - float(self.centre[index])) / float(self.scale[index])
            )
        for name in CATEGORICAL_FEATURES:
            out += self.level_effects[name][view.codes(name)]
        return out

    def __call__(self, view: FeatureView) -> FloatArray:
        r"""Evaluate :math:`z_\text{lin}` for the policies of `view`."""
        return (self.raw(view) - self.mean) / self.sd

    def design_coefficients(self) -> FloatArray:
        """Return ``z_lin`` as coefficients of the linear design.

        Returns
        -------
        numpy.ndarray
            Shape ``(39,)``, in the order of
            `insbench.portfolio.DESIGN_COLUMNS`:
            ``z_lin(x) = linear_design(x) @ coefficients`` up to rounding. The
            slope of ``t_j`` is ``b_j / (sigma_j * sd)``, the coefficient of a
            level is its effect minus the reference level's, divided by ``sd``,
            and the intercept collects the rest (spec §8.4 with ``k = 1 / sd``).
        """
        out = np.zeros(len(DESIGN_COLUMNS), dtype=np.float64)
        constant = -self.mean
        for index, name in enumerate(NUMERIC_FEATURES):
            slope = float(self.coefficients[index]) / float(self.scale[index])
            out[DESIGN_SLICES[name].start] = slope
            constant -= slope * float(self.centre[index])
        for name in CATEGORICAL_FEATURES:
            effects = self.level_effects[name]
            out[DESIGN_SLICES[name]] = effects[1:] - effects[0]
            constant += float(effects[0])
        out[0] = constant
        return out / self.sd

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready description (inverse: `from_dict`).

        Returns
        -------
        dict
            ``target`` (only for the severity and the drift world; a
            description without it is a frequency component); ``numeric``: per feature its
            ``coefficient``, ``centre`` and ``scale``; ``levels``: per
            categorical feature the effect of every level; ``mean`` and ``sd``
            of the raw sum on the reference sample; for a wide component only,
            ``wide`` (`WideLin.to_dict`: ``active`` per truth feature and
            ``level_scale`` per categorical feature).
        """
        head = {} if self.target == "frequency" else {"target": self.target}
        data = head | {
            "numeric": {
                name: {
                    "coefficient": float(self.coefficients[index]),
                    "centre": float(self.centre[index]),
                    "scale": float(self.scale[index]),
                }
                for index, name in enumerate(NUMERIC_FEATURES)
            },
            "levels": {
                name: dict(zip(CATEGORIES[name], self.level_effects[name].tolist(), strict=True))
                for name in CATEGORICAL_FEATURES
            },
            "mean": self.mean,
            "sd": self.sd,
        }
        if self.wide is not None:
            data["wide"] = self.wide.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LinComponent":
        """Rebuild the component from `to_dict` output."""
        numeric = data["numeric"]
        levels = data["levels"]
        wide = data.get("wide")
        return cls(
            coefficients=frozen([numeric[name]["coefficient"] for name in NUMERIC_FEATURES]),
            centre=frozen([numeric[name]["centre"] for name in NUMERIC_FEATURES]),
            scale=frozen([numeric[name]["scale"] for name in NUMERIC_FEATURES]),
            level_effects={
                name: frozen([levels[name][level] for level in CATEGORIES[name]])
                for name in CATEGORICAL_FEATURES
            },
            mean=float(data["mean"]),
            sd=float(data["sd"]),
            target=data.get("target", "frequency"),
            wide=None if wide is None else WideLin.from_dict(wide),
        )


def build_lin(
    dgp_seed: int,
    reference: Reference,
    *,
    target: str = "frequency",
    world_structure: str = "narrow",
    base: LinComponent | None = None,
) -> LinComponent:
    """Draw the ``lin`` component of a world and standardise it on the reference sample.

    Parameters
    ----------
    dgp_seed : int
        World seed; the streams ``lin/<feature>`` are used for the frequency,
        ``sev_lin/<feature>`` for the severity and ``drift_lin/<feature>`` for
        the drift world; under ``"wide"`` also ``<root>/<feature>/wide``
        (not for the drift world).
    reference : Reference
        The reference sample.
    target : str, default "frequency"
        ``"frequency"``, ``"severity"`` or ``"drift"``: the stream root and
        the signs (`LINEAR_SIGNS`).
    world_structure : str, default "narrow"
        The knob ``world_structure``: ``"narrow"`` is the component of v0.4,
        bit for bit; ``"wide"`` that of spec §14.2.4.
    base : LinComponent or None, default None
        The base world's wide component, required exactly for the drift world
        of a wide world (target ``"drift"`` and ``"wide"``), whose activity
        and level scales it copies (spec §14.2.7).

    Returns
    -------
    LinComponent
        With ``mean`` and ``sd`` such that ``z_lin`` has mean 0 and standard
        deviation 1 on the reference sample.

    Raises
    ------
    TypeError
        If `world_structure` is not a ``str`` or `base` is not a wide
        `LinComponent`.
    ValueError
        If `world_structure` is invalid, or `base` is given where it is not
        required or missing where it is.
    WorldError
        If the raw sum has (near) zero variance on the reference sample.

    Examples
    --------
    >>> from insbench.components import Reference
    >>> from insbench.components.lin import build_lin
    >>> from insbench.world import reference_sample
    >>> reference = Reference(*reference_sample(7, n_ref=2_000))
    >>> wide = build_lin(7, reference, world_structure="wide")
    >>> wide.wide.active["driver_age"], wide.wide.active["bonus_malus"]  # the core
    (True, True)
    >>> drift = build_lin(7, reference, target="drift", world_structure="wide", base=wide)
    >>> drift.wide.to_dict() == wide.wide.to_dict()
    True
    """
    structure = check_world_structure(world_structure)
    required = check_base(base, target=target, world_structure=structure)
    if required and (not isinstance(base, LinComponent) or base.wide is None):
        raise TypeError("base must be the wide lin component of the base world")
    if structure == "wide":
        return _build_wide_lin(dgp_seed, reference, target, base)
    root = stream_root("lin", target)
    signs = LINEAR_SIGNS[target]
    low, high = COEFFICIENT_RANGE
    coefficients = [
        signs[name] * float(world_stream(dgp_seed, root, name).uniform(low, high))
        for name in NUMERIC_FEATURES
    ]
    effects = {
        name: frozen(
            LEVEL_SD[name]
            * world_stream(dgp_seed, root, name).standard_normal(len(CATEGORIES[name]))
        )
        for name in CATEGORICAL_FEATURES
    }
    draft = LinComponent(
        coefficients=frozen(coefficients),
        centre=reference.centre,
        scale=reference.scale,
        level_effects=effects,
        mean=0.0,
        sd=1.0,
        target=target,
    )
    mean, sd = spread(draft.raw(reference.view), scale=low, what="the lin component")
    return replace(draft, mean=mean, sd=sd)


def _build_wide_lin(
    dgp_seed: int, reference: Reference, target: str, base: LinComponent | None
) -> LinComponent:
    """Build a wide ``lin`` component (spec §14.2.4); `base` is the drift world's base."""
    root = stream_root("lin", target)
    signs = LINEAR_SIGNS[target]
    low, high = WIDE_COEFFICIENT_RANGE
    # The v0.4 streams in v0.4 order with the same draws: the magnitude is the one double
    # that v0.4 maps by uniform(0.3, 1.0), read as uniform(0.0, 1.0).
    magnitudes = {
        name: log_uniform_at(low, high, float(world_stream(dgp_seed, root, name).uniform(0.0, 1.0)))
        for name in NUMERIC_FEATURES
    }
    normals = {
        name: world_stream(dgp_seed, root, name).standard_normal(len(CATEGORIES[name]))
        for name in CATEGORICAL_FEATURES
    }
    if base is not None:
        assert base.wide is not None  # checked by build_lin
        structure = base.wide
    else:
        # The new sub-streams, after the v0.4 ones: activity, then the level scale (drawn and
        # unused for a numeric feature, so the nine streams have one layout).
        draws = {
            name: world_stream(dgp_seed, root, name, "wide").random(2).tolist()
            for name in _TRUTH_FEATURES
        }
        structure = WideLin(
            active={
                name: name in CORE_FEATURES or draws[name][0] < WIDE_ACTIVITY
                for name in _TRUTH_FEATURES
            },
            level_scale={
                name: log_uniform_at(*LEVEL_SCALE_RANGE, draws[name][1])
                for name in CATEGORICAL_FEATURES
            },
        )
    active = structure.active
    coefficients = [
        signs[name] * magnitudes[name] if active[name] else 0.0 for name in NUMERIC_FEATURES
    ]
    effects = {
        name: frozen(LEVEL_SD[name] * structure.level_scale[name] * normals[name])
        if active[name]
        else frozen(np.zeros(len(CATEGORIES[name])))
        for name in CATEGORICAL_FEATURES
    }
    draft = LinComponent(
        coefficients=frozen(coefficients),
        centre=reference.centre,
        scale=reference.scale,
        level_effects=effects,
        mean=0.0,
        sd=1.0,
        target=target,
        wide=structure,
    )
    # The degeneracy guard at the lower end of the wide range; the two core coefficients are
    # never zero, so the raw sum is never constant for lack of an effect.
    mean, sd = spread(draft.raw(reference.view), scale=low, what="the lin component")
    return replace(draft, mean=mean, sd=sd)
