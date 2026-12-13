r"""Component ``lin``: linear effects of the numeric features, level effects of the others.

.. math::

    r_\text{lin}(x) = \sum_j b_j \frac{t_j(x) - c_j}{\sigma_j} + \sum_v \gamma_{v, x_v},
    \qquad
    z_\text{lin} = \frac{r_\text{lin} - \operatorname{mean}_R r_\text{lin}}
                        {\operatorname{sd}_R r_\text{lin}}

(spec §5.2). :math:`c_j` and :math:`\sigma_j` are the mean and standard
deviation of :math:`t_j` on the reference sample; they only put the six
numeric features on one scale. The coefficients carry plausible signs
(`insbench.portfolio.LINEAR_SIGN`) and random magnitudes; every level of a
categorical feature, the reference level included, gets a normal effect.

Streams (world, one per feature, so nothing shifts when a feature is added):
``lin/<numeric feature>`` gives one uniform, the magnitude of :math:`b_j`;
``lin/<categorical feature>`` gives one standard normal per level.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Final

import numpy as np

from insbench.components._features import FeatureView, Reference
from insbench.components._numerics import FloatArray, frozen, spread
from insbench.portfolio import (
    CATEGORICAL_FEATURES,
    CATEGORIES,
    DESIGN_COLUMNS,
    DESIGN_SLICES,
    LINEAR_SIGN,
    NUMERIC_FEATURES,
)
from insbench.rng import world_stream

__all__ = ["COEFFICIENT_RANGE", "LEVEL_SD", "LinComponent", "build_lin"]

COEFFICIENT_RANGE: Final[tuple[float, float]] = (0.3, 1.0)
"""Range of the magnitude of a numeric coefficient :math:`b_j` (uniform)."""

LEVEL_SD: Final[Mapping[str, float]] = MappingProxyType(
    {"vehicle_brand": 0.25, "fuel": 0.20, "region": 0.30}
)
r"""Standard deviation :math:`\tau_v` of the level effects of each categorical feature."""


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

    def __post_init__(self) -> None:
        put = object.__setattr__
        size = len(NUMERIC_FEATURES)
        for name in ("coefficients", "centre", "scale"):
            values = frozen(getattr(self, name))
            if values.shape != (size,) or not np.isfinite(values).all():
                raise ValueError(f"lin: {name} must hold {size} finite numbers")
            put(self, name, values)
        if not (self.scale > 0.0).all():
            raise ValueError("lin: scale must be positive")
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
            ``numeric``: per feature its ``coefficient``, ``centre`` and
            ``scale``; ``levels``: per categorical feature the effect of every
            level; ``mean`` and ``sd`` of the raw sum on the reference sample.
        """
        return {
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

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LinComponent":
        """Rebuild the component from `to_dict` output."""
        numeric = data["numeric"]
        levels = data["levels"]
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
        )


def build_lin(dgp_seed: int, reference: Reference) -> LinComponent:
    """Draw the ``lin`` component of a world and standardise it on the reference sample.

    Parameters
    ----------
    dgp_seed : int
        World seed; the streams ``lin/<feature>`` are used.
    reference : Reference
        The reference sample.

    Returns
    -------
    LinComponent
        With ``mean`` and ``sd`` such that ``z_lin`` has mean 0 and standard
        deviation 1 on the reference sample.

    Raises
    ------
    WorldError
        If the raw sum has (near) zero variance on the reference sample.
    """
    low, high = COEFFICIENT_RANGE
    coefficients = [
        LINEAR_SIGN[name] * float(world_stream(dgp_seed, "lin", name).uniform(low, high))
        for name in NUMERIC_FEATURES
    ]
    effects = {
        name: frozen(
            LEVEL_SD[name]
            * world_stream(dgp_seed, "lin", name).standard_normal(len(CATEGORIES[name]))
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
    )
    mean, sd = spread(draft.raw(reference.view), scale=low, what="the lin component")
    return replace(draft, mean=mean, sd=sd)
