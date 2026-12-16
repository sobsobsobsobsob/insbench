r"""Component ``vehicle_model``: one effect per vehicle model, centred within its brand.

.. math::

    \psi_j = \chi_j - \bar\chi_{b(j)},
    \qquad
    z_\text{vm}(x) = \frac{\psi_{m(x)} - \operatorname{mean}_R \psi}{\operatorname{sd}_R \psi}

(spec §12.4, D-094). :math:`\chi_j \sim N(0, 1)` is the draw of model
:math:`j`, :math:`b(j)` its brand and :math:`m(x)` the model of a policy.
:math:`\bar\chi_b` is the mean of :math:`\chi_{m(i)}` over the policies
:math:`i` of the reference sample :math:`R` of brand :math:`b` (policy-weighted,
sums by ``bincount``), and the mean and the population standard deviation of
:math:`\psi` are taken over the policies of :math:`R`. So
:math:`z_\text{vm} = \operatorname{std} \operatorname{res}(\chi_\text{model}
\mid D_\text{brand})`, the D-063 rule applied to the model's parent:

* on :math:`R` it has mean 0 and standard deviation 1, and its sum over the
  policies of each brand is 0 up to rounding, so it is orthogonal there to
  every function of the brand: the brand effects of ``lin`` keep their meaning
  and :math:`z_\text{vm}` is the deviation within the brand;
* every model has an effect, also a model without a policy in :math:`R`: the
  effects are the world's draws, not estimates;
* it is a function of the model alone and has no saturation (the table is
  finite);
* the centring is policy-weighted, so popular models vary less: in units of
  the draws, :math:`\operatorname{Var}(\psi_{b,k}) = 1 - 2 p_k + \sum_l p_l^2`
  given the shares :math:`p` of the models of brand :math:`b` in :math:`R`.
  For ``B12`` at 400 models (6 models) the standard deviation of
  :math:`z_\text{vm}` is about 0.69 for rank 001 and 1.11 for rank 006,
  against 1 over the policies of :math:`R`. The mean effect of every rank
  is 0.

Guards (spec §5.1): `WorldError` if :math:`\operatorname{sd}_R \psi \le
10^{-4}`, or if :math:`\psi` keeps no more than ``1e-6`` of the variance of
:math:`\chi_{m(i)}` on :math:`R`; either needs every brand to have a single
model with policies in :math:`R`.

The same code builds the ``vehicle_model`` component of the true severity
(D-108, the D-065 principle), with the same centring and standardisation and
independent draws. It has no direction.

Streams (world, one per brand, so raising ``n_vehicle_models`` keeps the first
draws of every brand): ``highcard/vehicle_model/b01`` ... ``b12`` give one
``standard_normal(m_b)`` each, the draws of the models of the brand in rank
order; the severity uses ``sev_highcard/vehicle_model/b<bb>`` with the same
draws. A component is built only when its weight is positive, and a component
rebuilt from its description (`VehicleModelComponent.from_dict`) creates no
stream.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np

from insbench.components._features import FeatureView, Reference
from insbench.components._numerics import (
    FloatArray,
    IntArray,
    check_target,
    frozen,
    moments,
    residual_scale,
    spread,
    stream_root,
)
from insbench.portfolio import CATEGORIES, vehicle_model_catalogue, vehicle_model_codes
from insbench.rng import check_seed, world_stream

__all__ = [
    "BRAND_STREAMS",
    "FEATURE",
    "VehicleModelComponent",
    "build_vehicle_model",
]

FEATURE: Final[str] = "vehicle_model"
"""The column of ``X`` the component reads, also the sub-stream of its draws."""

BRAND_STREAMS: Final[tuple[str, ...]] = tuple(
    f"b{index:02d}" for index in range(1, len(CATEGORIES["vehicle_brand"]) + 1)
)
"""Sub-streams of the draws, one per brand: ``b01`` (``B01``) ... ``b12`` (``B12``)."""

_KEYS: Final[tuple[str, ...]] = ("target", "n_vehicle_models", "draws", "brand_means", "mean", "sd")
_N_BRANDS: Final[int] = len(CATEGORIES["vehicle_brand"])


def _real(value: object, what: str) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise TypeError(f"vehicle_model: {what} must be a real number, got {type(value).__name__}")
    return float(value)


def _reals(values: object, what: str) -> list[float]:
    if not isinstance(values, list | tuple):
        raise TypeError(
            f"vehicle_model: {what} must be a list of numbers, got {type(values).__name__}"
        )
    return [_real(value, what) for value in values]  # a loop over models or brands


def _column_codes(view: FeatureView, n_vehicle_models: int) -> IntArray:
    frame = view.frame
    if FEATURE not in frame.columns:
        raise ValueError(f"X lacks the columns {[FEATURE]} needed by the truth")
    column: Any = frame[FEATURE]
    if getattr(column, "ndim", 1) != 1:
        raise ValueError(f"X must have exactly one column named {FEATURE!r}")
    return vehicle_model_codes(n_vehicle_models, column)


@dataclass(frozen=True, eq=False)
class VehicleModelComponent:
    r"""The ``vehicle_model`` component of a world.

    Build one with `build_vehicle_model`; rebuild one from its description with
    `from_dict`.

    Parameters
    ----------
    n_vehicle_models : int
        Size of the catalogue (`insbench.portfolio.vehicle_model_catalogue`).
    draws : array-like
        :math:`\chi_j`, one per model, in the order of the catalogue's labels
        (brand-major, then rank).
    brand_means : array-like
        :math:`\bar\chi_b`, one per brand ``B01`` ... ``B12``.
    mean, sd : float
        Mean and population standard deviation of :math:`\psi_{m(i)}` over the
        policies of the reference sample.
    target : str, default "frequency"
        ``"frequency"`` or ``"severity"``; the construction is the same for
        both, only the streams differ.

    Attributes
    ----------
    table : numpy.ndarray
        :math:`z_\text{vm}` of every model, in catalogue order (read-only):
        ``(draws - brand_means[b(j)] - mean) / sd``, computed with the same
        operations as at build time, so a component rebuilt by `from_dict`
        gives the same values bit for bit.

    Raises
    ------
    TypeError
        If `n_vehicle_models` is not an integer or `target` not a ``str``.
    ValueError
        If a parameter is invalid: a size outside
        `insbench.portfolio.VEHICLE_MODEL_RANGE`, a number of draws or brand
        means that does not match, a value that is not finite, or an sd that
        is not positive.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.components import FeatureView, Reference
    >>> from insbench.components.highcard import build_vehicle_model
    >>> from insbench.portfolio import sample_vehicle_models
    >>> from insbench.rng import world_stream
    >>> from insbench.world import reference_sample
    >>> X, exposure = reference_sample(7, n_ref=5_000)
    >>> ref_stream = lambda name: world_stream(7, "ref", name)
    >>> X["vehicle_model"] = sample_vehicle_models(ref_stream, X["vehicle_brand"], 400)
    >>> component = build_vehicle_model(7, Reference(X, exposure), 400)
    >>> z = component(FeatureView(X))
    >>> bool(abs(z.mean()) < 1e-12), bool(abs(z.std() - 1.0) < 1e-12)
    (True, True)
    >>> brand = X["vehicle_brand"].cat.codes.to_numpy()
    >>> bool(np.abs(np.bincount(brand, weights=z)).max() < 1e-9)  # orthogonal to the brand
    True
    """

    n_vehicle_models: int
    draws: FloatArray
    brand_means: FloatArray
    mean: float
    sd: float
    target: str = "frequency"
    table: FloatArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "target", check_target(self.target))
        catalogue = vehicle_model_catalogue(self.n_vehicle_models)
        put(self, "n_vehicle_models", catalogue.n_vehicle_models)
        n = catalogue.n_vehicle_models
        for name, size, what in (
            ("draws", n, "one per model"),
            ("brand_means", _N_BRANDS, "one per brand"),
        ):
            values = frozen(getattr(self, name))
            if values.shape != (size,) or not np.isfinite(values).all():
                raise ValueError(f"vehicle_model: {name} must hold {size} finite numbers, {what}")
            put(self, name, values)
        put(self, "mean", float(self.mean))
        put(self, "sd", float(self.sd))
        if not (math.isfinite(self.mean) and math.isfinite(self.sd) and self.sd > 0.0):
            raise ValueError("vehicle_model: mean must be finite and sd positive")
        centred = self.draws - self.brand_means[catalogue.brand_codes]
        table = (centred - self.mean) / self.sd
        table.setflags(write=False)
        put(self, "table", table)

    def codes(self, view: FeatureView) -> IntArray:
        """Return the validated model codes of the policies of `view`.

        Parameters
        ----------
        view : FeatureView
            The policies; the column ``vehicle_model`` is read.

        Returns
        -------
        numpy.ndarray
            int64 codes in the catalogue of `n_vehicle_models`
            (`insbench.portfolio.vehicle_model_codes`).

        Raises
        ------
        ValueError
            If the column is missing or duplicated, or a value is missing or
            not a label of the catalogue. Whether a model belongs to the
            policy's brand is not checked (spec §12.4).
        """
        return _column_codes(view, self.n_vehicle_models)

    def __call__(self, view: FeatureView) -> FloatArray:
        r"""Evaluate :math:`z_\text{vm}` for the policies of `view` (a lookup in `table`)."""
        return np.asarray(self.table[self.codes(view)], dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready description (inverse: `from_dict`).

        Returns
        -------
        dict
            ``target``; ``n_vehicle_models``; ``draws`` (one float per model,
            in the order of the catalogue's labels); ``brand_means`` (12
            floats, ``B01`` ... ``B12``); ``mean`` and ``sd`` of the centred
            draws over the policies of the reference sample (spec §12.4,
            §12.11).
        """
        return {
            "target": self.target,
            "n_vehicle_models": self.n_vehicle_models,
            "draws": self.draws.tolist(),
            "brand_means": self.brand_means.tolist(),
            "mean": self.mean,
            "sd": self.sd,
        }

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, n_vehicle_models: int | None = None
    ) -> "VehicleModelComponent":
        """Rebuild the component from `to_dict` output, without drawing anything.

        Parameters
        ----------
        data : mapping
            Output of `to_dict`, possibly after a JSON round trip: exactly its
            keys, with numbers as Python ints and floats.
        n_vehicle_models : int, optional
            The world's knob. If given, the description must be for a
            catalogue of this size.

        Returns
        -------
        VehicleModelComponent
            Whose `table` is bit-identical to the original's.

        Raises
        ------
        TypeError
            If `data` is not a mapping or a value has the wrong type.
        ValueError
            If a key is missing or unknown, the size differs from
            `n_vehicle_models`, or a value is invalid (see the class).

        Examples
        --------
        >>> from insbench.components.highcard import VehicleModelComponent
        >>> block = {
        ...     "target": "severity", "n_vehicle_models": 24, "draws": [0.5, -0.5] * 12,
        ...     "brand_means": [0.0] * 12, "mean": 0.0, "sd": 0.5,
        ... }
        >>> component = VehicleModelComponent.from_dict(block, n_vehicle_models=24)
        >>> component.table[:3].tolist(), component.to_dict() == block
        ([1.0, -1.0, 1.0], True)
        """
        if not isinstance(data, Mapping):
            raise TypeError(
                f"a vehicle_model description must be a mapping, got {type(data).__name__}"
            )
        missing = [key for key in _KEYS if key not in data]
        unknown = sorted(str(key) for key in data if key not in _KEYS)
        if missing or unknown:
            raise ValueError(
                f"vehicle_model: a description has the keys {list(_KEYS)}; "
                f"missing {missing}, unknown {unknown}"
            )
        size = data["n_vehicle_models"]
        if isinstance(size, bool) or not isinstance(size, int):
            raise TypeError(
                f"vehicle_model: n_vehicle_models must be an int, got {type(size).__name__}"
            )
        if n_vehicle_models is not None and size != n_vehicle_models:
            raise ValueError(
                f"vehicle_model: the description is for n_vehicle_models = {size}, "
                f"the knobs have {n_vehicle_models}"
            )
        return cls(
            n_vehicle_models=size,
            draws=frozen(_reals(data["draws"], "draws")),
            brand_means=frozen(_reals(data["brand_means"], "brand_means")),
            mean=_real(data["mean"], "mean"),
            sd=_real(data["sd"], "sd"),
            target=data["target"],
        )

    def __eq__(self, other: object) -> bool:
        """Two components are equal if their descriptions are equal."""
        if not isinstance(other, VehicleModelComponent):
            return NotImplemented
        return self.to_dict() == other.to_dict()


def build_vehicle_model(
    dgp_seed: int, reference: Reference, n_vehicle_models: int, *, target: str = "frequency"
) -> VehicleModelComponent:
    """Draw the ``vehicle_model`` component of a world and standardise it on the reference sample.

    Parameters
    ----------
    dgp_seed : int
        World seed; the streams ``highcard/vehicle_model/b01`` ... ``b12`` are
        used for the frequency, ``sev_highcard/vehicle_model/b<bb>`` for the
        severity, one ``standard_normal(m_b)`` each.
    reference : Reference
        The reference sample, with a ``vehicle_model`` column drawn from the
        catalogue of `n_vehicle_models` (``ref/vehicle_model``, spec §12.3).
        Its models must belong to its policies' brands, as every sample of
        `insbench.portfolio.sample_vehicle_models` does.
    n_vehicle_models : int
        Size of the catalogue.
    target : str, default "frequency"
        ``"frequency"`` or ``"severity"``: the stream root.

    Returns
    -------
    VehicleModelComponent
        With ``brand_means``, ``mean`` and ``sd`` such that ``z_vm`` has mean
        0 and standard deviation 1 on the reference sample and sums to 0 over
        the policies of each brand, up to rounding.

    Raises
    ------
    TypeError
        If `reference` is not a `Reference`, or `n_vehicle_models` or
        `dgp_seed` is not an integer.
    ValueError
        If the ``vehicle_model`` column of the reference sample is missing or
        invalid, or a model does not belong to its policy's brand.
    WorldError
        If the centred draws have (near) zero variance on the reference
        sample: every brand would need a single model with policies there.
    """
    if not isinstance(reference, Reference):
        raise TypeError(
            f"reference must be an insbench.components.Reference, got {type(reference).__name__}"
        )
    seed = check_seed(dgp_seed, "dgp_seed")
    # The drift world shares this component (spec §12.8): only the two targets are valid.
    target = check_target(target)
    root = stream_root("highcard", target)
    catalogue = vehicle_model_catalogue(n_vehicle_models)
    codes = _column_codes(reference.view, catalogue.n_vehicle_models)
    brand = catalogue.brand_codes[codes]
    if not np.array_equal(brand, reference.view.codes("vehicle_brand")):
        raise ValueError(
            "the vehicle models of the reference sample must belong to the brands of its "
            "policies (spec §12.4, nesting)"
        )
    draws = np.concatenate(
        [
            world_stream(seed, root, FEATURE, name).standard_normal(m)
            for name, m in zip(BRAND_STREAMS, catalogue.models_per_brand, strict=True)
        ]
    )
    drawn = draws[codes]
    # Every brand has policies in R (`Reference` checks the brand levels), so no count is 0.
    counts = np.bincount(brand, minlength=_N_BRANDS)
    brand_means = np.bincount(brand, weights=drawn, minlength=_N_BRANDS) / counts
    centred = (draws - brand_means[catalogue.brand_codes])[codes]
    what = f"the {target} vehicle_model component"
    mean, sd = spread(centred, scale=1.0, what=what)
    residual_scale(centred, moments(drawn)[1], what=what)
    return VehicleModelComponent(
        n_vehicle_models=catalogue.n_vehicle_models,
        draws=draws,
        brand_means=brand_means,
        mean=mean,
        sd=sd,
        target=target,
    )
