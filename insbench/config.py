"""Knobs, level presets and validation of ``overrides``.

A *knob* is a difficulty parameter of the generator; a *level* is a named preset
of knob values that adds one kind of structure to the true frequency. This module
turns ``level`` and ``overrides`` into a validated, immutable `Knobs` object
before anything is generated (spec §5.7 and §7).

Coercion rules
--------------
* **Real-valued knobs** accept Python ``int`` and ``float`` and numpy integer
  and floating scalars. They are stored as Python ``float``.
* **Integer knobs** (and ``n_policies``) accept Python ``int`` and numpy
  integers, and also floats with an integral value (``3.0``, ``1e6``), so that
  values read back from JSON or from a pandas column work. They are stored as
  Python ``int``. The two counts of v0.3, ``n_vehicle_models`` and
  ``n_postcodes``, are integer knobs whose valid values are 0 (off) or a range.
* ``weights`` accepts any sequence of three such numbers (tuple, list,
  one-dimensional numpy array) and is stored as a tuple of three floats.
* ``bool`` is never a number here, ``NaN`` and infinities are rejected, and
  strings are not parsed.
* ``severity_family``, the only string knob, accepts ``str`` (a
  ``numpy.str_`` is a ``str``) and is stored as a plain Python ``str``; it must
  be exactly one of `SEVERITY_FAMILIES`.

A value of the wrong type raises ``TypeError``; a value of the right type
outside its valid range raises ``ValueError``. Messages name the knob, the
offending value and what is allowed.

The knobs of v0.3 (spec §12.1) are checked after those of v0.1 and v0.2: first
the six real knobs in knob order, then the two counts, then the two
cross-constraints that a positive ``vehicle_model_weight`` (``postcode_weight``)
needs a positive ``n_vehicle_models`` (``n_postcodes``).
"""

import difflib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import pandas as pd

__all__ = [
    "FUTURE_KNOBS",
    "KNOB_NAMES",
    "LEVELS",
    "MAX_INTERACTIONS",
    "MAX_NOISE_FEATURES",
    "SEVERITY_FAMILIES",
    "Knobs",
    "LevelPreset",
    "check_level",
    "check_n_policies",
    "list_levels",
    "resolve_knobs",
]

MAX_INTERACTIONS: Final[Mapping[int, int]] = MappingProxyType({2: 8, 3: 4})
"""Size of the interaction whitelist for each ``interaction_order`` (spec §5.4)."""

MAX_NOISE_FEATURES: Final[int] = 200
"""Largest accepted ``n_noise_features``."""

SEVERITY_FAMILIES: Final[tuple[str, ...]] = ("gamma", "lognormal")
"""Valid values of ``severity_family``: the body of the claim-size distribution (spec §10.4)."""

# Valid values of the real-valued knobs (spec §5.7 and §10.1): low, high, whether low is
# excluded. freq_sev_dependence has a cross-constraint with frailty_var on top (Knobs).
_INTERVALS: Final[Mapping[str, tuple[float, float, bool]]] = MappingProxyType(
    {
        "target_freq": (0.0, 2.0, True),
        "signal_strength": (0.0, 3.0, True),
        "step_share": (0.0, 1.0, False),
        "frailty_var": (0.0, 10.0, False),
        "dependence_strength": (0.0, 1.0, False),
        "full_year_share": (0.0, 1.0, False),
        "target_sev": (1e-6, 1e9, False),
        "sev_signal_strength": (0.0, 3.0, True),
        "tail_prob": (0.0, 0.5, False),
        "tail_alpha": (1.0, 20.0, True),
        "freq_sev_dependence": (-1.0, 1.0, False),
    }
)

# Valid values of the six real knobs of v0.3 (spec §12.1), in knob order, as above. They
# are checked after every check of spec §5.7 and §10.1, so they have their own table.
_V03_INTERVALS: Final[Mapping[str, tuple[float, float, bool]]] = MappingProxyType(
    {
        "vehicle_model_weight": (0.0, 4.0, False),
        "spatial_range": (0.02, 0.5, False),
        "postcode_weight": (0.0, 4.0, False),
        "covariate_drift": (0.0, 1.0, False),
        "concept_drift": (0.0, 1.0, False),
        "inflation": (0.0, 1.0, False),
    }
)

# Valid values of the two counts of v0.3 (spec §12.1): 0 (off) or an integer from low to
# high. Checked after the real knobs of v0.3, in knob order.
_COUNTS: Final[Mapping[str, tuple[int, int]]] = MappingProxyType(
    {
        "n_vehicle_models": (24, 2000),
        "n_postcodes": (200, 5000),
    }
)

# Cross-constraints of v0.3 (spec §12.1), checked last and in this order: a positive
# weight needs its count to be positive.
_WEIGHT_COUNTS: Final[tuple[tuple[str, str], ...]] = (
    ("vehicle_model_weight", "n_vehicle_models"),
    ("postcode_weight", "n_postcodes"),
)

_WEIGHT_NAMES: Final[tuple[str, str, str]] = ("lin", "nonlin", "inter")
_WEIGHT_SUM_TOLERANCE: Final[float] = 1e-9


# --- coercion ------------------------------------------------------------------------


def _describe(value: object) -> str:
    return f"{value!r} ({type(value).__name__})"


def _as_float(name: str, value: object) -> float:
    """Coerce a real number to ``float``; reject bool, non-numbers, NaN and infinities."""
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise TypeError(f"{name} must be a real number, got {_describe(value)}")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return number + 0.0  # turns -0.0 into 0.0


def _as_int(name: str, value: object) -> int:
    """Coerce an integral number to ``int``; reject bool, non-numbers and fractions."""
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise TypeError(f"{name} must be an integer, got {_describe(value)}")
    if isinstance(value, int | np.integer):
        return int(value)
    number = float(value)
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(number)


def _in_interval(name: str, value: object, low: float, high: float, *, low_open: bool) -> float:
    number = _as_float(name, value)
    inside = (low < number if low_open else low <= number) and number <= high
    if not inside:
        interval = f"{'(' if low_open else '['}{low:g}, {high:g}]"
        raise ValueError(f"{name} must be in {interval}, got {value!r}")
    return number


def _as_count(name: str, value: object, low: int, high: int) -> int:
    """Coerce a count of v0.3: 0 (off) or an integer from `low` to `high`."""
    number = _as_int(name, value)
    if number != 0 and not low <= number <= high:
        raise ValueError(f"{name} must be 0 or an integer from {low} to {high}, got {value!r}")
    return number


def _as_weights(value: object) -> tuple[float, float, float]:
    if isinstance(value, np.ndarray):
        if value.ndim != 1:
            raise TypeError(
                f"weights must be a sequence of three numbers (lin, nonlin, inter), "
                f"got an array of shape {value.shape}"
            )
        items: list[object] = list(value)
    elif isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        items = list(value)
    else:
        raise TypeError(
            f"weights must be a sequence of three numbers (lin, nonlin, inter), "
            f"got {_describe(value)}"
        )
    if len(items) != 3:
        raise ValueError(
            f"weights must have exactly three entries (lin, nonlin, inter), "
            f"got {len(items)}: {value!r}"
        )
    lin, nonlin, inter = (
        _as_float(f"weights[{i}] ({part})", item)
        for i, (part, item) in enumerate(zip(_WEIGHT_NAMES, items, strict=True))
    )
    weights = (lin, nonlin, inter)
    for i, (part, weight) in enumerate(zip(_WEIGHT_NAMES, weights, strict=True)):
        if weight < 0.0:
            raise ValueError(f"weights[{i}] ({part}) must be >= 0, got {weight!r}")
    total = math.fsum(weights)
    if abs(total - 1.0) > _WEIGHT_SUM_TOLERANCE:
        raise ValueError(
            f"weights must sum to 1 (within {_WEIGHT_SUM_TOLERANCE:g}), "
            f"got {weights!r} with sum {total!r}"
        )
    return weights


def _as_family(value: object) -> str:
    """Check ``severity_family``: a ``str`` that is exactly one of `SEVERITY_FAMILIES`."""
    allowed = " or ".join(repr(family) for family in SEVERITY_FAMILIES)
    if not isinstance(value, str):
        raise TypeError(f"severity_family must be a str, {allowed}, got {_describe(value)}")
    name = str(value)  # a numpy.str_ becomes a plain str
    if name not in SEVERITY_FAMILIES:
        # Case-insensitive similarity; on a tie the first family wins.
        closest = max(
            SEVERITY_FAMILIES,
            key=lambda family: difflib.SequenceMatcher(None, name.lower(), family).ratio(),
        )
        raise ValueError(
            f"severity_family must be {allowed}, got {value!r} (did you mean {closest!r}?)"
        )
    return name


# --- knobs ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class Knobs:
    """Resolved values of the knobs: frequency (v0.1), severity (v0.2) and v0.3.

    Every instance is valid: the constructor coerces the values (see the module
    docstring) and checks the ranges and cross-constraints of spec §5.7,
    §10.1 and §12.1, so an invalid combination cannot exist. Use
    `resolve_knobs` to build one from a level and overrides.

    Parameters
    ----------
    target_freq : float
        Exposure-weighted mean of the true annual frequency on the reference
        sample, in ``(0, 2]``.
    signal_strength : float
        Standard deviation of ``log(lambda)`` on the reference sample, in
        ``(0, 3]``.
    weights : sequence of 3 float
        Nominal weights ``w`` of the components ``(lin, nonlin, inter)``, each
        standardised on the reference sample and summed as ``sum_k sqrt(w_k)
        z_k``: each ``>= 0``, summing to 1 within ``1e-9``. Stored as given, not
        rescaled. The components are not orthogonal to each other (``inter``
        only to additive functions of its own features), so the shares of the
        log frequency that a world measures differ from the weights.
    n_interactions : int
        Number of interaction terms, from 0 to the size of the whitelist for
        `interaction_order` (8 pairs, 4 triples). Must be at least 1 when the
        ``inter`` weight is positive.
    interaction_order : int
        2 (pairs) or 3 (triples).
    step_share : float
        Nominal weight of the step functions within ``nonlin``, in ``[0, 1]``.
    frailty_var : float
        Variance of the unobserved heterogeneity, in ``[0, 10]``; 0 switches it
        off.
    n_noise_features : int
        Number of ``aux_*`` columns, from 0 to 200.
    dependence_strength : float
        In ``[0, 1]``: for each of the five coupled features of the DAG, the
        probability that a policy's value follows its actual parent,
        independently across features; otherwise the parent is a ghost drawn
        from the parent's marginal. The marginals of the DAG features do not
        depend on it; the covariance along one edge scales with ``d``, along a
        chain of two edges with ``d**2`` (spec §4). It also sets the
        correlation ``0.5 d`` of the odd noise features with their base
        feature, and so their marginal shape (normal at ``d = 0``).
    full_year_share : float
        Probability that a policy has a full year of exposure, in ``[0, 1]``.
    target_sev : float
        Claim-weighted mean of the true mean severity ``mu_true`` on the
        reference sample, in ``[1e-6, 1e9]``.
    sev_signal_strength : float
        Standard deviation of ``log(mu)`` on the reference sample, in
        ``(0, 3]``.
    severity_family : str
        Body of the claim-size distribution, ``"gamma"`` or ``"lognormal"``
        (see `SEVERITY_FAMILIES`). Both bodies have mean 1 and coefficient of
        variation 1, so the family changes the shape, not the first two
        moments.
    tail_prob : float
        Probability of the Pareto tail, in ``[0, 0.5]``; 0 switches it off.
    tail_alpha : float
        Pareto index of the tail, in ``(1, 20]``. Used only when `tail_prob` is
        positive, but always validated and recorded.
    freq_sev_dependence : float
        Exponent ``rho`` in ``[-1, 1]``: claim amounts scale with ``Theta**rho``,
        where ``Theta`` is the frailty shared with the counts. When
        `frailty_var` is positive, ``rho > -1 / (2 frailty_var)`` is also
        required, so that ``Theta**rho`` has a finite variance. With
        ``frailty_var = 0`` it has no effect.
    n_vehicle_models : int
        Number of vehicle models over the 12 brands: 0 (off, the default of
        levels 0-2) or an integer from 24 to 2000. A positive value adds the
        column ``vehicle_model`` (spec §12.4); without a positive
        `vehicle_model_weight` the column is a redundant feature.
    vehicle_model_weight : float
        Nominal weight of the vehicle-model component, in ``[0, 4]``; a
        positive value requires a positive `n_vehicle_models`. It is on the
        scale of `weights` but not part of their sum (spec §12.6).
    n_postcodes : int
        Number of postcodes: 0 (off) or an integer from 200 to 5000. A
        positive value fixes the geometry and adds the column ``postcode``
        (spec §12.5); without a positive `postcode_weight` the column is a
        redundant feature.
    spatial_range : float
        Matérn range of the postcode field in units of the square root of the
        country area, in ``[0.02, 0.5]``. Used only when `postcode_weight` is
        positive, but always validated and recorded.
    postcode_weight : float
        Nominal weight of the postcode component, in ``[0, 4]``; a positive
        value requires a positive `n_postcodes` (spec §12.6).
    covariate_drift : float
        Drift ``xi`` of the feature mix over calendar time, in ``[0, 1]``; 0
        switches it off (spec §12.8). Changes only the portfolio.
    concept_drift : float
        Drift ``zeta`` of the true frequency over calendar time, in ``[0, 1]``;
        0 switches it off (spec §12.8).
    inflation : float
        Annual claims inflation ``r`` of the severity, in ``[0, 1]``; 0
        switches it off (spec §12.8).

    Raises
    ------
    TypeError
        If a value has the wrong type (for example a ``bool`` or a string).
    ValueError
        If a value is outside its range or a cross-constraint fails.

    Examples
    --------
    >>> from insbench.config import resolve_knobs
    >>> knobs = resolve_knobs(2, {"n_noise_features": 20})
    >>> knobs.weights, knobs.n_interactions, knobs.n_noise_features
    ((0.3, 0.3, 0.4), 3, 20)
    >>> Knobs.from_dict(knobs.to_dict()) == knobs
    True
    >>> knobs.target_sev, knobs.severity_family, knobs.tail_prob
    (2000.0, 'gamma', 0.0)
    >>> knobs.n_vehicle_models, knobs.vehicle_model_weight, knobs.inflation
    (0, 0.0, 0.0)
    >>> resolve_knobs(2, {"n_vehicle_models": 23})
    Traceback (most recent call last):
        ...
    ValueError: n_vehicle_models must be 0 or an integer from 24 to 2000, got 23
    >>> resolve_knobs(2, {"frailty_var": 10, "freq_sev_dependence": -0.05})  # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    ValueError: freq_sev_dependence must be > -1/(2 frailty_var) = -0.05 when frailty_var > 0, ...
    """

    target_freq: float
    signal_strength: float
    weights: tuple[float, float, float]
    n_interactions: int
    interaction_order: int
    step_share: float
    frailty_var: float
    n_noise_features: int
    dependence_strength: float
    full_year_share: float
    target_sev: float
    sev_signal_strength: float
    severity_family: str
    tail_prob: float
    tail_alpha: float
    freq_sev_dependence: float
    n_vehicle_models: int
    vehicle_model_weight: float
    n_postcodes: int
    spatial_range: float
    postcode_weight: float
    covariate_drift: float
    concept_drift: float
    inflation: float

    def __post_init__(self) -> None:
        put = object.__setattr__  # the dataclass is frozen
        for name, (low, high, low_open) in _INTERVALS.items():
            put(self, name, _in_interval(name, getattr(self, name), low, high, low_open=low_open))
        put(self, "weights", _as_weights(self.weights))
        order = _as_int("interaction_order", self.interaction_order)
        if order not in MAX_INTERACTIONS:
            raise ValueError(f"interaction_order must be 2 or 3, got {self.interaction_order!r}")
        put(self, "interaction_order", order)
        n_interactions = _as_int("n_interactions", self.n_interactions)
        if not 0 <= n_interactions <= MAX_INTERACTIONS[order]:
            raise ValueError(
                f"n_interactions must be an integer from 0 to {MAX_INTERACTIONS[order]} when "
                f"interaction_order = {order} (the size of that whitelist), "
                f"got {self.n_interactions!r}"
            )
        put(self, "n_interactions", n_interactions)
        n_noise = _as_int("n_noise_features", self.n_noise_features)
        if not 0 <= n_noise <= MAX_NOISE_FEATURES:
            raise ValueError(
                f"n_noise_features must be an integer from 0 to {MAX_NOISE_FEATURES}, "
                f"got {self.n_noise_features!r}"
            )
        put(self, "n_noise_features", n_noise)
        if self.weights[2] > 0.0 and self.n_interactions < 1:
            raise ValueError(
                f"n_interactions must be at least 1 when the inter weight is positive, got "
                f"n_interactions = {self.n_interactions} with weights = {self.weights!r}"
            )
        put(self, "severity_family", _as_family(self.severity_family))
        # Var(Theta**rho) is finite iff rho > -1 / (2 frailty_var) (spec §10.1).
        if self.frailty_var > 0.0:
            bound = -1.0 / (2.0 * self.frailty_var)
            if not self.freq_sev_dependence > bound:
                raise ValueError(
                    f"freq_sev_dependence must be > -1/(2 frailty_var) = {bound!r} when "
                    f"frailty_var > 0, got freq_sev_dependence = {self.freq_sev_dependence!r} "
                    f"with frailty_var = {self.frailty_var!r}"
                )
        # v0.3 (spec §12.1): the real knobs, the counts, then the cross-constraints.
        for name, (low, high, low_open) in _V03_INTERVALS.items():
            put(self, name, _in_interval(name, getattr(self, name), low, high, low_open=low_open))
        for name, (low_count, high_count) in _COUNTS.items():
            put(self, name, _as_count(name, getattr(self, name), low_count, high_count))
        for weight, count in _WEIGHT_COUNTS:
            if getattr(self, weight) > 0.0 and getattr(self, count) == 0:
                raise ValueError(
                    f"{weight} > 0 requires {count} > 0, got {weight} = "
                    f"{getattr(self, weight)!r} with {count} = 0"
                )

    @property
    def w_lin(self) -> float:
        """Nominal weight of the ``lin`` component."""
        return self.weights[0]

    @property
    def w_nonlin(self) -> float:
        """Nominal weight of the ``nonlin`` component."""
        return self.weights[1]

    @property
    def w_inter(self) -> float:
        """Nominal weight of the ``inter`` component."""
        return self.weights[2]

    def to_dict(self) -> dict[str, Any]:
        """Return the knobs as JSON-ready plain Python values.

        Returns
        -------
        dict
            One entry per knob, in the order of `KNOB_NAMES`; ``weights`` is a
            list of three floats.

        Examples
        --------
        >>> from insbench.config import resolve_knobs
        >>> resolve_knobs(0).to_dict()["weights"]
        [1.0, 0.0, 0.0]
        """
        out: dict[str, Any] = {}
        for name in KNOB_NAMES:
            value = getattr(self, name)
            out[name] = list(value) if name == "weights" else value
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "Knobs":
        """Rebuild knobs from `to_dict` output, validating them again.

        Parameters
        ----------
        data : mapping
            Exactly the keys of `KNOB_NAMES`.

        Returns
        -------
        Knobs
            The validated knobs.

        Raises
        ------
        TypeError
            If `data` is not a mapping or a value has the wrong type.
        ValueError
            If keys are missing or unexpected, or a value is invalid.

        Examples
        --------
        >>> from insbench.config import Knobs, resolve_knobs
        >>> Knobs.from_dict(resolve_knobs(1).to_dict()).frailty_var
        0.3
        """
        if not isinstance(data, Mapping):
            raise TypeError(f"knobs must be a mapping, got {_describe(data)}")
        missing = [name for name in KNOB_NAMES if name not in data]
        unexpected = [repr(key) for key in data if key not in KNOB_NAMES]
        if missing or unexpected:
            problems = []
            if missing:
                problems.append(f"missing keys: {', '.join(missing)}")
            if unexpected:
                problems.append(f"unexpected keys: {', '.join(unexpected)}")
            raise ValueError(f"knobs need exactly the keys of KNOB_NAMES; {'; '.join(problems)}")
        values: dict[str, Any] = {name: data[name] for name in KNOB_NAMES}
        return cls(**values)


KNOB_NAMES: Final[tuple[str, ...]] = tuple(field.name for field in fields(Knobs))
"""Names of the knobs: the valid keys of ``overrides``, in card order.

The ten frequency knobs of v0.1 come first, then the six severity knobs of v0.2
(``target_sev`` to ``freq_sev_dependence``), then the eight knobs of v0.3
(``n_vehicle_models`` to ``inflation``, spec §12.1).
"""

_INTEGER_KNOBS: Final[frozenset[str]] = frozenset(
    {"n_interactions", "interaction_order", "n_noise_features", *_COUNTS}
)
_OBJECT_KNOBS: Final[frozenset[str]] = frozenset({"weights", "severity_family"})

FUTURE_KNOBS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "missing_rate": "0.4",
        "missing_mechanism": "0.4",
        "error_rate": "0.4",
        "duplicate_rate": "0.4",
    }
)
"""Knobs of later versions and the version in which each arrives (D-024)."""

_TASK_ARGUMENTS: Final[frozenset[str]] = frozenset({"level", "n_policies", "dgp_seed", "seed"})


# --- levels --------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class LevelPreset:
    """A difficulty level: a named preset of knobs and the structure it adds.

    Parameters
    ----------
    level : int
        Level number, 0 to 4.
    name : str
        Short identifier.
    description : str
        One sentence on what makes the level hard.
    structure : str
        What the level adds to the true frequency, compared with the level
        below it. Which model scores best is a result reported by the
        benchmarks, not part of the level.
    since : str
        Version of insbench in which the level becomes available.
    knobs : Knobs or None
        Preset knob values, or ``None`` while the level is not implemented.

    Examples
    --------
    >>> from insbench.config import LEVELS
    >>> LEVELS[1].name, LEVELS[1].available
    ('smooth', True)
    >>> LEVELS[1].structure.split(":")[0]
    'smooth non-linear main effects'
    >>> LEVELS[3].since, LEVELS[3].available
    ('0.3', False)
    """

    level: int
    name: str
    description: str
    structure: str
    since: str
    knobs: Knobs | None

    @property
    def available(self) -> bool:
        """Whether this version of insbench implements the level."""
        return self.knobs is not None


# The eight knobs of v0.3 at the defaults that switch them off (spec §12.1). Levels 0-2
# use them, so their presets are those of v0.2 plus these eight values.
_V03_DEFAULTS: Final[Mapping[str, Any]] = MappingProxyType(
    {
        "n_vehicle_models": 0,
        "vehicle_model_weight": 0.0,
        "n_postcodes": 0,
        "spatial_range": 0.15,
        "postcode_weight": 0.0,
        "covariate_drift": 0.0,
        "concept_drift": 0.0,
        "inflation": 0.0,
    }
)

# Knobs of v0.3 that resolve_knobs accepts only at their defaults (`_V03_DEFAULTS`) until
# the world and the portfolio read them. Until then a non-default value would produce v0.2
# data whose card claims the knob was applied, so it raises NotImplementedError instead.
# Temporary: the integration of v0.3 empties this set when it wires the knobs in.
_PENDING_KNOBS: Final[frozenset[str]] = frozenset(_V03_DEFAULTS)

# Preset values of spec §7, tuned on dgp_seed 0-99 against the ceiling criteria of
# spec §9 (D-023); this table is the only place where they live. Every level uses
# target_freq 0.10, dependence_strength 1.0 and full_year_share 0.25, and the severity
# knobs of spec §10.1 at the same values: target_sev 2000.0, sev_signal_strength 0.3,
# severity_family "gamma", tail_prob 0.0, tail_alpha 2.5, freq_sev_dependence 0.0. Level 1 at
# signal_strength 0.6 and weights 0.1 / 0.9 / 0 meets its criteria in all 100 tuning
# worlds (tuning record in D-053). Levels 0-2 have the eight v0.3 knobs at their defaults.
# Level 3 (spec §12.7): level 2's knobs plus the high-cardinality knobs. The values are
# provisional (D-091) until the tuning of D-098 records the tuned ones here.
_LEVEL_3_KNOBS: Final[Knobs] = Knobs(
    target_freq=0.10,
    signal_strength=0.6,
    weights=(0.3, 0.3, 0.4),
    n_interactions=3,
    interaction_order=2,
    step_share=0.3,
    frailty_var=0.3,
    n_noise_features=10,
    dependence_strength=1.0,
    full_year_share=0.25,
    target_sev=2000.0,
    sev_signal_strength=0.3,
    severity_family="gamma",
    tail_prob=0.0,
    tail_alpha=2.5,
    freq_sev_dependence=0.0,
    n_vehicle_models=400,
    vehicle_model_weight=0.15,
    n_postcodes=2000,
    spatial_range=0.15,
    postcode_weight=0.15,
    covariate_drift=0.0,
    concept_drift=0.0,
    inflation=0.0,
)

# Levels whose preset this version exposes. Level 3 is defined above but stays
# unavailable until the world can build it: adding 3 here is the only change that makes
# check_level, resolve_knobs and list_levels offer it.
_AVAILABLE_LEVELS: Final[frozenset[int]] = frozenset({0, 1, 2})

_PRESETS: Final[tuple[LevelPreset, ...]] = (
    LevelPreset(
        level=0,
        name="glm",
        description=(
            "Log-linear world: linear effects of the numeric features and one-hot effects "
            "of the categorical ones, so a Poisson GLM is correctly specified and scores "
            "close to the oracle."
        ),
        structure=(
            "log-linear: linear effects of the transformed numeric features and one-hot "
            "effects; a Poisson GLM on the linear design is correctly specified"
        ),
        since="0.1",
        knobs=Knobs(
            target_freq=0.10,
            signal_strength=0.6,
            weights=(1.0, 0.0, 0.0),
            n_interactions=0,
            interaction_order=2,
            step_share=0.0,
            frailty_var=0.1,
            n_noise_features=0,
            dependence_strength=1.0,
            full_year_share=0.25,
            target_sev=2000.0,
            sev_signal_strength=0.3,
            severity_family="gamma",
            tail_prob=0.0,
            tail_alpha=2.5,
            freq_sev_dependence=0.0,
            **_V03_DEFAULTS,
        ),
    ),
    LevelPreset(
        level=1,
        name="smooth",
        description=(
            "Smooth non-linearities: monotone and U-shaped effects of the numeric features, "
            "part of which a linear predictor cannot follow; no interactions, no steps."
        ),
        structure=(
            "smooth non-linear main effects: monotone and U-shaped shapes of the numeric "
            "features that the linear design cannot follow; additive, no interactions"
        ),
        since="0.1",
        knobs=Knobs(
            target_freq=0.10,
            signal_strength=0.6,
            weights=(0.1, 0.9, 0.0),
            n_interactions=0,
            interaction_order=2,
            step_share=0.0,
            frailty_var=0.3,
            n_noise_features=0,
            dependence_strength=1.0,
            full_year_share=0.25,
            target_sev=2000.0,
            sev_signal_strength=0.3,
            severity_family="gamma",
            tail_prob=0.0,
            tail_alpha=2.5,
            freq_sev_dependence=0.0,
            **_V03_DEFAULTS,
        ),
    ),
    LevelPreset(
        level=2,
        name="interactions",
        description=(
            "Interactions: pairwise interactions that no additive model can represent, "
            "monotone step functions and ten noise features."
        ),
        structure=(
            "interactions: pairwise interactions that no additive model can represent, "
            "monotone step functions and ten noise features"
        ),
        since="0.1",
        knobs=Knobs(
            target_freq=0.10,
            signal_strength=0.6,
            weights=(0.3, 0.3, 0.4),
            n_interactions=3,
            interaction_order=2,
            step_share=0.3,
            frailty_var=0.3,
            n_noise_features=10,
            dependence_strength=1.0,
            full_year_share=0.25,
            target_sev=2000.0,
            sev_signal_strength=0.3,
            severity_family="gamma",
            tail_prob=0.0,
            tail_alpha=2.5,
            freq_sev_dependence=0.0,
            **_V03_DEFAULTS,
        ),
    ),
    LevelPreset(
        level=3,
        name="geography",
        description=(
            "Cardinality and geography: hundreds of vehicle models and postcodes with "
            "spatially correlated risk."
        ),
        structure=(
            "geography: vehicle models nested in brands and postcodes nested in regions, "
            "with effects within the brand and within the region, the postcode effect "
            "spatially correlated; level 2's interactions, step functions and noise "
            "features stay"
        ),
        since="0.3",
        knobs=_LEVEL_3_KNOBS if 3 in _AVAILABLE_LEVELS else None,
    ),
    LevelPreset(
        level=4,
        name="real_life",
        description="As in real life: level 3 plus a heavy severity tail, drift and data defects.",
        structure="level 3 plus a heavy severity tail, drift and data defects",
        since="0.4",
        knobs=None,
    ),
)

LEVELS: Final[Mapping[int, LevelPreset]] = MappingProxyType(
    {preset.level: preset for preset in _PRESETS}
)
"""Level presets by level number, 0 to 4."""


# --- validation ----------------------------------------------------------------------


def check_level(level: object) -> int:
    """Validate a level number and return it as a Python ``int``.

    Parameters
    ----------
    level : object
        Candidate level. Python and numpy integers are accepted; ``bool`` and
        floats are not.

    Returns
    -------
    int
        The level, one that this version implements.

    Raises
    ------
    TypeError
        If `level` is not an integer.
    ValueError
        If `level` is not one of 0 to 4.
    NotImplementedError
        If the level arrives in a later version; the message names the version.

    Examples
    --------
    >>> from insbench.config import check_level
    >>> check_level(2)
    2
    >>> check_level(3)
    Traceback (most recent call last):
        ...
    NotImplementedError: level 3 ('geography') arrives in insbench 0.3; available now: 0, 1, 2
    """
    if isinstance(level, bool | np.bool_) or not isinstance(level, int | np.integer):
        raise TypeError(f"level must be an int from 0 to {max(LEVELS)}, got {_describe(level)}")
    number = int(level)
    if number not in LEVELS:
        raise ValueError(f"level must be an int from 0 to {max(LEVELS)}, got {number}")
    preset = LEVELS[number]
    if not preset.available:
        available = ", ".join(str(p.level) for p in _PRESETS if p.available)
        raise NotImplementedError(
            f"level {number} ({preset.name!r}) arrives in insbench {preset.since}; "
            f"available now: {available}"
        )
    return number


def check_n_policies(n: object) -> int:
    """Validate ``n_policies`` and return it as a Python ``int``.

    Parameters
    ----------
    n : object
        Candidate number of policies: an integer, or a float with an integral
        value such as ``1e6``; ``bool`` is rejected.

    Returns
    -------
    int
        The number of policies, at least 1.

    Raises
    ------
    TypeError
        If `n` is not a number.
    ValueError
        If `n` is not integral or is smaller than 1.

    Examples
    --------
    >>> from insbench.config import check_n_policies
    >>> check_n_policies(1e6)
    1000000
    >>> check_n_policies(0)
    Traceback (most recent call last):
        ...
    ValueError: n_policies must be an integer >= 1, got 0
    """
    number = _as_int("n_policies", n)
    if number < 1:
        raise ValueError(f"n_policies must be an integer >= 1, got {n!r}")
    return number


def _unknown_key_hint(key: str) -> str:
    if key in _TASK_ARGUMENTS:
        return " (an argument of make_task, not a knob)"
    close = difflib.get_close_matches(key, [*KNOB_NAMES, *FUTURE_KNOBS], n=1)
    if not close:
        return ""
    if close[0] in FUTURE_KNOBS:
        return f" (did you mean {close[0]!r}? It arrives in insbench {FUTURE_KNOBS[close[0]]})"
    return f" (did you mean {close[0]!r}?)"


def resolve_knobs(level: int, overrides: Mapping[str, object] | None = None) -> Knobs:
    """Resolve a level and overrides into validated knob values.

    All validation of ``level`` and ``overrides`` happens here, before anything
    is generated. Problems are reported in this order: the level; the type of
    `overrides` and of its keys; unknown keys (all of them in one message);
    knobs of future versions; then the values and their cross-constraints:
    those of spec §5.7 and §10.1, the six real knobs of v0.3 in knob order,
    the two counts of v0.3, and the two cross-constraints of v0.3 (spec §12.1).

    Parameters
    ----------
    level : int
        Level number. Levels 0 to 2 are available.
    overrides : mapping, optional
        Knob values that replace the level's preset; keys from `KNOB_NAMES`.

    Returns
    -------
    Knobs
        The resolved knobs: the preset of `level` with `overrides` applied.

    Raises
    ------
    TypeError
        If `level` is not an integer, `overrides` is not a mapping with string
        keys, or a value has the wrong type.
    ValueError
        If `level` is out of range, a key is unknown (the message names the
        closest valid knob and lists all of them), a value is outside its range,
        or a cross-constraint of spec §5.7, §10.1 or §12.1 fails.
    NotImplementedError
        If the level, or a knob in `overrides`, belongs to a later version. A
        future knob is rejected whenever it is present, even at its default
        value (D-024). Until the generator reads them, the knobs of v0.3 are
        validated but accepted only at their defaults; a valid value other
        than the default raises after every other check.

    Examples
    --------
    >>> from insbench.config import resolve_knobs
    >>> resolve_knobs(1).weights
    (0.1, 0.9, 0.0)
    >>> resolve_knobs(1, {"frailty_var": 0}).frailty_var
    0.0
    >>> resolve_knobs(0, {"frailty_vr": 0.2})  # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    ValueError: unknown knob in overrides: 'frailty_vr' (did you mean 'frailty_var'?). Valid ...
    >>> resolve_knobs(0, {"severity_family": "lognormal", "tail_prob": 0.05}).severity_family
    'lognormal'
    >>> resolve_knobs(0, {"n_postcodes": 0, "inflation": 0.0}).inflation
    0.0
    >>> resolve_knobs(0, {"postcode_weight": 0.2})  # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    ValueError: postcode_weight > 0 requires n_postcodes > 0, got postcode_weight = 0.2 ...
    >>> resolve_knobs(0, {"n_postcodes": 500, "postcode_weight": 0.2})  # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    NotImplementedError: knobs 'n_postcodes', 'postcode_weight' take effect in insbench 0.3 ...
    >>> resolve_knobs(0, {"missing_rate": 0.0})
    Traceback (most recent call last):
        ...
    NotImplementedError: knob 'missing_rate' arrives in insbench 0.4 and cannot be set yet
    """
    preset = LEVELS[check_level(level)].knobs
    assert preset is not None  # check_level accepts implemented levels only
    if overrides is None:
        return preset
    if not isinstance(overrides, Mapping):
        raise TypeError(f"overrides must be a mapping of knob names to values, got {overrides!r}")
    for key in overrides:
        if not isinstance(key, str):
            raise TypeError(f"overrides keys must be knob names (str), got {_describe(key)}")
    known = {*KNOB_NAMES, *FUTURE_KNOBS}
    unknown = [f"{key!r}{_unknown_key_hint(key)}" for key in overrides if key not in known]
    if unknown:
        raise ValueError(
            f"unknown knob{'s' if len(unknown) > 1 else ''} in overrides: {', '.join(unknown)}. "
            f"Valid knobs: {', '.join(KNOB_NAMES)}"
        )
    for key in overrides:
        if key in FUTURE_KNOBS:
            raise NotImplementedError(
                f"knob {key!r} arrives in insbench {FUTURE_KNOBS[key]} and cannot be set yet"
            )
    values: dict[str, Any] = {name: getattr(preset, name) for name in KNOB_NAMES}
    values.update(overrides)
    knobs = Knobs(**values)
    _check_pending(knobs)
    return knobs


def _check_pending(knobs: Knobs) -> None:
    """Reject valid knobs of v0.3 away from their defaults until the generator reads them."""
    changed = [
        name
        for name in KNOB_NAMES
        if name in _PENDING_KNOBS and getattr(knobs, name) != _V03_DEFAULTS[name]
    ]
    if changed:
        names = ", ".join(repr(name) for name in changed)
        defaults = ", ".join(f"{name} = {_V03_DEFAULTS[name]!r}" for name in changed)
        raise NotImplementedError(
            f"knob{'s' if len(changed) > 1 else ''} {names} take{'' if len(changed) > 1 else 's'} "
            f"effect in insbench 0.3 and can only be set to the default for now ({defaults})"
        )


def list_levels() -> pd.DataFrame:
    """List the difficulty levels, the structure each adds and their preset knobs.

    Returns
    -------
    pandas.DataFrame
        One row per level 0 to 4 (the row label equals the level), with columns

        * ``level`` (int64), ``name``, ``since`` (the insbench version in
          which the level becomes available), ``available`` (bool: whether this
          version implements it), ``structure`` (what the level adds to the
          true frequency) and ``description``;
        * one column per knob, named as in ``overrides``: the level's preset
          value. ``weights`` holds ``(lin, nonlin, inter)`` tuples and
          ``severity_family`` strings (both ``object`` dtype); integer knobs
          (including the counts ``n_vehicle_models`` and ``n_postcodes``) use
          the nullable ``Int64`` dtype and the other knobs ``float64``.
          Knob values are missing (``isna``) for levels that are not available
          yet.

    See Also
    --------
    resolve_knobs : The knobs of a level with overrides applied.

    Examples
    --------
    >>> from insbench.config import list_levels
    >>> levels = list_levels()
    >>> levels[["level", "name", "since", "available"]]
       level          name since  available
    0      0           glm   0.1       True
    1      1        smooth   0.1       True
    2      2  interactions   0.1       True
    3      3     geography   0.3      False
    4      4     real_life   0.4      False
    >>> levels.loc[2, "structure"].split(":")[0], levels.loc[2, "weights"]
    ('interactions', (0.3, 0.3, 0.4))
    """
    columns: dict[str, Any] = {
        "level": np.array([preset.level for preset in _PRESETS], dtype=np.int64),
        "name": [preset.name for preset in _PRESETS],
        "since": [preset.since for preset in _PRESETS],
        "available": np.array([preset.available for preset in _PRESETS], dtype=np.bool_),
        "structure": [preset.structure for preset in _PRESETS],
        "description": [preset.description for preset in _PRESETS],
    }
    for name in KNOB_NAMES:
        values = [None if p.knobs is None else getattr(p.knobs, name) for p in _PRESETS]
        if name in _OBJECT_KNOBS:
            column = pd.Series(values, dtype=object)
        elif name in _INTEGER_KNOBS:
            column = pd.Series(values, dtype="Int64")
        else:
            column = pd.Series(values, dtype=np.float64)
        columns[name] = column
    return pd.DataFrame(columns)
