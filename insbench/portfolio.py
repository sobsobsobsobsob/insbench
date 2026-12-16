"""Portfolio sampler: features and exposure along a fixed DAG, and the linear design.

The feature distributions are the same in every world (spec §4, D-020). The
knob ``dependence_strength`` (called ``d`` below, in ``[0, 1]``) is, for each
coupled feature separately, the probability that a policy's value follows its
actual parent; it changes the joint distribution of the DAG features, never
their marginals (see `sample_features`). The odd noise features are correlated
``0.5 d`` with their base feature, so their marginal shape does depend on
``d``.
The same samplers draw the portfolio and the world's reference sample (which
`insbench.world` always draws at ``d = 1``): the caller passes a
`StreamFactory` that maps a sub-stream name to a generator::

    # portfolio (sample streams, fed by seed)
    features = lambda name: sample_stream(seed, "features", name)  # also aux_*
    exposure = lambda name: sample_stream(seed, "exposure", name)
    # reference sample (world streams, fed by dgp_seed)
    ref_features = lambda name: world_stream(dgp_seed, "ref", name)
    ref_exposure = lambda name: world_stream(dgp_seed, "ref", "exposure", name)

Reproducibility
---------------
* Every feature, every noise column, both parts of the exposure and, when
  ``d < 1``, every coupling indicator and every ghost parent use their own
  sub-stream, and each generator is used for exactly one vectorised draw of
  length ``n``. A ghost parent that needs two draws (``ghost_licence_years``,
  ``ghost_vehicle_power``) spawns two child generators from its stream
  (``numpy.random.Generator.spawn``) and uses each for one draw, in a fixed
  order. The output is therefore prefix-stable in ``n`` (the first ``m`` rows
  of an ``n``-row sample are the ``m``-row sample), and a new feature or noise
  column never shifts the existing ones.
* Integer and categorical columns come from numpy's integer primitives, from
  comparing one uniform per policy with a table of cumulative probabilities,
  from ``floor`` of a continuous variate, or from integer arithmetic (spec §2).

The module also holds the feature schema used by the truth components and the
baselines: the fixed transforms ``t_j`` of the numeric features, their logical
ranges and the layout of the linear design (spec §5.1, D-025).

Vehicle models (spec §12.4)
---------------------------
`vehicle_model_catalogue` builds the catalogue of ``n_vehicle_models`` models
over the twelve brands, the same in every world, and `sample_vehicle_models`
draws the model of each policy within the brand it actually has, with one
uniform per policy from the sub-stream ``vehicle_model`` of the factory:
``features/vehicle_model`` for a portfolio and ``ref/vehicle_model`` for the
reference sample, with the factories shown above. `vehicle_model_codes`
validates a ``vehicle_model`` column against a catalogue.

High-cardinality columns and covariate drift (spec §12.3, §12.5, §12.8)
-----------------------------------------------------------------------
`sample_features` adds the column ``vehicle_model`` (``n_vehicle_models > 0``,
drawn within the brand) and the column ``postcode`` (``n_postcodes > 0``,
drawn by `insbench.geography.sample_postcodes` from the actual region and the
latent normal of the density draw, with the sixth coupling), after the ten
base features. With ``covariate_drift > 0`` it maps the draws of
``driver_age``, ``vehicle_age``, ``fuel`` and ``density``, and of every ghost
parent built from them, through the transports of `insbench.timeline` with
each policy's own start time; no stream gains or loses a draw. At the
defaults (no hc column, no drift) the v0.2 code path runs unchanged.
"""

import functools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, TypeAlias

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from insbench import geography, timeline
from insbench.config import Knobs

__all__ = [
    "CATEGORICAL_FEATURES",
    "CATEGORIES",
    "DESIGN_COLUMNS",
    "DESIGN_SLICES",
    "FEATURES",
    "FEATURE_RANGE",
    "HIGH_CARDINALITY_FEATURES",
    "LINEAR_SIGN",
    "MIN_MODELS_PER_BRAND",
    "MODEL_ZIPF_EXPONENT",
    "NOISE_BASES",
    "NUMERIC_FEATURES",
    "ORDERED_FEATURES",
    "TRANSFORM_FORMULA",
    "TRANSFORM_RANGE",
    "VEHICLE_MODEL_RANGE",
    "StreamFactory",
    "VehicleModelCatalogue",
    "category_codes",
    "feature_dag",
    "linear_design",
    "linear_predictor",
    "noise_columns",
    "sample_exposure",
    "sample_features",
    "sample_noise_features",
    "sample_vehicle_models",
    "transform",
    "vehicle_model_catalogue",
    "vehicle_model_codes",
]

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]

StreamFactory: TypeAlias = Callable[[str], np.random.Generator]
"""Maps a sub-stream name (a feature name, ``"aux_01"``, ``"full"``) to its generator."""

# Coupled features: child -> parent. The child of policy i uses its actual parent
# with probability d and otherwise a ghost parent drawn from the parent's marginal.
_COUPLINGS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "bonus_malus": "licence_years",
        "vehicle_power": "driver_age",
        "vehicle_brand": "vehicle_power",
        "fuel": "vehicle_age",
        "density": "region",
    }
)

# --- schema --------------------------------------------------------------------------

FEATURES: Final[tuple[str, ...]] = (
    "driver_age",
    "licence_years",
    "bonus_malus",
    "vehicle_age",
    "vehicle_power",
    "vehicle_brand",
    "fuel",
    "region",
    "density",
    "area",
)
"""Feature columns of ``X`` in order; noise features ``aux_*`` follow them."""

CATEGORIES: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "vehicle_brand": tuple(f"B{i:02d}" for i in range(1, 13)),
        "fuel": ("petrol", "diesel", "hybrid"),
        "region": tuple(f"R{i:02d}" for i in range(1, 21)),
        "area": ("A", "B", "C", "D", "E", "F"),
    }
)
"""Fixed category lists; the first category is the reference level of one-hot designs."""

ORDERED_FEATURES: Final[frozenset[str]] = frozenset({"area"})
"""Categorical features whose categories are ordered."""

NUMERIC_FEATURES: Final[tuple[str, ...]] = (
    "driver_age",
    "licence_years",
    "bonus_malus",
    "vehicle_age",
    "vehicle_power",
    "density",
)
"""Numeric features that enter the truth, in the order of the linear design."""

CATEGORICAL_FEATURES: Final[tuple[str, ...]] = ("vehicle_brand", "fuel", "region")
"""Categorical features that enter the truth, in the order of the linear design."""

TRANSFORM_FORMULA: Final[Mapping[str, str]] = MappingProxyType(
    {
        "driver_age": "x",
        "licence_years": "x",
        "bonus_malus": "log(x / 100)",
        "vehicle_age": "x",
        "vehicle_power": "x",
        "density": "log(x)",
    }
)
"""The fixed transform ``t_j`` of each numeric feature, as text (spec §5.1)."""

LINEAR_SIGN: Final[Mapping[str, int]] = MappingProxyType(
    {
        "driver_age": -1,
        "licence_years": -1,
        "bonus_malus": 1,
        "vehicle_age": -1,
        "vehicle_power": 1,
        "density": 1,
    }
)
"""Sign of the linear effect of ``t_j`` on the log frequency (spec §5.1)."""

FEATURE_RANGE: Final[Mapping[str, tuple[float, float]]] = MappingProxyType(
    {
        "driver_age": (18.0, 90.0),
        "licence_years": (0.0, 72.0),
        "bonus_malus": (50.0, 230.0),
        "vehicle_age": (0.0, 30.0),
        "vehicle_power": (4.0, 15.0),
        "density": (1.0, 30000.0),
    }
)
"""Logical range (inclusive) of each numeric feature; the same in every world."""

# The ends of the logarithmic ranges are written as literals rather than computed
# with math.log, whose last bit may differ between platforms.
TRANSFORM_RANGE: Final[Mapping[str, tuple[float, float]]] = MappingProxyType(
    {
        "driver_age": (18.0, 90.0),
        "licence_years": (0.0, 72.0),
        "bonus_malus": (-0.6931471805599453, 0.8329091229351039),  # log(0.5), log(2.3)
        "vehicle_age": (0.0, 30.0),
        "vehicle_power": (4.0, 15.0),
        "density": (0.0, 10.308952660644293),  # log(1), log(30000)
    }
)
"""Logical range of each ``t_j``; world-independent. Spline components clamp to it."""

DESIGN_COLUMNS: Final[tuple[str, ...]] = (
    "intercept",
    *NUMERIC_FEATURES,
    *(f"{name}[{level}]" for name in CATEGORICAL_FEATURES for level in CATEGORIES[name][1:]),
)
"""Column names of the linear design, in order (39 columns).

``intercept``; the six numeric features (the column holds ``t_j``); then one
column ``<feature>[<level>]`` per non-reference level of ``vehicle_brand``,
``fuel`` and ``region``.
"""


def _design_slices() -> dict[str, slice]:
    slices = {"intercept": slice(0, 1)}
    start = 1
    for name in NUMERIC_FEATURES:
        slices[name] = slice(start, start + 1)
        start += 1
    for name in CATEGORICAL_FEATURES:
        width = len(CATEGORIES[name]) - 1
        slices[name] = slice(start, start + width)
        start += width
    return slices


DESIGN_SLICES: Final[Mapping[str, slice]] = MappingProxyType(_design_slices())
"""Columns of the linear design that belong to ``"intercept"`` and to each feature."""

HIGH_CARDINALITY_FEATURES: Final[tuple[str, ...]] = ("vehicle_model", "postcode")
"""The high-cardinality ("hc") columns of ``X``, in the order of ``X`` (spec §12.3).

``vehicle_model`` is present iff ``n_vehicle_models > 0`` and ``postcode`` iff
``n_postcodes > 0``; they follow the ten columns of `FEATURES` and precede the
noise features. Both are unordered categoricals whose category lists depend on
a knob. They are in none of `FEATURES`, `NUMERIC_FEATURES`,
`CATEGORICAL_FEATURES`, `CATEGORIES` or `DESIGN_COLUMNS`, which stay as in
v0.2.
"""

# --- parameters of the DAG (spec §4; all provisional until calibrated) ----------------

_AGE_MIN: Final = 18
_AGE_MAX: Final = 90
_AGE_BETA: Final = (2.0, 3.2)
_LICENCE_DELAY_MEAN: Final = 3.0

_BM_START: Final = 100
_BM_MIN: Final = 50
_BM_MAX: Final = 230
_BM_BONUS_PERCENT: Final = 95
_BM_MALUS_PERCENT: Final = 125
_BM_BONUS_YEARS: Final = 13
_BM_MAX_CLAIMS: Final = 8
_BM_CLAIM_RATE: Final = 0.20
_BM_NOVICE_EXTRA_RATE: Final = 0.15
_BM_NOVICE_YEARS: Final = 3

_VEHICLE_AGE_MAX: Final = 30
_VEHICLE_AGE_GAMMA: Final = (1.6, 4.5)  # shape, scale

_POWER_MIN: Final = 4
_POWER_TRIALS: Final = 11
_POWER_BASE_P: Final = 0.22
_POWER_AGE_SLOPE: Final = 0.25
_POWER_AGE_CENTRE: Final = 45.0
_POWER_AGE_SCALE: Final = 14.0

_BRAND_SHARE: Final = (12.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 3.0, 2.0, 1.0)
_BRAND_POWER_SLOPE: Final = (-0.6, -0.4, -0.3, -0.2, -0.1, 0.0, 0.0, 0.1, 0.2, 0.3, 0.5, 0.8)
_BRAND_POWER_CENTRE: Final = 6.4
_BRAND_POWER_SCALE: Final = 2.0

# Logits relative to petrol: intercept, slope in vehicle age, centre.
_FUEL_DIESEL: Final = (0.1, 0.04, 7.0)
_FUEL_HYBRID: Final = (-2.0, -0.30, 3.0)

_REGION_EXPONENT: Final = -0.8
_REGION_MEDIAN_DENSITY: Final = (
    1200.0,
    45.0,
    300.0,
    90.0,
    2500.0,
    150.0,
    60.0,
    700.0,
    35.0,
    220.0,
    400.0,
    80.0,
    1600.0,
    120.0,
    55.0,
    500.0,
    260.0,
    70.0,
    900.0,
    180.0,
)
_DENSITY_LOG_SD: Final = 1.1
_DENSITY_MIN: Final = 1.0
_DENSITY_MAX: Final = 30000.0
_AREA_THRESHOLDS: Final = (50.0, 200.0, 500.0, 2000.0, 10000.0)

_NOISE_CORRELATION: Final = 0.5

_EXPOSURE_BETA: Final = (0.9, 1.3)
_DAYS_PER_YEAR: Final = 365

NOISE_BASES: Final[tuple[tuple[str, str, float, float], ...]] = (
    ("driver_age", "x", 45.58, 14.27),
    ("bonus_malus", "x", 57.40, 14.16),
    ("vehicle_age", "x", 6.680, 5.593),
    ("density", "log(x)", 5.586, 1.745),
    ("vehicle_power", "x", 6.473, 1.463),
)
"""Base features of the noise columns: ``(feature, transform, mean, sd)``.

Column ``aux_j`` uses entry ``(j - 1) % 5``. The mean and sd standardise the
transform; they are fixed numbers, so a noise column never depends on the
sample it is drawn with. They are the population mean and standard deviation
of the transform (the same at every ``dependence_strength``, which leaves the
marginals unchanged), rounded to four significant digits. They were
computed exactly from the distributions of spec §4 (sums over the discrete
supports; closed-form moments of the censored normal for the log density) and
agree with a simulation of 20 million policies within its Monte Carlo error.
``tests/test_portfolio.py`` recomputes them.
"""

# --- validation ----------------------------------------------------------------------


def _check_count(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    number = int(value)
    if number < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {number}")
    return number


def _check_real(value: object, name: str) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _check_dependence(value: object) -> float:
    d = _check_real(value, "dependence_strength")
    if not 0.0 <= d <= 1.0:
        raise ValueError(f"dependence_strength must be in [0, 1], got {value!r}")
    return d


def _check_optional_count(value: object, name: str, low: int, high: int) -> int:
    """Validate a count that is 0 (off) or an integer from `low` to `high`."""
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    number = int(value)
    if number != 0 and not low <= number <= high:
        raise ValueError(f"{name} must be 0 or an integer from {low} to {high}, got {number}")
    return number


def _check_covariate_drift(value: object) -> float:
    xi = _check_real(value, "covariate_drift")
    if not 0.0 <= xi <= 1.0:
        raise ValueError(f"covariate_drift must be in [0, 1], got {value!r}")
    return xi


def _check_start_days(values: object, n: int) -> IntArray:
    """Validate the start days ``k_i``: int64-compatible, shape ``(n,)``, in ``0 .. K - 1``."""
    array = np.asarray(values)
    if array.dtype.kind not in "iu":
        raise TypeError(f"start_days must be an array of integers, got dtype {array.dtype}")
    if array.shape != (n,):
        raise ValueError(f"start_days must have shape ({n},), one per policy, got {array.shape}")
    last = timeline.N_START_DAYS - 1
    if n and not (int(array.min()) >= 0 and int(array.max()) <= last):
        raise ValueError(f"start_days must be days from 0 to {last} since timeline.ORIGIN")
    return np.asarray(array, dtype=np.int64)


@dataclass(frozen=True, eq=False)
class _Transport:
    """Covariate drift of one sample: ``xi > 0`` and the start time ``tau_i`` of every policy.

    Every draw of ``driver_age``, ``vehicle_age``, ``fuel`` and ``density``
    (actual or ghost) goes through the transport of `insbench.timeline` with
    the policy's own ``tau_i`` (spec §12.8). A sample without drift has no
    transport (``None``), and the v0.2 maps run.
    """

    xi: float
    tau: FloatArray


def _draw(values: Any, n: int, name: str) -> Any:
    """Check that a stream delivered one draw of length n."""
    if np.shape(values) != (n,):
        raise ValueError(f"stream {name!r} returned shape {np.shape(values)}, expected ({n},)")
    return values


# --- tables of the DAG ---------------------------------------------------------------


def _bonus_malus_table() -> IntArray:
    """T[l, k] of spec §4.1 for l = 0..13 claim-free years and k = 0..8 claims.

    More than 13 claim-free years change nothing, so ``T[l, k] = T[13, k]`` for
    larger ``l``. Integer arithmetic only.
    """
    table = np.empty((_BM_BONUS_YEARS + 1, _BM_MAX_CLAIMS + 1), dtype=np.int64)
    after_bonus = _BM_START
    for years in range(_BM_BONUS_YEARS + 1):
        if years > 0:
            after_bonus = max(_BM_MIN, (_BM_BONUS_PERCENT * after_bonus) // 100)
        level = after_bonus
        for claims in range(_BM_MAX_CLAIMS + 1):
            if claims > 0:
                level = min(_BM_MAX, (_BM_MALUS_PERCENT * level) // 100)
            table[years, claims] = level
    return table


def _power_probability() -> FloatArray:
    """Binomial probability of vehicle power for every driver age 18..90."""
    age = np.arange(_AGE_MIN, _AGE_MAX + 1, dtype=np.float64)
    base = math.log(_POWER_BASE_P / (1.0 - _POWER_BASE_P))
    logit = base + _POWER_AGE_SLOPE * (age - _POWER_AGE_CENTRE) / _POWER_AGE_SCALE
    return np.asarray(1.0 / (1.0 + np.exp(-logit)), dtype=np.float64)


def _row_cdf(weight: FloatArray) -> FloatArray:
    """Row-wise cumulative probabilities of non-negative weights."""
    cumulative = np.cumsum(weight, axis=1)
    return np.asarray(cumulative / cumulative[:, -1:], dtype=np.float64)


def _brand_cdf() -> FloatArray:
    """Cumulative brand probabilities, one row per vehicle power 4..15."""
    power = np.arange(_POWER_MIN, _POWER_MIN + _POWER_TRIALS + 1, dtype=np.float64)
    share = np.array(_BRAND_SHARE, dtype=np.float64)
    slope = np.array(_BRAND_POWER_SLOPE, dtype=np.float64)
    tilt = slope[None, :] * (power[:, None] - _BRAND_POWER_CENTRE) / _BRAND_POWER_SCALE
    return _row_cdf(share[None, :] * np.exp(tilt))


def _fuel_cdf() -> FloatArray:
    """Cumulative fuel probabilities (petrol, diesel, hybrid), one row per vehicle age 0..30."""
    age = np.arange(0, _VEHICLE_AGE_MAX + 1, dtype=np.float64)
    logits = np.zeros((age.size, 3), dtype=np.float64)
    for column, (intercept, slope, centre) in enumerate((_FUEL_DIESEL, _FUEL_HYBRID), start=1):
        logits[:, column] = intercept + slope * (age - centre)
    return _row_cdf(np.exp(logits))


def _region_probability() -> FloatArray:
    rank = np.arange(1, len(_REGION_MEDIAN_DENSITY) + 1, dtype=np.float64)
    weight = rank**_REGION_EXPONENT
    return np.asarray(weight / weight.sum(), dtype=np.float64)


def _region_cdf() -> FloatArray:
    """Cumulative region probabilities without the last one (which is 1)."""
    return np.asarray(np.cumsum(_region_probability())[:-1], dtype=np.float64)


def _region_log_density() -> FloatArray:
    """Mean ``m_r = log(median_r)`` of the log density in each region."""
    return np.asarray(np.log(np.array(_REGION_MEDIAN_DENSITY, dtype=np.float64)), dtype=np.float64)


def _inverse_cdf_rows(uniform: FloatArray, row: IntArray, cdf: FloatArray) -> IntArray:
    """Category codes by inverse CDF with one uniform per policy.

    Policy ``i`` uses row ``row[i]`` of `cdf`; its code is the number of
    cumulative probabilities (the last one, 1, excluded) that are ``<= u_i``.
    """
    codes = np.zeros(uniform.shape, dtype=np.int64)
    for level in range(cdf.shape[1] - 1):  # a loop over levels, not over policies
        codes += uniform >= cdf[row, level]
    return codes


def _area_codes(density: FloatArray) -> IntArray:
    """Area class of a density: A < 50 <= B < 200 <= C < 500 <= D < 2000 <= E < 10000 <= F."""
    thresholds = np.array(_AREA_THRESHOLDS, dtype=np.float64)
    return np.searchsorted(thresholds, density, side="right").astype(np.int64)


def _categorical(codes: IntArray, name: str) -> Any:
    return pd.Categorical.from_codes(
        codes, categories=list(CATEGORIES[name]), ordered=name in ORDERED_FEATURES
    )


# --- parents: actual and ghost -------------------------------------------------------


def _age(beta: FloatArray, transport: _Transport | None = None) -> IntArray:
    """Driver age ``min(90, 18 + floor(73 B))`` of a Beta(2.0, 3.2) variate ``B``.

    With a `transport`, ``B`` is first raised to ``exp(-0.03 xi tau_i)``
    (`insbench.timeline.drift_driver_age`).
    """
    if transport is not None:
        return timeline.drift_driver_age(beta, transport.tau, transport.xi)
    span = _AGE_MAX - _AGE_MIN + 1
    return np.minimum(_AGE_MAX, _AGE_MIN + np.floor(span * beta).astype(np.int64))


def _licence(age: IntArray, delay: FloatArray) -> IntArray:
    """Licence years ``max(0, A - 18 - floor(E))`` of an age and an exponential delay."""
    return np.maximum(0, age - _AGE_MIN - np.floor(delay).astype(np.int64))


def _vehicle_age(gamma: FloatArray, transport: _Transport | None = None) -> IntArray:
    """Vehicle age ``min(30, floor(G))`` of a Gamma(1.6, scale 4.5) variate ``G``.

    With a `transport`, ``G`` is first scaled by ``exp(0.04 xi tau_i)``
    (`insbench.timeline.drift_vehicle_age`).
    """
    if transport is not None:
        return timeline.drift_vehicle_age(gamma, transport.tau, transport.xi)
    return np.minimum(_VEHICLE_AGE_MAX, np.floor(gamma).astype(np.int64))


def _fuel(uniform: FloatArray, vehicle_age: IntArray, transport: _Transport | None) -> IntArray:
    """Fuel codes by inverse CDF given the vehicle age used (spec §4; §12.8 under drift)."""
    if transport is not None:
        return timeline.drift_fuel(uniform, vehicle_age, transport.tau, transport.xi)
    return _inverse_cdf_rows(uniform, vehicle_age, _fuel_cdf())


def _density(log_density: FloatArray, transport: _Transport | None) -> FloatArray:
    """``clip(exp(log D), 1, 30000)``; under drift ``log D`` is shifted by ``0.04 xi tau_i``."""
    if transport is not None:
        return timeline.drift_density(log_density, transport.tau, transport.xi)
    return np.asarray(np.clip(np.exp(log_density), _DENSITY_MIN, _DENSITY_MAX), dtype=np.float64)


def _power(generator: np.random.Generator, age: IntArray, n: int, name: str) -> IntArray:
    """Vehicle power ``4 + Binomial(11, p(A))`` with the probabilities of `_power_probability`."""
    p = _power_probability()[age - _AGE_MIN]
    successes: IntArray = _draw(generator.binomial(_POWER_TRIALS, p, n), n, name)
    return _POWER_MIN + successes.astype(np.int64)


def _region(uniform: FloatArray) -> IntArray:
    """Region code by inverse CDF of ``Pr(r)`` with one uniform per policy."""
    return np.searchsorted(_region_cdf(), uniform, side="right").astype(np.int64)


def _ghost(
    stream: StreamFactory, parent: str, n: int, transport: _Transport | None = None
) -> IntArray:
    """Draw a ghost `parent` for every policy from the parent's own marginal.

    A ghost parent is the parent feature of an independent policy, drawn from
    the stream ``ghost_<parent>``. A ghost that needs two draws spawns two child
    generators from its stream and makes one draw with each, first then second,
    so that the sample stays prefix-stable in `n`. Under covariate drift every
    ghost age and ghost vehicle age gets the transport of the actual one, with
    the policy's own start time (spec §12.8), so that a ghost has the
    conditional law of the actual parent at that time; the ghost region is not
    transported.
    """
    name = f"ghost_{parent}"
    if parent == "licence_years":  # a driver age (first), then the licence delay (second)
        first, second = stream(name).spawn(2)
        age = _age(_draw(first.beta(*_AGE_BETA, n), n, name), transport)
        return _licence(age, _draw(second.exponential(_LICENCE_DELAY_MEAN, n), n, name))
    if parent == "driver_age":
        return _age(_draw(stream(name).beta(*_AGE_BETA, n), n, name), transport)
    if parent == "vehicle_power":  # a driver age (first), then the power at full coupling
        first, second = stream(name).spawn(2)
        age = _age(_draw(first.beta(*_AGE_BETA, n), n, name), transport)
        return _power(second, age, n, name)
    if parent == "vehicle_age":
        gamma = _draw(stream(name).gamma(*_VEHICLE_AGE_GAMMA, n), n, name)
        return _vehicle_age(gamma, transport)
    if parent == "region":
        return _region(_draw(stream(name).random(n), n, name))
    raise AssertionError(f"no ghost for {parent!r}")  # pragma: no cover


def _parent_used(
    stream: StreamFactory,
    child: str,
    actual: IntArray,
    n: int,
    d: float,
    transport: _Transport | None = None,
) -> IntArray:
    """Return the parent value that `child` uses: the actual one if coupled, else a ghost.

    Policy ``i`` is coupled if ``u_i < d``, ``u_i`` from stream ``couple_<child>``.
    With ``d = 1`` every policy is coupled and neither the coupling stream nor the
    ghost stream is used; with ``d = 0`` none is and the coupling stream is not used.
    The ghost gets the covariate-drift `transport` (`_ghost`).
    """
    if d == 1.0:
        return actual
    ghost = _ghost(stream, _COUPLINGS[child], n, transport)
    if d == 0.0:
        return ghost
    name = f"couple_{child}"
    coupled = _draw(stream(name).random(n), n, name) < d
    return np.where(coupled, actual, ghost)


# --- samplers ------------------------------------------------------------------------


def sample_features(
    stream: StreamFactory,
    n: int,
    *,
    dependence_strength: float,
    n_vehicle_models: int = 0,
    n_postcodes: int = 0,
    covariate_drift: float = 0.0,
    start_days: ArrayLike | None = None,
) -> pd.DataFrame:
    """Draw the features of ``n`` policies along the DAG of spec §4 and §12.

    Five features are *coupled* to a parent: ``bonus_malus`` to
    ``licence_years``, ``vehicle_power`` to ``driver_age``, ``vehicle_brand``
    to ``vehicle_power``, ``fuel`` to ``vehicle_age`` and ``density`` to
    ``region``. For each coupled feature, policy ``i`` uses its actual parent
    with probability ``d`` (one uniform ``u_i`` per policy, coupled if
    ``u_i < d``) and otherwise a *ghost* parent: the parent of an independent
    policy, drawn from the parent's own marginal. The coupling itself (the
    formula that maps the parent to the child's distribution) is the same at
    every ``d``. Hence the marginal distribution of every feature does not
    depend on ``d``, and for each edge ``Cov(g(child), h(parent))`` is ``d``
    times its value at ``d = 1`` for any functions ``g`` and ``h``.

    Two optional high-cardinality columns follow the ten base features (spec
    §12.3): ``vehicle_model`` (spec §12.4), drawn within the brand the policy
    actually has (`sample_vehicle_models`), and ``postcode`` (spec §12.5),
    drawn within the policy's actual region by the copula of
    `insbench.geography.sample_postcodes` from the latent standard normal
    ``Z`` of its density draw (the sixth coupling: a ghost ``Z'`` with
    probability ``1 - d``). Nesting is a logical constraint, not a coupling:
    the model always lies in the brand and the postcode in the region, at
    every ``d``.

    With ``covariate_drift`` ``xi > 0`` (spec §12.8), the draws of
    ``driver_age``, ``vehicle_age``, ``fuel`` and ``density`` are transported
    by each policy's start time ``tau_i = k_i / 365`` (`insbench.timeline`):
    the ages through the transports of `insbench.timeline.drift_driver_age`
    and `insbench.timeline.drift_vehicle_age`, the fuel through the drifted
    logits of `insbench.timeline.drift_fuel`, and the log density by the shift
    of `insbench.timeline.drift_density`. Every ghost age and ghost vehicle
    age gets the same transport with the policy's own ``tau_i``, so the
    marginals still do not depend on ``d`` at any ``tau``. ``licence_years``,
    ``bonus_malus``, ``vehicle_power``, ``vehicle_brand``, ``area`` and
    ``vehicle_model`` follow through the DAG. ``region``, the ghost region and
    the latent ``Z`` (hence the postcode given the region) do not drift. No
    stream gains or loses a draw.

    Parameters
    ----------
    stream : StreamFactory
        Maps a sub-stream name to its generator. Called once for each of
        ``driver_age``, ``licence_years``, ``bonus_malus``, ``vehicle_age``,
        ``vehicle_power``, ``vehicle_brand``, ``fuel``, ``region`` and
        ``density`` (``area`` is derived from the density and uses no
        randomness). If ``d < 1``, also once for each ghost stream
        ``ghost_licence_years``, ``ghost_driver_age``, ``ghost_vehicle_power``,
        ``ghost_vehicle_age`` and ``ghost_region``; if ``0 < d < 1``, also once
        for each coupling stream ``couple_<child>`` of the five coupled
        features. With ``n_vehicle_models > 0``, once for ``vehicle_model``;
        with ``n_postcodes > 0``, once for ``postcode``, and also for
        ``ghost_density`` if ``d < 1`` and ``couple_postcode`` if ``0 < d <
        1``. Each generator makes one draw of length `n`, except
        ``ghost_licence_years`` and ``ghost_vehicle_power``, which spawn two
        child generators that make one draw each.
    n : int
        Number of policies, at least 1.
    dependence_strength : float
        The knob ``d`` in ``[0, 1]``: for each coupled feature, independently,
        the probability that a policy's value follows its actual parent (a
        chain of two edges, such as driver_age, vehicle_power and
        vehicle_brand, therefore scales its covariance with ``d**2``). The
        same policies stay coupled as ``d`` grows, but ``bonus_malus`` and
        ``vehicle_brand`` are not paired across values of ``d``: the claim
        count behind ``bonus_malus`` comes from one stream whose draws shift
        when an earlier policy's rate changes, and a brand follows the power
        actually drawn. With ``d = 1`` the output is that
        of the full DAG; with ``d = 0`` no coupled feature depends on its
        actual parent. The logical constraints ``licence_years <= driver_age -
        18`` and ``area`` derived from ``density``, and the delay between the
        18th birthday and the licence, are not couplings: they hold at every
        ``d``, so ``corr(driver_age, licence_years)`` (0.98) does not depend on
        the knob.
    n_vehicle_models : int, default 0
        0 (no ``vehicle_model`` column) or the size of the catalogue, 24 to
        2000 (`vehicle_model_catalogue`).
    n_postcodes : int, default 0
        0 (no ``postcode`` column) or the number of postcodes, 200 to 5000
        (`insbench.geography.geometry`).
    covariate_drift : float, default 0.0
        The knob ``xi`` in ``[0, 1]``. At 0 the v0.2 maps run, whatever
        `start_days` is, and no transport is called.
    start_days : array-like of int, optional
        The start day ``k_i`` (days since `insbench.timeline.ORIGIN`, ``0 ..
        1825``) of every policy, shape ``(n,)``, as drawn by
        `insbench.timeline.sample_start_days`. Required iff ``covariate_drift
        > 0``; validated whenever it is given.

    Returns
    -------
    pandas.DataFrame
        With a ``RangeIndex``, the columns `FEATURES` in order: ``driver_age``,
        ``licence_years``, ``bonus_malus``, ``vehicle_age`` and
        ``vehicle_power`` are int64; ``density`` is float64; ``vehicle_brand``,
        ``fuel`` and ``region`` are categorical with the lists of `CATEGORIES`;
        ``area`` is an ordered categorical. Then ``vehicle_model`` iff
        ``n_vehicle_models > 0`` (unordered categorical, the labels of
        `vehicle_model_catalogue`) and ``postcode`` iff ``n_postcodes > 0``
        (unordered categorical, the labels of
        `insbench.geography.postcode_table`). The ten base columns do not
        depend on `n_vehicle_models` or `n_postcodes`, bit for bit.

    Raises
    ------
    TypeError
        If `n`, `n_vehicle_models` or `n_postcodes` is not an integer,
        `dependence_strength` or `covariate_drift` is not a real number, or
        `start_days` is not an array of integers.
    ValueError
        If ``n < 1``, `dependence_strength` or `covariate_drift` is not in
        ``[0, 1]``, a count is neither 0 nor in its range, `start_days` is
        missing while ``covariate_drift > 0``, or it has the wrong shape or a
        day outside ``0 .. 1825``.

    See Also
    --------
    feature_dag : The distributions and their parameters.

    Examples
    --------
    >>> from insbench.portfolio import sample_features
    >>> from insbench.rng import sample_stream
    >>> stream = lambda name: sample_stream(0, "features", name)
    >>> X = sample_features(stream, 1000, dependence_strength=1.0)
    >>> X.shape
    (1000, 10)
    >>> bool((X["licence_years"] <= X["driver_age"] - 18).all())
    True
    >>> list(X["area"].cat.categories)
    ['A', 'B', 'C', 'D', 'E', 'F']

    The high-cardinality columns come after the base features, which they
    leave unchanged:

    >>> wide = sample_features(
    ...     stream, 1000, dependence_strength=1.0, n_vehicle_models=400, n_postcodes=2000
    ... )
    >>> list(wide.columns[9:])
    ['area', 'vehicle_model', 'postcode']
    >>> wide.iloc[:, :10].equals(X)
    True

    Covariate drift ages the portfolio with the start day:

    >>> import numpy as np
    >>> late = sample_features(
    ...     stream, 1000, dependence_strength=1.0, covariate_drift=1.0,
    ...     start_days=np.full(1000, 1825),
    ... )
    >>> bool((late["driver_age"] >= X["driver_age"]).all())
    True
    """
    n = _check_count(n, "n", 1)
    d = _check_dependence(dependence_strength)
    low, high = VEHICLE_MODEL_RANGE
    n_models = _check_optional_count(n_vehicle_models, "n_vehicle_models", low, high)
    n_codes = _check_optional_count(
        n_postcodes, "n_postcodes", geography.MIN_POSTCODES, geography.MAX_POSTCODES
    )
    xi = _check_covariate_drift(covariate_drift)
    days = None if start_days is None else _check_start_days(start_days, n)
    transport: _Transport | None = None
    if xi > 0.0:
        if days is None:
            raise ValueError(
                "covariate_drift > 0 needs start_days, the start day of every policy "
                "(insbench.timeline.sample_start_days)"
            )
        transport = _Transport(xi=xi, tau=timeline.years(days))

    # driver_age: A = min(90, 18 + floor(73 B)), B ~ Beta(2.0, 3.2) (B transported by drift).
    age = _age(_draw(stream("driver_age").beta(*_AGE_BETA, n), n, "driver_age"), transport)

    # licence_years: L = max(0, A - 18 - floor(E)), E ~ Exp(mean 3).
    delay = _draw(stream("licence_years").exponential(_LICENCE_DELAY_MEAN, n), n, "licence_years")
    licence = _licence(age, delay)

    # bonus_malus: T[min(13, L'), K], K = min(8, Poisson(0.20 + 0.15 1[L' < 3])), where L'
    # is the licence_years used (actual or ghost). T[l] = T[13] for l >= 13.
    licence_used = _parent_used(stream, "bonus_malus", licence, n, d, transport)
    rate = np.where(
        licence_used < _BM_NOVICE_YEARS, _BM_CLAIM_RATE + _BM_NOVICE_EXTRA_RATE, _BM_CLAIM_RATE
    )
    claims = np.minimum(
        _BM_MAX_CLAIMS, _draw(stream("bonus_malus").poisson(rate, n), n, "bonus_malus")
    )
    bonus_years = np.minimum(licence_used, _BM_BONUS_YEARS)
    bonus_malus = _bonus_malus_table()[bonus_years, claims]

    # vehicle_age: V = min(30, floor(G)), G ~ Gamma(1.6, scale 4.5) (G transported by drift).
    vehicle_age = _vehicle_age(
        _draw(stream("vehicle_age").gamma(*_VEHICLE_AGE_GAMMA, n), n, "vehicle_age"), transport
    )

    # vehicle_power: P = 4 + Binomial(11, p), logit p = logit 0.22 + 0.25 (A' - 45) / 14.
    age_used = _parent_used(stream, "vehicle_power", age, n, d, transport)
    power = _power(stream("vehicle_power"), age_used, n, "vehicle_power")

    # vehicle_brand, fuel, region: inverse CDF with one uniform per policy.
    power_used = _parent_used(stream, "vehicle_brand", power, n, d, transport)
    brand = _inverse_cdf_rows(
        _draw(stream("vehicle_brand").random(n), n, "vehicle_brand"),
        power_used - _POWER_MIN,
        _brand_cdf(),
    )
    vehicle_age_used = _parent_used(stream, "fuel", vehicle_age, n, d, transport)
    fuel = _fuel(_draw(stream("fuel").random(n), n, "fuel"), vehicle_age_used, transport)
    region = _region(_draw(stream("region").random(n), n, "region"))

    # density: log D = m_r' + 1.1 Z (+ 0.04 xi tau under drift), clipped to [1, 30000],
    # r' the region used. Neither the region nor Z is transported.
    region_used = _parent_used(stream, "density", region, n, d)
    normal = _draw(stream("density").standard_normal(n), n, "density")
    log_density = _region_log_density()[region_used] + _DENSITY_LOG_SD * normal
    density = _density(log_density, transport)

    columns: dict[str, Any] = {
        "driver_age": age,
        "licence_years": licence,
        "bonus_malus": bonus_malus,
        "vehicle_age": vehicle_age,
        "vehicle_power": power,
        "vehicle_brand": _categorical(brand, "vehicle_brand"),
        "fuel": _categorical(fuel, "fuel"),
        "region": _categorical(region, "region"),
        "density": density,
        "area": _categorical(_area_codes(density), "area"),
    }
    # vehicle_model: within the brand actually drawn (spec §12.4).
    if n_models > 0:
        columns["vehicle_model"] = sample_vehicle_models(stream, columns["vehicle_brand"], n_models)
    # postcode: within the actual region, from the untransported latent normal Z of the
    # density draw (or a ghost Z' for an uncoupled policy; spec §12.5).
    if n_codes > 0:
        codes = geography.sample_postcodes(stream, region, normal, n_codes, dependence_strength=d)
        columns["postcode"] = geography.postcode_categorical(codes, n_codes)
    return pd.DataFrame(columns)


def noise_columns(k: int) -> tuple[str, ...]:
    """Return the names of the first `k` noise features.

    Parameters
    ----------
    k : int
        Number of noise features, at least 0.

    Returns
    -------
    tuple of str
        ``("aux_01", ..., "aux_k")``; also the names of their sub-streams.

    Examples
    --------
    >>> from insbench.portfolio import noise_columns
    >>> noise_columns(3)
    ('aux_01', 'aux_02', 'aux_03')
    """
    return tuple(f"aux_{j:02d}" for j in range(1, _check_count(k, "k", 0) + 1))


def sample_noise_features(
    stream: StreamFactory, features: pd.DataFrame, k: int, *, dependence_strength: float
) -> pd.DataFrame:
    r"""Draw `k` noise features ``aux_01``, ..., ``aux_k`` (spec §4.4).

    .. math:: \text{aux}_j = \rho_j u_j + \sqrt{1 - \rho_j^2}\, \varepsilon_j,
              \qquad \varepsilon_j \sim N(0, 1)

    where :math:`u_j` is the fixed standardisation of base feature
    ``NOISE_BASES[(j - 1) % 5]`` and :math:`\rho_j = 0.5 d` for odd :math:`j`,
    0 for even :math:`j`. Noise features never enter the truth.

    Parameters
    ----------
    stream : StreamFactory
        Maps ``"aux_01"``, ``"aux_02"``, ... to the generator of that column.
    features : pandas.DataFrame
        Output of `sample_features` for the same policies. Only the base
        features of the correlated columns are read.
    k : int
        Number of noise features, at least 0.
    dependence_strength : float
        The knob ``d`` in ``[0, 1]``. With ``d = 0`` every column is pure noise.

    Returns
    -------
    pandas.DataFrame
        `k` float64 columns named by `noise_columns`, with the index of
        `features`. Column ``j`` depends only on its own stream and its base
        feature, so raising `k` keeps the existing columns bit for bit.

    Raises
    ------
    TypeError
        If `k` is not an integer, `dependence_strength` is not a real number or
        `features` is not a DataFrame.
    ValueError
        If ``k < 0``, `dependence_strength` is not in ``[0, 1]``, or `features`
        lacks a base feature that is needed.

    Examples
    --------
    >>> from insbench.portfolio import sample_features, sample_noise_features
    >>> from insbench.rng import sample_stream
    >>> stream = lambda name: sample_stream(0, "features", name)
    >>> X = sample_features(stream, 500, dependence_strength=1.0)
    >>> noise = sample_noise_features(stream, X, 3, dependence_strength=1.0)
    >>> list(noise.columns), noise.shape
    (['aux_01', 'aux_02', 'aux_03'], (500, 3))
    """
    names = noise_columns(k)
    d = _check_dependence(dependence_strength)
    if not isinstance(features, pd.DataFrame):
        raise TypeError(f"features must be a pandas DataFrame, got {type(features).__name__}")
    n = len(features)
    rho = _NOISE_CORRELATION * d
    correlated = [] if rho == 0.0 else list(range(0, len(names), 2))  # odd j, zero-based index
    needed = {NOISE_BASES[index % len(NOISE_BASES)][0] for index in correlated}
    missing = [name for name in FEATURES if name in needed and name not in features.columns]
    if missing:
        raise ValueError(f"features lacks the columns {missing} needed by the noise features")

    # One row per column: the frame below takes the transpose without copying, and
    # every column is contiguous.
    block = np.empty((len(names), n), dtype=np.float64)
    for index, name in enumerate(names):  # a loop over columns, not over policies
        stream(name).standard_normal(n, out=block[index])
    standardised: dict[int, FloatArray] = {}
    residual = math.sqrt(1.0 - rho * rho)
    for index in correlated:
        base = index % len(NOISE_BASES)
        if base not in standardised:
            feature, formula, mean, sd = NOISE_BASES[base]
            values = np.asarray(features[feature], dtype=np.float64)
            if formula == "log(x)":
                if not (values > 0.0).all():
                    raise ValueError(f"values of {feature!r} must be positive")
                values = np.log(values)
            standardised[base] = (values - mean) / sd
        block[index] *= residual
        block[index] += rho * standardised[base]
    # dtype=str keeps the type of the column labels when there are no columns.
    columns = pd.Index(list(names), dtype=str)
    return pd.DataFrame(block.T, index=features.index, columns=columns, copy=False)


def sample_exposure(stream: StreamFactory, n: int, *, full_year_share: float) -> FloatArray:
    """Draw the exposure of ``n`` policies in years (spec §4.5, D-021).

    A policy runs a full year (365 days) with probability `full_year_share`,
    otherwise ``1 + min(363, floor(364 * Beta(0.9, 1.3)))`` days; the exposure
    is ``days / 365``. It is independent of the features in v0.1.

    Parameters
    ----------
    stream : StreamFactory
        Maps ``"full"`` and ``"partial"`` to generators. ``"full"`` gives one
        uniform per policy that decides whether the policy runs a full year;
        ``"partial"`` gives one partial term per policy, used only if it does
        not. Changing `full_year_share` therefore never reshuffles the partial
        terms.
    n : int
        Number of policies, at least 1.
    full_year_share : float
        Probability of a full year, in ``[0, 1]``.

    Returns
    -------
    numpy.ndarray
        float64 array of shape ``(n,)`` with values ``days / 365`` in
        ``(0, 1]``, ``days`` an integer from 1 to 365.

    Raises
    ------
    TypeError
        If `n` is not an integer or `full_year_share` is not a real number.
    ValueError
        If ``n < 1`` or `full_year_share` is outside ``[0, 1]``.

    Examples
    --------
    >>> from insbench.portfolio import sample_exposure
    >>> from insbench.rng import sample_stream
    >>> e = sample_exposure(
    ...     lambda name: sample_stream(0, "exposure", name), 1000, full_year_share=0.25
    ... )
    >>> e.shape, bool((e > 0).all()), bool((e <= 1).all())
    ((1000,), True, True)
    """
    days = _exposure_days(stream, n, full_year_share=full_year_share)
    return np.asarray(days / float(_DAYS_PER_YEAR), dtype=np.float64)


def _exposure_days(stream: StreamFactory, n: int, *, full_year_share: float) -> IntArray:
    """Draw the integer days at risk ``D_i`` of `sample_exposure` (spec §4.5, §12.8).

    `sample_exposure` returns ``D_i / 365``; the integer day count also fixes
    the policy's period at risk, the days ``k_i .. k_i + D_i - 1``. Same
    arguments, validation and draws as `sample_exposure`.
    """
    n = _check_count(n, "n", 1)
    share = _check_real(full_year_share, "full_year_share")
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"full_year_share must be in [0, 1], got {full_year_share!r}")
    uniform = _draw(stream("full").random(n), n, "full")
    beta = _draw(stream("partial").beta(*_EXPOSURE_BETA, n), n, "partial")
    partial_span = _DAYS_PER_YEAR - 1
    partial = 1 + np.minimum(partial_span - 1, np.floor(partial_span * beta).astype(np.int64))
    return np.asarray(np.where(uniform < share, _DAYS_PER_YEAR, partial), dtype=np.int64)


# --- vehicle models (spec §12.4) -----------------------------------------------------

VEHICLE_MODEL_RANGE: Final[tuple[int, int]] = (24, 2000)
"""Smallest and largest size of a vehicle-model catalogue (the knob ``n_vehicle_models``).

The knob is 0 (no ``vehicle_model`` column) or an integer in this range
(spec §12.1). With at most 2000 models a brand has at most 343, so three
digits number the ranks of a brand.
"""

MIN_MODELS_PER_BRAND: Final[int] = 2
"""Number of models that every brand has at least (provisional, spec §12.4)."""

MODEL_ZIPF_EXPONENT: Final[float] = 1.0
r"""Zipf exponent of the popularity of the models within a brand (provisional, spec §12.4).

:math:`p(k \mid b) = (1/k) / H_{m_b}`. The tables are built from ``1.0 / k``
with one sequential cumulative sum and one division, without ``exp``, ``log``
or ``pow``, so they are bit-identical on every platform; that construction is
the one for this exponent.
"""

# The brand shares of spec §4.2 as integers: the allocation compares them exactly.
_BRAND_UNITS: Final[tuple[int, ...]] = tuple(int(share) for share in _BRAND_SHARE)


@dataclass(frozen=True, eq=False)
class VehicleModelCatalogue:
    r"""The vehicle models of one catalogue size (spec §12.4).

    Build one with `vehicle_model_catalogue`, which caches one per size: the
    catalogue is the same in every world (D-020). Every array is read-only.

    Attributes
    ----------
    n_vehicle_models : int
        Number of models :math:`n`, in `VEHICLE_MODEL_RANGE`.
    models_per_brand : tuple of int
        :math:`m_b` for the brands ``B01`` ... ``B12``; they sum to :math:`n`.
    offsets : tuple of int
        :math:`o_b = \sum_{c < b} m_c`: the code of the first model of each
        brand.
    labels : tuple of str
        The category list of the ``vehicle_model`` column: ``"<brand>-<kkk>"``
        with :math:`k = 1..m_b` the popularity rank within the brand, in
        brand-major order, then by rank. Model :math:`j` (its code) has the
        label ``labels[j]``, and :math:`j = o_b + k - 1`.
    brand_codes : numpy.ndarray
        int64, shape ``(n,)``: the brand :math:`b(j)` of each model, as a code
        of ``CATEGORIES["vehicle_brand"]``.
    ranks : numpy.ndarray
        int64, shape ``(n,)``: the rank :math:`k(j)` of each model, from 1.
    probabilities : numpy.ndarray
        float64, shape ``(n,)``: :math:`p(k(j) \mid b(j)) = (1/k) / H_{m_b}`,
        the share of model :math:`j` among the policies of its brand.
    cdfs : tuple of numpy.ndarray
        For each brand, :math:`C_b[k] = (\sum_{l \le k} 1/l) / H_{m_b}` for
        :math:`k = 1..m_b - 1` (float64, length :math:`m_b - 1`): the
        thresholds of the inverse CDF of `sample_vehicle_models`.

    Examples
    --------
    >>> from insbench.portfolio import vehicle_model_catalogue
    >>> catalogue = vehicle_model_catalogue(400)
    >>> catalogue.models_per_brand
    (69, 57, 51, 46, 40, 34, 29, 23, 17, 17, 11, 6)
    >>> catalogue.labels[:2], catalogue.labels[-1]
    (('B01-001', 'B01-002'), 'B12-006')
    """

    n_vehicle_models: int
    models_per_brand: tuple[int, ...]
    offsets: tuple[int, ...]
    labels: tuple[str, ...]
    brand_codes: IntArray
    ranks: IntArray
    probabilities: FloatArray
    cdfs: tuple[FloatArray, ...]


def _check_vehicle_models(value: object) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise TypeError(f"n_vehicle_models must be an int, got {type(value).__name__}")
    number = int(value)
    low, high = VEHICLE_MODEL_RANGE
    if not low <= number <= high:
        raise ValueError(
            f"a vehicle-model catalogue needs n_vehicle_models from {low} to {high}, got {number}"
        )
    return number


def _webster(n: int) -> tuple[int, ...]:
    """Models per brand by Webster's method (Sainte-Laguë) with at least two per brand.

    Every brand starts with `MIN_MODELS_PER_BRAND` models; each remaining model
    goes to the brand with the largest ``pi_b / (m_b + 1/2)``. Brand ``b`` beats
    brand ``c`` iff ``pi_b (2 m_c + 1) > pi_c (2 m_b + 1)``, in integers, and a
    tie goes to the smaller ``b`` (the scan replaces the leader only when it is
    beaten strictly).
    """
    counts = [MIN_MODELS_PER_BRAND] * len(_BRAND_UNITS)
    for _ in range(n - sum(counts)):  # a loop over models, not over policies
        best = 0
        for brand in range(1, len(counts)):
            if _BRAND_UNITS[brand] * (2 * counts[best] + 1) > _BRAND_UNITS[best] * (
                2 * counts[brand] + 1
            ):
                best = brand
        counts[best] += 1
    return tuple(counts)


def _zipf_tables(m: int) -> tuple[FloatArray, FloatArray]:
    """Return ``p(k | b)`` for ``k = 1..m`` and the thresholds ``C_b[k]`` for ``k = 1..m - 1``.

    ``w_l = 1.0 / l`` (correctly rounded), one sequential cumulative sum (numpy's
    ``cumsum`` adds in order, unlike ``sum``) and one division by the last partial
    sum: every operation is a correctly rounded IEEE operation, so the tables are
    the same on every platform.
    """
    weights = 1.0 / np.arange(1, m + 1, dtype=np.float64)
    partial = np.cumsum(weights)
    total = partial[-1]
    probabilities = np.asarray(weights / total, dtype=np.float64)
    cdf = np.asarray(partial[:-1] / total, dtype=np.float64)
    probabilities.setflags(write=False)
    cdf.setflags(write=False)
    return probabilities, cdf


@functools.cache
def _catalogue(n: int) -> VehicleModelCatalogue:
    counts = _webster(n)
    offsets = tuple(int(value) for value in np.cumsum((0, *counts[:-1])))
    brands = CATEGORIES["vehicle_brand"]
    labels = tuple(
        f"{brand}-{rank:03d}"
        for brand, m in zip(brands, counts, strict=True)
        for rank in range(1, m + 1)  # a loop over models
    )
    brand_codes = np.repeat(np.arange(len(brands), dtype=np.int64), counts)
    ranks = np.concatenate([np.arange(1, m + 1, dtype=np.int64) for m in counts])
    tables = [_zipf_tables(m) for m in counts]
    probabilities = np.concatenate([p for p, _ in tables])
    for array in (brand_codes, ranks, probabilities):
        array.setflags(write=False)
    return VehicleModelCatalogue(
        n_vehicle_models=n,
        models_per_brand=counts,
        offsets=offsets,
        labels=labels,
        brand_codes=brand_codes,
        ranks=ranks,
        probabilities=probabilities,
        cdfs=tuple(cdf for _, cdf in tables),
    )


def vehicle_model_catalogue(n_vehicle_models: int) -> VehicleModelCatalogue:
    """Return the catalogue of `n_vehicle_models` vehicle models (spec §12.4).

    The brands share the models by Webster's method (Sainte-Laguë) on the brand
    shares 12, 10, 9, 8, 7, 6, 5, 4, 3, 3, 2, 1 of spec §4.2, with at least
    `MIN_MODELS_PER_BRAND` models per brand. The method is house-monotone:
    one more model adds one model to one brand. Within a brand the models are
    ranked by popularity, Zipf with exponent `MODEL_ZIPF_EXPONENT`.

    Parameters
    ----------
    n_vehicle_models : int
        Number of models, in `VEHICLE_MODEL_RANGE` (24 to 2000).

    Returns
    -------
    VehicleModelCatalogue
        Frozen, and the same object for every call with the same size.

    Raises
    ------
    TypeError
        If `n_vehicle_models` is not an integer.
    ValueError
        If it is outside `VEHICLE_MODEL_RANGE`.

    Examples
    --------
    >>> from insbench.portfolio import vehicle_model_catalogue
    >>> vehicle_model_catalogue(24).models_per_brand
    (2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2)
    >>> catalogue = vehicle_model_catalogue(2000)
    >>> catalogue.models_per_brand[0], catalogue.labels[catalogue.offsets[2] + 16]
    (343, 'B03-017')
    >>> vehicle_model_catalogue(2000) is catalogue
    True
    """
    return _catalogue(_check_vehicle_models(n_vehicle_models))


def _model_codes(
    uniform: FloatArray, brand: IntArray, catalogue: VehicleModelCatalogue
) -> IntArray:
    """Model codes by inverse CDF within each policy's brand, one uniform per policy.

    The rank of policy ``i`` is ``1 + #{l < m_b : C_b[l] <= u_i}``
    (``searchsorted(..., side="right")``) and its code ``o_b + rank - 1``. The
    comparisons are exact, so the codes are the same on every platform.
    """
    codes = np.empty(brand.shape, dtype=np.int64)
    for code, (offset, cdf) in enumerate(zip(catalogue.offsets, catalogue.cdfs, strict=True)):
        rows = np.flatnonzero(brand == code)  # a loop over brands, not over policies
        codes[rows] = offset + np.searchsorted(cdf, uniform[rows], side="right")
    return codes


def sample_vehicle_models(stream: StreamFactory, brand: Any, n_vehicle_models: int) -> Any:
    r"""Draw the vehicle model of every policy within the brand it has (spec §12.4).

    Policy ``i`` of brand :math:`b` gets rank :math:`k` with probability
    :math:`p(k \mid b) = (1/k) / H_{m_b}`: one uniform :math:`u_i` per policy is
    compared with the thresholds of its brand
    (`VehicleModelCatalogue.cdfs`). The model always follows the brand the
    policy actually has, whatever ``dependence_strength`` is: nesting is a
    logical constraint, not a coupling, and there is no ghost stream. Given its
    brand, a policy's model is independent of every other feature.

    Parameters
    ----------
    stream : StreamFactory
        Called once, with ``"vehicle_model"``, for one draw ``random(n)``:
        ``lambda name: sample_stream(seed, "features", name)`` for a portfolio
        (``features/vehicle_model``) and ``lambda name: world_stream(dgp_seed,
        "ref", name)`` for the reference sample (``ref/vehicle_model``).
    brand : array-like
        The ``vehicle_brand`` of the ``n`` policies: a pandas categorical
        (``Series`` or ``Categorical``) or an array of labels, one-dimensional.
    n_vehicle_models : int
        Size of the catalogue (`vehicle_model_catalogue`).

    Returns
    -------
    pandas.Categorical
        Unordered, with the categories ``vehicle_model_catalogue(n).labels``,
        one model per policy. Policy ``i``'s model depends only on
        :math:`u_i` and its brand, so the column is prefix-stable in ``n``,
        and the comparisons are exact, so it is bit-identical on every
        platform given the brands.

    Raises
    ------
    TypeError
        If `n_vehicle_models` is not an integer.
    ValueError
        If `n_vehicle_models` is outside `VEHICLE_MODEL_RANGE`, `brand` is not
        one-dimensional, or a brand is missing or not in its category list.

    Examples
    --------
    >>> import pandas as pd
    >>> from insbench.portfolio import sample_features, sample_vehicle_models
    >>> from insbench.rng import sample_stream
    >>> stream = lambda name: sample_stream(0, "features", name)
    >>> X = sample_features(stream, 1000, dependence_strength=1.0)
    >>> models = sample_vehicle_models(stream, X["vehicle_brand"], 400)
    >>> len(models), len(models.categories), models.ordered
    (1000, 400, False)
    >>> brands = pd.Series(models).str[:3]  # the model's label starts with its brand
    >>> bool((brands == X["vehicle_brand"].astype(str)).all())
    True
    """
    catalogue = vehicle_model_catalogue(n_vehicle_models)
    if np.ndim(brand) != 1:
        raise ValueError(f"brand must be one-dimensional, got {np.ndim(brand)} dimensions")
    codes = category_codes("vehicle_brand", brand)
    n = codes.size
    uniform = _draw(stream("vehicle_model").random(n), n, "vehicle_model")
    return pd.Categorical.from_codes(
        _model_codes(uniform, codes, catalogue), categories=list(catalogue.labels)
    )


def vehicle_model_codes(n_vehicle_models: int, values: Any) -> IntArray:
    """Return the position of each vehicle model in the catalogue of its size.

    The ``vehicle_model`` analogue of `category_codes` (spec §12.4,
    "Validation"): the truth reads the column through it when the vehicle-model
    weight is positive.

    Parameters
    ----------
    n_vehicle_models : int
        Size of the catalogue (`vehicle_model_catalogue`).
    values : array-like
        A pandas categorical (``Series`` or ``Categorical``) or an array of
        labels, one-dimensional. A categorical with exactly the catalogue's
        categories is read through its codes; any other input through its
        labels.

    Returns
    -------
    numpy.ndarray
        int64 codes, ``0 .. n_vehicle_models - 1``, in the order of
        `VehicleModelCatalogue.labels`.

    Raises
    ------
    TypeError
        If `n_vehicle_models` is not an integer.
    ValueError
        If `n_vehicle_models` is outside `VEHICLE_MODEL_RANGE`, `values` is not
        one-dimensional, or a value is missing or not a label of the catalogue.
        Whether a model belongs to the policy's brand is not checked.

    Examples
    --------
    >>> from insbench.portfolio import vehicle_model_codes
    >>> vehicle_model_codes(24, ["B01-001", "B01-002", "B12-002"])
    array([ 0,  1, 23])
    """
    catalogue = vehicle_model_catalogue(n_vehicle_models)
    labels = catalogue.labels
    data = values.array if isinstance(values, pd.Series) else values
    if isinstance(data, pd.Categorical) and tuple(data.categories) == labels:
        codes = np.asarray(data.codes, dtype=np.int64)
    else:
        if np.ndim(data) != 1:
            raise ValueError(
                f"vehicle_model must be one-dimensional, got {np.ndim(data)} dimensions"
            )
        # The indexer returns -1 for missing values and for labels outside the catalogue.
        index = pd.Index(list(labels), dtype=object)
        codes = np.asarray(index.get_indexer(np.asarray(data, dtype=object)), dtype=np.int64)
    if codes.size and int(codes.min()) < 0:
        bad = np.asarray(data, dtype=object)[codes < 0][0]
        if pd.isna(bad):
            raise ValueError("'vehicle_model' has a missing value")
        per_brand = ", ".join(str(m) for m in catalogue.models_per_brand)
        raise ValueError(
            f"'vehicle_model' has a value outside the catalogue of {catalogue.n_vehicle_models} "
            f"vehicle models: {bad!r}; expected a label '<brand>-<rank>' such as 'B01-001', "
            f"with ranks from 001 to the brand's number of models (B01 to B12: {per_brand})"
        )
    return codes


# --- transforms and the linear design ------------------------------------------------


def transform(name: str, values: ArrayLike) -> FloatArray:
    """Apply the fixed transform ``t_j`` of a numeric feature (spec §5.1).

    Parameters
    ----------
    name : str
        One of `NUMERIC_FEATURES`.
    values : array-like
        Values of the feature.

    Returns
    -------
    numpy.ndarray
        A new float64 array of the same shape: ``log(x / 100)`` for
        ``bonus_malus``, ``log(x)`` for ``density`` and ``x`` itself for the
        other features (`TRANSFORM_FORMULA`).

    Raises
    ------
    ValueError
        If `name` is not a numeric feature of the truth, a value is not finite,
        or a value of ``bonus_malus`` or ``density`` is not positive.

    Examples
    --------
    >>> from insbench.portfolio import transform
    >>> transform("bonus_malus", [100, 50]).round(4)
    array([ 0.    , -0.6931])
    >>> transform("driver_age", [18, 90])
    array([18., 90.])
    """
    if name not in TRANSFORM_FORMULA:
        raise ValueError(
            f"{name!r} is not a numeric feature of the truth; expected one of "
            f"{', '.join(NUMERIC_FEATURES)}"
        )
    x = np.array(values, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError(f"values of {name!r} must be finite")
    formula = TRANSFORM_FORMULA[name]
    if formula == "x":
        return x
    if not (x > 0.0).all():
        raise ValueError(f"values of {name!r} must be positive to take their logarithm")
    if formula == "log(x / 100)":
        x /= 100.0
    return np.asarray(np.log(x), dtype=np.float64)


def category_codes(name: str, values: Any) -> IntArray:
    """Return the position of each value in the fixed category list of a feature.

    Parameters
    ----------
    name : str
        A categorical feature, a key of `CATEGORIES`.
    values : array-like
        A pandas categorical (``Series`` or ``Categorical``) or an array of
        labels.

    Returns
    -------
    numpy.ndarray
        int64 codes; 0 is the reference level.

    Raises
    ------
    ValueError
        If `name` is not a categorical feature, or a value is missing or not in
        the category list.

    Examples
    --------
    >>> from insbench.portfolio import category_codes
    >>> category_codes("fuel", ["petrol", "hybrid", "diesel"])
    array([0, 2, 1])
    """
    if name not in CATEGORIES:
        raise ValueError(
            f"{name!r} is not a categorical feature; expected one of {', '.join(CATEGORIES)}"
        )
    levels = CATEGORIES[name]
    data = values.array if isinstance(values, pd.Series) else values
    if isinstance(data, pd.Categorical) and tuple(data.categories) == levels:
        codes = np.asarray(data.codes, dtype=np.int64)
    else:
        # Not pd.Categorical(labels, categories=...): pandas 3 deprecates passing it values
        # outside the categories. The indexer returns -1 for them and for missing values.
        labels = np.asarray(data, dtype=object)
        index = pd.Index(list(levels), dtype=object)
        codes = np.asarray(index.get_indexer(labels), dtype=np.int64)
    if codes.size and int(codes.min()) < 0:
        bad = np.asarray(data, dtype=object)[codes < 0][0]
        raise ValueError(
            f"{name!r} has a value outside its category list: {bad!r}; "
            f"expected one of {', '.join(levels)}"
        )
    return codes


def _require_columns(frame: pd.DataFrame) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"X must be a pandas DataFrame, got {type(frame).__name__}")
    missing = [
        name for name in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES) if name not in frame.columns
    ]
    if missing:
        raise ValueError(f"X lacks the columns {missing} needed by the linear design")


def linear_design(X: pd.DataFrame) -> tuple[FloatArray, tuple[str, ...]]:  # noqa: N803
    """Build the linear design of spec §5.1.

    The same design is used by the truth components on the reference sample
    and by the ``PoissonGLM`` baseline (D-025). It is a dense matrix: for a
    large portfolio use `linear_predictor`, which never forms it.

    Parameters
    ----------
    X : pandas.DataFrame
        Features with at least the columns of `NUMERIC_FEATURES` and
        `CATEGORICAL_FEATURES`. Other columns (``area``, ``aux_*``) are
        ignored.

    Returns
    -------
    matrix : numpy.ndarray
        float64, C-contiguous, shape ``(len(X), 39)``: a column of ones, the
        transform ``t_j`` of each numeric feature, then 0/1 columns for the
        non-reference levels of ``vehicle_brand``, ``fuel`` and ``region``.
    columns : tuple of str
        `DESIGN_COLUMNS`, the names of the columns of `matrix`.

    Raises
    ------
    TypeError
        If `X` is not a DataFrame.
    ValueError
        If a column is missing, a numeric value is not finite or not in the
        domain of its transform, or a categorical value is not in its category
        list.

    See Also
    --------
    linear_predictor : ``matrix @ coef`` without the matrix.

    Examples
    --------
    >>> from insbench.portfolio import linear_design, sample_features
    >>> from insbench.rng import sample_stream
    >>> X = sample_features(
    ...     lambda name: sample_stream(0, "features", name), 100, dependence_strength=1.0
    ... )
    >>> matrix, columns = linear_design(X)
    >>> matrix.shape
    (100, 39)
    >>> columns[:3], columns[7], columns[-1]
    (('intercept', 'driver_age', 'licence_years'), 'vehicle_brand[B02]', 'region[R20]')
    """
    _require_columns(X)
    n = len(X)
    matrix = np.zeros((n, len(DESIGN_COLUMNS)), dtype=np.float64)
    matrix[:, 0] = 1.0
    for name in NUMERIC_FEATURES:
        matrix[:, DESIGN_SLICES[name].start] = transform(name, X[name])
    rows = np.arange(n)
    for name in CATEGORICAL_FEATURES:
        codes = category_codes(name, X[name])
        present = codes > 0  # the reference level has no column
        matrix[rows[present], DESIGN_SLICES[name].start + codes[present] - 1] = 1.0
    return matrix, DESIGN_COLUMNS


def linear_predictor(X: pd.DataFrame, coef: ArrayLike) -> FloatArray:  # noqa: N803
    """Compute ``linear_design(X)[0] @ coef`` without forming the design.

    The sum is accumulated in the order of `DESIGN_COLUMNS` with elementwise
    operations only: the intercept, ``coef_j * t_j`` for each numeric feature,
    then the coefficient of each policy's level of each categorical feature
    (zero for the reference level). The result does not depend on the BLAS
    library, on the number of threads or on the other rows of `X`, and it needs
    memory for a few vectors of length ``len(X)`` instead of a 39-column matrix.

    Parameters
    ----------
    X : pandas.DataFrame
        Features, as for `linear_design`.
    coef : array-like
        One coefficient per column of `DESIGN_COLUMNS`, shape ``(39,)``.

    Returns
    -------
    numpy.ndarray
        float64 array of shape ``(len(X),)``.

    Raises
    ------
    TypeError
        If `X` is not a DataFrame.
    ValueError
        If `coef` does not have shape ``(39,)``, or `X` is invalid as for
        `linear_design`.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.portfolio import linear_design, linear_predictor, sample_features
    >>> from insbench.rng import sample_stream
    >>> X = sample_features(
    ...     lambda name: sample_stream(0, "features", name), 100, dependence_strength=1.0
    ... )
    >>> coef = np.linspace(-0.2, 0.2, 39)
    >>> bool(np.allclose(linear_predictor(X, coef), linear_design(X)[0].dot(coef)))
    True
    """
    _require_columns(X)
    beta = np.asarray(coef, dtype=np.float64)
    if beta.shape != (len(DESIGN_COLUMNS),):
        raise ValueError(
            f"coef must have shape ({len(DESIGN_COLUMNS)},), one entry per design column, "
            f"got {beta.shape}"
        )
    out = np.full(len(X), beta[0], dtype=np.float64)
    for name in NUMERIC_FEATURES:
        term = transform(name, X[name])
        term *= beta[DESIGN_SLICES[name].start]
        out += term
    for name in CATEGORICAL_FEATURES:
        effect = np.concatenate(([0.0], beta[DESIGN_SLICES[name]]))
        out += effect[category_codes(name, X[name])]
    return out


# --- description for the world card --------------------------------------------------


def feature_dag(knobs: Knobs | None = None) -> dict[str, Any]:
    """Describe the feature DAG and its parameters for the world card.

    Parameters
    ----------
    knobs : Knobs, optional
        The task's resolved knobs (`insbench.config.resolve_knobs`); ``None``
        stands for the defaults. Only ``n_vehicle_models`` and ``n_postcodes``
        change the description (which columns exist, and their categories and
        parameters). The drift rules are recorded at every knob value; the
        value of ``covariate_drift`` itself is in the card's knobs.

    Returns
    -------
    dict
        JSON-ready (plain ``dict``, ``list``, ``str``, ``int``, ``float``,
        ``bool`` and ``None``); a new object on every call. Keys:

        * ``"dependence_strength"``: how the knob ``d`` enters;
        * ``"columns"``: the columns of ``X`` before the noise features, in
          order: `FEATURES`, then ``vehicle_model`` and ``postcode`` when
          present;
        * ``"features"``: for each column of ``"columns"``, then for
          ``start_date`` (which is not a column of ``X``), its ``dtype``,
          ``parents``, ``definition`` (formula as text, in terms of the parent
          value the policy uses), ``parameters``, ``coupling``, ``stream`` (the
          name of its sub-stream, or ``None``), and ``range`` or
          ``categories``. ``coupling`` is ``None`` for a feature that is not
          coupled, otherwise a dict with the ``parent``, the
          ``indicator_stream`` (``couple_<feature>``), the ``ghost_stream``
          and the definition of the ``ghost`` parent. ``driver_age``,
          ``vehicle_age``, ``density`` and ``fuel`` also have a ``drift``
          entry: the ``rule`` under covariate drift, its ``rates`` and how
          the ``ghosts`` are transported;
        * ``"noise_features"`` and ``"exposure"``: the same for the ``aux_*``
          columns and for the exposure.

    Raises
    ------
    TypeError
        If `knobs` is neither a `Knobs` nor ``None``.

    Examples
    --------
    >>> from insbench.portfolio import feature_dag
    >>> dag = feature_dag()
    >>> dag["features"]["vehicle_power"]["parents"]
    ['driver_age']
    >>> dag["features"]["vehicle_power"]["coupling"]["ghost_stream"]
    'ghost_driver_age'
    >>> dag["features"]["fuel"]["categories"]
    ['petrol', 'diesel', 'hybrid']
    >>> dag["features"]["start_date"]["stream"]
    'timeline/start'

    With the knobs of a task that has vehicle models and postcodes:

    >>> import dataclasses
    >>> from insbench.config import resolve_knobs
    >>> knobs = dataclasses.replace(resolve_knobs(2), n_vehicle_models=400, n_postcodes=2000)
    >>> feature_dag(knobs)["columns"][-3:]
    ['area', 'vehicle_model', 'postcode']
    >>> feature_dag(knobs)["features"]["vehicle_model"]["parameters"]["models_per_brand"][:3]
    [69, 57, 51]
    """
    if knobs is not None and not isinstance(knobs, Knobs):
        raise TypeError(f"knobs must be a Knobs or None, got {type(knobs).__name__}")
    n_models = 0 if knobs is None else knobs.n_vehicle_models
    n_codes = 0 if knobs is None else knobs.n_postcodes

    def numeric(name: str, dtype: str) -> dict[str, Any]:
        low, high = FEATURE_RANGE[name]
        bounds = [low, high] if dtype == "float64" else [int(low), int(high)]
        return {"dtype": dtype, "range": bounds}

    def categorical(name: str) -> dict[str, Any]:
        return {
            "dtype": "ordered categorical" if name in ORDERED_FEATURES else "categorical",
            "categories": list(CATEGORIES[name]),
        }

    def coupling(child: str, ghost: str) -> dict[str, Any]:
        parent = _COUPLINGS[child]
        return {
            "parent": parent,
            "indicator_stream": f"couple_{child}",
            "ghost_stream": f"ghost_{parent}",
            "ghost": ghost,
        }

    ghost_age = "min(90, 18 + floor(73 * B')), B' ~ Beta(a, b) of driver_age"
    features: dict[str, dict[str, Any]] = {
        "driver_age": {
            **numeric("driver_age", "int64"),
            "parents": [],
            "definition": "min(90, 18 + floor(73 * B)), B ~ Beta(a, b)",
            "parameters": {"a": _AGE_BETA[0], "b": _AGE_BETA[1]},
            "coupling": None,
            "stream": "driver_age",
        },
        "licence_years": {
            **numeric("licence_years", "int64"),
            "parents": ["driver_age"],
            "definition": "max(0, driver_age - 18 - floor(E)), E ~ Exponential(mean)",
            "parameters": {"mean": _LICENCE_DELAY_MEAN},
            "coupling": None,
            "stream": "licence_years",
        },
        "bonus_malus": {
            **numeric("bonus_malus", "int64"),
            "parents": ["licence_years"],
            "definition": (
                "T[min(13, licence_years), K], "
                "K = min(8, Poisson(claim_rate + novice_extra_rate * [licence_years < 3])); "
                "T[l, k]: start at 100, apply b <- max(50, floor(95 * b / 100)) l times, "
                "then b <- min(230, floor(125 * b / 100)) k times"
            ),
            "parameters": {
                "start": _BM_START,
                "bonus_percent": _BM_BONUS_PERCENT,
                "malus_percent": _BM_MALUS_PERCENT,
                "max_bonus_years": _BM_BONUS_YEARS,
                "max_claims": _BM_MAX_CLAIMS,
                "claim_rate": _BM_CLAIM_RATE,
                "novice_extra_rate": _BM_NOVICE_EXTRA_RATE,
                "novice_years": _BM_NOVICE_YEARS,
                "table": _bonus_malus_table().tolist(),
            },
            "coupling": coupling(
                "bonus_malus",
                f"max(0, A' - 18 - floor(E')), A' = {ghost_age}, E' ~ Exponential(mean) of "
                "licence_years; the stream spawns two child generators: the first draws B', "
                "the second E'",
            ),
            "stream": "bonus_malus",
        },
        "vehicle_age": {
            **numeric("vehicle_age", "int64"),
            "parents": [],
            "definition": "min(30, floor(G)), G ~ Gamma(shape, scale)",
            "parameters": {"shape": _VEHICLE_AGE_GAMMA[0], "scale": _VEHICLE_AGE_GAMMA[1]},
            "coupling": None,
            "stream": "vehicle_age",
        },
        "vehicle_power": {
            **numeric("vehicle_power", "int64"),
            "parents": ["driver_age"],
            "definition": (
                "4 + Binomial(trials, p), "
                "logit(p) = logit(base_p) + age_slope * (driver_age - 45) / 14"
            ),
            "parameters": {
                "trials": _POWER_TRIALS,
                "base_p": _POWER_BASE_P,
                "age_slope": _POWER_AGE_SLOPE,
                "age_centre": _POWER_AGE_CENTRE,
                "age_scale": _POWER_AGE_SCALE,
            },
            "coupling": coupling("vehicle_power", ghost_age),
            "stream": "vehicle_power",
        },
        "vehicle_brand": {
            **categorical("vehicle_brand"),
            "parents": ["vehicle_power"],
            "definition": (
                "Pr(b | power) proportional to share_b * exp(power_slope_b * (power - 6.4) / 2)"
            ),
            "parameters": {
                "share": list(_BRAND_SHARE),
                "power_slope": list(_BRAND_POWER_SLOPE),
                "power_centre": _BRAND_POWER_CENTRE,
                "power_scale": _BRAND_POWER_SCALE,
            },
            "coupling": coupling(
                "vehicle_brand",
                f"4 + Binomial(trials, p(A')) as for vehicle_power, A' = {ghost_age}; "
                "the stream spawns two child generators: the first draws B', the second "
                "the binomial",
            ),
            "stream": "vehicle_brand",
        },
        "fuel": {
            **categorical("fuel"),
            "parents": ["vehicle_age"],
            "definition": (
                "multinomial logit relative to petrol: "
                "diesel = intercept + slope * (vehicle_age - centre), hybrid likewise"
            ),
            "parameters": {
                "diesel": dict(zip(("intercept", "slope", "centre"), _FUEL_DIESEL, strict=True)),
                "hybrid": dict(zip(("intercept", "slope", "centre"), _FUEL_HYBRID, strict=True)),
            },
            "coupling": coupling(
                "fuel", "min(30, floor(G')), G' ~ Gamma(shape, scale) of vehicle_age"
            ),
            "stream": "fuel",
        },
        "region": {
            **categorical("region"),
            "parents": [],
            "definition": "Pr(r) proportional to r ** exponent, r = 1..20",
            "parameters": {"exponent": _REGION_EXPONENT},
            "coupling": None,
            "stream": "region",
        },
        "density": {
            **numeric("density", "float64"),
            "parents": ["region"],
            "definition": (
                "clip(exp(m_r + log_sd * Z), 1, 30000), Z ~ N(0, 1), "
                "m_r = log(region_median[r]), r = region"
            ),
            "parameters": {
                "region_median": list(_REGION_MEDIAN_DENSITY),
                "log_sd": _DENSITY_LOG_SD,
            },
            "coupling": coupling(
                "density", "inverse CDF of Pr(r) of region with one uniform per policy"
            ),
            "stream": "density",
        },
        "area": {
            **categorical("area"),
            "parents": ["density"],
            "definition": "A < 50 <= B < 200 <= C < 500 <= D < 2000 <= E < 10000 <= F (density)",
            "parameters": {"thresholds": list(_AREA_THRESHOLDS)},
            "coupling": None,
            "stream": None,
        },
    }
    ghosts = "Ghost parents get the same transport with the policy's own tau"
    drift: dict[str, dict[str, Any]] = {
        "driver_age": {
            "rates": {"rate": timeline.DRIVER_AGE_DRIFT},
            "ghosts": (
                f"{ghosts}: the ghost ages inside ghost_driver_age, ghost_licence_years and "
                "ghost_vehicle_power use B' ** exp(-0.03 * xi * tau)"
            ),
        },
        "vehicle_age": {
            "rates": {"rate": timeline.VEHICLE_AGE_DRIFT},
            "ghosts": f"{ghosts}: the ghost vehicle age uses G' * exp(0.04 * xi * tau)",
        },
        "density": {
            "rates": {"rate": timeline.DENSITY_DRIFT},
            "ghosts": (
                f"{ghosts}; m_r is that of the region the density uses (actual or ghost). "
                "Neither the region (actual or ghost) nor Z is transported"
            ),
        },
        "fuel": {
            "rates": {
                "diesel_rate": timeline.DIESEL_DRIFT,
                "hybrid_rate": timeline.HYBRID_DRIFT,
                "hybrid_age_scale": timeline.HYBRID_DRIFT_SCALE,
            },
            "ghosts": (
                f"{ghosts}: V is the vehicle age used (actual or ghost, both transported), "
                "so an uncoupled policy uses V' and its own tau"
            ),
        },
    }
    for name, entry in drift.items():
        features[name]["drift"] = {"rule": timeline.COVARIATE_DRIFT_RULES[name], **entry}
    columns = list(FEATURES)
    if n_models > 0:
        catalogue = vehicle_model_catalogue(n_models)
        columns.append("vehicle_model")
        features["vehicle_model"] = {
            "dtype": "categorical",
            "categories": list(catalogue.labels),
            "parents": ["vehicle_brand"],
            "definition": (
                "within the policy's brand b: Pr(rank k | b) = (1/k) / H(m_b), k = 1..m_b; "
                "label '<brand>-<kkk>'"
            ),
            "parameters": {
                "n_vehicle_models": catalogue.n_vehicle_models,
                "models_per_brand": list(catalogue.models_per_brand),
                "zipf_exponent": MODEL_ZIPF_EXPONENT,
                "allocation": (
                    f"Webster (Sainte-Lague), at least {MIN_MODELS_PER_BRAND} per brand, "
                    "by the brand shares pi_b"
                ),
            },
            "coupling": None,
            "stream": "vehicle_model",
        }
    if n_codes > 0:
        columns.append("postcode")
        features["postcode"] = geography.postcode_dag_entry(n_codes)
    first, last = timeline.ORIGIN, timeline.ORIGIN + np.timedelta64(timeline.N_START_DAYS - 1, "D")
    features["start_date"] = {
        "dtype": "datetime64[D]",
        "range": [str(first), str(last)],
        "parents": [],
        "definition": "ORIGIN + min(K - 1, floor(K * u)) days, u ~ U(0, 1)",
        "parameters": {"origin": str(first), "start_days": timeline.N_START_DAYS},
        "coupling": None,
        "stream": "timeline/start",
    }
    return {
        "dependence_strength": (
            "d in [0, 1] is the share of policies whose coupled features follow their "
            "parents. For each coupled feature, policy i uses its actual parent if u_i < d, "
            "u_i ~ U[0, 1) from the stream couple_<feature>, and otherwise a ghost parent "
            "drawn from the parent's own marginal (stream ghost_<parent>); the definitions "
            "are evaluated with the parent value used. The marginal of every feature does not "
            "depend on d, and for each edge the covariance of child and parent is proportional "
            "to d. At d = 1 the coupling and ghost streams are not used; at d = 0 the coupling "
            "streams are not used. The logical constraints (licence_years <= driver_age - 18, "
            "area derived from density) and the delay between the 18th birthday and the "
            "licence are not couplings: corr(driver_age, licence_years) = 0.98 at every d."
        ),
        "columns": columns,
        "features": features,
        "noise_features": {
            "dtype": "float64",
            "columns": "aux_01, aux_02, ...",
            "definition": (
                "aux_j = rho_j * u_j + sqrt(1 - rho_j ** 2) * eps_j, eps_j ~ N(0, 1), "
                "u_j = (transform(base feature) - mean) / sd, base feature (j - 1) mod 5"
            ),
            "parameters": {
                "correlation": _NOISE_CORRELATION,
                "bases": [
                    {"feature": feature, "transform": formula, "mean": mean, "sd": sd}
                    for feature, formula, mean, sd in NOISE_BASES
                ],
            },
            "coupling": "rho_j = correlation * d for odd j, 0 for even j",
            "stream": "aux_<jj>",
        },
        "exposure": {
            "dtype": "float64",
            "range": [1 / _DAYS_PER_YEAR, 1.0],
            "parents": [],
            "definition": (
                "days / 365; days = 365 with probability full_year_share, "
                "otherwise 1 + min(363, floor(364 * B)), B ~ Beta(a, b)"
            ),
            "parameters": {"a": _EXPOSURE_BETA[0], "b": _EXPOSURE_BETA[1]},
            "coupling": None,
            "stream": ["full", "partial"],
        },
    }
