r"""Calendar time: start days, covariate drift, the period truth, claim times and inflation.

Pure functions of spec §12.8 and §12.9 (v0.3). Every policy has a start day
:math:`k_i \in \{0, \dots, K - 1\}` (days since `ORIGIN`) and an integer
number of days at risk :math:`D_i` (spec §4.5); in years,

.. math::

    \tau_i = k_i / 365, \qquad e_i = D_i / 365,

each one IEEE division, so every value below is an exact function of the
integers. The period at risk is :math:`[\tau_i, \tau_i + e_i)`, the days
:math:`k_i, \dots, k_i + D_i - 1`; a year is 365 days throughout and leap
days are calendar labels only. Every period ends before `HORIZON`.

Contents
--------
* **Calendar**: `ORIGIN`, `N_START_DAYS`, `YEAR_DAYS`, `HORIZON` and the
  start days (`start_days_from_uniforms`, `sample_start_days`).
* **Covariate drift** (``covariate_drift`` :math:`\xi`): deterministic
  transports of the draws that `insbench.portfolio.sample_features` makes for
  ``driver_age``, ``vehicle_age``, ``density`` and ``fuel``, by the policy's
  own :math:`\tau_i` (`drift_driver_age`, `drift_vehicle_age`,
  `drift_density`, `drift_fuel`). At :math:`\xi = 0` the v0.2 code path runs
  and none of them is called; each still reduces bit for bit to the v0.2
  mapping at :math:`\tau = 0` or :math:`\xi = 0`.
* **Concept drift** (``concept_drift`` :math:`\zeta`): the log-rate
  :math:`\log\lambda(x_i, \tau) = a_i + b_i\tau` (`log_rate_coefficients`),
  the period average of the rate (`period_rate`, with `phi`) and the
  frozen-time oracle of §12.12 (`frozen_time_truth`).
* **Claim times**: the inverse CDF of the density :math:`\propto e^{b_i\tau}`
  on the period (`claim_fractions`), the day offsets (`claim_day_offsets`),
  the claim times (`claim_times`) and the draw of the sample stream
  ``claim_times`` (`sample_claim_timing`).
* **Inflation** (``inflation`` :math:`r`, :math:`\iota = \log(1 + r)`): the
  price index (`price_index`), the amounts (`inflate_amounts`) and the factor
  :math:`F_i` of ``mu_true`` (`inflation_factor`, `period_severity`).
* **Out-of-time split** (`out_of_time_split`) and the conversions between
  day offsets and dates (`dates_from_days`, `days_from_dates`, `as_day_dates`,
  `frame_dates`, `days_at_risk`).

Where the transports go
-----------------------
`insbench.portfolio.sample_features` draws, for every policy, a Beta(2.0,
3.2) variate :math:`B` (``driver_age``, and the ghost ages inside
``ghost_driver_age``, ``ghost_licence_years`` and ``ghost_vehicle_power``), a
Gamma(1.6, scale 4.5) variate :math:`G` (``vehicle_age`` and
``ghost_vehicle_age``), one uniform for ``fuel`` and one standard normal for
``density``. Under covariate drift each of these draws is mapped through the
transport with the policy's own :math:`\tau_i`, in place of the v0.2 map:

==========================================  =========================================
v0.2 expression                             with covariate drift
==========================================  =========================================
``_age(B)`` (actual and every ghost age)    ``drift_driver_age(B, tau, xi)``
``_vehicle_age(G)`` (actual and ghost)      ``drift_vehicle_age(G, tau, xi)``
``_inverse_cdf_rows(u, V, _fuel_cdf())``    ``drift_fuel(u, V, tau, xi)`` (``V`` the age used)
``clip(exp(m[r] + 1.1 Z), 1, 30000)``       ``drift_density(m[r] + 1.1 Z, tau, xi)``
==========================================  =========================================

No stream gains or loses a draw. The ghost region of ``density`` and the ghost
latent density of the postcode are not transported. This module imports no
other module of insbench except `insbench.rng`, so that `insbench.portfolio`,
`insbench.world`, `insbench.severity`, `insbench.claims` and `insbench.task`
can import it.

Reproducibility
---------------
Start days and, at :math:`\zeta = 0`, claim days are IEEE products and floors;
drifted integers are floors of ``pow`` and ``exp`` results (the class of
:math:`\lfloor 73 B \rfloor`, spec §2). Floats use ``exp``, ``expm1`` and
``log1p``, evaluated in the order the spec writes them. Every function is a
per-policy or per-claim map, so prefix stability carries over from the draws.
"""

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Final, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from insbench.rng import sample_stream

__all__ = [
    "COVARIATE_DRIFT_RULES",
    "DENSITY_DRIFT",
    "DIESEL_DRIFT",
    "DRIVER_AGE_DRIFT",
    "HORIZON",
    "HYBRID_DRIFT",
    "HYBRID_DRIFT_SCALE",
    "LEVEL_TREND",
    "N_START_DAYS",
    "ORIGIN",
    "VEHICLE_AGE_DRIFT",
    "YEAR_DAYS",
    "as_day_dates",
    "claim_day_offsets",
    "claim_fractions",
    "claim_times",
    "dates_from_days",
    "days_at_risk",
    "days_from_dates",
    "drift_density",
    "drift_driver_age",
    "drift_fuel",
    "drift_fuel_cdf",
    "drift_vehicle_age",
    "frame_dates",
    "frozen_time_truth",
    "inflate_amounts",
    "inflation_factor",
    "log_rate_coefficients",
    "n_test_policies",
    "out_of_time_split",
    "period_log_rate",
    "period_rate",
    "period_severity",
    "phi",
    "price_index",
    "sample_claim_timing",
    "sample_start_days",
    "start_days_from_uniforms",
    "years",
]

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]
DayArray: TypeAlias = NDArray[np.datetime64]

# --- calendar (spec §12.8, D-102) ----------------------------------------------------

ORIGIN: Final[np.datetime64] = np.datetime64("2021-01-01", "D")
"""Day 0 of the calendar, 2021-01-01; the price level is 1 there."""

N_START_DAYS: Final[int] = 1826
"""Number of start days :math:`K`: 2021-01-01 to 2025-12-31."""

YEAR_DAYS: Final[int] = 365
"""Length of a year in days, as for exposure (D-021); leap days are labels only."""

HORIZON: Final[float] = (N_START_DAYS - 1 + YEAR_DAYS) / YEAR_DAYS
"""Horizon :math:`T = (K - 1 + 365) / 365 = 6.0` (exact) years: every period ends before it."""

LEVEL_TREND: Final[float] = -0.12
r"""Level trend :math:`\kappa` of the log frequency per year at ``concept_drift`` 1.

Tuned by the drift tuning rule of spec §12.12 on the tuning worlds (D-107, with
the candidate list extended by D-125): the eight listed candidates were not
confirmed, -0.12 was. Provisional (D-091): a stress setting for the drift
criterion, not a calibrated trend. It is not a knob and is the same in every
world (D-020); :math:`|\kappa| \le 1` is required (`log_rate_coefficients`).
"""

# --- covariate drift (spec §12.8, D-103; rates per year, provisional) --------------------

DRIVER_AGE_DRIFT: Final[float] = 0.03
r"""Rate of the driver-age transport: :math:`B \mapsto B^{\exp(-0.03\,\xi\tau)}`."""

VEHICLE_AGE_DRIFT: Final[float] = 0.04
r"""Rate of the vehicle-age transport: :math:`G \mapsto G \exp(0.04\,\xi\tau)`."""

DENSITY_DRIFT: Final[float] = 0.04
r"""Shift of the log density per year: :math:`+0.04\,\xi\tau`."""

DIESEL_DRIFT: Final[float] = 0.30
r"""Fall of the diesel logit (relative to petrol) per year: :math:`-0.30\,\xi\tau`."""

HYBRID_DRIFT: Final[float] = 0.50
r"""Rise of the hybrid logit per year for a new vehicle: :math:`+0.50\,\xi\tau\, e^{-V/5}`."""

HYBRID_DRIFT_SCALE: Final[float] = 5.0
r"""Vehicle-age scale of the hybrid drift: the rise decays as :math:`e^{-V/5}`."""

COVARIATE_DRIFT_RULES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "driver_age": "A = min(90, 18 + floor(73 * B ** exp(-0.03 * xi * tau)))",
        "vehicle_age": "V = min(30, floor(G * exp(0.04 * xi * tau)))",
        "density": "log density = m_r + 1.1 Z + 0.04 * xi * tau, clipped to [1, 30000]",
        "fuel": (
            "logits relative to petrol: diesel 0.1 + 0.04 (V - 7) - 0.30 * xi * tau, "
            "hybrid -2.0 - 0.30 (V - 3) + 0.50 * xi * tau * exp(-V / 5)"
        ),
    }
)
"""The drifted definition of each transported feature, as text for the card (spec §12.8).

``xi`` is ``covariate_drift``, ``tau`` the policy's start time in years. Ghost
parents get the same transport with the policy's own ``tau``.
"""

# Parameters of spec §4 that the transports reproduce. They mirror the private
# constants of insbench.portfolio (which imports this module, so it cannot be
# imported here); tests/test_timeline.py checks that they agree.
_AGE_MIN: Final = 18
_AGE_MAX: Final = 90
_AGE_SPAN: Final = _AGE_MAX - _AGE_MIN + 1  # 73
_VEHICLE_AGE_MAX: Final = 30
_FUEL_DIESEL: Final = (0.1, 0.04, 7.0)  # intercept, slope in vehicle age, centre
_FUEL_HYBRID: Final = (-2.0, -0.30, 3.0)
_DENSITY_MIN: Final = 1.0
_DENSITY_MAX: Final = 30000.0

# |z| below the smallest normal float: the product v * expm1(z) of the claim-time
# inverse CDF would be subnormal and lose its precision (spec §12.8).
_SMALLEST_NORMAL: Final[float] = 2.0**-1022
_TINY: Final[float] = float(np.finfo(np.float64).tiny)  # the floor of spec §5.5
_LOG_MAX: Final[float] = math.log(float(np.finfo(np.float64).max))
_PERIOD_RTOL: Final[float] = 1e-12

# Days representable in datetime64[s], the unit of the frames (spec §12.9). The value
# -2**63 is NaT, so the range is symmetric.
_INT64_MAX: Final[int] = 2**63 - 1
_MAX_FRAME_DAYS: Final[int] = _INT64_MAX // 86_400
# Ceiling of days_at_risk, far above _MAX_FRAME_DAYS (about 1.07e14) and exact in float64.
_MAX_DAYS_AT_RISK: Final[float] = 2.0**62
# Days per unit, at most, of the units that are a whole number of days.
_UNIT_DAYS: Final[Mapping[str, int]] = MappingProxyType({"Y": 366, "M": 31, "W": 7, "D": 1})
# Ticks of the units finer than a day per day.
_TICKS_PER_DAY: Final[Mapping[str, int]] = MappingProxyType(
    {
        "h": 24,
        "m": 1440,
        "s": 86_400,
        "ms": 86_400 * 10**3,
        "us": 86_400 * 10**6,
        "ns": 86_400 * 10**9,
        "ps": 86_400 * 10**12,
        "fs": 86_400 * 10**15,
        "as": 86_400 * 10**18,
    }
)

# --- validation ----------------------------------------------------------------------


def _check_size(value: object, name: str) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return int(value)


def _check_real(value: object, name: str) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _check_unit_knob(value: object, name: str) -> float:
    number = _check_real(value, name)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return number


def _real_array(values: ArrayLike, name: str) -> FloatArray:
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be an array of real numbers: {error}") from None
    if array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be an array of real numbers, got dtype {array.dtype}")
    out = np.asarray(array, dtype=np.float64)
    if out.ndim > 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {out.shape}")
    if not np.isfinite(out).all():
        raise ValueError(f"{name} must be finite")
    return out


def _int_array(values: ArrayLike, name: str) -> IntArray:
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be an array of integers: {error}") from None
    if array.dtype.kind not in "iu" and not (array.size == 0 and array.dtype.kind == "f"):
        raise TypeError(f"{name} must be an array of integers, got dtype {array.dtype}")
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
    if array.dtype.kind == "u" and array.size and int(np.max(array)) > np.iinfo(np.int64).max:
        raise ValueError(f"{name} must fit in int64")
    return np.asarray(array, dtype=np.int64)


def _vector(values: ArrayLike, name: str) -> FloatArray:
    out = _real_array(values, name)
    if out.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {out.shape}")
    return out


def _same_length(name: str, values: NDArray[Any], other: str, size: int) -> None:
    if values.ndim == 1 and values.size != size:
        raise ValueError(f"{name} has length {values.size} but {other} has length {size}")


def _start(start: ArrayLike, size: int, other: str) -> FloatArray:
    """Validate start times in years: a scalar or a vector of length `size`, finite, >= 0."""
    tau = _real_array(start, "start")
    _same_length("start", tau, other, size)
    if not (tau >= 0.0).all():
        raise ValueError("start must be >= 0 (years since ORIGIN)")
    return tau


def _uniforms(values: ArrayLike, name: str) -> FloatArray:
    out = _vector(values, name)
    if not ((out >= 0.0) & (out < 1.0)).all():
        raise ValueError(f"{name} must be uniforms in [0, 1)")
    return out


def _period(
    start: ArrayLike, exposure: ArrayLike, size: int, other: str
) -> tuple[FloatArray, FloatArray]:
    """Validate a period; return the start (0-d or a vector) and the exposure (a vector).

    Rules of spec §12.8 for ``World.lambda_period``: finite, ``0 <= start``,
    ``0 < exposure <= 1`` and ``start + exposure <= T (1 + 1e-12)``.
    """
    e = _vector(exposure, "exposure")
    _same_length("exposure", e, other, size)
    if not ((e > 0.0) & (e <= 1.0)).all():
        raise ValueError("exposure must be in (0, 1] years")
    tau = _start(start, size, other)
    if not (tau + e <= HORIZON * (1.0 + _PERIOD_RTOL)).all():
        raise ValueError(f"every period must end by the horizon: start + exposure <= {HORIZON}")
    return tau, e


# --- calendar ------------------------------------------------------------------------


def years(days: ArrayLike) -> FloatArray:
    r"""Convert integer day counts to years of 365 days: ``days / 365``, one IEEE division.

    Parameters
    ----------
    days : array-like
        Integer day counts: start days :math:`k_i` give :math:`\tau_i`, days at
        risk :math:`D_i` give the exposure :math:`e_i`.

    Returns
    -------
    numpy.ndarray
        float64 array of the same shape.

    Raises
    ------
    TypeError
        If `days` is not an array of integers.
    ValueError
        If `days` is not one-dimensional.

    Examples
    --------
    >>> from insbench.timeline import years
    >>> years([0, 365, 1825]).tolist()
    [0.0, 1.0, 5.0]
    """
    return np.asarray(_int_array(days, "days") / float(YEAR_DAYS), dtype=np.float64)


def start_days_from_uniforms(uniform: ArrayLike) -> IntArray:
    r"""Map one uniform per policy to its start day :math:`k = \min(K - 1, \lfloor K u \rfloor)`.

    Parameters
    ----------
    uniform : array-like
        One-dimensional uniforms in ``[0, 1)``, the draw of the stream
        ``timeline/start``.

    Returns
    -------
    numpy.ndarray
        int64 start days in ``0 .. 1825``. An IEEE product and floor; the
        minimum never binds (``floor(1826 (1 - 2**-53)) = 1825``).

    Raises
    ------
    TypeError
        If `uniform` is not numeric.
    ValueError
        If `uniform` is not one-dimensional or a value is outside ``[0, 1)``.

    Examples
    --------
    >>> from insbench.timeline import start_days_from_uniforms
    >>> start_days_from_uniforms([0.0, 0.5, 1.0 - 2.0**-53]).tolist()
    [0, 913, 1825]
    """
    u = _uniforms(uniform, "uniform")
    return np.minimum(N_START_DAYS - 1, np.floor(N_START_DAYS * u).astype(np.int64))


def sample_start_days(seed: int, n: int) -> IntArray:
    """Draw the start days of ``n`` policies from the sample stream ``timeline/start``.

    One vectorised ``random(n)`` draw, made for every task at every knob value
    (spec §12.2), mapped by `start_days_from_uniforms`. Prefix-stable in `n`.

    Parameters
    ----------
    seed : int
        Sample seed, in ``[0, 2**128)``.
    n : int
        Number of policies, >= 0.

    Returns
    -------
    numpy.ndarray
        int64 start days in ``0 .. 1825``, of shape ``(n,)``.

    Raises
    ------
    TypeError
        If `seed` or `n` is not an integer.
    ValueError
        If `seed` is out of range or `n` is negative.

    Examples
    --------
    >>> from insbench.timeline import sample_start_days
    >>> k = sample_start_days(0, 1000)
    >>> bool((sample_start_days(0, 10) == k[:10]).all())
    True
    """
    size = _check_size(n, "n")
    return start_days_from_uniforms(sample_stream(seed, "timeline", "start").random(size))


# --- covariate drift -----------------------------------------------------------------


def _drift_time(
    draws: NDArray[Any], start: ArrayLike, covariate_drift: object
) -> tuple[float, Any]:
    """Validate the transport's arguments; return xi and tau (a float or a vector)."""
    xi = _check_unit_knob(covariate_drift, "covariate_drift")
    tau = _start(start, draws.size, "the draws")
    return xi, (float(tau) if tau.ndim == 0 else tau)


def drift_driver_age(beta: ArrayLike, start: ArrayLike, covariate_drift: float) -> IntArray:
    r"""Driver age under covariate drift: :math:`\min(90, 18 + \lfloor 73\, B^{\gamma} \rfloor)`.

    :math:`\gamma = \exp(-0.03\,\xi\tau)`, a monotone transport of the Beta(2.0,
    3.2) draw :math:`B` that ages the portfolio (spec §12.8). Apply it to the
    actual age and to every ghost age (``ghost_driver_age``, the ages inside
    ``ghost_licence_years`` and ``ghost_vehicle_power``), each with the policy's
    own start time.

    Parameters
    ----------
    beta : array-like
        One-dimensional Beta(2.0, 3.2) draws :math:`B \in [0, 1]`, as
        `insbench.portfolio.sample_features` draws them.
    start : array-like
        Start time :math:`\tau_i` in years, finite and >= 0: one per policy or
        a scalar for all of them.
    covariate_drift : float
        :math:`\xi \in [0, 1]`.

    Returns
    -------
    numpy.ndarray
        int64 ages in ``18 .. 90``. At :math:`\tau = 0` or :math:`\xi = 0` the
        exponent is exactly 1 and the result is v0.2's
        :math:`\min(90, 18 + \lfloor 73 B \rfloor)` bit for bit.

    Raises
    ------
    TypeError
        If an argument is not numeric.
    ValueError
        If an array is not one-dimensional, the lengths differ, a value is not
        finite, a draw is outside ``[0, 1]``, a start is negative, or
        :math:`\xi` is outside ``[0, 1]``.

    Examples
    --------
    >>> from insbench.timeline import drift_driver_age
    >>> drift_driver_age([0.3, 0.3], [0.0, 5.0], 1.0).tolist()
    [39, 43]
    """
    b = _vector(beta, "beta")
    if not ((b >= 0.0) & (b <= 1.0)).all():
        raise ValueError("beta must be Beta draws in [0, 1]")
    xi, tau = _drift_time(b, start, covariate_drift)
    exponent = np.exp(-DRIVER_AGE_DRIFT * xi * tau)
    moved = np.power(b, exponent)
    age = np.minimum(_AGE_MAX, _AGE_MIN + np.floor(_AGE_SPAN * moved).astype(np.int64))
    return np.asarray(age, dtype=np.int64)


def drift_vehicle_age(gamma: ArrayLike, start: ArrayLike, covariate_drift: float) -> IntArray:
    r"""Vehicle age under covariate drift: :math:`\min(30, \lfloor G \exp(0.04\,\xi\tau) \rfloor)`.

    A scale transport of the Gamma(1.6, scale 4.5) draw :math:`G` (fleet
    ageing, spec §12.8). Apply it to the actual vehicle age and to
    ``ghost_vehicle_age``, each with the policy's own start time; the fuel then
    uses the drifted vehicle age (`drift_fuel`).

    Parameters
    ----------
    gamma : array-like
        One-dimensional Gamma draws :math:`G \ge 0`.
    start : array-like
        Start time :math:`\tau_i` in years, finite and >= 0: one per policy or
        a scalar.
    covariate_drift : float
        :math:`\xi \in [0, 1]`.

    Returns
    -------
    numpy.ndarray
        int64 vehicle ages in ``0 .. 30``; v0.2's :math:`\min(30, \lfloor G
        \rfloor)` bit for bit at :math:`\tau = 0` or :math:`\xi = 0`.

    Raises
    ------
    TypeError
        If an argument is not numeric.
    ValueError
        If an array is not one-dimensional, the lengths differ, a value is not
        finite, a draw is negative, a start is negative, or :math:`\xi` is
        outside ``[0, 1]``.

    Examples
    --------
    >>> from insbench.timeline import drift_vehicle_age
    >>> drift_vehicle_age([6.5, 6.5], [0.0, 5.0], 1.0).tolist()
    [6, 7]
    """
    g = _vector(gamma, "gamma")
    if not (g >= 0.0).all():
        raise ValueError("gamma must be Gamma draws >= 0")
    xi, tau = _drift_time(g, start, covariate_drift)
    scale = np.exp(VEHICLE_AGE_DRIFT * xi * tau)
    age = np.minimum(_VEHICLE_AGE_MAX, np.floor(g * scale).astype(np.int64))
    return np.asarray(age, dtype=np.int64)


def drift_density(log_density: ArrayLike, start: ArrayLike, covariate_drift: float) -> FloatArray:
    r"""Density under covariate drift: :math:`\exp(m_{\tilde r} + 1.1 Z + 0.04\,\xi\tau)` clipped.

    The log density of spec §4.3 shifted by :math:`0.04\,\xi\tau_i` (spec
    §12.8), then clipped to ``[1, 30000]``; ``area`` follows from the result.
    The region (actual or ghost) and :math:`Z` do not drift.

    Parameters
    ----------
    log_density : array-like
        One-dimensional v0.2 log densities :math:`m_{\tilde r} + 1.1 Z`, as
        `insbench.portfolio.sample_features` computes them before the
        exponential (:math:`\tilde r` the region the density uses).
    start : array-like
        Start time :math:`\tau_i` in years, finite and >= 0: one per policy or
        a scalar.
    covariate_drift : float
        :math:`\xi \in [0, 1]`.

    Returns
    -------
    numpy.ndarray
        float64 densities in ``[1, 30000]``; v0.2's
        ``clip(exp(log_density), 1, 30000)`` bit for bit at :math:`\tau = 0` or
        :math:`\xi = 0` (the shift is then exactly 0).

    Raises
    ------
    TypeError
        If an argument is not numeric.
    ValueError
        If an array is not one-dimensional, the lengths differ, a value is not
        finite, a start is negative, or :math:`\xi` is outside ``[0, 1]``.

    Examples
    --------
    >>> import math
    >>> from insbench.timeline import drift_density
    >>> drift_density([math.log(250.0)] * 2, [0.0, 5.0], 1.0).round(1).tolist()
    [250.0, 305.4]
    """
    base = _vector(log_density, "log_density")
    xi, tau = _drift_time(base, start, covariate_drift)
    shifted = base + DENSITY_DRIFT * xi * tau
    return np.asarray(np.clip(np.exp(shifted), _DENSITY_MIN, _DENSITY_MAX), dtype=np.float64)


def drift_fuel_cdf(vehicle_age: ArrayLike, start: ArrayLike, covariate_drift: float) -> FloatArray:
    r"""Cumulative fuel probabilities (petrol, diesel, hybrid) of each policy under covariate drift.

    Logits relative to petrol (spec §12.8), each evaluated left to right as
    written, with :math:`V` the vehicle age used (actual or ghost, drifted):

    .. math::

        \text{diesel} = 0.1 + 0.04\,(V - 7) - 0.30\,\xi\tau,
        \qquad
        \text{hybrid} = -2.0 - 0.30\,(V - 3) + 0.50\,\xi\tau\, e^{-V/5};

    one row per policy, the cumulative sums of the weights :math:`e^{\text{logit}}`
    divided by their total (``_row_cdf`` of `insbench.portfolio`).

    Parameters
    ----------
    vehicle_age : array-like
        One-dimensional integer vehicle ages used by the fuel, ``0 .. 30``.
    start : array-like
        Start time :math:`\tau_i` in years, finite and >= 0: one per policy or
        a scalar.
    covariate_drift : float
        :math:`\xi \in [0, 1]`.

    Returns
    -------
    numpy.ndarray
        float64 array of shape ``(n, 3)``; the last column is 1. At
        :math:`\tau = 0` or :math:`\xi = 0` row ``i`` equals row ``V_i`` of
        v0.2's fuel table bit for bit.

    Raises
    ------
    TypeError
        If an argument is not numeric (`vehicle_age` not integer).
    ValueError
        If an array is not one-dimensional, the lengths differ, a vehicle age
        is outside ``0 .. 30``, a start is negative or not finite, or
        :math:`\xi` is outside ``[0, 1]``.

    Examples
    --------
    >>> from insbench.timeline import drift_fuel_cdf
    >>> drift_fuel_cdf([0, 0], [0.0, 5.0], 1.0).round(3)
    array([[0.461, 0.846, 1.   ],
           [0.191, 0.226, 1.   ]])
    """
    age = _int_array(vehicle_age, "vehicle_age")
    if age.size and not (int(np.min(age)) >= 0 and int(np.max(age)) <= _VEHICLE_AGE_MAX):
        raise ValueError(f"vehicle_age must be in 0 .. {_VEHICLE_AGE_MAX}")
    xi, tau = _drift_time(age, start, covariate_drift)
    v = age.astype(np.float64)
    logits = np.zeros((age.size, 3), dtype=np.float64)
    intercept, slope, centre = _FUEL_DIESEL
    logits[:, 1] = intercept + slope * (v - centre) - DIESEL_DRIFT * xi * tau
    intercept, slope, centre = _FUEL_HYBRID
    logits[:, 2] = (
        intercept + slope * (v - centre) + HYBRID_DRIFT * xi * tau * np.exp(-v / HYBRID_DRIFT_SCALE)
    )
    cumulative = np.cumsum(np.exp(logits), axis=1)
    return np.asarray(cumulative / cumulative[:, -1:], dtype=np.float64)


def drift_fuel(
    uniform: ArrayLike, vehicle_age: ArrayLike, start: ArrayLike, covariate_drift: float
) -> IntArray:
    r"""Fuel codes under covariate drift, by inverse CDF with one uniform per policy.

    The code of policy ``i`` is the number of the first two cumulative
    probabilities of its row of `drift_fuel_cdf` that are :math:`\le u_i`, the
    comparison rule of `insbench.portfolio` (``_inverse_cdf_rows``).

    Parameters
    ----------
    uniform : array-like
        The one-dimensional draw of the stream ``features/fuel``, in ``[0, 1)``.
    vehicle_age : array-like
        Integer vehicle ages used by the fuel (actual or ghost, drifted), same
        length.
    start : array-like
        Start time :math:`\tau_i` in years: one per policy or a scalar.
    covariate_drift : float
        :math:`\xi \in [0, 1]`.

    Returns
    -------
    numpy.ndarray
        int64 codes: 0 petrol, 1 diesel, 2 hybrid. v0.2's codes bit for bit at
        :math:`\tau = 0` or :math:`\xi = 0`.

    Raises
    ------
    TypeError
        If an argument is not numeric.
    ValueError
        If the arguments are invalid (see `drift_fuel_cdf`), or a uniform is
        outside ``[0, 1)`` or the lengths differ.

    Examples
    --------
    >>> from insbench.timeline import drift_fuel
    >>> drift_fuel([0.8, 0.8], [0, 0], [0.0, 5.0], 1.0).tolist()
    [1, 2]
    """
    u = _uniforms(uniform, "uniform")
    cdf = drift_fuel_cdf(vehicle_age, start, covariate_drift)
    if cdf.shape[0] != u.size:
        raise ValueError(f"vehicle_age has length {cdf.shape[0]} but uniform has length {u.size}")
    codes = np.zeros(u.shape, dtype=np.int64)
    for level in range(cdf.shape[1] - 1):  # a loop over levels, not over policies
        codes += u >= cdf[:, level]
    return codes


# --- concept drift: the log-rate and the period truth ---------------------------------


def phi(z: ArrayLike) -> FloatArray:
    r"""Return :math:`\phi(z) = \operatorname{expm1}(z) / z`, with :math:`\phi(0) = 1`.

    :math:`\phi(z)` is the mean of :math:`e^{zq}` over :math:`q \in [0, 1)`.
    The relative error is a few ulps for every :math:`z`, subnormal :math:`z`
    included (``expm1`` returns a tiny :math:`z` itself, so the quotient is
    1); no series is needed. :math:`\phi(z)` is ``inf`` once ``expm1``
    overflows (:math:`z > 709.78`), far beyond the values of the truth.

    Parameters
    ----------
    z : array-like
        Finite real numbers, any shape.

    Returns
    -------
    numpy.ndarray
        float64 array of the shape of `z` (0-d for a scalar), positive.

    Raises
    ------
    TypeError
        If `z` is not numeric.
    ValueError
        If a value is not finite.

    Examples
    --------
    >>> from insbench.timeline import phi
    >>> phi([0.0, 1e-300, 1.0, -1.0]).round(6).tolist()
    [1.0, 1.0, 1.718282, 0.632121]
    """
    try:
        array = np.asarray(z)
    except (TypeError, ValueError) as error:
        raise TypeError(f"z must be an array of real numbers: {error}") from None
    if array.dtype.kind not in "iuf":
        raise TypeError(f"z must be an array of real numbers, got dtype {array.dtype}")
    x = np.asarray(array, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("z must be finite")
    out = np.ones(x.shape, dtype=np.float64)
    nonzero = x != 0.0
    with np.errstate(over="ignore"):
        out[nonzero] = np.expm1(x[nonzero]) / x[nonzero]
    return out


def log_rate_coefficients(
    beta0: float,
    beta1: float,
    c0: ArrayLike,
    c1: ArrayLike,
    concept_drift: float,
    *,
    kappa: float = LEVEL_TREND,
) -> tuple[FloatArray, FloatArray]:
    r"""Intercept and slope of :math:`\log\lambda(x_i, \tau) = a_i + b_i\tau` (spec §12.8).

    .. math::

        a_i = \beta_0 + c_{0,i},
        \qquad
        b_i = \kappa\zeta + \frac{(\beta_1 - \beta_0) + (c_{1,i} - c_{0,i})}{T},

    each evaluated in the order written. At :math:`\tau = 0` this is the
    world's rate (:math:`\exp(a_i)` floored is v0.2's λ), at :math:`\tau = T`
    it is :math:`\beta_1 + c_{1,i} + \kappa\zeta T`.

    Parameters
    ----------
    beta0, beta1 : float
        Intercepts :math:`\beta_0` of the base world and :math:`\beta_1` of the
        drift world.
    c0, c1 : array-like
        The scaled predictors :math:`\operatorname{clip}(s\tilde\eta_0, \pm 300)`
        and :math:`\operatorname{clip}(s\tilde\eta_\text{end}, \pm 300)` of each
        policy, one-dimensional, same length.
    concept_drift : float
        :math:`\zeta \in [0, 1]`.
    kappa : float, default `LEVEL_TREND`
        Level trend :math:`\kappa` per year, :math:`|\kappa| \le 1` (the bound
        that keeps the period truth finite without a second clip).

    Returns
    -------
    a, b : numpy.ndarray
        float64 arrays of the length of `c0`.

    Raises
    ------
    TypeError
        If an argument is not numeric.
    ValueError
        If a value is not finite, the arrays differ in shape, :math:`\zeta` is
        outside ``[0, 1]`` or :math:`|\kappa| > 1`.

    Examples
    --------
    >>> from insbench.timeline import log_rate_coefficients
    >>> a, b = log_rate_coefficients(-2.0, -1.7, [0.0, 0.6], [0.0, 0.0], 1.0, kappa=0.0)
    >>> a.tolist(), b.round(4).tolist()
    ([-2.0, -1.4], [0.05, -0.05])
    """
    b0 = _check_real(beta0, "beta0")
    b1 = _check_real(beta1, "beta1")
    zeta = _check_unit_knob(concept_drift, "concept_drift")
    trend = _check_real(kappa, "kappa")
    if not abs(trend) <= 1.0:
        raise ValueError(f"kappa must satisfy |kappa| <= 1, got {kappa!r}")
    start_part = _vector(c0, "c0")
    end_part = _vector(c1, "c1")
    _same_length("c1", end_part, "c0", start_part.size)
    a = b0 + start_part
    b = trend * zeta + ((b1 - b0) + (end_part - start_part)) / HORIZON
    return np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)


def period_log_rate(
    intercept: ArrayLike, slope: ArrayLike, start: ArrayLike, exposure: ArrayLike
) -> FloatArray:
    r"""Log of the period-average rate: :math:`L_i = (a_i + b_i\tau_i) + \log\phi(b_i e_i)`.

    Parameters
    ----------
    intercept, slope : array-like
        :math:`a_i` and :math:`b_i` (`log_rate_coefficients`), one-dimensional,
        same length, finite.
    start : array-like
        :math:`\tau_i` in years, >= 0: one per policy, or a scalar (the
        frozen-time oracle passes the mean start time :math:`\bar\tau`).
    exposure : array-like
        :math:`e_i` in years, in ``(0, 1]``, one per policy.

    Returns
    -------
    numpy.ndarray
        float64 array; may be ``inf`` if :math:`b_i e_i > 709.78` (unreachable
        for a world's coefficients).

    Raises
    ------
    TypeError
        If an argument is not numeric.
    ValueError
        If a value is not finite, the lengths differ, or the period is invalid:
        ``start < 0``, ``exposure`` outside ``(0, 1]`` or ``start + exposure >
        T (1 + 1e-12)``.

    Examples
    --------
    >>> from insbench.timeline import period_log_rate
    >>> period_log_rate([-2.0], [0.0], [1.0], [0.5]).tolist()
    [-2.0]
    """
    a = _vector(intercept, "intercept")
    b = _vector(slope, "slope")
    _same_length("slope", b, "intercept", a.size)
    tau, e = _period(start, exposure, a.size, "intercept")
    with np.errstate(over="ignore"):
        return np.asarray((a + b * tau) + np.log(phi(b * e)), dtype=np.float64)


def period_rate(
    intercept: ArrayLike, slope: ArrayLike, start: ArrayLike, exposure: ArrayLike
) -> FloatArray:
    r"""Period-average rate :math:`\lambda_{\text{true},i} = \exp(a_i + b_i\tau_i)\,\phi(b_i e_i)`.

    The mean of :math:`\lambda(x_i, \tau) = \exp(a_i + b_i\tau)` over the
    period :math:`[\tau_i, \tau_i + e_i)` (spec §12.8, D-086), the expected
    annual frequency given the features, the start date and the exposure.
    Computed as :math:`\max(\exp L_i, \text{smallest normal float})` with
    :math:`L_i` of `period_log_rate`, the floor of spec §5.5. There is no
    second clip: for a world's coefficients :math:`L_i` lies between the
    endpoint log-rates, both below :math:`\log 2 + 600 + 6|\kappa|`, so the
    exponential is finite.

    Parameters
    ----------
    intercept, slope : array-like
        :math:`a_i` and :math:`b_i`, one-dimensional, same length, finite.
    start : array-like
        :math:`\tau_i` in years: one per policy or a scalar.
    exposure : array-like
        :math:`e_i` in years, in ``(0, 1]``.

    Returns
    -------
    numpy.ndarray
        float64 rates, finite and positive.

    Raises
    ------
    TypeError
        If an argument is not numeric.
    ValueError
        If the arguments are invalid (`period_log_rate`), or a rate overflows
        (coefficients far outside those of a world).

    Examples
    --------
    >>> import math
    >>> from insbench.timeline import period_rate
    >>> lam = period_rate([math.log(0.1)], [-0.2], [2.0], [1.0])
    >>> bool(abs(lam[0] - 0.1 * (math.exp(-0.4) - math.exp(-0.6)) / 0.2) < 1e-15)
    True
    """
    log_rate = period_log_rate(intercept, slope, start, exposure)
    if not (log_rate < _LOG_MAX).all():
        raise ValueError(
            "the period rate overflows: the log-rate coefficients are far outside those of a world"
        )
    return np.asarray(np.maximum(np.exp(log_rate), _TINY), dtype=np.float64)


# --- claim times ---------------------------------------------------------------------


def claim_fractions(uniform: ArrayLike, z: ArrayLike) -> FloatArray:
    r"""Position :math:`q_m \in [0, 1)` of each claim within its period, by exact inverse CDF.

    Given the count, the claim times of a policy are i.i.d. with density
    :math:`\propto e^{b_i\tau}` on its period; in units of the period, the
    density :math:`\propto e^{z q}` on :math:`[0, 1)` with :math:`z_i = b_i
    e_i`. The inverse CDF (spec §12.8) is

    .. math::

        q_m = \frac{\operatorname{log1p}\big(v_m \operatorname{expm1}(z_i)\big)}{z_i},
        \qquad q_m = v_m \text{ if } |z_i| < 2^{-1022},

    the second case for zero or subnormal :math:`z_i`, where the product loses
    its precision. For :math:`2^{-1022} \le |z_i|` the product may still be
    subnormal, but its absolute error :math:`2^{-1075}` divided by
    :math:`|z_i|` is at most :math:`2^{-53}` in :math:`q`, harmless.
    :math:`q_m \ge 0`; rounding can give :math:`q_m` slightly above 1 only as
    :math:`v_m \to 1` (the day offset is capped, `claim_day_offsets`).

    Parameters
    ----------
    uniform : array-like
        :math:`v_m`, one uniform in ``[0, 1)`` per claim (the stream
        ``claim_times``).
    z : array-like
        :math:`z_i = b_i e_i` of each claim's policy, one per claim (index the
        policies' values by the claims' policy positions), finite.

    Returns
    -------
    numpy.ndarray
        float64 :math:`q_m`. With every :math:`z = 0` it is `uniform` itself.

    Raises
    ------
    TypeError
        If an argument is not numeric.
    ValueError
        If the arrays are not one-dimensional of equal length, a value is not
        finite, a uniform is outside ``[0, 1)``, or :math:`|z| > 700` (beyond
        the truth's range, where ``expm1`` would overflow).

    Examples
    --------
    >>> from insbench.timeline import claim_fractions
    >>> claim_fractions([0.5, 0.5, 0.5], [0.0, 2.0, -2.0]).round(4).tolist()
    [0.5, 0.7169, 0.2831]
    """
    v = _uniforms(uniform, "uniform")
    slope = _vector(z, "z")
    _same_length("z", slope, "uniform", v.size)
    if not (np.abs(slope) <= 700.0).all():
        raise ValueError("z = b * e must be in [-700, 700]")
    out = v.copy()
    moving = np.abs(slope) >= _SMALLEST_NORMAL
    zm = slope[moving]
    out[moving] = np.log1p(v[moving] * np.expm1(zm)) / zm
    return out


def claim_day_offsets(fraction: ArrayLike, days: ArrayLike) -> IntArray:
    r"""Day offset of each claim: :math:`o_m = \min(D_i - 1, \lfloor D_i q_m \rfloor)`.

    In exact arithmetic :math:`o_m = \lfloor 365\, t_m \rfloor - k_i`, the day
    that contains the claim time; ``claim_date`` is ``start_date + o_m`` days.
    With :math:`q = v` (no concept drift) it is an IEEE product and floor.

    Parameters
    ----------
    fraction : array-like
        :math:`q_m \ge 0` (`claim_fractions`), one per claim.
    days : array-like
        Days at risk :math:`D_i \ge 1` of each claim's policy, integers, one
        per claim.

    Returns
    -------
    numpy.ndarray
        int64 offsets with :math:`0 \le o_m \le D_i - 1`.

    Raises
    ------
    TypeError
        If `fraction` is not numeric or `days` is not integer.
    ValueError
        If the arrays are not one-dimensional of equal length, a fraction is
        negative or not finite, or a day count is below 1.

    Examples
    --------
    >>> from insbench.timeline import claim_day_offsets
    >>> q = [0.0, 0.5, 1.0 - 2.0**-53, 1.0000000000000002]
    >>> claim_day_offsets(q, [365, 10, 365, 365]).tolist()
    [0, 5, 364, 364]
    """
    q = _vector(fraction, "fraction")
    d = _int_array(days, "days")
    _same_length("days", d, "fraction", q.size)
    if not (q >= 0.0).all():
        raise ValueError("fraction must be >= 0")
    if d.size and int(np.min(d)) < 1:
        raise ValueError("days must be >= 1")
    return np.minimum(d - 1, np.floor(d * q).astype(np.int64))


def claim_times(start_day: ArrayLike, days: ArrayLike, fraction: ArrayLike) -> FloatArray:
    r"""Claim time :math:`t_m = (k_i + D_i q_m) / 365` in years since `ORIGIN`.

    Used only by inflation (`inflate_amounts`); not stored.

    Parameters
    ----------
    start_day : array-like
        Start day :math:`k_i` of each claim's policy, integers, one per claim.
    days : array-like
        Days at risk :math:`D_i` of each claim's policy, integers, one per claim.
    fraction : array-like
        :math:`q_m` (`claim_fractions`), one per claim.

    Returns
    -------
    numpy.ndarray
        float64 claim times.

    Raises
    ------
    TypeError
        If an argument is not numeric (`start_day`, `days` not integer).
    ValueError
        If the arrays are not one-dimensional of equal length or a fraction is
        not finite.

    Examples
    --------
    >>> from insbench.timeline import claim_times
    >>> claim_times([0, 365], [365, 73], [0.5, 0.5]).tolist()
    [0.5, 1.1]
    """
    k = _int_array(start_day, "start_day")
    d = _int_array(days, "days")
    q = _vector(fraction, "fraction")
    _same_length("days", d, "start_day", k.size)
    _same_length("fraction", q, "start_day", k.size)
    return np.asarray((k + d * q) / float(YEAR_DAYS), dtype=np.float64)


def sample_claim_timing(
    seed: int,
    claim_policy: ArrayLike,
    start_day: ArrayLike,
    days: ArrayLike,
    slope: ArrayLike | None = None,
) -> tuple[IntArray, FloatArray]:
    r"""Draw the claim day offsets and claim times of a portfolio (spec §12.8).

    One vectorised ``random(M)`` draw of length :math:`M` (the number of
    claims) from the sample stream ``claim_times``, made for every task (also
    without drift), in claim order: the claims of policy :math:`i` follow those
    of the policies before it (`insbench.claims.sample_claim_amounts`). Claim
    :math:`m` of policy :math:`i` gets :math:`q_m` (`claim_fractions` with
    :math:`z_i = b_i e_i`, :math:`e_i = D_i/365`), the offset
    :math:`o_m` (`claim_day_offsets`) and the time :math:`t_m`
    (`claim_times`). Prefix-stable like the amounts.

    Parameters
    ----------
    seed : int
        Sample seed, in ``[0, 2**128)``; only the stream ``claim_times`` is
        used.
    claim_policy : array-like
        Position ``0 .. n - 1`` of each claim's policy, non-decreasing
        (``numpy.repeat(numpy.arange(n), claim_count)``).
    start_day : array-like
        Start days :math:`k_i` of the ``n`` policies, integers.
    days : array-like
        Days at risk :math:`D_i` of the policies, integers in ``1 .. 365``.
    slope : array-like or None, default None
        :math:`b_i` of the policies (`log_rate_coefficients`); ``None`` without
        concept drift (:math:`z = 0`, so :math:`q = v`).

    Returns
    -------
    offset : numpy.ndarray
        int64 day offsets :math:`o_m \in \{0, \dots, D_i - 1\}`.
    time : numpy.ndarray
        float64 claim times :math:`t_m` in years.

    Raises
    ------
    TypeError
        If `seed` is not an integer or an array is not numeric.
    ValueError
        If `seed` is out of range, the arrays are inconsistent (lengths, a
        position outside ``0 .. n - 1`` or decreasing), a day count is outside
        ``1 .. 365``, or a slope is not finite.

    Examples
    --------
    >>> from insbench.timeline import sample_claim_timing
    >>> offset, time = sample_claim_timing(0, [0, 0, 1], [10, 400], [365, 30])
    >>> bool(offset[2] <= 29)
    True
    """
    k = _int_array(start_day, "start_day")
    d = _int_array(days, "days")
    _same_length("days", d, "start_day", k.size)
    if d.size and not (int(np.min(d)) >= 1 and int(np.max(d)) <= YEAR_DAYS):
        raise ValueError(f"days must be in 1 .. {YEAR_DAYS}")
    policy = _int_array(claim_policy, "claim_policy")
    if policy.size and (
        int(np.min(policy)) < 0
        or int(np.max(policy)) >= k.size
        or bool((np.diff(policy) < 0).any())
    ):
        raise ValueError(
            f"claim_policy must be non-decreasing positions in 0 .. {k.size - 1} (claim order)"
        )
    if slope is None:
        z = np.zeros(k.size, dtype=np.float64)
    else:
        b = _vector(slope, "slope")
        _same_length("slope", b, "start_day", k.size)
        z = b * years(d)
    v = sample_stream(seed, "claim_times").random(policy.size)
    q = claim_fractions(v, z[policy])
    claim_days = d[policy]
    return claim_day_offsets(q, claim_days), claim_times(k[policy], claim_days, q)


# --- inflation -----------------------------------------------------------------------


def _log_inflation(inflation: object) -> float:
    return math.log1p(_check_unit_knob(inflation, "inflation"))


def price_index(time: ArrayLike, inflation: float) -> FloatArray:
    r"""Price index :math:`I(t) = e^{\iota t} = (1 + r)^t`, :math:`\iota = \operatorname{log1p}(r)`.

    The price level is 1 at `ORIGIN`: ``target_sev`` is in money of
    2021-01-01.

    Parameters
    ----------
    time : array-like
        Times :math:`t` in years since `ORIGIN`, finite.
    inflation : float
        Annual claims inflation :math:`r \in [0, 1]`.

    Returns
    -------
    numpy.ndarray
        float64 array of the shape of `time`; exactly 1 at :math:`r = 0`.

    Raises
    ------
    TypeError
        If an argument is not numeric.
    ValueError
        If a time is not finite or :math:`r` is outside ``[0, 1]``.

    Examples
    --------
    >>> from insbench.timeline import price_index
    >>> price_index([0.0, 1.0, 2.0], 0.1).round(12).tolist()
    [1.0, 1.1, 1.21]
    """
    iota = _log_inflation(inflation)
    t = _real_array(time, "time")
    return np.asarray(np.exp(iota * t), dtype=np.float64)


def inflate_amounts(amount: ArrayLike, time: ArrayLike, inflation: float) -> FloatArray:
    r"""Multiply each claim amount by the price index at its claim time (spec §12.8).

    :math:`\texttt{amount}_m \cdot \exp(\iota\, t_m)`, one multiplication after
    the product of spec §10.4; only when :math:`r > 0`.

    Parameters
    ----------
    amount : array-like
        Amounts of spec §10.4, one per claim, finite and > 0.
    time : array-like
        Claim times :math:`t_m` in years (`claim_times`), one per claim.
    inflation : float
        :math:`r \in [0, 1]`.

    Returns
    -------
    numpy.ndarray
        float64 amounts. At :math:`r = 0` the input itself (as a float64
        array, no multiplication), so the amounts stay bit-identical to v0.2.

    Raises
    ------
    TypeError
        If an argument is not numeric.
    ValueError
        If the arrays are not one-dimensional of equal length, :math:`r` is
        outside ``[0, 1]``, a time is not finite, or an amount (before or
        after the multiplication) is not finite and positive.

    Examples
    --------
    >>> from insbench.timeline import inflate_amounts
    >>> inflate_amounts([100.0, 100.0], [0.0, 1.0], 0.1).round(9).tolist()
    [100.0, 110.0]
    """
    iota = _log_inflation(inflation)
    base = _vector(amount, "amount")
    t = _vector(time, "time")
    _same_length("time", t, "amount", base.size)
    if not (base > 0.0).all():
        raise ValueError("amount must be strictly positive")
    if iota == 0.0:
        return base
    with np.errstate(over="ignore"):
        out = base * np.exp(iota * t)
    valid = np.isfinite(out) & (out > 0.0)
    if not valid.all():
        bad = np.flatnonzero(~valid)
        raise ValueError(
            f"{bad.size} of {out.size} inflated claim amounts are not finite and strictly "
            f"positive (first: claim {int(bad[0])}, amount {float(out[bad[0]])!r})"
        )
    return np.asarray(out, dtype=np.float64)


def inflation_factor(
    start: ArrayLike, exposure: ArrayLike, inflation: float, slope: ArrayLike | None = None
) -> FloatArray:
    r"""Factor :math:`F_i` of ``mu_true``: the mean price index over the claim-time density.

    .. math::

        F_i = \exp(\iota\tau_i)\cdot\frac{\phi\big((b_i + \iota) e_i\big)}{\phi(b_i e_i)},

    evaluated left to right; :math:`F_i = \exp(\iota\tau_i)\,\phi(\iota e_i)`
    without concept drift (:math:`b = 0`). :math:`1 \le F_i \le (1 + r)^6`.
    ``mu_true`` is multiplied by it only when :math:`r > 0` (`period_severity`).

    Parameters
    ----------
    start : array-like
        :math:`\tau_i` in years: one per policy or a scalar (the frozen-time
        oracle's :math:`\bar\tau`).
    exposure : array-like
        :math:`e_i` in years, in ``(0, 1]``, one per policy.
    inflation : float
        :math:`r \in [0, 1]`.
    slope : array-like or None, default None
        :math:`b_i` (`log_rate_coefficients`); ``None`` means 0.

    Returns
    -------
    numpy.ndarray
        float64 factors, one per policy; all 1 at :math:`r = 0`.

    Raises
    ------
    TypeError
        If an argument is not numeric.
    ValueError
        If :math:`r` is outside ``[0, 1]``, the period is invalid (see
        `period_log_rate`) or the lengths differ.

    Examples
    --------
    >>> from insbench.timeline import inflation_factor
    >>> inflation_factor([0.0, 2.0], [1.0, 1.0], 0.1).round(6).tolist()
    [1.049206, 1.269539]
    """
    iota = _log_inflation(inflation)
    e = _vector(exposure, "exposure")
    tau, e = _period(start, e, e.size, "exposure")
    if slope is None:
        b = np.zeros(e.size, dtype=np.float64)
    else:
        b = _vector(slope, "slope")
        _same_length("slope", b, "exposure", e.size)
    with np.errstate(over="ignore"):
        factor = np.exp(iota * tau) * phi((b + iota) * e) / phi(b * e)
    if not np.isfinite(factor).all():
        raise ValueError("the inflation factor overflows: the slopes are far outside a world's")
    return np.asarray(factor, dtype=np.float64)


def period_severity(
    mu: ArrayLike,
    start: ArrayLike,
    exposure: ArrayLike,
    inflation: float,
    slope: ArrayLike | None = None,
) -> FloatArray:
    r"""``mu_true`` over the period: :math:`\big(\mu^0_i(1 + \rho\varphi)\big)\cdot F_i` (§12.8).

    Parameters
    ----------
    mu : array-like
        The v0.2 ``mu_true`` :math:`\mu^0_i (1 + \rho\varphi)` of each policy,
        finite and > 0.
    start, exposure, slope
        As in `inflation_factor`.
    inflation : float
        :math:`r \in [0, 1]`.

    Returns
    -------
    numpy.ndarray
        float64 claim-weighted mean severity over the period. At :math:`r = 0`
        it is `mu` itself (no factor is applied), bit for bit.

    Raises
    ------
    TypeError
        If an argument is not numeric.
    ValueError
        If `mu` is not finite and positive or the other arguments are invalid
        (`inflation_factor`).

    Examples
    --------
    >>> from insbench.timeline import period_severity
    >>> period_severity([1000.0], [0.0], [1.0], 0.0).tolist()
    [1000.0]
    >>> period_severity([1000.0], [0.0], [1.0], 0.1).round(3).tolist()
    [1049.206]
    """
    base = _vector(mu, "mu")
    if not (base > 0.0).all():
        raise ValueError("mu must be strictly positive")
    factor = inflation_factor(start, exposure, inflation, slope)
    _same_length("exposure", factor, "mu", base.size)
    if _log_inflation(inflation) == 0.0:
        return base
    return np.asarray(base * factor, dtype=np.float64)


def frozen_time_truth(
    intercept: ArrayLike,
    slope: ArrayLike,
    exposure: ArrayLike,
    mean_start: float,
    mu: ArrayLike,
    inflation: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    r"""Truth of the frozen-time oracle of spec §12.12: each policy at the mean start time.

    What a perfect time-unaware model predicts for a test policy: its own
    features and exposure, with its start time replaced by the mean start
    time :math:`\bar\tau` of the training part. Frequency
    :math:`\exp(a_i + b_i\bar\tau)\,\phi(b_i e_i)` (`period_rate`), severity
    the ``mu_true`` of spec §12.8 at :math:`\bar\tau` (`period_severity`), pure
    premium their product.

    Parameters
    ----------
    intercept, slope : array-like
        :math:`a_i` and :math:`b_i` of the policies (`log_rate_coefficients`;
        :math:`b = 0` without concept drift).
    exposure : array-like
        :math:`e_i` in years, in ``(0, 1]``.
    mean_start : float
        :math:`\bar\tau` in years, >= 0, with :math:`\bar\tau + e_i \le T`.
    mu : array-like
        The v0.2 ``mu_true`` of the policies, finite and > 0.
    inflation : float
        :math:`r \in [0, 1]`.

    Returns
    -------
    lambda_frozen, mu_frozen, pp_frozen : numpy.ndarray
        float64 arrays, one value per policy.

    Raises
    ------
    TypeError
        If an argument is not numeric.
    ValueError
        If an argument is invalid (see `period_rate` and `period_severity`).

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.timeline import frozen_time_truth
    >>> lam, mu, pp = frozen_time_truth([-2.0], [0.0], [1.0], 2.5, [1000.0], 0.0)
    >>> bool(lam[0] == np.exp(-2.0)), mu.tolist(), bool(pp[0] == lam[0] * 1000.0)
    (True, [1000.0], True)
    """
    tau = _check_real(mean_start, "mean_start")
    b = _vector(slope, "slope")
    lam = period_rate(intercept, b, tau, exposure)
    severity = period_severity(mu, tau, exposure, inflation, b)
    return lam, severity, np.asarray(lam * severity, dtype=np.float64)


# --- the out-of-time split (spec §12.9, D-106) ---------------------------------------


def n_test_policies(test_size: object, n_policies: int) -> int:
    """Return the number of test policies, ``floor(test_size * n + 1/2)``, validating `test_size`.

    The rule of the random split (``insbench.task``): `test_size` is a real
    number strictly between 0 and 1, and both parts must be non-empty.

    Parameters
    ----------
    test_size : float
        Share of the policies in the test part.
    n_policies : int
        Number of policies, >= 0.

    Returns
    -------
    int
        The number of test policies, in ``1 .. n_policies - 1``.

    Raises
    ------
    TypeError
        If `test_size` is not a real number or `n_policies` not an integer.
    ValueError
        If `test_size` is not in ``(0, 1)`` or a part would be empty.

    Examples
    --------
    >>> from insbench.timeline import n_test_policies
    >>> n_test_policies(0.2, 1000), n_test_policies(0.25, 10)
    (200, 3)
    """
    n = _check_size(n_policies, "n_policies")
    if isinstance(test_size, bool | np.bool_) or not isinstance(
        test_size, int | float | np.integer | np.floating
    ):
        raise TypeError(
            f"test_size must be a real number in (0, 1), got {type(test_size).__name__}"
        )
    share = float(test_size)
    if not (math.isfinite(share) and 0.0 < share < 1.0):
        raise ValueError(f"test_size must be a share of the policies in (0, 1), got {test_size!r}")
    n_test = math.floor(share * n + 0.5)
    if not 1 <= n_test <= n - 1:
        empty = "test" if n_test < 1 else "train"
        raise ValueError(
            f"test_size={test_size!r} leaves the {empty} part empty for a task of "
            f"{n:,} policies; both parts need at least one policy"
        )
    return n_test


def out_of_time_split(
    start_day: ArrayLike, policy_id: ArrayLike, test_size: float
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Return the positions of the training and test parts of the out-of-time split.

    The policies are ordered by start day descending, then ``policy_id``
    ascending (``numpy.lexsort((policy_id, -start_day))``); the test part is
    the first ``n_test`` (`n_test_policies`), the training part the rest. So every
    training policy starts on or before every test policy, and ties on the
    boundary day go to the smaller ``policy_id``. No stream is used.

    Parameters
    ----------
    start_day : array-like
        Start days :math:`k_i` of the ``n`` policies, integers.
    policy_id : array-like
        Their ids, integers, unique.
    test_size : float
        Share of the policies in the test part, strictly between 0 and 1.

    Returns
    -------
    train, test : numpy.ndarray
        Positions (``intp``) in increasing order, like the random split. They
        hold every position exactly once.

    Raises
    ------
    TypeError
        If an array is not an array of integers or `test_size` is not a real
        number.
    ValueError
        If the arrays are not one-dimensional of equal length, `policy_id` has
        duplicates, `test_size` is not in ``(0, 1)`` or a part would be empty.

    Examples
    --------
    >>> from insbench.timeline import out_of_time_split
    >>> train, test = out_of_time_split([5, 9, 9, 1, 7], [0, 1, 2, 3, 4], 0.4)
    >>> train.tolist(), test.tolist()
    ([0, 3, 4], [1, 2])
    >>> out_of_time_split([5, 9, 9, 1, 7], [0, 1, 2, 3, 4], 0.2)[1].tolist()
    [1]
    """
    k = _int_array(start_day, "start_day")
    ids = _int_array(policy_id, "policy_id")
    _same_length("policy_id", ids, "start_day", k.size)
    if np.unique(ids).size != ids.size:
        raise ValueError("policy_id must be unique")
    n_test = n_test_policies(test_size, k.size)
    order = np.lexsort((ids, -k))
    in_test = np.zeros(k.size, dtype=np.bool_)
    in_test[order[:n_test]] = True
    return np.flatnonzero(~in_test), np.flatnonzero(in_test)


# --- dates (spec §12.9) --------------------------------------------------------------


def dates_from_days(days: ArrayLike) -> DayArray:
    """Convert day offsets from `ORIGIN` to dates: ``ORIGIN + days`` as ``timedelta64[D]``.

    Parameters
    ----------
    days : array-like
        Integer day offsets (start days, or start days plus claim offsets).

    Returns
    -------
    numpy.ndarray
        ``datetime64[D]`` array of the same shape.

    Raises
    ------
    TypeError
        If `days` is not an array of integers.
    ValueError
        If `days` is not one-dimensional or a date is not representable in
        ``datetime64[s]``.

    Examples
    --------
    >>> from insbench.timeline import dates_from_days
    >>> dates_from_days([0, 1825]).tolist()
    [datetime.date(2021, 1, 1), datetime.date(2025, 12, 31)]
    """
    k = _int_array(days, "days")
    origin = int(ORIGIN.astype(np.int64))
    if k.size and not (
        int(np.min(k)) >= -_MAX_FRAME_DAYS - origin and int(np.max(k)) <= _MAX_FRAME_DAYS - origin
    ):
        raise ValueError("days give dates that datetime64[s] cannot represent")
    return np.asarray(ORIGIN + k.astype("timedelta64[D]"), dtype="datetime64[D]")


def as_day_dates(values: object, name: str = "dates") -> DayArray:
    """Validate dates and return them exactly as ``datetime64[D]`` (the rules of spec §12.9).

    Accepted: a one-dimensional array of a ``datetime64`` dtype of any unit (a
    numpy array, a pandas ``Series`` or ``Index`` of a time-zone-naive
    ``datetime64[unit]`` dtype; a list or tuple goes through
    ``numpy.asarray``). Every value must be a whole day (units finer than a
    day: a multiple of one day; ``W``, ``M`` and ``Y`` convert exactly to
    their first day), not NaT and representable in ``datetime64[s]``.

    Parameters
    ----------
    values : object
        The dates.
    name : str, default "dates"
        Name used in the error messages (``start_date``, ``claim_date``).

    Returns
    -------
    numpy.ndarray
        ``datetime64[D]`` array. When `values` already is a numpy array of that
        dtype it is returned without a copy; otherwise a new array.

    Raises
    ------
    TypeError
        If `values` is not of a ``datetime64`` dtype (strings, integers,
        objects, a time-zone-aware dtype, the generic unit).
    ValueError
        If `values` is not one-dimensional, or a value is NaT, not a whole day
        or not representable in ``datetime64[s]``.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.timeline import as_day_dates
    >>> as_day_dates(np.array(["2021-01-01T00:00", "2021-03-01T00:00"], "datetime64[m]"))
    array(['2021-01-01', '2021-03-01'], dtype='datetime64[D]')
    >>> as_day_dates(np.array(["2024-02"], "datetime64[M]"))
    array(['2024-02-01'], dtype='datetime64[D]')
    """
    if getattr(getattr(values, "dtype", None), "tz", None) is not None:
        raise TypeError(f"{name} must be time-zone naive, got dtype {values.dtype}")  # type: ignore[attr-defined]
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be an array of datetime64 values: {error}") from None
    if array.dtype.kind != "M":
        raise TypeError(f"{name} must be of a datetime64 dtype, got dtype {array.dtype}")
    unit, count = np.datetime_data(array.dtype)
    if unit == "generic":
        raise TypeError(f"{name} must have a datetime64 unit, got the generic dtype {array.dtype}")
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
    missing = np.isnat(array)
    if missing.any():
        raise ValueError(f"{name} must not contain NaT, found at index {int(np.argmax(missing))}")
    ticks = array.view(np.int64)
    out_of_range = f"{name} has dates that datetime64[s] cannot represent"
    if unit in _UNIT_DAYS:
        # A cast between units does not check overflow: bound the values first so
        # that the cast to days stays within int64; the exact range is checked below.
        if ticks.size and int(np.max(np.abs(ticks))) > _INT64_MAX // (_UNIT_DAYS[unit] * count):
            raise ValueError(out_of_range)
        days = array if array.dtype == np.dtype("datetime64[D]") else array.astype("datetime64[D]")
    else:
        # value * count base ticks is a whole day iff value is a multiple of T / gcd(T, count),
        # T the base ticks per day; then it is (value // (T / g)) * (count / g) days. Integer
        # arithmetic only: numpy cannot even convert attoseconds to days.
        g = math.gcd(_TICKS_PER_DAY[unit], count)
        per_day, factor = _TICKS_PER_DAY[unit] // g, count // g
        if per_day > _INT64_MAX:
            whole = ticks == 0
            quotient = np.zeros_like(ticks)
        else:
            whole = ticks % per_day == 0
            quotient = ticks // per_day
        if not np.all(whole):
            first = int(np.argmin(whole))
            raise ValueError(
                f"{name} must be whole days (midnight), got {array[first]} at index {first}"
            )
        if quotient.size and int(np.max(np.abs(quotient))) > _MAX_FRAME_DAYS // factor:
            raise ValueError(out_of_range)
        days = np.asarray(quotient * factor, dtype=np.int64).view("datetime64[D]")
    offsets = days.view(np.int64)
    if offsets.size and int(np.max(np.abs(offsets))) > _MAX_FRAME_DAYS:
        raise ValueError(out_of_range)
    return days


def days_from_dates(values: object, name: str = "dates") -> IntArray:
    """Convert dates to int64 day offsets from `ORIGIN` (validated by `as_day_dates`).

    Parameters
    ----------
    values : object
        Dates, as accepted by `as_day_dates`.
    name : str, default "dates"
        Name used in the error messages.

    Returns
    -------
    numpy.ndarray
        int64 day offsets; the inverse of `dates_from_days`.

    Raises
    ------
    TypeError, ValueError
        As `as_day_dates`.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.timeline import days_from_dates
    >>> days_from_dates(np.array(["2021-01-01", "2025-12-31"], "datetime64[D]")).tolist()
    [0, 1825]
    """
    days = as_day_dates(values, name)
    return np.asarray((days - ORIGIN).astype(np.int64), dtype=np.int64)


def frame_dates(dates: object, name: str = "dates") -> NDArray[np.datetime64]:
    """Return dates as ``datetime64[s]``, the unit of the frames (pandas holds no ``[D]``).

    Parameters
    ----------
    dates : object
        Dates, as accepted by `as_day_dates`.
    name : str, default "dates"
        Name used in the error messages.

    Returns
    -------
    numpy.ndarray
        A new ``datetime64[s]`` array; every value is a midnight.

    Raises
    ------
    TypeError, ValueError
        As `as_day_dates`.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.timeline import frame_dates
    >>> frame_dates(np.array(["2021-01-02"], "datetime64[D]"))
    array(['2021-01-02T00:00:00'], dtype='datetime64[s]')
    """
    return np.asarray(as_day_dates(dates, name).astype("datetime64[s]"))


def days_at_risk(exposure: ArrayLike) -> IntArray:
    r"""Days at risk of each policy: :math:`D_i = \max(1, \lfloor 365\, e_i + \frac12 \rfloor)`.

    The rule that ``Dataset`` uses to check that each claim lies in its
    policy's period (spec §12.9); for task data :math:`e_i = D_i / 365` and the
    float64 product gives :math:`D_i` back exactly for every :math:`D_i = 1
    .. 365`.

    Parameters
    ----------
    exposure : array-like
        Exposure in years, one-dimensional, finite.

    Returns
    -------
    numpy.ndarray
        int64 day counts, at least 1 and at most ``2**62`` (a ceiling far
        beyond any day span of ``datetime64[s]``, so that an absurd exposure
        gives the same, platform-independent count without an overflowing
        cast).

    Raises
    ------
    TypeError
        If `exposure` is not numeric.
    ValueError
        If `exposure` is not one-dimensional or a value is not finite.

    Examples
    --------
    >>> from insbench.timeline import days_at_risk
    >>> days_at_risk([1 / 365, 0.5, 1.0]).tolist()
    [1, 183, 365]
    >>> days_at_risk([1e17]).tolist() == [2**62]
    True
    """
    e = _vector(exposure, "exposure")
    # Clipped as floats before the cast: float64 values beyond the int64 range would cast to a
    # platform-dependent value with a RuntimeWarning. 2**62 is exact in float64.
    return np.clip(np.floor(YEAR_DAYS * e + 0.5), 1.0, _MAX_DAYS_AT_RISK).astype(np.int64)
