r"""Claims: counts (spec §5.5) and amounts (spec §10.4).

Counts
------

.. math::

    \Theta_i \sim \text{Gamma}(1/\varphi,\ \text{scale } \varphi) \ (\varphi > 0),
    \quad \Theta_i \equiv 1 \ (\varphi = 0);
    \qquad
    N_i \mid x_i, \Theta_i \sim \text{Poisson}(e_i \lambda_i \Theta_i)

:math:`\Theta` has mean 1 and variance :math:`\varphi` (``frailty_var``), so
:math:`\mathbb E[N_i \mid x_i] = e_i \lambda_i` and :math:`\operatorname{Var}[N_i
\mid x_i] = e_i \lambda_i + \varphi (e_i \lambda_i)^2`. The oracle is
:math:`\lambda_i`, not :math:`\lambda_i \Theta_i`: the heterogeneity cannot be
recovered from the features.

Streams (sample): ``frailty`` gives :math:`\Theta`, ``claims`` gives :math:`N`;
each is used for one vectorised draw, so the counts are prefix-stable in the
number of policies. With :math:`\varphi = 0` the ``frailty`` stream is not used
(D-024). A positive :math:`\varphi` below `MIN_FRAILTY_VAR` (a subnormal float)
is raised to it so that the shape :math:`1/\varphi` stays finite.
:math:`\lambda` is used as given, without rounding (D-015).

Amounts
-------

Claim :math:`j` of policy :math:`i` has the amount

.. math::

    \texttt{amount}_{ij} = \mu^0_i \; Y(u_{ij}) \; g_i,
    \qquad
    g_i = \Theta_i^{\rho} / \mathbb E[\Theta^\rho] \ (\varphi > 0,\ \rho \ne 0),
    \quad g_i = 1 \text{ otherwise},

with :math:`u = (K + 1/2)\, 2^{-52}` for a key :math:`K` uniform on
:math:`\{0, \dots, 2^{52} - 1\}` from the sample stream ``amounts`` (one
vectorised draw of one key per claim, in policy order, so the claims are
prefix-stable too). :math:`Y` is the claim size of mean 1 (`claim_size`): a
body :math:`B` of mean 1 and coefficient of variation 1 (gamma of shape
`GAMMA_SHAPE` or lognormal with :math:`\sigma` = `LOGNORMAL_SIGMA`), whose part
above its :math:`(1 - p)` quantile :math:`x_m` (`tail_threshold`) is replaced
by a Pareto tail of index :math:`\alpha` when :math:`p` = ``tail_prob`` > 0,
divided by its mean :math:`m` over the :math:`2^{52}` keys
(`tail_normaliser`). Given :math:`x_i` the claim-weighted mean of :math:`g` is
:math:`1 + \rho\varphi` (`dependence_factor`), so the mean amount per expected
claim is :math:`\mu^0_i (1 + \rho\varphi)` = ``mu_true``.

Numerics. The keys give 52-bit uniforms, exactly representable and strictly
inside :math:`(0, 1)`; for each of them :math:`1 - u` is exact as well, so the
tail is chosen by the exact comparison :math:`1 - u \le p`, and :math:`x_m` is
computed with the complementary inverse functions, accurate also for a
:math:`p` below :math:`2^{-53}` where :math:`1 - p` rounds to 1. The smallest
:math:`1 - u` is :math:`2^{-53}`, so a sample never reaches the part of the
Pareto tail beyond it, and the mean over the keys falls short of the
continuous mean by less than :math:`6 \times 10^{-9}` (relative) for
:math:`\alpha \ge 2` but by about 3 % at :math:`\alpha = 1.1` and two thirds
at :math:`\alpha = 1.01`. The normaliser
:math:`m` is therefore the mean of :math:`Y'` over the :math:`2^{52}` equally
likely keys, the distribution that is actually sampled, in closed form (spec
§10.4): the body integral, a first-order correction for the cell edge nearest
to :math:`1 - p`, and the exact sum over the :math:`n_t` tail keys, a sum of
powers of half-integers evaluated by the Euler-Maclaurin formula. So the
expected amount over the keys is ``mu_true`` for every :math:`\alpha > 1`, up
to the grid error of the body and a few ulps of rounding: the mean of
:math:`Y` over the keys differs from 1 by less than the bound
:math:`1.5 \times 10^{-14}`; measured, at most :math:`5.8 \times 10^{-15}`,
the grid error of the lognormal body at :math:`p` = 0 (where :math:`m` = 1
exactly) and as :math:`p \to 0`, and at most about :math:`10^{-15}` for the
gamma body (:math:`-7.7 \times 10^{-17}` at :math:`p` = 0).
"""

import functools
import math
from fractions import Fraction
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import special

from insbench import config
from insbench.config import SEVERITY_FAMILIES
from insbench.rng import check_seed, sample_stream

__all__ = [
    "GAMMA_SHAPE",
    "LOGNORMAL_SIGMA",
    "MAX_EXPECTED_CLAIMS",
    "MIN_FRAILTY_VAR",
    "SEVERITY_FAMILIES",
    "body_quantile",
    "claim_size",
    "dependence_factor",
    "keys_to_uniforms",
    "sample_claim_amounts",
    "sample_claim_counts",
    "sample_frailty",
    "tail_normaliser",
    "tail_threshold",
    "theta_moment",
]

MAX_EXPECTED_CLAIMS: Final[float] = 1e18
"""Largest Poisson mean per policy that can be sampled (numpy stops near ``9.2e18``)."""

MIN_FRAILTY_VAR: Final[float] = float(np.finfo(np.float64).tiny)
"""Smallest frailty variance used in the gamma draw; a positive ``frailty_var`` below it
(a subnormal float) is raised to it, which keeps the shape ``1 / frailty_var`` finite."""

GAMMA_SHAPE: Final[float] = 1.0
r"""Shape :math:`\kappa` of the gamma body; the body is Gamma(:math:`\kappa`, scale
:math:`1/\kappa`), of mean 1 and coefficient of variation :math:`1/\sqrt\kappa` = 1
(provisional, docs/calibration.md)."""

LOGNORMAL_SIGMA: Final[float] = math.sqrt(math.log(2.0))
r""":math:`\sigma = \sqrt{\log 2} \approx 0.8326` of the lognormal body
:math:`\exp(\sigma Z - \sigma^2/2)`, of mean 1 and coefficient of variation
:math:`\sqrt{e^{\sigma^2} - 1}` = 1 (provisional, docs/calibration.md)."""

_LOGNORMAL_SHIFT: Final[float] = LOGNORMAL_SIGMA * LOGNORMAL_SIGMA / 2.0
_KEY_BITS: Final[int] = 52
_KEY_RANGE: Final[int] = 2**_KEY_BITS
_KEY_SCALE: Final[float] = 2.0**-_KEY_BITS
_MAX_TAIL_PROB: Final[float] = 0.5

# Midpoint Euler-Maclaurin formula for S_s(n) = sum_{j=0}^{n-1} (j + 1/2)^(-s), 0 < s < 1:
# the first _EM_HEAD terms are summed directly, the rest is
#     integral_a^n x^(-s) dx + sum_{k=1}^{4} B_2k(1/2) / (2k)! [f^(2k-1)(n) - f^(2k-1)(a)]
# with f(x) = x^(-s), a = _EM_HEAD and f^(2k-1)(x) = -(s)_(2k-1) x^(-s-2k+1) (rising
# factorial). The coefficients are B_2k(1/2) / (2k)! = -(1 - 2^(1-2k)) B_2k / (2k)!. The
# remainder after four terms is at most (|B_10(1/2)| + |B_10|) / 10! * (s)_9 * a^(-s-9)
# < (5/33) / 10! * 9! * a^(-9) = 0.0152 * 2^-54 < 1e-18 (since f^(10) > 0, the remainder is
# bounded by the integral of |f^(10)| times the largest |B_10(x)| plus |B_10(1/2)|), while
# S_s(n) > 1 for n > _EM_HEAD: a relative error below 1e-18, far below rounding.
_EM_HEAD: Final[int] = 64
_EM_COEFFICIENTS: Final[tuple[float, ...]] = (
    -1.0 / 24.0,
    7.0 / 5760.0,
    -31.0 / 967680.0,
    127.0 / 154828800.0,
)

# Stirling series of log Gamma: log Gamma(x) = (x - 1/2) log x - x + log(2 pi) / 2 + c(x) with
# c(x) = sum_k B_2k / (2k (2k - 1) x^(2k - 1)). Eight terms; for x >= _STIRLING_MIN the error
# is below the first omitted term, 43867 / 244188 / x^17 < 2e-18.
_STIRLING_MIN: Final[float] = 10.0
_STIRLING_COEFFICIENTS: Final[tuple[float, ...]] = (
    1.0 / 12.0,
    -1.0 / 360.0,
    1.0 / 1260.0,
    -1.0 / 1680.0,
    1.0 / 1188.0,
    -691.0 / 360360.0,
    1.0 / 156.0,
    -3617.0 / 122400.0,
)


# --- validation --------------------------------------------------------------------------


def _real(value: object, name: str) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        return float(value)
    except OverflowError:  # an int beyond the float range
        return math.inf if value > 0 else -math.inf


def _frailty_variance(frailty_var: object) -> float:
    """Validate ``frailty_var`` (finite, >= 0) and return it as given, without the floor."""
    phi = _real(frailty_var, "frailty_var")
    if not (math.isfinite(phi) and phi >= 0.0):
        raise ValueError(f"frailty_var must be finite and >= 0, got {frailty_var!r}")
    return phi


def _used_frailty_variance(phi: float) -> float:
    # A subnormal variance would make the shape 1 / phi infinite; below the smallest
    # normal float the frailty is 1 to double precision anyway.
    return max(phi, MIN_FRAILTY_VAR) if phi > 0.0 else 0.0


def _exponent(value: object, name: str, phi: float) -> float:
    """Validate the exponent rho of Theta; ``phi`` is the frailty variance used."""
    rho = _real(value, name)
    if not math.isfinite(rho):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if phi > 0.0 and not (rho * phi > -1.0 and 1.0 / phi + rho > 0.0):
        raise ValueError(
            f"{name} must be > -1 / frailty_var = {-1.0 / phi!r} so that E[Theta^rho] is "
            f"finite, got {value!r}"
        )
    return rho + 0.0  # turns -0.0 into 0.0


def _family(family: object) -> str:
    # The knob validator of insbench.config, with the message naming this module's parameter
    # ``family`` instead of the knob ``severity_family``.
    try:
        return config._as_family(family)
    except (TypeError, ValueError) as error:
        message = str(error).removeprefix("severity_family")
        raise type(error)(f"family{message}") from None


def _tail_prob(tail_prob: object) -> float:
    p = _real(tail_prob, "tail_prob")
    if not 0.0 <= p <= _MAX_TAIL_PROB:
        raise ValueError(f"tail_prob must be in [0, 0.5], got {tail_prob!r}")
    return p + 0.0


def _tail_alpha(tail_alpha: object) -> float:
    alpha = _real(tail_alpha, "tail_alpha")
    if not (math.isfinite(alpha) and alpha > 1.0):
        raise ValueError(f"tail_alpha must be finite and > 1, got {tail_alpha!r}")
    return alpha


def _size(n: object) -> int:
    if isinstance(n, bool | np.bool_) or not isinstance(n, int | np.integer):
        raise TypeError(f"n must be an int, got {type(n).__name__}")
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    return int(n)


def _real_array(values: ArrayLike, name: str) -> NDArray[np.float64]:
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be an array of real numbers: {error}") from None
    if array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be an array of real numbers, got dtype {array.dtype}")
    return np.asarray(array, dtype=np.float64)


def _vector(values: ArrayLike, name: str, *, allow_zero: bool) -> NDArray[np.float64]:
    out = _real_array(values, name)
    if out.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {out.shape}")
    valid = np.isfinite(out) & ((out >= 0.0) if allow_zero else (out > 0.0))
    if not valid.all():
        bad = np.flatnonzero(~valid)
        what = "finite and >= 0" if allow_zero else "finite and strictly positive"
        raise ValueError(
            f"{name} must be {what}: {bad.size} of {out.size} values are "
            f"not (first at index {int(bad[0])}: {float(out[bad[0]])!r})"
        )
    return out


def _positive_vector(values: ArrayLike, name: str) -> NDArray[np.float64]:
    return _vector(values, name, allow_zero=False)


def _count_vector(values: ArrayLike, name: str) -> NDArray[np.int64]:
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be an array of integers: {error}") from None
    if array.dtype.kind not in "iu" and not (array.size == 0 and array.dtype.kind == "f"):
        raise TypeError(f"{name} must be an array of integers, got dtype {array.dtype}")
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
    if array.size and not (int(array.min()) >= 0 and int(array.max()) <= np.iinfo(np.int64).max):
        bad = np.flatnonzero(array < 0)
        first = int(bad[0]) if bad.size else int(np.argmax(array))
        raise ValueError(
            f"{name} must be non-negative int64 values, got {int(array[first])} at index {first}"
        )
    return np.asarray(array, dtype=np.int64)


def _open_unit(values: ArrayLike, name: str) -> NDArray[np.float64]:
    out = _real_array(values, name)
    valid = (out > 0.0) & (out < 1.0)  # False for NaN
    if not valid.all():
        bad = out[~valid]
        raise ValueError(
            f"{name} must be strictly between 0 and 1: {bad.size} of {out.size} values are "
            f"not (first: {float(bad.flat[0])!r})"
        )
    return out


def _frailty_values(
    theta: ArrayLike | None, n: int, phi: float, rho: float
) -> NDArray[np.float64] | None:
    if theta is None:
        if phi > 0.0 and rho != 0.0:
            raise ValueError(
                "theta is required when frailty_var > 0 and freq_sev_dependence != 0: pass "
                "the frailty of sample_frailty with the same seed"
            )
        return None
    if phi == 0.0:
        raise ValueError("theta must be None when frailty_var is 0: there is no frailty")
    values = _vector(theta, "theta", allow_zero=True)
    if values.size != n:
        raise ValueError(f"theta has length {values.size} but mu0 has length {n}")
    return values


# --- claim-size distribution (§10.4) -----------------------------------------------------


def _body(family: str, u: NDArray[np.float64]) -> NDArray[np.float64]:
    if family == "gamma":
        quantile = np.asarray(special.gammaincinv(GAMMA_SHAPE, u), dtype=np.float64)
        return quantile / GAMMA_SHAPE
    z = np.asarray(special.ndtri(u), dtype=np.float64)
    return np.exp(LOGNORMAL_SIGMA * z - _LOGNORMAL_SHIFT)


def _threshold(family: str, p: float) -> float:
    # Q_B(1 - p) through the complementary inverse functions of p: exact in p, also where
    # 1 - p rounds to 1.
    if family == "gamma":
        return float(special.gammainccinv(GAMMA_SHAPE, p)) / GAMMA_SHAPE
    return math.exp(-LOGNORMAL_SIGMA * float(special.ndtri(p)) - _LOGNORMAL_SHIFT)


def _partial_expectation(family: str, x: float) -> float:
    # E[B 1{B < x}]
    if family == "gamma":
        return float(special.gammainc(GAMMA_SHAPE + 1.0, GAMMA_SHAPE * x))
    return float(special.ndtr((math.log(x) - _LOGNORMAL_SHIFT) / LOGNORMAL_SIGMA))


def _tail_key_count(p: float, bits: int) -> int:
    # n_t = #{j >= 0 : (j + 1/2) 2^-bits <= p} = floor(p 2^bits + 1/2), in exact arithmetic:
    # the number of keys with 1 - u <= p on a grid of 2^bits keys.
    value = Fraction(p) * (1 << bits) + Fraction(1, 2)
    return value.numerator // value.denominator


def _half_integer_power_sum(s: float, n: int) -> float:
    # S_s(n) = sum_{j=0}^{n-1} (j + 1/2)^(-s) for 0 < s < 1 and n >= 0: the head directly, the
    # rest by the midpoint Euler-Maclaurin formula (see _EM_COEFFICIENTS). The integral
    # (n^(1-s) - a^(1-s)) / (1-s) is formed as a^(1-s) expm1((1-s) log(n/a)) / (1-s) when
    # (1-s) log(n/a) <= 1, which stays accurate as s -> 1, and as a difference of powers
    # otherwise (no cancellation there); x^(1-s) = x * x^(-s) avoids rounding 1 - s inside
    # a power. Relative error a few units in the last place (measured: below 2e-15 against
    # direct sums and the Hurwitz zeta function, for n up to 2^51).
    head = math.fsum(math.pow(j + 0.5, -s) for j in range(min(n, _EM_HEAD)))
    if n <= _EM_HEAD:
        return head
    a, b = float(_EM_HEAD), float(n)  # n <= 2^52 is exact as a float
    t = 1.0 - s
    log_ratio = math.log(b / a)
    if t * log_ratio <= 1.0:
        integral = a * math.pow(a, -s) * math.expm1(t * log_ratio) / t
    else:
        integral = (b * math.pow(b, -s) - a * math.pow(a, -s)) / t
    correction = 0.0
    rising = s  # (s)_(2k-1)
    for k, coefficient in enumerate(_EM_COEFFICIENTS, start=1):
        order = 2 * k - 1
        correction += coefficient * rising * (math.pow(a, -s - order) - math.pow(b, -s - order))
        rising *= (s + order) * (s + order + 1)
    return head + integral + correction


def _normaliser_parts(family: str, p: float, alpha: float, bits: int) -> tuple[float, float]:
    # Mean of Y' over the 2^bits keys of u = (K + 1/2) 2^-bits, for p > 0, as (body, tail).
    # With h = 2^-bits the tail keys have 1 - u = (j + 1/2) h for j < n_t; the body keys are
    # the cells covering [0, 1 - n_t h]: their mean is the body integral PE(x_m) plus the
    # first-order correction (p - n_t h) x_m for the cell edge 1 - n_t h not lying on 1 - p
    # (|p - n_t h| <= h/2, computed exactly). The tail mean is exact:
    #     h sum_j x_m ((j + 1/2) h / p)^(-s) = x_m h (p/h)^s S_s(n_t),   s = 1/alpha.
    threshold = _threshold(family, p)
    n_tail = _tail_key_count(p, bits)
    residual = float(Fraction(p) - Fraction(n_tail, 1 << bits))
    body = _partial_expectation(family, threshold) + residual * threshold
    if n_tail == 0:
        return body, 0.0
    cell = 2.0**-bits
    s = 1.0 / alpha  # the exponent of the tail branch of _claim_size, -(1.0 / alpha)
    tail = threshold * cell * math.pow(p / cell, s) * _half_integer_power_sum(s, n_tail)
    return body, tail


@functools.lru_cache(maxsize=256)
def _normaliser(family: str, p: float, alpha: float, bits: int = _KEY_BITS) -> float:
    # m: the mean of Y' over the keys (spec §10.4); exactly 1.0 without tail. Cached: it is
    # a pure function of validated floats and costs a few tens of microseconds.
    if p == 0.0:
        return 1.0
    body, tail = _normaliser_parts(family, p, alpha, bits)
    return body + tail


def _claim_size(u: NDArray[np.float64], family: str, p: float, alpha: float) -> NDArray[np.float64]:
    flat = u.reshape(-1)
    size = _body(family, flat)
    if p > 0.0:
        threshold = _threshold(family, p)
        complement = 1.0 - flat  # exact for u >= 1/2, and the tail needs u >= 1/2
        tail = complement <= p
        size[tail] = threshold * (complement[tail] / p) ** (-1.0 / alpha)
        size /= _normaliser(family, p, alpha)
    return size.reshape(u.shape)


def body_quantile(family: str, u: ArrayLike) -> NDArray[np.float64]:
    r"""Return the quantile function :math:`Q_B` of the body of the claim size.

    Both bodies have mean 1 and coefficient of variation 1 (spec §10.4):

    * ``"gamma"``: :math:`Q_B(u) = P^{-1}(\kappa, u) / \kappa`, the quantile of
      Gamma(:math:`\kappa`, scale :math:`1/\kappa`) with :math:`\kappa` =
      `GAMMA_SHAPE` (``scipy.special.gammaincinv``);
    * ``"lognormal"``: :math:`Q_B(u) = \exp(\sigma\,\Phi^{-1}(u) - \sigma^2/2)`
      with :math:`\sigma` = `LOGNORMAL_SIGMA` (``scipy.special.ndtri``).

    Parameters
    ----------
    family : str
        ``"gamma"`` or ``"lognormal"`` (`SEVERITY_FAMILIES`).
    u : array-like
        Probabilities, any shape, strictly between 0 and 1.

    Returns
    -------
    numpy.ndarray
        float64 array of the shape of `u`, finite and strictly positive,
        increasing in `u` up to rounding (a few units in the last place).

    Raises
    ------
    TypeError
        If `family` is not a str or `u` is not numeric.
    ValueError
        If `family` is unknown or a value of `u` is not strictly between 0 and 1.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.claims import body_quantile
    >>> q = body_quantile("gamma", [0.25, 0.5, 0.75])
    >>> bool(np.allclose(q, -np.log1p(-np.array([0.25, 0.5, 0.75])), rtol=1e-14))
    True
    >>> round(float(body_quantile("lognormal", 0.5)), 6)  # the median exp(-sigma^2 / 2)
    0.707107
    """
    name = _family(family)
    values = _open_unit(u, "u")
    return _body(name, values.reshape(-1)).reshape(values.shape)


def tail_threshold(family: str, tail_prob: float) -> float | None:
    r"""Return the start :math:`x_m = Q_B(1 - p)` of the Pareto tail.

    Parameters
    ----------
    family : str
        ``"gamma"`` or ``"lognormal"``.
    tail_prob : float
        Probability :math:`p \in [0, 0.5]` of the tail.

    Returns
    -------
    float or None
        :math:`x_m`, before the division by the normaliser :math:`m`; ``None``
        when :math:`p` = 0 (no tail). It is computed from :math:`p` with the
        complementary inverse functions (:math:`P^{-1}(\kappa, 1 - p)` as
        ``gammainccinv(kappa, p)``, :math:`\Phi^{-1}(1 - p)` as
        :math:`-\Phi^{-1}(p)`), so it is accurate for every :math:`p > 0`, also
        below :math:`2^{-53}`.

    Raises
    ------
    TypeError
        If `family` is not a str or `tail_prob` is not a real number.
    ValueError
        If `family` is unknown or `tail_prob` is outside ``[0, 0.5]``.

    Examples
    --------
    >>> import math
    >>> from insbench.claims import tail_threshold
    >>> x = tail_threshold("gamma", 0.05)
    >>> abs(x - math.log(20.0)) < 1e-14  # the exponential body: -log(p)
    True
    >>> tail_threshold("lognormal", 0.0) is None
    True
    """
    name = _family(family)
    p = _tail_prob(tail_prob)
    return _threshold(name, p) if p > 0.0 else None


def tail_normaliser(family: str, tail_prob: float, tail_alpha: float) -> float:
    r"""Return the mean :math:`m` of the spliced claim size :math:`Y'` over the keys.

    :math:`m` is the mean of :math:`Y'(u)` over the :math:`2^{52}` equally
    likely uniforms :math:`u = (K + 1/2)\, h`, :math:`h = 2^{-52}`, of
    `keys_to_uniforms`: the distribution that is sampled, which never reaches
    the Pareto tail beyond :math:`1 - u = 2^{-53}` (spec §10.4). With
    :math:`s = 1/\alpha` and :math:`n_t = \lfloor p/h + 1/2 \rfloor` tail keys
    (those with :math:`1 - u = (j + 1/2)\, h \le p`, counted exactly),

    .. math::

        m = \operatorname{PE}(x_m) + (p - n_t h)\, x_m
            + x_m\, h^{1-s} p^{s}\, S_s(n_t),
        \qquad
        S_s(n) = \sum_{j=0}^{n-1} (j + \tfrac12)^{-s},

    with :math:`\operatorname{PE}(x) = \mathbb E[B\,\mathbf 1\{B < x\}]`, that is
    :math:`P(\kappa + 1, \kappa x)` for the gamma body and
    :math:`\Phi((\log x - \sigma^2/2)/\sigma)` for the lognormal body. The first
    two terms are the body keys (the integral of :math:`Q_B` over
    :math:`[0, 1 - n_t h]` to first order in the cell edge), the third the exact
    sum over the tail keys; :math:`S_s` is evaluated by the midpoint
    Euler-Maclaurin formula, with a truncation error below :math:`10^{-18}`
    relative. :math:`m` is exactly 1.0 when :math:`p` = 0. `claim_size`
    divides by it, so the mean of :math:`Y` over the keys is 1 up to the grid
    error of the body (a bound of :math:`1.5 \times 10^{-14}` for every valid
    :math:`p` and :math:`\alpha`; measured at most :math:`5.8 \times
    10^{-15}`) and a few ulps of rounding. The continuous mean
    :math:`\operatorname{PE}(x_m) + p\,\alpha x_m / (\alpha - 1)` is larger,
    by less than :math:`6 \times 10^{-9}` relative for :math:`\alpha \ge 2`
    but by up to a factor 3.2 at :math:`\alpha` = 1.01.

    Parameters
    ----------
    family : str
        ``"gamma"`` or ``"lognormal"``.
    tail_prob : float
        Probability :math:`p \in [0, 0.5]` of the Pareto tail.
    tail_alpha : float
        Pareto index :math:`\alpha > 1`; validated even when :math:`p` = 0.

    Returns
    -------
    float
        :math:`m > 0`.

    Raises
    ------
    TypeError
        If `family` is not a str or a number is not a real number.
    ValueError
        If `family` is unknown, `tail_prob` is outside ``[0, 0.5]`` or
        `tail_alpha` is not finite and > 1.

    Examples
    --------
    >>> import math
    >>> from insbench.claims import tail_normaliser
    >>> tail_normaliser("gamma", 0.0, 2.5)
    1.0
    >>> def continuous(alpha, p=0.05):  # exponential body: x_m = -log p
    ...     x_m = -math.log(p)
    ...     return 1.0 - p * (1.0 + x_m) + p * alpha * x_m / (alpha - 1.0)
    >>> m = tail_normaliser("gamma", 0.05, 2.5)
    >>> round(m, 6), bool(abs(m / continuous(2.5) - 1.0) < 1e-9)
    (1.049858, True)
    >>> round(tail_normaliser("gamma", 0.05, 1.1) / continuous(1.1), 4)  # 3 % of the mean unreached
    0.9722
    """
    name = _family(family)
    p = _tail_prob(tail_prob)
    alpha = _tail_alpha(tail_alpha)
    return _normaliser(name, p, alpha)


def claim_size(
    u: ArrayLike, family: str, tail_prob: float, tail_alpha: float
) -> NDArray[np.float64]:
    r"""Return the claim size :math:`Y(u) = Y'(u) / m` of mean 1 over the keys (spec §10.4).

    .. math::

        Y'(u) =
        \begin{cases}
        Q_B(u), & 1 - u > p,\\
        x_m \big((1 - u)/p\big)^{-1/\alpha}, & 1 - u \le p,
        \end{cases}

    the inverse distribution function of a mixture of the body truncated below
    :math:`x_m = Q_B(1 - p)` (probability :math:`1 - p`) and a
    Pareto(:math:`x_m`, :math:`\alpha`) (probability :math:`p`). With :math:`p`
    = 0 it is :math:`Q_B(u)` exactly. :math:`m` = `tail_normaliser` is the mean
    of :math:`Y'` over the :math:`2^{52}` uniforms of `keys_to_uniforms`, so
    :math:`Y` has mean 1 over the keys the amounts are drawn from (within the
    bound :math:`1.5 \times 10^{-14}`), not over :math:`u \sim U(0, 1)`: the
    continuous mean is larger by the part of the Pareto tail beyond
    :math:`1 - u = 2^{-53}`. The continuous :math:`Y` has finite variance iff
    :math:`p` = 0 or :math:`\alpha > 2`.

    Parameters
    ----------
    u : array-like
        Probabilities, any shape, strictly between 0 and 1. :math:`1 - u` is
        computed in floating point, which is exact for :math:`u \ge 1/2`.
    family : str
        ``"gamma"`` or ``"lognormal"``.
    tail_prob : float
        Probability :math:`p \in [0, 0.5]` of the tail; 0 switches it off.
    tail_alpha : float
        Pareto index :math:`\alpha > 1`; validated even when :math:`p` = 0.

    Returns
    -------
    numpy.ndarray
        float64 array of the shape of `u`, finite and strictly positive,
        increasing in `u` up to rounding (a few units in the last place) and
        continuous at :math:`1 - u = p`, where the tail branch gives
        :math:`x_m / m` exactly.

    Raises
    ------
    TypeError
        If `family` is not a str, `u` is not numeric, or a parameter is not a
        real number.
    ValueError
        If `family` is unknown, a value of `u` is not strictly between 0 and 1,
        `tail_prob` is outside ``[0, 0.5]`` or `tail_alpha` is not finite and > 1.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.claims import claim_size, tail_normaliser, tail_threshold
    >>> u = np.array([0.1, 0.5, 0.75, 0.999])
    >>> y = claim_size(u, "lognormal", 0.25, 2.5)
    >>> bool((np.diff(y) > 0).all())
    True
    >>> x_m, m = tail_threshold("lognormal", 0.25), tail_normaliser("lognormal", 0.25, 2.5)
    >>> bool(y[2] == x_m / m)  # 1 - 0.75 = 0.25 exactly: the tail starts here
    True
    >>> bool(np.isclose(y[3], x_m / m * (0.001 / 0.25) ** (-1 / 2.5), rtol=1e-12))
    True
    """
    name = _family(family)
    p = _tail_prob(tail_prob)
    alpha = _tail_alpha(tail_alpha)
    return _claim_size(_open_unit(u, "u"), name, p, alpha)


def keys_to_uniforms(keys: ArrayLike) -> NDArray[np.float64]:
    r"""Map the keys of the ``amounts`` stream to uniforms :math:`u = (K + 1/2)\, 2^{-52}`.

    Parameters
    ----------
    keys : array-like
        Integers :math:`K \in \{0, \dots, 2^{52} - 1\}`, any shape.

    Returns
    -------
    numpy.ndarray
        float64 array of the shape of `keys`. Every value is exact (IEEE): the
        uniforms are the odd multiples of :math:`2^{-53}` in
        :math:`[2^{-53}, 1 - 2^{-53}]`, strictly inside :math:`(0, 1)`, and
        :math:`1 - u` is exact as well.

    Raises
    ------
    TypeError
        If `keys` is not an integer array.
    ValueError
        If a key is outside :math:`[0, 2^{52})`.

    Examples
    --------
    >>> from insbench.claims import keys_to_uniforms
    >>> u = keys_to_uniforms([0, 2**51, 2**52 - 1])
    >>> [float(value) for value in u] == [2.0**-53, 0.5 + 2.0**-53, 1.0 - 2.0**-53]
    True
    """
    try:
        array = np.asarray(keys)
    except (TypeError, ValueError) as error:
        raise TypeError(f"keys must be an array of integers: {error}") from None
    if array.dtype.kind not in "iu":
        raise TypeError(f"keys must be an array of integers, got dtype {array.dtype}")
    if array.size and not (int(array.min()) >= 0 and int(array.max()) < _KEY_RANGE):
        raise ValueError(
            f"keys must be in [0, 2**52), got values in [{int(array.min())}, {int(array.max())}]"
        )
    return (array.astype(np.float64) + 0.5) * _KEY_SCALE


# --- frailty and dependence (§5.5, §10.4) ------------------------------------------------


def _log_gamma_correction(x: float) -> float:
    # c(x) of the Stirling series for x >= _STIRLING_MIN, by Horner's rule in 1 / x^2.
    z = 1.0 / x
    z2 = z * z
    total = 0.0
    for coefficient in reversed(_STIRLING_COEFFICIENTS):
        total = total * z2 + coefficient
    return total * z


def _theta_moment(phi: float, rho: float) -> float:
    # E[Theta^rho] = phi^rho Gamma(a + rho) / Gamma(a), a = 1 / phi, for a valid phi > 0 and
    # rho; exp of
    #     log Gamma(a + rho) - log Gamma(a) - rho log a
    #   = (a + rho - 1/2) log1p(rho / a) - rho + c(a + rho) - c(a)
    # by the Stirling series: the first term is rho + O(rho^2 / a) with a relative error of
    # a few ulps, so subtracting rho leaves an absolute error of a few ulps of rho, and c is
    # O(1 / a). When a or a + rho is below 10, the gammaln difference is used instead: there
    # (for |rho| <= 2) gammaln is at most about 17 and its rounding errors are a few 1e-15.
    a = 1.0 / phi
    if min(a, a + rho) >= _STIRLING_MIN:
        log_moment = (
            (a + rho - 0.5) * math.log1p(rho * phi)
            - rho
            + (_log_gamma_correction(a + rho) - _log_gamma_correction(a))
        )
    else:
        log_moment = float(special.gammaln(a + rho) - special.gammaln(a)) + rho * math.log(phi)
    try:
        return math.exp(log_moment)
    except OverflowError:
        raise ValueError(
            f"E[Theta^rho] overflows for frailty_var = {phi!r} and rho = {rho!r}"
        ) from None


def theta_moment(frailty_var: float, rho: float) -> float:
    r"""Return the moment :math:`\mathbb E[\Theta^\rho]` of the frailty.

    .. math::

        \mathbb E[\Theta^\rho] = \varphi^\rho\, \frac{\Gamma(1/\varphi + \rho)}{\Gamma(1/\varphi)}

    for :math:`\Theta \sim` Gamma(:math:`1/\varphi`, scale :math:`\varphi`) (spec
    §10.4), the normaliser of :math:`g = \Theta^\rho / \mathbb E[\Theta^\rho]`.
    With :math:`a = 1/\varphi`, when :math:`a` and :math:`a + \rho` are at least
    10 it is computed from the Stirling series of :math:`\log\Gamma(a + \rho) -
    \log\Gamma(a) - \rho \log a` with ``log1p``, which avoids the cancellation of
    two ``gammaln`` values of order :math:`a \log a` (up to :math:`3 \times
    10^{310}` at the smallest :math:`\varphi`); otherwise from ``gammaln``. The
    relative error is at most about :math:`3 \times 10^{-15}` for :math:`\varphi
    \in (0, 10]` and :math:`|\rho| \le 2` with :math:`\rho > -1/(2\varphi)`
    (measured against a 40-digit reference), well within the :math:`10^{-13}` the
    spec requires.

    Parameters
    ----------
    frailty_var : float
        Variance :math:`\varphi \ge 0` of :math:`\Theta`. A positive value below
        `MIN_FRAILTY_VAR` is raised to it, as for the counts.
    rho : float
        Finite exponent with :math:`\rho > -1/\varphi` (so that the moment is
        finite); the knob ``freq_sev_dependence`` is restricted further by the
        configuration (§10.1).

    Returns
    -------
    float
        :math:`\mathbb E[\Theta^\rho] > 0`; exactly 1.0 when :math:`\varphi` = 0
        or :math:`\rho` = 0.

    Raises
    ------
    TypeError
        If an argument is not a real number.
    ValueError
        If `frailty_var` is negative or not finite, `rho` is not finite or not
        above :math:`-1/\varphi`, or the moment overflows.

    Examples
    --------
    >>> from insbench.claims import theta_moment
    >>> theta_moment(0.0, 0.5), theta_moment(0.3, 0.0)
    (1.0, 1.0)
    >>> abs(theta_moment(0.3, 2.0) - 1.3) < 1e-15  # E[Theta^2] = 1 + phi
    True
    >>> round(theta_moment(0.3, 0.5), 12)  # E[sqrt(Theta)] < 1 by Jensen
    0.963326441881
    """
    phi = _used_frailty_variance(_frailty_variance(frailty_var))
    exponent = _exponent(rho, "rho", phi)
    if phi == 0.0 or exponent == 0.0:
        return 1.0
    return _theta_moment(phi, exponent)


def dependence_factor(frailty_var: float, rho: float) -> float:
    r"""Return :math:`1 + \rho\varphi`, the claim-weighted mean of :math:`g`.

    Claims of policy :math:`i` arrive at rate :math:`e_i \lambda_i \Theta_i`,
    so the claim-weighted mean of :math:`g = \Theta^\rho / \mathbb
    E[\Theta^\rho]` is :math:`\mathbb E[\Theta^{1+\rho}] / \mathbb
    E[\Theta^\rho] = 1 + \rho\varphi`, and ``mu_true`` :math:`= \mu^0 (1 +
    \rho\varphi)` (spec §10.3).

    Parameters
    ----------
    frailty_var : float
        Variance :math:`\varphi \ge 0` of :math:`\Theta` (a positive subnormal
        is raised to `MIN_FRAILTY_VAR`).
    rho : float
        Finite exponent with :math:`\rho > -1/\varphi`.

    Returns
    -------
    float
        :math:`1 + \rho\varphi > 0`; exactly 1.0 when :math:`\varphi` = 0.

    Raises
    ------
    TypeError
        If an argument is not a real number.
    ValueError
        If `frailty_var` is negative or not finite, or `rho` is not finite or
        not above :math:`-1/\varphi`.

    Examples
    --------
    >>> from insbench.claims import dependence_factor
    >>> dependence_factor(0.3, 0.5), dependence_factor(0.0, -1.0)
    (1.15, 1.0)
    """
    phi = _used_frailty_variance(_frailty_variance(frailty_var))
    exponent = _exponent(rho, "rho", phi)
    return 1.0 + exponent * phi


def sample_frailty(seed: int, n: int, frailty_var: float) -> NDArray[np.float64] | None:
    r"""Draw the unobserved heterogeneity :math:`\Theta` of a portfolio.

    :math:`\Theta_i \sim` Gamma(:math:`1/\varphi`, scale :math:`\varphi`): one
    vectorised draw of length `n` from the sample stream ``frailty``, the
    :math:`\Theta` of `sample_claim_counts` and of the amounts (spec §5.5,
    §10.2). A positive :math:`\varphi` below `MIN_FRAILTY_VAR` is raised to it,
    which gives :math:`\Theta = 1` to double precision.

    Parameters
    ----------
    seed : int
        Sample seed, in ``[0, 2**128)``; validated also when the stream is not
        used.
    n : int
        Number of policies, >= 0.
    frailty_var : float
        Variance :math:`\varphi \ge 0` of :math:`\Theta`.

    Returns
    -------
    numpy.ndarray or None
        float64 array of shape ``(n,)`` with :math:`\Theta_i \ge 0`, mean 1 and
        variance :math:`\varphi`, prefix-stable in `n`; ``None`` when
        :math:`\varphi` = 0, in which case the ``frailty`` stream is not used
        (D-024).

    Raises
    ------
    TypeError
        If `seed` or `n` is not an integer or `frailty_var` is not a real number.
    ValueError
        If `seed` is out of range, `n` is negative, or `frailty_var` is negative
        or not finite.

    Examples
    --------
    >>> from insbench.claims import sample_frailty
    >>> theta = sample_frailty(0, 100_000, 0.3)
    >>> theta.shape, bool(abs(theta.mean() - 1.0) < 0.01), bool(abs(theta.var() - 0.3) < 0.01)
    ((100000,), True, True)
    >>> bool((sample_frailty(0, 10, 0.3) == theta[:10]).all())
    True
    >>> sample_frailty(0, 10, 0.0) is None
    True
    """
    phi = _used_frailty_variance(_frailty_variance(frailty_var))
    size = _size(n)
    if phi == 0.0:
        check_seed(seed)
        return None
    return sample_stream(seed, "frailty").gamma(1.0 / phi, phi, size)


# --- sampling ----------------------------------------------------------------------------


def sample_claim_counts(
    seed: int, lambda_true: ArrayLike, exposure: ArrayLike, *, frailty_var: float
) -> NDArray[np.int64]:
    r"""Draw the claim counts of a portfolio.

    Parameters
    ----------
    seed : int
        Sample seed, in ``[0, 2**128)``; the streams ``frailty`` and ``claims``
        are used.
    lambda_true : array-like
        True annual claim frequency :math:`\lambda_i` of every policy: one
        dimension, finite and strictly positive.
    exposure : array-like
        Exposure :math:`e_i` in years, same length, finite and strictly
        positive.
    frailty_var : float
        Variance :math:`\varphi \ge 0` of the unobserved heterogeneity
        :math:`\Theta` (the knob ``frailty_var``). With 0 there is no
        heterogeneity and the ``frailty`` stream is not used.

    Returns
    -------
    numpy.ndarray
        int64 array of shape ``(n,)`` with :math:`N_i \ge 0`. The first ``m``
        counts of an ``n``-policy draw equal the counts of the ``m``-policy
        draw with the same seed and the same first ``m`` inputs.

    Raises
    ------
    TypeError
        If `seed` is not an integer, `frailty_var` is not a real number, or
        `lambda_true` or `exposure` is not numeric.
    ValueError
        If `seed` is out of range, `frailty_var` is negative or not finite, the
        arrays are not one-dimensional of equal length, a value is not finite
        and positive, or an expected count ``e * lambda * Theta`` exceeds
        `MAX_EXPECTED_CLAIMS`.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.claims import sample_claim_counts
    >>> lam = np.full(100_000, 0.1)
    >>> exposure = np.full(100_000, 0.5)
    >>> counts = sample_claim_counts(0, lam, exposure, frailty_var=0.3)
    >>> counts.dtype, counts.shape, int(counts.min())
    (dtype('int64'), (100000,), 0)
    >>> bool(abs(counts.sum() / exposure.sum() - 0.1) < 0.005)
    True
    >>> shorter = sample_claim_counts(0, lam[:10], exposure[:10], frailty_var=0.3)
    >>> bool((shorter == counts[:10]).all())
    True
    """
    phi = _frailty_variance(frailty_var)
    rate = _positive_vector(lambda_true, "lambda_true")
    years = _positive_vector(exposure, "exposure")
    if years.shape != rate.shape:
        raise ValueError(f"exposure has length {years.size} but lambda_true has length {rate.size}")
    # Create both streams first: an invalid seed fails before anything is drawn.
    claims = sample_stream(seed, "claims")
    expected = years * rate
    theta = sample_frailty(seed, rate.size, phi)
    if theta is not None:
        expected *= theta
    largest = float(np.max(expected)) if expected.size else 0.0
    if not largest <= MAX_EXPECTED_CLAIMS:
        raise ValueError(
            f"the expected number of claims of a policy is {largest:.3g}, above "
            f"the largest value that can be sampled ({MAX_EXPECTED_CLAIMS:g}); lambda_true is "
            "far outside the range of a claim frequency"
        )
    return np.asarray(claims.poisson(expected), dtype=np.int64)


def sample_claim_amounts(
    seed: int,
    mu0: ArrayLike,
    claim_count: ArrayLike,
    theta: ArrayLike | None,
    *,
    family: str,
    tail_prob: float,
    tail_alpha: float,
    freq_sev_dependence: float,
    frailty_var: float,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    r"""Draw the claim amounts of a portfolio (spec §10.4).

    The claims are listed in policy order: the :math:`N_i` claims of policy
    :math:`i` follow those of the policies before it. Claim :math:`m` gets the
    key :math:`K_m` of one vectorised ``integers(0, 2**52)`` draw of length
    :math:`M = \sum_i N_i` from the sample stream ``amounts``, the uniform
    :math:`u_m` = ``keys_to_uniforms(K_m)`` and the amount

    .. math::

        \texttt{amount}_m = \big(\mu^0_i \cdot Y(u_m)\big) \cdot g_i,
        \qquad
        g_i = \Theta_i^\rho / \mathbb E[\Theta^\rho],

    evaluated in this order, with :math:`Y` = `claim_size` and
    :math:`\mathbb E[\Theta^\rho]` = `theta_moment`. When :math:`\varphi` = 0
    or :math:`\rho` = 0 the factor :math:`g` is 1 and not applied.

    Parameters
    ----------
    seed : int
        Sample seed, in ``[0, 2**128)``; only the stream ``amounts`` is used.
    mu0 : array-like
        :math:`\mu^0_i` of every policy (spec §10.3): one dimension, finite and
        strictly positive.
    claim_count : array-like
        Claim counts :math:`N_i`, same length: non-negative integers.
    theta : array-like or None
        The frailty :math:`\Theta` of the counts, as `sample_frailty` returns it
        for the same `seed` and `frailty_var`: ``None`` when :math:`\varphi` = 0
        (required), and an array of the length of `mu0`, finite and
        :math:`\ge 0`, when :math:`\varphi > 0` (required when
        :math:`\rho \ne 0`; when :math:`\rho` = 0 it may be ``None``, and if
        given it is validated but not used).
    family : str
        Body of the claim size, ``"gamma"`` or ``"lognormal"``.
    tail_prob : float
        Probability :math:`p \in [0, 0.5]` of the Pareto tail; 0 switches it off.
    tail_alpha : float
        Pareto index :math:`\alpha > 1`; validated even when :math:`p` = 0.
    freq_sev_dependence : float
        :math:`\rho`, finite, with :math:`\rho > -1/\varphi`; the configuration
        restricts the knob further (§10.1).
    frailty_var : float
        :math:`\varphi \ge 0`, the knob of the counts (a positive subnormal is
        raised to `MIN_FRAILTY_VAR`).

    Returns
    -------
    claim_policy : numpy.ndarray
        int64 array of length :math:`M`: the position ``0 .. n - 1`` of the
        policy of each claim, non-decreasing (``np.repeat(np.arange(n),
        claim_count)``).
    amount : numpy.ndarray
        float64 array of length :math:`M`, finite and strictly positive. The
        claims of the first ``m`` policies are the first rows and do not depend
        on the later policies (prefix stability).

    Raises
    ------
    TypeError
        If `seed` is not an integer, an array is not numeric (`claim_count` not
        integer), `family` is not a str, or a number is not a real number.
    ValueError
        If `seed` is out of range, a parameter is outside its range, the arrays
        are not one-dimensional of equal length, `mu0` is not finite and
        positive, a count is negative, `theta` does not match `frailty_var` and
        `freq_sev_dependence` as described above, or an amount is not finite
        and positive (not reachable with valid knobs).

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.claims import sample_claim_amounts
    >>> mu0 = np.array([1000.0, 2000.0, 500.0])
    >>> policy, amount = sample_claim_amounts(
    ...     0, mu0, [2, 0, 1], None, family="gamma", tail_prob=0.05, tail_alpha=2.5,
    ...     freq_sev_dependence=0.0, frailty_var=0.0)
    >>> policy.tolist(), amount.dtype, bool((amount > 0).all())
    ([0, 0, 2], dtype('float64'), True)
    >>> first, first_amount = sample_claim_amounts(
    ...     0, mu0[:1], [2], None, family="gamma", tail_prob=0.05, tail_alpha=2.5,
    ...     freq_sev_dependence=0.0, frailty_var=0.0)
    >>> bool((first_amount == amount[:2]).all())  # prefix-stable
    True
    """
    name = _family(family)
    p = _tail_prob(tail_prob)
    alpha = _tail_alpha(tail_alpha)
    phi = _used_frailty_variance(_frailty_variance(frailty_var))
    rho = _exponent(freq_sev_dependence, "freq_sev_dependence", phi)
    base = _positive_vector(mu0, "mu0")
    counts = _count_vector(claim_count, "claim_count")
    if counts.shape != base.shape:
        raise ValueError(f"claim_count has length {counts.size} but mu0 has length {base.size}")
    frailty = _frailty_values(theta, base.size, phi, rho)
    stream = sample_stream(seed, "amounts")
    claim_policy = np.repeat(np.arange(base.size, dtype=np.int64), counts)
    keys = stream.integers(0, _KEY_RANGE, size=claim_policy.size, dtype=np.int64)
    size = _claim_size(keys_to_uniforms(keys), name, p, alpha)
    # Overflow, 0^rho and the like are reported by the check below, not as warnings.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        amount = base[claim_policy] * size
        if frailty is not None and rho != 0.0:
            amount *= np.power(frailty[claim_policy], rho) / _theta_moment(phi, rho)
    valid = np.isfinite(amount) & (amount > 0.0)
    if not valid.all():
        bad = np.flatnonzero(~valid)
        first = int(bad[0])
        raise ValueError(
            f"{bad.size} of {amount.size} claim amounts are not finite and strictly positive "
            f"(first: claim {first} of the policy at position {int(claim_policy[first])}, "
            f"amount {float(amount[first])!r}); mu0, theta or the knobs are far outside "
            "their range"
        )
    return claim_policy, amount
