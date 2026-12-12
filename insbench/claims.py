r"""Claim counts: unobserved heterogeneity and the Poisson draw (spec §5.5).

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
"""

import math
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from insbench.rng import sample_stream

__all__ = ["MAX_EXPECTED_CLAIMS", "MIN_FRAILTY_VAR", "sample_claim_counts"]

MAX_EXPECTED_CLAIMS: Final[float] = 1e18
"""Largest Poisson mean per policy that can be sampled (numpy stops near ``9.2e18``)."""

MIN_FRAILTY_VAR: Final[float] = float(np.finfo(np.float64).tiny)
"""Smallest frailty variance used in the gamma draw; a positive ``frailty_var`` below it
(a subnormal float) is raised to it, which keeps the shape ``1 / frailty_var`` finite."""


def _positive_vector(values: ArrayLike, name: str) -> NDArray[np.float64]:
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be an array of real numbers: {error}") from None
    if array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be an array of real numbers, got dtype {array.dtype}")
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
    out = np.asarray(array, dtype=np.float64)
    if not (np.isfinite(out).all() and (out > 0.0).all()):
        bad = np.flatnonzero(~(np.isfinite(out) & (out > 0.0)))
        raise ValueError(
            f"{name} must be finite and strictly positive: {bad.size} of {out.size} values are "
            f"not (first at index {int(bad[0])}: {float(out[bad[0]])!r})"
        )
    return out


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
    if isinstance(frailty_var, bool | np.bool_) or not isinstance(
        frailty_var, int | float | np.integer | np.floating
    ):
        raise TypeError(f"frailty_var must be a real number, got {type(frailty_var).__name__}")
    phi = float(frailty_var)
    if not (math.isfinite(phi) and phi >= 0.0):
        raise ValueError(f"frailty_var must be finite and >= 0, got {frailty_var!r}")
    rate = _positive_vector(lambda_true, "lambda_true")
    years = _positive_vector(exposure, "exposure")
    if years.shape != rate.shape:
        raise ValueError(f"exposure has length {years.size} but lambda_true has length {rate.size}")
    # Create both streams first: an invalid seed fails before anything is drawn.
    claims = sample_stream(seed, "claims")
    expected = years * rate
    if phi > 0.0:
        # A subnormal variance would make the shape 1 / phi infinite; below the smallest
        # normal float the frailty is 1 to double precision anyway.
        phi = max(phi, MIN_FRAILTY_VAR)
        theta = sample_stream(seed, "frailty").gamma(1.0 / phi, phi, rate.size)
        expected *= theta
    largest = float(np.max(expected)) if expected.size else 0.0
    if not largest <= MAX_EXPECTED_CLAIMS:
        raise ValueError(
            f"the expected number of claims of a policy is {largest:.3g}, above "
            f"the largest value that can be sampled ({MAX_EXPECTED_CLAIMS:g}); lambda_true is "
            "far outside the range of a claim frequency"
        )
    return np.asarray(claims.poisson(expected), dtype=np.int64)
