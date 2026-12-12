"""Numerical building blocks of the truth components (internal).

Three things live here:

* `WorldError`, raised when a quantity that must be standardised or solved for
  is degenerate on the reference sample;
* moments with a guard against a (near) zero standard deviation;
* `solve_centred`, the only least-squares solver of the package.

Least squares
-------------
Every design is built full rank by construction by its caller. The solver
centres every column on the reference sample (which makes it orthogonal to the
intercept), scales it to unit root mean square, and factorises ``[design |
targets]`` with one Householder QR (LAPACK ``geqrf``); the coefficients come
from a triangular solve. There is no rank truncation: a zero pivot or a
condition number above `MAX_CONDITION` raises `WorldError`. The condition
number is the 2-norm one of the centred, scaled design including the intercept.

LAPACK implementations differ in the last bits. With a condition number
``kappa`` the fitted function differs by about ``1e-16 * kappa**2`` at worst.
The designs that occur have ``kappa`` below 25 (measured over many worlds and
knob settings), which keeps the truth inside the ``rtol = 1e-10``
reproducibility budget with a wide margin; `MAX_CONDITION` is a guard against
degenerate designs, not a reproducibility bound.
"""

import math
from collections.abc import Sequence
from typing import Final, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy import linalg

__all__ = [
    "MAX_CONDITION",
    "MIN_RELATIVE_SD",
    "MIN_RESIDUAL_SHARE",
    "SATURATION",
    "FloatArray",
    "IndexArray",
    "IntArray",
    "WorldError",
    "frozen",
    "moments",
    "residual_scale",
    "saturate",
    "solve_centred",
    "spread",
]

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]
IndexArray: TypeAlias = NDArray[np.intp]

MAX_CONDITION: Final[float] = 1e4
"""Largest accepted 2-norm condition number of a centred, scaled design."""

MIN_RELATIVE_SD: Final[float] = 1e-4
"""Smallest accepted sd of a summand on R, relative to the scale of its values."""

MIN_RESIDUAL_SHARE: Final[float] = 1e-6
"""Smallest accepted share of a summand's variance that survives a residualisation."""

SATURATION: Final[float] = 3.0
"""Limit of a saturated standardised summand, in standard deviations (D-027)."""

_REPORT: Final = (
    "This cannot happen with the default reference sample of 200,000 policies unless the "
    "world is degenerate; please report it with the knobs and dgp_seed."
)


class WorldError(RuntimeError):
    """A world cannot be built: a quantity is degenerate on the reference sample.

    Raised instead of dividing by a (near) zero standard deviation or solving an
    ill-conditioned least-squares problem. With the default reference sample
    this is an internal error, not a user error.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.components import WorldError
    >>> from insbench.components._numerics import spread
    >>> try:
    ...     spread(np.ones(5), scale=1.0, what="a constant")
    ... except WorldError as error:
    ...     print(str(error).split(":")[0])
    a constant has (near) zero variance on the reference sample
    """


def frozen(values: object) -> FloatArray:
    """Return a read-only float64 copy of `values`."""
    array = np.array(values, dtype=np.float64)
    array.setflags(write=False)
    return array


def saturate(values: FloatArray, limit: float = SATURATION) -> FloatArray:
    r"""Return ``limit * tanh(values / limit)``: smooth, odd, increasing, bounded by `limit`.

    Every standardised summand of the ``nonlin`` and ``inter`` components
    passes through this function before it is weighted (D-027). It is close to
    the identity for the bulk of a standardised quantity (a value of 1 becomes
    0.96 with the default limit) and bounds the rare extremes, so a handful of
    policies at the edge of the feature space cannot carry most of the signal.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.components._numerics import saturate
    >>> saturate(np.array([-50.0, 0.0, 1.0, 50.0])).round(3).tolist()
    [-3.0, 0.0, 0.965, 3.0]
    """
    return np.asarray(limit * np.tanh(values / limit), dtype=np.float64)


def moments(values: FloatArray) -> tuple[float, float]:
    """Return the mean and the population standard deviation (ddof = 0)."""
    mean = float(np.mean(values))
    deviation = values - mean
    return mean, math.sqrt(float(np.mean(deviation * deviation)))


def spread(values: FloatArray, *, scale: float, what: str) -> tuple[float, float]:
    """Return mean and sd of `values`, refusing a (near) zero sd.

    Parameters
    ----------
    values : numpy.ndarray
        Values on the reference sample.
    scale : float
        Natural size of the values (for example the largest coefficient of a
        spline). The sd must exceed ``MIN_RELATIVE_SD * scale``.
    what : str
        Name of the quantity, for the error message.

    Returns
    -------
    mean, sd : float
        Moments on the reference sample.

    Raises
    ------
    WorldError
        If the moments are not finite or the sd is too small to divide by.
    """
    mean, sd = moments(values)
    if not (math.isfinite(mean) and math.isfinite(sd)) or not sd > MIN_RELATIVE_SD * scale:
        raise WorldError(
            f"{what} has (near) zero variance on the reference sample: sd {sd!r} against a "
            f"scale of {scale!r}. {_REPORT}"
        )
    return mean, sd


def residual_scale(residual: FloatArray, total_sd: float, *, what: str) -> tuple[float, float]:
    """Return mean and sd of a least-squares residual, refusing a vanishing one.

    Parameters
    ----------
    residual : numpy.ndarray
        Residual on the reference sample.
    total_sd : float
        Standard deviation of the quantity before it was residualised.
    what : str
        Name of the quantity, for the error message.

    Returns
    -------
    mean, sd : float
        Moments of the residual.

    Raises
    ------
    WorldError
        If less than `MIN_RESIDUAL_SHARE` of the variance survives.
    """
    mean, sd = moments(residual)
    if not math.isfinite(sd) or not sd * sd > MIN_RESIDUAL_SHARE * total_sd * total_sd:
        raise WorldError(
            f"{what} is (almost) reproduced by the functions it is orthogonalised against: "
            f"residual sd {sd!r} of {total_sd!r}. {_REPORT}"
        )
    return mean, sd


def solve_centred(
    work: FloatArray, labels: Sequence[str], *, what: str
) -> tuple[FloatArray, FloatArray, float]:
    """Least squares of targets on an intercept and the given columns.

    Parameters
    ----------
    work : numpy.ndarray
        Fortran-ordered float64 array of shape ``(n, p + k)``: ``p`` design
        columns (without the intercept) followed by ``k`` targets. It is used
        as workspace and holds garbage afterwards.
    labels : sequence of str
        Names of the ``p`` design columns, for error messages.
    what : str
        Name of the problem, for error messages.

    Returns
    -------
    coef : numpy.ndarray
        Shape ``(p, k)``: coefficients of the columns as they were passed in
        (not centred, not scaled).
    intercept : numpy.ndarray
        Shape ``(k,)``. ``intercept + columns.dot(coef)`` is the fit.
    condition : float
        2-norm condition number of the centred, scaled design with intercept.

    Raises
    ------
    WorldError
        If a column is constant on the reference sample, the design is rank
        deficient, or its condition number exceeds `MAX_CONDITION`.
    """
    n, total = work.shape
    p = len(labels)
    if not (work.flags.f_contiguous and work.dtype == np.float64 and 0 < p < total):
        raise ValueError("work must be a Fortran-ordered float64 array of columns and targets")
    if n <= total:
        raise WorldError(
            f"{what}: the reference sample has {n} policies, too few for {total} columns"
        )
    means = np.empty(total, dtype=np.float64)
    rms = np.empty(p, dtype=np.float64)
    for j in range(total):  # a loop over columns, not over policies
        column = work[:, j]
        means[j] = float(np.mean(column))
        column -= means[j]
        if j < p:
            rms[j] = math.sqrt(float(np.mean(column * column)))
            if not (math.isfinite(rms[j]) and rms[j] > 1e-12 * abs(means[j])):
                raise WorldError(
                    f"{what}: column {labels[j]!r} is constant on the reference sample. {_REPORT}"
                )
            column /= rms[j]
    _, triangle = linalg.qr(work, mode="raw", overwrite_a=True, check_finite=False)
    upper = np.asarray(triangle, dtype=np.float64)
    r11 = upper[:p, :p]
    # The intercept is orthogonal to the centred columns and has unit root mean square.
    singular = np.asarray(np.linalg.svd(r11, compute_uv=False), dtype=np.float64) / math.sqrt(n)
    smallest = min(1.0, float(np.min(singular)))
    largest = max(1.0, float(np.max(singular)))
    condition = largest / smallest if smallest > 0.0 else math.inf
    if not (math.isfinite(condition) and condition <= MAX_CONDITION):
        raise WorldError(
            f"{what}: the design is ill-conditioned on the reference sample (condition number "
            f"{condition:.3g}, limit {MAX_CONDITION:g}). {_REPORT}"
        )
    scaled = np.asarray(
        linalg.solve_triangular(r11, upper[:p, p:], lower=False, check_finite=False),
        dtype=np.float64,
    )
    coef = scaled / rms[:, None]
    intercept = means[p:] - means[:p].dot(coef)
    return coef, np.asarray(intercept, dtype=np.float64), condition
