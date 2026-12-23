"""Numerical building blocks of the truth components (internal).

What lives here:

* `WorldError`, raised when a quantity that must be standardised or solved for
  is degenerate on the reference sample;
* moments with a guard against a (near) zero standard deviation;
* `solve_centred`, the only least-squares solver of the package;
* the targets of the truth (`TARGETS`), those of the components ``lin``,
  ``nonlin`` and ``inter`` (`COMPONENT_TARGETS`, with the drift world) and the
  stream root of a component for a target (`stream_root`);
* the components in the order in which `combine` adds them (`COMBINE_ORDER`)
  and their weights (`combine_weights`);
* the overflow guard of a log-linear truth (`LOG_CLIP`, `MIN_NORMAL`,
  `guarded_exp`), the log of a weighted mean of exponentials without overflow
  (`log_mean_exp`), and `plain` and `freeze` for the summaries a world stores.
  They are shared by the frequency (`insbench.world`) and the severity
  (`insbench.severity`).

Targets
-------
The frequency and the severity are built by the same component code (spec
§10.3, §12.6). A component of the severity draws its parameters from the world
streams ``sev_lin``, ``sev_nonlin``, ``sev_inter``, ``sev_highcard`` and
``sev_spatial`` instead of ``lin``, ``nonlin``, ``inter``, ``highcard`` and
``spatial``, with the same sub-streams; ``lin`` and ``nonlin`` have the
severity directions (`insbench.components.lin.LINEAR_SIGNS`,
`insbench.components.nonlin.TARGET_SHAPES`), and the vehicle-model and
postcode components have no direction (D-108).

The concept-drift world of spec §12.8 (D-104) rebuilds ``lin``, ``nonlin``
and ``inter`` with the component target ``"drift"`` (`DRIFT_TARGET`): the
frequency's signs, anchors and shapes, drawn from the world streams
``drift_lin``, ``drift_nonlin`` and ``drift_inter``. It is not a target of the
truth: the vehicle-model and postcode components are shared by both ends of
the drift, so they accept only `TARGETS`, and `stream_root` has no drift root
for them.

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
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy import linalg

from insbench.config import Knobs

__all__ = [
    "COMBINE_ORDER",
    "COMPONENT_TARGETS",
    "DRIFT_COMPONENTS",
    "DRIFT_TARGET",
    "HIGH_CARDINALITY_COMPONENTS",
    "LOG_CLIP",
    "MAX_CONDITION",
    "MIN_NORMAL",
    "MIN_RELATIVE_SD",
    "MIN_RESIDUAL_SHARE",
    "SATURATION",
    "TARGETS",
    "FloatArray",
    "IndexArray",
    "IntArray",
    "WorldError",
    "check_target",
    "combine",
    "combine_weights",
    "freeze",
    "frozen",
    "guarded_exp",
    "log_mean_exp",
    "moments",
    "plain",
    "residual_scale",
    "saturate",
    "solve_centred",
    "spread",
    "stream_root",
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

TARGETS: Final[tuple[str, ...]] = ("frequency", "severity")
"""Targets of the truth that the components are built for (spec §5 and §10.3)."""

DRIFT_TARGET: Final[str] = "drift"
"""Component target of the concept-drift world (spec §12.8): the frequency's directions."""

COMPONENT_TARGETS: Final[tuple[str, ...]] = (*TARGETS, DRIFT_TARGET)
"""Targets that the components ``lin``, ``nonlin`` and ``inter`` accept (spec §12.8)."""

DRIFT_COMPONENTS: Final[tuple[str, ...]] = ("lin", "nonlin", "inter")
"""The components that the drift world rebuilds; the high-cardinality ones are shared."""

HIGH_CARDINALITY_COMPONENTS: Final[tuple[str, str]] = ("vehicle_model", "postcode")
"""The components of the high-cardinality columns, in combine order (spec §12.4-§12.6)."""

COMBINE_ORDER: Final[tuple[str, ...]] = ("lin", "nonlin", "inter", *HIGH_CARDINALITY_COMPONENTS)
r"""The components :math:`\mathcal C` in the order in which `combine` adds them (spec §12.6)."""

LOG_CLIP: Final[float] = 300.0
r"""Bound on the scaled predictor :math:`|s\, \tilde\eta|` of a log-linear truth (spec §5.5)."""

MIN_NORMAL: Final[float] = float(np.finfo(np.float64).tiny)
"""The smallest positive normal float64 (about ``2.2e-308``), the floor of `guarded_exp`."""

_REPORT: Final = (
    "This cannot happen with the default reference sample of 200,000 policies unless the "
    "world is degenerate; please report it with the knobs and dgp_seed."
)


class WorldError(RuntimeError):
    """A world cannot be built: a quantity is degenerate on the reference sample.

    `insbench.make_task` raises it instead of dividing by a (near) zero
    standard deviation or solving an ill-conditioned least-squares problem.
    The knobs and ``dgp_seed`` alone decide it: another ``n_policies`` or
    ``seed`` raises it again, another ``dgp_seed`` gives another world. It is
    not expected at the level presets.

    Examples
    --------
    A loop over worlds with unusual knobs can skip a world that cannot be
    built:

    >>> from insbench import WorldError, make_task
    >>> tasks = []
    >>> for dgp_seed in range(2):
    ...     try:
    ...         task = make_task(
    ...             0, n_policies=100, dgp_seed=dgp_seed, overrides={"signal_strength": 1.5}
    ...         )
    ...     except WorldError as error:
    ...         print(f"no world for dgp_seed {dgp_seed}: {error}")
    ...     else:
    ...         tasks.append(task)
    >>> [task.dgp_seed for task in tasks]
    [0, 1]
    """


def check_target(target: object, *, drift: bool = False) -> str:
    """Validate the target of a component and return it.

    Parameters
    ----------
    target : object
        ``"frequency"`` or ``"severity"`` (`TARGETS`); also ``"drift"``
        (`DRIFT_TARGET`) if `drift` is true.
    drift : bool, default False
        Whether the drift world's target is accepted: true for ``lin``,
        ``nonlin`` and ``inter`` (`COMPONENT_TARGETS`), false for the shared
        high-cardinality components.

    Returns
    -------
    str
        The target as a plain ``str``.

    Raises
    ------
    TypeError
        If `target` is not a ``str``.
    ValueError
        If `target` is not one of the accepted targets.

    Examples
    --------
    >>> from insbench.components._numerics import check_target
    >>> check_target("severity"), check_target("drift", drift=True)
    ('severity', 'drift')
    >>> check_target("drift")
    Traceback (most recent call last):
    ...
    ValueError: target must be 'frequency' or 'severity', got 'drift'
    """
    if not isinstance(target, str):
        raise TypeError(f"target must be a str, got {type(target).__name__}")
    if drift:
        if target not in COMPONENT_TARGETS:
            raise ValueError(f"target must be 'frequency', 'severity' or 'drift', got {target!r}")
    elif target not in TARGETS:
        raise ValueError(f"target must be 'frequency' or 'severity', got {target!r}")
    return str(target)


def stream_root(component: str, target: str) -> str:
    """Return the world stream root of a component for a target (spec §10.2, §12.2).

    Parameters
    ----------
    component : str
        The root of the component's frequency streams: ``"lin"``,
        ``"nonlin"``, ``"inter"``, ``"highcard"`` (the ``vehicle_model``
        component) or ``"spatial"`` (the ``postcode`` component).
    target : str
        ``"frequency"``, ``"severity"`` or, for ``lin``, ``nonlin`` and
        ``inter`` only (`DRIFT_COMPONENTS`), ``"drift"``.

    Returns
    -------
    str
        `component` for the frequency, ``"sev_" + component`` for the severity
        and ``"drift_" + component`` for the drift world (spec §12.8).

    Raises
    ------
    ValueError
        If `target` is invalid, or ``"drift"`` for a component that the drift
        world shares with the base world.

    Examples
    --------
    >>> from insbench.components._numerics import stream_root
    >>> stream_root("nonlin", "frequency"), stream_root("nonlin", "severity")
    ('nonlin', 'sev_nonlin')
    >>> stream_root("highcard", "severity"), stream_root("spatial", "severity")
    ('sev_highcard', 'sev_spatial')
    >>> stream_root("inter", "drift")
    'drift_inter'
    """
    target = check_target(target, drift=True)
    if target == "frequency":
        return component
    if target == "severity":
        return f"sev_{component}"
    if component not in DRIFT_COMPONENTS:
        raise ValueError(
            f"the drift world has no streams for {component!r}: only {DRIFT_COMPONENTS} are "
            f"rebuilt, the high-cardinality components are shared (spec §12.8)"
        )
    return f"drift_{component}"


def combine_weights(knobs: Knobs) -> dict[str, float]:
    """Return the nominal weight of every component, in `COMBINE_ORDER` (spec §12.6).

    Parameters
    ----------
    knobs : insbench.config.Knobs
        Resolved knobs.

    Returns
    -------
    dict of str to float
        ``lin``, ``nonlin`` and ``inter`` from the knob ``weights``, then
        ``vehicle_model`` (``vehicle_model_weight``) and ``postcode``
        (``postcode_weight``). The frequency and the severity use the same
        weights (D-108).

    Examples
    --------
    >>> from insbench.components._numerics import combine_weights
    >>> from insbench.config import resolve_knobs
    >>> combine_weights(resolve_knobs(2))
    {'lin': 0.3, 'nonlin': 0.3, 'inter': 0.4, 'vehicle_model': 0.0, 'postcode': 0.0}
    """
    values = (*knobs.weights, knobs.vehicle_model_weight, knobs.postcode_weight)
    return dict(zip(COMBINE_ORDER, (float(value) for value in values), strict=True))


def combine(parts: Mapping[str, FloatArray], weights: Mapping[str, float]) -> FloatArray:
    r"""Return the linear predictor :math:`\eta = \sum_k \sqrt{w_k}\, z_k` (spec §5.5, §12.6).

    Parameters
    ----------
    parts : mapping of str to numpy.ndarray
        The components that are present, in `COMBINE_ORDER` (``lin``,
        ``nonlin``, ``inter``, ``vehicle_model``, ``postcode``); the terms
        are added in this order. Floating-point addition is not associative:
        the two high-cardinality parts come last, so without them the sum is
        that of v0.2, bit for bit.
    weights : mapping of str to float
        The weight of every component in `parts` (`combine_weights`).

    Returns
    -------
    numpy.ndarray
        The weighted sum.

    Raises
    ------
    ValueError
        If `parts` is empty.
    """
    total: FloatArray | None = None
    for name, part in parts.items():
        term = math.sqrt(weights[name]) * part
        total = term if total is None else total + term
    if total is None:
        raise ValueError("a world needs at least one component with a positive weight")
    return total


def guarded_exp(intercept: float, scaled: FloatArray) -> FloatArray:
    r"""Return ``max(exp(intercept + clip(scaled, -LOG_CLIP, LOG_CLIP)), MIN_NORMAL)``.

    The overflow guard of spec §5.5, shared by the frequency
    (:math:`\lambda`, intercept :math:`\beta_0`) and the severity
    (:math:`\mu^0`, intercept :math:`\gamma_0`): the result is finite and
    strictly positive for every finite intercept below about 400.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.components._numerics import guarded_exp
    >>> guarded_exp(0.0, np.array([0.0, 1e6, -1e6])) > 0
    array([ True,  True,  True])
    """
    log_value = intercept + np.clip(scaled, -LOG_CLIP, LOG_CLIP)
    with np.errstate(under="ignore"):  # an underflow is what the floor is for
        value = np.exp(log_value)
    return np.asarray(np.maximum(value, MIN_NORMAL), dtype=np.float64)


def log_mean_exp(scaled: FloatArray, weights: FloatArray) -> float:
    """Return ``log(sum(weights * exp(scaled)) / sum(weights))`` without overflow.

    The exponentials are shifted by the largest value of `scaled`, so the sum
    neither overflows nor (at the peak) underflows. This is how the intercepts
    of the frequency and the severity are calibrated (spec §5.5, §10.3).

    Parameters
    ----------
    scaled : numpy.ndarray
        Finite values.
    weights : numpy.ndarray
        Non-negative weights with a positive sum, same shape.

    Returns
    -------
    float
        The log of the weighted mean of ``exp(scaled)``.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.components._numerics import log_mean_exp
    >>> round(log_mean_exp(np.array([1000.0, 1000.0]), np.array([1.0, 3.0])), 12)
    1000.0
    """
    peak = float(np.max(scaled))
    total = float(weights.sum())
    with np.errstate(under="ignore"):  # terms far below the peak may underflow to zero
        relative = np.exp(scaled - peak)
        weighted = float(np.sum(weights * relative))
    return peak + math.log(weighted / total)


def plain(value: Any) -> Any:
    """Copy nested mappings and sequences into plain dicts and lists (inverse: `freeze`)."""
    if isinstance(value, Mapping):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [plain(item) for item in value]
    return value


def freeze(value: Any) -> Any:
    """Return a read-only version of plain nested dicts and lists (inverse: `plain`).

    Dicts become ``MappingProxyType`` over a private dict and lists become tuples, at
    every depth; other values are returned as they are. `plain` turns the result back
    into equal plain dicts and lists.
    """
    if isinstance(value, dict):
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(freeze(item) for item in value)
    return value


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
