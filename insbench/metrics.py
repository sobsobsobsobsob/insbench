"""Oracle-relative evaluation of frequency predictions (spec §8).

A model is judged by how far its predicted annual claim frequency ``pred`` is
from the true frequency ``lam`` of every policy, not only by the noisy observed
counts. Everything here is a pure function of arrays: no random numbers, no
knowledge of worlds. `evaluate` is the entry point used by ``Task.evaluate``:
it validates the prediction and returns a `Report`. The other functions compute
one metric each and check shapes only.

Metrics
-------
* **Excess** (`excess_deviance`): the expected Poisson deviance of the
  prediction above that of the oracle, per unit of exposure,
  ``sum(2 e [lam log(lam / pred) - lam + pred]) / sum(e)``. It is the mean of the
  observed-deviance difference over any distribution of the counts with mean
  ``e * lam`` (the Poisson deviance is a Bregman divergence), so it carries no
  noise from the claims. It is non-negative and zero only for the oracle.
* **Score** (`score`): ``1 - Excess(pred) / Excess(c*)`` where ``c*`` is the
  best constant (`best_constant`): 1 for the oracle, 0 for ``c*``, negative
  for a prediction worse than the best constant (D-017).
* **Observed deviance** (`observed_deviance`): the mean Poisson deviance of the
  observed counts, which is what a practitioner without the truth would see.
* **Gini** (`gini`): twice the area between the concentration curve of a
  ranking and the diagonal. The curve has cumulative exposure on the x-axis and
  cumulative expected claims ``e * lam`` on the y-axis, policies sorted by
  decreasing score, tied scores merged into one segment. The ranking by the
  truth maximises it, so ``gini_ratio <= 1`` (D-019).
* **Calibration** (`calibration`): ``sum(e * pred) / sum(e * lam)`` overall and
  within deciles of the prediction.

Degenerate cases
----------------
Undefined quantities are reported as ``NaN``, never as an infinity, and become
``None`` in `Report.to_dict`:

* the Score when ``Excess(c*) = 0``, that is when all true frequencies are equal
  (for instance a one-policy dataset): the best constant is then the oracle, so
  there is nothing to normalise by;
* ``gini_ratio`` when the Gini of the oracle is not positive (the same
  situation: no ranking can separate equal risks);
* the calibration ratio of a decile that contains no policy, which happens when
  there are fewer distinct predictions than deciles (a tied group is never
  split) or fewer policies than deciles.

True frequencies and exposures must be strictly positive, so a decile that
contains a policy always has positive expected claims. Predictions so extreme
that a metric over- or underflows float64 (beyond about 1e±300) are rejected
by `evaluate` with a ``ValueError`` instead of producing an infinite metric.

Numerical notes
---------------
* The deviance ``y log(y / mu) - y + mu`` cancels catastrophically when ``mu``
  is close to ``y`` if evaluated as written: the result is of order
  ``(mu - y)**2 / y`` while the terms are of order ``y``. `poisson_deviance`
  switches to a series in ``(mu - y) / (mu + y)`` there. Its relative error is
  about 1e-15 for every ratio ``mu / y``; it is exactly zero for ``mu == y``
  and never negative, so the Excess of the oracle is exactly 0.
* Rankings use a stable sort and tied values are merged, so no result depends
  on how a sorting routine breaks ties. Totals are summed pairwise; the vertices
  of the concentration curve and the decile edges come from cumulative sums.
  Results on different platforms can differ only in the last bits (rounding of
  ``log`` and of sums), far below the 1e-10 tolerance of the project.
* Cost: two sorts of the data; about 0.2 s and 120 MB for a million policies.
"""

import math
from dataclasses import dataclass, fields
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pandas as pd

__all__ = [
    "Calibration",
    "Report",
    "best_constant",
    "calibration",
    "evaluate",
    "excess_deviance",
    "gini",
    "observed_deviance",
    "poisson_deviance",
    "score",
]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.intp]

_N_DECILES: Final[int] = 10
# Decile edges are lowered by this share of the total exposure, so that rounding
# in the cumulative sums cannot move a policy that sits exactly on an edge (as
# happens with equal exposures) into the decile below.
_EDGE_TOLERANCE: Final[float] = 1e-9

# The series branch of the deviance is used for r**2 <= _NEAR with
# r = (mu - y) / (mu + y), i.e. for mu / y in [2/3, 3/2].
_NEAR: Final[float] = 0.04
# Coefficients 1/3, 1/5, ... of S(t) = sum_k t**k / (2k + 3). The first omitted
# term is below 1e-17 relative to the result for t <= _NEAR.
_SERIES: Final[tuple[float, ...]] = tuple(1.0 / (2 * k + 3) for k in range(11))
# Smallest normal float64: a quotient below it is subnormal and has lost precision.
_TINY: Final[float] = float(np.finfo(np.float64).tiny)

_REAL_OBJECT_KINDS: Final[frozenset[str]] = frozenset(
    {"floating", "integer", "mixed-integer-float", "decimal"}
)


# --- result objects ------------------------------------------------------------------


def _plain(value: float) -> float | None:
    """Return a JSON-ready float: ``None`` for an undefined (NaN) value."""
    return None if math.isnan(value) else float(value)


def _key(obj: Any) -> tuple[Any, ...]:
    """Comparison key of a result object: its fields, with NaN replaced by ``None``."""
    key: list[Any] = []
    for field in fields(obj):
        value = getattr(obj, field.name)
        if isinstance(value, float):
            key.append(_plain(value))
        elif isinstance(value, tuple):
            key.append(tuple(_plain(item) for item in value))
        elif isinstance(value, Calibration):
            key.append(_key(value))
        else:
            key.append(value)
    return tuple(key)


@dataclass(frozen=True, eq=False)
class Calibration:
    """Ratio of predicted to expected claims, overall and by decile of the prediction.

    A ratio is ``sum(e * pred) / sum(e * lambda_true)`` over a set of policies:
    above 1 the model over-predicts there, below 1 it under-predicts.

    Deciles are defined by exposure-weighted quantiles of the prediction. A
    policy belongs to decile ``k`` (counting from 0) when the share of exposure
    held by policies with a *strictly smaller* prediction lies in
    ``[k / 10, (k + 1) / 10)``. Policies with equal predictions therefore always
    share a decile, which then holds more than a tenth of the exposure, and the
    deciles it covers stay empty. With equal exposures and distinct predictions
    every decile holds a tenth of the policies. (The edges are compared with a
    tolerance of 1e-9 of the total exposure, so that rounding cannot move a
    policy lying exactly on an edge.)

    Attributes
    ----------
    overall : float
        Ratio over all policies.
    by_decile : tuple of float
        Ten ratios, from the lowest to the highest predictions. ``NaN`` for a
        decile without policies.
    exposure_share : tuple of float
        Share of the total exposure in each decile (0 for an empty decile); the
        ten values sum to 1. About 0.1 each unless predictions are tied.
    max_abs_log_ratio : float
        Largest ``|log(ratio)|`` over the non-empty deciles: 0 for a prediction
        that is calibrated in every decile.

    Notes
    -----
    Two objects compare equal when all their fields are equal, with an
    undefined value (``NaN``) equal to itself. Instances are immutable and not
    hashable.

    Examples
    --------
    >>> from insbench.metrics import calibration
    >>> cal = calibration([0.05, 0.05, 0.3], lambda_true=[0.04, 0.08, 0.2],
    ...                   exposure=[1.0, 1.0, 0.5])
    >>> round(cal.overall, 4)
    1.1364
    >>> [round(ratio, 4) for ratio in cal.by_decile]
    [0.8333, nan, nan, nan, nan, nan, nan, nan, 1.5, nan]
    >>> [round(share, 4) for share in cal.exposure_share]
    [0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0]

    The first two policies have the same prediction and hold 80 % of the
    exposure: they share the first decile and leave the next seven empty.
    """

    overall: float
    by_decile: tuple[float, ...]
    exposure_share: tuple[float, ...]
    max_abs_log_ratio: float

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Calibration):
            return NotImplemented
        return _key(self) == _key(other)

    def to_dict(self) -> dict[str, Any]:
        """Return the fields as JSON-ready Python types.

        Returns
        -------
        dict
            ``overall`` and ``max_abs_log_ratio`` as floats, ``by_decile`` and
            ``exposure_share`` as lists of ten floats; the ratio of an empty
            decile is ``None``.

        Examples
        --------
        >>> from insbench.metrics import calibration
        >>> cal = calibration([0.1, 0.1], lambda_true=[0.1, 0.1], exposure=[1.0, 1.0])
        >>> cal.to_dict()["by_decile"][:2]
        [1.0, None]
        """
        return {
            "overall": _plain(self.overall),
            "by_decile": [_plain(ratio) for ratio in self.by_decile],
            "exposure_share": [float(share) for share in self.exposure_share],
            "max_abs_log_ratio": _plain(self.max_abs_log_ratio),
        }


@dataclass(frozen=True, eq=False)
class Report:
    """Evaluation of predicted claim frequencies against the known truth.

    Returned by ``Task.evaluate``; ``print(report)`` shows a compact table and
    `to_dict` gives JSON-ready values. All deviances are per unit of exposure
    (per policy-year).

    Attributes
    ----------
    score : float
        ``1 - excess / best_constant_excess``: 1 for the oracle, 0 for the best
        constant, negative for a prediction worse than the best constant.
        ``NaN`` (undefined) when all true frequencies are equal.
    excess : float
        Expected Poisson deviance of the prediction above that of the oracle;
        non-negative, 0 only for the oracle. Free of claim noise.
    best_constant_excess : float
        The same for the constant prediction `best_constant`; the yardstick of
        `score`.
    best_constant : float
        ``c* = sum(e * lambda_true) / sum(e)``, the constant with the smallest
        excess, which is also the true mean frequency of the evaluated policies.
    observed_deviance : float
        Mean Poisson deviance of the observed claim counts under the
        prediction, ``sum(d(N, e * pred)) / sum(e)``.
    oracle_observed_deviance : float
        The same under the true frequency. Its expectation is below that of
        `observed_deviance` by exactly `excess`.
    gini : float
        Gini coefficient of the ranking induced by the prediction (see
        `insbench.metrics.gini`); negative for a ranking worse than random.
    oracle_gini : float
        Gini coefficient of the ranking by the true frequency, the largest
        attainable value.
    gini_ratio : float
        ``gini / oracle_gini``, at most 1 up to rounding. ``NaN`` (undefined)
        when `oracle_gini` is not positive, that is when all true frequencies
        are equal (or differ only in their last bits).
    calibration : Calibration
        Predicted over expected claims, overall and by decile of the prediction.
    n_policies : int
        Number of evaluated policies.
    n_claims : int
        Number of observed claims.
    total_exposure : float
        Sum of the exposures, in years.

    Notes
    -----
    Two reports compare equal when all their fields are equal, with an
    undefined value (``NaN``) equal to itself; this is the same as comparing
    their `to_dict` results. Reports are immutable and not hashable.

    Examples
    --------
    >>> from insbench.metrics import evaluate
    >>> report = evaluate(
    ...     [0.07, 0.12, 0.12, 0.31],
    ...     lambda_true=[0.05, 0.10, 0.15, 0.30],
    ...     exposure=[1.0, 0.5, 1.0, 0.25],
    ...     claim_count=[0, 0, 1, 0],
    ... )
    >>> round(report.score, 4), round(report.gini_ratio, 4)
    (0.8605, 0.9091)
    >>> print(report)
    insbench report: 4 policies, 2.75 policy-years, 1 claim
    -----------------------------------------------------------------------------
    score                          0.8605    1 = oracle, 0 = best constant
    excess                         0.005507  expected deviance above the oracle
    best_constant_excess           0.039466  excess of the constant 0.118182
    observed_deviance              1.052919  mean Poisson deviance of the counts
    oracle_observed_deviance       0.888815  the same for lambda_true
    gini                           0.2797    ranking by pred_rate
    oracle_gini                    0.3077    ranking by lambda_true
    gini_ratio                     0.9091    gini / oracle_gini
    calibration.overall            1.0077    sum(e * pred) / sum(e * lambda_true)
    calibration.max_abs_log_ratio  0.3365    over the deciles below
    -----------------------------------------------------------------------------
    calibration by exposure-weighted decile of pred_rate (1 = lowest):
    decile              1     2     3     4     5     6     7     8     9    10
    by_decile       1.400     -     - 0.900     -     -     -     -     - 1.033
    exposure_share  0.364     -     - 0.545     -     -     -     -     - 0.091

    The two middle policies have the same prediction and share decile 4; the
    deciles without policies are shown as ``-``.
    """

    score: float
    excess: float
    best_constant_excess: float
    best_constant: float
    observed_deviance: float
    oracle_observed_deviance: float
    gini: float
    oracle_gini: float
    gini_ratio: float
    calibration: Calibration
    n_policies: int
    n_claims: int
    total_exposure: float

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Report):
            return NotImplemented
        return _key(self) == _key(other)

    def __str__(self) -> str:
        policies = "policy" if self.n_policies == 1 else "policies"
        claims = "claim" if self.n_claims == 1 else "claims"
        title = (
            f"insbench report: {self.n_policies:,} {policies}, "
            f"{_format_exposure(self.total_exposure)} policy-years, {self.n_claims:,} {claims}"
        )
        cal = self.calibration
        rows = [
            (
                "score",
                _format(self.score, 4),
                "undefined: all lambda_true are equal"
                if math.isnan(self.score)
                else "1 = oracle, 0 = best constant",
            ),
            (
                "excess",
                _format(self.excess, 6, tiny=True),
                "expected deviance above the oracle",
            ),
            (
                "best_constant_excess",
                _format(self.best_constant_excess, 6, tiny=True),
                f"excess of the constant {_format(self.best_constant, 6, tiny=True)}",
            ),
            (
                "observed_deviance",
                _format(self.observed_deviance, 6, tiny=True),
                "mean Poisson deviance of the counts",
            ),
            (
                "oracle_observed_deviance",
                _format(self.oracle_observed_deviance, 6, tiny=True),
                "the same for lambda_true",
            ),
            ("gini", _format(self.gini, 4), "ranking by pred_rate"),
            ("oracle_gini", _format(self.oracle_gini, 4), "ranking by lambda_true"),
            (
                "gini_ratio",
                _format(self.gini_ratio, 4),
                "undefined: oracle_gini is 0"
                if math.isnan(self.gini_ratio)
                else "gini / oracle_gini",
            ),
            (
                "calibration.overall",
                _format(cal.overall, 4),
                "sum(e * pred) / sum(e * lambda_true)",
            ),
            (
                "calibration.max_abs_log_ratio",
                _format(cal.max_abs_log_ratio, 4),
                "over the deciles below",
            ),
        ]
        body = _align_rows(rows)
        empty = [math.isnan(ratio) for ratio in cal.by_decile]
        table = _align_columns(
            [
                ["decile", *(str(k + 1) for k in range(len(cal.by_decile)))],
                [
                    "by_decile",
                    *(
                        "-" if skip else _format(ratio, 3, tiny=True)
                        for ratio, skip in zip(cal.by_decile, empty, strict=True)
                    ),
                ],
                [
                    "exposure_share",
                    *(
                        "-" if skip else f"{share:.3f}"
                        for share, skip in zip(cal.exposure_share, empty, strict=True)
                    ),
                ],
            ]
        )
        rule = "-" * max(len(line) for line in (title, *body, *table))
        caption = "calibration by exposure-weighted decile of pred_rate (1 = lowest):"
        return "\n".join([title, rule, *body, rule, caption, *table])

    def to_dict(self) -> dict[str, Any]:
        """Return the report as JSON-ready Python types.

        Returns
        -------
        dict
            One entry per field, in field order: floats, ints, and for
            ``calibration`` a nested dict (see `Calibration.to_dict`). Undefined
            values (``NaN`` in the report) are ``None``, so the result is valid
            strict JSON.

        Examples
        --------
        >>> import json
        >>> from insbench.metrics import evaluate
        >>> report = evaluate([0.2], lambda_true=[0.1], exposure=[0.5], claim_count=[1])
        >>> out = report.to_dict()
        >>> out["score"] is None, out["n_claims"], round(out["excess"], 6)
        (True, 1, 0.061371)
        >>> json.loads(json.dumps(out, allow_nan=False)) == out
        True
        """
        return {
            "score": _plain(self.score),
            "excess": _plain(self.excess),
            "best_constant_excess": _plain(self.best_constant_excess),
            "best_constant": _plain(self.best_constant),
            "observed_deviance": _plain(self.observed_deviance),
            "oracle_observed_deviance": _plain(self.oracle_observed_deviance),
            "gini": _plain(self.gini),
            "oracle_gini": _plain(self.oracle_gini),
            "gini_ratio": _plain(self.gini_ratio),
            "calibration": self.calibration.to_dict(),
            "n_policies": int(self.n_policies),
            "n_claims": int(self.n_claims),
            "total_exposure": _plain(self.total_exposure),
        }


# --- formatting ----------------------------------------------------------------------


def _format(value: float, decimals: int, *, tiny: bool = False) -> str:
    """Format a number with a fixed number of decimals.

    Huge values switch to e-notation, and so do, with `tiny`, non-zero values
    that would show fewer than two significant digits. `tiny` is meant for
    deviances, where a very small value is information; elsewhere a value that
    small is rounding noise and reads better as zero.
    """
    if math.isnan(value):
        return "n/a"
    magnitude = abs(value)
    if magnitude >= 1e7 or (tiny and 0.0 < magnitude < 10.0 ** (1 - decimals)):
        return f"{value:.3e}"
    return f"{value:.{decimals}f}"


def _format_exposure(years: float) -> str:
    """Format a total exposure: thousands separators, fewer decimals for large totals."""
    return f"{years:,.1f}" if years >= 1000.0 else f"{years:,.2f}"


def _align_rows(rows: list[tuple[str, str, str]]) -> list[str]:
    """Lay out ``(label, number, note)`` rows with the numbers aligned on the decimal point.

    A value without a decimal point (``n/a``) starts where the numbers start.
    """
    label_width = max(len(label) for label, _, _ in rows)
    parts = [number.partition(".") for _, number, _ in rows]
    head_width = max(len(head) for head, dot, _ in parts if dot)
    numbers = [f"{head:>{head_width}}{dot}{tail}" if dot else head for head, dot, tail in parts]
    width = max(len(number) for number in numbers)
    return [
        f"{label:<{label_width}}  {number:<{width}}  {note}".rstrip()
        for (label, _, note), number in zip(rows, numbers, strict=True)
    ]


def _align_columns(rows: list[list[str]]) -> list[str]:
    """Lay out rows of cells: the first column left-aligned, the others right-aligned."""
    label_width = max(len(row[0]) for row in rows)
    cell_width = max(len(cell) for row in rows for cell in row[1:])
    return [
        f"{row[0]:<{label_width}} " + "".join(f" {cell:>{cell_width}}" for cell in row[1:])
        for row in rows
    ]


# --- Poisson deviance ----------------------------------------------------------------


def _half_deviance(y: FloatArray, mu: FloatArray) -> FloatArray:
    """Return ``y log(y / mu) - y + mu`` elementwise, with ``0 log 0 = 0``.

    With ``r = (mu - y) / (mu + y)`` and ``t = r**2`` the value equals

        2 y t [1 / (1 - r) - r S(t)],    S(t) = 1/3 + t/5 + t**2/7 + ...

    which has no cancellation; it is used for ``t <= _NEAR``. The subtraction
    ``mu - y`` is exact for arguments within a factor of two of each other, so
    the result keeps full relative accuracy however close ``mu`` is to ``y``.
    Elsewhere ``(mu - y) - y log(mu / y)`` is accurate as written; the logarithm
    is taken as ``log(mu) - log(y)`` when the quotient under- or overflows.
    """
    y, mu = np.broadcast_arrays(y, mu)
    out = np.array(mu, dtype=np.float64)  # the value for y == 0
    with np.errstate(all="ignore"):
        total = mu + y
        r = (mu - y) / total
        t = r * r
        near = (t <= _NEAR) & (total < np.inf)
        far = ~near & (y > 0.0)

        y_near, r_near, t_near = y[near], r[near], t[near]
        series = np.full(t_near.shape, _SERIES[-1])
        for coefficient in _SERIES[-2::-1]:
            series *= t_near
            series += coefficient
        out[near] = 2.0 * y_near * t_near * (1.0 / (1.0 - r_near) - r_near * series)

        y_far, mu_far = y[far], mu[far]
        ratio = mu_far / y_far
        log_ratio = np.log(ratio)
        extreme = ~((ratio >= _TINY) & (ratio < np.inf))  # the quotient lost precision
        if extreme.any():
            log_ratio[extreme] = np.log(mu_far[extreme]) - np.log(y_far[extreme])
        out[far] = (mu_far - y_far) - y_far * log_ratio
    return out


def poisson_deviance(y: npt.ArrayLike, mu: npt.ArrayLike) -> FloatArray:
    """Return the unit Poisson deviance ``d(y, mu) = 2 [y log(y / mu) - y + mu]``.

    Parameters
    ----------
    y : array_like
        Observed or expected counts, ``>= 0``; need not be integers.
    mu : array_like
        Predicted means, ``> 0``. Broadcast against `y`.

    Returns
    -------
    numpy.ndarray
        Deviances with the broadcast shape, float64 (a numpy scalar for scalar
        arguments). ``d(0, mu) = 2 mu`` (``0 log 0 = 0``), ``d(y, y) = 0``
        exactly, and the result is never negative.

    Notes
    -----
    Inputs are not validated: values outside the stated domain give ``NaN`` or
    an infinity without a warning. The relative error is about 1e-15; the
    textbook formula would lose all digits for `mu` close to `y`.

    Examples
    --------
    >>> from insbench.metrics import poisson_deviance
    >>> [round(float(d), 6) for d in poisson_deviance([0, 1, 2], [0.5, 1.0, 1.0])]
    [1.0, 0.0, 0.772589]
    >>> f"{float(poisson_deviance(0.1, 0.1 * (1 + 1e-9))):.10e}"  # no cancellation
    '1.0000001648e-19'
    """
    return 2.0 * _half_deviance(np.asarray(y, dtype=np.float64), np.asarray(mu, dtype=np.float64))


# --- metrics on validated arrays -----------------------------------------------------


def _excess(pred: FloatArray, lam: FloatArray, e: FloatArray, total_exposure: float) -> float:
    """Excess deviance per unit of exposure; `pred` may be a 0-d array (a constant)."""
    return 2.0 * float(np.sum(e * _half_deviance(lam, pred))) / total_exposure


def _mean_deviance(counts: FloatArray, mean: FloatArray, total_exposure: float) -> float:
    """Poisson deviance of counts with the given means, per unit of exposure."""
    return 2.0 * float(np.sum(_half_deviance(counts, mean))) / total_exposure


def _best_constant(lam: FloatArray, total_expected: float, total_exposure: float) -> float:
    """Exposure-weighted mean of `lam`, kept inside ``[min(lam), max(lam)]``.

    A weighted mean lies in that interval; rounding can leave it one unit in the
    last place outside. Clipping makes the best constant of a constant truth
    exactly that constant, so that its excess is exactly zero.
    """
    constant = total_expected / total_exposure
    return float(min(max(constant, float(np.min(lam))), float(np.max(lam))))


def _rank(values: FloatArray) -> tuple[IntArray, IntArray]:
    """Sort ascending (stable) and locate the tie groups.

    Returns the sorting permutation and, for every run of equal values in the
    sorted order, the position of its last element.
    """
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    ends = np.append(np.flatnonzero(ordered[1:] != ordered[:-1]), values.size - 1)
    return order, ends


def _gini_from_curve(cum_exposure: FloatArray, cum_expected: FloatArray) -> float:
    """Gini coefficient from the vertices of the ascending concentration curve.

    The vertices are cumulative exposure and cumulative expected claims at the
    end of each tie group, scores ascending. Sorting in decreasing order mirrors
    the curve through the centre of the unit square, so
    ``2 * integral(C(u) - u) = 1 - 2 * (area under the ascending curve)``. With a
    single group both terms are the same product and the result is exactly 0.
    """
    width = np.diff(cum_exposure, prepend=0.0)
    height = cum_expected + np.concatenate(([0.0], cum_expected[:-1]))
    twice_area = float(np.sum(width * height))
    return 1.0 - twice_area / float(cum_exposure[-1] * cum_expected[-1])


def _calibration(
    cum_exposure: FloatArray,
    ends: IntArray,
    e: FloatArray,
    expected: FloatArray,
    predicted: FloatArray,
    overall: float,
) -> Calibration:
    """Calibration from arrays sorted by ascending prediction and their tie groups.

    `cum_exposure` holds the cumulative exposure at the end of each tie group,
    `ends` the position of the last policy of each group. Deciles are runs of
    whole groups, hence contiguous in the sorted order, and their sums are
    taken with pairwise summation over those runs.
    """
    below = np.concatenate(([0.0], cum_exposure[:-1]))  # exposure of smaller predictions
    edges = (np.arange(1, _N_DECILES) / _N_DECILES - _EDGE_TOLERANCE) * cum_exposure[-1]
    decile_of_group = np.searchsorted(edges, below, side="right")
    # First tie group of every non-empty decile, and the first policy of that group.
    first_group = np.flatnonzero(np.diff(decile_of_group, prepend=-1))
    present = decile_of_group[first_group]
    starts = np.concatenate(([0], ends[:-1] + 1))[first_group]

    ratios = np.add.reduceat(predicted, starts) / np.add.reduceat(expected, starts)
    exposures = np.add.reduceat(e, starts)
    by_decile = np.full(_N_DECILES, np.nan)
    by_decile[present] = ratios
    share = np.zeros(_N_DECILES)
    share[present] = exposures / np.sum(exposures)
    return Calibration(
        overall=overall,
        by_decile=tuple(float(value) for value in by_decile),
        exposure_share=tuple(float(value) for value in share),
        max_abs_log_ratio=float(np.max(np.abs(np.log(ratios)))),
    )


# --- public metric functions ---------------------------------------------------------


def _vectors(**arrays: npt.ArrayLike) -> list[FloatArray]:
    """Convert to float64 vectors of one common, non-zero length."""
    out = []
    for name, values in arrays.items():
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
        out.append(array)
    first = next(iter(arrays))
    for name, array in zip(arrays, out, strict=True):
        if array.size != out[0].size:
            raise ValueError(
                f"{name} has length {array.size:,} but {first} has length {out[0].size:,}"
            )
    if out[0].size == 0:
        raise ValueError(f"{first} is empty: there is nothing to evaluate")
    return out


def excess_deviance(
    pred_rate: npt.ArrayLike, lambda_true: npt.ArrayLike, exposure: npt.ArrayLike
) -> float:
    """Return the expected Poisson deviance of a prediction above that of the oracle.

    ``Excess = sum(2 e [lam log(lam / pred) - lam + pred]) / sum(e)``
    (spec §8.1).

    Parameters
    ----------
    pred_rate : array_like
        Predicted annual claim frequencies, ``> 0``, one per policy.
    lambda_true : array_like
        True annual claim frequencies, ``> 0``.
    exposure : array_like
        Exposures in years, ``> 0``.

    Returns
    -------
    float
        Non-negative; exactly 0 when the prediction equals the truth.

    Raises
    ------
    ValueError
        If the arguments are not one-dimensional, differ in length or are empty.

    See Also
    --------
    evaluate : All metrics at once, with full validation of the prediction.

    Notes
    -----
    Only shapes are checked here; values outside the stated domains give
    meaningless results.

    Examples
    --------
    >>> from insbench.metrics import excess_deviance
    >>> lam, e = [0.05, 0.10, 0.20], [1.0, 0.5, 1.0]
    >>> excess_deviance(lam, lam, e)
    0.0
    >>> round(excess_deviance([0.1, 0.1, 0.1], lam, e), 6)
    0.043178
    """
    pred, lam, e = _vectors(pred_rate=pred_rate, lambda_true=lambda_true, exposure=exposure)
    return _excess(pred, lam, e, float(np.sum(e)))


def best_constant(lambda_true: npt.ArrayLike, exposure: npt.ArrayLike) -> float:
    """Return the constant prediction with the smallest excess deviance.

    ``c* = sum(e * lam) / sum(e)``, the exposure-weighted mean of the true
    frequency (spec §8.2).

    Parameters
    ----------
    lambda_true : array_like
        True annual claim frequencies, ``> 0``.
    exposure : array_like
        Exposures in years, ``> 0``.

    Returns
    -------
    float
        The best constant. It always lies within the range of `lambda_true`;
        when all true frequencies are equal it is exactly that value.

    Raises
    ------
    ValueError
        If the arguments are not one-dimensional, differ in length or are empty.

    See Also
    --------
    evaluate : All metrics at once, with full validation of the prediction.

    Notes
    -----
    Only shapes are checked here; values outside the stated domains give
    meaningless results.

    Examples
    --------
    >>> from insbench.metrics import best_constant
    >>> round(best_constant([0.05, 0.10, 0.20], [1.0, 0.5, 1.0]), 12)
    0.12
    """
    lam, e = _vectors(lambda_true=lambda_true, exposure=exposure)
    return _best_constant(lam, float(np.sum(e * lam)), float(np.sum(e)))


def score(pred_rate: npt.ArrayLike, lambda_true: npt.ArrayLike, exposure: npt.ArrayLike) -> float:
    """Return the excess deviance on a scale from the best constant (0) to the oracle (1).

    ``Score = 1 - Excess(pred) / Excess(c*)`` with ``c*`` from `best_constant`
    (spec §8.2, D-017).

    Parameters
    ----------
    pred_rate : array_like
        Predicted annual claim frequencies, ``> 0``, one per policy.
    lambda_true : array_like
        True annual claim frequencies, ``> 0``.
    exposure : array_like
        Exposures in years, ``> 0``.

    Returns
    -------
    float
        1 for the oracle, 0 for the best constant, negative for a prediction
        worse than the best constant. ``NaN`` when all true frequencies are
        equal: the best constant is then the oracle and the Score is undefined.

    Raises
    ------
    ValueError
        If the arguments are not one-dimensional, differ in length or are empty.

    See Also
    --------
    evaluate : All metrics at once, with full validation of the prediction.

    Notes
    -----
    Only shapes are checked here; values outside the stated domains give
    meaningless results.

    Examples
    --------
    >>> from insbench.metrics import best_constant, score
    >>> lam, e = [0.05, 0.10, 0.20], [1.0, 0.5, 1.0]
    >>> score(lam, lam, e), score([best_constant(lam, e)] * 3, lam, e)
    (1.0, 0.0)
    >>> round(score([0.06, 0.10, 0.18], lam, e), 4)
    0.9603
    """
    pred, lam, e = _vectors(pred_rate=pred_rate, lambda_true=lambda_true, exposure=exposure)
    total_exposure = float(np.sum(e))
    constant = _best_constant(lam, float(np.sum(e * lam)), total_exposure)
    reference = _excess(np.asarray(constant), lam, e, total_exposure)
    return _score(_excess(pred, lam, e, total_exposure), reference)


def _score(excess: float, reference: float) -> float:
    return 1.0 - excess / reference if reference > 0.0 else math.nan


def observed_deviance(
    pred_rate: npt.ArrayLike, claim_count: npt.ArrayLike, exposure: npt.ArrayLike
) -> float:
    """Return the mean Poisson deviance of observed claim counts under a prediction.

    ``sum(d(N, e * pred)) / sum(e)`` with the unit deviance of
    `poisson_deviance` (spec §8.3).

    Parameters
    ----------
    pred_rate : array_like
        Predicted annual claim frequencies, ``> 0``, one per policy.
    claim_count : array_like
        Observed claim counts, ``>= 0``.
    exposure : array_like
        Exposures in years, ``> 0``.

    Returns
    -------
    float
        Deviance per unit of exposure.

    Raises
    ------
    ValueError
        If the arguments are not one-dimensional, differ in length or are empty.

    See Also
    --------
    evaluate : All metrics at once, with full validation of the prediction.

    Notes
    -----
    Only shapes are checked here; values outside the stated domains give
    meaningless results.

    Examples
    --------
    >>> from insbench.metrics import observed_deviance
    >>> round(observed_deviance([0.1, 0.2], claim_count=[0, 1], exposure=[1.0, 0.5]), 6)
    2.003447
    """
    pred, counts, e = _vectors(pred_rate=pred_rate, claim_count=claim_count, exposure=exposure)
    return _mean_deviance(counts, e * pred, float(np.sum(e)))


def gini(ranking: npt.ArrayLike, lambda_true: npt.ArrayLike, exposure: npt.ArrayLike) -> float:
    """Return the Gini coefficient of a ranking of policies by risk.

    Policies are sorted by decreasing `ranking`. The concentration curve
    ``C(u)`` gives the share of expected claims ``e * lam`` carried by the
    riskiest policies holding a share ``u`` of the exposure; policies with equal
    ranking values form one straight segment. The coefficient is
    ``2 * integral(C(u) - u, 0, 1)`` (spec §8.3, D-019).

    Parameters
    ----------
    ranking : array_like
        Ranking scores, one per policy: finite numbers of any sign. Only their
        order and ties matter. Typically a predicted frequency.
    lambda_true : array_like
        True annual claim frequencies, ``> 0``.
    exposure : array_like
        Exposures in years, ``> 0``.

    Returns
    -------
    float
        In ``(-1, 1)``. Exactly 0 for a constant ranking, largest for the
        ranking by `lambda_true` itself, negative for a ranking worse than
        random. Unchanged by a strictly increasing transform of `ranking`, by
        the order of the rows (up to rounding) and by splitting a policy into
        parts with the same ranking value and true frequency.

    Raises
    ------
    ValueError
        If the arguments are not one-dimensional, differ in length or are empty.

    See Also
    --------
    evaluate : All metrics at once, with full validation of the prediction.

    Notes
    -----
    Only shapes are checked here; values outside the stated domains give
    meaningless results.

    Examples
    --------
    >>> from insbench.metrics import gini
    >>> lam, e = [0.05, 0.10, 0.20], [1.0, 0.5, 1.0]
    >>> round(gini(lam, lam, e), 4)
    0.3
    >>> gini([7.0, 7.0, 7.0], lam, e)
    0.0
    >>> round(gini([3, 2, 1], lam, e), 4)
    -0.3
    """
    values, lam, e = _vectors(ranking=ranking, lambda_true=lambda_true, exposure=exposure)
    order, ends = _rank(values)
    return _gini_from_curve(np.cumsum(e[order])[ends], np.cumsum((e * lam)[order])[ends])


def calibration(
    pred_rate: npt.ArrayLike, lambda_true: npt.ArrayLike, exposure: npt.ArrayLike
) -> Calibration:
    """Return the ratio of predicted to expected claims, overall and by decile.

    Parameters
    ----------
    pred_rate : array_like
        Predicted annual claim frequencies, ``> 0``, one per policy.
    lambda_true : array_like
        True annual claim frequencies, ``> 0``.
    exposure : array_like
        Exposures in years, ``> 0``.

    Returns
    -------
    Calibration
        See `Calibration` for the definition of the deciles and the treatment
        of ties.

    Raises
    ------
    ValueError
        If the arguments are not one-dimensional, differ in length or are empty.

    See Also
    --------
    evaluate : All metrics at once, with full validation of the prediction.

    Notes
    -----
    Only shapes are checked here; values outside the stated domains give
    meaningless results.

    Examples
    --------
    >>> from insbench.metrics import calibration
    >>> lam, e = [0.05, 0.10, 0.20], [1.0, 0.5, 1.0]
    >>> cal = calibration([0.06, 0.12, 0.24], lam, e)
    >>> round(cal.overall, 12), round(cal.max_abs_log_ratio, 6)
    (1.2, 0.182322)
    """
    pred, lam, e = _vectors(pred_rate=pred_rate, lambda_true=lambda_true, exposure=exposure)
    expected = e * lam
    predicted = e * pred
    order, ends = _rank(pred)
    e_sorted = e[order]
    return _calibration(
        np.cumsum(e_sorted)[ends],
        ends,
        e_sorted,
        expected[order],
        predicted[order],
        float(np.sum(predicted)) / float(np.sum(expected)),
    )


# --- validation ----------------------------------------------------------------------


def _count_message(count: int, size: int, what: str) -> str:
    verb = "value is" if count == 1 else "values are"
    return f"{count:,} of {size:,} {verb} {what}"


def _check_truth(name: str, values: object, size: int | None) -> FloatArray:
    """Validate ``lambda_true`` or ``exposure``: a vector of finite numbers > 0."""
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be an array of real numbers, got dtype {array.dtype}")
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
    if size is None:
        if array.size == 0:
            raise ValueError(f"{name} is empty: there is nothing to evaluate")
    elif array.size != size:
        raise ValueError(f"{name} has length {array.size:,} but the data has {size:,} policies")
    out = np.ascontiguousarray(array, dtype=np.float64)
    bad = ~(np.isfinite(out) & (out > 0.0))
    if bad.any():
        first = int(np.argmax(bad))
        raise ValueError(
            f"{name} must be finite and strictly positive: "
            f"{_count_message(int(np.count_nonzero(bad)), out.size, 'not')} "
            f"(first at index {first}: {float(out[first])!r})"
        )
    return out


def _check_counts(values: object, size: int) -> npt.NDArray[np.int64]:
    """Validate ``claim_count``: a vector of non-negative integers."""
    array = np.asarray(values)
    if array.dtype.kind not in "iu":
        raise TypeError(f"claim_count must be an array of integers, got dtype {array.dtype}")
    if array.ndim != 1:
        raise ValueError(f"claim_count must be one-dimensional, got shape {array.shape}")
    if array.size != size:
        raise ValueError(
            f"claim_count has length {array.size:,} but the data has {size:,} policies"
        )
    bad = array < 0
    if bad.any():
        first = int(np.argmax(bad))
        raise ValueError(
            f"claim_count must be non-negative: "
            f"{_count_message(int(np.count_nonzero(bad)), array.size, 'negative')} "
            f"(first at index {first}: {int(array[first])})"
        )
    return array.astype(np.int64, copy=False)


def _check_pred(pred_rate: object, size: int) -> FloatArray:
    """Validate a prediction and return it as a float64 vector."""
    if isinstance(pred_rate, np.ma.MaskedArray) and np.ma.is_masked(pred_rate):
        raise ValueError(
            f"pred_rate has {int(np.ma.count_masked(pred_rate)):,} masked values; "
            "a prediction is required for every policy"
        )
    try:
        array = np.asarray(pred_rate)
    except (TypeError, ValueError) as error:
        raise TypeError(
            f"pred_rate must be a one-dimensional array-like of real numbers: {error}"
        ) from error
    if array.ndim != 1:
        got = f"shape {array.shape}" if array.ndim else f"a single {type(pred_rate).__name__}"
        hint = "; flatten it, e.g. with .ravel()" if array.ndim == 2 and 1 in array.shape else ""
        raise ValueError(
            f"pred_rate must be one-dimensional with one value per policy, got {got}{hint}"
        )
    if array.dtype.kind == "O":
        array = _object_to_float(array)
    elif array.dtype.kind not in "iuf":
        raise TypeError(f"pred_rate must contain real numbers, got dtype {array.dtype}")
    if array.size != size:
        raise ValueError(
            f"pred_rate has length {array.size:,} but the data has {size:,} policies; "
            "pass one predicted annual frequency per policy, in the order of the data"
        )
    with np.errstate(over="ignore"):  # a long double beyond float64 becomes inf
        out = np.ascontiguousarray(array, dtype=np.float64)
    bad = ~np.isfinite(out)
    if bad.any():
        first = int(np.argmax(bad))
        raise ValueError(
            "pred_rate must be finite: "
            f"{_count_message(int(np.count_nonzero(bad)), size, 'NaN or infinite')} "
            f"(first at index {first}: {float(out[first])!r})"
        )
    bad = out <= 0.0
    if bad.any():
        first = int(np.argmax(bad))
        raise ValueError(
            "pred_rate must be strictly positive: "
            f"{_count_message(int(np.count_nonzero(bad)), size, 'zero or negative')} "
            f"(first at index {first}: {float(out[first])!r}); "
            "pass annual claim frequencies, not log-frequencies or expected counts"
        )
    return out


def _object_to_float(array: npt.NDArray[Any]) -> FloatArray:
    """Convert an object vector of real numbers; reject missing and non-numeric values."""
    missing = np.asarray(pd.isna(array), dtype=np.bool_)
    if missing.any():
        raise ValueError(
            "pred_rate must not have missing values: "
            f"{_count_message(int(np.count_nonzero(missing)), array.size, 'missing')} "
            f"(first at index {int(np.argmax(missing))})"
        )
    inferred = str(pd.api.types.infer_dtype(array, skipna=False))
    if inferred not in _REAL_OBJECT_KINDS:
        raise TypeError(f"pred_rate must contain real numbers, got {inferred} values")
    return np.asarray(array, dtype=np.float64)


# --- entry point ---------------------------------------------------------------------


def evaluate(
    pred_rate: npt.ArrayLike,
    *,
    lambda_true: npt.ArrayLike,
    exposure: npt.ArrayLike,
    claim_count: npt.ArrayLike,
) -> Report:
    """Evaluate predicted claim frequencies against the truth.

    Parameters
    ----------
    pred_rate : array_like
        Predicted annual claim frequency of every policy, in the order of the
        data: a one-dimensional sequence, numpy array or pandas Series (taken
        by position, the index is ignored) of any real dtype. Values must be
        finite and strictly positive. Exposure is accounted for here: pass
        frequencies per year, not expected counts.
    lambda_true : array_like
        True annual claim frequencies, finite and ``> 0``.
    exposure : array_like
        Exposures in years, finite and ``> 0``.
    claim_count : array_like
        Observed claim counts: non-negative integers.

    Returns
    -------
    Report
        All metrics; see `Report` for the fields and for the degenerate cases
        (constant truth, tied predictions) in which a field is undefined.

    Raises
    ------
    TypeError
        If `pred_rate` is not an array-like of real numbers (strings, booleans,
        complex numbers, dates), or the data arrays have a wrong dtype.
    ValueError
        If `pred_rate` is not one-dimensional, has a length different from the
        data, or contains missing, non-finite, zero or negative values; the
        message gives the number of offending values and the index of the first
        one. Also if the data arrays are inconsistent or empty, or if the
        values are so extreme that a metric overflows float64.

    Examples
    --------
    >>> import numpy as np
    >>> from insbench.metrics import evaluate
    >>> lam = np.array([0.05, 0.10, 0.15, 0.30])
    >>> data = {"lambda_true": lam, "exposure": np.array([1.0, 0.5, 1.0, 0.25]),
    ...         "claim_count": np.array([0, 0, 1, 0])}
    >>> oracle = evaluate(lam, **data)
    >>> oracle.excess, oracle.score, oracle.gini_ratio, oracle.calibration.overall
    (0.0, 1.0, 1.0, 1.0)
    >>> constant = evaluate(np.full(4, oracle.best_constant), **data)
    >>> constant.score, constant.gini
    (0.0, 0.0)
    >>> evaluate([0.1, 0.2, -0.3, 0.0], **data)  # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    ValueError: pred_rate must be strictly positive: 2 of 4 values are zero or negative ...
    """
    lam = _check_truth("lambda_true", lambda_true, None)
    size = lam.size
    e = _check_truth("exposure", exposure, size)
    counts = _check_counts(claim_count, size)
    pred = _check_pred(pred_rate, size)

    with np.errstate(all="ignore"):  # non-finite results are reported below
        expected = e * lam
        predicted = e * pred
        total_exposure = float(np.sum(e))
        total_expected = float(np.sum(expected))

        constant = _best_constant(lam, total_expected, total_exposure)
        excess = _excess(pred, lam, e, total_exposure)
        reference = _excess(np.asarray(constant), lam, e, total_exposure)

        claims = counts.astype(np.float64)
        observed = _mean_deviance(claims, predicted, total_exposure)
        oracle_observed = _mean_deviance(claims, expected, total_exposure)

        order, ends = _rank(pred)
        e_sorted = e[order]
        expected_sorted = expected[order]
        cum_exposure = np.cumsum(e_sorted)[ends]
        gini_model = _gini_from_curve(cum_exposure, np.cumsum(expected_sorted)[ends])
        calibration_ = _calibration(
            cum_exposure,
            ends,
            e_sorted,
            expected_sorted,
            predicted[order],
            float(np.sum(predicted)) / total_expected,
        )

        order, ends = _rank(lam)
        gini_oracle = _gini_from_curve(np.cumsum(e[order])[ends], np.cumsum(expected[order])[ends])

    must_be_finite = (
        total_exposure,
        constant,
        excess,
        reference,
        observed,
        oracle_observed,
        gini_model,
        gini_oracle,
        calibration_.overall,
        calibration_.max_abs_log_ratio,
    )
    if not all(math.isfinite(value) for value in must_be_finite):
        raise ValueError(
            "the metrics are not finite: pred_rate (from "
            f"{float(np.min(pred)):.3g} to {float(np.max(pred)):.3g}), lambda_true or exposure "
            "are too extreme for float64 arithmetic"
        )

    return Report(
        score=_score(excess, reference),
        excess=excess,
        best_constant_excess=reference,
        best_constant=constant,
        observed_deviance=observed,
        oracle_observed_deviance=oracle_observed,
        gini=gini_model,
        oracle_gini=gini_oracle,
        gini_ratio=gini_model / gini_oracle if gini_oracle > 0.0 else math.nan,
        calibration=calibration_,
        n_policies=size,
        n_claims=int(counts.sum()),
        total_exposure=total_exposure,
    )
