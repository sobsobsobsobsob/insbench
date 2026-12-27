"""Scores of a submission: the number per task and the cell aggregates (internal).

Spec §14.8.1-§14.8.3 (D-167, owner-approved: rules ``2027.1-r1``), interface
C2. Per task and target the leaderboard computes the Score of spec §8.2 and
§10.7 and nothing else, with the helpers of `insbench.metrics` and the truth
table of the task (`task_score`); per cell (suite cell label, target, part) it
publishes the mean and the spread over worlds of the Scores floored at
`Rules.floor`, rounded half-even (`score_submission`, `CellScore`).

Nothing else of a `Report` is computed here, and no message of this module
holds a value of a truth table, a prediction or a Score: messages name rules,
task labels and file names only, so that an error raised while hidden truth is
in memory says nothing about it (§14.7.4, §14.9.11).
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Context, Decimal
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
import numpy.typing as npt

from insbench import _digest, metrics
from insbench.suite._submission import PARTS, TARGETS, Submission, suite_layout
from insbench.suite._truth import TruthSource, TruthTable

if TYPE_CHECKING:
    from insbench.suite._manifest import Manifest

__all__ = [
    "RULES",
    "CellScore",
    "Rules",
    "cell_score",
    "published_scores",
    "rounded",
    "score_submission",
    "task_score",
]

_SEVERITY_POWER: Final = 2.0
"""The Tweedie power of the severity (gamma deviance, spec §10.7)."""

_UNDEFINED: Final = "a task Score is undefined"
"""The message of `score_submission` for a Score that is not a finite number (§14.8.1)."""

_ROUNDING_DIGITS: Final = 330
"""Decimal digits that hold the integer part of every finite float64 (at most 309)."""


def _is_real(value: object) -> bool:
    """Whether `value` is a real number and not a boolean."""
    return isinstance(value, int | float | np.integer | np.floating) and not isinstance(
        value, bool | np.bool_
    )


@dataclass(frozen=True)
class Rules:
    """The scoring constants of one rules version (spec §14.8.2, §14.8.6).

    Any change of a field is a new rules version; the constants of a published
    version are never changed. The leaderboard keeps the table of all versions.

    Attributes
    ----------
    version : str
        The rules version, ``"<suite year>.<suite number>-r<k>"``.
    floor : float
        Every task Score below it counts as the floor in a cell mean.
    hidden_decimals : int
        Decimals of the published mean and spread of a hidden cell.
    open_decimals : int
        Decimals of the published numbers of an open cell.
    pure_premium_power : float
        The Tweedie power of the pure premium, in ``(1, 2)``.
    """

    version: str = "2027.1-r1"
    floor: float = 0.0
    hidden_decimals: int = 2
    open_decimals: int = 4
    pure_premium_power: float = 1.5

    def __post_init__(self) -> None:
        if not isinstance(self.version, str) or not self.version:
            raise ValueError("Rules.version must be a non-empty string")
        if not _is_real(self.floor) or not math.isfinite(self.floor):
            raise ValueError("Rules.floor must be a finite real number")
        for name in ("hidden_decimals", "open_decimals"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 15:
                raise ValueError(f"Rules.{name} must be an integer from 0 to 15")
        if not _is_real(self.pure_premium_power) or not 1.0 < self.pure_premium_power < 2.0:
            raise ValueError("Rules.pure_premium_power must be a real number in (1, 2)")


RULES: Mapping[str, Rules] = MappingProxyType({"2027.1-r1": Rules()})
"""The rules versions that this release knows, by name (spec §14.8.6).

``2027.1-r1`` is owner-approved (O7).
"""

_DEFAULT_RULES: Final = RULES["2027.1-r1"]


@dataclass(frozen=True)
class CellScore:
    """The published numbers of one cell of a submission (spec §14.8.2).

    Attributes
    ----------
    mean : float
        The mean over the worlds of the cell of the floored task Scores,
        rounded half-even to the decimals of the part.
    sd : float
        Their spread over worlds (divisor ``n_worlds - 1``; 0.0 for a single
        world), rounded the same way. A spread, not a standard error.
    n_worlds : int
        The number of worlds (tasks) of the cell.
    n_floored : int
        The number of worlds whose Score is below the floor.
    per_world : Mapping[str, float] or None
        Open cells: task label -> unfloored task Score, rounded to the open
        decimals, in label order. ``None`` for a hidden cell: no per-world
        hidden number is ever published.
    """

    mean: float
    sd: float
    n_worlds: int
    n_floored: int
    per_world: Mapping[str, float] | None

    def published(self) -> dict[str, Any]:
        """Return the fields of the result record for this cell (spec §14.9.4).

        Returns
        -------
        dict
            ``mean``, ``sd``, ``n_worlds``, ``n_floored`` and, for an open
            cell, ``per_world`` (a new dict); nothing else.
        """
        out: dict[str, Any] = {
            "mean": self.mean,
            "sd": self.sd,
            "n_worlds": self.n_worlds,
            "n_floored": self.n_floored,
        }
        if self.per_world is not None:
            out["per_world"] = dict(self.per_world)
        return out


def rounded(value: float, decimals: int) -> float:
    """Round to `decimals` decimals, half-even on the exact binary value (spec §14.8.2).

    This is ``float(Decimal(value).quantize(Decimal(1).scaleb(-decimals),
    rounding=ROUND_HALF_EVEN))`` with ``Decimal(value)`` the exact value of
    the float, computed with enough digits for every float; it equals
    Python's ``round(value, decimals)``. A negative zero becomes ``0.0``.

    Parameters
    ----------
    value : float
        A finite number.
    decimals : int
        The number of decimals, ``>= 0``.

    Returns
    -------
    float
        The rounded number.

    Raises
    ------
    ValueError
        If `value` is not finite or `decimals` is negative.

    Examples
    --------
    >>> rounded(0.125, 2), rounded(0.375, 2), rounded(2.675, 2), rounded(-0.001, 2)
    (0.12, 0.38, 2.67, 0.0)
    """
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("only a finite number can be rounded")
    if decimals < 0:
        raise ValueError("decimals must be >= 0")
    context = Context(prec=_ROUNDING_DIGITS + decimals)
    quantum = Decimal(1).scaleb(-decimals)
    exact = Decimal(number).quantize(quantum, rounding=ROUND_HALF_EVEN, context=context)
    return float(exact) + 0.0  # -0.0 + 0.0 is 0.0


def _truth_arrays(truth: TruthTable) -> tuple[int, dict[str, npt.NDArray[np.float64]]]:
    """Check a truth table and return its length and its float arrays as float64."""
    if not isinstance(truth, TruthTable):
        raise TypeError("truth must be a TruthTable")
    lengths = set()
    arrays: dict[str, npt.NDArray[np.float64]] = {}
    for name in TruthTable._fields:
        array = np.asarray(getattr(truth, name))
        if array.ndim != 1:
            raise ValueError(f"truth table: {name} must be one-dimensional")
        lengths.add(array.shape[0])
        if name == "policy_id":
            continue
        if array.dtype.kind != "f":
            raise ValueError(f"truth table: {name} must be a float array")
        values = np.asarray(array, dtype=np.float64)
        if not np.all(np.isfinite(values)) or not np.all(values > 0.0):
            raise ValueError(f"truth table: {name} must be finite and positive")
        arrays[name] = values
    if len(lengths) != 1:
        raise ValueError("truth table: the five arrays must have equal lengths")
    size = lengths.pop()
    if size == 0:
        raise ValueError("truth table: it has no rows")
    return size, arrays


def _prediction(prediction: npt.ArrayLike, size: int) -> npt.NDArray[np.float64]:
    """Check a prediction against the length of its truth table; return it as float64."""
    try:
        array = np.asarray(prediction)
    except (TypeError, ValueError):
        raise ValueError("the prediction must be an array of real numbers") from None
    if array.dtype.kind not in "fiu":
        raise ValueError("the prediction must be an array of real numbers")
    if array.ndim != 1:
        raise ValueError("the prediction must be one-dimensional")
    if array.shape[0] != size:
        raise ValueError("the prediction must have one value per row of the truth table")
    values = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("the prediction must be finite")
    if not np.all(values > 0.0):
        raise ValueError("the prediction must be positive")
    return values


def task_score(
    prediction: npt.ArrayLike, truth: TruthTable, target: str, *, power: float = 1.5
) -> float:
    r"""Return the Score of one prediction of one task (spec §14.8.1).

    With the truth table (clean exposure :math:`e`, ``lambda_true``
    :math:`\lambda`, ``mu_true``, ``pp_true``), the truth :math:`t`, the
    weight :math:`w` and the Tweedie power :math:`p` of the target are

    ============== ============= =========================== =====
    target         :math:`t`     :math:`w`                   p
    ============== ============= =========================== =====
    frequency      ``lambda``    :math:`e`                   1
    severity       ``mu_true``   :math:`e\lambda`            2
    pure_premium   ``pp_true``   :math:`e`                   `power`
    ============== ============= =========================== =====

    and the Score is :math:`1 - \text{Excess}(\hat t) / \text{Excess}(c^*)`
    with :math:`\text{Excess}(\hat t) = \sum w D_p(t, \hat t) / \sum w` and
    the best constant :math:`c^*`, the weighted mean of :math:`t` clipped to
    its range. The helpers are those of `insbench.metrics`, in the order of
    `insbench.metrics.evaluate`, `evaluate_severity` and
    `evaluate_pure_premium`, so the Score equals ``Report.score`` of
    ``Task.evaluate*`` on the same rows. No other metric is computed.

    Parameters
    ----------
    prediction : array_like
        One positive, finite real number per row of the truth table, in its
        row order (the published test order).
    truth : TruthTable
        The truth table of the task (interface C2).
    target : str
        ``"frequency"``, ``"severity"`` or ``"pure_premium"``.
    power : float, default 1.5
        The Tweedie power of the pure premium, a real number in ``(1, 2)``;
        read only for ``target="pure_premium"``.

    Returns
    -------
    float
        The Score: finite for every prediction inside the format ranges of
        spec §14.7.1 against a truth that passed `read_truth`; NaN when
        :math:`\text{Excess}(c^*) = 0` (a constant truth).

    Raises
    ------
    TypeError
        If `truth` is not a `TruthTable`.
    ValueError
        If the target is unknown, `power` is not a real number in ``(1, 2)``,
        the truth table is not valid, or the prediction is not a
        one-dimensional array of finite positive real numbers of its length.
        The message names the rule and holds no value.
    """
    if target not in TARGETS:
        raise ValueError("target must be one of frequency, severity, pure_premium")
    size, arrays = _truth_arrays(truth)
    pred = _prediction(prediction, size)
    exposure, lam = arrays["exposure"], arrays["lambda_true"]
    with np.errstate(all="ignore"):  # a non-finite Score is the caller's to refuse
        if target == "frequency":
            total_exposure = float(np.sum(exposure))
            total_expected = float(np.sum(exposure * lam))
            constant = metrics._best_constant(lam, total_expected, total_exposure)
            excess = metrics._excess(pred, lam, exposure, total_exposure)
            reference = metrics._excess(np.asarray(constant), lam, exposure, total_exposure)
            return metrics._score(excess, reference)
        if target == "severity":
            values, weight, p = arrays["mu_true"], exposure * lam, _SEVERITY_POWER
        else:
            if not _is_real(power) or not 1.0 < float(power) < 2.0:
                raise ValueError("power must be a real number in (1, 2)")
            values, weight, p = arrays["pp_true"], exposure, float(power)
        total_weight = float(np.sum(weight))
        total_expected = float(np.sum(weight * values))
        constant = metrics._best_constant(values, total_expected, total_weight)
        excess = metrics._tweedie_excess(pred, values, weight, total_weight, p)
        reference = metrics._tweedie_excess(np.asarray(constant), values, weight, total_weight, p)
        return metrics._score(excess, reference)


def cell_score(
    scores: Sequence[float],
    labels: Sequence[str],
    *,
    part: Literal["hidden", "open"],
    rules: Rules = _DEFAULT_RULES,
) -> CellScore:
    r"""Aggregate the task Scores of one cell (spec §14.8.2).

    With :math:`S^+_w = \max(S_w, \text{floor})` over the :math:`H` worlds,
    the mean is :math:`\frac1H \sum S^+_w` and the spread
    :math:`\sqrt{\sum (S^+_w - m)^2 / (H - 1)}` (0.0 for :math:`H = 1`), both
    with `math.fsum` and rounded once, half-even, to the decimals of the part.

    Parameters
    ----------
    scores : sequence of float
        The task Scores of the cell, finite, in label order.
    labels : sequence of str
        The task labels, in the same order.
    part : {"hidden", "open"}
        The part of the cell; an open cell also publishes every unfloored
        Score.
    rules : Rules, default the rules ``2027.1-r1``
        The floor and the decimals.

    Returns
    -------
    CellScore
        The published numbers.

    Raises
    ------
    ValueError
        If there is no Score, the lengths differ, the part is unknown or a
        Score is not finite (``"a task Score is undefined"``).
    """
    if part not in PARTS:
        raise ValueError("part must be 'hidden' or 'open'")
    if len(scores) != len(labels) or not scores:
        raise ValueError("a cell needs one Score per task label and at least one")
    values = [float(score) for score in scores]
    if not all(math.isfinite(value) for value in values):
        raise ValueError(_UNDEFINED)
    floor = float(rules.floor)
    floored = [max(value, floor) for value in values]
    n_worlds = len(floored)
    mean = math.fsum(floored) / n_worlds
    if n_worlds > 1:
        sd = math.sqrt(math.fsum((value - mean) ** 2 for value in floored) / (n_worlds - 1))
    else:
        sd = 0.0
    decimals = rules.hidden_decimals if part == "hidden" else rules.open_decimals
    per_world = None
    if part == "open":
        per_world = MappingProxyType(
            {label: rounded(value, decimals) for label, value in zip(labels, values, strict=True)}
        )
    return CellScore(
        mean=rounded(mean, decimals),
        sd=rounded(sd, decimals),
        n_worlds=n_worlds,
        n_floored=sum(1 for value in values if value < floor),
        per_world=per_world,
    )


def score_submission(
    submission: Submission,
    manifest: "Manifest",
    truth: TruthSource,
    *,
    part: Literal["hidden", "open"],
    rules: Rules = _DEFAULT_RULES,
) -> dict[str, dict[str, CellScore]]:
    """Score every complete cell of one part of a validated submission (spec §14.8.2).

    Provisional (spec §14).

    For each target in the order ``frequency``, ``severity``,
    ``pure_premium`` and each cell label in definition order, every cell of
    `part` that the submission enters is scored: ``truth(task)`` is called for
    every task of the cell in label order, its length must equal the length
    of the file, its ``policy_id`` must be the test policies of the task in
    the manifest (by column digest), and the task Scores (`task_score`) are
    aggregated by `cell_score`. Hidden numbers leave this function rounded only.

    Parameters
    ----------
    submission : Submission
        A submission returned by `read_submission`.
    manifest : Manifest
        The manifest of the suite of the submission: it lists the tasks of
        every cell.
    truth : TruthSource
        Task label -> truth table of the task (interface C2).
    part : str
        The part to score, ``"hidden"`` or ``"open"``.
    rules : Rules, optional
        The floor, the decimals and the power of the pure premium. Those of
        the rules 2027.1-r1 if not given.

    Returns
    -------
    dict
        Target -> cell label -> `CellScore`, for the targets and cells
        entered (``"L4"`` and ``"L4T"`` are distinct keys); absent cells are
        absent, never zero.

    Raises
    ------
    ValueError
        If the submission is of another suite, a file of an entered cell is
        missing, a truth table does not fit its file, or a task Score is
        undefined (``"a task Score is undefined"``). With ``part="hidden"`` the
        caller maps any exception to E900 (spec §14.9).
    """
    if part not in PARTS:
        raise ValueError("part must be 'hidden' or 'open'")
    if not isinstance(rules, Rules):
        raise TypeError("rules must be a Rules")
    if submission.suite != manifest.suite:
        raise ValueError("the submission and the manifest are of different suites")
    layout = suite_layout(manifest)
    result: dict[str, dict[str, CellScore]] = {}
    for target in TARGETS:
        entered = submission.cells.get(target, {})
        for cell, parts in layout.cells.items():
            if part not in entered.get(cell, frozenset()):
                continue
            labels = parts[part]
            if not labels:
                raise ValueError(f"cell {cell} has no {part} task in the manifest")
            scores = []
            for label in labels:
                name = f"{label}.{target}.npy"
                values = submission.files.get(name)
                if values is None:
                    raise ValueError(f"cell {cell}, {target}, {part}: the file {name} is missing")
                table = truth(label)
                if not isinstance(table, TruthTable):
                    raise TypeError(f"the truth source returned no TruthTable for {label}")
                if len(table.policy_id) != len(values):
                    raise ValueError(f"the truth table of {label} does not fit the file {name}")
                ids = np.asarray(table.policy_id)
                if ids.ndim != 1 or not np.all(ids[1:] > ids[:-1]):
                    # The rows of a file are the test policies in ascending published id.
                    raise ValueError(f"the truth table of {label} is not in ascending policy_id")
                recorded = manifest.column(f"{label}/test_policies.csv.gz", "policy_id")
                if _digest.compare_column_digest(
                    recorded, _digest.exact_digest(ids.astype(np.int64))
                ):
                    # Every task of a suite has as many test rows, so the length cannot tell.
                    raise ValueError(f"the truth table of {label} is that of other policies")
                score = task_score(
                    np.asarray(values, dtype=np.float64),
                    table,
                    target,
                    power=rules.pure_premium_power,
                )
                if not math.isfinite(score):
                    raise ValueError(_UNDEFINED)
                scores.append(score)
            result.setdefault(target, {})[cell] = cell_score(scores, labels, part=part, rules=rules)
    return result


def published_scores(
    result: Mapping[str, Mapping[str, CellScore]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Return the published fields of a result of `score_submission` (spec §14.9.4).

    Parameters
    ----------
    result : Mapping
        Target -> cell label -> `CellScore`.

    Returns
    -------
    dict
        Target -> cell label -> `CellScore.published`, in the order of
        `result`: the content of ``scores.hidden`` or ``scores.open`` of a
        result record.
    """
    return {
        target: {cell: score.published() for cell, score in cells.items()}
        for target, cells in result.items()
    }
