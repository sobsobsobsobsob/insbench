"""Realism report: portfolio statistics of generated tasks that a pricing actuary would look at.

``run`` generates ``make_task(level, n_policies=200_000, dgp_seed=...,
seed=...)`` for each level, severity setting (`SETTINGS`) and world, with
``seed = dgp_seed`` (``--seed`` fixes one sample seed for every world
instead), and computes on all policies of the task: the claim frequency, the
share of policies with claims, the mean exposure and the share of full-year
policies, the mean, median and quantiles of the claim amount, the
coefficient of variation of the amounts, the share of the total amount
carried by the largest 1 % and 0.1 % of claims and by the largest claim,
observed against expected mean severity and pure premium, the standard
deviation of ``log mu_true`` and ``log pp_true`` over the policies, the
correlation of ``log lambda_true`` and ``log mu_true``, the Gini of the
oracle for frequency, severity and pure premium, and two views of the
dependence between the number and the size of claims: the correlation
between a policy's claim count and its mean claim amount (raw, and divided by
the policy's ``mu_true`` to remove the features), and the observed over
expected severity of policies with two or more claims relative to that of
policies with one claim. Each (level, setting, world) becomes one JSON line
of the output file, with the versions of insbench and numpy that generated
it. The run is resumable like ``score_table.py``: it skips the tasks the
file already holds. It refuses a file written by other versions of insbench
or numpy, whose worlds may differ; start a new file after an upgrade.

``summary`` prints one Markdown table per setting, sample seeds and size,
with a row per statistic, the calibration target where there is one
(docs/calibration.md: all provisional, none sourced) and a column per level
holding the median over worlds with the minimum and maximum in brackets,
followed by the mean and standard error over worlds of the multi-claim
relativity. It refuses a file whose rows come from more than one version.
``run`` prints the same summary of the whole file when it is done.

These are properties of the generator, not facts about real portfolios: no
number here has been compared with a sourced aggregate yet, apart from the
data defects of level 4 below.

**Level 4** (v0.4, spec §13): the data of a task with defects (``missing_rate``,
``error_rate``, ``duplicate_rate`` or ``exposure_error_rate`` positive) are
observed records. The statistics above are computed on the clean policies
(``task.clean_data(task.data)``, the data of the same task without defects),
so that they describe the generator as at levels 0-3. A second table reports
the realised defects of the observed records (`DEFECT_ROWS`) next to their
knob and, where D-132 gives one, the freMTPL2 aggregate: the share of
policies with claims that have a zero-claim copy (freMTPL2: at most 1.37 % of
the rows with claims have a zero-claim twin, `FREMTPL2_CLAIMANT_COPY_BOUND`),
the share of records with recorded exposure above 1 (freMTPL2 0.181 %,
`FREMTPL2_EXPOSURE_ABOVE_ONE`; the model's expectation
``exposure_error_rate`` / 2 times `exposure_above_one`) and the mean excess
of those records above 1 year (freMTPL2 0.114 years,
`FREMTPL2_MEAN_EXCESS`; the model's expectation 0.1085 at ``full_year_share``
0.25, a consistency check, not a target, spec §13.5); then the copies, the
missing cells and rows, the changed cells, the recorded frequency and the
recorded total exposure. The freMTPL2 numbers are the aggregates of D-132
(OpenML 41214), cited as the spec cites them.

The report informs calibration, so it runs on the tuning worlds only:
``dgp_seed`` 1000-1019 (v0.1 and v0.2, D-023), 2000-2019 (v0.3, D-090) and
3000-3019 (v0.4, D-129) are the pre-registered acceptance worlds, and
4000-4019, 5000-5019 and 10000-10999 the reserved worlds of v1.0 (D-157); all
are refused, and so is their
use as the sample seed ``--seed`` of other worlds (a portfolio is a function
of its sample seed, D-058). Levels are those that `insbench.list_levels` marks as
available. Measured on a laptop in one process at 200,000 policies,
``make_task`` takes a median 0.42 s and a mean 0.53 s (about 0.23 s at
level 0, 0.93 s at level 2) and the statistics about 0.24 s; the default run
(3 levels, 4 settings, 20 worlds, 240 tasks) takes about 3 minutes (184 s of
wall time, of which the tasks take 183 s). With ``--workers 3`` it takes
about 100 s of wall time, the processes slowing each other down to about
1.2 s per task.

Usage::

    python benchmarks/realism.py run realism.jsonl --workers 3
    python benchmarks/realism.py run quick.jsonl --levels 0 --first 0 --last 4 \
        --settings default heavy_tail --n-policies 50000
    python benchmarks/realism.py run defects.jsonl --levels 4 --settings default --workers 3
    python benchmarks/realism.py run frailty.jsonl --first 0 --last 19 --seed 0 \
        --override frailty_var=0.5 --workers 3   # one knob off its preset
    python benchmarks/realism.py summary realism.jsonl

``--override KEY=VALUE`` (repeatable; spec §14.3.8) adds a knob override on top of each
setting's (replacing a setting's value for the same knob); the line's ``overrides`` is then
the canonical JSON of the effective overrides. Without ``--override`` nothing changes.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import multiprocessing
import os
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

# One numerical thread per process; set before numpy is imported (also in the
# spawned workers, which import this module again and inherit the environment).
for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[_name] = "1"

import numpy as np  # noqa: E402
from scipy.special import betainc  # noqa: E402

import insbench  # noqa: E402
from insbench import list_levels, make_task  # noqa: E402
from insbench.config import (  # noqa: E402
    COPY_ID_OFFSET,
    DEFECT_KNOBS,
    KNOB_NAMES,
    check_n_policies,
)
from insbench.corruption import error_columns  # noqa: E402
from insbench.portfolio import feature_dag  # noqa: E402
from insbench.rng import check_seed  # noqa: E402

N_POLICIES = 200_000
"""Policies per task (the protocol size of spec §9)."""
ACCEPTANCE_WORLDS = range(1000, 1020)
"""Pre-registered acceptance worlds of v0.1 and v0.2 (spec §9, D-023); refused by ``run``."""
ACCEPTANCE_WORLDS_V03 = range(2000, 2020)
"""Pre-registered acceptance worlds of v0.3 (spec §12.12, D-090); refused by ``run``."""
ACCEPTANCE_WORLDS_V04 = range(3000, 3020)
"""Pre-registered acceptance worlds of v0.4 (spec §13.12, D-129); refused by ``run``."""
ACCEPTANCE_RANGES = (
    (ACCEPTANCE_WORLDS, "D-023"),
    (ACCEPTANCE_WORLDS_V03, "D-090"),
    (ACCEPTANCE_WORLDS_V04, "D-129"),
    (range(4000, 4020), "D-157, D-174"),
    (range(5000, 5020), "D-157, D-179"),
    (range(10000, 11000), "D-157, D-174"),
)
"""Every range of reserved worlds with the decision that fixes it: the acceptance worlds of
v0.1-v0.4 and the reserved worlds of v1.0 (4000-4019, never built, D-217; D-071; family worlds)."""
FREMTPL2_CLAIMANT_COPY_BOUND = 0.0137
"""freMTPL2: at most this share of the rows with claims has a zero-claim twin with the same
features and exposure (D-132, spec §13.7); the bound for ``duplicate_rate``."""
FREMTPL2_EXPOSURE_ABOVE_ONE = 0.00181
"""freMTPL2: share of rows with exposure above 1 (D-132, spec §13.5); it sets
``exposure_error_rate``."""
FREMTPL2_MEAN_EXCESS = 0.114
"""freMTPL2: mean excess above 1 year of the rows with exposure above 1, in years (D-132)."""
OVERLAP_DAYS = 83
"""An ``overlap`` artefact adds O days, O uniform on 1..83 (spec §13.5, D-131)."""
SETTINGS: dict[str, dict[str, Any]] = {
    "default": {},
    "lognormal_tail": {
        "severity_family": "lognormal",
        "tail_prob": 0.05,
        "tail_alpha": 2.5,
        "freq_sev_dependence": 0.5,
    },
    "gamma_tail": {
        "severity_family": "gamma",
        "tail_prob": 0.05,
        "tail_alpha": 2.2,
        "freq_sev_dependence": -0.5,
    },
    "heavy_tail": {"severity_family": "gamma", "tail_prob": 0.05, "tail_alpha": 1.5},
}
"""Severity settings by name: knob overrides applied at every level.

``default`` is the level preset (gamma body, no tail, no dependence);
``lognormal_tail`` and ``gamma_tail`` are the two non-default settings of the
v0.2 acceptance protocol (spec §10.10); ``heavy_tail`` has a Pareto index
below 2 (infinite variance in the continuous distribution; the sampled
amounts come from a grid of 2**52 keys whose tail stops at the 1 - 2**-53
quantile, D-067, so their variance is finite but huge).
"""
QUANTILES = (0.5, 0.75, 0.9, 0.95, 0.99, 0.999)
"""Quantile levels of the claim amount."""
TOP_SHARES = (100, 1000)
"""The largest ``ceil(M / d)`` of the ``M`` claims, for each ``d``: the largest 1 % and 0.1 %."""
PARTIAL_YEAR_DAYS = "otherwise 1 + min(363, floor(364 * B)), B ~ Beta(a, b)"
"""The partial-year term of the exposure that `partial_year_exposure` assumes (spec §4.5)."""


def partial_year_exposure() -> float:
    """Return the mean exposure in years of a policy that does not run a full year (spec §4.5).

    Such a policy runs ``1 + min(363, floor(364 B))`` days of 365 with
    ``B ~ Beta(a, b)``. The parameters ``a`` and ``b`` are read from
    `insbench.portfolio.feature_dag`, so the value follows the generator.
    ``P(floor(364 B) >= k)`` is ``P(B >= k / 364)``, and ``min(363, .)``
    changes nothing since ``B < 1``.

    Returns
    -------
    float
        ``E[1 + min(363, floor(364 B))] / 365``.

    Raises
    ------
    RuntimeError
        If insbench describes the partial-year term otherwise than
        `PARTIAL_YEAR_DAYS`: the formula here would then be stale.

    Examples
    --------
    >>> round(partial_year_exposure(), 6)  # Beta(0.9, 1.3)
    0.409342

    The generator agrees:

    >>> from insbench.portfolio import sample_exposure
    >>> from insbench.rng import sample_stream
    >>> e = sample_exposure(
    ...     lambda name: sample_stream(0, "exposure", name), 1_000_000, full_year_share=0.0
    ... )
    >>> abs(float(e.mean()) - partial_year_exposure()) < 0.002  # about 7 standard errors
    True
    """
    exposure = feature_dag()["exposure"]
    if PARTIAL_YEAR_DAYS not in exposure["definition"]:
        raise RuntimeError(
            f"insbench defines the exposure as {exposure['definition']!r}, not with "
            f"{PARTIAL_YEAR_DAYS!r}; update partial_year_exposure in realism.py"
        )
    a = exposure["parameters"]["a"]
    b = exposure["parameters"]["b"]
    days = 1.0 + math.fsum(1.0 - float(betainc(a, b, k / 364)) for k in range(1, 364))
    return days / 365


PARTIAL_YEAR_EXPOSURE = partial_year_exposure()
"""Mean exposure in years of a policy that does not run a full year (`partial_year_exposure`)."""


class VersionError(ValueError):
    """An output file holds rows of other versions of insbench or numpy than expected."""


# --- statistics ------------------------------------------------------------------------


def quantile(ordered: Sequence[float], level: float) -> float:
    """Return a quantile of sorted values by linear interpolation between order statistics.

    The definition is numpy's default (Hyndman and Fan type 7): position
    ``(n - 1) * level`` in the sorted values, interpolated linearly.

    Parameters
    ----------
    ordered : sequence of float
        Values in increasing order, at least one.
    level : float
        Quantile level in ``[0, 1]``.

    Returns
    -------
    float
        The quantile.

    Raises
    ------
    ValueError
        If `ordered` is empty or `level` is outside ``[0, 1]``.

    Examples
    --------
    >>> quantile([1.0, 2.0, 3.0, 4.0], 0.5)
    2.5
    >>> quantile([1.0, 2.0, 3.0, 4.0], 1.0)
    4.0
    """
    if not ordered:
        raise ValueError("ordered must hold at least one value, got none")
    if not 0.0 <= level <= 1.0:
        raise ValueError(f"level must be in [0, 1], got {level}")
    position = (len(ordered) - 1) * level
    below = math.floor(position)
    if below + 1 >= len(ordered):
        return float(ordered[-1])
    return float(ordered[below] + (position - below) * (ordered[below + 1] - ordered[below]))


def top_share(ordered: Sequence[float], divisor: int) -> float:
    """Return the share of the total carried by the largest ``ceil(n / divisor)`` values.

    Parameters
    ----------
    ordered : sequence of float
        Non-negative values in increasing order, with a positive sum.
    divisor : int
        ``100`` for the largest 1 %, ``1000`` for the largest 0.1 %; at
        least 1.

    Returns
    -------
    float
        Sum of the largest ``ceil(n / divisor)`` values over the sum of all,
        in ``(0, 1]``. At least one value is always counted.

    Raises
    ------
    ValueError
        If `ordered` is empty, its sum is not positive or `divisor` is below 1.

    Examples
    --------
    >>> top_share([1.0, 1.0, 1.0, 7.0], 4)  # the largest of four values
    0.7
    >>> top_share([1.0, 1.0, 1.0, 7.0], 1000)  # still one value
    0.7
    """
    if divisor < 1:
        raise ValueError(f"divisor must be at least 1, got {divisor}")
    total = math.fsum(ordered)
    if not ordered or not total > 0.0:
        raise ValueError(
            f"ordered must have a positive sum, got {total} over {len(ordered)} values"
        )
    count = -(-len(ordered) // divisor)
    return math.fsum(ordered[-count:]) / total


def population_sd(values: Sequence[float]) -> float:
    """Return the standard deviation with divisor n (numpy's ``std``).

    Parameters
    ----------
    values : sequence of float
        At least one value.

    Returns
    -------
    float
        ``sqrt(sum((x - mean)**2) / n)``.

    Raises
    ------
    ValueError
        If `values` is empty.

    Examples
    --------
    >>> population_sd([1.0, 3.0])
    1.0
    """
    if not values:
        raise ValueError("values must hold at least one value, got none")
    mean = math.fsum(values) / len(values)
    return math.sqrt(math.fsum((value - mean) ** 2 for value in values) / len(values))


def pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Return the Pearson correlation of two sequences, or None when it is undefined.

    Parameters
    ----------
    x, y : sequence of float
        Paired values of equal length.

    Returns
    -------
    float or None
        The correlation; ``None`` with fewer than two pairs or when one
        sequence is constant.

    Raises
    ------
    ValueError
        If `x` and `y` differ in length.

    Examples
    --------
    >>> pearson([1.0, 2.0, 3.0], [2.0, 4.0, 7.0])  # doctest: +ELLIPSIS
    0.993...
    >>> pearson([1.0, 1.0], [2.0, 3.0]) is None
    True
    """
    if len(x) != len(y):
        raise ValueError(f"x and y must have equal length, got {len(x)} and {len(y)}")
    n = len(x)
    if n < 2:
        return None
    mean_x = math.fsum(x) / n
    mean_y = math.fsum(y) / n
    sxx = math.fsum((a - mean_x) ** 2 for a in x)
    syy = math.fsum((b - mean_y) ** 2 for b in y)
    if sxx == 0.0 or syy == 0.0:
        return None
    sxy = math.fsum((a - mean_x) * (b - mean_y) for a, b in zip(x, y, strict=True))
    return sxy / math.sqrt(sxx * syy)


def expected_mean_exposure(full_year_share: float) -> float:
    """Return the expected exposure of a policy in years (spec §4.5).

    A policy runs a full year with probability `full_year_share`, otherwise
    `PARTIAL_YEAR_EXPOSURE` years on average (`partial_year_exposure`).

    Parameters
    ----------
    full_year_share : float
        The knob ``full_year_share``, in ``[0, 1]``.

    Returns
    -------
    float
        ``full_year_share + (1 - full_year_share) * PARTIAL_YEAR_EXPOSURE``.

    Examples
    --------
    >>> round(expected_mean_exposure(0.25), 4)  # the level presets
    0.557
    """
    return full_year_share + (1.0 - full_year_share) * PARTIAL_YEAR_EXPOSURE


def exposure_above_one(full_year_share: float) -> tuple[float, float]:
    r"""Return :math:`P_{>1}` and the expected mean excess above 1 year (spec §13.5).

    An exposure artefact is an ``overlap`` with probability 1/2, which records
    :math:`D + O` days, :math:`O` uniform on 1..83 and independent of the
    clean days :math:`D`; the record exceeds one year iff :math:`D + O \ge
    366`. :math:`P_{>1}` is that probability for an ``overlap`` record, so
    the expected share of records with recorded exposure above 1 is
    ``exposure_error_rate / 2`` times :math:`P_{>1}`.

    Parameters
    ----------
    full_year_share : float
        The knob ``full_year_share``, in ``[0, 1]``.

    Returns
    -------
    tuple of float
        :math:`P_{>1}`, and the expected excess
        :math:`\mathbb E[(\tilde D - 365)/365 \mid \tilde D > 365]` in years.

    Examples
    --------
    >>> p, excess = exposure_above_one(0.25)  # the level-4 preset; spec §13.5
    >>> round(p, 7), round(excess, 4), round(0.0124 / 2 * p, 7)
    (0.2919872, 0.1085, 0.0018103)
    """
    exposure = feature_dag()["exposure"]
    a = exposure["parameters"]["a"]
    b = exposure["parameters"]["b"]
    days = np.arange(366 - OVERLAP_DAYS, 365)  # partial terms that an overlap can push past 365
    pmf = betainc(a, b, days / 364) - betainc(a, b, (days - 1) / 364)
    reach = days - (365 - OVERLAP_DAYS)  # overlaps O >= 366 - d: d - 282 of the 83
    partial = 1.0 - full_year_share
    p_above = full_year_share + partial * float(np.sum(pmf * reach)) / OVERLAP_DAYS
    full_excess = (OVERLAP_DAYS + 1) / 2  # a full year: the excess is O, mean 42 days
    partial_excess = float(np.sum(pmf * reach * (reach + 1))) / (2 * OVERLAP_DAYS)
    excess_days = full_year_share * full_excess + partial * partial_excess
    return p_above, excess_days / (365 * p_above)


# --- run -------------------------------------------------------------------------------


def available_levels() -> list[int]:
    """Return the levels that this version of insbench implements.

    Returns
    -------
    list of int
        The levels that `insbench.list_levels` marks as available, in
        increasing order.

    Examples
    --------
    >>> available_levels()
    [0, 1, 2, 3, 4]
    """
    levels = list_levels()
    return sorted(int(level) for level in levels.loc[levels["available"], "level"])


def versions() -> tuple[str, str]:
    """Return the versions of insbench and numpy that generate tasks in this process.

    numpy's version is read from the installed package's metadata.

    Returns
    -------
    tuple of str
        ``(insbench version, numpy version)``.
    """
    return insbench.__version__, importlib.metadata.version("numpy")


def row_versions(row: dict[str, Any]) -> tuple[str | None, str | None]:
    """Return the versions of insbench and numpy recorded in an output line.

    Parameters
    ----------
    row : dict
        An output line of ``run``.

    Returns
    -------
    tuple
        ``(insbench_version, numpy_version)``; ``None`` for a field that a
        line of an older version of this script does not have.

    Examples
    --------
    >>> row_versions({"insbench_version": "0.2.0", "numpy_version": "2.1.3"})
    ('0.2.0', '2.1.3')
    >>> row_versions({"level": 0})
    (None, None)
    """
    return row.get("insbench_version"), row.get("numpy_version")


def describe_versions(pair: tuple[str | None, str | None]) -> str:
    """Describe a pair of versions of insbench and numpy in words.

    Parameters
    ----------
    pair : tuple
        ``(insbench version, numpy version)``, as from `row_versions`.

    Returns
    -------
    str
        For example ``"insbench 0.2.0, numpy 2.1.3"``; ``"no recorded
        versions (older realism.py)"`` for a line of an older version of
        this script.

    Examples
    --------
    >>> describe_versions(("0.2.0", "2.1.3"))
    'insbench 0.2.0, numpy 2.1.3'
    >>> describe_versions((None, None))
    'no recorded versions (older realism.py)'
    """
    insbench_version, numpy_version = pair
    if insbench_version is None and numpy_version is None:
        return "no recorded versions (older realism.py)"
    return f"insbench {insbench_version or 'not recorded'}, numpy {numpy_version or 'not recorded'}"


def describe_rows(pair: tuple[str | None, str | None]) -> str:
    """Describe the rows of an output file written with a pair of versions, in words.

    Parameters
    ----------
    pair : tuple
        ``(insbench version, numpy version)``, as from `row_versions`.

    Returns
    -------
    str
        A phrase that starts in lower case.

    Examples
    --------
    >>> describe_rows(("0.2.0", "2.1.3"))
    'rows written with insbench 0.2.0, numpy 2.1.3'
    >>> describe_rows((None, None))
    'rows without recorded versions (older realism.py)'
    """
    if pair == (None, None):
        return "rows without recorded versions (older realism.py)"
    return f"rows written with {describe_versions(pair)}"


def overrides_key(overrides: dict[str, Any]) -> str:
    """Return a canonical JSON text of `overrides`, used to group and resume tasks.

    Parameters
    ----------
    overrides : dict
        Knob overrides.

    Returns
    -------
    str
        Sorted-key JSON; ``"{}"`` for no overrides.

    Examples
    --------
    >>> overrides_key({"tail_prob": 0.05, "severity_family": "gamma"})
    '{"severity_family": "gamma", "tail_prob": 0.05}'
    """
    return json.dumps(overrides, sort_keys=True)


def parse_override(text: str) -> tuple[str, Any]:
    """Parse one ``--override KEY=VALUE`` as ``score_table.parse_override`` (spec §14.3.8).

    ``KEY`` must be in `insbench.config.KNOB_NAMES`; ``VALUE`` is parsed as
    JSON, otherwise taken as a string.

    Raises
    ------
    argparse.ArgumentTypeError
        If there is no ``=`` or ``KEY`` is not a knob.

    Examples
    --------
    >>> parse_override("severity_family=lognormal"), parse_override("tail_prob=0.05")
    (('severity_family', 'lognormal'), ('tail_prob', 0.05))
    """
    key, separator, value = text.partition("=")
    if not separator or key not in KNOB_NAMES:
        raise argparse.ArgumentTypeError(
            f"expected KEY=VALUE with KEY one of the knobs (insbench.config.KNOB_NAMES), "
            f"got {text!r}"
        )
    try:
        return key, json.loads(value)
    except json.JSONDecodeError:
        return key, value


def setting_overrides(setting: str, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the overrides of a task: the setting's, then the ``--override`` knobs `extra`."""
    return {**SETTINGS[setting], **(extra or {})}


def sampling_key(seed: int | None) -> str:
    """Describe how the sample seed of a world is chosen, used to group and resume tasks.

    Parameters
    ----------
    seed : int or None
        A sample seed for every world, or ``None`` for ``seed = dgp_seed``.

    Returns
    -------
    str
        ``"seed = dgp_seed"`` or ``"seed = <seed>"``.

    Examples
    --------
    >>> sampling_key(None), sampling_key(0)
    ('seed = dgp_seed', 'seed = 0')
    """
    return "seed = dgp_seed" if seed is None else f"seed = {seed}"


def describe_task(job: tuple[Any, ...]) -> dict[str, Any]:
    """Generate one task and compute its portfolio statistics.

    Parameters
    ----------
    job : tuple
        ``(level, setting, dgp_seed, seed, n_policies)``, optionally followed
        by the ``--override`` knobs (a dict); ``setting`` is a key of
        `SETTINGS`, ``seed`` ``None`` means ``seed = dgp_seed``.

    Returns
    -------
    dict
        One output line. Identification: ``level``, ``setting``,
        ``overrides`` (canonical JSON), ``dgp_seed``, ``seed``, ``sampling``,
        ``n_policies``, ``insbench_version``, ``numpy_version`` (`versions`),
        ``make_task_s``, ``describe_s``. Targets (knobs): ``target_freq``,
        ``target_sev``, ``target_pp`` (their product), ``signal_strength``,
        ``sev_signal_strength``, ``target_full_year_share`` (the knob
        ``full_year_share``) and ``target_mean_exposure``
        (`expected_mean_exposure`). Statistics, all over the policies of the
        task:

        * ``n_claims``, ``total_exposure``, ``total_amount``;
        * ``observed_frequency`` (``sum N / sum e``), ``expected_frequency``
          (``sum e*lambda / sum e``), ``claim_share`` (policies with a claim);
        * ``mean_exposure`` (``sum e / n``) and ``full_year_share`` (policies
          with an exposure of exactly one year);
        * ``amount_mean`` (the observed severity ``sum amount / sum N``),
          ``amount_q50`` ... ``amount_q99.9`` (`quantile`), ``amount_cv``
          (population sd over mean), ``top_1pct_share``,
          ``top_0.1pct_share`` (`top_share`), ``largest_claim_share``;
        * ``expected_severity`` (``sum e*lambda*mu / sum e*lambda``) and
          ``severity_ratio`` (observed over expected);
          ``observed_pure_premium`` (``sum amount / sum e``),
          ``expected_pure_premium`` (``sum e*pp / sum e``),
          ``pure_premium_ratio``;
        * ``sd_log_lambda``, ``sd_log_mu``, ``sd_log_pp`` (population sd over
          policies, unweighted) and ``corr_log_lambda_log_mu`` (Pearson,
          unweighted);
        * ``oracle_gini_frequency``, ``oracle_gini_severity``,
          ``oracle_gini_pure_premium``: ``oracle_gini`` of the reports of
          ``Task.evaluate``, ``evaluate_severity`` and
          ``evaluate_pure_premium`` (exposure, expected claims and exposure
          as weights);
        * over the policies with at least one claim (``n_claiming``, of
          which ``n_multi_claim`` have two or more): ``corr_count_mean_amount``,
          the Pearson correlation of the claim count ``N`` and the mean amount
          ``S / N``; ``corr_count_amount_ratio``, the same with ``S / (N *
          mu_true)``, which removes the features; ``multi_claim_relativity``,
          ``sum S / sum N*mu_true`` over policies with ``N >= 2`` divided by the
          same over policies with ``N = 1``. Without dependence its expectation
          is 1; with ``freq_sev_dependence`` rho and frailty variance phi it is
          about ``(1/phi + 1 + rho) / (1/phi + 1)`` (two claims against one).

        Statistics of the amounts are ``None`` for a task without claims.
        For a task with data defects all of these are computed on the clean
        policies (``task.clean_data(task.data)``), and the line adds the
        realised defects of the observed records (`defect_statistics`).
    """
    level, setting, dgp_seed, seed, n_policies, *rest = job
    overrides = setting_overrides(setting, rest[0] if rest else None)
    sample_seed = dgp_seed if seed is None else seed
    start = time.perf_counter()
    task = make_task(
        level, n_policies=n_policies, dgp_seed=dgp_seed, seed=sample_seed, overrides=overrides
    )
    made = time.perf_counter()
    knobs = task.knobs
    data = task.data
    defects = defect_statistics(task) if has_defects(knobs) else {}
    if defects:
        data = task.clean_data(data)  # the generator's policies, as at levels 0-3
    truth = task.truth(data)
    exposure: list[float] = data.exposure.tolist()
    counts: list[int] = data.claim_count.tolist()
    lam: list[float] = truth["lambda_true"].tolist()
    mu: list[float] = truth["mu_true"].tolist()
    pp: list[float] = truth["pp_true"].tolist()
    claims = data.claims
    if claims is None:  # Task.data always carries its claims (spec §10.5)
        raise RuntimeError("task.data has no claims table; please report")
    claim_policy: list[int] = claims["policy_id"].tolist()
    amounts: list[float] = claims["amount"].tolist()

    n = len(exposure)
    n_claims = len(amounts)
    total_exposure = math.fsum(exposure)
    expected_claims = [e * rate for e, rate in zip(exposure, lam, strict=True)]
    total_expected = math.fsum(expected_claims)
    total_amount = math.fsum(amounts)
    log_lam = [math.log(value) for value in lam]
    log_mu = [math.log(value) for value in mu]
    insbench_version, numpy_version = versions()

    row: dict[str, Any] = {
        "level": level,
        "setting": setting,
        "overrides": overrides_key(overrides),
        "dgp_seed": dgp_seed,
        "seed": sample_seed,
        "sampling": sampling_key(seed),
        "n_policies": n,
        "insbench_version": insbench_version,
        "numpy_version": numpy_version,
        "target_freq": knobs["target_freq"],
        "target_sev": knobs["target_sev"],
        "target_pp": knobs["target_freq"] * knobs["target_sev"],
        "signal_strength": knobs["signal_strength"],
        "sev_signal_strength": knobs["sev_signal_strength"],
        "target_full_year_share": knobs["full_year_share"],
        "target_mean_exposure": expected_mean_exposure(knobs["full_year_share"]),
        "n_claims": n_claims,
        "total_exposure": total_exposure,
        "total_amount": total_amount,
        "observed_frequency": n_claims / total_exposure,
        "expected_frequency": total_expected / total_exposure,
        "claim_share": sum(count > 0 for count in counts) / n,
        "mean_exposure": total_exposure / n,
        "full_year_share": sum(e == 1.0 for e in exposure) / n,
        "expected_severity": math.fsum(c * m for c, m in zip(expected_claims, mu, strict=True))
        / total_expected,
        "observed_pure_premium": total_amount / total_exposure,
        "expected_pure_premium": math.fsum(e * p for e, p in zip(exposure, pp, strict=True))
        / total_exposure,
        "sd_log_lambda": population_sd(log_lam),
        "sd_log_mu": population_sd(log_mu),
        "sd_log_pp": population_sd([math.log(value) for value in pp]),
        "corr_log_lambda_log_mu": pearson(log_lam, log_mu),
        "oracle_gini_frequency": task.evaluate(truth["lambda_true"], on=data).oracle_gini,
        "oracle_gini_severity": task.evaluate_severity(truth["mu_true"], on=data).oracle_gini,
        "oracle_gini_pure_premium": task.evaluate_pure_premium(
            truth["pp_true"], on=data
        ).oracle_gini,
    }
    row["pure_premium_ratio"] = row["observed_pure_premium"] / row["expected_pure_premium"]

    amount_keys = [
        "amount_mean",
        "severity_ratio",
        *(f"amount_q{100 * q:g}" for q in QUANTILES),
        "amount_cv",
        *(f"top_{100 / divisor:g}pct_share" for divisor in TOP_SHARES),
        "largest_claim_share",
        "corr_count_mean_amount",
        "corr_count_amount_ratio",
        "multi_claim_relativity",
    ]
    row.update(dict.fromkeys(amount_keys))
    if n_claims:
        ordered = sorted(amounts)
        mean = total_amount / n_claims
        row["amount_mean"] = mean
        row["severity_ratio"] = mean / row["expected_severity"]
        for q in QUANTILES:
            row[f"amount_q{100 * q:g}"] = quantile(ordered, q)
        row["amount_cv"] = population_sd(ordered) / mean
        for divisor in TOP_SHARES:
            row[f"top_{100 / divisor:g}pct_share"] = top_share(ordered, divisor)
        row["largest_claim_share"] = ordered[-1] / total_amount

        policy_total = [0.0] * n
        for policy_id, amount in zip(claim_policy, amounts, strict=True):
            policy_total[policy_id - 1] += amount
        claiming = [i for i in range(n) if counts[i] > 0]
        count_x = [float(counts[i]) for i in claiming]
        row["corr_count_mean_amount"] = pearson(
            count_x, [policy_total[i] / counts[i] for i in claiming]
        )
        row["corr_count_amount_ratio"] = pearson(
            count_x, [policy_total[i] / (counts[i] * mu[i]) for i in claiming]
        )
        single = [i for i in claiming if counts[i] == 1]
        multi = [i for i in claiming if counts[i] >= 2]
        if single and multi:
            single_ratio = math.fsum(policy_total[i] for i in single) / math.fsum(
                mu[i] for i in single
            )
            multi_ratio = math.fsum(policy_total[i] for i in multi) / math.fsum(
                counts[i] * mu[i] for i in multi
            )
            row["multi_claim_relativity"] = multi_ratio / single_ratio
        row["n_claiming"] = len(claiming)
        row["n_multi_claim"] = len(multi)
    else:
        row["n_claiming"] = 0
        row["n_multi_claim"] = 0
    row.update(defects)
    row["make_task_s"] = round(made - start, 3)
    row["describe_s"] = round(time.perf_counter() - made, 3)
    return row


def has_defects(knobs: Any) -> bool:
    """Return whether resolved `knobs` (a mapping, as ``Task.knobs``) give data defects (§13.3).

    Examples
    --------
    >>> from insbench.config import resolve_knobs
    >>> has_defects(resolve_knobs(3).to_dict()), has_defects(resolve_knobs(4).to_dict())
    (False, True)
    """
    return any(knobs[name] > 0.0 for name in DEFECT_KNOBS)


def defect_statistics(task: Any) -> dict[str, Any]:
    """Return the realised data defects of a task's observed records (spec §13.4-§13.7).

    Parameters
    ----------
    task : insbench.Task
        A task with data defects (at least one defect knob positive; the
        statistics of a defect whose knob is 0 are ``None``, the recorded
        total exposure is then summed over the records).

    Returns
    -------
    dict
        The knobs ``missing_rate``, ``error_rate``, ``duplicate_rate``,
        ``exposure_error_rate``; the model's expectations
        ``expected_exposure_above_one`` (``exposure_error_rate / 2`` times
        :math:`P_{>1}`, `exposure_above_one`) and ``expected_mean_excess``;
        and, over the observed records ``task.data``: ``n_records``;
        ``copy_share`` (copies over policies); ``claimant_copy_share`` (the
        share of the policies with claims that have a zero-claim copy, the
        quantity of freMTPL2's 1.37 % bound); ``missing_cell_share`` and
        ``missing_row_share`` (of the card, spec §13.11);
        ``changed_cell_share`` (cells changed by an input error over
        :math:`n` times the eligible columns; no-ops excluded, so somewhat
        below ``error_rate``); ``inconsistent_records`` (records with a
        consistency rule broken, summed over the rules);
        ``exposure_above_one_share`` (records, copies included, with
        recorded exposure above 1) and ``mean_excess`` (their mean recorded
        exposure minus 1, ``None`` without one); ``recorded_frequency``
        (claims over the recorded exposure) and
        ``recorded_exposure_ratio`` (recorded over clean total exposure).
    """
    knobs = task.knobs
    observed = task.card().calibration["achieved"]["observed"]
    records = task.data
    ids = np.asarray(records.policy_id)
    is_copy = ids >= COPY_ID_OFFSET
    copied = ids[is_copy] - COPY_ID_OFFSET
    claimants = ids[~is_copy & (np.asarray(records.claim_count) > 0)]
    exposure = np.asarray(records.exposure, dtype=float)
    above = exposure > 1.0
    n = task.n_policies
    cells = n * len(error_columns(records.X.columns))
    # A block of the card is None when its defect knob is 0 (spec §13.11); so is its statistic.
    missing, errors = observed["missing"], observed["errors"]
    changed = (
        None
        if errors is None
        else sum(sum(forms.values()) for forms in errors["changed_cells"].values())
    )
    p_above, excess = exposure_above_one(knobs["full_year_share"])
    clean_total = float(np.sum(task.clean_data(records).exposure))
    recorded_total = (
        math.fsum(exposure.tolist())
        if observed["exposure"] is None
        else float(observed["exposure"]["recorded_total_exposure"])
    )
    return {
        **{name: knobs[name] for name in DEFECT_KNOBS},
        "expected_exposure_above_one": knobs["exposure_error_rate"] / 2 * p_above,
        "expected_mean_excess": excess,
        "fremtpl2_claimant_copy_bound": FREMTPL2_CLAIMANT_COPY_BOUND,
        "fremtpl2_exposure_above_one": FREMTPL2_EXPOSURE_ABOVE_ONE,
        "fremtpl2_mean_excess": FREMTPL2_MEAN_EXCESS,
        "n_records": int(observed["n_rows"]),
        "copy_share": int(observed["n_copies"]) / n,
        "claimant_copy_share": (
            float(np.isin(claimants, copied).mean()) if claimants.size else None
        ),
        "missing_cell_share": None if missing is None else float(missing["cell_share"]),
        "missing_row_share": None if missing is None else float(missing["row_share"]),
        "changed_cell_share": changed / cells if changed is not None and cells else None,
        "inconsistent_records": (
            None if errors is None else int(sum(errors["inconsistent"].values()))
        ),
        "exposure_above_one_share": float(above.mean()),
        "mean_excess": float(np.mean(exposure[above] - 1.0)) if above.any() else None,
        "recorded_frequency": float(observed["recorded_frequency"]),
        "recorded_exposure_ratio": recorded_total / clean_total,
    }


def resume_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Return what identifies a task of an output file: equal keys are the same computation.

    Parameters
    ----------
    row : dict
        An output line of ``run``.

    Returns
    -------
    tuple
        ``(level, setting, overrides, dgp_seed, sampling, n_policies,
        insbench_version, numpy_version)``; the versions are ``None`` in a
        line that does not record them (`row_versions`).

    Examples
    --------
    >>> resume_key({"level": 1, "setting": "default", "overrides": "{}", "dgp_seed": 3,
    ...             "sampling": "seed = dgp_seed", "n_policies": 200000,
    ...             "insbench_version": "0.2.0", "numpy_version": "2.1.3", "n_claims": 11000})
    (1, 'default', '{}', 3, 'seed = dgp_seed', 200000, '0.2.0', '2.1.3')
    """
    return (
        row["level"],
        row["setting"],
        row["overrides"],
        row["dgp_seed"],
        row["sampling"],
        row["n_policies"],
        *row_versions(row),
    )


def read_rows(path: str) -> list[dict[str, Any]]:
    """Read the JSON lines of `path`; a missing file has no rows.

    Parameters
    ----------
    path : str
        Output file of ``run``.

    Returns
    -------
    list of dict
        One dict per task.
    """
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def run(
    path: str,
    levels: Iterable[int],
    settings: Iterable[str],
    dgp_seeds: Iterable[int],
    n_policies: int,
    workers: int,
    *,
    seed: int | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> int:
    """Describe every missing task and append it to `path`.

    Parameters
    ----------
    path : str
        Output file (JSON lines), created if missing.
    levels : iterable of int
        Levels to run, among `available_levels`.
    settings : iterable of str
        Keys of `SETTINGS` to run at each level.
    dgp_seeds : iterable of int
        Worlds to run for each level and setting; valid seeds
        (`insbench.rng.check_seed`), none of the reserved ranges of
        `ACCEPTANCE_RANGES` (1000-1019, 2000-2019, 3000-3019, 4000-4019,
        5000-5019, 10000-10999).
    n_policies : int
        Policies per task, at least 1 (`insbench.config.check_n_policies`).
    workers : int
        Number of worker processes, at least 1; 1 runs in this process.
    seed : int, optional
        Sample seed of every world (`insbench.rng.check_seed`), none of the
        ranges of `ACCEPTANCE_RANGES`; by default ``seed = dgp_seed``.
    overrides : mapping, optional
        The ``--override`` knobs, on top of each setting's
        (`setting_overrides`).

    Returns
    -------
    int
        Number of tasks described by this call.

    Raises
    ------
    TypeError
        If `n_policies`, `workers`, `seed` or a world is not an integer.
    ValueError
        If `n_policies`, `workers`, `seed` or a world is out of range,
        `dgp_seeds` contains an acceptance world or `seed` is one, `levels` a
        level that this
        version of insbench does not implement or `settings` an unknown name.
    VersionError
        If `path` holds rows of other versions of insbench or numpy than
        this process uses (`versions`).

    Notes
    -----
    Repeated levels, settings and worlds are run once, in the order of their
    first appearance. Every argument is checked before `path` is opened, so
    invalid arguments leave no file behind.

    Examples
    --------
    >>> import tempfile
    >>> path = os.path.join(tempfile.mkdtemp(), "realism.jsonl")
    >>> run(path, [0], ["default"], [0], 0, 1)
    Traceback (most recent call last):
        ...
    ValueError: n_policies must be an integer >= 1, got 0
    >>> run(path, [0], ["default"], [0], 1000, 0)
    Traceback (most recent call last):
        ...
    ValueError: workers must be at least 1, got 0
    >>> os.path.exists(path)
    False
    """
    n_policies = check_n_policies(n_policies)
    if isinstance(workers, bool) or not isinstance(workers, int):
        raise TypeError(f"workers must be an int, got {type(workers).__name__}")
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    if seed is not None:
        seed = check_seed(seed, "seed")
    seeds = [check_seed(dgp_seed, "dgp_seed") for dgp_seed in dict.fromkeys(dgp_seeds)]
    acceptance = sorted(
        dgp_seed for dgp_seed in seeds if any(dgp_seed in worlds for worlds, _ in ACCEPTANCE_RANGES)
    )
    if acceptance:
        raise ValueError(
            "dgp_seed must not be one of the reserved worlds 1000-1019, 2000-2019, 3000-3019, "
            f"4000-4019, 5000-5019 and 10000-10999, got {acceptance}: the realism report "
            "informs calibration, which uses tuning worlds only (D-023, D-090, D-129, D-157)"
        )
    if any(seed in worlds for worlds, _ in ACCEPTANCE_RANGES):
        raise ValueError(
            f"seed must not be the sample seed of a reserved world, got {seed}: a portfolio "
            "is a function of its sample seed (D-058, D-090, D-129, D-157)"
        )
    level_list = list(dict.fromkeys(levels))
    available = available_levels()
    unavailable = [level for level in level_list if level not in available]
    if unavailable:
        raise ValueError(
            f"levels must be among {available} (insbench {insbench.__version__}), got {unavailable}"
        )
    names = list(dict.fromkeys(settings))
    unknown = [name for name in names if name not in SETTINGS]
    if unknown:
        raise ValueError(f"settings must be among {sorted(SETTINGS)}, got {unknown}")
    rows = read_rows(path)
    current = versions()
    other = sorted({row_versions(row) for row in rows} - {current}, key=str)
    if other:
        raise VersionError(
            f"{path} holds {'; '.join(map(describe_rows, other))}, but this process uses "
            f"{describe_versions(current)}; their worlds may differ, start a new file"
        )
    sampling = sampling_key(seed)
    done = {resume_key(row) for row in rows}
    extra = dict(overrides) if overrides else None
    keys = {name: overrides_key(setting_overrides(name, extra)) for name in names}
    jobs: list[tuple[Any, ...]] = [
        (level, name, dgp_seed, seed, n_policies, *([extra] if extra else []))
        for level in level_list
        for name in names
        for dgp_seed in seeds
        if (level, name, keys[name], dgp_seed, sampling, n_policies, *current) not in done
    ]
    with open(path, "a", encoding="utf-8") as handle:
        if workers == 1:
            for row in map(describe_task, jobs):
                handle.write(json.dumps(row) + "\n")
                handle.flush()
        else:
            context = multiprocessing.get_context("spawn")
            with context.Pool(workers) as pool:
                for row in pool.imap_unordered(describe_task, jobs):
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
    return len(jobs)


# --- summary ---------------------------------------------------------------------------


def seed_ranges(seeds: Iterable[int]) -> str:
    """Describe a set of integers as comma-separated ranges.

    Parameters
    ----------
    seeds : iterable of int
        The integers, at least one.

    Returns
    -------
    str
        The ranges in increasing order.

    Examples
    --------
    >>> seed_ranges([3, 0, 1, 2, 7])
    '0-3, 7'
    """
    parts: list[str] = []
    ordered = sorted(set(seeds))
    first = previous = ordered[0]
    for value in [*ordered[1:], None]:
        if value is not None and value == previous + 1:
            previous = value
            continue
        parts.append(str(first) if first == previous else f"{first}-{previous}")
        if value is not None:
            first = previous = value
    return ", ".join(parts)


def _whole(value: float) -> str:
    return f"{value:,.0f}"


def _percent(value: float) -> str:
    return f"{100 * value:.2f} %"


def _fixed(digits: int) -> Callable[[float], str]:
    """Format with `digits` decimals and a typographic minus, as docs/calibration.md does."""

    def fmt(value: float) -> str:
        text = f"{value:.{digits}f}"
        if float(text) == 0.0:
            text = text.removeprefix("-")  # no "-0.000"
        return text.replace("-", "\N{MINUS SIGN}")

    return fmt


ROWS: tuple[tuple[str, str, Callable[[float], str], str | None], ...] = (
    ("n_claims", "Claims", _whole, None),
    ("observed_frequency", "Claim frequency ΣN / Σe", _fixed(4), "target_freq"),
    ("expected_frequency", "Expected frequency Σeλ / Σe", _fixed(4), "target_freq"),
    ("claim_share", "Share of policies with ≥ 1 claim", _percent, None),
    ("mean_exposure", "Mean exposure Σe / n (years)", _fixed(4), "target_mean_exposure"),
    ("full_year_share", "Share of full-year policies", _percent, "target_full_year_share"),
    ("amount_mean", "Observed severity ΣS / ΣN", _whole, "target_sev"),
    ("expected_severity", "Expected severity Σeλ·mu_true / Σeλ", _whole, "target_sev"),
    ("severity_ratio", "Observed / expected severity", _fixed(3), None),
    ("amount_q50", "Median claim amount", _whole, None),
    ("amount_q75", "75 % quantile", _whole, None),
    ("amount_q90", "90 % quantile", _whole, None),
    ("amount_q95", "95 % quantile", _whole, None),
    ("amount_q99", "99 % quantile", _whole, None),
    ("amount_q99.9", "99.9 % quantile", _whole, None),
    ("amount_cv", "CV of claim amounts", _fixed(2), None),
    ("top_1pct_share", "Share of total from largest 1 % of claims", _percent, None),
    ("top_0.1pct_share", "Share of total from largest 0.1 % of claims", _percent, None),
    ("largest_claim_share", "Largest claim share", _percent, None),
    ("observed_pure_premium", "Observed pure premium ΣS / Σe", _fixed(1), "target_pp"),
    ("expected_pure_premium", "Expected pure premium Σe·pp_true / Σe", _fixed(1), "target_pp"),
    ("pure_premium_ratio", "Observed / expected pure premium", _fixed(3), None),
    ("sd_log_lambda", "sd of log λ", _fixed(3), "signal_strength"),
    ("sd_log_mu", "sd of log mu_true", _fixed(3), "sev_signal_strength"),
    ("sd_log_pp", "sd of log pp_true", _fixed(3), None),
    ("corr_log_lambda_log_mu", "corr(log λ, log mu_true)", _fixed(3), None),
    ("oracle_gini_frequency", "Oracle Gini, frequency", _fixed(3), None),
    ("oracle_gini_severity", "Oracle Gini, severity", _fixed(3), None),
    ("oracle_gini_pure_premium", "Oracle Gini, pure premium", _fixed(3), None),
    ("corr_count_mean_amount", "corr(N, S/N)", _fixed(3), None),
    ("corr_count_amount_ratio", "corr(N, S/(N·mu_true))", _fixed(3), None),
    ("multi_claim_relativity", "Obs./exp. severity, N ≥ 2 vs N = 1", _fixed(3), None),
)
"""Rows of the summary table: key of the output line, label, format, key of the target."""
DEFECT_ROWS: tuple[tuple[str, str, Callable[[float], str], str | None, str | None], ...] = (
    ("n_records", "Records (policies and copies)", _whole, None, None),
    ("copy_share", "Copies per policy", _percent, "duplicate_rate", None),
    (
        "claimant_copy_share",
        "Policies with claims that have a zero-claim copy",
        _percent,
        "duplicate_rate",
        "fremtpl2_claimant_copy_bound",
    ),
    ("missing_cell_share", "Missing cells (eligible columns)", _percent, "missing_rate", None),
    ("missing_row_share", "Records with a missing value", _percent, None, None),
    ("changed_cell_share", "Cells changed by an input error", _percent, "error_rate", None),
    ("inconsistent_records", "Broken consistency rules (records)", _whole, None, None),
    (
        "exposure_above_one_share",
        "Records with recorded exposure > 1",
        lambda value: f"{100 * value:.3f} %",
        "expected_exposure_above_one",
        "fremtpl2_exposure_above_one",
    ),
    (
        "mean_excess",
        "Mean excess above 1 year (years)",
        _fixed(4),
        "expected_mean_excess",
        "fremtpl2_mean_excess",
    ),
    ("recorded_frequency", "Recorded frequency ΣN / Σ recorded e", _fixed(4), None, None),
    (
        "recorded_exposure_ratio",
        "Recorded / clean total exposure (copies included)",
        _fixed(4),
        None,
        None,
    ),
)
"""Rows of the defect table (level 4): key, label, format, key of the knob or expectation, key
of the freMTPL2 aggregate (D-132; "≤" for the bound of the claimant copies)."""


def _cell(values: list[float], fmt: Callable[[float], str]) -> str:
    """Format the median and range of `values` as ``median [min, max]``."""
    if not values:
        return "—"
    return f"{fmt(statistics.median(values))} [{fmt(min(values))}, {fmt(max(values))}]"


def mean_and_error(values: Sequence[float]) -> tuple[float, float]:
    """Return the mean of `values` and its standard error.

    Parameters
    ----------
    values : sequence of float
        At least two values.

    Returns
    -------
    tuple of float
        The mean and ``s / sqrt(n)``, with ``s`` the sample standard
        deviation (divisor ``n - 1``).

    Raises
    ------
    ValueError
        If `values` holds fewer than two values.

    Examples
    --------
    >>> mean_and_error([1.0, 2.0, 3.0, 4.0])  # doctest: +ELLIPSIS
    (2.5, 0.645...)
    """
    if len(values) < 2:
        raise ValueError(f"values must hold at least two values, got {len(values)}")
    return statistics.fmean(values), statistics.stdev(values) / math.sqrt(len(values))


def summarize_group(
    setting: str, overrides: str, sampling: str, n_policies: int, rows: list[dict[str, Any]]
) -> str:
    """Format the summary of one setting, sample seeds and size as Markdown.

    Parameters
    ----------
    setting : str
        Name of the setting.
    overrides : str
        Canonical JSON text of its overrides.
    sampling : str
        How the sample seeds were chosen (see `sampling_key`).
    n_policies : int
        Policies per task.
    rows : list of dict
        Output lines of ``run``, one per level and world.

    Returns
    -------
    str
        A heading, the worlds per level, a table with a row per statistic
        and a column per level (median [min, max] over worlds), the mean and
        standard error over worlds of ``multi_claim_relativity`` and the
        time per task.
    """
    by_level: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_level[row["level"]].append(row)
    levels = sorted(by_level)
    worlds = "; ".join(
        f"level {level}: {len(by_level[level])} worlds, dgp_seed "
        f"{seed_ranges(row['dgp_seed'] for row in by_level[level])}"
        for level in levels
    )
    lines = [
        f"### Setting `{setting}`: overrides {overrides}",
        "",
        f"{n_policies:,} policies, {sampling}; {worlds}. Median [min, max] over worlds.",
        "",
        "| Statistic | Target | " + " | ".join(f"Level {level}" for level in levels) + " |",
        "| --- | ---: | " + " | ".join("---:" for _ in levels) + " |",
    ]
    for key, label, fmt, target_key in ROWS:
        targets = (
            {row[target_key] for row in rows if row.get(target_key) is not None}
            if target_key
            else set()
        )
        target = fmt(targets.pop()) if len(targets) == 1 else ("varies" if targets else "")
        cells = [
            _cell([row[key] for row in by_level[level] if row.get(key) is not None], fmt)
            for level in levels
        ]
        lines.append(f"| {label} | {target} | " + " | ".join(cells) + " |")
    defect_levels = [level for level in levels if any("n_records" in r for r in by_level[level])]
    if defect_levels:
        lines += ["", *defect_table(by_level, defect_levels)]
    relativity = []
    for level in levels:
        values = [
            row["multi_claim_relativity"]
            for row in by_level[level]
            if row.get("multi_claim_relativity") is not None
        ]
        if len(values) >= 2:
            mean, error = mean_and_error(values)
            relativity.append(f"level {level} {mean:.4f} ± {error:.4f}")
    lines.append("")
    if relativity:
        lines.append(
            "Obs./exp. severity, N ≥ 2 vs N = 1, mean ± standard error over worlds: "
            + "; ".join(relativity)
            + "."
        )
    seconds = [row["make_task_s"] + row["describe_s"] for row in rows]
    lines.append(
        f"Seconds per task, generation and description: median "
        f"{statistics.median(seconds):.2f}, mean {statistics.fmean(seconds):.2f} "
        f"(total {math.fsum(seconds):.0f} s for {len(rows)} tasks, summed over processes)."
    )
    return "\n".join(lines)


def defect_table(by_level: dict[int, list[dict[str, Any]]], levels: list[int]) -> list[str]:
    """Format the realised data defects of the levels with defects (`DEFECT_ROWS`) as Markdown.

    Parameters
    ----------
    by_level : dict
        Output lines of one setting, sample seeds and size, by level.
    levels : list of int
        The levels whose tasks have data defects.

    Returns
    -------
    list of str
        A sentence and a table with a row per statistic: the knob or the
        model's expectation, the freMTPL2 aggregate of D-132 where there is
        one, and per level the median [min, max] over worlds.
    """
    with_defects = [row for level in levels for row in by_level[level]]
    lines = [
        "Data defects of the observed records (spec §13; the statistics above are computed on "
        "the clean policies of these levels). freMTPL2: the aggregates of D-132 (OpenML 41214).",
        "",
        "| Defect | Knob / expectation | freMTPL2 | "
        + " | ".join(f"Level {level}" for level in levels)
        + " |",
        "| --- | ---: | ---: | " + " | ".join("---:" for _ in levels) + " |",
    ]
    for key, label, fmt, knob_key, source_key in DEFECT_ROWS:
        knobs: set[float] = set()
        sources: set[float] = set()
        for row in with_defects:
            for found, name in ((knobs, knob_key), (sources, source_key)):
                if name is not None and row.get(name) is not None:
                    found.add(row[name])
        knob = fmt(knobs.pop()) if len(knobs) == 1 else ("varies" if knobs else "")
        source = fmt(sources.pop()) if len(sources) == 1 else ""
        if source and key == "claimant_copy_share":
            source = f"≤ {source}"
        cells = [
            _cell([row[key] for row in by_level[level] if row.get(key) is not None], fmt)
            for level in levels
        ]
        lines.append(f"| {label} | {knob} | {source} | " + " | ".join(cells) + " |")
    return lines


def summary(path: str) -> str:
    """Summarize an output file of ``run`` by setting, sample seeds and size.

    Parameters
    ----------
    path : str
        Output file of ``run``.

    Returns
    -------
    str
        Markdown: a line with the versions of insbench and numpy that wrote
        the rows, then one section per (setting, overrides, sample seeds,
        size), in the order of `SETTINGS`; empty for a file without rows.

    Raises
    ------
    VersionError
        If the rows come from more than one pair of versions of insbench and
        numpy; a row without them (written by an older version of this
        script) counts as a version of its own.
    """
    rows = read_rows(path)
    if not rows:
        return ""
    found = sorted({row_versions(row) for row in rows}, key=str)
    if len(found) > 1:
        raise VersionError(
            f"{path} holds rows of {len(found)} different versions: "
            f"{'; '.join(map(describe_rows, found))}. Their worlds may differ; "
            "summarise each version from its own file"
        )
    groups: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["setting"], row["overrides"], row["sampling"], row["n_policies"]].append(row)
    order = {name: index for index, name in enumerate(SETTINGS)}
    keys = sorted(groups, key=lambda key: (order.get(key[0], len(order)), key))
    rows_text = describe_rows(found[0])
    return "\n\n".join(
        [
            f"{rows_text[0].upper()}{rows_text[1:]}.",
            *(summarize_group(*key, groups[key]) for key in keys),
        ]
    )


# --- command line ----------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments without the program name; by default ``sys.argv[1:]``.

    Returns
    -------
    argparse.Namespace
        The parsed options; repeated values of ``--levels`` and
        ``--settings`` are dropped, keeping the order of first appearance.

    Notes
    -----
    The options of ``run`` get the checks of `run` here, so that an invalid
    option exits with status 2 and the usage of ``run``, like argparse's own
    errors, before anything is written.
    """
    available = available_levels()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="describe tasks and append them to a file")
    run_parser.add_argument("path", help="output file, JSON lines")
    run_parser.add_argument(
        "--levels",
        type=int,
        nargs="+",
        default=available,
        help=f"levels (default: all available, {' '.join(map(str, available))})",
    )
    run_parser.add_argument(
        "--settings",
        nargs="+",
        default=list(SETTINGS),
        choices=list(SETTINGS),
        help="severity settings (default: all)",
    )
    run_parser.add_argument("--first", type=int, default=0, help="first dgp_seed")
    run_parser.add_argument("--last", type=int, default=19, help="last dgp_seed, inclusive")
    run_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="sample seed of every world (default: seed = dgp_seed)",
    )
    run_parser.add_argument("--n-policies", type=int, default=N_POLICIES)
    run_parser.add_argument("--workers", type=int, default=1, help="worker processes")
    run_parser.add_argument(
        "--override",
        type=parse_override,
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="one knob override on top of each setting's, repeatable; VALUE as JSON, else a "
        "string (e.g. severity_family=lognormal)",
    )
    summary_parser = commands.add_parser("summary", help="print the Markdown summary of a file")
    summary_parser.add_argument("path", help="output file of run")
    args = parser.parse_args(argv)
    if args.command == "run":
        args.levels = list(dict.fromkeys(args.levels))
        args.settings = list(dict.fromkeys(args.settings))
        unavailable = [level for level in args.levels if level not in available]
        if unavailable:
            run_parser.error(
                f"--levels must be among {' '.join(map(str, available))} (the levels of "
                f"insbench {insbench.__version__}), got {' '.join(map(str, unavailable))}"
            )
        if args.workers < 1:
            run_parser.error(f"--workers must be at least 1, got {args.workers}")
        if args.first < 0:
            run_parser.error(f"--first must not be negative, got {args.first}")
        if args.last < args.first:
            run_parser.error(
                f"--last must not be smaller than --first ({args.first}), got {args.last}"
            )
        for worlds, decision in ACCEPTANCE_RANGES:
            if args.first <= worlds[-1] and args.last >= worlds[0]:
                run_parser.error(
                    f"--first {args.first} to --last {args.last} includes acceptance worlds "
                    f"{worlds[0]}-{worlds[-1]}, which are never used for calibration ({decision})"
                )
            if args.seed in worlds:
                run_parser.error(
                    f"--seed {args.seed} is the sample seed of an acceptance world "
                    f"{worlds[0]}-{worlds[-1]}, never used for calibration (D-058, {decision})"
                )
        if args.seed is not None and args.seed < 0:
            run_parser.error(f"--seed must not be negative, got {args.seed}")
        if args.n_policies < 1:
            run_parser.error(f"--n-policies must be at least 1, got {args.n_policies}")
        try:  # the upper bounds of the seeds, with the messages of insbench
            check_seed(args.last, "dgp_seed")
            if args.seed is not None:
                check_seed(args.seed, "seed")
        except ValueError as error:
            run_parser.error(str(error))
        args.overrides = None
        for key, value in args.override or []:
            args.overrides = args.overrides or {}
            if key in args.overrides and args.overrides[key] != value:
                run_parser.error(
                    f"the knob {key!r} is overridden twice: {args.overrides[key]!r} and {value!r}"
                )
            args.overrides[key] = value
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested command.

    Parameters
    ----------
    argv : sequence of str, optional
        Command-line arguments; by default ``sys.argv[1:]``.

    Returns
    -------
    int
        Exit status: 0, or 1 when the output file holds rows of other
        versions of insbench or numpy (`VersionError`, reported in one line
        on standard error). Invalid arguments exit with status 2 before
        anything is written.
    """
    args = parse_args(argv)
    try:
        if args.command == "run":
            start = time.perf_counter()
            count = run(
                args.path,
                args.levels,
                args.settings,
                range(args.first, args.last + 1),
                args.n_policies,
                args.workers,
                seed=args.seed,
                overrides=args.overrides,
            )
            print(
                f"described {count} tasks into {args.path} "
                f"in {time.perf_counter() - start:.0f} s\n",
                file=sys.stderr,
            )
        print(summary(args.path))
    except VersionError as error:
        print(f"realism.py {args.command}: error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
