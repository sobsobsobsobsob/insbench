r"""The tuning rule of the level-4 preset (docs/spec.md §13.10, D-140): screen, confirm, summary.

The rule raises only ``missing_rate`` and ``error_rate``, through the
candidates :math:`j = 0, 1, \dots, 8` (`candidate_rates`, the decimal literals
of the spec), on top of the level-4 preset, whose other values are fixed a
priori (`FIXED_KNOBS`: level 3's knobs, the tail, the drift values,
``missing_mechanism`` "MNAR", ``duplicate_rate`` 0.01, ``exposure_error_rate``
0.0124). Every number of the rule is a module constant here.

``screen`` is step 1. For each candidate and each tuning world ``dgp_seed``
0-99 with ``seed`` 0 it generates ``make_task(4, n_policies=200_000, ...)``
with the candidate's rates, splits it with ``split("random", 0.2)`` and
fits nothing beyond `Null`. A world passes if:

* L4.3 (a)-(d) of spec §13.12 hold: the hc share sum ≥ 0.08, ``1 - additive
  ceiling`` of the random test part ≥ 0.08, the frozen-time oracle scores lower
  out of time than at random, and the severity tail is on;
* each realised defect share lies within ±20 % (relative, `SCREEN_BAND`) of
  its rate (`score_table.defect_shares`): the card's
  ``achieved["observed"]["missing"]["cell_share"]`` against ``missing_rate``;
  ``sum(selected_cells.values())`` over :math:`n` times the number of
  eligible columns of spec §13.4 against ``error_rate``; ``n_copies`` over
  :math:`n` against ``duplicate_rate``; ``selected_artefacts`` over :math:`n`
  against ``exposure_error_rate`` (``selected_cells`` and
  ``selected_artefacts`` from ``Observed.statistics``, no-ops included).

A candidate passes the screen if every one of the 100 worlds passes. One JSON
line per (candidate, world).

``confirm`` is step 2, on the worlds ``dgp_seed`` 0-19 with ``seed`` 0 and on
the noise runs ``dgp_seed`` 0 with ``seed`` 1-20 (the D-107 reading of D-090).
Each model of L4.2 (``score_table.L42_MODELS``: `LightGBMPoisson`,
`PoissonGLMM`, `PoissonGLM` and `PoissonGAM` without the hc columns,
`GammaGLM` for the severity, `LightGBMTweedie` for the pure premium) is fitted
on the observed training part of ``split("random", 0.2)`` and scored on the
observed test part (Score_obs), and fitted and scored on the twin of the task,
every defect knob at 0 (Score_clean). The drop is :math:`\Delta S_{m,w} =`
Score_clean - Score_obs; :math:`\operatorname{sd}_m` is the sample sd (ddof 1)
of the drop over the noise runs. The models of L4.1 (``score_table.L41_MODELS``)
are fitted on the observed parts of both splits of the 20 worlds. A candidate
is confirmed if :math:`\Delta S_{m,w} \ge 4\operatorname{sd}_m`
(`CONFIRMATION_SDS`) for every L4.2 model in every one of the 20 worlds and
L4.1 holds in all of them: every fit and prediction succeeds, and every
prediction is finite and > 0. One JSON line per world, sample seed, model,
data version (``observed``, or ``clean`` for the twin) and split. The twin
does not depend on the candidate, so its lines are computed once and serve
every candidate (the resume key holds the resolved knobs of the task, not the
candidate).

Both commands are resumable: lines already in the file (same stage, world,
sample seed, size, data version, split, model and resolved knobs) are
skipped. Jobs run in ``--workers`` processes (spawn context), one BLAS/OpenMP
thread each; a confirm job generates one task and fits the missing models of
one (world, sample seed, data version, split), and its lines are written when
it ends. Every exception of a fit is recorded in its line (Score NaN, the
model fails), and every warning is kept (``score_table.fit_and_score``). The
results are deterministic; only the order of the lines depends on the
workers.

``summary`` reads one or more output files and prints, per candidate, the
verdict of each step and the numbers that D-139 and D-140 record: the screen
minima per criterion over the worlds, :math:`\operatorname{sd}_m`, the
smallest :math:`\Delta S_{m,w}/\operatorname{sd}_m` per model, the L4.1
failures, the warnings and the runtime. A verdict is given only for a
complete step at the protocol size (`N_POLICIES`, all of `SCREEN_WORLDS`, or
all of `CONFIRM_WORLDS` and `NOISE_SEEDS`); a smaller run (a smoke test) is
labelled incomplete. The candidate of the rule is the first that passes both
steps; if candidate 8 fails, the owner is asked and the criterion is never
relaxed (spec §13.10, step 3).

Cost (measured under load, candidate 0): a screen world takes about 2 s at
200,000 policies (100 worlds: about 3-4 min per candidate in one process).
A confirm world takes about 64 s summed over its three jobs (observed random
split 27 s, out of time 17 s, twin 20 s), and a noise run about 38 s. The
first candidate costs about 34 min summed over processes, and each further
one about 21 min, since the twins are reused. A process that fits
`PoissonGAM` without the hc columns peaks at about 4 GB, so keep
``--workers`` at 3 or fewer on a 16 GB machine.

Worlds: the tool runs on the tuning worlds only. Every ``dgp_seed`` and
``seed`` must be in 0-99, so the acceptance worlds and seeds 1000-1019,
2000-2019 and 3000-3019 are never touched (D-023, D-090, D-129).

Usage::

    python benchmarks/level4_tuning.py candidates
    python benchmarks/level4_tuning.py screen screen4.jsonl --candidates 0 --workers 4
    python benchmarks/level4_tuning.py confirm confirm4.jsonl --candidates 0 --workers 3
    python benchmarks/level4_tuning.py summary screen4.jsonl confirm4.jsonl
    python benchmarks/level4_tuning.py screen smoke.jsonl --first 0 --last 1 \
        --n-policies 20000                       # a smoke test, no verdict
    python benchmarks/level4_tuning.py screen screen4n.jsonl --candidates 0 \
        --override n_noise_features=20 --workers 4   # the chain with one knob off the preset

``--override KEY=VALUE`` (repeatable; spec §14.3.8) adds a knob override to every task, on
top of the candidate's (and of the twin's): such lines gain ``"overrides"`` (canonical JSON
of the ``--override`` knobs) and are summarized apart; the knobs the rule tunes or the twin
sets (``missing_rate``, ``error_rate`` and the defect knobs) cannot be overridden. Without
``--override`` nothing changes.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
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

# score_table.py is the single source of the level-4 models, the twin and the L4.3
# quantities; it sits next to this script.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import score_table  # noqa: E402

import insbench  # noqa: E402
from insbench import make_task  # noqa: E402
from insbench.config import resolve_knobs  # noqa: E402

# --- the rule (docs/spec.md §13.10, D-140; fixed before any run) ---------------------

LEVEL = 4
"""The level whose preset is tuned."""
N_POLICIES = 200_000
"""Policies per task of both steps (spec §13.10)."""
TEST_SIZE = 0.2
"""Share of policies in the test part of ``split("random", 0.2)`` (spec §13.10)."""
SCREEN_WORLDS = range(0, 100)
"""Worlds of step 1, with sample seed `TUNING_SEED` (D-023)."""
CONFIRM_WORLDS = range(0, 20)
"""Worlds of step 2, with sample seed `TUNING_SEED`."""
TUNING_SEED = 0
"""Sample seed of the tuning worlds (D-023)."""
NOISE_DGP_SEED = 0
"""World of the noise estimate of step 2 (the D-107 reading of D-090)."""
NOISE_SEEDS = range(1, 21)
"""Sample seeds of the noise estimate: neither acceptance worlds nor acceptance seeds."""
ALLOWED_SEEDS = range(0, 100)
"""Every ``dgp_seed`` and ``seed`` of this tool: the tuning range, which contains no
acceptance world or seed (1000-1019, 2000-2019, 3000-3019; D-023, D-090, D-129) and no reserved
world of v1.0 (4000-4019, 5000-5019, 10000-10999; D-157)."""
N_CANDIDATES = 9
"""Candidates j = 0, ..., 8 (spec §13.10)."""
MISSING_START, MISSING_STEP, MISSING_CAP = 0.03, 0.01, 0.10
"""``missing_rate`` of candidate j: min(0.03 + 0.01 j, 0.10) (step and cap provisional)."""
ERROR_START, ERROR_STEP, ERROR_CAP = 0.01, 0.005, 0.05
"""``error_rate`` of candidate j: min(0.01 + 0.005 j, 0.05) (step and cap provisional)."""
CANDIDATE_LITERALS = (
    (0.03, 0.010),
    (0.04, 0.015),
    (0.05, 0.020),
    (0.06, 0.025),
    (0.07, 0.030),
    (0.08, 0.035),
    (0.09, 0.040),
    (0.10, 0.045),
    (0.10, 0.050),
)
"""``(missing_rate, error_rate)`` of the candidates as the decimal literals of spec §13.10
(`candidate_rates` must give exactly these)."""
FIXED_KNOBS: dict[str, Any] = {
    "tail_prob": 0.05,
    "tail_alpha": 2.5,
    "covariate_drift": 0.5,
    "concept_drift": 0.25,
    "inflation": 0.03,
    "missing_mechanism": "MNAR",
    "duplicate_rate": 0.01,
    "exposure_error_rate": 0.0124,
}
"""Knobs of the level-4 preset fixed a priori by the rule (with level 3's knobs, checked
against ``LEVELS[3]``); `check_preset` refuses to tune a preset that differs."""
TUNED_KNOBS = ("missing_rate", "error_rate")
"""The only knobs the rule changes, and only ever raises."""
SCREEN_BAND = 0.20
"""Step 1: each realised defect share within this relative distance of its rate (prov.)."""
CONFIRMATION_SDS = 4.0
"""Step 2: ΔS at least this many noise sds for every L4.2 model in every world (prov.; the
D-107 rule)."""
MIN_HC_SHARE = score_table.MIN_L43_HC_SHARE
"""L4.3 (a): the hc share sum in every world (spec §13.12)."""
MIN_STRUCTURE = score_table.MIN_L43_STRUCTURE
"""L4.3 (b): ``1 - additive ceiling`` in every world (spec §13.12)."""
DEFECTS = ("missing", "errors", "duplicates", "exposure")
"""The four defect shares of step 1, in knob order (`score_table.defect_shares`)."""
OBSERVED, CLEAN = "observed", "clean"
"""The two data versions: the candidate's task and its twin (every defect knob at 0)."""
RANDOM, OUT_OF_TIME = score_table.SPLIT_KINDS
"""The two split kinds."""
L42_MODELS = score_table.L42_MODELS
"""The six models of L4.2."""
L41_MODELS = score_table.L41_MODELS
"""The models of L4.1, fitted on the observed parts of both splits of the confirm worlds."""
MAX_MESSAGE = score_table.MAX_WARNING_CHARS
"""Characters kept of a warning or an error text."""


def candidate_rates(j: int) -> tuple[float, float]:
    """Return ``(missing_rate, error_rate)`` of candidate `j` (spec §13.10).

    ``round(0.03 + 0.01 * j, 2)`` and ``round(0.01 + 0.005 * j, 3)`` before the
    minimum with the caps, so that each rate is a decimal literal (in float64,
    ``0.01 + 0.005 * 7`` is not 0.045).

    Parameters
    ----------
    j : int
        Candidate number, 0 to 8.

    Returns
    -------
    tuple of float
        The two rates.

    Raises
    ------
    ValueError
        If `j` is not an integer from 0 to 8.

    Examples
    --------
    >>> [candidate_rates(j) for j in range(9)] == list(CANDIDATE_LITERALS)
    True
    >>> candidate_rates(7)
    (0.1, 0.045)
    >>> 0.01 + 0.005 * 7 == 0.045
    False
    """
    if isinstance(j, bool) or not isinstance(j, int) or not 0 <= j < N_CANDIDATES:
        raise ValueError(f"candidate must be an integer from 0 to {N_CANDIDATES - 1}, got {j!r}")
    missing = min(round(MISSING_START + MISSING_STEP * j, 2), MISSING_CAP)
    error = min(round(ERROR_START + ERROR_STEP * j, 3), ERROR_CAP)
    return missing, error


def candidate_overrides(j: int) -> dict[str, float]:
    """Return the knob overrides of candidate `j` on the level-4 preset.

    Examples
    --------
    >>> candidate_overrides(0)
    {'missing_rate': 0.03, 'error_rate': 0.01}
    """
    missing, error = candidate_rates(j)
    return {"missing_rate": missing, "error_rate": error}


def check_preset() -> None:
    """Refuse to tune when the level-4 preset differs from the rule's a-priori values.

    Raises
    ------
    ValueError
        If a knob of `FIXED_KNOBS` differs, or a frequency, portfolio or hc
        knob differs from level 3's (spec §13.10: "Fixed a priori: level 3's
        knobs, the tail, the drift values, ...").

    Examples
    --------
    >>> check_preset()  # the provisional preset of D-139
    """
    level4 = resolve_knobs(LEVEL).to_dict()
    level3 = resolve_knobs(3).to_dict()
    changed = sorted(
        name
        for name in level3
        if name not in FIXED_KNOBS and name not in TUNED_KNOBS and level4[name] != level3[name]
    )
    changed += sorted(name for name, value in FIXED_KNOBS.items() if level4[name] != value)
    if changed:
        raise ValueError(
            f"the level-4 preset differs from the values the tuning rule fixes a priori in "
            f"{changed} (spec §13.10, D-140); the rule tunes missing_rate and error_rate only"
        )


def check_seeds(dgp_seeds: Iterable[int], seeds: Iterable[int]) -> None:
    """Refuse any world or sample seed outside the tuning range 0-99 (D-023, D-090, D-129).

    Raises
    ------
    ValueError
        If a value is outside `ALLOWED_SEEDS`; in particular every acceptance
        world and acceptance seed.

    Examples
    --------
    >>> check_seeds([0, 99], [0, 20])
    >>> check_seeds([3000], [0])  # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    ValueError: the level-4 tuning runs on dgp_seed and seed 0-99 only ..., got dgp_seed [3000]
    """
    for name, values in (("dgp_seed", dgp_seeds), ("seed", seeds)):
        outside = sorted({value for value in values if value not in ALLOWED_SEEDS})
        if outside:
            raise ValueError(
                "the level-4 tuning runs on dgp_seed and seed 0-99 only (never the reserved "
                "worlds 1000-1019, 2000-2019, 3000-3019, 4000-4019, 5000-5019, 10000-10999 or "
                "their seeds), got "
                f"{name} {outside[:5]}"
            )


def peak_rss_mb() -> float | None:
    """Return the peak resident set size of this process in MB, or None on Windows."""
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    unit = 1 if sys.platform == "darwin" else 1024  # bytes on macOS, KiB on Linux
    return round(peak * unit / 1e6, 1)


def knobs_key(knobs: Mapping[str, Any]) -> str:
    """Return the canonical JSON text of resolved knobs (part of every resume key)."""
    return json.dumps(dict(knobs), sort_keys=True)


def check_extra(extra: Mapping[str, Any] | None) -> None:
    """Refuse ``--override`` knobs that the rule tunes or the twin sets.

    Raises
    ------
    ValueError
        If `extra` names ``missing_rate``, ``error_rate`` or a knob of
        ``score_table.TWIN_OVERRIDES``.
    """
    fixed = sorted(set(extra or {}) & {*TUNED_KNOBS, *score_table.TWIN_OVERRIDES})
    if fixed:
        raise ValueError(
            f"--override cannot set {fixed}: the rule tunes missing_rate and error_rate and the "
            "twin sets the defect knobs (spec §13.10)"
        )


def task_overrides(base: Mapping[str, Any], extra: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return the overrides of a task: those of the candidate or twin, then ``--override``."""
    return {**base, **(extra or {})}


def twin_knobs(knobs: Mapping[str, Any]) -> dict[str, Any]:
    """Return the resolved knobs of the twin of a task with resolved `knobs`.

    Examples
    --------
    >>> knobs = resolve_knobs(4, candidate_overrides(1)).to_dict()
    >>> twin = twin_knobs(knobs)
    >>> twin["missing_rate"], twin["error_rate"], twin["missing_mechanism"]
    (0.0, 0.0, 'MNAR')
    >>> twin == resolve_knobs(4, score_table.TWIN_OVERRIDES).to_dict()
    True
    """
    return {**knobs, **score_table.TWIN_OVERRIDES}


# --- screen (step 1) -------------------------------------------------------------------


def screen_identity(
    j: int,
    dgp_seed: int,
    seed: int,
    n_policies: int,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the fields that identify a screen line, without computing it.

    With ``--override`` knobs `extra` the line also has ``overrides``.
    """
    missing, error = candidate_rates(j)
    line = {
        "stage": "screen",
        "candidate": j,
        "missing_rate": missing,
        "error_rate": error,
        "dgp_seed": dgp_seed,
        "seed": seed,
        "n_policies": n_policies,
        "knobs": resolve_knobs(LEVEL, task_overrides(candidate_overrides(j), extra)).to_dict(),
    }
    if extra:
        line["overrides"] = knobs_key(extra)
    return line


def screen_line(job: tuple[int, int, int, int]) -> dict[str, Any]:
    """Run step 1 of the rule in one world for one candidate.

    Parameters
    ----------
    job : tuple
        ``(candidate, dgp_seed, seed, n_policies)``, optionally followed by the
        ``--override`` knobs (a dict).

    Returns
    -------
    dict
        The identity (`screen_identity`) and: ``shares`` (the five shares of
        the card), ``hc_share``, ``linear_ceiling``, ``additive_ceiling``,
        ``one_minus_additive``, ``frozen_oracle``
        (`score_table.frozen_time_scores`), ``tail_threshold``,
        ``defect_shares`` (`score_table.defect_shares`), ``null`` (the
        `fit_and_score` entries of the frequency `Null` on both observed
        splits, the only fit of the screen), ``observed`` (the card's
        ``achieved["observed"]``), ``checks`` (``a``, ``b``, ``c``, ``d`` and
        one per defect: whether it holds), ``passes`` (all of them),
        ``version``, ``make_task_s``, ``total_s`` and ``peak_rss_mb``.
    """
    j, dgp_seed, seed, n_policies, *rest = job
    extra = rest[0] if rest else None
    line = screen_identity(j, dgp_seed, seed, n_policies, extra)
    start = time.perf_counter()
    task = make_task(
        LEVEL,
        n_policies=n_policies,
        dgp_seed=dgp_seed,
        seed=seed,
        overrides=task_overrides(candidate_overrides(j), extra),
    )
    line["make_task_s"] = round(time.perf_counter() - start, 3)
    train, test = task.split(RANDOM, test_size=TEST_SIZE)
    ceilings = task.ceilings(on=test)
    card = task.card()
    shares = dict(card.world["reference"]["shares"])
    line["shares"] = shares
    line["hc_share"] = shares["vehicle_model"] + shares["postcode"]
    line["linear_ceiling"] = ceilings.linear
    line["additive_ceiling"] = ceilings.additive
    line["one_minus_additive"] = 1.0 - ceilings.additive
    line["frozen_oracle"] = score_table.frozen_time_scores(task)
    line["tail_threshold"] = card.world["severity"]["tail_threshold"]
    line["defect_shares"] = score_table.defect_shares(task, card)
    line["observed"] = card.calibration["achieved"]["observed"]
    null = {RANDOM: score_table.fit_and_score("Null", task, train, test)}
    oot_train, oot_test = task.split(OUT_OF_TIME, test_size=TEST_SIZE)
    null[OUT_OF_TIME] = score_table.fit_and_score("Null", task, oot_train, oot_test)
    line["null"] = null
    checks = {
        "a": line["hc_share"] >= MIN_HC_SHARE,
        "b": line["one_minus_additive"] >= MIN_STRUCTURE,
        "c": line["frozen_oracle"]["margin"] > 0.0,
        "d": line["tail_threshold"] is not None,
    }
    for name in DEFECTS:
        share = line["defect_shares"].get(name)
        checks[name] = share is not None and abs(share["relative"]) <= SCREEN_BAND
    line["checks"] = checks
    line["passes"] = all(checks.values())
    line["version"] = insbench.__version__
    del task, train, test, oot_train, oot_test, card
    gc.collect()
    line["total_s"] = round(time.perf_counter() - start, 3)
    line["peak_rss_mb"] = peak_rss_mb()
    return line


def screen_key(line: Mapping[str, Any]) -> tuple[Any, ...]:
    """Return the resume key of a screen line."""
    return (
        "screen",
        line["dgp_seed"],
        line["seed"],
        line["n_policies"],
        knobs_key(line["knobs"]),
    )


# --- confirm (step 2) ------------------------------------------------------------------


def confirm_identity(
    j: int | None,
    dgp_seed: int,
    seed: int,
    n_policies: int,
    version: str,
    split: str,
    model: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the fields that identify a confirm line, without computing it.

    ``candidate`` is ``None`` for the twin (`CLEAN`), which every candidate
    shares; ``role`` is ``"noise"`` for ``dgp_seed`` `NOISE_DGP_SEED` with a
    sample seed other than `TUNING_SEED`, ``"world"`` otherwise. With
    ``--override`` knobs `extra` the line also has ``overrides``.
    """
    if version == CLEAN:
        knobs = resolve_knobs(LEVEL, task_overrides(score_table.TWIN_OVERRIDES, extra)).to_dict()
        rates: tuple[float | None, float | None] = (None, None)
    else:
        if j is None:
            raise ValueError("an observed line needs a candidate")
        knobs = resolve_knobs(LEVEL, task_overrides(candidate_overrides(j), extra)).to_dict()
        rates = candidate_rates(j)
    line = {
        "stage": "confirm",
        "role": "world" if seed == TUNING_SEED else "noise",
        "candidate": None if version == CLEAN else j,
        "missing_rate": rates[0],
        "error_rate": rates[1],
        "dgp_seed": dgp_seed,
        "seed": seed,
        "n_policies": n_policies,
        "version": version,
        "split": split,
        "model": model,
        "knobs": knobs,
    }
    if extra:
        line["overrides"] = knobs_key(extra)
    return line


def confirm_key(line: Mapping[str, Any]) -> tuple[Any, ...]:
    """Return the resume key of a confirm line."""
    return (
        "confirm",
        line["dgp_seed"],
        line["seed"],
        line["n_policies"],
        line["version"],
        line["split"],
        line["model"],
        knobs_key(line["knobs"]),
    )


def confirm_lines(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Generate one task and fit the models of one confirm job; return one line per model.

    Parameters
    ----------
    job : dict
        ``candidate`` (None for the twin), ``dgp_seed``, ``seed``,
        ``n_policies``, ``version`` (`OBSERVED` or `CLEAN`), ``split``
        (`RANDOM` or `OUT_OF_TIME`), ``models`` (model keys of
        ``score_table``) and, with ``--override``, ``overrides`` (a dict).

    Returns
    -------
    list of dict
        Per model the identity (`confirm_identity`) and the entry of
        ``score_table.fit_and_score`` (``score``, on the observed random split
        also ``observed_to_clean``, ``prediction_ok``, ``seconds``,
        ``warnings``, ``n_warnings``, ``error``; ``converged`` and
        ``variance_components`` of `PoissonGLMM`), plus ``version`` of
        insbench, ``job_id`` (the same for the lines of one job),
        ``make_task_s`` (of the job) and ``peak_rss_mb``.
    """
    j, version, split = job["candidate"], job["version"], job["split"]
    extra = job.get("overrides")
    base = score_table.TWIN_OVERRIDES if version == CLEAN else candidate_overrides(j)
    overrides = task_overrides(base, extra)
    start = time.perf_counter()
    task = make_task(
        LEVEL,
        n_policies=job["n_policies"],
        dgp_seed=job["dgp_seed"],
        seed=job["seed"],
        overrides=overrides,
    )
    make_task_s = round(time.perf_counter() - start, 3)
    job_id = f"{os.getpid()}-{time.time_ns()}"
    train, test = task.split(split, test_size=TEST_SIZE)
    clean_test = task.clean_data(test) if version == OBSERVED and split == RANDOM else None
    lines = []
    for model in job["models"]:
        identity = confirm_identity(
            j, job["dgp_seed"], job["seed"], job["n_policies"], version, split, model, extra
        )
        entry = score_table.fit_and_score(model, task, train, test, clean_test=clean_test)
        lines.append(
            {
                **identity,
                **entry,
                "insbench_version": insbench.__version__,
                "job_id": job_id,
                "make_task_s": make_task_s,
                "peak_rss_mb": peak_rss_mb(),
            }
        )
    del task, train, test, clean_test
    gc.collect()
    return lines


def confirm_jobs(
    candidates: Sequence[int],
    worlds: Sequence[int],
    noise_seeds: Sequence[int],
    n_policies: int,
    done: set[tuple[Any, ...]],
    extra: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return the confirm jobs whose lines are not yet in `done`, heaviest first.

    Per world of `worlds` (sample seed `TUNING_SEED`): per candidate, the
    observed random split (the L4.1 and L4.2 models) and the observed
    out-of-time split (the L4.1 models); once, the twin's random split (the
    L4.2 models). Per noise seed (world `NOISE_DGP_SEED`): per candidate the
    observed random split and once the twin's, both with the L4.2 models.
    """
    observed_random = tuple(dict.fromkeys((*L41_MODELS, *L42_MODELS)))
    plan: list[tuple[int | None, int, int, str, str, tuple[str, ...]]] = []
    for dgp_seed in worlds:
        for j in candidates:
            plan.append((j, dgp_seed, TUNING_SEED, OBSERVED, RANDOM, observed_random))
            plan.append((j, dgp_seed, TUNING_SEED, OBSERVED, OUT_OF_TIME, L41_MODELS))
        plan.append((None, dgp_seed, TUNING_SEED, CLEAN, RANDOM, L42_MODELS))
    for seed in noise_seeds:
        for j in candidates:
            plan.append((j, NOISE_DGP_SEED, seed, OBSERVED, RANDOM, L42_MODELS))
        plan.append((None, NOISE_DGP_SEED, seed, CLEAN, RANDOM, L42_MODELS))
    jobs = []
    for candidate, dgp_seed, seed, version, split, models in plan:
        missing = [
            model
            for model in models
            if confirm_key(
                confirm_identity(
                    candidate, dgp_seed, seed, n_policies, version, split, model, extra
                )
            )
            not in done
        ]
        if missing:
            job: dict[str, Any] = {
                "candidate": candidate,
                "dgp_seed": dgp_seed,
                "seed": seed,
                "n_policies": n_policies,
                "version": version,
                "split": split,
                "models": tuple(missing),
            }
            if extra:
                job["overrides"] = dict(extra)
            jobs.append(job)
    return sorted(jobs, key=lambda job: -len(job["models"]))  # stable: plan order on ties


# --- run -------------------------------------------------------------------------------


def read_lines(path: str) -> list[dict[str, Any]]:
    """Read the JSON lines of `path`; a missing file has none.

    Raises
    ------
    ValueError
        If a line is not a line of this tool (no ``stage``).
    """
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        lines = [json.loads(text) for text in handle if text.strip()]
    for number, line in enumerate(lines, start=1):
        if line.get("stage") not in ("screen", "confirm"):
            raise ValueError(f"{path}, line {number}: not a line of level4_tuning.py")
    return lines


def _key(line: Mapping[str, Any]) -> tuple[Any, ...]:
    return screen_key(line) if line["stage"] == "screen" else confirm_key(line)


def _write(path: str, results: Iterable[Any], workers: int, function: Any) -> int:
    """Run `function` over `results` (jobs) and append every line it returns to `path`."""
    count = 0
    with open(path, "a", encoding="utf-8") as handle:
        if workers == 1:
            outputs: Iterable[Any] = map(function, results)
            for output in outputs:
                for line in output if isinstance(output, list) else [output]:
                    handle.write(json.dumps(line) + "\n")
                    count += 1
                handle.flush()
        else:
            context = multiprocessing.get_context("spawn")
            with context.Pool(workers) as pool:
                for output in pool.imap_unordered(function, results):
                    for line in output if isinstance(output, list) else [output]:
                        handle.write(json.dumps(line) + "\n")
                        count += 1
                    handle.flush()
    return count


def screen(
    path: str,
    candidates: Sequence[int],
    worlds: Sequence[int],
    *,
    n_policies: int = N_POLICIES,
    workers: int = 1,
    overrides: Mapping[str, Any] | None = None,
) -> int:
    """Compute every missing screen line and append it to `path`.

    Parameters
    ----------
    path : str
        Output file (JSON lines), created if missing.
    candidates : sequence of int
        Candidates to screen (0-8).
    worlds : sequence of int
        Worlds ``dgp_seed`` (by the rule `SCREEN_WORLDS`), with sample seed
        `TUNING_SEED`.
    n_policies : int, default `N_POLICIES`
        Policies per task; another size is a smoke test (no verdict).
    workers : int, default 1
        Worker processes.
    overrides : mapping, optional
        The ``--override`` knobs, on top of every candidate's.

    Returns
    -------
    int
        Number of lines computed.

    Raises
    ------
    ValueError
        If a candidate, a world, the preset or an override is invalid
        (`candidate_rates`, `check_seeds`, `check_preset`, `check_extra`),
        before anything is computed.
    """
    check_preset()
    check_seeds(worlds, [TUNING_SEED])
    check_extra(overrides)
    for j in candidates:
        candidate_rates(j)
    extra = dict(overrides) if overrides else None
    done = {_key(line) for line in read_lines(path)}
    jobs: list[tuple[Any, ...]] = [
        (j, dgp_seed, TUNING_SEED, n_policies, *([extra] if extra else []))
        for j in dict.fromkeys(candidates)
        for dgp_seed in dict.fromkeys(worlds)
        if screen_key(screen_identity(j, dgp_seed, TUNING_SEED, n_policies, extra)) not in done
    ]
    return _write(path, jobs, workers, screen_line)


def confirm(
    path: str,
    candidates: Sequence[int],
    worlds: Sequence[int],
    noise_seeds: Sequence[int],
    *,
    n_policies: int = N_POLICIES,
    workers: int = 1,
    overrides: Mapping[str, Any] | None = None,
) -> int:
    """Compute every missing confirm line and append it to `path`.

    Parameters
    ----------
    path : str
        Output file (JSON lines), created if missing.
    candidates : sequence of int
        Candidates to confirm (0-8).
    worlds : sequence of int
        Worlds ``dgp_seed`` (by the rule `CONFIRM_WORLDS`), sample seed
        `TUNING_SEED`.
    noise_seeds : sequence of int
        Sample seeds of the noise runs on world `NOISE_DGP_SEED` (by the rule
        `NOISE_SEEDS`).
    n_policies : int, default `N_POLICIES`
        Policies per task; another size is a smoke test (no verdict).
    workers : int, default 1
        Worker processes.
    overrides : mapping, optional
        The ``--override`` knobs, on top of every candidate's and the twin's.

    Returns
    -------
    int
        Number of lines computed.

    Raises
    ------
    ValueError
        As `screen`; also if a noise seed is `TUNING_SEED` (that run is world
        `NOISE_DGP_SEED` itself).
    """
    check_preset()
    check_seeds([*worlds, NOISE_DGP_SEED], [TUNING_SEED, *noise_seeds])
    check_extra(overrides)
    if TUNING_SEED in noise_seeds:
        raise ValueError(f"noise seeds must differ from the tuning seed {TUNING_SEED}")
    for j in candidates:
        candidate_rates(j)
    done = {_key(line) for line in read_lines(path)}
    jobs = confirm_jobs(
        list(dict.fromkeys(candidates)),
        list(dict.fromkeys(worlds)),
        list(dict.fromkeys(noise_seeds)),
        n_policies,
        done,
        dict(overrides) if overrides else None,
    )
    return _write(path, jobs, workers, confirm_lines)


# --- summary ---------------------------------------------------------------------------


def seed_ranges(seeds: Iterable[int]) -> str:
    """Describe a set of integers as comma-separated ranges, e.g. ``0-19, 25``.

    Examples
    --------
    >>> seed_ranges([3, 0, 1, 2, 7])
    '0-3, 7'
    """
    return score_table.seed_ranges(seeds)


def _at(values: Mapping[Any, float], smallest: bool = True, digits: int = 4) -> str:
    """Return the smallest (or largest) value of `values` with its key; NaN counts as smallest."""
    if not values:
        return "n/a"

    def order(key: Any) -> float:
        value = values[key]
        if math.isnan(value):
            return -math.inf if smallest else math.inf
        return value if smallest else -value

    key = min(values, key=order)
    return f"{values[key]:.{digits}f} ({key})"


def screen_section(j: int, lines: Sequence[Mapping[str, Any]]) -> tuple[list[str], bool | None]:
    """Format step 1 of candidate `j`: per criterion the worlds that pass and the minimum.

    Parameters
    ----------
    j : int
        Candidate.
    lines : sequence of mapping
        Its screen lines, one per world, of one size and one set of knobs.

    Returns
    -------
    tuple
        Markdown lines, and the verdict: True (passes) or False (fails) for a
        complete screen at the protocol size, None otherwise.
    """
    lines = sorted(lines, key=lambda line: line["dgp_seed"])
    n = len(lines)
    worlds = [line["dgp_seed"] for line in lines]
    sizes = {line["n_policies"] for line in lines}
    complete = set(worlds) == set(SCREEN_WORLDS) and sizes == {N_POLICIES}

    def by_world(values: Iterable[float]) -> dict[str, float]:
        return {f"dgp_seed {w}": v for w, v in zip(worlds, values, strict=True)}

    rows = [
        (
            f"(a) share vehicle_model + postcode >= {MIN_HC_SHARE}",
            "a",
            by_world(line["hc_share"] for line in lines),
        ),
        (
            f"(b) 1 - additive ceiling >= {MIN_STRUCTURE}",
            "b",
            by_world(line["one_minus_additive"] for line in lines),
        ),
        (
            "(c) frozen-time oracle Score(random) - Score(out_of_time) > 0",
            "c",
            by_world(line["frozen_oracle"]["margin"] for line in lines),
        ),
    ]
    table = [
        f"**Screen** (step 1): {n} worlds, dgp_seed {seed_ranges(worlds)}, seed {TUNING_SEED}, "
        f"{', '.join(f'{size:,}' for size in sorted(sizes))} policies"
        + ("" if complete else " (incomplete or not the protocol size: no verdict)"),
        "",
        "| criterion | worlds that pass | smallest | largest |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, check, values in rows:
        passed = sum(line["checks"][check] for line in lines)
        table.append(
            f"| {label} | {passed} of {n} | {_at(values)} | {_at(values, smallest=False)} |"
        )
    tails = sum(line["checks"]["d"] for line in lines)
    table.append(f"| (d) the severity tail is on | {tails} of {n} | | |")
    for name in DEFECTS:
        passed = sum(line["checks"][name] for line in lines)
        shares = [line["defect_shares"].get(name) for line in lines]
        if any(share is None for share in shares):
            table.append(
                f"| {name} share within ±{SCREEN_BAND:.0%} | {passed} of {n} | n/a | n/a |"
            )
            continue
        relative = by_world(share["relative"] for share in shares if share is not None)
        realised = [share["realised"] for share in shares if share is not None]
        rate = shares[0]["expected"] if shares[0] is not None else math.nan
        table.append(
            f"| {name} share within ±{SCREEN_BAND:.0%} of {rate:g} (relative deviation; "
            f"realised {min(realised):.5f}-{max(realised):.5f}) | {passed} of {n} | "
            f"{_at(relative)} | {_at(relative, smallest=False)} |"
        )
    passed = sum(line["passes"] for line in lines)
    seconds = [line["total_s"] for line in lines]
    rss = [line["peak_rss_mb"] for line in lines if line.get("peak_rss_mb") is not None]
    verdict: bool | None = (passed == n) if complete else None
    text = {True: "passes", False: "fails", None: "no verdict"}[verdict]
    table += [
        "",
        f"- screen of candidate {j}: {text} ({passed} of {n} worlds pass every criterion)",
        f"- runtime: {math.fsum(seconds):,.0f} s summed over worlds, median "
        f"{statistics.median(seconds):.1f} s per world"
        + (f"; largest peak RSS {max(rss):,.0f} MB" if rss else ""),
    ]
    failing = [line for line in lines if not line["passes"]]
    if failing:
        table.append(
            "- failing worlds: "
            + "; ".join(
                f"dgp_seed {line['dgp_seed']}: "
                + ", ".join(name for name, ok in line["checks"].items() if not ok)
                for line in failing[:10]
            )
        )
    return table, verdict


def noise_sds(
    observed: Mapping[tuple[Any, ...], Mapping[str, Any]],
    clean: Mapping[tuple[Any, ...], Mapping[str, Any]],
    seeds: Iterable[int],
) -> dict[str, tuple[float, int]]:
    """Return sd_m: the sample sd (ddof 1) of the drop over the noise runs, per L4.2 model.

    Parameters
    ----------
    observed, clean : mapping
        Lines of the candidate and of its twin by ``(dgp_seed, seed, split,
        model)``.
    seeds : iterable of int
        The noise seeds present.

    Returns
    -------
    dict
        Model to ``(sd, number of drops)``; NaN with fewer than two drops. A
        noise run whose fit failed gives no drop.
    """
    result: dict[str, tuple[float, int]] = {}
    for model in L42_MODELS:
        drops = []
        for seed in seeds:
            key = (NOISE_DGP_SEED, seed, RANDOM, model)
            if key in observed and key in clean:
                drop = clean[key]["score"] - observed[key]["score"]
                if math.isfinite(drop):
                    drops.append(drop)
        sd = statistics.stdev(drops) if len(drops) >= 2 else math.nan
        result[model] = (sd, len(drops))
    return result


def confirm_section(
    j: int,
    lines: Sequence[Mapping[str, Any]],
    twin_lines: Sequence[Mapping[str, Any]],
) -> tuple[list[str], bool | None]:
    """Format step 2 of candidate `j`: sd_m, the 4-sd rule per model and L4.1.

    Parameters
    ----------
    j : int
        Candidate.
    lines : sequence of mapping
        Its observed confirm lines (one size and one set of knobs).
    twin_lines : sequence of mapping
        The lines of its twin (the same size, the knobs of `twin_knobs`).

    Returns
    -------
    tuple
        Markdown lines, and the verdict: True (confirmed) or False for a
        complete step at the protocol size whose sd_m rest on
        ``len(NOISE_SEEDS)`` finite drops for every model, None otherwise.
    """
    observed = {(x["dgp_seed"], x["seed"], x["split"], x["model"]): x for x in lines}
    clean = {(x["dgp_seed"], x["seed"], x["split"], x["model"]): x for x in twin_lines}
    sizes = {line["n_policies"] for line in lines}
    worlds = sorted({x["dgp_seed"] for x in lines if x["role"] == "world"})
    seeds = sorted({x["seed"] for x in lines if x["role"] == "noise"})
    sds = noise_sds(observed, clean, seeds)
    expected_world_lines = {
        (w, TUNING_SEED, split, model)
        for w in CONFIRM_WORLDS
        for split, models in ((RANDOM, (*L41_MODELS, *L42_MODELS)), (OUT_OF_TIME, L41_MODELS))
        for model in models
    }
    expected_noise = {(NOISE_DGP_SEED, s, RANDOM, m) for s in NOISE_SEEDS for m in L42_MODELS}
    expected_twin = {(w, TUNING_SEED, RANDOM, m) for w in CONFIRM_WORLDS for m in L42_MODELS}
    complete = (
        sizes == {N_POLICIES}
        and expected_world_lines | expected_noise <= set(observed)
        and expected_twin | expected_noise <= set(clean)
    )
    text = [
        f"**Confirm** (step 2): worlds dgp_seed {seed_ranges(worlds) if worlds else 'none'} "
        f"(seed {TUNING_SEED}), noise runs dgp_seed {NOISE_DGP_SEED} with seed "
        f"{seed_ranges(seeds) if seeds else 'none'}, "
        f"{', '.join(f'{size:,}' for size in sorted(sizes))} policies"
        + ("" if complete else " (incomplete or not the protocol size: no verdict)"),
        "",
        f"| model | sd_m (noise runs) | worlds with ΔS ≥ {CONFIRMATION_SDS:g} sd | smallest ΔS/sd "
        "| smallest ΔS | median ΔS | worlds with ΔS > 0 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rule_holds = True
    for model in L42_MODELS:
        sd, count = sds[model]
        drops: dict[str, float] = {}
        for w in worlds:
            key = (w, TUNING_SEED, RANDOM, model)
            if key in observed and key in clean:
                drops[f"dgp_seed {w}"] = clean[key]["score"] - observed[key]["score"]
        ratios = {where: drop / sd for where, drop in drops.items()} if sd > 0 else {}
        passed = sum(
            not math.isnan(drop) and drop >= CONFIRMATION_SDS * sd for drop in drops.values()
        )
        rule_holds = rule_holds and passed == len(CONFIRM_WORLDS)
        finite = [drop for drop in drops.values() if not math.isnan(drop)]
        smallest_ratio = _at(ratios, digits=2)
        text.append(
            f"| {model} | {sd:.4f} ({count} runs) | {passed} of {len(drops)} | {smallest_ratio} | "
            f"{_at(drops)} | {statistics.median(finite) if finite else math.nan:.4f} | "
            f"{sum(drop > 0 for drop in finite)} of {len(drops)} |"
        )
    l41_failures: list[str] = []
    l41_worlds = 0
    for w in worlds:
        failures = []
        for split, models in ((RANDOM, L41_MODELS), (OUT_OF_TIME, L41_MODELS)):
            for model in models:
                line = observed.get((w, TUNING_SEED, split, model))
                if line is None:
                    failures.append(f"{model}, {split}: not computed")
                elif "error" in line:
                    failures.append(f"{model}, {split}: {line['error']}")
                elif not line["prediction_ok"]:
                    failures.append(f"{model}, {split}: a prediction is not finite and > 0")
        l41_worlds += not failures
        l41_failures += [f"dgp_seed {w}: {failure}" for failure in failures]
    text += [
        "",
        f"- L4.1 (every fit of {', '.join(L41_MODELS)} on both observed splits succeeds with "
        f"finite positive predictions): holds in {l41_worlds} of {len(worlds)} worlds"
        + (f"; failures: {'; '.join(l41_failures[:10])}" if l41_failures else ""),
    ]
    text += warning_lines([*lines, *twin_lines])
    jobs = {line["job_id"]: line["make_task_s"] for line in [*lines, *twin_lines]}
    fits = math.fsum(line["seconds"] for line in [*lines, *twin_lines])
    rss = [x["peak_rss_mb"] for x in [*lines, *twin_lines] if x.get("peak_rss_mb") is not None]
    text.append(
        f"- runtime: {math.fsum(jobs.values()) + fits:,.0f} s summed over processes "
        f"({len(jobs)} generations {math.fsum(jobs.values()):,.0f} s, "
        f"{len(lines) + len(twin_lines)} fits {fits:,.0f} s; the twin's share is computed once "
        "for every candidate)" + (f"; largest peak RSS {max(rss):,.0f} MB" if rss else "")
    )
    # sd_m rests on the 20 drops of NOISE_SEEDS (spec §13.10); with fewer there is no verdict.
    short = {model: count for model, (_, count) in sds.items() if count < len(NOISE_SEEDS)}
    if complete and short:
        text.append(
            f"- sd_m needs {len(NOISE_SEEDS)} finite noise drops per model (spec §13.10): "
            + ", ".join(f"{model} has {count}" for model, count in short.items())
            + " (a noise fit failed or gave a non-finite Score): no verdict"
        )
    holds = rule_holds and l41_worlds == len(CONFIRM_WORLDS) and not l41_failures
    verdict: bool | None = holds if complete and not short else None
    word = {True: "confirmed", False: "not confirmed", None: "no verdict"}[verdict]
    text.append(
        f"- confirmation of candidate {j} (ΔS ≥ {CONFIRMATION_SDS:g} sd_m for every L4.2 model in "
        f"every world, and L4.1 in every world): {word}"
    )
    return text, verdict


def warning_lines(lines: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return the warnings of the fits, per model and data version, with the expected ones apart.

    The D-045 warnings of the flat `PoissonGLM` and `PoissonGAM` are expected
    (spec §13.12, L4.1); every other warning is listed with its count, and
    none may come from the defect rules (D-141).
    """
    counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    expected: Counter[tuple[str, str]] = Counter()
    for line in lines:
        fit = {"warnings": line["warnings"]}
        unexpected = score_table.unexpected_warnings(line["model"], fit)
        expected[line["model"], line["version"]] += len(line["warnings"]) - len(unexpected)
        for message in unexpected:
            counts[line["model"], line["version"]][message] += 1
    text = []
    for (model, version), count in sorted(expected.items()):
        if count:
            text.append(f"- expected D-045 warnings of {model} ({version}): {count}")
    for (model, version), messages in sorted(counts.items()):
        first, k = messages.most_common(1)[0]
        text.append(
            f"- warnings of {model} ({version}): {sum(messages.values())} in "
            f"{len(messages)} distinct texts; most frequent ({k}): {first}"
        )
    if not counts:
        text.append("- no warning other than the expected D-045 warnings")
    return text


def summary(paths: Sequence[str]) -> str:
    """Summarize output files of ``screen`` and ``confirm``, per candidate.

    Parameters
    ----------
    paths : sequence of str
        Output files; their lines are read together.

    Returns
    -------
    str
        Markdown: one section per candidate (`screen_section`,
        `confirm_section`) in candidate order, then the result of the rule:
        the first candidate that passes both steps, or which step to run next.
    """
    lines = [line for path in paths for line in read_lines(path)]
    if not lines:
        return "no lines"
    screens: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    observed: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    twins: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for line in {_key(line): line for line in lines}.values():  # a repeated line counts once
        if line["stage"] == "screen":
            screens[line["candidate"], knobs_key(line["knobs"]), line["n_policies"]].append(line)
        elif line["version"] == CLEAN:
            twins[knobs_key(line["knobs"]), line["n_policies"]].append(line)
        else:
            observed[line["candidate"], knobs_key(line["knobs"]), line["n_policies"]].append(line)
    groups = sorted(set(screens) | set(observed), key=lambda key: (key[0], key[2], key[1]))
    sections: list[str] = []
    verdicts_by: dict[str, dict[int, dict[str, bool | None]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for key in groups:
        j, knobs, n_policies = key
        extra_text = (screens.get(key) or observed[key])[0].get("overrides", "{}")
        verdicts = verdicts_by[extra_text]
        missing, error = candidate_rates(j)
        heading = f"### Candidate {j}: missing_rate {missing:g}, error_rate {error:g} "
        if extra_text != "{}":
            heading += f"with --override {extra_text} "
        text = [f"{heading}({n_policies:,} policies)", ""]
        current = knobs_key(
            resolve_knobs(
                LEVEL, task_overrides(candidate_overrides(j), json.loads(extra_text))
            ).to_dict()
        )
        if knobs != current:
            text += ["- **knobs differ from the current preset with this candidate**", ""]
        if key in screens:
            part, verdict = screen_section(j, screens[key])
            text += [*part, ""]
            if knobs == current:
                verdicts[j]["screen"] = verdict
        if key in observed:
            twin = twins.get((knobs_key(twin_knobs(json.loads(knobs))), n_policies), [])
            part, verdict = confirm_section(j, observed[key], twin)
            text += part
            if knobs == current:
                verdicts[j]["confirm"] = verdict
        sections.append("\n".join(text).rstrip())
    for extra_text in sorted(verdicts_by, key=lambda text: (text != "{}", text)):
        result = result_text(verdicts_by[extra_text])
        if extra_text != "{}":
            result = f"With --override {extra_text}: {result}"
        sections.append(result)
    if not verdicts_by:
        sections.append(result_text({}))
    return "\n\n".join(sections)


def result_text(verdicts: Mapping[int, Mapping[str, bool | None]]) -> str:
    """Return the result of the rule from the verdicts per candidate and step (spec §13.10).

    Candidates are tried in order: the first that passes the screen and is
    confirmed is the result; a candidate that fails a step sends the rule to
    the next; if candidate 8 fails, the owner is asked (step 3).

    Examples
    --------
    >>> result_text({0: {"screen": True, "confirm": False}, 1: {"screen": True}})
    '**Result**: candidate 1 passes the screen; run its confirmation (step 2).'
    >>> print(result_text({0: {"screen": True, "confirm": True}})[:71])
    **Result**: candidate 0 (missing_rate 0.03, error_rate 0.01) passes the
    """
    for j in range(N_CANDIDATES):
        steps = verdicts.get(j, {})
        screen_verdict, confirm_verdict = steps.get("screen"), steps.get("confirm")
        if screen_verdict is False or confirm_verdict is False:
            continue
        if screen_verdict is None:
            return f"**Result**: run the screen (step 1) of candidate {j} at the protocol size."
        if confirm_verdict is None:
            return f"**Result**: candidate {j} passes the screen; run its confirmation (step 2)."
        missing, error = candidate_rates(j)
        return (
            f"**Result**: candidate {j} (missing_rate {missing:g}, error_rate {error:g}) passes "
            "the screen and is confirmed: record it in D-139 and D-140 (spec §13.10, step 4)."
        )
    return (
        "**Result**: candidate 8 (0.10, 0.05) fails: ask the owner; the criterion is never "
        "relaxed (spec §13.10, step 3)."
    )


def candidates_table() -> str:
    """Return the Markdown table of the candidates (``candidates`` command).

    Examples
    --------
    >>> print(candidates_table().splitlines()[2])
    | 0 | 0.03 | 0.01 |
    """
    lines = ["| j | missing_rate | error_rate |", "| ---: | ---: | ---: |"]
    lines += [f"| {j} | {m:g} | {e:g} |" for j, (m, e) in enumerate(CANDIDATE_LITERALS)]
    return "\n".join(lines)


# --- command line ----------------------------------------------------------------------


def parse_seed_range(text: str) -> range:
    """Parse ``"A-B"`` (or ``"A"``) into ``range(A, B + 1)``.

    Raises
    ------
    argparse.ArgumentTypeError
        If `text` is not two non-negative integers ``A <= B`` joined by ``-``.

    Examples
    --------
    >>> parse_seed_range("1-20")
    range(1, 21)
    """
    first, _, last = text.partition("-")
    try:
        low, high = int(first), int(last or first)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected A-B, got {text!r}") from None
    if low < 0 or high < low:
        raise argparse.ArgumentTypeError(f"expected 0 <= A <= B, got {text!r}")
    return range(low, high + 1)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments without the program name; by default ``sys.argv[1:]``.

    Returns
    -------
    argparse.Namespace
        The parsed options.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("candidates", help="print the candidates of the rule")
    for name, first, last, text in (
        ("screen", SCREEN_WORLDS[0], SCREEN_WORLDS[-1], "step 1: L4.3 and the defect shares"),
        ("confirm", CONFIRM_WORLDS[0], CONFIRM_WORLDS[-1], "step 2: the 4-sd rule and L4.1"),
    ):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("path", help="output file, JSON lines")
        sub.add_argument(
            "--candidates",
            type=int,
            nargs="+",
            default=[0],
            choices=range(N_CANDIDATES),
            metavar="J",
            help="candidates 0-8 (default: 0)",
        )
        sub.add_argument("--first", type=int, default=first, help=f"first dgp_seed ({first})")
        sub.add_argument("--last", type=int, default=last, help=f"last dgp_seed ({last})")
        sub.add_argument(
            "--n-policies",
            type=int,
            default=N_POLICIES,
            help=f"policies per task (default {N_POLICIES:,}; another size gives no verdict)",
        )
        sub.add_argument("--workers", type=int, default=1, help="worker processes")
        sub.add_argument(
            "--override",
            type=score_table.parse_override,
            action="append",
            default=None,
            metavar="KEY=VALUE",
            help="one knob override on top of the candidate's, repeatable; VALUE as JSON, else "
            "a string (e.g. severity_family=lognormal)",
        )
        if name == "confirm":
            sub.add_argument(
                "--noise-seeds",
                type=parse_seed_range,
                default=NOISE_SEEDS,
                metavar="A-B",
                help=f"sample seeds of the noise runs on dgp_seed {NOISE_DGP_SEED} (default "
                f"{NOISE_SEEDS[0]}-{NOISE_SEEDS[-1]})",
            )
    summary_parser = commands.add_parser("summary", help="print the summary of output files")
    summary_parser.add_argument("paths", nargs="+", help="output files of screen and confirm")
    args = parser.parse_args(argv)
    if args.command in ("screen", "confirm"):
        if args.workers < 1:
            parser.error("--workers must be at least 1")
        if args.last < args.first:
            parser.error("--last must not be smaller than --first")
        if args.n_policies < 1:
            parser.error("--n-policies must be at least 1")
        try:
            args.overrides = score_table.merge_overrides(None, args.override)
        except ValueError as error:
            parser.error(str(error))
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
        Exit status: 0, or 2 if the run is refused (a seed outside 0-99, a
        preset that differs from the rule's fixed values).
    """
    args = parse_args(argv)
    if args.command == "candidates":
        print(candidates_table())
        return 0
    if args.command == "summary":
        print(summary(args.paths))
        return 0
    start = time.perf_counter()
    worlds = range(args.first, args.last + 1)
    try:
        if args.command == "screen":
            count = screen(
                args.path,
                args.candidates,
                worlds,
                n_policies=args.n_policies,
                workers=args.workers,
                overrides=args.overrides,
            )
        else:
            count = confirm(
                args.path,
                args.candidates,
                worlds,
                args.noise_seeds,
                n_policies=args.n_policies,
                workers=args.workers,
                overrides=args.overrides,
            )
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"computed {count} lines into {args.path} in {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
