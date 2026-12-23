r"""Scores of the baselines out of time against random under drift: the drift table of v0.3.

``run`` applies the data protocol of the drift criterion (docs/spec.md §12.12,
D-107) to a range of worlds. For each level, world and drift setting it
generates one task, ``make_task(level, n_policies=200_000, dgp_seed=...,
seed=..., overrides=...)`` with the overrides of the setting applied to the
level preset, and splits it twice, ``split("random", test_size=0.2)`` and
``split("out_of_time", test_size=0.2)``. Each setting belongs to one target
(`TARGET_SETTING`), whose models (`MODELS_BY_TARGET`) are fitted on the
training part of each split and scored on its test part:

* ``F`` (frequency): ``covariate_drift`` 1, ``concept_drift`` 1, ``inflation``
  0, with the level trend κ = ``insbench.timeline.LEVEL_TREND``; `Null`,
  `PoissonGLM`, `PoissonGAM`, `LightGBMPoisson` and, at level 3 only,
  `PoissonGLMM`, scored by ``Task.evaluate``;
* ``S`` (severity): ``covariate_drift`` 1, ``concept_drift`` 0, ``inflation``
  `R_S`; ``Null(target="severity")`` and `GammaGLM`, scored by
  ``Task.evaluate_severity``;
* ``P`` (pure premium): ``covariate_drift`` 1, ``concept_drift``
  `P_CONCEPT_DRIFT` (0, or 1 only if the tuned κ > 0, so that the frequency
  trend and the inflation cannot cancel), ``inflation`` `R_P`;
  ``Null(target="pure_premium")`` and `LightGBMTweedie` (power 1.5), scored by
  ``Task.evaluate_pure_premium`` at power 1.5.

`R_S`, `R_P` and `P_CONCEPT_DRIFT` here and κ in ``insbench.timeline`` are the
single source of the settings, for this script and for the acceptance test.
Their values were chosen by the tuning rule of §12.12 and are recorded in D-107
(κ = -0.12 from the candidate list continued by D-125, r_S = 0.10, r_P = 0.15);
they stay provisional in the sense of D-091 (no source). Per model
a row holds, on both splits, the Score, the Gini ratio and the overall
calibration ratio of the test part, and the margin ΔS = Score(random) -
Score(out_of_time). The criterion of §12.12 is ΔS > 0 for every model, level
and world. Two quantities without a model fit are computed on both splits as
well: the `Oracle` Score, which must be exactly 1 (the check of §12.12), and
the *frozen-time oracle* of the tuning rule: the truth of each test policy
with its own features and exposure but its start time replaced by the mean
start time τ̄ of the training part (``World.lambda_period`` and
``World.mu_period`` of spec §12.8 at τ̄; for the pure premium their product),
what a perfect time-unaware model loses.

``--proxies-only`` fits nothing but `Null`, which is the screen of step 2 of
the tuning rule: the margins of the target's `Null` (proxy i) and of the
frozen-time oracle (proxy ii). ``--level-trend K`` screens a candidate κ: κ is
a module constant, not a knob, and the world reads it when it is built, so
each job sets ``insbench.world.LEVEL_TREND`` (and
``insbench.timeline.LEVEL_TREND``) to K around its ``make_task`` call,
restores them afterwards and checks that the world holds K. ``--overrides``
changes the knobs of one setting (the candidates r_S and r_P, or the
``concept_drift`` variant of P). ``--seeds A-B`` runs every world with each
sample seed from A to B instead of one: the noise estimate of step 3
(``dgp_seed`` 0, ``--seeds 1-20``).

Each (level, world, setting, sample seed) becomes one JSON line of the output
file. The run is resumable: a line already in the file with the same level,
world, sample seed, sampling, setting, effective overrides, effective κ (only
when ``concept_drift`` > 0, otherwise κ does not enter the task), mode and
models is skipped. Jobs run in parallel in ``--workers`` processes (spawn
context), each limited to one BLAS/OpenMP thread; every fitted model is
deleted and garbage collected once it has been scored. Each line records the
peak resident set size of the process that computed it so far.

``summary`` reads such a file and prints, for each setting, overrides, κ, mode
and sampling, a table per level with, for each model and the frozen-time
oracle, the median and smallest margin, the number of worlds in which the
model scores lower out of time, and the median Scores, Gini ratios and
calibration ratios on both splits; then the criterion over all levels and
worlds, the screen of the tuning rule (both proxies ≥ `SCREEN_MARGIN` in every
world and at every level) and the Oracle check. A seed-range group gives the
sd of the paired margin per level and model (with the 90 % range of the true
sd); when the file holds both a seed-range group and a world group of the same
setting, the summary of the world group adds the confirmation of step 3, ΔS ≥
`CONFIRMATION_SDS` sd in every world. The criterion lines are for reading;
``tests/test_acceptance_drift.py`` is the check.

**Level 4** (v0.4, spec §13.10): ``--levels 4`` applies each setting's
overrides on top of the level-4 preset, whose data carry defects (missing
values, input errors, copies, exposure artefacts). The models are fitted on the
observed training part and scored on the observed test part (the evaluation
reads the clean truth and the clean exposure, spec §13.8); `Oracle` predicts
the clean truth by id and must still score 1. The frozen-time oracle reads the
clean values: τ̄ is the mean start time of the distinct policies of the
training part (``task.clean_data(train)``: copies do not count) and each test
policy is predicted from its clean features and clean exposure
(``task.clean_data(test)``), as L4.3 (c) of spec §13.12 defines it. Levels 0-3
are computed as before, bit for bit. The default ``--levels`` stay 0-3, the
levels of the drift criterion; level 4 is reported, not a criterion.

Worlds (D-090, D-107): the drift settings are tuned on ``dgp_seed`` 0-99 with
``seed`` 0, the noise on ``dgp_seed`` 0 with ``seed`` 1-20; the criterion is
checked on the pre-registered worlds ``dgp_seed`` 2000-2019 with ``seed`` =
``dgp_seed``. On those, and on the v0.1/v0.2 acceptance worlds 1000-1019,
this script runs the protocol only: ``--seed`` other than the ``dgp_seed``,
``--seeds``, ``--overrides``, ``--level-trend`` and ``--proxies-only`` are
refused there. Their sample seeds are refused on every other world (``--seed
2000`` or ``--seeds 1000-1019`` with tuning worlds), since a portfolio is a
function of its sample seed (D-058). The v0.4 acceptance worlds 3000-3019
(D-129) are refused at every level: spec §13.12 defines no drift protocol on
them (their reported results are those of ``score_table.py`` and
``learning_curves.py``), and the settings F, S and P would replace the drift
knobs of the level-4 preset. Their sample seeds are refused on other worlds as
well. The reserved worlds of v1.0, ``dgp_seed`` 4000-4019, 5000-5019 and
10000-10999 (`RESERVED_WORLDS`, D-157), are refused as worlds and as sample
seeds whatever the job. A fit, prediction or evaluation that
raises is recorded as NaN with its message (``error``) and listed among the
row's ``failures``; the run goes on.

Cost, one process on a laptop (tuning world 0, ``seed`` 0, measured while
other work ran, so the times vary by up to a factor 2): all three settings
take about 37 s at level 0 and 71 s at level 3 (`PoissonGLMM` about 11 s per
fit); setting F alone takes about 63 s at level 2 (`PoissonGAM` 45 s of it).
Peak RSS is about 2.1 GB at level 0, 1.9 GB at level 2 and 1.2 GB at level 3,
set by `PoissonGAM` at levels 0-2 (spec §12.12 estimates up to 4 GB), so keep
``--workers`` small on a 16 GB machine. ``--proxies-only`` takes about 1 s per
(level, world, setting) at level 0 and 1-4 s at level 3. The acceptance run
(20 worlds, 4 levels) takes roughly an hour in one process.

Usage::

    python benchmarks/drift_table.py run screen-F.jsonl --levels 0 1 2 3 --first 0 --last 99 \
        --seed 0 --setting F --level-trend -0.04 --proxies-only --workers 4
    python benchmarks/drift_table.py run screen-S.jsonl --first 0 --last 99 --seed 0 \
        --setting S --overrides '{"inflation": 0.05}' --proxies-only --workers 4
    python benchmarks/drift_table.py run confirm.jsonl --levels 0 1 2 3 --first 0 --last 19 \
        --seed 0 --workers 3
    python benchmarks/drift_table.py run confirm.jsonl --levels 0 1 2 3 --first 0 --last 0 \
        --seeds 1-20 --workers 3                 # the noise estimate, same file
    python benchmarks/drift_table.py run drift-v03.jsonl --levels 0 1 2 3 --first 2000 \
        --last 2019 --workers 3                  # the acceptance worlds, for the stage report
    python benchmarks/drift_table.py run drift-lognormal.jsonl --levels 2 --first 0 --last 19 \
        --seed 0 --override severity_family=lognormal --workers 3   # one knob off its preset
    python benchmarks/drift_table.py run drift4.jsonl --levels 4 --first 0 --last 19 --seed 0 \
        --workers 3                              # level 4: drift on observed data (reported)
    python benchmarks/drift_table.py summary confirm.jsonl
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import multiprocessing
import os
import statistics
import sys
import time
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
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

import insbench  # noqa: E402
import insbench.baselines  # noqa: E402
import insbench.timeline  # noqa: E402
import insbench.world  # noqa: E402
from insbench import make_task  # noqa: E402
from insbench.config import DEFECT_KNOBS, KNOB_NAMES, resolve_knobs  # noqa: E402

# --- protocol (docs/spec.md §12.12) ----------------------------------------------------

N_POLICIES = 200_000
"""Policies per task (spec §12.12, Data)."""
TEST_SIZE = 0.2
"""Share of policies in the test part of both splits (spec §12.12, Data)."""
SPLIT_KINDS = ("random", "out_of_time")
"""The two splits; the margin is the Score on the first minus the Score on the second."""
LEVELS = (0, 1, 2, 3)
"""Levels of the drift criterion (spec §12.12, Scope)."""
ACCEPTED_LEVELS = (*LEVELS, 4)
"""Levels ``--levels`` accepts: those of the criterion and level 4 (v0.4, spec §13.10)."""
ACCEPTANCE_WORLDS = range(2000, 2020)
"""Pre-registered worlds of the v0.3 criteria, drift included (D-090)."""
ACCEPTANCE_WORLDS_V04 = range(3000, 3020)
"""Pre-registered worlds of the v0.4 criteria (D-129): level 4 and the protocol only."""
EARLIER_ACCEPTANCE_WORLDS = range(1000, 1020)
"""Pre-registered worlds of the v0.1 and v0.2 criteria (D-023)."""
RESERVED_WORLDS = (range(4000, 4020), range(5000, 5020), range(10000, 11000))
"""Reserved worlds of v1.0 (D-157): 4000-4019, never built (D-217), the D-071 criterion (D-179)
and the family worlds. No protocol of this tool runs on them: refused as worlds and as seeds."""
TUNING_WORLDS = range(0, 100)
"""Worlds on which the drift settings are tuned, with ``seed`` 0 (D-107)."""
NOISE_DGP_SEED = 0
"""World of the noise estimate of the tuning rule, step 3 (D-107)."""
NOISE_SEEDS = range(1, 21)
"""Sample seeds of the noise estimate: neither acceptance worlds nor acceptance seeds (D-107)."""

# --- drift settings (spec §12.12, D-107: tuned and confirmed; provisional per D-091) ----

R_S = 0.10
"""Inflation rate r_S of setting S (D-107): the first candidate of spec §12.12 (0.05,
0.10, 0.15, 0.20) that passes the screen on ``dgp_seed`` 0-99, ``seed`` 0 (0.05 failed at
levels 1 and 2, smallest Null margin 0.0049), confirmed by step 3 (smallest margin 5.0
noise sds, `Null` at level 1). Provisional in the sense of D-091 (no source)."""
R_P = 0.15
"""Inflation rate r_P of setting P (D-107): the first candidate of spec §12.12 (0.10,
0.15, 0.20, 0.30) that passes the screen on ``dgp_seed`` 0-99, ``seed`` 0 (0.10 failed at
every level, smallest Null margin 0.0046-0.0106; 0.15 passed with 0.0297 and a
frozen-time margin of 0.0661 at least), confirmed by step 3 (smallest margin 4.2 noise
sds, `Null` at level 1). Provisional in the sense of D-091 (no source)."""
P_CONCEPT_DRIFT = 0.0
"""``concept_drift`` of setting P: 0, or 1 only if the tuned κ (``timeline.LEVEL_TREND``)
is positive, so that the frequency trend and the inflation cannot cancel (spec §12.12).
0, since the tuned κ is negative (-0.12; D-107, D-125)."""
SETTINGS: dict[str, dict[str, float]] = {
    "F": {"covariate_drift": 1.0, "concept_drift": 1.0, "inflation": 0.0},
    "S": {"covariate_drift": 1.0, "concept_drift": 0.0, "inflation": R_S},
    "P": {"covariate_drift": 1.0, "concept_drift": P_CONCEPT_DRIFT, "inflation": R_P},
}
"""Knob overrides of each drift setting, applied to the level preset (spec §12.12).

The level trend κ of setting F is not a knob: it is ``insbench.timeline.LEVEL_TREND``.
"""
DRIFT_KNOBS = ("covariate_drift", "concept_drift", "inflation")
"""The knobs every setting sets (spec §12.8)."""
TARGET_SETTING = {"frequency": "F", "severity": "S", "pure_premium": "P"}
"""The drift setting of each target's models (spec §12.12)."""
SETTING_TARGET = {setting: target for target, setting in TARGET_SETTING.items()}
"""The target of each drift setting."""
MODELS_BY_TARGET: dict[str, tuple[str, ...]] = {
    "frequency": ("Null", "PoissonGLM", "PoissonGAM", "LightGBMPoisson", "PoissonGLMM"),
    "severity": ("Null", "GammaGLM"),
    "pure_premium": ("Null", "LightGBMTweedie"),
}
"""Models of each target by class name in ``insbench.baselines`` (spec §12.12).

`build_model` creates them: ``Null`` with the target (``Null(target="severity")``,
``Null(target="pure_premium")``), the others with their defaults (`LightGBMTweedie`
has the variance power 1.5, `PoissonGLMM` ``spatial=True``). `models_for` gives the
models of a level: `PoissonGLMM` belongs to level 3 only.
"""
LEVEL_3_MODELS = ("PoissonGLMM",)
"""Models fitted at level 3 only (spec §12.12: "and PoissonGLMM() at level 3")."""
PROXY_MODELS = ("Null",)
"""Models fitted by ``--proxies-only``: the target's `Null` (proxy i of the screen)."""
FROZEN = "frozen-time oracle"
"""Name of proxy ii (the frozen-time oracle) in the summary."""
SCREEN_MARGIN = 0.02
"""Screen of the tuning rule, step 2: both proxies at least this margin in every world and
at every level. Provisional (spec §12.12, D-107)."""
CONFIRMATION_SDS = 4.0
"""Confirmation of the tuning rule, step 3: ΔS at least this many sds of the paired
difference for every model in every world. Provisional (spec §12.12, D-107)."""
SEED_RANGE = "seed range"
"""Sampling of a ``--seeds`` run: several sample seeds per world (the noise estimate)."""
MAX_MESSAGE = 300
"""Characters of a warning message kept in an output line."""


# --- settings, models and the level trend --------------------------------------------


def setting_overrides(setting: str, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the knob overrides of `setting`, with `overrides` applied on top.

    Parameters
    ----------
    setting : str
        ``"F"``, ``"S"`` or ``"P"`` (`SETTINGS`).
    overrides : mapping, optional
        Knob overrides that replace or extend those of the setting (a tuning
        candidate, e.g. ``{"inflation": 0.05}``).

    Returns
    -------
    dict
        A new dict: the setting's overrides updated with `overrides`. The
        three drift knobs are floats (``1`` and ``1.0`` are the same task and
        must resume as one).

    Raises
    ------
    ValueError
        If `setting` is unknown.
    """
    if setting not in SETTINGS:
        raise ValueError(f"setting must be one of {tuple(SETTINGS)}, got {setting!r}")
    knobs = {**SETTINGS[setting], **(overrides or {})}
    for name in DRIFT_KNOBS:
        value = knobs[name]
        if isinstance(value, int) and not isinstance(value, bool):
            knobs[name] = float(value)
    return knobs


def library_level_trend() -> float:
    """Return the level trend κ of the library, ``insbench.timeline.LEVEL_TREND``."""
    return float(insbench.timeline.LEVEL_TREND)


def effective_level_trend(knobs: Mapping[str, Any], level_trend: float | None) -> float | None:
    """Return the κ a task with the overrides `knobs` uses, or None if κ does not enter it.

    Parameters
    ----------
    knobs : mapping
        The effective overrides of the task (`setting_overrides`).
    level_trend : float or None
        The κ of ``--level-trend``, or None for the library's.

    Returns
    -------
    float or None
        κ when ``concept_drift`` > 0 (only the drift world reads it, spec
        §12.8), otherwise None.
    """
    if not float(knobs.get("concept_drift", 0.0)) > 0.0:
        return None
    return library_level_trend() if level_trend is None else float(level_trend)


def check_setting(setting: str, knobs: Mapping[str, Any], level_trend: float | None) -> None:
    """Refuse a setting P whose frequency trend and inflation could cancel (spec §12.12).

    Parameters
    ----------
    setting : str
        A name from `SETTINGS`.
    knobs : mapping
        The effective overrides of the task.
    level_trend : float or None
        The κ of ``--level-trend``, or None for the library's.

    Raises
    ------
    ValueError
        If `setting` is unknown, or it is ``"P"`` with ``concept_drift`` > 0
        and κ ≤ 0.
    """
    if setting not in SETTINGS:
        raise ValueError(f"setting must be one of {tuple(SETTINGS)}, got {setting!r}")
    kappa = effective_level_trend(knobs, level_trend)
    if setting == "P" and kappa is not None and not kappa > 0.0:
        raise ValueError(
            f"setting P with concept_drift > 0 needs a level trend kappa > 0, got {kappa}: "
            "with kappa <= 0 the frequency trend and the inflation cancel for the Null model "
            "of the pure premium (spec §12.12)"
        )


@contextlib.contextmanager
def level_trend_override(kappa: float | None) -> Iterator[None]:
    """Set the level trend κ that worlds built inside the block use; restore it afterwards.

    κ is the module constant ``insbench.timeline.LEVEL_TREND``, which
    ``insbench.world`` imports by name and reads when it builds the drift world
    (``build_world``); the world stores it (``ConceptDrift.kappa``) and uses
    the stored value from then on. So both module attributes are set for the
    duration of the block, around ``make_task``. A task built inside keeps
    its κ after the block.

    Parameters
    ----------
    kappa : float or None
        κ per year, ``|kappa| <= 1``; None changes nothing.

    Raises
    ------
    ValueError
        If `kappa` is not finite or ``|kappa| > 1`` (spec §12.8).
    """
    if kappa is None:
        yield
        return
    value = float(kappa)
    if not (math.isfinite(value) and abs(value) <= 1.0):
        raise ValueError(f"the level trend must be finite with |kappa| <= 1, got {kappa!r}")
    modules = (insbench.world, insbench.timeline)
    saved = [module.LEVEL_TREND for module in modules]
    try:
        for module in modules:
            setattr(module, "LEVEL_TREND", value)  # noqa: B010 (a Final constant, on purpose)
        yield
    finally:
        for module, previous in zip(modules, saved, strict=True):
            setattr(module, "LEVEL_TREND", previous)  # noqa: B010


def models_for(target: str, level: int) -> tuple[str, ...]:
    """Return the models of `target` fitted at `level` (spec §12.12).

    Parameters
    ----------
    target : str
        ``"frequency"``, ``"severity"`` or ``"pure_premium"``.
    level : int
        The level.

    Returns
    -------
    tuple of str
        `MODELS_BY_TARGET` of the target, without `LEVEL_3_MODELS` below
        level 3.
    """
    models = MODELS_BY_TARGET[target]
    return models if level >= 3 else tuple(name for name in models if name not in LEVEL_3_MODELS)


def build_model(name: str, target: str = "frequency") -> Any:
    """Create the unfitted model `name` of `target` (spec §12.12).

    Parameters
    ----------
    name : str
        A name from ``MODELS_BY_TARGET[target]``.
    target : str, default "frequency"
        The target of the model.

    Returns
    -------
    model
        ``Null(target=target)`` for ``"Null"``, otherwise the class of
        ``insbench.baselines`` with its defaults.

    Raises
    ------
    ValueError
        If `name` is not a model of `target`.
    """
    if name not in MODELS_BY_TARGET.get(target, ()):
        raise ValueError(f"{name!r} is not a model of the target {target!r}: {MODELS_BY_TARGET}")
    cls = getattr(insbench.baselines, name)
    return cls(target=target) if name == "Null" else cls()


def evaluator(task: Any, target: str) -> Callable[..., Any]:
    """Return the evaluation method of `task` for `target`."""
    methods: dict[str, Callable[..., Any]] = {
        "frequency": task.evaluate,
        "severity": task.evaluate_severity,
        "pure_premium": task.evaluate_pure_premium,
    }
    return methods[target]


def mean_start_time(data: Any) -> float:
    r"""Return the mean start time of the policies of `data` in years since 2021-01-01.

    Parameters
    ----------
    data : insbench.Dataset
        A dataset with start dates (a part of a task's split).

    Returns
    -------
    float
        The unweighted mean of :math:`\tau_i = k_i / 365` (spec §12.8).
    """
    days = insbench.timeline.days_from_dates(data.start_date, "start_date")
    return float(np.mean(insbench.timeline.years(days)))


def frozen_time_prediction(task: Any, test: Any, mean_start: float, target: str) -> Any:
    r"""Predict the frozen-time oracle of spec §12.12 for the policies of `test`.

    The truth of each test policy with its own features and exposure and its
    start time replaced by `mean_start`, the mean start time of the training
    part: the frequency ``World.lambda_period(X, mean_start, e)``, the
    severity ``World.mu_period`` at the same period, the pure premium their
    product (spec §12.8; `insbench.timeline.frozen_time_truth`).

    Parameters
    ----------
    task : insbench.Task
        The task of `test`.
    test : insbench.Dataset
        The test part of a split of `task`.
    mean_start : float
        :math:`\bar\tau` in years.
    target : str
        ``"frequency"``, ``"severity"`` or ``"pure_premium"``.

    Returns
    -------
    numpy.ndarray
        One prediction per policy of `test`, in its order.
    """
    world = task._world  # the world's period truth is internal (spec §12.8)
    if target == "frequency":
        return world.lambda_period(test.X, mean_start, test.exposure)
    if target == "severity":
        return world.mu_period(test.X, mean_start, test.exposure)
    rate, severity, _ = world.period_truth(test.X, mean_start, test.exposure)
    return rate * severity


def peak_rss_mb() -> float | None:
    """Return the peak resident set size of this process in MB, or None on Windows."""
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    unit = 1 if sys.platform == "darwin" else 1024  # bytes on macOS, KiB on Linux
    return round(peak * unit / 1e6, 1)


# --- run -------------------------------------------------------------------------------


def overrides_key(overrides: Mapping[str, Any] | None) -> str:
    """Return a canonical JSON text of `overrides`, used to group and resume rows."""
    return json.dumps(dict(overrides or {}), sort_keys=True)


def parse_override(text: str) -> tuple[str, Any]:
    """Parse one ``--override KEY=VALUE`` as ``score_table.parse_override`` (spec §14.3.8).

    ``KEY`` must be in `insbench.config.KNOB_NAMES`; ``VALUE`` is parsed as
    JSON, otherwise taken as a string.

    Raises
    ------
    argparse.ArgumentTypeError
        If there is no ``=`` or ``KEY`` is not a knob.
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


def merge_overrides(
    overrides: Mapping[str, Any] | None, pairs: Sequence[tuple[str, Any]] | None
) -> dict[str, Any] | None:
    """Return `overrides` extended by the ``--override`` `pairs` (``score_table.merge_overrides``).

    Raises
    ------
    ValueError
        If a knob gets two different values.
    """
    if not pairs:
        return None if overrides is None else dict(overrides)
    merged = dict(overrides or {})
    for key, value in pairs:
        if key in merged and merged[key] != value:
            raise ValueError(f"the knob {key!r} is overridden twice: {merged[key]!r} and {value!r}")
        merged[key] = value
    return merged


def sampling_key(seed: int | None, seed_range: bool = False) -> str:
    """Describe the sampling: ``"seed = dgp_seed"``, ``"seed = <n>"`` or `SEED_RANGE`."""
    if seed_range:
        return SEED_RANGE
    return "seed = dgp_seed" if seed is None else f"seed = {seed}"


def check_protocol(
    dgp_seed: int,
    *,
    seed: int | None,
    overrides: Mapping[str, Any] | None,
    level_trend: float | None,
    proxies_only: bool,
    seed_range: bool = False,
    level: int | None = None,
) -> None:
    """Refuse anything but the protocol on the acceptance worlds and seeds (D-023, D-090, D-129).

    Raises
    ------
    ValueError
        If the sample seed `seed` is in `ACCEPTANCE_WORLDS` or
        `EARLIER_ACCEPTANCE_WORLDS` and differs from `dgp_seed`: the portfolio
        is a function of the sample seed (D-058), so such a job would draw an
        acceptance portfolio for tuning (§12.12: the noise seeds are "neither
        acceptance worlds nor acceptance seeds"). Also if `dgp_seed` is in one
        of those ranges and the job uses a sample seed other than `dgp_seed`, a
        seed range, overrides, a level trend or the proxies only: those are
        tuning tools, and the acceptance worlds must not be used to choose the
        settings. The sample seeds of `ACCEPTANCE_WORLDS_V04` (D-129) are
        refused in the same way, and their worlds are refused whatever the
        job: §13.12 defines no drift protocol on them, and a setting's
        overrides would replace the drift knobs of the level-4 preset.
        `level` is part of the job's identity; the refusal does not depend on
        it. The worlds and seeds of `RESERVED_WORLDS` (D-157) are refused
        whatever the job.
    """
    for name, value in (("dgp_seed", dgp_seed), ("seed", seed)):
        if any(value in worlds for worlds in RESERVED_WORLDS):
            raise ValueError(
                f"{name} {value} is a reserved world of v1.0 (4000-4019, 5000-5019, "
                "10000-10999; D-157): no drift_table protocol runs on it; tune on dgp_seed 0-99"
            )
    acceptance = (ACCEPTANCE_WORLDS, EARLIER_ACCEPTANCE_WORLDS, ACCEPTANCE_WORLDS_V04)
    acceptance_seed = any(seed in worlds for worlds in acceptance)
    if seed is not None and acceptance_seed and seed != dgp_seed:
        raise ValueError(
            f"seed {seed} is the sample seed of a pre-registered acceptance world (D-023, "
            f"D-058, D-090, D-129): it is used only with dgp_seed {seed}, not with dgp_seed "
            f"{dgp_seed}; tune with seed 0 (noise: seeds 1-20)"
        )
    if dgp_seed in ACCEPTANCE_WORLDS_V04:
        at_level = "" if level is None else f" at level {level}"
        raise ValueError(
            f"dgp_seed {dgp_seed} is a pre-registered v0.4 acceptance world (D-129): spec "
            f"§13.12 defines no drift protocol on it, so drift_table does not run it{at_level}; "
            "its reported results come from score_table.py and learning_curves.py"
        )
    if not any(dgp_seed in worlds for worlds in acceptance):
        return
    used = [
        flag
        for flag, on in (
            ("a sample seed other than the dgp_seed", seed is not None and seed != dgp_seed),
            ("a seed range", seed_range),
            ("overrides", bool(overrides)),
            ("a level trend", level_trend is not None),
            ("the proxies only", proxies_only),
        )
        if on
    ]
    if used:
        raise ValueError(
            f"dgp_seed {dgp_seed} is a pre-registered acceptance world (D-023, D-090): it is run "
            f"with the protocol only, not with {', '.join(used)}; tune on dgp_seed 0-99"
        )


def row_identity(
    level: int,
    dgp_seed: int,
    setting: str,
    *,
    seed: int | None = None,
    sampling: str | None = None,
    overrides: Mapping[str, Any] | None = None,
    level_trend: float | None = None,
    proxies_only: bool = False,
) -> dict[str, Any]:
    """Return the fields that identify an output line (see `drift_row`), without computing it.

    Raises
    ------
    TypeError, ValueError
        If the setting or the overrides are invalid (``resolve_knobs``).
    """
    knobs = setting_overrides(setting, overrides)
    target = SETTING_TARGET[setting]
    return {
        "level": level,
        "dgp_seed": dgp_seed,
        "seed": dgp_seed if seed is None else seed,
        "sampling": sampling_key(seed) if sampling is None else sampling,
        "setting": setting,
        "target": target,
        "overrides": overrides_key(knobs),
        "knobs": resolve_knobs(level, knobs).to_dict(),
        "level_trend": effective_level_trend(knobs, level_trend),
        "level_trend_override": level_trend,
        "mode": "proxies" if proxies_only else "full",
        "models": list(PROXY_MODELS if proxies_only else models_for(target, level)),
    }


def resume_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    """Return what identifies the computation of an output line: equal keys are the same.

    Parameters
    ----------
    row : mapping
        An output line of ``run`` (or `row_identity`).

    Returns
    -------
    tuple
        ``(level, dgp_seed, seed, sampling, setting, overrides, knobs,
        level_trend, mode, models)`` with the effective overrides, the resolved
        knobs (so a line computed before a preset changed is not reused) and κ
        (None when κ does not enter the task).
    """
    return (
        row["level"],
        row["dgp_seed"],
        row["seed"],
        row["sampling"],
        row["setting"],
        row["overrides"],
        json.dumps(row["knobs"], sort_keys=True),
        json.dumps(row["level_trend"]),
        row["mode"],
        tuple(row["models"]),
    )


def _messages(caught: Sequence[warnings.WarningMessage]) -> list[str]:
    """Return the distinct warnings of `caught` as ``"Category: message"``, with counts."""
    counts = Counter(
        f"{record.category.__name__}: {str(record.message)[:MAX_MESSAGE]}" for record in caught
    )
    return [text if count == 1 else f"{text} (x{count})" for text, count in counts.items()]


def _model_report(name: str, target: str, train: Any, test: Any, evaluate: Any) -> Any:
    """Fit model `name` of `target` on `train` and evaluate its prediction for `test`."""
    return evaluate(build_model(name, target).fit(train).predict(test), on=test)


def _oracle_report(task: Any, target: str, train: Any, test: Any, evaluate: Any) -> Any:
    """Evaluate the `Oracle` of `target` on `test` (Score exactly 1, the check of §12.12)."""
    oracle = insbench.baselines.Oracle(task, target=target)
    return evaluate(oracle.fit(train).predict(test), on=test)


def _frozen_report(
    task: Any, target: str, test: Any, mean_start: float, evaluate: Any, clean_test: Any = None
) -> Any:
    """Evaluate the frozen-time oracle at `mean_start` on `test` (proxy ii).

    With `clean_test` (``task.clean_data(test)`` of a task with defects, in the
    order of `test`) the oracle predicts from the clean features and exposure.
    """
    source = test if clean_test is None else clean_test
    return evaluate(frozen_time_prediction(task, source, mean_start, target), on=test)


def _scored(compute: Callable[..., Any], *args: Any) -> dict[str, Any]:
    """Run ``compute(*args)`` (fit, predict, evaluate); return its report's numbers and warnings.

    Every warning is recorded (also under ``filterwarnings = error``), not raised.
    An exception (a refused fit, ``PoissonGLMM``'s ``RuntimeError`` on a Hessian
    that is not positive definite, ...) is recorded too: the Score, Gini ratio
    and calibration ratio are NaN and ``error`` holds ``"<type>: <message>"``,
    so the row is still written and the model is listed under ``failures``, as
    ``tests/test_acceptance_drift.py`` records it. A non-finite Score counts
    as an error as well.
    """
    start = time.perf_counter()
    report = None
    error: str | None = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            report = compute(*args)
        except Exception as exc:  # recorded; the row lists the model under failures
            error = f"{type(exc).__name__}: {exc}"[:MAX_MESSAGE]
    seconds = time.perf_counter() - start
    if report is None:
        entry: dict[str, Any] = {"score": math.nan, "gini_ratio": math.nan, "calibration": math.nan}
    else:
        entry = {
            "score": float(report.score),
            "gini_ratio": float(report.gini_ratio),
            "calibration": float(report.calibration.overall),
        }
        if not math.isfinite(entry["score"]):
            error = f"non-finite Score {entry['score']}"
    entry["seconds"] = round(seconds, 3)
    entry["warnings"] = _messages(caught)
    if error is not None:
        entry["error"] = error
    del report, caught
    gc.collect()  # fitted statsmodels objects hold reference cycles
    return entry


def drift_row(
    level: int,
    dgp_seed: int,
    setting: str,
    *,
    seed: int | None = None,
    sampling: str | None = None,
    overrides: Mapping[str, Any] | None = None,
    level_trend: float | None = None,
    proxies_only: bool = False,
) -> dict[str, Any]:
    """Run the drift protocol of spec §12.12 for one level, world and setting.

    Parameters
    ----------
    level : int
        Level, 0-4 (level 4: the data defects of v0.4, spec §13.10).
    dgp_seed : int
        The world.
    setting : str
        ``"F"``, ``"S"`` or ``"P"``; it fixes the target and the overrides
        (`SETTINGS`, `TARGET_SETTING`).
    seed : int, optional
        Sample seed; by default ``seed = dgp_seed`` (the protocol).
    sampling : str, optional
        How the run chose the seed, recorded and used to group the lines; by
        default from `seed` (`sampling_key`).
    overrides : mapping, optional
        Knob overrides applied on top of the setting's (a tuning candidate).
    level_trend : float, optional
        κ for this task (`level_trend_override`); by default the library's
        ``insbench.timeline.LEVEL_TREND``.
    proxies_only : bool, default False
        Fit only `PROXY_MODELS` (the screen of the tuning rule).

    Returns
    -------
    dict
        One output line. Identity (`row_identity`): ``level``, ``dgp_seed``,
        ``seed`` (the sample seed used), ``sampling``, ``setting``, ``target``,
        ``overrides`` (canonical JSON of the effective overrides), ``knobs``
        (all resolved knobs), ``level_trend`` (κ of the task, None without
        concept drift), ``level_trend_override`` (the `level_trend`
        argument), ``mode`` (``"full"`` or ``"proxies"``) and ``models``.
        Results:

        * ``results``: per model, per split (``"random"``,
          ``"out_of_time"``) the ``score``, ``gini_ratio``, ``calibration``
          (overall ratio), ``seconds`` of fit, prediction and evaluation and
          ``warnings``, and ``error`` if one of them raised (the numbers are
          then NaN, `_scored`); and the ``margin`` Score(random) -
          Score(out_of_time);
        * ``frozen_oracle``: the same for the frozen-time oracle (proxy ii);
        * ``oracle``: the `Oracle` Score per split, and ``oracle_ok`` (both
          exactly 1);
        * ``failures``: the models with Score(out_of_time) ≥ Score(random)
          or without a Score (NaN);
        * ``warnings``: every warning and error of the row, ``"<model>,
          <split>: <category>: <message>"`` (``"... error: ..."``), plus a
          note if the Oracle check fails;
        * ``mean_start``: per split the mean start time of the training and
          the test part, in years since 2021-01-01; ``n_test_claims`` per
          split;
        * ``version``, ``make_task_s``, ``total_s`` and ``peak_rss_mb`` (the
          peak resident set size of the computing process so far).

    Raises
    ------
    ValueError
        If the setting is invalid (`check_setting`) or the job is not the
        protocol on an acceptance world (`check_protocol`).
    RuntimeError
        If the world does not hold the requested κ (the override failed).
    """
    check_protocol(
        dgp_seed,
        seed=seed,
        overrides=overrides,
        level_trend=level_trend,
        proxies_only=proxies_only,
        seed_range=sampling == SEED_RANGE,
        level=level,
    )
    knobs = setting_overrides(setting, overrides)
    check_setting(setting, knobs, level_trend)
    row = row_identity(
        level,
        dgp_seed,
        setting,
        seed=seed,
        sampling=sampling,
        overrides=overrides,
        level_trend=level_trend,
        proxies_only=proxies_only,
    )
    target, models = row["target"], tuple(row["models"])
    row_start = start = time.perf_counter()
    with level_trend_override(level_trend):
        task = make_task(
            level, n_policies=N_POLICIES, dgp_seed=dgp_seed, seed=row["seed"], overrides=knobs
        )
    row["make_task_s"] = round(time.perf_counter() - start, 3)
    drift = task._world.timeline.concept_drift
    held = None if drift is None else float(drift.kappa)
    if held != row["level_trend"]:
        raise RuntimeError(f"the world holds the level trend {held}, expected {row['level_trend']}")
    evaluate = evaluator(task, target)
    defects = any(task.knobs[name] > 0.0 for name in DEFECT_KNOBS)
    results: dict[str, dict[str, Any]] = {name: {} for name in models}
    frozen: dict[str, Any] = {}
    oracle: dict[str, dict[str, Any]] = {}
    mean_start: dict[str, dict[str, float]] = {}
    n_test_claims: dict[str, int] = {}
    for kind in SPLIT_KINDS:
        train, test = task.split(kind, test_size=TEST_SIZE)
        # With defects the frozen-time oracle reads the clean policies (spec §13.12, L4.3 (c)).
        clean_train = task.clean_data(train) if defects else train
        clean_test = task.clean_data(test) if defects else None
        tau_bar = mean_start_time(clean_train)
        mean_start[kind] = {"train": tau_bar, "test": mean_start_time(test)}
        n_test_claims[kind] = int(test.claim_count.sum())
        oracle[kind] = _scored(_oracle_report, task, target, train, test, evaluate)
        frozen[kind] = _scored(_frozen_report, task, target, test, tau_bar, evaluate, clean_test)
        for name in models:
            results[name][kind] = _scored(_model_report, name, target, train, test, evaluate)
        del train, test, clean_train, clean_test
        gc.collect()
    for entry in (*results.values(), frozen):
        entry["margin"] = entry["random"]["score"] - entry["out_of_time"]["score"]
    row["results"] = results
    row["frozen_oracle"] = frozen
    row["oracle"] = {kind: entry["score"] for kind, entry in oracle.items()}
    row["oracle_ok"] = all(score == 1.0 for score in row["oracle"].values())
    row["failures"] = [
        name
        for name in models
        if not results[name]["out_of_time"]["score"] < results[name]["random"]["score"]
    ]
    notes = [
        f"{name}, {kind}: {message}"
        for name, entry in (*results.items(), (FROZEN, frozen), ("Oracle", oracle))
        for kind in SPLIT_KINDS
        for message in [
            *entry[kind]["warnings"],
            *([f"error: {entry[kind]['error']}"] if "error" in entry[kind] else []),
        ]
    ]
    if not row["oracle_ok"]:
        notes.append(f"Oracle Score is not 1: {row['oracle']}")
    row["warnings"] = notes
    row["mean_start"] = mean_start
    row["n_test_claims"] = n_test_claims
    row["version"] = insbench.__version__
    del task
    gc.collect()
    row["total_s"] = round(time.perf_counter() - row_start, 3)
    row["peak_rss_mb"] = peak_rss_mb()
    return row


def _drift_job(job: dict[str, Any]) -> dict[str, Any]:
    """Run `drift_row` with the keyword arguments of one job (picklable, for the pool)."""
    return drift_row(**job)


def read_rows(path: str) -> list[dict[str, Any]]:
    """Read the JSON lines of `path`; a missing file has no rows.

    Raises
    ------
    ValueError
        If a line is not an output line of this script (no ``frozen_oracle``).
    """
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    for number, row in enumerate(rows, start=1):
        if "frozen_oracle" not in row or "results" not in row or "knobs" not in row:
            raise ValueError(f"{path}, row {number}: not a line of drift_table.py; use a new file")
    return rows


def run(
    path: str,
    levels: Iterable[int],
    dgp_seeds: Iterable[int],
    settings: Iterable[str],
    workers: int,
    *,
    seed: int | None = None,
    seeds: Iterable[int] | None = None,
    overrides: Mapping[str, Any] | None = None,
    level_trend: float | None = None,
    proxies_only: bool = False,
) -> int:
    """Compute every missing (level, world, setting, sample seed) and append it to `path`.

    Parameters
    ----------
    path : str
        Output file (JSON lines), created if missing.
    levels : iterable of int
        Levels to run.
    dgp_seeds : iterable of int
        Worlds to run at each level.
    settings : iterable of str
        Drift settings to run (`SETTINGS`).
    workers : int
        Number of worker processes; 1 runs in this process.
    seed : int, optional
        Sample seed of every world; by default ``seed = dgp_seed``.
    seeds : iterable of int, optional
        Run every world once with each of these sample seeds (the noise
        estimate); exclusive with `seed`.
    overrides : mapping, optional
        Knob overrides on top of each setting's.
    level_trend : float, optional
        κ of every task with concept drift (`level_trend_override`).
    proxies_only : bool, default False
        Fit only `Null` (the screen).

    Returns
    -------
    int
        Number of lines computed by this call.

    Raises
    ------
    ValueError
        If both `seed` and `seeds` are given, or a job is refused
        (`check_protocol`, `check_setting`), before anything is computed.
    """
    if seed is not None and seeds is not None:
        raise ValueError("give either seed or seeds, not both")
    seed_range = seeds is not None
    sample_seeds: list[int | None] = list(seeds) if seeds is not None else [seed]
    sampling = sampling_key(seed, seed_range)
    done = {resume_key(row) for row in read_rows(path)}
    jobs: list[dict[str, Any]] = []
    worlds, chosen = list(dgp_seeds), list(settings)
    for level in levels:
        for dgp_seed in worlds:
            for setting in chosen:
                for sample_seed in sample_seeds:
                    job: dict[str, Any] = {
                        "level": level,
                        "dgp_seed": dgp_seed,
                        "setting": setting,
                        "seed": sample_seed,
                        "sampling": sampling,
                        "overrides": dict(overrides) if overrides else None,
                        "level_trend": level_trend,
                        "proxies_only": proxies_only,
                    }
                    check_protocol(
                        dgp_seed,
                        seed=sample_seed,
                        overrides=overrides,
                        level_trend=level_trend,
                        proxies_only=proxies_only,
                        seed_range=seed_range,
                        level=level,
                    )
                    check_setting(setting, setting_overrides(setting, overrides), level_trend)
                    if resume_key(row_identity(**job)) not in done:
                        jobs.append(job)
    with open(path, "a", encoding="utf-8") as handle:
        if workers == 1:
            results: Iterable[dict[str, Any]] = map(_drift_job, jobs)
            for row in results:
                handle.write(json.dumps(row) + "\n")
                handle.flush()
        else:
            context = multiprocessing.get_context("spawn")
            with context.Pool(workers) as pool:
                for row in pool.imap_unordered(_drift_job, jobs):
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
    return len(jobs)


# --- summary ---------------------------------------------------------------------------


def seed_ranges(seeds: Iterable[int]) -> str:
    """Describe a set of integers as comma-separated ranges, e.g. ``0-99, 2000-2019``."""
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


def _entries(row: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Return the entries of a line by name: its models, then the frozen-time oracle."""
    return {**row["results"], FROZEN: row["frozen_oracle"]}


def group_key(row: Mapping[str, Any]) -> tuple[str, str, str, str, str]:
    """Return what the summary groups lines by: setting, overrides, κ, mode and sampling."""
    return (
        row["setting"],
        row["overrides"],
        json.dumps(row["level_trend"]),
        row["mode"],
        row["sampling"],
    )


def _kappa_text(level_trend: float | None) -> str:
    return "κ not used (no concept drift)" if level_trend is None else f"κ {level_trend:+.4g}/year"


def _heading(row: Mapping[str, Any]) -> str:
    mode = "models fitted" if row["mode"] == "full" else "screening proxies only (Null fitted)"
    return (
        f"Setting {row['setting']} ({row['target']}), overrides {row['overrides']}, "
        f"{_kappa_text(row['level_trend'])}, {row['sampling']}, {mode}"
    )


def _median(values: Iterable[float]) -> float:
    finite = [value for value in values if not math.isnan(value)]
    return statistics.median(finite) if finite else math.nan


def _sd_range(sd: float, n: int) -> str:
    """Return the 90 % range of the true sd given an estimate `sd` from `n` values."""
    if n < 2:
        return "n/a"
    from scipy.stats import chi2

    df = n - 1
    low = sd * math.sqrt(df / chi2.ppf(0.95, df))
    high = sd * math.sqrt(df / chi2.ppf(0.05, df))
    return f"{low:.4f}-{high:.4f}"


def noise_estimates(
    rows: Iterable[Mapping[str, Any]],
) -> dict[tuple[str, str, str, str, int, str], tuple[float, int]]:
    """Return the sd of the paired margin per setting, overrides, κ, mode, level and entry.

    Parameters
    ----------
    rows : iterable of mapping
        Output lines; only those of a seed range (`SEED_RANGE`) are used.

    Returns
    -------
    dict
        ``(setting, overrides, κ text, mode, level, name) -> (sd, n)``: the sd
        (ddof 1) of the margin over the sample seeds of each world, pooled
        over the worlds of the range (mean of the variances; one world,
        ``dgp_seed`` 0, in the tuning rule), and the number of margins.
    """
    margins: dict[tuple[Any, ...], dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["sampling"] != SEED_RANGE:
            continue
        setting, overrides, kappa, mode, _ = group_key(row)
        for name, entry in _entries(row).items():
            key = (setting, overrides, kappa, mode, row["level"], name)
            margins[key][row["dgp_seed"]].append(entry["margin"])
    estimates: dict[tuple[str, str, str, str, int, str], tuple[float, int]] = {}
    for key, by_world in margins.items():
        samples = [values for values in by_world.values() if len(values) >= 2]
        if samples:
            variance = statistics.fmean(statistics.variance(values) for values in samples)
            estimates[key] = (math.sqrt(variance), sum(len(values) for values in samples))
    return estimates


def _ordered(value: float) -> float:
    """Return `value`, or -inf for NaN: a margin without a Score (an error) is the smallest."""
    return -math.inf if math.isnan(value) else value


def _smallest(rows: Sequence[Mapping[str, Any]], name: str) -> tuple[float, Mapping[str, Any]]:
    """Return the smallest margin of entry `name` over `rows` (NaN first) and its row."""
    row = min(rows, key=lambda row: _ordered(_entries(row)[name]["margin"]))
    return _entries(row)[name]["margin"], row


def _where(row: Mapping[str, Any]) -> str:
    return f"level {row['level']}, dgp_seed {row['dgp_seed']}"


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def level_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return the Markdown table of one level of a group: one line per model and the proxy ii.

    Parameters
    ----------
    rows : sequence of mapping
        Output lines of one group and level.

    Returns
    -------
    list of str
        A table with, per model and for the frozen-time oracle: the median
        and smallest margin, in how many rows Score(out_of_time) <
        Score(random), and the median Score, Gini ratio and calibration ratio
        on the random and the out-of-time split, and the median seconds of
        both fits.
    """
    seeds = rows[0]["sampling"] == SEED_RANGE
    lines = [
        "| model | median ΔS | min ΔS | OOT < random | Score random / OOT | "
        "Gini ratio random / OOT | calibration random / OOT | seconds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in _entries(rows[0]):
        entries = [_entries(row)[name] for row in rows]
        smallest, where = _smallest(rows, name)
        lower = sum(entry["out_of_time"]["score"] < entry["random"]["score"] for entry in entries)
        pairs = {
            quantity: " / ".join(
                f"{_median(entry[kind][quantity] for entry in entries):.4f}" for kind in SPLIT_KINDS
            )
            for quantity in ("score", "gini_ratio", "calibration")
        }
        seconds = _median(sum(entry[kind]["seconds"] for kind in SPLIT_KINDS) for entry in entries)
        at = f"seed {where['seed']}" if seeds else f"dgp_seed {where['dgp_seed']}"
        lines.append(
            f"| {name} | {_median(entry['margin'] for entry in entries):.4f} | "
            f"{smallest:.4f} ({at}) | {lower} of {len(rows)} | {pairs['score']} | "
            f"{pairs['gini_ratio']} | {pairs['calibration']} | {seconds:.1f} |"
        )
    return lines


def _warning_lines(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return one line per entry whose fits warned: in how many rows, with the first message."""
    lines = []
    for name in _entries(rows[0]):
        warned = [
            message
            for row in rows
            for kind in SPLIT_KINDS
            for message in _entries(row)[name][kind]["warnings"]
        ]
        count = sum(
            any(_entries(row)[name][kind]["warnings"] for kind in SPLIT_KINDS) for row in rows
        )
        if count:
            lines.append(f"- warnings of {name} in {count} of {len(rows)} rows; first: {warned[0]}")
        errors = [
            _entries(row)[name][kind]["error"]
            for row in rows
            for kind in SPLIT_KINDS
            if "error" in _entries(row)[name][kind]
        ]
        if errors:
            failed = sum(
                any("error" in _entries(row)[name][kind] for kind in SPLIT_KINDS) for row in rows
            )
            lines.append(
                f"- errors of {name} (Score NaN) in {failed} of {len(rows)} rows; "
                f"first: {errors[0]}"
            )
    return lines


def noise_section(rows: Sequence[Mapping[str, Any]]) -> str:
    """Format the noise estimate of a seed-range group: the sd of the paired margin.

    Parameters
    ----------
    rows : sequence of mapping
        Output lines of one seed-range group.

    Returns
    -------
    str
        Markdown: per level a table of the margins over the sample seeds of
        each model and of the frozen-time oracle (mean, sd with its 90 % range
        from the chi-square distribution, smallest), then the same per-level
        tables as a world group.
    """
    worlds = seed_ranges(row["dgp_seed"] for row in rows)
    seeds = seed_ranges(row["seed"] for row in rows)
    lines = [
        f"### Noise estimate. {_heading(rows[0])}",
        "",
        f"{_plural(len(rows), 'row')}: dgp_seed {worlds}, seeds {seeds}, "
        f"levels {seed_ranges(row['level'] for row in rows)}. ΔS = Score(random) - "
        "Score(out_of_time); the sd is that of the paired difference over sample seeds "
        f"(spec §12.12, tuning rule step 3; the confirmation asks ΔS ≥ {CONFIRMATION_SDS:g} sd).",
        "",
        "| level | model | seeds | mean ΔS | sd ΔS | 90 % range of the sd | min ΔS |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    estimates = noise_estimates(rows)
    setting, overrides, kappa, mode, _ = group_key(rows[0])
    for level in sorted({row["level"] for row in rows}):
        at_level = [row for row in rows if row["level"] == level]
        for name in _entries(at_level[0]):
            margins = [_entries(row)[name]["margin"] for row in at_level]
            sd, n = estimates.get((setting, overrides, kappa, mode, level, name), (math.nan, 0))
            lines.append(
                f"| {level} | {name} | {len(margins)} | {statistics.fmean(margins):.4f} | "
                f"{sd:.4f} | {_sd_range(sd, n)} | {min(margins, key=_ordered):.4f} |"
            )
    for level in sorted({row["level"] for row in rows}):
        at_level = [row for row in rows if row["level"] == level]
        lines.extend(["", f"#### Level {level}", "", *level_table(at_level)])
    return "\n".join(lines)


def world_section(
    rows: Sequence[Mapping[str, Any]],
    estimates: Mapping[tuple[str, str, str, str, int, str], tuple[float, int]],
) -> str:
    """Format a group of worlds: per-level tables, the criterion, the screen and the checks.

    Parameters
    ----------
    rows : sequence of mapping
        Output lines of one group (one sample seed per world).
    estimates : mapping
        Noise estimates (`noise_estimates`) of the whole file; when they
        cover this group's setting, overrides, κ and mode, the confirmation
        of step 3 of the tuning rule is added.

    Returns
    -------
    str
        Markdown.
    """
    setting, overrides, kappa, mode, _ = group_key(rows[0])
    levels = sorted({row["level"] for row in rows})
    lines = [
        f"### {_heading(rows[0])}",
        "",
        f"{_plural(len(rows), 'row')}: levels {seed_ranges(levels)}, dgp_seed "
        f"{seed_ranges(row['dgp_seed'] for row in rows)}. ΔS = Score(random) - "
        "Score(out_of_time) on the test parts (median over worlds; Scores are comparable "
        "within a level only).",
    ]
    confirmed: list[bool] = []
    missing: list[str] = []
    for level in levels:
        at_level = sorted(
            (row for row in rows if row["level"] == level), key=lambda row: row["dgp_seed"]
        )
        lines.extend(["", f"#### Level {level} ({_plural(len(at_level), 'world')})", ""])
        lines.extend(level_table(at_level))
        lines.append("")
        oracle_ok = sum(row["oracle_ok"] for row in at_level)
        lines.append(f"- Oracle Score 1 on both splits in {oracle_ok} of {len(at_level)} worlds")
        lines.extend(_warning_lines(at_level))
        presets = {json.dumps(row["knobs"], sort_keys=True) for row in at_level}
        if len(presets) > 1:
            lines.append(
                f"- **mixed knobs**: {len(presets)} sets of resolved knobs (a preset changed)"
            )
        seconds = _median(row["total_s"] for row in at_level)
        make = _median(row["make_task_s"] for row in at_level)
        rss = [row["peak_rss_mb"] for row in at_level if row.get("peak_rss_mb") is not None]
        lines.append(
            f"- median seconds per row {seconds:.1f} (make_task {make:.1f})"
            + (f"; largest peak RSS {max(rss):,.0f} MB" if rss else "")
        )
        parts = []
        for name in at_level[0]["results"]:
            estimate = estimates.get((setting, overrides, kappa, mode, level, name))
            if estimate is None:
                if level in LEVELS:
                    missing.append(f"{name} at level {level}")
                continue
            sd, n = estimate
            margins = [row["results"][name]["margin"] for row in at_level]
            passed = sum(margin >= CONFIRMATION_SDS * sd for margin in margins)
            if level in LEVELS:  # level 4 is reported, not part of the confirmation
                confirmed.append(passed == len(at_level))
            ratio = min(margins, key=_ordered) / sd if sd > 0 else math.inf
            parts.append(
                f"{name} {passed} of {len(at_level)} (sd {sd:.4f} from {n} seeds; "
                f"smallest ΔS/sd {ratio:.1f})"
            )
        if parts:
            lines.append(f"- ΔS ≥ {CONFIRMATION_SDS:g} sd (prov.): " + "; ".join(parts))
    lines.extend(["", "#### All levels", ""])
    lines.extend(_criterion_lines([row for row in rows if row["level"] in LEVELS], mode))
    reported = [row for row in rows if row["level"] not in LEVELS]
    if reported:
        lines.extend(_reported_lines(reported))
    if confirmed:
        verdict = "confirmed" if all(confirmed) and not missing else "not confirmed"
        lines.append(
            f"- confirmation (tuning rule step 3: ΔS ≥ {CONFIRMATION_SDS:g} sd (prov.) for every "
            f"model in every world): {verdict}"
            + (f"; no noise estimate for {', '.join(missing)}" if missing else "")
        )
    return "\n".join(lines)


def _criterion_lines(rows: Sequence[Mapping[str, Any]], mode: str) -> list[str]:
    """Return the criterion and screen lines of a group over its rows at levels 0-3 (§12.12).

    Level 4 is reported, not a criterion (`_reported_lines`); a group without
    rows at levels 0-3 gets no criterion line.
    """
    if not rows:
        return []
    lines: list[str] = []
    failures = [
        f"{name} ({row['level']}, {row['dgp_seed']}: ΔS {row['results'][name]['margin']:+.4f})"
        for row in sorted(rows, key=lambda row: (row["level"], row["dgp_seed"]))
        for name in row["failures"]
    ]
    pairs = sum(len(row["models"]) for row in rows)
    if mode == "full":
        verdict = "holds" if not failures else f"fails in {len(failures)} of {pairs} fits"
        lines.append(
            "- **criterion** (spec §12.12) Score(out_of_time) < Score(random) for every model, "
            f"level and world: {verdict}"
            + (
                f"; failures (model (level, dgp_seed)): {', '.join(failures[:20])}"
                if failures
                else ""
            )
        )
    elif failures:
        lines.append(f"- Null scores no lower out of time in: {', '.join(failures[:20])}")
    null_min, null_row = _smallest(rows, "Null")
    frozen_min, frozen_row = _smallest(rows, FROZEN)
    both = sum(
        row["results"]["Null"]["margin"] >= SCREEN_MARGIN
        and row["frozen_oracle"]["margin"] >= SCREEN_MARGIN
        for row in rows
    )
    verdict = "passes" if both == len(rows) else "fails"
    lines.append(
        f"- screen (tuning rule step 2: both proxies ≥ {SCREEN_MARGIN:g} (prov.) in every world "
        f"and at every level): {verdict}, in {both} of {len(rows)} (level, world) pairs; "
        f"smallest ΔS of Null {null_min:.4f} ({_where(null_row)}), of the {FROZEN} "
        f"{frozen_min:.4f} ({_where(frozen_row)})"
    )
    oracle_ok = sum(row["oracle_ok"] for row in rows)
    lines.append(f"- Oracle Score 1 on both splits in {oracle_ok} of {len(rows)} rows")
    return lines


def _reported_lines(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return the lines of the rows at level 4: reported, without a criterion (spec §13.10)."""
    lower = sum(len(row["models"]) - len(row["failures"]) for row in rows)
    pairs = sum(len(row["models"]) for row in rows)
    null_min, null_row = _smallest(rows, "Null")
    frozen_min, frozen_row = _smallest(rows, FROZEN)
    oracle_ok = sum(row["oracle_ok"] for row in rows)
    return [
        f"- level 4 (reported, no criterion; not part of the lines above): Score(out_of_time) < "
        f"Score(random) in {lower} of {pairs} fits; smallest ΔS of Null {null_min:.4f} "
        f"({_where(null_row)}), of the {FROZEN} {frozen_min:.4f} ({_where(frozen_row)}); "
        f"Oracle Score 1 on both splits in {oracle_ok} of {len(rows)} rows"
    ]


def summary(path: str) -> str:
    """Summarize an output file of ``run``.

    Parameters
    ----------
    path : str
        Output file of ``run``.

    Returns
    -------
    str
        Markdown, one section per setting, overrides, κ, mode and sampling
        (`world_section`, `noise_section`).
    """
    rows = read_rows(path)
    if not rows:
        return f"{path}: no rows"
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[group_key(row)].append(row)
    estimates = noise_estimates(rows)
    sections = []
    order = list(SETTINGS)  # F, S, P, as in spec §12.12
    for key in sorted(groups, key=lambda key: (order.index(key[0]), key)):
        group = groups[key]
        sections.append(
            noise_section(group) if key[-1] == SEED_RANGE else world_section(group, estimates)
        )
    return "\n\n".join(sections)


def row_table(rows: Iterable[Mapping[str, Any]]) -> str:
    """Format output lines as one table row per (level, world, setting, model), for failures.

    Parameters
    ----------
    rows : iterable of mapping
        Output lines of ``run`` or `drift_row`.

    Returns
    -------
    str
        A Markdown table: level, dgp_seed, seed, setting, model, Score on
        both splits, the margin, the Gini ratios, the calibration ratios and
        the number of warnings; the frozen-time oracle and the Oracle Scores
        are rows of their own.
    """
    lines = [
        "| level | dgp_seed | seed | setting | model | Score random | Score OOT | ΔS | "
        "Gini ratio random / OOT | calibration random / OOT | warnings |",
        "| ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        head = f"| {row['level']} | {row['dgp_seed']} | {row['seed']} | {row['setting']}"
        for name, entry in _entries(row).items():
            random, late = entry["random"], entry["out_of_time"]
            mark = " **(fails)**" if name in row["failures"] else ""
            lines.append(
                f"{head} | {name}{mark} | {random['score']:.4f} | {late['score']:.4f} | "
                f"{entry['margin']:+.4f} | {random['gini_ratio']:.4f} / {late['gini_ratio']:.4f} "
                f"| {random['calibration']:.4f} / {late['calibration']:.4f} | "
                f"{len(random['warnings']) + len(late['warnings'])} |"
            )
        oracle = row["oracle"]
        lines.append(
            f"{head} | Oracle | {oracle['random']!r} | {oracle['out_of_time']!r} | | | | |"
        )
    return "\n".join(lines)


# --- command line ----------------------------------------------------------------------


def parse_seed_range(text: str) -> range:
    """Parse ``"A-B"`` (or ``"A"``) into ``range(A, B + 1)``, for ``--seeds``.

    Raises
    ------
    argparse.ArgumentTypeError
        If `text` is not two non-negative integers ``A <= B`` joined by ``-``.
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
    run_parser = commands.add_parser("run", help="score worlds and append them to a file")
    run_parser.add_argument("path", help="output file, JSON lines")
    run_parser.add_argument(
        "--levels",
        type=int,
        nargs="+",
        default=list(LEVELS),
        help="levels (default: 0 1 2 3, the drift criterion; 4 adds the data defects of v0.4)",
    )
    run_parser.add_argument("--first", type=int, default=0, help="first dgp_seed")
    run_parser.add_argument("--last", type=int, default=19, help="last dgp_seed, inclusive")
    sampling = run_parser.add_mutually_exclusive_group()
    sampling.add_argument(
        "--seed", type=int, default=None, help="sample seed of every world (default: dgp_seed)"
    )
    sampling.add_argument(
        "--seeds",
        "--seed-range",
        type=parse_seed_range,
        default=None,
        metavar="A-B",
        help="run every world with each sample seed A..B (the noise estimate: dgp_seed 0, 1-20)",
    )
    run_parser.add_argument(
        "--setting",
        nargs="+",
        choices=tuple(SETTINGS),
        default=list(SETTINGS),
        help="drift settings to run (default: F S P)",
    )
    run_parser.add_argument(
        "--overrides",
        type=json.loads,
        default=None,
        help="knob overrides as JSON on top of the setting's, e.g. '{\"inflation\": 0.05}' "
        "(one --setting only)",
    )
    run_parser.add_argument(
        "--override",
        type=parse_override,
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="one knob override on top of every setting's, repeatable; VALUE as JSON, else a "
        "string (e.g. severity_family=lognormal); one --setting only for a drift knob",
    )
    run_parser.add_argument(
        "--level-trend",
        type=float,
        default=None,
        metavar="KAPPA",
        help="level trend kappa per year for the tasks with concept drift (default: "
        f"insbench.timeline.LEVEL_TREND = {library_level_trend()})",
    )
    run_parser.add_argument(
        "--proxies-only",
        action="store_true",
        help="fit only Null: the screening proxies of the tuning rule",
    )
    run_parser.add_argument("--workers", type=int, default=1, help="worker processes")
    summary_parser = commands.add_parser("summary", help="print the Markdown summary of a file")
    summary_parser.add_argument("path", help="output file of run")
    args = parser.parse_args(argv)
    if args.command == "run":
        if args.workers < 1:
            parser.error("--workers must be at least 1")
        if args.last < args.first:
            parser.error("--last must not be smaller than --first")
        if args.seed is not None and args.seed < 0:
            parser.error("--seed must not be negative")
        unknown = sorted(set(args.levels) - set(ACCEPTED_LEVELS))
        if unknown:
            parser.error(f"--levels must be among {ACCEPTED_LEVELS}, got {unknown}")
        args.levels = sorted(set(args.levels))
        args.setting = [setting for setting in SETTINGS if setting in args.setting]
        if args.overrides is not None:
            if not isinstance(args.overrides, dict):
                parser.error("--overrides must be a JSON object")
            if len(args.setting) != 1:
                parser.error("--overrides changes one setting: give exactly one --setting")
        if args.override:
            if len(args.setting) != 1 and any(key in DRIFT_KNOBS for key, _ in args.override):
                parser.error(
                    "--override of a drift knob changes one setting: give exactly one --setting"
                )
            try:
                args.overrides = merge_overrides(args.overrides, args.override)
            except ValueError as error:
                parser.error(str(error))
        if args.level_trend is not None:
            if not (math.isfinite(args.level_trend) and abs(args.level_trend) <= 1.0):
                parser.error("--level-trend must be finite with |kappa| <= 1")
            used = [
                setting
                for setting in args.setting
                if effective_level_trend(setting_overrides(setting, args.overrides), 0.0)
                is not None
            ]
            if not used:
                print(
                    "warning: --level-trend has no effect: no setting has concept_drift > 0",
                    file=sys.stderr,
                )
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
        Exit status: 0, or 2 if a job is refused (acceptance worlds, setting P).
    """
    args = parse_args(argv)
    if args.command == "run":
        try:
            count = run(
                args.path,
                args.levels,
                range(args.first, args.last + 1),
                args.setting,
                args.workers,
                seed=args.seed,
                seeds=args.seeds,
                overrides=args.overrides,
                level_trend=args.level_trend,
                proxies_only=args.proxies_only,
            )
        except (TypeError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(f"computed {count} rows into {args.path}")
    else:
        print(summary(args.path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
