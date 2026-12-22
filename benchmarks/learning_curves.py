"""Learning curves of the baselines: Score against the number of policies.

For each level, world and size n (``--n-policies``; by default 10,000,
25,000, 50,000, 100,000 and 200,000) ``run`` generates
``make_task(level, n_policies=n, dgp_seed=..., seed=...)`` with
``seed = dgp_seed`` (``--seed`` fixes one sample seed for every world
instead), splits it with ``split("random", test_size=0.2)``, fits the models
of the target (``--target``) on the training part and scores them on the test
part:

* ``frequency`` (the default): `PoissonGLM`, `PoissonGAM` and
  `LightGBMPoisson`, scored by ``Task.evaluate``, together with the class
  ceilings of the test part (``Task.ceilings``); at level 3 (spec §12.12) the
  flat `PoissonGLM`, `PoissonGLMM`, ``PoissonGLM-nohc`` (`PoissonGLM` fitted
  and scored without the columns ``vehicle_model`` and ``postcode``),
  `PoissonGAM`, `LightGBMPoisson` and ``PoissonGLMM-iid``
  (``PoissonGLMM(spatial=False)``);
* ``severity``: `GammaGLM`, scored by ``Task.evaluate_severity`` (spec §10.7);
* ``pure_premium``: `LightGBMTweedie` and the product ``PoissonGLM x
  GammaGLM`` of a frequency and a severity prediction, scored by
  ``Task.evaluate_pure_premium`` at its default power 1.5.

The ceilings are those of the frequency, so they are computed only for it. The
policies of a smaller task are the first policies of a larger one with the
same seeds (spec §2), so the curve of a world follows one growing portfolio;
the split is drawn anew for each n. At n = 200,000 this is the data protocol
of spec §9 and of ``score_table.py``.

Each (level, world, n, target) becomes one JSON line of the output file, with
the Score of each model and the seconds and the number of warnings of its fit,
prediction and evaluation (at small n the GLMs and the GAM may warn about
columns without claims, spec §8.6, D-045; `PoissonGLMM` warns when it does not
converge; for a product, of both factors), with their distinct texts. A fit
refused with a `ValueError` (for example too few policies for the
parameters; ``numpy.linalg.LinAlgError`` is one) or failed with a
`RuntimeError` is recorded as a NaN Score with its message (``<model>_error``)
and the run goes on. The run is
resumable: a line already in the file with the same level, world, n, sample
seeds, overrides and target is skipped (lines written before ``--target``
existed are frequency lines). Jobs run in parallel in ``--workers`` processes
(spawn context), each limited to one BLAS/OpenMP thread; every fitted model is
deleted and garbage collected once it has been scored.

A Score is comparable between models at the same n, not across n, levels or
signal strengths. The ceilings are the in-sample optima of the linear and of
the additive class on the same test part. A model of a class stays below its
ceiling by its estimation cost, which shrinks as n grows, plus its
approximation error against the class, which does not (for `PoissonGAM`, the
fixed-knot clamped splines: 0.001-0.011 at 200,000 policies on tuning worlds);
a model outside a class (boosting) may exceed it. At small n the test part is
small too, and the in-sample optimum is optimistic: the additive ceiling
exceeds the Score of the additive class's best model fitted on 200,000
policies by 0.05-0.08 at n = 10,000 (2,000 test policies), 0.01-0.014 at
n = 50,000 and about 0.003 at n = 200,000 (level 2, tuning worlds).

``summary`` prints, for each level, sample seeds, overrides and target, a
Markdown table of the median Score of each model (and, for the frequency, the
median ceilings, otherwise the median number of training claims) by n, with
the number of worlds, and the fits that raised warnings or were refused
(medians leave refused fits out). At level 3 a second table gives, per n, the
number of worlds in which `PoissonGLMM` has a higher Score than the flat
`PoissonGLM`, ``PoissonGLM-nohc`` and ``PoissonGLMM-iid``, counted separately
over the worlds where neither fit warned, those where the only warnings were
D-045 warnings (spec §12.12: "fits with a D-045 warning are counted
separately") and those with another warning (a `PoissonGLMM` that did not
converge); worlds with a refused fit are not compared. The notes under a
table give, per model and size, the worlds with warnings and, for lines of
v0.3, how many of them had a D-045 warning. Which model is best at which n is a
result, not an acceptance criterion.

**Level 4** (spec §13.12, Reported results): each (world, n) is generated
twice, the level-4 task, whose data carry defects, and its twin with every
defect knob at 0 (``score_table.TWIN_OVERRIDES``). The six models of L4.2
(``score_table.L42_MODELS``: `LightGBMPoisson`, `PoissonGLMM`, `PoissonGLM`
and `PoissonGAM` without the hc columns, `GammaGLM`, `LightGBMTweedie`) are
fitted on the observed training part and scored on the observed test part
(the column of the model key), and fitted and scored on the twin (the key with
`CLEAN_SUFFIX`), each with the evaluation of its target. Such a line has the
target `LEVEL4_TARGET` (all three targets at once; ``--target`` does not apply
to level 4), and its summary adds, per n, the number of worlds in which the
observed Score is lower than the clean one.

Presets are tuned on ``dgp_seed`` 0-99 only; ``dgp_seed`` 1000-1019 (v0.1 and
v0.2, D-023), 2000-2019 (v0.3, D-090) and 3000-3019 (v0.4, D-129) are the
pre-registered acceptance worlds and must not be used to choose knobs.
``--seed`` with the sample seed of an acceptance world is refused unless it is
the one world run, since a portfolio is a function of its sample seed (D-058;
exit status 2). The worlds 3000-3019 run only the protocol: level 4, ``seed =
dgp_seed``, no overrides, sizes among the defaults (exit status 2 otherwise).
The reserved worlds of v1.0, ``dgp_seed`` 4000-4019, 5000-5019 and
10000-10999 (`RESERVED_WORLDS`, D-157), are refused as worlds and as sample
seeds (exit status 2).

Usage::

    python benchmarks/learning_curves.py run curves.jsonl --levels 1 2 --first 0 --last 9 \
        --workers 2
    python benchmarks/learning_curves.py run small.jsonl --levels 1 --first 0 --last 0 \
        --n-policies 10000 25000
    python benchmarks/learning_curves.py run severity.jsonl --levels 0 1 2 --target severity
    python benchmarks/learning_curves.py run curves3.jsonl --levels 3 --first 0 --last 4 \
        --seed 0 --workers 2
    python benchmarks/learning_curves.py run curves_v04.jsonl --levels 4 --first 3000 \
        --last 3019 --workers 2                  # reported results of v0.4 (spec §13.12)
    python benchmarks/learning_curves.py summary curves.jsonl
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing
import os
import re
import statistics
import sys
import time
import warnings
from collections import defaultdict
from collections.abc import Iterable, Sequence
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

# score_table.py is the single source of the level-4 models and the twin; it sits next
# to this script.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import score_table  # noqa: E402

import insbench.baselines  # noqa: E402
from insbench import make_task  # noqa: E402
from insbench.task import Dataset  # noqa: E402

N_POLICIES = (10_000, 25_000, 50_000, 100_000, 200_000)
"""Default sizes of the curves; 200,000 is the size of the acceptance protocol (spec §9)."""
SPLIT_KIND = "random"
"""Kind of split (spec §9, Data)."""
TEST_SIZE = 0.2
"""Share of policies in the test part (spec §9, Data)."""
ACCEPTANCE_WORLDS = range(1000, 1020)
"""Pre-registered acceptance worlds of v0.1 and v0.2 (spec §9, D-023)."""
ACCEPTANCE_WORLDS_V03 = range(2000, 2020)
"""Pre-registered acceptance worlds of the v0.3 criteria (spec §12.12, D-090)."""
ACCEPTANCE_WORLDS_V04 = range(3000, 3020)
"""Pre-registered acceptance worlds of the v0.4 criteria (spec §13.12, D-129): protocol only."""
RESERVED_WORLDS = (range(4000, 4020), range(5000, 5020), range(10000, 11000))
"""Reserved worlds of v1.0 (D-157): 4000-4019, never built (D-217), the D-071 criterion (D-179)
and the family worlds. No protocol of this tool runs on them: refused as worlds and as seeds."""
MODELS = ("PoissonGLM", "PoissonGAM", "LightGBMPoisson")
"""Frequency models fitted at every size at levels 0-2, by class name in insbench.baselines."""
NOHC = "PoissonGLM-nohc"
"""`PoissonGLM` fitted and scored without the columns ``vehicle_model`` and ``postcode``."""
IID = "PoissonGLMM-iid"
"""``PoissonGLMM(spatial=False)``: independent postcode effects (spec §12.10)."""
LEVEL3_MODELS = ("PoissonGLM", "PoissonGLMM", NOHC, "PoissonGAM", "LightGBMPoisson", IID)
"""Frequency models fitted at every size from level 3 on (spec §12.12, Reported results)."""
VARIANTS: dict[str, tuple[str, dict[str, Any], bool]] = {
    NOHC: ("PoissonGLM", {}, True),
    IID: ("PoissonGLMM", {"spatial": False}, False),
}
"""Row names that are not class names: ``(class name, keyword arguments, drop the hc columns)``."""
HC_COLUMNS = ("vehicle_model", "postcode")
"""The high-cardinality columns of ``X`` (spec §12.3), dropped for `NOHC`."""
GLMM_RIVALS = ("PoissonGLM", NOHC, IID)
"""Models the level-3 summary compares `PoissonGLMM` with, per size (spec §12.12)."""
MAX_WARNING_CHARS = 300
"""Characters kept of a warning or refusal text in an output line."""
D045_WARNING = re.compile(r"have no claims|may not exist")
"""The two D-045 warnings of a Poisson fit (columns without training claims, an estimate
that may not exist), as in ``tests/test_acceptance.py``; other warnings (a `PoissonGLMM`
that did not converge, ...) are counted apart from them (spec §12.12, Reported results)."""
FIT_FAILURES = (ValueError, RuntimeError)
"""Exceptions of a fit or prediction recorded as a NaN Score with the message, not raised.

`ValueError` is a refusal (spec §12.10: e.g. ``n_fit <= k`` at small n;
``numpy.linalg.LinAlgError`` is one); `RuntimeError` a failed fit (`PoissonGLMM`
raises it when its penalised Hessian is not positive definite, seen at a few hundred
policies). The message keeps the exception type, so the two stay apart.
"""
TARGETS = ("frequency", "severity", "pure_premium")
"""Values of ``--target``."""
LEVEL4_TARGET = "L4.2"
"""Target of a level-4 line: the six models of L4.2 of all three targets (spec §13.12)."""
TARGET_ORDER = (*TARGETS, LEVEL4_TARGET)
"""Order of the targets in the summary."""
CLEAN_SUFFIX = "-clean"
"""Appended to a model key for its Score on the twin (clean→clean) at level 4."""
PRODUCT = " x "
"""Separator in the name of a product of a frequency and a severity model."""
TARGET_MODELS = {
    "frequency": MODELS,
    "severity": ("GammaGLM",),
    "pure_premium": ("LightGBMTweedie", f"PoissonGLM{PRODUCT}GammaGLM"),
}
"""Models of each target at levels 0-2, by class name or product of two class names."""


def target_models(level: int, target: str) -> tuple[str, ...]:
    """Return the models fitted for `target` at `level`.

    Parameters
    ----------
    level : int
        Difficulty level.
    target : str
        A name from `TARGETS`.

    Returns
    -------
    tuple of str
        `LEVEL3_MODELS` for the frequency from level 3 on, `TARGET_MODELS`
        otherwise; for `LEVEL4_TARGET` each model of ``score_table.L42_MODELS``
        followed by its clean column (`CLEAN_SUFFIX`).
    """
    if target == LEVEL4_TARGET:
        return tuple(
            name for key in score_table.L42_MODELS for name in (key, f"{key}{CLEAN_SUFFIX}")
        )
    if target == "frequency" and level >= 3:
        return LEVEL3_MODELS
    return TARGET_MODELS[target]


def row_models(row: dict[str, Any]) -> tuple[str, ...]:
    """Return the models of an output line; lines written before v0.3 have no ``models``.

    Parameters
    ----------
    row : dict
        An output line of ``run``.

    Returns
    -------
    tuple of str
        The line's ``models``, or `target_models` of its level and target.
    """
    if "models" in row:
        return tuple(row["models"])
    return target_models(row["level"], row_target(row))


# --- run -------------------------------------------------------------------------------


def overrides_key(overrides: dict[str, Any] | None) -> str:
    """Return a canonical JSON text of `overrides`, used to group and resume jobs.

    Parameters
    ----------
    overrides : dict or None
        Knob overrides.

    Returns
    -------
    str
        Sorted-key JSON; ``"{}"`` for no overrides.
    """
    return json.dumps(overrides or {}, sort_keys=True)


def sampling_key(seed: int | None) -> str:
    """Describe how the sample seed of a world is chosen, used to group and resume jobs.

    Parameters
    ----------
    seed : int or None
        A sample seed for every world, or ``None`` for ``seed = dgp_seed``.

    Returns
    -------
    str
        ``"seed = dgp_seed"`` or ``"seed = <seed>"``.
    """
    return "seed = dgp_seed" if seed is None else f"seed = {seed}"


def check_reserved(seed: int | None, dgp_seeds: Iterable[int]) -> None:
    """Refuse the reserved worlds of v1.0 as worlds and as sample seeds (D-157).

    Parameters
    ----------
    seed : int or None
        The sample seed of every world, or ``None`` for ``seed = dgp_seed``.
    dgp_seeds : iterable of int
        The worlds of the run.

    Raises
    ------
    ValueError
        If `seed` or a world of `dgp_seeds` is in `RESERVED_WORLDS`.
    """
    values = {*dgp_seeds, *(() if seed is None else (seed,))}
    reserved = sorted(value for value in values if any(value in r for r in RESERVED_WORLDS))
    if reserved:
        shown = ", ".join(map(str, reserved[:5])) + (", ..." if len(reserved) > 5 else "")
        raise ValueError(
            f"{shown}: reserved worlds of v1.0 (4000-4019, 5000-5019, 10000-10999; D-157), "
            "used only by their registered acceptance tests; tune on dgp_seed 0-99"
        )


def check_sample_seed(seed: int | None, dgp_seeds: Iterable[int]) -> None:
    """Refuse the sample seed of an acceptance world on any other world (D-058, D-090).

    A portfolio is a function of its sample seed (D-058), so ``--seed 2000`` on
    a tuning world would draw the portfolio of acceptance world 2000; spec
    §12.12 allows only seeds that are "neither acceptance worlds nor
    acceptance seeds" for tuning. The protocol itself (``seed = dgp_seed``,
    or ``--seed`` equal to the one world run) is allowed.

    Parameters
    ----------
    seed : int or None
        The sample seed of every world, or ``None`` for ``seed = dgp_seed``.
    dgp_seeds : iterable of int
        The worlds of the run.

    Raises
    ------
    ValueError
        If `seed` is in `ACCEPTANCE_WORLDS`, `ACCEPTANCE_WORLDS_V03` or
        `ACCEPTANCE_WORLDS_V04` and a world of `dgp_seeds` differs from it.
    """
    if seed is None or not any(
        seed in worlds
        for worlds in (ACCEPTANCE_WORLDS, ACCEPTANCE_WORLDS_V03, ACCEPTANCE_WORLDS_V04)
    ):
        return
    others = sorted(set(dgp_seeds) - {seed})
    if others:
        shown = ", ".join(map(str, others[:5])) + (", ..." if len(others) > 5 else "")
        raise ValueError(
            f"seed {seed} is the sample seed of a pre-registered acceptance world (D-023, "
            f"D-058, D-090, D-129): it is used only with dgp_seed {seed}, not with dgp_seed "
            f"{shown}; tune with seed 0"
        )


def check_protocol_v04(
    levels: Sequence[int],
    dgp_seeds: Sequence[int],
    sizes: Sequence[int],
    *,
    seed: int | None,
    overrides: dict[str, Any] | None,
    target: str | None,
) -> None:
    """Refuse anything but the level-4 protocol on the v0.4 acceptance worlds (D-129).

    The worlds ``dgp_seed`` 3000-3019 run only the learning curves of spec
    §13.12: level 4 (`LEVEL4_TARGET`), ``seed = dgp_seed``, the preset, sizes
    among `N_POLICIES`.

    Parameters
    ----------
    levels, dgp_seeds, sizes : sequence of int
        Levels, worlds and numbers of policies of the run.
    seed : int or None
        The sample seed of every world, or ``None`` for ``seed = dgp_seed``.
    overrides : dict or None
        Knob overrides of the run.
    target : str or None
        ``--target``, ``None`` if not given.

    Raises
    ------
    ValueError
        If a world is in `ACCEPTANCE_WORLDS_V04` and the run is not the protocol.
    """
    worlds = sorted(set(dgp_seeds) & set(ACCEPTANCE_WORLDS_V04))
    if not worlds:
        return
    used = [
        text
        for text, on in (
            ("a level other than 4", any(level != 4 for level in levels)),
            ("a sample seed other than the dgp_seed", seed is not None and seed not in worlds),
            ("a sample seed shared by several worlds", seed is not None and len(worlds) > 1),
            ("overrides", bool(overrides)),
            ("--target", target is not None),
            ("sizes outside the defaults", any(n not in N_POLICIES for n in sizes)),
        )
        if on
    ]
    if used:
        raise ValueError(
            f"dgp_seed {', '.join(map(str, worlds[:5]))}{', ...' if len(worlds) > 5 else ''} "
            "are pre-registered acceptance worlds of v0.4 (D-129): they are run with the level-4 "
            f"protocol only, not with {', '.join(used)}; tune on dgp_seed 0-99"
        )


def without_hc(data: Any) -> Any:
    """Return `data` without the columns of `HC_COLUMNS` in ``X``; the rest is unchanged.

    Parameters
    ----------
    data : insbench.task.Dataset
        A training or test part.

    Returns
    -------
    insbench.task.Dataset
        The same policies, exposure, claim counts, claims and start dates.
    """
    dropped = [column for column in HC_COLUMNS if column in data.X.columns]
    return Dataset(
        data.policy_id,
        data.X.drop(columns=dropped),
        data.exposure,
        data.claim_count,
        claims=data.claims,
        start_date=data.start_date,
    )


def _cut(text: str) -> str:
    """Return `text` cut to `MAX_WARNING_CHARS` characters (a D-045 warning lists every column)."""
    return text if len(text) <= MAX_WARNING_CHARS else text[:MAX_WARNING_CHARS] + "..."


def _score(
    name: str, train: Any, test: Any, evaluate: Any
) -> tuple[float, float, list[str], str | None]:
    """Fit model `name` (both factors of a product) on `train` and score it on `test`.

    Returns the Score, the seconds of the fits, predictions and evaluation,
    the warnings they raised (``"<category>: <message>"``) and the refusal: one
    of `FIT_FAILURES` from a fit, prediction or evaluation gives the Score NaN
    and ``"<exception type>: <message>"``, a Score that is not finite gives
    NaN and ``"non-finite Score ..."``, otherwise ``None``. A name of
    `VARIANTS` builds its class with its keyword arguments, on the parts
    without the hc columns if it drops them.
    """
    start = time.perf_counter()
    error: str | None = None
    score = math.nan
    fitted: list[Any] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            predictions = []
            for factor in name.split(PRODUCT):
                cls_name, kwargs, drop_hc = VARIANTS.get(factor, (factor, {}, False))
                fit_train, fit_test = (
                    (without_hc(train), without_hc(test)) if drop_hc else (train, test)
                )
                fitted.append(getattr(insbench.baselines, cls_name)(**kwargs).fit(fit_train))
                predictions.append(fitted[-1].predict(fit_test))
            score = evaluate(math.prod(predictions), on=test).score
        except FIT_FAILURES as exc:
            error = _cut(f"{type(exc).__name__}: {exc}")
    if error is None and not math.isfinite(score):
        error, score = f"non-finite Score {score}", math.nan
    seconds = time.perf_counter() - start
    messages = [f"{item.category.__name__}: {item.message}" for item in caught]
    del fitted, caught
    gc.collect()  # fitted statsmodels objects hold reference cycles
    return score, seconds, messages, error


def score_size(
    job: tuple[int, int, int, int | None, dict[str, Any] | None]
    | tuple[int, int, int, int | None, dict[str, Any] | None, str],
) -> dict[str, Any]:
    """Generate one task of one size, fit the baselines and score them on its test part.

    Parameters
    ----------
    job : tuple
        ``(level, dgp_seed, n_policies, seed, overrides)`` or the same with
        the target appended (default ``"frequency"``); ``seed`` ``None``
        means ``seed = dgp_seed``.

    Returns
    -------
    dict
        One output line: ``level``, ``dgp_seed``, ``n_policies``, ``seed``
        (the sample seed used), ``sampling`` (see `sampling_key`),
        ``overrides`` (canonical JSON text), ``target``, ``n_train``,
        ``n_test``, ``n_train_claims``, ``n_test_claims``, ``make_task_s``,
        for the frequency the ceilings of the test part (``linear_ceiling``,
        ``additive_ceiling``) with ``best_constant_excess`` and
        ``ceilings_s``, and for each model of the target (`TARGET_MODELS`) its
        Score under its name, the seconds of its fit, prediction and
        evaluation (``<name>_s``) and the number of warnings they raised
        (``<name>_warnings``); for a product, the seconds and warnings of both
        factors. Since v0.3 also ``models`` (`target_models`), for a fit that
        warned ``<name>_warning_texts`` (the distinct texts, each cut to
        `MAX_WARNING_CHARS`), and for a refused or failed fit (`FIT_FAILURES`) the Score
        NaN and ``<name>_error``.
    """
    level, dgp_seed, n_policies, seed, overrides = job[:5]
    target = job[5] if len(job) > 5 else "frequency"
    if target == LEVEL4_TARGET:
        return score_size_v04(job[:5])
    sample_seed = dgp_seed if seed is None else seed
    start = time.perf_counter()
    task = make_task(
        level, n_policies=n_policies, dgp_seed=dgp_seed, seed=sample_seed, overrides=overrides
    )
    train, test = task.split(SPLIT_KIND, test_size=TEST_SIZE)
    row: dict[str, Any] = {
        "level": level,
        "dgp_seed": dgp_seed,
        "n_policies": n_policies,
        "seed": sample_seed,
        "sampling": sampling_key(seed),
        "overrides": overrides_key(overrides),
        "target": target,
        "n_train": len(train),
        "n_test": len(test),
        "n_train_claims": int(train.claim_count.sum()),
        "n_test_claims": int(test.claim_count.sum()),
        "make_task_s": round(time.perf_counter() - start, 3),
    }
    if target == "frequency":
        start = time.perf_counter()
        ceilings = task.ceilings(on=test)
        row["linear_ceiling"] = ceilings.linear
        row["additive_ceiling"] = ceilings.additive
        row["best_constant_excess"] = ceilings.best_constant_excess
        row["ceilings_s"] = round(time.perf_counter() - start, 3)
    evaluate = {
        "frequency": task.evaluate,
        "severity": task.evaluate_severity,
        "pure_premium": task.evaluate_pure_premium,
    }[target]
    models = target_models(level, target)
    row["models"] = list(models)
    for name in models:
        score, seconds, messages, error = _score(name, train, test, evaluate)
        row[name] = score
        row[f"{name}_s"] = round(seconds, 3)
        row[f"{name}_warnings"] = len(messages)
        if messages:
            row[f"{name}_warning_texts"] = list(dict.fromkeys(map(_cut, messages)))
        if error is not None:
            row[f"{name}_error"] = error
    del task, train, test
    gc.collect()
    return row


def score_size_v04(job: tuple[int, int, int, int | None, dict[str, Any] | None]) -> dict[str, Any]:
    """Generate one level-4 task of one size and its twin, and score the L4.2 models on both.

    Parameters
    ----------
    job : tuple
        ``(level, dgp_seed, n_policies, seed, overrides)``; ``seed`` ``None``
        means ``seed = dgp_seed``.

    Returns
    -------
    dict
        One output line with the fields of `score_size` for the target
        `LEVEL4_TARGET` (``n_train`` counts the training records, copies
        included; ``n_train_claims`` and ``n_test_claims`` are the clean
        claims), without ceilings; per model key of ``score_table.L42_MODELS``
        the observed Score under the key and the twin's under the key with
        `CLEAN_SUFFIX`, each with ``_s``, ``_warnings``, ``_warning_texts``
        and ``_error`` as in `score_size` (``score_table.fit_and_score``
        records every exception, not only `FIT_FAILURES`). Also
        ``twin_make_task_s``.
    """
    level, dgp_seed, n_policies, seed, overrides = job
    sample_seed = dgp_seed if seed is None else seed
    start = time.perf_counter()
    task = make_task(
        level, n_policies=n_policies, dgp_seed=dgp_seed, seed=sample_seed, overrides=overrides
    )
    train, test = task.split(SPLIT_KIND, test_size=TEST_SIZE)
    row: dict[str, Any] = {
        "level": level,
        "dgp_seed": dgp_seed,
        "n_policies": n_policies,
        "seed": sample_seed,
        "sampling": sampling_key(seed),
        "overrides": overrides_key(overrides),
        "target": LEVEL4_TARGET,
        "n_train": len(train),
        "n_test": len(test),
        "n_train_claims": int(train.claim_count.sum()),
        "n_test_claims": int(test.claim_count.sum()),
        "make_task_s": round(time.perf_counter() - start, 3),
        "models": list(target_models(level, LEVEL4_TARGET)),
    }
    entries = {
        key: score_table.fit_and_score(key, task, train, test) for key in score_table.L42_MODELS
    }
    del task, train, test
    gc.collect()
    start = time.perf_counter()
    twin = make_task(
        level,
        n_policies=n_policies,
        dgp_seed=dgp_seed,
        seed=sample_seed,
        overrides={**(overrides or {}), **score_table.TWIN_OVERRIDES},
    )
    row["twin_make_task_s"] = round(time.perf_counter() - start, 3)
    twin_train, twin_test = twin.split(SPLIT_KIND, test_size=TEST_SIZE)
    for key in score_table.L42_MODELS:
        clean = score_table.fit_and_score(key, twin, twin_train, twin_test)
        for name, entry in ((key, entries[key]), (f"{key}{CLEAN_SUFFIX}", clean)):
            row[name] = entry["score"]
            row[f"{name}_s"] = entry["seconds"]
            row[f"{name}_warnings"] = entry["n_warnings"]
            if entry["warnings"]:
                row[f"{name}_warning_texts"] = entry["warnings"]
            if "error" in entry:
                row[f"{name}_error"] = entry["error"]
    del twin, twin_train, twin_test
    gc.collect()
    return row


def row_target(row: dict[str, Any]) -> str:
    """Return the target of an output line; lines written before ``--target`` have the frequency.

    Parameters
    ----------
    row : dict
        An output line of ``run``.

    Returns
    -------
    str
        A name from `TARGETS`.
    """
    return str(row.get("target", "frequency"))


def resume_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Return what identifies a job of an output file: equal keys are the same computation.

    Parameters
    ----------
    row : dict
        An output line of ``run``.

    Returns
    -------
    tuple
        ``(level, dgp_seed, n_policies, sampling, overrides, target)``.
    """
    return (
        row["level"],
        row["dgp_seed"],
        row["n_policies"],
        row["sampling"],
        row["overrides"],
        row_target(row),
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
        One dict per (level, world, size).
    """
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def run(
    path: str,
    levels: Iterable[int],
    dgp_seeds: Iterable[int],
    sizes: Iterable[int],
    overrides: dict[str, Any] | None,
    workers: int,
    *,
    seed: int | None = None,
    target: str | None = None,
) -> int:
    """Score every missing (level, world, size) and append it to `path`.

    Parameters
    ----------
    path : str
        Output file (JSON lines), created if missing.
    levels : iterable of int
        Levels to run.
    dgp_seeds : iterable of int
        Worlds to run at each level.
    sizes : iterable of int
        Numbers of policies (training and test part together).
    overrides : dict or None
        Knob overrides applied at every level.
    workers : int
        Number of worker processes; 1 runs in this process.
    seed : int, optional
        Sample seed of every world; by default ``seed = dgp_seed``.
    target : str, optional
        Target whose models are fitted and scored at levels 0-3
        (`TARGET_MODELS`); by default the frequency. Level 4 always fits the
        models of `LEVEL4_TARGET`, so a run with level 4 takes no target.

    Returns
    -------
    int
        Number of jobs scored by this call.

    Raises
    ------
    ValueError
        If `target` is not in `TARGETS` or is given with level 4, a world or
        `seed` is a reserved world of v1.0 (`check_reserved`), `seed` is the
        sample seed of an acceptance world and another world is run with it
        (`check_sample_seed`), or the run is not the protocol on the worlds
        3000-3019 (`check_protocol_v04`), before anything is computed.
    """
    if target is not None and target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
    levels = list(levels)
    if target is not None and any(level >= 4 for level in levels):
        raise ValueError(
            "level 4 fits the six models of L4.2 of all three targets (spec §13.12); run "
            "--target without level 4"
        )
    seeds = list(dgp_seeds)
    sizes = list(sizes)
    check_reserved(seed, seeds)
    check_sample_seed(seed, seeds)
    check_protocol_v04(levels, seeds, sizes, seed=seed, overrides=overrides, target=target)
    key = overrides_key(overrides)
    sampling = sampling_key(seed)
    done = {resume_key(row) for row in read_rows(path)}
    jobs = [
        (level, dgp_seed, n_policies, seed, overrides, chosen)
        for level in levels
        for chosen in [LEVEL4_TARGET if level >= 4 else target or "frequency"]
        for dgp_seed in seeds
        for n_policies in sizes
        if (level, dgp_seed, n_policies, sampling, key, chosen) not in done
    ]
    if overrides and set(seeds) & set(ACCEPTANCE_WORLDS):
        print(
            "warning: overrides on the acceptance worlds 1000-1019; never tune on them (D-023)",
            file=sys.stderr,
        )
    if overrides and set(seeds) & set(ACCEPTANCE_WORLDS_V03):
        print(
            "warning: overrides on the v0.3 acceptance worlds 2000-2019; never tune on them "
            "(D-090)",
            file=sys.stderr,
        )
    with open(path, "a", encoding="utf-8") as handle:
        if workers == 1:
            results: Iterable[dict[str, Any]] = map(score_size, jobs)
            for row in results:
                handle.write(json.dumps(row) + "\n")
                handle.flush()
        else:
            context = multiprocessing.get_context("spawn")
            with context.Pool(workers) as pool:
                for row in pool.imap_unordered(score_size, jobs):
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
    return len(jobs)


# --- summary ---------------------------------------------------------------------------


def summarize_group(
    level: int,
    sampling: str,
    overrides: str,
    rows: list[dict[str, Any]],
    target: str = "frequency",
) -> str:
    """Format the learning curves of one level, sample seeds, overrides and target as Markdown.

    Parameters
    ----------
    level : int
        Level of the rows.
    sampling : str
        How the sample seeds were chosen (see `sampling_key`).
    overrides : str
        Canonical JSON text of the overrides of the rows.
    rows : list of dict
        Output lines of ``run``.
    target : str, default "frequency"
        Target of the rows.

    Returns
    -------
    str
        A heading and a table with one row per size: the number of worlds, the
        median Score of each model, for the frequency the median ceilings
        (otherwise the median number of training claims), and the median
        seconds per job; then the fits that raised warnings, if
        any. For the frequency, the text is that of the script before
        ``--target``.
    """
    models = row_models(rows[0])
    frequency = target == "frequency"
    by_size: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_size[row["n_policies"]].append(row)
    worlds = sorted({row["dgp_seed"] for row in rows})
    if frequency:
        heading = f"### Level {level}, {sampling}, overrides {overrides}"
        scored = "Scores and ceilings"
        extra = ["linear ceiling", "additive ceiling"]
    else:
        heading = f"### Level {level}, {sampling}, overrides {overrides}, target {target}"
        scored = "Scores"
        extra = ["training claims"]
    lines = [
        heading,
        "",
        f"Median over the worlds (dgp_seed {', '.join(map(str, worlds))}); {scored} "
        f"on the test part ({TEST_SIZE:.0%} of the policies).",
        "",
        "| n_policies | worlds | " + " | ".join([*models, *extra]) + " | seconds |",
        "| ---: | ---: | " + " | ".join("---:" for _ in [*models, *extra]) + " | ---: |",
    ]
    notes: list[str] = []
    for n_policies in sorted(by_size):
        group = by_size[n_policies]
        cells = [f"{n_policies:,}", str(len(group))]
        cells += [_median_cell(row[name] for row in group) for name in models]
        if frequency:
            cells += [
                f"{statistics.median(row['linear_ceiling'] for row in group):.4f}",
                f"{statistics.median(row['additive_ceiling'] for row in group):.4f}",
            ]
        else:
            cells.append(f"{statistics.median(row['n_train_claims'] for row in group):,.0f}")
        seconds = [
            row["make_task_s"]
            + row.get("twin_make_task_s", 0.0)
            + row.get("ceilings_s", 0.0)
            + sum(row[f"{name}_s"] for name in models)
            for row in group
        ]
        cells.append(f"{statistics.median(seconds):.1f}")
        lines.append("| " + " | ".join(cells) + " |")
        for name in models:
            warned = sum(row[f"{name}_warnings"] > 0 for row in group)
            if warned:
                # Lines written before v0.3 have no texts: their note is unchanged.
                d045 = sum(warning_kinds(row, name)[0] for row in group)
                texts = any(f"{name}_warning_texts" in row for row in group)
                notes.append(
                    f"- {name} at {n_policies:,} policies: warnings in {warned} of "
                    f"{len(group)} worlds" + (f" (D-045 in {d045})" if texts else "")
                )
            refused = [row for row in group if f"{name}_error" in row]
            if refused:
                notes.append(
                    f"- {name} at {n_policies:,} policies: refused (Score NaN) in "
                    f"{len(refused)} of {len(group)} worlds; first: {refused[0][f'{name}_error']}"
                )
    if frequency and "PoissonGLMM" in models:
        lines += ["", *glmm_lines(by_size, models)]
    if target == LEVEL4_TARGET:
        lines += ["", *defect_lines(by_size)]
    if notes:
        lines += ["", *notes]
    return "\n".join(lines)


def _median_cell(values: Iterable[float]) -> str:
    """Return the median of the values that are not NaN (refused fits), or ``n/a``.

    Four decimals, as before v0.3; a median of absolute value 1e6 or more (a GLM
    with one free coefficient per hc label on a few hundred claims) in ``g``
    format, three significant digits.
    """
    finite = [value for value in values if not math.isnan(value)]
    if not finite:
        return "n/a"
    median = statistics.median(finite)
    return f"{median:.4f}" if abs(median) < 1e6 else f"{median:.3g}"


def warning_kinds(row: dict[str, Any], name: str) -> tuple[bool, bool]:
    """Return whether the fit of `name` in `row` raised a D-045 warning and another warning.

    Parameters
    ----------
    row : dict
        An output line of ``run``.
    name : str
        A model of the line.

    Returns
    -------
    tuple of bool
        ``(d045, other)``: a ``RuntimeWarning`` matching `D045_WARNING` among
        ``<name>_warning_texts``, and any other warning (for example a
        `PoissonGLMM` that did not converge). A line written before v0.3 has
        the count but not the texts; its warnings count as other.
    """
    if not row[f"{name}_warnings"]:
        return False, False
    texts = row.get(f"{name}_warning_texts")
    if not texts:
        return False, True
    d045 = [
        text.startswith("RuntimeWarning: ") and D045_WARNING.search(text) is not None
        for text in texts
    ]
    return any(d045), not all(d045)


def comparison_cell(group: list[dict[str, Any]], better: str, other: str) -> str:
    """Return in how many worlds of `group` model `better` scores higher than `other`.

    Parameters
    ----------
    group : list of dict
        Output lines of one size.
    better, other : str
        Model names.

    Returns
    -------
    str
        ``"k of m"`` over the worlds where neither fit was refused or warned;
        then, if any, ``"; D-045 k' of m'"`` over the worlds where both fits
        succeeded and the only warnings were the D-045 warnings (columns
        without training claims, an estimate that may not exist), ``"; other
        warnings k'' of m''"`` over those where one of them raised another
        warning (a `PoissonGLMM` that did not converge, `warning_kinds`), and
        ``"; refused r"`` for the worlds where one of them was refused (no
        comparison). Spec §12.12 counts the D-045 fits separately.
    """
    counts = {"clean": [0, 0], "d045": [0, 0], "other": [0, 0]}
    refused = 0
    for row in group:
        if math.isnan(row[better]) or math.isnan(row[other]):
            refused += 1
            continue
        wins = row[better] > row[other]
        kinds = [warning_kinds(row, name) for name in (better, other)]
        if any(other_warning for _, other_warning in kinds):
            bucket = "other"
        elif any(d045 for d045, _ in kinds):
            bucket = "d045"
        else:
            bucket = "clean"
        counts[bucket][0] += wins
        counts[bucket][1] += 1
    text = "{} of {}".format(*counts["clean"])
    if counts["d045"][1]:
        text += "; D-045 {} of {}".format(*counts["d045"])
    if counts["other"][1]:
        text += "; other warnings {} of {}".format(*counts["other"])
    if refused:
        text += f"; refused {refused}"
    return text


def defect_lines(by_size: dict[int, list[dict[str, Any]]]) -> list[str]:
    """Return the table of the worlds in which each L4.2 model scores lower on observed data.

    Parameters
    ----------
    by_size : dict
        Level-4 output lines of one sampling and overrides, by number of policies.

    Returns
    -------
    list of str
        A sentence and a Markdown table with one row per size and one column
        per model of ``score_table.L42_MODELS``: ``"k of m"``, the worlds with
        Score(observed) < Score(clean) among the m worlds where both fits
        succeeded, then ``"; refused r"`` for the worlds where one of them was
        refused (spec §13.12, Reported results).
    """
    keys = score_table.L42_MODELS
    lines = [
        "Worlds in which the observed Score is lower than the clean one (fitted on the twin, "
        "every defect knob at 0): k of m over the worlds where both fits succeeded; refused "
        "fits are not compared.",
        "",
        "| n_policies | worlds | " + " | ".join(keys) + " |",
        "| ---: | ---: | " + " | ".join("---:" for _ in keys) + " |",
    ]
    for n_policies in sorted(by_size):
        group = by_size[n_policies]
        cells = [f"{n_policies:,}", str(len(group))]
        for key in keys:
            pairs = [(row[key], row[f"{key}{CLEAN_SUFFIX}"]) for row in group]
            compared = [(o, c) for o, c in pairs if not (math.isnan(o) or math.isnan(c))]
            text = f"{sum(o < c for o, c in compared)} of {len(compared)}"
            if len(compared) < len(pairs):
                text += f"; refused {len(pairs) - len(compared)}"
            cells.append(text)
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def glmm_lines(by_size: dict[int, list[dict[str, Any]]], models: Sequence[str]) -> list[str]:
    """Return the table of the worlds in which `PoissonGLMM` beats each GLM, by size.

    Parameters
    ----------
    by_size : dict
        Output lines of one level, sample seeds and overrides, by number of policies.
    models : sequence of str
        The models of the lines; the rivals of `GLMM_RIVALS` among them are compared.

    Returns
    -------
    list of str
        A sentence and a Markdown table with one row per size (`comparison_cell`).
    """
    rivals = [name for name in GLMM_RIVALS if name in models]
    lines = [
        "Worlds in which PoissonGLMM (spatial) has a higher Score than each model: "
        "k of m over the worlds where neither fit warned, then (D-045) over those where the "
        "only warnings were D-045 warnings (columns without training claims, an estimate "
        "that may not exist), then (other warnings) over those where one fit raised another "
        "warning (for example no convergence); worlds with a refused fit are not compared.",
        "",
        "| n_policies | worlds | " + " | ".join(f"> {name}" for name in rivals) + " |",
        "| ---: | ---: | " + " | ".join("---:" for _ in rivals) + " |",
    ]
    for n_policies in sorted(by_size):
        group = by_size[n_policies]
        cells = [f"{n_policies:,}", str(len(group))]
        cells += [comparison_cell(group, "PoissonGLMM", name) for name in rivals]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def summary(path: str) -> str:
    """Summarize an output file of ``run`` by level, sample seeds, overrides and target.

    Parameters
    ----------
    path : str
        Output file of ``run``.

    Returns
    -------
    str
        Markdown, one section per (level, sample seeds, overrides, target),
        the targets in the order of `TARGETS`.
    """
    groups: dict[tuple[int, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in read_rows(path):
        target = TARGET_ORDER.index(row_target(row))
        groups[row["level"], row["sampling"], row["overrides"], target].append(row)
    return "\n\n".join(
        summarize_group(*key[:3], groups[key], TARGET_ORDER[key[3]]) for key in sorted(groups)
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
        The parsed options.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="score sizes and append them to a file")
    run_parser.add_argument("path", help="output file, JSON lines")
    run_parser.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2])
    run_parser.add_argument("--first", type=int, default=0, help="first dgp_seed")
    run_parser.add_argument("--last", type=int, default=4, help="last dgp_seed, inclusive")
    run_parser.add_argument(
        "--n-policies",
        type=int,
        nargs="+",
        default=list(N_POLICIES),
        help="numbers of policies (training and test part together)",
    )
    run_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="sample seed of every world (default: seed = dgp_seed)",
    )
    run_parser.add_argument(
        "--overrides",
        type=json.loads,
        default=None,
        help="knob overrides as JSON, e.g. '{\"signal_strength\": 0.45}'",
    )
    run_parser.add_argument(
        "--override",
        type=score_table.parse_override,
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="one knob override, repeatable; VALUE as JSON, else a string "
        "(e.g. severity_family=lognormal); merged with --overrides",
    )
    run_parser.add_argument(
        "--target",
        choices=TARGETS,
        default=None,
        help="target whose models are fitted and scored at levels 0-3 (default: frequency); "
        "level 4 always fits the six L4.2 models of all three targets",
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
        if min(args.n_policies) < 1:
            parser.error("--n-policies must be positive")
        if args.seed is not None and args.seed < 0:
            parser.error("--seed must not be negative")
        if args.overrides is not None and not isinstance(args.overrides, dict):
            parser.error("--overrides must be a JSON object")
        if args.override:
            try:
                args.overrides = score_table.merge_overrides(args.overrides, args.override)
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
        Exit status: 0, or 2 if the run is refused (`check_sample_seed`,
        `check_protocol_v04`, a target with level 4).
    """
    args = parse_args(argv)
    if args.command == "run":
        start = time.perf_counter()
        try:
            if args.override:
                score_table.check_override_worlds(range(args.first, args.last + 1))
            count = run(
                args.path,
                args.levels,
                range(args.first, args.last + 1),
                sorted(set(args.n_policies)),
                args.overrides or None,
                args.workers,
                seed=args.seed,
                target=args.target,
            )
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(f"scored {count} jobs into {args.path} in {time.perf_counter() - start:.1f} s")
    else:
        print(summary(args.path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
