"""Class ceilings and Scores of the baselines by level and world: the table of every stage report.

``run`` applies the data protocol of the v0.1 acceptance test (docs/spec.md
§9) to a range of worlds: ``make_task(level, n_policies=200_000,
dgp_seed=..., seed=...)`` with ``seed = dgp_seed`` (``--seed`` fixes one
sample seed for every world instead; ``--seed 0`` is the sampling of the
tuning runs, those of D-028 and those of the revision, D-053), then
``split("random", test_size=0.2)``. On the test part it computes the class
ceilings (``Task.ceilings``: the largest Score of a linear and of an additive
model of the frequency, from the truth) and the Scores of the baselines of
each target of ``--targets``, fitted on the training part:

* ``frequency`` (the default): `Null`, `PoissonGLM`, `PoissonGAM` and
  `LightGBMPoisson`, scored by ``Task.evaluate``; at level 3 (spec §12.12)
  also `PoissonGLMM` and two diagnostic rows, ``PoissonGLM-nohc`` (the flat
  `PoissonGLM` fitted and scored without the columns ``vehicle_model`` and
  ``postcode``, dropped from ``X`` of both parts) and ``PoissonGLMM-iid``
  (``PoissonGLMM(spatial=False)``);
* ``severity``: ``Null(target="severity")`` and `GammaGLM`, scored by
  ``Task.evaluate_severity`` (spec §10.7);
* ``pure_premium``: ``Null(target="pure_premium")``, `LightGBMTweedie` and the
  products ``PoissonGLM x GammaGLM`` and ``LightGBMPoisson x GammaGLM`` of a
  frequency and a severity prediction, scored by
  ``Task.evaluate_pure_premium`` at its default power 1.5.

Each model is fitted once per world: a product reuses the predictions of its
two factors when their targets are run too, and fits them otherwise.
``--ceilings-only`` fits no model, which is what tuning the presets against
the ceiling criteria needs (0.2-0.6 s per world instead of 5-25 s). Whenever
the truth is log-linear and `PoissonGLM` is fitted, the Wald p-value of its
coefficient recovery is recorded as well, and so is that of the severity
recovery of `GammaGLM` (``coefficient_recovery(task, model,
target="severity")``) when the severity is a target and the claim amounts
have finite variance. Each line also records the five shares of
``Var_R(log λ)`` of the world (the card's ``world["reference"]["shares"]``,
spec §12.6), with ``--ceilings-only`` too (the share step of the level-3
tuning rule, spec §12.7), and, when ``X`` has hc columns, the numbers of
vehicle models and postcodes with policies and with claims (task and training
part). A frequency fit refused with a `ValueError` (or
``numpy.linalg.LinAlgError``), or failed with a `RuntimeError`, is recorded as
a NaN Score with its message; the
warnings of a frequency fit (the D-045 `RuntimeWarning` of the flat GLM about
columns without training claims, a `PoissonGLMM` that did not converge) are
recorded per model. Each world becomes one JSON line of the output file.
The run is resumable: a world already in the file with the same level, sample
seeds, overrides, models, targets and resolved knobs is skipped (lines written
before ``--targets`` existed are frequency lines; lines written before v0.3
hold no knobs and are matched without them, so after a change of a preset
start a new file). ``--seed`` with the sample seed of an acceptance world
(1000-1019, 2000-2019) is refused unless it is the one world run (D-058). Worlds run in parallel in
``--workers`` processes (spawn context), each limited to one BLAS/OpenMP
thread.

``summary`` reads such a file and prints, for each level, sample seeds,
overrides, set of models and targets, the median, minimum and maximum of the
ceilings and of the Score of each model, how many worlds meet each ceiling
criterion of the level (spec §9) and, at level 0, the GLM criteria; then the
ranking of the fitted competitors: in how many worlds each has the highest
Score, and the gap between the two best medians. For the severity and the
pure premium it adds one table per target with the same statistics, the
severity Wald criterion at level 0 (spec §10.10) and the ranking. At level 3
(and wherever overrides add hc components) the table gains the five shares and
their hc sum, and the criteria lines are L3.1 and L3.2 (in how many worlds
`PoissonGLMM` has a higher Score than the flat `PoissonGLM` and than
``PoissonGLM-nohc``, with the median, smallest and sd of the gap), L3.3 (the
hc share sum against 0.08) with the share conditions of the tuning rule, and
the spatial against the independent postcode prior. Refused and warned fits
are listed per model. Rankings are results, not acceptance criteria; the
criteria lines are for reading, ``tests/test_acceptance.py`` is the check.

Presets are tuned on ``dgp_seed`` 0-99 only; ``dgp_seed`` 1000-1019 (v0.1 and
v0.2, D-023) and 2000-2019 (v0.3, D-090) are the pre-registered acceptance
worlds and must not be used to choose knobs.

Usage::

    python benchmarks/score_table.py run scores.jsonl --levels 0 1 2 --first 0 --last 99 \
        --workers 4
    python benchmarks/score_table.py run tuning.jsonl --levels 1 --first 0 --last 99 \
        --ceilings-only --overrides '{"signal_strength": 0.5}'
    python benchmarks/score_table.py run v02.jsonl --levels 0 1 2 --first 1000 --last 1019 \
        --targets frequency severity pure_premium --workers 4
    python benchmarks/score_table.py run tuning3.jsonl --levels 3 --first 0 --last 99 --seed 0 \
        --ceilings-only                 # the share step of the level-3 tuning rule (spec §12.7)
    python benchmarks/score_table.py run models3.jsonl --levels 3 --first 0 --last 19 --seed 0 \
        --workers 2                     # its step 2: the L3.2 gap on tuning worlds 0-19
    python benchmarks/score_table.py summary scores.jsonl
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

import insbench.baselines  # noqa: E402
from insbench import make_task  # noqa: E402
from insbench.config import resolve_knobs  # noqa: E402
from insbench.task import Dataset  # noqa: E402

N_POLICIES = 200_000
"""Policies per world (spec §9, Data)."""
SPLIT_KIND = "random"
"""Kind of split (spec §9, Data)."""
TEST_SIZE = 0.2
"""Share of policies in the test part (spec §9, Data)."""
ACCEPTANCE_WORLDS = range(1000, 1020)
"""Pre-registered acceptance worlds of v0.1 and v0.2 (spec §9, D-023)."""
ACCEPTANCE_WORLDS_V03 = range(2000, 2020)
"""Pre-registered acceptance worlds of the v0.3 criteria (spec §12.12, D-090)."""
MODELS = ("Null", "PoissonGLM", "PoissonGAM", "LightGBMPoisson")
"""Frequency models fitted at levels 0-2 unless ``--ceilings-only``, by class name."""
NOHC = "PoissonGLM-nohc"
"""`PoissonGLM` fitted and scored without the columns ``vehicle_model`` and ``postcode``."""
IID = "PoissonGLMM-iid"
"""``PoissonGLMM(spatial=False)``: independent postcode effects (spec §12.10)."""
LEVEL3_MODELS = (*MODELS, "PoissonGLMM", NOHC, IID)
"""Frequency models fitted at level 3 (spec §12.12, Reported results)."""
VARIANTS: dict[str, tuple[str, dict[str, Any], bool]] = {
    NOHC: ("PoissonGLM", {}, True),
    IID: ("PoissonGLMM", {"spatial": False}, False),
}
"""Row names that are not class names: ``(class name, keyword arguments, drop the hc columns)``."""
HC_COLUMNS = ("vehicle_model", "postcode")
"""The high-cardinality columns of ``X`` (spec §12.3), dropped for `NOHC`."""
COMPETITORS = ("PoissonGLM", "PoissonGAM", "LightGBMPoisson", "PoissonGLMM")
"""Frequency models whose ranking the summary reports (a result, not a criterion).

`PoissonGLMM` is fitted at level 3 only, so the ranking at levels 0-2 is that of v0.2;
the diagnostic rows `NOHC` and `IID` are not competitors.
"""
TARGETS = ("frequency", "severity", "pure_premium")
"""Targets of ``--targets``, in the order they are run and reported."""
DEFAULT_TARGETS = ("frequency",)
"""Targets without ``--targets``: the frequency, as before v0.2."""
PRODUCT = " x "
"""Separator in the name of a product of a frequency and a severity model."""
TARGET_MODELS = {
    "severity": ("Null", "GammaGLM"),
    "pure_premium": (
        "Null",
        "LightGBMTweedie",
        f"PoissonGLM{PRODUCT}GammaGLM",
        f"LightGBMPoisson{PRODUCT}GammaGLM",
    ),
}
"""Models of the severity and the pure premium, by class name or product of two class names."""
TARGET_COMPETITORS = {
    "severity": ("GammaGLM",),
    "pure_premium": TARGET_MODELS["pure_premium"][1:],
}
"""Models of the severity and the pure premium whose ranking the summary reports."""
TARGET_TITLES = {
    "severity": "Severity (gamma deviance, weight e λ)",
    "pure_premium": "Pure premium (Tweedie deviance of power 1.5, weight e)",
}
"""Headings of the per-target tables of the summary."""
MIN_LINEAR_CEILING = 1.0 - 1e-6
"""Level-0 criterion: linear ceiling in each world (spec §9)."""
MIN_GLM_SCORE = 0.95
"""Level-0 criterion: PoissonGLM Score in each world (spec §9)."""
MIN_WALD_P = 0.001
"""Level-0 criterion: Wald p-value of the coefficient recovery in each world (spec §9)."""
MIN_SEVERITY_WALD_P = 0.001
"""Level-0 criterion: Wald p-value of the severity recovery in each world (spec §10.10)."""
MIN_ADDITIVE_CEILING = 0.98
"""Level-1 criterion: additive ceiling in each world (spec §9)."""
MIN_STRUCTURE_MARGIN = 0.08
"""Level 1: additive minus linear ceiling; level 2: 1 minus additive ceiling (spec §9)."""
L3_MIN_WINS = 18
"""L3.1 and L3.2: worlds out of `L3_WORLDS` in which `PoissonGLMM` must score higher (§12.12)."""
L3_WORLDS = 20
"""Number of acceptance worlds of the level-3 criteria (spec §12.12)."""
MIN_HC_SHARE = 0.08
"""L3.3: ``shares["vehicle_model"] + shares["postcode"]`` in every world (spec §12.12)."""
TUNING_MIN_HC_SHARE = 0.12
"""Level-3 tuning rule (a): smallest share sum over the tuning worlds (spec §12.7, step 1)."""
TUNING_MIN_MEDIAN_SHARE = 0.05
"""Level-3 tuning rule (b): median of each of the two hc shares (spec §12.7, step 1)."""
TUNING_MIN_L32_GAP = 0.01
"""Level-3 tuning rule: smallest L3.2 gap over tuning worlds 0-19 (spec §12.7, step 2; prov.)."""
MAX_WARNING_CHARS = 300
"""Characters kept of a warning text in an output line (a D-045 warning lists every column)."""
FIT_FAILURES = (ValueError, RuntimeError)
"""Exceptions of a fit or prediction recorded as a NaN Score with the message, not raised.

`ValueError` is a refusal (spec §12.10: e.g. ``n_fit <= k`` at small n;
``numpy.linalg.LinAlgError`` is one); `RuntimeError` a failed fit (`PoissonGLMM`
raises it when its penalised Hessian is not positive definite, seen at a few hundred
policies). The message keeps the exception type, so the two stay apart.
"""


# --- run -------------------------------------------------------------------------------


def overrides_key(overrides: dict[str, Any] | None) -> str:
    """Return a canonical JSON text of `overrides`, used to group and resume worlds.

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
    """Describe how the sample seed of a world is chosen, used to group and resume worlds.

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


def canonical_targets(targets: Iterable[str]) -> tuple[str, ...]:
    """Return `targets` without repetitions, in the order of `TARGETS`.

    Parameters
    ----------
    targets : iterable of str
        Names from `TARGETS`.

    Returns
    -------
    tuple of str
        The targets in canonical order.

    Raises
    ------
    ValueError
        If a name is not in `TARGETS` or `targets` is empty.
    """
    chosen = set(targets)
    unknown = sorted(chosen - set(TARGETS))
    if unknown:
        raise ValueError(f"targets must be among {TARGETS}, got {unknown}")
    if not chosen:
        raise ValueError("targets must name at least one target")
    return tuple(target for target in TARGETS if target in chosen)


def score_key(target: str, name: str) -> str:
    """Return the key of the Score of model `name` for `target` in an output line.

    Parameters
    ----------
    target : str
        A name from `TARGETS`.
    name : str
        A model name: a class name, or two joined by `PRODUCT`.

    Returns
    -------
    str
        The class name for the frequency (as before v0.2), ``"<target>/<name>"``
        otherwise; its seconds are under the same key with ``_s`` appended.
    """
    return name if target == "frequency" else f"{target}/{name}"


def level_models(level: int) -> tuple[str, ...]:
    """Return the frequency models fitted by default at `level`.

    Parameters
    ----------
    level : int
        Difficulty level.

    Returns
    -------
    tuple of str
        `MODELS` at levels 0-2; `LEVEL3_MODELS` from level 3 on.
    """
    return LEVEL3_MODELS if level >= 3 else MODELS


def make_model(name: str) -> tuple[Any, bool]:
    """Return an unfitted frequency model for row name `name` and whether it drops the hc columns.

    Parameters
    ----------
    name : str
        A class name of `insbench.baselines` or a key of `VARIANTS`.

    Returns
    -------
    tuple
        ``(model, drop_hc)``.
    """
    cls_name, kwargs, drop_hc = VARIANTS.get(name, (name, {}, False))
    return getattr(insbench.baselines, cls_name)(**kwargs), drop_hc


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


def fit_frequency(name: str, train: Any, test: Any) -> tuple[Any, Any, list[str], str | None]:
    """Fit frequency model `name` on `train` and predict `test`, recording warnings and refusals.

    Parameters
    ----------
    name : str
        A row name (see `make_model`).
    train, test : insbench.task.Dataset
        The parts of the split.

    Returns
    -------
    tuple
        ``(model, prediction, warnings, error)``: the fitted model and the
        test prediction, or ``None`` for both when the fit or the prediction
        raised one of `FIT_FAILURES`; the warnings raised, as
        ``"<category>: <message>"`` texts in order; the refusal as
        ``"<exception type>: <message>"`` or ``None``.
    """
    model, drop_hc = make_model(name)
    fit_train, fit_test = (without_hc(train), without_hc(test)) if drop_hc else (train, test)
    error: str | None = None
    prediction = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model.fit(fit_train)
            prediction = model.predict(fit_test)
        except FIT_FAILURES as exc:
            error = f"{type(exc).__name__}: {exc}"
            model = None
    messages = [f"{item.category.__name__}: {item.message}" for item in caught]
    return model, prediction, messages, error


def warning_texts(messages: Sequence[str]) -> list[str]:
    """Return the distinct texts of `messages` in order, each cut to `MAX_WARNING_CHARS`.

    Parameters
    ----------
    messages : sequence of str
        Warning texts (`fit_frequency`).

    Returns
    -------
    list of str
        What an output line keeps of them.
    """
    texts = [
        text if len(text) <= MAX_WARNING_CHARS else text[:MAX_WARNING_CHARS] + "..."
        for text in messages
    ]
    return list(dict.fromkeys(texts))


def hc_statistics(train: Any, card: Any) -> dict[str, Any]:
    """Return the high-cardinality statistics of a task with hc columns.

    Parameters
    ----------
    train : insbench.task.Dataset
        The training part of the task.
    card : insbench.card.Card
        The card of the task.

    Returns
    -------
    dict
        The four counts of the card's ``calibration["achieved"]`` (labels
        with at least one policy, or one claim, in the whole task; ``None``
        without the column), then ``train_<column>s_with_claims``: the labels
        with at least one training claim (``None`` without the column). A
        label without training claims is what makes the flat GLM warn
        (D-045).
    """
    achieved = card.calibration["achieved"]
    stats: dict[str, Any] = {
        key: achieved.get(key)
        for key in (
            "vehicle_models_with_policies",
            "vehicle_models_with_claims",
            "postcodes_with_policies",
            "postcodes_with_claims",
        )
    }
    for column, key in (("vehicle_model", "vehicle_models"), ("postcode", "postcodes")):
        if column in train.X.columns:
            with_claims = train.X[column].to_numpy()[train.claim_count > 0]
            stats[f"train_{key}_with_claims"] = len(set(with_claims.tolist()))
        else:
            stats[f"train_{key}_with_claims"] = None
    return stats


def _log_linear(task: Any) -> bool:
    """Whether the truth of `task` is log-linear (linear weight 1), as recovery needs."""
    return bool(task.knobs["weights"][0] == 1.0)


def _finite_variance(task: Any) -> bool:
    """Whether the claim amounts of `task` have finite variance (no tail of index <= 2)."""
    return not (task.knobs["tail_prob"] > 0.0 and task.knobs["tail_alpha"] <= 2.0)


def score_world(
    job: tuple[int, int, int | None, dict[str, Any] | None, tuple[str, ...], tuple[str, ...]],
) -> dict[str, Any]:
    """Run the acceptance data protocol in one world: ceilings and Scores of the baselines.

    Parameters
    ----------
    job : tuple
        ``(level, dgp_seed, seed, overrides, models, targets)``; ``seed``
        ``None`` means ``seed = dgp_seed``; ``models`` are the frequency
        models, empty for the ceilings only or when the frequency is not a
        target; ``targets`` are in canonical order (`canonical_targets`).

    Returns
    -------
    dict
        One output line: ``level``, ``dgp_seed``, ``seed`` (the sample seed
        used), ``sampling`` (see `sampling_key`), ``overrides`` (canonical JSON
        text), ``models`` (the frequency models fitted), ``targets``,
        ``make_task_s``, the ceilings of the test part (``linear_ceiling``,
        ``additive_ceiling``) with ``best_constant_excess`` and
        ``ceilings_s``, the Score of each frequency model under its class name
        and the seconds its fit, prediction and evaluation took
        (``<name>_s``), the observed frequency ``sum(N) / sum(e)`` of the whole
        task, the number of test claims and, for a log-linear truth with
        `PoissonGLM` fitted, ``wald_p`` and ``wald_df``. For the severity and
        the pure premium: ``<target>_models``, the Score of each model under
        `score_key` with its seconds (for a product, the seconds of both
        factors plus the evaluation), the observed severity
        ``sum(amount) / sum(N)`` of the whole task and, for a log-linear truth
        with amounts of finite variance, ``severity/wald_p`` and
        ``severity/wald_df``. ``total_s`` is the wall time of the world.

        Since v0.3 also ``knobs``, every resolved knob of the task (part of
        the resume key, so a line computed before a preset changed is not
        reused), ``shares``, the five shares of ``Var_R(log λ)`` of the
        world (the card's ``world["reference"]["shares"]``, spec §12.6), and,
        when ``X`` has a column of `HC_COLUMNS`, ``hc`` (`hc_statistics`).
        Frequency models are named as in `make_model`. A refused or failed
        fit (`FIT_FAILURES` from fit or predict), or one whose Score is not
        finite, has the Score NaN and ``<name>_error``; a fit that warned
        has ``<name>_warnings`` (the number of warnings) and
        ``<name>_warning_texts`` (`warning_texts`);
        a `PoissonGLMM` has ``<name>_converged`` and
        ``<name>_variance_components``.
    """
    level, dgp_seed, seed, overrides, models, targets = job
    sample_seed = dgp_seed if seed is None else seed
    world_start = start = time.perf_counter()
    task = make_task(
        level, n_policies=N_POLICIES, dgp_seed=dgp_seed, seed=sample_seed, overrides=overrides
    )
    train, test = task.split(SPLIT_KIND, test_size=TEST_SIZE)
    row: dict[str, Any] = {
        "level": level,
        "dgp_seed": dgp_seed,
        "seed": sample_seed,
        "sampling": sampling_key(seed),
        "overrides": overrides_key(overrides),
        "knobs": resolve_knobs(level, overrides).to_dict(),
        "models": list(models),
        "targets": list(targets),
        "make_task_s": round(time.perf_counter() - start, 3),
    }
    start = time.perf_counter()
    ceilings = task.ceilings(on=test)
    row["linear_ceiling"] = ceilings.linear
    row["additive_ceiling"] = ceilings.additive
    row["best_constant_excess"] = ceilings.best_constant_excess
    row["ceilings_s"] = round(time.perf_counter() - start, 3)
    card = task.card()
    row["shares"] = dict(card.world["reference"]["shares"])
    if any(column in train.X.columns for column in HC_COLUMNS):
        row["hc"] = hc_statistics(train, card)
    del card
    # Test predictions of the factors of the products, with the seconds they took.
    factors: dict[str, tuple[Any, float]] = {}
    needed = {
        factor
        for name in (TARGET_MODELS["pure_premium"] if "pure_premium" in targets else ())
        if PRODUCT in name
        for factor in name.split(PRODUCT)
    }
    for name in models:
        start = time.perf_counter()
        model, prediction, messages, error = fit_frequency(name, train, test)
        if error is None:
            row[name] = task.evaluate(prediction, on=test).score
            if not math.isfinite(row[name]):
                row[f"{name}_error"] = f"non-finite Score {row[name]}"
                row[name] = math.nan
        else:
            row[name] = math.nan
            row[f"{name}_error"] = error
        row[f"{name}_s"] = round(time.perf_counter() - start, 3)
        if messages:
            row[f"{name}_warnings"] = len(messages)
            row[f"{name}_warning_texts"] = warning_texts(messages)
        if name == "PoissonGLM" and model is not None and _log_linear(task):
            try:
                recovery = insbench.baselines.coefficient_recovery(task, model)
            except ValueError as exc:  # e.g. refused with hc columns (spec §12.6)
                row["wald_error"] = f"{type(exc).__name__}: {exc}"
            else:
                row["wald_p"] = recovery.p_value
                row["wald_df"] = recovery.df
        if isinstance(model, insbench.baselines.PoissonGLMM):
            row[f"{name}_converged"] = bool(model.converged)
            row[f"{name}_variance_components"] = {
                key: float(value) for key, value in model.variance_components.items()
            }
        if name in needed:
            factors[name] = (prediction, row[f"{name}_s"])
        del model, prediction
        gc.collect()  # fitted statsmodels objects hold reference cycles
    if "severity" in targets:
        row["severity_models"] = list(TARGET_MODELS["severity"])
        for name in TARGET_MODELS["severity"]:
            start = time.perf_counter()
            cls = getattr(insbench.baselines, name)
            model = cls(target="severity") if name == "Null" else cls()
            model.fit(train)
            prediction = model.predict(test)
            key = score_key("severity", name)
            row[key] = task.evaluate_severity(prediction, on=test).score
            row[f"{key}_s"] = round(time.perf_counter() - start, 3)
            if name == "GammaGLM" and _log_linear(task) and _finite_variance(task):
                recovery = insbench.baselines.coefficient_recovery(task, model, target="severity")
                row["severity/wald_p"] = recovery.p_value
                row["severity/wald_df"] = recovery.df
            if name in needed:
                factors[name] = (prediction, row[f"{key}_s"])
            del model
            gc.collect()
    if "pure_premium" in targets:
        row["pure_premium_models"] = list(TARGET_MODELS["pure_premium"])
        for name in TARGET_MODELS["pure_premium"]:
            key = score_key("pure_premium", name)
            if PRODUCT in name:
                parts = name.split(PRODUCT)
                for part in parts:
                    if part not in factors:  # its target is not run: fit it for the product
                        start = time.perf_counter()
                        model = getattr(insbench.baselines, part)().fit(train)
                        factors[part] = (model.predict(test), time.perf_counter() - start)
                        del model
                        gc.collect()
                start = time.perf_counter()
                if factors[parts[0]][0] is None:  # a refused frequency fit
                    row[key] = math.nan
                else:
                    prediction = factors[parts[0]][0] * factors[parts[1]][0]
                    row[key] = task.evaluate_pure_premium(prediction, on=test).score
                seconds = time.perf_counter() - start + sum(factors[part][1] for part in parts)
                row[f"{key}_s"] = round(seconds, 3)
                continue
            start = time.perf_counter()
            cls = getattr(insbench.baselines, name)
            model = cls(target="pure_premium") if name == "Null" else cls()
            model.fit(train)
            row[key] = task.evaluate_pure_premium(model.predict(test), on=test).score
            row[f"{key}_s"] = round(time.perf_counter() - start, 3)
            del model
            gc.collect()
    data = task.data
    row["observed_frequency"] = float(data.claim_count.sum() / data.exposure.sum())
    row["n_test_claims"] = int(test.claim_count.sum())
    if data.claims is not None and ("severity" in targets or "pure_premium" in targets):
        row["observed_severity"] = float(data.claims["amount"].sum() / data.claim_count.sum())
    row["total_s"] = round(time.perf_counter() - world_start, 3)
    return row


def row_targets(row: dict[str, Any]) -> tuple[str, ...]:
    """Return the targets of an output line; lines written before ``--targets`` have the frequency.

    Parameters
    ----------
    row : dict
        An output line of ``run``.

    Returns
    -------
    tuple of str
        The targets of the line, in canonical order.
    """
    return tuple(row.get("targets", DEFAULT_TARGETS))


def target_models(row: dict[str, Any], target: str) -> tuple[str, ...]:
    """Return the models of an output line for `target`.

    Parameters
    ----------
    row : dict
        An output line of ``run``.
    target : str
        A name from `TARGETS`.

    Returns
    -------
    tuple of str
        ``models`` for the frequency, ``<target>_models`` otherwise; empty if
        the line has no such target.
    """
    if target == "frequency":
        return tuple(row["models"])
    return tuple(row.get(f"{target}_models", ()))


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
        If `seed` is in `ACCEPTANCE_WORLDS` or `ACCEPTANCE_WORLDS_V03` and a
        world of `dgp_seeds` differs from it.
    """
    if seed is None or (seed not in ACCEPTANCE_WORLDS and seed not in ACCEPTANCE_WORLDS_V03):
        return
    others = sorted(set(dgp_seeds) - {seed})
    if others:
        shown = ", ".join(map(str, others[:5])) + (", ..." if len(others) > 5 else "")
        raise ValueError(
            f"seed {seed} is the sample seed of a pre-registered acceptance world (D-023, "
            f"D-058, D-090): it is used only with dgp_seed {seed}, not with dgp_seed {shown}; "
            "tune with seed 0"
        )


def resume_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Return what identifies a world of an output file: equal keys are the same computation.

    Parameters
    ----------
    row : dict
        An output line of ``run``.

    Returns
    -------
    tuple
        ``(level, dgp_seed, sampling, overrides, models, targets, knobs)``,
        where ``targets`` pairs each target of the line with its models. A line
        written before ``--targets`` has the targets ``("frequency",)``, so
        frequency runs extend such files as before. ``knobs`` is the canonical
        JSON of the resolved knobs (lines since v0.3), so a line computed
        before a preset changed is not reused; a line without them has
        ``""``, and `run` still resumes it (`run` checks both keys).
    """
    targets = tuple(
        (target, target_models(row, target)) for target in row_targets(row) if target != "frequency"
    )
    return (
        row["level"],
        row["dgp_seed"],
        row["sampling"],
        row["overrides"],
        tuple(row["models"]),
        ("frequency" in row_targets(row), targets),
        json.dumps(row["knobs"], sort_keys=True) if "knobs" in row else "",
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
        One dict per world.

    Raises
    ------
    ValueError
        If a line was written by the version of this script before the class
        ceilings (it has no ``linear_ceiling``): its truth is not the
        current one, so the file cannot be extended or summarised.
    """
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    for number, row in enumerate(rows, start=1):
        if "linear_ceiling" not in row:
            raise ValueError(
                f"{path}, row {number}: written by an older version of this script "
                "(no class ceilings, a different truth); start a new file"
            )
    return rows


def run(
    path: str,
    levels: Iterable[int],
    dgp_seeds: Iterable[int],
    overrides: dict[str, Any] | None,
    workers: int,
    *,
    seed: int | None = None,
    models: Sequence[str] | None = None,
    targets: Sequence[str] = DEFAULT_TARGETS,
) -> int:
    """Score every missing world and append it to `path`.

    Parameters
    ----------
    path : str
        Output file (JSON lines), created if missing.
    levels : iterable of int
        Levels to run.
    dgp_seeds : iterable of int
        Worlds to run at each level.
    overrides : dict or None
        Knob overrides applied at every level.
    workers : int
        Number of worker processes; 1 runs in this process.
    seed : int, optional
        Sample seed of every world; by default ``seed = dgp_seed``.
    models : sequence of str, optional
        Frequency models to fit, by row name (`make_model`); empty for the
        ceilings only; by default those of `level_models` for each level.
        Ignored (none is scored) when the frequency is not among `targets`.
    targets : sequence of str, optional
        Targets to score, from `TARGETS`; by default the frequency only. The
        models of the severity and the pure premium are those of
        `TARGET_MODELS`.

    Returns
    -------
    int
        Number of worlds scored by this call.

    Raises
    ------
    ValueError
        If `seed` is the sample seed of an acceptance world and another world
        is run with it (`check_sample_seed`), before anything is computed.
    """
    seeds = list(dgp_seeds)
    check_sample_seed(seed, seeds)
    key = overrides_key(overrides)
    sampling = sampling_key(seed)
    chosen = canonical_targets(targets)
    done = {resume_key(row) for row in read_rows(path)}
    template: dict[str, Any] = {
        "sampling": sampling,
        "overrides": key,
        "targets": list(chosen),
    }
    for target in chosen:
        if target != "frequency":
            template[f"{target}_models"] = list(TARGET_MODELS[target])
    jobs = []
    for level in levels:
        knobs = resolve_knobs(level, overrides).to_dict()
        fitted: tuple[str, ...] = ()
        if "frequency" in chosen:
            fitted = level_models(level) if models is None else tuple(models)
        for dgp_seed in seeds:
            line = {**template, "level": level, "dgp_seed": dgp_seed, "models": list(fitted)}
            older = resume_key(line)  # a line written before the knobs were recorded
            line["knobs"] = knobs
            if resume_key(line) not in done and older not in done:
                jobs.append((level, dgp_seed, seed, overrides, fitted, chosen))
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
            results: Iterable[dict[str, Any]] = map(score_world, jobs)
            for row in results:
                handle.write(json.dumps(row) + "\n")
                handle.flush()
        else:
            context = multiprocessing.get_context("spawn")
            with context.Pool(workers) as pool:
                for row in pool.imap_unordered(score_world, jobs):
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
    return len(jobs)


# --- summary ---------------------------------------------------------------------------


def seed_ranges(seeds: Iterable[int]) -> str:
    """Describe a set of integers as comma-separated ranges, e.g. ``0-99, 1000-1019``.

    Parameters
    ----------
    seeds : iterable of int
        The integers.

    Returns
    -------
    str
        The ranges in increasing order.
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


def _median(values: Iterable[float]) -> float:
    """Return the median of the values that are not NaN (refused fits), or NaN if none is."""
    finite = [value for value in values if not math.isnan(value)]
    return statistics.median(finite) if finite else math.nan


def _hc_share(row: dict[str, Any]) -> float:
    """Return ``shares["vehicle_model"] + shares["postcode"]`` of a line with shares."""
    shares = row["shares"]
    return float(shares["vehicle_model"] + shares["postcode"])


def has_hc(row: dict[str, Any]) -> bool:
    """Whether the summary shows the shares of a line: level 3, or hc components by overrides.

    Parameters
    ----------
    row : dict
        An output line of ``run``.

    Returns
    -------
    bool
        False for lines without ``shares`` (written before v0.3) and for
        levels 0-2 without hc components, whose summary is that of v0.2.
    """
    return "shares" in row and (row["level"] >= 3 or _hc_share(row) > 0.0)


def _quantities(row: dict[str, Any]) -> dict[str, float]:
    """Return the ceilings of a world, the quantities of the ceiling criteria and the Scores.

    With hc components (`has_hc`) the five shares and their hc sum come after the ceilings.
    """
    linear, additive = row["linear_ceiling"], row["additive_ceiling"]
    values = {
        "linear ceiling": linear,
        "additive ceiling": additive,
        "additive - linear": additive - linear,
        "1 - additive": 1.0 - additive,
    }
    if has_hc(row):
        values.update({f"share {name}": value for name, value in row["shares"].items()})
        values["share vehicle_model + postcode"] = _hc_share(row)
    values.update({f"Score {name}": row[name] for name in row["models"]})
    return values


def _count(rows: list[dict[str, Any]], name: str, threshold: float) -> int:
    """Return in how many worlds the quantity `name` of `_quantities` is at least `threshold`."""
    return sum(_quantities(row)[name] >= threshold for row in rows)


def criteria_lines(level: int, rows: list[dict[str, Any]]) -> list[str]:
    """Return the spec §9 criteria of `level` with the number of worlds that meet them.

    Parameters
    ----------
    level : int
        Level of the rows.
    rows : list of dict
        Output lines of ``run``, one per world.

    Returns
    -------
    list of str
        Markdown list items; none for levels without criteria.
    """
    n = len(rows)
    lines: list[str] = []
    if level == 0:
        shortfall = max(1.0 - row["linear_ceiling"] for row in rows)
        lines.append(
            f"- linear ceiling >= 1 - 1e-6 in {_count(rows, 'linear ceiling', MIN_LINEAR_CEILING)}"
            f" of {n} worlds (largest 1 - linear ceiling {shortfall:.2g})"
        )
        if "PoissonGLM" in rows[0]["models"]:
            glm_ok = _count(rows, "Score PoissonGLM", MIN_GLM_SCORE)
            lines.append(f"- PoissonGLM Score >= {MIN_GLM_SCORE} in {glm_ok} of {n} worlds")
        p_values = [row["wald_p"] for row in rows if "wald_p" in row]
        if p_values:
            lines.append(
                f"- smallest Wald p-value {min(p_values):.4g} (criterion >= {MIN_WALD_P}); "
                f"below {MIN_WALD_P} in {sum(p < MIN_WALD_P for p in p_values)} worlds"
            )
    elif level == 1:
        additive_ok = _count(rows, "additive ceiling", MIN_ADDITIVE_CEILING)
        margin_ok = _count(rows, "additive - linear", MIN_STRUCTURE_MARGIN)
        both = sum(
            row["additive_ceiling"] >= MIN_ADDITIVE_CEILING
            and row["additive_ceiling"] - row["linear_ceiling"] >= MIN_STRUCTURE_MARGIN
            for row in rows
        )
        lines.append(f"- additive ceiling >= {MIN_ADDITIVE_CEILING} in {additive_ok} of {n} worlds")
        lines.append(f"- additive - linear >= {MIN_STRUCTURE_MARGIN} in {margin_ok} of {n} worlds")
        lines.append(f"- both in {both} of {n} worlds")
    elif level == 2:
        margin_ok = _count(rows, "1 - additive", MIN_STRUCTURE_MARGIN)
        lines.append(f"- 1 - additive >= {MIN_STRUCTURE_MARGIN} in {margin_ok} of {n} worlds")
    elif level == 3:
        lines.extend(level3_lines(rows))
    return lines


def _warned(row: dict[str, Any], name: str) -> bool:
    """Whether the fit of model `name` raised a warning in a world."""
    return bool(row.get(f"{name}_warnings", 0))


def comparison_line(label: str, rows: list[dict[str, Any]], better: str, other: str) -> str:
    """Return in how many worlds `better` scores higher than `other`, with the gap statistics.

    Parameters
    ----------
    label : str
        Start of the line, e.g. ``"L3.1"``.
    rows : list of dict
        Output lines of ``run`` that fitted both models.
    better, other : str
        Row names of the two models.

    Returns
    -------
    str
        A Markdown list item: the worlds with a higher Score of `better`
        (a refused fit of either model counts as not higher), the median,
        smallest and sd of the gap ``Score(better) - Score(other)`` over the
        worlds where both fits succeeded, then the refused and the warned
        fits of each model, counted separately.
    """
    n = len(rows)
    gaps = [row[better] - row[other] for row in rows]
    finite = [gap for gap in gaps if not math.isnan(gap)]
    wins = sum(gap > 0.0 for gap in finite)
    text = f"- {label}: {better} > {other} in {wins} of {n} worlds"
    if finite:
        smallest = min(finite)
        sd = f"{statistics.stdev(finite):.4f}" if len(finite) > 1 else "n/a"
        text += (
            f"; gap {better} - {other}: median {statistics.median(finite):+.4f}, "
            f"smallest {smallest:+.4f}, sd {sd}"
        )
    refused = [name for name in (better, other) if any(math.isnan(row[name]) for row in rows)]
    notes = [f"{name} refused in {sum(math.isnan(row[name]) for row in rows)}" for name in refused]
    notes += [
        f"{name} warned in {sum(_warned(row, name) for row in rows)}"
        for name in (better, other)
        if any(_warned(row, name) for row in rows)
    ]
    if notes:
        text += f" ({', '.join(notes)} of {n} worlds)"
    return text


def level3_lines(rows: list[dict[str, Any]]) -> list[str]:
    """Return the level-3 criteria of spec §12.12 and the tuning rule of §12.7, for reading.

    Parameters
    ----------
    rows : list of dict
        Output lines of ``run`` at level 3, one per world, all with the same models.

    Returns
    -------
    list of str
        Markdown list items: L3.1 and L3.2 (`comparison_line`, when the
        models were fitted), L3.3 with the tuning rule's share conditions,
        the spatial against the independent postcode prior (a result), and
        the hc labels with training claims.
    """
    n = len(rows)
    fitted = set(rows[0]["models"])
    criterion = f"criterion: at least {L3_MIN_WINS} of the {L3_WORLDS} acceptance worlds"
    lines: list[str] = []
    if {"PoissonGLMM", "PoissonGLM"} <= fitted:
        lines.append(comparison_line("L3.1", rows, "PoissonGLMM", "PoissonGLM") + f"; {criterion}")
    if {"PoissonGLMM", NOHC} <= fitted:
        lines.append(
            comparison_line("L3.2", rows, "PoissonGLMM", NOHC)
            + f"; {criterion} (tuning, spec §12.7 step 2: positive in all, smallest >= "
            f"{TUNING_MIN_L32_GAP})"
        )
    if all("shares" in row for row in rows):
        sums = [_hc_share(row) for row in rows]
        smallest = min(rows, key=_hc_share)
        medians = {
            name: statistics.median(row["shares"][name] for row in rows) for name in HC_COLUMNS
        }
        lines.append(
            f"- L3.3: share vehicle_model + postcode >= {MIN_HC_SHARE} in "
            f"{sum(value >= MIN_HC_SHARE for value in sums)} of {n} worlds; smallest "
            f"{min(sums):.4f} (dgp_seed {smallest['dgp_seed']}); tuning, spec §12.7 step 1: "
            f"(a) smallest >= {TUNING_MIN_HC_SHARE} "
            f"{'holds' if min(sums) >= TUNING_MIN_HC_SHARE else 'FAILS'}, (b) medians "
            + ", ".join(f"{name} {value:.4f}" for name, value in medians.items())
            + f" >= {TUNING_MIN_MEDIAN_SHARE} "
            + ("hold" if min(medians.values()) >= TUNING_MIN_MEDIAN_SHARE else "FAIL")
        )
    if {"PoissonGLMM", IID} <= fitted:
        lines.append(comparison_line("spatial against iid (a result)", rows, "PoissonGLMM", IID))
    with_hc = [row["hc"] for row in rows if "hc" in row]
    for column, key in (("vehicle_model", "vehicle_models"), ("postcode", "postcodes")):
        counts = [stats[f"train_{key}_with_claims"] for stats in with_hc]
        totals = [stats[f"{key}_with_policies"] for stats in with_hc]
        if counts and None not in counts:
            lines.append(
                f"- {column} labels with training claims: median "
                f"{statistics.median(counts):.0f} [{min(counts)}, {max(counts)}] of "
                f"{max(totals)} with policies"
            )
    return lines


def fit_notes(rows: list[dict[str, Any]]) -> list[str]:
    """Return the refused fits and the fits that warned, per frequency model.

    Parameters
    ----------
    rows : list of dict
        Output lines of ``run``, one per world, all with the same models.

    Returns
    -------
    list of str
        One Markdown list item per model with a refused or a warned fit: the
        number of worlds and the first message; none for lines without them
        (all lines written before v0.3).
    """
    lines: list[str] = []
    for name in rows[0]["models"]:
        refused = [row for row in rows if f"{name}_error" in row]
        if refused:
            lines.append(
                f"- {name}: refused (Score NaN) in {len(refused)} of {len(rows)} worlds; "
                f"first: {refused[0][f'{name}_error'][:MAX_WARNING_CHARS]}"
            )
        warned = [row for row in rows if _warned(row, name)]
        if warned:
            lines.append(
                f"- {name}: warnings in {len(warned)} of {len(rows)} worlds; first: "
                f"{warned[0][f'{name}_warning_texts'][0]}"
            )
        unconverged = sum(row.get(f"{name}_converged") is False for row in rows)
        if unconverged:
            lines.append(f"- {name}: not converged in {unconverged} of {len(rows)} worlds")
    return lines


def ranking_line(rows: list[dict[str, Any]], target: str = "frequency") -> str | None:
    """Return the ranking of the fitted competitors, or None if fewer than two are fitted.

    Parameters
    ----------
    rows : list of dict
        Output lines of ``run``, one per world, all with the same models.
    target : str, default "frequency"
        Whose competitors to rank: `COMPETITORS` for the frequency,
        `TARGET_COMPETITORS` otherwise.

    Returns
    -------
    str or None
        A Markdown list item: in how many worlds each competitor has the
        highest Score (ties count for none), and the difference between the
        best and the second-best median Score.
    """
    candidates = COMPETITORS if target == "frequency" else TARGET_COMPETITORS[target]
    fitted = target_models(rows[0], target)
    competitors = [name for name in candidates if name in fitted]
    if len(competitors) < 2:
        return None
    keys = {name: score_key(target, name) for name in competitors}
    best = dict.fromkeys(competitors, 0)
    for row in rows:
        # A refused fit (NaN) ranks below every Score.
        values = {
            name: -math.inf if math.isnan(row[keys[name]]) else row[keys[name]]
            for name in competitors
        }
        top = max(competitors, key=values.__getitem__)
        if all(values[top] > values[name] for name in competitors if name != top):
            best[top] += 1
    medians = sorted(
        (
            (median, name)
            for name in competitors
            if not math.isnan(median := _median(row[keys[name]] for row in rows))
        ),
        reverse=True,
    )
    counts = ", ".join(f"{name} {best[name]}" for name in competitors)
    text = f"- highest Score (a result, not a criterion): {counts} of {len(rows)} worlds"
    if len(medians) < 2:  # a model refused in every world has no median
        return text
    (first, leader), (second, runner_up) = medians[:2]
    return f"{text}; median of {leader} minus median of {runner_up}: {first - second:+.4f}"


def target_lines(level: int, target: str, rows: list[dict[str, Any]]) -> list[str]:
    """Return the Markdown table of the Scores of the severity or the pure premium.

    Parameters
    ----------
    level : int
        Level of the rows.
    target : str
        ``"severity"`` or ``"pure_premium"``.
    rows : list of dict
        Output lines of ``run``, one per world, all with the same models.

    Returns
    -------
    list of str
        A heading, a table of median, minimum and maximum Score and the
        median seconds of each model (for a product, those of its two
        factors), then, for the severity at level 0, the Wald criterion of
        spec §10.10, and the ranking of the competitors.
    """
    names = target_models(rows[0], target)
    lines = [
        "",
        f"#### {TARGET_TITLES[target]}",
        "",
        "| model | median | min | max | median seconds |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in names:
        key = score_key(target, name)
        values = [row[key] for row in rows]
        seconds = statistics.median(row[f"{key}_s"] for row in rows)
        lines.append(
            f"| {name} | {statistics.median(values):.4f} | {min(values):.4f} | "
            f"{max(values):.4f} | {seconds:.1f} |"
        )
    notes: list[str] = []
    tested = [row for row in rows if "severity/wald_p" in row]
    if target == "severity" and tested:
        smallest = min(tested, key=lambda row: row["severity/wald_p"])
        below = sum(row["severity/wald_p"] < MIN_SEVERITY_WALD_P for row in tested)
        criterion = (
            f"criterion >= {MIN_SEVERITY_WALD_P} at level 0" if level == 0 else "no criterion"
        )
        notes.append(
            f"- smallest severity Wald p-value {smallest['severity/wald_p']:.4g} "
            f"(dgp_seed {smallest['dgp_seed']}; {criterion}); below {MIN_SEVERITY_WALD_P} in "
            f"{below} of {len(tested)} worlds"
        )
    ranking = ranking_line(rows, target)
    if ranking is not None:
        notes.append(ranking)
    return [*lines, "", *notes] if notes else lines


def summarize_group(
    level: int,
    sampling: str,
    overrides: str,
    models: tuple[str, ...],
    rows: list[dict[str, Any]],
    targets: tuple[str, ...] = DEFAULT_TARGETS,
) -> str:
    """Format the summary of one level, sample seeds, overrides, models and targets as Markdown.

    Parameters
    ----------
    level : int
        Level of the rows.
    sampling : str
        How the sample seeds were chosen (see `sampling_key`).
    overrides : str
        Canonical JSON text of the overrides of the rows.
    models : tuple of str
        Frequency models fitted in the rows.
    rows : list of dict
        Output lines of ``run``, one per world.
    targets : tuple of str, default ("frequency",)
        Targets of the rows, in canonical order.

    Returns
    -------
    str
        A heading, a table of median, minimum and maximum of the ceilings and
        of the frequency Scores, the criteria of the level and the ranking of
        the competitors; then a table per further target (`target_lines`).
        For the frequency alone, the text is that of the script before
        ``--targets``.
    """
    rows = sorted(rows, key=lambda row: row["dgp_seed"])
    n = len(rows)
    extra = [target for target in targets if target != "frequency"]
    if "frequency" in targets:
        described = ", ".join(models) if models else "none (ceilings only)"
    else:
        described = "none (the frequency is not a target)"
    lines = [
        f"### Level {level}, {sampling}, overrides {overrides}"
        + ("" if models or extra else ", ceilings only")
        + (f", targets {', '.join(targets)}" if extra else ""),
        "",
        f"{n} worlds, dgp_seed {seed_ranges(row['dgp_seed'] for row in rows)}; "
        f"{'frequency models' if extra else 'models'}: {described}. "
        "Ceilings and Scores on the test part.",
        "",
        "| quantity | median | min | max |",
        "| --- | ---: | ---: | ---: |",
    ]
    table = [_quantities(row) for row in rows]
    for name in table[0]:
        values = [values[name] for values in table if not math.isnan(values[name])]
        if not values:  # every fit refused
            lines.append(f"| {name} | n/a | n/a | n/a |")
            continue
        lines.append(
            f"| {name} | {statistics.median(values):.4f} | {min(values):.4f} | {max(values):.4f} |"
        )
    lines.append("")
    lines.extend(criteria_lines(level, rows))
    ranking = ranking_line(rows)
    if ranking is not None:
        lines.append(ranking)
    lines.extend(fit_notes(rows))
    if extra:
        seconds = [row["total_s"] for row in rows]
    else:
        seconds = [
            row["make_task_s"] + row["ceilings_s"] + sum(row[f"{name}_s"] for name in models)
            for row in rows
        ]
    lines.append(f"- median seconds per world {statistics.median(seconds):.1f}")
    for target in extra:
        lines.extend(target_lines(level, target, rows))
    return "\n".join(lines)


def summary(path: str) -> str:
    """Summarize an output file of ``run`` by level, sample seeds, overrides, models and targets.

    Parameters
    ----------
    path : str
        Output file of ``run``.

    Returns
    -------
    str
        Markdown, one section per (level, sample seeds, overrides, models,
        targets).
    """
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in read_rows(path):
        level, _, *rest, _ = resume_key(row)  # the knobs: see mixed_knobs_note
        groups[(level, *rest)].append(row)
    return "\n\n".join(
        summarize_group(
            groups[key][0]["level"],
            groups[key][0]["sampling"],
            groups[key][0]["overrides"],
            tuple(groups[key][0]["models"]),
            groups[key],
            row_targets(groups[key][0]),
        )
        + mixed_knobs_note(groups[key])
        for key in sorted(groups)
    )


def mixed_knobs_note(rows: list[dict[str, Any]]) -> str:
    """Return a warning line if the lines of a group hold more than one set of resolved knobs.

    Lines written before v0.3 have no knobs and are not counted, so the summary
    of an older file is unchanged.
    """
    presets = {json.dumps(row["knobs"], sort_keys=True) for row in rows if "knobs" in row}
    if len(presets) <= 1:
        return ""
    return (
        f"\n- **mixed knobs**: {len(presets)} sets of resolved knobs in this group (a preset "
        "changed between runs); write the new run into a new file"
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
    run_parser = commands.add_parser("run", help="score worlds and append them to a file")
    run_parser.add_argument("path", help="output file, JSON lines")
    run_parser.add_argument(
        "--levels",
        type=int,
        nargs="+",
        default=[0, 1, 2],
        help="levels to run (default: 0 1 2; level 3 adds PoissonGLMM and its comparisons)",
    )
    run_parser.add_argument("--first", type=int, default=0, help="first dgp_seed")
    run_parser.add_argument("--last", type=int, default=19, help="last dgp_seed, inclusive")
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
        "--ceilings-only", action="store_true", help="compute the ceilings, fit no model"
    )
    run_parser.add_argument(
        "--targets",
        nargs="+",
        choices=TARGETS,
        default=None,
        help="targets to score (default: frequency); severity and pure_premium add their models",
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
        if args.overrides is not None and not isinstance(args.overrides, dict):
            parser.error("--overrides must be a JSON object")
        if args.ceilings_only and args.targets not in (None, ["frequency"]):
            parser.error("--ceilings-only fits no model; it cannot be combined with --targets")
        args.targets = canonical_targets(args.targets or DEFAULT_TARGETS)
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
        Exit status: 0, or 2 if the run is refused (`check_sample_seed`).
    """
    args = parse_args(argv)
    if args.command == "run":
        try:
            count = run(
                args.path,
                args.levels,
                range(args.first, args.last + 1),
                args.overrides or None,
                args.workers,
                seed=args.seed,
                models=() if args.ceilings_only else None,
                targets=args.targets,
            )
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(f"scored {count} worlds into {args.path}")
    else:
        print(summary(args.path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
