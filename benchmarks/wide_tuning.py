"""Measurements of the wide family on tuning worlds: D-174 steps 1c-1f and 2-4.

The tuning procedure of the knob ``world_structure`` (spec §14.2.11, D-174)
measures the wide worlds against the narrow ones on the tuning worlds only:

* ``measure`` (step 1d and the inputs of step 2): for every level, structure
  and world, the build time, the `WorldError` if any, the largest condition
  number of the frequency, severity and drift-world fits, the accepted
  candidate and its non-linear share, ``corr_log_lambda_log_mu``, the largest
  frequency on the reference sample ``R``, the relativity ratio of each of the
  nine truth features and the core range of ``driver_age`` and
  ``bonus_malus`` (spec §14.2.12). At levels whose preset has no concept
  drift the drift world is that of the drift setting F of ``drift_table.py``
  (`DRIFT_OVERRIDES`), built a second time.
* ``margin`` (step 1e): the non-linear share ``nu`` of every candidate the
  candidate rule evaluates at level 1 under ``"wide"``, and the margin
  ``min |nu - NU_MIN|``, on worlds 0-199.
* ``stepb`` (step 1f): the Score of the pair-conditional dictionary model of
  ``family_risk.py`` and of `LightGBMPoisson` on worlds 0-9 at level 2 under
  ``"wide"``, with step A and with step A + B; the variant ``"A+B"`` sets
  ``insbench.components.inter._WIDE_FORMS`` in its own processes.
* ``criteria`` (step 1c, the checks no other tool runs): on 1,000,000 policies,
  ``sum(N) / sum(e)`` at levels 0-4 within 2 % of the target (spec §9, §12.12;
  at level 4 of the period truth, §13.12), ``sum(amount) / sum(N)`` at levels
  0-2 within 5 % of ``target_sev`` in the three settings of §10.10, and the
  severity Wald p-value at level 0 (D-179).
* ``forms TOOL ARGS...``: runs a command of ``score_table``, ``drift_table``,
  ``level4_tuning``, ``realism``, ``family_risk`` or ``wide_tuning`` with the
  forms of step B switched on in every process. Needed only if the first
  condition of the step-B rule holds: its second condition asks that step A + B
  breaks no level criterion that step A meets (spec §14.2.6). The output file
  must be called ``forms_...``, so that the two families never share a file.
* ``summary``: the tables of spec §14.2.12, the verdicts of R1-R3 per level,
  the step-B rule and, from the files of the level tools (``--scores``,
  ``--drift``, ``--level4``, ``--criteria``; ``level4_tuning.py`` with
  ``--candidates 7``, the level-4 preset), every criterion of step 1c with
  its verdict, ``S_ref(L, s)``, the candidate levels and the no-go rule.
  Writes nothing.

``measure``, ``stepb`` and ``criteria`` run on ``dgp_seed`` 0-99 only,
``margin`` on 0-199; every other world is refused (exit status 2; the reserved
worlds of v1.0 with the message of the guard of ``score_table.py``). The sample
seed is 0 (spec §14.2.11).

Every command appends one JSON line per job and skips the jobs already in the
file, so an interrupted run is resumed by the same command. A job that fails is
named on stderr and the others go on (exit status 1). Every line holds a digest
of the constants of spec §14.2.10 (``constants``): a file computed with other
constants is refused, so each tuning pass needs new files (one directory per
pass).

Usage::

    python benchmarks/wide_tuning.py measure measure.jsonl --levels 0 1 2 3 4 --first 0 \
        --last 99 --workers 3
    python benchmarks/wide_tuning.py margin margin.jsonl --first 0 --last 199 --workers 3
    python benchmarks/wide_tuning.py stepb stepb.jsonl --first 0 --last 9 --workers 2
    python benchmarks/wide_tuning.py criteria criteria.jsonl --first 0 --last 19 --workers 3
    python benchmarks/wide_tuning.py summary measure.jsonl margin.jsonl stepb.jsonl \
        --scores ceilings.jsonl scores_narrow.jsonl scores_wide.jsonl --drift drift.jsonl \
        --level4 screen4.jsonl confirm4.jsonl --criteria criteria.jsonl
    python benchmarks/wide_tuning.py forms score_table run forms_scores.jsonl --levels 2 \
        --first 0 --last 99 --seed 0 --ceilings-only --override world_structure=wide
"""

from __future__ import annotations

import os
import sys

if __name__ in ("__main__", "__mp_main__"):
    # One numerical thread per process (and per spawned worker), set before numpy is imported.
    for _name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[_name] = "1"

import argparse
import gc
import importlib
import json
import math
import statistics
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import family_risk  # noqa: E402
import numpy as np  # noqa: E402

import insbench  # noqa: E402
import insbench.world as world_module  # noqa: E402
from insbench.components import Reference, WorldError, _numerics  # noqa: E402
from insbench.components import _features as features_module  # noqa: E402
from insbench.components import inter as inter_module  # noqa: E402
from insbench.components import nonlin as nonlin_module  # noqa: E402
from insbench.components.shapes import CORE_FEATURES  # noqa: E402
from insbench.config import resolve_knobs  # noqa: E402
from insbench.portfolio import CATEGORICAL_FEATURES, DESIGN_SLICES, NUMERIC_FEATURES  # noqa: E402
from insbench.world import N_REF, build_world, reference_sample  # noqa: E402

# --- constants of the procedure (spec §14.2.10) ---------------------------------------------

STEP_B_MARGIN = 0.010
"""Step B is adopted iff ``A(step A) - A(step A + B) >= STEP_B_MARGIN`` *(prov.)*."""
R3_FLOOR = 1.25
"""R3: ``exp(P95 - P5)`` of a core main effect is at least this *(prov.)*."""
SHARE = 0.95
"""R1-R3 hold in at least this share of the wide worlds (D-174)."""
MAX_PASSES = 2
"""At most two passes over the worlds 0-99 (D-174)."""
CANDIDATE_MARGIN = 1e-6
"""The margin of the candidate rule must exceed this (spec §14.2.13)."""
MAX_CONDITION = 1e4
"""The largest condition number must stay below ``MAX_CONDITION`` (§5.4)."""

LEVELS = (0, 1, 2, 3, 4)
"""Levels of ``measure``."""
STRUCTURES = ("narrow", "wide")
"""Values of the knob ``world_structure``."""
TUNING_WORLDS = range(0, 100)
"""Worlds of ``measure`` and ``stepb``."""
MARGIN_WORLDS = range(0, 200)
"""Worlds of ``margin`` (spec §14.2.11, step 1e)."""
STEP_B_LEVEL = 2
"""Level of the step-B rule (spec §14.2.6)."""
STEP_B_WORLDS = range(0, 10)
"""Worlds of the step-B rule (spec §14.2.6)."""
VARIANTS = ("A", "A+B")
"""Variants of ``stepb``; ``"A+B"`` sets ``inter._WIDE_FORMS``."""
DRIFT_OVERRIDES: Mapping[str, float] = {
    "covariate_drift": 1.0,
    "concept_drift": 1.0,
    "inflation": 0.0,
}
"""Setting F of ``drift_table.py`` (spec §12.12): the drift world measured at levels whose
preset has ``concept_drift`` 0."""
TRUTH_FEATURES = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
"""The nine features of the truth (R1)."""
N_POLICIES = 200_000
"""Policies of a ``stepb`` task (spec §14.2.6)."""
SAMPLE_SEED = 0
"""Sample seed of every run (spec §14.2.11)."""
CEILING_WORLDS = range(0, 100)
"""Worlds of the class ceilings, the shares and the screens of step 1c."""
MODEL_WORLDS = range(0, 20)
"""Worlds of the fitted models and of ``criteria`` in step 1c."""
CRITERIA_N_POLICIES = 1_000_000
"""Policies of a ``criteria`` task (spec §9, §10.10, §12.12, §13.12)."""
FREQUENCY_TOLERANCE = 0.02
"""``sum(N) / sum(e)`` lies within this relative distance of its target (spec §9)."""
SEVERITY_TOLERANCE = 0.05
"""``sum(amount) / sum(N)`` lies within this relative distance of ``target_sev`` (§10.10)."""
SEVERITY_LEVELS = (0, 1, 2)
"""Levels of the mean-severity criterion (spec §10.10)."""
SEVERITY_SETTINGS: Mapping[str, Mapping[str, Any]] = {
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
}
"""The three settings of the mean-severity criterion, as ``realism.SETTINGS`` names them."""
WIDE = {"world_structure": "wide"}
"""The ``--override`` of the wide family."""
FORMS_VARIABLE = "INSBENCH_WIDE_TUNING_FORMS"
"""Environment variable by which ``forms`` tells its worker processes to set the flag."""
FORMS_PREFIX = "forms_"
"""First part of the name of every file computed with step A + B by ``forms``."""
FORMS_TOOLS: Mapping[str, tuple[str, ...]] = {
    "score_table": ("run",),
    "drift_table": ("run",),
    "level4_tuning": ("screen", "confirm"),
    "realism": ("run",),
    "family_risk": ("fr1", "fr2"),
    "wide_tuning": ("measure", "criteria"),
}
"""Tools and commands that ``forms`` runs."""

if __name__ == "__mp_main__" and os.environ.get(FORMS_VARIABLE) == "1":
    # A worker process of ``forms`` (see `run_forms`, which checks that the flag exists).
    inter_module._WIDE_FORMS = True


# --- worlds ---------------------------------------------------------------------------------


def check_worlds(command: str, worlds: Iterable[int]) -> tuple[int, ...]:
    """Refuse every world outside the range of `command` (spec §14.3.8, §14.14.1).

    Raises
    ------
    ValueError
        With the message of the guard of ``score_table.py`` for a reserved
        world; otherwise naming the allowed range.
    """
    values = tuple(int(w) for w in worlds)
    family_risk.check_reserved(values)
    allowed = MARGIN_WORLDS if command == "margin" else TUNING_WORLDS
    outside = sorted({w for w in values if w not in allowed})
    if outside:
        shown = ", ".join(map(str, outside[:5])) + (", ..." if len(outside) > 5 else "")
        raise ValueError(
            f"{shown}: wide_tuning.py {command} runs on dgp_seed {allowed.start}-"
            f"{allowed.stop - 1} only (never an acceptance or reserved world; spec §14.3.8)"
        )
    return values


# --- measure --------------------------------------------------------------------------------


@contextmanager
def condition_spy() -> Iterator[list[float]]:
    """Record the condition number of every `solve_centred` call of the builders in the block."""
    recorded: list[float] = []
    real = _numerics.solve_centred
    modules = (features_module, nonlin_module, inter_module)

    def spy(work: Any, labels: Sequence[str], *, what: str) -> Any:
        coef, intercept, condition = real(work, labels, what=what)
        recorded.append(float(condition))
        return coef, intercept, condition

    saved = [getattr(module, "solve_centred") for module in modules]  # noqa: B009
    for module in modules:
        setattr(module, "solve_centred", spy)  # noqa: B010
    try:
        yield recorded
    finally:
        for module, function in zip(modules, saved, strict=True):
            setattr(module, "solve_centred", function)  # noqa: B010


def stored_condition(part: Any) -> float | None:
    """Return the largest stored condition number of the ``nonlin`` and ``inter`` of `part`.

    `part` is a world, its severity world or its drift world; ``None`` if
    neither component is present.
    """
    values: list[float] = []
    nonlin = getattr(part, "nonlin", None)
    if nonlin is not None:
        values += [float(shape.condition) for shape in nonlin.smooth]
    inter = getattr(part, "inter", None)
    if inter is not None:
        values.append(float(inter.condition))
    return max(values) if values else None


def data_values(reference: Reference, feature: str) -> np.ndarray:
    """Return the distinct raw values of `feature` on ``R`` within ``[Q01, Q99]`` (§14.2.3)."""
    values, counts = reference.distinct(feature)
    cumulative = np.cumsum(np.asarray(counts, dtype=np.int64))
    n = int(reference.n)
    low = float(values[int(np.argmax(100 * cumulative >= n))])
    high = float(values[int(np.argmax(100 * cumulative >= 99 * n))])
    chosen = np.asarray(values, dtype=np.float64)
    return chosen[(chosen >= low) & (chosen <= high)]


def categorical_effects(world: Any, feature: str) -> np.ndarray:
    r"""Return the categorical main effect of `feature` per level (spec §14.2.11, step 2).

    :math:`M_v(l) = (s / \mathrm{sd}_R \eta) \sqrt{w_\text{lin}}\, d_{v,l}` with
    :math:`d` = ``lin.design_coefficients()`` and :math:`d_{v,0} = 0`.
    """
    size = DESIGN_SLICES[feature].stop - DESIGN_SLICES[feature].start + 1
    if world.lin is None:
        return np.zeros(size)
    knobs = world.knobs
    scale = float(knobs.signal_strength) / float(world.sd_eta) * math.sqrt(float(knobs.w_lin))
    coefficients = np.asarray(world.lin.design_coefficients(), dtype=np.float64)
    return np.concatenate([[0.0], scale * coefficients[DESIGN_SLICES[feature]]])


def realism(world: Any) -> dict[str, Any]:
    """Return the realism quantities of a built world on its reference sample (spec §14.2.11)."""
    features, exposure = world.reference_sample()
    reference = Reference(features, exposure)
    rate = np.asarray(world.lambda_true(features), dtype=np.float64)
    severity = np.asarray(world.mu_true(features), dtype=np.float64)
    relativity: dict[str, float] = {}
    for name in NUMERIC_FEATURES:
        effect = np.asarray(world.main_effect(name, data_values(reference, name)))
        relativity[name] = float(math.exp(float(effect.max() - effect.min())))
    for name in CATEGORICAL_FEATURES:
        effect = categorical_effects(world, name)
        relativity[name] = float(math.exp(float(effect.max() - effect.min())))
    core: dict[str, float] = {}
    for name in CORE_FEATURES:
        effect = np.asarray(world.main_effect(name, np.asarray(features[name], dtype=np.float64)))
        spread = float(np.percentile(effect, 95) - np.percentile(effect, 5))
        core[name] = float(math.exp(spread))
    return {
        "corr_log_lambda_log_mu": float(np.corrcoef(np.log(rate), np.log(severity))[0, 1]),
        "lambda_max": float(rate.max()),
        "relativity": relativity,
        "core_range": core,
    }


def measure_world(job: tuple[int, str, int, int, int]) -> dict[str, Any]:
    """Return the ``measure`` line of ``(level, structure, w, n_ref, pass)``."""
    level, structure, dgp_seed, n_ref, pass_number = job
    knobs = resolve_knobs(level, {"world_structure": structure})
    row: dict[str, Any] = {
        "level": level,
        "structure": structure,
        "dgp_seed": dgp_seed,
        "pass": pass_number,
        "n_ref": n_ref,
        "seconds": None,
        "world_error": None,
        "condition": {"frequency": None, "severity": None, "drift": None},
        "condition_all": None,
        "candidate": None,
        "nonlinear_share": None,
        "corr_log_lambda_log_mu": None,
        "lambda_max": None,
        "relativity": None,
        "core_range": None,
        "drift_world_error": None,
        "drift_seconds": None,
        "peak_rss_mb": None,
        "version": insbench.__version__,
        **family_risk.stamp(),
    }
    start = time.perf_counter()
    try:
        with condition_spy() as recorded:
            world = build_world(knobs, dgp_seed, n_ref=n_ref)
    except WorldError as error:
        row["seconds"] = round(time.perf_counter() - start, 3)
        row["world_error"] = str(error)
        return row
    row["seconds"] = round(time.perf_counter() - start, 3)
    row["condition_all"] = max(recorded) if recorded else None
    row["condition"]["frequency"] = stored_condition(world)
    row["condition"]["severity"] = stored_condition(world.severity)
    drift = world.timeline.concept_drift
    if drift is None:
        start = time.perf_counter()
        drift_knobs = resolve_knobs(level, {"world_structure": structure, **DRIFT_OVERRIDES})
        try:
            with condition_spy() as again:
                drift = build_world(drift_knobs, dgp_seed, n_ref=n_ref).timeline.concept_drift
        except WorldError as error:
            row["drift_world_error"] = str(error)
        else:
            row["condition_all"] = max([*recorded, *again], default=None)
        row["drift_seconds"] = round(time.perf_counter() - start, 3)
    if drift is not None:
        row["condition"]["drift"] = stored_condition(drift)
    wide = None if world.nonlin is None else world.nonlin.wide
    if wide is not None:
        row["candidate"] = int(wide.candidate)
        row["nonlinear_share"] = wide.nonlinear_share
    row.update(realism(world))
    row["peak_rss_mb"] = family_risk.peak_rss_mb()
    return row


# --- margin ---------------------------------------------------------------------------------


@contextmanager
def share_recorder() -> Iterator[list[float]]:
    """Record the non-linear share of every candidate the builder evaluates, in order."""
    recorded: list[float] = []
    real = nonlin_module._nonlinear_share

    def record(reference: Reference, smooth: Any) -> float:
        value = real(reference, smooth)
        recorded.append(float(value))
        return value

    nonlin_module._nonlinear_share = record
    try:
        yield recorded
    finally:
        nonlin_module._nonlinear_share = real


def margin_world(job: tuple[int, int, int]) -> dict[str, Any]:
    """Return the ``margin`` line of ``(level, w, n_ref)``: shares, candidate and margin."""
    level, dgp_seed, n_ref = job
    knobs = resolve_knobs(level, {"world_structure": "wide"})
    start = time.perf_counter()
    counts = world_module._reference_counts(knobs)
    reference = Reference(*reference_sample(dgp_seed, n_ref=n_ref, **counts))
    candidate: int | None
    with share_recorder() as shares:
        try:
            component = nonlin_module.build_nonlin(
                dgp_seed, reference, knobs.step_share, world_structure="wide"
            )
        except WorldError:
            candidate = None
        else:
            assert component.wide is not None
            candidate = int(component.wide.candidate)
    margin = min(abs(share - nonlin_module.NU_MIN) for share in shares) if shares else None
    return {
        "level": level,
        "dgp_seed": dgp_seed,
        "shares": shares,
        "candidate": candidate,
        "margin": margin,
        "n_ref": n_ref,
        "seconds": round(time.perf_counter() - start, 3),
        **family_risk.stamp(),
    }


# --- step B ---------------------------------------------------------------------------------


def _set_forms(flag: bool) -> None:
    """Set ``inter._WIDE_FORMS`` in this process (the initializer of a ``stepb`` pool)."""
    check_flag()
    inter_module._WIDE_FORMS = flag


def check_flag() -> None:
    """Refuse ``stepb`` and ``forms`` once the registration entry removed the flag of step B."""
    if not hasattr(inter_module, "_WIDE_FORMS"):
        raise ValueError(
            "insbench.components.inter._WIDE_FORMS does not exist: step B is decided "
            "(spec §14.2.6), so stepb and forms have nothing to compare"
        )


def stepb_task(job: tuple[int, str, int, tuple[int, ...]]) -> dict[str, Any]:
    """Return the ``stepb`` line of ``(w, variant, n_policies, dictionary worlds)``."""
    from insbench.baselines import LightGBMPoisson

    dgp_seed, variant, n_policies, worlds = job
    if (variant == "A+B") != inter_module._WIDE_FORMS:
        raise RuntimeError(f"variant {variant!r} runs with _WIDE_FORMS = {variant == 'A+B'}")
    start = time.perf_counter()
    task = family_risk.task_of(STEP_B_LEVEL, "wide", dgp_seed, n_policies)
    train, test = task.split("random", test_size=family_risk.TEST_SIZE)
    knobs = resolve_knobs(STEP_B_LEVEL, {"world_structure": "wide"})
    rows = family_risk.prepare_rows(train, test)
    dictionary = family_risk.cached_dictionary(rows, knobs, worlds)
    prediction, model = family_risk.dictionary_prediction(rows, knobs, dictionary)
    score_dict = float(task.evaluate(prediction, on=test).score)
    boosted = LightGBMPoisson().fit(train)
    score_lightgbm = float(task.evaluate(boosted.predict(test), on=test).score)
    return {
        "dgp_seed": dgp_seed,
        "variant": variant,
        "score_dict": score_dict,
        "score_lightgbm": score_lightgbm,
        "pairs": [list(dictionary.pairs[p]) for p in model.chosen],
        "dictionary_worlds": f"{min(worlds)}-{max(worlds)}",
        "n_policies": n_policies,
        "seconds": round(time.perf_counter() - start, 3),
        "peak_rss_mb": family_risk.peak_rss_mb(),
        "version": insbench.__version__,
        **family_risk.stamp(),
    }


# --- criteria: the checks of step 1c on 1,000,000 policies ----------------------------------


def criteria_world(job: tuple[int, str, str, int, int]) -> dict[str, Any]:
    """Return the ``criteria`` line of ``(level, structure, setting, w, n_policies)``.

    The quantities of ``tests/test_acceptance.py`` and
    ``tests/test_acceptance_v04.py`` on a tuning world: ``frequency`` =
    ``sum(N) / sum(e)`` over the clean policies against
    ``frequency_target`` (``target_freq``; at a level with data defects the
    period truth ``sum(e lambda) / sum(e)``, spec §13.12), ``severity`` =
    ``sum(amount) / sum(N)`` against ``target_sev``, and at level 0 with the
    default severity the robust joint Wald p-value of `GammaGLM` fitted on the
    training part (D-179).
    """
    from insbench import make_task
    from insbench.baselines import GammaGLM, coefficient_recovery
    from insbench.config import DEFECT_KNOBS

    level, structure, setting, dgp_seed, n_policies = job
    start = time.perf_counter()
    task = make_task(
        level,
        n_policies=n_policies,
        dgp_seed=dgp_seed,
        seed=SAMPLE_SEED,
        overrides={"world_structure": structure, **SEVERITY_SETTINGS[setting]},
    )
    defects = any(float(task.knobs[name]) > 0.0 for name in DEFECT_KNOBS)
    data: Any = task.clean_data(task.data) if defects else task.data
    exposure = np.asarray(data.exposure, dtype=np.float64)
    total = math.fsum(exposure.tolist())
    claims = int(np.sum(data.claim_count))
    target = float(task.knobs["target_freq"])
    if defects:
        rate = np.asarray(task.truth(data)["lambda_true"], dtype=np.float64)
        target = math.fsum((exposure * rate).tolist()) / total
    row: dict[str, Any] = {
        "level": level,
        "structure": structure,
        "setting": setting,
        "dgp_seed": dgp_seed,
        "seed": SAMPLE_SEED,
        "n_policies": n_policies,
        "n_claims": claims,
        "frequency": claims / total,
        "frequency_target": target,
        "severity": float(np.sum(data.claims["amount"].to_numpy())) / claims,
        "severity_target": float(task.knobs["target_sev"]),
        "wald_p": None,
        "wald_df": None,
    }
    del data
    if level == 0 and setting == "default":
        train, _ = task.split("random", test_size=family_risk.TEST_SIZE)
        recovery = coefficient_recovery(task, GammaGLM().fit(train), target="severity")
        row["wald_p"], row["wald_df"] = float(recovery.p_value), int(recovery.df)
        del train, recovery
    del task
    gc.collect()
    row["seconds"] = round(time.perf_counter() - start, 3)
    row["peak_rss_mb"] = family_risk.peak_rss_mb()
    row["version"] = insbench.__version__
    return {**row, **family_risk.stamp()}


def criteria_settings(level: int) -> tuple[str, ...]:
    """Return the severity settings of `level`: all three at levels 0-2, else the default."""
    return tuple(SEVERITY_SETTINGS) if level in SEVERITY_LEVELS else ("default",)


# --- running --------------------------------------------------------------------------------


def read_lines(path: str) -> list[dict[str, Any]]:
    """Read the JSON lines of `path`; a missing file has none."""
    return family_risk.read_lines(path)


def _run(
    path: str,
    function: Callable[[Any], dict[str, Any]],
    jobs: Sequence[Any],
    workers: int,
    *,
    initializer: Callable[..., None] | None = None,
    initargs: tuple[Any, ...] = (),
    spawn: bool = False,
) -> int:
    """Append ``function(job)`` of every job to `path` (`family_risk.run_jobs`)."""
    results = family_risk.run_jobs(
        function, jobs, workers, initializer=initializer, initargs=initargs, spawn=spawn
    )
    return family_risk.append_lines(path, (line for _, line in results))


def _resumable(path: str, *, forms: bool = True) -> list[dict[str, Any]]:
    """Return the lines of `path`, refused if another family computed them (`check_stamp`)."""
    lines = read_lines(path)
    family_risk.check_stamp(path, lines, forms=forms)
    return lines


def run_measure(
    path: str,
    levels: Sequence[int],
    structures: Sequence[str],
    worlds: Sequence[int],
    workers: int,
    *,
    n_ref: int = N_REF,
    pass_number: int = 1,
) -> int:
    """Append the ``measure`` lines not yet in `path`; return how many were computed."""
    chosen = check_worlds("measure", worlds)
    if not 1 <= pass_number <= MAX_PASSES:
        raise ValueError(f"at most {MAX_PASSES} passes over the worlds 0-99 (D-174)")
    done = {
        (r["level"], r["structure"], r["dgp_seed"], r.get("n_ref"), r.get("pass"))
        for r in _resumable(path)
    }
    jobs = [
        (level, structure, w, n_ref, pass_number)
        for level in levels
        for structure in structures
        for w in chosen
        if (level, structure, w, n_ref, pass_number) not in done
    ]
    return _run(path, measure_world, jobs, workers)


def run_margin(
    path: str, worlds: Sequence[int], workers: int, *, level: int = 1, n_ref: int = N_REF
) -> int:
    """Append the ``margin`` lines not yet in `path`; return how many were computed."""
    chosen = check_worlds("margin", worlds)
    if level not in (1, 2, 3, 4):
        raise ValueError(f"the candidate rule runs at levels 1-4, got {level}")
    done = {(r.get("level", 1), r["dgp_seed"], r.get("n_ref")) for r in _resumable(path)}
    jobs = [(level, w, n_ref) for w in chosen if (level, w, n_ref) not in done]
    return _run(path, margin_world, jobs, workers)


def run_stepb(
    path: str,
    worlds: Sequence[int],
    workers: int,
    *,
    n_policies: int = N_POLICIES,
    dictionary_worlds: Sequence[int] = family_risk.DICTIONARY_WORLDS,
) -> int:
    """Append the ``stepb`` lines not yet in `path`; every variant runs in spawned processes.

    Failed jobs of the first variant do not stop the second; they are raised at the end.
    """
    check_flag()
    chosen = check_worlds("stepb", worlds)
    dictionary = check_worlds("stepb", dictionary_worlds)
    family_risk.check_task_worlds(chosen, dictionary)
    label = f"{min(dictionary)}-{max(dictionary)}"
    done = {
        (r["dgp_seed"], r["variant"], r.get("n_policies"), r.get("dictionary_worlds"))
        for r in _resumable(path, forms=False)
    }
    count = 0
    failures = []
    for variant in VARIANTS:
        jobs = [
            (w, variant, n_policies, dictionary)
            for w in chosen
            if (w, variant, n_policies, label) not in done
        ]
        try:
            count += _run(
                path,
                stepb_task,
                jobs,
                workers,
                initializer=_set_forms,
                initargs=(variant == "A+B",),
                spawn=True,
            )
        except RuntimeError as error:
            failures.append(f"variant {variant}: {error}")
    if failures:
        raise RuntimeError("; ".join(failures))
    return count


def run_criteria(
    path: str,
    levels: Sequence[int],
    structure: str,
    worlds: Sequence[int],
    workers: int,
    *,
    n_policies: int = CRITERIA_N_POLICIES,
) -> int:
    """Append the ``criteria`` lines not yet in `path`; return how many were computed."""
    chosen = check_worlds("criteria", worlds)
    done = {
        (r["level"], r["structure"], r["setting"], r["dgp_seed"], r["n_policies"])
        for r in _resumable(path)
    }
    jobs = [
        (level, structure, setting, w, n_policies)
        for level in levels
        for setting in criteria_settings(level)
        for w in chosen
        if (level, structure, setting, w, n_policies) not in done
    ]
    return _run(path, criteria_world, jobs, workers)


def run_forms(tool: str, argv: Sequence[str]) -> int:
    """Run ``benchmarks/<tool>.py`` with `argv` under step A + B; return its exit status.

    Sets ``inter._WIDE_FORMS`` in this process and, through `FORMS_VARIABLE`,
    in every worker process the tool spawns (they run this file as
    ``__mp_main__``); both are restored afterwards.

    Raises
    ------
    ValueError
        If the tool or its command is not in `FORMS_TOOLS`, the output file is
        not called ``forms_...``, or a level tool runs without ``--override
        world_structure=wide`` (the forms act on wide worlds only).
    """
    if tool not in FORMS_TOOLS:
        raise ValueError(f"forms runs {', '.join(FORMS_TOOLS)}, got {tool!r}")
    if len(argv) < 2 or argv[0] not in FORMS_TOOLS[tool]:
        raise ValueError(f"forms {tool} takes {' or '.join(FORMS_TOOLS[tool])}, then a file name")
    if not Path(argv[1]).name.startswith(FORMS_PREFIX):
        raise ValueError(
            f"{argv[1]}: a file computed with the forms of step B must be called "
            f"{FORMS_PREFIX}...; its lines do not say so"
        )
    if tool not in ("family_risk", "wide_tuning") and "world_structure=wide" not in argv:
        raise ValueError(f"forms {tool} needs --override world_structure=wide")
    check_flag()
    before, environment = inter_module._WIDE_FORMS, os.environ.get(FORMS_VARIABLE)
    os.environ[FORMS_VARIABLE] = "1"
    _set_forms(True)
    try:
        run = main if tool == "wide_tuning" else importlib.import_module(tool).main
        return int(run(list(argv)))
    finally:
        _set_forms(before)
        if environment is None:
            del os.environ[FORMS_VARIABLE]
        else:
            os.environ[FORMS_VARIABLE] = environment


# --- summary --------------------------------------------------------------------------------


def _number(value: float | None, digits: int = 3) -> str:
    if value is None or not math.isfinite(value):
        return "—"
    if abs(value) >= 1000 or (value != 0 and abs(value) < 10 ** (-digits)):
        return f"{value:.3g}"
    return f"{value:.{digits}f}"


def _latest(
    rows: Iterable[Mapping[str, Any]], key: Callable[[Mapping[str, Any]], Any]
) -> dict[Any, Mapping[str, Any]]:
    out: dict[Any, Mapping[str, Any]] = {}
    for row in rows:
        out[key(row)] = row
    return out


def realism_verdicts(rows: Sequence[Mapping[str, Any]], level: int) -> dict[str, Any] | None:
    """Return R1-R3 of `level` from ``measure`` lines (spec §14.2.11, step 2).

    The narrow bounds are the largest values over the narrow worlds that
    built; the shares are over the wide worlds that built (``world_errors``
    counts the others). ``complete`` says whether the worlds 0-99 of both
    structures were measured on a reference sample of `N_REF`. ``None``
    without lines of both structures.
    """
    narrow = [r for r in rows if r["level"] == level and r["structure"] == "narrow"]
    wide = [r for r in rows if r["level"] == level and r["structure"] == "wide"]
    measured = [{r["dgp_seed"] for r in group} for group in (narrow, wide)]
    errors = sum(r["world_error"] is not None for r in wide)
    protocol = all(r.get("n_ref", N_REF) == N_REF for r in (*narrow, *wide))
    narrow = [r for r in narrow if r["world_error"] is None]
    wide = [r for r in wide if r["world_error"] is None]
    if not narrow or not wide:
        return None
    r1: dict[str, float] = {}
    for name in TRUTH_FEATURES:
        bound = max(float(r["relativity"][name]) for r in narrow)
        r1[name] = float(np.mean([float(r["relativity"][name]) <= bound for r in wide]))
    largest = max(float(r["lambda_max"]) for r in narrow)
    r2 = float(np.mean([float(r["lambda_max"]) <= largest for r in wide]))
    r3 = {
        name: float(np.mean([float(r["core_range"][name]) >= R3_FLOOR for r in wide]))
        for name in CORE_FEATURES
    }
    failing = [name for name, share in r1.items() if share < SHARE]
    holds = not failing and r2 >= SHARE and all(share >= SHARE for share in r3.values())
    return {
        "r1": r1,
        "r1_failing": failing,
        "r2": r2,
        "r3": r3,
        "holds": holds,
        "n": len(wide),
        "n_narrow": len(narrow),
        "world_errors": errors,
        "complete": protocol and all(worlds >= set(TUNING_WORLDS) for worlds in measured),
    }


def step_b_rule(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Return ``A(step A)``, ``A(step A + B)``, the difference and the verdict, or None.

    ``A`` is the mean of ``score_dict - score_lightgbm`` over the worlds both
    variants have (spec §14.2.6); the verdict leaves out the second condition
    (no level criterion of step 1c broken), which the level tools decide.
    """
    latest = _latest(rows, lambda r: (r["dgp_seed"], r["variant"]))
    worlds = sorted({w for w, v in latest if v == "A"} & {w for w, v in latest if v == "A+B"})
    if not worlds:
        return None
    means = {
        variant: float(
            np.mean(
                [
                    float(latest[(w, variant)]["score_dict"])
                    - float(latest[(w, variant)]["score_lightgbm"])
                    for w in worlds
                ]
            )
        )
        for variant in VARIANTS
    }
    difference = means["A"] - means["A+B"]
    return {
        "worlds": worlds,
        "a": means["A"],
        "a_b": means["A+B"],
        "difference": difference,
        "adopted": difference >= STEP_B_MARGIN,
    }


# --- step 1c: the level criteria from the files of the level tools --------------------------


class Check(NamedTuple):
    """One criterion of step 1c at a level: its verdict (None: not measured) and the numbers."""

    level: int
    name: str
    holds: bool | None
    text: str


def judge(
    level: int,
    name: str,
    results: Mapping[int, bool],
    wanted: Iterable[int],
    detail: str = "",
    *,
    allowed: int = 0,
    partial: bool = False,
) -> Check:
    """Return the verdict of a criterion checked world by world.

    Parameters
    ----------
    level : int
    name : str
        The criterion.
    results : mapping
        ``dgp_seed -> whether the world meets it``.
    wanted : iterable of int
        The worlds the criterion asks for.
    detail : str
        Numbers for the table.
    allowed : int, default 0
        Worlds that may fail (2 for "at least 18 of 20").
    partial : bool, default False
        Judge the worlds present (a rehearsal).

    Returns
    -------
    Check
        False as soon as more than `allowed` worlds fail; True if every wanted
        world is there and at most `allowed` fail; None otherwise.
    """
    worlds = tuple(wanted)
    present = [w for w in worlds if w in results]
    failing = [w for w in present if not results[w]]
    holds: bool | None
    if len(failing) > allowed:
        holds = False
    elif present and (partial or len(present) == len(worlds)):
        holds = True
    else:
        holds = None
    text = f"{len(present) - len(failing)} of {len(present)} worlds"
    if len(present) < len(worlds):
        text += f" ({len(present)} of the {len(worlds)} measured)"
    if failing:
        text += f"; failing: {family_risk._ranges(failing)}"
    return Check(level, name, holds, f"{text}; {detail}" if detail and present else text)


def _span(values: Iterable[float], digits: int = 4) -> str:
    """Return ``smallest .. largest`` of the finite `values`."""
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return "no finite value"
    return f"{min(finite):.{digits}g} .. {max(finite):.{digits}g}"


def _score(row: Mapping[str, Any], name: str) -> float:
    value = row.get(name)
    return math.nan if value is None else float(value)


def score_checks(level: int, rows: Iterable[Mapping[str, Any]], partial: bool) -> list[Check]:
    """Return the criteria of `level` that ``score_table.py`` measures, under ``"wide"``.

    §9 at levels 0-2 (the ceilings on worlds 0-99, `PoissonGLM` and its Wald
    p-value on 0-19), L3.1-L3.3 of §12.12 with the tuning rule of D-098
    (§12.7, steps 1 and 2) at level 3, the `Oracle` check on both splits (A3)
    at level 4. Lines of another sample seed or with other overrides do not
    count.
    """
    import score_table as tool

    ceilings: dict[int, Mapping[str, Any]] = {}
    models: dict[int, Mapping[str, Any]] = {}
    for row in rows:
        if (
            row["level"] != level
            or row["seed"] != SAMPLE_SEED
            or family_risk.structure_of(row) != "wide"
        ):
            continue
        ceilings[row["dgp_seed"]] = row
        if row["models"]:
            models[row["dgp_seed"]] = row

    def over(
        chosen: Mapping[int, Mapping[str, Any]],
        name: str,
        wanted: Iterable[int],
        value: Callable[[Mapping[str, Any]], float],
        limit: float,
        *,
        strict: bool = False,
        allowed: int = 0,
        digits: int = 4,
    ) -> Check:
        values = {w: value(chosen[w]) for w in wanted if w in chosen}
        met = {w: (v > limit if strict else v >= limit) for w, v in values.items()}
        return judge(
            level,
            name,
            met,
            wanted,
            _span(values.values(), digits),
            allowed=allowed,
            partial=partial,
        )

    def additive(row: Mapping[str, Any]) -> float:
        return float(row["additive_ceiling"])

    if level == 0:
        shortfall = {w: 1.0 - float(r["linear_ceiling"]) for w, r in ceilings.items()}
        return [
            judge(
                0,
                "linear ceiling >= 1 - 1e-6",
                {
                    w: float(r["linear_ceiling"]) >= tool.MIN_LINEAR_CEILING
                    for w, r in ceilings.items()
                },
                CEILING_WORLDS,
                f"1 - ceiling {_span(shortfall.values(), 2)}",
                partial=partial,
            ),
            over(
                models,
                f"PoissonGLM Score >= {tool.MIN_GLM_SCORE}",
                MODEL_WORLDS,
                lambda r: _score(r, "PoissonGLM"),
                tool.MIN_GLM_SCORE,
            ),
            over(
                models,
                f"frequency Wald p >= {tool.MIN_WALD_P}",
                MODEL_WORLDS,
                lambda r: _score(r, "wald_p"),
                tool.MIN_WALD_P,
                digits=3,
            ),
        ]
    if level == 1:
        return [
            over(
                ceilings,
                f"additive ceiling >= {tool.MIN_ADDITIVE_CEILING}",
                CEILING_WORLDS,
                additive,
                tool.MIN_ADDITIVE_CEILING,
                digits=6,
            ),
            over(
                ceilings,
                f"additive - linear >= {tool.MIN_STRUCTURE_MARGIN}",
                CEILING_WORLDS,
                lambda r: additive(r) - float(r["linear_ceiling"]),
                tool.MIN_STRUCTURE_MARGIN,
            ),
        ]
    if level == 2:
        return [
            over(
                ceilings,
                f"1 - additive >= {tool.MIN_STRUCTURE_MARGIN}",
                CEILING_WORLDS,
                lambda r: 1.0 - additive(r),
                tool.MIN_STRUCTURE_MARGIN,
            )
        ]
    if level == 3:

        def gap(other: str) -> Callable[[Mapping[str, Any]], float]:
            return lambda r: _score(r, "PoissonGLMM") - _score(r, other)

        slack = tool.L3_WORLDS - tool.L3_MIN_WINS
        l31 = over(
            models,
            f"L3.1 PoissonGLMM > PoissonGLM in >= {tool.L3_MIN_WINS} of {tool.L3_WORLDS}",
            MODEL_WORLDS,
            gap("PoissonGLM"),
            0.0,
            strict=True,
            allowed=slack,
        )
        l32 = over(
            models,
            f"L3.2 PoissonGLMM - {tool.NOHC} >= {tool.TUNING_MIN_L32_GAP} (tuning, §12.7 step 2)",
            MODEL_WORLDS,
            gap(tool.NOHC),
            tool.TUNING_MIN_L32_GAP,
        )
        sums = over(
            ceilings,
            f"L3.3 hc share sum >= {tool.TUNING_MIN_HC_SHARE} (tuning, D-098; the criterion asks "
            f"{tool.MIN_HC_SHARE})",
            CEILING_WORLDS,
            lambda r: float(tool._hc_share(dict(r))),
            tool.TUNING_MIN_HC_SHARE,
        )
        checks = [l31, l32, sums]
        chosen = [ceilings[w] for w in CEILING_WORLDS if w in ceilings]
        medians = {
            name: statistics.median(float(r["shares"][name]) for r in chosen)
            if chosen
            else math.nan
            for name in tool.HC_COLUMNS
        }
        complete = bool(chosen) and (partial or len(chosen) == len(CEILING_WORLDS))
        checks.append(
            Check(
                3,
                f"L3.3 median of each hc share >= {tool.TUNING_MIN_MEDIAN_SHARE} (tuning, D-098)",
                min(medians.values()) >= tool.TUNING_MIN_MEDIAN_SHARE if complete else None,
                ", ".join(f"{name} {value:.4f}" for name, value in medians.items())
                + f" over {len(chosen)} worlds",
            )
        )
        return checks
    return [
        judge(
            4,
            "A3: Oracle Score exactly 1 on both observed splits",
            {w: bool(r["level4"]["oracle_ok"]) for w, r in models.items()},
            MODEL_WORLDS,
            partial=partial,
        )
    ]


def drift_checks(level: int, rows: Sequence[Mapping[str, Any]], partial: bool) -> list[Check]:
    """Return the drift criterion of `level` 0-3 as its tuning rule measures it (spec §12.12).

    Per setting F, S and P under ``"wide"``: the criterion (every model scores
    lower out of time in worlds 0-19), the screen (both proxies at least 0.02
    in worlds 0-99) and the confirmation (every margin at least 4 sd of the
    noise runs, ``dgp_seed`` 0 with seeds 1-20); and the `Oracle` check.
    """
    import drift_table as tool

    checks: list[Check] = []
    world_key = tool.sampling_key(SAMPLE_SEED)
    oracle: dict[int, bool] = {}
    for setting in tool.SETTINGS:
        overrides = tool.overrides_key(tool.setting_overrides(setting, WIDE))
        chosen = [
            r
            for r in rows
            if r["level"] == level
            and r["setting"] == setting
            and r["overrides"] == overrides
            and r["level_trend_override"] is None
        ]
        full = {
            r["dgp_seed"]: r
            for r in chosen
            if r["sampling"] == world_key and r["mode"] == "full" and r["seed"] == SAMPLE_SEED
        }
        proxies = {
            r["dgp_seed"]: r
            for r in chosen
            if r["sampling"] == world_key and r["seed"] == SAMPLE_SEED
        }
        for w, r in full.items():
            oracle[w] = oracle.get(w, True) and bool(r["oracle_ok"])
        margins = [float(e["margin"]) for r in full.values() for e in r["results"].values()]
        checks.append(
            judge(
                level,
                f"drift {setting}: Score(out_of_time) < Score(random) for every model",
                {w: not r["failures"] for w, r in full.items()},
                MODEL_WORLDS,
                f"margin {_span(margins, 3)}",
                partial=partial,
            )
        )
        smallest = {
            w: min(
                tool._ordered(float(r["results"]["Null"]["margin"])),
                tool._ordered(float(r["frozen_oracle"]["margin"])),
            )
            for w, r in proxies.items()
        }
        checks.append(
            judge(
                level,
                f"drift {setting}: both proxies >= {tool.SCREEN_MARGIN:g} (tuning rule, step 2)",
                {w: v >= tool.SCREEN_MARGIN for w, v in smallest.items()},
                CEILING_WORLDS,
                f"smaller proxy {_span(smallest.values(), 3)}",
                partial=partial,
            )
        )
        noise = [
            r
            for r in chosen
            if r["sampling"] == tool.SEED_RANGE
            and r["mode"] == "full"
            and r["dgp_seed"] == tool.NOISE_DGP_SEED
            and r["seed"] in tool.NOISE_SEEDS
        ]
        noise = list({r["seed"]: r for r in noise}.values())
        estimates = {key[-1]: sd for key, (sd, _) in tool.noise_estimates(noise).items()}
        ratios: dict[int, float] = {}
        for w, r in full.items():
            # A failed noise fit gives a NaN sd: no ratio (min would skip a NaN), so no verdict.
            if all(estimates.get(name, math.nan) > 0 for name in r["results"]):
                ratios[w] = min(
                    tool._ordered(float(e["margin"])) / estimates[name]
                    for name, e in r["results"].items()
                )
        enough = partial or len(noise) == len(tool.NOISE_SEEDS)
        checks.append(
            judge(
                level,
                f"drift {setting}: margin >= {tool.CONFIRMATION_SDS:g} sd for every model "
                "(tuning rule, step 3)",
                {w: v >= tool.CONFIRMATION_SDS for w, v in ratios.items()} if enough else {},
                MODEL_WORLDS,
                f"margin / sd {_span(ratios.values(), 3)}; {len(noise)} noise runs",
                partial=partial,
            )
        )
    checks.append(
        judge(
            level,
            "Oracle Score 1 on both splits of every drift task",
            oracle,
            MODEL_WORLDS,
            partial=partial,
        )
    )
    return checks


def preset_candidate() -> int:
    """Return the candidate of ``level4_tuning.py`` that is the level-4 preset.

    The tool replaces ``missing_rate`` and ``error_rate`` of the preset by those of
    a candidate, so only this one measures the level as the suite uses it (D-140
    confirmed candidate 7; candidate 0 is where that tuning started).

    Raises
    ------
    ValueError
        If no candidate has the rates of the preset.
    """
    import level4_tuning as tool

    knobs = resolve_knobs(tool.LEVEL)
    rates = (float(knobs.missing_rate), float(knobs.error_rate))
    for j in range(tool.N_CANDIDATES):
        if tool.candidate_rates(j) == rates:
            return j
    raise ValueError(f"no candidate of level4_tuning.py has the rates {rates} of the preset")


def level4_checks(lines: Sequence[Mapping[str, Any]], partial: bool) -> list[Check]:
    """Return the level-4 chain L4.1-L4.3 as the tuning rule of D-140 measures it.

    The lines of ``level4_tuning.py screen`` and ``confirm`` for the preset
    (`preset_candidate`) with ``--override world_structure=wide``: its own
    verdicts on complete files; with `partial`, the worlds present. Lines of
    another candidate do not count, and the text says so. L4.1 and L4.3 (c)
    are measured on both split kinds, which covers the cell `L4T`.
    """
    import level4_tuning as tool

    preset = preset_candidate()
    latest = {tool._key(line): line for line in lines}.values()
    mine = [line for line in latest if json.loads(line.get("overrides", "{}")) == WIDE]
    screen = [line for line in mine if line["stage"] == "screen" and line["candidate"] == preset]
    confirm = [line for line in mine if line["stage"] == "confirm"]
    observed = [line for line in confirm if line["candidate"] == preset]
    twins = [line for line in confirm if line["version"] == tool.CLEAN]
    others = sorted({line["candidate"] for line in mine} - {preset, None})
    ignored = (
        f"; lines of candidate {', '.join(map(str, others))} ignored (the preset is {preset})"
        if others
        else ""
    )
    name = "L4.3 (a)-(d) and the realised defect shares (tuning rule D-140, screen)"
    passes = {line["dgp_seed"]: bool(line["passes"]) for line in screen}
    shares = _span(line["hc_share"] for line in screen)
    structure = _span(line["one_minus_additive"] for line in screen)
    checks = [
        judge(
            4,
            name,
            passes,
            CEILING_WORLDS,
            f"hc share sum {shares}, 1 - additive {structure}",
            partial=partial,
        )
    ]
    if screen and not partial:
        _, verdict = tool.screen_section(preset, screen)
        checks = [checks[0]._replace(holds=verdict)]
    name = "L4.1 and L4.2 with every drop >= 4 sd (tuning rule D-140, confirm)"
    checks = [check._replace(text=check.text + ignored) for check in checks]
    if not observed:
        return [*checks, Check(4, name, None, "not measured" + ignored)]
    text, verdict = tool.confirm_section(preset, observed, twins)
    ratios = [line for line in text if line.startswith("| ")][1:]
    detail = "; ".join(
        f"{cells[0]} {cells[2]}, smallest ratio {cells[3]}"
        for cells in ([c.strip() for c in line.strip("| ").split(" | ")] for line in ratios)
        if not cells[0].startswith("---")
    )
    if partial and verdict is None:
        ok = all("error" not in line and line["prediction_ok"] for line in observed)
        verdict = ok
        detail = f"rehearsal: every fit succeeds: {ok} (the 4-sd rule needs all runs); {detail}"
    return [*checks, Check(4, name, verdict, detail + ignored)]


def criteria_checks(level: int, rows: Iterable[Mapping[str, Any]], partial: bool) -> list[Check]:
    """Return the 1,000,000-policy criteria of `level` from the lines of ``criteria``."""
    chosen = [
        r
        for r in rows
        if r["level"] == level
        and r["structure"] == "wide"
        and (partial or r["n_policies"] == CRITERIA_N_POLICIES)
    ]
    checks = []
    default = {r["dgp_seed"]: r for r in chosen if r["setting"] == "default"}
    off = {w: r["frequency"] / r["frequency_target"] - 1.0 for w, r in default.items()}
    against = "the period truth" if level == 4 else "target_freq"
    checks.append(
        judge(
            level,
            f"sum(N) / sum(e) within {FREQUENCY_TOLERANCE:.0%} of {against}",
            {w: abs(v) <= FREQUENCY_TOLERANCE for w, v in off.items()},
            MODEL_WORLDS,
            f"relative {_span(off.values(), 3)}",
            partial=partial,
        )
    )
    if level in SEVERITY_LEVELS:
        for setting in SEVERITY_SETTINGS:
            off = {
                r["dgp_seed"]: r["severity"] / r["severity_target"] - 1.0
                for r in chosen
                if r["setting"] == setting
            }
            checks.append(
                judge(
                    level,
                    f"mean severity within {SEVERITY_TOLERANCE:.0%} of target_sev ({setting})",
                    {w: abs(v) <= SEVERITY_TOLERANCE for w, v in off.items()},
                    MODEL_WORLDS,
                    f"relative {_span(off.values(), 3)}",
                    partial=partial,
                )
            )
    if level == 0:
        p_values = {w: float(r["wald_p"]) for w, r in default.items() if r["wald_p"] is not None}
        checks.append(
            judge(
                0,
                "severity Wald p >= 0.001 (D-179)",
                {w: p >= 0.001 for w, p in p_values.items()},
                MODEL_WORLDS,
                _span(p_values.values(), 3),
                partial=partial,
            )
        )
    return checks


def level_checks(
    scores: Sequence[Mapping[str, Any]],
    drift: Sequence[Mapping[str, Any]],
    level4: Sequence[Mapping[str, Any]],
    criteria: Sequence[Mapping[str, Any]],
    *,
    partial: bool = False,
) -> dict[int, list[Check]]:
    """Return every criterion of step 1c per level, under ``"wide"``, from the tools' lines."""
    checks: dict[int, list[Check]] = {}
    for level in LEVELS:
        checks[level] = score_checks(level, scores, partial)
        checks[level] += (
            level4_checks(level4, partial) if level == 4 else drift_checks(level, drift, partial)
        )
        checks[level] += criteria_checks(level, criteria, partial)
    return checks


def level_verdict(checks: Sequence[Check]) -> tuple[bool | None, str]:
    """Return whether the criteria of a level hold, and a short text for the table."""
    failing = [c.name for c in checks if c.holds is False]
    missing = [c.name for c in checks if c.holds is None]
    if failing:
        return False, f"FAIL: {'; '.join(failing)}"
    if missing:
        return None, f"open: {len(missing)} of {len(checks)} not (fully) measured"
    return True, f"hold ({len(checks)} of {len(checks)})"


def summary(
    measure_path: str,
    margin_path: str,
    stepb_path: str,
    *,
    scores: Sequence[str] = (),
    drift: Sequence[str] = (),
    level4: Sequence[str] = (),
    criteria: Sequence[str] = (),
    forms_scores: Sequence[str] = (),
    forms_drift: Sequence[str] = (),
    forms_level4: Sequence[str] = (),
    forms_criteria: Sequence[str] = (),
    partial: bool = False,
) -> str:
    """Return the tables of spec §14.2.12 with the verdicts of steps 1-4 of §14.2.11.

    Parameters
    ----------
    measure_path, margin_path, stepb_path : str
        Output files of ``measure``, ``margin`` and ``stepb``.
    scores, drift, level4, criteria : sequence of str
        Output files of ``score_table.py``, ``drift_table.py``,
        ``level4_tuning.py`` and ``criteria`` under ``"wide"``; those of the
        narrow structure may be among them (they enter ``S_ref`` only). If
        step B was adopted, the tables of the final family come from the
        ``forms_...`` files here, `measure_path` included; then every file
        with wide lines must be one, except `margin_path` (the candidate rule
        does not read the forms) and `stepb_path`.
    forms_scores, forms_drift, forms_level4, forms_criteria : sequence of str
        The same with step A + B (the ``forms_...`` files of ``forms``), for
        the second condition of the step-B rule.
    partial : bool, default False
        Judge the worlds and sizes present: a rehearsal, whose verdicts are
        no record. Otherwise an incomplete input leaves its verdict open.

    Raises
    ------
    ValueError
        If a file is missing, or files of step A and of step A + B are mixed.
    """
    plain = [measure_path, *scores, *drift, *level4, *criteria]
    formed = [*forms_scores, *forms_drift, *forms_level4, *forms_criteria]
    for path in [*plain, margin_path, stepb_path, *formed]:
        if not Path(path).is_file():
            raise ValueError(f"{path}: no such file")
    final = _is_formed(measure_path)  # the summary of step A + B alone
    if final and formed:
        raise ValueError(
            f"{measure_path} makes this the summary of step A + B alone: give its files to the "
            "plain options and leave out --forms-..."
        )
    for path in plain:
        if _is_formed(path) != final and (_is_formed(path) or _has_wide_lines(path)):
            raise ValueError(
                f"{path}: step A and step A + B are mixed; next to a plain measure file the "
                f"{FORMS_PREFIX}... files go to the --forms-... options"
            )
    for path in formed:
        if not _is_formed(path):
            raise ValueError(f"{path}: only {FORMS_PREFIX}... files go to the --forms-... options")

    def read_all(paths: Sequence[str]) -> list[dict[str, Any]]:
        return [line for path in paths for line in read_lines(path)]

    all_rows = read_lines(measure_path)
    margins = list(
        _latest(read_lines(margin_path), lambda r: (r.get("level", 1), r["dgp_seed"])).values()
    )
    stepb_rows = read_lines(stepb_path)
    score_rows, criteria_rows = read_all(scores), read_all(criteria)
    passes = sorted({int(r.get("pass", 1)) for r in all_rows})
    last_pass = passes[-1] if passes else 1
    rows = list(
        _latest(
            (r for r in all_rows if int(r.get("pass", 1)) == last_pass),
            lambda r: (r["level"], r["structure"], r["dgp_seed"]),
        ).values()
    )
    out = _measurement_lines(rows, margins, last_pass)

    checks = level_checks(
        score_rows, read_all(drift), read_all(level4), criteria_rows, partial=partial
    )
    out += ["", "## Realism checks and candidate levels (steps 2-4)", ""]
    out.append(
        "| Level | R1: features failing (share) | R2: share within | R3 `driver_age` / "
        "`bonus_malus` share | Criteria of step 1c | Pass | Candidate level |"
    )
    out.append("| --- | --- | --- | --- | --- | --- | --- |")
    candidates: dict[int, bool | None] = {}
    details = []
    for level in LEVELS:
        realistic = realism_verdicts(rows, level)
        met, text = level_verdict(checks[level])
        if realistic is None:
            candidates[level] = False if met is False else None
            out.append(
                f"| {level} | — | — | — | {text} | {last_pass} | {_yes(candidates[level])} |"
            )
            continue
        complete = partial or realistic["complete"]
        r1 = ", ".join(f"{f} ({realistic['r1'][f]:.2f})" for f in realistic["r1_failing"]) or "none"
        r3 = " / ".join(f"{realistic['r3'][name]:.2f}" for name in CORE_FEATURES)
        verdict = (realistic["holds"] if complete else None, met)
        candidates[level] = False if False in verdict else None if None in verdict else True
        errors = realistic["world_errors"]
        note = f"; `WorldError` in {errors} wide worlds (W5 asks for none)" if errors else ""
        out.append(
            f"| {level} | {r1} | {realistic['r2']:.2f} | {r3} | {text} | {last_pass} | "
            f"{_yes(candidates[level])}{note} |"
        )
        shares = ", ".join(f"{name} {share:.2f}" for name, share in realistic["r1"].items())
        details.append(
            f"- level {level}: R1 {_word(not realistic['r1_failing'], complete)} (share of the "
            f"{realistic['n']} wide worlds within the largest ratio of the {realistic['n_narrow']} "
            f"narrow worlds: {shares}; limit {SHARE}); R2 "
            f"{_word(realistic['r2'] >= SHARE, complete)} ({realistic['r2']:.2f}); R3 "
            f"{_word(all(v >= SHARE for v in realistic['r3'].values()), complete)} ({r3}; range "
            f">= {R3_FLOOR})"
        )
    out += ["", *details] if details else []
    levels = [level for level in LEVELS if candidates[level]]
    open_levels = [level for level in LEVELS if candidates[level] is None]
    out += ["", f"- candidate levels: {', '.join(map(str, levels)) or 'none'}"]
    if open_levels:
        out[-1] += f"; open: {', '.join(map(str, open_levels))}"
    both = (candidates[0], candidates[2])
    if False in both:
        rule = (
            "FIRES if this is the last pass: levels 0 and 2 are not both candidate levels"
            if last_pass < MAX_PASSES
            else "FIRES: levels 0 and 2 are not both candidate levels"
        )
    else:
        rule = "open" if None in both else "does not fire (levels 0 and 2 are candidate levels)"
    out.append(f"- no-go rule (spec §14.2.11, step 4): {rule}")
    out += ["", "## Criteria of step 1c", "", *_check_table(checks)]
    if score_rows:
        out += ["", "## S_ref (spec §14.3.4)", "", family_risk.s_ref_table(score_rows)]

    formed_checks = None
    if formed:
        formed_checks = level_checks(
            read_all(forms_scores),
            read_all(forms_drift),
            read_all(forms_level4),
            read_all(forms_criteria),
            partial=partial,
        )
        out += ["", "## Criteria of step 1c with step A + B", "", *_check_table(formed_checks)]
    out += ["", *_step_b_lines(stepb_rows, checks, formed_checks, partial)]
    if final:
        out += [
            "",
            f"**step A + B**: every table above but the last is from {FORMS_PREFIX}... files.",
        ]
    keys = {r.get("constants") for r in [*rows, *margins, *stepb_rows, *criteria_rows]}
    if len(keys) > 1:
        out += ["", f"**mixed constants**: {len(keys)} sets of constants of §14.2.10 in the files."]
    if partial:
        out += ["", "**rehearsal** (`--partial`): the verdicts above are not a record."]
    return "\n".join(out)


def _is_formed(path: str) -> bool:
    """Return whether `path` is named as a file of ``forms`` (step A + B)."""
    return Path(path).name.startswith(FORMS_PREFIX)


def _has_wide_lines(path: str) -> bool:
    """Return whether a file of any of the tools has a line of a wide world."""
    for line in read_lines(path):
        overrides = line.get("overrides") or {}
        if isinstance(overrides, str):
            overrides = json.loads(overrides)
        if "wide" in (line.get("structure"), overrides.get("world_structure")):
            return True
    return False


def _word(holds: bool, complete: bool) -> str:
    return ("holds" if holds else "FAILS") if complete else "open (incomplete)"


def _yes(value: bool | None) -> str:
    return {True: "yes", False: "no", None: "open"}[value]


def _check_table(checks: Mapping[int, Sequence[Check]]) -> list[str]:
    """Return the table of every criterion of step 1c with its verdict."""
    out = ["| Level | Criterion | Verdict | Numbers |", "| --- | --- | --- | --- |"]
    for level in LEVELS:
        for check in checks[level]:
            word = {True: "holds", False: "FAILS", None: "open"}[check.holds]
            out.append(f"| {level} | {check.name} | {word} | {check.text} |")
    return out


def _step_b_lines(
    rows: Sequence[Mapping[str, Any]],
    checks: Mapping[int, Sequence[Check]],
    formed: Mapping[int, Sequence[Check]] | None,
    partial: bool,
) -> list[str]:
    """Return the table of the step-B rule with both of its conditions (spec §14.2.6)."""
    out = [
        "## Step-B rule",
        "",
        f"| Step-B rule (level {STEP_B_LEVEL}, worlds) | A(step A) | A(step A + B) | "
        "Difference | Step B adopted |",
        "| --- | --- | --- | --- | --- |",
    ]
    rule = step_b_rule(rows)
    if rule is None:
        return [*out, "| — | — | — | — | — |"]
    wanted = f"{family_risk.DICTIONARY_WORLDS.start}-{family_risk.DICTIONARY_WORLDS.stop - 1}"
    protocol = rule["worlds"] == list(STEP_B_WORLDS) and all(
        r.get("n_policies") == N_POLICIES and r.get("dictionary_worlds") == wanted
        for r in rows
        if r["dgp_seed"] in rule["worlds"]
    )
    notes = []
    if not (protocol or partial):
        adopted = "open (not the protocol: worlds 0-9, 200,000 policies, dictionary 20-99)"
    elif not rule["adopted"]:
        adopted = "no"
    elif formed is None:
        adopted = "open: condition 1 holds; condition 2 needs the level tools with `forms`"
    else:
        broken, unknown = [], []
        for level in LEVELS:
            after = {c.name: c.holds for c in formed[level]}
            for check in checks[level]:
                if check.holds is None or (check.holds and after.get(check.name) is None):
                    unknown.append(f"level {level}: {check.name}")
                elif check.holds and after[check.name] is False:
                    broken.append(f"level {level}: {check.name}")
        adopted = "no" if broken else "open" if unknown else "yes"
        if broken:
            notes.append(f"- criteria that step A meets and step A + B breaks: {'; '.join(broken)}")
        if unknown:
            notes.append(f"- not measured for both variants: {'; '.join(unknown)}")
    out.append(
        f"| {family_risk._ranges(rule['worlds'])} ({len(rule['worlds'])}) | {rule['a']:.4f} | "
        f"{rule['a_b']:.4f} | {rule['difference']:.4f} (margin {STEP_B_MARGIN}) | {adopted} |"
    )
    return [*out, "", *notes] if notes else out


def _margin_cell(
    level: int, rows: Sequence[Mapping[str, Any]], margins: Sequence[Mapping[str, Any]]
) -> str:
    """Return the margin of the candidate rule at `level`.

    ``margin`` runs at level 1; the candidate search reads the same streams and
    the same nine features at every level with ``w_nonlin > 0``, so the value
    also holds at a level whose accepted candidates and shares are those of
    level 1 in every world measured at both.
    """
    accepted = {
        n: {
            r["dgp_seed"]: (r["candidate"], r["nonlinear_share"])
            for r in rows
            if r["level"] == n and r["structure"] == "wide" and r["world_error"] is None
        }
        for n in (1, level)
    }
    if not any(candidate is not None for candidate, _ in accepted[level].values()):
        return "n/a (no smooth component)"
    for source in dict.fromkeys((level, 1)):
        values = [m for m in margins if m.get("level", 1) == source and m["margin"] is not None]
        both = accepted[1].keys() & accepted[level].keys()
        same = source == level or (both and all(accepted[1][w] == accepted[level][w] for w in both))
        if values and same:
            text = _number(min(m["margin"] for m in values), 6)
            worlds = family_risk._ranges(sorted(m["dgp_seed"] for m in values))
            return f"{text} ({worlds}{'' if source == level else ', as level 1'})"
    return "—"


def _measurement_lines(
    rows: Sequence[Mapping[str, Any]], margins: Sequence[Mapping[str, Any]], last_pass: int
) -> list[str]:
    """Return the first table of spec §14.2.12 and the two limits it is read against."""
    out = [f"## Measurements (pass {last_pass} of at most {MAX_PASSES})", ""]
    out.append(
        "| Level | Structure | Largest condition number (freq / sev / drift; all fits) | "
        "`WorldError` (of N) | Candidate: share c = 0 / largest c | Margin (worlds) | "
        "`corr_log_lambda_log_mu` P5 / median / P95 | Build time median (s) |"
    )
    out.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    largest_overall = 0.0
    for level in LEVELS:
        for structure in STRUCTURES:
            group = [r for r in rows if r["level"] == level and r["structure"] == structure]
            if not group:
                continue
            built = [r for r in group if r["world_error"] is None]
            parts = []
            for key in ("frequency", "severity", "drift"):
                values = [r["condition"][key] for r in built if r["condition"][key] is not None]
                parts.append(_number(max(values), 1) if values else "—")
            every = [r["condition_all"] for r in built if r.get("condition_all") is not None]
            largest_overall = max([largest_overall, *every])
            conditions = " / ".join(parts) + f"; {_number(max(every), 1) if every else '—'}"
            errors = f"{len(group) - len(built)} (of {len(group)})"
            drift_errors = sum(r.get("drift_world_error") is not None for r in group)
            if drift_errors:
                errors += f"; drift world of setting F: {drift_errors}"
            if structure == "narrow":
                candidate_cell, margin_cell = "n/a", "n/a"
            else:
                candidates = [r["candidate"] for r in built if r["candidate"] is not None]
                candidate_cell = (
                    f"{np.mean([c == 0 for c in candidates]):.2f} / {max(candidates)}"
                    if candidates
                    else "n/a (no smooth component)"
                )
                margin_cell = _margin_cell(level, rows, margins)
            corr = [float(r["corr_log_lambda_log_mu"]) for r in built]
            corr_cell = (
                " / ".join(_number(float(np.percentile(corr, q))) for q in (5, 50, 95))
                if corr
                else "—"
            )
            seconds = statistics.median(float(r["seconds"]) for r in group)
            out.append(
                f"| {level} | {structure} | {conditions} | {errors} | {candidate_cell} | "
                f"{margin_cell} | {corr_cell} | {_number(seconds, 2)} |"
            )
    out.append("")
    out.append(
        f"Largest condition number over all fits: {_number(largest_overall, 1)} "
        f"(limit {MAX_CONDITION:g}: {'below' if largest_overall < MAX_CONDITION else 'NOT below'})."
    )
    margin_values = [m["margin"] for m in margins if m["margin"] is not None]
    if margin_values:
        smallest = min(margin_values)
        out.append(
            f"Smallest candidate margin: {smallest:.3g} over {len(margins)} worlds "
            f"(must exceed {CANDIDATE_MARGIN:g}: {'yes' if smallest > CANDIDATE_MARGIN else 'NO'})."
        )
    return out


# --- command line ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    measure = commands.add_parser("measure", help="step 1d and the realism inputs")
    measure.add_argument("path")
    measure.add_argument("--levels", type=int, nargs="+", default=list(LEVELS))
    measure.add_argument("--structures", nargs="+", choices=STRUCTURES, default=list(STRUCTURES))
    measure.add_argument("--first", type=int, default=0)
    measure.add_argument("--last", type=int, default=99)
    measure.add_argument("--workers", type=int, default=1)
    measure.add_argument("--n-ref", type=int, default=N_REF, help="reference sample size")
    measure.add_argument("--pass", type=int, default=1, dest="pass_number", help="pass 1 or 2")
    margin = commands.add_parser("margin", help="step 1e: the margin of the candidate rule")
    margin.add_argument("path")
    margin.add_argument("--first", type=int, default=0)
    margin.add_argument("--last", type=int, default=199)
    margin.add_argument("--workers", type=int, default=1)
    margin.add_argument("--level", type=int, default=1)
    margin.add_argument("--n-ref", type=int, default=N_REF, help="reference sample size")
    stepb = commands.add_parser("stepb", help="step 1f: the step-B rule")
    stepb.add_argument("path")
    stepb.add_argument("--first", type=int, default=STEP_B_WORLDS.start)
    stepb.add_argument("--last", type=int, default=STEP_B_WORLDS.stop - 1)
    stepb.add_argument("--workers", type=int, default=1)
    stepb.add_argument("--n-policies", type=int, default=N_POLICIES)
    stepb.add_argument(
        "--dictionary-worlds",
        type=family_risk.parse_range,
        default=family_risk.DICTIONARY_WORLDS,
        metavar="A-B",
    )
    criteria = commands.add_parser("criteria", help="step 1c: the checks on 1,000,000 policies")
    criteria.add_argument("path")
    criteria.add_argument("--levels", type=int, nargs="+", default=list(LEVELS))
    criteria.add_argument("--structure", choices=STRUCTURES, default="wide")
    criteria.add_argument("--first", type=int, default=MODEL_WORLDS.start)
    criteria.add_argument("--last", type=int, default=MODEL_WORLDS.stop - 1)
    criteria.add_argument("--workers", type=int, default=1)
    criteria.add_argument("--n-policies", type=int, default=CRITERIA_N_POLICIES)
    forms = commands.add_parser(
        "forms", help="run a tool with the forms of step B (condition 2 of the step-B rule)"
    )
    forms.add_argument("tool", help=", ".join(FORMS_TOOLS))
    forms.add_argument("arguments", nargs=argparse.REMAINDER, help="the command line of the tool")
    summary_parser = commands.add_parser(
        "summary", help="print the tables of spec §14.2.12 and the candidate levels"
    )
    summary_parser.add_argument("measure_path")
    summary_parser.add_argument("margin_path")
    summary_parser.add_argument("stepb_path")
    for prefix, note in (("", ""), ("forms-", ", with step A + B")):
        for name, tool in (
            ("scores", "score_table.py"),
            ("drift", "drift_table.py"),
            ("level4", "level4_tuning.py"),
            ("criteria", "wide_tuning.py criteria"),
        ):
            summary_parser.add_argument(
                f"--{prefix}{name}", nargs="+", default=[], help=f"files of {tool}{note}"
            )
    summary_parser.add_argument(
        "--partial",
        action="store_true",
        help="judge the worlds and sizes present (a rehearsal, not a record)",
    )
    args = parser.parse_args(argv)
    if args.command not in ("summary", "forms"):
        if args.workers < 1:
            parser.error("--workers must be at least 1")
        if args.last < args.first:
            parser.error("--last must not be smaller than --first")
    if args.command in ("measure", "criteria"):
        unknown = sorted(set(args.levels) - set(LEVELS))
        if unknown:
            parser.error(f"--levels must be among {LEVELS}, got {unknown}")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested command.

    Exit status 2 on a refusal (`ValueError`), 1 if jobs failed (`RuntimeError`;
    the finished lines are kept and the same command resumes), otherwise 0.
    """
    args = parse_args(argv)
    try:
        if args.command == "measure":
            count = run_measure(
                args.path,
                sorted(set(args.levels)),
                [s for s in STRUCTURES if s in args.structures],
                range(args.first, args.last + 1),
                args.workers,
                n_ref=args.n_ref,
                pass_number=args.pass_number,
            )
        elif args.command == "margin":
            count = run_margin(
                args.path,
                range(args.first, args.last + 1),
                args.workers,
                level=args.level,
                n_ref=args.n_ref,
            )
        elif args.command == "stepb":
            count = run_stepb(
                args.path,
                range(args.first, args.last + 1),
                args.workers,
                n_policies=args.n_policies,
                dictionary_worlds=args.dictionary_worlds,
            )
        elif args.command == "criteria":
            count = run_criteria(
                args.path,
                sorted(set(args.levels)),
                args.structure,
                range(args.first, args.last + 1),
                args.workers,
                n_policies=args.n_policies,
            )
        elif args.command == "forms":
            return run_forms(args.tool, args.arguments)
        else:
            text = summary(
                args.measure_path,
                args.margin_path,
                args.stepb_path,
                scores=args.scores,
                drift=args.drift,
                level4=args.level4,
                criteria=args.criteria,
                forms_scores=args.forms_scores,
                forms_drift=args.forms_drift,
                forms_level4=args.forms_level4,
                forms_criteria=args.forms_criteria,
                partial=args.partial,
            )
            print(text)
            return 0
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except RuntimeError as error:  # jobs that failed; the finished lines are in the file
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"computed {count} lines into {args.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
