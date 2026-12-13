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
  `LightGBMPoisson`, scored by ``Task.evaluate``;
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
have finite variance. Each world becomes one JSON line of the output file.
The run is resumable: a world already in the file with the same level, sample
seeds, overrides, models and targets is skipped (lines written before
``--targets`` existed are frequency lines). Worlds run in parallel in
``--workers`` processes (spawn context), each limited to one BLAS/OpenMP
thread.

``summary`` reads such a file and prints, for each level, sample seeds,
overrides, set of models and targets, the median, minimum and maximum of the
ceilings and of the Score of each model, how many worlds meet each ceiling
criterion of the level (spec §9) and, at level 0, the GLM criteria; then the
ranking of the fitted competitors: in how many worlds each has the highest
Score, and the gap between the two best medians. For the severity and the
pure premium it adds one table per target with the same statistics, the
severity Wald criterion at level 0 (spec §10.10) and the ranking. Rankings are
results, not acceptance criteria; the criteria lines are for reading,
``tests/test_acceptance.py`` is the check.

Presets are tuned on ``dgp_seed`` 0-99 only; ``dgp_seed`` 1000-1019 are the
pre-registered acceptance worlds (D-023) and must not be used to choose knobs.

Usage::

    python benchmarks/score_table.py run scores.jsonl --levels 0 1 2 --first 0 --last 99 \
        --workers 4
    python benchmarks/score_table.py run tuning.jsonl --levels 1 --first 0 --last 99 \
        --ceilings-only --overrides '{"signal_strength": 0.5}'
    python benchmarks/score_table.py run v02.jsonl --levels 0 1 2 --first 1000 --last 1019 \
        --targets frequency severity pure_premium --workers 4
    python benchmarks/score_table.py summary scores.jsonl
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing
import os
import statistics
import sys
import time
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

N_POLICIES = 200_000
"""Policies per world (spec §9, Data)."""
SPLIT_KIND = "random"
"""Kind of split (spec §9, Data)."""
TEST_SIZE = 0.2
"""Share of policies in the test part (spec §9, Data)."""
ACCEPTANCE_WORLDS = range(1000, 1020)
"""Pre-registered acceptance worlds (spec §9, D-023)."""
MODELS = ("Null", "PoissonGLM", "PoissonGAM", "LightGBMPoisson")
"""Frequency models fitted in every world unless ``--ceilings-only``, by class name."""
COMPETITORS = ("PoissonGLM", "PoissonGAM", "LightGBMPoisson")
"""Frequency models whose ranking the summary reports (a result, not a criterion)."""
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
        model = getattr(insbench.baselines, name)().fit(train)
        prediction = model.predict(test)
        row[name] = task.evaluate(prediction, on=test).score
        row[f"{name}_s"] = round(time.perf_counter() - start, 3)
        if name == "PoissonGLM" and _log_linear(task):
            recovery = insbench.baselines.coefficient_recovery(task, model)
            row["wald_p"] = recovery.p_value
            row["wald_df"] = recovery.df
        if name in needed:
            factors[name] = (prediction, row[f"{name}_s"])
        del model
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


def resume_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Return what identifies a world of an output file: equal keys are the same computation.

    Parameters
    ----------
    row : dict
        An output line of ``run``.

    Returns
    -------
    tuple
        ``(level, dgp_seed, sampling, overrides, models, targets)``, where
        ``targets`` pairs each target of the line with its models. A line
        written before ``--targets`` has the targets ``("frequency",)``, so
        frequency runs extend such files as before.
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
    models: Sequence[str] = MODELS,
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
        Frequency models to fit, by class name; empty for the ceilings only.
        Ignored (none is scored) when the frequency is not among `targets`.
    targets : sequence of str, optional
        Targets to score, from `TARGETS`; by default the frequency only. The
        models of the severity and the pure premium are those of
        `TARGET_MODELS`.

    Returns
    -------
    int
        Number of worlds scored by this call.
    """
    key = overrides_key(overrides)
    sampling = sampling_key(seed)
    chosen = canonical_targets(targets)
    fitted = tuple(models) if "frequency" in chosen else ()
    done = {resume_key(row) for row in read_rows(path)}
    seeds = list(dgp_seeds)
    template: dict[str, Any] = {
        "sampling": sampling,
        "overrides": key,
        "models": list(fitted),
        "targets": list(chosen),
    }
    for target in chosen:
        if target != "frequency":
            template[f"{target}_models"] = list(TARGET_MODELS[target])
    jobs = [
        (level, dgp_seed, seed, overrides, fitted, chosen)
        for level in levels
        for dgp_seed in seeds
        if resume_key({**template, "level": level, "dgp_seed": dgp_seed}) not in done
    ]
    if overrides and set(seeds) & set(ACCEPTANCE_WORLDS):
        print(
            "warning: overrides on the acceptance worlds 1000-1019; never tune on them (D-023)",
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


def _quantities(row: dict[str, Any]) -> dict[str, float]:
    """Return the ceilings of a world, the quantities of the ceiling criteria and the Scores."""
    linear, additive = row["linear_ceiling"], row["additive_ceiling"]
    values = {
        "linear ceiling": linear,
        "additive ceiling": additive,
        "additive - linear": additive - linear,
        "1 - additive": 1.0 - additive,
    }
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
        top = max(competitors, key=lambda name: row[keys[name]])
        if all(row[keys[top]] > row[keys[name]] for name in competitors if name != top):
            best[top] += 1
    medians = sorted(
        ((statistics.median(row[keys[name]] for row in rows), name) for name in competitors),
        reverse=True,
    )
    (first, leader), (second, runner_up) = medians[:2]
    counts = ", ".join(f"{name} {best[name]}" for name in competitors)
    return (
        f"- highest Score (a result, not a criterion): {counts} of {len(rows)} worlds; "
        f"median of {leader} minus median of {runner_up}: {first - second:+.4f}"
    )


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
        values = [values[name] for values in table]
        lines.append(
            f"| {name} | {statistics.median(values):.4f} | {min(values):.4f} | {max(values):.4f} |"
        )
    lines.append("")
    lines.extend(criteria_lines(level, rows))
    ranking = ranking_line(rows)
    if ranking is not None:
        lines.append(ranking)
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
        level, _, *rest = resume_key(row)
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
        for key in sorted(groups)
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
    run_parser.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2])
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
        Exit status, 0.
    """
    args = parse_args(argv)
    if args.command == "run":
        count = run(
            args.path,
            args.levels,
            range(args.first, args.last + 1),
            args.overrides or None,
            args.workers,
            seed=args.seed,
            models=() if args.ceilings_only else MODELS,
            targets=args.targets,
        )
        print(f"scored {count} worlds into {args.path}")
    else:
        print(summary(args.path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
