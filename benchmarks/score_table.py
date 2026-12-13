"""Class ceilings and Scores of the baselines by level and world: the table of every stage report.

``run`` applies the data protocol of the v0.1 acceptance test (docs/spec.md
§9) to a range of worlds: ``make_task(level, n_policies=200_000,
dgp_seed=..., seed=...)`` with ``seed = dgp_seed`` (``--seed`` fixes one
sample seed for every world instead; ``--seed 0`` is the sampling of the
tuning runs, those of D-028 and those of the revision, D-053), then
``split("random", test_size=0.2)``. On the test part it computes the class
ceilings (``Task.ceilings``: the largest Score of a linear and of an additive
model, from the truth) and the Scores of `Null`,
`PoissonGLM`, `PoissonGAM` and `LightGBMPoisson`, fitted on the training part.
``--ceilings-only`` fits no model, which is what tuning the presets against
the ceiling criteria needs (0.2-0.6 s per world instead of 5-25 s). Whenever
the truth is log-linear and `PoissonGLM` is fitted, the Wald p-value of its
coefficient recovery is recorded as well. Each world becomes one JSON line of
the output file. The run is resumable: a world already in the file with the
same level, sample seeds, overrides and models is skipped. Worlds run in
parallel in ``--workers`` processes (spawn context), each limited to one
BLAS/OpenMP thread.

``summary`` reads such a file and prints, for each level, sample seeds,
overrides and set of models, the median, minimum and maximum of the ceilings
and of the Score of each model, how many worlds meet each ceiling criterion of
the level (spec §9) and, at level 0, the GLM criteria; then the ranking of the
fitted competitors: in how many worlds each has the highest Score, and the gap
between the two best medians. Rankings are results, not acceptance criteria;
the criteria lines are for reading, ``tests/test_acceptance.py`` is the check.

Presets are tuned on ``dgp_seed`` 0-99 only; ``dgp_seed`` 1000-1019 are the
pre-registered acceptance worlds (D-023) and must not be used to choose knobs.

Usage::

    python benchmarks/score_table.py run scores.jsonl --levels 0 1 2 --first 0 --last 99 \
        --workers 4
    python benchmarks/score_table.py run tuning.jsonl --levels 1 --first 0 --last 99 \
        --ceilings-only --overrides '{"signal_strength": 0.5}'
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
"""Models fitted in every world unless ``--ceilings-only``, by class name in insbench.baselines."""
COMPETITORS = ("PoissonGLM", "PoissonGAM", "LightGBMPoisson")
"""Models whose ranking the summary reports (a result, not a criterion)."""
MIN_LINEAR_CEILING = 1.0 - 1e-6
"""Level-0 criterion: linear ceiling in each world (spec §9)."""
MIN_GLM_SCORE = 0.95
"""Level-0 criterion: PoissonGLM Score in each world (spec §9)."""
MIN_WALD_P = 0.001
"""Level-0 criterion: Wald p-value of the coefficient recovery in each world (spec §9)."""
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


def score_world(
    job: tuple[int, int, int | None, dict[str, Any] | None, tuple[str, ...]],
) -> dict[str, Any]:
    """Run the acceptance data protocol in one world: ceilings and Scores of the baselines.

    Parameters
    ----------
    job : tuple
        ``(level, dgp_seed, seed, overrides, models)``; ``seed`` ``None``
        means ``seed = dgp_seed``; ``models`` may be empty.

    Returns
    -------
    dict
        One output line: ``level``, ``dgp_seed``, ``seed`` (the sample seed
        used), ``sampling`` (see `sampling_key`), ``overrides`` (canonical JSON
        text), ``models`` (the names fitted), ``make_task_s``, the ceilings of
        the test part (``linear_ceiling``, ``additive_ceiling``) with
        ``best_constant_excess`` and ``ceilings_s``, the Score of each model
        under its class name and the seconds its fit and prediction took
        (``<name>_s``), the observed frequency ``sum(N) / sum(e)`` of the whole
        task, the number of test claims and, for a log-linear truth with
        `PoissonGLM` fitted, ``wald_p`` and ``wald_df``.
    """
    level, dgp_seed, seed, overrides, models = job
    sample_seed = dgp_seed if seed is None else seed
    start = time.perf_counter()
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
        "make_task_s": round(time.perf_counter() - start, 3),
    }
    start = time.perf_counter()
    ceilings = task.ceilings(on=test)
    row["linear_ceiling"] = ceilings.linear
    row["additive_ceiling"] = ceilings.additive
    row["best_constant_excess"] = ceilings.best_constant_excess
    row["ceilings_s"] = round(time.perf_counter() - start, 3)
    for name in models:
        start = time.perf_counter()
        model = getattr(insbench.baselines, name)().fit(train)
        row[name] = task.evaluate(model.predict(test), on=test).score
        row[f"{name}_s"] = round(time.perf_counter() - start, 3)
        if name == "PoissonGLM" and task.knobs["weights"][0] == 1.0:
            recovery = insbench.baselines.coefficient_recovery(task, model)
            row["wald_p"] = recovery.p_value
            row["wald_df"] = recovery.df
        del model
        gc.collect()  # fitted statsmodels objects hold reference cycles
    data = task.data
    row["observed_frequency"] = float(data.claim_count.sum() / data.exposure.sum())
    row["n_test_claims"] = int(test.claim_count.sum())
    return row


def resume_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Return what identifies a world of an output file: equal keys are the same computation.

    Parameters
    ----------
    row : dict
        An output line of ``run``.

    Returns
    -------
    tuple
        ``(level, dgp_seed, sampling, overrides, models)``.
    """
    return (row["level"], row["dgp_seed"], row["sampling"], row["overrides"], tuple(row["models"]))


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
        Models to fit, by class name; empty for the ceilings only.

    Returns
    -------
    int
        Number of worlds scored by this call.
    """
    key = overrides_key(overrides)
    sampling = sampling_key(seed)
    fitted = tuple(models)
    done = {resume_key(row) for row in read_rows(path)}
    seeds = list(dgp_seeds)
    jobs = [
        (level, dgp_seed, seed, overrides, fitted)
        for level in levels
        for dgp_seed in seeds
        if (level, dgp_seed, sampling, key, fitted) not in done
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


def ranking_line(rows: list[dict[str, Any]]) -> str | None:
    """Return the ranking of the fitted competitors, or None if fewer than two are fitted.

    Parameters
    ----------
    rows : list of dict
        Output lines of ``run``, one per world, all with the same models.

    Returns
    -------
    str or None
        A Markdown list item: in how many worlds each competitor has the
        highest Score (ties count for none), and the difference between the
        best and the second-best median Score.
    """
    competitors = [name for name in COMPETITORS if name in rows[0]["models"]]
    if len(competitors) < 2:
        return None
    best = dict.fromkeys(competitors, 0)
    for row in rows:
        top = max(competitors, key=lambda name: row[name])
        if all(row[top] > row[name] for name in competitors if name != top):
            best[top] += 1
    medians = sorted(
        ((statistics.median(row[name] for row in rows), name) for name in competitors),
        reverse=True,
    )
    (first, leader), (second, runner_up) = medians[:2]
    counts = ", ".join(f"{name} {best[name]}" for name in competitors)
    return (
        f"- highest Score (a result, not a criterion): {counts} of {len(rows)} worlds; "
        f"median of {leader} minus median of {runner_up}: {first - second:+.4f}"
    )


def summarize_group(
    level: int, sampling: str, overrides: str, models: tuple[str, ...], rows: list[dict[str, Any]]
) -> str:
    """Format the summary of one level, sample seeds, overrides and set of models as Markdown.

    Parameters
    ----------
    level : int
        Level of the rows.
    sampling : str
        How the sample seeds were chosen (see `sampling_key`).
    overrides : str
        Canonical JSON text of the overrides of the rows.
    models : tuple of str
        Models fitted in the rows.
    rows : list of dict
        Output lines of ``run``, one per world.

    Returns
    -------
    str
        A heading, a table of median, minimum and maximum of the ceilings and
        Scores, the criteria of the level and the ranking of the competitors.
    """
    rows = sorted(rows, key=lambda row: row["dgp_seed"])
    n = len(rows)
    lines = [
        f"### Level {level}, {sampling}, overrides {overrides}"
        + ("" if models else ", ceilings only"),
        "",
        f"{n} worlds, dgp_seed {seed_ranges(row['dgp_seed'] for row in rows)}; "
        f"models: {', '.join(models) if models else 'none (ceilings only)'}. "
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
    seconds = [
        row["make_task_s"] + row["ceilings_s"] + sum(row[f"{name}_s"] for name in models)
        for row in rows
    ]
    lines.append(f"- median seconds per world {statistics.median(seconds):.1f}")
    return "\n".join(lines)


def summary(path: str) -> str:
    """Summarize an output file of ``run`` by level, sample seeds, overrides and models.

    Parameters
    ----------
    path : str
        Output file of ``run``.

    Returns
    -------
    str
        Markdown, one section per (level, sample seeds, overrides, models).
    """
    groups: dict[tuple[int, str, str, tuple[str, ...]], list[dict[str, Any]]] = defaultdict(list)
    for row in read_rows(path):
        groups[row["level"], row["sampling"], row["overrides"], tuple(row["models"])].append(row)
    return "\n\n".join(summarize_group(*key, groups[key]) for key in sorted(groups))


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
        )
        print(f"scored {count} worlds into {args.path}")
    else:
        print(summary(args.path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
