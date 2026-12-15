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
  ceilings of the test part (``Task.ceilings``);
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
columns without claims, spec §8.6; for a product, of both factors). The run is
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
the number of worlds, and the fits that raised warnings. Which model is best at
which n is a result, not an acceptance criterion.

Presets are tuned on ``dgp_seed`` 0-99 only; ``dgp_seed`` 1000-1019 are the
pre-registered acceptance worlds (D-023) and must not be used to choose knobs.

Usage::

    python benchmarks/learning_curves.py run curves.jsonl --levels 1 2 --first 0 --last 9 \
        --workers 2
    python benchmarks/learning_curves.py run small.jsonl --levels 1 --first 0 --last 0 \
        --n-policies 10000 25000
    python benchmarks/learning_curves.py run severity.jsonl --levels 0 1 2 --target severity
    python benchmarks/learning_curves.py summary curves.jsonl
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

N_POLICIES = (10_000, 25_000, 50_000, 100_000, 200_000)
"""Default sizes of the curves; 200,000 is the size of the acceptance protocol (spec §9)."""
SPLIT_KIND = "random"
"""Kind of split (spec §9, Data)."""
TEST_SIZE = 0.2
"""Share of policies in the test part (spec §9, Data)."""
ACCEPTANCE_WORLDS = range(1000, 1020)
"""Pre-registered acceptance worlds (spec §9, D-023)."""
MODELS = ("PoissonGLM", "PoissonGAM", "LightGBMPoisson")
"""Frequency models fitted at every size, by class name in insbench.baselines."""
TARGETS = ("frequency", "severity", "pure_premium")
"""Values of ``--target``."""
PRODUCT = " x "
"""Separator in the name of a product of a frequency and a severity model."""
TARGET_MODELS = {
    "frequency": MODELS,
    "severity": ("GammaGLM",),
    "pure_premium": ("LightGBMTweedie", f"PoissonGLM{PRODUCT}GammaGLM"),
}
"""Models of each target, by class name or product of two class names."""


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


def _score(name: str, train: Any, test: Any, evaluate: Any) -> tuple[float, float, int]:
    """Fit model `name` (both factors of a product) on `train` and score it on `test`.

    Returns the Score, the seconds of the fits, predictions and evaluation, and
    the number of warnings they raised.
    """
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        factors = name.split(PRODUCT)
        models = [getattr(insbench.baselines, factor)().fit(train) for factor in factors]
        prediction = math.prod([model.predict(test) for model in models])
        score = evaluate(prediction, on=test).score
    seconds = time.perf_counter() - start
    count = len(caught)
    del models, caught
    gc.collect()  # fitted statsmodels objects hold reference cycles
    return score, seconds, count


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
        factors.
    """
    level, dgp_seed, n_policies, seed, overrides = job[:5]
    target = job[5] if len(job) > 5 else "frequency"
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
    for name in TARGET_MODELS[target]:
        score, seconds, count = _score(name, train, test, evaluate)
        row[name] = score
        row[f"{name}_s"] = round(seconds, 3)
        row[f"{name}_warnings"] = count
    del task, train, test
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
    target: str = "frequency",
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
    target : str, default "frequency"
        Target whose models are fitted and scored (`TARGET_MODELS`).

    Returns
    -------
    int
        Number of jobs scored by this call.

    Raises
    ------
    ValueError
        If `target` is not in `TARGETS`.
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
    key = overrides_key(overrides)
    sampling = sampling_key(seed)
    done = {resume_key(row) for row in read_rows(path)}
    seeds = list(dgp_seeds)
    sizes = list(sizes)
    jobs = [
        (level, dgp_seed, n_policies, seed, overrides, target)
        for level in levels
        for dgp_seed in seeds
        for n_policies in sizes
        if (level, dgp_seed, n_policies, sampling, key, target) not in done
    ]
    if overrides and set(seeds) & set(ACCEPTANCE_WORLDS):
        print(
            "warning: overrides on the acceptance worlds 1000-1019; never tune on them (D-023)",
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
    models = TARGET_MODELS[target]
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
        cells += [f"{statistics.median(row[name] for row in group):.4f}" for name in models]
        if frequency:
            cells += [
                f"{statistics.median(row['linear_ceiling'] for row in group):.4f}",
                f"{statistics.median(row['additive_ceiling'] for row in group):.4f}",
            ]
        else:
            cells.append(f"{statistics.median(row['n_train_claims'] for row in group):,.0f}")
        seconds = [
            row["make_task_s"]
            + row.get("ceilings_s", 0.0)
            + sum(row[f"{name}_s"] for name in models)
            for row in group
        ]
        cells.append(f"{statistics.median(seconds):.1f}")
        lines.append("| " + " | ".join(cells) + " |")
        for name in models:
            warned = sum(row[f"{name}_warnings"] > 0 for row in group)
            if warned:
                notes.append(
                    f"- {name} at {n_policies:,} policies: warnings in {warned} of "
                    f"{len(group)} worlds"
                )
    if notes:
        lines += ["", *notes]
    return "\n".join(lines)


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
        target = TARGETS.index(row_target(row))
        groups[row["level"], row["sampling"], row["overrides"], target].append(row)
    return "\n\n".join(
        summarize_group(*key[:3], groups[key], TARGETS[key[3]]) for key in sorted(groups)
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
        "--target",
        choices=TARGETS,
        default="frequency",
        help="target whose models are fitted and scored (default: frequency)",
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
        start = time.perf_counter()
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
        print(f"scored {count} jobs into {args.path} in {time.perf_counter() - start:.1f} s")
    else:
        print(summary(args.path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
