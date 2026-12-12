"""Learning curves of the baselines: Score against the number of policies.

For each level, world and size n (``--n-policies``; by default 10,000,
25,000, 50,000, 100,000 and 200,000) ``run`` generates
``make_task(level, n_policies=n, dgp_seed=..., seed=...)`` with
``seed = dgp_seed`` (``--seed`` fixes one sample seed for every world
instead), splits it with ``split("random", test_size=0.2)``, fits
`PoissonGLM`, `PoissonGAM` and `LightGBMPoisson` on the training part and
scores them on the test part, and computes the class ceilings of the test part
(``Task.ceilings``). The policies of a smaller task are the first policies of
a larger one with the same seeds (spec §2), so the curve of a world follows one
growing portfolio; the split is drawn anew for each n. At n = 200,000 this is
the data protocol of spec §9 and of ``score_table.py``.

Each (level, world, n) becomes one JSON line of the output file, with the
Score, the seconds and the number of warnings of each fit (at small n the GLM
and the GAM may warn about columns without claims, spec §8.6). The run is
resumable: a line already in the file with the same level, world, n, sample
seeds and overrides is skipped. Jobs run in parallel in ``--workers``
processes (spawn context), each limited to one BLAS/OpenMP thread; every
fitted model is deleted and garbage collected before the next fit.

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

``summary`` prints, for each level, sample seeds and overrides, a Markdown
table of the median Score of each model and the median ceilings by n, with
the number of worlds, and the fits that raised warnings. Which model is best
at which n is a result, not an acceptance criterion.

Presets are tuned on ``dgp_seed`` 0-99 only; ``dgp_seed`` 1000-1019 are the
pre-registered acceptance worlds (D-023) and must not be used to choose knobs.

Usage::

    python benchmarks/learning_curves.py run curves.jsonl --levels 1 2 --first 0 --last 9 \
        --workers 2
    python benchmarks/learning_curves.py run small.jsonl --levels 1 --first 0 --last 0 \
        --n-policies 10000 25000
    python benchmarks/learning_curves.py summary curves.jsonl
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
"""Models fitted at every size, by class name in insbench.baselines."""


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


def score_size(job: tuple[int, int, int, int | None, dict[str, Any] | None]) -> dict[str, Any]:
    """Generate one task of one size, fit the baselines and score them on its test part.

    Parameters
    ----------
    job : tuple
        ``(level, dgp_seed, n_policies, seed, overrides)``; ``seed`` ``None``
        means ``seed = dgp_seed``.

    Returns
    -------
    dict
        One output line: ``level``, ``dgp_seed``, ``n_policies``, ``seed``
        (the sample seed used), ``sampling`` (see `sampling_key`),
        ``overrides`` (canonical JSON text), ``n_train``, ``n_test``,
        ``n_test_claims``, ``make_task_s``, the ceilings of the test part
        (``linear_ceiling``, ``additive_ceiling``) with
        ``best_constant_excess`` and ``ceilings_s``, and for each model its
        Score under its class name, the seconds of its fit and prediction
        (``<name>_s``) and the number of warnings they raised
        (``<name>_warnings``).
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
        "n_train": len(train),
        "n_test": len(test),
        "n_test_claims": int(test.claim_count.sum()),
        "make_task_s": round(time.perf_counter() - start, 3),
    }
    start = time.perf_counter()
    ceilings = task.ceilings(on=test)
    row["linear_ceiling"] = ceilings.linear
    row["additive_ceiling"] = ceilings.additive
    row["best_constant_excess"] = ceilings.best_constant_excess
    row["ceilings_s"] = round(time.perf_counter() - start, 3)
    for name in MODELS:
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = getattr(insbench.baselines, name)().fit(train)
            row[name] = task.evaluate(model.predict(test), on=test).score
        row[f"{name}_s"] = round(time.perf_counter() - start, 3)
        row[f"{name}_warnings"] = len(caught)
        del model, caught
        gc.collect()  # fitted statsmodels objects hold reference cycles
    del task, train, test
    gc.collect()
    return row


def resume_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Return what identifies a job of an output file: equal keys are the same computation.

    Parameters
    ----------
    row : dict
        An output line of ``run``.

    Returns
    -------
    tuple
        ``(level, dgp_seed, n_policies, sampling, overrides)``.
    """
    return (row["level"], row["dgp_seed"], row["n_policies"], row["sampling"], row["overrides"])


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

    Returns
    -------
    int
        Number of jobs scored by this call.
    """
    key = overrides_key(overrides)
    sampling = sampling_key(seed)
    done = {resume_key(row) for row in read_rows(path)}
    seeds = list(dgp_seeds)
    sizes = list(sizes)
    jobs = [
        (level, dgp_seed, n_policies, seed, overrides)
        for level in levels
        for dgp_seed in seeds
        for n_policies in sizes
        if (level, dgp_seed, n_policies, sampling, key) not in done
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


def summarize_group(level: int, sampling: str, overrides: str, rows: list[dict[str, Any]]) -> str:
    """Format the learning curves of one level, sample seeds and overrides as Markdown.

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

    Returns
    -------
    str
        A heading and a table with one row per size: the number of worlds, the
        median Score of each model, the median ceilings and the median
        seconds per job; then the fits that raised warnings, if any.
    """
    by_size: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_size[row["n_policies"]].append(row)
    worlds = sorted({row["dgp_seed"] for row in rows})
    lines = [
        f"### Level {level}, {sampling}, overrides {overrides}",
        "",
        f"Median over the worlds (dgp_seed {', '.join(map(str, worlds))}); Scores and ceilings "
        f"on the test part ({TEST_SIZE:.0%} of the policies).",
        "",
        "| n_policies | worlds | "
        + " | ".join(MODELS)
        + " | linear ceiling | additive ceiling | seconds |",
        "| ---: | ---: | " + " | ".join("---:" for _ in MODELS) + " | ---: | ---: | ---: |",
    ]
    notes: list[str] = []
    for n_policies in sorted(by_size):
        group = by_size[n_policies]
        cells = [f"{n_policies:,}", str(len(group))]
        cells += [f"{statistics.median(row[name] for row in group):.4f}" for name in MODELS]
        cells += [
            f"{statistics.median(row['linear_ceiling'] for row in group):.4f}",
            f"{statistics.median(row['additive_ceiling'] for row in group):.4f}",
        ]
        seconds = [
            row["make_task_s"] + row["ceilings_s"] + sum(row[f"{name}_s"] for name in MODELS)
            for row in group
        ]
        cells.append(f"{statistics.median(seconds):.1f}")
        lines.append("| " + " | ".join(cells) + " |")
        for name in MODELS:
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
    """Summarize an output file of ``run`` by level, sample seeds and overrides.

    Parameters
    ----------
    path : str
        Output file of ``run``.

    Returns
    -------
    str
        Markdown, one section per (level, sample seeds, overrides).
    """
    groups: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in read_rows(path):
        groups[row["level"], row["sampling"], row["overrides"]].append(row)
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
        )
        print(f"scored {count} jobs into {args.path} in {time.perf_counter() - start:.1f} s")
    else:
        print(summary(args.path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
