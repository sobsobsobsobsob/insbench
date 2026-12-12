"""Scores of the baselines by level and world: the table of every stage report.

``run`` applies the data protocol of the v0.1 acceptance test (docs/spec.md
§9) to a range of worlds: ``make_task(level, n_policies=200_000,
dgp_seed=..., seed=0)``, ``split("random", test_size=0.2)``, then `Null`,
`PoissonGLM`, `PoissonGAM` and `LightGBMPoisson` are fitted on the training
part and scored on the test part. At level 0 (more precisely, whenever the
truth is log-linear) the Wald p-value of the coefficient recovery of the fitted
GLM is recorded as well. Each world becomes one JSON line of the output file.
The run is resumable: a world whose (level, dgp_seed, overrides) is already in
the file is skipped. Worlds run in parallel in ``--workers`` processes (spawn
context), each limited to one BLAS/OpenMP thread.

``summary`` reads such a file and prints, for each level and set of overrides,
the median, minimum and maximum Score of each model, how many worlds the
expected winner of the level wins, the difference between its median Score
and the second-best median, and at level 0 how many worlds reach a GLM Score
of 0.95 and the smallest Wald p-value, as Markdown.

Presets are tuned on ``dgp_seed`` 0-99 only; ``dgp_seed`` 1000-1019 are the
pre-registered acceptance worlds (D-023) and must not be used to choose knobs.

Usage::

    python benchmarks/score_table.py run scores.jsonl --levels 1 2 --first 0 --last 99 \
        --workers 4 --overrides '{"signal_strength": 0.45}'
    python benchmarks/score_table.py summary scores.jsonl
"""

from __future__ import annotations

import argparse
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
from insbench.config import LEVELS  # noqa: E402

N_POLICIES = 200_000
"""Policies per world (spec §9, Data)."""
SEED = 0
"""Sample seed of every world (spec §9, Data)."""
SPLIT_KIND = "random"
"""Kind of split (spec §9, Data)."""
TEST_SIZE = 0.2
"""Share of policies in the test part (spec §9, Data)."""
ACCEPTANCE_WORLDS = range(1000, 1020)
"""Pre-registered acceptance worlds (spec §9, D-023)."""
MODELS = ("Null", "PoissonGLM", "PoissonGAM", "LightGBMPoisson")
"""Models fitted in every world, by class name in insbench.baselines."""
COMPETITORS = ("PoissonGLM", "PoissonGAM", "LightGBMPoisson")
"""Models among which the expected winner must have the best Score (spec §9)."""
MIN_GLM_SCORE = 0.95
"""Level-0 criterion: PoissonGLM Score in each world (spec §9)."""
MIN_WALD_P = 0.001
"""Level-0 criterion: Wald p-value of the coefficient recovery in each world (spec §9)."""
WINNER_LEVELS = (1, 2)
"""Levels whose expected winner is an acceptance criterion (spec §9)."""
MIN_WORLDS_WON_SHARE = 18 / 20
"""Levels 1-2 criterion: share of worlds won by the expected winner (spec §9: 18 of 20)."""
MIN_MEDIAN_GAP = 0.05
"""Levels 1-2 criterion: winner's median minus the second-best median (spec §9)."""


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


def score_world(job: tuple[int, int, dict[str, Any] | None]) -> dict[str, Any]:
    """Run the acceptance data protocol in one world and score the baselines.

    Parameters
    ----------
    job : tuple
        ``(level, dgp_seed, overrides)``.

    Returns
    -------
    dict
        One output line: ``level``, ``dgp_seed``, ``overrides`` (canonical
        JSON text), the Score of each model under its class name, the seconds
        each fit and prediction took (``<name>_s``) and ``make_task_s``, the
        observed frequency ``sum(N) / sum(e)`` of the whole task, the number of
        test claims and, for a log-linear truth, ``wald_p`` and ``wald_df``.
    """
    level, dgp_seed, overrides = job
    start = time.perf_counter()
    task = make_task(
        level, n_policies=N_POLICIES, dgp_seed=dgp_seed, seed=SEED, overrides=overrides
    )
    train, test = task.split(SPLIT_KIND, test_size=TEST_SIZE)
    row: dict[str, Any] = {
        "level": level,
        "dgp_seed": dgp_seed,
        "overrides": overrides_key(overrides),
        "make_task_s": round(time.perf_counter() - start, 3),
    }
    for name in MODELS:
        start = time.perf_counter()
        model = getattr(insbench.baselines, name)().fit(train)
        row[name] = task.evaluate(model.predict(test), on=test).score
        row[f"{name}_s"] = round(time.perf_counter() - start, 3)
        if name == "PoissonGLM" and task.knobs["weights"][0] == 1.0:
            recovery = insbench.baselines.coefficient_recovery(task, model)
            row["wald_p"] = recovery.p_value
            row["wald_df"] = recovery.df
    data = task.data
    row["observed_frequency"] = float(data.claim_count.sum() / data.exposure.sum())
    row["n_test_claims"] = int(test.claim_count.sum())
    return row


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
    """
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def run(
    path: str,
    levels: Iterable[int],
    dgp_seeds: Iterable[int],
    overrides: dict[str, Any] | None,
    workers: int,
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

    Returns
    -------
    int
        Number of worlds scored by this call.
    """
    key = overrides_key(overrides)
    done = {(row["level"], row["dgp_seed"], row["overrides"]) for row in read_rows(path)}
    seeds = list(dgp_seeds)
    jobs = [
        (level, dgp_seed, overrides)
        for level in levels
        for dgp_seed in seeds
        if (level, dgp_seed, key) not in done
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


def summarize_group(level: int, overrides: str, rows: list[dict[str, Any]]) -> str:
    """Format the summary of one level and set of overrides as Markdown.

    Parameters
    ----------
    level : int
        Level of the rows.
    overrides : str
        Canonical JSON text of the overrides of the rows.
    rows : list of dict
        Output lines of ``run``, one per world.

    Returns
    -------
    str
        A heading, a table of median, minimum and maximum Score by model, and
        the acceptance statistics of the level.
    """
    rows = sorted(rows, key=lambda row: row["dgp_seed"])
    n = len(rows)
    winner = LEVELS[level].expected_winner
    lines = [
        f"### Level {level}, overrides {overrides}",
        "",
        f"{n} worlds, dgp_seed {seed_ranges(row['dgp_seed'] for row in rows)}; "
        f"expected winner {winner}.",
        "",
        "| model | median | min | max |",
        "| --- | ---: | ---: | ---: |",
    ]
    medians: dict[str, float] = {}
    for name in MODELS:
        scores = [row[name] for row in rows]
        medians[name] = statistics.median(scores)
        lines.append(f"| {name} | {medians[name]:.4f} | {min(scores):.4f} | {max(scores):.4f} |")
    lines.append("")
    if winner in COMPETITORS:
        others = [name for name in COMPETITORS if name != winner]
        won = sum(row[winner] > max(row[name] for name in others) for row in rows)
        gap = medians[winner] - max(medians[name] for name in others)
        criteria = level in WINNER_LEVELS
        lines.append(
            f"- {winner} best in {won} of {n} worlds"
            + (f" (criterion: at least {MIN_WORLDS_WON_SHARE:.0%})" if criteria else "")
            + f"; median gap to the second best {gap:+.4f}"
            + (f" (criterion: at least {MIN_MEDIAN_GAP})" if criteria else "")
        )
    if level == 0:
        glm_ok = sum(row["PoissonGLM"] >= MIN_GLM_SCORE for row in rows)
        lines.append(f"- PoissonGLM Score >= {MIN_GLM_SCORE} in {glm_ok} of {n} worlds")
        p_values = [row["wald_p"] for row in rows if "wald_p" in row]
        if p_values:
            lines.append(
                f"- smallest Wald p-value {min(p_values):.4g} (criterion >= {MIN_WALD_P}); "
                f"below {MIN_WALD_P} in {sum(p < MIN_WALD_P for p in p_values)} worlds"
            )
    seconds = [sum(row[f"{name}_s"] for name in MODELS) + row["make_task_s"] for row in rows]
    lines.append(f"- median seconds per world {statistics.median(seconds):.1f}")
    return "\n".join(lines)


def summary(path: str) -> str:
    """Summarize an output file of ``run`` by level and overrides.

    Parameters
    ----------
    path : str
        Output file of ``run``.

    Returns
    -------
    str
        Markdown, one section per (level, overrides).
    """
    groups: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in read_rows(path):
        groups[row["level"], row["overrides"]].append(row)
    return "\n\n".join(
        summarize_group(level, overrides, groups[level, overrides])
        for level, overrides in sorted(groups)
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
        )
        print(f"scored {count} worlds into {args.path}")
    else:
        print(summary(args.path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
