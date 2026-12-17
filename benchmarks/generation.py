"""Time and memory of generating a large frequency task (performance criterion).

The overview requires that 1,000,000 policies (frequency only) are generated in
under 10 seconds on one laptop core and within 2 GB of memory. For each level
this script runs ``make_task(level, n_policies=...)`` in a fresh Python process
whose BLAS and OpenMP libraries are limited to one thread, measures the wall
time of the call and the peak resident set size of the process, prints a
table, and exits with status 1 when a budget is exceeded. The default levels are
0-4: level 3 (vehicle models and postcodes, spec §12.7) and level 4 (level 3 plus
a severity tail, drift and data defects, spec §13.10) have the same budget
(spec §12.12 and §13.12, Implementation).

At a level with data defects (level 4) ``make_task`` runs the observation layer
(``insbench.corruption.observe``, spec §13.3); the script also reports the time
of that call alone, measured inside ``make_task`` by wrapping the name that
``insbench.task`` calls (the result is unchanged). It reports the number of
records of ``task.data`` (policies plus copies, spec §13.7) and the clean claim
frequency ``sum(N) / sum(e)`` of the policies (``task.clean_data(task.data)``,
whose exposure is the clean one); the peak memory is read after ``task.data``
is built and before the clean data are.

The peak resident set size covers the whole child process (interpreter,
imports and the task). It comes from `resource.getrusage`, which reports
kilobytes on Linux and bytes on macOS; on Windows the module does not exist
and only the time is reported and checked.

Usage::

    python benchmarks/generation.py
    python benchmarks/generation.py --levels 3
    python benchmarks/generation.py --levels 4
    python benchmarks/generation.py --levels 0 2 --n-policies 200000
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
)
"""Environment variables that limit numerical libraries to one thread."""

N_POLICIES = 1_000_000
"""Policies of the performance criterion (overview, quality criteria)."""
TIME_BUDGET_S = 10.0
"""Wall-time budget of one ``make_task`` call, in seconds (overview)."""
MEMORY_BUDGET_MB = 2_000.0
"""Peak resident set size budget of the process, in MB of 10**6 bytes (overview: 2 GB)."""
LEVELS = (0, 1, 2, 3, 4)
"""Levels measured by default; level 3 since v0.3 (spec §12.12), level 4 since v0.4
(spec §13.12)."""


def peak_rss_mb() -> float | None:
    """Return the peak resident set size of this process in MB, or None on Windows.

    Returns
    -------
    float or None
        Peak resident set size in units of 10**6 bytes; ``None`` where the
        `resource` module is not available.
    """
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    unit = 1 if sys.platform == "darwin" else 1024  # bytes on macOS, KiB on Linux
    return peak * unit / 1e6


def measure(level: int, n_policies: int, dgp_seed: int, seed: int) -> dict[str, float | None]:
    """Generate one task in this process and measure it.

    The observation layer is timed by replacing ``insbench.task.observe`` for
    the duration of the call by a wrapper that calls the original and records
    its wall time; it is restored afterwards.

    Parameters
    ----------
    level : int
        Difficulty level.
    n_policies : int
        Number of policies.
    dgp_seed, seed : int
        World and sample seeds.

    Returns
    -------
    dict
        ``import_s`` (seconds to import insbench), ``make_task_s`` (seconds of
        the ``make_task`` call), ``observe_s`` (seconds of the observation
        layer within it; ``None`` for a task without defects, which does not
        call it), ``peak_rss_mb`` (see `peak_rss_mb`, after ``task.data`` is
        built), ``n_records`` (rows of ``task.data``) and
        ``observed_frequency`` (sum of claims over sum of the clean exposure
        of the policies).
    """
    start = time.perf_counter()
    import insbench.task
    from insbench import make_task
    from insbench.config import DEFECT_KNOBS  # a task with one of them positive runs observe

    imported = time.perf_counter()
    original: Callable[..., Any] = getattr(insbench.task, "observe")  # noqa: B009 (not exported)
    calls: list[float] = []

    def timed(*args: Any, **kwargs: Any) -> Any:
        began = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            calls.append(time.perf_counter() - began)

    setattr(insbench.task, "observe", timed)  # noqa: B010 (the name make_task calls)
    try:
        task = make_task(level, n_policies=n_policies, dgp_seed=dgp_seed, seed=seed)
    finally:
        setattr(insbench.task, "observe", original)  # noqa: B010
    done = time.perf_counter()
    data = task.data
    peak = peak_rss_mb()
    n_records = len(data)
    if any(task.knobs[name] > 0.0 for name in DEFECT_KNOBS):
        data = task.clean_data(data)  # the clean exposure: recorded exposure can exceed e
    return {
        "import_s": imported - start,
        "make_task_s": done - imported,
        "observe_s": sum(calls) if calls else None,
        "peak_rss_mb": peak,
        "n_records": float(n_records),
        "observed_frequency": float(data.claim_count.sum() / data.exposure.sum()),
    }


def run_child(level: int, n_policies: int, dgp_seed: int, seed: int) -> dict[str, float | None]:
    """Run `measure` in a fresh Python process limited to one numerical thread.

    Parameters
    ----------
    level : int
        Difficulty level.
    n_policies : int
        Number of policies.
    dgp_seed, seed : int
        World and sample seeds.

    Returns
    -------
    dict
        The measurements of the child process (see `measure`).

    Raises
    ------
    subprocess.CalledProcessError
        If the child process fails.
    """
    env = {**os.environ, **dict.fromkeys(THREAD_VARIABLES, "1")}
    command = [
        sys.executable,
        os.path.abspath(__file__),
        "--child",
        "--levels",
        str(level),
        "--n-policies",
        str(n_policies),
        "--dgp-seed",
        str(dgp_seed),
        "--seed",
        str(seed),
    ]
    completed = subprocess.run(command, env=env, check=True, capture_output=True, text=True)
    result: dict[str, float | None] = json.loads(completed.stdout.strip().splitlines()[-1])
    return result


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
    parser.add_argument("--levels", type=int, nargs="+", default=list(LEVELS))
    parser.add_argument("--n-policies", type=int, default=N_POLICIES)
    parser.add_argument("--dgp-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--time-budget", type=float, default=TIME_BUDGET_S, help="seconds")
    parser.add_argument("--memory-budget", type=float, default=MEMORY_BUDGET_MB, help="MB")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Measure every requested level and print the table.

    Parameters
    ----------
    argv : sequence of str, optional
        Command-line arguments; by default ``sys.argv[1:]``.

    Returns
    -------
    int
        0 if every level is within both budgets, 1 otherwise.
    """
    args = parse_args(argv)
    if args.child:
        (level,) = args.levels
        print(json.dumps(measure(level, args.n_policies, args.dgp_seed, args.seed)))
        return 0

    print(
        f"make_task(n_policies={args.n_policies:,}, dgp_seed={args.dgp_seed}, seed={args.seed}),"
        f" fresh process, one thread; budgets {args.time_budget} s and {args.memory_budget} MB\n"
    )
    print(
        "| level | import (s) | make_task (s) | observe (s) | peak RSS (MB) | records |"
        " sum(N)/sum(e) | within budget |"
    )
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    ok = True
    slowest: tuple[float, int] | None = None
    largest: tuple[float, int] | None = None
    layer: list[tuple[int, float, float]] = []
    for level in args.levels:
        result = run_child(level, args.n_policies, args.dgp_seed, args.seed)
        seconds = float(result["make_task_s"] or 0.0)
        rss = result["peak_rss_mb"]
        within = seconds <= args.time_budget and (rss is None or rss <= args.memory_budget)
        ok = ok and within
        slowest = max(slowest or (seconds, level), (seconds, level))
        if rss is not None:
            largest = max(largest or (rss, level), (rss, level))
        rss_text = "n/a" if rss is None else f"{rss:,.0f}"
        observe_s = result.get("observe_s")
        observe_text = "n/a" if observe_s is None else f"{observe_s:.2f}"
        if observe_s is not None:
            layer.append((level, observe_s, seconds))
        records = result.get("n_records")
        records_text = "n/a" if records is None else f"{records:,.0f}"
        print(
            f"| {level} | {result['import_s']:.2f} | {seconds:.2f} | {observe_text} | {rss_text} |"
            f" {records_text} | {result['observed_frequency']:.4f} | {'yes' if within else 'NO'} |"
        )
    print()
    if slowest is not None:
        within = slowest[0] <= args.time_budget
        print(
            f"- time: largest make_task {slowest[0]:.2f} s (level {slowest[1]}), budget "
            f"{args.time_budget} s: {'within' if within else 'EXCEEDED'}"
        )
    if largest is not None:
        within = largest[0] <= args.memory_budget
        print(
            f"- memory: largest peak RSS {largest[0]:,.0f} MB (level {largest[1]}), budget "
            f"{args.memory_budget:,.0f} MB: {'within' if within else 'EXCEEDED'}"
        )
    else:
        print("- memory: not measured on this platform (no resource module)")
    for level, observe_s, seconds in layer:
        print(
            f"- observation layer (spec §13.3): {observe_s:.2f} s of the {seconds:.2f} s of "
            f"make_task at level {level}"
        )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
