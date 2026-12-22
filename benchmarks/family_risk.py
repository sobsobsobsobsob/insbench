"""Family-risk statistics FR1 and FR2, the reference rows and the mark (spec §14.3, D-173).

A reader of the generator code can build any number of worlds of a level and
learn from them. FR1 and FR2 measure what that buys on a cell; they decide the
mark ``family-informative`` of the cell and nothing else (D-170, D-173).

* ``fr1``: the zero-data family prior (spec §14.3.2). On the common sample of
  a level (the test part of ``make_task(L, 200_000, dgp_seed=0, seed=0)``, its
  clean data at level 4) each world is predicted by the leave-one-out mean of
  the log truths of the other worlds, balanced on its own truth. One ``world``
  line per world and one ``fr1`` line per level.
* ``fr2``: the pair-conditional dictionary model (spec §14.3.3) on the tasks
  ``t(L, w)``: pair terms drawn from the dictionary worlds 20-99,
  residualised on the additive design, reduced to ``k = 10`` directions per
  pair, a ridge Poisson fit with ``n_interactions`` pairs chosen by score
  tests. One ``task`` line per task; ``--pca`` adds the global-PCA second line
  per level.
* ``summary``: the tables of spec §14.3.7 from ``fr1``, ``fr2`` and the
  ``score_table.py`` files of the same tasks, with ``S_ref(L)`` per level and
  for the cell `L4T`; a rule is judged only on complete inputs.
* ``confirm``: W3 of spec §14.14 on the family worlds 10000-10999, the only
  command that builds them, and only after the registration entry of W3, which
  names D-174, is in ``docs/decisions.md`` (spec §14.14.1).
* ``mark``: the value of ``cells.<label>.family_informative`` of every cell
  from the confirmation, ``S_ref`` and the scored reference rows, as JSON on
  stdout, with the numbers behind it (FR1, cap, FR2, both rules) as a table on
  stderr; ``--write`` sets it once in the rules file.

The functions `family_prior`, `build_dictionary` and `family_dictionary` are
the reference rows ``family-prior`` and ``family-dictionary`` (spec §14.3.5);
``leaderboard/baselines/run.py`` loads this file with
``importlib.util.spec_from_file_location``.

Worlds: ``fr1`` and ``fr2`` run on the tuning worlds 0-99 only; every
pre-registered acceptance range (1000-1019, 2000-2019, 3000-3019, 4000-4019,
5000-5019) and the family worlds 10000-10999 are refused (exit status 2; the
reserved worlds of v1.0 with the message of the guard of ``score_table.py``).
A task world of ``fr2`` must not be a dictionary world.

``fr1``, ``fr2`` and ``confirm`` append one JSON line per result and skip what
the file already holds: the same command resumes an interrupted run. A job
that fails is named on stderr and the others go on (exit status 1).

Files of the tuning of the wide family (D-215 to D-217; commit ff91df2) stay
readable: their lines name the ``structure``. Those of the narrow family, the
one family of insbench, count as lines of this tool; those of the wide family
are left out everywhere (`family_lines`, `is_preset_line`).

Usage::

    python benchmarks/family_risk.py fr1 fr1.jsonl --levels 0 1 2 3 4 \
        --first 0 --last 99 --workers 3
    python benchmarks/family_risk.py fr2 fr2.jsonl --levels 0 1 2 3 4 \
        --first 0 --last 19 --workers 2 [--pca]
    python benchmarks/family_risk.py summary fr1.jsonl fr2.jsonl --scores scores_0_19.jsonl
    python benchmarks/family_risk.py confirm confirm.jsonl --registered D-NNN --workers 3
    python benchmarks/family_risk.py mark --confirm confirm.jsonl --scores scores_0_19.jsonl \
        --rows rows.jsonl --registered D-NNN --rules leaderboard/rules/suite-2027.1.json [--write]
"""

from __future__ import annotations

import os
import sys

if __name__ in ("__main__", "__mp_main__"):
    # One numerical thread per process when run as a script (and in its spawned workers),
    # set before numpy is imported; an importer (leaderboard/baselines/run.py) keeps its own.
    for _name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[_name] = "1"

import argparse
import hashlib
import json
import math
import multiprocessing
import re
import statistics
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import linalg, sparse

import insbench
from insbench import make_task
from insbench.baselines._base import capped_exposure
from insbench.baselines._defects import learn_rules
from insbench.ceilings import additive_class_design, kl_projection
from insbench.components import FeatureView, Reference, WorldError
from insbench.components import inter as inter_module
from insbench.components._numerics import saturate
from insbench.config import DEFECT_KNOBS, Knobs, resolve_knobs
from insbench.metrics import score
from insbench.portfolio import NUMERIC_FEATURES
from insbench.task import Dataset
from insbench.timeline import HORIZON, ORIGIN, years
from insbench.world import build_world, reference_sample

FloatArray = npt.NDArray[np.float64]

# --- constants ------------------------------------------------------------------------------

N_POLICIES = 200_000
"""Policies of every task ``t(L, w)`` (spec §14.3.1)."""
SAMPLE_SEED = 0
"""Sample seed of every task ``t(L, w)`` (spec §14.3.1)."""
TEST_SIZE = 0.2
"""Test share of ``split("random", ...)`` (spec §14.3.1)."""
COMMON_WORLD = 0
"""The world whose test part is the common sample of FR1 (spec §14.3.2)."""
LEVELS = (0, 1, 2, 3, 4)
"""Levels of the statistics."""
TUNING_WORLDS = range(0, 100)
"""The only worlds of ``fr1`` and ``fr2`` (spec §14.3.8)."""
FAMILY_WORLDS = range(10000, 11000)
"""The family worlds of W3 (D-157); built only by ``confirm``, after registration."""
FR1_WORLDS = range(0, 100)
"""Default worlds of `family_prior` (spec §14.3.5) *(prov.)*."""
DICTIONARY_WORLDS = range(20, 100)
"""Dictionary worlds of FR2 and of the reference row ``family-dictionary`` *(prov.)*."""
TASK_WORLDS = range(0, 20)
"""Default task worlds of ``fr2``: the tasks ``T_L`` of ``S_ref`` (D-173)."""
RESERVED_WORLDS = (range(4000, 4020), range(5000, 5020), range(10000, 11000))
"""Reserved worlds of v1.0 (D-157), as ``score_table.RESERVED_WORLDS``."""
ACCEPTANCE_WORLDS = (range(1000, 1020), range(2000, 2020), range(3000, 3020))
"""Pre-registered acceptance worlds of v0.1-v0.4 (D-023, D-090, D-129)."""
TERM_NUMBERS = (1, 2)
"""Term numbers ``kk`` of the dictionary: streams ``inter/term_01`` and ``term_02`` *(prov.)*."""
DICTIONARY_N_REF = 50_000
"""Size of the reference sample ``R_d`` of a dictionary world *(prov.)*."""
K_DIR = 10
"""Directions per pair, ``k_dir`` (D-173) *(prov.)*."""
EIGEN_FLOOR = 1e-10
"""Directions with ``theta_k <= EIGEN_FLOOR * theta_1`` are dropped *(prov.)*."""
PINV_RCOND = 1e-10
"""``rcond`` of the pseudo-inverse of ``B.T @ B``."""
RIDGE = 1.0
"""Ridge penalty on the additive coefficients ``beta`` *(prov.)*; none on ``gamma``."""
JITTER = 1e-9
"""Added to the diagonal of the Newton Hessian."""
MAX_NEWTON = 60
"""Most Newton iterations of a dictionary fit."""
NEWTON_TOL = 1e-8
"""A fit has converged when the largest Newton step is below this."""
FR1_MARGIN = 0.08
"""R-FR1 holds when ``FR1 <= S_ref - FR1_MARGIN`` (D-173)."""
FR2_LIMIT = -0.02
"""R-FR2 holds when ``FR2 <= FR2_LIMIT`` (D-173)."""
PCA_KS = (10, 20, 40, 80)
"""``k_pca`` of the second line of FR2 (spec §14.3.3)."""
PCA_COST = 0.00025
"""Cost per parameter of the second line *(prov.)*."""
COMPETITORS = ("PoissonGLM", "PoissonGAM", "LightGBMPoisson", "PoissonGLMM")
"""Baselines of ``S_ref`` (``score_table.COMPETITORS``); `PoissonGLMM` at levels 3-4 only."""
GLMM_LEVELS = frozenset({3, 4})
"""Levels at which `PoissonGLMM` enters ``S_ref`` (spec §14.3.4)."""
CELLS: Mapping[str, int] = {"L0": 0, "L1": 1, "L2": 2, "L3": 3, "L4": 4, "L4T": 4}
"""Cells of ``suite-2027.1`` and their levels (spec §14.4)."""
ROW_BASELINES: Mapping[str, str] = {
    "baseline-glm": "PoissonGLM",
    "baseline-gam": "PoissonGAM",
    "baseline-lightgbm": "LightGBMPoisson",
    "baseline-glmm": "PoissonGLMM",
}
"""Reference rows of ``S_ref(T_cell)`` (D-170) and their baselines."""
DICTIONARY_ROW = "family-dictionary"
"""The reference row of ``S_dict`` (D-170)."""
OPEN_TASKS = 8
"""Open tasks per cell of ``suite-2027.1`` (spec §14.4)."""
OPEN_LABEL = re.compile(r"^(?P<cell>[A-Z][A-Z0-9]{0,7})-O(?P<world>[0-9]{2})$")
"""Label of an open task (spec §14.4)."""
DECISIONS_PATH = Path(__file__).resolve().parents[1] / "docs" / "decisions.md"
"""The decision log that must hold the registration entry of W3."""
REGISTRATION_WORD = re.compile(r"\b(?:registration|registered)\b", re.IGNORECASE)
"""What the heading of the registration entry says (`check_registration`)."""
REGISTRATION_NUMBER = re.compile(r"^D-(?P<number>[0-9]{3,})$")
"""Form of ``--registered``."""
FIRST_REGISTRATION = 218
"""Smallest number the registration entry can have: W3 is registered after D-217, the entry
that leaves insbench with one family (spec §14.14.1)."""
MAX_SHOWN = 5
"""Worlds named in a refusal."""

# --- output files and worker processes ------------------------------------------------------


def peak_rss_mb() -> float | None:
    """Return the peak resident set size of this process so far in MB (None on Windows)."""
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1e6 if sys.platform == "darwin" else 1e3), 1)


def read_lines(path: str | Path) -> list[dict[str, Any]]:
    """Read the JSON lines of `path`; a missing file has none.

    An incomplete last line (a run that was killed while writing it) is left
    out; `append_lines` cuts it before it writes.

    Raises
    ------
    ValueError
        If any other line is not JSON, naming the file and the line.
    """
    file = Path(path)
    if not file.exists():
        return []
    text = file.read_text(encoding="utf-8")
    texts = text.split("\n")
    lines = []
    for number, line in enumerate(texts, start=1):
        if not line.strip():
            continue
        try:
            lines.append(json.loads(line))
        except json.JSONDecodeError as error:
            if number == len(texts):
                continue
            raise ValueError(f"{file}, line {number}: not a JSON line ({error})") from None
    return lines


def append_lines(path: str | Path, lines: Iterable[Mapping[str, Any]]) -> int:
    """Append JSON lines to `path`, one flush per line; return how many were written.

    A last line without a newline is completed first, or cut if it is not JSON
    (its job is then computed again, since `read_lines` does not count it).
    """
    file = Path(path)
    if file.exists():
        content = file.read_bytes()
        if content and not content.endswith(b"\n"):
            head, _, tail = content.rpartition(b"\n")
            try:
                json.loads(tail)
            except ValueError:
                kept = head + b"\n" if head else b""
                print(f"{file}: cut an incomplete last line", file=sys.stderr)
            else:
                kept = content + b"\n"
            file.write_bytes(kept)
    count = 0
    with file.open("a", encoding="utf-8") as handle:
        for line in lines:
            handle.write(json.dumps(line, allow_nan=True) + "\n")
            handle.flush()
            count += 1
    return count


def run_jobs(
    function: Callable[[Any], Any],
    jobs: Sequence[Any],
    workers: int,
    *,
    initializer: Callable[..., None] | None = None,
    initargs: tuple[Any, ...] = (),
    spawn: bool = False,
) -> Iterator[tuple[Any, Any]]:
    """Yield ``(job, function(job))`` as the jobs end, in this process or in spawned workers.

    A job that raises does not stop the others: the failures are raised
    together at the end, after every other result has been yielded.

    Parameters
    ----------
    function : callable
        A module-level function of one job.
    jobs : sequence
        The jobs.
    workers : int
        Worker processes; 1 runs in this process unless `spawn`.
    initializer, initargs
        Run once in every process before its first job.
    spawn : bool, default False
        Use a worker process even for one worker.

    Raises
    ------
    RuntimeError
        Naming the jobs that failed with their messages; or that a worker
        process died (for example killed for its memory).
    """
    failures: list[str] = []

    def note(job: Any, error: Exception) -> None:
        failures.append(f"{job!r:.120}: {type(error).__name__}: {error}")
        print(f"failed: {failures[-1]}", file=sys.stderr, flush=True)

    if not jobs:
        return
    if not spawn and (workers <= 1 or len(jobs) == 1):
        if initializer is not None:
            initializer(*initargs)
        for job in jobs:
            try:
                result = function(job)
            except Exception as error:
                note(job, error)
                continue
            yield job, result
    else:
        context = multiprocessing.get_context("spawn")
        pool = ProcessPoolExecutor(
            min(workers, len(jobs)), context, initializer=initializer, initargs=initargs
        )
        try:
            waiting = {pool.submit(function, job): job for job in jobs}
            for future in as_completed(list(waiting)):
                job = waiting.pop(future)
                try:
                    result = future.result()
                except BrokenProcessPool:
                    raise RuntimeError(
                        "a worker process died (killed for its memory, or stopped); the lines "
                        "computed so far are kept: run the same command again to resume, with "
                        "fewer --workers if memory is short"
                    ) from None
                except Exception as error:
                    note(job, error)
                    continue
                yield job, result
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    if failures:
        raise RuntimeError(
            f"{len(failures)} of {len(jobs)} jobs failed; the others are kept, and the same "
            f"command computes the failed ones again. First: {'; '.join(failures[:MAX_SHOWN])}"
        )


# --- worlds ---------------------------------------------------------------------------------


def _shown(values: Sequence[int]) -> str:
    return ", ".join(map(str, values[:MAX_SHOWN])) + (", ..." if len(values) > MAX_SHOWN else "")


def check_reserved(values: Iterable[int]) -> None:
    """Refuse the reserved worlds of v1.0 with the message of the guard of ``score_table.py``.

    Raises
    ------
    ValueError
        If a value is in `RESERVED_WORLDS` (4000-4019, 5000-5019, 10000-10999).
    """
    reserved = sorted({v for v in values if any(v in worlds for worlds in RESERVED_WORLDS)})
    if reserved:
        raise ValueError(
            f"{_shown(reserved)}: reserved worlds of v1.0 (4000-4019, 5000-5019, 10000-10999; "
            "D-157), used only by their registered acceptance tests; tune on dgp_seed 0-99"
        )


def check_acceptance(values: Iterable[int]) -> None:
    """Refuse the pre-registered acceptance worlds of v0.1-v0.4.

    Raises
    ------
    ValueError
        If a value is in `ACCEPTANCE_WORLDS` (1000-1019, 2000-2019, 3000-3019).
    """
    chosen = sorted({v for v in values if any(v in worlds for worlds in ACCEPTANCE_WORLDS)})
    if chosen:
        raise ValueError(
            f"{_shown(chosen)}: pre-registered acceptance worlds (1000-1019, 2000-2019, "
            "3000-3019; D-023, D-090, D-129); family_risk.py never builds them; tune on "
            "dgp_seed 0-99"
        )


def check_reference_worlds(worlds: Iterable[int]) -> tuple[int, ...]:
    """Validate the worlds of a reference row: no reserved and no acceptance world.

    Returns
    -------
    tuple of int
        The worlds, in order.

    Raises
    ------
    TypeError
        If a world is not an int.
    ValueError
        If there is none, one repeats, or one is reserved or an acceptance world.
    """
    chosen = tuple(worlds)
    if any(isinstance(w, bool) or not isinstance(w, int | np.integer) for w in chosen):
        raise TypeError(f"worlds must be ints, got {chosen[:MAX_SHOWN]!r}")
    values = tuple(int(w) for w in chosen)
    check_reserved(values)
    check_acceptance(values)
    if not values or len(set(values)) != len(values) or min(values) < 0:
        raise ValueError("worlds must be distinct non-negative ints, at least one")
    return values


def check_tuning_worlds(command: str, worlds: Iterable[int]) -> tuple[int, ...]:
    """Refuse any world outside the tuning worlds 0-99 (spec §14.3.8).

    Raises
    ------
    ValueError
        With the message of the guard of ``score_table.py`` for a reserved
        world, otherwise naming the acceptance ranges or the tuning range.
    """
    values = tuple(int(w) for w in worlds)
    check_reserved(values)
    check_acceptance(values)
    outside = sorted({w for w in values if w not in TUNING_WORLDS})
    if outside:
        raise ValueError(
            f"{_shown(outside)}: {command} runs on the tuning worlds 0-99 only (spec §14.3.8)"
        )
    return values


def check_task_worlds(tasks: Iterable[int], dictionary: Iterable[int]) -> None:
    """Refuse a task world that is also a dictionary world (spec §14.3.8).

    Raises
    ------
    ValueError
        If a task world is among the dictionary worlds.
    """
    both = sorted(set(tasks) & set(dictionary))
    if both:
        raise ValueError(
            f"{_shown(both)}: task worlds among the dictionary worlds; the dictionary of a "
            "task must not hold the task's own world (spec §14.3.8)"
        )


def check_registration(command: str, number: str, path: Path | str | None = None) -> None:
    """Require the registration entry of W3 in the decision log (spec §14.14.1).

    The entry is detected as a line that starts with ``## <number>`` followed by
    a space, a colon or the end of the line, that says "registration" or
    "registered" (upper or lower case), and whose section (up to the next
    ``## `` heading) mentions ``D-174``; the number must be at least
    `FIRST_REGISTRATION`. So an entry about the tools of D-174 or about the
    wide family does not open the family worlds.

    Parameters
    ----------
    command : str
        ``"confirm"`` or ``"mark"``, for the message.
    number : str
        ``D-NNN``, the value of ``--registered``.
    path : path-like, optional
        The decision log; `DECISIONS_PATH` by default.

    Raises
    ------
    ValueError
        ``f"{command} needs the registration entry {number} in docs/decisions.md
        (spec §14.14.1)"``.
    """
    refusal = ValueError(
        f"{command} needs the registration entry {number} in docs/decisions.md (spec §14.14.1)"
    )
    match = REGISTRATION_NUMBER.match(number)
    if match is None or int(match["number"]) < FIRST_REGISTRATION:
        raise refusal
    file = Path(DECISIONS_PATH if path is None else path)
    if not file.is_file():
        raise refusal
    heading = re.compile(rf"^## {re.escape(number)}(?:[ :]|$)")
    section: list[str] | None = None
    for line in file.read_text(encoding="utf-8").splitlines():
        if section is not None:
            if line.startswith("## "):
                break
            section.append(line)
        elif heading.match(line):
            if REGISTRATION_WORD.search(line) is None:
                raise refusal
            section = [line]
    if section is None or "D-174" not in "\n".join(section):
        raise refusal


# --- rows and truths ------------------------------------------------------------------------


def task_of(level: int, dgp_seed: int, n_policies: int = N_POLICIES) -> Any:
    """Return ``t(L, w)`` of spec §14.3.1 (``n_policies`` smaller only for smoke runs)."""
    return make_task(level, n_policies=n_policies, dgp_seed=dgp_seed, seed=SAMPLE_SEED)


def start_years(data: Dataset) -> FloatArray:
    """Return the start ``tau`` of every policy in years since `insbench.timeline.ORIGIN`."""
    days = np.asarray(data.start_date, dtype="datetime64[D]").astype(np.int64)
    origin = np.datetime64(ORIGIN, "D").astype(np.int64)
    return np.asarray(years(days - origin), dtype=np.float64)


def truth_exposure(exposure: npt.ArrayLike, tau: FloatArray) -> FloatArray:
    """Return an exposure that `World.lambda_period` accepts: capped at 1 and at the horizon.

    On the clean data of a task it is the exposure itself; on observed rows
    with a recorded exposure above 1 (spec §13.6) it is ``min(e, 1, T - tau)``.
    """
    capped = np.minimum(capped_exposure(exposure), float(HORIZON) - tau)
    return np.asarray(np.maximum(capped, 1.0 / 365.0), dtype=np.float64)


@dataclass(frozen=True, eq=False)
class Rows:
    """The rows of one task, training part then test part, prepared as for `PoissonGLM`.

    Parameters
    ----------
    X : pandas.DataFrame
        Features with the missing and invalid cells imputed by the defect rules
        of `PoissonGLM` (spec §13.9); the published features without defects.
    n_train : int
        Training rows (the first ones).
    counts : numpy.ndarray
        Claim counts of the training rows.
    exposure : numpy.ndarray
        Exposure of every row, capped at 1 (spec §13.9, rule 5).
    indicators : numpy.ndarray
        The kept missing indicators of the rules, one column each (zero
        columns without defects).
    tau : numpy.ndarray
        Start of every row in years.
    truth_features : pandas.DataFrame
        `X` with a missing ``area``, ``vehicle_model`` or ``postcode`` replaced
        by the most frequent value of the training rows (ties: the first in
        category order), so that a world can evaluate its truth on every row;
        used by `family_prior` only. Equal to `X` without defects.
    """

    X: pd.DataFrame
    n_train: int
    counts: FloatArray
    exposure: FloatArray
    indicators: FloatArray
    tau: FloatArray
    truth_features: pd.DataFrame

    @property
    def n(self) -> int:
        """Number of rows."""
        return len(self.X)


def prepare_rows(train: Dataset, test: Dataset) -> Rows:
    """Prepare the rows of a task as `PoissonGLM` does (spec §13.9, §14.3.3).

    Raises
    ------
    ValueError
        If the training part has no claim counts or no claims.
    """
    if train.claim_count is None:
        raise ValueError("the training part has no claim counts")
    counts = np.asarray(train.claim_count, dtype=np.float64)
    if not counts.sum() > 0:
        raise ValueError("the training part has no claims")
    exposure_train = capped_exposure(train.exposure)
    rules = learn_rules(train.X, counts, exposure_train, model="PoissonGLM")
    combined = pd.concat([train.X, test.X], ignore_index=True)
    features, _ = rules.impute(combined)
    if rules.indicators:
        indicators = np.asarray(rules.indicator_matrix(combined), dtype=np.float64)
    else:
        indicators = np.zeros((len(combined), 0), dtype=np.float64)
    exposure = np.concatenate([exposure_train, capped_exposure(test.exposure)])
    tau = np.concatenate([start_years(train), start_years(test)])
    features = features.reset_index(drop=True)
    return Rows(
        X=features,
        n_train=len(train),
        counts=counts,
        exposure=np.asarray(exposure, dtype=np.float64),
        indicators=indicators,
        tau=tau,
        truth_features=fill_codes(features, len(train)),
    )


FILLED_COLUMNS = ("area", "vehicle_model", "postcode")
"""Columns the defect rules leave missing (spec §13.9, rule 3) that a truth needs."""


def fill_codes(X: pd.DataFrame, n_train: int) -> pd.DataFrame:  # noqa: N803
    """Fill a missing `FILLED_COLUMNS` cell with the most frequent value of the training rows.

    Ties go to the first value in category order. Without missing cells `X`
    is returned as it is.
    """
    filled: dict[str, Any] = {}
    for name in FILLED_COLUMNS:
        if name not in X.columns or not X[name].isna().any():
            continue
        column = X[name]
        codes = np.asarray(column.cat.codes)[:n_train]
        counts = np.bincount(codes[codes >= 0], minlength=len(column.cat.categories))
        value = column.cat.categories[int(np.argmax(counts))]
        filled[name] = column.fillna(value)
    return X.assign(**filled) if filled else X


def rows_key(X: pd.DataFrame) -> str:  # noqa: N803
    """Return a content hash of the rows `X` (a dictionary depends on nothing else)."""
    digest = hashlib.sha256()
    digest.update(json.dumps([str(c) for c in X.columns]).encode())
    digest.update(np.asarray(pd.util.hash_pandas_object(X, index=False)).tobytes())
    return digest.hexdigest()


# --- FR1 ------------------------------------------------------------------------------------


def fr1_scores(rates: FloatArray, exposure: FloatArray) -> tuple[FloatArray, FloatArray]:
    r"""Return the leave-one-out Scores ``S_i`` and balances ``c_i`` of spec §14.3.2.

    Parameters
    ----------
    rates : numpy.ndarray
        Shape ``(N_w, n)``: :math:`\lambda_{w_k}` of every world on the common
        sample, in world order.
    exposure : numpy.ndarray
        Shape ``(n,)``: the exposures of the common sample.

    Returns
    -------
    scores, balances : numpy.ndarray
        Shape ``(N_w,)`` each.

    Raises
    ------
    ValueError
        If there are fewer than two worlds, the shapes disagree or a rate is
        not finite and positive.
    """
    rates = np.asarray(rates, dtype=np.float64)
    weights = np.asarray(exposure, dtype=np.float64)
    if rates.ndim != 2 or rates.shape[0] < 2 or rates.shape[1] != weights.shape[0]:
        raise ValueError("rates must have shape (N_w >= 2, n) and exposure shape (n,)")
    if not (np.isfinite(rates).all() and (rates > 0.0).all()):
        raise ValueError("rates must be finite and positive")
    count = rates.shape[0]
    total = np.zeros(rates.shape[1], dtype=np.float64)
    for k in range(count):  # summed in the order of k (spec §14.3.2)
        total += np.log(rates[k])
    scores = np.empty(count, dtype=np.float64)
    balances = np.empty(count, dtype=np.float64)
    for i in range(count):
        prior = np.exp((total - np.log(rates[i])) / (count - 1))
        balance = float(np.dot(weights, rates[i]) / np.dot(weights, prior))
        scores[i] = score(balance * prior, rates[i], weights)
        balances[i] = balance
    return scores, balances


def fr1_value(scores: Sequence[float]) -> tuple[float, float]:
    """Return ``FR1`` (mean of ``max(S_i, 0)``) and the median of ``S_i``."""
    values = [float(s) for s in scores]
    return float(np.mean(np.maximum(values, 0.0))), float(statistics.median(values))


@dataclass(frozen=True, eq=False)
class CommonSample:
    """The common sample of FR1: features, start in years and exposure (spec §14.3.2)."""

    X: pd.DataFrame
    tau: FloatArray
    exposure: FloatArray


def common_sample(level: int, n_policies: int = N_POLICIES) -> CommonSample:
    """Return the test part of ``t(L, 0)``; at level 4 its clean data (spec §14.3.2)."""
    task = task_of(level, COMMON_WORLD, n_policies)
    _, test = task.split("random", test_size=TEST_SIZE)
    if any(float(task.knobs[name]) > 0.0 for name in DEFECT_KNOBS):
        test = task.clean_data(test)  # at level 4 the clean features (spec §14.3.2)
    return CommonSample(
        X=test.X.reset_index(drop=True),
        tau=start_years(test),
        exposure=np.asarray(test.exposure, dtype=np.float64),
    )


_COMMON: CommonSample | None = None


def _set_common(sample: CommonSample | None) -> None:
    global _COMMON
    _COMMON = sample


def world_rates(job: tuple[int, int]) -> tuple[int, FloatArray | None, str | None, float]:
    """Build world ``w`` of ``(level, w)`` and return its truth on the common sample.

    Returns
    -------
    tuple
        ``(w, rates or None, WorldError message or None, seconds)``.
    """
    level, dgp_seed = job
    if _COMMON is None:
        raise RuntimeError("the common sample is not set")
    start = time.perf_counter()
    try:
        world = build_world(resolve_knobs(level), dgp_seed)
    except WorldError as error:
        return dgp_seed, None, str(error), time.perf_counter() - start
    rates = np.asarray(
        world.lambda_period(_COMMON.X, _COMMON.tau, _COMMON.exposure), dtype=np.float64
    )
    return dgp_seed, rates, None, time.perf_counter() - start


def fr1_lines(
    level: int,
    worlds: Sequence[int],
    workers: int,
    *,
    n_policies: int = N_POLICIES,
    sample: CommonSample | None = None,
    family: bool = False,
) -> list[dict[str, Any]]:
    """Compute the ``world`` lines and the ``fr1`` line of one level.

    Worlds that raise `WorldError` are left out of FR1 (``n`` counts the
    others) and listed in ``world_errors``; their ``world`` line has the
    message and no Score. `worlds` must be tuning worlds, or exactly
    `FAMILY_WORLDS` with `family` (``confirm`` only).
    """
    if family:
        if tuple(worlds) != tuple(FAMILY_WORLDS):
            raise ValueError("the family run takes exactly the worlds 10000-10999")
    else:
        check_tuning_worlds("fr1", worlds)
    start = time.perf_counter()
    common = common_sample(level, n_policies) if sample is None else sample
    jobs = [(level, w) for w in worlds]
    built: list[int] = []
    errors: dict[int, str] = {}
    stacked: list[FloatArray] = []
    truths: dict[int, FloatArray] = {}
    for _, (dgp_seed, rates, error, _) in run_jobs(
        world_rates, jobs, workers, initializer=_set_common, initargs=(common,)
    ):
        if rates is None:
            errors[dgp_seed] = str(error)
        else:
            truths[dgp_seed] = rates
    _set_common(None)
    for w in worlds:  # in world order, whatever the order in which the jobs ended
        if w in truths:
            built.append(w)
            stacked.append(truths.pop(w))
    lines: list[dict[str, Any]] = []
    scores: FloatArray = np.zeros(0)
    if len(built) >= 2:
        scores, balances = fr1_scores(np.vstack(stacked), common.exposure)
        by_world = {
            w: (float(s), float(c)) for w, s, c in zip(built, scores, balances, strict=True)
        }
    else:
        by_world = {}
    for w in worlds:
        if w in by_world:
            s, c = by_world[w]
            lines.append({"kind": "world", "level": level, "dgp_seed": w, "score": s, "balance": c})
        else:
            message = errors.get(w, "fewer than two worlds built")
            lines.append(
                {"kind": "world", "level": level, "dgp_seed": w, "score": None, "balance": None}
                | {"world_error": message}
            )
    fr1, median = fr1_value(scores.tolist()) if len(built) >= 2 else (math.nan, math.nan)
    lines.append(
        {
            "kind": "fr1",
            "level": level,
            "first": min(worlds),
            "last": max(worlds),
            "n": len(built),
            "fr1": fr1,
            "median": median,
            "world_errors": sorted(errors),
            "seconds": round(time.perf_counter() - start, 3),
        }
    )
    tail = {"n_policies": n_policies, "version": insbench.__version__}
    return [{**line, **tail} for line in lines]


# --- the reference row family-prior ---------------------------------------------------------


def family_prior(
    train: Dataset, test: Dataset, knobs: Knobs, worlds: Sequence[int] = FR1_WORLDS
) -> FloatArray:
    r"""Return the zero-data family prior on the test rows (reference row ``family-prior``).

    :math:`\hat\lambda = c \exp(m)` with :math:`m` the mean over `worlds` of
    :math:`\log\lambda_w` on the rows and :math:`c = \sum_\text{train} y /
    \sum_\text{train} e \exp(m)` (spec §14.3.5). The rows are prepared as for
    `PoissonGLM` (`prepare_rows`); a world that raises `WorldError` is left
    out of the mean.

    Raises
    ------
    ValueError
        If a world is reserved (the message of the guard of ``score_table.py``)
        or an acceptance world, or the training part has no claims.
    RuntimeError
        If no world builds.
    """
    chosen = check_reference_worlds(worlds)
    rows = prepare_rows(train, test)
    period = truth_exposure(rows.exposure, rows.tau)
    total = np.zeros(rows.n, dtype=np.float64)
    used = 0
    for w in chosen:
        try:
            world = build_world(knobs, w)
        except WorldError:
            continue
        total += np.log(world.lambda_period(rows.truth_features, rows.tau, period))
        used += 1
    if used == 0:
        raise RuntimeError("family prior: no world of the list builds")
    mean = total / used
    base = np.exp(mean)
    t = rows.n_train
    balance = float(rows.counts.sum() / np.dot(rows.exposure[:t], base[:t]))
    return np.asarray(balance * base[t:], dtype=np.float64)


# --- FR2: the dictionary --------------------------------------------------------------------


PAIRS: tuple[tuple[str, ...], ...] = tuple(inter_module.PAIRS)
"""The pair list ``P_0``: the eight pairs of the family (spec §5.4, §14.3.3)."""


@dataclass(frozen=True, eq=False)
class Dictionary:
    """The directions ``D_p`` of every pair of `PAIRS` on the rows of a task (spec §14.3.3).

    Parameters
    ----------
    pairs : tuple of tuple of str
        The pairs, `PAIRS`.
    directions : tuple of numpy.ndarray
        One ``(n, k_p)`` array per pair, ``k_p <= k``: unit root mean square
        over the rows, orthogonal to ``[1, A]``.
    n_rows : int
        Rows (training then test) it was built on.
    worlds : tuple of int
        The dictionary worlds.
    k : int
        ``k_dir``.
    missing_terms : int
        Term draws left out because they raised `WorldError`.
    """

    pairs: tuple[tuple[str, ...], ...]
    directions: tuple[FloatArray, ...]
    n_rows: int
    worlds: tuple[int, ...]
    k: int
    missing_terms: int = 0

    @classmethod
    def empty(cls, n_rows: int, worlds: Sequence[int], k: int = K_DIR) -> Dictionary:
        """Return a dictionary without directions, for a level without interactions."""
        none = tuple(np.zeros((n_rows, 0), dtype=np.float64) for _ in PAIRS)
        return cls(PAIRS, none, n_rows, tuple(worlds), k)


def _directions(values: FloatArray, k: int) -> FloatArray:
    """Return the ``k`` leading directions ``V q_k sqrt(n / theta_k)`` of residualised terms."""
    n = values.shape[0]
    if values.shape[1] == 0:
        return np.zeros((n, 0), dtype=np.float64)
    theta, vectors = np.linalg.eigh(values.T @ values)
    theta, vectors = theta[::-1], vectors[:, ::-1]
    if not theta[0] > 0.0:
        return np.zeros((n, 0), dtype=np.float64)
    keep = [j for j in range(min(k, len(theta))) if theta[j] > EIGEN_FLOOR * theta[0]]
    directions = np.asarray((values @ vectors[:, keep]) * np.sqrt(n / theta[keep]), np.float64)
    # sqrt(n / theta_k) gives unit root mean square up to rounding, which grows as theta_k
    # shrinks; dividing by the realised root mean square makes it 1 to machine precision.
    return np.asarray(directions / np.sqrt(np.mean(directions**2, axis=0)), dtype=np.float64)


def _term_values(term: Any, view: FeatureView, centre: FloatArray, scale: FloatArray) -> FloatArray:
    """Return the unsigned, unweighted term ``sat((product - mean) / sd)`` on the rows."""
    product: FloatArray | None = None
    for name in term.features:
        if name in term.scores:
            factor = saturate(term.scores[name])[view.codes(name)]
        else:
            index = NUMERIC_FEATURES.index(name)
            standard = (view.t(name) - float(centre[index])) / float(scale[index])
            factor = saturate(standard)
            if term.youth and name == "driver_age":  # the youth term reverses the age (spec §5.4)
                factor = -factor
        product = factor if product is None else product * factor
    assert product is not None  # a pair has two factors
    return np.asarray(saturate((product - term.mean) / term.sd), dtype=np.float64)


def residual_maker(X: pd.DataFrame) -> Callable[[FloatArray], FloatArray]:  # noqa: N803
    """Return ``V -> (I - B B+) V`` with ``B = [1, A]`` the additive class design of `X`."""
    design, _ = additive_class_design(X)
    basis = sparse.csr_array(design, dtype=np.float64)
    gram = np.asarray((basis.T @ basis).toarray(), dtype=np.float64)
    inverse = np.linalg.pinv(gram, rcond=PINV_RCOND, hermitian=True)

    def residual(values: FloatArray) -> FloatArray:
        return np.asarray(values - basis @ (inverse @ (basis.T @ values)), dtype=np.float64)

    return residual


def build_dictionary(
    X: pd.DataFrame,  # noqa: N803
    knobs: Knobs,
    worlds: Sequence[int] = DICTIONARY_WORLDS,
    *,
    k: int = K_DIR,
) -> Dictionary:
    """Build the directions ``D_p`` of every pair of `PAIRS` on the rows `X` (spec §14.3.3).

    For pair ``p``, world ``d`` of `worlds` and term number ``kk`` of
    `TERM_NUMBERS`: the term `insbench.components.inter._draw_term` draws for
    ``p`` at ``kk`` in ``d`` (frequency, on ``Reference(*reference_sample(d,
    n_ref=50_000))``), its unsigned, unweighted value on the rows,
    residualised on ``B = [1, A]``; then the ``k`` leading eigen-directions,
    each of unit root mean square.

    Parameters
    ----------
    X : pandas.DataFrame
        The rows, training then test, prepared as for `PoissonGLM`
        (`prepare_rows`).
    knobs : Knobs
        The resolved knobs of the cell. The terms of a pair depend on the
        world only; the knobs must have pairs (``interaction_order`` 2).
    worlds : sequence of int, default 20-99
        Dictionary worlds *(prov.)*.
    k : int, default 10
        ``k_dir`` *(prov.)*.

    Raises
    ------
    ValueError
        If a world is reserved or an acceptance world, `k` < 1, or the
        interactions of `knobs` are not pairs.
    """
    chosen = check_reference_worlds(worlds)
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if knobs.interaction_order != 2:
        raise ValueError(
            f"the dictionary holds pairs: interaction_order must be 2, got "
            f"{knobs.interaction_order}"
        )
    rows = X.reset_index(drop=True)
    view = FeatureView(rows)
    residual = residual_maker(rows)
    drawn: list[list[tuple[Any, FloatArray, FloatArray]]] = [[] for _ in PAIRS]
    missing = 0
    for d in chosen:
        reference = Reference(*reference_sample(d, n_ref=DICTIONARY_N_REF))
        for position, pair in enumerate(PAIRS):
            for number in TERM_NUMBERS:
                try:
                    term = inter_module._draw_term(
                        d, reference, number, position, pair, "frequency"
                    )
                except WorldError:
                    missing += 1
                    continue
                drawn[position].append((term, reference.centre, reference.scale))
    directions: list[FloatArray] = []
    for terms in drawn:
        values = np.empty((len(rows), len(terms)), dtype=np.float64, order="F")
        for j, (term, centre, scale) in enumerate(terms):
            values[:, j] = _term_values(term, view, centre, scale)
        directions.append(_directions(residual(values), k))
        del values
    return Dictionary(PAIRS, tuple(directions), len(rows), chosen, k, missing)


# --- FR2: the fit ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class DictionaryFit:
    """A fitted dictionary model: coefficients, the chosen pairs and the iterations."""

    beta0: float
    beta: FloatArray
    gamma: FloatArray
    chosen: tuple[int, ...]
    iterations: int


def _penalised(y: FloatArray, offset: FloatArray, eta: FloatArray, beta: FloatArray) -> float:
    """Return the penalised Poisson objective ``sum(mu - y eta) + RIDGE |beta|^2 / 2``."""
    with np.errstate(over="ignore"):
        mu = np.exp(eta)
    return float(np.sum(mu) - np.dot(y, eta - offset) + 0.5 * RIDGE * np.dot(beta, beta))


def fit_poisson_ridge(
    additive: sparse.csr_array,
    dense: FloatArray,
    y: FloatArray,
    offset: FloatArray,
) -> tuple[FloatArray, FloatArray, int]:
    """Fit ``eta = offset + additive @ beta + dense @ gamma`` by Newton (spec §14.3.3).

    Ridge `RIDGE` on ``beta``, none on ``gamma``; the Hessian gains
    ``diag(penalty + JITTER)``. Newton from zero; a step that increases the
    penalised objective is halved (at most 30 times), which keeps the
    minimiser and the stopping rule (``max |full step| < NEWTON_TOL``).

    Returns
    -------
    beta, gamma : numpy.ndarray
    iterations : int

    Raises
    ------
    RuntimeError
        ``"family dictionary: Newton did not converge in 60 iterations"``.
    """
    q = additive.shape[1]
    kd = dense.shape[1]
    beta = np.zeros(q, dtype=np.float64)
    gamma = np.zeros(kd, dtype=np.float64)
    penalty = np.concatenate([np.full(q, RIDGE), np.zeros(kd)]) + JITTER
    eta = offset.copy()
    current = _penalised(y, offset, eta, beta)
    for iteration in range(1, MAX_NEWTON + 1):
        mu = np.exp(eta)
        residual = y - mu
        gradient = np.concatenate([additive.T @ residual - RIDGE * beta, dense.T @ residual])
        weighted = sparse.diags_array(mu) @ additive
        hessian = np.empty((q + kd, q + kd), dtype=np.float64)
        hessian[:q, :q] = (additive.T @ weighted).toarray()
        cross = np.asarray(additive.T @ (mu[:, None] * dense), dtype=np.float64)
        hessian[:q, q:] = cross
        hessian[q:, :q] = cross.T
        hessian[q:, q:] = dense.T @ (mu[:, None] * dense)
        hessian[np.diag_indices_from(hessian)] += penalty
        step = linalg.solve(hessian, gradient, assume_a="pos", check_finite=False)
        size = float(np.max(np.abs(step))) if step.size else 0.0
        if not math.isfinite(size):
            break
        t = 1.0
        for _ in range(31):
            beta_new = beta + t * step[:q]
            gamma_new = gamma + t * step[q:]
            eta_new = offset + additive @ beta_new + dense @ gamma_new
            value = _penalised(y, offset, eta_new, beta_new)
            if math.isfinite(value) and value <= current + 1e-12 * abs(current):
                break
            t *= 0.5
        beta, gamma, eta, current = beta_new, gamma_new, eta_new, value
        if size < NEWTON_TOL:
            return beta, gamma, iteration
    raise RuntimeError("family dictionary: Newton did not converge in 60 iterations")


def score_statistic(directions: FloatArray, residual: FloatArray, mu: FloatArray) -> float:
    """Return ``T_p = u' (D' diag(mu) D)+ u`` with ``u = D' (y - mu)`` (spec §14.3.3)."""
    if directions.shape[1] == 0:
        return 0.0
    u = directions.T @ residual
    information = directions.T @ (mu[:, None] * directions)
    return float(u @ np.linalg.pinv(information, hermitian=True) @ u)


def fit_dictionary_model(
    additive: sparse.csr_array,
    directions: Sequence[FloatArray],
    y: FloatArray,
    exposure: FloatArray,
    n_pairs: int,
) -> DictionaryFit:
    """Choose `n_pairs` pairs by score tests and fit the model (spec §14.3.3).

    Parameters
    ----------
    additive : scipy.sparse.csr_array
        ``A`` on the training rows (no intercept).
    directions : sequence of numpy.ndarray
        ``D_p`` on the training rows, one per pair of `PAIRS`, in order.
    y, exposure : numpy.ndarray
        Training claim counts and (capped) exposures.
    n_pairs : int
        ``knobs.n_interactions``.
    """
    beta0 = math.log(float(y.sum()) / float(exposure.sum()))
    offset = np.log(exposure) + beta0
    chosen: list[int] = []
    n = additive.shape[0]

    def fit() -> tuple[FloatArray, FloatArray, int]:
        dense = (
            np.hstack([directions[p] for p in chosen]) if chosen else np.zeros((n, 0), np.float64)
        )
        return fit_poisson_ridge(additive, dense, y, offset)

    total = 0
    for _ in range(min(n_pairs, len(directions))):
        beta, gamma, used = fit()
        total += used
        dense = (
            np.hstack([directions[p] for p in chosen]) if chosen else np.zeros((n, 0), np.float64)
        )
        mu = np.exp(offset + additive @ beta + dense @ gamma)
        residual = y - mu
        best, best_value = -1, -math.inf
        for p, values in enumerate(directions):
            if p in chosen:
                continue
            value = score_statistic(values, residual, mu)
            if value > best_value:  # ties: the first in PAIRS
                best, best_value = p, value
        chosen.append(best)
    beta, gamma, used = fit()
    return DictionaryFit(beta0, beta, gamma, tuple(chosen), total + used)


def additive_columns(rows: Rows) -> sparse.csr_array:
    """Return ``A``: the additive class design without intercept, then the kept indicators."""
    design, _ = additive_class_design(rows.X)
    columns = sparse.csr_array(design, dtype=np.float64)[:, 1:]
    if rows.indicators.shape[1]:
        columns = sparse.hstack([columns, sparse.csr_array(rows.indicators)], format="csr")
    return sparse.csr_array(columns)


def dictionary_prediction(
    rows: Rows, knobs: Knobs, dictionary: Dictionary
) -> tuple[FloatArray, DictionaryFit]:
    """Fit the dictionary model on the training rows and predict the test rows."""
    if dictionary.n_rows != rows.n:
        raise ValueError(
            f"the dictionary holds {dictionary.n_rows} rows, the task {rows.n}: build it on the "
            "task's rows, training then test (build_dictionary)"
        )
    t = rows.n_train
    additive = additive_columns(rows)
    train_a = sparse.csr_array(additive[:t])
    test_a = sparse.csr_array(additive[t:])
    model = fit_dictionary_model(
        train_a,
        [values[:t] for values in dictionary.directions],
        rows.counts,
        rows.exposure[:t],
        int(knobs.n_interactions),
    )
    dense = (
        np.hstack([dictionary.directions[p][t:] for p in model.chosen])
        if model.chosen
        else np.zeros((rows.n - t, 0), np.float64)
    )
    log_rate = model.beta0 + test_a @ model.beta + dense @ model.gamma
    return np.asarray(np.exp(log_rate), dtype=np.float64), model


def family_dictionary(
    train: Dataset, test: Dataset, knobs: Knobs, dictionary: Dictionary
) -> FloatArray:
    r"""Return :math:`\hat\lambda` of the dictionary model on the test rows (spec §14.3.5).

    `dictionary` must be built on the prepared rows of `train` then `test`
    (`build_dictionary` of ``prepare_rows(train, test).X``).

    Raises
    ------
    ValueError
        If the dictionary does not fit the rows.
    RuntimeError
        If Newton does not converge.
    """
    prediction, _ = dictionary_prediction(prepare_rows(train, test), knobs, dictionary)
    return prediction


_DICTIONARY_CACHE: dict[str, Dictionary] = {}


def cached_dictionary(
    rows: Rows, knobs: Knobs, worlds: Sequence[int], k: int = K_DIR
) -> Dictionary:
    """Return the dictionary of `rows`, reusing the last one built on equal rows.

    Levels without interactions get an empty one (the model is then the ridge
    additive GLM, spec §14.3.3).
    """
    if int(knobs.n_interactions) == 0:
        return Dictionary.empty(rows.n, worlds, k)
    key = json.dumps([rows_key(rows.X), list(worlds), k])
    if key not in _DICTIONARY_CACHE:
        _DICTIONARY_CACHE.clear()
        _DICTIONARY_CACHE[key] = build_dictionary(rows.X, knobs, worlds, k=k)
    return _DICTIONARY_CACHE[key]


def fr2_task(job: tuple[int, int, tuple[int, ...], int, int]) -> dict[str, Any]:
    """Compute the ``task`` line of FR2 for ``(level, w, dictionary, k, n_policies)``."""
    level, dgp_seed, worlds, k, n_policies = job
    start = time.perf_counter()
    task = task_of(level, dgp_seed, n_policies)
    train, test = task.split("random", test_size=TEST_SIZE)
    knobs = resolve_knobs(level)
    rows = prepare_rows(train, test)
    built = time.perf_counter()
    dictionary = cached_dictionary(rows, knobs, worlds, k)
    dictionary_s = time.perf_counter() - built
    prediction, model = dictionary_prediction(rows, knobs, dictionary)
    score_dict = float(task.evaluate(prediction, on=test).score)
    return {
        "kind": "task",
        "level": level,
        "dgp_seed": dgp_seed,
        "score_dict": score_dict,
        "pairs": [list(dictionary.pairs[p]) for p in model.chosen],
        "k": k,
        "dictionary_worlds": f"{min(worlds)}-{max(worlds)}",
        "seconds": round(time.perf_counter() - start, 3),
        "dictionary_s": round(dictionary_s, 3),
        "directions": [int(d.shape[1]) for d in dictionary.directions],
        "missing_terms": dictionary.missing_terms,
        "newton_iterations": model.iterations,
        "peak_rss_mb": peak_rss_mb(),
        "n_policies": n_policies,
        "version": insbench.__version__,
    }


# --- FR2: the second line (global PCA) ------------------------------------------------------


_PCA: tuple[FloatArray, FloatArray, sparse.csr_array, FloatArray, tuple[int, ...]] | None = None


def _set_pca(
    rates: FloatArray,
    residuals: FloatArray,
    basis: sparse.csr_array,
    weights: FloatArray,
    ks: tuple[int, ...],
) -> None:
    global _PCA
    _PCA = (rates, residuals, basis, weights, ks)


def pca_world(i: int) -> list[float]:
    """Return ``C_k(i)`` for every ``k`` of the PCA line: the ceiling of world ``i`` on ``[B, U]``.

    ``U`` holds the ``k`` leading right singular vectors of the residual log
    truths of the other worlds (spec §14.3.3).
    """
    if _PCA is None:
        raise RuntimeError("the inputs of the PCA line are not set")
    rates, residuals, basis, weights, ks = _PCA
    _, _, right = np.linalg.svd(np.delete(residuals, i, axis=0), full_matrices=False)
    ceilings = []
    for kp in ks:
        extended = sparse.hstack([basis, sparse.csr_array(right[:kp].T)], format="csr")
        projection = kl_projection(sparse.csr_array(extended), rates[i], weights)
        ceilings.append(float(score(projection.rate, rates[i], weights)))
    return ceilings


def pca_line(
    level: int,
    worlds: Sequence[int],
    workers: int,
    *,
    n_policies: int = N_POLICIES,
    ks: Sequence[int] = PCA_KS,
) -> dict[str, Any]:
    """Compute the global-PCA second line of FR2 for one level (spec §14.3.3).

    `ks` above the number of other worlds are left out (a rehearsal on few
    worlds); worlds that raise `WorldError` are left out and counted.
    """
    check_tuning_worlds("fr2", worlds)
    start = time.perf_counter()
    common = common_sample(level, n_policies)
    truths: dict[int, FloatArray] = {}
    for _, (dgp_seed, rate, _, _) in run_jobs(
        world_rates,
        [(level, w) for w in worlds],
        workers,
        initializer=_set_common,
        initargs=(common,),
    ):
        if rate is not None:
            truths[dgp_seed] = rate
    _set_common(None)
    rates = np.vstack([truths[w] for w in worlds if w in truths])
    count = rates.shape[0]
    used = tuple(kp for kp in ks if kp <= count - 1)
    if not used:
        raise ValueError(f"the PCA line needs more than {min(ks)} worlds, got {count}")
    logs = np.log(rates)
    weights = common.exposure
    design, _ = additive_class_design(common.X)
    basis = sparse.csr_array(design, dtype=np.float64)
    gram = np.asarray((basis.T @ (sparse.diags_array(weights) @ basis)).toarray())
    inverse = np.linalg.pinv(gram, rcond=PINV_RCOND, hermitian=True)
    coef = inverse @ (basis.T @ (weights[:, None] * logs.T))
    residuals = np.asarray(logs - (basis @ coef).T, dtype=np.float64)  # r_k = l_k - P_B l_k
    p_b = basis.shape[1]
    ceilings = np.empty((count, len(used)), dtype=np.float64)
    for i, values_i in run_jobs(
        pca_world,
        range(count),
        workers,
        initializer=_set_pca,
        initargs=(rates, residuals, basis, weights, used),
    ):
        ceilings[i] = values_i
    means = {kp: float(np.mean(ceilings[:, j])) for j, kp in enumerate(used)}
    values = {kp: means[kp] - (p_b + kp) * PCA_COST for kp in used}
    best = max(used, key=lambda kp: values[kp])
    return {
        "kind": "pca",
        "level": level,
        "k": best,
        "mean_ceiling": means[best],
        "fr2_pca": values[best],
        "by_k": {str(kp): values[kp] for kp in used},
        "columns": p_b,
        "first": min(worlds),
        "last": max(worlds),
        "n": count,
        "seconds": round(time.perf_counter() - start, 3),
        "n_policies": n_policies,
        "version": insbench.__version__,
    }


# --- S_ref and the rules --------------------------------------------------------------------


def family_lines(lines: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the lines of the family of insbench, leaving out those of the wide family.

    A line of this tool has no ``structure``; a line of the tuning runs
    (D-215 to D-217) has ``"narrow"``, the family of insbench, or ``"wide"``.
    """
    return [line for line in lines if line.get("structure", "narrow") == "narrow"]


def is_preset_line(row: Mapping[str, Any]) -> bool:
    """Return whether a ``score_table.py`` line belongs to a task ``t(L, w)``: no override.

    ``S_ref`` is defined on the presets. The lines of the wide family in the
    files of its tuning runs name their knob in ``overrides``, so none counts;
    the lines of the family of insbench in these files have none.
    """
    overrides = row.get("overrides") or "{}"
    return not (json.loads(overrides) if isinstance(overrides, str) else overrides)


def level_competitors(level: int) -> tuple[str, ...]:
    """Return the baselines of ``S_ref`` at `level` (spec §14.3.4)."""
    return tuple(m for m in COMPETITORS if m != "PoissonGLMM" or level in GLMM_LEVELS)


def _positive(value: Any) -> float:
    """Return ``max(S, 0)``; a missing or NaN Score counts as 0."""
    if value is None:
        return 0.0
    number = float(value)
    return max(number, 0.0) if math.isfinite(number) else 0.0


SPLITS = ("random", "out_of_time")
"""Splits of ``S_ref``: the random split of ``t(L, w)``; out of time for the cell `L4T`."""


def _baseline_scores(row: Mapping[str, Any], level: int, split: str) -> dict[str, Any]:
    """Return the Score of every baseline of ``S_ref`` a ``score_table.py`` line has.

    Out of time (level 4 only) the Scores are those of the fits of criterion
    L4.1 on the observed ``split("out_of_time", 0.2)``.
    """
    if split == "random":
        return {name: row[name] for name in level_competitors(level) if name in row}
    entries = row.get("level4", {}).get("models", {})
    return {
        name: entries[name]["out_of_time"].get("score")
        for name in level_competitors(level)
        if "out_of_time" in entries.get(name, {})
    }


def _s_ref_scores(
    rows: Iterable[Mapping[str, Any]],
    level: int,
    worlds: Iterable[int],
    split: str = "random",
) -> dict[int, dict[str, Any]]:
    """Return ``world -> baseline -> Score`` of the lines that count for ``S_ref``.

    Lines of this level without overrides, of sample seed 0 and with at least
    one fitted baseline (a ``--ceilings-only`` line does not count); the last
    line of a world wins.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    wanted = set(worlds)
    chosen: dict[int, dict[str, Any]] = {}
    for row in rows:
        if (
            row.get("level") == level
            and row.get("seed") == SAMPLE_SEED
            and row.get("dgp_seed") in wanted
            and is_preset_line(row)
        ):
            scores = _baseline_scores(row, level, split)
            if scores:
                chosen[int(row["dgp_seed"])] = scores
    return chosen


def baseline_means(
    rows: Iterable[Mapping[str, Any]],
    level: int,
    worlds: Iterable[int],
    split: str = "random",
) -> tuple[dict[str, float], int]:
    """Return the mean of ``max(S_b, 0)`` of every baseline ``b`` that all lines have.

    Returns
    -------
    tuple
        ``({baseline: mean}, number of tasks)``.
    """
    chosen = _s_ref_scores(rows, level, worlds, split)
    means = {
        model: float(np.mean([_positive(scores[model]) for scores in chosen.values()]))
        for model in level_competitors(level)
        if chosen and all(model in scores for scores in chosen.values())
    }
    return means, len(chosen)


def s_ref(
    rows: Iterable[Mapping[str, Any]],
    level: int,
    worlds: Iterable[int],
    split: str = "random",
) -> tuple[float, str | None, int]:
    """Return ``S_ref`` of the tasks ``t(level, w)``, w in `worlds` (spec §14.3.4).

    The largest over the baselines of `baseline_means` (at level 4 the Score
    of a line is that of the observed data; with ``split="out_of_time"`` that
    of the out-of-time split, the cell `L4T`).

    Returns
    -------
    tuple
        ``(S_ref, the best baseline, number of tasks)``; ``(nan, None, n)``
        without a usable line.
    """
    means, n = baseline_means(rows, level, worlds, split)
    if not means:
        return math.nan, None, n
    best = max(means, key=lambda model: means[model])  # ties: the first of COMPETITORS
    return means[best], best, n


def s_ref_gaps(
    rows: Iterable[Mapping[str, Any]],
    level: int,
    worlds: Iterable[int],
    split: str = "random",
) -> list[str]:
    """Return what is missing for ``S_ref``: worlds without a line, baselines without a Score.

    ``S_ref`` is a maximum over baselines, so a missing one makes it too small:
    no rule is judged and no mark written with a gap.
    """
    wanted = sorted(set(worlds))
    chosen = _s_ref_scores(rows, level, wanted, split)
    absent = [w for w in wanted if w not in chosen]
    gaps = [f"worlds {_shown(absent)}"] if absent else []
    for model in level_competitors(level):
        without = [w for w in sorted(chosen) if model not in chosen[w]]
        if without:
            gaps.append(f"{model} in worlds {_shown(without)}")
    return gaps


def s_ref_table(rows: Sequence[Mapping[str, Any]], worlds: Iterable[int] = TASK_WORLDS) -> str:
    """Return the Markdown table of ``S_ref(L)`` with the mean of every baseline.

    One row per level with lines, and one for the cell `L4T` (level 4,
    ``split="out_of_time"``); an incomplete row says what is missing.
    """
    wanted = tuple(worlds)
    out = [
        "| Level or cell | Tasks | "
        + " | ".join(f"`{name}`" for name in COMPETITORS)
        + " | S_ref | Cap (S_ref - 0.08) | Missing |",
        "| --- | --- | " + "--- | " * len(COMPETITORS) + "--- | --- | --- |",
    ]
    targets = [(str(level), level, "random") for level in LEVELS] + [("L4T", 4, "out_of_time")]
    for label, level, split in targets:
        means, n = baseline_means(rows, level, wanted, split)
        if not n:
            continue
        value, best, _ = s_ref(rows, level, wanted, split)
        cells = [
            f"{means[m]:.4f}" if m in means else "n/a" if m in level_competitors(level) else ""
            for m in COMPETITORS
        ]
        gaps = "; ".join(s_ref_gaps(rows, level, wanted, split)) or "—"
        out.append(
            f"| {label} | {n} | "
            + " | ".join(cells)
            + f" | {_cell(value)} ({best or '—'}) | {_cell(value - FR1_MARGIN)} | {gaps} |"
        )
    return "\n".join(out)


# --- commands -------------------------------------------------------------------------------


def run_fr1(
    path: str,
    levels: Sequence[int],
    worlds: Sequence[int],
    workers: int,
    *,
    n_policies: int = N_POLICIES,
) -> int:
    """Append the FR1 lines of every level not yet in `path`; return the lines written."""
    chosen = check_tuning_worlds("fr1", worlds)
    if len(chosen) < 2:
        raise ValueError("fr1 needs at least two worlds")
    done = {
        (line["level"], line["first"], line["last"], line.get("n_policies"))
        for line in family_lines(read_lines(path))
        if line.get("kind") == "fr1"
    }
    written = 0
    for level in levels:
        if (level, min(chosen), max(chosen), n_policies) in done:
            continue
        written += append_lines(path, fr1_lines(level, chosen, workers, n_policies=n_policies))
    return written


def run_fr2(
    path: str,
    levels: Sequence[int],
    worlds: Sequence[int],
    workers: int,
    *,
    dictionary_worlds: Sequence[int] = DICTIONARY_WORLDS,
    k: int = K_DIR,
    pca: bool = False,
    pca_worlds: Sequence[int] = FR1_WORLDS,
    n_policies: int = N_POLICIES,
) -> int:
    """Append the FR2 task lines (and with `pca` the second line) not yet in `path`.

    Failed tasks are raised together after the second lines, which do not need them.
    """
    tasks = check_tuning_worlds("fr2", worlds)
    dictionary = check_tuning_worlds("fr2", dictionary_worlds)
    check_task_worlds(tasks, dictionary)
    if pca:
        check_tuning_worlds("fr2", pca_worlds)
    before = len(read_lines(path))
    lines = family_lines(read_lines(path))
    label = f"{min(dictionary)}-{max(dictionary)}"
    done = {
        (line["level"], line["dgp_seed"], line["dictionary_worlds"], line["k"])
        for line in lines
        if line.get("kind") == "task" and line.get("n_policies", N_POLICIES) == n_policies
    }
    jobs = [
        (level, w, dictionary, k, n_policies)
        for level in levels
        for w in tasks
        if (level, w, label, k) not in done
    ]
    failure: RuntimeError | None = None
    try:
        append_lines(path, (line for _, line in run_jobs(fr2_task, jobs, workers)))
    except RuntimeError as error:
        failure = error
    if pca:
        span = (min(pca_worlds), max(pca_worlds), n_policies)
        pca_done = {
            line["level"]
            for line in lines
            if line.get("kind") == "pca"
            and (line["first"], line["last"], line["n_policies"]) == span
        }
        for level in levels:
            if level not in pca_done:
                append_lines(path, [pca_line(level, pca_worlds, workers, n_policies=n_policies)])
    if failure is not None:
        raise failure
    return len(read_lines(path)) - before


def run_confirm(path: str, registered: str, workers: int, *, decisions: Path | None = None) -> int:
    """W3 on the family worlds 10000-10999, after the registration entry (spec §14.14.1).

    For every level 0-4 the ``fr1`` lines with ``N_w = 1000``.

    Raises
    ------
    ValueError
        If the registration entry `registered` is not in the decision log.
    """
    check_registration("confirm", registered, decisions)
    done = confirmed_levels(read_lines(path))
    written = 0
    for level in LEVELS:
        if level not in done:
            written += append_lines(
                path, fr1_lines(level, tuple(FAMILY_WORLDS), workers, family=True)
            )
    return written


def confirmed_levels(lines: Iterable[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Return the ``fr1`` line of ``confirm`` of every level that has one (the last one wins)."""
    return {
        line["level"]: line
        for line in family_lines(lines)
        if line.get("kind") == "fr1" and line.get("first") == FAMILY_WORLDS.start
    }


def cell_rows(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, dict[str, float]]]:
    """Group the scored reference rows of the open tasks: cell -> row -> task -> Score.

    A line is ``{"row": <name>, "task": <label>, "score": <frequency Score>}``
    (lines with another ``"target"`` than ``"frequency"`` are ignored); only
    open tasks (``<cell>-O<ww>``) count.
    """
    out: dict[str, dict[str, dict[str, float]]] = {}
    for row in rows:
        if row.get("target", "frequency") != "frequency":
            continue
        match = OPEN_LABEL.match(str(row.get("task", "")))
        if match is None:
            continue
        cell = match["cell"]
        out.setdefault(cell, {}).setdefault(str(row["row"]), {})[str(row["task"])] = (
            math.nan if row.get("score") is None else float(row["score"])
        )
    return out


def fr2_of_cell(level: int, rows: Mapping[str, Mapping[str, float]]) -> tuple[float, float, float]:
    """Return ``(mean max(S_dict, 0), S_ref(T_cell), FR2)`` of one cell (spec §14.3.4)."""
    tasks = sorted(rows.get(DICTIONARY_ROW, {}))
    if not tasks:
        return math.nan, math.nan, math.nan
    mean_dict = float(np.mean([_positive(rows[DICTIONARY_ROW][t]) for t in tasks]))
    reference = math.nan
    for name, model in ROW_BASELINES.items():
        if model == "PoissonGLMM" and level not in GLMM_LEVELS:
            continue
        scores = rows.get(name, {})
        if not all(t in scores for t in tasks):
            continue
        value = float(np.mean([_positive(scores[t]) for t in tasks]))
        reference = value if math.isnan(reference) else max(reference, value)
    return mean_dict, reference, mean_dict - reference


def missing_rows(label: str, level: int, rows: Mapping[str, Mapping[str, float]]) -> list[str]:
    """Return the reference rows of a cell that lack a Score on one of its `OPEN_TASKS` tasks."""
    names = [DICTIONARY_ROW]
    names += [n for n, m in ROW_BASELINES.items() if m in level_competitors(level)]
    tasks = [f"{label}-O{w:02d}" for w in range(1, OPEN_TASKS + 1)]
    out = []
    for name in names:
        absent = [t for t in tasks if t not in rows.get(name, {})]
        if absent:
            out.append(f"{name} on {', '.join(absent[:MAX_SHOWN])}")
    return out


@dataclass(frozen=True)
class CellVerdict:
    """The two rules on one cell of the suite and the numbers behind them (spec §14.3.4)."""

    level: int
    """Level of the cell."""
    n_worlds: int
    """Worlds in FR1, ``N_w``: those of the confirmation that were built."""
    fr1: float
    """FR1 of the confirmation at the level."""
    reference: float
    """``S_ref(L)`` of the tuning tasks 0-19."""
    mean_dict: float
    """Mean of ``max(S_dict, 0)`` over the 8 open tasks of the cell."""
    cell_reference: float
    """``S_ref(T_cell)`` on the same tasks."""
    fr2: float
    """``mean_dict - cell_reference``."""

    @property
    def cap(self) -> float:
        """``S_ref(L) - FR1_MARGIN``, the largest FR1 for which R-FR1 holds."""
        return self.reference - FR1_MARGIN

    @property
    def rule_fr1(self) -> bool:
        """Whether R-FR1 holds for the level."""
        return self.fr1 <= self.cap

    @property
    def rule_fr2(self) -> bool:
        """Whether R-FR2 holds for the cell."""
        return self.fr2 <= FR2_LIMIT

    @property
    def informative(self) -> bool:
        """The mark: R-FR1 fails for the level or R-FR2 fails for the cell (spec §14.3.6)."""
        return not (self.rule_fr1 and self.rule_fr2)


def check_confirmation(line: Mapping[str, Any]) -> tuple[float, int]:
    """Return ``(FR1, N_w)`` of a confirmation line, or refuse it.

    Raises
    ------
    ValueError
        If the worlds in FR1 and those left out for a `WorldError` are not
        together the 1000 family worlds, or if FR1 is not finite: no rule can
        be judged on such a line, and a NaN would read as a failed R-FR1.
    """
    level, n = line["level"], int(line.get("n", 0))
    errors = len(line.get("world_errors", ()))
    if n + errors != len(FAMILY_WORLDS):
        raise ValueError(
            f"the confirmation of level {level} has {n} worlds and {errors} world errors, "
            f"not the {len(FAMILY_WORLDS)} worlds "
            f"{FAMILY_WORLDS.start}-{FAMILY_WORLDS.stop - 1}"
        )
    value = math.nan if line.get("fr1") is None else float(line["fr1"])
    if not math.isfinite(value):
        raise ValueError(f"the confirmation of level {level} has no finite FR1")
    return value, n


def judge_cells(
    confirm_lines: Iterable[dict[str, Any]],
    score_lines: Sequence[Mapping[str, Any]],
    reference_rows: Iterable[Mapping[str, Any]],
) -> dict[str, CellVerdict]:
    """Judge R-FR1 and R-FR2 on every cell (spec §14.3.4).

    R-FR1 takes FR1 of the confirmation against ``S_ref`` of the tuning tasks
    0-19, R-FR2 the scored reference rows of the cell's open tasks.

    Raises
    ------
    ValueError
        If a level has no confirmation line, one that `check_confirmation`
        refuses or an incomplete ``S_ref``, or a cell lacks a scored row on one
        of its 8 open tasks.
    """
    confirmed = confirmed_levels(confirm_lines)
    by_cell = cell_rows(reference_rows)
    out: dict[str, CellVerdict] = {}
    for label, level in CELLS.items():
        if level not in confirmed:
            raise ValueError(f"no confirmation fr1 line for level {level}")
        reference, _, _ = s_ref(score_lines, level, TASK_WORLDS)
        gaps = s_ref_gaps(score_lines, level, TASK_WORLDS)
        if gaps:
            raise ValueError(f"no S_ref for level {level} in --scores: missing {'; '.join(gaps)}")
        fr1, n_worlds = check_confirmation(confirmed[level])
        if label not in by_cell:
            raise ValueError(f"no scored reference rows of the open tasks of cell {label!r}")
        missing = missing_rows(label, level, by_cell[label])
        if missing:
            raise ValueError(f"cell {label!r}: no Score of {'; '.join(missing)} in --rows")
        mean_dict, cell_reference, fr2 = fr2_of_cell(level, by_cell[label])
        out[label] = CellVerdict(level, n_worlds, fr1, reference, mean_dict, cell_reference, fr2)
    return out


def marks(
    confirm_lines: Iterable[dict[str, Any]],
    score_lines: Sequence[Mapping[str, Any]],
    reference_rows: Iterable[Mapping[str, Any]],
) -> dict[str, bool]:
    """Return ``family_informative`` of every cell (spec §14.3.6), from `judge_cells`."""
    verdicts = judge_cells(confirm_lines, score_lines, reference_rows)
    return {label: verdict.informative for label, verdict in verdicts.items()}


def mark_table(verdicts: Mapping[str, CellVerdict]) -> str:
    """Return what ``mark`` reports: a Markdown table of the cells, then ``S_ref(L)`` in full.

    ``S_ref(L)`` is printed in full precision because the registration entry of
    W3 fixes it (spec §14.14.1): the two must agree before the marks are written.
    """
    out = [
        "| Cell | Level | N_w | FR1 | S_ref(L) | Cap | R-FR1 (W3) | Mean max(S_dict, 0) "
        "| S_ref(cell) | FR2 | R-FR2 (W4) | family_informative |",
        "|" + " --- |" * 12,
    ]
    for label, v in verdicts.items():
        out.append(
            f"| `{label}` | {v.level} | {v.n_worlds} | {_cell(v.fr1)} | {_cell(v.reference)} | "
            f"{_cell(v.cap)} | {_verdict(v.fr1, v.cap)} | {_cell(v.mean_dict)} | "
            f"{_cell(v.cell_reference)} | {_cell(v.fr2)} | {_verdict(v.fr2, FR2_LIMIT)} | "
            f"{'true' if v.informative else 'false'} |"
        )
    references = {v.level: v.reference for v in verdicts.values()}
    full = ", ".join(f"level {level} {value!r}" for level, value in sorted(references.items()))
    return "\n".join([*out, "", f"S_ref(L) to compare with the registration entry: {full}"])


def canonical_json(value: object) -> str:
    """Return the canonical JSON text of the ledger and rules files (spec §14.9) plus a newline."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return text + "\n"


def write_marks(rules_path: str | Path, values: Mapping[str, bool]) -> None:
    """Set ``cells.<label>.family_informative`` once in the rules file (spec §14.3.6).

    Raises
    ------
    ValueError
        ``f"family_informative is set once; cell {label!r} already has it"`` if
        a cell has a value other than ``null``; or if the file lacks a cell.
    """
    file = Path(rules_path)
    document = json.loads(file.read_text(encoding="utf-8"))
    cells = document.get("cells")
    if not isinstance(cells, dict):
        raise ValueError(f"{file}: no 'cells' object")
    for label in values:
        if label not in cells or not isinstance(cells[label], dict):
            raise ValueError(f"{file}: no cell {label!r}")
        if cells[label].get("family_informative") is not None:
            raise ValueError(f"family_informative is set once; cell {label!r} already has it")
    for label, value in values.items():
        cells[label]["family_informative"] = bool(value)
    file.write_text(canonical_json(document), encoding="utf-8")


def _cell(value: float, digits: int = 4) -> str:
    return "—" if value is None or not math.isfinite(value) else f"{value:.{digits}f}"


def _latest(lines: Iterable[dict[str, Any]], *names: str) -> list[dict[str, Any]]:
    """Return the last line of every combination of the fields `names`."""
    return list({tuple(line.get(name) for name in names): line for line in lines}.values())


def _verdict(value: float, limit: float) -> str:
    if not (math.isfinite(value) and math.isfinite(limit)):
        return "—"
    return "holds" if value <= limit else "fails"


def summary(fr1_path: str, fr2_path: str, scores_paths: str | Sequence[str]) -> str:
    """Return the tables of spec §14.3.7 from the files of ``fr1``, ``fr2`` and score_table.

    Parameters
    ----------
    fr1_path, fr2_path : str
        Output files of ``fr1`` (or ``confirm``) and ``fr2``.
    scores_paths : str or sequence of str
        One or more ``score_table.py`` files of the tasks ``t(L, w)``, for
        example one per level.

    Returns
    -------
    str
        Markdown: ``S_ref(L)`` (`s_ref_table`), FR1, FR2 and the cells. A
        rule is judged only with a complete ``S_ref``; what is missing is
        said in its table. Lines of the wide family are left out, and their
        number is said (`family_lines`).
    """
    fr1_read, fr2_read = read_lines(fr1_path), read_lines(fr2_path)
    fr1_all, fr2_all = family_lines(fr1_read), family_lines(fr2_read)
    paths = [scores_paths] if isinstance(scores_paths, str) else list(scores_paths)
    scores = [line for path in paths for line in read_lines(path)]
    out = ["## S_ref (spec §14.3.4)", "", s_ref_table(scores), "", "## FR1", ""]
    out.append("| Level | Worlds | N_w | FR1 | Median | Above cap | S_ref | Cap | R-FR1 |")
    out.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    keys = ("level", "first", "last", "n_policies")
    for line in sorted(
        _latest((x for x in fr1_all if x.get("kind") == "fr1"), *keys),
        key=lambda x: (x["first"], x["level"]),
    ):
        level = line["level"]
        reference, best, _ = s_ref(scores, level, TASK_WORLDS)
        gaps = s_ref_gaps(scores, level, TASK_WORLDS)
        cap = reference - FR1_MARGIN
        worlds = _latest(
            (
                x
                for x in fr1_all
                if x.get("kind") == "world"
                and x["level"] == level
                and line["first"] <= x["dgp_seed"] <= line["last"]
                and x.get("n_policies") == line.get("n_policies")
            ),
            "dgp_seed",
        )
        built = [x["score"] for x in worlds if x.get("score") is not None]
        above = (
            float(np.mean([s > cap for s in built])) if built and math.isfinite(cap) else math.nan
        )
        verdict = "— (S_ref incomplete)" if gaps else _verdict(line["fr1"], cap)
        out.append(
            f"| {level} | {line['first']}-{line['last']} | {line['n']} | "
            f"{_cell(line['fr1'])} | {_cell(line['median'])} | {_cell(above, 3)} | "
            f"{_cell(reference)} ({best or '—'}) | {_cell(cap)} | {verdict} |"
        )
    out += ["", "## FR2", ""]
    out.append("| Level | Tasks | Mean max(S_dict, 0) | S_ref | FR2 | R-FR2 | FR2_PCA (k) |")
    out.append("| --- | --- | --- | --- | --- | --- | --- |")
    groups: dict[int, dict[int, dict[str, Any]]] = {}
    for line in fr2_all:
        if line.get("kind") == "task":
            groups.setdefault(line["level"], {})[line["dgp_seed"]] = line
    pcas = {x["level"]: x for x in fr2_all if x.get("kind") == "pca"}
    for level in sorted(set(groups) | set(pcas)):
        pca = pcas.get(level)
        pca_text = "—" if pca is None else f"{_cell(pca['fr2_pca'])} ({pca['k']})"
        tasks = groups.get(level, {})
        if not tasks:
            out.append(f"| {level} | — | — | — | — | — | {pca_text} |")
            continue
        chosen = sorted(tasks)
        mean_dict = float(np.mean([_positive(tasks[w]["score_dict"]) for w in chosen]))
        reference, best, n = s_ref(scores, level, chosen)
        gaps = s_ref_gaps(scores, level, chosen)
        fr2 = mean_dict - reference
        if gaps:
            verdict = "— (S_ref incomplete)"
        elif chosen != list(TASK_WORLDS):
            verdict = f"— ({len(chosen)} of {len(TASK_WORLDS)} tasks)"
        else:
            verdict = _verdict(fr2, FR2_LIMIT)
        out.append(
            f"| {level} | {_ranges(chosen)} ({len(chosen)}; S_ref on {n}) | "
            f"{_cell(mean_dict)} | {_cell(reference)} ({best or '—'}) | {_cell(fr2)} | "
            f"{verdict} | {pca_text} |"
        )
    out += ["", "## Cells", ""]
    out.append("| Cell | Level | R-FR1 (confirmation) | R-FR2 | family_informative |")
    out.append("| --- | --- | --- | --- | --- |")
    confirmed = confirmed_levels(fr1_all)
    for label, level in CELLS.items():
        confirmation = confirmed.get(level)
        reference, _, _ = s_ref(scores, level, TASK_WORLDS)
        if confirmation is None or s_ref_gaps(scores, level, TASK_WORLDS):
            rule = "pending (W3)"
        else:
            rule = _verdict(confirmation["fr1"], reference - FR1_MARGIN)
        out.append(f"| {label} | {level} | {rule} | pending (W4) | pending |")
    left_out = len(fr1_read) + len(fr2_read) - len(fr1_all) - len(fr2_all)
    if left_out:
        out += ["", f"Left out: {left_out} lines of the wide family (D-217)."]
    label = f"{DICTIONARY_WORLDS.start}-{DICTIONARY_WORLDS.stop - 1}"
    used = sorted({x["dictionary_worlds"] for x in fr2_all if x.get("dictionary_worlds")})
    if used and used != [label]:
        out += ["", f"**not the protocol dictionary**: worlds {', '.join(used)}, not {label}."]
    sizes = sorted({x["k"] for x in fr2_all if x.get("kind") == "task" and x.get("k")})
    if sizes and sizes != [K_DIR]:
        out += ["", f"**not the protocol k**: {sizes} directions per pair, not {K_DIR}."]
    small = sorted({x["n_policies"] for x in [*fr1_all, *fr2_all] if x.get("n_policies")})
    if small and small != [N_POLICIES]:
        out += ["", f"**not the protocol size**: n_policies {small}, not {N_POLICIES} (rehearsal)."]
    return "\n".join(out)


def _ranges(values: Sequence[int]) -> str:
    """Return sorted ints as ranges, ``0-3, 7``."""
    parts: list[list[int]] = []
    for value in values:
        if parts and value == parts[-1][1] + 1:
            parts[-1][1] = value
        else:
            parts.append([value, value])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in parts)


# --- command line ---------------------------------------------------------------------------


def parse_range(text: str) -> range:
    """Parse ``A-B`` (inclusive) into a range."""
    match = re.fullmatch(r"(\d+)-(\d+)", text)
    if match is None or int(match[2]) < int(match[1]):
        raise argparse.ArgumentTypeError(f"expected A-B with A <= B, got {text!r}")
    return range(int(match[1]), int(match[2]) + 1)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fr1", "fr2"):
        sub = commands.add_parser(name, help=f"compute {name.upper()} on tuning worlds")
        sub.add_argument("path", help="output file, JSON lines (appended, resumable)")
        sub.add_argument("--levels", type=int, nargs="+", default=list(LEVELS))
        sub.add_argument("--first", type=int, default=0)
        sub.add_argument("--last", type=int, default=99 if name == "fr1" else 19)
        sub.add_argument("--workers", type=int, default=1)
        sub.add_argument(
            "--n-policies",
            type=int,
            default=N_POLICIES,
            help="policies per task (default 200000; smaller only for smoke runs)",
        )
        if name == "fr2":
            sub.add_argument(
                "--dictionary-worlds",
                type=parse_range,
                default=DICTIONARY_WORLDS,
                metavar="A-B",
                help="dictionary worlds (default 20-99)",
            )
            sub.add_argument("--k", type=int, default=K_DIR, help="directions per pair")
            sub.add_argument("--pca", action="store_true", help="add the global-PCA line")
            sub.add_argument(
                "--pca-worlds",
                type=parse_range,
                default=FR1_WORLDS,
                metavar="A-B",
                help="worlds of the PCA line (default 0-99)",
            )
    summary_parser = commands.add_parser("summary", help="print the tables of spec §14.3.7")
    summary_parser.add_argument("fr1_path")
    summary_parser.add_argument("fr2_path")
    summary_parser.add_argument(
        "--scores",
        required=True,
        nargs="+",
        help="score_table.py files of the tasks 0-19 (for example one per level)",
    )
    confirm_parser = commands.add_parser("confirm", help="W3 on worlds 10000-10999")
    confirm_parser.add_argument("path")
    confirm_parser.add_argument("--registered", required=True, metavar="D-NNN")
    confirm_parser.add_argument("--workers", type=int, default=1)
    mark_parser = commands.add_parser("mark", help="the mark family-informative of every cell")
    mark_parser.add_argument("--confirm", required=True, dest="confirm_path")
    mark_parser.add_argument("--scores", required=True, nargs="+")
    mark_parser.add_argument("--rows", required=True)
    mark_parser.add_argument("--registered", required=True, metavar="D-NNN")
    mark_parser.add_argument("--rules", required=True)
    mark_parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    if getattr(args, "workers", 1) < 1:
        parser.error("--workers must be at least 1")
    if args.command in ("fr1", "fr2"):
        if args.last < args.first:
            parser.error("--last must not be smaller than --first")
        unknown = sorted(set(args.levels) - set(LEVELS))
        if unknown:
            parser.error(f"--levels must be among {LEVELS}, got {unknown}")
        if args.n_policies < 1_000:
            parser.error("--n-policies must be at least 1000")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested command.

    Exit status 2 on a refusal (`ValueError`), 1 if jobs failed (`RuntimeError`;
    the finished lines are kept and the same command resumes), otherwise 0.
    """
    args = parse_args(argv)
    try:
        if args.command == "fr1":
            count = run_fr1(
                args.path,
                sorted(set(args.levels)),
                range(args.first, args.last + 1),
                args.workers,
                n_policies=args.n_policies,
            )
            print(f"wrote {count} lines to {args.path}")
        elif args.command == "fr2":
            count = run_fr2(
                args.path,
                sorted(set(args.levels)),
                range(args.first, args.last + 1),
                args.workers,
                dictionary_worlds=args.dictionary_worlds,
                k=args.k,
                pca=args.pca,
                pca_worlds=args.pca_worlds,
                n_policies=args.n_policies,
            )
            print(f"wrote {count} lines to {args.path}")
        elif args.command == "summary":
            print(summary(args.fr1_path, args.fr2_path, args.scores))
        elif args.command == "confirm":
            count = run_confirm(args.path, args.registered, args.workers)
            print(f"wrote {count} lines to {args.path}")
        else:
            check_registration("mark", args.registered)
            verdicts = judge_cells(
                read_lines(args.confirm_path),
                [line for path in args.scores for line in read_lines(path)],
                read_lines(args.rows),
            )
            print(mark_table(verdicts), file=sys.stderr)
            values = {label: verdict.informative for label, verdict in verdicts.items()}
            print(json.dumps(values, sort_keys=True))
            if args.write:
                write_marks(args.rules, values)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except RuntimeError as error:  # jobs that failed; the finished lines are in the file
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
