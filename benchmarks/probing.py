"""What the published hidden numbers can leak: selection and probing, measured (spec §14.8.7).

The leaderboard publishes a hidden cell as a mean and a spread to 0.01, with the
floor at 0 per world and whole cells only. This tool measures, on the 48 open
tasks of the suite and with fitted models, what an actor can still gain, so that
the residual on the rules page is a measurement. It is defensive: it scores open
tasks with their public truth, needs no key and never touches a hidden task.

Definitions (1 to 4 fixed before the first run, except the row ``baseline-glmm`` and the
last point of 2; 5 added after it; ``W`` = 8 open worlds of a cell)

1.  Selection. ``S[v, w]`` is the floored Score of candidate ``v`` in world ``w``.
    The candidates of a family are one reference row and its variants
    (`VARIANTS`), all fitted on the same training part.

    * ``sigma_I``, the interaction sd: the root of the residual mean square of
      the layout candidate x world, ``MS = sum(r**2) / ((V-1)(W-1))`` with
      ``r = S - row mean - column mean + mean``. ``MS`` is the average over all
      pairs of candidates of ``var(difference) / 2``.
    * Its 95 % interval is that of a chi-square with Box's degrees of freedom
      ``(W-1) tr(C)**2 / tr(C**2)``, ``C`` the covariance of the residuals of
      the candidates over worlds: candidates that move together count once.
      They never exceed the nominal ``(V-1)(W-1)``.
    * ``sigma_c = sigma_I / sqrt(12)``: the part of a hidden cell mean that is
      the luck of the 12 hidden worlds; what the open mean does not predict if
      it shows the merit of a candidate without error. ``sigma_c_upper =
      sigma_I * sqrt(1/12 + 1/8)``: the same if the open mean of 8 worlds is all
      that is known of the merit. The definition of the section lies between.
    * Gain of choosing the best of ``k``: ``sigma_c * E[max of k normals]``, for
      independent candidates of equal merit: an upper bound for given ``sigma_c`` and
      one candidate for all worlds of a cell. Definition 5 leaves that restriction.
    * Resampling: 12 hidden and 8 open worlds are drawn with replacement from the
      8 worlds. ``luck`` is the hidden mean of the candidate with the best hidden
      mean, minus its mean over the 8 worlds; ``over_open`` is that hidden mean
      minus the one of the candidate with the best open mean.
    * ``on the grid``: the gain when only the mean rounded to 0.01 is seen and a
      tie is broken at random, averaged over the place of the grid.
2.  Value of exact knowledge. The prediction of a model is raked (30 sweeps) until
    the totals of ``e * truth`` of the blocks of an option hold; the gain is the
    difference of the task Score. Models: ``baseline-lightgbm`` (the strong one),
    ``baseline-glm`` and, for the frequency, ``baseline-glmm``, which equals the
    GLM at levels 0 to 2 and does not overfit the two code columns at 3 and 4
    (added after a trial on two tasks).

    * Options: ``total``, the world total; ``deciles``, ten blocks of equal size
      by the model's own prediction; ``one_way``, the one-way totals of the ten
      columns of level 0 (numeric columns in ten quantile blocks, a missing value
      its own block); ``one_way_deciles``, both; ``one_way_all``, at levels 3 and
      4, with the columns ``vehicle_model`` and ``postcode`` as well. Columns
      ``aux_*`` are never used, nor is the start date.
    * To +-d: every total times ``exp(U(-d, d))``, independent, mean of 3 draws.
    * Bits per number: ``max(0, log2(6 s / (2 d)))``, ``s`` the root mean square of
      ``log(true total / total of the model)`` over the blocks, weighted by the
      true total; for ``total`` over the 8 worlds. Bits per world: times the
      number of blocks that hold a policy.
    * The exposure is the clean one, also at level 4 (in favour of the prober).
    * ``recalibrated``: the same after a correction that costs no hidden number.
      The prediction is multiplied, by its own deciles, with ``exp`` of the mean of
      ``log(true total / total of the model)`` of that decile over the other seven
      open worlds of the cell. Added after a first look at section 2: some models
      are off by the same factor in every world, which the open tasks tell anyone.
3.  Precision of a probe. The Score is affine in ``L_B = sum(e * lambda)`` of a
    block ``B`` whose predictions are multiplied by ``exp(a)``, with the slope
    ``2 a / (W_e Excess(c*))``, ``W_e = sum(e)``.

    * One world's Score is read to half of ``0.01 sqrt(12)``: the other eleven
      worlds are floored on purpose and the spread of the cell is read.
    * ``a`` is as large as the floor (Score of the world >= 0) and the format
      range of a prediction allow, upwards (``a > 0``) and downwards (``a < 0``).
      The relative error of ``L_B`` is the half-width over ``slope * L_B``. The
      Score without the probe and ``Excess(c*)`` count as known (in favour of
      the prober). Blocks are random policies with the share 1 %, 10 %, 50 % or
      100 % of the claims that the model expects.
    * One policy: the change of the Score when its prediction is doubled, over all
      test policies; and the term ``slope * e_i * lambda_i`` when its prediction
      is set to the lower limit of the format, the largest one-policy signal.
4.  Actors: 3, 12, 90 and 1,095 scored submissions. Selection gain: section 1 for
    the family ``lightgbm``. Bits per hidden cell: ``log2(13)`` per submission
    through ``n_floored``; the ceiling of everything published for a cell is
    ``log2(101 * 53 * 13)``. Probing gain on a cell mean: the upper concave
    envelope of the options (mean bits per world, mean gain of the floored
    Scores) at one twelfth of the bits, so that an actor may mix options and
    probe some worlds only; for the models ``as fitted`` and ``recalibrated``. The
    options are a menu, not all that is possible: definition 5 finds better ones.
5.  Stronger actors. Added by the review, when the results of 1 to 4 were known, because
    the menu of 4 is no bound. The actor tables of the spec cite this definition. A first
    form, which raked coarse totals, lost Score (their errors add up over the columns)
    and was replaced by the posterior mean below. These actors are no bound either.

    * Mixing by world. A submission may hold the file of another candidate for every
      hidden world. ``V`` independent candidates of equal merit, interaction
      ``N(0, sigma_I**2)``. In ``k - 1`` submissions every world gets a random
      candidate, and the cell mean a known offset, uniform over one step of the grid
      (predictions scaled a little). Only the published mean is used. The last
      submission takes in every world the candidate with the largest posterior mean
      (ridge; the rounding is noise of variance ``GRID**2 / 12``). Gain: its cell mean
      over an average candidate, for the best ``V`` of `MIXED`. ``limit``: the mean over
      the worlds of the best real candidate, minus the best candidate of the cell.
    * ``corrected``: the recalibrated prediction, corrected also by the mean of
      ``log(true total / total of the model)`` of every block of the ten columns and of
      the deciles over the other seven open worlds. Everyone can do this without a
      hidden number. Part ``columns`` writes the ratios, part ``reading`` uses them.
    * The prior variance of a block's log ratio is that of its column between the other
      seven worlds; for the two code columns, whose blocks differ by world, the mean square.
      What was read becomes a correction by the posterior mean of an additive field
      (one term per column) on the log scale.
    * Best reading, for given bits: reverse water-filling. A block with the share ``phi`` of
      the claims and the prior variance ``v`` is read if ``phi * v > theta``, with normal
      noise that leaves ``phi * (posterior variance) = theta``, for
      ``log2(phi * v / theta) / 2`` bits. It assumes that every bit of a submission
      goes to the most useful number: an ideal for this kind of knowledge.
    * Simple prober, no bits counted: one submission reads one block of one world of a cell
      with the precision of definition 3, downwards; ``(k - 1) / 12`` blocks a world, those
      with the largest ``phi v**2 / (v + h**2 / 3)``, ``h`` the half-width.
    * Both read the blocks of ``one_way_deciles`` and ``one_way_all``.

Commands::

    python benchmarks/probing.py run probing.jsonl --base OUT --workers 3 \
        --parts measure recalibrated columns boosted
    python benchmarks/probing.py run probing.jsonl --base OUT --parts reading --workers 1
    python benchmarks/probing.py run probing.jsonl --base OUT --parts regression --workers 1
    python benchmarks/probing.py summary probing.jsonl

``OUT`` is the output directory of ``leaderboard/baselines/run.py fit`` and
``score``: the predictions of the seven reference rows and ``open_scores.jsonl``,
whose Scores must come out again. ``run`` appends JSON lines and skips the parts
of tasks that the file holds. The parts ``recalibrated`` and ``columns`` read the lines
of ``measure`` of the other open tasks of a cell, ``reading`` those of ``columns``; each
runs after the part that it reads. The part ``regression`` needs up to 4.8 GB at level 2
(`PoissonGAM` with 10 knots) and 1 GB at levels 3 and 4: one worker. ``reading`` needs
2.2 GB: one worker. All parts together take about 20 minutes.
"""

from __future__ import annotations

import os
import sys

if __name__ in ("__main__", "__mp_main__"):
    # One numerical thread per process and spawned worker, set before numpy is imported.
    for _name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[_name] = "1"

import argparse
import hashlib
import importlib.metadata
import itertools
import math
import platform
import statistics
import time
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import pandas as pd
from family_risk import append_lines, peak_rss_mb, read_lines, run_jobs
from scipy import integrate, linalg, optimize, special, stats

import insbench
from insbench import Dataset
from insbench import baselines as models
from insbench.metrics import best_constant, excess_deviance
from insbench.rng import sample_stream
from insbench.suite import get_suite, open_task
from insbench.suite._build import scoring_table
from insbench.suite._scoring import task_score
from insbench.suite._submission import AMOUNT_RANGE, FREQUENCY_RANGE
from insbench.suite._truth import TruthTable

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

# --- constants ------------------------------------------------------------------------------

SUITE = "suite-2027.1"
CELLS = ("L0", "L1", "L2", "L3", "L4", "L4T")
HIDDEN_WORLDS = 12
OPEN_WORLDS = 8
GRID = 0.01
"""The grid of a published hidden mean and spread."""
CELL_CEILING = math.log2(101 * 53 * 13)
"""Bits of everything published for one hidden cell: mean, spread and ``n_floored``."""
FLOOR_BITS = math.log2(HIDDEN_WORLDS + 1)
"""Bits of ``n_floored``, the most that the floor returns per cell and submission."""
CANDIDATES = (3, 12, 90, 1095)
"""Scored submissions of the four actors of the section."""
ACTORS = (
    "one account, 90 days",
    "one account, one year",
    "every scored slot of a month",
    "every scored slot of a year",
)
PRECISIONS = (0.02, 0.01)
DRAWS = 3
"""Draws of the error of the totals."""
SWEEPS = 30
SHARES = (0.01, 0.1, 0.5, 1.0)
AMPLIFICATION = 20.0
"""The multiplier ``exp(20)`` of a 1 % block in the example without a floor."""
CLOSE_ROWS = 0.05
"""Reference rows this close to the best row of a cell are ``rows, close``."""
RESAMPLES = 4000
KNOWLEDGE_ROWS: Mapping[str, tuple[str, ...]] = {
    "frequency": ("baseline-glm", "baseline-glmm", "baseline-lightgbm"),
    "pure_premium": ("baseline-glm", "baseline-lightgbm"),
}
ONE_WAY = (
    "driver_age",
    "licence_years",
    "bonus_malus",
    "vehicle_age",
    "vehicle_power",
    "vehicle_brand",
    "fuel",
    "region",
    "density",
    "area",
)
"""The feature columns of level 0."""
CODES = ("vehicle_model", "postcode")
ROWS = (
    "baseline-null",
    "baseline-glm",
    "baseline-gam",
    "baseline-lightgbm",
    "baseline-glmm",
    "family-prior",
    "family-dictionary",
)
PARTS = ("measure", "recalibrated", "columns", "reading", "boosted", "regression")
BASES = ("as fitted", "recalibrated")
"""The predictions of definition 2: those of the files, and those after the open worlds."""
MIXED = (3, 5, 10, 20, 50)
"""Numbers of candidates of an actor who mixes them by world (definition 5)."""
SMALL = (*ONE_WAY, "deciles")
"""The groupings of definition 5 whose blocks mean the same in every world."""
READ_OPTIONS: Mapping[str, tuple[str, ...]] = {
    "one_way_deciles": SMALL,
    "one_way_all": (*ONE_WAY, *CODES),
}
THETAS = tuple(3e-3 / 2.0**i for i in range(14))
"""What a block may cost at most in ``share * posterior variance``: the water levels."""
READS = (1, 2, 4, 8, 16, 32, 64, 91, 92)
"""Blocks that a simple prober reads per world; 1,095 submissions give 91.2."""


@dataclass(frozen=True)
class Variant:
    """One candidate: a model of `insbench.baselines` with other settings or columns."""

    name: str
    family: str
    model: str
    target: str = "frequency"
    settings: Mapping[str, Any] = field(default_factory=dict)
    without: tuple[str, ...] = ()
    """Column groups left out: ``aux`` (noise columns), ``codes`` (`CODES`)."""
    levels: tuple[int, ...] = (0, 1, 2, 3, 4)


_SLOW = {"learning_rate": 0.025, "num_boost_round": 800}
_FAST = {"learning_rate": 0.1, "num_boost_round": 200}
_STRONG = {"lambda_l2": 20.0, "min_data_in_leaf": 1000}
_ADDITIVE, _CODED = (0, 1, 2), (3, 4)
_AMOUNT = ("LightGBMTweedie", "pure_premium")
_AUX = ("aux",)
VARIANTS = (
    # A competitor's usual tuning of a booster; the row baseline-lightgbm is the ninth candidate.
    Variant("seed1", "lightgbm", "LightGBMPoisson", settings={"seed": 1}),
    Variant("seed2", "lightgbm", "LightGBMPoisson", settings={"seed": 2}),
    Variant("leaves8", "lightgbm", "LightGBMPoisson", settings={"num_leaves": 8}),
    Variant("leaves31", "lightgbm", "LightGBMPoisson", settings={"num_leaves": 31}),
    Variant("slow", "lightgbm", "LightGBMPoisson", settings=_SLOW),
    Variant("fast", "lightgbm", "LightGBMPoisson", settings=_FAST),
    Variant("short", "lightgbm", "LightGBMPoisson", settings={"num_boost_round": 200}),
    Variant("strong", "lightgbm", "LightGBMPoisson", settings=_STRONG),
    Variant("seed1", "tweedie", *_AMOUNT, {"seed": 1}),
    Variant("leaves8", "tweedie", *_AMOUNT, {"num_leaves": 8}),
    Variant("short", "tweedie", *_AMOUNT, {"num_boost_round": 200}),
    Variant("strong", "tweedie", *_AMOUNT, _STRONG),
    # Regressions: knots and column selection where the model is sensible at the level.
    Variant("knots3", "gam", "PoissonGAM", "frequency", {"n_knots": 3}, _AUX, _ADDITIVE),
    Variant("knots6-no-aux", "gam", "PoissonGAM", "frequency", {}, _AUX, (2,)),
    Variant("knots10", "gam", "PoissonGAM", "frequency", {"n_knots": 10}, _AUX, _ADDITIVE),
    Variant("no-aux", "glmm", "PoissonGLMM", "frequency", {}, _AUX, _CODED),
    Variant("flat", "glmm", "PoissonGLMM", "frequency", {"spatial": False}, (), _CODED),
    Variant("flat-no-aux", "glmm", "PoissonGLMM", "frequency", {"spatial": False}, _AUX, _CODED),
    Variant("no-aux", "gamma", "GammaGLM", "severity", {}, _AUX, (2, 3, 4)),
    Variant("no-codes", "gamma", "GammaGLM", "severity", {}, ("codes",), _CODED),
)
FAMILIES: Mapping[str, tuple[str, str]] = {
    "lightgbm": ("frequency", "baseline-lightgbm"),
    "tweedie": ("pure_premium", "baseline-lightgbm"),
    "gam": ("frequency", "baseline-gam"),
    "glmm": ("frequency", "baseline-glmm"),
    "gamma": ("severity", "baseline-glm"),
}
"""Family -> target and the reference row that is one of its candidates."""
FAMILIES_OF_PART: Mapping[str, tuple[str, ...]] = {
    "boosted": ("lightgbm", "tweedie"),
    "regression": ("gam", "glmm", "gamma"),
}

# --- 1 selection ----------------------------------------------------------------------------


class Interaction(NamedTuple):
    """The interaction candidate x world of a table of Scores (definition 1)."""

    sd: float
    low: float
    high: float
    nominal_df: int
    df: float
    merit_sd: float
    """The sd of the candidates' own means, the interaction taken out."""


def interaction(scores: npt.ArrayLike, level: float = 0.95) -> Interaction:
    """Estimate the interaction sd of ``scores[candidate, world]`` with its interval.

    Raises
    ------
    ValueError
        With fewer than two candidates or two worlds.
    """
    table = np.asarray(scores, dtype=np.float64)
    if table.ndim != 2 or min(table.shape) < 2:
        raise ValueError("the interaction needs at least two candidates and two worlds")
    count, worlds = table.shape
    residual = (
        table - table.mean(axis=1, keepdims=True) - table.mean(axis=0, keepdims=True) + table.mean()
    )
    nominal = (count - 1) * (worlds - 1)
    square = float(np.sum(residual**2)) / nominal
    between = worlds * float(np.var(table.mean(axis=1), ddof=1))
    merit = math.sqrt(max(0.0, (between - square) / worlds))
    if square <= 1e-30:  # candidates that differ by a constant
        return Interaction(0.0, 0.0, 0.0, nominal, float(nominal), merit)
    covariance = residual @ residual.T / (worlds - 1)
    df = (worlds - 1) * float(np.trace(covariance)) ** 2 / float(np.sum(covariance**2))
    tail = (1.0 - level) / 2.0
    low, high = (df * square / float(stats.chi2.ppf(q, df)) for q in (1.0 - tail, tail))
    return Interaction(math.sqrt(square), math.sqrt(low), math.sqrt(high), nominal, df, merit)


def pair_sds(scores: npt.ArrayLike) -> FloatArray:
    """Return the sd over worlds of the difference of every pair of candidates."""
    table = np.asarray(scores, dtype=np.float64)
    pairs = itertools.combinations(range(table.shape[0]), 2)
    return np.array([np.std(table[a] - table[b], ddof=1) for a, b in pairs])


def expected_max(k: int) -> float:
    """Return the mean of the largest of `k` independent standard normals."""
    upper = integrate.quad(lambda x: 1.0 - special.ndtr(x) ** k, 0.0, 12.0, limit=200)[0]
    lower = integrate.quad(lambda x: special.ndtr(x) ** k, -12.0, 0.0, limit=200)[0]
    return float(upper - lower)


def resample(
    scores: npt.ArrayLike, k: int, rng: np.random.Generator, draws: int = RESAMPLES
) -> tuple[float, float]:
    """Return ``luck`` and ``over_open`` of definition 1, the mean over all sets of `k` candidates.

    The world effects are taken out first; they are the same for all candidates.
    """
    table = np.asarray(scores, dtype=np.float64)
    table = table - table.mean(axis=0, keepdims=True)
    worlds, merit = table.shape[1], table.mean(axis=1)
    hidden = table[:, rng.integers(0, worlds, (draws, HIDDEN_WORLDS))].mean(axis=2)
    opened = table[:, rng.integers(0, worlds, (draws, OPEN_WORLDS))].mean(axis=2)
    luck, over_open = [], []
    column = np.arange(draws)
    for chosen in itertools.combinations(range(table.shape[0]), k):
        members = np.array(chosen)
        best = members[np.argmax(hidden[members], axis=0)]
        honest = members[np.argmax(opened[members], axis=0)]
        luck.append(float(np.mean(hidden[best, column] - merit[best])))
        over_open.append(float(np.mean(hidden[best, column] - hidden[honest, column])))
    return statistics.fmean(luck), statistics.fmean(over_open)


def gain_on_grid(sigma: float, k: int, rng: np.random.Generator, draws: int = RESAMPLES) -> float:
    """Return the gain of the best of `k` when only the mean rounded to `GRID` is seen."""
    if sigma == 0.0:
        return 0.0
    means = sigma * rng.standard_normal((draws, k))
    seen = np.round((means + GRID * rng.random((draws, 1))) / GRID)
    # Independent draws: the first of the tied candidates is a random one of them.
    return float(np.mean(means[np.arange(draws), np.argmax(seen, axis=1)]))


def mix_by_world(
    sigma: float, k: int, candidates: int, rng: np.random.Generator, draws: int
) -> float:
    """Return the gain of mixing `candidates` by world with `k` submissions (definition 5)."""
    gains, count, size = [], k - 1, HIDDEN_WORLDS * candidates
    rows = np.repeat(np.arange(count), HIDDEN_WORLDS)
    first = candidates * np.arange(HIDDEN_WORLDS)
    for _ in range(draws):
        scores = sigma * rng.standard_normal(size)
        design = np.zeros((count, size))
        chosen = rng.integers(0, candidates, (count, HIDDEN_WORLDS)) + first
        design[rows, chosen.ravel()] = 1.0 / HIDDEN_WORLDS
        offset = GRID * rng.random(count)
        seen = GRID * np.round((design @ scores + offset) / GRID) - offset
        ridge = design @ design.T + GRID**2 / 12.0 / sigma**2 * np.eye(count)
        posterior = design.T @ linalg.solve(ridge, seen, assume_a="pos")
        best = first + np.argmax(posterior.reshape(HIDDEN_WORLDS, candidates), axis=1)
        gains.append(float(np.mean(scores[best])))
    return statistics.fmean(gains)


# --- 2 value of exact knowledge -------------------------------------------------------------


def codes_of(values: Any) -> IntArray:
    """Return the blocks of a published test column (definition 2); blocks without a policy vanish.

    A categorical by its categories, any other column in ten quantile blocks; a
    missing value is a block of its own.
    """
    series = pd.Series(values)
    if isinstance(series.dtype, pd.CategoricalDtype):
        raw = np.asarray(series.cat.codes, dtype=np.int64)
    else:
        cut = pd.qcut(series, 10, labels=False, duplicates="drop")
        raw = np.asarray(cut.fillna(-1), dtype=np.int64)
    return np.asarray(np.unique(raw, return_inverse=True)[1], dtype=np.int64)


def deciles_of(prediction: FloatArray, blocks: int = 10) -> IntArray:
    """Return blocks of equal size in the order of the prediction."""
    out = np.empty(prediction.size, dtype=np.int64)
    out[np.argsort(prediction, kind="stable")] = np.arange(prediction.size) * blocks
    return out // prediction.size


def totals(blocks: Sequence[IntArray], weight: FloatArray, values: FloatArray) -> list[FloatArray]:
    """Return ``sum(weight * values)`` of every block of every grouping."""
    return [np.bincount(group, weights=weight * values) for group in blocks]


def rake(
    prediction: FloatArray,
    weight: FloatArray,
    blocks: Sequence[IntArray],
    targets: Sequence[FloatArray],
    sweeps: int = SWEEPS,
) -> FloatArray:
    """Scale a prediction until the totals of its blocks are the `targets` (iterative fitting)."""
    out = prediction.copy()
    for _ in range(sweeps if len(blocks) > 1 else 1):
        for group, target in zip(blocks, targets, strict=True):
            out *= (target / np.bincount(group, weights=weight * out))[group]
    return out


def log_ratio_sd(
    prediction: FloatArray, weight: FloatArray, truth: FloatArray, blocks: Sequence[IntArray]
) -> float:
    """Return the root mean square of ``log(true total / total of the model)`` over the blocks."""
    true = np.concatenate(totals(blocks, weight, truth))
    model = np.concatenate(totals(blocks, weight, prediction))
    return math.sqrt(float(np.sum(true * np.log(true / model) ** 2) / np.sum(true)))


def bits_per_number(sd: float, precision: float) -> float:
    """Return the bits that one total costs to ``+-precision`` against a prior of ``+-3 sd``."""
    return max(0.0, math.log2(6.0 * sd / (2.0 * precision))) if sd > 0.0 else 0.0


def best_use(options: Iterable[tuple[float, float]], bits: float) -> float:
    """Return the largest gain that `bits` buy among mixtures of ``(bits, gain)`` options.

    The upper concave envelope of the options and of doing nothing.
    """
    points = [(0.0, 0.0), *((b, g) for b, g in options if g > 0.0)]
    best = max(g for b, g in points if b <= bits)
    for (b0, g0), (b1, g1) in itertools.product(points, points):
        if b0 <= bits < b1:
            best = max(best, g0 + (g1 - g0) * (bits - b0) / (b1 - b0))
    return best


# --- 3 precision of a probe -----------------------------------------------------------------


@dataclass(frozen=True)
class FrequencyWorld:
    """The frequency truth of one world: what makes the Score affine in ``e * lambda``."""

    truth: FloatArray
    exposure: FloatArray
    constant: float
    """The best constant ``c*``."""
    excess: float
    """``Excess(c*)``."""

    @classmethod
    def of(cls, truth: FloatArray, exposure: FloatArray) -> FrequencyWorld:
        """Return the world of a truth and its exposures."""
        constant = best_constant(truth, exposure)
        return cls(
            truth,
            exposure,
            constant,
            excess_deviance(np.full(truth.size, constant), truth, exposure),
        )

    @property
    def unit(self) -> float:
        """The slope of the Score in ``sum(e * lambda)`` of a block per unit of ``a``."""
        return 2.0 / (float(np.sum(self.exposure)) * self.excess)


def scaled_score(score: float, unit: float, true: float, model: float, a: float) -> float:
    """Return the Score after a block's predictions are multiplied by ``exp(a)``.

    `true` and `model` are the totals of ``e * lambda`` and ``e * prediction`` of
    the block. The formula is affine in `true` with the slope ``unit * a``.
    """
    return score - unit * (math.expm1(a) * model - a * true)


def largest_scale(
    score: float, unit: float, true: float, model: float, limits: tuple[float, float]
) -> tuple[float, float]:
    """Return the lowest and the highest ``a`` that keep the Score of the world at 0 or above.

    `limits` are the lowest and highest ``a`` inside the format range; the roots
    of `scaled_score` are taken within them. ``(0, 0)`` for a Score below 0.
    """
    if score <= 0.0:
        return 0.0, 0.0
    peak = min(max(math.log(true / model), limits[0]), limits[1])  # the Score is largest here

    def after(a: float) -> float:
        return scaled_score(score, unit, true, model, a)

    ends = []
    for limit in limits:
        ends.append(limit if after(limit) >= 0.0 else optimize.brentq(after, peak, limit))
    return ends[0], ends[1]


def world_half_width(grid: float = GRID, worlds: int = HIDDEN_WORLDS) -> float:
    """Return the precision of one world's Score read from the spread of a cell.

    With the other worlds floored the spread is ``Score / sqrt(worlds)``.
    """
    return 0.5 * grid * math.sqrt(worlds)


def probe_precision(
    world: FrequencyWorld, prediction: FloatArray, order: IntArray
) -> list[dict[str, Any]]:
    """Return the relative error of ``L_B`` for the shares `SHARES` (definition 3).

    `order` is a random order of the policies.
    """
    score = 1.0 - excess_deviance(prediction, world.truth, world.exposure) / world.excess
    model, true = world.exposure * prediction, world.exposure * world.truth
    reached = np.cumsum(model[order])
    out = []
    for share in SHARES:
        size = int(np.searchsorted(reached, share * reached[-1] * (1.0 - 1e-12))) + 1
        block = order[:size]
        total, own = float(np.sum(true[block])), float(np.sum(model[block]))
        limits = (
            math.log(FREQUENCY_RANGE[0] / float(np.min(prediction[block]))),
            math.log(FREQUENCY_RANGE[1] / float(np.max(prediction[block]))),
        )
        down, up = largest_scale(score, world.unit, total, own, limits)
        line: dict[str, Any] = {"share": share, "size": size, "a_down": down, "a_up": up}
        for name, a in (("error_down", -down), ("error_up", up)):
            line[name] = world_half_width() / (world.unit * a * total) if a > 0.0 else None
        # Without a floor: the same block times exp(20), one Score read to 0.01.
        line["error_amplified"] = 0.5 * GRID / (world.unit * AMPLIFICATION * total)
        out.append(line)
    return out


def one_policy(world: FrequencyWorld, prediction: FloatArray) -> dict[str, float]:
    """Return the size of one-policy probes over all policies (definition 3)."""
    true = world.exposure * world.truth
    doubled = world.unit * np.abs(math.log(2.0) * true - world.exposure * prediction)
    signal = world.unit * true * np.log(prediction / FREQUENCY_RANGE[0])
    width = 2.0 * world_half_width()
    return {
        "doubled_median": float(np.median(doubled)),
        "doubled_max": float(np.max(doubled)),
        "lowest_median": float(np.median(signal)),
        "lowest_max": float(np.max(signal)),
        "lowest_above_width": int(np.sum(signal > width)),
    }


# --- 5 stronger readers ---------------------------------------------------------------------


class Prior(NamedTuple):
    """What the other open worlds say about the log ratios of the blocks of one column."""

    mean: tuple[float, ...]
    """Per block; empty if the blocks differ by world."""
    variance: float
    """Of a block of a new world around the mean."""


def groups_of(
    features: pd.DataFrame, prediction: FloatArray, names: Sequence[str]
) -> list[IntArray]:
    """Return the blocks of columns, and those of the prediction for ``deciles``."""
    return [deciles_of(prediction) if n == "deciles" else codes_of(features[n]) for n in names]


def log_ratios(
    blocks: Sequence[IntArray], weight: FloatArray, prediction: FloatArray, truth: FloatArray
) -> tuple[list[FloatArray], list[FloatArray]]:
    """Return ``log(true total / total of the model)`` and the model's share of every block."""
    model = totals(blocks, weight, prediction)
    true = totals(blocks, weight, truth)
    ratios = [np.log(a / b) for a, b in zip(true, model, strict=True)]
    return ratios, [total / float(np.sum(total)) for total in model]


def prior_of(worlds: Sequence[Mapping[str, Any]]) -> Prior:
    """Return the prior of a column from the lines of the other open worlds of the cell."""
    ratios = [world["ratios"] for world in worlds]
    if len(worlds) < 2 or not ratios[0] or len({len(ratio) for ratio in ratios}) > 1:
        return Prior((), statistics.fmean(world["square"] for world in worlds))
    share = np.mean([world["shares"] for world in worlds], axis=0)
    between = float(np.sum(share * np.var(ratios, axis=0, ddof=1)))
    mean = tuple(np.mean(ratios, axis=0).tolist())
    return Prior(mean, between * (1.0 + 1.0 / len(worlds)))


def block_averages(blocks: Sequence[IntArray], weight: FloatArray) -> FloatArray:
    """Return the matrix that averages a field, one term per column, over every block."""
    sizes = [int(np.max(group)) + 1 for group in blocks]
    rows = []
    for one, n in zip(blocks, sizes, strict=True):
        parts = [
            np.bincount(one * m + other, weights=weight, minlength=n * m).reshape(n, m)
            for other, m in zip(blocks, sizes, strict=True)
        ]
        rows.append(np.hstack(parts) / parts[0].sum(axis=1, keepdims=True))
    return np.vstack(rows)


class Reader:
    """The correction of a prediction by what was read about its blocks (definition 5)."""

    def __init__(
        self,
        blocks: Sequence[IntArray],
        weight: FloatArray,
        prediction: FloatArray,
        variances: Sequence[float],
    ) -> None:
        self.blocks = blocks
        self.prediction = prediction
        self.averages = block_averages(blocks, weight * prediction)
        sizes = [int(np.max(group)) + 1 for group in blocks]
        self.variance = np.repeat(np.asarray(variances, dtype=np.float64), sizes)
        self.ends = np.cumsum(sizes)[:-1]

    def corrected(
        self, read: npt.NDArray[np.bool_], noise: FloatArray, seen: Sequence[FloatArray]
    ) -> list[FloatArray]:
        """Return the predictions after the blocks `read` were seen with `noise` variances."""
        averages = self.averages[read]
        spread = averages * self.variance
        factor = linalg.cho_factor(spread @ averages.T + np.diag(noise))
        out = []
        for values in seen:
            terms = np.split(spread.T @ linalg.cho_solve(factor, values), self.ends)
            field_ = sum(t[group] for t, group in zip(terms, self.blocks, strict=True))
            out.append(self.prediction * np.exp(field_))
        return out


def scale_down(share: FloatArray, room: float) -> FloatArray:
    """Return ``-a`` with ``share * (exp(a) - 1 - a) = room``: how far the floor lets a block go."""
    c = 1.0 + room / share
    return np.asarray(c + np.real(special.lambertw(-np.exp(-c))), dtype=np.float64)


# --- one job --------------------------------------------------------------------------------


class Job(NamedTuple):
    """One part of the measurement on one open task."""

    task: str
    part: str
    base: str
    factors: Mapping[str, Sequence[float]] = {}
    """The log factor of every decile, by ``row/target``; for the parts after ``measure``."""
    priors: Mapping[str, Mapping[str, Prior]] = {}
    """``reading`` only: the prior of every column, by ``row/target``."""


def _stream(*path: str) -> np.random.Generator:
    """Return a stream of this tool: names below the sample root ``split`` that no task uses."""
    return sample_stream(0, "split", "probing", *(p.lower().replace("-", "_") for p in path))


def published(values: npt.ArrayLike, target: str) -> FloatArray:
    """Return a prediction as its file holds it: inside the format range, float32."""
    low, high = FREQUENCY_RANGE if target == "frequency" else AMOUNT_RANGE
    clipped = np.clip(np.asarray(values, dtype=np.float64), low, high)
    return clipped.astype("<f4").astype(np.float64)


def reference_prediction(base: str | Path, row: str, task: str, target: str) -> FloatArray:
    """Read the prediction file of a reference row."""
    path = Path(base) / "submissions" / row / f"{task}.{target}.npy"
    return np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)


def _without(data: Dataset, groups: Sequence[str]) -> Dataset:
    dropped = [
        name
        for name in data.X.columns
        if ("aux" in groups and name.startswith("aux_")) or ("codes" in groups and name in CODES)
    ]
    return replace(data, X=data.X.drop(columns=dropped)) if dropped else data


def fit_variants(
    task: str, part: str, train: Dataset, test: Dataset, truth: TruthTable
) -> list[dict[str, Any]]:
    """Fit the variants of a part on one task and score them."""
    level = get_suite(SUITE).task(task).level
    lines = []
    for variant in VARIANTS:
        if variant.family not in FAMILIES_OF_PART[part] or level not in variant.levels:
            continue
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = getattr(models, variant.model)(**variant.settings)
            model.fit(_without(train, variant.without))
            values = model.predict(_without(test, variant.without))
        lines.append(
            {
                "kind": "candidate",
                "task": task,
                "family": variant.family,
                "candidate": variant.name,
                "target": variant.target,
                "score": task_score(published(values, variant.target), truth, variant.target),
                "converged": not any("did not converge" in str(w.message) for w in caught),
                "seconds": round(time.perf_counter() - start, 2),
            }
        )
    return lines


def knowledge_blocks(features: pd.DataFrame, prediction: FloatArray) -> dict[str, list[IntArray]]:
    """Return the groupings of every option of definition 2."""
    one_way = [codes_of(features[name]) for name in ONE_WAY]
    deciles = deciles_of(prediction)
    out = {
        "total": [np.zeros(prediction.size, dtype=np.int64)],
        "deciles": [deciles],
        "one_way": one_way,
        "one_way_deciles": [*one_way, deciles],
    }
    if all(name in features for name in CODES):
        out["one_way_all"] = [*one_way, *(codes_of(features[name]) for name in CODES)]
    return out


def knowledge(
    task: str,
    row: str,
    target: str,
    features: pd.DataFrame,
    prediction: FloatArray,
    table: TruthTable,
    base: str = BASES[0],
) -> list[dict[str, Any]]:
    """Return the gains of exact and of rounded knowledge of the totals of every option."""
    truth = table.lambda_true if target == "frequency" else table.pp_true
    before = task_score(prediction, table, target)

    def gains(raked: FloatArray) -> tuple[float, float]:
        after = task_score(raked, table, target)
        return after - before, max(after, 0.0) - max(before, 0.0)

    lines = []
    for option, blocks in knowledge_blocks(features, prediction).items():
        exact = totals(blocks, table.exposure, truth)
        raked = rake(prediction, table.exposure, blocks, exact)
        errors = zip(totals(blocks, table.exposure, raked), exact, strict=True)
        line: dict[str, Any] = {"kind": "knowledge", "task": task, "row": row, "target": target}
        line |= {"base": base, "option": option, "numbers": sum(total.size for total in exact)}
        if len(blocks) == 1:
            model = totals(blocks, table.exposure, prediction)
            line["log_ratios"] = np.log(exact[0] / model[0]).tolist()
        line |= {"score": before, "sd": log_ratio_sd(prediction, table.exposure, truth, blocks)}
        line["raking_error"] = max(float(np.max(np.abs(a / b - 1.0))) for a, b in errors)
        line["exact"], line["exact_floored"] = gains(raked)
        for precision in PRECISIONS:
            name = f"p{round(1000 * precision)}"
            rng = _stream("noise", task, row, target, option, name, base.replace(" ", "_"))
            found = []
            for _ in range(DRAWS):
                noisy = [t * np.exp(rng.uniform(-precision, precision, t.size)) for t in exact]
                found.append(gains(rake(prediction, table.exposure, blocks, noisy)))
            line[f"within_{precision}"] = statistics.fmean(gain for gain, _ in found)
            line[f"within_{precision}_floored"] = statistics.fmean(gain for _, gain in found)
        lines.append(line)
    return lines


def recalibrate(prediction: FloatArray, factors: Sequence[float]) -> FloatArray:
    """Multiply the deciles of a prediction by ``exp(factors)``."""
    return prediction * np.exp(np.asarray(factors, dtype=np.float64))[deciles_of(prediction)]


def open_factors(lines: Iterable[Mapping[str, Any]], task: str) -> dict[str, list[float]]:
    """Return the log factors that the other open tasks of a cell give for `task`.

    `lines` hold those of the part ``measure``; the keys are ``row/target``.

    Raises
    ------
    ValueError
        If no other task of the cell is measured.
    """
    cell = task.split("-")[0]
    found: dict[str, dict[str, Sequence[float]]] = {}
    for line in lines:
        if (
            line["kind"] == "knowledge"
            and (line["option"], line["base"]) == ("deciles", BASES[0])
            and line["task"].split("-")[0] == cell
            and line["task"] != task
        ):
            by_task = found.setdefault(f"{line['row']}/{line['target']}", {})
            by_task[line["task"]] = line["log_ratios"]
    if not found:
        raise ValueError(f"{task}: the part recalibrated needs measure of the cell's other tasks")
    return {name: np.mean(list(by.values()), axis=0).tolist() for name, by in found.items()}


def columns(
    head: Mapping[str, Any],
    features: pd.DataFrame,
    prediction: FloatArray,
    weight: FloatArray,
    truth: FloatArray,
) -> list[dict[str, Any]]:
    """Return the log ratios of the blocks of every column, for the other tasks of the cell."""
    names = [*SMALL, *(name for name in CODES if name in features)]
    ratios, shares = log_ratios(groups_of(features, prediction, names), weight, prediction, truth)
    lines = []
    for name, ratio, share in zip(names, ratios, shares, strict=True):
        line = {"kind": "column", **head, "option": name, "square": float(np.sum(share * ratio**2))}
        small = name in SMALL
        line |= {
            "ratios": ratio.tolist() if small else [],
            "shares": share.tolist() if small else [],
        }
        lines.append(line)
    return lines


def column_priors(lines: Iterable[Mapping[str, Any]], task: str) -> dict[str, dict[str, Prior]]:
    """Return the priors that the other open tasks of a cell give for `task`, by ``row/target``.

    Raises
    ------
    ValueError
        If no other task of the cell has its columns.
    """
    cell = task.split("-")[0]
    found: dict[str, dict[str, dict[str, Mapping[str, Any]]]] = {}
    for line in lines:
        if line["kind"] == "column" and line["task"].split("-")[0] == cell and line["task"] != task:
            by_column = found.setdefault(f"{line['row']}/{line['target']}", {})
            by_column.setdefault(line["option"], {})[line["task"]] = line
    if not found:
        raise ValueError(f"{task}: the part reading needs columns of the cell's other tasks")
    return {
        name: {column: prior_of(list(by.values())) for column, by in columns_.items()}
        for name, columns_ in found.items()
    }


def corrected(
    features: pd.DataFrame,
    prediction: FloatArray,
    weight: FloatArray,
    priors: Mapping[str, Prior],
    worlds: int = OPEN_WORLDS - 1,
) -> FloatArray:
    """Correct a prediction by the mean log ratios of the other open worlds (definition 5)."""
    names, blocks = [], []
    for name, group in zip(SMALL, groups_of(features, prediction, SMALL), strict=True):
        if len(priors[name].mean) == int(np.max(group)) + 1:
            names.append(name)
            blocks.append(group)
    if not names:
        return prediction
    means = [np.array(priors[name].mean) for name in names]
    # The prior of the common error: its own mean square. Its noise: the mean of so many worlds.
    reader = Reader(blocks, weight, prediction, [float(np.mean(m**2)) + 1e-12 for m in means])
    noise = [
        np.full(m.size, priors[n].variance / (worlds + 1))
        for n, m in zip(names, means, strict=True)
    ]
    read = np.ones(reader.variance.size, dtype=np.bool_)
    return reader.corrected(read, np.concatenate(noise) + 1e-12, [np.concatenate(means)])[0]


def reading(
    head: Mapping[str, Any],
    features: pd.DataFrame,
    prediction: FloatArray,
    table: TruthTable,
    priors: Mapping[str, Prior],
) -> list[dict[str, Any]]:
    """Return the gains of the best reading and of the simple prober (definition 5)."""
    target = head["target"]
    truth = table.lambda_true if target == "frequency" else table.pp_true
    before = task_score(prediction, table, target)

    def gain(found: Sequence[FloatArray]) -> dict[str, float]:
        scores = [task_score(values, table, target) for values in found]
        floored = statistics.fmean(max(x, 0.0) for x in scores) - max(before, 0.0)
        return {"gain": statistics.fmean(scores) - before, "gain_floored": floored}

    lines = []
    for option, names in READ_OPTIONS.items():
        if not all(name == "deciles" or name in features for name in names):
            continue
        blocks = groups_of(features, prediction, names)
        ratios, shares = log_ratios(blocks, table.exposure, prediction, truth)
        ratio, share = np.concatenate(ratios), np.concatenate(shares)
        reader = Reader(blocks, table.exposure, prediction, [priors[n].variance for n in names])
        rng = _stream("reading", head["task"], head["row"], target, option)
        line = {"kind": "reading", **head, "option": option, "score": before}
        for theta in THETAS:
            worth = share * reader.variance / theta
            read = worth > 1.0 + 1e-9
            result = {"gain": 0.0, "gain_floored": 0.0}
            if np.any(read):
                noise = reader.variance[read] / (worth[read] - 1.0)
                normal = [rng.standard_normal(noise.size) for _ in range(DRAWS)]
                seen = [ratio[read] + np.sqrt(noise) * z for z in normal]
                result = gain(reader.corrected(read, noise, seen))
            bits = 0.5 * float(np.sum(np.log2(worth[read])))
            lines.append({**line, "how": "best", "level": theta, "cost": bits, **result})
        if target != "frequency":
            continue
        world = FrequencyWorld.of(truth, table.exposure)
        slope = world.unit * float(np.sum(table.exposure * truth))  # 2 c* / Excess(c*)
        lowest = math.log(float(np.min(prediction)) / FREQUENCY_RANGE[0])
        width = np.full(share.size, np.inf)
        if before > 0.0:
            scale = np.minimum(scale_down(share, before / slope), lowest)
            width = world_half_width() / (slope * share * scale)
        value = share * reader.variance**2 / (reader.variance + width**2 / 3.0)
        order = np.argsort(-value, kind="stable")
        for count in (n for n in READS if n <= share.size):
            read = np.zeros(share.size, dtype=np.bool_)
            read[order[:count]] = True
            result = {"gain": 0.0, "gain_floored": 0.0}
            if before > 0.0:
                flat = [rng.uniform(-1.0, 1.0, count) for _ in range(DRAWS)]
                seen = [ratio[read] + width[read] * u for u in flat]
                result = gain(reader.corrected(read, width[read] ** 2 / 3.0, seen))
            told = 0.5 * float(
                np.sum(np.log2(1.0 + 3.0 * reader.variance[read] / width[read] ** 2))
            )
            result |= {"bits": told}
            lines.append({**line, "how": "simple", "level": count, "cost": count, **result})
    return lines


def measure(task: str, base: str, test: Dataset, t: TruthTable) -> list[dict[str, Any]]:
    """Score the reference rows of a task and measure definitions 2 and 3 on them.

    Raises
    ------
    ValueError
        If a Score is not that of ``open_scores.jsonl``.
    """
    known = {
        (line["row"], line["target"]): line["score"]
        for line in read_lines(Path(base) / "open_scores.jsonl")
        if line.get("kind") == "score" and line["task"] == task
    }
    lines: list[dict[str, Any]] = []
    for (row, target), expected in known.items():
        score = task_score(reference_prediction(base, row, task, target), t, target)
        if abs(score - expected) > 1e-9:
            raise ValueError(f"{row}, {task}, {target}: Score {score!r}, the file has {expected!r}")
        lines.append({"kind": "row", "task": task, "row": row, "target": target, "score": score})
    world = FrequencyWorld.of(t.lambda_true, t.exposure)
    lines.append(
        {
            "kind": "world",
            "task": task,
            "exposure": float(np.sum(t.exposure)),
            "constant": world.constant,
            "excess": world.excess,
            "unit": world.unit,
        }
    )
    order = np.asarray(_stream("blocks", task).permutation(t.lambda_true.size), dtype=np.int64)
    for target, rows in KNOWLEDGE_ROWS.items():
        for row in rows:
            prediction = reference_prediction(base, row, task, target)
            lines += knowledge(task, row, target, test.X, prediction, t)
            if target == "frequency":
                head = {"task": task, "row": row}
                lines += [
                    {"kind": "precision", **head, **line}
                    for line in probe_precision(world, prediction, order)
                ]
                lines.append({"kind": "one_policy", **head, **one_policy(world, prediction)})
    return lines


def compute(job: Job) -> list[dict[str, Any]]:
    """Run one job; the last line says that it is complete."""
    start = time.perf_counter()
    spec = get_suite(SUITE).task(job.task)
    task = open_task(job.task, suite=SUITE)
    train, test = task.split(spec.split_kind, float(spec.test_size))
    truth = scoring_table(task, test, None)
    if not np.array_equal(truth.policy_id, test.policy_id):
        raise ValueError(f"{job.task}: the test part is not in the published order")
    test = replace(test, claim_count=None, claims=None)  # no model sees a label of the test part
    if job.part == "measure":
        lines = measure(job.task, job.base, test, truth)
    elif job.part in ("recalibrated", "columns", "reading"):
        lines = []
        for target, rows in KNOWLEDGE_ROWS.items():
            true = truth.lambda_true if target == "frequency" else truth.pp_true
            for row in rows:
                name, head = f"{row}/{target}", {"task": job.task, "row": row, "target": target}
                fitted = reference_prediction(job.base, row, job.task, target)
                prediction = recalibrate(fitted, job.factors[name])
                if job.part == "recalibrated":
                    lines += knowledge(job.task, row, target, test.X, prediction, truth, BASES[1])
                elif job.part == "columns":
                    lines += columns(head, test.X, prediction, truth.exposure, true)
                else:
                    priors = job.priors[name]
                    prediction = corrected(test.X, prediction, truth.exposure, priors)
                    lines += reading(head, test.X, prediction, truth, priors)
    else:
        lines = fit_variants(job.task, job.part, train, test, truth)
    done = {"kind": "done", "task": job.task, "part": job.part}
    seconds = round(time.perf_counter() - start, 1)
    return [*lines, {**done, "seconds": seconds, "peak_rss_mb": peak_rss_mb()}]


def run(
    path: str, base: str, parts: Sequence[str], tasks: Sequence[str] | None, workers: int
) -> int:
    """Run the jobs that `path` does not hold yet; return how many lines were written.

    Raises
    ------
    ValueError
        For an unknown task, a hidden one, or a file made from other predictions.
    RuntimeError
        If jobs failed (the others are kept).
    """
    suite = get_suite(SUITE)
    specs = [suite.task(label) for label in tasks] if tasks else suite.select(visibility="open")
    hidden = [spec.task for spec in specs if spec.visibility != "open"]
    if hidden:
        raise ValueError(f"{hidden[0]} is hidden: only open tasks are measured")
    digest = hashlib.sha256((Path(base) / "open_scores.jsonl").read_bytes()).hexdigest()
    old = read_lines(path)
    if any(line["open_scores"] != digest for line in old if line["kind"] == "run"):
        raise ValueError(f"{path} was made from other predictions; use a new file")
    names = ("numpy", "scipy", "pandas", "statsmodels", "lightgbm")
    versions = {"insbench": insbench.__version__, "python": platform.python_version()}
    versions |= {name: importlib.metadata.version(name) for name in names}
    count = 0
    if not old:
        head = {"kind": "run", "suite": SUITE, "open_scores": digest, "versions": versions}
        count += append_lines(path, [head])
    done = {(line["task"], line["part"]) for line in old if line["kind"] == "done"}
    for part in PARTS:
        if part not in parts:
            continue
        jobs = [Job(spec.task, part, str(base)) for spec in specs if (spec.task, part) not in done]
        if part in ("recalibrated", "columns", "reading"):
            measured = read_lines(path)
            jobs = [job._replace(factors=open_factors(measured, job.task)) for job in jobs]
            if part == "reading":
                jobs = [job._replace(priors=column_priors(measured, job.task)) for job in jobs]
        for job, lines in run_jobs(compute, jobs, workers):
            count += append_lines(path, lines)
            print(f"{job.task} {job.part}: {lines[-1]['seconds']} s", file=sys.stderr, flush=True)
    return count


# --- summary --------------------------------------------------------------------------------


class Data:
    """The lines of an output file by kind, complete jobs only, the last line of a key."""

    def __init__(self, lines: Iterable[Mapping[str, Any]]) -> None:
        self.kinds: dict[str, dict[tuple[Any, ...], Mapping[str, Any]]] = {}
        keys = ["task", "row", "family", "candidate", "target", "base", "option", "share", "part"]
        keys += ["how", "level"]
        for line in lines:
            key = tuple(line.get(name) for name in keys)
            self.kinds.setdefault(line["kind"], {})[key] = line

    def of(self, kind: str, cell: str, **wanted: Any) -> list[Mapping[str, Any]]:
        """Return the lines of a kind and a cell with the given fields, by task."""
        found = [
            line
            for line in self.kinds.get(kind, {}).values()
            if line["task"].split("-")[0] == cell
            and all(line.get(name) == value for name, value in wanted.items())
        ]
        return sorted(found, key=lambda line: line["task"])


def candidate_table(data: Data, family: str, cell: str) -> tuple[list[str], FloatArray]:
    """Return the names of the candidates of a family and their floored Scores by world.

    Families `FAMILIES`, ``rows`` (all reference rows; at levels 0 to 2 without
    ``baseline-glmm``, which equals ``baseline-glm`` there) and ``rows, close``.
    """
    scores: dict[str, dict[str, float]] = {}
    if family in FAMILIES:
        target, row = FAMILIES[family]
        for line in data.of("candidate", cell, family=family):
            scores.setdefault(line["candidate"], {})[line["task"]] = line["score"]
        if scores:
            present = data.of("row", cell, row=row, target=target)
            scores = {row: {line["task"]: line["score"] for line in present}, **scores}
    else:
        for row in ROWS:
            if row == "baseline-glmm" and cell in ("L0", "L1", "L2"):
                continue
            lines = data.of("row", cell, row=row, target="frequency")
            scores[row] = {line["task"]: line["score"] for line in lines}
    tasks = sorted(set.intersection(*(set(by) for by in scores.values()))) if scores else []
    table = np.array([[max(by[task], 0.0) for task in tasks] for by in scores.values()])
    names = list(scores)
    if family == "rows, close" and table.size:
        means = table.mean(axis=1)
        kept = means >= float(np.max(means)) - CLOSE_ROWS
        return [name for name, keep in zip(names, kept, strict=True) if keep], table[kept]
    return names, table


def _table(head: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    lines = [f"| {' | '.join(head)} |", f"| {' | '.join('---' for _ in head)} |"]
    return [*lines, *(f"| {' | '.join(row)} |" for row in rows), ""]


def _spread(values: Sequence[float], digits: int = 4, scale: float = 1.0) -> str:
    """Return ``mean (min to max)``."""
    low, mean, high = (scale * f(values) for f in (min, statistics.fmean, max))
    return f"{mean:.{digits}f} ({low:.{digits}f} to {high:.{digits}f})"


def selection_section(data: Data) -> list[str]:
    """Return the tables of definition 1."""
    maxima = {k: expected_max(k) for k in CANDIDATES}
    main, sampled, gridded = [], [], []
    for family in (*FAMILIES, "rows, close", "rows"):
        for cell in CELLS:
            names, table = candidate_table(data, family, cell)
            if len(names) < 2 or table.shape[1] < 2:
                continue
            found, pairs = interaction(table), pair_sds(table)
            lucky = found.sd / math.sqrt(HIDDEN_WORLDS)
            upper = found.sd * math.sqrt(1 / HIDDEN_WORLDS + 1 / OPEN_WORLDS)
            means = table.mean(axis=1)
            main.append(
                [
                    family,
                    cell,
                    f"{len(names)} x {table.shape[1]}",
                    f"{float(np.min(means)):.4f} to {float(np.max(means)):.4f}",
                    f"{found.sd:.4f} ({found.low:.4f} to {found.high:.4f})",
                    f"{found.nominal_df}, {found.df:.1f}",
                    f"{np.median(pairs):.4f}, {float(np.max(pairs)):.4f}",
                    f"{found.merit_sd:.4f}",
                    f"{lucky:.4f}",
                    f"{upper:.4f}",
                    *(f"{lucky * m:.4f}, {upper * m:.4f}" for m in maxima.values()),
                ]
            )
            for k in sorted({min(3, len(names)), len(names)}):
                luck, over = resample(table, k, _stream("resample", cell))
                bound = lucky * expected_max(k)
                sampled.append([family, cell, str(k), f"{luck:.4f}", f"{over:.4f}", f"{bound:.4f}"])
            if family == "lightgbm":
                gains = (gain_on_grid(lucky, k, _stream("grid", cell)) for k in CANDIDATES)
                gridded.append([cell, f"{lucky:.4f}", *(f"{gain:.4f}" for gain in gains)])
    head = ["Family", "Cell", "Candidates x worlds", "Means", "sigma_I (95 %)", "df, Box df"]
    head += ["sd of a pair: median, max", "sd of merits", "sigma_c", "sigma_c upper"]
    head += [f"Best of {k}: gain, upper" for k in CANDIDATES]
    out = ["## 1 Selection", ""]
    out += [f"E[max] = {', '.join(f'{m:.3f} (k = {k})' for k, m in maxima.items())}", ""]
    out += _table(head, main)
    out += ["Resampling of the worlds; the last column is sigma_c E[max of k]:", ""]
    out += _table(["Family", "Cell", "k", "luck", "over_open", "bound"], sampled)
    out += ["Family lightgbm, choosing by the mean rounded to 0.01:", ""]
    return out + _table(["Cell", "sigma_c", *(f"Best of {k}" for k in CANDIDATES)], gridded)


class Option(NamedTuple):
    """One option of definition 2 in one cell: means over its worlds."""

    numbers: float
    bits: float
    gains: tuple[float, ...]
    floored: float


def options_of(
    data: Data, cell: str, row: str, target: str, precision: float, base: str = BASES[0]
) -> dict[str, Option]:
    """Return the options of a cell and a model at one precision."""
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for line in data.of("knowledge", cell, row=row, target=target, base=base):
        groups.setdefault(line["option"], []).append(line)
    out = {}
    for option, lines in groups.items():
        sds = [line["sd"] for line in lines]
        if option == "total":  # one number per world: the prior is the spread over the worlds
            sds = [math.sqrt(statistics.fmean(sd**2 for sd in sds))] * len(lines)
        out[option] = Option(
            statistics.fmean(line["numbers"] for line in lines),
            statistics.fmean(
                line["numbers"] * bits_per_number(sd, precision)
                for line, sd in zip(lines, sds, strict=True)
            ),
            tuple(line[f"within_{precision}"] for line in lines),
            statistics.fmean(line[f"within_{precision}_floored"] for line in lines),
        )
    return out


def knowledge_section(data: Data) -> list[str]:
    """Return the tables of definition 2."""
    out = ["## 2 Value of exact knowledge", ""]
    head = ["Cell", "Score", "Option", "Numbers", "sd of log ratio", "Gain, exact"]
    for precision in PRECISIONS:
        head += [f"Gain, +-{precision:.0%}", f"Bits, +-{precision:.0%}"]
    for base, (target, rows) in itertools.product(BASES, KNOWLEDGE_ROWS.items()):
        for row in rows:
            body = []
            for cell in CELLS:
                by = {d: options_of(data, cell, row, target, d, base) for d in PRECISIONS}
                for option, first in by[PRECISIONS[0]].items():
                    wanted = {"row": row, "target": target, "option": option, "base": base}
                    lines = data.of("knowledge", cell, **wanted)
                    body.append(
                        [
                            cell,
                            f"{statistics.fmean(line['score'] for line in lines):.4f}",
                            option,
                            f"{first.numbers:.0f}",
                            f"{statistics.fmean(line['sd'] for line in lines):.4f}",
                            _spread([line["exact"] for line in lines]),
                        ]
                    )
                    for precision in PRECISIONS:
                        chosen = by[precision][option]
                        body[-1] += [_spread(chosen.gains), f"{chosen.bits:.0f}"]
            if body:
                out += [f"### {row}, {target}, {base}", "", *_table(head, body)]
    error = max((x["raking_error"] for x in data.kinds.get("knowledge", {}).values()), default=0.0)
    return [*out, f"Largest relative error of a total after {SWEEPS} sweeps: {error:.1e}", ""]


def precision_section(data: Data) -> list[str]:
    """Return the tables of definition 3."""
    out = ["## 3 Precision of a probe", ""]
    out += [f"One world's Score from the spread of a cell: +-{world_half_width():.4f}", ""]
    body = []
    for cell in CELLS:
        lines = data.of("world", cell)
        if lines:
            ratio = [2.0 * line["constant"] / line["excess"] for line in lines]
            units = [line["unit"] for line in lines]
            body.append([cell, _spread(ratio, 2), _spread(units, 5)])
    out += _table(["Cell", "2 c* / Excess(c*)", "2 / (W_e Excess(c*))"], body)
    body, single = [], []
    for row in KNOWLEDGE_ROWS["frequency"]:
        for cell in CELLS:
            for share in SHARES:
                lines = data.of("precision", cell, row=row, share=share)
                usable = [line for line in lines if line["error_up"] is not None]
                cells = [row, cell, f"{share:.0%}", f"{len(usable)} of {len(lines)}"]
                if usable:
                    cells += [
                        f"{statistics.fmean(line['a_up'] for line in usable):.2f}",
                        _spread([line["error_up"] for line in usable], 2, 100.0),
                        f"{statistics.fmean(line['a_down'] for line in usable):.2f}",
                        _spread([line["error_down"] for line in usable], 2, 100.0),
                        _spread([line["error_amplified"] for line in usable], 3, 100.0),
                    ]
                    body.append(cells)
            lines = data.of("one_policy", cell, row=row)
            if lines:
                medians = [line["doubled_median"] for line in lines]
                single.append(
                    [
                        row,
                        cell,
                        f"{statistics.fmean(medians):.1e}",
                        f"{max(line['doubled_max'] for line in lines):.1e}",
                        f"{statistics.fmean(line['lowest_median'] for line in lines):.1e}",
                        f"{max(line['lowest_max'] for line in lines):.1e}",
                        str(sum(line["lowest_above_width"] for line in lines)),
                    ]
                )
    head = ["Row", "Cell", "Share", "Worlds above 0", "a up", "Error up, %", "a down"]
    out += _table([*head, "Error down, %", "Error without a floor, %"], body)
    out += ["One policy: the change of a world's Score (mean of the medians, largest value):", ""]
    head = ["Row", "Cell", "Doubled, median", "Doubled, max", "Set to 1e-9, median"]
    return out + _table([*head, "Set to 1e-9, max", "Policies above 0.0346"], single)


def probing_gain(
    data: Data, cell: str, row: str, target: str, bits: float, base: str = BASES[0]
) -> float:
    """Return the largest probing gain on a cell mean for `bits` bits about the cell."""
    points = [
        (option.bits, option.floored)
        for precision in PRECISIONS
        for option in options_of(data, cell, row, target, precision, base).values()
    ]
    return best_use(points, bits / HIDDEN_WORLDS)


def actor_section(data: Data) -> list[str]:
    """Return the tables of definition 4."""
    sigma: dict[str, tuple[float, float]] = {}
    for cell in CELLS:
        names, table = candidate_table(data, "lightgbm", cell)
        if len(names) > 1 and table.shape[1] > 1:
            sd = interaction(table).sd
            sigma[cell] = (
                sd / math.sqrt(HIDDEN_WORLDS),
                sd * math.sqrt(1 / HIDDEN_WORLDS + 1 / OPEN_WORLDS),
            )
    out = ["## 4 Actors", "", "Mean over the six cells (smallest to largest cell).", ""]
    body = []
    for actor, k in zip(ACTORS, CANDIDATES, strict=True):
        maximum = expected_max(k)
        cells = [actor, str(k)]
        cells += [
            _spread([maximum * s[i] for s in sigma.values()]) if sigma else "" for i in (0, 1)
        ]
        body.append([*cells, f"{k * FLOOR_BITS:.0f}", f"{k * CELL_CEILING:.0f}"])
    head = ["Actor", "Scored", "Selection gain", "Selection gain, upper", "Bits, floor"]
    out += _table([*head, "Bits, ceiling"], body)
    channels = {"floor": FLOOR_BITS, "ceiling": CELL_CEILING}
    targets = KNOWLEDGE_ROWS.items()
    for channel, base, (target, rows) in itertools.product(channels, BASES, targets):
        for row in rows:
            wanted = {"row": row, "target": target, "base": base}
            cells_of = [cell for cell in CELLS if data.of("knowledge", cell, **wanted)]
            if not cells_of:
                continue
            body = []
            for k in CANDIDATES:
                bits = k * channels[channel]
                gains = [probing_gain(data, c, row, target, bits, base) for c in cells_of]
                body.append([str(k), _spread(gains), *(f"{gain:.4f}" for gain in gains)])
            out += [f"Probing gain, {row}, {target}, {base}, bits of the {channel}:", ""]
            out += _table(["Scored", "Six cells", *cells_of], body)
    return out


def mixing_tables(data: Data) -> list[str]:
    """Return the gains of the actors who mix candidates by world (definition 5)."""
    body = []
    for family in ("lightgbm", "rows, close"):
        found: list[list[tuple[float, int]]] = []
        for cell in CELLS:
            names, table = candidate_table(data, family, cell)
            if len(names) < 2 or table.shape[1] < 2:
                continue
            sigma = interaction(table).sd
            limit = float(np.mean(np.max(table, axis=0)) - np.max(np.mean(table, axis=1)))
            gains = [(limit, len(names))]
            for k in CANDIDATES[1:]:
                rng = _stream("mixing", cell, f"k{k}")
                draws = 20 if k > 1000 else 400
                gains.append(max((mix_by_world(sigma, k, v, rng, draws), v) for v in MIXED))
            found.append(gains)
            body.append([family, cell, *(f"{gain:.4f} ({v})" for gain, v in gains)])
        if found:
            columns_ = zip(*found, strict=True)
            body.append([family, "all", *(_spread([x for x, _ in c]) for c in columns_)])
    head = ["Family", "Cell", "Limit of the real candidates"]
    head += [f"{k} submissions" for k in CANDIDATES[1:]]
    title = "Mixing by world, gain on a cell mean (candidates per world):"
    return [title, "", *_table(head, body)] if body else []


def reading_curve(
    data: Data, cell: str, row: str, target: str, how: str
) -> list[tuple[float, float]]:
    """Return ``(cost, gain)`` of every option and level, the means over the worlds of a cell."""
    groups: dict[tuple[str, float], list[Mapping[str, Any]]] = {}
    for line in data.of("reading", cell, row=row, target=target, how=how):
        groups.setdefault((line["option"], line["level"]), []).append(line)
    return [
        (
            statistics.fmean(line["cost"] for line in lines),
            statistics.fmean(line["gain_floored"] for line in lines),
        )
        for lines in groups.values()
    ]


def stronger_section(data: Data) -> list[str]:
    """Return the tables of definition 5."""
    out = ["## 5 Stronger actors", "", *mixing_tables(data)]
    scores, body = [], []
    for target, rows in KNOWLEDGE_ROWS.items():
        for row in rows:
            wanted = {"row": row, "target": target}
            cells = [cell for cell in CELLS if data.of("reading", cell, **wanted)]
            if not cells:
                continue
            after = [
                statistics.fmean(x["score"] for x in data.of("reading", c, **wanted)) for c in cells
            ]
            scores.append([row, target, *(f"{value:.4f}" for value in after)])
            kinds = {
                "best reading, bits of the floor": ("best", FLOOR_BITS, 0),
                "best reading, bits of the ceiling": ("best", CELL_CEILING, 0),
                "simple prober": ("simple", 1.0, 1),
            }
            for name, (how, each, lost) in kinds.items():
                curves = [reading_curve(data, cell, row, target, how) for cell in cells]
                if not all(curves):
                    continue
                for k in CANDIDATES:
                    budget = (k - lost) * each / HIDDEN_WORLDS
                    gains = [best_use(curve, budget) for curve in curves]
                    start = [row, target, name, str(k), _spread(gains)]
                    body.append([*start, *(f"{gain:.4f}" for gain in gains)])
    if body:
        out += ["Scores of the corrected predictions, before any hidden number:", ""]
        out += _table(["Row", "Target", *CELLS], scores)
        out += ["Probing gain on a cell mean:", ""]
        out += _table(["Row", "Target", "Actor", "Scored", "Mean of the cells", *CELLS], body)
        told: dict[int, list[float]] = {}
        for x in data.kinds["reading"].values():
            if x["how"] == "simple" and x["score"] > 0.0:
                told.setdefault(x["level"], []).append(x["bits"] / x["level"])
        out += ["Bits that one submission of the simple prober returns, all rows and options:", ""]
        out += _table(
            ["Blocks per world", "Bits"], [[str(n), _spread(v, 2)] for n, v in told.items()]
        )
    return out


def summary(path: str) -> str:
    """Return the Markdown tables of an output file."""
    lines = read_lines(path)
    done = {(line["task"], line["part"]): line for line in lines if line["kind"] == "done"}
    data = Data(lines)
    out = [f"# Probing and selection, {SUITE}", ""]
    for part in PARTS:
        chosen = [line for (_, name), line in done.items() if name == part]
        if chosen:
            peak = max(line["peak_rss_mb"] or 0.0 for line in chosen)
            seconds = sum(line["seconds"] for line in chosen)
            out.append(f"- {part}: {len(chosen)} tasks, {seconds:.0f} s, peak {peak:.0f} MB")
    failed = [x for x in data.kinds.get("candidate", {}).values() if not x["converged"]]
    out += [f"- fits that did not converge: {len(failed)}", ""]
    sections = (selection_section, knowledge_section, precision_section, actor_section)
    for section in (*sections, stronger_section):
        out += section(data)
    return "\n".join(out)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("run", help="measure on the open tasks")
    sub.add_argument("path", help="output file, JSON lines (appended, resumable)")
    sub.add_argument("--base", required=True, help="output directory of leaderboard/baselines")
    sub.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    sub.add_argument("--tasks", nargs="+", metavar="LABEL", help="open tasks (default: all 48)")
    sub.add_argument("--workers", type=int, default=1)
    commands.add_parser("summary", help="print the tables").add_argument("path")
    args = parser.parse_args(argv)
    if getattr(args, "workers", 1) < 1:
        parser.error("--workers must be at least 1")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command: exit status 2 on a refusal, 1 if jobs failed, otherwise 0."""
    args = parse_args(argv)
    try:
        if args.command == "run":
            count = run(args.path, args.base, args.parts, args.tasks, args.workers)
            print(f"wrote {count} lines to {args.path}")
        else:
            print(summary(args.path))
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
