"""Acceptance protocol of v0.1 (docs/spec.md §9), run as written.

Every test here is marked slow: the statistical layer of the test strategy runs
in the nightly CI and before a release (``pytest --runslow``), not on every
push. Each acceptance world is generated once and each model is fitted once
per test session (`_world_scores` and `_level_table` are cached), in this
process and with fixed seeds, so the run is deterministic. A failure message
prints the whole table of Scores by world of the level concerned, so that the
CI log is enough to diagnose it.

The acceptance worlds ``dgp_seed`` 1000-1019 are pre-registered (D-023): the
presets are tuned on ``dgp_seed`` 0-99 only, and nothing in this module may be
adjusted to the results it shows. The thresholds are those of spec §9; the
expected winner and ``target_freq`` come from the level presets in
`insbench.config`.

Cost, measured on a laptop (one BLAS thread): 11 min 40 s for the module, of
which level 2 takes the largest part (about 20 s per world). Peak memory is
about 4.5 GB, set by one `PoissonGAM` fit at level 2 (200,000 policies, about
165 design columns); `_world_scores` collects garbage after each world, because
the fitted statsmodels objects hold reference cycles and the memory of several
worlds would otherwise add up (9 GB was measured without the collection).
"""

import functools
import gc
import statistics
import time
from typing import Final

import numpy as np
import pandas as pd
import pytest

import insbench.baselines
from insbench import make_task
from insbench.config import LEVELS

pytestmark = pytest.mark.slow

# --- protocol and thresholds (docs/spec.md §9) -----------------------------------------

N_POLICIES: Final = 200_000
"""§9 Data: policies per acceptance world."""
SEED: Final = 0
"""§9 Data: sample seed of every acceptance world."""
SPLIT_KIND: Final = "random"
"""§9 Data: kind of split; Scores are computed on the test part."""
TEST_SIZE: Final = 0.2
"""§9 Data: share of policies in the test part."""
ACCEPTANCE_WORLDS: Final = tuple(range(1000, 1020))
"""§9 Worlds (D-023): the 20 pre-registered acceptance worlds, never used for tuning."""

LEVEL_0_MIN_GLM_SCORE: Final = 0.95
"""§9 Level 0: PoissonGLM Score in each acceptance world."""
LEVEL_0_MIN_WALD_P: Final = 0.001
"""§9 Level 0 (D-018): p-value of the coefficient-recovery Wald test in each world."""

WINNER_LEVELS: Final = (1, 2)
"""§9 Levels 1 and 2: the levels whose expected winner is checked."""
COMPETITORS: Final = ("PoissonGLM", "PoissonGAM", "LightGBMPoisson")
"""§9 Levels 1 and 2: "the baselines" among which the expected winner must be best."""
MIN_WORLDS_WON: Final = 18
"""§9 Levels 1 and 2: worlds out of 20 in which the expected winner has the best Score."""
MIN_MEDIAN_GAP: Final = 0.05
"""§9 Levels 1 and 2: median Score of the winner minus the second-best median."""

FREQUENCY_N_POLICIES: Final = 1_000_000
"""§9 Frequency: policies of the frequency check."""
FREQUENCY_DGP_SEED: Final = 1000
"""§9 Frequency: world of the frequency check (its sample seed is `SEED`)."""
FREQUENCY_TOLERANCE: Final = 0.02
"""§9 Frequency: maximal relative deviation of sum(N) / sum(e) from ``target_freq``."""

# --- sanity bounds of the table (not acceptance criteria) ------------------------------

NULL_SCORE_FLOOR: Final = -0.05
"""Lowest Score accepted for `Null`; its Score must also be below 0.

`Null` predicts the training frequency ĉ = sum(N) / sum(e), and
Score(ĉ) = -[Excess(ĉ) - Excess(c*)] / Excess(c*) with
Excess(ĉ) - Excess(c*) = 2 [ĉ - c* - c* log(ĉ / c*)] > 0 per unit exposure
(spec §8.2, c* minimises Excess over constants). So the Score is negative
whenever ĉ != c*, and for log-normal λ with log-sd s it is about
-(ĉ / c* - 1)² / s². The training part has about 8,800 expected claims, so the
relative error of ĉ has a standard deviation of about 1.1 %. On the 400
tuning-world runs of levels 1 and 2 (dgp_seed 0-99, s from 0.45 to 0.6) the
lowest Null Score was -0.0077; the floor is 6.5 times further out. A Null that
misestimates the mean frequency by 20 % (a broken split, exposure or count
column) scores about -0.11 at s = 0.6 and fails.
"""

MODELS: Final = ("Null", "Oracle", *COMPETITORS)
"""Columns of the Score table, in the order the models are fitted."""


# --- one world, one level --------------------------------------------------------------


@functools.cache
def _world_scores(level: int, dgp_seed: int) -> dict[str, float]:
    """Run the §9 data protocol in one world and return the Scores of all models.

    Level 0 adds the Wald p-value of the coefficient recovery of the fitted GLM
    (``wald_p``). ``seconds`` is the wall time of the world, for the report only.
    """
    pytest.importorskip("statsmodels")
    pytest.importorskip("patsy")
    pytest.importorskip("lightgbm")
    start = time.perf_counter()
    task = make_task(level, n_policies=N_POLICIES, dgp_seed=dgp_seed, seed=SEED)
    train, test = task.split(SPLIT_KIND, test_size=TEST_SIZE)
    row: dict[str, float] = {}
    for name in MODELS:
        cls = getattr(insbench.baselines, name)
        model = cls(task) if name == "Oracle" else cls()
        model.fit(train)
        row[name] = task.evaluate(model.predict(test), on=test).score
        if level == 0 and name == "PoissonGLM":
            row["wald_p"] = insbench.baselines.coefficient_recovery(task, model).p_value
    row["seconds"] = time.perf_counter() - start
    del task, train, test, model
    gc.collect()
    return row


@functools.cache
def _level_table(level: int) -> pd.DataFrame:
    """Return the Scores of every model in every acceptance world of `level`.

    One row per ``dgp_seed``; column ``best`` names the competitor with the
    highest Score.
    """
    table = pd.DataFrame(
        [_world_scores(level, dgp_seed) for dgp_seed in ACCEPTANCE_WORLDS],
        index=pd.Index(ACCEPTANCE_WORLDS, name="dgp_seed"),
    )
    table["best"] = table[list(COMPETITORS)].idxmax(axis=1)
    return table


def _report(level: int) -> str:
    """Format the Score table of `level` with its medians for a failure message."""
    table = _level_table(level)
    medians = table[list(MODELS)].median()
    lines = [
        f"level {level}, expected winner {LEVELS[level].expected_winner}; "
        f"{N_POLICIES:,} policies, seed {SEED}, split {SPLIT_KIND!r} {TEST_SIZE}",
        table.to_string(float_format=lambda value: f"{value:.5f}"),
        "median  " + "  ".join(f"{name} {medians[name]:.4f}" for name in MODELS),
    ]
    return "\n" + "\n".join(lines)


def _winner(level: int) -> str:
    """Return the expected winner of `level` from its preset, checked to be a competitor."""
    winner = LEVELS[level].expected_winner
    assert winner in COMPETITORS, f"level {level}: expected winner {winner!r} is not fitted"
    return winner


# --- level 0 ---------------------------------------------------------------------------


def test_glm_scores_at_least_095_in_every_level_0_world() -> None:
    table = _level_table(0)
    failing = table.index[table["PoissonGLM"] < LEVEL_0_MIN_GLM_SCORE].tolist()
    assert not failing, f"PoissonGLM Score < {LEVEL_0_MIN_GLM_SCORE} in {failing}" + _report(0)


def test_wald_p_value_at_least_0001_in_every_level_0_world() -> None:
    table = _level_table(0)
    failing = table.index[table["wald_p"] < LEVEL_0_MIN_WALD_P].tolist()
    assert not failing, f"Wald p < {LEVEL_0_MIN_WALD_P} in {failing}" + _report(0)


# --- levels 1 and 2 --------------------------------------------------------------------


@pytest.mark.parametrize("level", WINNER_LEVELS)
def test_expected_winner_is_best_in_at_least_18_of_20_worlds(level: int) -> None:
    winner = _winner(level)
    table = _level_table(level)
    others = [name for name in COMPETITORS if name != winner]
    won = int((table[winner] > table[others].max(axis=1)).sum())
    assert won >= MIN_WORLDS_WON, (
        f"{winner} is best in {won} of {len(table)} worlds, needs {MIN_WORLDS_WON}" + _report(level)
    )


@pytest.mark.parametrize("level", WINNER_LEVELS)
def test_expected_winner_median_exceeds_second_best_by_005(level: int) -> None:
    winner = _winner(level)
    table = _level_table(level)
    medians = {name: statistics.median(table[name]) for name in COMPETITORS}
    second = max(median for name, median in medians.items() if name != winner)
    gap = medians[winner] - second
    assert gap >= MIN_MEDIAN_GAP, (
        f"median Score of {winner} exceeds the second best by {gap:.4f}, needs {MIN_MEDIAN_GAP}"
        + _report(level)
    )


# --- sanity of the table ---------------------------------------------------------------


@pytest.mark.parametrize("level", [0, *WINNER_LEVELS])
def test_oracle_scores_one_and_null_slightly_below_zero(level: int) -> None:
    table = _level_table(level)
    assert (table["Oracle"] == 1.0).all(), "the Oracle must score exactly 1" + _report(level)
    null = table["Null"]
    assert ((null >= NULL_SCORE_FLOOR) & (null < 0.0)).all(), (
        f"Null Score outside [{NULL_SCORE_FLOOR}, 0)" + _report(level)
    )


# --- frequency -------------------------------------------------------------------------


@pytest.mark.parametrize("level", [0, *WINNER_LEVELS])
def test_observed_frequency_is_within_two_percent_of_target(level: int) -> None:
    task = make_task(level, n_policies=FREQUENCY_N_POLICIES, dgp_seed=FREQUENCY_DGP_SEED, seed=SEED)
    data = task.data
    observed = float(np.sum(data.claim_count) / np.sum(data.exposure))
    target = task.knobs["target_freq"]
    preset = LEVELS[level].knobs
    assert preset is not None
    assert target == preset.target_freq
    assert abs(observed / target - 1.0) <= FREQUENCY_TOLERANCE, (
        f"level {level}: sum(N) / sum(e) = {observed:.5f}, target_freq {target}"
    )
