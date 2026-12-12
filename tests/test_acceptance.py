"""Acceptance protocol of v0.1 (docs/spec.md §9), run as written.

Every test here is marked slow: the statistical layer of the test strategy runs
in the nightly CI and before a release (``pytest --runslow``), not on every
push. Each acceptance world is generated once per level and test session
(`_world_row` and `_level_table` are cached), in this process and with fixed
seeds, so the run is deterministic. A failure message prints the whole table of
the level concerned (ceilings and Scores by world), so that the CI log is
enough to diagnose it.

The levels are defined by class ceilings (`insbench.ceilings`): the largest
Score that a log-linear model on the linear design and an additive model can
reach on the test part, computed from the truth. Level 0 must be log-linear;
level 1 additive, with a non-linear part that the linear design cannot follow;
level 2 must carry interactions that no additive model can represent. Which
baseline scores best is a result, reported by ``benchmarks/score_table.py``
and ``benchmarks/learning_curves.py``, not a criterion: the only model fitted
here is `PoissonGLM` at level 0, for its two criteria. `Null` and `Oracle` are
scored at every level as a check of the protocol itself (split, exposure,
claim counts and evaluation).

The acceptance worlds ``dgp_seed`` 1000-1019 are pre-registered (D-023): the
presets are tuned on ``dgp_seed`` 0-99 only, and nothing in this module may be
adjusted to the results it shows. Every world draws its portfolio with its own
sample seed, ``seed = dgp_seed``: sample streams depend on ``seed`` alone
(spec §2), so worlds that share a sample seed share their policies, and with
``seed = dgp_seed`` the acceptance worlds share none with each other or with
the tuning worlds (which used ``seed`` 0). The thresholds are those of spec
§9; ``target_freq`` comes from the level presets in `insbench.config`.

Cost, measured on a laptop with two BLAS threads on tuning worlds (the
acceptance worlds are run only to accept the final presets): per world about
0.8 s at level 0 (generation, ceilings, one `PoissonGLM` fit on 160,000
policies and its Wald test), 0.35 s at level 1 and 0.6 s at level 2
(generation, ceilings and two trivial models); 0.3-0.8 s per level for the
frequency check on 1,000,000 policies. The module takes about 40 s; peak
memory is about 1.4 GB, set by the frequency check. `_world_row` collects
garbage after each world, because the fitted statsmodels objects hold reference
cycles and the memory of several worlds would otherwise add up.
"""

import functools
import gc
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
"""§9 Data: policies per acceptance world; the sample seed of a world is its ``dgp_seed``."""
SPLIT_KIND: Final = "random"
"""§9 Data: kind of split; ceilings and Scores are computed on the test part."""
TEST_SIZE: Final = 0.2
"""§9 Data: share of policies in the test part."""
ACCEPTANCE_WORLDS: Final = tuple(range(1000, 1020))
"""§9 Worlds (D-023): the 20 pre-registered acceptance worlds, never used for tuning."""
ACCEPTANCE_LEVELS: Final = (0, 1, 2)
"""Levels of v0.1."""

LEVEL_0_MIN_LINEAR_CEILING: Final = 1.0 - 1e-6
"""§9 Level 0: linear ceiling in each acceptance world.

The level-0 truth is log-linear in the 39 columns of the linear design (spec
§8.4), so it is its own projection on the linear class and the ceiling is 1 up
to rounding and the second-order error of the last Newton step: far below
1e-9 (``tests/test_ceilings.py``). A world fails only if its truth has a part
outside the linear class that carries more than 1e-6 of Excess(c*), that is
if level 0 is not log-linear.
"""
LEVEL_0_MIN_GLM_SCORE: Final = 0.95
"""§9 Level 0: PoissonGLM Score in each acceptance world.

A correctly specified model with p = 39 parameters fitted on 160,000 policies
has an expected summed test Excess of about p / 4 = 10 against a summed
Excess(c*) of about 1,000 on the test part (spec §9, feasibility estimates):
an expected Score of about 0.99.
"""
LEVEL_0_MIN_WALD_P: Final = 0.001
"""§9 Level 0 (D-018): p-value of the coefficient-recovery Wald test in each world."""

LEVEL_1_MIN_ADDITIVE_CEILING: Final = 0.98
"""§9 Level 1: additive ceiling in each acceptance world.

The level-1 truth is additive (``lin`` and ``nonlin``, each a sum of
functions of one feature; no interactions, no steps). The additive class holds
every function of the integer features and of the categorical features
exactly, so it misses only what a cubic spline in log density with 20
interior knots cannot follow of the density effect: at most 5e-6 of the
Score on the tuning worlds ``dgp_seed`` 0-2 at the provisional preset. The
criterion requires that at most 2 % of the attainable Score lies outside the
additive class.
"""
MIN_STRUCTURE_MARGIN: Final = 0.08
"""§9 Levels 1 and 2: smallest share of the attainable Score that a level adds.

Level 1: additive ceiling minus linear ceiling; level 2: 1 minus the additive
ceiling (the pairwise ceiling is 1 by construction at ``interaction_order``
2). At level 1, 0.08 is about four times the estimation cost of the
83-parameter `PoissonGAM` at the protocol size: a summed test Excess of about
p / 4 = 21 against a summed Excess(c*) of about 1,000 at s = 0.6 (spec §9),
about 0.02 of the Score. The structure the level adds is then well above what
fitting a flexible model costs, so its effect on the Scores is not hidden by
estimation noise. At level 2 the `PoissonGAM` has 173 columns (it also
splines the ten noise features) and costs about 0.05 of the Score, so there
0.08 is only about 1.6 times its cost; the criterion then states that
interactions carry a visible share of the attainable Score, and the level-2
preset is far above it on the tuning worlds (spec §9).
"""

FREQUENCY_N_POLICIES: Final = 1_000_000
"""§9 Frequency: policies of the frequency check."""
FREQUENCY_DGP_SEED: Final = 1000
"""§9 Frequency: world of the frequency check."""
FREQUENCY_SEED: Final = 1000
"""§9 Frequency: sample seed of the frequency check (``seed = dgp_seed``)."""
FREQUENCY_TOLERANCE: Final = 0.02
"""§9 Frequency: maximal relative deviation of sum(N) / sum(e) from ``target_freq``.

β₀ makes the exposure-weighted mean of λ on the reference sample equal to
``target_freq`` (spec §5.5); at the presets the portfolio follows the
distribution of the reference sample. The relative standard deviation of
sum(N) / sum(e) on 1,000,000 policies is about 0.5 % (Poisson and Θ noise,
the sampling of the policies, and about 0.15 % from the finite reference
sample), so ±2 % is a 4-sigma band.
"""

# --- sanity bounds of the table (not acceptance criteria) ------------------------------

NULL_SCORE_FLOOR: Final = -0.05
"""Lowest Score accepted for `Null`; its Score must also be below 0.

`Null` predicts the training frequency ĉ = sum(N) / sum(e), and
Score(ĉ) = -[Excess(ĉ) - Excess(c*)] / Excess(c*) with
Excess(ĉ) - Excess(c*) = 2 [ĉ - c* - c* log(ĉ / c*)] > 0 per unit exposure
(spec §8.2, c* minimises Excess over constants). So the Score is negative
whenever ĉ != c*. With δ = ĉ / c* - 1 the numerator is about c* δ², and
Excess(c*) is about c* s² for log-normal λ with log-sd s and larger for the
heavier right tail of the generated λ (at level 1 it is 1.6 to 2 times c* s²),
so the Score is about -δ² / s² or closer to 0 (0.6 to 1 times it on tuning
worlds). The training part has about 8,900 expected claims (Poisson noise of
ĉ: 1.06 %); Θ and the difference between the mean λ of the training and of
the test policies add about 0.5 %, so δ has a standard deviation of about
1.2 % (root mean square 1.15 % over levels 0-2 and ``dgp_seed`` 0-2 with
``seed = dgp_seed``). For s ≥ 0.3 (`NULL_FLOOR_MIN_SIGNAL`) the floor needs
|δ| ≥ 0.3 * sqrt(0.05) = 6.7 %, more than 5.5 standard deviations, so it does
not fail by chance. It is a sanity bound for gross errors, not a calibration
test: a Null that misestimates the mean frequency by 20 % (a broken split,
exposure or count column) scores -0.04 to -0.13 depending on the level and
world, so the floor catches errors from about 25 % upward.
"""
NULL_FLOOR_MIN_SIGNAL: Final = 0.3
"""Smallest preset ``signal_strength`` for which the argument of `NULL_SCORE_FLOOR` holds."""


# --- one world, one level --------------------------------------------------------------


def _models(level: int) -> tuple[str, ...]:
    """Return the models scored in a world of `level`, in the order they are fitted."""
    return ("Null", "Oracle", "PoissonGLM") if level == 0 else ("Null", "Oracle")


@functools.cache
def _world_row(level: int, dgp_seed: int) -> dict[str, float]:
    """Run the §9 data protocol in one world and return its row of the level table.

    Every level: the linear and additive ceilings of the test part
    (``linear``, ``additive``), its Excess(c*) and the Scores of `Null` and
    `Oracle`. Level 0 adds the Score of `PoissonGLM` and the Wald p-value of
    its coefficient recovery (``wald_p``). ``seconds`` is the wall time of the
    world, for the report only.
    """
    if level == 0:
        pytest.importorskip("statsmodels")
    start = time.perf_counter()
    task = make_task(level, n_policies=N_POLICIES, dgp_seed=dgp_seed, seed=dgp_seed)
    train, test = task.split(SPLIT_KIND, test_size=TEST_SIZE)
    ceilings = task.ceilings(on=test)
    row: dict[str, float] = {
        "linear": ceilings.linear,
        "additive": ceilings.additive,
        "best_constant_excess": ceilings.best_constant_excess,
    }
    for name in _models(level):
        cls = getattr(insbench.baselines, name)
        model = cls(task) if name == "Oracle" else cls()
        model.fit(train)
        row[name] = task.evaluate(model.predict(test), on=test).score
        if name == "PoissonGLM":
            row["wald_p"] = insbench.baselines.coefficient_recovery(task, model).p_value
        del model
    row["seconds"] = time.perf_counter() - start
    del task, train, test
    gc.collect()
    return row


@functools.cache
def _level_table(level: int) -> pd.DataFrame:
    """Return the ceilings and Scores of every acceptance world of `level`.

    One row per ``dgp_seed``; the derived columns ``1 - linear``,
    ``additive - linear`` and ``1 - additive`` are the quantities of the
    criteria.
    """
    table = pd.DataFrame(
        [_world_row(level, dgp_seed) for dgp_seed in ACCEPTANCE_WORLDS],
        index=pd.Index(ACCEPTANCE_WORLDS, name="dgp_seed"),
    )
    table["1 - linear"] = 1.0 - table["linear"]
    table["additive - linear"] = table["additive"] - table["linear"]
    table["1 - additive"] = 1.0 - table["additive"]
    return table


def _report(level: int) -> str:
    """Format the table of `level` with its medians for a failure message."""
    table = _level_table(level)
    medians = table.median()
    lines = [
        f"level {level} ({LEVELS[level].name}): {N_POLICIES:,} policies, seed = dgp_seed, "
        f"split {SPLIT_KIND!r} {TEST_SIZE}; ceilings and Scores on the test part",
        table.to_string(float_format=lambda value: f"{value:.6g}"),
        "median  " + "  ".join(f"{name} {medians[name]:.6g}" for name in table.columns),
    ]
    return "\n" + "\n".join(lines)


def _failing(table: pd.DataFrame, column: str, threshold: float) -> list[int]:
    """Return the worlds whose `column` is below `threshold` (or undefined)."""
    return table.index[~(table[column] >= threshold)].tolist()


# --- level 0 ---------------------------------------------------------------------------


def test_level_0_linear_ceiling_is_one_in_every_world() -> None:
    table = _level_table(0)
    failing = _failing(table, "linear", LEVEL_0_MIN_LINEAR_CEILING)
    assert not failing, (
        f"linear ceiling < 1 - 1e-6 in {failing}: level 0 is not log-linear" + _report(0)
    )


def test_level_0_glm_scores_at_least_095_in_every_world() -> None:
    table = _level_table(0)
    failing = _failing(table, "PoissonGLM", LEVEL_0_MIN_GLM_SCORE)
    assert not failing, f"PoissonGLM Score < {LEVEL_0_MIN_GLM_SCORE} in {failing}" + _report(0)


def test_level_0_wald_p_value_at_least_0001_in_every_world() -> None:
    table = _level_table(0)
    failing = _failing(table, "wald_p", LEVEL_0_MIN_WALD_P)
    assert not failing, f"Wald p < {LEVEL_0_MIN_WALD_P} in {failing}" + _report(0)


# --- level 1 ---------------------------------------------------------------------------


def test_level_1_additive_ceiling_at_least_098_in_every_world() -> None:
    table = _level_table(1)
    failing = _failing(table, "additive", LEVEL_1_MIN_ADDITIVE_CEILING)
    message = f"additive ceiling < {LEVEL_1_MIN_ADDITIVE_CEILING} in {failing}"
    assert not failing, message + _report(1)


def test_level_1_additive_ceiling_exceeds_linear_by_008_in_every_world() -> None:
    table = _level_table(1)
    failing = _failing(table, "additive - linear", MIN_STRUCTURE_MARGIN)
    assert not failing, (
        f"additive - linear ceiling < {MIN_STRUCTURE_MARGIN} in {failing}" + _report(1)
    )


# --- level 2 ---------------------------------------------------------------------------


def test_level_2_interactions_carry_at_least_008_in_every_world() -> None:
    table = _level_table(2)
    failing = _failing(table, "1 - additive", MIN_STRUCTURE_MARGIN)
    assert not failing, f"1 - additive ceiling < {MIN_STRUCTURE_MARGIN} in {failing}" + _report(2)


# --- sanity of the table ---------------------------------------------------------------


@pytest.mark.parametrize("level", ACCEPTANCE_LEVELS)
def test_oracle_scores_one_and_null_slightly_below_zero(level: int) -> None:
    preset = LEVELS[level].knobs
    assert preset is not None
    assert preset.signal_strength >= NULL_FLOOR_MIN_SIGNAL, "the Null floor assumes s >= 0.3"
    table = _level_table(level)
    assert (table["Oracle"] == 1.0).all(), "the Oracle must score exactly 1" + _report(level)
    null = table["Null"]
    assert ((null >= NULL_SCORE_FLOOR) & (null < 0.0)).all(), (
        f"Null Score outside [{NULL_SCORE_FLOOR}, 0)" + _report(level)
    )


# --- frequency -------------------------------------------------------------------------


@pytest.mark.parametrize("level", ACCEPTANCE_LEVELS)
def test_observed_frequency_is_within_two_percent_of_target(level: int) -> None:
    task = make_task(
        level, n_policies=FREQUENCY_N_POLICIES, dgp_seed=FREQUENCY_DGP_SEED, seed=FREQUENCY_SEED
    )
    data = task.data
    observed = float(np.sum(data.claim_count) / np.sum(data.exposure))
    target = task.knobs["target_freq"]
    del task, data
    gc.collect()
    preset = LEVELS[level].knobs
    assert preset is not None
    assert target == preset.target_freq
    assert abs(observed / target - 1.0) <= FREQUENCY_TOLERANCE, (
        f"level {level}: sum(N) / sum(e) = {observed:.5f}, target_freq {target}"
    )
