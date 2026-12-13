"""Acceptance protocols of v0.1 (docs/spec.md §9) and v0.2 (§10.10), run as written.

Every test here is marked slow: the statistical layer of the test strategy runs
in the nightly CI and before a release (``pytest --runslow``), not on every
push. Each acceptance world is generated once per level and test session
(`_world_row` and `_level_table` are cached), in this process and with fixed
seeds, so the run is deterministic. A failure message prints the table of the
level concerned (ceilings and Scores by world), so that the CI log is enough to
diagnose it.

The levels are defined by class ceilings (`insbench.ceilings`): the largest
Score that a log-linear model on the linear design and an additive model can
reach on the test part, computed from the truth. Level 0 must be log-linear;
level 1 additive, with a non-linear part that the linear design cannot follow;
level 2 must carry interactions that no additive model can represent. Which
baseline scores best is a result, reported by ``benchmarks/score_table.py``
and ``benchmarks/learning_curves.py``, not a criterion: the only models fitted
here are `PoissonGLM` and `GammaGLM` at level 0, for their criteria. `Null` and
`Oracle` are scored at every level, for the frequency, the severity and the
pure premium, as a check of the protocol itself (split, exposure, claim counts,
claim amounts and evaluation).

v0.2 adds the criteria of spec §10.10 (D-071): the mean claim amount of
1,000,000 policies is within ±5 % of ``target_sev`` at levels 0-2 in three
settings of the severity knobs; `GammaGLM` recovers the severity coefficients
at level 0 in every acceptance world (robust joint Wald p ≥ 0.001); and the
severity knobs leave the frequency unchanged. The last criterion has two
parts: the v0.1 world snapshots ``world_l*_d*.json`` (features, exposure,
claim counts, λ and the split) must stay byte-identical, which
``tests/golden/test_golden_worlds.py`` checks on every push; and for each of
the six severity knobs a non-default value must leave the policies table, λ
and the split unchanged, which
`test_severity_knobs_leave_the_frequency_unchanged` checks here at every level
on an acceptance world (``tests/test_task.py`` checks it at level 2 on a small
portfolio in the fast suite).

The acceptance worlds ``dgp_seed`` 1000-1019 are pre-registered (D-023): the
presets are tuned on ``dgp_seed`` 0-99 only, and nothing in this module may be
adjusted to the results it shows. Every world draws its portfolio with its own
sample seed, ``seed = dgp_seed``: sample streams depend on ``seed`` alone
(spec §2), so worlds that share a sample seed share their policies, and with
``seed = dgp_seed`` the acceptance worlds share none with each other or with
the tuning worlds (which used ``seed`` 0). The thresholds are those of spec
§9 and §10.10; ``target_freq`` and ``target_sev`` come from the level presets
in `insbench.config`. The sanity bounds of `Null` for the severity and the
pure premium were argued from standard errors measured on the tuning worlds
``dgp_seed`` 0-9 (``seed = dgp_seed``), not on the acceptance worlds.

Cost, measured on a laptop (v0.2 run of this module): per world about 0.95 s
at level 0 (generation, ceilings, one `PoissonGLM` fit on 160,000 policies and
its Wald test, one `GammaGLM` fit and its Wald test), 0.55 s at level 1 and
1.1 s at level 2 (generation, ceilings, and `Null` and `Oracle` for three
targets); 0.4-1.4 s per level and setting for the frequency and severity
checks on 1,000,000 policies; 2-7 s per level for the invariance check (eight
tasks of 200,000 policies). The module takes about 75 s; peak memory is about
1.2 GB, set by the checks on 1,000,000 policies. `_world_row` and `_portfolio`
collect garbage after each world, because the fitted statsmodels objects hold
reference cycles and the memory of several worlds would otherwise add up.
"""

import functools
import gc
import math
import time
from typing import Final

import numpy as np
import pandas as pd
import pytest

import insbench.baselines
from insbench import make_task
from insbench.config import LEVELS
from insbench.task import Dataset, Task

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
"""Levels of v0.1 (and of v0.2, which adds the severity to the same levels)."""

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

# --- protocol and thresholds of v0.2 (docs/spec.md §10.10) -----------------------------

SEVERITY_N_POLICIES: Final = 1_000_000
"""§10.10 Mean severity: policies of the mean-severity check."""
SEVERITY_DGP_SEED: Final = 1000
"""§10.10 Mean severity: world of the mean-severity check."""
SEVERITY_SEED: Final = 1000
"""§10.10 Mean severity: sample seed of the mean-severity check (``seed = dgp_seed``)."""
SEVERITY_SETTINGS: Final[dict[str, dict[str, object]]] = {
    "defaults": {},
    "lognormal, tail 2.5, rho 0.5": {
        "severity_family": "lognormal",
        "tail_prob": 0.05,
        "tail_alpha": 2.5,
        "freq_sev_dependence": 0.5,
    },
    "gamma, tail 2.2, rho -0.5": {
        "severity_family": "gamma",
        "tail_prob": 0.05,
        "tail_alpha": 2.2,
        "freq_sev_dependence": -0.5,
    },
}
"""§10.10 Mean severity: the three settings, as overrides of the level presets.

The defaults (gamma body, no tail, rho = 0); a lognormal body with a Pareto
tail of index 2.5 on 5 % of the claims and rho = 0.5; a gamma body with a tail
of index 2.2 and rho = -0.5. rho = -0.5 is valid at every level: the presets have
``frailty_var`` at most 0.3, so -1 / (2 frailty_var) ≤ -1.67 (spec §10.1).
"""
SEVERITY_TOLERANCE: Final = 0.05
"""§10.10 Mean severity: maximal relative deviation of sum(amount) / sum(N) from ``target_sev``.

γ₀ makes the claim-weighted mean of ``mu_true`` on the reference sample equal
to ``target_sev`` (spec §10.3), and the expected amount of a claim is
``mu_true`` for every family, tail and rho (§10.4). 1,000,000 policies have
about 56,000 claims; the coefficient of variation of one amount is at most
about 2.3 (body and tail at most 2.07 at alpha = 2.2, with the spread of
``mu_true`` and of the dependence factor), so the relative standard deviation
of the mean is about 1 % and ±5 % is a band of about 5 sd (D-071). The test
prints the observed standard error (clustered by policy) with the ratio.
"""
LEVEL_0_MIN_SEVERITY_WALD_P: Final = 0.001
"""§10.10 Severity coefficients (D-071): Wald p-value of the severity recovery in each world.

``coefficient_recovery(task, target="severity")``: a `GammaGLM` fitted on the
training part of ``split("random", 0.2)`` of 200,000 policies (about 9,000
claims) against ``task.card().severity_linear_coefficients``, with the robust
covariance clustered by policy (spec §10.8). The criterion of v0.1 (D-018,
D-047). The p-value of a correct generator is uniform only in the limit. At
this size the clustered covariance is noisy (the amounts are exponential at
the defaults, with kurtosis 9), so W is stochastically larger than
chi-squared with 39 df and the test rejects more often than 0.001. Measured
on the tuning worlds ``dgp_seed`` 0-199 (``seed = dgp_seed``): p < 0.001 in
2 of 200 worlds; in 30,000 draws of the claim amounts given the training
policies and their claim counts in these worlds, mean W 41.1 (sd 9.6,
against 39 and 8.8) and p < 0.001 in 0.33 % (95 % interval 0.26-0.41 %,
worlds as clusters). So each correct world fails with probability about
0.003, and at least one of 20 worlds with probability about 6.5 %
(5.1-7.8 %), not 2 %.
"""
INVARIANCE_CHANGES: Final[dict[str, dict[str, object]]] = {
    "target_sev": {"target_sev": 750.0},
    "sev_signal_strength": {"sev_signal_strength": 1.1},
    "severity_family": {"severity_family": "lognormal"},
    "tail_prob": {"tail_prob": 0.05},
    "tail_alpha": {"tail_alpha": 3.5},
    "freq_sev_dependence": {"freq_sev_dependence": 0.6},
    "all six": {
        "target_sev": 750.0,
        "sev_signal_strength": 1.1,
        "severity_family": "lognormal",
        "tail_prob": 0.05,
        "tail_alpha": 3.5,
        "freq_sev_dependence": -0.6,
    },
}
"""§10.10 Frequency unchanged: a non-default value of each severity knob, and all six at once.

``tail_alpha`` alone is not used (``tail_prob`` is 0 at the presets), so the
last case changes it together with ``tail_prob``; rho = ±0.6 is valid at every
level (``frailty_var`` ≤ 0.3 at the presets).
"""
UNUSED_ALONE: Final = frozenset({"tail_alpha"})
"""Changes of `INVARIANCE_CHANGES` that leave the claim amounts unchanged at the presets."""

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

SEVERITY_NULL_SCORE_FLOOR: Final = -0.05
"""Lowest severity Score accepted for ``Null(target="severity")``; it must also be below 0.

The model predicts the training severity ĉ = sum(S) / sum(N), and with the
gamma deviance (spec §10.7) Excess(ĉ) - Excess(c*) = 2 [c*/ĉ - 1 + log(ĉ/c*)]
per unit weight e λ (Bregman, c* the claim-weighted mean of ``mu_true`` on
the test part), about δ² for δ = ĉ / c* - 1; it is positive whenever ĉ != c*,
so the Score is negative. Excess(c*) = 2 [log c* - mean log ``mu_true``] is
about s_sev² for log-normal ``mu_true`` with log-sd s_sev and larger for a
heavier right tail, so the Score is about -δ² / s_sev² or closer to 0 (0.44 to
1.03 times it on the tuning worlds ``dgp_seed`` 0-9 at levels 0-2,
``seed = dgp_seed``). δ is the error of a mean of about 9,000 training claims
with a coefficient of variation of about 1.09 (gamma body of CV 1 and the
spread of ``mu_true``): 1.15 %, plus about 0.2 % from the c* of the 40,000
test policies; the root mean square of δ on those 30 tuning worlds is 1.18 %.
For s_sev ≥ 0.3 (`NULL_FLOOR_MIN_SIGNAL`, the preset ``sev_signal_strength``
is 0.3) the floor needs |δ| ≥ 0.3 * sqrt(0.05 / 1.03) = 6.6 %, more than 5.5
standard deviations. A sanity bound for gross errors: a severity 20 % off
scores -0.2 to -0.45.
"""
PURE_PREMIUM_NULL_SCORE_FLOOR: Final = -0.05
"""Lowest Score accepted for ``Null(target="pure_premium")``; it must also be below 0.

The model predicts ĉ = sum(S) / sum(e). With the Tweedie deviance of power
1.5, Excess(ĉ) - Excess(c*) = D(c*, ĉ) ≈ c*^0.5 δ² (Bregman, c* the
exposure-weighted mean of ``pp_true`` on the test part, δ = ĉ / c* - 1) and
Excess(c*) ≈ c*^0.5 s_pp² exp(-s_pp² / 8) for log-normal ``pp_true`` with
log-sd s_pp, so the Score is about -δ² / s_pp² (0.55 to 1.02 times it on the
tuning worlds ``dgp_seed`` 0-9 at levels 0-2, with s_pp measured on the test
part). δ is the error of a compound sum over about 9,000 training claims,
relative sd about sqrt((1 + 1.19) / 9,000) = 1.6 %, plus the frailty and the
c* of the test part; its root mean square on those 30 tuning worlds is
1.93 %. On the reference sample s_pp² = s² + s_sev² + 2 r s s_sev, with r the
correlation of log λ and log ``mu_true`` (``corr_log_lambda_log_mu`` of the
card); at the presets (s = 0.6, s_sev = 0.3) it is at least 0.3 for r = -1 and
0.67 for r ≥ 0 (r was 0.35 to 0.88 on the tuning worlds). The test requires
s_pp ≥ 0.45 on the reference sample of every world (`PURE_PREMIUM_MIN_SD`,
r ≥ -0.69); then the floor needs |δ| ≥ 0.45 * sqrt(0.05 / 1.02) = 10 %, more
than 5 standard deviations (7.7 for r ≥ 0). A sanity bound for gross errors:
a pure premium 25 % off scores about -0.1.
"""
PURE_PREMIUM_MIN_SD: Final = 0.45
"""Smallest sd of log ``pp_true`` on the reference sample for which the argument above holds."""

TARGET_PREFIXES: Final[dict[str, str]] = {
    "frequency": "",
    "severity": "sev ",
    "pure_premium": "pp ",
}
"""Prefix of the columns of the level table for each target; the frequency has none (v0.1)."""
SEVERITY_COLUMNS: Final = (
    "sev Null",
    "sev Oracle",
    "pp Null",
    "pp Oracle",
    "sd_log_pp",
    "sev GammaGLM",
    "sev wald_p",
)
"""Columns of the level table that the v0.2 tests look at (the last two at level 0 only)."""


# --- one world, one level --------------------------------------------------------------


def _models(level: int) -> tuple[str, ...]:
    """Return the frequency models scored in a world of `level`, in the order they are fitted."""
    return ("Null", "Oracle", "PoissonGLM") if level == 0 else ("Null", "Oracle")


def _score(task: Task, target: str, prediction: np.ndarray, on: Dataset) -> float:
    """Return the Score of `prediction` for `target` on the policies of `on`."""
    if target == "frequency":
        return task.evaluate(prediction, on=on).score
    if target == "severity":
        return task.evaluate_severity(prediction, on=on).score
    return task.evaluate_pure_premium(prediction, on=on).score


def _sd_log_pure_premium(task: Task) -> float:
    """Return the sd of log ``pp_true`` on the reference sample, from the card of `task`."""
    world = task.card().world
    s = float(world["reference"]["sd_log_lambda"])
    severity = world["severity"]["reference"]
    s_sev, r = float(severity["sd_log_mu"]), float(severity["corr_log_lambda_log_mu"])
    return math.sqrt(s**2 + s_sev**2 + 2.0 * r * s * s_sev)


@functools.cache
def _world_row(level: int, dgp_seed: int) -> dict[str, float]:
    """Run the §9 data protocol in one world and return its row of the level table.

    Every level: the linear and additive ceilings of the test part
    (``linear``, ``additive``), its Excess(c*), the Scores of `Null` and
    `Oracle` for the frequency (``Null``, ``Oracle``), the severity (``sev``
    prefix) and the pure premium (``pp`` prefix), and the sd of log
    ``pp_true`` on the reference sample (``sd_log_pp``). Level 0 adds the
    Score of `PoissonGLM` and the Wald p-value of its coefficient recovery
    (``wald_p``), and the severity Score of `GammaGLM` with the Wald p-value of
    the severity recovery (``sev GammaGLM``, ``sev wald_p``). ``seconds`` is
    the wall time of the world, for the report only.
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
    for target in ("severity", "pure_premium"):
        prefix = TARGET_PREFIXES[target]
        null = insbench.baselines.Null(target=target).fit(train)
        row[prefix + "Null"] = _score(task, target, null.predict(test), test)
        oracle = insbench.baselines.Oracle(task, target=target).fit(train)
        row[prefix + "Oracle"] = _score(task, target, oracle.predict(test), test)
    row["sd_log_pp"] = _sd_log_pure_premium(task)
    if level == 0:
        gamma = insbench.baselines.GammaGLM().fit(train)
        row["sev GammaGLM"] = task.evaluate_severity(gamma.predict(test), on=test).score
        recovery = insbench.baselines.coefficient_recovery(task, gamma, target="severity")
        row["sev wald_p"] = recovery.p_value
        del gamma, recovery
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


def _report(level: int, columns: tuple[str, ...] | None = None) -> str:
    """Format the table of `level` (or its `columns` that exist) with medians for a failure."""
    table = _level_table(level)
    if columns is not None:
        table = table[[name for name in (*columns, "seconds") if name in table.columns]]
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


def test_level_0_severity_wald_p_value_at_least_0001_in_every_world() -> None:
    # Spec §10.10, "Severity coefficients".
    table = _level_table(0)
    failing = _failing(table, "sev wald_p", LEVEL_0_MIN_SEVERITY_WALD_P)
    message = f"severity Wald p < {LEVEL_0_MIN_SEVERITY_WALD_P} in {failing}"
    assert not failing, message + _report(0, SEVERITY_COLUMNS)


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


@pytest.mark.parametrize("target", ["severity", "pure_premium"])
@pytest.mark.parametrize("level", ACCEPTANCE_LEVELS)
def test_oracle_scores_one_and_null_slightly_below_zero_for_amounts(
    level: int, target: str
) -> None:
    preset = LEVELS[level].knobs
    assert preset is not None
    table = _level_table(level)
    report = _report(level, SEVERITY_COLUMNS)
    if target == "severity":
        assert preset.sev_signal_strength >= NULL_FLOOR_MIN_SIGNAL, (
            "the severity Null floor assumes s_sev >= 0.3"
        )
        floor = SEVERITY_NULL_SCORE_FLOOR
    else:
        assert (table["sd_log_pp"] >= PURE_PREMIUM_MIN_SD).all(), (
            f"the pure-premium Null floor assumes sd(log pp) >= {PURE_PREMIUM_MIN_SD} on the "
            "reference sample" + report
        )
        floor = PURE_PREMIUM_NULL_SCORE_FLOOR
    prefix = TARGET_PREFIXES[target]
    assert (table[prefix + "Oracle"] == 1.0).all(), (
        f"the Oracle must score exactly 1 for the {target}" + report
    )
    null = table[prefix + "Null"]
    assert ((null >= floor) & (null < 0.0)).all(), (
        f"Null Score for the {target} outside [{floor}, 0)" + report
    )


# --- frequency and severity of 1,000,000 policies --------------------------------------


@functools.cache
def _portfolio(
    level: int, n_policies: int, dgp_seed: int, seed: int, setting: str
) -> dict[str, float]:
    """Generate one large task and return its observed and expected frequency and severity.

    `setting` names the overrides in `SEVERITY_SETTINGS` (``"defaults"``: the
    preset). The frequency check and the mean-severity check with the defaults
    share the task when they use the same size and seeds. Keys:
    ``observed_frequency`` (sum(N) / sum(e)), ``target_freq``, ``n_claims``,
    ``observed_severity`` (sum(amount) / sum(N)), its standard error
    ``severity_se`` (delta method, clustered by policy:
    sqrt(sum_i (S_i - r N_i)²) / sum(N)), ``expected_severity`` (the
    claim-weighted mean of ``mu_true`` of the portfolio), ``target_sev``,
    ``largest_claim_share`` and ``seconds``.
    """
    start = time.perf_counter()
    task = make_task(
        level,
        n_policies=n_policies,
        dgp_seed=dgp_seed,
        seed=seed,
        overrides=SEVERITY_SETTINGS[setting] or None,
    )
    data = task.data
    claims = data.claims
    assert claims is not None
    counts = data.claim_count.astype(np.float64)
    amount = claims["amount"].to_numpy()
    owner = pd.Index(data.policy_id).get_indexer(claims["policy_id"].to_numpy())
    totals = np.bincount(owner, weights=amount, minlength=len(data))
    n_claims = float(counts.sum())
    observed = float(totals.sum() / n_claims)
    truth = task.truth(data)
    weight = data.exposure * truth["lambda_true"].to_numpy()
    row = {
        "observed_frequency": float(n_claims / np.sum(data.exposure)),
        "target_freq": float(task.knobs["target_freq"]),
        "n_claims": n_claims,
        "observed_severity": observed,
        "severity_se": float(np.sqrt(np.sum((totals - observed * counts) ** 2)) / n_claims),
        "expected_severity": float(np.sum(weight * truth["mu_true"].to_numpy()) / weight.sum()),
        "target_sev": float(task.knobs["target_sev"]),
        "largest_claim_share": float(amount.max() / totals.sum()),
    }
    del task, data, claims, truth
    gc.collect()
    row["seconds"] = time.perf_counter() - start
    return row


@pytest.mark.parametrize("level", ACCEPTANCE_LEVELS)
def test_observed_frequency_is_within_two_percent_of_target(level: int) -> None:
    portfolio = _portfolio(
        level, FREQUENCY_N_POLICIES, FREQUENCY_DGP_SEED, FREQUENCY_SEED, "defaults"
    )
    observed, target = portfolio["observed_frequency"], portfolio["target_freq"]
    preset = LEVELS[level].knobs
    assert preset is not None
    assert target == preset.target_freq
    assert abs(observed / target - 1.0) <= FREQUENCY_TOLERANCE, (
        f"level {level}: sum(N) / sum(e) = {observed:.5f}, target_freq {target}"
    )


@pytest.mark.parametrize("setting", list(SEVERITY_SETTINGS))
@pytest.mark.parametrize("level", ACCEPTANCE_LEVELS)
def test_observed_severity_is_within_five_percent_of_target(level: int, setting: str) -> None:
    # Spec §10.10, "Mean severity".
    portfolio = _portfolio(level, SEVERITY_N_POLICIES, SEVERITY_DGP_SEED, SEVERITY_SEED, setting)
    observed, target = portfolio["observed_severity"], portfolio["target_sev"]
    preset = LEVELS[level].knobs
    assert preset is not None
    assert target == preset.target_sev
    ratio = observed / target
    assert abs(ratio - 1.0) <= SEVERITY_TOLERANCE, (
        f"level {level}, {setting}: sum(amount) / sum(N) = {observed:.2f} = {ratio:.4f} x "
        f"target_sev {target} (standard error {portfolio['severity_se'] / target:.4f} x "
        f"target_sev; expected {portfolio['expected_severity'] / target:.4f} x target_sev; "
        f"{portfolio['n_claims']:,.0f} claims, largest claim "
        f"{portfolio['largest_claim_share']:.2%} of the total)"
    )


# --- frequency unchanged by the severity knobs -----------------------------------------


@pytest.mark.parametrize("level", ACCEPTANCE_LEVELS)
def test_severity_knobs_leave_the_frequency_unchanged(level: int) -> None:
    # Spec §10.10, "Frequency unchanged": the policies table, lambda and the split, for each
    # severity knob, on the first acceptance world. The golden snapshots of v0.1 are the
    # other half of the criterion (tests/golden/test_golden_worlds.py).
    dgp_seed = ACCEPTANCE_WORLDS[0]

    def task_with(overrides: dict[str, object] | None) -> Task:
        return make_task(
            level, n_policies=N_POLICIES, dgp_seed=dgp_seed, seed=dgp_seed, overrides=overrides
        )

    base = task_with(None)
    policies = base.data.to_frame()
    lambda_true = base.truth(base.data)["lambda_true"].to_numpy()
    parts = [part.to_frame() for part in base.split(SPLIT_KIND, test_size=TEST_SIZE)]
    claims = base.data.claims
    assert claims is not None
    del base
    changed: list[str] = []
    for case, overrides in INVARIANCE_CHANGES.items():
        other = task_with(overrides)
        if not other.data.to_frame().equals(policies):
            changed.append(f"{case}: policies table")
        if not np.array_equal(other.truth(other.data)["lambda_true"].to_numpy(), lambda_true):
            changed.append(f"{case}: lambda_true")
        other_parts = other.split(SPLIT_KIND, test_size=TEST_SIZE)
        if not all(a.to_frame().equals(b) for a, b in zip(other_parts, parts, strict=True)):
            changed.append(f"{case}: split")
        other_claims = other.data.claims
        assert other_claims is not None
        keys = ["policy_id", "claim_id"]
        if not other_claims[keys].equals(claims[keys]):
            changed.append(f"{case}: claim numbers")
        # The change must reach the amounts, or the comparison above proves nothing.
        same_amounts = other_claims["amount"].equals(claims["amount"])
        assert same_amounts == (case in UNUSED_ALONE), (
            f"level {level}, {case}: the claim amounts are "
            + ("unchanged" if same_amounts else "changed")
        )
        del other, other_parts, other_claims
    gc.collect()
    assert not changed, f"level {level}: a severity knob changed the frequency data: {changed}"
