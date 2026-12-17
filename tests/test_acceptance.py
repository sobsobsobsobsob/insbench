"""Acceptance protocols of v0.1, v0.2 and v0.3 (docs/spec.md §9, §10.10, §12.12), run as written.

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

Since 2026-12-17 (D-179, the owner's decision on D-071, taken after world 1015
failed at 200,000 policies) the severity-coefficient criterion runs on
1,000,000 policies (`SEVERITY_RECOVERY_N_POLICIES`, its own table
`_severity_recovery_table`), in the worlds 1000-1019 and in the fresh worlds
5000-5019 (`FRESH_SEVERITY_WORLDS`); every other level-0 criterion keeps the
200,000-policy table, which still reports the 200,000-policy severity Wald
p-value (``sev wald_p``) as a number, not a criterion.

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
tasks of 200,000 policies). The module took about 75 s in v0.2; peak memory is
about 1.2 GB, set by the checks on 1,000,000 policies. Since D-179 the
severity-coefficient criterion builds one task of 1,000,000 policies per world
in 40 worlds, about 1.2 s and 1.0 GB each (measured on the tuning worlds 0 and
1), about 50 s more in all *(prov.)*. `_world_row` and `_portfolio`
collect garbage after each world, because the fitted statsmodels objects hold
reference cycles and the memory of several worlds would otherwise add up.

v0.3 adds the criteria of spec §12.12 (D-107) except the drift criterion, which
lives in ``tests/test_acceptance_drift.py`` (marked ``drift``, about 45 min).
They are checked on the fresh worlds ``dgp_seed`` 2000-2019 (D-090,
`ACCEPTANCE_WORLDS_V03`), with ``seed = dgp_seed``; the v0.1 and v0.2 criteria
above stay on 1000-1019. The v0.3 tests are also marked ``v03_acceptance`` and
run only with ``--runslow --runv03`` (`V03_ACCEPTANCE`): the settings they
depend on must be fixed and recorded before any acceptance run. Level 3
(`_level_3_row`, `_level_3_table`): each world is generated once and split at
random; the flat `PoissonGLM` (its D-045 warnings about levels without
training claims are expected and recorded, as ``filterwarnings = error`` is
in force), ``PoissonGLMM()`` and `PoissonGLM` without the hc columns are
fitted, `Null` and `Oracle` scored. L3.1 and L3.2
need the GLMM ahead in at least 18 of the 20 worlds, L3.3 an hc share of at
least 0.08 in every world (from the card, no sample noise); the frequency of
1,000,000 policies at level 3 must be within ±2 % of ``target_freq``. A
failure prints the per-world table: both shares, the Scores, both gaps and the
warnings. Unchanged data (`UNCHANGED_DATA`): the eight override sets of the
§12.12 table at levels 0-2 on 200,000 policies (``dgp_seed`` = ``seed`` =
2000) leave the listed outputs bit-identical and change the listed ones.

Cost of the v0.3 part, measured on a laptop on tuning worlds (``seed =
dgp_seed``; level 3 on ``dgp_seed`` 0-2, the frequency and unchanged-data checks
on ``dgp_seed`` 5; never on the acceptance worlds): about 5 s per
level-3 world on an idle machine (generation, card, three fits; the GLMM is the
largest part) and up to 30 s under load, so 2-10 min for 20 worlds; 1.7 s for
the frequency check at level 3; 3-9 s per level for the unchanged-data checks
(nine tasks of 200,000 policies). Peak memory is about 2 GB per level-3 world
(memory footprint 1.9-2.0 GB on ``dgp_seed`` 0 and 1) and 0.8 GB for the
frequency check.
"""

import dataclasses
import functools
import gc
import math
import re
import time
import warnings
from typing import Any, Final

import numpy as np
import pandas as pd
import pytest

import insbench.baselines
from insbench import make_task
from insbench.config import LEVELS
from insbench.portfolio import FEATURES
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
"""§10.10 Severity coefficients (D-071, D-179): Wald p-value of the severity recovery in each world.

``coefficient_recovery(task, target="severity")``: a `GammaGLM` fitted on the
training part of ``split("random", 0.2)`` of `SEVERITY_RECOVERY_N_POLICIES`
policies against ``task.card().severity_linear_coefficients``, with the
robust covariance clustered by policy (spec §10.8). The criterion of v0.1
(D-018, D-047); the threshold is unchanged by D-179.

Why the size is 1,000,000 policies (measured size of D-071, tuning worlds
only). The p-value of a correct generator is uniform only in the limit. On
200,000 policies (about 9,000 training claims) the clustered covariance is
noisy (the amounts are exponential at the defaults, with kurtosis 9), so W is
stochastically larger than chi-squared with 39 df and the test rejects more
often than 0.001. Measured on the tuning worlds ``dgp_seed`` 0-199
(``seed = dgp_seed``): p < 0.001 in 2 of 200 worlds; in 30,000 draws of the
claim amounts given the training policies and their claim counts in these
worlds, mean W 41.1 (sd 9.6, against 39 and 8.8) and p < 0.001 in 0.33 %
(95 % interval 0.26-0.41 %, worlds as clusters). So each correct world fails
with probability about 0.003, and at least one of 20 worlds with probability
about 6.5 % (5.1-7.8 %), not 2 %. On 1,000,000 policies (about 45,000
training claims) the same test has its nominal size on the same tuning
worlds: p < 0.001 in 0 of 200 worlds (KS p 0.96) and in 0.10 % of 3,000
redraws of the amounts (D-071).
"""
SEVERITY_RECOVERY_N_POLICIES: Final = 1_000_000
"""§10.10 Severity coefficients (D-179): policies of each world of the severity recovery.

Changed on 2026-12-17 from `N_POLICIES` (200,000) by the owner's decision on
D-071 (D-179, owner-approved), after the failure of acceptance world 1015 at
200,000 policies (p = 1.06e-4). The change is argued from the tuning worlds
alone (the measured size of D-071, see `LEVEL_0_MIN_SEVERITY_WALD_P`), not from
world 1015. Because the 1,000,000-policy portfolio of world 1015 contains its
200,000 policies, it is not an independent draw: its result at this size is
accepted whatever it is, and the fresh worlds `FRESH_SEVERITY_WORLDS` are the
independent check. The threshold, this size and both world lists do not
change again (D-179, invariant 9); a failure at this size is reported as a
failed criterion and investigated in the generator or the estimator. The other
level-0 criteria keep `N_POLICIES`.
"""
FRESH_SEVERITY_WORLDS: Final = tuple(range(5000, 5020))
"""§10.10 Severity coefficients (D-179): the 20 fresh pre-registered level-0 worlds.

Registered in the decision entry D-179 of 2026-12-17, committed together with
this test before any world of ``dgp_seed`` 5000-5019 was generated and before
world 1015 was run at `SEVERITY_RECOVERY_N_POLICIES`; ``seed = dgp_seed``.
They are used by this criterion only, never for tuning or probes.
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


@functools.cache
def _severity_recovery_row(dgp_seed: int) -> dict[str, float]:
    """Run the §10.10 severity-recovery protocol in one level-0 world (D-179).

    ``make_task(0, n_policies=SEVERITY_RECOVERY_N_POLICIES, dgp_seed=dgp_seed,
    seed=dgp_seed)``, the training part of ``split("random", 0.2)``, a
    `GammaGLM` fitted on it and ``coefficient_recovery(task, gamma,
    target="severity")``. Returns the training policies and claims, the
    robust joint Wald statistic ``wald``, its ``df``, ``wald_p`` and
    ``seconds`` (wall time, for the report only).
    """
    pytest.importorskip("statsmodels")
    start = time.perf_counter()
    task = make_task(0, n_policies=SEVERITY_RECOVERY_N_POLICIES, dgp_seed=dgp_seed, seed=dgp_seed)
    train, _ = task.split(SPLIT_KIND, test_size=TEST_SIZE)
    gamma = insbench.baselines.GammaGLM().fit(train)
    recovery = insbench.baselines.coefficient_recovery(task, gamma, target="severity")
    assert train.claim_count is not None  # B5: a training part always has counts
    row = {
        "policies": float(len(train)),
        "claims": float(np.sum(train.claim_count)),
        "wald": float(recovery.wald),
        "df": float(recovery.df),
        "wald_p": float(recovery.p_value),
        "seconds": time.perf_counter() - start,
    }
    del task, train, gamma, recovery
    gc.collect()
    return row


@functools.cache
def _severity_recovery_table(worlds: tuple[int, ...]) -> pd.DataFrame:
    """Return the severity-recovery rows of `worlds` at level 0, one per ``dgp_seed``."""
    return pd.DataFrame(
        [_severity_recovery_row(dgp_seed) for dgp_seed in worlds],
        index=pd.Index(worlds, name="dgp_seed"),
    )


def _severity_recovery_failure(table: pd.DataFrame) -> str:
    """Name the worlds of `table` with ``wald_p`` below the threshold, with the table."""
    failing = _failing(table, "wald_p", LEVEL_0_MIN_SEVERITY_WALD_P)
    p_values = ", ".join(f"{world}: p = {table.at[world, 'wald_p']:.3g}" for world in failing)
    return (
        f"severity Wald p < {LEVEL_0_MIN_SEVERITY_WALD_P} in {len(failing)} of {len(table)} "
        f"worlds ({p_values}); level 0, {SEVERITY_RECOVERY_N_POLICIES:,} policies, "
        f"seed = dgp_seed, training part of split {SPLIT_KIND!r} {TEST_SIZE} (D-179)\n"
        + str(table.to_string(float_format=lambda value: f"{value:.6g}"))
    )


def test_level_0_severity_wald_p_value_at_least_0001_in_every_world() -> None:
    # Spec §10.10, "Severity coefficients", on 1,000,000 policies in the acceptance worlds
    # 1000-1019 (D-179, decided on 2026-12-17 after world 1015 failed at 200,000 policies with
    # p = 1.06e-4; the result of world 1015 at this size is accepted whatever it is).
    table = _severity_recovery_table(ACCEPTANCE_WORLDS)
    failing = _failing(table, "wald_p", LEVEL_0_MIN_SEVERITY_WALD_P)
    assert not failing, _severity_recovery_failure(table)


def test_level_0_severity_wald_p_value_at_least_0001_in_every_fresh_world() -> None:
    # Spec §10.10, "Severity coefficients", on 1,000,000 policies in the fresh worlds
    # 5000-5019 pre-registered by D-179: the independent check of the size change.
    table = _severity_recovery_table(FRESH_SEVERITY_WORLDS)
    failing = _failing(table, "wald_p", LEVEL_0_MIN_SEVERITY_WALD_P)
    assert not failing, _severity_recovery_failure(table)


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


# --- protocol and thresholds of v0.3 (docs/spec.md §12.12) -----------------------------

ACCEPTANCE_WORLDS_V03: Final = tuple(range(2000, 2020))
"""§12.12 Worlds (D-090): the 20 fresh, pre-registered worlds of the v0.3 criteria.

Never used for tuning or probes: the presets and drift settings are tuned on
``dgp_seed`` 0-99 with ``seed`` 0, and design toys looked at 1000-1019. Every
world draws its portfolio with ``seed = dgp_seed``, as in §9.
"""
V03_ACCEPTANCE: Final = pytest.mark.v03_acceptance
"""Mark of every test on `ACCEPTANCE_WORLDS_V03`: skipped unless ``--runv03`` is given.

§12.12 fixes the level-3 preset (§12.7, D-098) and the drift settings (D-107)
"before any acceptance run". Until they are recorded in docs/decisions.md, a
routine ``pytest --runslow`` (AGENTS.md) must not score the pre-registered
worlds, so these tests need ``--runslow --runv03``; the v0.1 and v0.2 criteria
run with ``--runslow`` alone, as before.
"""
LEVEL_3: Final = 3
"""The level of the level-3 criteria (``geography``, spec §12.7)."""
HC_COLUMNS: Final = ("vehicle_model", "postcode")
"""The high-cardinality columns of ``X`` at level 3, dropped for ``PoissonGLM-nohc``."""
D045_WARNING: Final = re.compile(r"have no claims|may not exist")
"""The two D-045 warnings of a Poisson fit: columns without training claims, and an
estimate that may not exist (the separation test of D-045).

At level 3 most postcodes have about 4.5 expected training claims (spec §12.7),
so in every world some have none: the flat `PoissonGLM` drops their indicators
and warns (spec §12.10, step 2 of the sparse engine). These are the warnings
that §12.12 expects and records; any other warning of any fit (for example a
fit that does not converge) is unexpected, and
`test_level_3_fits_warn_only_about_levels_without_claims` fails on it, as it
would under ``filterwarnings = error``.
"""

L3_MIN_WORLDS: Final = 18
"""§12.12 L3.1 and L3.2: the GLMM must beat the GLM in at least 18 of the 20 worlds.

The owner's wording (D-085). Expected margins (spec §12.12, feasibility): for
L3.1 the flat one-hot GLM costs about 0.7 of the Score more than the GLMM on the
hc parts, against a between-draw Score sd of about 0.01, so it holds in every
world by a wide margin. For L3.2 the gain of shrinkage over ignoring the hc
columns is about 0.035-0.05; on the tuning worlds ``dgp_seed`` 0-19 (``seed``
0, the level-3 preset, the tuning rule of §12.7 step 2) the gap was positive in
all 20 worlds, median 0.080 and smallest 0.052, so two failures of 20 leave
room for worlds with a weak hc signal, not for a broken model.
"""
L3_MIN_HC_SHARE: Final = 0.08
"""§12.12 L3.3: ``shares["vehicle_model"] + shares["postcode"]`` in every world.

Exact shares of Var_R(log lambda) from the card (spec §12.6), with no sample
noise. The expected sum is about 0.18 (spec §12.7); the tuning rule required a
smallest value of 0.12 on ``dgp_seed`` 0-99, and the preset reached 0.164
there (medians 0.0905 and 0.0875).
"""
LEVEL_3_FREQUENCY_DGP_SEED: Final = 2000
"""§12.12 Frequency: world of the frequency check at level 3."""
LEVEL_3_FREQUENCY_SEED: Final = 2000
"""§12.12 Frequency: sample seed of the frequency check at level 3 (``seed = dgp_seed``).

The policies (1,000,000, `FREQUENCY_N_POLICIES`) and the tolerance (±2 %,
`FREQUENCY_TOLERANCE`) are those of §9: β₀ is exact on the reference sample at
level 3 too, and the hc effects add no sample noise to sum(N) / sum(e) beyond
the Poisson, Θ and policy noise of the argument there (spec §12.12,
feasibility).
"""
LEVEL_3_COLUMNS: Final = (
    "vehicle_model share",
    "postcode share",
    "hc share",
    "Null",
    "Oracle",
    "PoissonGLM",
    "PoissonGLMM",
    "PoissonGLM-nohc",
    "L3.1 gap",
    "L3.2 gap",
    "expected warnings",
    "unexpected warnings",
)
"""Columns of the level-3 table (plus ``seconds``), in the order they are printed."""


# --- level 3 ---------------------------------------------------------------------------


def _fit_recording(
    model: Any, train: Dataset, name: str, expected: bool, log: list[tuple[str, bool, str]]
) -> Any:
    """Fit `model` on `train`, recording its warnings in `log` instead of raising them.

    Each warning is logged as ``(name, is_expected, message)``; it is expected
    if `expected` is true (the model may meet levels without claims) and it is
    a D-045 ``RuntimeWarning`` (`D045_WARNING`).
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(train)
    for record in caught:
        message = str(record.message)
        is_expected = (
            expected
            and issubclass(record.category, RuntimeWarning)
            and D045_WARNING.search(message) is not None
        )
        log.append((name, is_expected, f"{record.category.__name__}: {message}"))
    return model


@functools.cache
def _level_3_row(dgp_seed: int) -> dict[str, Any]:
    """Run the §12.12 level-3 protocol in one world and return its row of the table.

    The world is generated once, split at random (0.2), and the flat
    `PoissonGLM`, ``PoissonGLMM()`` and `PoissonGLM` without the hc columns
    (``PoissonGLM-nohc``) are fitted on the training part with their
    defaults; `Null` and `Oracle` are scored too. The shares are those of the
    card (``world["reference"]["shares"]``). The gaps are Score(PoissonGLMM)
    minus Score(PoissonGLM) (L3.1) and minus Score(PoissonGLM-nohc) (L3.2).
    ``warnings`` lists the recorded warnings as ``(model, expected, text)``.
    """
    pytest.importorskip("statsmodels")
    start = time.perf_counter()
    task = make_task(LEVEL_3, n_policies=N_POLICIES, dgp_seed=dgp_seed, seed=dgp_seed)
    shares = task.card().world["reference"]["shares"]
    train, test = task.split(SPLIT_KIND, test_size=TEST_SIZE)
    log: list[tuple[str, bool, str]] = []
    row: dict[str, Any] = {
        "vehicle_model share": float(shares["vehicle_model"]),
        "postcode share": float(shares["postcode"]),
    }
    row["hc share"] = row["vehicle_model share"] + row["postcode share"]
    baselines = insbench.baselines
    models = {
        "Null": (baselines.Null(), train, test, False),
        "Oracle": (baselines.Oracle(task), train, test, False),
        "PoissonGLM": (baselines.PoissonGLM(), train, test, True),
        "PoissonGLMM": (baselines.PoissonGLMM(), train, test, False),
        "PoissonGLM-nohc": (
            baselines.PoissonGLM(),
            dataclasses.replace(train, X=train.X.drop(columns=list(HC_COLUMNS))),
            dataclasses.replace(test, X=test.X.drop(columns=list(HC_COLUMNS))),
            False,
        ),
    }
    for name, (model, fit_on, score_on, expected) in models.items():
        _fit_recording(model, fit_on, name, expected, log)
        row[name] = task.evaluate(model.predict(score_on), on=score_on).score
    row["L3.1 gap"] = row["PoissonGLMM"] - row["PoissonGLM"]
    row["L3.2 gap"] = row["PoissonGLMM"] - row["PoissonGLM-nohc"]
    row["expected warnings"] = sum(1 for _, is_expected, _ in log if is_expected)
    row["unexpected warnings"] = len(log) - row["expected warnings"]
    row["warnings"] = tuple(log)
    row["seconds"] = time.perf_counter() - start
    del task, train, test, models
    gc.collect()
    return row


@functools.cache
def _level_3_table() -> pd.DataFrame:
    """Return the level-3 table: one row per world of `ACCEPTANCE_WORLDS_V03`."""
    return pd.DataFrame(
        [_level_3_row(dgp_seed) for dgp_seed in ACCEPTANCE_WORLDS_V03],
        index=pd.Index(ACCEPTANCE_WORLDS_V03, name="dgp_seed"),
    )


def _level_3_report() -> str:
    """Format the level-3 table with medians, and every recorded warning, for a failure."""
    table = _level_3_table()
    numbers = table[[*LEVEL_3_COLUMNS, "seconds"]]
    medians = numbers.median()
    lines = [
        f"level {LEVEL_3} ({LEVELS[LEVEL_3].name}): {N_POLICIES:,} policies, seed = dgp_seed, "
        f"split {SPLIT_KIND!r} {TEST_SIZE}; shares from the card, Scores on the test part; "
        "L3.1 gap = PoissonGLMM - PoissonGLM, L3.2 gap = PoissonGLMM - PoissonGLM-nohc",
        numbers.to_string(float_format=lambda value: f"{value:.6g}"),
        "median  " + "  ".join(f"{name} {medians[name]:.6g}" for name in numbers.columns),
        "warnings (expected: D-045 warnings of the flat PoissonGLM):",
    ]
    for dgp_seed, log in table["warnings"].items():
        for name, is_expected, text in log:
            kind = "expected" if is_expected else "UNEXPECTED"
            lines.append(f"  {dgp_seed} {name} ({kind}): {text}")
    return "\n" + "\n".join(lines)


def _not_positive(table: pd.DataFrame, column: str) -> list[int]:
    """Return the worlds whose gap `column` is not positive (or undefined)."""
    return table.index[~(table[column] > 0.0)].tolist()


@V03_ACCEPTANCE
def test_level_3_glmm_beats_the_flat_glm_in_18_of_20_worlds() -> None:
    # Spec §12.12, L3.1.
    table = _level_3_table()
    failing = _not_positive(table, "L3.1 gap")
    assert len(table) - len(failing) >= L3_MIN_WORLDS, (
        f"L3.1: PoissonGLMM Score <= flat PoissonGLM Score in {failing}" + _level_3_report()
    )


@V03_ACCEPTANCE
def test_level_3_glmm_beats_the_glm_without_hc_columns_in_18_of_20_worlds() -> None:
    # Spec §12.12, L3.2.
    table = _level_3_table()
    failing = _not_positive(table, "L3.2 gap")
    assert len(table) - len(failing) >= L3_MIN_WORLDS, (
        f"L3.2: PoissonGLMM Score <= PoissonGLM-nohc Score in {failing}" + _level_3_report()
    )


@V03_ACCEPTANCE
def test_level_3_hc_shares_are_at_least_008_in_every_world() -> None:
    # Spec §12.12, L3.3.
    table = _level_3_table()
    failing = _failing(table, "hc share", L3_MIN_HC_SHARE)
    assert not failing, (
        f"L3.3: vehicle_model + postcode share < {L3_MIN_HC_SHARE} in {failing}" + _level_3_report()
    )


@V03_ACCEPTANCE
def test_level_3_oracle_scores_one_and_null_slightly_below_zero() -> None:
    # The sanity bounds of the §9 table at level 3. The argument of NULL_SCORE_FLOOR holds
    # unchanged: Null predicts the training frequency, whose error does not depend on the hc
    # effects, and the level-3 preset keeps s = 0.6 >= 0.3.
    preset = LEVELS[LEVEL_3].knobs
    assert preset is not None
    assert preset.signal_strength >= NULL_FLOOR_MIN_SIGNAL, "the Null floor assumes s >= 0.3"
    table = _level_3_table()
    assert (table["Oracle"] == 1.0).all(), "the Oracle must score exactly 1" + _level_3_report()
    null = table["Null"]
    assert ((null >= NULL_SCORE_FLOOR) & (null < 0.0)).all(), (
        f"Null Score outside [{NULL_SCORE_FLOOR}, 0)" + _level_3_report()
    )


@V03_ACCEPTANCE
def test_level_3_fits_warn_only_about_levels_without_claims() -> None:
    # Spec §12.12, Implementation: the D-045 warnings of the flat GLM are expected and
    # recorded; every other warning would fail under filterwarnings = error.
    table = _level_3_table()
    failing = table.index[table["unexpected warnings"] > 0].tolist()
    assert not failing, f"unexpected warnings in {failing}" + _level_3_report()


@V03_ACCEPTANCE
def test_level_3_observed_frequency_is_within_two_percent_of_target() -> None:
    # Spec §12.12, Frequency: as §9, on 1,000,000 policies of world 2000 at level 3.
    portfolio = _portfolio(
        LEVEL_3,
        FREQUENCY_N_POLICIES,
        LEVEL_3_FREQUENCY_DGP_SEED,
        LEVEL_3_FREQUENCY_SEED,
        "defaults",
    )
    observed, target = portfolio["observed_frequency"], portfolio["target_freq"]
    preset = LEVELS[LEVEL_3].knobs
    assert preset is not None
    assert target == preset.target_freq
    assert abs(observed / target - 1.0) <= FREQUENCY_TOLERANCE, (
        f"level {LEVEL_3}: sum(N) / sum(e) = {observed:.5f}, target_freq {target}"
    )


# --- unchanged data at levels 0-2 (docs/spec.md §12.12) --------------------------------

UNCHANGED_DGP_SEED: Final = 2000
"""§12.12 Unchanged data: world of the check (``dgp_seed`` = ``seed`` = 2000, 200,000 policies)."""
UNCHANGED_OUTPUTS: Final = (
    "X",
    "exposure",
    "start_date",
    "lambda_true",
    "mu_true",
    "counts",
    "claim_ids",
    "claim_dates",
    "amounts",
    "split",
)
"""The outputs compared by the unchanged-data check.

``X`` is ``X`` without the hc columns (so "every other column of X");
``claim_ids`` are the ``policy_id`` and ``claim_id`` of the claims, ``split``
the policy ids of the two parts of ``split("random", 0.2)``. A name that is a
column of ``X`` (``region``, ``driver_age``, ...) compares that column.
"""
_EVERYTHING: Final = UNCHANGED_OUTPUTS
_BASE_LAYOUT: Final = ("X", "exposure", "start_date", "split")
UNCHANGED_DATA: Final[
    dict[str, tuple[dict[str, object], tuple[str, ...], tuple[str, ...], tuple[str, ...]]]
] = {
    "n_vehicle_models 400": ({"n_vehicle_models": 400}, ("vehicle_model",), _EVERYTHING, ()),
    "n_postcodes 2000": ({"n_postcodes": 2000}, ("postcode",), _EVERYTHING, ()),
    "spatial_range 0.3": ({"spatial_range": 0.3}, (), _EVERYTHING, ()),
    "n_vehicle_models 400, vehicle_model_weight 0.15": (
        {"n_vehicle_models": 400, "vehicle_model_weight": 0.15},
        ("vehicle_model",),
        _BASE_LAYOUT,
        ("lambda_true", "mu_true", "counts"),
    ),
    "n_postcodes 2000, postcode_weight 0.15": (
        {"n_postcodes": 2000, "postcode_weight": 0.15},
        ("postcode",),
        _BASE_LAYOUT,
        ("lambda_true", "mu_true", "counts"),
    ),
    "covariate_drift 1": (
        {"covariate_drift": 1.0},
        (),
        ("exposure", "start_date", "region", "split"),
        ("driver_age", "vehicle_age", "fuel", "density"),
    ),
    "concept_drift 1": (
        {"concept_drift": 1.0},
        (),
        ("X", "exposure", "start_date", "mu_true", "split"),
        ("lambda_true", "counts", "claim_dates"),
    ),
    "inflation 0.1": (
        {"inflation": 0.1},
        (),
        (
            "X",
            "exposure",
            "start_date",
            "lambda_true",
            "counts",
            "claim_ids",
            "claim_dates",
            "split",
        ),
        ("amounts", "mu_true"),
    ),
}
"""§12.12 Unchanged data: the eight override sets of the table, applied to the level preset.

Each entry is ``(overrides, columns X gains, bit-identical outputs, changed
outputs)``; the names are those of `UNCHANGED_OUTPUTS` or columns of ``X``.
The added columns are asserted too ("X gains ..."), before the noise features,
and with ``spatial_range`` alone (``n_postcodes`` is 0) the card differs only in
its knobs. The changes are asserted so that the check is not vacuous.
"""


def _outputs(task: Task) -> dict[str, Any]:
    """Return the outputs of `task` that the unchanged-data check compares."""
    data = task.data
    claims = data.claims
    assert claims is not None
    truth = task.truth(data)
    train, test = task.split(SPLIT_KIND, test_size=TEST_SIZE)
    return {
        "columns": list(data.X.columns),
        "X": data.X.drop(columns=[name for name in HC_COLUMNS if name in data.X.columns]),
        "exposure": data.exposure,
        "start_date": data.start_date,
        "lambda_true": truth["lambda_true"].to_numpy(),
        "mu_true": truth["mu_true"].to_numpy(),
        "counts": data.claim_count,
        "claim_ids": claims[["policy_id", "claim_id"]],
        "claim_dates": claims["claim_date"],
        "amounts": claims["amount"],
        "split": (train.policy_id, test.policy_id),
    }


def _same(outputs: dict[str, Any], base: dict[str, Any], name: str) -> bool:
    """Return whether the output `name` is bit-identical in `outputs` and `base`."""
    if name not in UNCHANGED_OUTPUTS:  # a column of X
        return bool(outputs["X"][name].equals(base["X"][name]))
    a, b = outputs[name], base[name]
    if isinstance(a, pd.DataFrame | pd.Series):
        return bool(a.equals(b))
    if isinstance(a, tuple):
        return all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    return bool(np.array_equal(a, b))


def _unchanged_task(level: int, overrides: dict[str, object] | None) -> Task:
    """Return the task of the unchanged-data check at `level` with `overrides`."""
    return make_task(
        level,
        n_policies=N_POLICIES,
        dgp_seed=UNCHANGED_DGP_SEED,
        seed=UNCHANGED_DGP_SEED,
        overrides=overrides,
    )


@functools.cache
def _unchanged_base(level: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the outputs and the card (as a dict) of the task at the preset of `level`."""
    task = _unchanged_task(level, None)
    outputs, card = _outputs(task), task.card().to_dict()
    del task
    gc.collect()
    return outputs, card


@V03_ACCEPTANCE
@pytest.mark.parametrize("case", list(UNCHANGED_DATA))
@pytest.mark.parametrize("level", ACCEPTANCE_LEVELS)
def test_unchanged_data_at_levels_0_to_2(level: int, case: str) -> None:
    # Spec §12.12, "Unchanged data": the override set leaves the listed outputs bit-identical
    # to the task at the preset and changes the others it lists.
    overrides, added, same, changed = UNCHANGED_DATA[case]
    base, base_card = _unchanged_base(level)
    task = _unchanged_task(level, overrides)
    outputs = _outputs(task)
    problems = [f"{name} changed" for name in same if not _same(outputs, base, name)]
    problems += [f"{name} unchanged" for name in changed if _same(outputs, base, name)]
    # X gains exactly the hc column(s), after the base features and before the noise features.
    columns = base["columns"]
    assert columns[: len(FEATURES)] == list(FEATURES)
    expected_columns = [*FEATURES, *added, *columns[len(FEATURES) :]]
    if outputs["columns"] != expected_columns:
        problems.append(f"columns of X {outputs['columns']} instead of {expected_columns}")
    if not added and not changed:
        # spatial_range alone: the card differs only in its knobs. The world block stores
        # every resolved knob (as in v0.2), so the knobs are card["knobs"] and
        # card["world"]["knobs"]; nothing else in the world block may change.
        card = task.card().to_dict()
        differs = {key for key in card if card[key] != base_card[key]}
        world, base_world = dict(card["world"]), dict(base_card["world"])
        world.pop("knobs")
        base_world.pop("knobs")
        knobs = {key for key in card["knobs"] if card["knobs"][key] != base_card["knobs"][key]}
        if not differs <= {"knobs", "world"} or world != base_world:
            problems.append(f"the card differs in {sorted(differs)}, not only in the knobs")
        if knobs != set(overrides):
            problems.append(f"the knobs of the card differ in {sorted(knobs)}")
    del task, outputs
    gc.collect()
    assert not problems, (
        f"level {level}, {case} (dgp_seed = seed = {UNCHANGED_DGP_SEED}, "
        f"{N_POLICIES:,} policies): {problems}"
    )
