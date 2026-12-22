"""Tasks with covariate drift, concept drift and inflation (spec §12.8, §12.9, §12.12).

`make_task` draws the start days first, transports the features by the start
day (``covariate_drift``), evaluates the truth of each policy's period
(``concept_drift``: the period average of the rate; ``inflation``: the
claim-weighted price index), draws the claim times with a density that follows
the rate and multiplies the amounts by the price index at their claim times.

The statistical tests use one task of 200,000 policies at level 2 with every
drift knob on (``dgp_seed`` 3, ``seed`` 3, a tuning world) and compare sums with
their expectations within 4 standard errors; each comment states the standard
error. All tests are deterministic; no acceptance world is used.
"""

import json
import math
import pickle
from typing import Any

import numpy as np
import pandas as pd
import pytest

import insbench.task as task_module
from insbench import Card, Dataset, Task, make_task
from insbench.baselines import Null, Oracle
from insbench.portfolio import FEATURES
from insbench.rng import sample_stream
from insbench.timeline import (
    HORIZON,
    LEVEL_TREND,
    YEAR_DAYS,
    claim_day_offsets,
    claim_fractions,
    claim_times,
    days_at_risk,
    days_from_dates,
)
from insbench.world import World

DRIFT: dict[str, Any] = {"covariate_drift": 1.0, "concept_drift": 1.0, "inflation": 0.1}
"""Every drift knob on: the setting of the timeline golden files (spec §12.9)."""

N_SMALL = 3_000
N_LARGE = 200_000
SMALL_SEEDS = {"dgp_seed": 5, "seed": 5}
LARGE_SEEDS = {"dgp_seed": 3, "seed": 3}


def _claims(data: Dataset) -> pd.DataFrame:
    assert data.claims is not None
    return data.claims


def _start_days(data: Dataset) -> np.ndarray:
    assert data.start_date is not None
    return days_from_dates(data.start_date)


def _claim_policy(data: Dataset) -> np.ndarray:
    """Position of the policy of every claim (claims are in policy order)."""
    return np.repeat(np.arange(len(data)), data.claim_count)


def _claim_offsets(data: Dataset) -> np.ndarray:
    claims = _claims(data)
    return days_from_dates(claims["claim_date"]) - _start_days(data)[_claim_policy(data)]


def _world(task: Task) -> World:
    """The world of a task, rebuilt from its card (independent of the task's object)."""
    return World.from_dict(json.loads(task.card().to_json())["world"])


def _period(data: Dataset) -> tuple[np.ndarray, np.ndarray]:
    """tau_i = k_i / 365 and e_i = D_i / 365, as make_task computes them (spec §12.8)."""
    return _start_days(data) / YEAR_DAYS, days_at_risk(data.exposure) / YEAR_DAYS


@pytest.fixture(scope="module", params=[0, 1, 2])
def small(request) -> tuple[int, Task]:
    level = request.param
    return level, make_task(level, n_policies=N_SMALL, **SMALL_SEEDS)


@pytest.fixture(scope="module")
def drift_small(small) -> tuple[int, Task]:
    level, _ = small
    return level, make_task(level, n_policies=N_SMALL, overrides=DRIFT, **SMALL_SEEDS)


@pytest.fixture(scope="module")
def large() -> Task:
    return make_task(2, n_policies=N_LARGE, overrides=DRIFT, **LARGE_SEEDS)


# --- unchanged data (spec §12.12, rows 6-8) --------------------------------------------


def _summary(task: Task) -> dict[str, Any]:
    data = task.data
    truth = task.truth(data)
    claims = _claims(data)
    train, test = task.split()
    return {
        "X": data.X,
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


def _equal(a: Any, b: Any) -> bool:
    if isinstance(a, pd.DataFrame | pd.Series):
        return bool(a.equals(b))
    if isinstance(a, tuple):
        return all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    return bool(np.array_equal(a, b))


DRIFTED_FEATURES = ["driver_age", "vehicle_age", "fuel", "density"]

ROWS = [
    # (overrides, bit-identical, changed): spec §12.12 rows 6-8.
    (
        {"covariate_drift": 1.0},
        ["exposure", "start_date", "split"],
        [],
    ),
    (
        {"concept_drift": 1.0},
        ["X", "exposure", "start_date", "mu_true", "split"],
        ["lambda_true", "counts", "claim_dates"],
    ),
    (
        {"inflation": 0.1},
        [
            "X",
            "exposure",
            "start_date",
            "lambda_true",
            "counts",
            "claim_ids",
            "claim_dates",
            "split",
        ],
        ["amounts", "mu_true"],
    ),
]


@pytest.mark.parametrize(
    ("overrides", "same", "changed"), ROWS, ids=["covariate", "concept", "inflation"]
)
def test_unchanged_data_rows_6_to_8(small, overrides, same, changed):
    # Each override set leaves the listed outputs bit-identical to the task at the preset and
    # changes the listed ones, so the check is not vacuous.
    level, base = small
    task = make_task(level, n_policies=N_SMALL, overrides=overrides, **SMALL_SEEDS)
    want, got = _summary(base), _summary(task)
    for key in same:
        assert _equal(got[key], want[key]), key
    for key in changed:
        assert not _equal(got[key], want[key]), key
    if "covariate_drift" in overrides:
        x, x0 = got["X"], want["X"]
        assert list(x.columns) == list(x0.columns)
        assert x["region"].equals(x0["region"])
        for name in DRIFTED_FEATURES:
            assert not x[name].equals(x0[name]), name
    truth = task.truth(task.data)
    assert (truth["pp_true"] == truth["lambda_true"] * truth["mu_true"]).all()


def test_covariate_drift_alone_keeps_the_truth_function(small):
    # Spec §12.8: covariate drift moves the features, not the truth function; lambda_true
    # and mu_true are World.lambda_true(X) and World.mu_true(X) bit for bit.
    level, _ = small
    task = make_task(level, n_policies=N_SMALL, overrides={"covariate_drift": 1.0}, **SMALL_SEEDS)
    data, world = task.data, _world(task)
    truth = task.truth(data)
    assert np.array_equal(truth["lambda_true"].to_numpy(), world.lambda_true(data.X))
    assert np.array_equal(truth["mu_true"].to_numpy(), world.mu_true(data.X))


def test_default_knobs_run_no_drift_code(monkeypatch):
    # At xi = zeta = r = 0 the v0.2 path runs: no period truth, no price index.
    def fail(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("drift code ran at the default knobs")

    monkeypatch.setattr(World, "period_truth", fail)
    monkeypatch.setattr(task_module, "inflate_amounts", fail)
    for level in (0, 1, 2):
        make_task(level, n_policies=500, dgp_seed=2, seed=2)


def test_inflation_alone_skips_the_drift_world(monkeypatch):
    # At concept_drift 0 the claim times are drawn without slopes (uniform claim days).
    real = task_module.sample_claim_timing
    slopes = []

    def spy(*args: Any) -> Any:
        slopes.append(args[4])
        return real(*args)

    monkeypatch.setattr(task_module, "sample_claim_timing", spy)
    make_task(1, n_policies=500, dgp_seed=2, seed=2, overrides={"inflation": 0.2})
    make_task(1, n_policies=500, dgp_seed=2, seed=2, overrides={"concept_drift": 0.5})
    assert slopes[0] is None
    assert slopes[1] is not None
    assert slopes[1].shape == (500,)


# --- the period truth and the claims, exactly ------------------------------------------


def test_truth_is_the_period_truth_of_the_world(drift_small):
    # Spec §12.8: lambda_true = lambda_period(X, k/365, D/365), mu_true = mu_period(...),
    # pp_true their product, all bit for bit from a world rebuilt from the card.
    _, task = drift_small
    data, world = task.data, _world(task)
    tau, years = _period(data)
    truth = task.truth(data)
    lam, mu = world.lambda_period(data.X, tau, years), world.mu_period(data.X, tau, years)
    assert np.array_equal(truth["lambda_true"].to_numpy(), lam)
    assert np.array_equal(truth["mu_true"].to_numpy(), mu)
    assert np.array_equal(truth["pp_true"].to_numpy(), lam * mu)
    # The truth is not a function of X alone: the instantaneous rate at tau = 0 differs.
    assert not np.array_equal(lam, world.lambda_true(data.X))


def test_lambda_true_is_the_average_rate_over_the_period(drift_small):
    # An independent quadrature of exp(a + b tau) over [tau_i, tau_i + e_i): composite
    # Simpson with 64 intervals. Its relative error is at most (b e)^4 / (180 * 64^4) < 1e-12
    # for |b e| <= 1, so rtol 1e-10 leaves room only for rounding.
    _, task = drift_small
    data, world = task.data, _world(task)
    a, b = world.log_rate_coefficients(data.X)
    assert np.abs(b).max() < 1.0
    tau, years = _period(data)
    grid = np.linspace(0.0, 1.0, 65)
    weights = np.ones(65)
    weights[1:-1:2], weights[2:-1:2] = 4.0, 2.0
    weights /= weights.sum()
    times = tau[:, None] + years[:, None] * grid[None, :]
    average = (np.exp(a[:, None] + b[:, None] * times) * weights).sum(axis=1)
    truth = task.truth(data)["lambda_true"].to_numpy()
    np.testing.assert_allclose(truth, average, rtol=1e-10, atol=0.0)


def test_claim_days_and_amounts_follow_the_rate_and_the_price_index(drift_small, small):
    # Recompute the claims from the streams: one uniform per claim from 'claim_times' turned
    # into q by the inverse CDF of exp(b_i tau) on the period (z = b_i e_i), the day offsets,
    # the claim times, and the amounts of the same task without inflation times
    # exp(iota t_m). Everything must agree bit for bit.
    level, task = drift_small
    data, world = task.data, _world(task)
    _, b = world.log_rate_coefficients(data.X)
    _, years = _period(data)
    days = days_at_risk(data.exposure)
    policy = _claim_policy(data)
    v = sample_stream(SMALL_SEEDS["seed"], "claim_times").random(policy.size)
    q = claim_fractions(v, (b * years)[policy])
    offsets = claim_day_offsets(q, days[policy])
    assert np.array_equal(_claim_offsets(data), offsets)
    assert ((offsets >= 0) & (offsets <= days[policy] - 1)).all()
    plain = make_task(
        level, n_policies=N_SMALL, overrides={**DRIFT, "inflation": 0.0}, **SMALL_SEEDS
    )
    assert np.array_equal(plain.data.claim_count, data.claim_count)
    t = claim_times(_start_days(data)[policy], days[policy], q)
    expected = _claims(plain.data)["amount"].to_numpy() * np.exp(math.log1p(0.1) * t)
    assert np.array_equal(_claims(data)["amount"].to_numpy(), expected)


def test_oracle_scores_1_on_both_splits_under_drift(drift_small):
    # Spec §12.8 and §12.12 ("Check"): Excess is the expected excess deviance for every
    # family, drift and split, so the truth scores exactly 1 on each test part.
    _, task = drift_small
    evaluate = {
        "frequency": task.evaluate,
        "severity": task.evaluate_severity,
        "pure_premium": task.evaluate_pure_premium,
    }
    for kind in ("random", "out_of_time"):
        train, test = task.split(kind)
        for target, method in evaluate.items():
            report = method(Oracle(task, target=target).fit(train).predict(test), on=test)
            assert (report.excess, report.score) == (0.0, 1.0), (kind, target)


def test_a_drift_task_is_prefix_stable(drift_small):
    # Spec §12.8: transports, the period truth, the claim days and the price index are
    # per-policy or per-claim functions of each policy's own draws.
    level, task = drift_small
    m = 1_000
    small_task = make_task(level, n_policies=m, overrides=DRIFT, **SMALL_SEEDS)
    head, data = small_task.data, task.data
    assert head.X.equals(data.X.head(m))
    assert np.array_equal(_start_days(head), _start_days(data)[:m])
    assert np.array_equal(head.exposure, data.exposure[:m])
    assert np.array_equal(head.claim_count, data.claim_count[:m])
    truth, truth_m = task.truth(data).head(m), small_task.truth(head)
    assert truth_m.equals(truth)
    claims = _claims(data)
    assert _claims(head).equals(claims[claims["policy_id"] <= m])


def test_a_drift_task_pickles_and_regenerates_from_its_card(drift_small):
    level, task = drift_small
    clone = pickle.loads(pickle.dumps(task))
    assert clone.data == task.data
    assert clone.truth(clone.data).equals(task.truth(task.data))
    card = task.card()
    again = make_task(
        card.level,
        n_policies=card.n_policies,
        dgp_seed=card.dgp_seed,
        seed=card.seed,
        overrides=card.knobs,
    )
    assert again.data == task.data
    assert again.truth(again.data).equals(task.truth(task.data))
    assert again.card() == card
    assert card.level == level


# --- the card (spec §12.8, §12.9, §12.11) ----------------------------------------------


def test_card_round_trip_with_the_timeline(drift_small):
    _, task = drift_small
    card = task.card()
    assert Card.from_json(card.to_json()) == card
    assert Card.from_dict(json.loads(card.to_json())) == card
    timeline = card.world["timeline"]
    assert list(timeline) == [
        "origin",
        "start_days",
        "year_days",
        "horizon_years",
        "concept_drift",
        "inflation",
    ]
    assert (timeline["origin"], timeline["start_days"], timeline["year_days"]) == (
        "2021-01-01",
        1826,
        365,
    )
    assert timeline["horizon_years"] == HORIZON == 6.0
    assert timeline["inflation"] == {"rate": 0.1, "log_rate": math.log1p(0.1)}
    drift = timeline["concept_drift"]
    assert drift is not None
    assert drift["kappa"] == LEVEL_TREND
    assert drift["trend_per_year"] == LEVEL_TREND * 1.0
    # The world keys of schema 3, in order: the timeline follows the components.
    keys = list(card.world)
    assert keys.index("timeline") == keys.index("components") + 1
    # feature_dag(knobs): the drifted features carry their rule.
    for name in DRIFTED_FEATURES:
        assert "drift" in card.feature_dag["features"][name], name
    assert card.feature_dag["features"]["start_date"]["stream"] == "timeline/start"


def test_card_without_drift_has_the_calendar_and_no_drift_world(small):
    _, task = small
    timeline = task.card().world["timeline"]
    assert timeline["concept_drift"] is None
    assert timeline["inflation"] == {"rate": 0.0, "log_rate": 0.0}


def _by_start_year(task: Task) -> list[dict[str, Any]]:
    """The statistics by start year, computed independently with pandas."""
    data = task.data
    truth = task.truth(data)
    frame = pd.DataFrame(
        {
            "year": pd.DatetimeIndex(data.start_date).year,
            "e": data.exposure,
            "n": data.claim_count,
            "el": data.exposure * truth["lambda_true"].to_numpy(),
        }
    )
    frame["elm"] = frame["el"] * truth["mu_true"].to_numpy()
    claims = _claims(data)
    amount = pd.Series(
        claims["amount"].to_numpy(), index=frame["year"].to_numpy()[_claim_policy(data)]
    )
    rows = []
    for year in range(2021, 2026):
        part = frame[frame["year"] == year]
        n_claims = int(part["n"].sum())
        total = float(part["e"].sum())
        row: dict[str, Any] = {
            "year": year,
            "n_policies": len(part),
            "total_exposure": total,
            "n_claims": n_claims,
        }
        if len(part):
            row["observed_frequency"] = n_claims / total
            row["expected_frequency"] = float(part["el"].sum()) / total
            total_amount = float(amount[amount.index == year].sum())
            row["observed_severity"] = total_amount / n_claims if n_claims else None
            row["expected_severity"] = float(part["elm"].sum()) / float(part["el"].sum())
        else:
            row.update(
                observed_frequency=None,
                expected_frequency=None,
                observed_severity=None,
                expected_severity=None,
            )
        rows.append(row)
    return rows


def test_card_date_statistics(drift_small):
    # Spec §12.9: after the keys of §12.11, in this order; the sums agree with an independent
    # computation up to the order of summation. Schema 4 (spec §13.11) appends `observed` last
    # (None without defects), after the date statistics.
    _, task = drift_small
    achieved = task.card().calibration["achieved"]
    keys = list(achieved)
    assert keys[-4:] == ["first_start_date", "last_start_date", "by_start_year", "observed"]
    assert keys.index("first_start_date") == keys.index("postcodes_with_claims") + 1
    days = _start_days(task.data)
    assert achieved["first_start_date"] == str(
        np.datetime64("2021-01-01") + np.timedelta64(int(days.min()), "D")
    )
    assert achieved["last_start_date"] == str(
        np.datetime64("2021-01-01") + np.timedelta64(int(days.max()), "D")
    )
    rows = achieved["by_start_year"]
    expected = _by_start_year(task)
    assert [list(row) for row in rows] == [list(row) for row in expected]
    for row, want in zip(rows, expected, strict=True):
        for key, value in want.items():
            if isinstance(value, float):
                assert row[key] == pytest.approx(value, rel=1e-12), (row["year"], key)
            else:
                assert row[key] == value, (row["year"], key)
    assert sum(row["n_policies"] for row in rows) == task.n_policies
    assert sum(row["n_claims"] for row in rows) == achieved["n_claims"]


def test_a_year_without_policies_has_none_ratios():
    # With one policy only one start year has policies.
    task = make_task(0, n_policies=1, dgp_seed=2, seed=2, overrides=DRIFT)
    achieved = task.card().calibration["achieved"]
    assert achieved["first_start_date"] == achieved["last_start_date"]
    rows = achieved["by_start_year"]
    filled = [row for row in rows if row["n_policies"]]
    assert len(filled) == 1
    assert filled[0]["year"] == int(achieved["first_start_date"][:4])
    for row in rows:
        if not row["n_policies"]:
            assert (row["total_exposure"], row["n_claims"]) == (0.0, 0)
            ratios = [row[key] for key in list(row)[4:]]
            assert ratios == [None, None, None, None]
    assert filled[0]["expected_frequency"] is not None
    # str(card) shows the list one entry per line.
    text = str(task.card())
    assert "  by_start_year:\n    year = 2021, n_policies = " in text


def test_achieved_statistics_are_independent_copies(drift_small):
    _, task = drift_small
    first = task.card().calibration["achieved"]
    first["by_start_year"][0]["n_policies"] = -1
    assert task.card().calibration["achieved"]["by_start_year"][0]["n_policies"] >= 0


# --- statistics on 200,000 policies ----------------------------------------------------


def test_expected_counts_are_exposure_times_lambda_true(large):
    # E[N_i | x_i, k_i, D_i] = e_i lambda_true_i under concept and covariate drift (spec
    # §12.8). Given the period, N_i is Poisson-gamma: Var N_i = m_i + phi m_i^2, m_i =
    # e_i lambda_true_i, phi = frailty_var, independent across policies. So sum N - sum m
    # has the standard error sqrt(sum (m + phi m^2)); 4 SE overall and in each start year.
    # Measured overall: +1.37 SE.
    data = large.data
    m = data.exposure * large.truth(data)["lambda_true"].to_numpy()
    phi = large.knobs["frailty_var"]
    year = pd.DatetimeIndex(data.start_date).year.to_numpy()
    for chosen in [np.ones(len(data), dtype=bool), *(year == y for y in range(2021, 2026))]:
        observed = float(data.claim_count[chosen].sum())
        expected = float(m[chosen].sum())
        se = math.sqrt(float((m[chosen] + phi * m[chosen] ** 2).sum()))
        assert abs(observed - expected) < 4.0 * se, (observed, expected, se)


def _offset_moments(z: np.ndarray, days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact mean and variance of the day offset o = min(D - 1, floor(D q)), q ~ exp(z q).

    P(o >= j) = 1 - F(j / D) for j = 1 .. D - 1, F(x) = expm1(z x) / expm1(z) (x at z = 0),
    so E[o] = sum_j P(o >= j) and E[o^2] = sum_j (2 j - 1) P(o >= j).
    """
    j = np.arange(1, YEAR_DAYS, dtype=np.float64)[None, :]
    x = j / days[:, None]
    zz = z[:, None]
    small = np.abs(zz) < 1e-300
    with np.errstate(invalid="ignore", divide="ignore"):
        cdf = np.where(small, x, np.expm1(zz * x) / np.where(small, 1.0, np.expm1(zz)))
    tail = np.where(j < days[:, None], 1.0 - cdf, 0.0)
    mean = tail.sum(axis=1)
    second = ((2.0 * j - 1.0) * tail).sum(axis=1)
    return mean, second - mean**2


def test_claim_times_follow_the_rate_within_the_period(large):
    # Given N_i the claim times are i.i.d. with density proportional to exp(b_i tau) on the
    # period (spec §12.8). The day offsets are independent across claims given the policies,
    # with the exact moments of _offset_moments, so sum (o - E o) has the standard error
    # sqrt(sum Var o): 4 SE on the mean claim day, and on the slope-weighted sum
    # sum z (o - E o) / D, which is where a uniform sampler would be off. Measured: -0.21 and
    # -0.97 SE. The slopes are small here (sd of z = b e about 0.09 over 8,579 claims), so a
    # uniform sampler would be off by only about 1.8 SE: the exact recomputation in
    # test_claim_days_and_amounts_follow_the_rate_and_the_price_index is the sharp check.
    data = large.data
    world = _world(large)
    _, b = world.log_rate_coefficients(data.X)
    days = days_at_risk(data.exposure)
    policy = _claim_policy(data)
    z = (b * days / YEAR_DAYS)[policy]
    d = days[policy].astype(np.float64)
    offsets = _claim_offsets(data).astype(np.float64)
    assert ((offsets >= 0) & (offsets <= d - 1)).all()
    mean, variance = _offset_moments(z, d)
    residual = offsets - mean
    assert abs(residual.sum()) < 4.0 * math.sqrt(variance.sum())
    weighted = z / d
    assert abs((weighted * residual).sum()) < 4.0 * math.sqrt((weighted**2 * variance).sum())


def test_amounts_carry_the_price_index_at_their_claim_times(large):
    # Spec §12.8: given its policy, an amount has the mean mu0_i (1 + rho varphi) F_i =
    # mu_true_i (rho = 0 at the preset, so the frailty does not tilt the amounts), and the
    # amounts are independent given the claims. sum amount / sum_m mu_true_i(m) is the ratio
    # of the observed to the claim-weighted true severity; its residuals r = amount - mu_true
    # have finite variance (no Pareto tail at the preset), so sum r has the standard error
    # sqrt(sum r^2) (self-normalised): 4 SE overall and in each start year. Measured overall:
    # -0.47 SE.
    assert large.knobs["tail_prob"] == 0.0
    assert large.knobs["freq_sev_dependence"] == 0.0
    data = large.data
    policy = _claim_policy(data)
    mu = large.truth(data)["mu_true"].to_numpy()[policy]
    amount = _claims(data)["amount"].to_numpy()
    year = pd.DatetimeIndex(data.start_date).year.to_numpy()[policy]
    for chosen in [np.ones(policy.size, dtype=bool), *(year == y for y in range(2021, 2026))]:
        residual = amount[chosen] - mu[chosen]
        assert abs(residual.sum()) < 4.0 * math.sqrt(float((residual**2).sum()))
    # Not vacuous: the mean price index over the claims is well above 1.
    world = _world(large)
    base = world.mu_true(data.X)[policy]
    assert float(mu.sum() / base.sum()) > 1.2


# Replications of the metric identity below; 1,000 tasks of 10,000 policies take about 25 s.
METRIC_REPLICATIONS = 1_000
METRIC_POLICIES = 10_000


@pytest.mark.slow
def test_metric_identity_by_monte_carlo_under_drift(monkeypatch):
    # Spec §8.5 and §12.8 ("Monte Carlo ... of the metric under zeta and r"): with the period
    # truth, the observed-deviance difference of a prediction and of the truth has the
    # expectation Excess, so Excess stays exact under concept drift and inflation. Each
    # replication is a task of its own (seed 0 .. 999) in one world: given its policies, the
    # residual d = observed difference - Excess has mean 0 (for the severity on the sums:
    # (difference of the per-claim means) * claims / sum(e * lambda_true), spec §10.7). The
    # replications are independent, so mean(d) is checked within 4 standard errors (a false
    # alarm has probability 6e-5 per target). The prediction is the frozen-time truth of the
    # world (lambda and mu at tau = 0, without the price index), the natural model that ignores
    # time; its Excess is the cost of the drift. Power: the standard error must stay below 3 %
    # of the mean Excess, as in the Monte Carlo tests of tests/test_metrics.py (measured on
    # 1,000 x 5,000 policies: 1.7 %, 1.6 % and 3.6 % for F, S and P; here 1.1 %, 1.1 % and
    # 2.6 %, with mean(d) at -1.2, 0.6 and 1.1 standard errors).
    cache: dict[Any, World] = {}
    build_world = task_module.build_world

    def cached(knobs: Any, dgp_seed: int) -> World:
        # build_world is a pure function of its arguments: one world for every replication.
        if (knobs, dgp_seed) not in cache:
            cache[knobs, dgp_seed] = build_world(knobs, dgp_seed)
        return cache[knobs, dgp_seed]

    monkeypatch.setattr(task_module, "build_world", cached)
    residuals: dict[str, list[float]] = {"frequency": [], "severity": [], "pure_premium": []}
    excesses: dict[str, list[float]] = {name: [] for name in residuals}
    for seed in range(METRIC_REPLICATIONS):
        task = make_task(
            2, n_policies=METRIC_POLICIES, dgp_seed=SMALL_SEEDS["dgp_seed"], seed=seed,
            overrides=DRIFT,
        )  # fmt: skip
        data = task.data
        world = task._world
        frozen_rate, frozen_severity = world.lambda_true(data.X), world.mu_true(data.X)
        weight = float(np.sum(data.exposure * task.truth(data)["lambda_true"].to_numpy()))
        report = task.evaluate(frozen_rate, on=data)
        difference = report.observed_deviance - report.oracle_observed_deviance
        residuals["frequency"].append(difference - report.excess)
        excesses["frequency"].append(report.excess)
        report = task.evaluate_severity(frozen_severity, on=data)
        n_claims = int(data.claim_count.sum())
        difference = (report.observed_deviance - report.oracle_observed_deviance) * n_claims
        residuals["severity"].append(difference / weight - report.excess)
        excesses["severity"].append(report.excess)
        report = task.evaluate_pure_premium(frozen_rate * frozen_severity, on=data)
        difference = report.observed_deviance - report.oracle_observed_deviance
        residuals["pure_premium"].append(difference - report.excess)
        excesses["pure_premium"].append(report.excess)
    assert len(cache) == 1
    for target, values in residuals.items():
        residual = np.asarray(values)
        standard_error = residual.std(ddof=1) / math.sqrt(residual.size)
        excess = float(np.mean(excesses[target]))
        assert standard_error < 0.03 * excess, target  # the check below has power
        assert abs(residual.mean()) < 4.0 * standard_error, target


# --- the out-of-time split under drift (spec §12.9, §12.12) ----------------------------


@pytest.mark.parametrize(
    ("target", "overrides"),
    [
        ("frequency", {"covariate_drift": 1.0, "concept_drift": 1.0}),
        ("severity", {"covariate_drift": 1.0, "inflation": 0.1}),
        ("pure_premium", {"covariate_drift": 1.0, "inflation": 0.15}),
    ],
    ids=["F", "S", "P"],
)
def test_null_scores_lower_out_of_time_than_at_random_under_drift(target, overrides):
    # A smoke check of the drift criterion of spec §12.12, not the acceptance criterion: the
    # Null model of each target extrapolates the level of the training period, which a later
    # test period no longer has. The settings are those of D-107: F with kappa = LEVEL_TREND,
    # S with r_S = 0.10 and P with r_P = 0.15 (concept_drift 0, since kappa < 0).
    # Tuning world 0, seed 0, level 0, 200,000 policies, test_size 0.2. Measured margins
    # Score(random) - Score(out_of_time) at kappa = -0.12: 0.551 (F), 0.250 (S), 0.056 (P),
    # above the 0.02 of the screening proxy. The test asserts only the sign.
    task = make_task(0, n_policies=N_LARGE, dgp_seed=0, seed=0, overrides=overrides)
    evaluate = {
        "frequency": task.evaluate,
        "severity": task.evaluate_severity,
        "pure_premium": task.evaluate_pure_premium,
    }[target]
    scores = {}
    for kind in ("random", "out_of_time"):
        train, test = task.split(kind, 0.2)
        scores[kind] = evaluate(Null(target=target).fit(train).predict(test), on=test).score
    assert scores["out_of_time"] < scores["random"], scores


def test_out_of_time_split_under_drift_keeps_its_ordering(drift_small):
    # Spec §12.9: the split depends only on the start days, which drift does not change.
    level, task = drift_small
    plain = make_task(level, n_policies=N_SMALL, **SMALL_SEEDS)
    for a, b in zip(task.split("out_of_time"), plain.split("out_of_time"), strict=True):
        assert np.array_equal(a.policy_id, b.policy_id)
    train, test = task.split("out_of_time")
    assert _start_days(train).max() <= _start_days(test).min()


def test_x_keeps_its_columns_under_drift(drift_small):
    _, task = drift_small
    assert list(task.data.X.columns[: len(FEATURES)]) == list(FEATURES)
    assert "start_date" not in task.data.X.columns
