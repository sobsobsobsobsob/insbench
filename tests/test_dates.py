"""Dates in the API and the out-of-time split, without drift (spec §12.8, §12.9).

Every task draws a start day per policy (stream ``timeline/start``) and a day
per claim (stream ``claim_times``). These tests check the draws, the dates of
`Dataset` and of the claims table, that the draws change no value of v0.2, the
out-of-time split, the identity check of the task and pickling.

Without drift (the default knobs) the start days are independent of the
features, the exposure, the truth and the claims, so the out-of-time split has
the distribution of a random split of the same sizes: a placebo, whose Scores
differ from those of the random split only by sampling noise (spec §12.9). No
test asserts that agreement: it holds only in distribution, and a test of it
would need many tasks.
"""

import copy
import pickle
from typing import Any

import numpy as np
import pandas as pd
import pytest

import insbench.task as task_module
from insbench import Dataset, Task, make_task
from insbench.claims import sample_claim_amounts, sample_claim_counts, sample_frailty
from insbench.config import resolve_knobs
from insbench.portfolio import sample_exposure, sample_features, sample_noise_features
from insbench.rng import sample_stream
from insbench.timeline import (
    N_START_DAYS,
    ORIGIN,
    dates_from_days,
    days_at_risk,
    days_from_dates,
    sample_start_days,
)
from insbench.world import build_world

N = 3_000
DGP_SEED = 5
SEED = 11


@pytest.fixture(scope="module")
def task0() -> Task:
    return make_task(0, n_policies=N, dgp_seed=DGP_SEED, seed=SEED)


@pytest.fixture(scope="module")
def task2() -> Task:
    return make_task(
        2, n_policies=N, dgp_seed=DGP_SEED, seed=SEED, overrides={"n_noise_features": 3}
    )


def _start_days(data: Dataset) -> np.ndarray:
    assert data.start_date is not None
    return days_from_dates(data.start_date)


def _claims(data: Dataset) -> pd.DataFrame:
    assert data.claims is not None
    return data.claims


def _claim_offsets(data: Dataset) -> np.ndarray:
    """The day of every claim within its policy's period: claim_date - start_date."""
    claims = _claims(data)
    positions = pd.Index(data.policy_id).get_indexer(claims["policy_id"].to_numpy())
    return days_from_dates(claims["claim_date"]) - _start_days(data)[positions]


# --- the draws -------------------------------------------------------------------------


def test_start_dates_are_the_draw_of_the_stream(task2):
    data = task2.data
    k = sample_start_days(SEED, N)
    assert np.array_equal(_start_days(data), k)
    u = sample_stream(SEED, "timeline", "start").random(N)
    assert np.array_equal(k, np.minimum(N_START_DAYS - 1, np.floor(N_START_DAYS * u)))
    assert data.start_date is not None
    assert np.array_equal(data.start_date, ORIGIN + k.astype("timedelta64[D]"))
    assert data.start_date.min() >= np.datetime64("2021-01-01")
    assert data.start_date.max() <= np.datetime64("2025-12-31")


def test_claim_dates_are_the_draw_of_the_stream(task2):
    # §12.8 at zeta = 0: o_m = min(D_i - 1, floor(D_i v_m)), v from 'claim_times' in claim
    # order, claim_date = start_date + o_m.
    data = task2.data
    claims = _claims(data)
    position = claims["policy_id"].to_numpy() - 1
    days = days_at_risk(data.exposure)
    assert np.array_equal(days / 365, data.exposure)  # D_i is exact for task data
    v = sample_stream(SEED, "claim_times").random(len(claims))
    expected = np.minimum(days[position] - 1, np.floor(days[position] * v).astype(np.int64))
    offsets = _claim_offsets(data)
    assert np.array_equal(offsets, expected)
    assert (offsets >= 0).all()
    assert (offsets <= days[position] - 1).all()
    assert np.array_equal(offsets, task2._claim_offset)
    assert np.array_equal(_start_days(data), task2._start_day)


def test_start_days_are_uniform_over_the_window():
    # 1826 equally likely days. With n = 365,200 draws (200 per day) the chi-square statistic
    # of the day counts has mean df = 1825 and sd sqrt(2 df) = 60.4: 4 standard errors allow
    # it up to df + 4 sqrt(2 df). The mean day has sd sqrt((K^2 - 1)/12)/sqrt(n) = 0.87 days.
    n = 200 * N_START_DAYS
    k = sample_start_days(3, n)
    assert k.min() == 0
    assert k.max() == N_START_DAYS - 1
    counts = np.bincount(k, minlength=N_START_DAYS)
    expected = n / N_START_DAYS
    chi2 = float(((counts - expected) ** 2 / expected).sum())
    df = N_START_DAYS - 1
    assert abs(chi2 - df) < 4 * np.sqrt(2 * df), chi2
    se_mean = np.sqrt((N_START_DAYS**2 - 1) / 12 / n)
    assert abs(k.mean() - (N_START_DAYS - 1) / 2) < 4 * se_mean
    # Five calendar years of about equal size: 365 or 366 days each.
    years = (dates_from_days(k).astype("datetime64[Y]").astype(np.int64) + 1970).astype(int)
    shares = np.bincount(years - 2021, minlength=5) / n
    days_per_year = np.array([365, 365, 365, 366, 365]) / N_START_DAYS
    se_share = np.sqrt(days_per_year * (1 - days_per_year) / n)
    assert (np.abs(shares - days_per_year) < 4 * se_share).all()


def test_claim_days_are_uniform_within_the_period():
    # At zeta = 0 every claim day is uniform on its policy's D days, so u = (o + 1/2)/D has
    # mean 1/2 and variance (1 - 1/D^2)/12 <= 1/12, and the share of claims in the first
    # half of the period (o < D/2) is ceil(D/2)/D. Tested on a large task (about 8,500
    # claims): 4 standard errors of the mean are 4 * 0.289 / sqrt(M) < 0.013.
    task = make_task(0, n_policies=60_000, dgp_seed=1, seed=2, overrides={"target_freq": 0.25})
    data = task.data
    claims = _claims(data)
    m = len(claims)
    assert m > 8_000
    days = days_at_risk(data.exposure)[claims["policy_id"].to_numpy() - 1]
    offsets = _claim_offsets(data)
    assert (offsets >= 0).all()
    assert (offsets <= days - 1).all()
    u = (offsets + 0.5) / days
    assert abs(u.mean() - 0.5) < 4 * np.sqrt(1 / 12 / m)
    first_half = offsets < days / 2
    p = np.ceil(days / 2) / days
    se = np.sqrt((p * (1 - p)).sum()) / m
    assert abs(first_half.mean() - p.mean()) < 4 * se
    # The last day of cover is reached, and no claim lies after it.
    full_year = days == 365
    assert (offsets[full_year] == 364).any()
    last_day = days_from_dates(claims["claim_date"]).max()
    assert last_day <= N_START_DAYS - 1 + 364  # 2026-12-30


def test_dates_are_prefix_stable():
    big = make_task(2, n_policies=2_000, dgp_seed=3, seed=4)
    small = make_task(2, n_policies=700, dgp_seed=3, seed=4)
    assert np.array_equal(_start_days(big.data)[:700], _start_days(small.data))
    big_claims, small_claims = _claims(big.data), _claims(small.data)
    assert len(small_claims) > 0
    assert big_claims.iloc[: len(small_claims)].equals(small_claims)


def test_dates_are_deterministic_and_depend_only_on_seed(task0, task2):
    again = make_task(0, n_policies=N, dgp_seed=DGP_SEED, seed=SEED)
    assert again.data == task0.data
    # The start dates depend on seed and n only: not on dgp_seed, the level or the knobs.
    for other in (
        task2,
        make_task(1, n_policies=N, dgp_seed=99, seed=SEED, overrides={"frailty_var": 1.0}),
    ):
        assert np.array_equal(_start_days(other.data), _start_days(task0.data))
    another = make_task(0, n_policies=N, dgp_seed=DGP_SEED, seed=SEED + 1)
    assert not np.array_equal(_start_days(another.data), _start_days(task0.data))


# --- the dates disturb no value of v0.2 ------------------------------------------------


def _v02_task(level: int, n: int, dgp_seed: int, seed: int, overrides: dict[str, Any]) -> Any:
    """Recompute the v0.2 pipeline of make_task (spec §10.2) from its building blocks."""
    knobs = resolve_knobs(level, overrides)
    world = build_world(knobs, dgp_seed)

    def feature_stream(name: str) -> np.random.Generator:
        return sample_stream(seed, "features", name)

    features = sample_features(feature_stream, n, dependence_strength=knobs.dependence_strength)
    noise = sample_noise_features(
        feature_stream,
        features,
        knobs.n_noise_features,
        dependence_strength=knobs.dependence_strength,
    )
    exposure = sample_exposure(
        lambda name: sample_stream(seed, "exposure", name),
        n,
        full_year_share=knobs.full_year_share,
    )
    lam = world.lambda_true(features)
    counts = sample_claim_counts(seed, lam, exposure, frailty_var=knobs.frailty_var)
    theta = sample_frailty(seed, n, knobs.frailty_var)
    mu0 = world.severity.mu0(features)
    policy, amount = sample_claim_amounts(
        seed,
        mu0,
        counts,
        theta,
        family=knobs.severity_family,
        tail_prob=knobs.tail_prob,
        tail_alpha=knobs.tail_alpha,
        freq_sev_dependence=knobs.freq_sev_dependence,
        frailty_var=knobs.frailty_var,
    )
    draws = sample_stream(seed, "split", "random").random(n)
    test = np.zeros(n, dtype=bool)
    test[np.argsort(draws, kind="stable")[: int(np.floor(0.2 * n + 0.5))]] = True
    return {
        "X": pd.concat([features, noise], axis=1),
        "exposure": exposure,
        "lambda_true": lam,
        "claim_count": counts,
        "mu_true": world.mu_true(features),
        "pp_true": world.pp_true(features),
        "claim_policy": policy,
        "amount": amount,
        "test": np.flatnonzero(test) + 1,
    }


@pytest.mark.parametrize("level", [0, 1, 2])
def test_make_task_wiring_matches_its_v02_building_blocks(level):
    # make_task with dates gives what the v0.2 pipeline of spec §10.2 gives from the current
    # building blocks: the new draws disturb no other draw. This does not pin the values of
    # the building blocks themselves; the golden files (world_l*, severity_l*) do that.
    overrides = {"n_noise_features": 2}
    expected = _v02_task(level, 1_500, 8, 9, overrides)
    task = make_task(level, n_policies=1_500, dgp_seed=8, seed=9, overrides=overrides)
    data = task.data
    truth = task.truth(data)
    claims = _claims(data)
    assert data.X.equals(expected["X"])
    assert np.array_equal(data.exposure, expected["exposure"])
    assert np.array_equal(data.claim_count, expected["claim_count"])
    for name in ("lambda_true", "mu_true", "pp_true"):
        assert np.array_equal(truth[name].to_numpy(), expected[name]), name
    assert np.array_equal(claims["policy_id"].to_numpy(), expected["claim_policy"] + 1)
    assert np.array_equal(claims["claim_id"].to_numpy(), np.arange(1, len(claims) + 1))
    assert np.array_equal(claims["amount"].to_numpy(), expected["amount"])
    assert np.array_equal(task.split()[1].policy_id, expected["test"])


def test_the_dates_change_no_other_value(task2, monkeypatch):
    # Replace the start days and the claim days by other ones: everything else stays the same,
    # so no other value depends on the two new draws.
    real_start, real_timing = task_module.sample_start_days, task_module.sample_claim_timing

    def shifted_start(seed: int, n: int) -> np.ndarray:
        return (real_start(seed, n) + 400) % N_START_DAYS

    def first_day(*args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
        offset, time = real_timing(*args, **kwargs)
        return np.zeros_like(offset), time

    monkeypatch.setattr(task_module, "sample_start_days", shifted_start)
    monkeypatch.setattr(task_module, "sample_claim_timing", first_day)
    other = make_task(
        2, n_policies=N, dgp_seed=DGP_SEED, seed=SEED, overrides={"n_noise_features": 3}
    )
    assert not np.array_equal(_start_days(other.data), _start_days(task2.data))
    assert (_claim_offsets(other.data) == 0).all()
    mine, theirs = task2.data, other.data
    assert (
        theirs.to_frame()
        .drop(columns="start_date")
        .equals(mine.to_frame().drop(columns="start_date"))
    )
    columns = ["policy_id", "claim_id", "amount"]
    assert _claims(theirs)[columns].equals(_claims(mine)[columns])
    assert other.truth(theirs).equals(task2.truth(mine))
    for a, b in zip(other.split(), task2.split(), strict=True):
        assert np.array_equal(a.policy_id, b.policy_id)
    assert other.card().world == task2.card().world


def test_an_absurd_exposure_gives_a_platform_independent_period():
    # days_at_risk clips 365 e + 1/2 below 2**62 before the int64 cast: no overflowing cast
    # (a RuntimeWarning, an error here) and the same D on every platform.
    claims = pd.DataFrame(
        {
            "policy_id": [2],
            "claim_id": [1],
            "amount": [10.0],
            "claim_date": np.array(["2031-06-01"], dtype="datetime64[s]"),
        }
    )
    fields: dict[str, Any] = {
        "policy_id": np.array([1, 2]),
        "X": pd.DataFrame({"driver_age": [30, 40]}),
        "exposure": np.array([1.0, 1e17]),
        "claim_count": np.array([0, 1]),
        "start_date": np.array(["2021-01-01", "2021-01-01"], dtype="datetime64[D]"),
    }
    assert Dataset(**fields, claims=claims).claims is not None
    claims["claim_date"] = np.array(["2020-06-01"], dtype="datetime64[s]")
    end = r"runs from 2021-01-01 to \+4,611,686,018,427,387,903 days"  # D - 1 = 2**62 - 1
    with pytest.raises(ValueError, match=end):
        Dataset(**fields, claims=claims)


# --- the datasets of a task ------------------------------------------------------------


def test_every_dataset_of_a_task_has_dates(task2):
    data = task2.data
    for part in (data, *task2.split(), *task2.split("out_of_time")):
        assert part.start_date is not None
        assert part.start_date.dtype == np.dtype("datetime64[D]")
        assert np.array_equal(part.start_date, data.start_date[part.policy_id - 1])
        claims = _claims(part)
        assert list(claims.columns) == ["policy_id", "claim_id", "amount", "claim_date"]
        assert claims["claim_date"].dtype == np.dtype("datetime64[s]")
        frame = part.to_frame()
        assert list(frame.columns[-3:]) == ["exposure", "claim_count", "start_date"]
        assert "start_date" not in part.X.columns


def test_task_dates_are_independent_copies(task0):
    data = task0.data
    assert data.start_date is not None
    assert not data.start_date.flags.writeable
    writable = data.start_date.copy()
    writable[:] = np.datetime64("2030-01-01")
    claims = _claims(data)
    claims["claim_date"] = pd.Timestamp("2030-01-01")
    again = task0.data
    assert again.start_date is not None
    assert not np.shares_memory(again.start_date, data.start_date)
    assert again == make_task(0, n_policies=N, dgp_seed=DGP_SEED, seed=SEED).data


# --- the out-of-time split -------------------------------------------------------------


def _out_of_time_test_ids(task: Task, test_size: float) -> np.ndarray:
    """The test part of spec §12.9: latest start days first, ties to the smaller policy_id."""
    data = task.data
    k = _start_days(data)
    order = np.lexsort((data.policy_id, -k))
    n_test = int(np.floor(test_size * len(data) + 0.5))
    return np.sort(data.policy_id[order[:n_test]])


@pytest.mark.parametrize("test_size", [0.2, 0.05, 0.5, 0.9])
def test_out_of_time_split_follows_the_ordering(task2, test_size):
    train, test = task2.split("out_of_time", test_size)
    assert np.array_equal(test.policy_id, _out_of_time_test_ids(task2, test_size))
    assert train.start_date is not None
    assert test.start_date is not None
    assert train.start_date.max() <= test.start_date.min()
    # disjoint and complete, each part in the order of policy_id
    ids = np.concatenate([train.policy_id, test.policy_id])
    assert np.array_equal(np.sort(ids), np.arange(1, N + 1))
    for part in (train, test):
        assert (np.diff(part.policy_id) > 0).all()
        assert part == task2._part(part.policy_id - 1)


def test_out_of_time_ties_on_the_boundary_day_go_to_the_smaller_policy_id(task0):
    # With 3,000 policies over 1,826 days many days have several policies, so for many sizes
    # the boundary day is shared by the two parts.
    shared = 0
    for test_size in np.linspace(0.01, 0.99, 99):
        train, test = task0.split("out_of_time", float(test_size))
        assert train.start_date is not None
        assert test.start_date is not None
        boundary = test.start_date.min()
        if train.start_date.max() < boundary:
            continue
        shared += 1
        in_test = test.policy_id[test.start_date == boundary]
        in_train = train.policy_id[train.start_date == boundary]
        assert in_test.max() < in_train.min()
    assert shared > 10


@pytest.mark.parametrize(
    ("n", "test_size", "n_test"),
    [(N, 0.2, 600), (10, 0.25, 3), (10, 0.35, 4), (10, 0.05, 1), (2, 0.5, 1), (7, 0.9, 6)],
)
def test_out_of_time_sizes_follow_the_rounding_rule_of_the_random_split(
    task0, n, test_size, n_test
):
    task = task0 if n == N else make_task(0, n_policies=n, dgp_seed=DGP_SEED, seed=SEED)
    for kind in ("random", "out_of_time"):
        train, test = task.split(kind, test_size)
        assert (len(train), len(test)) == (n - n_test, n_test), kind


def test_out_of_time_split_rejects_bad_sizes_like_the_random_split(task0):
    for bad in (0, 1, 0.0, 1.0, -0.2, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="test_size must be a share of the policies"):
            task0.split("out_of_time", bad)
    for bad in (True, "0.2", None):
        with pytest.raises(TypeError, match="test_size must be a real number"):
            task0.split("out_of_time", bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="leaves the test part empty"):
        task0.split("out_of_time", 1e-4)
    with pytest.raises(ValueError, match="leaves the train part empty"):
        task0.split("out_of_time", 1 - 1e-4)
    one = make_task(0, n_policies=1)
    with pytest.raises(ValueError, match="both parts need at least one policy"):
        one.split("out_of_time")


def test_out_of_time_split_is_deterministic_nested_and_depends_only_on_seed(task0, task2):
    first = task0.split("out_of_time")
    second = task0.split(kind="out_of_time", test_size=0.2)
    assert first[0] == second[0]
    assert first[1] == second[1]
    small = task0.split("out_of_time", 0.1)[1]
    assert set(small.policy_id) <= set(first[1].policy_id)
    # Not on dgp_seed, the level or the knobs: task2 has another level and noise features.
    assert np.array_equal(task2.split("out_of_time")[1].policy_id, first[1].policy_id)
    other = make_task(0, n_policies=N, dgp_seed=DGP_SEED, seed=SEED + 1)
    assert not np.array_equal(other.split("out_of_time")[1].policy_id, first[1].policy_id)
    # It is not the random split.
    assert not np.array_equal(task0.split()[1].policy_id, first[1].policy_id)


def test_out_of_time_parts_carry_their_claims_and_dates(task2):
    everything = _claims(task2.data)
    parts = task2.split("out_of_time")
    for part in parts:
        claims = _claims(part)
        mine = everything[everything["policy_id"].isin(part.policy_id)]
        assert claims.equals(mine.reset_index(drop=True))
    joined = pd.concat([_claims(part) for part in parts]).sort_values("claim_id")
    assert joined.reset_index(drop=True).equals(everything)


def test_out_of_time_parts_score_one_with_the_truth(task2):
    for part in task2.split("out_of_time"):
        truth = task2.truth(part)
        assert task2.evaluate(truth["lambda_true"], on=part).score == 1.0
        assert task2.evaluate_severity(truth["mu_true"], on=part).score == 1.0
        assert task2.evaluate_pure_premium(truth["pp_true"], on=part).score == 1.0


def test_with_test_size_0_2_the_test_part_starts_in_2025(task0):
    # 365 of the 1826 start days are in 2025, 19.99 %: the test part of 600 policies is
    # about the policies of 2025. The number of policies in 2025 has sd sqrt(3000 * 0.2 *
    # 0.8) = 22, about 13 days of policies, so the boundary lies within 2 months of
    # 2025-01-01 by more than 4 standard errors.
    _, test = task0.split("out_of_time")
    assert test.start_date is not None
    assert test.start_date.min() >= np.datetime64("2024-11-01")
    assert test.start_date.max() <= np.datetime64("2025-12-31")


# --- identity check of the task (D-037) ------------------------------------------------


def test_a_dataset_with_other_start_dates_is_refused(task0):
    _, test = task0.split()
    assert test.start_date is not None
    moved = test.start_date.copy()
    moved[[3, 7]] += np.timedelta64(1, "D")
    other = Dataset(test.policy_id, test.X, test.exposure, test.claim_count, start_date=moved)
    message = (
        r"the dataset does not belong to this task: the start_date of 2 of its 600 policies "
        rf"differs from the task's \(first at index 3: policy_id {test.policy_id[3]} has "
        rf"{moved[3]}, the task has {test.start_date[3]}\)"
    )
    pred = np.full(len(test), 0.1)
    for method in (task0.evaluate, task0.evaluate_severity, task0.evaluate_pure_premium):
        with pytest.raises(ValueError, match=message):
            method(pred, on=other)
    for method in (task0.truth, task0.ceilings):
        with pytest.raises(ValueError, match=message):
            method(on=other)


def test_datasets_without_dates_or_reordered_ones_are_accepted(task0):
    data = task0.data
    truth = task0.truth(data)["lambda_true"].to_numpy()
    plain = Dataset(data.policy_id, data.X, data.exposure, data.claim_count)
    assert task0.evaluate(truth, on=plain).score == 1.0
    ids = np.array([9, 3, 3, 2_000, 1])  # a resample with dates, in any order
    assert data.start_date is not None
    resample = Dataset(
        ids,
        data.X.iloc[ids - 1].reset_index(drop=True),
        data.exposure[ids - 1],
        data.claim_count[ids - 1],
        start_date=data.start_date[ids - 1],
    )
    assert task0.truth(resample)["policy_id"].tolist() == ids.tolist()


# --- pickling and the constructor ------------------------------------------------------


def test_pickled_and_copied_tasks_keep_their_dates(task2):
    for clone in (pickle.loads(pickle.dumps(task2)), copy.deepcopy(task2), copy.copy(task2)):
        assert clone.data == task2.data
        assert np.array_equal(clone._start_day, task2._start_day)
        assert np.array_equal(clone._claim_offset, task2._claim_offset)
        assert not clone._start_day.flags.writeable
        assert not clone._claim_offset.flags.writeable
        for kind in ("random", "out_of_time"):
            for a, b in zip(clone.split(kind), task2.split(kind), strict=True):
                assert a == b


def test_restore_task_takes_the_days(task0):
    rebuilt = task_module._restore_task(*task0.__reduce__()[1])
    assert rebuilt.data == task0.data


def test_constructor_checks_the_dates_of_its_data(task0):
    data = task0.data
    truth = task0.truth(data)
    claims = _claims(data)

    def build(start_date: Any) -> Task:
        plain = Dataset(
            data.policy_id, data.X, data.exposure, data.claim_count, start_date=start_date
        )
        return Task(
            level=0,
            seed=SEED,
            world=task0._world,
            data=plain,
            lambda_true=truth["lambda_true"].to_numpy(),
            mu_true=truth["mu_true"].to_numpy(),
            claim_policy=claims["policy_id"].to_numpy() - 1,
            claim_amount=claims["amount"].to_numpy(),
            start_day=task0._start_day,
            claim_offset=task0._claim_offset,
        )

    assert build(data.start_date).data == data
    assert build(None).data == data
    assert data.start_date is not None
    with pytest.raises(ValueError, match=r"data\.start_date must be None or the dates"):
        build(data.start_date + np.timedelta64(1, "D"))
