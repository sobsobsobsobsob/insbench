"""Tests of tasks with data defects: the observation layer wired into make_task and Task.

Spec §13.1 (the n_policies bound), §13.3 (step 13, oracle safety), §13.7 (copies), §13.8
(data model and evaluation), §13.10 (level 4) and the fast-suite tests of §13.12 that
concern the task (A1's stream spy and data equality, grouped split, prefix stability,
clean_data, Oracle, evaluation equality). Seeds are small (never an acceptance world).
"""

import contextlib
import copy
import dataclasses
import functools
import json
import math
import pickle
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import insbench.rng as rng
from insbench import Dataset, Task, make_task
from insbench.baselines import Null, Oracle
from insbench.config import COPY_ID_OFFSET, DEFECT_KNOBS
from insbench.corruption import Observed, error_columns
from insbench.missingness import INTEGER_COLUMNS, missing_blocks
from insbench.rng import sample_stream
from insbench.timeline import days_at_risk
from tests.test_properties import overrides as v03_overrides

N = 3_000
ALL_DEFECTS: dict[str, Any] = {
    "missing_rate": 0.1,
    "missing_mechanism": "MNAR",
    "error_rate": 0.05,
    "duplicate_rate": 0.1,
    "exposure_error_rate": 0.1,
}
"""Every defect on, at rates that give many cells and copies at N policies."""

ZERO_RATES: dict[str, Any] = dict.fromkeys(DEFECT_KNOBS, 0.0)
"""The four defect knobs at 0 (the twin of spec §13.12)."""

EACH_DEFECT: list[dict[str, Any]] = [
    {"missing_rate": 0.1, "missing_mechanism": "MCAR"},
    {"missing_rate": 0.1, "missing_mechanism": "MAR"},
    {"missing_rate": 0.1, "missing_mechanism": "MNAR"},
    {"error_rate": 0.1},
    {"duplicate_rate": 0.1},
    {"exposure_error_rate": 0.1},
    ALL_DEFECTS,
]
"""Each defect alone, and all four on."""

SPLITS = (("random", 0.2), ("out_of_time", 0.2), ("random", 0.35))


@pytest.fixture(scope="module")
def task() -> Task:
    """A level-3 task (hc columns, noise features) with every defect."""
    return make_task(3, n_policies=N, dgp_seed=5, seed=11, overrides=ALL_DEFECTS)


@pytest.fixture(scope="module")
def twin() -> Task:
    """The task of the same call with every defect knob at 0 (spec §13.12)."""
    return make_task(3, n_policies=N, dgp_seed=5, seed=11, overrides={**ALL_DEFECTS, **ZERO_RATES})


@pytest.fixture(scope="module")
def plain() -> Task:
    """A level-2 task without defects."""
    return make_task(2, n_policies=N, dgp_seed=5, seed=11)


def _observed(task: Task) -> Observed:
    observed = task._observed
    assert observed is not None
    return observed


def _claims(data: Dataset) -> pd.DataFrame:
    assert data.claims is not None
    return data.claims


def _start_date(data: Dataset) -> np.ndarray:
    assert data.start_date is not None
    return data.start_date


def _policy(ids: np.ndarray) -> np.ndarray:
    """The policy id of each record id (a copy id minus COPY_ID_OFFSET)."""
    return np.where(ids > COPY_ID_OFFSET, ids - COPY_ID_OFFSET, ids)


def _distinct(ids: np.ndarray) -> np.ndarray:
    """The distinct policies of the records, in order of first appearance."""
    policy = _policy(ids)
    _, first = np.unique(policy, return_index=True)
    return policy[np.sort(first)]


def _records(data: Dataset, rows: np.ndarray) -> Dataset:
    """The rows of a dataset as a dataset of their own, without claims."""
    features = data.X.take(rows)
    features.index = pd.RangeIndex(rows.size)
    return Dataset(
        policy_id=data.policy_id[rows],
        X=features,
        exposure=data.exposure[rows],
        claim_count=data.claim_count[rows],
        start_date=_start_date(data)[rows],
    )


@contextlib.contextmanager
def _created_streams() -> Iterator[list[tuple[str, ...]]]:
    """Record the name and path of every stream that is created (a spy on rng.spawn_key)."""
    created: list[tuple[str, ...]] = []
    original = rng.spawn_key

    def spy(domain: rng.Domain, name: str, *path: str) -> tuple[int, ...]:
        created.append((name, *path))
        return original(domain, name, *path)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rng, "spawn_key", spy)
        yield created


def _corruption(created: list[tuple[str, ...]]) -> list[tuple[str, ...]]:
    return [stream for stream in created if stream[0] == "corruption"]


# --- A1: corruption off = v0.3 (spec §13.12) ---------------------------------------------


@pytest.mark.parametrize("level", [0, 1, 2, 3])
@pytest.mark.parametrize("mechanism", ["MCAR", "MAR", "MNAR"])
def test_no_corruption_stream_without_defects(level, mechanism):
    with _created_streams() as created:
        task = make_task(
            level, n_policies=500, dgp_seed=3, seed=4, overrides={"missing_mechanism": mechanism}
        )
        task.split()
        task.split("out_of_time")
    assert created  # the spy sees the streams of the task
    assert _corruption(created) == []
    assert task._observed is None


@settings(max_examples=15)
@given(
    level=st.sampled_from([0, 1, 2, 3]),
    knobs=v03_overrides(),
    mechanism=st.sampled_from(["MCAR", "MAR", "MNAR"]),
    n_policies=st.integers(1, 300),
    seed=st.integers(0, 2**128 - 1),
)
def test_no_corruption_stream_with_the_v03_overrides(level, knobs, mechanism, n_policies, seed):
    # Spec §13.12 A1: the stream spy also with the overrides of the v0.3 property test, the
    # four rates forced to 0 (the strategy may come to draw them) and any mechanism.
    values = {**knobs, **ZERO_RATES, "missing_mechanism": mechanism}
    with _created_streams() as created:
        task = make_task(level, n_policies=n_policies, dgp_seed=1, seed=seed, overrides=values)
    assert _corruption(created) == []
    assert task._observed is None


def test_the_spy_sees_the_corruption_streams_in_the_order_of_the_spec(task):
    # Spec §13.2: the error streams in X order, the exposure, the missing blocks in block
    # order, the duplicates; a control that the spy above can see these streams at all.
    with _created_streams() as created:
        make_task(3, n_policies=200, dgp_seed=5, seed=11, overrides=ALL_DEFECTS)
    columns = task.data.X.columns
    assert _corruption(created) == [
        *(("corruption", "errors", name) for name in error_columns(columns)),
        ("corruption", "exposure"),
        *(("corruption", "missing", block.name) for block in missing_blocks(columns)),
        ("corruption", "duplicates"),
    ]


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_explicit_zero_rates_give_the_data_of_the_preset(level):
    # Spec §13.12 A1: the data outputs of the preset equal those with the four rates set
    # explicitly to 0 and missing_mechanism "MNAR".
    preset = make_task(level, n_policies=2_000, dgp_seed=3, seed=4)
    explicit = make_task(
        level,
        n_policies=2_000,
        dgp_seed=3,
        seed=4,
        overrides={**ZERO_RATES, "missing_mechanism": "MNAR"},
    )
    assert explicit._observed is None
    assert explicit.data == preset.data  # the claims included
    assert explicit.truth(explicit.data).equals(preset.truth(preset.data))
    for kind, size in SPLITS:
        for mine, theirs in zip(explicit.split(kind, size), preset.split(kind, size), strict=True):
            assert mine == theirs
    test = preset.split()[1]
    assert explicit.ceilings(on=test) == preset.ceilings(on=test)
    assert repr(explicit).count("defects") == 0


# --- step 13 and oracle safety (spec §13.3) ----------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        {"frailty_var": 1.5},
        {"target_freq": 0.3},
        {"target_sev": 750.0, "severity_family": "lognormal", "freq_sev_dependence": 0.6},
        {"tail_prob": 0.05, "tail_alpha": 3.5, "sev_signal_strength": 1.1},
    ],
)
def test_counts_frailty_and_amounts_never_reach_the_observed_records(task, change):
    # Spec §13.3 Checks (D-143): another frailty_var, target_freq or severity knobs change
    # the frailty, the counts or the amounts, never a portfolio stream, so the observed X,
    # the recorded exposure and the copy flags stay bit-identical.
    other = make_task(3, n_policies=N, dgp_seed=5, seed=11, overrides={**ALL_DEFECTS, **change})
    mine, theirs = _observed(task), _observed(other)
    assert theirs.X.equals(mine.X)
    assert [str(t) for t in theirs.X.dtypes] == [str(t) for t in mine.X.dtypes]
    np.testing.assert_array_equal(theirs.days, mine.days)
    np.testing.assert_array_equal(theirs.exposure, mine.exposure)
    np.testing.assert_array_equal(theirs.duplicated, mine.duplicated)
    data, other_data = task.data, other.data
    np.testing.assert_array_equal(other_data.policy_id, data.policy_id)
    np.testing.assert_array_equal(other_data.exposure, data.exposure)
    assert other_data.X.equals(data.X)
    # Not vacuous: the claims did change.
    assert not _claims(other_data).equals(_claims(data))


def test_observe_receives_the_clean_observables(task, twin):
    # Step 13 reads the clean X (hc and noise columns joined), the clean days and the start
    # days: the observed records repeat the clean values wherever no defect hit them.
    observed, clean = _observed(task), twin.data
    assert list(observed.X.columns) == list(clean.X.columns)
    assert observed.X.shape == clean.X.shape
    assert {"vehicle_model", "postcode", "aux_10"} <= set(observed.X.columns)
    days = days_at_risk(clean.exposure)
    assert (observed.days >= days).all()
    assert (observed.days != days).any()
    # A cell differs from its clean value only if it is missing (probability p, exactly
    # Bernoulli(p) per cell at the level-3 preset, xi = 0, spec §13.6) or selected by an input
    # error (rho), so the expected share of unchanged cells is at least 1 - p - rho = 0.85 (no-ops
    # only raise it). Policies are independent and the per-policy indicator has variance at most
    # 1/4, so the sd of the share is at most sqrt(0.25 / N) = 0.0091; the bound is 6 sd below
    # (0.795; measured minimum over the columns 0.843).
    floor = 1.0 - ALL_DEFECTS["missing_rate"] - ALL_DEFECTS["error_rate"] - 6 * math.sqrt(0.25 / N)
    for name in observed.X.columns:
        present = observed.X[name].notna().to_numpy()
        same = (observed.X[name] == clean.X[name]).to_numpy(dtype=bool) & present
        assert same.mean() > floor, name  # most cells keep their clean value


# --- records (spec §13.7, §13.8) ---------------------------------------------------------


def test_records_are_originals_each_followed_by_its_copy(task, twin):
    data, clean = task.data, twin.data
    flags = _observed(task).duplicated
    n_copies = int(flags.sum())
    assert task.n_policies == N
    assert len(data) == N + n_copies
    assert n_copies > 200  # about 10 % of the policies
    ids = data.policy_id
    copy = ids > COPY_ID_OFFSET
    np.testing.assert_array_equal(ids[~copy], np.arange(1, N + 1))
    np.testing.assert_array_equal(ids[copy] - COPY_ID_OFFSET, np.flatnonzero(flags) + 1)
    rows = np.flatnonzero(copy)
    np.testing.assert_array_equal(ids[rows - 1], ids[rows] - COPY_ID_OFFSET)  # right after
    # A copy repeats its original's observed X (NaN in the same cells), exposure and start
    # date, with claim_count 0 and no claim rows.
    copies, originals = _records(data, rows), _records(data, rows - 1)
    assert copies.X.equals(originals.X)
    np.testing.assert_array_equal(copies.exposure, originals.exposure)
    np.testing.assert_array_equal(_start_date(copies), _start_date(originals))
    assert (copies.claim_count == 0).all()
    assert not np.isin(_claims(data)["policy_id"], ids[copy]).any()
    # Originals: the observed X and recorded exposure, the clean counts, claims and dates.
    originals = _records(data, np.flatnonzero(~copy))
    assert originals.X.equals(_observed(task).X)
    np.testing.assert_array_equal(originals.exposure, _observed(task).exposure)
    np.testing.assert_array_equal(originals.claim_count, clean.claim_count)
    np.testing.assert_array_equal(_start_date(originals), _start_date(clean))
    assert _claims(data).equals(_claims(clean))  # the v0.3 table, bit for bit
    assert data.X.index.equals(pd.RangeIndex(len(data)))


def test_record_dtypes_follow_the_missing_rate(task, twin):
    observed, clean = task.data.X, twin.data.X
    for name in observed.columns:
        if name in INTEGER_COLUMNS:
            assert observed[name].dtype == np.float64, name
            assert clean[name].dtype == np.int64, name
        else:
            assert observed[name].dtype == clean[name].dtype, name
    assert observed["driver_age"].dtype == np.int64
    assert not observed["driver_age"].isna().any()
    assert not observed["region"].isna().any()
    assert observed[list(INTEGER_COLUMNS)].isna().any().all()
    # Without missing values the dtypes are the clean ones.
    errors = make_task(3, n_policies=500, dgp_seed=5, seed=11, overrides={"error_rate": 0.2})
    assert errors.data.X.dtypes.equals(twin.data.X.dtypes)


def test_recorded_exposure_may_exceed_one(task):
    exposure = task.data.exposure
    assert exposure.max() > 1.0
    assert exposure.max() <= 448 / 365
    clean = task.clean_data(task.data).exposure
    assert clean.max() <= 1.0


def test_data_is_a_new_independent_dataset_on_every_access(task):
    first = task.data
    assert first is not task.data
    assert first == task.data
    first.X.iloc[0, 1] = -5.0
    first.X["extra"] = 1
    _claims(first).loc[0, "amount"] = -1.0
    assert task.data.X.iloc[0, 1] != -5.0
    assert "extra" not in task.data.X.columns
    assert _claims(task.data).loc[0, "amount"] > 0.0
    assert task.data == task.data


# --- split (spec §13.8) ------------------------------------------------------------------


@pytest.mark.parametrize(("kind", "size"), SPLITS)
def test_split_is_decided_on_policies(task, twin, kind, size):
    train, test = task.split(kind, size)
    twin_train, twin_test = twin.split(kind, size)
    flags = _observed(task).duplicated
    # The test part: the twin's policy ids, original records only, in increasing order.
    np.testing.assert_array_equal(test.policy_id, twin_test.policy_id)
    assert (test.policy_id <= N).all()
    # No record of a test policy (id i or COPY_ID_OFFSET + i) in the training part.
    assert not np.isin(_policy(train.policy_id), test.policy_id).any()
    # The training part: every record of its policies, each copy right after its original.
    np.testing.assert_array_equal(_distinct(train.policy_id), twin_train.policy_id)
    copy = train.policy_id > COPY_ID_OFFSET
    rows = np.flatnonzero(copy)
    np.testing.assert_array_equal(train.policy_id[rows - 1], train.policy_id[rows] - COPY_ID_OFFSET)
    np.testing.assert_array_equal(
        np.sort(train.policy_id[copy] - COPY_ID_OFFSET),
        np.flatnonzero(flags & ~np.isin(np.arange(1, N + 1), test.policy_id)) + 1,
    )
    # Sizes: every policy once, the copies of test policies in neither part.
    test_copies = int(flags[test.policy_id - 1].sum())
    assert len(train) + len(test) == len(task.data) - test_copies
    # The claims: every claim once, as in the twin.
    assert _claims(train).equals(_claims(twin_train))
    assert _claims(test).equals(_claims(twin_test))
    # clean_data of a part is the twin's part.
    assert task.clean_data(train) == twin_train
    assert task.clean_data(test) == twin_test
    # The parts are records of task.data.
    position = pd.Index(task.data.policy_id).get_indexer(train.policy_id)
    assert (position >= 0).all()
    assert _records(task.data, position).X.equals(train.X)


def test_split_is_deterministic(task):
    for kind, size in SPLITS:
        first, second = task.split(kind, size), task.split(kind, size)
        assert first[0] == second[0]
        assert first[1] == second[1]


def test_split_parts_are_datasets_that_own_their_data(task):
    train, test = task.split()
    before = task.split()
    train.X.iloc[:, 1] = 0.0
    test.X.iloc[:, 1] = 0.0
    after = task.split()
    assert after[0] == before[0]
    assert after[1] == before[1]


# --- prefix stability (spec §13.2, §13.7) -------------------------------------------------


@pytest.mark.parametrize("defects", EACH_DEFECT)
def test_records_are_prefix_stable(defects):
    small = make_task(3, n_policies=700, dgp_seed=2, seed=9, overrides=defects).data
    large = make_task(3, n_policies=1_500, dgp_seed=2, seed=9, overrides=defects).data
    rows = np.arange(len(small))
    head = _records(large, rows)
    np.testing.assert_array_equal(head.policy_id, small.policy_id)
    assert head.X.equals(small.X)  # values, NaN and dtypes
    assert [str(t) for t in head.X.dtypes] == [str(t) for t in small.X.dtypes]
    np.testing.assert_array_equal(head.exposure, small.exposure)
    np.testing.assert_array_equal(head.claim_count, small.claim_count)
    np.testing.assert_array_equal(_start_date(head), _start_date(small))
    claims = _claims(large)
    assert claims.iloc[: len(_claims(small))].reset_index(drop=True).equals(_claims(small))
    # The next record of the large task is the original of policy 701.
    assert large.policy_id[len(small)] == 701


# --- clean_data (spec §13.8) -------------------------------------------------------------


@functools.cache
def _level_2_twin(mechanism: str | None) -> Task:
    """The twin of `test_clean_data_of_the_data_is_the_twins_data` for a mechanism (None: the
    preset's). The twins of the seven settings are the same calls up to the mechanism, so the
    four distinct ones are built once per session (each make_task costs about 0.8 s)."""
    overrides = {**ZERO_RATES, **({} if mechanism is None else {"missing_mechanism": mechanism})}
    return make_task(2, n_policies=1_000, dgp_seed=4, seed=6, overrides=overrides)


@pytest.mark.parametrize("defects", EACH_DEFECT)
def test_clean_data_of_the_data_is_the_twins_data(defects):
    task = make_task(2, n_policies=1_000, dgp_seed=4, seed=6, overrides=defects)
    twin = _level_2_twin(defects.get("missing_mechanism"))
    assert task._observed is not None
    assert twin._observed is None
    clean = task.clean_data(task.data)
    assert clean == twin.data  # every field, the claims and dates included
    assert clean.X.dtypes.equals(twin.data.X.dtypes)
    assert task.truth(clean).equals(twin.truth(twin.data))
    for kind, size in SPLITS:
        for mine, theirs in zip(task.split(kind, size), twin.split(kind, size), strict=True):
            assert task.clean_data(mine) == theirs


def test_clean_data_on_a_task_without_defects_is_the_dataset(plain):
    data = plain.data
    assert plain.clean_data(data) == data
    for kind, size in SPLITS:
        for part in plain.split(kind, size):
            assert plain.clean_data(part) == part


def test_clean_data_keeps_the_first_record_of_each_policy(task, twin, plain):
    first = int(np.argmax(_observed(task).duplicated)) + 1  # the first policy with a copy
    assert first not in (7, 12)
    ids = np.array([7, first, COPY_ID_OFFSET + first, 7, 12, first, COPY_ID_OFFSET + first])
    np.testing.assert_array_equal(_distinct(ids), [7, first, 12])
    data = task.data
    rows = pd.Index(data.policy_id).get_indexer(ids)
    resample = _records(data, rows)
    clean = task.clean_data(resample)
    np.testing.assert_array_equal(clean.policy_id, _distinct(ids))
    assert clean == twin.clean_data(_records(twin.data, _distinct(ids) - 1))
    # Without defects: the distinct policies, with the task's own values.
    resample = _records(plain.data, np.array([4, 1, 4, 0]))
    clean = plain.clean_data(resample)
    np.testing.assert_array_equal(clean.policy_id, [5, 2, 1])
    assert clean.X.equals(_records(plain.data, np.array([4, 1, 0])).X)


def test_clean_data_of_no_records_is_empty(task):
    empty = _records(task.data, np.zeros(0, dtype=np.intp))
    clean = task.clean_data(empty)
    assert len(clean) == 0
    assert list(clean.X.columns) == list(task.data.X.columns)
    assert len(_claims(clean)) == 0


def test_clean_data_shares_no_writable_memory_with_the_task(task):
    clean = task.clean_data(task.data)
    clean.X.iloc[0, 1] = -1.0
    assert task.clean_data(task.data).X.iloc[0, 1] != -1.0


# --- evaluation (spec §13.8) -------------------------------------------------------------


def _parts(task: Task) -> list[Dataset]:
    parts = [task.data]
    for kind, size in SPLITS[:2]:
        parts.extend(task.split(kind, size))
    return parts


@pytest.mark.parametrize("target", ["frequency", "severity", "pure_premium"])
def test_oracle_has_excess_zero_on_every_observed_part(task, target):
    evaluate = {
        "frequency": task.evaluate,
        "severity": task.evaluate_severity,
        "pure_premium": task.evaluate_pure_premium,
    }[target]
    oracle = Oracle(task, target=target)
    for part in _parts(task):
        report = evaluate(oracle.fit(part).predict(part), on=part)
        assert report.excess == 0.0
        assert report.score == 1.0
    assert (task.data.policy_id > COPY_ID_OFFSET).any()  # copies included


def _prediction(task: Task, on: Dataset, column: str, seed: int) -> np.ndarray:
    """A prediction that is not the truth: the truth times a log-normal factor."""
    truth = task.truth(on)[column].to_numpy()
    return truth * np.exp(0.4 * sample_stream(seed, "split", "noise").standard_normal(len(on)))


@pytest.mark.parametrize(("kind", "size"), SPLITS[:2])
def test_evaluation_of_a_test_part_is_that_of_its_clean_data(task, twin, kind, size):
    test = task.split(kind, size)[1]
    clean = task.clean_data(test)
    rate = _prediction(task, test, "lambda_true", 1)
    severity = _prediction(task, test, "mu_true", 2)
    premium = _prediction(task, test, "pp_true", 3)
    assert task.evaluate(rate, on=test) == task.evaluate(rate, on=clean)
    assert task.evaluate_severity(severity, on=test) == task.evaluate_severity(severity, on=clean)
    for power in (1.5, 1.2):
        assert task.evaluate_pure_premium(premium, on=test, power=power) == (
            task.evaluate_pure_premium(premium, on=clean, power=power)
        )
    # ... and that of the twin's test part: the defects never reach the evaluation.
    twin_test = twin.split(kind, size)[1]
    assert task.evaluate(rate, on=test) == twin.evaluate(rate, on=twin_test)
    assert task.evaluate_severity(severity, on=test) == twin.evaluate_severity(
        severity, on=twin_test
    )
    assert task.evaluate_pure_premium(premium, on=test) == twin.evaluate_pure_premium(
        premium, on=twin_test
    )
    assert task.ceilings(on=test) == twin.ceilings(on=twin_test)


def test_a_copy_row_counts_with_its_policys_clean_values(task, twin):
    data = task.data
    positions = _policy(data.policy_id) - 1
    clean = twin.data
    rate = _prediction(task, data, "lambda_true", 4)
    report = task.evaluate(rate, on=data)
    assert report.n_policies == len(data)
    assert report.n_claims == int(clean.claim_count[positions].sum())
    assert report.n_claims > int(clean.claim_count.sum())  # copies of policies with claims
    assert report.total_exposure == pytest.approx(float(clean.exposure[positions].sum()), 1e-12)
    # The same report as the clean records repeated in record order (a resample).
    resample = _records(clean, positions)
    assert report == twin.evaluate(rate, on=resample)
    severity = _prediction(task, data, "mu_true", 5)
    assert task.evaluate_severity(severity, on=data) == twin.evaluate_severity(
        severity, on=resample
    )
    premium = _prediction(task, data, "pp_true", 6)
    assert task.evaluate_pure_premium(premium, on=data) == twin.evaluate_pure_premium(
        premium, on=resample
    )


def test_truth_has_one_row_per_record_with_its_id(task, twin):
    data = task.data
    truth = task.truth(data)
    assert list(truth.columns) == ["policy_id", "lambda_true", "mu_true", "pp_true"]
    np.testing.assert_array_equal(truth["policy_id"], data.policy_id)
    twin_truth = twin.truth(twin.data).set_index("policy_id")
    expected = twin_truth.loc[_policy(data.policy_id)].reset_index(drop=True)
    assert truth.drop(columns="policy_id").equals(expected)
    assert truth.index.equals(pd.RangeIndex(len(data)))


def test_ceilings_use_the_clean_features_and_exposure(task, twin):
    test = task.split()[1]
    twin_test = twin.split()[1]
    assert task.ceilings(on=test) == twin.ceilings(on=twin_test)
    # A training part with copies: the clean values of each row's policy.
    train = task.split()[0]
    resample = _records(twin.data, _policy(train.policy_id) - 1)
    assert task.ceilings(on=train) == twin.ceilings(on=resample)


def test_baselines_fit_the_records_and_predict_the_test_part(task):
    train, test = task.split()
    for target, evaluate in (
        ("frequency", task.evaluate),
        ("severity", task.evaluate_severity),
        ("pure_premium", task.evaluate_pure_premium),
    ):
        prediction = Null(target=target).fit(train).predict(test)
        assert np.isfinite(prediction).all()
        assert (prediction > 0).all()
        assert evaluate(prediction, on=test).score <= 0.0


# --- the identity rule (spec §13.8) ------------------------------------------------------


def _replace(data: Dataset, **changes: Any) -> Dataset:
    fields = {
        "policy_id": data.policy_id,
        "X": data.X,
        "exposure": data.exposure,
        "claim_count": data.claim_count,
        "start_date": data.start_date,
    }
    fields.update(changes)
    return Dataset(**fields)


def test_identity_rule_accepts_a_cleaned_exposure(task):
    _, test = task.split()
    rate = _prediction(task, test, "lambda_true", 7)
    expected = task.evaluate(rate, on=test)
    capped = _replace(test, exposure=np.minimum(test.exposure, 1.0))
    assert (capped.exposure != test.exposure).any()
    assert task.evaluate(rate, on=capped) == expected
    halved = _replace(test, exposure=test.exposure / 2)
    assert task.evaluate(rate, on=halved) == expected
    assert task.truth(halved).equals(task.truth(test))
    assert task.clean_data(halved) == task.clean_data(test)
    assert task.ceilings(on=halved) == task.ceilings(on=test)
    # A dataset without dates and with other features is accepted too.
    bare = Dataset(
        policy_id=test.policy_id,
        X=pd.DataFrame(index=pd.RangeIndex(len(test))),
        exposure=np.ones(len(test)),
        claim_count=test.claim_count,
    )
    assert task.evaluate(rate, on=bare) == expected


def test_identity_rule_rejects_a_changed_claim_count(task):
    train, test = task.split()
    counts = test.claim_count.copy()
    counts[5] += 1
    message = (
        r"^the dataset does not belong to this task: the claim_count of 1 of its 600 records "
        r"differs from the task's \(first at index 5: policy_id \d+ has \d+, the task has \d+\); "
        r"pass a dataset of this task, with its claim counts unchanged$"
    )
    with pytest.raises(ValueError, match=message):
        task.evaluate(np.ones(len(test)), on=_replace(test, claim_count=counts))
    # A copy record with a claim count: the message notes that a copy has none.
    row = int(np.argmax(train.policy_id > COPY_ID_OFFSET))
    counts = train.claim_count.copy()
    counts[row] = 2
    message = (
        r"the claim_count of 1 of its [\d,]+ records differs from the task's \(first at index "
        rf"{row}: policy_id {train.policy_id[row]} has 2, the task has 0; a copy record has "
        r"claim_count 0\)"
    )
    with pytest.raises(ValueError, match=message):
        task.truth(_replace(train, claim_count=counts))
    # The original's clean count on a copy record is wrong too: a copy whose original has
    # claims (each copy comes right after its original in the training part).
    rows = np.flatnonzero((train.policy_id > COPY_ID_OFFSET) & (np.roll(train.claim_count, 1) > 0))
    assert rows.size > 0, "the fixture must hold a copy of a policy with claims"
    row = int(rows[0])
    counts = train.claim_count.copy()
    counts[row] = train.claim_count[row - 1]
    with pytest.raises(ValueError, match="a copy record has claim_count 0"):
        task.clean_data(_replace(train, claim_count=counts))


def test_identity_rule_rejects_unknown_ids(task):
    _, test = task.split()
    flags = _observed(task).duplicated
    without_copy = int(np.argmin(flags)) + 1
    for bad in (0, N + 1, COPY_ID_OFFSET, COPY_ID_OFFSET + without_copy, COPY_ID_OFFSET + N + 1):
        ids = test.policy_id.copy()
        ids[3] = bad
        message = (
            r"^the dataset does not belong to this task: 1 of its 600 records are unknown "
            rf"\(first at index 3: policy_id {bad}; the task has the policies 1 to 3,000 and "
            rf"{int(flags.sum()):,} copy records, policy_id 1000000000 \+ i for a policy i with "
            r"a copy\)$"
        )
        with pytest.raises(ValueError, match=message):
            task.evaluate(np.ones(len(test)), on=_replace(test, policy_id=ids))
    for bad in (-(2**63), 2**63 - 1):
        ids = test.policy_id.copy()
        ids[0] = bad
        with pytest.raises(ValueError, match="records are unknown"):
            task.truth(_replace(test, policy_id=ids))


def test_identity_rule_rejects_a_changed_start_date(task):
    train, _ = task.split()
    dates = _start_date(train).copy()
    row = int(np.argmax(train.policy_id > COPY_ID_OFFSET))
    dates[row] += np.timedelta64(1, "D")
    message = (
        r"the start_date of 1 of its [\d,]+ records differs from the task's \(first at index "
        rf"{row}: policy_id {train.policy_id[row]} has "
    )
    with pytest.raises(ValueError, match=message):
        task.ceilings(on=_replace(train, start_date=dates))


def test_a_dataset_of_another_task_is_refused(task, plain):
    other = make_task(3, n_policies=N, dgp_seed=5, seed=12, overrides=ALL_DEFECTS)
    _, test = other.split()
    with pytest.raises(ValueError, match="the dataset does not belong to this task"):
        task.evaluate(np.ones(len(test)), on=test)
    # A part of a defect task on its twin: the v0.3 rule compares the exposure.
    _, test = task.split()
    twin = make_task(3, n_policies=N, dgp_seed=5, seed=11, overrides={**ALL_DEFECTS, **ZERO_RATES})
    message = r"the exposure of \d+ of its 600 policies differs from the task's"
    with pytest.raises(ValueError, match=message):
        twin.evaluate(np.ones(len(test)), on=test)
    with pytest.raises(TypeError, match=r"Task.clean_data expects a Dataset of this task"):
        task.clean_data(test.to_frame())  # type: ignore[arg-type]


# --- the n_policies bound (spec §13.1) -----------------------------------------------------


def test_n_policies_bound_with_duplicates():
    message = (
        "n_policies must be below 1000000000 when duplicate_rate > 0 (copies get the ids "
        "1000000000 + policy_id), got 1000000000"
    )
    with _created_streams() as created:
        with pytest.raises(ValueError, match="n_policies must be below") as info:
            make_task(0, n_policies=10**9, overrides={"duplicate_rate": 0.01})
        assert str(info.value) == message
        with pytest.raises(ValueError, match=r"got 5000000000$"):
            make_task(4, n_policies=5e9)
    assert created == []  # before any stream
    # The earlier checks come first: the knobs, n_policies and the two seeds.
    with pytest.raises(ValueError, match="duplicate_rate must be in"):
        make_task(0, n_policies=10**9, overrides={"duplicate_rate": 2.0})
    with pytest.raises(ValueError, match="n_policies must be an integer >= 1, got 0"):
        make_task(0, n_policies=0, overrides={"duplicate_rate": 0.5})
    with pytest.raises(ValueError, match="dgp_seed must be in"):
        make_task(0, n_policies=10**9, dgp_seed=-1, overrides={"duplicate_rate": 0.5})
    with pytest.raises(TypeError, match="seed must be an int"):
        make_task(0, n_policies=10**9, seed=1.5, overrides={"duplicate_rate": 0.5})


# --- construction, pickling and repr (spec §13.8) ----------------------------------------


def _arguments(task: Task) -> dict[str, Any]:
    """The constructor arguments of a task, from its pickle (the world as an object)."""
    names = (
        "level",
        "seed",
        "world",
        "data",
        "lambda_true",
        "mu_true",
        "claim_amount",
        "start_day",
        "claim_offset",
        "observed",
    )
    _, values = task.__reduce__()
    arguments = dict(zip(names, values, strict=True))
    data = arguments["data"]
    arguments["world"] = task._world
    arguments["claim_policy"] = np.repeat(np.arange(len(data)), data.claim_count)
    return arguments


def _assert_same_task(a: Task, b: Task) -> None:
    assert a.data == b.data
    assert a.clean_data(a.data) == b.clean_data(b.data)
    for kind, size in SPLITS[:2]:
        for mine, theirs in zip(a.split(kind, size), b.split(kind, size), strict=True):
            assert mine == theirs
    assert a.truth(a.data).equals(b.truth(b.data))
    assert repr(a) == repr(b)
    assert a.card().to_json() == b.card().to_json()


def test_task_survives_pickle_and_copy(task):
    test = task.split()[1]
    rate = _prediction(task, test, "lambda_true", 8)
    for clone in (pickle.loads(pickle.dumps(task)), copy.deepcopy(task), copy.copy(task)):
        _assert_same_task(clone, task)
        observed = _observed(clone)
        assert observed.statistics == _observed(task).statistics
        for name in ("days", "exposure", "duplicated"):
            assert not getattr(observed, name).flags.writeable, name
        for name in ("_record_id", "_record_position"):
            assert not getattr(clone, name).flags.writeable, name
        assert clone.evaluate(rate, on=test) == task.evaluate(rate, on=test)
    assert _arguments(task)["observed"] is task._observed
    assert _arguments(make_task(0, n_policies=10))["observed"] is None


def test_constructor_keeps_read_only_copies_of_the_observed_arrays(task):
    arguments = _arguments(task)
    observed = arguments["observed"]
    writable = dataclasses.replace(
        observed,
        days=observed.days.copy(),
        exposure=observed.exposure.copy(),
        duplicated=observed.duplicated.copy(),
    )
    rebuilt = Task(**{**arguments, "observed": writable})
    _assert_same_task(rebuilt, task)
    for name in ("days", "exposure", "duplicated"):
        assert getattr(writable, name).flags.writeable, name
        mine = getattr(_observed(rebuilt), name)
        assert not mine.flags.writeable, name
        assert not np.shares_memory(mine, getattr(writable, name)), name


def _broken(observed: Observed, change: str) -> Any:
    if change == "rows":
        return dataclasses.replace(observed, X=observed.X.iloc[:-1])
    if change == "columns":
        return dataclasses.replace(observed, X=observed.X[observed.X.columns[::-1]])
    if change == "days_dtype":
        return dataclasses.replace(observed, days=observed.days.astype(np.int32))
    if change == "days_below":
        return dataclasses.replace(observed, days=observed.days - 1)
    if change == "days_above":
        return dataclasses.replace(observed, days=np.full_like(observed.days, 449))
    if change == "exposure":
        return dataclasses.replace(observed, exposure=observed.exposure + 1e-9)
    if change == "duplicated_dtype":
        return dataclasses.replace(observed, duplicated=observed.duplicated.astype(np.int8))
    if change == "duplicated_shape":
        return dataclasses.replace(observed, duplicated=observed.duplicated[:-1])
    if change == "statistics":
        statistics = dataclasses.replace(observed.statistics, n_copies=0)
        return dataclasses.replace(observed, statistics=statistics)
    assert change == "type"
    return observed.X


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        ("rows", ValueError, "observed.X must have the 3,000 rows of the policies, got 2,999"),
        ("columns", ValueError, "observed.X must have the columns of the clean X in their order"),
        ("days_dtype", ValueError, r"observed.days must be int64 of shape \(3000,\)"),
        ("days_below", ValueError, "observed.days must lie between the clean days at risk D"),
        ("days_above", ValueError, "observed.days must lie between the clean days at risk D"),
        ("exposure", ValueError, "observed.exposure must equal observed.days / 365"),
        ("duplicated_dtype", ValueError, r"observed.duplicated must be bool of shape \(3000,\)"),
        ("duplicated_shape", ValueError, r"observed.duplicated must be bool of shape \(3000,\)"),
        ("statistics", ValueError, "observed.statistics must count the records of observed"),
        ("type", TypeError, "observed must be an insbench.corruption.Observed or None"),
    ],
)
def test_constructor_checks_the_observed_records(task, change, error, message):
    arguments = _arguments(task)
    arguments["observed"] = _broken(arguments["observed"], change)
    with pytest.raises(error, match=message):
        Task(**arguments)


def test_constructor_requires_observed_records_exactly_for_defect_tasks(task, plain):
    message = "observed must be given iff a defect knob"
    with pytest.raises(ValueError, match=message):
        Task(**{**_arguments(task), "observed": None})
    with pytest.raises(ValueError, match=message):
        Task(**{**_arguments(plain), "observed": task._observed})


def test_repr_adds_one_line_on_defect_tasks(task, plain):
    statistics = _observed(task).statistics
    lines = repr(task).splitlines()
    assert lines[2].startswith("  data: ")
    assert statistics.missing is not None
    assert statistics.errors is not None
    assert statistics.exposure is not None
    wrong = sum(sum(forms.values()) for forms in statistics.errors.changed_cells.values())
    artefacts = statistics.exposure.full_term + statistics.exposure.overlap
    assert lines[3] == (
        f"  defects: {statistics.n_rows:,} records ({statistics.n_copies:,} copies), "
        f"{statistics.missing.cells:,} missing cells, {wrong:,} wrong cells, "
        f"{artefacts:,} exposure artefacts"
    )
    assert statistics.n_rows == len(task.data)
    # The data line describes the clean portfolio.
    twin = make_task(3, n_policies=N, dgp_seed=5, seed=11, overrides={**ALL_DEFECTS, **ZERO_RATES})
    assert lines[2] == repr(twin).splitlines()[2]
    assert "defects" not in repr(plain)
    one = make_task(0, n_policies=2_000, dgp_seed=1, seed=1, overrides={"duplicate_rate": 0.01})
    assert (
        repr(one)
        .splitlines()[3]
        .endswith("copies), 0 missing cells, 0 wrong cells, 0 exposure artefacts")
    )


# --- level 4 (spec §13.10) ---------------------------------------------------------------


def test_level_4_end_to_end():
    task = make_task(4, n_policies=2_000, dgp_seed=5, seed=7)
    knobs = task.knobs
    assert all(knobs[name] > 0 for name in DEFECT_KNOBS)
    assert task.level == 4
    assert repr(task).startswith("Task(level=4 'real_life', n_policies=2,000")
    assert "\n  defects: " in repr(task)
    data = task.data
    assert len(data) > task.n_policies
    assert data.X.isna().any().any()
    train, test = task.split()
    past, future = task.split("out_of_time")
    for part in (train, test, past, future):
        for target, evaluate in (
            ("frequency", task.evaluate),
            ("severity", task.evaluate_severity),
            ("pure_premium", task.evaluate_pure_premium),
        ):
            assert evaluate(Oracle(task, target=target).predict(part), on=part).score == 1.0
    prediction = Null().fit(train).predict(test)
    assert task.evaluate(prediction, on=test).score <= 0.0
    ceilings = task.ceilings(on=test)
    assert 0.0 < ceilings.additive <= 1.0
    card = json.loads(task.card().to_json())  # the card does not crash on a defect task
    assert card["knobs"]["missing_rate"] == knobs["missing_rate"]
    twin = make_task(4, n_policies=2_000, dgp_seed=5, seed=7, overrides=ZERO_RATES)
    assert task.clean_data(data) == twin.data
