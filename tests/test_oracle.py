"""Tests of the oracle: its argument checks and its lookup of the truth by policy_id.

The oracle needs only the core dependencies, so nothing here is skipped.
"""

import numpy as np
import pytest

from insbench import Dataset, Task, make_task
from insbench.baselines import Oracle
from insbench.rng import sample_stream

N = 2_000


@pytest.fixture(scope="module")
def task() -> Task:
    return make_task(0, n_policies=N)


@pytest.fixture(scope="module")
def foreign() -> Dataset:
    """The test part of another task with the same policy_ids but other policies."""
    return make_task(0, n_policies=N, seed=12).split()[1]


def test_the_oracle_needs_a_task(task: Task) -> None:
    with pytest.raises(
        TypeError, match="Oracle needs the Task whose truth it returns, got Dataset"
    ):
        Oracle(task.data)  # type: ignore[arg-type]


def test_fit_and_predict_accept_only_datasets(task: Task) -> None:
    _, test = task.split()
    oracle = Oracle(task)
    with pytest.raises(TypeError, match=r"Oracle\.fit expects an insbench Dataset.*DataFrame"):
        oracle.fit(test.to_frame())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"Oracle\.predict expects an insbench Dataset.*DataFrame"):
        oracle.predict(test.to_frame())  # type: ignore[arg-type]


def test_a_dataset_of_another_task_is_refused(task: Task, foreign: Dataset) -> None:
    oracle = Oracle(task)
    with pytest.raises(ValueError, match="the dataset does not belong to this task"):
        oracle.fit(foreign)
    with pytest.raises(ValueError, match="the dataset does not belong to this task"):
        oracle.predict(foreign)


def test_fit_returns_the_oracle_itself(task: Task) -> None:
    train, _ = task.split()
    oracle = Oracle(task)
    assert oracle.fit(train) is oracle
    assert repr(oracle) == "Oracle()"


def test_predictions_follow_the_order_of_the_dataset(task: Task) -> None:
    _, test = task.split()
    order = sample_stream(0, "split", "oracle").permutation(len(test))
    shuffled = Dataset(
        test.policy_id[order],
        test.X.iloc[order].reset_index(drop=True),
        test.exposure[order],
        test.claim_count[order],
    )
    oracle = Oracle(task)
    prediction = oracle.predict(shuffled)
    assert prediction.dtype == np.float64
    np.testing.assert_array_equal(prediction, task.truth(shuffled)["lambda_true"].to_numpy())
    np.testing.assert_array_equal(prediction, oracle.predict(test)[order])
    # The order is not the identity, so the check above has something to check.
    assert not np.array_equal(order, np.arange(len(test)))


# --- targets (spec §10.8) -------------------------------------------------------------

TRUTH_COLUMNS = {"frequency": "lambda_true", "severity": "mu_true", "pure_premium": "pp_true"}


@pytest.mark.parametrize("target", list(TRUTH_COLUMNS))
def test_the_oracle_returns_the_truth_of_its_target(task: Task, target: str) -> None:
    _, test = task.split()
    oracle = Oracle(task, target=target)
    assert oracle.target == target
    assert oracle.fit(test) is oracle
    prediction = oracle.predict(test)
    assert prediction.dtype == np.float64
    np.testing.assert_array_equal(prediction, task.truth(test)[TRUTH_COLUMNS[target]].to_numpy())


def test_the_oracle_scores_one_on_every_target(task: Task) -> None:
    _, test = task.split()
    for target, evaluate in (
        ("frequency", task.evaluate),
        ("severity", task.evaluate_severity),
        ("pure_premium", task.evaluate_pure_premium),
    ):
        report = evaluate(Oracle(task, target=target).predict(test), on=test)
        assert report.target == target
        assert report.excess == 0.0
        assert report.score == 1.0


def test_the_frequency_oracle_is_unchanged(task: Task) -> None:
    _, test = task.split()
    assert repr(Oracle(task)) == repr(Oracle(task, target="frequency")) == "Oracle()"
    assert Oracle(task).target == "frequency"
    np.testing.assert_array_equal(
        Oracle(task).predict(test), Oracle(task, target="frequency").predict(test)
    )
    assert repr(Oracle(task, target="severity")) == "Oracle(target='severity')"
    assert repr(Oracle(task, target="pure_premium")) == "Oracle(target='pure_premium')"


@pytest.mark.parametrize("target", list(TRUTH_COLUMNS))
def test_the_oracle_scores_one_on_observed_records_copies_included(target: str) -> None:
    # Spec §13.8: on a defect task the oracle looks the clean truth up by record id, a copy
    # getting its policy's, so it scores 1 on every observed part.
    task = make_task(
        0,
        n_policies=N,
        seed=3,
        overrides={"duplicate_rate": 0.2, "missing_rate": 0.1, "exposure_error_rate": 0.2},
    )
    evaluate = {
        "frequency": task.evaluate,
        "severity": task.evaluate_severity,
        "pure_premium": task.evaluate_pure_premium,
    }[target]
    oracle = Oracle(task, target=target)
    train, test = task.split()
    copies = train.policy_id > 10**9
    assert copies.any()
    prediction = oracle.fit(train).predict(train)
    rows = np.flatnonzero(copies)
    np.testing.assert_array_equal(prediction[rows], prediction[rows - 1])  # copy = original
    for part in (task.data, train, test, *task.split("out_of_time")):
        report = evaluate(oracle.predict(part), on=part)
        assert report.excess == 0.0
        assert report.score == 1.0


def test_the_oracle_validates_its_target(task: Task) -> None:
    with pytest.raises(TypeError, match=r"Oracle: target must be a str, one of .* got None"):
        Oracle(task, target=None)  # type: ignore[arg-type]
    with pytest.raises(
        ValueError,
        match=r"Oracle: target must be one of .* got 'sev' \(did you mean 'severity'\?\)",
    ):
        Oracle(task, target="sev")
    with pytest.raises(TypeError, match="positional"):
        Oracle(task, "severity")  # type: ignore[misc]
    with pytest.raises(TypeError, match="Oracle needs the Task"):
        Oracle(task.data, target="severity")  # type: ignore[arg-type]
