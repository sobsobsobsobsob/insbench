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
