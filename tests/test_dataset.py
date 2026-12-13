"""Tests of insbench.task.Dataset: validation, immutability, to_frame, equality."""

import copy
import pickle

import numpy as np
import pandas as pd
import pytest

from insbench import Dataset


def _data(**changes: object) -> Dataset:
    fields: dict[str, object] = {
        "policy_id": np.array([1, 2, 3]),
        "X": pd.DataFrame({"driver_age": [23, 41, 67], "fuel": ["petrol", "diesel", "petrol"]}),
        "exposure": np.array([1.0, 0.5, 0.25]),
        "claim_count": np.array([0, 1, 0]),
    }
    fields.update(changes)
    return Dataset(**fields)  # type: ignore[arg-type]


def test_fields_are_stored_with_their_dtypes():
    data = _data(
        policy_id=np.array([1, 2, 3], dtype=np.int32),
        exposure=np.array([1, 1, 1], dtype=np.int16),
        claim_count=np.array([0, 1, 0], dtype=np.uint8),
    )
    assert data.policy_id.dtype == np.int64
    assert data.exposure.dtype == np.float64
    assert data.claim_count.dtype == np.int64
    assert data.claims is None
    assert len(data) == 3


def test_arrays_are_read_only_views_and_the_inputs_keep_their_flags():
    policy_id = np.array([1, 2, 3], dtype=np.int64)
    exposure = np.array([1.0, 0.5, 0.25])
    data = _data(policy_id=policy_id, exposure=exposure)
    for array in (data.policy_id, data.exposure, data.claim_count):
        assert not array.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 1
    assert policy_id.flags.writeable
    assert exposure.flags.writeable
    # no copy when the dtype is already right
    assert np.shares_memory(data.policy_id, policy_id)
    assert np.shares_memory(data.exposure, exposure)


def test_fields_cannot_be_reassigned():
    data = _data()
    with pytest.raises(AttributeError):
        data.exposure = np.ones(3)  # type: ignore[misc]


def test_lists_and_series_are_accepted():
    data = _data(policy_id=[1, 2, 3], exposure=pd.Series([1.0, 0.5, 0.25]), claim_count=(0, 1, 0))
    assert data.exposure.tolist() == [1.0, 0.5, 0.25]
    assert data.claim_count.tolist() == [0, 1, 0]


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"X": np.zeros((3, 1))}, TypeError, "X must be a pandas DataFrame"),
        ({"X": pd.DataFrame({"a": [1, 2]})}, ValueError, "X has 2 rows but policy_id has 3"),
        (
            {"X": pd.DataFrame([[1, 2], [3, 4], [5, 6]], columns=["a", "a"])},
            ValueError,
            "duplicate column names: a",
        ),
        (
            {"X": pd.DataFrame({"a": [1, 2, 3], "lambda_true": [0.1, 0.1, 0.1]})},
            ValueError,
            "features only, but it has the columns lambda_true",
        ),
        (
            {"X": pd.DataFrame({"exposure": [1.0, 1.0, 1.0]})},
            ValueError,
            "the columns exposure",
        ),
        ({"policy_id": np.array([1.0, 2.0, 3.0])}, TypeError, "policy_id must be an array of int"),
        ({"policy_id": "abc"}, TypeError, "policy_id must be a one-dimensional numpy array"),
        ({"policy_id": np.array([[1, 2, 3]])}, ValueError, "policy_id must be one-dimensional"),
        ({"exposure": np.array(["a", "b", "c"])}, TypeError, "exposure must be an array of real"),
        ({"exposure": np.array([1.0, 0.5])}, ValueError, "exposure has length 2"),
        (
            {"exposure": np.array([1.0, 0.0, np.nan])},
            ValueError,
            r"exposure must be finite and strictly positive: 2 of 3 values are not "
            r"\(first at index 1: 0.0\)",
        ),
        (
            {"claim_count": np.array([0.0, 1.0, 0.0])},
            TypeError,
            "claim_count must be an array of integers, got dtype float64",
        ),
        ({"claim_count": np.array([0, 1])}, ValueError, "claim_count has length 2"),
        (
            {"claim_count": np.array([0, -1, 0])},
            ValueError,
            r"claim_count must be non-negative: 1 of 3 values are not \(first at index 1: -1\)",
        ),
        (
            {"claim_count": np.array([0, 2**63, 0], dtype=np.uint64)},
            ValueError,
            "do not fit into int64",
        ),
        ({"claims": [1, 2]}, TypeError, "claims must be a pandas DataFrame or None"),
    ],
)
def test_invalid_fields_are_rejected(changes, error, message):
    with pytest.raises(error, match=message):
        _data(**changes)


def test_repr_is_short_and_has_no_truth():
    text = repr(_data())
    assert text == "Dataset(n_policies=3, n_features=2, total_exposure=1.75, n_claims=1)"


def test_to_frame_is_the_policies_table():
    data = _data(X=pd.DataFrame({"driver_age": [23, 41, 67]}, index=[10, 11, 12]))
    frame = data.to_frame()
    assert list(frame.columns) == ["policy_id", "driver_age", "exposure", "claim_count"]
    assert frame.index.equals(pd.RangeIndex(3))
    assert frame["policy_id"].dtype == np.int64
    assert frame["exposure"].dtype == np.float64
    assert frame["claim_count"].dtype == np.int64
    assert frame["policy_id"].tolist() == [1, 2, 3]
    # an independent copy
    frame.loc[0, "exposure"] = 9.0
    frame.loc[0, "driver_age"] = 99
    assert data.exposure[0] == 1.0
    assert data.X["driver_age"].iloc[0] == 23
    # the index of X is left alone
    assert list(data.X.index) == [10, 11, 12]


def test_equality_compares_all_fields():
    assert _data() == _data()
    assert _data() != _data(claim_count=np.array([0, 0, 0]))
    assert _data() != _data(exposure=np.array([1.0, 0.5, 0.5]))
    assert _data() != _data(policy_id=np.array([1, 2, 4]))
    assert _data() != _data(X=pd.DataFrame({"driver_age": [23, 41, 68]}))
    claims = pd.DataFrame({"policy_id": [2], "claim_id": [1], "amount": [1000.0]})
    assert _data() != _data(claims=claims)
    assert _data(claims=claims) == _data(claims=claims.copy())
    assert _data().__eq__("a dataset") is NotImplemented
    with pytest.raises(TypeError):
        hash(_data())


@pytest.mark.parametrize(
    "clone", [copy.copy, copy.deepcopy, lambda d: pickle.loads(pickle.dumps(d))]
)
def test_copies_are_equal_and_read_only(clone):
    data = _data()
    other = clone(data)
    assert other == data
    assert not other.exposure.flags.writeable
    assert not other.claim_count.flags.writeable


def test_an_empty_dataset_is_allowed():
    data = Dataset(
        policy_id=np.array([], dtype=np.int64),
        X=pd.DataFrame(index=pd.RangeIndex(0)),
        exposure=np.array([]),
        claim_count=np.array([], dtype=np.int64),
    )
    assert len(data) == 0
    assert data.to_frame().shape == (0, 3)
