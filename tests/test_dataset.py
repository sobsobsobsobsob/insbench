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


# --- start_date (spec §12.9) -----------------------------------------------------------

DAYS = np.array(["2021-01-01", "2023-06-30", "2025-12-31"], dtype="datetime64[D]")


@pytest.mark.parametrize(
    "start_date",
    [
        DAYS,
        DAYS.astype("datetime64[s]"),
        DAYS.astype("datetime64[ns]"),
        DAYS.astype("datetime64[m]"),
        DAYS.astype("datetime64[h]"),
        pd.Series(DAYS.astype("datetime64[ns]")),
        pd.Series(DAYS.astype("datetime64[s]"), index=[7, 8, 9]),  # the index is not used
        pd.DatetimeIndex(DAYS.astype("datetime64[ns]")),
        list(DAYS),
        tuple(DAYS.astype("datetime64[s]")),
        np.array(DAYS.astype("datetime64[2h]")),  # a unit with a multiplier
    ],
)
def test_start_date_of_any_unit_is_stored_as_days(start_date):
    data = _data(start_date=start_date)
    assert data.start_date is not None
    assert data.start_date.dtype == np.dtype("datetime64[D]")
    assert np.array_equal(data.start_date, DAYS)


def test_coarse_units_stand_for_their_first_day():
    weeks = _data(start_date=np.array([0, 1, 2], dtype="datetime64[W]"))
    months = _data(start_date=np.array(["2024-02", "2024-03", "2025-12"], dtype="datetime64[M]"))
    years = _data(start_date=np.array(["2021", "2022", "2023"], dtype="datetime64[Y]"))
    assert weeks.start_date is not None
    assert months.start_date is not None
    assert years.start_date is not None
    assert [str(day) for day in weeks.start_date] == ["1970-01-01", "1970-01-08", "1970-01-15"]
    assert [str(day) for day in months.start_date] == ["2024-02-01", "2024-03-01", "2025-12-01"]
    assert [str(day) for day in years.start_date] == ["2021-01-01", "2022-01-01", "2023-01-01"]


def test_start_date_is_a_read_only_view_and_the_input_keeps_its_flags():
    days = DAYS.copy()
    data = _data(start_date=days)
    assert data.start_date is not None
    assert not data.start_date.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        data.start_date[0] = np.datetime64("2022-01-01")
    assert days.flags.writeable
    assert np.shares_memory(data.start_date, days)  # no copy when it is already datetime64[D]
    converted = DAYS.astype("datetime64[s]")
    other = _data(start_date=converted)
    assert other.start_date is not None
    assert not np.shares_memory(other.start_date, converted)


def test_start_date_none_is_the_default():
    assert _data().start_date is None
    assert _data(start_date=None) == _data()


@pytest.mark.parametrize(
    ("start_date", "error", "message"),
    [
        (
            ["2021-01-01", "2021-01-02", "2021-01-03"],
            TypeError,
            "start_date must be of a datetime64",
        ),
        (np.array([0, 1, 2]), TypeError, "start_date must be of a datetime64 dtype, got dtype int"),
        (
            np.array(DAYS, dtype=object),
            TypeError,
            "start_date must be of a datetime64 dtype, got dtype object",
        ),
        (
            pd.Series(DAYS.astype("datetime64[ns]")).dt.tz_localize("UTC"),
            TypeError,
            "start_date must be time-zone naive",
        ),
        (
            pd.DatetimeIndex(DAYS.astype("datetime64[ns]")).tz_localize("Europe/Paris"),
            TypeError,
            "start_date must be time-zone naive",
        ),
        (DAYS.reshape(1, 3), ValueError, "start_date must be one-dimensional"),
        (DAYS[:2], ValueError, "start_date has length 2 but policy_id has 3 entries"),
        (
            np.array(["2021-01-01", "NaT", "2021-01-03"], dtype="datetime64[D]"),
            ValueError,
            "start_date must not contain NaT, found at index 1",
        ),
        (
            np.array(["2021-01-01T00", "2021-01-02T12", "2021-01-03T00"], dtype="datetime64[h]"),
            ValueError,
            r"start_date must be whole days \(midnight\), got 2021-01-02T12 at index 1",
        ),
        (
            DAYS.astype("datetime64[ns]") + np.timedelta64(1, "ns"),
            ValueError,
            "start_date must be whole days",
        ),
        (
            np.array([0, 1, 2 * 10**14], dtype="datetime64[D]"),
            ValueError,
            "start_date has dates that datetime64.s. cannot represent",
        ),
    ],
)
def test_invalid_start_dates_are_rejected(start_date, error, message):
    with pytest.raises(error, match=message):
        _data(start_date=start_date)


def test_start_date_is_a_reserved_column_of_x():
    x = pd.DataFrame({"driver_age": [23, 41, 67], "start_date": DAYS})
    with pytest.raises(ValueError, match="features only, but it has the columns start_date"):
        _data(X=x)


def test_to_frame_appends_start_date_as_seconds():
    data = _data(start_date=DAYS)
    frame = data.to_frame()
    assert list(frame.columns) == [
        "policy_id",
        "driver_age",
        "fuel",
        "exposure",
        "claim_count",
        "start_date",
    ]
    assert frame["start_date"].dtype == np.dtype("datetime64[s]")
    assert np.array_equal(frame["start_date"].to_numpy(), DAYS.astype("datetime64[s]"))
    frame.loc[0, "start_date"] = pd.Timestamp("2030-01-01")  # an independent copy
    assert data.start_date is not None
    assert data.start_date[0] == DAYS[0]
    # Without dates the table is that of v0.2.
    assert list(_data().to_frame().columns)[-1] == "claim_count"


def test_equality_compares_the_start_dates():
    assert _data(start_date=DAYS) == _data(start_date=DAYS.astype("datetime64[ns]"))
    assert _data(start_date=DAYS) != _data()  # a dataset with dates differs from one without
    assert _data() != _data(start_date=DAYS)
    later = DAYS + np.timedelta64(1, "D")
    assert _data(start_date=DAYS) != _data(start_date=later)


@pytest.mark.parametrize(
    "clone", [copy.copy, copy.deepcopy, lambda d: pickle.loads(pickle.dumps(d))]
)
def test_copies_carry_the_start_dates(clone):
    data = _data(start_date=DAYS)
    other = clone(data)
    assert other == data
    assert other.start_date is not None
    assert not other.start_date.flags.writeable


def test_an_empty_dataset_may_have_empty_dates():
    data = Dataset(
        policy_id=np.array([], dtype=np.int64),
        X=pd.DataFrame(index=pd.RangeIndex(0)),
        exposure=np.array([]),
        claim_count=np.array([], dtype=np.int64),
        start_date=np.array([], dtype="datetime64[ns]"),
    )
    assert data.start_date is not None
    assert data.start_date.dtype == np.dtype("datetime64[D]")
    assert data.to_frame().shape == (0, 4)


def test_observed_records_of_a_defect_task_are_valid_datasets():
    # Spec §13.8: Dataset is unchanged by v0.4. It accepts the records of a defect task: a
    # recorded exposure above 1 (up to 448 / 365) with a claim in the recorded period, copy
    # ids above 1,000,000,000 without claim rows, NaN in X and float64 integer columns.
    claims = pd.DataFrame(
        {
            "policy_id": [2],
            "claim_id": [1],
            "amount": [800.0],
            "claim_date": np.array(["2024-12-31"], dtype="datetime64[D]"),
        }
    )
    data = _data(
        policy_id=np.array([1, 2, 1_000_000_002, 3]),
        X=pd.DataFrame({"driver_age": [23, 41, 41, 67], "bonus_malus": [50.0, np.nan, np.nan, 90]}),
        exposure=np.array([1.0, 448 / 365, 448 / 365, 0.25]),
        claim_count=np.array([0, 1, 0, 0]),
        claims=claims,
        start_date=np.array(["2024-01-01", "2024-01-01", "2024-01-01", "2025-03-01"], "M8[D]"),
    )
    assert len(data) == 4
    assert data.X["bonus_malus"].isna().sum() == 2
    assert data.to_frame()["exposure"].max() == 448 / 365
    # The claim lies on day 365 of the policy: inside the recorded 448 days, outside 365.
    with pytest.raises(ValueError, match="every claim_date must lie in the period"):
        _data(
            policy_id=np.array([1, 2, 3]),
            exposure=np.array([1.0, 1.0, 0.25]),
            claim_count=np.array([0, 1, 0]),
            claims=claims,
            start_date=np.array(["2024-01-01", "2024-01-01", "2025-03-01"], "M8[D]"),
        )
