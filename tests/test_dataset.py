"""Tests of insbench.Dataset: validation, immutability, to_frame, from_frame, equality.

Also the unlabelled dataset of spec §14.10.2 (B5, D-175): a dataset without claim counts
works where no label is needed and is refused, with one message, where one is.
"""

import copy
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import insbench.baselines
import insbench.baselines.recovery
from insbench import Dataset, make_task
from insbench.suite._files import EXACT_FLOATS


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


# --- unlabelled datasets (spec §14.10.2, B5) --------------------------------------------------


def _b5(subject: str) -> str:
    """The message of a callable that needs claim counts, as a regular expression."""
    return re.escape(f"{subject} needs claim counts; this dataset has none (an unlabelled part)")


def _unlabelled(data: Dataset) -> Dataset:
    return Dataset(data.policy_id, data.X, data.exposure, None, start_date=data.start_date)


def test_an_unlabelled_dataset_keeps_everything_but_the_labels():
    data = _data(start_date=np.array(["2024-01-01", "2024-02-01", "2024-03-01"], "M8[D]"))
    unlabelled = _unlabelled(data)
    assert unlabelled.claim_count is None
    assert unlabelled.claims is None
    assert len(unlabelled) == 3
    assert unlabelled.X.equals(data.X)
    np.testing.assert_array_equal(unlabelled.exposure, data.exposure)
    np.testing.assert_array_equal(unlabelled.policy_id, data.policy_id)
    np.testing.assert_array_equal(unlabelled.start_date, data.start_date)
    assert repr(unlabelled) == (
        "Dataset(n_policies=3, n_features=2, total_exposure=1.75, claim_count=None)"
    )
    frame = unlabelled.to_frame()
    assert "claim_count" not in frame.columns
    assert list(frame.columns) == ["policy_id", "driver_age", "fuel", "exposure", "start_date"]
    assert frame.drop(columns=[]).equals(data.to_frame().drop(columns="claim_count"))


def test_claim_count_has_no_default():
    with pytest.raises(TypeError, match="claim_count"):
        Dataset(np.array([1]), pd.DataFrame({"a": [1]}), np.array([1.0]))  # type: ignore[call-arg]


def test_an_unlabelled_dataset_has_no_claims():
    claims = pd.DataFrame({"policy_id": [2], "claim_id": [1], "amount": [1000.0]})
    message = re.escape(
        "claims must be None when claim_count is None (an unlabelled part has no claims)"
    )
    with pytest.raises(ValueError, match=message):
        _data(claim_count=None, claims=claims)
    # also an empty claims table
    with pytest.raises(ValueError, match=message):
        _data(claim_count=None, claims=claims.iloc[:0])


def test_equality_of_unlabelled_datasets():
    assert _data(claim_count=None) == _data(claim_count=None)  # two None counts are equal
    assert _data(claim_count=None) != _data()
    assert _data() != _data(claim_count=None)
    assert _data(claim_count=None) != _data(claim_count=None, exposure=np.array([1.0, 0.5, 0.5]))


@pytest.mark.parametrize(
    "clone", [copy.copy, copy.deepcopy, lambda d: pickle.loads(pickle.dumps(d))]
)
def test_copies_of_an_unlabelled_dataset_are_equal(clone):
    data = _data(claim_count=None)
    other = clone(data)
    assert other == data
    assert other.claim_count is None
    assert not other.exposure.flags.writeable


@pytest.fixture(scope="module", params=[0, 4])
def labelled_task(request: pytest.FixtureRequest):
    return make_task(request.param, n_policies=2_000, dgp_seed=0, seed=0)


def test_truth_and_clean_data_work_on_an_unlabelled_part(labelled_task):
    task = labelled_task
    _, test = task.split()
    unlabelled = _unlabelled(test)
    pd.testing.assert_frame_equal(task.truth(unlabelled), task.truth(test))
    clean = task.clean_data(unlabelled)
    assert clean.claim_count is None
    assert clean.claims is None
    assert clean == _unlabelled(task.clean_data(test))
    # the identity rule still compares the exposure (and the ids) without the counts
    if task.level < 4:
        shifted = Dataset(test.policy_id, test.X, test.exposure * 0.5, None)
        with pytest.raises(ValueError, match="exposure"):
            task.truth(shifted)
    stranger = Dataset(test.policy_id + 10**6, test.X, test.exposure, None)
    with pytest.raises(ValueError, match="policy_id"):
        task.truth(stranger)


def test_scoring_needs_the_labels(labelled_task):
    task = labelled_task
    _, test = task.split()
    unlabelled = _unlabelled(test)
    truth = task.truth(test)
    for method, column in (
        ("evaluate", "lambda_true"),
        ("evaluate_severity", "mu_true"),
        ("evaluate_pure_premium", "pp_true"),
    ):
        with pytest.raises(ValueError, match=_b5(f"Task.{method}")):
            getattr(task, method)(truth[column], on=unlabelled)
        # the label check comes right after the type check, before any other
        with pytest.raises(ValueError, match=_b5(f"Task.{method}")):
            getattr(task, method)([0.1], on=unlabelled)
        with pytest.raises(TypeError, match="as `on`"):
            getattr(task, method)(truth[column], on=test.to_frame())
    with pytest.raises(ValueError, match=_b5("Task.ceilings")):
        task.ceilings(on=unlabelled)
    stranger = Dataset(test.policy_id + 10**6, test.X, test.exposure, None)
    with pytest.raises(ValueError, match=_b5("Task.evaluate")):
        task.evaluate(truth["lambda_true"], on=stranger)


def test_coefficient_recovery_needs_the_labels(monkeypatch):
    # The parts of Task.split always have counts; the check guards the path all the same.
    pytest.importorskip("statsmodels")
    task = make_task(0, n_policies=500, dgp_seed=0, seed=0)
    train, test = task.split()
    monkeypatch.setattr(type(task), "split", lambda self: (_unlabelled(train), test))
    with pytest.raises(ValueError, match=_b5("coefficient_recovery")):
        insbench.baselines.recovery.coefficient_recovery(task)


# --- Dataset.from_frame (spec §14.10.2) ---------------------------------------------------------


def test_from_frame_is_the_inverse_of_to_frame():
    claims = pd.DataFrame({"policy_id": [2], "claim_id": [1], "amount": [1000.0]})
    data = _data(claims=claims)
    assert Dataset.from_frame(data.to_frame(), claims=claims) == data
    dated = _data(start_date=np.array(["2024-01-01", "2024-02-01", "2024-03-01"], "M8[D]"))
    assert Dataset.from_frame(dated.to_frame()) == dated
    unlabelled = Dataset.from_frame(data.to_frame().drop(columns="claim_count"))
    assert unlabelled == _data(claim_count=None)


def test_from_frame_takes_the_rows_by_position_and_copies():
    frame = _data().to_frame()
    frame.index = [7, 3, 5]
    data = Dataset.from_frame(frame)
    assert data == _data()
    assert data.X.index.equals(pd.RangeIndex(3))
    frame.loc[7, "driver_age"] = 99
    frame.loc[7, "exposure"] = 9.0
    assert data.X["driver_age"].iloc[0] == 23
    assert data.exposure[0] == 1.0


def test_from_frame_takes_the_features_in_frame_order():
    frame = pd.DataFrame(
        {
            "fuel": ["petrol"],
            "exposure": [1.0],
            "start_date": ["2024-05-17"],
            "policy_id": [1],
            "driver_age": [23],
        }
    )
    data = Dataset.from_frame(frame)
    assert list(data.X.columns) == ["fuel", "driver_age"]
    assert data.claim_count is None
    assert data.start_date is not None
    assert data.start_date.tolist() == [np.datetime64("2024-05-17", "D").item()]


@pytest.mark.parametrize(
    ("frame", "error", "message"),
    [
        (np.zeros((2, 2)), TypeError, "frame must be a pandas DataFrame, got ndarray"),
        (
            pd.DataFrame({"exposure": [1.0]}),
            ValueError,
            "the frame has no column 'policy_id'; Dataset.from_frame needs policy_id and exposure",
        ),
        (
            pd.DataFrame({"policy_id": [1]}),
            ValueError,
            "the frame has no column 'exposure'; Dataset.from_frame needs policy_id and exposure",
        ),
        (
            pd.DataFrame([[1, 1.0, 2, 3]], columns=["policy_id", "exposure", "a", "a"]),
            ValueError,
            "the frame has duplicate column names: a",
        ),
        (
            pd.DataFrame({"policy_id": [1], "exposure": [0.0]}),
            ValueError,
            "exposure",  # a rule of the constructor
        ),
    ],
)
def test_from_frame_rejects_a_frame(frame, error, message):
    with pytest.raises(error, match=re.escape(message)):
        Dataset.from_frame(frame)


def test_from_frame_needs_counts_for_claims():
    claims = pd.DataFrame({"policy_id": [2], "claim_id": [1], "amount": [1000.0]})
    frame = _data().to_frame().drop(columns="claim_count")
    with pytest.raises(ValueError, match="claims must be None when claim_count is None"):
        Dataset.from_frame(frame, claims=claims)


@pytest.mark.parametrize(
    ("dates", "row", "shown"),
    [
        (["2024-01-01", "2024-1-02"], 1, "'2024-1-02'"),
        (["2024-02-30", "2024-01-01"], 0, "'2024-02-30'"),  # no such day
        (["2024-01-01", None], 1, "None"),
        (["2024-01-01", np.nan], 1, "nan"),
        (["2024-01-01T00:00:00", "2024-01-01"], 0, "'2024-01-01T00:00:00'"),
        (["2024-01-01", 20240101], 1, "20240101"),
        ([" 2024-01-01", "2024-01-01"], 0, "' 2024-01-01'"),
    ],
)
def test_from_frame_parses_text_dates_strictly(dates, row, shown):
    frame = pd.DataFrame(
        {"policy_id": [1, 2], "exposure": [1.0, 1.0], "start_date": pd.Series(dates, dtype=object)}
    )
    message = f"start_date must hold dates YYYY-MM-DD; row {row} holds {shown}"
    with pytest.raises(ValueError, match=re.escape(message)):
        Dataset.from_frame(frame)


@pytest.mark.parametrize("dtype", [object, "string"])
def test_from_frame_parses_text_dates(dtype):
    frame = pd.DataFrame(
        {
            "policy_id": [1, 2],
            "exposure": [1.0, 1.0],
            "start_date": pd.Series(["2024-02-29", "2025-12-31"], dtype=dtype),
        }
    )
    data = Dataset.from_frame(frame)
    assert data.start_date is not None
    np.testing.assert_array_equal(
        data.start_date, np.array(["2024-02-29", "2025-12-31"], dtype="datetime64[D]")
    )


def test_from_frame_takes_datetime_columns_of_any_unit():
    for unit in ("s", "ms", "ns"):
        frame = pd.DataFrame(
            {
                "policy_id": [1],
                "exposure": [1.0],
                "start_date": np.array(["2024-05-17"], dtype=f"datetime64[{unit}]"),
            }
        )
        data = Dataset.from_frame(frame)
        assert data.start_date is not None
        assert data.start_date.tolist() == [np.datetime64("2024-05-17", "D").item()]


_DAG = {
    "features": {
        "age": {"dtype": "int64"},
        "fuel": {"dtype": "categorical", "categories": ["petrol", "diesel", "hybrid"]},
        "area": {"dtype": "ordered categorical", "categories": ["A", "B", "C"]},
        "density": {"dtype": "float64"},
        "start_date": {"dtype": "datetime64[D]"},
    }
}


def _features(**columns: object) -> pd.DataFrame:
    base: dict[str, object] = {"policy_id": [1, 2], "exposure": [1.0, 0.5]}
    base.update(columns)
    return pd.DataFrame(base)


def test_from_frame_types_the_features_by_feature_dag():
    frame = _features(
        age=["23", "41"],  # an object column of an undescribed dtype stays as given
        fuel=["diesel", None],
        area=["C", "A"],
        density=[10, 20],
        other=["x", "y"],
    )
    frame["age"] = [23, 41]
    data = Dataset.from_frame(frame, feature_dag=_DAG)
    assert data.X["age"].dtype == np.int64
    assert isinstance(data.X["fuel"].dtype, pd.CategoricalDtype)
    assert list(data.X["fuel"].cat.categories) == ["petrol", "diesel", "hybrid"]
    assert not data.X["fuel"].cat.ordered
    assert data.X["fuel"].isna().tolist() == [False, True]
    assert data.X["area"].cat.ordered
    assert list(data.X["area"].cat.categories) == ["A", "B", "C"]
    assert data.X["density"].dtype == np.float64
    assert data.X["other"].tolist() == ["x", "y"]
    plain = Dataset.from_frame(frame)
    assert not isinstance(plain.X["fuel"].dtype, pd.CategoricalDtype)
    assert plain.X["density"].dtype == np.int64


def test_from_frame_keeps_missing_integers_as_float():
    frame = _features(age=[23.0, np.nan])
    data = Dataset.from_frame(frame, feature_dag=_DAG)
    assert data.X["age"].dtype == np.float64
    assert np.isnan(data.X["age"].iloc[1])
    nullable = _features(age=pd.array([23, None], dtype="Int64"))
    data = Dataset.from_frame(nullable, feature_dag=_DAG)
    assert data.X["age"].dtype == np.float64
    assert data.X["age"].iloc[0] == 23.0
    full = _features(age=pd.array([23, 41], dtype="Int64"))
    assert Dataset.from_frame(full, feature_dag=_DAG).X["age"].dtype == np.int64


@pytest.mark.parametrize(
    ("columns", "error", "message"),
    [
        (
            {"fuel": ["petrol", "electric"]},
            ValueError,
            "column 'fuel' has the label 'electric', which is not one of its 3 categories in "
            "feature_dag",
        ),
        (
            {"area": ["A", "Z"]},
            ValueError,
            "column 'area' has the label 'Z', which is not one of its 3 categories in feature_dag",
        ),
        (
            {"fuel": [1, 2]},  # a numeric label: the repr of the value, not of a numpy scalar
            ValueError,
            "column 'fuel' has the label 1, which is not one of its 3 categories in feature_dag",
        ),
        (
            {"age": [23.0, 41.5]},
            ValueError,
            "column 'age' is an integer feature in feature_dag but holds the non-integral value "
            "41.5",
        ),
        (
            {"age": [23.0, np.inf]},
            ValueError,
            "column 'age' is an integer feature in feature_dag but holds the non-integral value "
            "inf",
        ),
        (
            {"age": ["23", "41"]},
            TypeError,
            "column 'age' is an integer feature in feature_dag but has the dtype",
        ),
        (
            {"density": ["a", "b"]},
            TypeError,
            "column 'density' is a float feature in feature_dag but has the dtype",
        ),
    ],
)
def test_from_frame_rejects_a_feature_against_feature_dag(columns, error, message):
    with pytest.raises(error, match=re.escape(message)):
        Dataset.from_frame(_features(**columns), feature_dag=_DAG)


def test_from_frame_rejects_a_malformed_feature_dag():
    with pytest.raises(TypeError, match="feature_dag must be a mapping with the mapping"):
        Dataset.from_frame(_features(), feature_dag={"columns": []})


def _parts(task):
    train, test = task.split()
    return {"data": task.data, "train": train, "test": test}


@pytest.fixture(scope="module", params=[0, 1, 2, 3, 4])
def round_trip_task(request: pytest.FixtureRequest):
    return make_task(request.param, n_policies=2_000, dgp_seed=0, seed=0)


def test_from_frame_round_trips_every_part_of_a_task(round_trip_task, tmp_path: Path):
    # Spec §14.10.2: Dataset.from_frame(d.to_frame(), claims=d.claims, feature_dag=...) == d,
    # directly, through Parquet and through CSV, at every level.
    task = round_trip_task
    card = task.card()
    dag = card.feature_dag
    missing = card.corruption["missing"]["dtypes"] if card.corruption else None
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        parquet = False
    else:
        parquet = True
    for name, part in _parts(task).items():
        frame = part.to_frame()
        assert Dataset.from_frame(frame, claims=part.claims, feature_dag=dag) == part, name
        csv = tmp_path / f"{name}.csv"
        frame.to_csv(csv, index=False)
        read = pd.read_csv(csv, dtype=missing or None, **EXACT_FLOATS)
        assert Dataset.from_frame(read, claims=part.claims, feature_dag=dag) == part, name
        if parquet:
            path = tmp_path / f"{name}.parquet"
            frame.to_parquet(path)
            read = pd.read_parquet(path)
            assert Dataset.from_frame(read, claims=part.claims, feature_dag=dag) == part, name
        unlabelled = Dataset.from_frame(frame.drop(columns="claim_count"), feature_dag=dag)
        assert unlabelled == _unlabelled(part), name
    if not parquet:
        pytest.skip("Parquet needs pyarrow (the parquet extra); the CSV round trip passed")
