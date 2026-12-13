"""Tests of make_task and Task: structure, invariants, split, evaluate, truth, errors."""

import copy
import pickle

import numpy as np
import pandas as pd
import pytest

import insbench.task as task_module
from insbench import Dataset, Report, Task, make_task
from insbench.baselines import Null, Oracle
from insbench.config import resolve_knobs
from insbench.metrics import evaluate
from insbench.portfolio import CATEGORIES, FEATURES, NUMERIC_FEATURES

N = 3_000
TRUTH_NAMES = ("lambda_true", "mu_true", "pp_true", "eta", "theta", "frailty")


@pytest.fixture(scope="module")
def task0() -> Task:
    return make_task(0, n_policies=N, dgp_seed=5, seed=11)


@pytest.fixture(scope="module")
def task2() -> Task:
    return make_task(2, n_policies=N, dgp_seed=5, seed=11, overrides={"n_noise_features": 3})


def _truth(task: Task) -> np.ndarray:
    return task.truth(task.data)["lambda_true"].to_numpy()


def _assert_same_task(a: Task, b: Task) -> None:
    assert a.data == b.data
    assert np.array_equal(_truth(a), _truth(b))
    assert a.card().to_json() == b.card().to_json()


# --- structure -------------------------------------------------------------------------


def test_attributes(task2):
    assert (task2.level, task2.n_policies, task2.dgp_seed, task2.seed) == (2, N, 5, 11)
    assert task2.knobs == resolve_knobs(2, {"n_noise_features": 3}).to_dict()
    knobs = task2.knobs
    knobs["target_freq"] = 1.0
    assert task2.knobs["target_freq"] == 0.1  # a new dict on every access
    assert isinstance(task2.data, Dataset)


@pytest.mark.parametrize("name", ["level", "n_policies", "dgp_seed", "seed", "knobs", "data"])
def test_attributes_are_read_only(task0, name):
    with pytest.raises(AttributeError):
        setattr(task0, name, 1)


def test_data_layout_and_dtypes(task2):
    data = task2.data
    assert np.array_equal(data.policy_id, np.arange(1, N + 1))
    assert data.policy_id.dtype == np.int64
    assert list(data.X.columns) == [*FEATURES, "aux_01", "aux_02", "aux_03"]
    assert data.X.index.equals(pd.RangeIndex(N))
    for name in NUMERIC_FEATURES:
        expected = np.float64 if name == "density" else np.int64
        assert data.X[name].dtype == expected, name
    for name, categories in CATEGORIES.items():
        assert isinstance(data.X[name].dtype, pd.CategoricalDtype), name
        assert tuple(data.X[name].cat.categories) == categories
    for name in ("aux_01", "aux_02", "aux_03"):
        assert data.X[name].dtype == np.float64
    assert data.exposure.dtype == np.float64
    assert ((data.exposure > 0) & (data.exposure <= 1)).all()
    assert data.claim_count.dtype == np.int64
    assert (data.claim_count >= 0).all()
    assert data.claims is None
    assert not data.X.isna().any().any()


def test_truth_never_reaches_the_data(task2):
    data = task2.data
    for name in TRUTH_NAMES:
        assert name not in data.X.columns
        assert name not in data.to_frame().columns
    lam = _truth(task2)
    for column in data.X.select_dtypes("number").columns:
        assert not np.allclose(data.X[column].to_numpy(dtype=np.float64), lam)
    for text in (repr(task2), repr(data), *map(repr, task2.split())):
        assert "lambda" not in text
        assert f"{lam[0]:.6g}" not in text


def test_to_frame_is_the_policies_table(task0):
    frame = task0.data.to_frame()
    assert list(frame.columns) == ["policy_id", *FEATURES, "exposure", "claim_count"]
    assert frame["policy_id"].tolist() == list(range(1, N + 1))


def test_repr(task2):
    text = repr(task2)
    assert text.startswith("Task(level=2 'interactions', n_policies=3,000, dgp_seed=5, seed=11)")
    assert "overrides: n_noise_features=3" in text
    assert "13 features" in text
    assert "overrides" not in repr(make_task(1, n_policies=10))


def test_task_survives_pickle_and_copy(task2):
    for clone in (pickle.loads(pickle.dumps(task2)), copy.deepcopy(task2), copy.copy(task2)):
        _assert_same_task(clone, task2)
        assert not clone.data.exposure.flags.writeable


def test_constructor_checks_its_arguments(task0):
    world = task0._world
    lam = _truth(task0)
    with pytest.raises(TypeError, match="world must be a World"):
        Task(level=0, seed=0, world=None, data=task0.data, lambda_true=lam)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="data must be a Dataset"):
        Task(level=0, seed=0, world=world, data=None, lambda_true=lam)  # type: ignore[arg-type]
    train, _ = task0.split()
    with pytest.raises(ValueError, match="numbered 1, 2"):
        Task(level=0, seed=0, world=world, data=train, lambda_true=lam[: len(train)])
    with pytest.raises(ValueError, match="lambda_true has shape"):
        Task(level=0, seed=0, world=world, data=task0.data, lambda_true=lam[:-1])
    with pytest.raises(ValueError, match="finite and strictly positive"):
        Task(level=0, seed=0, world=world, data=task0.data, lambda_true=-lam)


# --- invariants ------------------------------------------------------------------------


def test_same_inputs_give_the_same_task(task2):
    again = make_task(2, n_policies=N, dgp_seed=5, seed=11, overrides={"n_noise_features": 3})
    _assert_same_task(again, task2)
    for a, b in zip(again.split(), task2.split(), strict=True):
        assert a == b


def test_numpy_integer_arguments_are_accepted(task0):
    again = make_task(np.int64(0), n_policies=np.int32(N), dgp_seed=np.uint8(5), seed=np.int64(11))
    _assert_same_task(again, task0)
    for value in (again.level, again.seed, again.dgp_seed, again.n_policies):
        assert type(value) is int


def test_changing_seed_keeps_the_world(task2):
    other = make_task(2, n_policies=N, dgp_seed=5, seed=12, overrides={"n_noise_features": 3})
    assert other.card().world == task2.card().world
    assert not other.data.X.equals(task2.data.X)
    assert not np.array_equal(other.data.exposure, task2.data.exposure)


def test_changing_dgp_seed_keeps_the_sample(task2):
    other = make_task(2, n_policies=N, dgp_seed=6, seed=11, overrides={"n_noise_features": 3})
    assert other.card().world != task2.card().world
    assert other.data.X.equals(task2.data.X)
    assert np.array_equal(other.data.exposure, task2.data.exposure)
    assert not np.array_equal(_truth(other), _truth(task2))
    for a, b in zip(other.split(), task2.split(), strict=True):
        assert np.array_equal(a.policy_id, b.policy_id)


@pytest.mark.parametrize("level", [0, 1, 2])
def test_n_policies_is_prefix_stable(level):
    big = make_task(level, n_policies=2_000, dgp_seed=3, seed=4)
    small = make_task(level, n_policies=700, dgp_seed=3, seed=4)
    head = big.data.X.iloc[:700].reset_index(drop=True)
    assert head.equals(small.data.X)
    assert np.array_equal(big.data.exposure[:700], small.data.exposure)
    assert np.array_equal(big.data.claim_count[:700], small.data.claim_count)
    assert np.array_equal(_truth(big)[:700], _truth(small))
    assert big.card().world == small.card().world


def test_more_noise_features_keep_the_rest(task2):
    more = make_task(2, n_policies=N, dgp_seed=5, seed=11, overrides={"n_noise_features": 7})
    assert list(more.data.X.columns[: task2.data.X.shape[1]]) == list(task2.data.X.columns)
    assert more.data.X[task2.data.X.columns].equals(task2.data.X)
    assert np.array_equal(more.data.claim_count, task2.data.claim_count)
    assert np.array_equal(more.data.exposure, task2.data.exposure)
    assert np.array_equal(_truth(more), _truth(task2))


@pytest.mark.parametrize("level", [0, 1, 2])
def test_explicit_defaults_give_the_same_task(level):
    plain = make_task(level, n_policies=500, dgp_seed=2, seed=3)
    explicit = make_task(
        level, n_policies=500, dgp_seed=2, seed=3, overrides=resolve_knobs(level).to_dict()
    )
    _assert_same_task(explicit, plain)
    assert "overrides" not in repr(explicit)


def test_knobs_of_the_card_rebuild_the_task_from_another_level(task2):
    rebuilt = make_task(0, n_policies=N, dgp_seed=5, seed=11, overrides=task2.knobs)
    assert rebuilt.data == task2.data
    assert np.array_equal(_truth(rebuilt), _truth(task2))


def test_frailty_changes_only_the_counts(task0):
    other = make_task(0, n_policies=N, dgp_seed=5, seed=11, overrides={"frailty_var": 2.0})
    assert other.data.X.equals(task0.data.X)
    assert np.array_equal(other.data.exposure, task0.data.exposure)
    assert np.array_equal(_truth(other), _truth(task0))
    assert not np.array_equal(other.data.claim_count, task0.data.claim_count)


def test_joining_the_noise_features_does_not_copy_them(task2):
    features = task2.data.X[list(FEATURES)].copy()
    noise = task2.data.X[["aux_01", "aux_02", "aux_03"]].copy()
    joined = task_module._join_columns(features, noise)
    assert joined.equals(task2.data.X)
    assert task_module._join_columns(features, noise.iloc[:, :0]) is features
    if int(pd.__version__.partition(".")[0]) >= 3:
        # pandas 2.2 merges the float64 columns into one block, which copies them once
        for name in noise.columns:
            assert np.shares_memory(joined[name].to_numpy(), noise[name].to_numpy())
        assert np.shares_memory(joined["driver_age"].to_numpy(), features["driver_age"].to_numpy())


# --- validation ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"level": 5}, ValueError, "level must be an int from 0 to 4"),
        ({"level": 3}, NotImplementedError, "arrives in insbench 0.3"),
        ({"level": 4}, NotImplementedError, "arrives in insbench 0.4"),
        ({"level": "0"}, TypeError, "level must be an int"),
        ({"level": True}, TypeError, "level must be an int"),
        ({"level": 1.0}, TypeError, "level must be an int"),
        ({"n_policies": 0}, ValueError, "n_policies must be an integer >= 1"),
        ({"n_policies": 1.5}, ValueError, "n_policies must be an integer"),
        ({"n_policies": "10"}, TypeError, "n_policies must be an integer"),
        ({"dgp_seed": -1}, ValueError, "dgp_seed must be in"),
        ({"dgp_seed": 2**128}, ValueError, "dgp_seed must be in"),
        ({"dgp_seed": 1.0}, TypeError, "dgp_seed must be an int"),
        ({"dgp_seed": True}, TypeError, "dgp_seed must be an int"),
        ({"seed": -1}, ValueError, "seed must be in"),
        ({"seed": "1"}, TypeError, "seed must be an int"),
        ({"seed": None}, TypeError, "seed must be an int"),
        ({"overrides": [("frailty_var", 1)]}, TypeError, "overrides must be a mapping"),
        ({"overrides": {"frailty_vr": 1}}, ValueError, "did you mean 'frailty_var'"),
        ({"overrides": {"seed": 1}}, ValueError, "an argument of make_task"),
        ({"overrides": {"tail_prob": 0.6}}, ValueError, "tail_prob must be in"),
        ({"overrides": {"severity_family": "pareto"}}, ValueError, "did you mean 'gamma'"),
        ({"overrides": {"severity_family": 1}}, TypeError, "severity_family must be a str"),
        (
            {"overrides": {"frailty_var": 10, "freq_sev_dependence": -0.05}},
            ValueError,
            "freq_sev_dependence must be >",
        ),
        ({"overrides": {"inflation": 0.0}}, NotImplementedError, "arrives in insbench 0.3"),
        ({"overrides": {"missing_rate": 0.0}}, NotImplementedError, "arrives in insbench 0.4"),
        ({"overrides": {"frailty_var": -1}}, ValueError, "frailty_var must be in"),
        ({"overrides": {"n_noise_features": 201}}, ValueError, "n_noise_features must be an"),
        ({"overrides": {"weights": (0.5, 0.5, 0.5)}}, ValueError, "weights"),
    ],
)
def test_invalid_arguments_are_rejected_before_anything_is_generated(
    monkeypatch, kwargs, error, message
):
    def fail(*args, **kwargs):
        raise AssertionError("generation started before the arguments were validated")

    monkeypatch.setattr(task_module, "build_world", fail)
    with pytest.raises(error, match=message):
        make_task(**kwargs)


def test_one_policy_is_a_valid_task():
    task = make_task(0, n_policies=1)
    assert task.n_policies == 1
    assert task.data.policy_id.tolist() == [1]
    with pytest.raises(ValueError, match="both parts need at least one policy"):
        task.split()


# --- split -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "test_size", "n_test"),
    [(N, 0.2, 600), (10, 0.25, 3), (10, 0.35, 4), (10, 0.05, 1), (2, 0.5, 1), (7, 0.9, 6)],
)
def test_split_sizes_follow_the_rounding_rule(task0, n, test_size, n_test):
    task = task0 if n == N else make_task(0, n_policies=n, dgp_seed=5, seed=11)
    train, test = task.split(test_size=test_size)
    assert (len(train), len(test)) == (n - n_test, n_test)


def test_split_partitions_the_policies_in_order(task2):
    train, test = task2.split()
    ids = np.concatenate([train.policy_id, test.policy_id])
    assert np.array_equal(np.sort(ids), np.arange(1, N + 1))
    for part in (train, test):
        assert (np.diff(part.policy_id) > 0).all()
        assert part.X.index.equals(pd.RangeIndex(len(part)))
        positions = part.policy_id - 1
        assert part.X.equals(task2.data.X.iloc[positions].reset_index(drop=True))
        assert np.array_equal(part.exposure, task2.data.exposure[positions])
        assert np.array_equal(part.claim_count, task2.data.claim_count[positions])


def test_split_is_deterministic_and_nested(task0):
    first = task0.split()
    second = task0.split(kind="random", test_size=0.2)
    assert first[0] == second[0]
    assert first[1] == second[1]
    small = task0.split(test_size=0.1)[1]
    assert set(small.policy_id) <= set(first[1].policy_id)


def test_split_depends_only_on_seed_and_size(task0):
    test = task0.split()[1]
    other_world = make_task(2, n_policies=N, dgp_seed=99, seed=11, overrides={"frailty_var": 1})
    assert np.array_equal(other_world.split()[1].policy_id, test.policy_id)
    other_sample = make_task(0, n_policies=N, dgp_seed=5, seed=12)
    assert not np.array_equal(other_sample.split()[1].policy_id, test.policy_id)


def test_split_parts_do_not_share_writable_data_with_the_task(task0):
    train, _ = task0.split()
    before = task0.data.X["driver_age"].copy()
    train.X.loc[0, "driver_age"] = 1_000
    assert task0.data.X["driver_age"].equals(before)


# --- nothing handed out reaches the task ----------------------------------------------


def _mutable_task() -> Task:
    # Level 2 with noise features: under pandas 2.2 the aux_* block is joined without a copy.
    return make_task(2, n_policies=1_000, dgp_seed=5, seed=11, overrides={"n_noise_features": 2})


def _write_through_numpy(frame: pd.DataFrame, column: str) -> None:
    """Write through the array behind a column, where pandas allows it.

    pandas 2.2 hands out a writable view of the frame's storage; pandas 3 (copy-on-write)
    a read-only one, which refuses the write.
    """
    for array in (frame[column].to_numpy(), np.asarray(frame[column])):
        if array.flags.writeable:
            array[:] = array[::-1]
        else:
            with pytest.raises(ValueError, match="read-only"):
                array[0] = array[1]


def _mutate_frame(frame: pd.DataFrame) -> None:
    """Edit a feature table in place the way feature engineering does, and worse."""
    for column in ("driver_age", "density", "aux_01"):
        _write_through_numpy(frame, column)
    frame["log_density"] = np.log(frame["density"])
    frame["driver_age"] = frame["driver_age"].clip(upper=70)
    frame.iloc[0, 1] = 0
    del frame["aux_02"]
    frame["exposure"] = 1.0  # a reserved name: a later split would reject X if it leaked


def _mutate_arrays(data: Dataset) -> None:
    """Set the read-only arrays of a dataset writeable again and write to them."""
    for name in ("policy_id", "exposure", "claim_count"):
        array = getattr(data, name)
        with pytest.raises(ValueError, match="read-only"):
            array[0] = array[1]
        array.flags.writeable = True  # allowed: the dataset's copy is writable underneath
        array[:] = array[::-1]


def _assert_unchanged(task: Task) -> None:
    """Everything a task does equals what a fresh, identical task does."""
    fresh = _mutable_task()
    parts, fresh_parts = task.split(), fresh.split()
    for part, fresh_part in zip(parts, fresh_parts, strict=True):
        assert part == fresh_part
    test = parts[1]
    pred = np.linspace(0.05, 0.2, len(test))
    assert task.evaluate(pred, on=test) == fresh.evaluate(pred, on=fresh_parts[1])
    assert task.evaluate(pred, on=fresh_parts[1]) == fresh.evaluate(pred, on=fresh_parts[1])
    assert task.truth(test).equals(fresh.truth(fresh_parts[1]))
    _assert_same_task(task, fresh)


def test_task_data_is_a_new_independent_dataset_on_every_access():
    task = _mutable_task()
    first, second = task.data, task.data
    assert first is not second
    assert first == second
    assert first.X is not second.X


def test_editing_task_data_in_place_does_not_change_the_task():
    task = _mutable_task()
    data = task.data
    _mutate_frame(data.X)
    _mutate_arrays(data)
    assert "log_density" in data.X.columns  # the edits did happen, to the copy
    _assert_unchanged(task)


def test_editing_a_split_part_in_place_does_not_change_the_task():
    task = _mutable_task()
    for part in task.split():
        _mutate_frame(part.X)
        _mutate_arrays(part)
    _assert_unchanged(task)


def test_editing_the_truth_table_or_the_policies_table_does_not_change_the_task():
    task = _mutable_task()
    truth = task.truth(task.data)
    _write_through_numpy(truth, "lambda_true")
    truth["lambda_true"] = -1.0
    truth.loc[0, "policy_id"] = 7
    frame = task.data.to_frame()
    _mutate_frame(frame)
    frame["claim_count"] = 0
    knobs = task.knobs
    knobs["weights"][0] = 1.0
    card = task.card()
    card.world["beta_0"] = 0.0
    card.calibration["achieved"]["n_claims"] = 0
    _assert_unchanged(task)


def test_split_rejects_bad_arguments(task0):
    with pytest.raises(NotImplementedError, match=r"'out_of_time' arrives in insbench 0\.3"):
        task0.split("out_of_time")
    with pytest.raises(
        ValueError, match="unknown split kind 'stratified'; available now: 'random'"
    ):
        task0.split("stratified")
    with pytest.raises(TypeError, match="kind must be a str"):
        task0.split(None)  # type: ignore[arg-type]
    for bad in (0, 1, 0.0, 1.0, -0.2, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="test_size must be a share of the policies"):
            task0.split(test_size=bad)
    for bad in (True, "0.2", None):
        with pytest.raises(TypeError, match="test_size must be a real number"):
            task0.split(test_size=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="leaves the test part empty"):
        task0.split(test_size=1e-4)
    with pytest.raises(ValueError, match="leaves the train part empty"):
        task0.split(test_size=1 - 1e-4)
    assert len(task0.split(test_size=np.float32(0.5))[1]) == N // 2


# --- truth and evaluate ----------------------------------------------------------------


def test_truth_table(task2):
    _, test = task2.split()
    truth = task2.truth(test)
    assert list(truth.columns) == ["policy_id", "lambda_true"]
    assert truth["policy_id"].dtype == np.int64
    assert truth["lambda_true"].dtype == np.float64
    assert truth.index.equals(pd.RangeIndex(len(test)))
    assert np.array_equal(truth["policy_id"].to_numpy(), test.policy_id)
    full = _truth(task2)
    assert np.array_equal(truth["lambda_true"].to_numpy(), full[test.policy_id - 1])
    assert np.isfinite(full).all()
    assert (full > 0).all()
    truth.loc[0, "lambda_true"] = -1.0
    assert (task2.truth(test)["lambda_true"] > 0).all()  # a copy


def test_evaluate_returns_the_report_of_metrics(task2):
    _, test = task2.split()
    pred = np.full(len(test), 0.1)
    report = task2.evaluate(pred, on=test)
    assert isinstance(report, Report)
    expected = evaluate(
        pred,
        lambda_true=task2.truth(test)["lambda_true"],
        exposure=test.exposure,
        claim_count=test.claim_count,
    )
    assert report == expected
    assert report.n_policies == len(test)


def test_evaluate_matches_policies_by_id(task0):
    _, test = task0.split()
    lam = task0.truth(test)["lambda_true"].to_numpy()
    order = np.arange(len(test))[::-1]
    shuffled = Dataset(
        policy_id=test.policy_id[order],
        X=pd.DataFrame(index=pd.RangeIndex(len(test))),
        exposure=test.exposure[order],
        claim_count=test.claim_count[order],
    )
    assert task0.evaluate(lam[order], on=shuffled).score == 1.0
    pred = np.linspace(0.05, 0.2, len(test))
    a = task0.evaluate(pred, on=test).to_dict()
    b = task0.evaluate(pred[order], on=shuffled).to_dict()
    for key in ("score", "excess", "best_constant", "observed_deviance", "gini"):
        assert a[key] == pytest.approx(b[key], rel=1e-12), key
    assert (a["n_policies"], a["n_claims"]) == (b["n_policies"], b["n_claims"])


def test_oracle_scores_one_and_null_slightly_below_zero():
    task = make_task(0, n_policies=20_000, dgp_seed=5, seed=11)
    train, test = task.split()
    oracle = task.evaluate(Oracle(task).fit(train).predict(test), on=test)
    assert oracle.excess == 0.0
    assert oracle.score == 1.0
    null = task.evaluate(Null().fit(train).predict(test), on=test)
    assert -0.05 < null.score < 0.0


def test_evaluate_rejects_foreign_datasets(task0):
    _, test = task0.split()
    pred = np.full(len(test), 0.1)
    with pytest.raises(TypeError, match="expects a Dataset of this task"):
        task0.evaluate(pred, on=test.to_frame())  # type: ignore[arg-type]
    unknown = Dataset(
        policy_id=test.policy_id + N, X=test.X, exposure=test.exposure, claim_count=test.claim_count
    )
    with pytest.raises(ValueError, match="does not belong to this task: 600 of its 600 policies"):
        task0.evaluate(pred, on=unknown)
    zero = Dataset(
        policy_id=test.policy_id - test.policy_id,
        X=test.X,
        exposure=test.exposure,
        claim_count=test.claim_count,
    )
    with pytest.raises(ValueError, match="are unknown"):
        task0.evaluate(pred, on=zero)
    counts = test.claim_count.copy()
    counts[5] += 1
    changed = Dataset(
        policy_id=test.policy_id, X=test.X, exposure=test.exposure, claim_count=counts
    )
    with pytest.raises(ValueError, match="the claim_count of 1 of its 600 policies differs"):
        task0.evaluate(pred, on=changed)
    with pytest.raises(ValueError, match="does not belong to this task"):
        task0.truth(changed)
    other = make_task(0, n_policies=N, dgp_seed=5, seed=12)
    with pytest.raises(ValueError, match=r"the exposure of .* differs from the task's"):
        task0.evaluate(pred, on=other.split()[1])
    empty = Dataset(
        policy_id=test.policy_id[:0],
        X=test.X.iloc[:0],
        exposure=test.exposure[:0],
        claim_count=test.claim_count[:0],
    )
    with pytest.raises(ValueError, match="no policies"):
        task0.evaluate([], on=empty)


@pytest.mark.parametrize(
    ("pred", "error", "message"),
    [
        (np.full(599, 0.1), ValueError, "pred_rate has length 599 but the data has 600"),
        (np.full((600, 1), 0.1), ValueError, "pred_rate must be one-dimensional"),
        (np.r_[np.nan, np.full(599, 0.1)], ValueError, "pred_rate must be finite"),
        (np.r_[-0.1, np.full(599, 0.1)], ValueError, "pred_rate must be strictly positive"),
        (np.full(600, "a"), TypeError, "pred_rate must contain real numbers"),
    ],
)
def test_evaluate_rejects_bad_predictions(task0, pred, error, message):
    _, test = task0.split()
    with pytest.raises(error, match=message):
        task0.evaluate(pred, on=test)


def test_evaluate_on_all_policies(task0):
    report = task0.evaluate(_truth(task0), on=task0.data)
    assert report.score == 1.0
    assert report.n_policies == N


# --- card ------------------------------------------------------------------------------


def test_card_statistics_describe_the_portfolio(task2):
    achieved = task2.card().calibration["achieved"]
    data = task2.data
    lam = _truth(task2)
    total = data.exposure.sum()
    assert achieved["n_claims"] == int(data.claim_count.sum())
    assert achieved["total_exposure"] == pytest.approx(total, rel=1e-12)
    assert achieved["observed_frequency"] == pytest.approx(data.claim_count.sum() / total)
    assert achieved["expected_frequency"] == pytest.approx((data.exposure * lam).sum() / total)
    assert achieved["claim_share"] == pytest.approx(np.mean(data.claim_count > 0))
    assert achieved["mean_exposure"] == pytest.approx(data.exposure.mean())
    assert achieved["full_year_share"] == pytest.approx(np.mean(data.exposure == 1.0))
    assert achieved["sd_log_lambda"] == pytest.approx(np.std(np.log(lam)))
    oracle = task2.evaluate(lam, on=data)
    assert achieved["oracle_gini"] == pytest.approx(oracle.oracle_gini, rel=1e-12)


# --- end to end ------------------------------------------------------------------------


def test_smoke_glm_end_to_end():
    pytest.importorskip("statsmodels")
    from insbench.baselines import PoissonGLM

    task = make_task(0, n_policies=5_000, dgp_seed=1, seed=2)
    train, test = task.split()
    report = task.evaluate(PoissonGLM().fit(train).predict(test), on=test)
    assert 0.0 < report.score <= 1.0
    assert report.n_policies == 1_000
