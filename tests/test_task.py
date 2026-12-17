"""Tests of make_task and Task: structure, invariants, split, evaluate, truth, claims, errors."""

import copy
import pickle
from typing import Any

import numpy as np
import pandas as pd
import pytest

import insbench.task as task_module
from insbench import Dataset, Report, Task, make_task
from insbench.baselines import Null, Oracle
from insbench.claims import sample_claim_amounts, sample_frailty
from insbench.config import resolve_knobs
from insbench.metrics import evaluate, evaluate_pure_premium, evaluate_severity
from insbench.portfolio import CATEGORIES, FEATURES, NUMERIC_FEATURES

N = 3_000
TRUTH_NAMES = ("lambda_true", "mu_true", "pp_true", "eta", "theta", "frailty")
SEVERITY_CHANGES: dict[str, object] = {
    "target_sev": 750.0,
    "sev_signal_strength": 1.1,
    "severity_family": "lognormal",
    "tail_prob": 0.05,
    "tail_alpha": 3.5,
    "freq_sev_dependence": 0.6,
}
"""A non-default value of each of the six severity knobs (spec §10.1)."""


@pytest.fixture(scope="module")
def task0() -> Task:
    return make_task(0, n_policies=N, dgp_seed=5, seed=11)


@pytest.fixture(scope="module")
def task2() -> Task:
    return make_task(2, n_policies=N, dgp_seed=5, seed=11, overrides={"n_noise_features": 3})


def _truth(task: Task) -> np.ndarray:
    return task.truth(task.data)["lambda_true"].to_numpy()


def _claims(data: Dataset) -> pd.DataFrame:
    assert data.claims is not None
    return data.claims


def _assert_same_task(a: Task, b: Task) -> None:
    assert a.data == b.data  # the claims included
    assert a.truth(a.data).equals(b.truth(b.data))
    assert a.card().to_json() == b.card().to_json()


def _dataset(task: Task, ids: np.ndarray, **changes: Any) -> Dataset:
    """A dataset of the task's policies `ids` (any order, repeats allowed), without claims."""
    data = task.data
    fields: dict[str, Any] = {
        "policy_id": ids,
        "X": pd.DataFrame(index=pd.RangeIndex(ids.size)),
        "exposure": data.exposure[ids - 1],
        "claim_count": data.claim_count[ids - 1],
    }
    fields.update(changes)
    return Dataset(**fields)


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
    assert not data.X.isna().any().any()


def test_claims_table_layout(task2):
    data = task2.data
    claims = _claims(data)
    n_claims = int(data.claim_count.sum())
    assert n_claims > 100
    assert list(claims.columns) == ["policy_id", "claim_id", "amount", "claim_date"]
    assert list(claims.dtypes) == [np.int64, np.int64, np.float64, np.dtype("datetime64[s]")]
    assert claims.index.equals(pd.RangeIndex(n_claims))
    # One row per claim, in policy order, numbered 1..M across the task (spec §10.4).
    expected_owner = np.repeat(data.policy_id, data.claim_count)
    assert np.array_equal(claims["policy_id"].to_numpy(), expected_owner)
    assert np.array_equal(claims["claim_id"].to_numpy(), np.arange(1, n_claims + 1))
    amount = claims["amount"].to_numpy()
    assert np.isfinite(amount).all()
    assert (amount > 0.0).all()


def test_claims_are_the_draw_of_the_spec(task2):
    # §10.4: amounts from the stream 'amounts' with mu0 and the frailty of the counts.
    knobs = resolve_knobs(2, {"n_noise_features": 3})
    data = task2.data
    world = task2._world
    theta = sample_frailty(11, N, knobs.frailty_var)
    policy, amount = sample_claim_amounts(
        11,
        world.severity.mu0(data.X),
        data.claim_count,
        theta,
        family=knobs.severity_family,
        tail_prob=knobs.tail_prob,
        tail_alpha=knobs.tail_alpha,
        freq_sev_dependence=knobs.freq_sev_dependence,
        frailty_var=knobs.frailty_var,
    )
    claims = _claims(data)
    assert np.array_equal(claims["policy_id"].to_numpy(), policy + 1)
    assert np.array_equal(claims["amount"].to_numpy(), amount)


def test_truth_never_reaches_the_data(task2):
    data = task2.data
    for name in TRUTH_NAMES:
        assert name not in data.X.columns
        assert name not in data.to_frame().columns
        assert name not in _claims(data).columns
    truth = task2.truth(data)
    lam = truth["lambda_true"].to_numpy()
    for column in data.X.select_dtypes("number").columns:
        values = data.X[column].to_numpy(dtype=np.float64)
        for name in ("lambda_true", "mu_true", "pp_true"):
            assert not np.allclose(values, truth[name].to_numpy()), (column, name)
    for text in (repr(task2), repr(data), *map(repr, task2.split())):
        assert "lambda" not in text
        assert "mu_true" not in text
        assert f"{lam[0]:.6g}" not in text
        assert f"{truth['mu_true'].iloc[0]:,.2f}" not in text


def test_to_frame_is_the_policies_table(task0):
    frame = task0.data.to_frame()
    assert list(frame.columns) == [
        "policy_id",
        *FEATURES,
        "exposure",
        "claim_count",
        "start_date",
    ]
    assert frame["policy_id"].tolist() == list(range(1, N + 1))
    assert frame["start_date"].dtype == np.dtype("datetime64[s]")
    assert np.array_equal(frame["start_date"].to_numpy(), task0.data.start_date)


def test_repr(task2):
    text = repr(task2)
    assert text.startswith("Task(level=2 'interactions', n_policies=3,000, dgp_seed=5, seed=11)")
    assert "overrides: n_noise_features=3" in text
    assert "13 features" in text
    total = float(_claims(task2.data)["amount"].sum())
    assert f"  amounts: {total:,.2f} in total (observed severity " in text
    assert text.endswith("target_sev 2000.0)")
    assert "overrides" not in repr(make_task(1, n_policies=10))
    empty = make_task(0, n_policies=5, dgp_seed=5, seed=0)
    assert int(empty.data.claim_count.sum()) == 0
    assert repr(empty).endswith("\n  amounts: none (target_sev 2000.0)")


def test_task_survives_pickle_and_copy(task2):
    _, test = task2.split()
    pred = np.linspace(1_000.0, 3_000.0, len(test))
    for clone in (pickle.loads(pickle.dumps(task2)), copy.deepcopy(task2), copy.copy(task2)):
        _assert_same_task(clone, task2)
        assert not clone.data.exposure.flags.writeable
        for name in (
            "_lambda_true",
            "_mu_true",
            "_claim_amount",
            "_claim_start",
            "_start_day",
            "_claim_offset",
        ):
            assert not getattr(clone, name).flags.writeable, name
        assert clone.evaluate_severity(pred, on=test) == task2.evaluate_severity(pred, on=test)
        assert clone.evaluate_pure_premium(pred / 10, on=test) == task2.evaluate_pure_premium(
            pred / 10, on=test
        )


def test_restore_task_takes_observed_last_and_optional(task2):
    # Spec §13.8: _restore_task takes the observed records as its last argument, None by
    # default; a task without defects passes None and is restored without it as well. This
    # checks the signature only: a pickle written by v0.3 does not load under v0.4, since its
    # world lacks the five knobs of v0.4 (pickles are not promised across versions).
    _, arguments = task2.__reduce__()
    assert len(arguments) == 10
    assert arguments[-1] is None
    _assert_same_task(task_module._restore_task(*arguments[:-1]), task2)


def _constructor_arguments(task: Task) -> dict[str, Any]:
    data = task.data
    truth = task.truth(data)
    plain = Dataset(
        policy_id=data.policy_id, X=data.X, exposure=data.exposure, claim_count=data.claim_count
    )
    assert data.start_date is not None
    claim_start = np.repeat(data.start_date, data.claim_count)
    return {
        "level": 0,
        "seed": 0,
        "world": task._world,
        "data": plain,
        # Writable arrays of their own (pandas 3 hands out read-only views).
        "lambda_true": truth["lambda_true"].to_numpy().copy(),
        "mu_true": truth["mu_true"].to_numpy().copy(),
        "claim_policy": _claims(data)["policy_id"].to_numpy() - 1,
        "claim_amount": _claims(data)["amount"].to_numpy().copy(),
        "start_day": (data.start_date - np.datetime64("2021-01-01")).astype(np.int64),
        "claim_offset": (
            _claims(data)["claim_date"].to_numpy().astype("datetime64[D]") - claim_start
        ).astype(np.int64),
    }


def test_constructor_builds_an_equal_task(task0):
    arguments = _constructor_arguments(task0)
    rebuilt = Task(**{**arguments, "level": 0, "seed": 11})
    _assert_same_task(rebuilt, task0)
    # The task keeps read-only copies: the caller's arrays stay writable and unshared.
    for name, mine in (
        ("lambda_true", rebuilt._lambda_true),
        ("mu_true", rebuilt._mu_true),
        ("claim_amount", rebuilt._claim_amount),
        ("start_day", rebuilt._start_day),
        ("claim_offset", rebuilt._claim_offset),
    ):
        assert arguments[name].flags.writeable, name
        assert not mine.flags.writeable, name
        assert not np.shares_memory(mine, arguments[name]), name


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        ({"world": None}, TypeError, "world must be a World"),
        ({"data": None}, TypeError, "data must be a Dataset"),
        ({"lambda_true": "lam[:-1]"}, ValueError, "lambda_true has shape"),
        ({"lambda_true": "-lam"}, ValueError, "lambda_true must be finite and strictly positive"),
        ({"mu_true": "mu[:-1]"}, ValueError, r"mu_true has shape \(2999,\), expected \(3000,\)"),
        ({"mu_true": "mu * 0"}, ValueError, "mu_true must be finite and strictly positive"),
        ({"mu_true": "mu.astype(str)"}, TypeError, "mu_true must be an array of real numbers"),
        ({"claim_amount": "amount[1:]"}, ValueError, "claim_amount has shape"),
        ({"claim_amount": "-amount"}, ValueError, "claim_amount must be finite and strictly"),
        ({"claim_policy": "policy[::-1]"}, ValueError, "claim_policy must list the position"),
        ({"claim_policy": "policy[1:]"}, ValueError, "claim_policy must list the position"),
        ({"claim_policy": "policy * 1.0"}, TypeError, "claim_policy must be an array of int"),
        ({"start_day": "start * 1.0"}, TypeError, "start_day must be an array of integers"),
        ({"start_day": "start[1:]"}, ValueError, r"start_day has shape \(2999,\), expected"),
        ({"start_day": "start - start.min() - 1"}, ValueError, "start_day must be integers from"),
        ({"start_day": "start * 0 + 1826"}, ValueError, "integers from 0 to 1825"),
        ({"claim_offset": "offset[1:]"}, ValueError, "claim_offset has shape"),
        ({"claim_offset": "offset * 0 - 1"}, ValueError, "claim_offset must be integers from 0"),
        ({"claim_offset": "offset + 365"}, ValueError, "claim_offset must be integers from 0 to"),
        ({"claim_offset": "offset.astype(str)"}, TypeError, "claim_offset must be an array of"),
    ],
)
def test_constructor_checks_its_arguments(task0, change, error, message):
    arguments = _constructor_arguments(task0)
    names = {
        "lam": arguments["lambda_true"],
        "mu": arguments["mu_true"],
        "amount": arguments["claim_amount"],
        "policy": arguments["claim_policy"],
        "start": arguments["start_day"],
        "offset": arguments["claim_offset"],
    }
    for key, value in change.items():
        arguments[key] = eval(value, {}, names) if isinstance(value, str) else value
    with pytest.raises(error, match=message):
        Task(**arguments)


def test_constructor_rejects_split_parts_and_data_with_claims(task0):
    arguments = _constructor_arguments(task0)
    train, _ = task0.split()
    with pytest.raises(ValueError, match="numbered 1, 2"):
        Task(**{**arguments, "data": train})
    with pytest.raises(ValueError, match="data must not carry claims"):
        Task(**{**arguments, "data": task0.data})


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
    assert big.truth(big.data).iloc[:700].equals(small.truth(small.data))
    assert big.card().world == small.card().world
    # The claims of the first 700 policies are the first rows of the claims table (§10.2).
    big_claims, small_claims = _claims(big.data), _claims(small.data)
    assert len(small_claims) > 0
    assert big_claims.iloc[: len(small_claims)].equals(small_claims)
    assert (big_claims["policy_id"].iloc[len(small_claims) :] > 700).all()


def test_more_noise_features_keep_the_rest(task2):
    more = make_task(2, n_policies=N, dgp_seed=5, seed=11, overrides={"n_noise_features": 7})
    assert list(more.data.X.columns[: task2.data.X.shape[1]]) == list(task2.data.X.columns)
    assert more.data.X[task2.data.X.columns].equals(task2.data.X)
    assert np.array_equal(more.data.claim_count, task2.data.claim_count)
    assert np.array_equal(more.data.exposure, task2.data.exposure)
    assert more.truth(more.data).equals(task2.truth(task2.data))
    assert _claims(more.data).equals(_claims(task2.data))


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
    assert rebuilt.truth(rebuilt.data).equals(task2.truth(task2.data))


def test_frailty_changes_only_the_counts(task0):
    other = make_task(0, n_policies=N, dgp_seed=5, seed=11, overrides={"frailty_var": 2.0})
    assert other.data.X.equals(task0.data.X)
    assert np.array_equal(other.data.exposure, task0.data.exposure)
    assert np.array_equal(_truth(other), _truth(task0))
    assert not np.array_equal(other.data.claim_count, task0.data.claim_count)
    # Without dependence (freq_sev_dependence = 0) the severity does not see the frailty.
    assert np.array_equal(
        other.truth(other.data)["mu_true"].to_numpy(), task0.truth(task0.data)["mu_true"]
    )


@pytest.mark.parametrize("knob", sorted(SEVERITY_CHANGES))
def test_severity_knobs_leave_the_frequency_data_unchanged(task2, knob):
    # Spec §10.10, "Frequency unchanged": the policies table, lambda and the split.
    other = make_task(
        2,
        n_policies=N,
        dgp_seed=5,
        seed=11,
        overrides={"n_noise_features": 3, knob: SEVERITY_CHANGES[knob]},
    )
    assert other.data.to_frame().equals(task2.data.to_frame())
    assert np.array_equal(_truth(other), _truth(task2))
    for a, b in zip(other.split(), task2.split(), strict=True):
        assert a.to_frame().equals(b.to_frame())
    mine, theirs = _claims(task2.data), _claims(other.data)
    assert mine[["policy_id", "claim_id"]].equals(theirs[["policy_id", "claim_id"]])
    same_amounts = mine["amount"].equals(theirs["amount"])
    # tail_alpha is used only when tail_prob > 0 (0 at level 2); every other knob changes
    # the amounts (freq_sev_dependence through the frailty, 0.3 at level 2).
    assert same_amounts == (knob == "tail_alpha")
    mu, other_mu = task2.truth(task2.data)["mu_true"], other.truth(other.data)["mu_true"]
    # The body and the tail are normalised to mean 1: they leave mu_true alone (§10.4).
    assert mu.equals(other_mu) == (knob in {"severity_family", "tail_prob", "tail_alpha"})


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
        ({"overrides": {"inflation": 1.5}}, ValueError, "inflation must be in"),
        ({"overrides": {"concept_drift": True}}, TypeError, "concept_drift must be"),
        ({"overrides": {"postcode_weight": 0.1}}, ValueError, "requires n_postcodes > 0"),
        ({"overrides": {"n_vehicle_models": 23}}, ValueError, "n_vehicle_models must be 0 or"),
        (
            {"n_policies": 10**9, "overrides": {"duplicate_rate": 0.01}},
            ValueError,
            r"n_policies must be below 1000000000 when duplicate_rate > 0",
        ),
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
        ({"overrides": {"missing_rate": 0.7}}, ValueError, r"missing_rate must be in \[0, 0\.5\]"),
        ({"overrides": {"missing_mechanism": "mnar"}}, ValueError, "did you mean 'MNAR'"),
        ({"overrides": {"duplicate_rate": True}}, TypeError, "duplicate_rate must be a real"),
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


def test_split_parts_carry_their_claims(task2):
    everything = _claims(task2.data)
    parts = task2.split()
    for part in parts:
        claims = _claims(part)
        assert claims.index.equals(pd.RangeIndex(len(claims)))
        assert list(claims.dtypes) == [np.int64, np.int64, np.float64, np.dtype("datetime64[s]")]
        # In the order of the part's policies, then claim_id; the task-wide claim_id.
        assert np.array_equal(
            claims["policy_id"].to_numpy(), np.repeat(part.policy_id, part.claim_count)
        )
        assert (np.diff(claims["claim_id"].to_numpy()) > 0).all()
        mine = everything[everything["policy_id"].isin(part.policy_id)]
        assert claims.equals(mine.reset_index(drop=True))
    # The two parts partition the claims of the task.
    joined = pd.concat([_claims(part) for part in parts]).sort_values("claim_id")
    assert joined.reset_index(drop=True).equals(everything)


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


def _mutate_claims(claims: pd.DataFrame) -> None:
    """Edit a claims table in place: amounts, ids and rows."""
    for column in ("amount", "claim_id", "policy_id"):
        _write_through_numpy(claims, column)
    claims["amount"] = claims["amount"] * 2.0
    claims.loc[0, "policy_id"] = -5
    claims["capped"] = claims["amount"].clip(upper=1_000.0)
    claims.loc[claims.index[-1] + 1] = claims.iloc[0]  # a row added in place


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
    severity = np.linspace(1_500.0, 2_500.0, len(test))
    assert task.evaluate_severity(severity, on=test) == fresh.evaluate_severity(
        severity, on=fresh_parts[1]
    )
    assert task.evaluate_pure_premium(pred * severity, on=test) == fresh.evaluate_pure_premium(
        pred * severity, on=fresh_parts[1]
    )
    assert task.truth(test).equals(fresh.truth(fresh_parts[1]))
    _assert_same_task(task, fresh)


def test_task_data_is_a_new_independent_dataset_on_every_access():
    task = _mutable_task()
    first, second = task.data, task.data
    assert first is not second
    assert first == second
    assert first.X is not second.X
    assert first.claims is not second.claims


def test_editing_task_data_in_place_does_not_change_the_task():
    task = _mutable_task()
    data = task.data
    _mutate_frame(data.X)
    _mutate_claims(_claims(data))
    _mutate_arrays(data)
    assert "log_density" in data.X.columns  # the edits did happen, to the copy
    assert "capped" in _claims(data).columns
    _assert_unchanged(task)


def test_editing_a_split_part_in_place_does_not_change_the_task():
    task = _mutable_task()
    for part in task.split():
        _mutate_frame(part.X)
        _mutate_claims(_claims(part))
        _mutate_arrays(part)
    _assert_unchanged(task)


def test_editing_the_truth_table_or_the_policies_table_does_not_change_the_task():
    task = _mutable_task()
    truth = task.truth(task.data)
    for column in ("lambda_true", "mu_true", "pp_true"):
        _write_through_numpy(truth, column)
        truth[column] = -1.0
    truth.loc[0, "policy_id"] = 7
    frame = task.data.to_frame()
    _mutate_frame(frame)
    frame["claim_count"] = 0
    knobs = task.knobs
    knobs["weights"][0] = 1.0
    card = task.card()
    card.world["beta_0"] = 0.0
    card.world["severity"]["gamma_0"] = 0.0
    card.calibration["achieved"]["n_claims"] = 0
    card.calibration["achieved"]["total_amount"] = 0.0
    _assert_unchanged(task)


def test_split_rejects_bad_arguments(task0):
    assert task_module.SPLIT_KINDS == ("random", "out_of_time")
    assert dict(task_module._FUTURE_SPLIT_KINDS) == {}
    with pytest.raises(
        ValueError,
        match="unknown split kind 'stratified'; available now: 'random', 'out_of_time'",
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


# --- Dataset.claims --------------------------------------------------------------------


def _small(**changes: Any) -> Dataset:
    fields: dict[str, Any] = {
        "policy_id": np.array([10, 20, 30]),
        "X": pd.DataFrame({"driver_age": [23, 41, 67]}),
        "exposure": np.array([1.0, 0.5, 0.25]),
        "claim_count": np.array([2, 0, 1]),
        "claims": pd.DataFrame(
            {"policy_id": [10, 10, 30], "claim_id": [1, 2, 3], "amount": [500.0, 1500.0, 80.0]}
        ),
    }
    fields.update(changes)
    return Dataset(**fields)


def _claim_frame(**columns: Any) -> pd.DataFrame:
    base: dict[str, Any] = {
        "policy_id": [10, 10, 30],
        "claim_id": [1, 2, 3],
        "amount": [500.0, 1500.0, 80.0],
    }
    base.update(columns)
    return pd.DataFrame({name: value for name, value in base.items() if value is not None})


def test_dataset_stores_a_copy_of_the_claims_with_their_dtypes():
    given = pd.DataFrame(
        {
            "amount": np.array([500, 1500, 80], dtype=np.int32),  # any order of the columns
            "claim_id": np.array([7, 8, 9], dtype=np.uint16),
            "policy_id": np.array([30, 10, 10], dtype=np.int32),  # any order of the rows
        },
        index=[5, 6, 7],
    )
    data = _small(claims=given)
    claims = _claims(data)
    assert list(claims.columns) == ["policy_id", "claim_id", "amount"]
    assert list(claims.dtypes) == [np.int64, np.int64, np.float64]
    assert claims.index.equals(pd.RangeIndex(3))
    assert claims["policy_id"].tolist() == [30, 10, 10]  # the rows keep their order
    assert claims["amount"].tolist() == [500.0, 1500.0, 80.0]
    # A copy: the frame passed in is neither kept nor changed.
    assert claims is not given
    assert list(given.columns) == ["amount", "claim_id", "policy_id"]
    given.loc[5, "amount"] = 1
    assert claims["amount"].iloc[0] == 500.0
    for column in claims.columns:
        assert not np.shares_memory(claims[column].to_numpy(), given[column].to_numpy())


def test_dataset_claims_equality_and_copies():
    data = _small()
    assert data == _small(claims=_claim_frame())
    assert data != _small(claims=_claim_frame(amount=[500.0, 1500.0, 81.0]))
    assert data != _small(claims=None)
    for clone in (copy.copy(data), copy.deepcopy(data), pickle.loads(pickle.dumps(data))):
        assert clone == data
        assert clone.claims is not data.claims


def test_dataset_accepts_empty_claims():
    empty = pd.DataFrame({"policy_id": [], "claim_id": [], "amount": []})
    data = _small(claim_count=np.array([0, 0, 0]), claims=empty)
    claims = _claims(data)
    assert claims.shape == (0, 3)
    assert list(claims.dtypes) == [np.int64, np.int64, np.float64]
    none = Dataset(
        policy_id=np.array([], dtype=np.int64),
        X=pd.DataFrame(index=pd.RangeIndex(0)),
        exposure=np.array([]),
        claim_count=np.array([], dtype=np.int64),
        claims=empty,
    )
    assert len(_claims(none)) == 0


def test_dataset_rejects_claims_when_policies_repeat():
    # A resample repeats policies; their claims would repeat claim_id. Without claims it is
    # a valid dataset (the task evaluates it with its own claims).
    ids = np.array([10, 20, 10])
    with pytest.raises(
        ValueError,
        match=r"claims can be attached only to a dataset whose policy_id values are unique, but "
        r"1 of the 3 values of policy_id repeat an earlier one \(first at index 2: 10\); "
        r"pass claims=None for a resample",
    ):
        _small(policy_id=ids)
    assert len(_small(policy_id=ids, claims=None)) == 3


@pytest.mark.parametrize(
    ("claims", "error", "message"),
    [
        ([1, 2], TypeError, "claims must be a pandas DataFrame or None, got list"),
        (
            _claim_frame(amount=None),
            ValueError,
            r"claims must have exactly the columns policy_id, claim_id and amount, and "
            r"optionally claim_date, got \['policy_id', 'claim_id'\]",
        ),
        (
            _claim_frame(extra=[1, 2, 3]),
            ValueError,
            "claims must have exactly the columns",
        ),
        (
            pd.DataFrame([[10, 1, 5.0], [10, 2, 5.0], [30, 3, 5.0]], columns=["policy_id"] * 3),
            ValueError,
            "claims must have exactly the columns",
        ),
        (
            _claim_frame(policy_id=[10.0, 10.0, 30.0]),
            TypeError,
            r"claims\['policy_id'\] must be an array of integers, got dtype float64",
        ),
        (
            _claim_frame(claim_id=["a", "b", "c"]),
            TypeError,
            r"claims\['claim_id'\] must be an array of integers",
        ),
        (
            _claim_frame(claim_id=[True, False, True]),
            TypeError,
            r"claims\['claim_id'\] must be an array of integers, got dtype bool",
        ),
        (
            _claim_frame(amount=["1", "2", "3"]),
            TypeError,
            r"claims\['amount'\] must be an array of real numbers",
        ),
        (
            _claim_frame(amount=[500.0, 0.0, np.inf]),
            ValueError,
            r"claims\['amount'\] must be finite and strictly positive: 2 of 3 values are not "
            r"\(first at index 1: 0.0\)",
        ),
        (
            _claim_frame(amount=[500.0, np.nan, 80.0]),
            ValueError,
            r"claims\['amount'\] must be finite and strictly positive",
        ),
        (
            _claim_frame(claim_id=[4, 9, 4]),
            ValueError,
            r"claims\['claim_id'\] must be unique: 1 of the 3 values of claim_id repeat an "
            r"earlier one \(first at index 2: 4\)",
        ),
        (
            _claim_frame(policy_id=[10, 11, 30]),
            ValueError,
            r"every claim must belong to a policy of the dataset: 1 of the 3 claims have a "
            r"policy_id that is not in the dataset's policy_id \(first at index 1: policy_id 11\)",
        ),
        (
            _claim_frame(policy_id=[10, 20, 30]),
            ValueError,
            r"claims must have claim_count rows for every policy: 2 of the 3 policies have "
            r"another number of rows \(first at index 0: policy_id 10 has 1 rows and "
            r"claim_count 2\)",
        ),
        (
            _claim_frame(policy_id=[10, 10], claim_id=[1, 2], amount=[1.0, 2.0]),
            ValueError,
            r"policy_id 30 has 0 rows and claim_count 1",
        ),
    ],
)
def test_dataset_rejects_invalid_claims(claims, error, message):
    with pytest.raises(error, match=message):
        _small(claims=claims)


def test_dataset_rejects_claims_of_too_large_unsigned_ids():
    claims = _claim_frame(claim_id=np.array([1, 2, 2**63], dtype=np.uint64))
    with pytest.raises(ValueError, match="do not fit into int64"):
        _small(claims=claims)


# --- truth and evaluate ----------------------------------------------------------------


def test_truth_table(task2):
    _, test = task2.split()
    truth = task2.truth(test)
    assert list(truth.columns) == ["policy_id", "lambda_true", "mu_true", "pp_true"]
    assert list(truth.dtypes) == [np.int64, np.float64, np.float64, np.float64]
    assert truth.index.equals(pd.RangeIndex(len(test)))
    assert np.array_equal(truth["policy_id"].to_numpy(), test.policy_id)
    full = task2.truth(task2.data)
    for name in ("lambda_true", "mu_true", "pp_true"):
        values = full[name].to_numpy()
        assert np.array_equal(truth[name].to_numpy(), values[test.policy_id - 1]), name
        assert np.isfinite(values).all()
        assert (values > 0).all()
    truth.loc[0, "lambda_true"] = -1.0
    assert (task2.truth(test)["lambda_true"] > 0).all()  # a copy


@pytest.mark.parametrize("level", [0, 1, 2])
def test_truth_is_the_world_evaluated_on_the_features(level):
    task = make_task(
        level, n_policies=1_000, dgp_seed=3, seed=4, overrides={"freq_sev_dependence": 0.4}
    )
    data = task.data
    truth = task.truth(data)
    world = task._world
    assert np.array_equal(truth["lambda_true"].to_numpy(), world.lambda_true(data.X))
    assert np.array_equal(truth["mu_true"].to_numpy(), world.mu_true(data.X))
    assert np.array_equal(truth["pp_true"].to_numpy(), world.pp_true(data.X))
    # pp_true = lambda_true * mu_true bit for bit (spec §10.5)
    product = truth["lambda_true"].to_numpy() * truth["mu_true"].to_numpy()
    assert np.array_equal(truth["pp_true"].to_numpy(), product)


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


# --- severity and pure premium ---------------------------------------------------------


def _reference_arrays(task: Task, ids: np.ndarray) -> dict[str, Any]:
    """The inputs of the metrics for the policies `ids`, built from the public tables.

    A policy listed k times contributes its claims k times, in claim_id order.
    """
    data = task.data
    truth = task.truth(data)
    groups = {
        int(policy): group["amount"].to_numpy()
        for policy, group in _claims(data).groupby("policy_id", sort=False)
    }
    claim_policy: list[int] = []
    claim_amount: list[float] = []
    total_amount = np.zeros(ids.size)
    for position, policy in enumerate(ids):
        amounts = groups.get(int(policy), np.zeros(0))
        claim_policy.extend([position] * amounts.size)
        claim_amount.extend(amounts.tolist())
        total = 0.0
        for amount in amounts:  # in claim order, as the task sums them
            total += float(amount)
        total_amount[position] = total
    rows = ids - 1
    return {
        "mu_true": truth["mu_true"].to_numpy()[rows],
        "lambda_true": truth["lambda_true"].to_numpy()[rows],
        "pp_true": truth["pp_true"].to_numpy()[rows],
        "exposure": data.exposure[rows],
        "claim_count": data.claim_count[rows],
        "claim_policy": np.array(claim_policy, dtype=np.int64),
        "claim_amount": np.array(claim_amount, dtype=np.float64),
        "total_amount": total_amount,
    }


def _expected_severity(task: Task, ids: np.ndarray, pred: np.ndarray) -> Report:
    arrays = _reference_arrays(task, ids)
    names = ("mu_true", "lambda_true", "exposure", "claim_count", "claim_policy", "claim_amount")
    return evaluate_severity(pred, **{name: arrays[name] for name in names})


def _expected_pure_premium(task: Task, ids: np.ndarray, pred: np.ndarray, power: float) -> Report:
    arrays = _reference_arrays(task, ids)
    names = ("pp_true", "exposure", "claim_count", "total_amount")
    return evaluate_pure_premium(pred, **{name: arrays[name] for name in names}, power=power)


def test_evaluate_severity_returns_the_report_of_metrics(task2):
    _, test = task2.split()
    pred = np.linspace(1_200.0, 2_800.0, len(test))
    report = task2.evaluate_severity(pred, on=test)
    assert isinstance(report, Report)
    assert (report.target, report.power) == ("severity", 2.0)
    assert report == _expected_severity(task2, test.policy_id, pred)
    assert report.n_policies == len(test)
    assert report.n_claims == len(_claims(test)) == int(test.claim_count.sum())


@pytest.mark.parametrize("power", [1.5, 1.1, 1.9])
def test_evaluate_pure_premium_returns_the_report_of_metrics(task2, power):
    _, test = task2.split()
    pred = np.linspace(100.0, 300.0, len(test))
    report = task2.evaluate_pure_premium(pred, on=test, power=power)
    assert (report.target, report.power) == ("pure_premium", power)
    assert report == _expected_pure_premium(task2, test.policy_id, pred, power)
    assert report.n_claims == int(test.claim_count.sum())


def _with_repeated_claims(task: Task) -> np.ndarray:
    """Policy ids with repeats, among them policies with two or more claims."""
    counts = task.data.claim_count
    several = np.flatnonzero(counts >= 2)[:5] + 1
    assert several.size >= 2
    rng = np.random.default_rng(0)
    ids = rng.choice(np.arange(1, task.n_policies + 1), size=400, replace=True)
    return np.concatenate([several, ids, several[::-1], several])


def test_evaluate_severity_and_pure_premium_on_a_resample(task0):
    # A resample equals the evaluation of the concatenated, duplicated data (spec §10.7).
    ids = _with_repeated_claims(task0)
    resample = _dataset(task0, ids)
    assert resample.claims is None  # a resample carries no claims; the task uses its own
    pred = np.linspace(1_000.0, 3_000.0, ids.size)
    report = task0.evaluate_severity(pred, on=resample)
    assert report == _expected_severity(task0, ids, pred)
    assert report.n_claims == int(task0.data.claim_count[ids - 1].sum())
    premium = task0.evaluate_pure_premium(pred / 10, on=resample)
    assert premium == _expected_pure_premium(task0, ids, pred / 10, 1.5)


def test_evaluate_severity_and_pure_premium_on_reordered_data(task0):
    _, test = task0.split()
    order = np.arange(len(test))[::-1]
    reordered = _dataset(task0, test.policy_id[order])
    pred = np.linspace(1_000.0, 3_000.0, len(test))
    for method, scale in (
        (task0.evaluate_severity, 1.0),
        (task0.evaluate_pure_premium, 0.1),
    ):
        a = method(pred * scale, on=test).to_dict()
        b = method(pred[order] * scale, on=reordered).to_dict()
        for key in ("score", "excess", "best_constant", "observed_deviance", "gini"):
            assert a[key] == pytest.approx(b[key], rel=1e-12), (method.__name__, key)
        assert (a["n_policies"], a["n_claims"]) == (b["n_policies"], b["n_claims"])


def test_evaluate_severity_and_pure_premium_ignore_x_and_claims_of_on(task2):
    _, test = task2.split()
    pred = np.linspace(1_000.0, 3_000.0, len(test))
    bare = _dataset(task2, test.policy_id)
    assert task2.evaluate_severity(pred, on=bare) == task2.evaluate_severity(pred, on=test)
    assert task2.evaluate_pure_premium(pred, on=bare) == task2.evaluate_pure_premium(pred, on=test)
    # A dataset with other (valid) claims is still evaluated with the task's own claims.
    claims = _claims(test).copy()
    claims["amount"] = 1.0
    edited = _dataset(task2, test.policy_id, claims=claims)
    assert task2.evaluate_severity(pred, on=edited) == task2.evaluate_severity(pred, on=test)
    assert task2.evaluate_pure_premium(pred, on=edited) == task2.evaluate_pure_premium(
        pred, on=test
    )


def test_evaluate_severity_on_policies_without_claims(task0):
    ids = np.flatnonzero(task0.data.claim_count == 0)[:50] + 1
    data = _dataset(task0, ids)
    report = task0.evaluate_severity(np.full(ids.size, 2_000.0), on=data)
    assert report.n_claims == 0
    assert np.isnan(report.observed_deviance)
    assert np.isnan(report.oracle_observed_deviance)
    assert report == _expected_severity(task0, ids, np.full(ids.size, 2_000.0))
    premium = task0.evaluate_pure_premium(np.full(ids.size, 200.0), on=data)
    assert premium == _expected_pure_premium(task0, ids, np.full(ids.size, 200.0), 1.5)


@pytest.mark.parametrize("level", [0, 2])
def test_oracle_scores_one_and_the_best_constant_zero_for_severity_and_pure_premium(level):
    task = make_task(level, n_policies=5_000, dgp_seed=5, seed=11)
    _, test = task.split()
    truth = task.truth(test)
    oracle = task.evaluate_severity(truth["mu_true"], on=test)
    assert (oracle.excess, oracle.score, oracle.gini_ratio) == (0.0, 1.0, 1.0)
    constant = task.evaluate_severity(np.full(len(test), oracle.best_constant), on=test)
    assert (constant.score, constant.gini) == (0.0, 0.0)
    for power in (1.2, 1.5, 1.8):
        oracle = task.evaluate_pure_premium(truth["pp_true"], on=test, power=power)
        assert (oracle.excess, oracle.score, oracle.gini_ratio) == (0.0, 1.0, 1.0)
        best = np.full(len(test), oracle.best_constant)
        constant = task.evaluate_pure_premium(best, on=test, power=power)
        assert (constant.score, constant.gini) == (0.0, 0.0)
    # The product of the true frequency and the true severity is the true pure premium.
    product = truth["lambda_true"] * truth["mu_true"]
    assert task.evaluate_pure_premium(product, on=test).score == 1.0


def test_severity_and_pure_premium_evaluation_reject_foreign_datasets(task0):
    _, test = task0.split()
    pred = np.full(len(test), 2_000.0)
    for method in (task0.evaluate_severity, task0.evaluate_pure_premium):
        name = f"Task.{method.__name__}"
        with pytest.raises(TypeError, match=f"{name} expects a Dataset of this task"):
            method(pred, on=test.to_frame())  # type: ignore[arg-type]
        counts = test.claim_count.copy()
        counts[5] += 1
        with pytest.raises(ValueError, match="the claim_count of 1 of its 600 policies differs"):
            method(pred, on=_dataset(task0, test.policy_id, claim_count=counts))
        unknown = _dataset(task0, test.policy_id, policy_id=test.policy_id + N)
        with pytest.raises(ValueError, match="does not belong to this task"):
            method(pred, on=unknown)
        empty = _dataset(task0, test.policy_id[:0])
        with pytest.raises(ValueError, match="no policies"):
            method([], on=empty)


@pytest.mark.parametrize(
    ("method", "name"),
    [("evaluate_severity", "pred_severity"), ("evaluate_pure_premium", "pred_premium")],
)
@pytest.mark.parametrize(
    ("pred", "error", "message"),
    [
        (np.full(599, 2_000.0), ValueError, "{} has length 599 but the data has 600"),
        (np.full((600, 1), 2_000.0), ValueError, "{} must be one-dimensional"),
        (np.r_[np.nan, np.full(599, 2_000.0)], ValueError, "{} must be finite"),
        (np.r_[0.0, np.full(599, 2_000.0)], ValueError, "{} must be strictly positive"),
        (np.full(600, "a"), TypeError, "{} must contain real numbers"),
    ],
)
def test_severity_and_pure_premium_evaluation_reject_bad_predictions(
    task0, method, name, pred, error, message
):
    _, test = task0.split()
    with pytest.raises(error, match=message.format(name)):
        getattr(task0, method)(pred, on=test)


@pytest.mark.parametrize(
    ("power", "error", "message"),
    [
        (2.0, ValueError, r"power must be in \(1, 2\), got 2.0"),
        (1, ValueError, r"power must be in \(1, 2\), got 1"),
        (float("nan"), ValueError, r"power must be in \(1, 2\)"),
        ("1.5", TypeError, "power must be a real number"),
    ],
)
def test_evaluate_pure_premium_rejects_bad_powers(task0, power, error, message):
    _, test = task0.split()
    with pytest.raises(error, match=message):
        task0.evaluate_pure_premium(np.full(len(test), 200.0), on=test, power=power)


# --- card ------------------------------------------------------------------------------


def test_card_statistics_describe_the_portfolio(task2):
    achieved = task2.card().calibration["achieved"]
    data = task2.data
    truth = task2.truth(data)
    lam = truth["lambda_true"].to_numpy()
    mu = truth["mu_true"].to_numpy()
    pp = truth["pp_true"].to_numpy()
    amount = _claims(data)["amount"].to_numpy()
    e = data.exposure
    total = e.sum()
    n_claims = data.claim_count.sum()
    assert achieved["n_claims"] == int(n_claims)
    assert achieved["total_exposure"] == pytest.approx(total, rel=1e-12)
    assert achieved["observed_frequency"] == pytest.approx(n_claims / total)
    assert achieved["expected_frequency"] == pytest.approx((e * lam).sum() / total)
    assert achieved["claim_share"] == pytest.approx(np.mean(data.claim_count > 0))
    assert achieved["mean_exposure"] == pytest.approx(e.mean())
    assert achieved["full_year_share"] == pytest.approx(np.mean(e == 1.0))
    assert achieved["sd_log_lambda"] == pytest.approx(np.std(np.log(lam)))
    oracle = task2.evaluate(lam, on=data)
    assert achieved["oracle_gini"] == pytest.approx(oracle.oracle_gini, rel=1e-12)
    # The severity statistics of spec §10.6.
    assert achieved["total_amount"] == pytest.approx(amount.sum(), rel=1e-12)
    assert achieved["observed_severity"] == pytest.approx(amount.sum() / n_claims, rel=1e-12)
    assert achieved["expected_severity"] == pytest.approx(
        (e * lam * mu).sum() / (e * lam).sum(), rel=1e-12
    )
    assert achieved["observed_pure_premium"] == pytest.approx(amount.sum() / total, rel=1e-12)
    assert achieved["expected_pure_premium"] == pytest.approx((e * pp).sum() / total, rel=1e-12)
    assert achieved["sd_log_mu"] == pytest.approx(np.std(np.log(mu)), rel=1e-12)
    assert achieved["largest_claim_share"] == pytest.approx(amount.max() / amount.sum(), rel=1e-12)
    assert 0.0 < achieved["largest_claim_share"] < 1.0


def test_card_statistics_without_claims():
    task = make_task(0, n_policies=5, dgp_seed=5, seed=0)
    assert int(task.data.claim_count.sum()) == 0
    achieved = task.card().calibration["achieved"]
    assert achieved["n_claims"] == 0
    assert achieved["total_amount"] == 0.0
    assert achieved["observed_pure_premium"] == 0.0
    assert achieved["observed_severity"] is None
    assert achieved["largest_claim_share"] is None
    assert achieved["expected_severity"] > 0.0
    assert '"observed_severity": null' in task.card().to_json()


# --- end to end ------------------------------------------------------------------------


def test_smoke_glm_end_to_end():
    pytest.importorskip("statsmodels")
    from insbench.baselines import PoissonGLM

    task = make_task(0, n_policies=5_000, dgp_seed=1, seed=2)
    train, test = task.split()
    report = task.evaluate(PoissonGLM().fit(train).predict(test), on=test)
    assert 0.0 < report.score <= 1.0
    assert report.n_policies == 1_000
