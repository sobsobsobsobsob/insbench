"""Tests of the class ceilings: definition, solver, designs, Task.ceilings and the result object.

Thresholds and the arguments behind them:

* Newton's method stops when the step changes log mu by less than
  STEP_TOLERANCE = 1e-10 on every policy and applies that last step. Excess is
  stationary at
  the minimiser, so the remaining error enters the excess only to second order
  (about 1e-20 relative); everything else is rounding of sums of n terms
  (at most n * eps, about 2e-12 relative for n = 20,000, typically 1e-15).
* A truth inside a class is its own projection, so that class's ceiling is 1
  up to these errors: tested with 1e-9 (the design's threshold), which leaves
  a margin of several orders of magnitude.
"""

import json
import math
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import insbench.ceilings as ceilings_module
from insbench import Ceilings, Dataset, Task, make_task
from insbench.ceilings import (
    INTEGER_FEATURES,
    N_SPLINE_KNOTS,
    additive_class_design,
    class_ceilings,
    kl_projection,
    linear_class_design,
)
from insbench.metrics import best_constant, excess_deviance, score
from insbench.portfolio import CATEGORIES, DESIGN_COLUMNS, linear_design, transform

N = 20_000


@pytest.fixture(scope="module")
def task0() -> Task:
    return make_task(0, n_policies=N, dgp_seed=3, seed=8)


@pytest.fixture(scope="module")
def task2() -> Task:
    return make_task(2, n_policies=N, dgp_seed=3, seed=8)


@pytest.fixture(scope="module")
def small2() -> Task:
    return make_task(2, n_policies=5_000, dgp_seed=11, seed=2)


def _truth(task: Task, data: Dataset) -> np.ndarray:
    return task.truth(data)["lambda_true"].to_numpy()


def _shuffle(n: int) -> np.ndarray:
    """A fixed permutation of range(n) that moves almost every position (7919 is prime)."""
    assert math.gcd(n, 7919) == 1
    return (np.arange(n) * 7919) % n


def _permuted(data: Dataset, order: np.ndarray) -> Dataset:
    features = data.X.take(order)
    features.index = pd.RangeIndex(order.size)
    return Dataset(
        policy_id=data.policy_id[order],
        X=features,
        exposure=data.exposure[order],
        claim_count=data.claim_count[order],
    )


# --- definition ----------------------------------------------------------------------


def test_level_0_linear_ceiling_is_one(task0):
    # Level 0 is log-linear in the 39 columns of the linear design (spec §8.4): the truth is
    # its own projection, and the additive class contains the linear one.
    ceilings = task0.ceilings(on=task0.data)
    assert ceilings.n_policies == N
    assert ceilings.linear >= 1.0 - 1e-9
    assert ceilings.additive >= 1.0 - 1e-9
    assert ceilings.linear <= 1.0
    assert ceilings.additive <= 1.0


@pytest.mark.parametrize("level", [0, 1, 2])
def test_ceilings_lie_in_the_unit_interval_and_additive_is_not_below_linear(level):
    task = make_task(level, n_policies=N, dgp_seed=7, seed=1)
    _, test = task.split()
    ceilings = task.ceilings(on=test)
    for value in (ceilings.linear, ceilings.additive):
        assert 0.0 <= value <= 1.0
    # The linear class is a subset of the additive one; both minima are exact up to
    # second-order convergence errors and rounding (module docstring).
    assert ceilings.additive >= ceilings.linear - 1e-12
    assert (
        ceilings.linear_excess >= ceilings.additive_excess - 1e-12 * ceilings.best_constant_excess
    )
    # the fields are consistent with the definition of the Score
    assert ceilings.linear == pytest.approx(
        1.0 - ceilings.linear_excess / ceilings.best_constant_excess, abs=1e-15
    )
    assert ceilings.additive == pytest.approx(
        1.0 - ceilings.additive_excess / ceilings.best_constant_excess, abs=1e-15
    )


def test_best_constant_excess_is_the_reports(task2):
    # Excess and c* come from insbench.metrics: the same numbers as in Task.evaluate.
    _, test = task2.split()
    lam = _truth(task2, test)
    constant = best_constant(lam, test.exposure)
    report = task2.evaluate(np.full(len(test), constant), on=test)
    assert task2.ceilings(on=test).best_constant_excess == report.best_constant_excess


def test_a_fitted_glm_stays_below_the_linear_ceiling():
    # PoissonGLM predicts exp(X_lin theta) with the 39 columns of the linear design (no noise
    # features here), a member of the linear class: its test Excess is at least the class
    # minimum, so its Score is at most the linear ceiling (up to rounding).
    pytest.importorskip("statsmodels")
    from insbench.baselines import PoissonGLM

    task = make_task(1, n_policies=N, dgp_seed=4, seed=4, overrides={"n_noise_features": 0})
    train, test = task.split()
    glm_score = task.evaluate(PoissonGLM().fit(train).predict(test), on=test).score
    ceilings = task.ceilings(on=test)
    assert glm_score <= ceilings.linear + 1e-12
    assert ceilings.linear <= ceilings.additive + 1e-12


def test_constructed_additive_truth_reaches_additive_ceiling_one(task0):
    # Any function of an integer feature, a linear function of log density and level effects
    # lie in the additive class, so the truth is its own projection there. The U shape in
    # driver_age and the zigzag in vehicle_power are not linear in any t_j, so the linear
    # class misses part of the variation.
    features, exposure = task0.data.X, task0.data.exposure
    age = features["driver_age"].to_numpy().astype(float)
    power = features["vehicle_power"].to_numpy()
    log_density = transform("density", features["density"])
    brand = features["vehicle_brand"].cat.codes.to_numpy()
    log_lam = (
        np.log(0.1)
        + 0.6 * ((age - 50.0) / 18.0) ** 2
        + 0.3 * np.where(power % 2 == 0, 1.0, -1.0)
        + 0.15 * log_density
        + 0.05 * brand
    )
    ceilings = class_ceilings(features, np.exp(log_lam), exposure)
    assert ceilings.additive >= 1.0 - 1e-9
    assert ceilings.linear < 0.9  # about 0.4: a large part of the truth is not linear


def test_the_projection_on_a_one_way_design_is_the_group_mean(small2):
    # With an intercept and indicators of one factor the class is "any value per group", and
    # the first-order condition sum_{i in g} e_i (mu_g - lambda_i) = 0 gives the
    # exposure-weighted mean of lambda in each group.
    data = small2.data
    lam = _truth(small2, data)
    power = data.X["vehicle_power"].to_numpy()
    levels, codes = np.unique(power, return_inverse=True)
    design = np.column_stack(
        [np.ones(len(data)), *(codes == k for k in range(1, levels.size))]
    ).astype(float)
    projection = kl_projection(design, lam, data.exposure)
    expected = (
        np.bincount(codes, weights=data.exposure * lam) / np.bincount(codes, weights=data.exposure)
    )[codes]
    # Every row has two entries equal to 1, so a coefficient error below the last step
    # (1e-10) moves log mu by less than 2e-10: a first-order bound; Newton's quadratic
    # convergence leaves far less.
    np.testing.assert_allclose(projection.rate, expected, rtol=2e-10)
    assert projection.rank == levels.size


# --- solver --------------------------------------------------------------------------


@pytest.mark.parametrize("build", [linear_class_design, additive_class_design])
def test_kkt_conditions_hold_at_the_projection(small2, build):
    # At the minimiser the gradient B'(e (mu - lambda)) vanishes for every column, also for
    # the columns dropped as linear combinations of others. After the last Newton step
    # (every coefficient below 1e-10) it is of second order in that step, about 1e-15 of the
    # sum of the absolute terms; rounding of the sparse sums adds at most n * eps = 6e-13.
    _, test = small2.split(test_size=0.8)
    lam = _truth(small2, test)
    e = test.exposure
    design, _ = build(test.X)
    projection = kl_projection(design, lam, e)
    mu = projection.rate
    gradient = design.T @ (e * (mu - lam))
    scale = abs(design).T @ (e * (mu + lam))
    assert np.all(np.abs(gradient) <= 1e-11 * scale)
    assert projection.n_iterations >= 2  # the truth is not in the class: Newton steps were taken


def test_rank_deficient_designs_give_the_same_projection(small2):
    # Zero columns and linear combinations of other columns do not change the class.
    data = small2.data
    lam = _truth(small2, data)
    e = data.exposure
    full, _ = linear_class_design(data.X)
    dense = full.toarray()
    padded = np.column_stack([dense, np.zeros(len(data)), dense[:, 3] - 2.0 * dense[:, 0], dense])
    base = kl_projection(dense, lam, e)
    wide = kl_projection(padded, lam, e)
    assert wide.rank == base.rank == np.linalg.matrix_rank(dense)
    # Both runs find the same unique minimiser up to their last steps (below 1e-10 per
    # coefficient). The rows of the linear design have an L1 norm below 250, so log mu
    # differs by less than 2 * 250 * 1e-10 = 5e-8 at first order.
    np.testing.assert_allclose(wide.rate, base.rate, rtol=5e-8)


def test_more_columns_than_policies(task2):
    # 30 policies and about 100 additive columns. The additive design has full row rank
    # (checked), so its class holds every vector of log rates and interpolates the truth.
    data = _permuted(task2.data, np.arange(30))
    assert np.linalg.matrix_rank(additive_class_design(data.X)[0].toarray()) == 30
    ceilings = task2.ceilings(on=data)
    assert ceilings.additive >= 1.0 - 1e-9
    assert 0.0 <= ceilings.linear <= 1.0


# Twelve policies, a straight line in their position, rates spread over a factor of 400: the full
# Newton step from the least-squares start overshoots and has to be halved.
_SPREAD = 0.1 * np.exp(
    [-2.209, -0.489, -1.446, 1.797, 0.119, -0.877, -2.346, -0.772, 0.024, -0.827, 3.882, 3.02]
)
_LINE = np.column_stack([np.ones(12), np.arange(12) / 12])


def test_step_halving_reaches_the_minimiser():
    lam, e = _SPREAD, np.ones(12)
    design = sparse.csr_array(_LINE)
    transposed = sparse.csr_array(design.T)
    # the full first Newton step increases the objective (so it is halved) ...
    theta = ceilings_module._newton_step(
        ceilings_module._gram(design, transposed, e), transposed @ (e * np.log(lam))
    )
    eta = design @ theta
    mu = np.exp(eta)
    step = ceilings_module._newton_step(
        ceilings_module._gram(design, transposed, e * mu), transposed @ (e * (mu - lam))
    )
    full = eta - design @ step
    assert np.sum(e * (np.exp(full) - lam * full)) > np.sum(e * (mu - lam * eta))
    # ... and the projection still ends at the minimiser: the gradient vanishes (the
    # objective is convex, so that characterises it), to rounding of 12-term sums.
    projection = kl_projection(_LINE, lam, e)
    gradient = _LINE.T @ (e * (projection.rate - lam))
    scale = np.abs(_LINE).T @ (e * (projection.rate + lam))
    assert np.all(np.abs(gradient) <= 1e-13 * scale)


def test_convergence_does_not_depend_on_the_scale_of_a_column():
    # A column with tiny entries has a coefficient that rounding cannot pin down (its
    # Newton step stays far above 1e-10), while its share of log mu is settled. The
    # stopping test is on log mu, so rescaling a column changes neither the outcome nor
    # the projection (a test on the coefficients did not converge on such a column).
    rng = np.random.default_rng(3)
    n = 400
    x = rng.uniform(-1.0, 1.0, n)
    tiny = np.zeros(n)
    tiny[:7] = rng.uniform(0.5, 1.0, 7)
    lam = np.exp(-2.0 + 0.5 * x + 0.3 * tiny + 0.1 * np.sin(5 * x))
    e = rng.uniform(0.1, 1.0, n)
    unit = np.column_stack([np.ones(n), x, tiny])
    for factor in (1.0, 1e-7, 1e-10, 1e7):
        design = unit * np.array([1.0, 1.0, factor])
        projection = kl_projection(design, lam, e)
        reference = kl_projection(unit, lam, e)
        np.testing.assert_allclose(projection.rate, reference.rate, rtol=1e-12)
        assert projection.n_iterations <= 10


def test_projection_reports_non_convergence(small2, monkeypatch):
    _, test = small2.split()
    design, _ = linear_class_design(test.X)
    monkeypatch.setattr(ceilings_module, "MAX_ITERATIONS", 1)
    with pytest.raises(RuntimeError, match="did not converge in 1 Newton iterations"):
        kl_projection(design, _truth(small2, test), test.exposure)


def test_projection_reports_a_failed_line_search(monkeypatch):
    # Only the full step may be tried: the overshooting first step of _SPREAD is rejected.
    monkeypatch.setattr(ceilings_module, "_MAX_TRIALS", 1)
    with pytest.raises(RuntimeError, match="no step that decreases the objective"):
        kl_projection(_LINE, _SPREAD, np.ones(12))


def test_newton_step_refuses_a_matrix_that_is_not_positive_definite():
    with pytest.raises(RuntimeError, match="not positive definite"):
        ceilings_module._newton_step(np.array([[1.0, 2.0], [2.0, 1.0]]), np.ones(2))


def test_projection_validates_its_input():
    design = np.ones((3, 1))
    with pytest.raises(ValueError, match="strictly positive"):
        kl_projection(design, np.array([0.1, 0.0, 0.2]), np.ones(3))
    with pytest.raises(ValueError, match="one row per policy"):
        kl_projection(np.ones((2, 1)), np.full(3, 0.1), np.ones(3))
    with pytest.raises(ValueError, match="finite"):
        kl_projection(np.array([[1.0], [np.inf], [1.0]]), np.full(3, 0.1), np.ones(3))
    with pytest.raises(ValueError, match="no non-zero column"):
        kl_projection(np.zeros((3, 2)), np.full(3, 0.1), np.ones(3))


def test_class_ceilings_validates_its_input(small2):
    data = small2.data
    lam = _truth(small2, data)
    with pytest.raises(TypeError, match="DataFrame"):
        class_ceilings(data.X.to_numpy(), lam, data.exposure)
    with pytest.raises(ValueError, match=r"lacks the columns \['density'\]"):
        class_ceilings(data.X.drop(columns="density"), lam, data.exposure)
    with pytest.raises(ValueError, match="rows but lambda_true"):
        class_ceilings(data.X.iloc[:10], lam, data.exposure)
    with pytest.raises(ValueError, match="exposure"):
        class_ceilings(data.X, lam, -data.exposure)


# --- designs -------------------------------------------------------------------------


def test_linear_class_design_is_the_linear_design(task2):
    features = task2.data.X.iloc[:2_000]
    design, columns = linear_class_design(features)
    assert sparse.issparse(design)
    assert columns == DESIGN_COLUMNS
    np.testing.assert_array_equal(design.toarray(), linear_design(features)[0])


def test_additive_class_design_columns(small2):
    features = small2.data.X
    design, columns = additive_class_design(features)
    dense = design.toarray()
    assert design.shape == (len(features), len(columns))
    assert columns[0] == "intercept"
    assert np.all(dense[:, 0] == 1.0)
    assert np.all(np.any(dense != 0.0, axis=0))  # no zero column
    for name in INTEGER_FEATURES:
        values = features[name].to_numpy()
        distinct, counts = np.unique(values, return_counts=True)
        reference = distinct[np.argmax(counts)]
        expected = [f"{name}[{value}]" for value in distinct if value != reference]
        assert [c for c in columns if c.startswith(f"{name}[")] == expected
        for value in distinct[distinct != reference]:
            np.testing.assert_array_equal(
                dense[:, columns.index(f"{name}[{value}]")], (values == value).astype(float)
            )
    for name in ("vehicle_brand", "fuel", "region"):
        present = [level for level in CATEGORIES[name] if (features[name] == level).any()]
        assert [c for c in columns if c.startswith(f"{name}[")] == [
            f"{name}[{level}]" for level in present[1:]
        ]
    splines = [c for c in columns if c.startswith("density[")]
    assert len(splines) == N_SPLINE_KNOTS + 3  # 20 interior knots, cubic, first one dropped
    # the B-splines with the dropped first one sum to one: here the first is (1 - row sum)
    first = 1.0 - dense[:, [columns.index(c) for c in splines]].sum(axis=1)
    assert np.all(first >= -1e-12)
    assert np.all(first <= 1.0 + 1e-12)


def test_additive_class_contains_the_linear_class(small2):
    # Indicators span every function of an integer feature and cubic B-splines reproduce
    # linear functions of log density: every linear-design column lies in the span of the
    # additive design. That design is rank deficient here (rare values held by the same
    # policies); lstsq drops the singular values below eps * max(n, p) * s_max, and the
    # residual of a vector of the span is rounding amplified by the condition number of the
    # retained part (about 3e2 here): of the order of 1e-13, far below 1e-8.
    features = small2.data.X.iloc[:3_000]
    additive = additive_class_design(features)[0]
    linear = linear_design(features)[0]
    coef, *_ = np.linalg.lstsq(additive.toarray(), linear, rcond=None)
    # a sparse product: numpy 2.1's dense matmul raises spurious FP warnings on macOS
    residual = linear - additive @ coef
    assert np.max(np.abs(residual)) <= 1e-8 * np.max(np.abs(linear))


def test_designs_of_an_empty_frame(small2):
    empty = small2.data.X.iloc[:0]
    assert linear_class_design(empty)[0].shape == (0, len(DESIGN_COLUMNS))
    design, columns = additive_class_design(empty)
    assert design.shape == (0, 1)
    assert columns == ("intercept",)


def test_spline_knots_are_quantiles_without_duplicates():
    x = np.arange(42, dtype=float)
    knots = ceilings_module._spline_knots(x)
    # quantile j / 21 of 0..41 is the value at position ceil(2 j) - 1 = 2 j - 1
    np.testing.assert_array_equal(knots[4:-4], 2.0 * np.arange(1, 21) - 1.0)
    np.testing.assert_array_equal(knots[:4], 0.0)
    np.testing.assert_array_equal(knots[-4:], 41.0)
    ties = np.repeat([0.0, 1.0, 2.0], [10, 30, 2])
    np.testing.assert_array_equal(ceilings_module._spline_knots(ties)[4:-4], [1.0])
    assert ceilings_module._spline_knots(np.full(5, 3.0)).size == 0


def test_designs_depend_on_the_set_of_policies_not_their_order(small2):
    features = small2.data.X
    order = _shuffle(len(features))
    shuffled = features.take(order)
    shuffled.index = pd.RangeIndex(len(features))
    for build in (linear_class_design, additive_class_design):
        design, columns = build(features)
        moved, moved_columns = build(shuffled)
        assert moved_columns == columns
        np.testing.assert_array_equal(moved.toarray(), design.toarray()[order])


# --- Task.ceilings -------------------------------------------------------------------


def test_row_order_does_not_matter(task2):
    # Same class and the same unique minimiser; only rounding of the sums differs.
    _, test = task2.split()
    order = _shuffle(len(test))
    first = task2.ceilings(on=test)
    second = task2.ceilings(on=_permuted(test, order))
    assert second.linear == pytest.approx(first.linear, abs=1e-12)
    assert second.additive == pytest.approx(first.additive, abs=1e-12)
    assert second.best_constant_excess == pytest.approx(first.best_constant_excess, rel=1e-12)


def test_ceilings_are_deterministic(task2):
    _, test = task2.split()
    assert task2.ceilings(on=test) == task2.ceilings(on=test)


def test_the_tasks_features_are_used_not_those_of_the_dataset(task2):
    _, test = task2.split()
    other = Dataset(
        policy_id=test.policy_id,
        X=pd.DataFrame({"anything": np.zeros(len(test))}),
        exposure=test.exposure,
        claim_count=test.claim_count,
    )
    assert task2.ceilings(on=other) == task2.ceilings(on=test)


def test_a_resample_with_repeated_policies_is_accepted(task2):
    ids = np.array([5, 5, 9, 12, 40, 40, 40, 700])
    data = task2.data
    resample = _permuted(data, ids - 1)
    expected = class_ceilings(
        data.X.take(ids - 1), _truth(task2, data)[ids - 1], data.exposure[ids - 1]
    )
    assert task2.ceilings(on=resample) == expected


def test_ceilings_of_observed_records_are_those_of_the_clean_data():
    # Spec §13.8: the clean features and the clean exposure of each row's policy, never the
    # observed X or the recorded exposure; Ceilings.n_policies counts the rows.
    defects = {
        "missing_rate": 0.2,
        "error_rate": 0.2,
        "duplicate_rate": 0.2,
        "exposure_error_rate": 0.3,
    }
    task = make_task(2, n_policies=5_000, dgp_seed=11, seed=2, overrides=defects)
    twin = make_task(2, n_policies=5_000, dgp_seed=11, seed=2)
    train, test = task.split()
    assert task.ceilings(on=test) == twin.ceilings(on=twin.split()[1])
    clean = twin.data
    positions = np.where(train.policy_id > 10**9, train.policy_id - 10**9, train.policy_id) - 1
    assert positions.size > len(twin.split()[0])  # copies in the training part
    expected = class_ceilings(
        clean.X.take(positions), _truth(twin, clean)[positions], clean.exposure[positions]
    )
    ceilings = task.ceilings(on=train)
    assert ceilings == expected
    assert ceilings.n_policies == len(train)


def test_a_dataset_not_of_the_task_is_refused(task2):
    _, test = task2.split()
    with pytest.raises(TypeError, match=r"Task\.ceilings expects a Dataset"):
        task2.ceilings(on=test.to_frame())
    stranger = Dataset(
        policy_id=test.policy_id + N,
        X=test.X,
        exposure=test.exposure,
        claim_count=test.claim_count,
    )
    with pytest.raises(ValueError, match="does not belong to this task"):
        task2.ceilings(on=stranger)
    changed = Dataset(
        policy_id=test.policy_id,
        X=test.X,
        exposure=test.exposure * 0.5,
        claim_count=test.claim_count,
    )
    with pytest.raises(ValueError, match="exposure"):
        task2.ceilings(on=changed)
    empty = Dataset(
        policy_id=np.array([], dtype=np.int64),
        X=test.X.iloc[:0],
        exposure=np.array([], dtype=float),
        claim_count=np.array([], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="no policies"):
        task2.ceilings(on=empty)
    with pytest.raises(TypeError):
        task2.ceilings(test)  # `on` is keyword-only, as in evaluate


def test_constant_truth_gives_undefined_ceilings(task2):
    data = task2.data
    one = _permuted(data, np.array([17]))
    single = task2.ceilings(on=one)
    assert math.isnan(single.linear)
    assert math.isnan(single.additive)
    assert (single.best_constant_excess, single.linear_excess, single.additive_excess) == (
        0.0,
        0.0,
        0.0,
    )
    constant = class_ceilings(data.X.iloc[:50], np.full(50, 0.07), data.exposure[:50])
    assert math.isnan(constant.linear)
    assert constant.n_policies == 50
    assert constant.to_dict()["additive"] is None


def test_ceilings_agree_with_metrics_for_the_projection(small2):
    # The excess of the returned rate, recomputed with the public metric functions.
    _, test = small2.split()
    lam = _truth(small2, test)
    rate = kl_projection(linear_class_design(test.X)[0], lam, test.exposure).rate
    ceilings = small2.ceilings(on=test)
    assert ceilings.linear_excess == pytest.approx(
        excess_deviance(rate, lam, test.exposure), rel=1e-12
    )
    assert ceilings.linear == pytest.approx(score(rate, lam, test.exposure), abs=1e-12)


# --- the result object ---------------------------------------------------------------


def test_ceilings_object():
    ceilings = Ceilings(0.75, 0.875, 0.04, 0.01, 0.005, 1_000)
    assert repr(ceilings) == (
        "Ceilings(n_policies=1000, linear=0.7500, additive=0.8750, best_constant_excess=0.04, "
        "linear_excess=0.01, additive_excess=0.005)"
    )
    out = ceilings.to_dict()
    assert list(out) == [
        "linear",
        "additive",
        "best_constant_excess",
        "linear_excess",
        "additive_excess",
        "n_policies",
    ]
    assert json.loads(json.dumps(out, allow_nan=False)) == out
    assert pickle.loads(pickle.dumps(ceilings)) == ceilings
    assert ceilings != Ceilings(0.75, 0.875, 0.04, 0.01, 0.005, 999)
    assert ceilings != "Ceilings"
    with pytest.raises(AttributeError):
        ceilings.linear = 1.0
    nan = float("nan")
    undefined = Ceilings(nan, nan, 0.0, 0.0, 0.0, 1)
    assert undefined == Ceilings(nan, nan, 0.0, 0.0, 0.0, 1)
    assert "linear=nan" in repr(undefined)
