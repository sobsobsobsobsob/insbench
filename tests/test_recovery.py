"""Tests of the coefficient-recovery helper (spec 8.4, D-018)."""

import numpy as np
import pandas as pd
import pytest

from insbench import Dataset, Task, make_task
from insbench.baselines import CoefficientRecovery, Null, coefficient_recovery
from insbench.portfolio import DESIGN_COLUMNS

pytest.importorskip("statsmodels")

from insbench.baselines import PoissonGLM

N = 20_000


@pytest.fixture(scope="module")
def task() -> Task:
    return make_task(0, n_policies=N, dgp_seed=4, seed=6)


@pytest.fixture(scope="module")
def recovery(task) -> CoefficientRecovery:
    return coefficient_recovery(task)


def test_table_compares_estimates_with_the_truth(task, recovery):
    table = recovery.table
    assert list(table.columns) == ["estimate", "std_error", "true", "z", "within_2se"]
    assert table.index.tolist() == list(DESIGN_COLUMNS)
    truth = task.card().linear_coefficients
    assert table["true"].tolist() == [truth[name] for name in DESIGN_COLUMNS]
    assert (table["std_error"] > 0).all()
    z = (table["estimate"] - table["true"]) / table["std_error"]
    assert np.allclose(table["z"], z, rtol=1e-12, atol=0.0)
    assert table["within_2se"].tolist() == (z.abs() <= 2.0).tolist()
    assert recovery.share_within_2se == pytest.approx(table["within_2se"].mean())
    assert recovery.df == len(DESIGN_COLUMNS)
    assert 0.0 <= recovery.p_value <= 1.0


def test_default_model_is_a_glm_on_the_training_part(task, recovery):
    train, _ = task.split()
    model = PoissonGLM().fit(train)
    again = coefficient_recovery(task, model)
    assert again.table.equals(recovery.table)
    assert again.wald == recovery.wald
    assert np.array_equal(recovery.table["estimate"].to_numpy(), model.params.to_numpy())
    assert np.array_equal(recovery.table["std_error"].to_numpy(), model.std_errors.to_numpy())


def test_wald_statistic_is_the_quadratic_form(task, recovery):
    model = PoissonGLM().fit(task.split()[0])
    difference = model.params.to_numpy() - recovery.table["true"].to_numpy()
    covariance = model.covariance.to_numpy()
    expected = difference.dot(np.linalg.solve(covariance, difference))
    assert recovery.wald == pytest.approx(expected, rel=1e-8)


def test_noise_features_have_a_true_coefficient_of_zero():
    task = make_task(0, n_policies=N, dgp_seed=4, seed=6, overrides={"n_noise_features": 3})
    recovery = coefficient_recovery(task)
    names = ["aux_01", "aux_02", "aux_03"]
    assert recovery.table.index.tolist() == [*DESIGN_COLUMNS, *names]
    assert recovery.table.loc[names, "true"].tolist() == [0.0, 0.0, 0.0]
    assert recovery.df == len(DESIGN_COLUMNS) + 3


def test_unidentified_coefficients_are_left_out(task):
    train, _ = task.split()
    keep = np.flatnonzero((train.X["region"] != "R20").to_numpy())
    without = Dataset(
        policy_id=train.policy_id[keep],
        X=train.X.iloc[keep].reset_index(drop=True),
        exposure=train.exposure[keep],
        claim_count=train.claim_count[keep],
    )
    recovery = coefficient_recovery(task, PoissonGLM().fit(without))
    row = recovery.table.loc["region[R20]"]
    assert np.isnan(row["std_error"])
    assert np.isnan(row["z"])
    assert not row["within_2se"]
    assert recovery.df == len(DESIGN_COLUMNS) - 1
    identified = recovery.table.drop(index="region[R20]")
    assert recovery.share_within_2se == pytest.approx(identified["within_2se"].mean())


class _NoCovariance(PoissonGLM):
    """A GLM whose covariance is NaN, as after a fit on a rank-deficient design."""

    @property
    def covariance(self) -> pd.DataFrame:
        covariance = super().covariance
        return covariance * np.nan


def test_a_model_without_covariance_is_refused(task):
    model = _NoCovariance().fit(task.split()[0])
    with pytest.raises(ValueError, match="the covariance of the model is not available"):
        coefficient_recovery(task, model)


@pytest.mark.parametrize(
    ("level", "overrides"),
    [(1, None), (2, None), (0, {"weights": (0.9, 0.1, 0.0)})],
)
def test_a_truth_that_is_not_log_linear_is_refused(level, overrides):
    task = make_task(level, n_policies=200, overrides=overrides)
    with pytest.raises(ValueError, match="needs a log-linear truth"):
        coefficient_recovery(task)


def test_bad_arguments(task):
    with pytest.raises(TypeError, match="task must be an insbench Task"):
        coefficient_recovery(task.data)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="model must be a fitted PoissonGLM"):
        coefficient_recovery(task, Null().fit(task.data))  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="not fitted"):
        coefficient_recovery(task, PoissonGLM())


def test_str(recovery):
    text = str(recovery)
    assert text.startswith("coefficient recovery: Wald = ")
    assert f"on {recovery.df} df" in text
    assert "intercept" in text


@pytest.mark.slow
def test_wald_p_value_on_an_acceptance_world():
    task = make_task(0, n_policies=200_000, dgp_seed=1000, seed=0)
    recovery = coefficient_recovery(task)
    assert recovery.df == len(DESIGN_COLUMNS)
    assert recovery.p_value >= 0.001, str(recovery)
