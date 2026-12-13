"""Tests of the coefficient-recovery helper (spec 8.4, D-018).

The tests that fit a GLM need statsmodels and skip without it; the argument
checks need no model and run in every environment.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from insbench import Dataset, Task, make_task
from insbench.baselines import CoefficientRecovery, Null, PoissonGLM, coefficient_recovery
from insbench.portfolio import DESIGN_COLUMNS

N = 20_000
GATE = 0.001
"""The acceptance gate of D-018: a recovery passes with a Wald p-value of at least 0.001."""


def needs_statsmodels() -> None:
    pytest.importorskip("statsmodels")


@pytest.fixture(scope="module")
def task() -> Task:
    return make_task(0, n_policies=N, dgp_seed=4, seed=6)


@pytest.fixture(scope="module")
def recovery(task) -> CoefficientRecovery:
    needs_statsmodels()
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
    # The p-value is the upper tail of the chi-squared distribution: a large statistic
    # (estimates far from the truth) must give a small p-value.
    assert recovery.p_value == chi2.sf(recovery.wald, recovery.df)


def test_a_glm_of_another_world_fails_the_gate(task):
    needs_statsmodels()
    # Negative control: the coefficients of another world (dgp_seed 5) differ from those of
    # this one by draws of the coefficient prior, so at 20,000 policies their distance is
    # many standard errors and the Wald test rejects. Measured: p = 4.5e-11 here, and 1.9e-6
    # and 3.1e-9 for the worlds 6 and 7, all far below the gate of 0.001.
    other = make_task(0, n_policies=N, dgp_seed=5, seed=6)
    recovery = coefficient_recovery(task, PoissonGLM().fit(other.split()[0]))
    assert recovery.p_value < GATE, str(recovery)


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
    needs_statsmodels()
    task = make_task(0, n_policies=N, dgp_seed=4, seed=6, overrides={"n_noise_features": 3})
    recovery = coefficient_recovery(task)
    names = ["aux_01", "aux_02", "aux_03"]
    assert recovery.table.index.tolist() == [*DESIGN_COLUMNS, *names]
    assert recovery.table.loc[names, "true"].tolist() == [0.0, 0.0, 0.0]
    assert recovery.df == len(DESIGN_COLUMNS) + 3


def test_unidentified_coefficients_are_left_out(task):
    needs_statsmodels()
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


def test_a_level_without_training_claims_is_left_out():
    needs_statsmodels()
    # In this small task the 52 training policies of region R18 have no claim, so the
    # maximum-likelihood estimate of its coefficient is minus infinity: the GLM sets it to 0
    # with a NaN covariance and warns, and the test leaves it out.
    task = make_task(0, n_policies=3000, dgp_seed=7, seed=1)
    with pytest.warns(RuntimeWarning, match=r"\['region\[R18\]'\] have no claims"):
        recovery = coefficient_recovery(task)
    row = recovery.table.loc["region[R18]"]
    assert row["estimate"] == 0.0
    assert np.isnan(row["std_error"])
    assert np.isnan(row["z"])
    assert recovery.df == len(DESIGN_COLUMNS) - 1


def test_a_model_without_covariance_is_refused(task):
    needs_statsmodels()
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


def test_an_unfitted_model_is_refused(task):
    needs_statsmodels()
    with pytest.raises(RuntimeError, match="not fitted"):
        coefficient_recovery(task, PoissonGLM())


def test_str(recovery):
    text = str(recovery)
    assert text.startswith("coefficient recovery: Wald = ")
    assert f"on {recovery.df} df" in text
    assert "intercept" in text


@pytest.mark.slow
def test_wald_p_value_on_an_acceptance_world():
    needs_statsmodels()
    task = make_task(0, n_policies=200_000, dgp_seed=1000, seed=0)
    recovery = coefficient_recovery(task)
    assert recovery.df == len(DESIGN_COLUMNS)
    assert recovery.p_value >= GATE, str(recovery)
