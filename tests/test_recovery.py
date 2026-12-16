"""Tests of the coefficient-recovery helper (spec 8.4, 10.8, D-018).

The tests that fit a GLM need statsmodels and skip without it; the argument
checks need no model and run in every environment. The severity tests use
level-0 tasks of 200,000 policies (about 9,000 training claims): the severity
is estimated from the claims only. All worlds are non-acceptance worlds
(dgp_seed below 1000), except the one marked slow test of the frequency.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from insbench import Dataset, Task, make_task
from insbench.baselines import (
    CoefficientRecovery,
    GammaGLM,
    Null,
    PoissonGLM,
    coefficient_recovery,
)
from insbench.portfolio import DESIGN_COLUMNS, linear_design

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


# --- vehicle models and postcodes (spec §12.6) ---------------------------------------

HC_WEIGHTS = [
    ({"n_vehicle_models": 24, "vehicle_model_weight": 0.15}, "vehicle_model_weight = 0.15"),
    ({"n_postcodes": 200, "postcode_weight": 0.2}, "postcode_weight = 0.2"),
    (
        {
            "n_vehicle_models": 24,
            "vehicle_model_weight": 0.1,
            "n_postcodes": 200,
            "postcode_weight": 0.3,
        },
        "vehicle_model_weight = 0.1 and postcode_weight = 0.3",
    ),
]


@pytest.mark.parametrize("target", ["frequency", "severity"])
@pytest.mark.parametrize(("overrides", "named"), HC_WEIGHTS)
def test_positive_high_cardinality_weights_are_refused(overrides, named, target):
    # Spec §12.6: both truths then carry terms outside the 39 columns of the card's
    # coefficients. Refused before a model is fitted, so no statsmodels is needed.
    task = make_task(0, n_policies=200, overrides=overrides)
    message = (
        r"needs a log-linear truth without vehicle-model and postcode effects "
        rf"\(vehicle_model_weight = postcode_weight = 0\), but this task has {named}: the "
        rf"truth of the {target} then has terms outside the linear design"
    )
    with pytest.raises(ValueError, match=message):
        coefficient_recovery(task, target=target)
    with pytest.raises(ValueError, match=message):
        coefficient_recovery(task, Null(), target=target)  # before the model is checked


@pytest.mark.parametrize("target", ["frequency", "severity"])
def test_level_3_is_refused(target):
    # Its linear weight is 0.3, and its hc weights are positive as well.
    task = make_task(3, n_policies=200, dgp_seed=3, seed=3)
    with pytest.raises(ValueError, match="needs a log-linear truth"):
        coefficient_recovery(task, target=target)


def test_vehicle_model_indicators_at_weight_0_have_a_true_coefficient_of_zero():
    needs_statsmodels()
    # Spec §12.6: with n_vehicle_models > 0 at weight 0 the default PoissonGLM is the flat GLM;
    # its 12 indicators (24 models minus one reference per brand) have the true coefficient 0
    # and take part in the Wald test. The truth is the level-0 truth, so the test keeps its
    # gate; measured p = 0.14 on this world.
    task = make_task(0, n_policies=N, dgp_seed=4, seed=6, overrides={"n_vehicle_models": 24})
    recovery = coefficient_recovery(task)
    table = recovery.table
    indicators = [name for name in table.index if name.startswith("vehicle_model[")]
    assert table.index.tolist() == [*DESIGN_COLUMNS, *indicators]
    assert len(indicators) == 24 - 12
    assert table.loc[indicators, "true"].tolist() == [0.0] * 12
    assert recovery.df == len(DESIGN_COLUMNS) + 12
    assert recovery.p_value >= GATE, str(recovery)


def test_postcode_indicators_without_training_claims_are_left_out():
    needs_statsmodels()
    # 200 postcodes on 16,000 training policies: the flat GLM drops the postcodes without
    # training claims (with its D-045 warning); they are unidentified and leave the test,
    # whose df counts the identified coefficients only. Measured p = 0.24.
    task = make_task(0, n_policies=N, dgp_seed=4, seed=6, overrides={"n_postcodes": 200})
    with pytest.warns(RuntimeWarning, match="have no claims"):
        recovery = coefficient_recovery(task)
    table = recovery.table
    indicators = [name for name in table.index if name.startswith("postcode[")]
    assert table.index.tolist() == [*DESIGN_COLUMNS, *indicators]
    assert len(indicators) == 200 - 20  # one reference postcode per region
    assert (table.loc[indicators, "true"] == 0.0).all()
    dropped = table.index[table["std_error"].isna()]
    assert len(dropped) > 0
    assert all(name.startswith("postcode[") for name in dropped)
    assert (table.loc[dropped, "estimate"] == 0.0).all()
    assert not table.loc[dropped, "within_2se"].any()
    assert recovery.df == len(table) - len(dropped)
    assert recovery.p_value >= GATE, str(recovery)


def test_the_severity_test_ignores_high_cardinality_columns_at_weight_0():
    needs_statsmodels()
    # GammaGLM ignores the hc columns, and at weight 0 the task has the same claims and
    # truth as without them (spec §12.12), so the severity recovery is the same.
    overrides = {"n_vehicle_models": 24, "n_postcodes": 200}
    plain = make_task(0, n_policies=N, dgp_seed=4, seed=6)
    wide = make_task(0, n_policies=N, dgp_seed=4, seed=6, overrides=overrides)
    assert list(wide.data.X.columns[-2:]) == ["vehicle_model", "postcode"]
    expected = coefficient_recovery(plain, target="severity")
    recovery = coefficient_recovery(wide, target="severity")
    assert recovery.table.index.tolist() == list(DESIGN_COLUMNS)
    assert recovery.table.equals(expected.table)
    assert (recovery.wald, recovery.df) == (expected.wald, expected.df)


# --- drift (spec §12.8) -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("target", "overrides", "message"),
    [
        (
            "frequency",
            {"concept_drift": 0.5},
            r"recovery of the frequency needs a truth that is log-linear in the design "
            r"\(concept_drift = 0\), but this task has concept_drift = 0\.5: the "
            r"period-average frequency then depends on the start date",
        ),
        (
            "frequency",
            {"concept_drift": 1.0, "inflation": 0.1, "covariate_drift": 1.0},
            r"concept_drift = 1\.0: the period-average frequency",
        ),
        (
            "severity",
            {"inflation": 0.1},
            r"recovery of the severity needs a mean claim amount that does not depend on the "
            r"date \(inflation = 0\), but this task has inflation = 0\.1: mu_true then carries "
            r"the price index",
        ),
        (
            "severity",
            {"inflation": 0.05, "concept_drift": 1.0},
            r"inflation = 0\.05: mu_true then carries the price index",
        ),
    ],
)
def test_a_truth_that_depends_on_the_date_is_refused(target, overrides, message):
    # Spec §12.8: refused before a model is fitted (and before the model is checked), so no
    # statsmodels is needed.
    task = make_task(0, n_policies=200, dgp_seed=3, seed=3, overrides=overrides)
    with pytest.raises(ValueError, match=message):
        coefficient_recovery(task, target=target)
    with pytest.raises(ValueError, match=message):
        coefficient_recovery(task, Null(), target=target)


@pytest.mark.parametrize(
    ("target", "overrides"),
    [
        ("frequency", {"covariate_drift": 1.0}),
        ("frequency", {"covariate_drift": 1.0, "inflation": 0.2}),  # inflation: severity only
        ("severity", {"covariate_drift": 1.0}),
        ("severity", {"concept_drift": 1.0}),
    ],
)
def test_the_accepted_drifts_pass_the_refusals(target, overrides):
    # Spec §12.8: covariate drift is accepted for both targets, inflation for the frequency,
    # and concept drift for the severity at inflation 0. Null is not a GLM, so the call gets
    # past every refusal of the task and stops at the check of the model.
    task = make_task(0, n_policies=200, dgp_seed=3, seed=3, overrides=overrides)
    expected = "PoissonGLM" if target == "frequency" else "GammaGLM"
    with pytest.raises(TypeError, match=f"model must be a fitted {expected}"):
        coefficient_recovery(task, Null(), target=target)


def test_a_glm_recovers_the_frequency_coefficients_under_covariate_drift():
    needs_statsmodels()
    # Spec §12.8: covariate drift moves only the distribution of the design; the truth is the
    # level-0 truth, log-linear in it, so the Wald test keeps its gate. Measured p = 0.35.
    task = make_task(0, n_policies=N, dgp_seed=4, seed=6, overrides={"covariate_drift": 1.0})
    recovery = coefficient_recovery(task)
    assert recovery.df == len(DESIGN_COLUMNS)
    assert recovery.p_value >= GATE, str(recovery)


@pytest.mark.parametrize(
    "overrides",
    [{"covariate_drift": 1.0}, {"concept_drift": 1.0}],
    ids=["covariate_drift", "concept_drift"],
)
def test_a_gamma_glm_recovers_the_severity_coefficients_under_drift(overrides):
    needs_statsmodels()
    # Spec §12.8: under covariate drift the severity truth and the GammaGLM specification are
    # unchanged. Under concept drift at inflation 0 mu_true is unchanged and an amount given its
    # policy follows spec §10.4, so the estimating equations stay unbiased; only the claim
    # weights move. The size of the test is that of level 0 at about 9,000 claims (see
    # test_a_gamma_glm_recovers_the_severity_coefficients_at_level_0). Measured p: 0.85
    # (covariate drift) and 0.44 (concept drift).
    task = make_task(0, n_policies=N_SEVERITY, dgp_seed=4, seed=4, overrides=overrides)
    recovery = coefficient_recovery(task, target="severity")
    assert recovery.df == len(DESIGN_COLUMNS)
    assert recovery.p_value >= GATE, str(recovery)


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


# --- severity (spec §10.8) ------------------------------------------------------------

N_SEVERITY = 200_000


@pytest.fixture(scope="module")
def severity_task() -> Task:
    return make_task(0, n_policies=N_SEVERITY, dgp_seed=4, seed=4)


@pytest.fixture(scope="module")
def severity(severity_task: Task) -> CoefficientRecovery:
    needs_statsmodels()
    return coefficient_recovery(severity_task, target="severity")


def test_severity_table_compares_with_the_severity_truth(severity_task, severity):
    table = severity.table
    assert severity.target == "severity"
    assert list(table.columns) == ["estimate", "std_error", "true", "z", "within_2se"]
    assert table.index.tolist() == list(DESIGN_COLUMNS)
    card = severity_task.card()
    truth = card.severity_linear_coefficients
    assert table["true"].tolist() == [truth[name] for name in DESIGN_COLUMNS]
    # The frequency truth is another set of numbers.
    assert table["true"].tolist() != [card.linear_coefficients[n] for n in DESIGN_COLUMNS]
    assert (table["std_error"] > 0).all()
    z = (table["estimate"] - table["true"]) / table["std_error"]
    assert np.allclose(table["z"], z, rtol=1e-12, atol=0.0)
    assert severity.df == len(DESIGN_COLUMNS)
    assert severity.p_value == chi2.sf(severity.wald, severity.df)


def test_default_severity_model_is_a_gamma_glm_on_the_training_part(severity_task, severity):
    model = GammaGLM().fit(severity_task.split()[0])
    again = coefficient_recovery(severity_task, model, target="severity")
    assert again.table.equals(severity.table)
    assert again.wald == severity.wald
    difference = model.params.to_numpy() - severity.table["true"].to_numpy()
    expected = difference.dot(np.linalg.solve(model.covariance.to_numpy(), difference))
    assert severity.wald == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("dgp_seed", [0, 1, 2, 3, 4])
def test_a_gamma_glm_recovers_the_severity_coefficients_at_level_0(dgp_seed):
    needs_statsmodels()
    # At level 0 the severity is log-linear in the design and the claim sizes have a gamma
    # body, so GammaGLM is correctly specified and W is chi-squared with 39 df in the limit.
    # At this size (about 9,000 claims) the clustered covariance is noisy and the test
    # rejects more often than its level: in 30,000 draws of the claim amounts on the tuning
    # worlds 0-199, p < 0.001 in 0.33 % (95 % interval 0.26-0.41 %; see
    # LEVEL_0_MIN_SEVERITY_WALD_P in test_acceptance.py). A correct generator then fails
    # at least one of these five worlds with probability about 1.7 % (1.3-2.0 %). The outcome is
    # fixed by the seeds; the risk applies when a change redraws the data. Measured p: 0.79,
    # 0.11, 0.998, 0.25, 0.20.
    task = make_task(0, n_policies=N_SEVERITY, dgp_seed=dgp_seed, seed=dgp_seed)
    recovery = coefficient_recovery(task, target="severity")
    assert recovery.df == len(DESIGN_COLUMNS)
    assert recovery.p_value >= GATE, str(recovery)


def test_a_gamma_glm_of_another_world_fails_the_gate(severity_task):
    needs_statsmodels()
    # Negative control, as for the frequency: the severity coefficients of world 5 differ
    # from those of world 4 by draws of the coefficient prior. Measured p for such pairs of
    # worlds at this size: 1e-36, 2e-13, 3e-39 and 7e-46, far below the gate.
    other = make_task(0, n_policies=N_SEVERITY, dgp_seed=5, seed=4)
    recovery = coefficient_recovery(
        severity_task, GammaGLM().fit(other.split()[0]), target="severity"
    )
    assert recovery.p_value < GATE, str(recovery)


def test_severity_noise_features_have_a_true_coefficient_of_zero():
    needs_statsmodels()
    task = make_task(
        0, n_policies=N_SEVERITY, dgp_seed=4, seed=4, overrides={"n_noise_features": 3}
    )
    recovery = coefficient_recovery(task, target="severity")
    names = ["aux_01", "aux_02", "aux_03"]
    assert recovery.table.index.tolist() == [*DESIGN_COLUMNS, *names]
    assert recovery.table.loc[names, "true"].tolist() == [0.0, 0.0, 0.0]
    assert recovery.df == len(DESIGN_COLUMNS) + 3
    assert recovery.p_value >= GATE, str(recovery)  # measured 0.19


@pytest.mark.parametrize(
    ("level", "overrides"),
    [(1, None), (2, None), (0, {"weights": (0.9, 0.1, 0.0)})],
)
def test_a_severity_that_is_not_log_linear_is_refused(level, overrides):
    # The severity world has the weights of the frequency world.
    task = make_task(level, n_policies=200, overrides=overrides)
    with pytest.raises(ValueError, match="needs a log-linear truth"):
        coefficient_recovery(task, target="severity")


@pytest.mark.parametrize("tail_alpha", [1.01, 1.5, 2.0])
def test_a_severity_with_infinite_variance_is_refused(tail_alpha):
    # The scores are linear in the amounts; a Pareto tail of index <= 2 has infinite
    # variance, and the Wald statistic has no chi-squared limit. Refused before fitting.
    task = make_task(0, n_policies=200, overrides={"tail_prob": 0.05, "tail_alpha": tail_alpha})
    message = (
        rf"needs claim amounts of finite variance \(tail_prob = 0 or tail_alpha > 2\), but "
        rf"this task has tail_prob = 0.05 and tail_alpha = {tail_alpha!r}"
    )
    with pytest.raises(ValueError, match=message):
        coefficient_recovery(task, target="severity")
    # The frequency is not concerned: the check of the model comes next.
    with pytest.raises(TypeError, match="model must be a fitted PoissonGLM"):
        coefficient_recovery(task, Null())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "overrides", [{"tail_prob": 0.0, "tail_alpha": 1.5}, {"tail_prob": 0.05, "tail_alpha": 2.01}]
)
def test_a_severity_with_finite_variance_is_not_refused(overrides):
    task = make_task(0, n_policies=200, overrides=overrides)
    with pytest.raises(TypeError, match="model must be a fitted GammaGLM"):
        coefficient_recovery(task, Null(target="severity"), target="severity")  # type: ignore[arg-type]


def test_the_model_must_match_the_target(task, severity_task):
    needs_statsmodels()
    train, _ = task.split()
    with pytest.raises(
        TypeError, match=r"model must be a fitted GammaGLM for target='severity', got PoissonGLM"
    ):
        coefficient_recovery(task, PoissonGLM().fit(train), target="severity")
    with pytest.raises(TypeError, match=r"model must be a fitted PoissonGLM, got GammaGLM"):
        coefficient_recovery(task, GammaGLM().fit(train))
    with pytest.raises(TypeError, match=r"model must be a fitted GammaGLM .* got Null"):
        coefficient_recovery(task, Null(target="severity").fit(train), target="severity")  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="this GammaGLM is not fitted yet"):
        coefficient_recovery(severity_task, GammaGLM(), target="severity")


def test_bad_targets(task):
    with pytest.raises(
        ValueError, match=r"target must be 'frequency' or 'severity', got 'pure_premium'"
    ):
        coefficient_recovery(task, target="pure_premium")
    with pytest.raises(ValueError, match=r"got 'severty' \(did you mean 'severity'\?\)"):
        coefficient_recovery(task, target="severty")
    with pytest.raises(TypeError, match="coefficient_recovery: target must be a str"):
        coefficient_recovery(task, target=2)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="positional"):
        coefficient_recovery(task, None, "severity")  # type: ignore[misc]


def test_severity_str(severity, recovery):
    assert str(severity).startswith("coefficient recovery (severity): Wald = ")
    assert str(recovery).startswith("coefficient recovery: Wald = ")
    assert recovery.target == "frequency"


def independent_claims_wald(task: Task, model: GammaGLM, true: np.ndarray) -> float:
    """The Wald statistic with the sandwich of one score per claim (claims as independent)."""
    train, _ = task.split()
    owner = np.repeat(np.arange(len(train)), train.claim_count)
    design = linear_design(train.X)[0][owner]
    mean = model.predict(train)[owner]
    residual = (train.claims["amount"].to_numpy() - mean) / mean
    bread = np.linalg.inv(design.T.dot(design))
    covariance = bread.dot(design.T.dot(design * (residual**2)[:, None])).dot(bread)
    difference = model.params.to_numpy() - true
    return float(difference.dot(np.linalg.solve(covariance, difference)))


@pytest.mark.slow
def test_the_severity_wald_test_keeps_its_size_when_claims_share_theta():
    needs_statsmodels()
    # 30 level-0 worlds (dgp_seed 80 to 109) in which the amounts of a policy share its
    # frailty (freq_sev_dependence 0.5, frailty_var 0.5) and many policies have several
    # claims (target_freq 2: about 90,000 training claims on about 38,000 claiming policies,
    # of 80,000 training policies). In the limit W is chi-squared with 39 df, mean 39 and
    # variance 78, so the mean of 30 statistics has a standard error of sqrt(78 / 30) =
    # 1.61; the band is four of them, 39 +- 6.45.
    # In one of these worlds, over 100 samples, the clustered variances matched the variance
    # of the estimates (median ratio 1.00) and W averaged 40.4: noise in the estimated
    # covariance and an O(1/n) bias of the estimates add about 1.4 at this size. Measured
    # here: mean 42.1. In the 170 tuning worlds 0-79 and 110-199 of this setting, W had
    # mean 40.7 (standard error 0.6) and sd 8.2, so a correct generator leaves the band
    # with probability about 0.1 % (1 % at a mean of 42.0, two standard errors above the
    # measured one; normal approximation with sd 8.2). Power: with the covariance of
    # one score per claim, which treats the claims of a policy as independent, the
    # variances are about 20 % too small and the mean W was 54.8 here and 52.3 in the worlds
    # 50 to 79 (sd of a mean of 30: about 2.6), so a covariance that ignored the clustering
    # would leave the band with probability above 0.999.
    overrides = {"target_freq": 2.0, "frailty_var": 0.5, "freq_sev_dependence": 0.5}
    clustered, independent = [], []
    for dgp_seed in range(80, 110):
        task = make_task(
            0, n_policies=100_000, dgp_seed=dgp_seed, seed=dgp_seed, overrides=overrides
        )
        model = GammaGLM().fit(task.split()[0])
        recovery = coefficient_recovery(task, model, target="severity")
        assert recovery.df == len(DESIGN_COLUMNS)
        clustered.append(recovery.wald)
        independent.append(independent_claims_wald(task, model, recovery.table["true"].to_numpy()))
    df = len(DESIGN_COLUMNS)
    band = 4.0 * np.sqrt(2.0 * df / len(clustered))
    assert abs(np.mean(clustered) - df) <= band, np.round(clustered, 1)
    assert np.mean(independent) > df + band, np.round(independent, 1)
