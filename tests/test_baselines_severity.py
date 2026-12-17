"""Tests of the v0.2 baselines (spec §10.8): GammaGLM, LightGBMTweedie and Null per target.

The tasks come from `make_task` with fixed non-acceptance seeds (dgp_seed below
1000), so every number is deterministic; the models are fitted once per module
where the tests only read them. Every statistical threshold carries the
argument it rests on. The coefficient recovery of the severity is tested in
test_recovery.py, the oracle per target in test_oracle.py.
"""

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from insbench import Dataset, Task, make_task
from insbench.baselines import (
    FrequencyModel,
    GammaGLM,
    LightGBMPoisson,
    LightGBMTweedie,
    Model,
    Null,
    PoissonGLM,
    gamma,
    lgbm,
)
from insbench.baselines._base import TARGETS, claim_totals
from insbench.metrics import _TARGETS
from insbench.portfolio import CATEGORIES, DESIGN_COLUMNS, linear_design

HAS_STATSMODELS = True
HAS_LIGHTGBM = True
try:
    import statsmodels  # noqa: F401
except ImportError:
    HAS_STATSMODELS = False
try:
    import lightgbm  # noqa: F401
except ImportError:
    HAS_LIGHTGBM = False

needs_glm = pytest.mark.skipif(not HAS_STATSMODELS, reason="needs statsmodels")
needs_lgbm = pytest.mark.skipif(not HAS_LIGHTGBM, reason="needs lightgbm")

AUX = ("aux_01", "aux_02")
COLUMNS = (*DESIGN_COLUMNS, *AUX)


# --- data ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def task() -> Task:
    """Level 0 with two noise features: 4,494 claims of 4,230 policies in the training part."""
    return make_task(0, n_policies=100_000, dgp_seed=3, seed=3, overrides={"n_noise_features": 2})


@pytest.fixture(scope="module")
def train(task: Task) -> Dataset:
    return task.split()[0]


@pytest.fixture(scope="module")
def holdout(task: Task) -> Dataset:
    return task.split()[1]


@pytest.fixture(scope="module")
def model(train: Dataset) -> Any:
    if not HAS_STATSMODELS:
        pytest.skip("needs statsmodels")
    return GammaGLM().fit(train)


@pytest.fixture(scope="module")
def small_task() -> Task:
    """Level 1 with 20,000 policies, for the behaviour of LightGBMTweedie."""
    return make_task(1, n_policies=20_000, dgp_seed=7, seed=42)


@pytest.fixture(scope="module")
def booster(small_task: Task) -> Any:
    if not HAS_LIGHTGBM:
        pytest.skip("needs lightgbm")
    return LightGBMTweedie(num_boost_round=50).fit(small_task.split()[0])


def design_of(data: Dataset) -> np.ndarray:
    """The design of GammaGLM: the linear design, then the aux columns."""
    base = linear_design(data.X)[0]
    return np.column_stack([base, data.X[list(AUX)].to_numpy(dtype=np.float64)])


def per_claim(data: Dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the design with one row per claim, the amounts and the row of each claim's policy."""
    owner = np.repeat(np.arange(len(data)), data.claim_count)
    assert data.claims is not None
    np.testing.assert_array_equal(data.claims["policy_id"].to_numpy(), data.policy_id[owner])
    return design_of(data)[owner], data.claims["amount"].to_numpy(), owner


def without_claims(data: Dataset, keep: np.ndarray) -> Dataset:
    """Keep the policies selected by `keep` and their claims."""
    assert data.claims is not None
    kept = data.claims["policy_id"].isin(data.policy_id[keep]).to_numpy()
    return Dataset(
        data.policy_id[keep],
        data.X[keep].reset_index(drop=True),
        data.exposure[keep],
        data.claim_count[keep],
        claims=data.claims[kept].reset_index(drop=True),
    )


def drop_claims_of(data: Dataset, drop: np.ndarray) -> Dataset:
    """Set the claim count of the policies selected by `drop` to 0 and remove their claims."""
    assert data.claims is not None
    gone = data.claims["policy_id"].isin(data.policy_id[drop]).to_numpy()
    return Dataset(
        data.policy_id,
        data.X,
        data.exposure,
        np.where(drop, 0, data.claim_count),
        claims=data.claims[~gone].reset_index(drop=True),
    )


def unclaimed(data: Dataset) -> Dataset:
    """The same policies without claims (and without their claims table)."""
    return Dataset(data.policy_id, data.X, data.exposure, data.claim_count)


# --- shared pieces --------------------------------------------------------------------


def test_the_targets_are_those_of_the_metrics() -> None:
    assert TARGETS == _TARGETS == ("frequency", "severity", "pure_premium")


def test_claim_totals_sum_the_claims_of_each_policy(train: Dataset) -> None:
    totals = claim_totals(train, "M")
    assert totals.dtype == np.float64
    assert totals.shape == (len(train),)
    assert train.claims is not None
    expected = train.claims.groupby("policy_id")["amount"].sum()
    claimed = train.claim_count > 0
    np.testing.assert_allclose(
        totals[claimed], expected.loc[train.policy_id[claimed]].to_numpy(), rtol=1e-14
    )
    assert (totals[~claimed] == 0.0).all()
    with pytest.raises(ValueError, match=r"M\.fit needs the individual claims .* claims=None"):
        claim_totals(unclaimed(train), "M")


def test_every_model_follows_the_general_protocol() -> None:
    for model in (Null(target="severity"), Null(target="pure_premium"), Null()):
        assert isinstance(model, Model)
    assert isinstance(Null(), FrequencyModel)
    assert issubclass(FrequencyModel, Model)
    assert not isinstance(object(), Model)


# --- Null per target ------------------------------------------------------------------


def test_null_predicts_the_constant_of_its_target(train: Dataset, holdout: Dataset) -> None:
    assert train.claims is not None
    amount = float(train.claims["amount"].sum())
    n_claims = int(train.claim_count.sum())
    exposure = float(train.exposure.sum())
    expected = {
        "frequency": n_claims / exposure,
        "severity": amount / n_claims,
        "pure_premium": amount / exposure,
    }
    for target, constant in expected.items():
        model = Null(target=target).fit(train)
        assert model.target == target
        assert model.constant == pytest.approx(constant, rel=1e-13)
        assert model.rate == model.constant
        prediction = model.predict(holdout)
        assert prediction.dtype == np.float64
        assert (prediction == model.constant).all()
    # The frequency is the constant of insbench 0.1, computed in the same way.
    assert Null().fit(train).rate == Null(target="frequency").fit(train).rate


def test_null_scores_at_most_zero_on_every_target(
    task: Task, train: Dataset, holdout: Dataset
) -> None:
    # Every Tweedie deviance is a Bregman divergence, so the best constant on the test
    # policies minimises Excess over all constants: any other constant, such as the one
    # Null estimates on the training part, has Score <= 0 (spec §8.2, §10.7). It is close to
    # 0 because the training estimate is close to the best constant. Let delta = estimate /
    # best constant - 1, and s the sd of the log truth on the test part, weighted as the
    # deviance is (by the exposure; by the expected number of claims for the severity).
    # Then the Score is about -r delta**2 / s**2 with r near 1, as for the Null floors of
    # test_acceptance.py. On the tuning worlds dgp_seed 0-199 with this size, level and
    # overrides (seed = dgp_seed), r was 0.740 to 1.048 for the frequency, 0.905 to 1.037
    # for the severity and 0.783 to 1.115 for the pure premium. The training part has about
    # 4,460 claims (4,254 to 4,705), so delta has a sd of about 1 / sqrt(4,460) = 1.5 % for
    # the frequency, 1.09 / sqrt(4,460) = 1.6 % for the severity (1.09 the CV of one amount)
    # and sqrt((1 + 1.09**2) / 4,460) = 2.2 % for the pure premium; with the frailty and the
    # best constant of the test part its root mean square on those worlds was 1.65 %, 1.57 %
    # and 2.32 %. The smallest s was 0.592, 0.294 and 0.770, so even with the largest r a
    # Score of -0.05 needs |delta| of at least s sqrt(0.05 / r) = 12.9 %, 6.5 % and 16.3 %:
    # 7.8, 4.1 and 7.0 times that root mean square. The lowest of the 600 Scores was -0.022.
    evaluate = {
        "frequency": task.evaluate,
        "severity": task.evaluate_severity,
        "pure_premium": task.evaluate_pure_premium,
    }
    for target, method in evaluate.items():
        report = method(Null(target=target).fit(train).predict(holdout), on=holdout)
        assert report.target == target
        assert -0.05 < report.score <= 0.0


def test_null_reprs() -> None:
    assert repr(Null()) == "Null()"
    assert repr(Null(target="frequency")) == "Null()"
    assert repr(Null(target="severity")) == "Null(target='severity')"
    assert repr(Null(target="pure_premium")) == "Null(target='pure_premium')"
    assert Null(target=np.str_("severity")).target == "severity"


def test_null_validates_its_target() -> None:
    with pytest.raises(TypeError, match=r"Null: target must be a str, one of .* got 1"):
        Null(target=1)  # type: ignore[arg-type]
    with pytest.raises(
        ValueError,
        match=r"Null: target must be one of 'frequency', 'severity', 'pure_premium', got "
        r"'pure premium' \(did you mean 'pure_premium'\?\)",
    ):
        Null(target="pure premium")
    with pytest.raises(ValueError, match=r"got 'Severity' \(did you mean 'severity'\?\)"):
        Null(target="Severity")
    with pytest.raises(TypeError, match="positional"):
        Null("severity")  # type: ignore[misc]


def test_null_needs_claims_for_severity_and_pure_premium(train: Dataset) -> None:
    for target in ("severity", "pure_premium"):
        with pytest.raises(ValueError, match=r"Null\.fit needs the individual claims"):
            Null(target=target).fit(unclaimed(train))
    # The frequency does not read the claims.
    assert Null().fit(unclaimed(train)).rate == Null().fit(train).rate

    none = drop_claims_of(train, np.ones(len(train), dtype=bool))
    with pytest.raises(ValueError, match="the mean claim amount is undefined"):
        Null(target="severity").fit(none)
    with pytest.raises(ValueError, match="the pure premium would be 0"):
        Null(target="pure_premium").fit(none)
    empty = without_claims(train, np.zeros(len(train), dtype=bool))
    with pytest.raises(ValueError, match="needs at least one policy"):
        Null(target="severity").fit(empty)
    with pytest.raises(RuntimeError, match=r"this Null is not fitted yet"):
        _ = Null(target="severity").constant


# --- GammaGLM: the fit ----------------------------------------------------------------


@needs_glm
def test_gamma_glm_estimates_equal_those_of_a_fit_on_one_row_per_claim(
    train: Dataset, model: Any
) -> None:
    import statsmodels.api as sm

    design, amount, _ = per_claim(train)
    family = sm.families.Gamma(link=sm.families.links.Log())
    reference = sm.GLM(amount, design, family=family).fit(tol=1e-12, maxiter=200)
    # The gamma score of the claims of a policy depends on them only through their sum, so
    # the two fits solve the same equations; both are converged to far below 1e-8.
    np.testing.assert_allclose(model.params.to_numpy(), reference.params, rtol=1e-8, atol=1e-10)


@needs_glm
def test_gamma_glm_solves_the_score_equation_of_the_claims(train: Dataset, model: Any) -> None:
    design, amount, owner = per_claim(train)
    mean = model.predict(train)[owner]
    np.testing.assert_allclose(mean, np.exp(design.dot(model.params.to_numpy())), rtol=1e-12)
    score = design.T.dot((amount - mean) / mean)
    # Each term (y - mu) / mu x is of order |x|; the sum over 4,494 claims vanishes to the
    # convergence tolerance.
    assert np.abs(score).max() < 1e-6 * len(amount) * np.abs(design).max()


@needs_glm
def test_gamma_glm_covariance_is_the_sandwich_clustered_by_policy(
    train: Dataset, model: Any
) -> None:
    design, amount, owner = per_claim(train)
    mean = model.predict(train)[owner]
    residual = (amount - mean) / mean
    # One score per policy: the sum of the scores of its claims.
    scores = np.zeros((len(train), design.shape[1]))
    np.add.at(scores, owner, design * residual[:, None])
    bread = np.linalg.inv(design.T.dot(design))
    expected = bread.dot(scores.T.dot(scores)).dot(bread)
    np.testing.assert_allclose(model.covariance.to_numpy(), expected, rtol=1e-6)


def test_clustered_covariance_by_hand() -> None:
    design = np.ones((2, 1))
    counts = np.array([1.0, 3.0])
    covariance = gamma.clustered_covariance(design, counts, np.array([1.0, 3.0]), np.full(2, 2.5))
    # scores (1 - 2.5) / 2.5 = -0.6 and 3 (3 - 2.5) / 2.5 = 0.6; information 4.
    assert covariance == pytest.approx(np.array([[0.72 / 16.0]]), rel=1e-14)


def independent_claims_covariance(model: Any, data: Dataset) -> np.ndarray:
    """The sandwich with one score per claim: it treats the claims of a policy as independent."""
    owner = np.repeat(np.arange(len(data)), data.claim_count)
    design = linear_design(data.X)[0][owner]
    assert data.claims is not None
    mean = model.predict(data)[owner]
    residual = (data.claims["amount"].to_numpy() - mean) / mean
    bread = np.linalg.inv(design.T.dot(design))
    meat = design.T.dot(design * (residual**2)[:, None])
    return np.asarray(bread.dot(meat).dot(bread))


@needs_glm
@pytest.mark.parametrize(("rho", "low", "high"), [(1.0, 1.15, np.inf), (0.0, 0.97, 1.03)])
def test_clustering_matters_only_when_the_claims_of_a_policy_share_theta(
    rho: float, low: float, high: float
) -> None:
    # Many claims per policy (target_freq 1, about 9,800 of 25,000 claiming training policies
    # have two or more) and a strong frailty. With rho = 1 the amounts of a policy share
    # Theta, their residuals are positively correlated, and the clustered errors exceed those
    # that treat the claims as independent: the median ratio was 1.21 to 1.26 over the
    # worlds 10 to 19 (sd 0.016), so 1.15 is four sd below the smallest. With rho = 0 the
    # claims are independent given the features, the cross products of the residuals have
    # mean 0, and the two agree: median ratio 0.987 to 1.007 (sd 0.006); 0.03 is five sd.
    task = make_task(
        0,
        n_policies=100_000,
        dgp_seed=10,
        seed=10,
        overrides={"target_freq": 1.0, "frailty_var": 0.5, "freq_sev_dependence": rho},
    )
    train, _ = task.split()
    model = GammaGLM().fit(train)
    clustered = model.std_errors.to_numpy()
    independent = np.sqrt(np.diag(independent_claims_covariance(model, train)))
    assert low < float(np.median(clustered / independent)) < high


@needs_glm
def test_scaling_the_amounts_moves_only_the_intercept(train: Dataset, model: Any) -> None:
    # E[amount] = exp(x' theta) is equivariant: amounts times c give the intercept plus
    # log(c), the same slopes, the same relative errors and c times the predictions.
    assert train.claims is not None
    scaled = Dataset(
        train.policy_id,
        train.X,
        train.exposure,
        train.claim_count,
        claims=train.claims.assign(amount=train.claims["amount"] * 1000.0),
    )
    other = GammaGLM().fit(scaled)
    difference = other.params - model.params
    assert difference["intercept"] == pytest.approx(np.log(1000.0), abs=1e-8)
    np.testing.assert_allclose(difference.iloc[1:].to_numpy(), 0.0, atol=1e-8)
    np.testing.assert_allclose(other.std_errors, model.std_errors, rtol=1e-6)
    np.testing.assert_allclose(other.predict(train), 1000.0 * model.predict(train), rtol=1e-7)


# --- GammaGLM: attributes and predictions ---------------------------------------------


@needs_glm
def test_gamma_glm_exposes_named_parameters_and_their_covariance(model: Any) -> None:
    assert repr(model) == "GammaGLM()"
    assert isinstance(model, Model)
    assert model.converged is True
    assert 1 <= model.n_iter < 50
    assert model.columns == COLUMNS
    params, covariance, errors = model.params, model.covariance, model.std_errors
    assert isinstance(params, pd.Series)
    assert params.dtype == np.float64
    assert list(params.index) == list(COLUMNS)
    assert list(covariance.index) == list(covariance.columns) == list(COLUMNS)
    matrix = covariance.to_numpy()
    assert np.isfinite(matrix).all()
    np.testing.assert_allclose(matrix, matrix.T, rtol=1e-9, atol=1e-18)
    assert (np.linalg.eigvalsh(matrix) > 0.0).all()
    np.testing.assert_allclose(errors.to_numpy(), np.sqrt(np.diag(matrix)), rtol=1e-12)
    # The aux columns are noise: zero within the errors (|z| > 4 has probability 6e-5).
    assert (np.abs(params[list(AUX)] / errors[list(AUX)]) < 4.0).all()
    params.iloc[0] = 99.0
    covariance.iloc[0, 0] = 99.0
    assert model.params.iloc[0] != 99.0
    assert model.covariance.iloc[0, 0] != 99.0


@needs_glm
def test_gamma_glm_predicts_the_severity_of_every_policy(
    task: Task, train: Dataset, holdout: Dataset, model: Any
) -> None:
    prediction = model.predict(holdout)
    assert prediction.dtype == np.float64
    assert prediction.shape == (len(holdout),)
    assert np.isfinite(prediction).all()
    assert (prediction > 0.0).all()
    np.testing.assert_allclose(
        prediction, np.exp(design_of(holdout).dot(model.params.to_numpy())), rtol=1e-12
    )
    # Only X is read: no claims table, other exposures and counts change nothing.
    other = Dataset(
        holdout.policy_id, holdout.X, holdout.exposure * 0.5, np.zeros(len(holdout), dtype=int)
    )
    np.testing.assert_array_equal(model.predict(other), prediction)
    # A correctly specified fit on 4,494 claims: its Excess is about chi2_41 / (number of
    # claims) and the best constant's about Var(log mu) = 0.3^2, so the Score is about
    # 1 - 41 / (4,494 * 0.09) = 0.90 (measured 0.900) with a sd of about 0.1 * sqrt(2 / 41)
    # = 0.022; 0.75 is more than six of them below.
    report = task.evaluate_severity(prediction, on=holdout)
    assert report.score > 0.75
    assert (
        report.score
        > task.evaluate_severity(
            Null(target="severity").fit(train).predict(holdout), on=holdout
        ).score
    )


@needs_glm
def test_gamma_glm_times_poisson_glm_is_a_pure_premium_model(
    task: Task, train: Dataset, holdout: Dataset, model: Any
) -> None:
    frequency = PoissonGLM().fit(train).predict(holdout)
    report = task.evaluate_pure_premium(frequency * model.predict(holdout), on=holdout)
    # Both factors are correctly specified at level 0, so the Score of the product is close
    # to 1 (0.97 here), far above Null (at most 0). On the tuning worlds dgp_seed 0-199 with
    # this size, level and overrides (seed = dgp_seed) it was 0.960 to 0.991, sd 0.006: 0.6
    # is 60 sd below the smallest, a sanity bound on the product.
    assert report.score > 0.6
    # The bound holds without GammaGLM too: PoissonGLM times the constant severity of
    # Null(target="severity") scored 0.805 to 0.892 on those worlds (0.864 here). GammaGLM
    # adds the spread of the severity. Paired on the same test part, the product scored
    # 0.075 to 0.155 more (mean 0.116, sd 0.015; 0.110 here), so a difference of 0 is 7.9 sd
    # below the mean and 5 sd below the smallest difference.
    constant = Null(target="severity").fit(train).predict(holdout)
    without = task.evaluate_pure_premium(frequency * constant, on=holdout)
    assert report.score > without.score


# --- GammaGLM: errors and degenerate data ----------------------------------------------


@needs_glm
def test_gamma_glm_refuses_unusable_training_data(train: Dataset) -> None:
    with pytest.raises(TypeError, match=r"GammaGLM\.fit expects an insbench Dataset"):
        GammaGLM().fit(train.to_frame())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"GammaGLM\.fit needs the individual claims"):
        GammaGLM().fit(unclaimed(train))
    with pytest.raises(ValueError, match=r"GammaGLM\.fit needs at least one claim, but the"):
        GammaGLM().fit(drop_claims_of(train, np.ones(len(train), dtype=bool)))
    with pytest.raises(ValueError, match="needs at least one policy, but the dataset is empty"):
        GammaGLM().fit(without_claims(train, np.zeros(len(train), dtype=bool)))
    model = GammaGLM()
    with pytest.raises(RuntimeError, match=r"this GammaGLM is not fitted yet"):
        model.predict(train)
    for attribute in ("params", "covariance", "std_errors", "columns", "converged", "n_iter"):
        with pytest.raises(RuntimeError, match="is not fitted yet"):
            getattr(model, attribute)


@needs_glm
def test_gamma_glm_needs_more_claiming_policies_than_coefficients(train: Dataset) -> None:
    # Ten claiming policies (and 500 without claims) span more design columns than ten.
    keep = np.zeros(len(train), dtype=bool)
    keep[np.flatnonzero(train.claim_count > 0)[:10]] = True
    keep[np.flatnonzero(train.claim_count == 0)[:500]] = True
    data = without_claims(train, keep)
    k = int((design_of(data)[data.claim_count > 0] != 0.0).any(axis=0).sum())
    assert k > 10
    # The refusal comes before the warning about the levels without claims.
    with pytest.raises(
        ValueError,
        match=r"GammaGLM\.fit needs more training policies with claims than estimable "
        rf"coefficients, but it has 10 policies with claims for {k} coefficients",
    ):
        GammaGLM().fit(data)


@needs_glm
def test_the_refusal_ends_at_one_more_claiming_policy_than_coefficients() -> None:
    design = np.column_stack([np.ones(5), [1.0, 1.5, 2.0, 2.5, 3.0], [0.3, -0.2, 0.1, -0.4, 0.2]])
    counts = np.array([1.0, 2.0, 1.0, 0.0, 3.0])
    totals = np.array([900.0, 2500.0, 1700.0, 0.0, 4100.0])
    with pytest.raises(ValueError, match="it has 3 policies with claims for 3 coefficients"):
        gamma.fit_gamma(design[:4], counts[:4], totals[:4], model="M")
    # With positive amounts the gamma estimate exists as soon as there is one claiming
    # policy more than coefficients (and the design has full rank).
    fit = gamma.fit_gamma(design, counts, totals, model="M")
    assert fit.converged
    assert np.isfinite(fit.params).all()
    assert np.isfinite(fit.covariance).all()


@needs_glm
def test_a_level_without_training_claims_is_left_out_with_a_warning(
    train: Dataset, model: Any
) -> None:
    data = drop_claims_of(train, (train.X["region"] == "R20").to_numpy())
    with pytest.warns(RuntimeWarning, match=r"\['region\[R20\]'\] have no claims") as caught:
        fitted = GammaGLM().fit(data)
    assert len(caught) == 1
    assert fitted.params["region[R20]"] == 0.0
    assert fitted.covariance.loc["region[R20]"].isna().all()
    assert fitted.covariance["region[R20]"].isna().all()
    seen = [name for name in COLUMNS if name != "region[R20]"]
    assert np.isfinite(fitted.covariance.loc[seen, seen].to_numpy()).all()


@needs_glm
def test_a_level_without_training_policies_is_predicted_like_the_reference(
    train: Dataset, holdout: Dataset
) -> None:
    keep = ((train.X["region"] != "R20") & (train.X["fuel"] != "hybrid")).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no policies: nothing to warn about
        fitted = GammaGLM().fit(without_claims(train, keep))
    unseen = ["fuel[hybrid]", "region[R20]"]
    assert (fitted.params[unseen] == 0.0).all()
    assert fitted.std_errors[unseen].isna().all()
    X = holdout.X.iloc[:200].reset_index(drop=True)  # noqa: N806
    as_unseen = X.assign(
        fuel=pd.Categorical(["hybrid"] * 200, categories=CATEGORIES["fuel"]),
        region=pd.Categorical(["R20"] * 200, categories=CATEGORIES["region"]),
    )
    as_reference = X.assign(
        fuel=pd.Categorical(["petrol"] * 200, categories=CATEGORIES["fuel"]),
        region=pd.Categorical(["R01"] * 200, categories=CATEGORIES["region"]),
    )

    def dataset(frame: pd.DataFrame) -> Dataset:
        return Dataset(np.arange(1, 201), frame, np.ones(200), np.zeros(200, dtype=int))

    np.testing.assert_allclose(
        fitted.predict(dataset(as_unseen)), fitted.predict(dataset(as_reference)), rtol=1e-12
    )


@needs_glm
def test_a_rank_deficient_design_predicts_but_reports_no_covariance(
    train: Dataset, model: Any
) -> None:
    # A constant column repeats the intercept: the coefficients are not identified.
    data = Dataset(
        train.policy_id,
        train.X.assign(aux_constant=1.0),
        train.exposure,
        train.claim_count,
        claims=train.claims,
    )
    fitted = GammaGLM().fit(data)
    assert fitted.covariance.isna().all(axis=None)
    assert np.isfinite(fitted.params.to_numpy()).all()
    np.testing.assert_allclose(fitted.predict(data), model.predict(train), rtol=1e-9)


@needs_glm
def test_gamma_glm_rejects_unusable_features(train: Dataset, model: Any) -> None:
    def data(X: pd.DataFrame) -> Dataset:  # noqa: N803
        return Dataset(train.policy_id, X, train.exposure, train.claim_count, claims=train.claims)

    with pytest.raises(ValueError, match=r"X lacks the columns \['aux_02'\] that GammaGLM"):
        model.predict(data(train.X.drop(columns="aux_02")))
    # Spec §13.9 (D-127): a missing value is imputed, no longer refused; an infinite value of
    # an extra numeric column still raises, as in v0.3.
    missing = train.X.assign(aux_01=train.X["aux_01"].where(train.X.index != 3))
    assert (GammaGLM().fit(data(missing)).predict(data(missing)) > 0.0).all()
    infinite = train.X.assign(aux_01=train.X["aux_01"].where(train.X.index != 3, -np.inf))
    with pytest.raises(ValueError, match=r"first at row 3\); GammaGLM needs finite numbers"):
        GammaGLM().fit(data(infinite))
    with pytest.raises(ValueError, match=r"\['intercept'\], whose names are taken"):
        GammaGLM().fit(data(train.X.assign(intercept=1.5)))
    with pytest.raises(TypeError, match=r"GammaGLM needs string column names in X, got 3"):
        GammaGLM().fit(data(train.X.rename(columns={"aux_02": 3})))


@needs_glm
def test_gamma_glm_reports_non_convergence(train: Dataset, monkeypatch: pytest.MonkeyPatch) -> None:
    # Two iterations are too few for IRLS and for the Newton fallback (it starts from the
    # least-squares fit of log amounts, whose intercept is off by about Euler's constant).
    monkeypatch.setattr(gamma, "MAX_ITERATIONS", 2)
    model = GammaGLM()
    with pytest.warns(
        RuntimeWarning,
        match=r"GammaGLM did not converge: IRLS failed or did not converge, and Newton with "
        r"step halving did not converge in 2 steps; the estimates are those of its last step",
    ):
        model.fit(train)
    assert model.converged is False
    assert model.n_iter == 2
    assert (model.predict(train) > 0.0).all()


def claiming_rows(data: Dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the design, the claim counts and the mean amounts of the claiming policies."""
    claimed = data.claim_count > 0
    counts = data.claim_count[claimed].astype(np.float64)
    return design_of(data)[claimed], counts, claim_totals(data, "M")[claimed] / counts


@needs_glm
def test_newton_finds_the_maximum_that_irls_finds(train: Dataset, model: Any) -> None:
    design, counts, mean_amount = claiming_rows(train)
    params, converged, n_iter = gamma.newton_gamma(design, counts, mean_amount, maxiter=100)
    assert converged
    assert n_iter < 20  # quadratic convergence from the least-squares start
    np.testing.assert_allclose(params, model.params.to_numpy(), rtol=1e-8, atol=1e-10)
    # One step is not enough, and the result says so.
    _, converged, n_iter = gamma.newton_gamma(design, counts, mean_amount, maxiter=1)
    assert (converged, n_iter) == (False, 1)


SMALL_DESIGN = np.column_stack([np.ones(6), np.arange(6.0)])
SMALL_MEANS = np.array([1.0, 3.0, 0.5, 7.0, 2.0, 11.0])


def test_newton_converges_from_a_far_start_by_halving_its_steps() -> None:
    reference, converged, n_iter = gamma.newton_gamma(
        SMALL_DESIGN, np.ones(6), SMALL_MEANS, maxiter=100
    )
    assert converged
    assert n_iter == 4
    # From log mu = 30 the first full step (to log mu near -1e13) overshoots and is halved;
    # from log mu = -30 + 5 j the steps are short: both reach the maximum.
    for start in ([30.0, 0.0], [-30.0, 5.0]):
        params, converged, _ = gamma.newton_gamma(
            SMALL_DESIGN, np.ones(6), SMALL_MEANS, maxiter=100, start=np.array(start)
        )
        assert converged
        np.testing.assert_allclose(params, reference, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("weight", [3.0, 1e6, 1e25, 1e300])
def test_newton_stops_at_the_rounding_level_whatever_the_scale_of_the_weights(
    weight: float,
) -> None:
    # The weights scale the decrement; at 1e25 and 1e300 the decrement at the maximum is
    # rounding noise far above 1e-10, and the relative bound stops the iteration.
    reference, _, _ = gamma.newton_gamma(SMALL_DESIGN, np.ones(6), SMALL_MEANS, maxiter=100)
    params, converged, n_iter = gamma.newton_gamma(
        SMALL_DESIGN, np.full(6, weight), SMALL_MEANS, maxiter=100
    )
    assert converged
    assert n_iter <= 6  # measured 4 or 5
    np.testing.assert_allclose(params, reference, rtol=1e-12, atol=1e-12)


def test_newton_gives_up_when_no_step_decreases_the_deviance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gamma, "_gamma_deviance", lambda log_ratio, counts: 1.0)
    start = np.array([1.0, 0.0])
    params, converged, n_iter = gamma.newton_gamma(
        SMALL_DESIGN, np.ones(6), SMALL_MEANS, maxiter=100, start=start
    )
    assert (converged, n_iter) == (False, 0)  # the step that was not taken is not counted
    np.testing.assert_array_equal(params, start)


@needs_glm
def test_fit_gamma_says_when_newton_stops_because_no_step_decreases_the_deviance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from statsmodels.genmod.generalized_linear_model import GLM

    def fail(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise ValueError("NaN, inf or invalid value detected in weights")

    monkeypatch.setattr(GLM, "fit", fail)
    monkeypatch.setattr(gamma, "_gamma_deviance", lambda log_ratio, counts: 1.0)
    with pytest.warns(RuntimeWarning, match="did not converge") as caught:
        fit = gamma.fit_gamma(SMALL_DESIGN, np.ones(6), SMALL_MEANS, model="M")
    # Newton stops at its first iteration, far below MAX_ITERATIONS: more iterations would
    # not help, and the message says why instead of naming too few iterations.
    assert [str(record.message) for record in caught if "converge" in str(record.message)] == [
        "M did not converge: IRLS failed or did not converge, and Newton with step halving "
        "stopped after 0 steps because no step decreased the deviance; the estimates are its "
        "least-squares start"
    ]
    assert (fit.converged, fit.n_iter) == (False, 0)
    assert np.isfinite(fit.params).all()


@needs_glm
def test_fit_gamma_raises_the_warnings_of_a_converged_irls_fit_again(
    train: Dataset, model: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from statsmodels.genmod.generalized_linear_model import GLM
    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    original = GLM.fit

    def noisy(self: Any, *args: Any, **kwargs: Any) -> Any:
        warnings.warn("a warning of IRLS", UserWarning, stacklevel=2)
        warnings.warn("reported by converged instead", ConvergenceWarning, stacklevel=2)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(GLM, "fit", noisy)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = GammaGLM().fit(train)
    # IRLS converged, so its estimate is kept and its warnings are raised again, except the
    # convergence and singular-matrix warnings that `converged` and the covariance report.
    raised = [(record.category, str(record.message)) for record in caught]
    assert raised.count((UserWarning, "a warning of IRLS")) == 1
    assert not any(message == "reported by converged instead" for _, message in raised)
    assert fitted.converged
    np.testing.assert_array_equal(fitted.params, model.params)


def test_newton_takes_minimum_norm_steps_on_a_rank_deficient_design(train: Dataset) -> None:
    design, counts, mean_amount = claiming_rows(train)
    doubled = np.column_stack([design, design[:, 0]])  # the intercept twice
    params, converged, _ = gamma.newton_gamma(doubled, counts, mean_amount, maxiter=100)
    assert converged
    full, _, _ = gamma.newton_gamma(design, counts, mean_amount, maxiter=100)
    np.testing.assert_allclose(doubled.dot(params), design.dot(full), rtol=1e-9, atol=1e-9)
    assert params[0] == pytest.approx(params[-1], rel=1e-9)  # the minimum-norm split


@needs_glm
def test_gamma_glm_falls_back_to_newton_when_irls_fails(
    train: Dataset, model: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from statsmodels.genmod.generalized_linear_model import GLM

    def fail(self: Any, *args: Any, **kwargs: Any) -> Any:
        warnings.warn("overflow in IRLS", RuntimeWarning, stacklevel=2)
        raise ValueError("NaN, inf or invalid value detected in weights")

    monkeypatch.setattr(GLM, "fit", fail)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the warnings of the abandoned IRLS are dropped
        fallback = GammaGLM().fit(train)
    assert fallback.converged
    np.testing.assert_allclose(fallback.params, model.params, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(fallback.covariance, model.covariance, rtol=1e-6)


@needs_glm
@pytest.mark.parametrize(
    "overrides",
    [
        {"target_sev": 1e9, "sev_signal_strength": 3.0},  # log mu with sd 3
        {"tail_prob": 0.05, "tail_alpha": 1.2},  # a Pareto tail of infinite variance
    ],
)
def test_gamma_glm_converges_where_fisher_scoring_does_not(overrides: dict[str, Any]) -> None:
    # In these worlds statsmodels' IRLS diverged (an overflow of the fitted means) or
    # oscillated for 100 iterations at level 2 (measured at dgp_seed 0 to 2); the Newton
    # fallback converges to the maximum: the score equation holds to rounding.
    task = make_task(2, n_policies=50_000, dgp_seed=2, seed=2, overrides=overrides)
    train, _ = task.split()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fitted = GammaGLM().fit(train)
    assert fitted.converged
    claimed = train.claim_count > 0
    aux = [f"aux_{index:02d}" for index in range(1, 11)]
    design = np.column_stack([linear_design(train.X)[0], train.X[aux].to_numpy(dtype=np.float64)])[
        claimed
    ]
    counts = train.claim_count[claimed]
    mean_amount = claim_totals(train, "M")[claimed] / counts
    ratio = mean_amount / fitted.predict(train)[claimed]
    gradient = design.T.dot(counts * (ratio - 1.0))
    # Each term N (r - 1) x is of order N |x| r; relative to sum(N |x| r) the gradient is
    # at rounding level (measured 4e-15 in both worlds).
    assert (np.abs(gradient) <= 1e-9 * np.abs(design).T.dot(counts * ratio)).all()
    assert np.isfinite(fitted.covariance.to_numpy()).all()


@needs_glm
def test_fit_gamma_refuses_data_without_claims() -> None:
    with pytest.raises(ValueError, match=r"M\.fit needs at least one claim"):
        gamma.fit_gamma(np.ones((5, 1)), np.zeros(5), np.zeros(5), model="M")


# --- LightGBMTweedie --------------------------------------------------------------------


@needs_lgbm
def test_lightgbm_tweedie_basics(small_task: Task, booster: Any) -> None:
    train, holdout = small_task.split()
    assert repr(booster) == "LightGBMTweedie(num_boost_round=50)"
    assert repr(LightGBMTweedie()) == "LightGBMTweedie()"
    assert isinstance(booster, Model)
    assert booster.booster.num_trees() == 50
    # The same features as the Poisson booster, encoded in the same way.
    assert booster.feature_names == LightGBMPoisson(num_boost_round=1).fit(train).feature_names
    assert LightGBMTweedie().params == dict(lgbm.DEFAULT_PARAMS)
    prediction = booster.predict(holdout)
    assert prediction.dtype == np.float64
    assert prediction.shape == (len(holdout),)
    assert np.isfinite(prediction).all()
    assert (prediction > 0.0).all()
    # Only X is read.
    other = Dataset(
        holdout.policy_id, holdout.X, holdout.exposure * 0.5, np.zeros(len(holdout), dtype=int)
    )
    np.testing.assert_array_equal(booster.predict(other), prediction)
    # Deterministic: a second fit gives the same predictions.
    again = LightGBMTweedie(num_boost_round=50).fit(train)
    np.testing.assert_array_equal(again.predict(holdout), prediction)


@needs_lgbm
def test_lightgbm_tweedie_is_trained_as_specified(
    small_task: Task, monkeypatch: pytest.MonkeyPatch
) -> None:
    import lightgbm

    train, _ = small_task.split()
    seen: dict[str, Any] = {}
    original = lightgbm.Dataset

    def capture(*args: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(lightgbm, "Dataset", capture)
    LightGBMTweedie(num_boost_round=2).fit(train)
    totals = claim_totals(train, "M")
    claims, years = train.claim_count.sum(), train.exposure.sum()
    # The label S / e in the unit severity / frequency, starting from the overall pure
    # premium in that unit, frequency**2.
    unit = totals.sum() / claims / (claims / years)
    np.testing.assert_allclose(seen["label"], totals / train.exposure / unit, rtol=1e-14)
    np.testing.assert_array_equal(seen["weight"], train.exposure)
    np.testing.assert_allclose(seen["init_score"], 2.0 * np.log(claims / years), rtol=1e-14)
    assert seen["params"]["objective"] == "tweedie"
    assert seen["params"]["tweedie_variance_power"] == lgbm.TWEEDIE_VARIANCE_POWER == 1.5
    assert seen["params"]["deterministic"] is True
    assert seen["params"]["force_row_wise"] is True


def first_tree_hessians(model: Any, data: Dataset) -> tuple[np.ndarray, np.ndarray]:
    """Return the sum of the hessians in each leaf of the first tree, and the leaf of each row."""
    tree = model.booster.dump_model()["tree_info"][0]["tree_structure"]
    assert tree["internal_count"] == len(data)  # no bagging: every row is in the tree
    weights: dict[int, float] = {}
    nodes = [tree]
    while nodes:
        node = nodes.pop()
        if "leaf_index" in node:
            weights[node["leaf_index"]] = node["leaf_weight"]
        else:
            nodes += [node["left_child"], node["right_child"]]
    leaf = model.booster.predict(model._encoder.matrix(data.X), pred_leaf=True)
    return np.array([weights[index] for index in range(len(weights))]), np.ravel(leaf)


@needs_lgbm
def test_lightgbm_tweedie_starts_with_one_expected_hessian_per_expected_claim(
    small_task: Task,
) -> None:
    # The first tree of a fit without bagging reports the sum of LightGBM's hessians at the
    # initial score in each leaf. At power 1.5 the Tweedie hessian of a policy is
    # e (0.5 y p**-0.5 + 0.5 p**0.5) for the label y and the prediction p, here
    # p = frequency**2 in the unit c; it depends on the label, and its expectation under
    # E[y] = p is e * frequency, the expected number of claims. Summed over the training
    # policies it is exactly the number of claims, because sum(e y) = sum(N)**2 / sum(e) in
    # this unit. LightGBM's Poisson hessian is exp(score + 0.7) (its poisson_max_delta_step):
    # exp(0.7) times the expected number of claims.
    train, _ = small_task.split()
    claims, years = float(train.claim_count.sum()), float(train.exposure.sum())
    totals = claim_totals(train, "M")
    label = totals / (train.exposure * (totals.sum() * years / claims**2))
    start = (claims / years) ** 2
    expected = train.exposure * (0.5 * label * start**-0.5 + 0.5 * start**0.5)
    assert expected.sum() == pytest.approx(claims, rel=1e-12)

    # LightGBM stores the label and the weight as float32, computes the hessian in double
    # from them and the initial score, and stores it as float32: three roundings of at most
    # 2**-24 = 6e-8 each (measured up to 1.2e-7 per policy against `expected`). The same
    # steps here, with the C library's exp (math.exp) as in LightGBM, give the same float32
    # numbers. Their sums in double are exact in any order: they are multiples of 2**-36
    # (the smallest is 1.4e-4) and all of them sum to less than 2**10, so every partial sum
    # fits in 46 bits. LightGBM's leaf sums were within one unit in the last place of these
    # (2.2e-16), so rtol 1e-12 leaves a margin of thousands of units.
    def float32(values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float32).astype(np.float64)

    score = 2.0 * math.log(claims / years)  # the initial score of LightGBMTweedie
    weight = float32(train.exposure)
    hessian = float32(
        weight * (0.5 * float32(label) * math.exp(-0.5 * score) + 0.5 * math.exp(0.5 * score))
    )
    tweedie = LightGBMTweedie(num_boost_round=1, bagging_fraction=1.0).fit(train)
    leaf_weights, leaf = first_tree_hessians(tweedie, train)
    assert len(leaf_weights) > 1
    np.testing.assert_allclose(
        leaf_weights, np.bincount(leaf, weights=hessian, minlength=len(leaf_weights)), rtol=1e-12
    )
    # Over the 16,000 policies the roundings, of either sign, mostly cancel: the total is
    # the number of claims to 7e-9 (all of them one way would give up to 1.8e-7).
    assert leaf_weights.sum() == pytest.approx(claims, rel=1e-7)

    poisson = LightGBMPoisson(num_boost_round=1, bagging_fraction=1.0).fit(train)
    leaf_weights, _ = first_tree_hessians(poisson, train)
    # No weight, and the label does not enter: one float32 rounding of at most 6e-8 per
    # policy, and so in the sum (measured 4e-9).
    assert leaf_weights.sum() == pytest.approx(np.exp(0.7) * claims, rel=1e-7)


@needs_lgbm
def test_lightgbm_tweedie_starts_from_the_overall_pure_premium(small_task: Task) -> None:
    # With one tiny step the trees add almost nothing: the prediction is the starting point,
    # sum(S) / sum(e) of the training data, for every policy.
    train, holdout = small_task.split()
    model = LightGBMTweedie(num_boost_round=1, learning_rate=1e-12).fit(train)
    base = claim_totals(train, "M").sum() / train.exposure.sum()
    np.testing.assert_allclose(model.predict(holdout), base, rtol=1e-9)


@needs_lgbm
@pytest.mark.parametrize("factor", [1e-9, 1e9])
def test_lightgbm_tweedie_does_not_depend_on_the_currency(small_task: Task, factor: float) -> None:
    # Amounts in another currency give the same trees and the predictions in that currency.
    # (In a fixed unit min_sum_hessian_in_leaf and lambda_l2 would weigh differently: with
    # target_sev 1e-6 the booster then learned almost nothing at 50,000 policies.)
    train, holdout = small_task.split()
    converted = Dataset(
        train.policy_id,
        train.X,
        train.exposure,
        train.claim_count,
        claims=train.claims.assign(amount=train.claims["amount"] * factor),
    )
    original = LightGBMTweedie(num_boost_round=50).fit(train).predict(holdout)
    other = LightGBMTweedie(num_boost_round=50).fit(converted).predict(holdout)
    np.testing.assert_allclose(other, original * factor, rtol=1e-9)


@needs_lgbm
def test_lightgbm_tweedie_refuses_unusable_data(small_task: Task) -> None:
    train, _ = small_task.split()
    with pytest.raises(TypeError, match=r"LightGBMTweedie\.fit expects an insbench Dataset"):
        LightGBMTweedie().fit(train.to_frame())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"LightGBMTweedie\.fit needs the individual claims"):
        LightGBMTweedie().fit(unclaimed(train))
    with pytest.raises(ValueError, match="needs at least one claim, but the"):
        LightGBMTweedie().fit(drop_claims_of(train, np.ones(len(train), dtype=bool)))
    with pytest.raises(ValueError, match="needs at least one policy, but the dataset is empty"):
        LightGBMTweedie().fit(without_claims(train, np.zeros(len(train), dtype=bool)))
    with pytest.raises(RuntimeError, match=r"this LightGBMTweedie is not fitted yet"):
        LightGBMTweedie().predict(train)
    with pytest.raises(ValueError, match=r"unknown hyperparameter 'objective'.*LightGBMTweedie"):
        LightGBMTweedie(objective="gamma")
    with pytest.raises(ValueError, match=r"unknown hyperparameter 'tweedie_variance_power'"):
        LightGBMTweedie(tweedie_variance_power=1.2)
    with pytest.raises(ValueError, match="learning_rate"):
        LightGBMTweedie(learning_rate=0.0)
    X = train.X.assign(when=pd.Timestamp("2026-01-01"))  # noqa: N806
    dated = Dataset(train.policy_id, X, train.exposure, train.claim_count, claims=train.claims)
    with pytest.raises(TypeError, match="which LightGBMTweedie cannot use"):
        LightGBMTweedie().fit(dated)


@needs_lgbm
@pytest.mark.parametrize("level", [1, 2])
def test_lightgbm_tweedie_beats_null_on_pure_premium(level: int) -> None:
    # 80,000 training policies, about 4,450 claims. Null's Score is at most 0 (Bregman, see
    # above). The Tweedie booster with the fixed hyperparameters scored 0.72 and 0.49 in
    # world 5, the one tested. On the tuning worlds dgp_seed 0-199 at this size (seed =
    # dgp_seed) it scored 0.59 to 0.84 at level 1 (mean 0.75, sd 0.045) and 0.33 to 0.68 at
    # level 2 (mean 0.50, sd 0.069), so 0.1 is 11 and 3.3 sd below the smallest of the 200
    # Scores (14.5 and 5.8 sd below the mean). The size matters: with fewer policies the
    # booster fits the noise of the amounts, and at 50,000 policies its Scores at level 2
    # were -0.67 to 0.05 on dgp_seed 0-9.
    task = make_task(level, n_policies=100_000, dgp_seed=5, seed=5)
    train, holdout = task.split()
    tweedie = task.evaluate_pure_premium(LightGBMTweedie().fit(train).predict(holdout), on=holdout)
    null = task.evaluate_pure_premium(
        Null(target="pure_premium").fit(train).predict(holdout), on=holdout
    )
    assert null.score <= 0.0
    assert tweedie.score > 0.1
