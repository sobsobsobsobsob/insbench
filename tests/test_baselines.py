"""Tests of the baseline models on synthetic datasets with a truth chosen here.

The datasets are built from the portfolio sampler and named random streams with
fixed seeds, so every number below is deterministic. The models are fitted once
per module (the ``fitted`` fixture and the scenario fixtures) and shared by the
tests that only read them. Every statistical threshold carries the argument it
rests on next to it.
"""

import subprocess
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.stats import chi2

from conftest import missing_packages  # the repository-root conftest.py
from insbench.baselines import (
    FrequencyModel,
    LightGBMPoisson,
    Null,
    PoissonGAM,
    PoissonGLM,
    _regression,
    gam,
    lgbm,
)
from insbench.baselines._base import INSTALL_HINT, quiet_matmul, rate_from_log
from insbench.metrics import score
from insbench.portfolio import (
    CATEGORIES,
    DESIGN_COLUMNS,
    DESIGN_SLICES,
    FEATURES,
    NUMERIC_FEATURES,
    linear_design,
    sample_exposure,
    sample_features,
    sample_noise_features,
)
from insbench.rng import sample_stream, world_stream
from insbench.task import Dataset

Factory = Callable[[], Any]
"""A model class, called without arguments."""
Fitted = Callable[[Factory], Any]
"""The ``fitted`` fixture: a model of that class fitted on ``small``."""

HAS_STATSMODELS = True
HAS_PATSY = True
HAS_LIGHTGBM = True
try:
    import statsmodels  # noqa: F401
except ImportError:
    HAS_STATSMODELS = False
try:
    import patsy  # noqa: F401
except ImportError:
    HAS_PATSY = False
try:
    import lightgbm  # noqa: F401
except ImportError:
    HAS_LIGHTGBM = False

needs_glm = pytest.mark.skipif(not HAS_STATSMODELS, reason="needs statsmodels")
needs_gam = pytest.mark.skipif(not (HAS_STATSMODELS and HAS_PATSY), reason="needs patsy")
needs_lgbm = pytest.mark.skipif(not HAS_LIGHTGBM, reason="needs lightgbm")

MODELS: dict[str, tuple[Callable[[], Any], pytest.MarkDecorator | None]] = {
    "Null": (Null, None),
    "PoissonGLM": (PoissonGLM, needs_glm),
    "PoissonGAM": (PoissonGAM, needs_gam),
    "LightGBMPoisson": (LightGBMPoisson, needs_lgbm),
}
ALL_MODELS = [
    pytest.param(factory, id=name, marks=[mark] if mark is not None else [])
    for name, (factory, mark) in MODELS.items()
]
REGRESSIONS = [ALL_MODELS[1], ALL_MODELS[2]]

N_TRAIN = 30_000
N_TEST = 10_000


# --- synthetic data -----------------------------------------------------------------


def make_features(n: int, seed: int, n_noise: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Sample `n` policies: the features (with `n_noise` aux columns) and the exposure."""

    def stream(name: str) -> np.random.Generator:
        return sample_stream(seed, "features", name)

    X = sample_features(stream, n, dependence_strength=1.0)  # noqa: N806
    if n_noise:
        noise = sample_noise_features(stream, X, n_noise, dependence_strength=1.0)
        X = pd.concat([X, noise], axis=1)  # noqa: N806
    exposure = sample_exposure(
        lambda name: sample_stream(seed, "exposure", name), n, full_year_share=0.25
    )
    return X, exposure


def make_dataset(X: pd.DataFrame, exposure: np.ndarray, rate: np.ndarray, seed: int) -> Dataset:  # noqa: N803
    """Draw Poisson counts with mean ``exposure * rate`` and wrap everything in a Dataset."""
    counts = sample_stream(seed, "claims").poisson(exposure * rate).astype(np.int64)
    return Dataset(np.arange(1, len(X) + 1), X.reset_index(drop=True), exposure, counts)


def true_coefficients() -> np.ndarray:
    """Coefficients of the log-linear truth on `linear_design`, about 0.25 claims a year."""
    coef = np.zeros(len(DESIGN_COLUMNS))
    coef[0] = -1.0
    coef[1:7] = [-0.012, -0.004, 0.9, -0.03, 0.06, 0.08]
    coef[7:] = world_stream(1, "lin", "test").normal(0.0, 0.2, size=len(DESIGN_COLUMNS) - 7)
    return coef


def loglinear_rate(X: pd.DataFrame) -> np.ndarray:  # noqa: N803
    return np.asarray(np.exp(linear_design(X)[0].dot(true_coefficients())), dtype=np.float64)


def smooth_rate(X: pd.DataFrame) -> np.ndarray:  # noqa: N803
    """An additive truth with smooth, clearly non-linear effects of three features."""
    age = X["driver_age"].to_numpy(dtype=np.float64)
    log_density = np.log(X["density"].to_numpy(dtype=np.float64))
    vehicle_age = X["vehicle_age"].to_numpy(dtype=np.float64)
    eta = (
        -1.9
        + 1.4 * np.exp(-(age - 18.0) / 8.0)
        + 0.8 / (1.0 + np.exp(-(age - 72.0) / 4.0))
        + 0.5 * np.sin(log_density)
        - 0.6 * ((vehicle_age - 8.0) / 8.0) ** 2
    )
    return np.asarray(np.exp(eta), dtype=np.float64)


def interaction_rate(X: pd.DataFrame) -> np.ndarray:  # noqa: N803
    """A truth of interactions: the age effect flips with density; power counts for the young."""
    old = X["driver_age"].to_numpy() >= 45
    urban = np.log(X["density"].to_numpy(dtype=np.float64)) >= 5.5
    strong = X["vehicle_power"].to_numpy() >= 7
    eta = -1.6 + 0.7 * np.where(old == urban, 1.0, -1.0) + 0.9 * (~old & strong)
    return np.asarray(np.exp(eta), dtype=np.float64)


@dataclass(frozen=True)
class Scenario:
    """A train and a test dataset with the true frequency of each."""

    train: Dataset
    test: Dataset
    train_rate: np.ndarray
    test_rate: np.ndarray

    def score(self, model: Any) -> float:
        """Score of the model on the test data: 1 is the truth, 0 the best constant."""
        return score(model.predict(self.test), self.test_rate, self.test.exposure)


def make_scenario(
    rate: Callable[[pd.DataFrame], np.ndarray], seed: int, n_noise: int = 0
) -> Scenario:
    X, exposure = make_features(N_TRAIN + N_TEST, seed, n_noise)  # noqa: N806
    lam = rate(X)
    first, second = slice(0, N_TRAIN), slice(N_TRAIN, None)
    return Scenario(
        train=make_dataset(X.iloc[first], exposure[first], lam[first], seed),
        test=make_dataset(X.iloc[second], exposure[second], lam[second], seed + 1000),
        train_rate=lam[first],
        test_rate=lam[second],
    )


@pytest.fixture(scope="module")
def loglinear() -> Scenario:
    return make_scenario(loglinear_rate, seed=11)


@pytest.fixture(scope="module")
def smooth() -> Scenario:
    return make_scenario(smooth_rate, seed=12)


@pytest.fixture(scope="module")
def interaction() -> Scenario:
    return make_scenario(interaction_rate, seed=13)


@pytest.fixture(scope="module")
def small() -> Dataset:
    """A small training set (5,000 policies, three aux columns) for behavioural tests."""
    X, exposure = make_features(5000, seed=14, n_noise=3)  # noqa: N806
    return make_dataset(X, exposure, loglinear_rate(X), seed=14)


def with_exposure(data: Dataset, exposure: np.ndarray, counts: np.ndarray | None = None) -> Dataset:
    """Return the same policies with another exposure (and other counts)."""
    return Dataset(data.policy_id, data.X, exposure, data.claim_count if counts is None else counts)


def split_rows(data: Dataset, seed: int) -> Dataset:
    """Write every policy as two rows with half its exposure each.

    The claims of a policy are distributed over its two rows at random; the
    Poisson likelihood of a rate model is the same for both ways of writing
    the data.
    """
    first = sample_stream(seed, "split", "rows").binomial(data.claim_count, 0.5)
    return Dataset(
        np.arange(1, 2 * len(data) + 1),
        pd.concat([data.X, data.X], ignore_index=True),
        np.concatenate([data.exposure / 2.0, data.exposure / 2.0]),
        np.concatenate([first, data.claim_count - first]),
    )


@pytest.fixture(scope="module")
def fitted(small: Dataset) -> Fitted:
    """Return ``get(factory)``: the model of that class fitted on `small`, fitted once."""
    cache: dict[Callable[[], Any], Any] = {}

    def get(factory: Factory) -> Any:
        if factory not in cache:
            cache[factory] = factory().fit(small)
        return cache[factory]

    return get


# --- the contract every baseline keeps ------------------------------------------------


@pytest.mark.parametrize("factory", ALL_MODELS)
def test_fit_returns_the_model_itself(factory: Factory, small: Dataset) -> None:
    model = factory()
    assert model.fit(small) is model
    assert isinstance(model, FrequencyModel)


@pytest.mark.parametrize("factory", ALL_MODELS)
def test_predict_before_fit_raises_a_clear_error(factory: Factory, small: Dataset) -> None:
    model = factory()
    with pytest.raises(RuntimeError, match=r"is not fitted yet: call fit\(train\) first"):
        model.predict(small)
    with pytest.raises(RuntimeError, match=type(model).__name__):
        model.predict(small)


@pytest.mark.parametrize("factory", ALL_MODELS)
def test_only_datasets_are_accepted(factory: Factory, small: Dataset, fitted: Fitted) -> None:
    name = factory.__name__
    with pytest.raises(TypeError, match=rf"{name}\.fit expects an insbench Dataset.*DataFrame"):
        factory().fit(small.X)
    with pytest.raises(TypeError, match=rf"{name}\.predict expects an insbench Dataset.*ndarray"):
        fitted(factory).predict(small.X.to_numpy())


@pytest.mark.parametrize("factory", ALL_MODELS)
def test_fit_needs_policies_and_claims(factory: Factory, small: Dataset) -> None:
    empty = Dataset(
        small.policy_id[:0], small.X.iloc[:0], small.exposure[:0], small.claim_count[:0]
    )
    with pytest.raises(ValueError, match="needs at least one policy"):
        factory().fit(empty)
    without_claims = with_exposure(small, small.exposure, np.zeros(len(small), dtype=np.int64))
    with pytest.raises(
        ValueError,
        match=r"needs at least one claim, but the 5,000 policies of the dataset have none: the "
        "Poisson maximum-likelihood estimate of a claim frequency does not exist",
    ):
        factory().fit(without_claims)


@pytest.mark.parametrize("factory", ALL_MODELS)
def test_predictions_are_positive_annual_frequencies(
    factory: Factory, small: Dataset, fitted: Fitted
) -> None:
    model = fitted(factory)
    before = small.X.copy(deep=True)
    prediction = model.predict(small)
    assert prediction.dtype == np.float64
    assert prediction.shape == (len(small),)
    assert np.isfinite(prediction).all()
    assert (prediction > 0.0).all()
    # Annual frequencies of a portfolio with about 0.25 claims a year, not counts or logs.
    assert 0.01 < prediction.min() <= prediction.max() < 5.0
    np.testing.assert_array_equal(model.predict(small), prediction)
    pd.testing.assert_frame_equal(small.X, before)


@pytest.mark.parametrize("factory", ALL_MODELS)
def test_prediction_ignores_exposure_and_counts_of_the_predicted_data(
    factory: Factory, small: Dataset, fitted: Fitted
) -> None:
    model = fitted(factory)
    other = with_exposure(small, np.full(len(small), 0.01), np.full(len(small), 7, dtype=np.int64))
    np.testing.assert_array_equal(model.predict(other), model.predict(small))


@pytest.mark.parametrize("factory", ALL_MODELS)
def test_prediction_is_a_rate_per_unit_of_exposure(
    factory: Factory, small: Dataset, fitted: Fitted
) -> None:
    # The same claims in half the time are twice the frequency. A model that ignored
    # the exposure would not change at all; one that predicted counts would not double.
    halved = factory().fit(with_exposure(small, small.exposure / 2.0))
    np.testing.assert_allclose(
        halved.predict(small), 2.0 * fitted(factory).predict(small), rtol=1e-9
    )


@pytest.mark.parametrize("factory", [ALL_MODELS[0], *REGRESSIONS])
def test_splitting_policies_into_two_rows_changes_nothing(
    factory: Factory, small: Dataset, fitted: Fitted
) -> None:
    doubled = factory().fit(split_rows(small, seed=1))
    np.testing.assert_allclose(doubled.predict(small), fitted(factory).predict(small), rtol=1e-8)


@pytest.mark.parametrize("factory", [ALL_MODELS[0], *REGRESSIONS])
def test_fitted_claims_equal_observed_claims_on_the_training_data(
    factory: Factory, small: Dataset, fitted: Fitted
) -> None:
    # The score equation of the intercept: sum(e * lambda_hat) = sum(N).
    expected = float((small.exposure * fitted(factory).predict(small)).sum())
    assert expected == pytest.approx(float(small.claim_count.sum()), rel=1e-8)


def extreme_frame(X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
    """Policies at the corners of the feature ranges and far outside the training data."""
    frame = X.iloc[:8].copy()
    frame["driver_age"] = [18, 90, 18, 90, 120, 18, 55, 90]
    frame["licence_years"] = [0, 72, 0, 0, 100, 0, 37, 72]
    frame["bonus_malus"] = [50, 230, 230, 50, 400, 50, 100, 230]
    frame["vehicle_age"] = [0, 30, 30, 0, 80, 0, 15, 30]
    frame["vehicle_power"] = [4, 15, 15, 4, 40, 4, 9, 15]
    frame["density"] = [1.0, 30000.0, 1.0, 30000.0, 1e6, 0.01, 500.0, 30000.0]
    frame["vehicle_brand"] = pd.Categorical(
        ["B01", "B12", "B12", "B01", "B07", "B01", "B03", "B12"],
        categories=CATEGORIES["vehicle_brand"],
    )
    frame["fuel"] = pd.Categorical(
        ["hybrid", "petrol", "diesel", "hybrid", "hybrid", "petrol", "diesel", "hybrid"],
        categories=CATEGORIES["fuel"],
    )
    frame["region"] = pd.Categorical(
        ["R20", "R01", "R20", "R01", "R13", "R20", "R05", "R01"], categories=CATEGORIES["region"]
    )
    frame["area"] = pd.Categorical(
        ["A", "F", "A", "F", "F", "A", "C", "F"], categories=CATEGORIES["area"], ordered=True
    )
    for name in ("aux_01", "aux_02", "aux_03"):
        frame[name] = [-8.0, 8.0, 0.0, 50.0, -50.0, 1e3, -1e3, 0.5]
    return frame.reset_index(drop=True)


def dataset_of(X: pd.DataFrame) -> Dataset:  # noqa: N803
    n = len(X)
    return Dataset(np.arange(1, n + 1), X, np.ones(n), np.zeros(n, dtype=np.int64))


@pytest.mark.parametrize("factory", ALL_MODELS)
def test_extreme_and_unseen_policies_get_finite_positive_predictions(
    factory: Factory, small: Dataset, fitted: Fitted
) -> None:
    prediction = fitted(factory).predict(dataset_of(extreme_frame(small.X)))
    assert prediction.shape == (8,)
    assert np.isfinite(prediction).all()
    assert (prediction > 0.0).all()


@pytest.mark.parametrize("factory", ALL_MODELS)
def test_a_single_policy_can_be_predicted(factory: Factory, small: Dataset, fitted: Fitted) -> None:
    model = fitted(factory)
    one = dataset_of(small.X.iloc[[17]].reset_index(drop=True))
    np.testing.assert_allclose(model.predict(one), model.predict(small)[[17]], rtol=1e-12)


@pytest.mark.parametrize("factory", ALL_MODELS)
def test_predictions_do_not_depend_on_the_other_rows(
    factory: Factory, small: Dataset, fitted: Fitted
) -> None:
    model = fitted(factory)
    order = sample_stream(2, "split", "order").permutation(len(small))
    shuffled = dataset_of(small.X.iloc[order].reset_index(drop=True))
    np.testing.assert_allclose(model.predict(shuffled), model.predict(small)[order], rtol=1e-12)


def test_rate_from_log_is_always_finite_and_positive() -> None:
    rate = rate_from_log(np.array([-np.inf, -1e308, -701.0, 0.0, 701.0, 1e308, np.inf]))
    assert np.isfinite(rate).all()
    assert (rate > 0.0).all()
    assert rate[3] == 1.0
    np.testing.assert_array_equal(rate_from_log(np.array([-2.0, 3.0])), np.exp([-2.0, 3.0]))


class _RecordingArray(np.ndarray):
    """An array that records the floating-point error state of every ufunc call on it."""

    states: ClassVar[list[dict[str, str]]] = []

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        _RecordingArray.states.append(dict(np.geterr()))
        plain = tuple(np.asarray(x) if isinstance(x, _RecordingArray) else x for x in inputs)
        return getattr(ufunc, method)(*plain, **kwargs)


def test_quiet_matmul_hides_only_the_flags_of_a_finite_product() -> None:
    # D-194: the product is that of a @ b; the three flags are ignored only while the result is
    # finite, and a non-finite product is computed again under the caller's error state, so a
    # real overflow or invalid value warns exactly as a plain product would.
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(40, 6)), rng.normal(size=(6, 3))
    np.testing.assert_array_equal(quiet_matmul(a, b), a @ b)
    np.testing.assert_array_equal(quiet_matmul(a.T, a[:, 0]), a.T @ a[:, 0])
    flags = ("divide", "over", "invalid")
    big = np.array([[1e200, 1e200]])
    _RecordingArray.states = []
    with warnings.catch_warnings(), np.errstate(all="warn"):
        warnings.simplefilter("ignore")  # whether a plain product warns depends on the BLAS
        finite = quiet_matmul(a.view(_RecordingArray), b)
        infinite = quiet_matmul(big.view(_RecordingArray), big.T)
    np.testing.assert_array_equal(finite, a @ b)
    assert np.isposinf(infinite).all()
    assert [[state[flag] for flag in flags] for state in _RecordingArray.states] == [
        ["ignore"] * 3,  # the finite product: computed once, quietly
        ["ignore"] * 3,  # the infinite one: quietly, then again under the caller's state
        ["warn"] * 3,
    ]
    with warnings.catch_warnings(record=True) as plain:
        warnings.simplefilter("always")
        expected = big @ big.T
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        np.testing.assert_array_equal(quiet_matmul(big, big.T), expected)
    assert [str(w.message) for w in caught] == [str(w.message) for w in plain]


# --- Null -----------------------------------------------------------------------------


def test_null_predicts_the_observed_frequency(small: Dataset) -> None:
    model = Null().fit(small)
    assert small.claim_count is not None
    assert model.constant == float(small.claim_count.sum()) / float(small.exposure.sum())
    np.testing.assert_array_equal(model.predict(small), np.full(len(small), model.constant))
    assert repr(model) == "Null()"
    with pytest.raises(RuntimeError, match="not fitted"):
        _ = Null().constant
    assert not hasattr(Null, "rate")  # removed at 1.0 (D-175): use Null.constant


def test_null_scores_about_zero(loglinear: Scenario) -> None:
    # 0 is the best constant c* on the test data itself, so the Score of any constant is at
    # most 0. A constant c costs about (c - c*)^2 / c* per unit of exposure more than c*,
    # while c* costs about c* Var(log lambda) more than the truth. The training frequency
    # is off by about 1 / sqrt(4,000 claims) = 1.6 % (plus the feature mix of the test
    # data), so the Score is about -(0.016^2) / 0.25 = -0.001; -0.02 is 4 such errors.
    assert -0.02 < loglinear.score(Null().fit(loglinear.train)) <= 0.0


# --- PoissonGLM -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def loglinear_glm(loglinear: Scenario) -> Any:
    return PoissonGLM().fit(loglinear.train)


@needs_glm
def test_glm_exposes_named_parameters_and_their_covariance(loglinear_glm: Any) -> None:
    model = loglinear_glm
    assert model.converged is True
    assert 1 <= model.n_iter < 30
    assert model.columns == DESIGN_COLUMNS
    assert repr(model) == "PoissonGLM()"

    params, covariance, errors = model.params, model.covariance, model.std_errors
    assert isinstance(params, pd.Series)
    assert isinstance(covariance, pd.DataFrame)
    assert params.dtype == np.float64
    assert list(params.index) == list(DESIGN_COLUMNS)
    assert list(covariance.index) == list(covariance.columns) == list(DESIGN_COLUMNS)
    assert list(errors.index) == list(DESIGN_COLUMNS)
    assert params.loc["fuel[diesel]"] == params.iloc[DESIGN_SLICES["fuel"].start]

    matrix = covariance.to_numpy()
    assert np.isfinite(matrix).all()
    np.testing.assert_allclose(matrix, matrix.T, rtol=1e-9, atol=1e-18)
    assert (np.linalg.eigvalsh(matrix) > 0.0).all()
    np.testing.assert_allclose(errors.to_numpy(), np.sqrt(np.diag(matrix)), rtol=1e-12)

    # The attributes are copies: changing them does not change the model.
    params.iloc[0] = 99.0
    covariance.iloc[0, 0] = 99.0
    assert model.params.iloc[0] != 99.0
    assert model.covariance.iloc[0, 0] != 99.0


def fisher_covariance(design: np.ndarray, mean: np.ndarray) -> Any:
    """Return the inverse Fisher information of a Poisson regression at the true means."""
    return np.linalg.inv(np.dot(design.T, design * mean[:, None]))


@needs_glm
def test_glm_recovers_the_true_coefficients_within_robust_errors(
    loglinear: Scenario, loglinear_glm: Any
) -> None:
    train = loglinear.train
    error = loglinear_glm.params.to_numpy() - true_coefficients()
    # With Poisson counts the estimate is asymptotically normal with the inverse Fisher
    # information at the true means as covariance; the Wald statistic is then chi-square
    # with 39 degrees of freedom and exceeds its 0.999 quantile (72.1) with probability
    # 0.001.
    truth = fisher_covariance(linear_design(train.X)[0], train.exposure * loglinear.train_rate)
    wald = float(error.dot(np.linalg.solve(truth, error)))
    assert wald < chi2.ppf(0.999, df=len(error))
    # Each robust z-value is about standard normal: |z| > 4 for one of 39 has probability
    # at most 39 * 6.3e-5 = 0.0025 (Bonferroni).
    assert np.abs(error / loglinear_glm.std_errors.to_numpy()).max() < 4.0
    # The robust errors estimate the true standard errors. Their median ratio varied with
    # a standard deviation of about 0.01 over 30 replications of this design (with
    # overdispersed counts, which make it noisier), so 0.05 is five of them.
    ratio = loglinear_glm.std_errors.to_numpy() / np.sqrt(np.diag(truth))
    assert float(np.median(ratio)) == pytest.approx(1.0, abs=0.05)
    # The estimate is informative: bonus_malus (true 0.9) is far from 0 in robust errors.
    assert loglinear_glm.params["bonus_malus"] / loglinear_glm.std_errors["bonus_malus"] > 4.0


@needs_glm
def test_glm_predicts_a_loglinear_truth_closely(loglinear: Scenario, loglinear_glm: Any) -> None:
    prediction = loglinear_glm.predict(loglinear.test)
    # The excess of a correctly specified fit is about chi2_p / (number of claims) per
    # unit of exposure and the best constant's about Var(log lambda), so the Score is
    # about 1 - 39 / (4,049 * 0.25) = 0.96, with a standard deviation of about 0.01
    # (sqrt(2 / 39) of the shortfall). 0.9 is six of them below.
    assert loglinear.score(loglinear_glm) > 0.9
    # The overall level is the intercept, estimated within about 1 / sqrt(4,049) = 1.6 %.
    exposure = loglinear.test.exposure
    overall = float((exposure * prediction).sum() / (exposure * loglinear.test_rate).sum())
    assert overall == pytest.approx(1.0, abs=0.05)
    # The error of a log prediction has variance x' V x, about 39 / 4,049 on average, so
    # its typical size is about 0.1 and the median absolute error about 0.067; it scales
    # with sqrt(chi2_39 / 39), which exceeds 1.5 with probability below 1e-4.
    log_ratio = np.abs(np.log(prediction / loglinear.test_rate))
    assert float(np.median(log_ratio)) < 0.1


def sandwich(design: np.ndarray, counts: np.ndarray, mean: np.ndarray) -> tuple[Any, Any]:
    """Return the model-based and the HC0 (White) covariance of a Poisson regression."""
    bread = np.linalg.inv(np.dot(design.T, design * mean[:, None]))
    meat = np.dot(design.T, design * ((counts - mean) ** 2)[:, None])
    return bread, np.dot(np.dot(bread, meat), bread)


@needs_glm
def test_glm_covariance_is_the_hc0_sandwich(loglinear: Scenario, loglinear_glm: Any) -> None:
    train = loglinear.train
    design = linear_design(train.X)[0]
    mean = train.exposure * loglinear_glm.predict(train)
    _, robust = sandwich(design, train.claim_count.astype(np.float64), mean)
    np.testing.assert_allclose(loglinear_glm.covariance.to_numpy(), robust, rtol=1e-6)
    # The fit is the maximum of the Poisson likelihood: the score is zero.
    gradient = np.dot(design.T, train.claim_count - mean)
    assert np.abs(gradient).max() < 1e-6 * train.claim_count.sum()


@needs_glm
def test_glm_errors_stay_valid_under_overdispersion() -> None:
    # Unobserved heterogeneity (a gamma factor G with mean 1 and variance 1) keeps the
    # mean log-linear but makes Var(N) = m (1 + m) with m = e * lambda. The sandwich
    # estimates the true covariance B M B (B the inverse Fisher information, M the
    # variance of the score); the model-based errors (B alone) are too small.
    X, exposure = make_features(N_TRAIN, seed=15)  # noqa: N806
    frailty = sample_stream(15, "frailty").gamma(1.0, 1.0, size=N_TRAIN)
    train = make_dataset(X, exposure, loglinear_rate(X) * frailty, seed=15)
    model = PoissonGLM().fit(train)
    error = model.params.to_numpy() - true_coefficients()
    assert np.abs(error / model.std_errors.to_numpy()).max() < 4.0  # Bonferroni, as above

    design = linear_design(X)[0]
    mean = exposure * loglinear_rate(X)
    bread = fisher_covariance(design, mean)
    meat = np.dot(design.T, design * (mean * (1.0 + mean))[:, None])
    truth = np.dot(np.dot(bread, meat), bread)
    assert float(error.dot(np.linalg.solve(truth, error))) < chi2.ppf(0.999, df=len(error))
    # The overdispersion inflates the true errors by 8 % to 25 % (11 % in the median) ...
    inflation = np.sqrt(np.diag(truth) / np.diag(bread))
    assert inflation.min() > 1.05
    # ... and the robust errors follow: their median ratio to the true ones had a standard
    # deviation of about 0.01 over 30 replications, so 0.05 is five of them.
    ratio = model.std_errors.to_numpy() / np.sqrt(np.diag(truth))
    assert float(np.median(ratio)) == pytest.approx(1.0, abs=0.05)
    # The model-based errors at the fitted means miss the inflation.
    naive, _ = sandwich(
        design, train.claim_count.astype(np.float64), exposure * model.predict(train)
    )
    assert float(np.median(np.sqrt(np.diag(naive)) / np.sqrt(np.diag(truth)))) < 0.95


@needs_glm
def test_glm_uses_aux_columns_linearly_after_the_linear_design(
    small: Dataset, fitted: Fitted
) -> None:
    model = fitted(PoissonGLM)
    assert model.columns == (*DESIGN_COLUMNS, "aux_01", "aux_02", "aux_03")
    assert list(model.params.index[-3:]) == ["aux_01", "aux_02", "aux_03"]
    assert model.covariance.shape == (42, 42)
    # The aux columns are noise: their coefficients are zero within the errors.
    z = model.params.iloc[-3:] / model.std_errors.iloc[-3:]
    assert np.abs(z.to_numpy()).max() < 4.0
    # Linear on the log scale: one unit of aux_02 multiplies the frequency by exp(coef).
    shifted = dataset_of(small.X.assign(aux_02=small.X["aux_02"] + 1.0))
    np.testing.assert_allclose(
        shifted.X.pipe(lambda _: model.predict(shifted)) / model.predict(small),
        np.exp(model.params["aux_02"]),
        rtol=1e-10,
    )


@needs_glm
def test_glm_without_aux_columns_has_exactly_the_linear_design(
    small: Dataset, fitted: Fitted
) -> None:
    plain = Dataset(small.policy_id, small.X[list(FEATURES)], small.exposure, small.claim_count)
    model = PoissonGLM().fit(plain)
    assert model.columns == DESIGN_COLUMNS
    # A model fitted without aux columns does not need them to predict, and ignores them.
    np.testing.assert_array_equal(model.predict(small), model.predict(plain))
    # The three aux columns are noise and the counts are Poisson given the features, so
    # the likelihood-ratio statistic of the nested fits is asymptotically chi-square with
    # 3 degrees of freedom; it exceeds its 0.999 quantile (16.27) with probability 0.001.
    counts = small.claim_count.astype(np.float64)
    full = small.exposure * fitted(PoissonGLM).predict(small)
    nested = small.exposure * model.predict(plain)
    statistic = 2.0 * float((counts * np.log(full / nested) - (full - nested)).sum())
    assert 0.0 <= statistic < chi2.ppf(0.999, df=3)


@needs_glm
def test_glm_ignores_area_and_non_numeric_extra_columns(small: Dataset) -> None:
    plain = Dataset(small.policy_id, small.X[list(FEATURES)], small.exposure, small.claim_count)
    X = plain.X.drop(columns="area").assign(note="text", flag=plain.X["driver_age"] > 40)  # noqa: N806
    model = PoissonGLM().fit(Dataset(small.policy_id, X, small.exposure, small.claim_count))
    # The string column is ignored; the boolean one is numeric and enters as 0/1.
    assert model.columns == (*DESIGN_COLUMNS, "flag")
    reference = PoissonGLM().fit(plain)
    assert not np.allclose(model.params.iloc[:39], reference.params)
    without_flag = Dataset(
        small.policy_id, X.drop(columns="flag"), small.exposure, small.claim_count
    )
    np.testing.assert_allclose(
        PoissonGLM().fit(without_flag).params, reference.params, rtol=1e-9, atol=1e-12
    )


def without_levels(data: Dataset) -> Dataset:
    """Drop the policies of region R20 and of hybrid cars."""
    keep = ((data.X["region"] != "R20") & (data.X["fuel"] != "hybrid")).to_numpy()
    return Dataset(
        data.policy_id[keep],
        data.X[keep].reset_index(drop=True),
        data.exposure[keep],
        data.claim_count[keep],
    )


@pytest.mark.parametrize("factory", REGRESSIONS)
def test_a_level_without_training_policies_is_predicted_like_the_reference(
    factory: Factory, small: Dataset
) -> None:
    model = factory().fit(without_levels(small))
    assert model.converged
    unseen = ["fuel[hybrid]", "region[R20]"]
    assert (model.params[unseen] == 0.0).all()
    assert model.std_errors[unseen].isna().all()
    covariance = model.covariance
    assert covariance.loc[unseen].isna().all(axis=None)
    assert covariance[unseen].isna().all(axis=None)
    seen = [name for name in model.columns if name not in unseen]
    assert np.isfinite(covariance.loc[seen, seen].to_numpy()).all()

    X = small.X.iloc[:200].reset_index(drop=True)  # noqa: N806
    X_unseen = X.assign(  # noqa: N806
        fuel=pd.Categorical(["hybrid"] * 200, categories=CATEGORIES["fuel"]),
        region=pd.Categorical(["R20"] * 200, categories=CATEGORIES["region"]),
    )
    X_reference = X.assign(  # noqa: N806
        fuel=pd.Categorical(["petrol"] * 200, categories=CATEGORIES["fuel"]),
        region=pd.Categorical(["R01"] * 200, categories=CATEGORIES["region"]),
    )
    np.testing.assert_allclose(
        model.predict(dataset_of(X_unseen)), model.predict(dataset_of(X_reference)), rtol=1e-12
    )


@needs_glm
def test_glm_with_a_rank_deficient_design_predicts_but_reports_no_covariance(
    small: Dataset, fitted: Fitted
) -> None:
    # A constant column repeats the intercept: the coefficients are not identified.
    X = small.X.assign(aux_constant=1.0)  # noqa: N806
    data = Dataset(small.policy_id, X, small.exposure, small.claim_count)
    model = PoissonGLM().fit(data)
    assert model.covariance.isna().all(axis=None)
    assert model.std_errors.isna().all()
    assert np.isfinite(model.params.to_numpy()).all()
    # The fitted frequencies are still those of the identified model.
    np.testing.assert_allclose(model.predict(data), fitted(PoissonGLM).predict(small), rtol=1e-6)


@needs_glm
def test_a_singular_information_matrix_is_fatal_only_with_an_identified_design(
    small: Dataset, fitted: Fitted, monkeypatch: pytest.MonkeyPatch
) -> None:
    # With OpenBLAS on Linux the inversion for a rank-deficient design raises (D-238).
    sandwich = pytest.importorskip("statsmodels.stats.sandwich_covariance")

    def singular(*args: object, **kwargs: object) -> None:
        raise np.linalg.LinAlgError("Singular matrix")

    expected = fitted(PoissonGLM).predict(small)
    monkeypatch.setattr(sandwich, "cov_white_simple", singular)
    X = small.X.assign(aux_constant=1.0)  # noqa: N806
    data = Dataset(small.policy_id, X, small.exposure, small.claim_count)
    model = PoissonGLM().fit(data)
    assert model.covariance.isna().all(axis=None)
    np.testing.assert_allclose(model.predict(data), expected, rtol=1e-6)
    with pytest.raises(RuntimeError, match=r"could not be fitted.*Singular matrix"):
        PoissonGLM().fit(small)


@pytest.mark.parametrize(
    ("factory", "kept", "left_out", "k"),
    [
        pytest.param(PoissonGLM, 9, 21, 16, id="PoissonGLM", marks=needs_glm),
        pytest.param(PoissonGAM, 5, 25, 65, id="PoissonGAM", marks=needs_gam),
    ],
)
def test_a_fit_with_no_more_policies_than_coefficients_is_refused(
    factory: Factory, kept: int, left_out: int, k: int, small: Dataset
) -> None:
    # 30 policies with their real counts (3 claims): most levels have no claims, so their
    # policies are left out first, and the rest are still fewer than the coefficients.
    few = Dataset(
        small.policy_id[:30], small.X.iloc[:30], small.exposure[:30], small.claim_count[:30]
    )
    with pytest.raises(
        ValueError,
        match=rf"needs more training policies than estimable coefficients, but it has {kept} "
        rf"policies \(after leaving out the {left_out} policies of design columns without "
        rf"claims\) for {k} coefficients: .* maximum-likelihood estimate generally does not exist",
    ):
        factory().fit(few)


@needs_glm
def test_the_refusal_ends_at_one_more_policy_than_coefficients() -> None:
    design = np.column_stack([np.ones(4), [1.0, 1.5, 2.0, 2.5], [0.3, -0.2, 0.1, -0.4]])
    counts, exposure = np.array([1.0, 2.0, 1.0, 3.0]), np.ones(4)
    with pytest.raises(ValueError, match="it has 3 policies for 3 coefficients"):
        _regression.fit_poisson(design[:3], counts[:3], exposure[:3], model="M")
    # With every count positive no direction can push a fitted mean to 0, so the
    # estimate exists as soon as there is one policy more than coefficients.
    fit = _regression.fit_poisson(design, counts, exposure, model="M")
    assert fit.converged
    assert np.isfinite(fit.params).all()
    assert np.isfinite(fit.covariance).all()


@needs_glm
def test_other_statsmodels_warnings_reach_the_caller(
    small: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    from statsmodels.genmod.generalized_linear_model import GLM

    original = GLM.fit

    def fit(self: Any, *args: Any, **kwargs: Any) -> Any:
        warnings.warn("a warning of statsmodels", UserWarning, stacklevel=2)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(GLM, "fit", fit)
    with pytest.warns(UserWarning, match="a warning of statsmodels"):
        PoissonGLM().fit(small)


@needs_glm
def test_fit_poisson_refuses_counts_without_claims() -> None:
    with pytest.raises(ValueError, match="without claims the Poisson maximum-likelihood estimate"):
        _regression.fit_poisson(np.ones((5, 1)), np.zeros(5), np.ones(5), model="M")


def without_claims_in(data: Dataset, feature: str, level: str) -> Dataset:
    """Drop the policies of one level that have claims; the others keep their real counts."""
    keep = ~((data.X[feature] == level).to_numpy() & (data.claim_count > 0))
    return Dataset(
        data.policy_id[keep],
        data.X[keep].reset_index(drop=True),
        data.exposure[keep],
        data.claim_count[keep],
    )


@pytest.mark.parametrize("factory", REGRESSIONS)
def test_a_level_without_training_claims_is_left_out_with_a_warning(
    factory: Factory, small: Dataset
) -> None:
    data = without_claims_in(small, "region", "R20")
    level = data.X["region"] == "R20"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = factory().fit(data)
    # Exactly one warning, naming the model, the column and the policies left out.
    assert [str(record.message) for record in caught] == [
        f"{factory.__name__}: the training policies of the columns ['region[R20]'] have no "
        "claims, so their coefficients have no maximum-likelihood estimate; they are set to 0 "
        f"(their covariance is NaN) and those {int(level.sum())} policies are left out of the fit"
    ]
    assert caught[0].category is RuntimeWarning
    assert model.converged
    assert model.params["region[R20]"] == 0.0
    assert np.isnan(model.std_errors["region[R20]"])
    covariance = model.covariance
    assert covariance.loc["region[R20]"].isna().all()
    assert covariance["region[R20]"].isna().all()
    seen = [name for name in model.columns if name != "region[R20]"]
    assert np.isfinite(covariance.loc[seen, seen].to_numpy()).all()
    # The level is predicted like the reference level, not with a rate near 0.
    X = data.X[level.to_numpy()].reset_index(drop=True)  # noqa: N806
    reference = X.assign(region=pd.Categorical(["R01"] * len(X), categories=CATEGORIES["region"]))
    np.testing.assert_allclose(
        model.predict(dataset_of(X)), model.predict(dataset_of(reference)), rtol=1e-12
    )


@needs_glm
def test_glm_without_claims_in_a_level_is_the_glm_without_its_policies(small: Dataset) -> None:
    # The likelihood of the policies of a level without claims is maximal in the limit of
    # a coefficient of minus infinity, where they add nothing: the other coefficients are
    # those of the fit without these policies, computed from the very same matrix.
    data = without_claims_in(small, "region", "R20")
    with pytest.warns(RuntimeWarning, match=r"\['region\[R20\]'\] have no claims"):
        model = PoissonGLM().fit(data)
    keep = (data.X["region"] != "R20").to_numpy()
    without = Dataset(
        data.policy_id[keep],
        data.X[keep].reset_index(drop=True),
        data.exposure[keep],
        data.claim_count[keep],
    )
    reference = PoissonGLM().fit(without)
    np.testing.assert_array_equal(model.params.to_numpy(), reference.params.to_numpy())
    np.testing.assert_array_equal(model.covariance.to_numpy(), reference.covariance.to_numpy())


@pytest.mark.parametrize("factory", REGRESSIONS)
def test_a_reference_level_without_claims_is_reported(factory: Factory, small: Dataset) -> None:
    # No single column sees a reference level without claims: lowering the intercept and
    # raising every other region by the same amount lowers only region R01. The fit
    # follows that direction until IRLS stops, so the rates of R01 fall towards 0.
    data = without_claims_in(small, "region", "R01")
    with pytest.warns(RuntimeWarning, match="the maximum-likelihood estimate may not exist"):
        model = factory().fit(data)
    level = (data.X["region"] == "R01").to_numpy()
    overall = data.claim_count.sum() / data.exposure.sum()
    rate = model.predict(data)
    assert (rate[level] < _regression.MIN_RATE_RATIO * overall).all()
    assert (rate[~level] >= _regression.MIN_RATE_RATIO * overall).all()


@needs_glm
def test_statsmodels_perfect_separation_becomes_the_warning_of_the_fit() -> None:
    # Group A (the first three policies) has no claims, group B two policies with one claim
    # each: IRLS reproduces every count, which statsmodels reports as perfect separation.
    design = np.column_stack([np.ones(5), [0.0, 0.0, 0.0, 1.0, 1.0]])
    counts, exposure = np.array([0.0, 0.0, 0.0, 1.0, 1.0]), np.ones(5)
    from statsmodels.genmod.families import Poisson
    from statsmodels.genmod.generalized_linear_model import GLM
    from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

    with pytest.warns(PerfectSeparationWarning):
        GLM(counts, design, family=Poisson()).fit()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _regression.fit_poisson(design, counts, exposure, model="M")
    assert [record.category for record in caught] == [RuntimeWarning]
    assert str(caught[0].message).startswith(
        "M: the maximum-likelihood estimate may not exist; 3 training policies"
    )


@pytest.mark.parametrize("factory", REGRESSIONS)
def test_non_convergence_is_reported(
    factory: Factory, small: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_regression, "MAX_ITERATIONS", 2)
    model = factory()
    with pytest.warns(RuntimeWarning, match="did not converge in 2 IRLS iterations"):
        model.fit(small)
    assert model.converged is False
    assert model.n_iter == 2
    assert (model.predict(small) > 0.0).all()


@pytest.mark.parametrize("factory", REGRESSIONS)
def test_fitted_attributes_need_a_fit(factory: Factory) -> None:
    model = factory()
    for attribute in ("params", "covariance", "std_errors", "columns", "converged", "n_iter"):
        with pytest.raises(RuntimeError, match="is not fitted yet"):
            getattr(model, attribute)


@pytest.mark.parametrize("factory", REGRESSIONS)
def test_regressions_reject_unusable_features(
    factory: Factory, small: Dataset, fitted: Fitted
) -> None:
    name = factory.__name__
    model = fitted(factory)

    def data(X: pd.DataFrame) -> Dataset:  # noqa: N803
        return Dataset(small.policy_id, X, small.exposure, small.claim_count)

    with pytest.raises(ValueError, match=r"X lacks the columns \['aux_02'\] that " + name):
        model.predict(data(small.X.drop(columns="aux_02")))
    with pytest.raises(ValueError, match="fuel"):
        factory().fit(data(small.X.drop(columns="fuel")))
    with pytest.raises(ValueError, match="fuel"):
        model.predict(data(small.X.drop(columns="fuel")))

    # Spec §13.9 (D-127): a missing value is imputed, no longer refused. At predict it takes
    # the lower median of the valid training values, so the row is predicted at that value.
    missing = small.X.assign(aux_01=small.X["aux_01"].where(small.X.index != 3))
    assert (factory().fit(data(missing)).predict(data(missing)) > 0.0).all()
    median = model._imputed["aux_01"]
    np.testing.assert_array_equal(
        model.predict(data(missing)),
        model.predict(data(missing.assign(aux_01=missing["aux_01"].fillna(median)))),
    )
    # An infinite value of an extra numeric column has no range to be invalid in: it still
    # raises, as in v0.3.
    infinite = small.X.assign(aux_01=small.X["aux_01"].where(small.X.index != 3, np.inf))
    with pytest.raises(ValueError, match=r"column 'aux_01' of X has 1 infinite values"):
        factory().fit(data(infinite))
    with pytest.raises(ValueError, match=r"first at row 3\); " + name):
        model.predict(data(infinite))

    # A density of 0 lies outside its logical range: invalid, so imputed (rule 1 of §13.9).
    np.testing.assert_array_equal(
        model.predict(data(small.X.assign(density=0.0))),
        model.predict(data(small.X.assign(density=model._imputed["density"]))),
    )
    electric = small.X.assign(fuel=["electric"] * len(small))
    with pytest.raises(ValueError, match="'fuel' has a value outside its category list"):
        model.predict(data(electric))

    with pytest.raises(ValueError, match=r"\['intercept'\], whose names are taken"):
        factory().fit(data(small.X.assign(intercept=1.5)))
    numbered = small.X.rename(columns={"aux_03": 3})
    with pytest.raises(TypeError, match=name + r" needs string column names in X, got 3 \(int\)"):
        factory().fit(data(numbered))


@needs_glm
def test_glm_rejects_extra_columns_named_like_design_columns(small: Dataset) -> None:
    X = small.X.assign(**{"fuel[diesel]": 1.0})  # noqa: N806
    with pytest.raises(ValueError, match=r"fuel\[diesel\].*taken by the linear design"):
        PoissonGLM().fit(Dataset(small.policy_id, X, small.exposure, small.claim_count))


@pytest.mark.parametrize("factory", REGRESSIONS)
def test_prediction_equals_the_design_matrix_times_the_coefficients(
    factory: Factory, small: Dataset, fitted: Fitted
) -> None:
    # fit uses the dense matrix, predict a path that never forms it: they must agree.
    model = fitted(factory)
    frame = pd.concat([small.X.iloc[:500], extreme_frame(small.X)], ignore_index=True)
    matrix = model._design.matrix(frame)
    assert matrix.shape == (508, len(model.columns))
    np.testing.assert_allclose(
        np.log(model.predict(dataset_of(frame))),
        matrix.dot(model.params.to_numpy()),
        rtol=1e-10,
        atol=1e-10,
    )


# --- PoissonGAM -----------------------------------------------------------------------


@needs_gam
def test_gam_design_is_full_rank_despite_lumpy_features(small: Dataset, fitted: Fitted) -> None:
    # bonus_malus has about 64 % of its mass at 50 and vehicle_power a dozen values; the
    # knot rule keeps their bases full rank, so every coefficient is identified.
    assert float((small.X["bonus_malus"] == 50).mean()) > 0.6
    assert small.X["vehicle_power"].nunique() <= 12
    model = fitted(PoissonGAM)
    matrix = model._design.matrix(small.X)
    assert np.linalg.matrix_rank(matrix) == len(model.columns)
    assert model.converged
    assert np.isfinite(model.covariance.to_numpy()).all()
    knots = model.knots
    for name in ("bonus_malus", "vehicle_power"):
        assert np.all(np.diff(knots[name]) > 0.0)
    assert knots["bonus_malus"][0] == pytest.approx(np.log(0.5))


@needs_gam
def test_gam_columns_with_and_without_aux_columns(small: Dataset, fitted: Fitted) -> None:
    model = fitted(PoissonGAM)
    assert repr(model) == "PoissonGAM(n_knots=6)"
    assert model.columns[0] == "intercept"
    assert list(model.knots) == [*NUMERIC_FEATURES, "aux_01", "aux_02", "aux_03"]
    for name, knots in model.knots.items():
        # A spline with k interior knots owns k + 3 columns (cubic, first function dropped).
        width = sum(column.startswith(f"{name}[s") for column in model.columns)
        assert width == len(knots) - 2 + 3
    for name in ("vehicle_brand", "fuel", "region"):
        levels = [column for column in model.columns if column.startswith(f"{name}[")]
        assert levels == [f"{name}[{level}]" for level in CATEGORIES[name][1:]]
    assert not any(column.startswith("area") for column in model.columns)

    plain = Dataset(small.policy_id, small.X[list(FEATURES)], small.exposure, small.claim_count)
    without = PoissonGAM().fit(plain)
    assert list(without.knots) == list(NUMERIC_FEATURES)
    assert len(without.columns) == len(model.columns) - sum(
        column.startswith("aux_") for column in model.columns
    )
    np.testing.assert_array_equal(without.predict(small), without.predict(plain))
    # A constant extra column carries no information and gets no column.
    constant = small.X.assign(aux_constant=1.0)
    with_constant = PoissonGAM().fit(
        Dataset(small.policy_id, constant, small.exposure, small.claim_count)
    )
    assert with_constant.columns == model.columns
    assert with_constant.knots["aux_constant"] == (1.0, 1.0)


@needs_gam
def test_gam_is_constant_beyond_the_boundary_knots(small: Dataset, fitted: Fitted) -> None:
    model = fitted(PoissonGAM)
    frame = small.X.iloc[:2].reset_index(drop=True)
    lower, upper = model.knots["driver_age"][0], model.knots["driver_age"][-1]
    assert upper < 90.0  # so 90 lies beyond the upper boundary knot
    at = model.predict(dataset_of(frame.assign(driver_age=[lower, upper])))
    # The ends of the logical range (an age outside it is invalid and imputed, spec §13.9).
    beyond = model.predict(dataset_of(frame.assign(driver_age=[18.0, 90.0])))
    np.testing.assert_allclose(beyond, at, rtol=1e-12)


@needs_gam
@pytest.mark.parametrize("n_knots", [True, 1.5, "6", None])
def test_gam_rejects_a_non_integer_number_of_knots(n_knots: Any) -> None:
    with pytest.raises(TypeError, match="n_knots must be an int"):
        PoissonGAM(n_knots=n_knots)


@needs_gam
@pytest.mark.parametrize("n_knots", [-1, 51])
def test_gam_rejects_a_number_of_knots_out_of_range(n_knots: Any) -> None:
    with pytest.raises(ValueError, match=r"n_knots must be between 0 and 50"):
        PoissonGAM(n_knots=n_knots)


@needs_gam
def test_gam_takes_keyword_arguments_only(small: Dataset) -> None:
    with pytest.raises(TypeError):
        PoissonGAM(3)  # type: ignore[call-arg]
    model = PoissonGAM(n_knots=np.int64(0)).fit(small)  # type: ignore[arg-type]
    assert repr(model) == "PoissonGAM(n_knots=0)"
    assert all(len(knots) == 2 for knots in model.knots.values())


def test_spline_knots_on_a_point_mass_and_on_few_values() -> None:
    values = np.concatenate([np.full(640, 50.0), np.arange(51.0, 411.0)])
    lower, upper, knots, degree = gam.spline_knots(values)
    assert (lower, degree) == (50.0, 3)
    assert len(knots) == 6
    # The point mass at the lower boundary does not absorb the interior knots.
    assert lower < knots[0]
    assert knots[-1] < upper
    assert gam.spline_knots(np.array([1.0, 2.0, 2.0, 3.0]), tail_share=0.0) == (1.0, 3.0, (), 2)
    assert gam.spline_knots(np.full(10, 4.0)) == (4.0, 4.0, (), 0)


def spline_rank_deficit(values: np.ndarray, n_knots: int) -> int:
    """Return how far intercept plus spline basis on `values` fall short of full rank."""
    spline = gam._Spline("x", False, *gam.spline_knots(values, n_knots))
    matrix = np.column_stack([np.ones(values.size), spline.basis(values)])
    return int(matrix.shape[1]) - int(np.linalg.matrix_rank(matrix))


@needs_gam
@given(
    values=st.lists(st.integers(0, 15), min_size=1, max_size=400),
    lump=st.integers(0, 600),
    n_knots=st.integers(0, 12),
)
def test_spline_basis_is_full_rank_for_any_training_values(
    values: list[int], lump: int, n_knots: Any
) -> None:
    # The knots interlace the training values (Schoenberg-Whitney), whatever their
    # distribution: few distinct values, ties, and a large point mass at the minimum.
    data = np.asarray([*values, *([min(values)] * lump)], dtype=np.float64)
    assert spline_rank_deficit(data, n_knots) == 0


@needs_gam
def test_gam_beats_the_glm_on_a_smooth_additive_truth(smooth: Scenario) -> None:
    # Both scores are estimated within a few hundredths here (the shortfall from
    # estimation is about p / (claims * Var(log lambda)) with sqrt(2 / p) relative
    # noise); the GLM cannot represent the bends of the truth, which costs it far more.
    glm_score = smooth.score(PoissonGLM().fit(smooth.train))
    gam_score = smooth.score(PoissonGAM().fit(smooth.train))
    assert gam_score > 0.8
    assert gam_score > glm_score + 0.3


# --- LightGBMPoisson ------------------------------------------------------------------


@needs_lgbm
def test_lightgbm_beats_glm_and_gam_on_an_interaction(interaction: Scenario) -> None:
    # The truth has no main effects of its own, so additive models find little; the
    # margin is ten times the estimation noise of the scores (a few hundredths).
    scores = {
        factory.__name__: interaction.score(factory().fit(interaction.train))
        for factory in (PoissonGLM, PoissonGAM, LightGBMPoisson)
    }
    assert scores["LightGBMPoisson"] > 0.8
    assert scores["LightGBMPoisson"] > max(scores["PoissonGLM"], scores["PoissonGAM"]) + 0.3


@needs_lgbm
def test_lightgbm_is_deterministic(small: Dataset, fitted: Fitted) -> None:
    again = LightGBMPoisson().fit(small)
    np.testing.assert_array_equal(again.predict(small), fitted(LightGBMPoisson).predict(small))
    other_seed = LightGBMPoisson(seed=1).fit(small)
    assert not np.array_equal(other_seed.predict(small), again.predict(small))


@needs_lgbm
def test_lightgbm_barely_changes_when_policies_are_split_into_two_rows(
    small: Dataset, fitted: Fitted
) -> None:
    # Trees count rows (min_data_in_leaf, bagging), so the fit is not identical. But a
    # model that mishandled the exposure would shift every prediction by a factor of 2;
    # instead the two fits agree better with each other than with the truth.
    model = fitted(LightGBMPoisson)
    doubled = LightGBMPoisson().fit(split_rows(small, seed=1))
    shift = np.log(doubled.predict(small) / model.predict(small))
    error = np.log(model.predict(small) / loglinear_rate(small.X))
    assert abs(float(shift.mean())) < 0.1 * np.log(2.0)
    assert float((shift**2).mean()) < float((error**2).mean())


@needs_lgbm
def test_lightgbm_uses_every_column(small: Dataset, fitted: Fitted) -> None:
    model = fitted(LightGBMPoisson)
    assert model.feature_names == tuple(small.X.columns)
    assert model.booster.num_trees() == lgbm.DEFAULT_PARAMS["num_boost_round"]
    assert repr(model) == "LightGBMPoisson()"
    with pytest.raises(ValueError, match=r"X lacks the columns \['area'\] that LightGBMPoisson"):
        model.predict(dataset_of(small.X.drop(columns="area")))


@needs_lgbm
def test_lightgbm_handles_string_columns_and_unseen_labels(small: Dataset) -> None:
    X = small.X.assign(colour=np.where(small.X["driver_age"] > 40, "red", "blue"))  # noqa: N806
    model = LightGBMPoisson(num_boost_round=20).fit(
        Dataset(small.policy_id, X, small.exposure, small.claim_count)
    )
    unseen = dataset_of(X.iloc[:5].assign(colour="green").reset_index(drop=True))
    prediction = model.predict(unseen)
    assert np.isfinite(prediction).all()
    assert (prediction > 0.0).all()
    with pytest.raises(TypeError, match="dtype"):
        LightGBMPoisson().fit(
            Dataset(
                small.policy_id,
                X.assign(when=pd.Timestamp("2026-01-01")),
                small.exposure,
                small.claim_count,
            )
        )


@needs_lgbm
def test_lightgbm_validates_its_hyperparameters() -> None:
    model = LightGBMPoisson(num_boost_round=50.0, learning_rate=1, seed=np.int64(3))
    hyperparameters = model.hyperparameters
    assert hyperparameters["num_boost_round"] == 50
    assert type(hyperparameters["num_boost_round"]) is int
    assert type(hyperparameters["learning_rate"]) is float
    assert repr(model) == "LightGBMPoisson(num_boost_round=50, learning_rate=1.0, seed=3)"
    assert dict(lgbm.DEFAULT_PARAMS) == LightGBMPoisson().hyperparameters
    # D-175: a read-only property that returns a copy; the attribute params is gone
    hyperparameters["num_boost_round"] = 7
    assert model.hyperparameters["num_boost_round"] == 50
    with pytest.raises(AttributeError):
        model.hyperparameters = {}  # type: ignore[misc]
    assert not hasattr(model, "params")
    with pytest.raises(ValueError, match=r"unknown hyperparameter 'num_leaf' \(did you mean"):
        LightGBMPoisson(num_leaf=8)
    with pytest.raises(ValueError, match=r"unknown hyperparameter 'objective'"):
        LightGBMPoisson(objective="gamma")
    with pytest.raises(TypeError, match="num_leaves must be an integer"):
        LightGBMPoisson(num_leaves=7.5)
    with pytest.raises(TypeError, match="seed must be a number"):
        LightGBMPoisson(seed=True)
    with pytest.raises(TypeError, match="learning_rate must be a real number"):
        LightGBMPoisson(learning_rate="fast")
    with pytest.raises(ValueError, match=r"learning_rate must be in \(0.0, inf\)"):
        LightGBMPoisson(learning_rate=0.0)
    with pytest.raises(ValueError, match=r"feature_fraction must be in \(0.0, 1.0\]"):
        LightGBMPoisson(feature_fraction=1.5)
    with pytest.raises(ValueError, match="num_boost_round"):
        LightGBMPoisson(num_boost_round=0)
    with pytest.raises(ValueError, match="lambda_l2"):
        LightGBMPoisson(lambda_l2=float("nan"))


# --- optional dependencies ------------------------------------------------------------

BLOCK_OPTIONAL = """
import importlib.abc, sys

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in {"statsmodels", "patsy", "lightgbm"}:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None

sys.meta_path.insert(0, Block())
import numpy as np
import insbench.baselines as baselines
from insbench.task import Dataset

assert not {"statsmodels", "patsy", "lightgbm"} & {m.partition(".")[0] for m in sys.modules}
import pandas as pd
data = Dataset(np.arange(1, 3), pd.DataFrame({"x": [1, 2]}), np.ones(2), np.array([0, 1]))
print(baselines.Null().fit(data).constant)
for name in ("PoissonGLM", "PoissonGAM", "LightGBMPoisson", "GammaGLM", "LightGBMTweedie"):
    try:
        getattr(baselines, name)()
    except ImportError as error:
        print(name, "|", error)
"""


def test_baselines_import_without_the_optional_packages() -> None:
    result = subprocess.run(
        [sys.executable, "-c", BLOCK_OPTIONAL],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "0.5"
    messages = dict(line.split(" | ", 1) for line in lines[1:])
    assert list(messages) == [
        "PoissonGLM",
        "PoissonGAM",
        "LightGBMPoisson",
        "GammaGLM",
        "LightGBMTweedie",
    ]
    assert "optional dependency 'statsmodels'" in messages["PoissonGLM"]
    assert "optional dependency 'statsmodels'" in messages["PoissonGAM"]
    assert "optional dependency 'lightgbm'" in messages["LightGBMPoisson"]
    assert "optional dependency 'statsmodels'" in messages["GammaGLM"]
    assert "optional dependency 'lightgbm'" in messages["LightGBMTweedie"]
    for message in messages.values():
        assert message.startswith(message.split()[0] + " needs the optional dependency")
        assert message.endswith(f"Install the baseline models with: {INSTALL_HINT}")
    assert INSTALL_HINT == "pip install 'insbench[baselines]'"


def test_gam_names_patsy_when_only_patsy_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    if not HAS_STATSMODELS:
        pytest.skip("needs statsmodels")
    monkeypatch.setitem(sys.modules, "patsy", None)
    with pytest.raises(ImportError, match=r"PoissonGAM needs the optional dependency 'patsy'"):
        PoissonGAM()


def test_doctests_of_missing_models_are_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    assert missing_packages("Null().fit(train)") == []
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    assert missing_packages(">>> PoissonGAM().fit(data)") == ["patsy", "statsmodels"]
    assert missing_packages(">>> LightGBMPoisson()") == ["lightgbm"]
