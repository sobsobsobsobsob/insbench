"""Tests of the defect rules of LightGBM and `PoissonGLMM` (spec §13.9; D-127, D-141).

The data are the features, exposures and claims of a small level-3 task with
24 vehicle models and 200 postcodes (a tuning seed, D-023), into which the
tests write the defects by hand (`defective_features`): NaN in numeric,
categorical and hc columns, values outside the logical ranges and recorded
exposures above 1 (`recorded_exposure`). Expected values are computed here
independently (sorting, ``math.fsum`` per level, the category lists), or by
the v0.3 building blocks the models wrap (`_LinearDesign`, `prepare_problem`,
`glmm._estimate`), so most equalities are exact: on data without defects the
rules change nothing, and a recorded exposure above 1 changes the inputs of
the same deterministic computation only through the cap. The suite turns
warnings into errors, so every fit here also checks rule 7 (the rules never
warn); `no_warnings` makes it explicit where it is the point of a test.
"""

import functools
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pytest

from insbench import make_task
from insbench.baselines import LightGBMPoisson, LightGBMTweedie, PoissonGLM, PoissonGLMM, glmm
from insbench.baselines._base import claim_totals, extra_numeric_columns, rate_from_log
from insbench.baselines._defects import learn_rules
from insbench.baselines._highcard import high_cardinality_column, learn_columns
from insbench.baselines._sparse import OneHotBlock, prepare_problem
from insbench.baselines.glm import _LinearDesign
from insbench.portfolio import (
    CATEGORICAL_FEATURES,
    CATEGORIES,
    DESIGN_COLUMNS,
    FEATURE_RANGE,
    HIGH_CARDINALITY_FEATURES,
    NUMERIC_FEATURES,
    category_codes,
    linear_design,
)
from insbench.task import Dataset

try:
    import lightgbm

    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False
try:
    import statsmodels  # noqa: F401

    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

needs_lightgbm = pytest.mark.skipif(not HAS_LIGHTGBM, reason="needs lightgbm")
needs_statsmodels = pytest.mark.skipif(not HAS_STATSMODELS, reason="needs statsmodels")

LIGHTGBM = [
    pytest.param(LightGBMPoisson, marks=needs_lightgbm, id="LightGBMPoisson"),
    pytest.param(LightGBMTweedie, marks=needs_lightgbm, id="LightGBMTweedie"),
]

SEED = 6
"""dgp_seed and seed of the task (a tuning seed, D-023)."""

N_POLICIES = 20_000
"""Policies of the task: 16,000 training policies with about 900 claims; no fit here warns."""

OVERRIDES = {"n_vehicle_models": 24, "n_postcodes": 200}
"""Level 3 with few hc levels, so that the GLMM fits take a fraction of a second."""

ROUNDS = 20
"""Boosting rounds of the LightGBM fits: enough to grow real trees, and fast."""

VEHICLE_BLOCK = ("vehicle_age", "vehicle_power", "vehicle_brand", "fuel", "vehicle_model")
"""The ``vehicle`` block of spec §13.6, missing together."""

LOCATION_BLOCK = ("density", "area", "postcode")
"""The ``location`` block of spec §13.6, missing together."""


# --- data -----------------------------------------------------------------------------


def every(n: int, step: int, offset: int) -> np.ndarray:
    """The rows ``offset, offset + step, ...`` of `n` rows, as a mask."""
    return np.asarray(np.arange(n) % step == offset, dtype=np.bool_)


def with_nan(X: pd.DataFrame, mask: np.ndarray, *columns: str) -> pd.DataFrame:  # noqa: N803
    """Make `columns` missing on the rows of `mask`, as spec §13.6 writes them.

    A numeric column becomes float64 with NaN; a categorical keeps its dtype,
    with a missing category.
    """
    out = X.copy()
    for name in columns:
        series = out[name]
        if isinstance(series.dtype, pd.CategoricalDtype):
            out[name] = series.where(~mask)
        else:
            out[name] = np.where(mask, np.nan, series.to_numpy(dtype=np.float64))
    return out


def defective_features(X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
    """Missing blocks, a missing vehicle model alone, merged aux columns and invalid values.

    * invalid values: ``driver_age`` 99 on rows ``i % 37 == 1``,
      ``vehicle_age`` 99 on rows ``i % 41 == 4``, ``density`` 0.5 on rows
      ``i % 43 == 6`` and ``vehicle_power`` +inf on rows ``i % 53 == 9``;
    * ``vehicle`` block: rows ``i % 20 == 3``;
    * ``location`` block: rows ``i % 25 == 4``;
    * ``vehicle_model`` alone: rows ``i % 29 == 11`` (its brand is observed);
    * ``bonus_malus``: rows ``i % 31 == 5``;
    * ``aux_01`` and ``aux_02`` together: rows ``i % 23 == 7``.

    As in the observation layer (spec §13.3) the errors come first and a
    missing cell is NaN whatever its error.
    """
    n = len(X)
    out = X.copy()
    out["driver_age"] = np.where(every(n, 37, 1), 99, out["driver_age"].to_numpy())
    out["vehicle_age"] = np.where(every(n, 41, 4), 99, out["vehicle_age"].to_numpy())
    out["density"] = np.where(every(n, 43, 6), 0.5, out["density"].to_numpy())
    power = out["vehicle_power"].to_numpy(dtype=np.float64)
    out["vehicle_power"] = np.where(every(n, 53, 9), np.inf, power)
    out = with_nan(out, every(n, 20, 3), *VEHICLE_BLOCK)
    out = with_nan(out, every(n, 25, 4), *LOCATION_BLOCK)
    out = with_nan(out, every(n, 29, 11), "vehicle_model")
    out = with_nan(out, every(n, 31, 5), "bonus_malus")
    return with_nan(out, every(n, 23, 7), "aux_01", "aux_02")


def recorded_exposure(exposure: np.ndarray) -> np.ndarray:
    """Overlap artefacts of spec §13.5 on every tenth row: 1 to 83 more days."""
    n = exposure.size
    days = np.rint(exposure * 365.0).astype(np.int64)
    days = np.where(every(n, 10, 0), days + 1 + np.arange(n) % 83, days)
    return np.asarray(days / 365.0, dtype=np.float64)


def replaced(
    data: Dataset,
    X: pd.DataFrame | None = None,  # noqa: N803
    exposure: np.ndarray | None = None,
) -> Dataset:
    """The same policies, claims included, with other features or another exposure."""
    return Dataset(
        data.policy_id,
        data.X if X is None else X,
        data.exposure if exposure is None else exposure,
        data.claim_count,
        claims=data.claims,
    )


@dataclass(frozen=True)
class Parts:
    """Clean and defective training and test parts of the same task."""

    train: Dataset
    test: Dataset
    bad_train: Dataset
    """Defective features and the recorded exposure (some above 1)."""

    bad_test: Dataset
    """Defective features (the test part keeps its clean exposure, spec §13.8)."""


@pytest.fixture(scope="module")
def parts() -> Parts:
    task = make_task(3, n_policies=N_POLICIES, dgp_seed=SEED, seed=SEED, overrides=OVERRIDES)
    train, test = task.split()
    exposure = recorded_exposure(train.exposure)
    assert (exposure > 1.0).sum() > 100  # full-year policies with an overlap
    return Parts(
        train=train,
        test=test,
        bad_train=replaced(train, defective_features(train.X), exposure),
        bad_test=replaced(test, defective_features(test.X)),
    )


def no_warnings(action: Callable[[], Any]) -> Any:
    """Run `action` and fail if it issues any warning (rule 7)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = action()
    assert [str(record.message) for record in caught] == []
    return result


def invalid(name: str, values: np.ndarray) -> np.ndarray:
    """Whether each value lies outside the logical range of its feature, written here."""
    low, high = FEATURE_RANGE[name]
    return (values < low) | (values > high)


def expected_imputation(X: pd.DataFrame, exposure: np.ndarray) -> dict[str, float | str]:  # noqa: N803
    """The imputation values of rule 2, computed by sorting and ``math.fsum`` per level."""
    weights = np.minimum(exposure, 1.0)
    out: dict[str, float | str] = {}
    for name in X.columns:  # a loop over columns, in X order
        if name in CATEGORICAL_FEATURES:
            labels = X[name].astype(object).to_numpy()
            totals = [math.fsum(weights[labels == level].tolist()) for level in CATEGORIES[name]]
            out[name] = CATEGORIES[name][totals.index(max(totals))]  # the first maximum
        elif name in NUMERIC_FEATURES or name in extra_numeric_columns(X):
            values = X[name].to_numpy(dtype=np.float64)
            valid = ~np.isnan(values)
            if name in FEATURE_RANGE:
                valid &= ~invalid(name, values)
            ordered = np.sort(values[valid])
            out[name] = float(ordered[math.ceil(ordered.size / 2) - 1])
    return out


def filled(X: pd.DataFrame, values: dict[str, float | str]) -> pd.DataFrame:  # noqa: N803
    """`X` with its missing and invalid cells replaced by `values`, written independently."""
    out = X.copy()
    for name, value in values.items():
        series = out[name]
        if isinstance(series.dtype, pd.CategoricalDtype):
            out[name] = series.fillna(value)
        else:
            numbers = series.to_numpy(dtype=np.float64)
            bad = np.isnan(numbers)
            if name in FEATURE_RANGE:
                bad |= invalid(name, numbers)
            out[name] = np.where(bad, value, numbers)
    return out


def codes_or_minus_one(series: pd.Series) -> np.ndarray:
    """The category codes of a categorical column, -1 for a missing value."""
    return np.asarray(series.cat.codes, dtype=np.int64)


def close(actual: np.ndarray, expected: np.ndarray, tolerance: float) -> bool:
    """Whether the arrays agree within `tolerance` relative to max(1, |expected|)."""
    scale = np.maximum(1.0, np.abs(expected))
    return bool((np.abs(actual - expected) <= tolerance * scale).all())


# --- LightGBM -------------------------------------------------------------------------


def v03_encoding(X: pd.DataFrame) -> np.ndarray:  # noqa: N803
    """The v0.3 matrix of the LightGBM encoder on task data, written independently.

    Schema categoricals by `category_codes`, hc columns by their category
    codes, every other (numeric) column as float64.
    """
    columns = []
    for name in X.columns:  # a loop over columns
        if name in CATEGORIES:
            columns.append(category_codes(name, X[name]).astype(np.float64))
        elif name in HIGH_CARDINALITY_FEATURES:
            columns.append(codes_or_minus_one(X[name]).astype(np.float64))
        else:
            columns.append(X[name].to_numpy(dtype=np.float64))
    return np.column_stack(columns)


def observed_encoding(X: pd.DataFrame) -> np.ndarray:  # noqa: N803
    """The matrix spec §13.9 prescribes for LightGBM, written independently.

    The six numeric features with NaN where missing or outside their range
    (rule 1); schema categoricals by their position in the category list,
    NaN where missing; hc columns by their codes, NaN where missing; every
    other column as it is.
    """
    columns = []
    for name in X.columns:  # a loop over columns
        if name in CATEGORIES:
            positions = pd.Index(list(CATEGORIES[name])).get_indexer(X[name].astype(object))
            columns.append(np.where(positions < 0, np.nan, positions))
        elif name in HIGH_CARDINALITY_FEATURES:
            codes = codes_or_minus_one(X[name])
            columns.append(np.where(codes < 0, np.nan, codes))
        else:
            values = X[name].to_numpy(dtype=np.float64)
            if name in FEATURE_RANGE:
                values = np.where(invalid(name, values), np.nan, values)
            columns.append(values)
    return np.column_stack(columns)


class Spy:
    """Records the arguments of ``lightgbm.Dataset`` and of the booster's ``predict``."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.train: dict[str, Any] = {}
        self.predicted: list[np.ndarray] = []
        original = lightgbm.Dataset

        def dataset(data: Any, **kwargs: Any) -> Any:
            self.train = {"data": np.array(data, dtype=np.float64), **kwargs}
            return original(data, **kwargs)

        monkeypatch.setattr(lightgbm, "Dataset", dataset)
        self.monkeypatch = monkeypatch

    def watch(self, model: Any) -> None:
        """Record the matrices the fitted booster of `model` is asked to predict."""
        booster = model.booster
        original = booster.predict

        def predict(data: Any, **kwargs: Any) -> Any:
            self.predicted.append(np.array(data, dtype=np.float64))
            return original(data, **kwargs)

        self.monkeypatch.setattr(booster, "predict", predict)


@needs_lightgbm
def test_codes_or_nan_gives_float_codes_and_nan_for_a_missing_value() -> None:
    from insbench.baselines.lgbm import _codes_or_nan

    labels = pd.Series(pd.Categorical(["R20", None, "R01"], categories=CATEGORIES["region"]))
    np.testing.assert_array_equal(_codes_or_nan("region", labels), [19.0, np.nan, 0.0])
    assert _codes_or_nan("region", labels).dtype == np.float64
    np.testing.assert_array_equal(_codes_or_nan("area", ["F", None, "A"]), [5.0, np.nan, 0.0])
    # Without a missing value: the numbers of category_codes (v0.3).
    clean = ["hybrid", "petrol", "diesel"]
    np.testing.assert_array_equal(_codes_or_nan("fuel", clean), category_codes("fuel", clean))
    # A label outside the list raises, with or without missing values (rule 6).
    for values in (["diesel", "gas"], ["gas", None]):
        with pytest.raises(ValueError, match="'fuel' has a value outside its category list"):
            _codes_or_nan("fuel", values)


@needs_lightgbm
def test_lightgbm_sees_nan_for_missing_and_invalid_values(
    parts: Parts, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = Spy(monkeypatch)
    model = no_warnings(lambda: LightGBMPoisson(num_boost_round=ROUNDS).fit(parts.bad_train))
    X = parts.bad_train.X  # noqa: N806
    expected = observed_encoding(X)
    np.testing.assert_array_equal(spy.train["data"], expected)  # NaN at the same places
    names = list(model.feature_names)
    assert names == list(X.columns)
    # The rules of spec §13.9 act on the defective cells only.
    clean = v03_encoding(parts.train.X)
    defect = np.isnan(expected)
    np.testing.assert_array_equal(spy.train["data"][~defect], clean[~defect])
    for name, rows in (
        ("driver_age", every(len(X), 37, 1)),  # the sentinel 99 (rule 1)
        ("vehicle_power", every(len(X), 53, 9) | every(len(X), 20, 3)),  # +inf, and missing
        ("vehicle_brand", every(len(X), 20, 3)),  # a native categorical
        ("area", every(len(X), 25, 4)),  # an ordered categorical by its rank
        ("vehicle_model", every(len(X), 20, 3) | every(len(X), 29, 11)),  # an hc code
        ("aux_02", every(len(X), 23, 7)),  # an extra numeric column
    ):
        assert np.array_equal(np.isnan(spy.train["data"][:, names.index(name)]), rows), name
    # The same encoding at predict.
    spy.watch(model)
    prediction = no_warnings(lambda: model.predict(parts.bad_test))
    np.testing.assert_array_equal(spy.predicted[-1], observed_encoding(parts.bad_test.X))
    assert np.isfinite(prediction).all()
    assert (prediction > 0.0).all()


@needs_lightgbm
def test_lightgbm_poisson_starts_from_the_capped_exposure(
    parts: Parts, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = Spy(monkeypatch)
    model = LightGBMPoisson(num_boost_round=ROUNDS).fit(parts.bad_train)
    capped = np.minimum(parts.bad_train.exposure, 1.0)
    counts = parts.bad_train.claim_count.astype(np.float64)
    log_rate = math.log(float(counts.sum() / capped.sum()))
    np.testing.assert_array_equal(spy.train["init_score"], np.log(capped) + log_rate)
    np.testing.assert_array_equal(spy.train["label"], counts)
    assert spy.train["weight"] is None
    assert model._log_base_rate == log_rate


@needs_lightgbm
def test_lightgbm_tweedie_reads_the_capped_exposure_everywhere(
    parts: Parts, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = Spy(monkeypatch)
    data = parts.bad_train
    model = LightGBMTweedie(num_boost_round=ROUNDS).fit(data)
    capped = np.minimum(data.exposure, 1.0)
    totals = claim_totals(data, "M")
    claims, years, total = float(data.claim_count.sum()), float(capped.sum()), float(totals.sum())
    unit = total * years / claims**2
    np.testing.assert_array_equal(spy.train["weight"], capped)
    np.testing.assert_array_equal(spy.train["label"], totals / (capped * unit))
    np.testing.assert_array_equal(
        spy.train["init_score"], np.full(len(data), 2.0 * math.log(claims / years))
    )
    assert model._log_base_rate == math.log(total / years)


@pytest.mark.parametrize("factory", LIGHTGBM)
def test_lightgbm_reads_a_recorded_exposure_above_one_as_one(factory: Any, parts: Parts) -> None:
    # The cap is the only use of the exposure: the fit on the recorded exposure is the fit on
    # the capped exposure, bit for bit (deterministic, single-threaded LightGBM).
    data = parts.bad_train
    capped = replaced(data, exposure=np.minimum(data.exposure, 1.0))
    recorded = factory(num_boost_round=ROUNDS).fit(data).predict(parts.bad_test)
    np.testing.assert_array_equal(
        recorded, factory(num_boost_round=ROUNDS).fit(capped).predict(parts.bad_test)
    )


@pytest.mark.parametrize("factory", LIGHTGBM)
def test_lightgbm_fits_and_predicts_on_defective_data(factory: Any, parts: Parts) -> None:
    model = no_warnings(lambda: factory(num_boost_round=ROUNDS).fit(parts.bad_train))
    for data in (parts.bad_train, parts.bad_test, parts.test):
        prediction = no_warnings(functools.partial(model.predict, data))
        assert prediction.shape == (len(data),)
        assert np.isfinite(prediction).all()
        assert (prediction > 0.0).all()
    again = factory(num_boost_round=ROUNDS).fit(parts.bad_train).predict(parts.bad_test)
    np.testing.assert_array_equal(again, model.predict(parts.bad_test))


@pytest.mark.parametrize("factory", LIGHTGBM)
def test_lightgbm_unknown_labels_still_raise(factory: Any, parts: Parts) -> None:
    # Rule 6: a label outside its category list raises at fit and at predict, with and
    # without missing values in the column.
    model = factory(num_boost_round=ROUNDS).fit(parts.bad_train)
    for base in (parts.train, parts.bad_train):
        fuel = base.X["fuel"].cat.add_categories(["gas"])
        fuel.iloc[[5, 8]] = "gas"
        other = replaced(base, base.X.assign(fuel=fuel))
        with pytest.raises(ValueError, match="'fuel' has a value outside its category list"):
            factory(num_boost_round=ROUNDS).fit(other)
        with pytest.raises(ValueError, match="'fuel' has a value outside its category list"):
            model.predict(other)


@needs_lightgbm
def test_lightgbm_inputs_on_data_without_defects_are_those_of_v03(
    parts: Parts, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The matrix, the label, the weight and the initial score are the v0.3 ones, written
    # with the v0.3 formulas (spec §8.6, §10.8): the booster, deterministic, is unchanged.
    train = parts.train
    spy = Spy(monkeypatch)
    poisson = LightGBMPoisson(num_boost_round=ROUNDS).fit(train)
    exposure = np.asarray(train.exposure, dtype=np.float64)
    counts = train.claim_count.astype(np.float64)
    log_base_rate = math.log(float(counts.sum() / exposure.sum()))
    np.testing.assert_array_equal(spy.train["data"], v03_encoding(train.X))
    np.testing.assert_array_equal(spy.train["init_score"], np.log(exposure) + log_base_rate)
    spy.watch(poisson)
    poisson.predict(parts.test)
    np.testing.assert_array_equal(spy.predicted[-1], v03_encoding(parts.test.X))

    LightGBMTweedie(num_boost_round=ROUNDS).fit(train)
    totals = claim_totals(train, "M")
    total, years = float(totals.sum()), float(exposure.sum())
    claims = float(np.sum(train.claim_count, dtype=np.float64))
    unit = total * years / claims**2
    np.testing.assert_array_equal(spy.train["data"], v03_encoding(train.X))
    np.testing.assert_array_equal(spy.train["label"], totals / (exposure * unit))
    np.testing.assert_array_equal(spy.train["weight"], exposure)
    np.testing.assert_array_equal(
        spy.train["init_score"], np.full(len(train), 2.0 * math.log(claims / years))
    )


@needs_lightgbm
def test_lightgbm_reads_an_infinite_extra_numeric_value_as_it_is(
    parts: Parts, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An extra numeric column has no range (rule 1): LightGBM reads it as it is, +-inf
    # included, as v0.3 did; only the regressions raise on it.
    X = parts.train.X.copy()  # noqa: N806
    values = X["aux_01"].to_numpy(dtype=np.float64).copy()
    values[1], values[2] = np.inf, -np.inf
    X["aux_01"] = values
    spy = Spy(monkeypatch)
    data = replaced(parts.train, X)
    model = no_warnings(lambda: LightGBMPoisson(num_boost_round=ROUNDS).fit(data))
    column = spy.train["data"][:, list(model.feature_names).index("aux_01")]
    np.testing.assert_array_equal(column, values)
    np.testing.assert_array_equal(spy.train["data"], v03_encoding(X))


# Predictions of the v0.3 code (a `git archive` of commit cf76bb0, before any v0.4 change to
# the baselines) on the test part of `parts`: math.fsum over all test policies, then the
# first two. They pin "the v0.3 fit" against a real v0.3 result, not one rebuilt from the
# helpers v0.4 changed (on the machine that wrote them the current code gives them bit for
# bit). Tolerance rtol 1e-9: the fits converge to about 1e-12 relative and another BLAS or
# platform moves them by about 1e-13, while a change of a rule on clean data (exposure cap,
# imputation, indicators, codes) moves a prediction by far more.
V03_PREDICTIONS: dict[str, tuple[float, float, float]] = {
    "LightGBMPoisson": (399.23594146719927, 0.08707551053776734, 0.1054014367911966),
    "LightGBMTweedie": (646914.8753626564, 124.85658651849603, 251.11045443188704),
    "PoissonGLMM": (402.2980251524152, 0.0695681004870357, 0.10558377558215816),
}
"""v0.3 predictions (``num_boost_round=ROUNDS`` for LightGBM, defaults for the GLMM)."""


@pytest.mark.parametrize(
    ("key", "factory"),
    [
        pytest.param("LightGBMPoisson", LightGBMPoisson, marks=needs_lightgbm),
        pytest.param("LightGBMTweedie", LightGBMTweedie, marks=needs_lightgbm),
        ("PoissonGLMM", PoissonGLMM),
    ],
)
def test_predictions_on_clean_data_are_those_of_v03(key: str, factory: Any, parts: Parts) -> None:
    model = factory() if key == "PoissonGLMM" else factory(num_boost_round=ROUNDS)
    prediction = model.fit(parts.train).predict(parts.test)
    actual = (math.fsum(prediction), float(prediction[0]), float(prediction[1]))
    np.testing.assert_allclose(actual, V03_PREDICTIONS[key], rtol=1e-9, atol=0.0)


# --- PoissonGLMM ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def glmm_fits(parts: Parts) -> dict[bool, PoissonGLMM]:
    """PoissonGLMM with and without the spatial prior, on the defective training part."""
    return {
        spatial: no_warnings(functools.partial(PoissonGLMM(spatial=spatial).fit, parts.bad_train))
        for spatial in (True, False)
    }


def test_random_effect_block_adds_a_reference_level_for_missing_values() -> None:
    column = high_cardinality_column("postcode", 200)
    plain = OneHotBlock("postcode", column.labels, penalised=True)
    block, codes = glmm._random_effect_block(column, np.array([0, -1, 199, -1]))
    assert block.columns == plain.columns  # the same columns, penalty and effects
    assert block.width == plain.width == 200
    assert block.references == (200,)
    assert block.penalised
    assert codes.tolist() == [0, 200, 199, 200]
    same, unchanged = glmm._random_effect_block(column, np.array([3, 1]))
    assert same == plain
    assert unchanged.tolist() == [3, 1]


@pytest.mark.parametrize("spatial", [True, False], ids=["spatial", "iid"])
def test_glmm_on_data_without_defects_is_the_v03_fit(spatial: bool, parts: Parts) -> None:
    # The v0.3 fit, assembled here from its building blocks: the linear design, one
    # penalised block per hc column with every level, the engine and the penalty loop.
    train = parts.train
    X, name = train.X, "PoissonGLMM"  # noqa: N806
    model = PoissonGLMM(spatial=spatial).fit(train)
    design = _LinearDesign(extra_numeric_columns(X), model=name)
    columns = learn_columns(X, name)
    effects = tuple(
        glmm._RandomEffect(
            column, glmm._grid(column.n_levels) if spatial and column.name == "postcode" else None
        )
        for column in columns
    )
    problem = prepare_problem(
        design.matrix(X),
        [column.codes(X, name) for column in columns],
        train.claim_count.astype(np.float64),
        np.asarray(train.exposure, dtype=np.float64),
        dense_names=design.columns,
        blocks=[OneHotBlock(column.name, column.labels, penalised=True) for column in columns],
        model=name,
    )
    estimate = glmm._estimate(problem, effects, name, stacklevel=2)
    width = len(design.columns)
    assert model.columns == design.columns  # no indicator
    np.testing.assert_array_equal(model.params.to_numpy(), estimate.fit.params[:width])
    for index, values in enumerate(model.random_effects.values()):
        np.testing.assert_array_equal(
            values.to_numpy(), estimate.fit.params[problem.block_columns(index)]
        )
    assert (model.n_outer, model.n_iter, model.converged) == (
        estimate.n_outer,
        estimate.n_iter,
        estimate.converged,
    )
    eta = design.linear_predictor(parts.test.X, estimate.fit.params[:width])
    for index, column in enumerate(columns):
        eta += estimate.fit.params[problem.block_columns(index)][column.codes(parts.test.X, name)]
    np.testing.assert_array_equal(model.predict(parts.test), rate_from_log(eta))
    # The rules learned imputation values for the columns they impute, and nothing else.
    assert model._missing_columns == {}
    assert list(model._imputed) == [
        column for column in X.columns if column not in (*HIGH_CARDINALITY_FEATURES, "area")
    ]


def test_glmm_learns_the_rules_of_poisson_glm(
    glmm_fits: dict[bool, PoissonGLMM], parts: Parts
) -> None:
    data = parts.bad_train
    model = glmm_fits[True]
    assert model._imputed == expected_imputation(data.X, data.exposure)
    rules = learn_rules(data.X, data.claim_count, data.exposure, model="PoissonGLMM")
    assert model._imputed == dict(rules.imputed)
    expected = {
        "missing[bonus_malus]": ("bonus_malus",),
        "missing[vehicle_age]": ("vehicle_age", "vehicle_power", "vehicle_brand", "fuel"),
        "missing[density]": ("density", "postcode"),  # area is not read by the regressions
        "missing[vehicle_model]": ("vehicle_model",),  # also missing alone: its own indicator
        "missing[aux_01]": ("aux_01", "aux_02"),
    }
    assert model._missing_columns == expected == rules.missing_columns
    base = _LinearDesign(extra_numeric_columns(data.X)).columns
    assert model.columns == (*base, *expected)  # the indicators close the fixed part
    assert list(model.params.index) == list(model.columns)
    assert glmm_fits[False]._missing_columns == expected


@pytest.mark.parametrize("spatial", [True, False], ids=["spatial", "iid"])
def test_glmm_fit_gives_missing_hc_rows_no_random_effect(
    spatial: bool, glmm_fits: dict[bool, PoissonGLMM], parts: Parts
) -> None:
    # The fit solves the penalised score equations with mu = min(e, 1) * rate, the rate
    # of predict: for the fixed part F'(N - mu) = 0 (imputed features and indicators), for a
    # block Z'(N - mu) = S b, where Z has no entry on a row whose level is missing (b = 0,
    # rule 3). At convergence the last Newton step changed eta by less than 1e-10, so the
    # scores are rounding errors of sums of 16,000 terms (measured below 1e-13 relative to
    # the scale sum |F| (N + mu)); the tolerance, 1e-6 of that scale, is far above them and
    # far below the scores of a fit that read the rows differently (the controls below).
    model, data = glmm_fits[spatial], parts.bad_train
    counts = data.claim_count.astype(np.float64)
    capped = np.minimum(data.exposure, 1.0)
    mu = capped * model.predict(data)
    residual, scale = counts - mu, counts + mu
    fixed = model._fitted().design.matrix(data.X)
    assert np.isfinite(fixed).all()

    def fixed_part_solved(fitted: np.ndarray) -> bool:
        score = fixed.T @ (counts - fitted)
        return bool((np.abs(score) <= 1e-6 * (1.0 + np.abs(fixed).T @ scale)).all())

    assert fixed_part_solved(mu)
    # Controls: the uncapped exposure (rule 5) moves the intercept's score by 5.4 claims
    # (4e-3 of its scale), and giving the rows without a vehicle model the largest effect
    # (about 1) by about 120 claims.
    assert not fixed_part_solved(data.exposure * model.predict(data))
    largest = model.random_effects["vehicle_model"].abs().max()
    absent = data.X["vehicle_model"].isna().to_numpy()
    assert not fixed_part_solved(mu * np.where(absent, np.exp(largest), 1.0))
    penalties = list(model._fitted().penalties)
    for name, effects in model.random_effects.items():
        codes = codes_or_minus_one(data.X[name])
        observed = codes >= 0
        assert (~observed).sum() > 500  # many rows without a level
        n_levels = effects.size
        level_score = np.bincount(codes[observed], weights=residual[observed], minlength=n_levels)
        level_scale = np.bincount(codes[observed], weights=scale[observed], minlength=n_levels)
        b = effects.to_numpy()
        if name == "postcode" and spatial:
            smooth, nugget = penalties.pop(0), penalties.pop(0)
            penalty = smooth * (glmm._grid(n_levels).laplacian @ b) + nugget * b
        else:
            penalty = penalties.pop(0) * b
        assert (np.abs(level_score - penalty) <= 1e-6 * (1.0 + level_scale)).all(), name


@pytest.mark.parametrize("spatial", [True, False], ids=["spatial", "iid"])
def test_glmm_predicts_the_parents_effect_for_a_missing_hc_value(
    spatial: bool, glmm_fits: dict[bool, PoissonGLMM], parts: Parts
) -> None:
    model, data = glmm_fits[spatial], parts.bad_test
    X = data.X  # noqa: N806
    prediction = no_warnings(lambda: model.predict(data))
    assert np.isfinite(prediction).all()
    assert (prediction > 0.0).all()
    # The log rate, written here: the fixed part on the features imputed with the training
    # values plus the indicators of the kept groups, then the effect of each present level.
    params = model.params
    imputed = filled(X, model._imputed)
    eta = linear_design(imputed)[0] @ params[list(DESIGN_COLUMNS)].to_numpy()
    for name in extra_numeric_columns(X):
        eta += params[name] * imputed[name].to_numpy(dtype=np.float64)
    for indicator, columns in model._missing_columns.items():
        eta += params[indicator] * X[columns[0]].isna().to_numpy(dtype=np.float64)
    for name, effects in model.random_effects.items():
        codes = codes_or_minus_one(X[name])
        eta += np.where(codes >= 0, effects.to_numpy()[codes], 0.0)  # b = 0 where missing
    # Two summation orders of about 50 terms of size below 10 and one exp and log: within
    # 1e-12, far below any effect a missing level could wrongly take (|b| from 4e-5 to 1).
    assert np.max(np.abs(np.log(prediction) - eta)) < 1e-12
    # A level removed at predict: only that row changes, by exactly its effect, less the
    # coefficient of the indicator named after the column (missing[vehicle_model]; that of
    # postcode is missing[density], which reads density).
    row = int(np.flatnonzero(X["vehicle_model"].notna() & X["postcode"].notna())[0])
    for name, effects in model.random_effects.items():
        missing = X.copy()
        missing.loc[row, name] = np.nan
        changed = model.predict(replaced(data, missing))
        np.testing.assert_array_equal(np.delete(changed, row), np.delete(prediction, row))
        own = [key for key, columns in model._missing_columns.items() if columns[0] == name]
        assert own == (["missing[vehicle_model]"] if name == "vehicle_model" else [])
        expected = effects[X.loc[row, name]] - sum(float(params[key]) for key in own)
        assert abs(np.log(prediction[row] / changed[row]) - expected) < 1e-12


def test_glmm_reads_a_recorded_exposure_above_one_as_one(
    glmm_fits: dict[bool, PoissonGLMM], parts: Parts
) -> None:
    # The cap is the only use of the exposure (offset, mode weights): the fit on the
    # recorded exposure is the fit on the capped exposure, bit for bit.
    data = parts.bad_train
    capped = PoissonGLMM().fit(replaced(data, exposure=np.minimum(data.exposure, 1.0)))
    model = glmm_fits[True]
    np.testing.assert_array_equal(model.params.to_numpy(), capped.params.to_numpy())
    for name, effects in model.random_effects.items():
        np.testing.assert_array_equal(effects.to_numpy(), capped.random_effects[name].to_numpy())
    np.testing.assert_array_equal(model.predict(parts.bad_test), capped.predict(parts.bad_test))


def test_glmm_unknown_labels_still_raise(glmm_fits: dict[bool, PoissonGLMM], parts: Parts) -> None:
    # Rule 6, with and without missing values in the column.
    for base in (parts.train, parts.bad_train):
        fuel = base.X["fuel"].cat.add_categories(["gas"])
        fuel.iloc[[5, 8]] = "gas"
        other = replaced(base, base.X.assign(fuel=fuel))
        with pytest.raises(ValueError, match="'fuel' has a value outside its category list"):
            PoissonGLMM().fit(other)
        with pytest.raises(ValueError, match="'fuel' has a value outside its category list"):
            glmm_fits[True].predict(other)
    # The hc category list is still checked, whatever the missing values.
    fewer = parts.bad_test.X.assign(
        postcode=parts.bad_test.X["postcode"].cat.remove_categories(["P00200"])
    )
    with pytest.raises(ValueError, match="fitted with 200 categories of 'postcode'"):
        glmm_fits[True].predict(replaced(parts.bad_test, fewer))


def test_glmm_refuses_a_column_without_a_valid_training_value(parts: Parts) -> None:
    X = parts.bad_train.X.assign(vehicle_age=99)  # noqa: N806
    expected = r"PoissonGLMM\.fit cannot impute the column 'vehicle_age'"
    with pytest.raises(ValueError, match=expected):
        PoissonGLMM().fit(replaced(parts.bad_train, X))


@needs_statsmodels
def test_glmm_without_hc_columns_is_poisson_glm_also_under_defects(parts: Parts) -> None:
    # Spec §12.10: without hc columns the GLMM fits the fixed part alone and agrees with
    # PoissonGLM within 1e-8 (two solvers of the same problem, both converged); the defect
    # rules are the same, so the designs, indicators included, are identical.
    data = parts.bad_train
    X = data.X.drop(columns=list(HIGH_CARDINALITY_FEATURES))  # noqa: N806
    plain = replaced(data, X)
    model = no_warnings(lambda: PoissonGLMM().fit(plain))
    glm = no_warnings(lambda: PoissonGLM().fit(plain))
    assert model.columns == glm.columns
    assert model._imputed == glm._imputed
    assert model._missing_columns == glm._missing_columns
    assert "missing[density]" in model.columns
    assert close(model.params.to_numpy(), glm.params.to_numpy(), 1e-8)
    test = replaced(parts.bad_test, parts.bad_test.X.drop(columns=list(HIGH_CARDINALITY_FEATURES)))
    assert close(np.log(model.predict(test)), np.log(glm.predict(test)), 1e-8)
