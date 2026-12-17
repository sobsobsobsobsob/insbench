"""Tests of the defect rules of the baselines (spec §13.9; D-127, D-141).

The data are the features, exposures and claims of small tasks of levels 2
and 3 (tuning seeds, D-023), into which the tests write the defects by hand:
NaN in numeric and categorical columns, values outside the logical ranges,
recorded exposures above 1 and missing vehicle models or postcodes. Every
expected value is computed here independently (sorting, ``math.fsum`` per
level) or by the v0.3 building blocks the rules wrap (`fit_poisson`,
`fit_gamma`, `fit_flat_poisson`, the v0.3 designs), so equalities are exact:
the rules either change nothing or change the inputs of the same
deterministic computation. The suite turns warnings into errors, so every fit
here also checks rule 7 (the rules never warn).
"""

import functools
import math
import pickle
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pytest

from insbench import config, make_task
from insbench.baselines import (
    GammaGLM,
    Null,
    PoissonGAM,
    PoissonGLM,
    coefficient_recovery,
)
from insbench.baselines import recovery as recovery_module
from insbench.baselines._base import (
    capped_exposure,
    claim_totals,
    extra_numeric_columns,
    rate_from_log,
    training_arrays,
)
from insbench.baselines._defects import (
    category_codes_or_missing,
    indicator_name,
    invalid_mask,
    learn_rules,
    lower_median,
    observed_numeric,
    used_columns,
    weighted_mode,
)
from insbench.baselines._highcard import (
    fit_flat_poisson,
    high_cardinality_column,
    parent_references,
)
from insbench.baselines._regression import DefectDesign, fit_poisson
from insbench.baselines.gam import _AdditiveDesign, spline_knots
from insbench.baselines.gamma import fit_gamma
from insbench.baselines.glm import _LinearDesign
from insbench.portfolio import (
    CATEGORICAL_FEATURES,
    CATEGORIES,
    FEATURE_RANGE,
    NUMERIC_FEATURES,
    category_codes,
    transform,
)
from insbench.task import Dataset, Task

try:
    import statsmodels  # noqa: F401

    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False
try:
    import patsy  # noqa: F401

    HAS_PATSY = True
except ImportError:
    HAS_PATSY = False

needs_glm = pytest.mark.skipif(not HAS_STATSMODELS, reason="needs statsmodels")
needs_gam = pytest.mark.skipif(not (HAS_STATSMODELS and HAS_PATSY), reason="needs patsy")

REGRESSIONS = [
    pytest.param(PoissonGLM, marks=needs_glm, id="PoissonGLM"),
    pytest.param(PoissonGAM, marks=needs_gam, id="PoissonGAM"),
    pytest.param(GammaGLM, marks=needs_glm, id="GammaGLM"),
]
POISSON = REGRESSIONS[:2]

SEED = 5
"""dgp_seed and seed of the tasks (a tuning seed, D-023)."""

N_POLICIES = 20_000
"""Policies per task: 16,000 training policies with about 860 claims; no fit here warns."""

VEHICLE_BLOCK = ("vehicle_age", "vehicle_power", "vehicle_brand", "fuel")
"""The present columns of the ``vehicle`` block of spec §13.6 without hc columns."""


# --- data -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Parts:
    task: Task
    train: Dataset
    test: Dataset


@pytest.fixture(scope="module")
def level2() -> Parts:
    """A level-2 task: ten features and ten noise features ``aux_*``."""
    task = make_task(2, n_policies=N_POLICIES, dgp_seed=SEED, seed=SEED)
    train, test = task.split()
    return Parts(task, train, test)


@pytest.fixture(scope="module")
def level3() -> Parts:
    """A level-3 task with 24 vehicle models and no postcodes (no fit warns)."""
    overrides = {"n_vehicle_models": 24, "n_postcodes": 0, "postcode_weight": 0.0}
    task = make_task(3, n_policies=N_POLICIES, dgp_seed=SEED, seed=SEED, overrides=overrides)
    train, test = task.split()
    return Parts(task, train, test)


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


def every(n: int, step: int, offset: int) -> np.ndarray:
    """The rows ``offset, offset + step, ...`` of `n` rows, as a mask."""
    return np.arange(n) % step == offset


def recorded_exposure(exposure: np.ndarray) -> np.ndarray:
    """Overlap artefacts of spec §13.5 on every tenth row: 1 to 83 more days."""
    n = exposure.size
    days = np.rint(exposure * 365.0).astype(np.int64)
    overlap = 1 + np.arange(n) % 83
    days = np.where(every(n, 10, 0), days + overlap, days)
    return np.asarray(days / 365.0, dtype=np.float64)


def defective_features(data: Dataset) -> pd.DataFrame:
    """Missing blocks, a dropped column, merged aux columns and invalid values.

    * ``vehicle``: rows ``i % 20 == 3`` (about 40 of them with claims);
    * ``history`` (``bonus_malus``): rows ``i % 31 == 5`` (claims among them);
    * ``licence_years``: rows ``i % 17 == 2`` without claims only, so its
      indicator has no claim and is left out;
    * ``aux_01`` and ``aux_02`` together: rows ``i % 23 == 7``;
    * invalid values: ``driver_age`` 99 on rows ``i % 37 == 1``, ``vehicle_age``
      99 on rows ``i % 41 == 4`` and ``density`` 0.5 on rows ``i % 43 == 6``.

    As in the observation layer (spec §13.3), the errors come first and a
    missing cell is NaN whatever its error, so a block stays missing together.
    """
    n = len(data)
    claimed = data.claim_count > 0
    X = data.X.copy()  # noqa: N806
    X["driver_age"] = np.where(every(n, 37, 1), 99, X["driver_age"].to_numpy())
    X["vehicle_age"] = np.where(every(n, 41, 4), 99, X["vehicle_age"].to_numpy())
    X["density"] = np.where(every(n, 43, 6), 0.5, X["density"].to_numpy())
    X = with_nan(X, every(n, 20, 3), *VEHICLE_BLOCK)  # noqa: N806
    X = with_nan(X, every(n, 31, 5), "bonus_malus")  # noqa: N806
    X = with_nan(X, every(n, 17, 2) & ~claimed, "licence_years")  # noqa: N806
    return with_nan(X, every(n, 23, 7), "aux_01", "aux_02")


def expected_imputation(
    X: pd.DataFrame,  # noqa: N803
    exposure: np.ndarray,
    rows: np.ndarray | None = None,
) -> dict[str, float | str]:
    """The imputation values of rule 2, computed by sorting and ``math.fsum`` per level."""
    fit = np.ones(len(X), dtype=bool) if rows is None else rows
    weights = np.minimum(exposure, 1.0)[fit]
    out: dict[str, float | str] = {}
    for name in [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES, *extra_numeric_columns(X)]:
        series = X[name][fit]
        if name in CATEGORICAL_FEATURES:
            labels = series.astype(object).to_numpy()
            totals = [math.fsum(weights[labels == level].tolist()) for level in CATEGORIES[name]]
            out[name] = CATEGORIES[name][totals.index(max(totals))]  # the first maximum
        else:
            values = series.to_numpy(dtype=np.float64)
            valid = ~np.isnan(values)
            if name in FEATURE_RANGE:
                low, high = FEATURE_RANGE[name]
                valid &= (values >= low) & (values <= high)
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
                low, high = FEATURE_RANGE[name]
                bad |= (numbers < low) | (numbers > high)
            out[name] = np.where(bad, value, numbers)
    return out


def indicator_columns(X: pd.DataFrame, columns: list[str]) -> np.ndarray:  # noqa: N803
    """The 0/1 NaN masks of `columns`, one per column."""
    return np.column_stack([X[name].isna().to_numpy(dtype=np.float64) for name in columns])


def no_warnings(action: Callable[[], Any]) -> Any:
    """Run `action` and fail if it issues any warning (rule 7)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = action()
    assert [str(record.message) for record in caught] == []
    return result


# --- the single rules -------------------------------------------------------------------


def test_invalid_values_are_those_outside_the_logical_range() -> None:
    for name, (low, high) in FEATURE_RANGE.items():
        values = np.array([low, high, low - 0.5, high + 0.5, np.inf, -np.inf, np.nan])
        assert invalid_mask(name, values).tolist() == [False, False, True, True, True, True, False]
    assert not invalid_mask("aux_01", [np.inf, -1e300]).any()  # no range, no invalid value


def test_clean_data_are_never_invalid_also_under_covariate_drift(level2: Parts) -> None:
    drifted = make_task(
        2, n_policies=N_POLICIES, dgp_seed=SEED, seed=SEED, overrides={"covariate_drift": 1.0}
    )
    for X in (level2.task.data.X, drifted.data.X):  # noqa: N806
        for name in NUMERIC_FEATURES:
            assert not invalid_mask(name, X[name]).any(), name


def test_observed_numeric_turns_invalid_values_into_nan() -> None:
    X = pd.DataFrame(  # noqa: N806
        {"driver_age": [25, 99, 40], "density": [0.5, 80.0, np.nan], "aux_01": [0.5, np.nan, 2.0]}
    )
    np.testing.assert_array_equal(observed_numeric(X, "driver_age", "M"), [25.0, np.nan, 40.0])
    np.testing.assert_array_equal(observed_numeric(X, "density", "M"), [np.nan, 80.0, np.nan])
    np.testing.assert_array_equal(observed_numeric(X, "aux_01", "M"), [0.5, np.nan, 2.0])
    with pytest.raises(ValueError, match="column 'aux_01' of X has 1 infinite values"):
        observed_numeric(X.assign(aux_01=[0.5, np.inf, 2.0]), "aux_01", "M")


def test_lower_median_is_the_ceil_half_smallest_value() -> None:
    assert lower_median([7.0]) == 7.0
    assert lower_median([3.0, 1.0]) == 1.0  # the smaller of two: a value the column takes
    assert lower_median([4.0, 1.0, 3.0, 2.0]) == 2.0
    assert lower_median([5.0, 1.0, 3.0, 9.0, 7.0]) == 5.0
    with pytest.raises(ValueError, match="at least one value"):
        lower_median([])


def test_weighted_mode_sums_exactly_and_takes_the_smallest_code_on_a_tie() -> None:
    # Levels 0 and 3 tie at 0.75, exactly representable; level 1 has the most rows.
    codes = np.array([3, 1, 0, 1, 3, 1])
    weights = np.array([0.25, 0.125, 0.75, 0.125, 0.5, 0.125])
    assert weighted_mode(codes, weights, 4) == 0
    assert weighted_mode(codes[::-1], weights[::-1], 4) == 0  # whatever the order
    # 0.1 + 0.2 exceeds 0.3 in exact arithmetic (fsum), so there is no tie here.
    assert weighted_mode(np.array([1, 1, 0]), np.array([0.1, 0.2, 0.3]), 2) == 1
    with pytest.raises(ValueError, match="at least one row"):
        weighted_mode(np.array([], dtype=np.int64), np.array([]), 2)


def test_the_mode_is_weighted_by_the_capped_exposure() -> None:
    # R02: 3 rows of 0.4 (1.2); R03: one row of 1.3, capped at 1; R04: most rows, 0.2.
    region = ["R02", "R02", "R02", "R03", "R04", "R04", "R04", "R04", None]
    exposure = [0.4, 0.4, 0.4, 1.3, 0.05, 0.05, 0.05, 0.05, 1.0]
    X = pd.DataFrame({"region": pd.Categorical(region, categories=CATEGORIES["region"])})  # noqa: N806
    rules = learn_rules(X, np.ones(9), exposure, model="M")
    assert dict(rules.imputed) == {"region": "R02"}


def test_category_codes_or_missing_agrees_with_category_codes() -> None:
    labels = ["diesel", "petrol", "hybrid", "petrol"]
    np.testing.assert_array_equal(
        category_codes_or_missing("fuel", labels), category_codes("fuel", labels)
    )
    labels = pd.Categorical(["diesel", None, "hybrid"], categories=["diesel", "hybrid"])
    with_missing = pd.Series(labels)
    np.testing.assert_array_equal(category_codes_or_missing("fuel", with_missing), [1, -1, 2])
    ordered = pd.Series(pd.Categorical([None, "R20"], categories=CATEGORIES["region"]))
    np.testing.assert_array_equal(category_codes_or_missing("region", ordered), [-1, 19])
    # portfolio.category_codes is not relaxed (rule 6).
    with pytest.raises(ValueError, match="outside its category list"):
        category_codes("fuel", with_missing)
    with pytest.raises(ValueError, match="'fuel' has a value outside its category list: 'gas'"):
        category_codes_or_missing("fuel", ["gas", None])


def test_used_columns_follow_x_and_skip_area() -> None:
    X = pd.DataFrame(  # noqa: N806
        {
            "aux_02": [1.0],
            "area": pd.Categorical(["A"]),
            "fuel": pd.Categorical(["diesel"]),
            "vehicle_model": pd.Categorical(["B01-001"]),
            "driver_age": [30],
            "note": ["x"],
        }
    )
    assert used_columns(X) == ("aux_02", "fuel", "vehicle_model", "driver_age")
    assert used_columns(X, high_cardinality=False) == ("aux_02", "fuel", "driver_age")


def test_indicators_are_merged_on_exact_equality_and_need_a_claim() -> None:
    n = 64
    rows = np.arange(n)
    X = pd.DataFrame(  # noqa: N806
        {
            "licence_years": np.where(rows % 8 == 0, np.nan, 5.0),  # with the claim of row 0
            "bonus_malus": np.where(rows % 8 == 0, np.nan, 100.0),  # the same vector: merged
            "vehicle_age": np.where(rows % 8 == 1, np.nan, 3.0),  # no claim: left out
            "aux_01": np.where(rows % 16 == 0, np.nan, 0.5),  # a subset: its own indicator
        }
    )
    counts = (rows == 0).astype(np.float64)
    rules = learn_rules(X, counts, np.ones(n), model="M")
    assert rules.missing_columns == {
        "missing[licence_years]": ("licence_years", "bonus_malus"),
        "missing[aux_01]": ("aux_01",),
    }
    assert rules.indicator_names == ("missing[licence_years]", "missing[aux_01]")
    assert indicator_name("aux_01") == "missing[aux_01]"
    # At predict an indicator is the NaN mask of the first of its columns.
    np.testing.assert_array_equal(
        rules.indicator_matrix(X), indicator_columns(X, ["licence_years", "aux_01"])
    )


def test_a_column_without_a_valid_training_value_raises() -> None:
    X = pd.DataFrame({"vehicle_age": [99.0, np.nan], "fuel": pd.Categorical([None, None])})  # noqa: N806
    with pytest.raises(ValueError, match="cannot impute the column 'vehicle_age' of X"):
        learn_rules(X, [1.0, 0.0], [1.0, 1.0], model="M")
    with pytest.raises(ValueError, match="cannot impute the column 'fuel' of X: none of the 2"):
        learn_rules(X[["fuel"]], [1.0, 0.0], [1.0, 1.0], model="M")


def test_training_arrays_and_null_read_the_capped_exposure(level2: Parts) -> None:
    train = level2.train
    exposure = recorded_exposure(train.exposure)
    assert (exposure > 1.0).sum() > 100  # full-year policies with an overlap
    data = replaced(train, exposure=exposure)
    counts, capped = training_arrays(data, "Null")
    np.testing.assert_array_equal(capped, np.minimum(exposure, 1.0))
    np.testing.assert_array_equal(capped_exposure(train.exposure), train.exposure)
    years = float(np.minimum(exposure, 1.0).sum())
    amount = float(claim_totals(train, "Null").sum())
    assert Null().fit(data).constant == counts.sum() / years
    assert Null(target="pure_premium").fit(data).constant == amount / years
    assert Null(target="severity").fit(data).constant == amount / int(train.claim_count.sum())
    clean = Null(target="pure_premium").fit(train).constant
    assert clean == amount / float(train.exposure.sum())  # the v0.3 constant


# --- data without defects: v0.3, bit for bit -------------------------------------------


def test_the_rules_change_nothing_on_data_without_defects(level2: Parts) -> None:
    train = level2.train
    counts, exposure = training_arrays(train, "M")
    rules = learn_rules(train.X, counts, exposure, model="M")
    features, cells = rules.impute(train.X)
    assert features is train.X  # the same object: no column is touched
    assert cells == {}
    assert rules.indicators == ()
    assert set(rules.imputed) == set(used_columns(train.X)) - {"vehicle_model", "postcode"}
    design = DefectDesign(_LinearDesign(extra_numeric_columns(train.X)), rules)
    base = _LinearDesign(extra_numeric_columns(train.X))
    assert design.columns == base.columns
    np.testing.assert_array_equal(design.matrix(level2.test.X), base.matrix(level2.test.X))


@needs_glm
def test_glm_and_gamma_glm_on_clean_data_are_the_v03_fits(level2: Parts) -> None:
    train, test = level2.train, level2.test
    counts = train.claim_count.astype(np.float64)
    design = _LinearDesign(extra_numeric_columns(train.X))
    fit = fit_poisson(design.matrix(train.X), counts, train.exposure, model="PoissonGLM")
    model = PoissonGLM().fit(train)
    np.testing.assert_array_equal(model.params.to_numpy(), fit.params)
    np.testing.assert_array_equal(model.covariance.to_numpy(), fit.covariance)
    expected = rate_from_log(design.linear_predictor(test.X, fit.params))
    np.testing.assert_array_equal(model.predict(test), expected)

    severity = _LinearDesign(extra_numeric_columns(train.X), model="GammaGLM")
    gamma = fit_gamma(
        severity.matrix(train.X), counts, claim_totals(train, "GammaGLM"), model="GammaGLM"
    )
    gamma_model = GammaGLM().fit(train)
    np.testing.assert_array_equal(gamma_model.params.to_numpy(), gamma.params)
    np.testing.assert_array_equal(
        gamma_model.predict(test), rate_from_log(severity.linear_predictor(test.X, gamma.params))
    )


@needs_gam
def test_gam_on_clean_data_is_the_v03_fit(level2: Parts) -> None:
    train, test = level2.train, level2.test
    design = _AdditiveDesign(train.X, 6)
    fit = fit_poisson(
        design.matrix(train.X), train.claim_count.astype(np.float64), train.exposure, model="M"
    )
    model = PoissonGAM().fit(train)
    np.testing.assert_array_equal(model.params.to_numpy(), fit.params)
    np.testing.assert_array_equal(
        model.predict(test), rate_from_log(design.linear_predictor(test.X, fit.params))
    )


@needs_glm
def test_flat_glm_on_clean_data_is_the_v03_fit(level3: Parts) -> None:
    train, test = level3.train, level3.test
    base = _LinearDesign(extra_numeric_columns(train.X))
    counts = train.claim_count.astype(np.float64)
    design, fit = fit_flat_poisson(base, train.X, counts, train.exposure, model="PoissonGLM")
    model = PoissonGLM().fit(train)
    assert model.columns == design.columns
    np.testing.assert_array_equal(model.params.to_numpy(), fit.params)
    np.testing.assert_array_equal(
        model.predict(test), rate_from_log(design.linear_predictor(test.X, fit.params))
    )


# Predictions of the v0.3 code (a `git archive` of commit cf76bb0, before any v0.4 change to
# the baselines) on the test part of the fixture task: math.fsum over all test policies, then
# the first two. They pin "the v0.3 fit" against a real v0.3 result, not one rebuilt from the
# helpers v0.4 changed (on the machine that wrote them the current code gives them bit for
# bit). Tolerance rtol 1e-9: the fits converge to about 1e-12 relative and another BLAS or
# platform moves them by about 1e-13, while a change of a rule on clean data (exposure cap,
# imputation, indicators, codes) moves a prediction by far more.
V03_PREDICTIONS: dict[str, tuple[float, float, float]] = {
    "Null[frequency]": (386.54863043032753, 0.09663715760758189, 0.09663715760758189),
    "Null[severity]": (7829935.802789942, 1957.4839506974856, 1957.4839506974856),
    "Null[pure_premium]": (756662.7402314598, 189.16568505786495, 189.16568505786495),
    "PoissonGLM": (387.2767216575128, 0.12252851908330678, 0.03041611875289335),
    "PoissonGAM": (391.73959679658725, 0.13637980188326054, 0.022548082947381334),
    "GammaGLM": (7271589.243286747, 1343.696182237427, 2309.831489051458),
    "PoissonGLM[flat]": (402.0589740223279, 0.07562890226960496, 0.030515839384237388),
}
"""v0.3 predictions on the level-2 task (``PoissonGLM[flat]``: the level-3 task)."""


def summary(prediction: np.ndarray) -> tuple[float, float, float]:
    """``math.fsum`` of the predictions, then the first two."""
    return (math.fsum(prediction), float(prediction[0]), float(prediction[1]))


@pytest.mark.parametrize(
    ("key", "factory"),
    [
        ("Null[frequency]", Null),
        ("Null[severity]", functools.partial(Null, target="severity")),
        ("Null[pure_premium]", functools.partial(Null, target="pure_premium")),
        pytest.param("PoissonGLM", PoissonGLM, marks=needs_glm),
        pytest.param("PoissonGAM", PoissonGAM, marks=needs_gam),
        pytest.param("GammaGLM", GammaGLM, marks=needs_glm),
    ],
)
def test_predictions_on_clean_data_are_those_of_v03(key: str, factory: Any, level2: Parts) -> None:
    prediction = factory().fit(level2.train).predict(level2.test)
    np.testing.assert_allclose(summary(prediction), V03_PREDICTIONS[key], rtol=1e-9, atol=0.0)


@needs_glm
def test_flat_glm_predictions_on_clean_data_are_those_of_v03(level3: Parts) -> None:
    prediction = PoissonGLM().fit(level3.train).predict(level3.test)
    expected = V03_PREDICTIONS["PoissonGLM[flat]"]
    np.testing.assert_allclose(summary(prediction), expected, rtol=1e-9, atol=0.0)


# --- missing and invalid values ----------------------------------------------------------


@pytest.mark.parametrize("factory", REGRESSIONS)
def test_imputation_values_are_the_lower_median_and_the_weighted_mode(
    factory: Any, level2: Parts
) -> None:
    train = level2.train
    X = defective_features(train)  # noqa: N806
    model = no_warnings(lambda: factory().fit(replaced(train, X)))
    rows = train.claim_count > 0 if factory is GammaGLM else None
    expected = expected_imputation(X, train.exposure, rows)
    assert model._imputed == expected
    # The invalid values are left out: the sentinel 99 would raise the median of an age.
    assert model._imputed["vehicle_age"] < 30.0
    assert model._imputed["density"] >= 1.0


@pytest.mark.parametrize("factory", REGRESSIONS)
def test_missing_indicators_follow_the_blocks(factory: Any, level2: Parts) -> None:
    train = level2.train
    X = defective_features(train)  # noqa: N806
    model = no_warnings(lambda: factory().fit(replaced(train, X)))
    expected = {
        "missing[bonus_malus]": ("bonus_malus",),
        "missing[vehicle_age]": VEHICLE_BLOCK,  # a block missing together: one indicator
        "missing[aux_01]": ("aux_01", "aux_02"),  # identical masks: merged
    }
    # licence_years is missing only without claims: left out (for GammaGLM, which fits the
    # claiming policies, it has no NaN among them at all). Invalid values give none.
    assert model._missing_columns == expected
    assert model.columns[-3:] == tuple(expected)
    assert not any(name.startswith("missing[") for name in model.columns[:-3])
    prediction = model.predict(replaced(level2.test, defective_features(level2.test)))
    assert np.isfinite(prediction).all()
    assert (prediction > 0.0).all()


@needs_glm
def test_glm_with_defects_is_the_fit_on_the_imputed_design(level2: Parts) -> None:
    train = level2.train
    X = defective_features(train)  # noqa: N806
    model = PoissonGLM().fit(replaced(train, X))
    imputed = filled(X, expected_imputation(X, train.exposure))
    base = _LinearDesign(extra_numeric_columns(imputed))
    indicators = indicator_columns(X, ["bonus_malus", "vehicle_age", "aux_01"])
    design = np.concatenate([base.matrix(imputed), indicators], axis=1)
    counts = train.claim_count.astype(np.float64)
    fit = fit_poisson(design, counts, train.exposure, model="PoissonGLM")
    np.testing.assert_array_equal(model.params.to_numpy(), fit.params)
    # At predict an indicator is the NaN mask of its first column; an invalid value gives 0.
    test = level2.test
    Xt = defective_features(test)  # noqa: N806
    eta = base.linear_predictor(filled(Xt, model._imputed), fit.params[: len(base.columns)])
    eta += indicator_columns(Xt, ["bonus_malus", "vehicle_age", "aux_01"]) @ fit.params[-3:]
    np.testing.assert_allclose(model.predict(replaced(test, Xt)), rate_from_log(eta), rtol=1e-12)


@needs_glm
def test_an_invalid_value_gets_the_imputed_value_but_no_indicator(level2: Parts) -> None:
    train, test = level2.train, level2.test
    model = PoissonGLM().fit(replaced(train, defective_features(train)))
    rows = test.X.iloc[:5].reset_index(drop=True)
    sentinel = rows.assign(vehicle_age=99.0)
    missing = rows.assign(vehicle_age=np.nan)
    median = rows.assign(vehicle_age=model._imputed["vehicle_age"])

    def predict(X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return model.predict(Dataset(np.arange(1, 6), X, np.ones(5), np.zeros(5, dtype=int)))

    np.testing.assert_array_equal(predict(sentinel), predict(median))
    ratio = predict(missing) / predict(median)
    np.testing.assert_allclose(ratio, math.exp(model.params["missing[vehicle_age]"]), rtol=1e-12)
    # Only the first column of a merged indicator is read at predict.
    power = rows.assign(vehicle_power=np.nan)
    power_median = rows.assign(vehicle_power=model._imputed["vehicle_power"])
    np.testing.assert_array_equal(predict(power), predict(power_median))


@pytest.mark.parametrize("factory", REGRESSIONS)
def test_a_model_fitted_on_clean_data_imputes_at_predict(factory: Any, level2: Parts) -> None:
    model = factory().fit(level2.train)
    test = level2.test
    X = defective_features(test)  # noqa: N806
    assert model._missing_columns == {}
    np.testing.assert_array_equal(
        model.predict(replaced(test, X)),
        model.predict(replaced(test, filled(X, model._imputed))),
    )


@needs_gam
def test_gam_knots_come_from_the_valid_observed_values(level2: Parts) -> None:
    train = level2.train
    X = defective_features(train)  # noqa: N806
    model = PoissonGAM().fit(replaced(train, X))
    for name in ("vehicle_age", "density", "bonus_malus", "aux_01"):
        values = X[name].to_numpy(dtype=np.float64)
        valid = ~np.isnan(values)
        if name in FEATURE_RANGE:
            valid &= ~invalid_mask(name, values)
            values = np.where(valid, values, 1.0)  # any positive value, left out below
            values = transform(name, values)
        lower, upper, knots, _ = spline_knots(values[valid])
        assert model.knots[name] == (lower, *knots, upper), name


@needs_glm
def test_gamma_glm_learns_its_rules_on_the_claiming_policies(level2: Parts) -> None:
    train = level2.train
    claimed = train.claim_count > 0
    n = len(train)
    # bonus_malus is missing only on policies without claims: GammaGLM fits none of them, so
    # the column gets no indicator (and fit_gamma has no zero-claim column to warn about).
    X = with_nan(train.X, every(n, 9, 4), "licence_years")  # noqa: N806
    X = with_nan(X, every(n, 7, 2) & ~claimed, "bonus_malus")  # noqa: N806
    model = no_warnings(lambda: GammaGLM().fit(replaced(train, X)))
    assert model._missing_columns == {"missing[licence_years]": ("licence_years",)}
    licence = X["licence_years"].to_numpy()[claimed]
    ordered = np.sort(licence[~np.isnan(licence)])
    assert model._imputed["licence_years"] == ordered[math.ceil(ordered.size / 2) - 1]
    assert model._imputed == expected_imputation(X, train.exposure, claimed)


@pytest.mark.parametrize("factory", REGRESSIONS)
def test_unknown_labels_still_raise(factory: Any, level2: Parts) -> None:
    train = level2.train
    n = len(train)
    X = with_nan(train.X, every(n, 20, 3), "fuel")  # noqa: N806
    labels = X["fuel"].astype(object).to_numpy().copy()
    labels[7] = "electric"
    X["fuel"] = labels  # an object column with a missing value and an unknown label
    message = "'fuel' has a value outside its category list: 'electric'"
    with pytest.raises(ValueError, match=message):
        factory().fit(replaced(train, X))
    model = factory().fit(level2.train)
    with pytest.raises(ValueError, match=message):
        model.predict(replaced(train, X))


@pytest.mark.parametrize("factory", REGRESSIONS)
def test_a_column_without_valid_training_values_raises_naming_it(
    factory: Any, level2: Parts
) -> None:
    train = level2.train
    X = with_nan(train.X, np.ones(len(train), dtype=bool), "licence_years")  # noqa: N806
    with pytest.raises(ValueError, match="cannot impute the column 'licence_years' of X"):
        factory().fit(replaced(train, X))


@pytest.mark.parametrize("factory", REGRESSIONS)
def test_an_extra_column_named_like_a_kept_indicator(factory: Any, level2: Parts) -> None:
    # The indicator missing[bonus_malus] is kept (every 20th training row has NaN, among
    # them claiming rows). The GLMs put an extra numeric column into the design under its
    # own name, so one named like the indicator clashes with it and the fit raises; the
    # GAM names its spline columns "<name>[s<k>]", so there the two names differ.
    train = level2.train
    X = with_nan(train.X, every(len(train), 20, 3), "bonus_malus")  # noqa: N806
    X["missing[bonus_malus]"] = np.linspace(0.0, 1.0, len(train))
    if factory is PoissonGAM:
        params = factory().fit(replaced(train, X)).params
        assert "missing[bonus_malus]" in params.index
        assert "missing[bonus_malus][s1]" in params.index
        return
    with pytest.raises(ValueError, match=r"X has the columns \['missing\[bonus_malus\]'\], whose"):
        factory().fit(replaced(train, X))


@pytest.mark.parametrize("factory", REGRESSIONS)
def test_a_model_fitted_on_data_with_defects_pickles(factory: Any, level2: Parts) -> None:
    model = factory().fit(replaced(level2.train, defective_features(level2.train)))
    clone = pickle.loads(pickle.dumps(model))
    test = replaced(level2.test, defective_features(level2.test))
    np.testing.assert_array_equal(clone.predict(test), model.predict(test))
    assert clone._imputed == model._imputed
    assert clone._missing_columns == model._missing_columns


@pytest.mark.parametrize("factory", REGRESSIONS)
def test_the_fitted_rules_need_a_fit(factory: Any) -> None:
    for attribute in ("_imputed", "_missing_columns"):
        with pytest.raises(RuntimeError, match="is not fitted yet"):
            getattr(factory(), attribute)


# --- exposure above 1 -------------------------------------------------------------------


@pytest.mark.parametrize("factory", POISSON)
def test_the_offset_uses_the_exposure_capped_at_one(factory: Any, level2: Parts) -> None:
    train = level2.train
    X = defective_features(train)  # noqa: N806
    exposure = recorded_exposure(train.exposure)
    model = no_warnings(lambda: factory().fit(replaced(train, X, exposure)))
    capped = factory().fit(replaced(train, X, np.minimum(exposure, 1.0)))
    np.testing.assert_array_equal(model.params.to_numpy(), capped.params.to_numpy())
    test = replaced(level2.test, defective_features(level2.test))
    np.testing.assert_array_equal(model.predict(test), capped.predict(test))


@needs_glm
def test_the_cap_is_what_moves_the_glm_away_from_the_recorded_exposure(level2: Parts) -> None:
    train = level2.train
    exposure = recorded_exposure(train.exposure)
    model = PoissonGLM().fit(replaced(train, exposure=exposure))
    design = _LinearDesign(extra_numeric_columns(train.X)).matrix(train.X)
    counts = train.claim_count.astype(np.float64)
    capped = fit_poisson(design, counts, np.minimum(exposure, 1.0), model="PoissonGLM")
    recorded = fit_poisson(design, counts, exposure, model="PoissonGLM")
    np.testing.assert_array_equal(model.params.to_numpy(), capped.params)
    assert model.params["intercept"] != recorded.params[0]


@needs_glm
def test_gamma_glm_reads_the_exposure_only_for_its_mode_weights(level2: Parts) -> None:
    train = level2.train
    exposure = recorded_exposure(train.exposure)
    clean = GammaGLM().fit(train)
    model = GammaGLM().fit(replaced(train, exposure=exposure))
    np.testing.assert_array_equal(model.params.to_numpy(), clean.params.to_numpy())


# --- vehicle models and postcodes -------------------------------------------------------


@pytest.mark.parametrize("factory", POISSON)
def test_a_missing_vehicle_model_takes_its_brands_effect(factory: Any, level3: Parts) -> None:
    train = level3.train
    n = len(train)
    alone = every(n, 25, 11)  # vehicle_model missing alone
    block = every(n, 20, 3)  # the vehicle block, vehicle_model included
    X = with_nan(train.X, alone | block, "vehicle_model")  # noqa: N806
    X = with_nan(X, block, *VEHICLE_BLOCK)  # noqa: N806
    exposure = recorded_exposure(train.exposure)
    model = no_warnings(lambda: factory().fit(replaced(train, X, exposure)))
    assert model._missing_columns == {
        "missing[vehicle_age]": VEHICLE_BLOCK,
        "missing[vehicle_model]": ("vehicle_model",),
    }
    first = model.columns.index("missing[vehicle_age]")
    assert model.columns[first + 1] == "missing[vehicle_model]"
    assert model.columns[first + 2].startswith("vehicle_model[")  # indicators before hc blocks
    # The references are chosen on the policies with an observed level, by min(e, 1).
    column = high_cardinality_column("vehicle_model", 24)
    codes = X["vehicle_model"].cat.codes.to_numpy()
    seen = codes >= 0
    references = parent_references(
        codes[seen], column.parents, train.claim_count[seen], np.minimum(exposure, 1.0)[seen]
    )
    without_column = [
        code
        for code, label in enumerate(column.labels)
        if f"vehicle_model[{label}]" not in model.columns
    ]
    assert without_column == sorted(references.tolist())
    # A missing level is predicted at its brand's reference, plus the indicator's effect.
    rows = level3.test.X.iloc[:12].reset_index(drop=True)
    brand = category_codes("vehicle_brand", rows["vehicle_brand"])
    at_reference = rows.assign(
        vehicle_model=pd.Categorical.from_codes(references[brand], categories=column.labels)
    )
    missing = rows.assign(vehicle_model=rows["vehicle_model"].where(np.zeros(12, dtype=bool)))

    def predict(features: pd.DataFrame) -> np.ndarray:
        return model.predict(Dataset(np.arange(1, 13), features, np.ones(12), np.zeros(12, int)))

    ratio = predict(missing) / predict(at_reference)
    np.testing.assert_allclose(ratio, math.exp(model.params["missing[vehicle_model]"]), rtol=1e-12)


@needs_glm
def test_a_missing_location_block_shares_one_indicator_with_the_postcode() -> None:
    task = make_task(
        3,
        n_policies=N_POLICIES,
        dgp_seed=SEED,
        seed=SEED,
        overrides={"n_vehicle_models": 24, "n_postcodes": 200},
    )
    train, test = task.split()
    location = every(len(train), 20, 3)
    X = with_nan(train.X, location, "density", "area", "postcode")  # noqa: N806
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = PoissonGLM().fit(replaced(train, X))
    # At 200 postcodes some have no training claims: the D-045 warning of v0.3, and nothing
    # from the defect rules.
    assert caught
    assert all("have no claims" in str(record.message) for record in caught)
    assert model._missing_columns == {"missing[density]": ("density", "postcode")}
    Xt = with_nan(test.X, every(len(test), 20, 3), "density", "area", "postcode")  # noqa: N806
    prediction = model.predict(replaced(test, Xt))
    assert np.isfinite(prediction).all()
    assert (prediction > 0.0).all()
    # Unknown categories still raise, missing values or not (rule 6).
    other = Xt.assign(postcode=Xt["postcode"].cat.add_categories(["P99999"]))
    with pytest.raises(ValueError, match="fitted with 200 categories of 'postcode'"):
        model.predict(replaced(test, other))


# --- coefficient recovery ---------------------------------------------------------------


def test_recovery_refuses_a_task_with_defects(monkeypatch: pytest.MonkeyPatch) -> None:
    task = make_task(0, n_policies=2_000, dgp_seed=SEED, seed=SEED)
    knobs = task.knobs
    for name in ("missing_rate", "error_rate", "duplicate_rate", "exposure_error_rate"):
        assert float(knobs.get(name, 0.0)) == 0.0  # the defaults (or a task without them)
    defects = {**knobs, "missing_rate": 0.03, "error_rate": 0.0, "duplicate_rate": 0.01}
    monkeypatch.setattr(Task, "knobs", property(lambda self: dict(defects)))
    expected = (
        r"needs data without defects .*, but this task has missing_rate = 0.03, "
        r"duplicate_rate = 0.01: the observed design is not the design of the true coefficients"
    )
    for target in ("frequency", "severity"):
        with pytest.raises(ValueError, match=expected):
            coefficient_recovery(task, target=target)
    # The checks of v0.3 come first.
    monkeypatch.setattr(
        Task, "knobs", property(lambda self: {**defects, "weights": (0.5, 0.5, 0.0)})
    )
    with pytest.raises(ValueError, match="needs a log-linear truth"):
        coefficient_recovery(task)


def test_recovery_reads_the_defect_knobs_in_knob_order() -> None:
    assert (
        recovery_module.DEFECT_KNOBS
        is config.DEFECT_KNOBS
        == (
            "missing_rate",
            "error_rate",
            "duplicate_rate",
            "exposure_error_rate",
        )
    )
