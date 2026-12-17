"""Tests of the baselines with the high-cardinality columns ``vehicle_model`` and ``postcode``.

Spec §12.10 (D-089, D-099, D-101): the flat `PoissonGLM` and `PoissonGAM` on
the sparse engine (`insbench.baselines._highcard`), the LightGBM integer
codes and `GammaGLM`, which ignores the columns. The features come from
``make_task(2, ...)``; the hc columns are drawn with the samplers of
`insbench.portfolio` and `insbench.geography`, and the claim counts from a
log-linear truth chosen here (`Truth`), so every number below is
deterministic. Numerical tolerances compare two solvers of the same problem
(both converge quadratically, so they agree to rounding); statistical
thresholds carry their argument next to them.
"""

import functools
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pytest

from insbench import make_task
from insbench.baselines import (
    GammaGLM,
    LightGBMPoisson,
    LightGBMTweedie,
    PoissonGAM,
    PoissonGLM,
    _highcard,
    _regression,
    lgbm,
)
from insbench.baselines._base import extra_numeric_columns
from insbench.baselines._highcard import (
    FlatDesign,
    fit_flat_poisson,
    flat_block,
    high_cardinality_column,
    learn_columns,
    level_exposure,
    parent_references,
    present_columns,
)
from insbench.baselines.gam import _AdditiveDesign
from insbench.baselines.glm import _LinearDesign
from insbench.geography import draw_postcodes, postcode_categorical, postcode_table
from insbench.portfolio import (
    CATEGORIES,
    DESIGN_COLUMNS,
    DESIGN_SLICES,
    FEATURES,
    category_codes,
    linear_predictor,
    sample_vehicle_models,
    vehicle_model_catalogue,
)
from insbench.rng import sample_stream
from insbench.task import Dataset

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
try:
    import lightgbm  # noqa: F401

    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

needs_statsmodels = pytest.mark.skipif(not HAS_STATSMODELS, reason="needs statsmodels")
needs_gam = pytest.mark.skipif(not (HAS_STATSMODELS and HAS_PATSY), reason="needs patsy")
needs_lightgbm = pytest.mark.skipif(not HAS_LIGHTGBM, reason="needs lightgbm")

REGRESSIONS = [
    pytest.param(PoissonGLM, marks=needs_statsmodels, id="PoissonGLM"),
    pytest.param(PoissonGAM, marks=needs_gam, id="PoissonGAM"),
]
LIGHTGBM = [
    pytest.param(LightGBMPoisson, marks=needs_lightgbm, id="LightGBMPoisson"),
    pytest.param(LightGBMTweedie, marks=needs_lightgbm, id="LightGBMTweedie"),
]

SEED = 3
"""dgp_seed and seed of the tasks the features come from (a tuning seed, D-023)."""

N_POSTCODES = 400
"""Postcodes of the `small` data: about 6 claims each, so some have none."""

NO_CLAIMS = "have no claims"
"""Part of the text of the D-045 warning, on both paths."""


# --- data -----------------------------------------------------------------------------


@functools.cache
def task_data(n: int, seed: int = SEED) -> Dataset:
    """The data of a level-2 task: ten features, ten noise features, exposure and claims."""
    return make_task(2, n_policies=n, dgp_seed=seed, seed=seed).data


def with_high_cardinality(
    X: pd.DataFrame,  # noqa: N803
    seed: int,
    n_models: int = 0,
    n_postcodes: int = 0,
) -> pd.DataFrame:
    """Insert the hc columns after the ten features, drawn with the samplers of the package."""
    out = X.copy()
    position = len(FEATURES)
    stream = lambda name: sample_stream(seed, "features", name)  # noqa: E731
    if n_models:
        models = sample_vehicle_models(stream, out["vehicle_brand"], n_models)
        out.insert(position, "vehicle_model", models)
        position += 1
    if n_postcodes:
        region = category_codes("region", out["region"])
        # An independent latent: the postcode follows the region but not the density.
        latent = sample_stream(seed, "features", "test_latent").standard_normal(len(out))
        codes = draw_postcodes(seed, region, latent, n_postcodes, dependence_strength=1.0)
        out.insert(position, "postcode", postcode_categorical(codes, n_postcodes))
    return out


@dataclass(frozen=True)
class Truth:
    """A log-linear truth: the linear design, then one effect per vehicle model and postcode."""

    beta: np.ndarray
    model_effect: np.ndarray
    postcode_effect: np.ndarray

    def log_rate(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        eta = linear_predictor(X, self.beta)
        if "vehicle_model" in X.columns:
            eta += self.model_effect[np.asarray(X["vehicle_model"].cat.codes, dtype=np.int64)]
        if "postcode" in X.columns:
            eta += self.postcode_effect[np.asarray(X["postcode"].cat.codes, dtype=np.int64)]
        return eta


def make_truth(seed: int, n_models: int, n_postcodes: int, sd: float = 0.3) -> Truth:
    beta = np.zeros(len(DESIGN_COLUMNS))
    beta[0] = np.log(0.3)
    beta[DESIGN_SLICES["bonus_malus"]] = 1.5
    beta[DESIGN_SLICES["vehicle_brand"]] = np.linspace(-0.2, 0.2, 11)
    beta[DESIGN_SLICES["region"]] = np.linspace(0.2, -0.2, 19)
    model = sd * sample_stream(seed, "claims", "test_model_effects").standard_normal(
        max(n_models, 1)
    )
    postcode = sd * sample_stream(seed, "claims", "test_postcode_effects").standard_normal(
        max(n_postcodes, 1)
    )
    return Truth(beta, model, postcode)


def simulate(n: int, n_models: int, n_postcodes: int, seed: int = SEED) -> tuple[Dataset, Truth]:
    """Features of a level-2 task with hc columns, and counts drawn from `make_truth`."""
    data = task_data(n, seed)
    X = with_high_cardinality(data.X, seed, n_models, n_postcodes)  # noqa: N806
    truth = make_truth(seed, n_models, n_postcodes)
    mean = data.exposure * np.exp(truth.log_rate(X))
    counts = sample_stream(seed, "claims", "test_counts").poisson(mean)
    return Dataset(data.policy_id, X, data.exposure, counts), truth


def replace_x(data: Dataset, X: pd.DataFrame, counts: np.ndarray | None = None) -> Dataset:  # noqa: N803
    claim_count = data.claim_count if counts is None else counts
    return Dataset(data.policy_id, X, data.exposure, claim_count)


def fit_quietly(model: Any, data: Dataset) -> list[warnings.WarningMessage]:
    """Fit `model` and return the warnings it issued."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(data)
    return list(caught)


def references_of(model: Any, name: str, n_levels: int) -> list[int]:
    """The reference levels of a fitted flat regression: the levels without a column."""
    labels = high_cardinality_column(name, n_levels).labels
    columns = set(model.columns)
    return [code for code, label in enumerate(labels) if f"{name}[{label}]" not in columns]


@pytest.fixture(scope="module")
def small() -> tuple[Dataset, Truth]:
    """30,000 policies, 24 vehicle models and 400 postcodes (some without claims)."""
    return simulate(30_000, 24, N_POSTCODES)


@pytest.fixture(scope="module")
def flat_glm(small: tuple[Dataset, Truth]) -> tuple[Any, list[warnings.WarningMessage]]:
    if not HAS_STATSMODELS:
        pytest.skip("needs statsmodels")
    model = PoissonGLM()
    return model, fit_quietly(model, small[0])


def close(actual: np.ndarray, expected: np.ndarray, tolerance: float) -> bool:
    """Whether the arrays agree within `tolerance` relative to max(1, |expected|)."""
    finite = np.isfinite(expected)
    if not np.array_equal(finite, np.isfinite(actual)):
        return False
    scale = np.maximum(1.0, np.abs(expected[finite]))
    return bool((np.abs(actual[finite] - expected[finite]) <= tolerance * scale).all())


# --- the columns and their tables -------------------------------------------------------


def test_present_columns_follow_the_order_of_the_design() -> None:
    X = pd.DataFrame(columns=["aux_01", "postcode", "driver_age", "vehicle_model"])  # noqa: N806
    assert present_columns(X) == ("vehicle_model", "postcode")
    assert present_columns(X.drop(columns="vehicle_model")) == ("postcode",)


@pytest.mark.parametrize("n", [24, 400, 2000])
def test_vehicle_model_parents_are_the_brands_of_the_catalogue(n: int) -> None:
    column = high_cardinality_column("vehicle_model", n)
    catalogue = vehicle_model_catalogue(n)
    assert column.labels == catalogue.labels
    assert np.array_equal(column.parents, catalogue.brand_codes)
    assert column.n_parents == len(CATEGORIES["vehicle_brand"])
    assert not column.parents.flags.writeable
    assert high_cardinality_column("vehicle_model", n) is column  # cached


@pytest.mark.parametrize("n", [200, 2000, 5000])
def test_postcode_parents_are_the_regions_of_the_postcode_table(n: int) -> None:
    column = high_cardinality_column("postcode", n)
    table = postcode_table(n)
    assert column.labels == tuple(table["postcode"].astype(str))
    assert np.array_equal(column.parents, table["region"].cat.codes.to_numpy())
    assert column.n_parents == len(CATEGORIES["region"])


def test_high_cardinality_column_rejects_other_names_and_sizes() -> None:
    with pytest.raises(ValueError, match="not a high-cardinality column"):
        high_cardinality_column("vehicle_brand", 24)
    with pytest.raises(ValueError, match="24 to 2000"):
        high_cardinality_column("vehicle_model", 23)
    with pytest.raises(ValueError, match="200 to 5000"):
        high_cardinality_column("postcode", 5001)
    with pytest.raises(TypeError, match="must be an int"):
        high_cardinality_column("postcode", 200.0)  # type: ignore[arg-type]


def test_extra_numeric_columns_never_include_the_hc_names() -> None:
    X = pd.DataFrame(  # noqa: N806
        {"vehicle_model": [1, 2], "postcode": [0.5, 1.5], "aux_01": [0.0, 1.0]}
    )
    assert extra_numeric_columns(X) == ("aux_01",)


# --- the reference of every parent (D-099) ----------------------------------------------


def test_level_exposure_is_exactly_rounded_and_independent_of_the_order() -> None:
    # 0.1 + 0.2 + 0.3 is not 0.6 in floating point added left to right; fsum is exact.
    codes = np.array([1, 1, 1, 0])
    exposure = np.array([0.1, 0.2, 0.3, 0.6])
    assert level_exposure(codes, exposure, 3).tolist() == [0.6, 0.6, 0.0]
    assert level_exposure(codes[::-1], exposure[::-1], 3).tolist() == [0.6, 0.6, 0.0]


def test_parent_references_follow_the_rule_of_d099() -> None:
    parents = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4])  # the parent of levels 0 to 10
    codes = np.array([0, 0, 1, 1, 1, 2, 3, 4, 5, 6, 9, 10])
    counts = np.array([1, 0, 0, 0, 0, 2, 1, 3, 0, 0, 0, 0])
    exposure = np.array([0.1, 0.1, 0.5, 0.5, 0.5, 0.3, 0.5, 0.5, 1.0, 0.4, 0.4, 0.4])
    references = parent_references(codes, parents, counts, exposure)
    # Parent 0: level 1 has the most exposure but no claim; of 0 and 2, level 2 has more.
    # Parent 1: equal exposure and both claimed, so the smallest code.
    # Parent 2: no claims, so the level with the most exposure (5, not 6).
    # Parent 3: no training policy, so the smallest code.
    # Parent 4: no claims and equal exposure, so the smallest code.
    assert references.tolist() == [2, 3, 5, 7, 9]
    order = np.argsort(-np.arange(codes.size))  # the rows reversed
    assert parent_references(codes[order], parents, counts[order], exposure[order]).tolist() == [
        2,
        3,
        5,
        7,
        9,
    ]


def test_flat_block_has_one_reference_per_parent() -> None:
    column = high_cardinality_column("postcode", 200)
    codes = np.arange(200)
    block = flat_block(column, codes, np.ones(200), np.ones(200))
    assert block.width == 200 - 20
    # All levels claimed with equal exposure: the first postcode of every region.
    region_starts = np.flatnonzero(np.diff(column.parents, prepend=-1))
    assert block.references == tuple(int(code) for code in region_starts)
    assert block.columns[0] == "postcode[P00002]"
    assert not block.penalised


@needs_statsmodels
def test_references_of_the_flat_glm_follow_the_rule(small: tuple[Dataset, Truth]) -> None:
    data, _ = small
    X = data.X.drop(columns="postcode")  # noqa: N806
    codes = X["vehicle_model"].cat.codes.to_numpy().astype(np.int64)
    brand = category_codes("vehicle_brand", X["vehicle_brand"])
    counts = data.claim_count.copy()
    # B01: its most popular model (code 0) loses its claims, so it cannot be the reference.
    counts[codes == 0] = 0
    # B02: no claims at all, so its most exposed model (code 2, the most popular) is.
    counts[brand == 1] = 0
    # B05 (codes 8 and 9): no training policies at all, so its smallest code is.
    keep = brand != 4
    train = Dataset(
        data.policy_id[keep], X[keep].reset_index(drop=True), data.exposure[keep], counts[keep]
    )
    model = PoissonGLM()
    with pytest.warns(RuntimeWarning, match=NO_CLAIMS) as record:
        model.fit(train)
    expected = parent_references(
        codes[keep],
        high_cardinality_column("vehicle_model", 24).parents,
        counts[keep],
        data.exposure[keep],
    )
    assert references_of(model, "vehicle_model", 24) == sorted(expected.tolist())
    assert expected[0] == 1
    assert expected[1] == 2
    assert expected[4] == 8
    # The D-045 warning names model 0 and the brand column and model 3 of B02.
    message = str(next(w.message for w in record if NO_CLAIMS in str(w.message)))
    assert "'vehicle_model[B01-001]'" in message
    assert "'vehicle_brand[B02]'" in message
    assert "'vehicle_model[B02-002]'" in message
    params = model.params
    assert params["vehicle_model[B01-001]"] == 0.0
    assert params["vehicle_model[B05-002]"] == 0.0  # a level without training policies
    assert np.isnan(model.covariance.loc["vehicle_model[B05-002]"]).all()
    # The references do not depend on the order of the rows.
    order = np.argsort(sample_stream(SEED, "claims", "test_order").random(int(keep.sum())))
    shuffled = Dataset(
        train.policy_id[order],
        train.X.iloc[order].reset_index(drop=True),
        train.exposure[order],
        train.claim_count[order],
    )
    again = PoissonGLM()
    fit_quietly(again, shuffled)
    assert again.columns == model.columns


# --- the flat fit ---------------------------------------------------------------------


@needs_statsmodels
def test_flat_glm_design_appends_one_block_per_hc_column(flat_glm: Any) -> None:
    model, _ = flat_glm
    width = len(DESIGN_COLUMNS) + 10  # the linear design and the ten aux columns
    assert model.columns[:width] == (*DESIGN_COLUMNS, *(f"aux_{k:02d}" for k in range(1, 11)))
    blocks = model.columns[width:]
    assert len(blocks) == (24 - 12) + (N_POSTCODES - 20)
    assert all(name.startswith("vehicle_model[") for name in blocks[:12])
    assert all(name.startswith("postcode[") for name in blocks[12:])
    assert isinstance(model._design, FlatDesign)


@needs_statsmodels
def test_zero_claim_levels_are_dropped_with_one_warning(
    flat_glm: Any, small: tuple[Dataset, Truth]
) -> None:
    model, caught = flat_glm
    data, _ = small
    messages = [str(w.message) for w in caught]
    # One D-045 warning; the separation check finds nothing (every other level has claims).
    assert len(messages) == 1, messages
    assert NO_CLAIMS in messages[0]
    assert all(w.category is RuntimeWarning for w in caught)
    codes = data.X["postcode"].cat.codes.to_numpy()
    claimed = np.bincount(codes[data.claim_count > 0], minlength=N_POSTCODES) > 0
    insured = np.bincount(codes, minlength=N_POSTCODES) > 0
    labels = high_cardinality_column("postcode", N_POSTCODES).labels
    without = [f"postcode[{labels[code]}]" for code in np.flatnonzero(insured & ~claimed)]
    assert without  # the design of the fixture has such postcodes
    assert f"of {len(without)} column" in messages[0]
    assert (model.params[without] == 0.0).all()
    assert model.covariance.loc[without].isna().all().all()


@needs_statsmodels
def test_a_dropped_level_is_predicted_like_its_parents_reference(
    flat_glm: Any, small: tuple[Dataset, Truth]
) -> None:
    model, _ = flat_glm
    data, _ = small
    column = high_cardinality_column("postcode", N_POSTCODES)
    references = references_of(model, "postcode", N_POSTCODES)
    codes = data.X["postcode"].cat.codes.to_numpy()
    claimed = np.bincount(codes[data.claim_count > 0], minlength=N_POSTCODES) > 0
    dropped = int(np.flatnonzero(~claimed)[0])
    reference = next(code for code in references if column.parents[code] == column.parents[dropped])
    X = data.X.iloc[:50].copy()  # noqa: N806
    at_dropped = X.assign(postcode=postcode_categorical(np.full(50, dropped), N_POSTCODES))
    at_reference = X.assign(postcode=postcode_categorical(np.full(50, reference), N_POSTCODES))
    rate = model.predict(
        replace_x(
            Dataset(data.policy_id[:50], X, data.exposure[:50], data.claim_count[:50]), at_dropped
        )
    )
    expected = model.predict(
        replace_x(
            Dataset(data.policy_id[:50], X, data.exposure[:50], data.claim_count[:50]), at_reference
        )
    )
    assert np.array_equal(rate, expected)


@needs_statsmodels
@pytest.mark.parametrize("design", ["glm", "gam"])
def test_sparse_path_equals_statsmodels_on_an_hc_free_design(design: str) -> None:
    if design == "gam" and not HAS_PATSY:
        pytest.skip("needs patsy")
    data = task_data(20_000)
    counts = data.claim_count.astype(np.float64)
    if design == "glm":
        base = _LinearDesign(extra_numeric_columns(data.X))
    else:
        base = _AdditiveDesign(data.X, 6)
    with warnings.catch_warnings(record=True) as on_sparse:
        warnings.simplefilter("always")
        flat, sparse_fit = fit_flat_poisson(base, data.X, counts, data.exposure, model="M")
    with warnings.catch_warnings(record=True) as on_statsmodels:
        warnings.simplefilter("always")
        dense = base.matrix(data.X)
        reference = _regression.fit_poisson(dense, counts, data.exposure, model="M")
    assert flat.blocks == ()
    assert flat.columns == base.columns
    assert len(on_sparse) == len(on_statsmodels)  # both warn, or neither
    # Two solvers of one problem: they agree to rounding (spec §12.10: 1e-8 and 1e-6).
    assert close(sparse_fit.params, reference.params, 1e-8)
    assert close(dense @ sparse_fit.params, dense @ reference.params, 1e-8)
    assert close(sparse_fit.covariance, reference.covariance, 1e-6)
    assert sparse_fit.converged
    assert reference.converged


@needs_statsmodels
def test_flat_glm_equals_statsmodels_on_its_dense_one_hot_design(
    flat_glm: Any, small: tuple[Dataset, Truth]
) -> None:
    model, _ = flat_glm
    data, _ = small
    dense = model._design.matrix(data.X)
    assert dense.shape == (len(data), len(model.columns))
    with pytest.warns(RuntimeWarning, match=NO_CLAIMS):
        reference = _regression.fit_poisson(
            dense, data.claim_count.astype(np.float64), data.exposure, model="M"
        )
    fit = model._result
    assert close(fit.params, reference.params, 1e-8)
    assert close(dense @ fit.params, dense @ reference.params, 1e-8)
    assert close(fit.covariance, reference.covariance, 1e-6)
    # Predictions go through the linear predictor, which never forms the matrix.
    assert close(np.log(model.predict(data)), dense @ fit.params, 1e-12)


@needs_gam
def test_flat_gam_adds_the_same_blocks_to_its_design(small: tuple[Dataset, Truth]) -> None:
    data, _ = small
    model = PoissonGAM()
    caught = fit_quietly(model, data)
    assert any(NO_CLAIMS in str(w.message) for w in caught)
    plain = PoissonGAM()
    fit_quietly(plain, replace_x(data, data.X.drop(columns=["vehicle_model", "postcode"])))
    width = len(plain.columns)
    assert model.columns[:width] == plain.columns
    assert len(model.columns) == width + (24 - 12) + (N_POSTCODES - 20)
    assert model.knots == plain.knots
    assert model.converged
    assert model.n_iter > 0


@needs_statsmodels
def test_a_dependent_column_has_nan_only_in_its_own_covariance(
    small: tuple[Dataset, Truth],
) -> None:
    data, _ = small
    X = data.X.assign(aux_11=data.X["aux_01"] * 2.0)  # noqa: N806
    model = PoissonGLM()
    fit_quietly(model, replace_x(data, X))
    covariance = model.covariance
    # The pivoted Cholesky keeps one of the two; the other is dependent.
    dependent = [name for name in ("aux_01", "aux_11") if covariance[name].isna().all()]
    assert len(dependent) == 1
    assert model.params[dependent[0]] == 0.0
    kept = "aux_11" if dependent == ["aux_01"] else "aux_01"
    assert np.isfinite(covariance.loc[kept, kept])
    design = list(DESIGN_COLUMNS)
    assert np.isfinite(covariance.loc[design, design].to_numpy()).all()


@needs_statsmodels
def test_regressions_choose_the_engine_by_the_columns(
    monkeypatch: pytest.MonkeyPatch, small: tuple[Dataset, Truth]
) -> None:
    data, _ = small
    calls: list[str] = []

    def spy(name: str, function: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            calls.append(name)
            return function(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(_regression, "fit_poisson", spy("statsmodels", _regression.fit_poisson))
    monkeypatch.setattr(
        _highcard, "fit_sparse_poisson", spy("sparse", _highcard.fit_sparse_poisson)
    )
    fit_quietly(PoissonGLM(), replace_x(data, data.X.drop(columns=["vehicle_model", "postcode"])))
    assert calls == ["statsmodels"]
    calls.clear()
    fit_quietly(PoissonGLM(), replace_x(data, data.X.drop(columns="vehicle_model")))
    assert calls == ["sparse"]


# --- coefficient recovery -------------------------------------------------------------


@needs_statsmodels
@pytest.mark.slow
def test_flat_glm_recovers_the_hc_effects_within_four_standard_errors() -> None:
    # 300,000 policies, 24 models and 200 postcodes: the smallest postcode expects
    # about 300,000 * 0.0014 * 0.56 * 0.14 = 34 claims (20 at the smallest here, 185 at
    # the smallest model), so every level has claims, its estimate is close to normal and
    # its HC0 standard error is accurate to a few per cent (leverage about 1/20).
    data, truth = simulate(300_000, 24, 200)
    model = PoissonGLM()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no level is dropped and nothing is separated
        model.fit(data)
    assert model.converged
    z_scores = []
    for name, n_levels, effect in (
        ("vehicle_model", 24, truth.model_effect),
        ("postcode", 200, truth.postcode_effect),
    ):
        column = high_cardinality_column(name, n_levels)
        references = references_of(model, name, n_levels)
        reference_of = {int(column.parents[code]): code for code in references}
        assert len(reference_of) == column.n_parents
        for code, label in enumerate(column.labels):
            if code in references:
                continue
            true = effect[code] - effect[reference_of[int(column.parents[code])]]
            key = f"{name}[{label}]"
            z_scores.append((model.params[key] - true) / model.std_errors[key])
    z = np.array(z_scores)
    assert z.size == (24 - 12) + (200 - 20)
    # Each z is about N(0, 1): |z| < 4 fails with probability 6.3e-5 per coefficient, at
    # most 1.2 % over the 192 by Bonferroni.
    assert np.abs(z).max() < 4.0
    # The mean of 192 squared z has sd sqrt(2 / 192) = 0.10 when the standard errors are
    # right; 0.7 to 1.3 is three of them, and fails if they are off by a sixth.
    assert 0.7 < float(np.mean(z**2)) < 1.3


@needs_statsmodels
@pytest.mark.slow
def test_flat_glm_at_the_size_of_the_level_3_preset() -> None:
    # 160,000 training policies, 400 models and 2,000 postcodes: postcodes without
    # claims make every such fit warn (spec §12.10). The time of the fit is printed, not
    # tested: spec §12.10 targets at most 5 s and 1.5 GB (1.9-2.5 s and about 750 MB
    # measured on the development machine, the memory with the process's maxrss).
    data, _ = simulate(200_000, 400, 2000)
    train = Dataset(
        data.policy_id[:160_000],
        data.X.iloc[:160_000].reset_index(drop=True),
        data.exposure[:160_000],
        data.claim_count[:160_000],
    )
    model = PoissonGLM()
    start = time.perf_counter()
    with pytest.warns(RuntimeWarning, match=NO_CLAIMS):
        model.fit(train)
    print(f"flat GLM at the level-3 size: fit in {time.perf_counter() - start:.2f} s")
    assert model.converged
    assert len(model.columns) == len(DESIGN_COLUMNS) + 10 + (400 - 12) + (2000 - 20)
    prediction = model.predict(data)
    assert prediction.shape == (200_000,)
    assert bool((prediction > 0).all())


# --- validation -----------------------------------------------------------------------


@pytest.mark.parametrize("factory", REGRESSIONS)
@pytest.mark.parametrize(
    ("column", "values", "error", "match"),
    [
        ("vehicle_model", lambda s: s.astype(str), TypeError, "as a pandas Categorical"),
        ("postcode", lambda s: s.cat.codes, TypeError, "as a pandas Categorical"),
        ("postcode", lambda s: s.astype(str).astype(object), TypeError, "got dtype object"),
        (
            "vehicle_model",
            lambda s: s.cat.reorder_categories(list(s.cat.categories[::-1])),
            ValueError,
            "category 0 is 'B12-002', expected 'B01-001'",
        ),
        (
            "postcode",
            lambda s: s.cat.add_categories(["P99999"]),
            ValueError,
            rf"in order, the {N_POSTCODES + 1} labels of postcode_table\({N_POSTCODES + 1}\)",
        ),
        (
            "vehicle_model",
            lambda s: s.cat.remove_unused_categories().cat.set_categories(["B01-001"]),
            ValueError,
            "24 to 2000, but the column has 1 categories",
        ),
        (
            "postcode",
            lambda s: s.cat.set_categories(list(s.cat.categories[:199])),
            ValueError,
            "199 categories",
        ),
    ],
    ids=[
        "model-str",
        "postcode-int",
        "postcode-object",
        "reordered",
        "one-more",
        "size",
        "too-few",
    ],
)
def test_fit_rejects_hc_columns_of_another_kind(
    factory: Any,
    column: str,
    values: Callable[[pd.Series], Any],
    error: type[Exception],
    match: str,
    small: tuple[Dataset, Truth],
) -> None:
    data, _ = small
    X = data.X.assign(**{column: values(data.X[column])})  # noqa: N806
    with pytest.raises(error, match=match):
        fit_quietly(factory(), replace_x(data, X))


@pytest.mark.parametrize("factory", REGRESSIONS)
def test_a_prefix_of_the_labels_is_a_smaller_table_with_missing_values(
    factory: Any, small: tuple[Dataset, Truth]
) -> None:
    # The first labels of a table are the labels of a smaller one: the column is read as 399
    # postcodes, and the policies of the last one lose their level. Since v0.4 a missing level
    # takes its parent's effect (spec §13.9, rule 3) instead of raising.
    data, _ = small
    labels = list(data.X["postcode"].cat.categories[:-1])
    X = data.X.assign(postcode=data.X["postcode"].cat.set_categories(labels))  # noqa: N806
    assert X["postcode"].isna().any()
    model = factory()
    fit_quietly(model, replace_x(data, X))  # D-045 warns: some postcodes have no claims
    assert sum(column.startswith("postcode[") for column in model.columns) == 399 - 20
    assert bool((model.predict(replace_x(data, X)) > 0.0).all())


@pytest.mark.parametrize("factory", REGRESSIONS)
def test_a_missing_hc_value_takes_its_parents_effect_at_fit_and_predict(
    factory: Any, small: tuple[Dataset, Truth]
) -> None:
    # Spec §13.9, rule 3 (D-127): a missing vehicle model no longer raises; its row of the
    # block is zero, which is the prediction at its brand's reference level.
    data, _ = small
    X = data.X.copy()  # noqa: N806
    X.loc[7, "vehicle_model"] = np.nan
    with_missing = factory()
    fit_quietly(with_missing, replace_x(data, X))
    assert bool((with_missing.predict(replace_x(data, X)) > 0.0).all())
    model = factory()
    fit_quietly(model, data)
    brand = category_codes("vehicle_brand", X["vehicle_brand"].iloc[[7]])[0]
    catalogue = vehicle_model_catalogue(24)
    references = references_of(model, "vehicle_model", 24)
    reference = next(code for code in references if catalogue.brand_codes[code] == brand)
    at_reference = X.copy()
    at_reference.loc[7, "vehicle_model"] = catalogue.labels[reference]
    predicted = model.predict(replace_x(data, X))
    assert predicted[7] == model.predict(replace_x(data, at_reference))[7]
    np.testing.assert_array_equal(np.delete(predicted, 7), np.delete(model.predict(data), 7))


@needs_statsmodels
def test_predict_needs_the_categories_seen_at_fit(
    flat_glm: Any, small: tuple[Dataset, Truth]
) -> None:
    model, _ = flat_glm
    data, _ = small
    other = data.X.assign(postcode=data.X["postcode"].cat.add_categories(["P99999"]))
    expected = f"fitted with {N_POSTCODES} categories of 'postcode', but X has {N_POSTCODES + 1}"
    with pytest.raises(ValueError, match=expected):
        model.predict(replace_x(data, other))
    swapped = data.X.assign(
        postcode=data.X["postcode"].cat.reorder_categories(
            list(data.X["postcode"].cat.categories[::-1])
        )
    )
    with pytest.raises(ValueError, match=f"but X has {N_POSTCODES} other ones"):
        model.predict(replace_x(data, swapped))
    with pytest.raises(TypeError, match="as a pandas Categorical"):
        model.predict(replace_x(data, data.X.assign(postcode=data.X["postcode"].astype(str))))
    with pytest.raises(ValueError, match=r"X lacks the columns \['postcode'\]"):
        model.predict(replace_x(data, data.X.drop(columns="postcode")))
    # An ordered categorical with the same list is accepted.
    ordered = data.X.assign(postcode=data.X["postcode"].cat.as_ordered())
    assert np.array_equal(model.predict(replace_x(data, ordered)), model.predict(data))


@needs_statsmodels
def test_hc_columns_must_not_be_repeated_or_clash_with_the_design(
    flat_glm: Any, small: tuple[Dataset, Truth]
) -> None:
    data, _ = small
    twice = pd.concat([data.X, data.X[["postcode"]]], axis=1)
    with pytest.raises(ValueError, match="exactly one column named 'postcode'"):
        learn_columns(twice, "PoissonGLM")
    # A numeric column named like an indicator of the fit on the same data.
    clash = data.X.assign(**{flat_glm[0].columns[-1]: 1.0})
    with pytest.raises(ValueError, match="whose names are taken by the design"):
        fit_quietly(PoissonGLM(), replace_x(data, clash))


# --- GammaGLM ---------------------------------------------------------------------------


@needs_statsmodels
def test_gamma_glm_ignores_the_hc_columns() -> None:
    task = make_task(2, n_policies=20_000, dgp_seed=SEED, seed=SEED)
    train, test = task.split()
    X = with_high_cardinality(train.X, SEED, 400, 2000)  # noqa: N806
    with_hc = Dataset(train.policy_id, X, train.exposure, train.claim_count, claims=train.claims)
    plain, model = GammaGLM().fit(train), GammaGLM().fit(with_hc)
    assert model.columns == plain.columns
    assert np.array_equal(model.params.to_numpy(), plain.params.to_numpy())
    assert np.array_equal(model.covariance.to_numpy(), plain.covariance.to_numpy(), equal_nan=True)
    test_hc = with_high_cardinality(test.X, SEED + 1, 400, 2000)
    assert np.array_equal(model.predict(replace_x(test, test_hc)), plain.predict(test))
    # A numeric column with an hc name is ignored as well (it is not an extra column).
    numeric = Dataset(
        train.policy_id,
        train.X.assign(vehicle_model=np.arange(len(train), dtype=np.float64)),
        train.exposure,
        train.claim_count,
        claims=train.claims,
    )
    assert GammaGLM().fit(numeric).columns == plain.columns


# --- LightGBM ---------------------------------------------------------------------------


@needs_lightgbm
def test_lightgbm_encodes_hc_columns_as_codes_in_category_order(
    small: tuple[Dataset, Truth],
) -> None:
    data, _ = small
    X = data.X  # noqa: N806
    encoder = lgbm._Encoder(X)
    names = list(encoder.names)
    model_at, postcode_at = names.index("vehicle_model"), names.index("postcode")
    native = [names.index(name) for name in ("vehicle_brand", "fuel", "region")]
    assert encoder.categorical == native  # the hc columns are numeric for LightGBM
    matrix = encoder.matrix(X)
    assert np.array_equal(matrix[:, model_at], X["vehicle_model"].cat.codes.to_numpy())
    assert np.array_equal(matrix[:, postcode_at], X["postcode"].cat.codes.to_numpy())
    # Contiguous codes are brands: the code range of a brand follows the catalogue.
    catalogue = vehicle_model_catalogue(24)
    brand = category_codes("vehicle_brand", X["vehicle_brand"])
    assert np.array_equal(catalogue.brand_codes[matrix[:, model_at].astype(int)], brand)
    # Other category lists, labels and unknown or missing values at predict.
    reordered = X.assign(
        postcode=X["postcode"].cat.reorder_categories(list(X["postcode"].cat.categories[::-1]))
    )
    assert np.array_equal(encoder.matrix(reordered)[:, postcode_at], matrix[:, postcode_at])
    labels = X.assign(postcode=X["postcode"].astype(str))
    assert np.array_equal(encoder.matrix(labels)[:, postcode_at], matrix[:, postcode_at])
    unseen = X.iloc[:3].assign(
        vehicle_model=pd.Categorical(
            ["B01-001", "B99-001", None], categories=["B01-001", "B99-001"]
        )
    )
    assert encoder.matrix(unseen)[:, model_at].tolist()[0] == 0.0
    assert np.isnan(encoder.matrix(unseen)[1:, model_at]).all()


@needs_lightgbm
def test_lightgbm_codes_string_hc_columns_by_their_sorted_labels(
    small: tuple[Dataset, Truth],
) -> None:
    data, _ = small
    X = data.X.assign(postcode=data.X["postcode"].astype(str).astype(object))  # noqa: N806
    encoder = lgbm._Encoder(X)
    column = next(c for c in encoder.columns if c.name == "postcode")
    seen = sorted(set(X["postcode"]))
    assert column.kind == "code"
    assert column.categories == tuple(seen)
    at = encoder.names.index("postcode")
    expected = pd.Index(seen).get_indexer(X["postcode"])
    assert np.array_equal(encoder.matrix(X)[:, at], expected)
    assert at not in encoder.categorical


@needs_lightgbm
def test_lightgbm_keeps_the_v02_encoding_of_every_other_column() -> None:
    X = task_data(5_000).X  # noqa: N806
    encoder = lgbm._Encoder(X)
    kinds = {column.name: column.kind for column in encoder.columns}
    assert kinds == {
        **dict.fromkeys(X.columns, "numeric"),
        "vehicle_brand": "categorical",
        "fuel": "categorical",
        "region": "categorical",
        "area": "ordinal",
    }
    matrix = encoder.matrix(X)
    for index, name in enumerate(encoder.names):  # a loop over columns
        if name in CATEGORIES:
            assert np.array_equal(matrix[:, index], category_codes(name, X[name]))
        else:
            assert np.array_equal(matrix[:, index], X[name].to_numpy(dtype=np.float64))
    # A large user categorical under another name stays native.
    user = X.assign(shop=pd.Categorical([f"S{k % 900}" for k in range(len(X))]))
    assert lgbm._Encoder(user).names.index("shop") in lgbm._Encoder(user).categorical


@pytest.mark.parametrize("factory", LIGHTGBM)
def test_lightgbm_fits_and_predicts_with_hc_columns(factory: Any) -> None:
    task = make_task(2, n_policies=8_000, dgp_seed=SEED, seed=SEED)
    train, test = task.split()
    X = with_high_cardinality(train.X, SEED, 400, 2000)  # noqa: N806
    with_hc = Dataset(train.policy_id, X, train.exposure, train.claim_count, claims=train.claims)
    model = factory(num_boost_round=20).fit(with_hc)
    assert model.feature_names[len(FEATURES) : len(FEATURES) + 2] == ("vehicle_model", "postcode")
    test_hc = replace_x(test, with_high_cardinality(test.X, SEED + 1, 400, 2000))
    prediction = model.predict(test_hc)
    assert prediction.shape == (len(test),)
    assert bool((prediction > 0).all())
    again = factory(num_boost_round=20).fit(with_hc).predict(test_hc)
    assert np.array_equal(prediction, again)
