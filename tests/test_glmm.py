"""Tests of `PoissonGLMM`: random effects for vehicle models and postcodes (spec §12.10, D-100).

The features come from ``make_task(2, ...)``; the columns ``vehicle_model``
and ``postcode`` are drawn with the samplers of `insbench.portfolio` and
`insbench.geography`, and the claim counts from a log-linear truth chosen
here (`simulate`): the linear design, independent vehicle-model effects with
standard deviation `MODEL_SD` and a smooth postcode effect, a function of the
coordinates of `insbench.geography.postcode_table`. Every number below is
deterministic. Out-of-sample comparisons use the excess deviance of a held-out
part against the known true rates (`insbench.metrics.excess_deviance`), which
has no Poisson noise of its own. Numerical tolerances compare two solvers of
the same problem; statistical thresholds carry their argument next to them.
"""

import functools
import subprocess
import sys
import textwrap
import time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import linalg

from insbench import make_task
from insbench.baselines import FrequencyModel, PoissonGLM, PoissonGLMM, glmm
from insbench.baselines._highcard import high_cardinality_column
from insbench.baselines._sparse import OneHotBlock, fit_problem, hessian_inverse, prepare_problem
from insbench.geography import draw_postcodes, postcode_categorical, postcode_table
from insbench.metrics import excess_deviance, score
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

needs_statsmodels = pytest.mark.skipif(not HAS_STATSMODELS, reason="needs statsmodels")

SEED = 4
"""dgp_seed and seed of the tasks the features come from (a tuning seed, D-023)."""

N_MODELS = 120
"""Vehicle models of the main data: about 40 training claims each, on average."""

N_POSTCODES = 400
"""Postcodes of the main data: about 12 training claims each, some without any."""

MODEL_SD = 0.3
"""Standard deviation of the true vehicle-model effects."""

FIELD_AMPLITUDE = 0.3
FIELD_PERIOD = 1.0
"""The postcode effect ``0.3 sin(2 pi x) cos(2 pi y)``: smooth over the unit-area country."""

N_TRAIN = 60_000
N_TEST = 15_000

UNSEEN_MODELS = (5, 77)
"""Vehicle models whose policies are removed from the training part."""

UNSEEN_POSTCODES = (30, 211, 350)
"""Postcodes whose policies are removed from the training part."""

SMALL_SEED = 3
"""Seed of the `small` data: its fits converge in 9 penalty updates, with or without B02."""

NO_CLAIMS = "have no claims"
"""Part of the text of the D-045 warning."""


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
        out.insert(
            position, "vehicle_model", sample_vehicle_models(stream, out["vehicle_brand"], n_models)
        )
        position += 1
    if n_postcodes:
        region = category_codes("region", out["region"])
        # An independent latent: the postcode follows the region but not the density.
        latent = sample_stream(seed, "features", "test_latent").standard_normal(len(out))
        codes = draw_postcodes(seed, region, latent, n_postcodes, dependence_strength=1.0)
        out.insert(position, "postcode", postcode_categorical(codes, n_postcodes))
    return out


def smooth_field(n_postcodes: int) -> np.ndarray:
    """The true postcode effect: a smooth function of the cell centres."""
    table = postcode_table(n_postcodes)
    x, y = table["x"].to_numpy(), table["y"].to_numpy()
    return np.asarray(
        FIELD_AMPLITUDE
        * np.sin(2 * np.pi * x / FIELD_PERIOD)
        * np.cos(2 * np.pi * y / FIELD_PERIOD)
    )


@dataclass(frozen=True)
class Simulation:
    """Features with hc columns, counts from a known truth, and the true rates."""

    data: Dataset
    rate: np.ndarray
    beta: np.ndarray
    model_effect: np.ndarray
    postcode_effect: np.ndarray

    def part(self, mask: np.ndarray) -> Dataset:
        data = self.data
        return Dataset(
            data.policy_id[mask],
            data.X[mask].reset_index(drop=True),
            data.exposure[mask],
            data.claim_count[mask],
        )


def simulate(n: int, n_models: int, n_postcodes: int, seed: int = SEED) -> Simulation:
    """Features of a level-2 task with hc columns, and counts drawn from a log-linear truth."""
    base = task_data(n, seed)
    X = with_high_cardinality(base.X, seed, n_models, n_postcodes)  # noqa: N806
    beta = np.zeros(len(DESIGN_COLUMNS))
    beta[0] = np.log(0.3)
    beta[DESIGN_SLICES["bonus_malus"]] = 1.5
    beta[DESIGN_SLICES["vehicle_brand"]] = np.linspace(-0.2, 0.2, 11)
    beta[DESIGN_SLICES["region"]] = np.linspace(0.2, -0.2, 19)
    model = MODEL_SD * sample_stream(seed, "claims", "test_model_effects").standard_normal(
        max(n_models, 1)
    )
    postcode = smooth_field(n_postcodes) if n_postcodes else np.zeros(1)
    eta = linear_predictor(X, beta)
    if n_models:
        eta += model[np.asarray(X["vehicle_model"].cat.codes, dtype=np.int64)]
    if n_postcodes:
        eta += postcode[np.asarray(X["postcode"].cat.codes, dtype=np.int64)]
    rate = np.exp(eta)
    counts = sample_stream(seed, "claims", "test_counts").poisson(base.exposure * rate)
    data = Dataset(base.policy_id, X, base.exposure, counts)
    return Simulation(data, rate, beta, model, postcode)


def fit_recording(model: Any, data: Dataset) -> list[warnings.WarningMessage]:
    """Fit `model` and return the warnings it issued."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(data)
    return list(caught)


@dataclass(frozen=True)
class Main:
    """The main data: a training part without some levels, and a held-out part."""

    simulation: Simulation
    train: Dataset
    test: Dataset
    test_rate: np.ndarray


@pytest.fixture(scope="module")
def main() -> Main:
    simulation = simulate(N_TRAIN + N_TEST, N_MODELS, N_POSTCODES)
    X = simulation.data.X  # noqa: N806
    first = np.arange(len(X)) < N_TRAIN
    unseen = np.isin(X["vehicle_model"].cat.codes, UNSEEN_MODELS) | np.isin(
        X["postcode"].cat.codes, UNSEEN_POSTCODES
    )
    return Main(
        simulation=simulation,
        train=simulation.part(first & ~unseen),
        test=simulation.part(~first),
        test_rate=simulation.rate[~first],
    )


@dataclass(frozen=True)
class Fitted:
    model: PoissonGLMM
    warnings: list[warnings.WarningMessage]


def fitted(spatial: bool, data: Dataset) -> Fitted:
    model = PoissonGLMM(spatial=spatial)
    return Fitted(model, fit_recording(model, data))


@pytest.fixture(scope="module")
def spatial_fit(main: Main) -> Fitted:
    return fitted(True, main.train)


@pytest.fixture(scope="module")
def iid_fit(main: Main) -> Fitted:
    return fitted(False, main.train)


@pytest.fixture(scope="module")
def flat_glm(main: Main) -> PoissonGLM:
    if not HAS_STATSMODELS:
        pytest.skip("needs statsmodels")
    model = PoissonGLM()
    with pytest.warns(RuntimeWarning, match=NO_CLAIMS):  # postcodes without training claims
        model.fit(main.train)
    return model


def codes_of(data: Dataset, name: str) -> np.ndarray:
    return np.asarray(data.X[name].cat.codes, dtype=np.int64)


def close(actual: np.ndarray, expected: np.ndarray, tolerance: float) -> bool:
    """Whether the arrays agree within `tolerance` relative to max(1, |expected|)."""
    scale = np.maximum(1.0, np.abs(expected))
    return bool((np.abs(actual - expected) <= tolerance * scale).all())


# --- construction and interface --------------------------------------------------------


def test_spatial_must_be_a_bool() -> None:
    assert repr(PoissonGLMM()) == "PoissonGLMM(spatial=True)"
    assert repr(PoissonGLMM(spatial=False)) == "PoissonGLMM(spatial=False)"
    assert PoissonGLMM(spatial=False).spatial is False
    for value in (1, 0, "True", np.True_, None):
        with pytest.raises(TypeError, match="spatial must be a bool"):
            PoissonGLMM(spatial=value)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        PoissonGLMM(True)  # type: ignore[misc]  # keyword only


def test_is_a_frequency_model() -> None:
    assert isinstance(PoissonGLMM(), FrequencyModel)


def test_attributes_need_a_fit() -> None:
    model = PoissonGLMM()
    for name in (
        "columns",
        "params",
        "random_effects",
        "variance_components",
        "converged",
        "n_outer",
        "n_iter",
    ):
        with pytest.raises(RuntimeError, match="not fitted yet"):
            getattr(model, name)
    with pytest.raises(RuntimeError, match="not fitted yet"):
        model.predict(task_data(2_000))
    assert not hasattr(model, "covariance")


# --- the postcode grid -----------------------------------------------------------------


@pytest.mark.parametrize("n", [200, 2000])
def test_grid_is_the_rook_graph_of_the_postcode_table(n: int) -> None:
    table = postcode_table(n)
    col, row = table["col"].to_numpy(), table["row"].to_numpy()
    distance = np.abs(col[:, None] - col[None, :]) + np.abs(row[:, None] - row[None, :])
    first, second = np.nonzero(np.triu(distance == 1))
    grid = glmm._grid(n)
    assert np.array_equal(grid.first, first)
    assert np.array_equal(grid.second, second)
    assert np.array_equal(grid.degree, (distance == 1).sum(axis=1))
    laplacian = grid.laplacian.toarray()
    assert np.array_equal(laplacian, np.diag(grid.degree) - (distance == 1))
    assert glmm._grid(n) is grid  # cached


def test_laplacian_eigenvalues_of_the_connected_disc() -> None:
    grid = glmm._grid(200)
    omega = glmm._laplacian_eigenvalues(200)
    assert omega.shape == (200,)
    assert (omega >= 0.0).all()
    assert omega[0] < 1e-10  # the constant vector, up to rounding (negative rounding is 0)
    assert omega[1] > 1e-6  # one zero eigenvalue only: the digital disc is 4-connected
    assert np.isclose(omega.sum(), grid.degree.sum())  # trace
    assert np.allclose(omega, np.maximum(linalg.eigvalsh(grid.laplacian.toarray()), 0.0))


# --- the penalty update ----------------------------------------------------------------


def test_update_of_one_penalty_follows_the_rule() -> None:
    bounds = (1e-2, 1e8)
    assert glmm._updated(10.0, 2.0, 4.0, bounds) == 5.0
    assert glmm._updated(10.0, 0.0, 4.0, bounds) == 1e8  # no information: upper bound
    assert glmm._updated(10.0, -1e-12, 4.0, bounds) == 1e8
    assert glmm._updated(10.0, 2.0, 0.0, bounds) == 1e8  # all effects 0: upper bound
    assert glmm._updated(10.0, 1e-6, 1.0, bounds) == 1e-2  # clipped below
    assert glmm._updated(10.0, 1e9, 1.0, bounds) == 1e8  # clipped above
    assert glmm._updated(10.0, 1.0, 1.0, (1.0, 1e8)) == 10.0


@pytest.mark.parametrize("spatial", [True, False])
def test_update_agrees_with_dense_traces(spatial: bool) -> None:
    # The traces of the update from the eigenvalues and the edges of the grid, against
    # the same traces from dense inverses: two computations of one formula.
    simulation = simulate(4_000, 24, 200)
    X = simulation.data.X  # noqa: N806
    design = glmm._LinearDesign((), model="M")
    columns = [
        high_cardinality_column("vehicle_model", 24),
        high_cardinality_column("postcode", 200),
    ]
    effects = (
        glmm._RandomEffect(columns[0], None),
        glmm._RandomEffect(columns[1], glmm._grid(200) if spatial else None),
    )
    blocks = [OneHotBlock(c.name, c.labels, penalised=True) for c in columns]
    problem = prepare_problem(
        design.matrix(X),
        [codes_of(simulation.data, c.name) for c in columns],
        simulation.data.claim_count,
        simulation.data.exposure,
        dense_names=design.columns,
        blocks=blocks,
        model="M",
    )
    penalties = (8.0, 15.0, 3.0) if spatial else (8.0, 15.0)
    matrices = glmm._matrices(effects, penalties)
    fit = fit_problem(problem, matrices)
    new = glmm._update(problem, fit, effects, penalties, matrices)

    inverse = hessian_inverse(problem, fit, matrices)
    rows_m, rows_p = problem.fitted_block(0), problem.fitted_block(1)
    b_m = fit.params[problem.block_columns(0)]
    b_p = fit.params[problem.block_columns(1)]
    h_mm, h_pp = inverse[rows_m, rows_m], inverse[rows_p, rows_p]
    expected = [(24 / 8.0 - np.trace(h_mm)) * 8.0 / (b_m @ b_m)]
    if spatial:
        laplacian = glmm._grid(200).laplacian.toarray()
        prior = np.linalg.inv(15.0 * laplacian + 3.0 * np.eye(200))
        expected.append(
            15.0
            * (np.trace(prior @ laplacian) - np.trace(h_pp @ laplacian))
            / (b_p @ laplacian @ b_p)
        )
        expected.append(3.0 * (np.trace(prior) - np.trace(h_pp)) / (b_p @ b_p))
    else:
        expected.append((200 / 15.0 - np.trace(h_pp)) * 15.0 / (b_p @ b_p))
    assert np.allclose(new, expected, rtol=1e-9)


# --- without high-cardinality columns --------------------------------------------------


@needs_statsmodels
def test_without_hc_columns_it_is_the_poisson_glm() -> None:
    data = task_data(20_000)
    glm = PoissonGLM()
    glm_warnings = fit_recording(glm, data)
    model = PoissonGLMM()
    model_warnings = fit_recording(model, data)
    assert len(model_warnings) == len(glm_warnings)  # both warn, or neither
    assert model.columns == glm.columns
    # Two solvers of one problem: they agree to rounding (spec §12.10: 1e-8).
    assert close(model.params.to_numpy(), glm.params.to_numpy(), 1e-8)
    assert close(np.log(model.predict(data)), np.log(glm.predict(data)), 1e-8)
    assert model.random_effects == {}
    assert model.variance_components == {}
    assert model.n_outer == 0
    assert model.converged
    assert model.n_iter > 0
    # An hc column that was not there at fit is not used at predict.
    X = with_high_cardinality(data.X, SEED, n_models=24)  # noqa: N806
    other = Dataset(data.policy_id, X, data.exposure, data.claim_count)
    assert np.array_equal(model.predict(other), model.predict(data))


# --- the fit with random effects --------------------------------------------------------


def test_attributes_of_the_fit(spatial_fit: Fitted, iid_fit: Fitted, main: Main) -> None:
    for fit in (spatial_fit, iid_fit):
        model = fit.model
        width = len(DESIGN_COLUMNS) + 10
        assert model.columns == (*DESIGN_COLUMNS, *(f"aux_{k:02d}" for k in range(1, 11)))
        assert list(model.params.index) == list(model.columns)
        effects = model.random_effects
        assert list(effects) == ["vehicle_model", "postcode"]
        assert effects["vehicle_model"].name == "vehicle_model"
        assert tuple(effects["vehicle_model"].index) == vehicle_model_catalogue(N_MODELS).labels
        assert tuple(effects["postcode"].index) == tuple(
            postcode_table(N_POSTCODES)["postcode"].astype(str)
        )
        assert all(np.isfinite(series.to_numpy()).all() for series in effects.values())
        assert len(model.params) == width
        assert model.converged
        assert 1 <= model.n_outer < glmm.MAX_UPDATES
        assert model.n_iter > model.n_outer  # an inner fit takes at least one iteration
        assert all(isinstance(value, float) for value in model.variance_components.values())
        # Returned copies: changing them changes nothing in the model.
        effects["postcode"].iloc[0] = 99.0
        assert model.random_effects["postcode"].iloc[0] != 99.0
    spatial = spatial_fit.model.variance_components
    assert list(spatial) == ["sigma_vehicle_model", "tau_postcode", "rho_postcode"]
    assert 0.0 < spatial["rho_postcode"] < 1.0
    assert list(iid_fit.model.variance_components) == ["sigma_vehicle_model", "sigma_postcode"]


def test_one_hc_column_gives_one_block(main: Main) -> None:
    train = main.train
    model = PoissonGLMM()
    model.fit(
        Dataset(
            train.policy_id,
            train.X.drop(columns="vehicle_model"),
            train.exposure,
            train.claim_count,
        )
    )
    assert list(model.random_effects) == ["postcode"]
    assert list(model.variance_components) == ["tau_postcode", "rho_postcode"]
    model = PoissonGLMM()
    model.fit(
        Dataset(
            train.policy_id, train.X.drop(columns="postcode"), train.exposure, train.claim_count
        )
    )
    assert list(model.random_effects) == ["vehicle_model"]
    assert list(model.variance_components) == ["sigma_vehicle_model"]


def test_levels_without_claims_are_shrunk_without_a_warning(
    spatial_fit: Fitted, iid_fit: Fitted, main: Main
) -> None:
    # Penalised blocks are never dropped by D-045 (spec §12.10, engine step 2), and their
    # shrunk estimates are finite, so the separation check finds nothing either.
    codes = codes_of(main.train, "postcode")
    claimed = np.bincount(codes[main.train.claim_count > 0], minlength=N_POSTCODES) > 0
    insured = np.bincount(codes, minlength=N_POSTCODES) > 0
    without = np.flatnonzero(insured & ~claimed)
    assert without.size > 0  # the main data have such postcodes
    for fit in (spatial_fit, iid_fit):
        assert fit.warnings == []
        effect = fit.model.random_effects["postcode"].to_numpy()[without]
        assert (np.abs(effect) < 1.0).all()  # shrunk, not pushed towards minus infinity
        assert (effect != 0.0).all()


def test_unseen_levels_get_their_penalised_estimates(spatial_fit: Fitted, iid_fit: Fitted) -> None:
    # A level without training policies has no data term: the stationarity condition of the
    # penalised fit gives 0 in an independent block and, in the spatial block, the shrunk
    # average of its neighbours (spec §12.10). Newton's last step solves it to rounding.
    for fit in (spatial_fit, iid_fit):
        models = fit.model.random_effects["vehicle_model"].to_numpy()
        assert (np.abs(models[list(UNSEEN_MODELS)]) < 1e-12).all()
    iid = iid_fit.model.random_effects["postcode"].to_numpy()
    assert (np.abs(iid[list(UNSEEN_POSTCODES)]) < 1e-12).all()
    model = spatial_fit.model
    effects = model.random_effects["postcode"].to_numpy()
    tau, rho = model.variance_components["tau_postcode"], model.variance_components["rho_postcode"]
    smooth, nugget = tau * rho, tau * (1.0 - rho)
    grid = glmm._grid(N_POSTCODES)
    for code in UNSEEN_POSTCODES:
        neighbours = np.concatenate(
            (grid.second[grid.first == code], grid.first[grid.second == code])
        )
        expected = smooth * effects[neighbours].sum() / (smooth * neighbours.size + nugget)
        assert abs(effects[code] - expected) < 1e-9
        assert abs(effects[code]) > 1e-3  # really borrowed from the neighbours


def test_vehicle_model_sd_is_estimated_within_20_percent(
    spatial_fit: Fitted, iid_fit: Fitted, main: Main
) -> None:
    # 120 effects with sd 0.3 and about 40 claims each: the sampling sd of the empirical sd
    # alone is 0.3 / sqrt(240), about 6 %, and the noise of the estimated effects (variance
    # about 1/40 against 0.09) adds a few per cent; 20 % (spec §12.10) is 2.5 such errors
    # (measured: 2 %).
    for fit in (spatial_fit, iid_fit):
        sigma = fit.model.variance_components["sigma_vehicle_model"]
        assert abs(sigma / MODEL_SD - 1.0) < 0.2


def test_postcode_variance_components_are_plausible(
    spatial_fit: Fitted, iid_fit: Fitted, main: Main
) -> None:
    # Loose ranges, not tuned. The independent prior estimates the spread of the postcode
    # effects around their region's: the truth's within-region sd, up to a factor 2 either
    # way. The spatial prior should see that the field is smooth (rho above one half) and,
    # on this smooth field, push lambda_n down to its lower bound (spec §12.10).
    table = postcode_table(N_POSTCODES)
    field = main.simulation.postcode_effect
    region = table["region"].cat.codes.to_numpy()
    within = field - (np.bincount(region, weights=field) / np.bincount(region))[region]
    sigma = iid_fit.model.variance_components["sigma_postcode"]
    assert 0.5 < sigma / float(np.std(within)) < 2.0
    components = spatial_fit.model.variance_components
    assert components["rho_postcode"] > 0.5
    nugget = components["tau_postcode"] * (1.0 - components["rho_postcode"])
    assert nugget == pytest.approx(glmm.NUGGET_BOUNDS[0], rel=1e-9)


def test_spatial_prior_beats_the_independent_one_on_a_smooth_field(
    spatial_fit: Fitted, iid_fit: Fitted, main: Main
) -> None:
    # On a smooth field a postcode with about 10 claims borrows from its four neighbours,
    # which cuts the error of the postcode part of the prediction well below that of
    # shrinking towards the region alone; the remaining excess (fixed part, vehicle models)
    # is the same for both. A 5 % margin on the held-out excess deviance (measured: 11 %
    # here, 11-15 % on six other seeds).
    spatial = excess_deviance(
        spatial_fit.model.predict(main.test), main.test_rate, main.test.exposure
    )
    iid = excess_deviance(iid_fit.model.predict(main.test), main.test_rate, main.test.exposure)
    assert spatial < 0.95 * iid


def parent_effects(values: pd.Series, name: str, n_levels: int) -> np.ndarray:
    """The coefficient of the parent (brand or region) of every level; 0 for the first."""
    column = high_cardinality_column(name, n_levels)
    parent = column.parent
    names = [f"{parent}[{label}]" for label in CATEGORIES[parent]]
    return np.array([values.get(label, 0.0) for label in names])[column.parents]


@needs_statsmodels
def test_shrinkage_beats_the_flat_glm(
    spatial_fit: Fitted, flat_glm: PoissonGLM, main: Main
) -> None:
    # The flat GLM estimates each level from its own claims (variance about 1 / claims);
    # the random effects shrink it towards the parent, the best linear predictor when the
    # effects are random. With sd 0.3 and 40 claims per model the expected squared error
    # falls by a fifth (to 0.09 / (0.09 + 1/40)), by more for the many rare models
    # (popularity is Zipf-like), and by far more for postcodes with about 12 claims. The
    # squared errors of the level effects must be at least 10 % lower (measured: 49 % and
    # 94 % lower), and the held-out excess must be lower too.
    model, simulation = spatial_fit.model, main.simulation
    params, flat = model.params, flat_glm.params
    true_params = pd.Series(simulation.beta, index=list(DESIGN_COLUMNS))
    for name, truth in (
        ("vehicle_model", simulation.model_effect),
        ("postcode", simulation.postcode_effect),
    ):
        labels = high_cardinality_column(name, truth.size).labels
        true_level = parent_effects(true_params, name, truth.size) + truth
        glmm_level = parent_effects(params, name, truth.size) + model.random_effects[name]
        flat_level = parent_effects(flat, name, truth.size) + np.array(
            [flat.get(f"{name}[{label}]", 0.0) for label in labels]
        )
        seen = np.bincount(codes_of(main.train, name), minlength=truth.size) > 0
        errors = {}
        for key, level in (("glmm", np.asarray(glmm_level)), ("flat", flat_level)):
            error = (level - true_level)[seen]
            errors[key] = float(np.mean((error - error.mean()) ** 2))  # up to the intercept
        assert errors["glmm"] < 0.9 * errors["flat"], (name, errors)
    test = main.test
    assert excess_deviance(model.predict(test), main.test_rate, test.exposure) < excess_deviance(
        flat_glm.predict(test), main.test_rate, test.exposure
    )


def test_fit_is_deterministic(spatial_fit: Fitted, main: Main) -> None:
    again = PoissonGLMM()
    again.fit(main.train)
    model = spatial_fit.model
    assert np.array_equal(again.params.to_numpy(), model.params.to_numpy())
    for name, series in model.random_effects.items():
        assert np.array_equal(again.random_effects[name].to_numpy(), series.to_numpy())
    assert again.variance_components == model.variance_components
    assert (again.n_outer, again.n_iter) == (model.n_outer, model.n_iter)
    assert np.array_equal(again.predict(main.test), model.predict(main.test))


def test_nugget_bound_barely_matters_on_a_smooth_field(
    spatial_fit: Fitted, main: Main, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The bound lambda_n >= 1 is active here (test above); spec §12.10 requires the Score
    # to change by less than 1e-3 when the bound is lowered to 0.1 (measured: 4.6e-4).
    monkeypatch.setattr(glmm, "NUGGET_BOUNDS", (0.1, 1e8))
    lower = PoissonGLMM()
    caught = fit_recording(lower, main.train)
    assert [w for w in caught if "did not converge" not in str(w.message)] == []
    test = main.test
    before = score(spatial_fit.model.predict(test), main.test_rate, test.exposure)
    after = score(lower.predict(test), main.test_rate, test.exposure)
    assert abs(after - before) < 1e-3


# --- warnings -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small() -> Simulation:
    """20,000 policies, 48 vehicle models and 200 postcodes."""
    return simulate(20_000, 48, 200, seed=SMALL_SEED)


def test_d045_warns_once_for_the_fixed_part(small: Simulation) -> None:
    data = small.data
    counts = data.claim_count.copy()
    brand = category_codes("vehicle_brand", data.X["vehicle_brand"])
    counts[brand == 1] = 0  # B02 loses its claims: its fixed column has no estimate
    model = PoissonGLMM()
    with pytest.warns(RuntimeWarning, match=NO_CLAIMS) as record:
        model.fit(Dataset(data.policy_id, data.X, data.exposure, counts))
    messages = [str(w.message) for w in record]
    assert len(messages) == 1, messages  # issued before the loop, not once per inner fit
    assert "'vehicle_brand[B02]'" in messages[0]
    assert "vehicle_model[" not in messages[0]  # penalised blocks are never dropped
    assert "(their covariance is NaN)" not in messages[0]
    assert record[0].filename == __file__  # attributed to the caller of fit
    assert model.n_outer > 1
    assert model.params["vehicle_brand[B02]"] == 0.0
    # The models of B02 have no kept policies: their effects are 0, the parent's effect.
    models = model.random_effects["vehicle_model"].to_numpy()
    of_b02 = high_cardinality_column("vehicle_model", 48).parents == 1
    assert (np.abs(models[of_b02]) < 1e-12).all()


def test_penalty_updates_that_do_not_converge_warn_once(
    small: Simulation, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(glmm, "MAX_UPDATES", 2)
    model = PoissonGLMM()
    with pytest.warns(RuntimeWarning, match="did not converge") as record:
        model.fit(small.data)
    assert len(record) == 1
    assert "update 2" in str(record[0].message)
    assert record[0].filename == __file__
    assert model.n_outer == 2
    assert not model.converged


def test_only_the_final_newton_fit_warns(
    small: Simulation, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One Newton iteration per fit: every inner fit stops without converging, quietly and
    # without setting converged to False; the final fit warns once. (The penalty updates
    # may not settle on such rough inner fits; their own warning is allowed.) A partial
    # adds no Python frame, so the warning is still attributed to the caller of fit.
    monkeypatch.setattr(glmm, "fit_problem", functools.partial(fit_problem, max_iterations=1))
    model = PoissonGLMM()
    caught = fit_recording(model, small.data)
    messages = [str(w.message) for w in caught]
    newton = [w for w in caught if "did not converge in 1 Newton" in str(w.message)]
    others = [message for message in messages if "Newton" not in message]
    assert len(newton) == 1, messages
    assert newton[0].filename == __file__
    assert all("the penalties still changed" in message for message in others), messages
    # The cold fit, one inner fit after each update but the last, and the final fit.
    assert model.n_iter == model.n_outer + 1
    assert not model.converged


# --- validation -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_fit(small: Simulation) -> PoissonGLMM:
    return PoissonGLMM().fit(small.data)


def replace_x(data: Dataset, X: pd.DataFrame) -> Dataset:  # noqa: N803
    return Dataset(data.policy_id, X, data.exposure, data.claim_count)


def test_predict_checks_the_hc_columns(small_fit: PoissonGLMM, small: Simulation) -> None:
    data = small.data
    X = data.X  # noqa: N806
    with pytest.raises(TypeError, match="expects an insbench Dataset"):
        small_fit.predict(X)  # type: ignore[arg-type]
    fewer = X.assign(vehicle_model=X["vehicle_model"].cat.remove_categories(["B12-002"]))
    with pytest.raises(
        ValueError, match="fitted with 48 categories of 'vehicle_model', but X has 47"
    ):
        small_fit.predict(replace_x(data, fewer))
    # Spec §13.9, rule 3 (D-127): a missing postcode no longer raises; the policy has no
    # postcode effect (b = 0), so only its prediction changes, by exactly that effect.
    missing = X.copy()
    missing.loc[3, "postcode"] = np.nan
    predicted, plain = small_fit.predict(replace_x(data, missing)), small_fit.predict(data)
    np.testing.assert_array_equal(np.delete(predicted, 3), np.delete(plain, 3))
    effect = small_fit.random_effects["postcode"][X.loc[3, "postcode"]]
    # One exp and one log of rates near 0.2: a few units in the last place (1e-16).
    assert abs(np.log(plain[3] / predicted[3]) - effect) < 1e-12
    with pytest.raises(ValueError, match="lacks the columns \\['postcode'\\]"):
        small_fit.predict(replace_x(data, X.drop(columns="postcode")))
    as_text = X.assign(postcode=X["postcode"].astype(str))
    with pytest.raises(TypeError, match="as a pandas Categorical"):
        small_fit.predict(replace_x(data, as_text))
    # Only X is read: other exposures and counts give the same prediction.
    other = Dataset(data.policy_id, X, data.exposure * 0.5, np.zeros(len(data), dtype=np.int64))
    assert np.array_equal(small_fit.predict(other), small_fit.predict(data))


def test_fit_checks_its_data(small: Simulation) -> None:
    data = small.data
    X = data.X  # noqa: N806
    with pytest.raises(TypeError, match="expects an insbench Dataset"):
        PoissonGLMM().fit(X)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one claim"):
        PoissonGLMM().fit(
            Dataset(data.policy_id, X, data.exposure, np.zeros(len(data), dtype=np.int64))
        )
    renamed = X.assign(postcode=X["postcode"].cat.rename_categories({"P00002": "Q00002"}))
    with pytest.raises(ValueError, match="category 1 is 'Q00002', expected 'P00002'"):
        PoissonGLMM().fit(replace_x(data, renamed))
    as_text = X.assign(vehicle_model=X["vehicle_model"].astype(str))
    with pytest.raises(TypeError, match="as a pandas Categorical"):
        PoissonGLMM().fit(replace_x(data, as_text))
    # Spec §13.9, rule 3 (D-127): a missing vehicle model no longer raises at fit; the policy
    # has no vehicle-model effect (tests/test_baselines_defects_lgbm_glmm.py checks the fit).
    missing = X.copy()
    missing.loc[0, "vehicle_model"] = np.nan
    model = PoissonGLMM().fit(replace_x(data, missing))
    assert bool((model.predict(replace_x(data, missing)) > 0.0).all())
    with pytest.raises(TypeError, match="string column names"):
        PoissonGLMM().fit(replace_x(data, X.rename(columns={"aux_01": 1})))


def test_fit_refuses_more_fixed_coefficients_than_policies() -> None:
    data = simulate(2_000, 24, 200, seed=SEED + 2).data
    part = Dataset(data.policy_id[:40], data.X.iloc[:40], data.exposure[:40], data.claim_count[:40])
    with pytest.raises(ValueError, match="more training policies than estimable coefficients"):
        PoissonGLMM().fit(part)


# --- dependencies and cost ------------------------------------------------------------


def test_works_without_the_optional_packages() -> None:
    code = textwrap.dedent(
        """
        import sys
        for name in ("statsmodels", "patsy", "lightgbm", "sklearn"):
            sys.modules[name] = None
        import numpy as np
        from insbench import make_task
        from insbench.baselines import PoissonGLMM
        from insbench.portfolio import sample_vehicle_models
        from insbench.rng import sample_stream
        from insbench.task import Dataset
        data = make_task(2, n_policies=5_000, dgp_seed=1, seed=1).data
        X = data.X.copy()
        X["vehicle_model"] = sample_vehicle_models(
            lambda name: sample_stream(1, "features", name), X["vehicle_brand"], 24
        )
        effect = 0.5 * sample_stream(1, "claims", "effects").standard_normal(24)
        rate = 0.2 * np.exp(effect[X["vehicle_model"].cat.codes.to_numpy()])
        counts = sample_stream(1, "claims", "counts").poisson(data.exposure * rate)
        train = Dataset(data.policy_id, X, data.exposure, counts)
        model = PoissonGLMM().fit(train)
        assert model.converged and model.predict(train).size == 5_000
        print("ok")
        """
    )
    result = subprocess.run(
        [sys.executable, "-W", "error", "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


@pytest.mark.slow
def test_runtime_at_the_level_3_size() -> None:
    # Spec §12.10: at most 15 s at 160,000 training policies, 400 models and 2000
    # postcodes (measured 9-12 s on a 2024 laptop on data like these); 30 s leaves a
    # factor 2 for slower machines and busy CI runners. The time includes the eigenvalues
    # of the grid, computed once per process (about 0.3 s at 2000 postcodes).
    simulation = simulate(200_000, 400, 2000, seed=SEED + 3)
    train = simulation.part(np.arange(200_000) < 160_000)
    glmm._laplacian_eigenvalues.cache_clear()
    start = time.perf_counter()
    model = PoissonGLMM()
    caught = fit_recording(model, train)
    seconds = time.perf_counter() - start
    assert seconds <= 30.0, seconds
    assert caught == []
    assert model.converged
