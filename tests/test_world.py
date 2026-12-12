"""Tests of insbench.world: the truth as a function of the features (spec §5)."""

import inspect
import itertools
import json
import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import insbench.components.inter as inter_module
import insbench.components.lin as lin_module
import insbench.components.nonlin as nonlin_module
import insbench.world as world_module
from insbench.components import FeatureView, WorldError
from insbench.components._numerics import MAX_CONDITION, SATURATION
from insbench.config import MAX_INTERACTIONS, Knobs, resolve_knobs
from insbench.metrics import best_constant, poisson_deviance
from insbench.portfolio import (
    CATEGORICAL_FEATURES,
    CATEGORIES,
    DESIGN_COLUMNS,
    DESIGN_SLICES,
    FEATURE_RANGE,
    FEATURES,
    NUMERIC_FEATURES,
    linear_design,
    sample_exposure,
    sample_features,
    sample_noise_features,
)
from insbench.rng import sample_stream, world_stream
from insbench.world import (
    COMPONENTS,
    LOG_CLIP,
    MIN_LAMBDA,
    MIN_N_REF,
    N_REF,
    World,
    build_world,
    reference_sample,
)

DGP_SEED = 7
TOLERANCE = 1e-9  # moments and inner products on R; rounding leaves about 1e-13


@dataclass(frozen=True)
class Case:
    """A world with its reference sample and the components evaluated on it."""

    world: World
    X: pd.DataFrame
    exposure: np.ndarray
    parts: dict[str, np.ndarray]


def make_case(level: int, overrides: dict[str, Any] | None = None, **kwargs: Any) -> Case:
    world = build_world(resolve_knobs(level, overrides), kwargs.pop("dgp_seed", DGP_SEED), **kwargs)
    frame, exposure = world.reference_sample()
    return Case(world, frame, exposure, world.components(frame))


def portfolio(seed: int, n: int, *, noise: int = 0, d: float = 1.0) -> pd.DataFrame:
    """Fresh policies from the sample streams, as a task draws them."""

    def stream(name: str) -> np.random.Generator:
        return sample_stream(seed, "features", name)

    frame = sample_features(stream, n, dependence_strength=d)
    if noise:
        aux = sample_noise_features(stream, frame, noise, dependence_strength=d)
        frame = pd.concat([frame, aux], axis=1)
    return frame


def inner(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(a * b))


def sd(a: np.ndarray) -> float:
    return math.sqrt(float(np.mean((a - np.mean(a)) ** 2)))


@pytest.fixture(scope="module")
def cases() -> dict[int, Case]:
    """The three level presets on the full reference sample of 200,000 policies."""
    return {level: make_case(level) for level in (0, 1, 2)}


@pytest.fixture(scope="module")
def rich() -> Case:
    """Every optional part switched on: steps, all eight pairs, strong dependence."""
    overrides = {
        "weights": (0.2, 0.3, 0.5),
        "n_interactions": 8,
        "step_share": 0.5,
        "dependence_strength": 2.0,
    }
    return make_case(2, overrides, n_ref=30_000)


@pytest.fixture(scope="module")
def fresh() -> pd.DataFrame:
    return portfolio(seed=3, n=20_000, noise=4)


LEVELS = (0, 1, 2)


# --- components on the reference sample ---------------------------------------------------


@pytest.mark.parametrize("level", LEVELS)
def test_components_present_are_those_with_positive_weight(
    cases: dict[int, Case], level: int
) -> None:
    case = cases[level]
    expected = [
        name
        for name, weight in zip(COMPONENTS, case.world.knobs.weights, strict=True)
        if weight > 0
    ]
    assert list(case.parts) == expected
    for name in COMPONENTS:
        assert (getattr(case.world, name) is not None) == (name in expected)
    for z in case.parts.values():
        assert z.dtype == np.float64
        assert z.shape == (N_REF,)


@pytest.mark.parametrize("level", LEVELS)
def test_components_have_mean_zero_and_unit_sd_on_reference(
    cases: dict[int, Case], level: int
) -> None:
    for name, z in cases[level].parts.items():
        assert abs(float(z.mean())) < TOLERANCE, name
        assert abs(sd(z) - 1.0) < TOLERANCE, name


@pytest.mark.parametrize("level", LEVELS)
def test_components_are_pairwise_orthogonal_on_reference(
    cases: dict[int, Case], level: int
) -> None:
    parts = cases[level].parts
    for a, b in itertools.combinations(parts, 2):
        assert abs(inner(parts[a], parts[b])) < TOLERANCE, (a, b)


def test_rich_world_is_standardised_and_orthogonal(rich: Case) -> None:
    assert list(rich.parts) == ["lin", "nonlin", "inter"]
    for name, z in rich.parts.items():
        assert abs(float(z.mean())) < TOLERANCE, name
        assert abs(sd(z) - 1.0) < TOLERANCE, name
    for a, b in itertools.combinations(rich.parts, 2):
        assert abs(inner(rich.parts[a], rich.parts[b])) < TOLERANCE, (a, b)


@pytest.mark.parametrize("level", LEVELS)
def test_sd_of_eta_is_one_on_reference(cases: dict[int, Case], level: int) -> None:
    case = cases[level]
    assert abs(case.world.sd_eta - 1.0) < TOLERANCE
    eta = case.world.eta(case.X)
    assert abs(float(eta.mean())) < TOLERANCE
    assert abs(sd(eta) - 1.0) < 1e-12


@pytest.mark.parametrize("level", LEVELS)
def test_weights_are_exact_variance_shares(cases: dict[int, Case], level: int) -> None:
    case = cases[level]
    weights = dict(zip(COMPONENTS, case.world.knobs.weights, strict=True))
    eta = sum(math.sqrt(weights[name]) * z for name, z in case.parts.items())
    variance = sd(np.asarray(eta)) ** 2
    shares = case.world.reference["variance_shares"]
    assert list(shares) == list(case.parts)
    for name, z in case.parts.items():
        share = weights[name] * sd(z) ** 2 / variance
        assert share == pytest.approx(weights[name], abs=TOLERANCE)
        assert shares[name] == pytest.approx(weights[name], abs=TOLERANCE)
    # The cross terms vanish: the variance of the sum is the sum of the variances.
    assert variance == pytest.approx(sum(weights[name] for name in case.parts), abs=TOLERANCE)


def test_nonlin_is_orthogonal_to_the_linear_design(cases: dict[int, Case], rich: Case) -> None:
    for case in (cases[1], cases[2], rich):
        design, _ = linear_design(case.X)
        scale = np.sqrt(np.mean(design * design, axis=0))
        moment = design.T.dot(case.parts["nonlin"]) / len(case.X) / scale
        assert float(np.abs(moment).max()) < TOLERANCE


def test_inter_is_orthogonal_to_design_nonlin_and_additive_basis(
    cases: dict[int, Case], rich: Case
) -> None:
    for case in (cases[2], rich):
        inter = case.world.inter
        assert inter is not None
        z = case.parts["inter"]
        design, _ = linear_design(case.X)
        basis = inter.basis(FeatureView(case.X))
        assert basis.shape[0] == len(case.X)
        block = np.column_stack([design, case.parts["nonlin"], basis])
        scale = np.sqrt(np.mean(block * block, axis=0))
        assert float(scale.min()) > 0.0
        moment = block.T.dot(z) / len(z) / scale
        assert float(np.abs(moment).max()) < TOLERANCE


def test_inter_has_no_main_effect_of_a_feature_with_few_values(rich: Case) -> None:
    # vehicle_power has at most 12 values: its basis holds every function of it, so the
    # mean of z_inter is zero for every value. The same holds for the categorical factors.
    z = rich.parts["inter"]
    assert rich.world.inter is not None
    assert "vehicle_power" in rich.world.inter.basis_features
    for name in ("vehicle_power", "vehicle_brand", "fuel", "region"):
        column = rich.X[name]
        for value in column.unique():
            mask = (column == value).to_numpy()
            assert abs(float(z[mask].sum()) / len(z)) < TOLERANCE, (name, value)


# --- saturation (D-027) -------------------------------------------------------------------


def _check_saturated(values: np.ndarray, centre: float, scale: float, what: str) -> None:
    """A saturated summand is bounded, and the stored centre and scale are its moments."""
    assert float(np.abs(values).max()) < SATURATION, what
    assert centre == pytest.approx(float(np.mean(values)), rel=0, abs=TOLERANCE), what
    assert scale == pytest.approx(sd(values), rel=TOLERANCE), what
    assert 0.0 < scale <= 1.0 + TOLERANCE, what  # tanh contracts the spread


def test_saturated_summands_are_bounded_and_standardised_on_reference(
    cases: dict[int, Case], rich: Case
) -> None:
    for case in (cases[1], cases[2], rich):
        view = FeatureView(case.X)
        nonlin = case.world.nonlin
        assert nonlin is not None
        for shape in nonlin.smooth:
            raw = shape.spline(view.t(shape.feature))
            assert shape.mean == pytest.approx(float(np.mean(raw)), rel=1e-12)
            assert shape.sd == pytest.approx(sd(raw), rel=1e-12)
            _check_saturated(shape.saturated(view), shape.centre, shape.scale, shape.feature)
            weighted = shape(view)
            assert float(np.mean(weighted)) == pytest.approx(0.0, abs=TOLERANCE)
            assert sd(weighted) == pytest.approx(shape.weight, rel=TOLERANCE)
        for step in nonlin.steps:
            levels = step.levels[step.segment(view)]
            assert step.mean == pytest.approx(float(np.mean(levels)), rel=0, abs=TOLERANCE)
            assert step.sd == pytest.approx(sd(levels), rel=TOLERANCE)
            values = step.saturated_levels()[step.segment(view)]
            _check_saturated(values, step.centre, step.scale, f"steps of {step.feature}")
    for case in (cases[2], rich):
        inter = case.world.inter
        assert inter is not None
        view = FeatureView(case.X)
        for term in inter.terms:
            product = np.ones(len(case.X))
            for name in term.features:
                if name in term.scores:
                    scores = term.scores[name][view.codes(name)]
                    assert float(np.mean(scores)) == pytest.approx(0.0, abs=TOLERANCE)
                    assert sd(scores) == pytest.approx(1.0, rel=TOLERANCE)
                    factor = SATURATION * np.tanh(scores / SATURATION)
                else:
                    t = view.t(name)
                    index = NUMERIC_FEATURES.index(name)
                    assert inter.centre[index] == pytest.approx(float(np.mean(t)), rel=1e-12)
                    assert inter.scale[index] == pytest.approx(sd(t), rel=1e-12)
                    factor = SATURATION * np.tanh((t - np.mean(t)) / sd(t) / SATURATION)
                assert float(np.abs(factor).max()) < SATURATION
                product = product * factor
            assert term.mean == pytest.approx(float(np.mean(product)), rel=0, abs=TOLERANCE)
            assert term.sd == pytest.approx(sd(product), rel=TOLERANCE)
            values = SATURATION * np.tanh((product - term.mean) / term.sd / SATURATION)
            _check_saturated(values, term.centre, term.scale, str(term.features))
            weighted = term.value(product)
            assert float(np.mean(weighted)) == pytest.approx(0.0, abs=TOLERANCE)
            assert sd(weighted) == pytest.approx(term.weight, rel=TOLERANCE)


def test_saturation_bounds_the_summands_at_the_corners_of_the_feature_box(rich: Case) -> None:
    # Far outside the bulk the summands stay bounded: each is at most
    # (SATURATION + |centre|) / scale times its weight in absolute value.
    view = FeatureView(CORNERS)
    nonlin = rich.world.nonlin
    inter = rich.world.inter
    assert nonlin is not None
    assert inter is not None
    for shape in nonlin.smooth:
        bound = shape.weight * (SATURATION + abs(shape.centre)) / shape.scale
        assert float(np.abs(shape(view)).max()) <= bound
    for step in nonlin.steps:
        bound = step.weight * (SATURATION + abs(step.centre)) / step.scale
        assert float(np.abs(step(view)).max()) <= bound
    assert np.isfinite(inter.raw(view)).all()
    bound = sum(term.weight * (SATURATION + abs(term.centre)) / term.scale for term in inter.terms)
    assert float(np.abs(inter.raw(view)).max()) <= bound


# --- intercept and scale ------------------------------------------------------------------


@pytest.mark.parametrize("level", LEVELS)
def test_beta_0_reproduces_target_freq_on_reference(cases: dict[int, Case], level: int) -> None:
    case = cases[level]
    lam = case.world.lambda_true(case.X)
    mean = float((case.exposure * lam).sum() / case.exposure.sum())
    assert mean == pytest.approx(case.world.knobs.target_freq, rel=1e-12)
    assert case.world.reference["mean_lambda_weighted"] == pytest.approx(mean, rel=1e-12)


@pytest.mark.parametrize("target_freq", [1e-6, 0.03, 2.0])
@pytest.mark.parametrize("signal_strength", [0.01, 1.2, 3.0])
@pytest.mark.parametrize("full_year_share", [0.0, 0.6])
def test_beta_0_is_exposure_weighted_for_other_knobs(
    target_freq: float, signal_strength: float, full_year_share: float
) -> None:
    overrides = {
        "target_freq": target_freq,
        "signal_strength": signal_strength,
        "full_year_share": full_year_share,
    }
    case = make_case(2, overrides, n_ref=4_000)
    lam = case.world.lambda_true(case.X)
    weighted = float((case.exposure * lam).sum() / case.exposure.sum())
    assert weighted == pytest.approx(target_freq, rel=1e-12)
    assert sd(np.log(lam)) == pytest.approx(signal_strength, rel=1e-9)
    if signal_strength >= 1.0:
        # D-021: the calibration is exposure weighted, the plain mean is another number.
        assert abs(float(lam.mean()) / target_freq - 1.0) > 1e-6


@pytest.mark.parametrize("level", LEVELS)
def test_log_lambda_has_sd_signal_strength_on_reference(cases: dict[int, Case], level: int) -> None:
    case = cases[level]
    log_lam = np.log(case.world.lambda_true(case.X))
    signal = case.world.knobs.signal_strength
    assert sd(log_lam) == pytest.approx(signal, rel=1e-9)
    eta = case.world.eta(case.X)
    np.testing.assert_allclose(log_lam, case.world.beta_0 + signal * eta, rtol=0, atol=1e-12)


# --- what the world does not depend on ----------------------------------------------------


def test_build_world_takes_no_sample_arguments() -> None:
    # Invariant 3: dgp_seed chooses the world, seed chooses the sample.
    assert list(inspect.signature(build_world).parameters) == ["knobs", "dgp_seed", "n_ref"]
    assert not hasattr(world_module, "sample_stream")
    for module in (lin_module, nonlin_module, inter_module):
        assert not hasattr(module, "sample_stream")


def test_world_ignores_the_knobs_of_the_sample(cases: dict[int, Case], fresh: pd.DataFrame) -> None:
    base = cases[2].world
    other = build_world(resolve_knobs(2, {"frailty_var": 0.0, "n_noise_features": 37}), DGP_SEED)
    assert other.to_dict()["components"] == base.to_dict()["components"]
    assert (other.beta_0, other.sd_eta) == (base.beta_0, base.sd_eta)
    np.testing.assert_array_equal(other.lambda_true(fresh), base.lambda_true(fresh))


def test_lambda_does_not_depend_on_portfolio_size_or_seed(cases: dict[int, Case]) -> None:
    world = cases[2].world
    large = portfolio(seed=11, n=5_000)
    small = portfolio(seed=11, n=700)
    pd.testing.assert_frame_equal(large.head(700), small)
    np.testing.assert_allclose(
        world.lambda_true(large)[:700], world.lambda_true(small), rtol=1e-13, atol=0
    )
    # The world is not changed by evaluating it, whatever the sample was.
    assert build_world(world.knobs, DGP_SEED) == world


@pytest.mark.parametrize("level", LEVELS)
def test_rows_are_evaluated_independently(
    cases: dict[int, Case], fresh: pd.DataFrame, level: int
) -> None:
    world = cases[level].world
    lam = world.lambda_true(fresh)
    order = np.argsort(world_stream(1, "ref", "test_shuffle").random(len(fresh)))
    shuffled = fresh.iloc[order].reset_index(drop=True)
    np.testing.assert_allclose(world.lambda_true(shuffled), lam[order], rtol=1e-13, atol=0)
    single = fresh.iloc[[123]]
    np.testing.assert_allclose(world.lambda_true(single), lam[[123]], rtol=1e-13, atol=0)


@pytest.mark.parametrize("level", LEVELS)
def test_extra_columns_do_not_affect_lambda(
    cases: dict[int, Case], fresh: pd.DataFrame, level: int
) -> None:
    world = cases[level].world
    assert [name for name in fresh.columns if name.startswith("aux_")]
    lam = world.lambda_true(fresh)
    needed = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
    np.testing.assert_array_equal(world.lambda_true(fresh[needed]), lam)
    np.testing.assert_array_equal(world.lambda_true(fresh[needed[::-1]]), lam)
    changed = fresh.copy()
    changed["area"] = changed["area"].cat.rename_categories(lambda label: label.lower())
    for name in changed.columns:
        if name.startswith("aux_"):
            changed[name] = -3.0 * changed[name] + 1.0
    changed["lambda_true"] = 123.0
    np.testing.assert_array_equal(world.lambda_true(changed), lam)


def test_lambda_accepts_plain_labels_and_integer_or_float_columns(
    cases: dict[int, Case], fresh: pd.DataFrame
) -> None:
    world = cases[2].world
    head = fresh.head(500)
    plain = head.copy()
    for name in CATEGORICAL_FEATURES:
        plain[name] = plain[name].astype(object)
    for name in ("driver_age", "bonus_malus"):
        plain[name] = plain[name].astype(np.float64)
    plain.index = pd.RangeIndex(1_000, 1_500)
    np.testing.assert_array_equal(world.lambda_true(plain), world.lambda_true(head))


def test_lambda_of_an_empty_frame_is_empty(cases: dict[int, Case], fresh: pd.DataFrame) -> None:
    for case in cases.values():
        lam = case.world.lambda_true(fresh.head(0))
        assert lam.shape == (0,)
        assert lam.dtype == np.float64


@pytest.mark.parametrize("level", LEVELS)
def test_lambda_is_finite_positive_float64(
    cases: dict[int, Case], fresh: pd.DataFrame, level: int
) -> None:
    lam = cases[level].world.lambda_true(fresh)
    assert lam.dtype == np.float64
    assert lam.shape == (len(fresh),)
    assert np.isfinite(lam).all()
    assert (lam > 0).all()


# --- level 0 and the linear coefficients --------------------------------------------------


def test_level_0_is_exactly_log_linear_on_fresh_policies(
    cases: dict[int, Case], fresh: pd.DataFrame
) -> None:
    world = cases[0].world
    design, columns = linear_design(fresh)
    assert columns == DESIGN_COLUMNS
    coefficients = world.linear_coefficients()
    assert coefficients.shape == (len(DESIGN_COLUMNS),)
    np.testing.assert_allclose(
        np.log(world.lambda_true(fresh)), design.dot(coefficients), rtol=0, atol=1e-10
    )


def test_level_0_coefficients_carry_the_plausible_signs(cases: dict[int, Case]) -> None:
    coefficients = cases[0].world.linear_coefficients()
    signs = {"driver_age": -1, "licence_years": -1, "bonus_malus": 1}
    signs |= {"vehicle_age": -1, "vehicle_power": 1, "density": 1}
    for name, sign in signs.items():
        assert coefficients[DESIGN_SLICES[name].start] * sign > 0, name


@pytest.mark.parametrize("level", [1, 2])
def test_linear_coefficients_split_off_the_linear_part(
    cases: dict[int, Case], fresh: pd.DataFrame, level: int
) -> None:
    world = cases[level].world
    knobs = world.knobs
    parts = world.components(fresh)
    rest = np.zeros(len(fresh))
    for name in ("nonlin", "inter"):
        if name in parts:
            weight = dict(zip(COMPONENTS, knobs.weights, strict=True))[name]
            rest += math.sqrt(weight) * parts[name]
    expected = linear_design(fresh)[0].dot(world.linear_coefficients())
    expected += knobs.signal_strength / world.sd_eta * rest
    np.testing.assert_allclose(np.log(world.lambda_true(fresh)), expected, rtol=0, atol=1e-10)


def test_linear_coefficients_without_a_lin_component_are_the_intercept() -> None:
    world = build_world(resolve_knobs(1, {"weights": (0.0, 1.0, 0.0)}), DGP_SEED, n_ref=4_000)
    coefficients = world.linear_coefficients()
    assert coefficients[0] == world.beta_0
    assert not coefficients[1:].any()


@pytest.mark.parametrize(
    "overrides",
    [
        {"step_share": 0.7},
        {"n_interactions": 5},
        {"n_interactions": 4, "interaction_order": 3},
        {"step_share": 1.0, "n_interactions": 8, "frailty_var": 2.0, "n_noise_features": 9},
    ],
)
def test_level_0_world_ignores_the_knobs_of_absent_components(
    cases: dict[int, Case], fresh: pd.DataFrame, overrides: dict[str, Any]
) -> None:
    base = cases[0].world
    other = build_world(resolve_knobs(0, overrides), DGP_SEED)
    assert other.nonlin is None
    assert other.inter is None
    assert other.to_dict()["components"] == base.to_dict()["components"]
    assert (other.beta_0, other.sd_eta) == (base.beta_0, base.sd_eta)
    np.testing.assert_array_equal(other.lambda_true(fresh), base.lambda_true(fresh))


def test_level_1_world_ignores_the_interaction_knobs(
    cases: dict[int, Case], fresh: pd.DataFrame
) -> None:
    base = cases[1].world
    other = build_world(resolve_knobs(1, {"n_interactions": 3, "interaction_order": 3}), DGP_SEED)
    assert other.to_dict()["components"] == base.to_dict()["components"]
    np.testing.assert_array_equal(other.lambda_true(fresh), base.lambda_true(fresh))


# --- determinism and serialisation --------------------------------------------------------


@pytest.mark.parametrize("level", LEVELS)
def test_two_builds_are_identical(cases: dict[int, Case], fresh: pd.DataFrame, level: int) -> None:
    first = cases[level].world
    second = build_world(resolve_knobs(level), DGP_SEED)
    assert second == first
    assert second.to_dict() == first.to_dict()
    np.testing.assert_array_equal(second.lambda_true(fresh), first.lambda_true(fresh))


def test_worlds_differ_between_dgp_seeds(cases: dict[int, Case], fresh: pd.DataFrame) -> None:
    for level in LEVELS:
        other = build_world(resolve_knobs(level), DGP_SEED + 1, n_ref=20_000)
        correlation = np.corrcoef(
            np.log(other.lambda_true(fresh)), np.log(cases[level].world.lambda_true(fresh))
        )[0, 1]
        assert correlation < 0.98


@pytest.mark.parametrize("level", LEVELS)
def test_round_trip_through_a_dict_and_through_json(
    cases: dict[int, Case], fresh: pd.DataFrame, level: int
) -> None:
    world = cases[level].world
    lam = world.lambda_true(fresh)
    description = world.to_dict()
    text = json.dumps(description, allow_nan=False)
    for clone in (World.from_dict(description), World.from_dict(json.loads(text))):
        assert clone == world
        assert clone.to_dict() == description
        np.testing.assert_array_equal(clone.lambda_true(fresh), lam)
        for name, z in clone.components(fresh).items():
            np.testing.assert_array_equal(z, world.components(fresh)[name])


def test_round_trip_of_the_rich_world(rich: Case, fresh: pd.DataFrame) -> None:
    text = json.dumps(rich.world.to_dict(), allow_nan=False)
    clone = World.from_dict(json.loads(text))
    assert clone == rich.world
    np.testing.assert_array_equal(clone.lambda_true(fresh), rich.world.lambda_true(fresh))
    np.testing.assert_array_equal(clone.linear_coefficients(), rich.world.linear_coefficients())


def test_description_is_plain_json_data(rich: Case) -> None:
    def check(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                assert type(key) is str
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
        else:
            assert value is None or type(value) in (str, int, float, bool), type(value)
            if type(value) is float:
                assert math.isfinite(value)

    description = rich.world.to_dict()
    check(description)
    assert list(description) == [
        "dgp_seed",
        "n_ref",
        "knobs",
        "sd_eta",
        "beta_0",
        "log_clip",
        "components",
        "linear_coefficients",
        "reference",
    ]
    assert list(description["components"]) == list(COMPONENTS)
    assert list(description["linear_coefficients"]) == list(DESIGN_COLUMNS)
    assert description["knobs"] == rich.world.knobs.to_dict()


def test_description_of_level_0_is_enough_to_recompute_lambda(
    cases: dict[int, Case], fresh: pd.DataFrame
) -> None:
    # An independent evaluation of spec §5.2 and §5.5 from the card alone.
    world = cases[0].world
    card = json.loads(json.dumps(world.to_dict()))
    lin = card["components"]["lin"]
    raw = np.zeros(len(fresh))
    for name, entry in lin["numeric"].items():
        values = fresh[name].to_numpy(dtype=np.float64)
        if name == "bonus_malus":
            values = np.log(values / 100.0)
        elif name == "density":
            values = np.log(values)
        raw += entry["coefficient"] * (values - entry["centre"]) / entry["scale"]
    for name, effects in lin["levels"].items():
        raw += fresh[name].astype(object).map(effects).to_numpy(dtype=np.float64)
    z = (raw - lin["mean"]) / lin["sd"]
    log_lam = card["beta_0"] + card["knobs"]["signal_strength"] * z / card["sd_eta"]
    np.testing.assert_allclose(np.log(world.lambda_true(fresh)), log_lam, rtol=0, atol=1e-10)


def test_worlds_are_immutable_and_compare_by_description(cases: dict[int, Case]) -> None:
    world = cases[1].world
    with pytest.raises(AttributeError):
        world.beta_0 = 0.0  # type: ignore[misc]
    with pytest.raises(TypeError):
        world.reference["n"] = 1  # type: ignore[index]
    assert world != replace(world, beta_0=world.beta_0 + 1.0)
    assert world != "world"
    assert world.nonlin is not None
    with pytest.raises(ValueError, match="read-only"):
        world.nonlin.smooth_fit[0] = 1.0


def test_reference_summary_is_frozen_at_every_depth(cases: dict[int, Case]) -> None:
    world = cases[1].world
    description = world.to_dict()
    text = json.dumps(description)
    source = json.loads(text)
    rebuilt = World.from_dict(source)
    # Neither the caller's mapping nor the nested mappings of the summary reach the world.
    source["reference"]["lambda_quantiles"]["0.5"] = -1.0
    source["reference"]["variance_shares"]["lin"] = 99.0
    source["reference"]["n"] = 1
    with pytest.raises(TypeError):
        rebuilt.reference["lambda_quantiles"]["0.5"] = -1.0  # type: ignore[index]
    with pytest.raises(TypeError):
        rebuilt.reference["variance_shares"]["lin"] = 99.0  # type: ignore[index]
    assert rebuilt == world
    assert (
        rebuilt.reference["lambda_quantiles"]["0.5"] == world.reference["lambda_quantiles"]["0.5"]
    )
    # to_dict hands out plain, independent dicts and the JSON text is unchanged.
    handed_out = rebuilt.to_dict()
    assert type(handed_out["reference"]["variance_shares"]) is dict
    handed_out["reference"]["variance_shares"]["lin"] = 99.0
    assert json.dumps(rebuilt.to_dict()) == text
    with pytest.raises(TypeError, match="reference must be a mapping"):
        replace(world, reference=[("n", 1)])


# --- interaction terms are prefix-stable --------------------------------------------------


def test_raising_n_interactions_keeps_earlier_terms_and_their_parameters() -> None:
    for order in (2, 3):
        largest = MAX_INTERACTIONS[order]
        terms = []
        for count in range(1, largest + 1):
            overrides = {"n_interactions": count, "interaction_order": order}
            world = build_world(resolve_knobs(2, overrides), DGP_SEED, n_ref=10_000)
            assert world.inter is not None
            assert len(world.inter.terms) == count
            terms.append([term.to_dict() for term in world.inter.terms])
        for count in range(1, largest):
            assert terms[count][:count] == terms[count - 1]
        positions = [term["index"] for term in terms[-1]]
        assert sorted(positions) == list(range(1, largest + 1))


# --- streams (spec §2, D-024) -------------------------------------------------------------


class _Spy:
    """A generator that records which methods are called and how many numbers they return."""

    def __init__(self, generator: np.random.Generator, name: str, calls: list[Any]) -> None:
        self._generator = generator
        self._name = name
        self._calls = calls

    def __getattr__(self, method: str) -> Any:
        target = getattr(self._generator, method)

        def call(*args: Any, **kwargs: Any) -> Any:
            out = target(*args, **kwargs)
            self._calls.append((self._name, method, int(np.size(out))))
            return out

        return call


@pytest.fixture
def stream_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, int]]:
    calls: list[tuple[str, str, int]] = []

    def spy(dgp_seed: int, root: str, *sub: str) -> Any:
        return _Spy(world_stream(dgp_seed, root, *sub), "/".join((root, *sub)), calls)

    for module in (world_module, lin_module, nonlin_module, inter_module):
        monkeypatch.setattr(module, "world_stream", spy)
    return calls


REF_STREAMS = {f"ref/{name}" for name in FEATURES if name != "area"} | {
    "ref/exposure/full",
    "ref/exposure/partial",
}
LIN_STREAMS = {f"lin/{name}" for name in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)}
SMOOTH_STREAMS = {f"nonlin/{name}" for name in nonlin_module.SMOOTH_FEATURES}
STEP_STREAMS = {f"nonlin/steps_{name}" for name in nonlin_module.STEP_FEATURES}


def _roots(calls: list[tuple[str, str, int]]) -> set[str]:
    return {name for name, _, _ in calls}


def test_spied_streams_do_not_change_the_world(
    stream_calls: list[tuple[str, str, int]], cases: dict[int, Case]
) -> None:
    assert build_world(resolve_knobs(2), DGP_SEED) == cases[2].world
    assert stream_calls


def test_level_0_uses_only_the_reference_and_lin_streams(
    stream_calls: list[tuple[str, str, int]],
) -> None:
    build_world(resolve_knobs(0, {"step_share": 0.5, "n_interactions": 4}), 5, n_ref=2_000)
    assert _roots(stream_calls) == REF_STREAMS | LIN_STREAMS


def test_level_1_uses_no_step_and_no_interaction_streams(
    stream_calls: list[tuple[str, str, int]],
) -> None:
    build_world(resolve_knobs(1, {"n_interactions": 4}), 5, n_ref=2_000)
    assert _roots(stream_calls) == REF_STREAMS | LIN_STREAMS | SMOOTH_STREAMS


def test_level_2_uses_the_documented_streams_in_the_documented_order(
    stream_calls: list[tuple[str, str, int]],
) -> None:
    world = build_world(resolve_knobs(2), 5, n_ref=2_000)
    assert world.inter is not None
    terms = {f"inter/term_{number:02d}" for number in (1, 2, 3)}
    assert (
        _roots(stream_calls)
        == REF_STREAMS | LIN_STREAMS | SMOOTH_STREAMS | STEP_STREAMS | {"inter/pairs"} | terms
    )
    by_stream: dict[str, list[tuple[str, int]]] = {}
    for name, method, size in stream_calls:
        by_stream.setdefault(name, []).append((method, size))
    for name in REF_STREAMS:
        assert len(by_stream[name]) == 1, name
        assert by_stream[name][0][1] == 2_000, name
    for name in NUMERIC_FEATURES:
        assert by_stream[f"lin/{name}"] == [("uniform", 1)]
    for name in CATEGORICAL_FEATURES:
        assert by_stream[f"lin/{name}"] == [("standard_normal", len(CATEGORIES[name]))]
    for name in nonlin_module.SMOOTH_FEATURES:
        assert by_stream[f"nonlin/{name}"] == [
            ("random", 6),
            ("standard_normal", 10),
            ("uniform", 1),
        ]
    for name in nonlin_module.STEP_FEATURES:
        assert by_stream[f"nonlin/steps_{name}"] == [
            ("random", 2),
            ("standard_normal", 3),
            ("uniform", 1),
        ]
    assert by_stream["inter/pairs"] == [("random", 8)]
    for number, term in enumerate(world.inter.terms, start=1):
        expected = [("uniform", 1)]
        expected += [
            ("standard_normal", len(CATEGORIES[name]))
            for name in term.features
            if name in CATEGORIES
        ]
        assert by_stream[f"inter/term_{number:02d}"] == expected


def test_zero_weight_components_use_no_streams(stream_calls: list[tuple[str, str, int]]) -> None:
    overrides = {"weights": (0.0, 0.0, 1.0), "n_interactions": 2, "interaction_order": 3}
    world = build_world(resolve_knobs(2, overrides), 5, n_ref=2_000)
    assert (world.lin, world.nonlin) == (None, None)
    assert _roots(stream_calls) == REF_STREAMS | {
        "inter/triples",
        "inter/term_01",
        "inter/term_02",
    }
    stream_calls.clear()
    world = build_world(resolve_knobs(2, {"weights": (0.0, 1.0, 0.0)}), 5, n_ref=2_000)
    assert (world.lin, world.inter) == (None, None)
    assert _roots(stream_calls) == REF_STREAMS | SMOOTH_STREAMS | STEP_STREAMS


def test_evaluating_a_world_draws_nothing(
    cases: dict[int, Case], fresh: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the truth must not draw random numbers")

    for module in (world_module, lin_module, nonlin_module, inter_module):
        monkeypatch.setattr(module, "world_stream", forbidden)
    for case in cases.values():
        case.world.lambda_true(fresh.head(100))
        case.world.linear_coefficients()
        World.from_dict(case.world.to_dict())


# --- rank and conditioning ----------------------------------------------------------------

CONDITION_GUARD = 100.0  # observed: at most 23 on 200,000 policies, 12 for the linear design

SETTINGS: dict[str, dict[str, Any]] = {
    "level 2": {},
    "all pairs": {"n_interactions": 8, "step_share": 0.5},
    "all triples": {"n_interactions": 4, "interaction_order": 3},
    "no dependence": {"n_interactions": 8, "dependence_strength": 0.0},
    "strong dependence": {"n_interactions": 8, "dependence_strength": 2.0},
    "steps only": {"n_interactions": 8, "step_share": 1.0},
    "inter only": {"n_interactions": 8, "weights": (0.0, 0.0, 1.0)},
    "all full years": {"n_interactions": 8, "full_year_share": 1.0},
}


def _conditions(world: World) -> list[float]:
    values = []
    if world.nonlin is not None:
        values.append(world.nonlin.condition)
        values.extend(shape.condition for shape in world.nonlin.smooth)
    if world.inter is not None:
        values.append(world.inter.condition)
    return values


@pytest.mark.parametrize("label", list(SETTINGS))
@pytest.mark.parametrize("dgp_seed", [0, 1])
def test_designs_are_full_rank_and_well_conditioned(label: str, dgp_seed: int) -> None:
    # A rank-deficient or ill-conditioned design raises WorldError: there is no truncation.
    case = make_case(2, SETTINGS[label], dgp_seed=dgp_seed, n_ref=20_000)
    conditions = _conditions(case.world)
    assert conditions
    assert all(1.0 <= value < CONDITION_GUARD for value in conditions), conditions
    assert CONDITION_GUARD < MAX_CONDITION
    for name, z in case.parts.items():
        assert abs(float(z.mean())) < TOLERANCE, name
        assert abs(sd(z) - 1.0) < TOLERANCE, name
    for a, b in itertools.combinations(case.parts, 2):
        assert abs(inner(case.parts[a], case.parts[b])) < TOLERANCE, (a, b)


def _standardised_condition(columns: np.ndarray) -> float:
    centred = columns - columns.mean(axis=0)
    centred /= np.sqrt(np.mean(centred * centred, axis=0))
    return float(np.linalg.cond(np.column_stack([np.ones(len(centred)), centred])))


def test_reported_condition_numbers_are_those_of_the_designs(rich: Case) -> None:
    world = rich.world
    assert world.nonlin is not None
    assert world.inter is not None
    design = linear_design(rich.X)[0]
    assert np.linalg.matrix_rank(design) == design.shape[1]
    assert world.nonlin.condition == pytest.approx(_standardised_condition(design[:, 1:]), rel=1e-8)
    # The additive design: the linear design without t_j of the features that have a basis,
    # plus every basis function but one per feature. Which one is left out does not change
    # the column space; the condition number is that of the columns the builder kept.
    covered = world.inter.basis_features
    keep = [index for index, name in enumerate(DESIGN_COLUMNS) if index > 0 and name not in covered]
    blocks = [design[:, keep]]
    view = FeatureView(rich.X)
    start = 0
    basis = world.inter.basis(view)
    for spline in world.inter.splines:
        size = len(spline.coef)
        block = basis[:, start : start + size]
        np.testing.assert_allclose(block.sum(axis=1), 1.0, rtol=0, atol=1e-12)
        dropped = int(np.argmax(block.sum(axis=0)))
        blocks.append(np.delete(block, dropped, axis=1))
        start += size
    additive = np.column_stack(blocks)
    full = np.column_stack([np.ones(len(additive)), additive])
    assert np.linalg.matrix_rank(full) == full.shape[1]
    assert world.inter.condition == pytest.approx(_standardised_condition(additive), rel=1e-8)


# --- every valid knob setting gives a finite, positive frequency ---------------------------


def _corner_policies() -> pd.DataFrame:
    """Every corner of the box of valid numeric values, with all levels represented."""
    corners = np.array(list(itertools.product(*(FEATURE_RANGE[name] for name in NUMERIC_FEATURES))))
    frame = pd.DataFrame(corners, columns=list(NUMERIC_FEATURES))
    for name in CATEGORICAL_FEATURES:
        levels = CATEGORIES[name]
        frame[name] = [levels[index % len(levels)] for index in range(len(frame))]
    return frame


CORNERS = _corner_policies()
SMALL_PORTFOLIO = portfolio(seed=5, n=2_000)


@st.composite
def knob_overrides(draw: st.DrawFn) -> dict[str, Any]:
    shares = st.floats(0.0, 1.0, allow_nan=False)
    kind = draw(st.sampled_from(["lin", "nonlin", "inter", "no inter", "no lin", "all"]))
    a, b = draw(shares), draw(shares)
    if kind == "lin":
        weights = (1.0, 0.0, 0.0)
    elif kind == "nonlin":
        weights = (0.0, 1.0, 0.0)
    elif kind == "inter":
        weights = (0.0, 0.0, 1.0)
    elif kind == "no inter":
        weights = (a, 1.0 - a, 0.0)
    elif kind == "no lin":
        weights = (0.0, a, 1.0 - a)
    else:
        weights = (a * b, a * (1.0 - b), 1.0 - a)
    order = draw(st.sampled_from([2, 3]))
    lowest = 1 if weights[2] > 0.0 else 0
    edge = st.sampled_from([0.0, 1.0])
    return {
        "target_freq": draw(st.sampled_from([1e-300, 1e-6, 0.1, 2.0]) | st.floats(1e-4, 2.0)),
        "signal_strength": draw(st.sampled_from([1e-6, 0.6, 3.0]) | st.floats(0.01, 3.0)),
        "weights": weights,
        "n_interactions": draw(st.integers(lowest, MAX_INTERACTIONS[order])),
        "interaction_order": order,
        "step_share": draw(edge | shares),
        "dependence_strength": draw(st.sampled_from([0.0, 2.0]) | st.floats(0.0, 2.0)),
        "full_year_share": draw(edge | shares),
    }


@settings(max_examples=60)
@given(overrides=knob_overrides(), dgp_seed=st.integers(0, 2**128 - 1))
def test_lambda_is_finite_and_positive_for_every_valid_knob_setting(
    overrides: dict[str, Any], dgp_seed: int
) -> None:
    knobs = resolve_knobs(2, overrides)
    world = build_world(knobs, dgp_seed, n_ref=2_000)
    frame, exposure = world.reference_sample()
    with np.errstate(all="raise"):
        on_reference = world.lambda_true(frame)
        elsewhere = [world.lambda_true(CORNERS), world.lambda_true(SMALL_PORTFOLIO)]
    for lam in (on_reference, *elsewhere):
        assert np.isfinite(lam).all()
        assert (lam >= MIN_LAMBDA).all()
    assert math.isfinite(world.beta_0)
    assert abs(world.sd_eta - 1.0) < TOLERANCE
    assert all(value < MAX_CONDITION for value in _conditions(world))
    if knobs.target_freq >= 1e-6:
        weighted = float((exposure * on_reference).sum() / exposure.sum())
        assert weighted == pytest.approx(knobs.target_freq, rel=1e-12)
    for name, weight in zip(COMPONENTS, knobs.weights, strict=True):
        assert (getattr(world, name) is not None) == (weight > 0.0)
    assert World.from_dict(json.loads(json.dumps(world.to_dict()))) == world


def test_overflow_guard_bounds_log_lambda_at_impossible_policies() -> None:
    # With the largest signal the corners of the feature box are tens of standard deviations
    # away; the frequency there is huge but finite, and never beyond the clip.
    overrides = {"signal_strength": 3.0, "weights": (0.0, 0.0, 1.0), "n_interactions": 4}
    world = build_world(resolve_knobs(2, overrides | {"interaction_order": 3}), 3, n_ref=2_000)
    lam = world.lambda_true(CORNERS)
    assert np.isfinite(lam).all()
    assert (lam > 0).all()
    assert float(np.abs(np.log(lam) - world.beta_0).max()) <= LOG_CLIP
    assert world.reference["n_clipped"] == 0


def test_frequency_guards() -> None:
    scaled = np.array([-1e6, -LOG_CLIP, 0.0, LOG_CLIP, 1e6, np.inf, -np.inf])
    with np.errstate(all="raise"):
        lam = world_module._frequency(0.0, scaled)
        floor = world_module._frequency(-700.0, scaled)
    np.testing.assert_array_equal(lam[[0, 4, 5, 6]], lam[[1, 3, 3, 1]])
    assert lam[2] == 1.0
    assert lam[3] == math.exp(LOG_CLIP)
    assert np.isfinite(floor).all()
    assert floor[0] == MIN_LAMBDA
    assert np.finfo(np.float64).tiny == MIN_LAMBDA
    assert LOG_CLIP == 300.0


def test_floor_keeps_lambda_positive_for_a_vanishing_target_freq() -> None:
    overrides = {
        "target_freq": 1e-300,
        "signal_strength": 3.0,
        "weights": (0.0, 0.0, 1.0),
        "n_interactions": 3,
        "interaction_order": 3,
    }
    with np.errstate(all="raise"):
        world = build_world(resolve_knobs(2, overrides), 3, n_ref=2_000)
        frame, exposure = world.reference_sample()
        lam = world.lambda_true(frame)
    assert (lam >= MIN_LAMBDA).all()
    assert (lam == MIN_LAMBDA).any()  # the floor is active in this world
    assert np.isfinite(lam).all()
    weighted = float((exposure * lam).sum() / exposure.sum())
    assert weighted == pytest.approx(1e-300, rel=1e-6)


# --- the reference sample and its summary -------------------------------------------------


def test_reference_sample_is_the_portfolio_sampler_on_world_streams() -> None:
    knobs = resolve_knobs(2, {"dependence_strength": 0.7, "full_year_share": 0.4})
    frame, exposure = reference_sample(knobs, 11, n_ref=3_000)
    assert list(frame.columns) == list(FEATURES)  # no noise features
    expected = sample_features(
        lambda name: world_stream(11, "ref", name), 3_000, dependence_strength=0.7
    )
    pd.testing.assert_frame_equal(frame, expected)
    np.testing.assert_array_equal(
        exposure,
        sample_exposure(
            lambda name: world_stream(11, "ref", "exposure", name), 3_000, full_year_share=0.4
        ),
    )
    shorter, shorter_exposure = reference_sample(knobs, 11, n_ref=1_000)
    pd.testing.assert_frame_equal(shorter, frame.head(1_000))
    np.testing.assert_array_equal(shorter_exposure, exposure[:1_000])


def test_reference_sample_depends_only_on_dgp_seed_and_the_feature_knobs() -> None:
    base, exposure = reference_sample(resolve_knobs(0), 11, n_ref=2_000)
    other_level = {"n_noise_features": 5, "frailty_var": 1.0, "target_freq": 0.3}
    same, same_exposure = reference_sample(resolve_knobs(2, other_level), 11, n_ref=2_000)
    pd.testing.assert_frame_equal(same, base)
    np.testing.assert_array_equal(same_exposure, exposure)
    other_seed, _ = reference_sample(resolve_knobs(0), 12, n_ref=2_000)
    assert not other_seed["driver_age"].equals(base["driver_age"])
    dependent, _ = reference_sample(resolve_knobs(0, {"dependence_strength": 0.5}), 11, n_ref=2_000)
    assert not dependent["bonus_malus"].equals(base["bonus_malus"])
    _, full = reference_sample(resolve_knobs(0, {"full_year_share": 1.0}), 11, n_ref=2_000)
    assert (full == 1.0).all()


def test_reference_sample_differs_from_the_portfolio_with_the_same_seed() -> None:
    # World and sample streams are separate domains even when dgp_seed == seed.
    frame, _ = reference_sample(resolve_knobs(0), 4, n_ref=2_000)
    assert not frame["driver_age"].equals(portfolio(seed=4, n=2_000)["driver_age"])


def test_world_reference_sample_is_the_one_it_was_built_on(cases: dict[int, Case]) -> None:
    case = cases[1]
    assert case.world.n_ref == N_REF == 200_000
    frame, exposure = reference_sample(case.world.knobs, DGP_SEED)
    pd.testing.assert_frame_equal(frame, case.X)
    np.testing.assert_array_equal(exposure, case.exposure)


@pytest.mark.parametrize("level", LEVELS)
def test_reference_summary(cases: dict[int, Case], level: int) -> None:
    case = cases[level]
    knobs = case.world.knobs
    summary = case.world.reference
    lam = case.world.lambda_true(case.X)
    expected = case.exposure * lam
    assert list(summary) == [
        "n",
        "total_exposure",
        "mean_exposure",
        "mean_lambda_weighted",
        "mean_lambda",
        "sd_log_lambda",
        "min_lambda",
        "max_lambda",
        "lambda_quantiles",
        "expected_claim_share",
        "largest_policy_share",
        "variance_shares",
        "n_clipped",
    ]
    assert summary["n"] == N_REF
    assert summary["total_exposure"] == pytest.approx(float(case.exposure.sum()), rel=1e-12)
    assert summary["mean_exposure"] == pytest.approx(float(case.exposure.mean()), rel=1e-12)
    assert summary["mean_lambda_weighted"] == pytest.approx(knobs.target_freq, rel=1e-12)
    assert summary["mean_lambda"] == pytest.approx(float(lam.mean()), rel=1e-12)
    assert summary["sd_log_lambda"] == pytest.approx(knobs.signal_strength, rel=1e-9)
    assert summary["min_lambda"] == pytest.approx(float(lam.min()), rel=1e-12)
    assert summary["max_lambda"] == pytest.approx(float(lam.max()), rel=1e-12)
    assert list(summary["lambda_quantiles"]) == ["0.01", "0.25", "0.5", "0.75", "0.99"]
    assert summary["lambda_quantiles"]["0.5"] == pytest.approx(float(np.median(lam)), rel=1e-12)
    phi = knobs.frailty_var
    claim_share = 1.0 - float(np.mean((1.0 + phi * expected) ** (-1.0 / phi)))
    assert summary["expected_claim_share"] == pytest.approx(claim_share, rel=1e-12)
    assert 0.0 < summary["expected_claim_share"] < knobs.target_freq
    assert summary["largest_policy_share"] == pytest.approx(
        float(expected.max() / expected.sum()), rel=1e-12
    )
    assert summary["n_clipped"] == 0


@pytest.mark.parametrize("phi", [0.0, 5e-324, 1e-300, 1e-12])
def test_expected_claim_share_without_or_with_tiny_frailty(phi: float) -> None:
    # The gamma mixture tends to the Poisson distribution as phi -> 0; the summary must not
    # round (1 + phi m)^(-1/phi) to 1 for a tiny phi.
    case = make_case(0, {"frailty_var": phi}, n_ref=4_000)
    expected = case.exposure * case.world.lambda_true(case.X)
    poisson = 1.0 - float(np.mean(np.exp(-expected)))
    assert case.world.reference["expected_claim_share"] == pytest.approx(poisson, rel=1e-9)
    assert case.world.reference["expected_claim_share"] <= poisson


# --- errors -------------------------------------------------------------------------------


def test_build_world_validates_its_arguments() -> None:
    knobs = resolve_knobs(0)
    with pytest.raises(TypeError, match=r"knobs must be an insbench\.config\.Knobs"):
        build_world(knobs.to_dict(), 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="dgp_seed"):
        build_world(knobs, 1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="dgp_seed"):
        build_world(knobs, True)
    with pytest.raises(ValueError, match="dgp_seed"):
        build_world(knobs, -1)
    with pytest.raises(ValueError, match="dgp_seed"):
        build_world(knobs, 2**128)
    with pytest.raises(ValueError, match=f"n_ref must be at least {MIN_N_REF}"):
        build_world(knobs, 0, n_ref=MIN_N_REF - 1)
    with pytest.raises(TypeError, match="n_ref must be an int"):
        build_world(knobs, 0, n_ref=2_000.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="n_ref must be an int"):
        build_world(knobs, 0, n_ref=True)
    assert MIN_N_REF == 1_000
    assert build_world(knobs, np.int64(3), n_ref=np.int64(1_000)).dgp_seed == 3
    assert issubclass(WorldError, RuntimeError)
    assert world_module.WorldError is WorldError


def test_lambda_true_validates_the_features(cases: dict[int, Case], fresh: pd.DataFrame) -> None:
    world = cases[2].world
    head = fresh.head(50)
    with pytest.raises(TypeError, match="X must be a pandas DataFrame, got ndarray"):
        world.lambda_true(head.to_numpy())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"X lacks the columns \['density', 'fuel'\]"):
        world.lambda_true(head.drop(columns=["fuel", "density"]))

    def changed(name: str, value: Any) -> pd.DataFrame:
        frame = head.copy()
        frame[name] = frame[name].astype(object if name in CATEGORIES else np.float64)
        frame.loc[frame.index[7], name] = value
        return frame

    with pytest.raises(ValueError, match=r"'driver_age' must lie in its range \[18, 90\], got 17"):
        world.lambda_true(changed("driver_age", 17.0))
    with pytest.raises(ValueError, match="'bonus_malus' must lie in its range"):
        world.lambda_true(changed("bonus_malus", 231.0))
    with pytest.raises(ValueError, match="'density' must be finite"):
        world.lambda_true(changed("density", np.nan))
    with pytest.raises(ValueError, match="'vehicle_age' must be finite"):
        world.lambda_true(changed("vehicle_age", np.inf))
    with pytest.raises(ValueError, match="'fuel' has a value outside its category list"):
        world.lambda_true(changed("fuel", "electric"))
    text = head.copy()
    text["vehicle_power"] = "strong"
    with pytest.raises(TypeError, match="'vehicle_power' must be real numbers"):
        world.lambda_true(text)
    doubled = pd.concat([head, head[["driver_age"]]], axis=1)
    with pytest.raises(ValueError, match="exactly one column named 'driver_age'"):
        world.lambda_true(doubled)
    # Level 0 reads every feature of the truth as well.
    with pytest.raises(ValueError, match="'region' has a value outside its category list"):
        cases[0].world.lambda_true(changed("region", "R99"))


def test_from_dict_validates_the_description(cases: dict[int, Case]) -> None:
    description = cases[2].world.to_dict()
    with pytest.raises(TypeError, match="must be a mapping, got list"):
        World.from_dict([description])  # type: ignore[arg-type]
    for key in ("knobs", "beta_0", "components", "log_clip", "reference"):
        broken = {name: value for name, value in description.items() if name != key}
        with pytest.raises(ValueError, match=f"lacks the key '{key}'"):
            World.from_dict(broken)
    with pytest.raises(ValueError, match="log_clip"):
        World.from_dict(description | {"log_clip": 50.0})
    without_inter = description | {"components": description["components"] | {"inter": None}}
    with pytest.raises(ValueError, match="exactly the components with a positive weight"):
        World.from_dict(without_inter)
    with pytest.raises(ValueError, match="sd_eta must be positive"):
        World.from_dict(description | {"sd_eta": 0.0})
    with pytest.raises(ValueError, match="beta_0 finite"):
        World.from_dict(description | {"beta_0": math.inf})
    # linear_coefficients is derived and ignored.
    assert World.from_dict(description | {"linear_coefficients": {}}) == cases[2].world


def test_world_checks_that_components_match_the_knobs(cases: dict[int, Case]) -> None:
    world = cases[2].world
    assert world.nonlin is not None
    assert world.inter is not None
    with pytest.raises(ValueError, match="exactly the components with a positive weight"):
        replace(world, nonlin=None)
    with pytest.raises(ValueError, match="step_share"):
        replace(world, knobs=replace(world.knobs, step_share=0.4))
    with pytest.raises(ValueError, match="interaction_order and n_interactions"):
        replace(world, knobs=replace(world.knobs, n_interactions=2))
    with pytest.raises(ValueError, match="orthogonalised against nonlin"):
        replace(world, inter=replace(world.inter, on_nonlin=None))
    with pytest.raises(TypeError, match="knobs must be"):
        replace(world, knobs=None)  # type: ignore[arg-type]
    assert isinstance(world.knobs, Knobs)


# --- slow: the full reference sample over many worlds -------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("label", list(SETTINGS))
def test_conditioning_on_the_full_reference_sample(label: str) -> None:
    for dgp_seed in range(1000, 1004):
        case = make_case(2, SETTINGS[label], dgp_seed=dgp_seed)
        assert all(1.0 <= value < CONDITION_GUARD for value in _conditions(case.world))
        assert abs(case.world.sd_eta - 1.0) < TOLERANCE
        for a, b in itertools.combinations(case.parts, 2):
            assert abs(inner(case.parts[a], case.parts[b])) < TOLERANCE, (a, b)
        assert case.world.reference["n_clipped"] == 0


# Regression guards on the tails, not acceptance criteria. Measured on dgp_seed 0-19 with
# the saturation of D-027 (level 1 / level 2): largest lambda 4.4 / 4.3, share of the top
# 0.1 % of policies in Excess(c*) at most 0.100 / 0.090 (median 0.06), largest |z_k| 8.8 /
# 9.6, largest |eta| 6.7 / 6.6, largest share of one policy in the expected claims 2.5e-4 /
# 3.8e-4. Without the saturation lambda reached 39 and the top 0.1 % carried up to a third.
# The measurement was taken at signal_strength 0.6 and the test keeps that value whatever
# the level presets use (level 1 has 0.45 since D-028): the largest lambda and the shares
# of Excess scale with the signal, and the subject here is the shape of the tails that the
# components produce, not a preset.
TAIL_SIGNAL = 0.6
TAIL_GUARDS = {
    "max_lambda": 10.0,
    "top_share": 0.20,
    "max_component": 16.0,
    "max_eta": 10.0,
    "largest_policy_share": 1e-3,
}


@pytest.mark.slow
@pytest.mark.parametrize("level", [1, 2])
def test_tails_stay_bounded_over_twenty_worlds(level: int) -> None:
    worst = dict.fromkeys(TAIL_GUARDS, 0.0)
    for dgp_seed in range(20):
        case = make_case(level, {"signal_strength": TAIL_SIGNAL}, dgp_seed=dgp_seed)
        lam = case.world.lambda_true(case.X)
        constant = best_constant(lam, case.exposure)
        excess = case.exposure * poisson_deviance(lam, np.full_like(lam, constant))
        top = np.sort(excess)[-len(lam) // 1000 :]
        observed = {
            "max_lambda": float(lam.max()),
            "top_share": float(top.sum() / excess.sum()),
            "max_component": max(float(np.abs(z).max()) for z in case.parts.values()),
            "max_eta": float(np.abs(case.world.eta(case.X)).max()),
            "largest_policy_share": case.world.reference["largest_policy_share"],
        }
        for name, value in observed.items():
            worst[name] = max(worst[name], value)
        assert case.world.reference["n_clipped"] == 0
    for name, guard in TAIL_GUARDS.items():
        assert worst[name] < guard, (name, worst[name])
    # The guards are meaningful: the worst world is within a factor of four of each.
    for name, guard in TAIL_GUARDS.items():
        assert worst[name] > guard / 4.0, (name, worst[name])
