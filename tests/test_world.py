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
from insbench.ceilings import additive_class_design
from insbench.components import FeatureView, WorldError
from insbench.components._numerics import MAX_CONDITION, SATURATION, guarded_exp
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
    COMBINE_ORDER,
    COMPONENTS,
    LOG_CLIP,
    MIN_LAMBDA,
    MIN_N_REF,
    N_REF,
    REFERENCE_DEPENDENCE,
    REFERENCE_FULL_YEAR_SHARE,
    World,
    build_world,
    reference_sample,
)
from tests._seeds import DGP_SEEDS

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
    """Every optional part switched on: steps and all eight pairs."""
    overrides = {"weights": (0.2, 0.3, 0.5), "n_interactions": 8, "step_share": 0.5}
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


def _own_additive_basis(world: World, frame: pd.DataFrame) -> np.ndarray:
    """The additive functions of the features of the inter terms, one per column.

    The intercept, the indicator of every level of each categorical feature of the terms and
    every basis function of each numeric one: what z_inter is residualised on.
    """
    assert world.inter is not None
    view = FeatureView(frame)
    columns = [np.ones(len(frame))]
    for name in world.inter.features:
        if name in CATEGORIES:
            codes = view.codes(name)
            columns.extend((codes == level).astype(float) for level in range(len(CATEGORIES[name])))
    return np.column_stack([*columns, world.inter.basis(view)])


def _check_inter_is_a_pure_interaction(case: Case) -> None:
    """z_inter is orthogonal on R to the additive functions of the features of its terms."""
    if "inter" not in case.parts:
        return
    z = case.parts["inter"]
    block = _own_additive_basis(case.world, case.X)
    scale = np.sqrt(np.mean(block * block, axis=0))
    assert float(scale.min()) > 0.0
    # A least-squares residual is orthogonal to its design up to rounding: these moments of
    # standardised columns are below 1e-13 on 20,000 to 200,000 policies (measured 2e-15 to
    # 2e-14). TOLERANCE leaves four orders of magnitude for rounding; before the fit the
    # moments of the products are of order 1e-2 to 0.4.
    assert float(np.abs(block.T.dot(z) / len(z) / scale).max()) < TOLERANCE


def test_inter_is_a_pure_interaction_of_its_own_features_on_reference(
    cases: dict[int, Case], rich: Case, fresh: pd.DataFrame
) -> None:
    for case in (cases[2], rich):
        world = case.world
        assert world.inter is not None
        _check_inter_is_a_pure_interaction(case)
        # z_inter depends on the features of its terms only: change all others, over their
        # whole range, and it is bit-identical.
        others = [
            name
            for name in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
            if name not in world.inter.features
        ]
        head = fresh.head(2_000)
        changed = head.copy()
        generator = np.random.default_rng(1)
        for name in others:
            low, high = FEATURE_RANGE.get(name, (0.0, 0.0))
            if name in CATEGORIES:
                levels = generator.choice(np.array(CATEGORIES[name]), len(head))
                changed[name] = pd.Categorical(levels, categories=CATEGORIES[name])
            elif name == "density":
                changed[name] = np.geomspace(high, low, len(head))
            else:
                changed[name] = np.round(np.linspace(high, low, len(head)))
        np.testing.assert_array_equal(
            world.components(changed)["inter"], world.components(head)["inter"]
        )
    # The preset world has features outside its terms; the rich one (all eight pairs) has none.
    assert cases[2].world.inter is not None
    assert len(cases[2].world.inter.features) < len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)


def test_lin_and_nonlin_are_correlated(cases: dict[int, Case]) -> None:
    # No residualisation (spec §5.3): the monotone shapes share their direction with the
    # linear effects, so z_nonlin correlates clearly with z_lin (it used to be orthogonal).
    for level in (1, 2):
        parts = cases[level].parts
        assert abs(inner(parts["lin"], parts["nonlin"])) > 0.1, level


def test_rich_world_is_standardised(rich: Case) -> None:
    assert list(rich.parts) == ["lin", "nonlin", "inter"]
    for name, z in rich.parts.items():
        assert abs(float(z.mean())) < TOLERANCE, name
        assert abs(sd(z) - 1.0) < TOLERANCE, name
    _check_inter_is_a_pure_interaction(rich)


@pytest.mark.parametrize("level", LEVELS)
def test_eta_is_standardised_on_reference(cases: dict[int, Case], level: int) -> None:
    case = cases[level]
    weights = dict(zip(COMPONENTS, case.world.knobs.weights, strict=True))
    raw = sum(math.sqrt(weights[name]) * z for name, z in case.parts.items())
    assert case.world.sd_eta == pytest.approx(sd(np.asarray(raw)), rel=1e-12)
    eta = case.world.eta(case.X)
    assert abs(float(eta.mean())) < TOLERANCE
    assert abs(sd(eta) - 1.0) < 1e-12
    # The weights are nominal: the components are correlated, and
    # Var(eta) = sum_k w_k + 2 sum_{k<l} sqrt(w_k w_l) corr(z_k, z_l).
    expected = sum(weights[name] for name in case.parts)
    for first, second in itertools.combinations(case.parts, 2):
        product = math.sqrt(weights[first] * weights[second])
        expected += 2.0 * product * inner(case.parts[first], case.parts[second])
    assert case.world.sd_eta**2 == pytest.approx(expected, rel=1e-9)


def _r_squared(design: np.ndarray, target: np.ndarray) -> float:
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    residual = target - design.dot(coef)
    return 1.0 - sd(residual) ** 2 / sd(target) ** 2


@pytest.mark.parametrize("level", LEVELS)
def test_shares_are_measured_on_reference(cases: dict[int, Case], level: int) -> None:
    case = cases[level]
    shares = case.world.reference["shares"]
    assert list(shares) == ["linear", "nonlinear", "vehicle_model", "postcode", "interaction"]
    # Levels 0-2 have no high-cardinality component: their shares are exactly 0 (spec §12.6).
    assert (shares["vehicle_model"], shares["postcode"]) == (0.0, 0.0)
    # linear: R^2 of log(lambda) on the linear design (an independent least-squares fit).
    log_lam = np.log(case.world.lambda_true(case.X))
    assert shares["linear"] == pytest.approx(
        _r_squared(linear_design(case.X)[0], log_lam), abs=1e-9
    )
    for value in shares.values():
        assert -1e-9 < value < 1.0 + 1e-9
    if "inter" not in case.parts:
        # The truth is additive by construction: the additive R^2 is 1, not measured.
        assert shares["interaction"] == 0.0
        assert shares["nonlinear"] == 1.0 - shares["linear"]
    else:
        # The non-additive part of eta comes from z_inter alone, whose weight bounds it.
        assert 0.1 < shares["interaction"] <= case.world.knobs.w_inter / case.world.sd_eta**2
    if level == 0:
        assert shares["linear"] == pytest.approx(1.0, abs=TOLERANCE)
    else:
        assert shares["nonlinear"] > 0.01


SHARE_SETTINGS: list[tuple[int, dict[str, Any]]] = [
    (1, {}),
    (2, {}),
    (2, {"n_interactions": 8, "step_share": 0.5}),
    (2, {"n_interactions": 4, "interaction_order": 3}),
    (2, {"n_interactions": 1, "weights": (0.5, 0.0, 0.5)}),
    (2, {"n_interactions": 2, "weights": (0.0, 0.0, 1.0)}),
]


@pytest.mark.parametrize(("level", "overrides"), SHARE_SETTINGS)
@pytest.mark.parametrize("dgp_seed", [0, 3])
def test_shares_agree_with_dense_least_squares(
    level: int, overrides: dict[str, Any], dgp_seed: int
) -> None:
    # An independent check of both fits: dense least squares (SVD, minimum norm) on worlds
    # with a small reference sample, where the additive design has rare values and columns
    # that are exact linear combinations of others (one policy holding two rare values).
    case = make_case(level, overrides, dgp_seed=dgp_seed, n_ref=5_000)
    shares = case.world.reference["shares"]
    eta = case.world.eta(case.X)
    linear = _r_squared(linear_design(case.X)[0], eta)
    design, _ = additive_class_design(case.X)
    additive = _r_squared(design.toarray(), eta)
    assert additive >= linear - 1e-12  # the additive class contains the linear design
    # Rounding of two R^2 computed by different algorithms on 5,000 policies is about 1e-13.
    assert shares["linear"] == pytest.approx(linear, abs=1e-9)
    if "inter" in case.parts:
        assert shares["nonlinear"] == pytest.approx(additive - linear, abs=1e-9)
        assert shares["interaction"] == pytest.approx(1.0 - additive, abs=1e-9)
        assert shares["interaction"] > 0.05
    else:
        # Taken as additive: the class misses only the spline approximation of the density
        # shape, a few millionths of the variance.
        assert shares["interaction"] == 0.0
        assert 1.0 - additive < 1e-4
        assert shares["nonlinear"] == pytest.approx(additive - linear, abs=1e-4)


def test_inter_has_no_main_effect_of_a_feature_with_few_values(rich: Case) -> None:
    # vehicle_power has at most 12 values: its basis holds every function of it, so the
    # mean of z_inter is zero for every value. The same holds for the categorical factors,
    # whose level columns are in the design. All of them are in a term of the rich world.
    z = rich.parts["inter"]
    assert rich.world.inter is not None
    assert "vehicle_power" in rich.world.inter.basis_features
    assert set(CATEGORICAL_FEATURES) <= set(rich.world.inter.features)
    for name in ("vehicle_power", "vehicle_brand", "fuel", "region"):
        column = rich.X[name]
        for value in column.unique():
            mask = (column == value).to_numpy()
            assert abs(float(z[mask].sum()) / len(z)) < TOLERANCE, (name, value)


# --- saturation (D-027) -------------------------------------------------------------------


def _check_saturated(values: np.ndarray, centre: float, scale: float, what: str) -> None:
    """A saturated summand is bounded, and the stored centre and scale are its moments.

    Used where sat acts on the standardised values themselves (step levels, interaction
    products): it is 1-Lipschitz and fixes 0, so it cannot raise the sd above 1.
    """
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
            t = view.t(shape.feature)
            raw = shape.spline(t)
            assert shape.mean == pytest.approx(float(np.mean(raw)), abs=1e-12)
            assert shape.sd == pytest.approx(sd(raw), rel=1e-12)
            # The saturation acts on the standardised coefficients of the spline.
            expected = SATURATION * np.tanh(
                (shape.spline.coef - shape.mean) / shape.sd / SATURATION
            )
            if nonlin_module.SHAPES[shape.feature] != "valley":
                np.testing.assert_allclose(shape.saturated.coef, expected, rtol=0, atol=1e-15)
            else:
                # Up to the minimum as saturated; after it rebuilt convex with the same rise.
                knots = shape.spline.knots
                anchor_coef, _ = nonlin_module.fit_anchor(shape.feature, knots)
                m = nonlin_module.valley_minimum(anchor_coef)
                np.testing.assert_allclose(
                    shape.saturated.coef[: m + 1], expected[: m + 1], rtol=0, atol=1e-15
                )
                assert shape.saturated.coef[-1] == pytest.approx(expected[-1], abs=1e-12)
            values = shape.saturated(t)
            assert float(np.abs(values).max()) <= SATURATION
            assert shape.centre == pytest.approx(float(np.mean(values)), rel=0, abs=TOLERANCE)
            assert shape.scale == pytest.approx(sd(values), rel=TOLERANCE)
            assert shape.scale > 0.0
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
                    if term.youth and name == "driver_age":
                        factor = -factor  # high for young drivers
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
    # (SATURATION + |centre|) / scale times its weight in absolute value (a spline is a
    # convex combination of its saturated coefficients, so it is bounded by SATURATION too).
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
def test_beta_0_is_exposure_weighted_for_other_knobs(
    target_freq: float, signal_strength: float
) -> None:
    overrides = {"target_freq": target_freq, "signal_strength": signal_strength}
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


@pytest.mark.parametrize(
    "portfolio_knobs",
    [
        {"dependence_strength": 0.0},
        {"dependence_strength": 0.5, "full_year_share": 1.0},
        {"full_year_share": 0.0},
        # The observation knobs of v0.4 change the observed records only (spec §13.1).
        {
            "missing_rate": 0.5,
            "missing_mechanism": "MNAR",
            "error_rate": 1.0,
            "duplicate_rate": 1.0,
            "exposure_error_rate": 1.0,
        },
        {"missing_rate": 0.03, "missing_mechanism": "MAR"},
    ],
)
def test_world_does_not_depend_on_the_portfolio_knobs(
    fresh: pd.DataFrame, portfolio_knobs: dict[str, float]
) -> None:
    # The reference sample is drawn with fixed knobs (spec §5.6), so the truth function is the
    # same; a task with these knobs only draws another portfolio (a covariate shift).
    overrides = {"n_interactions": 8, "step_share": 0.4}
    base = build_world(resolve_knobs(2, overrides), DGP_SEED, n_ref=20_000)
    other = build_world(resolve_knobs(2, overrides | portfolio_knobs), DGP_SEED, n_ref=20_000)
    assert other.to_dict()["components"] == base.to_dict()["components"]
    assert other.to_dict()["reference"] == base.to_dict()["reference"]
    assert (other.beta_0, other.sd_eta) == (base.beta_0, base.sd_eta)
    np.testing.assert_array_equal(other.lambda_true(fresh), base.lambda_true(fresh))
    frame, exposure = other.reference_sample()
    base_frame, base_exposure = base.reference_sample()
    pd.testing.assert_frame_equal(frame, base_frame)
    np.testing.assert_array_equal(exposure, base_exposure)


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


# --- main effects (spec §5.3) ------------------------------------------------------------

DIRECTIONS = {
    "driver_age": "valley",
    "licence_years": "non-increasing",
    "bonus_malus": "non-decreasing",
    "vehicle_age": "non-increasing",
    "vehicle_power": "non-decreasing",
    "density": "non-decreasing",
}
"""The guaranteed direction of every main effect on the whole logical range (spec §5.3)."""

GRIDS = {
    name: np.arange(FEATURE_RANGE[name][0], FEATURE_RANGE[name][1] + 1.0)
    for name in NUMERIC_FEATURES
    if name != "density"
} | {"density": np.geomspace(*FEATURE_RANGE["density"], 4_001)}
"""Every integer value of the integer features; a fine geometric grid for density."""


def _check_direction(name: str, curve: np.ndarray, what: Any = None) -> None:
    """`curve`, on increasing values of feature `name`, has the guaranteed direction."""
    # Rounding of sums of O(1) terms; a real violation is many orders larger.
    tolerance = 1e-12 * max(1.0, float(np.abs(curve).max()))
    step = np.diff(curve)
    direction = DIRECTIONS[name]
    if direction == "non-decreasing":
        assert (step >= -tolerance).all(), (name, what, float(step.min()))
    elif direction == "non-increasing":
        assert (step <= tolerance).all(), (name, what, float(step.max()))
    else:
        signs = [int(value) for value in np.sign(step) if abs(value) > tolerance]
        assert signs == sorted(signs), (name, what, curve)  # -1, ..., -1, +1, ..., +1


def _check_main_effect_directions(world: World) -> None:
    for name in DIRECTIONS:
        _check_direction(name, world.main_effect(name, GRIDS[name]))


DIRECTION_SETTINGS: list[tuple[int, dict[str, Any]]] = [
    (1, {}),
    (2, {}),
    (1, {"weights": (0.9, 0.1, 0.0)}),
    (1, {"weights": (0.98, 0.02, 0.0), "step_share": 0.5}),
    (1, {"weights": (0.02, 0.98, 0.0)}),
    (1, {"weights": (0.0, 1.0, 0.0), "step_share": 1.0}),
    (2, {"weights": (0.8, 0.1, 0.1), "step_share": 1.0}),
    (2, {"weights": (0.1, 0.6, 0.3), "step_share": 0.7, "n_interactions": 8}),
]


@pytest.mark.parametrize(("level", "overrides"), DIRECTION_SETTINGS)
def test_main_effects_have_the_guaranteed_directions(level: int, overrides: dict[str, Any]) -> None:
    # Saturating the values, sat(std f), instead of the spline coefficients failed this for
    # driver age with w_lin >= 0.7 (20 of 180 worlds measured): it flattens the rise after the
    # valley's minimum, and the falling linear term then wins near age 90 (spec §5.3).
    for dgp_seed in range(8):
        world = build_world(resolve_knobs(level, overrides), dgp_seed, n_ref=5_000)
        _check_main_effect_directions(world)


@pytest.mark.parametrize("level", LEVELS)
def test_main_effect_is_the_log_relativity_of_one_feature(
    cases: dict[int, Case], fresh: pd.DataFrame, level: int
) -> None:
    # Two policies that differ in one feature that is in no interaction term (every feature
    # at levels 0 and 1) differ in log(lambda) by the difference of its main effect, whatever
    # their other features: z_inter does not depend on that feature. For a feature in a term
    # the difference depends on the policy. Level 2: the preset world and 19 smaller ones, so
    # that every numeric feature is outside the terms of some world.
    worlds = [cases[level].world]
    if level == 2:
        worlds += [build_world(resolve_knobs(2), seed, n_ref=2_000) for seed in range(19)]
    head = fresh.head(200)
    outside: set[str] = set()
    for world in worlds:
        in_terms = () if world.inter is None else world.inter.features
        for name in NUMERIC_FEATURES:
            values = np.quantile(GRIDS[name], [0.0, 0.3, 1.0])
            effect = world.main_effect(name, values)
            logs = [np.log(world.lambda_true(head.assign(**{name: value}))) for value in values]
            for index in (1, 2):
                difference = logs[index] - logs[0]
                if name in in_terms:
                    assert float(np.ptp(difference)) > 1e-3, (world.dgp_seed, name)
                else:
                    outside.add(name)
                    np.testing.assert_allclose(
                        difference, effect[index] - effect[0], rtol=0, atol=1e-10
                    )
    assert outside == set(NUMERIC_FEATURES)


def _ceteris_paribus_frame(world: World, policies: pd.DataFrame) -> tuple[pd.DataFrame, list[Any]]:
    """One row per policy, numeric feature in no term and valid value of it, others fixed.

    A value is valid if the policy keeps licence_years <= driver_age - 18. Returns the frame
    and, for each curve, (feature, policy position, slice of its rows).
    """
    assert world.inter is not None
    blocks, curves, start = [], [], 0
    for name in NUMERIC_FEATURES:
        if name in world.inter.features:
            continue
        for position in range(len(policies)):
            row = policies.iloc[[position]]
            values = GRIDS[name]
            if name == "licence_years":
                values = values[values <= float(row["driver_age"].iloc[0]) - 18.0]
            elif name == "driver_age":
                values = values[values >= float(row["licence_years"].iloc[0]) + 18.0]
            block = row.loc[row.index.repeat(len(values))].reset_index(drop=True)
            block[name] = values
            blocks.append(block)
            curves.append((name, position, slice(start, start + len(values))))
            start += len(values)
    return pd.concat(blocks, ignore_index=True), curves


DIRECTION_POLICIES = pd.concat(
    [
        portfolio(seed=13, n=8),
        pd.DataFrame(
            {
                "driver_age": [76, 90, 18, 40],
                "licence_years": [0, 0, 0, 22],
                "bonus_malus": [100, 230, 50, 50],
                "vehicle_age": [5, 0, 30, 10],
                "vehicle_power": [7, 15, 4, 10],
                "density": [500.0, 30_000.0, 1.0, 50.0],
                "vehicle_brand": ["B01", "B05", "B12", "B03"],
                "fuel": ["petrol", "diesel", "petrol", "diesel"],
                "region": ["R01", "R06", "R20", "R11"],
            }
        ),
    ],
    ignore_index=True,
)[[*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]].astype(dict.fromkeys(CATEGORICAL_FEATURES, object))
"""Reference policies: eight drawn ones, the policy of the review finding and three corners."""


@pytest.mark.parametrize("n_ref", [5_000, pytest.param(N_REF, marks=pytest.mark.slow)])
def test_truth_has_the_guaranteed_direction_of_every_feature_outside_the_terms(n_ref: int) -> None:
    # Level 2: for a numeric feature in no interaction term, the ceteris-paribus curve of
    # log(lambda) over the whole valid range of the feature, the other features fixed at a
    # reference policy, has the guaranteed direction of its main effect (spec §5.3). Before
    # inter was residualised on the features of its terms alone this failed: in the world
    # with dgp_seed 17 log(lambda) rose by 0.24 from licence_years 0 to 58 at driver_age 76.
    checked: set[str] = set()
    for dgp_seed in range(20):
        world = build_world(resolve_knobs(2), dgp_seed, n_ref=n_ref)
        frame, curves = _ceteris_paribus_frame(world, DIRECTION_POLICIES)
        log_lam = np.log(world.lambda_true(frame))
        for name, position, rows in curves:
            checked.add(name)
            _check_direction(name, log_lam[rows], (dgp_seed, position))
    assert checked == set(NUMERIC_FEATURES)


def test_main_effect_of_level_0_is_the_linear_coefficient(cases: dict[int, Case]) -> None:
    world = cases[0].world
    coefficients = world.linear_coefficients()
    for name in NUMERIC_FEATURES:
        values = np.array(FEATURE_RANGE[name])
        effect = world.main_effect(name, values)
        t = np.log(values / 100.0) if name == "bonus_malus" else values
        t = np.log(values) if name == "density" else t
        slope = coefficients[DESIGN_SLICES[name].start]
        assert effect[1] - effect[0] == pytest.approx(slope * (t[1] - t[0]), rel=1e-12)


@pytest.mark.parametrize("level", LEVELS)
def test_main_effects_summary(cases: dict[int, Case], level: int) -> None:
    case = cases[level]
    summary = case.world.reference["main_effects"]
    assert list(summary) == list(NUMERIC_FEATURES)
    for name in NUMERIC_FEATURES:
        raw = case.X[name].to_numpy(dtype=np.float64)
        low, high = np.quantile(raw, [0.01, 0.99], method="inverted_cdf")
        if name == "density":
            values = np.geomspace(low, high, 201)
        else:
            values = np.unique(raw)
            values = values[(values >= low) & (values <= high)]
        effect = case.world.main_effect(name, values)
        entry = summary[name]
        assert list(entry) == ["log_range", "argmin", "argmax"]
        assert entry["log_range"] == pytest.approx(float(np.ptp(effect)), rel=1e-12)
        assert entry["argmin"] == values[np.argmin(effect)]
        assert entry["argmax"] == values[np.argmax(effect)]
        assert low <= entry["argmin"] <= high
        assert entry["log_range"] > 0.0
    if level > 0:
        # Monotone main effects have their extremes at the ends of the measured range.
        assert summary["bonus_malus"]["argmin"] == float(case.X["bonus_malus"].min())
        assert summary["vehicle_age"]["argmax"] == float(case.X["vehicle_age"].min())


def test_main_effect_validates_its_arguments(cases: dict[int, Case]) -> None:
    world = cases[1].world
    with pytest.raises(ValueError, match="not a numeric feature"):
        world.main_effect("fuel", [1.0])
    with pytest.raises(ValueError, match="one-dimensional"):
        world.main_effect("driver_age", [[30.0]])
    with pytest.raises(ValueError, match=r"range \[18, 90\]"):
        world.main_effect("driver_age", [17.0])
    with pytest.raises(ValueError, match="finite"):
        world.main_effect("density", [np.nan])
    assert world.main_effect("driver_age", []).shape == (0,)
    # Interactions are not part of a main effect: a world without lin and nonlin has none.
    inter_only = build_world(resolve_knobs(2, {"weights": (0.0, 0.0, 1.0)}), DGP_SEED, n_ref=2_000)
    assert not inter_only.main_effect("driver_age", GRIDS["driver_age"]).any()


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
        "timeline",
        "linear_coefficients",
        "reference",
        "severity",
    ]
    assert list(description["components"]) == list(COMBINE_ORDER)
    # The calendar, no drift world at concept_drift 0, and the inflation (spec §12.8).
    assert description["timeline"] == {
        "origin": "2021-01-01",
        "start_days": 1826,
        "year_days": 365,
        "horizon_years": 6.0,
        "concept_drift": None,
        "inflation": {"rate": 0.0, "log_rate": 0.0},
    }
    assert list(description["severity"]["components"]) == list(COMBINE_ORDER)
    for part in (description, description["severity"]):
        assert part["components"]["vehicle_model"] is None
        assert part["components"]["postcode"] is None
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
        world.nonlin.smooth[0].saturated.coef[0] = 1.0


def test_reference_summary_is_frozen_at_every_depth(cases: dict[int, Case]) -> None:
    world = cases[1].world
    description = world.to_dict()
    text = json.dumps(description)
    source = json.loads(text)
    rebuilt = World.from_dict(source)
    # Neither the caller's mapping nor the nested mappings of the summary reach the world.
    source["reference"]["lambda_quantiles"]["0.5"] = -1.0
    source["reference"]["shares"]["linear"] = 99.0
    source["reference"]["main_effects"]["driver_age"]["log_range"] = 99.0
    source["reference"]["n"] = 1
    with pytest.raises(TypeError):
        rebuilt.reference["lambda_quantiles"]["0.5"] = -1.0  # type: ignore[index]
    with pytest.raises(TypeError):
        rebuilt.reference["shares"]["linear"] = 99.0  # type: ignore[index]
    with pytest.raises(TypeError):
        rebuilt.reference["main_effects"]["driver_age"]["log_range"] = 9.0  # type: ignore[index]
    assert rebuilt == world
    assert (
        rebuilt.reference["lambda_quantiles"]["0.5"] == world.reference["lambda_quantiles"]["0.5"]
    )
    # to_dict hands out plain, independent dicts and the JSON text is unchanged.
    handed_out = rebuilt.to_dict()
    assert type(handed_out["reference"]["shares"]) is dict
    handed_out["reference"]["shares"]["linear"] = 99.0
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


def sev(streams: set[str]) -> set[str]:
    """The severity streams with the same sub-streams (spec §10.2)."""
    return {f"sev_{name}" for name in streams}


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
    assert _roots(stream_calls) == REF_STREAMS | LIN_STREAMS | sev(LIN_STREAMS)


def test_level_1_uses_no_step_and_no_interaction_streams(
    stream_calls: list[tuple[str, str, int]],
) -> None:
    build_world(resolve_knobs(1, {"n_interactions": 4}), 5, n_ref=2_000)
    expected = LIN_STREAMS | SMOOTH_STREAMS
    assert _roots(stream_calls) == REF_STREAMS | expected | sev(expected)


def test_level_2_uses_the_documented_streams_in_the_documented_order(
    stream_calls: list[tuple[str, str, int]],
) -> None:
    world = build_world(resolve_knobs(2), 5, n_ref=2_000)
    assert world.inter is not None
    assert world.severity.inter is not None
    terms = {f"inter/term_{number:02d}" for number in (1, 2, 3)}
    frequency = LIN_STREAMS | SMOOTH_STREAMS | STEP_STREAMS | {"inter/pairs"} | terms
    assert _roots(stream_calls) == REF_STREAMS | frequency | sev(frequency)
    by_stream: dict[str, list[tuple[str, int]]] = {}
    for name, method, size in stream_calls:
        by_stream.setdefault(name, []).append((method, size))
    for name in REF_STREAMS:
        assert len(by_stream[name]) == 1, name
        assert by_stream[name][0][1] == 2_000, name
    # The severity components draw exactly as the frequency components (spec §10.2).
    for root, inter in (("", world.inter), ("sev_", world.severity.inter)):
        for name in NUMERIC_FEATURES:
            assert by_stream[f"{root}lin/{name}"] == [("uniform", 1)]
        for name in CATEGORICAL_FEATURES:
            assert by_stream[f"{root}lin/{name}"] == [("standard_normal", len(CATEGORIES[name]))]
        for name in nonlin_module.SMOOTH_FEATURES:
            assert by_stream[f"{root}nonlin/{name}"] == [
                ("random", 6),
                ("standard_normal", 10),
                ("uniform", 1),
            ]
        for name in nonlin_module.STEP_FEATURES:
            assert by_stream[f"{root}nonlin/steps_{name}"] == [
                ("random", 2),
                ("standard_normal", 3),
                ("uniform", 1),
            ]
        assert by_stream[f"{root}inter/pairs"] == [("random", 8)]
        for number, term in enumerate(inter.terms, start=1):
            expected = [("uniform", 1)]
            expected += [
                ("standard_normal", len(CATEGORIES[name]))
                for name in term.features
                if name in CATEGORIES
            ]
            expected += [("random", 1)]  # the sign, drawn also for the prior term
            assert by_stream[f"{root}inter/term_{number:02d}"] == expected
    # The frequency streams are used before the severity streams: the severity is built
    # after the frequency part.
    order = [name for name, _, _ in stream_calls]
    first_severity = min(index for index, name in enumerate(order) if name.startswith("sev_"))
    assert not any(name in frequency for name in order[first_severity:])


def test_zero_weight_components_use_no_streams(stream_calls: list[tuple[str, str, int]]) -> None:
    overrides = {"weights": (0.0, 0.0, 1.0), "n_interactions": 2, "interaction_order": 3}
    world = build_world(resolve_knobs(2, overrides), 5, n_ref=2_000)
    assert (world.lin, world.nonlin) == (None, None)
    assert (world.severity.lin, world.severity.nonlin) == (None, None)
    inter = {"inter/triples", "inter/term_01", "inter/term_02"}
    assert _roots(stream_calls) == REF_STREAMS | inter | sev(inter)
    stream_calls.clear()
    world = build_world(resolve_knobs(2, {"weights": (0.0, 1.0, 0.0)}), 5, n_ref=2_000)
    assert (world.lin, world.inter) == (None, None)
    assert (world.severity.lin, world.severity.inter) == (None, None)
    nonlin = SMOOTH_STREAMS | STEP_STREAMS
    assert _roots(stream_calls) == REF_STREAMS | nonlin | sev(nonlin)


def test_evaluating_a_world_draws_nothing(
    cases: dict[int, Case], fresh: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the truth must not draw random numbers")

    for module in (world_module, lin_module, nonlin_module, inter_module):
        monkeypatch.setattr(module, "world_stream", forbidden)
    for case in cases.values():
        case.world.lambda_true(fresh.head(100))
        case.world.mu_true(fresh.head(100))
        case.world.pp_true(fresh.head(100))
        case.world.linear_coefficients()
        case.world.severity.linear_coefficients()
        World.from_dict(case.world.to_dict())


# --- rank and conditioning ----------------------------------------------------------------

CONDITION_GUARD = 100.0  # observed: at most 23 on 200,000 policies, 12 for the linear design

SETTINGS: dict[str, dict[str, Any]] = {
    "level 2": {},
    "all pairs": {"n_interactions": 8, "step_share": 0.5},
    "all triples": {"n_interactions": 4, "interaction_order": 3},
    "no lin": {"n_interactions": 8, "weights": (0.0, 0.5, 0.5)},
    "no nonlin": {"n_interactions": 8, "weights": (0.5, 0.0, 0.5)},
    "steps only": {"n_interactions": 8, "step_share": 1.0},
    "inter only": {"n_interactions": 8, "weights": (0.0, 0.0, 1.0)},
    "triples, steps only": {"n_interactions": 4, "interaction_order": 3, "step_share": 1.0},
}


def _conditions(world: World) -> list[float]:
    values = []
    if world.nonlin is not None:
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
    _check_inter_is_a_pure_interaction(case)


def _standardised_condition(columns: np.ndarray) -> float:
    centred = columns - columns.mean(axis=0)
    centred /= np.sqrt(np.mean(centred * centred, axis=0))
    return float(np.linalg.cond(np.column_stack([np.ones(len(centred)), centred])))


def test_reported_condition_numbers_are_those_of_the_designs(rich: Case) -> None:
    # The rich world has every feature in a term; the world with dgp_seed 17 has vehicle_brand
    # but not fuel and region, and not licence_years and vehicle_age.
    subset = make_case(2, dgp_seed=17, n_ref=30_000)
    for case in (rich, subset):
        world = case.world
        assert world.nonlin is not None
        assert world.inter is not None
        design = linear_design(case.X)[0]
        assert np.linalg.matrix_rank(design) == design.shape[1]
        # The additive design of inter: the level columns of the categorical features of the
        # terms, plus every basis function but one of each numeric feature of the terms. Which
        # one is left out does not change the column space; the condition number is that of
        # the columns the builder kept.
        keep = [
            index
            for name in world.inter.features
            if name in CATEGORIES
            for index in range(DESIGN_SLICES[name].start, DESIGN_SLICES[name].stop)
        ]
        blocks = [design[:, keep]]
        view = FeatureView(case.X)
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
    assert subset.world.inter is not None
    assert subset.world.inter.features == (
        "driver_age",
        "bonus_malus",
        "vehicle_power",
        "density",
        "vehicle_brand",
    )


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
        "dependence_strength": draw(edge | shares),
        "full_year_share": draw(edge | shares),
    }


@settings(max_examples=60)
@given(overrides=knob_overrides(), dgp_seed=DGP_SEEDS)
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
    assert world.sd_eta > 0.0
    assert all(value < MAX_CONDITION for value in _conditions(world))
    _check_main_effect_directions(world)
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
        lam = guarded_exp(0.0, scaled)
        floor = guarded_exp(-700.0, scaled)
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
    frame, exposure = reference_sample(11, n_ref=3_000)
    assert list(frame.columns) == list(FEATURES)  # no noise features
    assert (REFERENCE_DEPENDENCE, REFERENCE_FULL_YEAR_SHARE) == (1.0, 0.25)
    expected = sample_features(
        lambda name: world_stream(11, "ref", name), 3_000, dependence_strength=REFERENCE_DEPENDENCE
    )
    pd.testing.assert_frame_equal(frame, expected)
    np.testing.assert_array_equal(
        exposure,
        sample_exposure(
            lambda name: world_stream(11, "ref", "exposure", name),
            3_000,
            full_year_share=REFERENCE_FULL_YEAR_SHARE,
        ),
    )
    shorter, shorter_exposure = reference_sample(11, n_ref=1_000)
    pd.testing.assert_frame_equal(shorter, frame.head(1_000))
    np.testing.assert_array_equal(shorter_exposure, exposure[:1_000])


def test_reference_sample_depends_only_on_dgp_seed() -> None:
    # No portfolio knob enters: the truth function is the same for every portfolio (spec §5.6);
    # only the counts of the high-cardinality columns of the truth do (spec §12.3).
    assert list(inspect.signature(reference_sample).parameters) == [
        "dgp_seed",
        "n_ref",
        "n_vehicle_models",
        "n_postcodes",
    ]
    base, _ = reference_sample(11, n_ref=2_000)
    other_seed, _ = reference_sample(12, n_ref=2_000)
    assert not other_seed["driver_age"].equals(base["driver_age"])
    with pytest.raises(TypeError, match="dgp_seed"):
        reference_sample(resolve_knobs(0), n_ref=2_000)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=f"n_ref must be at least {MIN_N_REF}"):
        reference_sample(11, n_ref=10)


def test_reference_sample_differs_from_the_portfolio_with_the_same_seed() -> None:
    # World and sample streams are separate domains even when dgp_seed == seed.
    frame, _ = reference_sample(4, n_ref=2_000)
    assert not frame["driver_age"].equals(portfolio(seed=4, n=2_000)["driver_age"])


def test_world_reference_sample_is_the_one_it_was_built_on(cases: dict[int, Case]) -> None:
    case = cases[1]
    assert case.world.n_ref == N_REF == 200_000
    frame, exposure = reference_sample(DGP_SEED)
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
        "shares",
        "main_effects",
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
    # Level 0 reads every feature of the truth as well, and so does a world whose only
    # component, inter, depends on the features of one term.
    with pytest.raises(ValueError, match="'region' has a value outside its category list"):
        cases[0].world.lambda_true(changed("region", "R99"))
    overrides = {"weights": (0.0, 0.0, 1.0), "n_interactions": 1}
    inter_only = build_world(resolve_knobs(2, overrides), DGP_SEED, n_ref=2_000)
    assert inter_only.inter is not None
    assert "region" not in inter_only.inter.features
    assert "licence_years" not in inter_only.inter.features
    with pytest.raises(ValueError, match="'region' has a value outside its category list"):
        inter_only.lambda_true(changed("region", "R99"))
    with pytest.raises(ValueError, match="'licence_years' must lie in its range"):
        inter_only.lambda_true(changed("licence_years", 73.0))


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
        _check_inter_is_a_pure_interaction(case)
        assert case.world.reference["n_clipped"] == 0


# Regression guards on the tails, not acceptance criteria. Measured on the full reference
# sample with dgp_seed 0-19 at signal_strength 0.6 and the weights below (level 1 / level 2),
# after the revision of 2026-12-12 (monotone shapes without residualisation, saturated spline
# coefficients, inter residualised on additive functions of the features of its terms only):
# largest lambda 3.73 / 5.45, share of the top 0.1 % of policies in Excess(c*) at most
# 0.117 / 0.130 (median 0.065 / 0.062), largest |z_k| 6.50 / 8.20, largest |eta| 6.45 /
# 7.04, largest share of one policy in the expected claims 3.4e-4 / 2.5e-4. A guard is a
# round number two to three times the worst world where the guard of the construction before
# the revision allows it (10, 0.20, 16, 10 and 1e-3 for both levels), and that guard
# otherwise: no guard is wider than before the revision. The guards held at that cap are 1.4
# to 2 times the worst world: at level 1 the top share (1.7) and |eta| (1.6), at level 2 the
# largest lambda (1.8), the top share (1.5), |z_k| (1.95) and |eta| (1.4). The worst world
# must be within a factor of four of each guard. The knobs are fixed here, whatever the level
# presets use: the largest lambda and the shares of Excess scale with the signal, and the
# subject is the shape of the tails that the components produce, not a preset.
TAIL_KNOBS: dict[int, dict[str, Any]] = {
    1: {"signal_strength": 0.6, "weights": (0.1, 0.9, 0.0)},
    2: {"signal_strength": 0.6, "weights": (0.3, 0.3, 0.4), "step_share": 0.3},
}
TAIL_GUARDS: dict[int, dict[str, float]] = {
    1: {
        "max_lambda": 8.0,
        "top_share": 0.20,
        "max_component": 15.0,
        "max_eta": 10.0,
        "largest_policy_share": 8e-4,
    },
    2: {
        "max_lambda": 10.0,
        "top_share": 0.20,
        "max_component": 16.0,
        "max_eta": 10.0,
        "largest_policy_share": 5e-4,
    },
}


@pytest.mark.slow
@pytest.mark.parametrize("level", [1, 2])
def test_tails_stay_bounded_over_twenty_worlds(level: int) -> None:
    guards = TAIL_GUARDS[level]
    worst = dict.fromkeys(guards, 0.0)
    for dgp_seed in range(20):
        case = make_case(level, TAIL_KNOBS[level], dgp_seed=dgp_seed)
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
    for name, guard in guards.items():
        assert worst[name] < guard, (name, worst[name])
    # The guards are meaningful: the worst world is within a factor of four of each.
    for name, guard in guards.items():
        assert worst[name] > guard / 4.0, (name, worst[name])
