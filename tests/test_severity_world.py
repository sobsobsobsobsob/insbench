"""Tests of insbench.severity: the true severity and the pure premium of a world (spec §10.3)."""

import dataclasses
import itertools
import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from insbench import claims
from insbench.components import FeatureView, Reference, build_lin, build_nonlin
from insbench.components.lin import COEFFICIENT_RANGE, SEVERITY_LINEAR_SIGN
from insbench.config import MAX_INTERACTIONS, resolve_knobs
from insbench.portfolio import (
    CATEGORICAL_FEATURES,
    CATEGORIES,
    DESIGN_COLUMNS,
    DESIGN_SLICES,
    FEATURE_RANGE,
    LINEAR_SIGN,
    NUMERIC_FEATURES,
    linear_design,
    sample_features,
    sample_noise_features,
)
from insbench.rng import sample_stream, world_stream
from insbench.severity import CONSTANT_RTOL, MIN_MU, SeverityWorld, build_severity
from insbench.world import COMBINE_ORDER, COMPONENTS, LOG_CLIP, World, build_world
from tests._seeds import DGP_SEEDS

DGP_SEED = 7
TOLERANCE = 1e-9  # moments and inner products on R, as in test_world; rounding leaves ~1e-13

# The claim-weighted mean of mu_true on R is target_sev by construction (spec §10.3), up to
# rounding: gamma_0 has magnitude below about 330, so its own rounding is below 4e-14 in
# relative terms once exponentiated, and the sums over at most 200,000 positive terms
# (pairwise summation) and the divisions add a few 1e-16 each. Measured errors are below
# 1e-14; 1e-12 leaves a factor of 100. The same holds for the exposure-weighted mean of
# pp_true, whose frequency part is calibrated in the same way.
TARGET_RTOL = 1e-12


@dataclass(frozen=True)
class Case:
    """A world with its reference sample and the severity components evaluated on it."""

    world: World
    X: pd.DataFrame
    exposure: np.ndarray
    parts: dict[str, np.ndarray]

    @property
    def severity(self) -> SeverityWorld:
        return self.world.severity


def make_case(level: int, overrides: dict[str, Any] | None = None, **kwargs: Any) -> Case:
    world = build_world(resolve_knobs(level, overrides), kwargs.pop("dgp_seed", DGP_SEED), **kwargs)
    frame, exposure = world.reference_sample()
    return Case(world, frame, exposure, world.severity.components(frame))


def portfolio(seed: int, n: int, *, noise: int = 0) -> pd.DataFrame:
    """Fresh policies from the sample streams, as a task draws them."""

    def stream(name: str) -> np.random.Generator:
        return sample_stream(seed, "features", name)

    frame = sample_features(stream, n, dependence_strength=1.0)
    if noise:
        aux = sample_noise_features(stream, frame, noise, dependence_strength=1.0)
        frame = pd.concat([frame, aux], axis=1)
    return frame


def sd(values: np.ndarray) -> float:
    return math.sqrt(float(np.mean((values - np.mean(values)) ** 2)))


def claim_weighted_mean(case: Case, values: np.ndarray) -> float:
    weight = case.exposure * case.world.lambda_true(case.X)
    return float(np.sum(weight * values) / np.sum(weight))


@pytest.fixture(scope="module")
def cases() -> dict[int, Case]:
    """The three level presets on the full reference sample of 200,000 policies."""
    return {level: make_case(level) for level in (0, 1, 2)}


RICH = {
    "weights": (0.2, 0.3, 0.5),
    "n_interactions": 8,
    "step_share": 0.5,
    "target_sev": 350.0,
    "sev_signal_strength": 1.1,
    "frailty_var": 0.8,
    "freq_sev_dependence": 0.6,
    "severity_family": "lognormal",
    "tail_prob": 0.05,
    "tail_alpha": 2.2,
}


@pytest.fixture(scope="module")
def rich() -> Case:
    """Every optional part switched on (steps, all eight pairs) and non-default severity knobs."""
    return make_case(2, RICH, n_ref=30_000)


@pytest.fixture(scope="module")
def fresh() -> pd.DataFrame:
    return portfolio(seed=3, n=20_000, noise=4)


LEVELS = (0, 1, 2)


# --- components on the reference sample ---------------------------------------------------


@pytest.mark.parametrize("level", LEVELS)
def test_severity_has_the_components_with_a_positive_weight(
    cases: dict[int, Case], level: int
) -> None:
    case = cases[level]
    severity = case.severity
    assert severity.knobs is case.world.knobs
    for name, weight in zip(COMPONENTS, severity.knobs.weights, strict=True):
        component = getattr(severity, name)
        assert (component is not None) == (weight > 0.0), name
        assert (name in case.parts) == (weight > 0.0), name
        if component is not None:
            assert component.target == "severity"
            assert getattr(case.world, name).target == "frequency"
    if severity.nonlin is not None:
        assert severity.nonlin.step_share == severity.knobs.step_share
    if severity.inter is not None:
        assert severity.inter.order == severity.knobs.interaction_order
        assert len(severity.inter.terms) == severity.knobs.n_interactions


def test_severity_components_have_mean_zero_and_unit_sd_on_reference(
    cases: dict[int, Case], rich: Case
) -> None:
    for case in (*cases.values(), rich):
        for name, z in case.parts.items():
            assert abs(float(np.mean(z))) < TOLERANCE, name
            assert abs(sd(z) - 1.0) < TOLERANCE, name
        eta = case.severity.eta(case.X)
        assert abs(sd(eta) - 1.0) < TOLERANCE
        weights = dict(zip(COMPONENTS, case.severity.knobs.weights, strict=True))
        total = sum(math.sqrt(weights[name]) * z for name, z in case.parts.items())
        np.testing.assert_allclose(eta, total / case.severity.sd_eta, rtol=0, atol=1e-12)
    assert cases[0].severity.sd_eta == pytest.approx(1.0, abs=TOLERANCE)  # lin alone


def _own_additive_basis(severity: SeverityWorld, frame: pd.DataFrame) -> np.ndarray:
    """The intercept, every level of each categorical and the basis of each numeric term feature."""
    assert severity.inter is not None
    view = FeatureView(frame)
    columns = [np.ones(len(frame))]
    for name in severity.inter.features:
        if name in CATEGORIES:
            codes = view.codes(name)
            columns.extend((codes == level).astype(float) for level in range(len(CATEGORIES[name])))
    return np.column_stack([*columns, severity.inter.basis(view)])


def test_severity_inter_is_a_pure_interaction_of_its_own_features(
    cases: dict[int, Case], rich: Case, fresh: pd.DataFrame
) -> None:
    for case in (cases[2], rich):
        severity = case.severity
        assert severity.inter is not None
        z = case.parts["inter"]
        block = _own_additive_basis(severity, case.X)
        scale = np.sqrt(np.mean(block * block, axis=0))
        assert float(scale.min()) > 0.0
        # A least-squares residual is orthogonal to its design up to rounding (below 1e-13
        # for these standardised moments, as for the frequency's inter in test_world);
        # TOLERANCE leaves four orders of magnitude.
        assert float(np.abs(block.T.dot(z) / len(z) / scale).max()) < TOLERANCE
        # z_inter of the severity depends on the features of its terms only.
        others = [
            name
            for name in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
            if name not in severity.inter.features
        ]
        head = fresh.head(2_000)
        changed = head.copy()
        for name in others:
            if name in CATEGORIES:
                levels = [CATEGORIES[name][index % len(CATEGORIES[name])] for index in range(2_000)]
                changed[name] = pd.Categorical(levels, categories=CATEGORIES[name])
            elif name == "density":
                changed[name] = np.geomspace(*FEATURE_RANGE[name][::-1], 2_000)
            else:
                changed[name] = np.round(np.linspace(*FEATURE_RANGE[name][::-1], 2_000))
        np.testing.assert_array_equal(
            severity.components(changed)["inter"], severity.components(head)["inter"]
        )


# --- calibration ------------------------------------------------------------------------

CALIBRATION_SETTINGS: list[tuple[int, dict[str, Any]]] = [
    (0, {}),
    (1, {}),
    (2, {}),
    (0, {"frailty_var": 0.0, "freq_sev_dependence": 0.0}),
    (1, {"frailty_var": 0.0, "freq_sev_dependence": -1.0}),  # rho has no effect without frailty
    (2, {"frailty_var": 0.5, "freq_sev_dependence": 0.9}),
    (2, {"frailty_var": 0.5, "freq_sev_dependence": -0.9}),
    (0, {"frailty_var": 10.0, "freq_sev_dependence": 1.0}),
    (1, {"target_sev": 1e-6, "sev_signal_strength": 3.0, "frailty_var": 2.0}),
    (2, {"target_sev": 1e9, "sev_signal_strength": 0.01, "freq_sev_dependence": 0.3}),
    (1, {"target_freq": 2.0, "signal_strength": 3.0, "target_sev": 75.0}),
    (2, {"target_freq": 1e-6, "weights": (0.0, 0.0, 1.0), "interaction_order": 3}),
]


@pytest.mark.parametrize(("level", "overrides"), CALIBRATION_SETTINGS)
def test_claim_weighted_mean_of_mu_true_is_target_sev(
    level: int, overrides: dict[str, Any]
) -> None:
    case = make_case(level, overrides, n_ref=20_000)
    knobs = case.world.knobs
    severity = case.severity
    lam = case.world.lambda_true(case.X)
    mu = case.world.mu_true(case.X)
    pp = case.world.pp_true(case.X)
    assert claim_weighted_mean(case, mu) == pytest.approx(knobs.target_sev, rel=TARGET_RTOL)
    weighted_pp = float(np.sum(case.exposure * pp) / np.sum(case.exposure))
    assert weighted_pp == pytest.approx(knobs.target_freq * knobs.target_sev, rel=TARGET_RTOL)
    np.testing.assert_array_equal(pp, lam * mu)
    # sd of log(mu) on R is sev_signal_strength (spec §10.3): log mu = const + s * eta~.
    assert sd(np.log(mu)) == pytest.approx(knobs.sev_signal_strength, rel=TOLERANCE)
    factor = 1.0 + knobs.freq_sev_dependence * knobs.frailty_var
    assert severity.dependence_factor == factor
    np.testing.assert_array_equal(mu, severity.mu0(case.X) * factor)
    expected_gamma_0 = (
        math.log(knobs.target_sev)
        - math.log(factor)
        - math.log(
            np.sum(case.exposure * lam * np.exp(knobs.sev_signal_strength * severity.eta(case.X)))
            / np.sum(case.exposure * lam)
        )
    )
    assert severity.gamma_0 == pytest.approx(expected_gamma_0, rel=1e-12, abs=1e-12)
    reference = severity.reference
    assert reference["mean_mu_weighted"] == pytest.approx(knobs.target_sev, rel=TARGET_RTOL)
    assert reference["mean_pp_weighted"] == pytest.approx(
        knobs.target_freq * knobs.target_sev, rel=TARGET_RTOL
    )
    assert reference["sd_log_mu"] == pytest.approx(knobs.sev_signal_strength, rel=TOLERANCE)
    assert reference["n_clipped"] == 0


@pytest.mark.parametrize("sev_signal_strength", [1e-6, 0.3, 1.2, 3.0])
def test_sd_of_log_mu_is_sev_signal_strength(sev_signal_strength: float) -> None:
    case = make_case(2, {"sev_signal_strength": sev_signal_strength}, n_ref=10_000)
    log_mu = np.log(case.severity.mu_true(case.X))
    assert sd(log_mu) == pytest.approx(sev_signal_strength, rel=TOLERANCE)
    np.testing.assert_allclose(
        log_mu - case.severity.gamma_0,
        sev_signal_strength * case.severity.eta(case.X),
        rtol=0,
        atol=1e-12 * (1.0 + abs(case.severity.gamma_0)),
    )


# --- directions ---------------------------------------------------------------------------

SEVERITY_DIRECTIONS = {
    "driver_age": "valley",
    "licence_years": "non-increasing",
    "bonus_malus": "non-decreasing",
    "vehicle_age": "non-increasing",
    "vehicle_power": "non-decreasing",
    "density": "non-increasing",
}
"""The severity directions of spec §10.3: those of the frequency except density."""

GRIDS = {
    name: np.arange(FEATURE_RANGE[name][0], FEATURE_RANGE[name][1] + 1.0)
    for name in NUMERIC_FEATURES
    if name != "density"
} | {"density": np.geomspace(*FEATURE_RANGE["density"], 4_001)}
"""Every integer value of the integer features; a fine geometric grid for density."""


def _check_direction(name: str, curve: np.ndarray, what: Any = None) -> None:
    """`curve`, on increasing values of feature `name`, has the severity direction."""
    # Rounding of sums of O(1) terms; a real violation is many orders larger.
    tolerance = 1e-12 * max(1.0, float(np.abs(curve).max()))
    step = np.diff(curve)
    direction = SEVERITY_DIRECTIONS[name]
    if direction == "non-decreasing":
        assert (step >= -tolerance).all(), (name, what, float(step.min()))
    elif direction == "non-increasing":
        assert (step <= tolerance).all(), (name, what, float(step.max()))
    else:
        signs = [int(value) for value in np.sign(step) if abs(value) > tolerance]
        assert signs == sorted(signs), (name, what, curve)  # -1, ..., -1, +1, ..., +1


def test_severity_directions_agree_with_the_frequency_except_density() -> None:
    for name in NUMERIC_FEATURES:
        if name == "density":
            assert SEVERITY_LINEAR_SIGN[name] == -LINEAR_SIGN[name] == -1
        else:
            assert SEVERITY_LINEAR_SIGN[name] == LINEAR_SIGN[name]
        if SEVERITY_DIRECTIONS[name] != "valley":
            sign = 1 if SEVERITY_DIRECTIONS[name] == "non-decreasing" else -1
            assert SEVERITY_LINEAR_SIGN[name] == sign, name


DIRECTION_SETTINGS: list[tuple[int, dict[str, Any]]] = [
    (1, {}),
    (2, {}),
    (1, {"weights": (0.9, 0.1, 0.0)}),
    (1, {"weights": (0.98, 0.02, 0.0), "step_share": 0.5}),
    (1, {"weights": (0.0, 1.0, 0.0), "step_share": 1.0}),
    (2, {"weights": (0.1, 0.6, 0.3), "step_share": 0.7, "n_interactions": 8}),
]


@pytest.mark.parametrize(("level", "overrides"), DIRECTION_SETTINGS)
def test_severity_main_effects_have_the_severity_directions(
    level: int, overrides: dict[str, Any]
) -> None:
    # Guaranteed by construction (spec §10.3 with §5.3): the main effect of density on the
    # log severity falls, every other one has the direction of the frequency.
    for dgp_seed in range(6):
        world = build_world(resolve_knobs(level, overrides), dgp_seed, n_ref=5_000)
        for name in NUMERIC_FEATURES:
            _check_direction(name, world.severity.main_effect(name, GRIDS[name]), dgp_seed)
        knobs = world.knobs
        if knobs.w_lin > 0.0 or (knobs.w_nonlin > 0.0 and knobs.step_share < 1.0):
            # density enters through lin or the smooth part (not through the steps)
            density = world.severity.main_effect("density", GRIDS["density"])
            assert float(density[0] - density[-1]) > 0.0  # it really falls


def _ceteris_paribus_frame(
    severity: SeverityWorld, policies: pd.DataFrame
) -> tuple[pd.DataFrame, list[Any]]:
    """One row per policy, numeric feature in no severity term and valid value of it."""
    in_terms = () if severity.inter is None else severity.inter.features
    blocks, curves, start = [], [], 0
    for name in NUMERIC_FEATURES:
        if name in in_terms:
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
        portfolio(seed=13, n=6),
        pd.DataFrame(
            {
                "driver_age": [76, 90, 18],
                "licence_years": [0, 0, 0],
                "bonus_malus": [100, 230, 50],
                "vehicle_age": [5, 0, 30],
                "vehicle_power": [7, 15, 4],
                "density": [500.0, 30_000.0, 1.0],
                "vehicle_brand": ["B01", "B05", "B12"],
                "fuel": ["petrol", "diesel", "petrol"],
                "region": ["R01", "R06", "R20"],
            }
        ),
    ],
    ignore_index=True,
)[[*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]].astype(dict.fromkeys(CATEGORICAL_FEATURES, object))
"""Drawn policies and three corners of the feature box."""


def test_mu_true_has_the_severity_direction_of_every_feature_outside_the_terms() -> None:
    # Level 2: for a numeric feature in no term of the severity's inter, the ceteris-paribus
    # curve of log(mu_true) over the whole valid range of the feature has the severity
    # direction, and differences along it are differences of the main effect.
    checked: set[str] = set()
    for dgp_seed in range(20):
        severity = build_world(resolve_knobs(2), dgp_seed, n_ref=5_000).severity
        frame, curves = _ceteris_paribus_frame(severity, DIRECTION_POLICIES)
        log_mu = np.log(severity.mu_true(frame))
        for name, position, rows in curves:
            checked.add(name)
            curve = log_mu[rows]
            _check_direction(name, curve, (dgp_seed, position))
            values = frame[name].to_numpy(dtype=np.float64)[rows]
            effect = severity.main_effect(name, values)
            np.testing.assert_allclose(
                curve - curve[0], effect - effect[0], rtol=0, atol=1e-10, err_msg=name
            )
    assert checked == set(NUMERIC_FEATURES)


def test_density_raises_the_frequency_and_lowers_the_severity(cases: dict[int, Case]) -> None:
    for level in (1, 2):
        world = cases[level].world
        grid = GRIDS["density"]
        frequency = world.main_effect("density", grid)
        severity = world.severity.main_effect("density", grid)
        assert float(frequency[-1] - frequency[0]) > 0.0
        assert float(severity[-1] - severity[0]) < 0.0
        summary = world.severity.reference["main_effects"]["density"]
        density = cases[level].X["density"].to_numpy()
        low, high = np.quantile(density, [0.01, 0.99], method="inverted_cdf")
        # A non-increasing curve has its first maximum at the first grid point.
        assert summary["argmax"] == pytest.approx(float(low), rel=1e-12)
        assert summary["argmin"] > summary["argmax"]
        assert world.reference["main_effects"]["density"]["argmin"] == pytest.approx(
            float(low), rel=1e-12
        )
        assert float(high) >= summary["argmin"]


# --- linear coefficients ------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides", [{}, {"frailty_var": 0.5, "freq_sev_dependence": 0.4}, {"target_sev": 3e7}]
)
def test_level_0_severity_is_log_linear_in_the_glm_design(
    overrides: dict[str, Any], fresh: pd.DataFrame
) -> None:
    case = make_case(0, overrides, n_ref=20_000)
    severity = case.severity
    coefficients = severity.linear_coefficients()
    assert coefficients.shape == (len(DESIGN_COLUMNS),)
    for frame in (case.X, fresh):
        log_mu = np.log(severity.mu_true(frame))
        # log mu = X_lin c exactly up to rounding (spec §10.3): relative 1e-10 of log mu,
        # whose terms are O(10); rounding leaves about 1e-15.
        np.testing.assert_allclose(linear_design(frame)[0].dot(coefficients), log_mu, rtol=1e-10)
    # The severity signs: density lowers the severity, the others are as for the frequency.
    for name in NUMERIC_FEATURES:
        slope = coefficients[DESIGN_SLICES[name].start]
        assert np.sign(slope) == SEVERITY_LINEAR_SIGN[name], name
    factor = severity.dependence_factor
    lin = severity.lin
    assert lin is not None
    scale = severity.knobs.sev_signal_strength / severity.sd_eta
    assert coefficients[0] == pytest.approx(
        severity.gamma_0 + math.log(factor) + scale * lin.design_coefficients()[0], rel=1e-14
    )
    description = severity.to_dict()["linear_coefficients"]
    assert list(description) == list(DESIGN_COLUMNS)
    assert list(description.values()) == coefficients.tolist()


@pytest.mark.parametrize("level", [1, 2])
def test_severity_linear_coefficients_split_off_the_linear_part(
    cases: dict[int, Case], level: int
) -> None:
    case = cases[level]
    severity = case.severity
    knobs = severity.knobs
    rest = np.log(severity.mu_true(case.X)) - linear_design(case.X)[0].dot(
        severity.linear_coefficients()
    )
    expected = (knobs.sev_signal_strength / severity.sd_eta) * (
        math.sqrt(knobs.w_nonlin) * case.parts["nonlin"]
        + (math.sqrt(knobs.w_inter) * case.parts["inter"] if "inter" in case.parts else 0.0)
    )
    np.testing.assert_allclose(rest, expected, rtol=0, atol=1e-10)


def test_severity_linear_coefficients_without_lin_are_the_intercept() -> None:
    knobs = resolve_knobs(1, {"weights": (0.0, 1.0, 0.0), "frailty_var": 1.0})
    severity = build_world(knobs, DGP_SEED, n_ref=5_000).severity
    coefficients = severity.linear_coefficients()
    assert coefficients[0] == severity.gamma_0 + math.log(severity.dependence_factor)
    assert not coefficients[1:].any()


# --- independence from the frequency ------------------------------------------------------


@pytest.mark.parametrize("level", LEVELS)
def test_severity_draws_are_independent_of_the_frequency_draws(
    cases: dict[int, Case], level: int
) -> None:
    world = cases[level].world
    severity = world.severity
    assert world.lin is not None
    assert severity.lin is not None
    # Every magnitude comes from the severity's own stream, none equals the frequency's.
    low, high = COEFFICIENT_RANGE
    for index, name in enumerate(NUMERIC_FEATURES):
        magnitude = float(world_stream(DGP_SEED, "sev_lin", name).uniform(low, high))
        assert severity.lin.coefficients[index] == SEVERITY_LINEAR_SIGN[name] * magnitude
        assert abs(severity.lin.coefficients[index]) != abs(world.lin.coefficients[index])
    for name in CATEGORICAL_FEATURES:
        assert not np.isin(severity.lin.level_effects[name], world.lin.level_effects[name]).any()
    if world.nonlin is not None:
        assert severity.nonlin is not None
        for mine, theirs in zip(severity.nonlin.smooth, world.nonlin.smooth, strict=True):
            assert not np.array_equal(mine.spline.knots, theirs.spline.knots)
            assert mine.weight != theirs.weight
    if world.inter is not None:
        assert severity.inter is not None
        weights = {term.weight for term in world.inter.terms}
        assert not weights & {term.weight for term in severity.inter.terms}
    # The parameters differ, so the severity is not a function of the frequency.
    log_lam = np.log(world.lambda_true(cases[level].X))
    log_mu = np.log(severity.mu_true(cases[level].X))
    correlation = severity.reference["corr_log_lambda_log_mu"]
    assert correlation == pytest.approx(float(np.corrcoef(log_lam, log_mu)[0, 1]), rel=1e-12)
    assert abs(correlation) < 0.99


def test_the_selected_severity_terms_come_from_their_own_streams() -> None:
    # Over twenty worlds the severity selects other terms than the frequency at least once,
    # and each from the permutation of its own stream.
    differ = 0
    for dgp_seed in range(20):
        world = build_world(resolve_knobs(2), dgp_seed, n_ref=2_000)
        assert world.inter is not None
        assert world.severity.inter is not None
        ranks = world_stream(dgp_seed, "sev_inter", "pairs").random(8)
        expected = [int(index) + 1 for index in np.argsort(ranks, kind="stable")[:3]]
        assert [term.index for term in world.severity.inter.terms] == expected
        frequency = [term.index for term in world.inter.terms]
        differ += frequency != expected
    assert differ > 0


# --- the severity does not touch the frequency --------------------------------------------

OTHER_SEVERITY = {
    "target_sev": 5.0,
    "sev_signal_strength": 2.0,
    "severity_family": "lognormal",
    "tail_prob": 0.1,
    "tail_alpha": 1.5,
    "freq_sev_dependence": 0.7,
}


@pytest.mark.parametrize("level", LEVELS)
def test_severity_knobs_do_not_change_the_frequency_part(
    cases: dict[int, Case], fresh: pd.DataFrame, level: int
) -> None:
    base = cases[level].world
    other = build_world(resolve_knobs(level, OTHER_SEVERITY), DGP_SEED)
    np.testing.assert_array_equal(other.lambda_true(fresh), base.lambda_true(fresh))
    assert other.beta_0 == base.beta_0
    assert other.sd_eta == base.sd_eta
    for name in COMPONENTS:
        mine, theirs = getattr(other, name), getattr(base, name)
        assert (mine is None) == (theirs is None)
        if mine is not None:
            assert mine.to_dict() == theirs.to_dict()
    np.testing.assert_array_equal(other.linear_coefficients(), base.linear_coefficients())
    assert dict(other.reference) == dict(base.reference)
    frequency = {key: value for key, value in other.to_dict().items() if key != "severity"}
    assert frequency | {"knobs": base.knobs.to_dict()} == {
        key: value for key, value in base.to_dict().items() if key != "severity"
    }
    assert not np.array_equal(other.mu_true(fresh), base.mu_true(fresh))


# --- dependence on the severity knobs -----------------------------------------------------


def test_target_sev_scales_mu_true_and_nothing_else(fresh: pd.DataFrame) -> None:
    low = build_world(resolve_knobs(2, {"target_sev": 100.0}), DGP_SEED, n_ref=10_000)
    high = build_world(resolve_knobs(2, {"target_sev": 3e6}), DGP_SEED, n_ref=10_000)
    # gamma_0 moves by log(3e4): mu_true is multiplied by 3e4 up to the rounding of gamma_0.
    np.testing.assert_allclose(high.mu_true(fresh) / low.mu_true(fresh), 3e4, rtol=1e-12, atol=0)
    assert high.severity.gamma_0 - low.severity.gamma_0 == pytest.approx(math.log(3e4), rel=1e-13)
    assert high.severity.sd_eta == low.severity.sd_eta
    np.testing.assert_array_equal(high.severity.eta(fresh), low.severity.eta(fresh))


def test_sev_signal_strength_scales_the_log_severity_around_gamma_0(fresh: pd.DataFrame) -> None:
    worlds = [
        build_world(resolve_knobs(1, {"sev_signal_strength": s}), DGP_SEED, n_ref=10_000)
        for s in (0.1, 0.3, 2.5)
    ]
    eta = worlds[0].severity.eta(fresh)
    for world in worlds:
        severity = world.severity
        np.testing.assert_array_equal(severity.eta(fresh), eta)  # the shape is the same
        np.testing.assert_allclose(
            np.log(severity.mu0(fresh)) - severity.gamma_0,
            severity.knobs.sev_signal_strength * eta,
            rtol=0,
            atol=1e-12 * (1.0 + abs(severity.gamma_0)),
        )


@pytest.mark.parametrize("phi", [0.3, 2.0, 10.0])
def test_freq_sev_dependence_moves_mu0_not_mu_true(fresh: pd.DataFrame, phi: float) -> None:
    # mu_true = mu0 (1 + rho phi) is calibrated to target_sev whatever rho is, so rho changes
    # mu0 (the scale of the amounts) by 1 / (1 + rho phi) and leaves mu_true as it is up to
    # the rounding of gamma_0 and of the factor (a few 1e-16).
    base = build_world(resolve_knobs(2, {"frailty_var": phi}), DGP_SEED, n_ref=10_000)
    for rho in (-0.04, 0.5, 1.0):
        world = build_world(
            resolve_knobs(2, {"frailty_var": phi, "freq_sev_dependence": rho}),
            DGP_SEED,
            n_ref=10_000,
        )
        severity = world.severity
        assert severity.dependence_factor == 1.0 + rho * phi
        assert severity.theta_moment == claims.theta_moment(phi, rho)
        np.testing.assert_allclose(world.mu_true(fresh), base.mu_true(fresh), rtol=1e-13)
        np.testing.assert_allclose(
            severity.mu0(fresh), base.mu_true(fresh) / (1.0 + rho * phi), rtol=1e-13
        )
        np.testing.assert_array_equal(world.lambda_true(fresh), base.lambda_true(fresh))


def test_without_frailty_freq_sev_dependence_has_no_effect() -> None:
    descriptions = [
        build_world(
            resolve_knobs(1, {"frailty_var": 0.0, "freq_sev_dependence": rho}), 3, n_ref=5_000
        ).severity.to_dict()
        for rho in (-1.0, 0.0, 0.5, 1.0)
    ]
    assert all(description == descriptions[0] for description in descriptions)
    assert descriptions[0]["dependence_factor"] == 1.0
    assert descriptions[0]["theta_moment"] == 1.0


def test_frailty_var_enters_the_severity_only_through_rho() -> None:
    def severity(phi: float, rho: float) -> SeverityWorld:
        knobs = resolve_knobs(0, {"frailty_var": phi, "freq_sev_dependence": rho})
        return build_world(knobs, 3, n_ref=5_000).severity

    reference = severity(0.0, 0.0).to_dict()
    for phi in (5e-324, 0.3, 10.0):
        assert severity(phi, 0.0).to_dict() == reference  # rho = 0: no effect of phi
    tiny = severity(5e-324, 0.5)  # a subnormal phi is raised to the smallest normal float
    assert tiny.dependence_factor == claims.dependence_factor(5e-324, 0.5) == 1.0
    assert tiny.theta_moment == claims.theta_moment(5e-324, 0.5)
    moved = severity(2.0, 0.5)
    assert moved.dependence_factor == 2.0
    assert moved.gamma_0 == pytest.approx(reference["gamma_0"] - math.log(2.0), rel=1e-14)


@pytest.mark.parametrize(
    "overrides",
    [
        {"severity_family": "lognormal"},
        {"tail_prob": 0.05, "tail_alpha": 2.5},
        {"severity_family": "lognormal", "tail_prob": 0.5, "tail_alpha": 1.01},
        {"tail_alpha": 20.0},
    ],
)
def test_claim_size_knobs_change_only_the_recorded_constants(
    cases: dict[int, Case], fresh: pd.DataFrame, overrides: dict[str, Any]
) -> None:
    base = cases[1].world.severity
    severity = build_world(resolve_knobs(1, overrides), DGP_SEED).severity
    np.testing.assert_array_equal(severity.mu_true(fresh), base.mu_true(fresh))
    knobs = severity.knobs
    assert severity.family == knobs.severity_family
    assert (severity.tail_prob, severity.tail_alpha) == (knobs.tail_prob, knobs.tail_alpha)
    assert severity.gamma_shape == claims.GAMMA_SHAPE
    assert severity.lognormal_sigma == claims.LOGNORMAL_SIGMA
    threshold = claims.tail_threshold(knobs.severity_family, knobs.tail_prob)
    assert severity.tail_threshold == threshold
    assert (severity.tail_threshold is None) == (knobs.tail_prob == 0.0)
    assert severity.tail_normaliser == claims.tail_normaliser(
        knobs.severity_family, knobs.tail_prob, knobs.tail_alpha
    )
    description = severity.to_dict()
    expected = base.to_dict() | {
        "tail_threshold": description["tail_threshold"],
        "tail_normaliser": description["tail_normaliser"],
    }
    assert description == expected


# --- determinism and serialisation --------------------------------------------------------


def test_two_builds_are_identical(cases: dict[int, Case], fresh: pd.DataFrame) -> None:
    again = build_world(resolve_knobs(2), DGP_SEED)
    assert again.severity == cases[2].severity
    np.testing.assert_array_equal(again.mu_true(fresh), cases[2].world.mu_true(fresh))
    other = build_world(resolve_knobs(2), DGP_SEED + 1, n_ref=5_000)
    assert other.severity != cases[2].severity


def test_round_trip_through_a_dict_and_through_json(
    cases: dict[int, Case], rich: Case, fresh: pd.DataFrame
) -> None:
    for case in (*cases.values(), rich):
        world = case.world
        mu, pp = world.mu_true(fresh), world.pp_true(fresh)
        description = world.to_dict()
        text = json.dumps(description, allow_nan=False)
        for clone in (World.from_dict(description), World.from_dict(json.loads(text))):
            assert clone == world
            assert clone.severity == world.severity
            assert clone.to_dict() == description
            np.testing.assert_array_equal(clone.mu_true(fresh), mu)
            np.testing.assert_array_equal(clone.pp_true(fresh), pp)
            np.testing.assert_array_equal(
                clone.severity.linear_coefficients(), world.severity.linear_coefficients()
            )
        data = json.loads(json.dumps(world.severity.to_dict()))
        clone_severity = SeverityWorld.from_dict(data, knobs=world.knobs)
        assert clone_severity == world.severity
        np.testing.assert_array_equal(clone_severity.mu_true(fresh), mu)


def test_severity_description_follows_the_card_layout(rich: Case) -> None:
    description = rich.severity.to_dict()
    assert list(description) == [
        "components",
        "sd_eta",
        "gamma_0",
        "log_clip",
        "gamma_shape",
        "lognormal_sigma",
        "tail_threshold",
        "tail_normaliser",
        "theta_moment",
        "dependence_factor",
        "linear_coefficients",
        "reference",
    ]
    assert list(description["components"]) == list(COMBINE_ORDER)
    for name in COMPONENTS:
        assert description["components"][name]["target"] == "severity"
        # The frequency components keep their v0.1 layout, without a target.
        assert "target" not in rich.world.to_dict()["components"][name]
    # Without vehicle-model and postcode weights the two blocks are None (spec §12.11).
    assert description["components"]["vehicle_model"] is None
    assert description["components"]["postcode"] is None
    assert description["log_clip"] == LOG_CLIP
    assert description["tail_threshold"] == claims.tail_threshold("lognormal", 0.05)
    assert description["dependence_factor"] == 1.0 + 0.6 * 0.8
    assert list(description["reference"]) == [
        "mean_mu_weighted",
        "mean_mu",
        "sd_log_mu",
        "min_mu",
        "max_mu",
        "mu_quantiles",
        "mean_pp_weighted",
        "corr_log_lambda_log_mu",
        "shares",
        "main_effects",
        "n_clipped",
    ]


@pytest.mark.parametrize("level", LEVELS)
def test_reference_summary_of_the_severity(cases: dict[int, Case], level: int) -> None:
    case = cases[level]
    summary = case.severity.reference
    mu = case.severity.mu_true(case.X)
    assert summary["mean_mu"] == pytest.approx(float(mu.mean()), rel=1e-12)
    assert summary["min_mu"] == float(np.min(mu))
    assert summary["max_mu"] == float(np.max(mu))
    quantiles = summary["mu_quantiles"]
    assert list(quantiles) == ["0.01", "0.25", "0.5", "0.75", "0.99"]
    assert summary["min_mu"] <= quantiles["0.01"] <= quantiles["0.5"] <= quantiles["0.99"]
    assert quantiles["0.99"] <= summary["max_mu"]
    shares = summary["shares"]
    assert list(shares) == ["linear", "nonlinear", "vehicle_model", "postcode", "interaction"]
    assert (shares["vehicle_model"], shares["postcode"]) == (0.0, 0.0)
    assert sum(shares.values()) == pytest.approx(1.0, abs=1e-12)
    assert all(-1e-9 <= value <= 1.0 + 1e-9 for value in shares.values())
    if level == 0:
        assert shares["linear"] == pytest.approx(1.0, abs=1e-9)
    if case.severity.inter is None:
        assert shares["interaction"] == 0.0
    else:
        assert shares["interaction"] > 0.05
    assert list(summary["main_effects"]) == list(NUMERIC_FEATURES)
    for name, entry in summary["main_effects"].items():
        assert entry["log_range"] > 0.0, name
        effect = case.severity.main_effect(name, [entry["argmin"], entry["argmax"]])
        assert float(effect[1] - effect[0]) == pytest.approx(entry["log_range"], rel=1e-9)
    with pytest.raises(TypeError):
        summary["n_clipped"] = 1  # type: ignore[index]


# --- evaluation ---------------------------------------------------------------------------


@pytest.mark.parametrize("level", LEVELS)
def test_mu_true_is_finite_positive_and_evaluated_row_by_row(
    cases: dict[int, Case], fresh: pd.DataFrame, level: int
) -> None:
    world = cases[level].world
    mu = world.mu_true(fresh)
    assert mu.dtype == np.float64
    assert mu.shape == (len(fresh),)
    assert np.isfinite(mu).all()
    assert (mu >= MIN_MU).all()
    rows = [5, 17, 1_000, 19_999]
    np.testing.assert_array_equal(world.mu_true(fresh.iloc[rows]), mu[rows])
    plain = fresh[[*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]]
    np.testing.assert_array_equal(world.mu_true(plain), mu)  # noise columns are ignored
    assert world.mu_true(fresh.head(0)).shape == (0,)
    np.testing.assert_array_equal(world.pp_true(fresh), world.lambda_true(fresh) * mu)


def test_mu_true_validates_the_features(cases: dict[int, Case], fresh: pd.DataFrame) -> None:
    world = cases[2].world
    with pytest.raises(TypeError, match="DataFrame"):
        world.mu_true(fresh.to_numpy())
    with pytest.raises(ValueError, match="lacks the columns"):
        world.mu_true(fresh.drop(columns="region"))
    with pytest.raises(ValueError, match="range"):
        world.severity.mu_true(fresh.assign(driver_age=17))
    with pytest.raises(ValueError, match="range"):
        world.pp_true(fresh.assign(density=0.5))
    # A feature that no severity component reads is validated too.
    knobs = resolve_knobs(2, {"weights": (0.0, 0.0, 1.0), "n_interactions": 1})
    severity = build_world(knobs, DGP_SEED, n_ref=2_000).severity
    assert severity.inter is not None
    outside = next(name for name in NUMERIC_FEATURES if name not in severity.inter.features)
    with pytest.raises(ValueError, match="range"):
        severity.mu_true(fresh.assign(**{outside: -1.0}))


def test_main_effect_validates_its_arguments(cases: dict[int, Case]) -> None:
    severity = cases[1].severity
    with pytest.raises(ValueError, match="not a numeric feature"):
        severity.main_effect("region", [1.0])
    with pytest.raises(ValueError, match="one-dimensional"):
        severity.main_effect("driver_age", [[30.0]])
    with pytest.raises(ValueError, match="range"):
        severity.main_effect("driver_age", [17.0])


def _corner_policies() -> pd.DataFrame:
    """Every corner of the box of valid numeric values, with all levels represented."""
    corners = np.array(list(itertools.product(*(FEATURE_RANGE[name] for name in NUMERIC_FEATURES))))
    frame = pd.DataFrame(corners, columns=list(NUMERIC_FEATURES))
    for name in CATEGORICAL_FEATURES:
        levels = CATEGORIES[name]
        frame[name] = [levels[index % len(levels)] for index in range(len(frame))]
    return frame


CORNERS = _corner_policies()


@st.composite
def severity_overrides(draw: st.DrawFn) -> dict[str, Any]:
    kind = draw(st.sampled_from([(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), None]))
    weights = kind if kind is not None else (0.3, 0.3, 0.4)
    order = draw(st.sampled_from([2, 3]))
    phi = draw(st.sampled_from([0.0, 5e-324, 0.3, 10.0]))
    lowest = -1.0 if phi == 0.0 else max(-1.0, -1.0 / (2.0 * phi) + 1e-9)
    return {
        "target_freq": draw(st.sampled_from([1e-6, 0.1, 2.0])),
        "signal_strength": draw(st.sampled_from([0.01, 0.6, 3.0])),
        "weights": weights,
        "n_interactions": draw(st.integers(1, MAX_INTERACTIONS[order])),
        "interaction_order": order,
        "step_share": draw(st.sampled_from([0.0, 0.5, 1.0])),
        "frailty_var": phi,
        "target_sev": draw(st.sampled_from([1e-6, 2000.0, 1e9]) | st.floats(1e-3, 1e6)),
        "sev_signal_strength": draw(st.sampled_from([1e-6, 0.3, 3.0]) | st.floats(0.01, 3.0)),
        "severity_family": draw(st.sampled_from(["gamma", "lognormal"])),
        "tail_prob": draw(st.sampled_from([0.0, 1e-300, 0.05, 0.5])),
        "tail_alpha": draw(st.sampled_from([1.0 + 1e-9, 2.5, 20.0])),
        "freq_sev_dependence": draw(st.sampled_from([lowest, 0.0, 1.0]) | st.floats(lowest, 1.0)),
    }


@settings(max_examples=25)
@given(overrides=severity_overrides(), dgp_seed=DGP_SEEDS)
def test_mu_true_is_finite_and_positive_for_every_valid_knob_setting(
    overrides: dict[str, Any], dgp_seed: int
) -> None:
    knobs = resolve_knobs(2, overrides)
    world = build_world(knobs, dgp_seed, n_ref=2_000)
    frame, exposure = world.reference_sample()
    with np.errstate(all="raise"):
        values = [world.mu_true(frame), world.mu_true(CORNERS), world.pp_true(CORNERS)]
    for value in values:
        assert np.isfinite(value).all()
        assert (value > 0.0).all()
    weight = exposure * world.lambda_true(frame)
    weighted = float(np.sum(weight * values[0]) / np.sum(weight))
    assert weighted == pytest.approx(knobs.target_sev, rel=TARGET_RTOL)
    for name in NUMERIC_FEATURES:
        _check_direction(name, world.severity.main_effect(name, GRIDS[name]))
    assert World.from_dict(json.loads(json.dumps(world.to_dict()))) == world


# --- rank and conditioning ----------------------------------------------------------------

# As for the frequency (test_world): the severity designs are full rank by construction and
# a degenerate one raises WorldError. Measured over these settings with dgp_seed 0-9 on
# 20,000 policies: largest condition number 22.8 (the frequency's: 23). The guard of 100 is
# four times that and two orders of magnitude below MAX_CONDITION.
CONDITION_GUARD = 100.0

CONDITION_SETTINGS: dict[str, dict[str, Any]] = {
    "level 2": {},
    "all pairs": {"n_interactions": 8, "step_share": 0.5},
    "all triples": {"n_interactions": 4, "interaction_order": 3},
    "no lin": {"n_interactions": 8, "weights": (0.0, 0.5, 0.5)},
    "no nonlin": {"n_interactions": 8, "weights": (0.5, 0.0, 0.5)},
    "steps only": {"n_interactions": 8, "step_share": 1.0},
    "inter only": {"n_interactions": 8, "weights": (0.0, 0.0, 1.0)},
    "triples, steps only": {"n_interactions": 4, "interaction_order": 3, "step_share": 1.0},
}


def _conditions(severity: SeverityWorld) -> list[float]:
    values: list[float] = []
    if severity.nonlin is not None:
        values.extend(shape.condition for shape in severity.nonlin.smooth)
    if severity.inter is not None:
        values.append(severity.inter.condition)
    return values


def _check_conditioned(case: Case) -> None:
    conditions = _conditions(case.severity)
    assert conditions
    assert all(1.0 <= value < CONDITION_GUARD for value in conditions), conditions
    for name, z in case.parts.items():
        assert abs(float(z.mean())) < TOLERANCE, name
        assert abs(sd(z) - 1.0) < TOLERANCE, name
    assert case.severity.reference["n_clipped"] == 0


@pytest.mark.parametrize("label", list(CONDITION_SETTINGS))
@pytest.mark.parametrize("dgp_seed", [0, 1])
def test_severity_designs_are_full_rank_and_well_conditioned(label: str, dgp_seed: int) -> None:
    _check_conditioned(make_case(2, CONDITION_SETTINGS[label], dgp_seed=dgp_seed, n_ref=20_000))


@pytest.mark.slow
@pytest.mark.parametrize("label", list(CONDITION_SETTINGS))
def test_severity_conditioning_on_the_full_reference_sample(label: str) -> None:
    for dgp_seed in range(1000, 1004):
        _check_conditioned(make_case(2, CONDITION_SETTINGS[label], dgp_seed=dgp_seed))


# --- validation ---------------------------------------------------------------------------


def test_severity_world_validates_its_parts(cases: dict[int, Case], rich: Case) -> None:
    severity = cases[2].severity
    replace = dataclasses.replace
    with pytest.raises(TypeError, match="Knobs"):
        replace(severity, knobs=severity.knobs.to_dict())
    with pytest.raises(ValueError, match="positive weight"):
        replace(severity, inter=None)
    with pytest.raises(ValueError, match="for the frequency"):
        replace(severity, lin=cases[2].world.lin)
    with pytest.raises(ValueError, match="step_share"):
        replace(severity, knobs=resolve_knobs(2, {"step_share": 0.5}))
    with pytest.raises(ValueError, match="interaction_order"):
        replace(severity, knobs=resolve_knobs(2, {"n_interactions": 2}))
    with pytest.raises(ValueError, match="sd_eta"):
        replace(severity, sd_eta=0.0)
    with pytest.raises(ValueError, match="gamma_0"):
        replace(severity, gamma_0=math.nan)
    with pytest.raises(ValueError, match="body constants"):
        replace(severity, gamma_shape=2.0)
    with pytest.raises(ValueError, match="tail_threshold must be None"):
        replace(severity, tail_threshold=3.0)
    with pytest.raises(ValueError, match="dependence_factor"):
        replace(severity, dependence_factor=math.nextafter(1.0, 2.0))
    with pytest.raises(TypeError, match="mapping"):
        replace(severity, reference=[1, 2])
    tailed = rich.severity
    assert tailed.tail_threshold is not None
    with pytest.raises(ValueError, match="missing"):
        replace(tailed, tail_threshold=None)
    # The constants that depend on special functions are compared with a relative tolerance.
    nearby = tailed.tail_threshold * (1.0 + CONSTANT_RTOL / 10.0)
    assert replace(tailed, tail_threshold=nearby).tail_threshold == nearby
    with pytest.raises(ValueError, match="tail_threshold"):
        replace(tailed, tail_threshold=tailed.tail_threshold * (1.0 + 1e-9))
    with pytest.raises(ValueError, match="tail_normaliser"):
        replace(tailed, tail_normaliser=tailed.tail_normaliser * (1.0 + 1e-9))
    with pytest.raises(ValueError, match="theta_moment"):
        replace(tailed, theta_moment=tailed.theta_moment * (1.0 + 1e-9))
    with pytest.raises(AttributeError):
        severity.gamma_0 = 0.0  # type: ignore[misc]
    assert severity != "severity"


def test_from_dict_validates_the_description(cases: dict[int, Case]) -> None:
    severity = cases[2].severity
    knobs = severity.knobs
    data = severity.to_dict()
    with pytest.raises(TypeError, match="mapping"):
        SeverityWorld.from_dict([], knobs=knobs)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Knobs"):
        SeverityWorld.from_dict(data, knobs=knobs.to_dict())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="lacks the key 'gamma_0'"):
        SeverityWorld.from_dict({k: v for k, v in data.items() if k != "gamma_0"}, knobs=knobs)
    with pytest.raises(ValueError, match="log_clip"):
        SeverityWorld.from_dict(data | {"log_clip": 100.0}, knobs=knobs)
    unmarked = json.loads(json.dumps(data))
    del unmarked["components"]["nonlin"]["target"]
    with pytest.raises(ValueError, match="not marked"):
        SeverityWorld.from_dict(unmarked, knobs=knobs)
    swapped = json.loads(json.dumps(data))
    swapped["components"]["lin"] = cases[2].world.to_dict()["components"]["lin"]
    with pytest.raises(ValueError, match="not marked"):
        SeverityWorld.from_dict(swapped, knobs=knobs)
    with pytest.raises(ValueError, match="tail_threshold is missing"):
        SeverityWorld.from_dict(data, knobs=resolve_knobs(2, {"tail_prob": 0.1}))
    dependent = resolve_knobs(2, {"frailty_var": 1.0, "freq_sev_dependence": 0.5})
    with pytest.raises(ValueError, match=r"theta_moment .* does not match the knobs"):
        SeverityWorld.from_dict(data, knobs=dependent)
    world = cases[2].world.to_dict()
    del world["severity"]
    with pytest.raises(ValueError, match="lacks the key 'severity'"):
        World.from_dict(world)


def test_world_checks_its_severity_part(cases: dict[int, Case]) -> None:
    world = cases[2].world
    other = build_world(resolve_knobs(2, {"target_sev": 10.0}), DGP_SEED, n_ref=2_000)
    with pytest.raises(ValueError, match="knobs of the world"):
        dataclasses.replace(world, severity=other.severity)
    with pytest.raises(TypeError, match="SeverityWorld"):
        dataclasses.replace(world, severity=world.severity.to_dict())  # type: ignore[arg-type]
    assert world.severity.lin is not None
    with pytest.raises(ValueError, match="for the severity"):
        dataclasses.replace(world, lin=world.severity.lin)


def test_build_severity_validates_its_arguments(cases: dict[int, Case]) -> None:
    case = cases[0]
    reference = Reference(case.X, case.exposure)
    lam = case.world.lambda_true(case.X)
    knobs = case.world.knobs
    assert build_severity(knobs, DGP_SEED, reference, lam) == case.severity
    with pytest.raises(TypeError, match="Knobs"):
        build_severity(knobs.to_dict(), DGP_SEED, reference, lam)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="dgp_seed"):
        build_severity(knobs, 1.5, reference, lam)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Reference"):
        build_severity(knobs, DGP_SEED, case.X, lam)
    with pytest.raises(ValueError, match="lambda_ref"):
        build_severity(knobs, DGP_SEED, reference, lam[:-1])
    with pytest.raises(ValueError, match="lambda_ref"):
        build_severity(knobs, DGP_SEED, reference, np.where(np.arange(len(lam)) == 3, 0.0, lam))


def test_severity_components_rebuild_only_as_severity_components(cases: dict[int, Case]) -> None:
    # The severity components know their target; built for the frequency with the severity
    # streams they would be refused, and the other way round.
    case = cases[1]
    reference = Reference(case.X, case.exposure)
    lin = build_lin(DGP_SEED, reference, target="severity")
    nonlin = build_nonlin(DGP_SEED, reference, 0.0, target="severity")
    assert case.severity.lin is not None
    assert case.severity.nonlin is not None
    assert lin.to_dict() == case.severity.lin.to_dict()
    assert nonlin.to_dict() == case.severity.nonlin.to_dict()
    with pytest.raises(ValueError, match="frequency signs"):
        dataclasses.replace(lin, target="frequency")
    with pytest.raises(ValueError, match="shape and step function"):
        dataclasses.replace(nonlin, target="frequency")


@pytest.mark.parametrize(
    "overrides",
    [
        # log lambda exactly constant on R: exp of a tiny spread rounds to one value
        {"target_freq": 1.0, "signal_strength": 1e-200},
        # log mu exactly constant on R
        {"target_sev": 1.0, "sev_signal_strength": 1e-200},
    ],
)
def test_correlation_of_a_constant_truth_is_zero(overrides):
    # Found by the property test: np.corrcoef divided by a zero sd (a RuntimeWarning, an
    # error under the test settings) and the card then refused the NaN.
    world = build_world(resolve_knobs(0, overrides), 3)
    reference = world.severity.reference
    assert reference["corr_log_lambda_log_mu"] == 0.0
    assert World.from_dict(json.loads(json.dumps(world.to_dict()))) == world
