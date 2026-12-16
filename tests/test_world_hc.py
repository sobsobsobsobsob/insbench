"""Tests of the world with vehicle models and postcodes (spec §12.3-§12.6).

Until the v0.3 knobs are wired into `resolve_knobs` (the temporary gate of
`insbench.config`), the knobs of these tests are built with
``dataclasses.replace`` on a resolved level and passed to `build_world`
directly.
"""

import json
import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
import pytest

import insbench.components.highcard as highcard_module
import insbench.components.inter as inter_module
import insbench.components.lin as lin_module
import insbench.components.nonlin as nonlin_module
import insbench.components.spatial as spatial_module
import insbench.geography as geography_module
import insbench.world as world_module
from insbench import config
from insbench.ceilings import additive_class_design
from insbench.components import Reference, WorldError
from insbench.components._features import (
    SHARE_KEYS,
    additive_share,
    linear_share,
    variance_shares,
)
from insbench.components.highcard import BRAND_STREAMS, build_vehicle_model
from insbench.components.spatial import build_postcode, spatial_field, torus_sides
from insbench.config import Knobs, resolve_knobs
from insbench.geography import (
    draw_postcodes,
    geometry,
    postcode_categorical,
    reference_postcodes,
)
from insbench.portfolio import (
    CATEGORIES,
    FEATURES,
    NUMERIC_FEATURES,
    category_codes,
    linear_design,
    sample_features,
    sample_vehicle_models,
    vehicle_model_catalogue,
)
from insbench.rng import sample_stream, world_stream
from insbench.world import (
    COMBINE_ORDER,
    COMPONENTS,
    HIGH_CARDINALITY_COMPONENTS,
    N_REF,
    World,
    build_world,
    reference_sample,
)

DGP_SEED = 7
HC_KEYS = ("n_vehicle_models", "vehicle_model_weight", "n_postcodes", "postcode_weight")
LEVEL_3 = {
    "n_vehicle_models": 400,
    "vehicle_model_weight": 0.15,
    "n_postcodes": 2000,
    "spatial_range": 0.15,
    "postcode_weight": 0.15,
}
"""The high-cardinality knobs of the provisional level-3 preset (spec §12.7)."""

# Moments on R: the components are standardised on R by construction, so their mean and sd
# differ from 0 and 1 only by rounding, about 1e-15 on 200,000 policies; 1e-9 is the margin
# of tests/test_world.py.
TOLERANCE = 1e-9

# target_freq and signal_strength hold on R by construction (spec §5.5). beta_0 is a float
# with |beta_0| < 3, so exp(beta_0 + ...) carries a relative rounding of a few 1e-16, and
# the pairwise sums over 200,000 terms add a few 1e-16 more; log(lambda) recovers
# s * eta / sd_eta to an absolute 1e-15, against an sd of 0.6. Measured errors are below
# 1e-14; 1e-12 leaves a factor of 100.
CALIBRATION_RTOL = 1e-12


def knobs_of(level: int, **overrides: Any) -> Knobs:
    """Resolved knobs of a level with v0.3 knobs set past the temporary gate of config."""
    return replace(resolve_knobs(level), **overrides)


def hc_knobs(level: int = 2, **overrides: Any) -> Knobs:
    return knobs_of(level, **(LEVEL_3 | overrides))


@dataclass(frozen=True)
class Case:
    """A world with its reference sample and the components evaluated on it."""

    world: World
    X: pd.DataFrame
    exposure: np.ndarray
    parts: dict[str, np.ndarray]


def make_case(knobs: Knobs, dgp_seed: int = DGP_SEED, n_ref: int = N_REF) -> Case:
    world = build_world(knobs, dgp_seed, n_ref=n_ref)
    frame, exposure = world.reference_sample()
    return Case(world, frame, exposure, world.components(frame))


def portfolio(
    seed: int, n: int, *, n_vehicle_models: int = 400, n_postcodes: int = 2000
) -> pd.DataFrame:
    """Fresh policies with both high-cardinality columns, from the sample streams."""

    def stream(name: str) -> np.random.Generator:
        return sample_stream(seed, "features", name)

    frame = sample_features(stream, n, dependence_strength=1.0)
    frame["vehicle_model"] = sample_vehicle_models(stream, frame["vehicle_brand"], n_vehicle_models)
    latent = stream("density").standard_normal(n)
    region = category_codes("region", frame["region"])
    codes = draw_postcodes(seed, region, latent, n_postcodes, dependence_strength=1.0)
    frame["postcode"] = postcode_categorical(codes, n_postcodes)
    return frame


def sd(values: np.ndarray) -> float:
    return math.sqrt(float(np.mean((values - np.mean(values)) ** 2)))


def r_squared(design: np.ndarray, target: np.ndarray) -> float:
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    residual = target - design.dot(coef)
    return 1.0 - sd(residual) ** 2 / sd(target) ** 2


@pytest.fixture(scope="module")
def level3() -> Case:
    """The level-3 preset (level 2 plus the high-cardinality knobs) on the full R."""
    return make_case(hc_knobs())


@pytest.fixture(scope="module")
def level2() -> Case:
    """Level 2 of the same dgp_seed on the full R."""
    return make_case(resolve_knobs(2))


@pytest.fixture(scope="module")
def fresh() -> pd.DataFrame:
    return portfolio(seed=3, n=20_000)


# --- levels 0-2 are unchanged (spec §12, "the defaults switch everything off") -------------


def test_level_3_knobs_are_level_2_plus_the_high_cardinality_knobs() -> None:
    assert hc_knobs() == config._LEVEL_3_KNOBS
    assert (*COMPONENTS, *HIGH_CARDINALITY_COMPONENTS) == COMBINE_ORDER
    assert HIGH_CARDINALITY_COMPONENTS == ("vehicle_model", "postcode")
    assert SHARE_KEYS == ("linear", "nonlinear", "vehicle_model", "postcode", "interaction")


# sd_eta, beta_0 and the three shares of v0.2 (commit 83eede1) at dgp_seed 3 on 5,000
# reference policies, printed with repr. The new code gives them bit for bit on the platform
# where they were recorded; elsewhere LAPACK may differ in the last bits, within the 1e-10
# reproducibility budget of the truth (spec §2), which bounds the tolerances below.
V02 = {
    0: (1.0, -2.495323825652656, (1.0, 0.0, 0.0)),
    1: (1.1295557716487479, -2.5854783380429174, (0.7557096080222283, 0.2442903919777717, 0.0)),
    2: (
        1.1502839402519693,
        -2.5099234814333493,
        (0.6365545589754906, 0.07850083079936188, 0.2849446102251475),
    ),
}


@pytest.mark.parametrize("level", [0, 1, 2])
def test_levels_0_to_2_keep_the_v02_truth(level: int) -> None:
    case = make_case(resolve_knobs(level), dgp_seed=3, n_ref=5_000)
    world = case.world
    assert (world.vehicle_model, world.postcode) == (None, None)
    assert (world.severity.vehicle_model, world.severity.postcode) == (None, None)
    assert list(case.X.columns) == list(FEATURES)
    sd_eta, beta_0, shares = V02[level]
    assert world.sd_eta == pytest.approx(sd_eta, rel=1e-10)
    assert world.beta_0 == pytest.approx(beta_0, rel=1e-10)
    stored = world.reference["shares"]
    assert list(stored) == list(SHARE_KEYS)
    assert (stored["vehicle_model"], stored["postcode"]) == (0.0, 0.0)
    old = (stored["linear"], stored["nonlinear"], stored["interaction"])
    assert old == pytest.approx(shares, abs=1e-10)
    # The v0.2 operations, written out: the sum of the three parts in the order of the knob
    # weights, and the shares from linear_share and additive_share.
    weights = dict(zip(COMPONENTS, world.knobs.weights, strict=True))
    raw = None
    for name, z in case.parts.items():
        term = math.sqrt(weights[name]) * z
        raw = term if raw is None else raw + term
    assert raw is not None
    np.testing.assert_array_equal(world.eta(case.X), raw / world.sd_eta)
    reference = Reference(case.X, case.exposure)
    linear = linear_share(reference, raw)
    additive = additive_share(reference, raw) if world.inter is not None else 1.0
    assert old == (linear, additive - linear, 1.0 - additive)


@pytest.mark.parametrize("level", [0, 2])
def test_redundant_high_cardinality_columns_leave_the_world_unchanged(
    level: int, fresh: pd.DataFrame
) -> None:
    # Spec §12.3: a count whose weight is 0 adds nothing to R, no component reads the column,
    # and the truth function is that of the task without the knob.
    base = build_world(resolve_knobs(level), 3, n_ref=5_000)
    redundant = knobs_of(level, n_vehicle_models=2000, n_postcodes=5000, spatial_range=0.4)
    world = build_world(redundant, 3, n_ref=5_000)
    frame, _ = world.reference_sample()
    assert list(frame.columns) == list(FEATURES)
    assert {**world.to_dict(), "knobs": None} == {**base.to_dict(), "knobs": None}
    lam = base.lambda_true(fresh)
    np.testing.assert_array_equal(world.lambda_true(fresh), lam)
    np.testing.assert_array_equal(world.pp_true(fresh), base.pp_true(fresh))
    garbage = fresh.assign(vehicle_model="not a model", postcode=np.nan)
    np.testing.assert_array_equal(world.lambda_true(garbage), lam)
    np.testing.assert_array_equal(world.lambda_true(fresh[list(FEATURES)]), lam)


# --- the reference sample (spec §12.3) -----------------------------------------------------


def test_reference_sample_gains_the_high_cardinality_columns() -> None:
    base, base_exposure = reference_sample(11, n_ref=3_000)
    frame, exposure = reference_sample(11, n_ref=3_000, n_vehicle_models=400, n_postcodes=2000)
    assert list(frame.columns) == [*FEATURES, "vehicle_model", "postcode"]
    # The base columns and the exposure are those of v0.2 for every count.
    pd.testing.assert_frame_equal(frame[list(FEATURES)], base)
    np.testing.assert_array_equal(exposure, base_exposure)
    only_postcodes, _ = reference_sample(11, n_ref=3_000, n_postcodes=2000)
    assert list(only_postcodes.columns) == [*FEATURES, "postcode"]
    pd.testing.assert_series_equal(only_postcodes["postcode"], frame["postcode"])
    # The same samplers as the portfolio's, on the world streams ref/vehicle_model and
    # ref/postcode at d = 1 with R's own density position (the normal of ref/density).
    models = sample_vehicle_models(
        lambda name: world_stream(11, "ref", name), base["vehicle_brand"], 400
    )
    pd.testing.assert_series_equal(frame["vehicle_model"], pd.Series(models, name="vehicle_model"))
    latent = world_stream(11, "ref", "density").standard_normal(3_000)
    codes = reference_postcodes(11, category_codes("region", base["region"]), latent, 2000)
    np.testing.assert_array_equal(frame["postcode"].cat.codes.to_numpy(), codes)
    assert list(frame["postcode"].cat.categories) == list(geometry(2000).labels)
    # Nested: every model lies in its policy's brand and every postcode in its region.
    catalogue = vehicle_model_catalogue(400)
    np.testing.assert_array_equal(
        catalogue.brand_codes[frame["vehicle_model"].cat.codes.to_numpy()],
        category_codes("vehicle_brand", frame["vehicle_brand"]),
    )
    np.testing.assert_array_equal(
        geometry(2000).region[codes], category_codes("region", frame["region"])
    )
    # A smaller R is a prefix of a larger one, high-cardinality columns included.
    shorter, shorter_exposure = reference_sample(
        11, n_ref=1_000, n_vehicle_models=400, n_postcodes=2000
    )
    pd.testing.assert_frame_equal(shorter, frame.head(1_000))
    np.testing.assert_array_equal(shorter_exposure, exposure[:1_000])


def test_reference_sample_validates_the_counts() -> None:
    # NumPy integers are accepted like the other counts of the package.
    numpy_counts: dict[str, Any] = {"n_vehicle_models": np.int64(24), "n_postcodes": np.int32(200)}
    frame, _ = reference_sample(1, n_ref=1_000, **numpy_counts)
    assert list(frame.columns)[-2:] == ["vehicle_model", "postcode"]
    with pytest.raises(ValueError, match="n_vehicle_models must be 0 or an integer from 24 to "):
        reference_sample(1, n_ref=1_000, n_vehicle_models=23)
    with pytest.raises(ValueError, match=r"n_vehicle_models must be 0 .* 2000, got 2001"):
        reference_sample(1, n_ref=1_000, n_vehicle_models=2001)
    with pytest.raises(ValueError, match="n_postcodes must be 0 or an integer from 200 to 5000"):
        reference_sample(1, n_ref=1_000, n_postcodes=199)
    with pytest.raises(TypeError, match="n_vehicle_models must be an int, got float"):
        reference_sample(1, n_ref=1_000, n_vehicle_models=400.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="n_postcodes must be an int, got bool"):
        reference_sample(1, n_ref=1_000, n_postcodes=True)


def test_world_reference_sample_has_the_columns_of_the_truth_only() -> None:
    # A world passes its count only when the weight is positive (spec §12.3).
    for overrides, columns in (
        ({"postcode_weight": 0.0}, ["vehicle_model"]),
        ({"vehicle_model_weight": 0.0}, ["postcode"]),
        ({}, ["vehicle_model", "postcode"]),
    ):
        world = build_world(hc_knobs(0, **overrides), 5, n_ref=3_000)
        frame, _ = world.reference_sample()
        assert list(frame.columns) == [*FEATURES, *columns]
        expected, _ = reference_sample(
            5,
            n_ref=3_000,
            n_vehicle_models=400 if "vehicle_model" in columns else 0,
            n_postcodes=2000 if "postcode" in columns else 0,
        )
        pd.testing.assert_frame_equal(frame, expected)


# --- components, eta and calibration (spec §12.4-§12.6) -----------------------------------


def test_high_cardinality_components_are_standardised_on_reference(level3: Case) -> None:
    world, frame = level3.world, level3.X
    assert list(level3.parts) == list(COMBINE_ORDER)
    for name, z in level3.parts.items():
        assert abs(float(z.mean())) < TOLERANCE, name
        assert abs(sd(z) - 1.0) < TOLERANCE, name
    # z_vm is the deviation within the brand and z_pc within the region: their sums over
    # the policies of each brand (region) vanish up to rounding (spec §12.4, §12.5). Each sum
    # has at most 200,000 terms of size about 3 with a rounding of 1e-16 each.
    brand = category_codes("vehicle_brand", frame["vehicle_brand"])
    region = category_codes("region", frame["region"])
    vm_sums = np.bincount(brand, weights=level3.parts["vehicle_model"])
    pc_sums = np.bincount(region, weights=level3.parts["postcode"])
    assert float(np.abs(vm_sums).max()) < 1e-8
    assert float(np.abs(pc_sums).max()) < 1e-8
    assert world.vehicle_model is not None
    assert world.postcode is not None
    assert world.vehicle_model.target == world.postcode.target == "frequency"
    assert world.vehicle_model.n_vehicle_models == 400
    assert (world.postcode.n_postcodes, world.postcode.spatial_range) == (2000, 0.15)
    # The components are those of the standalone builders on the world's R.
    reference = Reference(frame, level3.exposure)
    assert world.vehicle_model == build_vehicle_model(DGP_SEED, reference, 400)
    assert world.postcode == build_postcode(
        DGP_SEED, reference, n_postcodes=2000, spatial_range=0.15
    )


def test_eta_lambda_and_calibration_with_high_cardinality(level3: Case) -> None:
    world, frame, exposure = level3.world, level3.X, level3.exposure
    knobs = world.knobs
    weights = {
        "lin": knobs.w_lin,
        "nonlin": knobs.w_nonlin,
        "inter": knobs.w_inter,
        "vehicle_model": knobs.vehicle_model_weight,
        "postcode": knobs.postcode_weight,
    }
    raw = sum(math.sqrt(weights[name]) * z for name, z in level3.parts.items())
    assert world.sd_eta == pytest.approx(sd(np.asarray(raw)), rel=1e-12)
    eta = world.eta(frame)
    assert abs(float(eta.mean())) < TOLERANCE
    assert abs(sd(eta) - 1.0) < 1e-12
    # Var_R(eta) = sum_k w_k + 2 sum_{k<l} sqrt(w_k w_l) corr_R(z_k, z_l) (spec §12.6).
    names = list(level3.parts)
    expected = sum(weights[name] for name in names)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            product = math.sqrt(weights[first] * weights[second])
            inner = float(np.mean(level3.parts[first] * level3.parts[second]))
            expected += 2.0 * product * inner
    assert world.sd_eta**2 == pytest.approx(expected, rel=1e-9)
    lam = world.lambda_true(frame)
    assert float((exposure * lam).sum() / exposure.sum()) == pytest.approx(
        knobs.target_freq, rel=CALIBRATION_RTOL
    )
    assert sd(np.log(lam)) == pytest.approx(knobs.signal_strength, rel=CALIBRATION_RTOL)
    assert world.reference["mean_lambda_weighted"] == pytest.approx(
        knobs.target_freq, rel=CALIBRATION_RTOL
    )
    assert world.reference["n_clipped"] == 0
    # The sd of each effect in log(lambda) on R is exactly s sqrt(w_k) / sd_R(eta).
    for name in HIGH_CARDINALITY_COMPONENTS:
        scale = knobs.signal_strength * math.sqrt(weights[name]) / world.sd_eta
        assert sd(scale * level3.parts[name]) == pytest.approx(scale, rel=1e-12)


def test_level_3_nests_level_2(level3: Case, level2: Case) -> None:
    # Spec §12.6: z_lin, z_nonlin and z_inter of level 3 equal those of level 2 on R, and the
    # level-3 eta is the level-2 eta plus the two parts, renormalised.
    three, two = level3.world, level2.world
    pd.testing.assert_frame_equal(level3.X[list(FEATURES)], level2.X)
    for name in COMPONENTS:
        assert getattr(three, name).to_dict() == getattr(two, name).to_dict()
        np.testing.assert_array_equal(level3.parts[name], level2.parts[name])
    eta_two = two.eta(level2.X) * two.sd_eta
    hc = math.sqrt(0.15) * level3.parts["vehicle_model"]
    hc = hc + math.sqrt(0.15) * level3.parts["postcode"]
    np.testing.assert_allclose(three.eta(level3.X) * three.sd_eta, eta_two + hc, rtol=0, atol=1e-13)
    # The main effects keep their definition and shrink by sd_R(eta_2) / sd_R(eta).
    ratio = two.sd_eta / three.sd_eta
    assert three.sd_eta > two.sd_eta
    for name in NUMERIC_FEATURES:
        low, high = np.quantile(level2.X[name].to_numpy(dtype=float), [0.05, 0.95])
        values = np.linspace(float(low), float(high), 7)
        np.testing.assert_allclose(
            three.main_effect(name, values), ratio * two.main_effect(name, values), rtol=1e-12
        )
        assert three.reference["main_effects"][name]["log_range"] == pytest.approx(
            ratio * two.reference["main_effects"][name]["log_range"], rel=1e-12
        )
    np.testing.assert_allclose(
        three.linear_coefficients()[1:], ratio * two.linear_coefficients()[1:], rtol=1e-12
    )


def test_model_and_postcode_effects_depend_on_their_column_alone(level3: Case) -> None:
    world = level3.world
    assert world.vehicle_model is not None
    assert world.postcode is not None
    rows = level3.X.head(200).copy()
    s = world.knobs.signal_strength / world.sd_eta
    log_lam = np.log(world.lambda_true(rows))
    # Another model and another postcode, also outside the policy's brand and region: nesting
    # is not checked (spec §12.4, §12.5), and the effect is the table value of the label.
    catalogue = vehicle_model_catalogue(400)
    labels = geometry(2000).labels
    moved = rows.copy()
    moved["vehicle_model"] = pd.Categorical(
        [catalogue.labels[-1]] * len(rows), categories=catalogue.labels
    )
    moved["postcode"] = pd.Categorical([labels[-1]] * len(rows), categories=labels)
    old_vm = world.vehicle_model.table[rows["vehicle_model"].cat.codes.to_numpy()]
    old_pc = world.postcode.values[rows["postcode"].cat.codes.to_numpy()]
    shift = math.sqrt(0.15) * (world.vehicle_model.table[-1] - old_vm) + math.sqrt(0.15) * (
        world.postcode.values[-1] - old_pc
    )
    np.testing.assert_allclose(
        np.log(world.lambda_true(moved)) - log_lam, s * shift, rtol=0, atol=1e-12
    )


def test_linear_coefficients_leave_out_the_high_cardinality_effects() -> None:
    case = make_case(hc_knobs(0), dgp_seed=2, n_ref=5_000)
    world = case.world
    s = world.knobs.signal_strength / world.sd_eta
    hc = math.sqrt(0.15) * (case.parts["vehicle_model"] + case.parts["postcode"])
    log_lam = linear_design(case.X)[0].dot(world.linear_coefficients()) + s * hc
    np.testing.assert_allclose(np.log(world.lambda_true(case.X)), log_lam, rtol=0, atol=1e-10)


# --- shares (spec §12.6) -------------------------------------------------------------------

SHARE_SETTINGS: dict[str, Knobs] = {
    "level 3": hc_knobs(),
    "level 1 with models": knobs_of(1, n_vehicle_models=400, vehicle_model_weight=0.3),
    "level 0 with postcodes": knobs_of(0, n_postcodes=200, postcode_weight=0.5),
    "inter only with both": hc_knobs(
        2, weights=(0.0, 0.0, 1.0), n_interactions=2, vehicle_model_weight=1.0
    ),
}


@pytest.mark.parametrize("label", list(SHARE_SETTINGS))
@pytest.mark.parametrize("dgp_seed", [0, 3])
def test_shares_partition_the_variance_and_agree_with_dense_least_squares(
    label: str, dgp_seed: int
) -> None:
    # An independent check of the Frisch-Waugh-Lovell computation: dense least squares (SVD,
    # minimum norm) on [A], [A, z_vm] and [A, z_vm, z_pc] for 5,000 reference policies.
    case = make_case(SHARE_SETTINGS[label], dgp_seed=dgp_seed, n_ref=5_000)
    world = case.world
    shares = world.reference["shares"]
    assert list(shares) == list(SHARE_KEYS)
    assert sum(shares.values()) == pytest.approx(1.0, abs=1e-12)
    eta = world.eta(case.X)
    design, _ = additive_class_design(case.X)
    blocks = [design.toarray()]
    expected = {"linear": r_squared(linear_design(case.X)[0], eta)}
    explained = r_squared(blocks[0], eta)
    expected["nonlinear"] = explained - expected["linear"]
    for name in HIGH_CARDINALITY_COMPONENTS:
        if name not in case.parts:
            assert shares[name] == 0.0  # not computed
            continue
        blocks.append(case.parts[name][:, None])
        current = r_squared(np.hstack(blocks), eta)
        expected[name] = current - explained
        explained = current
        assert shares[name] > 0.0
    expected["interaction"] = 1.0 - explained
    # Rounding of R^2 computed by two algorithms on 5,000 policies is about 1e-13 (the
    # existing test of the v0.2 shares), the residualisation adds a few products of the
    # same size: 1e-10 leaves a factor of 1000.
    for name, value in expected.items():
        assert shares[name] == pytest.approx(value, abs=1e-10), name
    for value in shares.values():
        assert -1e-9 < value < 1.0 + 1e-9
    if world.inter is None:
        # No shortcut with a high-cardinality component: the additive class misses only
        # the spline approximation of the density shape, a few millionths (spec §5.6).
        assert shares["interaction"] + 1e-12 >= 0.0
        assert shares["interaction"] < 1e-4


def test_high_cardinality_shares_follow_the_nominal_weights() -> None:
    # Spec §12.6, §12.7: share_k is about w_k / Var_R(eta). At level 0 z_lin lies in the
    # additive class, so with w_vm = w_pc = 4 the nominal estimate is 4 / (1 + 4 + 4) = 0.444.
    # Deviations: Var_R(eta) differs from 9 by the chance correlations of the components
    # (measured within 0.01 of 9 x the share on 30,000 policies, dgp_seed 0-5); z_vm keeps
    # 1 - R^2(z_vm | A) of its variance, with R^2 about 280 columns / 30,000 policies = 0.01;
    # z_pc can lose a chance part that A holds through the density, measured up to 0.07 of
    # its variance (0.03 of the share). Hence the loose bounds below.
    nominal = 4.0 / 9.0
    for dgp_seed in (0, 1, 2):
        knobs = knobs_of(
            0, n_vehicle_models=400, vehicle_model_weight=4.0, n_postcodes=2000, postcode_weight=4.0
        )
        shares = build_world(knobs, dgp_seed, n_ref=30_000).reference["shares"]
        assert abs(shares["vehicle_model"] - nominal) < 0.02
        assert -0.05 < shares["postcode"] - nominal < 0.02


def test_level_3_shares_are_near_the_formula_estimate(level3: Case) -> None:
    # Spec §12.7: each about 0.15 / Var_R(eta) (0.09 at Var 1.65), the postcode a little less
    # where A holds a chance part; their sum about 0.17-0.18 against the criterion 0.08.
    # With the exact Var_R(eta) of the world the share of z_vm deviates by its chance
    # correlations with the residual of the base part (sd about 1 / sqrt(n_eff) with a few
    # hundred effective models: 0.05 x 2 sqrt(0.15 x 0.25) / 1.7 = 0.01) and the postcode
    # also by the chance part of A (up to 0.07 x 0.09); 0.02 and 0.03 bound both.
    world = level3.world
    shares = world.reference["shares"]
    estimate = 0.15 / world.sd_eta**2
    assert abs(shares["vehicle_model"] - estimate) < 0.02
    assert -0.03 < shares["postcode"] - estimate < 0.02
    assert shares["vehicle_model"] + shares["postcode"] > 0.12


def test_variance_shares_validates_and_guards(level3: Case) -> None:
    reference = Reference(level3.X.head(5_000), level3.exposure[:5_000])
    eta = reference.standardised("driver_age") + reference.standardised("density") ** 2
    with pytest.raises(ValueError, match=r"high_cardinality takes the components"):
        variance_shares(reference, eta, interaction=False, high_cardinality={"inter": eta})
    with pytest.raises(ValueError, match="one value per reference policy"):
        variance_shares(reference, eta, interaction=False, high_cardinality={"postcode": eta[:10]})
    # A column that the additive class holds keeps nothing once residualised (spec §5.1).
    with pytest.raises(WorldError, match="the vehicle_model component, residualised"):
        variance_shares(
            reference,
            eta,
            interaction=False,
            high_cardinality={"vehicle_model": reference.standardised("vehicle_age")},
        )
    # The postcode column is residualised on z_vm as well.
    column = np.cos(np.arange(5_000.0))
    with pytest.raises(WorldError, match="the postcode component, residualised"):
        variance_shares(
            reference,
            eta,
            interaction=True,
            high_cardinality={"vehicle_model": column, "postcode": 2.0 * column},
        )
    # The shortcut: additive by construction.
    shortcut = variance_shares(reference, eta, interaction=False, high_cardinality={})
    assert shortcut["interaction"] == 0.0
    assert shortcut["nonlinear"] == 1.0 - shortcut["linear"]


# --- severity (D-108) ------------------------------------------------------------------------


def test_severity_has_independent_high_cardinality_components(level3: Case, level2: Case) -> None:
    world, frame = level3.world, level3.X
    severity = world.severity
    assert severity.vehicle_model is not None
    assert severity.postcode is not None
    assert world.vehicle_model is not None
    assert world.postcode is not None
    assert severity.vehicle_model.target == severity.postcode.target == "severity"
    reference = Reference(frame, level3.exposure)
    assert severity.vehicle_model == build_vehicle_model(
        DGP_SEED, reference, 400, target="severity"
    )
    np.testing.assert_array_equal(
        severity.postcode.field, spatial_field(DGP_SEED, 2000, 0.15, target="severity").values
    )
    # Independent draws: N(0, 1) for 400 models, so the sample correlation has sd about
    # 1 / sqrt(400) = 0.05; 0.2 is four standard errors.
    frequency_draws, severity_draws = world.vehicle_model.draws, severity.vehicle_model.draws
    assert not np.isin(severity_draws, frequency_draws).any()
    assert abs(float(np.corrcoef(frequency_draws, severity_draws)[0, 1])) < 0.2
    assert not np.isin(severity.postcode.field, world.postcode.field).any()
    parts = severity.components(frame)
    assert list(parts) == list(COMBINE_ORDER)
    for name, z in parts.items():
        assert abs(float(z.mean())) < TOLERANCE, name
        assert abs(sd(z) - 1.0) < TOLERANCE, name
    # gamma_0 and mu_true keep the formulas of spec §10.3.
    claims = level3.exposure * world.lambda_true(frame)
    mu = world.mu_true(frame)
    assert float((claims * mu).sum() / claims.sum()) == pytest.approx(
        world.knobs.target_sev, rel=CALIBRATION_RTOL
    )
    assert sd(np.log(mu)) == pytest.approx(world.knobs.sev_signal_strength, rel=CALIBRATION_RTOL)
    shares = severity.reference["shares"]
    assert list(shares) == list(SHARE_KEYS)
    assert sum(shares.values()) == pytest.approx(1.0, abs=1e-12)
    assert min(shares["vehicle_model"], shares["postcode"]) > 0.05
    # The hc effects of frequency and severity are independent, so they add no correlation
    # between log(lambda) and log(mu): it falls below its level-2 value (spec §12.6). Both
    # sds grow by about sqrt(1.65 / 1.35), a factor 0.82 on the correlation, while the chance
    # covariance of the two hc parts is about 0.15 x 0.1 / 1.65 = 0.01.
    two = level2.world.severity.reference["corr_log_lambda_log_mu"]
    three = severity.reference["corr_log_lambda_log_mu"]
    assert abs(three) < abs(two)
    # The frequency part does not depend on the severity knobs.
    other = build_world(hc_knobs(target_sev=50.0, sev_signal_strength=1.0), 3, n_ref=5_000)
    same = build_world(hc_knobs(), 3, n_ref=5_000)
    assert {k: v for k, v in other.to_dict().items() if k not in ("knobs", "severity")} == {
        k: v for k, v in same.to_dict().items() if k not in ("knobs", "severity")
    }


# --- which columns lambda reads, and their validation (spec §12.4-§12.6) --------------------


@pytest.fixture(scope="module")
def small_worlds() -> dict[str, World]:
    return {
        "models": build_world(
            hc_knobs(0, postcode_weight=0.0, n_postcodes=200), DGP_SEED, n_ref=5_000
        ),
        "postcodes": build_world(
            hc_knobs(0, vehicle_model_weight=0.0, n_vehicle_models=24, n_postcodes=200),
            DGP_SEED,
            n_ref=5_000,
        ),
    }


def test_lambda_reads_a_high_cardinality_column_only_at_positive_weight(
    small_worlds: dict[str, World],
) -> None:
    models, postcodes = small_worlds["models"], small_worlds["postcodes"]
    frame = portfolio(seed=4, n=3_000, n_postcodes=200)
    without_postcode = frame.drop(columns="postcode")
    without_model = frame.drop(columns="vehicle_model")
    # The world with models reads vehicle_model and never postcode, and the other way round.
    lam = models.lambda_true(frame)
    np.testing.assert_array_equal(models.lambda_true(without_postcode), lam)
    np.testing.assert_array_equal(models.lambda_true(frame.assign(postcode="P99999")), lam)
    with pytest.raises(ValueError, match=r"X lacks the columns \['vehicle_model'\]"):
        models.lambda_true(without_model)
    with pytest.raises(ValueError, match=r"X lacks the columns \['vehicle_model'\]"):
        models.mu_true(without_model)
    lam = postcodes.lambda_true(frame)
    np.testing.assert_array_equal(postcodes.lambda_true(without_model), lam)
    with pytest.raises(ValueError, match=r"X lacks the columns \['postcode'\]"):
        postcodes.lambda_true(without_postcode)
    with pytest.raises(ValueError, match=r"X lacks the columns \['postcode'\]"):
        postcodes.pp_true(without_postcode)
    # The column changes lambda: another model gives another frequency.
    other = frame.assign(
        vehicle_model=frame["vehicle_model"].cat.codes.map(lambda code: (code + 1) % 400)
    )
    other["vehicle_model"] = pd.Categorical.from_codes(
        other["vehicle_model"].to_numpy(), categories=vehicle_model_catalogue(400).labels
    )
    assert not np.array_equal(models.lambda_true(other), models.lambda_true(frame))


def test_high_cardinality_columns_are_validated_like_categorical_features(
    small_worlds: dict[str, World],
) -> None:
    models, postcodes = small_worlds["models"], small_worlds["postcodes"]
    frame = portfolio(seed=4, n=500, n_postcodes=200)
    # Labels, or a categorical with other categories, are read through the labels.
    for world in (models, postcodes):
        lam = world.lambda_true(frame)
        as_labels = frame.astype({"vehicle_model": object, "postcode": object})
        np.testing.assert_array_equal(world.lambda_true(as_labels), lam)
        reordered = frame.assign(
            vehicle_model=frame["vehicle_model"].cat.reorder_categories(
                list(reversed(vehicle_model_catalogue(400).labels))
            ),
            postcode=frame["postcode"].cat.reorder_categories(list(reversed(geometry(200).labels))),
        )
        np.testing.assert_array_equal(world.lambda_true(reordered), lam)

    def changed(name: str, value: Any) -> pd.DataFrame:
        out = frame.astype({name: object})
        out.loc[out.index[7], name] = value
        return out

    with pytest.raises(ValueError, match="'vehicle_model' has a missing value"):
        models.lambda_true(changed("vehicle_model", None))
    with pytest.raises(ValueError, match="outside the catalogue of 400 vehicle models"):
        models.lambda_true(changed("vehicle_model", "B13-001"))
    with pytest.raises(ValueError, match="'postcode'"):
        postcodes.lambda_true(changed("postcode", "P00201"))
    with pytest.raises(ValueError, match="'postcode'"):
        postcodes.lambda_true(changed("postcode", np.nan))
    doubled = pd.concat([frame, frame[["vehicle_model"]]], axis=1)
    with pytest.raises(ValueError, match="exactly one column named 'vehicle_model'"):
        models.lambda_true(doubled)
    # A column for another catalogue size is refused (its labels are not those of 400).
    wrong_size = portfolio(seed=4, n=500, n_vehicle_models=2000, n_postcodes=200)
    with pytest.raises(ValueError, match="vehicle_model"):
        models.lambda_true(wrong_size)


# --- the description (spec §12.11) ---------------------------------------------------------


def test_round_trip_with_high_cardinality_components(
    level3: Case, fresh: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = level3.world
    description = world.to_dict()
    text = json.dumps(description, allow_nan=False)
    assert list(description["components"]) == list(COMBINE_ORDER)
    assert list(description["severity"]["components"]) == list(COMBINE_ORDER)
    assert list(description["reference"]["shares"]) == list(SHARE_KEYS)
    assert list(description["severity"]["reference"]["shares"]) == list(SHARE_KEYS)
    for part, target in ((description, "frequency"), (description["severity"], "severity")):
        vm, pc = part["components"]["vehicle_model"], part["components"]["postcode"]
        assert list(vm) == ["target", "n_vehicle_models", "draws", "brand_means", "mean", "sd"]
        assert (vm["target"], vm["n_vehicle_models"], len(vm["draws"])) == (target, 400, 400)
        assert len(vm["brand_means"]) == len(CATEGORIES["vehicle_brand"])
        assert list(pc) == [
            "target",
            "family",
            "spatial_range",
            "nugget",
            "n_postcodes",
            "spacing",
            "torus",
            "min_eigenvalue",
            "field",
            "region_means",
            "mean",
            "sd",
        ]
        assert (pc["target"], pc["n_postcodes"], len(pc["field"])) == (target, 2000, 2000)
        assert pc["torus"] == list(torus_sides(2000, 0.15))
        assert len(pc["region_means"]) == len(CATEGORIES["region"])

    # from_dict never draws: the model draws and the field values come from the description.
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("from_dict and the truth must not draw random numbers")

    modules = (
        world_module,
        lin_module,
        nonlin_module,
        inter_module,
        highcard_module,
        spatial_module,
        geography_module,
    )
    for module in modules:
        monkeypatch.setattr(module, "world_stream", forbidden)
    for clone in (World.from_dict(description), World.from_dict(json.loads(text))):
        assert clone == world
        assert json.dumps(clone.to_dict(), allow_nan=False) == text
        for frame in (level3.X, fresh):
            np.testing.assert_array_equal(clone.lambda_true(frame), world.lambda_true(frame))
            np.testing.assert_array_equal(clone.mu_true(frame), world.mu_true(frame))
            np.testing.assert_array_equal(clone.pp_true(frame), world.pp_true(frame))
        for name, z in clone.components(fresh).items():
            np.testing.assert_array_equal(z, world.components(fresh)[name])


def test_two_builds_are_identical_and_seeds_differ() -> None:
    first = build_world(hc_knobs(), 5, n_ref=5_000)
    second = build_world(hc_knobs(), 5, n_ref=5_000)
    assert first == second
    assert json.dumps(first.to_dict()) == json.dumps(second.to_dict())
    other = build_world(hc_knobs(), 6, n_ref=5_000)
    assert other.vehicle_model is not None
    assert first.vehicle_model is not None
    assert not np.array_equal(other.vehicle_model.draws, first.vehicle_model.draws)


def test_descriptions_and_worlds_check_the_high_cardinality_parts(level3: Case) -> None:
    world = level3.world
    description = world.to_dict()
    assert world.vehicle_model is not None
    assert world.severity.postcode is not None
    for name in HIGH_CARDINALITY_COMPONENTS:
        broken = json.loads(json.dumps(description))
        del broken["components"][name]
        with pytest.raises(ValueError, match=f"lacks the key '{name}'"):
            World.from_dict(broken)
        absent = json.loads(json.dumps(description))
        absent["components"][name] = None
        with pytest.raises(ValueError, match="exactly the components with a positive weight"):
            World.from_dict(absent)
    swapped = json.loads(json.dumps(description))
    swapped["components"]["vehicle_model"] = description["severity"]["components"]["vehicle_model"]
    with pytest.raises(ValueError, match="its vehicle_model component is for the severity"):
        World.from_dict(swapped)
    unmarked = json.loads(json.dumps(description))
    unmarked["severity"]["components"]["postcode"] = description["components"]["postcode"]
    with pytest.raises(ValueError, match="postcode component is not marked 'target': 'severity'"):
        World.from_dict(unmarked)
    other_count = json.loads(json.dumps(description))
    other_count["knobs"]["n_vehicle_models"] = 401
    with pytest.raises(ValueError, match="n_vehicle_models = 400, the knobs have 401"):
        World.from_dict(other_count)
    other_range = json.loads(json.dumps(description))
    other_range["knobs"]["spatial_range"] = 0.2
    with pytest.raises(ValueError, match=r"spatial_range = 0\.15, the knobs have 0\.2"):
        World.from_dict(other_range)
    # The world itself checks its parts against the knobs.
    with pytest.raises(ValueError, match="exactly the components with a positive weight"):
        replace(world, postcode=None)
    with pytest.raises(ValueError, match="its postcode component is for the severity"):
        replace(world, postcode=world.severity.postcode)
    with pytest.raises(TypeError, match=r"must be a .*VehicleModelComponent"):
        replace(world, vehicle_model=description["components"]["vehicle_model"])
    with pytest.raises(ValueError, match="has 400 models, the knob n_vehicle_models is 2000"):
        replace(world, knobs=replace(world.knobs, n_vehicle_models=2000))
    with pytest.raises(ValueError, match="the postcode component has n_postcodes = 2000"):
        replace(world, knobs=replace(world.knobs, spatial_range=0.3))
    with pytest.raises(ValueError, match="exactly the components with a positive weight"):
        replace(world.severity, vehicle_model=None)
    with pytest.raises(ValueError, match="its vehicle_model component is for the frequency"):
        replace(world.severity, vehicle_model=world.vehicle_model)


# --- streams (spec §12.2, D-024) ---------------------------------------------------------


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

    modules = (
        world_module,
        lin_module,
        nonlin_module,
        inter_module,
        highcard_module,
        spatial_module,
        geography_module,
    )
    for module in modules:
        monkeypatch.setattr(module, "world_stream", spy)
    return calls


def test_high_cardinality_streams(stream_calls: list[tuple[str, str, int]]) -> None:
    world = build_world(hc_knobs(), 5, n_ref=2_000)
    by_stream: dict[str, list[tuple[str, int]]] = {}
    for name, method, size in stream_calls:
        by_stream.setdefault(name, []).append((method, size))
    order = [name for name, _, _ in stream_calls]
    # R: one draw of each new reference stream; the density position is the normal of the
    # one draw of ref/density, which sample_features passes on (no second draw of it).
    assert by_stream["ref/vehicle_model"] == [("random", 2_000)]
    assert by_stream["ref/postcode"] == [("standard_normal", 2_000)]
    assert by_stream["ref/density"] == [("standard_normal", 2_000)]
    assert not any(name.startswith(("ref/couple_", "ref/ghost_")) for name in order)
    # One standard_normal(m_b) per brand and one field draw, for each target.
    catalogue = vehicle_model_catalogue(400)
    sides = torus_sides(2000, 0.15)
    for root in ("", "sev_"):
        for stream, m in zip(BRAND_STREAMS, catalogue.models_per_brand, strict=True):
            assert by_stream[f"{root}highcard/vehicle_model/{stream}"] == [("standard_normal", m)]
        assert by_stream[f"{root}spatial/field"] == [("standard_normal", sides[0] * sides[1])]
    # The order of combine: lin, nonlin, inter, vehicle_model, postcode; the severity after
    # the whole frequency part.
    first = {
        prefix: min(i for i, name in enumerate(order) if name.startswith(prefix))
        for prefix in ("inter/", "highcard/", "spatial/", "sev_lin/", "sev_highcard/")
    }
    last_inter = max(i for i, name in enumerate(order) if name.startswith("inter/"))
    assert last_inter < first["highcard/"] < first["spatial/"] < first["sev_lin/"]
    assert first["sev_lin/"] < first["sev_highcard/"]
    assert world.vehicle_model is not None


def test_zero_weights_create_no_high_cardinality_stream(
    stream_calls: list[tuple[str, str, int]],
) -> None:
    build_world(hc_knobs(2, vehicle_model_weight=0.0, postcode_weight=0.0), 5, n_ref=2_000)
    roots = {name for name, _, _ in stream_calls}
    assert not any(
        name.startswith(("highcard/", "sev_highcard/", "spatial/", "sev_spatial/"))
        for name in roots
    )
    assert "ref/vehicle_model" not in roots
    assert "ref/postcode" not in roots
    assert [name for name, _, _ in stream_calls].count("ref/density") == 1
