"""Tests of the building blocks of the truth components (insbench.components, spec §5)."""

import dataclasses
import itertools
import json
import math
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from insbench.components import (
    FeatureView,
    InterComponent,
    LinComponent,
    NonlinComponent,
    Reference,
    Spline,
    WorldError,
    build_inter,
    build_lin,
    build_nonlin,
)
from insbench.components._features import design_dot, spline_basis
from insbench.components._numerics import (
    COMBINE_ORDER,
    COMPONENT_TARGETS,
    DRIFT_COMPONENTS,
    DRIFT_TARGET,
    MAX_CONDITION,
    SATURATION,
    TARGETS,
    check_target,
    combine,
    combine_weights,
    moments,
    residual_scale,
    saturate,
    solve_centred,
    spread,
    stream_root,
)
from insbench.components.inter import (
    N_BASIS_KNOTS,
    PAIRS,
    PRIOR_FEATURES,
    SATURATED_MAX,
    TRIPLES,
    WHITELISTS,
    InterTerm,
    additive_basis,
    select_terms,
)
from insbench.components.lin import (
    COEFFICIENT_RANGE,
    LEVEL_SD,
    LINEAR_SIGNS,
    SEVERITY_LINEAR_SIGN,
)
from insbench.components.nonlin import (
    KNOT_MARGIN,
    MIN_KNOT_GAP,
    N_KNOTS,
    SEVERITY_SHAPES,
    SHAPES,
    SMOOTH_FEATURES,
    SMOOTH_WEIGHT_RANGE,
    STEP_FEATURES,
    TARGET_SHAPES,
    WEIGHT_RANGE,
    SmoothShape,
    StepShape,
    anchor,
    constrain,
    draw_knots,
    fit_anchor,
    greville,
    step_thresholds,
    valley_minimum,
)
from insbench.config import MAX_INTERACTIONS, resolve_knobs
from insbench.portfolio import (
    CATEGORICAL_FEATURES,
    CATEGORIES,
    DESIGN_COLUMNS,
    DESIGN_SLICES,
    FEATURE_RANGE,
    LINEAR_SIGN,
    NUMERIC_FEATURES,
    TRANSFORM_RANGE,
    linear_design,
)
from insbench.rng import STREAMS, Domain, world_stream
from insbench.world import reference_sample

TOLERANCE = 1e-9


def _reference(n: int, dgp_seed: int = 11) -> Reference:
    frame, exposure = reference_sample(dgp_seed, n_ref=n)
    return Reference(frame, exposure)


@pytest.fixture(scope="module")
def reference() -> Reference:
    return _reference(20_000)


def _sd(values: np.ndarray) -> float:
    return moments(values)[1]


# --- numerics -----------------------------------------------------------------------------


def test_combine_adds_the_parts_in_combine_order() -> None:
    # Spec §12.6: lin, nonlin, inter, vehicle_model, postcode; the high-cardinality parts
    # are added last, so without them the sum is that of v0.2, bit for bit.
    assert COMBINE_ORDER == ("lin", "nonlin", "inter", "vehicle_model", "postcode")
    weights = combine_weights(resolve_knobs(2))
    assert list(weights) == list(COMBINE_ORDER)
    assert list(weights.values()) == [0.3, 0.3, 0.4, 0.0, 0.0]
    hc = dataclasses.replace(resolve_knobs(2), n_vehicle_models=24, vehicle_model_weight=0.25)
    assert combine_weights(hc)["vehicle_model"] == 0.25
    grid = np.arange(50.0)
    parts = {name: np.cos(grid * (k + 1.3)) for k, name in enumerate(("lin", "nonlin", "inter"))}
    expected = (math.sqrt(0.3) * parts["lin"] + math.sqrt(0.3) * parts["nonlin"]) + math.sqrt(
        0.4
    ) * parts["inter"]
    assert np.array_equal(combine(parts, weights), expected)
    extra = parts | {"vehicle_model": np.sin(grid)}
    np.testing.assert_array_equal(
        combine(extra, combine_weights(hc)), expected + 0.5 * extra["vehicle_model"]
    )
    with pytest.raises(ValueError, match="at least one component"):
        combine({}, weights)


def test_saturate_is_odd_increasing_bounded_and_close_to_the_identity() -> None:
    v = np.linspace(-1e3, 1e3, 20_001)
    s = saturate(v)
    assert SATURATION == 3.0
    assert float(np.abs(s).max()) <= SATURATION
    np.testing.assert_array_equal(saturate(-v), -s)
    assert (np.diff(s) >= 0).all()
    assert (np.diff(saturate(np.linspace(-30.0, 30.0, 6_001))) > 0).all()
    small = np.linspace(-0.3, 0.3, 61)
    np.testing.assert_allclose(saturate(small), small, rtol=0, atol=0.003)
    assert saturate(np.array([1.0]))[0] == pytest.approx(3.0 * math.tanh(1.0 / 3.0), rel=1e-15)
    assert saturate(np.array([1e308, -np.inf]))[0] == SATURATION
    assert saturate(np.array([2.0]), limit=1.0)[0] == pytest.approx(math.tanh(2.0), rel=1e-15)


def test_spread_and_residual_scale_refuse_degenerate_quantities() -> None:
    values = np.arange(10.0)
    assert spread(values, scale=1.0, what="x") == moments(values)
    with pytest.raises(WorldError, match="x has \\(near\\) zero variance"):
        spread(np.full(10, 3.0), scale=1.0, what="x")
    with pytest.raises(WorldError, match="zero variance"):
        spread(1e-5 * values, scale=1e3, what="x")
    with pytest.raises(WorldError, match="zero variance"):
        spread(np.array([0.0, np.nan]), scale=1.0, what="x")
    assert residual_scale(values, 10.0, what="r") == moments(values)
    with pytest.raises(WorldError, match="r is \\(almost\\) reproduced"):
        residual_scale(1e-4 * values, 1.0, what="r")


def _work(columns: np.ndarray, targets: np.ndarray) -> np.ndarray:
    return np.asfortranarray(np.column_stack([columns, targets]), dtype=np.float64)


def test_solve_centred_recovers_an_exact_linear_relation() -> None:
    t = np.linspace(0.0, 1.0, 500)
    columns = np.column_stack([t, np.cos(7.0 * t), 1e3 * np.sin(3.0 * t) + 5.0])
    target = 2.0 + columns.dot(np.array([0.5, -1.5, 1e-3]))
    coef, intercept, condition = solve_centred(
        _work(columns, np.column_stack([target, 2.0 * target])), ["a", "b", "c"], what="test"
    )
    np.testing.assert_allclose(coef[:, 0], [0.5, -1.5, 1e-3], rtol=1e-10)
    np.testing.assert_allclose(coef[:, 1], [1.0, -3.0, 2e-3], rtol=1e-10)
    np.testing.assert_allclose(intercept, [2.0, 4.0], rtol=1e-10)
    assert 1.0 <= condition < MAX_CONDITION


def test_solve_centred_condition_number_is_that_of_the_standardised_design() -> None:
    t = np.linspace(0.0, 1.0, 400)
    columns = np.column_stack([t, t * t, np.exp(t)])
    centred = columns - columns.mean(axis=0)
    centred /= np.sqrt(np.mean(centred * centred, axis=0))
    expected = np.linalg.cond(np.column_stack([np.ones(len(t)), centred]))
    _, _, condition = solve_centred(_work(columns, t), ["a", "b", "c"], what="test")
    assert condition == pytest.approx(expected, rel=1e-8)


def test_solve_centred_never_truncates_the_rank() -> None:
    t = np.linspace(0.0, 1.0, 300)
    with pytest.raises(WorldError, match="column 'b' is constant"):
        solve_centred(_work(np.column_stack([t, np.ones_like(t)]), t), ["a", "b"], what="test")
    collinear = np.column_stack([t, 2.0 * t + 1.0])
    with pytest.raises(WorldError, match="ill-conditioned"):
        solve_centred(_work(collinear, t), ["a", "b"], what="test")
    nearly = np.column_stack([t, t + 1e-6 * np.cos(9.0 * t)])
    with pytest.raises(WorldError, match="ill-conditioned"):
        solve_centred(_work(nearly, t), ["a", "b"], what="test")
    with pytest.raises(WorldError, match="too few"):
        solve_centred(_work(np.column_stack([t[:3], t[:3] ** 2]), t[:3]), ["a", "b"], what="t")
    with pytest.raises(ValueError, match="Fortran-ordered"):
        solve_centred(
            np.ascontiguousarray(_work(np.column_stack([t, t * t]), t)), ["a", "b"], what="t"
        )


# --- features and splines -----------------------------------------------------------------


def test_spline_is_clamped_to_its_base_interval() -> None:
    knots = draw_knots("vehicle_age", np.linspace(0.1, 0.9, N_KNOTS))
    coef = np.linspace(-1.0, 2.0, N_KNOTS + 4)
    spline = Spline("vehicle_age", 3, knots, coef)
    assert spline(np.array([-10.0]))[0] == spline(np.array([0.0]))[0] == pytest.approx(-1.0)
    assert spline(np.array([1e9]))[0] == spline(np.array([30.0]))[0] == pytest.approx(2.0)
    t = np.linspace(-5.0, 40.0, 1_000)
    values = spline(t)
    assert np.isfinite(values).all()
    assert float(values.min()) >= coef.min() - 1e-12
    assert float(values.max()) <= coef.max() + 1e-12
    basis = spline_basis(knots, 3, t)
    np.testing.assert_allclose(basis.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(basis.dot(coef), values, rtol=0, atol=1e-12)
    assert Spline.from_dict(json.loads(json.dumps(spline.to_dict()))).coef.tolist() == coef.tolist()
    np.testing.assert_allclose(spline.shifted(0.5)(t), values + 0.5, rtol=0, atol=1e-14)


def test_spline_validates_its_arguments() -> None:
    with pytest.raises(ValueError, match="not a numeric feature"):
        Spline("fuel", 1, [0.0, 0.0, 1.0, 1.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="degree must be 1 or 3"):
        Spline("density", 2, [0.0, 0.0, 0.0, 1.0, 1.0, 1.0], [0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="len\\(knots\\)"):
        Spline("density", 1, [0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        Spline("density", 1, [0.0, 0.0, 0.5, 0.5, 1.0, 1.0], [0.0, 1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="finite"):
        Spline("density", 1, [0.0, 0.0, 1.0, 1.0], [0.0, np.nan])


def test_feature_view_validates_values_and_ignores_other_columns(reference: Reference) -> None:
    frame, _ = reference_sample(2, n_ref=1_000)
    view = FeatureView(frame.assign(aux_01=np.nan, area="Z"))
    np.testing.assert_array_equal(view.t("density"), np.log(frame["density"].to_numpy()))
    np.testing.assert_array_equal(
        view.codes("fuel"), frame["fuel"].cat.codes.to_numpy().astype(np.int64)
    )
    assert not view.t("driver_age").flags.writeable
    with pytest.raises(TypeError, match="X must be a pandas DataFrame"):
        FeatureView(frame.to_numpy())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="lacks the columns \\['fuel'\\]"):
        FeatureView(frame.drop(columns="fuel"))
    too_old = frame.assign(driver_age=frame["driver_age"].replace(18, 17))
    if (frame["driver_age"] == 18).any():
        with pytest.raises(ValueError, match="driver_age"):
            FeatureView(too_old).raw("driver_age")
    with pytest.raises(ValueError, match="finite"):
        FeatureView(frame.assign(density=np.inf)).t("density")
    with pytest.raises(ValueError, match="outside its category list"):
        FeatureView(frame.assign(fuel="electric")).codes("fuel")


def test_design_dot_equals_the_linear_design_product(reference: Reference) -> None:
    coef = np.linspace(-1.0, 1.0, len(DESIGN_COLUMNS))
    design = linear_design(reference.view._frame)[0]
    np.testing.assert_allclose(
        design_dot(reference.view, coef), design.dot(coef), rtol=1e-12, atol=1e-12
    )
    with pytest.raises(ValueError, match="coef must have shape"):
        design_dot(reference.view, coef[:5])


def test_reference_refuses_a_sample_without_every_level() -> None:
    frame, exposure = reference_sample(3, n_ref=1_000)
    frame = frame.assign(
        region=pd.Categorical(["R01"] * len(frame), categories=CATEGORIES["region"])
    )
    with pytest.raises(WorldError, match="no policy with region = 'R02'"):
        Reference(frame, exposure)
    with pytest.raises(ValueError, match="one value per reference policy"):
        Reference(frame, exposure[:10])


def test_reference_allows_high_cardinality_levels_absent_from_the_sample() -> None:
    # Spec §12.3: the check that every level occurs in R applies to the base features only.
    # 1,000 policies cannot hold all 2000 models or 5000 postcodes.
    frame, exposure = reference_sample(3, n_ref=1_000, n_vehicle_models=2000, n_postcodes=5000)
    reference = Reference(frame, exposure)
    for name, size in (("vehicle_model", 2000), ("postcode", 5000)):
        assert len(frame[name].cat.categories) == size
        assert frame[name].nunique() < size
    assert reference.n == 1_000


# --- lin ----------------------------------------------------------------------------------


def test_lin_is_standardised_with_plausible_signs(reference: Reference) -> None:
    lin = build_lin(5, reference)
    z = lin(reference.view)
    assert abs(float(np.mean(z))) < TOLERANCE
    assert abs(_sd(z) - 1.0) < TOLERANCE
    for index, name in enumerate(NUMERIC_FEATURES):
        assert np.sign(lin.coefficients[index]) == LINEAR_SIGN[name]
    coef = lin.design_coefficients()
    np.testing.assert_allclose(design_dot(reference.view, coef), z, rtol=0, atol=1e-12)
    again = LinComponent.from_dict(json.loads(json.dumps(lin.to_dict())))
    np.testing.assert_array_equal(again(reference.view), z)


# --- nonlin -------------------------------------------------------------------------------


@settings(max_examples=50)
@given(
    uniforms=st.lists(st.floats(0.0, 1.0, exclude_max=True), min_size=6, max_size=6),
    feature=st.sampled_from(SMOOTH_FEATURES),
)
def test_knots_are_well_separated_inside_the_central_range(
    uniforms: list[float], feature: str
) -> None:
    knots = draw_knots(feature, np.array(uniforms))
    low, high = TRANSFORM_RANGE[feature]
    assert knots.shape == (N_KNOTS + 8,)
    assert (knots[:4] == low).all()
    assert (knots[-4:] == high).all()
    interior = knots[4:-4]
    width = (1.0 - 2.0 * KNOT_MARGIN) * (high - low)
    assert float(interior.min()) >= low + KNOT_MARGIN * (high - low) - 1e-12
    assert float(interior.max()) <= high - KNOT_MARGIN * (high - low) + 1e-12
    assert float(np.diff(interior).min()) >= MIN_KNOT_GAP * width * (1.0 - 1e-9)


def test_draw_knots_rejects_a_wrong_number_of_uniforms() -> None:
    with pytest.raises(ValueError, match="expected 6 uniforms"):
        draw_knots("density", np.zeros(5))


def test_anchors_have_the_documented_shapes() -> None:
    for feature in SMOOTH_FEATURES:
        low, high = TRANSFORM_RANGE[feature]
        t = np.linspace(low, high, 100_001)
        step = np.diff(anchor(feature, t))
        if SHAPES[feature] == "increasing":
            assert (step > 0).all(), feature
        elif SHAPES[feature] == "decreasing":
            assert (step < 0).all(), feature
        else:
            # The valley: strictly falling, then strictly rising, minimum at 41.7 (to one
            # decimal; the root of the derivative is 41.672).
            turn = int(np.argmax(step > 0))
            assert (step[:turn] < 0).all()
            assert (step[turn:] > 0).all()
            assert t[turn] == pytest.approx(41.7, abs=0.05)
    assert SHAPES["driver_age"] == "valley"
    for name, shape in SHAPES.items():
        if shape != "valley":
            assert LINEAR_SIGN[name] == (1 if shape == "increasing" else -1), name


@pytest.mark.parametrize("feature", SMOOTH_FEATURES)
def test_anchor_fit_is_close_and_well_conditioned(feature: str) -> None:
    low, high = TRANSFORM_RANGE[feature]
    t = np.linspace(low, high, 301)
    target = anchor(feature, t)
    for uniforms in (np.linspace(0.05, 0.95, N_KNOTS), np.zeros(N_KNOTS), np.full(N_KNOTS, 0.999)):
        knots = draw_knots(feature, uniforms)
        coef, condition = fit_anchor(feature, knots)
        assert coef.shape == (N_KNOTS + 4,)
        assert 1.0 <= condition < 100.0
        assert np.isfinite(coef).all()
    # With spread knots the spline follows the anchor (measured: at most 0.4 % of its range);
    # knots crowded at one end (the extreme draws above) still give a well-conditioned fit
    # but a coarse one, which is acceptable: the anchor is only a starting point.
    knots = draw_knots(feature, np.linspace(0.05, 0.95, N_KNOTS))
    error = Spline(feature, 3, knots, fit_anchor(feature, knots)[0])(t) - target
    assert float(np.abs(error).max()) < 0.05 * float(np.ptp(target))


def test_anchor_rejects_a_feature_without_a_shape() -> None:
    with pytest.raises(ValueError, match="has no smooth shape"):
        anchor("vehicle_power", np.zeros(3))


def test_greville_abscissae_reproduce_the_identity() -> None:
    knots = draw_knots("vehicle_age", np.array([0.9, 0.1, 0.5, 0.3, 0.7, 0.2]))
    t = np.linspace(0.0, 30.0, 301)
    abscissae = greville(knots)
    assert abscissae.shape == (N_KNOTS + 4,)
    assert (np.diff(abscissae) > 0).all()
    np.testing.assert_allclose(Spline("vehicle_age", 3, knots, abscissae)(t), t, atol=1e-12)


def _sign_changes(values: np.ndarray, tolerance: float) -> list[int]:
    """Signs of the steps of `values`, ignoring steps within `tolerance` of zero."""
    step = np.diff(values)
    signs = np.sign(np.where(np.abs(step) <= tolerance, 0.0, step))
    return [int(sign) for sign in signs if sign != 0]


def _is_valley(values: np.ndarray, tolerance: float) -> bool:
    """Non-increasing, then non-decreasing (either part may be empty), up to `tolerance`."""
    signs = _sign_changes(values, tolerance)
    return signs == sorted(signs)


coefficients = st.lists(
    st.floats(-50.0, 50.0, allow_nan=False), min_size=N_KNOTS + 4, max_size=N_KNOTS + 4
)
knot_draws = st.lists(st.floats(0.0, 1.0, exclude_max=True), min_size=N_KNOTS, max_size=N_KNOTS)


# The sort of the left part lowers the floor below coef[minimum]; the rise starts from the floor.
FLOOR_BELOW_MINIMUM = [0.0, 0.0, -1.0] + [0.0] * (N_KNOTS + 1)
# A subnormal last coefficient: the net rise (1) must not be divided by a vanishing laid-out rise.
SUBNORMAL_END = [0.0] * (N_KNOTS + 1) + [-1.0, 0.0, 4.345847379899e-311]


@settings(max_examples=200)
@given(coef=coefficients, uniforms=knot_draws, minimum=st.integers(0, N_KNOTS + 3))
@example(coef=FLOOR_BELOW_MINIMUM, uniforms=[0.0] * N_KNOTS, minimum=3)
@example(coef=SUBNORMAL_END, uniforms=[0.0] * N_KNOTS, minimum=N_KNOTS + 2)
def test_constrain_gives_sorted_and_valley_coefficients(
    coef: list[float], uniforms: list[float], minimum: int
) -> None:
    knots = draw_knots("driver_age", np.array(uniforms))
    values = np.array(coef)
    increasing = constrain("bonus_malus", values, knots, minimum)
    np.testing.assert_array_equal(increasing, np.sort(values))
    np.testing.assert_array_equal(constrain("vehicle_age", values, knots, 0), np.sort(values)[::-1])
    valley = constrain("driver_age", values, knots, minimum)
    np.testing.assert_array_equal(valley[: minimum + 1], np.sort(values[: minimum + 1])[::-1])
    slopes = np.diff(valley[minimum:]) / np.diff(greville(knots)[minimum:])
    scale = 1e-12 * max(1.0, float(np.abs(values).max()))
    assert (slopes >= -scale).all()  # rising after the minimum ...
    assert (np.diff(slopes) >= -scale * 1e3).all()  # ... with non-decreasing slopes (convex)
    # The rise after the minimum ends at the input's last coefficient (flat if that is lower);
    # a minimum in the last position leaves nothing to rise.
    last = len(values) - 1
    rise = max(float(values[-1]) - float(valley[minimum]), 0.0) if minimum < last else 0.0
    assert valley[-1] - valley[minimum] == pytest.approx(rise, rel=1e-12, abs=scale)
    # Constraining twice changes nothing.
    np.testing.assert_allclose(constrain("driver_age", valley, knots, minimum), valley, atol=scale)


@settings(max_examples=200)
@given(
    coef=coefficients,
    uniforms=knot_draws,
    minimum=st.integers(0, N_KNOTS + 3),
    slope=st.floats(-20.0, 0.0),
)
@example(coef=FLOOR_BELOW_MINIMUM, uniforms=[0.0] * N_KNOTS, minimum=3, slope=0.0)
@example(coef=SUBNORMAL_END, uniforms=[0.0] * N_KNOTS, minimum=N_KNOTS + 2, slope=0.0)
def test_a_valley_spline_stays_a_valley_after_adding_a_falling_line(
    coef: list[float], uniforms: list[float], minimum: int, slope: float
) -> None:
    # The guarantee of spec §5.3: the derivative's coefficients are the slopes of the
    # coefficient sequence against the Greville abscissae; adding slope * t adds `slope` to
    # each of them, which keeps them non-positive before the minimum and non-decreasing after.
    knots = draw_knots("driver_age", np.array(uniforms))
    spline = Spline("driver_age", 3, knots, constrain("driver_age", np.array(coef), knots, minimum))
    ages = np.linspace(18.0, 90.0, 2_001)
    values = spline(ages) + slope * (ages - 18.0)
    assert _is_valley(values, 1e-9 * max(1.0, float(np.abs(values).max())))


def test_constrain_validates_the_minimum() -> None:
    knots = draw_knots("driver_age", np.linspace(0.1, 0.9, N_KNOTS))
    with pytest.raises(ValueError, match="minimum of a valley"):
        constrain("driver_age", np.zeros(N_KNOTS + 4), knots, N_KNOTS + 4)
    assert valley_minimum(np.array([3.0, 1.0, 0.5, 0.5, 2.0])) == 2


def test_step_thresholds_handle_atoms_and_keep_every_segment_occupied() -> None:
    values = np.array([50.0, 54.0, 57.0, 62.0, 100.0])
    counts = np.array([64, 10, 10, 10, 6])
    assert step_thresholds(values, counts, (0.3, 0.5)) == (50.0, 57.0)
    assert step_thresholds(values, counts, (0.3, 0.7)) == (50.0, 54.0)
    # Three values: one per segment whatever the levels.
    three = np.array([1.0, 2.0, 3.0])
    for levels in ((0.2, 0.2), (0.8, 0.8), (0.0, 1.0)):
        assert step_thresholds(three, np.array([1, 98, 1]), levels) == (1.0, 2.0)
    with pytest.raises(WorldError, match="at least three distinct values"):
        step_thresholds(np.array([1.0, 2.0]), np.array([5, 5]), (0.2, 0.8))


@settings(max_examples=100)
@given(
    counts=st.lists(st.integers(1, 10_000), min_size=3, max_size=40),
    low=st.floats(0.2, 0.8),
    high=st.floats(0.2, 0.8),
)
def test_step_thresholds_always_give_three_occupied_segments(
    counts: list[int], low: float, high: float
) -> None:
    values = np.arange(len(counts), dtype=np.float64) * 3.0 + 50.0
    first, second = step_thresholds(values, np.array(counts), (min(low, high), max(low, high)))
    assert first in values
    assert second in values
    assert first < second < values[-1]


def test_step_thresholds_on_lumpy_reference_features(reference: Reference) -> None:
    values, counts = reference.distinct("bonus_malus")
    assert counts[0] / counts.sum() > 0.5  # the atom at bonus-malus 50
    for name in STEP_FEATURES:
        values, counts = reference.distinct(name)
        for levels in ((0.2, 0.2), (0.2, 0.8), (0.8, 0.8)):
            a, b = step_thresholds(values, counts, levels)
            raw = reference.view.raw(name)
            segment = (raw > a).astype(int) + (raw > b)
            assert set(np.unique(segment).tolist()) == {0, 1, 2}, (name, levels)


@pytest.mark.parametrize("step_share", [0.0, 0.5, 1.0])
def test_nonlin_is_standardised_additive_and_has_the_documented_shapes(
    reference: Reference, step_share: float
) -> None:
    nonlin = build_nonlin(4, reference, step_share)
    assert len(nonlin.steps) == (0 if step_share == 0.0 else len(STEP_FEATURES))
    assert STEP_FEATURES == ("vehicle_age", "bonus_malus")  # no driver-age steps: they would
    # break the valley
    z = nonlin(reference.view)
    assert abs(float(np.mean(z))) < TOLERANCE
    assert abs(_sd(z) - 1.0) < TOLERANCE
    for shape in nonlin.smooth:
        low, high = SMOOTH_WEIGHT_RANGE[shape.feature]
        assert low <= shape.weight <= high
        assert float(np.abs(shape.saturated.coef).max()) <= SATURATION
        np.testing.assert_array_equal(shape.saturated.knots, shape.spline.knots)
        for coef in (shape.spline.coef, shape.saturated.coef):
            step = np.diff(coef)
            if SHAPES[shape.feature] == "increasing":
                assert (step >= 0).all(), shape.feature
            elif SHAPES[shape.feature] == "decreasing":
                assert (step <= 0).all(), shape.feature
            else:
                slopes = step / np.diff(greville(shape.spline.knots))
                turn = int(np.argmax(slopes > 0))
                assert (slopes[:turn] <= 0).all()
                assert (np.diff(slopes[turn:]) >= -1e-12).all()
    for step_shape in nonlin.steps:
        assert WEIGHT_RANGE[0] <= step_shape.weight <= WEIGHT_RANGE[1]
        direction = 1.0 if SHAPES[step_shape.feature] == "increasing" else -1.0
        assert (direction * np.diff(step_shape.levels) >= 0).all()
    # No residualisation: a monotone shape has a large linear part, so z_nonlin is far from
    # orthogonal to the linear design (it used to be orthogonal to 1e-9).
    design = linear_design(reference.view._frame)[0]
    centred = design[:, 1:] - design[:, 1:].mean(axis=0)
    correlation = centred.T.dot(z) / len(z) / np.sqrt(np.mean(centred * centred, axis=0))
    assert float(np.abs(correlation).max()) > 0.3
    again = NonlinComponent.from_dict(json.loads(json.dumps(nonlin.to_dict())))
    np.testing.assert_array_equal(again(reference.view), z)
    assert set(nonlin.to_dict()) == {"step_share", "smooth", "steps", "mean", "sd"}


def test_nonlin_parts_of_a_feature_add_up_to_the_component(reference: Reference) -> None:
    nonlin = build_nonlin(6, reference, 0.4)
    view = reference.view
    total = np.zeros(view.n)
    for name in NUMERIC_FEATURES:
        part = nonlin.main_effect(name, view.raw(name), view.t(name))
        if name not in SMOOTH_FEATURES:
            assert not part.any()
        total += part
    z = nonlin(view)
    np.testing.assert_allclose(z - total, float(np.mean(z - total)), rtol=0, atol=1e-12)


def test_shapes_refuse_inconsistent_parameters(reference: Reference) -> None:
    nonlin = build_nonlin(4, reference, 0.5)
    shape = nonlin.smooth[0]
    with pytest.raises(ValueError, match="same knots"):
        dataclasses.replace(shape, saturated=nonlin.smooth[1].saturated)
    too_large = Spline(shape.feature, 3, shape.saturated.knots, shape.saturated.coef * 10.0)
    with pytest.raises(ValueError, match="within"):
        dataclasses.replace(shape, saturated=too_large)
    with pytest.raises(ValueError, match="positive sd"):
        dataclasses.replace(shape, scale=0.0)
    step = nonlin.steps[0]
    with pytest.raises(ValueError, match="must be sorted"):
        dataclasses.replace(step, levels=step.levels[::-1])
    with pytest.raises(ValueError, match="has no step function"):
        StepShape("driver_age", (30.0, 50.0), np.array([3.0, 2.0, 1.0]), 0, 1, 0, 1, 1)
    assert isinstance(shape, SmoothShape)


def _interaction_contrast(
    evaluate: Callable[[FeatureView], np.ndarray],
    frame: pd.DataFrame,
    first: tuple[str, float, float],
    second: tuple[str, float, float],
) -> np.ndarray:
    """Return f(a1, b1) - f(a2, b1) - f(a1, b2) + f(a2, b2) for every policy of `frame`."""
    (a, a1, a2), (b, b1, b2) = first, second

    def at(x: float, y: float) -> np.ndarray:
        return evaluate(FeatureView(frame.assign(**{a: x, b: y})))

    return at(a1, b1) - at(a2, b1) - at(a1, b2) + at(a2, b2)


PAIRS_OF_SETTINGS = [
    (("driver_age", 20, 70), ("bonus_malus", 50, 180)),
    (("vehicle_age", 0, 25), ("density", 3.0, 20_000.0)),
    (("driver_age", 30, 85), ("vehicle_power", 4, 15)),
]


def test_nonlin_is_additive_in_the_features(reference: Reference) -> None:
    # Saturation acts on one feature at a time, so no interaction contrast survives.
    nonlin = build_nonlin(4, reference, 0.5)
    frame = reference.view._frame.head(50)
    for first, second in PAIRS_OF_SETTINGS:
        contrast = _interaction_contrast(nonlin, frame, first, second)
        assert float(np.abs(contrast).max()) < 1e-12, (first, second)


def test_inter_has_interaction_contrasts(reference: Reference) -> None:
    inter = build_inter(4, reference, order=2, n_terms=8)
    frame = reference.view._frame.head(50)
    contrast = _interaction_contrast(inter, frame, ("driver_age", 20, 70), ("bonus_malus", 50, 180))
    assert float(np.abs(contrast).min()) > 1e-3


# --- inter --------------------------------------------------------------------------------


def test_whitelists_have_the_sizes_of_the_config() -> None:
    for order, whitelist in WHITELISTS.items():
        assert len(whitelist) == MAX_INTERACTIONS[order]
        assert all(len(entry) == order for entry in whitelist)
        assert len(set(whitelist)) == len(whitelist)


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("dgp_seed", [0, 1, 2**127 + 5])
def test_term_selection_is_prefix_stable(order: int, dgp_seed: int) -> None:
    size = len(WHITELISTS[order])
    full = select_terms(dgp_seed, order, size)
    assert sorted(full) == list(range(size))
    for n in range(size + 1):
        assert select_terms(dgp_seed, order, n) == full[:n]
    with pytest.raises(ValueError, match="n_interactions must be from 0"):
        select_terms(dgp_seed, order, size + 1)
    with pytest.raises(ValueError, match="interaction_order must be 2 or 3"):
        select_terms(dgp_seed, 4, 1)


@pytest.mark.parametrize("feature", NUMERIC_FEATURES)
@pytest.mark.parametrize("dgp_seed", [0, 1, 2])
def test_additive_basis_is_full_rank_with_knots_at_data_values(feature: str, dgp_seed: int) -> None:
    reference = _reference(5_000, dgp_seed)
    values, _ = reference.distinct(feature)
    degree, knots = additive_basis(reference, feature)
    t = reference.view.t(feature)
    basis = spline_basis(knots, degree, t)
    np.testing.assert_allclose(basis.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    assert np.linalg.matrix_rank(basis) == basis.shape[1]
    points = np.log(values / 100.0) if feature == "bonus_malus" else values
    if feature == "density":
        points = np.log(values)
    if len(values) <= SATURATED_MAX:
        assert degree == 1
        assert basis.shape[1] == len(values)
        # On the reference sample the basis functions are the indicators of the values.
        indicators = np.round(basis)
        np.testing.assert_allclose(basis, indicators, rtol=0, atol=1e-12)
        assert (indicators.sum(axis=0) > 0).all()
    else:
        assert degree == 3
        interior = knots[4:-4]
        assert len(interior) == N_BASIS_KNOTS
        assert basis.shape[1] == N_BASIS_KNOTS + 4
        assert (np.diff(interior) > 0).all()
        assert np.isin(interior, points[1:-1]).all()
    assert knots[0] == points[0]
    assert knots[-1] == points[-1]


def test_vehicle_power_gets_one_basis_function_per_value(reference: Reference) -> None:
    values, _ = reference.distinct("vehicle_power")
    assert len(values) <= SATURATED_MAX
    assert additive_basis(reference, "vehicle_power")[0] == 1


def _own_additive_basis(inter: InterComponent, view: FeatureView) -> np.ndarray:
    """The additive functions of the term features in the design of inter, one per column.

    The intercept, the indicator of every level of each categorical feature of the terms and
    every basis function of each numeric one (including the functions the builder drops).
    """
    columns = [np.ones(view.n)]
    for name in inter.features:
        if name in CATEGORIES:
            codes = view.codes(name)
            columns.extend((codes == level).astype(float) for level in range(len(CATEGORIES[name])))
    return np.column_stack([*columns, inter.basis(view)])


@pytest.mark.parametrize(("order", "n_terms"), [(2, 3), (2, MAX_INTERACTIONS[2]), (3, 2), (3, 4)])
def test_inter_is_a_standardised_pure_interaction_of_its_own_features(
    reference: Reference, order: int, n_terms: int
) -> None:
    inter = build_inter(4, reference, order=order, n_terms=n_terms)
    z = inter(reference.view)
    assert abs(float(np.mean(z))) < TOLERANCE
    assert abs(_sd(z) - 1.0) < TOLERANCE
    # Orthogonal on R to every additive function of its own features in the design. A
    # least-squares residual is orthogonal to its design up to rounding: these moments of
    # standardised columns are below 1e-13 on 20,000 policies. TOLERANCE leaves four orders
    # of magnitude for rounding; before the fit the moments of the products are of order
    # 1e-2 to 0.4.
    block = _own_additive_basis(inter, reference.view)
    scale = np.sqrt(np.mean(block * block, axis=0))
    assert float(scale.min()) > 0.0
    assert float(np.abs(block.T.dot(z) / len(z) / scale).max()) < TOLERANCE
    assert 1.0 <= inter.condition < 100.0
    # The stored fit uses the intercept and the level columns of the term features only.
    allowed = {"intercept"} | {
        DESIGN_COLUMNS[index]
        for name in inter.features
        if name in CATEGORIES
        for index in range(DESIGN_SLICES[name].start, DESIGN_SLICES[name].stop)
    }
    assert {
        name for name, value in zip(DESIGN_COLUMNS, inter.fit, strict=True) if value != 0.0
    } <= allowed
    assert inter.basis_features == tuple(name for name in inter.features if name not in CATEGORIES)
    for term in inter.terms:
        assert set(term.features) <= set(inter.features)
        for name, scores in term.scores.items():
            assert scores.shape == (len(CATEGORIES[name]),)
        assert term.sign in (-1, 1)
        assert term.youth == (set(term.features) >= PRIOR_FEATURES)
    again = InterComponent.from_dict(json.loads(json.dumps(inter.to_dict())))
    np.testing.assert_array_equal(again(reference.view), z)
    assert list(inter.to_dict()) == ["order", "terms", "numeric", "fit", "mean", "sd", "condition"]
    assert list(inter.to_dict()["fit"]) == ["linear", "splines"]
    with pytest.raises(ValueError, match="at least one term"):
        build_inter(4, reference, order=2, n_terms=0)


def _other_values(frame: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Return `frame` with new values of the features `names`, drawn over their whole range."""
    generator = np.random.default_rng(0)
    changed = frame.copy()
    for name in names:
        if name in CATEGORIES:
            levels = generator.choice(np.array(CATEGORIES[name]), len(frame))
            changed[name] = pd.Categorical(levels, categories=CATEGORIES[name])
        elif name == "density":
            log_high = np.log(FEATURE_RANGE[name][1])
            changed[name] = np.exp(generator.uniform(0.0, log_high, len(frame)))
        else:
            low, high = FEATURE_RANGE[name]
            changed[name] = generator.integers(int(low), int(high), endpoint=True, size=len(frame))
    return changed


@pytest.mark.parametrize(("order", "n_terms"), [(2, 1), (2, 2), (2, 3), (3, 1), (3, 2)])
@pytest.mark.parametrize("dgp_seed", [0, 5])
def test_inter_depends_only_on_the_features_of_its_terms(
    reference: Reference, order: int, n_terms: int, dgp_seed: int
) -> None:
    inter = build_inter(dgp_seed, reference, order=order, n_terms=n_terms)
    frame = reference.view._frame.head(500)
    z = inter(FeatureView(frame))
    others = [
        name for name in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES) if name not in inter.features
    ]
    assert others
    # Every other feature changed, over its whole range: z_inter is bit-identical.
    np.testing.assert_array_equal(inter(FeatureView(_other_values(frame, others))), z)
    # A feature of a term does change it.
    for name in inter.features:
        changed = inter(FeatureView(_other_values(frame, [name])))
        assert float(np.abs(changed - z).max()) > 1e-3, name


def test_inter_fit_may_use_only_the_features_of_its_terms(reference: Reference) -> None:
    inter = build_inter(4, reference, order=2, n_terms=1)
    allowed = {"intercept"} | {
        DESIGN_COLUMNS[index]
        for name in inter.features
        if name in CATEGORIES
        for index in range(DESIGN_SLICES[name].start, DESIGN_SLICES[name].stop)
    }
    refused = set()
    for index, name in enumerate(DESIGN_COLUMNS):
        fit = inter.fit.copy()
        fit[index] += 0.5
        if name in allowed:
            dataclasses.replace(inter, fit=fit)
        else:
            refused.add(name)
            with pytest.raises(ValueError, match="only the features of the terms"):
                dataclasses.replace(inter, fit=fit)
    # Every t_j (the splines carry the numeric features) and the levels of the other features.
    assert set(NUMERIC_FEATURES) <= refused
    outside = [name for name in CATEGORICAL_FEATURES if name not in inter.features]
    assert outside
    for name in outside:
        assert set(DESIGN_COLUMNS[DESIGN_SLICES[name]]) <= refused, name


def test_inter_terms_depend_only_on_their_own_stream(reference: Reference) -> None:
    small = build_inter(9, reference, order=2, n_terms=2)
    large = build_inter(9, reference, order=2, n_terms=8)
    for a, b in zip(small.terms, large.terms[:2], strict=True):
        assert a.to_dict() == b.to_dict()


def test_term_signs_are_drawn_except_for_youth_and_power(reference: Reference) -> None:
    # The prior fixes the sign of the terms with driver_age and vehicle_power; every other
    # term takes +1 or -1 with probability one half. Over 40 worlds each non-prior pair is
    # selected 40 times, so a sign that never occurred would have probability 2 * 2**-40.
    signs: dict[tuple[str, ...], set[int]] = {}
    for dgp_seed in range(40):
        for order in (2, 3):
            inter = build_inter(dgp_seed, reference, order=order, n_terms=MAX_INTERACTIONS[order])
            for term in inter.terms:
                signs.setdefault(term.features, set()).add(term.sign)
                assert term.youth == (set(term.features) >= PRIOR_FEATURES)
    assert set(signs) == set(PAIRS) | set(TRIPLES)
    for features, seen in signs.items():
        if set(features) >= PRIOR_FEATURES:
            assert seen == {1}, features
        else:
            assert seen == {-1, 1}, features
    assert {PAIRS[0], TRIPLES[0]} == {
        entry for entry in (*PAIRS, *TRIPLES) if set(entry) >= PRIOR_FEATURES
    }


def _term_alone(inter: InterComponent, features: tuple[str, ...]) -> InterComponent:
    """The component with one term only, without its additive fit (use its `raw`)."""
    term = next(term for term in inter.terms if term.features == features)
    assert (term.sign, term.youth) == (1, True)
    splines = tuple(spline for spline in inter.splines if spline.feature in term.features)
    zeros = np.zeros(len(DESIGN_COLUMNS))
    return dataclasses.replace(inter, terms=(term,), splines=splines, fit=zeros)


def test_youth_and_power_term_raises_the_risk_of_young_drivers_in_powerful_cars(
    reference: Reference,
) -> None:
    # Term 1 alone, as z_inter holds it before the additive fit is subtracted (which leaves
    # differences-in-differences unchanged). With the reference policy at the means of age and
    # power on R, where both factors are zero, the difference-in-differences of a young driver
    # (factor sat(-(A - c) / sd) > 0) in a powerful car (factor > 0) is T(y * p) - T(0) with T
    # increasing, so it is positive in every world.
    centre_age, _ = reference.moments("driver_age")
    centre_power, _ = reference.moments("vehicle_power")
    frame = reference.view._frame.head(5)
    for dgp_seed in range(10):
        inter = build_inter(dgp_seed, reference, order=2, n_terms=MAX_INTERACTIONS[2])
        alone = _term_alone(inter, PAIRS[0])
        for age, power in itertools.product((18.0, 25.0, 35.0), (9.0, 12.0, 15.0)):
            contrast = _interaction_contrast(
                alone.raw,
                frame,
                ("driver_age", age, centre_age),
                ("vehicle_power", power, centre_power),
            )
            assert (contrast > 0).all(), (dgp_seed, age, power)


def test_youth_and_power_contrast_flips_with_density_in_the_triple(reference: Reference) -> None:
    # The prior holds for pairs only. In triple 1 the same contrast is multiplied by the
    # density factor sat((log density - c) / sd): T(y * p * d) - T(0) is positive above the
    # mean log density and negative below it, where about half of the policies are.
    centre_age, _ = reference.moments("driver_age")
    centre_power, _ = reference.moments("vehicle_power")
    centre_density, sd_density = reference.moments("density")
    below = float(np.mean(reference.view.t("density") < centre_density))
    assert 0.35 < below < 0.65, below
    frame = reference.view._frame.head(5)
    for dgp_seed in range(10):
        inter = build_inter(dgp_seed, reference, order=3, n_terms=MAX_INTERACTIONS[3])
        alone = _term_alone(inter, TRIPLES[0])
        for shift, sign in ((1.0, 1.0), (-1.0, -1.0)):
            density = math.exp(centre_density + shift * sd_density)
            contrast = _interaction_contrast(
                alone.raw,
                frame.assign(density=density),
                ("driver_age", 20.0, centre_age),
                ("vehicle_power", 13.0, centre_power),
            )
            assert (sign * contrast > 0).all(), (dgp_seed, shift)


def test_inter_term_validates_sign_and_youth(reference: Reference) -> None:
    inter = build_inter(3, reference, order=2, n_terms=MAX_INTERACTIONS[2])
    prior = next(term for term in inter.terms if term.youth)
    other = next(term for term in inter.terms if not term.youth)
    for bad in (0, 2, True, -1.5):
        with pytest.raises(ValueError, match="sign of a term"):
            dataclasses.replace(other, sign=bad)
    with pytest.raises(ValueError, match="youth factor and sign"):
        dataclasses.replace(prior, sign=-1)
    with pytest.raises(ValueError, match="youth factor and sign"):
        dataclasses.replace(prior, youth=False)
    with pytest.raises(ValueError, match="youth factor and sign"):
        dataclasses.replace(other, youth=True)
    assert InterTerm.from_dict(json.loads(json.dumps(prior.to_dict()))).to_dict() == (
        prior.to_dict()
    )


# --- the severity components (spec §10.3) -------------------------------------------------


def test_targets_and_stream_roots() -> None:
    assert TARGETS == ("frequency", "severity")
    roots = ("lin", "nonlin", "inter", "highcard", "spatial")
    assert [stream_root(name, "severity") for name in roots] == [
        "sev_lin",
        "sev_nonlin",
        "sev_inter",
        "sev_highcard",
        "sev_spatial",
    ]
    assert [stream_root(name, "frequency") for name in roots] == list(roots)
    # Every root of a component is a registered world stream (spec §12.2).
    for name in (*roots, *(f"sev_{name}" for name in roots)):
        assert STREAMS[name] is Domain.WORLD, name
    with pytest.raises(TypeError, match="target must be a str"):
        check_target(None)
    with pytest.raises(ValueError, match="'frequency' or 'severity'"):
        check_target("pure_premium")
    with pytest.raises(ValueError, match="'frequency', 'severity' or 'drift'"):
        build_lin(5, _reference(2_000), target="claims")
    # The drift world (spec §12.8): roots for lin, nonlin and inter only; the high-cardinality
    # components are shared and accept no drift target.
    assert COMPONENT_TARGETS == ("frequency", "severity", "drift") == (*TARGETS, DRIFT_TARGET)
    assert [stream_root(name, "drift") for name in DRIFT_COMPONENTS] == [
        "drift_lin",
        "drift_nonlin",
        "drift_inter",
    ]
    for name in DRIFT_COMPONENTS:
        assert STREAMS[f"drift_{name}"] is Domain.WORLD, name
    for name in ("highcard", "spatial"):
        with pytest.raises(ValueError, match="shared"):
            stream_root(name, "drift")
    assert check_target("drift", drift=True) == "drift"
    with pytest.raises(ValueError, match="'frequency' or 'severity', got 'drift'"):
        check_target("drift")
    with pytest.raises(ValueError, match="'frequency', 'severity' or 'drift'"):
        check_target("claims", drift=True)


def test_severity_directions_differ_from_the_frequency_only_for_density() -> None:
    # The drift world has the frequency's directions (spec §12.8).
    assert LINEAR_SIGNS == {
        "frequency": LINEAR_SIGN,
        "severity": SEVERITY_LINEAR_SIGN,
        "drift": LINEAR_SIGN,
    }
    assert TARGET_SHAPES == {"frequency": SHAPES, "severity": SEVERITY_SHAPES, "drift": SHAPES}
    assert {name for name in LINEAR_SIGN if LINEAR_SIGN[name] != SEVERITY_LINEAR_SIGN[name]} == {
        "density"
    }
    assert {name for name in SHAPES if SHAPES[name] != SEVERITY_SHAPES[name]} == {"density"}
    assert SEVERITY_SHAPES["density"] == "decreasing"
    for name, shape in SEVERITY_SHAPES.items():
        if shape != "valley":
            assert SEVERITY_LINEAR_SIGN[name] == (1 if shape == "increasing" else -1), name
    t = np.linspace(*TRANSFORM_RANGE["density"], 1_001)
    np.testing.assert_array_equal(anchor("density", t, target="severity"), np.exp(-t / 3.0))
    np.testing.assert_array_equal(
        anchor("density", t, target="severity"), -anchor("density", t, target="frequency")
    )
    for feature in SMOOTH_FEATURES:
        if feature != "density":
            grid = np.linspace(*TRANSFORM_RANGE[feature], 1_001)
            np.testing.assert_array_equal(
                anchor(feature, grid, target="severity"), anchor(feature, grid)
            )
    knots = draw_knots("density", np.linspace(0.1, 0.9, N_KNOTS))
    frequency, condition = fit_anchor("density", knots)
    severity, condition_severity = fit_anchor("density", knots, target="severity")
    # The fit is linear in the anchor: negating the anchor negates the fit up to rounding.
    np.testing.assert_allclose(severity, -frequency, rtol=0, atol=1e-12)
    assert condition_severity == condition
    values = np.array([1.0, 3.0, 2.0, 0.0, 5.0, 4.0, 6.0, 0.5, 2.5, 1.5])
    assert (np.diff(constrain("density", values, knots, 0, target="severity")) <= 0).all()
    assert (np.diff(constrain("density", values, knots, 0)) >= 0).all()


def test_severity_lin_has_the_severity_signs_and_its_own_streams(reference: Reference) -> None:
    frequency = build_lin(5, reference)
    lin = build_lin(5, reference, target="severity")
    assert lin.target == "severity"
    z = lin(reference.view)
    assert abs(float(np.mean(z))) < TOLERANCE
    assert abs(_sd(z) - 1.0) < TOLERANCE
    low, high = COEFFICIENT_RANGE
    for index, name in enumerate(NUMERIC_FEATURES):
        magnitude = float(world_stream(5, "sev_lin", name).uniform(low, high))
        assert lin.coefficients[index] == SEVERITY_LINEAR_SIGN[name] * magnitude
        assert abs(lin.coefficients[index]) != abs(frequency.coefficients[index])
    for name in CATEGORICAL_FEATURES:
        drawn = world_stream(5, "sev_lin", name).standard_normal(len(CATEGORIES[name]))
        np.testing.assert_array_equal(lin.level_effects[name], LEVEL_SD[name] * drawn)
    # The frequency description keeps its v0.1 layout; the severity one names its target.
    assert "target" not in frequency.to_dict()
    description = json.loads(json.dumps(lin.to_dict()))
    assert description["target"] == "severity"
    again = LinComponent.from_dict(description)
    assert again.target == "severity"
    np.testing.assert_array_equal(again(reference.view), z)
    del description["target"]
    with pytest.raises(ValueError, match=r"\['density'\] lack the frequency signs"):
        LinComponent.from_dict(description)
    with pytest.raises(ValueError, match="lack the severity signs"):
        dataclasses.replace(frequency, target="severity")


@pytest.mark.parametrize("step_share", [0.0, 0.5, 1.0])
def test_severity_nonlin_has_the_severity_shapes(reference: Reference, step_share: float) -> None:
    nonlin = build_nonlin(4, reference, step_share, target="severity")
    frequency = build_nonlin(4, reference, step_share)
    assert nonlin.target == "severity"
    z = nonlin(reference.view)
    assert abs(float(np.mean(z))) < TOLERANCE
    assert abs(_sd(z) - 1.0) < TOLERANCE
    for shape, other in zip(nonlin.smooth, frequency.smooth, strict=True):
        assert shape.target == "severity"
        expected = world_stream(4, "sev_nonlin", shape.feature).random(N_KNOTS)
        np.testing.assert_array_equal(shape.spline.knots, draw_knots(shape.feature, expected))
        assert not np.array_equal(shape.spline.knots, other.spline.knots)
        for coef in (shape.spline.coef, shape.saturated.coef):
            step = np.diff(coef)
            if SEVERITY_SHAPES[shape.feature] == "increasing":
                assert (step >= 0).all(), shape.feature
            elif SEVERITY_SHAPES[shape.feature] == "decreasing":
                assert (step <= 0).all(), shape.feature
                assert (step < 0).any(), shape.feature
            else:
                slopes = step / np.diff(greville(shape.spline.knots))
                turn = int(np.argmax(slopes > 0))
                assert (slopes[:turn] <= 0).all()
                assert (np.diff(slopes[turn:]) >= -1e-12).all()
    density = nonlin.smooth[SMOOTH_FEATURES.index("density")]
    t = np.linspace(*TRANSFORM_RANGE["density"], 501)
    assert (np.diff(density.value(t)) <= 1e-12).all()  # density lowers the severity
    for step_shape in nonlin.steps:
        assert step_shape.target == "severity"
        direction = 1.0 if SEVERITY_SHAPES[step_shape.feature] == "increasing" else -1.0
        assert (direction * np.diff(step_shape.levels) >= 0).all()
    assert set(frequency.to_dict()) == {"step_share", "smooth", "steps", "mean", "sd"}
    description = json.loads(json.dumps(nonlin.to_dict()))
    assert description["target"] == "severity"
    again = NonlinComponent.from_dict(description)
    np.testing.assert_array_equal(again(reference.view), z)
    assert all(part.target == "severity" for part in (*again.smooth, *again.steps))
    del description["target"]
    with pytest.raises(ValueError, match="'density' must be increasing for the frequency"):
        NonlinComponent.from_dict(description)


def test_smooth_and_step_shapes_check_the_shapes_of_their_target(reference: Reference) -> None:
    nonlin = build_nonlin(4, reference, 0.5, target="severity")
    density = nonlin.smooth[SMOOTH_FEATURES.index("density")]
    with pytest.raises(ValueError, match="must be increasing for the frequency"):
        dataclasses.replace(density, target="frequency")
    age = nonlin.smooth[0]
    broken = Spline(age.feature, 3, age.spline.knots, -age.spline.coef)  # a hill
    with pytest.raises(ValueError, match="must be valley"):
        dataclasses.replace(age, spline=broken)
    # The step features have the same direction for both targets.
    step = nonlin.steps[0]
    assert dataclasses.replace(step, target="frequency").target == "frequency"
    mixed = (dataclasses.replace(step, target="frequency"), *nonlin.steps[1:])
    with pytest.raises(ValueError, match="shape and step function must be for the severity"):
        dataclasses.replace(nonlin, steps=mixed)


@pytest.mark.parametrize(("order", "n_terms"), [(2, 3), (2, MAX_INTERACTIONS[2]), (3, 4)])
def test_severity_inter_is_built_alike_from_its_own_streams(
    reference: Reference, order: int, n_terms: int
) -> None:
    inter = build_inter(4, reference, order=order, n_terms=n_terms, target="severity")
    assert inter.target == "severity"
    expected = select_terms(4, order, n_terms, target="severity")
    assert tuple(term.index - 1 for term in inter.terms) == expected
    ranks = world_stream(4, "sev_inter", "pairs" if order == 2 else "triples").random(
        len(WHITELISTS[order])
    )
    assert expected == tuple(int(i) for i in np.argsort(ranks, kind="stable")[:n_terms])
    weights = [
        float(world_stream(4, "sev_inter", f"term_{number:02d}").uniform(*WEIGHT_RANGE))
        for number in range(1, n_terms + 1)
    ]
    assert [term.weight for term in inter.terms] == weights
    z = inter(reference.view)
    assert abs(float(np.mean(z))) < TOLERANCE
    assert abs(_sd(z) - 1.0) < TOLERANCE
    block = _own_additive_basis(inter, reference.view)
    scale = np.sqrt(np.mean(block * block, axis=0))
    # Orthogonal to the additive functions of its features, as the frequency's inter.
    assert float(np.abs(block.T.dot(z) / len(z) / scale).max()) < TOLERANCE
    for term in inter.terms:
        assert term.youth == (set(term.features) >= PRIOR_FEATURES)
        if term.youth:
            assert term.sign == 1
    description = json.loads(json.dumps(inter.to_dict()))
    assert description["target"] == "severity"
    again = InterComponent.from_dict(description)
    assert again.target == "severity"
    np.testing.assert_array_equal(again(reference.view), z)
    frequency = build_inter(4, reference, order=order, n_terms=n_terms)
    assert "target" not in frequency.to_dict()
    assert frequency.target == "frequency"
