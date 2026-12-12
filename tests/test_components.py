"""Tests of the building blocks of the truth components (insbench.components, spec §5)."""

import json
import math
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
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
    MAX_CONDITION,
    SATURATION,
    moments,
    residual_scale,
    saturate,
    solve_centred,
    spread,
)
from insbench.components.inter import (
    N_BASIS_KNOTS,
    SATURATED_MAX,
    WHITELISTS,
    additive_basis,
    select_terms,
)
from insbench.components.nonlin import (
    KNOT_MARGIN,
    MIN_KNOT_GAP,
    N_KNOTS,
    SMOOTH_FEATURES,
    STEP_FEATURES,
    anchor,
    draw_knots,
    fit_anchor,
    step_thresholds,
)
from insbench.config import MAX_INTERACTIONS, resolve_knobs
from insbench.portfolio import (
    CATEGORIES,
    DESIGN_COLUMNS,
    LINEAR_SIGN,
    NUMERIC_FEATURES,
    TRANSFORM_RANGE,
    linear_design,
)
from insbench.world import reference_sample

TOLERANCE = 1e-9


def _reference(n: int, dependence_strength: float = 1.0) -> Reference:
    knobs = resolve_knobs(2, {"dependence_strength": dependence_strength})
    frame, exposure = reference_sample(knobs, 11, n_ref=n)
    return Reference(frame, exposure)


@pytest.fixture(scope="module")
def reference() -> Reference:
    return _reference(20_000)


def _sd(values: np.ndarray) -> float:
    return moments(values)[1]


# --- numerics -----------------------------------------------------------------------------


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
    frame, _ = reference_sample(resolve_knobs(0), 2, n_ref=1_000)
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
    frame, exposure = reference_sample(resolve_knobs(0), 3, n_ref=1_000)
    frame = frame.assign(
        region=pd.Categorical(["R01"] * len(frame), categories=CATEGORIES["region"])
    )
    with pytest.raises(WorldError, match="no policy with region = 'R02'"):
        Reference(frame, exposure)
    with pytest.raises(ValueError, match="one value per reference policy"):
        Reference(frame, exposure[:10])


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
    # With spread knots the spline follows the anchor; knots crowded at one end (the extreme
    # draws above) still give a well-conditioned fit but a coarse one, which is acceptable:
    # the anchor is only a starting point for the coefficient noise.
    knots = draw_knots(feature, np.linspace(0.05, 0.95, N_KNOTS))
    error = Spline(feature, 3, knots, fit_anchor(feature, knots)[0])(t) - target
    assert float(np.abs(error).max()) < 0.05 * float(np.ptp(target))


def test_anchor_rejects_a_feature_without_a_shape() -> None:
    with pytest.raises(ValueError, match="has no smooth shape"):
        anchor("vehicle_power", np.zeros(3))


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
def test_nonlin_is_standardised_and_orthogonal_to_the_linear_design(
    reference: Reference, step_share: float
) -> None:
    nonlin = build_nonlin(4, reference, step_share)
    assert len(nonlin.steps) == (0 if step_share == 0.0 else len(STEP_FEATURES))
    z = nonlin(reference.view)
    assert abs(float(np.mean(z))) < TOLERANCE
    assert abs(_sd(z) - 1.0) < TOLERANCE
    design = linear_design(reference.view._frame)[0]
    scale = np.sqrt(np.mean(design * design, axis=0))
    assert float(np.abs(design.T.dot(z) / len(z) / scale).max()) < TOLERANCE
    assert 1.0 <= nonlin.condition < 100.0
    again = NonlinComponent.from_dict(json.loads(json.dumps(nonlin.to_dict())))
    np.testing.assert_array_equal(again(reference.view), z)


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
@pytest.mark.parametrize("dependence_strength", [0.0, 1.0, 2.0])
def test_additive_basis_is_full_rank_with_knots_at_data_values(
    feature: str, dependence_strength: float
) -> None:
    reference = _reference(5_000, dependence_strength)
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


@pytest.mark.parametrize("order", [2, 3])
def test_inter_is_a_standardised_pure_interaction(reference: Reference, order: int) -> None:
    z_nonlin = build_nonlin(4, reference, 0.3)(reference.view)
    inter = build_inter(
        4, reference, order=order, n_terms=MAX_INTERACTIONS[order], z_nonlin=z_nonlin
    )
    z = inter(reference.view, z_nonlin)
    assert abs(float(np.mean(z))) < TOLERANCE
    assert abs(_sd(z) - 1.0) < TOLERANCE
    design = linear_design(reference.view._frame)[0]
    block = np.column_stack([design, z_nonlin, inter.basis(reference.view)])
    scale = np.sqrt(np.mean(block * block, axis=0))
    assert float(np.abs(block.T.dot(z) / len(z) / scale).max()) < TOLERANCE
    assert 1.0 <= inter.condition < 100.0
    assert inter.nonlin_share is not None
    assert 0.0 < inter.nonlin_share <= 1.0
    for term in inter.terms:
        for name, scores in term.scores.items():
            assert scores.shape == (len(CATEGORIES[name]),)
    again = InterComponent.from_dict(json.loads(json.dumps(inter.to_dict())))
    np.testing.assert_array_equal(again(reference.view, z_nonlin), z)
    with pytest.raises(ValueError, match="needs z_nonlin"):
        inter(reference.view)


def test_inter_without_nonlin_needs_no_z_nonlin(reference: Reference) -> None:
    inter = build_inter(4, reference, order=2, n_terms=3)
    assert inter.on_nonlin is None
    assert inter.nonlin_share is None
    z = inter(reference.view)
    assert abs(_sd(z) - 1.0) < TOLERANCE
    with pytest.raises(ValueError, match="at least one term"):
        build_inter(4, reference, order=2, n_terms=0)


def test_inter_terms_depend_only_on_their_own_stream(reference: Reference) -> None:
    small = build_inter(9, reference, order=2, n_terms=2)
    large = build_inter(9, reference, order=2, n_terms=8)
    for a, b in zip(small.terms, large.terms[:2], strict=True):
        assert a.to_dict() == b.to_dict()
