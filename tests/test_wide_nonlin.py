"""The wide ``nonlin`` component (spec §14.2.3, §14.2.5, §14.2.7; DW F6, F13).

Tuning worlds only: dgp_seed 0-99, and 0-199 for the margin of the candidate rule (D-023,
D-157). The reference sample of the builder tests is that of dgp_seed 11 on 20,000
policies, on which the frequency candidates of dgp_seed 11, 24, 27 and 37 are 4, 3, 2 and 1
(the other dgp_seed 0-39 accept candidate 0).
"""

import json
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from insbench import world as world_module
from insbench.components import Reference, WorldError
from insbench.components import nonlin as nonlin_module
from insbench.components._features import linear_share
from insbench.components._numerics import moments
from insbench.components.nonlin import (
    GRID_SIZE,
    N_CANDIDATES,
    N_KNOTS,
    NU_MIN,
    SMOOTH_FEATURES,
    SMOOTH_WEIGHT_RANGE,
    STEP_FEATURES,
    TARGET_SHAPES,
    NonlinComponent,
    WideNonlin,
    anchor,
    build_nonlin,
    draw_knots,
    fit_anchor,
)
from insbench.components.shapes import (
    CAP_RANGE,
    CORE_FEATURES,
    DATA_RANGE_PERCENT,
    FAMILIES,
    HINGE_RANGE,
    N_SHAPE_UNIFORMS,
    PARAMETERS,
    POWER_RANGE,
    SIGMOID_CENTRE_RANGE,
    SIGMOID_WIDTH_RANGE,
    VALLEY_FAMILY,
    VALLEY_ONSET_RANGE,
    VALLEY_POWER_RANGE,
    VALLEY_RISE_RANGE,
    VALLEY_TAU_RANGE,
    WIDE_ACTIVITY,
    AnchorSpec,
    anchor_curve,
    data_range,
    draw_anchor,
    log_uniform_at,
    uniform_at,
)
from insbench.config import resolve_knobs
from insbench.portfolio import TRANSFORM_RANGE, transform
from insbench.rng import world_stream
from insbench.world import N_REF, reference_sample

TOLERANCE = 1e-9
MONOTONE = ("vehicle_age", "bonus_malus", "density")
HIGH_FLOOR = 0.25
"""A floor above `NU_MIN` for the tests of the search: at `NU_MIN` it rarely passes candidate 0."""
LATE = {5: 9, 7: 2, 11: 4, 14: 1, 24: 3, 27: 2, 34: 1, 37: 1}
"""``dgp_seed`` -> accepted candidate at `HIGH_FLOOR` on the fixture reference (worlds 0-39)."""
LATE_AT_NU_MIN = {96: 1, 99: 1}
"""The same at `NU_MIN`, for the worlds 90-99."""


@pytest.fixture(scope="module")
def reference() -> Reference:
    return Reference(*reference_sample(11, n_ref=20_000))


@pytest.fixture(scope="module")
def wide(reference: Reference) -> dict[int, NonlinComponent]:
    return {seed: build_nonlin(seed, reference, 0.5, world_structure="wide") for seed in range(20)}


class _Spy:
    """A generator that records its draws: (stream, method, how many numbers)."""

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


class _Streams:
    """The streams of `insbench.components.nonlin`: their creation order and their draws."""

    def __init__(self) -> None:
        self.created: list[str] = []
        self.draws: list[tuple[str, str, int]] = []

    def __call__(self, dgp_seed: int, root: str, *sub: str) -> Any:
        name = "/".join((root, *sub))
        self.created.append(name)
        return _Spy(world_stream(dgp_seed, root, *sub), name, self.draws)

    def of(self, name: str) -> list[tuple[str, int]]:
        return [(method, size) for stream, method, size in self.draws if stream == name]


@pytest.fixture
def streams(monkeypatch: pytest.MonkeyPatch) -> _Streams:
    spy = _Streams()
    monkeypatch.setattr(nonlin_module, "world_stream", spy)
    return spy


@pytest.fixture
def high_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Raise the floor to `HIGH_FLOOR`, so that some worlds search several candidates."""
    monkeypatch.setattr(nonlin_module, "NU_MIN", HIGH_FLOOR)


@pytest.fixture
def shares(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The non-linear share of every candidate that the builder evaluates, in order."""
    recorded: list[float] = []
    real = nonlin_module._nonlinear_share

    def record(reference: Reference, smooth: Any) -> float:
        value = real(reference, smooth)
        recorded.append(value)
        return value

    monkeypatch.setattr(nonlin_module, "_nonlinear_share", record)
    return recorded


def _forced(
    monkeypatch: pytest.MonkeyPatch, family: str | None = None, *, active: bool = True
) -> None:
    """Make every monotone candidate draw `family` (and the activity `active`)."""
    real = nonlin_module.draw_anchor

    def draw(shape: str, uniforms: np.ndarray) -> AnchorSpec:
        values = np.array(uniforms, dtype=np.float64)
        if shape != "valley":
            values[0] = 0.0 if active else WIDE_ACTIVITY
            if family is not None:
                values[1] = (FAMILIES.index(family) + 0.5) / len(FAMILIES)
        return real(shape, values)

    monkeypatch.setattr(nonlin_module, "draw_anchor", draw)


def _has_class(values: np.ndarray, shape: str) -> bool:
    """Whether `values` follow the class `shape`, up to rounding of the spline evaluation."""
    tolerance = 1e-12 * max(1.0, float(np.abs(values).max()))
    steps = np.diff(values)
    steps = np.where(np.abs(steps) <= tolerance, 0.0, steps)
    if shape == "increasing":
        return bool((steps >= 0.0).all())
    if shape == "decreasing":
        return bool((steps <= 0.0).all())
    signs = [int(sign) for sign in np.sign(steps) if sign != 0]
    return signs == sorted(signs)


def _grid(feature: str) -> np.ndarray:
    low, high = TRANSFORM_RANGE[feature]
    return np.linspace(low, high, GRID_SIZE)


# --- helpers of spec §14.2.3 ---------------------------------------------------------------


def test_uniform_and_log_uniform_maps():
    assert uniform_at(0.2, 0.8, 0.0) == 0.2
    assert uniform_at(0.2, 0.8, 0.5) == pytest.approx(0.5, abs=1e-15)
    assert log_uniform_at(1.5, 4.0, 0.0) == 1.5
    assert log_uniform_at(1.5, 4.0, 0.5) == pytest.approx(math.sqrt(1.5 * 4.0), rel=1e-15)
    assert log_uniform_at(1.5, 4.0, 1.0 - 2.0**-53) < 4.0


def test_data_range_is_the_first_and_99th_percentile_on_r(reference):
    assert DATA_RANGE_PERCENT == (1, 99)
    for name in ("driver_age", *MONOTONE):
        values, counts = reference.distinct(name)
        cumulative = np.cumsum(counts)
        total = int(counts.sum())
        q01 = min(v for v, c in zip(values, cumulative, strict=True) if 100 * c >= total)
        q99 = min(v for v, c in zip(values, cumulative, strict=True) if 100 * c >= 99 * total)
        low, high = data_range(reference, name)
        assert (low, high) == tuple(float(x) for x in transform(name, np.array([q01, q99])))
        assert TRANSFORM_RANGE[name][0] <= low < high <= TRANSFORM_RANGE[name][1]
    with pytest.raises(ValueError, match="not a numeric feature"):
        data_range(reference, "fuel")


def test_an_empty_data_range_is_a_world_error(reference, monkeypatch):
    monkeypatch.setattr("insbench.components.shapes.DATA_RANGE_PERCENT", (50, 50))
    with pytest.raises(WorldError, match="the data range of 'bonus_malus' on the reference"):
        data_range(reference, "bonus_malus")  # 64 % of the policies have bonus-malus 50


# --- the six families and the valley on hand-made uniforms ---------------------------------


@pytest.mark.parametrize("index", range(len(FAMILIES)))
def test_draw_anchor_picks_each_family_with_its_parameters(index):
    family = FAMILIES[index]
    assert FAMILIES == ("anchor", "convex", "concave", "sigmoid", "hinge", "cap")
    v = [0.1, (index + 0.5) / 6, 0.25, 0.75, 0.5, 0.5, 0.9]
    spec = draw_anchor("increasing", np.array(v))
    assert (spec.active, spec.family) == (True, family)
    expected = {
        "anchor": {},
        "convex": {"power": log_uniform_at(*POWER_RANGE, 0.25)},
        "concave": {"power": log_uniform_at(*POWER_RANGE, 0.25)},
        "sigmoid": {
            "centre": uniform_at(*SIGMOID_CENTRE_RANGE, 0.25),
            "width": log_uniform_at(*SIGMOID_WIDTH_RANGE, 0.75),
        },
        "hinge": {"start": uniform_at(*HINGE_RANGE, 0.25)},
        "cap": {"end": uniform_at(*CAP_RANGE, 0.25)},
    }[family]
    assert dict(spec.parameters) == expected
    assert tuple(spec.parameters) == PARAMETERS[family]
    # The family edges: floor(6 v1), capped at 5.
    edge = draw_anchor("decreasing", np.array([0.1, index / 6, 0.25, 0.75, 0.5, 0.5, 0.9]))
    assert edge.family == family
    # v4, v5 and v6 are spare for a monotone feature: they change nothing.
    other = draw_anchor("increasing", np.array([*v[:4], 0.0, 0.99, 0.0]))
    assert other.to_dict() == spec.to_dict()


def test_draw_anchor_activity_and_edges():
    assert WIDE_ACTIVITY == 0.9
    below = draw_anchor("increasing", np.array([np.nextafter(0.9, 0.0), 0.0, 0, 0, 0, 0, 0]))
    assert below.active
    assert not draw_anchor("increasing", np.array([0.9, 0.0, 0, 0, 0, 0, 0])).active
    assert draw_anchor("increasing", np.array([0.0, 1.0 - 2.0**-53, 0, 0, 0, 0, 0])).family == "cap"
    with pytest.raises(ValueError, match=f"expected {N_SHAPE_UNIFORMS} uniforms, got 6"):
        draw_anchor("increasing", np.zeros(6))
    with pytest.raises(ValueError, match="unknown shape class"):
        draw_anchor("flat", np.zeros(N_SHAPE_UNIFORMS))


def test_draw_anchor_of_the_valley():
    v = np.array([0.9, 0.9, 0.1, 0.2, 0.3, 0.4, 0.5])
    spec = draw_anchor("valley", v)
    assert (spec.active, spec.family) == (True, VALLEY_FAMILY)
    assert dict(spec.parameters) == {
        "tau": log_uniform_at(*VALLEY_TAU_RANGE, 0.1),
        "onset": uniform_at(*VALLEY_ONSET_RANGE, 0.2),
        "power": uniform_at(*VALLEY_POWER_RANGE, 0.3),
        "rise": log_uniform_at(*VALLEY_RISE_RANGE, 0.4),
    }
    # v0, v1 and v6 are drawn and unused: the valley is always active.
    again = draw_anchor("valley", np.array([0.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.99]))
    assert again.to_dict() == spec.to_dict()


@pytest.mark.parametrize("family", [name for name in FAMILIES if name != "anchor"])
@pytest.mark.parametrize("shape", ["increasing", "decreasing"])
def test_family_curves_follow_their_formulas(family, shape):
    spec = draw_anchor(
        shape,
        np.array([0.0, (FAMILIES.index(family) + 0.5) / 6, 0.4, 0.6, 0.0, 0.0, 0.0]),
    )
    curve = anchor_curve(spec, shape, (2.0, 6.0))
    assert curve is not None
    t = np.linspace(0.0, 8.0, 801)  # beyond the span on both sides: clipped
    u = np.clip((t - 2.0) / 4.0, 0.0, 1.0)
    p = spec.parameters
    g = {
        "convex": lambda: u ** p["power"],
        "concave": lambda: 1.0 - (1.0 - u) ** p["power"],
        "sigmoid": lambda: 1.0 / (1.0 + np.exp(-(u - p["centre"]) / p["width"])),
        "hinge": lambda: np.maximum(0.0, u - p["start"]),
        "cap": lambda: np.minimum(u, p["end"]),
    }[family]()
    sign = 1.0 if shape == "increasing" else -1.0
    np.testing.assert_allclose(curve(t), sign * g, rtol=1e-15, atol=1e-15)
    assert _has_class(curve(t), shape)
    assert curve(np.array([0.0]))[0] == curve(np.array([2.0]))[0]
    assert curve(np.array([8.0]))[0] == curve(np.array([6.0]))[0]
    with pytest.raises(ValueError, match="pass span"):
        anchor_curve(spec, shape)
    with pytest.raises(ValueError, match="needs a monotone class"):
        anchor_curve(spec, "valley", (2.0, 6.0))


def test_the_anchor_family_fits_the_v04_anchor():
    spec = AnchorSpec(active=True, family="anchor", parameters={})
    assert anchor_curve(spec, "increasing", (0.0, 1.0)) is None
    for name in SMOOTH_FEATURES:
        knots = draw_knots(name, np.linspace(0.1, 0.9, N_KNOTS))
        for target in ("frequency", "severity"):
            narrow = fit_anchor(name, knots, target=target)
            explicit = fit_anchor(name, knots, target=target, anchor=None)
            wrapped = fit_anchor(
                name,
                knots,
                target=target,
                anchor=lambda t, n=name, g=target: anchor(n, t, target=g),
            )
            for other in (explicit, wrapped):
                np.testing.assert_array_equal(other[0], narrow[0])
                assert other[1] == narrow[1]


def test_the_v04_valley_lies_inside_the_band():
    assert VALLEY_TAU_RANGE[0] <= 8.0 < VALLEY_TAU_RANGE[1]
    assert VALLEY_ONSET_RANGE[0] <= 30.0 < VALLEY_ONSET_RANGE[1]
    assert VALLEY_POWER_RANGE[0] <= 2.0 < VALLEY_POWER_RANGE[1]
    assert VALLEY_RISE_RANGE[0] <= 1.0 < VALLEY_RISE_RANGE[1]
    spec = AnchorSpec(
        active=True,
        family=VALLEY_FAMILY,
        parameters={"tau": 8.0, "onset": 30.0, "power": 2.0, "rise": 1.0},
    )
    curve = anchor_curve(spec, "valley")
    assert curve is not None
    ages = _grid("driver_age")
    np.testing.assert_allclose(curve(ages), anchor("driver_age", ages), rtol=1e-14, atol=0.0)


@pytest.mark.parametrize("corner", range(16))
def test_the_valley_has_one_minimum_at_every_corner_of_the_band(corner):
    bits = [(corner >> k) & 1 for k in range(4)]
    v = [0.0, 0.0, *(1.0 - 2.0**-53 if bit else 0.0 for bit in bits), 0.0]
    spec = draw_anchor("valley", np.array(v))
    curve = anchor_curve(spec, "valley")
    assert curve is not None
    values = curve(np.linspace(18.0, 90.0, 7_201))
    assert _has_class(values, "valley")
    assert int(np.argmin(values)) not in (0, len(values) - 1)  # down, then up


@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        ({"family": "spline"}, ValueError, "unknown shape family"),
        ({"active": 1}, TypeError, "active must be a bool"),
        ({"parameters": {"power": 2.0, "end": 0.5}}, ValueError, "has the parameters"),
        ({"parameters": {}}, ValueError, "has the parameters"),
        ({"parameters": {"power": math.nan}}, ValueError, "must be finite"),
        ({"parameters": {"power": "2"}}, TypeError, "must be a real number"),
        ({"parameters": {"power": True}}, TypeError, "must be a real number"),
        ({"parameters": [("power", 2.0)]}, TypeError, "parameters must be a mapping"),
    ],
)
def test_anchor_spec_validation(change, error, match):
    data = {"active": True, "family": "convex", "parameters": {"power": 2.0}} | change
    with pytest.raises(error, match=match):
        AnchorSpec(**data)


def test_the_valley_is_always_active():
    parameters = {"tau": 8.0, "onset": 30.0, "power": 2.0, "rise": 1.0}
    with pytest.raises(ValueError, match="always active"):
        AnchorSpec(active=False, family=VALLEY_FAMILY, parameters=parameters)
    spec = AnchorSpec(active=np.bool_(True), family=VALLEY_FAMILY, parameters=parameters)
    assert spec.active is True
    assert AnchorSpec.from_dict(json.loads(json.dumps(spec.to_dict()))).to_dict() == spec.to_dict()


# --- every family on built components --------------------------------------------------------


@pytest.mark.parametrize("target", ["frequency", "severity"])
@pytest.mark.parametrize("family", FAMILIES)
def test_every_family_has_the_class_of_its_feature(monkeypatch, reference, family, target):
    _forced(monkeypatch, family)
    monkeypatch.setattr(nonlin_module, "NU_MIN", -1.0)  # accept candidate 0
    classes = TARGET_SHAPES[target]
    view = reference.view
    for seed in range(4):
        component = build_nonlin(seed, reference, 0.5, target=target, world_structure="wide")
        assert component.wide is not None
        assert component.wide.candidate == 0
        z = component(view)
        assert abs(float(np.mean(z))) < TOLERANCE
        assert abs(moments(z)[1] - 1.0) < TOLERANCE
        for shape in component.smooth:
            spec = component.wide.anchors[shape.feature]
            expected = VALLEY_FAMILY if shape.feature == "driver_age" else family
            assert spec.family == expected
            assert spec.active
            low, high = SMOOTH_WEIGHT_RANGE[shape.feature]
            assert low <= shape.weight <= high
            grid = _grid(shape.feature)
            for spline in (shape.spline, shape.saturated):
                assert _has_class(spline(grid), classes[shape.feature]), (shape.feature, seed)
            # The standardised saturated shape has mean 0 and sd 1 on R.
            standard = (shape.saturated(view.t(shape.feature)) - shape.centre) / shape.scale
            assert abs(float(np.mean(standard))) < TOLERANCE
            assert abs(moments(standard)[1] - 1.0) < TOLERANCE


def test_the_anchor_family_gives_the_narrow_monotone_shapes(monkeypatch, reference):
    _forced(monkeypatch, "anchor")
    monkeypatch.setattr(nonlin_module, "NU_MIN", -1.0)
    for seed in range(3):
        wide = build_nonlin(seed, reference, 0.0, world_structure="wide")
        narrow = build_nonlin(seed, reference, 0.0)
        for ours, theirs in zip(wide.smooth, narrow.smooth, strict=True):
            if ours.feature != "driver_age":
                assert ours.to_dict() == theirs.to_dict()


@pytest.mark.parametrize("target", ["frequency", "severity"])
def test_inactive_shapes_are_built_in_full_with_weight_zero(monkeypatch, reference, target):
    _forced(monkeypatch, active=False)
    monkeypatch.setattr(nonlin_module, "NU_MIN", -1.0)
    component = build_nonlin(3, reference, 0.0, target=target, world_structure="wide")
    assert component.wide is not None
    for shape in component.smooth:
        active = shape.feature == "driver_age"
        assert component.wide.anchors[shape.feature].active is active
        if active:
            assert shape.weight > 0.0
        else:
            assert shape.weight == 0.0
            assert not shape(reference.view).any()
            assert _has_class(
                shape.saturated(_grid(shape.feature)), TARGET_SHAPES[target][shape.feature]
            )
            assert shape.scale > 0.0
    z = component(reference.view)
    assert abs(moments(z)[1] - 1.0) < TOLERANCE


def test_activity_and_weights_of_built_worlds(wide):
    inactive = 0
    for component in wide.values():
        assert component.wide is not None
        assert component.wide.anchors["driver_age"].active
        assert component.wide.anchors["driver_age"].family == VALLEY_FAMILY
        assert set(CORE_FEATURES) == {"driver_age", "bonus_malus"}
        for shape in component.smooth:
            spec = component.wide.anchors[shape.feature]
            assert spec.active == (shape.weight > 0.0)
            if not spec.active:
                inactive += 1
                assert shape.weight == 0.0
    assert inactive > 0


def test_component_is_standardised_and_round_trips(wide, reference):
    for component in wide.values():
        z = component(reference.view)
        assert abs(float(np.mean(z))) < TOLERANCE
        assert abs(moments(z)[1] - 1.0) < TOLERANCE
        data = json.loads(json.dumps(component.to_dict()))
        assert list(data) == ["step_share", "smooth", "steps", "mean", "sd", "wide"]
        assert list(data["wide"]) == ["candidate", "nonlinear_share", "anchors"]
        assert list(data["wide"]["anchors"]) == list(SMOOTH_FEATURES)
        valley = data["wide"]["anchors"]["driver_age"]
        assert valley["family"] == "valley"
        assert list(valley["parameters"]) == ["tau", "onset", "power", "rise"]
        again = NonlinComponent.from_dict(data)
        assert again.to_dict() == component.to_dict()
        np.testing.assert_array_equal(again(reference.view), z)
    narrow = build_nonlin(0, reference, 0.5)
    assert narrow.wide is None
    assert "wide" not in narrow.to_dict()
    assert narrow.to_dict() == build_nonlin(0, reference, 0.5, world_structure="narrow").to_dict()


# --- candidates and the floor -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("floor", "seeds", "late"),
    [(NU_MIN, range(90, 100), LATE_AT_NU_MIN), (HIGH_FLOOR, range(40), LATE)],
)
def test_the_accepted_candidate_is_the_first_that_qualifies(
    reference, shares, monkeypatch, floor, seeds, late
):
    assert (N_CANDIDATES, NU_MIN) == (50, 0.15)
    monkeypatch.setattr(nonlin_module, "NU_MIN", floor)
    seen = {}
    for seed in seeds:
        shares.clear()
        component = build_nonlin(seed, reference, 0.0, world_structure="wide")
        assert component.wide is not None
        candidate = component.wide.candidate
        seen[seed] = candidate
        assert len(shares) == candidate + 1
        assert all(share < floor for share in shares[:-1])
        assert shares[-1] >= floor
        assert component.wide.nonlinear_share == shares[-1]
    assert {seed: c for seed, c in seen.items() if c > 0} == late


@pytest.mark.parametrize("seed", [0, *LATE])
@pytest.mark.usefixtures("high_floor")
def test_nu_of_the_accepted_candidate_is_that_of_g_smooth(reference, seed):
    component = build_nonlin(seed, reference, 0.5, world_structure="wide")
    assert component.wide is not None
    share = component.wide.nonlinear_share
    assert share is not None
    assert share >= HIGH_FLOOR
    recomputed = 1.0 - linear_share(reference, component.smooth_part(reference.view))
    assert recomputed == pytest.approx(share, abs=1e-12)


@pytest.mark.parametrize("seed", [5, 11, 24])
@pytest.mark.usefixtures("high_floor")
def test_candidate_streams_and_their_order(streams, reference, seed):
    component = build_nonlin(seed, reference, 0.5, world_structure="wide")
    assert component.wide is not None
    candidate = component.wide.candidate
    assert candidate == LATE[seed]
    expected = [f"nonlin/{name}" for name in SMOOTH_FEATURES]
    for c in range(candidate + 1):
        suffix = "" if c == 0 else f"/c{c:02d}"
        expected += [f"nonlin/{name}/wide{suffix}" for name in SMOOTH_FEATURES]
    expected += [f"nonlin/steps_{name}" for name in STEP_FEATURES]
    assert streams.created == expected
    for name in SMOOTH_FEATURES:
        # The v0.4 draws, read once per world whatever the number of candidates.
        assert streams.of(f"nonlin/{name}") == [
            ("random", N_KNOTS),
            ("standard_normal", 10),
            ("uniform", 1),
        ]
        assert streams.of(f"nonlin/{name}/wide") == [("random", N_SHAPE_UNIFORMS)]
        for c in range(1, candidate + 1):
            assert streams.of(f"nonlin/{name}/wide/c{c:02d}") == [("random", N_SHAPE_UNIFORMS)]


@pytest.mark.usefixtures("high_floor")
def test_candidates_are_independent_draws(reference, monkeypatch):
    # DW F3: candidate c reads only its own stream, so the anchors of candidate c do not
    # depend on how many candidates the world tries, and the v0.4 draws serve all of them.
    seed = 11
    component = build_nonlin(seed, reference, 0.0, world_structure="wide")
    assert component.wide is not None
    accepted = component.wide.candidate
    suffix = f"c{accepted:02d}"
    for name in SMOOTH_FEATURES:
        uniforms = world_stream(seed, "nonlin", name, "wide", suffix).random(N_SHAPE_UNIFORMS)
        expected = draw_anchor(TARGET_SHAPES["frequency"][name], uniforms)
        assert component.wide.anchors[name].to_dict() == expected.to_dict()
        knots = draw_knots(name, world_stream(seed, "nonlin", name).random(N_KNOTS))
        shape = component.smooth[SMOOTH_FEATURES.index(name)]
        np.testing.assert_array_equal(shape.spline.knots, knots)
    first = world_stream(seed, "nonlin", "density", "wide").random(N_SHAPE_UNIFORMS)
    second = world_stream(seed, "nonlin", "density", "wide", "c01").random(N_SHAPE_UNIFORMS)
    assert not np.array_equal(first, second)
    # A lower floor stops at an earlier candidate with the same anchors as the candidate's
    # own stream gives; the later candidates are never read.
    monkeypatch.setattr(nonlin_module, "NU_MIN", -1.0)
    early = build_nonlin(seed, reference, 0.0, world_structure="wide")
    assert early.wide is not None
    assert early.wide.candidate == 0
    for name in SMOOTH_FEATURES:
        uniforms = world_stream(seed, "nonlin", name, "wide").random(N_SHAPE_UNIFORMS)
        expected = draw_anchor(TARGET_SHAPES["frequency"][name], uniforms)
        assert early.wide.anchors[name].to_dict() == expected.to_dict()


@pytest.mark.parametrize("seed", [0, 11])
@pytest.mark.usefixtures("high_floor")
def test_the_floor_reads_g_smooth_only(reference, seed):
    # The accepted candidate and the smooth shapes do not depend on step_share.
    components = [
        build_nonlin(seed, reference, share, world_structure="wide") for share in (0.0, 0.3, 1.0)
    ]
    first = components[0]
    assert first.wide is not None
    for other in components[1:]:
        assert other.wide is not None
        assert other.wide.to_dict() == first.wide.to_dict()
        assert [s.to_dict() for s in other.smooth] == [s.to_dict() for s in first.smooth]
        np.testing.assert_array_equal(
            other.smooth_part(reference.view), first.smooth_part(reference.view)
        )


def test_world_error_when_no_candidate_qualifies(reference, monkeypatch, shares):
    monkeypatch.setattr(nonlin_module, "NU_MIN", 1)
    with pytest.raises(WorldError) as info:
        build_nonlin(0, reference, 0.0, world_structure="wide")
    assert len(shares) == N_CANDIDATES
    largest = max(shares)
    best = shares.index(largest)
    assert str(info.value) == (
        f"none of the {N_CANDIDATES} structure candidates of the wide nonlin component "
        f"reaches the non-linear share NU_MIN = 1 on the reference sample "
        f"(largest {largest:.6f} at candidate {best})"
    )


def test_world_error_names_the_patched_number_of_candidates(reference, monkeypatch, shares):
    monkeypatch.setattr(nonlin_module, "N_CANDIDATES", 3)
    monkeypatch.setattr(nonlin_module, "NU_MIN", 0.999)
    with pytest.raises(WorldError, match=r"^none of the 3 structure candidates .* NU_MIN = 0\.999"):
        build_nonlin(11, reference, 0.0, world_structure="wide")
    assert len(shares) == 3


# --- severity and drift ------------------------------------------------------------------------


def test_severity_reads_candidate_0_only(streams, reference, monkeypatch, shares):
    monkeypatch.setattr(nonlin_module, "NU_MIN", 1.0)  # no floor: no WorldError
    component = build_nonlin(11, reference, 0.5, target="severity", world_structure="wide")
    assert component.wide is not None
    assert (component.wide.candidate, component.wide.nonlinear_share) == (0, None)
    assert shares == []
    expected = [f"sev_nonlin/{name}" for name in SMOOTH_FEATURES]
    expected += [f"sev_nonlin/{name}/wide" for name in SMOOTH_FEATURES]
    expected += [f"sev_nonlin/steps_{name}" for name in STEP_FEATURES]
    assert streams.created == expected
    for name in SMOOTH_FEATURES:
        uniforms = world_stream(11, "sev_nonlin", name, "wide").random(N_SHAPE_UNIFORMS)
        spec = draw_anchor(TARGET_SHAPES["severity"][name], uniforms)
        assert component.wide.anchors[name].to_dict() == spec.to_dict()
    # The severity's own classes (density decreasing) on every shape.
    for shape in component.smooth:
        grid = _grid(shape.feature)
        assert _has_class(shape.spline(grid), TARGET_SHAPES["severity"][shape.feature])


@pytest.mark.parametrize("seed", [3, 24])
def test_drift_copies_the_base_structure(streams, reference, seed):
    base = build_nonlin(seed, reference, 0.5, world_structure="wide")
    assert base.wide is not None
    streams.created.clear()
    streams.draws.clear()
    drift = build_nonlin(seed, reference, 0.5, target="drift", world_structure="wide", base=base)
    assert drift.wide is not None
    assert drift.wide.candidate == base.wide.candidate
    assert drift.wide.nonlinear_share is None
    assert drift.wide.to_dict()["anchors"] == base.wide.to_dict()["anchors"]
    # Only what v0.4 draws, from the drift roots: no candidate stream, no floor.
    expected = [f"drift_nonlin/{name}" for name in SMOOTH_FEATURES]
    expected += [f"drift_nonlin/steps_{name}" for name in STEP_FEATURES]
    assert streams.created == expected
    for ours, theirs in zip(drift.smooth, base.smooth, strict=True):
        assert (ours.weight > 0.0) == (theirs.weight > 0.0)
        assert not np.array_equal(ours.spline.coef, theirs.spline.coef)
        assert _has_class(ours.spline(_grid(ours.feature)), TARGET_SHAPES["drift"][ours.feature])
    again = NonlinComponent.from_dict(json.loads(json.dumps(drift.to_dict())))
    np.testing.assert_array_equal(again(reference.view), drift(reference.view))


def test_base_is_required_exactly_for_the_drift_world_of_a_wide_world(wide, reference):
    base = wide[0]
    with pytest.raises(ValueError, match="shares the base structure: pass base"):
        build_nonlin(0, reference, 0.5, target="drift", world_structure="wide")
    for target, structure in (("frequency", "wide"), ("severity", "wide"), ("drift", "narrow")):
        with pytest.raises(ValueError, match="base is only for the drift world of a wide world"):
            build_nonlin(0, reference, 0.5, target=target, world_structure=structure, base=base)
    narrow = build_nonlin(0, reference, 0.5)
    with pytest.raises(TypeError, match="base must be the wide nonlin component"):
        build_nonlin(0, reference, 0.5, target="drift", world_structure="wide", base=narrow)
    with pytest.raises(ValueError, match=r"got 'wid' \(did you mean 'wide'\?\)"):
        build_nonlin(0, reference, 0.5, world_structure="wid")


# --- validators ----------------------------------------------------------------------------------


def _changed(component: NonlinComponent, edit: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    data = json.loads(json.dumps(component.to_dict()))
    edit(data)
    return data


@pytest.mark.parametrize(
    ("edit", "error", "match"),
    [
        (lambda d: d["wide"].update(candidate=N_CANDIDATES), ValueError, "candidate must be in"),
        (lambda d: d["wide"].update(candidate=-1), ValueError, "candidate must be in"),
        (lambda d: d["wide"].update(candidate=True), TypeError, "candidate must be an int"),
        (lambda d: d["wide"].update(nonlinear_share="0.3"), TypeError, "nonlinear_share must"),
        (lambda d: d["wide"].update(nonlinear_share=math.inf), ValueError, "must be finite"),
        (lambda d: d["wide"].update(nonlinear_share=None), ValueError, "exactly for a wide freq"),
        (
            lambda d: d["wide"]["anchors"]["density"].update(family="wiggle"),
            ValueError,
            "unknown shape family",
        ),
        (
            lambda d: d["wide"]["anchors"]["density"].update(
                family="valley", parameters={"tau": 8.0, "onset": 30.0, "power": 2.0, "rise": 1.0}
            ),
            ValueError,
            "the family of 'density' must be one of",
        ),
        (
            lambda d: d["wide"]["anchors"]["density"].update(active=False),
            ValueError,
            "positive weight exactly when they are active",
        ),
        (lambda d: d["wide"]["anchors"].pop("density"), ValueError, "anchors must hold"),
    ],
)
def test_wide_nonlin_validation(wide, edit, error, match):
    component = next(
        c for c in wide.values() if c.wide is not None and c.wide.anchors["density"].active
    )
    with pytest.raises(error, match=match):
        NonlinComponent.from_dict(_changed(component, edit))


def test_severity_and_drift_carry_no_nonlinear_share(reference):
    severity = build_nonlin(2, reference, 0.0, target="severity", world_structure="wide")
    data = _changed(severity, lambda d: d["wide"].update(nonlinear_share=0.5))
    with pytest.raises(ValueError, match="exactly for a wide frequency component"):
        NonlinComponent.from_dict(data)
    with pytest.raises(TypeError, match="wide must be a WideNonlin or None"):
        NonlinComponent(**{**vars(severity), "wide": {"candidate": 0}})
    with pytest.raises(TypeError, match="must be an AnchorSpec"):
        WideNonlin(candidate=0, nonlinear_share=None, anchors=dict.fromkeys(SMOOTH_FEATURES))


# --- the margin of the candidate rule (D-174, step 1e) -----------------------------------------


@pytest.mark.slow
def test_margin_of_the_candidate_rule_on_dgp_seed_0_to_199(monkeypatch, shares):
    # Every candidate evaluated in the frequency worlds 0-199 at level 1 (the reference sample
    # of the level, N_REF policies) has a non-linear share away from NU_MIN by more than
    # 1e-6, so rounding cannot move the accepted candidate (spec §14.2.12, §14.2.13).
    knobs = resolve_knobs(1, {"world_structure": "wide"})
    counts = world_module._reference_counts(knobs)
    candidates = []
    for seed in range(200):
        reference = Reference(*reference_sample(seed, n_ref=N_REF, **counts))
        try:
            component = build_nonlin(seed, reference, knobs.step_share, world_structure="wide")
        except WorldError:
            candidates.append(None)
        else:
            assert component.wide is not None
            candidates.append(component.wide.candidate)
    margin = min(abs(share - NU_MIN) for share in shares)
    assert margin > 1e-6, margin
    assert len(shares) == sum(N_CANDIDATES if c is None else c + 1 for c in candidates)
