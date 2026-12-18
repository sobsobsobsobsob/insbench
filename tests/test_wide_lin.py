"""The wide ``lin`` component (spec §14.2.4, §14.2.7; DW F5).

Tuning worlds only (dgp_seed 0-99, D-023, D-157).
"""

import json
import math
from typing import Any

import numpy as np
import pytest

from insbench.components import Reference
from insbench.components import lin as lin_module
from insbench.components.lin import (
    LEVEL_SCALE_RANGE,
    LEVEL_SD,
    LINEAR_SIGNS,
    WIDE_COEFFICIENT_RANGE,
    LinComponent,
    WideLin,
    build_lin,
)
from insbench.components.shapes import CORE_FEATURES, WIDE_ACTIVITY, log_uniform_at
from insbench.portfolio import CATEGORICAL_FEATURES, CATEGORIES, NUMERIC_FEATURES
from insbench.rng import world_stream
from insbench.world import reference_sample

TRUTH_FEATURES = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
SEEDS = range(20)


@pytest.fixture(scope="module")
def reference() -> Reference:
    return Reference(*reference_sample(11, n_ref=4_000))


@pytest.fixture(scope="module")
def wide(reference: Reference) -> dict[int, LinComponent]:
    return {seed: build_lin(seed, reference, world_structure="wide") for seed in SEEDS}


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

    monkeypatch.setattr(lin_module, "world_stream", spy)
    return calls


# --- streams -------------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["frequency", "severity"])
def test_wide_draws_the_v04_streams_then_nine_wide_streams(stream_calls, reference, target):
    root = "lin" if target == "frequency" else "sev_lin"
    build_lin(3, reference, target=target, world_structure="wide")
    expected = [(f"{root}/{name}", "uniform", 1) for name in NUMERIC_FEATURES]
    expected += [
        (f"{root}/{name}", "standard_normal", len(CATEGORIES[name]))
        for name in CATEGORICAL_FEATURES
    ]
    expected += [(f"{root}/{name}/wide", "random", 2) for name in TRUTH_FEATURES]
    assert stream_calls == expected


def test_narrow_draws_no_wide_stream(stream_calls, reference):
    build_lin(3, reference)
    assert not any(name.endswith("/wide") for name, _, _ in stream_calls)
    assert len(stream_calls) == len(TRUTH_FEATURES)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_uniform_0_1_equals_the_v04_double(seed):
    # Spec §14.2.2: the wide magnitude reads the one double that v0.4 maps by uniform(0.3, 1.0).
    for name in NUMERIC_FEATURES:
        double = world_stream(seed, "lin", name).random()
        assert world_stream(seed, "lin", name).uniform(0.0, 1.0) == double
        narrow = world_stream(seed, "lin", name).uniform(0.3, 1.0)
        # numpy's C mapping may round its last bit differently (a fused multiply-add on
        # arm64), so the same double maps to within one unit in the last place.
        assert abs(narrow - (0.3 + (1.0 - 0.3) * double)) <= math.ulp(narrow)


# --- values --------------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["frequency", "severity"])
def test_values_follow_the_spec_formulas(reference, target):
    root = "lin" if target == "frequency" else "sev_lin"
    signs = LINEAR_SIGNS[target]
    for seed in range(5):
        component = build_lin(seed, reference, target=target, world_structure="wide")
        assert component.wide is not None
        for index, name in enumerate(NUMERIC_FEATURES):
            y = world_stream(seed, root, name, "wide").random(2)
            active = name in CORE_FEATURES or bool(y[0] < WIDE_ACTIVITY)
            assert component.wide.active[name] is active
            x = world_stream(seed, root, name).random()
            expected = signs[name] * log_uniform_at(*WIDE_COEFFICIENT_RANGE, x) if active else 0.0
            assert component.coefficients[index] == expected
        for name in CATEGORICAL_FEATURES:
            y = world_stream(seed, root, name, "wide").random(2)
            active = bool(y[0] < WIDE_ACTIVITY)
            assert component.wide.active[name] is active
            scale = log_uniform_at(*LEVEL_SCALE_RANGE, float(y[1]))
            assert component.wide.level_scale[name] == scale
            normals = world_stream(seed, root, name).standard_normal(len(CATEGORIES[name]))
            expected = LEVEL_SD[name] * scale * normals if active else np.zeros(normals.size)
            assert np.array_equal(component.level_effects[name], expected)


def test_core_features_are_always_active(wide):
    for component in wide.values():
        assert component.wide is not None
        assert all(component.wide.active[name] for name in CORE_FEATURES)
    # Some feature outside the core is inactive in some world, and some is active.
    flags = [c.wide.active[n] for c in wide.values() for n in TRUTH_FEATURES if c.wide]
    assert not all(flags)


def test_inactive_effects_are_exactly_positive_zero(wide):
    inactive = 0
    for component in wide.values():
        assert component.wide is not None
        for index, name in enumerate(NUMERIC_FEATURES):
            value = float(component.coefficients[index])
            if component.wide.active[name]:
                assert value != 0.0
            else:
                inactive += 1
                assert value == 0.0
                assert math.copysign(1.0, value) == 1.0
        for name in CATEGORICAL_FEATURES:
            values = component.level_effects[name]
            if component.wide.active[name]:
                assert np.any(values != 0.0)
            else:
                assert np.all(values == 0.0)
                assert not np.signbit(values).any()
    assert inactive > 0


def test_magnitudes_and_scales_lie_in_their_ranges(wide):
    low, high = WIDE_COEFFICIENT_RANGE
    for component in wide.values():
        assert component.wide is not None
        for index, name in enumerate(NUMERIC_FEATURES):
            if component.wide.active[name]:
                assert low <= abs(component.coefficients[index]) < high
                assert np.sign(component.coefficients[index]) == LINEAR_SIGNS["frequency"][name]
        for name in CATEGORICAL_FEATURES:
            assert LEVEL_SCALE_RANGE[0] <= component.wide.level_scale[name] < LEVEL_SCALE_RANGE[1]


def test_z_lin_is_standardised_on_r(wide, reference):
    for component in wide.values():
        z = component(reference.view)
        assert abs(z.mean()) < 1e-12
        assert abs(z.std() - 1.0) < 1e-12


def test_narrow_is_unchanged_by_the_new_keywords(reference):
    for seed in range(3):
        default = build_lin(seed, reference)
        explicit = build_lin(seed, reference, world_structure="narrow")
        assert default.to_dict() == explicit.to_dict()
        assert default.wide is None
        assert "wide" not in default.to_dict()


# --- card ----------------------------------------------------------------------------------


def test_card_round_trip(wide, reference):
    for component in wide.values():
        data = json.loads(json.dumps(component.to_dict()))
        assert set(data["wide"]) == {"active", "level_scale"}
        assert list(data["wide"]["active"]) == list(TRUTH_FEATURES)
        assert list(data["wide"]["level_scale"]) == list(CATEGORICAL_FEATURES)
        rebuilt = LinComponent.from_dict(data)
        assert rebuilt.to_dict() == component.to_dict()
        assert np.array_equal(rebuilt(reference.view), component(reference.view))


# --- validation ----------------------------------------------------------------------------


def _first_inactive(component: LinComponent, names: tuple[str, ...]) -> str | None:
    assert component.wide is not None
    return next((name for name in names if not component.wide.active[name]), None)


def test_validator_refuses_a_non_zero_inactive_coefficient(wide):
    component = next(c for c in wide.values() if _first_inactive(c, NUMERIC_FEATURES))
    name = _first_inactive(component, NUMERIC_FEATURES)
    assert name is not None
    index = NUMERIC_FEATURES.index(name)
    data = component.to_dict()
    for value in (0.5, -0.5, -0.0):
        data["numeric"][name]["coefficient"] = value
        with pytest.raises(ValueError, match=r"inactive features .* must have the effect \+0\.0"):
            LinComponent.from_dict(data)
    assert component.coefficients[index] == 0.0


def test_validator_refuses_a_non_zero_inactive_level_effect(wide):
    component = next(c for c in wide.values() if _first_inactive(c, CATEGORICAL_FEATURES))
    name = _first_inactive(component, CATEGORICAL_FEATURES)
    assert name is not None
    data = component.to_dict()
    level = CATEGORIES[name][1]
    data["levels"][name][level] = 0.25
    with pytest.raises(ValueError, match=r"inactive features .* must have the effect \+0\.0"):
        LinComponent.from_dict(data)


def test_validator_refuses_an_inactive_core_feature_and_a_zero_active_one(wide):
    component = wide[0]
    data = component.to_dict()
    data["wide"]["active"]["bonus_malus"] = False
    with pytest.raises(ValueError, match=r"core features \['bonus_malus'\] must be active"):
        LinComponent.from_dict(data)
    data = component.to_dict()
    data["numeric"]["driver_age"]["coefficient"] = 0.0  # active, so it needs its sign
    with pytest.raises(ValueError, match="lack the frequency signs"):
        LinComponent.from_dict(data)


def test_validator_refuses_a_wrong_sign_of_an_active_coefficient(wide):
    data = wide[0].to_dict()
    data["numeric"]["bonus_malus"]["coefficient"] *= -1.0
    with pytest.raises(ValueError, match="lack the frequency signs"):
        LinComponent.from_dict(data)


@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        (lambda w: w["active"].pop("fuel"), ValueError, "active needs exactly the features"),
        (lambda w: w["active"].update(fuel=1), TypeError, "must be a bool"),
        (lambda w: w["level_scale"].pop("region"), ValueError, "level_scale needs exactly"),
        (lambda w: w["level_scale"].update(region=0.0), ValueError, "positive and finite"),
        (lambda w: w["level_scale"].update(region=math.inf), ValueError, "positive and finite"),
        (lambda w: w["level_scale"].update(region="1"), TypeError, "must be a real number"),
    ],
)
def test_wide_lin_validation(wide, change, error, match):
    structure = wide[0].wide
    assert structure is not None
    data = structure.to_dict()
    change(data)
    with pytest.raises(error, match=match):
        WideLin.from_dict(data)


def test_wide_must_be_a_widelin(wide):
    with pytest.raises(TypeError, match="wide must be a WideLin or None"):
        LinComponent(**{**vars(wide[0]), "wide": {"active": {}}})


# --- the builder's keywords ----------------------------------------------------------------


def test_world_structure_is_validated(reference):
    with pytest.raises(ValueError, match=r"got 'Wide' \(did you mean 'wide'\?\)"):
        build_lin(0, reference, world_structure="Wide")
    with pytest.raises(TypeError, match="world_structure must be a str"):
        build_lin(0, reference, world_structure=1)  # type: ignore[arg-type]


def test_drift_copies_the_base_structure(stream_calls, wide, reference):
    base = wide[4]
    stream_calls.clear()
    drift = build_lin(4, reference, target="drift", world_structure="wide", base=base)
    assert drift.wide is not None
    assert base.wide is not None
    assert drift.wide.to_dict() == base.wide.to_dict()
    # Only the v0.4 draws, from drift_lin; no wide stream (spec §14.2.7).
    assert [name for name, _, _ in stream_calls] == [f"drift_lin/{n}" for n in TRUTH_FEATURES]
    assert not np.array_equal(drift.coefficients, base.coefficients)
    for index, name in enumerate(NUMERIC_FEATURES):
        assert (drift.coefficients[index] == 0.0) == (not base.wide.active[name])


def test_base_is_required_exactly_for_the_drift_world_of_a_wide_world(wide, reference):
    base = wide[0]
    message = r"the drift world of a wide world shares the base structure: pass base \(spec"
    with pytest.raises(ValueError, match=message):
        build_lin(0, reference, target="drift", world_structure="wide")
    for target, structure in (("frequency", "wide"), ("severity", "wide"), ("drift", "narrow")):
        with pytest.raises(ValueError, match="base is only for the drift world of a wide world"):
            build_lin(0, reference, target=target, world_structure=structure, base=base)
    narrow = build_lin(0, reference)
    with pytest.raises(TypeError, match="base must be the wide lin component"):
        build_lin(0, reference, target="drift", world_structure="wide", base=narrow)
