import dataclasses
import json
import math
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from insbench import config
from insbench.config import (
    FUTURE_KNOBS,
    KNOB_NAMES,
    LEVELS,
    MAX_INTERACTIONS,
    MAX_NOISE_FEATURES,
    Knobs,
    LevelPreset,
    check_level,
    check_n_policies,
    list_levels,
    resolve_knobs,
)

# Spec §7 (presets) and "all levels" values, written out independently of the table
# in insbench.config.
SPEC_PRESETS = {
    0: {
        "signal_strength": 0.6,
        "weights": (1.0, 0.0, 0.0),
        "frailty_var": 0.1,
        "n_noise_features": 0,
        "n_interactions": 0,
        "step_share": 0.0,
    },
    1: {
        "signal_strength": 0.6,
        "weights": (0.1, 0.9, 0.0),
        "frailty_var": 0.3,
        "n_noise_features": 0,
        "n_interactions": 0,
        "step_share": 0.0,
    },
    2: {
        "signal_strength": 0.6,
        "weights": (0.3, 0.3, 0.4),
        "frailty_var": 0.3,
        "n_noise_features": 10,
        "n_interactions": 3,
        "step_share": 0.3,
    },
}
SPEC_ALL_LEVELS = {
    "target_freq": 0.10,
    "interaction_order": 2,
    "dependence_strength": 1.0,
    "full_year_share": 0.25,
}

# Spec §5.7: knob -> (low, high, low is excluded).
SPEC_INTERVALS = {
    "target_freq": (0.0, 2.0, True),
    "signal_strength": (0.0, 3.0, True),
    "step_share": (0.0, 1.0, False),
    "frailty_var": (0.0, 10.0, False),
    "dependence_strength": (0.0, 1.0, False),
    "full_year_share": (0.0, 1.0, False),
}
INTEGER_KNOBS = ("n_interactions", "interaction_order", "n_noise_features")

# What each level adds (spec §7), written out independently of insbench.config.
SPEC_STRUCTURE = {
    0: (
        "log-linear: linear effects of the transformed numeric features and one-hot effects; "
        "a Poisson GLM on the linear design is correctly specified"
    ),
    1: (
        "smooth non-linear main effects: monotone and U-shaped shapes of the numeric features "
        "that the linear design cannot follow; additive, no interactions"
    ),
    2: (
        "interactions: pairwise interactions that no additive model can represent, monotone "
        "step functions and ten noise features"
    ),
    3: "high-cardinality vehicle models and spatially correlated postcodes",
    4: "level 3 plus a heavy severity tail, drift and data defects",
}

# Overview knob table: knobs of later versions with their defaults.
SPEC_FUTURE = {
    "severity_family": ("0.2", "gamma"),
    "tail_prob": ("0.2", 0),
    "tail_alpha": ("0.2", 2.5),
    "freq_sev_dependence": ("0.2", 0),
    "n_vehicle_models": ("0.3", None),
    "n_postcodes": ("0.3", None),
    "spatial_range": ("0.3", None),
    "covariate_drift": ("0.3", 0),
    "concept_drift": ("0.3", 0),
    "inflation": ("0.3", 0),
    "missing_rate": ("0.4", 0),
    "missing_mechanism": ("0.4", "MCAR"),
    "error_rate": ("0.4", 0),
    "duplicate_rate": ("0.4", 0),
}


def base(**changes):
    """Level-2 knobs as a dict, with changes."""
    return {**resolve_knobs(2).to_dict(), **changes}


# --- presets ---------------------------------------------------------------------


def test_knob_names_are_the_v01_knobs_in_card_order():
    assert KNOB_NAMES == (
        "target_freq",
        "signal_strength",
        "weights",
        "n_interactions",
        "interaction_order",
        "step_share",
        "frailty_var",
        "n_noise_features",
        "dependence_strength",
        "full_year_share",
    )
    assert tuple(f.name for f in dataclasses.fields(Knobs)) == KNOB_NAMES


@pytest.mark.parametrize("level", [0, 1, 2])
def test_presets_match_the_spec(level):
    knobs = resolve_knobs(level)
    expected = {**SPEC_ALL_LEVELS, **SPEC_PRESETS[level]}
    assert set(expected) == set(KNOB_NAMES)
    for name, value in expected.items():
        assert getattr(knobs, name) == value, name
    assert knobs is LEVELS[level].knobs
    assert resolve_knobs(level, {}) == knobs
    assert resolve_knobs(level, None) == knobs


def test_level_table():
    assert list(LEVELS) == [0, 1, 2, 3, 4]
    assert [LEVELS[i].level for i in LEVELS] == [0, 1, 2, 3, 4]
    assert [LEVELS[i].since for i in LEVELS] == ["0.1", "0.1", "0.1", "0.3", "0.4"]
    assert [LEVELS[i].available for i in LEVELS] == [True, True, True, False, False]
    assert {i: LEVELS[i].structure for i in LEVELS} == SPEC_STRUCTURE
    # Levels name the structure they add, not a model expected to win.
    assert not hasattr(LEVELS[0], "expected_winner")
    names = [LEVELS[i].name for i in LEVELS]
    assert len(set(names)) == 5
    assert all(name.isidentifier() and name == name.lower() for name in names)
    assert all(LEVELS[i].description.endswith(".") for i in LEVELS)
    assert LEVELS[3].knobs is None
    assert LEVELS[4].knobs is None


def test_tables_are_read_only():
    with pytest.raises(TypeError):
        LEVELS[5] = LEVELS[0]  # type: ignore[index]
    with pytest.raises(TypeError):
        FUTURE_KNOBS["new"] = "0.9"  # type: ignore[index]
    with pytest.raises(TypeError):
        MAX_INTERACTIONS[4] = 1  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        LEVELS[0].name = "x"  # type: ignore[misc]


def test_future_knobs_match_the_overview():
    assert dict(FUTURE_KNOBS) == {name: version for name, (version, _) in SPEC_FUTURE.items()}
    assert set(FUTURE_KNOBS).isdisjoint(KNOB_NAMES)


def test_whitelist_sizes():
    assert dict(MAX_INTERACTIONS) == {2: 8, 3: 4}
    assert MAX_NOISE_FEATURES == 200


# --- level ---------------------------------------------------------------------------


@pytest.mark.parametrize("level", [0, 1, 2, np.int64(1), np.uint8(2)])
def test_valid_levels(level):
    assert check_level(level) == int(level)
    assert type(check_level(level)) is int
    assert resolve_knobs(level) == LEVELS[int(level)].knobs


@pytest.mark.parametrize("level", [True, False, np.True_, 1.0, np.float64(2.0), "1", None, [1]])
def test_level_of_wrong_type(level):
    with pytest.raises(TypeError, match="level must be an int from 0 to 4"):
        resolve_knobs(level)
    with pytest.raises(TypeError, match="level must be an int from 0 to 4"):
        check_level(level)


@pytest.mark.parametrize("level", [-1, 5, 100, np.int64(-3)])
def test_level_out_of_range(level):
    with pytest.raises(ValueError, match=f"level must be an int from 0 to 4, got {int(level)}"):
        resolve_knobs(level)


@pytest.mark.parametrize(("level", "version"), [(3, "0.3"), (4, "0.4"), (np.int64(3), "0.3")])
def test_future_levels_name_their_version(level, version):
    with pytest.raises(NotImplementedError, match=f"level {int(level)} .* insbench {version}"):
        resolve_knobs(level)
    with pytest.raises(NotImplementedError, match="available now: 0, 1, 2"):
        check_level(level)


def test_level_is_checked_before_overrides():
    with pytest.raises(NotImplementedError, match="level 3"):
        resolve_knobs(3, {"no_such_knob": 1})
    with pytest.raises(TypeError, match="level"):
        resolve_knobs("0", {"no_such_knob": 1})


# --- overrides: keys -----------------------------------------------------------------


def test_overrides_replace_preset_values_only():
    knobs = resolve_knobs(2, {"n_noise_features": 20, "frailty_var": 0.5})
    assert knobs.n_noise_features == 20
    assert knobs.frailty_var == 0.5
    changed = {"n_noise_features", "frailty_var"}
    for name in KNOB_NAMES:
        if name not in changed:
            assert getattr(knobs, name) == getattr(LEVELS[2].knobs, name)
    # The preset itself is untouched.
    assert LEVELS[2].knobs.n_noise_features == 10
    assert resolve_knobs(2).frailty_var == 0.3


def test_overrides_accept_any_mapping_and_ignore_key_order():
    forward = {"target_freq": 0.2, "step_share": 0.5}
    backward = dict(reversed(list(forward.items())))
    assert resolve_knobs(1, forward) == resolve_knobs(1, backward)
    assert resolve_knobs(1, MappingProxyType(forward)) == resolve_knobs(1, forward)


@pytest.mark.parametrize("overrides", [[("target_freq", 0.2)], "target_freq", 3, {"target_freq"}])
def test_overrides_must_be_a_mapping(overrides):
    with pytest.raises(TypeError, match="overrides must be a mapping"):
        resolve_knobs(0, overrides)


@pytest.mark.parametrize("key", [1, None, ("target_freq",), b"target_freq"])
def test_override_keys_must_be_strings(key):
    with pytest.raises(TypeError, match="overrides keys must be knob names"):
        resolve_knobs(0, {key: 0.2})


@pytest.mark.parametrize("name", KNOB_NAMES)
def test_typo_suggests_the_closest_knob(name):
    for typo in (name[:-1], name[1:], name + "s", name.replace("_", ""), name.upper()):
        if typo in KNOB_NAMES or typo in FUTURE_KNOBS:
            continue
        with pytest.raises(ValueError, match="unknown knob in overrides") as info:
            resolve_knobs(0, {typo: 1})
        message = str(info.value)
        assert repr(typo) in message
        if typo != name.upper():  # difflib is case-sensitive: no suggestion for upper case
            assert f"(did you mean {name!r}?)" in message, message
        assert message.endswith("Valid knobs: " + ", ".join(KNOB_NAMES))


def test_unknown_key_without_a_close_match():
    with pytest.raises(ValueError, match=r"unknown knob in overrides: 'zzzzzz'\. Valid") as info:
        resolve_knobs(0, {"zzzzzz": 1})
    assert "did you mean" not in str(info.value)


@pytest.mark.parametrize("key", ["n_policies", "seed", "dgp_seed", "level"])
def test_make_task_arguments_are_not_knobs(key):
    with pytest.raises(ValueError, match=f"'{key}' \\(an argument of make_task, not a knob\\)"):
        resolve_knobs(0, {key: 1})


def test_typo_of_a_future_knob_names_its_version():
    with pytest.raises(ValueError, match=r"'tail_prb' \(did you mean 'tail_prob'\?") as info:
        resolve_knobs(0, {"tail_prb": 0.1})
    assert "It arrives in insbench 0.2)" in str(info.value)


def test_all_unknown_keys_are_reported_at_once():
    with pytest.raises(ValueError, match="unknown knobs in overrides") as info:
        resolve_knobs(0, {"frailty_vr": 0.1, "target_freq": 0.2, "sgnal_strength": 1.0})
    message = str(info.value)
    assert "'frailty_vr' (did you mean 'frailty_var'?)" in message
    assert "'sgnal_strength' (did you mean 'signal_strength'?)" in message
    assert message.count("Valid knobs:") == 1


@pytest.mark.parametrize("name", sorted(SPEC_FUTURE))
def test_future_knob_is_rejected_even_at_its_default(name):
    version, default = SPEC_FUTURE[name]
    for value in (default, 1, 0.5, "x"):
        with pytest.raises(NotImplementedError, match=f"knob '{name}' arrives in insbench") as e:
            resolve_knobs(2, {name: value})
        assert f"insbench {version}" in str(e.value)
    # Also together with valid overrides.
    with pytest.raises(NotImplementedError, match=name):
        resolve_knobs(0, {"target_freq": 0.2, name: default})


def test_unknown_key_is_reported_before_future_knob_and_bad_values():
    with pytest.raises(ValueError, match="unknown knob in overrides: 'nope'"):
        resolve_knobs(0, {"tail_prob": 0.0, "nope": 1, "target_freq": -1})
    with pytest.raises(NotImplementedError, match="tail_prob"):
        resolve_knobs(0, {"tail_prob": 0.0, "target_freq": -1})


# --- values: real-valued knobs -------------------------------------------------------


@pytest.mark.parametrize("name", sorted(SPEC_INTERVALS))
def test_interval_boundaries(name):
    low, high, low_open = SPEC_INTERVALS[name]
    inside = [high, (low + high) / 2, math.nextafter(low, high), math.nextafter(high, low)]
    if not low_open:
        inside.append(low)
    for value in inside:
        assert getattr(resolve_knobs(1, {name: value}), name) == value
    outside = [math.nextafter(low, -math.inf), math.nextafter(high, math.inf), -1.0, high + 1]
    if low_open:
        outside.append(low)
    bracket = "(" if low_open else "["
    expected = f"{name} must be in {bracket}{low:g}, {high:g}], got "
    for value in outside:
        with pytest.raises(ValueError, match=f"{name} must be in") as info:
            resolve_knobs(1, {name: value})
        assert str(info.value) == expected + repr(value)


def test_interval_table_matches_the_spec():
    assert dict(config._INTERVALS) == SPEC_INTERVALS


@pytest.mark.parametrize("name", sorted(SPEC_INTERVALS))
@pytest.mark.parametrize(
    "value", [1, 0.5, np.float64(0.5), np.float32(0.5), np.int64(1), np.int8(1), np.uint16(1)]
)
def test_real_knobs_accept_python_and_numpy_numbers(name, value):
    result = getattr(resolve_knobs(1, {name: value}), name)
    assert type(result) is float
    assert result == float(value)


@pytest.mark.parametrize("name", sorted(SPEC_INTERVALS))
@pytest.mark.parametrize(
    "value", [True, False, np.True_, "0.5", None, [0.5], (0.5,), 0.5 + 0j, np.array(0.5), b"1"]
)
def test_real_knobs_reject_non_numbers(name, value):
    with pytest.raises(TypeError, match=f"{name} must be a real number, got"):
        resolve_knobs(1, {name: value})


@pytest.mark.parametrize("name", sorted(SPEC_INTERVALS))
@pytest.mark.parametrize(
    "value", [math.nan, math.inf, -math.inf, np.float64("nan"), np.float32("inf"), 10**400]
)
def test_real_knobs_reject_nan_and_infinity(name, value):
    with pytest.raises(ValueError, match=f"{name} must be a finite number, got"):
        resolve_knobs(1, {name: value})


def test_negative_zero_is_normalised():
    knobs = resolve_knobs(1, {"frailty_var": -0.0, "weights": (1.0, -0.0, 0.0)})
    assert math.copysign(1.0, knobs.frailty_var) == 1.0
    assert all(math.copysign(1.0, w) == 1.0 for w in knobs.weights)
    assert "-0.0" not in json.dumps(knobs.to_dict())


# --- values: integer knobs -----------------------------------------------------------


@pytest.mark.parametrize("name", INTEGER_KNOBS)
@pytest.mark.parametrize("value", [2, 2.0, np.int64(2), np.int8(2), np.uint32(2), np.float64(2.0)])
def test_integer_knobs_accept_integral_numbers(name, value):
    result = getattr(resolve_knobs(2, {name: value}), name)
    assert type(result) is int
    assert result == 2


@pytest.mark.parametrize("name", INTEGER_KNOBS)
@pytest.mark.parametrize("value", [True, False, np.False_, "2", None, [2], 2 + 0j, np.array(2)])
def test_integer_knobs_reject_non_numbers(name, value):
    with pytest.raises(TypeError, match=f"{name} must be an integer, got"):
        resolve_knobs(2, {name: value})


@pytest.mark.parametrize("name", INTEGER_KNOBS)
@pytest.mark.parametrize("value", [2.5, np.float64(2.000001), math.nan, math.inf, -math.inf])
def test_integer_knobs_reject_fractions_nan_and_infinity(name, value):
    with pytest.raises(ValueError, match=f"{name} must be an integer, got"):
        resolve_knobs(2, {name: value})


@pytest.mark.parametrize("value", [-1, 201, 10**30, -(10**30)])
def test_n_noise_features_range(value):
    with pytest.raises(ValueError, match="n_noise_features must be an integer from 0 to 200"):
        resolve_knobs(0, {"n_noise_features": value})


@pytest.mark.parametrize("value", [0, 1, 200])
def test_n_noise_features_valid(value):
    assert resolve_knobs(0, {"n_noise_features": value}).n_noise_features == value


@pytest.mark.parametrize("value", [0, 1, 4, -2, 23])
def test_interaction_order_must_be_2_or_3(value):
    with pytest.raises(ValueError, match=f"interaction_order must be 2 or 3, got {value}"):
        resolve_knobs(2, {"interaction_order": value})


@pytest.mark.parametrize(("order", "size"), [(2, 8), (3, 4)])
def test_n_interactions_is_limited_by_the_whitelist(order, size):
    for n in range(1, size + 1):
        knobs = resolve_knobs(2, {"interaction_order": order, "n_interactions": n})
        assert (knobs.interaction_order, knobs.n_interactions) == (order, n)
    for n in (size + 1, 100, -1):
        with pytest.raises(ValueError, match="n_interactions must be an integer from 0") as info:
            resolve_knobs(2, {"interaction_order": order, "n_interactions": n})
        assert str(info.value) == (
            f"n_interactions must be an integer from 0 to {size} when interaction_order = {order} "
            f"(the size of that whitelist), got {n}"
        )


def test_level_2_can_switch_to_triples_without_touching_n_interactions():
    knobs = resolve_knobs(2, {"interaction_order": 3})
    assert (knobs.interaction_order, knobs.n_interactions) == (3, 3)


# --- values: weights and cross-constraints -------------------------------------------


@pytest.mark.parametrize(
    "weights",
    [
        (0.2, 0.3, 0.5),
        [0.2, 0.3, 0.5],
        np.array([0.2, 0.3, 0.5]),
        (np.float64(0.2), np.float32(0.25), 0.55),
        (1, 0, 0),
        (0, np.int64(1), 0),
        np.array([0, 0, 1]),
    ],
)
def test_weights_accept_any_sequence_of_three_numbers(weights):
    knobs = resolve_knobs(2, {"weights": weights})
    assert type(knobs.weights) is tuple
    assert all(type(w) is float for w in knobs.weights)
    assert knobs.weights == tuple(float(w) for w in weights)
    assert (knobs.w_lin, knobs.w_nonlin, knobs.w_inter) == knobs.weights


def test_weights_are_stored_as_given_not_rescaled():
    weights = (0.3, 0.3, 0.4 + 5e-10)
    assert resolve_knobs(2, {"weights": weights}).weights == weights


@pytest.mark.parametrize(
    "weights",
    [
        0.5,
        "abc",
        None,
        {"lin": 1.0, "nonlin": 0.0, "inter": 0.0},
        {0.3, 0.4},
        iter([1.0, 0.0, 0.0]),
    ],
)
def test_weights_must_be_a_sequence(weights):
    with pytest.raises(TypeError, match="weights must be a sequence of three numbers"):
        resolve_knobs(2, {"weights": weights})


def test_weights_array_must_be_one_dimensional():
    with pytest.raises(TypeError, match=r"got an array of shape \(1, 3\)"):
        resolve_knobs(2, {"weights": np.array([[0.3, 0.3, 0.4]])})


@pytest.mark.parametrize("weights", [(), (1.0,), (0.5, 0.5), (0.25, 0.25, 0.25, 0.25), np.ones(4)])
def test_weights_must_have_three_entries(weights):
    with pytest.raises(ValueError, match="weights must have exactly three entries"):
        resolve_knobs(2, {"weights": weights})


@pytest.mark.parametrize(
    ("weights", "error", "message"),
    [
        ((0.5, True, 0.5), TypeError, r"weights\[1\] \(nonlin\) must be a real number"),
        ((0.5, 0.5, "0"), TypeError, r"weights\[2\] \(inter\) must be a real number"),
        ((None, 0.5, 0.5), TypeError, r"weights\[0\] \(lin\) must be a real number"),
        ((0.5, math.nan, 0.5), ValueError, r"weights\[1\] \(nonlin\) must be a finite number"),
        ((math.inf, 0.0, 0.0), ValueError, r"weights\[0\] \(lin\) must be a finite number"),
        ((1.2, -0.2, 0.0), ValueError, r"weights\[1\] \(nonlin\) must be >= 0, got -0.2"),
        ((0.5, 0.6, -0.1), ValueError, r"weights\[2\] \(inter\) must be >= 0, got -0.1"),
    ],
)
def test_bad_weight_entries(weights, error, message):
    with pytest.raises(error, match=message):
        resolve_knobs(2, {"weights": weights})


@pytest.mark.parametrize(
    "weights",
    [(0.3, 0.3, 0.3), (0.5, 0.5, 0.5), (0.0, 0.0, 0.0), (0.3, 0.3, 0.4 + 2e-9), (1, 1, 1)],
)
def test_weights_must_sum_to_one(weights):
    with pytest.raises(ValueError, match=r"weights must sum to 1 \(within 1e-09\), got"):
        resolve_knobs(2, {"weights": weights})


@pytest.mark.parametrize("delta", [0.0, 5e-10, -5e-10, 9e-10, -9e-10])
def test_weights_sum_tolerance(delta):
    weights = (0.3, 0.3, 0.4 + delta)
    assert resolve_knobs(2, {"weights": weights}).weights == weights


@pytest.mark.parametrize("level", [0, 1])
def test_positive_inter_weight_needs_an_interaction(level):
    with pytest.raises(ValueError, match="n_interactions must be at least 1 when the inter") as e:
        resolve_knobs(level, {"weights": (0.5, 0.2, 0.3)})
    assert "n_interactions = 0" in str(e.value)
    assert "(0.5, 0.2, 0.3)" in str(e.value)
    knobs = resolve_knobs(level, {"weights": (0.5, 0.2, 0.3), "n_interactions": 1})
    assert knobs.n_interactions == 1
    with pytest.raises(ValueError, match="n_interactions must be at least 1"):
        resolve_knobs(2, {"n_interactions": 0})


def test_interactions_without_inter_weight_are_allowed():
    knobs = resolve_knobs(2, {"weights": (0.5, 0.5, 0.0)})
    assert knobs.n_interactions == 3
    assert resolve_knobs(2, {"weights": (1, 0, 0), "n_interactions": 0}).n_interactions == 0


def test_degenerate_values_of_d024_are_accepted():
    knobs = resolve_knobs(0, {"frailty_var": 0, "step_share": 1, "dependence_strength": 0})
    assert (knobs.frailty_var, knobs.step_share, knobs.dependence_strength) == (0.0, 1.0, 0.0)
    with pytest.raises(ValueError, match=r"signal_strength must be in \(0, 3\], got 0"):
        resolve_knobs(0, {"signal_strength": 0})


# --- Knobs ---------------------------------------------------------------------------


def test_knobs_are_frozen_hashable_and_keyword_only():
    knobs = resolve_knobs(2)
    with pytest.raises(dataclasses.FrozenInstanceError):
        knobs.target_freq = 0.2  # type: ignore[misc]
    assert hash(knobs) == hash(resolve_knobs(2, {}))
    assert len({resolve_knobs(0), resolve_knobs(1), resolve_knobs(2), resolve_knobs(2, {})}) == 3
    with pytest.raises(TypeError):
        Knobs(0.1, 0.6, (1, 0, 0), 0, 2, 0.0, 0.1, 0, 1.0, 0.25)  # type: ignore[misc]


def test_knobs_constructor_validates_and_coerces():
    knobs = Knobs(**base(weights=[1, 0, 0], n_interactions=np.int64(2), target_freq=np.float32(1)))
    assert knobs.weights == (1.0, 0.0, 0.0)
    assert type(knobs.n_interactions) is int
    assert type(knobs.target_freq) is float
    with pytest.raises(ValueError, match="frailty_var must be in"):
        Knobs(**base(frailty_var=11))
    with pytest.raises(ValueError, match="frailty_var must be in"):
        dataclasses.replace(resolve_knobs(0), frailty_var=-1)
    assert dataclasses.replace(resolve_knobs(0), frailty_var=0).frailty_var == 0.0


@pytest.mark.parametrize("level", [0, 1, 2])
def test_to_dict_is_json_ready_and_round_trips(level):
    knobs = resolve_knobs(level, {"target_freq": np.float64(0.07), "n_noise_features": np.int64(7)})
    data = knobs.to_dict()
    assert tuple(data) == KNOB_NAMES
    for name, value in data.items():
        if name == "weights":
            assert type(value) is list
            assert all(type(w) is float for w in value)
        elif name in INTEGER_KNOBS:
            assert type(value) is int
        else:
            assert type(value) is float
    text = json.dumps(data)
    assert Knobs.from_dict(json.loads(text)) == knobs
    assert Knobs.from_dict(data) == knobs
    # A new dict every time: changing it does not change the knobs.
    data["weights"].append(1.0)
    data["target_freq"] = 5.0
    assert knobs.to_dict() != data
    assert knobs.to_dict() == knobs.to_dict()


def test_from_dict_requires_exactly_the_knob_keys():
    data = resolve_knobs(0).to_dict()
    missing = {k: v for k, v in data.items() if k not in ("weights", "step_share")}
    with pytest.raises(ValueError, match="missing keys: weights, step_share"):
        Knobs.from_dict(missing)
    with pytest.raises(ValueError, match="unexpected keys: 'tail_prob'"):
        Knobs.from_dict({**data, "tail_prob": 0})
    with pytest.raises(TypeError, match="knobs must be a mapping"):
        Knobs.from_dict(list(data.items()))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="target_freq must be in"):
        Knobs.from_dict({**data, "target_freq": 3})


# --- n_policies ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "n", [1, 2, 100_000, 10**12, np.int64(5), np.uint8(7), 1e6, 3.0, np.float64(4)]
)
def test_valid_n_policies(n):
    result = check_n_policies(n)
    assert type(result) is int
    assert result == n


@pytest.mark.parametrize("n", [0, -1, -(10**20), np.int64(0), 0.0, -5.0])
def test_n_policies_must_be_positive(n):
    with pytest.raises(ValueError, match="n_policies must be an integer >= 1, got"):
        check_n_policies(n)


@pytest.mark.parametrize("n", [2.5, math.nan, math.inf, -math.inf, np.float64(1e-3)])
def test_n_policies_must_be_integral(n):
    with pytest.raises(ValueError, match="n_policies must be an integer, got"):
        check_n_policies(n)


@pytest.mark.parametrize("n", [True, False, np.True_, "5", None, [5], (5,), 5 + 0j, np.array([5])])
def test_n_policies_of_wrong_type(n):
    with pytest.raises(TypeError, match="n_policies must be an integer, got"):
        check_n_policies(n)


# --- list_levels ---------------------------------------------------------------------


def test_list_levels_layout():
    levels = list_levels()
    assert isinstance(levels, pd.DataFrame)
    assert list(levels.columns) == [
        "level",
        "name",
        "since",
        "available",
        "structure",
        "description",
        *KNOB_NAMES,
    ]
    assert levels.shape == (5, 6 + len(KNOB_NAMES))
    assert list(levels.index) == [0, 1, 2, 3, 4]
    assert levels["level"].dtype == np.int64
    assert levels["level"].tolist() == [0, 1, 2, 3, 4]
    assert levels["available"].dtype == np.bool_
    assert levels["available"].tolist() == [True, True, True, False, False]
    assert levels["since"].tolist() == ["0.1", "0.1", "0.1", "0.3", "0.4"]
    for name in KNOB_NAMES:
        if name == "weights":
            assert levels[name].dtype == object
        elif name in INTEGER_KNOBS:
            assert str(levels[name].dtype) == "Int64"
        else:
            assert levels[name].dtype == np.float64


def test_list_levels_content_matches_the_presets():
    levels = list_levels()
    for level, preset in LEVELS.items():
        row = levels.loc[level]
        assert row["name"] == preset.name
        assert row["description"] == preset.description
        assert row["structure"] == preset.structure == SPEC_STRUCTURE[level]
        assert row["since"] == preset.since
        assert bool(row["available"]) is preset.available
        for name in KNOB_NAMES:
            if preset.knobs is None:
                assert pd.isna(row[name]), (level, name)
            else:
                assert row[name] == getattr(preset.knobs, name), (level, name)
    assert not levels.loc[[0, 1, 2], list(KNOB_NAMES)].isna().any().any()
    assert levels.loc[[3, 4], list(KNOB_NAMES)].isna().all().all()


@pytest.mark.parametrize("level", [0, 1, 2])
def test_list_levels_rows_can_be_used_as_overrides(level):
    levels = list_levels()
    overrides = {name: levels.loc[level, name] for name in KNOB_NAMES}
    for other in (0, 1, 2):
        assert resolve_knobs(other, overrides) == LEVELS[level].knobs


def test_list_levels_returns_a_new_frame_every_time():
    first = list_levels()
    first.loc[0, "target_freq"] = 99.0
    first["name"] = "x"
    second = list_levels()
    assert second.loc[0, "target_freq"] == 0.10
    assert second["name"].tolist() == [LEVELS[i].name for i in LEVELS]
    assert LEVELS[0].knobs.target_freq == 0.10


def test_level_preset_is_a_frozen_dataclass():
    preset = LevelPreset(
        level=9, name="x", description="d.", structure="s", since="9.9", knobs=None
    )
    assert not preset.available
    assert dataclasses.replace(preset, knobs=resolve_knobs(0)).available


# --- properties ----------------------------------------------------------------------


def interval(name):
    low, high, low_open = SPEC_INTERVALS[name]
    return st.floats(
        min_value=low, max_value=high, exclude_min=low_open, allow_nan=False, allow_infinity=False
    )


@st.composite
def weight_triples(draw):
    """Three non-negative floats with an exact-enough sum of 1."""
    a = draw(st.integers(0, 1000))
    b = draw(st.integers(0, 1000 - a))
    return (a / 1000, b / 1000, (1000 - a - b) / 1000)


@st.composite
def valid_overrides(draw):
    order = draw(st.sampled_from([2, 3]))
    weights = draw(weight_triples())
    minimum = 1 if weights[2] > 0 else 0
    full = {
        **{name: draw(interval(name)) for name in SPEC_INTERVALS},
        "weights": weights,
        "interaction_order": order,
        "n_interactions": draw(st.integers(minimum, MAX_INTERACTIONS[order])),
        "n_noise_features": draw(st.integers(0, MAX_NOISE_FEATURES)),
    }
    assert set(full) == set(KNOB_NAMES)
    # Always keep the interaction knobs together: their constraints are joint.
    joint = {"weights", "interaction_order", "n_interactions"}
    optional = sorted(set(full) - joint)
    chosen = draw(st.sets(st.sampled_from(optional)))
    keep_joint = draw(st.booleans())
    return {k: v for k, v in full.items() if k in chosen or (keep_joint and k in joint)}


@given(level=st.sampled_from([0, 1, 2]), overrides=valid_overrides())
def test_any_valid_overrides_resolve_to_exactly_those_values(level, overrides):
    knobs = resolve_knobs(level, overrides)
    preset = LEVELS[level].knobs
    for name in KNOB_NAMES:
        expected = overrides[name] if name in overrides else getattr(preset, name)
        assert getattr(knobs, name) == expected
    data = json.loads(json.dumps(knobs.to_dict()))
    assert Knobs.from_dict(data) == knobs
    assert resolve_knobs(level, data) == knobs
    assert math.isclose(sum(knobs.weights), 1.0, abs_tol=1e-9)
    assert knobs.n_interactions <= MAX_INTERACTIONS[knobs.interaction_order]
    assert knobs.w_inter == 0 or knobs.n_interactions >= 1


@given(
    level=st.sampled_from([0, 1, 2]),
    name=st.sampled_from(sorted(SPEC_INTERVALS)),
    value=st.floats(allow_nan=False, allow_infinity=False),
)
def test_real_knob_is_accepted_exactly_inside_its_interval(level, name, value):
    low, high, low_open = SPEC_INTERVALS[name]
    inside = (low < value if low_open else low <= value) and value <= high
    if inside:
        assert getattr(resolve_knobs(level, {name: value}), name) == value
    else:
        with pytest.raises(ValueError, match=f"{name} must be in"):
            resolve_knobs(level, {name: value})


@given(key=st.text(max_size=30))
def test_any_other_key_is_rejected_with_the_list_of_valid_knobs(key):
    if key in KNOB_NAMES:
        return
    error = NotImplementedError if key in FUTURE_KNOBS else ValueError
    with pytest.raises(error) as info:
        resolve_knobs(0, {key: 0.5})
    if error is ValueError:
        assert "Valid knobs: " + ", ".join(KNOB_NAMES) in str(info.value)
