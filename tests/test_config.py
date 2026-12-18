import dataclasses
import difflib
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
    MISSING_MECHANISMS,
    SEVERITY_FAMILIES,
    WIDE_LEVELS,
    WORLD_STRUCTURES,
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
    # Spec §10.1: the severity knobs have the same defaults at levels 0, 1 and 2.
    "target_sev": 2000.0,
    "sev_signal_strength": 0.3,
    "severity_family": "gamma",
    "tail_prob": 0.0,
    "tail_alpha": 2.5,
    "freq_sev_dependence": 0.0,
    # Spec §12.1: the eight knobs of v0.3 at the defaults that switch them off.
    "n_vehicle_models": 0,
    "vehicle_model_weight": 0.0,
    "n_postcodes": 0,
    "spatial_range": 0.15,
    "postcode_weight": 0.0,
    "covariate_drift": 0.0,
    "concept_drift": 0.0,
    "inflation": 0.0,
    # Spec §13.1: the five observation knobs of v0.4 at the defaults that switch them off.
    "missing_rate": 0.0,
    "missing_mechanism": "MCAR",
    "error_rate": 0.0,
    "duplicate_rate": 0.0,
    "exposure_error_rate": 0.0,
    # Spec §14.2.1: the knob of v1.0, "narrow" at every level.
    "world_structure": "narrow",
}
V03_KNOBS = (
    "n_vehicle_models",
    "vehicle_model_weight",
    "n_postcodes",
    "spatial_range",
    "postcode_weight",
    "covariate_drift",
    "concept_drift",
    "inflation",
)
V04_KNOBS = (
    "missing_rate",
    "missing_mechanism",
    "error_rate",
    "duplicate_rate",
    "exposure_error_rate",
)
V10_KNOBS = ("world_structure",)

# Spec §5.7 and §10.1: knob -> (low, high, low is excluded).
SPEC_INTERVALS = {
    "target_freq": (0.0, 2.0, True),
    "signal_strength": (0.0, 3.0, True),
    "step_share": (0.0, 1.0, False),
    "frailty_var": (0.0, 10.0, False),
    "dependence_strength": (0.0, 1.0, False),
    "full_year_share": (0.0, 1.0, False),
    "target_sev": (1e-6, 1e9, False),
    "sev_signal_strength": (0.0, 3.0, True),
    "tail_prob": (0.0, 0.5, False),
    "tail_alpha": (1.0, 20.0, True),
    "freq_sev_dependence": (-1.0, 1.0, False),
}
# Spec §12.1: the six real knobs of v0.3, in knob order, as above.
SPEC_V03_INTERVALS = {
    "vehicle_model_weight": (0.0, 4.0, False),
    "spatial_range": (0.02, 0.5, False),
    "postcode_weight": (0.0, 4.0, False),
    "covariate_drift": (0.0, 1.0, False),
    "concept_drift": (0.0, 1.0, False),
    "inflation": (0.0, 1.0, False),
}
# Spec §13.1: the four rates of v0.4, in knob order, as above.
SPEC_V04_INTERVALS = {
    "missing_rate": (0.0, 0.5, False),
    "error_rate": (0.0, 1.0, False),
    "duplicate_rate": (0.0, 1.0, False),
    "exposure_error_rate": (0.0, 1.0, False),
}
ALL_INTERVALS = SPEC_INTERVALS | SPEC_V03_INTERVALS | SPEC_V04_INTERVALS
# Spec §12.1: the two counts, 0 (off) or an integer from low to high.
SPEC_COUNTS = {"n_vehicle_models": (24, 2000), "n_postcodes": (200, 5000)}
# A positive weight needs a positive count (spec §12.1): overrides that let a weight be
# set alone in the tests of a single real knob.
COMPANIONS = {
    "vehicle_model_weight": {"n_vehicle_models": 24},
    "postcode_weight": {"n_postcodes": 200},
}


def with_companion(name, value):
    """Overrides setting one real knob, with the count its positive weight needs."""
    return {name: value, **COMPANIONS.get(name, {})}


# An integral and a fractional value inside each interval, for the coercion tests; None
# where the interval holds no integer.
REAL_SAMPLES = dict.fromkeys(ALL_INTERVALS, (1, 0.5)) | {
    "tail_prob": (0, 0.25),
    "tail_alpha": (2, 2.5),
    "spatial_range": (None, 0.25),
    "missing_rate": (0, 0.25),
}
SEVERITY_KNOBS = (
    "target_sev",
    "sev_signal_strength",
    "severity_family",
    "tail_prob",
    "tail_alpha",
    "freq_sev_dependence",
)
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
    3: (
        "geography: vehicle models nested in brands and postcodes nested in regions, with "
        "effects within the brand and within the region, the postcode effect spatially "
        "correlated; level 2's interactions, step functions and noise features stay"
    ),
    4: (
        "real life: level 3's interactions, vehicle models and postcodes, moderate covariate "
        "and concept drift, claims inflation and a Pareto severity tail; the observed data "
        "carry defects while the truth and the evaluation stay clean"
    ),
}

# Spec §13.1: FUTURE_KNOBS is empty since v0.4, but its mechanism stays. The tests patch in
# this made-up knob of a later version, as tests/test_rng.py patches STREAMS.
PATCHED_FUTURE = {"cancellation_rate": "0.9"}


@pytest.fixture
def future_knob(monkeypatch):
    """Patch FUTURE_KNOBS with one knob of a later version; return its name and version."""
    monkeypatch.setattr(config, "FUTURE_KNOBS", MappingProxyType(dict(PATCHED_FUTURE)))
    ((name, version),) = PATCHED_FUTURE.items()
    return name, version


def base(**changes):
    """Level-2 knobs as a dict, with changes."""
    return {**resolve_knobs(2).to_dict(), **changes}


# --- presets ---------------------------------------------------------------------


def test_knob_names_are_the_v01_to_v10_knobs_in_card_order():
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
        # v0.2, appended (spec §10.1).
        "target_sev",
        "sev_signal_strength",
        "severity_family",
        "tail_prob",
        "tail_alpha",
        "freq_sev_dependence",
        # v0.3, appended (spec §12.1).
        "n_vehicle_models",
        "vehicle_model_weight",
        "n_postcodes",
        "spatial_range",
        "postcode_weight",
        "covariate_drift",
        "concept_drift",
        "inflation",
        # v0.4, appended (spec §13.1).
        "missing_rate",
        "missing_mechanism",
        "error_rate",
        "duplicate_rate",
        "exposure_error_rate",
        # v1.0, appended (spec §14.2.1).
        "world_structure",
    )
    assert len(KNOB_NAMES) == 30
    assert KNOB_NAMES[-14:-6] == V03_KNOBS
    assert KNOB_NAMES[-6:-1] == V04_KNOBS == config._V04_KNOBS
    assert KNOB_NAMES[-1:] == V10_KNOBS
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
    assert [LEVELS[i].available for i in LEVELS] == [True, True, True, True, True]
    assert {i: LEVELS[i].structure for i in LEVELS} == SPEC_STRUCTURE
    # Levels name the structure they add, not a model expected to win.
    assert not hasattr(LEVELS[0], "expected_winner")
    names = [LEVELS[i].name for i in LEVELS]
    assert len(set(names)) == 5
    assert all(name.isidentifier() and name == name.lower() for name in names)
    assert all(LEVELS[i].description.endswith(".") for i in LEVELS)
    assert LEVELS[3].knobs is config._LEVEL_3_KNOBS
    assert LEVELS[4].knobs is config._LEVEL_4_KNOBS  # available since v0.4 (spec §13.10)


def test_tables_are_read_only():
    with pytest.raises(TypeError):
        LEVELS[5] = LEVELS[0]  # type: ignore[index]
    with pytest.raises(TypeError):
        FUTURE_KNOBS["new"] = "0.9"  # type: ignore[index]
    with pytest.raises(TypeError):
        MAX_INTERACTIONS[4] = 1  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        LEVELS[0].name = "x"  # type: ignore[misc]


def test_future_knobs_are_empty_since_v04():
    # Spec §13.1: the four data-quality knobs of the overview are knobs since v0.4.
    assert dict(FUTURE_KNOBS) == {}
    assert isinstance(FUTURE_KNOBS, MappingProxyType)
    assert set(V03_KNOBS) <= set(KNOB_NAMES)
    assert set(V04_KNOBS) <= set(KNOB_NAMES)


def test_whitelist_sizes():
    assert dict(MAX_INTERACTIONS) == {2: 8, 3: 4}
    assert MAX_NOISE_FEATURES == 200


# --- level ---------------------------------------------------------------------------


@pytest.mark.parametrize("level", [0, 1, 2, 3, np.int64(1), np.uint8(2), np.int16(3)])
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


def _without_level_4(monkeypatch: pytest.MonkeyPatch) -> None:
    # Every level is available since v0.4 (spec §13.10); the mechanism for a level of a later
    # version stays, so the tests patch level 4 back to the state of v0.3, as they patch
    # FUTURE_KNOBS.
    presets = tuple(
        dataclasses.replace(preset, knobs=None) if preset.level == 4 else preset
        for preset in config._PRESETS
    )
    monkeypatch.setattr(config, "_PRESETS", presets)
    monkeypatch.setattr(
        config, "LEVELS", MappingProxyType({preset.level: preset for preset in presets})
    )


@pytest.mark.parametrize(("level", "version"), [(4, "0.4"), (np.int64(4), "0.4")])
def test_future_levels_name_their_version(level, version, monkeypatch):
    _without_level_4(monkeypatch)
    with pytest.raises(NotImplementedError, match=f"level {int(level)} .* insbench {version}"):
        resolve_knobs(level)
    with pytest.raises(NotImplementedError) as info:
        check_level(level)
    assert str(info.value) == (
        "level 4 ('real_life') arrives in insbench 0.4; available now: 0, 1, 2, 3"
    )


def test_level_is_checked_before_overrides(monkeypatch):
    with pytest.raises(ValueError, match="level must be an int from 0 to 4, got 5"):
        resolve_knobs(5, {"no_such_knob": 1})
    _without_level_4(monkeypatch)
    with pytest.raises(NotImplementedError, match="level 4"):
        resolve_knobs(4, {"no_such_knob": 1})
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


def test_typo_of_a_future_knob_names_its_version(future_knob):
    name, version = future_knob
    with pytest.raises(ValueError, match=rf"'{name[:-1]}' \(did you mean '{name}'\?") as e:
        resolve_knobs(0, {name[:-1]: 0.1})
    assert f"It arrives in insbench {version})" in str(e.value)
    # The valid knobs listed are those of KNOB_NAMES only.
    assert str(e.value).endswith("Valid knobs: " + ", ".join(KNOB_NAMES))


def test_without_future_knobs_a_typo_names_no_version():
    with pytest.raises(ValueError, match=r"'missing_rat' \(did you mean 'missing_rate'\?\)") as e:
        resolve_knobs(0, {"missing_rat": 0.1})
    assert "arrives in insbench" not in str(e.value)


@pytest.mark.parametrize(
    ("typo", "name"),
    [
        ("inflaton", "inflation"),
        ("n_vehicle_model", "n_vehicle_models"),
        ("n_vehiclemodels", "n_vehicle_models"),
        ("vehicle_models_weight", "vehicle_model_weight"),
        ("n_postcode", "n_postcodes"),
        ("n_post_codes", "n_postcodes"),
        ("spatial_rang", "spatial_range"),
        ("postcode_wieght", "postcode_weight"),
        ("covariate_drfit", "covariate_drift"),
        ("concept_drfit", "concept_drift"),
        # v0.4 (spec §13.1).
        ("missing_rte", "missing_rate"),
        ("missing_rates", "missing_rate"),
        ("missing_mechansim", "missing_mechanism"),
        ("missingness_mechanism", "missing_mechanism"),
        ("mechanism", "missing_mechanism"),
        ("eror_rate", "error_rate"),
        ("errors_rate", "error_rate"),
        ("duplicates_rate", "duplicate_rate"),
        ("duplicate_rat", "duplicate_rate"),
        ("exposure_errors_rate", "exposure_error_rate"),
        ("exposure_error", "exposure_error_rate"),
    ],
)
def test_typo_of_a_v03_or_v04_knob_suggests_it_without_a_version(typo, name):
    with pytest.raises(ValueError, match="unknown knob in overrides") as info:
        resolve_knobs(0, {typo: 0.1})
    message = str(info.value)
    assert f"{typo!r} (did you mean {name!r}?)" in message, message
    assert "arrives in insbench" not in message


@pytest.mark.parametrize(
    ("typo", "name"),
    [
        ("tail_prb", "tail_prob"),
        ("tail_probability", "tail_prob"),
        ("tail_alfa", "tail_alpha"),
        ("severity_familly", "severity_family"),
        ("sev_family", "severity_family"),
        ("target_severity", "target_sev"),
        ("sev_signal_strenght", "sev_signal_strength"),
        ("freq_sev_dependance", "freq_sev_dependence"),
    ],
)
def test_typo_of_a_severity_knob_suggests_it_without_a_version(typo, name):
    with pytest.raises(ValueError, match="unknown knob in overrides") as info:
        resolve_knobs(0, {typo: 0.1})
    message = str(info.value)
    assert f"{typo!r} (did you mean {name!r}?)" in message, message
    assert "arrives in insbench" not in message


def test_all_unknown_keys_are_reported_at_once():
    with pytest.raises(ValueError, match="unknown knobs in overrides") as info:
        resolve_knobs(0, {"frailty_vr": 0.1, "target_freq": 0.2, "sgnal_strength": 1.0})
    message = str(info.value)
    assert "'frailty_vr' (did you mean 'frailty_var'?)" in message
    assert "'sgnal_strength' (did you mean 'signal_strength'?)" in message
    assert message.count("Valid knobs:") == 1


def test_future_knob_is_rejected_even_at_its_default(future_knob):
    # D-024: a knob of a later version raises whenever it is present (spec §13.1).
    name, version = future_knob
    for value in (0, 0.0, 1, 0.5, "x", None):
        with pytest.raises(NotImplementedError) as e:
            resolve_knobs(2, {name: value})
        assert str(e.value) == f"knob {name!r} arrives in insbench {version} and cannot be set yet"
    # Also together with valid overrides, at every available level.
    for level in (0, 1, 2, 3):
        with pytest.raises(NotImplementedError, match=name):
            resolve_knobs(level, {"target_freq": 0.2, "missing_rate": 0.1, name: 0})
    # Without overrides the patched table is never consulted.
    assert resolve_knobs(2) is LEVELS[2].knobs


def test_unknown_key_is_reported_before_future_knob_and_bad_values(future_knob):
    name, _ = future_knob
    with pytest.raises(ValueError, match="unknown knob in overrides: 'nope'"):
        resolve_knobs(0, {name: 0.0, "nope": 1, "target_freq": -1})
    with pytest.raises(NotImplementedError, match=name):
        resolve_knobs(0, {name: 0.0, "target_freq": -1})
    with pytest.raises(NotImplementedError, match=name):
        resolve_knobs(0, {name: 0.0, "n_postcodes": 1, "postcode_weight": 9})
    with pytest.raises(NotImplementedError, match=name):
        resolve_knobs(0, {name: 0.0, "missing_rate": 0.9, "missing_mechanism": "x"})


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("missing_rate", 0.0),
        ("missing_mechanism", "MCAR"),
        ("error_rate", 0.0),
        ("duplicate_rate", 0.0),
        ("missing_rate", 0.1),
        ("missing_mechanism", "MNAR"),
        ("error_rate", 0.1),
        ("duplicate_rate", 0.1),
        ("exposure_error_rate", 0.1),
    ],
)
def test_former_future_knobs_of_v04_can_be_set(name, value):
    # v0.3 raised NotImplementedError for the first four (D-024); v0.4 implements them.
    for level in (0, 1, 2, 3):
        assert getattr(resolve_knobs(level, {name: value}), name) == value


@pytest.mark.parametrize(
    "name", ["severity_family", "tail_prob", "tail_alpha", "freq_sev_dependence"]
)
def test_former_future_knobs_can_be_set(name):
    # v0.1 raised NotImplementedError for these four (D-024); v0.2 implements them.
    value = {"severity_family": "lognormal", "tail_prob": 0.1, "tail_alpha": 3.0}.get(name, 0.5)
    for level in (0, 1, 2):
        assert getattr(resolve_knobs(level, {name: value}), name) == value
        default = getattr(resolve_knobs(level), name)
        assert resolve_knobs(level, {name: default}) == resolve_knobs(level)


# --- values: real-valued knobs -------------------------------------------------------


@pytest.mark.parametrize("name", sorted(ALL_INTERVALS))
def test_interval_boundaries(name):
    low, high, low_open = ALL_INTERVALS[name]
    inside = [high, (low + high) / 2, math.nextafter(low, high), math.nextafter(high, low)]
    if not low_open:
        inside.append(low)
    for value in inside:
        assert getattr(resolve_knobs(1, with_companion(name, value)), name) == value
    outside = [math.nextafter(low, -math.inf), math.nextafter(high, math.inf), low - 1, high + 1]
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
    assert list(config._V03_INTERVALS.items()) == list(SPEC_V03_INTERVALS.items())
    assert list(config._V04_INTERVALS.items()) == list(SPEC_V04_INTERVALS.items())
    assert list(config._COUNTS.items()) == list(SPEC_COUNTS.items())


@pytest.mark.parametrize("name", sorted(ALL_INTERVALS))
@pytest.mark.parametrize(
    ("kind", "integral"),
    [
        (int, True),
        (float, False),
        (np.float64, False),
        (np.float32, False),
        (np.int64, True),
        (np.int8, True),
        (np.uint16, True),
    ],
)
def test_real_knobs_accept_python_and_numpy_numbers(name, kind, integral):
    sample = REAL_SAMPLES[name][0 if integral else 1]
    if sample is None:
        # No integer lies in the interval: an integer is of the right kind but out of range.
        with pytest.raises(ValueError, match=f"{name} must be in"):
            resolve_knobs(1, {name: kind(1)})
        return
    value = kind(sample)
    assert type(value) is kind
    result = getattr(resolve_knobs(1, with_companion(name, value)), name)
    assert type(result) is float
    assert result == float(value)


@pytest.mark.parametrize("name", sorted(ALL_INTERVALS))
@pytest.mark.parametrize(
    "value", [True, False, np.True_, "0.5", None, [0.5], (0.5,), 0.5 + 0j, np.array(0.5), b"1"]
)
def test_real_knobs_reject_non_numbers(name, value):
    with pytest.raises(TypeError, match=f"{name} must be a real number, got"):
        resolve_knobs(1, {name: value})


@pytest.mark.parametrize("name", sorted(ALL_INTERVALS))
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
        elif name in INTEGER_KNOBS or name in SPEC_COUNTS:
            assert type(value) is int
        elif name in ("severity_family", "missing_mechanism", "world_structure"):
            assert type(value) is str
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
    with pytest.raises(ValueError, match="unexpected keys: 'cancellation_rate'"):
        Knobs.from_dict({**data, "cancellation_rate": 0})
    v03 = {k: v for k, v in data.items() if k not in V04_KNOBS}
    with pytest.raises(ValueError, match="missing keys: " + ", ".join(V04_KNOBS) + "$"):
        Knobs.from_dict(v03)
    v02 = {k: v for k, v in data.items() if k not in V03_KNOBS}
    with pytest.raises(ValueError, match="missing keys: " + ", ".join(V03_KNOBS) + "$"):
        Knobs.from_dict(v02)
    v01 = {k: v for k, v in v02.items() if k not in SEVERITY_KNOBS}
    with pytest.raises(ValueError, match="missing keys: " + ", ".join(SEVERITY_KNOBS)):
        Knobs.from_dict(v01)
    with pytest.raises(TypeError, match="knobs must be a mapping"):
        Knobs.from_dict(list(data.items()))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="target_freq must be in"):
        Knobs.from_dict({**data, "target_freq": 3})


# --- values: severity knobs (spec §10.1) ----------------------------------------------


@pytest.mark.parametrize("family", ["gamma", "lognormal", np.str_("gamma"), np.str_("lognormal")])
def test_severity_family_accepts_the_two_names(family):
    knobs = resolve_knobs(1, {"severity_family": family})
    assert knobs.severity_family == family
    assert type(knobs.severity_family) is str
    assert type(knobs.to_dict()["severity_family"]) is str
    assert SEVERITY_FAMILIES == ("gamma", "lognormal")


@pytest.mark.parametrize(
    "family", [1, 0.5, None, True, b"gamma", ["gamma"], ("gamma",), np.array("gamma")]
)
def test_severity_family_of_wrong_kind(family):
    with pytest.raises(TypeError, match="severity_family must be a str, 'gamma' or 'lognormal'"):
        resolve_knobs(1, {"severity_family": family})


@pytest.mark.parametrize(
    ("family", "closest"),
    [
        ("Gamma", "gamma"),
        ("GAMMA", "gamma"),
        (" gamma", "gamma"),
        ("gama", "gamma"),
        ("lognorm", "lognormal"),
        ("LogNormal", "lognormal"),
        ("log-normal", "lognormal"),
        ("pareto", "gamma"),
        ("", "gamma"),
        (np.str_("lognormall"), "lognormal"),
    ],
)
def test_unknown_severity_family_names_the_closest(family, closest):
    with pytest.raises(ValueError, match="severity_family must be 'gamma' or 'lognormal'") as e:
        resolve_knobs(1, {"severity_family": family})
    assert str(e.value).endswith(f"got {family!r} (did you mean {closest!r}?)")


@pytest.mark.parametrize(
    ("frailty_var", "rho"),
    [
        (0.0, -1.0),  # frailty off: rho is checked against [-1, 1] only
        (0.0, 1.0),
        (0.3, -1.0),  # bound -1/0.6 = -1.67 lies below -1
        (0.5, -0.999),  # bound exactly -1, strict
        (10.0, -0.0499),  # bound -0.05
        (10.0, 1.0),
        (2.0, math.nextafter(-0.25, 0.0)),
    ],
)
def test_freq_sev_dependence_inside_the_cross_constraint(frailty_var, rho):
    knobs = resolve_knobs(2, {"frailty_var": frailty_var, "freq_sev_dependence": rho})
    assert (knobs.frailty_var, knobs.freq_sev_dependence) == (frailty_var, rho)


@pytest.mark.parametrize(
    ("frailty_var", "rho", "bound"),
    [
        (10.0, -0.05, "-0.05"),  # exactly on the bound: refused (strict)
        (10.0, -1.0, "-0.05"),
        (2.0, -0.25, "-0.25"),
        (0.5, -1.0, "-1.0"),
        (1.0, -0.5, "-0.5"),
        (1.0, math.nextafter(-0.5, -1.0), "-0.5"),
    ],
)
def test_freq_sev_dependence_outside_the_cross_constraint(frailty_var, rho, bound):
    with pytest.raises(
        ValueError, match="freq_sev_dependence must be > -1/\\(2 frailty_var\\)"
    ) as e:
        resolve_knobs(2, {"frailty_var": frailty_var, "freq_sev_dependence": rho})
    assert str(e.value) == (
        f"freq_sev_dependence must be > -1/(2 frailty_var) = {bound} when frailty_var > 0, "
        f"got freq_sev_dependence = {rho!r} with frailty_var = {frailty_var!r}"
    )


def test_cross_constraint_applies_whichever_knob_is_overridden():
    # The preset rho is 0, so raising frailty_var alone never fails ...
    assert resolve_knobs(0, {"frailty_var": 10}).frailty_var == 10.0
    # ... but a negative rho set earlier is checked against the new frailty_var.
    knobs = resolve_knobs(0, {"freq_sev_dependence": -0.5})
    with pytest.raises(ValueError, match="freq_sev_dependence must be >"):
        dataclasses.replace(knobs, frailty_var=1.0)
    with pytest.raises(ValueError, match="freq_sev_dependence must be >"):
        Knobs.from_dict({**knobs.to_dict(), "frailty_var": 1.0})
    # rho is range-checked before the cross-constraint, also without frailty.
    with pytest.raises(ValueError, match=r"freq_sev_dependence must be in \[-1, 1\], got -1.5"):
        resolve_knobs(0, {"frailty_var": 0, "freq_sev_dependence": -1.5})


def test_tail_alpha_is_validated_without_a_tail():
    # tail_alpha matters only when tail_prob > 0 but is always validated (spec §10.1).
    with pytest.raises(ValueError, match=r"tail_alpha must be in \(1, 20\], got 1"):
        resolve_knobs(0, {"tail_prob": 0.0, "tail_alpha": 1})
    assert resolve_knobs(0, {"tail_prob": 0.5, "tail_alpha": 20}).tail_alpha == 20.0


def test_severity_knobs_are_the_same_at_every_level():
    for name in SEVERITY_KNOBS:
        assert {getattr(resolve_knobs(level), name) for level in (0, 1, 2)} == {
            SPEC_ALL_LEVELS[name]
        }


# --- values: knobs of v0.3 (spec §12.1) -----------------------------------------------


@pytest.mark.parametrize("level", [0, 1, 2])
def test_v03_knobs_are_off_at_levels_0_to_2(level):
    knobs = resolve_knobs(level)
    assert {name: getattr(knobs, name) for name in V03_KNOBS} == {
        name: SPEC_ALL_LEVELS[name] for name in V03_KNOBS
    }
    assert type(knobs.n_vehicle_models) is int
    assert type(knobs.n_postcodes) is int


@pytest.mark.parametrize(
    ("name", "valid", "invalid"),
    [
        ("n_vehicle_models", [0, 24, 25, 400, 1999, 2000], [-1, 1, 23, 2001, 10**30, -(10**30)]),
        ("n_postcodes", [0, 200, 201, 2000, 4999, 5000], [-1, 1, 199, 5001, 10**30]),
    ],
)
def test_count_boundaries(name, valid, invalid):
    low, high = SPEC_COUNTS[name]
    for value in valid:
        assert getattr(resolve_knobs(2, {name: value}), name) == value
    for value in invalid:
        with pytest.raises(ValueError, match=f"{name} must be 0 or an integer") as info:
            resolve_knobs(2, {name: value})
        assert (
            str(info.value) == f"{name} must be 0 or an integer from {low} to {high}, got {value}"
        )


def test_count_message_of_the_spec():
    with pytest.raises(ValueError, match="n_vehicle_models") as info:
        resolve_knobs(0, {"n_vehicle_models": 23})
    assert str(info.value) == "n_vehicle_models must be 0 or an integer from 24 to 2000, got 23"


@pytest.mark.parametrize("name", sorted(SPEC_COUNTS))
@pytest.mark.parametrize(
    "value",
    [1e3, np.float32(1000.0), np.float64(1000.0), np.int64(1000), np.int16(1000), np.uint32(1000)],
)
def test_counts_accept_integral_numbers(name, value):
    result = getattr(resolve_knobs(2, {name: value}), name)
    assert type(result) is int
    assert result == 1000


@pytest.mark.parametrize("name", sorted(SPEC_COUNTS))
@pytest.mark.parametrize("value", [0.0, -0.0, np.float32(0.0), np.int8(0)])
def test_counts_accept_an_integral_zero(name, value):
    result = getattr(resolve_knobs(2, {name: value}), name)
    assert type(result) is int
    assert result == 0


@pytest.mark.parametrize("name", sorted(SPEC_COUNTS))
@pytest.mark.parametrize(
    "value", [True, False, np.True_, "400", None, [400], 400 + 0j, np.array(400), b"400"]
)
def test_counts_reject_non_numbers(name, value):
    with pytest.raises(TypeError, match=f"{name} must be an integer, got"):
        resolve_knobs(2, {name: value})


@pytest.mark.parametrize("name", sorted(SPEC_COUNTS))
@pytest.mark.parametrize(
    "value", [400.5, np.float64(1000.000001), math.nan, math.inf, -math.inf, np.float32("nan")]
)
def test_counts_reject_fractions_nan_and_infinity(name, value):
    with pytest.raises(ValueError, match=f"{name} must be an integer, got"):
        resolve_knobs(2, {name: value})


@pytest.mark.parametrize(
    ("weight", "count", "low"),
    [("vehicle_model_weight", "n_vehicle_models", 24), ("postcode_weight", "n_postcodes", 200)],
)
def test_positive_weight_needs_a_positive_count(weight, count, low):
    with pytest.raises(ValueError, match="requires") as info:
        resolve_knobs(2, {weight: 0.15})
    assert str(info.value) == (
        f"{weight} > 0 requires {count} > 0, got {weight} = 0.15 with {count} = 0"
    )
    with pytest.raises(ValueError, match=f"{weight} > 0 requires {count} > 0"):
        resolve_knobs(2, {weight: math.nextafter(0.0, 1.0)})
    knobs = resolve_knobs(2, {weight: 4, count: low})
    assert (getattr(knobs, weight), getattr(knobs, count)) == (4.0, low)
    # A count with weight 0 is valid: the column is then a redundant feature.
    assert getattr(resolve_knobs(2, {count: low}), weight) == 0.0
    # Weight 0 with count 0 is the default.
    assert getattr(resolve_knobs(2, {weight: 0, count: 0}), count) == 0
    # The constraint holds whichever of the two is changed later.
    with pytest.raises(ValueError, match=f"{weight} > 0 requires {count} > 0"):
        dataclasses.replace(knobs, **{count: 0})
    with pytest.raises(ValueError, match=f"{weight} > 0 requires {count} > 0"):
        Knobs.from_dict({**knobs.to_dict(), count: 0})


def test_spatial_range_is_validated_without_a_postcode_component():
    # Used only when postcode_weight > 0 but always validated (spec §12.1), like tail_alpha.
    with pytest.raises(ValueError, match=r"spatial_range must be in \[0.02, 0.5\], got 0.01"):
        resolve_knobs(0, {"spatial_range": 0.01})
    with pytest.raises(ValueError, match=r"spatial_range must be in \[0.02, 0.5\], got 0"):
        resolve_knobs(0, {"spatial_range": 0})
    assert resolve_knobs(0, {"spatial_range": 0.5}).spatial_range == 0.5


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        # 1. The checks of spec §5.7 and §10.1 come first ...
        ({"inflation": 2, "target_freq": -1}, ValueError, "target_freq must be in"),
        ({"inflation": "x", "tail_prob": 0.9}, ValueError, "tail_prob must be in"),
        ({"n_postcodes": 1, "weights": (1, 1, 1)}, ValueError, "weights must sum to 1"),
        ({"n_vehicle_models": 23, "n_noise_features": 201}, ValueError, "n_noise_features must"),
        ({"postcode_weight": 0.2, "n_interactions": 0}, ValueError, "n_interactions must be at"),
        (
            {"concept_drift": 5, "frailty_var": 10, "freq_sev_dependence": -0.05},
            ValueError,
            "freq_sev_dependence must be >",
        ),
        # ... 2. then the six real knobs of v0.3, in knob order ...
        ({"inflation": 2, "vehicle_model_weight": 5}, ValueError, "vehicle_model_weight must"),
        ({"postcode_weight": -1, "spatial_range": 1}, ValueError, "spatial_range must be in"),
        ({"covariate_drift": 2, "postcode_weight": 5}, ValueError, "postcode_weight must be in"),
        ({"concept_drift": 2, "covariate_drift": True}, TypeError, "covariate_drift must be a"),
        ({"inflation": math.nan, "concept_drift": 2}, ValueError, "concept_drift must be in"),
        ({"n_vehicle_models": 23, "inflation": -0.1}, ValueError, "inflation must be in"),
        ({"n_postcodes": "x", "inflation": math.inf}, ValueError, "inflation must be a finite"),
        # ... 3. then the two counts, in knob order ...
        ({"n_postcodes": 1, "n_vehicle_models": 1}, ValueError, "n_vehicle_models must be 0"),
        ({"n_postcodes": 1, "n_vehicle_models": True}, TypeError, "n_vehicle_models must be an"),
        ({"vehicle_model_weight": 0.2, "n_postcodes": 199}, ValueError, "n_postcodes must be 0"),
        ({"postcode_weight": 0.2, "n_postcodes": 2.5}, ValueError, "n_postcodes must be an int"),
        # ... 4. then the two cross-constraints, in this order.
        (
            {"postcode_weight": 0.2, "vehicle_model_weight": 0.2},
            ValueError,
            "vehicle_model_weight > 0 requires n_vehicle_models > 0",
        ),
        (
            {"postcode_weight": 0.2, "vehicle_model_weight": 0.2, "n_vehicle_models": 24},
            ValueError,
            "postcode_weight > 0 requires n_postcodes > 0",
        ),
    ],
)
def test_order_of_the_v03_checks(overrides, error, message):
    with pytest.raises(error) as info:
        resolve_knobs(2, overrides)
    assert type(info.value) is error
    assert str(info.value).startswith(message), str(info.value)


def test_v03_knobs_round_trip_through_json():
    overrides = {
        "n_vehicle_models": np.int64(400),
        "vehicle_model_weight": np.float32(0.25),
        "n_postcodes": 2e3,
        "spatial_range": 0.3,
        "postcode_weight": 1,
        "covariate_drift": 0.5,
        "concept_drift": np.float64(1.0),
        "inflation": 0.03,
    }
    knobs = resolve_knobs(2, overrides)
    data = knobs.to_dict()
    assert tuple(data) == KNOB_NAMES
    assert [data[name] for name in V03_KNOBS] == [400, 0.25, 2000, 0.3, 1.0, 0.5, 1.0, 0.03]
    assert [type(data[name]) for name in V03_KNOBS] == [int, *[float] * 1, int, *[float] * 5]
    assert Knobs.from_dict(json.loads(json.dumps(data))) == knobs
    assert resolve_knobs(0, data) == knobs


# --- level 3 (spec §12.7) --------------------------------------------------------------

# Spec §12.7, written out independently of the table in insbench.config: level 2's knobs
# plus the high-cardinality knobs, at the provisional values.
SPEC_LEVEL_3 = {
    **SPEC_ALL_LEVELS,
    **SPEC_PRESETS[2],
    "n_vehicle_models": 400,
    "vehicle_model_weight": 0.15,
    "n_postcodes": 2000,
    "spatial_range": 0.15,
    "postcode_weight": 0.15,
    "covariate_drift": 0.0,
    "concept_drift": 0.0,
    "inflation": 0.0,
}


def test_level_3_preset_data():
    knobs = config._LEVEL_3_KNOBS
    assert isinstance(knobs, Knobs)
    assert set(SPEC_LEVEL_3) == set(KNOB_NAMES)
    assert knobs.to_dict() == {
        name: list(value) if name == "weights" else value for name, value in SPEC_LEVEL_3.items()
    }
    # Level 2's knobs plus the high-cardinality knobs: nothing else differs from level 2.
    level_2 = resolve_knobs(2)
    differs = {name for name in KNOB_NAMES if getattr(knobs, name) != getattr(level_2, name)}
    assert differs == {
        "n_vehicle_models",
        "vehicle_model_weight",
        "n_postcodes",
        "postcode_weight",
    }
    assert LEVELS[3].name == "geography"
    assert LEVELS[3].description == (
        "Cardinality and geography: hundreds of vehicle models and postcodes with "
        "spatially correlated risk."
    )
    assert LEVELS[3].structure == SPEC_STRUCTURE[3]


def test_level_3_is_available():
    # Spec §12.1: check_level(3) returns 3, resolve_knobs(3) is the preset of §12.7 and
    # row 3 of list_levels holds it; level 4 is available since v0.4 (spec §13.10).
    assert sorted(config._AVAILABLE_LEVELS) == [0, 1, 2, 3, 4]
    assert {level for level, preset in LEVELS.items() if preset.available} == {0, 1, 2, 3, 4}
    assert check_level(3) == 3
    knobs = resolve_knobs(3)
    assert knobs is LEVELS[3].knobs is config._LEVEL_3_KNOBS
    assert knobs.to_dict() == {
        name: list(value) if name == "weights" else value for name, value in SPEC_LEVEL_3.items()
    }
    assert resolve_knobs(3, {"n_postcodes": 1000}).n_postcodes == 1000
    levels = list_levels()
    assert levels.loc[3, "available"]
    assert not levels.loc[3, list(KNOB_NAMES)].isna().any()
    assert levels.loc[3, "n_vehicle_models"] == 400
    assert levels.loc[3, "postcode_weight"] == 0.15
    assert not levels.loc[4, list(KNOB_NAMES)].isna().any()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("n_vehicle_models", 400),
        ("vehicle_model_weight", 0.15),
        ("n_postcodes", 2000),
        ("spatial_range", 0.3),
        ("postcode_weight", 0.15),
        ("covariate_drift", 1.0),
        ("concept_drift", 1.0),
        ("inflation", 0.5),
    ],
)
def test_v03_knobs_are_accepted_at_any_valid_value(name, value):
    # The generator reads every knob of v0.3 (spec §12.3-§12.8), so resolve_knobs accepts any
    # valid value of them at every level, and the Knobs constructor agrees.
    overrides = with_companion(name, value)
    for level in (0, 1, 2, 3):
        knobs = resolve_knobs(level, overrides)
        assert getattr(knobs, name) == value
        assert Knobs.from_dict(knobs.to_dict()) == knobs
    assert not hasattr(config, "_PENDING_KNOBS")


# --- values: knobs of v0.4 (spec §13.1) -----------------------------------------------


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_v04_knobs_are_off_at_levels_0_to_3(level):
    knobs = resolve_knobs(level)
    assert {name: getattr(knobs, name) for name in V04_KNOBS} == {
        name: SPEC_ALL_LEVELS[name] for name in V04_KNOBS
    }
    assert type(knobs.missing_mechanism) is str
    assert dict(config._V04_DEFAULTS) == {name: SPEC_ALL_LEVELS[name] for name in V04_KNOBS}


# The v0.3 presets of levels 0-3, written out independently of insbench.config (spec §7,
# §10.1, §12.1, §12.7): v0.4 appends the five defaults and changes nothing else; v1.0
# appends world_structure (spec §14.2.1).
LATER_KNOBS = (*V04_KNOBS, *V10_KNOBS)
V03_PRESETS = {
    level: {name: value for name, value in SPEC_ALL_LEVELS.items() if name not in LATER_KNOBS}
    | SPEC_PRESETS[level]
    for level in (0, 1, 2)
}


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_v04_presets_are_the_v03_presets_plus_the_five_defaults(level):
    data = resolve_knobs(level).to_dict()
    if level == 3:
        v03 = {name: value for name, value in SPEC_LEVEL_3.items() if name not in LATER_KNOBS}
    else:
        v03 = V03_PRESETS[level]
    assert list(data)[:24] == [name for name in KNOB_NAMES if name not in LATER_KNOBS]
    assert {name: data[name] for name in list(data)[:24]} == {
        name: list(value) if name == "weights" else value for name, value in v03.items()
    }
    assert {name: data[name] for name in V04_KNOBS} == {
        "missing_rate": 0.0,
        "missing_mechanism": "MCAR",
        "error_rate": 0.0,
        "duplicate_rate": 0.0,
        "exposure_error_rate": 0.0,
    }


@pytest.mark.parametrize(
    ("name", "valid", "invalid"),
    [
        ("missing_rate", [0, 0.0, 0.5, 0.25, 1e-12], [0.5000001, 0.7, 1, -1e-12, -0.1]),
        ("error_rate", [0, 0.0, 1, 1.0, 0.01], [1.0000001, 2, -1e-12]),
        ("duplicate_rate", [0, 0.0, 1, 1.0, 0.01], [1.0000001, 2, -1e-12]),
        ("exposure_error_rate", [0, 0.0, 1, 1.0, 0.0124], [1.0000001, 2, -1e-12]),
    ],
)
def test_v04_rate_boundaries(name, valid, invalid):
    high = SPEC_V04_INTERVALS[name][1]
    for value in valid:
        result = getattr(resolve_knobs(2, {name: value}), name)
        assert type(result) is float
        assert result == value
    for value in invalid:
        with pytest.raises(ValueError, match=f"{name} must be in") as info:
            resolve_knobs(2, {name: value})
        assert str(info.value) == f"{name} must be in [0, {high:g}], got {value!r}"


def test_v04_rate_messages_of_the_spec():
    with pytest.raises(ValueError, match="missing_rate") as info:
        resolve_knobs(0, {"missing_rate": 0.7})
    assert str(info.value) == "missing_rate must be in [0, 0.5], got 0.7"
    with pytest.raises(TypeError) as type_info:
        resolve_knobs(0, {"missing_rate": "0.1"})
    assert str(type_info.value) == "missing_rate must be a real number, got '0.1' (str)"
    with pytest.raises(ValueError, match="missing_rate") as nan_info:
        resolve_knobs(0, {"missing_rate": math.nan})
    assert str(nan_info.value) == "missing_rate must be a finite number, got nan"


@pytest.mark.parametrize("name", sorted(SPEC_V04_INTERVALS))
@pytest.mark.parametrize(
    ("value", "error", "message"),
    [
        (True, TypeError, "must be a real number, got True (bool)"),
        (False, TypeError, "must be a real number, got False (bool)"),
        (np.False_, TypeError, "must be a real number, got np.False_ (bool)"),
        ("0", TypeError, "must be a real number, got '0' (str)"),
        (None, TypeError, "must be a real number, got None (NoneType)"),
        (math.nan, ValueError, "must be a finite number, got nan"),
        (math.inf, ValueError, "must be a finite number, got inf"),
        (-math.inf, ValueError, "must be a finite number, got -inf"),
    ],
)
def test_v04_rates_reject_bool_str_nan_and_infinity(name, value, error, message):
    with pytest.raises(error) as info:
        resolve_knobs(3, {name: value})
    assert type(info.value) is error
    assert str(info.value) == f"{name} {message}"


@pytest.mark.parametrize("mechanism", ["MCAR", "MAR", "MNAR", np.str_("MAR"), np.str_("MNAR")])
def test_missing_mechanism_accepts_the_three_names(mechanism):
    assert MISSING_MECHANISMS == ("MCAR", "MAR", "MNAR")
    for rate in (0.0, 0.5):  # no cross-constraint: every mechanism with every rate
        knobs = resolve_knobs(1, {"missing_mechanism": mechanism, "missing_rate": rate})
        assert knobs.missing_mechanism == mechanism
        assert type(knobs.missing_mechanism) is str
        assert type(knobs.to_dict()["missing_mechanism"]) is str


@pytest.mark.parametrize(
    "mechanism", [3, 0.5, None, True, b"MCAR", ["MCAR"], ("MAR",), np.array("MNAR")]
)
def test_missing_mechanism_of_wrong_kind(mechanism):
    with pytest.raises(TypeError) as info:
        resolve_knobs(1, {"missing_mechanism": mechanism})
    assert str(info.value) == (
        f"missing_mechanism must be a str, 'MCAR', 'MAR' or 'MNAR', "
        f"got {mechanism!r} ({type(mechanism).__name__})"
    )


def test_missing_mechanism_type_message_of_the_spec():
    with pytest.raises(TypeError) as info:
        resolve_knobs(0, {"missing_mechanism": 3})
    assert str(info.value) == (
        "missing_mechanism must be a str, 'MCAR', 'MAR' or 'MNAR', got 3 (int)"
    )


@pytest.mark.parametrize(
    ("mechanism", "closest"),
    [
        # Case-sensitive: a wrong case is refused, the hint compares in upper case.
        ("mnar", "MNAR"),
        ("mar", "MAR"),
        ("mcar", "MCAR"),
        ("Mnar", "MNAR"),
        ("MaR", "MAR"),
        (" MCAR", "MCAR"),
        ("MCAR ", "MCAR"),
        ("NMAR", "MAR"),  # ratio 6/7 against MAR, 3/4 against MCAR and MNAR
        ("MNR", "MNAR"),
        ("CAR", "MCAR"),  # ratio 6/7 against MCAR, 2/3 against MAR
        ("M", "MAR"),  # ratio 0.4 against MCAR and MNAR and 0.5 against MAR
        ("", "MCAR"),  # a tie at ratio 0: the first mechanism
        ("random", "MAR"),  # ratio 2/9 against MAR, 1/5 against MCAR and MNAR
        ("xyz", "MCAR"),  # a tie at ratio 0: the first mechanism
        (np.str_("mnar"), "MNAR"),
    ],
)
def test_unknown_missing_mechanism_names_the_closest(mechanism, closest):
    with pytest.raises(ValueError, match="missing_mechanism must be") as info:
        resolve_knobs(1, {"missing_mechanism": mechanism})
    assert str(info.value) == (
        f"missing_mechanism must be 'MCAR', 'MAR' or 'MNAR', got {mechanism!r} "
        f"(did you mean {closest!r}?)"
    )


def test_missing_mechanism_hint_maximises_the_ratio_in_upper_case():
    # The rule of spec §13.1, recomputed: the first mechanism with the largest ratio.
    for value in ["mnar", "xyz", "M", "AR", "MCA", "mnr", "nar", "Missing at random", "car"]:
        ratios = [
            difflib.SequenceMatcher(None, value.upper(), mechanism).ratio()
            for mechanism in MISSING_MECHANISMS
        ]
        expected = MISSING_MECHANISMS[ratios.index(max(ratios))]
        with pytest.raises(ValueError, match="missing_mechanism must be") as info:
            resolve_knobs(0, {"missing_mechanism": value})
        assert str(info.value).endswith(f"(did you mean {expected!r}?)"), value


def test_missing_mechanism_is_validated_without_missingness():
    # Like tail_alpha at tail_prob 0: always validated and recorded (spec §13.1).
    with pytest.raises(ValueError, match="missing_mechanism must be"):
        resolve_knobs(0, {"missing_rate": 0.0, "missing_mechanism": "MNAR?"})
    knobs = resolve_knobs(0, {"missing_rate": 0, "missing_mechanism": "MNAR"})
    assert (knobs.missing_rate, knobs.missing_mechanism) == (0.0, "MNAR")
    assert knobs != resolve_knobs(0)
    assert knobs.to_dict()["missing_mechanism"] == "MNAR"


@pytest.mark.parametrize("name", sorted(SPEC_V04_INTERVALS))
@pytest.mark.parametrize(
    "value", [np.float64(0.25), np.float32(0.25), np.int64(0), np.uint8(0), np.int8(1)]
)
def test_v04_rates_accept_numpy_numbers(name, value):
    if name == "missing_rate" and value == 1:
        with pytest.raises(
            ValueError, match=r"missing_rate must be in \[0, 0\.5\], got np.int8\(1\)"
        ):
            resolve_knobs(0, {name: value})
        return
    result = getattr(resolve_knobs(0, {name: value}), name)
    assert type(result) is float
    assert result == float(value)


def test_v04_rates_normalise_negative_zero():
    knobs = resolve_knobs(0, dict.fromkeys(SPEC_V04_INTERVALS, -0.0))
    assert all(math.copysign(1.0, getattr(knobs, name)) == 1.0 for name in SPEC_V04_INTERVALS)


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        # Every earlier check comes first (steps 1-4 of spec §12.1) ...
        ({"missing_rate": 0.9, "target_freq": -1}, ValueError, "target_freq must be in"),
        ({"missing_mechanism": 3, "severity_family": "x"}, ValueError, "severity_family must"),
        ({"error_rate": "x", "inflation": 2}, ValueError, "inflation must be in"),
        ({"duplicate_rate": 2, "n_postcodes": 1}, ValueError, "n_postcodes must be 0"),
        (
            {"exposure_error_rate": math.nan, "postcode_weight": 0.2},
            ValueError,
            "postcode_weight > 0 requires n_postcodes > 0",
        ),
        # ... 5. then the five knobs of v0.4, in knob order.
        ({"exposure_error_rate": 2, "missing_rate": 0.7}, ValueError, "missing_rate must be in"),
        ({"missing_mechanism": "x", "missing_rate": True}, TypeError, "missing_rate must be a"),
        ({"error_rate": 2, "missing_mechanism": "x"}, ValueError, "missing_mechanism must be"),
        ({"error_rate": 2, "missing_mechanism": 3}, TypeError, "missing_mechanism must be a"),
        ({"duplicate_rate": "x", "error_rate": 2}, ValueError, "error_rate must be in"),
        ({"exposure_error_rate": 2, "duplicate_rate": -1}, ValueError, "duplicate_rate must"),
        ({"exposure_error_rate": math.inf}, ValueError, "exposure_error_rate must be a finite"),
    ],
)
def test_order_of_the_v04_checks(overrides, error, message):
    with pytest.raises(error) as info:
        resolve_knobs(2, overrides)
    assert type(info.value) is error
    assert str(info.value).startswith(message), str(info.value)


def test_v04_knobs_have_no_cross_constraint():
    for mechanism in MISSING_MECHANISMS:
        for rates in ((0, 0, 0, 0), (0.5, 1, 1, 1), (0, 1, 0, 1), (0.5, 0, 1, 0)):
            overrides = dict(zip(SPEC_V04_INTERVALS, rates, strict=True))
            knobs = resolve_knobs(3, {**overrides, "missing_mechanism": mechanism})
            assert knobs.missing_mechanism == mechanism
            assert [getattr(knobs, name) for name in SPEC_V04_INTERVALS] == list(rates)


def test_v04_knobs_round_trip_through_json():
    overrides = {
        "missing_rate": np.float32(0.25),
        "missing_mechanism": np.str_("MAR"),
        "error_rate": 1,
        "duplicate_rate": np.float64(0.01),
        "exposure_error_rate": 0.0124,
    }
    knobs = resolve_knobs(3, overrides)
    data = knobs.to_dict()
    assert tuple(data) == KNOB_NAMES
    assert [data[name] for name in V04_KNOBS] == [0.25, "MAR", 1.0, 0.01, 0.0124]
    assert [type(data[name]) for name in V04_KNOBS] == [float, str, float, float, float]
    assert Knobs.from_dict(json.loads(json.dumps(data))) == knobs
    assert resolve_knobs(0, data) == knobs
    assert dataclasses.replace(knobs, missing_mechanism="MNAR").missing_mechanism == "MNAR"
    with pytest.raises(ValueError, match="missing_mechanism must be"):
        dataclasses.replace(knobs, missing_mechanism="mnar")
    with pytest.raises(ValueError, match="duplicate_rate must be in"):
        Knobs.from_dict({**data, "duplicate_rate": 1.5})


def test_copy_id_offset():
    # Spec §13.1 and §13.7: the copy of policy i has the id COPY_ID_OFFSET + i.
    assert config.COPY_ID_OFFSET == 10**9
    assert type(config.COPY_ID_OFFSET) is int


def test_defect_knobs():
    # Spec §13.1: the four rates in knob order; missing_mechanism is not a defect knob.
    rates = tuple(name for name in V04_KNOBS if name != "missing_mechanism")
    assert rates == tuple(SPEC_V04_INTERVALS) == config.DEFECT_KNOBS


# --- level 4 (spec §13.10) -------------------------------------------------------------

# Spec §13.10, written out independently of the table in insbench.config: level 3 plus the
# tail, the drift and the defects, at the provisional values with the tuned missing_rate and
# error_rate (D-139, D-140: candidate 7).
SPEC_LEVEL_4 = {
    **SPEC_LEVEL_3,
    "tail_prob": 0.05,
    "tail_alpha": 2.5,
    "covariate_drift": 0.5,
    "concept_drift": 0.25,
    "inflation": 0.03,
    "missing_rate": 0.1,
    "missing_mechanism": "MNAR",
    "error_rate": 0.045,
    "duplicate_rate": 0.01,
    "exposure_error_rate": 0.0124,
}


def test_level_4_preset_data():
    knobs = config._LEVEL_4_KNOBS
    assert isinstance(knobs, Knobs)
    assert set(SPEC_LEVEL_4) == set(KNOB_NAMES)
    assert knobs.to_dict() == {
        name: list(value) if name == "weights" else value for name, value in SPEC_LEVEL_4.items()
    }
    # Level 3's knobs plus the tail, the drift and the defects: nothing else differs.
    level_3 = resolve_knobs(3)
    differs = {name for name in KNOB_NAMES if getattr(knobs, name) != getattr(level_3, name)}
    assert differs == {
        "tail_prob",
        "covariate_drift",
        "concept_drift",
        "inflation",
        "missing_rate",
        "missing_mechanism",
        "error_rate",
        "duplicate_rate",
        "exposure_error_rate",
    }
    # The preset resolves like any other knobs.
    assert resolve_knobs(3, knobs.to_dict()) == knobs
    assert Knobs.from_dict(json.loads(json.dumps(knobs.to_dict()))) == knobs


def test_level_4_texts():
    preset = LEVELS[4]
    assert (preset.level, preset.name, preset.since) == (4, "real_life", "0.4")
    assert preset.description == (
        "As in real life: level 3 plus a heavy severity tail, moderate drift and data defects "
        "(missing values, input errors, duplicates, exposure artefacts)."
    )
    assert preset.structure == SPEC_STRUCTURE[4]
    row = list_levels().loc[4]
    assert (row["description"], row["structure"]) == (preset.description, preset.structure)


def test_level_4_is_available():
    # Spec §13.1, §13.10: since v0.4 level 4 resolves to its preset everywhere, and row 4 of
    # list_levels holds it.
    assert 4 in config._AVAILABLE_LEVELS
    assert LEVELS[4].available
    assert check_level(4) == 4
    knobs = resolve_knobs(4)
    assert knobs is LEVELS[4].knobs is config._LEVEL_4_KNOBS
    assert resolve_knobs(4, {"missing_rate": 0.1}).missing_rate == 0.1
    levels = list_levels()
    assert levels["available"].tolist() == [True] * 5
    assert not levels.loc[4, list(KNOB_NAMES)].isna().any()
    assert levels.loc[4, "missing_mechanism"] == "MNAR"
    assert levels.loc[4, "exposure_error_rate"] == 0.0124
    assert str(levels["missing_mechanism"].dtype) == "object"
    overrides = {name: levels.loc[4, name] for name in KNOB_NAMES}
    assert resolve_knobs(0, overrides) == knobs


def test_level_4_is_available_through_its_preset_knobs(monkeypatch):
    # _AVAILABLE_LEVELS decides whether a preset has knobs, and the knobs decide availability:
    # with level 4's knobs removed (what dropping 4 from _AVAILABLE_LEVELS does), level 4
    # raises as in v0.3 (spec §12.1) and row 4 of list_levels has no knobs.
    assert 4 in config._AVAILABLE_LEVELS
    assert config.LEVELS[4].knobs is config._LEVEL_4_KNOBS
    _without_level_4(monkeypatch)
    assert not config.LEVELS[4].available
    with pytest.raises(NotImplementedError, match=r"level 4 \('real_life'\) arrives in insbench"):
        config.check_level(4)
    with pytest.raises(NotImplementedError, match=r"insbench 0\.4; available now: 0, 1, 2, 3$"):
        config.resolve_knobs(4)
    levels = config.list_levels()
    assert levels["available"].tolist() == [True, True, True, True, False]
    assert levels.loc[4, list(KNOB_NAMES)].isna().all()
    assert levels.loc[4, "missing_mechanism"] is None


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
    # Spec §12.1: the eight v0.3 columns follow freq_sev_dependence, the counts as Int64.
    v03 = list(levels.columns[-14:-6])
    assert v03 == list(V03_KNOBS)
    assert levels.columns[-15] == "freq_sev_dependence"
    assert [str(levels[name].dtype) for name in v03] == [
        "Int64",
        "float64",
        "Int64",
        "float64",
        "float64",
        "float64",
        "float64",
        "float64",
    ]
    # Spec §13.1: the five v0.4 columns follow inflation, the mechanism as object.
    v04 = list(levels.columns[-6:-1])
    assert v04 == list(V04_KNOBS)
    assert [str(levels[name].dtype) for name in v04] == [
        "float64",
        "object",
        "float64",
        "float64",
        "float64",
    ]
    # Spec §14.2.1: world_structure is the last column, object dtype, "narrow" at every level.
    assert list(levels.columns[-1:]) == list(V10_KNOBS)
    assert levels["world_structure"].dtype == object
    assert levels["world_structure"].tolist() == ["narrow"] * 5
    assert list(levels.index) == [0, 1, 2, 3, 4]
    assert levels["level"].dtype == np.int64
    assert levels["level"].tolist() == [0, 1, 2, 3, 4]
    assert levels["available"].dtype == np.bool_
    assert levels["available"].tolist() == [True, True, True, True, True]
    assert levels["since"].tolist() == ["0.1", "0.1", "0.1", "0.3", "0.4"]
    for name in KNOB_NAMES:
        if name in ("weights", "severity_family", "missing_mechanism", "world_structure"):
            assert levels[name].dtype == object
        elif name in INTEGER_KNOBS or name in SPEC_COUNTS:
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
    assert not levels.loc[[0, 1, 2, 3, 4], list(KNOB_NAMES)].isna().any().any()


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_list_levels_rows_can_be_used_as_overrides(level):
    levels = list_levels()
    overrides = {name: levels.loc[level, name] for name in KNOB_NAMES}
    for other in (0, 1, 2, 3):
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
    low, high, low_open = ALL_INTERVALS[name]
    return st.floats(
        min_value=low, max_value=high, exclude_min=low_open, allow_nan=False, allow_infinity=False
    )


@st.composite
def weight_triples(draw):
    """Three non-negative floats with an exact-enough sum of 1."""
    a = draw(st.integers(0, 1000))
    b = draw(st.integers(0, 1000 - a))
    return (a / 1000, b / 1000, (1000 - a - b) / 1000)


def count(name):
    low, high = SPEC_COUNTS[name]
    return st.one_of(st.just(0), st.integers(low, high))


@st.composite
def valid_overrides(draw):
    order = draw(st.sampled_from([2, 3]))
    weights = draw(weight_triples())
    minimum = 1 if weights[2] > 0 else 0
    frailty = draw(interval("frailty_var"))
    # rho > -1 / (2 frailty_var) when frailty_var > 0 (spec §10.1). The presets have
    # frailty_var <= 0.3 and rho = 0, so either knob alone is always consistent.
    bound = -1.0 / (2.0 * frailty) if frailty > 0 else -math.inf
    rho = draw(st.floats(max(-1.0, bound), 1.0, exclude_min=bound >= -1.0, allow_nan=False))
    full = {
        **{name: draw(interval(name)) for name in ALL_INTERVALS},
        "frailty_var": frailty,
        "freq_sev_dependence": rho,
        "severity_family": draw(st.sampled_from(["gamma", "lognormal"])),
        "missing_mechanism": draw(st.sampled_from(["MCAR", "MAR", "MNAR"])),
        # Spec §14.2.1: "wide" needs interaction_order 2, the order of every preset, so a
        # "wide" drawn with order 2 is consistent with or without the order in the overrides.
        "world_structure": draw(st.sampled_from(["narrow", "wide"])) if order == 2 else "narrow",
        "weights": weights,
        "interaction_order": order,
        "n_interactions": draw(st.integers(minimum, MAX_INTERACTIONS[order])),
        "n_noise_features": draw(st.integers(0, MAX_NOISE_FEATURES)),
        **{name: draw(count(name)) for name in SPEC_COUNTS},
    }
    # A positive weight needs a positive count (spec §12.1).
    for weight, number in (
        ("vehicle_model_weight", "n_vehicle_models"),
        ("postcode_weight", "n_postcodes"),
    ):
        if full[number] == 0:
            full[weight] = 0.0
    assert set(full) == set(KNOB_NAMES)
    # Always keep the knobs of a joint constraint together.
    groups = [
        {"weights", "interaction_order", "n_interactions"},
        {"vehicle_model_weight", "n_vehicle_models"},
        {"postcode_weight", "n_postcodes"},
    ]
    joint = set().union(*groups)
    optional = sorted(set(full) - joint)
    chosen = draw(st.sets(st.sampled_from(optional)))
    for group in groups:
        if draw(st.booleans()):
            chosen |= group
    return {k: v for k, v in full.items() if k in chosen}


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
    name=st.sampled_from(sorted(ALL_INTERVALS)),
    value=st.floats(allow_nan=False, allow_infinity=False),
)
def test_real_knob_is_accepted_exactly_inside_its_interval(level, name, value):
    low, high, low_open = ALL_INTERVALS[name]
    inside = (low < value if low_open else low <= value) and value <= high
    if inside:
        assert getattr(resolve_knobs(level, with_companion(name, value)), name) == value
    else:
        with pytest.raises(ValueError, match=f"{name} must be in"):
            resolve_knobs(level, with_companion(name, value))


@given(
    level=st.sampled_from([0, 1, 2]),
    name=st.sampled_from(sorted(SPEC_COUNTS)),
    value=st.integers(-(10**6), 10**6),
)
def test_count_is_accepted_exactly_at_0_or_inside_its_range(level, name, value):
    low, high = SPEC_COUNTS[name]
    if value == 0 or low <= value <= high:
        assert getattr(resolve_knobs(level, {name: value}), name) == value
    else:
        with pytest.raises(ValueError, match=f"{name} must be 0 or an integer from {low}"):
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


# --- world_structure (v1.0, spec §14.2.1) ---------------------------------------------


@pytest.mark.parametrize("level", [0, 1, 2, 3, 4])
def test_world_structure_is_knob_30_and_narrow_at_every_level(level):
    assert KNOB_NAMES.index("world_structure") == 29  # the 30th knob, after the v0.4 knobs
    assert KNOB_NAMES[KNOB_NAMES.index("exposure_error_rate") + 1] == "world_structure"
    knobs = resolve_knobs(level)
    assert knobs.world_structure == "narrow"
    assert LEVELS[level].knobs.world_structure == "narrow"
    assert knobs.to_dict()["world_structure"] == "narrow"
    assert list(knobs.to_dict())[-1] == "world_structure"


def test_world_structure_constants():
    assert WORLD_STRUCTURES == ("narrow", "wide")
    assert frozenset({0, 1, 2, 3, 4}) == WIDE_LEVELS  # (prov.)
    assert {"WORLD_STRUCTURES", "WIDE_LEVELS"} <= set(config.__all__)
    assert dict(config._V10_DEFAULTS) == {"world_structure": "narrow"}
    assert config.FUTURE_KNOBS == {}


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_v10_presets_are_the_v04_presets_plus_narrow(level):
    data = resolve_knobs(level).to_dict()
    assert list(data)[:-1] == [name for name in KNOB_NAMES if name not in V10_KNOBS]
    assert data["world_structure"] == "narrow"
    wide = resolve_knobs(level, {"world_structure": "wide"}).to_dict()
    assert {name: value for name, value in wide.items() if name != "world_structure"} == {
        name: value for name, value in data.items() if name != "world_structure"
    }


@pytest.mark.parametrize("value", ["narrow", "wide", np.str_("wide"), np.str_("narrow")])
@pytest.mark.parametrize("level", [0, 1, 2, 3, 4])
def test_world_structure_accepts_the_two_names(level, value):
    knobs = resolve_knobs(level, {"world_structure": value})
    assert knobs.world_structure == value
    assert type(knobs.world_structure) is str  # a numpy.str_ is stored as a plain str
    assert type(knobs.to_dict()["world_structure"]) is str
    assert Knobs.from_dict(json.loads(json.dumps(knobs.to_dict()))) == knobs


@pytest.mark.parametrize("value", [1, 0.5, None, True, b"wide", ["wide"], np.array("wide")])
def test_world_structure_of_wrong_kind(value):
    with pytest.raises(TypeError) as info:
        resolve_knobs(2, {"world_structure": value})
    assert str(info.value) == (
        f"world_structure must be a str, 'narrow' or 'wide', got {value!r} ({type(value).__name__})"
    )


def test_world_structure_type_message_of_the_spec():
    with pytest.raises(TypeError) as info:
        resolve_knobs(0, {"world_structure": 1})
    assert str(info.value) == "world_structure must be a str, 'narrow' or 'wide', got 1 (int)"


@pytest.mark.parametrize(
    ("value", "closest"),
    [
        ("Wide", "wide"),  # case-sensitive: a wrong case is refused
        ("WIDE", "wide"),
        ("NARROW", "narrow"),
        ("Narrow", "narrow"),
        ("fixed", "wide"),  # spec §14.2.1
        ("wide ", "wide"),
        ("narow", "narrow"),
        (np.str_("Wide"), "wide"),
    ],
)
def test_unknown_world_structure_names_the_closest(value, closest):
    with pytest.raises(ValueError, match="world_structure must be") as info:
        resolve_knobs(2, {"world_structure": value})
    assert str(info.value) == (
        f"world_structure must be 'narrow' or 'wide', got {value!r} (did you mean {closest!r}?)"
    )


def test_world_structure_value_message_of_the_spec():
    with pytest.raises(ValueError, match="world_structure must be") as info:
        resolve_knobs(2, {"world_structure": "Wide"})
    assert str(info.value) == (
        "world_structure must be 'narrow' or 'wide', got 'Wide' (did you mean 'wide'?)"
    )


@pytest.mark.parametrize("level", [0, 1, 2, 3, 4])
def test_wide_requires_interaction_order_2(level):
    overrides = {"world_structure": "wide", "interaction_order": 3}
    with pytest.raises(ValueError, match="requires interaction_order 2") as info:
        resolve_knobs(level, overrides)
    assert str(info.value) == (
        "world_structure 'wide' requires interaction_order 2, got interaction_order = 3"
    )
    # The same check in Knobs itself, and "narrow" with order 3 stays valid.
    with pytest.raises(ValueError, match="requires interaction_order 2"):
        Knobs(**base(**overrides))
    assert resolve_knobs(level, {"interaction_order": 3}).world_structure == "narrow"
    assert resolve_knobs(level, {"world_structure": "wide"}).interaction_order == 2


def test_world_structure_is_checked_after_the_v04_knobs():
    # The coercion of world_structure follows the v0.4 loop (spec §14.2.1): an invalid rate
    # is reported first.
    with pytest.raises(ValueError, match="missing_rate must be in"):
        resolve_knobs(2, {"missing_rate": 0.7, "world_structure": "Wide"})


def test_wide_is_refused_outside_wide_levels(monkeypatch):
    monkeypatch.setattr(config, "WIDE_LEVELS", frozenset({0}))
    assert resolve_knobs(0, {"world_structure": "wide"}).world_structure == "wide"
    for level in (1, 2, 3, 4):
        assert resolve_knobs(level, {"world_structure": "narrow"}).world_structure == "narrow"
        with pytest.raises(ValueError, match="is not available at level") as info:
            resolve_knobs(level, {"world_structure": "wide"})
        expected = f"world_structure 'wide' is not available at level {level}; "
        assert str(info.value) == expected + "it is available at levels 0"
    monkeypatch.setattr(config, "WIDE_LEVELS", frozenset({1, 3}))
    with pytest.raises(ValueError, match=r"available at levels 1, 3$"):
        resolve_knobs(4, {"world_structure": "wide"})


def test_level_check_comes_after_the_cross_constraint(monkeypatch):
    monkeypatch.setattr(config, "WIDE_LEVELS", frozenset({0}))
    with pytest.raises(ValueError, match="requires interaction_order 2"):
        resolve_knobs(2, {"world_structure": "wide", "interaction_order": 3})


def test_list_levels_rows_with_wide_can_be_used_as_overrides():
    levels = list_levels()
    overrides = {name: levels.loc[2, name] for name in KNOB_NAMES} | {"world_structure": "wide"}
    assert resolve_knobs(2, overrides) == resolve_knobs(2, {"world_structure": "wide"})
