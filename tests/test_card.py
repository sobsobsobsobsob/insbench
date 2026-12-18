"""Tests of insbench.card.Card: content, strict deterministic JSON, rebuilding, schema 5."""

import copy
import dataclasses
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import insbench
from insbench import Card, Task, make_task
from insbench import card as card_module
from insbench._digest import compare_json_digest, json_digest
from insbench.card import DATA_LICENSE, DISCLAIMER, MIN_READABLE_SCHEMA, SCHEMA_VERSION
from insbench.config import COPY_ID_OFFSET, DEFECT_KNOBS, KNOB_NAMES
from insbench.corruption import ERROR_FORMS
from insbench.geography import postcode_table
from insbench.portfolio import (
    DESIGN_COLUMNS,
    FEATURE_RANGE,
    FEATURES,
    NUMERIC_FEATURES,
    feature_dag,
    linear_design,
)
from insbench.rng import KeyedSeed
from insbench.world import World

N = 2_000

HC_ACHIEVED = (
    "vehicle_models_with_policies",
    "vehicle_models_with_claims",
    "postcodes_with_policies",
    "postcodes_with_claims",
)
V03_ACHIEVED = (
    "n_claims",
    "total_exposure",
    "observed_frequency",
    "expected_frequency",
    "claim_share",
    "sd_log_lambda",
    "oracle_gini",
    "mean_exposure",
    "full_year_share",
    "total_amount",
    "observed_severity",
    "expected_severity",
    "observed_pure_premium",
    "expected_pure_premium",
    "sd_log_mu",
    "largest_claim_share",
    *HC_ACHIEVED,
)
DATE_ACHIEVED = ("first_start_date", "last_start_date", "by_start_year")
YEAR_KEYS = [
    "year",
    "n_policies",
    "total_exposure",
    "n_claims",
    "observed_frequency",
    "expected_frequency",
    "observed_severity",
    "expected_severity",
]


@pytest.fixture(scope="module")
def task() -> Task:
    return make_task(2, n_policies=N, dgp_seed=8, seed=9, overrides={"n_noise_features": 2})


@pytest.fixture(scope="module")
def card(task) -> Card:
    return task.card()


def _strict(token: str) -> float:
    raise AssertionError(f"the JSON holds the token {token}")


def test_card_describes_the_task(task, card):
    assert card.insbench_version == insbench.__version__
    assert card.numpy_version == np.__version__
    assert (card.level, card.n_policies, card.dgp_seed, card.seed) == (2, N, 8, 9)
    assert card.knobs == task.knobs
    assert card.feature_dag == json.loads(json.dumps(feature_dag(task._world.knobs)))
    assert card.feature_dag == json.loads(json.dumps(feature_dag()))  # no hc column here
    assert card.world == json.loads(json.dumps(task._world.to_dict()))
    assert card.data_license == DATA_LICENSE == "CC0-1.0"
    assert card.disclaimer == DISCLAIMER
    assert "must not be used to set real premiums" in card.disclaimer
    # The keys of the fields, corruption (the last field) after world (spec §13.11).
    names = [field.name for field in dataclasses.fields(Card)]
    assert names[-1] == "corruption"
    assert list(card.to_dict()) == [*names[:10], "corruption", *names[10:-1]]
    assert list(card.to_dict())[9:12] == ["world", "corruption", "calibration"]
    assert list(json.loads(card.to_json())) == list(card.to_dict())


def test_card_carries_its_schema_version_first(card):
    assert card.schema_version == SCHEMA_VERSION == 5  # spec §14.10.6, D-178
    assert MIN_READABLE_SCHEMA == 4
    assert next(iter(card.to_dict())) == "schema_version"
    assert card.to_json().startswith('{\n  "schema_version": 5,\n')
    assert json.loads(card.to_json(indent=None))["schema_version"] == 5
    assert "card schema version 5" in str(card)
    assert len(card.knobs) == 30  # 24 of v0.3, five of v0.4, world_structure (spec §14.2.1)
    assert list(card.knobs) == list(KNOB_NAMES)
    assert list(card.world["knobs"])[-1] == "world_structure"
    data = card.to_dict()
    del data["schema_version"]
    with pytest.raises(ValueError, match="missing keys: schema_version"):
        Card.from_dict(data)
    # The constructor fills it in; Task.card passes the other fields by keyword.
    assert Card(**data) == card


def test_world_section_holds_the_parameters(card):
    world = card.world
    for key in ("dgp_seed", "n_ref", "knobs", "sd_eta", "beta_0", "components", "reference"):
        assert key in world, key
    # Spec §12.11: the five components in combine order; the hc ones are None at level 2.
    assert list(world["components"]) == ["lin", "nonlin", "inter", "vehicle_model", "postcode"]
    assert world["components"]["vehicle_model"] is None
    assert world["components"]["postcode"] is None
    shares = world["reference"]["shares"]
    assert list(shares) == ["linear", "nonlinear", "vehicle_model", "postcode", "interaction"]
    # A level-2 world: the three base shares are proper fractions and the two shares of the
    # absent hc components exactly 0.0 (spec §12.6; they sum to 1 by definition).
    assert shares["vehicle_model"] == shares["postcode"] == 0.0
    base = [shares[name] for name in ("linear", "nonlinear", "interaction")]
    assert all(0.0 < value < 1.0 for value in base), shares
    inter = world["components"]["inter"]
    assert list(inter) == ["order", "terms", "numeric", "fit", "mean", "sd", "condition"]
    assert list(inter["fit"]) == ["linear", "splines"]
    # The additive fit of inter uses only the features of its terms: no slope on any t_j.
    assert all(inter["fit"]["linear"][name] == 0.0 for name in world["reference"]["main_effects"])
    assert set(world["reference"]["main_effects"]) == {
        "driver_age",
        "licence_years",
        "bonus_malus",
        "vehicle_age",
        "vehicle_power",
        "density",
    }
    assert all(world["components"][name] is not None for name in ("lin", "nonlin", "inter"))
    assert list(world["linear_coefficients"]) == list(DESIGN_COLUMNS)


def test_world_section_holds_the_severity(task, card):
    # Spec §10.6: world["severity"] = SeverityWorld.to_dict().
    severity = card.world["severity"]
    assert severity == json.loads(json.dumps(task._world.severity.to_dict()))
    for key in (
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
    ):
        assert key in severity, key
    assert all(severity["components"][name]["target"] == "severity" for name in ("lin", "nonlin"))
    assert list(severity["components"]) == [
        "lin",
        "nonlin",
        "inter",
        "vehicle_model",
        "postcode",
    ]
    assert severity["components"]["vehicle_model"] is severity["components"]["postcode"] is None
    assert list(severity["reference"]["shares"]) == list(card.world["reference"]["shares"])
    assert severity["tail_threshold"] is None  # no tail at level 2's defaults
    assert list(severity["linear_coefficients"]) == list(DESIGN_COLUMNS)
    assert severity["reference"]["mean_mu_weighted"] == pytest.approx(2000.0, rel=1e-12)


def test_calibration_targets_and_achieved(task, card):
    targets = card.calibration["targets"]
    assert list(targets.items()) == [
        ("frequency", task.knobs["target_freq"]),
        ("sd_log_lambda", task.knobs["signal_strength"]),
        ("full_year_share", task.knobs["full_year_share"]),
        ("severity", task.knobs["target_sev"]),
        ("sd_log_mu", task.knobs["sev_signal_strength"]),
    ]
    achieved = card.calibration["achieved"]
    # The v0.2 keys, then the four statistics of the hc columns (spec §12.11), then the date
    # statistics of spec §12.9, then those of the observed records (spec §13.11), None without
    # data defects.
    assert list(achieved) == [*V03_ACHIEVED, *DATE_ACHIEVED, "observed"]
    assert achieved["observed"] is None
    assert card.corruption is None
    assert list(achieved)[: len(V03_ACHIEVED)] == [
        "n_claims",
        "total_exposure",
        "observed_frequency",
        "expected_frequency",
        "claim_share",
        "sd_log_lambda",
        "oracle_gini",
        "mean_exposure",
        "full_year_share",
        "total_amount",
        "observed_severity",
        "expected_severity",
        "observed_pure_premium",
        "expected_pure_premium",
        "sd_log_mu",
        "largest_claim_share",
        *HC_ACHIEVED,
    ]
    assert type(achieved["n_claims"]) is int
    assert all(type(achieved[key]) is float for key in V03_ACHIEVED[1:16])
    # No vehicle_model or postcode column at level 2's preset.
    assert all(achieved[key] is None for key in HC_ACHIEVED)
    assert 0.0 < achieved["oracle_gini"] < 1.0
    # Sanity bounds only: the exact values are checked against direct computation in
    # test_task.py. expected_severity and sd_log_mu are truth statistics of the 2,000
    # policies (they do not depend on the claims); over sample seeds 100-139 of this world
    # their relative deviations from the targets have sd 2.0 % and 1.8 %, so 0.08 is 4 SE.
    assert achieved["expected_frequency"] == pytest.approx(targets["frequency"], rel=0.1)
    assert achieved["expected_severity"] == pytest.approx(targets["severity"], rel=0.08)
    assert achieved["sd_log_mu"] == pytest.approx(targets["sd_log_mu"], rel=0.08)


def test_calibration_date_statistics(task, card):
    # Spec §12.9: the first and last start date (ISO strings) and five entries by start year
    # whose sums add up to the portfolio-wide statistics. test_drift_task.py checks every
    # value against an independent computation.
    achieved = card.calibration["achieved"]
    start = task.data.start_date
    assert achieved["first_start_date"] == str(start.min())
    assert achieved["last_start_date"] == str(start.max())
    rows = achieved["by_start_year"]
    assert [row["year"] for row in rows] == [2021, 2022, 2023, 2024, 2025]
    assert all(list(row) == YEAR_KEYS for row in rows)
    assert sum(row["n_policies"] for row in rows) == task.n_policies
    assert sum(row["n_claims"] for row in rows) == achieved["n_claims"]
    total = sum(row["total_exposure"] for row in rows)
    assert total == pytest.approx(achieved["total_exposure"], rel=1e-12)
    expected = sum(row["expected_frequency"] * row["total_exposure"] for row in rows)
    assert expected / total == pytest.approx(achieved["expected_frequency"], rel=1e-12)
    assert all(type(row[key]) is float for row in rows for key in YEAR_KEYS[4:])


def test_world_section_holds_the_timeline(task, card):
    # Spec §12.8: the calendar, no drift world at concept_drift 0, and the inflation.
    timeline = card.world["timeline"]
    assert timeline == {
        "origin": "2021-01-01",
        "start_days": 1826,
        "year_days": 365,
        "horizon_years": 6.0,
        "concept_drift": None,
        "inflation": {"rate": 0.0, "log_rate": 0.0},
    }
    assert timeline == json.loads(json.dumps(task._world.timeline.to_dict()))


def test_linear_coefficients(task, card):
    coefficients = card.linear_coefficients
    assert list(coefficients) == list(DESIGN_COLUMNS)
    assert np.array_equal(np.array(list(coefficients.values())), task._world.linear_coefficients())
    coefficients["intercept"] = 99.0
    assert card.linear_coefficients["intercept"] != 99.0
    severity = card.severity_linear_coefficients
    assert list(severity) == list(DESIGN_COLUMNS)
    assert np.array_equal(
        np.array(list(severity.values())), task._world.severity.linear_coefficients()
    )
    assert all(type(value) is float for value in severity.values())
    severity["intercept"] = 99.0
    assert card.severity_linear_coefficients["intercept"] != 99.0


def test_linear_coefficients_refuse_a_world_without_them(card):
    data = card.to_dict()
    del data["world"]["severity"]["linear_coefficients"]
    with pytest.raises(ValueError, match="has no linear_coefficients for the severity"):
        _ = Card(**data).severity_linear_coefficients
    del data["world"]["severity"]
    with pytest.raises(ValueError, match="has no linear_coefficients for the severity"):
        _ = Card(**data).severity_linear_coefficients
    del data["world"]["linear_coefficients"]
    with pytest.raises(ValueError, match="has no linear_coefficients for the frequency"):
        _ = Card(**data).linear_coefficients


def test_level_0_truth_is_log_linear_in_the_card_coefficients():
    task = make_task(0, n_policies=N, dgp_seed=8, seed=9, overrides={"freq_sev_dependence": 0.5})
    card = task.card()
    design, _ = linear_design(task.data.X)
    truth = task.truth(task.data)
    coefficients = np.array(list(card.linear_coefficients.values()))
    log_lam = np.log(truth["lambda_true"].to_numpy())
    assert np.allclose(design.dot(coefficients), log_lam, rtol=0.0, atol=1e-10)
    # The severity too, with the dependence factor 1 + rho * phi in the intercept.
    severity = np.array(list(card.severity_linear_coefficients.values()))
    log_mu = np.log(truth["mu_true"].to_numpy())
    assert np.allclose(design.dot(severity), log_mu, rtol=0.0, atol=1e-10)


def test_json_is_strict_ascii_and_round_trips_exactly(card):
    text = card.to_json()
    assert text.isascii()
    assert "NaN" not in text
    assert "Infinity" not in text
    json.loads(text, parse_constant=_strict)
    again = Card.from_json(text)
    assert again == card
    assert again.to_json() == text
    assert Card.from_json(text.encode()) == card
    assert Card.from_json(card.to_json(indent=None)) == card
    assert "\n" not in card.to_json(indent=None)
    assert Card.from_dict(card.to_dict()) == card


def test_json_is_deterministic(task, card):
    assert task.card().to_json() == card.to_json()
    same = make_task(2, n_policies=N, dgp_seed=8, seed=9, overrides={"n_noise_features": 2})
    assert same.card().to_json() == card.to_json()


def test_world_is_rebuilt_from_the_card_alone(task, card):
    loaded = Card.from_json(card.to_json())
    world = World.from_dict(loaded.world)
    truth = task.truth(task.data)
    assert np.array_equal(world.lambda_true(task.data.X), truth["lambda_true"].to_numpy())
    assert np.array_equal(world.mu_true(task.data.X), truth["mu_true"].to_numpy())
    assert np.array_equal(world.pp_true(task.data.X), truth["pp_true"].to_numpy())


def test_task_is_rebuilt_from_the_card(task, card):
    loaded = Card.from_json(card.to_json())
    rebuilt = make_task(
        loaded.level,
        n_policies=loaded.n_policies,
        dgp_seed=loaded.dgp_seed,
        seed=loaded.seed,
        overrides=loaded.knobs,
    )
    assert rebuilt.data == task.data
    assert rebuilt.truth(rebuilt.data).equals(task.truth(task.data))
    assert rebuilt.card() == card


def test_card_is_frozen_and_independent(card):
    with pytest.raises(dataclasses.FrozenInstanceError):
        card.level = 1  # type: ignore[misc]
    data = card.to_dict()
    data["knobs"]["target_freq"] = 1.0
    data["world"]["beta_0"] = 0.0
    assert card.knobs["target_freq"] == 0.1
    assert card.world["beta_0"] != 0.0
    with pytest.raises(TypeError):
        hash(card)
    assert card.__eq__(card.to_dict()) is NotImplemented


def test_inputs_are_copied_into_plain_values(card):
    data = card.to_dict()
    data["calibration"] = {"achieved": {"n": np.int64(3), "x": np.float32(0.5), "t": (1, 2)}}
    data["feature_dag"] = {"flag": np.bool_(True)}
    made = Card(**data)
    assert made.calibration == {"achieved": {"n": 3, "x": 0.5, "t": [1, 2]}}
    assert type(made.calibration["achieved"]["n"]) is int
    assert made.feature_dag == {"flag": True}
    data["calibration"]["achieved"]["n"] = 4
    assert made.calibration["achieved"]["n"] == 3


def test_large_seeds_survive_json(card):
    data = card.to_dict()
    data["seed"] = 2**128 - 1
    big = Card(**data)
    assert Card.from_json(big.to_json()).seed == 2**128 - 1


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        ({"insbench_version": 1}, TypeError, "insbench_version must be a str"),
        ({"numpy_version": ""}, ValueError, "numpy_version must not be empty"),
        ({"level": -1}, ValueError, "level must be at least 0"),
        ({"level": True}, TypeError, "level must be an int"),
        ({"n_policies": 0}, ValueError, "n_policies must be at least 1"),
        ({"seed": -1}, ValueError, "seed must be in"),
        ({"dgp_seed": 1.5}, TypeError, "dgp_seed must be an int"),
        ({"knobs": [1, 2]}, TypeError, "knobs must be a mapping"),
        ({"calibration": {"x": math.nan}}, ValueError, r"calibration\['x'\] is nan"),
        ({"calibration": {"x": [1.0, math.inf]}}, ValueError, "finite numbers only"),
        ({"calibration": {1: 2}}, TypeError, "the keys of a card are strings"),
        ({"feature_dag": {"x": {1, 2}}}, TypeError, "a card holds only dicts"),
        ({"feature_dag": {"x": np.zeros(2)}}, TypeError, "ndarray"),
        ({"knobs": {"target_freq": 0.2}}, ValueError, "world\\['knobs'\\] differs from knobs"),
        ({"dgp_seed": 0}, ValueError, "world\\['dgp_seed'\\] differs from dgp_seed"),
        (
            {"schema_version": 1},
            ValueError,
            "schema_version 1; this version of insbench reads schema_version 4 to 5. Version 1 "
            "is the frequency-only layout of insbench 0.1",
        ),
        (
            {"schema_version": 2},
            ValueError,
            "schema_version 2; this version of insbench reads schema_version 4 to 5. Version 2 "
            "is the layout of insbench 0.2",
        ),
        (
            {"schema_version": 3},
            ValueError,
            "schema_version 3; this version of insbench reads schema_version 4 to 5. Version 3 "
            "is the layout of insbench 0.3",
        ),
        (
            {"schema_version": 4},
            ValueError,
            "schema_version 4; construct it with Card.from_dict or Card.from_json",
        ),
        ({"schema_version": 6}, ValueError, "written by a newer insbench"),
        ({"schema_version": 0}, ValueError, "schema_version must be at least 1"),
        ({"schema_version": "1"}, TypeError, "schema_version must be an int"),
        ({"schema_version": True}, TypeError, "schema_version must be an int"),
    ],
)
def test_invalid_cards_are_rejected(card, change, error, message):
    data = card.to_dict()
    data.update(change)
    with pytest.raises(error, match=message):
        Card(**data)


def test_from_dict_and_from_json_reject_bad_input(card):
    data = card.to_dict()
    with pytest.raises(TypeError, match="a card must be a mapping"):
        Card.from_dict([1, 2])  # type: ignore[arg-type]
    del data["seed"]
    data["colour"] = "red"
    with pytest.raises(ValueError, match="missing keys: seed; unexpected keys: colour"):
        Card.from_dict(data)
    with pytest.raises(TypeError, match="text must be a str or bytes"):
        Card.from_json(1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be an object, got list"):
        Card.from_json("[1, 2]")
    text = card.to_json().replace('"beta_0": ', '"beta_0": NaN, "unused": ', 1)
    with pytest.raises(ValueError, match="not strict JSON: it contains the token NaN"):
        Card.from_json(text)
    with pytest.raises(json.JSONDecodeError, match="Expecting property name"):
        Card.from_json("{not json")


def test_repr_and_str(card):
    assert repr(card).startswith("Card(level=2, n_policies=2000, dgp_seed=8, seed=9, ")
    text = str(card)
    assert text.isascii()
    assert "data licence: CC0-1.0" in text
    assert text.endswith(DISCLAIMER)
    assert "n_noise_features = 2" in text
    assert "severity_family = 'gamma'" in text
    assert "\n  severity = 2000\n" in text  # a target
    severity = card.calibration["achieved"]["observed_severity"]
    assert f"\n  observed_severity = {severity:.6g}\n" in text
    # The statistics by start year: one line per year, after a heading.
    first = card.calibration["achieved"]["first_start_date"]
    assert f"\n  first_start_date = '{first}'\n" in text
    lines = text.split("\n  by_start_year:\n", 1)[1].splitlines()
    rows = card.calibration["achieved"]["by_start_year"]
    for line, row in zip(lines, rows, strict=False):
        assert line.startswith(f"    year = {row['year']}, n_policies = {row['n_policies']}, ")
        assert f"expected_frequency = {row['expected_frequency']:.6g}" in line
    # Without data defects: no corruption section, and the observed statistics are n/a.
    assert lines[len(rows) :] == ["  observed = n/a", "data licence: CC0-1.0", DISCLAIMER]
    assert "\ncorruption:" not in text


def test_a_schema_1_card_is_rejected_with_a_clear_message(card):
    # A version-1 card (insbench 0.1) has neither the severity knobs nor world["severity"]; it
    # is refused on its version before any other key is looked at.
    old = card.to_dict()
    old["schema_version"] = 1
    for name in ("target_sev", "sev_signal_strength", "severity_family", "tail_prob"):
        del old["knobs"][name]
        del old["world"]["knobs"][name]
    del old["world"]["severity"]
    message = r"schema_version 1; .* regenerate the card with this version of insbench"
    with pytest.raises(ValueError, match=message):
        Card.from_dict(old)
    with pytest.raises(ValueError, match=message):
        Card.from_json(json.dumps(old))


def test_a_schema_2_card_is_rejected_with_a_clear_message(card):
    # A version-2 card (insbench 0.2) has 16 knobs, three components and three shares; it is
    # refused on its version before any other key is looked at (spec §12.11).
    old = card.to_dict()
    old["schema_version"] = 2
    for name in list(old["knobs"])[16:]:
        del old["knobs"][name]
        del old["world"]["knobs"][name]
    for part in (old["world"], old["world"]["severity"]):
        del part["components"]["vehicle_model"]
        del part["components"]["postcode"]
        del part["reference"]["shares"]["vehicle_model"]
        del part["reference"]["shares"]["postcode"]
    for name in (*HC_ACHIEVED, *DATE_ACHIEVED):
        del old["calibration"]["achieved"][name]
    del old["world"]["timeline"]
    message = (
        r"schema_version 2; this version of insbench reads schema_version 4 to 5\. Version 2 is "
        r"the layout of insbench 0\.2 .* regenerate the card with this version of insbench: "
        r"make_task with the card's level, n_policies, dgp_seed, seed and knobs, then "
        r"Task\.card\(\)"
    )
    with pytest.raises(ValueError, match=message):
        Card.from_dict(old)
    with pytest.raises(ValueError, match=message):
        Card.from_json(json.dumps(old))
    # A card without the version is refused too (D-060).
    del old["schema_version"]
    with pytest.raises(ValueError, match="missing keys: schema_version"):
        Card.from_json(json.dumps(old))


def test_a_card_without_claims_round_trips_with_nulls():
    task = make_task(0, n_policies=5, dgp_seed=5, seed=0)
    assert int(task.data.claim_count.sum()) == 0
    card = task.card()
    achieved = card.calibration["achieved"]
    assert achieved["observed_severity"] is None
    assert achieved["largest_claim_share"] is None
    text = card.to_json()
    json.loads(text, parse_constant=_strict)
    assert '"observed_severity": null' in text
    assert '"largest_claim_share": null' in text
    assert Card.from_json(text) == card
    assert Card.from_json(text).to_json() == text
    assert "\n  observed_severity = n/a\n" in str(card)
    assert "\n  largest_claim_share = n/a\n" in str(card)


# --- schema 4: data defects (spec §13.11) ------------------------------------------------

DEFECTS = {
    "missing_rate": 0.2,
    "missing_mechanism": "MAR",
    "error_rate": 0.3,
    "duplicate_rate": 0.2,
    "exposure_error_rate": 0.3,
}
DEFECT_OPTIONS = {"n_policies": 3_000, "dgp_seed": 11, "seed": 12}
NO_DEFECTS = dict.fromkeys(DEFECT_KNOBS, 0.0)
V04_KNOBS = ("missing_rate", "missing_mechanism", "error_rate", "duplicate_rate")
OBSERVED_KEYS = ["n_rows", "n_copies", "missing", "errors", "exposure", "recorded_frequency"]
CORRUPTION_KEYS = ["order", "errors", "exposure", "missing", "duplicates", "evaluation"]


@pytest.fixture(scope="module")
def defect_task() -> Task:
    # Level 3 has both hc columns; two noise features add the auxiliary block.
    overrides = {**DEFECTS, "n_noise_features": 2}
    return make_task(3, **DEFECT_OPTIONS, overrides=overrides)


@pytest.fixture(scope="module")
def defect_card(defect_task) -> Card:
    return defect_task.card()


@pytest.fixture(scope="module")
def twin_card() -> Card:
    # The same make_task call with every defect knob at 0 (missing_mechanism kept).
    overrides = {**DEFECTS, **NO_DEFECTS, "n_noise_features": 2}
    return make_task(3, **DEFECT_OPTIONS, overrides=overrides).card()


def _originals(task):
    """The observed original records of a defect task and the clean data, row-aligned."""
    data = task.data
    original = data.policy_id < COPY_ID_OFFSET
    observed = data.X[original].reset_index(drop=True)
    clean = task.clean_data(data)
    assert np.array_equal(data.policy_id[original], clean.policy_id)
    return observed, clean, original


def test_corruption_is_the_last_keyword_only_field(card):
    field = dataclasses.fields(Card)[-1]
    assert (field.name, field.kw_only, field.default) == ("corruption", True, None)
    data = card.to_dict()
    del data["corruption"]
    assert Card(**data) == card  # the default None
    positional = [data[field.name] for field in dataclasses.fields(Card) if not field.kw_only]
    assert len(positional) == 12
    assert Card(*positional) == card
    with pytest.raises(TypeError, match="positional argument"):
        Card(*positional, None)  # type: ignore[misc]


@pytest.mark.parametrize("level", [0, 1, 2, 3, 4])
def test_schema_5_round_trip_at_every_level(level):
    task = make_task(level, n_policies=1_500, dgp_seed=3, seed=4)
    card = task.card()
    assert card.schema_version == 5
    assert len(card.knobs) == 30
    # Levels 0-3 have no data defects; the level-4 preset has all four (spec §13.10).
    assert (card.corruption is None) == (level < 4)
    assert (card.calibration["achieved"]["observed"] is None) == (level < 4)
    text = card.to_json()
    data = json.loads(text, parse_constant=_strict)  # strict: no NaN or Infinity
    assert list(data) == list(card.to_dict())
    assert list(data)[9:12] == ["world", "corruption", "calibration"]
    again = Card.from_json(text)
    assert again == card
    assert again.to_json() == text
    assert Card.from_dict(card.to_dict()) == card
    assert Card.from_dict(data) == card
    assert task.card().to_json() == text  # deterministic


def test_corruption_describes_the_observation_model(defect_task, defect_card):
    corruption = defect_card.corruption
    columns = list(defect_task.data.X.columns)
    assert list(corruption) == CORRUPTION_KEYS
    assert corruption["order"] == ["errors", "exposure", "missing", "duplicates"]
    errors = corruption["errors"]
    eligible = [*FEATURES[:8], "density", "vehicle_model", "postcode"]  # spec §13.4, X order
    assert list(errors) == [
        "rate",
        "unit",
        "columns",
        "forms",
        "shares",
        "defaults",
        "sentinels",
        "density_divisor",
        "definition",
        "streams",
    ]
    assert (errors["rate"], errors["unit"], errors["shares"]) == (0.3, "eligible cell", "equal")
    assert errors["columns"] == eligible == [name for name in columns if name in eligible]
    assert errors["forms"] == {name: list(ERROR_FORMS[name]) for name in eligible}
    assert errors["forms"]["vehicle_age"] == ["substitution", "default", "sentinel"]
    assert errors["defaults"] == {"bonus_malus": 100, "vehicle_age": 0}
    assert errors["sentinels"] == {"driver_age": 99, "vehicle_age": 99}
    assert errors["density_divisor"] == 100
    assert errors["streams"] == {name: f"corruption/errors/{name}" for name in eligible}
    assert "substitution" in errors["definition"]
    assert "wrong_level" in errors["definition"]
    assert corruption["exposure"] == {
        "rate": 0.3,
        "forms": ["full_term", "overlap"],
        "shares": "equal",
        "definition": (
            "full_term: recorded days 365; overlap: recorded days D + O, "
            "O = 1 + min(82, floor(83 w))"
        ),
        "stream": "corruption/exposure",
    }
    missing = corruption["missing"]
    assert list(missing) == [
        "rate",
        "mechanism",
        "always_observed",
        "blocks",
        "mar_terms",
        "mnar_weight",
        "dtypes",
        "definition",
    ]
    assert (missing["rate"], missing["mechanism"]) == (0.2, "MAR")
    assert missing["always_observed"] == ["driver_age", "region"]
    assert missing["mnar_weight"] == 0.8
    aux = ["aux_01", "aux_02"]
    assert missing["blocks"] == [
        {
            "name": name,
            "columns": block_columns,
            "stream": f"corruption/missing/{name}",
            "mnar_driver": driver,
            "mnar_direction": direction,
        }
        for name, block_columns, driver, direction in (
            ("licence", ["licence_years"], "licence_years", -1),
            ("history", ["bonus_malus"], "bonus_malus", 1),
            (
                "vehicle",
                ["vehicle_age", "vehicle_power", "vehicle_brand", "fuel", "vehicle_model"],
                "vehicle_age",
                -1,
            ),
            ("location", ["density", "area", "postcode"], "area", -1),
            ("auxiliary", aux, None, None),
        )
    ]
    assert [term["variable"] for term in missing["mar_terms"]] == [
        "driver_age",
        "region",
        "start_day",
    ]
    assert sum(term["weight"] for term in missing["mar_terms"]) == pytest.approx(1.0, abs=1e-15)
    assert missing["mar_terms"][1]["order"][:3] == ["R05", "R13", "R01"]
    # dtypes: every eligible column (all but the anchors), the schema of the observed X.
    X = defect_task.data.X  # noqa: N806
    anchors = missing["always_observed"]
    assert list(missing["dtypes"]) == [name for name in columns if name not in anchors]
    for name, dtype in missing["dtypes"].items():
        categorical = isinstance(X[name].dtype, pd.CategoricalDtype)
        assert dtype == ("category" if categorical else "float64"), name
        assert categorical or X[name].dtype == np.float64, name
    assert corruption["duplicates"] == {
        "rate": 0.2,
        "copies_max": 1,
        "id_offset": 1_000_000_000,
        "placement": "right after the original record",
        "claims": "none: claim_count 0",
        "stream": "corruption/duplicates",
    }
    assert corruption["evaluation"] == (
        "truth, evaluation and ceilings use the clean data; test parts hold original records only"
    )


def test_observed_statistics_agree_with_the_observed_data(defect_task, defect_card):
    # Spec §13.11, recomputed from task.data and task.clean_data (the clean values), not from
    # the counts of the observation layer.
    observed = defect_card.calibration["achieved"]["observed"]
    assert list(defect_card.calibration["achieved"])[-1] == "observed"
    assert list(observed) == OBSERVED_KEYS
    data = defect_task.data
    X, clean, original = _originals(defect_task)  # noqa: N806
    n = defect_task.n_policies
    assert observed["n_rows"] == len(data)
    assert observed["n_copies"] == int(np.count_nonzero(~original)) > 0
    # Missing values: X.isna() is the mask (spec §13.3); the anchors are never missing.
    eligible = [name for name in X.columns if name not in ("driver_age", "region")]
    mask = X[eligible].isna()
    assert not X[["driver_age", "region"]].isna().any().any()
    assert observed["missing"] == {
        "cell_share": int(mask.to_numpy().sum()) / (n * len(eligible)),
        "row_share": int(mask.any(axis=1).sum()) / n,
        "by_column": {name: int(mask[name].sum()) / n for name in eligible},
    }
    # Input errors: the cells of the originals whose observed value is not missing and differs
    # from the clean value, by column; the sentinels are the only values 99.
    errors = observed["errors"]
    changed = {}
    for name, forms in errors["changed_cells"].items():
        assert list(forms) == list(ERROR_FORMS[name])
        if isinstance(X[name].dtype, pd.CategoricalDtype):
            differs = X[name].astype(object).to_numpy() != clean.X[name].astype(object).to_numpy()
        else:
            differs = X[name].to_numpy() != clean.X[name].to_numpy()
        changed[name] = int(np.count_nonzero(differs & X[name].notna().to_numpy()))
        assert sum(forms.values()) == changed[name], name
    assert list(changed) == [*FEATURES[:8], "density", "vehicle_model", "postcode"]
    assert all(count > 0 for count in changed.values()), changed
    assert errors["changed_cells"]["driver_age"]["sentinel"] == int((X["driver_age"] == 99).sum())
    assert errors["changed_cells"]["vehicle_age"]["sentinel"] == int((X["vehicle_age"] == 99).sum())
    assert errors["out_of_range"] == {
        name: int(((X[name] < FEATURE_RANGE[name][0]) | (X[name] > FEATURE_RANGE[name][1])).sum())
        for name in NUMERIC_FEATURES
    }
    assert errors["out_of_range"]["driver_age"] > 0
    # The inconsistencies of spec §13.4 on the observed originals, both cells observed (a NaN
    # comparison is False).
    area = np.searchsorted([50.0, 200.0, 500.0, 2_000.0, 10_000.0], X["density"], side="right")
    area_differs = X["area"].cat.codes.to_numpy() != area
    brand = X["vehicle_model"].astype(object).str.split("-").str[0]
    region = postcode_table(defect_task.knobs["n_postcodes"]).set_index("postcode")["region"]
    postcode_region = X["postcode"].astype(object).map(region.astype(object))
    assert errors["inconsistent"] == {
        "licence_above_age": int((X["licence_years"] > X["driver_age"] - 18).sum()),
        "area_vs_density": int(np.count_nonzero(area_differs & X["density"].notna().to_numpy())),
        "model_outside_brand": int(
            (brand.notna() & (brand != X["vehicle_brand"].astype(object))).sum()
        ),
        "postcode_outside_region": int(
            (postcode_region.notna() & (postcode_region != X["region"].astype(object))).sum()
        ),
    }
    assert all(count > 0 for count in errors["inconsistent"].values()), errors["inconsistent"]
    # Exposure artefacts: the originals whose recorded exposure differs from the clean one;
    # only an overlap records more than 365 days (spec §13.5).
    exposure = observed["exposure"]
    recorded = data.exposure[original]
    changed_exposure = recorded != clean.exposure
    assert exposure["full_term"] + exposure["overlap"] == int(np.count_nonzero(changed_exposure))
    assert exposure["overlap"] >= int(np.count_nonzero(recorded > 1.0)) > 0
    assert exposure["full_term"] > 0
    assert exposure["recorded_total_exposure"] == math.fsum(data.exposure)  # copies included
    assert observed["recorded_frequency"] == int(data.claim_count.sum()) / math.fsum(data.exposure)
    # Next to the clean observed_frequency: copies and artefacts only add exposure.
    achieved = defect_card.calibration["achieved"]
    assert observed["recorded_frequency"] < achieved["observed_frequency"]


def test_a_defect_card_keeps_the_clean_statistics(defect_card, twin_card):
    # Spec §13.11: feature_dag is the clean DAG, world does not depend on an observation knob,
    # and every key of achieved but observed is a statistic of the clean portfolio.
    assert defect_card.feature_dag == twin_card.feature_dag
    knobs, clean_knobs = defect_card.knobs, twin_card.knobs
    assert {name for name in knobs if knobs[name] != clean_knobs[name]} == set(DEFECT_KNOBS)
    world, clean_world = defect_card.to_dict()["world"], twin_card.to_dict()["world"]
    assert world.pop("knobs") == knobs
    assert clean_world.pop("knobs") == clean_knobs
    assert world == clean_world
    achieved = dict(defect_card.calibration["achieved"])
    clean = dict(twin_card.calibration["achieved"])
    assert achieved.pop("observed") is not None
    assert clean.pop("observed") is None
    assert achieved == clean
    assert defect_card.calibration["targets"] == twin_card.calibration["targets"]
    assert twin_card.corruption is None


@pytest.mark.parametrize("knob", DEFECT_KNOBS)
def test_each_defect_block_is_none_when_its_knob_is_0(knob):
    rate = 0.5 if knob == "missing_rate" else 0.3
    card = make_task(0, n_policies=600, dgp_seed=1, seed=2, overrides={knob: rate}).card()
    block = {
        "missing_rate": "missing",
        "error_rate": "errors",
        "duplicate_rate": "duplicates",
        "exposure_error_rate": "exposure",
    }[knob]
    corruption = card.corruption
    assert corruption is not None
    assert list(corruption) == CORRUPTION_KEYS
    assert [name for name in CORRUPTION_KEYS[1:5] if corruption[name] is not None] == [block]
    assert corruption[block]["rate"] == rate
    observed = card.calibration["achieved"]["observed"]
    assert list(observed) == OBSERVED_KEYS
    # The statistics of the other defects are None; duplicates have no sub-block of their own.
    present = [name for name in ("missing", "errors", "exposure") if observed[name] is not None]
    assert present == ([block] if block != "duplicates" else [])
    assert (observed["n_copies"] > 0) == (block == "duplicates")
    assert observed["n_rows"] == 600 + observed["n_copies"]
    assert Card.from_json(card.to_json()) == card


def test_task_is_rebuilt_from_a_defect_card(defect_task, defect_card):
    loaded = Card.from_json(defect_card.to_json())
    rebuilt = make_task(
        loaded.level,
        n_policies=loaded.n_policies,
        dgp_seed=loaded.dgp_seed,
        seed=loaded.seed,
        overrides=loaded.knobs,
    )
    assert rebuilt.data == defect_task.data  # the observed records too: they are sample-side
    assert rebuilt.card() == defect_card


def test_defect_card_json_is_strict(defect_card):
    text = defect_card.to_json()
    assert text.isascii()
    json.loads(text, parse_constant=_strict)
    assert Card.from_json(text) == defect_card
    assert Card.from_json(text).to_json() == text


def test_corruption_must_agree_with_the_defect_knobs(card, defect_card):
    data = defect_card.to_dict()
    data["corruption"] = None
    message = (
        "the card is inconsistent: corruption is None, but the defect knobs missing_rate, "
        "error_rate, duplicate_rate, exposure_error_rate of knobs are positive"
    )
    with pytest.raises(ValueError, match=message):
        Card(**data)
    with pytest.raises(ValueError, match="the card is inconsistent: corruption is None"):
        Card.from_json(json.dumps(data))
    for name in ("missing_rate", "error_rate", "exposure_error_rate"):
        data["knobs"][name] = data["world"]["knobs"][name] = 0.0
    with pytest.raises(ValueError, match="the defect knob duplicate_rate of knobs is positive"):
        Card(**data)
    data = card.to_dict()
    data["corruption"] = defect_card.corruption
    message = (
        "the card is inconsistent: corruption describes data defects, but every defect knob of "
        r"knobs \(missing_rate, error_rate, duplicate_rate, exposure_error_rate\) is 0"
    )
    with pytest.raises(ValueError, match=message):
        Card(**data)
    data = defect_card.to_dict()
    data["corruption"] = [1, 2]
    with pytest.raises(TypeError, match="corruption must be a mapping, got list"):
        Card(**data)
    data["corruption"] = {"order": [], "rate": math.nan}
    with pytest.raises(ValueError, match=r"corruption\['rate'\] is nan"):
        Card(**data)
    data["corruption"] = {"order": np.array([1])}
    with pytest.raises(TypeError, match="ndarray"):
        Card(**data)


def test_corruption_is_copied_into_plain_values(defect_card):
    data = defect_card.to_dict()
    data["corruption"]["errors"]["rate"] = np.float64(0.3)
    data["corruption"]["order"] = tuple(data["corruption"]["order"])
    made = Card(**data)
    assert made == defect_card
    assert type(made.corruption["errors"]["rate"]) is float
    data["corruption"]["errors"]["rate"] = 0.9
    assert made.corruption["errors"]["rate"] == 0.3
    copy = made.to_dict()
    copy["corruption"]["missing"]["rate"] = 0.9
    assert made.corruption["missing"]["rate"] == 0.2


def _old_card(card, version):
    """A card of an older layout: no corruption, no observed statistics, fewer knobs."""
    old = card.to_dict()
    old["schema_version"] = version
    del old["corruption"]
    del old["calibration"]["achieved"]["observed"]
    for name in (*V04_KNOBS, "exposure_error_rate", "world_structure"):
        del old["knobs"][name]
        del old["world"]["knobs"][name]
    return old


@pytest.mark.parametrize("version", [1, 2, 3])
def test_cards_of_schemas_1_to_3_are_refused_on_their_version(card, version):
    # Spec §13.11, D-060: an older card lacks the key corruption, yet it is refused with the
    # message that says how to regenerate it, not as "not a card".
    old = _old_card(card, version)
    message = (
        rf"the card has schema_version {version}; this version of insbench reads "
        rf"schema_version 4 to 5\. Version {version} is .* regenerate the card with this "
        r"version of insbench: make_task with the card's level, n_policies, dgp_seed, seed and "
        r"knobs, then Task\.card\(\)"
    )
    with pytest.raises(ValueError, match=message):
        Card.from_dict(old)
    with pytest.raises(ValueError, match=message):
        Card.from_json(json.dumps(old))
    with pytest.raises(ValueError, match=message):
        Card(**old)


def test_a_schema_3_card_names_its_layout(card):
    old = _old_card(card, 3)
    message = (
        r"Version 3 is the layout of insbench 0\.3 \(24 knobs, no data-quality knobs, no "
        r"corruption\); regenerate"
    )
    with pytest.raises(ValueError, match=message):
        Card.from_json(json.dumps(old))
    # The version is checked first, also before the type of the other keys; a card without
    # it is still not a card (D-060).
    for bad in ("x", True, 0):
        broken = {**_old_card(card, 4), "schema_version": bad}
        error = TypeError if isinstance(bad, str | bool) else ValueError
        with pytest.raises(error, match="schema_version must be"):
            Card.from_dict(broken)
    del old["schema_version"]
    with pytest.raises(ValueError, match="missing keys: schema_version, corruption"):
        Card.from_dict(old)


def test_from_dict_requires_the_corruption_key(card):
    data = card.to_dict()
    del data["corruption"]
    with pytest.raises(ValueError, match=r"not a card \(missing keys: corruption\)"):
        Card.from_dict(data)
    data["corruption"] = None
    data["defects"] = None
    with pytest.raises(ValueError, match=r"not a card \(unexpected keys: defects\)"):
        Card.from_dict(data)


def test_str_of_a_defect_card(defect_card):
    text = str(defect_card)
    assert text.isascii()
    # One line per defect with its rate, after the knobs.
    section = text.split("\ncorruption:\n", 1)[1].split("\ncalibration targets:\n", 1)[0]
    assert section.splitlines() == [
        "  errors: rate = 0.3",
        "  exposure: rate = 0.3",
        "  missing: rate = 0.2",
        "  duplicates: rate = 0.2",
    ]
    assert text.index("\n  exposure_error_rate = 0.3\n") < text.index("\ncorruption:\n")
    # observed: one indented line per key, a nested mapping on one line.
    observed = defect_card.calibration["achieved"]["observed"]
    lines = text.split("\n  observed:\n", 1)[1].splitlines()
    assert len(lines) == len(OBSERVED_KEYS) + 2  # then the licence and the disclaimer
    assert lines[0] == f"    n_rows = {observed['n_rows']}"
    assert lines[1] == f"    n_copies = {observed['n_copies']}"
    share = observed["missing"]["cell_share"]
    assert lines[2].startswith(f"    missing: cell_share = {share:.6g}, row_share = ")
    assert "by_column = {licence_years: " in lines[2]
    assert lines[3].startswith("    errors: changed_cells = {driver_age: {substitution: ")
    assert ", out_of_range = {driver_age: " in lines[3]
    assert lines[4].startswith("    exposure: full_term = ")
    assert lines[5] == f"    recorded_frequency = {observed['recorded_frequency']:.6g}"
    assert lines[6:] == ["data licence: CC0-1.0", DISCLAIMER]


# --- schema 5 (spec §14.10.6, D-178) -------------------------------------------------------

SCHEMA4_DIR = Path(__file__).parent / "golden" / "cards_schema4"
SCHEMA4_LEVELS = (0, 1, 2, 3, 4)
SCHEMA4_CALL = {"n_policies": 2_000, "dgp_seed": 0, "seed": 0}
"""The call of every fixture: ``make_task(level, **SCHEMA4_CALL).card().to_json() + "\\n"``,
written by the code of commit 9b877de (insbench 0.4.0.dev0) and never rewritten."""
VERSION_FIELDS = ("insbench_version", "numpy_version")
OLD_LAYOUTS = {
    1: (
        "the frequency-only layout of insbench 0.1 (no severity knobs, no world['severity'], "
        "no severity statistics)"
    ),
    2: (
        "the layout of insbench 0.2 (16 knobs, three components and three shares, no "
        "vehicle models, postcodes or dates)"
    ),
    3: "the layout of insbench 0.3 (24 knobs, no data-quality knobs, no corruption)",
}


def _schema4_text(level: int) -> str:
    return (SCHEMA4_DIR / f"schema4_l{level}_d0.json").read_text(encoding="utf-8")


def _exactly(message: str) -> str:
    return f"^{re.escape(message)}$"


def _plain_world(world: World) -> dict:
    return json.loads(json.dumps(world.to_dict()))


@pytest.fixture(scope="module", params=SCHEMA4_LEVELS, ids=lambda level: f"l{level}")
def schema4(request) -> tuple[int, str, Task]:
    """The level, the text of its schema-4 fixture and the task of the same call, built now."""
    level = request.param
    return level, _schema4_text(level), make_task(level, **SCHEMA4_CALL)


def test_the_upgrader_chain_covers_every_readable_version():
    assert (MIN_READABLE_SCHEMA, SCHEMA_VERSION) == (4, 5)
    assert dict(card_module._UPGRADERS) == {4: card_module._upgrade_4_to_5}
    assert set(card_module._UPGRADERS) == set(range(MIN_READABLE_SCHEMA, SCHEMA_VERSION))
    assert sorted(card_module._OLD_LAYOUTS) == [1, 2, 3]
    assert card_module._OLD_LAYOUTS == OLD_LAYOUTS


def test_schema_4_fixtures_were_written_by_insbench_0_4(schema4):
    level, text, _ = schema4
    raw = json.loads(text, parse_constant=_strict)
    assert text.endswith("}\n")
    assert raw["schema_version"] == 4
    assert raw["insbench_version"] == "0.4.0.dev0"
    assert (raw["level"], raw["n_policies"], raw["dgp_seed"], raw["seed"]) == (level, 2_000, 0, 0)
    assert list(raw["knobs"]) == list(KNOB_NAMES[:-1])  # the 29 knobs of schema 4
    assert raw["world"]["knobs"] == raw["knobs"]
    assert (raw["corruption"] is None) == (level < 4)  # level 4 has every data defect
    assert list(raw) == list(make_task(0, n_policies=5, dgp_seed=5, seed=0).card().to_dict())


def test_an_upgraded_schema_4_card_equals_the_card_of_the_same_task(schema4):
    # Spec §14.10.6: the fixture, read and upgraded, equals the card that this code writes for
    # the same call once the two version strings are copied from the fixture, compared by the
    # JSON digest (skeleton SHA-256 and float digest at rtol 1e-10), so on every platform.
    _, text, task = schema4
    upgraded = Card.from_json(text)
    assert upgraded.schema_version == 5
    assert Card.from_dict(json.loads(text)) == upgraded
    assert upgraded.insbench_version == "0.4.0.dev0"  # an upgrade keeps the provenance
    assert list(upgraded.knobs) == list(upgraded.world["knobs"]) == list(KNOB_NAMES)
    assert upgraded.knobs["world_structure"] == "narrow"
    current = task.card().to_dict()
    for name in VERSION_FIELDS:
        current[name] = getattr(upgraded, name)
    assert list(upgraded.to_dict()) == list(current)
    assert compare_json_digest(json_digest(current), json_digest(upgraded.to_dict())) == []
    assert Card.from_json(upgraded.to_json()) == upgraded


def test_a_world_rebuilt_from_an_upgraded_card_equals_the_current_world(schema4):
    _, text, task = schema4
    world = World.from_dict(Card.from_json(text).world)
    current = task._world
    assert world.knobs.world_structure == "narrow"
    digest = json_digest(_plain_world(world))
    assert compare_json_digest(json_digest(_plain_world(current)), digest) == []
    X = task.clean_data(task.data).X  # noqa: N806  (level 4: the clean features)
    for truth in ("lambda_true", "mu_true", "pp_true"):
        np.testing.assert_allclose(
            getattr(world, truth)(X), getattr(current, truth)(X), rtol=1e-10, atol=0.0
        )


def test_upgrade_4_to_5_is_pure_and_adds_exactly_the_knob():
    raw = json.loads(_schema4_text(4))
    before = copy.deepcopy(raw)
    out = card_module._upgrade_4_to_5(raw)
    assert raw == before
    assert list(out) == list(raw)
    assert out["schema_version"] == 5
    assert list(out["knobs"]) == list(out["world"]["knobs"]) == list(KNOB_NAMES)
    assert out["knobs"]["world_structure"] == out["world"]["knobs"]["world_structure"] == "narrow"
    # Nothing else changes: the versions, the seeds, the world, the corruption, the statistics.
    stripped = copy.deepcopy(out)
    del stripped["knobs"]["world_structure"], stripped["world"]["knobs"]["world_structure"]
    stripped["schema_version"] = 4
    assert stripped == raw
    # A deep copy: changing the result leaves the input alone.
    out["world"]["beta_0"] = 0.0
    out["calibration"]["achieved"]["n_claims"] = -1
    out["corruption"]["missing"]["rate"] = 0.9
    assert raw == before
    # Missing or malformed keys are left for the validation of Card.
    assert card_module._upgrade_4_to_5({"schema_version": 4}) == {"schema_version": 5}
    odd = {"schema_version": 4, "knobs": [1, 2], "world": {"knobs": None}}
    assert card_module._upgrade_4_to_5(odd) == {**odd, "schema_version": 5}
    with pytest.raises(TypeError, match="knobs must be a mapping, got list"):
        Card.from_dict({**before, "knobs": [1, 2]})
    partial = {**before}
    del partial["knobs"]
    with pytest.raises(ValueError, match=_exactly("not a card (missing keys: knobs)")):
        Card.from_dict(partial)


def test_a_schema_4_card_that_holds_the_knob_of_schema_5_is_refused():
    raw = json.loads(_schema4_text(0))
    raw["knobs"]["world_structure"] = "narrow"
    raw["world"]["knobs"]["world_structure"] = "narrow"
    message = (
        "the card has schema_version 4 but its knobs hold world_structure, a knob of "
        "schema_version 5"
    )
    with pytest.raises(ValueError, match=_exactly(message)):
        card_module._upgrade_4_to_5(raw)
    with pytest.raises(ValueError, match=_exactly(message)):
        Card.from_dict(raw)
    with pytest.raises(ValueError, match=_exactly(message)):
        Card.from_json(json.dumps(raw))
    # world["knobs"] is never overwritten: a contradiction there is reported by the validation.
    del raw["knobs"]["world_structure"]
    raw["world"]["knobs"]["world_structure"] = "wide"
    with pytest.raises(ValueError, match=r"world\['knobs'\] differs from knobs"):
        Card.from_dict(raw)


@pytest.mark.parametrize("version", [1, 2, 3, SCHEMA_VERSION + 1, SCHEMA_VERSION + 10])
def test_unreadable_versions_are_refused_by_every_reader(card, version):
    # Spec §14.10.6: schemas 1-3 and newer schemas, through from_dict, from_json and the
    # constructor; the version is read first, whatever the other keys.
    data = card.to_dict()
    data["schema_version"] = version
    readable = "this version of insbench reads schema_version 4 to 5"
    if version < MIN_READABLE_SCHEMA:
        message = (
            f"the card has schema_version {version}; {readable}. Version {version} is "
            f"{OLD_LAYOUTS[version]}; regenerate the card with this version of insbench: "
            "make_task with the card's level, n_policies, dgp_seed, seed and knobs, then "
            "Task.card()"
        )
    else:
        message = (
            f"the card has schema_version {version}; {readable}: the card was written by a "
            "newer insbench"
        )
    with pytest.raises(ValueError, match=_exactly(message)):
        Card.from_dict(data)
    with pytest.raises(ValueError, match=_exactly(message)):
        Card.from_json(json.dumps(data))
    with pytest.raises(ValueError, match=_exactly(message)):
        Card(**data)


def test_the_constructor_refuses_a_readable_older_version(card):
    message = (
        "the card has schema_version 4; construct it with Card.from_dict or Card.from_json, "
        "which upgrade it to schema_version 5"
    )
    raw = json.loads(_schema4_text(0))
    with pytest.raises(ValueError, match=_exactly(message)):
        Card(**raw)
    data = card.to_dict()
    data["schema_version"] = 4  # refused on its version, before the knobs are looked at
    with pytest.raises(ValueError, match=_exactly(message)):
        Card(**data)
    assert Card(**{**raw, **Card.from_dict(raw).to_dict()}) == Card.from_dict(raw)


def test_the_knobs_must_be_those_of_schema_5(card):
    # A schema-5 card is validated with the strict knob set of KNOB_NAMES; it is never upgraded.
    data = card.to_dict()
    for knobs in (data["knobs"], data["world"]["knobs"]):
        del knobs["world_structure"]
    message = "knobs must be the 30 knobs of schema_version 5 (missing: world_structure)"
    with pytest.raises(ValueError, match=_exactly(message)):
        Card.from_dict(data)
    with pytest.raises(ValueError, match=_exactly(message)):
        Card(**data)
    for knobs in (data["knobs"], data["world"]["knobs"]):
        knobs["world_structure"] = "narrow"
        knobs["colour"] = "red"
        del knobs["target_freq"]
    message = (
        "knobs must be the 30 knobs of schema_version 5 (missing: target_freq; unexpected: colour)"
    )
    with pytest.raises(ValueError, match=_exactly(message)):
        Card.from_json(json.dumps(data))


class _Seed(int):
    """A subclass of int: not a plain int."""


@pytest.mark.parametrize("name", ["dgp_seed", "seed"])
@pytest.mark.parametrize(
    "value",
    [True, np.int64(8), np.uint8(8), _Seed(8), KeyedSeed(8)],
    ids=["bool", "int64", "uint8", "int-subclass", "KeyedSeed"],
)
def test_a_seed_whose_type_is_not_int_is_refused(card, name, value):
    # D-178: type(seed) is int, so bool, numpy integers and every subclass are refused.
    data = card.to_dict()
    data[name] = value
    message = f"{name} must be an int, got {type(value).__name__}"
    with pytest.raises(TypeError, match=_exactly(message)):
        Card(**data)
    with pytest.raises(TypeError, match=_exactly(message)):
        Card.from_dict(data)


def test_dgp_seed_is_checked_before_seed(card):
    data = card.to_dict()
    data["dgp_seed"], data["seed"] = np.int64(8), True
    with pytest.raises(TypeError, match=_exactly("dgp_seed must be an int, got int64")):
        Card(**data)
    data["dgp_seed"] = 8
    with pytest.raises(TypeError, match=_exactly("seed must be an int, got bool")):
        Card(**data)
    data["seed"] = 9
    assert Card(**data) == card


def test_a_task_with_a_keyed_seed_has_no_card():
    # Spec §14.5.5, §14.10.6: the keyed sample seed of a hidden suite task reaches Card and is
    # refused, so no card of a hidden task can be written. Tuning worlds only.
    keyed = make_task(0, n_policies=200, dgp_seed=7, seed=KeyedSeed(11))
    with pytest.raises(TypeError, match=_exactly("seed must be an int, got KeyedSeed")):
        keyed.card()
    plain = make_task(0, n_policies=200, dgp_seed=7, seed=11).card()
    assert type(plain.seed) is int
    assert type(plain.dgp_seed) is int
    assert plain.seed == 11


def test_a_registered_upgrader_is_applied_exactly_once(monkeypatch, card):
    calls = []

    def counted(data):
        calls.append(data["schema_version"])
        return card_module._upgrade_4_to_5(data)

    monkeypatch.setattr(card_module, "_UPGRADERS", {4: counted})
    text = _schema4_text(0)
    upgraded = Card.from_json(text)
    assert calls == [4]
    assert Card.from_dict(json.loads(text)) == upgraded
    assert calls == [4, 4]
    assert Card.from_dict(card.to_dict()) == card  # a current card is not upgraded
    assert calls == [4, 4]


def test_the_upgrader_chain_applies_each_step_once_in_order(monkeypatch, card):
    # A synthetic schema 6 that adds nothing: a card of schema 4 passes 4 -> 5 -> 6.
    calls = []

    def step(version, upgrade):
        def run(data):
            assert data["schema_version"] == version
            calls.append(version)
            return upgrade(data)

        return run

    monkeypatch.setattr(card_module, "SCHEMA_VERSION", 6)
    monkeypatch.setattr(
        card_module,
        "_UPGRADERS",
        {
            4: step(4, card_module._upgrade_4_to_5),
            5: step(5, lambda data: {**data, "schema_version": 6}),
        },
    )
    old = Card.from_json(_schema4_text(0))
    assert calls == [4, 5]
    assert old.schema_version == 6
    calls.clear()
    assert Card.from_dict(card.to_dict()).schema_version == 6
    assert calls == [5]
    newer = {**card.to_dict(), "schema_version": 7}
    message = "reads schema_version 4 to 6: the card was written by a newer insbench"
    with pytest.raises(ValueError, match=re.escape(message)):
        Card.from_dict(newer)
    message = (
        "construct it with Card.from_dict or Card.from_json, which upgrade it to schema_version 6"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        Card(**card.to_dict())


def test_a_wide_card_round_trips_and_records_its_structure():
    # Spec §14.2.8: the card keys of the wide family, written only for a wide world.
    options = {"n_policies": 1_000, "dgp_seed": 3, "seed": 4}
    wide = make_task(2, **options, overrides={"world_structure": "wide"}).card()
    narrow = make_task(2, **options).card()
    assert (wide.schema_version, wide.knobs["world_structure"]) == (5, "wide")
    for part in (wide.world, wide.world["severity"]):
        components = part["components"]
        assert set(components["lin"]["wide"]) == {"active", "level_scale"}
        assert set(components["nonlin"]["wide"]) == {"candidate", "nonlinear_share", "anchors"}
        assert components["inter"]["pairs"] == "wide"
    for part in (narrow.world, narrow.world["severity"]):
        components = part["components"]
        assert "wide" not in components["lin"]
        assert "wide" not in components["nonlin"]
        assert "pairs" not in components["inter"]
    text = wide.to_json()
    assert Card.from_json(text) == wide
    assert Card.from_json(text).to_json() == text
    # A wide card claimed as schema 4 is refused: its knobs hold the knob of schema 5.
    with pytest.raises(ValueError, match="its knobs hold world_structure"):
        Card.from_dict({**wide.to_dict(), "schema_version": 4})
