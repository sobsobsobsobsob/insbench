"""Tests of insbench.card.Card: content, strict deterministic JSON, rebuilding."""

import dataclasses
import json
import math

import numpy as np
import pytest

import insbench
from insbench import Card, Task, make_task
from insbench.card import DATA_LICENSE, DISCLAIMER, SCHEMA_VERSION
from insbench.portfolio import DESIGN_COLUMNS, feature_dag, linear_design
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
    assert list(card.to_dict()) == [field.name for field in dataclasses.fields(Card)]


def test_card_carries_its_schema_version_first(card):
    assert card.schema_version == SCHEMA_VERSION == 3
    assert next(iter(card.to_dict())) == "schema_version"
    assert card.to_json().startswith('{\n  "schema_version": 3,\n')
    assert json.loads(card.to_json(indent=None))["schema_version"] == 3
    assert "card schema version 3" in str(card)
    assert len(card.knobs) == 29  # the 24 knobs of v0.3 and the five of v0.4 (spec §13.1)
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
    # statistics of spec §12.9.
    assert list(achieved) == [*V03_ACHIEVED, *DATE_ACHIEVED]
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
            "schema_version 1; this version of insbench reads schema_version 3. Version 1 is "
            "the frequency-only layout of insbench 0.1",
        ),
        (
            {"schema_version": 2},
            ValueError,
            "schema_version 2; this version of insbench reads schema_version 3. Version 2 is "
            "the layout of insbench 0.2",
        ),
        ({"schema_version": 4}, ValueError, "written by a newer insbench"),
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
    assert lines[len(rows)] == "data licence: CC0-1.0"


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
        r"schema_version 2; this version of insbench reads schema_version 3\. Version 2 is the "
        r"layout of insbench 0\.2 .* regenerate the card with this version of insbench: "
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
