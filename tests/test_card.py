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
    assert card.feature_dag == json.loads(json.dumps(feature_dag()))
    assert card.world == json.loads(json.dumps(task._world.to_dict()))
    assert card.data_license == DATA_LICENSE == "CC0-1.0"
    assert card.disclaimer == DISCLAIMER
    assert "must not be used to set real premiums" in card.disclaimer
    assert list(card.to_dict()) == [field.name for field in dataclasses.fields(Card)]


def test_card_carries_its_schema_version_first(card):
    assert card.schema_version == SCHEMA_VERSION == 1
    assert next(iter(card.to_dict())) == "schema_version"
    assert card.to_json().startswith('{\n  "schema_version": 1,\n')
    assert json.loads(card.to_json(indent=None))["schema_version"] == 1
    assert "card schema version 1" in str(card)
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
    assert set(world["components"]) == {"lin", "nonlin", "inter"}
    shares = world["reference"]["shares"]
    assert list(shares) == ["linear", "nonlinear", "interaction"]
    # A level-2 world: every share is a proper fraction (they sum to 1 by definition).
    assert all(0.0 < value < 1.0 for value in shares.values()), shares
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


def test_calibration_targets_and_achieved(task, card):
    targets = card.calibration["targets"]
    assert targets == {
        "frequency": task.knobs["target_freq"],
        "sd_log_lambda": task.knobs["signal_strength"],
        "full_year_share": task.knobs["full_year_share"],
    }
    achieved = card.calibration["achieved"]
    assert set(achieved) == {
        "n_claims",
        "total_exposure",
        "observed_frequency",
        "expected_frequency",
        "claim_share",
        "sd_log_lambda",
        "oracle_gini",
        "mean_exposure",
        "full_year_share",
    }
    assert type(achieved["n_claims"]) is int
    assert all(type(value) is float for key, value in achieved.items() if key != "n_claims")
    assert 0.0 < achieved["oracle_gini"] < 1.0
    assert achieved["expected_frequency"] == pytest.approx(targets["frequency"], rel=0.1)


def test_linear_coefficients(task, card):
    coefficients = card.linear_coefficients
    assert list(coefficients) == list(DESIGN_COLUMNS)
    assert np.array_equal(np.array(list(coefficients.values())), task._world.linear_coefficients())
    coefficients["intercept"] = 99.0
    assert card.linear_coefficients["intercept"] != 99.0


def test_level_0_truth_is_log_linear_in_the_card_coefficients():
    task = make_task(0, n_policies=N, dgp_seed=8, seed=9)
    coefficients = np.array(list(task.card().linear_coefficients.values()))
    design, _ = linear_design(task.data.X)
    log_lam = np.log(task.truth(task.data)["lambda_true"].to_numpy())
    assert np.allclose(design.dot(coefficients), log_lam, rtol=0.0, atol=1e-10)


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
    lam = world.lambda_true(task.data.X)
    assert np.array_equal(lam, task.truth(task.data)["lambda_true"].to_numpy())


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
        ({"schema_version": 2}, ValueError, "schema_version 2; this version of insbench reads"),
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
