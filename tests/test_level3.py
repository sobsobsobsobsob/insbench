"""Level 3 and the high-cardinality columns in tasks, cards and files (spec §12.3, §12.11).

Covers ``make_task`` at level 3 end to end (columns, nesting, truth from the card,
shares, the baselines that run on it), the hc statistics of the card (schema 3), the command
line at level 3 and the rows 1-5 of the unchanged-data table of spec §12.12 at levels
0-2. All worlds and samples use small seeds, never the acceptance worlds.
"""

import json
import pickle

import numpy as np
import pandas as pd
import pytest

from insbench import Card, Task, list_levels, make_task, postcode_table
from insbench.baselines import Oracle, PoissonGLM
from insbench.cli import main
from insbench.config import LEVELS, resolve_knobs
from insbench.portfolio import FEATURES, feature_dag, vehicle_model_catalogue
from insbench.world import World

N = 3_000
DGP_SEED = 3
SEED = 4
HC_COLUMNS = ["vehicle_model", "postcode"]
NOISE = [f"aux_{k:02d}" for k in range(1, 11)]
PANDAS_BEFORE_3_1 = tuple(int(part) for part in pd.__version__.split(".")[:2]) < (3, 1)


def read_csv(path):
    # pandas 3.1 made the correctly rounding parser the default and deprecated the option.
    if PANDAS_BEFORE_3_1:
        return pd.read_csv(path, float_precision="round_trip")
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def task() -> Task:
    return make_task(3, n_policies=N, dgp_seed=DGP_SEED, seed=SEED)


@pytest.fixture(scope="module")
def card(task) -> Card:
    return task.card()


@pytest.fixture(scope="module")
def level_2() -> Task:
    return make_task(2, n_policies=N, dgp_seed=DGP_SEED, seed=SEED)


# --- the preset ----------------------------------------------------------------------


def test_level_3_is_available_with_its_preset():
    knobs = resolve_knobs(3)
    assert knobs is LEVELS[3].knobs
    assert (knobs.n_vehicle_models, knobs.vehicle_model_weight) == (400, 0.15)
    assert (knobs.n_postcodes, knobs.spatial_range, knobs.postcode_weight) == (2000, 0.15, 0.15)
    assert (knobs.covariate_drift, knobs.concept_drift, knobs.inflation) == (0.0, 0.0, 0.0)
    row = list_levels().loc[3]
    assert (row["name"], bool(row["available"])) == ("geography", True)
    assert row["n_postcodes"] == 2000


# --- X ---------------------------------------------------------------------------------


def test_columns_of_x_at_level_3(task):
    # Spec §12.3: the ten features, then vehicle_model and postcode, then aux_*.
    x = task.data.X
    assert list(x.columns) == [*FEATURES, *HC_COLUMNS, *NOISE]
    catalogue = vehicle_model_catalogue(400)
    labels = postcode_table(2000)["postcode"].astype(str).tolist()
    for name, categories in (("vehicle_model", list(catalogue.labels)), ("postcode", labels)):
        dtype = x[name].dtype
        assert isinstance(dtype, pd.CategoricalDtype), name
        assert not dtype.ordered, name
        assert list(dtype.categories) == categories, name
        assert not x[name].isna().any(), name
    frame = task.data.to_frame()
    assert list(frame.columns) == [
        "policy_id",
        *FEATURES,
        *HC_COLUMNS,
        *NOISE,
        "exposure",
        "claim_count",
        "start_date",
    ]


def test_models_are_nested_in_brands_and_postcodes_in_regions(task):
    x = task.data.X
    brand = x["vehicle_model"].astype(str).str[:3]
    assert brand.tolist() == x["vehicle_brand"].astype(str).tolist()
    table = postcode_table(2000)
    region_of = dict(zip(table["postcode"].astype(str), table["region"].astype(str), strict=True))
    region = x["postcode"].astype(str).map(region_of)
    assert region.tolist() == x["region"].astype(str).tolist()


def test_level_3_shares_the_base_columns_of_level_2(task, level_2):
    # The hc knobs change no other column of X, nor the exposure, the start dates or the
    # random split (spec §12.2).
    x3, x2 = task.data.X, level_2.data.X
    assert x3.drop(columns=HC_COLUMNS).equals(x2)
    assert np.array_equal(task.data.exposure, level_2.data.exposure)
    assert np.array_equal(task.data.start_date, level_2.data.start_date)
    for part3, part2 in zip(task.split(), level_2.split(), strict=True):
        assert np.array_equal(part3.policy_id, part2.policy_id)


def test_level_3_world_nests_level_2(task, level_2):
    # Spec §12.6: the base components of level 3 are those of level 2 (same dgp_seed), and
    # the hc components are present; the truth differs.
    world3, world2 = task._world, level_2._world
    for name in ("lin", "nonlin", "inter"):
        assert getattr(world3, name).to_dict() == getattr(world2, name).to_dict(), name
    assert world3.vehicle_model is not None
    assert world3.postcode is not None
    assert world2.vehicle_model is None
    assert world2.postcode is None
    x = task.data.X
    parts3 = world3.components(x)
    parts2 = world2.components(x.drop(columns=HC_COLUMNS))
    for name in ("lin", "nonlin", "inter"):
        assert np.array_equal(parts3[name], parts2[name]), name
    assert not np.array_equal(task.truth(task.data)["lambda_true"], level_2._lambda_true)


# --- truth and card --------------------------------------------------------------------


def test_truth_is_rebuilt_from_the_card_bit_for_bit(task, card):
    world = World.from_dict(Card.from_json(card.to_json()).world)
    x = task.data.X
    truth = task.truth(task.data)
    assert np.array_equal(world.lambda_true(x), truth["lambda_true"].to_numpy())
    assert np.array_equal(world.mu_true(x), truth["mu_true"].to_numpy())
    assert np.array_equal(world.pp_true(x), truth["pp_true"].to_numpy())


def test_card_at_level_3(task, card):
    assert card.schema_version == 4  # spec §13.11; the hc entries of schema 3 are unchanged
    assert card.level == 3
    assert card.knobs == task.knobs
    assert len(card.knobs) == 29  # the 24 knobs of v0.3 and the five of v0.4 (spec §13.1)
    assert card.feature_dag == json.loads(json.dumps(feature_dag(task._world.knobs)))
    assert card.feature_dag["columns"] == [*FEATURES, *HC_COLUMNS]
    features = card.feature_dag["features"]
    assert list(features)[-3:] == [*HC_COLUMNS, "start_date"]
    assert features["vehicle_model"]["parents"] == ["vehicle_brand"]
    assert features["postcode"]["parents"] == ["region", "density"]
    assert len(features["postcode"]["categories"]) == 2000
    for part in (card.world, card.world["severity"]):
        components = part["components"]
        assert list(components) == ["lin", "nonlin", "inter", *HC_COLUMNS]
        assert all(components[name] is not None for name in components)
    assert card.world["severity"]["components"]["postcode"]["target"] == "severity"


def test_card_shares_are_the_five_shares_of_the_world(task, card):
    # Spec §12.6: a partition of Var_R(log lambda) into five keys; at level 3 the hc shares
    # are positive and the formula estimate is about 0.09 each (spec §12.7).
    for part, reference in (
        (card.world, task._world.reference),
        (card.world["severity"], task._world.severity.reference),
    ):
        shares = part["reference"]["shares"]
        assert list(shares) == ["linear", "nonlinear", "vehicle_model", "postcode", "interaction"]
        assert shares == json.loads(json.dumps(dict(reference["shares"])))
        assert sum(shares.values()) == pytest.approx(1.0, abs=1e-12)
        assert all(-1e-12 <= value <= 1.0 + 1e-12 for value in shares.values()), shares
        assert shares["vehicle_model"] > 0.0
        assert shares["postcode"] > 0.0


def test_card_counts_the_labels_with_policies_and_claims(task, card):
    achieved = card.calibration["achieved"]
    keys = list(achieved)
    position = keys.index("largest_claim_share")
    assert keys[position + 1 : position + 5] == [
        "vehicle_models_with_policies",
        "vehicle_models_with_claims",
        "postcodes_with_policies",
        "postcodes_with_claims",
    ]
    x = task.data.X
    claimed = task.data.claim_count > 0
    for name, prefix in (("vehicle_model", "vehicle_models"), ("postcode", "postcodes")):
        labels = x[name].astype(str)
        assert achieved[f"{prefix}_with_policies"] == labels.nunique()
        assert achieved[f"{prefix}_with_claims"] == labels[claimed].nunique()
        assert type(achieved[f"{prefix}_with_policies"]) is int
    assert 0 < achieved["vehicle_models_with_claims"] < achieved["vehicle_models_with_policies"]
    assert achieved["vehicle_models_with_policies"] <= 400
    assert achieved["postcodes_with_policies"] <= 2000
    assert "\n  postcodes_with_claims = " in str(card)


@pytest.mark.parametrize(
    ("overrides", "present"),
    [
        ({}, ()),
        ({"n_vehicle_models": 24}, ("vehicle_models",)),
        ({"n_postcodes": 200}, ("postcodes",)),
    ],
)
def test_counts_of_an_absent_column_are_none(overrides, present):
    task = make_task(0, n_policies=300, dgp_seed=1, seed=2, overrides=overrides)
    achieved = task.card().calibration["achieved"]
    for prefix in ("vehicle_models", "postcodes"):
        for what in ("policies", "claims"):
            value = achieved[f"{prefix}_with_{what}"]
            assert (value is None) is (prefix not in present), (prefix, what)
    text = task.card().to_json()
    assert Card.from_json(text).to_json() == text


def test_card_round_trips_and_regenerates_the_task(task, card):
    text = card.to_json()
    assert text.isascii()
    loaded = Card.from_json(text)
    assert loaded == card
    assert loaded.to_json() == text
    rebuilt = make_task(
        loaded.level,
        n_policies=loaded.n_policies,
        dgp_seed=loaded.dgp_seed,
        seed=loaded.seed,
        overrides=loaded.knobs,
    )
    assert rebuilt.data == task.data
    assert rebuilt.truth(rebuilt.data).equals(task.truth(task.data))
    assert rebuilt.card().to_json() == text


def test_a_level_3_task_pickles(task):
    again = pickle.loads(pickle.dumps(task))
    assert again.data == task.data
    assert again.truth(again.data).equals(task.truth(task.data))
    assert again.card() == task.card()


def test_a_smaller_level_3_task_is_a_prefix(task):
    small = make_task(3, n_policies=700, dgp_seed=DGP_SEED, seed=SEED)
    assert small.data.X.equals(task.data.X.iloc[:700])
    assert np.array_equal(small._lambda_true, task._lambda_true[:700])


# --- models ----------------------------------------------------------------------------


def test_oracle_scores_1_and_ceilings_use_the_base_features(task):
    _, test = task.split()
    assert task.evaluate(Oracle(task).predict(test), on=test).score == 1.0
    truth = task.truth(test)
    assert task.evaluate_severity(truth["mu_true"], on=test).score == 1.0
    assert task.evaluate_pure_premium(truth["pp_true"], on=test).score == 1.0
    # D-097: the classes of the ceilings are those of v0.2; no hc column enters them.
    ceilings = task.ceilings(on=test)
    assert ceilings.linear <= ceilings.additive <= 1.0


@pytest.fixture(scope="module")
def model_task() -> Task:
    # Large enough for the flat GLM: at 3,000 policies it is refused, since fewer training
    # policies than coefficients remain once the levels without claims are left out.
    return make_task(3, n_policies=20_000, dgp_seed=DGP_SEED, seed=SEED)


def test_flat_poisson_glm_runs_on_level_3(model_task):
    pytest.importorskip("statsmodels")
    # Spec §12.10: with the hc columns, PoissonGLM is the flat GLM on the sparse engine. On
    # 16,000 training policies most postcodes have no claim, so the D-045 warnings (levels
    # without claims; a maximum-likelihood estimate that may not exist) are expected.
    task = model_task
    train, test = task.split()
    with pytest.warns(RuntimeWarning, match="have no claims|may not exist"):
        model = PoissonGLM().fit(train)
    assert len(model.columns) == 39 + 10 + (400 - 12) + (2000 - 20)
    names = model.columns
    assert any(name.startswith("vehicle_model[") for name in names)
    assert any(name.startswith("postcode[") for name in names)
    prediction = model.predict(test)
    assert prediction.shape == (len(test),)
    assert np.isfinite(prediction).all()
    assert (prediction > 0.0).all()
    assert np.isfinite(task.evaluate(prediction, on=test).score)


def test_lightgbm_runs_on_level_3(model_task):
    pytest.importorskip("lightgbm")
    task = model_task
    from insbench.baselines import LightGBMPoisson

    train, test = task.split()
    prediction = LightGBMPoisson().fit(train).predict(test)
    assert prediction.shape == (len(test),)
    assert (prediction > 0.0).all()
    assert np.isfinite(task.evaluate(prediction, on=test).score)


# --- unchanged data (spec §12.12, rows 1-5) --------------------------------------------

N_UNCHANGED = 2_000
SAME_TRUTH = ("lambda_true", "mu_true", "counts", "claims")


def _summary(task):
    data = task.data
    train, test = task.split()
    truth = task.truth(data)
    return {
        "X": data.X,
        "exposure": data.exposure,
        "start_date": data.start_date,
        "lambda_true": truth["lambda_true"].to_numpy(),
        "mu_true": truth["mu_true"].to_numpy(),
        "counts": data.claim_count,
        "claims": data.claims,
        "split": (train.policy_id, test.policy_id),
    }


def _equal(a, b):
    if isinstance(a, pd.DataFrame):
        return a.equals(b)
    if isinstance(a, tuple):
        return all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    return np.array_equal(a, b)


@pytest.fixture(scope="module", params=[0, 1, 2])
def preset(request):
    level = request.param
    return level, make_task(level, n_policies=N_UNCHANGED, dgp_seed=5, seed=5)


@pytest.mark.parametrize(
    ("overrides", "added", "truth_changes"),
    [
        ({"n_vehicle_models": 400}, ["vehicle_model"], False),
        ({"n_postcodes": 2000}, ["postcode"], False),
        ({"spatial_range": 0.3}, [], False),
        ({"n_vehicle_models": 400, "vehicle_model_weight": 0.15}, ["vehicle_model"], True),
        ({"n_postcodes": 2000, "postcode_weight": 0.15}, ["postcode"], True),
    ],
)
def test_unchanged_data_rows_1_to_5(preset, overrides, added, truth_changes):
    # Spec §12.12: each override set leaves the listed outputs bit-identical to the task at
    # the preset and changes the listed ones (so the check is not vacuous).
    level, base = preset
    task = make_task(level, n_policies=N_UNCHANGED, dgp_seed=5, seed=5, overrides=overrides)
    want, got = _summary(base), _summary(task)
    x, x0 = got["X"], want["X"]
    # X gains exactly the hc column(s), before the noise features; the others are unchanged.
    assert list(x.columns) == [*FEATURES, *added, *x0.columns[len(FEATURES) :]]
    assert x.drop(columns=added).equals(x0)
    for key in ("exposure", "start_date", "split"):
        assert _equal(got[key], want[key]), key
    for key in SAME_TRUTH:
        assert _equal(got[key], want[key]) is not truth_changes, key
    card, card0 = task.card().to_dict(), base.card().to_dict()
    differs = {key for key in card if card[key] != card0[key]}
    if not added:
        # Row 3: with n_postcodes 0 spatial_range changes only the knobs in the card. The
        # world block stores every resolved knob (as in v0.2), so "the knobs" covers both
        # card["knobs"] and card["world"]["knobs"]; nothing else in the world block changes.
        assert differs == {"knobs", "world"}
        world, world0 = dict(card["world"]), dict(card0["world"])
        assert world.pop("knobs") != world0.pop("knobs")
        assert world == world0
        assert {k for k in card["knobs"] if card["knobs"][k] != card0["knobs"][k]} == {
            "spatial_range"
        }


# --- command line ----------------------------------------------------------------------


def test_generate_at_level_3(tmp_path, capsys):
    status = main(
        ["generate", "--out", str(tmp_path), "--level", "3", "--n-policies", "800", "--seed", "7"]
    )
    out, err = capsys.readouterr()
    assert (status, err) == (0, "")
    assert out.startswith("wrote policies.csv, claims.csv, truth.csv, card.json, postcodes.csv ")
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "card.json",
        "claims.csv",
        "policies.csv",
        "postcodes.csv",
        "truth.csv",
    ]
    task = make_task(3, n_policies=800, seed=7)
    policies = read_csv(tmp_path / "policies.csv")
    assert list(policies.columns) == list(task.data.to_frame().columns)
    for name in HC_COLUMNS:
        assert policies[name].tolist() == task.data.X[name].astype(str).tolist(), name
    postcodes = read_csv(tmp_path / "postcodes.csv")
    table = postcode_table(2000)
    assert len(postcodes) == 2000
    assert postcodes["postcode"].tolist() == table["postcode"].astype(str).tolist()
    assert postcodes["region"].tolist() == table["region"].astype(str).tolist()
    for name in ("x", "y", "col", "row"):
        assert np.array_equal(postcodes[name].to_numpy(), table[name].to_numpy()), name
    card = Card.from_json((tmp_path / "card.json").read_text(encoding="utf-8"))
    assert card == task.card()
    assert card.level == 3


# --- drift at level 3 (spec §12.8) -----------------------------------------------------


def test_drift_at_level_3_shares_the_high_cardinality_effects(task):
    # The hc components are shared by both ends of the concept drift: a drift task at level
    # 3 has the same X columns and the same hc blocks as the preset, its truth is the period
    # truth of the world rebuilt from the card, and the Oracle scores 1 on both splits.
    overrides = {"covariate_drift": 1.0, "concept_drift": 1.0, "inflation": 0.1}
    drift = make_task(3, n_policies=N, dgp_seed=DGP_SEED, seed=SEED, overrides=overrides)
    data = drift.data
    assert list(data.X.columns) == list(task.data.X.columns)
    for name in HC_COLUMNS:  # postcodes do not drift; the vehicle models follow the brands
        assert data.X[name].cat.categories.equals(task.data.X[name].cat.categories)
    assert data.X["postcode"].equals(task.data.X["postcode"])
    card = drift.card()
    for name in HC_COLUMNS:
        assert card.world["components"][name] == task.card().world["components"][name]
    assert card.world["timeline"]["concept_drift"]["shared"] == HC_COLUMNS
    world = World.from_dict(json.loads(card.to_json())["world"])
    assert data.start_date is not None
    tau = (data.start_date - np.datetime64("2021-01-01")).astype(np.int64) / 365
    years = np.rint(data.exposure * 365) / 365
    truth = drift.truth(data)
    assert np.array_equal(truth["lambda_true"].to_numpy(), world.lambda_period(data.X, tau, years))
    assert np.array_equal(truth["mu_true"].to_numpy(), world.mu_period(data.X, tau, years))
    for kind in ("random", "out_of_time"):
        train, test = drift.split(kind)
        prediction = Oracle(drift).fit(train).predict(test)
        assert drift.evaluate(prediction, on=test).score == 1.0
