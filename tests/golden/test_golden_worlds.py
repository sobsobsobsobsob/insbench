"""Golden snapshots of generated worlds: 3 worlds x 3 levels x 5,000 policies.

Integer and categorical columns must match bit for bit, float columns with
rtol=1e-10, on every OS and numpy version in CI. Each snapshot holds both parts
of the default split (policy ids, X, exposure, claim counts) and the true
frequency of each part, so a change in the world, the portfolio, the claim
counts or the split is caught.

The snapshots are those of v0.1: only ``lambda_true`` of the truth is in them,
so the files stay byte-identical in v0.2 (spec §10.10, "Frequency unchanged").
The severity, the pure premium and the claims are pinned by
``test_golden_severity.py``.

The level-3 snapshots (v0.3, spec §12.11) are additions with the same content
at the level-3 preset; ``vehicle_model`` and ``postcode`` are exact columns.

The level-4 snapshots (v0.4, spec §13.11) are additions too. Their parts hold
observed records, so they pin the clean data of every policy
(``task.clean_data(task.data)``: ``X``, exposure, claim counts and
``lambda_true``) and both parts of ``split("random")`` as record ids; the
observed records are pinned by ``test_golden_corruption.py``.
"""

import pytest

from insbench import make_task

DGP_SEEDS = (0, 1, 2)
LEVELS = (0, 1, 2)
N_POLICIES = 5_000
SEED = 0
TRUTH_COLUMNS = ("lambda_true",)
"""The truth columns of the v0.1 snapshots."""


LEVELS_V03 = (3,)
"""Levels added in v0.3, as separate snapshots (D-077: additions only)."""


LEVELS_V04 = (4,)
"""Levels added in v0.4, as separate snapshots (D-077: additions only)."""


@pytest.mark.parametrize("level", LEVELS + LEVELS_V03)
@pytest.mark.parametrize("dgp_seed", DGP_SEEDS)
def test_world(golden, dgp_seed, level):
    task = make_task(level, n_policies=N_POLICIES, dgp_seed=dgp_seed, seed=SEED)
    train, test = task.split()
    columns = {}
    for part, data in (("train", train), ("test", test)):
        columns[f"{part}/policy_id"] = data.policy_id
        columns[f"{part}/exposure"] = data.exposure
        columns[f"{part}/claim_count"] = data.claim_count
        for name, values in data.X.items():
            columns[f"{part}/X/{name}"] = values
        truth = task.truth(on=data)
        for name in TRUTH_COLUMNS:
            columns[f"{part}/truth/{name}"] = truth[name].to_numpy()
    golden(f"world_l{level}_d{dgp_seed}", columns)


@pytest.mark.parametrize("level", LEVELS_V04)
@pytest.mark.parametrize("dgp_seed", DGP_SEEDS)
def test_world_level_4(golden, dgp_seed, level):
    task = make_task(level, n_policies=N_POLICIES, dgp_seed=dgp_seed, seed=SEED)
    clean = task.clean_data(task.data)
    assert len(clean) == N_POLICIES
    columns = {
        "data/policy_id": clean.policy_id,
        "data/exposure": clean.exposure,
        "data/claim_count": clean.claim_count,
    }
    for name, values in clean.X.items():
        columns[f"data/X/{name}"] = values
    truth = task.truth(on=clean)
    for name in TRUTH_COLUMNS:
        columns[f"data/truth/{name}"] = truth[name].to_numpy()
    train, test = task.split("random")
    columns["random/train/policy_id"] = train.policy_id
    columns["random/test/policy_id"] = test.policy_id
    golden(f"world_l{level}_d{dgp_seed}", columns)
