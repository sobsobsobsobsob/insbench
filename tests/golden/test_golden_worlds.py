"""Golden snapshots of generated worlds: 3 worlds x 3 levels x 5,000 policies.

Integer and categorical columns must match bit for bit, float columns with
rtol=1e-10, on every OS and numpy version in CI. Each snapshot holds both parts
of the default split (policy ids, X, exposure, claim counts) and the truth of
each part, so a change in the world, the portfolio, the claims or the split is
caught.
"""

import pytest

from insbench import make_task

DGP_SEEDS = (0, 1, 2)
LEVELS = (0, 1, 2)
N_POLICIES = 5_000
SEED = 0


@pytest.mark.parametrize("level", LEVELS)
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
        for name in truth.columns.drop("policy_id"):
            columns[f"{part}/truth/{name}"] = truth[name].to_numpy()
    golden(f"world_l{level}_d{dgp_seed}", columns)
