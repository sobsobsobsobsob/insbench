"""Golden snapshots of the dates and of the drift tasks (spec §12.9): levels 0, 2 and 3.

Every task draws its start days (stream ``timeline/start``) and the day of
every claim (stream ``claim_times``), whatever the knobs. Each default snapshot
``timeline_l{0,2,3}_default.json`` holds, for ``dgp_seed`` 0, ``seed`` 0 and
5,000 policies at the level's preset:

* ``data/start_day``: the start days, as int64 day offsets from
  ``timeline.ORIGIN`` (2021-01-01);
* ``claims/policy_id``, ``claims/claim_id`` and ``claims/claim_date``, the
  claim dates as int64 day offsets from ``ORIGIN``;
* both parts of ``split("out_of_time", 0.2)`` as policy ids.

All its columns are integers and must match bit for bit. The level-3 files
depend on the level-3 preset (D-098).

The drift snapshots ``timeline_l{0,2,3}_drift.json`` hold the same task at the
preset with ``covariate_drift`` 1, ``concept_drift`` 1 and ``inflation`` 0.1:
the start days, every column of ``X``, exposure, claim counts, ``lambda_true``,
``mu_true`` and ``pp_true``, the claims table (``amount`` as a float,
``claim_date`` as a day offset) and both parts of the out-of-time split. They
pin the transports, the drift world, the period truth, the claim-time sampler
and the price index, and depend on the level trend kappa: they were written at
the tuned kappa = -0.12 (D-107, D-125). Integer and categorical columns match bit
for bit, float columns with rtol 1e-10.
"""

from typing import Any

import numpy as np
import pytest

from insbench import make_task
from insbench.timeline import days_from_dates

LEVELS = (0, 2, 3)
DRIFT = {"covariate_drift": 1.0, "concept_drift": 1.0, "inflation": 0.1}
"""The knobs of the drift snapshots, applied to the preset (spec §12.9)."""
DGP_SEED = 0
N_POLICIES = 5_000
SEED = 0
TEST_SIZE = 0.2


def _columns(level: int) -> dict[str, Any]:
    task = make_task(level, n_policies=N_POLICIES, dgp_seed=DGP_SEED, seed=SEED)
    data = task.data
    claims = data.claims
    assert claims is not None
    assert data.start_date is not None
    columns: dict[str, Any] = {
        "data/start_day": days_from_dates(data.start_date),
        "claims/policy_id": claims["policy_id"].to_numpy(),
        "claims/claim_id": claims["claim_id"].to_numpy(),
        "claims/claim_date": days_from_dates(claims["claim_date"]),
    }
    train, test = task.split("out_of_time", TEST_SIZE)
    columns["out_of_time/train/policy_id"] = train.policy_id
    columns["out_of_time/test/policy_id"] = test.policy_id
    for name, values in columns.items():
        assert np.asarray(values).dtype == np.int64, name
    return columns


@pytest.mark.parametrize("level", LEVELS)
def test_timeline_default(golden, level):
    golden(f"timeline_l{level}_default", _columns(level))


def _drift_columns(level: int) -> dict[str, Any]:
    task = make_task(level, n_policies=N_POLICIES, dgp_seed=DGP_SEED, seed=SEED, overrides=DRIFT)
    data = task.data
    claims = data.claims
    assert claims is not None
    assert data.start_date is not None
    columns: dict[str, Any] = {"data/start_day": days_from_dates(data.start_date)}
    for name, values in data.X.items():
        columns[f"data/X/{name}"] = values
    columns["data/exposure"] = data.exposure
    columns["data/claim_count"] = data.claim_count
    truth = task.truth(data)
    for name in ("lambda_true", "mu_true", "pp_true"):
        columns[f"data/truth/{name}"] = truth[name].to_numpy()
    columns["claims/policy_id"] = claims["policy_id"].to_numpy()
    columns["claims/claim_id"] = claims["claim_id"].to_numpy()
    columns["claims/amount"] = claims["amount"].to_numpy()
    columns["claims/claim_date"] = days_from_dates(claims["claim_date"])
    train, test = task.split("out_of_time", TEST_SIZE)
    columns["out_of_time/train/policy_id"] = train.policy_id
    columns["out_of_time/test/policy_id"] = test.policy_id
    return columns


@pytest.mark.parametrize("level", LEVELS)
def test_timeline_drift(golden, level):
    golden(f"timeline_l{level}_drift", _drift_columns(level))
