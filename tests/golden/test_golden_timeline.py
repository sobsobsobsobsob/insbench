"""Golden snapshots of the dates at the default knobs (spec §12.9): levels 0, 2 and 3.

Every task draws its start days (stream ``timeline/start``) and the day of
every claim (stream ``claim_times``), whatever the knobs. Each snapshot holds,
for ``dgp_seed`` 0, ``seed`` 0 and 5,000 policies at the level's preset:

* ``data/start_day``: the start days, as int64 day offsets from
  ``timeline.ORIGIN`` (2021-01-01);
* ``claims/policy_id``, ``claims/claim_id`` and ``claims/claim_date``, the
  claim dates as int64 day offsets from ``ORIGIN``;
* both parts of ``split("out_of_time", 0.2)`` as policy ids.

All columns are integers and must match bit for bit. The level-3 file depends
on the level-3 preset (D-098); the drift files (``timeline_l*_drift.json``)
depend on the level trend kappa (D-107) and are written after its tuning
(spec §12.11).
"""

from typing import Any

import numpy as np
import pytest

from insbench import make_task
from insbench.timeline import days_from_dates

LEVELS = (0, 2, 3)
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
