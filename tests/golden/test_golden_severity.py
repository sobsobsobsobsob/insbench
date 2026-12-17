"""Golden snapshots of the severity: 3 worlds x 3 levels x 5,000 policies, plus knob cases.

Each snapshot holds ``mu_true`` and ``pp_true`` of all policies (``Task.truth``
of ``task.data``) and the claims table (``task.data.claims``): ``policy_id``
and ``claim_id`` bit for bit, ``amount`` with rtol=1e-10, on every OS and numpy
version in CI. The defaults have no tail and no dependence, so three more
cases with non-default severity knobs pin the lognormal and gamma bodies, the
spliced Pareto tail, the dependence on the frailty (both signs) and the two
calibration knobs. The frequency side is pinned by ``test_golden_worlds.py``.

The level-3 snapshots (v0.3, spec §12.11) add the claim dates of the claims
table, as int64 day offsets from ``timeline.ORIGIN``. The level-4 snapshots
(v0.4, spec §13.11) have the same content, read from the clean data of every
policy (``task.clean_data(task.data)``), so copies do not repeat rows.
"""

from typing import Any

import pytest

from insbench import make_task
from insbench.timeline import days_from_dates

DGP_SEEDS = (0, 1, 2)
LEVELS = (0, 1, 2)
LEVELS_V04 = (4,)
"""Levels added in v0.4, as separate snapshots (D-077: additions only)."""
N_POLICIES = 5_000
SEED = 0

KNOB_CASES: dict[str, tuple[int, dict[str, Any]]] = {
    # The second and third settings of the acceptance protocol (spec §10.10), at levels 1, 2.
    "severity_lognormal_tail": (
        1,
        {
            "severity_family": "lognormal",
            "tail_prob": 0.05,
            "tail_alpha": 2.5,
            "freq_sev_dependence": 0.5,
            "frailty_var": 0.5,
        },
    ),
    "severity_gamma_tail": (
        2,
        {
            "severity_family": "gamma",
            "tail_prob": 0.05,
            "tail_alpha": 2.2,
            "freq_sev_dependence": -0.5,
        },
    ),
    # The calibration knobs of the true severity.
    "severity_targets": (0, {"target_sev": 750.0, "sev_signal_strength": 1.2}),
}


def _columns(level: int, dgp_seed: int, overrides: dict[str, Any] | None) -> dict[str, Any]:
    task = make_task(
        level, n_policies=N_POLICIES, dgp_seed=dgp_seed, seed=SEED, overrides=overrides
    )
    data = task.data
    truth = task.truth(data)
    claims = data.claims
    assert claims is not None
    return {
        "data/mu_true": truth["mu_true"].to_numpy(),
        "data/pp_true": truth["pp_true"].to_numpy(),
        "claims/policy_id": claims["policy_id"].to_numpy(),
        "claims/claim_id": claims["claim_id"].to_numpy(),
        "claims/amount": claims["amount"].to_numpy(),
    }


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("dgp_seed", DGP_SEEDS)
def test_severity(golden, dgp_seed, level):
    golden(f"severity_l{level}_d{dgp_seed}", _columns(level, dgp_seed, None))


@pytest.mark.parametrize("dgp_seed", DGP_SEEDS)
def test_severity_level_3(golden, dgp_seed):
    columns = _columns(3, dgp_seed, None)
    task = make_task(3, n_policies=N_POLICIES, dgp_seed=dgp_seed, seed=SEED)
    claims = task.data.claims
    assert claims is not None
    columns["claims/claim_date"] = days_from_dates(claims["claim_date"])
    golden(f"severity_l3_d{dgp_seed}", columns)


@pytest.mark.parametrize("case", sorted(KNOB_CASES))
def test_severity_knobs(golden, case):
    level, overrides = KNOB_CASES[case]
    golden(case, _columns(level, 0, overrides))


@pytest.mark.parametrize("level", LEVELS_V04)
@pytest.mark.parametrize("dgp_seed", DGP_SEEDS)
def test_severity_level_4(golden, dgp_seed, level):
    task = make_task(level, n_policies=N_POLICIES, dgp_seed=dgp_seed, seed=SEED)
    clean = task.clean_data(task.data)
    truth = task.truth(clean)
    claims = clean.claims
    assert claims is not None
    columns = {
        "data/mu_true": truth["mu_true"].to_numpy(),
        "data/pp_true": truth["pp_true"].to_numpy(),
        "claims/policy_id": claims["policy_id"].to_numpy(),
        "claims/claim_id": claims["claim_id"].to_numpy(),
        "claims/amount": claims["amount"].to_numpy(),
        "claims/claim_date": days_from_dates(claims["claim_date"]),
    }
    golden(f"severity_l{level}_d{dgp_seed}", columns)
