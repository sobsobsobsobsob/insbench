"""Golden snapshots of the observation layer (spec §13.11): one per defect mechanism.

The defects are sample-side and do not depend on ``dgp_seed`` (spec §13.3), so
every file uses one world: ``dgp_seed`` 0, ``seed`` 0 and 5,000 policies at a
preset with one defect knob set (D-143; additions only, D-077):

* ``missing_l3_{mcar,mar,mnar}.json``: the level-3 preset with ``missing_rate``
  0.2 and the mechanism; the positions of the missing cells of every eligible
  column of spec §13.6 and ``calibration["achieved"]["observed"]["missing"]``;
* ``errors_l3.json``: the level-3 preset with ``error_rate`` 0.3; for every
  eligible column of spec §13.4 the positions and observed values of the
  changed cells (integers and labels exact, ``density`` as floats) and
  ``achieved["observed"]["errors"]``;
* ``duplicates_l2.json``: the level-2 preset with ``duplicate_rate`` 0.3,
  ``error_rate`` 0.05 and ``missing_rate`` 0.1; the record ids of
  ``task.data`` and of both parts of ``split("random")``. That each copy
  equals its original is asserted, not stored;
* ``exposure_l2.json``: the level-2 preset with ``exposure_error_rate`` 0.3;
  the positions, form and recorded days of the policies whose recorded days
  differ from the clean ones, and ``achieved["observed"]["exposure"]``.

Positions are 0-based policy positions (policy ``i`` at ``i - 1``). The
statistics of ``achieved["observed"]`` are stored one column per leaf, named
by their path, as one-element columns: counts exact, shares and totals as
floats (rtol 1e-10).

The level-4 snapshots ``corruption_l4_d{0,1,2}.json`` (written after the
tuning of the level-4 preset, D-139, D-140) use the preset itself on
``dgp_seed`` 0-2, ``seed`` 0 and 5,000 policies: the observed ``X`` of
``task.data`` (missing values as null or NaN), the recorded days,
``policy_id`` and ``achieved["observed"]``. The world and severity files of
level 4 are in ``test_golden_worlds.py`` and ``test_golden_severity.py``.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import pytest

from insbench import Task, make_task
from insbench.config import COPY_ID_OFFSET, MISSING_MECHANISMS
from insbench.corruption import EXPOSURE_FORMS, error_columns, recorded_days
from insbench.missingness import eligible_columns
from insbench.rng import sample_stream
from insbench.timeline import days_at_risk

DGP_SEED = 0
DGP_SEEDS_V04 = (0, 1, 2)
"""The worlds of the level-4 snapshots."""
LEVELS_V04 = (4,)
"""Levels added in v0.4, as separate snapshots (D-077: additions only)."""
N_POLICIES = 5_000
SEED = 0
MISSING = {"missing_rate": 0.2}
"""The missingness snapshots: level 3, with each mechanism of `MISSING_MECHANISMS`."""
ERRORS = {"error_rate": 0.3}
"""The input-error snapshot, at level 3."""
DUPLICATES = {"duplicate_rate": 0.3, "error_rate": 0.05, "missing_rate": 0.1}
"""The duplicate snapshot, at level 2: copies carry their original's defects."""
EXPOSURE = {"exposure_error_rate": 0.3}
"""The exposure-artefact snapshot, at level 2."""


def _task(level: int, overrides: Mapping[str, Any]) -> Task:
    return make_task(
        level, n_policies=N_POLICIES, dgp_seed=DGP_SEED, seed=SEED, overrides=dict(overrides)
    )


def _statistics(prefix: str, values: Mapping[str, Any]) -> dict[str, Any]:
    """One one-element column per leaf of a mapping of statistics, named by its path."""
    columns: dict[str, Any] = {}
    for key, value in values.items():
        name = f"{prefix}/{key}"
        if isinstance(value, Mapping):
            columns.update(_statistics(name, value))
        elif isinstance(value, bool) or value is None:
            raise TypeError(f"{name}: unexpected statistic {value!r}")
        elif isinstance(value, int):
            columns[name] = np.array([value], dtype=np.int64)
        else:
            columns[name] = np.array([value], dtype=np.float64)
    return columns


def _observed(task: Task, key: str) -> Mapping[str, Any]:
    statistics = task.card().calibration["achieved"]["observed"]
    assert statistics is not None
    value = statistics[key]
    assert value is not None
    return value


@pytest.mark.parametrize("mechanism", MISSING_MECHANISMS)
def test_missing(golden, mechanism):
    task = _task(3, {**MISSING, "missing_mechanism": mechanism})
    features = task.data.X
    assert len(features) == N_POLICIES
    statistics = _observed(task, "missing")
    columns: dict[str, Any] = {}
    for name in eligible_columns(features.columns):
        positions = np.flatnonzero(features[name].isna().to_numpy()).astype(np.int64)
        assert positions.size > 0, name
        assert statistics["by_column"][name] == positions.size / N_POLICIES, name
        columns[f"missing/{name}"] = positions
    columns.update(_statistics("observed/missing", statistics))
    golden(f"missing_l3_{mechanism.lower()}", columns)


def test_errors(golden):
    task = _task(3, ERRORS)
    data = task.data
    observed, clean = data.X, task.clean_data(data).X
    assert len(observed) == N_POLICIES
    statistics = _observed(task, "errors")
    columns: dict[str, Any] = {}
    for name in error_columns(observed.columns):
        mine, theirs = observed[name], clean[name]
        if isinstance(mine.dtype, pd.CategoricalDtype):
            assert mine.dtype == theirs.dtype, name
            changed = mine.cat.codes.to_numpy() != theirs.cat.codes.to_numpy()
        else:
            assert mine.dtype == theirs.dtype, name
            changed = mine.to_numpy() != theirs.to_numpy()
        positions = np.flatnonzero(changed).astype(np.int64)
        assert positions.size > 0, name
        # Without missing values every changed cell counts, by the form that changed it.
        assert sum(statistics["changed_cells"][name].values()) == positions.size, name
        columns[f"errors/{name}/position"] = positions
        columns[f"errors/{name}/value"] = mine.iloc[positions].reset_index(drop=True)
    columns.update(_statistics("observed/errors", statistics))
    golden("errors_l3", columns)


def test_duplicates(golden):
    task = _task(2, DUPLICATES)
    data = task.data
    ids = data.policy_id
    copies = np.flatnonzero(ids > COPY_ID_OFFSET)
    assert copies.size > 0
    originals = copies - 1
    # Each copy follows its original and repeats its X (NaN included), exposure and start
    # date, with claim_count 0 and no claim rows (spec §13.7).
    np.testing.assert_array_equal(ids[originals] + COPY_ID_OFFSET, ids[copies])
    features = data.X
    assert features.isna().any().any()
    mine = features.iloc[copies].reset_index(drop=True)
    assert mine.equals(features.iloc[originals].reset_index(drop=True))
    np.testing.assert_array_equal(data.exposure[copies], data.exposure[originals])
    assert data.start_date is not None
    np.testing.assert_array_equal(data.start_date[copies], data.start_date[originals])
    assert (data.claim_count[copies] == 0).all()
    assert data.claims is not None
    assert not np.isin(data.claims["policy_id"].to_numpy(), ids[copies]).any()
    train, test = task.split("random")
    columns = {
        "data/policy_id": ids,
        "random/train/policy_id": train.policy_id,
        "random/test/policy_id": test.policy_id,
    }
    golden("duplicates_l2", columns)


def test_exposure(golden):
    task = _task(2, EXPOSURE)
    data = task.data
    assert len(data) == N_POLICIES
    clean = days_at_risk(task.clean_data(data).exposure)
    recorded = days_at_risk(data.exposure)
    # The form is not in the data (an overlap may also record 365 days): it is recomputed
    # from the three children of corruption/exposure, the source of the form labels. That
    # make_task gives these days only shows that it calls recorded_days; the values are pinned
    # by the snapshot, and the form-independent bounds are checked by hand below.
    select, form, value = (child.random(N_POLICIES) for child in _exposure_children())
    expected, artefact = recorded_days(
        clean, select, form, value, rate=EXPOSURE["exposure_error_rate"]
    )
    np.testing.assert_array_equal(recorded, expected)
    changed = np.flatnonzero(recorded != clean).astype(np.int64)
    forms = artefact[changed]
    # By hand (spec §13.5): full_term records 365 days, overlap D + 1 to D + 83 days.
    full_term = changed[forms == EXPOSURE_FORMS.index("full_term")]
    overlap = changed[forms == EXPOSURE_FORMS.index("overlap")]
    assert (recorded[full_term] == 365).all()
    extra = recorded[overlap] - clean[overlap]
    assert ((extra >= 1) & (extra <= 83)).all()
    statistics = _observed(task, "exposure")
    counts = np.bincount(forms, minlength=len(EXPOSURE_FORMS))
    assert counts.tolist() == [statistics[form] for form in EXPOSURE_FORMS]
    assert (counts > 0).all()
    columns: dict[str, Any] = {
        "exposure/position": changed,
        "exposure/form": forms,
        "exposure/recorded_days": recorded[changed],
    }
    columns.update(_statistics("observed/exposure", statistics))
    golden("exposure_l2", columns)


def _exposure_children() -> list[np.random.Generator]:
    """The select, form and value children of the stream corruption/exposure (spec §13.2)."""
    return sample_stream(SEED, "corruption", "exposure").spawn(3)


@pytest.mark.parametrize("level", LEVELS_V04)
@pytest.mark.parametrize("dgp_seed", DGP_SEEDS_V04)
def test_corruption_level_4(golden, dgp_seed, level):
    task = make_task(level, n_policies=N_POLICIES, dgp_seed=dgp_seed, seed=SEED)
    data = task.data
    features = data.X
    assert len(data) > N_POLICIES
    assert features.isna().any().any()
    columns: dict[str, Any] = {
        "data/policy_id": data.policy_id,
        "data/recorded_days": days_at_risk(data.exposure),
    }
    for name, values in features.items():
        columns[f"data/X/{name}"] = values
    statistics = task.card().calibration["achieved"]["observed"]
    assert statistics is not None
    columns.update(_statistics("observed", statistics))
    golden(f"corruption_l{level}_d{dgp_seed}", columns)
