"""Property tests of make_task: for any valid overrides the data is well formed.

Every example builds a world on the 200,000-policy reference sample (0.05 to
0.5 s), so the number of examples is kept small.
"""

import json
from typing import Any

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from insbench import make_task
from insbench.config import MAX_INTERACTIONS, MAX_NOISE_FEATURES
from insbench.portfolio import CATEGORIES, FEATURES, noise_columns

TRUTH_NAMES = ("lambda_true", "mu_true", "pp_true")


@st.composite
def overrides(draw: st.DrawFn) -> dict[str, Any]:
    """A valid subset of the knobs, over their whole ranges."""
    parts = draw(st.tuples(*(st.integers(0, 10),) * 3).filter(lambda t: sum(t) > 0))
    weights = tuple(part / sum(parts) for part in parts)
    order = draw(st.sampled_from([2, 3]))
    smallest = 1 if weights[2] > 0 else 0
    knobs: dict[str, Any] = {
        "target_freq": draw(st.floats(0.0, 2.0, exclude_min=True)),
        "signal_strength": draw(st.floats(0.0, 3.0, exclude_min=True)),
        "weights": weights,
        "interaction_order": order,
        "n_interactions": draw(st.integers(smallest, MAX_INTERACTIONS[order])),
        "step_share": draw(st.floats(0.0, 1.0)),
        "frailty_var": draw(st.floats(0.0, 10.0)),
        "n_noise_features": draw(st.integers(0, MAX_NOISE_FEATURES)),
        "dependence_strength": draw(st.floats(0.0, 1.0)),
        "full_year_share": draw(st.floats(0.0, 1.0)),
    }
    names = draw(st.sets(st.sampled_from(sorted(knobs))))
    if {"n_interactions", "interaction_order", "weights"} & names:
        names |= {"n_interactions", "interaction_order", "weights"}
    return {name: knobs[name] for name in sorted(names)}


@settings(max_examples=25)
@given(
    level=st.sampled_from([0, 1, 2]),
    knobs=overrides(),
    n_policies=st.integers(1, 300),
    dgp_seed=st.integers(0, 2**128 - 1),
    seed=st.integers(0, 2**128 - 1),
)
def test_any_valid_overrides_give_well_formed_data(level, knobs, n_policies, dgp_seed, seed):
    task = make_task(level, n_policies=n_policies, dgp_seed=dgp_seed, seed=seed, overrides=knobs)
    data = task.data
    k = task.knobs["n_noise_features"]

    assert len(data) == n_policies
    assert np.array_equal(data.policy_id, np.arange(1, n_policies + 1))
    assert data.exposure.dtype == np.float64
    assert ((data.exposure > 0.0) & (data.exposure <= 1.0)).all()
    assert data.claim_count.dtype == np.int64
    assert (data.claim_count >= 0).all()

    lam = task.truth(data)["lambda_true"].to_numpy()
    assert lam.dtype == np.float64
    assert np.isfinite(lam).all()
    assert (lam > 0.0).all()
    # Shares of the variance of log(lambda) on R, from least-squares fits: each in [0, 1] up
    # to rounding (they sum to 1 by definition, so that is not checked).
    shares = task.card().world["reference"]["shares"]
    assert list(shares) == ["linear", "nonlinear", "interaction"]
    for value in shares.values():
        assert -1e-9 <= value <= 1.0 + 1e-9, shares
    if task.knobs["weights"][2] == 0.0:
        assert shares["interaction"] == 0.0

    features = data.X
    assert list(features.columns) == [*FEATURES, *noise_columns(k)]
    assert not features.isna().any().any()
    for name in TRUTH_NAMES:
        assert name not in features.columns
    for name, categories in CATEGORIES.items():
        assert isinstance(features[name].dtype, pd.CategoricalDtype)
        assert tuple(features[name].cat.categories) == categories
    numeric = features.drop(columns=list(CATEGORIES))
    assert all(dtype.kind in "if" for dtype in numeric.dtypes)
    assert np.isfinite(numeric.to_numpy(dtype=np.float64)).all()

    text = task.card().to_json()
    json.loads(text, parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))

    if n_policies >= 2:
        train, test = task.split(test_size=0.5)
        assert len(train) + len(test) == n_policies
        assert task.evaluate(lam[test.policy_id - 1], on=test).excess == 0.0
