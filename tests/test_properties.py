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
from insbench.portfolio import CATEGORIES, FEATURES, HIGH_CARDINALITY_FEATURES, noise_columns

TRUTH_NAMES = ("lambda_true", "mu_true", "pp_true")
SEVERITY_KNOBS = (
    "target_sev",
    "sev_signal_strength",
    "severity_family",
    "tail_prob",
    "tail_alpha",
    "freq_sev_dependence",
)
# A positive weight needs a positive count (spec §12.1): each pair is overridden together.
WEIGHT_COUNTS = (("vehicle_model_weight", "n_vehicle_models"), ("postcode_weight", "n_postcodes"))


def _dependence(draw: st.DrawFn, frailty_var: float) -> float:
    """A valid freq_sev_dependence for this frailty variance (spec §10.1).

    With ``frailty_var > 0`` it must exceed ``-1 / (2 frailty_var)``, computed as the
    configuration computes it; that bound is above -1 from ``frailty_var = 0.5`` on.
    """
    if frailty_var > 0.0:
        bound = -1.0 / (2.0 * frailty_var)
        if bound >= -1.0:
            return draw(st.floats(bound, 1.0, exclude_min=True))
    return draw(st.floats(-1.0, 1.0))


def _count_and_weight(draw: st.DrawFn, low: int, high: int) -> tuple[int, float]:
    """A valid (count, weight) pair of v0.3 (spec §12.1): a positive weight needs a count."""
    count = draw(st.sampled_from([0, low, high]) | st.integers(low, high))
    weight = draw(st.floats(0.0, 4.0)) if count > 0 else 0.0
    return count, weight


def _v03_values(draw: st.DrawFn) -> dict[str, Any]:
    """A value of each of the eight knobs of v0.3 over its whole range (spec §12.1)."""
    n_vehicle_models, vehicle_model_weight = _count_and_weight(draw, 24, 2000)
    n_postcodes, postcode_weight = _count_and_weight(draw, 200, 5000)
    return {
        "n_vehicle_models": n_vehicle_models,
        "vehicle_model_weight": vehicle_model_weight,
        "n_postcodes": n_postcodes,
        "spatial_range": draw(st.floats(0.02, 0.5)),
        "postcode_weight": postcode_weight,
        "covariate_drift": draw(st.floats(0.0, 1.0)),
        "concept_drift": draw(st.floats(0.0, 1.0)),
        "inflation": draw(st.floats(0.0, 1.0)),
    }


def _severity_values(draw: st.DrawFn, frailty_var: float) -> dict[str, Any]:
    """A value of each severity knob over its whole range."""
    return {
        "target_sev": draw(st.floats(1e-6, 1e9)),
        "sev_signal_strength": draw(st.floats(0.0, 3.0, exclude_min=True)),
        "severity_family": draw(st.sampled_from(["gamma", "lognormal"])),
        "tail_prob": draw(st.floats(0.0, 0.5)),
        "tail_alpha": draw(st.floats(1.0, 20.0, exclude_min=True)),
        "freq_sev_dependence": _dependence(draw, frailty_var),
    }


@st.composite
def overrides(draw: st.DrawFn) -> dict[str, Any]:
    """A valid subset of the knobs, over their whole ranges."""
    parts = draw(st.tuples(*(st.integers(0, 10),) * 3).filter(lambda t: sum(t) > 0))
    weights = tuple(part / sum(parts) for part in parts)
    order = draw(st.sampled_from([2, 3]))
    smallest = 1 if weights[2] > 0 else 0
    frailty_var = draw(st.floats(0.0, 10.0))
    knobs: dict[str, Any] = {
        "target_freq": draw(st.floats(0.0, 2.0, exclude_min=True)),
        "signal_strength": draw(st.floats(0.0, 3.0, exclude_min=True)),
        "weights": weights,
        "interaction_order": order,
        "n_interactions": draw(st.integers(smallest, MAX_INTERACTIONS[order])),
        "step_share": draw(st.floats(0.0, 1.0)),
        "frailty_var": frailty_var,
        "n_noise_features": draw(st.integers(0, MAX_NOISE_FEATURES)),
        "dependence_strength": draw(st.floats(0.0, 1.0)),
        "full_year_share": draw(st.floats(0.0, 1.0)),
        **_severity_values(draw, frailty_var),
        **_v03_values(draw),
    }
    names = draw(st.sets(st.sampled_from(sorted(knobs))))
    if {"n_interactions", "interaction_order", "weights"} & names:
        names |= {"n_interactions", "interaction_order", "weights"}
    # The level-3 preset has positive weights: a count of 0 needs its weight with it.
    for pair in WEIGHT_COUNTS:
        if set(pair) & names:
            names |= set(pair)
    # freq_sev_dependence was drawn for this frailty_var: they go together.
    if "freq_sev_dependence" in names:
        names |= {"frailty_var"}
    return {name: knobs[name] for name in sorted(names)}


@st.composite
def severity_changes(draw: st.DrawFn, frailty_var: float) -> dict[str, Any]:
    """New values for a non-empty subset of the six severity knobs."""
    values = _severity_values(draw, frailty_var)
    names = draw(st.sets(st.sampled_from(SEVERITY_KNOBS), min_size=1))
    return {name: values[name] for name in sorted(names)}


@settings(max_examples=25)
@given(
    level=st.sampled_from([0, 1, 2, 3]),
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

    truth = task.truth(data)
    assert list(truth.columns) == ["policy_id", *TRUTH_NAMES]
    assert list(truth.dtypes) == [np.int64, np.float64, np.float64, np.float64]
    lam, mu, pp = (truth[name].to_numpy() for name in TRUTH_NAMES)
    for values in (lam, mu):
        assert np.isfinite(values).all()
        assert (values > 0.0).all()
    with np.errstate(under="ignore"):
        assert np.array_equal(pp, lam * mu)  # bit for bit (spec §10.5)
    # pp_true is positive unless a truth far outside the range of insurance underflows.
    assert np.isfinite(pp).all()
    assert (pp >= 0.0).all()
    # Shares of the variance of log(lambda) on R, from least-squares fits: each in [0, 1] up
    # to rounding (they sum to 1 by definition, so that is not checked). A component that
    # the world does not build has a share of exactly 0 (spec §12.6).
    shares = task.card().world["reference"]["shares"]
    assert list(shares) == ["linear", "nonlinear", "vehicle_model", "postcode", "interaction"]
    for value in shares.values():
        assert -1e-9 <= value <= 1.0 + 1e-9, shares
    # The shortcut of spec §5.6 (interaction exactly 0) applies only when inter and both hc
    # components are absent (spec §12.6); otherwise interaction is 1 - R^2 of a fit.
    no_vehicle_model = task.knobs["vehicle_model_weight"] == 0.0
    no_postcode = task.knobs["postcode_weight"] == 0.0
    if task.knobs["weights"][2] == 0.0 and no_vehicle_model and no_postcode:
        assert shares["interaction"] == 0.0
    if no_vehicle_model:
        assert shares["vehicle_model"] == 0.0
    if no_postcode:
        assert shares["postcode"] == 0.0

    # The claims table of spec §10.5: one row per claim, in policy order.
    claims = data.claims
    assert claims is not None
    n_claims = int(data.claim_count.sum())
    assert list(claims.columns) == ["policy_id", "claim_id", "amount", "claim_date"]
    assert list(claims.dtypes) == [np.int64, np.int64, np.float64, np.dtype("datetime64[s]")]
    assert claims.index.equals(pd.RangeIndex(n_claims))
    owner = np.repeat(data.policy_id, data.claim_count)
    assert np.array_equal(claims["policy_id"].to_numpy(), owner)
    assert np.array_equal(claims["claim_id"].to_numpy(), np.arange(1, n_claims + 1))
    amount = claims["amount"].to_numpy()
    assert np.isfinite(amount).all()
    assert (amount > 0.0).all()

    # Dates (spec §12.9): one start date per policy; each claim falls in its policy's period
    # of D_i = round(365 e_i) days.
    start = data.start_date
    assert start is not None
    assert start.dtype == np.dtype("datetime64[D]")
    assert len(start) == n_policies
    offset = (claims["claim_date"].to_numpy() - np.repeat(start, data.claim_count)).astype(
        "timedelta64[D]"
    )
    days = np.floor(365.0 * data.exposure + 0.5).astype(np.int64)
    assert (offset >= np.timedelta64(0, "D")).all()
    assert (offset.astype(np.int64) < np.repeat(days, data.claim_count)).all()

    features = data.X
    hc = [name for name in HIGH_CARDINALITY_FEATURES if task.knobs[f"n_{name}s"] > 0]
    assert list(features.columns) == [*FEATURES, *hc, *noise_columns(k)]
    assert not features.isna().any().any()
    for name in TRUTH_NAMES:
        assert name not in features.columns
    for name, categories in CATEGORIES.items():
        assert isinstance(features[name].dtype, pd.CategoricalDtype)
        assert tuple(features[name].cat.categories) == categories
    for name in hc:
        assert isinstance(features[name].dtype, pd.CategoricalDtype)
    numeric = features.drop(columns=[*CATEGORIES, *hc])
    assert all(dtype.kind in "if" for dtype in numeric.dtypes)
    assert np.isfinite(numeric.to_numpy(dtype=np.float64)).all()

    text = task.card().to_json()
    json.loads(text, parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))

    if n_policies >= 2:
        train, test = task.split(test_size=0.5)
        assert len(train) + len(test) == n_policies
        positions = test.policy_id - 1
        assert task.evaluate(lam[positions], on=test).excess == 0.0
        assert task.evaluate_severity(mu[positions], on=test).excess == 0.0
        assert task.evaluate_pure_premium(pp[positions], on=test).excess == 0.0


@settings(max_examples=10)
@given(
    level=st.sampled_from([0, 1, 2, 3]),
    knobs=overrides(),
    n_policies=st.integers(1, 300),
    dgp_seed=st.integers(0, 2**128 - 1),
    seed=st.integers(0, 2**128 - 1),
    data=st.data(),
)
def test_severity_knobs_leave_the_frequency_data_unchanged(
    level, knobs, n_policies, dgp_seed, seed, data
):
    # Spec §10.10, "Frequency unchanged": any change of the six severity knobs leaves the
    # policies table, lambda_true, the claim counts and the split as they are.
    task = make_task(level, n_policies=n_policies, dgp_seed=dgp_seed, seed=seed, overrides=knobs)
    changes = data.draw(severity_changes(task.knobs["frailty_var"]), label="changes")
    other = make_task(
        level,
        n_policies=n_policies,
        dgp_seed=dgp_seed,
        seed=seed,
        overrides={**knobs, **changes},
    )
    assert other.data.to_frame().equals(task.data.to_frame())
    mine, theirs = task.truth(task.data), other.truth(other.data)
    assert np.array_equal(mine["lambda_true"].to_numpy(), theirs["lambda_true"].to_numpy())
    claims, other_claims = task.data.claims, other.data.claims
    assert claims is not None
    assert other_claims is not None
    # The claim days depend on the frequency only (spec §12.8), as the policies do.
    columns = ["policy_id", "claim_id", "claim_date"]
    assert claims[columns].equals(other_claims[columns])
    if n_policies >= 2:  # test_size 0.5 leaves both parts non-empty from 2 policies on
        parts = zip(task.split(test_size=0.5), other.split(test_size=0.5), strict=True)
        for part, other_part in parts:
            assert part.to_frame().equals(other_part.to_frame())
