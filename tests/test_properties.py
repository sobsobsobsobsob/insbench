"""Property tests of make_task: for any valid overrides the data is well formed.

Every example builds a world on the 200,000-policy reference sample (0.05 to
0.5 s), so the number of examples is kept small.

With the defect knobs at 0 (whatever ``missing_mechanism``) the data are those of v0.3
(spec §13.12, A1). With the defect knobs on, the observed records follow spec §13.3 to
§13.8 at every level 0-4 (spec §13.12, "Property test with the defect knobs on"); each of
those examples also builds the twin, the same call with every defect knob at 0.
"""

import json
from typing import Any

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from insbench import Dataset, Task, make_task
from insbench.config import (
    COPY_ID_OFFSET,
    DEFECT_KNOBS,
    MAX_INTERACTIONS,
    MAX_NOISE_FEATURES,
    MISSING_MECHANISMS,
)
from insbench.corruption import MAX_RECORDED_DAYS
from insbench.missingness import ANCHORS, INTEGER_COLUMNS, missing_blocks, missing_dtypes
from insbench.portfolio import CATEGORIES, FEATURES, HIGH_CARDINALITY_FEATURES, noise_columns

TRUTH_NAMES = ("lambda_true", "mu_true", "pp_true")
ACCEPTANCE_SEEDS = (range(1000, 1020), range(2000, 2020), range(3000, 3020))
"""The pre-registered acceptance worlds (D-023, D-090, D-129): never drawn here."""
DEFECT_RANGES = {
    "missing_rate": 0.5,
    "error_rate": 1.0,
    "duplicate_rate": 1.0,
    "exposure_error_rate": 1.0,
}
"""The upper end of each defect knob's range ``[0, upper]`` (spec §13.1), in knob order."""
OBSERVED_RANGES = {
    "driver_age": (18, 90, (99,)),
    "licence_years": (0, 72, ()),
    "bonus_malus": (50, 230, ()),
    "vehicle_age": (0, 30, (99,)),
    "vehicle_power": (4, 15, ()),
}
"""The observed values of the integer columns (spec §13.4): a range and the sentinels."""
OBSERVED_DENSITY = (0.01, 30_000.0)
"""The observed values of ``density`` (spec §13.4): the unit error divides by 100."""
YEAR_DAYS = 365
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
def zero_defects(draw: st.DrawFn) -> dict[str, Any]:
    """Any ``missing_mechanism`` or none, and each defect knob absent or explicitly 0."""
    knobs: dict[str, Any] = {}
    mechanism = draw(st.none() | st.sampled_from(MISSING_MECHANISMS))
    if mechanism is not None:
        knobs["missing_mechanism"] = mechanism
    for name in draw(st.sets(st.sampled_from(DEFECT_KNOBS))):
        knobs[name] = draw(st.sampled_from([0.0, 0]))  # an int 0 is a valid real knob
    return knobs


@st.composite
def defects(draw: st.DrawFn) -> dict[str, Any]:
    """The four defect knobs over their whole ranges (0 included) and any mechanism."""
    knobs: dict[str, Any] = {
        name: draw(st.sampled_from([0.0, upper]) | st.floats(0.0, upper))
        for name, upper in DEFECT_RANGES.items()
    }
    knobs["missing_mechanism"] = draw(st.sampled_from(MISSING_MECHANISMS))
    return knobs


def _not_an_acceptance_seed(seed: int) -> bool:
    return not any(seed in worlds for worlds in ACCEPTANCE_SEEDS)


SEEDS = st.integers(0, 2**128 - 1).filter(_not_an_acceptance_seed)
"""dgp_seed and seed over their whole range, without the acceptance worlds."""


@st.composite
def severity_changes(draw: st.DrawFn, frailty_var: float) -> dict[str, Any]:
    """New values for a non-empty subset of the six severity knobs."""
    values = _severity_values(draw, frailty_var)
    names = draw(st.sets(st.sampled_from(SEVERITY_KNOBS), min_size=1))
    return {name: values[name] for name in sorted(names)}


def _strict_json(text: str) -> Any:
    """Parse JSON text, refusing NaN and Infinity (the card's JSON is strict)."""
    return json.loads(text, parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))


@settings(max_examples=25)
@given(
    level=st.sampled_from([0, 1, 2, 3]),
    knobs=overrides(),
    off=zero_defects(),
    n_policies=st.integers(1, 300),
    dgp_seed=SEEDS,
    seed=SEEDS,
)
def test_any_valid_overrides_give_well_formed_data(level, knobs, off, n_policies, dgp_seed, seed):
    # With the defect knobs at 0, whatever missing_mechanism, the data are those of v0.3
    # (spec §13.12, A1): no NaN in X, exposure in (0, 1], counts >= 0, lambda and mu_true
    # > 0, clean_data is the identity, and the card has no corruption.
    knobs = {**knobs, **off}
    task = make_task(level, n_policies=n_policies, dgp_seed=dgp_seed, seed=seed, overrides=knobs)
    data = task.data
    assert task.clean_data(data) == data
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

    card = task.card()
    _strict_json(card.to_json())
    assert card.corruption is None
    assert card.calibration["achieved"]["observed"] is None

    if n_policies >= 2:
        train, test = task.split(test_size=0.5)
        assert len(train) + len(test) == n_policies
        assert task.clean_data(train) == train
        assert task.clean_data(test) == test
        positions = test.policy_id - 1
        assert task.evaluate(lam[positions], on=test).excess == 0.0
        assert task.evaluate_severity(mu[positions], on=test).excess == 0.0
        assert task.evaluate_pure_premium(pp[positions], on=test).excess == 0.0


@settings(max_examples=10)
@given(
    level=st.sampled_from([0, 1, 2, 3]),
    knobs=overrides(),
    n_policies=st.integers(1, 300),
    dgp_seed=SEEDS,
    seed=SEEDS,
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


def _rebuilt(data: Dataset) -> Dataset:
    """The dataset rebuilt through the constructor, so that every invariant is checked."""
    return Dataset(
        policy_id=data.policy_id,
        X=data.X,
        exposure=data.exposure,
        claim_count=data.claim_count,
        claims=data.claims,
        start_date=data.start_date,
    )


def _policy_of(ids: np.ndarray) -> np.ndarray:
    """The policy of each record id: a copy id minus COPY_ID_OFFSET."""
    return np.where(ids > COPY_ID_OFFSET, ids - COPY_ID_OFFSET, ids)


def _assert_records(task: Task, twin: Task, rates: dict[str, float]) -> None:
    """The records of task.data (spec §13.7, §13.8): originals in order, each copy after it."""
    data, clean = task.data, twin.data
    n = task.n_policies
    ids = data.policy_id
    is_copy = ids > COPY_ID_OFFSET
    copies = np.flatnonzero(is_copy)
    n_copies = copies.size
    assert len(data) == n + n_copies
    if rates["duplicate_rate"] == 0.0:
        assert n_copies == 0
    np.testing.assert_array_equal(ids[~is_copy], np.arange(1, n + 1))
    # Each copy id 10^9 + i comes right after id i (so copies is never 0 and never two in a row).
    originals = copies - 1
    np.testing.assert_array_equal(ids[originals], ids[copies] - COPY_ID_OFFSET)
    assert (data.claim_count[copies] == 0).all()
    claims = data.claims
    assert claims is not None
    assert not np.isin(claims["policy_id"].to_numpy(), ids[copies]).any()
    # The claims are the v0.3 table of the originals (clean counts, claims and start dates).
    assert claims.equals(clean.claims)
    np.testing.assert_array_equal(data.claim_count[~is_copy], clean.claim_count)
    assert data.start_date is not None
    assert clean.start_date is not None
    np.testing.assert_array_equal(data.start_date[~is_copy], clean.start_date)
    # A copy repeats its original's X (NaN in the same cells), exposure and start date.
    features = data.X
    mine = features.iloc[copies].reset_index(drop=True)
    assert mine.equals(features.iloc[originals].reset_index(drop=True))
    np.testing.assert_array_equal(data.exposure[copies], data.exposure[originals])
    np.testing.assert_array_equal(data.start_date[copies], data.start_date[originals])


def _assert_features(X: pd.DataFrame, clean: pd.DataFrame, rate: float) -> None:  # noqa: N803
    """NaN, dtypes and values of the observed X (spec §13.4, §13.6)."""
    assert list(X.columns) == list(clean.columns)
    assert X.index.equals(pd.RangeIndex(len(X)))
    # dtypes: a function of the knobs only; the four integer columns are float64 iff p > 0.
    for name in X.columns:
        expected = clean[name].dtype
        if name in INTEGER_COLUMNS and rate > 0.0:
            expected = np.dtype(np.float64)
        assert X[name].dtype == expected, name
    for name, dtype in missing_dtypes(X.columns, rate).items():
        assert X[name].dtype.name == dtype, name
    # NaN only in the eligible columns; a block's present columns are missing together.
    missing = X.isna()
    for name in ANCHORS:
        assert not missing[name].any(), name
    if rate == 0.0:
        assert not missing.any().any()
    for block in missing_blocks(X.columns):
        mask = missing[list(block.columns)].to_numpy()
        assert (mask == mask[:, :1]).all(), block.name
    # Every non-missing value lies in the table of spec §13.4.
    for name, (low, high, sentinels) in OBSERVED_RANGES.items():
        values = X[name].to_numpy(dtype=np.float64)
        values = values[~np.isnan(values)]
        assert (values == np.floor(values)).all(), name
        inside = ((values >= low) & (values <= high)) | np.isin(values, sentinels)
        assert inside.all(), (name, values[~inside][:5])
    density = X["density"].to_numpy()
    density = density[~np.isnan(density)]
    assert ((density >= OBSERVED_DENSITY[0]) & (density <= OBSERVED_DENSITY[1])).all()
    numeric = [name for name in X.columns if X[name].dtype.kind == "f"]
    values = X[numeric].to_numpy(dtype=np.float64)
    assert np.isfinite(values[~np.isnan(values)]).all()
    for name in X.columns:
        if isinstance(X[name].dtype, pd.CategoricalDtype):
            # The clean CategoricalDtype (categories and ordered flag): every observed
            # label is in the category list.
            assert X[name].dtype == clean[name].dtype, name


def _assert_exposure(task: Task, twin: Task, rates: dict[str, float]) -> None:
    """Recorded exposure in (0, 448/365], at least the clean one (spec §13.5, §13.8)."""
    data, clean = task.data, twin.data
    positions = _policy_of(data.policy_id) - 1
    recorded = data.exposure
    assert recorded.dtype == np.float64
    assert (recorded > 0.0).all()
    assert (recorded <= MAX_RECORDED_DAYS / YEAR_DAYS).all()
    assert (recorded >= clean.exposure[positions]).all()
    if rates["exposure_error_rate"] == 0.0:
        np.testing.assert_array_equal(recorded, clean.exposure[positions])
    clean_exposure = task.clean_data(data).exposure
    assert ((clean_exposure > 0.0) & (clean_exposure <= 1.0)).all()
    assert (data.claim_count >= 0).all()


def _assert_oracle(task: Task, parts: list[Dataset]) -> None:
    """The truth (as Oracle predicts it) has Excess exactly 0 on every part, copies included."""
    for part in parts:
        truth = task.truth(part)
        np.testing.assert_array_equal(truth["policy_id"].to_numpy(), part.policy_id)
        lam, mu, pp = (truth[name].to_numpy() for name in TRUTH_NAMES)
        assert task.evaluate(lam, on=part).excess == 0.0
        assert task.evaluate_severity(mu, on=part).excess == 0.0
        assert task.evaluate_pure_premium(pp, on=part).excess == 0.0


@settings(max_examples=15)
@given(
    level=st.sampled_from([0, 1, 2, 3, 4]),
    knobs=overrides(),
    rates=defects(),
    n_policies=st.integers(1, 2_000),
    dgp_seed=SEEDS,
    seed=SEEDS,
)
def test_defect_knobs_give_well_formed_observed_records(
    level, knobs, rates, n_policies, dgp_seed, seed
):
    # Spec §13.12, "Property test with the defect knobs on": any level, any valid v0.3
    # overrides, the four rates over their ranges and any mechanism. The twin is the same
    # call with every defect knob at 0.
    knobs = {**knobs, **rates}
    task = make_task(level, n_policies=n_policies, dgp_seed=dgp_seed, seed=seed, overrides=knobs)
    zero = dict.fromkeys(DEFECT_KNOBS, 0.0)
    twin = make_task(
        level, n_policies=n_policies, dgp_seed=dgp_seed, seed=seed, overrides={**knobs, **zero}
    )
    data = task.data
    clean = twin.data
    parts = [data]
    if n_policies >= 2:  # test_size 0.5 leaves both parts non-empty from 2 policies on
        for kind in ("random", "out_of_time"):
            train, test = task.split(kind, 0.5)
            twin_train, twin_test = twin.split(kind, 0.5)
            # The split is decided on policies: the twin's test policies, originals only,
            # and no record of a test policy in the training part.
            np.testing.assert_array_equal(test.policy_id, twin_test.policy_id)
            assert not np.isin(_policy_of(train.policy_id), test.policy_id).any()
            assert task.clean_data(train) == twin_train
            assert task.clean_data(test) == twin_test
            parts.extend((train, test))
    for part in parts:
        assert _rebuilt(part) == part  # Dataset accepts every part

    _assert_records(task, twin, rates)
    _assert_features(data.X, clean.X, rates["missing_rate"])
    _assert_exposure(task, twin, rates)
    assert task.clean_data(data) == clean
    assert task.clean_data(data).X.dtypes.equals(clean.X.dtypes)

    truth = task.truth(data)
    for name in ("lambda_true", "mu_true"):
        values = truth[name].to_numpy()
        assert np.isfinite(values).all()
        assert (values > 0.0).all()
    _assert_oracle(task, parts)

    card = task.card()
    _strict_json(card.to_json())
    off = all(rates[name] == 0.0 for name in DEFECT_KNOBS)
    assert (card.corruption is None) == off
    observed = card.calibration["achieved"]["observed"]
    assert (observed is None) == off
    if observed is not None:
        assert observed["n_rows"] == len(data)
        assert observed["n_copies"] == int((data.policy_id > COPY_ID_OFFSET).sum())
