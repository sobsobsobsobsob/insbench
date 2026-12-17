"""Tests of insbench.missingness: blocks, population mid-ranks, masks and dtypes (spec §13.6)."""

import ast
import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import insbench
from insbench import config, missingness, timeline
from insbench.missingness import (
    ANCHORS,
    BLOCKS,
    INTEGER_COLUMNS,
    MAR_REGION_ORDER,
    MNAR_DIRECTIONS,
    MNAR_DRIVERS,
    MNAR_WEIGHT,
    POPULATION_VARIABLES,
    MissingBlock,
    apply_missing,
    eligible_columns,
    missing_blocks,
    missing_dtypes,
    missing_masks,
    missing_probabilities,
    population_table,
)
from insbench.portfolio import CATEGORIES, FEATURES, ORDERED_FEATURES, noise_columns
from insbench.rng import sample_stream
from tests.test_portfolio import REGION_MEDIANS, population

MECHANISMS = ("MCAR", "MAR", "MNAR")
LEVEL3_COLUMNS = (*FEATURES, "vehicle_model", "postcode", *noise_columns(10))
# The whole support of each MNAR driver, in its natural order, in block order.
DRIVER_SUPPORT = {
    "licence_years": list(range(73)),
    "bonus_malus": list(population_table("bonus_malus").support),
    "vehicle_age": list(range(31)),
    "area": list(CATEGORIES["area"]),
}


# --- helpers -------------------------------------------------------------------------


def frame(n: int, **columns: Any) -> pd.DataFrame:
    """A clean X of the ten base features; each column a scalar or an array of length n."""
    values: dict[str, Any] = {
        "driver_age": 40,
        "licence_years": 20,
        "bonus_malus": 50,
        "vehicle_age": 5,
        "vehicle_power": 6,
        "vehicle_brand": "B01",
        "fuel": "petrol",
        "region": "R01",
        "density": 100.0,
        "area": "C",
        **columns,
    }
    data: dict[str, Any] = {}
    for name in FEATURES:
        column = np.broadcast_to(np.asarray(values[name]), (n,))
        if name in CATEGORIES:
            data[name] = pd.Categorical(
                column, categories=list(CATEGORIES[name]), ordered=name in ORDERED_FEATURES
            )
        elif name == "density":
            data[name] = column.astype(np.float64)
        else:
            data[name] = column.astype(np.int64)
    return pd.DataFrame(data)


def start_days(task: insbench.Task) -> np.ndarray:
    return timeline.days_from_dates(task.data.start_date)


def reference_midranks(pmf: np.ndarray) -> np.ndarray:
    """The construction of spec §13.6, written out: C_0 = 0, C_j = C_{j-1} + P_j."""
    cumulative = [0.0]
    for p in pmf:
        cumulative.append(cumulative[-1] + float(p))
    total = cumulative[-1]
    return np.array(
        [(cumulative[j - 1] + cumulative[j]) / total - 1.0 for j in range(1, len(cumulative))]
    )


def reference_pmf(variable: str) -> np.ndarray:
    """The pmf of `population(1.0)` (tests/test_portfolio.py), in the mid-rank order."""
    pop = population(1.0)
    if variable == "region":
        return pop["region"][[int(label[1:]) - 1 for label in MAR_REGION_ORDER]]
    return np.asarray(pop[variable])


@pytest.fixture(scope="module")
def level3() -> tuple[pd.DataFrame, np.ndarray]:
    task = insbench.make_task(3, n_policies=2_000, dgp_seed=0, seed=0)
    return task.data.X, start_days(task)


# --- the canonical population --------------------------------------------------------


@pytest.mark.parametrize("variable", POPULATION_VARIABLES)
def test_population_pmfs_match_the_independent_implementation(variable: str) -> None:
    # rtol 1e-14 (spec §13.6): both sides evaluate the same closed forms with the same
    # scipy functions, so they agree to a few ulp (all terms positive, no cancellation
    # beyond the differences of CDFs that both sides take alike).
    table = population_table(variable)
    np.testing.assert_allclose(table.pmf, reference_pmf(variable), rtol=1e-14, atol=0)


def test_population_supports() -> None:
    assert population_table("driver_age").support == tuple(range(18, 91))
    assert population_table("licence_years").support == tuple(range(73))
    assert population_table("vehicle_age").support == tuple(range(31))
    assert population_table("area").support == CATEGORIES["area"]
    assert population_table("region").support == MAR_REGION_ORDER
    support = population_table("bonus_malus").support
    assert support == tuple(int(v) for v in population(1.0)["bonus_malus_values"])
    assert (support[0], support[-1]) == (50, 230)
    assert list(support) == sorted(set(support))


@pytest.mark.parametrize("variable", POPULATION_VARIABLES)
def test_midranks_follow_the_construction(variable: str) -> None:
    table = population_table(variable)
    # The tables against the construction applied to the reference pmfs (spec §13.6).
    np.testing.assert_allclose(
        table.midrank, reference_midranks(reference_pmf(variable)), rtol=1e-14, atol=0
    )
    np.testing.assert_array_equal(table.midrank, reference_midranks(table.pmf))
    # Strictly increasing (every atom has positive mass) and inside (-1, 1), each end at
    # one atom's mass from +-1: r_1 = P_1/C_m - 1 and r_m = 1 - P_m/C_m.
    assert (np.diff(table.midrank) > 0).all()
    assert table.midrank[0] > -1.0
    assert table.midrank[-1] < 1.0
    np.testing.assert_allclose(table.midrank[0] + 1.0, table.pmf[0], rtol=1e-9)
    np.testing.assert_allclose(1.0 - table.midrank[-1], table.pmf[-1], rtol=1e-9)


@pytest.mark.parametrize("variable", POPULATION_VARIABLES)
def test_midranks_have_mean_zero_exactly(variable: str) -> None:
    # E_P[r_V(V)] = 0 exactly; in float64 the sum of P_j r_j is a few ulp of 1.
    table = population_table(variable)
    assert abs(math.fsum(table.pmf * table.midrank)) < 1e-15
    assert abs(float(table.pmf @ table.midrank)) < 1e-15
    assert abs(math.fsum(table.pmf) - 1.0) < 1e-15


def test_start_term_is_minus_the_midrank_of_the_uniform_start_day() -> None:
    k = np.arange(timeline.N_START_DAYS)
    s = missingness._start_term(k)
    # Zero in exact arithmetic; the IEEE quotients (2k + 1)/1826 leave a few ulp.
    assert abs(math.fsum(s)) < 1e-15
    assert (np.diff(s) < 0).all()
    assert s.min() > -1.0
    assert s.max() < 1.0
    np.testing.assert_array_equal(s, 1.0 - (2 * k + 1) / 1826)
    np.testing.assert_allclose(s, -reference_midranks(np.full(k.size, 1 / k.size)), atol=1e-15)


def test_region_order_is_decreasing_median_density() -> None:
    medians = [REGION_MEDIANS[int(label[1:]) - 1] for label in MAR_REGION_ORDER]
    assert medians == sorted(REGION_MEDIANS, reverse=True)
    assert len(set(medians)) == 20  # no ties


def test_population_tables_are_cached_and_read_only() -> None:
    for variable in POPULATION_VARIABLES:
        table = population_table(variable)
        assert population_table(variable) is table
        assert not table.pmf.flags.writeable
        assert not table.midrank.flags.writeable
    with pytest.raises(ValueError, match="no population table for 'density'"):
        population_table("density")


# --- blocks and dtypes ---------------------------------------------------------------


def test_blocks_of_a_level_3_frame() -> None:
    blocks = missing_blocks(LEVEL3_COLUMNS)
    assert [block.name for block in blocks] == list(BLOCKS)
    columns = {block.name: block.columns for block in blocks}
    assert columns == {
        "licence": ("licence_years",),
        "history": ("bonus_malus",),
        "vehicle": ("vehicle_age", "vehicle_power", "vehicle_brand", "fuel", "vehicle_model"),
        "location": ("density", "area", "postcode"),
        "auxiliary": noise_columns(10),
    }
    for block in blocks:
        assert block.driver == MNAR_DRIVERS[block.name]
        assert block.direction == MNAR_DIRECTIONS[block.name]
        assert block.stream == f"corruption/missing/{block.name}"
    assert (MNAR_DIRECTIONS["licence"], MNAR_DIRECTIONS["history"]) == (-1, 1)
    assert (MNAR_DIRECTIONS["vehicle"], MNAR_DIRECTIONS["location"]) == (-1, -1)
    assert MNAR_DRIVERS["auxiliary"] is None
    assert MNAR_WEIGHT == 0.8


def test_blocks_follow_the_column_order_and_skip_absent_blocks() -> None:
    blocks = missing_blocks(["area", "region", "driver_age", "density", "aux_02", "aux_01"])
    assert blocks == (
        MissingBlock("location", ("area", "density"), "area", -1),
        MissingBlock("auxiliary", ("aux_02", "aux_01"), None, None),
    )
    assert missing_blocks(ANCHORS) == ()
    assert [block.name for block in missing_blocks(FEATURES)] == list(BLOCKS[:4])


def test_eligible_columns_are_every_column_but_the_anchors() -> None:
    eligible = eligible_columns(LEVEL3_COLUMNS)
    assert eligible == tuple(c for c in LEVEL3_COLUMNS if c not in ("driver_age", "region"))
    assert set(eligible) == {c for block in missing_blocks(LEVEL3_COLUMNS) for c in block.columns}


@pytest.mark.parametrize(
    ("columns", "message"),
    [
        ([*FEATURES, "exposure"], "'exposure', which is neither an anchor"),
        ([*FEATURES, "aux_1"], "'aux_1'"),
        ([*FEATURES, 3], "the column 3"),
        ([*FEATURES, "fuel"], "repeated column names"),
    ],
)
def test_blocks_reject_unknown_or_repeated_columns(columns: list[Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        missing_blocks(columns)


def test_max_missing_rate_is_the_bound_of_the_knob() -> None:
    # One source: the upper bound of missing_rate in config (spec §13.1).
    assert missingness.MAX_MISSING_RATE == config._V04_INTERVALS["missing_rate"][1] == 0.5


def test_dtypes_depend_on_the_rate_only() -> None:
    positive = missing_dtypes(LEVEL3_COLUMNS, 0.1)
    assert list(positive) == list(eligible_columns(LEVEL3_COLUMNS))
    for rate in (1e-300, 0.25, 0.5, np.float32(0.3), np.int64(0) + 0.4):
        assert missing_dtypes(LEVEL3_COLUMNS, rate) == positive
    assert all(positive[c] == "float64" for c in INTEGER_COLUMNS)
    categorical = {"vehicle_brand", "fuel", "area", "vehicle_model", "postcode"}
    assert {c for c, dtype in positive.items() if dtype == "category"} == categorical
    assert all(positive[c] == "float64" for c in ("density", *noise_columns(10)))
    zero = {**positive, **dict.fromkeys(INTEGER_COLUMNS, "int64")}
    for rate in (0, 0.0, -0.0, np.float64(0.0)):
        assert missing_dtypes(LEVEL3_COLUMNS, rate) == zero


def test_observed_dtypes_are_those_of_missing_dtypes(level3: tuple[pd.DataFrame, Any]) -> None:
    x, k = level3
    for rate in (0.0, 0.01, 0.5):
        for mechanism in MECHANISMS:
            masks = missing_masks(x, k, rate=rate, mechanism=mechanism, seed=0)
            observed = apply_missing(x, masks, rate=rate)
            expected = missing_dtypes(x.columns, rate)
            assert list(observed.columns) == list(x.columns)
            for column in x.columns:
                dtype = observed[column].dtype
                if column in expected and expected[column] != "category":
                    assert str(dtype) == expected[column]
                else:  # categoricals keep categories, order and flag; anchors are unchanged
                    assert dtype == x[column].dtype
                    if isinstance(dtype, pd.CategoricalDtype):
                        assert list(dtype.categories) == list(x[column].dtype.categories)
                        assert dtype.ordered == x[column].dtype.ordered


def test_integer_columns_turn_float_even_without_a_missing_value() -> None:
    x = frame(5, licence_years=np.arange(5))
    masks = {name: np.zeros(5, dtype=bool) for name in BLOCKS[:4]}
    observed = apply_missing(x, masks, rate=0.3)
    for column in INTEGER_COLUMNS:
        assert observed[column].dtype == np.float64
        np.testing.assert_array_equal(observed[column].to_numpy(), x[column].to_numpy())
    for column in ("vehicle_brand", "fuel", "density", "area", *ANCHORS):
        assert observed[column].dtype == x[column].dtype
        assert observed[column].equals(x[column])


# --- masks: structure ----------------------------------------------------------------


@pytest.mark.parametrize("mechanism", MECHANISMS)
def test_anchors_are_never_missing_and_blocks_are_joint(
    level3: tuple[pd.DataFrame, Any], mechanism: str
) -> None:
    x, k = level3
    masks = missing_masks(x, k, rate=0.5, mechanism=mechanism, seed=1)
    assert list(masks) == list(BLOCKS)
    observed = apply_missing(x, masks, rate=0.5)
    assert observed["driver_age"].dtype == np.int64
    assert observed["driver_age"].equals(x["driver_age"])
    assert observed["region"].equals(x["region"])
    assert not observed["region"].isna().any()
    for block in missing_blocks(x.columns):
        mask = masks[block.name]
        assert 0 < mask.sum() < mask.size
        for column in block.columns:
            np.testing.assert_array_equal(observed[column].isna().to_numpy(), mask)
            # Every value that is not missing is the clean value (an exact integer).
            kept = ~mask
            np.testing.assert_array_equal(
                observed[column].to_numpy()[kept].astype(x[column].to_numpy().dtype),
                x[column].to_numpy()[kept],
            )
    assert not x.isna().any().any()  # the input is not modified


@pytest.mark.parametrize("mechanism", MECHANISMS)
def test_probability_bounds_at_the_largest_rate(mechanism: str) -> None:
    # Every age x every region x the first and the last start day (MAR), and every value of
    # each MNAR driver: 0 < psi < 2 (spec §13.6), so 0 < pi = 0.5 psi < 1.
    ages = np.repeat(np.arange(18, 91), 40)
    regions = np.tile(np.repeat(np.array(MAR_REGION_ORDER), 2), 73)
    days = np.tile([0, timeline.N_START_DAYS - 1], 73 * 20)
    pi = missing_probabilities(
        frame(ages.size, driver_age=ages, region=regions), days, rate=0.5, mechanism=mechanism
    )
    for block, support in zip(BLOCKS[:4], DRIVER_SUPPORT.items(), strict=True):
        driver, values = support
        pi_driver = missing_probabilities(
            frame(len(values), **{driver: np.array(values)}),
            np.zeros(len(values), dtype=np.int64),
            rate=0.5,
            mechanism=mechanism,
        )
        pi[f"{block}_driver"] = pi_driver[block]
    for name, values in pi.items():
        assert (values > 0.0).all(), name
        assert (values < 1.0).all(), name
        if mechanism == "MNAR":  # psi in (1 - 0.8, 1 + 0.8)
            assert (values > 0.5 * 0.2).all(), name
            assert (values < 0.5 * 1.8).all(), name
        if mechanism == "MCAR":
            assert (values == 0.5).all()


@pytest.mark.parametrize("block", BLOCKS[:4])
def test_mnar_probability_is_monotone_in_its_driver(block: str) -> None:
    driver = MNAR_DRIVERS[block]
    assert driver is not None
    values = DRIVER_SUPPORT[driver]
    x = frame(len(values), **{driver: np.array(values)})
    k = np.zeros(len(values), dtype=np.int64)
    pi = missing_probabilities(x, k, rate=0.1, mechanism="MNAR")
    step = np.diff(pi[block])
    if MNAR_DIRECTIONS[block] == 1:
        assert (step > 0).all()  # strictly: every atom has mass
    else:
        assert (step < 0).all()
    # Exactly 1 + 0.8 sigma r of the driver's own mid-rank, one IEEE product with p.
    table = population_table(driver)
    expected = 0.1 * (1.0 + MNAR_WEIGHT * MNAR_DIRECTIONS[block] * table.midrank)
    np.testing.assert_array_equal(pi[block], expected)
    # The other blocks do not move with this driver, and auxiliary keeps psi = 1.
    for other in BLOCKS[:4]:
        if other != block:
            assert np.unique(pi[other]).size == 1


def test_auxiliary_has_the_rate_under_mcar_and_mnar(level3: tuple[pd.DataFrame, Any]) -> None:
    x, k = level3
    for mechanism in ("MCAR", "MNAR"):
        pi = missing_probabilities(x, k, rate=0.3, mechanism=mechanism)
        assert list(pi) == list(BLOCKS)
        assert (pi["auxiliary"] == 0.3).all()
        varying = [block for block, values in pi.items() if np.unique(values).size > 1]
        assert varying == ([] if mechanism == "MCAR" else list(BLOCKS[:4]))


def test_mar_probability_is_a_function_of_age_region_and_start_day_only(
    level3: tuple[pd.DataFrame, Any],
) -> None:
    x, k = level3
    n = len(x)
    other = insbench.make_task(3, n_policies=n, dgp_seed=1, seed=5).data.X.copy()
    other["driver_age"], other["region"] = x["driver_age"], x["region"]
    pi = missing_probabilities(x, k, rate=0.2, mechanism="MAR")
    pi_other = missing_probabilities(other, k, rate=0.2, mechanism="MAR")
    shared = pi["licence"]
    for block in BLOCKS:
        np.testing.assert_array_equal(pi[block], shared)  # the same for every block
        np.testing.assert_array_equal(pi_other[block], shared)
    # The formula, evaluated left to right: 1 + (r_age + r_reg + s_start) / 3.
    r_age = np.asarray(population_table("driver_age").midrank)[x["driver_age"].to_numpy() - 18]
    order = {label: j for j, label in enumerate(MAR_REGION_ORDER)}
    position = np.array([order[label] for label in x["region"].astype(str)])
    r_reg = np.asarray(population_table("region").midrank)[position]
    s = 1.0 - (2 * k + 1) / 1826
    np.testing.assert_array_equal(shared, 0.2 * (1.0 + (r_age + r_reg + s) / 3))
    # Each of the three drivers moves it: older, more rural and earlier miss more.
    base = frame(3, driver_age=[30, 60, 30], region=["R05", "R05", "R09"])
    pi_base = missing_probabilities(base, [900, 900, 900], rate=0.2, mechanism="MAR")["vehicle"]
    assert pi_base[1] > pi_base[0]
    assert pi_base[2] > pi_base[0]
    early = missing_probabilities(base, [0, 0, 0], rate=0.2, mechanism="MAR")["vehicle"]
    assert (early > pi_base).all()


# --- masks: streams ------------------------------------------------------------------


def test_no_stream_at_rate_zero_and_one_per_present_block(
    monkeypatch: pytest.MonkeyPatch, level3: tuple[pd.DataFrame, Any]
) -> None:
    x, k = level3
    created: list[tuple[Any, ...]] = []

    def spy(seed: int, root: str, *sub: str) -> np.random.Generator:
        created.append((root, *sub))
        return sample_stream(seed, root, *sub)

    monkeypatch.setattr(missingness, "sample_stream", spy)
    for mechanism in MECHANISMS:
        assert missing_masks(x, k, rate=0.0, mechanism=mechanism, seed=0) == {}
        assert missing_masks(x, k, rate=0, mechanism=mechanism, seed=0) == {}
    assert created == []
    for mechanism in MECHANISMS:
        created.clear()
        missing_masks(x, k, rate=0.1, mechanism=mechanism, seed=0)
        assert created == [("corruption", "missing", block) for block in BLOCKS]
    created.clear()
    base = x[list(FEATURES)]  # no hc or aux columns: no auxiliary stream
    missing_masks(base, k, rate=0.1, mechanism="MNAR", seed=0)
    assert created == [("corruption", "missing", block) for block in BLOCKS[:4]]


def test_masks_are_one_comparison_with_the_block_uniforms(
    level3: tuple[pd.DataFrame, Any],
) -> None:
    x, k = level3
    n = len(x)
    for mechanism in MECHANISMS:
        masks = missing_masks(x, k, rate=0.25, mechanism=mechanism, seed=7)
        pi = missing_probabilities(x, k, rate=0.25, mechanism=mechanism)
        for block, mask in masks.items():
            uniform = sample_stream(7, "corruption", "missing", block).random(n)
            np.testing.assert_array_equal(mask, uniform < pi[block])  # the same U for all
            assert mask.dtype == np.bool_
            assert not mask.flags.writeable


@pytest.mark.parametrize("mechanism", MECHANISMS)
def test_masks_are_prefix_stable(level3: tuple[pd.DataFrame, Any], mechanism: str) -> None:
    x, k = level3
    full = missing_masks(x, k, rate=0.3, mechanism=mechanism, seed=11)
    for m in (0, 1, 777):
        part = missing_masks(x.iloc[:m], k[:m], rate=0.3, mechanism=mechanism, seed=11)
        assert list(part) == list(full)
        for block, mask in part.items():
            np.testing.assert_array_equal(mask, full[block][:m])


@pytest.mark.parametrize("mechanism", MECHANISMS)
def test_masks_are_nested_across_rates(level3: tuple[pd.DataFrame, Any], mechanism: str) -> None:
    x, k = level3
    rates = (0.01, 0.05, 0.1, 0.2, 0.35, 0.5)
    masks = [missing_masks(x, k, rate=p, mechanism=mechanism, seed=2) for p in rates]
    for smaller, larger in itertools.pairwise(masks):
        for block in BLOCKS:
            assert not (smaller[block] & ~larger[block]).any()
    assert all(masks[-1][block].sum() > masks[0][block].sum() for block in BLOCKS)


def test_base_masks_do_not_depend_on_hc_or_noise_columns(
    level3: tuple[pd.DataFrame, Any],
) -> None:
    x, k = level3
    base = x[list(FEATURES)]
    for mechanism in MECHANISMS:
        full = missing_masks(x, k, rate=0.2, mechanism=mechanism, seed=4)
        alone = missing_masks(base, k, rate=0.2, mechanism=mechanism, seed=4)
        assert list(alone) == list(BLOCKS[:4])
        for block, mask in alone.items():
            np.testing.assert_array_equal(mask, full[block])


def test_masks_are_deterministic_and_depend_on_the_seed(
    level3: tuple[pd.DataFrame, Any],
) -> None:
    x, k = level3
    for mechanism in MECHANISMS:
        first = missing_masks(x, k, rate=0.2, mechanism=mechanism, seed=3)
        again = missing_masks(x.copy(), k.copy(), rate=0.2, mechanism=mechanism, seed=3)
        other = missing_masks(x, k, rate=0.2, mechanism=mechanism, seed=4)
        for block in BLOCKS:
            np.testing.assert_array_equal(first[block], again[block])
            assert not np.array_equal(first[block], other[block])
    # Python and numpy integer seeds and rates are the same stream and probability.
    a = missing_masks(x, k, rate=0.2, mechanism="MAR", seed=np.uint8(3))
    b = missing_masks(x, k, rate=np.float64(0.2), mechanism="MAR", seed=3)
    for block in BLOCKS:
        np.testing.assert_array_equal(a[block], b[block])


# --- rates (spec §13.12, level 3 at xi = 0) ------------------------------------------


@pytest.mark.parametrize("d", [0.0, 0.5, 1.0])
def test_every_eligible_column_is_missing_at_the_rate(d: float) -> None:
    # At covariate_drift 0 every eligible cell is exactly Bernoulli(p) (spec §13.6:
    # E_P[psi] = 1 by the exact mid-ranks, policies i.i.d.), so the share over n cells is
    # within 4 standard errors sqrt(p(1 - p)/n) of p with probability 1 - 6e-5 per block
    # (D-047; the columns of a block share one mask, and MCAR masks do not depend on d).
    # The marginals do not depend on d (spec §4), so the rate is exact at every d.
    n, p = 200_000, 0.1
    task = insbench.make_task(
        3, n_policies=n, dgp_seed=0, seed=0, overrides={"dependence_strength": d}
    )
    x, k = task.data.X, start_days(task)
    assert task.knobs["covariate_drift"] == 0.0
    bound = 4 * math.sqrt(p * (1 - p) / n)
    columns = eligible_columns(x.columns)
    assert len(columns) == 20
    for mechanism in MECHANISMS:
        observed = apply_missing(
            x, missing_masks(x, k, rate=p, mechanism=mechanism, seed=0), rate=p
        )
        share = observed[list(columns)].isna().mean()
        assert (share - p).abs().max() < bound, (mechanism, share.to_dict())
        assert not observed[list(ANCHORS)].isna().any().any()


# --- apply_missing -------------------------------------------------------------------


def test_apply_missing_is_a_shallow_copy_that_replaces_changed_columns() -> None:
    x = frame(4, density=[1.0, 2.0, 3.0, 4.0], fuel=["petrol", "diesel", "hybrid", "petrol"])
    masks = {
        "licence": np.array([True, False, False, False]),
        "history": np.zeros(4, dtype=bool),
        "vehicle": np.array([False, True, False, False]),
        "location": np.zeros(4, dtype=bool),
    }
    before = x.copy(deep=True)
    observed = apply_missing(x, masks, rate=0.2)
    assert observed is not x
    pd.testing.assert_frame_equal(x, before)  # X is not modified
    assert observed["licence_years"].isna().tolist() == [True, False, False, False]
    assert observed["fuel"].isna().tolist() == [False, True, False, False]
    assert observed["fuel"].dtype == x["fuel"].dtype
    assert observed["vehicle_power"].isna().tolist() == [False, True, False, False]
    assert observed["density"].equals(x["density"])
    assert observed["area"].equals(x["area"])
    # The categorical NaN is code -1 in the clean dtype.
    assert observed["fuel"].cat.codes.tolist() == [0, -1, 2, 0]
    zero = apply_missing(x, {}, rate=0.0)
    assert zero is not x
    pd.testing.assert_frame_equal(zero, x)


def test_apply_missing_masks_the_post_error_values() -> None:
    # The masks read the clean X; apply_missing receives the X after the input errors,
    # and a masked cell is NaN whatever its error.
    clean = frame(3, bonus_malus=[50, 60, 70])
    wrong = clean.copy()
    wrong["bonus_malus"] = np.array([100, 100, 70], dtype=np.int64)
    masks = {name: np.zeros(3, dtype=bool) for name in BLOCKS[:4]}
    masks["history"] = np.array([True, False, False])
    observed = apply_missing(wrong, masks, rate=0.1)
    assert observed["bonus_malus"].tolist()[1:] == [100.0, 70.0]
    assert math.isnan(observed["bonus_malus"].iloc[0])


# --- validation ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rate", "error", "message"),
    [
        (True, TypeError, "rate must be a real number, got True"),
        ("0.1", TypeError, "rate must be a real number, got '0.1'"),
        (float("nan"), ValueError, "rate must be a finite number"),
        (math.inf, ValueError, "rate must be a finite number"),
        (10**400, ValueError, "rate must be a finite number"),
        (0.7, ValueError, r"rate must be in \[0, 0.5\], got 0.7"),
        (-0.1, ValueError, r"rate must be in \[0, 0.5\]"),
    ],
)
def test_rate_validation(rate: Any, error: type[Exception], message: str) -> None:
    x = frame(2)
    with pytest.raises(error, match=message):
        missing_masks(x, [0, 0], rate=rate, mechanism="MCAR", seed=0)
    with pytest.raises(error, match=message):
        missing_dtypes(x.columns, rate)
    with pytest.raises(error, match=message):
        apply_missing(x, {}, rate=rate)


@pytest.mark.parametrize(
    ("mechanism", "error", "message"),
    [
        (3, TypeError, "mechanism must be a str, one of 'MCAR', 'MAR', 'MNAR', got 3"),
        (None, TypeError, "mechanism must be a str"),
        ("mnar", ValueError, "mechanism must be one of 'MCAR', 'MAR', 'MNAR'.*got 'mnar'"),
    ],
)
def test_mechanism_validation(mechanism: Any, error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        missing_masks(frame(2), [0, 0], rate=0.0, mechanism=mechanism, seed=0)
    with pytest.raises(error, match=message):
        missing_probabilities(frame(2), [0, 0], rate=0.1, mechanism=mechanism)


def test_mechanism_accepts_a_numpy_string() -> None:
    a = missing_masks(frame(3), [0, 1, 2], rate=0.4, mechanism=np.str_("MAR"), seed=0)
    b = missing_masks(frame(3), [0, 1, 2], rate=0.4, mechanism="MAR", seed=0)
    assert all(np.array_equal(a[block], b[block]) for block in b)


def test_frame_and_start_day_validation() -> None:
    x = frame(3)
    with pytest.raises(TypeError, match="X must be a pandas DataFrame, got dict"):
        missing_masks(dict(x), [0, 0, 0], rate=0.1, mechanism="MCAR", seed=0)
    with pytest.raises(ValueError, match=r"X lacks the base features \['area'\]"):
        missing_masks(x.drop(columns="area"), [0, 0, 0], rate=0.1, mechanism="MCAR", seed=0)
    with pytest.raises(ValueError, match="neither an anchor"):
        missing_masks(x.assign(foo=1.0), [0, 0, 0], rate=0.1, mechanism="MCAR", seed=0)
    with pytest.raises(TypeError, match="start_day must be an array of integers, got dtype"):
        missing_masks(x, [0.0, 1.0, 2.0], rate=0.1, mechanism="MCAR", seed=0)
    with pytest.raises(ValueError, match=r"start_day must have shape \(3,\)"):
        missing_masks(x, [0, 1], rate=0.1, mechanism="MCAR", seed=0)
    with pytest.raises(ValueError, match="start_day must be integers from 0 to 1825"):
        missing_masks(x, [0, 1, 1826], rate=0.1, mechanism="MCAR", seed=0)
    with pytest.raises(ValueError, match="start_day must be integers from 0 to 1825"):
        missing_masks(x, [0, -1, 2], rate=0.0, mechanism="MCAR", seed=0)
    with pytest.raises(TypeError, match="seed must be an int"):
        missing_masks(x, [0, 1, 2], rate=0.0, mechanism="MCAR", seed=1.0)
    with pytest.raises(ValueError, match="seed must be in"):
        missing_masks(x, [0, 1, 2], rate=0.1, mechanism="MCAR", seed=-1)


@pytest.mark.parametrize(
    ("columns", "mechanism", "error", "message"),
    [
        ({"bonus_malus": 52}, "MNAR", ValueError, r"X\['bonus_malus'\] has the value 52, which is"),
        ({"vehicle_age": 31}, "MNAR", ValueError, r"X\['vehicle_age'\] has the value 31,"),
        ({"licence_years": -1}, "MNAR", ValueError, r"X\['licence_years'\] has the value -1,"),
        ({"driver_age": 17}, "MAR", ValueError, r"X\['driver_age'\] has the value 17,"),
        ({"driver_age": 91}, "MAR", ValueError, r"X\['driver_age'\] has the value 91,"),
        ({"area": None}, "MNAR", ValueError, "'area' has a value outside its category list"),
        ({"region": None}, "MAR", ValueError, "'region' has a value outside its category list"),
    ],
)
def test_driver_values_outside_the_support_raise(
    columns: dict[str, Any], mechanism: str, error: type[Exception], message: str
) -> None:
    x = frame(2, **{name: [value, value] for name, value in columns.items()})
    with pytest.raises(error, match=message):
        missing_masks(x, [0, 0], rate=0.1, mechanism=mechanism, seed=0)
    # MCAR reads no driver, so the same frame passes.
    missing_masks(x, [0, 0], rate=0.1, mechanism="MCAR", seed=0)


def test_float_drivers_raise() -> None:
    x = frame(2)
    x["licence_years"] = x["licence_years"].astype(np.float64)
    with pytest.raises(TypeError, match=r"X\['licence_years'\] must hold the clean integers"):
        missing_masks(x, [0, 0], rate=0.1, mechanism="MNAR", seed=0)


def test_no_stream_before_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[tuple[Any, ...]] = []

    def spy(seed: int, root: str, *sub: str) -> np.random.Generator:
        created.append((root, *sub))
        return sample_stream(seed, root, *sub)

    monkeypatch.setattr(missingness, "sample_stream", spy)
    with pytest.raises(ValueError, match="not in its clean support"):
        missing_masks(frame(2, bonus_malus=52), [0, 0], rate=0.1, mechanism="MNAR", seed=0)
    assert created == []


def test_mask_validation() -> None:
    x = frame(3)
    good = {name: np.zeros(3, dtype=bool) for name in BLOCKS[:4]}
    with pytest.raises(TypeError, match="masks must be a mapping"):
        apply_missing(x, [np.zeros(3, dtype=bool)], rate=0.1)
    with pytest.raises(ValueError, match="masks must have exactly the blocks"):
        apply_missing(x, {"licence": good["licence"]}, rate=0.1)
    with pytest.raises(ValueError, match="masks must have exactly the blocks"):
        apply_missing(x, {**good, "auxiliary": np.zeros(3, dtype=bool)}, rate=0.1)
    with pytest.raises(ValueError, match=r"masks must have exactly the blocks \[\] at rate 0"):
        apply_missing(x, good, rate=0.0)
    with pytest.raises(TypeError, match=r"masks\['history'\] must be a bool array"):
        apply_missing(x, {**good, "history": np.zeros(3)}, rate=0.1)
    with pytest.raises(ValueError, match=r"masks\['history'\] must have shape \(3,\)"):
        apply_missing(x, {**good, "history": np.zeros(2, dtype=bool)}, rate=0.1)
    with pytest.raises(TypeError, match=r"X\['bonus_malus'\] must be numeric, got dtype"):
        apply_missing(x.assign(bonus_malus=x["bonus_malus"].astype(str)), good, rate=0.1)
    with pytest.raises(TypeError, match=r"X\['density'\] must be float64 or categorical"):
        apply_missing(
            x.assign(density=x["density"].astype(object)),
            {**good, "location": np.ones(3, dtype=bool)},
            rate=0.1,
        )


# --- hygiene -------------------------------------------------------------------------


def test_module_imports_no_claims_truth_or_world() -> None:
    # Spec §13.3 (D-143): the masks read clean observables only.
    forbidden = {"insbench.claims", "insbench.severity", "insbench.metrics", "insbench.world"}
    tree = ast.parse(Path(missingness.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
            imported.update(f"{node.module}.{alias.name}" for alias in node.names)
    assert not imported & forbidden
