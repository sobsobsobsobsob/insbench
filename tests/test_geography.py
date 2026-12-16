"""Tests of the postcode geometry, postcode_table and the postcode sampler (spec §12.5)."""

import json
import math
from collections import deque

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

from insbench import geography
from insbench.geography import (
    COPULA_CORRELATION,
    MAX_POSTCODES,
    MIN_POSTCODES,
    REGIONS,
    SIZE_TILT,
    check_n_postcodes,
    draw_postcodes,
    geometry,
    postcode_categorical,
    postcode_codes,
    postcode_table,
    reference_postcodes,
    region_quotas,
    sample_postcodes,
)
from insbench.portfolio import CATEGORIES
from insbench.portfolio import _region_probability as portfolio_region_probability
from insbench.rng import sample_stream, world_stream

SPREAD = (200, 201, 347, 999, 1234, 2000, 2718, 3141, 4321, 4999, 5000)
"""Numbers of postcodes checked in the fast tests: the ends, the preset and a few others."""


# --- independent reference implementations -------------------------------------------


def country_cells(n: int) -> list[tuple[int, int]]:
    """The first n lattice cells by (a^2 + b^2, -b, a), with a plain Python sort."""
    half = math.isqrt(n) + 2
    cells = [(a, b) for a in range(-half, half + 1) for b in range(-half, half + 1)]
    cells.sort(key=lambda cell: (cell[0] ** 2 + cell[1] ** 2, -cell[1], cell[0]))
    return cells[:n]


def apportion(n: int) -> tuple[list[int], float]:
    """Largest-remainder quotas and the gap between the last chosen and first left-out remainder."""
    p = portfolio_region_probability()
    share = [n * float(value) for value in p]
    floors = [math.floor(value) for value in share]
    remainders = [value - floor for value, floor in zip(share, floors, strict=True)]
    extra = n - sum(floors)
    order = sorted(range(20), key=lambda r: (-remainders[r], r))
    for r in order[:extra]:
        floors[r] += 1
    gap = remainders[order[extra - 1]] - remainders[order[extra]] if 0 < extra < 20 else math.inf
    return floors, gap


def connected(cells: set[tuple[int, int]]) -> bool:
    """4-connectivity by breadth-first search."""
    start = next(iter(cells))
    seen = {start}
    queue = deque([start])
    while queue:
        a, b = queue.popleft()
        for step in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cell = (a + step[0], b + step[1])
            if cell in cells and cell not in seen:
                seen.add(cell)
                queue.append(cell)
    return len(seen) == len(cells)


def check_geometry(n: int) -> None:
    """Exact quotas, connected regions, urban ranks and labels of one geometry."""
    geo = geometry(n)
    cells = country_cells(n)
    position = {cell: index for index, cell in enumerate(cells)}
    layout = list(zip(geo.col.tolist(), geo.row.tolist(), strict=True))
    assert sorted(layout) == sorted(cells)  # a partition of the country
    quotas, _ = apportion(n)
    assert list(geo.quotas) == quotas
    assert np.bincount(geo.region, minlength=20).tolist() == quotas
    assert np.all(np.diff(geo.region) >= 0)  # labels region by region
    for r in range(20):
        start, stop = geo.offsets[r], geo.offsets[r + 1]
        members = layout[start:stop]
        assert stop - start == quotas[r]
        assert connected(set(members)), (n, REGIONS[r])
        m = len(members)
        sum_a = sum(a for a, _ in members)
        sum_b = sum(b for _, b in members)
        keys = [((m * a - sum_a) ** 2 + (m * b - sum_b) ** 2, position[(a, b)]) for a, b in members]
        assert keys == sorted(keys)  # capital first, ties by country order
        assert geo.rank[start:stop].tolist() == list(range(1, m + 1))


# --- regions and validation ----------------------------------------------------------


def test_regions_match_the_portfolio():
    assert CATEGORIES["region"] == REGIONS
    assert np.array_equal(geography._region_probability(), portfolio_region_probability())


@pytest.mark.parametrize("value", [200, 5000, np.int64(2000), 2e3, np.float64(300.0)])
def test_check_n_postcodes_accepts(value):
    number = check_n_postcodes(value)
    assert type(number) is int
    assert number == int(value)


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (0, ValueError),
        (199, ValueError),
        (5001, ValueError),
        (-200, ValueError),
        (2000.5, ValueError),
        (math.nan, ValueError),
        (math.inf, ValueError),
        ("2000", TypeError),
        (True, TypeError),
        (None, TypeError),
        ([2000], TypeError),
    ],
)
def test_check_n_postcodes_refuses(value, error):
    with pytest.raises(error, match="n_postcodes must be an integer"):
        check_n_postcodes(value)


def test_messages_name_the_range():
    message = r"^n_postcodes must be an integer from 200 to 5000, got 0$"
    with pytest.raises(ValueError, match=message):
        postcode_table(0)
    assert (MIN_POSTCODES, MAX_POSTCODES) == (200, 5000)


# --- country, quotas, partition ------------------------------------------------------


def test_country_is_a_digital_disc():
    for n in (200, 2000, 5000):
        geo = geometry(n)
        assert sorted(zip(geo.col.tolist(), geo.row.tolist(), strict=True)) == sorted(
            country_cells(n)
        )


def test_extents():
    # Every country is a prefix of the country order, so one sort gives every extent.
    a, b = geography._country(MAX_POSTCODES)
    assert country_cells(MAX_POSTCODES) == list(zip(a.tolist(), b.tolist(), strict=True))
    k_a = np.maximum.accumulate(a) - np.minimum.accumulate(a) + 1
    k_b = np.maximum.accumulate(b) - np.minimum.accumulate(b) + 1
    valid = slice(MIN_POSTCODES - 1, MAX_POSTCODES)
    assert int(np.count_nonzero(k_a[valid] != k_b[valid])) == 174  # spec §12.5
    assert (int(k_a[249]), int(k_b[249])) == (17, 18)
    for n in SPREAD:
        assert geometry(n).extent == (int(k_a[n - 1]), int(k_b[n - 1]))
    assert geometry(2000).extent == (51, 51)
    assert geometry(2000).origin == (-25, -25)


def test_quotas_examples():
    quotas = region_quotas(2000)
    assert (quotas[0], quotas[-1], sum(quotas)) == (425, 39, 2000)
    assert region_quotas(200)[-1] == 4
    assert region_quotas(2000) == geometry(2000).quotas


def test_quota_remainders_are_well_separated():
    # The pow in p_r may differ in the last bit between platforms; a gap of 1e-9 between
    # the last remainder chosen and the first one left out keeps every quota the same.
    smallest = math.inf
    for n in range(MIN_POSTCODES, MAX_POSTCODES + 1):
        quotas, gap = apportion(n)
        assert geography._apportion(n).tolist() == quotas
        assert min(quotas) >= 4
        smallest = min(smallest, gap)
    assert smallest > 1e-9


@pytest.mark.parametrize("n", SPREAD)
def test_partition(n):
    check_geometry(n)


@pytest.mark.slow
def test_partition_every_valid_n():
    # About 15 s: exact quotas and connected regions for every n in 200 ... 5000.
    for n in range(MIN_POSTCODES, MAX_POSTCODES + 1):
        geo = geography._build_geometry(n)
        quotas, _ = apportion(n)
        assert list(geo.quotas) == quotas
        for r in range(20):
            start, stop = geo.offsets[r], geo.offsets[r + 1]
            assert geography._connected(geo.col[start:stop], geo.row[start:stop]), (n, r)


def test_small_countries_fail_as_documented():
    # The bisection fails for 18 values of n in 100 ... 125, the largest being 125.
    failing = []
    for n in range(100, 126):
        try:
            geography._build_geometry(n)
        except RuntimeError:
            failing.append(n)
    assert len(failing) == 18
    assert max(failing) == 125
    with pytest.raises(RuntimeError, match="no postcode"):
        geography._build_geometry(19)


def test_orderings_follow_the_box():
    a = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    b = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    wide = geography._orderings(a, b)
    assert len(wide) == 8
    assert wide[0].tolist() == [3, 0, 4, 1, 5, 2]  # O1: (a, -b)
    assert wide[1].tolist() == [0, 3, 1, 4, 2, 5]  # O2: (a, b)
    assert wide[2].tolist() == [3, 4, 5, 0, 1, 2]  # O3: (-b, a)
    assert wide[3].tolist() == [5, 4, 3, 2, 1, 0]  # O4: (-b, -a)
    for first, second in zip(wide[:4], wide[4:], strict=True):
        assert second.tolist() == first.tolist()[::-1]
    tall = geography._orderings(b, a)  # the transposed cells: taller than wide
    assert tall[0].tolist() == [2, 5, 1, 4, 0, 3]  # O3 first: north first, then west
    assert tall[2].tolist() == [2, 1, 0, 5, 4, 3]  # then O1: west first, then north


# --- sizes and thresholds ------------------------------------------------------------


def test_sizes_and_thresholds():
    geo = geometry(2000)
    for r in range(20):
        start, stop = geo.offsets[r], geo.offsets[r + 1]
        m = stop - start
        share = geo.probability[start:stop]
        assert math.isclose(float(share.sum()), 1.0, rel_tol=1e-12)
        assert np.all(np.diff(share) < 0)  # the capital is the largest
        thresholds = geo.thresholds[r]
        assert thresholds.shape == (m - 1,)
        assert np.all(np.diff(thresholds) > 0)
        # Phi(t_j) = S_j / S_{m-1}: the shares of j = 0..m-1 (rural first) accumulate.
        rural_first = share[::-1]
        assert np.allclose(ndtr(thresholds), np.cumsum(rural_first)[:-1], rtol=0, atol=1e-12)
        j = np.arange(m)
        size = np.exp(SIZE_TILT * geography.ndtri((j + 0.5) / m))
        assert np.allclose(rural_first, size / size.sum(), rtol=1e-12, atol=0)
    r01 = geo.probability[: geo.offsets[1]]
    assert round(float(r01.max() / r01.min())) == 21
    expected = 200_000 * portfolio_region_probability()[geo.region] * geo.probability
    assert (round(float(expected.min())), round(float(expected.max()))) == (19, 404)
    assert round(float(np.median(expected))) == 88


def test_geometry_is_cached_and_read_only():
    geo = geometry(2000)
    assert geometry(2000.0) is geo
    assert geometry(np.int64(2000)) is geo
    for array in (geo.region, geo.col, geo.row, geo.rank, geo.probability, *geo.thresholds):
        assert not array.flags.writeable
    assert geo.spacing == 1.0 / math.sqrt(2000)
    assert geo.labels[:2] == ("P00001", "P00002")
    assert geo.labels[-1] == "P02000"
    assert len(set(geo.labels)) == 2000


# --- postcode_table ------------------------------------------------------------------


@pytest.mark.parametrize("n", [200, 2000, 5000])
def test_postcode_table(n):
    table = postcode_table(n)
    geo = geometry(n)
    assert list(table.columns) == ["postcode", "region", "x", "y", "col", "row"]
    assert isinstance(table.index, pd.RangeIndex)
    assert table.index.equals(pd.RangeIndex(n))
    postcode = table["postcode"]
    assert isinstance(postcode.dtype, pd.CategoricalDtype)
    assert not postcode.cat.ordered
    assert list(postcode.cat.categories) == list(geo.labels)
    assert postcode.astype(str).tolist() == list(geo.labels)  # label order
    region = table["region"]
    assert isinstance(region.dtype, pd.CategoricalDtype)
    assert not region.cat.ordered
    assert list(region.cat.categories) == list(REGIONS)
    assert region.cat.codes.tolist() == geo.region.tolist()
    for name in ("x", "y"):
        assert table[name].dtype == np.float64
    for name in ("col", "row"):
        assert table[name].dtype == np.int64
    h = 1.0 / math.sqrt(n)
    assert np.array_equal(table["x"].to_numpy(), table["col"].to_numpy() * h)
    assert np.array_equal(table["y"].to_numpy(), table["row"].to_numpy() * h)
    assert table["col"].tolist() == geo.col.tolist()
    # The country has area n h^2 = 1 and is centred near the origin.
    assert abs(float(table["x"].mean())) < 2 * h
    assert abs(float(table["y"].mean())) < 2 * h


def test_postcode_table_is_new_on_every_call():
    first = postcode_table(200)
    first.loc[0, "col"] = 99
    first["x"] *= 2
    second = postcode_table(200)
    assert int(second.loc[0, "col"]) == int(geometry(200).col[0])
    assert np.array_equal(second["x"].to_numpy(), geometry(200).col * geometry(200).spacing)
    assert second is not postcode_table(200)


def test_neighbours_are_rook_adjacent():
    table = postcode_table(2000)
    cells = {(a, b): i for i, (a, b) in enumerate(zip(table["col"], table["row"], strict=True))}
    assert connected(set(cells))
    h = 1.0 / math.sqrt(2000)
    x, y = table["x"].to_numpy(), table["y"].to_numpy()
    pairs = [(i, cells[(a + 1, b)]) for (a, b), i in cells.items() if (a + 1, b) in cells]
    pairs += [(i, cells[(a, b + 1)]) for (a, b), i in cells.items() if (a, b + 1) in cells]
    first, second = np.array(pairs).T
    distance = np.hypot(x[second] - x[first], y[second] - y[first])
    assert len(pairs) == 3898  # 2 n minus the boundary
    assert np.allclose(distance, h, rtol=1e-12, atol=0)


# --- codes and the column ------------------------------------------------------------


def test_postcode_codes():
    labels = geometry(200).labels
    column = postcode_categorical([3, 0, 199], 200)
    assert list(column) == [labels[3], labels[0], labels[199]]
    assert not column.ordered
    assert postcode_codes(column, 200).tolist() == [3, 0, 199]
    assert postcode_codes(pd.Series(column), 200).tolist() == [3, 0, 199]
    assert postcode_codes(["P00004", "P00001"], 200).tolist() == [3, 0]
    shuffled = pd.Categorical(["P00004", "P00001"], categories=["P00004", "P00001"])
    assert postcode_codes(shuffled, 200).tolist() == [3, 0]
    assert postcode_codes(np.array([], dtype=object), 200).tolist() == []
    assert postcode_codes(column, 200).dtype == np.int64


@pytest.mark.parametrize("values", [["P00201"], ["R01"], ["P00001", "P5000"]])
def test_postcode_codes_refuses(values):
    with pytest.raises(ValueError, match="outside the labels of n_postcodes = 200"):
        postcode_codes(values, 200)


@pytest.mark.parametrize(
    "values",
    [
        ["P00001", None],
        ["P00001", np.nan],
        pd.Categorical(["P00001", None], categories=list(geometry(200).labels)),
        pd.Series(pd.Categorical([None, "P00002"], categories=list(geometry(200).labels))),
        pd.Categorical(["P00001", None]),
    ],
)
def test_postcode_codes_names_a_missing_value(values):
    # The same message as portfolio.vehicle_model_codes gives for a missing model.
    with pytest.raises(ValueError, match=r"^'postcode' has a missing value$"):
        postcode_codes(values, 200)


def test_postcode_categorical_refuses():
    with pytest.raises(ValueError, match="must lie in"):
        postcode_categorical([200], 200)
    with pytest.raises(ValueError, match="must lie in"):
        postcode_categorical([-1], 200)
    with pytest.raises(ValueError, match="integers"):
        postcode_categorical([0.0], 200)


# --- the sampler ---------------------------------------------------------------------


def portfolio_inputs(seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Regions by the inverse CDF of p_r and an independent latent normal."""
    cdf = np.cumsum(portfolio_region_probability())[:-1]
    uniform = sample_stream(seed, "features", "region").random(n)
    region = np.searchsorted(cdf, uniform, side="right").astype(np.int64)
    latent = sample_stream(seed, "features", "density").standard_normal(n)
    return region, latent


class Recorder:
    """A stream factory that records the streams it creates and the draws they make."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.calls: list[str] = []

    def __call__(self, name: str) -> np.random.Generator:
        self.calls.append(name)
        return sample_stream(self.seed, "features", name)


@pytest.mark.parametrize(
    ("d", "streams"),
    [
        (1.0, ["postcode"]),
        (0.0, ["postcode", "ghost_density"]),
        (0.5, ["postcode", "ghost_density", "couple_postcode"]),
    ],
)
def test_sampler_streams(d, streams):
    region, latent = portfolio_inputs(1, 500)
    recorder = Recorder(1)
    codes = sample_postcodes(recorder, region, latent, 2000, dependence_strength=d)
    assert recorder.calls == streams  # each stream once, only when used
    assert codes.dtype == np.int64
    assert np.array_equal(codes, draw_postcodes(1, region, latent, 2000, dependence_strength=d))


@pytest.mark.parametrize("d", [0.0, 0.3, 1.0])
def test_sampler_is_deterministic_and_prefix_stable(d):
    region, latent = portfolio_inputs(3, 3000)
    full = draw_postcodes(3, region, latent, 2000, dependence_strength=d)
    again = draw_postcodes(3, region, latent, 2000, dependence_strength=d)
    assert np.array_equal(full, again)
    prefix = draw_postcodes(3, region[:700], latent[:700], 2000, dependence_strength=d)
    assert np.array_equal(full[:700], prefix)
    other = draw_postcodes(4, region, latent, 2000, dependence_strength=d)
    assert not np.array_equal(full, other)


def test_sampler_follows_the_thresholds():
    region, latent = portfolio_inputs(5, 2000)
    geo = geometry(2000)
    position = geography._copula_position(
        lambda name: sample_stream(5, "features", name), latent, 1.0
    )
    codes = draw_postcodes(5, region, latent, 2000, dependence_strength=1.0)
    for i in range(0, 2000, 97):  # a sample of policies, one by one
        r = int(region[i])
        urban = int(np.count_nonzero(geo.thresholds[r] <= position[i]))
        assert codes[i] == geo.offsets[r] + geo.quotas[r] - urban - 1
    # U* is the copula with sqrt(1 - rho^2) written rho * rho.
    noise = sample_stream(5, "features", "postcode").standard_normal(2000)
    residual = math.sqrt(1.0 - COPULA_CORRELATION * COPULA_CORRELATION)
    assert np.array_equal(position, COPULA_CORRELATION * latent + residual * noise)


def test_sampler_monotone_in_the_latent_position():
    # At d = 1 and with the same noise, a denser position never gets a more rural postcode.
    n = 4000
    region = np.full(n, 0, dtype=np.int64)
    noise_free = np.linspace(-4.0, 4.0, n)
    stream = lambda name: sample_stream(9, "features", name)  # noqa: E731
    low = sample_postcodes(stream, region, noise_free, 2000, dependence_strength=1.0)
    high = sample_postcodes(stream, region, noise_free + 0.5, 2000, dependence_strength=1.0)
    geo = geometry(2000)
    assert np.all(geo.rank[high] <= geo.rank[low])


@pytest.mark.parametrize("d", [0.0, 0.5, 1.0])
def test_sampler_nests_in_the_region(d):
    region, latent = portfolio_inputs(6, 20_000)
    for n in (200, 5000):
        codes = draw_postcodes(6, region, latent, n, dependence_strength=d)
        assert np.array_equal(geometry(n).region[codes], region)


@pytest.mark.parametrize("d", [1.0, 0.5])
def test_sampler_shares(d):
    # Pr(postcode | region) = pi exactly. Given the region counts, Pearson's statistic over
    # the 200 postcodes has df = 200 - 20 and sd sqrt(2 df) (expected counts >= 80, so the
    # chi-square approximation holds); 4 sd bound the deviation from df.
    n_policies = 200_000
    region, latent = portfolio_inputs(7, n_policies)
    geo = geometry(200)
    codes = draw_postcodes(7, region, latent, 200, dependence_strength=d)
    counts = np.bincount(codes, minlength=200)
    expected = np.bincount(region, minlength=20)[geo.region] * geo.probability
    assert float(expected.min()) > 80
    statistic = float(np.sum((counts - expected) ** 2 / expected))
    df = 200 - 20
    assert abs(statistic - df) < 4 * math.sqrt(2 * df)


@pytest.mark.parametrize("d", [0.0, 0.5, 1.0])
def test_copula_correlation(d):
    # corr(Z, U*) = d rho_c. The sd of a sample correlation r is about (1 - r^2) / sqrt(N);
    # 4 of them bound the error.
    n_policies = 200_000
    _, latent = portfolio_inputs(8, n_policies)
    position = geography._copula_position(
        lambda name: sample_stream(8, "features", name), latent, d
    )
    target = d * COPULA_CORRELATION
    correlation = float(np.corrcoef(latent, position)[0, 1])
    assert abs(correlation - target) < 4 * (1 - target**2) / math.sqrt(n_policies)
    assert abs(float(position.std()) - 1.0) < 4 * math.sqrt(0.5 / n_policies)  # sd of an sd


def test_coupled_policies_stay_coupled():
    # The indicators do not depend on d: a policy that uses its own Z at d = 0.3 uses it at
    # 0.6 too, with the same noise, so its position is the same.
    _, latent = portfolio_inputs(10, 5000)
    stream = lambda name: sample_stream(10, "features", name)  # noqa: E731
    small = geography._copula_position(stream, latent, 0.3)
    large = geography._copula_position(stream, latent, 0.6)
    full = geography._copula_position(stream, latent, 1.0)
    kept = small == full
    # A policy is coupled at d = 0.3 with probability 0.3, independently; an uncoupled one
    # equals its d = 1 position with probability 0 (continuous noise). So the share kept is
    # a binomial proportion, within 4 standard errors sqrt(0.3 * 0.7 / 5000) of 0.3.
    assert abs(float(kept.mean()) - 0.3) < 4 * math.sqrt(0.3 * 0.7 / kept.size)
    assert np.all(large[kept] == full[kept])


def test_reference_postcodes_use_the_world_stream_at_d_1():
    region, latent = portfolio_inputs(11, 1000)
    calls = []

    def stream(name: str) -> np.random.Generator:
        calls.append(name)
        return world_stream(11, "ref", name)

    expected = sample_postcodes(stream, region, latent, 2000, dependence_strength=1.0)
    assert calls == ["postcode"]
    assert np.array_equal(reference_postcodes(11, region, latent, 2000), expected)
    assert not np.array_equal(
        expected, draw_postcodes(11, region, latent, 2000, dependence_strength=1.0)
    )


def test_sampler_validation():
    region, latent = portfolio_inputs(12, 10)
    draw = draw_postcodes
    with pytest.raises(ValueError, match="region codes"):
        draw(0, region + 20, latent, 200, dependence_strength=1.0)
    with pytest.raises(ValueError, match="region codes"):
        draw(0, region - 1 - region.max(), latent, 200, dependence_strength=1.0)
    with pytest.raises(ValueError, match="integer region codes"):
        draw(0, region.astype(float), latent, 200, dependence_strength=1.0)
    with pytest.raises(ValueError, match="one value per policy"):
        draw(0, region, latent[:5], 200, dependence_strength=1.0)
    with pytest.raises(ValueError, match="finite"):
        draw(0, region, np.where(region == region[0], np.nan, latent), 200, dependence_strength=1.0)
    with pytest.raises(ValueError, match=r"dependence_strength must be in \[0, 1\]"):
        draw(0, region, latent, 200, dependence_strength=1.5)
    with pytest.raises(ValueError, match=r"dependence_strength must be in \[0, 1\]"):
        draw(0, region, latent, 200, dependence_strength=math.nan)
    with pytest.raises(TypeError, match="dependence_strength"):
        draw(0, region, latent, 200, dependence_strength=True)
    with pytest.raises(ValueError, match="n_postcodes"):
        draw(0, region, latent, 100, dependence_strength=1.0)
    with pytest.raises(TypeError, match="seed"):
        draw("0", region, latent, 200, dependence_strength=1.0)
    empty = draw(0, region[:0], latent[:0], 200, dependence_strength=0.5)
    assert empty.shape == (0,)


def test_sampler_checks_the_stream_length():
    region, latent = portfolio_inputs(13, 10)

    def short(name: str) -> np.random.Generator:
        generator = sample_stream(13, "features", name)

        class Short:
            def standard_normal(self, n: int) -> np.ndarray:
                return generator.standard_normal(n - 1)

        return Short()  # type: ignore[return-value]

    with pytest.raises(ValueError, match="returned shape"):
        sample_postcodes(short, region, latent, 200, dependence_strength=1.0)


def test_dag_entry():
    entry = geography.postcode_dag_entry(200)
    assert list(entry) == [
        "dtype",
        "categories",
        "parents",
        "definition",
        "parameters",
        "coupling",
        "stream",
    ]
    assert entry["dtype"] == "categorical"
    assert entry["categories"] == list(geometry(200).labels)
    assert entry["parents"] == ["region", "density"]
    assert entry["parameters"] == {
        "n_postcodes": 200,
        "rho": 0.95,
        "size_tilt": 0.5,
        "quotas": list(region_quotas(200)),
    }
    assert entry["coupling"]["parent"] == "density"
    assert entry["coupling"]["indicator_stream"] == geography.COUPLING_STREAM == "couple_postcode"
    assert entry["coupling"]["ghost_stream"] == geography.GHOST_STREAM == "ghost_density"
    assert entry["stream"] == geography.POSTCODE_STREAM == "postcode"
    assert json.loads(json.dumps(entry)) == entry
    entry["categories"].append("P99999")
    assert len(geography.postcode_dag_entry(200)["categories"]) == 200
