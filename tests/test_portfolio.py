import functools
import hashlib
import json
import math
import re

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy import optimize, stats

from insbench import portfolio
from insbench.portfolio import (
    CATEGORICAL_FEATURES,
    CATEGORIES,
    DESIGN_COLUMNS,
    DESIGN_SLICES,
    FEATURE_RANGE,
    FEATURES,
    LINEAR_SIGN,
    NOISE_BASES,
    NUMERIC_FEATURES,
    ORDERED_FEATURES,
    TRANSFORM_FORMULA,
    TRANSFORM_RANGE,
    category_codes,
    feature_dag,
    linear_design,
    linear_predictor,
    noise_columns,
    sample_exposure,
    sample_features,
    sample_noise_features,
    transform,
)
from insbench.rng import sample_stream, world_stream

INT_COLUMNS = ["driver_age", "licence_years", "bonus_malus", "vehicle_age", "vehicle_power"]
CAT_COLUMNS = ["vehicle_brand", "fuel", "region", "area"]
STREAM_NAMES = [name for name in FEATURES if name != "area"]
D_GRID = [0.0, 0.25, 0.37, 0.5, 0.9, 1.0]

# Coupled feature -> parent (spec §4), and the streams of the couplings.
COUPLINGS = {
    "bonus_malus": "licence_years",
    "vehicle_power": "driver_age",
    "vehicle_brand": "vehicle_power",
    "fuel": "vehicle_age",
    "density": "region",
}
COUPLE_STREAMS = [f"couple_{child}" for child in COUPLINGS]
GHOST_STREAMS = [f"ghost_{parent}" for parent in COUPLINGS.values()]
ALL_STREAMS = STREAM_NAMES + COUPLE_STREAMS + GHOST_STREAMS

# Descendants of each stream in the DAG at d = 1 (the stream's own column included).
AFFECTS = {
    "driver_age": {"driver_age", "licence_years", "bonus_malus", "vehicle_power", "vehicle_brand"},
    "licence_years": {"licence_years", "bonus_malus"},
    "bonus_malus": {"bonus_malus"},
    "vehicle_age": {"vehicle_age", "fuel"},
    "vehicle_power": {"vehicle_power", "vehicle_brand"},
    "vehicle_brand": {"vehicle_brand"},
    "fuel": {"fuel"},
    "region": {"region", "density", "area"},
    "density": {"density", "area"},
    **{name: set() for name in COUPLE_STREAMS + GHOST_STREAMS},  # not used at d = 1
}
# With 0 < d < 1 a coupling stream changes its feature and the descendants of that
# feature; a ghost parent changes the coupled child (and its descendants) only.
AFFECTS_PARTIAL = {
    **AFFECTS,
    "couple_bonus_malus": {"bonus_malus"},
    "couple_vehicle_power": {"vehicle_power", "vehicle_brand"},
    "couple_vehicle_brand": {"vehicle_brand"},
    "couple_fuel": {"fuel"},
    "couple_density": {"density", "area"},
    "ghost_licence_years": {"bonus_malus"},
    "ghost_driver_age": {"vehicle_power", "vehicle_brand"},
    "ghost_vehicle_power": {"vehicle_brand"},
    "ghost_vehicle_age": {"fuel"},
    "ghost_region": {"density", "area"},
}
# At d = 0 only the logical constraints remain; every coupled feature uses its ghost
# (so the ghost age changes the power, but the brand follows the power's own ghost).
AFFECTS_AT_ZERO = {
    **AFFECTS_PARTIAL,
    **{name: {name} for name in STREAM_NAMES},
    "driver_age": {"driver_age", "licence_years"},
    "density": {"density", "area"},
    "ghost_driver_age": {"vehicle_power"},
    **{name: set() for name in COUPLE_STREAMS},  # not used at d = 0
}


def affects(d):
    return AFFECTS if d == 1.0 else AFFECTS_AT_ZERO if d == 0.0 else AFFECTS_PARTIAL


def used_streams(d):
    """The sub-streams that sample_features uses at dependence strength d."""
    return STREAM_NAMES + (GHOST_STREAMS if d < 1 else []) + (COUPLE_STREAMS if 0 < d < 1 else [])


def feature_stream(seed=0):
    return lambda name: sample_stream(seed, "features", name)


def exposure_stream(seed=0):
    return lambda name: sample_stream(seed, "exposure", name)


def draw(n=2_000, d=1.0, seed=0):
    return sample_features(feature_stream(seed), n, dependence_strength=d)


def swapped(names, seed=0, other=1):
    """A stream factory that takes the streams in `names` from another seed."""
    return lambda name: sample_stream(other if name in names else seed, "features", name)


class Recorder:
    """Wraps a generator and logs every sampling call as (stream, method, shape of the result).

    The children of ``spawn`` are wrapped too, as streams named ``<stream>[<i>]``.
    """

    def __init__(self, generator, name, log):
        self._generator, self._name, self._log = generator, name, log

    def __getattr__(self, method):
        def call(*args, **kwargs):
            out = getattr(self._generator, method)(*args, **kwargs)
            self._log.append((self._name, method, np.shape(out)))
            if method == "spawn":
                out = [
                    Recorder(child, f"{self._name}[{i}]", self._log) for i, child in enumerate(out)
                ]
            return out

        return call


class Fixed:
    """Stands in for a generator: every sampling method returns the prepared values."""

    def __init__(self, values):
        self._values = np.asarray(values)

    def __getattr__(self, method):
        return lambda *args, **kwargs: self._values.copy()


def changed_columns(a, b):
    return {name for name in a.columns if not a[name].equals(b[name])}


def exact_digest(frame):
    """SHA-256 of the integer columns and of the labels of the categorical columns."""
    h = hashlib.sha256()
    for name in INT_COLUMNS:
        h.update(np.ascontiguousarray(frame[name].to_numpy(), dtype="<i8").tobytes())
    for name in CAT_COLUMNS:
        h.update(",".join(frame[name].astype(object)).encode("ascii"))
    return h.hexdigest()


# --- an independent implementation of spec §4: exact population distributions ----------

REGION_MEDIANS = [
    1200, 45, 300, 90, 2500, 150, 60, 700, 35, 220, 400, 80, 1600, 120, 55, 500, 260, 70, 900, 180
]  # fmt: skip
BRAND_SHARES = [12, 10, 9, 8, 7, 6, 5, 4, 3, 3, 2, 1]
BRAND_SLOPES = [-0.6, -0.4, -0.3, -0.2, -0.1, 0, 0, 0.1, 0.2, 0.3, 0.5, 0.8]
AREA_EDGES = [50, 200, 500, 2000, 10000]


def spec_bonus_malus_table():
    """T[l, k] literally as in spec §4.1, for l = 0..72 and k = 0..8."""
    table = np.zeros((73, 9), dtype=np.int64)
    for years in range(73):
        for claims in range(9):
            b = 100
            for _ in range(min(years, 13)):
                b = max(50, math.floor(95 * b / 100))
            for _ in range(claims):
                b = min(230, math.floor(125 * b / 100))
            table[years, claims] = b
    return table


def moments(values, probability):
    values = np.asarray(values, dtype=float)
    mean = float(np.dot(probability, values))
    return mean, math.sqrt(float(np.dot(probability, (values - mean) ** 2)))


@functools.cache
def population(d=1.0):
    """Exact distributions of the features at dependence strength d (spec §4).

    The coupling formulas are those of full dependence. A coupled child uses its
    actual parent with probability d and otherwise an independent draw from the
    parent's marginal, so every marginal is the same at every d, and the joint table
    of a child and its parent is ``d * coupled + (1 - d) * product of the marginals``.
    """
    pop = {}
    # driver_age = min(90, 18 + floor(73 B)): P(A = 18 + k) = F(k + 1 / 73) - F(k / 73).
    p_age = np.diff(stats.beta(2.0, 3.2).cdf(np.arange(74) / 73))
    pop["driver_age"] = p_age
    # licence_years = max(0, A - 18 - J), J = floor(E), P(J = j) = e^(-j/3) - e^(-(j+1)/3).
    # Not a coupling: the same at every d.
    joint = np.zeros((73, 73))
    for a in range(73):
        years = np.arange(1, a + 1)
        delay = a - years
        joint[a, years] = p_age[a] * (np.exp(-delay / 3) - np.exp(-(delay + 1) / 3))
        joint[a, 0] = p_age[a] * math.exp(-a / 3)  # P(J >= a)
    pop["age_licence"] = joint
    p_licence = joint.sum(axis=0)
    pop["licence_years"] = p_licence
    # bonus_malus = T[L, K], K = min(8, Poisson(0.20 + 0.15 [L < 3])) for the licence L used.
    table = spec_bonus_malus_table()
    licence = np.arange(73)
    rate = 0.20 + 0.15 * (licence < 3)
    p_claims = stats.poisson.pmf(np.arange(9)[None, :], rate[:, None])
    p_claims[:, 8] = stats.poisson.sf(7, rate)
    values = np.unique(table)
    licence_bm = np.zeros((73, values.size))
    for claims in range(9):
        np.add.at(
            licence_bm,
            (licence, np.searchsorted(values, table[licence, claims])),
            p_licence * p_claims[:, claims],
        )
    pop["bonus_malus_values"] = values
    pop["bonus_malus"] = licence_bm.sum(axis=0)
    pop["licence_bonus_malus"] = mix(d, licence_bm)
    # vehicle_age = min(30, floor(G)), G ~ Gamma(1.6, scale 4.5).
    gamma = stats.gamma(1.6, scale=4.5)
    cdf = gamma.cdf(np.arange(31))
    pop["vehicle_age"] = np.append(np.diff(cdf), gamma.sf(30))
    # vehicle_power = 4 + Binomial(11, p), logit p = logit 0.22 + 0.25 (A - 45) / 14.
    logit = math.log(0.22 / 0.78) + 0.25 * (np.arange(18, 91) - 45) / 14
    pop["power_given_age"] = stats.binom.pmf(
        np.arange(12)[None, :], 11, (1 / (1 + np.exp(-logit)))[:, None]
    )
    age_power = p_age[:, None] * pop["power_given_age"]
    pop["vehicle_power"] = age_power.sum(axis=0)
    pop["age_power"] = mix(d, age_power)
    # vehicle_brand: Pr(b | P) proportional to pi_b exp(alpha_b (P - 6.4) / 2).
    weight = np.array(BRAND_SHARES)[None, :] * np.exp(
        np.array(BRAND_SLOPES)[None, :] * (np.arange(4, 16)[:, None] - 6.4) / 2
    )
    pop["brand_given_power"] = weight / weight.sum(axis=1, keepdims=True)
    power_brand = pop["vehicle_power"][:, None] * pop["brand_given_power"]
    pop["vehicle_brand"] = power_brand.sum(axis=0)
    pop["power_brand"] = mix(d, power_brand)
    # fuel: logits relative to petrol, diesel 0.1 + 0.04 (V - 7), hybrid -2.0 - 0.30 (V - 3).
    v = np.arange(31)
    weight = np.exp(np.stack([0 * v, 0.1 + 0.04 * (v - 7), -2.0 - 0.30 * (v - 3)], axis=1))
    pop["fuel_given_vehicle_age"] = weight / weight.sum(axis=1, keepdims=True)
    vehicle_age_fuel = pop["vehicle_age"][:, None] * pop["fuel_given_vehicle_age"]
    pop["fuel"] = vehicle_age_fuel.sum(axis=0)
    pop["vehicle_age_fuel"] = mix(d, vehicle_age_fuel)
    # region: Pr(r) proportional to r^-0.8.
    p_region = np.arange(1, 21) ** -0.8
    p_region = p_region / p_region.sum()
    pop["region"] = p_region
    # density: log D = m_r + 1.1 Z for the region r used, clipped to [1, 30000].
    mu = np.log(REGION_MEDIANS)
    pop["log_density_mean_by_region"] = mu
    sigma, low, high = 1.1, 0.0, math.log(30000)

    def log_density_cdf(x):  # of the unclipped mixture; equal to the clipped one inside (0, high)
        z = (np.asarray(x, dtype=float)[..., None] - mu) / sigma
        return np.dot(stats.norm.cdf(z), p_region)

    pop["log_density_cdf"] = log_density_cdf
    cdf = stats.norm.cdf((np.log(AREA_EDGES)[None, :] - mu[:, None]) / sigma)
    area_given_region = np.diff(cdf, axis=1, prepend=0.0, append=1.0)
    region_area = p_region[:, None] * area_given_region
    pop["area"] = region_area.sum(axis=0)
    pop["region_area"] = mix(d, region_area)
    # Moments of the censored normal clip(log D, low, high) in each region, then of the mixture.
    alpha, beta = (low - mu) / sigma, (high - mu) / sigma
    below, above = stats.norm.cdf(alpha), stats.norm.sf(beta)
    inside = 1 - below - above
    pdf_a, pdf_b = stats.norm.pdf(alpha), stats.norm.pdf(beta)
    first = low * below + high * above + mu * inside + sigma * (pdf_a - pdf_b)
    second = (
        low**2 * below
        + high**2 * above
        + (mu**2 + sigma**2) * inside
        + sigma * ((low + mu) * pdf_a - (high + mu) * pdf_b)
    )
    pop["log_density_mean_given_region"] = first
    mean = float(np.dot(p_region, first))
    variance = float(np.dot(p_region, second)) - mean**2
    pop["log_density_moments"] = (mean, math.sqrt(variance))
    return pop


def mix(d, coupled):
    """Joint table of parent (rows) and child (columns) when a share d is coupled."""
    return d * coupled + (1 - d) * np.outer(coupled.sum(axis=1), coupled.sum(axis=0))


def covariance(table, rows, columns):
    """Covariance of two variables with joint table `table` and values `rows`, `columns`."""
    rows, columns = np.asarray(rows, dtype=float), np.asarray(columns, dtype=float)
    row_mean = float(np.dot(table.sum(axis=1), rows))
    column_mean = float(np.dot(table.sum(axis=0), columns))
    return float(np.sum(table * np.outer(rows - row_mean, columns - column_mean)))


# Functions g(child) of the categorical children used for covariances: the brand code
# (the power slopes of the brands increase with the code) and the hybrid indicator
# (the fuel code mixes the opposite age trends of diesel and hybrid).
BRAND_SCORE = np.arange(12)
HYBRID = np.array([0, 0, 1])


def edge_covariances(d):
    """Exact Cov(h(parent), g(child)) of each coupled edge at d.

    h and g are the values of integer features, `BRAND_SCORE` and `HYBRID`; for
    region -> density, h(r) = m_r and g = log(density).
    """
    pop = population(d)
    out = {
        "bonus_malus": covariance(
            pop["licence_bonus_malus"], np.arange(73), pop["bonus_malus_values"]
        ),
        "vehicle_power": covariance(pop["age_power"], np.arange(18, 91), np.arange(4, 16)),
        "vehicle_brand": covariance(pop["power_brand"], np.arange(4, 16), BRAND_SCORE),
        "fuel": covariance(pop["vehicle_age_fuel"], np.arange(31), HYBRID),
    }
    # Given the region used, E[log D] is the censored-normal mean of that region.
    mu, p_region = pop["log_density_mean_by_region"], pop["region"]
    centred = mu - float(np.dot(p_region, mu))
    log_mean = pop["log_density_moments"][0]
    conditional = pop["log_density_mean_given_region"] - log_mean
    out["density"] = d * float(np.sum(p_region * centred * conditional))
    return out


def edge_correlations(d):
    """Exact correlations of the pairs of `edge_covariances`."""
    pop = population(d)
    sd = {  # (sd of h(parent), sd of g(child))
        "bonus_malus": (
            moments(np.arange(73), pop["licence_years"])[1],
            moments(pop["bonus_malus_values"], pop["bonus_malus"])[1],
        ),
        "vehicle_power": (
            moments(np.arange(18, 91), pop["driver_age"])[1],
            moments(np.arange(4, 16), pop["vehicle_power"])[1],
        ),
        "vehicle_brand": (
            moments(np.arange(4, 16), pop["vehicle_power"])[1],
            moments(BRAND_SCORE, pop["vehicle_brand"])[1],
        ),
        "fuel": (
            moments(np.arange(31), pop["vehicle_age"])[1],
            moments(HYBRID, pop["fuel"])[1],
        ),
        "density": (
            moments(pop["log_density_mean_by_region"], pop["region"])[1],
            pop["log_density_moments"][1],
        ),
    }
    return {
        child: value / (sd[child][0] * sd[child][1]) for child, value in edge_covariances(d).items()
    }


def density_quantile(d, q):
    cdf = population(d)["log_density_cdf"]
    return math.exp(optimize.brentq(lambda x: float(cdf(x)) - q, -30.0, 40.0, xtol=1e-13))


def partial_days_pmf():
    """P(days = 1..364) of a partial term: days = 1 + min(363, floor(364 Beta(0.9, 1.3)))."""
    return np.diff(stats.beta(0.9, 1.3).cdf(np.arange(365) / 364))


# --- schema --------------------------------------------------------------------------


def test_feature_schema():
    assert FEATURES == (
        "driver_age",
        "licence_years",
        "bonus_malus",
        "vehicle_age",
        "vehicle_power",
        "vehicle_brand",
        "fuel",
        "region",
        "density",
        "area",
    )
    assert NUMERIC_FEATURES == (
        "driver_age",
        "licence_years",
        "bonus_malus",
        "vehicle_age",
        "vehicle_power",
        "density",
    )
    assert CATEGORICAL_FEATURES == ("vehicle_brand", "fuel", "region")
    assert CATEGORIES["vehicle_brand"] == tuple(f"B{i:02d}" for i in range(1, 13))
    assert CATEGORIES["fuel"] == ("petrol", "diesel", "hybrid")
    assert CATEGORIES["region"] == tuple(f"R{i:02d}" for i in range(1, 21))
    assert CATEGORIES["area"] == ("A", "B", "C", "D", "E", "F")
    assert frozenset({"area"}) == ORDERED_FEATURES
    assert set(CATEGORIES) | set(NUMERIC_FEATURES) | {"driver_age"} == set(FEATURES)
    assert dict(LINEAR_SIGN) == {
        "driver_age": -1,
        "licence_years": -1,
        "bonus_malus": 1,
        "vehicle_age": -1,
        "vehicle_power": 1,
        "density": 1,
    }
    assert dict(TRANSFORM_FORMULA) == {
        "driver_age": "x",
        "licence_years": "x",
        "bonus_malus": "log(x / 100)",
        "vehicle_age": "x",
        "vehicle_power": "x",
        "density": "log(x)",
    }


def test_ranges():
    assert dict(FEATURE_RANGE) == {
        "driver_age": (18.0, 90.0),
        "licence_years": (0.0, 72.0),
        "bonus_malus": (50.0, 230.0),
        "vehicle_age": (0.0, 30.0),
        "vehicle_power": (4.0, 15.0),
        "density": (1.0, 30000.0),
    }
    assert tuple(TRANSFORM_RANGE) == NUMERIC_FEATURES
    for name in NUMERIC_FEATURES:
        low, high = TRANSFORM_RANGE[name]
        assert type(low) is float
        assert type(high) is float
        expected = transform(name, FEATURE_RANGE[name])
        np.testing.assert_allclose([low, high], expected, rtol=2e-16, atol=0)
    # The logarithmic ends are literals, not libm calls; they agree with math.log.
    assert TRANSFORM_RANGE["bonus_malus"] == pytest.approx(
        (math.log(0.5), math.log(2.3)), rel=3e-16
    )
    assert TRANSFORM_RANGE["density"] == pytest.approx((0.0, math.log(30000)), rel=3e-16)


def test_schema_constants_are_read_only():
    for table in (CATEGORIES, TRANSFORM_FORMULA, LINEAR_SIGN, FEATURE_RANGE, TRANSFORM_RANGE):
        with pytest.raises(TypeError):
            table["driver_age"] = None
    with pytest.raises(TypeError):
        DESIGN_SLICES["x"] = slice(0, 1)  # type: ignore[index]
    for constant in (FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES, DESIGN_COLUMNS, NOISE_BASES):
        assert type(constant) is tuple


# --- structure of the features -------------------------------------------------------


@pytest.mark.parametrize("d", D_GRID)
def test_columns_and_dtypes(d):
    x = draw(500, d)
    assert isinstance(x, pd.DataFrame)
    assert tuple(x.columns) == FEATURES
    assert isinstance(x.index, pd.RangeIndex)
    assert (x.index.start, x.index.stop, x.index.step) == (0, 500, 1)
    for name in INT_COLUMNS:
        assert x[name].dtype == np.int64, name
    assert x["density"].dtype == np.float64
    for name in CAT_COLUMNS:
        dtype = x[name].dtype
        assert isinstance(dtype, pd.CategoricalDtype), name
        assert tuple(dtype.categories) == CATEGORIES[name]
        assert dtype.ordered is (name == "area")
    assert not x.isna().any().any()


def check_constraints(x, d):
    """Ranges and logical constraints that hold for every d."""
    age, licence, bm = x["driver_age"], x["licence_years"], x["bonus_malus"]
    assert age.between(18, 90).all()
    assert (licence >= 0).all()
    assert (licence <= age - 18).all()
    assert bm.between(50, 230).all()
    assert x["vehicle_age"].between(0, 30).all()
    assert x["vehicle_power"].between(4, 15).all()
    assert x["density"].between(1.0, 30000.0).all()
    # bonus_malus is a value of the table; at d = 1 one of the row of licence_years
    # (below d = 1 a policy may use the licence years of a ghost).
    table = spec_bonus_malus_table()
    assert np.isin(bm.to_numpy(), table).all()
    if d == 1.0:
        row = licence.to_numpy()
        assert (table[row] == bm.to_numpy()[:, None]).any(axis=1).all()
    # area is the class of the density.
    expected = pd.cut(
        x["density"], [0, *AREA_EDGES, np.inf], right=False, labels=list(CATEGORIES["area"])
    )
    assert (x["area"].astype(object) == expected.astype(object)).all()
    for name in NUMERIC_FEATURES:
        low, high = FEATURE_RANGE[name]
        assert x[name].between(low, high).all()
        t_low, t_high = TRANSFORM_RANGE[name]
        t = transform(name, x[name])
        assert (t >= t_low).all()
        assert (t <= t_high).all()


@pytest.mark.parametrize("d", D_GRID)
def test_ranges_and_logical_constraints(d):
    check_constraints(draw(20_000, d), d)


@pytest.mark.parametrize("d", [0.0, 0.5, 1.0])
def test_every_level_occurs(d):
    x = draw(20_000, d)
    for name in CAT_COLUMNS:
        assert set(x[name].unique()) == set(CATEGORIES[name]), name
    assert set(x["driver_age"]) >= set(range(19, 80))
    assert set(x["vehicle_age"]) >= set(range(31))
    assert x["vehicle_power"].min() == 4
    # The marginals do not depend on d: 63.85 % of the policies are at 50 (spec §4); with
    # 20 000 policies the standard error is 0.0034, so (0.60, 0.68) is over 10 errors wide.
    assert x["bonus_malus"].min() == 50
    assert 0.6 < (x["bonus_malus"] == 50).mean() < 0.68


def test_bonus_malus_table():
    table = portfolio._bonus_malus_table()
    spec = spec_bonus_malus_table()
    assert table.dtype == np.int64
    assert table.shape == (14, 9)
    np.testing.assert_array_equal(table, spec[:14])
    # More than 13 claim-free years change nothing, so 14 rows are enough.
    assert (spec[13:] == spec[13]).all()
    assert table[:, 0].tolist() == [100, 95, 90, 85, 80, 76, 72, 68, 64, 60, 57, 54, 51, 50]
    assert table[0].tolist() == [100, 125, 156, 195, 230, 230, 230, 230, 230]
    assert table[13].tolist() == [50, 62, 77, 96, 120, 150, 187, 230, 230]
    assert table.min() == 50
    assert table.max() == 230


def test_conditional_tables_match_an_independent_implementation():
    pop = population()
    np.testing.assert_allclose(
        portfolio._power_probability(),
        np.dot(pop["power_given_age"], np.arange(12)) / 11,  # mean of Binomial(11, p) is 11 p
        rtol=1e-12,
    )
    for cdf, pmf in (
        (portfolio._brand_cdf(), pop["brand_given_power"]),
        (portfolio._fuel_cdf(), pop["fuel_given_vehicle_age"]),
    ):
        assert cdf.shape == pmf.shape
        np.testing.assert_allclose(np.diff(cdf, axis=1, prepend=0.0), pmf, rtol=1e-12, atol=1e-15)
        assert (cdf[:, -1] == 1.0).all()
        assert (np.diff(cdf, axis=1) >= 0).all()
        assert (np.diff(cdf, axis=0) != 0).any(axis=1).all()  # every row differs from the next
    np.testing.assert_allclose(portfolio._region_probability(), pop["region"], rtol=1e-12)
    np.testing.assert_allclose(portfolio._region_cdf(), np.cumsum(pop["region"])[:-1], rtol=1e-12)
    np.testing.assert_allclose(
        portfolio._region_log_density(), pop["log_density_mean_by_region"], rtol=1e-15
    )
    for table in (portfolio._power_probability(), portfolio._region_log_density()):
        assert len(set(table.tolist())) == table.size


def test_area_class_boundaries():
    density = np.array(
        [1.0, 49.999, 50.0, 199.9, 200.0, 499.0, 500.0, 1999.0, 2000.0, 9999.9, 1e4, 3e4]
    )
    labels = [CATEGORIES["area"][code] for code in portfolio._area_codes(density)]
    assert labels == ["A", "A", "B", "B", "C", "C", "D", "D", "E", "E", "F", "F"]


def test_caps_and_floors_with_extreme_draws():
    draws = {
        "driver_age": [0.0, 1.0, 0.5, 1.0],  # Beta: 1.0 would give 91 without the cap
        "licence_years": [0.0, 500.0, 2.99, 3.0],  # years between the 18th birthday and the licence
        "bonus_malus": [0, 50, 3, 8],  # Poisson claims: capped at 8
        "vehicle_age": [0.0, 1000.0, 29.999, 30.0],  # Gamma: capped at 30
        "vehicle_power": [0, 11, 5, 5],
        "vehicle_brand": [0.0, 0.999999, 0.5, 0.5],
        "fuel": [0.0, 0.999999, 0.5, 0.5],
        "region": [0.0, 0.999999, 0.5, 0.5],
        "density": [-40.0, 40.0, 0.0, 0.0],  # normal: clipped at both ends
    }
    x = sample_features(lambda name: Fixed(draws[name]), 4, dependence_strength=1.0)
    assert x["driver_age"].tolist() == [18, 90, 54, 90]
    assert x["licence_years"].tolist() == [0, 0, 34, 69]
    assert x["bonus_malus"].tolist() == [100, 230, 96, 230]
    assert x["vehicle_age"].tolist() == [0, 30, 29, 30]
    assert x["vehicle_power"].tolist() == [4, 15, 9, 9]
    assert x["vehicle_brand"].tolist()[:2] == ["B01", "B12"]
    assert x["fuel"].tolist()[:2] == ["petrol", "hybrid"]
    assert x["region"].tolist()[:2] == ["R01", "R20"]
    assert x["density"].tolist()[:2] == [1.0, 30000.0]
    assert x["area"].tolist()[:2] == ["A", "F"]
    check_constraints(x, 1.0)


@pytest.mark.parametrize("d", [0.0, 0.37, 1.0])
def test_sampler_follows_the_definitions_policy_by_policy(d):
    """Replay spec §4 with scalar code, one policy at a time, from the same streams."""
    n = 1_000
    x = draw(n, d, seed=11)
    stream = feature_stream(11)
    table = spec_bonus_malus_table()
    p_region = [r**-0.8 for r in range(1, 21)]
    p_region = [p / sum(p_region) for p in p_region]
    m = [math.log(median) for median in REGION_MEDIANS]

    def inverse_cdf(weights, u):
        total, running = sum(weights), 0.0
        for code, weight in enumerate(weights[:-1]):
            running += weight
            if u < running / total:
                return code
        return len(weights) - 1

    def ages(generator):
        return [min(90, 18 + math.floor(73 * b)) for b in generator.beta(2.0, 3.2, n)]

    def powers(generator, age):
        logit = [math.log(0.22 / 0.78) + 0.25 * (a - 45) / 14 for a in age]
        p = [1 / (1 + math.exp(-value)) for value in logit]
        return [4 + int(b) for b in generator.binomial(11, p, n)]

    def used(child, actual, ghost):
        """Policy i uses its actual parent if u_i < d (u_i from couple_<child>), else the ghost."""
        if d == 1.0:  # the coupling and ghost streams are not even drawn
            return actual
        coupled = [u < d for u in stream(f"couple_{child}").random(n)] if d > 0.0 else [False] * n
        return [a if c else g for a, g, c in zip(actual, ghost(), coupled, strict=True)]

    def ghost_licence():
        first, second = stream("ghost_licence_years").spawn(2)
        delay = second.exponential(3.0, n)
        return [max(0, a - 18 - math.floor(e)) for a, e in zip(ages(first), delay, strict=True)]

    def ghost_power():
        first, second = stream("ghost_vehicle_power").spawn(2)
        return powers(second, ages(first))

    age = ages(stream("driver_age"))
    assert x["driver_age"].tolist() == age

    delay = stream("licence_years").exponential(3.0, n)
    licence = [max(0, a - 18 - math.floor(e)) for a, e in zip(age, delay, strict=True)]
    assert x["licence_years"].tolist() == licence

    licence_used = used("bonus_malus", licence, ghost_licence)
    rate = [0.20 + 0.15 * (years < 3) for years in licence_used]
    claims = [min(8, int(k)) for k in stream("bonus_malus").poisson(rate, n)]
    bonus_malus = [
        int(table[min(13, years), k]) for years, k in zip(licence_used, claims, strict=True)
    ]
    assert x["bonus_malus"].tolist() == bonus_malus

    vehicle_age = [min(30, math.floor(g)) for g in stream("vehicle_age").gamma(1.6, 4.5, n)]
    assert x["vehicle_age"].tolist() == vehicle_age

    age_used = used("vehicle_power", age, lambda: ages(stream("ghost_driver_age")))
    power = powers(stream("vehicle_power"), age_used)
    assert x["vehicle_power"].tolist() == power

    power_used = used("vehicle_brand", power, ghost_power)
    brand = [
        inverse_cdf(
            [
                share * math.exp(slope * (pw - 6.4) / 2)
                for share, slope in zip(BRAND_SHARES, BRAND_SLOPES, strict=True)
            ],
            u,
        )
        for pw, u in zip(power_used, stream("vehicle_brand").random(n), strict=True)
    ]
    assert x["vehicle_brand"].tolist() == [f"B{code + 1:02d}" for code in brand]

    def ghost_vehicle_age():
        return [min(30, math.floor(g)) for g in stream("ghost_vehicle_age").gamma(1.6, 4.5, n)]

    vehicle_age_used = used("fuel", vehicle_age, ghost_vehicle_age)
    fuel = [
        inverse_cdf([1.0, math.exp(0.1 + 0.04 * (v - 7)), math.exp(-2.0 - 0.30 * (v - 3))], u)
        for v, u in zip(vehicle_age_used, stream("fuel").random(n), strict=True)
    ]
    assert x["fuel"].tolist() == [("petrol", "diesel", "hybrid")[code] for code in fuel]

    region = [inverse_cdf(p_region, u) for u in stream("region").random(n)]
    assert x["region"].tolist() == [f"R{code + 1:02d}" for code in region]

    def ghost_region():
        return [inverse_cdf(p_region, u) for u in stream("ghost_region").random(n)]

    region_used = used("density", region, ghost_region)
    normal = stream("density").standard_normal(n)
    density = [
        min(30000.0, max(1.0, math.exp(m[r] + 1.1 * z)))
        for r, z in zip(region_used, normal, strict=True)
    ]
    np.testing.assert_allclose(x["density"].to_numpy(), density, rtol=1e-12)

    area = ["ABCDEF"[sum(value >= edge for edge in AREA_EDGES)] for value in x["density"]]
    assert x["area"].tolist() == area

    if 0 < d < 1:  # both kinds of policies occur
        for child in COUPLINGS:
            coupled = stream(f"couple_{child}").random(n) < d
            assert 0 < coupled.sum() < n


# --- determinism, isolation and prefix stability -------------------------------------


@pytest.mark.parametrize("d", [0.0, 0.5, 1.0])
def test_same_inputs_give_identical_features(d):
    pd.testing.assert_frame_equal(draw(3_000, d), draw(3_000, d))
    assert changed_columns(draw(3_000, d), draw(3_000, d, seed=1)) == set(FEATURES)


def test_dependence_strength_accepts_python_and_numpy_numbers():
    for value in (1.0, 0.5, 0.0):
        reference = draw(500, value)
        for d in (np.float64(value), np.float32(value)):
            pd.testing.assert_frame_equal(draw(500, d), reference)
        if value in (0.0, 1.0):
            for d in (int(value), np.int64(value)):
                pd.testing.assert_frame_equal(draw(500, d), reference)
    pd.testing.assert_frame_equal(
        sample_features(feature_stream(), np.int64(500), dependence_strength=1.0), draw(500, 1.0)
    )


@pytest.mark.parametrize("d", [0.0, 0.37, 1.0])
def test_each_stream_is_used_for_exactly_one_draw_of_length_n(d):
    log = []
    n = 257
    x = sample_features(
        lambda name: Recorder(sample_stream(0, "features", name), name, log),
        n,
        dependence_strength=d,
    )
    # A ghost that needs two draws spawns two children; every generator draws once.
    spawned = {"ghost_licence_years", "ghost_vehicle_power"} & set(used_streams(d))
    draws = [entry for entry in log if entry[1] != "spawn"]
    assert sorted(entry for entry in log if entry[1] == "spawn") == [
        (name, "spawn", (2,)) for name in sorted(spawned)
    ]
    generators = [name for name, _, _ in draws]
    assert sorted(generators) == sorted(
        [name for name in used_streams(d) if name not in spawned]
        + [f"{name}[{i}]" for name in spawned for i in (0, 1)]
    )
    assert {entry[2] for entry in draws} == {(n,)}
    expected = {
        "driver_age": "beta",
        "licence_years": "exponential",
        "bonus_malus": "poisson",
        "vehicle_age": "gamma",
        "vehicle_power": "binomial",
        "vehicle_brand": "random",
        "fuel": "random",
        "region": "random",
        "density": "standard_normal",
        "ghost_licence_years[0]": "beta",
        "ghost_licence_years[1]": "exponential",
        "ghost_driver_age": "beta",
        "ghost_vehicle_power[0]": "beta",
        "ghost_vehicle_power[1]": "binomial",
        "ghost_vehicle_age": "gamma",
        "ghost_region": "random",
        **dict.fromkeys(COUPLE_STREAMS, "random"),
    }
    assert {name: method for name, method, _ in draws} == {
        name: method for name, method in expected.items() if name in generators
    }
    pd.testing.assert_frame_equal(x, draw(n, d))


def test_full_dependence_uses_no_coupling_or_ghost_stream():
    assert used_streams(1.0) == STREAM_NAMES
    assert set(used_streams(0.0)) == set(STREAM_NAMES + GHOST_STREAMS)
    assert set(used_streams(0.5)) == set(ALL_STREAMS)

    def refuse(name):
        if name not in STREAM_NAMES:
            raise AssertionError(f"stream {name!r} used at d = 1")
        return sample_stream(0, "features", name)

    pd.testing.assert_frame_equal(sample_features(refuse, 300, dependence_strength=1.0), draw(300))


@pytest.mark.parametrize("d", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("name", ALL_STREAMS)
def test_stream_isolation(name, d):
    """Replacing one stream changes that feature and its descendants, nothing else."""
    other = sample_features(swapped({name}), 4_000, dependence_strength=d)
    assert changed_columns(draw(4_000, d), other) == affects(d)[name]


def test_isolation_tables_follow_the_dag():
    """At d = 1 the transitive closure of the parents; at d = 0 the logical constraints."""
    dag = feature_dag()["features"]
    parents = {name: set(node["parents"]) for name, node in dag.items()}

    def closure(start, edges):
        out = set(start)
        while True:
            more = {child for child, ps in edges.items() if ps & out} - out
            if not more:
                return out
            out |= more

    for name in STREAM_NAMES:
        assert AFFECTS[name] == closure({name}, parents), name
        assert AFFECTS_PARTIAL[name] == AFFECTS[name], name
    logical = {name: ps - ({COUPLINGS[name]} if name in COUPLINGS else set())
               for name, ps in parents.items()}  # fmt: skip
    for name in STREAM_NAMES:
        assert AFFECTS_AT_ZERO[name] == closure({name}, logical), name
    for child, parent in COUPLINGS.items():
        assert AFFECTS_PARTIAL[f"couple_{child}"] == closure({child}, parents)
        assert AFFECTS_PARTIAL[f"ghost_{parent}"] == closure({child}, parents)
        assert AFFECTS_AT_ZERO[f"ghost_{parent}"] == closure({child}, logical)


def test_stream_creation_order_does_not_matter():
    created = {name: sample_stream(0, "features", name) for name in reversed(ALL_STREAMS)}
    extra = sample_stream(0, "features", "a_feature_added_later").random(10)
    assert extra.shape == (10,)
    x = sample_features(lambda name: created[name], 1_000, dependence_strength=0.5)
    pd.testing.assert_frame_equal(x, draw(1_000, 0.5))


@pytest.mark.parametrize("d", [0.0, 0.37, 0.5, 1.0])
def test_features_are_prefix_stable_in_n(d):
    full = draw(1_500, d)
    for m in (1, 2, 17, 256, 1_499):
        pd.testing.assert_frame_equal(full.iloc[:m], draw(m, d))


def test_reference_sample_uses_world_streams():
    ref = sample_features(lambda name: world_stream(0, "ref", name), 1_000, dependence_strength=1.0)
    again = sample_features(
        lambda name: world_stream(0, "ref", name), 1_000, dependence_strength=1.0
    )
    pd.testing.assert_frame_equal(ref, again)
    # Same seed number, other domain: the portfolio is not a copy of the reference sample.
    assert changed_columns(ref, draw(1_000, 1.0, seed=0)) == set(FEATURES)
    check_constraints(ref, 1.0)


def test_stream_returning_the_wrong_length_is_rejected():
    with pytest.raises(
        ValueError, match=r"stream 'driver_age' returned shape \(5,\), expected \(4,\)"
    ):
        sample_features(lambda name: Fixed(np.full(5, 0.5)), 4, dependence_strength=1.0)


# --- snapshots (bit-for-bit on every platform and numpy version) ----------------------

# Seed 0, d = 1: the first policies, and digests of 5 000 policies for several d. A change
# here is a change of generated data and belongs under "Data changes" in CHANGELOG.md.
SNAPSHOT_ROWS = {
    "driver_age": [44, 83, 53, 34, 29, 38, 25, 30],
    "licence_years": [22, 63, 35, 16, 11, 18, 6, 12],
    "bonus_malus": [50, 50, 50, 50, 54, 50, 90, 63],
    "vehicle_age": [4, 5, 9, 4, 0, 4, 4, 4],
    "vehicle_power": [5, 7, 6, 5, 5, 10, 4, 6],
    "vehicle_brand": ["B04", "B03", "B06", "B02", "B08", "B10", "B02", "B02"],
    "fuel": ["diesel", "diesel", "petrol", "diesel", "petrol", "petrol", "diesel", "petrol"],
    "region": ["R07", "R06", "R16", "R09", "R10", "R19", "R08", "R11"],
    "area": ["A", "C", "D", "B", "D", "D", "C", "B"],
}
SNAPSHOT_DENSITY = [
    24.789115045894192,
    275.50960189976513,
    1201.9743833213283,
    165.1614447942753,
    776.2111983827375,
    1827.9004892495675,
    357.4288836767255,
    92.9789688999209,
]
SNAPSHOT_EXPOSURE_DAYS = [174, 8, 13, 155, 208, 43, 311, 95]
SNAPSHOT_AUX_01 = [
    0.275755050092065,
    1.7689007863729347,
    1.3317845236986652,
    -0.1239591591328092,
    -0.08440673521251046,
    -1.1200757155724779,
    0.5708195907562037,
    -1.2666603516172719,
]
# The digests at d < 1 changed when dependence_strength became the share of coupled
# policies; the digest at d = 1 did not.
SNAPSHOT_DIGESTS = {
    0.0: "2d2be17c0486f719a5d63a39295584bfb00c144b195a6707269a223d09f47692",
    0.37: "3c830d39839798c89baeec0a66d5d223cf025748696dedee1239eb7170d48d3f",
    1.0: "99010bf453a7bd1bf545002412a6662aa3d7c7748d738adfa8a6753db8588da2",
}


def test_snapshot_of_the_first_rows():
    x = draw(8, 1.0)
    for name, expected in SNAPSHOT_ROWS.items():
        assert x[name].tolist() == expected, name
    np.testing.assert_allclose(x["density"].to_numpy(), SNAPSHOT_DENSITY, rtol=1e-10, atol=0)
    exposure = sample_exposure(exposure_stream(), 8, full_year_share=0.25)
    assert np.rint(exposure * 365).astype(int).tolist() == SNAPSHOT_EXPOSURE_DAYS
    noise = sample_noise_features(feature_stream(), x, 1, dependence_strength=1.0)
    np.testing.assert_allclose(noise["aux_01"].to_numpy(), SNAPSHOT_AUX_01, rtol=1e-10, atol=0)


@pytest.mark.parametrize("d", sorted(SNAPSHOT_DIGESTS))
def test_snapshot_digest_of_exact_columns(d):
    assert exact_digest(draw(5_000, d)) == SNAPSHOT_DIGESTS[d]


# --- d = 1 is bit-identical to the sampler before the revision of dependence_strength ---
#
# A frozen copy of sample_features and sample_noise_features as they were before
# dependence_strength became the share of coupled policies (insbench/portfolio.py at
# commit 0ea0c3e, without the argument checks); do not edit. At d = 1 the revised
# sampler must reproduce them bit for bit (level presets, golden data).


def _old_sample_features(stream, n, d):
    span = 90 - 18 + 1
    age = np.minimum(
        90, 18 + np.floor(span * stream("driver_age").beta(2.0, 3.2, n)).astype(np.int64)
    )
    delay = stream("licence_years").exponential(3.0, n)
    licence = np.maximum(0, age - 18 - np.floor(delay).astype(np.int64))
    rate = np.where(licence < 3, 0.20 + 0.15 * d, 0.20)
    claims = np.minimum(8, stream("bonus_malus").poisson(rate, n))
    bonus_years = np.floor(np.minimum(d * licence, float(13))).astype(np.int64)
    bonus_malus = spec_bonus_malus_table()[bonus_years, claims]
    vehicle_age = np.minimum(
        30, np.floor(stream("vehicle_age").gamma(1.6, 4.5, n)).astype(np.int64)
    )
    ages = np.arange(18, 91, dtype=np.float64)
    logit = math.log(0.22 / (1.0 - 0.22)) + 0.25 * d * (ages - 45.0) / 14.0
    p = np.asarray(1.0 / (1.0 + np.exp(-logit)), dtype=np.float64)[age - 18]
    power = 4 + stream("vehicle_power").binomial(11, p, n).astype(np.int64)

    def row_cdf(weight):
        cumulative = np.cumsum(weight, axis=1)
        return np.asarray(cumulative / cumulative[:, -1:], dtype=np.float64)

    def inverse_cdf_rows(uniform, row, cdf):
        codes = np.zeros(uniform.shape, dtype=np.int64)
        for level in range(cdf.shape[1] - 1):
            codes += uniform >= cdf[row, level]
        return codes

    powers = np.arange(4, 16, dtype=np.float64)
    share = np.array(BRAND_SHARES, dtype=np.float64)
    slope = np.array(BRAND_SLOPES, dtype=np.float64)
    tilt = d * slope[None, :] * (powers[:, None] - 6.4) / 2.0
    brand = inverse_cdf_rows(
        stream("vehicle_brand").random(n), power - 4, row_cdf(share[None, :] * np.exp(tilt))
    )
    vehicle_ages = np.arange(0, 31, dtype=np.float64)
    logits = np.zeros((vehicle_ages.size, 3), dtype=np.float64)
    for column, (intercept, slope_, centre) in enumerate(((0.1, 0.04, 7.0), (-2.0, -0.30, 3.0)), 1):
        logits[:, column] = intercept + slope_ * d * (vehicle_ages - centre)
    fuel = inverse_cdf_rows(stream("fuel").random(n), vehicle_age, row_cdf(np.exp(logits)))
    rank = np.arange(1, 21, dtype=np.float64)
    weight = rank**-0.8
    p_region = np.asarray(weight / weight.sum(), dtype=np.float64)
    region = np.searchsorted(
        np.cumsum(p_region)[:-1], stream("region").random(n), side="right"
    ).astype(np.int64)
    log_median = np.log(np.array(REGION_MEDIANS, dtype=np.float64))
    overall = float(np.sum(p_region * log_median))
    region_mean = np.asarray(overall + d * (log_median - overall), dtype=np.float64)
    log_density = region_mean[region] + 1.1 * stream("density").standard_normal(n)
    density = np.clip(np.exp(log_density), 1.0, 30000.0)

    def categorical(codes, name):
        return pd.Categorical.from_codes(
            codes, categories=list(CATEGORIES[name]), ordered=name == "area"
        )

    area = np.searchsorted(np.array(AREA_EDGES, dtype=np.float64), density, side="right")
    return pd.DataFrame(
        {
            "driver_age": age,
            "licence_years": licence,
            "bonus_malus": bonus_malus,
            "vehicle_age": vehicle_age,
            "vehicle_power": power,
            "vehicle_brand": categorical(brand, "vehicle_brand"),
            "fuel": categorical(fuel, "fuel"),
            "region": categorical(region, "region"),
            "density": np.asarray(density, dtype=np.float64),
            "area": categorical(area.astype(np.int64), "area"),
        }
    )


def _old_sample_noise_features(stream, features, k, d):
    names = noise_columns(k)
    n = len(features)
    rho = 0.5 * min(d, 1.9)
    block = np.empty((len(names), n), dtype=np.float64)
    for index, name in enumerate(names):
        stream(name).standard_normal(n, out=block[index])
    residual = math.sqrt(1.0 - rho * rho)
    for index in range(0, len(names), 2) if rho != 0.0 else []:
        feature, formula, mean, sd = NOISE_BASES[index % len(NOISE_BASES)]
        values = np.asarray(features[feature], dtype=np.float64)
        values = np.log(values) if formula == "log(x)" else values
        block[index] *= residual
        block[index] += rho * ((values - mean) / sd)
    return pd.DataFrame(block.T, index=features.index, columns=pd.Index(list(names), dtype=str))


@pytest.mark.parametrize("seed", [0, 1, 7, 2**64 + 3])
def test_full_dependence_is_bit_identical_to_the_previous_sampler(seed):
    stream = feature_stream(seed)
    for n in (1, 2, 17, 1_000, 20_000):
        old = _old_sample_features(stream, n, 1.0)
        new = sample_features(stream, n, dependence_strength=1.0)
        pd.testing.assert_frame_equal(new, old, check_exact=True)
        old_noise = _old_sample_noise_features(stream, old, 12, 1.0)
        new_noise = sample_noise_features(stream, new, 12, dependence_strength=1.0)
        pd.testing.assert_frame_equal(new_noise, old_noise, check_exact=True)
    # So is the reference sample, which is drawn from world streams at d = 1.
    ref_stream = lambda name: world_stream(seed, "ref", name)  # noqa: E731
    pd.testing.assert_frame_equal(
        sample_features(ref_stream, 20_000, dependence_strength=1.0),
        _old_sample_features(ref_stream, 20_000, 1.0),
        check_exact=True,
    )


def test_region_means_are_those_of_the_previous_sampler_at_full_dependence():
    # The previous sampler used m_bar + d * (m_r - m_bar). At d = 1 this is m_r exactly on
    # every platform: every m_r lies within a factor 2 of m_bar (Sterbenz), so m_r - m_bar
    # and then m_bar + (m_r - m_bar) are exact.
    m = portfolio._region_log_density()
    m_bar = float(np.sum(portfolio._region_probability() * m))
    assert (m_bar / 2 <= m).all()
    assert (m <= 2 * m_bar).all()
    np.testing.assert_array_equal(m_bar + 1.0 * (m - m_bar), m)


# --- exposure ------------------------------------------------------------------------


def exposure_days(exposure):
    days = np.rint(exposure * 365).astype(np.int64)
    # Exactly days / 365: division is correctly rounded on every platform.
    np.testing.assert_array_equal(days / 365, exposure)
    return days


@pytest.mark.parametrize("share", [0.0, 0.1, 0.25, 0.5, 0.99, 1.0])
def test_exposure_is_a_whole_number_of_days(share):
    exposure = sample_exposure(exposure_stream(), 20_000, full_year_share=share)
    assert isinstance(exposure, np.ndarray)
    assert exposure.dtype == np.float64
    assert exposure.shape == (20_000,)
    assert (exposure > 0).all()
    assert (exposure <= 1).all()
    days = exposure_days(exposure)
    assert days.min() >= 1
    assert days.max() <= 365
    if share == 0.0:
        assert days.min() == 1
        assert days.max() <= 364
        assert len(set(days.tolist())) > 350
    if share == 1.0:
        assert (exposure == 1.0).all()


def test_exposure_is_deterministic_and_prefix_stable():
    full = sample_exposure(exposure_stream(), 2_000, full_year_share=0.25)
    np.testing.assert_array_equal(
        full, sample_exposure(exposure_stream(), 2_000, full_year_share=0.25)
    )
    for m in (1, 3, 999):
        part = sample_exposure(exposure_stream(), m, full_year_share=0.25)
        np.testing.assert_array_equal(full[:m], part)
    other = sample_exposure(exposure_stream(1), 2_000, full_year_share=0.25)
    assert (other != full).mean() > 0.9


def test_full_year_share_does_not_reshuffle_partial_terms():
    n = 5_000
    partial = sample_exposure(exposure_stream(), n, full_year_share=0.0)
    previous = np.zeros(n, dtype=bool)
    for share in (0.1, 0.25, 0.6, 0.9, 1.0):
        exposure = sample_exposure(exposure_stream(), n, full_year_share=share)
        full = exposure == 1.0
        np.testing.assert_array_equal(exposure[~full], partial[~full])
        assert (full >= previous).all()  # raising the share only adds full years
        assert full.sum() > previous.sum()
        previous = full
    # The uniform of the "full" stream decides: full year iff u < share.
    u = sample_stream(0, "exposure", "full").random(n)
    np.testing.assert_array_equal(
        sample_exposure(exposure_stream(), n, full_year_share=0.25) == 1.0, u < 0.25
    )


def test_exposure_streams():
    log = []
    sample_exposure(
        lambda name: Recorder(sample_stream(0, "exposure", name), name, log),
        100,
        full_year_share=0.25,
    )
    assert sorted(log) == [("full", "random", (100,)), ("partial", "beta", (100,))]
    # Isolation: each part depends on its own stream only.
    base = sample_exposure(exposure_stream(), 3_000, full_year_share=0.25)
    for name in ("full", "partial"):
        other = sample_exposure(
            lambda part, name=name: sample_stream(int(part == name), "exposure", part),
            3_000,
            full_year_share=0.25,
        )
        same_full = (other == 1.0) == (base == 1.0)
        assert same_full.all() == (name == "partial")
    # The reference sample draws its exposure from world streams.
    ref = sample_exposure(
        lambda name: world_stream(0, "ref", "exposure", name), 3_000, full_year_share=0.25
    )
    assert (ref != base).mean() > 0.5
    exposure_days(ref)


def test_exposure_replay():
    n = 300
    u = sample_stream(3, "exposure", "full").random(n)
    beta = sample_stream(3, "exposure", "partial").beta(0.9, 1.3, n)
    expected = [
        365 if ui < 0.4 else 1 + min(363, math.floor(364 * bi))
        for ui, bi in zip(u, beta, strict=True)
    ]
    exposure = sample_exposure(exposure_stream(3), n, full_year_share=0.4)
    assert exposure_days(exposure).tolist() == expected


# --- noise features ------------------------------------------------------------------


def test_noise_column_names():
    assert noise_columns(0) == ()
    assert noise_columns(3) == ("aux_01", "aux_02", "aux_03")
    assert noise_columns(np.int64(2)) == ("aux_01", "aux_02")
    names = noise_columns(200)
    assert names[8:10] == ("aux_09", "aux_10")
    assert names[98:101] == ("aux_99", "aux_100", "aux_101")
    assert len(set(names)) == 200


def test_noise_bases_cycle_through_the_five_features():
    assert [base[0] for base in NOISE_BASES] == [
        "driver_age",
        "bonus_malus",
        "vehicle_age",
        "density",
        "vehicle_power",
    ]
    assert [base[1] for base in NOISE_BASES] == ["x", "x", "x", "log(x)", "x"]


def test_noise_standardisation_constants_are_the_population_moments():
    """Mean and sd of each base transform (the same at every d), to four significant digits."""
    pop = population(1.0)
    exact = {
        "driver_age": moments(np.arange(18, 91), pop["driver_age"]),
        "bonus_malus": moments(pop["bonus_malus_values"], pop["bonus_malus"]),
        "vehicle_age": moments(np.arange(31), pop["vehicle_age"]),
        "density": pop["log_density_moments"],
        "vehicle_power": moments(np.arange(4, 16), pop["vehicle_power"]),
    }
    for feature, _, mean, sd in NOISE_BASES:
        assert mean == float(f"{exact[feature][0]:.4g}"), feature
        assert sd == float(f"{exact[feature][1]:.4g}"), feature
        # So the standardised base feature has mean 0 and sd 1 up to the rounding.
        assert abs(exact[feature][0] - mean) / sd < 5e-4
        assert abs(exact[feature][1] / sd - 1) < 5e-4


@pytest.mark.parametrize("d", [0.0, 0.37, 0.6, 1.0])
def test_noise_features_follow_the_definition(d):
    n, k = 1_000, 12
    x = draw(n, d)
    noise = sample_noise_features(feature_stream(), x, k, dependence_strength=d)
    assert isinstance(noise, pd.DataFrame)
    assert tuple(noise.columns) == noise_columns(k)
    assert noise.shape == (n, k)
    assert (noise.dtypes == np.float64).all()
    assert noise.index.equals(x.index)
    assert np.isfinite(noise.to_numpy()).all()
    rho = 0.5 * d
    for j in range(1, k + 1):
        name = f"aux_{j:02d}"
        eps = sample_stream(0, "features", name).standard_normal(n)
        if j % 2 == 0 or d == 0.0:
            np.testing.assert_array_equal(noise[name].to_numpy(), eps)  # pure noise
            continue
        feature, formula, mean, sd = NOISE_BASES[(j - 1) % 5]
        values = x[feature].to_numpy().astype(float)
        u = ((np.log(values) if formula == "log(x)" else values) - mean) / sd
        expected = rho * u + math.sqrt(1 - rho**2) * eps
        np.testing.assert_allclose(noise[name].to_numpy(), expected, rtol=1e-13, atol=1e-14)


def test_noise_correlation_is_proportional_to_d():
    # rho_j = 0.5 d for odd j: the coefficient of u_j is linear in d, without a cap.
    x = draw(500, 1.0)
    u = (x["driver_age"].to_numpy() - NOISE_BASES[0][2]) / NOISE_BASES[0][3]
    eps = sample_stream(0, "features", "aux_01").standard_normal(500)
    for d in (0.0, 0.25, 0.5, 1.0):
        column = sample_noise_features(feature_stream(), x, 1, dependence_strength=d)["aux_01"]
        rho = 0.5 * d
        np.testing.assert_allclose(
            column.to_numpy(), rho * u + math.sqrt(1 - rho**2) * eps, rtol=1e-13, atol=1e-14
        )


@pytest.mark.parametrize("d", [0.0, 1.0])
def test_raising_k_keeps_existing_noise_columns(d):
    x = draw(700, d)
    wide = sample_noise_features(feature_stream(), x, 23, dependence_strength=d)
    for k in (0, 1, 2, 5, 10, 22):
        narrow = sample_noise_features(feature_stream(), x, k, dependence_strength=d)
        pd.testing.assert_frame_equal(narrow, wide.iloc[:, :k])


def test_no_noise_features():
    x = draw(50, 1.0)
    noise = sample_noise_features(feature_stream(), x, 0, dependence_strength=1.0)
    assert noise.shape == (50, 0)
    assert noise.index.equals(x.index)
    both = pd.concat([x, noise], axis=1)
    pd.testing.assert_frame_equal(both, x)


def test_noise_is_prefix_stable_and_deterministic():
    x = draw(900, 1.0)
    full = sample_noise_features(feature_stream(), x, 7, dependence_strength=1.0)
    pd.testing.assert_frame_equal(
        full, sample_noise_features(feature_stream(), x, 7, dependence_strength=1.0)
    )
    for m in (1, 10, 899):
        part = sample_noise_features(feature_stream(), x.iloc[:m], 7, dependence_strength=1.0)
        pd.testing.assert_frame_equal(part, full.iloc[:m])


def test_noise_column_depends_only_on_its_stream_and_base_feature():
    n = 600
    x = draw(n, 1.0)
    base = sample_noise_features(feature_stream(), x, 10, dependence_strength=1.0)
    # Another stream for one column changes that column only.
    other = sample_noise_features(swapped({"aux_03"}), x, 10, dependence_strength=1.0)
    assert changed_columns(base, other) == {"aux_03"}
    # Changing a feature changes exactly the correlated columns built on it.
    for feature, expected in {
        "driver_age": {"aux_01"},
        "bonus_malus": {"aux_07"},
        "vehicle_age": {"aux_03"},
        "density": {"aux_09"},
        "vehicle_power": {"aux_05"},
        "licence_years": set(),
        "region": set(),
    }.items():
        changed = x.copy()
        changed[feature] = changed[feature].to_numpy()[::-1].copy()
        other = sample_noise_features(feature_stream(), changed, 10, dependence_strength=1.0)
        assert changed_columns(base, other) == expected, feature
    # The feature streams themselves are not consumed.
    log = []
    sample_noise_features(
        lambda name: Recorder(sample_stream(0, "features", name), name, log),
        x,
        4,
        dependence_strength=1.0,
    )
    assert log == [(f"aux_{j:02d}", "standard_normal", (n,)) for j in range(1, 5)]


def test_noise_does_not_modify_or_alias_the_features():
    x = draw(300, 1.0)
    before = x.copy(deep=True)
    noise = sample_noise_features(feature_stream(), x, 10, dependence_strength=1.0)
    noise.iloc[:, :] = 0.0
    pd.testing.assert_frame_equal(x, before)


def test_noise_keeps_the_index_of_the_features():
    x = draw(100, 1.0).iloc[::-1]
    noise = sample_noise_features(feature_stream(), x, 3, dependence_strength=1.0)
    assert noise.index.equals(x.index)
    direct = sample_noise_features(
        feature_stream(), x.reset_index(drop=True), 3, dependence_strength=1.0
    )
    np.testing.assert_array_equal(noise.to_numpy(), direct.to_numpy())


def test_noise_needs_its_base_features_only_when_correlated():
    x = draw(100, 1.0)
    without = x.drop(columns=["vehicle_age", "density"])
    with pytest.raises(ValueError, match=r"features lacks the columns \['vehicle_age'\]"):
        sample_noise_features(feature_stream(), without, 3, dependence_strength=1.0)
    with pytest.raises(ValueError, match=r"lacks the columns \['vehicle_age', 'density'\]"):
        sample_noise_features(feature_stream(), without, 9, dependence_strength=1.0)
    # aux_01 and aux_02 need driver_age only; with d = 0 nothing is needed.
    assert sample_noise_features(feature_stream(), without, 2, dependence_strength=1.0).shape == (
        100,
        2,
    )
    bare = pd.DataFrame(index=x.index)
    assert sample_noise_features(feature_stream(), bare, 9, dependence_strength=0.0).shape == (
        100,
        9,
    )
    broken = x.assign(density=0.0)
    with pytest.raises(ValueError, match="values of 'density' must be positive"):
        sample_noise_features(feature_stream(), broken, 9, dependence_strength=1.0)


# --- transforms ----------------------------------------------------------------------


def test_transform_values():
    np.testing.assert_array_equal(transform("driver_age", [18, 45, 90]), [18.0, 45.0, 90.0])
    np.testing.assert_array_equal(transform("licence_years", np.array([0, 72])), [0.0, 72.0])
    np.testing.assert_array_equal(transform("vehicle_age", pd.Series([0, 30])), [0.0, 30.0])
    np.testing.assert_array_equal(transform("vehicle_power", (4, 15)), [4.0, 15.0])
    np.testing.assert_allclose(
        transform("bonus_malus", [50, 100, 230]), [math.log(0.5), 0.0, math.log(2.3)], rtol=1e-15
    )
    assert transform("bonus_malus", [100])[0] == 0.0
    np.testing.assert_allclose(
        transform("density", [1.0, 264.0, 30000.0]),
        [0.0, math.log(264), math.log(30000)],
        rtol=1e-15,
    )
    for name in NUMERIC_FEATURES:
        out = transform(name, np.array([[60, 70], [80, 90]]))
        assert out.dtype == np.float64
        assert out.shape == (2, 2)


def test_transform_returns_a_new_array():
    for name in NUMERIC_FEATURES:
        values = np.array([60.0, 70.0, 80.0])
        out = transform(name, values)
        out[:] = -1.0
        np.testing.assert_array_equal(values, [60.0, 70.0, 80.0])
    x = draw(50, 1.0)
    before = x.copy(deep=True)
    for name in NUMERIC_FEATURES:
        transform(name, x[name])[:] = 0.0
    pd.testing.assert_frame_equal(x, before)


@pytest.mark.parametrize(
    "name", ["area", "vehicle_brand", "fuel", "region", "aux_01", "exposure", ""]
)
def test_transform_rejects_other_features(name):
    with pytest.raises(ValueError, match="is not a numeric feature of the truth"):
        transform(name, [1.0])


@pytest.mark.parametrize("name", ["bonus_malus", "density"])
@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_log_transforms_need_positive_values(name, bad):
    with pytest.raises(ValueError, match=f"values of '{name}' must be positive"):
        transform(name, [100.0, bad])


@pytest.mark.parametrize("name", NUMERIC_FEATURES)
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_transform_rejects_non_finite_values(name, bad):
    with pytest.raises(ValueError, match=f"values of '{name}' must be finite"):
        transform(name, [100.0, bad])


# --- linear design -------------------------------------------------------------------


def test_design_layout():
    assert len(DESIGN_COLUMNS) == 39
    assert DESIGN_COLUMNS[:7] == ("intercept", *NUMERIC_FEATURES)
    assert DESIGN_COLUMNS[7:18] == tuple(f"vehicle_brand[B{i:02d}]" for i in range(2, 13))
    assert DESIGN_COLUMNS[18:20] == ("fuel[diesel]", "fuel[hybrid]")
    assert DESIGN_COLUMNS[20:] == tuple(f"region[R{i:02d}]" for i in range(2, 21))
    assert len(set(DESIGN_COLUMNS)) == 39
    assert list(DESIGN_SLICES) == ["intercept", *NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
    covered = [i for part in DESIGN_SLICES.values() for i in range(part.start, part.stop)]
    assert covered == list(range(39))
    for name in CATEGORICAL_FEATURES:
        part = DESIGN_SLICES[name]
        assert DESIGN_COLUMNS[part] == tuple(f"{name}[{level}]" for level in CATEGORIES[name][1:])


@pytest.mark.parametrize("d", [0.0, 0.5, 1.0])
def test_linear_design(d):
    n = 3_000
    x = draw(n, d)
    matrix, columns = linear_design(x)
    assert columns is DESIGN_COLUMNS
    assert isinstance(matrix, np.ndarray)
    assert matrix.dtype == np.float64
    assert matrix.shape == (n, 39)
    assert matrix.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(matrix[:, 0], 1.0)
    for name in NUMERIC_FEATURES:
        np.testing.assert_array_equal(
            matrix[:, DESIGN_SLICES[name]][:, 0], transform(name, x[name])
        )
    for name in CATEGORICAL_FEATURES:
        block = matrix[:, DESIGN_SLICES[name]]
        assert set(np.unique(block)) == {0.0, 1.0}
        codes = x[name].cat.codes.to_numpy()
        np.testing.assert_array_equal(block.sum(axis=1), (codes > 0).astype(float))
        np.testing.assert_array_equal(block.argmax(axis=1)[codes > 0], codes[codes > 0] - 1)
        # Against pandas' own one-hot encoding with the reference level dropped.
        dummies = pd.get_dummies(x[name], drop_first=True).to_numpy().astype(float)
        np.testing.assert_array_equal(block, dummies)
    # Full column rank by construction.
    assert np.linalg.matrix_rank(matrix) == 39


def test_linear_design_ignores_other_columns_and_their_order():
    x = draw(400, 1.0)
    matrix, _ = linear_design(x)
    noise = sample_noise_features(feature_stream(), x, 4, dependence_strength=1.0)
    wide = pd.concat([noise, x[list(reversed(FEATURES))]], axis=1).assign(extra="x")
    np.testing.assert_array_equal(linear_design(wide)[0], matrix)
    np.testing.assert_array_equal(linear_design(x.drop(columns="area"))[0], matrix)
    # A row subset gives the corresponding rows, whatever its index.
    rows = np.array([5, 3, 399, 0])
    np.testing.assert_array_equal(linear_design(x.iloc[rows])[0], matrix[rows])


def test_linear_design_accepts_labels_instead_of_categoricals():
    x = draw(400, 1.0)
    matrix, _ = linear_design(x)
    as_object = x.copy()
    as_string = x.copy()
    reordered = x.copy()
    for name in CATEGORICAL_FEATURES:
        as_object[name] = x[name].astype(object)
        as_string[name] = x[name].astype(str)
        reordered[name] = x[name].cat.reorder_categories(list(reversed(CATEGORIES[name])))
    for frame in (as_object, as_string, reordered):
        np.testing.assert_array_equal(linear_design(frame)[0], matrix)


def test_linear_design_errors():
    x = draw(50, 1.0)
    with pytest.raises(TypeError, match="X must be a pandas DataFrame, got ndarray"):
        linear_design(x.to_numpy())
    with pytest.raises(ValueError, match=r"X lacks the columns \['bonus_malus', 'fuel'\]"):
        linear_design(x.drop(columns=["fuel", "bonus_malus"]))
    bad = x.copy()
    bad["fuel"] = bad["fuel"].astype(object)
    bad.loc[3, "fuel"] = "electric"
    with pytest.raises(
        ValueError, match="'fuel' has a value outside its category list: 'electric'"
    ):
        linear_design(bad)
    bad.loc[3, "fuel"] = None
    with pytest.raises(ValueError, match="'fuel' has a value outside its category list"):
        linear_design(bad)
    bad = x.copy()
    bad["density"] = 0.0
    with pytest.raises(ValueError, match="values of 'density' must be positive"):
        linear_design(bad)
    bad = x.astype({"driver_age": float})
    bad.loc[0, "driver_age"] = np.nan
    with pytest.raises(ValueError, match="values of 'driver_age' must be finite"):
        linear_design(bad)


@pytest.mark.parametrize("d", [0.0, 0.5, 1.0])
def test_linear_predictor_equals_the_design_times_the_coefficients(d):
    x = draw(2_000, d)
    matrix, _ = linear_design(x)
    coef = sample_stream(5, "features", "coef").normal(0.0, 1.0, 39)
    expected = np.dot(matrix, coef)
    eta = linear_predictor(x, coef)
    assert eta.dtype == np.float64
    assert eta.shape == (2_000,)
    np.testing.assert_allclose(eta, expected, rtol=0, atol=1e-11)
    np.testing.assert_allclose(linear_predictor(x, coef.tolist()), eta, rtol=0, atol=0)
    # One coefficient at a time picks out one column of the design.
    for column in range(39):
        unit = np.zeros(39)
        unit[column] = 1.0
        np.testing.assert_array_equal(linear_predictor(x, unit), matrix[:, column])


def test_linear_predictor_does_not_depend_on_the_other_rows():
    x = draw(2_000, 1.0)
    coef = np.linspace(-0.3, 0.3, 39)
    eta = linear_predictor(x, coef)
    rows = np.array([7, 1999, 0, 512])
    np.testing.assert_array_equal(linear_predictor(x.iloc[rows], coef), eta[rows])
    np.testing.assert_array_equal(linear_predictor(x.iloc[:1], coef), eta[:1])
    before = coef.copy()
    linear_predictor(x, coef)
    np.testing.assert_array_equal(coef, before)


@pytest.mark.parametrize("shape", [(38,), (40,), (39, 1), (1, 39), ()])
def test_linear_predictor_checks_the_coefficients(shape):
    with pytest.raises(ValueError, match=r"coef must have shape \(39,\)"):
        linear_predictor(draw(10, 1.0), np.zeros(shape))


def test_linear_predictor_checks_the_features():
    x = draw(10, 1.0)
    with pytest.raises(ValueError, match=r"X lacks the columns \['region'\]"):
        linear_predictor(x.drop(columns="region"), np.zeros(39))
    with pytest.raises(TypeError, match="X must be a pandas DataFrame"):
        linear_predictor(x.to_dict("list"), np.zeros(39))


def test_category_codes():
    x = draw(300, 1.0)
    for name in CAT_COLUMNS:
        codes = category_codes(name, x[name])
        assert codes.dtype == np.int64
        np.testing.assert_array_equal(codes, x[name].cat.codes.to_numpy())
        np.testing.assert_array_equal(category_codes(name, x[name].array), codes)
        np.testing.assert_array_equal(category_codes(name, x[name].astype(object)), codes)
        np.testing.assert_array_equal(category_codes(name, x[name].tolist()), codes)
        np.testing.assert_array_equal(category_codes(name, np.array(x[name].tolist())), codes)
        labels = np.array(CATEGORIES[name], dtype=object)
        np.testing.assert_array_equal(labels[codes], x[name].astype(object).to_numpy())
    assert category_codes("fuel", []).shape == (0,)
    with pytest.raises(ValueError, match="'driver_age' is not a categorical feature"):
        category_codes("driver_age", [18])
    with pytest.raises(ValueError, match="'area' has a value outside its category list: 'G'"):
        category_codes("area", ["A", "G"])
    with pytest.raises(ValueError, match="'area' has a value outside its category list"):
        category_codes("area", pd.Series(["A", None]))


# --- world-card description ----------------------------------------------------------


def test_feature_dag_is_json_ready():
    dag = feature_dag()
    assert json.loads(json.dumps(dag)) == dag
    assert dag["columns"] == list(FEATURES)
    # start_date is described at every knob value (spec §12.9) but is not a column of X.
    assert list(dag["features"]) == [*FEATURES, "start_date"]
    assert list(dag) == [
        "dependence_strength",
        "columns",
        "features",
        "noise_features",
        "exposure",
    ]
    # A new object on every call.
    dag["features"]["fuel"]["categories"].append("electric")
    dag["columns"].clear()
    assert feature_dag()["features"]["fuel"]["categories"] == ["petrol", "diesel", "hybrid"]
    assert feature_dag()["columns"] == list(FEATURES)


def test_feature_dag_structure():
    features = {name: node for name, node in feature_dag()["features"].items() if name in FEATURES}
    seen = []
    for name, node in features.items():
        assert set(node) >= {"dtype", "parents", "definition", "parameters", "coupling", "stream"}
        assert all(parent in seen for parent in node["parents"]), name  # topological order
        seen.append(name)
        assert node["stream"] == (None if name == "area" else name)
        if name in CATEGORIES:
            assert node["categories"] == list(CATEGORIES[name])
            assert node["dtype"] == ("ordered categorical" if name == "area" else "categorical")
        else:
            assert node["range"] == list(FEATURE_RANGE[name])
            assert node["dtype"] == ("float64" if name == "density" else "int64")
    parents = {name: set(node["parents"]) for name, node in features.items()}
    assert parents == {
        "driver_age": set(),
        "licence_years": {"driver_age"},
        "bonus_malus": {"licence_years"},
        "vehicle_age": set(),
        "vehicle_power": {"driver_age"},
        "vehicle_brand": {"vehicle_power"},
        "fuel": {"vehicle_age"},
        "region": set(),
        "density": {"region"},
        "area": {"density"},
    }
    # The isolation structure tested above follows from these parents
    # (test_isolation_tables_follow_the_dag).
    coupled = {name: node["coupling"] for name, node in features.items() if node["coupling"]}
    assert set(coupled) == set(COUPLINGS)
    for child, coupling in coupled.items():
        parent = COUPLINGS[child]
        assert features[child]["parents"] == [parent]
        assert set(coupling) == {"parent", "indicator_stream", "ghost_stream", "ghost"}
        assert coupling["parent"] == parent
        assert coupling["indicator_stream"] == f"couple_{child}"
        assert coupling["ghost_stream"] == f"ghost_{parent}"
        assert isinstance(coupling["ghost"], str)
    for name in ("bonus_malus", "vehicle_brand"):  # the ghosts that need two draws
        assert "spawns two child generators" in coupled[name]["ghost"]
    # The definitions no longer contain d: d only chooses between actual and ghost parents.
    for node in features.values():
        assert re.search(r"\bd\b", node["definition"]) is None, node["definition"]
    description = feature_dag()["dependence_strength"]
    for phrase in ("d in [0, 1]", "couple_<feature>", "ghost_<parent>", "marginal", "0.98"):
        assert phrase in description


def test_feature_dag_parameters_are_those_of_the_spec():
    dag = feature_dag()
    features = dag["features"]
    assert features["driver_age"]["parameters"] == {"a": 2.0, "b": 3.2}
    assert features["licence_years"]["parameters"] == {"mean": 3.0}
    bonus = features["bonus_malus"]["parameters"]
    assert bonus["table"] == spec_bonus_malus_table()[:14].tolist()
    assert {k: v for k, v in bonus.items() if k != "table"} == {
        "start": 100,
        "bonus_percent": 95,
        "malus_percent": 125,
        "max_bonus_years": 13,
        "max_claims": 8,
        "claim_rate": 0.20,
        "novice_extra_rate": 0.15,
        "novice_years": 3,
    }
    assert features["vehicle_age"]["parameters"] == {"shape": 1.6, "scale": 4.5}
    assert features["vehicle_power"]["parameters"] == {
        "trials": 11,
        "base_p": 0.22,
        "age_slope": 0.25,
        "age_centre": 45.0,
        "age_scale": 14.0,
    }
    assert features["vehicle_brand"]["parameters"] == {
        "share": BRAND_SHARES,
        "power_slope": BRAND_SLOPES,
        "power_centre": 6.4,
        "power_scale": 2.0,
    }
    assert features["fuel"]["parameters"] == {
        "diesel": {"intercept": 0.1, "slope": 0.04, "centre": 7.0},
        "hybrid": {"intercept": -2.0, "slope": -0.30, "centre": 3.0},
    }
    assert features["region"]["parameters"] == {"exponent": -0.8}
    assert features["density"]["parameters"] == {"region_median": REGION_MEDIANS, "log_sd": 1.1}
    assert features["area"]["parameters"] == {"thresholds": AREA_EDGES}
    assert dag["noise_features"]["coupling"] == "rho_j = correlation * d for odd j, 0 for even j"
    assert dag["noise_features"]["parameters"] == {
        "correlation": 0.5,
        "bases": [
            {"feature": feature, "transform": formula, "mean": mean, "sd": sd}
            for feature, formula, mean, sd in NOISE_BASES
        ],
    }
    assert dag["exposure"]["parameters"] == {"a": 0.9, "b": 1.3}
    assert dag["exposure"]["stream"] == ["full", "partial"]
    assert dag["exposure"]["range"] == [1 / 365, 1.0]


# --- validation ----------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, -1, -(10**9), np.int64(0)])
def test_n_must_be_positive(n):
    with pytest.raises(ValueError, match="n must be at least 1"):
        sample_features(feature_stream(), n, dependence_strength=1.0)
    with pytest.raises(ValueError, match="n must be at least 1"):
        sample_exposure(exposure_stream(), n, full_year_share=0.25)


@pytest.mark.parametrize("n", [True, 1.0, 1e3, "10", None, [10], np.float64(10)])
def test_n_must_be_an_integer(n):
    with pytest.raises(TypeError, match="n must be an int"):
        sample_features(feature_stream(), n, dependence_strength=1.0)
    with pytest.raises(TypeError, match="n must be an int"):
        sample_exposure(exposure_stream(), n, full_year_share=0.25)


def test_a_single_policy():
    x = draw(1, 1.0)
    assert x.shape == (1, 10)
    check_constraints(x, 1.0)
    assert sample_exposure(exposure_stream(), 1, full_year_share=0.25).shape == (1,)
    assert sample_noise_features(feature_stream(), x, 2, dependence_strength=1.0).shape == (1, 2)
    assert linear_design(x)[0].shape == (1, 39)


@pytest.mark.parametrize(
    "d", [-0.1, -1, -1e-300, math.nextafter(1.0, 2.0), 1.5, 2, math.nan, math.inf, -math.inf]
)
def test_dependence_strength_must_be_in_the_unit_interval(d):
    x = draw(10, 1.0)
    message = "must be finite" if not math.isfinite(d) else r"must be in \[0, 1\]"
    with pytest.raises(ValueError, match=f"dependence_strength {message}, got"):
        sample_features(feature_stream(), 10, dependence_strength=d)
    with pytest.raises(ValueError, match=f"dependence_strength {message}, got"):
        sample_noise_features(feature_stream(), x, 2, dependence_strength=d)


@pytest.mark.parametrize("d", [True, "1", None, [1.0], 1j])
def test_dependence_strength_must_be_a_number(d):
    x = draw(10, 1.0)
    with pytest.raises(TypeError, match="dependence_strength must be a real number"):
        sample_features(feature_stream(), 10, dependence_strength=d)
    with pytest.raises(TypeError, match="dependence_strength must be a real number"):
        sample_noise_features(feature_stream(), x, 2, dependence_strength=d)


@pytest.mark.parametrize("share", [-0.01, 1.01, 2, math.nan, math.inf])
def test_full_year_share_must_be_a_probability(share):
    with pytest.raises(ValueError, match="full_year_share must be"):
        sample_exposure(exposure_stream(), 10, full_year_share=share)


@pytest.mark.parametrize("share", [True, "0.25", None])
def test_full_year_share_must_be_a_number(share):
    with pytest.raises(TypeError, match="full_year_share must be a real number"):
        sample_exposure(exposure_stream(), 10, full_year_share=share)


def test_noise_arguments_are_validated():
    x = draw(10, 1.0)
    with pytest.raises(ValueError, match="k must be at least 0"):
        sample_noise_features(feature_stream(), x, -1, dependence_strength=1.0)
    for k in (True, 2.0, "2", None):
        with pytest.raises(TypeError, match="k must be an int"):
            sample_noise_features(feature_stream(), x, k, dependence_strength=1.0)
    with pytest.raises(TypeError, match="features must be a pandas DataFrame"):
        sample_noise_features(feature_stream(), x.to_numpy(), 2, dependence_strength=1.0)


# --- properties ----------------------------------------------------------------------


@given(
    seed=st.integers(0, 2**64),
    n=st.integers(1, 300),
    d=st.one_of(st.sampled_from([0.0, 0.5, 1.0]), st.floats(0.0, 1.0)),
    share=st.one_of(st.sampled_from([0.0, 1.0]), st.floats(0.0, 1.0)),
    k=st.integers(0, 12),
    data=st.data(),
)
def test_portfolio_properties(seed, n, d, share, k, data):
    stream = feature_stream(seed)
    x = sample_features(stream, n, dependence_strength=d)
    assert x.shape == (n, 10)
    assert not x.isna().any().any()
    check_constraints(x, d)

    exposure = sample_exposure(exposure_stream(seed), n, full_year_share=share)
    assert exposure.shape == (n,)
    assert (exposure > 0).all()
    assert (exposure <= 1).all()
    days = exposure_days(exposure)
    assert ((days >= 1) & (days <= 365)).all()

    noise = sample_noise_features(stream, x, k, dependence_strength=d)
    assert noise.shape == (n, k)
    assert np.isfinite(noise.to_numpy()).all()

    matrix, _ = linear_design(x)
    assert np.isfinite(matrix).all()

    # Prefix stability: a shorter sample is the beginning of the longer one.
    m = data.draw(st.integers(1, n))
    pd.testing.assert_frame_equal(sample_features(stream, m, dependence_strength=d), x.iloc[:m])
    np.testing.assert_array_equal(
        sample_exposure(exposure_stream(seed), m, full_year_share=share), exposure[:m]
    )
    pd.testing.assert_frame_equal(
        sample_noise_features(stream, x.iloc[:m], k, dependence_strength=d), noise.iloc[:m]
    )


# --- population statistics quoted in the spec (exact, no sampling) ---------------------


def test_population_statistics_quoted_in_the_spec():
    """Spec §4: "Simulated with these parameters (400 000 draws, d = 1)"."""
    pop = population(1.0)
    age_mean, age_sd = moments(np.arange(18, 91), pop["driver_age"])
    assert round(age_mean, 1) == 45.6
    assert round(age_sd, 1) == 14.3

    licence_mean, licence_sd = moments(np.arange(73), pop["licence_years"])
    assert round(licence_mean, 1) == 25.1
    age_licence = covariance(pop["age_licence"], np.arange(18, 91), np.arange(73))
    assert round(age_licence / (age_sd * licence_sd), 2) == 0.98

    values, p_bm = pop["bonus_malus_values"], pop["bonus_malus"]
    assert round(float(p_bm[values == 50][0]), 2) == 0.64
    assert values[np.searchsorted(np.cumsum(p_bm), 0.90)] == 76

    assert round(moments(np.arange(31), pop["vehicle_age"])[0], 1) == 6.7
    assert round(moments(np.arange(4, 16), pop["vehicle_power"])[0], 1) == 6.5

    # The spec quotes a median of 264 and an area share of 19 % for A from its simulation;
    # the exact values are 261.7 and 18.5 % (the other figures agree).
    assert round(density_quantile(1.0, 0.5), 1) == 261.7
    assert round(density_quantile(1.0, 0.05)) == 16
    assert round(density_quantile(1.0, 0.95), -2) == 4600
    assert np.round(100 * pop["area"], 1).tolist() == [18.5, 26.2, 18.0, 23.7, 12.2, 1.4]

    partial_mean = moments(np.arange(1, 365) / 365, partial_days_pmf())[0]
    assert round(0.25 + 0.75 * partial_mean, 2) == 0.56


def test_population_helper_is_consistent():
    marginals = (
        "driver_age", "licence_years", "bonus_malus", "vehicle_age", "vehicle_power",
        "vehicle_brand", "fuel", "region", "area",
    )  # fmt: skip
    joints = {  # joint table -> (marginal of the rows, marginal of the columns)
        "age_licence": ("driver_age", "licence_years"),
        "licence_bonus_malus": ("licence_years", "bonus_malus"),
        "age_power": ("driver_age", "vehicle_power"),
        "power_brand": ("vehicle_power", "vehicle_brand"),
        "vehicle_age_fuel": ("vehicle_age", "fuel"),
        "region_area": ("region", "area"),
    }
    full = population(1.0)
    for d in (0.0, 0.37, 0.5, 1.0):
        pop = population(d)
        for key in (*marginals, *joints):
            assert pop[key].min() >= 0, key
            assert pop[key].sum() == pytest.approx(1.0, abs=1e-12), key
        # The marginals do not depend on d, also as margins of the joint tables.
        for key in marginals:
            np.testing.assert_array_equal(pop[key], full[key])
        for key, (rows, columns) in joints.items():
            np.testing.assert_allclose(pop[key].sum(axis=1), full[rows], rtol=0, atol=1e-15)
            np.testing.assert_allclose(pop[key].sum(axis=0), full[columns], rtol=0, atol=1e-15)
        assert pop["log_density_moments"] == full["log_density_moments"]
        # The covariance of each coupled edge is d times its value at d = 1.
        for child, value in edge_covariances(d).items():
            assert value == pytest.approx(d * edge_covariances(1.0)[child], rel=1e-12, abs=1e-14)
        if d == 0.0:  # without coupling each joint table is the product of its margins
            for key in ("licence_bonus_malus", "age_power", "power_brand", "vehicle_age_fuel"):
                product = np.outer(pop[key].sum(axis=1), pop[key].sum(axis=0))
                np.testing.assert_allclose(pop[key], product, rtol=0, atol=1e-15)
    assert all(abs(value) > 0.1 for value in edge_correlations(1.0).values())
    assert partial_days_pmf().sum() == pytest.approx(1.0, abs=1e-12)


# --- statistical checks ----------------------------------------------------------------

# With these thresholds a correct sampler fails a single goodness-of-fit test with
# probability 1e-5 and a single z test with probability 7e-6. The fast tests below make
# about 55 tests and the slow ones about 100, so a correct sampler fails one of them with
# probability below 2e-3 (and the seeds are fixed, so the outcome never changes), while
# a wrong formula gives p-values that are smaller by many orders of magnitude.
P_MIN = 1e-5
Z_MAX = 4.5

N_FAST = 50_000
FAST_SEED = 20261212
N_STAT = 400_000  # the sample size of the simulation quoted in the spec
STAT_SEED = 20261211
D_STAT = [0.0, 0.5, 1.0]


@functools.lru_cache(maxsize=3)
def fast_sample(d):
    return sample_features(feature_stream(FAST_SEED), N_FAST, dependence_strength=d)


@functools.lru_cache(maxsize=3)
def big_sample(d):
    return sample_features(feature_stream(STAT_SEED), N_STAT, dependence_strength=d)


def goodness_of_fit(observed, probability):
    """p-value of the chi-square test of observed counts against cell probabilities.

    Impossible cells must be empty and are left out. Cells with an expected count
    below 5 are pooled into one cell (the pooling depends on the expected counts
    only); if that cell is still below 5 it is merged into a regular cell.
    """
    observed = np.asarray(observed, dtype=float).ravel()
    probability = np.asarray(probability, dtype=float).ravel()
    assert observed.shape == probability.shape
    possible = probability > 0
    assert (observed[~possible] == 0).all(), "an impossible value occurred"
    observed, probability = observed[possible], probability[possible]
    expected = probability / probability.sum() * observed.sum()
    small = expected < 5
    if small.any():
        pooled_observed, pooled_expected = observed[small].sum(), expected[small].sum()
        observed, expected = observed[~small], expected[~small]
        if pooled_expected >= 5:
            observed = np.append(observed, pooled_observed)
            expected = np.append(expected, pooled_expected)
        else:
            observed[-1] += pooled_observed
            expected[-1] += pooled_expected
    assert observed.size >= 2
    return float(stats.chisquare(observed, expected).pvalue)


def counts(*codes_and_sizes):
    """Contingency table of integer codes: counts(a, size_a, b, size_b, ...)."""
    codes, sizes = codes_and_sizes[0::2], codes_and_sizes[1::2]
    flat = np.ravel_multi_index(codes, sizes)
    return np.bincount(flat, minlength=int(np.prod(sizes))).reshape(sizes)


SIZES = {"driver_age": 73, "licence_years": 73, "bonus_malus": 60, "vehicle_age": 31,
         "vehicle_power": 12, "vehicle_brand": 12, "fuel": 3, "region": 20, "area": 6}  # fmt: skip


def feature_codes(x):
    """Integer codes of the features: offsets from the smallest value, or category codes."""
    values = population()["bonus_malus_values"]
    assert values.size == SIZES["bonus_malus"]
    bm = np.searchsorted(values, x["bonus_malus"].to_numpy())
    assert (values[bm] == x["bonus_malus"].to_numpy()).all()
    return {
        "driver_age": x["driver_age"].to_numpy() - 18,
        "licence_years": x["licence_years"].to_numpy(),
        "bonus_malus": bm,
        "vehicle_age": x["vehicle_age"].to_numpy(),
        "vehicle_power": x["vehicle_power"].to_numpy() - 4,
        **{
            name: x[name].cat.codes.to_numpy().astype(np.int64)
            for name in ("vehicle_brand", "fuel", "region", "area")
        },
    }


def marginal_p_values(x):
    """p-values of each feature's marginal against the exact one, the same at every d.

    For the density: the shares clipped to 1 and to 30 000, and between them the
    probability integral transform through the exact mixture CDF, which is uniform.
    """
    pop, code, n = population(), feature_codes(x), len(x)
    p_values = {
        name: goodness_of_fit(counts(code[name], size), pop[name]) for name, size in SIZES.items()
    }
    density = x["density"].to_numpy()
    cdf_low, cdf_high = (float(pop["log_density_cdf"](edge)) for edge in (0.0, math.log(30000)))
    at_low, at_high = density == 1.0, density == 30000.0
    p_values["density at 1"] = stats.binomtest(int(at_low.sum()), n, cdf_low).pvalue
    p_values["density at 30000"] = stats.binomtest(int(at_high.sum()), n, 1 - cdf_high).pvalue
    inside = density[~at_low & ~at_high]
    pit = (pop["log_density_cdf"](np.log(inside)) - cdf_low) / (cdf_high - cdf_low)
    assert pit.min() > 0
    assert pit.max() < 1
    p_values["density inside"] = goodness_of_fit(
        np.bincount((pit * 50).astype(int), minlength=50), np.full(50, 0.02)
    )
    return p_values


def covariance_z(x, d):
    """z statistics of the sample covariance of each coupled edge against its exact value.

    The products are centred at the exact means, so they are independent and identically
    distributed with mean Cov_d = d Cov_1 (`edge_covariances`).
    """
    pop, code = population(), feature_codes(x)
    m = pop["log_density_mean_by_region"]
    values = {  # (h(parent), g(child), exact mean of h, exact mean of g)
        "bonus_malus": (
            x["licence_years"].to_numpy(), x["bonus_malus"].to_numpy(),
            moments(np.arange(73), pop["licence_years"])[0],
            moments(pop["bonus_malus_values"], pop["bonus_malus"])[0],
        ),
        "vehicle_power": (
            x["driver_age"].to_numpy(), x["vehicle_power"].to_numpy(),
            moments(np.arange(18, 91), pop["driver_age"])[0],
            moments(np.arange(4, 16), pop["vehicle_power"])[0],
        ),
        "vehicle_brand": (
            x["vehicle_power"].to_numpy(), BRAND_SCORE[code["vehicle_brand"]],
            moments(np.arange(4, 16), pop["vehicle_power"])[0],
            moments(BRAND_SCORE, pop["vehicle_brand"])[0],
        ),
        "fuel": (
            x["vehicle_age"].to_numpy(), HYBRID[code["fuel"]],
            moments(np.arange(31), pop["vehicle_age"])[0],
            moments(HYBRID, pop["fuel"])[0],
        ),
        "density": (
            m[code["region"]], np.log(x["density"].to_numpy()),
            moments(m, pop["region"])[0], pop["log_density_moments"][0],
        ),
    }  # fmt: skip
    exact = edge_covariances(d)
    z = {}
    for child, (h, g, h_mean, g_mean) in values.items():
        products = (h - h_mean) * (g - g_mean)
        standard_error = float(products.std()) / math.sqrt(len(products))
        z[child] = (float(products.mean()) - exact[child]) / standard_error
    return z


@pytest.mark.parametrize("d", D_STAT)
def test_marginals_do_not_depend_on_dependence_strength(d):
    p_values = marginal_p_values(fast_sample(d))
    failed = {name: p for name, p in p_values.items() if p < P_MIN}
    assert not failed, failed


@pytest.mark.parametrize("d", D_STAT)
def test_covariance_with_the_parent_is_proportional_to_d(d):
    z = covariance_z(fast_sample(d), d)
    failed = {name: value for name, value in z.items() if abs(value) > Z_MAX}
    assert not failed, failed


def test_the_covariance_test_detects_a_wrong_dependence():
    # The z tests have power: at d = 0.5 the sample is far from the values of d = 0 and 1.
    x = fast_sample(0.5)
    for wrong in (0.0, 1.0):
        z = covariance_z(x, wrong)
        assert all(abs(value) > 2 * Z_MAX for value in z.values()), (wrong, z)


# --- statistical checks (slow) ---------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("d", D_STAT)
def test_distributions_match_the_spec(d):
    """Marginals and every coupling of the DAG against the exact distributions at d."""
    x = big_sample(d)
    pop = population(d)
    code = feature_codes(x)
    joints = {  # joint table -> (rows, columns)
        "age_licence": ("driver_age", "licence_years"),
        "licence_bonus_malus": ("licence_years", "bonus_malus"),
        "age_power": ("driver_age", "vehicle_power"),
        "power_brand": ("vehicle_power", "vehicle_brand"),
        "vehicle_age_fuel": ("vehicle_age", "fuel"),
        "region_area": ("region", "area"),
    }
    p_values = marginal_p_values(x)
    for key, (rows, columns) in joints.items():
        observed = counts(code[rows], SIZES[rows], code[columns], SIZES[columns])
        p_values[key] = goodness_of_fit(observed, pop[key])
    # The density given the region: P(log D <= t | r) = d F_r(t) + (1 - d) F(t) inside the
    # clipping range, F_r the normal CDF of region r and F the mixture. Its probability
    # integral transform, restricted to the policies inside (1, 30000), is uniform.
    density = x["density"].to_numpy()
    inside = (density > 1.0) & (density < 30000.0)
    t, r = np.log(density[inside]), code["region"][inside]
    mu, cdf = pop["log_density_mean_by_region"], pop["log_density_cdf"]
    low, high = 0.0, math.log(30000)

    def conditional(value):
        return d * stats.norm.cdf((value - mu[r]) / 1.1) + (1 - d) * cdf(value)

    pit = (conditional(t) - conditional(low)) / (conditional(high) - conditional(low))
    p_values["density given region"] = goodness_of_fit(
        np.bincount((pit * 50).astype(int), minlength=50), np.full(50, 0.02)
    )
    failed = {name: p for name, p in p_values.items() if p < P_MIN}
    assert not failed, failed


@pytest.mark.slow
@pytest.mark.parametrize("d", D_STAT)
def test_covariance_with_the_parent_is_proportional_to_d_in_a_large_sample(d):
    z = covariance_z(big_sample(d), d)
    failed = {name: value for name, value in z.items() if abs(value) > Z_MAX}
    assert not failed, failed


@pytest.mark.slow
def test_aggregates_quoted_in_the_spec():
    """The simulation of spec §4 (400 000 draws, d = 1) against the exact values."""
    x = big_sample(1.0)
    pop = population(1.0)
    root_n = math.sqrt(N_STAT)

    def z_mean(sample, mean, sd):
        return (float(np.mean(sample)) - mean) / (sd / root_n)

    def z_share(indicator, p):
        return (float(np.mean(indicator)) - p) / math.sqrt(p * (1 - p) / N_STAT)

    values, p_bm = pop["bonus_malus_values"], pop["bonus_malus"]
    age_mean, age_sd = moments(np.arange(18, 91), pop["driver_age"])
    licence_mean, licence_sd = moments(np.arange(73), pop["licence_years"])
    squares = (x["driver_age"] - age_mean) ** 2
    z = {
        "driver_age mean": z_mean(x["driver_age"], age_mean, age_sd),
        "driver_age variance": z_mean(squares, age_sd**2, float(np.std(squares))),
        "licence_years mean": z_mean(x["licence_years"], licence_mean, licence_sd),
        "bonus_malus at 50": z_share(x["bonus_malus"] == 50, float(p_bm[values == 50][0])),
        "bonus_malus mean": z_mean(x["bonus_malus"], *moments(values, p_bm)),
        "vehicle_age mean": z_mean(x["vehicle_age"], *moments(np.arange(31), pop["vehicle_age"])),
        "vehicle_power mean": z_mean(
            x["vehicle_power"], *moments(np.arange(4, 16), pop["vehicle_power"])
        ),
        "log density mean": z_mean(np.log(x["density"]), *pop["log_density_moments"]),
    }
    for q in (0.05, 0.5, 0.95):
        z[f"density quantile {q}"] = z_share(x["density"] < density_quantile(1.0, q), q)
    for code, label in enumerate("ABCDEF"):
        z[f"area {label}"] = z_share(x["area"].cat.codes == code, float(pop["area"][code]))
    failed = {name: value for name, value in z.items() if abs(value) > Z_MAX}
    assert not failed, failed

    # The 90th percentile of the bonus-malus and the correlation of age and licence years.
    assert float(np.quantile(x["bonus_malus"], 0.90, method="inverted_cdf")) == 76
    age_licence = covariance(pop["age_licence"], np.arange(18, 91), np.arange(73))
    products = (x["driver_age"] - age_mean) * (x["licence_years"] - licence_mean)
    assert abs(z_mean(products, age_licence, float(np.std(products)))) < Z_MAX
    assert round(float(np.corrcoef(x["driver_age"], x["licence_years"])[0, 1]), 2) == 0.98


@pytest.mark.slow
@pytest.mark.parametrize("d", [0.0, 0.5])
def test_correlation_of_age_and_licence_is_outside_the_knob(d):
    # licence_years <= driver_age - 18 and the licence delay are not couplings.
    x = big_sample(d)
    assert round(float(np.corrcoef(x["driver_age"], x["licence_years"])[0, 1]), 2) == 0.98


@pytest.mark.slow
def test_dependence_is_present_at_one_and_absent_at_zero():
    """Chi-square tests of independence for each coupling of the DAG."""

    def p_independent(x, parent, child):
        a = x[parent]
        if not isinstance(a.dtype, pd.CategoricalDtype):
            a = pd.qcut(a, 6, duplicates="drop")
        table = pd.crosstab(a, x[child]).to_numpy()
        table = table[:, table.sum(axis=0) >= 50]  # drop sparse columns
        return float(stats.chi2_contingency(table).pvalue)

    couplings = [
        ("driver_age", "vehicle_power"),
        ("licence_years", "bonus_malus"),
        ("vehicle_power", "vehicle_brand"),
        ("vehicle_age", "fuel"),
        ("region", "area"),
    ]
    for d, bound in ((1.0, 1e-100), (0.5, 1e-30)):
        x = big_sample(d)
        for parent, child in couplings:
            assert p_independent(x, parent, child) < bound, (d, parent, child)
    without = big_sample(0.0)
    for parent, child in couplings:
        assert p_independent(without, parent, child) > P_MIN, (parent, child)


@pytest.mark.slow
@pytest.mark.parametrize("share", [0.0, 0.25, 0.7])
def test_exposure_distribution(share):
    exposure = sample_exposure(exposure_stream(STAT_SEED), N_STAT, full_year_share=share)
    days = exposure_days(exposure)
    full = days == 365
    if share == 0.0:
        assert not full.any()
    else:
        z = (full.mean() - share) / math.sqrt(share * (1 - share) / N_STAT)
        assert abs(z) < Z_MAX
    pmf = partial_days_pmf()
    partial = days[~full]
    assert goodness_of_fit(np.bincount(partial - 1, minlength=364), pmf) > P_MIN
    # Mean exposure: 0.56 at the default share (spec §4.5).
    partial_mean, partial_sd = moments(np.arange(1, 365) / 365, pmf)
    mean = share + (1 - share) * partial_mean
    variance = share + (1 - share) * (partial_sd**2 + partial_mean**2) - mean**2
    assert abs(exposure.mean() - mean) / math.sqrt(variance / N_STAT) < Z_MAX
    if share == 0.25:
        assert round(float(exposure.mean()), 2) == 0.56


@pytest.mark.slow
@pytest.mark.parametrize("d", [0.0, 0.5, 1.0])
def test_noise_features_statistics(d):
    """Mean, variance and correlation with the base feature against their exact values."""
    x = big_sample(d)
    noise = sample_noise_features(feature_stream(STAT_SEED), x, 10, dependence_strength=d)
    pop = population(d)  # the marginals of the base features are the same at every d
    exact = {
        "driver_age": moments(np.arange(18, 91), pop["driver_age"]),
        "bonus_malus": moments(pop["bonus_malus_values"], pop["bonus_malus"]),
        "vehicle_age": moments(np.arange(31), pop["vehicle_age"]),
        "density": pop["log_density_moments"],
        "vehicle_power": moments(np.arange(4, 16), pop["vehicle_power"]),
    }
    rho = 0.5 * d
    problems = {}

    def z_mean(terms, expected):  # the terms are independent and identically distributed
        return (float(np.mean(terms)) - expected) / (float(np.std(terms)) / math.sqrt(N_STAT))

    for j in range(1, 11):
        column = noise[f"aux_{j:02d}"].to_numpy()
        feature, formula, c, s = NOISE_BASES[(j - 1) % 5]
        t = x[feature].to_numpy().astype(float)
        t = np.log(t) if formula == "log(x)" else t
        t_mean, t_sd = exact[feature]
        r = rho if j % 2 == 1 else 0.0
        # aux = r * (t - c) / s + sqrt(1 - r^2) * eps under the exact distribution of t.
        mean = r * (t_mean - c) / s
        variance = (r * t_sd / s) ** 2 + 1 - r**2
        covariance = r * t_sd**2 / s
        z = {
            "mean": z_mean(column, mean),
            "variance": z_mean((column - mean) ** 2, variance),
            "covariance with the base": z_mean((column - mean) * (t - t_mean), covariance),
        }
        problems.update({(j, key): value for key, value in z.items() if abs(value) > Z_MAX})
        correlation = float(np.corrcoef(column, t)[0, 1])
        assert abs(correlation - covariance / (t_sd * math.sqrt(variance))) < 0.01, j
    assert not problems, problems


@pytest.mark.slow
@pytest.mark.parametrize("d", [0.5, 1.0])
def test_one_million_policies(d):
    x = sample_features(feature_stream(1), 1_000_000, dependence_strength=d)
    exposure = sample_exposure(exposure_stream(1), 1_000_000, full_year_share=0.25)
    assert x.shape == (1_000_000, 10)
    assert exposure.shape == (1_000_000,)
    check_constraints(x, d)
    exposure_days(exposure)
    pd.testing.assert_frame_equal(x.iloc[:1_000], draw(1_000, d, seed=1))
