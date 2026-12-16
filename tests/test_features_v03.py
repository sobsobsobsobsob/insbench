"""The v0.3 feature sampler: vehicle models, postcodes and covariate drift (spec §12.3-§12.8).

`sample_features` gains the columns ``vehicle_model`` and ``postcode`` and the
covariate-drift transports; `feature_dag` describes them. At the defaults
everything is the v0.2 sampler, bit for bit.
"""

import dataclasses
import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, special, stats

from insbench import geography, portfolio, timeline
from insbench.config import resolve_knobs
from insbench.portfolio import (
    FEATURES,
    MIN_MODELS_PER_BRAND,
    MODEL_ZIPF_EXPONENT,
    feature_dag,
    sample_exposure,
    sample_features,
    sample_noise_features,
    sample_vehicle_models,
    vehicle_model_catalogue,
)
from insbench.rng import sample_stream, world_stream
from tests.golden._golden import DATA_DIR, compare, snapshot

N_MODELS = 400
N_CODES = 2000
D_VALUES = (0.0, 0.5, 1.0)
LAST_DAY = timeline.N_START_DAYS - 1  # 1825: tau = 5 years


def feature_stream(seed=0):
    return lambda name: sample_stream(seed, "features", name)


def draw(n=3_000, d=1.0, seed=0, **kwargs):
    return sample_features(feature_stream(seed), n, dependence_strength=d, **kwargs)


def start_days(n, seed=0):
    return timeline.sample_start_days(seed, n)


def recorded(n, d, **kwargs):
    """The sub-streams that sample_features asks for, in order, and its output."""
    names = []

    def stream(name):
        names.append(name)
        return sample_stream(0, "features", name)

    return names, sample_features(stream, n, dependence_strength=d, **kwargs)


# --- defaults: the v0.2 sampler, bit for bit ------------------------------------------


@pytest.mark.parametrize("d", D_VALUES)
def test_defaults_are_the_v02_sampler(d):
    base = draw(d=d)
    explicit = draw(d=d, n_vehicle_models=0, n_postcodes=0, covariate_drift=0.0, start_days=None)
    pd.testing.assert_frame_equal(explicit, base, check_exact=True)
    assert list(base.columns) == list(FEATURES)
    # At xi = 0 the start days change nothing, whatever they are.
    for days in (start_days(3_000), np.full(3_000, LAST_DAY)):
        pd.testing.assert_frame_equal(
            draw(d=d, covariate_drift=0.0, start_days=days), base, check_exact=True
        )


def test_no_transport_runs_without_drift(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a transport ran at covariate_drift = 0")

    for name in ("drift_driver_age", "drift_vehicle_age", "drift_density", "drift_fuel"):
        monkeypatch.setattr(timeline, name, refuse)
    for d in D_VALUES:
        draw(d=d, start_days=np.full(3_000, LAST_DAY), n_vehicle_models=24, n_postcodes=200)


@pytest.mark.parametrize("d", D_VALUES)
def test_defaults_use_the_v02_streams(d):
    names, _ = recorded(500, d)
    names_drift, _ = recorded(500, d, covariate_drift=1.0, start_days=np.full(500, LAST_DAY))
    assert names_drift == names  # drift transports draws, it adds or drops none
    assert {"vehicle_model", "postcode", "ghost_density", "couple_postcode"}.isdisjoint(names)
    assert not any(name.startswith(("timeline", "split", "exposure")) for name in names)


@pytest.mark.parametrize("level", [0, 1, 2])
def test_explicit_defaults_reproduce_the_golden_worlds(level):
    """The direct sampler call with the new arguments gives the X of world_l*_d0.json."""
    knobs = resolve_knobs(level)
    n = 5_000
    features = draw(
        n,
        d=knobs.dependence_strength,
        n_vehicle_models=0,
        n_postcodes=0,
        covariate_drift=0.0,
        start_days=start_days(n),
    )
    noise = sample_noise_features(
        feature_stream(), features, knobs.n_noise_features, dependence_strength=1.0
    )
    X = pd.concat([features, noise], axis=1)  # noqa: N806
    # The random split of spec §3.1 at test_size 0.2, computed here from split/random.
    order = np.argsort(sample_stream(0, "split", "random").random(n), kind="stable")
    in_test = np.zeros(n, dtype=bool)
    in_test[order[: math.floor(0.2 * n + 0.5)]] = True
    columns = {}
    for part, positions in (("train", np.flatnonzero(~in_test)), ("test", np.flatnonzero(in_test))):
        columns[f"{part}/policy_id"] = positions + 1
        rows = X.iloc[positions].reset_index(drop=True)
        for name, values in rows.items():
            columns[f"{part}/X/{name}"] = values
    document = json.loads((DATA_DIR / f"world_l{level}_d0.json").read_text(encoding="utf-8"))
    expected = {key: value for key, value in document["columns"].items() if key in columns}
    assert set(expected) == set(columns)
    assert compare(expected, snapshot(columns)) == []


# --- columns of X ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n_models", "n_codes", "extra"),
    [
        (N_MODELS, 0, ["vehicle_model"]),
        (0, N_CODES, ["postcode"]),
        (N_MODELS, N_CODES, ["vehicle_model", "postcode"]),
    ],
)
def test_column_order_and_dtypes(n_models, n_codes, extra):
    X = draw(n_vehicle_models=n_models, n_postcodes=n_codes)  # noqa: N806
    assert list(X.columns) == [*FEATURES, *extra]
    assert isinstance(X.index, pd.RangeIndex)
    if n_models:
        column = X["vehicle_model"]
        assert isinstance(column.dtype, pd.CategoricalDtype)
        assert not column.cat.ordered
        assert tuple(column.cat.categories) == vehicle_model_catalogue(n_models).labels
    if n_codes:
        column = X["postcode"]
        assert isinstance(column.dtype, pd.CategoricalDtype)
        assert not column.cat.ordered
        assert tuple(column.cat.categories) == geography.geometry(n_codes).labels
    assert X.notna().all().all()


@pytest.mark.parametrize("d", D_VALUES)
@pytest.mark.parametrize("xi", [0.0, 1.0])
def test_hc_columns_leave_the_base_columns_unchanged(d, xi):
    days = start_days(4_000)
    base = draw(4_000, d=d, covariate_drift=xi, start_days=days)
    for n_models, n_codes in ((N_MODELS, 0), (0, N_CODES), (2000, 5000), (24, 200)):
        wide = draw(
            4_000,
            d=d,
            covariate_drift=xi,
            start_days=days,
            n_vehicle_models=n_models,
            n_postcodes=n_codes,
        )
        pd.testing.assert_frame_equal(wide[list(FEATURES)], base, check_exact=True)


@pytest.mark.parametrize("d", D_VALUES)
def test_nesting_for_every_policy(d):
    days = start_days(20_000, seed=3)
    for xi in (0.0, 1.0):
        X = draw(  # noqa: N806
            20_000,
            d=d,
            seed=3,
            n_vehicle_models=N_MODELS,
            n_postcodes=N_CODES,
            covariate_drift=xi,
            start_days=days,
        )
        brand_of_model = X["vehicle_model"].astype(str).str[:3]
        assert (brand_of_model == X["vehicle_brand"].astype(str)).all()
        region_codes = portfolio.category_codes("region", X["region"])
        postcode_codes = geography.postcode_codes(X["postcode"], N_CODES)
        np.testing.assert_array_equal(
            geography.geometry(N_CODES).region[postcode_codes], region_codes
        )


@pytest.mark.parametrize("d", D_VALUES)
def test_hc_columns_are_the_samplers_of_spec_12_4_and_12_5(d):
    n = 5_000
    X = draw(n, d=d, n_vehicle_models=N_MODELS, n_postcodes=N_CODES)  # noqa: N806
    models = sample_vehicle_models(feature_stream(), X["vehicle_brand"], N_MODELS)
    pd.testing.assert_series_equal(
        X["vehicle_model"], pd.Series(models, name="vehicle_model"), check_exact=True
    )
    # The latent normal Z of the density draw (before the clip), untransported.
    latent = feature_stream()("density").standard_normal(n)
    region = portfolio.category_codes("region", X["region"])
    codes = geography.draw_postcodes(0, region, latent, N_CODES, dependence_strength=d)
    np.testing.assert_array_equal(geography.postcode_codes(X["postcode"], N_CODES), codes)


def test_reference_sample_streams_give_the_reference_hc_columns():
    """With the world streams ref/... at d = 1 the sampler gives the hc columns of R (§12.3)."""
    n = 4_000

    def ref(name):
        return world_stream(9, "ref", name)

    X = sample_features(  # noqa: N806
        ref, n, dependence_strength=1.0, n_vehicle_models=N_MODELS, n_postcodes=N_CODES
    )
    latent = ref("density").standard_normal(n)
    region = portfolio.category_codes("region", X["region"])
    np.testing.assert_array_equal(
        geography.postcode_codes(X["postcode"], N_CODES),
        geography.reference_postcodes(9, region, latent, N_CODES),
    )
    models = sample_vehicle_models(ref, X["vehicle_brand"], N_MODELS)
    np.testing.assert_array_equal(np.asarray(X["vehicle_model"]), np.asarray(models))


@pytest.mark.parametrize(
    ("d", "extra"),
    [
        (1.0, ["vehicle_model", "postcode"]),
        (0.5, ["vehicle_model", "postcode", "ghost_density", "couple_postcode"]),
        (0.0, ["vehicle_model", "postcode", "ghost_density"]),
    ],
)
def test_hc_streams(d, extra):
    base, _ = recorded(300, d)
    names, _ = recorded(300, d, n_vehicle_models=N_MODELS, n_postcodes=N_CODES)
    assert names[: len(base)] == base
    assert names[len(base) :] == extra  # one call each, after the base features


@pytest.mark.parametrize("d", D_VALUES)
def test_prefix_stability(d):
    n, days = 3_000, start_days(3_000, seed=2)
    kwargs = {"n_vehicle_models": N_MODELS, "n_postcodes": N_CODES, "covariate_drift": 0.7}
    full = draw(n, d=d, seed=2, start_days=days, **kwargs)
    for m in (1, 17, 1_000):
        part = draw(m, d=d, seed=2, start_days=days[:m], **kwargs)
        pd.testing.assert_frame_equal(part, full.iloc[:m], check_exact=True)


# --- covariate drift: the transports ---------------------------------------------------


def test_transports_apply_the_timeline_functions_at_full_coupling():
    n, xi = 20_000, 0.8
    days = start_days(n, seed=4)
    tau = timeline.years(days)
    X = draw(n, seed=4, covariate_drift=xi, start_days=days)  # noqa: N806
    stream = feature_stream(4)
    age = timeline.drift_driver_age(stream("driver_age").beta(2.0, 3.2, n), tau, xi)
    delay = stream("licence_years").exponential(3.0, n)
    licence = np.maximum(0, age - 18 - np.floor(delay).astype(np.int64))
    vehicle_age = timeline.drift_vehicle_age(stream("vehicle_age").gamma(1.6, 4.5, n), tau, xi)
    fuel = timeline.drift_fuel(stream("fuel").random(n), vehicle_age, tau, xi)
    region = portfolio._region(stream("region").random(n))
    log_density = portfolio._region_log_density()[region] + 1.1 * stream("density").standard_normal(
        n
    )
    density = timeline.drift_density(log_density, tau, xi)
    np.testing.assert_array_equal(X["driver_age"], age)
    np.testing.assert_array_equal(X["licence_years"], licence)
    np.testing.assert_array_equal(X["vehicle_age"], vehicle_age)
    np.testing.assert_array_equal(portfolio.category_codes("fuel", X["fuel"]), fuel)
    np.testing.assert_array_equal(portfolio.category_codes("region", X["region"]), region)
    np.testing.assert_array_equal(X["density"].to_numpy(), density)
    np.testing.assert_array_equal(
        portfolio.category_codes("area", X["area"]), portfolio._area_codes(density)
    )
    # The followers use the drifted parents: power from the drifted age, the brand from it.
    p = portfolio._power_probability()[age - 18]
    power = 4 + stream("vehicle_power").binomial(11, p, n)
    np.testing.assert_array_equal(X["vehicle_power"], power)
    brand = portfolio._inverse_cdf_rows(
        stream("vehicle_brand").random(n), power - 4, portfolio._brand_cdf()
    )
    np.testing.assert_array_equal(
        portfolio.category_codes("vehicle_brand", X["vehicle_brand"]), brand
    )


def test_ghost_parents_get_the_same_transport():
    """At d = 0 every coupled feature uses its ghost, each transported with the own tau."""
    n, xi = 20_000, 1.0
    days = start_days(n, seed=5)
    tau = timeline.years(days)
    X = draw(n, d=0.0, seed=5, covariate_drift=xi, start_days=days)  # noqa: N806
    stream = feature_stream(5)
    table = portfolio._bonus_malus_table()

    # bonus_malus <- ghost licence years: a transported ghost age, then a ghost delay.
    first, second = stream("ghost_licence_years").spawn(2)
    ghost_age = timeline.drift_driver_age(first.beta(2.0, 3.2, n), tau, xi)
    ghost_licence = np.maximum(0, ghost_age - 18 - np.floor(second.exponential(3.0, n)).astype(int))
    rate = np.where(ghost_licence < 3, 0.35, 0.20)
    claims = np.minimum(8, stream("bonus_malus").poisson(rate, n))
    np.testing.assert_array_equal(X["bonus_malus"], table[np.minimum(ghost_licence, 13), claims])

    # vehicle_power <- ghost driver age.
    ghost_age = timeline.drift_driver_age(stream("ghost_driver_age").beta(2.0, 3.2, n), tau, xi)
    p = portfolio._power_probability()[ghost_age - 18]
    np.testing.assert_array_equal(
        X["vehicle_power"], 4 + stream("vehicle_power").binomial(11, p, n)
    )

    # vehicle_brand <- ghost power: a transported ghost age, then the binomial.
    first, second = stream("ghost_vehicle_power").spawn(2)
    ghost_age = timeline.drift_driver_age(first.beta(2.0, 3.2, n), tau, xi)
    ghost_power = 4 + second.binomial(11, portfolio._power_probability()[ghost_age - 18], n)
    brand = portfolio._inverse_cdf_rows(
        stream("vehicle_brand").random(n), ghost_power - 4, portfolio._brand_cdf()
    )
    np.testing.assert_array_equal(
        portfolio.category_codes("vehicle_brand", X["vehicle_brand"]), brand
    )

    # fuel <- ghost vehicle age, transported; the fuel row uses V' and the own tau.
    ghost_vehicle = timeline.drift_vehicle_age(
        stream("ghost_vehicle_age").gamma(1.6, 4.5, n), tau, xi
    )
    fuel = timeline.drift_fuel(stream("fuel").random(n), ghost_vehicle, tau, xi)
    np.testing.assert_array_equal(portfolio.category_codes("fuel", X["fuel"]), fuel)

    # density <- ghost region, not transported; the log density is shifted.
    ghost_region = portfolio._region(stream("ghost_region").random(n))
    log_density = portfolio._region_log_density()[ghost_region] + 1.1 * stream(
        "density"
    ).standard_normal(n)
    np.testing.assert_array_equal(
        X["density"].to_numpy(), timeline.drift_density(log_density, tau, xi)
    )


@pytest.mark.parametrize("d", D_VALUES)
def test_drift_at_time_zero_is_bit_identical(d):
    kwargs = {"n_vehicle_models": N_MODELS, "n_postcodes": N_CODES}
    base = draw(5_000, d=d, **kwargs)
    for xi in (0.3, 1.0):
        same = draw(
            5_000, d=d, covariate_drift=xi, start_days=np.zeros(5_000, dtype=np.int64), **kwargs
        )
        pd.testing.assert_frame_equal(same, base, check_exact=True)


@pytest.mark.parametrize("d", D_VALUES)
def test_what_does_not_drift_is_paired_across_xi(d):
    n = 20_000
    days = start_days(n, seed=6)
    kwargs = {"n_vehicle_models": N_MODELS, "n_postcodes": N_CODES, "start_days": days}
    still = draw(n, d=d, seed=6, covariate_drift=0.0, **kwargs)
    weak = draw(n, d=d, seed=6, covariate_drift=0.3, **kwargs)
    strong = draw(n, d=d, seed=6, covariate_drift=1.0, **kwargs)
    for name in ("region", "postcode"):  # region and the latent Z are not transported
        pd.testing.assert_series_equal(strong[name], still[name], check_exact=True)
        pd.testing.assert_series_equal(weak[name], still[name], check_exact=True)
    # Paired transports: policy by policy, a larger xi moves further in the same direction.
    for name in ("driver_age", "vehicle_age", "density"):
        assert (weak[name] >= still[name]).all()
        assert (strong[name] >= weak[name]).all()
        assert (strong[name] > still[name]).any()
    # The log density moves by exactly 0.04 xi tau where no clip is active.
    inside = (still["density"] > 1.0) & (still["density"] < 30_000.0)
    inside &= strong["density"] < 30_000.0
    shift = np.log(strong["density"][inside]) - np.log(still["density"][inside])
    np.testing.assert_allclose(shift, 0.04 * timeline.years(days)[inside], rtol=0, atol=1e-12)
    assert start_days(n, seed=6).tolist() == days.tolist()  # the input is not changed


def test_exposure_does_not_depend_on_the_features():
    """Exposure has its own streams and no drift; its integer days give it bit for bit."""

    def exposure(name):
        return sample_stream(0, "exposure", name)

    for share in (0.0, 0.25, 1.0):
        days = portfolio._exposure_days(exposure, 5_000, full_year_share=share)
        assert days.dtype == np.int64
        assert int(days.min()) >= 1
        assert int(days.max()) <= 365
        e = sample_exposure(exposure, 5_000, full_year_share=share)
        np.testing.assert_array_equal(e, days / 365.0)
        np.testing.assert_array_equal(timeline.days_at_risk(e), days)


def test_noise_features_follow_the_drifted_base_features():
    n = 10_000
    days = np.full(n, LAST_DAY)
    X = draw(n, covariate_drift=1.0, start_days=days, n_vehicle_models=N_MODELS)  # noqa: N806
    noise = sample_noise_features(feature_stream(), X, 2, dependence_strength=1.0)
    eps = feature_stream()("aux_01").standard_normal(n)
    expected = 0.5 * ((X["driver_age"] - 45.58) / 14.27) + math.sqrt(0.75) * eps
    np.testing.assert_allclose(noise["aux_01"], expected, rtol=1e-15, atol=1e-15)
    # The hc columns are not read by the noise features.
    narrow = sample_noise_features(feature_stream(), X[list(FEATURES)], 2, dependence_strength=1.0)
    pd.testing.assert_frame_equal(noise, narrow, check_exact=True)


# --- covariate drift: exact population values at time tau ------------------------------

REGION_MEDIANS = np.array(
    [
        1200,
        45,
        300,
        90,
        2500,
        150,
        60,
        700,
        35,
        220,
        400,
        80,
        1600,
        120,
        55,
        500,
        260,
        70,
        900,
        180,
    ],
    dtype=float,
)
BRAND_SHARES = np.array([12, 10, 9, 8, 7, 6, 5, 4, 3, 3, 2, 1], dtype=float)
BRAND_SLOPES = np.array([-0.6, -0.4, -0.3, -0.2, -0.1, 0, 0, 0.1, 0.2, 0.3, 0.5, 0.8])
AREA_EDGES = np.array([50.0, 200.0, 500.0, 2000.0, 10000.0])


def spec_bonus_malus_table():
    table = np.zeros((14, 9), dtype=np.int64)
    for years in range(14):
        for claims in range(9):
            b = 100
            for _ in range(years):
                b = max(50, math.floor(95 * b / 100))
            for _ in range(claims):
                b = min(230, math.floor(125 * b / 100))
            table[years, claims] = b
    return table


def drifted_population(tau, xi=1.0):
    """Exact population distributions of spec §12.8 at time tau, from the formulas there."""
    gamma = math.exp(-0.03 * xi * tau)
    j = np.arange(1, 73)
    survival = np.concatenate(([1.0], stats.beta.sf((j / 73.0) ** (1.0 / gamma), 2.0, 3.2), [0.0]))
    age_pmf = survival[:-1] - survival[1:]  # ages 18..90
    ages = np.arange(18, 91)

    v = np.arange(1, 31)
    survival = np.concatenate(
        ([1.0], special.gammaincc(1.6, v * math.exp(-0.04 * xi * tau) / 4.5), [0.0])
    )
    vehicle_pmf = survival[:-1] - survival[1:]  # vehicle ages 0..30
    vehicles = np.arange(0, 31, dtype=float)
    diesel = 0.1 + 0.04 * (vehicles - 7) - 0.30 * xi * tau
    hybrid = -2.0 - 0.30 * (vehicles - 3) + 0.50 * xi * tau * np.exp(-vehicles / 5)
    weights = np.exp(np.stack([np.zeros(31), diesel, hybrid], axis=1))
    fuel = vehicle_pmf @ (weights / weights.sum(axis=1, keepdims=True))

    # Licence years: L = max(0, A - 18 - floor(E)), Pr(floor E = k) = e^{-k/3} (1 - e^{-1/3}).
    k = np.arange(0, 73)
    delay_pmf = np.exp(-k / 3.0) * (1.0 - math.exp(-1.0 / 3.0))
    licence_pmf = np.zeros(73)
    for a, pa in zip(ages, age_pmf, strict=True):
        span = a - 18
        licence_pmf[: span + 1] += pa * delay_pmf[: span + 1][::-1]
        licence_pmf[0] += pa * (1.0 - delay_pmf[: span + 1].sum())
    licence_mean = float(np.arange(73) @ licence_pmf)
    # Bonus-malus: T[min(13, L), min(8, Poisson(0.20 + 0.15 [L < 3]))].
    table = spec_bonus_malus_table()
    bonus_mean = 0.0
    for years, pl in enumerate(licence_pmf):
        rate = 0.35 if years < 3 else 0.20
        claims = stats.poisson.pmf(np.arange(9), rate)
        claims[8] += 1.0 - claims.sum()
        bonus_mean += pl * float(claims @ table[min(years, 13)])

    # Power and brand.
    logit = math.log(0.22 / 0.78) + 0.25 * (ages - 45.0) / 14.0
    p = 1.0 / (1.0 + np.exp(-logit))
    power_pmf = age_pmf @ stats.binom.pmf(np.arange(12)[None, :], 11, p[:, None])  # P = 4..15
    tilt = np.exp(BRAND_SLOPES[None, :] * (np.arange(4, 16)[:, None] - 6.4) / 2.0)
    rows = BRAND_SHARES[None, :] * tilt
    brand = power_pmf @ (rows / rows.sum(axis=1, keepdims=True))

    # Log density: a mixture of N(m_r + 0.04 xi tau, 1.1^2) over the regions (no clip inside).
    region = np.arange(1, 21) ** -0.8
    region /= region.sum()
    centre = np.log(REGION_MEDIANS) + 0.04 * xi * tau

    def density_cdf(x):
        return float(region @ stats.norm.cdf((math.log(x) - centre) / 1.1))

    cdf = np.array([density_cdf(edge) for edge in AREA_EDGES])
    area = np.diff(np.concatenate(([0.0], cdf, [1.0])))
    median = math.exp(
        optimize.brentq(lambda q: density_cdf(math.exp(q)) - 0.5, 0.0, 10.0, xtol=1e-14)
    )
    return {
        "driver_age": float(ages @ age_pmf),
        "vehicle_age": float(vehicles @ vehicle_pmf),
        "licence_years": licence_mean,
        "bonus_malus": bonus_mean,
        "vehicle_power": float(np.arange(4, 16) @ power_pmf),
        "fuel": fuel,
        "brand": brand,
        "area": area,
        "density_median": median,
        "hybrid_new": float(
            (vehicle_pmf[:3] @ (weights[:3, 2] / weights[:3].sum(axis=1))) / vehicle_pmf[:3].sum()
        ),
    }


@pytest.mark.parametrize(
    ("tau", "values"),
    [
        (0.0, (45.58, 6.680, (45.45, 49.88, 4.67), 11.3, 261.7)),
        (2.5, (47.31, 7.416, (57.69, 31.62, 10.69), 31.4, 289.2)),
        (5.0, (49.04, 8.215, (64.41, 17.88, 17.71), 57.9, 319.6)),
    ],
)
def test_exact_population_values_are_those_of_the_spec_table(tau, values):
    """The independent formulas of the test reproduce the table of spec §12.8 (xi = 1)."""
    age, vehicle, fuel, hybrid_new, median = values
    population = drifted_population(tau)
    assert population["driver_age"] == pytest.approx(age, abs=0.0051)
    assert population["vehicle_age"] == pytest.approx(vehicle, abs=0.00051)
    np.testing.assert_allclose(100 * population["fuel"], fuel, rtol=0, atol=0.0051)
    assert 100 * population["hybrid_new"] == pytest.approx(hybrid_new, abs=0.051)
    # The median moves by exactly exp(0.04 xi tau). The table's 319.6 at tau = 5 is
    # 261.7 * exp(0.2) from the rounded median; the exact value is 319.65.
    shift = math.exp(0.04 * tau)
    assert population["density_median"] / shift == pytest.approx(261.7109, abs=1e-4)
    assert population["density_median"] == pytest.approx(median, abs=0.051 * shift)


@pytest.fixture(scope="module")
def drifted_samples():
    """200,000 policies starting on the last start day (tau = 5), xi = 1, at each d."""
    n = 200_000
    days = np.full(n, LAST_DAY)
    return {d: draw(n, d=d, seed=7, covariate_drift=1.0, start_days=days) for d in D_VALUES}


@pytest.mark.parametrize("d", D_VALUES)
def test_drifted_marginals_match_the_population_at_every_d(drifted_samples, d):
    """At a fixed tau every DAG marginal is the exact population value, whatever d is (D-055).

    Each check allows 4 standard errors of its sample statistic (sample sd / sqrt(n)
    for a mean, sqrt(p (1 - p) / n) for a share); with about 30 checks per d the
    chance of a false alarm under the null is below 0.2 %, and the seed is fixed.
    """
    X = drifted_samples[d]  # noqa: N806
    n = len(X)
    population = drifted_population(5.0)
    for name in ("driver_age", "vehicle_age", "licence_years", "bonus_malus", "vehicle_power"):
        values = X[name].to_numpy(dtype=float)
        se = values.std() / math.sqrt(n)
        assert abs(values.mean() - population[name]) < 4 * se, name

    def shares(name, expected):
        codes = portfolio.category_codes(name, X[name])
        observed = np.bincount(codes, minlength=len(expected)) / n
        se = np.sqrt(expected * (1 - expected) / n)
        assert (np.abs(observed - expected) < 4 * se).all(), (name, observed, expected)

    shares("fuel", population["fuel"])
    shares("vehicle_brand", population["brand"])
    shares("area", population["area"])
    below = float((X["density"] <= population["density_median"]).mean())
    assert abs(below - 0.5) < 4 * math.sqrt(0.25 / n)
    # The region does not drift: its shares are those of spec §4.
    region = np.arange(1, 21) ** -0.8
    shares("region", region / region.sum())


def test_drift_moves_the_portfolio(drifted_samples):
    """The stress is visible: at tau = 5 and xi = 1 the portfolio is older and less diesel."""
    X = drifted_samples[1.0]  # noqa: N806
    base = draw(len(X), seed=7)
    assert X["driver_age"].mean() > base["driver_age"].mean() + 3
    assert X["vehicle_age"].mean() > base["vehicle_age"].mean() + 1
    assert (X["fuel"] == "diesel").mean() < (base["fuel"] == "diesel").mean() - 0.25


# --- validation -----------------------------------------------------------------------


def refusing_stream(name):
    raise AssertionError(f"stream {name!r} drawn before the arguments were checked")


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        (
            {"n_vehicle_models": 23},
            ValueError,
            "n_vehicle_models must be 0 or an integer from 24 to 2000, got 23",
        ),
        ({"n_vehicle_models": 2001}, ValueError, "from 24 to 2000, got 2001"),
        ({"n_vehicle_models": -1}, ValueError, "n_vehicle_models must be 0 or"),
        ({"n_vehicle_models": True}, TypeError, "n_vehicle_models must be an int"),
        ({"n_vehicle_models": 400.0}, TypeError, "n_vehicle_models must be an int"),
        (
            {"n_postcodes": 199},
            ValueError,
            "n_postcodes must be 0 or an integer from 200 to 5000, got 199",
        ),
        ({"n_postcodes": 5001}, ValueError, "from 200 to 5000, got 5001"),
        ({"n_postcodes": "2000"}, TypeError, "n_postcodes must be an int"),
        ({"covariate_drift": -0.1}, ValueError, r"covariate_drift must be in \[0, 1\]"),
        ({"covariate_drift": 1.5}, ValueError, r"covariate_drift must be in \[0, 1\]"),
        ({"covariate_drift": float("nan")}, ValueError, "covariate_drift must be finite"),
        ({"covariate_drift": "0.5"}, TypeError, "covariate_drift must be a real number"),
        ({"covariate_drift": True}, TypeError, "covariate_drift must be a real number"),
        ({"covariate_drift": 0.5}, ValueError, "covariate_drift > 0 needs start_days"),
        (
            {"start_days": np.zeros(9, dtype=np.int64)},
            ValueError,
            r"start_days must have shape \(10,\)",
        ),
        (
            {"start_days": np.zeros((10, 1), dtype=np.int64)},
            ValueError,
            "start_days must have shape",
        ),
        ({"start_days": np.full(10, 1826)}, ValueError, "start_days must be days from 0 to 1825"),
        ({"start_days": np.full(10, -1)}, ValueError, "start_days must be days from 0 to 1825"),
        ({"start_days": np.zeros(10)}, TypeError, "start_days must be an array of integers"),
        ({"start_days": ["0"] * 10}, TypeError, "start_days must be an array of integers"),
    ],
)
def test_validation_before_any_draw(kwargs, error, match):
    with pytest.raises(error, match=match):
        sample_features(refusing_stream, 10, dependence_strength=1.0, **kwargs)


def test_accepted_argument_forms():
    days = start_days(500)
    base = draw(
        500, n_vehicle_models=N_MODELS, n_postcodes=N_CODES, covariate_drift=0.5, start_days=days
    )
    other = draw(
        500,
        n_vehicle_models=np.int64(N_MODELS),
        n_postcodes=np.int32(N_CODES),
        covariate_drift=np.float32(0.5),
        start_days=days.astype(np.int32).tolist(),
    )
    pd.testing.assert_frame_equal(other, base, check_exact=True)
    read_only = days.copy()
    read_only.flags.writeable = False
    draw(500, covariate_drift=1, start_days=read_only)  # an int knob value is a real number


# --- feature_dag -----------------------------------------------------------------------


def hc_knobs(level=2, **changes):
    return dataclasses.replace(resolve_knobs(level), **changes)


@pytest.mark.parametrize("level", [0, 1, 2])
def test_feature_dag_of_the_presets_is_the_default(level):
    assert feature_dag(resolve_knobs(level)) == feature_dag()
    assert feature_dag(None) == feature_dag()


def test_feature_dag_depends_only_on_the_two_counts():
    base = feature_dag()
    for changes in (
        {"covariate_drift": 1.0},
        {"concept_drift": 0.5, "inflation": 0.1},
        {"dependence_strength": 0.3, "n_noise_features": 3},
        {"spatial_range": 0.4},
    ):
        assert feature_dag(hc_knobs(**changes)) == base
    wide = feature_dag(hc_knobs(n_vehicle_models=N_MODELS, n_postcodes=N_CODES))
    weighted = feature_dag(
        hc_knobs(
            n_vehicle_models=N_MODELS,
            n_postcodes=N_CODES,
            vehicle_model_weight=0.15,
            postcode_weight=0.15,
        )
    )
    assert weighted == wide


def test_feature_dag_refuses_other_arguments():
    for bad in ({"n_postcodes": 2000}, 2, resolve_knobs(0).to_dict()):
        with pytest.raises(TypeError, match="knobs must be a Knobs or None"):
            feature_dag(bad)


@pytest.mark.parametrize(
    ("n_models", "n_codes", "extra"),
    [
        (0, 0, []),
        (N_MODELS, 0, ["vehicle_model"]),
        (0, N_CODES, ["postcode"]),
        (2000, 5000, ["vehicle_model", "postcode"]),
    ],
)
def test_feature_dag_columns_and_order(n_models, n_codes, extra):
    dag = feature_dag(hc_knobs(n_vehicle_models=n_models, n_postcodes=n_codes))
    assert json.loads(json.dumps(dag)) == dag
    assert dag["columns"] == [*FEATURES, *extra]
    assert list(dag["features"]) == [*FEATURES, *extra, "start_date"]
    X = draw(50, n_vehicle_models=n_models, n_postcodes=n_codes)  # noqa: N806
    assert dag["columns"] == list(X.columns)
    seen = []
    for name, node in dag["features"].items():
        assert list(node) == (
            ["dtype", "categories", "parents", "definition", "parameters", "coupling", "stream"]
            if "categories" in node
            else ["dtype", "range", "parents", "definition", "parameters", "coupling", "stream"]
        ) + (["drift"] if "drift" in node else []), name
        assert all(parent in seen for parent in node["parents"]), name  # topological order
        seen.append(name)


def test_feature_dag_vehicle_model_entry():
    entry = feature_dag(hc_knobs(n_vehicle_models=N_MODELS))["features"]["vehicle_model"]
    catalogue = vehicle_model_catalogue(N_MODELS)
    assert entry == {
        "dtype": "categorical",
        "categories": list(catalogue.labels),
        "parents": ["vehicle_brand"],
        "definition": (
            "within the policy's brand b: Pr(rank k | b) = (1/k) / H(m_b), k = 1..m_b; "
            "label '<brand>-<kkk>'"
        ),
        "parameters": {
            "n_vehicle_models": 400,
            "models_per_brand": [69, 57, 51, 46, 40, 34, 29, 23, 17, 17, 11, 6],
            "zipf_exponent": 1.0,
            "allocation": "Webster (Sainte-Lague), at least 2 per brand, by the brand shares pi_b",
        },
        "coupling": None,
        "stream": "vehicle_model",
    }
    assert MIN_MODELS_PER_BRAND == 2
    assert MODEL_ZIPF_EXPONENT == 1.0


def test_feature_dag_postcode_entry():
    entry = feature_dag(hc_knobs(n_postcodes=N_CODES))["features"]["postcode"]
    assert entry == geography.postcode_dag_entry(N_CODES)
    assert entry["parents"] == ["region", "density"]
    assert entry["stream"] == "postcode"
    assert entry["parameters"] == {
        "n_postcodes": 2000,
        "rho": 0.95,
        "size_tilt": 0.5,
        "quotas": list(geography.region_quotas(N_CODES)),
    }
    assert entry["coupling"] == {
        "parent": "density",
        "indicator_stream": "couple_postcode",
        "ghost_stream": "ghost_density",
        "ghost": "Z' ~ N(0, 1), the latent density position of an independent policy",
    }
    assert entry["categories"] == list(geography.geometry(N_CODES).labels)


def test_feature_dag_start_date_entry():
    assert feature_dag()["features"]["start_date"] == {
        "dtype": "datetime64[D]",
        "range": ["2021-01-01", "2025-12-31"],
        "parents": [],
        "definition": "ORIGIN + min(K - 1, floor(K * u)) days, u ~ U(0, 1)",
        "parameters": {"origin": "2021-01-01", "start_days": 1826},
        "coupling": None,
        "stream": "timeline/start",
    }
    assert "start_date" not in feature_dag()["columns"]


def test_feature_dag_drift_entries():
    features = feature_dag()["features"]
    drifted = {name for name, node in features.items() if "drift" in node}
    assert drifted == {"driver_age", "vehicle_age", "density", "fuel"}
    rates = {
        "driver_age": {"rate": 0.03},
        "vehicle_age": {"rate": 0.04},
        "density": {"rate": 0.04},
        "fuel": {"diesel_rate": 0.30, "hybrid_rate": 0.50, "hybrid_age_scale": 5.0},
    }
    for name in drifted:
        drift = features[name]["drift"]
        assert list(drift) == ["rule", "rates", "ghosts"]
        assert drift["rule"] == timeline.COVARIATE_DRIFT_RULES[name]
        assert drift["rates"] == rates[name]
        assert drift["ghosts"].startswith(
            "Ghost parents get the same transport with the policy's own tau"
        )
    assert "ghost_licence_years" in features["driver_age"]["drift"]["ghosts"]
    assert "nor Z is transported" in features["density"]["drift"]["ghosts"]
    # Spec §12.11 lists the changes of feature_dag: the drift rules live in the drift entries
    # only, with no top-level text of their own.
    assert "covariate_drift" not in feature_dag()
    # The rest of the v0.2 entries are unchanged: their keys are those of v0.2 plus drift.
    for name in FEATURES:
        assert {"dtype", "parents", "definition", "parameters", "coupling", "stream"} <= set(
            features[name]
        )
