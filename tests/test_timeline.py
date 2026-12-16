"""Tests of insbench.timeline: calendar, covariate drift, the period truth, claim times,
inflation, the out-of-time split and dates (spec §12.8, §12.9)."""

import math
from decimal import Decimal, localcontext
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, optimize, special, stats

import insbench.timeline as timeline
from insbench import portfolio
from insbench.rng import STREAMS, sample_stream
from insbench.task import _test_count
from insbench.timeline import (
    HORIZON,
    LEVEL_TREND,
    N_START_DAYS,
    ORIGIN,
    YEAR_DAYS,
    as_day_dates,
    claim_day_offsets,
    claim_fractions,
    claim_times,
    dates_from_days,
    days_at_risk,
    days_from_dates,
    drift_density,
    drift_driver_age,
    drift_fuel,
    drift_fuel_cdf,
    drift_vehicle_age,
    frame_dates,
    frozen_time_truth,
    inflate_amounts,
    inflation_factor,
    log_rate_coefficients,
    n_test_policies,
    out_of_time_split,
    period_log_rate,
    period_rate,
    period_severity,
    phi,
    price_index,
    sample_claim_timing,
    sample_start_days,
    start_days_from_uniforms,
    years,
)

EPS = float(np.finfo(np.float64).eps)
TINY = float(np.finfo(np.float64).tiny)


def probe(seed: int, name: str) -> np.random.Generator:
    """A test-only generator (an unused sub-stream of ``split``)."""
    return sample_stream(seed, "split", "timeline_probe", name)


# --- streams ------------------------------------------------------------------------


def reference_stream(seed: int, root: str, *sub: str) -> np.random.Generator:
    """The sample stream that `timeline` must use (spec §12.2)."""
    assert root in STREAMS
    return sample_stream(seed, root, *sub)


@pytest.fixture
def stream_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    calls: list[tuple[str, ...]] = []

    def spy(seed: int, root: str, *sub: str) -> np.random.Generator:
        calls.append((root, *sub))
        return reference_stream(seed, root, *sub)

    monkeypatch.setattr(timeline, "sample_stream", spy)
    return calls


# --- calendar ------------------------------------------------------------------------


def test_calendar_constants() -> None:
    assert np.datetime64("2021-01-01", "D") == ORIGIN
    assert ORIGIN.dtype == np.dtype("datetime64[D]")
    assert N_START_DAYS == 1826
    assert YEAR_DAYS == 365
    assert HORIZON == 6.0  # (1826 - 1 + 365) / 365, exact
    assert LEVEL_TREND == -0.06
    assert ORIGIN + np.timedelta64(N_START_DAYS - 1, "D") == np.datetime64("2025-12-31")
    # The last day of cover is at the latest 2026-12-30.
    last = ORIGIN + np.timedelta64(N_START_DAYS - 1 + YEAR_DAYS - 1, "D")
    assert last == np.datetime64("2026-12-30")
    assert (N_START_DAYS - 1) / YEAR_DAYS + 1.0 == HORIZON


def test_mirrored_constants_agree_with_the_portfolio() -> None:
    assert timeline._AGE_MIN == portfolio._AGE_MIN
    assert timeline._AGE_MAX == portfolio._AGE_MAX
    assert timeline._VEHICLE_AGE_MAX == portfolio._VEHICLE_AGE_MAX
    assert timeline._FUEL_DIESEL == portfolio._FUEL_DIESEL
    assert timeline._FUEL_HYBRID == portfolio._FUEL_HYBRID
    assert portfolio.FEATURE_RANGE["density"] == (timeline._DENSITY_MIN, timeline._DENSITY_MAX)
    assert portfolio.FEATURE_RANGE["density"] == (portfolio._DENSITY_MIN, portfolio._DENSITY_MAX)
    assert set(timeline.COVARIATE_DRIFT_RULES) == {"driver_age", "vehicle_age", "density", "fuel"}


def test_years_is_one_division() -> None:
    k = np.arange(0, N_START_DAYS)
    np.testing.assert_array_equal(years(k), k / 365.0)
    assert years([365])[0] == 1.0
    with pytest.raises(TypeError, match="integers"):
        years([0.5])


def test_start_days_from_uniforms() -> None:
    u = np.array([0.0, 2.0**-53, 1 / 1826, 0.5, 1.0 - 2.0**-53])
    k = start_days_from_uniforms(u)
    assert k.dtype == np.int64
    assert k.tolist() == [0, 0, 1, 913, 1825]
    # The minimum never binds: floor(1826 (1 - 2**-53)) = 1825 already.
    assert math.floor(1826 * (1.0 - 2.0**-53)) == 1825
    grid = probe(0, "grid").random(100_000)
    np.testing.assert_array_equal(
        start_days_from_uniforms(grid), np.floor(1826 * grid).astype(np.int64)
    )
    for bad in ([1.0], [-0.1], [np.nan]):
        with pytest.raises(ValueError, match=r"\[0, 1\)|finite"):
            start_days_from_uniforms(bad)
    with pytest.raises(TypeError):
        start_days_from_uniforms(["a"])


def test_sample_start_days_uses_one_draw_of_timeline_start(
    stream_calls: list[tuple[str, ...]],
) -> None:
    k = sample_start_days(5, 20_000)
    assert stream_calls == [("timeline", "start")]
    expected = start_days_from_uniforms(reference_stream(5, "timeline", "start").random(20_000))
    np.testing.assert_array_equal(k, expected)
    assert k.dtype == np.int64
    assert int(k.min()) >= 0
    assert int(k.max()) <= 1825
    # Deterministic, seed-dependent and prefix-stable.
    np.testing.assert_array_equal(sample_start_days(5, 20_000), k)
    for m in (0, 1, 17, 5_000):
        np.testing.assert_array_equal(sample_start_days(5, m), k[:m])
    assert not np.array_equal(sample_start_days(6, 20_000), k)
    # Each start year (365 or 366 start days of 1826) holds its share within 4
    # binomial standard errors.
    year = (ORIGIN + k.astype("timedelta64[D]")).astype("datetime64[Y]").astype(np.int64) + 1970
    for y, days in zip(range(2021, 2026), (365, 365, 365, 366, 365), strict=True):
        p = days / 1826
        se = math.sqrt(p * (1 - p) / k.size)
        assert abs(float(np.mean(year == y)) - p) < 4 * se
    with pytest.raises(ValueError, match=">= 0"):
        sample_start_days(5, -1)
    with pytest.raises(TypeError, match="int"):
        sample_start_days(5, 2.0)  # type: ignore[arg-type]


# --- covariate drift: reduction to v0.2 ------------------------------------------------


N_FEATURES = 20_000


def feature_stream(name: str) -> np.random.Generator:
    return sample_stream(11, "features", name)


@pytest.fixture(scope="module")
def v02_features() -> pd.DataFrame:
    return portfolio.sample_features(feature_stream, N_FEATURES, dependence_strength=1.0)


@pytest.fixture(scope="module")
def random_start() -> np.ndarray:
    return years(start_days_from_uniforms(probe(1, "start").random(N_FEATURES)))


def test_driver_age_transport_reduces_to_v02(v02_features: pd.DataFrame, random_start) -> None:
    beta = feature_stream("driver_age").beta(2.0, 3.2, N_FEATURES)
    expected = np.asarray(v02_features["driver_age"])
    for start, xi in ((0.0, 1.0), (np.zeros(N_FEATURES), 0.7), (random_start, 0.0)):
        got = drift_driver_age(beta, start, xi)
        assert got.dtype == np.int64
        np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(got, portfolio._age(beta))


def test_vehicle_age_transport_reduces_to_v02(v02_features: pd.DataFrame, random_start) -> None:
    gamma = feature_stream("vehicle_age").gamma(1.6, 4.5, N_FEATURES)
    expected = np.asarray(v02_features["vehicle_age"])
    for start, xi in ((0.0, 1.0), (random_start, 0.0)):
        got = drift_vehicle_age(gamma, start, xi)
        assert got.dtype == np.int64
        np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(got, portfolio._vehicle_age(gamma))


def test_fuel_transport_reduces_to_v02(v02_features: pd.DataFrame, random_start) -> None:
    uniform = feature_stream("fuel").random(N_FEATURES)
    vehicle_age = np.asarray(v02_features["vehicle_age"])
    expected = np.asarray(v02_features["fuel"].cat.codes, dtype=np.int64)
    table = portfolio._fuel_cdf()
    for start, xi in ((0.0, 1.0), (random_start, 0.0)):
        np.testing.assert_array_equal(drift_fuel_cdf(vehicle_age, start, xi), table[vehicle_age])
        np.testing.assert_array_equal(drift_fuel(uniform, vehicle_age, start, xi), expected)
    np.testing.assert_array_equal(drift_fuel_cdf(np.arange(31), 0.0, 1.0), table)


def test_density_transport_reduces_to_v02(v02_features: pd.DataFrame, random_start) -> None:
    region = portfolio._region(feature_stream("region").random(N_FEATURES))
    normal = feature_stream("density").standard_normal(N_FEATURES)
    log_density = portfolio._region_log_density()[region] + 1.1 * normal
    expected = np.asarray(v02_features["density"])
    for start, xi in ((0.0, 1.0), (random_start, 0.0)):
        got = drift_density(log_density, start, xi)
        assert got.dtype == np.float64
        np.testing.assert_array_equal(got, expected)


def test_transports_move_the_portfolio_monotonically() -> None:
    beta = probe(2, "beta").beta(2.0, 3.2, 10_000)
    gamma = probe(2, "gamma").gamma(1.6, 4.5, 10_000)
    log_density = probe(2, "density").normal(5.5, 1.1, 10_000)
    previous = None
    for tau in np.linspace(0.0, 5.0, 11):
        current = (
            drift_driver_age(beta, tau, 1.0),
            drift_vehicle_age(gamma, tau, 1.0),
            drift_density(log_density, tau, 1.0),
        )
        assert int(current[0].min()) >= 18
        assert int(current[0].max()) <= 90
        assert int(current[1].min()) >= 0
        assert int(current[1].max()) <= 30
        assert float(current[2].min()) >= 1.0
        assert float(current[2].max()) <= 30000.0
        if previous is not None:
            for now, before in zip(current, previous, strict=True):
                assert (now >= before).all()
        previous = current
    # A larger xi moves further at the same time.
    assert (drift_driver_age(beta, 5.0, 1.0) >= drift_driver_age(beta, 5.0, 0.5)).all()


@pytest.mark.parametrize(
    ("function", "args"),
    [
        (drift_driver_age, ([0.5], [1.0])),
        (drift_vehicle_age, ([3.0], [1.0])),
        (drift_density, ([5.0], [1.0])),
        (drift_fuel_cdf, ([3], [1.0])),
    ],
)
def test_transports_validate_their_arguments(function: Any, args: tuple[Any, Any]) -> None:
    draws, start = args
    for xi in (-0.1, 1.5, math.nan):
        with pytest.raises(ValueError, match="covariate_drift"):
            function(draws, start, xi)
    with pytest.raises(TypeError, match="covariate_drift"):
        function(draws, start, True)
    with pytest.raises(ValueError, match="start"):
        function(draws, [-1.0], 1.0)
    with pytest.raises(ValueError, match="length"):
        function(draws, [1.0, 2.0], 1.0)
    with pytest.raises(ValueError, match="finite"):
        function(draws, [math.inf], 1.0)


def test_transport_draws_are_validated() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        drift_driver_age([1.5], 0.0, 1.0)
    with pytest.raises(ValueError, match=">= 0"):
        drift_vehicle_age([-1.0], 0.0, 1.0)
    with pytest.raises(ValueError, match=r"0 \.\. 30"):
        drift_fuel_cdf([31], 0.0, 1.0)
    with pytest.raises(TypeError, match="integers"):
        drift_fuel_cdf([3.0], 0.0, 1.0)
    with pytest.raises(ValueError, match="length"):
        drift_fuel([0.5, 0.5], [3], 0.0, 1.0)
    with pytest.raises(ValueError, match="one-dimensional"):
        drift_density([[5.0]], 0.0, 1.0)


# --- covariate drift: exact population values (spec §12.8) -----------------------------


def population(tau: float, xi: float = 1.0) -> dict[str, Any]:
    """Exact population values of the drifted features at time tau (spec §12.8)."""
    gamma_exponent = math.exp(-0.03 * xi * tau)
    j = np.arange(1, 73)
    # Pr(A >= 18 + j) = 1 - I_{(j/73)^(1/gamma)}(2, 3.2); A - 18 <= 72.
    age_survival = 1.0 - special.betainc(2.0, 3.2, (j / 73.0) ** (1.0 / gamma_exponent))
    v = np.arange(1, 31)
    # Pr(V >= v) = Q(1.6, v exp(-0.04 xi tau) / 4.5); V <= 30.
    vehicle_survival = special.gammaincc(1.6, v * math.exp(-0.04 * xi * tau) / 4.5)
    survival = np.concatenate([[1.0], vehicle_survival, [0.0]])
    p_vehicle = survival[:-1] - survival[1:]  # Pr(V = 0..30)
    # Fuel logits written out independently of the module.
    age = np.arange(31.0)
    diesel = 0.1 + 0.04 * (age - 7) - 0.30 * xi * tau
    hybrid = -2.0 - 0.30 * (age - 3) + 0.50 * xi * tau * np.exp(-age / 5)
    weight = np.stack([np.ones(31), np.exp(diesel), np.exp(hybrid)], axis=1)
    p_fuel = weight / weight.sum(axis=1, keepdims=True)
    # Median of the region mixture of log-normals, shifted by 0.04 xi tau (no clip binds).
    p_region = portfolio._region_probability()
    m = portfolio._region_log_density()

    def below(x: float) -> float:
        return float(np.sum(p_region * stats.norm.cdf((x - m) / 1.1))) - 0.5

    log_median = optimize.brentq(below, 0.0, 10.0, xtol=1e-14) + 0.04 * xi * tau
    return {
        "mean_age": 18.0 + float(age_survival.sum()),
        "mean_vehicle_age": float(vehicle_survival.sum()),
        "p_vehicle": p_vehicle,
        "p_fuel": p_fuel,
        "fuel_share": p_vehicle @ p_fuel,
        "hybrid_new": float(p_vehicle[:3] @ p_fuel[:3, 2] / p_vehicle[:3].sum()),
        "median_density": math.exp(log_median),
    }


# The table of spec §12.8 at xi = 1: mean driver age, mean vehicle age, petrol /
# diesel / hybrid (%), hybrid share among vehicle age <= 2 (%), density median.
SPEC_TABLE = {
    0.0: (45.58, 6.680, (45.45, 49.88, 4.67), 11.3, 261.7),
    2.5: (47.31, 7.416, (57.69, 31.62, 10.69), 31.4, 289.2),
    5.0: (49.04, 8.215, (64.41, 17.88, 17.71), 57.9, 319.6),
}


@pytest.mark.parametrize("tau", sorted(SPEC_TABLE))
def test_exact_population_values_match_the_spec_table(tau: float) -> None:
    age, vehicle, fuel, hybrid_new, median = SPEC_TABLE[tau]
    pop = population(tau)
    # Each value agrees with the table to the digits printed (half a unit of the last one).
    assert abs(pop["mean_age"] - age) <= 0.005
    assert abs(pop["mean_vehicle_age"] - vehicle) <= 0.0005
    np.testing.assert_allclose(100 * pop["fuel_share"], fuel, rtol=0, atol=0.005)
    assert abs(100 * pop["hybrid_new"] - hybrid_new) <= 0.05
    # The spec prints 319.6 for 261.7 exp(0.2) = 319.654 (cut, not rounded): 0.06.
    assert abs(pop["median_density"] - median) <= 0.06
    # The module's fuel rows are the logits of the spec. Differences of cumulative
    # probabilities (at most 1) carry an absolute rounding error of a few eps.
    np.testing.assert_allclose(
        np.diff(drift_fuel_cdf(np.arange(31), tau, 1.0), axis=1, prepend=0.0),
        pop["p_fuel"],
        rtol=0,
        atol=4 * EPS,
    )
    # The density median is 261.7 exp(0.04 xi tau): the shift is exact in the log.
    assert pop["median_density"] / population(0.0)["median_density"] == pytest.approx(
        math.exp(0.04 * tau), rel=1e-12
    )


N_POPULATION = 400_000


@pytest.mark.parametrize("tau", sorted(SPEC_TABLE))
def test_transports_have_the_exact_population_values(tau: float) -> None:
    """Large samples through the transports against the exact values (4 standard errors).

    Each statistic is a mean of i.i.d. terms, so its standard error is the sample
    sd over sqrt(n); 4 standard errors fail a correct implementation with
    probability about 6e-5 per check.
    """
    n = N_POPULATION
    pop = population(tau)
    start = np.full(n, tau)
    age = drift_driver_age(probe(3, "beta").beta(2.0, 3.2, n), start, 1.0)
    vehicle_age = drift_vehicle_age(probe(3, "gamma").gamma(1.6, 4.5, n), start, 1.0)
    fuel = drift_fuel(probe(3, "fuel").random(n), vehicle_age, start, 1.0)
    region = portfolio._region(probe(3, "region").random(n))
    log_density = portfolio._region_log_density()[region] + 1.1 * probe(3, "z").standard_normal(n)
    density = drift_density(log_density, start, 1.0)

    def close(sample: np.ndarray, expected: float) -> None:
        se = float(sample.std()) / math.sqrt(sample.size)
        assert abs(float(sample.mean()) - expected) < 4 * se

    close(age.astype(float), pop["mean_age"])
    close(vehicle_age.astype(float), pop["mean_vehicle_age"])
    np.testing.assert_allclose(
        np.bincount(vehicle_age, minlength=31) / n,
        pop["p_vehicle"],
        atol=4 * math.sqrt(0.25 / n),
    )
    for code in range(3):
        close((fuel == code).astype(float), float(pop["fuel_share"][code]))
    new = vehicle_age <= 2
    close((fuel[new] == 2).astype(float), pop["hybrid_new"])
    close((density <= pop["median_density"]).astype(float), 0.5)


# --- phi -----------------------------------------------------------------------------


def phi_reference(z: float) -> Decimal:
    """expm1(z) / z to 50 significant digits (z is an exact binary number)."""
    with localcontext() as context:
        context.prec = 60
        x = Decimal(z)
        if x == 0:
            return Decimal(1)
        if abs(x) < 1:
            # The series sum_k z^k / (k + 1)!, without cancellation.
            total, term, k = Decimal(0), Decimal(1), 0
            while abs(term) > Decimal("1e-70"):
                total += term
                k += 1
                term = term * x / (k + 1)
            return +total
        return (x.exp() - 1) / x


PHI_ARGUMENTS = [
    0.0,
    5e-324,
    -5e-324,
    1e-310,
    -(2.0**-1023),
    2.0**-1022,
    -(2.0**-1022),
    1e-300,
    -1e-200,
    1e-20,
    -1e-12,
    1e-8,
    -3e-5,
    1e-3,
    -0.25,
    0.5,
    -1.0,
    1.0,
    math.log(2.0),
    -3.0,
    7.5,
    -20.0,
    40.0,
    -80.0,
    80.0,
    150.0,
    -200.0,
    400.0,
    -700.0,
    700.0,
    709.0,
    -1e4,
    -1e300,
]


def test_phi_is_accurate_to_a_few_ulps() -> None:
    z = np.array(PHI_ARGUMENTS)
    got = phi(z)
    assert got.dtype == np.float64
    assert got.shape == z.shape
    for value, result in zip(PHI_ARGUMENTS, got, strict=True):
        reference = phi_reference(value)
        relative = abs((Decimal(float(result)) - reference) / reference)
        # expm1 is within 1 ulp and the division adds half an ulp: 4 ulps leaves margin
        # for the libm; the reference is exact to 50 digits.
        assert relative <= 4 * EPS, (value, float(relative))


def test_phi_special_values() -> None:
    assert phi(0.0) == 1.0
    assert phi(np.array(0.0)).shape == ()
    tiny = np.array([5e-324, -5e-324, 1e-310, 2.0**-1022, 1e-300])
    np.testing.assert_array_equal(phi(tiny), np.ones(tiny.size))
    with np.errstate(over="raise"):
        assert phi([1000.0])[0] == math.inf  # documented: beyond the truth's range
    assert phi([-1e300])[0] == pytest.approx(1e-300, rel=1e-15)
    with pytest.raises(ValueError, match="finite"):
        phi([math.nan])
    with pytest.raises(TypeError, match="real"):
        phi(["a"])
    assert phi([[0.0, 1.0]]).shape == (1, 2)


# --- the period truth -------------------------------------------------------------------


def period_mean_reference(a: float, b: float, tau: float, e: float) -> Decimal:
    """(1/e) * integral of exp(a + b t) over [tau, tau + e), exactly to 50 digits."""
    with localcontext() as context:
        context.prec = 60
        a_, b_, tau_, e_ = (Decimal(x) for x in (a, b, tau, e))
        start = (a_ + b_ * tau_).exp()
        z = b_ * e_
        factor = phi_reference(float(z)) if z == Decimal(float(z)) else None
        if factor is None:
            if abs(z) < 1:
                total, term, k = Decimal(0), Decimal(1), 0
                while abs(term) > Decimal("1e-70"):
                    total += term
                    k += 1
                    term = term * z / (k + 1)
                factor = total
            else:
                factor = (z.exp() - 1) / z
        return +(start * factor)


PERIODS = [
    # (a, b, tau, e): b of the spec's probe {0, +-1e-12, 0.3, -2, +-80} and more.
    (math.log(0.1), 0.0, 2.0, 1.0),
    (math.log(0.1), 1e-12, 3.0, 0.5),
    (math.log(0.1), -1e-12, 0.0, 1.0),
    (-2.3, 0.3, 1.7, 0.75),
    (-2.3, -2.0, 4.0, 1.0),
    (-1.0, 80.0, 0.5, 1.0),
    (300.0, -80.0, 5.0, 1.0),
    (-2.0, -0.04, 5.0, 1.0),
    (0.4, 0.05, 2.4986301369863013, 0.0027397260273972603),
    (-5.0, 1.5, 1825 / 365, 1.0),
]


@pytest.mark.parametrize(("a", "b", "tau", "e"), PERIODS)
def test_period_rate_is_the_time_average_of_the_rate(a: float, b: float, tau: float, e: float):
    got = float(period_rate([a], [b], [tau], [e])[0])
    reference = period_mean_reference(a, b, tau, e)
    relative = float(abs((Decimal(got) - reference) / reference))
    # Rounding: b * tau, the two additions and log phi each err by half an ulp of
    # their result, and exp turns an absolute error d of L into a relative one;
    # so |error| <= 2 eps (|a| + |b tau| + |log phi| + 2) bounds the whole chain.
    bound = 2 * EPS * (abs(a) + abs(b * tau) + abs(math.log(float(phi(b * e)))) + 2)
    assert relative <= bound, (relative, bound)
    # Adaptive quadrature of the instantaneous rate (relative 1e-12, spec §12.8).
    value, _ = integrate.quad(
        lambda t: math.exp(a + b * t), tau, tau + e, epsabs=0.0, epsrel=1e-13, limit=200
    )
    assert got == pytest.approx(value / e, rel=1e-12)
    # Close to 1e-13 wherever the exponent stays moderate.
    if abs(a) + abs(b * tau) < 10:
        assert relative <= 1e-13


def test_period_rate_is_exp_a_without_slope() -> None:
    a = probe(4, "a").normal(-2.0, 1.5, 1000)
    start = years(start_days_from_uniforms(probe(4, "k").random(1000)))
    exposure = np.resize(np.array([1.0, 0.5, 1 / 365]), 1000)
    np.testing.assert_array_equal(
        period_rate(a, np.zeros(1000), start, exposure), np.maximum(np.exp(a), TINY)
    )
    np.testing.assert_array_equal(period_log_rate(a, np.zeros(1000), start, exposure), a)


def test_period_rate_floor_and_overflow() -> None:
    assert period_rate([-800.0], [0.0], [0.0], [1.0])[0] == TINY
    with pytest.raises(ValueError, match="overflows"):
        period_rate([700.0], [20.0], [5.0], [1.0])
    with pytest.raises(ValueError, match="overflows"):
        period_rate([0.0], [800.0], [0.0], [1.0])


def test_period_validation() -> None:
    for start, exposure, message in (
        ([-0.1], [1.0], "start"),
        ([0.0], [0.0], "exposure"),
        ([0.0], [1.5], "exposure"),
        ([5.5], [1.0], "horizon"),
        ([0.0, 1.0], [1.0], "length"),
        ([math.nan], [1.0], "finite"),
    ):
        with pytest.raises(ValueError, match=message):
            period_rate([0.0], [0.0], start, exposure)
    # The largest period of task data ends exactly at the horizon.
    assert period_rate([0.0], [0.0], [1825 / 365], [1.0])[0] == 1.0
    with pytest.raises(ValueError, match="length"):
        period_rate([0.0, 1.0], [0.0], 0.0, [1.0, 1.0])


def test_log_rate_coefficients() -> None:
    c0 = probe(5, "c0").normal(0.0, 0.5, 1000)
    c1 = probe(5, "c1").normal(0.0, 0.5, 1000)
    beta0, beta1 = -2.1, -1.9
    for zeta in (0.0, 0.3, 1.0):
        a, b = log_rate_coefficients(beta0, beta1, c0, c1, zeta)
        np.testing.assert_array_equal(a, beta0 + c0)
        np.testing.assert_array_equal(
            b, LEVEL_TREND * zeta + ((beta1 - beta0) + (c1 - c0)) / HORIZON
        )
        # At tau = T the log-rate is beta1 + c1 + kappa zeta T.
        np.testing.assert_allclose(
            a + b * HORIZON, beta1 + c1 + LEVEL_TREND * zeta * HORIZON, rtol=0, atol=1e-14
        )
    with pytest.raises(ValueError, match="kappa"):
        log_rate_coefficients(beta0, beta1, c0, c1, 1.0, kappa=1.5)
    with pytest.raises(ValueError, match="concept_drift"):
        log_rate_coefficients(beta0, beta1, c0, c1, 2.0)
    with pytest.raises(ValueError, match="length"):
        log_rate_coefficients(beta0, beta1, c0, c1[:5], 1.0)


def test_frozen_time_truth() -> None:
    a = np.array([-2.0, -1.5, -3.0])
    b = np.array([0.1, -0.2, 0.0])
    exposure = np.array([1.0, 0.5, 0.25])
    mu = np.array([1000.0, 2500.0, 700.0])
    for r in (0.0, 0.1):
        lam, sev, pp = frozen_time_truth(a, b, exposure, 2.5, mu, r)
        np.testing.assert_array_equal(lam, period_rate(a, b, np.full(3, 2.5), exposure))
        np.testing.assert_array_equal(
            sev, period_severity(mu, np.full(3, 2.5), exposure, r, slope=b)
        )
        np.testing.assert_array_equal(pp, lam * sev)
    with pytest.raises(TypeError, match="mean_start"):
        frozen_time_truth(a, b, exposure, np.full(3, 2.5), mu, 0.1)  # type: ignore[arg-type]


# --- claim times ---------------------------------------------------------------------


SLOPES = [0.7, -1.3, 1e-10, -1e-10, 12.0, -40.0, 1e-300, 1e-305]


def test_claim_fractions_invert_the_cdf() -> None:
    v = np.concatenate([np.linspace(0.0, 1.0, 1001)[:-1], [1.0 - 2.0**-53]])
    for z in SLOPES:
        q = claim_fractions(v, np.full(v.size, z))
        assert (q >= 0.0).all()
        assert (q <= 1.0 + 4 * EPS).all()
        assert (np.diff(q) >= 0).all()
        # CDF of the density z exp(z q) / expm1(z) on [0, 1): expm1(z q) / expm1(z).
        cdf = np.expm1(z * q) / math.expm1(z)
        tolerance = 1e-13 * max(1.0, abs(z))  # the log1p/expm1 chain scales with |z|
        np.testing.assert_allclose(cdf, v, rtol=0, atol=tolerance)


def test_claim_fractions_zero_and_subnormal_slopes_give_the_uniform() -> None:
    v = probe(6, "v").random(1000)
    for z in (0.0, -0.0, 5e-324, -5e-324, 2.0**-1023, -1e-310, 2.0**-1022 * (1 - EPS)):
        np.testing.assert_array_equal(claim_fractions(v, np.full(1000, z)), v)
    # From the smallest normal on, the formula applies; its error is <= 2**-53 in q.
    q = claim_fractions(v, np.full(1000, 2.0**-1022))
    np.testing.assert_allclose(q, v, rtol=0, atol=2.0**-52)
    q = claim_fractions(v, np.full(1000, 1e-300))
    np.testing.assert_allclose(q, v, rtol=4 * EPS, atol=0)


def test_claim_fraction_mean_matches_the_closed_form() -> None:
    """E[q] = 1 / (1 - exp(-z)) - 1 / z within 4 standard errors (probe of spec §12.8)."""
    n = 400_000
    v = probe(7, "v").random(n)
    for z in (0.7, -1.3, 1e-10, 5.0, -25.0):
        q = claim_fractions(v, np.full(n, z))
        expected = 1.0 / -math.expm1(-z) - 1.0 / z if abs(z) > 1e-6 else 0.5 + z / 12
        se = float(q.std()) / math.sqrt(n)
        assert abs(float(q.mean()) - expected) < 4 * se


def test_claim_fractions_follow_the_truncated_exponential() -> None:
    n = 200_000
    v = probe(8, "v").random(n)
    for z in (0.7, -1.3, 3.0):
        q = claim_fractions(v, np.full(n, z))
        result = stats.kstest(q, lambda x, z=z: np.expm1(z * np.clip(x, 0, 1)) / math.expm1(z))
        # Kolmogorov: Pr(sqrt(n) D > 2.4) ~ 2 exp(-2 * 2.4^2) = 2e-5 under the null.
        assert result.statistic * math.sqrt(n) < 2.4


def test_claim_fraction_validation() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        claim_fractions([1.0], [0.0])
    with pytest.raises(ValueError, match="700"):
        claim_fractions([0.5], [800.0])
    with pytest.raises(ValueError, match="length"):
        claim_fractions([0.5, 0.5], [0.0])
    with pytest.raises(ValueError, match="finite"):
        claim_fractions([0.5], [math.nan])


def test_claim_day_offsets_stay_in_the_period() -> None:
    days = np.arange(1, 366)
    for q in (0.0, 0.5, 1.0 - 2.0**-53, 1.0, 1.0 + 4 * EPS):
        offset = claim_day_offsets(np.full(days.size, q), days)
        assert offset.dtype == np.int64
        assert (offset >= 0).all()
        assert (offset <= days - 1).all()
    # Large slopes push q to the period's end; the offset is capped at D - 1.
    v = np.concatenate([probe(9, "v").random(10_000), [1.0 - 2.0**-53]])
    d = np.resize(days, v.size)
    for z in (300.0, -300.0, 12.0):
        offset = claim_day_offsets(claim_fractions(v, np.full(v.size, z)), d)
        assert (offset >= 0).all()
        assert (offset <= d - 1).all()
    # Without drift q = v and the offset is the IEEE product and floor.
    np.testing.assert_array_equal(
        claim_day_offsets(v, d), np.minimum(d - 1, np.floor(d * v).astype(np.int64))
    )
    with pytest.raises(ValueError, match=">= 1"):
        claim_day_offsets([0.5], [0])
    with pytest.raises(ValueError, match=">= 0"):
        claim_day_offsets([-0.5], [3])


def test_claim_time_lies_in_the_day_of_its_offset() -> None:
    n = 50_000
    k = start_days_from_uniforms(probe(10, "k").random(n))
    d = 1 + np.floor(365 * probe(10, "d").random(n)).astype(np.int64)
    q = claim_fractions(probe(10, "v").random(n), np.resize([0.0, 0.7, -2.0, 1e-9], n))
    t = claim_times(k, d, q)
    offset = claim_day_offsets(q, d)
    np.testing.assert_array_equal(t, (k + d * q) / 365.0)
    assert (t >= k / 365.0).all()
    assert (t <= (k + d) / 365.0 * (1 + 4 * EPS)).all()
    # In exact arithmetic o = floor(365 t) - k; rounding may move a time that is
    # within a few ulps of midnight into the neighbouring day. Here k + d q < 2190 < 2^12,
    # so the sum, the division by 365 and the product by 365 each err by at most an ulp
    # 2^-41 (4.5e-13): a flip needs the fractional part of d q within about 2e-12 of 0
    # or 1. The density of q is below 3 for these slopes, so a policy flips with
    # probability below 1.2e-11 and the expected count over 50,000 policies is below 1e-6.
    # A bound of 5 flips (0 measured with this seed) leaves room for no real failure.
    disagree = np.floor(365.0 * t).astype(np.int64) - k != offset
    assert int(disagree.sum()) <= 5
    assert (np.abs(365.0 * t - (k + offset))[disagree] < 1e-9).all()


def test_sample_claim_timing_draws_one_uniform_per_claim(
    stream_calls: list[tuple[str, ...]],
) -> None:
    n = 2_000
    counts = probe(12, "n").poisson(0.8, n)
    policy = np.repeat(np.arange(n), counts)
    k = start_days_from_uniforms(probe(12, "k").random(n))
    d = 1 + np.floor(365 * probe(12, "d").random(n)).astype(np.int64)
    b = probe(12, "b").normal(0.0, 0.5, n)
    offset, time = sample_claim_timing(3, policy, k, d, b)
    assert stream_calls == [("claim_times",)]
    v = reference_stream(3, "claim_times").random(policy.size)
    q = claim_fractions(v, (b * (d / 365.0))[policy])
    np.testing.assert_array_equal(offset, claim_day_offsets(q, d[policy]))
    np.testing.assert_array_equal(time, claim_times(k[policy], d[policy], q))
    assert offset.dtype == np.int64
    assert ((offset >= 0) & (offset <= d[policy] - 1)).all()
    # Deterministic and prefix-stable in the policies.
    again = sample_claim_timing(3, policy, k, d, b)
    np.testing.assert_array_equal(again[0], offset)
    np.testing.assert_array_equal(again[1], time)
    for m in (1, 10, 700):
        first = policy < m
        part = sample_claim_timing(3, policy[first], k[:m], d[:m], b[:m])
        np.testing.assert_array_equal(part[0], offset[first])
        np.testing.assert_array_equal(part[1], time[first])
    # Without concept drift q = v: the slope None is the slope 0.
    flat = sample_claim_timing(3, policy, k, d)
    np.testing.assert_array_equal(flat[0], sample_claim_timing(3, policy, k, d, np.zeros(n))[0])
    np.testing.assert_array_equal(
        flat[0], np.minimum(d[policy] - 1, np.floor(d[policy] * v).astype(np.int64))
    )
    # No claims: an empty draw.
    empty = sample_claim_timing(3, np.zeros(0, dtype=np.int64), k, d, b)
    assert empty[0].shape == (0,)
    assert empty[1].shape == (0,)


def test_sample_claim_timing_validation(stream_calls: list[tuple[str, ...]]) -> None:
    k, d = np.array([0, 10]), np.array([365, 30])
    with pytest.raises(ValueError, match="claim_policy"):
        sample_claim_timing(0, [1, 0], k, d)
    with pytest.raises(ValueError, match="claim_policy"):
        sample_claim_timing(0, [0, 2], k, d)
    with pytest.raises(ValueError, match="days"):
        sample_claim_timing(0, [0], k, [0, 30])
    with pytest.raises(ValueError, match="length"):
        sample_claim_timing(0, [0], k, d, [0.1])
    assert stream_calls == []


# --- inflation -----------------------------------------------------------------------


def test_price_index() -> None:
    t = np.array([0.0, 1.0, 2.5, 6.0])
    np.testing.assert_allclose(price_index(t, 0.1), 1.1**t, rtol=4 * EPS)
    np.testing.assert_array_equal(price_index(t, 0.0), np.ones(4))
    assert price_index([0.0], 0.7)[0] == 1.0
    with pytest.raises(ValueError, match="inflation"):
        price_index(t, 1.5)


def test_inflate_amounts() -> None:
    amount = probe(13, "x").gamma(1.0, 1000.0, 1000)
    t = probe(13, "t").random(1000) * 6.0
    same = inflate_amounts(amount, t, 0.0)
    np.testing.assert_array_equal(same, amount)
    np.testing.assert_array_equal(
        inflate_amounts(amount, t, 0.2), amount * np.exp(math.log1p(0.2) * t)
    )
    with pytest.raises(ValueError, match="positive"):
        inflate_amounts([0.0], [1.0], 0.1)
    with pytest.raises(ValueError, match="length"):
        inflate_amounts([1.0], [1.0, 2.0], 0.1)
    with pytest.raises(ValueError, match="not finite"):
        inflate_amounts([1e308], [6.0], 1.0)


CASES_F = [
    # (b, tau, e, r)
    (0.0, 0.0, 1.0, 0.1),
    (0.0, 2.5, 0.5, 0.05),
    (0.3, 1.0, 1.0, 0.2),
    (-2.0, 4.0, 1.0, 0.1),
    (1e-12, 3.0, 0.25, 0.3),
    (80.0, 5.0, 1.0, 1.0),
    (-80.0, 0.5, 1.0, 0.15),
    (0.0, 1825 / 365, 1.0, 1.0),
]


@pytest.mark.parametrize(("b", "tau", "e", "r"), CASES_F)
def test_inflation_factor_is_the_mean_price_index(b: float, tau: float, e: float, r: float):
    got = float(inflation_factor([tau], [e], r, slope=[b])[0])
    iota = math.log1p(r)
    # The mean of I(t) = exp(iota t) under the claim-time density ~ exp(b t), by
    # quadrature; both integrals are scaled by exp(-b tau) to stay finite.
    numerator = integrate.quad(
        lambda t: math.exp(iota * t + b * (t - tau)), tau, tau + e, epsabs=0, epsrel=1e-13
    )[0]
    denominator = integrate.quad(
        lambda t: math.exp(b * (t - tau)), tau, tau + e, epsabs=0, epsrel=1e-13
    )[0]
    assert got == pytest.approx(numerator / denominator, rel=1e-12)
    assert 1.0 <= got <= (1.0 + r) ** 6 * (1 + 4 * EPS)
    if b == 0.0:
        assert float(inflation_factor([tau], [e], r)[0]) == got


def test_inflation_factor_is_the_mean_index_at_the_sampled_claim_times() -> None:
    """Monte Carlo of exp(iota t) over the claim-time sampler (4 standard errors)."""
    n = 400_000
    tau, e, r = 3.0, 0.75, 0.2
    for b in (0.0, 1.5, -2.0):
        q = claim_fractions(probe(14, "v").random(n), np.full(n, b * e))
        t = tau + e * q
        index = price_index(t, r)
        se = float(index.std()) / math.sqrt(n)
        assert abs(float(index.mean()) - inflation_factor([tau], [e], r, [b])[0]) < 4 * se


def test_period_severity() -> None:
    mu = np.array([1000.0, 2000.0])
    start, e = np.array([0.0, 4.0]), np.array([1.0, 0.5])
    np.testing.assert_array_equal(period_severity(mu, start, e, 0.0, slope=[0.5, -1.0]), mu)
    np.testing.assert_array_equal(
        period_severity(mu, start, e, 0.1, slope=[0.5, -1.0]),
        mu * inflation_factor(start, e, 0.1, [0.5, -1.0]),
    )
    np.testing.assert_array_equal(inflation_factor(start, e, 0.0), np.ones(2))
    with pytest.raises(ValueError, match="positive"):
        period_severity([0.0, 1.0], start, e, 0.1)
    with pytest.raises(ValueError, match="length"):
        period_severity([1.0], start, e, 0.1)


# --- the out-of-time split -------------------------------------------------------------


def test_n_test_policies_matches_the_random_split() -> None:
    for n in (2, 3, 7, 10, 100, 1001, 5000):
        for size in (0.01, 0.1, 0.2, 0.25, 0.3333, 0.5, 0.75, 0.9, 0.99):
            try:
                expected = _test_count(size, n)
            except ValueError:
                with pytest.raises(ValueError, match="empty"):
                    n_test_policies(size, n)
                continue
            assert n_test_policies(size, n) == expected
    for bad in (0.0, 1.0, math.nan, -0.1):
        with pytest.raises(ValueError, match=r"\(0, 1\)"):
            n_test_policies(bad, 10)
    with pytest.raises(TypeError, match="real"):
        n_test_policies(True, 10)


def test_out_of_time_split_orders_by_start_day_then_policy_id() -> None:
    n = 5_000
    k = start_days_from_uniforms(probe(15, "k").random(n))
    ids = np.arange(n) * 3 + 7
    for size in (0.05, 0.2, 0.5):
        train, test = out_of_time_split(k, ids, size)
        assert test.size == n_test_policies(size, n)
        assert np.array_equal(np.sort(np.concatenate([train, test])), np.arange(n))
        assert (np.diff(train) > 0).all()
        assert (np.diff(test) > 0).all()
        assert int(k[train].max()) <= int(k[test].min())
        # The reference order: start day descending, then policy_id ascending.
        reference = sorted(range(n), key=lambda i: (-int(k[i]), int(ids[i])))[: test.size]
        assert sorted(reference) == test.tolist()
    # Nested: a larger test part contains a smaller one.
    small = set(out_of_time_split(k, ids, 0.1)[1].tolist())
    assert small <= set(out_of_time_split(k, ids, 0.2)[1].tolist())


def test_out_of_time_split_ties_go_to_the_smaller_policy_id() -> None:
    k = np.array([3, 9, 9, 9, 1])
    ids = np.array([10, 42, 17, 30, 5])
    train, test = out_of_time_split(k, ids, 0.4)
    assert test.tolist() == [2, 3]  # ids 17 and 30 among the three on day 9
    assert train.tolist() == [0, 1, 4]
    # Positions are returned, whatever the order of the ids.
    reversed_train, reversed_test = out_of_time_split(k[::-1], ids[::-1], 0.4)
    assert sorted(ids[::-1][reversed_test].tolist()) == [17, 30]
    assert reversed_train.size == 3


def test_out_of_time_split_is_a_placebo_without_drift() -> None:
    """With start days independent of a covariate the split is a random split of it.

    The test-part mean of an independent covariate differs from the training mean
    by less than 4 standard errors of the difference.
    """
    n = 50_000
    k = start_days_from_uniforms(probe(16, "k").random(n))
    covariate = probe(16, "x").standard_normal(n)
    train, test = out_of_time_split(k, np.arange(n), 0.2)
    difference = covariate[test].mean() - covariate[train].mean()
    se = math.sqrt(covariate[test].var() / test.size + covariate[train].var() / train.size)
    assert abs(difference) < 4 * se
    # It depends only on the start days and ids: other columns do not enter.
    again = out_of_time_split(k.copy(), np.arange(n), 0.2)
    np.testing.assert_array_equal(again[1], test)


def test_out_of_time_split_validation() -> None:
    with pytest.raises(ValueError, match="unique"):
        out_of_time_split([1, 2, 3], [0, 0, 1], 0.5)
    with pytest.raises(ValueError, match="length"):
        out_of_time_split([1, 2, 3], [0, 1], 0.5)
    with pytest.raises(ValueError, match="empty"):
        out_of_time_split([1, 2], [0, 1], 0.1)
    with pytest.raises(TypeError, match="integers"):
        out_of_time_split([1.5, 2.0], [0, 1], 0.5)


# --- dates ---------------------------------------------------------------------------


def test_dates_from_days_and_back() -> None:
    days = np.array([0, 1, 59, 365, 1154, 1825, 1825 + 364])
    dates = dates_from_days(days)
    assert dates.dtype == np.dtype("datetime64[D]")
    assert str(dates[0]) == "2021-01-01"
    assert str(dates[5]) == "2025-12-31"
    assert str(dates[6]) == "2026-12-30"
    # Leap days are labels only: a 365-day policy starting 2024-01-01 ends 2024-12-30.
    start = days_from_dates(np.array(["2024-01-01"], "datetime64[D]"))[0]
    assert str(dates_from_days([start + 364])[0]) == "2024-12-30"
    np.testing.assert_array_equal(days_from_dates(dates), days)
    np.testing.assert_array_equal(days_from_dates(frame_dates(dates)), days)
    with pytest.raises(TypeError, match="integers"):
        dates_from_days([1.5])
    with pytest.raises(ValueError, match="cannot represent"):
        dates_from_days([2**62])


@pytest.mark.parametrize("unit", ["Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "12h", "7D"])
def test_as_day_dates_accepts_every_unit(unit: str) -> None:
    values = np.array(["2021-01-01", "2024-02-01", "1960-01-01"], dtype="datetime64[D]")
    if unit in ("Y",):
        values = np.array(["2021", "1960"], dtype="datetime64[Y]")
    elif unit == "M":
        values = np.array(["2021-01", "2024-02", "1960-01"], dtype="datetime64[M]")
    elif unit == "W":
        values = np.array([0, 2717, -520], dtype="int64").view("datetime64[W]")
    elif unit == "7D":
        values = np.array([0, 2717, -520], dtype="int64").view("datetime64[7D]")
    converted = values.astype(f"datetime64[{unit}]") if unit not in ("W", "7D") else values
    got = as_day_dates(converted)
    assert got.dtype == np.dtype("datetime64[D]")
    np.testing.assert_array_equal(got, values.astype("datetime64[D]"))


def test_as_day_dates_keeps_day_arrays_and_converts_others() -> None:
    days = np.array(["2021-01-01", "2022-06-30"], dtype="datetime64[D]")
    assert as_day_dates(days) is days  # no copy
    series = pd.Series(days.astype("datetime64[ns]"))
    np.testing.assert_array_equal(as_day_dates(series), days)
    np.testing.assert_array_equal(as_day_dates(pd.DatetimeIndex(series)), days)
    np.testing.assert_array_equal(as_day_dates(list(days)), days)
    np.testing.assert_array_equal(as_day_dates(series.astype("datetime64[s]")), days)
    framed = frame_dates(days)
    assert framed.dtype == np.dtype("datetime64[s]")
    np.testing.assert_array_equal(framed, days.astype("datetime64[s]"))


def test_as_day_dates_rejects_invalid_values() -> None:
    with pytest.raises(TypeError, match="datetime64"):
        as_day_dates(["2021-01-01"])
    with pytest.raises(TypeError, match="datetime64"):
        as_day_dates(np.array([1, 2]))
    with pytest.raises(TypeError, match="datetime64"):
        as_day_dates(np.array([np.datetime64("2021-01-01")], dtype=object))
    with pytest.raises(TypeError, match="generic"):
        as_day_dates(np.zeros(1, dtype=np.int64).view("datetime64"))
    aware = pd.Series(pd.to_datetime(["2021-01-01"]).tz_localize("UTC"))
    with pytest.raises(TypeError, match="time-zone"):
        as_day_dates(aware)
    with pytest.raises(ValueError, match="one-dimensional"):
        as_day_dates(np.array([["2021-01-01"]], dtype="datetime64[D]"))
    with pytest.raises(ValueError, match="NaT"):
        as_day_dates(np.array(["2021-01-01", "NaT"], dtype="datetime64[D]"), name="start_date")
    with pytest.raises(ValueError, match="whole days"):
        as_day_dates(np.array(["2021-01-01T12:00"], dtype="datetime64[m]"))
    with pytest.raises(ValueError, match="whole days"):
        as_day_dates(np.array(["1969-12-31T23:59:59.999999999"], dtype="datetime64[ns]"))
    with pytest.raises(ValueError, match="whole days"):
        as_day_dates(np.array([1], dtype="int64").view("datetime64[7h]"))
    with pytest.raises(ValueError, match="whole days"):
        as_day_dates(np.array([1], dtype="int64").view("datetime64[fs]"))
    as_day_dates(np.array([0], dtype="int64").view("datetime64[as]"))  # the epoch is a day
    # Beyond datetime64[s]: a [D] date, a huge [Y] (whose cast to days would wrap around)
    # and an [h] value.
    for array in (
        np.array([2**62], dtype="int64").view("datetime64[D]"),
        np.array([2**62], dtype="int64").view("datetime64[Y]"),
        np.array([-(2**62)], dtype="int64").view("datetime64[M]"),
        np.array([24 * 2**57], dtype="int64").view("datetime64[h]"),
    ):
        with pytest.raises(ValueError, match="cannot represent"):
            as_day_dates(array)
    largest = (2**63 - 1) // 86_400
    assert as_day_dates(np.array([largest], dtype="int64").view("datetime64[D]")).size == 1
    frame_dates(np.array([largest, -largest], dtype="int64").view("datetime64[D]"))


def test_days_at_risk_recovers_every_day_count() -> None:
    days = np.arange(1, 366)
    np.testing.assert_array_equal(days_at_risk(days / 365.0), days)
    np.testing.assert_array_equal(days_at_risk(years(days)), days)
    assert days_at_risk([1e-9])[0] == 1
    # An absurd exposure gives the ceiling 2**62 on every platform, without a warning from an
    # overflowing cast (filterwarnings = error turns one into a failure).
    assert days_at_risk([1e17, 1e300, -1e300]).tolist() == [2**62, 2**62, 1]
