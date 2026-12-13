"""Tests of insbench.claims: frailty and the Poisson draw (spec §5.5), claim sizes and
amounts (spec §10.4)."""

import itertools
import math
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import integrate, special, stats

import insbench.claims as claims_module
from insbench import config
from insbench.claims import (
    GAMMA_SHAPE,
    LOGNORMAL_SIGMA,
    MAX_EXPECTED_CLAIMS,
    MIN_FRAILTY_VAR,
    SEVERITY_FAMILIES,
    body_quantile,
    claim_size,
    dependence_factor,
    keys_to_uniforms,
    sample_claim_amounts,
    sample_claim_counts,
    sample_frailty,
    tail_normaliser,
    tail_threshold,
    theta_moment,
)
from insbench.rng import sample_stream

N = 5_000
LAM = np.linspace(0.02, 0.8, N)
EXPOSURE = np.resize(np.array([1.0, 0.5, 0.25, 0.9, 0.04]), N)


def test_counts_are_non_negative_int64_with_one_value_per_policy() -> None:
    for phi in (0.0, 0.3, 10.0):
        counts = sample_claim_counts(1, LAM, EXPOSURE, frailty_var=phi)
        assert counts.dtype == np.int64
        assert counts.shape == (N,)
        assert int(counts.min()) >= 0
        assert int(counts.sum()) > 0


def test_counts_are_deterministic_and_depend_on_the_seed() -> None:
    first = sample_claim_counts(3, LAM, EXPOSURE, frailty_var=0.3)
    np.testing.assert_array_equal(first, sample_claim_counts(3, LAM, EXPOSURE, frailty_var=0.3))
    assert not np.array_equal(first, sample_claim_counts(4, LAM, EXPOSURE, frailty_var=0.3))


@pytest.mark.parametrize("phi", [0.0, 0.3])
def test_counts_are_prefix_stable_in_the_number_of_policies(phi: float) -> None:
    full = sample_claim_counts(9, LAM, EXPOSURE, frailty_var=phi)
    for m in (1, 17, 1_000):
        np.testing.assert_array_equal(
            sample_claim_counts(9, LAM[:m], EXPOSURE[:m], frailty_var=phi), full[:m]
        )


def test_counts_are_the_documented_draws_from_the_named_streams() -> None:
    expected = EXPOSURE * LAM * sample_stream(5, "frailty").gamma(1.0 / 0.4, 0.4, N)
    np.testing.assert_array_equal(
        sample_claim_counts(5, LAM, EXPOSURE, frailty_var=0.4),
        sample_stream(5, "claims").poisson(expected),
    )
    np.testing.assert_array_equal(
        sample_claim_counts(5, LAM, EXPOSURE, frailty_var=0.0),
        sample_stream(5, "claims").poisson(EXPOSURE * LAM),
    )


def test_zero_frailty_draws_nothing_from_the_frailty_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    roots: list[tuple[Any, ...]] = []

    def spy(seed: int, root: str, *sub: str) -> np.random.Generator:
        roots.append((root, *sub))
        return sample_stream(seed, root, *sub)

    monkeypatch.setattr(claims_module, "sample_stream", spy)
    sample_claim_counts(2, LAM, EXPOSURE, frailty_var=0.0)
    assert roots == [("claims",)]
    roots.clear()
    sample_claim_counts(2, LAM, EXPOSURE, frailty_var=0.3)
    assert roots == [("claims",), ("frailty",)]


def test_inputs_are_not_modified_and_may_be_lists_or_integers() -> None:
    lam = LAM.copy()
    lam.setflags(write=False)
    exposure = EXPOSURE.copy()
    counts = sample_claim_counts(0, lam, exposure, frailty_var=0.3)
    np.testing.assert_array_equal(lam, LAM)
    np.testing.assert_array_equal(exposure, EXPOSURE)
    np.testing.assert_array_equal(
        sample_claim_counts(0, lam.tolist(), exposure.tolist(), frailty_var=0.3), counts
    )
    ones = sample_claim_counts(0, [1, 2], np.array([1, 1], dtype=np.int32), frailty_var=1)
    assert ones.dtype == np.int64


@pytest.mark.parametrize("phi", [5e-324, 2e-323, 1e-310, MIN_FRAILTY_VAR])
def test_subnormal_frailty_variance_gives_unit_frailty(phi: float) -> None:
    # 1 / phi overflows for a subnormal phi; the draw uses MIN_FRAILTY_VAR instead.
    with np.errstate(all="raise"):
        counts = sample_claim_counts(6, LAM, EXPOSURE, frailty_var=phi)
    np.testing.assert_array_equal(
        counts, sample_claim_counts(6, LAM, EXPOSURE, frailty_var=MIN_FRAILTY_VAR)
    )
    theta = sample_stream(6, "frailty").gamma(1.0 / MIN_FRAILTY_VAR, MIN_FRAILTY_VAR, N)
    np.testing.assert_array_equal(theta, 1.0)
    np.testing.assert_array_equal(counts, sample_claim_counts(6, LAM, EXPOSURE, frailty_var=0.0))


def test_empty_portfolio_gives_empty_counts() -> None:
    counts = sample_claim_counts(0, np.array([]), np.array([]), frailty_var=0.3)
    assert counts.dtype == np.int64
    assert counts.shape == (0,)


def test_extreme_but_valid_rates_are_sampled() -> None:
    lam = np.array([1e-300, 5e-324, 1e6, 1e17])
    counts = sample_claim_counts(0, lam, np.ones(4), frailty_var=0.0)
    assert counts[0] == 0
    assert counts[1] == 0
    assert counts[3] > 0


def test_validation() -> None:
    lam, exposure = LAM[:4], EXPOSURE[:4]
    with pytest.raises(TypeError, match="frailty_var must be a real number, got bool"):
        sample_claim_counts(0, lam, exposure, frailty_var=True)
    with pytest.raises(TypeError, match="frailty_var must be a real number, got str"):
        sample_claim_counts(0, lam, exposure, frailty_var="0.3")  # type: ignore[arg-type]
    for bad in (-0.1, math.nan, math.inf):
        with pytest.raises(ValueError, match="frailty_var must be finite and >= 0"):
            sample_claim_counts(0, lam, exposure, frailty_var=bad)
    with pytest.raises(TypeError, match="lambda_true must be an array of real numbers"):
        sample_claim_counts(0, np.array(["a"]), exposure[:1], frailty_var=0.3)
    with pytest.raises(TypeError, match="exposure must be an array of real numbers"):
        sample_claim_counts(0, lam, np.array([True] * 4), frailty_var=0.3)
    with pytest.raises(ValueError, match=r"lambda_true must be one-dimensional, got shape \(4, 1"):
        sample_claim_counts(0, lam[:, None], exposure, frailty_var=0.3)
    with pytest.raises(ValueError, match="exposure has length 3 but lambda_true has length 4"):
        sample_claim_counts(0, lam, exposure[:3], frailty_var=0.3)
    with pytest.raises(
        ValueError, match=r"lambda_true must be finite and strictly positive: 2 of 4 values"
    ):
        sample_claim_counts(0, [0.1, 0.0, np.nan, 0.2], exposure, frailty_var=0.3)
    with pytest.raises(ValueError, match=r"exposure must be finite and strictly positive"):
        sample_claim_counts(0, lam, [1.0, 1.0, -1.0, 1.0], frailty_var=0.3)
    with pytest.raises(ValueError, match="the expected number of claims of a policy"):
        sample_claim_counts(0, [2 * MAX_EXPECTED_CLAIMS], [1.0], frailty_var=0.0)
    with pytest.raises((TypeError, ValueError)):
        sample_claim_counts(-1, lam, exposure, frailty_var=0.3)
    with pytest.raises(TypeError):
        sample_claim_counts(1.5, lam, exposure, frailty_var=0.3)  # type: ignore[arg-type]


@settings(max_examples=40)
@given(
    seed=st.integers(0, 2**128 - 1),
    n=st.integers(1, 50),
    phi=st.sampled_from([0.0, 5e-324, 1e-9, 0.3, 10.0]) | st.floats(0.0, 10.0),
    rate=st.floats(1e-12, 2.0),
)
def test_counts_are_valid_for_any_seed_and_frailty(
    seed: int, n: int, phi: float, rate: float
) -> None:
    lam = np.full(n, rate)
    with np.errstate(all="raise"):
        counts = sample_claim_counts(seed, lam, np.ones(n), frailty_var=phi)
    assert counts.dtype == np.int64
    assert counts.shape == (n,)
    assert (counts >= 0).all()


# --- slow: moments of the counts ---------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("phi", [0.0, 0.3, 2.0])
def test_mean_and_variance_match_the_gamma_poisson_mixture(phi: float) -> None:
    # Policies in four groups of equal e * lambda; per group the counts are i.i.d. with mean
    # mu and variance mu + phi * mu^2. The thresholds are five standard errors of the
    # sample mean and of the sample variance.
    n = 400_000
    group = np.arange(n) % 4
    mu_by_group = np.array([0.05, 0.2, 0.5, 1.5])
    exposure = np.array([0.25, 0.5, 1.0, 1.0])[group]
    lam = mu_by_group[group] / exposure
    counts = sample_claim_counts(2024, lam, exposure, frailty_var=phi)
    for k, mu in enumerate(mu_by_group):
        values = counts[group == k].astype(np.float64)
        m = len(values)
        variance = mu + phi * mu * mu
        assert abs(values.mean() - mu) < 5.0 * math.sqrt(variance / m), (phi, mu)
        # Var of the sample variance: (mu4 - variance^2) / m with the fourth central moment
        # of the negative binomial (or Poisson) distribution.
        if phi > 0.0:
            r, p = 1.0 / phi, 1.0 / (1.0 + phi * mu)
            mu4 = r * (1 - p) * (p * p - 6 * p + 6 + 3 * r * (1 - p)) / p**4
        else:
            mu4 = mu * (1 + 3 * mu)
        tolerance = 5.0 * math.sqrt((mu4 - variance * variance) / m)
        assert abs(values.var() - variance) < tolerance, (phi, mu, values.var(), variance)


# --- frailty, shared by counts and amounts ------------------------------------------------


def test_sample_frailty_is_the_documented_gamma_draw() -> None:
    np.testing.assert_array_equal(
        sample_frailty(5, N, 0.4), sample_stream(5, "frailty").gamma(1.0 / 0.4, 0.4, N)
    )
    theta = sample_frailty(5, N, 0.4)
    assert theta is not None
    assert theta.dtype == np.float64
    for m in (0, 1, 17, 1_000):
        np.testing.assert_array_equal(sample_frailty(5, m, 0.4), theta[:m])
    assert sample_frailty(5, N, 0.0) is None


def test_counts_use_exactly_the_frailty_of_sample_frailty() -> None:
    # sample_claim_counts after the refactor equals the direct reconstruction
    # poisson(e * lambda * Theta) with Theta from sample_frailty (golden files pin the rest).
    for phi in (0.4, 3.0, 5e-324):
        theta = sample_frailty(8, N, phi)
        assert theta is not None
        np.testing.assert_array_equal(
            sample_claim_counts(8, LAM, EXPOSURE, frailty_var=phi),
            sample_stream(8, "claims").poisson(EXPOSURE * LAM * theta),
        )


def test_sample_frailty_uses_the_stream_only_for_positive_variance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    roots: list[tuple[Any, ...]] = []

    def spy(seed: int, root: str, *sub: str) -> np.random.Generator:
        roots.append((root, *sub))
        return sample_stream(seed, root, *sub)

    monkeypatch.setattr(claims_module, "sample_stream", spy)
    assert sample_frailty(1, 10, 0.0) is None
    assert roots == []
    sample_frailty(1, 10, 1e-320)
    assert roots == [("frailty",)]


def test_sample_frailty_validation() -> None:
    np.testing.assert_array_equal(sample_frailty(6, 50, 2e-323), np.ones(50))  # D-041
    with pytest.raises(TypeError, match="n must be an int, got float"):
        sample_frailty(0, 3.0, 0.3)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="n must be an int, got bool"):
        sample_frailty(0, True, 0.3)
    with pytest.raises(ValueError, match="n must be >= 0, got -1"):
        sample_frailty(0, -1, 0.3)
    with pytest.raises(TypeError, match="frailty_var must be a real number, got str"):
        sample_frailty(0, 3, "0.3")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="frailty_var must be finite and >= 0"):
        sample_frailty(0, 3, -0.1)
    # The seed is validated also when the frailty stream is not used.
    with pytest.raises(ValueError, match="seed must be in"):
        sample_frailty(-1, 3, 0.0)
    with pytest.raises(TypeError, match="seed must be an int"):
        sample_frailty(1.5, 3, 0.0)  # type: ignore[arg-type]


# --- E[Theta^rho] -------------------------------------------------------------------------


def _bernoulli_even(count: int) -> list[Fraction]:
    """B_2, B_4, ..., B_(2 count), exactly, by the Akiyama-Tanigawa algorithm."""
    work = [Fraction(0)] * (2 * count + 1)
    numbers = []
    for m in range(2 * count + 1):
        work[m] = Fraction(1, m + 1)
        for j in range(m, 0, -1):
            work[j - 1] = j * (work[j - 1] - work[j])
        numbers.append(work[0])
    return numbers[2::2]


BERNOULLI_EVEN = _bernoulli_even(30)


def _decimal_log_gamma(z: Decimal) -> Decimal:
    """log Gamma(z) - log(2 pi) / 2 in the current decimal context, for z > 0.

    The recurrence lifts z to at least 60, where 30 terms of the Stirling series leave an
    error below 1e-70; the constant log(2 pi) / 2 cancels in the differences used here.
    """
    product = Decimal(1)
    while z < 60:
        product *= z
        z += 1
    total = (z - Decimal("0.5")) * z.ln() - z
    power, square = z, z * z
    for k, b in enumerate(BERNOULLI_EVEN, start=1):
        total += Decimal(b.numerator) / (Decimal(b.denominator) * (2 * k) * (2 * k - 1) * power)
        power *= square
    return total - product.ln()


def _reference_theta_moment(phi: float, rho: float) -> float:
    """phi^rho Gamma(1/phi + rho) / Gamma(1/phi) in decimal arithmetic.

    log Gamma(1/phi) is about 3e310 at the smallest phi, so the precision grows with
    -log10(phi) to keep 40 significant digits in the difference.
    """
    with localcontext() as context:
        context.prec = 45 + max(0, int(-math.log10(phi)))
        f, r = Decimal(phi), Decimal(rho)
        a = 1 / f
        return float((r * f.ln() + _decimal_log_gamma(a + r) - _decimal_log_gamma(a)).exp())


PHI_GRID = [
    MIN_FRAILTY_VAR,
    1e-300,
    1e-100,
    1e-20,
    1e-10,
    1e-6,
    1e-3,
    0.01,
    0.05,
    0.0999999,
    0.1,
    0.1000001,
    1 / 9.5,
    1 / 10.5,
    1 / 11.0,
    0.3,
    1.0,
    2.0,
    3.3,
    10.0,
]
RHO_GRID = [-1.0, -0.75, -0.5, -0.3, -0.1, -1e-6, 1e-12, 1e-6, 0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]


def test_decimal_reference_is_correct() -> None:
    with localcontext() as context:
        context.prec = 40
        half_log_two_pi = (2 * Decimal(math.pi)).ln() / 2
        for x in (0.05, 0.5, 1.0, 3.7, 59.5, 1e5):
            value = float(_decimal_log_gamma(Decimal(x)) + half_log_two_pi)
            assert value == pytest.approx(math.lgamma(x), rel=1e-14, abs=1e-15)
    assert _reference_theta_moment(0.3, 2.0) == pytest.approx(1.3, rel=1e-16, abs=0.0)
    assert _reference_theta_moment(MIN_FRAILTY_VAR, 1.0) == 1.0


def test_theta_moment_matches_a_high_precision_reference() -> None:
    # Spec §10.4: relative error below 1e-13 for every valid (phi, rho); the grid covers
    # the smallest normal phi (gammaln values near 3e310), both sides of the switch between
    # the Stirling series and gammaln (a = 10 or a + rho = 10) and the knob range of rho
    # (with rho > -1 / (2 phi)), plus rho up to 2.
    worst = 0.0
    for phi in PHI_GRID:
        for rho in RHO_GRID:
            if rho > -1.0 / (2.0 * phi):
                error = abs(theta_moment(phi, rho) / _reference_theta_moment(phi, rho) - 1.0)
                worst = max(worst, error)
                assert error < 1e-13, (phi, rho, error)
    assert worst > 0.0  # the comparison is not vacuous


@pytest.mark.parametrize("rho", [-1.0, -0.5, -1e-6, 0.3, 1.0, 2.0])
def test_theta_moment_is_continuous_where_the_method_switches(rho: float) -> None:
    # The Stirling series is used when a = 1 / phi and a + rho are both >= 10. Both methods
    # agree with the reference to about 3e-15 (previous test), and the true moment changes
    # by less than 1e-17 between neighbouring phi here, so a jump above 1e-14 would be a bug.
    switch = 1.0 / max(10.0, 10.0 - rho)
    phis = [switch * (1.0 + k * 1e-15) for k in range(-4, 5)]
    a_values = [1.0 / phi for phi in phis]
    assert min(a_values) < max(10.0, 10.0 - rho) <= max(a_values)  # straddles the switch
    values = [theta_moment(phi, rho) for phi in phis]
    for left, right in itertools.pairwise(values):
        assert abs(right / left - 1.0) < 1e-14


def test_theta_moment_exact_values_and_identities() -> None:
    for rho in (-1.0, 0.5, 2.0):
        assert theta_moment(0.0, rho) == 1.0
    for phi in (MIN_FRAILTY_VAR, 0.3, 10.0):
        assert theta_moment(phi, 0.0) == 1.0
        assert theta_moment(phi, -0.0) == 1.0
    for phi in (5e-324, 1e-320, MIN_FRAILTY_VAR):  # a subnormal phi is raised to tiny
        assert abs(theta_moment(phi, 0.7) - 1.0) <= 2.0**-52
        assert theta_moment(phi, 0.7) == theta_moment(MIN_FRAILTY_VAR, 0.7)
    # Gamma(x + 1) = x Gamma(x): E[Theta] = 1, E[Theta^2] = 1 + phi and
    # E[Theta^(1 + rho)] / E[Theta^rho] = 1 + rho phi, to the accuracy the spec requires.
    for phi in PHI_GRID:
        assert theta_moment(phi, 1.0) == pytest.approx(1.0, rel=1e-13, abs=0.0)
        assert theta_moment(phi, 2.0) == pytest.approx(1.0 + phi, rel=1e-13, abs=0.0)
        for rho in (-1.0, -0.6, -0.25, 0.2, 0.5, 1.0):
            if rho > -1.0 / (2.0 * phi):
                ratio = theta_moment(phi, 1.0 + rho) / theta_moment(phi, rho)
                assert ratio == pytest.approx(dependence_factor(phi, rho), rel=1e-13, abs=0.0)
    # Small phi: log E[Theta^rho] = rho (rho - 1) phi / 2 - rho (rho - 1) (2 rho - 1) phi^2 / 12
    # + O(phi^3).
    for phi in (1e-8, 1e-6):
        for rho in (-1.0, 0.5, 2.0):
            series = rho * (rho - 1) * phi / 2 - rho * (rho - 1) * (2 * rho - 1) * phi**2 / 12
            assert theta_moment(phi, rho) == pytest.approx(math.exp(series), rel=1e-15, abs=0.0)


def test_theta_moment_and_dependence_factor_validation() -> None:
    assert dependence_factor(0.3, 0.5) == 1.0 + 0.5 * 0.3
    assert dependence_factor(0.0, -1.0) == 1.0
    assert dependence_factor(1e-320, 1.0) == 1.0
    assert theta_moment(10.0, -0.0999) > 1.0  # rho just above -1 / phi: finite
    for function in (theta_moment, dependence_factor):
        with pytest.raises(TypeError, match="rho must be a real number, got str"):
            function(0.3, "0.5")  # type: ignore[operator]
        with pytest.raises(TypeError, match="frailty_var must be a real number, got bool"):
            function(True, 0.5)  # type: ignore[operator]
        with pytest.raises(ValueError, match="frailty_var must be finite and >= 0"):
            function(-1e-3, 0.5)  # type: ignore[operator]
        with pytest.raises(ValueError, match="rho must be finite"):
            function(0.3, math.nan)  # type: ignore[operator]
        for phi, rho in ((1.0, -1.0), (10.0, -0.1), (2.0, -3.0)):
            with pytest.raises(ValueError, match=r"rho must be > -1 / frailty_var"):
                function(phi, rho)  # type: ignore[operator]
    with pytest.raises(ValueError, match="E\\[Theta\\^rho\\] overflows"):
        theta_moment(10.0, 400.0)
    with pytest.raises(ValueError, match="frailty_var must be finite and >= 0"):
        theta_moment(10**400, 0.5)  # an int beyond the float range
    with pytest.raises(ValueError, match="rho must be finite"):
        dependence_factor(0.3, -(10**400))


# --- claim-size distribution ----------------------------------------------------------------

FAMILIES = list(SEVERITY_FAMILIES)
TAIL_PROBS = [0.0, 0.01, 0.05, 0.5]
TAIL_ALPHAS = [1.1, 2.2, 2.5, 20.0]
U_LOW, U_HIGH = 2.0**-53, 1.0 - 2.0**-53  # the extreme uniforms of the amounts stream


def test_body_constants() -> None:
    assert SEVERITY_FAMILIES == ("gamma", "lognormal")
    assert SEVERITY_FAMILIES is config.SEVERITY_FAMILIES  # one list, defined in config
    assert GAMMA_SHAPE == 1.0
    assert math.sqrt(math.log(2.0)) == LOGNORMAL_SIGMA
    # Both bodies have mean 1 and coefficient of variation 1: E[B^2] = 2.
    for family in FAMILIES:
        for power, expected in ((1, 1.0), (2, 2.0)):
            value = sum(
                integrate.quad(
                    lambda u, f=family, k=power: float(body_quantile(f, u)) ** k,
                    lo,
                    hi,
                    epsabs=0.0,
                    epsrel=1e-11,
                    limit=100,
                )[0]
                for lo, hi in _pieces(0.0, 2.0**-16)
            )
            # Beyond 1 - 2**-16 the moments are known in closed form (see _body_remainder).
            value += _body_remainder(family, 2.0**-16, power)
            assert value == pytest.approx(expected, rel=1e-10, abs=0.0), (family, power)


def _pieces(p: float, v_min: float) -> list[tuple[float, float]]:
    """Intervals of u covering (0, 1 - v_min): split at 1/2, at 1 - p and at 1 - 2**-k.

    On each piece the claim size is smooth and varies by a bounded factor, so quad reaches
    a relative accuracy near 1e-13. Pieces stop at 1 - v_min: closer to 1 the uniforms are
    floats spaced 2**-53 apart, and the relative spacing of 1 - u (2**-53 / v_min = 2**-37
    here) would be seen by quad as roundoff.
    """
    edges = {0.0, 0.5, 1.0 - p, *(1.0 - 2.0**-k for k in range(2, 60))}
    kept = sorted(edge for edge in edges if edge <= 1.0 - v_min)
    return list(itertools.pairwise(kept))


def _body_remainder(family: str, v: float, power: int = 1) -> float:
    """Integral of Q_B(u)**power over (1 - v, 1), in closed form (exponential, lognormal)."""
    if family == "gamma":  # Q_B(u) = -log(1 - u)
        log_v = math.log(v)
        return v * (1.0 - log_v) if power == 1 else v * (log_v * log_v - 2.0 * log_v + 2.0)
    # B = exp(s Z - s^2 / 2): E[B^k 1{Z > z}] = exp(k (k - 1) s^2 / 2) Phi(k s - z), with
    # z = Phi^-1(1 - v) = -Phi^-1(v).
    s = LOGNORMAL_SIGMA
    z = -float(special.ndtri(v))
    return math.exp(power * (power - 1) * s * s / 2.0) * float(special.ndtr(power * s - z))


def _continuous_normaliser(family: str, p: float, alpha: float) -> float:
    """PE(x_m) + p alpha x_m / (alpha - 1): the mean of Y' for u uniform on (0, 1).

    PE(x_m), the integral of Q_B over (0, 1 - p), is formed as 1 - _body_remainder(p).
    """
    x_m = tail_threshold(family, p)
    assert x_m is not None
    return 1.0 - _body_remainder(family, p) + p * alpha * x_m / (alpha - 1.0)


def _moment_of_continuous_claim_size(family: str, p: float, alpha: float, power: int) -> float:
    """E[Y^power] for u uniform on (0, 1), with Y = claim_size, p > 0 and power < alpha.

    quad on (0, 1 - v_min), split at 1 - p, plus the part beyond 1 - v_min: the Pareto tail
    is self-similar there, so it is claim_size(1 - v_min)^power v_min / (1 - power / alpha)
    (the shape is checked up to the last float below 1 by
    test_tail_is_pareto_up_to_the_largest_uniform). quad's error estimates are below 1e-12
    relative and the remainder is exact up to rounding.
    """
    v_min = 2.0**-16

    def integrand(u: float) -> float:
        return float(claim_size(u, family, p, alpha)) ** power

    total = 0.0
    for lo, hi in _pieces(p, v_min):
        value, error = integrate.quad(integrand, lo, hi, epsabs=0.0, epsrel=1e-11, limit=100)
        # absolute for the mean (every piece is below 1), relative for the second moment
        assert error < (1e-12 if power == 1 else 1e-12 * max(value, 1.0))
        total += value
    return total + integrand(1.0 - v_min) * v_min / (1.0 - power / alpha)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("p", TAIL_PROBS)
@pytest.mark.parametrize("alpha", TAIL_ALPHAS)
def test_claim_size_integrates_to_the_continuous_mean(family: str, p: float, alpha: float) -> None:
    # The algebra of the continuous spliced distribution (spec §10.4): for u uniform on
    # (0, 1) the mean of Y' = m * claim_size is PE(x_m) + p alpha x_m / (alpha - 1), so the
    # integral of claim_size is that divided by m, and 1 for p = 0 (the body's closed form
    # beyond 1 - v_min). It exceeds 1 for p > 0 because m is the mean over the 2**52 keys,
    # which never reach the tail beyond 1 - u = 2**-53 (the grid tests below); by 2.9 % at
    # alpha = 1.1 and p = 0.05. quad's error estimates are below 1e-12 for every case and the
    # remainders are exact up to rounding, so 1e-10 leaves a margin of 100.
    if p > 0.0:
        total = _moment_of_continuous_claim_size(family, p, alpha, 1)
        expected = _continuous_normaliser(family, p, alpha) / tail_normaliser(family, p, alpha)
    else:
        v_min = 2.0**-16
        total = 0.0
        for lo, hi in _pieces(p, v_min):
            value, error = integrate.quad(
                lambda u: float(claim_size(u, family, p, alpha)),
                lo,
                hi,
                epsabs=0.0,
                epsrel=1e-11,
                limit=100,
            )
            assert error < 1e-12
            total += value
        total += _body_remainder(family, v_min)
        expected = 1.0
    assert abs(total - expected) < 1e-10


@pytest.mark.parametrize(
    ("family", "alpha", "continuous", "over_the_keys"),
    [
        ("gamma", 2.5, 1.442, 1.442),
        ("lognormal", 2.5, 1.336, 1.336),
        ("gamma", 2.2, 2.066, 2.023),
        ("lognormal", 2.2, 1.945, 1.903),
    ],
)
def test_coefficients_of_variation_stated_in_the_spec(
    family: str, alpha: float, continuous: float, over_the_keys: float
) -> None:
    # Spec §10.4, p = 0.05, to three decimals (|error| < 5e-4; the values computed here are
    # 1.44239, 1.33617, 2.06629, 1.94464 and 1.44176, 1.33555, 2.02319, 1.90299). The
    # coefficient of variation does not depend on m. Continuous: E[Y] and E[Y^2] by quad
    # with the closed-form Pareto remainder (relative error below 1e-11). Over the 2**52
    # keys: E[Y'^k] = integral of Q_B^k over (0, 1 - n_t h) (closed form) plus
    # x_m^k h (p / h)^(k s) S_ks(n_t) for the tail keys (0 < k s < 1 since alpha > 2); the
    # body's grid error is below 1e-14 and S is accurate to 1e-14 (tests below). At
    # alpha = 2.2 the keys miss 4.1 % of the continuous second moment of the tail.
    p = 0.05
    mean = _moment_of_continuous_claim_size(family, p, alpha, 1)
    second = _moment_of_continuous_claim_size(family, p, alpha, 2)
    assert abs(math.sqrt(second / mean**2 - 1.0) - continuous) < 5e-4

    h, s = 2.0**-52, 1.0 / alpha
    x_m = tail_threshold(family, p)
    assert x_m is not None
    n_tail = claims_module._tail_key_count(p, 52)
    moments = [
        float(power == 1) + float(power == 2) * 2.0  # E[B] = 1, E[B^2] = 2
        - _body_remainder(family, n_tail * h, power)
        + x_m**power * h * (p / h) ** (power * s)
        * claims_module._half_integer_power_sum(power * s, n_tail)
        for power in (1, 2)
    ]  # fmt: skip
    assert moments[0] == pytest.approx(tail_normaliser(family, p, alpha), rel=1e-14, abs=0.0)
    assert abs(math.sqrt(moments[1] / moments[0] ** 2 - 1.0) - over_the_keys) < 5e-4


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("p", [0.01, 0.05, 0.5])
@pytest.mark.parametrize("alpha", TAIL_ALPHAS)
def test_tail_is_pareto_up_to_the_largest_uniform(family: str, p: float, alpha: float) -> None:
    # Y(u) (1 - u)^(1/alpha) = x_m p^(1/alpha) / m on the whole tail, from 1 - u = p to the
    # largest float below 1; pow and the products round to a few ulps.
    u = 1.0 - np.concatenate([np.geomspace(2.0**-53, p, 200), [2.0**-53, p]])
    v = 1.0 - u  # exact for u >= 1/2
    in_tail = v <= p
    u, v = u[in_tail], v[in_tail]
    assert v.min() == 2.0**-53
    y = claim_size(u, family, p, alpha)
    x_m = tail_threshold(family, p)
    assert x_m is not None
    constant = x_m * p ** (1.0 / alpha) / tail_normaliser(family, p, alpha)
    np.testing.assert_allclose(y * v ** (1.0 / alpha), constant, rtol=1e-13)


def test_body_quantile_closed_forms() -> None:
    u = np.concatenate([keys_to_uniforms(np.arange(0, 2**52, 2**40)), [U_LOW, 0.5, U_HIGH]])
    # The gamma body with shape 1 is the exponential; scipy's inverse functions are accurate
    # to a few ulps (2e-15 measured), so 1e-14 is "equal to rounding".
    np.testing.assert_allclose(body_quantile("gamma", u), -np.log1p(-u), rtol=1e-14)
    lognormal = stats.lognorm(s=LOGNORMAL_SIGMA, scale=math.exp(-(LOGNORMAL_SIGMA**2) / 2))
    np.testing.assert_allclose(body_quantile("lognormal", u), lognormal.ppf(u), rtol=1e-14)
    assert body_quantile("lognormal", 0.3).shape == ()
    assert body_quantile("gamma", [[0.1, 0.2], [0.3, 0.4]]).shape == (2, 2)
    np.testing.assert_array_equal(claim_size(u, "gamma", 0.0, 2.5), body_quantile("gamma", u))


def test_tail_threshold_and_normaliser_closed_forms() -> None:
    for family in FAMILIES:
        assert tail_threshold(family, 0.0) is None
        assert tail_normaliser(family, 0.0, 2.5) == 1.0
    h = 2.0**-52
    for p in (5e-324, 1e-300, 1e-20, 2.0**-54, 2.0**-53, 1e-10, 0.01, 0.05, 0.5):
        # Gamma body: x_m = -log p, exact also where 1 - p rounds to 1.
        assert tail_threshold("gamma", p) == pytest.approx(-math.log(p), rel=1e-14, abs=0.0)
        lognormal = stats.lognorm(s=LOGNORMAL_SIGMA, scale=math.exp(-(LOGNORMAL_SIGMA**2) / 2))
        assert tail_threshold("lognormal", p) == pytest.approx(lognormal.isf(p), rel=1e-14, abs=0.0)
        # m over the 2**52 keys, by a second route: the integral of Q_B over the body cells
        # (0, 1 - n_t h), 1 - _body_remainder(n_t h), instead of PE(x_m) + (p - n_t h) x_m,
        # and S_s from direct sums or the Hurwitz zeta function instead of Euler-Maclaurin.
        # The two body forms differ by at most h^2/8 times Q_B' near 1 - p (6e-15 at
        # p = 2**-53, much less elsewhere) or, with no tail key, by the integral of
        # Q_B - x_m over (1 - p, 1) (4.3e-15 at p = 2**-54); S agrees to 1e-14: 1e-14 relative.
        n_tail = math.floor(Fraction(p) * 2**52 + Fraction(1, 2))
        assert claims_module._tail_key_count(p, 52) == n_tail
        for family in FAMILIES:
            x_m = tail_threshold(family, p)
            assert x_m is not None
            body = 1.0 - _body_remainder(family, n_tail * h) if n_tail else 1.0
            for alpha in (1.1, 2.5, 20.0):
                s = 1.0 / alpha
                tail = x_m * h * (p / h) ** s * _reference_power_sum(s, n_tail)
                assert tail_normaliser(family, p, alpha) == pytest.approx(
                    body + tail, rel=1e-14, abs=0.0
                )
    for p in (0.5, 0.25, 2.0**-10, 2.0**-40):  # 1 - p is exact: x_m = Q_B(1 - p)
        for family in FAMILIES:
            assert tail_threshold(family, p) == pytest.approx(
                float(body_quantile(family, 1.0 - p)), rel=1e-14, abs=0.0
            )


def _reference_power_sum(s: float, n: int) -> float:
    """sum_{j<n} (j + 1/2)^(-s) without Euler-Maclaurin: direct for n <= 10**6, else zeta.

    For large n: zeta(s, 1/2) - zeta(s, n + 1/2), with zeta(s, 1/2) = (2^s - 1) zeta(s)
    (scipy's Riemann zeta, valid for s < 1) and the asymptotic series of the Hurwitz zeta
    function zeta(s, q) for large q, truncated after q^(-s-3) (the next term is below
    0.004 q^(-s-5), under 1e-30 relative for q > 10**6). zeta(s) is accurate to a few ulps;
    near s = 1 it is about -1 / (1 - s) and cancels against q^(1-s) / (1 - s), a loss of a
    factor below 3 for s <= 0.99, which is as close to 1 as this route is used.
    """
    if n <= 10**6:
        return math.fsum(np.power(np.arange(n) + 0.5, -s).tolist())
    assert s <= 0.99
    q = n + 0.5  # exact for n <= 2**51
    zeta_q = (
        q ** (1.0 - s) / (s - 1.0)
        + q**-s / 2.0
        + s / 12.0 * q ** (-s - 1.0)
        - s * (s + 1.0) * (s + 2.0) / 720.0 * q ** (-s - 3.0)
    )
    return (2.0**s - 1.0) * float(special.zeta(s)) - zeta_q


@pytest.mark.parametrize("s", [0.05, 0.4, 0.5, 0.9, 0.99, 1.0 - 1e-6])
def test_half_integer_power_sum_matches_direct_sums(s: float) -> None:
    # S_s(n) = sum_{j<n} (j + 1/2)^(-s): summed directly up to n = 64, by the midpoint
    # Euler-Maclaurin formula beyond. The reference is the correctly rounded sum (fsum) of
    # terms with an error of at most one ulp each, so it is within about 2e-16 relative. The
    # Euler-Maclaurin truncation is below 1e-18 relative (see claims._EM_COEFFICIENTS), and
    # its rounding is a few ulps: the integral term, of the order of the sum, is formed from
    # one log, one expm1 or two pows and a division (amplification below 1.6 by the choice
    # of branch); head and corrections are smaller. 2e-15 leaves a margin of 6 over the
    # 3.3e-16 measured, and fails if the Euler-Maclaurin series stops after two terms (about
    # 9e-15 at n = 65 as s -> 1); s = 1 - 1e-6 checks the expm1 branch as alpha -> 1.
    for n in (0, 1, 2, 63, 64):
        direct = math.fsum(math.pow(j + 0.5, -s) for j in range(n))
        assert claims_module._half_integer_power_sum(s, n) == direct
    for n in (65, 66, 100, 127, 129, 1_000, 4_097, 12_345, 100_000, 333_333, 1_000_000):
        value = claims_module._half_integer_power_sum(s, n)
        assert value == pytest.approx(_reference_power_sum(s, n), rel=2e-15, abs=0.0), n


@pytest.mark.parametrize("s", [0.05, 0.4, 0.5, 0.9, 0.99])
def test_half_integer_power_sum_matches_the_hurwitz_zeta_function(s: float) -> None:
    # Large n, up to n_t = 2**51 of p = 0.5, against the zeta route of _reference_power_sum
    # (accurate to a few ulps times the cancellation factor, below 3); 1e-14 relative. The
    # two routes agree to 1.3e-15 at most.
    for n in (10**6 + 1, 10**7 + 1, 10**9, 2**40, 2**51 - 1, 2**51):
        value = claims_module._half_integer_power_sum(s, n)
        assert value == pytest.approx(_reference_power_sum(s, n), rel=1e-14, abs=0.0), n


def test_tail_key_count_is_the_number_of_keys_in_the_tail() -> None:
    # n_t = floor(p 2**52 + 1/2): key K is in the tail (1 - u <= p, exact) iff
    # K >= 2**52 - n_t. Checked on both sides of the edge, for p on and next to the
    # half-cell points (j + 1/2) 2**-52, below them and at the ends of the range.
    h = 2.0**-52
    expected = {
        5e-324: 0,
        2.0**-54: 0,
        float(np.nextafter(2.0**-53, 0.0)): 0,
        2.0**-53: 1,
        1.5 * h: 2,
        float(np.nextafter(1.5 * h, 0.0)): 1,
        float(np.nextafter(1.5 * h, 1.0)): 2,
        1e-10: 450_360,
        0.05: 225_179_981_368_525,
        0.0123456789: 55_599_994_893_676,  # p 2**52 = 55599994893675.80
        0.25: 2**50,
        0.5: 2**51,
    }
    for p, count in expected.items():
        n_tail = claims_module._tail_key_count(p, 52)
        assert n_tail == count, p
        keys = np.array([2**52 - n_tail - 1, 2**52 - n_tail])
        keys = keys[keys < 2**52]
        in_tail = (1.0 - keys_to_uniforms(keys)) <= p
        np.testing.assert_array_equal(in_tail, keys >= 2**52 - n_tail)
    for bits in (1, 8, 52):
        assert claims_module._tail_key_count(0.5, bits) == 2 ** (bits - 1)


GRID_BITS = [16, 19, 22]
GRID_ALPHAS = [1.01, 1.1, 1.5, 2.2, 20.0]


def _quantile_slope(family: str, v: float) -> float:
    """Q_B'(1 - v) for 0 < v < 1 (v exact): 1 / v, or sigma Q_B / phi(Phi^-1(1 - v))."""
    if family == "gamma":
        return 1.0 / v
    z = -float(special.ndtri(v))
    density = math.exp(-z * z / 2.0) / math.sqrt(2.0 * math.pi)
    return LOGNORMAL_SIGMA * math.exp(LOGNORMAL_SIGMA * z - LOGNORMAL_SIGMA**2 / 2.0) / density


def _grid_body_bound(family: str, p: float, bits: int) -> float:
    """Bound on |m - mean of Y' over the 2**bits keys| from the body keys, p > 0.

    With h = 2**-bits, n_t tail keys and c = 1 - n_t h, the mean of the body keys is the
    midpoint rule for the integral of Q_B over (0, c), and that integral is
    PE(x_m) + (p - n_t h) x_m + E_edge, E_edge = integral of Q_B - x_m from 1 - p to c.

    * Midpoint rule (Peano kernel): on a cell, |integral - h Q_B(mid)| <= h^2/8 times the
      variation of Q_B' over the cell. Q_B' increases for the exponential (from 1 at 0);
      for the lognormal it falls from infinity at 0 to a minimum at Phi^-1(u) = -sigma and
      rises again, so the first cell gets the monotone bound h Q_B(h) instead. The cells end
      at 1 - max(n_t, 1) h; with n_t = 0 the last cell, where Q_B is unbounded, is added
      exactly (closed form minus the midpoint value).
    * Edge: with n_t >= 1, |c - (1 - p)| <= h/2 and both lie below 1 - (n_t - 1/2) h, where
      Q_B' is increasing (u >= 1/2), so |E_edge| <= h^2/8 Q_B'(1 - (n_t - 1/2) h). With
      n_t = 0, the body keys cover (0, 1) and E_edge = integral of Q_B - x_m over (1 - p, 1),
      exactly _body_remainder(p) - p x_m.
    """
    h = 2.0**-bits
    n_tail = claims_module._tail_key_count(p, bits)
    x_m = tail_threshold(family, p)
    assert x_m is not None
    v_end = max(n_tail, 1) * h
    if family == "gamma":
        bound = h * h / 8.0 * (_quantile_slope(family, v_end) - 1.0)
    else:
        bound = h * h / 8.0 * (_quantile_slope(family, v_end) + _quantile_slope(family, 1.0 - h))
        bound += h * float(body_quantile(family, h))
    if n_tail == 0:
        last_cell = _body_remainder(family, h) - h * float(body_quantile(family, 1.0 - h / 2.0))
        return bound + abs(last_cell) + abs(_body_remainder(family, p) - p * x_m)
    return bound + h * h / 8.0 * _quantile_slope(family, (n_tail - 0.5) * h)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("bits", GRID_BITS)
def test_normaliser_is_the_mean_over_the_keys_of_a_small_grid(family: str, bits: int) -> None:
    # Brute force over all 2**bits keys of a coarse grid (the helper takes the number of key
    # bits): the tail part to 1e-13 relative (formula and sum agree to 1.1e-15), the whole
    # m to the bound of _grid_body_bound plus 1e-13 m for rounding. p covers a cell multiple
    # (0.5), values that are not (0.01, 0.05, 0.0123456789, 3.3 h, 1.5 h, where the cell edge
    # is half a cell from 1 - p) and values below half a cell (1e-9, 0.3 h: no tail key).
    # Power: wherever the edge correction (p - n_t h) x_m is non-zero and there is a tail key,
    # the bound is below half of it, so a formula without it would fail.
    n_keys, h = 2**bits, 2.0**-bits
    u = (np.arange(n_keys) + 0.5) * h  # increasing, exact
    body_values = body_quantile(family, u)
    v = 1.0 - u  # exact
    for p in (1e-9, 0.01, 0.05, 0.5, 0.0123456789, 0.3 * h, 1.5 * h, 3.3 * h):
        x_m = tail_threshold(family, p)
        assert x_m is not None
        n_tail = claims_module._tail_key_count(p, bits)
        first_tail = n_keys - n_tail
        assert bool((v[first_tail:] <= p).all())  # the tail keys are the last n_t
        assert not bool((v[:first_tail] <= p).any())
        body_mean = math.fsum(body_values[:first_tail].tolist()) / n_keys
        bound = _grid_body_bound(family, p, bits)
        edge = (p - n_tail * h) * x_m
        if n_tail > 0 and edge != 0.0:
            assert bound < abs(edge) / 2.0, (p, bound, edge)
        for alpha in GRID_ALPHAS:
            tail_values = x_m * (v[first_tail:] / p) ** (-1.0 / alpha)
            tail_mean = math.fsum(tail_values.tolist()) / n_keys
            _, tail_part = claims_module._normaliser_parts(family, p, alpha, bits)
            assert tail_part == pytest.approx(tail_mean, rel=1e-13, abs=0.0), (p, alpha)
            m = claims_module._normaliser(family, p, alpha, bits)
            assert abs(m - (body_mean + tail_mean)) <= bound + 1e-13 * m, (p, alpha)


def test_grid_error_of_the_normaliser_over_the_2_52_keys() -> None:
    # The bound of the previous test on the actual grid: for every p > 0 the mean of Y over
    # the 2**52 keys is 1 within 1.5e-14 (2.1e-16 for the gamma body), as the module and
    # spec state; largest just below p = 2**-53, the last p without a tail key.
    probs = [
        *np.geomspace(1e-320, 0.5, 300).tolist(),
        *np.geomspace(1e-17, 1e-14, 300).tolist(),
        float(np.nextafter(2.0**-53, 0.0)),
        2.0**-53,
        0.05,
        0.5,
    ]
    for family, limit in (("gamma", 2.1e-16), ("lognormal", 1.5e-14)):
        worst = max(
            _grid_body_bound(family, p, 52) / tail_normaliser(family, p, 2.0) for p in probs
        )
        assert limit / 2.0 < worst < limit, (family, worst)
    # With p = 0 (m = 1 exactly) the mean of Y over the keys is the midpoint rule for the
    # body over (0, 1): for the exponential -h log(2) / 2 + O(h^2) by Stirling's formula; for
    # the lognormal the 10**4 cells nearest to u = 1 summed directly against the closed
    # form, the rest within h^2/8 (Q_B'(1 - 10**4 h) + Q_B'(h)) + h Q_B(h) < 1e-18.
    h, cells = 2.0**-52, 10_000
    v = (np.arange(cells) + 0.5) * h
    for family, expected in (("gamma", -h * math.log(2.0) / 2.0), ("lognormal", -5.754e-15)):
        near_one = math.fsum((h * body_quantile(family, 1.0 - v)).tolist())
        error = near_one - _body_remainder(family, cells * h)
        rest = h * h / 8.0 * (_quantile_slope(family, cells * h) + _quantile_slope(family, 1 - h))
        rest += h * float(body_quantile(family, h)) if family == "lognormal" else 0.0
        assert rest < 1e-18
        assert error == pytest.approx(expected, rel=1e-3, abs=0.0)


def test_normaliser_against_the_continuous_mean() -> None:
    # For alpha >= 2 the keys miss less than 6e-9 of the continuous mean for every p
    # (5.8e-9 at most, near p = 0.12-0.14 and alpha = 2); the grid mean is never larger, up to
    # rounding.
    probs = [*np.geomspace(1e-300, 0.5, 100).tolist(), 2.0**-53, 0.0123456789, 0.05, 0.5]
    probs += np.linspace(0.05, 0.15, 101).tolist()
    for family in FAMILIES:
        for alpha in (2.0, 2.2, 2.5, 5.0, 20.0):
            for p in probs:
                grid = tail_normaliser(family, p, alpha)
                shortfall = 1.0 - grid / _continuous_normaliser(family, p, alpha)
                assert -1e-15 < shortfall < 6e-9, (family, alpha, p)
    # Reference values of the review (mpmath, Hurwitz zeta): the grid mean of Y' over the
    # continuous mean, which is the mean over the keys of Y'/m_continuous, gamma body,
    # p = 0.05.
    for alpha, expected, digits in (
        (1.01, 0.3285, 4),
        (1.05, 0.8497, 4),
        (1.1, 0.9722, 4),
        (1.2, 0.9985, 4),
        (1.5, 0.999997, 6),
    ):
        ratio = tail_normaliser("gamma", 0.05, alpha) / _continuous_normaliser("gamma", 0.05, alpha)
        assert round(ratio, digits) == expected, alpha


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("p", [0.5, 0.25, 0.05, 0.01, 1e-3])
@pytest.mark.parametrize("alpha", [1.1, 2.5, 20.0])
def test_claim_size_is_continuous_at_the_threshold(family: str, p: float, alpha: float) -> None:
    # The last body uniform and the first tail uniform (1 - u <= p) are neighbouring floats.
    # Y changes over one ulp of u by at most 2**-53 / (p * alpha) relative in the tail (1e-13
    # at p = 1e-3) and less in the body, plus a few ulps of rounding, so a gap above 5e-13
    # would be a jump. Where 1 - p is exact, the first tail value is x_m / m exactly.
    first_tail = 1.0 - p
    if 1.0 - first_tail > p:
        first_tail = float(np.nextafter(first_tail, 1.0))
    last_body = float(np.nextafter(first_tail, 0.0))
    if not 1.0 - last_body > p:  # below 1/2, 1 - u is rounded (p = 0.5: one more float)
        last_body = float(np.nextafter(last_body, 0.0))
    assert 1.0 - last_body > p >= 1.0 - first_tail
    below, above = claim_size([last_body, first_tail], family, p, alpha)
    assert abs(above / below - 1.0) < 5e-13
    x_m = tail_threshold(family, p)
    assert x_m is not None
    if 1.0 - (1.0 - p) == p:
        assert above == x_m / tail_normaliser(family, p, alpha)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(("p", "alpha"), [(0.0, 2.5), (0.05, 2.5), (0.5, 1.1), (0.01, 20.0)])
def test_claim_size_is_increasing(family: str, p: float, alpha: float) -> None:
    # On a coarse grid the true increments dwarf rounding: strictly increasing.
    ends = np.geomspace(2.0**-53, 0.5, 300)
    coarse = np.unique(np.concatenate([ends, 1.0 - ends, np.linspace(0.001, 0.999, 999)]))
    assert bool((np.diff(claim_size(coarse, family, p, alpha)) > 0).all())
    # On runs of consecutive uniforms (near 0, 1/2, the threshold and 1), values may be out
    # of order only by rounding: scipy's inverse functions are accurate to about 2e-15, so
    # neighbours can cross by at most twice that; 1e-14 leaves a margin.
    centres = [2**20, 2**51, int((1.0 - p) * 2**52), 2**52 - 2**20, 2**52 - 5_000]
    for centre in centres:
        keys = np.arange(max(centre - 5_000, 0), min(centre + 5_000, 2**52))
        y = claim_size(keys_to_uniforms(keys), family, p, alpha)
        assert bool((np.diff(y) >= -1e-14 * y[1:]).all())


@pytest.mark.parametrize("family", FAMILIES)
def test_claim_size_is_finite_and_positive_at_the_extremes(family: str) -> None:
    for p in (0.0, 5e-324, 1e-300, 2.0**-54, 2.0**-53, 1e-10, 0.01, 0.5):
        for alpha in (1.0 + 2.0**-52, 1.1, 2.5, 20.0, 1e300):
            with np.errstate(all="raise"):
                low, high = claim_size([U_LOW, U_HIGH], family, p, alpha)
                m = tail_normaliser(family, p, alpha)
            assert 0.0 < low < high < math.inf, (p, alpha)
            assert 0.0 < m < math.inf
            assert tail_threshold(family, p) is None or 0.0 < tail_threshold(family, p) < 1e15


def test_claim_size_validation() -> None:
    # The knob validator of insbench.config, naming the parameter family.
    with pytest.raises(
        TypeError, match=r"^family must be a str, 'gamma' or 'lognormal', got 1 \(int\)$"
    ):
        claim_size(0.5, 1, 0.0, 2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"^family must be 'gamma' or 'lognormal', got 'x'"):
        tail_normaliser("x", 0.05, 2.5)
    with pytest.raises(ValueError, match=r"got 'Gama' \(did you mean 'gamma'\?\)"):
        claim_size(0.5, "Gama", 0.0, 2.5)
    with pytest.raises(ValueError, match=r"did you mean 'lognormal'"):
        body_quantile("log-normal", 0.5)
    assert claim_size(0.5, np.str_("gamma"), 0.0, 2.5) == claim_size(0.5, "gamma", 0.0, 2.5)
    for bad_u in (0.0, 1.0, -0.1, math.nan, [0.5, 1.5]):
        with pytest.raises(ValueError, match="u must be strictly between 0 and 1"):
            claim_size(bad_u, "gamma", 0.0, 2.5)
        with pytest.raises(ValueError, match="u must be strictly between 0 and 1"):
            body_quantile("lognormal", bad_u)
    with pytest.raises(TypeError, match="u must be an array of real numbers"):
        claim_size(["a"], "gamma", 0.0, 2.5)
    with pytest.raises(TypeError, match="u must be an array of real numbers: "):
        claim_size([[0.1], [0.2, 0.3]], "gamma", 0.0, 2.5)  # ragged
    for bad_p in (-1e-9, 0.5000001, math.nan, math.inf):
        with pytest.raises(ValueError, match=r"tail_prob must be in \[0, 0.5\]"):
            tail_threshold("gamma", bad_p)
        with pytest.raises(ValueError, match=r"tail_prob must be in \[0, 0.5\]"):
            claim_size(0.5, "gamma", bad_p, 2.5)
    with pytest.raises(TypeError, match="tail_prob must be a real number, got str"):
        tail_normaliser("gamma", "0.1", 2.5)  # type: ignore[arg-type]
    for bad_alpha in (1.0, 0.5, math.inf, math.nan):
        # Validated also when the tail is off.
        with pytest.raises(ValueError, match="tail_alpha must be finite and > 1"):
            tail_normaliser("gamma", 0.0, bad_alpha)
        with pytest.raises(ValueError, match="tail_alpha must be finite and > 1"):
            claim_size(0.5, "lognormal", 0.0, bad_alpha)
    with pytest.raises(TypeError, match="tail_alpha must be a real number, got bool"):
        claim_size(0.5, "gamma", 0.1, True)


def test_keys_map_exactly_to_uniforms_strictly_inside_the_unit_interval() -> None:
    edge = keys_to_uniforms(np.array([0, 1, 2**51 - 1, 2**51, 2**52 - 2, 2**52 - 1]))
    assert edge.tolist() == [
        2.0**-53,
        3 * 2.0**-53,
        0.5 - 2.0**-53,
        0.5 + 2.0**-53,
        1.0 - 3 * 2.0**-53,
        1.0 - 2.0**-53,
    ]
    keys = sample_stream(3, "amounts").integers(0, 2**52, 100_000)
    u = keys_to_uniforms(keys)
    assert u.dtype == np.float64
    assert bool(((u > 0.0) & (u < 1.0)).all())
    # u = (2K + 1) 2**-53 exactly, and so is 1 - u = (2**53 - 2K - 1) 2**-53.
    np.testing.assert_array_equal(u * 2.0**53, (2 * keys + 1).astype(np.float64))
    np.testing.assert_array_equal((1.0 - u) * 2.0**53, (2**53 - 2 * keys - 1).astype(np.float64))
    assert keys_to_uniforms(np.uint64(5)).shape == ()
    with pytest.raises(TypeError, match="keys must be an array of integers, got dtype float64"):
        keys_to_uniforms([0.5])
    with pytest.raises(ValueError, match=r"keys must be in \[0, 2\*\*52\)"):
        keys_to_uniforms([0, 2**52])
    with pytest.raises(ValueError, match=r"keys must be in \[0, 2\*\*52\)"):
        keys_to_uniforms([-1])
    with pytest.raises(TypeError, match="keys must be an array of integers: "):
        keys_to_uniforms([[1], [2, 3]])


# --- claim amounts --------------------------------------------------------------------------

AMOUNT_MU0 = np.resize(np.array([800.0, 2_000.0, 5_000.0, 1.0, 1e6]), N)
SEVERITY = {"family": "lognormal", "tail_prob": 0.05, "tail_alpha": 2.5}


def _amounts(
    seed: int,
    phi: float,
    rho: float,
    m: int = N,
    *,
    family: str = "lognormal",
    tail_prob: float = 0.05,
    tail_alpha: float = 2.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = sample_claim_counts(seed, LAM[:m], EXPOSURE[:m] * 4.0, frailty_var=phi)
    policy, amount = sample_claim_amounts(
        seed,
        AMOUNT_MU0[:m],
        counts,
        sample_frailty(seed, m, phi),
        family=family,
        tail_prob=tail_prob,
        tail_alpha=tail_alpha,
        freq_sev_dependence=rho,
        frailty_var=phi,
    )
    return counts, policy, amount


@pytest.mark.parametrize(
    ("family", "p", "alpha", "phi", "rho"),
    [
        ("gamma", 0.0, 2.5, 0.0, 0.0),
        ("lognormal", 0.05, 2.5, 0.3, 0.5),
        ("gamma", 0.05, 2.2, 0.3, -0.5),
        ("lognormal", 0.5, 1.1, 2.0, -0.2),
        ("gamma", 0.01, 20.0, 1e-320, 1.0),
    ],
)
def test_amounts_are_the_documented_function_of_the_stream(
    family: str, p: float, alpha: float, phi: float, rho: float
) -> None:
    counts, policy, amount = _amounts(4, phi, rho, family=family, tail_prob=p, tail_alpha=alpha)
    np.testing.assert_array_equal(policy, np.repeat(np.arange(N), counts))
    assert policy.dtype == np.int64
    assert amount.dtype == np.float64
    assert amount.shape == (int(counts.sum()),)
    keys = sample_stream(4, "amounts").integers(0, 2**52, amount.size)
    expected = AMOUNT_MU0[policy] * claim_size(keys_to_uniforms(keys), family, p, alpha)
    theta = sample_frailty(4, N, phi)
    if theta is not None and rho != 0.0:
        # np.power as documented: with numpy 2.1, `** 0.5` is computed by sqrt instead.
        expected = expected * (np.power(theta[policy], rho) / theta_moment(phi, rho))
    np.testing.assert_array_equal(amount, expected)
    assert bool(((amount > 0) & np.isfinite(amount)).all())


@pytest.mark.parametrize(("phi", "rho"), [(0.0, 0.0), (0.3, 0.5), (2.0, -0.2)])
def test_amounts_are_prefix_stable_and_deterministic(phi: float, rho: float) -> None:
    counts, policy, amount = _amounts(9, phi, rho)
    _, again_policy, again = _amounts(9, phi, rho)
    np.testing.assert_array_equal(again_policy, policy)
    np.testing.assert_array_equal(again, amount)
    for m in (0, 1, 17, 1_000):
        _, first_policy, first = _amounts(9, phi, rho, m)
        rows = int(counts[:m].sum())
        np.testing.assert_array_equal(first_policy, policy[:rows])
        np.testing.assert_array_equal(first, amount[:rows])
    _, _, other = _amounts(10, phi, rho)
    assert other.size != amount.size or not np.array_equal(other, amount)


def test_amounts_use_only_the_amounts_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    counts = sample_claim_counts(2, LAM, EXPOSURE, frailty_var=0.3)
    theta = sample_frailty(2, N, 0.3)
    roots: list[tuple[Any, ...]] = []

    def spy(seed: int, root: str, *sub: str) -> np.random.Generator:
        roots.append((root, *sub))
        return sample_stream(seed, root, *sub)

    monkeypatch.setattr(claims_module, "sample_stream", spy)
    sample_claim_amounts(
        2, AMOUNT_MU0, counts, theta, **SEVERITY, freq_sev_dependence=0.5, frailty_var=0.3
    )
    assert roots == [("amounts",)]


def test_amounts_without_dependence_ignore_the_frailty() -> None:
    counts = sample_claim_counts(3, LAM, EXPOSURE, frailty_var=0.3)
    theta = sample_frailty(3, N, 0.3)
    _, with_theta = sample_claim_amounts(
        3, AMOUNT_MU0, counts, theta, **SEVERITY, freq_sev_dependence=0.0, frailty_var=0.3
    )
    _, without = sample_claim_amounts(
        3, AMOUNT_MU0, counts, None, **SEVERITY, freq_sev_dependence=0.0, frailty_var=0.3
    )
    np.testing.assert_array_equal(with_theta, without)
    # With phi = 0, rho has no effect (g = 1 exactly).
    results = [
        sample_claim_amounts(
            3, AMOUNT_MU0, counts, None, **SEVERITY, freq_sev_dependence=rho, frailty_var=0.0
        )[1]
        for rho in (-1.0, 0.0, 1.0)
    ]
    np.testing.assert_array_equal(results[0], results[1])
    np.testing.assert_array_equal(results[2], results[1])


def test_no_claims_give_empty_arrays() -> None:
    for mu0, counts in ((AMOUNT_MU0[:5], np.zeros(5, dtype=np.int64)), ([], [])):
        policy, amount = sample_claim_amounts(
            0, mu0, counts, None, **SEVERITY, freq_sev_dependence=0.0, frailty_var=0.0
        )
        assert policy.dtype == np.int64
        assert amount.dtype == np.float64
        assert policy.shape == amount.shape == (0,)
    policy, amount = sample_claim_amounts(
        0, [1.0], np.array([3], dtype=np.uint8), [0.5], **SEVERITY, freq_sev_dependence=1.0,
        frailty_var=0.3,
    )  # fmt: skip
    assert policy.tolist() == [0, 0, 0]


def test_tail_share_of_claims_is_tail_prob() -> None:
    # With p = 0.05 a claim is in the tail iff amount / mu0 >= x_m / m, which has
    # probability p: the share of M claims has sd sqrt(p (1 - p) / M), and |z| < 4.
    m = 200_000
    p, alpha = 0.05, 2.5
    _, amount = sample_claim_amounts(
        11, np.full(m, 2.0), np.ones(m, dtype=np.int64), None, family="gamma",
        tail_prob=p, tail_alpha=alpha, freq_sev_dependence=0.0, frailty_var=0.0,
    )  # fmt: skip
    x_m = tail_threshold("gamma", p)
    assert x_m is not None
    share = float(np.mean(amount / 2.0 >= x_m / tail_normaliser("gamma", p, alpha)))
    assert abs(share - p) < 4.0 * math.sqrt(p * (1 - p) / m)


@pytest.mark.parametrize(
    ("family", "p", "alpha", "phi", "rho"),
    [
        ("gamma", 0.0, 2.5, 0.0, 0.0),
        ("gamma", 0.0, 2.5, 0.3, 0.0),
        ("lognormal", 0.05, 2.5, 0.3, 0.5),
        ("gamma", 0.05, 2.2, 0.3, -0.5),
        ("lognormal", 0.5, 20.0, 2.0, 1.0),
        ("gamma", 0.01, 3.0, 2.0, -0.2),
        ("lognormal", 0.0, 2.5, 10.0, -0.04),
    ],
)
def test_claim_weighted_mean_amount_is_mu_true(
    family: str, p: float, alpha: float, phi: float, rho: float
) -> None:
    # sum(amount) / sum(N) estimates sum(e lambda mu0) (1 + rho phi) / sum(e lambda) (spec
    # §10.4). Policies are independent, so by the delta method the ratio has standard error
    # sqrt(sum_i (S_i - R N_i)^2) / sum(N), with S_i the total amount of policy i
    # (clustered by policy, as its claims share Theta; conservative, since the policies'
    # means differ). |error| < 4 standard errors: a false alarm has probability 6e-5 per
    # setting under the normal approximation (finite variance: alpha > 2, rho > -1/(2 phi)),
    # and the standard error is required to be below 2.5 % of the target, so the test has
    # power against an error of a few per cent in theta_moment, the tail normaliser or the
    # dependence factor (the normaliser is checked exactly by the grid tests above).
    #
    # No setting with alpha < 2: there the claims of a sample this size behave as a Pareto
    # sample of index alpha (the variance over the keys is finite, but it comes from keys of
    # probability near 2**-52), the central limit theorem does not apply, and the ratio
    # (estimate - target) / standard error has a skewed, heavier-tailed limit (a sample
    # without its share of large claims has a low mean and a small standard error). Measured
    # on sample seeds 5000-5299 and 10000-11999 with this design (p = 0.05, both bodies): at
    # alpha = 1.5 the ratio exceeds 4 in absolute value in 1.3-2.3 % of seeds (mean -0.8,
    # sd 1.34) and the standard error exceeds 2.5 % of the target in 37 %; at alpha = 1.9
    # the ratio has mean -0.26, exceeds 3.5 in 0.25 % of seeds (0.05 % for a normal ratio),
    # and the standard error exceeds 2.5 % of the target in 5.5 % of seeds. So
    # the 4-standard-error rule has neither its false-alarm rate nor its power there, and the
    # bias the grid normaliser removes (below 2e-3 for alpha >= 1.2) is far below the
    # sampling noise, which shrinks only like n^(1/alpha - 1).
    n = 300_000
    group = np.arange(n) % 4
    mu0 = np.array([400.0, 2_000.0, 1_000.0, 9_000.0])[group]
    lam = np.array([0.4, 0.1, 0.8, 0.2])[group]
    exposure = np.resize(np.array([1.0, 0.5, 0.75, 0.25, 1.0]), n)
    seed = 2026
    counts = sample_claim_counts(seed, lam, exposure, frailty_var=phi)
    theta = sample_frailty(seed, n, phi)
    policy, amount = sample_claim_amounts(
        seed, mu0, counts, theta, family=family, tail_prob=p, tail_alpha=alpha,
        freq_sev_dependence=rho, frailty_var=phi,
    )  # fmt: skip
    expected = exposure * lam
    target = float(np.sum(expected * mu0)) * dependence_factor(phi, rho) / float(expected.sum())
    total_claims = float(counts.sum())
    estimate = float(amount.sum()) / total_claims
    per_policy = np.bincount(policy, weights=amount, minlength=n)
    standard_error = math.sqrt(float(np.sum((per_policy - estimate * counts) ** 2))) / total_claims
    assert standard_error < 0.025 * target
    assert abs(estimate - target) < 4.0 * standard_error, (estimate, target, standard_error)


def test_non_finite_or_zero_amounts_raise() -> None:
    # Theta = 0 cannot give a claim, but if it is passed with one, Theta^rho is 0 or inf.
    for rho in (-0.5, 0.5):
        with pytest.raises(ValueError, match="1 of 2 claim amounts are not finite and strictly"):
            sample_claim_amounts(
                0, [1.0, 1.0], [1, 1], [1.0, 0.0], **SEVERITY, freq_sev_dependence=rho,
                frailty_var=0.3,
            )  # fmt: skip
    with pytest.raises(ValueError, match="claim amounts are not finite"):
        sample_claim_amounts(
            0, [1.7e308], [50], None, **SEVERITY, freq_sev_dependence=0.0, frailty_var=0.0
        )


def test_amount_validation() -> None:
    counts = [1, 0, 2]
    mu0 = [1.0, 2.0, 3.0]
    good: dict[str, Any] = {
        **SEVERITY,
        "freq_sev_dependence": 0.5,
        "frailty_var": 0.3,
    }
    theta = [1.0, 0.5, 2.0]
    sample_claim_amounts(0, mu0, counts, theta, **good)
    with pytest.raises(ValueError, match="theta is required when frailty_var > 0 and"):
        sample_claim_amounts(0, mu0, counts, None, **good)
    with pytest.raises(ValueError, match="theta must be None when frailty_var is 0"):
        sample_claim_amounts(0, mu0, counts, theta, **{**good, "frailty_var": 0.0})
    with pytest.raises(ValueError, match="theta has length 2 but mu0 has length 3"):
        sample_claim_amounts(0, mu0, counts, theta[:2], **good)
    with pytest.raises(ValueError, match="theta must be finite and >= 0"):
        sample_claim_amounts(0, mu0, counts, [1.0, -1.0, 1.0], **good)
    with pytest.raises(ValueError, match="theta must be finite and >= 0"):
        sample_claim_amounts(0, mu0, counts, [1.0, math.inf, 1.0], **good)
    with pytest.raises(TypeError, match="theta must be an array of real numbers"):
        sample_claim_amounts(0, mu0, counts, ["a", "b", "c"], **good)
    with pytest.raises(ValueError, match="mu0 must be finite and strictly positive: 1 of 3"):
        sample_claim_amounts(0, [1.0, 0.0, 3.0], counts, theta, **good)
    with pytest.raises(ValueError, match=r"mu0 must be one-dimensional, got shape \(3, 1\)"):
        sample_claim_amounts(0, np.array(mu0)[:, None], counts, theta, **good)
    with pytest.raises(TypeError, match="claim_count must be an array of integers, got dtype"):
        sample_claim_amounts(0, mu0, [1.0, 0.0, 2.0], theta, **good)
    with pytest.raises(TypeError, match="claim_count must be an array of integers, got dtype"):
        sample_claim_amounts(0, mu0, [True, False, True], theta, **good)
    with pytest.raises(ValueError, match="claim_count must be non-negative int64 values, got -1"):
        sample_claim_amounts(0, mu0, [1, -1, 2], theta, **good)
    with pytest.raises(ValueError, match="claim_count has length 2 but mu0 has length 3"):
        sample_claim_amounts(0, mu0, counts[:2], theta, **good)
    with pytest.raises(ValueError, match="claim_count must be one-dimensional"):
        sample_claim_amounts(0, mu0, [counts], theta, **good)
    with pytest.raises(TypeError, match="claim_count must be an array of integers: "):
        sample_claim_amounts(0, mu0, [[1], [0, 2]], theta, **good)
    with pytest.raises(ValueError, match=r"freq_sev_dependence must be > -1 / frailty_var"):
        sample_claim_amounts(0, mu0, counts, theta, **{**good, "freq_sev_dependence": -4.0})
    with pytest.raises(TypeError, match="freq_sev_dependence must be a real number"):
        sample_claim_amounts(0, mu0, counts, theta, **{**good, "freq_sev_dependence": None})
    with pytest.raises(ValueError, match="frailty_var must be finite and >= 0"):
        sample_claim_amounts(0, mu0, counts, theta, **{**good, "frailty_var": -1.0})
    with pytest.raises(ValueError, match="family must be 'gamma' or 'lognormal'"):
        sample_claim_amounts(0, mu0, counts, theta, **{**good, "family": "pareto"})
    with pytest.raises(ValueError, match=r"tail_prob must be in \[0, 0.5\]"):
        sample_claim_amounts(0, mu0, counts, theta, **{**good, "tail_prob": 0.6})
    with pytest.raises(ValueError, match="tail_alpha must be finite and > 1"):
        sample_claim_amounts(0, mu0, counts, theta, **{**good, "tail_alpha": 1.0})
    with pytest.raises(ValueError, match="seed must be in"):
        sample_claim_amounts(-1, mu0, counts, theta, **good)
    with pytest.raises(TypeError, match="seed must be an int"):
        sample_claim_amounts(0.0, mu0, counts, theta, **good)  # type: ignore[arg-type]


@settings(max_examples=40)
@given(
    seed=st.integers(0, 2**128 - 1),
    n=st.integers(0, 30),
    family=st.sampled_from(SEVERITY_FAMILIES),
    p=st.sampled_from([0.0, 5e-324, 1e-12, 0.5]) | st.floats(0.0, 0.5),
    alpha=st.sampled_from([1.0 + 2.0**-52, 20.0]) | st.floats(1.01, 20.0),
    phi=st.sampled_from([0.0, 5e-324, 10.0]) | st.floats(0.0, 10.0),
    rho_share=st.floats(-1.0, 1.0),
    log_mu0=st.floats(-20.0, 20.0),
)
def test_amounts_are_valid_for_any_seed_and_knobs(
    seed: int,
    n: int,
    family: str,
    p: float,
    alpha: float,
    phi: float,
    rho_share: float,
    log_mu0: float,
) -> None:
    # Any knob setting of §10.1: rho in [-1, 1] with rho > -1 / (2 phi).
    rho = rho_share if phi == 0.0 else max(rho_share, -0.999 / (2.0 * phi))
    mu0 = np.full(n, math.exp(log_mu0))
    counts = sample_claim_counts(seed, np.full(n, 0.5), np.ones(n), frailty_var=phi)
    theta = sample_frailty(seed, n, phi)
    with np.errstate(all="raise"):
        policy, amount = sample_claim_amounts(
            seed, mu0, counts, theta, family=family, tail_prob=p, tail_alpha=alpha,
            freq_sev_dependence=rho, frailty_var=phi,
        )  # fmt: skip
    assert policy.shape == amount.shape == (int(counts.sum()),)
    assert bool((np.isfinite(amount) & (amount > 0)).all())
