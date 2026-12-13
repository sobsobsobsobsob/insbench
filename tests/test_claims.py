"""Tests of insbench.claims: frailty and the Poisson draw (spec §5.5)."""

import math
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import insbench.claims as claims_module
from insbench.claims import MAX_EXPECTED_CLAIMS, MIN_FRAILTY_VAR, sample_claim_counts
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
