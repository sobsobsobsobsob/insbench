"""Metrics and the Report object (spec §8.1-8.3, §8.5 and §10.7, D-017, D-019).

Reference values come from independent implementations: 60-digit decimal
arithmetic for the Poisson deviance and 50-digit arithmetic for the Tweedie
deviance, exact rational arithmetic for the Gini coefficient and the calibration
deciles, and simulation for the Bregman identity of every target.
"""

import dataclasses
import json
import math
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import partial

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from insbench import metrics
from insbench.metrics import (
    Calibration,
    Report,
    best_constant,
    calibration,
    evaluate,
    excess_deviance,
    gini,
    observed_deviance,
    poisson_deviance,
    score,
    tweedie_deviance,
)
from insbench.rng import sample_stream

# --- helpers -------------------------------------------------------------------------


def stream(name: str, seed: int = 0) -> np.random.Generator:
    """Deterministic generator for test data."""
    return sample_stream(seed, "features", name)


def make_data(n: int, *, seed: int = 0, sd: float = 0.6, frailty: float = 0.3):
    """A portfolio like the generator's: log-normal lambda, exposure in days, mixed Poisson."""
    g = stream("metrics_data", seed)
    lam = 0.1 * np.exp(sd * g.standard_normal(n) - sd**2 / 2)
    partial = 1 + np.minimum(363, np.floor(364 * g.beta(0.9, 1.3, n)))
    e = np.where(g.random(n) < 0.25, 365, partial) / 365
    counts = g.poisson(e * lam * g.gamma(1 / frailty, frailty, n))
    return lam, e, counts


def noisy(lam: np.ndarray, sd: float, seed: int = 0) -> np.ndarray:
    """A prediction that misses the truth by log-normal noise."""
    return lam * np.exp(sd * stream("metrics_noise", seed).standard_normal(lam.size))


def exact_deviance(y: float, mu: float) -> Decimal:
    """Unit Poisson deviance of two float64 numbers in 60-digit arithmetic."""
    with localcontext() as context:
        context.prec = 60
        y_, mu_ = Decimal(float(y)), Decimal(float(mu))
        if y_ == 0:
            return 2 * mu_
        if y_ == mu_:
            return Decimal(0)
        return 2 * (y_ * (y_ / mu_).ln() - y_ + mu_)


def relative_errors(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    got = poisson_deviance(y, mu)
    errors = []
    for value, a, b in zip(got.tolist(), y.tolist(), mu.tolist(), strict=True):
        reference = exact_deviance(a, b)
        if reference == 0:
            errors.append(0.0 if value == 0.0 else math.inf)
        else:
            errors.append(abs(float((Decimal(value) - reference) / reference)))
    return np.array(errors)


def gini_reference(ranking, lam, e) -> float:
    """Gini by the definition of spec §8.3 in exact rational arithmetic.

    Policies sorted by decreasing score, ties merged into one segment, twice the
    area between the concentration curve and the diagonal.
    """
    groups: dict[float, tuple[Fraction, Fraction]] = {}
    for s, rate, weight in zip(ranking, lam, e, strict=True):
        w, c = groups.get(float(s), (Fraction(0), Fraction(0)))
        groups[float(s)] = (
            w + Fraction(float(weight)),
            c + Fraction(float(weight)) * Fraction(float(rate)),
        )
    total_w = sum(w for w, _ in groups.values())
    total_c = sum(c for _, c in groups.values())
    x = y = area = Fraction(0)
    for s in sorted(groups, reverse=True):
        w, c = groups[s]
        x_next, y_next = x + w / total_w, y + c / total_c
        area += (x_next - x) * (y + y_next) / 2
        x, y = x_next, y_next
    return float(2 * area - 1)


def calibration_reference(pred, lam, e):
    """Deciles and ratios by the definition, policy by policy, in exact arithmetic.

    Returns (ratios, exposure shares, smallest distance of a policy from a decile
    edge as a share of the exposure).
    """
    pred = [float(p) for p in pred]
    weight = [Fraction(float(w)) for w in e]
    expected = [w * Fraction(float(rate)) for w, rate in zip(weight, lam, strict=True)]
    predicted = [w * Fraction(p) for w, p in zip(weight, pred, strict=True)]
    total = sum(weight)
    tolerance = Fraction(metrics._EDGE_TOLERANCE)
    deciles = []
    margin = Fraction(1)
    for p in pred:
        below = sum((w for q, w in zip(pred, weight, strict=True) if q < p), Fraction(0)) / total
        edges = [Fraction(k, 10) - tolerance for k in range(1, 10)]
        deciles.append(sum(edge <= below for edge in edges))
        margin = min(margin, *(abs(below - edge) for edge in edges))
    ratios, shares = [math.nan] * 10, [0.0] * 10
    for d in range(10):
        members = [i for i, decile in enumerate(deciles) if decile == d]
        if members:
            ratios[d] = float(
                sum(predicted[i] for i in members) / sum(expected[i] for i in members)
            )
            shares[d] = float(sum(weight[i] for i in members) / total)
    return ratios, shares, float(margin)


def same(a, b, *, rel=1e-12):
    """Compare sequences that may hold NaN in matching positions."""
    return np.allclose(
        np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=rel, atol=0.0, equal_nan=True
    )


rates = st.floats(min_value=1e-3, max_value=5.0, allow_nan=False, allow_infinity=False)
few_rates = st.sampled_from([0.05, 0.1, 0.2])  # produce ties
exposures = st.integers(1, 365).map(lambda days: days / 365)
counts_ = st.integers(0, 5)


@st.composite
def portfolios(draw, min_size: int = 1, max_size: int = 30):
    """(pred, lambda, exposure, counts) as float arrays; ties are likely."""
    rows = draw(
        st.lists(
            st.tuples(rates | few_rates, rates | few_rates, exposures, counts_),
            min_size=min_size,
            max_size=max_size,
        )
    )
    pred, lam, e, counts = (np.array(column) for column in zip(*rows, strict=True))
    return pred.astype(float), lam.astype(float), e.astype(float), counts.astype(np.int64)


# --- Poisson deviance ----------------------------------------------------------------


def test_deviance_matches_the_definition():
    y = np.array([0.0, 1.0, 2.0, 7.0, 0.3, 4.0])
    mu = np.array([0.4, 0.2, 5.0, 7.0, 0.9, 0.05])
    expected = [
        2 * 0.4,
        *(2 * (a * math.log(a / b) - a + b) for a, b in zip(y[1:], mu[1:], strict=True)),
    ]
    assert poisson_deviance(y, mu) == pytest.approx(expected, rel=1e-13)


def test_deviance_of_a_zero_count_is_twice_the_mean():
    mu = np.array([1e-300, 1e-9, 0.05, 1.0, 37.5, 1e200])
    assert (poisson_deviance(0.0, mu) == 2 * mu).all()
    assert (poisson_deviance(np.zeros(6), mu) == 2 * mu).all()


def test_deviance_is_exactly_zero_at_the_mean_and_positive_next_to_it():
    y = np.array([5e-324, 1e-300, 1e-9, 0.1, 1.0, 3.0, 1e15, 1e300])
    assert (poisson_deviance(y, y) == 0.0).all()
    y = np.array([1e-9, 0.1, 1.0, 3.0, 1e15])
    assert (poisson_deviance(y, np.nextafter(y, np.inf)) > 0.0).all()
    assert (poisson_deviance(y, np.nextafter(y, 0.0)) > 0.0).all()


@pytest.mark.parametrize("y", [0.0731, 1.0, 3.0, 123.456, 1e-6])
def test_deviance_keeps_full_accuracy_when_the_mean_is_close(y):
    # The textbook formula loses all digits here; see the next test.
    offsets = np.array(
        [s * m * 10.0**-k for k in range(1, 17) for m in (1.0, 2.7, 6.1) for s in (1, -1)]
    )
    mu = y * (1.0 + offsets)
    assert relative_errors(np.full(mu.size, y), mu).max() < 5e-15


def test_textbook_formula_would_fail_where_ours_does_not():
    y, mu = 0.1, 0.1 * (1 + 1e-9)
    textbook = 2 * (y * math.log(y / mu) - y + mu)
    reference = float(exact_deviance(y, mu))
    assert abs(textbook - reference) / reference > 1e-3
    assert float(poisson_deviance(y, mu)) == pytest.approx(reference, rel=5e-15)


@pytest.mark.parametrize(
    ("low", "high"),
    [(math.log(0.6), math.log(1.6)), (-3.0, 3.0), (-50.0, 50.0), (-700.0, 700.0)],
    ids=["around the switch", "moderate", "wide", "whole float range"],
)
def test_deviance_is_accurate_for_every_ratio(low, high):
    g = stream("deviance_scan")
    y = np.exp(g.uniform(math.log(1e-4), math.log(50.0), 3000))
    mu = y * np.exp(g.uniform(low, high, 3000))
    assert relative_errors(y, mu).max() < 5e-15


@pytest.mark.parametrize("ratio", [2 / 3, 1.5, np.nextafter(2 / 3, 0), np.nextafter(1.5, 2)])
def test_deviance_is_accurate_on_both_sides_of_the_switch(ratio):
    y = np.array([0.01, 0.1, 1.0, 3.0, 250.0])
    assert relative_errors(y, y * ratio).max() < 5e-15


def test_deviance_survives_a_quotient_that_under_or_overflows():
    y = np.array([1e200, 1e150, 5.0, 0.3, 3.0, 1e-200, 2.0])
    mu = np.array([1e-200, 1e-300, 1e-320, 1e-310, 5e-324, 1e200, 8e307])
    with np.errstate(all="raise"):
        got = poisson_deviance(y, mu)
    assert np.isfinite(got).all()
    assert relative_errors(y, mu).max() < 5e-15


def test_deviance_broadcasts_and_accepts_scalars_and_lists():
    assert poisson_deviance(np.arange(3.0)[:, None], np.array([0.5, 1.0, 2.0, 4.0])).shape == (3, 4)
    assert float(poisson_deviance(2, 1)) == pytest.approx(2 * (2 * math.log(2) - 1))
    assert poisson_deviance([0, 1], [1, 1]).tolist() == [2.0, 0.0]
    assert poisson_deviance(np.array([1, 2], dtype=np.int32), np.float32(1.0)).dtype == np.float64


@given(
    y=st.floats(min_value=0.0, max_value=1e150, allow_nan=False),
    mu=st.floats(min_value=1e-150, max_value=1e150, allow_nan=False),
)
def test_deviance_is_never_negative_and_zero_only_at_the_mean(y, mu):
    with np.errstate(all="raise"):
        d = float(poisson_deviance(y, mu))
    assert math.isfinite(d)
    assert d >= 0.0
    assert (d == 0.0) == (y == mu)


@given(
    y=st.floats(min_value=1e-6, max_value=1e6),
    ratio=st.floats(min_value=1e-3, max_value=1e3),
    scale=st.sampled_from([0.5, 4.0, 1024.0]),
)
def test_deviance_is_homogeneous_of_degree_one(y, ratio, scale):
    # d(c y, c mu) = c d(y, mu); exact for powers of two.
    mu = y * ratio
    assert float(poisson_deviance(scale * y, scale * mu)) == scale * float(poisson_deviance(y, mu))


# --- excess deviance -----------------------------------------------------------------


def test_excess_of_the_oracle_is_exactly_zero():
    lam, e, _ = make_data(5000)
    assert excess_deviance(lam, lam, e) == 0.0
    assert excess_deviance(lam.copy(), lam, e) == 0.0


def test_excess_matches_the_definition():
    lam, e, _ = make_data(400)
    pred = noisy(lam, 0.4)
    terms = [
        2 * w * (rate * math.log(rate / p) - rate + p)
        for p, rate, w in zip(pred.tolist(), lam.tolist(), e.tolist(), strict=True)
    ]
    assert excess_deviance(pred, lam, e) == pytest.approx(
        math.fsum(terms) / math.fsum(e.tolist()), rel=1e-12
    )


def test_excess_is_positive_for_the_smallest_possible_error():
    lam, e, _ = make_data(50)
    pred = lam.copy()
    pred[17] = np.nextafter(pred[17], np.inf)
    assert excess_deviance(pred, lam, e) > 0.0


def test_excess_has_no_cancellation_for_a_nearly_perfect_prediction():
    lam, e, _ = make_data(200)
    pred = lam * (1 + 1e-9 * stream("tiny_error").standard_normal(lam.size))
    with localcontext() as context:
        context.prec = 60
        total = sum(
            Decimal(w) * exact_deviance(rate, p)
            for p, rate, w in zip(pred.tolist(), lam.tolist(), e.tolist(), strict=True)
        )
        reference = float(total / sum(Decimal(w) for w in e.tolist()))
    assert reference < 1e-18
    assert excess_deviance(pred, lam, e) == pytest.approx(reference, rel=1e-13)


@given(portfolios())
def test_excess_is_never_negative(data):
    pred, lam, e, _ = data
    excess = excess_deviance(pred, lam, e)
    assert excess >= 0.0
    assert (excess == 0.0) == bool((pred == lam).all())


def test_excess_is_the_exposure_weighted_mean_over_parts():
    lam, e, _ = make_data(1000)
    pred = noisy(lam, 0.3)
    left, right = slice(0, 400), slice(400, None)
    parts = (
        e[left].sum() * excess_deviance(pred[left], lam[left], e[left])
        + e[right].sum() * excess_deviance(pred[right], lam[right], e[right])
    ) / e.sum()
    assert excess_deviance(pred, lam, e) == pytest.approx(parts, rel=1e-12)


def test_excess_does_not_depend_on_the_unit_of_exposure():
    lam, e, _ = make_data(1000)
    pred = noisy(lam, 0.3)
    assert excess_deviance(pred, lam, 4.0 * e) == excess_deviance(pred, lam, e)


# --- best constant and Score ---------------------------------------------------------


def test_best_constant_is_the_exposure_weighted_mean():
    lam, e, _ = make_data(1000)
    expected = math.fsum((lam * e).tolist()) / math.fsum(e.tolist())
    assert best_constant(lam, e) == pytest.approx(expected, rel=1e-14)
    assert lam.min() < best_constant(lam, e) < lam.max()


@pytest.mark.parametrize("value", [0.1, 0.07, 1 / 3, 1e-5, 2.5])
@pytest.mark.parametrize("n", [1, 2, 3, 7, 1000])
def test_best_constant_of_a_constant_truth_is_exactly_that_constant(value, n):
    e = make_data(n)[1]
    lam = np.full(n, value)
    assert best_constant(lam, e) == value
    assert excess_deviance(np.full(n, best_constant(lam, e)), lam, e) == 0.0


@pytest.mark.parametrize("step", [1e-6, 1e-4, 1e-2, 0.3])
def test_best_constant_minimises_the_excess_over_constants(step):
    lam, e, _ = make_data(2000)
    c = best_constant(lam, e)
    at_minimum = excess_deviance(np.full(lam.size, c), lam, e)
    for factor in (1 - step, 1 + step):
        assert excess_deviance(np.full(lam.size, c * factor), lam, e) > at_minimum


@given(data=portfolios(), c=st.floats(min_value=1e-4, max_value=50.0))
def test_no_constant_beats_the_best_constant(data, c):
    _, lam, e, _ = data
    n = lam.size
    best = excess_deviance(np.full(n, best_constant(lam, e)), lam, e)
    other = excess_deviance(np.full(n, c), lam, e)
    assert other >= best - 1e-12 * (1.0 + best)  # rounding only


@given(data=portfolios(), c=st.floats(min_value=1e-3, max_value=10.0))
def test_excess_of_a_constant_is_the_minimum_plus_a_unit_deviance(data, c):
    # Excess(c) = Excess(c*) + d(c*, c): the first-order condition of spec §8.2 in exact form.
    _, lam, e, _ = data
    n = lam.size
    c_star = best_constant(lam, e)
    lhs = excess_deviance(np.full(n, c), lam, e)
    rhs = excess_deviance(np.full(n, c_star), lam, e) + float(poisson_deviance(c_star, c))
    assert lhs == pytest.approx(rhs, rel=1e-9, abs=1e-13)


def test_score_is_one_for_the_oracle_and_zero_for_the_best_constant():
    lam, e, _ = make_data(3000)
    assert score(lam, lam, e) == 1.0
    assert score(np.full(lam.size, best_constant(lam, e)), lam, e) == 0.0


def test_score_is_one_minus_the_ratio_of_excesses():
    lam, e, _ = make_data(3000)
    pred = noisy(lam, 0.2)
    reference = excess_deviance(np.full(lam.size, best_constant(lam, e)), lam, e)
    assert score(pred, lam, e) == 1.0 - excess_deviance(pred, lam, e) / reference
    assert 0.0 < score(pred, lam, e) < 1.0


def test_score_is_negative_for_a_constant_fitted_elsewhere():
    # The Null baseline is fitted on train and evaluated on test (D-017).
    lam, e, _ = make_data(4000)
    train, test = slice(0, 3000), slice(3000, None)
    null = np.full(1000, best_constant(lam[train], e[train]))
    assert -0.05 < score(null, lam[test], e[test]) < 0.0


@given(portfolios())
def test_score_never_exceeds_one(data):
    pred, lam, e, _ = data
    value = score(pred, lam, e)
    if lam.min() == lam.max():
        assert math.isnan(value)
    else:
        assert value <= 1.0


@pytest.mark.parametrize("n", [1, 5])
def test_score_is_undefined_for_a_constant_truth(n):
    e = make_data(n)[1]
    lam = np.full(n, 0.1)
    assert math.isnan(score(lam, lam, e))
    assert math.isnan(score(np.full(n, 0.2), lam, e))


# --- observed deviance and the Bregman identity --------------------------------------


def test_observed_deviance_matches_the_definition():
    lam, e, counts = make_data(500)
    pred = noisy(lam, 0.3)
    terms = [
        2 * ((k * math.log(k / (w * p)) if k else 0.0) - k + w * p)
        for p, w, k in zip(pred.tolist(), e.tolist(), counts.tolist(), strict=True)
    ]
    expected = math.fsum(terms) / math.fsum(e.tolist())
    assert observed_deviance(pred, counts, e) == pytest.approx(expected, rel=1e-12)


def poisson_counts(g, mean, sims):
    return g.poisson(mean, size=(sims, mean.size))


def gamma_mixed_counts(g, mean, sims):
    theta = g.gamma(1 / 0.5, 0.5, size=(sims, mean.size))  # mean 1, variance 0.5
    return g.poisson(mean * theta)


def two_point_counts(g, mean, sims):
    # Not Poisson at all: 0 or 3 claims, with the right mean.
    return 3 * (g.random((sims, mean.size)) < mean / 3)


COUNT_MODELS = {
    "poisson": poisson_counts,
    "gamma_mixed": gamma_mixed_counts,
    "two_point": two_point_counts,
}


def deviance_differences(pred, lam, e, counts):
    """Observed deviance of the model minus that of the oracle, one value per simulation."""
    model = poisson_deviance(counts, e * pred).sum(axis=1)
    oracle = poisson_deviance(counts, e * lam).sum(axis=1)
    return (model - oracle) / e.sum()


@pytest.mark.parametrize("model", COUNT_MODELS)
def test_bregman_identity_by_monte_carlo(model):
    # Spec §8.5: the mean observed-deviance difference over 1 000 simulated count
    # vectors converges to Excess, for any count distribution with mean e * lambda.
    sims = 1000
    lam, e, _ = make_data(2000, seed=1)
    pred = noisy(lam, 0.5, seed=1)
    counts = COUNT_MODELS[model](stream(f"bregman_{model}"), e * lam, sims)
    differences = deviance_differences(pred, lam, e, counts)
    excess = excess_deviance(pred, lam, e)
    standard_error = differences.std(ddof=1) / math.sqrt(sims)
    assert standard_error < 0.03 * excess  # the check below has power
    assert abs(differences.mean() - excess) < 4 * standard_error


@pytest.mark.slow
@pytest.mark.parametrize("model", COUNT_MODELS)
def test_bregman_identity_by_monte_carlo_large(model):
    sims, chunk = 1000, 50
    lam, e, _ = make_data(40_000, seed=2)
    pred = noisy(lam, 0.5, seed=2)
    g = stream(f"bregman_large_{model}")
    differences = np.concatenate(
        [
            deviance_differences(pred, lam, e, COUNT_MODELS[model](g, e * lam, chunk))
            for _ in range(sims // chunk)
        ]
    )
    excess = excess_deviance(pred, lam, e)
    standard_error = differences.std(ddof=1) / math.sqrt(sims)
    assert standard_error < 0.006 * excess
    assert abs(differences.mean() - excess) < 4 * standard_error


def test_oracle_has_the_smaller_observed_deviance_in_expectation_not_always():
    # Excess is about expectations: on one sample the model can look better than
    # the oracle, which is why the Report shows both observed deviances.
    lam, e, _ = make_data(300, seed=3)
    pred = noisy(lam, 0.05, seed=3)
    counts = stream("single_samples").poisson(e * lam, size=(200, lam.size))
    differences = deviance_differences(pred, lam, e, counts)
    assert (differences < 0).any()
    assert (differences > 0).any()


# --- Gini ----------------------------------------------------------------------------


def test_gini_of_two_policies_by_hand():
    # Riskier policy first: C(0.5) = 0.75, area 0.625, Gini 0.25.
    assert gini([0.3, 0.1], [0.3, 0.1], [1.0, 1.0]) == pytest.approx(0.25, rel=1e-15)
    assert gini([1.0, 2.0], [0.3, 0.1], [1.0, 1.0]) == pytest.approx(-0.25, rel=1e-15)
    # Exposure on the x-axis: the first policy holds 1/3 of it and 0.15 / 0.25 of the claims.
    assert gini([0.3, 0.1], [0.3, 0.1], [0.5, 1.0]) == pytest.approx(4 / 15, rel=1e-14)


def test_gini_matches_the_definition():
    lam, e, _ = make_data(60)
    pred = noisy(lam, 0.5)
    assert gini(pred, lam, e) == pytest.approx(gini_reference(pred, lam, e), rel=1e-12)
    assert gini(lam, lam, e) == pytest.approx(gini_reference(lam, lam, e), rel=1e-12)
    tied = np.round(pred, 1) + 0.05  # a few distinct values
    assert len(set(tied.tolist())) < 10
    assert gini(tied, lam, e) == pytest.approx(gini_reference(tied, lam, e), rel=1e-12)


@given(portfolios())
def test_gini_matches_the_definition_property(data):
    ranking, lam, e, _ = data
    assert gini(ranking, lam, e) == pytest.approx(
        gini_reference(ranking, lam, e), rel=1e-9, abs=1e-12
    )


def test_gini_of_a_constant_ranking_is_exactly_zero():
    lam, e, _ = make_data(5000)
    for constant in (0.1, 7.0, -3.0, 0.0, 1e300):
        assert gini(np.full(lam.size, constant), lam, e) == 0.0
    assert gini([0.0, -0.0, 0.0], [0.1, 0.2, 0.3], [1.0, 0.5, 0.2]) == 0.0


def test_gini_ties_do_not_depend_on_the_order_within_the_tie():
    # Without merging, a tied group would be ranked by row order.
    lam = np.array([0.05, 0.3, 0.1, 0.2])
    e = np.array([1.0, 0.5, 0.25, 1.0])
    ranking = np.array([1.0, 1.0, 1.0, 2.0])
    order = np.array([2, 0, 1, 3])
    assert gini(ranking, lam, e) == pytest.approx(
        gini(ranking[order], lam[order], e[order]), rel=1e-14
    )
    assert gini(ranking, lam, e) == pytest.approx(gini_reference(ranking, lam, e), rel=1e-14)


@pytest.mark.parametrize(
    "transform",
    [
        lambda lam: 2.0 * lam,
        lambda lam: lam**3,
        np.log,
        np.sqrt,
        lambda lam: -1.0 / lam,
        lambda lam: 1e6 * lam - 5.0,
        lambda lam: np.argsort(np.argsort(lam, kind="stable"), kind="stable").astype(float),
    ],
    ids=["double", "cube", "log", "sqrt", "minus_inverse", "affine", "rank"],
)
def test_gini_ratio_is_one_for_a_strictly_increasing_transform_of_the_truth(transform):
    lam, e, counts = make_data(2000)
    ranking = transform(lam)
    assert np.unique(ranking).size == np.unique(lam).size  # no ties created by rounding
    assert gini(ranking, lam, e) == gini(lam, lam, e)
    pred = ranking - ranking.min() + 1.0  # a valid prediction with the same order
    report = evaluate(pred, lambda_true=lam, exposure=e, claim_count=counts)
    assert report.gini == report.oracle_gini
    assert report.gini_ratio == 1.0


def test_gini_ratio_is_one_for_a_transform_that_keeps_the_ties_of_the_truth():
    _, e, counts = make_data(500)
    lam = stream("tied_truth").choice([0.05, 0.08, 0.1, 0.2], size=500)
    report = evaluate(3.0 * lam, lambda_true=lam, exposure=e, claim_count=counts)
    assert report.gini_ratio == 1.0
    assert report.oracle_gini == pytest.approx(gini_reference(lam, lam, e), rel=1e-11)


def test_gini_of_the_reversed_ranking_is_minus_the_oracle():
    lam, e, _ = make_data(2000)
    assert gini(-lam, lam, e) == pytest.approx(-gini(lam, lam, e), rel=1e-11)


@given(portfolios())
def test_no_ranking_beats_the_ranking_by_the_truth(data):
    ranking, lam, e, counts = data
    best = gini(lam, lam, e)
    value = gini(ranking, lam, e)
    assert -best - 1e-12 <= value <= best + 1e-12  # rounding only
    assert best >= 0.0
    report = evaluate(ranking, lambda_true=lam, exposure=e, claim_count=counts)
    if report.oracle_gini > 1e-3:
        assert report.gini_ratio <= 1.0 + 1e-9
    assert math.isnan(report.gini_ratio) == (lam.min() == lam.max())


def test_gini_is_invariant_to_row_order():
    lam, e, _ = make_data(3000)
    pred = np.round(noisy(lam, 0.4), 3)  # with ties
    order = stream("row_order").permutation(lam.size)
    assert gini(pred[order], lam[order], e[order]) == pytest.approx(gini(pred, lam, e), rel=1e-11)


def test_gini_is_invariant_to_splitting_policies():
    lam, e, _ = make_data(1000)
    pred = noisy(lam, 0.4)
    split = stream("split_rows").random(lam.size) < 0.3
    # Each chosen policy becomes two rows with half the exposure, same lambda and prediction.
    halves = (np.concatenate([x[~split], x[split], x[split]]) for x in (pred, lam))
    pred2, lam2 = halves
    e2 = np.concatenate([e[~split], e[split] / 2, e[split] / 2])
    assert e2.size > e.size
    assert gini(pred2, lam2, e2) == pytest.approx(gini(pred, lam, e), rel=1e-11)
    assert gini(lam2, lam2, e2) == pytest.approx(gini(lam, lam, e), rel=1e-11)


def test_gini_of_an_uninformative_ranking_is_near_zero():
    lam, e, _ = make_data(20_000)
    noise = stream("uninformative").random(lam.size)
    assert abs(gini(noise, lam, e)) < 0.02
    assert gini(lam, lam, e) > 0.3


# --- calibration ---------------------------------------------------------------------


def test_calibration_of_the_oracle_is_exactly_one_everywhere():
    lam, e, _ = make_data(5000)
    cal = calibration(lam, lam, e)
    assert cal.overall == 1.0
    assert cal.by_decile == (1.0,) * 10
    assert cal.max_abs_log_ratio == 0.0
    # A decile ends with the policy that crosses its edge: off by less than one policy.
    assert cal.exposure_share == pytest.approx([0.1] * 10, abs=e.max() / e.sum())
    assert sum(cal.exposure_share) == pytest.approx(1.0, rel=1e-14)


@pytest.mark.parametrize("c", [0.5, 1.3, 2.0, 1e-3, 77.7])
def test_scaling_the_prediction_scales_every_ratio(c):
    lam, e, _ = make_data(5000)
    pred = noisy(lam, 0.3)
    base, scaled = calibration(pred, lam, e), calibration(c * pred, lam, e)
    assert scaled.overall == pytest.approx(c * base.overall, rel=1e-13)
    assert scaled.by_decile == pytest.approx([c * r for r in base.by_decile], rel=1e-13)
    assert scaled.exposure_share == base.exposure_share
    oracle = calibration(c * lam, lam, e)
    assert oracle.by_decile == pytest.approx([c] * 10, rel=1e-13)
    assert oracle.max_abs_log_ratio == pytest.approx(abs(math.log(c)), rel=1e-12)


def test_calibration_matches_the_definition():
    lam, e, _ = make_data(150)
    for pred in (noisy(lam, 0.5), np.round(noisy(lam, 0.5), 2) + 0.01, np.full(150, 0.1)):
        ratios, shares, margin = calibration_reference(pred, lam, e)
        assert margin > 1e-9  # no policy sits on a decile edge
        cal = calibration(pred, lam, e)
        assert same(cal.by_decile, ratios)
        assert same(cal.exposure_share, shares)
        assert cal.overall == pytest.approx(float(np.sum(e * pred) / np.sum(e * lam)), rel=1e-13)
        assert cal.max_abs_log_ratio == pytest.approx(
            max(abs(math.log(r)) for r in ratios if not math.isnan(r)), rel=1e-12
        )


@given(portfolios())
def test_calibration_matches_the_definition_property(data):
    pred, lam, e, _ = data
    ratios, shares, margin = calibration_reference(pred, lam, e)
    assume(margin > 1e-12)  # exactly on an edge the float and the exact cumulative sums may differ
    cal = calibration(pred, lam, e)
    assert same(cal.by_decile, ratios, rel=1e-9)
    assert same(cal.exposure_share, shares, rel=1e-9)


@pytest.mark.parametrize("exposure", [1.0, 0.1, 100 / 365, 1 / 3, 0.7])
@pytest.mark.parametrize("n", [10, 100, 1230])
def test_equal_exposures_give_deciles_of_equal_size(exposure, n):
    # Cumulative sums of 0.1 or 1/3 are inexact; policies exactly on an edge must
    # still go to the upper decile.
    pred = stream("equal_exposures").permutation(n) + 1.0
    cal = calibration(pred, pred, np.full(n, exposure))
    assert cal.exposure_share == pytest.approx([0.1] * 10, rel=1e-12)


def test_deciles_follow_exposure_not_policy_counts():
    # Eleven policies; the one with the lowest prediction holds half of the exposure.
    pred = np.arange(1.0, 12.0)
    e = np.array([10.0, *([1.0] * 10)])
    cal = calibration(pred, pred, e)
    assert cal.exposure_share == pytest.approx(
        [0.5, 0, 0, 0, 0, 0.1, 0.1, 0.1, 0.1, 0.1], abs=1e-15
    )


def test_tied_predictions_share_a_decile():
    lam, e, _ = make_data(4000)
    pred = np.where(lam > np.median(lam), 0.13, 0.07)  # a stump: two distinct predictions
    cal = calibration(pred, lam, e)
    filled = [k for k, r in enumerate(cal.by_decile) if not math.isnan(r)]
    low_share = e[pred == 0.07].sum() / e.sum()
    assert filled == [0, int(10 * low_share)]
    assert cal.exposure_share[0] == pytest.approx(low_share, rel=1e-12)
    assert cal.by_decile[0] == pytest.approx(
        np.sum(e[pred == 0.07] * 0.07) / np.sum((e * lam)[pred == 0.07]), rel=1e-12
    )
    assert [cal.exposure_share[k] for k in range(10) if k not in filled] == [0.0] * 8


def test_constant_prediction_fills_only_the_first_decile():
    lam, e, _ = make_data(1000)
    cal = calibration(np.full(1000, 0.2), lam, e)
    assert cal.by_decile[0] == pytest.approx(cal.overall, rel=1e-13)
    assert all(math.isnan(r) for r in cal.by_decile[1:])
    assert cal.exposure_share == (1.0, *([0.0] * 9))
    assert cal.max_abs_log_ratio == pytest.approx(abs(math.log(cal.overall)), rel=1e-12)


def test_fewer_policies_than_deciles():
    cal = calibration([0.3, 0.1, 0.2], [0.1, 0.1, 0.4], [1.0, 1.0, 1.0])
    assert same(
        cal.by_decile, [1.0, math.nan, math.nan, 0.5, math.nan, math.nan, 3.0, *[math.nan] * 3]
    )
    assert cal.exposure_share == pytest.approx(
        [1 / 3, 0, 0, 1 / 3, 0, 0, 1 / 3, 0, 0, 0], abs=1e-15
    )
    assert cal.max_abs_log_ratio == pytest.approx(math.log(3.0))
    single = calibration([0.2], [0.1], [0.5])
    assert single.by_decile[0] == 2.0
    assert single.overall == 2.0
    assert single.exposure_share[0] == 1.0


def test_calibration_detects_a_miscalibrated_decile():
    lam, e, _ = make_data(20_000)
    top = lam >= np.quantile(lam, 0.95)
    pred = np.where(top, 1.5 * lam, lam)  # order kept, the riskiest 5 % over-predicted
    cal = calibration(pred, lam, e)
    assert cal.by_decile[:9] == (1.0,) * 9
    assert 1.2 < cal.by_decile[9] < 1.5
    assert cal.max_abs_log_ratio == pytest.approx(math.log(cal.by_decile[9]))
    assert 1.0 < cal.overall < cal.by_decile[9]


def test_calibration_is_invariant_to_row_order_and_to_splitting_policies():
    lam, e, _ = make_data(3000)
    pred = np.round(noisy(lam, 0.4), 3)
    base = calibration(pred, lam, e)
    order = stream("row_order").permutation(lam.size)
    permuted = calibration(pred[order], lam[order], e[order])
    split = stream("split_rows").random(lam.size) < 0.3
    pred2, lam2 = (np.concatenate([x[~split], x[split], x[split]]) for x in (pred, lam))
    e2 = np.concatenate([e[~split], e[split] / 2, e[split] / 2])
    halved = calibration(pred2, lam2, e2)
    for other in (permuted, halved):
        assert same(other.by_decile, base.by_decile, rel=1e-11)
        assert same(other.exposure_share, base.exposure_share, rel=1e-11)
        assert other.overall == pytest.approx(base.overall, rel=1e-13)


@given(portfolios())
def test_calibration_structure(data):
    pred, lam, e, _ = data
    cal = calibration(pred, lam, e)
    assert len(cal.by_decile) == len(cal.exposure_share) == 10
    assert sum(cal.exposure_share) == pytest.approx(1.0, rel=1e-12)
    filled = [not math.isnan(r) for r in cal.by_decile]
    assert filled[0]  # the smallest prediction is always in the first decile
    assert [share > 0.0 for share in cal.exposure_share] == filled
    assert sum(filled) <= len(set(pred.tolist()))
    ratios = [r for r in cal.by_decile if not math.isnan(r)]
    assert cal.max_abs_log_ratio == pytest.approx(
        max(abs(math.log(r)) for r in ratios), rel=1e-12, abs=1e-15
    )
    # The overall ratio is a weighted mean of the decile ratios.
    assert min(ratios) * (1 - 1e-12) <= cal.overall <= max(ratios) * (1 + 1e-12)


# --- evaluate: results ---------------------------------------------------------------


def test_evaluate_agrees_with_the_metric_functions():
    lam, e, counts = make_data(5000)
    pred = noisy(lam, 0.3)
    report = evaluate(pred, lambda_true=lam, exposure=e, claim_count=counts)
    c_star = best_constant(lam, e)
    assert report.excess == excess_deviance(pred, lam, e)
    assert report.best_constant == c_star
    assert report.best_constant_excess == excess_deviance(np.full(lam.size, c_star), lam, e)
    assert report.score == score(pred, lam, e)
    assert report.observed_deviance == observed_deviance(pred, counts, e)
    assert report.oracle_observed_deviance == observed_deviance(lam, counts, e)
    assert report.gini == gini(pred, lam, e)
    assert report.oracle_gini == gini(lam, lam, e)
    assert report.gini_ratio == report.gini / report.oracle_gini
    assert report.calibration == calibration(pred, lam, e)
    assert report.n_policies == 5000
    assert report.n_claims == int(counts.sum())
    assert report.total_exposure == pytest.approx(math.fsum(e.tolist()), rel=1e-14)
    assert isinstance(report.n_policies, int)
    assert isinstance(report.n_claims, int)
    assert all(type(getattr(report, f.name)) is float for f in dataclasses.fields(report)[:9])


def test_evaluate_the_oracle():
    lam, e, counts = make_data(5000)
    report = evaluate(lam, lambda_true=lam, exposure=e, claim_count=counts)
    assert report.excess == 0.0
    assert report.score == 1.0
    assert report.gini_ratio == 1.0
    assert report.observed_deviance == report.oracle_observed_deviance
    assert report.calibration.overall == 1.0
    assert report.calibration.max_abs_log_ratio == 0.0


def test_evaluate_the_best_constant():
    lam, e, counts = make_data(5000)
    c_star = best_constant(lam, e)
    report = evaluate(np.full(lam.size, c_star), lambda_true=lam, exposure=e, claim_count=counts)
    assert report.score == 0.0
    assert report.excess == report.best_constant_excess > 0.0
    assert report.gini == 0.0
    assert report.gini_ratio == 0.0
    assert report.calibration.overall == pytest.approx(1.0, rel=1e-14)
    # For log-normal lambda with log-sd s, Excess(c*) is about E[lambda] s**2 (spec §9).
    assert report.best_constant_excess == pytest.approx(0.1 * 0.36, rel=0.1)


def test_report_metrics_order_models_sensibly():
    lam, e, counts = make_data(20_000)
    good = evaluate(noisy(lam, 0.1), lambda_true=lam, exposure=e, claim_count=counts)
    poor = evaluate(noisy(lam, 0.5), lambda_true=lam, exposure=e, claim_count=counts)
    assert 1.0 > good.score > poor.score
    assert 0.0 < good.excess < poor.excess
    assert 1.0 > good.gini_ratio > poor.gini_ratio > 0.0
    assert good.oracle_gini == poor.oracle_gini
    assert good.oracle_observed_deviance == poor.oracle_observed_deviance
    assert good.observed_deviance < poor.observed_deviance


def test_a_truth_that_varies_only_in_the_last_bits_gives_no_infinity():
    # Nearly degenerate data: the yardsticks are rounding noise, yet nothing is infinite.
    lam = np.array([0.1, np.nextafter(0.1, 1.0), 0.1])
    data = {"lambda_true": lam, "exposure": np.array([0.3, 0.65, 1.0]), "claim_count": [0, 1, 0]}
    for pred in ([0.05, 0.2, 0.3], [0.3, 0.2, 0.05], lam):
        with np.errstate(all="raise"):
            report = evaluate(pred, **data)
        assert 0.0 < report.best_constant_excess < 1e-30
        assert math.isfinite(report.score)
        assert report.score <= 1.0
        assert math.isnan(report.gini_ratio) or abs(report.gini_ratio) <= 1.0
        json.dumps(report.to_dict(), allow_nan=False)
        assert "inf" not in str(report)


@pytest.mark.parametrize("n", [1, 4])
def test_constant_truth_makes_score_and_gini_ratio_undefined_but_nothing_else(n):
    e = make_data(n)[1]
    lam = np.full(n, 0.1)
    counts = np.ones(n, dtype=np.int64)
    report = evaluate(np.linspace(0.05, 0.3, n), lambda_true=lam, exposure=e, claim_count=counts)
    assert math.isnan(report.score)
    assert math.isnan(report.gini_ratio)
    assert report.best_constant == 0.1
    assert report.best_constant_excess == 0.0
    assert report.oracle_gini == 0.0
    assert report.excess > 0.0
    for name in (
        "excess",
        "observed_deviance",
        "oracle_observed_deviance",
        "gini",
        "total_exposure",
    ):
        assert math.isfinite(getattr(report, name))
    assert math.isfinite(report.calibration.overall)
    assert math.isfinite(report.calibration.max_abs_log_ratio)
    # Even the oracle has no Score here: the best constant is the oracle.
    oracle = evaluate(lam, lambda_true=lam, exposure=e, claim_count=counts)
    assert oracle.excess == 0.0
    assert math.isnan(oracle.score)


def test_evaluate_is_deterministic_and_leaves_its_inputs_alone():
    lam, e, counts = make_data(2000)
    pred = noisy(lam, 0.3)
    arrays = [pred, lam, e, counts]
    copies = [a.copy() for a in arrays]
    for a in arrays:
        a.flags.writeable = False
    first = evaluate(pred, lambda_true=lam, exposure=e, claim_count=counts)
    second = evaluate(pred, lambda_true=lam, exposure=e, claim_count=counts)
    assert first == second
    assert first.to_dict() == second.to_dict()
    assert all((a == c).all() for a, c in zip(arrays, copies, strict=True))


def test_evaluate_is_invariant_to_row_order():
    lam, e, counts = make_data(3000)
    pred = np.round(noisy(lam, 0.4), 3)
    order = stream("row_order").permutation(lam.size)
    a = evaluate(pred, lambda_true=lam, exposure=e, claim_count=counts)
    b = evaluate(pred[order], lambda_true=lam[order], exposure=e[order], claim_count=counts[order])
    for name in ("score", "excess", "best_constant_excess", "best_constant", "observed_deviance"):
        assert getattr(b, name) == pytest.approx(getattr(a, name), rel=1e-12)
    assert b.gini_ratio == pytest.approx(a.gini_ratio, rel=1e-10)
    assert same(b.calibration.by_decile, a.calibration.by_decile, rel=1e-11)
    assert (b.n_policies, b.n_claims) == (a.n_policies, a.n_claims)


@given(portfolios())
def test_evaluate_properties(data):
    pred, lam, e, counts = data
    with np.errstate(all="raise"):
        report = evaluate(pred, lambda_true=lam, exposure=e, claim_count=counts)
    constant_truth = lam.min() == lam.max()
    assert report.excess >= 0.0
    assert report.best_constant_excess >= 0.0
    assert (report.best_constant_excess == 0.0) == constant_truth
    assert math.isnan(report.score) == constant_truth
    assert constant_truth or report.score <= 1.0
    assert lam.min() <= report.best_constant <= lam.max()
    assert report.observed_deviance >= 0.0
    assert report.oracle_observed_deviance >= 0.0
    assert report.oracle_gini >= 0.0
    assert report.n_policies == pred.size
    assert report.n_claims == counts.sum()
    assert report.total_exposure == pytest.approx(e.sum(), rel=1e-12)
    flat = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert flat == report.to_dict()
    assert str(report).isascii()


def test_evaluate_handles_a_million_policies():
    n = 1_000_000
    g = stream("million")
    lam = 0.1 * np.exp(0.6 * g.standard_normal(n))
    e = g.integers(1, 366, n) / 365
    counts = g.poisson(e * lam)
    pred = lam * np.exp(0.1 * g.standard_normal(n))
    report = evaluate(pred, lambda_true=lam, exposure=e, claim_count=counts)
    assert 0.9 < report.score < 1.0
    assert report.calibration.exposure_share == pytest.approx([0.1] * 10, abs=1e-5)
    # An exact sum of the per-policy terms, to check that large sums stay accurate.
    terms = e * 2 * (lam * np.log(lam / pred) - lam + pred)
    assert report.excess == pytest.approx(
        math.fsum(terms.tolist()) / math.fsum(e.tolist()), rel=1e-10
    )


# --- evaluate: accepted inputs -------------------------------------------------------


@pytest.fixture
def small():
    lam = np.array([0.05, 0.10, 0.15, 0.30])
    return {
        "lambda_true": lam,
        "exposure": np.array([1.0, 0.5, 1.0, 0.25]),
        "claim_count": np.array([0, 0, 1, 0]),
    }


PRED = [0.07, 0.12, 0.12, 0.31]


@pytest.mark.parametrize(
    "convert",
    [
        list,
        tuple,
        np.array,
        lambda p: pd.Series(p),
        lambda p: pd.Series(p, index=[3, 2, 1, 0]),
        lambda p: pd.Series(p, index=list("abcd"), dtype="Float64"),
        lambda p: pd.Index(p),
        lambda p: np.array(p, dtype=object),
        lambda p: [Decimal(str(v)) for v in p],
        lambda p: np.array(p)[::-1][::-1],
        lambda p: np.ma.masked_array(p),
        lambda p: np.array(p, dtype=np.longdouble),
    ],
    ids=[
        "list", "tuple", "ndarray", "series", "series_other_index",
        "series_nullable", "index", "object_array", "decimals", "non_contiguous", "masked_array",
        "longdouble",
    ],
)  # fmt: skip
def test_evaluate_accepts_array_likes_by_position(convert, small):
    expected = evaluate(np.array(PRED), **small)
    assert evaluate(convert(PRED), **small) == expected


def test_evaluate_accepts_any_real_dtype(small):
    for dtype in (np.int8, np.int64, np.uint16, np.float16, np.float32, np.float64):
        report = evaluate(np.array([1, 2, 2, 3], dtype=dtype), **small)
        assert report == evaluate([1.0, 2.0, 2.0, 3.0], **small)
    assert evaluate(np.array(PRED, dtype=np.float32), **small).excess == pytest.approx(
        evaluate(PRED, **small).excess, rel=1e-5
    )


def test_evaluate_accepts_series_and_lists_for_the_data(small):
    expected = evaluate(PRED, **small)
    as_series = {name: pd.Series(values, index=[9, 8, 7, 6]) for name, values in small.items()}
    as_lists = {name: values.tolist() for name, values in small.items()}
    assert evaluate(PRED, **as_series) == expected
    assert evaluate(PRED, **as_lists) == expected
    small["claim_count"] = small["claim_count"].astype(np.uint8)
    assert evaluate(PRED, **small) == expected


# --- evaluate: validation ------------------------------------------------------------


@pytest.mark.parametrize(
    ("pred", "error", "message"),
    [
        ([0.1, 0.2, 0.3], ValueError, r"pred_rate has length 3 but the data has 4 policies"),
        ([0.1, 0.2, 0.3, 0.4, 0.5], ValueError, r"pred_rate has length 5 but the data has 4"),
        ([], ValueError, r"pred_rate has length 0 but the data has 4 policies"),
        (0.1, ValueError, r"must be one-dimensional.*got a single float"),
        (np.float64(0.1), ValueError, r"must be one-dimensional.*got a single float64"),
        (None, ValueError, r"must be one-dimensional.*got a single NoneType"),
        ((p for p in PRED), ValueError, r"must be one-dimensional.*got a single generator"),
        (np.ones((4, 1)), ValueError, r"must be one-dimensional.*got shape \(4, 1\).*flat"),
        (np.ones((1, 4)), ValueError, r"must be one-dimensional.*got shape \(1, 4\).*flat"),
        (np.ones((2, 2)), ValueError, r"must be one-dimensional.*got shape \(2, 2\)$"),
        (pd.DataFrame({"p": PRED}), ValueError, r"must be one-dimensional.*got shape \(4, 1\)"),
        ([[0.1, 0.2], [0.3]], TypeError, r"pred_rate must be a one-dimensional array-like"),
        (["0.1", "0.2", "0.3", "0.4"], TypeError, r"must contain real numbers, got dtype <U3"),
        (np.array(["0.1", 0.2, 0.3, 0.4], dtype=object), TypeError, r"real numbers, got mixed"),
        (pd.Series(["a", "b", "c", "d"]), TypeError, r"real numbers, got string values"),
        ([True, False, True, True], TypeError, r"must contain real numbers, got dtype bool"),
        (np.array([True, 1.0, 2.0, 3.0], dtype=object), TypeError, r"real numbers, got mixed"),
        ([0.1j, 0.2, 0.3, 0.4], TypeError, r"must contain real numbers, got dtype complex128"),
        (np.array(["2020-01-01"] * 4, dtype="datetime64[D]"), TypeError, r"got dtype datetime64"),
        (
            [0.1, None, 0.3, None],
            ValueError,
            r"missing values: 2 of 4 values are missing \(first at index 1\)$",
        ),
        (
            np.array([0.1, 0.2, pd.NA, 0.4], dtype=object),
            ValueError,
            r"1 of 4 value is missing \(first at index 2\)",
        ),
        (
            pd.Series([0.1, None, 0.3, 0.4], dtype="Float64"),
            ValueError,
            r"1 of 4 value is NaN or infinite \(first at index 1: nan\)",
        ),
        (
            [0.1, math.nan, 0.3, math.nan],
            ValueError,
            r"finite: 2 of 4 values are NaN or infinite \(first at index 1: nan\)$",
        ),
        (
            [0.1, 0.2, 0.3, math.inf],
            ValueError,
            r"finite: 1 of 4 value is NaN or infinite \(first at index 3: inf\)$",
        ),
        (
            [-math.inf, 0.2, math.nan, 0.4],
            ValueError,
            r"2 of 4 values are NaN or infinite \(first at index 0: -inf\)",
        ),
        (np.array([1e4000, 1, 1, 1], dtype=np.longdouble), ValueError, r"first at index 0: inf"),
        (
            [0.1, 0.0, 0.3, 0.4],
            ValueError,
            r"positive: 1 of 4 value is zero or negative \(first at index 1: 0.0\)",
        ),
        (
            [0.1, 0.2, -0.3, 0.0],
            ValueError,
            r"positive: 2 of 4 values are zero or negative \(first at index 2: -0.3\)",
        ),
        (
            [-1, 2, 3, 4],
            ValueError,
            r"1 of 4 value is zero or negative \(first at index 0: -1.0\); pass annual claim",
        ),
        ([0.1, -0.0, 0.3, 0.4], ValueError, r"first at index 1: -0.0"),
        (
            np.ma.masked_invalid([0.1, math.nan, 0.3, math.nan]),
            ValueError,
            r"pred_rate has 2 masked values",
        ),
    ],
    ids=lambda value: None if isinstance(value, type | str) else type(value).__name__,
)
def test_evaluate_rejects_bad_predictions(pred, error, message, small):
    with pytest.raises(error, match=message):
        evaluate(pred, **small)


def test_nan_is_reported_before_non_positive_values(small):
    with pytest.raises(ValueError, match="must be finite"):
        evaluate([-1.0, math.nan, 0.0, 0.1], **small)


def test_error_messages_count_in_large_arrays():
    lam, e, counts = make_data(20_000)
    pred = lam.copy()
    pred[[1234, 5678, 19_999]] = [-0.5, 0.0, -1e-300]
    with pytest.raises(
        ValueError, match=r"3 of 20,000 values are zero or negative \(first at index 1234: -0.5\)"
    ):
        evaluate(pred, lambda_true=lam, exposure=e, claim_count=counts)
    with pytest.raises(
        ValueError, match=r"pred_rate has length 19,999 but the data has 20,000 policies"
    ):
        evaluate(pred[:-1], lambda_true=lam, exposure=e, claim_count=counts)


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        (
            {"lambda_true": [0.1, 0.2, 0.3]},
            ValueError,
            r"exposure has length 4 but the data has 3 policies",
        ),
        (
            {"exposure": [1.0, 0.5]},
            ValueError,
            r"exposure has length 2 but the data has 4 policies",
        ),
        (
            {"claim_count": [0, 1, 0]},
            ValueError,
            r"claim_count has length 3 but the data has 4 policies",
        ),
        (
            {"lambda_true": [0.1, 0.0, 0.3, 0.2]},
            ValueError,
            r"lambda_true must be finite and .*: 1 of 4 value is not \(first at index 1: 0.0\)$",
        ),
        (
            {"lambda_true": [0.1, 0.2, math.nan, -1.0]},
            ValueError,
            r"lambda_true must be finite and .*: 2 of 4 values are not \(first at index 2: nan\)$",
        ),
        (
            {"exposure": [1.0, 0.5, 0.0, 1.0]},
            ValueError,
            r"exposure must be finite and strictly positive.*first at index 2: 0.0",
        ),
        (
            {"exposure": [1.0, math.inf, 1.0, 1.0]},
            ValueError,
            r"exposure must be finite.*first at index 1: inf",
        ),
        (
            {"claim_count": [0, -1, 2, -3]},
            ValueError,
            r"claim_count must be non-negative: 2 of 4 values are negative \(first at index 1:",
        ),
        (
            {"claim_count": [0.0, 1.0, 0.0, 0.0]},
            TypeError,
            r"claim_count must be an array of integers, got dtype float64",
        ),
        (
            {"claim_count": [True, False, False, True]},
            TypeError,
            r"claim_count must be an array of integers, got dtype bool",
        ),
        (
            {"lambda_true": ["a", "b", "c", "d"]},
            TypeError,
            r"lambda_true must be an array of real numbers",
        ),
        (
            {"exposure": [True, True, True, True]},
            TypeError,
            r"exposure must be an array of real numbers, got dtype bool",
        ),
        (
            {"lambda_true": np.full((4, 1), 0.1)},
            ValueError,
            r"lambda_true must be one-dimensional, got shape \(4, 1\)",
        ),
        ({"exposure": np.ones((2, 2))}, ValueError, r"exposure must be one-dimensional"),
        (
            {"claim_count": np.zeros((4, 1), dtype=int)},
            ValueError,
            r"claim_count must be one-dimensional",
        ),
    ],
    ids=lambda value: None if isinstance(value, type | str) else next(iter(value)),
)
def test_evaluate_rejects_bad_data(change, error, message, small):
    arguments = small | change
    pred = np.full(len(arguments["lambda_true"]), 0.1)
    with pytest.raises(error, match=message):
        evaluate(pred, **arguments)


def test_evaluate_rejects_an_empty_dataset():
    with pytest.raises(ValueError, match="lambda_true is empty: there is nothing to evaluate"):
        evaluate([], lambda_true=[], exposure=[], claim_count=np.array([], dtype=int))


def test_extreme_but_representable_predictions_get_a_finite_report(small):
    tiny = evaluate([1e-300] * 4, **small)
    huge = evaluate([1e300] * 4, **small)
    for report in (tiny, huge):
        assert math.isfinite(report.excess)
        assert report.score < -1e3
        assert math.isfinite(report.observed_deviance)
        json.dumps(report.to_dict(), allow_nan=False)
    assert tiny.calibration.overall == pytest.approx(1e-300 / tiny.best_constant, rel=1e-12)
    assert huge.excess == pytest.approx(2e300, rel=1e-12)


@pytest.mark.parametrize("value", [1.7e308, 5e-324], ids=["overflow", "underflow"])
def test_predictions_beyond_float64_arithmetic_are_rejected_not_reported_as_inf(value, small):
    # 1.7e308: sum(e * pred) overflows. 5e-324: e * pred underflows to zero for the
    # last policy, which has a claim, so its deviance is infinite.
    small["claim_count"] = np.array([0, 0, 1, 1])
    with (
        np.errstate(all="raise"),
        pytest.raises(ValueError, match="too extreme for float64 arithmetic"),
    ):
        evaluate([value] * 4, **small)


@pytest.mark.parametrize(
    ("function", "arguments", "message"),
    [
        (
            excess_deviance,
            ([0.1, 0.2], [0.1], [1.0, 1.0]),
            "lambda_true has length 1 but pred_rate has length 2",
        ),
        (score, ([0.1], [0.1], [1.0, 1.0]), "exposure has length 2 but pred_rate has length 1"),
        (observed_deviance, ([0.1, 0.2], [0, 1, 0], [1.0, 1.0]), "claim_count has length 3"),
        (
            gini,
            ([[0.1, 0.2]], [0.1, 0.2], [1.0, 1.0]),
            r"ranking must be one-dimensional, got shape \(1, 2\)",
        ),
        (
            calibration,
            ([0.1, 0.2], [0.1, 0.2], 1.0),
            r"exposure must be one-dimensional, got shape \(\)",
        ),
        (best_constant, ([], []), "lambda_true is empty"),
        (gini, ([], [], []), "ranking is empty"),
    ],
    ids=lambda value: value.__name__ if callable(value) else None,
)
def test_metric_functions_check_shapes(function, arguments, message):
    with pytest.raises(ValueError, match=message):
        function(*arguments)


# --- Report --------------------------------------------------------------------------

EXPECTED_TABLE = """\
insbench report: 4 policies, 2.75 policy-years, 1 claim
-----------------------------------------------------------------------------
score                          0.8605    1 = oracle, 0 = best constant
excess                         0.005507  expected deviance above the oracle
best_constant_excess           0.039466  excess of the constant 0.118182
observed_deviance              1.052919  mean Poisson deviance of the counts
oracle_observed_deviance       0.888815  the same for lambda_true
gini                           0.2797    ranking by pred_rate
oracle_gini                    0.3077    ranking by lambda_true
gini_ratio                     0.9091    gini / oracle_gini
calibration.overall            1.0077    sum(e * pred) / sum(e * lambda_true)
calibration.max_abs_log_ratio  0.3365    over the deciles below
-----------------------------------------------------------------------------
calibration by exposure-weighted decile of pred_rate (1 = lowest):
decile              1     2     3     4     5     6     7     8     9    10
by_decile       1.400     -     - 0.900     -     -     -     -     - 1.033
exposure_share  0.364     -     - 0.545     -     -     -     -     - 0.091"""


def test_report_prints_as_a_table(small):
    assert str(evaluate(PRED, **small)) == EXPECTED_TABLE


def numbers_start(text: str) -> set[int]:
    """Columns of the decimal points in the metric rows of a printed report."""
    rows = text.split("\n")[2:12]
    return {row.index(".", 31) for row in rows if "n/a" not in row}


def test_report_table_layout_on_a_realistic_portfolio():
    lam, e, counts = make_data(200_000)
    report = evaluate(noisy(lam, 0.1), lambda_true=lam, exposure=e, claim_count=counts)
    text = str(report)
    lines = text.split("\n")
    assert len(lines) == 17
    assert lines[0].startswith("insbench report: 200,000 policies, ")
    assert lines[0].endswith(f" policy-years, {report.n_claims:,} claims")
    assert f"{report.total_exposure:,.1f} policy-years" in lines[0]
    assert lines[1] == lines[12] == "-" * max(len(line) for line in lines)
    assert max(len(line) for line in lines) <= 80
    assert text.isascii()
    assert not any(line != line.rstrip() for line in lines)
    labels = [line.split()[0] for line in lines[2:12]]
    assert labels == [
        "score", "excess", "best_constant_excess", "observed_deviance", "oracle_observed_deviance",
        "gini", "oracle_gini", "gini_ratio", "calibration.overall", "calibration.max_abs_log_ratio",
    ]  # fmt: skip
    assert len(numbers_start(text)) == 1  # aligned on the decimal point
    assert lines[2].split()[1] == f"{report.score:.4f}"
    assert lines[3].split()[1] == f"{report.excess:.6f}"
    assert [line.split()[0] for line in lines[14:]] == ["decile", "by_decile", "exposure_share"]
    assert lines[14].split()[1:] == [str(k) for k in range(1, 11)]
    assert lines[15].split()[1:] == [f"{r:.3f}" for r in report.calibration.by_decile]
    assert lines[16].split()[1:] == ["0.100"] * 10
    assert len({len(line) for line in lines[14:]}) == 1


def test_report_table_marks_undefined_values():
    report = evaluate([0.2], lambda_true=[0.1], exposure=[0.5], claim_count=[2])
    lines = str(report).split("\n")
    assert lines[0] == "insbench report: 1 policy, 0.50 policy-years, 2 claims"
    # "n/a" starts in the column of the widest number; the notes stay aligned.
    assert lines[2:6] == [
        "score                          n/a        undefined: all lambda_true are equal",
        "excess                          0.061371  expected deviance above the oracle",
        "best_constant_excess            0.000000  excess of the constant 0.100000",
        "observed_deviance              16.365858  mean Poisson deviance of the counts",
    ]
    assert lines[8:10] == [
        "oracle_gini                     0.0000    ranking by lambda_true",
        "gini_ratio                     n/a        undefined: oracle_gini is 0",
    ]
    assert lines[15].split() == ["by_decile", "2.000", *["-"] * 9]
    assert lines[16].split() == ["exposure_share", "1.000", *["-"] * 9]


def test_report_table_keeps_alignment_for_negative_tiny_and_huge_values(small):
    nearly = evaluate(small["lambda_true"] * (1 + 1e-6), **small)
    awful = evaluate([40.0, 0.001, 9.0, 1e-9], **small)
    absurd = evaluate([1e12] * 4, **small)
    for report in (nearly, awful, absurd):
        text = str(report)
        assert len(numbers_start(text)) == 1
        assert len({len(line) for line in text.split("\n")[14:]}) == 1
    # A tiny deviance is shown in e-notation, not as 0.000000.
    assert 0.0 < nearly.excess < 1e-12
    assert str(nearly).split("\n")[3].split()[:2] == ["excess", f"{nearly.excess:.3e}"]
    assert awful.score < -100
    assert f"{awful.score:.4f}" in str(awful)
    assert "e+12" in str(absurd).split("\n")[10]


def test_report_to_dict_is_plain_json(small):
    report = evaluate(PRED, **small)
    out = report.to_dict()
    assert list(out) == [f.name for f in dataclasses.fields(Report)]
    assert list(out["calibration"]) == [f.name for f in dataclasses.fields(Calibration)]

    def check(value):
        if isinstance(value, dict):
            assert all(type(key) is str for key in value)
            for item in value.values():
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
        else:
            assert type(value) in (float, int, str, type(None))

    check(out)
    text = json.dumps(out, allow_nan=False)
    assert json.loads(text) == out
    assert out["score"] == report.score
    assert out["n_policies"] == 4
    assert (out["target"], out["power"]) == ("frequency", 1.0)
    assert [key for key, value in out.items() if type(value) is str] == ["target"]
    assert out["calibration"]["by_decile"][1] is None
    assert out["calibration"]["by_decile"][0] == report.calibration.by_decile[0]
    assert out["calibration"]["exposure_share"][1] == 0.0
    assert out["calibration"] == report.calibration.to_dict()


def test_report_to_dict_turns_undefined_values_into_none():
    report = evaluate([0.2, 0.3], lambda_true=[0.1, 0.1], exposure=[0.5, 1.0], claim_count=[1, 0])
    out = report.to_dict()
    assert out["score"] is None
    assert out["gini_ratio"] is None
    assert out["calibration"]["by_decile"].count(None) == 8
    assert "NaN" not in json.dumps(out)
    json.dumps(out, allow_nan=False)


def test_reports_compare_by_value_even_with_undefined_fields(small):
    constant = dict(small, lambda_true=np.full(4, 0.1))
    a = evaluate(PRED, **constant)
    b = evaluate(PRED, **constant)
    assert math.isnan(a.score)
    assert a == b
    assert a.calibration == b.calibration
    assert a != evaluate(PRED, **small)
    assert a != dataclasses.replace(a, n_claims=a.n_claims + 1)
    assert a != dataclasses.replace(a, score=0.5)
    assert a.calibration != dataclasses.replace(a.calibration, overall=2.0)
    assert a != "report"
    assert a.calibration != 1.0
    # Equality is custom (NaN equals itself); the objects are deliberately not hashable.
    for unhashable in (a, a.calibration):
        with pytest.raises(TypeError, match="unhashable"):
            hash(unhashable)


def test_report_is_immutable(small):
    report = evaluate(PRED, **small)
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.score = 1.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.calibration.overall = 1.0
    assert isinstance(report.calibration.by_decile, tuple)
    assert "coef_recovery" not in {f.name for f in dataclasses.fields(Report)}  # D-018


def test_repr_shows_every_field(small):
    text = repr(evaluate(PRED, **small))
    assert text.startswith("Report(score=0.86")
    assert all(f"{f.name}=" in text for f in dataclasses.fields(Report))


# === Severity and pure premium (spec §10.7) ==========================================

POWERS = [1.0, 1.2, 1.5, 1.8, 2.0]


def exact_tweedie(y: float, mu: float, power: float) -> Decimal:
    """Unit Tweedie deviance of float64 numbers with exp and ln at 50 digits.

    The closed form ``2 y**a f_p(L)`` with ``a = 2 - p``, ``b = 1 - p`` and
    ``L = ln(mu / y)``; for ``|L| < 0.01`` the series of spec §10.7 (40 terms, far
    beyond 50 digits), where the closed form would cancel.
    """
    with localcontext() as context:
        context.prec = 50
        y_, mu_, p = Decimal(float(y)), Decimal(float(mu)), Decimal(float(power))
        a, b = 2 - p, 1 - p
        if y_ == 0:
            return 2 * (a * mu_.ln()).exp() / a
        if y_ == mu_:
            return Decimal(0)
        log_ratio = (mu_ / y_).ln()
        if abs(log_ratio) < Decimal("0.01"):
            f = Decimal(0)
            factorial = Decimal(1)
            for k in range(2, 42):
                factorial *= k
                f += (a ** (k - 1) - b ** (k - 1)) / factorial * log_ratio**k
        elif a == 0:
            f = (-log_ratio).exp() - 1 + log_ratio
        elif b == 0:
            f = log_ratio.exp() - 1 - log_ratio
        else:
            f = (b * (a * log_ratio).exp() - a * (b * log_ratio).exp() + 1) / (a * b)
        return 2 * (a * y_.ln()).exp() * f


def tweedie_errors(y: np.ndarray, mu: np.ndarray, power: float) -> np.ndarray:
    """Relative errors of tweedie_deviance against exact_tweedie."""
    got = tweedie_deviance(y, mu, power)
    errors = []
    for value, a, b in zip(got.tolist(), y.tolist(), mu.tolist(), strict=True):
        reference = exact_tweedie(a, b, power)
        if reference == 0:
            errors.append(0.0 if value == 0.0 else math.inf)
        else:
            errors.append(abs(float((Decimal(value) - reference) / reference)))
    return np.array(errors)


def textbook_tweedie(y: float, mu: float, power: float) -> float:
    """The closed form of spec §10.7 as written, in float64."""
    if power == 1.0:
        return 2 * (y * math.log(y / mu) - y + mu)
    if power == 2.0:
        return 2 * (y / mu - 1 - math.log(y / mu))
    a, b = 2 - power, 1 - power
    return 2 * (y**a / (a * b) - y * mu**b / b + mu**a / a)


# --- Tweedie deviance ----------------------------------------------------------------

# Accuracy bound of the Tweedie deviance tests: the implementation is designed for
# a relative error of about 1e-15 (the closed form beyond |L| = 1 cancels by at
# most a factor of 4.4, applied to terms with errors of 1-2 units in the last
# place, 1.1e-16 each; the series below |L| = 1 has no cancellation of that size);
# the largest error measured over 13 500 ratios and nine powers was 1.05e-15. The
# bound 5e-15 is that of the Poisson deviance tests and leaves a factor of 4.
TWEEDIE_ACCURACY = 5e-15


@pytest.mark.parametrize("power", [1.2, 1.5, 1.8])
def test_tweedie_deviance_matches_the_closed_form(power):
    y = np.array([0.3, 1.0, 2.0, 7.0, 4.0, 1500.0])
    mu = np.array([0.9, 0.2, 5.0, 3.0, 0.05, 2500.0])
    expected = [textbook_tweedie(a, b, power) for a, b in zip(y, mu, strict=True)]
    assert tweedie_deviance(y, mu, power) == pytest.approx(expected, rel=1e-12)


def test_tweedie_deviance_at_powers_one_and_two_is_poisson_and_gamma():
    g = stream("tweedie_special")
    y = np.exp(g.uniform(-5.0, 5.0, 2000))
    mu = y * np.exp(g.uniform(-4.0, 4.0, 2000))
    # Two algorithms, each accurate to about 1e-15: they agree to a few times that.
    assert tweedie_deviance(y, mu, 1) == pytest.approx(poisson_deviance(y, mu), rel=1e-14)
    gamma = 2 * (y / mu - 1 - np.log(y / mu))
    far = np.abs(np.log(mu / y)) > 1  # the gamma formula as written is accurate there
    assert tweedie_deviance(y[far], mu[far], 2.0) == pytest.approx(gamma[far], rel=1e-13)


@pytest.mark.parametrize("power", POWERS)
def test_tweedie_deviance_of_a_zero_observation(power):
    mu = np.array([1e-300, 1e-9, 0.05, 1.0, 37.5, 2000.0, 1e200])
    got = tweedie_deviance(0.0, mu, power)
    if power == 2.0:
        assert (got == np.inf).all()  # the gamma deviance has no zero observations
    else:
        a = 2.0 - power
        assert got == pytest.approx(2 * mu**a / a, rel=1e-15)
        assert tweedie_errors(np.zeros(mu.size), mu, power).max() < TWEEDIE_ACCURACY


@pytest.mark.parametrize("power", POWERS)
def test_tweedie_deviance_is_exactly_zero_at_the_mean_and_positive_next_to_it(power):
    y = np.array([1e-300, 1e-9, 0.1, 1.0, 3.0, 2000.0, 1e15, 1e300])
    assert (tweedie_deviance(y, y, power) == 0.0).all()
    y = np.array([1e-9, 0.1, 1.0, 3.0, 2000.0, 1e15])
    assert (tweedie_deviance(y, np.nextafter(y, np.inf), power) > 0.0).all()
    assert (tweedie_deviance(y, np.nextafter(y, 0.0), power) > 0.0).all()


@pytest.mark.parametrize("power", POWERS)
def test_tweedie_deviance_is_accurate_for_every_ratio(power):
    # Ratios mu / y from 1e-8 to 1e8, log-uniform, and values y over ten decades.
    g = stream(f"tweedie_scan_{round(10 * power)}")
    y = np.exp(g.uniform(math.log(1e-4), math.log(1e6), 1500))
    mu = y * np.exp(g.uniform(math.log(1e-8), math.log(1e8), 1500))
    assert tweedie_errors(y, mu, power).max() < TWEEDIE_ACCURACY


@pytest.mark.parametrize("power", POWERS)
@pytest.mark.parametrize("y", [0.0731, 1.0, 123.456, 2000.0, 1e-6])
def test_tweedie_deviance_keeps_full_accuracy_when_the_mean_is_close(power, y):
    offsets = np.array(
        [s * m * 10.0**-k for k in range(1, 17) for m in (1.0, 2.7, 6.1) for s in (1, -1)]
    )
    mu = y * (1.0 + offsets)
    assert tweedie_errors(np.full(mu.size, y), mu, power).max() < TWEEDIE_ACCURACY


@pytest.mark.parametrize("power", POWERS)
def test_tweedie_deviance_is_continuous_across_the_series_switch(power):
    # The series is used for mu / y in [1/e, e]. On both sides of either edge the
    # values are accurate, so they differ only as much as the function does
    # between neighbouring ratios: |L f'(L) / f(L)| <= 2.5 times the spacing of
    # the ratio (2.2e-16), plus the two errors; 1e-14 is twice that sum.
    y = np.array([0.01, 0.1, 1.0, 3.0, 250.0, 2000.0])
    for edge in (math.e, 1 / math.e):
        inside = np.nextafter(edge, 1.0)
        outside = np.nextafter(edge, edge**2)
        for ratio in (edge, inside, outside):
            assert tweedie_errors(y, y * ratio, power).max() < TWEEDIE_ACCURACY
        low = tweedie_deviance(y, y * inside, power)
        high = tweedie_deviance(y, y * outside, power)
        assert np.abs(high / low - 1).max() < 1e-14


@pytest.mark.parametrize("power", [1 + 1e-9, 1.001, 1.999, 2 - 1e-9])
def test_tweedie_deviance_stays_accurate_next_to_powers_one_and_two(power):
    # The closed form cancels by a factor 1 / ((p - 1)(2 - p)) here, for every ratio.
    g = stream("tweedie_near_bounds")
    y = np.exp(g.uniform(-3.0, 8.0, 800))
    mu = y * np.exp(g.uniform(math.log(1e-8), math.log(1e8), 800))
    assert tweedie_errors(y, mu, power).max() < TWEEDIE_ACCURACY
    if min(power - 1, 2 - power) < 1e-6:  # the closed form as written loses half the digits
        reference = float(exact_tweedie(3.0, 7.0, power))
        assert abs(textbook_tweedie(3.0, 7.0, power) / reference - 1) > 1e-9
    # Continuous in the power: next to 1 or 2 the deviance approaches the limit.
    limit = 1.0 if power < 1.5 else 2.0
    assert float(tweedie_deviance(3.0, 7.0, power)) == pytest.approx(
        float(tweedie_deviance(3.0, 7.0, limit)), rel=1e-2 if abs(power - limit) > 1e-6 else 1e-7
    )


def test_tweedie_textbook_formula_would_fail_where_ours_does_not():
    # The closed form keeps no correct digit for p in (1, 2) and half of them for p = 2.
    y, mu = 2000.0, 2000.0 * (1 + 1e-9)
    for power, loss in ((1.2, 1.0), (1.5, 1.0), (2.0, 1e-8)):
        reference = float(exact_tweedie(y, mu, power))
        assert abs(textbook_tweedie(y, mu, power) - reference) / reference > loss
        assert float(tweedie_deviance(y, mu, power)) == pytest.approx(reference, rel=5e-15)


@pytest.mark.parametrize("power", [1.2, 1.5, 2.0])
def test_tweedie_deviance_survives_a_quotient_that_under_or_overflows(power):
    # mu / y overflows, is subnormal or underflows to 0 in the last four columns;
    # the true deviances are representable (y / mu <= 3e304 for the gamma deviance).
    y = np.array([1e200, 1e150, 5.0, 0.3, 1e-200, 2.0, 1e-300])
    mu = np.array([1e-50, 1e-100, 1e-300, 1e-305, 1e200, 1e300, 1e10])
    with np.errstate(all="raise"):
        got = tweedie_deviance(y, mu, power)
    assert np.isfinite(got).all()
    assert tweedie_errors(y, mu, power).max() < TWEEDIE_ACCURACY


def test_tweedie_deviance_broadcasts_and_accepts_scalars_and_lists():
    assert tweedie_deviance(np.arange(1.0, 4.0)[:, None], [0.5, 1.0, 2.0, 4.0], 1.5).shape == (3, 4)
    assert tweedie_deviance([1.0, 2.0], 2.0, 1.5).tolist()[1] == 0.0
    assert tweedie_deviance(np.array([1, 2], dtype=np.int32), np.float32(1.0), 1.5).dtype == float
    assert tweedie_deviance(2.0, 1.0, np.float32(1.5)) == tweedie_deviance(2.0, 1.0, 1.5)
    assert tweedie_deviance(2.0, 1.0, 2) == tweedie_deviance(2.0, 1.0, 2.0)


@pytest.mark.parametrize(
    ("power", "error", "message"),
    [
        ("1.5", TypeError, r"power must be a real number in \[1, 2\], got '1.5' \(str\)"),
        (True, TypeError, r"got True \(bool\)"),
        (None, TypeError, r"got None \(NoneType\)"),
        (1.5j, TypeError, r"\(complex\)"),
        (0.5, ValueError, r"power must be in \[1, 2\], got 0.5$"),
        (2.5, ValueError, r"got 2.5"),
        (math.nan, ValueError, r"got nan"),
        (10**400, ValueError, r"power must be in \[1, 2\]"),
    ],
)
def test_tweedie_deviance_rejects_a_bad_power(power, error, message):
    with pytest.raises(error, match=message):
        tweedie_deviance(1.0, 2.0, power)


@given(
    y=st.floats(min_value=0.0, max_value=1e150, allow_nan=False),
    mu=st.floats(min_value=1e-150, max_value=1e150, allow_nan=False),
    power=st.floats(min_value=1.0, max_value=2.0) | st.sampled_from(POWERS),
)
def test_tweedie_deviance_is_never_negative_and_zero_only_at_the_mean(y, mu, power):
    assume(y > 0.0 or power < 2.0)
    with np.errstate(all="raise"):
        d = float(tweedie_deviance(y, mu, power))
    assert math.isfinite(d)
    assert d >= 0.0
    assert (d == 0.0) == (y == mu)


@given(
    y=st.floats(min_value=1e-6, max_value=1e6),
    ratio=st.floats(min_value=1e-3, max_value=1e3),
    scale=st.sampled_from([0.5, 4.0, 1024.0]),
    power=st.sampled_from(POWERS),
)
def test_tweedie_deviance_is_homogeneous(y, ratio, scale, power):
    # d_p(c y, c mu) = c**(2 - p) d_p(y, mu); scale**(2 - p) is rounded once for
    # non-integer exponents, and both sides carry the 1e-15 error of the deviance.
    mu = y * ratio
    lhs = float(tweedie_deviance(scale * y, scale * mu, power))
    rhs = scale ** (2 - power) * float(tweedie_deviance(y, mu, power))
    assert lhs == pytest.approx(rhs, rel=1e-14, abs=1e-300)


# --- severity and pure-premium data --------------------------------------------------

PHI, RHO = 0.5, 0.5  # frailty variance and the frailty dependence of the amounts
AMOUNT_MODELS = ["gamma", "lognormal", "pareto_tail", "frailty_dependent"]


def theta_moment(phi: float, rho: float) -> float:
    """E[Theta**rho] for Theta ~ Gamma(shape 1 / phi, scale phi), mean 1 (spec §10.4)."""
    return phi**rho * math.exp(math.lgamma(1 / phi + rho) - math.lgamma(1 / phi))


def unit_amounts(model: str, g: np.random.Generator, size: int) -> np.ndarray:
    """Claim sizes with mean exactly 1."""
    if model in ("gamma", "frailty_dependent"):
        return g.standard_gamma(1.0, size)  # coefficient of variation 1
    if model == "lognormal":
        sigma = math.sqrt(math.log(2.0))  # coefficient of variation 1
        return np.exp(sigma * g.standard_normal(size) - sigma**2 / 2)
    # An exponential body with probability 0.95 and with probability 0.05 a Pareto
    # tail of index 2.5 from 3 (about the 95 % quantile of the body): mean 0.95 +
    # 0.05 * 2.5 * 3 / 1.5 = 1.2, finite variance.
    alpha, start, share = 2.5, 3.0, 0.05
    body = g.standard_exponential(size)
    tail = start * (1.0 + g.pareto(alpha, size))
    mean = (1 - share) + share * alpha * start / (alpha - 1)
    return np.where(g.random(size) < share, tail, body) / mean


def severity_portfolio(n: int, *, seed: int = 0):
    """mu_true (around 2 000), lambda_true (around 0.3) and exposure, like the generator's."""
    g = stream("severity_portfolio", seed)
    mu = 2000.0 * np.exp(0.4 * g.standard_normal(n) - 0.08)
    lam = 0.3 * np.exp(0.5 * g.standard_normal(n) - 0.125)
    partial = 1 + np.minimum(363, np.floor(364 * g.beta(0.9, 1.3, n)))
    e = np.where(g.random(n) < 0.25, 365, partial) / 365
    return mu, lam, e


def simulate_claims(model: str, mu, lam, e, g: np.random.Generator, sims: int = 1):
    """Claims of `sims` replications of a portfolio, with mean amount mu per claim.

    Returns the replication, the policy position and the amount of every claim, and
    the claim counts (sims, n). In the frailty-dependent case counts are Poisson
    with mean e * lam * Theta and amounts mu0 * Y * Theta**rho / E[Theta**rho] with
    mu0 = mu / (1 + rho * phi), so that the mean amount per claim is mu (spec §10.4).
    """
    n = mu.size
    if model == "frailty_dependent":
        theta = g.gamma(1 / PHI, PHI, size=(sims, n))
        counts = g.poisson(e * lam * theta)
        scale = mu / (1 + RHO * PHI) * theta**RHO / theta_moment(PHI, RHO)
    else:
        counts = g.poisson(e * lam, size=(sims, n))
        scale = np.broadcast_to(mu, (sims, n))
    cell = np.repeat(np.arange(sims * n), counts.ravel())
    amounts = scale.ravel()[cell] * unit_amounts(model, g, cell.size)
    return cell // n, cell % n, amounts, counts


def severity_data(n: int, *, model: str = "gamma", seed: int = 0) -> dict:
    """Keyword arguments of evaluate_severity for one simulated portfolio."""
    mu, lam, e = severity_portfolio(n, seed=seed)
    _, policy, amounts, counts = simulate_claims(model, mu, lam, e, stream("severity_claims", seed))
    return {
        "mu_true": mu,
        "lambda_true": lam,
        "exposure": e,
        "claim_count": counts[0],
        "claim_policy": policy,
        "claim_amount": amounts,
    }


def premium_data(n: int, *, model: str = "gamma", seed: int = 0) -> dict:
    """Keyword arguments of evaluate_pure_premium (without power) for one portfolio."""
    data = severity_data(n, model=model, seed=seed)
    totals = np.bincount(data["claim_policy"], weights=data["claim_amount"], minlength=n)
    return {
        "pp_true": data["lambda_true"] * data["mu_true"],
        "exposure": data["exposure"],
        "claim_count": data["claim_count"],
        "total_amount": totals,
    }


def weighted_excess_reference(pred, truth, weight, power) -> float:
    """Excess by the closed form, term by term, summed exactly."""
    terms = [
        w * textbook_tweedie(t, p, power)
        for p, t, w in zip(pred.tolist(), truth.tolist(), weight.tolist(), strict=True)
    ]
    return math.fsum(terms) / math.fsum(weight.tolist())


# --- severity and pure premium: Excess, best constant and Score ----------------------


def test_severity_excess_and_best_constant_match_the_definition():
    data = severity_data(3000)
    mu, w = data["mu_true"], data["exposure"] * data["lambda_true"]
    pred = noisy(mu, 0.4)
    report = metrics.evaluate_severity(pred, **data)
    assert report.excess == pytest.approx(weighted_excess_reference(pred, mu, w, 2.0), rel=1e-12)
    c_star = math.fsum((w * mu).tolist()) / math.fsum(w.tolist())
    assert report.best_constant == pytest.approx(c_star, rel=1e-14)
    assert report.best_constant_excess == pytest.approx(
        weighted_excess_reference(np.full(mu.size, c_star), mu, w, 2.0), rel=1e-12
    )
    assert report.score == 1 - report.excess / report.best_constant_excess
    assert (report.target, report.power) == ("severity", 2.0)
    assert report.n_policies == 3000
    assert report.n_claims == data["claim_count"].sum() == data["claim_amount"].size > 200
    assert report.total_exposure == pytest.approx(math.fsum(data["exposure"].tolist()), rel=1e-14)


@pytest.mark.parametrize("power", [1.2, 1.5, 1.8])
def test_pure_premium_excess_and_best_constant_match_the_definition(power):
    data = premium_data(3000)
    pp, e = data["pp_true"], data["exposure"]
    pred = noisy(pp, 0.4)
    report = metrics.evaluate_pure_premium(pred, **data, power=power)
    assert report.excess == pytest.approx(weighted_excess_reference(pred, pp, e, power), rel=1e-11)
    c_star = math.fsum((e * pp).tolist()) / math.fsum(e.tolist())
    assert report.best_constant == pytest.approx(c_star, rel=1e-14)
    assert report.score == 1 - report.excess / report.best_constant_excess
    assert (report.target, report.power) == ("pure_premium", power)
    assert type(report.power) is float


def test_oracle_and_best_constant_of_severity_and_pure_premium():
    sev = severity_data(4000)
    prem = premium_data(4000)
    cases = [
        (metrics.evaluate_severity, sev["mu_true"], sev),
        (metrics.evaluate_pure_premium, prem["pp_true"], prem),
        (partial(metrics.evaluate_pure_premium, power=1.2), prem["pp_true"], prem),
    ]
    for evaluate_, truth, data in cases:
        oracle = evaluate_(truth, **data)
        assert oracle.excess == 0.0
        assert oracle.score == 1.0
        assert oracle.gini_ratio == 1.0
        assert oracle.observed_deviance == oracle.oracle_observed_deviance
        assert oracle.calibration.overall == 1.0
        assert oracle.calibration.max_abs_log_ratio == 0.0
        constant = evaluate_(np.full(truth.size, oracle.best_constant), **data)
        assert constant.score == 0.0
        assert constant.excess == constant.best_constant_excess > 0.0
        assert constant.gini == 0.0
        assert constant.gini_ratio == 0.0
        assert constant.calibration.overall == pytest.approx(1.0, rel=1e-14)


@pytest.mark.parametrize("power", [1.2, 1.5, 1.8, 2.0])
@pytest.mark.parametrize("step", [1e-6, 1e-4, 1e-2, 0.3])
def test_best_constant_minimises_the_tweedie_excess(power, step):
    mu, lam, e = severity_portfolio(2000)
    w = e * lam
    c = best_constant(mu, w)  # the frequency helper is the weighted mean for any weights
    at_minimum = metrics._tweedie_excess(np.asarray(c), mu, w, float(w.sum()), power)
    for factor in (1 - step, 1 + step):
        other = metrics._tweedie_excess(np.asarray(c * factor), mu, w, float(w.sum()), power)
        assert other > at_minimum


@given(
    data=portfolios(min_size=2),
    c=st.floats(min_value=1e-3, max_value=10.0),
    power=st.sampled_from([1.2, 1.5, 1.8, 2.0]),
)
def test_tweedie_excess_of_a_constant_is_the_minimum_plus_a_unit_deviance(data, c, power):
    # Excess(c) = Excess(c*) + D_p(c*, c) for every power: the weighted mean of
    # D_p(t, c) - D_p(t, c*) is affine in t and equals D_p(c*, c) at t = c*.
    _, truth, weight, _ = data
    n, total = truth.size, float(weight.sum())
    c_star = best_constant(truth, weight)
    lhs = metrics._tweedie_excess(np.full(n, c), truth, weight, total, power)
    rhs = metrics._tweedie_excess(np.full(n, c_star), truth, weight, total, power) + float(
        tweedie_deviance(c_star, c, power)
    )
    assert lhs == pytest.approx(rhs, rel=1e-9, abs=1e-13)


@pytest.mark.parametrize("n", [1, 4])
def test_constant_truth_leaves_severity_and_premium_scores_undefined(n):
    e = make_data(n)[1]
    counts = np.ones(n, dtype=np.int64)
    sev = metrics.evaluate_severity(
        np.linspace(1500.0, 2500.0, n),
        mu_true=np.full(n, 2000.0),
        lambda_true=np.full(n, 0.1),
        exposure=e,
        claim_count=counts,
        claim_policy=np.arange(n),
        claim_amount=np.full(n, 1800.0),
    )
    prem = metrics.evaluate_pure_premium(
        np.linspace(150.0, 250.0, n),
        pp_true=np.full(n, 200.0),
        exposure=e,
        claim_count=counts,
        total_amount=np.full(n, 1800.0),
    )
    for report, value in ((sev, 2000.0), (prem, 200.0)):
        assert math.isnan(report.score)
        assert math.isnan(report.gini_ratio)
        assert report.best_constant == value
        assert report.best_constant_excess == 0.0
        assert report.excess > 0.0
        assert math.isfinite(report.observed_deviance)
        assert report.to_dict()["score"] is None


def test_severity_weights_are_expected_claims_not_exposure():
    # Two policies with the same exposure: the first has three times the frequency,
    # so its error counts three times as much.
    common = {"exposure": [1.0, 1.0], "claim_count": [0, 0], "claim_policy": [], "claim_amount": []}
    mu = np.array([1000.0, 3000.0])
    first_wrong = metrics.evaluate_severity(
        [2000.0, 3000.0], mu_true=mu, lambda_true=[0.3, 0.1], **common
    )
    second_wrong = metrics.evaluate_severity(
        [1000.0, 6000.0], mu_true=mu, lambda_true=[0.3, 0.1], **common
    )
    d = float(tweedie_deviance(1.0, 2.0, 2.0))  # D_2 depends only on the ratio
    assert first_wrong.excess == pytest.approx(0.75 * d, rel=1e-15)
    assert second_wrong.excess == pytest.approx(0.25 * d, rel=1e-15)
    assert first_wrong.best_constant == pytest.approx(
        1500.0, rel=1e-15
    )  # (0.3 * 1000 + 0.1 * 3000) / 0.4


# --- severity and pure premium: the Bregman identity ---------------------------------


def severity_differences(model, pred, mu, lam, e, sims, g):
    """Observed gamma deviance of the prediction minus that of the truth, per replication.

    Summed over the claims of each replication and divided by sum(e * lam): its
    expectation is Excess (spec §10.7).
    """
    replication, policy, amounts, _ = simulate_claims(model, mu, lam, e, g, sims)
    difference = tweedie_deviance(amounts, pred[policy], 2.0) - tweedie_deviance(
        amounts, mu[policy], 2.0
    )
    return np.bincount(replication, weights=difference, minlength=sims) / np.sum(e * lam)


@pytest.mark.parametrize("model", AMOUNT_MODELS)
def test_severity_bregman_identity_by_monte_carlo(model):
    # The mean over 1 000 simulated claim sets of the observed-deviance difference
    # converges to Excess for any amount distribution with mean mu_true per claim:
    # gamma and lognormal bodies, a Pareto tail of index 2.5 (finite variance, so
    # the central limit theorem applies), and amounts that grow with the frailty
    # that also drives the counts. Accepted within 4 standard errors (spec §8.5):
    # a false alarm has probability 6e-5 per test.
    sims = 1000
    mu, lam, e = severity_portfolio(2000, seed=1)
    pred = noisy(mu, 0.5, seed=1)
    differences = severity_differences(
        model, pred, mu, lam, e, sims, stream(f"severity_bregman_{model}")
    )
    excess = metrics.evaluate_severity(
        pred,
        mu_true=mu,
        lambda_true=lam,
        exposure=e,
        claim_count=np.zeros(mu.size, dtype=int),
        claim_policy=np.zeros(0, dtype=int),
        claim_amount=np.zeros(0),
    ).excess
    standard_error = differences.std(ddof=1) / math.sqrt(sims)
    assert standard_error < 0.03 * excess  # the check below has power (measured 0.8-1.2 %)
    assert abs(differences.mean() - excess) < 4 * standard_error


def test_severity_bregman_identity_fails_for_the_wrong_weights():
    # The check above has power against the plausible mistake of weighting the
    # policies by exposure instead of expected claims. Here the prediction is
    # twice the truth for the half of the policies with the higher frequency, so
    # the two weightings give Excess values 0.269 and 0.195, 47 standard errors
    # (0.0016) apart; requiring 15 leaves a wide margin.
    sims = 1000
    mu, lam, e = severity_portfolio(2000, seed=1)
    pred = mu * np.where(lam > np.median(lam), 2.0, 1.0)
    differences = severity_differences(
        "gamma", pred, mu, lam, e, sims, stream("severity_bregman_weights")
    )
    right = weighted_excess_reference(pred, mu, e * lam, 2.0)
    wrong = weighted_excess_reference(pred, mu, e, 2.0)
    standard_error = differences.std(ddof=1) / math.sqrt(sims)
    assert abs(differences.mean() - right) < 4 * standard_error
    assert abs(differences.mean() - wrong) > 15 * standard_error


@pytest.mark.parametrize(
    ("model", "power"),
    [("gamma", 1.5), ("lognormal", 1.2), ("pareto_tail", 1.5), ("frailty_dependent", 1.2)],
)
def test_pure_premium_bregman_identity_by_monte_carlo(model, power):
    # The same for the pure premium: with S the compound sum of the amounts of a
    # policy, sum(e * [d_p(S / e, pred) - d_p(S / e, pp_true)]) / sum(e) has mean
    # Excess for any distribution of S with mean e * pp_true. 4 standard errors.
    sims = 1000
    mu, lam, e = severity_portfolio(2000, seed=2)
    pp = lam * mu
    pred = noisy(pp, 0.5, seed=2)
    replication, policy, amounts, _ = simulate_claims(
        model, mu, lam, e, stream(f"premium_bregman_{model}"), sims
    )
    totals = np.bincount(replication * mu.size + policy, weights=amounts, minlength=sims * mu.size)
    per_year = totals.reshape(sims, mu.size) / e
    differences = (
        e * (tweedie_deviance(per_year, pred, power) - tweedie_deviance(per_year, pp, power))
    ).sum(axis=1) / e.sum()
    no_claims = np.zeros(mu.size)
    excess = metrics.evaluate_pure_premium(
        pred, pp_true=pp, exposure=e, claim_count=no_claims.astype(int), total_amount=no_claims,
        power=power,
    ).excess  # fmt: skip
    standard_error = differences.std(ddof=1) / math.sqrt(sims)
    assert standard_error < 0.03 * excess  # the check below has power (measured 1.0-1.2 %)
    assert abs(differences.mean() - excess) < 4 * standard_error


# --- severity and pure premium: observed deviances, Gini, calibration ----------------


def test_severity_observed_deviances_match_the_definition():
    data = severity_data(1500)
    pred = noisy(data["mu_true"], 0.3)
    report = metrics.evaluate_severity(pred, **data)
    for mean, value in (
        (pred, report.observed_deviance),
        (data["mu_true"], report.oracle_observed_deviance),
    ):
        terms = [
            textbook_tweedie(y, m, 2.0)
            for y, m in zip(
                data["claim_amount"].tolist(), mean[data["claim_policy"]].tolist(), strict=True
            )
        ]
        assert value == pytest.approx(math.fsum(terms) / len(terms), rel=1e-12)


@pytest.mark.parametrize("power", [1.2, 1.5])
def test_pure_premium_observed_deviances_match_the_definition(power):
    data = premium_data(1500)
    e, totals = data["exposure"], data["total_amount"]
    pred = noisy(data["pp_true"], 0.3)
    report = metrics.evaluate_pure_premium(pred, **data, power=power)
    assert (totals == 0).mean() > 0.5  # most policies have no claim: d_p(0, m) = 2 m**(2-p) / (2-p)
    for mean, value in (
        (pred, report.observed_deviance),
        (data["pp_true"], report.oracle_observed_deviance),
    ):
        terms = [
            w
            * (2 * m ** (2 - power) / (2 - power) if s == 0 else textbook_tweedie(s / w, m, power))
            for s, w, m in zip(totals.tolist(), e.tolist(), mean.tolist(), strict=True)
        ]
        assert value == pytest.approx(math.fsum(terms) / math.fsum(e.tolist()), rel=1e-11)


def test_severity_without_claims_has_undefined_observed_deviances():
    report = metrics.evaluate_severity(
        [1800.0, 2200.0],
        mu_true=[2000.0, 2500.0],
        lambda_true=[0.1, 0.2],
        exposure=[1.0, 0.5],
        claim_count=[0, 0],
        claim_policy=[],
        claim_amount=[],
    )
    assert math.isnan(report.observed_deviance)
    assert math.isnan(report.oracle_observed_deviance)
    assert report.n_claims == 0
    assert math.isfinite(report.score)
    out = report.to_dict()
    assert out["observed_deviance"] is None
    assert out["oracle_observed_deviance"] is None
    lines = str(report).split("\n")
    assert lines[0] == "insbench severity: 2 policies, 1.50 policy-years, 0 claims"
    assert lines[5].split() == ["observed_deviance", "n/a", "undefined:", "no", "claims"]
    assert lines[6].split() == ["oracle_observed_deviance", "n/a", "undefined:", "no", "claims"]


def test_severity_gini_by_hand():
    # w = e * lambda = (0.3, 0.1), w * mu = (300, 300). Sorted by decreasing
    # prediction, the second policy comes first: C(0.25) = 0.5, area 0.625, Gini
    # 0.25. With exposure on the x-axis the curve would be the diagonal.
    data = {
        "mu_true": [1000.0, 3000.0],
        "lambda_true": [0.3, 0.1],
        "exposure": [1.0, 1.0],
        "claim_count": [0, 1],
        "claim_policy": [1],
        "claim_amount": [2500.0],
    }
    report = metrics.evaluate_severity([1000.0, 3000.0], **data)
    assert report.gini == pytest.approx(0.25, rel=1e-15)
    assert report.oracle_gini == pytest.approx(0.25, rel=1e-15)
    assert metrics.evaluate_severity([3000.0, 1000.0], **data).gini == pytest.approx(-0.25)
    assert gini([1000.0, 3000.0], [300.0, 300.0], [1.0, 1.0]) == 0.0  # exposure as weight


def test_severity_calibration_by_hand():
    # w = (0.4, 0.1, 0.5). Exposure shares of smaller predictions: 0, 0.4, 0.5, so
    # the policies fall in deciles 1, 5 and 6, with ratios 1000 / 1000,
    # 2000 / 2500 and 3000 / 2000. Overall (400 + 200 + 1500) / (400 + 250 + 1000).
    report = metrics.evaluate_severity(
        [1000.0, 2000.0, 3000.0],
        mu_true=[1000.0, 2500.0, 2000.0],
        lambda_true=[0.4, 0.1, 0.5],
        exposure=[1.0, 1.0, 1.0],
        claim_count=[1, 0, 1],
        claim_policy=[2, 0],
        claim_amount=[1500.0, 700.0],
    )
    cal = report.calibration
    assert same(cal.by_decile, [1.0, *[math.nan] * 3, 0.8, 1.5, *[math.nan] * 4])
    assert cal.exposure_share == pytest.approx([0.4, 0, 0, 0, 0.1, 0.5, 0, 0, 0, 0], abs=1e-15)
    assert cal.overall == pytest.approx(2100 / 1650, rel=1e-15)
    assert cal.max_abs_log_ratio == pytest.approx(math.log(1.5), rel=1e-15)


def test_severity_gini_and_calibration_use_the_expected_claims_as_weights():
    data = severity_data(2000)
    mu, w = data["mu_true"], data["exposure"] * data["lambda_true"]
    pred = np.round(noisy(mu, 0.4), -2)  # with ties
    report = metrics.evaluate_severity(pred, **data)
    assert report.gini == gini(pred, mu, w)
    assert report.oracle_gini == gini(mu, mu, w)
    assert report.calibration == calibration(pred, mu, w)
    assert report.gini == pytest.approx(gini_reference(pred, mu, w), rel=1e-11)
    ratios, shares, margin = calibration_reference(pred, mu, w)
    assert margin > 1e-9
    assert same(report.calibration.by_decile, ratios)
    assert same(report.calibration.exposure_share, shares)


@pytest.mark.parametrize("power", [1.2, 1.5])
def test_pure_premium_gini_and_calibration_use_the_exposure_as_weights(power):
    data = premium_data(2000)
    pp, e = data["pp_true"], data["exposure"]
    pred = noisy(pp, 0.4)
    report = metrics.evaluate_pure_premium(pred, **data, power=power)
    assert report.gini == gini(pred, pp, e)
    assert report.oracle_gini == gini(pp, pp, e)
    assert report.calibration == calibration(pred, pp, e)
    assert report.gini == pytest.approx(gini_reference(pred, pp, e), rel=1e-11)


def test_severity_and_premium_metrics_order_models_sensibly():
    data = severity_data(20_000)
    prem = premium_data(20_000)
    for evaluate_, truth, kwargs in (
        (metrics.evaluate_severity, data["mu_true"], data),
        (metrics.evaluate_pure_premium, prem["pp_true"], prem),
    ):
        good = evaluate_(noisy(truth, 0.1), **kwargs)
        poor = evaluate_(noisy(truth, 0.5), **kwargs)
        assert 1.0 > good.score > poor.score
        assert 0.0 < good.excess < poor.excess
        assert 1.0 > good.gini_ratio > poor.gini_ratio > 0.0
        assert good.oracle_observed_deviance == poor.oracle_observed_deviance


def test_severity_does_not_depend_on_the_order_of_the_claims():
    data = severity_data(1000)
    pred = noisy(data["mu_true"], 0.3)
    order = stream("claim_order").permutation(data["claim_policy"].size)
    shuffled = dict(
        data, claim_policy=data["claim_policy"][order], claim_amount=data["claim_amount"][order]
    )
    a = metrics.evaluate_severity(pred, **data)
    b = metrics.evaluate_severity(pred, **shuffled)
    assert b.observed_deviance == pytest.approx(a.observed_deviance, rel=1e-13)
    assert b.oracle_observed_deviance == pytest.approx(a.oracle_observed_deviance, rel=1e-13)
    assert (b.excess, b.gini, b.calibration) == (a.excess, a.gini, a.calibration)


def test_severity_and_premium_handle_a_million_policies():
    n = 1_000_000
    g = stream("million_severity")
    mu = 2000.0 * np.exp(0.4 * g.standard_normal(n))
    lam = 0.1 * np.exp(0.6 * g.standard_normal(n))
    e = g.integers(1, 366, n) / 365
    pred = mu * np.exp(0.1 * g.standard_normal(n))
    counts = np.zeros(n, dtype=np.int64)
    sev = metrics.evaluate_severity(
        pred, mu_true=mu, lambda_true=lam, exposure=e, claim_count=counts,
        claim_policy=np.zeros(0, dtype=np.int64), claim_amount=np.zeros(0),
    )  # fmt: skip
    assert 0.9 < sev.score < 1.0
    # An exact sum of the per-policy terms, to check that large sums stay accurate.
    ratio = mu / pred
    terms = e * lam * 2 * (ratio - 1 - np.log(ratio))
    assert sev.excess == pytest.approx(
        math.fsum(terms.tolist()) / math.fsum((e * lam).tolist()), rel=1e-10
    )
    prem = metrics.evaluate_pure_premium(
        lam * pred, pp_true=lam * mu, exposure=e, claim_count=counts, total_amount=np.zeros(n)
    )
    assert 0.9 < prem.score < 1.0


@given(data=portfolios(), amounts=st.lists(st.floats(1.0, 1e5), min_size=150, max_size=150))
def test_severity_and_premium_properties(data, amounts):
    pred, truth, e, counts = data
    n = truth.size
    policy = np.repeat(np.arange(n), counts)
    claim_amount = np.array(amounts[: policy.size])
    totals = np.bincount(policy, weights=claim_amount, minlength=n)
    with np.errstate(all="raise"):
        sev = metrics.evaluate_severity(
            1000 * pred, mu_true=1000 * truth, lambda_true=np.full(n, 0.1), exposure=e,
            claim_count=counts, claim_policy=policy, claim_amount=claim_amount,
        )  # fmt: skip
        prem = metrics.evaluate_pure_premium(
            100 * pred, pp_true=100 * truth, exposure=e, claim_count=counts, total_amount=totals
        )
    constant_truth = truth.min() == truth.max()
    for report in (sev, prem):
        assert report.excess >= 0.0
        assert (report.best_constant_excess == 0.0) == constant_truth
        assert math.isnan(report.score) == constant_truth
        assert constant_truth or report.score <= 1.0
        assert report.oracle_gini >= 0.0
        assert report.n_claims == counts.sum()
        flat = json.loads(json.dumps(report.to_dict(), allow_nan=False))
        assert flat == report.to_dict()
        assert str(report).isascii()
    assert math.isnan(sev.observed_deviance) == (counts.sum() == 0)
    assert prem.observed_deviance >= 0.0


# --- severity and pure premium: accepted inputs and validation -----------------------


@pytest.fixture
def sev():
    return {
        "mu_true": np.array([1500.0, 2000.0, 2500.0, 4000.0]),
        "lambda_true": np.array([0.05, 0.10, 0.15, 0.30]),
        "exposure": np.array([1.0, 0.5, 1.0, 0.25]),
        "claim_count": np.array([0, 1, 2, 0]),
        "claim_policy": np.array([1, 2, 2]),
        "claim_amount": np.array([1200.0, 900.0, 5100.0]),
    }


@pytest.fixture
def prem():
    return {
        "pp_true": np.array([100.0, 200.0, 300.0, 600.0]),
        "exposure": np.array([1.0, 0.5, 1.0, 0.25]),
        "claim_count": np.array([0, 0, 1, 0]),
        "total_amount": np.array([0.0, 0.0, 1800.0, 0.0]),
    }


SEV_PRED = [1800.0, 1800.0, 2700.0, 3600.0]
PREM_PRED = [150.0, 260.0, 260.0, 610.0]


def test_severity_and_premium_accept_array_likes(sev, prem):
    expected = metrics.evaluate_severity(np.array(SEV_PRED), **sev)
    as_lists = {name: values.tolist() for name, values in sev.items()}
    as_series = {name: pd.Series(values) for name, values in sev.items()}
    assert metrics.evaluate_severity(SEV_PRED, **as_lists) == expected
    assert (
        metrics.evaluate_severity(pd.Series(SEV_PRED, index=list("dcba")), **as_series) == expected
    )
    unsigned = dict(sev, claim_policy=sev["claim_policy"].astype(np.uint8))
    assert metrics.evaluate_severity(SEV_PRED, **unsigned) == expected
    expected = metrics.evaluate_pure_premium(np.array(PREM_PRED), **prem)
    assert (
        metrics.evaluate_pure_premium(PREM_PRED, **{k: v.tolist() for k, v in prem.items()})
        == expected
    )
    assert metrics.evaluate_pure_premium(np.array(PREM_PRED, dtype=np.float32), **prem).power == 1.5
    assert metrics.evaluate_pure_premium(PREM_PRED, **prem, power=np.float64(1.5)) == expected


def test_premium_accepts_a_total_without_claims(prem):
    # S > 0 with no claim is not checked (only S > 0 where there are claims).
    changed = dict(prem, total_amount=np.array([50.0, 0.0, 1800.0, 0.0]))
    report = metrics.evaluate_pure_premium(PREM_PRED, **changed)
    assert (
        report.observed_deviance
        != metrics.evaluate_pure_premium(PREM_PRED, **prem).observed_deviance
    )


@pytest.mark.parametrize(
    ("pred", "error", "message"),
    [
        ([1.0, 2.0, 3.0], ValueError, r"pred_severity has length 3 but the data has 4 policies; "
         r"pass one predicted mean claim amount per policy"),
        (np.ones((4, 1)), ValueError, r"pred_severity must be one-dimensional.*flatten"),
        (["a", "b", "c", "d"], TypeError, r"pred_severity must contain real numbers, got dtype"),
        ([1.0, None, 2.0, 3.0], ValueError, r"pred_severity must not have missing values"),
        (pd.Series(["a"] * 4, dtype=object), TypeError,
         r"pred_severity must contain real numbers, got string"),
        ([1.0, math.inf, 2.0, 3.0], ValueError, r"pred_severity must be finite: 1 of 4 value"),
        ([1.0, -2.0, 0.0, 3.0], ValueError,
         r"pred_severity must be strictly positive: 2 of 4 values are zero or negative "
         r"\(first at index 1: -2.0\); pass mean claim amounts"),
        (np.ma.masked_invalid([1.0, math.nan, 2.0, 3.0]), ValueError, r"has 1 masked"),
    ],
)  # fmt: skip
def test_severity_rejects_bad_predictions(pred, error, message, sev):
    with pytest.raises(error, match=message):
        metrics.evaluate_severity(pred, **sev)


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        ({"mu_true": [2000.0, 0.0, 1.0, 1.0]}, ValueError,
         r"mu_true must be finite and strictly positive: 1 of 4 value is not \(first at index 1"),
        ({"mu_true": ["a", "b", "c", "d"]}, TypeError, r"mu_true must be an array of real numbers"),
        ({"lambda_true": [0.1, 0.2]}, ValueError, r"lambda_true has length 2 but the data has 4"),
        ({"lambda_true": [0.1, math.nan, 0.1, 0.1]}, ValueError, r"lambda_true must be finite"),
        ({"exposure": [1.0, 1.0, 0.0, 1.0]}, ValueError, r"exposure must be finite and strictly"),
        ({"claim_count": [0, 1, 2]}, ValueError, r"claim_count has length 3 but the data has 4"),
        ({"claim_count": [0.0, 1.0, 2.0, 0.0]}, TypeError, r"claim_count must be an array of int"),
        ({"claim_policy": [1.0, 2.0, 2.0]}, TypeError,
         r"claim_policy must be an array of integers, got dtype float64"),
        ({"claim_policy": [True, False, True]}, TypeError,
         r"claim_policy must be an array of integers, got dtype bool"),
        ({"claim_policy": np.ones((3, 1), dtype=int)}, ValueError, r"claim_policy must be one-dim"),
        ({"claim_policy": [1, 4, -1]}, ValueError,
         r"claim_policy must hold positions 0 to 3 of the evaluated policies: 2 of 3 values are "
         r"outside \(first at index 1: 4\)"),
        ({"claim_amount": [1.0, 2.0]}, ValueError,
         r"claim_amount has length 2 but claim_policy has length 3"),
        ({"claim_amount": [1.0, 0.0, 2.0]}, ValueError,
         r"claim_amount must be strictly positive: 1 of 3 value is not \(first at index 1: 0.0\)"),
        ({"claim_amount": [1.0, math.nan, 2.0]}, ValueError,
         r"claim_amount must be finite: 1 of 3 value is NaN or infinite"),
        ({"claim_amount": ["1", "2", "3"]}, TypeError, r"claim_amount must be an array of real"),
        ({"claim_amount": np.ones((3, 1))}, ValueError, r"claim_amount must be one-dimensional"),
        ({"claim_policy": [1, 1, 2]}, ValueError,
         r"claim_policy does not match claim_count: 2 of 4 policies have a different number of "
         r"claims \(first at index 1: 2 in claim_policy, claim_count 1\)"),
        ({"claim_policy": [1, 2], "claim_amount": [1.0, 2.0]}, ValueError,
         r"1 of 4 policies has a different number of claims \(first at index 2: 1 in "
         r"claim_policy, claim_count 2\)"),
    ],
    ids=lambda value: None if isinstance(value, type | str) else "-".join(value),
)  # fmt: skip
def test_severity_rejects_bad_data(change, error, message, sev):
    with pytest.raises(error, match=message):
        metrics.evaluate_severity(SEV_PRED, **(sev | change))


def test_severity_rejects_an_empty_dataset_and_accepts_no_claims():
    empty = np.zeros(0)
    with pytest.raises(ValueError, match="mu_true is empty: there is nothing to evaluate"):
        metrics.evaluate_severity(
            empty, mu_true=empty, lambda_true=empty, exposure=empty,
            claim_count=np.zeros(0, dtype=int), claim_policy=[], claim_amount=[],
        )  # fmt: skip
    # An empty claim_policy may be a float array (np.asarray([]) is float64).
    report = metrics.evaluate_severity(
        [2000.0], mu_true=[2000.0], lambda_true=[0.1], exposure=[1.0], claim_count=[0],
        claim_policy=np.asarray([]), claim_amount=[],
    )  # fmt: skip
    assert report.n_claims == 0
    assert report.excess == 0.0


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        ({"power": 1}, ValueError, r"power must be in \(1, 2\), got 1$"),
        ({"power": 2.0}, ValueError, r"power must be in \(1, 2\), got 2.0"),
        ({"power": math.nan}, ValueError, r"power must be in \(1, 2\)"),
        ({"power": "1.5"}, TypeError,
         r"power must be a real number in \(1, 2\), got '1.5' \(str\)"),
        ({"power": np.bool_(True)}, TypeError, r"power must be a real number"),
        ({"pp_true": [100.0, -1.0, 1.0, 1.0]}, ValueError, r"pp_true must be finite and strictly"),
        ({"exposure": [1.0, 1.0]}, ValueError, r"exposure has length 2 but the data has 4"),
        ({"claim_count": [0, -1, 1, 0]}, ValueError, r"claim_count must be non-negative"),
        ({"total_amount": [0.0, 0.0, 1800.0]}, ValueError,
         r"total_amount has length 3 but the data has 4 policies"),
        ({"total_amount": [0.0, -5.0, 1800.0, -1.0]}, ValueError,
         r"total_amount must be non-negative: 2 of 4 values are negative "
         r"\(first at index 1: -5.0\)"),
        ({"total_amount": [0.0, 0.0, math.inf, 0.0]}, ValueError, r"total_amount must be finite"),
        ({"total_amount": [False, False, True, False]}, TypeError,
         r"total_amount must be an array of real numbers, got dtype bool"),
        ({"total_amount": [0.0, 0.0, 0.0, 0.0]}, ValueError,
         r"total_amount must be strictly positive for a policy with claims: 1 of 4 value is zero "
         r"\(first at index 2: claim_count 1\)"),
    ],
    ids=lambda value: None if isinstance(value, type | str) else next(iter(value)),
)  # fmt: skip
def test_pure_premium_rejects_bad_data_and_powers(change, error, message, prem):
    with pytest.raises(error, match=message):
        metrics.evaluate_pure_premium(PREM_PRED, **(prem | change))


@pytest.mark.parametrize(
    ("pred", "message"),
    [
        ([1.0, 2.0], r"pred_premium has length 2 but the data has 4 policies; pass one predicted "
         r"annual pure premium per policy"),
        ([1.0, 2.0, 0.0, 3.0], r"pred_premium must be strictly positive: 1 of 4 value is zero or "
         r"negative \(first at index 2: 0.0\); pass annual pure premiums"),
        ([1.0, math.nan, 2.0, 3.0], r"pred_premium must be finite"),
    ],
)  # fmt: skip
def test_pure_premium_rejects_bad_predictions(pred, message, prem):
    with pytest.raises(ValueError, match=message):
        metrics.evaluate_pure_premium(pred, **prem)


def test_severity_and_premium_reject_predictions_beyond_float64_arithmetic(sev, prem):
    # 1e-306: mu_true / pred overflows in the gamma deviance. 1e308: e * pred overflows.
    with np.errstate(all="raise"), pytest.raises(ValueError, match="too extreme for float64"):
        metrics.evaluate_severity([1e-306] * 4, **sev)
    with pytest.raises(
        ValueError, match=r"pred_premium \(from 1e\+308 to 1e\+308\), pp_true, exposure or "
    ):
        metrics.evaluate_pure_premium([1e308] * 4, **prem)
    assert math.isfinite(metrics.evaluate_severity([1e-250] * 4, **sev).excess)


# --- Report with a target ------------------------------------------------------------


def test_report_target_and_power_are_fields_at_the_end(sev, prem):
    names = [f.name for f in dataclasses.fields(Report)]
    assert names[-2:] == ["target", "power"]
    frequency = evaluate(PRED, lambda_true=[0.05, 0.1, 0.15, 0.3], exposure=[1.0, 0.5, 1.0, 0.25],
                         claim_count=[0, 0, 1, 0])  # fmt: skip
    severity = metrics.evaluate_severity(SEV_PRED, **sev)
    premium = metrics.evaluate_pure_premium(PREM_PRED, **prem, power=1.25)
    assert (frequency.target, frequency.power) == ("frequency", 1.0)
    assert (severity.target, severity.power) == ("severity", 2.0)
    assert (premium.target, premium.power) == ("pure_premium", 1.25)
    for report in (frequency, severity, premium):
        out = report.to_dict()
        assert list(out) == names
        assert (out["target"], out["power"]) == (report.target, report.power)
        assert json.loads(json.dumps(out, allow_nan=False)) == out
        assert repr(report).endswith(f"target={report.target!r}, power={report.power!r})")


def test_reports_differ_by_target_and_power(prem):
    report = metrics.evaluate_pure_premium(PREM_PRED, **prem)
    assert report == metrics.evaluate_pure_premium(PREM_PRED, **prem)
    assert report != dataclasses.replace(report, power=1.6)
    assert report != dataclasses.replace(report, target="severity", power=2.0)
    assert metrics.evaluate_pure_premium(PREM_PRED, **prem, power=1.2) != report


@pytest.mark.parametrize(
    ("target", "error", "message"),
    [
        ("Severity", ValueError, r"target must be one of 'frequency', 'severity', 'pure_premium', "
         r"got 'Severity'"),
        ("pure premium", ValueError, r"got 'pure premium'"),
        (None, TypeError, r"target must be a str, got NoneType"),
    ],
)  # fmt: skip
def test_report_rejects_an_unknown_target(target, error, message, small):
    report = evaluate(PRED, **small)
    with pytest.raises(error, match=message):
        dataclasses.replace(report, target=target)


@pytest.mark.parametrize(
    ("target", "power", "error", "message"),
    [
        ("frequency", 1.7, ValueError, r"power must be 1.0 for the target 'frequency', got 1.7"),
        ("severity", 1.5, ValueError, r"power must be 2.0 for the target 'severity', got 1.5"),
        ("severity", "2", TypeError, r"power must be a real number, got '2' \(str\)"),
        ("severity", True, TypeError, r"power must be a real number, got True"),
        ("pure_premium", 2.0, ValueError, r"power must be in \(1, 2\), got 2.0"),
        ("pure_premium", 7, ValueError, r"power must be in \(1, 2\), got 7"),
        ("pure_premium", math.nan, ValueError, r"power must be in \(1, 2\), got nan"),
        ("pure_premium", None, TypeError, r"power must be a real number in \(1, 2\)"),
    ],
)  # fmt: skip
def test_report_rejects_a_power_that_does_not_fit_the_target(target, power, error, message, small):
    report = evaluate(PRED, **small)
    with pytest.raises(error, match=message):
        dataclasses.replace(report, target=target, power=power)


@pytest.mark.parametrize(
    ("target", "power", "stored"),
    [
        ("frequency", 1, 1.0),
        ("severity", np.float32(2), 2.0),
        ("pure_premium", np.float64(1.25), 1.25),
    ],
)  # fmt: skip
def test_report_stores_the_power_as_a_float(target, power, stored, small):
    report = dataclasses.replace(evaluate(PRED, **small), target=target, power=power)
    assert type(report.power) is float
    assert report.power == stored


EXPECTED_SEVERITY_TABLE = """\
insbench severity: 4 policies, 2.75 policy-years, 3 claims
---------------------------------------------------------------------------
score                          0.8799    1 = oracle, 0 = best constant
excess                         0.011905  expected deviance above the oracle
best_constant_excess           0.099153  excess of the constant 2615.384615
observed_deviance              0.504652  mean gamma deviance per claim
oracle_observed_deviance       0.546351  the same for mu_true
gini                           0.1629    ranking by pred_severity
oracle_gini                    0.1674    ranking by mu_true
gini_ratio                     0.9730    gini / oracle_gini
calibration.overall            1.0059    sum(w * pred) / sum(w * mu_true)
calibration.max_abs_log_ratio  0.1054    over the deciles below
---------------------------------------------------------------------------
calibration by w-weighted decile of pred_severity, w = e * lambda_true:
decile              1     2     3     4     5     6     7     8     9    10
by_decile       1.029     -     - 1.080     -     -     - 0.900     -     -
exposure_share  0.308     -     - 0.462     -     -     - 0.231     -     -"""


def test_severity_report_prints_as_a_table(sev):
    # Checked by hand: w = e * lambda = (0.05, 0.05, 0.15, 0.075), sum 0.325;
    # c* = 850 / 0.325; overall = 855 / 850.
    assert str(metrics.evaluate_severity(SEV_PRED, **sev)) == EXPECTED_SEVERITY_TABLE


def test_report_tables_of_the_three_targets_on_a_realistic_portfolio():
    data = severity_data(20_000)
    prem = premium_data(20_000)
    reports = {
        "frequency": evaluate(
            noisy(data["lambda_true"], 0.1), lambda_true=data["lambda_true"],
            exposure=data["exposure"], claim_count=data["claim_count"],
        ),
        "severity": metrics.evaluate_severity(noisy(data["mu_true"], 0.1), **data),
        "pure_premium": metrics.evaluate_pure_premium(
            noisy(prem["pp_true"], 0.1), **prem, power=1.2
        ),
    }  # fmt: skip
    labels = [
        "score", "excess", "best_constant_excess", "observed_deviance", "oracle_observed_deviance",
        "gini", "oracle_gini", "gini_ratio", "calibration.overall", "calibration.max_abs_log_ratio",
    ]  # fmt: skip
    for target, report in reports.items():
        lines = str(report).split("\n")
        extra = target == "pure_premium"  # the power row
        rows = lines[2 : 12 + extra]
        assert len(lines) == 17 + extra
        assert lines[1] == lines[12 + extra] == "-" * max(len(line) for line in lines)
        assert max(len(line) for line in lines) <= 80
        assert all(line == line.rstrip() and line.isascii() for line in lines)
        assert [row.split()[0] for row in rows] == ["power"] * extra + labels
        assert len({row.index(".", 31) for row in rows}) == 1  # aligned on the decimal point
        assert [line.split()[0] for line in lines[-3:]] == ["decile", "by_decile", "exposure_share"]
        assert lines[-1].split()[1:] == [f"{s:.3f}" for s in report.calibration.exposure_share]
    titles = {target: str(report).split("\n")[0] for target, report in reports.items()}
    assert titles["frequency"].startswith("insbench report: 20,000 policies, ")
    assert titles["severity"].startswith("insbench severity: 20,000 policies, ")
    assert titles["pure_premium"].startswith("insbench pure premium: 20,000 policies, ")
    premium = str(reports["pure_premium"]).split("\n")
    assert premium[2].split()[:2] == ["power", "1.2000"]
    assert premium[2].endswith("  Tweedie power of the deviances")
    assert "mean Tweedie deviance of S / e" in premium[6]
    assert "ranking by pred_premium" in premium[8]
    severity = str(reports["severity"]).split("\n")
    assert "mean gamma deviance per claim" in severity[5]
    assert "w = e * lambda_true" in severity[13]
    # Severity deciles are by expected claims: about a tenth of sum(e * lambda) each.
    assert reports["severity"].calibration.exposure_share == pytest.approx([0.1] * 10, abs=2e-3)


def test_severity_report_names_the_truth_when_the_score_is_undefined():
    report = metrics.evaluate_severity(
        [1000.0], mu_true=[2000.0], lambda_true=[0.1], exposure=[1.0], claim_count=[1],
        claim_policy=[0], claim_amount=[500.0],
    )  # fmt: skip
    lines = str(report).split("\n")
    assert lines[2].split()[:2] == ["score", "n/a"]
    assert lines[2].endswith("undefined: all mu_true are equal")
    assert lines[9].endswith("undefined: oracle_gini is 0")


def test_gini_of_tiny_weights_does_not_underflow():
    # Severity weights e * lambda near the smallest normal float: the product of the totals
    # of the concentration curve underflows to 0 and used to raise ZeroDivisionError. The
    # Gini is scale-free, so it must equal that of the same portfolio at a normal scale.
    tiny = metrics.evaluate_severity(
        [2000.0, 1000.0, 1500.0],
        mu_true=[2000.0, 1000.0, 1200.0],
        lambda_true=[1e-300, 3e-300, 2e-300],
        exposure=[0.5, 1.0, 0.25],
        claim_count=[0, 0, 0],
        claim_policy=[],
        claim_amount=[],
    )
    normal = metrics.evaluate_severity(
        [2000.0, 1000.0, 1500.0],
        mu_true=[2000.0, 1000.0, 1200.0],
        lambda_true=[1.0, 3.0, 2.0],
        exposure=[0.5, 1.0, 0.25],
        claim_count=[0, 0, 0],
        claim_policy=[],
        claim_amount=[],
    )
    assert tiny.gini == pytest.approx(normal.gini, rel=1e-14, abs=0.0)
    assert tiny.oracle_gini == pytest.approx(normal.oracle_gini, rel=1e-14, abs=0.0)
    assert tiny.score == pytest.approx(normal.score, rel=1e-14, abs=0.0)
    single = metrics.evaluate_severity(
        [2000.0],
        mu_true=[2000.0],
        lambda_true=[2.2250738585072014e-308],
        exposure=[0.02],
        claim_count=[0],
        claim_policy=[],
        claim_amount=[],
    )
    assert single.gini == 0.0
