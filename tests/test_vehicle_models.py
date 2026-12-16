"""Tests of the vehicle-model catalogue, its sampler and its codes (spec §12.4)."""

import dataclasses
import functools
import math
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from insbench import portfolio
from insbench.portfolio import (
    CATEGORICAL_FEATURES,
    CATEGORIES,
    DESIGN_COLUMNS,
    FEATURES,
    HIGH_CARDINALITY_FEATURES,
    MIN_MODELS_PER_BRAND,
    MODEL_ZIPF_EXPONENT,
    NUMERIC_FEATURES,
    VEHICLE_MODEL_RANGE,
    sample_features,
    sample_vehicle_models,
    vehicle_model_catalogue,
    vehicle_model_codes,
)
from insbench.rng import sample_stream, world_stream

BRANDS = CATEGORIES["vehicle_brand"]
SHARES = (12, 10, 9, 8, 7, 6, 5, 4, 3, 3, 2, 1)

# The table of spec §12.4.
SPEC_TABLE = {
    24: (2,) * 12,
    400: (69, 57, 51, 46, 40, 34, 29, 23, 17, 17, 11, 6),
    1000: (171, 143, 129, 114, 100, 86, 71, 57, 43, 43, 29, 14),
    2000: (343, 286, 257, 228, 200, 171, 143, 114, 86, 86, 57, 29),
}

# The exact brand marginal of spec §4 in %, as printed in spec §12.4.
SPEC_BRAND_PERCENT = (17.28, 14.03, 12.55, 11.14, 9.79, 8.47, 7.06, 5.73, 4.38, 4.50, 3.21, 1.86)


def feature_stream(seed=0):
    return lambda name: sample_stream(seed, "features", name)


def brands_of(n, seed=0, d=1.0):
    return sample_features(feature_stream(seed), n, dependence_strength=d)["vehicle_brand"]


def brand_codes_of(values):
    return np.asarray(pd.Categorical(values, categories=list(BRANDS)).codes, dtype=np.int64)


def webster_by_quotients(n):
    """Webster's method as a highest-averages list, in exact rationals (independent of the code).

    Each brand's quotients pi_b / (m + 1/2), m = 2, 3, ..., decrease strictly, so the
    sequential method of spec §12.4 hands out the n - 24 largest quotients, ties to the
    smaller brand: sort by (quotient descending, brand ascending).
    """
    extra = n - 2 * len(SHARES)
    quotients = [
        (-Fraction(2 * share, 2 * m + 1), brand)
        for brand, share in enumerate(SHARES)
        for m in range(2, 2 + extra)
    ]
    counts = [2] * len(SHARES)
    for _, brand in sorted(quotients)[:extra]:
        counts[brand] += 1
    return tuple(counts)


@functools.cache
def exact_brand_marginal():
    """Pr(brand) of spec §4, computed from the distributions (not from the sampler)."""
    p_age = np.diff(stats.beta(2.0, 3.2).cdf(np.arange(74) / 73))
    logit = math.log(0.22 / 0.78) + 0.25 * (np.arange(18, 91) - 45) / 14
    p_power_given_age = stats.binom.pmf(
        np.arange(12)[None, :], 11, (1 / (1 + np.exp(-logit)))[:, None]
    )
    slopes = np.array([-0.6, -0.4, -0.3, -0.2, -0.1, 0, 0, 0.1, 0.2, 0.3, 0.5, 0.8])
    weight = np.array(SHARES)[None, :] * np.exp(
        slopes[None, :] * (np.arange(4, 16)[:, None] - 6.4) / 2
    )
    p_brand_given_power = weight / weight.sum(axis=1, keepdims=True)
    return p_age @ p_power_given_age @ p_brand_given_power


def model_marginal(n):
    catalogue = vehicle_model_catalogue(n)
    return exact_brand_marginal()[catalogue.brand_codes] * catalogue.probabilities


class Recorder:
    """A stream factory that logs (stream name, method, shape of the result) of every draw."""

    def __init__(self, factory):
        self.factory, self.log = factory, []

    def __call__(self, name):
        generator = self.factory(name)
        log = self.log

        class Wrapped:
            def __getattr__(self, method):
                def call(*args, **kwargs):
                    out = getattr(generator, method)(*args, **kwargs)
                    log.append((name, method, np.shape(out)))
                    return out

                return call

        return Wrapped()


class Fixed:
    """A stream factory whose generator returns the prepared uniforms."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64)

    def __call__(self, name):
        assert name == "vehicle_model"
        values = self.values

        class Generator:
            def random(self, n):
                assert n == values.size
                return values.copy()

        return Generator()


# --- schema and constants --------------------------------------------------------------


def test_high_cardinality_features_stay_out_of_the_v02_schema():
    assert HIGH_CARDINALITY_FEATURES == ("vehicle_model", "postcode")
    for name in HIGH_CARDINALITY_FEATURES:
        assert name not in FEATURES
        assert name not in NUMERIC_FEATURES
        assert name not in CATEGORICAL_FEATURES
        assert name not in CATEGORIES
        assert not any(column.startswith(name) for column in DESIGN_COLUMNS)
    assert len(DESIGN_COLUMNS) == 39


def test_constants():
    assert MODEL_ZIPF_EXPONENT == 1.0
    assert MIN_MODELS_PER_BRAND == 2
    assert VEHICLE_MODEL_RANGE == (24, 2000)
    assert VEHICLE_MODEL_RANGE[0] == MIN_MODELS_PER_BRAND * len(BRANDS)
    # The integer shares of the allocation are the brand shares of the sampler (spec §4.2).
    assert portfolio._BRAND_UNITS == SHARES
    assert tuple(float(share) for share in SHARES) == portfolio._BRAND_SHARE


# --- the catalogue -----------------------------------------------------------------------


@pytest.mark.parametrize(("n", "expected"), SPEC_TABLE.items())
def test_models_per_brand_table(n, expected):
    catalogue = vehicle_model_catalogue(n)
    assert catalogue.models_per_brand == expected
    assert sum(catalogue.models_per_brand) == n == catalogue.n_vehicle_models
    assert webster_by_quotients(n) == expected


# Spot checks (spec §12.4: no sweep over every n): the ends of the range, the rows of the
# table and their neighbours, and sizes where several brands tie for the next model (the
# tie rule decides at about a quarter of the sizes, for example B03, B05 and B07 at 37).
SPOT = (24, 25, 37, 38, 39, 58, 59, 103, 104, 105, 106, 172, 175, 399, 400, 401, 999, 1000, 1999)
SPOT += (2000,)


@pytest.mark.parametrize("n", SPOT)
def test_allocation_against_exact_highest_averages(n):
    assert vehicle_model_catalogue(n).models_per_brand == webster_by_quotients(n)


@pytest.mark.parametrize("n", [n for n in SPOT if n < 2000])
def test_house_monotone(n):
    before = np.array(vehicle_model_catalogue(n).models_per_brand)
    after = np.array(vehicle_model_catalogue(n + 1).models_per_brand)
    step = after - before
    assert step.min() == 0
    assert step.sum() == 1
    # The brand that gains is the one with the largest pi_b / (m_b + 1/2), ties to the smaller.
    quotient = [Fraction(2 * share, 2 * m + 1) for share, m in zip(SHARES, before, strict=True)]
    assert int(np.argmax(step)) == quotient.index(max(quotient))


def gained(n):
    """The brand that receives model n + 1."""
    step = np.subtract(
        vehicle_model_catalogue(n + 1).models_per_brand, vehicle_model_catalogue(n).models_per_brand
    )
    return int(np.argmax(step))


def test_tie_rule_favours_the_smaller_brand():
    # At 37 models B03 (9 / (2 * 4 + 1)), B05 (7 / 7) and B07 (5 / 5) are tied; the next three
    # models go to them in brand order.
    m = vehicle_model_catalogue(37).models_per_brand
    assert 9 * (2 * m[4] + 1) == 7 * (2 * m[2] + 1)
    assert 7 * (2 * m[6] + 1) == 5 * (2 * m[4] + 1)
    assert [gained(n) for n in (37, 38, 39)] == [2, 4, 6]
    # B09 and B10 have the same share: tied whenever they have as many models, and the tie
    # goes to B09, so B09 is never behind B10 and at most one model ahead.
    # At 59 and 82 models they are tied, and B09 gets the next model.
    gaps = [
        vehicle_model_catalogue(n).models_per_brand[8]
        - vehicle_model_catalogue(n).models_per_brand[9]
        for n in (*SPOT, 60, 83)
    ]
    assert set(gaps) == {0, 1}
    assert [gained(n) for n in (59, 82)] == [8, 8]


@pytest.mark.parametrize("n", [24, 400, 2000])
def test_labels_and_order(n):
    catalogue = vehicle_model_catalogue(n)
    labels = catalogue.labels
    assert len(labels) == len(set(labels)) == n
    assert labels[0] == "B01-001"  # the most popular model of the most popular brand
    expected = [
        f"{brand}-{rank:03d}"
        for brand, m in zip(BRANDS, catalogue.models_per_brand, strict=True)
        for rank in range(1, m + 1)
    ]
    assert list(labels) == expected
    offsets = np.concatenate(([0], np.cumsum(catalogue.models_per_brand)[:-1]))
    assert catalogue.offsets == tuple(offsets.tolist())
    for code, label in enumerate(labels):
        brand, rank = label.split("-")
        assert BRANDS[catalogue.brand_codes[code]] == brand
        assert catalogue.ranks[code] == int(rank)
        assert code == catalogue.offsets[catalogue.brand_codes[code]] + int(rank) - 1
    assert catalogue.brand_codes.dtype == catalogue.ranks.dtype == np.int64
    assert max(catalogue.models_per_brand) <= 343  # three digits suffice


def test_label_example():
    catalogue = vehicle_model_catalogue(400)
    assert catalogue.labels[catalogue.offsets[2] + 17 - 1] == "B03-017"


@pytest.mark.parametrize("n", [24, 400, 1000, 2000])
def test_zipf_tables_are_exact(n):
    catalogue = vehicle_model_catalogue(n)
    probabilities = []
    for brand, m in enumerate(catalogue.models_per_brand):
        # Spec §12.4 literally: w_l = 1.0 / l, a sequential sum, one division by the total.
        partial, total = [], 0.0
        for rank in range(1, m + 1):
            total += 1.0 / rank
            partial.append(total)
        cdf = catalogue.cdfs[brand]
        assert cdf.dtype == np.float64
        assert cdf.shape == (m - 1,)
        assert cdf.tolist() == [value / total for value in partial[:-1]]  # bit for bit
        probabilities.extend((1.0 / rank) / total for rank in range(1, m + 1))
        # Against the exact harmonic numbers.
        harmonic = [Fraction(0)]
        for rank in range(1, m + 1):
            harmonic.append(harmonic[-1] + Fraction(1, rank))
        exact = [float(harmonic[k] / harmonic[m]) for k in range(1, m)]
        np.testing.assert_allclose(cdf, exact, rtol=1e-14, atol=0.0)
        assert (np.diff(cdf) > 0).all()
        assert cdf[0] > 0.0
        assert cdf[-1] < 1.0
    assert catalogue.probabilities.tolist() == probabilities
    for brand in range(len(BRANDS)):
        within = catalogue.probabilities[catalogue.brand_codes == brand]
        assert math.isclose(within.sum(), 1.0, rel_tol=1e-14)
        assert (np.diff(within) < 0).all()  # ranked by popularity


def test_catalogue_is_cached_and_frozen():
    catalogue = vehicle_model_catalogue(400)
    assert vehicle_model_catalogue(np.int64(400)) is catalogue
    with pytest.raises(dataclasses.FrozenInstanceError):
        catalogue.n_vehicle_models = 401
    for array in (catalogue.brand_codes, catalogue.ranks, catalogue.probabilities, *catalogue.cdfs):
        assert not array.flags.writeable


@pytest.mark.parametrize("value", [23, 0, -1, 2001, 10_000])
def test_catalogue_size_out_of_range(value):
    with pytest.raises(ValueError, match=f"from 24 to 2000, got {value}"):
        vehicle_model_catalogue(value)


@pytest.mark.parametrize("value", [400.0, "400", True, np.bool_(True), None])
def test_catalogue_size_wrong_type(value):
    with pytest.raises(TypeError, match="n_vehicle_models must be an int"):
        vehicle_model_catalogue(value)


def test_documented_marginals():
    # The brand marginal of spec §12.4 is the exact one of §4.
    assert np.round(100 * exact_brand_marginal(), 2).tolist() == list(SPEC_BRAND_PERCENT)
    claims = 0.10 * 0.5570 * 160_000  # expected training claims at 160 000 policies
    assert round(claims) == 8912
    marginal = model_marginal(400)
    assert math.isclose(marginal.sum(), 1.0, rel_tol=1e-12)
    assert round(100 * marginal[0], 1) == 3.6  # B01-001
    assert round(np.sort(marginal)[::-1][:40].sum(), 2) == 0.48  # the top 10 %
    per_model = claims * marginal
    assert round(float(np.median(per_model)), 1) == 10.4
    assert round(float(per_model.min()), 1) == 4.6
    assert int((per_model < 5).sum()) == 13
    assert int((per_model < 10).sum()) == 193
    marginal = model_marginal(2000)
    assert round(np.sort(marginal)[::-1][:200].sum(), 2) == 0.61
    assert round(float(np.median(claims * marginal)), 1) == 1.5


def test_documented_rank_dependence():
    # Spec §12.4: Var(psi_{b,k}) = 1 - 2 p_k + sum_l p_l^2 in units of the draws, with mean
    # 1 - sum_l p_l^2 within a brand and about 0.905 over all policies at 400 models.
    catalogue = vehicle_model_catalogue(400)
    marginal = exact_brand_marginal()
    mean_variance = 0.0
    for brand in range(len(BRANDS)):
        p = catalogue.probabilities[catalogue.brand_codes == brand]
        variance = 1.0 - 2.0 * p + np.sum(p * p)
        assert math.isclose(float(np.dot(p, variance)), 1.0 - float(np.sum(p * p)), rel_tol=1e-12)
        mean_variance += marginal[brand] * (1.0 - float(np.sum(p * p)))
    assert round(mean_variance, 3) == 0.905
    p = catalogue.probabilities[catalogue.brand_codes == 11]  # B12: 6 models
    sd_psi = np.sqrt(1.0 - 2.0 * p + np.sum(p * p))
    assert (round(float(sd_psi[0]), 2), round(float(sd_psi[-1]), 2)) == (0.66, 1.05)
    sd_z = sd_psi / math.sqrt(mean_variance)
    assert (round(float(sd_z[0]), 2), round(float(sd_z[-1]), 2)) == (0.69, 1.11)


# --- the sampler -------------------------------------------------------------------------


def test_sampler_makes_one_draw_from_its_stream():
    brand = brands_of(500)
    recorder = Recorder(feature_stream(3))
    models = sample_vehicle_models(recorder, brand, 400)
    assert recorder.log == [("vehicle_model", "random", (500,))]
    assert isinstance(models, pd.Categorical)
    assert not models.ordered
    assert tuple(models.categories) == vehicle_model_catalogue(400).labels


def test_sampler_follows_the_definition_policy_by_policy():
    n = 2_000
    brand = brands_of(n, seed=5)
    uniform = sample_stream(5, "features", "vehicle_model").random(n)
    models = sample_vehicle_models(feature_stream(5), brand, 400)
    catalogue = vehicle_model_catalogue(400)
    codes = brand_codes_of(brand)
    for i in range(0, n, 7):  # scalar replay of spec §12.4
        b = codes[i]
        cdf = catalogue.cdfs[b].tolist()
        rank = 1 + sum(1 for value in cdf if value <= uniform[i])
        assert models[i] == f"{BRANDS[b]}-{rank:03d}"


def test_sampler_boundaries_are_exact():
    catalogue = vehicle_model_catalogue(400)
    cdf = catalogue.cdfs[11]  # B12, 6 models
    u = [0.0, np.nextafter(cdf[0], 0.0), cdf[0], cdf[4], np.nextafter(1.0, 0.0), cdf[1]]
    brand = ["B12"] * 5 + ["B01"]
    models = sample_vehicle_models(Fixed(u), brand, 400)
    # u = C_b[k] counts as passed (side="right"): the rank becomes k + 1.
    first = 1 + int(np.sum(catalogue.cdfs[0] <= cdf[1]))
    assert list(models) == [
        "B12-001",
        "B12-001",
        "B12-002",
        "B12-006",
        "B12-006",
        f"B01-{first:03d}",
    ]


def test_sampler_is_deterministic_and_seeded():
    brand = brands_of(3_000)
    a = sample_vehicle_models(feature_stream(1), brand, 400)
    b = sample_vehicle_models(feature_stream(1), brand, 400)
    c = sample_vehicle_models(feature_stream(2), brand, 400)
    assert np.array_equal(a.codes, b.codes)
    assert not np.array_equal(a.codes, c.codes)


@pytest.mark.parametrize("n_models", [24, 400, 2000])
def test_sampler_is_prefix_stable(n_models):
    small = sample_vehicle_models(feature_stream(4), brands_of(700, seed=4), n_models)
    large = sample_vehicle_models(feature_stream(4), brands_of(3_000, seed=4), n_models)
    assert list(large[:700]) == list(small)


def test_reference_column_uses_the_world_stream():
    brand = brands_of(1_000)
    ref = sample_vehicle_models(lambda name: world_stream(9, "ref", name), brand, 400)
    uniform = world_stream(9, "ref", "vehicle_model").random(1_000)
    expected = sample_vehicle_models(Fixed(uniform), brand, 400)
    assert np.array_equal(ref.codes, expected.codes)
    sample = sample_vehicle_models(feature_stream(9), brand, 400)
    assert not np.array_equal(ref.codes, sample.codes)  # world and sample domains differ


@pytest.mark.parametrize("d", [0.0, 0.5, 1.0])
def test_model_follows_the_actual_brand(d):
    frame = sample_features(feature_stream(8), 20_000, dependence_strength=d)
    models = pd.Series(sample_vehicle_models(feature_stream(8), frame["vehicle_brand"], 400))
    assert (models.str[:3] == frame["vehicle_brand"].astype(str)).all()


def test_input_forms_of_the_brand_give_the_same_models():
    brand = brands_of(1_000)
    stream = feature_stream(6)
    reference = sample_vehicle_models(stream, brand, 2000).codes
    for form in (brand.array, np.asarray(brand, dtype=object), list(brand.astype(str))):
        assert np.array_equal(sample_vehicle_models(stream, form, 2000).codes, reference)


def test_sampler_validates_before_drawing():
    recorder = Recorder(feature_stream(0))
    with pytest.raises(ValueError, match="from 24 to 2000"):
        sample_vehicle_models(recorder, ["B01"], 10)
    with pytest.raises(TypeError, match="n_vehicle_models must be an int"):
        sample_vehicle_models(recorder, ["B01"], 400.0)
    with pytest.raises(ValueError, match="outside its category list"):
        sample_vehicle_models(recorder, ["B01", "B13"], 400)
    with pytest.raises(ValueError, match="outside its category list"):
        sample_vehicle_models(recorder, ["B01", None], 400)
    with pytest.raises(ValueError, match="one-dimensional"):
        sample_vehicle_models(recorder, [["B01"]], 400)
    assert recorder.log == []


# Within-brand frequencies against Zipf. Given the brand counts N_b, the rank counts of a
# brand are multinomial(N_b, p(. | b)), independent across brands, so the pooled Pearson
# statistic is chi-square with sum_b (m_b - 1) degrees of freedom. The smallest expected
# count is above 15 at 2000 models (and 100 at 400), so the approximation holds. A correct
# sampler exceeds the 1 - 1e-6 quantile with probability 1e-6.
@pytest.mark.parametrize(("n_models", "d"), [(24, 1.0), (400, 1.0), (400, 0.0), (2000, 1.0)])
def test_within_brand_frequencies_follow_zipf(n_models, d):
    n = 200_000
    frame = sample_features(feature_stream(12), n, dependence_strength=d)
    models = sample_vehicle_models(feature_stream(12), frame["vehicle_brand"], n_models)
    catalogue = vehicle_model_catalogue(n_models)
    counts = np.bincount(models.codes.astype(np.int64), minlength=n_models)
    per_brand = np.bincount(catalogue.brand_codes, weights=counts, minlength=len(BRANDS))
    expected = per_brand[catalogue.brand_codes] * catalogue.probabilities
    assert expected.min() > 15
    statistic = float(np.sum((counts - expected) ** 2 / expected))
    df = n_models - len(BRANDS)
    assert statistic < stats.chi2.isf(1e-6, df)
    # B01-001 holds 3.59 % of the policies at 400 models; the binomial standard error is
    # sqrt(0.0359 * 0.9641 / 200 000) = 0.00042, and the check allows 4 of them.
    if n_models == 400:
        share = counts[0] / n
        assert abs(share - model_marginal(400)[0]) < 4 * math.sqrt(0.0359 * 0.9641 / n)


def test_model_is_independent_of_other_features_given_the_brand():
    # Within B01 the rank is drawn from its own stream: its correlation with the driver's age
    # is 0. With about 34 500 policies of B01 the standard error of a correlation is 0.0054;
    # the check allows 4 of them.
    n = 200_000
    frame = sample_features(feature_stream(13), n, dependence_strength=1.0)
    models = sample_vehicle_models(feature_stream(13), frame["vehicle_brand"], 400)
    catalogue = vehicle_model_catalogue(400)
    in_b01 = (frame["vehicle_brand"] == "B01").to_numpy()
    rank = catalogue.ranks[models.codes.astype(np.int64)][in_b01]
    age = frame["driver_age"].to_numpy()[in_b01]
    assert abs(np.corrcoef(rank, age)[0, 1]) < 4 / math.sqrt(in_b01.sum())


# --- codes -------------------------------------------------------------------------------


def test_codes_of_the_sampled_column():
    brand = brands_of(2_000)
    models = sample_vehicle_models(feature_stream(2), brand, 400)
    expected = models.codes.astype(np.int64)
    for form in (
        models,
        pd.Series(models),
        list(models.astype(str)),
        np.asarray(models, dtype=object),
        pd.Series(np.asarray(models, dtype=object), dtype="str"),
        pd.Categorical(models.astype(str)),  # other categories: read through the labels
    ):
        codes = vehicle_model_codes(400, form)
        assert codes.dtype == np.int64
        assert np.array_equal(codes, expected)


def test_codes_read_labels_in_another_catalogue():
    # A categorical of another size is read through its labels, which must be in the list.
    small = pd.Categorical(
        ["B01-001", "B12-002"], categories=list(vehicle_model_catalogue(24).labels)
    )
    assert vehicle_model_codes(400, small).tolist() == [0, 399 - 4]
    with pytest.raises(ValueError, match="outside the catalogue of 24 vehicle models: 'B12-006'"):
        vehicle_model_codes(24, ["B01-001", "B12-006"])


def test_codes_do_not_check_the_brand():
    assert vehicle_model_codes(24, ["B03-001"]).tolist() == [4]


@pytest.mark.parametrize(
    "values",
    [
        ["B01-001", None],
        ["B01-001", float("nan")],
        pd.Categorical(["B01-001", None], categories=list(vehicle_model_catalogue(400).labels)),
        pd.Series(["B01-001", None], dtype="str"),
    ],
)
def test_codes_refuse_missing_values(values):
    with pytest.raises(ValueError, match="'vehicle_model' has a missing value"):
        vehicle_model_codes(400, values)


@pytest.mark.parametrize("bad", ["B01-070", "B13-001", "b01-001", "B01-1", "", 7])
def test_codes_refuse_labels_outside_the_catalogue(bad):
    with pytest.raises(ValueError, match="outside the catalogue of 400 vehicle models"):
        vehicle_model_codes(400, ["B01-001", bad])


def test_codes_refuse_two_dimensions_and_accept_empty_input():
    with pytest.raises(ValueError, match="one-dimensional"):
        vehicle_model_codes(400, [["B01-001"]])
    assert vehicle_model_codes(400, []).tolist() == []
