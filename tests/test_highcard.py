"""Tests of the ``vehicle_model`` component of the truth (insbench.components.highcard, §12.4)."""

import functools
import json
import math

import numpy as np
import pandas as pd
import pytest

from insbench.components import FeatureView, Reference, WorldError, highcard
from insbench.components.highcard import (
    BRAND_STREAMS,
    FEATURE,
    VehicleModelComponent,
    build_vehicle_model,
)
from insbench.portfolio import (
    CATEGORIES,
    sample_vehicle_models,
    vehicle_model_catalogue,
    vehicle_model_codes,
)
from insbench.rng import world_stream
from insbench.world import reference_sample

N_REF = 20_000
KEYS = ["target", "n_vehicle_models", "draws", "brand_means", "mean", "sd"]


@functools.cache
def base_reference(dgp_seed=3, n_ref=N_REF):
    return reference_sample(dgp_seed, n_ref=n_ref)


def reference_frame(n_models=400, dgp_seed=3, n_ref=N_REF):
    """An R-like frame: the base reference sample plus its vehicle_model column (spec §12.3)."""
    features, exposure = base_reference(dgp_seed, n_ref)
    frame = features.copy()
    frame[FEATURE] = sample_vehicle_models(
        lambda name: world_stream(dgp_seed, "ref", name), frame["vehicle_brand"], n_models
    )
    return frame, exposure


@functools.cache
def reference(n_models=400, dgp_seed=3, n_ref=N_REF):
    return Reference(*reference_frame(n_models, dgp_seed, n_ref))


@functools.cache
def component(n_models=400, dgp_seed=3, target="frequency"):
    return build_vehicle_model(dgp_seed, reference(n_models, dgp_seed), n_models, target=target)


def brand_codes(frame):
    return np.asarray(frame["vehicle_brand"].cat.codes, dtype=np.int64)


class StreamLog:
    """Stands in for world_stream in highcard and logs every stream and draw."""

    def __init__(self):
        self.streams, self.draws = [], []

    def __call__(self, seed, *names):
        self.streams.append((seed, *names))
        generator, draws = world_stream(seed, *names), self.draws

        class Wrapped:
            def standard_normal(self, size):
                draws.append((names, "standard_normal", size))
                return generator.standard_normal(size)

        return Wrapped()


def no_stream(*args):
    raise AssertionError(f"a stream was created: {args}")


# --- standardisation and centring on R ---------------------------------------------------


@pytest.mark.parametrize("target", ["frequency", "severity"])
@pytest.mark.parametrize("n_models", [24, 400, 2000])
def test_standardised_on_the_reference_sample(n_models, target):
    built = component(n_models, target=target)
    view = reference(n_models).view
    z = built(view)
    assert abs(float(z.mean())) < 1e-12
    assert abs(float(z.std()) - 1.0) < 1e-12
    # The sum over the policies of each brand is 0 up to rounding: z is orthogonal on R to
    # every function of the brand.
    brand = view.codes("vehicle_brand")
    assert np.abs(np.bincount(brand, weights=z, minlength=12)).max() < 1e-9
    g = np.linspace(-3.0, 5.0, 12) ** 2
    assert abs(float(np.dot(z, g[brand]))) < 1e-8


def test_matches_an_independent_computation():
    built = component(400)
    frame = reference(400).view.frame
    catalogue = vehicle_model_catalogue(400)
    codes = vehicle_model_codes(400, frame[FEATURE])
    chi = pd.Series(built.draws[codes])
    brand = frame["vehicle_brand"].astype(str).to_numpy()
    means = chi.groupby(brand).mean()
    np.testing.assert_allclose(
        built.brand_means, means.loc[list(CATEGORIES["vehicle_brand"])], rtol=1e-13
    )
    psi = (
        built.draws
        - means.loc[[CATEGORIES["vehicle_brand"][b] for b in catalogue.brand_codes]].to_numpy()
    )
    on_r = psi[codes]
    np.testing.assert_allclose(built.mean, on_r.mean(), atol=1e-15)
    np.testing.assert_allclose(built.sd, on_r.std(), rtol=1e-13)
    np.testing.assert_allclose(
        built.table, (psi - on_r.mean()) / on_r.std(), rtol=1e-12, atol=1e-13
    )
    # The draws come from the brand streams in rank order.
    expected = np.concatenate(
        [
            world_stream(3, "highcard", "vehicle_model", name).standard_normal(m)
            for name, m in zip(BRAND_STREAMS, catalogue.models_per_brand, strict=True)
        ]
    )
    assert np.array_equal(built.draws, expected)


def test_every_model_has_an_effect():
    # A small R at 2000 models leaves many models without a policy; their effects are the
    # world's draws, centred by their brand's mean, not estimates.
    frame, exposure = reference_frame(2000, dgp_seed=4, n_ref=2_000)
    built = build_vehicle_model(4, Reference(frame, exposure), 2000)
    present = np.unique(vehicle_model_codes(2000, frame[FEATURE]))
    assert present.size < 2000
    catalogue = vehicle_model_catalogue(2000)
    absent = np.setdiff1d(np.arange(2000), present)
    expected = (built.draws - built.brand_means[catalogue.brand_codes] - built.mean) / built.sd
    assert np.array_equal(built.table[absent], expected[absent])
    assert np.isfinite(built.table).all()
    probe = frame.iloc[:1].copy()
    probe[FEATURE] = pd.Categorical([catalogue.labels[absent[0]]], categories=catalogue.labels)
    assert built(FeatureView(probe))[0] == built.table[absent[0]]


def test_function_of_the_model_alone():
    built = component(400)
    frame = reference(400).view.frame
    z = built(FeatureView(frame))
    changed = frame.assign(vehicle_brand="B05", driver_age=30, density=10.0)
    # Nesting is not checked when evaluating: a model under another brand still evaluates.
    assert np.array_equal(built(FeatureView(changed)), z)
    codes = vehicle_model_codes(400, frame[FEATURE])
    assert np.array_equal(z, built.table[codes])


def test_rank_dependence_of_the_effects():
    # Spec §12.4: given R, psi_{b,k} = chi_k - sum_l p_l chi_l with p the shares of the
    # models of brand b in R, so Var(psi_{b,k}) = 1 - 2 p_k + sum_l p_l^2 exactly, and
    # psi^2 / Var is chi-square with 1 degree of freedom. Over 100 worlds (dgp_seed 0-99 for
    # the draws, one fixed R) and the 12 brands (independent streams), the mean of
    # psi^2 / Var for a fixed rank has mean 1 and standard error sqrt(2 / 1200) = 0.041; the
    # check allows 4 of them. With unweighted centring the ratio for rank 001 would be
    # (1 - 1/m_b) / Var, about 1.5 for B01 (0.99 / 0.65) and 2 for B12 (0.83 / 0.40).
    ref = reference(400)
    catalogue = vehicle_model_catalogue(400)
    codes = vehicle_model_codes(400, ref.view.frame[FEATURE])
    counts = np.bincount(codes, minlength=400)
    per_brand = np.bincount(catalogue.brand_codes, weights=counts, minlength=12)
    p = counts / per_brand[catalogue.brand_codes]
    squares = np.bincount(catalogue.brand_codes, weights=p * p, minlength=12)
    variance = 1.0 - 2.0 * p + squares[catalogue.brand_codes]
    first = np.array(catalogue.offsets)
    last = first + np.array(catalogue.models_per_brand) - 1
    ratios = {"first": [], "last": []}
    for seed in range(100):
        built = build_vehicle_model(seed, ref, 400)
        psi = built.draws - built.brand_means[catalogue.brand_codes]
        ratios["first"].extend(psi[first] ** 2 / variance[first])
        ratios["last"].extend(psi[last] ** 2 / variance[last])
    bound = 4 * math.sqrt(2 / 1200)
    for name, values in ratios.items():
        assert abs(float(np.mean(values)) - 1.0) < bound, name
    # Popular models vary less: B12's rank 001 has less than half the variance of its rank 006.
    assert variance[first[11]] < 0.5 < 1.0 < variance[last[11]]


# --- streams -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("target", "root"), [("frequency", "highcard"), ("severity", "sev_highcard")]
)
def test_one_stream_and_one_draw_per_brand(monkeypatch, target, root):
    log = StreamLog()
    monkeypatch.setattr(highcard, "world_stream", log)
    build_vehicle_model(3, reference(400), 400, target=target)
    names = tuple(f"b{index:02d}" for index in range(1, 13))
    assert names == BRAND_STREAMS
    assert log.streams == [(3, root, "vehicle_model", name) for name in names]
    sizes = vehicle_model_catalogue(400).models_per_brand
    assert log.draws == [
        ((root, "vehicle_model", name), "standard_normal", m)
        for name, m in zip(names, sizes, strict=True)
    ]


def test_no_stream_without_a_build(monkeypatch):
    built = component(400)
    view = reference(400).view
    expected = built(view)
    monkeypatch.setattr(highcard, "world_stream", no_stream)
    clone = VehicleModelComponent.from_dict(json.loads(json.dumps(built.to_dict())))
    assert np.array_equal(clone(view), expected)
    vehicle_model_catalogue(1234)
    vehicle_model_codes(400, view.frame[FEATURE])


def test_more_models_keep_the_first_draws_of_every_brand():
    small, large = component(400), component(2000)
    catalogue_small, catalogue_large = vehicle_model_catalogue(400), vehicle_model_catalogue(2000)
    for brand, m in enumerate(catalogue_small.models_per_brand):
        start_small, start_large = catalogue_small.offsets[brand], catalogue_large.offsets[brand]
        assert np.array_equal(
            small.draws[start_small : start_small + m], large.draws[start_large : start_large + m]
        )
    # ... but the effects change: the centring and the standardisation use the new column.
    assert not np.array_equal(small.brand_means, large.brand_means)


def test_frequency_and_severity_draws_are_independent():
    # 2000 pairs of independent standard normals: the sample correlation has standard error
    # 1 / sqrt(2000) = 0.022; the check allows 4 of them.
    frequency, severity = component(2000), component(2000, target="severity")
    assert (frequency.target, severity.target) == ("frequency", "severity")
    assert abs(np.corrcoef(frequency.draws, severity.draws)[0, 1]) < 4 / math.sqrt(2000)
    assert not np.array_equal(frequency.table, severity.table)


def test_deterministic_and_seeded():
    again = build_vehicle_model(3, reference(400), 400)
    built = component(400)
    assert again == built
    assert np.array_equal(again.table, built.table)
    other = build_vehicle_model(4, reference(400), 400)
    assert other != built
    assert not np.array_equal(other.draws, built.draws)


# --- description -------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["frequency", "severity"])
def test_json_round_trip_is_bit_identical(target):
    built = component(400, target=target)
    data = built.to_dict()
    assert list(data) == KEYS
    assert data["target"] == target
    assert data["n_vehicle_models"] == 400
    assert len(data["draws"]) == 400
    assert len(data["brand_means"]) == 12
    text = json.dumps(data, allow_nan=False, ensure_ascii=True, indent=2)
    clone = VehicleModelComponent.from_dict(json.loads(text), n_vehicle_models=400)
    assert clone == built
    assert clone.to_dict() == data
    assert np.array_equal(clone.table, built.table)
    view = reference(400).view
    assert np.array_equal(clone(view), built(view))
    assert built != 1
    assert built != component(400, target="severity" if target == "frequency" else "frequency")


def description(**changes):
    data = component(24).to_dict()
    data.update(changes)
    return data


@pytest.mark.parametrize(
    ("data", "error", "match"),
    [
        (
            {key: value for key, value in description().items() if key != "sd"},
            ValueError,
            "missing \\['sd'\\]",
        ),
        (
            {key: value for key, value in description().items() if key != "target"},
            ValueError,
            "missing \\['target'\\]",
        ),
        (description(condition=1.0), ValueError, "unknown \\['condition'\\]"),
        (description(n_vehicle_models=24.0), TypeError, "n_vehicle_models must be an int"),
        (description(n_vehicle_models=True), TypeError, "n_vehicle_models must be an int"),
        (description(n_vehicle_models=25), ValueError, "draws must hold 25 finite numbers"),
        (description(n_vehicle_models=23), ValueError, "from 24 to 2000"),
        (description(draws="0.0"), TypeError, "draws must be a list"),
        (description(draws=[True] * 24), TypeError, "draws must be a real number"),
        (description(draws=[None] * 24), TypeError, "draws must be a real number"),
        (description(draws=[float("nan")] * 24), ValueError, "draws must hold 24 finite"),
        (description(brand_means=[0.0] * 11), ValueError, "brand_means must hold 12 finite"),
        (description(mean="0"), TypeError, "mean must be a real number"),
        (description(sd=0.0), ValueError, "sd positive"),
        (description(sd=-1.0), ValueError, "sd positive"),
        (description(target="drift"), ValueError, "target must be 'frequency' or 'severity'"),
        (description(target=None), TypeError, "target must be a str"),
        ([("target", "frequency")], TypeError, "must be a mapping"),
    ],
)
def test_from_dict_is_strict(data, error, match):
    with pytest.raises(error, match=match):
        VehicleModelComponent.from_dict(data)


def test_from_dict_checks_the_knob():
    data = component(24).to_dict()
    assert VehicleModelComponent.from_dict(data, n_vehicle_models=24) == component(24)
    with pytest.raises(ValueError, match="n_vehicle_models = 24, the knobs have 400"):
        VehicleModelComponent.from_dict(data, n_vehicle_models=400)


def test_constructor_freezes_its_arrays():
    built = component(24)
    for array in (built.draws, built.brand_means, built.table):
        assert not array.flags.writeable
    with pytest.raises(ValueError, match="draws must hold 24"):
        VehicleModelComponent(24, np.zeros(23), np.zeros(12), 0.0, 1.0)
    with pytest.raises(ValueError, match="mean must be finite"):
        VehicleModelComponent(24, np.zeros(24), np.zeros(12), math.inf, 1.0)
    with pytest.raises(TypeError, match="n_vehicle_models must be an int"):
        VehicleModelComponent("24", np.zeros(24), np.zeros(12), 0.0, 1.0)


# --- validation of X and of R --------------------------------------------------------------


def test_reads_labels_and_categoricals_alike():
    built = component(400)
    frame = reference(400).view.frame
    expected = built(FeatureView(frame))
    labels = frame.assign(**{FEATURE: frame[FEATURE].astype(str)})
    assert np.array_equal(built(FeatureView(labels)), expected)
    subset = frame.iloc[:50].copy()
    subset[FEATURE] = subset[FEATURE].cat.remove_unused_categories()  # other categories
    assert np.array_equal(built(FeatureView(subset)), expected[:50])


def test_validates_the_column():
    built = component(400)
    frame = reference(400).view.frame.iloc[:100].copy()
    with pytest.raises(ValueError, match="X lacks the columns \\['vehicle_model'\\]"):
        built(FeatureView(frame.drop(columns=FEATURE)))
    with pytest.raises(ValueError, match="exactly one column named 'vehicle_model'"):
        built(FeatureView(pd.concat([frame, frame[[FEATURE]]], axis=1)))
    bad = frame.assign(**{FEATURE: frame[FEATURE].astype(str)})
    bad.loc[7, FEATURE] = "B01-070"
    with pytest.raises(ValueError, match="outside the catalogue of 400 vehicle models: 'B01-070'"):
        built(FeatureView(bad))
    bad.loc[7, FEATURE] = None
    with pytest.raises(ValueError, match="missing value"):
        built(FeatureView(bad))


def test_build_validates_the_reference_sample():
    frame, exposure = reference_frame(400)
    with pytest.raises(TypeError, match="Reference"):
        build_vehicle_model(3, frame, 400)
    with pytest.raises(ValueError, match="X lacks the columns \\['vehicle_model'\\]"):
        build_vehicle_model(3, Reference(frame.drop(columns=FEATURE), exposure), 400)
    swapped = frame.copy()
    labels = swapped[FEATURE].astype(str).to_numpy()
    labels[0] = "B12-001" if not labels[0].startswith("B12") else "B01-001"
    swapped[FEATURE] = labels
    with pytest.raises(ValueError, match="must belong to the brands of its policies"):
        build_vehicle_model(3, Reference(swapped, exposure), 400)
    with pytest.raises(ValueError, match="dgp_seed must be in"):
        build_vehicle_model(-1, reference(400), 400)
    with pytest.raises(ValueError, match="target must be 'frequency' or 'severity', got 'drift'"):
        build_vehicle_model(3, reference(400), 400, target="drift")
    with pytest.raises(ValueError, match="target must be 'frequency' or 'severity', got 'bogus'"):
        build_vehicle_model(3, reference(400), 400, target="bogus")


def test_guard_against_a_single_model_per_brand():
    # Every policy of R has its brand's most popular model: psi is 0 on R.
    frame, exposure = reference_frame(400)
    frame[FEATURE] = frame["vehicle_brand"].astype(str) + "-001"
    with pytest.raises(WorldError, match="zero variance on the reference sample"):
        build_vehicle_model(3, Reference(frame, exposure), 400)


def test_guard_against_a_vanishing_residual(monkeypatch):
    # Draws that differ much more between brands than within: the centred draws keep less
    # than 1e-6 of the variance of the draws on R although their sd exceeds 1e-4.
    class Generator:
        def __init__(self, name):
            self.level = 1000.0 * int(name[1:])

        def standard_normal(self, size):
            return self.level + 0.1 * np.arange(size)

    monkeypatch.setattr(highcard, "world_stream", lambda seed, root, feature, name: Generator(name))
    with pytest.raises(
        WorldError, match="reproduced by the functions it is orthogonalised against"
    ):
        build_vehicle_model(3, reference(400), 400)
