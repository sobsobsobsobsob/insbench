"""Tests of the spatial random field and the postcode component (spec §12.5)."""

import dataclasses
import json
import math
import time

import numpy as np
import pytest
from scipy.special import gamma as gamma_function
from scipy.special import kv

from insbench import geography, rng
from insbench.components import Reference, WorldError, spatial
from insbench.components._features import FeatureView
from insbench.components.spatial import (
    FAMILY,
    MIN_EIGENVALUE,
    NUGGET,
    PostcodeComponent,
    SpatialField,
    build_postcode,
    check_spatial_range,
    covariance,
    fast_len,
    spatial_field,
    standardise_field,
    torus_covariance,
    torus_eigenvalues,
    torus_sides,
)
from insbench.geography import (
    MAX_POSTCODES,
    MIN_POSTCODES,
    geometry,
    postcode_categorical,
    reference_postcodes,
)
from insbench.portfolio import _region_log_density, category_codes
from insbench.rng import world_stream
from insbench.world import reference_sample

DGP_SEED = 3
N_REF = 20_000
N_POSTCODES = 2000
RANGE = 0.15

SPREAD = (200, 201, 250, 999, 2000, 4935, 4999, 5000)
RANGES = (0.02, 0.15, 0.33, 0.5)


def smooth(k: int) -> bool:
    for factor in (2, 3, 5):
        while k % factor == 0:
            k //= factor
    return k == 1


@pytest.fixture(scope="module")
def reference() -> Reference:
    X, exposure = reference_sample(DGP_SEED, n_ref=N_REF)  # noqa: N806
    # The latent normal of the density draw is the one draw of the stream ref/density.
    latent = world_stream(DGP_SEED, "ref", "density").standard_normal(N_REF)
    region = category_codes("region", X["region"])
    log_density = _region_log_density()[region] + 1.1 * latent
    inside = (log_density > 0.0) & (log_density < math.log(30_000.0))
    assert np.allclose(np.log(X["density"].to_numpy())[inside], log_density[inside])
    codes = reference_postcodes(DGP_SEED, region, latent, N_POSTCODES)
    X["postcode"] = postcode_categorical(codes, N_POSTCODES)
    return Reference(X, exposure)


@pytest.fixture(scope="module")
def component(reference: Reference) -> PostcodeComponent:
    return build_postcode(DGP_SEED, reference, n_postcodes=N_POSTCODES, spatial_range=RANGE)


def reference_codes(reference: Reference) -> np.ndarray:
    return reference.view.frame["postcode"].cat.codes.to_numpy().astype(np.int64)


# --- covariance and torus ------------------------------------------------------------


def test_fast_len():
    smooth_numbers = [k for k in range(1, 2600) if smooth(k)]
    for size in range(1, 2001):
        expected = next(k for k in smooth_numbers if k >= size)
        assert fast_len(size) == expected
    assert (fast_len(105), fast_len(363), fast_len(362)) == (108, 375, 375)
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            fast_len(bad)


def test_torus_sides_rule():
    for n in SPREAD:
        k_a, k_b = geometry(n).extent
        for ell in RANGES:
            padding = math.ceil((8.0 * ell) * math.sqrt(n))
            sides = torus_sides(n, ell)
            for side, extent in zip(sides, (k_a, k_b), strict=True):
                low = max(2 * (extent - 1), extent + padding)
                assert side >= low
                assert smooth(side)
                assert not any(smooth(k) for k in range(low, side))
    assert torus_sides(2000, 0.15) == (108, 108)  # the preset
    assert torus_sides(5000, 0.5) == (375, 375)
    assert torus_sides(4935, 0.5) == (360, 360)
    assert torus_sides(250, 0.02) == (32, 36)  # K = 17 x 18: one side per axis


def test_covariance_is_matern_32_with_a_nugget():
    ell = 0.15
    distance = np.array([1e-6, 0.01, 0.05, 0.15, 0.3, 0.7, 1.2])
    argument = math.sqrt(3.0) * distance / ell
    # The general Matern form with smoothness 3/2 (Bessel function K).
    matern = 2.0 ** (1 - 1.5) / gamma_function(1.5) * argument**1.5 * kv(1.5, argument)
    assert np.allclose(covariance(distance, ell), (1.0 - NUGGET) * matern, rtol=1e-12, atol=0)
    assert covariance([0.0], ell).tolist() == [1.0]
    assert math.isclose(float(covariance([1e-300], ell)[0]), 1.0 - NUGGET)  # nugget at 0 only
    values = covariance(np.linspace(0.0, 1.0, 101), ell)
    assert np.all(np.diff(values) < 0)
    assert np.round(covariance([ell, 2 * ell], ell), 3).tolist() == [0.435, 0.126]


@pytest.mark.parametrize(
    ("value", "error"),
    [(0.01, ValueError), (0.51, ValueError), (math.nan, ValueError), ("0.1", TypeError)],
)
def test_spatial_range_validation(value, error):
    with pytest.raises(error, match="spatial_range"):
        check_spatial_range(value)
    with pytest.raises(error, match="spatial_range"):
        covariance([0.1], value)


def test_covariance_refuses_bad_distances():
    for bad in ([-0.1], [math.nan], [math.inf]):
        with pytest.raises(ValueError, match="distances"):
            covariance(bad, 0.1)


def test_torus_covariance_table():
    table = torus_covariance(2000, 0.15)
    sides = torus_sides(2000, 0.15)
    assert table.shape == sides
    assert table[0, 0] == 1.0
    h = geometry(2000).spacing
    i = np.arange(sides[0])
    j = np.arange(sides[1])
    da = np.minimum(i, sides[0] - i)
    db = np.minimum(j, sides[1] - j)
    distance = h * np.sqrt(da[:, None] ** 2 + db[None, :] ** 2)
    expected = (1.0 - NUGGET) * (1.0 + math.sqrt(3.0) * distance / 0.15)
    expected *= np.exp(-math.sqrt(3.0) * distance / 0.15)
    expected[0, 0] += NUGGET
    assert np.allclose(table, expected, rtol=1e-13, atol=0)
    assert np.array_equal(table[1:, :], table[:0:-1, :])  # wrapped offsets: even in both axes
    assert np.array_equal(table[:, 1:], table[:, :0:-1])
    assert round(float(table[1, 0]), 2) == 0.87  # neighbouring postcodes at the preset


@pytest.mark.parametrize(("n", "ell"), [(200, 0.15), (250, 0.02), (200, 0.5), (251, 0.3)])
def test_circulant_square_root_reproduces_the_covariance(n, ell):
    geo = geometry(n)
    sides = torus_sides(n, ell)
    root = np.sqrt(torus_eigenvalues(n, ell))
    a = geo.col - geo.origin[0]
    b = geo.row - geo.origin[1]
    basis = np.zeros((n, *sides))
    basis[np.arange(n), a, b] = 1.0
    response = np.fft.irfft2(root * np.fft.rfft2(basis), s=sides)  # S e_p for every postcode p
    rows = response.reshape(n, -1)  # S is symmetric, so these are its rows at the postcodes
    assert np.allclose(response[:, a, b], response[:, a, b].T, rtol=0, atol=1e-15)
    distance = geo.spacing * np.hypot(
        (geo.col[:, None] - geo.col[None, :]).astype(float),
        (geo.row[:, None] - geo.row[None, :]).astype(float),
    )
    target = covariance(distance, ell)
    assert float(np.max(np.abs(rows @ rows.T - target))) < 1e-12
    # The draw is this map applied to one row-major standard_normal((M_a, M_b)).
    noise = world_stream(DGP_SEED, "spatial", "field").standard_normal(sides)
    field = spatial_field(DGP_SEED, n, ell)
    assert np.allclose(field.values, rows @ noise.ravel(), rtol=0, atol=1e-12)


def test_eigenvalues():
    eigenvalues = torus_eigenvalues(2000, 0.15)
    sides = torus_sides(2000, 0.15)
    assert eigenvalues.shape == (sides[0], sides[1] // 2 + 1)
    full = np.fft.fft2(torus_covariance(2000, 0.15))
    assert float(np.max(np.abs(full.imag))) < 1e-10  # a real, even table: real eigenvalues
    assert np.allclose(eigenvalues, full.real[:, : sides[1] // 2 + 1], rtol=0, atol=1e-12)
    assert round(float(eigenvalues.min()), 3) == 0.101
    # The worst cases that the design probes found (spec §12.5), and the nugget's role:
    # without it the Matern part is indefinite on the torus at long ranges.
    assert round(float(torus_eigenvalues(4935, 0.5).min()), 3) == 0.075
    assert round(float(torus_eigenvalues(4900, 0.5).min()), 3) == 0.076
    assert float(torus_eigenvalues(4935, 0.5).min()) - NUGGET < 0.0


def test_eigenvalue_guard(monkeypatch):
    field = spatial_field(0, 2000, 0.15)
    assert field.min_eigenvalue == float(torus_eigenvalues(2000, 0.15).min())
    assert field.min_eigenvalue >= MIN_EIGENVALUE == NUGGET / 4
    monkeypatch.setattr(spatial, "MIN_EIGENVALUE", 0.2)
    with pytest.raises(WorldError, match="smallest eigenvalue"):
        spatial_field(0, 2000, 0.15)


@pytest.mark.slow
def test_smallest_eigenvalue_over_every_valid_n():
    # About 60 s: every n and 49 equally spaced ranges in [0.02, 0.5].
    start = time.perf_counter()
    worst = (math.inf, 0, 0.0)
    for n in range(MIN_POSTCODES, MAX_POSTCODES + 1):
        for ell in np.linspace(0.02, 0.5, 49).tolist():
            smallest = float(torus_eigenvalues(n, ell).min())
            if smallest < worst[0]:
                worst = (smallest, n, ell)
    smallest, n, ell = worst
    print(
        f"\nsmallest torus eigenvalue {smallest:.5f} at n_postcodes = {n}, spatial_range = "
        f"{ell:.2f}, torus {torus_sides(n, ell)} ({time.perf_counter() - start:.0f} s)"
    )
    assert smallest >= NUGGET / 4


# --- the field -----------------------------------------------------------------------


def test_field_is_deterministic():
    first = spatial_field(5, 2000, 0.15)
    again = spatial_field(5, 2000, 0.15)
    assert np.array_equal(first.values, again.values)
    assert not first.values.flags.writeable
    assert first.torus == (108, 108)
    assert not np.array_equal(first.values, spatial_field(6, 2000, 0.15).values)
    severity = spatial_field(5, 2000, 0.15, target="severity")
    assert not np.array_equal(first.values, severity.values)
    # The severity field comes from sev_spatial/field with the same construction.
    sides = torus_sides(2000, 0.15)
    for root, values in (("spatial", first.values), ("sev_spatial", severity.values)):
        noise = world_stream(5, root, "field").standard_normal(sides)
        surface = np.fft.irfft2(
            np.sqrt(torus_eigenvalues(2000, 0.15)) * np.fft.rfft2(noise), s=sides
        )
        geo = geometry(2000)
        assert np.array_equal(values, surface[geo.col - geo.origin[0], geo.row - geo.origin[1]])
    with pytest.raises(ValueError, match="target"):
        spatial_field(5, 2000, 0.15, target="pure_premium")
    with pytest.raises(ValueError, match="target must be 'frequency' or 'severity', got 'drift'"):
        spatial_field(5, 2000, 0.15, target="drift")


def test_field_variance_and_correlation():
    # At a short range the 5000 values are nearly independent with variance 1: the mean of
    # g^2 has a standard error below sqrt(2 tr(C^2)) / n, and 4 of them bound it.
    n, ell = 5000, 0.02
    values = spatial_field(1, n, ell).values
    geo = geometry(n)
    distance = geo.spacing * np.hypot(
        (geo.col[:, None] - geo.col[None, :]).astype(float),
        (geo.row[:, None] - geo.row[None, :]).astype(float),
    )
    trace = float(np.sum(covariance(distance, ell) ** 2))
    assert abs(float(np.mean(values * values)) - 1.0) < 4 * math.sqrt(2 * trace) / n


# --- the component -------------------------------------------------------------------


def test_component_is_standardised_on_r(reference, component):
    z = component(reference.view)
    assert abs(float(z.mean())) < 1e-12
    assert abs(float(z.std()) - 1.0) < 1e-12
    codes = reference_codes(reference)
    assert np.array_equal(z, component.values[codes])
    assert np.array_equal(z, component.evaluate(codes))
    # Exactly orthogonal on R to every function of the region: mean 0 in every region.
    region = category_codes("region", reference.view.frame["region"])
    sums = np.bincount(region, weights=z, minlength=20)
    assert float(np.max(np.abs(sums))) < 1e-9
    assert np.array_equal(geometry(N_POSTCODES).region[codes], region)  # R is nested


def test_component_construction(reference, component):
    codes = reference_codes(reference)
    field = spatial_field(DGP_SEED, N_POSTCODES, RANGE)
    assert np.array_equal(component.field, field.values)
    assert component.torus == field.torus == (108, 108)
    assert component.min_eigenvalue == field.min_eigenvalue
    region = geometry(N_POSTCODES).region[codes]
    for r in range(20):
        mean = float(np.mean(field.values[codes][region == r]))
        assert math.isclose(float(component.region_means[r]), mean, rel_tol=0, abs_tol=1e-14)
    centred = field.values - component.region_means[geometry(N_POSTCODES).region]
    assert np.array_equal(component.values, (centred - component.mean) / component.sd)
    assert component == standardise_field(field, codes)


def test_component_depends_on_the_postcode_alone(reference, component):
    frame = reference.view.frame.head(500)
    z = component(FeatureView(frame))
    moved = frame.assign(region="R07", density=1.0, driver_age=18)
    assert np.array_equal(component(FeatureView(moved)), z)
    labels = frame["postcode"].astype(str).to_numpy()
    as_strings = frame.assign(postcode=labels)
    assert np.array_equal(component(FeatureView(as_strings)), z)


def test_severity_component_is_independent(reference, component):
    severity = build_postcode(
        DGP_SEED, reference, n_postcodes=N_POSTCODES, spatial_range=RANGE, target="severity"
    )
    assert severity.target == "severity"
    assert severity.to_dict()["target"] == "severity"
    assert np.array_equal(
        severity.field,
        spatial_field(DGP_SEED, N_POSTCODES, RANGE, target="severity").values,
    )
    z = severity(reference.view)
    assert abs(float(z.mean())) < 1e-12
    assert abs(float(z.std()) - 1.0) < 1e-12
    # Two independent fields x, y ~ N(0, C): x'y has mean 0 and variance tr(C^2), so
    # T = x'y / sqrt(tr(C^2)) is within 4 of 0.
    geo = geometry(N_POSTCODES)
    distance = geo.spacing * np.hypot(
        (geo.col[:, None] - geo.col[None, :]).astype(float),
        (geo.row[:, None] - geo.row[None, :]).astype(float),
    )
    trace = float(np.sum(covariance(distance, RANGE) ** 2))
    statistic = float(component.field @ severity.field) / math.sqrt(trace)
    assert abs(statistic) < 4


def test_json_round_trip_is_bit_identical(reference, component):
    data = component.to_dict()
    assert list(data) == [
        "target",
        "family",
        "spatial_range",
        "nugget",
        "n_postcodes",
        "spacing",
        "torus",
        "min_eigenvalue",
        "field",
        "region_means",
        "mean",
        "sd",
    ]
    assert data["target"] == "frequency"
    assert data["family"] == FAMILY == "matern32"
    assert data["torus"] == [108, 108]
    assert data["spacing"] == 1.0 / math.sqrt(N_POSTCODES)
    assert (len(data["field"]), len(data["region_means"])) == (N_POSTCODES, 20)
    text = json.dumps(data, allow_nan=False)
    clone = PostcodeComponent.from_dict(json.loads(text))
    assert clone == component
    assert clone is not component
    assert np.array_equal(clone.values, component.values)
    assert np.array_equal(clone(reference.view), component(reference.view))
    assert json.dumps(clone.to_dict(), allow_nan=False) == text
    assert component != "postcode"
    other = build_postcode(DGP_SEED + 1, reference, n_postcodes=N_POSTCODES, spatial_range=RANGE)
    assert other != component


def no_stream(*args):
    raise AssertionError(f"a stream was created: {args}")


def test_no_stream_without_a_build(monkeypatch, reference, component):
    # D-024 and spec §12.5: World.from_dict never redraws the field, so neither reading a
    # component back nor evaluating it may create a stream.
    expected = component(reference.view)
    text = json.dumps(component.to_dict(), allow_nan=False)
    for module in (spatial, geography, rng):
        monkeypatch.setattr(module, "world_stream", no_stream)
    for module in (geography, rng):
        monkeypatch.setattr(module, "sample_stream", no_stream)
    clone = PostcodeComponent.from_dict(json.loads(text))
    assert clone == component
    assert np.array_equal(clone(reference.view), expected)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"field": [0.0] * 3}, "field must hold 2000 finite numbers"),
        ({"region_means": [0.0] * 19}, "region_means must hold 20"),
        ({"torus": [108, 120]}, "does not match"),
        ({"spatial_range": 0.16}, "does not match"),
        ({"family": "exponential"}, "family"),
        ({"nugget": 0.2}, "nugget"),
        ({"spacing": 0.02}, "spacing"),
        ({"min_eigenvalue": 0.01}, "min_eigenvalue"),
        ({"sd": 0.0}, "sd positive"),
        ({"mean": math.nan}, "mean must be finite"),
        ({"target": "pure_premium"}, "target"),
        ({"n_postcodes": 199}, "n_postcodes"),
    ],
)
def test_from_dict_validation(component, change, message):
    with pytest.raises(ValueError, match=message):
        PostcodeComponent.from_dict(component.to_dict() | change)


def test_from_dict_needs_exactly_the_keys(component):
    data = component.to_dict()
    del data["field"]
    with pytest.raises(ValueError, match=r"missing \['field'\], unknown \[\]"):
        PostcodeComponent.from_dict(data)
    with pytest.raises(ValueError, match=r"unknown \['values'\]"):
        PostcodeComponent.from_dict(component.to_dict() | {"values": []})
    with pytest.raises(TypeError, match="mapping"):
        PostcodeComponent.from_dict([("target", "frequency")])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"torus": [108.0, 108.0]}, "torus must hold integers"),
        ({"torus": "108"}, "torus must be a list"),
        ({"field": ["0.5"] * N_POSTCODES}, "field must be a number"),
        ({"region_means": np.zeros(20)}, "region_means must be a list"),
        ({"n_postcodes": 2000.0}, "n_postcodes must be an int"),
        ({"mean": True}, "mean must be a number"),
        ({"sd": "1"}, "sd must be a number"),
    ],
)
def test_from_dict_types(component, change, message):
    with pytest.raises(TypeError, match=message):
        PostcodeComponent.from_dict(component.to_dict() | change)


def test_from_dict_checks_the_knobs(component):
    data = component.to_dict()
    clone = PostcodeComponent.from_dict(data, n_postcodes=N_POSTCODES, spatial_range=RANGE)
    assert clone == component
    with pytest.raises(ValueError, match="the knobs have 5000"):
        PostcodeComponent.from_dict(data, n_postcodes=5000)
    with pytest.raises(ValueError, match=r"the knobs have 0\.2"):
        PostcodeComponent.from_dict(data, spatial_range=0.2)


def test_component_is_frozen(component):
    with pytest.raises(dataclasses.FrozenInstanceError):
        component.sd = 2.0  # type: ignore[misc]
    assert not component.values.flags.writeable
    assert not component.field.flags.writeable


def test_guards():
    geo = geometry(200)
    codes = np.arange(200, dtype=np.int64)
    field = spatial_field(0, 200, 0.15)
    with pytest.raises(WorldError, match="no policy in region 'R02'"):
        standardise_field(field, codes[geo.region == 0])
    # A field that is constant within each region keeps nothing after the region means.
    flat = dataclasses.replace(field, values=geo.region.astype(float))
    with pytest.raises(WorldError, match="zero variance"):
        standardise_field(flat, codes)
    # Almost all of the variance between regions: the residual keeps less than 1e-6 of it.
    noise = np.where(np.arange(200) % 2 == 0, 2e-4, -2e-4)
    tiny = dataclasses.replace(field, values=100.0 * geo.region + noise)
    with pytest.raises(WorldError, match="reproduced"):
        standardise_field(tiny, codes)
    with pytest.raises(ValueError, match="must lie in"):
        standardise_field(field, np.array([200]))
    with pytest.raises(ValueError, match="integers"):
        standardise_field(field, np.array([0.5]))
    with pytest.raises(TypeError, match="SpatialField"):
        standardise_field(field.values, codes)  # type: ignore[arg-type]
    assert isinstance(field, SpatialField)


def test_view_validation(reference, component):
    frame = reference.view.frame.head(20)
    with pytest.raises(ValueError, match=r"lacks the columns \['postcode'\] needed by the truth"):
        component(FeatureView(frame.drop(columns="postcode")))
    with pytest.raises(ValueError, match="outside the labels"):
        component(FeatureView(frame.assign(postcode="P02001")))
    doubled = frame.copy()
    doubled.insert(0, "postcode", frame["postcode"], allow_duplicates=True)
    with pytest.raises(ValueError, match="exactly one column"):
        component(FeatureView(doubled))
    with pytest.raises(ValueError, match="must lie in"):
        component.evaluate([N_POSTCODES])
    with pytest.raises(ValueError, match="integers"):
        component.evaluate([[0]])


def test_build_validation(reference):
    with pytest.raises(TypeError, match="Reference"):
        build_postcode(0, reference.view, n_postcodes=2000, spatial_range=0.15)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_postcodes"):
        build_postcode(0, reference, n_postcodes=0, spatial_range=0.15)
    with pytest.raises(ValueError, match="spatial_range"):
        build_postcode(0, reference, n_postcodes=2000, spatial_range=0.6)
    with pytest.raises(ValueError, match="target"):
        build_postcode(0, reference, n_postcodes=2000, spatial_range=0.15, target="claims")
    with pytest.raises(ValueError, match="outside the labels of n_postcodes = 200"):
        build_postcode(0, reference, n_postcodes=200, spatial_range=0.15)
    plain = Reference(reference.view.frame.drop(columns="postcode"), reference.exposure)
    with pytest.raises(ValueError, match="lacks the column 'postcode'"):
        build_postcode(0, plain, n_postcodes=2000, spatial_range=0.15)
