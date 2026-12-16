"""Tests of the concept-drift world, the timeline of a world and the period truth (spec §12.8).

Until the drift knobs are wired into `resolve_knobs` (the temporary gate of
`insbench.config`), the knobs of these tests are built with
``dataclasses.replace`` on a resolved level and passed to `build_world`
directly.
"""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import integrate

import insbench.components.highcard as highcard_module
import insbench.components.inter as inter_module
import insbench.components.lin as lin_module
import insbench.components.nonlin as nonlin_module
import insbench.components.spatial as spatial_module
import insbench.geography as geography_module
import insbench.world as world_module
from insbench.ceilings import class_ceilings
from insbench.components import FeatureView, Reference
from insbench.components._numerics import combine, combine_weights
from insbench.components.inter import WHITELISTS, build_inter, select_terms
from insbench.config import Knobs, resolve_knobs
from insbench.portfolio import (
    FEATURE_RANGE,
    LINEAR_SIGN,
    NUMERIC_FEATURES,
    linear_design,
    sample_features,
)
from insbench.rng import sample_stream, world_stream
from insbench.timeline import (
    HORIZON,
    LEVEL_TREND,
    N_START_DAYS,
    YEAR_DAYS,
    frozen_time_truth,
    log_rate_coefficients,
    phi,
)
from insbench.world import (
    DRIFT_REFERENCE_KEYS,
    LOG_CLIP,
    MIN_LAMBDA,
    Timeline,
    World,
    build_world,
    reference_sample,
)

DGP_SEED = 5
N_REF = 20_000
LEVEL_3 = {
    "n_vehicle_models": 400,
    "vehicle_model_weight": 0.15,
    "n_postcodes": 2000,
    "spatial_range": 0.15,
    "postcode_weight": 0.15,
}
"""The high-cardinality knobs of the provisional level-3 preset (spec §12.7)."""

# The ends of the drift hold on R by construction (spec §12.8): the standardised predictors
# have sd 1 and beta_0 and beta_1 calibrate the exposure-weighted means, so the identities hold
# up to rounding, a few 1e-16 relative (measured at most 7e-16 at n_ref 200,000). 1e-12 is
# the relative tolerance of the spec's tests.
RTOL = 1e-12


def drift_knobs(level: int = 2, **overrides: Any) -> Knobs:
    """Return resolved knobs of a level with concept drift 1 and inflation 0.1 by default."""
    values: dict[str, Any] = {"concept_drift": 1.0, "inflation": 0.1}
    values.update(overrides)
    return replace(resolve_knobs(level), **values)


@dataclass(frozen=True)
class Case:
    world: World
    X: pd.DataFrame
    exposure: np.ndarray


def _case(knobs: Knobs, dgp_seed: int = DGP_SEED, n_ref: int = N_REF) -> Case:
    world = build_world(knobs, dgp_seed, n_ref=n_ref)
    frame, exposure = world.reference_sample()
    return Case(world, frame, exposure)


@pytest.fixture(scope="module")
def cases() -> dict[int, Case]:
    """The drift worlds of levels 0-2 at concept drift 1 and inflation 0.1, with their R."""
    return {level: _case(drift_knobs(level)) for level in (0, 1, 2)}


@pytest.fixture(scope="module")
def hc_case() -> Case:
    """Level 2 with the vehicle-model and postcode components and concept drift 1."""
    return _case(drift_knobs(2, **LEVEL_3))


@pytest.fixture(scope="module")
def fresh() -> pd.DataFrame:
    """A portfolio drawn from sample streams, unrelated to any reference sample."""
    return sample_features(
        lambda name: sample_stream(23, "features", name), 3_000, dependence_strength=0.5
    )


def _periods(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Random task-like periods: start days 0..1825 and 1..365 days at risk, in years."""
    generator = np.random.default_rng(seed)
    start = generator.integers(0, N_START_DAYS, n) / YEAR_DAYS
    exposure = generator.integers(1, YEAR_DAYS + 1, n) / YEAR_DAYS
    return start, exposure


def _relative(actual: Any, expected: Any) -> float:
    actual, expected = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    return float(np.max(np.abs(actual / expected - 1.0)))


# --- concept_drift = 0 and inflation = 0: v0.2 bit for bit (D-024, D-086) -------------------


class _Spy:
    """A generator that records which methods are called and how many numbers they return."""

    def __init__(self, generator: np.random.Generator, name: str, calls: list[Any]) -> None:
        self._generator = generator
        self._name = name
        self._calls = calls

    def __getattr__(self, method: str) -> Any:
        target = getattr(self._generator, method)

        def call(*args: Any, **kwargs: Any) -> Any:
            out = target(*args, **kwargs)
            self._calls.append((self._name, method, int(np.size(out))))
            return out

        return call


@pytest.fixture
def stream_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, int]]:
    calls: list[tuple[str, str, int]] = []

    def spy(dgp_seed: int, root: str, *sub: str) -> Any:
        return _Spy(world_stream(dgp_seed, root, *sub), "/".join((root, *sub)), calls)

    modules = (
        world_module,
        lin_module,
        nonlin_module,
        inter_module,
        highcard_module,
        spatial_module,
        geography_module,
    )
    for module in modules:
        monkeypatch.setattr(module, "world_stream", spy)
    return calls


def _draws(calls: list[tuple[str, str, int]], root: str) -> dict[str, list[tuple[str, int]]]:
    """Return the draws of the streams of `root`, by sub-stream name."""
    out: dict[str, list[tuple[str, int]]] = {}
    for name, method, size in calls:
        head, _, sub = name.partition("/")
        if head == root:
            out.setdefault(sub, []).append((method, size))
    return out


@pytest.mark.parametrize("level", [0, 1, 2])
def test_zero_drift_builds_nothing(level: int, stream_calls: list[tuple[str, str, int]]) -> None:
    knobs = drift_knobs(level, concept_drift=0.0, inflation=0.0)
    world = build_world(knobs, DGP_SEED, n_ref=2_000)
    assert world.timeline.concept_drift is None
    assert world.timeline == Timeline(concept_drift=None, inflation=0.0)
    assert not any(name.startswith("drift_") for name, _, _ in stream_calls)


@pytest.mark.parametrize("inflation", [0.0, 0.2])
def test_lambda_period_is_lambda_true_without_concept_drift(
    inflation: float, fresh: pd.DataFrame
) -> None:
    world = build_world(
        drift_knobs(2, concept_drift=0.0, inflation=inflation), DGP_SEED, n_ref=N_REF
    )
    lam = world.lambda_true(fresh)
    n = len(fresh)
    start, exposure = _periods(n)
    edges = (
        (start, exposure),
        (np.zeros(n), np.full(n, 1.0 / YEAR_DAYS)),
        (np.full(n, 5.0), np.ones(n)),  # the last periods end exactly at the horizon
        (2.5, exposure),  # a scalar start, as the frozen-time oracle passes it
    )
    for tau, e in edges:
        assert np.array_equal(world.lambda_period(fresh, tau, e), lam)
    a, b = world.log_rate_coefficients(fresh)
    assert not b.any()
    assert not np.signbit(b).any()
    assert np.array_equal(np.maximum(np.exp(a), MIN_LAMBDA), lam)
    rate, mu, slope = world.period_truth(fresh, start, exposure)
    assert np.array_equal(rate, lam)
    assert np.array_equal(mu, world.mu_period(fresh, start, exposure))
    assert np.array_equal(slope, b)


@pytest.mark.parametrize("concept_drift", [0.0, 0.6])
def test_mu_period_is_mu_true_without_inflation(concept_drift: float, fresh: pd.DataFrame) -> None:
    world = build_world(
        drift_knobs(1, concept_drift=concept_drift, inflation=0.0), DGP_SEED, n_ref=N_REF
    )
    mu = world.mu_true(fresh)
    start, exposure = _periods(len(fresh), seed=1)
    for tau in (start, 0.0, 4.0):
        assert np.array_equal(world.mu_period(fresh, tau, exposure), mu)
    assert np.array_equal(world.period_truth(fresh, start, exposure)[1], mu)


def test_truth_knobs_of_time_leave_the_base_world_unchanged(fresh: pd.DataFrame) -> None:
    # The base world, its severity part and the instantaneous truth at tau = 0 do not depend
    # on concept_drift or inflation (spec §12.8): only the timeline differs.
    def without_time(world: World) -> dict[str, Any]:
        description = world.to_dict()
        description.pop("timeline")
        description.pop("knobs")
        description["severity"].pop("knobs", None)
        return description

    base = build_world(drift_knobs(2, concept_drift=0.0, inflation=0.0), DGP_SEED, n_ref=N_REF)
    lam, mu = base.lambda_true(fresh), base.mu_true(fresh)
    for zeta, r in ((0.0, 0.3), (0.4, 0.0), (1.0, 0.1)):
        world = build_world(drift_knobs(2, concept_drift=zeta, inflation=r), DGP_SEED, n_ref=N_REF)
        assert without_time(world) == without_time(base)
        assert np.array_equal(world.lambda_true(fresh), lam)
        assert np.array_equal(world.mu_true(fresh), mu)
        assert np.array_equal(world.pp_true(fresh), base.pp_true(fresh))
        assert world.timeline.inflation == r
        assert (world.timeline.concept_drift is None) == (zeta == 0.0)


# --- the drift world (D-104) -----------------------------------------------------------------


def test_drift_streams_mirror_the_base_streams(stream_calls: list[tuple[str, str, int]]) -> None:
    knobs = drift_knobs(2)
    build_world(knobs, DGP_SEED, n_ref=2_000)
    for root in ("lin", "nonlin"):
        # The same sub-streams with the same draws, in the same order (spec §12.2).
        assert _draws(stream_calls, f"drift_{root}") == _draws(stream_calls, root)
    base, drift = _draws(stream_calls, "inter"), _draws(stream_calls, "drift_inter")
    # No selection: the drift inter reuses the base world's terms (no pairs or triples stream).
    assert set(base) == {"pairs"} | {f"term_{k:02d}" for k in range(1, knobs.n_interactions + 1)}
    assert set(drift) == set(base) - {"pairs"}
    for name, draws in drift.items():
        assert draws == base[name], name
    roots = {name.partition("/")[0] for name, _, _ in stream_calls}
    assert roots & {"drift_highcard", "drift_spatial"} == set()
    # The drift world is built after the severity part (spec §12.3, step 2).
    order = [name for name, _, _ in stream_calls]
    first_drift = min(i for i, name in enumerate(order) if name.startswith("drift_"))
    last_severity = max(i for i, name in enumerate(order) if name.startswith("sev_"))
    assert last_severity < first_drift


@pytest.mark.parametrize(
    ("level", "roots"),
    [(0, {"drift_lin"}), (1, {"drift_lin", "drift_nonlin"})],
)
def test_zero_weights_create_no_drift_stream(
    level: int, roots: set[str], stream_calls: list[tuple[str, str, int]]
) -> None:
    world = build_world(drift_knobs(level), DGP_SEED, n_ref=2_000)
    used = {name.partition("/")[0] for name, _, _ in stream_calls if name.startswith("drift_")}
    assert used == roots
    drift = world.timeline.concept_drift
    assert drift is not None
    assert drift.inter is None
    assert (drift.nonlin is None) == (level == 0)


@pytest.mark.parametrize(("order", "n_terms"), [(2, 3), (3, 2)])
def test_drift_inter_reuses_the_base_terms(order: int, n_terms: int) -> None:
    knobs = drift_knobs(2, interaction_order=order, n_interactions=n_terms)
    world = build_world(knobs, DGP_SEED, n_ref=N_REF)
    drift = world.timeline.concept_drift
    assert world.inter is not None
    assert drift is not None
    assert drift.inter is not None
    assert drift.inter.target == "drift"
    assert world.inter.target == "frequency"
    assert drift.inter.positions == world.inter.positions
    assert world.inter.positions == select_terms(DGP_SEED, order, n_terms)
    assert [term.features for term in drift.inter.terms] == [
        term.features for term in world.inter.terms
    ]
    assert drift.inter.features == world.inter.features
    # The same additive basis (the same features on the same R), new term weights.
    assert [spline.knots.tolist() for spline in drift.inter.splines] == [
        spline.knots.tolist() for spline in world.inter.splines
    ]
    assert all(
        new.weight != old.weight
        for new, old in zip(drift.inter.terms, world.inter.terms, strict=True)
    )
    # The description stores the reused whitelist positions as the index of every term.
    block = world.to_dict()["timeline"]["concept_drift"]["components"]["inter"]
    assert block["target"] == "drift"
    assert [term["index"] - 1 for term in block["terms"]] == list(world.inter.positions)


def test_drift_components_have_the_frequency_directions(cases: dict[int, Case]) -> None:
    drift = cases[2].world.timeline.concept_drift
    assert drift is not None
    assert drift.lin is not None
    assert drift.nonlin is not None
    assert drift.lin.target == drift.nonlin.target == "drift"
    signs = np.sign(drift.lin.coefficients).astype(int).tolist()
    assert signs == [LINEAR_SIGN[name] for name in NUMERIC_FEATURES]
    # density raises the frequency, unlike the severity (spec §10.3)
    density = next(shape for shape in drift.nonlin.smooth if shape.feature == "density")
    assert (np.diff(density.saturated.coef) >= 0.0).all()
    # Independent draws: the drift world is not the base world.
    world = cases[2].world
    assert world.lin is not None
    assert not np.array_equal(drift.lin.coefficients, world.lin.coefficients)


def test_build_inter_positions_are_validated() -> None:
    reference = Reference(*reference_sample(3, n_ref=2_000))
    with pytest.raises(ValueError, match="reuses the base world's terms"):
        build_inter(3, reference, order=2, n_terms=2, target="drift")
    with pytest.raises(ValueError, match="selects no interaction terms"):
        select_terms(3, 2, 2, target="drift")
    with pytest.raises(ValueError, match="2 distinct positions"):
        build_inter(3, reference, order=2, n_terms=2, positions=(1, 1))
    with pytest.raises(ValueError, match="2 distinct positions"):
        build_inter(3, reference, order=3, n_terms=2, positions=(0, len(WHITELISTS[3])))
    with pytest.raises(ValueError, match="2 distinct positions"):
        build_inter(3, reference, order=2, n_terms=2, positions=(0, 1, 2))
    with pytest.raises(TypeError, match="sequence of int"):
        build_inter(3, reference, order=2, n_terms=2, positions=(0, True))
    with pytest.raises(TypeError, match="sequence of int"):
        build_inter(3, reference, order=2, n_terms=2, positions=3)  # type: ignore[arg-type]
    # Given positions replace the selection for any target.
    given = build_inter(3, reference, order=2, n_terms=2, positions=(5, 0))
    assert given.positions == (5, 0)
    assert given.terms[0].features == WHITELISTS[2][5]


# --- the drifting truth on R (spec §12.8, "Log-rate in calendar time") ----------------------


def _log_rate(case: Case, tau: float) -> np.ndarray:
    a, b = case.world.log_rate_coefficients(case.X)
    return np.asarray(a + b * tau)


@pytest.mark.parametrize("level", [0, 1, 2])
def test_ends_of_the_drift_on_the_reference_sample(cases: dict[int, Case], level: int) -> None:
    case = cases[level]
    knobs, drift = case.world.knobs, case.world.timeline.concept_drift
    assert drift is not None
    s, target, trend = knobs.signal_strength, knobs.target_freq, LEVEL_TREND * knobs.concept_drift
    assert drift.kappa == LEVEL_TREND
    assert drift.trend_per_year == trend
    start, end = _log_rate(case, 0.0), _log_rate(case, HORIZON)
    for log_rate, mean in ((start, target), (end, target * math.exp(trend * HORIZON))):
        assert _relative(np.std(log_rate), s) < RTOL
        assert _relative(np.average(np.exp(log_rate), weights=case.exposure), mean) < RTOL
    assert (
        _relative(drift.reference["mean_lambda_weighted_end"], target * math.exp(trend * 6.0))
        < RTOL
    )
    assert abs(np.corrcoef(start, end)[0, 1] - drift.correlation_start_end) < RTOL
    assert drift.reference["n_clipped_end"] == 0
    # At tau = 0 the truth is the world's own: exp(a) floored is lambda_true.
    assert np.array_equal(np.maximum(np.exp(start), MIN_LAMBDA), case.world.lambda_true(case.X))


@pytest.mark.parametrize("level", [0, 1, 2])
def test_dip_between_the_ends_matches_the_stored_statistics(
    cases: dict[int, Case], level: int
) -> None:
    case = cases[level]
    drift = case.world.timeline.concept_drift
    assert drift is not None
    s, c_end = case.world.knobs.signal_strength, drift.correlation_start_end
    # sd_R log lambda = s sqrt((1 - f)^2 + f^2 + 2 f (1 - f) c_end), smallest at f = 1/2.
    for f in np.linspace(0.0, 1.0, 11):
        expected = s * math.sqrt((1 - f) ** 2 + f**2 + 2 * f * (1 - f) * c_end)
        assert _relative(np.std(_log_rate(case, f * HORIZON)), expected) < RTOL
    mid = _log_rate(case, 0.5 * HORIZON)
    assert _relative(drift.reference["sd_log_lambda_mid"], s * math.sqrt((1 + c_end) / 2)) < RTOL
    assert _relative(drift.reference["sd_log_lambda_mid"], np.std(mid)) < RTOL
    assert (
        _relative(
            drift.reference["mean_lambda_weighted_mid"],
            np.average(np.exp(mid), weights=case.exposure),
        )
        < RTOL
    )
    assert list(drift.reference) == list(DRIFT_REFERENCE_KEYS)
    # The Jensen term at mid-horizon: the mean of a mix of two calibrated predictors with less
    # spread is below the trend line.
    trend_line = case.world.knobs.target_freq * math.exp(drift.trend_per_year * 0.5 * HORIZON)
    if c_end < 1.0:
        assert drift.reference["mean_lambda_weighted_mid"] < trend_line


def test_drift_constants_are_those_of_their_definitions(cases: dict[int, Case]) -> None:
    case = cases[2]
    world, drift = case.world, case.world.timeline.concept_drift
    assert drift is not None
    knobs, view = world.knobs, FeatureView(case.X)
    eta_0 = world.eta(case.X)
    own = {
        name: component(view)
        for name, component in (
            ("lin", drift.lin),
            ("nonlin", drift.nonlin),
            ("inter", drift.inter),
        )
        if component is not None
    }
    eta_1 = combine(own, combine_weights(knobs))
    assert _relative(np.std(eta_1), drift.sd_eta) < RTOL
    eta_1 = eta_1 / drift.sd_eta
    assert abs(np.corrcoef(eta_0, eta_1)[0, 1] - drift.rho) < RTOL
    mix = (1 - knobs.concept_drift) * eta_0 + knobs.concept_drift * eta_1
    assert _relative(np.std(mix), drift.mix_sd) < RTOL
    eta_end = mix / drift.mix_sd
    assert abs(np.corrcoef(eta_0, eta_end)[0, 1] - drift.correlation_start_end) < RTOL
    weighted = np.average(np.exp(knobs.signal_strength * eta_end), weights=case.exposure)
    assert abs(drift.beta_end - (math.log(knobs.target_freq) - math.log(weighted))) < RTOL


def test_the_drift_world_does_not_depend_on_concept_drift() -> None:
    # eta~1 does not depend on zeta: a larger zeta moves further towards the same drift world.
    worlds = [
        build_world(drift_knobs(1, concept_drift=z), DGP_SEED, n_ref=N_REF) for z in (0.3, 1.0)
    ]
    blocks = []
    for world in worlds:
        drift = world.timeline.concept_drift
        assert drift is not None
        blocks.append(drift.to_dict())
    for key in ("components", "sd_eta", "rho", "kappa", "shared"):
        assert blocks[0][key] == blocks[1][key], key
    assert blocks[0]["mix_sd"] != blocks[1]["mix_sd"]
    # At zeta = 1 the end is the drift world itself.
    assert blocks[1]["mix_sd"] == 1.0 or abs(blocks[1]["mix_sd"] - 1.0) < RTOL
    assert abs(blocks[1]["correlation_start_end"] - blocks[1]["rho"]) < RTOL


# --- the period truth (spec §12.8, "The truth is the period average", "Inflation") ----------


def _extreme_policies(case: Case) -> np.ndarray:
    """Positions in R of the smallest, the largest and the smallest absolute slope."""
    _, b = case.world.log_rate_coefficients(case.X)
    return np.array([np.argmin(b), np.argmax(b), np.argmin(np.abs(b))])


PERIODS = ((0.0, 1.0 / YEAR_DAYS), (0.0, 1.0), (1.3, 0.25), (2.7, 0.8), (5.0, 1.0))


@pytest.mark.parametrize("level", [0, 2])
def test_lambda_period_is_the_time_average_of_the_rate(cases: dict[int, Case], level: int) -> None:
    case = cases[level]
    rows = _extreme_policies(case)
    frame = case.X.iloc[rows].reset_index(drop=True)
    a, b = case.world.log_rate_coefficients(frame)
    assert b[0] < 0.0 < b[1]
    for tau, e in PERIODS:
        lam = case.world.lambda_period(frame, np.full(3, tau), np.full(3, e))
        for i in range(3):
            # Adaptive quadrature of exp(a + b t) (relative 1e-12, spec §12.8).
            value, error = integrate.quad(
                lambda t, i=i: math.exp(a[i] + b[i] * t), tau, tau + e, epsabs=0.0, epsrel=1e-13
            )
            assert error < 1e-13 * value
            assert _relative(lam[i], value / e) < RTOL, (tau, e, i)


@pytest.mark.parametrize("level", [0, 2])
@pytest.mark.parametrize("concept_drift", [0.0, 1.0])
def test_mu_period_is_the_claim_weighted_mean_price(
    cases: dict[int, Case], level: int, concept_drift: float
) -> None:
    case = cases[level]
    world = case.world
    if concept_drift == 0.0:
        world = build_world(replace(world.knobs, concept_drift=0.0), DGP_SEED, n_ref=N_REF)
    r = world.knobs.inflation
    rows = _extreme_policies(case)
    frame = case.X.iloc[rows].reset_index(drop=True)
    _, b = world.log_rate_coefficients(frame)
    mu = world.mu_true(frame)
    for tau, e in PERIODS:
        period = world.mu_period(frame, np.full(3, tau), np.full(3, e))
        for i in range(3):
            # The claim times have density exp(b t) on the period; the amounts carry (1 + r)^t.
            weight, _ = integrate.quad(
                lambda t, i=i, tau=tau: math.exp(b[i] * (t - tau)),
                tau,
                tau + e,
                epsabs=0.0,
                epsrel=1e-13,
            )
            priced, _ = integrate.quad(
                lambda t, i=i, tau=tau: math.exp(b[i] * (t - tau)) * (1.0 + r) ** t,
                tau,
                tau + e,
                epsabs=0.0,
                epsrel=1e-13,
            )
            assert _relative(period[i], mu[i] * priced / weight) < RTOL, (tau, e, i)


def test_frozen_time_oracle(cases: dict[int, Case], fresh: pd.DataFrame) -> None:
    # The frozen-time oracle of spec §12.12: every test policy at the training mean start time.
    world = cases[2].world
    _, exposure = _periods(len(fresh), seed=2)
    tau_bar = 2.137
    a, b = world.log_rate_coefficients(fresh)
    lam = world.lambda_period(fresh, tau_bar, exposure)
    mu = world.mu_period(fresh, tau_bar, exposure)
    # exp(a + b tau_bar) phi(b e), and mu_true times F at tau_bar, written out.
    z = b * exposure
    assert _relative(lam, np.exp(a + b * tau_bar) * np.expm1(z) / z) < RTOL
    iota = math.log1p(world.knobs.inflation)
    w = (b + iota) * exposure
    factor = np.exp(iota * tau_bar) * (np.expm1(w) / w) / (np.expm1(z) / z)
    assert _relative(mu, world.mu_true(fresh) * factor) < RTOL
    # The helper of insbench.timeline gives the same values, bit for bit.
    frozen = frozen_time_truth(a, b, exposure, tau_bar, world.mu_true(fresh), world.knobs.inflation)
    assert np.array_equal(frozen[0], lam)
    assert np.array_equal(frozen[1], mu)
    assert np.array_equal(frozen[2], lam * mu)


def test_period_truth_is_the_methods_in_one_pass(
    cases: dict[int, Case], fresh: pd.DataFrame
) -> None:
    world = cases[1].world
    start, exposure = _periods(len(fresh), seed=3)
    rate, mu, slope = world.period_truth(fresh, start, exposure)
    assert np.array_equal(rate, world.lambda_period(fresh, start, exposure))
    assert np.array_equal(mu, world.mu_period(fresh, start, exposure))
    assert np.array_equal(slope, world.log_rate_coefficients(fresh)[1])
    a, b = world.log_rate_coefficients(fresh)
    expected = np.maximum(np.exp((a + b * start) + np.log(phi(b * exposure))), MIN_LAMBDA)
    assert np.array_equal(rate, expected)


def test_period_truth_is_a_function_of_each_policy(
    cases: dict[int, Case], fresh: pd.DataFrame
) -> None:
    world = cases[2].world
    start, exposure = _periods(len(fresh), seed=4)
    full = world.period_truth(fresh, start, exposure)
    head = world.period_truth(fresh.head(100), start[:100], exposure[:100])
    for whole, part in zip(full, head, strict=True):
        assert np.array_equal(whole[:100], part)


def test_period_arguments_are_validated(cases: dict[int, Case]) -> None:
    for world in (cases[0].world, build_world(resolve_knobs(0), DGP_SEED, n_ref=2_000)):
        frame = cases[0].X.head(4)
        start, exposure = np.full(4, 1.0), np.full(4, 0.5)
        for method in (world.lambda_period, world.mu_period, world.period_truth):
            with pytest.raises(ValueError, match="length"):
                method(frame, start[:3], exposure)
            with pytest.raises(ValueError, match="length"):
                method(frame, start, exposure[:3])
            with pytest.raises(ValueError, match="start must be >= 0"):
                method(frame, -start, exposure)
            with pytest.raises(ValueError, match=r"exposure must be in \(0, 1\]"):
                method(frame, start, np.zeros(4))
            with pytest.raises(ValueError, match=r"exposure must be in \(0, 1\]"):
                method(frame, start, np.full(4, 1.5))
            with pytest.raises(ValueError, match="horizon"):
                method(frame, np.full(4, 5.6), exposure)
            with pytest.raises(ValueError, match="finite"):
                method(frame, np.full(4, np.nan), exposure)
            with pytest.raises(TypeError, match="real numbers"):
                method(frame, np.array(["a"] * 4), exposure)
            with pytest.raises(TypeError, match="DataFrame"):
                method(frame.to_numpy(), start, exposure)
        # The horizon has a relative margin of 1e-12 (spec §12.8).
        assert np.isfinite(world.lambda_period(frame, np.full(4, 5.0), np.ones(4))).all()


# --- the shared high-cardinality components ---------------------------------------------------


def test_high_cardinality_components_are_shared(
    hc_case: Case, stream_calls: list[tuple[str, str, int]]
) -> None:
    world, drift = hc_case.world, hc_case.world.timeline.concept_drift
    assert drift is not None
    assert drift.shared == ("vehicle_model", "postcode")
    description = drift.to_dict()
    assert list(description["components"]) == ["lin", "nonlin", "inter"]
    assert description["shared"] == ["vehicle_model", "postcode"]
    # The end predictor uses the base world's z_vm and z_pc with the same weights.
    knobs, view = world.knobs, FeatureView(hc_case.X)
    parts = world.components(hc_case.X)
    own = {
        name: component(view)
        for name, component in (
            ("lin", drift.lin),
            ("nonlin", drift.nonlin),
            ("inter", drift.inter),
        )
        if component is not None
    }
    merged = {**own, "vehicle_model": parts["vehicle_model"], "postcode": parts["postcode"]}
    eta_1 = combine(merged, combine_weights(knobs)) / drift.sd_eta
    eta_0 = world.eta(hc_case.X)
    eta_end = ((1.0 - knobs.concept_drift) * eta_0 + knobs.concept_drift * eta_1) / drift.mix_sd
    s = knobs.signal_strength
    expected = log_rate_coefficients(
        world.beta_0,
        drift.beta_end,
        np.clip(s * eta_0, -LOG_CLIP, LOG_CLIP),
        np.clip(s * eta_end, -LOG_CLIP, LOG_CLIP),
        knobs.concept_drift,
        kappa=drift.kappa,
    )
    for mine, theirs in zip(world.log_rate_coefficients(hc_case.X), expected, strict=True):
        assert np.array_equal(mine, theirs)
    # Building it again draws no drift stream for the high-cardinality components.
    build_world(world.knobs, DGP_SEED, n_ref=2_000)
    roots = {name.partition("/")[0] for name, _, _ in stream_calls}
    assert {"drift_lin", "drift_nonlin", "drift_inter", "highcard", "spatial"} <= roots
    assert {root for root in roots if root.startswith("drift_")} == {
        "drift_lin",
        "drift_nonlin",
        "drift_inter",
    }
    # The ends still hold with the shared components.
    trend = math.exp(LEVEL_TREND * knobs.concept_drift * HORIZON)
    for tau, mean in ((0.0, knobs.target_freq), (HORIZON, knobs.target_freq * trend)):
        log_rate = _log_rate(hc_case, tau)
        assert _relative(np.std(log_rate), s) < RTOL
        assert _relative(np.average(np.exp(log_rate), weights=hc_case.exposure), mean) < RTOL


# --- determinism, the description and the round trip ------------------------------------------


@pytest.mark.parametrize("which", ["level 0", "level 2", "hc"])
def test_json_round_trip_reproduces_the_period_truth(
    cases: dict[int, Case], hc_case: Case, fresh: pd.DataFrame, which: str
) -> None:
    case = {"level 0": cases[0], "level 2": cases[2], "hc": hc_case}[which]
    world = case.world
    frame = case.X.head(3_000)
    start, exposure = _periods(len(frame), seed=5)
    clone = World.from_dict(json.loads(json.dumps(world.to_dict())))
    assert clone == world
    assert clone.timeline == world.timeline
    for mine, theirs in zip(
        clone.period_truth(frame, start, exposure),
        world.period_truth(frame, start, exposure),
        strict=True,
    ):
        assert np.array_equal(mine, theirs)
    assert np.array_equal(
        clone.lambda_period(frame, 1.0, exposure), world.lambda_period(frame, 1.0, exposure)
    )
    assert np.array_equal(
        clone.mu_period(frame, start, exposure), world.mu_period(frame, start, exposure)
    )
    if which != "hc":
        assert np.array_equal(
            clone.lambda_period(fresh, 3.0, np.full(len(fresh), 0.5)),
            world.lambda_period(fresh, 3.0, np.full(len(fresh), 0.5)),
        )


def test_building_twice_gives_equal_worlds(cases: dict[int, Case]) -> None:
    world = cases[2].world
    again = build_world(world.knobs, DGP_SEED, n_ref=N_REF)
    assert again == world
    assert again.timeline.concept_drift == world.timeline.concept_drift
    assert build_world(world.knobs, DGP_SEED + 1, n_ref=N_REF) != world


def test_timeline_description(cases: dict[int, Case]) -> None:
    world = cases[2].world
    description = world.to_dict()
    assert list(description)[6:8] == ["components", "timeline"]
    timeline = description["timeline"]
    assert list(timeline) == [
        "origin",
        "start_days",
        "year_days",
        "horizon_years",
        "concept_drift",
        "inflation",
    ]
    assert (timeline["origin"], timeline["start_days"], timeline["year_days"]) == (
        "2021-01-01",
        1826,
        365,
    )
    assert timeline["horizon_years"] == 6.0
    assert timeline["inflation"] == {"rate": 0.1, "log_rate": math.log1p(0.1)}
    block = timeline["concept_drift"]
    assert list(block) == [
        "components",
        "shared",
        "sd_eta",
        "rho",
        "mix_sd",
        "correlation_start_end",
        "beta_end",
        "kappa",
        "trend_per_year",
        "horizon_years",
        "reference",
    ]
    assert all(part["target"] == "drift" for part in block["components"].values())
    assert block["shared"] == []
    assert block["kappa"] == LEVEL_TREND
    assert block["trend_per_year"] == LEVEL_TREND * 1.0
    assert list(block["reference"]) == list(DRIFT_REFERENCE_KEYS)
    json.dumps(description, allow_nan=False)  # strict JSON
    level_0 = cases[0].world.to_dict()["timeline"]["concept_drift"]["components"]
    assert level_0["nonlin"] is None
    assert level_0["inter"] is None


def _broken(world: World, change: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    description: dict[str, Any] = json.loads(json.dumps(world.to_dict()))
    change(description)
    return description


def _timeline(description: dict[str, Any]) -> Any:
    return description["timeline"]


def _drift(description: dict[str, Any]) -> Any:
    return description["timeline"]["concept_drift"]


def test_from_dict_checks_the_timeline(cases: dict[int, Case]) -> None:
    world = cases[2].world
    timeline, drift = _timeline, _drift
    changes: list[tuple[Callable[[dict[str, Any]], None], str]] = [
        (lambda d: d.pop("timeline"), "lacks the key 'timeline'"),
        (lambda d: timeline(d).pop("inflation"), "lacks the key 'inflation'"),
        (lambda d: timeline(d).update(origin="2020-01-01"), "origin"),
        (lambda d: timeline(d).update(start_days=1827), "start_days"),
        (lambda d: timeline(d).update(horizon_years=7.0), "horizon_years"),
        (lambda d: drift(d).update(horizon_years=5.0), "horizon_years"),
        (lambda d: drift(d).pop("beta_end"), "lacks the key 'beta_end'"),
        (lambda d: drift(d).update(kappa=1.5), r"\|kappa\| <= 1"),
        (lambda d: drift(d).update(rho=1.5), "correlation"),
        (lambda d: drift(d).update(mix_sd=0.0), "positive"),
        (lambda d: timeline(d)["inflation"].update(rate=0.2), "knob inflation"),
        (lambda d: timeline(d).update(concept_drift=None), "concept_drift > 0"),
        (lambda d: drift(d)["components"]["lin"].pop("target"), "target 'drift'"),
        (lambda d: drift(d)["components"].update(lin=None), "positive weight"),
    ]
    for change, message in changes:
        with pytest.raises(ValueError, match=message):
            World.from_dict(_broken(world, change))
    # Derived values are ignored on reading.
    clone = World.from_dict(_broken(world, lambda d: drift(d).update(trend_per_year=9.0)))
    assert clone == world
    with pytest.raises(ValueError, match="concept_drift"):
        World.from_dict(_broken(world, lambda d: d["knobs"].update(concept_drift=0.0)))
    other = build_world(replace(world.knobs, n_interactions=2), DGP_SEED, n_ref=N_REF)
    block = world.to_dict()["timeline"]["concept_drift"]["components"]["inter"]
    with pytest.raises(ValueError, match="terms of the world's inter"):
        World.from_dict(_broken(other, lambda d: drift(d)["components"].update(inter=block)))


def test_from_dict_checks_the_shared_components(cases: dict[int, Case], hc_case: Case) -> None:
    # `shared` is derived from the knobs; a description that names other components is
    # refused rather than silently rebuilt (spec §12.8: the hc parts are shared).
    world = hc_case.world
    drift = world.timeline.concept_drift
    assert drift is not None
    assert drift.shared == ("vehicle_model", "postcode")
    assert World.from_dict(_broken(world, lambda d: None)) == world
    for shared in ([], ["vehicle_model"], ["postcode", "vehicle_model"], "vehicle_model"):
        with pytest.raises(ValueError, match="the drift description shares"):
            World.from_dict(_broken(world, lambda d, s=shared: _drift(d).update(shared=s)))
    with pytest.raises(ValueError, match="lacks the key 'shared'"):
        World.from_dict(_broken(world, lambda d: _drift(d).pop("shared")))
    plain = cases[2].world
    with pytest.raises(ValueError, match="the drift description shares"):
        World.from_dict(_broken(plain, lambda d: _drift(d).update(shared=["postcode"])))


def test_world_checks_its_timeline(cases: dict[int, Case]) -> None:
    world = cases[2].world
    drift = world.timeline.concept_drift
    assert drift is not None
    with pytest.raises(TypeError, match="Timeline"):
        replace(world, timeline=world.timeline.to_dict())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="knob inflation"):
        replace(world, timeline=Timeline(concept_drift=drift, inflation=0.0))
    with pytest.raises(ValueError, match="concept_drift > 0"):
        replace(world, timeline=Timeline(concept_drift=None, inflation=0.1))
    with pytest.raises(ValueError, match="built for concept_drift"):
        replace(world, timeline=Timeline(replace(drift, concept_drift=0.5), inflation=0.1))
    with pytest.raises(ValueError, match="concept_drift > 0"):
        replace(
            world,
            knobs=replace(world.knobs, concept_drift=0.0),
            severity=replace(world.severity, knobs=replace(world.knobs, concept_drift=0.0)),
        )
    with pytest.raises(ValueError, match="shares the high-cardinality"):
        replace(world, timeline=Timeline(replace(drift, shared=("postcode",)), inflation=0.1))
    with pytest.raises(ValueError, match="target 'drift'"):
        replace(drift, lin=world.lin)
    with pytest.raises(ValueError, match="at least one"):
        replace(drift, lin=None, nonlin=None, inter=None)
    with pytest.raises(ValueError, match="concept_drift in"):
        replace(drift, concept_drift=0.0)
    with pytest.raises(ValueError, match="in this order"):
        replace(drift, shared=("postcode", "vehicle_model"))
    with pytest.raises(ValueError, match="inflation must be in"):
        Timeline(concept_drift=None, inflation=1.5)
    with pytest.raises(TypeError, match="ConceptDrift"):
        Timeline(concept_drift=drift.to_dict(), inflation=0.1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="real number"):
        Timeline(concept_drift=None, inflation="0.1")  # type: ignore[arg-type]


# --- properties of the drifting truth (spec §12.8) --------------------------------------------


def _feature_grid(feature: str) -> np.ndarray:
    low, high = FEATURE_RANGE[feature]
    if feature == "density":  # the only numeric feature that is not an integer
        return np.geomspace(low, high, 201)
    return np.arange(low, high + 1, dtype=np.float64)


DIRECTIONS = {
    "bonus_malus": 1,
    "density": 1,
    "vehicle_power": 1,
    "vehicle_age": -1,
    "licence_years": -1,
}
TIMES = np.linspace(0.0, HORIZON, 11)


def _direction_report(world: World, base: pd.DataFrame) -> tuple[list[str], int]:
    """Check the directions of the features in no term at 11 times; count broken valleys.

    For a feature in no interaction term (the same terms in both worlds), the part of the log
    rate that depends on it is a conic combination of the two worlds' main effects at every
    time, so the monotone directions hold exactly (spec §12.8, "Directions").
    """
    in_terms = set() if world.inter is None else set(world.inter.features)
    failures: list[str] = []
    broken_valleys = 0
    for feature in ("driver_age", *DIRECTIONS):
        if feature in in_terms:
            continue
        grid = _feature_grid(feature)
        frame = pd.concat([base] * len(grid), ignore_index=True)
        frame[feature] = grid
        if feature == "driver_age":
            frame["licence_years"] = 0  # licence_years <= driver_age - 18 for every age
        a, b = world.log_rate_coefficients(frame)
        for tau in TIMES:
            steps = np.diff(a + b * tau)
            if feature == "driver_age":
                # Unimodal valley: non-increasing, then non-decreasing (not guaranteed).
                signs = np.sign(np.where(np.abs(steps) <= 1e-12, 0.0, steps))
                nonzero = signs[signs != 0]
                broken_valleys += int(np.count_nonzero(np.diff(nonzero) < 0) > 0)
            elif not (DIRECTIONS[feature] * steps >= -1e-12).all():
                failures.append(f"{feature} at tau {tau}")
    return failures, broken_valleys


@pytest.mark.parametrize("level", [0, 1, 2])
def test_directions_of_features_in_no_term_hold_at_every_time(
    cases: dict[int, Case], level: int
) -> None:
    case = cases[level]
    failures, _ = _direction_report(case.world, case.X.head(1))
    assert failures == []


@pytest.mark.slow
def test_directions_on_the_tuning_worlds(record_property: Any) -> None:
    # Spec §12.8, Tests: the directions of the features in no term at 11 times on the 100
    # tuning worlds (dgp_seed 0-99) at the strong setting concept_drift 1, and a report of the
    # unimodality of the driver-age valley, which the construction does not guarantee. About
    # 2.5 minutes (200 worlds at the default n_ref).
    broken = 0
    curves = 0
    for level in (1, 2):
        for dgp_seed in range(100):
            world = build_world(drift_knobs(level), dgp_seed)  # the tuning world itself
            base = reference_sample(dgp_seed, n_ref=1_000)[0].head(1)
            failures, valleys = _direction_report(world, base)
            assert failures == [], (level, dgp_seed)
            broken += valleys
            in_terms = set() if world.inter is None else set(world.inter.features)
            curves += 0 if "driver_age" in in_terms else len(TIMES)
    record_property("broken_driver_age_valleys", f"{broken} of {curves}")
    print(f"driver-age valley not unimodal in {broken} of {curves} curves")


@pytest.mark.parametrize("tau", [0.0, 2.5, HORIZON])
def test_level_0_is_log_linear_at_every_time(cases: dict[int, Case], tau: float) -> None:
    # Both worlds of level 0 are log-linear in X_lin, so the instantaneous rate is too.
    case = cases[0]
    frame = case.X.head(5_000)
    exposure = case.exposure[:5_000]
    a, b = case.world.log_rate_coefficients(frame)
    rate = np.exp(a + b * tau)
    assert class_ceilings(frame, rate, exposure).linear >= 1.0 - 1e-6
    design = linear_design(frame)[0]
    coef, *_ = np.linalg.lstsq(design, a + b * tau, rcond=None)
    assert float(np.max(np.abs(design @ coef - (a + b * tau)))) < 1e-10
