"""Worlds and tasks with ``world_structure = "wide"`` (spec §14.2.1, §14.2.2, §14.2.7-§14.2.9).

DW F2, F3, F4 and F12: no new stream under ``"narrow"``; the documented streams in the
documented order under ``"wide"``, with the v0.4 streams read as in the narrow world; the
crc32 collision test with the new sub-names; ``X`` of a wide task equals that of the narrow
task (D-020); a wide world rebuilds from its card alone. Tuning worlds only (dgp_seed 0-99,
D-157).
"""

import json
from typing import Any

import numpy as np
import pytest

from insbench import make_task
from insbench import world as world_module
from insbench.components import inter as inter_module
from insbench.components import lin as lin_module
from insbench.components import nonlin as nonlin_module
from insbench.components.inter import WIDE_PAIRS
from insbench.components.nonlin import SMOOTH_FEATURES, STEP_FEATURES
from insbench.config import Knobs, resolve_knobs
from insbench.portfolio import (
    CATEGORICAL_FEATURES,
    CATEGORIES,
    FEATURE_RANGE,
    FEATURES,
    NUMERIC_FEATURES,
    noise_columns,
)
from insbench.rng import STREAMS, name_key, world_stream
from insbench.world import World, build_world

LEVELS = (0, 1, 2, 3, 4)
TRUTH_FEATURES = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
COMPONENT_ROOTS = {
    f"{prefix}{name}" for prefix in ("", "sev_", "drift_") for name in ("lin", "nonlin", "inter")
}
N_REF = 20_000
SEED = 2


class _Spy:
    """A generator that records its draws: (stream, method, how many numbers)."""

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


class _Streams:
    """The world streams of the builders: their creation order and their draws."""

    def __init__(self) -> None:
        self.created: list[str] = []
        self.draws: list[tuple[str, str, int]] = []

    def __call__(self, dgp_seed: int, root: str, *sub: str) -> Any:
        name = "/".join((root, *sub))
        self.created.append(name)
        return _Spy(world_stream(dgp_seed, root, *sub), name, self.draws)

    def clear(self) -> None:
        self.created.clear()
        self.draws.clear()

    def components(self) -> list[str]:
        """The created streams of lin, nonlin and inter (all targets), in order."""
        return [name for name in self.created if name.split("/")[0] in COMPONENT_ROOTS]

    def by_stream(self) -> dict[str, list[tuple[str, int]]]:
        out: dict[str, list[tuple[str, int]]] = {}
        for name, method, size in self.draws:
            out.setdefault(name, []).append((method, size))
        return out


@pytest.fixture
def streams(monkeypatch: pytest.MonkeyPatch) -> _Streams:
    spy = _Streams()
    for module in (world_module, lin_module, nonlin_module, inter_module):
        monkeypatch.setattr(module, "world_stream", spy)
    return spy


def _wide(level: int, **overrides: Any) -> Knobs:
    return resolve_knobs(level, {"world_structure": "wide", **overrides})


def _expected_streams(knobs: Knobs, world: World) -> list[str]:
    """The component streams of a wide world in the order of spec §14.2.2."""
    w_lin, w_nonlin, w_inter = knobs.weights
    out: list[str] = []

    def part(prefix: str, candidates: int | None) -> None:
        if w_lin > 0.0:
            out.extend(f"{prefix}lin/{name}" for name in TRUTH_FEATURES)
            if candidates is not None:
                out.extend(f"{prefix}lin/{name}/wide" for name in TRUTH_FEATURES)
        if w_nonlin > 0.0:
            out.extend(f"{prefix}nonlin/{name}" for name in SMOOTH_FEATURES)
            for candidate in range(-1 if candidates is None else candidates):
                suffix = "" if candidate == 0 else f"/c{candidate:02d}"
                out.extend(f"{prefix}nonlin/{name}/wide{suffix}" for name in SMOOTH_FEATURES)
            if knobs.step_share > 0.0:
                out.extend(f"{prefix}nonlin/steps_{name}" for name in STEP_FEATURES)
        if w_inter > 0.0:
            if candidates is not None:
                out.append(f"{prefix}inter/pairs_wide")
            out.extend(f"{prefix}inter/term_{k:02d}" for k in range(1, knobs.n_interactions + 1))

    accepted = (
        0 if world.nonlin is None or world.nonlin.wide is None else world.nonlin.wide.candidate
    )
    part("", accepted + 1)
    part("sev_", 1)  # candidate 0 only
    if knobs.concept_drift > 0.0:
        part("drift_", None)  # no wide stream: the drift world copies the base structure
    return out


# --- crc32 (spec §14.2.2) ----------------------------------------------------------------------

V03_SUB_NAMES = (
    "vehicle_model",
    "postcode",
    "couple_postcode",
    "ghost_density",
    *(f"b{brand:02d}" for brand in range(1, 13)),
    "field",
    "start",
)
V04_SUB_NAMES = (
    "errors",
    "missing",
    "duplicates",
    "licence",
    "history",
    "vehicle",
    "location",
    "auxiliary",
)
V10_SUB_NAMES = ("wide", "pairs_wide", *(f"c{candidate:02d}" for candidate in range(1, 50)))


def test_no_crc32_collision_with_the_wide_sub_names():
    # Written out independently of the code: every root, every sub-name of v0.1-v0.4, and the
    # sub-names of the wide family.
    existing = (
        *FEATURES,
        *(f"couple_{name}" for name in FEATURES),
        *(f"ghost_{name}" for name in FEATURES),
        *(f"steps_{name}" for name in FEATURES),
        *noise_columns(200),
        *(f"term_{number:02d}" for number in range(1, 9)),
        "pairs",
        "triples",
        "exposure",
        "full",
        "partial",
        "random",
    )
    before = {*STREAMS, *existing, *V03_SUB_NAMES, *V04_SUB_NAMES}
    assert len(V10_SUB_NAMES) == 51
    assert {"c01", "c49"} <= set(V10_SUB_NAMES)
    assert set(V10_SUB_NAMES).isdisjoint(before)
    names = before | set(V10_SUB_NAMES)
    keys = {name_key(name) for name in names}
    assert len(keys) == len(names), "CRC-32 collision between stream names"


def test_no_new_root():
    assert not any("wide" in name for name in STREAMS)


# --- streams under "narrow" and "wide" ---------------------------------------------------------


@pytest.mark.parametrize("level", LEVELS)
def test_narrow_worlds_create_no_wide_stream(streams, level):
    build_world(resolve_knobs(level), SEED, n_ref=N_REF)
    assert streams.created
    assert not any(
        name.endswith(("/wide", "/pairs_wide")) or "/wide/" in name for name in streams.created
    )


@pytest.mark.parametrize("level", LEVELS)
def test_wide_streams_in_the_documented_order(streams, level):
    knobs = _wide(level)
    world = build_world(knobs, SEED, n_ref=N_REF)
    assert streams.components() == _expected_streams(knobs, world)
    draws = streams.by_stream()
    for prefix in ("", "sev_"):
        for name in TRUTH_FEATURES:
            if knobs.weights[0] > 0.0:
                assert draws[f"{prefix}lin/{name}/wide"] == [("random", 2)]
        for name in SMOOTH_FEATURES:
            if knobs.weights[1] > 0.0:
                assert draws[f"{prefix}nonlin/{name}/wide"] == [("random", 7)]
        if knobs.weights[2] > 0.0:
            assert draws[f"{prefix}inter/pairs_wide"] == [("random", len(WIDE_PAIRS))]
    # The severity is built after every frequency stream (spec §10.2).
    order = streams.components()
    first = min(i for i, name in enumerate(order) if name.startswith("sev_"))
    assert all(name.startswith(("sev_", "drift_")) for name in order[first:])


@pytest.mark.parametrize("level", LEVELS)
def test_wide_reads_every_v04_stream_with_the_narrow_draws(streams, level):
    narrow = build_world(resolve_knobs(level), SEED, n_ref=N_REF)
    narrow_draws = streams.by_stream()
    narrow_names = streams.components()
    streams.clear()
    wide = build_world(_wide(level), SEED, n_ref=N_REF)
    wide_draws = streams.by_stream()
    for name in narrow_names:
        if name.endswith("/pairs"):
            assert name not in wide_draws  # replaced by pairs_wide
        elif "/term_" not in name:
            assert wide_draws[name] == narrow_draws[name], name
    # A term stream is read exactly as in v0.4 for its pair: the weight, one normal per level
    # of each categorical factor, the sign. The pair is that of the wide selection, so the
    # number of normals follows WIDE_PAIRS, not the whitelist.
    for part, prefix in ((wide, ""), (wide.severity, "sev_")):
        if part.inter is None:
            continue
        for number, term in enumerate(part.inter.terms, start=1):
            expected = [("uniform", 1)]
            expected += [
                ("standard_normal", len(CATEGORIES[n])) for n in term.features if n in CATEGORIES
            ]
            expected += [("random", 1)]
            assert wide_draws[f"{prefix}inter/term_{number:02d}"] == expected
    # The reference sample and everything outside the three components are the same draws.
    for name, draws in narrow_draws.items():
        if name.split("/")[0] not in COMPONENT_ROOTS:
            assert wide_draws[name] == draws, name
    assert narrow.reference_sample()[0].equals(wide.reference_sample()[0])


# --- the world ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tasks() -> dict[tuple[int, str], Any]:
    return {
        (level, structure): make_task(
            level,
            n_policies=1_000,
            dgp_seed=level,
            seed=level + 1,
            overrides={"world_structure": structure},
        )
        for level in LEVELS
        for structure in ("narrow", "wide")
    }


@pytest.mark.parametrize("level", LEVELS)
def test_make_task_with_wide_at_every_level(tasks, level):
    narrow, wide = tasks[level, "narrow"], tasks[level, "wide"]
    assert wide.knobs["world_structure"] == "wide"
    assert narrow.knobs["world_structure"] == "narrow"
    assert {k: v for k, v in wide.knobs.items() if k != "world_structure"} == {
        k: v for k, v in narrow.knobs.items() if k != "world_structure"
    }
    # D-020: the features and exposures do not depend on the structure, bit for bit.
    assert wide.data.X.equals(narrow.data.X)
    np.testing.assert_array_equal(wide.data.exposure, narrow.data.exposure)
    # The truth does.
    assert not np.array_equal(
        wide.truth(on=wide.data)["lambda_true"], narrow.truth(on=narrow.data)["lambda_true"]
    )
    card = wide.card()
    assert len(card.knobs) == 30
    assert card.knobs["world_structure"] == "wide"
    assert card.to_dict()["world"]["knobs"]["world_structure"] == "wide"


@pytest.mark.parametrize("level", LEVELS)
def test_wide_world_components_and_card_keys(tasks, level):
    world = tasks[level, "wide"]._world
    narrow = tasks[level, "narrow"]._world
    data = json.loads(json.dumps(world.to_dict()))
    for part, sub in (
        (world, data["components"]),
        (world.severity, data["severity"]["components"]),
    ):
        if part.lin is not None:
            assert part.lin.wide is not None
            assert set(sub["lin"]["wide"]) == {"active", "level_scale"}
        if part.nonlin is not None:
            assert part.nonlin.wide is not None
            assert set(sub["nonlin"]["wide"]) == {"candidate", "nonlinear_share", "anchors"}
        if part.inter is not None:
            assert part.inter.pairs == "wide"
            assert sub["inter"]["pairs"] == "wide"
    if world.severity.nonlin is not None:
        assert world.severity.nonlin.wide is not None
        assert (
            world.severity.nonlin.wide.candidate,
            world.severity.nonlin.wide.nonlinear_share,
        ) == (
            0,
            None,
        )
    narrow_data = narrow.to_dict()
    for name in ("lin", "nonlin"):
        assert "wide" not in (narrow_data["components"].get(name) or {})
    assert "pairs" not in (narrow_data["components"].get("inter") or {})


@pytest.mark.parametrize("level", LEVELS)
def test_wide_world_rebuilds_from_its_card_alone(tasks, monkeypatch, level):
    task = tasks[level, "wide"]
    world = task._world
    data = json.loads(json.dumps(world.to_dict()))
    clean = task.clean_data(on=task.data).X  # the clean features (level 4 has defects)

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a world rebuilds from its card without streams")

    for module in (world_module, lin_module, nonlin_module, inter_module):
        monkeypatch.setattr(module, "world_stream", forbidden)
    again = World.from_dict(data)
    assert again == world
    assert again.to_dict() == world.to_dict()
    np.testing.assert_array_equal(again.lambda_true(clean), world.lambda_true(clean))
    np.testing.assert_array_equal(again.mu_true(clean), world.mu_true(clean))


def test_the_drift_world_of_a_wide_world_shares_its_structure(tasks):
    world = tasks[4, "wide"]._world
    assert world.knobs.concept_drift > 0.0
    drift = world.timeline.concept_drift
    assert drift is not None
    assert drift.lin is not None
    assert drift.lin.wide is not None
    assert world.lin is not None
    assert world.lin.wide is not None
    assert drift.lin.wide.to_dict() == world.lin.wide.to_dict()
    assert drift.nonlin is not None
    assert drift.nonlin.wide is not None
    assert world.nonlin is not None
    assert world.nonlin.wide is not None
    assert drift.nonlin.wide.candidate == world.nonlin.wide.candidate
    assert drift.nonlin.wide.nonlinear_share is None
    assert drift.nonlin.wide.to_dict()["anchors"] == world.nonlin.wide.to_dict()["anchors"]
    assert drift.inter is not None
    assert world.inter is not None
    assert (drift.inter.pairs, drift.inter.positions) == ("wide", world.inter.positions)


def test_a_drift_world_with_another_structure_is_refused(tasks):
    data = json.loads(json.dumps(tasks[4, "wide"]._world.to_dict()))
    lin = data["timeline"]["concept_drift"]["components"]["lin"]
    lin["wide"]["level_scale"]["fuel"] *= 1.5
    with pytest.raises(ValueError, match="the drift world of a wide world must have the structure"):
        World.from_dict(data)


def test_components_of_the_other_family_are_refused(tasks):
    wide = json.loads(json.dumps(tasks[2, "wide"]._world.to_dict()))
    wide["knobs"]["world_structure"] = "narrow"
    with pytest.raises(ValueError, match="were drawn by the other family"):
        World.from_dict(wide)
    narrow = json.loads(json.dumps(tasks[2, "narrow"]._world.to_dict()))
    narrow["knobs"]["world_structure"] = "wide"
    with pytest.raises(ValueError, match="were drawn by the other family"):
        World.from_dict(narrow)


def test_g_smooth_is_the_same_at_levels_1_to_4():
    # The floor reads g_smooth only, and the reference features do not depend on the level,
    # so one dgp_seed has the same smooth shapes at every level with a nonlin component.
    worlds = [build_world(_wide(level), SEED, n_ref=N_REF) for level in (1, 2, 3, 4)]
    first = worlds[0].nonlin
    assert first is not None
    assert first.wide is not None
    for world in worlds[1:]:
        assert world.nonlin is not None
        assert world.nonlin.wide is not None
        assert world.nonlin.wide.to_dict() == first.wide.to_dict()
        assert [s.to_dict() for s in world.nonlin.smooth] == [s.to_dict() for s in first.smooth]


def test_wide_main_effects_keep_the_core_directions():
    # Spec §14.2.9: the direction of driver_age (down, then up) and bonus_malus (non-decreasing)
    # is guaranteed in a wide world; an inactive feature has no effect.
    ages = np.arange(18.0, 91.0)
    malus = np.arange(50.0, 231.0)
    checked = 0
    for seed in (*range(6), 6, 18, 29):  # the last three have inactive features to check
        world = build_world(_wide(2), seed, n_ref=N_REF)
        effect = world.main_effect("bonus_malus", malus)
        assert (np.diff(effect) >= -1e-12).all(), seed
        effect = world.main_effect("driver_age", ages)
        steps = np.diff(effect)
        steps = np.where(np.abs(steps) <= 1e-12, 0.0, steps)
        signs = [int(s) for s in np.sign(steps) if s != 0]
        assert signs == sorted(signs), seed
        assert world.lin is not None
        assert world.lin.wide is not None
        assert world.nonlin is not None
        assert world.nonlin.wide is not None
        # Features with no step function: lin only, or lin and a smooth shape (density).
        for name in ("licence_years", "vehicle_power", "density"):
            smooth = world.nonlin.wide.anchors.get(name)
            if not world.lin.wide.active[name] and (smooth is None or not smooth.active):
                checked += 1
                values = np.linspace(*map(float, FEATURE_RANGE[name]), 50)
                assert not np.any(
                    world.main_effect(name, values) - world.main_effect(name, values[:1])
                ), (seed, name)
    assert checked > 0
