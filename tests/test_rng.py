import itertools
import os
import subprocess
import sys
import zlib
from types import MappingProxyType

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from insbench import rng
from insbench.portfolio import FEATURES, noise_columns
from insbench.rng import (
    MAX_SEED,
    STREAMS,
    Domain,
    check_seed,
    name_key,
    sample_stream,
    spawn_key,
    world_stream,
)

SEEDS = [0, 1, 12345, 2**64 + 7, MAX_SEED]


def make(domain: Domain, seed: int, name: str, *path: str) -> np.random.Generator:
    factory = world_stream if domain is Domain.WORLD else sample_stream
    return factory(seed, name, *path)


def raw(domain: Domain, seed: int, name: str, *path: str, n: int = 4) -> tuple[int, ...]:
    """First n raw 64-bit words of a stream (independent of numpy's distribution code)."""
    words = make(domain, seed, name, *path).bit_generator.random_raw(n)
    return tuple(int(w) for w in words)


def all_registered(dgp_seed: int, seed: int) -> dict[str, tuple[int, ...]]:
    return {
        name: raw(domain, dgp_seed if domain is Domain.WORLD else seed, name)
        for name, domain in STREAMS.items()
    }


# --- determinism and isolation ---------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_same_arguments_give_same_stream(seed):
    for name, domain in STREAMS.items():
        assert raw(domain, seed, name, n=16) == raw(domain, seed, name, n=16)


@pytest.mark.parametrize("seed", SEEDS)
def test_all_streams_distinct_when_both_seeds_are_equal(seed):
    # dgp_seed == seed is the default (0, 0): world and sample streams must still differ.
    outputs = all_registered(dgp_seed=seed, seed=seed)
    assert len(set(outputs.values())) == len(outputs)


def test_adding_a_stream_does_not_change_existing_streams(monkeypatch):
    """v0.0 acceptance: a new named stream leaves every existing stream unchanged."""
    before = all_registered(dgp_seed=3, seed=4)

    extended = {"aaa_new_world": Domain.WORLD, "aaa_new_sample": Domain.SAMPLE, **STREAMS}
    monkeypatch.setattr(rng, "STREAMS", MappingProxyType(extended))

    after = {
        name: raw(domain, 3 if domain is Domain.WORLD else 4, name)
        for name, domain in STREAMS.items()
    }
    assert after == before
    new = {raw(Domain.WORLD, 3, "aaa_new_world"), raw(Domain.SAMPLE, 4, "aaa_new_sample")}
    assert new.isdisjoint(before.values())


def test_stream_does_not_depend_on_creation_order():
    forward = all_registered(dgp_seed=5, seed=6)
    backward = {
        name: raw(domain, 5 if domain is Domain.WORLD else 6, name)
        for name, domain in reversed(list(STREAMS.items()))
    }
    assert forward == backward


def test_world_stream_ignores_sample_seed_and_vice_versa():
    # A world stream is a function of dgp_seed only; a sample stream of seed only.
    for name, domain in STREAMS.items():
        if domain is Domain.WORLD:
            assert all_registered(9, 1)[name] == all_registered(9, 2)[name]
        else:
            assert all_registered(1, 9)[name] == all_registered(2, 9)[name]


def test_sub_streams_are_distinct_and_isolated():
    root = raw(Domain.SAMPLE, 0, "features")
    age = raw(Domain.SAMPLE, 0, "features", "driver_age")
    power = raw(Domain.SAMPLE, 0, "features", "vehicle_power")
    nested = raw(Domain.SAMPLE, 0, "features", "driver_age", "noise")
    assert len({root, age, power, nested}) == 4
    # The same sub-name under the reference sample is a different (world) stream.
    assert raw(Domain.WORLD, 0, "ref", "driver_age") != age


@pytest.mark.parametrize("seed", SEEDS)
def test_domain_is_part_of_the_key(seed):
    key = name_key("features")
    world = rng._generator(seed, (int(Domain.WORLD), key)).bit_generator.random_raw(4)
    sample = rng._generator(seed, (int(Domain.SAMPLE), key)).bit_generator.random_raw(4)
    assert not np.array_equal(world, sample)


def test_spawn_key_layout():
    crc = zlib.crc32
    assert spawn_key(Domain.SAMPLE, "features", "driver_age") == (
        1,
        crc(b"features"),
        crc(b"driver_age"),
    )
    assert spawn_key(Domain.WORLD, "ref") == (0, crc(b"ref"))


def test_python_hash_seed_does_not_matter():
    code = (
        "from insbench.rng import STREAMS, Domain, world_stream, sample_stream\n"
        "for name, d in sorted(STREAMS.items()):\n"
        "    f = world_stream if d is Domain.WORLD else sample_stream\n"
        "    print(name, f(1, name, 'sub').bit_generator.random_raw(2).tolist())\n"
    )
    outputs = set()
    for hash_seed in ("0", "4242"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        result = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
        )
        outputs.add(result.stdout)
    assert len(outputs) == 1


# --- statistical sanity ------------------------------------------------------------


def test_streams_are_uncorrelated():
    # The real guarantee comes from SeedSequence hashing; this is a sanity check that
    # no two registered streams are accidentally the same or linearly related.
    n = 100_000
    bound = 5 / np.sqrt(n)
    draws = {name: make(domain, 0, name).random(n) for name, domain in STREAMS.items()}
    for a, b in itertools.combinations(draws, 2):
        r = np.corrcoef(draws[a], draws[b])[0, 1]
        assert abs(r) < bound, (a, b, r)
    for name, u in draws.items():
        assert abs(u.mean() - 0.5) < 5 * np.sqrt(1 / 12 / n), name


# --- validation ------------------------------------------------------------------


def test_registry_is_read_only_and_well_formed():
    with pytest.raises(TypeError):
        STREAMS["new"] = Domain.WORLD  # type: ignore[index]
    keys = [name_key(name) for name in STREAMS]
    assert len(set(keys)) == len(keys), "CRC-32 collision between registered roots"
    assert all(isinstance(domain, Domain) for domain in STREAMS.values())


# The sub-names that v0.3 introduces (spec §12.2), written out independently of the code.
V03_SUB_NAMES = (
    "vehicle_model",
    "postcode",
    "couple_postcode",
    "ghost_density",
    *(f"b{brand:02d}" for brand in range(1, 13)),
    "field",
    "start",
)

# The sub-names that v0.4 introduces under the root corruption (spec §13.2), written out
# independently of the code. The column names and exposure are sub-names already; select,
# form and value label spawned children, not crc32-keyed sub-streams, so they are not here.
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


def test_no_crc32_collision_among_roots_and_sub_names():
    # Spec §12.2 and §13.2: the collision test covers the new roots and every new sub-name. A key
    # element is compared with the others at its own position only, but one global check
    # over the roots and the sub-names of every version is simpler and stronger.
    existing_sub_names = (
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
    names = {*STREAMS, *existing_sub_names, *V03_SUB_NAMES, *V04_SUB_NAMES}
    assert len(V03_SUB_NAMES) == 18
    assert len(V04_SUB_NAMES) == 8
    assert set(V04_SUB_NAMES).isdisjoint({*STREAMS, *existing_sub_names, *V03_SUB_NAMES})
    assert {"b01", "b12"} <= names
    keys = {name_key(name) for name in names}
    assert len(keys) == len(names), "CRC-32 collision between stream names"


def test_v03_sub_streams_are_distinct():
    # Every new sub-stream of spec §12.2 is a fresh SeedSequence keyed by its own names.
    paths = [
        (Domain.SAMPLE, "features", "vehicle_model"),
        (Domain.SAMPLE, "features", "postcode"),
        (Domain.SAMPLE, "features", "couple_postcode"),
        (Domain.SAMPLE, "features", "ghost_density"),
        (Domain.WORLD, "ref", "vehicle_model"),
        (Domain.WORLD, "ref", "postcode"),
        *((Domain.WORLD, "highcard", "vehicle_model", f"b{b:02d}") for b in range(1, 13)),
        *((Domain.WORLD, "sev_highcard", "vehicle_model", f"b{b:02d}") for b in range(1, 13)),
        (Domain.WORLD, "spatial", "field"),
        (Domain.WORLD, "sev_spatial", "field"),
        (Domain.SAMPLE, "timeline", "start"),
        (Domain.SAMPLE, "claim_times"),
    ]
    outputs = {raw(domain, 0, name, *path) for domain, name, *path in paths}
    assert len(outputs) == len(paths)


def test_drift_streams_differ_from_their_base_counterparts():
    # drift_lin/<feature> must not repeat lin/<feature> (and likewise for nonlin, inter).
    for root in ("lin", "nonlin", "inter"):
        for path in ((), ("driver_age",), ("steps_density",), ("term_01",)):
            drift = raw(Domain.WORLD, 0, f"drift_{root}", *path)
            assert drift != raw(Domain.WORLD, 0, root, *path)
            assert drift != raw(Domain.WORLD, 0, f"sev_{root}", *path)


def test_registry_contents_order_and_domains():
    # Spec §2 (v0.1 roots), §10.2 (v0.2 roots) and §12.2 (v0.3 roots), written out
    # independently of the registry. Append-only: the v0.1 roots keep their order, the
    # v0.2 roots follow, then the v0.3 roots.
    world, sample = Domain.WORLD, Domain.SAMPLE
    assert list(STREAMS.items()) == [
        ("lin", world),
        ("nonlin", world),
        ("inter", world),
        ("ref", world),
        ("features", sample),
        ("exposure", sample),
        ("frailty", sample),
        ("claims", sample),
        ("corruption", sample),
        ("split", sample),
        ("sev_lin", world),
        ("sev_nonlin", world),
        ("sev_inter", world),
        ("amounts", sample),
        ("highcard", world),
        ("sev_highcard", world),
        ("spatial", world),
        ("sev_spatial", world),
        ("drift_lin", world),
        ("drift_nonlin", world),
        ("drift_inter", world),
        ("timeline", sample),
        ("claim_times", sample),
    ]


def test_severity_streams_differ_from_their_frequency_counterparts():
    # sev_lin/<feature> must not repeat lin/<feature> (and likewise for nonlin, inter).
    for root in ("lin", "nonlin", "inter"):
        for path in ((), ("driver_age",), ("pairs",), ("term_01",)):
            assert raw(Domain.WORLD, 0, f"sev_{root}", *path) != raw(Domain.WORLD, 0, root, *path)
    assert raw(Domain.SAMPLE, 0, "amounts") != raw(Domain.SAMPLE, 0, "claims")


def test_unknown_stream_suggests_the_closest_name():
    with pytest.raises(ValueError, match=r"unknown stream 'featurs'\. Did you mean 'features'\?"):
        sample_stream(0, "featurs")


def test_unknown_stream_without_close_match():
    with pytest.raises(ValueError, match="Registered streams:") as info:
        sample_stream(0, "zzzzzz")
    assert "Did you mean" not in str(info.value)


@pytest.mark.parametrize(
    ("factory", "name", "message"),
    [
        (world_stream, "features", "'features' is a sample stream; create it with sample_stream"),
        (sample_stream, "ref", "'ref' is a world stream; create it with world_stream"),
        (sample_stream, "sev_lin", "'sev_lin' is a world stream; create it with world_stream"),
        (sample_stream, "sev_nonlin", "'sev_nonlin' is a world stream"),
        (sample_stream, "sev_inter", "'sev_inter' is a world stream"),
        (world_stream, "amounts", "'amounts' is a sample stream; create it with sample_stream"),
        (sample_stream, "highcard", "'highcard' is a world stream"),
        (sample_stream, "sev_highcard", "'sev_highcard' is a world stream"),
        (sample_stream, "spatial", "'spatial' is a world stream"),
        (sample_stream, "sev_spatial", "'sev_spatial' is a world stream"),
        (sample_stream, "drift_lin", "'drift_lin' is a world stream"),
        (sample_stream, "drift_nonlin", "'drift_nonlin' is a world stream"),
        (sample_stream, "drift_inter", "'drift_inter' is a world stream"),
        (world_stream, "timeline", "'timeline' is a sample stream"),
        (world_stream, "claim_times", "'claim_times' is a sample stream"),
    ],
)
def test_wrong_domain_is_rejected(factory, name, message):
    with pytest.raises(ValueError, match=message):
        factory(0, name)


@pytest.mark.parametrize("bad", ["Driver_age", "driver age", "1st", "", "é", "a-b"])
def test_invalid_names_are_rejected(bad):
    with pytest.raises(ValueError, match="invalid stream name"):
        sample_stream(0, "features", bad)
    with pytest.raises(ValueError, match="invalid stream name"):
        name_key(bad)


def test_non_string_name_is_rejected():
    with pytest.raises(ValueError, match="invalid stream name"):
        name_key(3)  # type: ignore[arg-type]


@pytest.mark.parametrize("good", [0, 1, MAX_SEED, np.int64(5), np.uint64(2**63 + 1)])
def test_valid_seeds(good):
    assert check_seed(good) == int(good)
    assert type(check_seed(good)) is int


@pytest.mark.parametrize("bad", [-1, MAX_SEED + 1, np.int64(-3)])
def test_out_of_range_seeds(bad):
    with pytest.raises(ValueError, match=r"dgp_seed must be in \[0, 2\*\*128 - 1\]"):
        world_stream(bad, "lin")


@pytest.mark.parametrize("bad", [True, 1.0, "1", None, np.float64(2.0)])
def test_non_integer_seeds(bad):
    with pytest.raises(TypeError, match="seed must be an int"):
        sample_stream(bad, "claims")


def test_seed_limit_is_needed():
    """Documents why seeds stop at 2**128 (see the rng module docstring).

    Above that, SeedSequence no longer pads the seed to a fixed block, so a seed and a
    spawn key can trade words and two different streams collapse into one.
    """
    k = name_key("features")
    below = np.random.SeedSequence(0, spawn_key=(1, k)).generate_state(4)
    above = np.random.SeedSequence(2**128, spawn_key=(k,)).generate_state(4)
    assert np.array_equal(below, above)


# --- properties ------------------------------------------------------------------


@given(
    seed=st.integers(0, MAX_SEED),
    other=st.integers(0, MAX_SEED),
    name=st.sampled_from(sorted(STREAMS)),
    sub=st.from_regex(r"[a-z][a-z0-9_]{0,12}", fullmatch=True),
)
def test_stream_properties(seed, other, name, sub):
    domain = STREAMS[name]
    assert raw(domain, seed, name, sub) == raw(domain, seed, name, sub)
    assert raw(domain, seed, name, sub) != raw(domain, seed, name)
    if other != seed:
        assert raw(domain, seed, name, sub) != raw(domain, other, name, sub)
    flipped = Domain(1 - domain)
    key = (int(flipped), *spawn_key(domain, name, sub)[1:])
    assert raw(domain, seed, name, sub) != tuple(
        int(w) for w in rng._generator(seed, key).bit_generator.random_raw(4)
    )
