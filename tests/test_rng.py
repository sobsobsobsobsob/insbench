import ast
import copy
import hashlib
import hmac
import itertools
import os
import pickle
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import insbench
from insbench import rng
from insbench.portfolio import FEATURES, noise_columns
from insbench.rng import (
    KEYED_STREAM_LABEL,
    MAX_SEED,
    STREAMS,
    Domain,
    KeyedSeed,
    check_seed,
    keyed_entropy,
    name_key,
    sample_stream,
    spawn_key,
    world_stream,
)
from tests._seeds import not_reserved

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


# --- keyed sample streams (spec §14.5.5, §14.5.6; D-160) ---------------------------------

WORLD_REFUSAL = "dgp_seed must not be a KeyedSeed: world streams are never keyed"
PRACTICE_KEY = bytes(range(32))
"""The public practice key 000102...1f (spec §14.5.6)."""
PRACTICE_DESCRIPTOR_SHA256 = "fccd038d3b9b805cd1f6597365d28b73a591b482f669bf66d500bbaf32d2b3a6"
PRACTICE_TASK_KEY = "f08f2df88bd2f21473fa9d48df613bf529f3e9d101df8f59513b7c1ca9d7b13a"
PRACTICE_SEED = 137036052288502636482370491255370861971
"""The sample seed of ``suite-practice`` / ``L2-H01`` under the practice key (spec §14.5.6)."""
DENSITY_KEY = (1, 3217087507, 3232262906)
FRAILTY_KEY = (1, 4074482481)
DENSITY_MESSAGE = "696e7362656e63682e6b657965642d73747265616d2e763100000001bfc0dc13c0a86afa"

# The vectors of E of spec §14.5.6: (seed, stream path, spawn key, E, first raw outputs or None).
KEYED_VECTORS = [
    (
        0,
        ("features", "density"),
        DENSITY_KEY,
        18280096342012274463648316400985504994,
        (12636349799748961800, 5888097396091307723),
    ),
    (
        PRACTICE_SEED,
        ("features", "density"),
        DENSITY_KEY,
        149046670116333885419823486456485798520,
        (4120894166422074530, 7177199756356441878),
    ),
    (PRACTICE_SEED, ("frailty",), FRAILTY_KEY, 202938701701895548091075359184316194754, None),
]


def reference_entropy(seed: int, key: tuple[int, ...]) -> int:
    """E(s, k) of spec §14.5.5, written out with hmac.new, hashlib and struct, apart from rng."""
    message = b"insbench.keyed-stream.v1" + b"".join(struct.pack(">I", word) for word in key)
    mac = hmac.new(int(seed).to_bytes(16, "big"), message, hashlib.sha256)
    return int.from_bytes(mac.digest()[:16], "big")


def direct(entropy: int, key: tuple[int, ...]) -> np.random.Generator:
    """The stream built by hand: Generator(PCG64DXSM(SeedSequence(entropy, spawn_key)))."""
    sequence = np.random.SeedSequence(entropy=entropy, spawn_key=key)
    return np.random.Generator(np.random.PCG64DXSM(sequence))


def raw_words(generator: np.random.Generator, n: int = 4) -> tuple[int, ...]:
    return tuple(int(word) for word in generator.bit_generator.random_raw(n))


def test_practice_sample_seed_derivation():
    # Where the seed of the vectors comes from: T and seed of spec §14.5.3 under the public
    # practice key, written out here with hmac (SUITE-A pins the whole table).
    def mac(key: bytes, *fields: str) -> bytes:
        message = b"\x1f".join(field.encode("ascii") for field in fields)
        return hmac.new(key, message, hashlib.sha256).digest()

    fields = ("insbench.suite.v1", "task", "suite-practice", "L2-H01", PRACTICE_DESCRIPTOR_SHA256)
    task_key = mac(PRACTICE_KEY, *fields)
    assert task_key.hex() == PRACTICE_TASK_KEY
    seed = int.from_bytes(mac(task_key, "insbench.suite.v1", "seed", "0")[:16], "big")
    assert seed == PRACTICE_SEED


def test_keyed_spawn_keys_and_message():
    assert spawn_key(Domain.SAMPLE, "features", "density") == DENSITY_KEY
    assert spawn_key(Domain.SAMPLE, "frailty") == FRAILTY_KEY
    assert KEYED_STREAM_LABEL == b"insbench.keyed-stream.v1"
    message = KEYED_STREAM_LABEL + b"".join(struct.pack(">I", word) for word in DENSITY_KEY)
    assert message.hex() == DENSITY_MESSAGE


@pytest.mark.parametrize(("seed", "path", "key", "entropy", "outputs"), KEYED_VECTORS)
def test_keyed_entropy_vectors(seed, path, key, entropy, outputs):
    assert reference_entropy(seed, key) == entropy  # the table, recomputed independently
    assert keyed_entropy(seed, key) == entropy
    assert keyed_entropy(KeyedSeed(seed), key) == entropy
    assert 0 <= entropy <= MAX_SEED
    stream = sample_stream(KeyedSeed(seed), *path)
    expected = raw_words(direct(entropy, key), 8)
    assert raw_words(stream, 8) == expected
    if outputs is not None:
        assert expected[:2] == outputs


@pytest.mark.parametrize("seed", SEEDS)
def test_check_seed_returns_the_keyed_seed_itself(seed):
    keyed = KeyedSeed(seed)
    assert check_seed(keyed) is keyed
    assert check_seed(keyed, "seed") is keyed
    # check_seed keeps the type whatever the name; world_stream is the one that refuses it.
    assert type(check_seed(keyed, "dgp_seed")) is KeyedSeed
    assert type(check_seed(seed)) is int


@pytest.mark.parametrize("bad", [-1, -(2**130), MAX_SEED + 1, 2**200])
@pytest.mark.parametrize("name", ["seed", "dgp_seed"])
def test_check_seed_validates_a_keyed_seed_as_a_plain_one(bad, name):
    message = f"{name} must be in [0, 2**128 - 1], got {bad}"
    with pytest.raises(ValueError, match=r"must be in \[0, 2\*\*128 - 1\]") as plain:
        check_seed(bad, name)
    assert str(plain.value) == message
    with pytest.raises(ValueError, match=r"must be in \[0, 2\*\*128 - 1\]") as keyed:
        check_seed(KeyedSeed(bad), name)
    assert str(keyed.value) == message
    with pytest.raises(ValueError, match=r"must be in \[0, 2\*\*128 - 1\]") as stream:
        sample_stream(KeyedSeed(bad), "claims")
    assert str(stream.value) == f"seed must be in [0, 2**128 - 1], got {bad}"


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize(
    "path", [("features", "density"), ("frailty",), ("claims",), ("corruption", "errors", "fuel")]
)
def test_keyed_sample_stream_equals_the_direct_construction(seed, path):
    key = (1, *(zlib.crc32(part.encode("ascii")) for part in path))
    assert spawn_key(Domain.SAMPLE, *path) == key
    keyed = raw_words(sample_stream(KeyedSeed(seed), *path), 16)
    assert keyed == raw_words(direct(reference_entropy(seed, key), key), 16)
    # The plain seed is the seed itself, as in v0.4.
    plain = raw_words(sample_stream(seed, *path), 16)
    assert plain == raw_words(direct(seed, key), 16)
    assert keyed != plain


@pytest.mark.parametrize("name", sorted(n for n, d in STREAMS.items() if d is Domain.WORLD))
@pytest.mark.parametrize("seed", [0, 7, MAX_SEED, MAX_SEED + 1, -1])
def test_world_stream_refuses_a_keyed_seed(name, seed):
    # Refused before any validation, with the exact text of spec §14.5.5.
    with pytest.raises(TypeError) as info:
        world_stream(KeyedSeed(seed), name)
    assert str(info.value) == WORLD_REFUSAL
    with pytest.raises(TypeError) as sub:
        world_stream(KeyedSeed(seed), name, "driver_age")
    assert str(sub.value) == WORLD_REFUSAL


def test_sample_stream_hands_the_generator_a_plain_entropy(monkeypatch):
    # The single point every stream passes (rng._generator): a plain seed arrives as the int
    # of v0.4, a keyed seed as E(s, k); the KeyedSeed itself never reaches SeedSequence.
    seen: list[tuple[object, tuple[int, ...]]] = []
    original = rng._generator

    def spy(entropy: int, key: tuple[int, ...]) -> np.random.Generator:
        seen.append((entropy, key))
        return original(entropy, key)

    monkeypatch.setattr(rng, "_generator", spy)
    sample_stream(np.uint64(5), "claims")
    sample_stream(5, "features", "density")
    sample_stream(KeyedSeed(5), "features", "density")
    world_stream(np.int64(5), "lin")
    assert seen == [
        (5, spawn_key(Domain.SAMPLE, "claims")),
        (5, DENSITY_KEY),
        (reference_entropy(5, DENSITY_KEY), DENSITY_KEY),
        (5, spawn_key(Domain.WORLD, "lin")),
    ]
    assert [type(entropy) for entropy, _ in seen] == [int, int, int, int]


def test_keyed_seed_is_the_integer():
    seed = KeyedSeed(2**127 + 12345)
    assert isinstance(seed, int)
    assert seed == 2**127 + 12345
    assert hash(seed) == hash(2**127 + 12345)
    assert str(seed) == str(2**127 + 12345)
    assert not hasattr(seed, "__dict__")  # __slots__ = ()
    # Equal and of equal hash: a mapping cannot tell a keyed seed from a plain one, which is
    # why insbench keys no cache or mapping by a seed (test_no_cache_or_mapping_is_keyed_by_a_seed).
    assert {2**127 + 12345: "plain"}[seed] == "plain"
    # Arithmetic drops the type, so a seed must reach sample_stream unchanged (the spy test of
    # tests/suite/test_keyed.py checks every stream of a task).
    assert type(seed + 0) is int
    assert type(int(seed)) is int


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_keyed_seed_pickles_as_its_class(protocol):
    seed = KeyedSeed(PRACTICE_SEED)
    loaded = pickle.loads(pickle.dumps(seed, protocol=protocol))
    assert type(loaded) is KeyedSeed
    assert loaded == PRACTICE_SEED
    # Plain seeds stay plain.
    assert type(pickle.loads(pickle.dumps(PRACTICE_SEED, protocol=protocol))) is int


def test_keyed_seed_copies_as_its_class():
    seed = KeyedSeed(11)
    assert type(copy.copy(seed)) is KeyedSeed
    assert type(copy.deepcopy(seed)) is KeyedSeed
    assert copy.deepcopy([seed])[0] == 11


def test_keyed_seed_cannot_be_subclassed():
    # The checks of rng are exact (type(value) is KeyedSeed): a subclass would silently
    # give plain sample streams, so it is refused.
    with pytest.raises(TypeError, match="KeyedSeed cannot be subclassed"):
        type("Sub", (KeyedSeed,), {})


@given(
    seed=st.integers(0, MAX_SEED).filter(not_reserved),
    name=st.sampled_from(sorted(n for n, d in STREAMS.items() if d is Domain.SAMPLE)),
    sub=st.from_regex(r"[a-z][a-z0-9_]{0,12}", fullmatch=True),
)
def test_keyed_stream_properties(seed, name, sub):
    key = spawn_key(Domain.SAMPLE, name, sub)
    entropy = keyed_entropy(KeyedSeed(seed), key)
    assert entropy == reference_entropy(seed, key)
    assert 0 <= entropy <= MAX_SEED
    keyed = raw_words(sample_stream(KeyedSeed(seed), name, sub))
    assert keyed == raw_words(direct(entropy, key))
    assert keyed != raw_words(sample_stream(seed, name, sub))
    assert keyed != raw_words(sample_stream(KeyedSeed(seed), name))


# --- no cache or mapping keyed by a seed (spec §14.5.5) ------------------------------------

MEMOISERS = {"cache", "lru_cache"}
"""``functools.cache`` and ``functools.lru_cache``, called or not, by attribute or bare name."""


def _decorator_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _mentions_seed(node: ast.AST) -> bool:
    """Whether an expression uses a name or attribute whose name contains "seed"."""
    return any(
        (isinstance(sub, ast.Name) and "seed" in sub.id.lower())
        or (isinstance(sub, ast.Attribute) and "seed" in sub.attr.lower())
        for sub in ast.walk(node)
    )


def seed_keyed_lookups(tree: ast.AST) -> tuple[int, list[str]]:
    """Return the number of memoised functions and every cache or lookup keyed by a seed.

    Flagged: a function decorated with ``cache`` or ``lru_cache`` that has a parameter whose
    name contains "seed"; and an expression that uses a seed-named value as a key: a subscript
    ``m[...seed...]``, a key of a dict display or dict comprehension, an element of a set
    display or set comprehension, the first argument of ``get``, ``setdefault``, ``pop``,
    ``__getitem__`` or ``__contains__``, and the left side of ``in`` or ``not in``.
    """
    memoised = 0
    found: list[str] = []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            if any(_decorator_name(d) in MEMOISERS for d in node.decorator_list):
                memoised += 1
                args = node.args
                params = [*args.posonlyargs, *args.args, *args.kwonlyargs]
                params += [p for p in (args.vararg, args.kwarg) if p is not None]
                if any("seed" in p.arg.lower() for p in params):
                    found.append(f"{line}: memoised function {node.name} takes a seed")
        elif isinstance(node, ast.Subscript) and _mentions_seed(node.slice):
            found.append(f"{line}: subscript {ast.unparse(node)}")
        elif isinstance(node, ast.Dict) and any(
            k is not None and _mentions_seed(k) for k in node.keys
        ):
            found.append(f"{line}: dict keyed by a seed")
        elif isinstance(node, ast.DictComp) and _mentions_seed(node.key):
            found.append(f"{line}: dict comprehension keyed by a seed")
        elif isinstance(node, ast.Set) and any(_mentions_seed(e) for e in node.elts):
            found.append(f"{line}: set of seeds")
        elif isinstance(node, ast.SetComp) and _mentions_seed(node.elt):
            found.append(f"{line}: set comprehension of seeds")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"get", "setdefault", "pop", "__getitem__", "__contains__"}
            and node.args
            and _mentions_seed(node.args[0])
        ):
            found.append(f"{line}: lookup {ast.unparse(node)}")
        elif (
            isinstance(node, ast.Compare)
            and any(isinstance(op, ast.In | ast.NotIn) for op in node.ops)
            and _mentions_seed(node.left)
        ):
            found.append(f"{line}: membership {ast.unparse(node)}")
    return memoised, found


def test_no_cache_or_mapping_is_keyed_by_a_seed():
    # KeyedSeed(s) == s with equal hashes: a cache keyed by a seed would hand a keyed task
    # the result of the plain one (or the reverse). insbench has none (spec §14.5.5); this
    # static scan of every module of the package keeps it so.
    package = Path(insbench.__file__).parent
    memoised = 0
    found: list[str] = []
    for path in sorted(package.rglob("*.py")):
        count, problems = seed_keyed_lookups(ast.parse(path.read_text(encoding="utf-8")))
        memoised += count
        found += [f"{path.relative_to(package).as_posix()}:{problem}" for problem in problems]
    assert memoised >= 9, "the scan found too few memoised functions: it would be vacuous"
    assert found == []


def test_seed_scan_catches_violations():
    code = (
        "import functools\n"
        "from functools import lru_cache\n"
        "@functools.cache\n"
        "def a(seed): ...\n"
        "@lru_cache(maxsize=4)\n"
        "def b(n, *, dgp_seed=0): ...\n"
        "@functools.lru_cache\n"
        "def fine(n): ...\n"
        "_C = {}\n"
        "def c(task):\n"
        "    _C[task.seed] = 1\n"
        "    _C[(1, task._seed)] = 2\n"
        "    _C.get(sample_seed)\n"
        "    _C.setdefault(seed, 0)\n"
        "    if seed in _C: pass\n"
        "    return {seed: 1}, {dgp_seed}, {s: 1 for s in seeds}, {k: s for k, s in _C.items()}\n"
    )
    memoised, found = seed_keyed_lookups(ast.parse(code))
    assert memoised == 3
    lines = sorted(int(problem.split(":")[0]) for problem in found)
    assert lines == [4, 6, 11, 12, 13, 14, 15, 16, 16]
