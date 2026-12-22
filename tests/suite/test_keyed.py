"""Keyed sample streams in whole tasks (spec §14.5.5, D-160; package KEYED).

A hidden suite task is ``make_task(level, dgp_seed=..., seed=KeyedSeed(s))``. The type must reach
every sample stream through the ``seed: int`` parameters of the generator, and no world
stream. A spy on ``insbench.rng._generator``, the single point where every stream gets its
``SeedSequence``, records the entropy and the spawn key of each stream created while a task is
built and split.

Small portfolios, ``dgp_seed`` 7 and ``seed`` 11 (tuning range, never a reserved world). The
``repr`` of a keyed task (package API) and the refusal of ``Card`` (package CARD5) are tested
with those packages; the unit tests of ``KeyedSeed`` are in ``tests/test_rng.py``.
"""

import hashlib
import hmac
import json
import pickle
import struct
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest

import insbench.rng as rng
from insbench import Dataset, Task, make_task
from insbench.rng import KeyedSeed

DGP_SEED = 7
SEED = 11
N_POLICIES = 500
LEVELS = (0, 1, 2, 3, 4)
SAMPLE_STREAMS = {0: 17, 1: 17, 2: 27, 3: 29, 4: 47}
"""Distinct sample streams of a task at each level's preset, split ``"random"`` included
(spec §14.5.5)."""
WORLD_REFUSAL = "dgp_seed must not be a KeyedSeed: world streams are never keyed"

Call = tuple[int, tuple[int, ...]]


def reference_entropy(seed: int, key: tuple[int, ...]) -> int:
    """E(s, k) of spec §14.5.5, written out with hmac.new, hashlib and struct, apart from rng."""
    message = b"insbench.keyed-stream.v1" + b"".join(struct.pack(">I", word) for word in key)
    mac = hmac.new(int(seed).to_bytes(16, "big"), message, hashlib.sha256)
    return int.from_bytes(mac.digest()[:16], "big")


@dataclass(frozen=True)
class Build:
    """A task, its random split and every stream (entropy, spawn key) created for both."""

    task: Task
    train: Dataset
    test: Dataset
    calls: tuple[Call, ...]

    def world(self) -> list[Call]:
        return [call for call in self.calls if call[1][0] == rng.Domain.WORLD]

    def sample(self) -> list[Call]:
        return [call for call in self.calls if call[1][0] == rng.Domain.SAMPLE]


def build(level: int, seed: int) -> Build:
    calls: list[Call] = []
    original = rng._generator

    def spy(entropy: int, key: tuple[int, ...]) -> np.random.Generator:
        calls.append((entropy, key))
        return original(entropy, key)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rng, "_generator", spy)
        task = make_task(level, n_policies=N_POLICIES, dgp_seed=DGP_SEED, seed=seed)
        train, test = task.split("random", 0.2)
    return Build(task, train, test, tuple(calls))


@pytest.fixture(scope="module")
def pair() -> Callable[[int], tuple[Build, Build]]:
    """The plain and the keyed build of a level, each made once per module."""
    built: dict[int, tuple[Build, Build]] = {}

    def get(level: int) -> tuple[Build, Build]:
        if level not in built:
            built[level] = (build(level, SEED), build(level, KeyedSeed(SEED)))
        return built[level]

    return get


@pytest.mark.parametrize("level", LEVELS)
def test_every_sample_stream_of_a_keyed_task_is_keyed(pair, level):
    plain, keyed = pair(level)
    # The same streams, in the same order and number: the type changes no code path.
    assert [key for _, key in keyed.calls] == [key for _, key in plain.calls]
    assert len({key for _, key in plain.sample()}) == SAMPLE_STREAMS[level]
    # Plain: every sample stream takes the seed itself, a plain int (the code of v0.4).
    assert {(type(entropy), entropy) for entropy, _ in plain.sample()} == {(int, SEED)}
    # Keyed: every sample stream takes E(seed, key), never the seed.
    for entropy, key in keyed.sample():
        assert type(entropy) is int
        assert entropy == reference_entropy(SEED, key)
        assert entropy != SEED
    # World streams: identical calls, the plain dgp_seed.
    assert keyed.world() == plain.world()
    assert plain.world()
    assert {(type(entropy), entropy) for entropy, _ in keyed.world()} == {(int, DGP_SEED)}


@pytest.mark.parametrize("level", LEVELS)
def test_keyed_task_has_the_world_of_the_plain_task(pair, level):
    plain, keyed = pair(level)
    assert type(keyed.task.dgp_seed) is int
    assert json.dumps(keyed.task._world.to_dict(), sort_keys=True) == json.dumps(
        plain.task._world.to_dict(), sort_keys=True
    )
    assert keyed.task.knobs == plain.task.knobs


@pytest.mark.parametrize("level", LEVELS)
def test_keyed_task_draws_another_sample(pair, level):
    plain, keyed = pair(level)
    assert keyed.task.data != plain.task.data
    # Every sample draw changes: each feature, the exposure, the start dates, the claim counts
    # (compared on the clean policies, which at level 4 have no copies) and the split.
    clean_plain = plain.task.clean_data(plain.task.data)
    clean_keyed = keyed.task.clean_data(keyed.task.data)
    assert len(clean_plain) == len(clean_keyed) == N_POLICIES
    assert list(clean_keyed.X.columns) == list(clean_plain.X.columns)
    for column in clean_plain.X.columns:
        assert not clean_keyed.X[column].equals(clean_plain.X[column]), column
    assert not np.array_equal(clean_keyed.exposure, clean_plain.exposure)
    assert not np.array_equal(clean_keyed.start_date, clean_plain.start_date)
    assert not np.array_equal(clean_keyed.claim_count, clean_plain.claim_count)
    assert not np.array_equal(keyed.test.policy_id, plain.test.policy_id)


def test_task_seed_is_the_keyed_seed(pair):
    plain, keyed = pair(0)
    assert type(keyed.task.seed) is KeyedSeed
    assert keyed.task.seed == SEED
    assert type(plain.task.seed) is int


def test_keyed_task_is_deterministic(pair):
    _, keyed = pair(4)
    again = make_task(4, n_policies=N_POLICIES, dgp_seed=DGP_SEED, seed=KeyedSeed(SEED))
    assert again.data == keyed.task.data
    train, test = again.split("random", 0.2)
    assert train == keyed.train
    assert test == keyed.test


@pytest.mark.parametrize("level", [0, 4])
def test_pickle_keeps_the_keyed_seed_and_the_split(pair, level):
    plain, keyed = pair(level)
    for protocol in (2, pickle.HIGHEST_PROTOCOL):
        restored = pickle.loads(pickle.dumps(keyed.task, protocol=protocol))
        assert type(restored.seed) is KeyedSeed
        assert restored.seed == SEED
        assert restored.data == keyed.task.data
        # The split is drawn again after unpickling: from the keyed stream, as before.
        train, test = restored.split("random", 0.2)
        assert train == keyed.train
        assert test == keyed.test
        assert test != plain.test


@pytest.mark.parametrize(
    ("dgp_seed", "seed"), [(KeyedSeed(DGP_SEED), SEED), (KeyedSeed(DGP_SEED), KeyedSeed(SEED))]
)
@pytest.mark.parametrize("level", [0, 4])
def test_a_keyed_world_seed_is_refused(level, dgp_seed, seed):
    with pytest.raises(TypeError) as info:
        make_task(level, n_policies=N_POLICIES, dgp_seed=dgp_seed, seed=seed)
    assert str(info.value) == WORLD_REFUSAL


def test_the_repr_of_a_keyed_task_hides_the_seed() -> None:
    """``Task.__repr__`` of a keyed task shows neither seed and no total (spec §14.5.5)."""
    secret = 137036052288502636482370491255370861971
    keyed = make_task(0, n_policies=200, dgp_seed=3, seed=KeyedSeed(secret))
    plain = make_task(0, n_policies=200, dgp_seed=3, seed=12345)
    assert "seed=<keyed>" in repr(keyed)
    assert str(secret) not in repr(keyed)
    assert str(secret)[:12] not in repr(keyed)
    assert "seed=12345" in repr(plain)


@pytest.mark.parametrize("level", [0, 4])
def test_the_repr_of_a_keyed_task_is_one_line_without_world_or_totals(level: int) -> None:
    """The world seed gives the truth, and a claim total minus the training part the test's."""
    world = 73046221
    keyed = make_task(level, n_policies=500, dgp_seed=world, seed=KeyedSeed(SEED))
    text = repr(keyed)
    assert "\n" not in text
    assert text.endswith("n_policies=500, dgp_seed=<hidden>, seed=<keyed>)")
    assert str(world) not in text
    plain = repr(make_task(4, n_policies=500, dgp_seed=3, seed=1))
    for word in ("claims", "policy-years", "amounts", "defects"):
        assert word in plain
        assert word not in text
