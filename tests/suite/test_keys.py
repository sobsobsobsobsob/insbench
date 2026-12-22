"""Hidden seeds: derivation, descriptor check, relabelling and keys (spec §14.5; package SUITE-A).

The vectors of spec §14.5.6 are pinned in ``tests/suite/vectors.json`` (practice key, public).
Only the public practice key appears in this file; tests that need a key other than it draw
an ephemeral one with `generate_key` and never store it.
"""

import dataclasses
import hashlib
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import insbench.suite._build as build_module
import insbench.suite._definition as definition_module
import insbench.suite._keys as keys_module
from insbench.config import KNOB_NAMES, Knobs, resolve_knobs
from insbench.suite import get_suite
from insbench.suite._build import build_task
from insbench.suite._definition import SuiteDefinition, TaskSpec
from insbench.suite._keys import (
    KEY_PURPOSES,
    MAX_WORLD_ATTEMPTS,
    PRACTICE_KEY,
    SUITE_TAG,
    TASK_KEY_PURPOSES,
    _master,
    _of_task,
    canonical_json,
    check_descriptor,
    check_key,
    descriptor_sha256,
    generate_key,
    key_commitment,
    ledger_key,
    mac,
    parse_key,
    read_key,
    relabelling,
    sample_seed,
    task_commitment,
    task_key,
    u128,
    world_seed,
    write_key,
)
from insbench.suite._manifest import SuiteMismatch
from insbench.task import Task

VECTORS: dict[str, Any] = json.loads(
    (Path(__file__).parent / "vectors.json").read_text(encoding="utf-8")
)
FIELD_ERROR = "a derivation field must be non-empty printable ASCII without spaces"
KEY_ERROR = "the key must be 64 hexadecimal characters"


def practice_spec() -> TaskSpec:
    """The hidden task L2-H01 of suite-practice, as the package definition records it."""
    return get_suite("suite-practice").task("L2-H01")


def unrecorded(spec: TaskSpec, **changes: Any) -> TaskSpec:
    """`spec` with `changes` and the descriptor hash the running code computes for them."""
    changed = dataclasses.replace(spec, descriptor_sha256=None, **changes)
    return dataclasses.replace(changed, descriptor_sha256=descriptor_sha256(changed.descriptor()))


# --- vectors ---------------------------------------------------------------------------------


def test_the_practice_key_is_the_public_one() -> None:
    assert bytes(range(32)) == PRACTICE_KEY
    assert PRACTICE_KEY.hex() == VECTORS["key"]


def test_derivation_vectors() -> None:
    spec = practice_spec()
    descriptor = spec.descriptor()
    assert list(spec.knob_names) == VECTORS["knob_names"]
    assert len(spec.knob_names) == 29
    assert descriptor["knobs_sha256"] == VECTORS["knobs_sha256_level_2"]
    assert canonical_json(descriptor).decode("ascii") == VECTORS["descriptor"]["canonical"]
    assert descriptor_sha256(descriptor) == VECTORS["descriptor_sha256"]
    assert spec.descriptor_sha256 == VECTORS["descriptor_sha256"]  # recorded in the definition
    secret = task_key(PRACTICE_KEY, spec)
    assert secret.hex() == VECTORS["task_key"]
    assert [str(world_seed(secret, a)) for a in (0, 1)] == VECTORS["dgp_seed"]
    assert str(sample_seed(secret)) == VECTORS["seed"]
    assert mac(secret, SUITE_TAG, "order", "0").hex() == VECTORS["order_0"]
    assert relabelling(secret, 8).tolist() == VECTORS["relabelling_8"]
    assert task_commitment(secret) == VECTORS["task_commitment"]
    for suite, value in VECTORS["key_commitment"].items():
        assert key_commitment(PRACTICE_KEY, suite) == value
        assert get_suite(suite).key_commitment == value
    for suite, value in VECTORS["ledger_key"].items():
        assert ledger_key(PRACTICE_KEY, suite).hex() == value


def test_mac_is_hmac_sha256_of_the_joined_fields() -> None:
    expected = hashlib.sha256  # the reference construction, written out
    import hmac

    reference = hmac.new(PRACTICE_KEY, b"insbench.suite.v1\x1fcommitment\x1fsuite-tiny", expected)
    assert mac(PRACTICE_KEY, SUITE_TAG, "commitment", "suite-tiny") == reference.digest()
    assert u128(reference.digest()) == int.from_bytes(reference.digest()[:16], "big")
    assert canonical_json({"b": [1, 2.5], "a": "é"}) == b'{"a":"\\u00e9","b":[1,2.5]}'
    with pytest.raises(ValueError, match="Out of range float"):
        canonical_json({"a": float("nan")})


@pytest.mark.parametrize(
    "fields",
    [
        ("",),
        (SUITE_TAG, ""),
        (SUITE_TAG, "a\x1fb"),
        (SUITE_TAG, "a b"),
        (SUITE_TAG, "café"),
        (SUITE_TAG, "tab\t"),
        (SUITE_TAG, "\x7f"),
        (),
    ],
    ids=["empty", "empty-second", "unit-separator", "space", "non-ascii", "tab", "delete", "none"],
)
def test_mac_refuses_bad_fields(fields: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match=r"^a derivation field") as caught:
        mac(PRACTICE_KEY, *fields)
    assert str(caught.value) == FIELD_ERROR


def test_mac_refuses_bad_keys() -> None:
    with pytest.raises(TypeError, match="bytes"):
        mac(PRACTICE_KEY.hex(), SUITE_TAG)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="32 bytes"):
        mac(PRACTICE_KEY[:16], SUITE_TAG)


def test_field_encoding_is_injective_on_neighbours() -> None:
    tuples = [("ab", "c"), ("a", "bc"), ("abc",), ("a", "b", "c"), ("ab", "c", "d")]
    digests = {mac(PRACTICE_KEY, *fields) for fields in tuples}
    assert len(digests) == len(tuples)


def test_purposes_are_closed_lists() -> None:
    assert KEY_PURPOSES == ("task", "commitment", "ledger-mac")
    assert TASK_KEY_PURPOSES == ("dgp_seed", "seed", "order", "commitment")
    assert MAX_WORLD_ATTEMPTS == 16
    with pytest.raises(ValueError, match="purpose of the master key"):
        _master(PRACTICE_KEY, "seed")
    with pytest.raises(ValueError, match="purpose of a task key"):
        _of_task(PRACTICE_KEY, "task")


def test_world_seed_attempt_range() -> None:
    secret = task_key(PRACTICE_KEY, practice_spec())
    seeds = {world_seed(secret, a) for a in range(MAX_WORLD_ATTEMPTS)}
    assert len(seeds) == MAX_WORLD_ATTEMPTS
    assert sample_seed(secret) not in seeds
    assert all(0 <= seed < 2**128 for seed in seeds)
    for bad in (-1, MAX_WORLD_ATTEMPTS):
        with pytest.raises(ValueError, match="attempt"):
            world_seed(secret, bad)
    with pytest.raises(TypeError, match="attempt"):
        world_seed(secret, True)


# --- descriptor binding ------------------------------------------------------------------------

DESCRIPTOR_CHANGES: dict[str, dict[str, Any]] = {
    "suite": {"suite": "suite-practice2"},
    "task": {"task": "L2-H02", "world": "H02"},
    "level": {"level": 3},
    "n_policies": {"n_policies": 200_001},
    "split kind": {"split_kind": "out_of_time"},
    "test size": {"test_size": "0.25"},
    "a knob": {"overrides": {"frailty_var": 0.25}},
    "knob names": {"knob_names": KNOB_NAMES[:-1]},
    "sample streams": {"sample_streams": "plain"},
    "build": {"build": 2},
    "generator": {"generator": "1.0.1"},
}


@pytest.mark.parametrize("field", list(DESCRIPTOR_CHANGES))
def test_changing_any_descriptor_field_changes_the_task_key_and_both_seeds(field: str) -> None:
    spec = practice_spec()
    other = unrecorded(spec, **DESCRIPTOR_CHANGES[field])
    assert other.descriptor_sha256 != spec.descriptor_sha256
    a, b = task_key(PRACTICE_KEY, spec), task_key(PRACTICE_KEY, other)
    assert a != b
    assert world_seed(a, 0) != world_seed(b, 0)
    assert sample_seed(a) != sample_seed(b)


@dataclasses.dataclass(frozen=True)
class LaterKnobs:
    """The knobs of a later insbench: the 29 of this one and ``colour``."""

    knobs: Knobs
    colour: object

    def to_dict(self) -> dict[str, object]:
        return {**self.knobs.to_dict(), "colour": self.colour}


@pytest.fixture
def later_knob(monkeypatch: pytest.MonkeyPatch) -> str:
    """Play a later insbench that has one knob more, ``colour`` with the default ``"red"``."""

    def resolve(level: int, overrides: Any = None) -> LaterKnobs:
        known = dict(overrides or {})
        colour = known.pop("colour", "red")
        return LaterKnobs(resolve_knobs(level, known), colour)

    for module in (keys_module, definition_module):
        monkeypatch.setattr(module, "KNOB_NAMES", (*KNOB_NAMES, "colour"))
        monkeypatch.setattr(module, "resolve_knobs", resolve)
    return "colour"


def test_a_knob_outside_knob_names_at_its_default_changes_no_seed(later_knob: str) -> None:
    # A knob added after the suite was defined is outside the 29 recorded names: at its default
    # it moves nothing, and the vectors computed without it hold.
    spec = practice_spec()
    assert spec.knob_names == KNOB_NAMES
    assert later_knob in keys_module.KNOB_NAMES
    check_descriptor(spec)
    assert task_key(PRACTICE_KEY, spec).hex() == VECTORS["task_key"]


def test_a_knob_outside_knob_names_off_its_default_is_a_mismatch(later_knob: str) -> None:
    # Rule 2 alone sees it: the descriptor holds the recorded names only, so its hash agrees.
    spec = dataclasses.replace(practice_spec(), overrides={later_knob: "blue"})
    assert descriptor_sha256(spec.descriptor()) == spec.descriptor_sha256
    with pytest.raises(SuiteMismatch) as caught:
        check_descriptor(spec)
    assert caught.value.kind == "descriptor"
    assert str(caught.value) == "L2-H01: descriptor"


@pytest.mark.parametrize(
    "changes",
    [
        {"overrides": {"frailty_var": 0.25}},  # a changed knob in knob_names: rule 3
        {"overrides": {"no_such_knob": 1}},  # an override that this insbench does not know
        {"knob_names": (*VECTORS["knob_names"], "no_such_knob")},  # rule 1
        {"level": 3},  # any other descriptor field: rule 3
    ],
    ids=["knob-in-names", "unknown-override", "unknown-name", "level"],
)
def test_descriptor_check_raises_suite_mismatch(changes: dict[str, Any]) -> None:
    spec = dataclasses.replace(practice_spec(), **changes)
    with pytest.raises(SuiteMismatch) as caught:
        check_descriptor(spec)
    assert caught.value.kind == "descriptor"
    assert str(caught.value) == "L2-H01: descriptor"


def test_the_task_key_comes_from_the_recorded_descriptor() -> None:
    # never from one recomputed by the running code: a preset or a knob that moves makes the
    # descriptor check fail, it does not give another task (D-159)
    spec = practice_spec()
    moved = dataclasses.replace(spec, overrides={"frailty_var": 0.25})
    assert descriptor_sha256(moved.descriptor()) != moved.descriptor_sha256
    assert task_key(PRACTICE_KEY, moved) == task_key(PRACTICE_KEY, spec)


def test_a_hidden_task_without_a_recorded_descriptor_fails_closed() -> None:
    spec = dataclasses.replace(practice_spec(), descriptor_sha256=None)
    with pytest.raises(SuiteMismatch, match="L2-H01: descriptor"):
        check_descriptor(spec)
    with pytest.raises(ValueError, match="L2-H01 is not a hidden task"):
        task_key(PRACTICE_KEY, spec)


def test_task_key_needs_a_hidden_task() -> None:
    with pytest.raises(ValueError, match="not a hidden task"):
        task_key(PRACTICE_KEY, get_suite("suite-practice").task("L2-O01"))


# --- relabelling -------------------------------------------------------------------------------


def test_relabelling_is_a_permutation_that_maps_back_exactly() -> None:
    secret = task_key(PRACTICE_KEY, practice_spec())
    for n in (1, 2, 3, 4, 5, 7, 8, 9, 2000):
        published = relabelling(secret, n)
        assert published.dtype == np.int64
        assert np.array_equal(np.sort(published), np.arange(1, n + 1))
        back = np.empty(n, dtype=np.int64)
        back[published - 1] = np.arange(1, n + 1)  # published id -> generator id
        assert np.array_equal(back[published - 1], np.arange(1, n + 1))
        # the keys are a prefix: a larger n keeps the relative order of the first n policies
        larger = relabelling(secret, n + 5)
        assert np.array_equal(np.argsort(larger[:n]), np.argsort(published))


def test_relabelling_order_is_uncorrelated_with_the_generator_index() -> None:
    n = 200_000
    published = relabelling(task_key(PRACTICE_KEY, practice_spec()), n)
    index = np.arange(1, n + 1, dtype=np.float64)
    rank_correlation = np.corrcoef(index, published.astype(np.float64))[0, 1]
    assert abs(rank_correlation) < 5 / np.sqrt(n)  # about 5 standard errors under independence
    # the first and the last thousand generator ids spread over the whole range
    for block in (published[:1000], published[-1000:]):
        assert abs(float(block.mean()) / n - 0.5) < 0.05


def test_relabelling_refuses_bad_sizes() -> None:
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="positive integer"):
            relabelling(PRACTICE_KEY, bad)


# --- keys ----------------------------------------------------------------------------------------


def non_practice(definition: SuiteDefinition, commitment: str | None) -> SuiteDefinition:
    return dataclasses.replace(
        definition, suite="suite-test", practice=False, key_commitment=commitment
    )


def test_the_four_practice_rules() -> None:
    tiny = get_suite("suite-tiny")
    other = generate_key()  # ephemeral, never stored
    check_key(PRACTICE_KEY, tiny)
    with pytest.raises(ValueError, match="practice suite") as caught:
        check_key(other, tiny)
    assert str(caught.value) == (
        "suite-tiny is a practice suite: only the public practice key is accepted"
    )
    real = non_practice(tiny, key_commitment(other, "suite-test"))
    check_key(other, real)
    with pytest.raises(ValueError, match="refused") as caught:
        check_key(PRACTICE_KEY, real)
    assert str(caught.value) == "the practice key is refused for suite-test"
    with pytest.raises(ValueError, match="no key commitment") as caught:
        check_key(other, non_practice(tiny, None))
    assert str(caught.value) == "suite-test has no key commitment yet"
    with pytest.raises(ValueError, match="does not match") as caught:
        check_key(generate_key(), real)
    assert str(caught.value) == "the key does not match the key commitment of suite-test"


def test_the_practice_key_is_refused_by_a_non_practice_build() -> None:
    tiny = get_suite("suite-tiny")
    real = non_practice(tiny, key_commitment(generate_key(), "suite-test"))
    spec = unrecorded(tiny.task("L0-H01"), suite="suite-test")
    real = dataclasses.replace(real, tasks=(spec,))
    with pytest.raises(ValueError, match="the practice key is refused for suite-test"):
        build_task(spec, key=PRACTICE_KEY, definition=real)


def test_generate_key() -> None:
    first, second = generate_key(), generate_key()
    assert isinstance(first, bytes)
    assert len(first) == 32
    assert first != second


def test_parse_key() -> None:
    text = PRACTICE_KEY.hex()
    assert parse_key(text) == PRACTICE_KEY
    assert parse_key(f" \t{text.upper()}\r\n") == PRACTICE_KEY
    for bad in (
        "",
        text[:-1],
        text + "0",
        "g" + text[1:],
        text[:32] + " " + text[32:],
        "0x" + text,
    ):
        with pytest.raises(ValueError, match="hexadecimal") as caught:
            parse_key(bad)
        assert str(caught.value) == KEY_ERROR


def test_write_key_and_read_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "practice.key"
    write_key(path, PRACTICE_KEY)
    assert path.read_text(encoding="ascii") == PRACTICE_KEY.hex()  # 64 hex, no newline
    if sys.platform != "win32":
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    with pytest.raises(FileExistsError):
        write_key(path, PRACTICE_KEY)
    assert read_key(key_file=path) == PRACTICE_KEY
    monkeypatch.setenv("INSBENCH_TEST_KEY", PRACTICE_KEY.hex())
    assert read_key(key_env="INSBENCH_TEST_KEY") == PRACTICE_KEY
    monkeypatch.delenv("INSBENCH_TEST_KEY")
    with pytest.raises(ValueError, match="is not set") as caught:
        read_key(key_env="INSBENCH_TEST_KEY")
    assert str(caught.value) == "environment variable INSBENCH_TEST_KEY is not set"
    for arguments in ({}, {"key_file": path, "key_env": "X"}):
        with pytest.raises(ValueError, match="exactly one"):
            read_key(**arguments)
    garbage = tmp_path / "garbage.key"
    garbage.write_text("secret-looking-text-that-must-not-be-echoed")
    with pytest.raises(ValueError, match="hexadecimal") as caught:
        read_key(key_file=garbage)
    assert str(caught.value) == KEY_ERROR


def test_read_key_never_repeats_a_key_given_as_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --key-env "$KEY" or --key-file "$KEY": the value in the place of its name (spec §14.5.7)
    monkeypatch.chdir(tmp_path)
    text = PRACTICE_KEY.hex()
    itself = "give the name of a variable or the path of a file, never the key itself"
    letters = "f" + text[1:]  # a valid variable name as well
    shapes = (text, letters, text.upper(), f" {text}\n", text[:-1], text[:40], "0x" + text)
    for value in shapes:
        for arguments in ({"key_env": value}, {"key_file": value}, {"key_file": Path(value)}):
            with pytest.raises(ValueError, match="never the key itself") as caught:
                read_key(**arguments)
            assert str(caught.value) == itself
            assert caught.value.__context__ is None
    with pytest.raises(ValueError, match="never the key itself"):
        read_key(key_env="00 01 02 03")  # no variable name either: not repeated
    # a mistyped path or name is still named
    with pytest.raises(FileNotFoundError, match="absent"):
        read_key(key_file=tmp_path.with_name("absent") / "practice")
    # a file or a variable that exists under such a name is read
    (tmp_path / text).write_text(text, encoding="ascii")
    assert read_key(key_file=text) == PRACTICE_KEY


# --- secrecy of failures -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error", [ValueError, RuntimeError, MemoryError, KeyError, FloatingPointError, OSError]
)
@pytest.mark.parametrize("stage", ["make_task", "split"])
def test_an_injected_failure_reports_only_the_label_and_the_class(
    monkeypatch: pytest.MonkeyPatch, stage: str, error: type[Exception]
) -> None:
    spec = get_suite("suite-tiny").task("L0-H01")
    secret = task_key(PRACTICE_KEY, spec)
    seed, world = sample_seed(secret), world_seed(secret, 0)
    calls: list[str] = []

    def failing(*args: object, **kwargs: Any) -> None:
        calls.append(stage)
        raise error(f"cannot use seed {seed} in world {world}")

    if stage == "make_task":
        monkeypatch.setattr(build_module, "make_task", failing)
    else:
        monkeypatch.setattr(Task, "split", failing)
    with pytest.raises(RuntimeError) as caught:
        build_task(spec, key=PRACTICE_KEY)
    assert calls == [stage]
    assert type(caught.value) is RuntimeError
    assert str(caught.value) == f"task L0-H01: {error.__name__}"
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__
    assert caught.value.__context__ is None  # nor can a logger or debugger walk to the original
    for secret_text in (str(seed), str(world), format(seed, "x"), secret.hex()):
        assert secret_text not in str(caught.value)
