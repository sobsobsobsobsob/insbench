r"""Hidden seeds: derivation from the master key, relabelling and key handling (internal).

Spec §14.5 (D-159, D-160, D-165). All hidden seeds of a suite derive from one
256-bit master key :math:`K` with HMAC-SHA-256:

* :math:`F(\kappa, f_1, \dots, f_k)` = HMAC-SHA-256 of the fields joined by
  the byte 0x1F (`mac`); every field is non-empty printable ASCII without
  spaces, the first is `SUITE_TAG` and the second the purpose;
* the task key :math:`T = F(K, \text{tag}, \text{"task"}, \text{suite},
  \text{task}, \text{descriptor\_sha256})` (`task_key`), from the
  **recorded** descriptor hash of the definition;
* from :math:`T`: the candidate world seeds (`world_seed`), the sample seed
  (`sample_seed`), the order keys of the relabelling (`relabelling`) and the
  task commitment (`task_commitment`);
* from :math:`K`: the task keys, the key commitment (`key_commitment`) and
  the key of the ledger MAC (`ledger_key`). Nothing else is derived from
  either key (`KEY_PURPOSES`, `TASK_KEY_PURPOSES`).

This is the only module that draws key material (`generate_key`,
``secrets``; D-165). No message of this module contains a key, a task key, a
seed or the input of `parse_key`.
"""

import hashlib
import hmac
import json
import math
import os
import re
import secrets
from typing import TYPE_CHECKING, Final

import numpy as np
from numpy.typing import NDArray

from insbench.config import KNOB_NAMES, resolve_knobs
from insbench.suite._manifest import SuiteMismatch

if TYPE_CHECKING:
    from insbench.suite._definition import SuiteDefinition, TaskSpec

__all__ = [
    "KEY_BYTES",
    "KEY_PURPOSES",
    "MAX_WORLD_ATTEMPTS",
    "PRACTICE_KEY",
    "SUITE_TAG",
    "TASK_KEY_PURPOSES",
    "canonical_json",
    "check_descriptor",
    "check_key",
    "descriptor_sha256",
    "generate_key",
    "key_commitment",
    "ledger_key",
    "mac",
    "parse_key",
    "read_key",
    "relabelling",
    "sample_seed",
    "task_commitment",
    "task_key",
    "u128",
    "world_seed",
    "write_key",
]

SUITE_TAG: Final = "insbench.suite.v1"
"""The first field of every derivation (spec §14.5.1)."""
KEY_PURPOSES: Final = ("task", "commitment", "ledger-mac")
"""The purposes of the master key K: the closed list of D-165."""
TASK_KEY_PURPOSES: Final = ("dgp_seed", "seed", "order", "commitment")
"""The purposes of a task key T: the closed list of D-165."""
MAX_WORLD_ATTEMPTS: Final = 16
"""Candidate world seeds of a hidden task, ``a = 0, ..., 15`` (spec §14.5.3)."""
PRACTICE_KEY: Final = bytes(range(32))
"""The public practice key ``000102...1f`` of the practice suites (D-158); never secret."""
KEY_BYTES: Final = 32
"""Length of a master key and of a task key in bytes."""

_FIELD: Final = re.compile(r"[\x21-\x7e]+")
_FIELD_ERROR: Final = "a derivation field must be non-empty printable ASCII without spaces"
_KEY_TEXT: Final = re.compile(r"[0-9a-fA-F]{64}")
_KEY_ERROR: Final = "the key must be 64 hexadecimal characters"
_KEY_RUN: Final = re.compile(r"[0-9a-fA-F]{32}")  # half a key: also a truncated one
_VARIABLE: Final = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_KEY_ITSELF_ERROR: Final = "give the name of a variable or the path of a file, never the key itself"
_ORDER_KEYS_PER_BLOCK: Final = 4  # one HMAC output is four big-endian uint64 order keys
_ASCII_WHITESPACE: Final = " \t\n\r\x0b\x0c"


def _check_key_bytes(key: object, what: str) -> bytes:
    """Return `key` if it is 32 bytes, else raise; the message never shows the value."""
    if not isinstance(key, bytes):
        raise TypeError(f"{what} must be bytes, got {type(key).__name__}")
    if len(key) != KEY_BYTES:
        raise ValueError(f"{what} must be {KEY_BYTES} bytes long")
    return key


def mac(key: bytes, *fields: str) -> bytes:
    """Return F(key, fields): HMAC-SHA-256 of the fields joined by the byte 0x1F (spec §14.5.1).

    Parameters
    ----------
    key : bytes
        A master key or a task key, 32 bytes.
    *fields : str
        At least one field; each a non-empty string of the characters 0x21 to
        0x7E, so 0x1F never occurs inside a field and the encoding is
        injective.

    Returns
    -------
    bytes
        The 32-byte digest.

    Raises
    ------
    TypeError
        If `key` is not bytes.
    ValueError
        If `key` is not 32 bytes long or a field is empty, holds a space, a
        control character or a character outside ASCII (the message holds no
        value).

    Examples
    --------
    >>> from insbench.suite._keys import PRACTICE_KEY, mac
    >>> mac(PRACTICE_KEY, "insbench.suite.v1", "commitment", "suite-tiny").hex()[:16]
    '655d74962af6584f'
    >>> mac(PRACTICE_KEY, "insbench.suite.v1", "a b")
    Traceback (most recent call last):
        ...
    ValueError: a derivation field must be non-empty printable ASCII without spaces
    """
    _check_key_bytes(key, "the key")
    if not fields:
        raise ValueError(_FIELD_ERROR)
    for field in fields:
        if not isinstance(field, str) or _FIELD.fullmatch(field) is None:
            raise ValueError(_FIELD_ERROR)
    message = b"\x1f".join(field.encode("ascii") for field in fields)
    return hmac.digest(key, message, "sha256")


def _master(key: bytes, purpose: str, *fields: str) -> bytes:
    """Return a derivation of the master key for one of `KEY_PURPOSES`."""
    if purpose not in KEY_PURPOSES:
        raise ValueError(f"unknown purpose of the master key: {purpose!r}")
    return mac(_check_key_bytes(key, "the key"), SUITE_TAG, purpose, *fields)


def _of_task(task_key: bytes, purpose: str, *fields: str) -> bytes:
    """Return a derivation of a task key for one of `TASK_KEY_PURPOSES`."""
    if purpose not in TASK_KEY_PURPOSES:
        raise ValueError(f"unknown purpose of a task key: {purpose!r}")
    return mac(_check_key_bytes(task_key, "the task key"), SUITE_TAG, purpose, *fields)


def u128(digest: bytes) -> int:
    r"""Return the first 16 bytes of a digest as a big-endian integer in ``[0, 2**128)``.

    Parameters
    ----------
    digest : bytes
        At least 16 bytes.

    Returns
    -------
    int
        A seed in the range of `insbench.rng.MAX_SEED`.

    Examples
    --------
    >>> u128(bytes(15) + b"\x01" + bytes(16))
    1
    """
    if len(digest) < 16:
        raise ValueError("u128 needs at least 16 bytes")
    return int.from_bytes(digest[:16], "big")


def canonical_json(value: object) -> bytes:
    """Return the canonical JSON of a value as ASCII bytes (spec §14.5.1).

    Sorted keys, compact separators, ASCII escapes, no NaN or infinity.

    Parameters
    ----------
    value : JSON value
        Nested dicts with string keys, lists, strings, numbers, booleans and
        None.

    Returns
    -------
    bytes
        ``json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False)`` encoded as ASCII.

    Examples
    --------
    >>> canonical_json({"b": [1, 2.5], "a": "x"})
    b'{"a":"x","b":[1,2.5]}'
    """
    text = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    return text.encode("ascii")


def descriptor_sha256(descriptor: object) -> str:
    """Return the SHA-256 hex of the canonical JSON of a descriptor (spec §14.5.2).

    Parameters
    ----------
    descriptor : JSON value
        A task descriptor, as `TaskSpec.descriptor` returns it.

    Returns
    -------
    str
        64 lower-case hexadecimal characters.
    """
    return hashlib.sha256(canonical_json(descriptor)).hexdigest()


def check_descriptor(spec: "TaskSpec") -> None:
    """Check that the running code reproduces the recorded descriptor of a task (spec §14.5.2).

    The three rules: every name of ``spec.knob_names`` is a knob of the
    running insbench; every other running knob has its preset default in
    ``resolve_knobs(level, overrides)``; and, for a hidden task, the SHA-256
    of the canonical descriptor equals the recorded ``descriptor_sha256``.

    Parameters
    ----------
    spec : TaskSpec
        A task of a suite definition.

    Raises
    ------
    SuiteMismatch
        Of kind ``"descriptor"`` when a rule fails.
    """
    if any(name not in KNOB_NAMES for name in spec.knob_names):
        raise SuiteMismatch(spec.task, "descriptor")
    try:
        resolved = resolve_knobs(spec.level, dict(spec.overrides)).to_dict()
        preset = resolve_knobs(spec.level).to_dict()
    except (TypeError, ValueError, NotImplementedError):
        raise SuiteMismatch(spec.task, "descriptor") from None
    recorded = set(spec.knob_names)
    for name in KNOB_NAMES:
        if name not in recorded and resolved[name] != preset[name]:
            raise SuiteMismatch(spec.task, "descriptor")
    if (spec.visibility == "hidden" or spec.descriptor_sha256 is not None) and (
        descriptor_sha256(spec.descriptor()) != spec.descriptor_sha256
    ):
        raise SuiteMismatch(spec.task, "descriptor")


def task_key(key: bytes, spec: "TaskSpec") -> bytes:
    """Return the task key T of a hidden task (spec §14.5.3).

    ``T = F(K, "insbench.suite.v1", "task", suite, task, descriptor_sha256)``
    with the **recorded** ``descriptor_sha256`` of the definition, never one
    recomputed by the running code.

    Parameters
    ----------
    key : bytes
        The master key of the suite, 32 bytes.
    spec : TaskSpec
        A hidden task.

    Returns
    -------
    bytes
        32 bytes.

    Raises
    ------
    ValueError
        If `spec` is not a hidden task with a recorded descriptor hash.
    """
    if spec.visibility != "hidden" or spec.descriptor_sha256 is None:
        raise ValueError(f"task {spec.task} is not a hidden task: it has no task key")
    return _master(key, "task", spec.suite, spec.task, spec.descriptor_sha256)


def world_seed(task_key: bytes, attempt: int) -> int:
    """Return the candidate world seed ``dgp_seed_a`` of a task key (spec §14.5.3).

    Parameters
    ----------
    task_key : bytes
        The task key T.
    attempt : int
        The candidate ``a``, from 0 to ``MAX_WORLD_ATTEMPTS - 1``.

    Returns
    -------
    int
        ``u128(F(T, "insbench.suite.v1", "dgp_seed", str(a)))``.
    """
    if isinstance(attempt, bool) or not isinstance(attempt, int | np.integer):
        raise TypeError(f"attempt must be an int, got {type(attempt).__name__}")
    if not 0 <= int(attempt) < MAX_WORLD_ATTEMPTS:
        raise ValueError(f"attempt must be in 0..{MAX_WORLD_ATTEMPTS - 1}")
    return u128(_of_task(task_key, "dgp_seed", str(int(attempt))))


def sample_seed(task_key: bytes) -> int:
    """Return the sample seed of a task key: ``u128(F(T, tag, "seed", "0"))`` (spec §14.5.3).

    Parameters
    ----------
    task_key : bytes
        The task key T.

    Returns
    -------
    int
        The seed; a hidden task is built with ``seed=KeyedSeed(sample_seed(T))``.
    """
    return u128(_of_task(task_key, "seed", "0"))


def relabelling(task_key: bytes, n: int) -> NDArray[np.int64]:
    """Return the published id of every policy of a hidden task (spec §14.5.4).

    The order keys ``F(T, tag, "order", str(j))``, ``j = 0, 1, ...``, are read
    as consecutive big-endian uint64 keys ``k_0, ..., k_{n-1}`` (four per
    block); policy ``i + 1`` gets the published id ``1 +`` the rank of
    ``k_i``, ties by index.

    Parameters
    ----------
    task_key : bytes
        The task key T.
    n : int
        Number of policies of the task, at least 1.

    Returns
    -------
    numpy.ndarray of int64
        ``published_id[i]`` is the published id of the policy with generator
        id ``i + 1``: a permutation of ``1, ..., n``.

    Examples
    --------
    >>> from insbench.suite._keys import relabelling
    >>> relabelling(bytes(range(32)), 4).dtype
    dtype('int64')
    """
    if isinstance(n, bool) or not isinstance(n, int | np.integer) or int(n) < 1:
        raise ValueError("n must be a positive integer")
    count = int(n)
    blocks = math.ceil(count / _ORDER_KEYS_PER_BLOCK)
    raw = b"".join(_of_task(task_key, "order", str(j)) for j in range(blocks))
    keys = np.frombuffer(raw, dtype=">u8")[:count].astype(np.uint64)
    order = np.argsort(keys, kind="stable")  # ties by index
    published = np.empty(count, dtype=np.int64)
    published[order] = np.arange(1, count + 1, dtype=np.int64)
    return published


def key_commitment(key: bytes, suite: str) -> str:
    """Return the public commitment of a master key: ``hex F(K, tag, "commitment", suite)``.

    Parameters
    ----------
    key : bytes
        The master key, 32 bytes.
    suite : str
        The suite name.

    Returns
    -------
    str
        64 lower-case hexadecimal characters.

    Examples
    --------
    >>> key_commitment(PRACTICE_KEY, "suite-practice")[:16]
    '28edc3e966301270'
    """
    return _master(key, "commitment", suite).hex()


def task_commitment(task_key: bytes) -> str:
    """Return the public commitment of a task key: ``hex F(T, tag, "commitment")``.

    Parameters
    ----------
    task_key : bytes
        The task key T.

    Returns
    -------
    str
        64 lower-case hexadecimal characters.
    """
    return _of_task(task_key, "commitment").hex()


def ledger_key(key: bytes, suite: str) -> bytes:
    """Return the key of the ledger MAC: ``F(K, tag, "ledger-mac", suite)`` (D-169).

    Parameters
    ----------
    key : bytes
        The master key, 32 bytes.
    suite : str
        The suite name.

    Returns
    -------
    bytes
        32 bytes.
    """
    return _master(key, "ledger-mac", suite)


def parse_key(text: str) -> bytes:
    r"""Parse a key written as 64 hexadecimal characters (spec §14.5.7).

    ASCII white space around the text is ignored; upper and lower case are
    accepted.

    Parameters
    ----------
    text : str
        The content of a key file or variable.

    Returns
    -------
    bytes
        The 32-byte key.

    Raises
    ------
    ValueError
        ``"the key must be 64 hexadecimal characters"`` for anything else; the
        text never echoes the input.

    Examples
    --------
    >>> parse_key(" " + bytes(range(32)).hex() + "\n") == PRACTICE_KEY
    True
    >>> parse_key("not a key")
    Traceback (most recent call last):
        ...
    ValueError: the key must be 64 hexadecimal characters
    """
    if not isinstance(text, str):
        raise ValueError(_KEY_ERROR)
    stripped = text.strip(_ASCII_WHITESPACE)
    if _KEY_TEXT.fullmatch(stripped) is None:
        raise ValueError(_KEY_ERROR)
    return bytes.fromhex(stripped)


def read_key(
    *, key_file: str | os.PathLike[str] | None = None, key_env: str | None = None
) -> bytes:
    """Read a key from exactly one of a file and an environment variable (spec §14.5.7).

    Parameters
    ----------
    key_file : str or os.PathLike, optional
        A file that holds the key as 64 hexadecimal characters.
    key_env : str, optional
        The name of an environment variable that holds the key.

    Returns
    -------
    bytes
        The 32-byte key.

    Raises
    ------
    ValueError
        If neither or both sources are given, the variable is not set
        (``"environment variable NAME is not set"``), or the text is not a key
        (`parse_key`; the message never shows the content). An argument that
        may itself be a key is never repeated: the message is then
        ``"give the name of a variable or the path of a file, never the key
        itself"``.
    OSError
        If the file cannot be read.
    """
    if (key_file is None) == (key_env is None):
        raise ValueError("give exactly one of key_file and key_env")
    if key_env is not None:
        text = os.environ.get(key_env)
        if text is None:
            if _VARIABLE.fullmatch(key_env) is None or _KEY_RUN.search(key_env) is not None:
                raise ValueError(_KEY_ITSELF_ERROR)
            raise ValueError(f"environment variable {key_env} is not set")
        return parse_key(text)
    assert key_file is not None
    path = os.fspath(key_file)
    try:
        with open(path, encoding="ascii", errors="replace") as handle:
            content = handle.read()
    except OSError:
        if _KEY_RUN.search(str(path)) is None:
            raise
        content = None  # the error and its context would show the path: raise outside
    if content is None:
        raise ValueError(_KEY_ITSELF_ERROR)
    return parse_key(content)


def check_key(key: bytes, definition: "SuiteDefinition") -> None:
    """Apply the practice rules to a key before any task is built (spec §14.5.7).

    Parameters
    ----------
    key : bytes
        A master key.
    definition : SuiteDefinition
        The suite the key is meant for.

    Raises
    ------
    ValueError
        For a practice suite and a key other than `PRACTICE_KEY`; for a
        non-practice suite and the practice key, or no recorded commitment;
        and when the commitment of the key differs from the recorded one.
    """
    _check_key_bytes(key, "the key")
    suite = definition.suite
    is_practice_key = hmac.compare_digest(key, PRACTICE_KEY)
    if definition.practice:
        if not is_practice_key:
            raise ValueError(
                f"{suite} is a practice suite: only the public practice key is accepted"
            )
    else:
        if is_practice_key:
            raise ValueError(f"the practice key is refused for {suite}")
        if definition.key_commitment is None:
            raise ValueError(f"{suite} has no key commitment yet")
    recorded = definition.key_commitment
    if recorded is None or not hmac.compare_digest(key_commitment(key, suite), recorded):
        raise ValueError(f"the key does not match the key commitment of {suite}")


def generate_key() -> bytes:
    """Return a new master key: 32 bytes from `secrets.token_bytes` (D-165).

    Returns
    -------
    bytes
        32 random bytes.
    """
    return secrets.token_bytes(KEY_BYTES)


def write_key(path: str | os.PathLike[str], key: bytes) -> None:
    """Write a key as 64 lower-case hexadecimal characters to a new file of mode 0600.

    Parameters
    ----------
    path : str or os.PathLike
        The file to create; it must not exist.
    key : bytes
        The 32-byte key.

    Raises
    ------
    FileExistsError
        If `path` exists (``O_EXCL``).
    """
    _check_key_bytes(key, "the key")
    descriptor = os.open(os.fspath(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="ascii", newline="") as handle:
        handle.write(key.hex())
