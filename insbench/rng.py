"""Named, independent random streams.

Every random draw in insbench comes from a stream created by this module. A
stream is identified by its domain, a registered root name and an optional path
of sub-names, and is seeded as::

    SeedSequence(entropy=seed, spawn_key=(domain, crc32(root), crc32(sub), ...))

Guarantees
----------
* **Two seeds, two domains.** World streams are fed by ``dgp_seed`` and define
  the world (coefficients, functions, interaction pairs, reference sample).
  Sample streams are fed by ``seed`` and draw the portfolio from that world. The
  domain is part of the spawn key, so world and sample streams never coincide,
  even when ``dgp_seed == seed``.
* **Isolation.** A stream depends only on its seed, domain and names, not on
  which other streams exist or the order in which they are created. Adding a
  component therefore never changes the output of existing components: the
  roots of v0.2 and v0.3 were appended without changing a draw of v0.1 or
  v0.2.
* **No salted hashing.** Names are keyed with ``zlib.crc32``; the built-in
  ``hash()`` is salted per process and is never used.
* **Unambiguous seeding.** Seeds are limited to ``[0, 2**128)``. In that range
  ``SeedSequence`` pads the seed to a fixed four-word block before appending the
  spawn key, so distinct (seed, key) pairs give distinct inputs. Larger seeds
  would make the encoding ambiguous: ``(0, key=(1, k))`` and ``(2**128,
  key=(k,))`` produce the same stream.
* **Explicit bit generator.** Streams use ``PCG64DXSM`` by name; the bit
  generator behind ``numpy.random.default_rng`` may change between numpy
  releases.
* **Keyed sample streams** (spec §14.5.5, D-160; internal, for the hidden
  tasks of a suite only). A sample seed of type `KeyedSeed` gives every sample
  stream the entropy ``keyed_entropy(seed, key)``, the first 128 bits of
  HMAC-SHA-256 keyed by the seed over the stream's spawn key, instead of the
  seed itself; the spawn key, the bit generator and the domains are unchanged.
  World streams refuse a `KeyedSeed`. A plain integer seed runs exactly the
  code above.

Only the raw bit streams are guaranteed stable by numpy (NEP 19). Distribution
methods such as ``Generator.gamma`` may change between numpy releases; the
golden tests run at both ends of the supported numpy range to detect that.
"""

import difflib
import hmac
import re
import zlib
from collections.abc import Mapping
from enum import IntEnum
from types import MappingProxyType
from typing import Final, final

import numpy as np

__all__ = [
    "KEYED_STREAM_LABEL",
    "MAX_SEED",
    "STREAMS",
    "Domain",
    "KeyedSeed",
    "check_seed",
    "keyed_entropy",
    "name_key",
    "sample_stream",
    "spawn_key",
    "world_stream",
]


class Domain(IntEnum):
    """Which seed feeds a stream.

    The integer value is the first element of the stream's spawn key and must
    never change.
    """

    WORLD = 0
    """Fed by ``dgp_seed``: everything that defines the world."""

    SAMPLE = 1
    """Fed by ``seed``: everything drawn from a fixed world."""


MAX_SEED: Final[int] = 2**128 - 1
"""Largest accepted value of ``dgp_seed`` and ``seed``."""

STREAMS: Final[Mapping[str, Domain]] = MappingProxyType(
    {
        # World streams (dgp_seed).
        "lin": Domain.WORLD,  # linear and one-hot effects
        "nonlin": Domain.WORLD,  # smooth shapes and step functions
        "inter": Domain.WORLD,  # interaction terms and their pairs
        "ref": Domain.WORLD,  # reference sample used for normalisation and beta_0
        # Sample streams (seed).
        "features": Domain.SAMPLE,  # policy features, one sub-stream per feature
        "exposure": Domain.SAMPLE,
        "frailty": Domain.SAMPLE,  # unobserved heterogeneity Theta
        "claims": Domain.SAMPLE,  # claim counts
        "corruption": Domain.SAMPLE,  # data-quality defects (v0.4)
        "split": Domain.SAMPLE,  # train/test splits
        # v0.2 (appended; spec §10.2).
        "sev_lin": Domain.WORLD,  # linear and one-hot effects of the true severity
        "sev_nonlin": Domain.WORLD,  # smooth shapes and step functions of the true severity
        "sev_inter": Domain.WORLD,  # interaction terms of the true severity
        "amounts": Domain.SAMPLE,  # claim sizes, one draw per claim
        # v0.3 (appended; spec §12.2).
        "highcard": Domain.WORLD,  # vehicle-model draws, one sub-stream per brand
        "sev_highcard": Domain.WORLD,  # vehicle-model effects of the true severity
        "spatial": Domain.WORLD,  # random field of the postcode effect
        "sev_spatial": Domain.WORLD,  # random field of the severity postcode effect
        "drift_lin": Domain.WORLD,  # concept drift: the drift world's lin component
        "drift_nonlin": Domain.WORLD,  # concept drift: the drift world's nonlin component
        "drift_inter": Domain.WORLD,  # concept drift: the drift world's inter terms
        "timeline": Domain.SAMPLE,  # start days of the policies
        "claim_times": Domain.SAMPLE,  # claim times, one draw per claim
    }
)
"""Registry of stream roots and their domains.

Append only: a root's name determines its stream, so never rename a root, move
it to another domain, or reuse a retired name. New roots go at the end.

World roots: ``lin``, ``nonlin``, ``inter``, ``ref`` (v0.1), ``sev_lin``,
``sev_nonlin``, ``sev_inter`` (v0.2) and ``highcard``, ``sev_highcard``,
``spatial``, ``sev_spatial``, ``drift_lin``, ``drift_nonlin``, ``drift_inter``
(v0.3). Sample roots: ``features``, ``exposure``, ``frailty``, ``claims``,
``corruption`` (reserved for v0.4), ``split`` (v0.1), ``amounts`` (v0.2) and
``timeline``, ``claim_times`` (v0.3).
"""

_NAME_RE: Final = re.compile(r"[a-z][a-z0-9_]*")

KEYED_STREAM_LABEL: Final = b"insbench.keyed-stream.v1"
"""Prefix of the HMAC message of a keyed sample stream (spec §14.5.5); never changes."""


@final
class KeyedSeed(int):
    """A sample seed whose streams take their entropy from HMAC-SHA-256 (D-160; internal).

    ``KeyedSeed(s)`` is the integer ``s``: it compares and hashes like ``s``
    and passes through every ``seed: int`` parameter unchanged, because
    `check_seed` returns it as it is. A sample stream with spawn key ``key``
    created from it is
    ``Generator(PCG64DXSM(SeedSequence(entropy=keyed_entropy(s, key),
    spawn_key=key)))`` instead of ``SeedSequence(entropy=s, ...)``, so that
    the state of one stream reveals neither ``s`` nor another stream.
    `world_stream` refuses it. Used only by ``insbench.suite`` for the hidden
    tasks of a suite (spec §14.5.5).

    Because ``KeyedSeed(s) == s`` and their hashes are equal, no cache or
    mapping in insbench may be keyed by a seed. Arithmetic on a `KeyedSeed`
    returns a plain ``int``. The class cannot be subclassed: the type checks
    of this module are exact.

    Examples
    --------
    >>> from insbench.rng import KeyedSeed, sample_stream
    >>> seed = KeyedSeed(7)
    >>> seed == 7, hash(seed) == hash(7)
    (True, True)
    >>> keyed = sample_stream(seed, "claims").bit_generator.random_raw(2)
    >>> plain = sample_stream(7, "claims").bit_generator.random_raw(2)
    >>> bool((keyed == plain).any())
    False
    """

    __slots__ = ()

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("KeyedSeed cannot be subclassed")


def keyed_entropy(seed: int, key: tuple[int, ...]) -> int:
    r"""Return the entropy of a keyed sample stream, :math:`E(s, k)` of spec §14.5.5.

    Parameters
    ----------
    seed : int
        Sample seed, in ``[0, MAX_SEED]``.
    key : tuple of int
        Spawn key of the stream, ``(1, crc32(root), crc32(sub), ...)``; every
        element in ``[0, 2**32)``.

    Returns
    -------
    int
        The first 16 bytes, big-endian, of HMAC-SHA-256 with the key `seed`
        as 16 bytes big-endian and the message `KEYED_STREAM_LABEL` followed
        by each element of `key` as 4 bytes big-endian; in ``[0, 2**128)``.
    """
    message = KEYED_STREAM_LABEL + b"".join(word.to_bytes(4, "big") for word in key)
    return int.from_bytes(hmac.digest(seed.to_bytes(16, "big"), message, "sha256")[:16], "big")


def check_seed(value: object, name: str = "seed") -> int:
    """Validate a seed and return it as a Python ``int``.

    Parameters
    ----------
    value : object
        Candidate seed. Python and numpy integers are accepted; ``bool`` is not.
    name : str, default "seed"
        Argument name used in error messages.

    Returns
    -------
    int
        The seed, in ``[0, MAX_SEED]``: `value` itself if it is a
        `KeyedSeed`, otherwise ``int(value)``.

    Raises
    ------
    TypeError
        If `value` is not an integer.
    ValueError
        If `value` is outside ``[0, MAX_SEED]``.
    """
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    seed = int(value)
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"{name} must be in [0, 2**128 - 1], got {seed}")
    if type(value) is KeyedSeed:
        return value  # the type carries the keyed derivation to sample_stream (spec §14.5.5)
    return seed


def name_key(name: str) -> int:
    """Return the 32-bit key of a stream name.

    Parameters
    ----------
    name : str
        Lower-case ASCII identifier: a letter followed by letters, digits or
        underscores.

    Returns
    -------
    int
        CRC-32 of the name's ASCII bytes, in ``[0, 2**32)``.

    Raises
    ------
    ValueError
        If `name` is not a valid identifier.
    """
    if not isinstance(name, str) or _NAME_RE.fullmatch(name) is None:
        raise ValueError(
            f"invalid stream name {name!r}: use a lower-case letter followed by "
            "lower-case letters, digits or underscores"
        )
    return zlib.crc32(name.encode("ascii"))


def spawn_key(domain: Domain, name: str, *path: str) -> tuple[int, ...]:
    """Return the ``SeedSequence`` spawn key of a stream.

    Parameters
    ----------
    domain : Domain
        Domain of the stream; must match the registry entry of `name`.
    name : str
        Registered root name, see `STREAMS`.
    *path : str
        Optional sub-names, e.g. a feature name under ``"features"``. Sub-names
        are not registered but follow the same naming rule as roots.

    Returns
    -------
    tuple of int
        ``(domain, crc32(name), crc32(path[0]), ...)``.

    Raises
    ------
    ValueError
        If `name` is not registered, belongs to the other domain, or any name is
        not a valid identifier.
    """
    registered = _registered_domain(name)
    if registered is not domain:
        caller = "world_stream" if registered is Domain.WORLD else "sample_stream"
        raise ValueError(
            f"{name!r} is a {registered.name.lower()} stream; create it with {caller}()"
        )
    return (int(domain), name_key(name), *(name_key(part) for part in path))


def world_stream(dgp_seed: int, name: str, *path: str) -> np.random.Generator:
    """Create a world stream, fed by ``dgp_seed``.

    Parameters
    ----------
    dgp_seed : int
        World seed, in ``[0, MAX_SEED]``.
    name : str
        Registered world root, see `STREAMS`.
    *path : str
        Optional sub-names.

    Returns
    -------
    numpy.random.Generator
        A new generator. Calling this twice with the same arguments returns two
        generators in the same state, so each component should create its
        stream once.

    Raises
    ------
    TypeError
        If `dgp_seed` is not an integer, or is a `KeyedSeed` (world streams
        are never keyed, spec §14.5.5).

    Examples
    --------
    >>> from insbench.rng import world_stream
    >>> a = world_stream(7, "lin").random(3)
    >>> b = world_stream(7, "lin").random(3)
    >>> bool((a == b).all())
    True
    """
    if isinstance(dgp_seed, KeyedSeed):
        raise TypeError("dgp_seed must not be a KeyedSeed: world streams are never keyed")
    return _generator(check_seed(dgp_seed, "dgp_seed"), spawn_key(Domain.WORLD, name, *path))


def sample_stream(seed: int, name: str, *path: str) -> np.random.Generator:
    """Create a sample stream, fed by ``seed``.

    Parameters
    ----------
    seed : int
        Sample seed, in ``[0, MAX_SEED]``. For a `KeyedSeed` the entropy of
        the stream is ``keyed_entropy(seed, key)`` instead of the seed, ``key``
        the stream's spawn key (spec §14.5.5).
    name : str
        Registered sample root, see `STREAMS`.
    *path : str
        Optional sub-names, e.g. ``sample_stream(seed, "features", "driver_age")``.

    Returns
    -------
    numpy.random.Generator
        A new generator; see `world_stream`.
    """
    checked = check_seed(seed, "seed")
    key = spawn_key(Domain.SAMPLE, name, *path)
    entropy = keyed_entropy(checked, key) if type(checked) is KeyedSeed else checked
    return _generator(entropy, key)


def _registered_domain(name: str) -> Domain:
    try:
        return STREAMS[name]
    except KeyError:
        close = difflib.get_close_matches(name, list(STREAMS), n=1)
        hint = f" Did you mean {close[0]!r}?" if close else ""
        known = ", ".join(sorted(STREAMS))
        raise ValueError(f"unknown stream {name!r}.{hint} Registered streams: {known}") from None


def _generator(entropy: int, key: tuple[int, ...]) -> np.random.Generator:
    sequence = np.random.SeedSequence(entropy=entropy, spawn_key=key)
    return np.random.Generator(np.random.PCG64DXSM(sequence))
