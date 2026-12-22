"""The numpy releases on which insbench's data is verified, and the warning outside them.

Spec §14.11.4 (D-176). Generated data is promised bit for bit (exact columns)
and to a relative tolerance of 1e-10 (floats) only on a verified numpy
release: one whose golden tests passed. `make_task` calls `check_numpy` once
before any draw; on any other numpy it warns `ReproducibilityWarning`, once
per process, and generates the data as usual. The requirement stays
``numpy>=2.1,<3``.

This module is internal; `ReproducibilityWarning` is public as
``insbench.ReproducibilityWarning``.
"""

import re
import warnings
from typing import Final

import numpy as np

__all__ = ["VERIFIED_NUMPY", "ReproducibilityWarning", "check_numpy"]

VERIFIED_NUMPY: Final[tuple[tuple[int, int], ...]] = ((2, 1), (2, 2), (2, 3), (2, 4), (2, 5))
"""The verified numpy releases, as (major, minor) pairs in ascending order.

A pair is listed when the golden tests passed on it: at ``1.0.0rc1`` in the
local checks L1 (numpy 2.1.0) and L2 (2.2.6, 2.3.5, 2.4.6) and in the
reference environment (macOS arm64, numpy 2.5.3), so macOS arm64 only until
CI runs (spec §14.11.4). A new minor enters by a commit that adds it here,
to ``docs/stability.md`` and to the changelog, then a patch release.
"""

# Set after the first warning and never reset, so that a process warns once (tests patch it).
_warned = False


class ReproducibilityWarning(UserWarning):
    """The running numpy is not a verified numpy release, so the data may differ.

    Emitted once per process by `insbench.make_task` when the (major, minor)
    pair of ``numpy.__version__`` is not one of the verified releases (spec
    §14.11.4). The data is generated as usual. Only on a verified release is
    it promised to equal the reference data of the same call: integers,
    categories and dates exactly, floats to a relative tolerance of 1e-10.
    ``docs/stability.md`` lists the verified releases.

    Examples
    --------
    >>> import warnings
    >>> import insbench
    >>> issubclass(insbench.ReproducibilityWarning, UserWarning)
    True
    >>> with warnings.catch_warnings():  # silence it, by its class
    ...     warnings.simplefilter("ignore", insbench.ReproducibilityWarning)
    ...     task = insbench.make_task(0, n_policies=100)
    """


def _version_pair(version: str) -> tuple[int, int] | None:
    """Return the first two integer components of a numpy version, or ``None``.

    Examples
    --------
    >>> from insbench._numpy import _version_pair
    >>> _version_pair("2.6.0.dev0"), _version_pair("2.6.0rc1"), _version_pair("unknown")
    ((2, 6), (2, 6), None)
    """
    match = re.match(r"(\d+)\.(\d+)", version)
    if match is None:
        return None
    return int(match[1]), int(match[2])


def _message(version: str) -> str:
    # Imported here: the package imports this module while it is being initialised.
    import insbench

    verified = ", ".join(f"{major}.{minor}" for major, minor in VERIFIED_NUMPY)
    return (
        f"numpy {version} is not a verified numpy version for insbench {insbench.__version__} "
        f"(verified: {verified}); generated data may differ from the reference data, see "
        "docs/stability.md"
    )


def check_numpy() -> None:
    """Warn once per process if the running numpy is not a verified release.

    Reads ``numpy.__version__`` and nothing else. When its first two integer
    components are not a pair of `VERIFIED_NUMPY`, or the version does not
    parse, it warns `ReproducibilityWarning` with ``stacklevel=3``, the
    caller of the function that calls it (`insbench.make_task`), and never
    again in the same process.

    Warns
    -----
    ReproducibilityWarning
        The first time it is called on an unverified numpy.
    """
    global _warned  # one warning per process, by design (spec §14.11.4)
    if _warned:
        return
    version = str(np.__version__)
    if _version_pair(version) in VERIFIED_NUMPY:
        return
    _warned = True
    warnings.warn(ReproducibilityWarning(_message(version)), stacklevel=3)
