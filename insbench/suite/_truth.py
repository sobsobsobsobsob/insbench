"""Truth tables of the test part of a suite task (internal; spec §14.6.7, interface C2, D-162).

A `TruthTable` holds what scoring needs of one task's test part, rows in the
published test order: the published ids, the clean exposure and the true
frequency, severity and pure premium. `write_truth` stores it as
``<task>.truth.npz`` (five uncompressed arrays, mode 0600); `read_truth` reads
it back with ``allow_pickle=False`` and checks it. No truth file of a hidden
task is stored anywhere: the scoring job writes the tables to its temporary
directory and deletes them (D-162). Error messages name arrays and checks,
never a value.
"""

import os
import tempfile
import zipfile
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

__all__ = ["TRUTH_FIELDS", "TruthSource", "TruthTable", "read_truth", "write_truth"]


class TruthTable(NamedTuple):
    """The test part of one task, rows in the published test order (interface C2)."""

    policy_id: NDArray[np.int64]
    """Published ids, equal to ``test_policies.policy_id``."""
    exposure: NDArray[np.float64]
    """The clean exposure (at level 4 not the recorded one)."""
    lambda_true: NDArray[np.float64]
    """The true annual claim frequency."""
    mu_true: NDArray[np.float64]
    """The true expected claim amount."""
    pp_true: NDArray[np.float64]
    """The true annual pure premium."""

    def __repr__(self) -> str:
        """Give the number of rows only: a hidden table must not reach a log."""
        return f"TruthTable({np.size(self.policy_id)} rows)"


TruthSource = Callable[[str], TruthTable]
"""A function from a task label to its truth table."""

TRUTH_FIELDS: tuple[str, ...] = TruthTable._fields
"""The names of the five arrays of a truth file, in order."""

_DTYPES: dict[str, np.dtype[np.generic]] = {
    "policy_id": np.dtype(np.int64),
    "exposure": np.dtype(np.float64),
    "lambda_true": np.dtype(np.float64),
    "mu_true": np.dtype(np.float64),
    "pp_true": np.dtype(np.float64),
}
_POSITIVE = ("exposure", "lambda_true", "mu_true", "pp_true")


def _check(arrays: dict[str, NDArray[Any]], what: str) -> None:
    """Raise ValueError unless ``arrays`` are a valid truth table; the message holds no value."""
    names = sorted(arrays)
    if names != sorted(TRUTH_FIELDS):
        raise ValueError(
            f"{what}: the arrays must be exactly {', '.join(TRUTH_FIELDS)}; got {', '.join(names)}"
        )
    for name in TRUTH_FIELDS:
        array = arrays[name]
        if array.ndim != 1:
            raise ValueError(f"{what}: {name} must be one-dimensional")
        if array.dtype != _DTYPES[name]:
            raise ValueError(f"{what}: {name} must have dtype {_DTYPES[name]}")
    lengths = {len(arrays[name]) for name in TRUTH_FIELDS}
    if len(lengths) != 1:
        raise ValueError(f"{what}: the five arrays must have equal lengths")
    for name in _POSITIVE:
        array = arrays[name]
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{what}: {name} must be finite")
        if not np.all(array > 0):
            raise ValueError(f"{what}: {name} must be positive")


def write_truth(path: str | os.PathLike[str], table: TruthTable) -> None:
    """Write a truth table as an uncompressed ``.npz`` file with mode 0600.

    Parameters
    ----------
    path : str or os.PathLike
        The file to write, conventionally ``<task>.truth.npz``. The table is
        written to a new temporary file beside it, which is then renamed: an
        existing file or link is replaced, never written through.
    table : TruthTable
        The table; it is checked as `read_truth` checks it.

    Raises
    ------
    ValueError
        If the table is not valid (names, dtypes, lengths, finiteness,
        positivity); the message holds no value.
    """
    arrays: dict[str, NDArray[Any]] = {
        name: np.asarray(value) for name, value in zip(TRUTH_FIELDS, table, strict=True)
    }
    _check(arrays, "truth table")
    target = os.path.abspath(os.fspath(path))
    # mkstemp opens with O_CREAT | O_EXCL and mode 0600
    descriptor, temporary = tempfile.mkstemp(
        prefix=".truth-", suffix=".tmp", dir=os.path.dirname(target)
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.savez(
                handle,
                policy_id=arrays["policy_id"],
                exposure=arrays["exposure"],
                lambda_true=arrays["lambda_true"],
                mu_true=arrays["mu_true"],
                pp_true=arrays["pp_true"],
            )
        os.replace(temporary, target)
    except BaseException:
        os.unlink(temporary)
        raise


def read_truth(path: str | os.PathLike[str]) -> TruthTable:
    """Read and check a truth file written by `write_truth`.

    Parameters
    ----------
    path : str or os.PathLike
        A ``<task>.truth.npz`` file.

    Returns
    -------
    TruthTable
        The five arrays.

    Raises
    ------
    ValueError
        If the file is not a valid truth file: other array names, another
        dtype, unequal lengths, a value that is not finite or not positive in
        ``exposure``, ``lambda_true``, ``mu_true`` or ``pp_true``, or a file
        that numpy cannot read without pickles. The message holds no value.
    """
    try:
        with open(os.fspath(path), "rb") as handle, np.load(handle, allow_pickle=False) as archive:
            arrays: dict[str, NDArray[Any]] = {
                name: np.asarray(archive[name]) for name in archive.files
            }
    except (OSError, ValueError, KeyError, EOFError, TypeError, zipfile.BadZipFile) as error:
        # EOFError: an empty file; TypeError: a plain .npy file; BadZipFile: a damaged archive
        name = type(error).__name__
        raise ValueError(f"truth file: not a readable npz file without pickles ({name})") from None
    _check(arrays, "truth file")
    return TruthTable(
        policy_id=arrays["policy_id"].astype(np.int64, copy=False),
        exposure=arrays["exposure"].astype(np.float64, copy=False),
        lambda_true=arrays["lambda_true"].astype(np.float64, copy=False),
        mu_true=arrays["mu_true"].astype(np.float64, copy=False),
        pp_true=arrays["pp_true"].astype(np.float64, copy=False),
    )
