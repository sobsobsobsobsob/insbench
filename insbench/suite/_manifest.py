"""Suite manifests, comparisons against them and verification (internal; spec §14.6.4, §14.6.8).

A manifest (``manifest.json``, schema ``insbench.suite.manifest/1``) lists
every published file of a suite with its size, its SHA-256 and, per column,
the digest of `insbench._digest` (exact columns bit for bit, float columns by
moments to ``rtol`` 1e-10); a JSON file carries the digest of its document
without the version fields. Nothing in it is computed from unpublished data,
so it is public. A manifest may come from anywhere: `check_manifest` lets a
name through only if it stays inside the directory it is joined to.

`SuiteMismatch` reports a difference with labels, file and column names and a
kind only: never a data value, a digest, a seed or a key. `verify` checks a
directory or a regenerated suite against a manifest: it shows that the files
belong to that manifest, not where the manifest comes from. A manifest found
beside the files must also agree with the packaged one, if the package holds a
complete or retired manifest of the suite (`disagreements`, D-213), and so must
the content of every file whose SHA-256 the packaged one does not record
(`_content_differences`).
"""

import copy
import hashlib
import itertools
import json
import math
import os
import re
import zipfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Final

import numpy as np
import pandas as pd

from insbench._digest import (
    FLOAT_FIELDS,
    column_digest,
    compare_column_digest,
    compare_json_digest,
    exact_digest,
    float_digest,
    json_digest,
)
from insbench.suite._files import _is_columns, read_csv_gz, read_member

if TYPE_CHECKING:
    from insbench.suite._build import BuiltTask
    from insbench.suite._definition import SuiteDefinition

__all__ = [
    "FILE_ORDER",
    "MANIFEST_SCHEMA",
    "SHARED_FILES",
    "STATUSES",
    "VERSION_FIELDS",
    "Manifest",
    "SuiteMismatch",
    "archive_name",
    "check_against_manifest",
    "check_truth_gate",
    "compare_task",
    "csv_entry",
    "disagreements",
    "json_entry",
    "manifest_file",
    "manifest_text",
    "packaged_manifest",
    "read_manifest",
    "strip_versions",
    "verify",
    "write_manifest",
]

MANIFEST_SCHEMA: Final = "insbench.suite.manifest/1"
"""The schema string of a manifest."""
STATUSES: Final = ("open-only", "complete", "retired")
"""The statuses of a manifest (spec §14.6.4)."""
VERSION_FIELDS: Final = ("insbench_version", "numpy_version", "python", "platform")
"""The keys that `strip_versions` removes from a JSON document before it is digested."""
FILE_ORDER: Final = (
    "task.json",
    "train_policies.csv.gz",
    "train_claims.csv.gz",
    "test_policies.csv.gz",
    "test_labels.csv.gz",
    "test_claims.csv.gz",
    "truth.csv.gz",
    "clean_policies.csv.gz",
    "card.json",
)
"""The files of a task in the order of the file table of spec §14.6.1."""
HIDDEN_FILES: Final = FILE_ORDER[:4]
"""The files of a hidden task; an open task has them all, ``clean_policies`` with defects only."""
SHARED_FILES: Final = ("postcodes-2000.csv.gz", "README.txt")
"""The suite-level files: the postcode table and the reading notes."""
MODES: Final = ("files", "regenerate", "full")
"""The modes of `verify`."""
RTOL: Final = 1e-10
"""Element-wise float tolerance of the full mode (invariant 1)."""
JSON_ATOL: Final = 1e-12
"""Absolute tolerance beside `RTOL` for the floats of JSON files in the full mode (D-245).

The means of centred components are zero up to rounding, which differs between platforms. Small
fit coefficients can differ by more than `RTOL` too: 4 of the 48 open cards of ``suite-2027.1``
hold one, up to a relative 3.4e-10. Below 0.01 this is the wider of the two tolerances.
"""

_TOP_KEYS: Final = frozenset(
    {
        "archives",
        "base_url",
        "generator",
        "key_commitment",
        "retired",
        "schema",
        "shared",
        "status",
        "suite",
        "tasks",
    }
)
_ARCHIVE_KEYS: Final = frozenset({"bytes", "cell", "name", "sha256", "tasks", "visibility"})
_FILE_KEYS: Final = frozenset({"bytes", "path", "rows", "sha256"})
_GENERATOR_KEYS: Final = frozenset(
    {"commit", "insbench_version", "lock_sha256", "numpy_version", "platform", "python"}
)
_LABEL: Final = re.compile(r"([A-Z][A-Z0-9]{0,7})-([OH])[0-9]{2}")
_WORLD_LETTER: Final = {"O": "open", "H": "hidden"}
_HEX64: Final = re.compile(r"[0-9a-f]{64}")
_DATE: Final = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


class SuiteMismatch(Exception):  # noqa: N818 (the name is fixed by spec §14.6.8)
    """A difference between a suite task (or file) and its manifest or definition.

    ``str(error)`` is ``"<task>: <kind>"``, ``"<task>/<file>: <kind>"`` or
    ``"<task>/<file>: <kind> <column>"``; it holds labels, file and column
    names and the kind only, never a data value, a digest, a seed or a key.

    Parameters
    ----------
    task : str
        The task label, or the suite name for an archive or a shared file.
    kind : str
        One of `KINDS`: ``"descriptor"`` (the descriptor check, a world
        attempt that raises, a task commitment that differs), ``"exact"``,
        ``"float"``, ``"rows"`` (a missing or unlisted file, a row count,
        column names) or ``"bytes"`` (size or SHA-256 of a file).
    file : str or None, default None
        The file name inside the task folder, or the archive or shared file.
    column : str or None, default None
        The column; ``"skeleton"`` or ``"floats"`` for a JSON file.

    Examples
    --------
    >>> from insbench.suite import SuiteMismatch
    >>> str(SuiteMismatch("L2-H01", "exact", "train_policies.csv.gz", "claim_count"))
    'L2-H01/train_policies.csv.gz: exact claim_count'
    """

    KINDS: ClassVar[tuple[str, ...]] = ("descriptor", "exact", "float", "rows", "bytes")

    def __init__(
        self, task: str, kind: str, file: str | None = None, column: str | None = None
    ) -> None:
        if kind not in self.KINDS:
            raise ValueError(f"unknown kind of SuiteMismatch: {kind!r}")
        self.task = task
        self.kind = kind
        self.file = file
        self.column = column
        where = task if file is None else f"{task}/{file}"
        what = kind if column is None else f"{kind} {column}"
        super().__init__(f"{where}: {what}")

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.task, self.kind, self.file, self.column))


# --- documents -----------------------------------------------------------------------------


def strip_versions(document: Any) -> Any:
    """Return a copy of a JSON document without the keys of `VERSION_FIELDS`, at every depth.

    Parameters
    ----------
    document : JSON value
        A card, a ``task.json`` or any nested JSON value.

    Returns
    -------
    JSON value
        A new value; ``generator``, ``build`` and every other key stay.

    Examples
    --------
    >>> strip_versions({"level": 2, "numpy_version": "2.5.3", "x": [{"python": "3.12"}]})
    {'level': 2, 'x': [{}]}
    """
    if isinstance(document, Mapping):
        return {
            key: strip_versions(value)
            for key, value in document.items()
            if key not in VERSION_FIELDS
        }
    if isinstance(document, list | tuple):
        return [strip_versions(item) for item in document]
    return document


def manifest_text(document: Mapping[str, Any]) -> str:
    """Return the text of a manifest: indented JSON, sorted keys, ASCII, a final newline."""
    return json.dumps(document, indent=1, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"


def write_manifest(path: str | os.PathLike[str], document: Mapping[str, Any]) -> None:
    """Write a manifest document as UTF-8 text with LF line endings (spec §14.6.4).

    Parameters
    ----------
    path : str or os.PathLike
        The file to write.
    document : mapping
        The manifest.
    """
    with open(os.fspath(path), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(manifest_text(document))


def _digest_bytes(data: bytes | None) -> tuple[int | None, str | None]:
    if data is None:
        return None, None
    return len(data), hashlib.sha256(data).hexdigest()


def csv_entry(path: str, frame: pd.DataFrame, data: bytes | None) -> dict[str, Any]:
    """Return the manifest entry of a CSV file: size, SHA-256, rows and column digests.

    Parameters
    ----------
    path : str
        ``<task>/<file>`` or the name of a shared file.
    frame : pandas.DataFrame
        Exactly the frame that is written.
    data : bytes or None
        The written (compressed) bytes; ``None`` leaves ``bytes`` and ``sha256``
        null (``build --manifest-only``).

    Returns
    -------
    dict
        ``path``, ``bytes``, ``sha256``, ``rows`` and ``columns`` (``name`` and
        ``digest`` per column, in column order).
    """
    size, sha = _digest_bytes(data)
    return {
        "path": path,
        "bytes": size,
        "sha256": sha,
        "rows": len(frame),
        "columns": [
            {"name": str(name), "digest": column_digest(frame[name])} for name in frame.columns
        ],
    }


def json_entry(path: str, document: Mapping[str, Any], data: bytes | None) -> dict[str, Any]:
    """Return the manifest entry of a JSON file: size, SHA-256 and the digest of its document.

    Parameters
    ----------
    path : str
        ``<task>/<file>``.
    document : mapping
        The document as written (its versions are stripped here).
    data : bytes or None
        The written bytes, or ``None``.

    Returns
    -------
    dict
        ``path``, ``bytes``, ``sha256``, ``rows`` (null) and ``json``.
    """
    size, sha = _digest_bytes(data)
    return {
        "path": path,
        "bytes": size,
        "sha256": sha,
        "rows": None,
        "json": json_digest(strip_versions(document)),
    }


# --- the Manifest object ---------------------------------------------------------------------


def _frozen(document: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(copy.deepcopy(dict(document)))


@dataclass(frozen=True)
class Manifest:
    """A parsed and checked manifest (spec §14.6.4).

    Parameters
    ----------
    suite : str
        The suite name.
    status : str
        ``"open-only"``, ``"complete"`` or ``"retired"``.
    key_commitment : str or None
        The key commitment of the definition, or ``None``.
    document : mapping
        The parsed file, read-only.
    """

    suite: str
    status: str
    key_commitment: str | None
    document: Mapping[str, Any]

    def tasks(self) -> tuple[str, ...]:
        """Return the task labels of the manifest, in its order."""
        return tuple(str(entry["task"]) for entry in self.document["tasks"])

    def task(self, label: str) -> Mapping[str, Any]:
        """Return the entry of a task.

        Raises
        ------
        ValueError
            If the task is not in the manifest.
        """
        for entry in self.document["tasks"]:
            if entry["task"] == label:
                return MappingProxyType(entry)
        raise ValueError(f"task {label} is not in the manifest of {self.suite}")

    def file(self, path: str) -> Mapping[str, Any]:
        """Return the entry of a file, ``"<task>/<file>"`` or a shared file.

        Raises
        ------
        ValueError
            If the file is not in the manifest.
        """
        for shared in self.document["shared"]:
            if shared["path"] == path:
                return MappingProxyType(shared)
        label, _, _ = path.partition("/")
        for entry in self.document["tasks"]:
            if entry["task"] == label:
                for record in entry["files"]:
                    if record["path"] == path:
                        return MappingProxyType(record)
        raise ValueError(f"file {path} is not in the manifest of {self.suite}")

    def n_test(self, label: str) -> int:
        """Return the number of rows of ``<label>/test_policies.csv.gz``."""
        return int(self.file(f"{label}/test_policies.csv.gz")["rows"])

    def column(self, path: str, name: str) -> Mapping[str, Any]:
        """Return the digest of one column of a CSV file.

        Raises
        ------
        ValueError
            If the file or the column is not in the manifest.
        """
        for column in self.file(path).get("columns") or ():
            if column["name"] == name:
                return MappingProxyType(column["digest"])
        raise ValueError(f"column {name} of {path} is not in the manifest of {self.suite}")


def _problem(suite: str, text: str) -> ValueError:
    return ValueError(f"manifest of {suite}: {text}")


def _definition_or_none(suite: str) -> "SuiteDefinition | None":
    from insbench.suite._definition import get_suite, list_suites

    return get_suite(suite) if suite in list_suites() else None


def check_manifest(
    document: object, suite: str, definition: "SuiteDefinition | None" = None
) -> Manifest:
    """Check a parsed manifest against the schema and the status rules; return it.

    Parameters
    ----------
    document : object
        The parsed JSON.
    suite : str
        The expected suite name.
    definition : SuiteDefinition or None
        The definition to check against: the task list, the key commitment
        and, per task, exactly the files of the file table; ``None`` checks
        the document alone.

    Returns
    -------
    Manifest
        Its labels, shared paths, file paths and archive names are plain
        names that stay inside the directory they are joined to, and every
        entry has the keys, sizes, hashes and digests of its kind of file.

    Raises
    ------
    ValueError
        If the document breaks a rule.
    """
    if not isinstance(document, Mapping):
        raise _problem(suite, "not a JSON object")
    if document.get("schema") != MANIFEST_SCHEMA:
        raise _problem(suite, f"the schema must be {MANIFEST_SCHEMA!r}")
    if document.get("suite") != suite:
        raise _problem(suite, "the suite name differs")
    keys = set(document)
    if keys != _TOP_KEYS:
        missing, unknown = sorted(_TOP_KEYS - keys), sorted(keys - _TOP_KEYS)
        raise _problem(suite, f"top-level keys differ (missing: {missing}; unknown: {unknown})")
    status = document["status"]
    if status not in STATUSES:
        raise _problem(suite, f"unknown status {status!r}")
    commitment = document["key_commitment"]
    if commitment is not None and (
        not isinstance(commitment, str) or _HEX64.fullmatch(commitment) is None
    ):
        raise _problem(suite, "key_commitment must be 64 lower-case hex or null")
    base_url = document["base_url"]
    if base_url is not None and not isinstance(base_url, str):
        raise _problem(suite, "base_url must be a string or null")
    for name in ("tasks", "shared", "archives"):
        if not _is_list_of_objects(document[name]):
            raise _problem(suite, f"{name} must be a list of objects")
    tasks = document["tasks"]
    labels = [entry.get("task") for entry in tasks]
    if not all(isinstance(label, str) for label in labels) or len(set(labels)) != len(labels):
        raise _problem(suite, "every task entry must be an object with a unique label")
    for entry in tasks:
        _check_task_entry(suite, entry, status)
    _check_shared(suite, document["shared"])
    if any(set(record) != _ARCHIVE_KEYS for record in document["archives"]):
        raise _problem(suite, "the keys of an archive entry differ")
    generator = document["generator"]
    if generator is not None and not (
        isinstance(generator, Mapping)
        and isinstance(generator.get("insbench_version"), str)
        and all(value is None or isinstance(value, str) for value in generator.values())
    ):
        raise _problem(suite, "generator must record the insbench version, in strings, or be null")
    filled = generator is not None
    for record in _all_files(document):
        name = repr(record.get("path", record.get("name")))
        size, sha = record["bytes"], record["sha256"]
        if (size is None) != (sha is None):
            raise _problem(suite, f"{name}: bytes and sha256 go together")
        if filled != (size is not None):
            raise _problem(suite, "bytes are filled iff generator is")
        if filled and not (_is_count(size) and _is_hex64(sha)):
            raise _problem(suite, f"{name}: bytes must be a size, sha256 64 lower-case hex")
    retired = document["retired"]
    if status == "open-only":
        if any(entry["visibility"] != "open" for entry in tasks):
            raise _problem(suite, "an open-only manifest holds open tasks only")
        if document["archives"] and not filled:
            raise _problem(suite, "a manifest without bytes has no archives")
    else:
        if not filled:
            raise _problem(suite, f"a {status} manifest records the generator and every byte")
    if status == "retired":
        if not (
            isinstance(retired, Mapping)
            and set(retired) == {"date", "reason"}
            and isinstance(retired["date"], str)
            and _DATE.fullmatch(retired["date"]) is not None
            and retired["reason"] in ("planned", "leak")
        ):
            raise _problem(suite, "retired must be {date, reason} in a retired manifest")
    elif retired is not None:
        raise _problem(suite, "retired must be null unless the status is retired")
    if definition is not None:
        _check_definition(suite, document, definition)
    _check_archives(suite, document["archives"], tasks)
    return Manifest(
        suite=suite,
        status=str(status),
        key_commitment=commitment,
        document=_frozen(document),
    )


def _check_definition(
    suite: str, document: Mapping[str, Any], definition: "SuiteDefinition"
) -> None:
    """Check a manifest that passed every other rule against the definition of its suite."""
    from insbench.config import resolve_knobs
    from insbench.corruption import has_defects

    status, tasks = document["status"], document["tasks"]
    if status == "open-only":
        expected = [spec.task for spec in definition.select(visibility="open")]
    else:
        expected = [spec.task for spec in definition.tasks]
        if document["key_commitment"] != definition.key_commitment:
            raise _problem(suite, "key_commitment differs from the definition")
    if [entry["task"] for entry in tasks] != expected:
        raise _problem(suite, f"a {status} manifest lists the tasks of the definition")
    generator = document["generator"]
    if generator is not None and set(generator) != _GENERATOR_KEYS:
        raise _problem(suite, "the keys of generator differ")
    if [record["path"] for record in document["shared"]] != list(SHARED_FILES):
        raise _problem(suite, f"the shared files must be {' and '.join(SHARED_FILES)}")
    for entry in tasks:
        spec = definition.task(entry["task"])
        if spec.visibility == "hidden":
            table: tuple[str, ...] = HIDDEN_FILES
        elif has_defects(resolve_knobs(spec.level, dict(spec.overrides))):
            table = FILE_ORDER
        else:
            table = tuple(name for name in FILE_ORDER if name != "clean_policies.csv.gz")
        if tuple(_file_name(record) for record in entry["files"]) != table:
            raise _problem(suite, f"task {spec.task}: the files are not those of the file table")


def archive_name(suite: str, cell: str, visibility: str) -> str:
    """Return the name of the archive of a cell and visibility (spec §14.6.5)."""
    return f"{suite}-{cell}-{visibility}.zip"


def _is_list_of_objects(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, Mapping) for item in value)


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_hex64(value: object) -> bool:
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def _is_digest(value: object, kinds: tuple[str, ...] = ("exact", "float")) -> bool:
    """Whether a value has the form of a column digest of one of the `kinds`."""
    if not isinstance(value, Mapping) or value.get("kind") not in kinds:
        return False
    if not _is_count(value.get("n")):
        return False
    if value["kind"] == "exact":
        return set(value) == {"kind", "n", "sha256"} and _is_hex64(value["sha256"])
    return (
        set(value) == {"kind", "n", *FLOAT_FIELDS}
        and _is_hex64(value["nan_sha256"])
        and all(
            _is_number(value[name]) or (value[name] is None and name in ("min", "max"))
            for name in FLOAT_FIELDS
            if name != "nan_sha256"
        )
    )


def _is_number(value: object) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    return isinstance(value, int) and not isinstance(value, bool) and abs(value) < 1 << 1000


def _all_files(document: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    yield from document["shared"]
    yield from document["archives"]
    for entry in document["tasks"]:
        yield from entry["files"]


def _is_file_entry(record: Mapping[str, Any]) -> bool:
    """Whether an entry with a known path has the keys and forms of its kind of file."""
    name = _file_name(record)
    if name.endswith(".csv.gz"):
        columns: Any = record.get("columns")
        return (
            set(record) == {*_FILE_KEYS, "columns"}
            and _is_count(record["rows"])
            and _is_list_of_objects(columns)
            and bool(columns)
            and all(
                set(column) == {"name", "digest"}
                and isinstance(column["name"], str)
                and _is_digest(column["digest"])
                for column in columns
            )
        )
    if name.endswith(".json"):
        content = record.get("json")
        return (
            set(record) == {*_FILE_KEYS, "json"}
            and record["rows"] is None
            and isinstance(content, Mapping)
            and set(content) == {"floats", "skeleton_sha256"}
            and _is_hex64(content["skeleton_sha256"])
            and _is_digest(content["floats"], ("float",))
        )
    return set(record) == _FILE_KEYS and record["rows"] is None


def _check_shared(suite: str, shared: Sequence[Mapping[str, Any]]) -> None:
    paths = [record.get("path") for record in shared]
    if any(path not in SHARED_FILES for path in paths) or len(set(paths)) != len(paths):
        raise _problem(suite, "every shared file needs a path, one of the known names")
    for record in shared:
        if not _is_file_entry(record):
            raise _problem(suite, f"{record['path']}: the file entry is not valid")


def _check_archives(
    suite: str, archives: Sequence[Mapping[str, Any]], tasks: Sequence[Mapping[str, Any]]
) -> None:
    """Check that every archive has the name and the tasks of one cell and visibility."""
    groups: dict[tuple[str, str], list[str]] = {}
    for entry in tasks:
        groups.setdefault((entry["cell"], entry["visibility"]), []).append(entry["task"])
    seen: set[tuple[str, str]] = set()
    for record in archives:
        cell, visibility = record["cell"], record["visibility"]
        known = isinstance(cell, str) and isinstance(visibility, str)
        if (
            not known
            or (cell, visibility) in seen
            or (cell, visibility) not in groups
            or record["tasks"] != groups[cell, visibility]
            or record["name"] != archive_name(suite, cell, visibility)
        ):
            raise _problem(
                suite, "an archive must have the name and the tasks of one cell and visibility"
            )
        seen.add((cell, visibility))


def _check_task_entry(suite: str, entry: Mapping[str, Any], status: str) -> None:
    keys = {"task", "cell", "visibility", "world_attempt", "task_commitment", "task_key", "files"}
    label = entry["task"]
    matched = _LABEL.fullmatch(label)
    if matched is None:  # the label is a folder name
        raise _problem(suite, "a task label must be <cell>-O01 or <cell>-H01, with two digits")
    if set(entry) != keys:
        raise _problem(suite, f"task {label}: the keys of a task entry differ")
    if entry["visibility"] == "open":
        if not (
            entry["world_attempt"] is None
            and entry["task_commitment"] is None
            and entry["task_key"] is None
        ):
            raise _problem(suite, f"task {label}: an open task has no attempt and no commitment")
    elif entry["visibility"] == "hidden":
        attempt = entry["world_attempt"]
        if not _is_count(attempt) or attempt >= 16:
            raise _problem(suite, f"task {label}: world_attempt must be an int in 0..15")
        if not _is_hex64(entry["task_commitment"]):
            raise _problem(suite, f"task {label}: task_commitment must be 64 lower-case hex")
        key = entry["task_key"]
        if key is not None and (status != "retired" or not _is_hex64(key)):
            raise _problem(
                suite, f"task {label}: a task key is revealed in a retired manifest only"
            )
    else:
        raise _problem(suite, f"task {label}: unknown visibility")
    if (entry["cell"], entry["visibility"]) != (matched[1], _WORLD_LETTER[matched[2]]):
        raise _problem(suite, f"task {label}: cell or visibility differs from the label")
    files = entry["files"]
    if not files or not _is_list_of_objects(files):
        raise _problem(suite, f"task {label}: files must be a non-empty list of objects")
    paths = [record.get("path") for record in files]
    if paths != [f"{label}/{name}" for name in FILE_ORDER if f"{label}/{name}" in paths]:
        raise _problem(suite, f"task {label}: files must be known files in the order of the table")
    if entry["visibility"] == "hidden" and any(
        path.partition("/")[2] not in HIDDEN_FILES for path in paths
    ):
        raise _problem(suite, f"task {label}: the files are not those of the file table")
    for record in files:
        if not _is_file_entry(record):
            raise _problem(suite, f"{record['path']}: the file entry is not valid")


def manifest_file(
    root: str | os.PathLike[str] | None = None, path: str | os.PathLike[str] | None = None
) -> Path | None:
    """Return the file that `read_manifest` reads, or None for the package data.

    Parameters
    ----------
    root, path
        As for `read_manifest`.

    Returns
    -------
    Path or None
        `path` if it is given, whether or not it exists; else the
        ``manifest.json`` of `root` (beside a ``.zip`` root) if there is one.
    """
    if path is not None:
        return Path(path)
    if root is None:
        return None
    base = Path(root)
    folder = base.parent if base.suffix == ".zip" and not base.is_dir() else base
    beside = folder / "manifest.json"
    return beside if beside.is_file() else None


def read_manifest(
    suite: str,
    *,
    root: str | os.PathLike[str] | None = None,
    path: str | os.PathLike[str] | None = None,
) -> Manifest:
    """Read the manifest of a suite (spec §14.6.4).

    `path` if it is given; otherwise the first that exists of
    ``<root>/manifest.json`` (for a ``.zip`` root, the ``manifest.json`` in
    the archive's directory) and the package data
    ``insbench/suite/data/<suite>/manifest.json``. A `path` that does not
    exist is an error: it never falls back to the manifest of the directory
    that is being checked.

    Parameters
    ----------
    suite : str
        The suite name.
    root : str or os.PathLike, optional
        A directory of task folders or a suite archive.
    path : str or os.PathLike, optional
        A manifest file.

    Returns
    -------
    Manifest

    Raises
    ------
    ValueError
        If `path` does not exist, no manifest exists, or the manifest has
        another schema or suite name or breaks the status rules.
    """
    file = manifest_file(root, path)
    if file is not None:
        if not file.is_file():
            raise ValueError(f"manifest {os.fspath(file)} does not exist")
        return _parse_manifest(file.read_text(encoding="utf-8"), suite)
    packaged = packaged_manifest(suite)
    if packaged is None:
        raise ValueError(f"no manifest of {suite} found")
    return packaged


def packaged_manifest(suite: str) -> Manifest | None:
    """Return the manifest of a suite in the package data, or None if the package has none.

    Raises
    ------
    ValueError
        If the packaged file breaks a rule of the schema.
    """
    packaged = resources.files("insbench.suite").joinpath("data", suite, "manifest.json")
    if not packaged.is_file():
        return None
    return _parse_manifest(packaged.read_text(encoding="utf-8"), suite)


def _parse_manifest(text: str, suite: str) -> Manifest:
    try:
        document = json.loads(text)
    except (ValueError, RecursionError):  # not JSON, a number too long, nested too deeply
        raise _problem(suite, "not valid JSON") from None
    return check_manifest(document, suite, _definition_or_none(suite))


# --- comparisons -------------------------------------------------------------------------------


def _file_name(record: Mapping[str, Any]) -> str:
    """Return the file name of ``<task>/<file>``, or the path of a shared file."""
    path = str(record["path"])
    return path.partition("/")[2] or path


def compare_file(
    task: str, expected: Mapping[str, Any], actual: Mapping[str, Any]
) -> SuiteMismatch | None:
    """Return the first difference of the content of one file entry, or None.

    Rows and column names first, then every column digest in column order;
    for a JSON file its skeleton, then its floats. Sizes and hashes are not
    compared (`verify` in mode ``"files"`` does that).

    Parameters
    ----------
    task : str
        The task label.
    expected, actual : mapping
        Entries of `csv_entry` or `json_entry`.

    Returns
    -------
    SuiteMismatch or None
    """
    return next(_file_differences(task, expected, actual), None)


def _file_differences(
    task: str, expected: Mapping[str, Any], actual: Mapping[str, Any]
) -> Iterator[SuiteMismatch]:
    """Yield every difference of the content of one file entry, in the order of `compare_file`.

    Another row count or other column names end the comparison of a table: its
    column digests then say nothing more.
    """
    name = _file_name(expected)
    if "json" in expected or "json" in actual:
        if "json" not in expected or "json" not in actual:
            yield SuiteMismatch(task, "rows", name)
            return
        problems = compare_json_digest(expected["json"], actual["json"])
        skeleton = [line for line in problems if line.startswith("skeleton")]
        if skeleton:
            yield SuiteMismatch(task, "exact", name, "skeleton")
        if len(problems) > len(skeleton):
            yield SuiteMismatch(task, "float", name, "floats")
        return
    expected_columns = expected.get("columns") or []
    actual_columns = actual.get("columns") or []
    if expected.get("rows") != actual.get("rows") or (
        [c["name"] for c in expected_columns] != [c["name"] for c in actual_columns]
    ):
        yield SuiteMismatch(task, "rows", name)
        return
    for want, got in zip(expected_columns, actual_columns, strict=True):
        if compare_column_digest(want["digest"], got["digest"]):
            kind = "float" if want["digest"].get("kind") == "float" else "exact"
            yield SuiteMismatch(task, kind, name, str(want["name"]))


def compare_task(
    task: str,
    expected: Sequence[Mapping[str, Any]],
    actual: Sequence[Mapping[str, Any]],
    *,
    every: bool = False,
) -> list[SuiteMismatch]:
    """Return, per file, the first difference between two lists of file entries of a task.

    Parameters
    ----------
    task : str
        The task label.
    expected : sequence of mapping
        The file entries of the manifest.
    actual : sequence of mapping
        The entries of the produced files.
    every : bool, default False
        Return every difference of a file, not only its first.

    Returns
    -------
    list of SuiteMismatch
        In the order of the file table; a file on one side only is a ``"rows"``
        mismatch.
    """
    want = {_file_name(record): record for record in expected}
    got = {_file_name(record): record for record in actual}
    found: list[SuiteMismatch] = []
    for name in [*FILE_ORDER, *sorted((set(want) | set(got)) - set(FILE_ORDER))]:
        if name not in want and name not in got:
            continue
        if (name in want) != (name in got):
            found.append(SuiteMismatch(task, "rows", name))
            continue
        differences = _file_differences(task, want[name], got[name])
        found.extend(differences if every else itertools.islice(differences, 1))
    return found


def disagreements(label: str, manifest: Manifest, trusted: Manifest) -> list[SuiteMismatch]:
    """Return every difference of a task between a manifest and the trusted one (D-213).

    The data of a suite name never change, so a true manifest has none. Sizes
    and SHA-256 are left out: compressed files differ between platforms. What a
    file with another SHA-256 holds is `_content_differences`' question.

    Parameters
    ----------
    label : str
        The task label.
    manifest : Manifest
        A manifest of unknown origin, found beside the files.
    trusted : Manifest
        The complete or retired manifest of the package data.

    Returns
    -------
    list of SuiteMismatch
        One of kind ``"descriptor"`` when the world attempt or the task
        commitment differs or a revealed task key has another commitment than
        the trusted one; then every difference of a row count, a column digest
        or a JSON digest, as `compare_task` orders them.
    """
    from insbench.suite._keys import task_commitment

    entry, reference = manifest.task(label), trusted.task(label)
    revealed = entry["task_key"]
    found: list[SuiteMismatch] = []
    if (
        entry["world_attempt"] != reference["world_attempt"]
        or entry["task_commitment"] != reference["task_commitment"]
        or (
            revealed is not None
            and task_commitment(bytes.fromhex(revealed)) != reference["task_commitment"]
        )
    ):
        found.append(SuiteMismatch(label, "descriptor"))
    found.extend(compare_task(label, reference["files"], entry["files"], every=True))
    return found


def _shared_disagreements(manifest: Manifest, trusted: Manifest) -> list[SuiteMismatch]:
    """Return every difference of the shared tables (the postcodes) from the trusted manifest."""
    tables = [
        [record for record in source.document["shared"] if "columns" in record]
        for source in (trusted, manifest)
    ]
    return compare_task(manifest.suite, *tables, every=True)


def _merged(untrue: Sequence[SuiteMismatch], found: Sequence[str]) -> list[str]:
    """Return the lines of an untrue manifest, then those of the data that say something else.

    Where a manifest is untrue the regenerated data differ from it too: one line, not two.
    """
    return list(dict.fromkeys([*map(str, untrue), *found]))


def _trusted_manifest(suite: str) -> Manifest | None:
    """Return the packaged manifest if it lists every task of the suite, else None."""
    packaged = packaged_manifest(suite)
    return None if packaged is None or packaged.status == "open-only" else packaged


def check_against_manifest(built: "BuiltTask", manifest: Manifest) -> None:
    """Raise the first difference between a built task and its manifest entry.

    For a hidden task the task commitment is checked first
    (``SuiteMismatch(task, "descriptor")``).

    Parameters
    ----------
    built : BuiltTask
        A task built by `insbench.suite._build.build_task`.
    manifest : Manifest
        The manifest of its suite.

    Raises
    ------
    SuiteMismatch
        The first difference, in the order of the file table and of the columns.
    """
    from insbench.suite._build import file_entries, guarded, task_payloads

    label = built.spec.task
    entry = manifest.task(label)
    if built.task_commitment is not None and built.task_commitment != entry["task_commitment"]:
        raise SuiteMismatch(label, "descriptor")
    produced = guarded(built.spec, lambda: file_entries(label, task_payloads(built), None))
    found = compare_task(label, entry["files"], produced)
    if found:
        raise found[0]


def check_truth_gate(task: str, frames: Mapping[str, pd.DataFrame], manifest: Manifest) -> None:
    """Apply the truth gate of D-162 to the regenerated published frames of a task.

    Equality with the manifest, in this order, of: every column digest of
    ``test_policies`` (and its rows and column names); the exact digest of
    ``train_policies.claim_count``; the exact digests of
    ``train_claims.policy_id`` and ``train_claims.claim_date``; the row
    count of ``train_claims``; the float digest of ``train_claims.amount``.

    Parameters
    ----------
    task : str
        The task label.
    frames : mapping
        `insbench.suite._build.published_frames` of the regenerated task.
    manifest : Manifest
        The committed manifest.

    Raises
    ------
    SuiteMismatch
        The first difference (kinds ``rows``, ``exact``, ``float``).
    """
    test_path = f"{task}/test_policies.csv.gz"
    expected_test = manifest.file(test_path)
    actual_test = csv_entry(test_path, frames["test_policies"], None)
    mismatch = compare_file(task, expected_test, actual_test)
    if mismatch is not None:
        raise mismatch
    policies, claims = frames["train_policies"], frames["train_claims"]
    checks: list[tuple[str, str, Callable[[Any], dict[str, Any]], Any]] = [
        ("train_policies.csv.gz", "claim_count", exact_digest, policies["claim_count"]),
        ("train_claims.csv.gz", "policy_id", exact_digest, claims["policy_id"]),
        ("train_claims.csv.gz", "claim_date", exact_digest, claims["claim_date"]),
    ]
    for file, column, digest, values in checks:
        if compare_column_digest(manifest.column(f"{task}/{file}", column), digest(values)):
            raise SuiteMismatch(task, "exact", file, column)
    if manifest.file(f"{task}/train_claims.csv.gz")["rows"] != len(claims):
        raise SuiteMismatch(task, "rows", "train_claims.csv.gz")
    expected_amount = manifest.column(f"{task}/train_claims.csv.gz", "amount")
    if compare_column_digest(expected_amount, float_digest(claims["amount"])):
        raise SuiteMismatch(task, "float", "train_claims.csv.gz", "amount")


# --- verification ------------------------------------------------------------------------------


class _Source:
    """The published files under a root: task folders and archives, or one archive."""

    def __init__(self, root: Path, manifest: Manifest) -> None:
        self.root = root
        self.manifest = manifest
        self.single = root.is_file()
        self._opened: dict[Path, zipfile.ZipFile | None] = {}
        if self.single and self.record is None and not zipfile.is_zipfile(root):
            raise ValueError(f"{os.fspath(root)} is neither a directory nor a ZIP archive")

    @property
    def record(self) -> Mapping[str, Any] | None:
        """The manifest entry of a root that is one archive, found by its file name."""
        for record in self.manifest.document["archives"]:
            if self.single and record["name"] == self.root.name:
                return MappingProxyType(record)
        return None

    def close(self) -> None:
        for archive in self._opened.values():
            if archive is not None:
                archive.close()

    def _archives_of(self, task: str) -> Iterator[zipfile.ZipFile]:
        """Yield the readable archives that hold a task (none if it has a folder)."""
        if self.single:
            paths = [self.root]
        elif (self.root / task).is_dir():
            paths = []
        else:
            paths = [
                self.root / str(record["name"])
                for record in self.manifest.document["archives"]
                if task in record["tasks"] and (self.root / str(record["name"])).is_file()
            ]
        for path in paths:
            if path not in self._opened:
                try:
                    self._opened[path] = zipfile.ZipFile(path)
                except (OSError, zipfile.BadZipFile):  # damaged: its "bytes" line says so
                    self._opened[path] = None
            archive = self._opened[path]
            if archive is not None:
                yield archive

    def _find(self, path: str) -> Path | tuple[zipfile.ZipFile, zipfile.ZipInfo] | None:
        """Return where ``<task>/<file>`` lies, or None if it is absent.

        A task folder under the root is the only source of its files; the
        archives of the manifest found under the root are read for a task
        without a folder.
        """
        task = path.partition("/")[0]
        if not self.single and (self.root / task).is_dir():
            local = self.root / path
            return local if local.is_file() else None
        for archive in self._archives_of(task):
            try:
                return archive, archive.getinfo(path)
            except KeyError:
                continue
        return None

    def read(self, path: str) -> bytes | None:
        """Return the bytes of ``<task>/<file>``, or None if it is absent.

        A damaged archive member reads as no bytes.
        """
        found = self._find(path)
        if found is None or isinstance(found, Path):
            return None if found is None else found.read_bytes()
        try:
            return read_member(*found)
        except ValueError:
            return b""

    def mismatch(self, task: str, record: Mapping[str, Any]) -> SuiteMismatch | None:
        """Compare a file of a task with its size and SHA-256; one of another size is not read."""
        name = _file_name(record)
        found = self._find(record["path"])
        if found is None or isinstance(found, Path):
            return _bytes_mismatch(task, name, record, found)
        size = found[1].file_size
        if size == record["bytes"]:
            content = self.read(record["path"])
            if content is not None and hashlib.sha256(content).hexdigest() == record["sha256"]:
                return None
        return SuiteMismatch(task, "bytes", name)

    def names(self, task: str) -> set[str]:
        """Return the file names present for a task."""
        folder = self.root / task
        if not self.single and folder.is_dir():
            return {item.name for item in folder.iterdir()}
        prefix = f"{task}/"
        return {
            name.removeprefix(prefix)
            for archive in self._archives_of(task)
            for name in archive.namelist()
            if name.startswith(prefix)
        }

    def unlisted(self) -> list[str]:
        """Return what lies beside the task folders as if it were part of the suite, but is not.

        That is an archive (``.zip``) or an array file (``.npz``, the form of
        a truth table) that the manifest does not list, and a folder with a
        ``task.json`` that is not a task of the manifest. Any other entry is
        left alone: a participant may keep own files there.
        """
        if self.single:
            return []
        document = self.manifest.document
        listed = {str(record["name"]) for record in document["archives"]}
        tasks = set(self.manifest.tasks())
        return sorted(
            item.name
            for item in self.root.iterdir()
            if (item.name not in tasks and (item / "task.json").is_file())
            or (item.suffix.lower() in (".zip", ".npz") and item.name not in listed)
        )


def _printable(name: str) -> str:
    """Return a file name found on disk in a form that is safe in a log: no control sequence."""
    return re.sub(r"[^A-Za-z0-9._/-]", "?", name)


def _bytes_mismatch(
    owner: str, name: str, record: Mapping[str, Any], local: Path | None
) -> SuiteMismatch | None:
    """Compare a file on disk with its size and SHA-256; a file of another size is not read."""
    if local is None or not local.is_file():
        return SuiteMismatch(owner, "rows", name)
    if local.stat().st_size == record["bytes"]:
        with open(local, "rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() == record["sha256"]:
                return None
    return SuiteMismatch(owner, "bytes", name)


def _verify_shared(source: _Source, manifest: Manifest) -> list[str]:
    """Check the suite level under a root: shared files, archives present, unlisted entries.

    A root that is one archive is checked against its own entry, if its file
    name has one, and has no suite-level files.
    """
    suite = manifest.suite
    checks: list[tuple[str, Path, Mapping[str, Any]]] = []
    if source.single:
        if source.record is not None:
            checks.append((source.root.name, source.root, source.record))
    else:
        for record in manifest.document["shared"]:
            checks.append((str(record["path"]), source.root / str(record["path"]), record))
        for record in manifest.document["archives"]:
            local = source.root / str(record["name"])
            if local.is_file():  # an archive is optional: its tasks may be there as folders
                checks.append((str(record["name"]), local, record))
    lines: list[str] = []
    for name, local, record in checks:
        found = _bytes_mismatch(suite, name, record, local)
        if found is not None:
            lines.append(str(found))
    lines.extend(str(SuiteMismatch(suite, "rows", _printable(x))) for x in source.unlisted())
    return lines


def _regenerate_shared(manifest: Manifest, source: _Source | None) -> list[str]:
    """Compare the regenerated postcode table with the manifest and, in mode full, its file."""
    from insbench.suite._build import published_columns, shared_entries, shared_payloads

    suite = manifest.suite
    payloads = shared_payloads(suite)
    listed = {str(record["path"]): record for record in manifest.document["shared"]}
    lines: list[str] = []
    for produced in shared_entries(payloads, with_bytes=False):
        name = produced["path"]
        frame = payloads[name][1]
        if frame is None:  # a text file: its bytes are checked by the files mode
            continue
        if name not in listed:
            lines.append(str(SuiteMismatch(suite, "rows", name)))
            continue
        found = compare_file(suite, listed[name], produced)
        if found is not None:
            lines.append(str(found))
        if source is not None and not source.single and (source.root / name).is_file():
            columns, categories = published_columns({name: frame})
            data = (source.root / name).read_bytes()
            lines.extend(_table_mismatch(suite, name, frame, data, columns[name], categories))
    return lines


def _verify_task_files(source: _Source, manifest: Manifest, label: str) -> list[str]:
    """Check the files of one task: present, with the size and SHA-256 of the manifest."""
    lines: list[str] = []
    entry = manifest.task(label)
    listed = {_file_name(record) for record in entry["files"]}
    for record in entry["files"]:
        found = source.mismatch(label, record)
        if found is not None:
            lines.append(str(found))
    for extra in sorted(source.names(label) - listed):
        lines.append(str(SuiteMismatch(label, "rows", _printable(extra))))
    return lines


def _content_differences(
    source: _Source, label: str, manifest: Manifest, trusted: Manifest
) -> list[SuiteMismatch]:
    """Return how files that only `manifest` vouches for differ from the trusted digests (D-213).

    A forged manifest can keep every true digest and record the size and the
    SHA-256 of another file. A true one may record another SHA-256 as well,
    because compressed bytes depend on the platform: so the content decides. A
    file that differs from `manifest` itself has its line and is not read here.
    """
    reference = {record["path"]: record for record in trusted.task(label)["files"]}
    doubtful = [
        record
        for record in manifest.task(label)["files"]
        if record["path"] in reference
        and record["sha256"] != reference[record["path"]]["sha256"]
        and source.mismatch(label, record) is None
    ]
    if not doubtful:
        return []
    layout = _json_or_none(source.read(f"{label}/task.json"))
    columns: Mapping[str, Any] = {}  # of the file: another one has its own line
    categories: Mapping[str, Any] = {}
    if isinstance(layout, Mapping) and _is_columns(layout.get("columns")):
        columns = layout["columns"]
        if isinstance(layout.get("categories"), Mapping):
            categories = layout["categories"]
    found: list[SuiteMismatch] = []
    for record in doubtful:
        path, name = str(record["path"]), _file_name(record)
        data = source.read(path)
        if name.endswith(".json"):
            try:
                actual = json_entry(path, _json_or_none(data), None)
            except (TypeError, ValueError, RecursionError):  # what no suite document holds
                found.append(SuiteMismatch(label, "exact", name, "skeleton"))
                continue
            found.extend(_file_differences(label, reference[path], actual))
        else:
            listed = columns.get(name.removesuffix(".csv.gz"))
            found.extend(_table_differences(label, name, reference[path], data, listed, categories))
    return found


def _json_or_none(data: bytes | None) -> Any:
    """Return a JSON document of unknown origin, or None if the bytes are not one."""
    try:
        return None if data is None else json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError):  # not UTF-8, not JSON or nested too deeply
        return None


def _table_differences(
    owner: str,
    name: str,
    expected: Mapping[str, Any],
    data: bytes | None,
    columns: Sequence[Sequence[str]] | None,
    categories: Mapping[str, Mapping[str, Any]],
) -> list[SuiteMismatch]:
    """Return every difference between the bytes of a table and its trusted entry."""
    if data is None or columns is None:
        return [SuiteMismatch(owner, "rows", name)]
    try:
        actual = csv_entry(str(expected["path"]), read_csv_gz(data, columns, categories), None)
    except ValueError:
        return [SuiteMismatch(owner, "rows", name)]
    return list(_file_differences(owner, expected, actual))


def _shared_content_differences(
    source: _Source, manifest: Manifest, trusted: Manifest
) -> list[SuiteMismatch]:
    """Do as `_content_differences` for the postcode table and the archives under a root.

    The members of an archive must be the files of its tasks, each with the
    SHA-256 of `manifest`, whose content is compared for the selected tasks.
    ``README.txt`` holds no data and is not compared.
    """
    from insbench.suite._build import published_columns, shared_payloads

    suite = manifest.suite
    known = {
        str(record.get("path", record.get("name"))): record
        for record in (*trusted.document["shared"], *trusted.document["archives"])
    }

    def doubtful(name: str, local: Path, record: Mapping[str, Any]) -> bool:
        return (
            (name not in known or known[name]["sha256"] != record["sha256"])
            and local.is_file()
            and _bytes_mismatch(suite, name, record, local) is None
        )

    found: list[SuiteMismatch] = []
    if not source.single:
        for record in manifest.document["shared"]:
            name = str(record["path"])
            if "columns" in record and name in known and doubtful(name, source.root / name, record):
                frame = shared_payloads(suite)[name][1]
                assert frame is not None
                columns, categories = published_columns({name: frame})
                data = (source.root / name).read_bytes()
                found.extend(
                    _table_differences(suite, name, known[name], data, columns[name], categories)
                )
    records = manifest.document["archives"]
    if source.single:
        records = [] if source.record is None else [source.record]
    for record in records:
        name = str(record["name"])
        local = source.root if source.single else source.root / name
        if doubtful(name, local, record):
            files = [file for label in record["tasks"] for file in manifest.task(label)["files"]]
            problem = _archive_problem(local, files)
            if problem is not None:
                found.append(SuiteMismatch(suite, problem, name))
    return found


def _archive_problem(path: Path, files: Sequence[Mapping[str, Any]]) -> str | None:
    """Return the kind of the first difference between an archive and the files it should hold."""
    expected = {str(file["path"]): file for file in files}
    try:
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            if sorted(member.filename for member in members) != sorted(expected):
                return "rows"
            for member in members:
                data = read_member(archive, member)
                if hashlib.sha256(data).hexdigest() != expected[member.filename]["sha256"]:
                    return "bytes"
    except (ValueError, zipfile.BadZipFile):
        return "bytes"
    return None


def _values_mismatch(task: str, name: str, column: str, want: Any, got: Any) -> str | None:
    """Compare a regenerated column with the column read from a file (mode full)."""
    from insbench._digest import canonical_bytes, is_float_column

    if len(want) != len(got):
        return str(SuiteMismatch(task, "rows", name))
    if is_float_column(want) or is_float_column(got):
        a = np.asarray(want, dtype=np.float64)
        b = np.asarray(got, dtype=np.float64)
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            return str(SuiteMismatch(task, "float", name, column))
        keep = ~np.isnan(a)
        if not np.all(np.isclose(b[keep], a[keep], rtol=RTOL, atol=0.0)):
            return str(SuiteMismatch(task, "float", name, column))
        return None
    if canonical_bytes(want) != canonical_bytes(got):
        return str(SuiteMismatch(task, "exact", name, column))
    return None


def _json_close(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, float) or isinstance(b, float):
        if not (isinstance(a, float) and isinstance(b, float)):
            return False
        return math.isclose(a, b, rel_tol=RTOL, abs_tol=JSON_ATOL)
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return set(a) == set(b) and all(_json_close(a[key], b[key]) for key in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_close(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def _table_mismatch(
    owner: str,
    name: str,
    frame: pd.DataFrame,
    data: bytes,
    columns: Sequence[Sequence[str]],
    categories: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Return the first difference between a regenerated table and its file, if any."""
    try:
        read = read_csv_gz(data, columns, categories)
    except ValueError:
        return [str(SuiteMismatch(owner, "rows", name))]
    for column in frame.columns:
        found = _values_mismatch(owner, name, str(column), frame[column], read[column])
        if found is not None:
            return [found]
    return []


def _document_mismatch(owner: str, name: str, payload: Any, data: bytes) -> list[str]:
    """Return the difference between a regenerated JSON document and its file, if any."""
    skeleton = [str(SuiteMismatch(owner, "exact", name, "skeleton"))]
    try:
        read = strip_versions(json.loads(data.decode("utf-8")))
    except (ValueError, RecursionError):  # not UTF-8, not JSON or nested too deeply
        return skeleton
    produced = strip_versions(payload)
    if _json_close(produced, read):
        return []
    try:
        same = json_digest(produced)["skeleton_sha256"] == json_digest(read)["skeleton_sha256"]
    except (TypeError, ValueError):  # a value that no suite document holds, such as NaN
        same = False
    return [str(SuiteMismatch(owner, "float", name, "floats"))] if same else skeleton


def _verify_full(
    source: _Source, label: str, produced: Mapping[str, Any], document: Mapping[str, Any]
) -> list[str]:
    """Compare every regenerated file of a task with the file read by the loader."""
    lines: list[str] = []
    for name, payload in produced.items():
        data = source.read(f"{label}/{name}")
        if data is None:
            continue  # reported by the files mode
        if name.endswith(".json"):
            lines.extend(_document_mismatch(label, name, payload, data))
        else:
            columns = document["columns"][name.removesuffix(".csv.gz")]
            lines.extend(
                _table_mismatch(label, name, payload, data, columns, document["categories"])
            )
    return lines


def verify(
    root: str | os.PathLike[str] | None = None,
    *,
    suite: str = "suite-2027.1",
    tasks: Iterable[str] | None = None,
    mode: str = "files",
    manifest: str | os.PathLike[str] | None = None,
) -> list[str]:
    """Check published or regenerated suite files against the manifest (spec §14.6.8).

    Provisional (spec §14).

    An empty result says that the files belong to the manifest that was used,
    not that this manifest is the published one: a directory that brings its
    own ``manifest.json`` is compared with that. If the installed insbench
    holds a complete manifest of the suite, the one of the directory must
    agree with it: every difference between the two in a selected task (its
    commitment, world attempt, row counts and digests) is a mismatch too, and
    a file whose SHA-256 the complete manifest does not record is read and its
    content compared with the digests there. Otherwise, for a download from a
    source you do not trust, pass a copy of the manifest that you do as
    `manifest`; it is taken as it is.

    Parameters
    ----------
    root : str or os.PathLike, optional
        A directory of task folders (and archives), or one suite archive
        (its manifest lies beside it). Needed by the modes ``"files"`` and
        ``"full"``; in mode ``"regenerate"`` it only says where the manifest
        lies.
    suite : str, default "suite-2027.1"
        The suite.
    tasks : iterable of str, optional
        Task labels; ``None`` selects every task of the manifest in mode
        ``"files"`` and ``"full"`` (for a root that is one archive of the
        manifest, the tasks of that archive) and every open or revealed task
        in mode ``"regenerate"``. In mode ``"full"`` a hidden task without a
        revealed key is not rebuilt; its files are compared as in mode
        ``"files"``.
    mode : str, default "files"
        ``"files"``: every file exists with the size and SHA-256 of the
        manifest, no task folder holds another file, every archive that is
        present has the recorded bytes, and `root` holds no other ``.zip`` or
        ``.npz`` file and no folder of an unlisted task. ``"regenerate"``: every selected
        task and the postcode table are rebuilt in memory and compared with
        the manifest by rows, column names and digests. ``"full"``: both, and
        every regenerated column against the column read from the file
        (exact columns value by value, floats to ``rtol`` 1e-10).
    manifest : str or os.PathLike, optional
        The manifest file, which must exist; by default that of `root`, else
        the package data.

    Returns
    -------
    list of str
        One line per mismatch, ``str(SuiteMismatch)``; empty when everything
        is equal.

    Raises
    ------
    ValueError
        For an unknown mode, a `root` that is missing, does not exist or is
        neither a directory nor a ZIP archive, a task that is not in the
        manifest, a manifest without file sizes in the modes that read files,
        or a hidden task without a revealed task key in the modes that
        regenerate (regenerating it needs the key, which only the command
        takes). All of this is checked before the first task.
    """
    return run_verification(root, suite=suite, tasks=tasks, mode=mode, manifest=manifest)


def run_verification(
    root: str | os.PathLike[str] | None = None,
    *,
    suite: str = "suite-2027.1",
    tasks: Iterable[str] | None = None,
    mode: str = "files",
    manifest: str | os.PathLike[str] | None = None,
    key: bytes | None = None,
    report: Callable[[str, list[str]], None] | None = None,
) -> list[str]:
    """`verify` with an optional master key for hidden tasks (the command's path).

    The key passes `insbench.suite._keys.check_key` before anything is
    checked. `report`, if given, is called once per task with its label and
    its mismatch lines (an empty list for an equal task). The result holds the
    lines of the suite level first, which `report` does not get.

    A manifest found beside the files is compared with the packaged one, if
    that is complete or retired (`disagreements`; D-213), and the modes that
    read files compare the content of those that only the manifest found
    vouches for (`_content_differences`). An explicit `manifest` is the
    caller's own choice of trust and is not compared.
    """
    from insbench.suite._definition import get_suite
    from insbench.suite._keys import check_key

    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; one of {', '.join(MODES)}")
    if mode in ("files", "full") and root is None:
        raise ValueError(f"mode {mode!r} needs a directory or an archive")
    if root is not None and not Path(root).exists():
        raise ValueError(f"{os.fspath(root)} does not exist")
    loaded = read_manifest(suite, root=root, path=manifest)
    if mode in ("files", "full") and loaded.document["generator"] is None:
        raise ValueError(f"the manifest of {suite} records no file bytes; use --regenerate")
    if key is not None:
        check_key(key, get_suite(suite))
    beside = manifest is None and manifest_file(root) is not None
    trusted = _trusted_manifest(suite) if beside else None
    given = None if root is None else _Source(Path(root), loaded)
    source = None if mode == "regenerate" else given

    def needs_key(label: str) -> bool:
        entry = loaded.task(label)  # ValueError for a task that is not in the manifest
        return (
            mode != "files"
            and key is None
            and entry["visibility"] == "hidden"
            and entry["task_key"] is None
        )

    if tasks is None:
        single = None if source is None else source.record
        labels = loaded.tasks() if single is None else single["tasks"]
        # Mode full compares the files of every task and rebuilds those it can (spec §14.6.8).
        selected = [label for label in labels if mode == "full" or not needs_key(label)]
    else:
        selected = list(tasks)
        for label in selected:
            if needs_key(label):
                raise ValueError(f"task {label} is hidden: regenerating it needs the key")
    lines: list[str] = []
    try:
        untrue = [] if trusted is None else _shared_disagreements(loaded, trusted)
        if trusted is not None and source is not None:
            untrue.extend(_shared_content_differences(source, loaded, trusted))
        found: list[str] = []
        if source is not None:
            found.extend(_verify_shared(source, loaded))
        if mode in ("regenerate", "full"):
            found.extend(_regenerate_shared(loaded, source))
        lines.extend(_merged(untrue, found))
        for label in selected:
            untrue = [] if trusted is None else disagreements(label, loaded, trusted)
            if trusted is not None and source is not None:
                untrue.extend(_content_differences(source, label, loaded, trusted))
            found = []
            if source is not None:
                found.extend(_verify_task_files(source, loaded, label))
            if mode in ("regenerate", "full") and not needs_key(label):
                found.extend(_regenerate(label, loaded, key, source))
            task_lines = _merged(untrue, found)
            if report is not None:
                report(label, task_lines)
            lines.extend(task_lines)
    finally:
        if source is not None:
            source.close()
    return lines


def _regenerate(
    label: str, manifest: Manifest, key: bytes | None, source: _Source | None
) -> list[str]:
    """Rebuild a task and compare it with the manifest and, in mode full, with its files."""
    from insbench.suite._build import file_entries, guarded, rebuild_task, task_payloads
    from insbench.suite._definition import get_suite

    definition = get_suite(manifest.suite)
    spec = definition.task(label)
    entry = manifest.task(label)
    revealed = entry["task_key"]
    try:
        built = rebuild_task(
            spec,
            manifest,
            key=key if spec.visibility == "hidden" and revealed is None else None,
            task_key=None if revealed is None else bytes.fromhex(str(revealed)),
            definition=definition,
        )
    except SuiteMismatch as mismatch:
        return [str(mismatch)]

    def produce() -> tuple[dict[str, Any], list[SuiteMismatch]]:
        payloads = task_payloads(built)
        return payloads, compare_task(label, entry["files"], file_entries(label, payloads, None))

    payloads, found = guarded(spec, produce)
    lines = [str(mismatch) for mismatch in found]
    if source is not None:
        lines.extend(_verify_full(source, label, payloads, payloads["task.json"]))
    return lines
