"""Submission files: writing, reading and validation (internal; spec §14.7, D-166, D-167).

A submission is data, never code: one directory ``<submission_id>/`` with
``submission.json`` and one ``<task>.<target>.npy`` per task and target that
is predicted. A prediction file is a NumPy ``.npy`` file of format 1.0 holding
a little-endian float32 vector of the length of the task's test part, aligned
by position with ``<task>/test_policies.csv.gz``; its 128-byte header is
compared byte for byte with `npy_header` and never parsed.

* `write_predictions` aligns predictions by ``policy_id`` on the
  participant's machine and writes one file atomically;
* `finalize_submission` writes ``submission.json`` and validates the
  directory;
* `read_submission` applies every rule numbered E101 to E309 and returns a
  `Submission` or raises `SubmissionError` with the problems in check order.
  It reads a directory or a mapping file name -> bytes (what the bot holds),
  uses the public manifest only, and never calls ``numpy.load``, ``pickle``,
  ``zipfile``, ``ast.literal_eval`` or ``eval``.

Every message is the exact text of spec §14.7.4; a value taken from the
submission is printed through `show`. No message depends on secret data.
"""

import codecs
import contextlib
import copy
import hashlib
import json
import os
import pathlib
import re
import stat
import tempfile
import unicodedata
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import numpy as np
import numpy.typing as npt
from numpy.typing import NDArray

from insbench import __version__, _digest

if TYPE_CHECKING:
    from insbench.suite._definition import TaskSpec
    from insbench.suite._manifest import Manifest

__all__ = [
    "AMOUNT_RANGE",
    "DECLARATIONS",
    "FREQUENCY_RANGE",
    "HEADER_BYTES",
    "KEYS",
    "LICENCE",
    "MAX_JSON_BYTES",
    "MAX_JSON_DEPTH",
    "MAX_PROBLEMS",
    "PARTS",
    "SUBMISSION_ID",
    "SUBMISSION_JSON",
    "TARGETS",
    "Problem",
    "Submission",
    "SubmissionError",
    "SuiteLayout",
    "finalize_submission",
    "npy_header",
    "prediction_problems",
    "read_submission",
    "show",
    "suite_layout",
    "write_predictions",
]

TARGETS: Final = ("frequency", "severity", "pure_premium")
"""The targets of a task, in the order of the tables (spec §14.4)."""

PARTS: Final = ("hidden", "open")
"""The parts of a cell of a submission (spec §14.7.3)."""

SUBMISSION_JSON: Final = "submission.json"
MAX_JSON_BYTES: Final = 131_072
"""The largest ``submission.json`` accepted (E201)."""

MAX_JSON_DEPTH: Final = 100
"""The most nested arrays and objects of ``submission.json``, the outermost included (E202).

A valid document has three. The recursion limit of ``json.loads`` depends on the Python version
(about 990 levels on 3.11, 9 997 on 3.12, none below the size limit on 3.14); this limit is the
same everywhere, so that a file gets the same codes locally and in CI.
"""

MAX_PROBLEMS: Final = 20
"""At most this many problems are reported per submission (spec §14.7.4)."""

HEADER_BYTES: Final = 128
"""The length of the header of a prediction file (`npy_header`)."""

LICENCE: Final = "CC0-1.0"
"""The licence of every submission (E210; owner-approved, O7)."""

SCHEMA: Final = 1
"""The schema of ``submission.json``."""

FREQUENCY_RANGE: Final = (1e-9, 1e3)
"""The decimal range of a frequency prediction (spec §14.7.1)."""

AMOUNT_RANGE: Final = (1e-6, 1e12)
"""The decimal range of a severity or pure-premium prediction (spec §14.7.1)."""

_RANGES: Final = {
    "frequency": FREQUENCY_RANGE,
    "severity": AMOUNT_RANGE,
    "pure_premium": AMOUNT_RANGE,
}
_RANGES_32: Final = {
    target: (np.float32(low), np.float32(high)) for target, (low, high) in _RANGES.items()
}
"""The float32 images of the ranges: the reader compares the stored values with them."""
_RANGE_TEXT: Final = {
    "frequency": ("1e-9", "1e3"),
    "severity": ("1e-6", "1e12"),
    "pure_premium": ("1e-6", "1e12"),
}

SUBMISSION_ID: Final = re.compile(r"[a-z0-9][a-z0-9-]{2,39}")
"""A submission id (used with ``fullmatch``): 3 to 40 characters."""

KEYS: Final = (
    "schema",
    "suite",
    "submission_id",
    "method",
    "authors",
    "team",
    "description",
    "code_url",
    "paper_url",
    "track",
    "declarations",
    "licence",
    "packed_with",
    "files",
)
"""The keys of ``submission.json``, in the order of spec §14.7.2."""

DECLARATIONS: Final = (
    "uses_generator_code",
    "uses_other_worlds",
    "uses_open_truth",
    "uses_external_data",
    "per_task_manual_tuning",
    "derived_from",
)
"""The keys of ``declarations``, in the order of spec §14.7.2."""

_BLIND: Final = DECLARATIONS[:3]
"""The declarations that track ``"blind"`` requires to be false (E209)."""
_TRACKS: Final = ("blind", "open")
_REFERENCE: Final = "reference"
_FILE_KEYS: Final = ("sha256", "n")

_URL: Final = re.compile(r"https://[A-Za-z0-9.-]+(:[0-9]{1,5})?(/[^\s\"'<>]*)?")
_VERSION: Final = re.compile(r"[0-9A-Za-z.+-]{1,40}")
_SHA256: Final = re.compile(r"[0-9a-f]{64}")
_NOT_ALLOWED: Final = frozenset({"Cc", "Cf", "Cs", "Co", "Cn"})
_JOINERS: Final = frozenset({"\u200c", "\u200d"})
_LONGEST_INT: Final = 100
"""JSON integers with more digits are refused as values (Python limits ``int(str)``)."""

_ID_RULE: Final = (
    "3-40 characters: lower-case letters, digits, hyphens; first character a letter or digit"
)
_PHRASES: Final = {
    "schema": "an integer equal to 1",
    "submission_id": f"a submission id ({_ID_RULE})",
    "method": "a string of 3-80 characters",
    "authors": "a list of 1-20 names of 1-80 characters",
    "team": "null or a string of at most 80 characters",
    "description": "a string of at most 1000 characters",
    "code_url": "null or an https URL of at most 200 characters",
    "paper_url": "null or an https URL of at most 200 characters",
    "track": '"blind" or "open"',
    "packed_with": "a version string",
    "object": "an object",
    "bool": "true or false",
    "derived_from": "a list of at most 20 distinct submission ids",
    "sha256": "64 lower-case hexadecimal digits",
    "n": "the number of test policies of the task",
}
"""The fixed ``{expected}`` phrases of E205 (spec §14.7.4)."""


# --- problems --------------------------------------------------------------------------


class Problem(NamedTuple):
    """One problem of a submission."""

    code: str
    """``"E101"`` ... ``"E309"``."""
    message: str
    """The exact text of spec §14.7.4."""


class SubmissionError(ValueError):
    """A submission is not valid.

    ``str()`` is one line per problem, ``"<code> <message>"``.

    Parameters
    ----------
    problems : sequence of Problem
        One to `MAX_PROBLEMS` problems in check order; more are cut.

    Attributes
    ----------
    problems : tuple of Problem
        The problems, in check order.
    """

    problems: tuple[Problem, ...]

    def __init__(self, problems: Sequence[Problem]) -> None:
        kept = tuple(Problem(*problem) for problem in problems)[:MAX_PROBLEMS]
        if not kept:
            raise ValueError("a SubmissionError needs at least one problem")
        self.problems = kept
        super().__init__("\n".join(f"{problem.code} {problem.message}" for problem in kept))

    def __reduce__(self) -> tuple[type["SubmissionError"], tuple[tuple[Problem, ...]]]:
        return (type(self), (self.problems,))


def show(value: object) -> str:
    """Return the printable form of a value taken from a submission or from GitHub.

    ``ascii(value)``, cut to 80 characters (77 and ``"..."``), so that no
    control, bidirectional or non-ASCII character of a participant reaches a
    message (spec §14.7.4).

    Parameters
    ----------
    value : object
        The value.

    Returns
    -------
    str
        At most 80 printable ASCII characters.
    """
    text = ascii(value)
    return text if len(text) <= 80 else text[:77] + "..."


def npy_header(n: int) -> bytes:
    r"""Return the 128-byte header of a prediction file of length `n` (spec §14.7.1).

    The magic ``\x93NUMPY``, version 1.0, the header length 118 and the
    dictionary of a little-endian float32 vector of shape ``(n,)``, padded
    with spaces and ended by a newline: exactly what ``numpy.save`` writes for
    such a vector.

    Parameters
    ----------
    n : int
        The length, ``1 <= n < 10**21``.

    Returns
    -------
    bytes
        128 bytes.

    Raises
    ------
    ValueError
        If `n` is not an integer in that range.

    Examples
    --------
    >>> header = npy_header(40000)
    >>> len(header), header[:10].hex()
    (128, '934e554d505901007600')
    >>> header[10:71]
    b"{'descr': '<f4', 'fortran_order': False, 'shape': (40000,), }"
    """
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n < 10**21:
        raise ValueError("the length of a prediction file must be an integer in [1, 10**21)")
    text = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({n},), }}"
    return b"\x93NUMPY\x01\x00\x76\x00" + text.encode("ascii") + b" " * (117 - len(text)) + b"\n"


# --- the suite as the manifest describes it --------------------------------------------


@dataclass(frozen=True)
class SuiteLayout:
    """The tasks and cells of a suite, read from its manifest.

    Attributes
    ----------
    suite : str
        The suite name.
    tasks : Mapping[str, tuple[str, str]]
        Task label -> (cell label, visibility), in definition order.
    cells : Mapping[str, Mapping[str, tuple[str, ...]]]
        Cell label -> part (``"hidden"``, ``"open"``) -> task labels in label
        order; cells in definition order.
    names : Mapping[str, tuple[str, str]]
        Every allowed prediction file name -> (task label, target).
    n_test : Mapping[str, int]
        Task label -> number of test policies.
    """

    suite: str
    tasks: Mapping[str, tuple[str, str]]
    cells: Mapping[str, Mapping[str, tuple[str, ...]]]
    names: Mapping[str, tuple[str, str]]
    n_test: Mapping[str, int]

    @property
    def max_files(self) -> int:
        """The most entries a submission directory may hold (E103): ``1 + 3 * n_tasks``."""
        return 1 + len(TARGETS) * len(self.tasks)


def suite_layout(manifest: "Manifest") -> SuiteLayout:
    """Return the tasks and cells that a manifest lists.

    Parameters
    ----------
    manifest : Manifest
        A suite manifest (spec §14.6.4); its tasks are in definition order.

    Returns
    -------
    SuiteLayout
        The layout.

    Raises
    ------
    ValueError
        If the task list of the manifest is malformed.
    """
    suite = manifest.suite
    entries = manifest.document.get("tasks")
    if not isinstance(entries, Sequence) or isinstance(entries, str):
        raise ValueError(f"the manifest of {suite} has no task list")
    tasks: dict[str, tuple[str, str]] = {}
    cells: dict[str, dict[str, list[str]]] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError(f"the manifest of {suite} has a malformed task entry")
        label, cell, visibility = entry.get("task"), entry.get("cell"), entry.get("visibility")
        if not isinstance(label, str) or not isinstance(cell, str) or visibility not in PARTS:
            raise ValueError(f"the manifest of {suite} has a malformed task entry")
        if label in tasks:
            raise ValueError(f"the manifest of {suite} lists task {label} twice")
        tasks[label] = (cell, str(visibility))
        cells.setdefault(cell, {part: [] for part in PARTS})[str(visibility)].append(label)
    names = {f"{label}.{target}.npy": (label, target) for label in tasks for target in TARGETS}
    return SuiteLayout(
        suite=suite,
        tasks=MappingProxyType(tasks),
        cells=MappingProxyType(
            {
                cell: MappingProxyType({part: tuple(labels) for part, labels in parts.items()})
                for cell, parts in cells.items()
            }
        ),
        names=MappingProxyType(names),
        n_test=MappingProxyType({label: int(manifest.n_test(label)) for label in tasks}),
    )


# --- the result ------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Submission:
    r"""A valid submission (spec §14.7.5).

    Equality is identity: compare `files_sha256` and `metadata` to compare
    two submissions.

    Attributes
    ----------
    suite : str
        The suite.
    submission_id : str
        The submission id, equal to the directory name.
    metadata : Mapping[str, object]
        ``submission.json`` as parsed, without ``schema`` and ``files``, keys
        in the order of spec §14.7.2 (read-only; nested values are copies).
    files : Mapping[str, numpy.ndarray]
        File name -> read-only float32 vector of the test length, in sorted
        name order.
    files_sha256 : str
        SHA-256 hex of the lines ``"<name> <sha256>\n"``, sorted by name.
    cells : Mapping[str, Mapping[str, frozenset[str]]]
        Target -> cell label -> parts present (``"hidden"``, ``"open"``);
        every present cell is complete.
    """

    suite: str
    submission_id: str
    metadata: Mapping[str, object]
    files: Mapping[str, NDArray[np.float32]]
    files_sha256: str
    cells: Mapping[str, Mapping[str, frozenset[str]]]


# --- sources ---------------------------------------------------------------------------


class _Entry(NamedTuple):
    """One entry of a submission directory."""

    name: str
    mode: str | None
    """The git mode if the entry is not a regular, non-executable file; else None."""
    size: int
    read: Callable[[int], bytes]
    """Return at most the given number of bytes of the file."""


def _mapping_entries(source: Mapping[str, bytes]) -> list[_Entry]:
    entries = []
    for name, data in source.items():
        if not isinstance(name, str):
            raise TypeError("the file names of a submission mapping must be strings")
        if not isinstance(data, bytes | bytearray | memoryview):
            raise TypeError("the files of a submission mapping must be bytes")
        content = bytes(data)

        def read(limit: int, content: bytes = content) -> bytes:
            return content[:limit]

        entries.append(_Entry(name, None, len(content), read))
    return entries


def _git_mode(mode: int) -> str | None:
    """Return the git mode of an entry that is not a regular non-executable file, else None."""
    if stat.S_ISREG(mode):
        return "100755" if mode & stat.S_IXUSR else None
    if stat.S_ISLNK(mode):
        return "120000"
    if stat.S_ISDIR(mode):
        return "040000"
    return f"{stat.S_IFMT(mode):06o}"


def _directory_entries(path: str) -> list[_Entry]:
    entries = []
    with os.scandir(path) as listing:
        for item in listing:
            info = item.stat(follow_symlinks=False)

            def read(limit: int, where: str = item.path) -> bytes:
                with open(where, "rb") as handle:
                    return handle.read(limit)

            entries.append(_Entry(item.name, _git_mode(info.st_mode), info.st_size, read))
    return entries


# --- submission.json -------------------------------------------------------------------


class _JsonProblemError(Exception):
    """A reason of E202 found while parsing."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _HugeInt:
    """A JSON integer with too many digits: it is valid nowhere."""

    def __repr__(self) -> str:
        return "<integer with too many digits>"


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise _JsonProblemError(f"duplicate key {show(key)}")
        out[key] = value
    return out


def _constant(name: str) -> None:
    raise _JsonProblemError("NaN or Infinity")


def _integer(text: str) -> int | _HugeInt:
    return _HugeInt() if len(text) > _LONGEST_INT else int(text)


def _too_deep(document: object) -> bool:
    """Whether a parsed document has more than `MAX_JSON_DEPTH` nested arrays and objects."""
    containers = [document] if isinstance(document, dict | list) else []
    for _ in range(MAX_JSON_DEPTH):
        containers = [
            child
            for container in containers
            for child in (container.values() if isinstance(container, dict) else container)
            if isinstance(child, dict | list)
        ]
        if not containers:
            return False
    return True


def _parse(data: bytes) -> tuple[Any, str | None]:
    """Parse ``submission.json``; return the document or the reason of E202."""
    if data.startswith(codecs.BOM_UTF8):
        return None, "byte-order mark"
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None, "not UTF-8"
    try:
        document = json.loads(
            text, object_pairs_hook=_object, parse_constant=_constant, parse_int=_integer
        )
    except _JsonProblemError as problem:
        return None, problem.reason
    except json.JSONDecodeError as error:
        return None, f"invalid JSON at line {error.lineno} column {error.colno}"
    except RecursionError:
        return None, "nested too deeply"
    if _too_deep(document):
        return None, "nested too deeply"
    if not isinstance(document, dict):
        return None, "not an object"
    return document, None


def _strings(
    value: object, path: tuple[str | int, ...] = ()
) -> Iterator[tuple[tuple[str | int, ...], str]]:
    """Yield (key path, string) for every key and string value, in document order.

    A path is a tuple of keys and list indices, turned into text by `_path_text` only for a
    message: a text for every item would copy a long key once per item, about 0.5 GB for one
    file inside the size limit. The recursion is bounded by `MAX_JSON_DEPTH`.
    """
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            child = (*path, key)
            yield child, key
            yield from _strings(item, child)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _strings(item, (*path, index))


def _path_text(path: tuple[str | int, ...]) -> str:
    """Return a key path as text, such as ``"declarations.derived_from[0]"``."""
    text = ""
    for part in path:
        if isinstance(part, int):
            text += f"[{part}]"
        else:
            text += f".{part}" if text else part
    return text


def _letter(char: str) -> bool:
    return unicodedata.category(char).startswith("L")


def _bad_character(text: str) -> tuple[int, int] | None:
    """Return the first character not allowed by E206 and its 1-based position, or None."""
    for index, char in enumerate(text):
        if unicodedata.category(char) not in _NOT_ALLOWED:
            continue
        between_letters = 0 < index < len(text) - 1 and (
            _letter(text[index - 1]) and _letter(text[index + 1])
        )
        if char in _JOINERS and between_letters:
            continue
        return ord(char), index + 1
    if unicodedata.is_normalized("NFC", text):
        return None
    low, high = 0, len(text)  # text[:low] is NFC, text[:high] is not
    while high - low > 1:
        middle = (low + high) // 2
        if unicodedata.is_normalized("NFC", text[:middle]):
            low = middle
        else:
            high = middle
    return ord(text[high - 1]), high


def _text(value: object, low: int, high: int) -> bool:
    return isinstance(value, str) and low <= len(value) <= high


def _url(value: object) -> bool:
    return value is None or (
        isinstance(value, str) and len(value) <= 200 and _URL.fullmatch(value) is not None
    )


def _submission_id(value: object) -> bool:
    return isinstance(value, str) and SUBMISSION_ID.fullmatch(value) is not None


def _derived_from(value: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) <= 20
        and all(_submission_id(item) for item in value)
        and len(set(value)) == len(value)
    )


_RULES: Final[dict[str, Callable[[object], bool]]] = {
    "schema": lambda value: type(value) is int and value == SCHEMA,
    "submission_id": _submission_id,
    "method": lambda value: _text(value, 3, 80),
    "authors": lambda value: (
        isinstance(value, list) and 1 <= len(value) <= 20 and all(_text(v, 1, 80) for v in value)
    ),
    "team": lambda value: value is None or _text(value, 0, 80),
    "description": lambda value: _text(value, 0, 1000),
    "code_url": _url,
    "paper_url": _url,
    "packed_with": lambda value: isinstance(value, str) and _VERSION.fullmatch(value) is not None,
}
"""The type and range rule of each plain key (E205)."""


# --- the reader ------------------------------------------------------------------------


class _Reader:
    """Apply the checks E101-E309 to one submission, in check order."""

    def __init__(
        self,
        layout: SuiteLayout,
        entries: list[_Entry],
        directory: str | None,
        allow_reference: bool,
    ) -> None:
        self.layout = layout
        self.entries = sorted(entries, key=lambda entry: entry.name)
        self.by_name = {entry.name: entry for entry in self.entries}
        self.directory = directory
        self.allow_reference = allow_reference
        self.problems: list[Problem] = []
        self.document: dict[str, Any] | None = None
        self.valid: set[str] = set()  # keys of the document that passed their rules
        self.directory_ok = False
        self.data: dict[str, bytes] = {}  # prediction files that passed E302
        self.sha256: dict[str, str] = {}

    def add(self, code: str, message: str) -> None:
        """Record a problem; the last one that is reported ends the checks.

        Problems are added in check order, so nothing found later could be reported.
        """
        self.problems.append(Problem(code, message))
        if len(self.problems) == MAX_PROBLEMS:
            raise SubmissionError(self.problems)

    # E1xx
    def directory_rules(self) -> None:
        layout = self.layout
        if SUBMISSION_JSON not in self.by_name:
            self.add("E101", "submission.json is missing")
        for entry in self.entries:
            if entry.name != SUBMISSION_JSON and entry.name not in layout.names:
                self.add(
                    "E102",
                    f"unexpected file {show(entry.name)}: a submission holds submission.json "
                    f"and <task>.<target>.npy files of suite {layout.suite}",
                )
        if len(self.entries) > layout.max_files:
            self.add("E103", f"{len(self.entries)} files, at most {layout.max_files} are allowed")
        for entry in self.entries:
            if entry.mode is not None:
                self.add("E104", f"{show(entry.name)}: not a regular file (git mode {entry.mode})")
        if self.directory is not None:
            self.directory_ok = SUBMISSION_ID.fullmatch(self.directory) is not None
            if not self.directory_ok:
                self.add(
                    "E105",
                    f"directory name {show(self.directory)} is not a valid submission id "
                    f"({_ID_RULE})",
                )

    # E2xx
    def json_rules(self) -> None:
        entry = self.by_name.get(SUBMISSION_JSON)
        if entry is None or entry.mode is not None:
            return
        data = entry.read(MAX_JSON_BYTES + 1) if entry.size <= MAX_JSON_BYTES else b""
        if entry.size > MAX_JSON_BYTES or len(data) > MAX_JSON_BYTES:
            size = max(entry.size, len(data))
            self.add("E201", f"submission.json: {size} bytes, at most {MAX_JSON_BYTES} are allowed")
            return
        document, reason = _parse(data)
        if reason is not None:
            self.add("E202", f"submission.json: not a UTF-8 JSON object ({reason})")
            return
        self.document = document
        self.unknown_and_missing(document)
        self.types(document)
        for path, text in _strings(document):
            bad = _bad_character(text)
            if bad is not None:
                self.add(
                    "E206",
                    f"submission.json: {show(_path_text(path))} contains a character that is "
                    f"not allowed (U+{bad[0]:04X} at position {bad[1]})",
                )
        self.values(document)

    def file_entries(self, document: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
        files = document.get("files")
        if isinstance(files, dict):
            for name in sorted(files):
                if isinstance(files[name], dict):
                    yield name, files[name]

    def unknown_and_missing(self, document: dict[str, Any]) -> None:
        declarations = document.get("declarations")
        nested: list[tuple[str, dict[str, Any], tuple[str, ...]]] = []
        if isinstance(declarations, dict):
            nested.append(("declarations", declarations, DECLARATIONS))
        nested.extend(
            (f"files.{name}", entry, _FILE_KEYS) for name, entry in self.file_entries(document)
        )
        for key in document:
            if key not in KEYS:
                self.add("E203", f"submission.json: unknown key {show(key)}")
        for prefix, mapping, allowed in nested:
            for key in mapping:
                if key not in allowed:
                    self.add("E203", f"submission.json: unknown key {show(f'{prefix}.{key}')}")
        for key in KEYS:
            if key not in document:
                self.add("E204", f"submission.json: missing key {show(key)}")
        for prefix, mapping, allowed in nested:
            for key in allowed:
                if key not in mapping:
                    self.add("E204", f"submission.json: missing key {show(f'{prefix}.{key}')}")

    def wrong(self, key: str, phrase: str) -> None:
        self.add("E205", f"submission.json: {show(key)} must be {_PHRASES[phrase]}")

    def types(self, document: dict[str, Any]) -> None:
        for key in KEYS:
            if key not in document:
                continue
            value = document[key]
            if key in _RULES:
                if _RULES[key](value):
                    self.valid.add(key)
                else:
                    self.wrong(key, key)
            elif key == "track":
                tracks = (*_TRACKS, _REFERENCE) if self.allow_reference else _TRACKS
                if isinstance(value, str) and value in tracks:
                    self.valid.add(key)
                elif self.allow_reference:
                    self.add(
                        "E205",
                        f'submission.json: {show(key)} must be "blind", "open" or "reference"',
                    )
                else:
                    self.wrong(key, "track")
            elif key == "declarations":
                self.declaration_types(value)
            elif key == "files":
                self.file_types(value)

    def declaration_types(self, value: object) -> None:
        if not isinstance(value, dict):
            self.wrong("declarations", "object")
            return
        for name in DECLARATIONS:
            if name not in value:
                continue
            path = f"declarations.{name}"
            ok = _derived_from(value[name]) if name == "derived_from" else type(value[name]) is bool
            if ok:
                self.valid.add(path)
            else:
                self.wrong(path, "derived_from" if name == "derived_from" else "bool")

    def file_types(self, value: object) -> None:
        if not isinstance(value, dict):
            self.wrong("files", "object")
            return
        self.valid.add("files")
        for name in sorted(value):
            entry = value[name]
            path = f"files.{name}"
            if not isinstance(entry, dict):
                self.wrong(path, "object")
                continue
            if "sha256" in entry:
                sha = entry["sha256"]
                if isinstance(sha, str) and _SHA256.fullmatch(sha) is not None:
                    self.valid.add(f"{path}.sha256")
                else:
                    self.wrong(f"{path}.sha256", "sha256")
            if "n" in entry and name in self.layout.names:
                label = self.layout.names[name][0]
                n = entry["n"]
                if not (type(n) is int and n == self.layout.n_test[label]):
                    self.wrong(f"{path}.n", "n")

    def values(self, document: dict[str, Any]) -> None:
        suite = self.layout.suite
        if "suite" in document and document["suite"] != suite:
            self.add(
                "E207",
                f"submission.json: suite is {show(document['suite'])}, this leaderboard scores "
                f"{suite}",
            )
        identifier = document.get("submission_id")
        if self.directory_ok and "submission_id" in self.valid and identifier != self.directory:
            self.add(
                "E208",
                f"submission.json: submission_id {show(identifier)} differs from the "
                f"directory name {show(self.directory)}",
            )
        declarations = document.get("declarations")
        if (
            "track" in self.valid
            and document["track"] == "blind"
            and isinstance(declarations, dict)
            and any(
                f"declarations.{name}" in self.valid and declarations[name] is True
                for name in _BLIND
            )
        ):
            self.add(
                "E209",
                'submission.json: track "blind" requires uses_generator_code, '
                "uses_other_worlds and uses_open_truth to be false",
            )
        if "licence" in document and document["licence"] != LICENCE:
            self.add("E210", f'submission.json: licence must be "{LICENCE}" (see the rules)')
        files = document.get("files")
        if isinstance(files, dict):
            present = {entry.name for entry in self.entries if entry.name.endswith(".npy")}
            for name in sorted(set(files) ^ present):
                self.add(
                    "E211", f"submission.json: files does not match the directory ({show(name)})"
                )

    # E3xx
    def file_rules(self) -> None:
        found: list[Problem] = []
        files = self.document.get("files") if self.document is not None else None
        for entry in self.entries:
            if entry.name not in self.layout.names or entry.mode is not None:
                continue
            label, target = self.layout.names[entry.name]
            n = self.layout.n_test[label]
            expected = HEADER_BYTES + 4 * n
            data = entry.read(expected + 1) if entry.size == expected else b""
            if len(data) != expected:  # the size first: a file of another size is never read
                size = entry.size if entry.size != expected else len(data)
                found.append(_size_problem(entry.name, size, n))
                continue
            self.data[entry.name] = data
            sha = hashlib.sha256(data).hexdigest()
            self.sha256[entry.name] = sha
            found.extend(prediction_problems(entry.name, data, n, target))
            if (
                isinstance(files, dict)
                and f"files.{entry.name}.sha256" in self.valid
                and files[entry.name]["sha256"] != sha
            ):
                found.append(
                    Problem("E304", f"{show(entry.name)}: SHA-256 differs from submission.json")
                )
        # In check order, and within one check in file-name order (the sort is stable).
        for problem in sorted(found, key=lambda problem: problem.code):
            self.add(*problem)

    def completeness(self) -> dict[str, dict[str, frozenset[str]]]:
        present = {entry.name for entry in self.entries if entry.name in self.layout.names}
        complete_hidden: set[tuple[str, str]] = set()
        open_present: list[tuple[str, str]] = []
        cells: dict[str, dict[str, frozenset[str]]] = {}
        for target in TARGETS:
            for cell, parts in self.layout.cells.items():
                entered = []
                for part in PARTS:
                    labels = parts[part]
                    names = [f"{label}.{target}.npy" for label in labels]
                    have = [name for name in names if name in present]
                    if not have:
                        continue
                    entered.append(part)
                    if len(have) < len(names):
                        missing = ", ".join(name for name in names if name not in present)
                        self.add(
                            "E307",
                            f"cell {cell}, {target}, {part} tasks: {len(have)} of {len(names)} "
                            f"are present; a cell needs all of them (missing: {show(missing)})",
                        )
                    elif part == "hidden":
                        complete_hidden.add((cell, target))
                    if part == "open":
                        open_present.append((cell, target))
                if entered:
                    cells.setdefault(target, {})[cell] = frozenset(entered)
        if not complete_hidden:
            self.add(
                "E308",
                "no complete hidden cell: predict every hidden task of at least one cell for at "
                "least one target",
            )
        for cell, target in open_present:
            if (cell, target) not in complete_hidden:
                self.add(
                    "E309", f"cell {cell}, {target}: open-task predictions without the hidden cell"
                )
        return cells

    def run(self) -> Submission:
        self.directory_rules()
        self.json_rules()
        self.file_rules()
        cells = self.completeness()
        if self.problems:
            raise SubmissionError(self.problems)
        document = self.document
        if document is None:  # unreachable: E101, E104, E201 or E202 was reported
            raise RuntimeError("submission.json was not read")
        arrays: dict[str, NDArray[np.float32]] = {}
        for name in sorted(self.data):
            array = np.frombuffer(self.data[name], dtype="<f4", offset=HEADER_BYTES)
            array.setflags(write=False)
            arrays[name] = array
        lines = "".join(f"{name} {self.sha256[name]}\n" for name in sorted(self.sha256))
        metadata = {
            key: copy.deepcopy(document[key]) for key in KEYS if key not in ("schema", "files")
        }
        return Submission(
            suite=str(document["suite"]),
            submission_id=str(document["submission_id"]),
            metadata=MappingProxyType(metadata),
            files=MappingProxyType(arrays),
            files_sha256=hashlib.sha256(lines.encode("ascii")).hexdigest(),
            cells=MappingProxyType(
                {target: MappingProxyType(entered) for target, entered in cells.items()}
            ),
        )


def _size_problem(name: str, size: int, n: int) -> Problem:
    return Problem(
        "E302",
        f"{show(name)}: {size} bytes, expected {HEADER_BYTES + 4 * n} (128-byte header and 4 "
        f"bytes for each of {n} test policies)",
    )


def prediction_problems(name: str, data: bytes, n_test: int, target: str) -> tuple[Problem, ...]:
    """Check the bytes of one prediction file (E302, E303, E305, E306; spec §14.7.1).

    The size first, then the 128 header bytes against `npy_header`, then the
    float32 values: finite, then inside the float32 image of the range of the
    target. The first failing check ends the checks of the file.

    Parameters
    ----------
    name : str
        The file name, for the messages.
    data : bytes
        The content of the file.
    n_test : int
        The number of test policies of its task.
    target : str
        The target of the file.

    Returns
    -------
    tuple of Problem
        No problem, or the problem of the first failing check.
    """
    if len(data) != HEADER_BYTES + 4 * n_test:
        return (_size_problem(name, len(data), n_test),)
    if data[:HEADER_BYTES] != npy_header(n_test):
        return (
            Problem(
                "E303",
                f"{show(name)}: the header is not that of a little-endian float32 vector of "
                f"length {n_test}; write the file with insbench suite pack or write_predictions",
            ),
        )
    values = np.frombuffer(data, dtype="<f4", offset=HEADER_BYTES)
    bad = ~np.isfinite(values)
    if bad.any():
        return (
            Problem(
                "E305",
                f"{show(name)}: {int(bad.sum())} of {n_test} values are NaN or infinite (first "
                f"at row {int(np.argmax(bad))})",
            ),
        )
    low, high = _RANGES_32[target]
    outside = (values < low) | (values > high)
    if outside.any():
        first = int(np.argmax(outside))
        low_text, high_text = _RANGE_TEXT[target]
        return (
            Problem(
                "E306",
                f"{show(name)}: {int(outside.sum())} of {n_test} values are outside "
                f"[{low_text}, {high_text}] (first at row {first}: {float(values[first])!r})",
            ),
        )
    return ()


def read_submission(
    source: str | os.PathLike[str] | Mapping[str, bytes],
    manifest: "Manifest",
    *,
    allow_reference: bool = False,
    directory_name: str | None = None,
) -> Submission:
    """Read and validate a submission (spec §14.7.5).

    Provisional (spec §14).

    Applies every rule of spec §14.7.1-§14.7.4 numbered E101 to E309, using
    the manifest only: the directory (E1xx), ``submission.json`` (E2xx), the
    prediction files and the completeness of cells (E3xx). Problems are
    collected in check order and the checks end at the `MAX_PROBLEMS`-th; a
    check that needs the result of an earlier failed one is skipped. Prediction arrays are made by
    ``numpy.frombuffer`` after the size and header checks; no file is parsed
    by ``numpy.load``, ``pickle``, ``zipfile`` or ``eval``.

    Parameters
    ----------
    source : str, os.PathLike or Mapping[str, bytes]
        A submission directory, or a mapping file name -> bytes (what the bot
        holds; names are compared as exact strings).
    manifest : Manifest
        The manifest of the suite of the leaderboard.
    allow_reference : bool, default False
        Admit ``track`` ``"reference"`` (the bot's mode ``reference``).
    directory_name : str, optional
        For a mapping: the name of the submission directory, checked by E105
        and E208. Without it those two checks are skipped. Not allowed with a
        directory source, whose own name is used.

    Returns
    -------
    Submission
        The valid submission.

    Raises
    ------
    SubmissionError
        If any rule is broken; the only exception for any byte content.
    FileNotFoundError, NotADirectoryError, OSError
        If a directory source cannot be read.
    TypeError
        If `source` is neither a path nor a mapping of strings to bytes, or
        `directory_name` is given with a directory source.
    """
    layout = suite_layout(manifest)
    if isinstance(source, Mapping):
        entries = _mapping_entries(source)
        directory = directory_name
    else:
        if directory_name is not None:
            raise TypeError("directory_name is only for a mapping source")
        path = os.fspath(source)
        if not isinstance(path, str):
            raise TypeError("a submission directory must be a str path")
        entries = _directory_entries(path)
        directory = os.path.basename(os.path.abspath(path))
    return _Reader(layout, entries, directory, allow_reference).run()


# --- writing ---------------------------------------------------------------------------


def _manifest_for(suite: str, suite_dir: str | os.PathLike[str] | None) -> "Manifest":
    """Return the manifest of `suite`: from `suite_dir` if it holds one, else package data."""
    from insbench.suite._manifest import read_manifest

    return read_manifest(suite, root=suite_dir)


def _write_atomically(path: pathlib.Path, data: bytes) -> None:
    """Write `data` to a temporary file next to `path` and rename it."""
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)
        raise


def write_predictions(
    directory: str | os.PathLike[str],
    task: "str | TaskSpec",
    target: str,
    *,
    policy_id: npt.ArrayLike,
    prediction: npt.ArrayLike,
    suite: str = "suite-2027.1",
    suite_dir: str | os.PathLike[str] | None = None,
) -> pathlib.Path:
    """Write the prediction file of one task and target (spec §14.7.5).

    Provisional (spec §14).

    The predictions are aligned by ``policy_id`` here, on the participant's
    machine: the ids must be exactly the test policies of the task (checked
    against the column digest of the manifest, so no suite file is needed),
    the predictions are reordered by ascending id, cast to little-endian
    float32 and written atomically as ``<directory>/<task>.<target>.npy``.

    Parameters
    ----------
    directory : str or os.PathLike
        The submission directory; created if missing.
    task : str or TaskSpec
        A task label of the suite, such as ``"L2-H07"``, or a `TaskSpec`
        (then `suite` is its suite).
    target : str
        ``"frequency"``, ``"severity"`` or ``"pure_premium"``.
    policy_id : array_like
        The ``policy_id`` of every test policy of the task, in the order of
        `prediction`.
    prediction : array_like
        One prediction per policy: frequency in ``[1e-9, 1e3]`` claims per
        year, severity and pure premium in ``[1e-6, 1e12]``.
    suite : str, default "suite-2027.1"
        The suite.
    suite_dir : str or os.PathLike, optional
        A fetched suite directory whose ``manifest.json`` is used; else the
        manifest of the package data.

    Returns
    -------
    pathlib.Path
        The path of the file written.

    Raises
    ------
    ValueError
        If the target is unknown, the task is not in the manifest, the ids
        are not exactly the test policies of the task, or the predictions are
        not finite, of the wrong length or outside the range of the target.
        The message names the task, the target and the rule.
    """
    if isinstance(task, str):
        label = task
    else:
        label, suite = task.task, task.suite
    if target not in TARGETS:
        raise ValueError(
            f"target must be one of frequency, severity, pure_premium, got {show(target)}"
        )
    manifest = _manifest_for(suite, suite_dir)
    layout = suite_layout(manifest)
    if label not in layout.tasks:
        if manifest.status == "open-only":
            raise ValueError(
                f"task {label} is not in the manifest of {suite} (status open-only); pass "
                "suite_dir= of the fetched suite or install a release that contains the "
                "complete manifest"
            )
        raise ValueError(f"unknown task {show(label)} in {suite}")
    what = f"{label}.{target}"
    n = layout.n_test[label]

    ids = np.asarray(policy_id)
    if ids.ndim != 1 or ids.dtype.kind not in "iu":
        raise ValueError(f"{what}: policy_id must be a one-dimensional integer array")
    if ids.shape[0] != n:
        raise ValueError(
            f"{what}: policy_id has {ids.shape[0]} values, the test part of {label} has {n}"
        )
    order = np.argsort(ids, kind="stable")
    ordered = ids[order]
    if ordered.size > 1 and not np.all(ordered[1:] != ordered[:-1]):
        raise ValueError(f"{what}: policy_id holds repeated values")
    recorded = manifest.column(f"{label}/test_policies.csv.gz", "policy_id")
    if _digest.compare_column_digest(recorded, _digest.exact_digest(ordered.astype(np.int64))):
        raise ValueError(
            f"{what}: policy_id is not the set of test policies of {label} (its digest differs "
            "from the one in the manifest)"
        )

    array = np.asarray(prediction)
    if array.ndim != 1 or array.dtype.kind not in "fiu":
        raise ValueError(f"{what}: prediction must be a one-dimensional array of real numbers")
    if array.shape[0] != n:
        raise ValueError(f"{what}: prediction has {array.shape[0]} values, policy_id has {n}")
    values = np.asarray(array, dtype=np.float64)
    bad = ~np.isfinite(values)
    if bad.any():
        raise ValueError(
            f"{what}: {int(bad.sum())} of {n} predictions are NaN or infinite (first at index "
            f"{int(np.argmax(bad))})"
        )
    # A float32 input is compared with the float32 images: float32(1e-9) lies below 1e-9.
    low, high = (_RANGES_32 if array.dtype == np.float32 else _RANGES)[target]
    low_text, high_text = _RANGE_TEXT[target]
    outside = (values < float(low)) | (values > float(high))
    if outside.any():
        first = int(np.argmax(outside))
        raise ValueError(
            f"{what}: {int(outside.sum())} of {n} predictions are outside [{low_text}, "
            f"{high_text}] (first at index {first}: {float(values[first])!r})"
        )
    stored = np.ascontiguousarray(values[order], dtype="<f4")
    low32, high32 = _RANGES_32[target]
    if np.any(stored < low32) or np.any(stored > high32):  # rounding is monotone: never
        raise ValueError(f"{what}: a prediction left the float32 range of the target")

    folder = pathlib.Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{label}.{target}.npy"
    _write_atomically(path, npy_header(n) + stored.tobytes())
    return path


def finalize_submission(
    directory: str | os.PathLike[str],
    *,
    suite: str,
    submission_id: str,
    method: str,
    authors: Sequence[str],
    track: str,
    declarations: Mapping[str, bool | Sequence[str]],
    licence: str,
    description: str = "",
    team: str | None = None,
    code_url: str | None = None,
    paper_url: str | None = None,
    suite_dir: str | os.PathLike[str] | None = None,
) -> pathlib.Path:
    """Write ``submission.json`` of a submission directory and validate it (spec §14.7.5).

    Provisional (spec §14).

    The keys are written in the order of spec §14.7.2 with ``schema`` 1,
    ``packed_with`` the running insbench version and ``files`` computed from
    the ``.npy`` files present (SHA-256 of the bytes, ``n`` from the size),
    indented by two spaces, UTF-8, with a final newline, atomically. Then the
    directory is read with `read_submission`.

    Parameters
    ----------
    directory : str or os.PathLike
        The submission directory; its name must be `submission_id`.
    suite : str
        The suite.
    submission_id : str
        The submission id.
    method : str
        The method, 3 to 80 characters.
    authors : sequence of str
        1 to 20 names.
    track : str
        ``"blind"`` or ``"open"``.
    declarations : Mapping
        Exactly the six declarations of spec §14.7.2: five booleans and
        ``derived_from``, a sequence of submission ids.
    licence : str
        Must be ``"CC0-1.0"``: by opening the pull request the submitter
        releases the files under it. There is no default.
    description : str, default ""
        Plain text, at most 1000 characters.
    team : str, optional
        The team.
    code_url, paper_url : str, optional
        ``https`` URLs.
    suite_dir : str or os.PathLike, optional
        A fetched suite directory whose ``manifest.json`` is used.

    Returns
    -------
    pathlib.Path
        The path of ``submission.json``.

    Raises
    ------
    ValueError
        If `declarations` does not hold exactly the six keys, or `authors`
        or ``derived_from`` is a single string.
    SubmissionError
        If the directory is not a valid submission after writing.
    NotADirectoryError
        If `directory` is not a directory.
    """
    folder = pathlib.Path(directory)
    if not folder.is_dir():
        raise NotADirectoryError(f"not a directory: {show(str(folder))}")
    missing = [key for key in DECLARATIONS if key not in declarations]
    unknown = sorted(str(key) for key in declarations if key not in DECLARATIONS)
    if missing or unknown:
        parts = []
        if missing:
            parts.append(f"missing {', '.join(missing)}")
        if unknown:
            parts.append(f"unknown {', '.join(show(key) for key in unknown)}")
        raise ValueError(f"declarations must hold exactly the six keys: {'; '.join(parts)}")
    if isinstance(authors, str):
        raise ValueError("authors must be a sequence of names, not one string")
    derived = declarations["derived_from"]
    if isinstance(derived, str):
        raise ValueError("declarations['derived_from'] must be a sequence of ids, not one string")
    manifest = _manifest_for(suite, suite_dir)

    files: dict[str, dict[str, Any]] = {}
    for entry in sorted(os.scandir(folder), key=lambda item: item.name):
        if entry.name.endswith(".npy") and entry.is_file(follow_symlinks=False):
            digest = hashlib.sha256()
            size = 0
            with open(entry.path, "rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(block)
                    size += len(block)
            files[entry.name] = {"sha256": digest.hexdigest(), "n": (size - HEADER_BYTES) // 4}

    def plain(value: object) -> object:
        return bool(value) if isinstance(value, np.bool_) else value

    document = {
        "schema": SCHEMA,
        "suite": suite,
        "submission_id": submission_id,
        "method": method,
        "authors": list(authors),
        "team": team,
        "description": description,
        "code_url": code_url,
        "paper_url": paper_url,
        "track": track,
        "declarations": {
            key: plain(declarations[key]) for key in DECLARATIONS if key != "derived_from"
        }
        | {"derived_from": list(derived) if isinstance(derived, Sequence) else derived},
        "licence": licence,
        "packed_with": __version__,
        "files": files,
    }
    text = json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path = folder / SUBMISSION_JSON
    _write_atomically(path, text.encode("utf-8"))
    read_submission(folder, manifest)
    return path
