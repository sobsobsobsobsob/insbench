"""Submission files: format, every message E101-E309, writing and reading (spec §14.7).

Package SUBMIT. The suite of these tests is a small fictitious one, ``suite-test``: three
cells (``L0``, ``L4``, ``L4T``) with one open and five hidden tasks each and six test policies
per task, described by a manifest of schema ``insbench.suite.manifest/1`` written to a
temporary directory and read with `read_manifest` (no world is generated). The messages are
compared as exact texts with spec §14.7.4.
"""

import ast
import builtins
import hashlib
import io
import json
import os
import pickle
import stat
import tracemalloc
import zipfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import insbench
from insbench import _digest
from insbench.suite import _submission
from insbench.suite._definition import TaskSpec
from insbench.suite._manifest import Manifest, read_manifest
from insbench.suite._submission import (
    AMOUNT_RANGE,
    DECLARATIONS,
    FREQUENCY_RANGE,
    KEYS,
    MAX_JSON_BYTES,
    MAX_JSON_DEPTH,
    MAX_PROBLEMS,
    Problem,
    Submission,
    SubmissionError,
    finalize_submission,
    npy_header,
    prediction_problems,
    read_submission,
    show,
    suite_layout,
    write_predictions,
)

SUITE = "suite-test"
N = 6
"""Test policies per task."""
CELLS = ("L0", "L4", "L4T")
OPEN, HIDDEN = 1, 5
ENTRY = "my-entry"
"""The directory name (submission id) of the valid submission."""


def labels() -> Iterator[tuple[str, str, str]]:
    """(cell, visibility, label) in definition order: cell order, open before hidden."""
    for cell in CELLS:
        for world in range(1, OPEN + 1):
            yield cell, "open", f"{cell}-O{world:02d}"
        for world in range(1, HIDDEN + 1):
            yield cell, "hidden", f"{cell}-H{world:02d}"


def published_ids(label: str) -> np.ndarray:
    """The ascending published ids of the test part of a task (distinct per task)."""
    return np.arange(1, N + 1, dtype=np.int64) * 3 + sum(map(ord, label))


def manifest_document(status: str = "complete") -> dict[str, Any]:
    filled = status != "open-only"
    tasks = []
    for cell, visibility, label in labels():
        if not filled and visibility == "hidden":
            continue
        hidden = visibility == "hidden"
        record = {
            "path": f"{label}/test_policies.csv.gz",
            "bytes": 100 if filled else None,
            "sha256": "0" * 64 if filled else None,
            "rows": N,
            "columns": [
                {"name": "policy_id", "digest": _digest.exact_digest(published_ids(label))}
            ],
        }
        tasks.append(
            {
                "task": label,
                "cell": cell,
                "visibility": visibility,
                "world_attempt": 0 if hidden else None,
                "task_commitment": "1" * 64 if hidden else None,
                "task_key": None,
                "files": [record],
            }
        )
    return {
        "archives": [],
        "base_url": None,
        "generator": {"insbench_version": "1.0.0"} if filled else None,
        "key_commitment": None,
        "retired": None,
        "schema": "insbench.suite.manifest/1",
        "shared": [],
        "status": status,
        "suite": SUITE,
        "tasks": tasks,
    }


@pytest.fixture(scope="module")
def suite_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("suite")
    (folder / "manifest.json").write_text(json.dumps(manifest_document()), encoding="utf-8")
    return folder


@pytest.fixture(scope="module")
def open_only_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("suite-open")
    document = manifest_document("open-only")
    (folder / "manifest.json").write_text(json.dumps(document), encoding="utf-8")
    return folder


@pytest.fixture(scope="module")
def manifest(suite_dir: Path) -> Manifest:
    return read_manifest(SUITE, root=suite_dir)


# --- building submissions ---------------------------------------------------------------


def npy(values: Any, n: int = N) -> bytes:
    return npy_header(n) + np.asarray(values, dtype="<f4").tobytes()


def values_for(target: str) -> np.ndarray:
    return np.linspace(0.05, 0.3, N) if target == "frequency" else np.linspace(500.0, 4000.0, N)


def prediction_files(*cells: tuple[str, str, str]) -> dict[str, bytes]:
    """The files of whole cells, each (cell, target, part)."""
    out = {}
    for cell, target, part in cells:
        for cell_, visibility, label in labels():
            if cell_ == cell and visibility == part:
                out[f"{label}.{target}.npy"] = npy(values_for(target))
    return out


DEFAULT_FILES = (("L0", "frequency", "hidden"), ("L0", "frequency", "open"))


def document_for(predictions: Mapping[str, bytes], /, **changes: Any) -> dict[str, Any]:
    document: dict[str, Any] = {
        "schema": 1,
        "suite": SUITE,
        "submission_id": ENTRY,
        "method": "Poisson GLM",
        "authors": ["A. Author"],
        "team": None,
        "description": "",
        "code_url": None,
        "paper_url": None,
        "track": "blind",
        "declarations": {
            "uses_generator_code": False,
            "uses_other_worlds": False,
            "uses_open_truth": False,
            "uses_external_data": False,
            "per_task_manual_tuning": False,
            "derived_from": [],
        },
        "licence": "CC0-1.0",
        "packed_with": "1.0.0",
        "files": {
            name: {"sha256": hashlib.sha256(data).hexdigest(), "n": N}
            for name, data in sorted(predictions.items())
        },
    }
    document.update(changes)
    return document


def source_for(
    predictions: Mapping[str, bytes] | None = None,
    document: Mapping[str, Any] | None = None,
    raw: bytes | None = None,
    **changes: Any,
) -> dict[str, bytes]:
    files = prediction_files(*DEFAULT_FILES) if predictions is None else dict(predictions)
    if raw is None:
        document = document_for(files, **changes) if document is None else document
        raw = json.dumps(document, indent=2).encode("utf-8")
    return {"submission.json": raw, **files}


def problems(source: Any, manifest: Manifest, **kwargs: Any) -> list[tuple[str, str]]:
    if isinstance(source, Mapping):
        kwargs.setdefault("directory_name", ENTRY)
    with pytest.raises(SubmissionError) as info:
        read_submission(source, manifest, **kwargs)
    return [tuple(problem) for problem in info.value.problems]


def only(source: Any, manifest: Manifest, **kwargs: Any) -> tuple[str, str]:
    found = problems(source, manifest, **kwargs)
    assert len(found) == 1, found
    return found[0]


# --- the header -------------------------------------------------------------------------

LENGTHS = (1, 2, 9, 10, 99, 100, 2000, 40_000, 99_999, 10**6, 10**7, 10**9, 10**12, 10**15)


@pytest.mark.parametrize("n", LENGTHS)
def test_header_equals_numpy(n):
    buffer = io.BytesIO()
    descriptor = {"descr": "<f4", "fortran_order": False, "shape": (n,)}
    np.lib.format.write_array_header_1_0(buffer, descriptor)
    assert npy_header(n) == buffer.getvalue()
    assert len(npy_header(n)) == 128


@pytest.mark.parametrize("n", [1, 9, 400, 40_000])
def test_header_equals_numpy_save(n):
    buffer = io.BytesIO()
    np.save(buffer, np.ones(n, dtype="<f4"))
    data = buffer.getvalue()
    assert data[:128] == npy_header(n)
    assert len(data) == 128 + 4 * n


def test_header_bytes_of_spec():
    """The hex dump of spec §14.7.1 for 40 000 test policies."""
    expected = (
        bytes.fromhex("934e554d5059010076 00".replace(" ", ""))
        + b"{'descr': '<f4', 'fortran_order': False, 'shape': (40000,), }"
        + b" " * 56
        + b"\n"
    )
    assert npy_header(40_000) == expected
    assert expected[71:127] == b" " * 56


@pytest.mark.parametrize("n", [0, -1, 10**21, True, 2.0, "5"])
def test_header_refuses_other_lengths(n):
    with pytest.raises(ValueError, match="length of a prediction file"):
        npy_header(n)


def test_header_largest_length():
    assert len(npy_header(10**21 - 1)) == 128


def test_show():
    assert show("abc") == "'abc'"
    assert show("a\u202eb\n") == "'a\\u202eb\\n'"
    long = show("x" * 200)
    assert len(long) == 80
    assert long.endswith("...")
    assert show(5) == "5"


# --- a valid submission -----------------------------------------------------------------


def test_valid_mapping(manifest):
    files = prediction_files(*DEFAULT_FILES)
    submission = read_submission(source_for(files), manifest, directory_name=ENTRY)
    assert isinstance(submission, Submission)
    assert submission.suite == SUITE
    assert submission.submission_id == ENTRY
    assert list(submission.files) == sorted(files)
    for array in submission.files.values():
        assert array.dtype == np.dtype("<f4")
        assert array.shape == (N,)
        assert not array.flags.writeable
        np.testing.assert_array_equal(array, np.asarray(values_for("frequency"), dtype="<f4"))
    lines = "".join(f"{name} {hashlib.sha256(files[name]).hexdigest()}\n" for name in sorted(files))
    assert submission.files_sha256 == hashlib.sha256(lines.encode("ascii")).hexdigest()
    assert dict(submission.cells) == {"frequency": {"L0": frozenset({"hidden", "open"})}}
    assert list(submission.metadata) == [key for key in KEYS if key not in ("schema", "files")]
    assert submission.metadata["declarations"]["derived_from"] == []
    with pytest.raises(TypeError):
        submission.metadata["method"] = "x"


def test_valid_directory(manifest, tmp_path):
    folder = tmp_path / ENTRY
    folder.mkdir()
    for name, data in source_for().items():
        (folder / name).write_bytes(data)
    submission = read_submission(folder, manifest)
    assert submission.submission_id == ENTRY
    assert read_submission(str(folder), manifest).files_sha256 == submission.files_sha256


def test_every_cell_of_every_target(manifest):
    cells = [
        (c, t, p)
        for c in CELLS
        for t in ("frequency", "severity", "pure_premium")
        for p in ("hidden", "open")
    ]
    submission = read_submission(
        source_for(prediction_files(*cells)), manifest, directory_name=ENTRY
    )
    assert len(submission.files) == 3 * 18
    assert set(submission.cells) == {"frequency", "severity", "pure_premium"}
    for cells_of_target in submission.cells.values():
        assert list(cells_of_target) == ["L0", "L4", "L4T"]
        assert all(parts == {"hidden", "open"} for parts in cells_of_target.values())


def test_cells_are_labels_and_l4t_is_distinct(manifest):
    files = prediction_files(("L4T", "severity", "hidden"))
    submission = read_submission(source_for(files), manifest, directory_name=ENTRY)
    assert dict(submission.cells) == {"severity": {"L4T": frozenset({"hidden"})}}


def test_mapping_without_directory_name_skips_e105_and_e208(manifest):
    source = source_for(submission_id="another-id")
    assert read_submission(source, manifest).submission_id == "another-id"


def test_reference_track_needs_allow_reference(manifest):
    source = source_for(track="reference")
    assert only(source, manifest) == (
        "E205",
        'submission.json: \'track\' must be "blind" or "open"',
    )
    submission = read_submission(source, manifest, directory_name=ENTRY, allow_reference=True)
    assert submission.metadata["track"] == "reference"
    assert only(source_for(track="other"), manifest, allow_reference=True) == (
        "E205",
        'submission.json: \'track\' must be "blind", "open" or "reference"',
    )


def test_directory_name_only_for_a_mapping(manifest, tmp_path):
    with pytest.raises(TypeError, match="only for a mapping"):
        read_submission(tmp_path, manifest, directory_name=ENTRY)


def test_missing_directory_is_an_os_error(manifest, tmp_path):
    with pytest.raises(FileNotFoundError):
        read_submission(tmp_path / "nothing", manifest)


def test_mapping_of_other_types_is_a_type_error(manifest):
    with pytest.raises(TypeError):
        read_submission({"submission.json": "text"}, manifest)
    with pytest.raises(TypeError):
        read_submission({1: b""}, manifest)


# --- E1xx -------------------------------------------------------------------------------


def test_e101(manifest):
    source = source_for()
    del source["submission.json"]
    assert only(source, manifest) == ("E101", "submission.json is missing")


def test_e102(manifest):
    source = source_for() | {"notes.txt": b"x"}
    assert only(source, manifest) == (
        "E102",
        "unexpected file 'notes.txt': a submission holds submission.json and "
        "<task>.<target>.npy files of suite suite-test",
    )


def test_e102_names_are_exact_strings(manifest):
    files = prediction_files(*DEFAULT_FILES)
    for name in (
        "L0-H01.Frequency.npy",
        "l0-h01.frequency.npy",
        "L0-H01.frequency.npy ",
        "L9-H01.frequency.npy",
        "./L0-H01.frequency.npy",
        "L0-H06.frequency.npy",
    ):
        source = source_for(files) | {name: npy(values_for("frequency"))}
        codes = [code for code, _ in problems(source, manifest)]
        assert codes[0] == "E102"
        assert codes.count("E102") == 1
        assert ("E211" in codes) == name.endswith(".npy")  # files does not list it


def test_e103(manifest):
    layout = suite_layout(manifest)
    assert layout.max_files == 1 + 3 * 18
    every = [
        (c, t, p)
        for c in CELLS
        for t in ("frequency", "severity", "pure_premium")
        for p in ("hidden", "open")
    ]
    source = source_for(prediction_files(*every))
    assert len(source) == layout.max_files
    assert read_submission(source, manifest, directory_name=ENTRY)
    assert problems(source | {"junk": b""}, manifest) == [
        (
            "E102",
            "unexpected file 'junk': a submission holds submission.json and "
            "<task>.<target>.npy files of suite suite-test",
        ),
        ("E103", "56 files, at most 55 are allowed"),
    ]


@pytest.mark.skipif(os.name != "posix", reason="file modes and symbolic links")
def test_e104(manifest, tmp_path):
    folder = tmp_path / ENTRY
    folder.mkdir()
    source = source_for()
    for name, data in source.items():
        (folder / name).write_bytes(data)
    target = folder / "L0-O01.frequency.npy"
    target.chmod(target.stat().st_mode | stat.S_IXUSR)
    (folder / "sub").mkdir()
    (folder / "link").symlink_to(folder / "L0-H01.frequency.npy")
    assert problems(folder, manifest) == [
        (
            "E102",
            "unexpected file 'link': a submission holds submission.json and "
            "<task>.<target>.npy files of suite suite-test",
        ),
        (
            "E102",
            "unexpected file 'sub': a submission holds submission.json and "
            "<task>.<target>.npy files of suite suite-test",
        ),
        ("E104", "'L0-O01.frequency.npy': not a regular file (git mode 100755)"),
        ("E104", "'link': not a regular file (git mode 120000)"),
        ("E104", "'sub': not a regular file (git mode 040000)"),
    ]


@pytest.mark.skipif(os.name != "posix", reason="symbolic links")
def test_e104_submission_json_is_not_followed(manifest, tmp_path):
    folder = tmp_path / ENTRY
    folder.mkdir()
    source = source_for()
    (tmp_path / "elsewhere.json").write_bytes(source.pop("submission.json"))
    for name, data in source.items():
        (folder / name).write_bytes(data)
    (folder / "submission.json").symlink_to(tmp_path / "elsewhere.json")
    assert problems(folder, manifest) == [
        ("E104", "'submission.json': not a regular file (git mode 120000)"),
    ]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes")
def test_e104_special_files_are_never_opened(manifest, tmp_path, monkeypatch):
    """Opening a named pipe would block for ever."""
    folder = tmp_path / ENTRY
    folder.mkdir()
    for name, data in source_for().items():
        (folder / name).write_bytes(data)
    (folder / "L0-H01.frequency.npy").unlink()
    os.mkfifo(folder / "L0-H01.frequency.npy")

    def guarded(path: Any, *args: Any) -> Any:
        assert Path(path).is_file()
        return builtins.open(path, *args)

    monkeypatch.setattr(_submission, "open", guarded, raising=False)
    assert only(folder, manifest) == (
        "E104",
        "'L0-H01.frequency.npy': not a regular file (git mode 010000)",
    )


def test_e105(manifest, tmp_path):
    folder = tmp_path / "Bad_Name"
    folder.mkdir()
    for name, data in source_for(submission_id="bad-name").items():
        (folder / name).write_bytes(data)
    assert only(folder, manifest) == (
        "E105",
        "directory name 'Bad_Name' is not a valid submission id (3-40 characters: lower-case "
        "letters, digits, hyphens; first character a letter or digit)",
    )


@pytest.mark.parametrize("name", ["ab", "-abc", "a" * 41, "abc_d", "abc.d", "ABC", "abç"])
def test_e105_names(manifest, name):
    assert only(source_for(), manifest, directory_name=name)[0] == "E105"


@pytest.mark.parametrize("name", ["abc", "0ab", "a" * 40, "a-b-c", "123"])
def test_valid_ids(manifest, name):
    source = source_for(submission_id=name)
    assert read_submission(source, manifest, directory_name=name).submission_id == name


# --- E2xx -------------------------------------------------------------------------------


def test_e201(manifest):
    text = json.dumps(document_for(prediction_files(*DEFAULT_FILES))).encode()
    padded = text + b" " * (131_072 - len(text))
    assert read_submission(source_for(raw=padded), manifest, directory_name=ENTRY)
    assert only(source_for(raw=padded + b" "), manifest) == (
        "E201",
        "submission.json: 131073 bytes, at most 131072 are allowed",
    )


def test_a_complete_entry_of_the_real_suite_fits_the_size_limit():
    """360 files with the longest metadata (spec §14.7.3): the limit must not forbid it."""
    names = [
        f"{cell}-{letter}{world:02d}.{target}.npy"
        for cell in ("L0", "L1", "L2", "L3", "L4", "L4T")
        for letter, count in (("O", 8), ("H", 12))
        for world in range(1, count + 1)
        for target in ("frequency", "severity", "pure_premium")
    ]
    assert len(names) == 360
    astral = "\U0001d53d"  # four bytes in UTF-8, twelve as an ASCII escape
    document = document_for(
        dict.fromkeys(names, b""),
        submission_id="a" * 40,
        method=astral * 80,
        authors=[astral * 80] * 20,
        team=astral * 80,
        description=astral * 1000,
        code_url="https://" + "a" * 192,
        paper_url="https://" + "a" * 192,
    )
    document["files"] = {name: {"sha256": "0" * 64, "n": 40_000} for name in names}
    document["declarations"]["derived_from"] = [f"{k:040d}" for k in range(20)]
    for indent in (None, 2, 4):
        for ascii_only in (False, True):
            text = json.dumps(document, indent=indent, ensure_ascii=ascii_only).encode("utf-8")
            assert len(text) <= MAX_JSON_BYTES
    assert len(json.dumps(document, indent=2, ensure_ascii=False).encode("utf-8")) > 32_768


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (b"\xff{}", "not UTF-8"),
        (b"\xef\xbb\xbf{}", "byte-order mark"),
        (b'{\n  "schema": 1,\n  x\n}', "invalid JSON at line 3 column 3"),
        (b"", "invalid JSON at line 1 column 1"),
        (b'{"method": "a", "method": "b"}', "duplicate key 'method'"),
        (b'{"declarations": {"a": 1, "a": 2}}', "duplicate key 'a'"),
        (b'{"x": NaN}', "NaN or Infinity"),
        (b'{"x": -Infinity}', "NaN or Infinity"),
        (b"[]", "not an object"),
        (b'"text"', "not an object"),
        (b"[" * 16_000 + b"]" * 16_000, "nested too deeply"),
    ],
)
def test_e202(manifest, raw, reason):
    assert only(source_for(raw=raw), manifest) == (
        "E202",
        f"submission.json: not a UTF-8 JSON object ({reason})",
    )


@pytest.mark.parametrize("kind", ["array", "object"])
def test_e202_nesting_limit(manifest, kind):
    """The limit is a constant, not the recursion limit of the running Python."""

    def nested(levels: int) -> bytes:
        if kind == "array":
            return ('{"x": ' + "[" * (levels - 1) + "]" * (levels - 1) + "}").encode()
        return ('{"x": ' * levels + "1" + "}" * levels).encode()

    assert MAX_JSON_DEPTH == 100
    assert problems(source_for(raw=nested(100)), manifest)[0] == (
        "E203",
        "submission.json: unknown key 'x'",
    )
    for levels in (101, 500, 2000, 4000):  # 3.11 parses about 990 levels, 3.14 all of them
        assert only(source_for(raw=nested(levels)), manifest) == (
            "E202",
            "submission.json: not a UTF-8 JSON object (nested too deeply)",
        )
    brackets = json.dumps(document_for(prediction_files(*DEFAULT_FILES), description="[" * 500))
    assert read_submission(source_for(raw=brackets.encode()), manifest, directory_name=ENTRY)


def test_a_long_key_is_not_copied_for_every_item(manifest):
    """One 32 kB file must not cost hundreds of megabytes (0.5 GB with a path text per item)."""
    raw = ('{"\U0001f600' + "k" * 16_000 + '": [' + ",".join(["1"] * 8_000) + "]}").encode()
    source = source_for(raw=raw)
    tracemalloc.start()
    try:
        codes = {code for code, _ in problems(source, manifest)}
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert codes == {"E203", "E204"}
    assert peak < 10e6


def test_e203(manifest):
    files = prediction_files(*DEFAULT_FILES)
    document = document_for(files, extra=1)
    document["declarations"]["uses_magic"] = True
    document["files"]["L0-H01.frequency.npy"]["size"] = 3
    assert problems(source_for(files, document), manifest) == [
        ("E203", "submission.json: unknown key 'extra'"),
        ("E203", "submission.json: unknown key 'declarations.uses_magic'"),
        ("E203", "submission.json: unknown key 'files.L0-H01.frequency.npy.size'"),
    ]


def test_e204(manifest):
    files = prediction_files(*DEFAULT_FILES)
    document = document_for(files)
    del document["method"], document["team"]
    del document["declarations"]["uses_open_truth"]
    del document["files"]["L0-H02.frequency.npy"]["n"]
    assert problems(source_for(files, document), manifest) == [
        ("E204", "submission.json: missing key 'method'"),
        ("E204", "submission.json: missing key 'team'"),
        ("E204", "submission.json: missing key 'declarations.uses_open_truth'"),
        ("E204", "submission.json: missing key 'files.L0-H02.frequency.npy.n'"),
    ]


E205_CASES = [
    ({"schema": 2}, "schema", "an integer equal to 1"),
    ({"schema": True}, "schema", "an integer equal to 1"),
    ({"schema": 1.0}, "schema", "an integer equal to 1"),
    ({"method": "ab"}, "method", "a string of 3-80 characters"),
    ({"method": "x" * 81}, "method", "a string of 3-80 characters"),
    ({"method": None}, "method", "a string of 3-80 characters"),
    ({"authors": []}, "authors", "a list of 1-20 names of 1-80 characters"),
    ({"authors": [""]}, "authors", "a list of 1-20 names of 1-80 characters"),
    ({"authors": ["a"] * 21}, "authors", "a list of 1-20 names of 1-80 characters"),
    ({"authors": "A. Author"}, "authors", "a list of 1-20 names of 1-80 characters"),
    ({"authors": ["x" * 81]}, "authors", "a list of 1-20 names of 1-80 characters"),
    ({"team": "x" * 81}, "team", "null or a string of at most 80 characters"),
    ({"team": 5}, "team", "null or a string of at most 80 characters"),
    ({"description": "x" * 1001}, "description", "a string of at most 1000 characters"),
    ({"description": None}, "description", "a string of at most 1000 characters"),
    (
        {"code_url": "http://example.org"},
        "code_url",
        "null or an https URL of at most 200 characters",
    ),
    (
        {"code_url": "https://example.org/a b"},
        "code_url",
        "null or an https URL of at most 200 characters",
    ),
    (
        {"paper_url": "https://example.org/" + "x" * 181},
        "paper_url",
        "null or an https URL of at most 200 characters",
    ),
    (
        {"paper_url": 'https://example.org/"x'},
        "paper_url",
        "null or an https URL of at most 200 characters",
    ),
    (
        {"paper_url": "https://example.org:123456/"},
        "paper_url",
        "null or an https URL of at most 200 characters",
    ),
    ({"track": "closed"}, "track", '"blind" or "open"'),
    ({"track": None}, "track", '"blind" or "open"'),
    ({"declarations": []}, "declarations", "an object"),
    ({"packed_with": "1.0 beta"}, "packed_with", "a version string"),
    ({"packed_with": ""}, "packed_with", "a version string"),
    ({"packed_with": "x" * 41}, "packed_with", "a version string"),
    ({"files": []}, "files", "an object"),
    (
        {"submission_id": "AB"},
        "submission_id",
        "a submission id (3-40 characters: lower-case letters, digits, hyphens; first character "
        "a letter or digit)",
    ),
]


@pytest.mark.parametrize(("changes", "key", "phrase"), E205_CASES)
def test_e205(manifest, changes, key, phrase):
    assert only(source_for(**changes), manifest) == (
        "E205",
        f"submission.json: '{key}' must be {phrase}",
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"method": "abc"},
        {"method": "x" * 80},
        {"method": "\U0001f600" * 80},  # lengths are code points, not bytes or UTF-16 units
        {"authors": ["x" * 80] * 20},
        {"authors": ["x"]},
        {"team": ""},
        {"team": "x" * 80},
        {"description": "x" * 1000},
        {"code_url": "https://example.org"},
        {"code_url": "https://example.org:65535/a?b=c#d"},
        {"paper_url": "https://example.org/" + "x" * 180},
        {"packed_with": "x" * 40},
        {"packed_with": "1.0.0rc1+local-2"},
    ],
)
def test_values_at_the_limits_are_valid(manifest, changes):
    submission = read_submission(source_for(**changes), manifest, directory_name=ENTRY)
    for key, value in changes.items():
        assert submission.metadata[key] == value


def test_twenty_derived_ids_are_valid(manifest):
    files = prediction_files(*DEFAULT_FILES)
    document = document_for(files)
    document["declarations"]["derived_from"] = [f"entry-{k}" for k in range(20)]
    assert read_submission(source_for(files, document), manifest, directory_name=ENTRY)


@pytest.mark.parametrize(
    ("name", "value", "phrase"),
    [
        ("uses_generator_code", 0, "true or false"),
        ("uses_open_truth", None, "true or false"),
        ("per_task_manual_tuning", "false", "true or false"),
        ("derived_from", ["abc", "abc"], "a list of at most 20 distinct submission ids"),
        (
            "derived_from",
            [f"entry-{k}" for k in range(21)],
            "a list of at most 20 distinct submission ids",
        ),
        ("derived_from", ["Bad"], "a list of at most 20 distinct submission ids"),
        ("derived_from", "abc", "a list of at most 20 distinct submission ids"),
    ],
)
def test_e205_declarations(manifest, name, value, phrase):
    files = prediction_files(*DEFAULT_FILES)
    document = document_for(files)
    document["declarations"][name] = value
    assert only(source_for(files, document), manifest) == (
        "E205",
        f"submission.json: 'declarations.{name}' must be {phrase}",
    )


def test_e205_files(manifest):
    files = prediction_files(*DEFAULT_FILES)
    document = document_for(files)
    entries = document["files"]
    entries["L0-H01.frequency.npy"]["sha256"] = entries["L0-H01.frequency.npy"]["sha256"].upper()
    entries["L0-H02.frequency.npy"]["n"] = N + 1
    entries["L0-O01.frequency.npy"] = "x"
    assert problems(source_for(files, document), manifest) == [
        (
            "E205",
            "submission.json: 'files.L0-H01.frequency.npy.sha256' must be 64 lower-case "
            "hexadecimal digits",
        ),
        (
            "E205",
            "submission.json: 'files.L0-H02.frequency.npy.n' must be the number of test "
            "policies of the task",
        ),
        ("E205", "submission.json: 'files.L0-O01.frequency.npy' must be an object"),
    ]


def test_e205_huge_integer(manifest):
    raw = json.dumps(document_for(prediction_files(*DEFAULT_FILES))).replace(
        '"schema": 1', '"schema": 1' + "0" * 5000
    )
    assert only(source_for(raw=raw.encode()), manifest) == (
        "E205",
        "submission.json: 'schema' must be an integer equal to 1",
    )


@pytest.mark.parametrize(
    ("method", "codepoint", "position"),
    [
        ("ab\u202ecd", 0x202E, 3),
        ("abc\x00", 0x0000, 4),
        ("ab\u200dc", None, None),  # a joiner between two letters
        ("\u200dabc", 0x200D, 1),
        ("ab\u200d1", 0x200D, 3),
        ("abc\ue000", 0xE000, 4),  # private use
        ("abc\U000e0001", 0xE0001, 4),  # a tag character (Cf)
        ("abc\u0378", 0x0378, 4),  # unassigned (Cn)
        ("Cafe\u0301 model", 0x0301, 5),  # not NFC
        ("Caf\u00e9 model", None, None),
    ],
)
def test_e206(manifest, method, codepoint, position):
    source = source_for(method=method)
    if codepoint is None:
        assert read_submission(source, manifest, directory_name=ENTRY)
        return
    assert only(source, manifest) == (
        "E206",
        f"submission.json: 'method' contains a character that is not allowed "
        f"(U+{codepoint:04X} at position {position})",
    )


def test_e206_keys_list_items_and_surrogates(manifest):
    files = prediction_files(*DEFAULT_FILES)
    document = document_for(files, authors=["A. Author", "B\u2066"])
    document["declarations"]["derived\u200b"] = True
    raw = json.dumps(document).replace('"Poisson GLM"', '"Poisson\\ud800 GLM"').encode()
    assert problems(source_for(raw=raw), manifest) == [
        ("E203", "submission.json: unknown key 'declarations.derived\\u200b'"),
        (
            "E206",
            "submission.json: 'method' contains a character that is not allowed "
            "(U+D800 at position 8)",
        ),
        (
            "E206",
            "submission.json: 'authors[1]' contains a character that is not allowed "
            "(U+2066 at position 2)",
        ),
        (
            "E206",
            "submission.json: 'declarations.derived\\u200b' contains a character that is "
            "not allowed (U+200B at position 8)",
        ),
    ]


def test_e207(manifest):
    assert only(source_for(suite="suite-2027.1"), manifest) == (
        "E207",
        "submission.json: suite is 'suite-2027.1', this leaderboard scores suite-test",
    )
    assert only(source_for(suite=7), manifest)[0] == "E207"


def test_e208(manifest):
    assert only(source_for(submission_id="other-id"), manifest) == (
        "E208",
        "submission.json: submission_id 'other-id' differs from the directory name 'my-entry'",
    )


@pytest.mark.parametrize("name", ["uses_generator_code", "uses_other_worlds", "uses_open_truth"])
def test_e209(manifest, name):
    files = prediction_files(*DEFAULT_FILES)
    document = document_for(files)
    document["declarations"][name] = True
    assert only(source_for(files, document), manifest) == (
        "E209",
        'submission.json: track "blind" requires uses_generator_code, uses_other_worlds and '
        "uses_open_truth to be false",
    )
    document["track"] = "open"
    assert read_submission(source_for(files, document), manifest, directory_name=ENTRY)


def test_blind_allows_external_data_and_manual_tuning(manifest):
    files = prediction_files(*DEFAULT_FILES)
    document = document_for(files)
    document["declarations"]["uses_external_data"] = True
    document["declarations"]["per_task_manual_tuning"] = True
    document["declarations"]["derived_from"] = ["abc", "other-entry"]
    assert read_submission(source_for(files, document), manifest, directory_name=ENTRY)


@pytest.mark.parametrize("licence", ["CC-BY-4.0", "cc0-1.0", None, 0])
def test_e210(manifest, licence):
    assert only(source_for(licence=licence), manifest) == (
        "E210",
        'submission.json: licence must be "CC0-1.0" (see the rules)',
    )


def test_e211(manifest):
    files = prediction_files(*DEFAULT_FILES)
    document = document_for(files)
    del document["files"]["L0-O01.frequency.npy"]
    document["files"]["L4-H01.frequency.npy"] = {"sha256": "0" * 64, "n": N}
    assert problems(source_for(files, document), manifest) == [
        ("E211", "submission.json: files does not match the directory ('L0-O01.frequency.npy')"),
        ("E211", "submission.json: files does not match the directory ('L4-H01.frequency.npy')"),
    ]


# --- E3xx -------------------------------------------------------------------------------


def with_file(name: str, data: bytes) -> dict[str, bytes]:
    files = prediction_files(*DEFAULT_FILES)
    files[name] = data
    return source_for(files)


def test_e302(manifest):
    good = npy(values_for("frequency"))
    for data in (good[:-1], good + b"\0", b"", good[:128]):
        assert only(with_file("L0-H01.frequency.npy", data), manifest) == (
            "E302",
            f"'L0-H01.frequency.npy': {len(data)} bytes, expected 152 (128-byte header and 4 "
            f"bytes for each of {N} test policies)",
        )


@pytest.mark.parametrize(
    "header",
    [
        lambda: npy_header(N).replace(b"<f4", b">f4"),
        lambda: npy_header(N).replace(b"<f4", b"<i4"),
        lambda: npy_header(N).replace(b"False", b"True "),
        lambda: npy_header(N + 1),
        lambda: npy_header(N)[:-1] + b" ",
        lambda: b"\x93NUMPY\x02\x00" + npy_header(N)[8:],
    ],
)
def test_e303(manifest, header):
    data = header() + np.asarray(values_for("frequency"), dtype="<f4").tobytes()
    assert len(data) == 128 + 4 * N
    assert only(with_file("L0-H01.frequency.npy", data), manifest) == (
        "E303",
        "'L0-H01.frequency.npy': the header is not that of a little-endian float32 vector of "
        f"length {N}; write the file with insbench suite pack or write_predictions",
    )


def test_e304(manifest):
    files = prediction_files(*DEFAULT_FILES)
    document = document_for(files)
    files["L0-H02.frequency.npy"] = npy(values_for("frequency") * 2)
    assert only(source_for(files, document), manifest) == (
        "E304",
        "'L0-H02.frequency.npy': SHA-256 differs from submission.json",
    )


def test_e305(manifest):
    values = values_for("frequency").astype("<f4")
    values[2] = np.nan
    values[4] = -np.inf
    assert only(with_file("L0-H01.frequency.npy", npy(values)), manifest) == (
        "E305",
        f"'L0-H01.frequency.npy': 2 of {N} values are NaN or infinite (first at row 2)",
    )


@pytest.mark.parametrize(
    ("target", "value", "low", "high"),
    [
        ("frequency", 0.0, "1e-9", "1e3"),
        ("frequency", -0.0, "1e-9", "1e3"),
        ("frequency", -0.1, "1e-9", "1e3"),
        ("frequency", 1001.0, "1e-9", "1e3"),
        ("frequency", 1e-10, "1e-9", "1e3"),
        ("severity", 2e12, "1e-6", "1e12"),
        ("pure_premium", 1e-7, "1e-6", "1e12"),
        ("frequency", 1e-45, "1e-9", "1e3"),  # the smallest float32 denormal
        ("frequency", 3.4028234e38, "1e-9", "1e3"),  # the largest float32
        ("severity", -500.0, "1e-6", "1e12"),
        ("pure_premium", 1e-40, "1e-6", "1e12"),
    ],
)
def test_e306(manifest, target, value, low, high):
    values = values_for(target).astype("<f4")
    values[3] = value
    values[5] = value
    files = prediction_files(("L0", target, "hidden"))
    files[f"L0-H02.{target}.npy"] = npy(values)
    shown = repr(float(np.float32(value)))
    assert only(source_for(files), manifest) == (
        "E306",
        f"'L0-H02.{target}.npy': 2 of {N} values are outside [{low}, {high}] (first at row 3: "
        f"{shown})",
    )


@pytest.mark.parametrize(
    ("target", "low", "high"), [("frequency", *FREQUENCY_RANGE), ("severity", *AMOUNT_RANGE)]
)
def test_float32_bounds(manifest, target, low, high):
    """The reader compares the stored float32 values with the float32 images of the bounds."""
    low32, high32 = np.float32(low), np.float32(high)
    assert float(low32) < low  # the lower bound is not a float32: its image is below it
    inside = values_for(target).astype("<f4")
    inside[0], inside[1] = low32, high32
    outside_low = inside.copy()
    outside_low[0] = np.nextafter(low32, np.float32(0))
    outside_high = inside.copy()
    outside_high[1] = np.nextafter(high32, np.float32(np.inf))
    name = f"L0-H01.{target}.npy"
    assert prediction_problems(name, npy(inside), N, target) == ()
    assert prediction_problems(name, npy(outside_low), N, target)[0].code == "E306"
    assert prediction_problems(name, npy(outside_high), N, target)[0].code == "E306"


def test_e307(manifest):
    files = prediction_files(*DEFAULT_FILES)
    files["L4-H01.frequency.npy"] = npy(values_for("frequency"))
    assert only(source_for(files), manifest) == (
        "E307",
        "cell L4, frequency, hidden tasks: 1 of 5 are present; a cell needs all of them "
        "(missing: 'L4-H02.frequency.npy, L4-H03.frequency.npy, L4-H04.frequency.npy, "
        "L4-H05.fre...)",
    )


def test_e307_names_in_label_order(manifest):
    files = prediction_files(*DEFAULT_FILES)
    for name in ("L4-H04.frequency.npy", "L4-H02.frequency.npy"):
        files[name] = npy(values_for("frequency"))
    assert only(source_for(files), manifest) == (
        "E307",
        "cell L4, frequency, hidden tasks: 2 of 5 are present; a cell needs all of them "
        "(missing: 'L4-H01.frequency.npy, L4-H03.frequency.npy, L4-H05.frequency.npy')",
    )


def test_open_part_of_one_task(manifest):
    """The open part of a cell with one open task is complete with its one file."""
    files = prediction_files(("L0", "frequency", "hidden"), ("L4T", "pure_premium", "open"))
    assert only(source_for(files), manifest) == (
        "E309",
        "cell L4T, pure_premium: open-task predictions without the hidden cell",
    )


def test_e308_and_e309(manifest):
    files = prediction_files(("L0", "frequency", "open"))
    assert problems(source_for(files), manifest) == [
        (
            "E308",
            "no complete hidden cell: predict every hidden task of at least one cell for "
            "at least one target",
        ),
        ("E309", "cell L0, frequency: open-task predictions without the hidden cell"),
    ]


def test_e309_open_next_to_another_target(manifest):
    files = prediction_files(("L0", "frequency", "hidden"), ("L0", "severity", "open"))
    assert only(source_for(files), manifest) == (
        "E309",
        "cell L0, severity: open-task predictions without the hidden cell",
    )


def test_e309_incomplete_hidden_cell(manifest):
    files = prediction_files(("L0", "frequency", "hidden"), ("L4", "frequency", "open"))
    files["L4-H02.frequency.npy"] = npy(values_for("frequency"))
    assert problems(source_for(files), manifest) == [
        (
            "E307",
            "cell L4, frequency, hidden tasks: 1 of 5 are present; a cell needs all of "
            "them (missing: 'L4-H01.frequency.npy, L4-H03.frequency.npy, "
            "L4-H04.frequency.npy, L4-H05.fre...)",
        ),
        ("E309", "cell L4, frequency: open-task predictions without the hidden cell"),
    ]


# --- order, skipping and the cap ---------------------------------------------------------


def test_problems_in_check_order(manifest):
    files = prediction_files(*DEFAULT_FILES)
    document = document_for(files, method="ab", licence="x", extra=1)
    files["L0-H01.frequency.npy"] = b"short"
    files["L4-H01.frequency.npy"] = npy(values_for("frequency"))
    source = source_for(files, document) | {"README": b""}
    codes = [code for code, _ in problems(source, manifest)]
    assert codes == ["E102", "E203", "E205", "E210", "E211", "E302", "E307"]
    assert codes == sorted(codes)


def test_file_problems_are_ordered_by_code_then_name(manifest):
    """E3xx over several files: every file is checked, E304 next to a content problem too."""
    files = prediction_files(*DEFAULT_FILES)
    document = document_for(files)
    good = values_for("frequency")
    files["L0-H01.frequency.npy"] = npy(good * 0)
    files["L0-H02.frequency.npy"] = b"short"
    files["L0-H03.frequency.npy"] = npy(good * np.nan)
    files["L0-H04.frequency.npy"] = npy(good).replace(b"<f4", b">f4")
    found = problems(source_for(files, document), manifest)
    assert [(code, message[1:7]) for code, message in found] == [
        ("E302", "L0-H02"),
        ("E303", "L0-H04"),
        ("E304", "L0-H01"),
        ("E304", "L0-H03"),
        ("E304", "L0-H04"),
        ("E305", "L0-H03"),
        ("E306", "L0-H01"),
    ]


def test_the_first_twenty_problems_over_several_checks(manifest):
    changes = dict.fromkeys(("method", "authors", "team", "description", "code_url", "track"), 0)
    source = source_for(**changes) | {f"junk-{k:02d}": b"" for k in range(16)}
    source["L0-H01.frequency.npy"] = b""
    found = problems(source, manifest)
    assert [code for code, _ in found] == ["E102"] * 16 + ["E205"] * 4
    assert [message.split("'")[1] for _, message in found[16:]] == list(changes)[:4]


def test_json_problems_skip_the_json_checks(manifest):
    files = prediction_files(*DEFAULT_FILES)
    files["L0-H01.frequency.npy"] = npy(values_for("frequency") * 0)
    found = problems(source_for(files, raw=b"{"), manifest)
    assert [code for code, _ in found] == ["E202", "E306"]  # no E2xx after E202, no E304


def test_size_problem_skips_the_content_checks(manifest):
    files = prediction_files(*DEFAULT_FILES)
    document = document_for(files)
    files["L0-H01.frequency.npy"] = npy(np.full(N + 1, np.nan), n=N + 1)
    assert [code for code, _ in problems(source_for(files, document), manifest)] == ["E302"]


def test_at_most_twenty_problems(manifest):
    source = source_for() | {f"junk-{k:02d}": b"" for k in range(30)}
    found = problems(source, manifest)
    assert len(found) == MAX_PROBLEMS
    assert {code for code, _ in found} == {"E102"}
    error = SubmissionError([Problem("E101", "x")] * 25)
    assert len(error.problems) == MAX_PROBLEMS
    assert str(error) == "\n".join(["E101 x"] * MAX_PROBLEMS)


def test_submission_error():
    error = SubmissionError([Problem("E101", "submission.json is missing"), ("E308", "y")])
    assert isinstance(error, ValueError)
    assert str(error) == "E101 submission.json is missing\nE308 y"
    assert error.problems[1] == Problem("E308", "y")
    copy_ = pickle.loads(pickle.dumps(error))
    assert copy_.problems == error.problems
    assert str(copy_) == str(error)
    with pytest.raises(ValueError, match="at least one problem"):
        SubmissionError([])


def test_messages_do_not_depend_on_a_key(manifest, monkeypatch):
    """read_submission sees no key: its messages are the same under two keys."""
    bad = [
        source_for(method="ab"),
        source_for(raw=b"[1"),
        with_file("L0-H01.frequency.npy", npy(np.zeros(N))),
        source_for(prediction_files(("L0", "frequency", "open"))),
    ]
    texts = []
    for key in ("00" * 32, "ff" * 32):
        monkeypatch.setenv("INSBENCH_SUITE_KEY", key)
        texts.append([problems(source, manifest) for source in bad])
    assert texts[0] == texts[1]
    for found in texts[0]:
        for _, message in found:
            assert "00" * 8 not in message
            assert "ff" * 8 not in message


# --- hostile input ----------------------------------------------------------------------


def _refuse(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("a forbidden parser was called")


def guarded_read(source: Mapping[str, bytes], manifest: Manifest) -> None:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(np, "load", _refuse)
        patch.setattr(pickle, "load", _refuse)
        patch.setattr(pickle, "loads", _refuse)
        patch.setattr(zipfile, "ZipFile", _refuse)
        patch.setattr(ast, "literal_eval", _refuse)
        patch.setattr(builtins, "eval", _refuse)
        error = None
        try:
            read_submission(source, manifest, directory_name=ENTRY)
        except SubmissionError as raised:
            error = raised
    if error is not None:
        assert 1 <= len(error.problems) <= MAX_PROBLEMS
        for problem in error.problems:
            assert problem.message.isascii()
            assert problem.message.isprintable()


NAMES = st.sampled_from(
    [
        "submission.json",
        "L0-H01.frequency.npy",
        "L0-H02.frequency.npy",
        "L0-O01.frequency.npy",
        "L4T-H01.severity.npy",
        "../x",
        "a\u202eb.npy",
    ]
) | st.text(max_size=30)
JSON_VALUES = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=20),
    lambda children: (
        st.lists(children, max_size=4)
        | st.dictionaries(
            st.sampled_from([*KEYS, *DECLARATIONS, "sha256", "n", "x"]), children, max_size=6
        )
    ),
    max_leaves=20,
)
HYPOTHESIS = settings(max_examples=150, suppress_health_check=[HealthCheck.too_slow])


@HYPOTHESIS
@given(data=st.binary(max_size=300))
def test_arbitrary_bytes_as_submission_json(manifest, data):
    guarded_read(source_for(raw=data), manifest)


@HYPOTHESIS
@given(document=st.dictionaries(st.sampled_from([*KEYS, "x"]), JSON_VALUES, max_size=16))
def test_arbitrary_json_documents(manifest, document):
    guarded_read(source_for(document=document), manifest)


@HYPOTHESIS
@given(files=st.dictionaries(NAMES, st.binary(max_size=200), max_size=8))
def test_arbitrary_mappings(manifest, files):
    guarded_read(files, manifest)


@HYPOTHESIS
@given(
    position=st.integers(0, 128 + 4 * N - 1),
    byte=st.integers(0, 255),
    name=st.sampled_from(["L0-H01.frequency.npy", "L0-O01.frequency.npy", "submission.json"]),
)
def test_one_changed_byte(manifest, position, byte, name):
    source = source_for()
    data = bytearray(source[name])
    data[position % len(data)] = byte
    source[name] = bytes(data)
    guarded_read(source, manifest)


@HYPOTHESIS
@given(values=st.lists(st.floats(width=32), min_size=N, max_size=N))
def test_arbitrary_float32_values(manifest, values):
    files = prediction_files(*DEFAULT_FILES)
    files["L0-H01.frequency.npy"] = npy(values)
    source = source_for(files)
    array = np.asarray(values, dtype="<f4")
    low, high = np.float32(FREQUENCY_RANGE[0]), np.float32(FREQUENCY_RANGE[1])
    valid = bool(np.all(np.isfinite(array)) and np.all(array >= low) and np.all(array <= high))
    if valid:
        assert read_submission(source, manifest, directory_name=ENTRY)
    else:
        assert only(source, manifest)[0] in ("E305", "E306")


# --- write_predictions ------------------------------------------------------------------


def test_write_predictions_reorders_by_id(suite_dir, manifest, tmp_path):
    ids = published_ids("L0-H01")
    order = np.array([3, 0, 5, 1, 4, 2])
    prediction = np.linspace(0.01, 0.06, N)
    path = write_predictions(
        tmp_path / ENTRY,
        "L0-H01",
        "frequency",
        policy_id=ids[order],
        prediction=prediction,
        suite=SUITE,
        suite_dir=suite_dir,
    )
    assert path == tmp_path / ENTRY / "L0-H01.frequency.npy"
    data = path.read_bytes()
    assert data[:128] == npy_header(N)
    stored = np.frombuffer(data, dtype="<f4", offset=128)
    expected = np.empty(N)
    expected[order] = prediction
    np.testing.assert_array_equal(stored, expected.astype("<f4"))
    assert np.array_equal(np.load(path), stored)  # numpy reads it (here, in the test only)
    assert sorted(os.listdir(tmp_path / ENTRY)) == ["L0-H01.frequency.npy"]


def test_write_predictions_accepts_lists_series_and_a_task_spec(suite_dir, tmp_path):
    spec = TaskSpec(
        suite=SUITE,
        task="L4T-O01",
        cell="L4T",
        world="O01",
        visibility="open",
        level=4,
        split_kind="out_of_time",
        test_size="0.2",
        n_policies=30,
        overrides={},
        targets=("frequency", "severity", "pure_premium"),
        sample_streams="plain",
        knob_names=(),
        build=1,
        generator="1.0.0",
        dgp_seed=1,
        seed=2,
        descriptor_sha256=None,
    )
    ids = published_ids("L4T-O01")
    path = write_predictions(
        tmp_path,
        spec,
        "severity",
        policy_id=pd.Series(ids[::-1]),
        prediction=list(np.linspace(100.0, 600.0, N)),
        suite="ignored-for-a-spec",
        suite_dir=suite_dir,
    )
    stored = np.frombuffer(path.read_bytes(), dtype="<f4", offset=128)
    np.testing.assert_array_equal(stored, np.linspace(600.0, 100.0, N).astype("<f4"))


@pytest.mark.parametrize(
    ("ids", "message"),
    [
        (lambda ids: ids[:-1], "policy_id has 5 values, the test part of L0-H01 has 6"),
        (lambda ids: np.append(ids[:-1], ids[0]), "policy_id holds repeated values"),
        (lambda ids: ids + 1, "policy_id is not the set of test policies of L0-H01"),
        (lambda ids: ids.astype(float), "policy_id must be a one-dimensional integer array"),
        (lambda ids: ids.reshape(2, 3), "policy_id must be a one-dimensional integer array"),
    ],
)
def test_write_predictions_refuses_wrong_ids(suite_dir, tmp_path, ids, message):
    with pytest.raises(ValueError, match="^L0-H01.frequency: " + message):
        write_predictions(
            tmp_path,
            "L0-H01",
            "frequency",
            policy_id=ids(published_ids("L0-H01")),
            prediction=np.full(N, 0.1),
            suite=SUITE,
            suite_dir=suite_dir,
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("target", "prediction", "message"),
    [
        ("frequency", np.full(N - 1, 0.1), "prediction has 5 values, policy_id has 6"),
        ("frequency", np.full((N, 1), 0.1), "prediction must be a one-dimensional array"),
        ("frequency", ["a"] * N, "prediction must be a one-dimensional array of real numbers"),
        (
            "frequency",
            [0.1, np.nan, 0.1, 0.1, np.inf, 0.1],
            r"2 of 6 predictions are NaN or infinite \(first at index 1\)",
        ),
        (
            "frequency",
            [0.1, 0.1, 9.99e-10, 0.1, 0.1, 0.1],
            r"1 of 6 predictions are outside \[1e-9, 1e3\] \(first at index 2: 9.99e-10\)",
        ),
        (
            "severity",
            [1e12 * 1.0000001] + [1.0] * 5,
            r"1 of 6 predictions are outside \[1e-6, 1e12\]",
        ),
    ],
)
def test_write_predictions_refuses_wrong_predictions(
    suite_dir, tmp_path, target, prediction, message
):
    with pytest.raises(ValueError, match=f"^L0-H01.{target}: {message}"):
        write_predictions(
            tmp_path,
            "L0-H01",
            target,
            policy_id=published_ids("L0-H01"),
            prediction=prediction,
            suite=SUITE,
            suite_dir=suite_dir,
        )


@pytest.mark.parametrize(
    ("target", "low", "high"), [("frequency", 1e-9, 1e3), ("pure_premium", 1e-6, 1e12)]
)
def test_write_predictions_at_the_bounds(suite_dir, manifest, tmp_path, target, low, high):
    prediction = np.array([low, high, low, high, 1.0, 1.0])
    path = write_predictions(
        tmp_path,
        "L0-H01",
        target,
        policy_id=published_ids("L0-H01"),
        prediction=prediction,
        suite=SUITE,
        suite_dir=suite_dir,
    )
    assert prediction_problems(path.name, path.read_bytes(), N, target) == ()


def test_write_predictions_takes_float32_predictions_at_the_lower_bound(
    suite_dir, manifest, tmp_path
):
    """A float32 model clipped at 1e-9 holds float32(1e-9), which is below 1e-9."""
    low = np.float32(1e-9)
    assert float(low) < 1e-9
    clipped = np.full(N, low, dtype=np.float32)
    arguments = {"policy_id": published_ids("L0-H01"), "suite": SUITE, "suite_dir": suite_dir}
    path = write_predictions(tmp_path, "L0-H01", "frequency", prediction=clipped, **arguments)
    assert prediction_problems(path.name, path.read_bytes(), N, "frequency") == ()
    clipped[3] = np.nextafter(low, np.float32(0))
    with pytest.raises(ValueError, match=r"1 of 6 predictions are outside .*first at index 3"):
        write_predictions(tmp_path, "L0-H01", "frequency", prediction=clipped, **arguments)
    with pytest.raises(ValueError, match="6 of 6 predictions are outside"):  # float64: as before
        write_predictions(
            tmp_path, "L0-H01", "frequency", prediction=np.full(N, float(low)), **arguments
        )


def test_write_predictions_refuses_unknown_targets_and_tasks(suite_dir, open_only_dir, tmp_path):
    common = {"policy_id": published_ids("L0-H01"), "prediction": np.full(N, 0.1), "suite": SUITE}
    with pytest.raises(ValueError, match=r"^target must be one of"):
        write_predictions(tmp_path, "L0-H01", "claims", suite_dir=suite_dir, **common)
    with pytest.raises(ValueError, match=r"^unknown task 'L9-H01' in suite-test$"):
        write_predictions(tmp_path, "L9-H01", "frequency", suite_dir=suite_dir, **common)
    with pytest.raises(ValueError, match="open-only") as info:
        write_predictions(tmp_path, "L0-H01", "frequency", suite_dir=open_only_dir, **common)
    assert str(info.value) == (
        "task L0-H01 is not in the manifest of suite-test (status open-only); pass suite_dir= of "
        "the fetched suite or install a release that contains the complete manifest"
    )
    path = write_predictions(
        tmp_path,
        "L0-O01",
        "frequency",
        policy_id=published_ids("L0-O01"),
        prediction=np.full(N, 0.1),
        suite=SUITE,
        suite_dir=open_only_dir,
    )
    assert path.exists()


def test_write_predictions_is_atomic(suite_dir, tmp_path, monkeypatch):
    target = tmp_path / "L0-H01.frequency.npy"
    target.write_bytes(b"old")

    def broken(source: str, destination: str) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", broken)
    with pytest.raises(OSError, match="disk full"):
        write_predictions(
            tmp_path,
            "L0-H01",
            "frequency",
            policy_id=published_ids("L0-H01"),
            prediction=np.full(N, 0.1),
            suite=SUITE,
            suite_dir=suite_dir,
        )
    assert sorted(path.name for path in tmp_path.iterdir()) == ["L0-H01.frequency.npy"]
    assert target.read_bytes() == b"old"


def test_write_predictions_reads_the_manifest_of_suite_dir(suite_dir, monkeypatch, tmp_path):
    calls = []
    real = _submission._manifest_for

    def spy(suite: str, folder: Any) -> Manifest:
        calls.append((suite, folder))
        return real(suite, folder)

    monkeypatch.setattr(_submission, "_manifest_for", spy)
    write_predictions(
        tmp_path,
        "L0-H01",
        "frequency",
        policy_id=published_ids("L0-H01"),
        prediction=np.full(N, 0.1),
        suite=SUITE,
        suite_dir=suite_dir,
    )
    assert calls == [(SUITE, suite_dir)]


# --- finalize_submission and the round trip ---------------------------------------------

DECLARED = {
    "uses_generator_code": False,
    "uses_other_worlds": False,
    "uses_open_truth": False,
    "uses_external_data": False,
    "per_task_manual_tuning": False,
    "derived_from": ("abc",),
}


def write_cell(folder: Path, suite_dir: Path, cell: str, target: str, part: str) -> None:
    for cell_, visibility, label in labels():
        if cell_ == cell and visibility == part:
            ids = published_ids(label)
            write_predictions(
                folder,
                label,
                target,
                policy_id=ids[::-1],
                prediction=values_for(target)[::-1],
                suite=SUITE,
                suite_dir=suite_dir,
            )


def test_round_trip(suite_dir, manifest, tmp_path):
    folder = tmp_path / ENTRY
    write_cell(folder, suite_dir, "L0", "frequency", "hidden")
    write_cell(folder, suite_dir, "L0", "frequency", "open")
    write_cell(folder, suite_dir, "L4T", "pure_premium", "hidden")
    path = finalize_submission(
        folder,
        suite=SUITE,
        submission_id=ENTRY,
        method="Poisson GLM",
        authors=["Ana Müller", "B. Author"],
        track="blind",
        declarations=DECLARED,
        licence="CC0-1.0",
        description="Plain text.",
        code_url="https://example.org/code",
        suite_dir=suite_dir,
    )
    assert path == folder / "submission.json"
    text = path.read_text(encoding="utf-8")
    assert text.endswith("}\n")
    assert "Ana Müller" in text
    assert '\n  "schema": 1,' in text
    document = json.loads(text)
    assert list(document) == list(KEYS)
    assert list(document["declarations"]) == list(DECLARATIONS)
    assert document["declarations"]["derived_from"] == ["abc"]
    assert document["packed_with"] == insbench.__version__
    assert sorted(document["files"]) == sorted(p.name for p in folder.glob("*.npy"))
    for name, entry in document["files"].items():
        assert entry == {"sha256": hashlib.sha256((folder / name).read_bytes()).hexdigest(), "n": N}
    submission = read_submission(folder, manifest)
    assert dict(submission.cells) == {
        "frequency": {"L0": frozenset({"hidden", "open"})},
        "pure_premium": {"L4T": frozenset({"hidden"})},
    }
    for name, array in submission.files.items():
        target = name.split(".")[1]
        np.testing.assert_array_equal(array, values_for(target).astype("<f4"))
    assert submission.metadata["authors"] == ["Ana Müller", "B. Author"]
    assert submission.metadata["code_url"] == "https://example.org/code"


def test_finalize_refuses_wrong_declarations(suite_dir, tmp_path):
    folder = tmp_path / ENTRY
    write_cell(folder, suite_dir, "L0", "frequency", "hidden")
    common = {
        "suite": SUITE,
        "submission_id": ENTRY,
        "method": "GLM",
        "authors": ["A"],
        "track": "open",
        "licence": "CC0-1.0",
        "suite_dir": suite_dir,
    }
    declarations = {key: value for key, value in DECLARED.items() if key != "uses_open_truth"}
    with pytest.raises(
        ValueError,
        match=r"^declarations must hold exactly the six keys: "
        r"missing uses_open_truth; unknown 'magic'$",
    ):
        finalize_submission(folder, declarations=declarations | {"magic": True}, **common)
    with pytest.raises(ValueError, match="authors must be a sequence of names"):
        finalize_submission(folder, declarations=DECLARED, **(common | {"authors": "A"}))
    with pytest.raises(ValueError, match="derived_from"):
        finalize_submission(folder, declarations=DECLARED | {"derived_from": "abc"}, **common)
    assert not (folder / "submission.json").exists()


def test_finalize_raises_the_problems_of_read_submission(suite_dir, tmp_path):
    folder = tmp_path / ENTRY
    write_cell(folder, suite_dir, "L0", "frequency", "open")
    with pytest.raises(SubmissionError) as info:
        finalize_submission(
            folder,
            suite=SUITE,
            submission_id=ENTRY,
            method="GLM",
            authors=["A"],
            track="blind",
            declarations=DECLARED | {"uses_open_truth": np.True_},
            licence="CC-BY-4.0",
            suite_dir=suite_dir,
        )
    assert [problem.code for problem in info.value.problems] == ["E209", "E210", "E308", "E309"]
    assert (
        json.loads((folder / "submission.json").read_text())["declarations"]["uses_open_truth"]
        is True
    )


def test_finalize_needs_a_directory(suite_dir, tmp_path):
    with pytest.raises(NotADirectoryError):
        finalize_submission(
            tmp_path / "missing",
            suite=SUITE,
            submission_id=ENTRY,
            method="GLM",
            authors=["A"],
            track="open",
            declarations=DECLARED,
            licence="CC0-1.0",
            suite_dir=suite_dir,
        )


def test_layout(manifest):
    layout = suite_layout(manifest)
    assert list(layout.cells) == ["L0", "L4", "L4T"]
    hidden = tuple(f"L4T-H{k:02d}" for k in range(1, 6))
    assert layout.cells["L4T"] == {"open": ("L4T-O01",), "hidden": hidden}
    assert layout.tasks["L4-H02"] == ("L4", "hidden")
    assert layout.names["L4T-H02.pure_premium.npy"] == ("L4T-H02", "pure_premium")
    assert layout.n_test["L0-O01"] == N
    assert len(layout.names) == 54
