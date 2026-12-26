"""Manifests, comparisons, the truth gate and verification (spec §14.6.4, §14.6.7-8; SUITE-A).

Uses the shared build of ``suite-tiny`` of ``tests/suite/test_build.py``. The build of
``suite-practice`` against its committed manifest is marked slow (about 60 s and 1.1 GB
measured on a 10-core laptop).
"""

import copy
import dataclasses
import gzip
import hashlib
import json
import pickle
import shutil
import sys
import tracemalloc
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import insbench.suite._build as build_module
import insbench.suite._definition as definition_module
import insbench.suite._manifest as manifest_module
from insbench import WorldError
from insbench._digest import canonical_bytes, exact_digest
from insbench.suite import get_suite, verify
from insbench.suite._build import (
    BuiltTask,
    build_suite,
    build_task,
    published_frames,
    scoring_table,
    shared_payloads,
    task_payloads,
    truth_table,
)
from insbench.suite._files import EXACT_FLOATS, csv_gz_bytes, read_csv_gz, readme_text
from insbench.suite._keys import (
    PRACTICE_KEY,
    generate_key,
    task_commitment,
    task_key,
    world_seed,
)
from insbench.suite._manifest import (
    FILE_ORDER,
    MANIFEST_SCHEMA,
    RTOL,
    SHARED_FILES,
    STATUSES,
    VERSION_FIELDS,
    SuiteMismatch,
    check_against_manifest,
    check_manifest,
    check_truth_gate,
    compare_file,
    compare_task,
    csv_entry,
    manifest_text,
    read_manifest,
    run_verification,
    strip_versions,
    write_manifest,
)
from insbench.suite._manifest import (
    _table_mismatch as table_mismatch,
)
from insbench.suite._truth import TRUTH_FIELDS
from tests.golden._golden import digest as golden_digest
from tests.suite.test_build import SUITE, TinyBuild, moved, never, read_table, tiny_build

PRACTICE_SUITES = ("suite-practice", "suite-tiny")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> TinyBuild:
    return tiny_build(tmp_path_factory)


def committed(suite: str = SUITE) -> dict[str, Any]:
    """The committed manifest of a suite, as a plain (mutable) document."""
    return copy.deepcopy(dict(read_manifest(suite).document))


def entry_of(document: dict[str, Any], label: str) -> dict[str, Any]:
    return next(entry for entry in document["tasks"] if entry["task"] == label)


# --- committed manifests ------------------------------------------------------------------------


@pytest.mark.parametrize("suite", PRACTICE_SUITES)
def test_committed_manifests_of_the_practice_suites(suite: str) -> None:
    definition = get_suite(suite)
    manifest = read_manifest(suite)
    assert manifest.suite == suite
    assert manifest.status == "complete"
    assert manifest.key_commitment == definition.key_commitment
    assert manifest.tasks() == tuple(spec.task for spec in definition.tasks)
    document = manifest.document
    assert document["schema"] == MANIFEST_SCHEMA
    assert document["base_url"] is None
    assert document["retired"] is None
    assert document["generator"] is not None
    assert [record["path"] for record in document["shared"]] == [
        "postcodes-2000.csv.gz",
        "README.txt",
    ]
    assert [record["name"] for record in document["archives"]] == [
        f"{suite}-{cell}-{visibility}.zip"
        for cell in definition.cells
        for visibility in ("open", "hidden")
    ]
    for spec in definition.tasks:
        entry = manifest.task(spec.task)
        if spec.visibility == "hidden":
            assert entry["world_attempt"] == 0
            assert entry["task_commitment"] is not None
        assert entry["task_key"] is None
        assert manifest.n_test(spec.task) == round(0.2 * definition.n_policies)
    readme = readme_text(suite).encode("utf-8")
    assert (manifest.file("README.txt")["bytes"], manifest.file("README.txt")["sha256"]) == (
        len(readme),
        hashlib.sha256(readme).hexdigest(),
    )
    path = Path(__file__).resolve().parents[2] / "insbench" / "suite" / "data" / suite
    text = (path / "manifest.json").read_text(encoding="utf-8")
    assert text == manifest_text(json.loads(text))  # written as build writes it


def test_the_build_matches_the_committed_manifest(tiny: TinyBuild) -> None:
    manifest = read_manifest(SUITE)  # the package data, not the build's own manifest
    for label in manifest.tasks():
        check_against_manifest(tiny.built[label], manifest)
        entry = entry_of(tiny.document, label)
        assert entry["world_attempt"] == manifest.task(label)["world_attempt"]
        assert entry["task_commitment"] == manifest.task(label)["task_commitment"]
    for mine, theirs in zip(tiny.document["shared"], manifest.document["shared"], strict=True):
        if "columns" in theirs:
            assert compare_file(SUITE, theirs, mine) is None
    assert [
        {key: record[key] for key in ("name", "cell", "visibility", "tasks")}
        for record in tiny.document["archives"]
    ] == [
        {key: record[key] for key in ("name", "cell", "visibility", "tasks")}
        for record in manifest.document["archives"]
    ]


@pytest.mark.slow
def test_suite_practice_is_built_and_verified_against_its_committed_manifest(
    tmp_path: Path,
) -> None:
    definition = get_suite("suite-practice")
    manifest = read_manifest("suite-practice")
    checked: list[str] = []

    def check(built: BuiltTask) -> None:
        check_against_manifest(built, manifest)
        checked.append(built.spec.task)

    document = build_suite(
        definition, tmp_path, selection="all", key=PRACTICE_KEY, archives=True, on_task=check
    )
    assert document is not None
    assert checked == list(manifest.tasks())
    for label in checked:
        entry = manifest.task(label)
        assert entry_of(document, label)["world_attempt"] == entry["world_attempt"]
        assert entry_of(document, label)["task_commitment"] == entry["task_commitment"]
    assert verify(tmp_path, suite="suite-practice", mode="files") == []


# --- reading manifests -------------------------------------------------------------------------


def test_read_manifest_prefers_path_then_root_then_package_data(tmp_path: Path) -> None:
    def variant(url: str) -> dict[str, Any]:
        document = committed()
        document["base_url"] = url
        return document

    explicit, beside = tmp_path / "explicit.json", tmp_path / "root" / "manifest.json"
    beside.parent.mkdir()
    write_manifest(explicit, variant("https://example.invalid/explicit/"))
    write_manifest(beside, variant("https://example.invalid/root/"))
    archive = beside.parent / f"{SUITE}-L0-open.zip"
    archive.write_bytes(b"PK\x05\x06" + bytes(18))  # an empty ZIP archive
    url = "https://example.invalid/"
    assert read_manifest(SUITE, path=explicit, root=beside.parent).document["base_url"] == (
        f"{url}explicit/"
    )
    assert read_manifest(SUITE, root=beside.parent).document["base_url"] == f"{url}root/"
    assert read_manifest(SUITE, root=archive).document["base_url"] == f"{url}root/"
    assert read_manifest(SUITE, root=tmp_path / "none").document["base_url"] is None  # package data
    # A mistyped path is refused, although the root and the package data have a manifest.
    missing = tmp_path / "none.json"
    for root in (None, beside.parent):
        with pytest.raises(ValueError, match=r"none\.json does not exist"):
            read_manifest(SUITE, path=missing, root=root)
    with pytest.raises(ValueError, match=r"none\.json does not exist"):
        verify(beside.parent, suite=SUITE, manifest=missing)
    with pytest.raises(ValueError, match="no manifest of suite-none found"):
        read_manifest("suite-none")
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest of suite-tiny: not valid JSON"):
        read_manifest(SUITE, path=tmp_path / "broken.json")


def test_the_manifest_object(tiny: TinyBuild) -> None:
    manifest = read_manifest(SUITE)
    assert manifest.n_test("L4T-H01") == 400
    assert manifest.file("README.txt")["rows"] is None
    assert manifest.column("L0-O01/test_policies.csv.gz", "policy_id")["kind"] == "exact"
    assert manifest.column("L0-O01/test_policies.csv.gz", "exposure")["kind"] == "float"
    for call, message in (
        (lambda: manifest.task("L9-H01"), "task L9-H01 is not in the manifest"),
        (lambda: manifest.file("L0-H01/truth.csv.gz"), "file L0-H01/truth.csv.gz is not"),
        (lambda: manifest.column("L0-H01/task.json", "x"), "column x of L0-H01/task.json"),
    ):
        with pytest.raises(ValueError, match=message):
            call()
    with pytest.raises(TypeError):
        manifest.document["status"] = "retired"  # type: ignore[index]
    assert manifest.document["tasks"][0]["files"][0]["path"] == "L0-O01/task.json"


def _retire(document: dict[str, Any]) -> None:
    document["status"] = "retired"
    document["retired"] = {"date": "2027-12-31", "reason": "planned"}


def _open_only(document: dict[str, Any]) -> None:
    """Make a complete manifest one of the open half, with its bytes."""
    document["status"] = "open-only"
    for name in ("tasks", "archives"):
        document[name] = [entry for entry in document[name] if entry["visibility"] == "open"]


def _without_bytes(document: dict[str, Any]) -> None:
    """Remove the generator and every size and hash, as ``--manifest-only`` writes a manifest."""
    document["generator"] = None
    for record in [*document["shared"], *(r for e in document["tasks"] for r in e["files"])]:
        record.update(bytes=None, sha256=None)


MANIFEST_RULES: dict[str, tuple[Any, str]] = {
    "schema": (lambda d: d.update(schema="insbench.suite.manifest/2"), "the schema must be"),
    "suite": (lambda d: d.update(suite="suite-practice"), "the suite name differs"),
    "extra key": (lambda d: d.update(signature=None), "top-level keys differ"),
    "status": (lambda d: d.update(status="final"), "unknown status"),
    "commitment form": (lambda d: d.update(key_commitment="A" * 64), "key_commitment must be"),
    "commitment differs": (
        lambda d: d.update(key_commitment="0" * 64),
        "key_commitment differs from the definition",
    ),
    "task twice": (lambda d: d["tasks"].append(d["tasks"][0]), "unique label"),
    "task missing": (lambda d: d["tasks"].pop(), "lists the tasks of the definition"),
    "open with an attempt": (
        lambda d: d["tasks"][0].update(world_attempt=0),
        "an open task has no attempt",
    ),
    "attempt range": (
        lambda d: d["tasks"][1].update(world_attempt=16),
        "world_attempt must be an int in 0..15",
    ),
    "task commitment": (
        lambda d: d["tasks"][1].update(task_commitment=None),
        "task_commitment must be 64",
    ),
    "revealed key while complete": (
        lambda d: d["tasks"][1].update(task_key="0" * 64),
        "a task key is revealed in a retired manifest only",
    ),
    "file order": (
        lambda d: d["tasks"][0]["files"].reverse(),
        "files must be known files in the order",
    ),
    "bytes without sha256": (
        lambda d: d["shared"][0].update(sha256=None),
        "bytes and sha256 go together",
    ),
    "bytes without generator": (
        lambda d: d.update(generator=None),
        "bytes are filled iff generator is",
    ),
    "retired without date": (lambda d: d.update(status="retired"), "retired must be {date"),
    "retired block while complete": (
        lambda d: d.update(retired={"date": "2027-12-31", "reason": "planned"}),
        "retired must be null",
    ),
    "retired reason": (
        lambda d: (_retire(d), d["retired"].update(reason="bored")),
        "retired must be {date",
    ),
    "tasks not a list": (lambda d: d.update(tasks={}), "tasks must be a list of objects"),
    "shared not objects": (lambda d: d.update(shared=["README.txt"]), "shared must be a list"),
    "archives not a list": (lambda d: d.update(archives=None), "archives must be a list"),
    "archive keys": (lambda d: d["archives"][0].pop("tasks"), "keys of an archive entry differ"),
    "files not objects": (
        lambda d: d["tasks"][0].update(files=["L0-O01/task.json"]),
        "files must be a non-empty list of objects",
    ),
    "a file of the table is missing": (
        lambda d: d["tasks"][0]["files"].pop(),
        "the files are not those of the file table",
    ),
    "test labels of a hidden task": (
        lambda d: d["tasks"][1]["files"].append(
            {**d["tasks"][0]["files"][4], "path": "L0-H01/test_labels.csv.gz"}
        ),
        "task L0-H01: the files are not those of the file table",
    ),
    "hidden task in open-only": (lambda d: d.update(status="open-only"), "open tasks only"),
    "complete without bytes": (
        lambda d: (_without_bytes(d), d.update(archives=[])),
        "a complete manifest records the generator and every byte",
    ),
    "open task missing in open-only": (
        lambda d: (_open_only(d), d["tasks"].pop()),
        "a open-only manifest lists the tasks of the definition",
    ),
    "archives in a manifest without bytes": (
        lambda d: (
            _open_only(d),
            _without_bytes(d),
            d.update(archives=[{**d["archives"][0], "bytes": None, "sha256": None}]),
        ),
        "a manifest without bytes has no archives",
    ),
    "commitment of a retired manifest": (
        lambda d: (_retire(d), d.update(key_commitment="0" * 64)),
        "key_commitment differs from the definition",
    ),
    # names that become paths
    "shared path": (lambda d: d["shared"][1].update(path="../../evil"), "one of the known names"),
    "absolute shared path": (
        lambda d: d["shared"][1].update(path="/etc/hosts"),
        "one of the known names",
    ),
    "shared twice": (lambda d: d["shared"].append(d["shared"][0]), "one of the known names"),
    "shared missing": (lambda d: d.update(shared=[]), "the shared files must be"),
    "archive name": (
        lambda d: d["archives"][0].update(name="../../../tmp/evil.zip"),
        "an archive must have the name and the tasks",
    ),
    "archive of an unknown task": (
        lambda d: d["archives"][0].update(tasks=["L9-O01"]),
        "an archive must have the name and the tasks",
    ),
    "archive twice": (
        lambda d: d["archives"].append(d["archives"][0]),
        "an archive must have the name and the tasks",
    ),
    "task label": (lambda d: d["tasks"][0].update(task="../L0-O01"), "a task label must be"),
    "file path": (
        lambda d: d["tasks"][0]["files"][0].update(path="L0-O01/../../evil"),
        "files must be known files in the order",
    ),
    "label and visibility": (
        lambda d: d["tasks"][1].update(cell="L1"),
        "cell or visibility differs from the label",
    ),
    # the form of the entries
    "base_url": (lambda d: d.update(base_url=1), "base_url must be a string"),
    "generator empty": (lambda d: d.update(generator={}), "generator must record"),
    "generator keys": (lambda d: d["generator"].pop("commit"), "the keys of generator differ"),
    "sha256 form": (
        lambda d: d["tasks"][0]["files"][1].update(sha256="zz"),
        "bytes must be a size",
    ),
    "bytes as text": (
        lambda d: d["tasks"][0]["files"][1].update(bytes="12"),
        "bytes must be a size",
    ),
    "archive bytes": (lambda d: d["archives"][0].update(bytes=-1), "bytes must be a size"),
    "csv without columns": (
        lambda d: d["tasks"][0]["files"][1].pop("columns"),
        "L0-O01/train_policies.csv.gz: the file entry is not valid",
    ),
    "csv with no column": (
        lambda d: d["tasks"][0]["files"][1].update(columns=[]),
        "L0-O01/train_policies.csv.gz: the file entry is not valid",
    ),
    "rows of a csv": (
        lambda d: d["tasks"][0]["files"][3].update(rows=None),
        "L0-O01/test_policies.csv.gz: the file entry is not valid",
    ),
    "json without a digest": (
        lambda d: d["tasks"][0]["files"][0].pop("json"),
        "L0-O01/task.json: the file entry is not valid",
    ),
    "exact digest": (
        lambda d: d["tasks"][0]["files"][1]["columns"][0]["digest"].update(sha256=None),
        "L0-O01/train_policies.csv.gz: the file entry is not valid",
    ),
    "float digest": (
        lambda d: d["tasks"][0]["files"][0]["json"]["floats"].update(abssum=None),
        "L0-O01/task.json: the file entry is not valid",
    ),
    "not a finite float": (
        lambda d: d["tasks"][0]["files"][0]["json"]["floats"].update(sum=float("nan")),
        "L0-O01/task.json: the file entry is not valid",
    ),
    "clean policies missing at level 4": (
        lambda d: entry_of(d, "L4-O01")["files"].pop(-2),
        "task L4-O01: the files are not those of the file table",
    ),
    "clean policies without defects": (
        lambda d: d["tasks"][0]["files"].insert(
            -1, {**d["tasks"][0]["files"][1], "path": "L0-O01/clean_policies.csv.gz"}
        ),
        "task L0-O01: the files are not those of the file table",
    ),
}


@pytest.mark.parametrize("rule", list(MANIFEST_RULES))
def test_each_manifest_rule_has_a_failing_example(rule: str) -> None:
    document = committed()
    check_manifest(document, SUITE, get_suite(SUITE))
    change, message = MANIFEST_RULES[rule]
    change(document)
    with pytest.raises(ValueError, match=r"^manifest of suite-tiny: ") as caught:
        check_manifest(document, SUITE, get_suite(SUITE))
    assert message in str(caught.value)


def test_the_rules_accept_every_form_that_build_writes() -> None:
    definition = get_suite(SUITE)
    open_half = committed()
    _open_only(open_half)
    check_manifest(open_half, SUITE, definition)  # build --open --archives
    open_half["archives"] = []
    check_manifest(open_half, SUITE, definition)  # build --open
    _without_bytes(open_half)
    check_manifest(open_half, SUITE, definition)  # build --open --manifest-only
    assert list(shared_payloads(SUITE)) == list(SHARED_FILES)


def test_a_manifest_without_a_packaged_definition_keeps_the_path_rules() -> None:
    # a later suite needs no package release (spec §14.6.4): its manifest is checked alone
    def later(change: Any = None) -> dict[str, Any]:
        document = json.loads(json.dumps(committed()).replace(SUITE, "suite-later"))
        if change is not None:
            change(document)
        return document

    check_manifest(later(), "suite-later")
    changes: list[tuple[Any, str]] = [
        (
            lambda d: d["archives"][0].update(name="../evil.zip"),
            "an archive must have the name and the tasks",
        ),
        (lambda d: d["shared"][0].update(path="/tmp/evil"), "one of the known names"),
        (lambda d: d["tasks"][0].update(task="..-O01"), "a task label must be"),
        (
            lambda d: d["tasks"][1]["files"].append(
                {**d["tasks"][0]["files"][6], "path": "L0-H01/truth.csv.gz"}
            ),
            "task L0-H01: the files are not those of the file table",
        ),
    ]
    for change, message in changes:
        with pytest.raises(ValueError, match=r"^manifest of suite-later: ") as caught:
            check_manifest(later(change), "suite-later")
        assert message in str(caught.value)


def test_a_manifest_file_that_json_cannot_read(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    for text in ("[" * 200_000, '{"a": ' + "9" * 5000 + "}"):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="manifest of suite-tiny: not valid JSON"):
            read_manifest(SUITE, path=path)


def test_a_retired_manifest_may_reveal_task_keys() -> None:
    document = committed()
    _retire(document)
    secret = task_key(PRACTICE_KEY, get_suite(SUITE).task("L0-H01"))
    entry_of(document, "L0-H01")["task_key"] = secret.hex()
    manifest = check_manifest(document, SUITE, get_suite(SUITE))
    assert manifest.status == "retired"
    assert STATUSES == ("open-only", "complete", "retired")


def test_strip_versions() -> None:
    assert VERSION_FIELDS == ("insbench_version", "numpy_version", "python", "platform")
    document = {"generator": {"commit": None, "python": "3.12"}, "build": 1, "numpy_version": "2"}
    assert strip_versions(document) == {"generator": {"commit": None}, "build": 1}
    assert document["numpy_version"] == "2"


# --- digests -----------------------------------------------------------------------------------


def test_canonical_bytes_vectors() -> None:
    """The byte form behind every exact digest is pinned, and shared with the golden tests."""
    path = Path(__file__).parent / "vectors.json"
    vectors = json.loads(path.read_text(encoding="utf-8"))["canonical_bytes"]
    assert [vector["name"] for vector in vectors] == [
        "int64",
        "labels",
        "category",
        "bool",
        "dates",
    ]
    for vector in vectors:
        kind, raw = vector["kind"], vector["values"]
        values: Any
        if kind == "labels":
            values = raw
        elif kind == "category":
            values = pd.Categorical(raw, categories=["F", "A"])  # the code order does not count
        else:
            values = np.array(raw, dtype=kind)
        data = canonical_bytes(values)
        assert data.startswith(vector["prefix"].encode("ascii"))
        assert hashlib.sha256(data).hexdigest() == vector["sha256"], vector["name"]
        assert golden_digest(values) == vector["sha256"]
        assert exact_digest(values) == {
            "kind": "exact",
            "n": len(raw),
            "sha256": vector["sha256"],
        }


# --- comparisons -------------------------------------------------------------------------------


def test_suite_mismatch() -> None:
    error = SuiteMismatch("L2-H01", "float", "train_claims.csv.gz", "amount")
    assert str(error) == "L2-H01/train_claims.csv.gz: float amount"
    assert (error.task, error.kind, error.file, error.column) == (
        "L2-H01",
        "float",
        "train_claims.csv.gz",
        "amount",
    )
    assert str(SuiteMismatch("L2-H01", "descriptor")) == "L2-H01: descriptor"
    assert str(SuiteMismatch("suite-x", "bytes", "README.txt")) == "suite-x/README.txt: bytes"
    copied = pickle.loads(pickle.dumps(error))
    assert str(copied) == str(error)
    assert copied.column == "amount"
    assert SuiteMismatch.KINDS == ("descriptor", "exact", "float", "rows", "bytes")
    with pytest.raises(ValueError, match="unknown kind"):
        SuiteMismatch("L2-H01", "value")


@pytest.fixture(scope="module")
def policies(tiny: TinyBuild) -> pd.DataFrame:
    return read_table(tiny.root, "L4-O01", "train_policies")


def _entry(frame: pd.DataFrame) -> dict[str, Any]:
    return csv_entry("L4-O01/train_policies.csv.gz", frame, None)


def _first_with_nan(frame: pd.DataFrame, column: str) -> int:
    return int(np.flatnonzero(np.isnan(frame[column].to_numpy()))[0])


def test_manifest_comparison_of_a_file(tiny: TinyBuild, policies: pd.DataFrame) -> None:
    expected = read_manifest(SUITE).file("L4-O01/train_policies.csv.gz")
    assert compare_file("L4-O01", expected, _entry(policies)) is None

    def mismatch(frame: pd.DataFrame) -> str | None:
        found = compare_file("L4-O01", expected, _entry(frame))
        return None if found is None else str(found)

    prefix = "L4-O01/train_policies.csv.gz: "
    changed = policies.copy()
    changed.loc[7, "driver_age"] += 1
    assert mismatch(changed) == f"{prefix}exact driver_age"
    moved = policies.copy()
    row = _first_with_nan(moved, "vehicle_age")
    other = row + 1 if not np.isnan(moved["vehicle_age"][row + 1]) else row - 1
    values = moved["vehicle_age"].to_numpy(copy=True)
    values[[row, other]] = values[[other, row]]
    moved["vehicle_age"] = values
    assert mismatch(moved) == f"{prefix}float vehicle_age"
    swapped = policies.iloc[[1, 0, *range(2, len(policies))]].reset_index(drop=True)
    assert mismatch(swapped) == f"{prefix}exact policy_id"
    for relative, expected_line in ((1e-6, f"{prefix}float density"), (1e-11, None)):
        nudged = policies.copy()
        nudged.loc[11, "density"] *= 1 + relative
        assert nudged["density"][11] != policies["density"][11]
        assert mismatch(nudged) == expected_line
    assert RTOL == 1e-10
    shorter = policies.iloc[:-1]
    assert mismatch(shorter) == f"{prefix}rows"
    renamed = policies.rename(columns={"density": "densities"})
    assert mismatch(renamed) == f"{prefix}rows"


def test_manifest_comparison_of_a_task(tiny: TinyBuild) -> None:
    manifest = read_manifest(SUITE)
    entry = manifest.task("L4-O01")
    files = [dict(record) for record in entry["files"]]
    assert compare_task("L4-O01", entry["files"], files) == []
    missing = [record for record in files if not record["path"].endswith("truth.csv.gz")]
    assert [str(m) for m in compare_task("L4-O01", entry["files"], missing)] == [
        "L4-O01/truth.csv.gz: rows"
    ]
    document = dict(files[0])
    document["json"] = copy.deepcopy(document["json"])
    document["json"]["skeleton_sha256"] = "0" * 64
    assert [str(m) for m in compare_task("L4-O01", entry["files"], [document, *files[1:]])] == [
        "L4-O01/task.json: exact skeleton"
    ]
    document["json"] = copy.deepcopy(files[0]["json"])
    document["json"]["floats"]["sum"] *= 1 + 1e-6
    assert [str(m) for m in compare_task("L4-O01", entry["files"], [document, *files[1:]])] == [
        "L4-O01/task.json: float floats"
    ]
    assert FILE_ORDER[0] == "task.json"


def test_check_against_manifest_names_the_first_difference(tiny: TinyBuild) -> None:
    document = committed()
    records = entry_of(document, "L2-H01")["files"]
    claims = next(r for r in records if r["path"].endswith("train_claims.csv.gz"))
    claims["columns"][2]["digest"]["sum"] *= 1 + 1e-6  # amount
    with pytest.raises(SuiteMismatch) as caught:
        check_against_manifest(tiny.built["L2-H01"], check_manifest(document, SUITE))
    assert str(caught.value) == "L2-H01/train_claims.csv.gz: float amount"
    entry_of(document, "L2-H01")["task_commitment"] = "0" * 64
    with pytest.raises(SuiteMismatch) as caught:
        check_against_manifest(tiny.built["L2-H01"], check_manifest(document, SUITE))
    assert str(caught.value) == "L2-H01: descriptor"


# --- the truth gate (D-162) ----------------------------------------------------------------------


def test_truth_table_of_a_hidden_task(tiny: TinyBuild) -> None:
    spec = get_suite(SUITE).task("L4-H01")
    table = truth_table(spec, read_manifest(SUITE), key=PRACTICE_KEY)
    built = tiny.built["L4-H01"]
    expected = scoring_table(built.task, built.test, built.published_id)
    for name in TRUTH_FIELDS:
        assert np.array_equal(getattr(table, name), getattr(expected, name))
    test_policies = read_table(tiny.root, "L4-H01", "test_policies")
    assert np.array_equal(table.policy_id, test_policies["policy_id"].to_numpy())
    assert np.all(np.diff(table.policy_id) > 0)
    assert np.array_equal(
        table.exposure,
        built.task.clean_data(built.test).exposure[
            np.argsort(built.published_id[built.test.policy_id - 1])  # type: ignore[index]
        ],
    )
    with pytest.raises(ValueError, match="is hidden: its truth needs the key"):
        truth_table(spec, read_manifest(SUITE))


def test_truth_table_of_an_open_task_and_of_a_revealed_key(tiny: TinyBuild) -> None:
    open_spec = get_suite(SUITE).task("L0-O01")
    table = truth_table(open_spec, read_manifest(SUITE))
    labels = read_table(tiny.root, "L0-O01", "test_labels")
    assert np.array_equal(table.policy_id, labels["policy_id"].to_numpy())
    truth = read_table(tiny.root, "L0-O01", "truth")
    in_test = truth[truth["part"] == "test"]
    assert np.array_equal(table.lambda_true, in_test["lambda_true"].to_numpy())
    assert np.array_equal(table.pp_true, in_test["pp_true"].to_numpy())
    document = committed()
    _retire(document)
    hidden = get_suite(SUITE).task("L0-H01")
    entry_of(document, "L0-H01")["task_key"] = task_key(PRACTICE_KEY, hidden).hex()
    revealed = truth_table(hidden, check_manifest(document, SUITE))
    keyed = truth_table(hidden, read_manifest(SUITE), key=PRACTICE_KEY)
    for name in TRUTH_FIELDS:
        assert np.array_equal(getattr(revealed, name), getattr(keyed, name))


def test_another_dgp_seed_fails_the_gate_with_exact() -> None:
    # the policies come from the sample seed: another world changes the claims, not the
    # test policies; the gate's second step catches it
    spec = dataclasses.replace(get_suite(SUITE).task("L1-O01"), dgp_seed=7)  # a tuning world
    with pytest.raises(SuiteMismatch) as caught:
        truth_table(spec, read_manifest(SUITE))
    assert caught.value.kind == "exact"
    assert str(caught.value) == "L1-O01/train_policies.csv.gz: exact claim_count"


def test_another_world_attempt_fails_the_gate(tiny: TinyBuild) -> None:
    spec = get_suite(SUITE).task("L1-H01")
    other = build_task(spec, key=PRACTICE_KEY, world_attempt=1)
    assert other.task_commitment == tiny.built["L1-H01"].task_commitment
    frames = published_frames(other.train, other.test, other.published_id, visibility="hidden")
    with pytest.raises(SuiteMismatch) as caught:
        check_truth_gate("L1-H01", frames, read_manifest(SUITE))
    assert caught.value.kind == "exact"


def test_a_different_task_commitment_fails_closed() -> None:
    document = committed()
    entry_of(document, "L0-H01")["task_commitment"] = "0" * 64
    with pytest.raises(SuiteMismatch) as caught:
        truth_table(
            get_suite(SUITE).task("L0-H01"), check_manifest(document, SUITE), key=PRACTICE_KEY
        )
    assert str(caught.value) == "L0-H01: descriptor"


def _world_calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record the world seed of every `make_task` call of the builder."""
    calls: list[int] = []
    real = build_module.make_task

    def make(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs["dgp_seed"])
        return real(*args, **kwargs)

    monkeypatch.setattr(build_module, "make_task", make)
    return calls


def test_truth_and_verification_read_the_attempt_from_the_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # spec §14.5.3: they never search. Every practice task has attempt 0, so the copy says 1.
    calls = _world_calls(monkeypatch)
    document = committed()
    entry_of(document, "L1-H01")["world_attempt"] = 1
    spec = get_suite(SUITE).task("L1-H01")
    expected = [world_seed(task_key(PRACTICE_KEY, spec), 1)]
    with pytest.raises(SuiteMismatch) as caught:
        truth_table(spec, check_manifest(document, SUITE), key=PRACTICE_KEY)
    assert caught.value.kind == "exact"
    assert calls == expected
    calls.clear()
    write_manifest(tmp_path / "m.json", document)
    lines = run_verification(
        suite=SUITE,
        mode="regenerate",
        manifest=tmp_path / "m.json",
        tasks=["L1-H01"],
        key=PRACTICE_KEY,
    )
    assert "L1-H01/train_policies.csv.gz: exact claim_count" in lines
    assert calls == expected


def test_truth_and_verification_check_the_descriptor_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(build_module, "make_task", never)
    manifest = read_manifest(SUITE)
    definition = moved("L0-H01", overrides={"frailty_var": 0.25})
    with pytest.raises(SuiteMismatch) as caught:
        truth_table(definition.task("L0-H01"), manifest, key=PRACTICE_KEY, definition=definition)
    assert str(caught.value) == "L0-H01: descriptor"
    monkeypatch.setattr(definition_module, "get_suite", lambda suite: definition)
    assert run_verification(suite=SUITE, mode="regenerate", tasks=["L0-H01"], key=PRACTICE_KEY) == [
        "L0-H01: descriptor"
    ]


@pytest.mark.parametrize("stage", ["published_frames", "scoring_table"])
def test_a_failure_while_the_truth_is_computed_shows_no_value(
    monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    def failing(*args: object, **kwargs: object) -> None:
        raise ValueError("policy_id 5 has 0.15, the hidden dgp_seed is 123")

    monkeypatch.setattr(build_module, stage, failing)
    spec = get_suite(SUITE).task("L0-H01")
    with pytest.raises(RuntimeError) as caught:
        truth_table(spec, read_manifest(SUITE), key=PRACTICE_KEY)
    assert str(caught.value) == "task L0-H01: ValueError"
    assert caught.value.__context__ is None
    if stage == "published_frames":
        with pytest.raises(RuntimeError) as caught:
            run_verification(suite=SUITE, mode="regenerate", tasks=["L0-H01"], key=PRACTICE_KEY)
        assert str(caught.value) == "task L0-H01: ValueError"
        assert caught.value.__context__ is None


@pytest.mark.parametrize(
    ("file", "column", "line"),
    [
        ("test_policies.csv.gz", "density", "L2-H01/test_policies.csv.gz: float density"),
        ("train_policies.csv.gz", "claim_count", "L2-H01/train_policies.csv.gz: exact claim_count"),
        ("train_claims.csv.gz", "policy_id", "L2-H01/train_claims.csv.gz: exact policy_id"),
        ("train_claims.csv.gz", "claim_date", "L2-H01/train_claims.csv.gz: exact claim_date"),
        ("train_claims.csv.gz", None, "L2-H01/train_claims.csv.gz: rows"),
        ("train_claims.csv.gz", "amount", "L2-H01/train_claims.csv.gz: float amount"),
    ],
)
def test_each_step_of_the_gate(tiny: TinyBuild, file: str, column: str | None, line: str) -> None:
    built = tiny.built["L2-H01"]
    frames = published_frames(built.train, built.test, built.published_id, visibility="hidden")
    check_truth_gate("L2-H01", frames, read_manifest(SUITE))
    document = committed()
    record = next(r for r in entry_of(document, "L2-H01")["files"] if r["path"].endswith(file))
    if column is None:
        record["rows"] += 1
    else:
        digest = next(c for c in record["columns"] if c["name"] == column)["digest"]
        if digest["kind"] == "exact":
            digest["sha256"] = "0" * 64
        else:
            digest["sum"] *= 1 + 1e-6
    with pytest.raises(SuiteMismatch) as caught:
        check_truth_gate("L2-H01", frames, check_manifest(document, SUITE))
    assert str(caught.value) == line


def test_the_gate_compares_in_the_order_of_the_spec(tiny: TinyBuild) -> None:
    built = tiny.built["L2-H01"]
    frames = published_frames(built.train, built.test, built.published_id, visibility="hidden")
    good, bad = committed(), committed()
    files = ("test_policies.csv.gz", "train_policies.csv.gz", "train_claims.csv.gz")
    test, policies, claims = (
        [
            next(r for r in entry_of(document, "L2-H01")["files"] if r["path"].endswith(file))
            for document in (good, bad)
        ]
        for file in files
    )

    def digests(records: list[dict[str, Any]], column: str) -> list[dict[str, Any]]:
        return [next(c for c in r["columns"] if c["name"] == column)["digest"] for r in records]

    # every compared entry is wrong; restoring them one by one shows the next step
    steps: list[tuple[list[dict[str, Any]], str, str]] = [
        (test, "rows", "test_policies.csv.gz: rows"),
        (digests(test, "policy_id"), "sha256", "test_policies.csv.gz: exact policy_id"),
        (digests(test, "exposure"), "sum", "test_policies.csv.gz: float exposure"),
        (digests(test, "start_date"), "sha256", "test_policies.csv.gz: exact start_date"),
        (digests(policies, "claim_count"), "sha256", "train_policies.csv.gz: exact claim_count"),
        (digests(claims, "policy_id"), "sha256", "train_claims.csv.gz: exact policy_id"),
        (digests(claims, "claim_date"), "sha256", "train_claims.csv.gz: exact claim_date"),
        (claims, "rows", "train_claims.csv.gz: rows"),
        (digests(claims, "amount"), "sum", "train_claims.csv.gz: float amount"),
    ]
    for (_, wrong), field, _ in steps:
        wrong[field] = "0" * 64 if field == "sha256" else wrong[field] + 1
    for (right, wrong), field, line in steps:
        with pytest.raises(SuiteMismatch) as caught:
            check_truth_gate("L2-H01", frames, check_manifest(bad, SUITE))
        assert str(caught.value) == f"L2-H01/{line}"
        wrong[field] = right[field]
    check_truth_gate("L2-H01", frames, check_manifest(bad, SUITE))


# --- verification --------------------------------------------------------------------------------


@pytest.fixture
def copied(tiny: TinyBuild, tmp_path: Path) -> Path:
    root = tmp_path / "suite"
    shutil.copytree(tiny.root, root)
    return root


def test_verify_files(copied: Path) -> None:
    assert verify(copied, suite=SUITE) == []
    path = copied / "L0-O01" / "train_policies.csv.gz"
    data = bytearray(path.read_bytes())
    data[-9] ^= 1
    path.write_bytes(bytes(data))
    (copied / "L0-H01" / "train_claims.csv.gz").unlink()
    (copied / "L0-H01" / "notes.txt").write_text("extra")
    (copied / "README.txt").write_text("changed")
    zipped = copied / f"{SUITE}-L4T-hidden.zip"
    zipped.write_bytes(zipped.read_bytes() + b"\x00")
    assert verify(copied, suite=SUITE) == [
        "suite-tiny/README.txt: bytes",
        "suite-tiny/suite-tiny-L4T-hidden.zip: bytes",
        "L0-O01/train_policies.csv.gz: bytes",
        "L0-H01/train_claims.csv.gz: rows",
        "L0-H01/notes.txt: rows",
    ]
    assert verify(copied, suite=SUITE, tasks=["L1-O01"]) == [
        "suite-tiny/README.txt: bytes",
        "suite-tiny/suite-tiny-L4T-hidden.zip: bytes",
    ]


def test_verify_reports_what_the_manifest_does_not_list(copied: Path) -> None:
    # spec §14.6.8: "a file missing or not in the manifest"; a truth table beside the task
    # folders would be uploaded with them
    (copied / "L0-H01.truth.npz").write_bytes(b"truth")
    (copied / f"{SUITE}-L0-hidden-with-labels.zip").write_bytes(b"labels")
    (copied / "old.ZIP").write_bytes(b"")
    (copied / "L9-H01").mkdir()
    (copied / "L9-H01" / "task.json").write_text("{}")
    # what a participant keeps there is left alone
    (copied / "my-model").mkdir()
    (copied / "my-model" / "notes.txt").write_text("x")
    (copied / "predictions.csv").write_text("x")
    expected = [
        "suite-tiny/L0-H01.truth.npz: rows",
        "suite-tiny/L9-H01: rows",
        "suite-tiny/old.ZIP: rows",
        "suite-tiny/suite-tiny-L0-hidden-with-labels.zip: rows",
    ]
    assert verify(copied, suite=SUITE) == expected
    assert verify(copied, suite=SUITE, tasks=["L1-O01"]) == expected


def test_a_stale_archive_is_reported_after_a_build_without_archives(
    tiny: TinyBuild, copied: Path, tmp_path: Path
) -> None:
    document = json.loads((copied / "manifest.json").read_text(encoding="utf-8"))
    document["archives"] = []  # as build --all --overwrite without --archives leaves it
    write_manifest(copied / "manifest.json", document)
    names = [record["name"] for record in tiny.document["archives"]]
    assert verify(copied, suite=SUITE) == [f"{SUITE}/{name}: rows" for name in sorted(names)]


@pytest.mark.skipif(sys.platform == "win32", reason="such names are refused by the file system")
def test_an_unlisted_name_cannot_write_its_own_output_lines(copied: Path) -> None:
    name = "x\nL0-H01 ok\n::error file=a::\x1b[2K.zip"
    (copied / "L0-H01" / name).write_text("x")
    (copied / name).write_text("x")
    shown = "x?L0-H01?ok???error?file?a????2K.zip"
    assert verify(copied, suite=SUITE) == [f"{SUITE}/{shown}: rows", f"L0-H01/{shown}: rows"]


def test_verify_reads_no_file_of_another_size(
    tiny: TinyBuild, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # verify runs on downloads that nobody has checked: the size settles it before a byte is read
    name = f"{SUITE}-L0-hidden.zip"
    for item in ("manifest.json", *SHARED_FILES):
        shutil.copy(tiny.root / item, tmp_path / item)
    with zipfile.ZipFile(tmp_path / name, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in FILE_ORDER[:3]:
            archive.writestr(f"L0-H01/{file}", (tiny.root / "L0-H01" / file).read_bytes())
        archive.writestr(f"L0-H01/{FILE_ORDER[3]}", bytes(64 << 20))
    opened: list[str] = []
    real = manifest_module.read_member

    def read(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> bytes:
        opened.append(info.filename)
        return real(archive, info)

    monkeypatch.setattr(manifest_module, "read_member", read)
    small = [f"L0-H01/{file}" for file in FILE_ORDER[:3]]
    for manifest in (None, tmp_path / "manifest.json"):
        opened.clear()
        tracemalloc.start()
        try:
            lines = verify(tmp_path, suite=SUITE, tasks=["L0-H01"], manifest=manifest)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert lines == [f"{SUITE}/{name}: bytes", f"L0-H01/{FILE_ORDER[3]}: bytes"]
        assert peak < 16 << 20
        # without a manifest given, files with other bytes than the packaged ones are read twice
        assert set(opened) == set(small)
    assert opened == small


def test_verify_reads_archives(tiny: TinyBuild, tmp_path: Path) -> None:
    shutil.copy(tiny.root / "manifest.json", tmp_path / "manifest.json")
    for name in ("postcodes-2000.csv.gz", "README.txt", f"{SUITE}-L2-hidden.zip"):
        shutil.copy(tiny.root / name, tmp_path / name)
    assert verify(tmp_path, suite=SUITE, tasks=["L2-H01"]) == []
    assert verify(tmp_path / f"{SUITE}-L2-hidden.zip", suite=SUITE, tasks=["L2-H01"]) == []
    assert verify(tmp_path, suite=SUITE, tasks=["L2-O01"]) == [
        f"L2-O01/{name}: rows" for name in FILE_ORDER if name != "clean_policies.csv.gz"
    ]


def test_verify_one_archive(tiny: TinyBuild, tmp_path: Path) -> None:
    name = f"{SUITE}-L2-hidden.zip"
    for item in ("manifest.json", name):
        shutil.copy(tiny.root / item, tmp_path / item)
    path = tmp_path / name
    assert verify(path, suite=SUITE) == []  # by default the tasks of the archive
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1  # inside a stored member: its CRC-32 no longer fits
    path.write_bytes(bytes(data))
    for root in (path, tmp_path):
        lines = verify(root, suite=SUITE, tasks=["L2-H01"])
        archives = [line for line in lines if line.startswith(f"{SUITE}/{SUITE}")]
        members = [line for line in lines if line.startswith("L2-H01/")]
        assert archives == [f"{SUITE}/{name}: bytes"]
        assert len(members) == 1
        assert members[0].endswith(": bytes")
    path.write_bytes(b"not an archive")
    assert verify(path, suite=SUITE) == [
        f"{SUITE}/{name}: bytes",
        *(f"L2-H01/{file}: rows" for file in FILE_ORDER[:4]),
    ]
    notes = tmp_path / "notes.txt"
    notes.write_text("x")
    with pytest.raises(ValueError, match="neither a directory nor a ZIP archive"):
        verify(notes, suite=SUITE)
    for mode in ("files", "regenerate", "full"):  # a mistyped DIR never reads as "equal"
        with pytest.raises(ValueError, match="nowhere does not exist"):
            verify(tmp_path / "nowhere", suite=SUITE, mode=mode, tasks=["L0-O01"])
        with pytest.raises(ValueError, match="neither a directory nor a ZIP archive"):
            verify(notes, suite=SUITE, mode=mode, tasks=["L0-O01"])


def test_verify_compares_the_postcode_table(copied: Path, tmp_path: Path) -> None:
    document = json.loads((copied / "manifest.json").read_text(encoding="utf-8"))
    entry = next(r for r in document["shared"] if r["path"] == "postcodes-2000.csv.gz")
    next(c for c in entry["columns"] if c["name"] == "x")["digest"]["sum"] *= 1 + 1e-6
    changed = tmp_path / "changed.json"
    write_manifest(changed, document)
    arguments: dict[str, Any] = {"suite": SUITE, "tasks": ["L0-O01"]}
    assert verify(mode="regenerate", manifest=changed, **arguments) == [
        "suite-tiny/postcodes-2000.csv.gz: float x"
    ]
    path = copied / "postcodes-2000.csv.gz"
    table = pd.read_csv(path, **EXACT_FLOATS)
    table.loc[5, "col"] += 1
    path.write_bytes(csv_gz_bytes(table))
    assert verify(copied, mode="full", **arguments) == [
        "suite-tiny/postcodes-2000.csv.gz: bytes",
        "suite-tiny/postcodes-2000.csv.gz: exact col",
    ]


def test_numbers_that_are_zero_up_to_rounding_are_close() -> None:
    """Two platforms disagree about the mean of a centred component in every digit (D-245)."""
    close = manifest_module._json_close
    assert manifest_module.JSON_ATOL == 1e-12
    assert close({"mean": -5.3e-17}, {"mean": 2.8e-16})
    assert close([2.1e-17], [0.0])
    assert not close([0.0], [2e-12])
    assert not close([1e-6], [1.00001e-6])  # the smallest numbers of a card keep five digits
    assert not close([1.0], [1.0 + 1e-9])
    assert not close([0.0], [0])  # a float and an integer


def test_full_mode_checks_the_files_of_every_task(
    copied: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a key the hidden tasks are not rebuilt, but their files are compared."""
    rebuilt: list[str] = []

    def record(label: str, *_: Any) -> list[str]:
        rebuilt.append(label)
        return []

    monkeypatch.setattr(manifest_module, "_regenerate", record)
    path = copied / "L0-H01" / "train_claims.csv.gz"
    path.write_bytes(b"damaged")
    seen: list[str] = []
    found = run_verification(
        copied, suite=SUITE, mode="full", report=lambda label, _: seen.append(label)
    )
    assert found == ["L0-H01/train_claims.csv.gz: bytes"]
    labels = read_manifest(SUITE).tasks()
    assert tuple(seen) == tuple(labels)
    assert rebuilt == [label for label in labels if "-O" in label]
    rebuilt.clear()
    assert verify(suite=SUITE, mode="regenerate") == []
    assert rebuilt == [label for label in labels if "-O" in label]


def test_full_mode_names_the_kind_of_a_json_difference(copied: Path) -> None:
    path = copied / "L0-O01" / "task.json"
    original = json.loads(path.read_text(encoding="utf-8"))

    def lines(change: Any) -> list[str]:
        document = copy.deepcopy(original)
        change(document)
        path.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        found = verify(copied, suite=SUITE, mode="full", tasks=["L0-O01"])
        assert found[0] == "L0-O01/task.json: bytes"
        return found[1:]

    assert lines(lambda d: d.update(numpy_version="9.9.9")) == []  # a version field
    assert lines(lambda d: d["train"].update(total_amount=1.0)) == [
        "L0-O01/task.json: float floats"
    ]
    assert lines(lambda d: d["train"].update(n_claims=1)) == ["L0-O01/task.json: exact skeleton"]
    rate = original["train"]["observed_frequency"]
    for change, expected in ((1e-11, []), (1e-9, ["L0-O01/task.json: float floats"])):
        assert lines(lambda d, c=change: d["train"].update(observed_frequency=rate * (1 + c))) == (
            expected
        )
    assert lines(lambda d: d.pop("ids")) == ["L0-O01/task.json: exact skeleton"]
    path.write_text("{", encoding="utf-8")
    # the manifest is given: else tables with other bytes than the packaged ones are read by the
    # layout of task.json, which is gone
    own = copied / "manifest.json"
    assert verify(copied, suite=SUITE, mode="full", tasks=["L0-O01"], manifest=own)[1:] == [
        "L0-O01/task.json: exact skeleton"
    ]


def test_full_mode_reports_a_number_that_no_column_holds(copied: Path) -> None:
    path = copied / "L0-O01" / "test_labels.csv.gz"
    header, first, *rest = gzip.decompress(path.read_bytes()).split(b"\n")
    for number in (2**63, 2**64):  # uint64 for pandas, then an OverflowError
        changed = b"%d,%s" % (number, first.partition(b",")[2])
        path.write_bytes(gzip.compress(b"\n".join([header, changed, *rest]), mtime=0))
        assert verify(copied, suite=SUITE, mode="full", tasks=["L0-O01"]) == [
            "L0-O01/test_labels.csv.gz: bytes",
            "L0-O01/test_labels.csv.gz: rows",
        ]


def test_full_mode_reports_a_damaged_table(copied: Path) -> None:
    path = copied / "L0-O01" / "train_claims.csv.gz"
    data = bytearray(path.read_bytes())
    data[15] ^= 0xFF
    path.write_bytes(bytes(data))
    assert verify(copied, suite=SUITE, mode="full", tasks=["L0-O01"]) == [
        "L0-O01/train_claims.csv.gz: bytes",
        "L0-O01/train_claims.csv.gz: rows",
    ]


def test_full_mode_compares_values(tiny: TinyBuild, policies: pd.DataFrame) -> None:
    document = json.loads((tiny.root / "L4-O01" / "task.json").read_text(encoding="utf-8"))
    columns, categories = document["columns"]["train_policies"], document["categories"]

    def lines(frame: pd.DataFrame) -> list[str]:
        return table_mismatch("T", "f.csv.gz", policies, csv_gz_bytes(frame), columns, categories)

    assert lines(policies) == []
    row = _first_with_nan(policies, "vehicle_age")
    filled = policies.copy()
    filled.loc[row, "vehicle_age"] = 1.0  # a gap that the regenerated table has
    assert lines(filled) == ["T/f.csv.gz: float vehicle_age"]
    for relative, expected in ((1e-6, ["T/f.csv.gz: float density"]), (1e-11, [])):
        nudged = policies.copy()
        nudged.loc[11, "density"] *= 1 + relative
        assert lines(nudged) == expected
    small = policies.copy()  # rtol only: an absolute tolerance would hide this one
    row = int(np.argmin(small["exposure"].to_numpy()))
    small.loc[row, "exposure"] *= 1 + 1e-9
    assert abs(small["exposure"][row] - policies["exposure"][row]) < 1e-9
    assert lines(small) == ["T/f.csv.gz: float exposure"]
    label = policies.copy()
    label.loc[3, "fuel"] = next(
        value for value in label["fuel"].cat.categories if value != label["fuel"][3]
    )
    assert lines(label) == ["T/f.csv.gz: exact fuel"]
    assert lines(policies.iloc[:-1]) == ["T/f.csv.gz: rows"]


def test_verify_regenerate_and_full(tiny: TinyBuild, copied: Path) -> None:
    assert verify(suite=SUITE, mode="regenerate", tasks=["L4T-O01"]) == []
    assert verify(copied, suite=SUITE, mode="full", tasks=["L4T-O01"]) == []
    reports: list[tuple[str, list[str]]] = []
    assert (
        run_verification(
            copied,
            suite=SUITE,
            mode="full",
            tasks=["L4-H01"],
            key=PRACTICE_KEY,
            report=lambda label, lines: reports.append((label, lines)),
        )
        == []
    )
    assert reports == [("L4-H01", [])]
    with pytest.raises(ValueError, match="task L4-H01 is hidden: regenerating it needs the key"):
        verify(suite=SUITE, mode="regenerate", tasks=["L4-H01"])
    # a value changed in a file: its bytes, and in mode full the column
    document = json.loads((copied / "L4T-O01" / "task.json").read_text(encoding="utf-8"))
    path = copied / "L4T-O01" / "test_claims.csv.gz"
    frame = read_csv_gz(path, document["columns"]["test_claims"], document["categories"])
    frame.loc[3, "amount"] *= 1 + 1e-6
    path.write_bytes(csv_gz_bytes(frame))
    assert verify(copied, suite=SUITE, mode="full", tasks=["L4T-O01"]) == [
        "L4T-O01/test_claims.csv.gz: bytes",
        "L4T-O01/test_claims.csv.gz: float amount",
    ]


Rebuilt = list[tuple[str, bytes | None, bytes | None]]


@pytest.fixture
def rebuilt(tiny: TinyBuild, monkeypatch: pytest.MonkeyPatch) -> Rebuilt:
    """Take rebuilt tasks from the shared build; the list records (label, key, task_key)."""
    calls: Rebuilt = []

    def rebuild(
        spec: Any, manifest: Any, *, key: Any = None, task_key: Any = None, definition: Any = None
    ) -> BuiltTask:
        calls.append((spec.task, key, task_key))
        return tiny.built[spec.task]

    monkeypatch.setattr(build_module, "rebuild_task", rebuild)
    return calls


OPEN = [spec.task for spec in get_suite(SUITE).select(visibility="open")]
HIDDEN = [spec.task for spec in get_suite(SUITE).select(visibility="hidden")]


def _revealed(path: Path, keys: dict[str, bytes], root: Path | None = None) -> Path:
    """Write a retired manifest: that of `root`, with the bytes of this machine, or the packaged."""
    document = (
        committed()
        if root is None
        else json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    )
    _retire(document)
    for label, secret in keys.items():
        entry_of(document, label)["task_key"] = secret.hex()
    write_manifest(path, document)
    return path


def test_regenerate_selects_the_open_and_the_revealed_tasks(
    copied: Path, tmp_path: Path, rebuilt: Rebuilt
) -> None:
    labels = get_suite(SUITE).tasks
    assert verify(suite=SUITE, mode="regenerate") == []
    assert rebuilt == [(label, None, None) for label in OPEN]
    keys = {label: task_key(PRACTICE_KEY, get_suite(SUITE).task(label)) for label in HIDDEN[1:3]}
    retired = _revealed(tmp_path / "retired.json", keys, copied)
    for mode, root in (("regenerate", None), ("full", copied)):
        rebuilt.clear()
        reports: list[str] = []
        lines = run_verification(
            root,
            suite=SUITE,
            mode=mode,
            manifest=retired,
            report=lambda label, found, seen=reports: seen.append(label),
        )
        assert lines == []
        chosen = [s.task for s in labels if s.visibility == "open" or s.task in keys]
        assert reports == (chosen if mode == "regenerate" else [s.task for s in labels])
        assert [(label, secret) for label, _, secret in rebuilt if secret is not None] == list(
            keys.items()
        )
        assert all(key is None for _, key, _ in rebuilt)
    # with the key every task of the manifest is covered, and only hidden ones get the key
    for mode, root in (("regenerate", None), ("full", copied)):
        rebuilt.clear()
        assert run_verification(root, suite=SUITE, mode=mode, key=PRACTICE_KEY) == []
        assert [label for label, _, _ in rebuilt] == [spec.task for spec in labels]
        assert {label for label, key, _ in rebuilt if key == PRACTICE_KEY} == set(HIDDEN)


def test_a_revealed_key_rebuilds_its_task_and_a_wrong_one_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _world_calls(monkeypatch)
    right = task_key(PRACTICE_KEY, get_suite(SUITE).task("L0-H01"))
    arguments: dict[str, Any] = {"suite": SUITE, "mode": "regenerate", "tasks": ["L0-H01"]}
    path = _revealed(tmp_path / "right.json", {"L0-H01": right})
    assert verify(manifest=path, **arguments) == []
    assert calls == [world_seed(right, 0)]
    calls.clear()
    wrong = _revealed(tmp_path / "wrong.json", {"L0-H01": bytes(right[:-1]) + b"\x00"})
    assert right[-1] != 0
    assert verify(manifest=wrong, **arguments) == ["L0-H01: descriptor"]
    assert calls == []  # the commitment settles it before a world is generated


def test_a_world_that_no_longer_builds_is_a_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def failing(*args: object, **kwargs: Any) -> None:
        calls.append(kwargs["dgp_seed"])
        raise WorldError(f"world {kwargs['dgp_seed']} cannot be built")

    monkeypatch.setattr(build_module, "make_task", failing)
    reports: list[tuple[str, list[str]]] = []
    lines = run_verification(  # one line per task, open or hidden, and the run goes on
        suite=SUITE,
        mode="regenerate",
        tasks=["L0-O01", "L0-H01", "L1-O01"],
        key=PRACTICE_KEY,
        report=lambda label, found: reports.append((label, found)),
    )
    assert lines == ["L0-O01: descriptor", "L0-H01: descriptor", "L1-O01: descriptor"]
    assert [label for label, _ in reports] == ["L0-O01", "L0-H01", "L1-O01"]
    assert len(calls) == 3  # a recorded attempt is never searched past
    with pytest.raises(SuiteMismatch, match="L0-O01: descriptor"):
        truth_table(get_suite(SUITE).task("L0-O01"), read_manifest(SUITE))


def test_verification_refuses_before_the_first_task(
    copied: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(build_module, "make_task", never)
    reports: list[str] = []
    arguments: dict[str, Any] = {
        "suite": SUITE,
        "report": lambda label, lines: reports.append(label),
    }
    for mode, root in (("regenerate", None), ("full", copied)):
        with pytest.raises(ValueError, match="task L0-H01 is hidden: regenerating it needs"):
            run_verification(root, mode=mode, tasks=["L0-O01", "L0-H01"], **arguments)
    wrong = generate_key()  # ephemeral, never stored
    for mode, root in (("files", copied), ("regenerate", None), ("full", copied)):
        with pytest.raises(ValueError, match="only the public practice key is accepted"):
            run_verification(root, mode=mode, tasks=["L0-O01"], key=wrong, **arguments)
    assert reports == []


def test_verify_selects_and_refuses(tiny: TinyBuild, tmp_path: Path) -> None:
    for arguments, message in (
        ({"mode": "fast"}, "unknown mode"),
        ({"mode": "files"}, "needs a directory or an archive"),
        ({"mode": "full"}, "needs a directory or an archive"),
        ({"mode": "regenerate", "tasks": ["L9-O01"]}, "task L9-O01 is not in the manifest"),
    ):
        with pytest.raises(ValueError, match=message):
            verify(suite=SUITE, **arguments)
    open_only = committed()
    open_only.update(status="open-only", generator=None, archives=[])
    open_only["tasks"] = [entry for entry in open_only["tasks"] if entry["visibility"] == "open"]
    for record in [*open_only["shared"], *(r for e in open_only["tasks"] for r in e["files"])]:
        record.update(bytes=None, sha256=None)
    write_manifest(tmp_path / "manifest.json", open_only)
    with pytest.raises(ValueError, match="records no file bytes; use --regenerate"):
        verify(tmp_path, suite=SUITE)
    lines: list[str] = []
    run_verification(
        suite=SUITE,
        mode="regenerate",
        manifest=tmp_path / "manifest.json",
        tasks=["L0-O01"],
        report=lambda label, found: lines.append(label),
    )
    assert lines == ["L0-O01"]


def test_task_payloads_of_the_shared_build_are_those_of_the_manifest(tiny: TinyBuild) -> None:
    payloads = task_payloads(tiny.built["L0-H01"])
    assert list(payloads) == [
        "task.json",
        "train_policies.csv.gz",
        "train_claims.csv.gz",
        "test_policies.csv.gz",
    ]


# --- the manifest beside the files against the packaged one (D-213) -------------------------------


def _record(document: dict[str, Any], path: str) -> dict[str, Any]:
    label = path.partition("/")[0]
    records: list[dict[str, Any]] = entry_of(document, label)["files"]
    return next(record for record in records if record["path"] == path)


def _digest(document: dict[str, Any], path: str, column: str) -> dict[str, Any]:
    columns = _record(document, path)["columns"]
    digest: dict[str, Any] = next(c for c in columns if c["name"] == column)["digest"]
    return digest


def _reveal(document: dict[str, Any], secret: bytes) -> None:
    """Retire the manifest and reveal a task key with the commitment that belongs to it."""
    _retire(document)
    entry_of(document, "L0-H01").update(
        task_key=secret.hex(), task_commitment=task_commitment(secret)
    )


POLICIES = "L0-H01/test_policies.csv.gz"
UNTRUE: dict[str, tuple[Any, list[str]]] = {
    "commitment": (
        lambda d: entry_of(d, "L0-H01").update(task_commitment="0" * 64),
        ["L0-H01: descriptor"],
    ),
    "attempt": (
        lambda d: entry_of(d, "L0-H01").update(world_attempt=3),
        ["L0-H01: descriptor"],
    ),
    "revealed key": (lambda d: _reveal(d, bytes(32)), ["L0-H01: descriptor"]),
    "revealed key, true commitment": (
        lambda d: (_retire(d), entry_of(d, "L0-H01").update(task_key="0" * 64)),
        ["L0-H01: descriptor"],
    ),
    "float columns": (
        lambda d: [_digest(d, POLICIES, name).update(sum=1.5) for name in ("exposure", "density")],
        [f"{POLICIES}: float density", f"{POLICIES}: float exposure"],
    ),
    "exact column": (
        lambda d: _digest(d, POLICIES, "policy_id").update(sha256="0" * 64),
        [f"{POLICIES}: exact policy_id"],
    ),
    "rows": (lambda d: _record(d, POLICIES).update(rows=401), [f"{POLICIES}: rows"]),
    "task and file": (
        lambda d: (
            entry_of(d, "L0-H01").update(world_attempt=1),
            _record(d, POLICIES).update(rows=401),
        ),
        [f"{POLICIES}: rows", "L0-H01: descriptor"],
    ),
}


@pytest.mark.parametrize("case", UNTRUE)
def test_a_manifest_beside_the_files_must_agree_with_the_packaged_one(
    copied: Path, case: str
) -> None:
    change, expected = UNTRUE[case]
    document = json.loads((copied / "manifest.json").read_text(encoding="utf-8"))
    change(document)
    write_manifest(copied / "manifest.json", document)
    assert sorted(verify(copied, suite=SUITE)) == expected  # sizes and SHA-256 all agree
    assert verify(copied, suite=SUITE, tasks=["L0-O01", "L1-H01"]) == []  # selected tasks only
    archive = copied / f"{SUITE}-L0-hidden.zip"  # and beside one archive
    assert sorted(verify(archive, suite=SUITE)) == expected
    # an explicit path is the caller's own choice of trust
    assert verify(copied, suite=SUITE, manifest=copied / "manifest.json") == []


def test_every_json_digest_is_compared_with_the_packaged_manifest(copied: Path) -> None:
    document = json.loads((copied / "manifest.json").read_text(encoding="utf-8"))
    digest = _record(document, "L0-H01/task.json")["json"]
    digest["skeleton_sha256"] = "0" * 64
    write_manifest(copied / "manifest.json", document)
    assert verify(copied, suite=SUITE) == ["L0-H01/task.json: exact skeleton"]


def test_an_untrue_manifest_is_reported_once_per_difference(copied: Path) -> None:
    """Regenerated data differ from an untrue manifest at the same place: one line, not two."""
    document = json.loads((copied / "manifest.json").read_text(encoding="utf-8"))
    path = "L0-O01/test_policies.csv.gz"
    _digest(document, path, "exposure").update(sum=1.5)
    shared = next(r for r in document["shared"] if r["path"] == "postcodes-2000.csv.gz")
    next(c for c in shared["columns"] if c["name"] == "x")["digest"]["sum"] *= 1.5
    write_manifest(copied / "manifest.json", document)
    reports: dict[str, list[str]] = {}
    lines = run_verification(
        copied, suite=SUITE, mode="full", tasks=["L0-O01"], report=reports.__setitem__
    )
    assert lines == ["suite-tiny/postcodes-2000.csv.gz: float x", f"{path}: float exposure"]
    assert reports == {"L0-O01": [f"{path}: float exposure"]}


def test_only_a_complete_packaged_manifest_is_compared(
    copied: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    document = json.loads((copied / "manifest.json").read_text(encoding="utf-8"))
    entry_of(document, "L0-H01").update(task_commitment="0" * 64)
    write_manifest(copied / "manifest.json", document)
    packaged = committed()

    def package(change: Any) -> None:
        changed = copy.deepcopy(packaged)
        change(changed)
        manifest = check_manifest(changed, SUITE, get_suite(SUITE))
        monkeypatch.setattr(manifest_module, "packaged_manifest", lambda suite: manifest)

    package(_retire)
    assert verify(copied, suite=SUITE) == ["L0-H01: descriptor"]
    package(_open_only)  # before the release is committed: nothing to compare with
    assert verify(copied, suite=SUITE) == []
    monkeypatch.setattr(manifest_module, "packaged_manifest", lambda suite: None)
    assert verify(copied, suite=SUITE) == []


def test_an_open_only_manifest_is_compared_too(copied: Path) -> None:
    document = json.loads((copied / "manifest.json").read_text(encoding="utf-8"))
    _open_only(document)
    for label in HIDDEN:  # else they are files that the manifest does not list
        shutil.rmtree(copied / label)
        (copied / f"{SUITE}-{label.partition('-')[0]}-hidden.zip").unlink()
    path = "L0-O01/truth.csv.gz"
    write_manifest(copied / "manifest.json", document)
    assert verify(copied, suite=SUITE) == []
    _digest(document, path, "exposure").update(sum=1.5)
    write_manifest(copied / "manifest.json", document)
    assert verify(copied, suite=SUITE) == [f"{path}: float exposure"]


# The content of a file for which only the manifest beside it vouches (D-213).


def _vouch(root: Path, *paths: str) -> None:
    """Record the size and the SHA-256 of files and archives; every digest stays as it is."""
    document = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    records = [*document["shared"], *(r for e in document["tasks"] for r in e["files"])]
    named = {r["path"]: r for r in records} | {r["name"]: r for r in document["archives"]}
    for path in paths:
        data = (root / path).read_bytes()
        named[path].update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    write_manifest(root / "manifest.json", document)


def _pack_again(root: Path, archive: str, *extra: tuple[str, bytes]) -> None:
    """Write an archive anew from the task folder, in another form, with further members."""
    label = f"{archive.split('-')[2]}-{'O' if archive.endswith('open.zip') else 'H'}01"
    with zipfile.ZipFile(root / archive, "w", zipfile.ZIP_DEFLATED) as opened:
        for path in sorted((root / label).iterdir()):
            opened.write(path, f"{label}/{path.name}")
        for name, data in extra:
            opened.writestr(name, data)


def _swap_ids(data: bytes) -> bytes:
    """Give the first two rows of a table each other's policy id."""
    header, first, second, *rest = gzip.decompress(data).split(b"\n")
    (a, x), (b, y) = first.split(b",", 1), second.split(b",", 1)
    assert a != b
    data = b"\n".join([header, b + b"," + x, a + b"," + y, *rest])
    return gzip.compress(data, mtime=0)  # the same bytes on every call


def test_a_true_directory_of_another_platform_agrees(copied: Path) -> None:
    """Other compressed bytes, the same content: no line in any mode."""
    paths = []
    for path in sorted(copied.rglob("*.csv.gz")):
        data = gzip.compress(gzip.decompress(path.read_bytes()), 1)
        assert data != path.read_bytes()
        path.write_bytes(data)
        paths.append(path.relative_to(copied).as_posix())
    archives = [path.name for path in sorted(copied.glob("*.zip"))]
    for name in archives:
        _pack_again(copied, name)
    _vouch(copied, *paths, *archives)
    assert verify(copied, suite=SUITE) == []
    assert verify(copied, suite=SUITE, mode="full", tasks=["L4T-O01"]) == []
    shutil.rmtree(copied / "L4-H01")  # its files come from the archive then
    assert verify(copied, suite=SUITE, tasks=["L4-H01"]) == []
    assert verify(copied / f"{SUITE}-L4-hidden.zip", suite=SUITE) == []


FORGED: dict[str, tuple[Any, list[str]]] = {
    "L0-H01/test_policies.csv.gz": (_swap_ids, ["exact policy_id"]),
    "L4-O01/test_labels.csv.gz": (_swap_ids, ["exact policy_id"]),
    "L4-H01/train_policies.csv.gz": (lambda data: b"junk", ["rows"]),
    "L4-H01/train_claims.csv.gz": (
        lambda data: gzip.compress(gzip.decompress(data).rsplit(b"\n", 2)[0] + b"\n"),
        ["rows"],
    ),
    "L0-H01/task.json": (
        lambda data: data.replace(b'"level": 0', b'"level": 1'),
        ["exact skeleton"],
    ),
    "L1-H01/task.json": (  # the layout stays: tables are read by it
        lambda data: data.replace(b"{", b'{"x": NaN,', 1),
        ["exact skeleton", "float floats"],
    ),
    "postcodes-2000.csv.gz": (
        lambda data: gzip.compress(gzip.decompress(data).replace(b",R01,", b",R02,", 1)),
        ["exact region"],
    ),
}


@pytest.mark.parametrize("path", FORGED)
def test_other_content_behind_true_digests_is_found(copied: Path, path: str) -> None:
    """The manifest agrees with the packaged one and with the files, but the files are not true."""
    change, kinds = FORGED[path]
    data = (copied / path).read_bytes()
    changed = change(data)
    assert changed != data
    (copied / path).write_bytes(changed)
    _vouch(copied, path)
    owner, _, _ = path.rpartition("/")
    if owner:  # the archive holds the changed file too: only its content is wrong
        cell, _, world = owner.partition("-")
        archive = f"{SUITE}-{cell}-{'open' if world.startswith('O') else 'hidden'}.zip"
        _pack_again(copied, archive)
        _vouch(copied, archive)
    name = path if owner else f"{SUITE}/{path}"
    lines = verify(copied, suite=SUITE)
    assert lines == [f"{name}: {kind}" for kind in kinds]
    # an explicit path is the caller's own choice of trust
    assert verify(copied, suite=SUITE, manifest=copied / "manifest.json") == []


@pytest.mark.filterwarnings("ignore:Duplicate name:UserWarning")
def test_other_content_in_an_archive_is_found(copied: Path) -> None:
    archive = f"{SUITE}-L0-hidden.zip"
    path = "L0-H01/test_policies.csv.gz"
    true = (copied / path).read_bytes()
    _pack_again(copied, archive, (path, true))  # twice: which one is read depends on the reader
    _vouch(copied, archive)
    assert verify(copied, suite=SUITE) == [f"{SUITE}/{archive}: rows"]
    assert verify(copied / archive, suite=SUITE) == [f"{SUITE}/{archive}: rows"]

    (copied / path).write_bytes(_swap_ids(true))
    _pack_again(copied, archive)
    (copied / path).write_bytes(true)  # the folder is true, the archive beside it is not
    _vouch(copied, archive)
    assert verify(copied, suite=SUITE) == [f"{SUITE}/{archive}: bytes"]

    (copied / path).write_bytes(_swap_ids(true))
    _vouch(copied, path)
    shutil.rmtree(copied / "L0-H01")
    found = [f"{path}: exact policy_id"]
    assert verify(copied, suite=SUITE) == found
    assert verify(copied / archive, suite=SUITE) == found
    (copied / archive).write_bytes(b"PK junk")
    _vouch(copied, archive)
    assert f"{SUITE}/{archive}: bytes" in verify(copied, suite=SUITE)


def test_files_that_the_packaged_manifest_knows_are_not_read_again(
    copied: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A download costs no more than its hashes: its SHA-256 are the packaged ones."""
    document = json.loads((copied / "manifest.json").read_text(encoding="utf-8"))
    manifest = check_manifest(document, SUITE, get_suite(SUITE))
    monkeypatch.setattr(manifest_module, "packaged_manifest", lambda suite: manifest)
    monkeypatch.setattr(manifest_module, "_table_differences", never)
    monkeypatch.setattr(manifest_module, "_archive_problem", never)
    assert verify(copied, suite=SUITE) == []
