"""``suite-2027.1`` (spec §14.4, §14.6.4, §14.13.6; package DATA).

The definition is a function of the rules of spec §14.4, written out here once
(`definition_document`), and so are the definitions of the practice suites. To write one again, from
the root of the repository::

    python -c "from tests.suite.test_suite_2027_1 import *; write_definition('suite-2027.1', 'DIR')"

The open half of the manifest is what ``insbench suite build --open --manifest-only`` writes. The
fast tests read the two JSON files, rebuild one task and try what must be refused; the test that
rebuilds all 48 open tasks is marked slow.

Two later commits change the package data and nothing in ``tests/`` (check M1 of
``tools/release_check.py``): "suite-2027.1 key commitment" and "suite-2027.1 manifest". Every test
here holds before and after both, or skips and says why.
"""

import dataclasses
import hashlib
import json
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest

from insbench import make_task
from insbench.cli import main
from insbench.config import KNOB_NAMES, resolve_knobs
from insbench.suite import (
    TaskSpec,
    get_suite,
    list_suites,
    open_task,
    verify,
)
from insbench.suite._build import build_suite
from insbench.suite._definition import definition_text
from insbench.suite._keys import PRACTICE_KEY, check_key, descriptor_sha256
from insbench.suite._manifest import (
    SHARED_FILES,
    compare_file,
    manifest_text,
    packaged_manifest,
    read_manifest,
)

from .test_build import TinyBuild, subset, tiny_build

ROOT: Final = Path(__file__).resolve().parents[2]
DATA: Final = ROOT / "insbench" / "suite" / "data"
SUITE: Final = "suite-2027.1"
CELLS: Final = (
    ("L0", 0, "random"),
    ("L1", 1, "random"),
    ("L2", 2, "random"),
    ("L3", 3, "random"),
    ("L4", 4, "random"),
    ("L4T", 4, "out_of_time"),
)
# suite -> n_policies, the first number of its open seeds (D-157), open and hidden worlds per cell
PLAN: Final = {
    SUITE: (200_000, 27_100_000, 8, 12),
    "suite-practice": (200_000, 27_900_000, 1, 1),
    "suite-tiny": (2_000, 27_950_000, 1, 1),
}
# The ranges of ``dgp_seed`` with a use of their own (D-157) besides the block of this suite.
RESERVED: Final = (
    (0, 199),
    (1000, 1019),
    (2000, 2019),
    (3000, 3019),
    (4000, 4019),
    (5000, 5019),
    (10_000, 10_999),
    (27_900_000, 27_949_999),
    (27_950_000, 27_999_999),
)
# The definition with ``key_commitment`` null, and the open half of the manifest without what a
# platform may change (`fixed_part`). Both are frozen: a change means another suite. The third value
# is the whole open-only manifest with ``key_commitment`` null: it also covers the float digests.
DEFINITION_SHA256: Final = "86c3370b3b75d0505780ea0c58540d1a27493a02f4211501018705b2f3336820"
OPEN_HALF_SHA256: Final = "612a7bdc8a8c9c1badad4bf7091c3c793937cb8be32afe4d19b167067ff975dc"
OPEN_ONLY_SHA256: Final = "0ae97ca5f031acd3fe20b360380518df8d8b5c9d6ee7dd78080ed4c78613fe18"


# --- the definition as a function of its rules ----------------------------------------------------


def definition_document(suite: str, key_commitment: str | None) -> dict[str, Any]:
    """Return ``definition.json`` of a suite from the rules of spec §14.4 and D-157."""
    n_policies, base, n_open, n_hidden = PLAN[suite]
    targets = ["frequency", "severity", "pure_premium"]
    streams = {"hidden": "hmac-sha256-v1", "open": "plain"}
    cells: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []
    for index, (cell, level, split) in enumerate(CELLS):
        cells.append(
            {
                "cell": cell,
                "index": index,
                "level": level,
                "n_hidden": n_hidden,
                "n_open": n_open,
                "overrides": {},
                "split": split,
            }
        )
        for w in range(1, n_open + 1):
            dgp_seed = base + 1000 * index + w
            tasks.append(
                {
                    "cell": cell,
                    "dgp_seed": dgp_seed,
                    "seed": dgp_seed + 500,
                    "task": f"{cell}-O{w:02d}",
                    "visibility": "open",
                    "world": f"O{w:02d}",
                }
            )
        for w in range(1, n_hidden + 1):
            spec = TaskSpec(
                suite=suite,
                task=f"{cell}-H{w:02d}",
                cell=cell,
                world=f"H{w:02d}",
                visibility="hidden",
                level=level,
                split_kind=split,
                test_size="0.2",
                n_policies=n_policies,
                overrides={},
                targets=tuple(targets),
                sample_streams=streams["hidden"],
                knob_names=KNOB_NAMES,
                build=1,
                generator="1.0.0",
                dgp_seed=None,
                seed=None,
                descriptor_sha256=None,
            )
            tasks.append(
                {
                    "cell": cell,
                    "descriptor_sha256": descriptor_sha256(spec.descriptor()),
                    "task": spec.task,
                    "visibility": "hidden",
                    "world": spec.world,
                }
            )
    return {
        "build": 1,
        "cells": cells,
        "generator": "1.0.0",
        "key_commitment": key_commitment,
        "knob_names": list(KNOB_NAMES),
        "n_policies": n_policies,
        "practice": suite != SUITE,
        "sample_streams": streams,
        "schema": "insbench.suite.definition/1",
        "suite": suite,
        "targets": targets,
        "tasks": tasks,
        "test_size": "0.2",
    }


def write_definition(suite: str, directory: str, key_commitment: str | None = None) -> Path:
    """Write ``<directory>/<suite>/definition.json`` from the rules and return its path."""
    path = Path(directory) / suite / "definition.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = definition_text(definition_document(suite, key_commitment))
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def committed(suite: str, name: str) -> dict[str, Any]:
    document: dict[str, Any] = json.loads((DATA / suite / name).read_text(encoding="utf-8"))
    return document


@pytest.mark.parametrize("suite", list(PLAN))
def test_the_committed_definition_is_the_document_of_the_rules(suite: str, tmp_path: Path) -> None:
    commitment = committed(suite, "definition.json")["key_commitment"]
    written = write_definition(suite, str(tmp_path), commitment).read_bytes()
    found = (DATA / suite / "definition.json").read_bytes()
    assert written == found.replace(b"\r\n", b"\n")  # git on Windows may check it out with CRLF


def test_the_definition_is_frozen() -> None:
    # The function above follows the presets of the running code; this value does not.
    document = {**committed(SUITE, "definition.json"), "key_commitment": None}
    assert hashlib.sha256(definition_text(document).encode("ascii")).hexdigest() == (
        DEFINITION_SHA256
    )


def test_the_composition() -> None:
    definition = get_suite()  # the default suite
    assert list_suites() == (SUITE, "suite-practice", "suite-tiny")
    assert (definition.suite, definition.practice) == (SUITE, False)
    assert (definition.n_policies, definition.test_size) == (200_000, "0.2")
    assert (definition.build, definition.generator) == (1, "1.0.0")
    assert definition.knob_names == KNOB_NAMES
    assert len(definition.knob_names) == 29
    assert definition.targets == ("frequency", "severity", "pure_premium")
    assert definition.cells == ("L0", "L1", "L2", "L3", "L4", "L4T")
    labels = [spec.task for spec in definition.tasks]
    assert (len(labels), len(set(labels))) == (120, 120)
    assert len(definition.select(visibility="open")) == 48
    assert len(definition.select(visibility="hidden")) == 72
    assert all(re.fullmatch(r"[A-Z][A-Z0-9]{0,7}-[OH][0-9]{2}", label) for label in labels)
    for cell, level, split in CELLS:
        specs = definition.select(cell=cell)
        worlds = [*(f"O{w:02d}" for w in range(1, 9)), *(f"H{w:02d}" for w in range(1, 13))]
        assert [spec.world for spec in specs] == worlds
        assert {(spec.level, spec.split_kind) for spec in specs} == {(level, split)}
        assert all(dict(spec.overrides) == {} for spec in specs)
        assert all(spec.knobs() == resolve_knobs(level).to_dict() for spec in specs)


def test_the_open_seeds() -> None:
    # The first and the last world of each cell, from the table of spec §14.4 (D-157). No world
    # raised a WorldError on 2026-12-22, so no task has a replacement.
    definition = get_suite(SUITE)
    table = {
        "L0": (27100001, 27100008, 27100501, 27100508),
        "L1": (27101001, 27101008, 27101501, 27101508),
        "L2": (27102001, 27102008, 27102501, 27102508),
        "L3": (27103001, 27103008, 27103501, 27103508),
        "L4": (27104001, 27104008, 27104501, 27104508),
        "L4T": (27105001, 27105008, 27105501, 27105508),
    }
    values: list[int] = []
    for cell, (first, last, seed_first, seed_last) in table.items():
        specs = definition.select(cell=cell, visibility="open")
        assert [spec.dgp_seed for spec in specs] == list(range(first, last + 1))
        assert [spec.seed for spec in specs] == list(range(seed_first, seed_last + 1))
        values += [*range(first, last + 1), *range(seed_first, seed_last + 1)]
    assert len(set(values)) == 96
    for low, high in RESERVED:
        assert not any(low <= value <= high for value in values)


def test_the_descriptors_without_the_code_of_the_suite() -> None:
    def sha256(value: object) -> str:
        text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(text.encode("ascii")).hexdigest()

    knobs = {level: sha256(resolve_knobs(level).to_dict()) for level in range(5)}
    assert knobs[2] == "438f2dc2541d35dc055d812a2022f0061ee422d380c41abfcd699870fefc4eee"
    found = {}
    for cell, level, split in CELLS:
        for w in range(1, 13):
            found[f"{cell}-H{w:02d}"] = sha256(
                {
                    "build": 1,
                    "generator": "1.0.0",
                    "knobs_sha256": knobs[level],
                    "level": level,
                    "n_policies": 200000,
                    "sample_streams": "hmac-sha256-v1",
                    "split": {"kind": split, "test_size": "0.2"},
                    "suite": "suite-2027.1",
                    "task": f"{cell}-H{w:02d}",
                }
            )
    recorded = {
        entry["task"]: entry["descriptor_sha256"]
        for entry in committed(SUITE, "definition.json")["tasks"]
        if entry["visibility"] == "hidden"
    }
    assert recorded == found
    assert len(set(found.values())) == 72


def test_a_hidden_task_shows_its_descriptor_only() -> None:
    for entry in committed(SUITE, "definition.json")["tasks"]:
        if entry["visibility"] == "hidden":
            assert set(entry) == {"cell", "descriptor_sha256", "task", "visibility", "world"}
    with pytest.raises(ValueError, match="is hidden") as caught:
        open_task("L2-H03")
    assert str(caught.value) == "task L2-H03 is hidden: its seeds are not published"


# --- the manifest ---------------------------------------------------------------------------------


def status() -> str:
    packaged = packaged_manifest(SUITE)
    assert packaged is not None
    return packaged.status


def needs_open_only() -> None:
    """Skip what holds only as long as the packaged manifest lists the open tasks alone."""
    if status() != "open-only":
        pytest.skip(f"the packaged manifest of {SUITE} is {status()}: its hidden half exists")


def open_only_document() -> dict[str, Any]:
    """Return the packaged manifest, reduced to what an open-only manifest holds."""
    document = committed(SUITE, "manifest.json")
    if document["status"] != "open-only":
        document.update(status="open-only", generator=None, archives=[], retired=None)
        document["tasks"] = [t for t in document["tasks"] if t["visibility"] == "open"]
        files = [*document["shared"], *(f for t in document["tasks"] for f in t["files"])]
        for record in files:
            record.update(bytes=None, sha256=None)
    return document


def fixed_part(document: dict[str, Any]) -> list[Any]:
    """Return what no platform and no later build may change in the open half of a manifest.

    Names, row counts and the exact digests. Left out are the size and the SHA-256 of a file, which
    depend on the zlib of the builder, and the values of the float digests, which may differ in the
    last bits: the slow test compares those with a tolerance (spec §14.6.3).
    """

    def digest(value: dict[str, Any]) -> list[Any]:
        return [value["kind"], value["n"], value.get("sha256", value.get("nan_sha256"))]

    files = [record for record in document["shared"] if "columns" in record]
    for entry in document["tasks"]:
        if entry["visibility"] == "open":
            files += entry["files"]
    return [
        [
            record["path"],
            record["rows"],
            [record["json"]["skeleton_sha256"], digest(record["json"]["floats"])]
            if "json" in record
            else [[column["name"], digest(column["digest"])] for column in record["columns"]],
        ]
        for record in files
    ]


def test_the_open_half_is_frozen() -> None:
    text = json.dumps(fixed_part(committed(SUITE, "manifest.json")), separators=(",", ":"))
    assert hashlib.sha256(text.encode("ascii")).hexdigest() == OPEN_HALF_SHA256


def test_the_open_only_manifest_changes_in_its_key_commitment_only() -> None:
    # The float digests too. The manifest of X+1 may differ from this one in their last bits; from
    # then on check M3 and the slow test compare them.
    needs_open_only()
    text = manifest_text({**committed(SUITE, "manifest.json"), "key_commitment": None})
    assert hashlib.sha256(text.encode("ascii")).hexdigest() == OPEN_ONLY_SHA256


def test_the_manifest_belongs_to_the_definition() -> None:
    definition, manifest = get_suite(SUITE), read_manifest(SUITE)  # checks the schema and the rules
    text = (DATA / SUITE / "manifest.json").read_text(encoding="utf-8")
    assert text == manifest_text(json.loads(text))  # written as build writes it
    # The commit "suite-2027.1 key commitment" changes both files: check M4 of release_check.py
    # compares the manifests of X and X+1.
    assert manifest.key_commitment == definition.key_commitment
    assert manifest.status in ("open-only", "complete", "retired")
    selected = definition.select(visibility="open" if manifest.status == "open-only" else None)
    assert manifest.tasks() == tuple(spec.task for spec in selected)
    for spec in selected:
        rows = {
            record["path"].partition("/")[2]: record["rows"]
            for record in manifest.task(spec.task)["files"]
        }
        assert rows["test_policies.csv.gz"] == manifest.n_test(spec.task) == 40_000
        copies = rows["train_policies.csv.gz"] - 160_000
        assert 1_400 < copies < 1_800 if spec.level == 4 else copies == 0
        if spec.visibility == "open":
            assert rows["test_labels.csv.gz"] == 40_000
            assert rows["truth.csv.gz"] == 200_000
            assert rows.get("clean_policies.csv.gz") == (200_000 if spec.level == 4 else None)


def test_the_postcode_table_is_that_of_the_practice_suite() -> None:
    name = SHARED_FILES[0]
    ours, practice = read_manifest(SUITE).file(name), read_manifest("suite-practice").file(name)
    assert ours["rows"] == 2000
    assert compare_file(SUITE, ours, practice) is None


def test_an_open_only_manifest_says_nothing_about_hidden_tasks() -> None:
    needs_open_only()
    document = committed(SUITE, "manifest.json")
    assert set(document) == {
        *("archives", "base_url", "generator", "key_commitment", "retired"),
        *("schema", "shared", "status", "suite", "tasks"),
    }
    assert (document["archives"], document["base_url"], document["retired"]) == ([], None, None)
    assert document["generator"] is None
    assert [record["path"] for record in document["shared"]] == list(SHARED_FILES)
    for entry in document["tasks"]:
        assert entry["visibility"] == "open"
        assert (entry["world_attempt"], entry["task_commitment"], entry["task_key"]) == (None,) * 3
    text = manifest_text(document)
    assert "hidden" not in text
    assert re.search(r"-H[0-9]", text) is None
    for spec in get_suite(SUITE).select(visibility="hidden"):
        assert str(spec.descriptor_sha256) not in text


def test_one_public_call_gives_the_recorded_task() -> None:
    # Digests written out here, and no function of insbench.suite but the reader (spec §14.6.3).
    manifest = read_manifest(SUITE)
    task = make_task(0, n_policies=200_000, dgp_seed=27100001, seed=27100501)
    train, test = task.split("random", 0.2)
    assert train.claims is not None

    def exact(values: Any) -> str:
        return hashlib.sha256(b"i64:" + np.asarray(values, dtype="<i8").tobytes()).hexdigest()

    for file, column, values in (
        ("train_policies", "policy_id", train.policy_id),
        ("train_policies", "driver_age", train.X["driver_age"]),
        ("train_policies", "claim_count", train.claim_count),
        ("test_policies", "policy_id", test.policy_id),
        ("test_labels", "claim_count", test.claim_count),
        ("train_claims", "policy_id", train.claims["policy_id"]),
    ):
        path = f"L0-O01/{file}.csv.gz"
        assert manifest.column(path, column)["sha256"] == exact(values), (file, column)
    amount = manifest.column("L0-O01/train_claims.csv.gz", "amount")
    assert math.isclose(math.fsum(train.claims["amount"]), amount["sum"], rel_tol=1e-10)
    truth = task.truth(task.data)["lambda_true"]
    recorded = manifest.column("L0-O01/truth.csv.gz", "lambda_true")
    assert math.isclose(math.fsum(truth), recorded["sum"], rel_tol=1e-10)


def test_the_first_open_task_is_rebuilt() -> None:
    assert verify(tasks=["L0-O01"], mode="regenerate") == []  # the default suite


@pytest.mark.slow
def test_every_open_task_is_rebuilt() -> None:
    labels = [spec.task for spec in get_suite(SUITE).select(visibility="open")]
    assert verify(suite=SUITE, tasks=labels, mode="regenerate") == []


# --- the later commits, with suite-tiny in the place of suite-2027.1 ------------------------------


def test_the_key_commitment_changes_one_field_of_each_file(tmp_path: Path) -> None:
    commitment = get_suite("suite-tiny").key_commitment
    before, after = (definition_document("suite-tiny", value) for value in (None, commitment))
    assert [key for key in after if before[key] != after[key]] == ["key_commitment"]
    small = subset(get_suite("suite-tiny"), ("L0",))
    early = build_suite(
        dataclasses.replace(small, key_commitment=None), tmp_path / "a", manifest_only=True
    )
    late = build_suite(small, tmp_path / "b", manifest_only=True)
    assert early is not None
    assert late is not None
    assert (early["key_commitment"], late["key_commitment"]) == (None, commitment)
    assert {**early, "key_commitment": commitment} == late


def test_the_hidden_build_keeps_the_open_half(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    tiny: TinyBuild = tiny_build(tmp_path_factory)  # a complete manifest
    cells = ("L0", "L4")
    document = build_suite(
        subset(get_suite("suite-tiny"), cells), tmp_path / "m", manifest_only=True
    )
    assert document is not None
    changed = {key for key in document if document[key] != tiny.document[key]}
    assert changed == {"archives", "generator", "shared", "status", "tasks"}
    later = {entry["task"]: entry for entry in tiny.document["tasks"]}
    for entry in document["tasks"]:
        other = later[entry["task"]]
        assert {key for key in entry if entry[key] != other[key]} == {"files"}
        for old, new in zip(entry["files"], other["files"], strict=True):
            assert {key for key in old if old[key] != new[key]} == {"bytes", "sha256"}
            assert old["bytes"] is old["sha256"] is None
    part = {**tiny.document, "tasks": [t for t in tiny.document["tasks"] if t["cell"] in cells]}
    assert fixed_part(document) == fixed_part(part)


# --- what needs a key or the hidden half is refused -----------------------------------------------

Run = Callable[..., tuple[int, str, str]]


@pytest.fixture
def run(capfd: pytest.CaptureFixture[str]) -> Run:
    """Run ``insbench suite ...`` and return the status, stdout and stderr; no output has a seed."""

    def command(*argv: object) -> tuple[int, str, str]:
        code = main(["suite", *map(str, argv)])
        out, err = capfd.readouterr()
        assert re.search(r"2710[0-5][05]0[0-9]", out + err) is None
        assert "Traceback" not in err
        return code, out, err

    return command


@pytest.fixture
def practice_key(tmp_path: Path) -> Path:
    path = tmp_path / "practice.key"
    path.write_text(PRACTICE_KEY.hex(), encoding="ascii")
    return path


def refused(result: tuple[int, str, str], fragment: str) -> None:
    code, out, err = result
    assert (code, out) == (2, "")
    assert err.count("\n") == 1, err
    assert fragment in err


def test_the_suite_is_listed(run: Run) -> None:
    code, out, _ = run("list", "--json")
    assert code == 0
    rows = {row["suite"]: row for row in json.loads(out)}
    # The step "Manifest status" of suite-hidden.yml reads this row: anything but "complete" ends
    # the verification with the line "manifest not complete".
    assert rows[SUITE] == {
        "suite": SUITE,
        "cells": [cell for cell, _, _ in CELLS],
        "open": 48,
        "hidden": 72,
        "practice": False,
        "manifest": status(),
    }
    code, out, _ = run("list")
    line = f"{SUITE}: cells L0 L1 L2 L3 L4 L4T, 48 open and 72 hidden tasks, manifest {status()}"
    assert out.splitlines()[0] == line
    code, out, _ = run("list", "--suite", SUITE)
    assert code == 0
    assert len(out.splitlines()) == 120
    assert out.splitlines()[-1] == (
        "L4T-H12: cell L4T, level 4, split out_of_time 0.2, hidden, overrides {}"
    )


def test_the_practice_key_is_refused(run: Run, practice_key: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=re.escape(f"the practice key is refused for {SUITE}")):
        check_key(PRACTICE_KEY, get_suite(SUITE))
    for selection in ("--hidden", "--all"):
        argv = ["build", selection, "--key-file", practice_key, "--out", tmp_path / "x"]
        refused(run(*argv), f"the practice key is refused for {SUITE}")
    assert not (tmp_path / "x").exists()


@pytest.mark.parametrize("place", ["packaged", "given"])
def test_an_open_only_manifest_refuses_what_needs_hidden_tasks(
    run: Run, practice_key: Path, tmp_path: Path, place: str
) -> None:
    out, entry = tmp_path / "out", tmp_path / "entry"
    entry.mkdir()
    folder = tmp_path / "open-only"
    folder.mkdir()
    (folder / "manifest.json").write_text(manifest_text(open_only_document()), encoding="utf-8")
    manifest = ["--manifest", folder / "manifest.json"]
    fetched = ["--suite-dir", folder]
    if place == "packaged":
        needs_open_only()
        manifest, fetched = [], []
    key = ["--key-file", practice_key]
    refused(
        run("fetch", "--out", out, *manifest),
        f"{SUITE} has no published files yet (status open-only)",
    )
    absent = f"task 'L0-H01' is not in the manifest of {SUITE} (status open-only)"
    refused(run("truth", "--out", out, "--tasks", "L0-H01", *key, *manifest), absent)
    refused(run("verify", "--tasks", "L0-H01", *key, *manifest), absent)
    refused(
        run("verify", "--hidden", *key, *manifest),
        f"the manifest of {SUITE} (status open-only) has no hidden task",
    )
    revealed = ["--suite", SUITE, "--confirm", SUITE, "--all-hidden"]
    refused(
        run("reveal", "--out", out, *revealed, *key, *manifest),
        f"the manifest of {SUITE} (status open-only) records no task commitment",
    )
    hint = "(status open-only), so no hidden task is known: pass --suite-dir DIR of the fetched"
    refused(run("check-submission", entry, *fetched), hint)
    refused(run("finalize", entry, "--licence", "CC0-1.0", *fetched), hint)
    refused(run("score", entry, "--out", out, "--part", "open", *fetched), hint)
    refused(run("score", entry, "--out", out, "--part", "hidden", *key, *fetched), hint)
    assert not out.exists()
    assert not any(entry.iterdir())


def test_an_open_only_manifest_records_no_bytes(run: Run, tmp_path: Path) -> None:
    text = manifest_text(open_only_document())
    (tmp_path / "manifest.json").write_text(text, encoding="utf-8")
    refused(
        run("verify", tmp_path),
        f"the manifest of {SUITE} records no file bytes; use --regenerate",
    )
