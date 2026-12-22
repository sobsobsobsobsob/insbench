"""Building suites: published frames, task.json, files, archives, refusals (spec §14.6; SUITE-A).

One build of ``suite-tiny`` (12 tasks of 2,000 policies, every file and archive, the public
practice key) is shared by this module, ``test_files.py`` and ``test_manifest.py`` through
`tiny_build`; it takes about 9 s on a laptop. The test of ``suite-practice`` against its
committed manifest is marked slow (``test_manifest.py``).
"""

import ast
import dataclasses
import gzip
import hashlib
import inspect
import json
import math
import os
import platform
import textwrap
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import insbench
import insbench.suite._build as build_module
from insbench import Dataset, WorldError
from insbench.config import COPY_ID_OFFSET, KNOB_NAMES, Knobs, resolve_knobs
from insbench.portfolio import feature_dag
from insbench.suite import get_suite
from insbench.suite._build import (
    BuiltTask,
    build_refusals,
    build_suite,
    build_task,
    open_task,
    published_frames,
    scoring_table,
    task_document,
    task_payloads,
)
from insbench.suite._build import (
    _publish_check as publish_check,
)
from insbench.suite._build import (
    _publish_claims as publish_claims,
)
from insbench.suite._build import (
    _publish_ids as publish_ids,
)
from insbench.suite._build import (
    _publish_policies as publish_policies,
)
from insbench.suite._definition import SuiteDefinition
from insbench.suite._files import read_csv_gz
from insbench.suite._keys import (
    MAX_WORLD_ATTEMPTS,
    PRACTICE_KEY,
    descriptor_sha256,
    generate_key,
    key_commitment,
    sample_seed,
    task_key,
    world_seed,
)
from insbench.suite._manifest import FILE_ORDER, SuiteMismatch, check_manifest, manifest_text
from insbench.suite._truth import TRUTH_FIELDS
from insbench.task import _corruption_description

SUITE = "suite-tiny"
HIDDEN_FILES = ["task.json", "train_policies.csv.gz", "train_claims.csv.gz", "test_policies.csv.gz"]
OPEN_FILES = [
    *HIDDEN_FILES,
    "test_labels.csv.gz",
    "test_claims.csv.gz",
    "truth.csv.gz",
    "card.json",
]
DEFECT_CELLS = ("L4", "L4T")
LABELS = [spec.task for spec in get_suite(SUITE).tasks]
HIDDEN = [spec.task for spec in get_suite(SUITE).select(visibility="hidden")]
# The dtypes of spec §14.6.1; the four integer features become float64 where values are missing.
INTEGERS = {"policy_id", "claim_id", "claim_count", "driver_age"}
INTEGERS_WITH_GAPS = {"licence_years", "bonus_malus", "vehicle_age", "vehicle_power"}
CATEGORIES = {"vehicle_brand", "fuel", "region", "area", "vehicle_model", "postcode"}
FLOATS = {"density", "exposure", "amount", "lambda_true", "mu_true", "pp_true"}
FLOATS |= {f"aux_{i:02d}" for i in range(1, 11)}
DATES = {"start_date", "claim_date"}
TASK_JSON_KEYS = {
    "build",
    "categories",
    "cell",
    "columns",
    "corruption",
    "data_license",
    "descriptor_sha256",
    "dgp_seed",
    "disclaimer",
    "feature_dag",
    "generator",
    "ids",
    "insbench_version",
    "knob_names",
    "knobs",
    "knobs_sha256",
    "level",
    "n_policies",
    "numpy_version",
    "sample_streams",
    "schema",
    "seed",
    "split",
    "suite",
    "targets",
    "task",
    "test",
    "train",
    "visibility",
    "world",
    "world_attempt",
}


# --- the shared build of suite-tiny --------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TinyBuild:
    """``build_suite(suite-tiny, selection="all", key=PRACTICE_KEY, archives=True)``."""

    root: Path
    document: dict[str, Any]
    built: dict[str, BuiltTask]


_BUILDS: dict[str, TinyBuild] = {}


def tiny_build(factory: pytest.TempPathFactory) -> TinyBuild:
    """Return the session's build of suite-tiny, built on first use (about 9 s)."""
    session = str(factory.getbasetemp())
    if session not in _BUILDS:
        root = factory.mktemp("suite-tiny")
        built: dict[str, BuiltTask] = {}
        document = build_suite(
            get_suite(SUITE),
            root,
            selection="all",
            key=PRACTICE_KEY,
            archives=True,
            on_task=lambda task: built.setdefault(task.spec.task, task),
        )
        assert document is not None
        _BUILDS.clear()
        _BUILDS[session] = TinyBuild(root, document, built)
    return _BUILDS[session]


def read_table(root: Path, label: str, stem: str) -> pd.DataFrame:
    """Read ``<root>/<label>/<stem>.csv.gz`` with the dtypes of its task.json."""
    document = json.loads((root / label / "task.json").read_text(encoding="utf-8"))
    return read_csv_gz(
        root / label / f"{stem}.csv.gz", document["columns"][stem], document["categories"]
    )


def subset(definition: SuiteDefinition, cells: tuple[str, ...]) -> SuiteDefinition:
    """The definition restricted to some cells (a smaller suite for the slower checks)."""
    return dataclasses.replace(
        definition,
        cells=cells,
        tasks=tuple(spec for spec in definition.tasks if spec.cell in cells),
    )


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> TinyBuild:
    return tiny_build(tmp_path_factory)


# --- layout ----------------------------------------------------------------------------------


def test_layout_of_a_built_suite(tiny: TinyBuild) -> None:
    definition = get_suite(SUITE)
    groups = [(cell, visibility) for cell in definition.cells for visibility in ("open", "hidden")]
    archives = [f"{SUITE}-{cell}-{visibility}.zip" for cell, visibility in groups]
    expected = {"manifest.json", "postcodes-2000.csv.gz", "README.txt", *archives}
    expected |= {spec.task for spec in definition.tasks}
    assert {item.name for item in tiny.root.iterdir()} == expected
    for spec in definition.tasks:
        files = HIDDEN_FILES if spec.visibility == "hidden" else list(OPEN_FILES)
        if spec.visibility == "open" and spec.cell in DEFECT_CELLS:
            files.insert(files.index("card.json"), "clean_policies.csv.gz")
        assert sorted(item.name for item in (tiny.root / spec.task).iterdir()) == sorted(files)
        entry = next(e for e in tiny.document["tasks"] if e["task"] == spec.task)
        assert [record["path"] for record in entry["files"]] == [f"{spec.task}/{f}" for f in files]
        assert files == [name for name in FILE_ORDER if name in files]
    assert [record["name"] for record in tiny.document["archives"]] == archives
    for record in tiny.document["archives"]:
        with zipfile.ZipFile(tiny.root / record["name"]) as archive:
            names = archive.namelist()
            assert names == sorted(names)
            assert {name.partition("/")[0] for name in names} == set(record["tasks"])
            for info in archive.infolist():
                assert info.compress_type == zipfile.ZIP_STORED
                assert info.date_time == (1980, 1, 1, 0, 0, 0)
                assert archive.read(info) == (tiny.root / info.filename).read_bytes()
    text = (tiny.root / "manifest.json").read_text(encoding="utf-8")
    assert text == manifest_text(tiny.document)
    manifest = check_manifest(json.loads(text), SUITE, definition)
    assert manifest.status == "complete"
    assert (tiny.root / "README.txt").read_text(encoding="utf-8").count(SUITE) >= 1


def test_writing_twice_gives_identical_files_and_archives(
    tiny: TinyBuild, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    smaller = subset(get_suite(SUITE), ("L0", "L4T"))
    document = build_suite(smaller, tmp_path, selection="all", key=PRACTICE_KEY, archives=True)
    assert document is not None
    written = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*") if path.is_file())
    assert len(written) == 1 + 2 + 4 + (4 + 8 + 4 + 9)  # manifest, shared, archives, tasks
    for relative in written:
        if relative.name != "manifest.json":
            assert (tmp_path / relative).read_bytes() == (tiny.root / relative).read_bytes()
    first = {entry["task"]: entry for entry in tiny.document["tasks"]}
    for entry in document["tasks"]:
        assert entry == first[entry["task"]]
    check_manifest(document, SUITE, smaller)
    assert capsys.readouterr() == ("", "")  # the library prints nothing


def test_the_build_is_all_or_nothing(tmp_path: Path) -> None:
    smaller = subset(get_suite(SUITE), ("L0",))
    out = tmp_path / "new"

    def fail(task: BuiltTask) -> None:
        raise KeyboardInterrupt  # any failure, even an interrupt, removes what was written

    with pytest.raises(KeyboardInterrupt):
        build_suite(smaller, out, on_task=fail)
    assert not out.exists()
    out.mkdir()
    (out / "notes.txt").write_text("kept")
    with pytest.raises(KeyboardInterrupt):
        build_suite(smaller, out, on_task=fail)
    assert [item.name for item in out.iterdir()] == ["notes.txt"]


def test_a_failed_rename_restores_every_replaced_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    smaller = subset(get_suite(SUITE), ("L0",))
    build_suite(smaller, tmp_path)
    for name in ("L0-O01/task.json", "README.txt", "manifest.json", "postcodes-2000.csv.gz"):
        (tmp_path / name).write_text(f"old {name}")
    (tmp_path / "README.txt").unlink()  # one target is new
    before = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    rename = os.replace

    def failing(source: Any, destination: Any) -> None:
        # the last entry in name order: the others are in place when it fails
        if Path(destination) == tmp_path / "postcodes-2000.csv.gz" and ".replaced" not in str(
            source
        ):
            raise OSError("no space")
        rename(source, destination)

    monkeypatch.setattr(build_module.os, "replace", failing)
    with pytest.raises(OSError, match="no space"):
        build_suite(smaller, tmp_path, overwrite=True)
    after = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    assert after == before


def test_existing_targets_need_overwrite(tmp_path: Path) -> None:
    smaller = subset(get_suite(SUITE), ("L0",))
    build_suite(smaller, tmp_path)
    before = (tmp_path / "L0-O01" / "train_policies.csv.gz").read_bytes()
    with pytest.raises(FileExistsError, match="target"):
        build_suite(smaller, tmp_path)
    build_suite(smaller, tmp_path, overwrite=True)
    assert (tmp_path / "L0-O01" / "train_policies.csv.gz").read_bytes() == before
    assert sorted(item.name for item in tmp_path.iterdir()) == [
        "L0-O01",
        "README.txt",
        "manifest.json",
        "postcodes-2000.csv.gz",
    ]


def test_manifest_only_and_partial_selections(tmp_path: Path) -> None:
    smaller = subset(get_suite(SUITE), ("L0",))
    document = build_suite(smaller, tmp_path / "m", manifest_only=True)
    assert document is not None
    assert [item.name for item in (tmp_path / "m").iterdir()] == ["manifest.json"]
    assert document["status"] == "open-only"
    assert document["generator"] is None
    assert [entry["task"] for entry in document["tasks"]] == ["L0-O01"]
    for record in [*document["shared"], *document["tasks"][0]["files"]]:
        assert record["bytes"] is None
        assert record["sha256"] is None
    check_manifest(document, SUITE, smaller)
    hidden = build_suite(smaller, tmp_path / "h", selection="hidden", key=PRACTICE_KEY)
    assert hidden is None
    assert not (tmp_path / "h" / "manifest.json").exists()
    assert (tmp_path / "h" / "L0-H01" / "task.json").is_file()
    assert build_suite(smaller, tmp_path / "t", tasks=["L0-O01"]) is None


def test_the_manifest_records_the_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    smaller = subset(get_suite(SUITE), ("L0",))
    lock = tmp_path / "lock.txt"
    lock.write_bytes(b"numpy==2.5.3\n")
    url = "https://example.invalid/suite/"
    document = build_suite(smaller, tmp_path / "a", base_url=url, commit="0" * 40, lock=lock)
    assert document is not None
    assert document["base_url"] == url
    assert document["generator"] == {
        "commit": "0" * 40,
        "insbench_version": insbench.__version__,
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "numpy_version": np.__version__,
        "platform": f"{platform.system()}-{platform.machine()}",
        "python": platform.python_version(),
    }
    for variable, commit in (("f" * 40, "f" * 40), (None, None)):  # GITHUB_SHA, else null
        if variable is None:
            monkeypatch.delenv("GITHUB_SHA", raising=False)
        else:
            monkeypatch.setenv("GITHUB_SHA", variable)
        again = build_suite(smaller, tmp_path / f"b{commit}")
        assert again is not None
        assert again["generator"]["commit"] == commit
        assert again["generator"]["lock_sha256"] is None
        assert again["base_url"] is None


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"key": PRACTICE_KEY}, "an open build takes no key"),
        ({"selection": "hidden"}, "needs the key"),
        ({"selection": "all"}, "needs the key"),
        ({"selection": "some"}, "selection must be one of"),
        ({"manifest_only": True, "archives": True}, "manifest_only goes with"),
        ({"manifest_only": True, "selection": "all", "key": PRACTICE_KEY}, "manifest_only goes"),
        ({"tasks": ["L0-O01"], "archives": True}, "whole groups only"),
        ({"tasks": ["L0-H01"]}, "not in the selection 'open'"),
        ({"tasks": ["L0-O02"]}, "unknown task 'L0-O02' in suite-tiny"),
        ({"selection": "all", "key": bytes(32)}, "only the public practice key"),
    ],
)
def test_build_suite_checks_its_arguments_first(
    tmp_path: Path, arguments: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_suite(get_suite(SUITE), tmp_path / "out", **arguments)
    assert not (tmp_path / "out").exists()


# --- refusals of D-164 ---------------------------------------------------------------------------


def real_suite(key: bytes, *, generator: str | None = None) -> SuiteDefinition:
    """A non-practice copy of the L0 cell of suite-tiny, committed to `key`."""
    tiny = subset(get_suite(SUITE), ("L0",))
    version = insbench.__version__ if generator is None else generator
    specs = []
    for spec in tiny.tasks:
        changed = dataclasses.replace(
            spec, suite="suite-test", generator=version, descriptor_sha256=None
        )
        if changed.visibility == "hidden":
            changed = dataclasses.replace(
                changed, descriptor_sha256=descriptor_sha256(changed.descriptor())
            )
        specs.append(changed)
    return dataclasses.replace(
        tiny,
        suite="suite-test",
        practice=False,
        generator=version,
        key_commitment=key_commitment(key, "suite-test"),
        tasks=tuple(specs),
    )


def test_a_hidden_build_is_refused_once_the_manifest_is_complete(tmp_path: Path) -> None:
    key = generate_key()  # ephemeral, never stored
    definition = real_suite(key)
    for status in ("complete", "retired"):
        for selection in ("hidden", "all"):
            with pytest.raises(ValueError, match="a hidden build is refused") as caught:
                build_suite(
                    definition, tmp_path, selection=selection, key=key, packaged_status=status
                )
            assert str(caught.value) == f"suite-test is {status}: a hidden build is refused"
    build_suite(definition, tmp_path, packaged_status="complete")  # an open build is not
    assert (tmp_path / "L0-O01" / "task.json").is_file()


def test_the_refusal_reads_the_packaged_manifest_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = generate_key()
    definition = real_suite(key)

    class Complete:
        status = "complete"

    monkeypatch.setattr(build_module, "packaged_manifest", lambda suite: Complete())
    with pytest.raises(ValueError, match="suite-test is complete: a hidden build is refused"):
        build_suite(definition, tmp_path, selection="hidden", key=key)

    def broken(suite: str) -> None:
        raise ValueError(f"manifest of {suite}: not valid JSON")

    monkeypatch.setattr(build_module, "packaged_manifest", broken)
    with pytest.raises(ValueError, match="manifest of suite-test: not valid JSON"):
        build_suite(definition, tmp_path, selection="hidden", key=key)
    assert not any(tmp_path.iterdir())


def test_a_build_needs_the_key_of_the_commitment(tmp_path: Path) -> None:
    definition = real_suite(generate_key())
    with pytest.raises(ValueError, match="does not match the key commitment of suite-test"):
        build_suite(definition, tmp_path, selection="hidden", key=generate_key())
    with pytest.raises(ValueError, match="the practice key is refused for suite-test"):
        build_suite(definition, tmp_path, selection="hidden", key=PRACTICE_KEY)
    assert not any(tmp_path.iterdir())


def test_a_build_needs_the_generator_version_of_the_definition(tmp_path: Path) -> None:
    key = generate_key()
    definition = real_suite(key, generator="9.9.9")
    with pytest.raises(ValueError, match="only, running") as caught:
        build_suite(definition, tmp_path, selection="hidden", key=key)
    assert str(caught.value) == (
        f"suite-test is built by insbench 9.9.9 only, running {insbench.__version__}"
    )
    with pytest.raises(ValueError, match="only, running") as caught:
        build_suite(definition, tmp_path)  # an open build writes files too
    assert str(caught.value) == (
        f"suite-test is built by insbench 9.9.9 only, running {insbench.__version__}"
    )
    assert not any(tmp_path.iterdir())
    # --manifest-only writes no task file: it is not refused
    build_suite(definition, tmp_path / "m", manifest_only=True)
    # practice suites are exempt from every refusal
    build_refusals(
        get_suite(SUITE),
        selection="all",
        writes_files=True,
        packaged_status="complete",
        running_version="0.0.0",
    )


# --- build_task --------------------------------------------------------------------------------


def test_build_task_rules(tiny: TinyBuild) -> None:
    definition = get_suite(SUITE)
    open_spec, hidden_spec = definition.task("L0-O01"), definition.task("L0-H01")
    with pytest.raises(ValueError, match="is open: it takes no key"):
        build_task(open_spec, key=PRACTICE_KEY)
    with pytest.raises(ValueError, match="is open: it takes no key"):
        build_task(open_spec, world_attempt=0)
    with pytest.raises(ValueError, match="exactly one of key and task_key"):
        build_task(hidden_spec)
    secret = task_key(PRACTICE_KEY, hidden_spec)
    with pytest.raises(ValueError, match="exactly one of key and task_key"):
        build_task(hidden_spec, key=PRACTICE_KEY, task_key=secret)
    for bad in (-1, MAX_WORLD_ATTEMPTS, True):
        with pytest.raises(ValueError, match=r"world_attempt must be in 0\.\.15"):
            build_task(hidden_spec, key=PRACTICE_KEY, world_attempt=bad)
    other = subset(definition, ("L1",))
    with pytest.raises(ValueError, match="is not a task of suite-tiny"):
        build_task(hidden_spec, key=PRACTICE_KEY, definition=other)
    shared = tiny.built["L0-H01"]
    again = build_task(hidden_spec, task_key=secret, world_attempt=shared.world_attempt)
    assert again.world_attempt == shared.world_attempt == 0
    assert again.task_commitment == shared.task_commitment
    assert again.task.seed == shared.task.seed
    assert again.train == shared.train
    assert again.test == shared.test
    assert np.array_equal(again.published_id, shared.published_id)  # type: ignore[arg-type]
    # the recorded world: dgp_seed of attempt 0, sample seed of the task key
    assert shared.task.dgp_seed == world_seed(secret, 0)
    assert int(shared.task.seed) == sample_seed(secret)
    assert type(shared.task.seed) is not int  # a KeyedSeed
    assert repr(shared) == "BuiltTask(suite-tiny L0-H01)"  # no seed in a log or a traceback


def never(*args: object, **kwargs: object) -> Any:
    """Stand in for `make_task` where no world may be generated."""
    raise AssertionError("a world was generated")


def moved(label: str, **changes: Any) -> SuiteDefinition:
    """suite-tiny with one changed task under the descriptor hash that was recorded for it."""
    tiny = get_suite(SUITE)
    return dataclasses.replace(
        tiny,
        tasks=tuple(
            dataclasses.replace(spec, **changes) if spec.task == label else spec
            for spec in tiny.tasks
        ),
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"overrides": {"frailty_var": 0.25}},  # a preset that moved
        {"descriptor_sha256": "0" * 64},
        {"descriptor_sha256": None},
        {"knob_names": ("no_such_knob",)},
    ],
    ids=["override", "hash", "no-hash", "knob-name"],
)
def test_a_build_checks_the_descriptor_before_it_generates(
    monkeypatch: pytest.MonkeyPatch, changes: dict[str, Any]
) -> None:
    # spec §14.5.2: before T is used; on the first hidden build no manifest could catch it
    monkeypatch.setattr(build_module, "make_task", never)
    definition = moved("L0-H01", **changes)
    spec = definition.task("L0-H01")
    secret = task_key(PRACTICE_KEY, get_suite(SUITE).task("L0-H01"))
    for arguments in ({"key": PRACTICE_KEY, "definition": definition}, {"task_key": secret}):
        with pytest.raises(SuiteMismatch) as caught:
            build_task(spec, **arguments)  # type: ignore[arg-type]
        assert str(caught.value) == "L0-H01: descriptor"


def test_open_task_checks_the_descriptor_before_it_generates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(build_module, "make_task", never)
    for changes in (
        {"knob_names": ("no_such_knob",)},
        # a knob outside the recorded names moved
        {"knob_names": KNOB_NAMES[:-1], "overrides": {KNOB_NAMES[-1]: 0.2}},
    ):
        definition = moved("L0-O01", **changes)
        monkeypatch.setattr(build_module, "get_suite", lambda suite, d=definition: d)
        with pytest.raises(SuiteMismatch) as caught:
            open_task("L0-O01", suite=SUITE)
        assert str(caught.value) == "L0-O01: descriptor"


def test_a_recorded_commitment_is_checked_before_anything_is_generated(
    monkeypatch: pytest.MonkeyPatch, tiny: TinyBuild
) -> None:
    spec = get_suite(SUITE).task("L0-H01")
    recorded = tiny.built["L0-H01"].task_commitment
    monkeypatch.setattr(build_module, "make_task", never)
    wrong = task_key(PRACTICE_KEY, get_suite(SUITE).task("L1-H01"))  # the key of another task
    for arguments in (
        {"task_key": wrong, "commitment": recorded},
        {"key": PRACTICE_KEY, "commitment": "0" * 64},
    ):
        with pytest.raises(SuiteMismatch) as caught:
            build_task(spec, world_attempt=0, **arguments)  # type: ignore[arg-type]
        assert str(caught.value) == "L0-H01: descriptor"
    with pytest.raises(ValueError, match="is open: it takes no key"):
        build_task(get_suite(SUITE).task("L0-O01"), commitment=recorded)


def _raising_worlds(attempts: int, calls: list[int]) -> Callable[..., Any]:
    """``make_task`` whose first `attempts` calls raise WorldError with the seed in its text."""
    real = build_module.make_task

    def make(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs["dgp_seed"])
        if len(calls) <= attempts:
            raise WorldError(f"world {kwargs['dgp_seed']} cannot be built")
        return real(*args, **kwargs)

    return make


def test_the_first_world_that_builds_is_taken(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = get_suite(SUITE).task("L0-H01")
    secret = task_key(PRACTICE_KEY, spec)
    calls: list[int] = []
    monkeypatch.setattr(build_module, "make_task", _raising_worlds(2, calls))
    built = build_task(spec, key=PRACTICE_KEY)
    assert built.world_attempt == 2
    assert calls == [world_seed(secret, a) for a in (0, 1, 2)]
    assert built.task.dgp_seed == world_seed(secret, 2)
    assert int(built.task.seed) == sample_seed(secret)  # the sample seed ignores the attempt


def test_no_world_in_16_attempts_and_a_recorded_attempt_that_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = get_suite(SUITE).task("L0-H01")
    calls: list[int] = []
    monkeypatch.setattr(build_module, "make_task", _raising_worlds(100, calls))
    with pytest.raises(RuntimeError) as failed:
        build_task(spec, key=PRACTICE_KEY)
    assert str(failed.value) == "task L0-H01: no world builds in 16 attempts"
    assert len(calls) == len(set(calls)) == MAX_WORLD_ATTEMPTS
    calls.clear()
    with pytest.raises(SuiteMismatch) as mismatch:  # a recorded attempt is never searched past
        build_task(spec, key=PRACTICE_KEY, world_attempt=3)
    assert str(mismatch.value) == "L0-H01: descriptor"
    assert mismatch.value.__context__ is None  # the WorldError names the world seed
    assert failed.value.__context__ is None
    assert calls == [world_seed(task_key(PRACTICE_KEY, spec), 3)]


@pytest.mark.parametrize(
    "stage", ["published_frames", "task_document", "csv_gz_bytes", "csv_entry", "json_entry"]
)
def test_a_failure_after_generation_reports_only_the_label_and_the_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    smaller = subset(get_suite(SUITE), ("L0",))

    def failing(*args: object, **kwargs: object) -> None:
        raise ValueError("the hidden dgp_seed is 123")

    if stage in ("csv_gz_bytes", "csv_entry"):  # the postcode table passes through them as well
        shared = build_module.shared_payloads(SUITE)
        monkeypatch.setattr(build_module, "shared_payloads", lambda suite: shared)
    monkeypatch.setattr(build_module, stage, failing)
    with pytest.raises(RuntimeError) as caught:
        build_suite(smaller, tmp_path / "out", selection="hidden", key=PRACTICE_KEY)
    assert str(caught.value) == "task L0-H01: ValueError"
    assert caught.value.__context__ is None
    assert not (tmp_path / "out").exists()
    with pytest.raises(ValueError, match="123"):  # an open task has nothing to hide
        build_suite(smaller, tmp_path / "out")


def test_a_cell_may_override_a_knob_of_its_level() -> None:
    # spec §14.4.1; no cell of a packaged suite has an override (D-217)
    tiny = get_suite(SUITE)
    changes = {"severity_family": "lognormal", "frailty_var": 0.25}
    spec = dataclasses.replace(tiny.task("L2-H01"), overrides=changes, descriptor_sha256=None)
    spec = dataclasses.replace(spec, descriptor_sha256=descriptor_sha256(spec.descriptor()))
    assert spec.descriptor_sha256 != tiny.task("L2-H01").descriptor_sha256
    definition = dataclasses.replace(tiny, tasks=(spec,))
    built = build_task(spec, key=PRACTICE_KEY, definition=definition)
    preset = resolve_knobs(2).to_dict()
    assert built.task.knobs == {**preset, **changes}
    assert all(preset[name] != value for name, value in changes.items())
    document = task_payloads(built)["task.json"]
    assert {name: document["knobs"][name] for name in changes} == changes
    assert document["knob_names"] == list(KNOB_NAMES)
    assert document["knobs"] == json.loads(json.dumps(built.task.knobs))
    assert document["descriptor_sha256"] == spec.descriptor_sha256


# --- published frames (interface C3) -------------------------------------------------------------


@pytest.mark.parametrize("label", LABELS)
def test_the_files_of_every_task(tiny: TinyBuild, label: str) -> None:
    """Columns, dtypes, ids, copies and claims of every task, read back from its files."""
    spec, built = get_suite(SUITE).task(label), tiny.built[label]
    hidden = spec.visibility == "hidden"
    document = json.loads((tiny.root / label / "task.json").read_text(encoding="utf-8"))
    frames = {stem: read_table(tiny.root, label, stem) for stem in document["columns"]}
    features = [str(name) for name in built.train.X.columns]
    claim_columns = ["policy_id", "claim_id", "amount", "claim_date"]
    expected = {
        "train_policies": ["policy_id", *features, "exposure", "claim_count", "start_date"],
        "train_claims": claim_columns,
        "test_policies": ["policy_id", *features, "exposure", "start_date"],
    }
    if not hidden:
        expected["test_labels"] = ["policy_id", "claim_count"]
        expected["test_claims"] = claim_columns
        truth_columns = ["policy_id", "part", "exposure", "lambda_true", "mu_true", "pp_true"]
        expected["truth"] = truth_columns
        if spec.cell in DEFECT_CELLS:
            expected["clean_policies"] = expected["train_policies"]
    assert {stem: list(frame.columns) for stem, frame in frames.items()} == expected
    for stem, frame in frames.items():
        gaps = spec.level == 4 and stem in ("train_policies", "test_policies")
        for name in frame.columns:
            if name in INTEGERS_WITH_GAPS:
                kind = "float64" if gaps else "int64"
            elif name in INTEGERS:
                kind = "int64"
            elif name in CATEGORIES:
                kind = "category"
            elif name in FLOATS:
                kind = "float64"
            elif name in DATES:
                kind = "datetime64[s]"
            else:
                assert name == "part"
                kind = "str"
            assert _kind(frame[name]) == kind, (stem, name)
    # ids: one row per policy over the two parts, a copy right after its original
    ids = frames["train_policies"]["policy_id"].to_numpy()
    test_ids = frames["test_policies"]["policy_id"].to_numpy()
    originals = ids[ids < COPY_ID_OFFSET]
    copies = np.flatnonzero(ids >= COPY_ID_OFFSET)
    n = spec.n_policies
    assert np.array_equal(np.sort(np.concatenate([originals, test_ids])), np.arange(1, n + 1))
    assert np.array_equal(ids[copies - 1], ids[copies] - COPY_ID_OFFSET)
    assert (copies.size > 0) == (spec.level == 4)
    assert np.all(np.diff(originals) > 0)
    assert np.all(np.diff(test_ids) > 0)
    # claims: per policy as many as claim_count (a copy repeats the count of its original)
    parts = [(frames["train_policies"], frames["train_claims"])]
    if not hidden:
        assert np.array_equal(frames["test_labels"]["policy_id"], test_ids)
        parts.append((frames["test_labels"], frames["test_claims"]))
    for policies, claims in parts:
        per_policy = claims.groupby("policy_id").size()
        counts = policies.set_index("policy_id")["claim_count"]
        positive = counts[counts > 0].sort_index()
        assert np.array_equal(per_policy.index, positive.index)
        assert np.array_equal(per_policy, positive)
        if hidden:
            assert np.array_equal(claims["claim_id"], np.arange(1, len(claims) + 1))


@pytest.mark.parametrize("label", LABELS)
def test_the_scoring_table_has_the_rows_of_test_policies(tiny: TinyBuild, label: str) -> None:
    built = tiny.built[label]
    table = scoring_table(built.task, built.test, built.published_id)
    test_policies = read_table(tiny.root, label, "test_policies")
    assert np.array_equal(table.policy_id, test_policies["policy_id"])
    # the clean exposure is the recorded one except for some level-4 records
    differs = np.count_nonzero(table.exposure != test_policies["exposure"].to_numpy())
    assert (differs > 0) == (built.spec.level == 4)
    if built.spec.visibility == "open":
        truth = read_table(tiny.root, label, "truth")
        truth = truth[truth["part"] == "test"]
        for name in TRUTH_FIELDS:
            assert np.array_equal(getattr(table, name), truth[name])


def test_open_frames_keep_generator_ids_and_order(tiny: TinyBuild) -> None:
    built = tiny.built["L4-O01"]
    frames = published_frames(built.train, built.test, None, visibility="open")
    assert list(frames) == [
        "train_policies",
        "train_claims",
        "test_policies",
        "test_labels",
        "test_claims",
    ]
    assert frames["train_policies"].equals(built.train.to_frame())
    assert frames["train_claims"].equals(built.train.claims)
    assert "claim_count" not in frames["test_policies"].columns
    expected_test = built.test.to_frame().drop(columns=["claim_count"])
    assert frames["test_policies"].equals(expected_test)
    assert np.array_equal(frames["test_labels"]["claim_count"], built.test.claim_count)  # type: ignore[arg-type]
    for frame in frames.values():
        assert isinstance(frame.index, pd.RangeIndex)
        assert frame.index.start == 0


def _back(published_id: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Map published record ids back to generator record ids."""
    inverse = np.empty(published_id.size + 1, dtype=np.int64)
    inverse[published_id] = np.arange(1, published_id.size + 1)

    def back(ids: np.ndarray) -> np.ndarray:
        copy = ids >= COPY_ID_OFFSET
        policy = np.where(copy, ids - COPY_ID_OFFSET, ids)
        return np.where(copy, inverse[policy] + COPY_ID_OFFSET, inverse[policy])

    return back


@pytest.mark.parametrize("label", HIDDEN)
def test_relabelled_frames_map_back_exactly(tiny: TinyBuild, label: str) -> None:
    built = tiny.built[label]
    assert built.published_id is not None
    frames = published_frames(built.train, built.test, built.published_id, visibility="hidden")
    assert list(frames) == ["train_policies", "train_claims", "test_policies"]
    back = _back(built.published_id)
    for stem, part in (("train_policies", built.train), ("test_policies", built.test)):
        frame = frames[stem]
        ids = frame["policy_id"].to_numpy()
        policy = np.where(ids >= COPY_ID_OFFSET, ids - COPY_ID_OFFSET, ids)
        # ascending published id, a copy right after its original
        assert np.all(np.diff(policy) >= 0)
        copies = np.flatnonzero(ids >= COPY_ID_OFFSET)
        assert np.array_equal(ids[copies - 1], policy[copies])
        native = part.to_frame()
        if stem == "test_policies":
            native = native.drop(columns=["claim_count"])
        restored = frame.assign(policy_id=back(ids)).set_index("policy_id")
        assert restored.sort_index().equals(native.set_index("policy_id").sort_index())
    n_copies = np.count_nonzero(frames["train_policies"]["policy_id"] >= COPY_ID_OFFSET)
    assert (n_copies > 0) == (built.spec.level == 4)
    # the files hold exactly these frames
    assert frames["train_policies"]["policy_id"].equals(
        read_table(tiny.root, label, "train_policies")["policy_id"]
    )


@pytest.mark.parametrize("label", HIDDEN)
def test_claims_are_renumbered_in_published_order(tiny: TinyBuild, label: str) -> None:
    built = tiny.built[label]
    assert built.published_id is not None
    assert built.train.claims is not None
    claims = published_frames(built.train, built.test, built.published_id, visibility="hidden")[
        "train_claims"
    ]
    original = built.train.claims
    m = len(original)
    assert m > 10
    assert list(claims.columns) == ["policy_id", "claim_id", "amount", "claim_date"]
    assert np.array_equal(claims["claim_id"], np.arange(1, m + 1))
    mapped = built.published_id[original["policy_id"].to_numpy() - 1]
    dates = original["claim_date"].to_numpy().astype("datetime64[s]")
    order = np.lexsort((original["claim_id"].to_numpy(), dates.view(np.int64), mapped))
    assert np.array_equal(claims["policy_id"], mapped[order])
    assert np.array_equal(claims["amount"], original["amount"].to_numpy()[order])
    assert np.array_equal(claims["claim_date"].to_numpy(), dates[order])
    assert claims["claim_date"].dtype == np.dtype("datetime64[s]")
    # the original claim ids are not published: the numbering is not the generator's
    assert not np.array_equal(claims["claim_id"], original["claim_id"].to_numpy()[order])


def _small_part(ids: list[int], claims: list[tuple[int, int, str]]) -> Dataset:
    """A part with one feature; `claims` are (policy_id, claim_id, claim_date)."""
    counts = [sum(policy == i for policy, _, _ in claims) for i in ids]
    return Dataset(
        np.array(ids, dtype=np.int64),
        pd.DataFrame({"driver_age": np.array(ids, dtype=np.int64) + 20}),
        np.ones(len(ids)),
        np.array(counts, dtype=np.int64),
        claims=pd.DataFrame(
            {
                "policy_id": np.array([policy for policy, _, _ in claims], dtype=np.int64),
                "claim_id": np.array([claim for _, claim, _ in claims], dtype=np.int64),
                "amount": np.array([100.0 * claim for _, claim, _ in claims]),
                "claim_date": np.array([day for _, _, day in claims], dtype="datetime64[s]"),
            }
        ),
        start_date=np.full(len(ids), "2021-01-01", dtype="datetime64[s]"),
    )


def test_relabelling_and_claim_order_by_hand() -> None:
    # published ids: 1 -> 4, 2 -> 1, 3 -> 3, 4 -> 2. Policy 1 has two claims on one day (the
    # original claim_id decides, not their order in the table), policy 3 two claims whose dates
    # and ids disagree.
    published = np.array([4, 1, 3, 2], dtype=np.int64)
    claims = [
        (1, 2, "2021-05-02"),
        (1, 1, "2021-05-02"),
        (3, 4, "2021-09-01"),
        (3, 5, "2021-03-01"),
    ]
    frames = published_frames(
        _small_part([1, 3], claims),
        _small_part([2, 4], [(4, 3, "2021-07-07")]),
        published,
        visibility="hidden",
    )
    assert frames["train_policies"]["policy_id"].tolist() == [3, 4]
    assert frames["train_policies"]["driver_age"].tolist() == [23, 21]
    assert frames["test_policies"]["policy_id"].tolist() == [1, 2]
    assert frames["test_policies"]["driver_age"].tolist() == [22, 24]
    train_claims = frames["train_claims"]
    assert train_claims["policy_id"].tolist() == [3, 3, 4, 4]
    assert train_claims["claim_id"].tolist() == [1, 2, 3, 4]
    assert train_claims["amount"].tolist() == [500.0, 400.0, 100.0, 200.0]


def test_published_frames_refusals(tiny: TinyBuild) -> None:
    built = tiny.built["L0-H01"]
    ids = built.published_id
    assert ids is not None
    test = built.test
    unlabelled = Dataset(test.policy_id, test.X, test.exposure, None, start_date=test.start_date)
    with pytest.raises(ValueError, match="never relabelled"):
        published_frames(built.train, built.test, ids, visibility="open")
    with pytest.raises(ValueError, match="always relabelled"):
        published_frames(built.train, built.test, None, visibility="hidden")
    with pytest.raises(ValueError, match="visibility must be"):
        published_frames(built.train, built.test, ids, visibility="public")
    for bad in (ids[:-1], np.where(ids == 1, 2, ids), ids.astype(np.float64), ids.reshape(-1, 1)):
        with pytest.raises(ValueError, match="published_id must be"):
            published_frames(built.train, built.test, bad, visibility="hidden")
    with pytest.raises(ValueError, match="labelled parts"):
        published_frames(built.train, unlabelled, ids, visibility="hidden")


def _identifiers(*functions: Callable[..., Any]) -> set[str]:
    names: set[str] = set()
    for function in functions:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
            elif isinstance(node, ast.arg):
                names.add(node.arg)
    return names


def test_published_frames_reach_no_truth() -> None:
    # C3: the frames come from the two parts and the relabelling only
    names = _identifiers(
        published_frames, publish_check, publish_ids, publish_policies, publish_claims
    )
    assert not names & {"truth", "clean_data", "card", "lambda_true", "Task"}


def test_task_document_reads_only_the_knobs_of_the_task() -> None:
    names = _identifiers(task_document)
    assert not names & {"truth", "clean_data", "card", "evaluate", "data"}
    tree = ast.parse(textwrap.dedent(inspect.getsource(task_document)))
    reads = {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "task"
    }
    assert reads == {"knobs"}


# --- task.json ---------------------------------------------------------------------------------


def _kind(column: pd.Series) -> str:
    if isinstance(column.dtype, pd.CategoricalDtype):
        return "category"
    if column.dtype == np.dtype("datetime64[s]"):
        return "datetime64[s]"
    if column.dtype in (np.dtype(np.int64), np.dtype(np.float64)):
        return str(column.dtype)
    assert pd.api.types.is_string_dtype(column.dtype) or column.dtype == object
    return "str"


@pytest.mark.parametrize("label", LABELS)
def test_every_number_of_task_json_is_recomputed_from_the_files(
    tiny: TinyBuild, label: str
) -> None:
    spec = get_suite(SUITE).task(label)
    document = json.loads((tiny.root / label / "task.json").read_text(encoding="utf-8"))
    assert set(document) == TASK_JSON_KEYS
    stems = [name.removesuffix(".csv.gz") for name in sorted(document["columns"])]
    frames = {stem: read_table(tiny.root, label, stem) for stem in stems}
    policies, claims, test = (
        frames["train_policies"],
        frames["train_claims"],
        frames["test_policies"],
    )
    ids = policies["policy_id"].to_numpy()
    exposure = math.fsum(policies["exposure"].tolist())
    n_policies = int(np.count_nonzero(ids < COPY_ID_OFFSET))
    assert document["train"] == {
        "n_records": len(policies),
        "n_policies": n_policies,
        "n_copies": len(policies) - n_policies,
        "n_claims": len(claims),
        "total_exposure": exposure,
        "observed_frequency": len(claims) / exposure,
        "total_amount": math.fsum(claims["amount"].tolist()),
    }
    assert document["test"] == {
        "n_policies": len(test),
        "total_exposure": math.fsum(test["exposure"].tolist()),
    }
    assert n_policies + len(test) == spec.n_policies
    assert len(test) == math.floor(0.2 * spec.n_policies + 0.5)
    for stem, frame in frames.items():
        assert document["columns"][stem] == [[str(c), _kind(frame[c])] for c in frame.columns]
    native = tiny.built[label].train.X
    assert document["categories"] == {
        str(c): {
            "labels": [str(v) for v in native[c].cat.categories],
            "ordered": native[c].cat.ordered,
        }
        for c in native.columns
        if isinstance(native[c].dtype, pd.CategoricalDtype)
    }
    hidden = spec.visibility == "hidden"
    knobs = resolve_knobs(spec.level, dict(spec.overrides))
    names = list(policies.columns)
    x_columns = tuple(names[1 : names.index("exposure")])
    entry = next(e for e in tiny.document["tasks"] if e["task"] == label)
    assert document["knobs"] == spec.knobs()
    assert document["knobs_sha256"] == descriptor_sha256(spec.knobs())
    assert document["knob_names"] == list(spec.knob_names)
    assert document["feature_dag"] == json.loads(json.dumps(feature_dag(knobs)))
    assert document["corruption"] == json.loads(
        json.dumps(_corruption_description(knobs, x_columns))
    )
    assert document["world_attempt"] == entry["world_attempt"]
    assert document["descriptor_sha256"] == (spec.descriptor_sha256 if hidden else None)
    assert (document["dgp_seed"], document["seed"]) == (
        (None, None) if hidden else (str(spec.dgp_seed), str(spec.seed))
    )
    assert document["ids"] == ("relabelled" if hidden else "generator")
    assert document["split"] == {"kind": spec.split_kind, "test_size": "0.2"}
    assert (document["level"], document["n_policies"], document["build"]) == (
        spec.level,
        spec.n_policies,
        1,
    )
    assert Knobs.from_dict(tiny.built[label].task.knobs) == knobs


def test_a_hidden_task_json_holds_no_statistic_of_the_test_labels(tiny: TinyBuild) -> None:
    text = (tiny.root / "L4-H01" / "task.json").read_text(encoding="utf-8")
    built = tiny.built["L4-H01"]
    assert built.test.claim_count is not None
    test_claims = int(built.test.claim_count.sum())
    document = json.loads(text)
    assert set(document["test"]) == {"n_policies", "total_exposure"}
    assert set(document["columns"]) == {"train_policies", "train_claims", "test_policies"}
    assert f'"n_claims": {test_claims}' not in text.replace(
        f'"n_claims": {document["train"]["n_claims"]}', ""
    )


def _contents(root: Path) -> Iterator[tuple[str, bytes]]:
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        data = path.read_bytes()
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as archive:
                for name in archive.namelist():
                    member = archive.read(name)
                    yield (
                        f"{path.name}:{name}",
                        gzip.decompress(member) if name.endswith(".gz") else member,
                    )
        elif path.suffix == ".gz":
            yield str(path), gzip.decompress(data)
        yield str(path), data


def test_no_written_file_holds_a_key_or_a_hidden_seed(tiny: TinyBuild) -> None:
    secrets = {PRACTICE_KEY.hex(), PRACTICE_KEY.hex().upper()}
    for spec in get_suite(SUITE).select(visibility="hidden"):
        secret = task_key(PRACTICE_KEY, spec)
        secrets |= {secret.hex(), secret.hex().upper()}
        seeds = [sample_seed(secret)] + [world_seed(secret, a) for a in range(MAX_WORLD_ATTEMPTS)]
        for seed in seeds:
            secrets |= {str(seed), format(seed, "x"), format(seed, "X"), format(seed, "032x")}
    needles = [secret.encode("ascii") for secret in secrets]
    checked = 0
    for name, data in _contents(tiny.root):
        checked += 1
        for needle in needles:
            assert needle not in data, name
    assert checked > 150


def test_task_payloads_follow_the_file_table(tiny: TinyBuild) -> None:
    payloads = task_payloads(tiny.built["L4T-O01"])
    assert list(payloads) == [
        "task.json",
        "train_policies.csv.gz",
        "train_claims.csv.gz",
        "test_policies.csv.gz",
        "test_labels.csv.gz",
        "test_claims.csv.gz",
        "truth.csv.gz",
        "clean_policies.csv.gz",
        "card.json",
    ]
    truth = payloads["truth.csv.gz"]
    built = tiny.built["L4T-O01"]
    assert list(truth.columns) == [
        "policy_id",
        "part",
        "exposure",
        "lambda_true",
        "mu_true",
        "pp_true",
    ]
    assert np.array_equal(truth["policy_id"], np.arange(1, built.spec.n_policies + 1))
    in_test = np.isin(truth["policy_id"], built.test.policy_id)
    assert list(truth["part"][in_test].unique()) == ["test"]
    assert list(truth["part"][~in_test].unique()) == ["train"]
    clean = payloads["clean_policies.csv.gz"]
    assert len(clean) == built.spec.n_policies
    assert np.array_equal(clean["policy_id"], truth["policy_id"])
    assert np.array_equal(clean["exposure"], truth["exposure"])
    card = json.loads((tiny.root / "L4T-O01" / "card.json").read_text(encoding="utf-8"))
    assert card == payloads["card.json"]
    for label in ("L0-O01", "L4T-O01"):
        text = (tiny.root / label / "card.json").read_text(encoding="utf-8")
        assert text == tiny.built[label].task.card().to_json() + "\n"
