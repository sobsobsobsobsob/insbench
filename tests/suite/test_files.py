"""Suite files: gzip CSV, archives, reading, load_part, downloads (spec §14.6; SUITE-A).

Uses the shared build of ``suite-tiny`` of ``tests/suite/test_build.py``.
"""

import email.message
import gzip
import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tracemalloc
import urllib.request
import urllib.response
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import insbench.suite._files as files_module
from insbench import Dataset, postcode_table
from insbench.baselines import Null, PoissonGLM
from insbench.card import DATA_LICENSE, DISCLAIMER
from insbench.suite import get_suite, list_suites, load_part, open_task
from insbench.suite._build import payload_bytes, task_payloads
from insbench.suite._files import (
    csv_gz_bytes,
    download,
    extract_archive,
    read_csv_gz,
    read_member,
    readme_text,
    unpack_limit,
    write_archive,
)
from insbench.suite._manifest import csv_entry, json_entry
from tests.suite.test_build import LABELS, SUITE, TinyBuild, tiny_build


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> TinyBuild:
    return tiny_build(tmp_path_factory)


# --- writing -------------------------------------------------------------------------------------


def test_gzip_csv_bytes_are_a_function_of_the_frame() -> None:
    frame = pd.DataFrame(
        {
            "policy_id": np.array([1, 2, 3], dtype=np.int64),
            "vehicle_age": [1.0, np.nan, 3.0],  # an integer column with a gap (level 4)
            "density": [0.1, 1e-300, 1 / 3],
            "fuel": pd.Categorical(["diesel", None, "petrol"], categories=["petrol", "diesel"]),
            "start_date": np.array(["2021-01-01", "2022-02-28", "2025-12-31"], "datetime64[s]"),
        }
    )
    data = csv_gz_bytes(frame)
    assert data == csv_gz_bytes(frame.copy())
    assert data[:4] == b"\x1f\x8b\x08\x00"  # gzip, deflate, no FNAME flag
    assert data[4:8] == b"\x00\x00\x00\x00"  # mtime 0
    assert data[8] == 2  # maximum compression
    assert gzip.decompress(data) == (
        b"policy_id,vehicle_age,density,fuel,start_date\n"
        b"1,1,0.1,diesel,2021-01-01\n"
        b"2,,1e-300,,2022-02-28\n"
        b"3,3,0.3333333333333333,petrol,2025-12-31\n"
    )


def test_stored_archives_are_a_function_of_their_members(tmp_path: Path) -> None:
    members = {"L0-O01/b.txt": b"b", "L0-H01/a.txt": b"a" * 10, "L0-O01/a.txt": b""}
    write_archive(tmp_path / "one.zip", members)
    write_archive(tmp_path / "two.zip", dict(reversed(list(members.items()))))
    assert (tmp_path / "one.zip").read_bytes() == (tmp_path / "two.zip").read_bytes()
    with zipfile.ZipFile(tmp_path / "one.zip") as archive:
        assert archive.namelist() == sorted(members)
        assert archive.comment == b""
        for info in archive.infolist():
            assert info.compress_type == zipfile.ZIP_STORED
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
            assert info.create_system == 3
            assert info.external_attr >> 16 == 0o100644
            assert archive.read(info) == members[info.filename]


def test_readme_and_postcode_table(tiny: TinyBuild) -> None:
    text = (tiny.root / "README.txt").read_bytes().decode("utf-8")
    assert text == readme_text(SUITE)
    assert "\r" not in text
    assert "{" not in text
    words = " ".join(text.split())
    for needed in (
        SUITE,
        DISCLAIMER,
        DATA_LICENSE,
        'float_precision="round_trip"',
        "An empty field is a missing value",
        "Hidden test parts have no labels",
        f"insbench suite verify DIR --suite {SUITE}",  # the default suite is another one
        "Add --manifest PATH to compare them with a copy you trust",
        *(f"<task>/{name}" for name in ("task.json", "train_policies.csv.gz", "card.json")),
    ):
        assert needed in words, needed
    table = pd.read_csv(tiny.root / "postcodes-2000.csv.gz", **files_module.EXACT_FLOATS)
    expected = postcode_table(2000)
    assert list(table.columns) == ["postcode", "region", "x", "y", "col", "row"]
    assert len(table) == 2000
    for name in table.columns:
        assert table[name].tolist() == expected[name].tolist()


def test_no_suite_file_is_tracked_by_git() -> None:
    root = Path(__file__).resolve().parents[2]
    data = root / "insbench" / "suite" / "data"
    for suite in list_suites():  # package data: the definition and the manifest only
        assert {item.name for item in (data / suite).iterdir()} <= {
            "definition.json",
            "manifest.json",
        }
    git = shutil.which("git")
    if git is None or not (root / ".git").exists():
        pytest.skip("not a git checkout")
    listed = subprocess.run(
        [git, "-C", str(root), "ls-files", "*.csv.gz", "*.zip", "*.truth.npz"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert listed.stdout == ""


# --- reading -------------------------------------------------------------------------------------


COLUMNS = [
    ["policy_id", "int64"],
    ["x", "float64"],
    ["fuel", "category"],
    ["model", "str"],
    ["start_date", "datetime64[s]"],
]
CATEGORIES = {"fuel": {"labels": ["petrol", "diesel"], "ordered": False}}


def csv(text: str) -> bytes:
    return gzip.compress(text.encode("utf-8"), mtime=0)


def test_read_csv_gz_dtypes() -> None:
    frame = read_csv_gz(
        csv(
            "policy_id,x,fuel,model,start_date\n"
            "1,0.1,diesel,B05-004,2021-06-05\n"
            "2,,,,2024-10-14\n"
            "3,0.30000000000000004,petrol,NA,2024-01-31\n"
        ),
        COLUMNS,
        CATEGORIES,
    )
    assert isinstance(frame.index, pd.RangeIndex)
    assert frame["policy_id"].dtype == np.dtype(np.int64)
    assert frame["x"].dtype == np.dtype(np.float64)
    assert frame["x"][2] == 0.1 + 0.2  # every float read exactly
    assert np.isnan(frame["x"][1])
    assert list(frame["fuel"].cat.categories) == ["petrol", "diesel"]
    assert frame["fuel"].isna().tolist() == [False, True, False]
    assert frame["model"].tolist()[0] == "B05-004"
    assert frame["model"].isna().tolist() == [False, True, False]  # only an empty field is missing
    assert frame["start_date"].dtype == np.dtype("datetime64[s]")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("policy_id,x,fuel,start_date,model\n", "columns of the file differ"),
        ("policy_id,x,fuel,model,start_date\n1,0.1,hybrid,a,2021-01-01\n", "outside its categ"),
        ("policy_id,x,fuel,model,start_date\n1,0.1,petrol,a,01/02/2021\n", "YYYY-MM-DD"),
        ("policy_id,x,fuel,model,start_date\n1,0.1,petrol,a,\n", "a date is missing"),
        ("policy_id,x,fuel,model,start_date\n1.5,0.1,petrol,a,2021-01-01\n", "."),
        (
            f"policy_id,x,fuel,model,start_date\n{2**63},0.1,petrol,a,2021-01-01\n",
            "column policy_id: an integer beyond int64|cannot safely convert",
        ),
        (
            f"policy_id,x,fuel,model,start_date\n{2**64},0.1,petrol,a,2021-01-01\n",
            r"not a readable gzip CSV file \(OverflowError\)",
        ),
        (  # one field too many in every row: pandas would shift every column by one
            "policy_id,x,fuel,model,start_date\n9,1,0.1,petrol,a,2021-01-01\n",
            "more fields than its header",
        ),
        ("policy_id,x,fuel,model,start_date\n1,0.1,petrol\n", "a date is missing"),
    ],
)
def test_read_csv_gz_refusals(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        read_csv_gz(csv(text), COLUMNS, CATEGORIES)


def test_read_csv_gz_refuses_other_files() -> None:
    with pytest.raises(ValueError, match="not a readable gzip CSV file"):
        read_csv_gz(b"policy_id\n1\n", [["policy_id", "int64"]], {})
    with pytest.raises(ValueError, match="unknown dtypes"):
        read_csv_gz(csv("a\n1\n"), [["a", "int32"]], {})
    packed = csv("a\n" + "1\n2\n3\n" * 50)
    damaged = (
        packed[:-12],  # truncated
        packed[:15] + bytes([packed[15] ^ 0xFF]) + packed[16:],  # the compressed data
        packed[:-6] + bytes([packed[-6] ^ 1]) + packed[-5:],  # the checksum
    )
    for data in damaged:
        with pytest.raises(ValueError, match="not a readable gzip CSV file"):
            read_csv_gz(data, [["a", "int64"]], {})


@pytest.mark.parametrize(
    "entry",
    [None, [], {"ordered": False}, {"labels": "petrol", "ordered": False}, {"labels": ["petrol"]}],
)
def test_read_csv_gz_needs_the_categories(entry: Any) -> None:
    text = "policy_id,x,fuel,model,start_date\n1,0.1,petrol,a,2021-01-01\n"
    with pytest.raises(ValueError, match=r"^column fuel: no categories in task\.json$"):
        read_csv_gz(csv(text), COLUMNS, {"fuel": entry})


def test_a_table_unpacks_to_a_bounded_size() -> None:
    assert unpack_limit(0) == unpack_limit(1 << 18) == 1 << 24
    assert unpack_limit(1 << 20) == 1 << 26
    bomb = gzip.compress(bytes(200 << 20), mtime=0)  # 200 MiB of zeros in 200 kB
    assert len(bomb) < 1 << 18
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match=r"not a readable gzip|unpacks to too much"):
            read_csv_gz(bomb, [["a", "int64"]], {})
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 48 << 20


def _flip(path: Path, needle: bytes) -> None:
    """Change one byte of a stored member's content, found by a piece of it."""
    data = bytearray(path.read_bytes())
    data[data.index(needle) + len(needle) // 2] ^= 1
    path.write_bytes(bytes(data))


def test_read_member_refuses_damage_and_bombs(tmp_path: Path) -> None:
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("stored", b"0123456789" * 10)
        archive.writestr("packed", b"0123456789" * 10, zipfile.ZIP_DEFLATED)
        archive.writestr("bomb", bytes(20 << 20), zipfile.ZIP_DEFLATED)
        archive.writestr("other", b"0123456789" * 10, zipfile.ZIP_BZIP2)
    with zipfile.ZipFile(path) as archive:
        for name in ("stored", "packed"):  # an archive that somebody packed again still reads
            assert read_member(archive, archive.getinfo(name)) == b"0123456789" * 10
        for name in ("bomb", "other"):
            with pytest.raises(ValueError, match=rf"^'{name}' is damaged$"):
                read_member(archive, archive.getinfo(name))
        encrypted = archive.getinfo("stored")
        encrypted.flag_bits |= 1
        with pytest.raises(ValueError, match=r"^'stored' is damaged$"):
            read_member(archive, encrypted)


def test_an_empty_table_keeps_its_dtypes() -> None:
    frame = read_csv_gz(csv("policy_id,x,fuel,model,start_date\n"), COLUMNS, CATEGORIES)
    assert len(frame) == 0
    assert frame["policy_id"].dtype == np.dtype(np.int64)
    assert frame["start_date"].dtype == np.dtype("datetime64[s]")
    assert list(frame["fuel"].cat.categories) == ["petrol", "diesel"]


@pytest.mark.parametrize("label", LABELS)
def test_every_file_round_trips(tiny: TinyBuild, label: str) -> None:
    payloads = task_payloads(tiny.built[label])
    manifest = {entry["task"]: entry for entry in tiny.document["tasks"]}[label]
    records = {record["path"]: record for record in manifest["files"]}
    document = json.loads((tiny.root / label / "task.json").read_text(encoding="utf-8"))
    assert document == payloads["task.json"]
    for name, payload in payloads.items():
        path = f"{label}/{name}"
        data = (tiny.root / path).read_bytes()
        assert data == payload_bytes(name, payload)
        if name.endswith(".json"):
            assert json_entry(path, json.loads(data), data) == records[path]
            continue
        stem = name.removesuffix(".csv.gz")
        frame = read_csv_gz(data, document["columns"][stem], document["categories"])
        # column digests are stable under the CSV round trip: written frame and file agree
        assert csv_entry(path, frame, data) == records[path]
        assert csv_entry(path, payload, data) == records[path]
        assert list(frame.columns) == list(payload.columns)
        for column in frame.columns:
            read, written = frame[column], payload[column]
            if written.dtype == np.dtype(np.float64):
                assert np.array_equal(read.to_numpy(), written.to_numpy(), equal_nan=True)
            elif isinstance(written.dtype, pd.CategoricalDtype):
                assert read.dtype == written.dtype
                assert read.equals(written)
            else:
                assert read.astype(object).equals(written.astype(object))


# --- load_part (interface C1) --------------------------------------------------------------------


@pytest.mark.parametrize(
    "label", [spec.task for spec in get_suite(SUITE).select(visibility="open")]
)
def test_load_part_of_an_open_task_equals_its_split(tiny: TinyBuild, label: str) -> None:
    built = tiny.built[label]
    train = load_part(tiny.root, label, "train")
    test = load_part(tiny.root, label, "test")
    assert train == built.train
    assert test == built.test
    assert train.claims is not None
    assert test.claims is not None
    assert test.claim_count is not None


def test_load_part_equals_open_task_split_at_level_4(tiny: TinyBuild) -> None:
    spec = get_suite(SUITE).task("L4-O01")
    train, test = open_task("L4-O01", suite=SUITE).split(spec.split_kind, float(spec.test_size))
    assert load_part(tiny.root, "L4-O01", "train") == train
    assert load_part(tiny.root, "L4-O01", "test") == test
    assert int(np.isnan(train.X["vehicle_age"].to_numpy()).sum()) > 0  # gaps of level 4 survive
    assert train.X["vehicle_age"].dtype == np.dtype(np.float64)


@pytest.mark.parametrize("label", ["L2-H01", "L4-H01"])
@pytest.mark.filterwarnings("ignore:PoissonGLM.*have no claims:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:PoissonGLM.*may not exist:RuntimeWarning")
def test_the_test_part_of_a_hidden_task_is_unlabelled(tiny: TinyBuild, label: str) -> None:
    train = load_part(tiny.root, label, "train")
    test = load_part(tiny.root, label, "test")
    assert test.claim_count is None
    assert test.claims is None
    assert train.claim_count is not None
    assert train.claims is not None
    n_test = len(test)
    assert n_test == 400
    models = [Null()] if importlib.util.find_spec("statsmodels") is None else [Null(), PoissonGLM()]
    for model in models:
        prediction = model.fit(train).predict(test)
        assert prediction.shape == (n_test,)
        assert np.all(np.isfinite(prediction))
        assert np.all(prediction > 0)
    published = tiny.built[label].published_id
    assert published is not None
    assert np.array_equal(
        np.sort(test.policy_id), np.sort(published[tiny.built[label].test.policy_id - 1])
    )


def test_load_part_reads_an_archive(tiny: TinyBuild) -> None:
    for label, archive in (("L4-O01", "L4-open"), ("L4T-H01", "L4T-hidden")):
        path = tiny.root / f"{SUITE}-{archive}.zip"
        for part in ("train", "test"):
            assert load_part(path, label, part) == load_part(tiny.root, label, part)


def test_load_part_refusals(tiny: TinyBuild, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="part must be 'train' or 'test'"):
        load_part(tiny.root, "L0-O01", "validation")
    with pytest.raises(ValueError, match=r"task L0-O02: task\.json is missing") as missing:
        load_part(tiny.root, "L0-O02", "train")
    assert str(missing.value).endswith(f" in {tiny.root}")
    archive = tiny.root / f"{SUITE}-L0-open.zip"
    with pytest.raises(ValueError, match=r"task L0-H01: task\.json is missing"):
        load_part(archive, "L0-H01", "train")
    other = tmp_path / "file.txt"
    other.write_text("x")
    with pytest.raises(ValueError, match="neither a directory nor a ZIP archive"):
        load_part(other, "L0-O01", "train")
    root = tmp_path / "copy"
    for label in ("L0-O01", "L0-H01"):
        (root / label).mkdir(parents=True)
        for item in (tiny.root / label).iterdir():
            (root / label / item.name).write_bytes(item.read_bytes())
    (root / "L0-O01" / "task.json").write_bytes((root / "L0-H01" / "task.json").read_bytes())
    with pytest.raises(ValueError, match=r"holds the task\.json of another task"):
        load_part(root, "L0-O01", "train")
    (root / "L0-O01" / "task.json").write_bytes((tiny.root / "L0-O01" / "task.json").read_bytes())
    labels = pd.read_csv(
        io.BytesIO(gzip.decompress((root / "L0-O01/test_labels.csv.gz").read_bytes()))
    )
    swapped = labels.iloc[[1, 0, *range(2, len(labels))]]
    (root / "L0-O01" / "test_labels.csv.gz").write_bytes(csv_gz_bytes(swapped))
    with pytest.raises(ValueError, match="test_labels and test_policies of L0-O01 disagree"):
        load_part(root, "L0-O01", "test")
    (root / "L0-H01" / "train_claims.csv.gz").unlink()
    with pytest.raises(ValueError, match=r"L0-H01/train_claims\.csv\.gz does not exist"):
        load_part(root, "L0-H01", "train")
    document = json.loads((root / "L0-H01" / "task.json").read_text())
    document["schema"] = "insbench.suite.task/2"
    (root / "L0-H01" / "task.json").write_text(json.dumps(document))
    with pytest.raises(ValueError, match="unknown schema"):
        load_part(root, "L0-H01", "test")


def _copy_task(tiny: TinyBuild, root: Path, label: str) -> Path:
    shutil.copytree(tiny.root / label, root / label)
    return root / label


def test_load_part_of_a_damaged_archive(tiny: TinyBuild, tmp_path: Path) -> None:
    path = tmp_path / f"{SUITE}-L0-hidden.zip"
    shutil.copy(tiny.root / path.name, path)
    _flip(path, (tiny.root / "L0-H01" / "test_policies.csv.gz").read_bytes())
    with pytest.raises(ValueError, match=r"^'L0-H01/test_policies\.csv\.gz' is damaged$"):
        load_part(path, "L0-H01", "test")
    assert len(load_part(path, "L0-H01", "train")) == 1600  # its other members still read
    _flip(path, (tiny.root / "L0-H01" / "task.json").read_bytes())
    with pytest.raises(ValueError, match=r"^task L0-H01: task\.json is not valid JSON$"):
        load_part(path, "L0-H01", "train")


TASK_JSON_CHANGES: dict[str, tuple[Any, str]] = {
    "no columns": (lambda d: d.pop("columns"), "needs columns, categories"),
    "no categories": (lambda d: d.pop("categories"), "needs columns, categories"),
    "no visibility": (lambda d: d.pop("visibility"), "needs columns, categories"),
    "visibility": (lambda d: d.update(visibility="secret"), "needs columns, categories"),
    "columns form": (lambda d: d["columns"].update(train_policies=["a"]), "needs columns, cat"),
    "no table": (lambda d: d["columns"].pop("train_claims"), "lists no columns of train_claims"),
    "no count": (
        lambda d: d["columns"].update(
            train_policies=[c for c in d["columns"]["train_policies"] if c[0] != "claim_count"]
        ),
        "train_policies lacks or mistypes claim_count",
    ),
    "date as text": (
        lambda d: d["columns"].update(
            train_claims=[
                [c[0], c[1].replace("datetime64[s]", "str")] for c in d["columns"]["train_claims"]
            ]
        ),
        "train_claims lacks or mistypes claim_date",
    ),
    "categories entry": (
        lambda d: d["categories"].update(region={"ordered": False}),
        "column region: no categories in task.json",
    ),
}


@pytest.mark.parametrize("change", list(TASK_JSON_CHANGES))
def test_load_part_refuses_a_changed_task_json(
    tiny: TinyBuild, tmp_path: Path, change: str
) -> None:
    folder = _copy_task(tiny, tmp_path, "L0-O01")
    document = json.loads((folder / "task.json").read_text(encoding="utf-8"))
    apply, message = TASK_JSON_CHANGES[change]
    apply(document)
    (folder / "task.json").write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_part(tmp_path, "L0-O01", "train")


def test_a_deeply_nested_task_json_is_not_valid(tiny: TinyBuild, tmp_path: Path) -> None:
    folder = _copy_task(tiny, tmp_path, "L0-H01")
    for text in ("[" * 200_000, '{"a": ' + "9" * 5000 + "}", "\ud800"):
        (folder / "task.json").write_bytes(text.encode("utf-8", "surrogatepass"))
        with pytest.raises(ValueError, match=r"^task L0-H01: task\.json is not valid JSON$"):
            load_part(tmp_path, "L0-H01", "train")


def test_load_part_gives_datasets(tiny: TinyBuild) -> None:
    part = load_part(tiny.root, "L3-H01", "train")
    assert isinstance(part, Dataset)
    assert part.X.columns[0] == "driver_age"
    assert "exposure" not in part.X.columns
    assert "start_date" not in part.X.columns
    assert isinstance(part.X.index, pd.RangeIndex)


# --- downloads and extraction --------------------------------------------------------------------


def test_download_keeps_only_the_expected_bytes(tmp_path: Path) -> None:
    source = tmp_path / "asset.zip"
    source.write_bytes(b"suite archive" * 1000)
    good = hashlib.sha256(source.read_bytes()).hexdigest()
    size = source.stat().st_size
    url = source.as_uri()
    target = tmp_path / "out" / "asset.zip"
    download(url, target, size=size, sha256=good)
    assert target.read_bytes() == source.read_bytes()
    target.unlink()
    for arguments in ({"size": size + 1, "sha256": good}, {"size": size, "sha256": "0" * 64}):
        with pytest.raises(ValueError, match="bytes") as caught:
            download(url, target, **arguments)  # type: ignore[arg-type]
        assert str(caught.value) == "asset.zip: bytes"
        assert sorted(item.name for item in target.parent.iterdir()) == []
    for bad in ("http://example.invalid/a.zip", "ftp://example.invalid/a.zip", "a.zip"):
        with pytest.raises(ValueError, match="only https and file URLs"):
            download(bad, target, size=size, sha256=good)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_a_download_has_the_mode_of_a_written_file(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.write_bytes(b"x")
    download(source.as_uri(), tmp_path / "copy", size=1, sha256=hashlib.sha256(b"x").hexdigest())
    assert (tmp_path / "copy").stat().st_mode == source.stat().st_mode


class _Endless(urllib.request.BaseHandler):
    """An https server that sends without an end."""

    handler_order = 100  # before the real https handler

    def __init__(self) -> None:
        self.sent = 0

    def https_open(self, request: urllib.request.Request) -> Any:
        server = self

        class Body(io.RawIOBase):
            def read(self, size: int = -1) -> bytes:
                assert size > 0
                server.sent += size
                return bytes(size)

        return _response(Body(), request.full_url, 200)


class _Redirect(urllib.request.BaseHandler):
    """An https server that redirects /start to `where` and serves b"x" at /end."""

    handler_order = 100

    def __init__(self, where: str) -> None:
        self.where = where
        self.asked: list[str] = []

    def https_open(self, request: urllib.request.Request) -> Any:
        self.asked.append(request.full_url)
        if request.full_url.endswith("/start"):
            return _response(io.BytesIO(), request.full_url, 302, location=self.where)
        return _response(io.BytesIO(b"x"), request.full_url, 200)

    def http_open(self, request: urllib.request.Request) -> Any:
        raise AssertionError("a plain http request was sent")


def _response(body: Any, url: str, code: int, **headers: str) -> Any:
    message = email.message.Message()
    for name, value in headers.items():
        message[name] = value
    response = urllib.response.addinfourl(body, message, url, code)
    response.msg = "stub"  # type: ignore[attr-defined]
    return response


def _serve(monkeypatch: pytest.MonkeyPatch, handler: urllib.request.BaseHandler) -> None:
    opener = files_module._opener()
    opener.add_handler(handler)
    monkeypatch.setattr(files_module, "_opener", lambda: opener)


def test_a_download_stops_at_the_expected_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _Endless()
    _serve(monkeypatch, server)
    with pytest.raises(ValueError, match=r"^asset\.zip: bytes$"):
        download("https://example.invalid/a", tmp_path / "asset.zip", size=10, sha256="0" * 64)
    assert server.sent == 11  # one byte more than expected settles it
    assert list(tmp_path.iterdir()) == []


def test_a_download_follows_https_redirects_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good: dict[str, Any] = {"size": 1, "sha256": hashlib.sha256(b"x").hexdigest()}
    server = _Redirect("https://example.invalid/end")
    _serve(monkeypatch, server)
    download("https://example.invalid/start", tmp_path / "a", **good)
    assert (tmp_path / "a").read_bytes() == b"x"
    assert len(server.asked) == 2
    for where in ("http://example.invalid/end", "ftp://example.invalid/end"):
        monkeypatch.undo()
        _serve(monkeypatch, _Redirect(where))
        with pytest.raises(ValueError, match="redirected to a URL that is not https"):
            download("https://example.invalid/start", tmp_path / "b", **good)
    assert [item.name for item in tmp_path.iterdir()] == ["a"]


def _sizes(members: dict[str, bytes]) -> dict[str, int]:
    return {name: len(data) for name, data in members.items()}


def test_extract_archive(tiny: TinyBuild, tmp_path: Path) -> None:
    archive = tiny.root / f"{SUITE}-L1-open.zip"
    entry = next(e for e in tiny.document["tasks"] if e["task"] == "L1-O01")
    expected = {record["path"]: record["bytes"] for record in entry["files"]}
    names = extract_archive(archive, tmp_path / "out", expected=expected)
    assert names == sorted(names)
    assert set(names) == set(expected)
    for name in names:
        assert (tmp_path / "out" / name).read_bytes() == (tiny.root / name).read_bytes()
    again = extract_archive(archive, tmp_path / "again", expected=expected)
    assert again == names
    fewer = {name: expected[name] for name in names[1:]}  # one is not in the manifest
    larger = {**expected, names[0]: expected[names[0]] + 1}  # one has another size there
    for refused in (fewer, larger, {}):
        with pytest.raises(ValueError, match=r"unexpected member in suite-tiny-L1-open\.zip"):
            extract_archive(archive, tmp_path / "none", expected=refused)
        assert not (tmp_path / "none").exists()
    members: dict[str, Any]
    for members in (
        {"../evil.txt": b"x"},
        {"./evil.txt": b"x"},
        {"L0-O01/..": b"x"},
        {"a/b/c.txt": b"x"},
        {"/abs.txt": b"x"},
        {"top.txt": b"x"},
        {"L0-O01/": b""},
        {"L0 O01/a.txt": b"x"},
        {".ssh/authorized_keys": b"x"},
        {".git/config": b"x"},
        {"L0-O01/.hidden": b"x"},
    ):
        bad = tmp_path / "bad.zip"
        write_archive(bad, members)
        with pytest.raises(ValueError, match="unexpected member") as caught:
            extract_archive(bad, tmp_path / "bad", expected=_sizes(members))  # even if listed
        assert str(caught.value) == "unexpected member in bad.zip"
        assert not (tmp_path / "bad").exists()
        assert not (tmp_path / "evil.txt").exists()


def test_extract_archive_refuses_packed_repeated_and_damaged_members(tmp_path: Path) -> None:
    name, content = "L0-O01/task.json", b"0123456789" * 100
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w", zipfile.ZIP_DEFLATED) as archive:  # a bomb is always packed
        archive.writestr(name, content)
    with pytest.raises(ValueError, match=r"^unexpected member in bad\.zip$"):
        extract_archive(bad, tmp_path / "out", expected={name: len(content)})
    with zipfile.ZipFile(bad, "w") as archive:
        archive.writestr(name, content)
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr(name, content)
    with pytest.raises(ValueError, match=r"^unexpected member in bad\.zip$"):
        extract_archive(bad, tmp_path / "out", expected={name: len(content)})
    assert not (tmp_path / "out").exists()
    write_archive(bad, {name: content})
    _flip(bad, content)
    with pytest.raises(ValueError, match=r"^bad\.zip is damaged$"):
        extract_archive(bad, tmp_path / "out", expected={name: len(content)})
    bad.write_bytes(b"not an archive")
    with pytest.raises(ValueError, match=r"^bad\.zip is damaged$"):
        extract_archive(bad, tmp_path / "out", expected={})


@pytest.mark.skipif(sys.platform == "win32", reason="symbolic links need a privilege")
def test_extract_archive_replaces_a_link_and_does_not_follow_it(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"mine")
    target = tmp_path / "out" / "L0-O01" / "task.json"
    target.parent.mkdir(parents=True)
    target.symlink_to(outside)
    write_archive(tmp_path / "a.zip", {"L0-O01/task.json": b"theirs"})
    extract_archive(tmp_path / "a.zip", tmp_path / "out", expected={"L0-O01/task.json": 6})
    assert outside.read_bytes() == b"mine"
    assert not target.is_symlink()
    assert target.read_bytes() == b"theirs"
