"""Truth tables and their files (spec §14.6.7, interface C2; package SUITE-A).

`write_truth` and `read_truth` on small synthetic tables; `scoring_table` on the tasks of
``suite-tiny`` is tested in ``tests/suite/test_build.py`` and ``test_manifest.py``.
"""

import io
import os
import stat
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from insbench.suite._truth import TRUTH_FIELDS, TruthTable, read_truth, write_truth


def table(n: int = 5) -> TruthTable:
    rows = np.arange(n, dtype=np.float64)
    return TruthTable(
        policy_id=np.arange(1, n + 1, dtype=np.int64) * 7,
        exposure=0.5 + rows / 10,
        lambda_true=0.1 + rows / 100,
        mu_true=1000.0 + rows,
        pp_true=(0.1 + rows / 100) * (1000.0 + rows),
    )


def test_fields_are_those_of_interface_c2() -> None:
    assert TRUTH_FIELDS == ("policy_id", "exposure", "lambda_true", "mu_true", "pp_true")
    assert TruthTable._fields == TRUTH_FIELDS


def test_the_repr_of_a_table_holds_no_value() -> None:
    # a log line or a failed assertion on a hidden table must not publish it
    original = table()
    for text in (repr(original), str(original), f"{original}", f"{[original]}"):
        assert "TruthTable(5 rows)" in text
        assert "array" not in text
        assert "1000" not in text
    assert original[0] is original.policy_id  # still the plain tuple of interface C2
    assert len(original) == 5


def test_round_trip_and_file_form(tmp_path: Path) -> None:
    path = tmp_path / "L2-H01.truth.npz"
    original = table()
    write_truth(path, original)
    loaded = read_truth(path)
    for name in TRUTH_FIELDS:
        assert np.array_equal(getattr(loaded, name), getattr(original, name))
        assert getattr(loaded, name).dtype == getattr(original, name).dtype
    with zipfile.ZipFile(path) as archive:  # numpy.savez: one stored .npy member per array
        assert sorted(archive.namelist()) == sorted(f"{name}.npy" for name in TRUTH_FIELDS)
        assert {info.compress_type for info in archive.infolist()} == {zipfile.ZIP_STORED}
    if sys.platform != "win32":
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_write_replaces_an_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "t.truth.npz"
    write_truth(path, table(9))
    path.chmod(0o644)
    write_truth(path, table(3))
    assert len(read_truth(path).policy_id) == 3
    if sys.platform != "win32":
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX links and open files")
def test_write_never_writes_through_a_link_or_an_open_file(tmp_path: Path) -> None:
    """Who prepared the output directory reads nothing of the table (spec §14.6.7)."""
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"public")
    linked = tmp_path / "linked.truth.npz"
    linked.symlink_to(outside)
    write_truth(linked, table(3))
    assert outside.read_bytes() == b"public"
    assert not linked.is_symlink()
    prepared = tmp_path / "prepared.truth.npz"
    prepared.write_bytes(b"public")
    with prepared.open("rb") as reader:
        write_truth(prepared, table(3))
        assert reader.read() == b"public"
    assert len(read_truth(prepared).policy_id) == 3


def test_a_failed_write_leaves_the_old_file_and_no_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "t.truth.npz"
    write_truth(path, table(9))

    def full(*_: object, **__: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez", full)
    with pytest.raises(OSError, match="disk full"):
        write_truth(path, table(3))
    assert len(read_truth(path).policy_id) == 9
    assert [entry.name for entry in tmp_path.iterdir()] == ["t.truth.npz"]


def bad_files() -> dict[str, dict[str, np.ndarray]]:
    good = dict(zip(TRUTH_FIELDS, table(), strict=True))
    cases: dict[str, dict[str, np.ndarray]] = {
        "a name is missing": {k: v for k, v in good.items() if k != "mu_true"},
        "an extra name": {**good, "claim_count": np.zeros(5, dtype=np.int64)},
        "policy_id is float": {**good, "policy_id": good["policy_id"].astype(np.float64)},
        "exposure is float32": {**good, "exposure": good["exposure"].astype(np.float32)},
        "lengths differ": {**good, "pp_true": good["pp_true"][:4]},
        "two-dimensional": {**good, "lambda_true": good["lambda_true"].reshape(5, 1)},
        "not finite": {**good, "mu_true": np.array([1.0, np.inf, 1.0, 1.0, 1.0])},
        "NaN": {**good, "exposure": np.array([0.5, np.nan, 0.5, 0.5, 0.5])},
        "zero": {**good, "lambda_true": np.array([0.1, 0.0, 0.1, 0.1, 0.1])},
        "negative": {**good, "pp_true": np.array([1.0, 1.0, -123.456, 1.0, 1.0])},
    }
    return cases


@pytest.mark.parametrize("case", list(bad_files()))
def test_read_truth_refuses_each_bad_array(tmp_path: Path, case: str) -> None:
    path = tmp_path / "bad.truth.npz"
    np.savez(path, **bad_files()[case])
    with pytest.raises(ValueError, match=r"^truth file: ") as caught:
        read_truth(path)
    message = str(caught.value)
    assert "123.456" not in message
    assert "inf" not in message.replace("finite", "")


def test_read_truth_refuses_pickles_and_other_files(tmp_path: Path) -> None:
    pickled = tmp_path / "objects.truth.npz"
    np.savez(pickled, **{name: np.array([1, None], dtype=object) for name in TRUTH_FIELDS})
    with pytest.raises(ValueError, match="without pickles"):
        read_truth(pickled)
    text = tmp_path / "text.truth.npz"
    text.write_text("not an npz file")
    with pytest.raises(ValueError, match="not a readable npz"):
        read_truth(text)


def test_read_truth_refuses_damaged_files(tmp_path: Path) -> None:
    good = tmp_path / "good.truth.npz"
    write_truth(good, table())
    data = good.read_bytes()
    flipped = bytearray(data)
    flipped[200] ^= 1  # inside the first array: its CRC-32 no longer fits
    plain = io.BytesIO()
    np.save(plain, np.arange(3.0))
    cases = {
        "empty": b"",
        "truncated": data[:-40],
        "flipped": bytes(flipped),
        "npy": plain.getvalue(),
    }
    for case, content in cases.items():
        path = tmp_path / f"{case}.truth.npz"
        path.write_bytes(content)
        with pytest.raises(ValueError, match="not a readable npz file without pickles"):
            read_truth(path)
    with pytest.raises(ValueError, match="FileNotFoundError"):
        read_truth(tmp_path / "missing.truth.npz")


def test_write_truth_checks_the_table(tmp_path: Path) -> None:
    good = table()
    with pytest.raises(ValueError, match="positive"):
        write_truth(tmp_path / "x.truth.npz", good._replace(mu_true=-good.mu_true))
    with pytest.raises(ValueError, match="dtype"):
        write_truth(tmp_path / "x.truth.npz", good._replace(policy_id=good.policy_id + 0.0))
    assert not (tmp_path / "x.truth.npz").exists()
