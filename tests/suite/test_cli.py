"""The commands ``insbench suite ...`` (spec §14.6.10, §14.7.6; D-165, D-213).

Every command runs in this process on ``suite-tiny`` with the public practice key. `run` looks at
everything a command prints: no line may hold the key, a task key, a hidden seed (decimal or
hexadecimal) or an open seed. The build of the suite is the one that `tiny_build` shares.
"""

import argparse
import errno
import gzip
import hashlib
import http.client
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import urllib.error
import warnings
import zipfile
from collections.abc import Callable, Iterator
from email.message import Message
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import insbench.suite._cli as suite_cli
from insbench.cli import _build_parser, main
from insbench.suite import get_suite
from insbench.suite._definition import SuiteDefinition
from insbench.suite._files import write_archive
from insbench.suite._keys import (
    MAX_WORLD_ATTEMPTS,
    PRACTICE_KEY,
    generate_key,
    key_commitment,
    read_key,
    sample_seed,
    task_commitment,
    task_key,
    world_seed,
    write_key,
)
from insbench.suite._manifest import SuiteMismatch, write_manifest
from insbench.suite._truth import read_truth

from .test_build import HIDDEN, LABELS, SUITE, TinyBuild, never, real_suite, tiny_build

ANSI = re.compile(r"\x1b\[[0-9;]*m")  # argparse colours its help on Python 3.14
OPEN = [label for label in LABELS if label not in HIDDEN]
KEY_TEXT = PRACTICE_KEY.hex()
KEY_REFUSED = "give the name of a variable or the path of a file, never the key itself"
VARIABLE = "INSBENCH_TEST_SUITE_KEY"
DECLARED = [
    "uses_generator_code=false",
    "uses_other_worlds=false",
    "uses_open_truth=false",
    "uses_external_data=false",
    "per_task_manual_tuning=true",
]
NAMES = sorted(suite_cli.COMMANDS)


def _secrets() -> set[str]:
    secrets = {KEY_TEXT, KEY_TEXT.upper()}
    for spec in get_suite(SUITE).tasks:
        if spec.visibility == "open":
            secrets |= {str(spec.dgp_seed), str(spec.seed)}
            continue
        secret = task_key(PRACTICE_KEY, spec)
        secrets |= {secret.hex(), secret.hex().upper()}
        seeds = [sample_seed(secret)] + [world_seed(secret, a) for a in range(MAX_WORLD_ATTEMPTS)]
        for seed in seeds:
            secrets |= {str(seed), format(seed, "x"), format(seed, "X"), format(seed, "032x")}
    return secrets


SECRETS = _secrets()

Run = Callable[..., tuple[int, str, str]]


@pytest.fixture
def run(capfd: pytest.CaptureFixture[str]) -> Run:
    """Run ``insbench suite ...``; return the status, stdout and stderr, free of secrets."""

    def command(*argv: object) -> tuple[int, str, str]:
        status = main(["suite", *map(str, argv)])
        out, err = capfd.readouterr()
        for secret in SECRETS:
            assert secret not in out
            assert secret not in err
        assert "Traceback" not in err
        return status, out, err

    return command


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> TinyBuild:
    return tiny_build(tmp_path_factory)


@pytest.fixture
def copied(tiny: TinyBuild, tmp_path: Path) -> Path:
    """A copy of the build that a test may change."""
    return Path(shutil.copytree(tiny.root, tmp_path / "copied"))


@pytest.fixture
def key_file(tmp_path: Path) -> Path:
    path = tmp_path / "practice.key"
    path.write_text(KEY_TEXT + "\n", encoding="ascii")
    return path


@pytest.fixture(params=["file", "variable"])
def key_options(
    request: pytest.FixtureRequest, key_file: Path, monkeypatch: pytest.MonkeyPatch
) -> list[str]:
    """The key from a file and from a variable."""
    if request.param == "file":
        return ["--key-file", str(key_file)]
    monkeypatch.setenv(VARIABLE, KEY_TEXT)
    return ["--key-env", VARIABLE]


@pytest.fixture
def real(monkeypatch: pytest.MonkeyPatch) -> tuple[SuiteDefinition, bytes]:
    """``suite-test``, which is not a practice suite, and its key (never stored or printed)."""
    key = generate_key()
    definition = real_suite(key)
    monkeypatch.setattr(suite_cli, "get_suite", lambda name: definition)
    monkeypatch.setattr(suite_cli, "packaged_manifest", lambda name: None)
    return definition, key


def error_line(err: str, command: str, *fragments: str) -> None:
    """Assert that `err` is one refusal of the command, with the hint of D-081."""
    prog = f"insbench suite {command}"
    assert err.startswith(f"{prog}: error: "), err
    assert err.endswith(f" (see {prog} --help)\n")
    assert err.count("\n") == 1, err
    for fragment in fragments:
        assert fragment in err


def failed_line(err: str, command: str, *fragments: str) -> None:
    """Assert that `err` is one failure of the command (status 1)."""
    assert err.startswith(f"insbench suite {command}: "), err
    assert err.count("\n") == 1, err
    for fragment in fragments:
        assert fragment in err


def files_below(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def document_of(root: Path) -> dict[str, Any]:
    document: dict[str, Any] = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    return document


# --- help and arguments ----------------------------------------------------------------------


@pytest.mark.parametrize("command", ["", *NAMES])
def test_help_says_provisional(run: Run, command: str) -> None:
    status, out, err = run(*command.split(), "--help")
    assert (status, err) == (0, "")
    text = " ".join(ANSI.sub("", out).split())
    assert "Provisional (spec §14):" in text
    assert f"usage: insbench suite {command}".strip() in text


def test_the_commands_are_those_of_the_specification() -> None:
    first = ["build", "check-submission", "fetch", "finalize", "keygen", "list", "pack"]
    expected = [*first, "reveal", "score", "truth", "verify"]
    assert expected == NAMES


@pytest.mark.parametrize(
    ("argv", "command", "fragment"),
    [
        (["build"], "build", "--out"),
        (["build", "--out", "x", "--open", "--hidden"], "build", "not allowed with"),
        (["build", "--ou", "x"], "build", "--out"),  # no abbreviations
        (["verify", "--files", "--full", "x"], "verify", "not allowed with"),
        (["keygen", "--out", "x"], "keygen", "--suite"),
        (["reveal", "--out", "x", "--suite", SUITE, "--confirm", SUITE], "reveal", "--tasks"),
        (["finalize", "x", "--licence", "MIT"], "finalize", "invalid choice"),
        (["score", "x"], "score", "--out"),
        (["build", "--out", ""], "build", "the path must not be empty"),
        (["list", "--suite", "../evil"], "list", "not a suite name"),
        (["build", "--out", "x", "--key-file", "a", "--key-env", "B"], "build", "not allowed"),
    ],
)
def test_invalid_arguments(run: Run, argv: list[str], command: str, fragment: str) -> None:
    status, out, err = run(*argv)
    assert (status, out) == (2, "")
    error_line(err, command, fragment)


@pytest.mark.parametrize(
    "argv",
    [
        ["list", "--suite", "suite-2030.1"],
        ["build", "--out", "{tmp}/x", "--suite", "suite-2030.1"],
        ["verify", "--suite", "suite-2030.1"],
        ["fetch", "--out", "{tmp}/x", "--suite", "suite-2030.1"],
        ["keygen", "--out", "{tmp}/x", "--suite", "suite-2030.1"],
        ["truth", "--out", "{tmp}/x", "--suite", "suite-2030.1"],
        ["pack", "--from-csv", "{tmp}", "--out", "{tmp}/x", "--suite", "suite-2030.1"],
        ["finalize", "{tmp}", "--licence", "CC0-1.0", "--suite", "suite-2030.1"],
        ["check-submission", "{tmp}", "--suite", "suite-2030.1"],
        ["score", "{tmp}", "--out", "{tmp}/x", "--suite", "suite-2030.1"],
    ],
)
def test_an_unknown_suite(run: Run, tmp_path: Path, argv: list[str]) -> None:
    status, out, err = run(*(text.replace("{tmp}", str(tmp_path)) for text in argv))
    assert (status, out) == (2, "")
    error_line(err, argv[0], "unknown suite 'suite-2030.1'")
    assert not (tmp_path / "x").exists()


# --- a key is never an argument ----------------------------------------------------------------


KEY_PLACES = [
    *([name, KEY_TEXT] for name in NAMES),
    *([name, f"--{KEY_TEXT}"] for name in NAMES),
    *([name, f"--{KEY_TEXT}=x"] for name in NAMES),
    ["build", "--out", "x", "--hidden", "--key-env", KEY_TEXT],
    ["build", "--out", "x", "--hidden", f"--key-env={KEY_TEXT}"],
    ["build", "--out", "x", "--hidden", "--key-file", KEY_TEXT],
    ["build", "--out", "x", "--hidden", "--key-file", KEY_TEXT.upper()],
    ["build", "--out", "x", "--hidden", "--key-env", f"K_{KEY_TEXT[:32]}"],
    ["build", "--out", "x", "--commit", KEY_TEXT],
    ["build", "--out", "x", "--key", KEY_TEXT],
    ["build", "--out", "x", "--tasks", "L0-O01", KEY_TEXT],
    ["build", "--out", KEY_TEXT],
    ["list", "--suite", KEY_TEXT],
    ["score", "x", "--out", "y", "--part", KEY_TEXT],
    ["finalize", "x", "--licence", KEY_TEXT],
    ["reveal", "--out", "x", "--suite", SUITE, "--confirm", KEY_TEXT, "--all-hidden"],
]


@pytest.mark.parametrize("argv", KEY_PLACES, ids=lambda argv: argv[0])
def test_a_key_in_any_argument_is_refused_and_not_repeated(run: Run, argv: list[str]) -> None:
    status, out, err = run(*argv)
    assert (status, out) == (2, "")
    error_line(err, argv[0], KEY_REFUSED)
    assert KEY_TEXT[:16] not in err.lower()


def test_a_key_before_or_instead_of_the_command(run: Run, capfd: Any) -> None:
    status, _, err = run(KEY_TEXT)
    assert status == 2
    assert err == f"insbench suite: error: {KEY_REFUSED} (see insbench suite --help)\n"
    assert main([KEY_TEXT, "suite", "list"]) == 2
    err = capfd.readouterr().err
    assert err == f"insbench: error: {KEY_REFUSED} (see insbench --help)\n"


def test_a_commit_is_not_taken_for_a_key(run: Run, tmp_path: Path) -> None:
    commit = "0123456789abcdef" * 2 + "01234567"
    assert suite_cli.key_refusal(["suite", "build", "--commit", commit]) is None
    assert suite_cli.key_refusal(["suite", "build", f"--commit={commit}"]) is None
    url = f"https://example.org/tree/{commit}"
    assert suite_cli.key_refusal(["suite", "finalize", "x", "--code-url", url]) is None
    assert suite_cli.key_refusal(["suite", "build", "--out", commit]) is not None
    out = tmp_path / "out"
    status, _, err = run(
        "build", "--suite", SUITE, "--tasks", "L0-O01", "--out", out, "--commit", commit
    )
    assert (status, err) == (0, "")
    status, _, err = run("build", "--suite", SUITE, "--out", tmp_path / "o", "--commit", "main")
    assert status == 2
    error_line(err, "build", "--commit must be 40 lower-case hexadecimal characters")


def test_an_existing_path_with_a_hexadecimal_name_is_a_path(tmp_path: Path) -> None:
    folder = tmp_path / ("ab" * 20)
    argv = ["suite", "verify", str(folder / "suite")]
    assert suite_cli.key_refusal(argv) is not None
    folder.mkdir()
    assert suite_cli.key_refusal(argv) is None
    assert suite_cli.key_refusal(["suite", "truth", "--key-env", str(folder)]) is not None


def test_the_stable_commands_are_left_alone() -> None:
    assert suite_cli.key_refusal(["generate", "--out", KEY_TEXT]) is None
    assert suite_cli.key_refusal(["levels", KEY_TEXT]) is None
    assert suite_cli.key_refusal([]) is None


@pytest.mark.parametrize(
    ("value", "fragment"),
    [(None, "is not set"), ("", ""), (KEY_TEXT[:-2], "64"), (KEY_TEXT + "00", "64")],
)
def test_a_bad_variable(
    run: Run, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str | None, fragment: str
) -> None:
    monkeypatch.delenv(VARIABLE, raising=False)
    if value is not None:
        monkeypatch.setenv(VARIABLE, value)
    out = tmp_path / "x"
    status, _, err = run("build", "--suite", SUITE, "--hidden", "--out", out, "--key-env", VARIABLE)
    assert status == 2
    error_line(err, "build", fragment)
    assert KEY_TEXT[:16] not in err
    assert not out.exists()


def test_a_missing_key_file(run: Run, tmp_path: Path) -> None:
    argv = ["build", "--suite", SUITE, "--hidden", "--out", tmp_path / "x"]
    status, _, err = run(*argv, "--key-file", tmp_path / "none.key")
    assert status == 2
    error_line(err, "build", "cannot read the file of --key-file")
    assert not (tmp_path / "x").exists()


# --- list ----------------------------------------------------------------------------------------


def test_list(run: Run) -> None:
    status, out, err = run("list")
    assert (status, err) == (0, "")
    line = next(line for line in out.splitlines() if line.startswith(f"{SUITE}:"))
    assert line == (
        f"{SUITE}: cells L0 L1 L2 L3 L4 L4T, 6 open and 6 hidden tasks, practice, manifest complete"
    )
    status, out, _ = run("list", "--json")
    row = next(row for row in json.loads(out) if row["suite"] == SUITE)
    assert row == {
        "suite": SUITE,
        "cells": ["L0", "L1", "L2", "L3", "L4", "L4T"],
        "open": 6,
        "hidden": 6,
        "practice": True,
        "manifest": "complete",
    }


def test_list_the_tasks_of_a_suite(run: Run) -> None:
    status, out, err = run("list", "--suite", SUITE)
    assert (status, err) == (0, "")
    lines = out.splitlines()
    assert [line.partition(":")[0] for line in lines] == LABELS
    assert lines[-1] == "L4T-H01: cell L4T, level 4, split out_of_time 0.2, hidden, overrides {}"
    status, out, _ = run("list", "--suite", SUITE, "--json")
    rows = json.loads(out)
    assert [row["task"] for row in rows] == LABELS
    assert set(rows[0]) == {"task", "cell", "level", "split", "visibility", "overrides"}
    assert rows[0]["split"] == {"kind": "random", "test_size": "0.2"}


# --- build ---------------------------------------------------------------------------------------


def test_build_a_hidden_task(
    run: Run, tiny: TinyBuild, key_options: list[str], tmp_path: Path
) -> None:
    out = tmp_path / "parent" / "out"
    argv = ["build", "--suite", SUITE, "--hidden", "--tasks", "L0-H01", "--out", out, *key_options]
    status, text, err = run(*argv)
    assert (status, err) == (0, "")
    assert text == f"L0-H01 ok\nbuilt 1 tasks (0 open, 1 hidden) in {out}\n"
    built = files_below(out)
    assert {name.partition("/")[0] for name in built} == {
        "L0-H01",
        "README.txt",
        "postcodes-2000.csv.gz",
    }
    for name, data in built.items():
        assert data == (tiny.root / name).read_bytes()

    status, text, err = run(*argv)  # a second run replaces nothing
    assert (status, text) == (1, "")
    failed_line(err, "build", "pass --overwrite")
    assert files_below(out) == built
    status, text, _ = run(*argv, "--overwrite", "--quiet")
    assert (status, text) == (0, f"built 1 tasks (0 open, 1 hidden) in {out}\n")


def test_build_records_what_the_release_workflow_passes(
    run: Run, tiny: TinyBuild, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(VARIABLE, KEY_TEXT)
    lock = tmp_path / "lock.txt"
    lock.write_text("numpy\n", encoding="ascii")
    commit = "ab" * 20
    out = tmp_path / "out"
    argv = ["--all", "--archives", "--out", out, "--lock", lock, "--commit", commit]
    status, text, err = run("build", "--suite", SUITE, *argv, "--key-env", VARIABLE, "--quiet")
    assert (status, err) == (0, "")
    assert text == f"built 12 tasks (6 open, 6 hidden) in {out}\n"
    document = document_of(out)
    assert document["generator"]["commit"] == commit
    assert document["archives"] == tiny.document["archives"]
    checked = ["verify", out, "--suite", SUITE, "--all", "--files"]
    status, text, _ = run(*checked, "--manifest", out / "manifest.json", "--quiet")
    assert status == 0
    assert text.splitlines()[-1] == "verified 12 tasks: 0 mismatches"


def test_build_the_manifest_only(run: Run, tmp_path: Path) -> None:
    out = tmp_path / "out"
    status, _, err = run("build", "--suite", SUITE, "--manifest-only", "--out", out, "--quiet")
    assert (status, err) == (0, "")
    assert [path.name for path in out.iterdir()] == ["manifest.json"]
    assert document_of(out)["status"] == "open-only"


@pytest.mark.parametrize(
    ("argv", "fragment"),
    [
        (["--manifest-only", "--hidden"], "--manifest-only goes with --open"),
        (["--manifest-only", "--archives"], "--manifest-only goes with --open"),
        (["--archives", "--tasks", "L0-O01"], "does not go with --tasks"),
        (["--tasks", "L9-O01"], "task 'L9-O01' is not in suite-tiny"),
        (["--tasks", "L0-H01"], "task L0-H01 is hidden: not in --open"),
        (["--hidden"], "--hidden needs --key-file or --key-env"),
        (["--all"], "--all needs --key-file or --key-env"),
        (["--key-env", VARIABLE], "an open build takes no key"),
        (["--base-url", "http://example.org/"], "https or file URL"),
        (["--lock", "no-such-lock"], "--lock no-such-lock is not a file"),
    ],
)
def test_build_refuses_before_it_generates(
    run: Run, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: list[str], fragment: str
) -> None:
    monkeypatch.setattr(suite_cli, "build_suite", never)
    status, out, err = run("build", "--suite", SUITE, "--out", tmp_path / "x", *argv)
    assert (status, out) == (2, "")
    error_line(err, "build", fragment)
    assert not (tmp_path / "x").exists()


def test_build_refusals_of_a_real_suite(
    run: Run,
    real: tuple[SuiteDefinition, bytes],
    monkeypatch: pytest.MonkeyPatch,
    key_file: Path,
    tmp_path: Path,
) -> None:
    own = tmp_path / "own.key"
    write_key(own, real[1])
    argv = ["build", "--suite", "suite-test", "--hidden", "--out", tmp_path / "x"]
    status, _, err = run(*argv, "--key-file", key_file)
    assert status == 2
    error_line(err, "build", "the practice key is refused for suite-test")
    other = tmp_path / "other.key"
    write_key(other, generate_key())
    status, _, err = run(*argv, "--key-file", other)
    assert status == 2
    error_line(err, "build", "does not match the key commitment of suite-test")

    class Complete:
        status = "complete"

    monkeypatch.setattr(suite_cli, "packaged_manifest", lambda name: Complete())
    status, _, err = run(*argv, "--key-file", own)
    assert status == 2
    error_line(err, "build", "suite-test is complete: a hidden build is refused")
    assert not (tmp_path / "x").exists()


def test_a_failed_build_leaves_nothing_and_says_nothing(
    run: Run, monkeypatch: pytest.MonkeyPatch, key_file: Path, tmp_path: Path
) -> None:
    seed = sample_seed(task_key(PRACTICE_KEY, get_suite(SUITE).task("L0-H01")))

    def broken(*args: object, **kwargs: object) -> None:
        raise ValueError(f"no claims with seed {seed} and key {KEY_TEXT}")

    monkeypatch.setattr(suite_cli, "build_suite", broken)
    out = tmp_path / "a" / "b"
    argv = ["build", "--suite", SUITE, "--hidden", "--out", out, "--key-file", key_file]
    status, text, err = run(*argv)
    assert (status, text) == (1, "")
    assert err == "insbench suite build: task L0-H01: ValueError\n"
    assert not (tmp_path / "a").exists()


@pytest.mark.filterwarnings("always")
def test_a_warning_is_shown_by_its_class_only(
    run: Run, monkeypatch: pytest.MonkeyPatch, key_file: Path, tmp_path: Path
) -> None:
    def noisy(*args: object, **kwargs: object) -> None:
        for _ in range(2):
            warnings.warn(f"overflow with key {KEY_TEXT}", RuntimeWarning, stacklevel=1)

    monkeypatch.setattr(suite_cli, "build_suite", noisy)
    argv = ["build", "--suite", SUITE, "--hidden", "--out", tmp_path / "x"]
    status, _, err = run(*argv, "--key-file", key_file)
    assert status == 0
    assert err == "insbench suite build: warning: RuntimeWarning\n"


def test_an_interrupt(
    run: Run, monkeypatch: pytest.MonkeyPatch, key_file: Path, tmp_path: Path
) -> None:
    def interrupted(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(suite_cli, "build_suite", interrupted)
    argv = ["build", "--suite", SUITE, "--hidden", "--out", tmp_path / "x"]
    status, out, err = run(*argv, "--key-file", key_file)
    assert (status, out, err) == (130, "", "insbench: interrupted\n")
    assert not (tmp_path / "x").exists()


def test_a_defect_is_one_line(run: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> None:
        raise LookupError(f"key {KEY_TEXT}")

    monkeypatch.setattr(suite_cli, "list_suites", broken)
    assert run("list") == (1, "", "insbench suite list: error: LookupError\n")


# --- verify --------------------------------------------------------------------------------------


def test_verify_files_names_the_manifest_first(run: Run, tiny: TinyBuild) -> None:
    status, out, err = run("verify", tiny.root, "--suite", SUITE)
    assert (status, err) == (0, "")
    assert out.splitlines() == [
        f"manifest: {tiny.root / 'manifest.json'} (complete)",
        *(f"{label} ok" for label in LABELS),
        "verified 12 tasks: 0 mismatches",
    ]


def test_verify_regenerates_against_the_packaged_manifest(run: Run, key_options: list[str]) -> None:
    argv = ["verify", "--suite", SUITE, "--tasks", "L0-H01"]
    status, out, err = run(*argv, "--regenerate", *key_options)
    assert (status, err) == (0, "")
    assert out == "manifest: packaged (complete)\nL0-H01 ok\nverified 1 tasks: 0 mismatches\n"


def test_verify_reports_every_mismatch(run: Run, copied: Path) -> None:
    path = copied / "L0-H01" / "test_policies.csv.gz"
    path.write_bytes(path.read_bytes() + b"\0")
    status, out, err = run("verify", copied, "--suite", SUITE, "--quiet")
    assert (status, err) == (1, "")
    lines = out.splitlines()
    assert lines[0] == f"manifest: {copied / 'manifest.json'} (complete)"
    assert "L0-H01/test_policies.csv.gz: bytes" in lines
    assert lines[-1] == f"verified 12 tasks: {len(lines) - 2} mismatches"
    status, out, _ = run("verify", copied, "--suite", SUITE, "--open", "--tasks", "L0-O01")
    assert status == 0


def test_verify_reports_the_suite_level(run: Run, copied: Path) -> None:
    """A shared file belongs to no task, but its line and the status must not get lost."""
    (copied / "README.txt").write_text("changed", encoding="ascii")
    status, out, err = run("verify", copied, "--suite", SUITE, "--tasks", "L0-O01")
    assert (status, err) == (1, "")
    assert out.splitlines()[1:] == [
        "L0-O01 ok",
        f"{SUITE}/README.txt: bytes",
        "verified 1 tasks: 1 mismatches",
    ]


def test_verify_finds_a_manifest_that_was_changed_with_the_files(run: Run, copied: Path) -> None:
    """D-213: files and a manifest that agree with each other, but not with the package."""
    document = document_of(copied)
    entry = next(entry for entry in document["tasks"] if entry["task"] == "L0-H01")
    entry["task_commitment"] = "0" * 64
    write_manifest(copied / "manifest.json", document)
    status, out, _ = run("verify", copied, "--suite", SUITE, "--quiet")
    assert status == 1
    assert "L0-H01: descriptor" in out
    explicit = ["--manifest", copied / "manifest.json"]  # the caller's own choice of trust
    status, _, _ = run("verify", copied, "--suite", SUITE, "--quiet", *explicit)
    assert status == 0


def test_verify_finds_forged_files_behind_true_digests(
    run: Run, copied: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D-213: a manifest with every true digest, but with the SHA-256 of another file."""
    path = "L0-H01/test_policies.csv.gz"
    lines = gzip.decompress((copied / path).read_bytes()).split(b"\n")
    lines[1] = lines[1].replace(b",", b"0,", 1)  # another policy id
    data = gzip.compress(b"\n".join(lines))
    (copied / path).write_bytes(data)
    (copied / f"{SUITE}-L0-hidden.zip").unlink()  # it holds the true file
    document = document_of(copied)
    entry = next(entry for entry in document["tasks"] if entry["task"] == "L0-H01")
    record = next(record for record in entry["files"] if record["path"] == path)
    record.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    write_manifest(copied / "manifest.json", document)
    monkeypatch.setenv(VARIABLE, KEY_TEXT)
    argv = ["verify", copied, "--suite", SUITE, "--quiet", "--tasks", "L0-H01"]
    for mode in (["--files"], ["--full", "--key-env", VARIABLE]):
        status, out, err = run(*argv, *mode)
        assert (status, err) == (1, "")
        assert out.splitlines()[1:] == [
            f"{path}: exact policy_id",
            "verified 1 tasks: 1 mismatches",
        ]


def test_verify_full_without_a_key(run: Run, tiny: TinyBuild) -> None:
    status, out, _ = run("verify", tiny.root, "--suite", SUITE, "--full", "--quiet")
    assert status == 0
    assert out.splitlines()[-1] == "verified 12 tasks: 0 mismatches"
    status, out, _ = run("verify", tiny.root, "--suite", SUITE, "--full")
    assert "6 hidden tasks are checked by their files only: no key" in out


def test_verify_one_archive(run: Run, tiny: TinyBuild) -> None:
    archive = tiny.root / f"{SUITE}-L0-open.zip"
    status, out, _ = run("verify", archive, "--suite", SUITE)
    assert status == 0
    assert out.splitlines()[1:] == ["L0-O01 ok", "verified 1 tasks: 0 mismatches"]


@pytest.mark.parametrize(
    ("argv", "fragment"),
    [
        ([], "regenerating hidden tasks needs --key-file or --key-env; use --open"),
        (["--hidden"], "regenerating hidden tasks needs --key-file or --key-env; use --open"),
        (["--files"], "--files needs DIR"),
        (["--full"], "--full needs DIR"),
        (["--open", "--tasks", "L0-H01"], "task L0-H01 is hidden: not in --open"),
        (["--tasks", "L9-O01"], "'L9-O01' is not in the manifest of suite-tiny"),
        (["{tmp}/none"], "does not exist"),
        (["--manifest", "{tmp}/none.json"], "does not exist"),
    ],
)
def test_verify_refuses(
    run: Run, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: list[str], fragment: str
) -> None:
    monkeypatch.setattr("insbench.suite._build.rebuild_task", never)
    texts = [text.replace("{tmp}", str(tmp_path)) for text in argv]
    status, out, err = run("verify", *texts, "--suite", SUITE)
    assert (status, out) == (2, "")
    error_line(err, "verify", fragment)


def test_verify_needs_recorded_bytes(run: Run, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert run("build", "--suite", SUITE, "--manifest-only", "--out", out)[0] == 0
    status, text, err = run("verify", out, "--suite", SUITE)
    assert (status, text) == (2, "")
    error_line(err, "verify", f"the manifest of {SUITE} records no file bytes; use --regenerate")


def test_verify_hides_what_a_failure_says(
    run: Run, monkeypatch: pytest.MonkeyPatch, key_file: Path
) -> None:
    def broken(root: object, *, tasks: list[str], **options: object) -> list[str]:
        if tasks:
            raise ValueError(f"key {KEY_TEXT}")
        return []

    monkeypatch.setattr(suite_cli, "run_verification", broken)
    argv = ["verify", "--suite", SUITE, "--tasks", "L1-H01", "--key-file", key_file]
    status, _, err = run(*argv)
    assert (status, err) == (1, "insbench suite verify: task L1-H01: ValueError\n")


# --- fetch ---------------------------------------------------------------------------------------


def fetch_options(root: Path) -> list[object]:
    """Fetch from a directory with the manifest that lies in it."""
    manifest = root / "manifest.json"
    return ["--suite", SUITE, "--manifest", manifest, "--base-url", root.as_uri()]


def test_fetch(run: Run, tiny: TinyBuild, tmp_path: Path) -> None:
    out = tmp_path / "parent" / "out"
    status, text, err = run("fetch", "--out", out, *fetch_options(tiny.root))
    assert (status, err) == (0, "")
    assert text.splitlines()[-1] == f"fetched 12 archives (12 tasks) to {out}"
    assert files_below(out) == files_below(tiny.root)
    status, _, _ = run("verify", out, "--suite", SUITE, "--quiet")
    assert status == 0
    status, text, err = run("fetch", "--out", out, *fetch_options(tiny.root))
    assert (status, text) == (1, "")
    failed_line(err, "fetch", "pass --overwrite")
    status, _, _ = run("fetch", "--out", out, "--overwrite", *fetch_options(tiny.root))
    assert status == 0
    assert files_below(out) == files_below(tiny.root)


def test_fetch_a_selection_with_the_packaged_manifest(
    run: Run, tiny: TinyBuild, tmp_path: Path
) -> None:
    argv = ["--suite", SUITE, "--base-url", tiny.root.as_uri(), "--cells", "L0", "L4T", "--open"]
    packaged = suite_cli.packaged_manifest(SUITE)
    assert packaged is not None
    same = packaged.document["archives"] == tiny.document["archives"]
    status, _, err = run("fetch", "--out", tmp_path / "out", *argv)
    if not same:  # compressed bytes depend on the zlib of the platform
        assert status == 1
        failed_line(err, "fetch", ": bytes")
        return
    assert status == 0
    names = {path.name for path in (tmp_path / "out").iterdir()}
    assert {"L0-O01", "L4T-O01", "manifest.json", "README.txt"} < names
    assert "L0-H01" not in names


def test_fetch_refuses_other_bytes_and_leaves_nothing(
    run: Run, copied: Path, tmp_path: Path
) -> None:
    name = f"{SUITE}-L4T-hidden.zip"
    data = bytearray((copied / name).read_bytes())
    data[-1] ^= 1
    (copied / name).write_bytes(bytes(data))
    out = tmp_path / "out"
    status, _, err = run("fetch", "--out", out, *fetch_options(copied))
    assert status == 1
    assert err == f"insbench suite fetch: error: {name}: bytes\n"
    assert not out.exists()
    (copied / name).unlink()
    status, _, err = run("fetch", "--out", out, *fetch_options(copied))
    assert status == 1
    failed_line(err, "fetch", f"cannot download {name}")
    assert not out.exists()


def test_a_failed_fetch_leaves_an_earlier_one_as_it_was(
    run: Run, tiny: TinyBuild, copied: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    assert run("fetch", "--out", out, *fetch_options(tiny.root), "--cells", "L0")[0] == 0
    (out / "mine.txt").write_text("mine", encoding="ascii")
    before = files_below(out)
    again = ["fetch", "--out", out, "--overwrite", *fetch_options(copied)]
    (copied / f"{SUITE}-L4T-hidden.zip").unlink()  # the last archive: the others are extracted
    status, _, err = run(*again)
    assert status == 1
    failed_line(err, "fetch", "cannot download")
    assert files_below(out) == before
    assert not list(out.glob(".*"))

    replace = os.replace
    count = 0

    def failing(source: Any, target: Any) -> None:
        nonlocal count
        if Path(target).parent == out:
            count += 1
            if count == 3:
                raise OSError(28, "No space left on device")
        replace(source, target)

    monkeypatch.setattr("insbench.suite._build.os.replace", failing)
    status, _, err = run(
        "fetch", "--out", out, "--overwrite", *fetch_options(tiny.root), "--cells", "L0"
    )
    assert status == 1
    failed_line(err, "fetch", "No space left on device")
    assert files_below(out) == before
    assert not list(out.glob(".*"))


def test_fetch_needs_published_files_and_a_url(
    run: Run, tiny: TinyBuild, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    status, _, err = run("fetch", "--out", out, "--suite", SUITE)
    assert status == 2
    error_line(err, "fetch", "records no base URL: pass --base-url")
    monkeypatch.setattr(suite_cli, "download", never)
    for url in (
        *("http://example.org/", "ftp://example.org/", "/tmp/x", "file:///x?y"),
        *("https://", "https:///x"),  # no host
    ):
        status, _, err = run("fetch", "--out", out, "--suite", SUITE, "--base-url", url)
        assert status == 2
        error_line(err, "fetch", "https or file URL")
    status, _, err = run("fetch", "--out", out, *fetch_options(tiny.root), "--cells", "L9")
    assert status == 2
    error_line(err, "fetch", "unknown cell 'L9'")
    assert run("build", "--suite", SUITE, "--manifest-only", "--out", tmp_path / "m")[0] == 0
    status, _, err = run("fetch", "--out", out, *fetch_options(tmp_path / "m"))
    assert status == 2
    error_line(err, "fetch", f"{SUITE} has no published files yet (status open-only)")
    assert not out.exists()


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (urllib.error.HTTPError("https://x", 404, "gone", Message(), None), "HTTP status 404"),
        (urllib.error.URLError(ConnectionRefusedError(61, "refused")), "refused"),
        (urllib.error.URLError("unknown host"), "unknown host"),
        (http.client.IncompleteRead(b""), "IncompleteRead"),
        (TimeoutError("timed out"), "TimeoutError"),
        (ValueError("the download was redirected to a URL that is not https"), "not https"),
    ],
    ids=lambda value: type(value).__name__ if isinstance(value, Exception) else "",
)
def test_a_failed_download_is_one_line(
    run: Run,
    tiny: TinyBuild,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error: Exception,
    reason: str,
) -> None:
    urls: list[str] = []

    def fail(url: str, target: Path, **options: object) -> None:
        urls.append(url)
        raise error

    monkeypatch.setattr(suite_cli, "download", fail)
    argv = ["--suite", SUITE, "--manifest", tiny.root / "manifest.json"]
    base = "https://example.org/suite"
    status, out, err = run("fetch", "--out", tmp_path / "x", *argv, "--base-url", base)
    assert (status, out) == (1, "")
    failed_line(err, "fetch", reason)
    assert urls == [f"{base}/postcodes-2000.csv.gz"]  # it stops, without a second request
    assert not (tmp_path / "x").exists()


def _set(document: dict[str, Any], place: tuple[Any, ...], value: str) -> None:
    for step in place[:-1]:
        document = document[step]
    document[place[-1]] = value


@pytest.mark.parametrize(
    "place",
    [
        ("archives", 0, "name"),
        ("archives", 0, "tasks", 0),
        ("shared", 0, "path"),
        ("shared", 1, "path"),
        ("tasks", 0, "task"),
        ("tasks", 0, "files", 0, "path"),
    ],
    ids=lambda place: "-".join(map(str, place)),
)
@pytest.mark.parametrize("value", ["../evil", "L0-O01/../../evil", "{abs}/evil", "..", "a\\..\\b"])
def test_fetch_refuses_a_manifest_with_a_path_outside(
    run: Run, copied: Path, tmp_path: Path, place: tuple[Any, ...], value: str
) -> None:
    document = document_of(copied)
    _set(document, place, value.replace("{abs}", str(tmp_path)))
    (copied / "manifest.json").write_text(json.dumps(document), encoding="utf-8")
    before = files_below(tmp_path)
    status, out, err = run("fetch", "--out", tmp_path / "out", *fetch_options(copied))
    assert (status, out) == (2, "")
    error_line(err, "fetch")
    assert files_below(tmp_path) == before
    assert not (tmp_path / "out").exists()


def _member(name: str, *, link_to: str | None = None) -> Callable[[zipfile.ZipFile], None]:
    def add(archive: zipfile.ZipFile) -> None:
        info = zipfile.ZipInfo(name)
        if link_to is not None:
            info.create_system = 3
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(info, "evil" if link_to is None else link_to)

    return add


@pytest.mark.parametrize(
    "add",
    [
        _member("../evil"),
        _member("/tmp/insbench-evil"),
        _member("L0-O01/../../evil"),
        _member("L0-O01/extra.csv"),
        _member("L0-H01/task.json"),
        _member("L0-O01/link", link_to="/etc"),
    ],
    ids=["parent", "absolute", "inside", "extra", "other-task", "link"],
)
def test_fetch_refuses_an_archive_with_another_member(
    run: Run, copied: Path, tmp_path: Path, add: Callable[[zipfile.ZipFile], None]
) -> None:
    """The manifest agrees with the hostile archive: only the list of its files does not."""
    path = copied / f"{SUITE}-L0-open.zip"
    with zipfile.ZipFile(path, "a") as archive:
        add(archive)
    document = document_of(copied)
    record = document["archives"][0]
    assert record["name"] == path.name
    record["bytes"] = path.stat().st_size
    record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_manifest(copied / "manifest.json", document)
    before = files_below(tmp_path)
    status, _, err = run("fetch", "--out", tmp_path / "out", *fetch_options(copied))
    assert status == 1
    assert err == f"insbench suite fetch: error: unexpected member in {path.name}\n"
    assert files_below(tmp_path) == before
    assert not (tmp_path / "out").exists()


def test_fetch_refuses_an_archive_that_lacks_a_file(run: Run, copied: Path, tmp_path: Path) -> None:
    path = copied / f"{SUITE}-L0-hidden.zip"
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    del members["L0-H01/test_policies.csv.gz"]
    write_archive(path, members)
    document = document_of(copied)
    record = next(record for record in document["archives"] if record["name"] == path.name)
    data = path.read_bytes()
    record.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    write_manifest(copied / "manifest.json", document)
    status, _, err = run("fetch", "--out", tmp_path / "out", *fetch_options(copied))
    assert status == 1
    failed_line(err, "fetch", f"a file of the manifest is missing in {path.name}")
    assert not (tmp_path / "out").exists()


@pytest.mark.skipif(os.name != "posix", reason="symbolic links")
def test_fetch_does_not_follow_links_in_the_output_directory(
    run: Run, tiny: TinyBuild, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "task.json").write_text("mine", encoding="ascii")
    (outside / "file").write_text("mine", encoding="ascii")
    out = tmp_path / "out"
    out.mkdir()
    (out / "L0-O01").symlink_to(outside, target_is_directory=True)
    (out / "manifest.json").symlink_to(outside / "file")
    (out / "README.txt").symlink_to(outside / "new")  # dangling: `exists` would not see it
    argv = ["fetch", "--out", out, *fetch_options(tiny.root), "--cells", "L0"]
    status, _, err = run(*argv)
    assert status == 1
    failed_line(err, "fetch", "pass --overwrite")
    status, _, err = run(*argv, "--overwrite")
    assert (status, err) == (0, "")
    assert files_below(outside) == {"task.json": b"mine", "file": b"mine"}
    assert not any(path.is_symlink() for path in out.iterdir())
    assert (out / "README.txt").read_bytes() == (tiny.root / "README.txt").read_bytes()


# --- keygen, truth, reveal ------------------------------------------------------------------------


def test_keygen(run: Run, real: tuple[SuiteDefinition, bytes], tmp_path: Path) -> None:
    path = tmp_path / "new.key"
    argv = ["keygen", "--suite", "suite-test", "--out", path]
    status, out, err = run(*argv)
    assert (status, err) == (0, "")
    key = read_key(key_file=path)
    assert out == f"suite-test key commitment {key_commitment(key, 'suite-test')}\n"
    assert key.hex() not in out
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    before = path.read_bytes()
    status, out, err = run(*argv)
    assert (status, out) == (1, "")
    failed_line(err, "keygen", "it is never replaced")
    assert path.read_bytes() == before
    status, _, err = run("keygen", "--suite", "suite-test", "--out", tmp_path / "none" / "k")
    assert status == 1
    failed_line(err, "keygen", "its directory does not exist")


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (OSError(28, f"disk {KEY_TEXT}"), (1, "", "insbench suite keygen: error: OSError\n")),
        (KeyboardInterrupt(), (130, "", "insbench: interrupted\n")),
    ],
    ids=["error", "interrupt"],
)
def test_a_failed_keygen_leaves_no_key(
    run: Run,
    real: tuple[SuiteDefinition, bytes],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error: BaseException,
    expected: tuple[int, str, str],
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        assert (tmp_path / "new.key").exists()
        raise error

    monkeypatch.setattr(suite_cli, "read_key", broken)
    assert run("keygen", "--suite", "suite-test", "--out", tmp_path / "new.key") == expected
    assert not (tmp_path / "new.key").exists()


def test_keygen_refuses_a_practice_suite(run: Run, tmp_path: Path) -> None:
    status, _, err = run("keygen", "--suite", SUITE, "--out", tmp_path / "k")
    assert status == 2
    error_line(err, "keygen", "practice suites use the public practice key")
    assert not (tmp_path / "k").exists()


def test_truth(run: Run, tiny: TinyBuild, key_options: list[str], tmp_path: Path) -> None:
    out = tmp_path / "truth"
    argv = ["truth", "--suite", SUITE, "--out", out, "--tasks", "L0-H01", "L0-O01", *key_options]
    status, text, err = run(*argv)
    assert (status, err) == (0, "")
    assert text == f"L0-O01 ok\nL0-H01 ok\nwrote 2 truth tables to {out}\n"
    assert sorted(path.name for path in out.iterdir()) == [
        "L0-H01.truth.npz",
        "L0-O01.truth.npz",
    ]
    if os.name == "posix":
        assert stat.S_IMODE(out.stat().st_mode) == 0o700
        assert stat.S_IMODE((out / "L0-H01.truth.npz").stat().st_mode) == 0o600
    table = read_truth(out / "L0-H01.truth.npz")
    published = pd.read_csv(tiny.root / "L0-H01" / "test_policies.csv.gz")["policy_id"]
    np.testing.assert_array_equal(table.policy_id, published)
    status, _, err = run(*argv)
    assert status == 1
    failed_line(err, "truth", "pass --overwrite")
    assert run(*argv, "--overwrite")[0] == 0


def test_truth_never_goes_into_a_release_directory(
    run: Run, monkeypatch: pytest.MonkeyPatch, tiny: TinyBuild, key_file: Path, tmp_path: Path
) -> None:
    monkeypatch.setattr(suite_cli, "truth_table", never)
    before = files_below(tiny.root)
    partial = tmp_path / "partial"  # as `build --hidden` leaves it: no manifest.json
    shutil.copytree(tiny.root / "L1-H01", partial / "L1-H01")
    outputs = [tiny.root, tiny.root / "truth", tiny.root / "L0-H01", partial, partial / "truth"]
    for out in outputs:
        argv = ["truth", "--suite", SUITE, "--out", out, "--key-file", key_file, "--overwrite"]
        status, _, err = run(*argv)
        assert status == 2
        error_line(err, "truth", "truth files never go into a release directory")
    assert files_below(tiny.root) == before


def test_truth_needs_a_key_for_hidden_tasks_only(run: Run, tmp_path: Path) -> None:
    status, _, err = run("truth", "--suite", SUITE, "--out", tmp_path / "x")
    assert status == 2
    error_line(err, "truth", "the truth of hidden tasks needs --key-file or --key-env")
    argv = ["truth", "--suite", SUITE, "--out", tmp_path / "x", "--tasks", "L0-O01", "--quiet"]
    assert run(*argv)[0] == 0


def test_truth_writes_no_table_behind_a_closed_gate(
    run: Run, copied: Path, key_file: Path, tmp_path: Path
) -> None:
    document = document_of(copied)
    entry = next(entry for entry in document["tasks"] if entry["task"] == "L0-H01")
    record = next(r for r in entry["files"] if r["path"].endswith("test_policies.csv.gz"))
    column = next(c for c in record["columns"] if c["name"] == "exposure")
    column["digest"]["sum"] *= 1.01
    write_manifest(copied / "manifest.json", document)
    out = tmp_path / "truth"
    argv = ["truth", "--suite", SUITE, "--manifest", copied / "manifest.json", "--out", out]
    options = ["--tasks", "L0-H01", "L1-H01", "--key-file", key_file]
    status, text, err = run(*argv, *options)
    assert status == 1
    assert err.splitlines() == [
        "insbench suite truth: task L0-H01: SuiteMismatch float",
        "insbench suite truth: error: 1 of 2 tasks failed",
    ]
    assert text.splitlines()[0] == "L1-H01 ok"
    assert [path.name for path in out.iterdir()] == ["L1-H01.truth.npz"]


@pytest.mark.filterwarnings("always")
def test_truth_says_no_more_than_a_class_and_leaves_no_older_table(
    run: Run, monkeypatch: pytest.MonkeyPatch, key_file: Path, tmp_path: Path
) -> None:
    """A table of an earlier run must not be scored as if this run had made it (D-162)."""
    out = tmp_path / "truth"
    argv = ["truth", "--suite", SUITE, "--out", out, "--key-file", key_file, "--quiet"]
    assert run(*argv, "--tasks", "L0-H01", "L1-H01")[0] == 0
    table = suite_cli.truth_table

    def broken(spec: Any, *args: Any, **kwargs: Any) -> Any:
        warnings.warn(f"overflow with key {KEY_TEXT}", RuntimeWarning, stacklevel=1)
        if spec.task == "L0-H01":
            raise ValueError(f"lambda_true {KEY_TEXT}")
        return table(spec, *args, **kwargs)

    monkeypatch.setattr(suite_cli, "truth_table", broken)
    status, _, err = run(*argv, "--tasks", "L0-H01", "L1-H01", "--overwrite")
    assert status == 1
    assert err.splitlines() == [
        "insbench suite truth: warning: RuntimeWarning",
        "insbench suite truth: task L0-H01: ValueError",
        "insbench suite truth: error: 1 of 2 tasks failed",
    ]
    assert [path.name for path in out.iterdir()] == ["L1-H01.truth.npz"]


def test_hidden_truth_needs_the_generator_of_the_definition(
    run: Run,
    real: tuple[SuiteDefinition, bytes],
    entry: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Spec §14.9.7: another version of insbench makes no hidden truth of a real suite."""
    definition = real_suite(real[1], generator="9.9.9")
    monkeypatch.setattr(suite_cli, "get_suite", lambda name: definition)
    monkeypatch.setattr(suite_cli, "read_key", never)  # refused before a key is read
    monkeypatch.setattr(suite_cli, "truth_table", never)
    refusal = "suite-test is built by insbench 9.9.9 only, running "
    options = ["--suite", SUITE, "--key-env", VARIABLE, "--out", tmp_path / "x"]
    for argv in (["truth", "--tasks", "L0-H01"], ["score", entry]):
        status, out, err = run(*argv, *options)
        assert (status, out) == (2, "")
        error_line(err, str(argv[0]), refusal)
    assert not (tmp_path / "x").exists()


def test_files_are_refused_before_a_key_is_read(
    run: Run, entry: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """After the key only fixed texts may appear (spec §14.7.4)."""
    monkeypatch.setattr(suite_cli, "read_key", never)
    path = tmp_path / "L0-H01.truth.npz"
    path.write_bytes(b"mine")
    key = ["--suite", SUITE, "--key-env", VARIABLE]
    for argv in (
        ["score", entry, "--out", path],
        ["truth", "--out", tmp_path, "--tasks", "L0-H01"],
        ["reveal", "--out", path, "--confirm", SUITE, "--all-hidden"],
    ):
        status, out, err = run(*argv, *key)
        assert (status, out) == (1, "")
        failed_line(err, str(argv[0]), "error: ")
    assert path.read_bytes() == b"mine"


REVEAL = ["reveal", "--suite", SUITE, "--confirm", SUITE]


def test_reveal(run: Run, tiny: TinyBuild, key_options: list[str], tmp_path: Path) -> None:
    path = tmp_path / "reveal.json"
    status, out, err = run(*REVEAL, "--out", path, "--all-hidden", *key_options)
    assert (status, err) == (0, "")
    assert out == f"wrote {path}: 6 task keys\n"
    text = path.read_text(encoding="ascii")
    assert KEY_TEXT not in text
    document = json.loads(text)
    assert (document["schema"], document["suite"]) == ("insbench.suite.reveal/1", SUITE)
    entries = {entry["task"]: entry for entry in tiny.document["tasks"]}
    assert [record["task"] for record in document["tasks"]] == HIDDEN
    for record in document["tasks"]:
        assert set(record) == {"task", "task_key", "task_commitment", "world_attempt"}
        entry = entries[record["task"]]
        assert record["task_commitment"] == entry["task_commitment"]
        assert task_commitment(bytes.fromhex(record["task_key"])) == entry["task_commitment"]
        assert record["world_attempt"] == entry["world_attempt"]
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    status, _, err = run(*REVEAL, "--out", path, "--tasks", "L0-H01", *key_options)
    assert status == 1
    failed_line(err, "reveal", "it is never replaced")
    assert path.read_text(encoding="ascii") == text


def test_a_failed_reveal_leaves_no_file(
    run: Run, monkeypatch: pytest.MonkeyPatch, key_file: Path, tmp_path: Path
) -> None:
    path = tmp_path / "reveal.json"
    fdopen = os.fdopen

    def failing(descriptor: int, *args: Any, **kwargs: Any) -> Any:
        handle = fdopen(descriptor, *args, **kwargs)

        class Full:
            def __enter__(self) -> "Full":
                return self

            def __exit__(self, *exc: object) -> None:
                handle.close()

            def write(self, text: str) -> None:
                handle.write(text[:200])
                raise OSError(28, text)

        return Full()

    monkeypatch.setattr(suite_cli.os, "fdopen", failing)
    argv = [*REVEAL, "--out", path, "--all-hidden", "--key-file", key_file]
    assert run(*argv) == (1, "", "insbench suite reveal: error: OSError\n")
    assert not path.exists()


def test_reveal_refuses(run: Run, copied: Path, key_file: Path, tmp_path: Path) -> None:
    path = tmp_path / "reveal.json"
    key = ["--key-file", key_file]
    argv = ["reveal", "--suite", SUITE, "--out", path, "--all-hidden", *key]
    status, _, err = run(*argv, "--confirm", "suite-other")
    assert status == 2
    error_line(err, "reveal", "--confirm must repeat the name of --suite")
    status, _, err = run(*REVEAL, "--out", path, "--tasks", "L0-O01", *key)
    assert status == 2
    error_line(err, "reveal", "task L0-O01 is open: not in --hidden")
    document = document_of(copied)
    next(e for e in document["tasks"] if e["task"] == "L1-H01")["task_commitment"] = "0" * 64
    write_manifest(copied / "manifest.json", document)
    changed = ["--manifest", copied / "manifest.json"]
    status, _, err = run(*argv, "--confirm", SUITE, *changed)
    assert (status, err) == (1, "insbench suite reveal: task L1-H01: SuiteMismatch descriptor\n")
    assert not path.exists()


# --- submissions ---------------------------------------------------------------------------------


def write_csv(root: Path, folder: Path, label: str, target: str, value: float) -> None:
    """Write a constant prediction for one task, in reverse order of the ids."""
    ids = pd.read_csv(root / label / "test_policies.csv.gz")["policy_id"].to_numpy()[::-1]
    frame = pd.DataFrame({"policy_id": ids, "prediction": np.full(len(ids), value)})
    folder.mkdir(exist_ok=True)
    frame.to_csv(folder / f"{label}.{target}.csv", index=False)


@pytest.fixture
def entry(run: Run, tiny: TinyBuild, tmp_path: Path) -> Path:
    """A valid submission with the cell L0, its open task included, made with the commands."""
    csv = tmp_path / "csv"
    write_csv(tiny.root, csv, "L0-H01", "frequency", 0.06)
    write_csv(tiny.root, csv, "L0-O01", "frequency", 0.06)
    folder = tmp_path / "flat-rate"
    status, out, err = run("pack", "--from-csv", csv, "--out", folder, "--suite", SUITE)
    assert (status, err) == (0, "")
    assert out == f"wrote 2 prediction files to {folder}; next: insbench suite finalize\n"
    assert not (folder / "submission.json").exists()
    status, out, err = run("finalize", folder, *FINALIZE, "--declare", *DECLARED)
    assert (status, err) == (0, "")
    assert out == f"wrote {folder / 'submission.json'}: 2 prediction files\n"
    return folder


FINALIZE = [
    *("--suite", SUITE, "--id", "flat-rate", "--method", "Flat rate", "--author", "alice"),
    *("--track", "blind", "--licence", "CC0-1.0"),
]


def test_pack_aligns_the_rows(run: Run, tiny: TinyBuild, tmp_path: Path) -> None:
    ids = pd.read_csv(tiny.root / "L0-H01" / "test_policies.csv.gz")["policy_id"].to_numpy()
    values = np.linspace(0.01, 0.2, len(ids))
    order = np.random.default_rng(0).permutation(len(ids))
    csv = tmp_path / "csv"
    csv.mkdir()
    lines = [f"{float(ids[i])!r},{float(values[i])!r}\n" for i in order]  # an id as R may write it
    text = "policy_id,prediction\n" + "".join(lines)
    (csv / "L0-H01.frequency.csv.gz").write_bytes(gzip.compress(text.encode("ascii")))
    argv = ["pack", "--from-csv", csv, "--out", tmp_path / "s", "--suite", SUITE]
    status, _, err = run(*argv, "--suite-dir", tiny.root)
    assert (status, err) == (0, "")
    stored = np.load(tmp_path / "s" / "L0-H01.frequency.npy")
    np.testing.assert_array_equal(stored, values.astype("<f4"))


@pytest.mark.parametrize(
    ("name", "content", "fragment"),
    [
        ("L0-H01.freq.csv", "policy_id,prediction\n", "no task and target of suite-tiny"),
        ("L9-H01.frequency.csv", "policy_id,prediction\n", "no task and target of suite-tiny"),
        ("notes.txt", "", "unexpected file 'notes.txt'"),
        ("L0-H01.frequency.csv", "id,prediction\n1,0.1\n", "exactly policy_id,prediction"),
        ("L0-H01.frequency.csv", "policy_id,prediction\n1,2,0.1\n", "exactly policy_id"),
        ("L0-H01.frequency.csv", "policy_id,prediction\n1.5,0.1\n", "whole numbers"),
        ("L0-H01.frequency.csv", "policy_id,prediction\n1,0.1\n", "L0-H01"),
        pytest.param(
            "L0-H01.frequency.csv",
            f"policy_id,prediction\n{'9' * 400},0.1\n",
            "whole numbers",
            id="beyond the floats",
        ),
        pytest.param(
            "L0-H01.frequency.csv",
            f"policy_id,prediction\n1,{'9' * 400}\n",
            "L0-H01",
            id="a prediction beyond the floats",
        ),
        ("L0-H01.frequency.csv", "", "L0-H01.frequency.csv"),
        ("L0-H01.frequency.csv.gz", "plain", "not a gzip file"),
        (None, "", "holds no <task>.<target>.csv file"),
    ],
)
def test_pack_refuses(
    run: Run, tmp_path: Path, name: str | None, content: str, fragment: str
) -> None:
    csv = tmp_path / "csv"
    csv.mkdir()
    if name is not None:
        (csv / name).write_text(content, encoding="ascii")
    status, _, err = run("pack", "--from-csv", csv, "--out", tmp_path / "s", "--suite", SUITE)
    assert status == 2
    error_line(err, "pack", fragment)
    assert not (tmp_path / "s").exists()


def test_a_missing_directory_is_status_1(run: Run, tmp_path: Path) -> None:
    none = tmp_path / "none"
    for argv in (
        ["pack", "--from-csv", none, "--out", tmp_path / "s"],
        ["finalize", none, "--licence", "CC0-1.0"],
        ["check-submission", none],
        ["score", none, "--out", tmp_path / "s", "--part", "open"],
        ["check-submission", tmp_path, "--suite-dir", none],
    ):
        status, _, err = run(*argv, "--suite", SUITE)
        assert status == 1
        failed_line(err, str(argv[0]), "error: cannot read")


def test_finalize_names_what_the_first_call_needs(
    run: Run, tiny: TinyBuild, tmp_path: Path
) -> None:
    folder = tmp_path / "flat-rate"
    folder.mkdir()
    status, _, err = run("finalize", folder, "--suite", SUITE, "--licence", "CC0-1.0")
    assert status == 2
    error_line(err, "finalize", "the first call needs --id, --method, --author, --track")
    status, _, err = run("finalize", folder, *FINALIZE, "--declare", *DECLARED[:3])
    assert status == 2
    error_line(err, "finalize", ": uses_external_data, per_task_manual_tuning (see")
    for item in ("uses_open_truth=yes", "derived_from=true", "other=true", "uses_open_truth"):
        status, _, err = run("finalize", folder, *FINALIZE, "--declare", item)
        assert status == 2
        error_line(err, "finalize", "--declare expects KEY=true or KEY=false")
    twice = ["--declare", "uses_open_truth=true", "--declare", "uses_open_truth=false"]
    status, _, err = run("finalize", folder, *FINALIZE, *twice)
    assert status == 2
    error_line(err, "finalize", "--declare gives uses_open_truth more than once")
    assert not any(folder.iterdir())


def test_finalize_keeps_what_is_not_given(run: Run, entry: Path) -> None:
    path = entry / "submission.json"
    first = json.loads(path.read_text(encoding="utf-8"))
    argv = ["finalize", entry, "--suite", SUITE, "--licence", "CC0-1.0"]
    assert run(*argv)[0] == 0
    assert json.loads(path.read_text(encoding="utf-8")) == first
    changes = ["--method", "Flat rate 2", "--team", "A team"]
    assert run(*argv, *changes, "--declare", "per_task_manual_tuning=false")[0] == 0
    second = json.loads(path.read_text(encoding="utf-8"))
    assert (second["method"], second["team"]) == ("Flat rate 2", "A team")
    assert second["declarations"] == {**first["declarations"], "per_task_manual_tuning": False}
    assert second["authors"] == ["alice"]
    assert run(*argv, "--team", "")[0] == 0
    assert json.loads(path.read_text(encoding="utf-8")).get("team") is None
    for authors in (None, 5, "alice"):
        path.write_text(json.dumps({**first, "authors": authors}), encoding="utf-8")
        status, _, err = run(*argv)
        assert status == 2
        error_line(err, "finalize", "holds no list of authors: give --author")
        assert run(*argv, "--author", "alice")[0] == 0
    path.write_text("{", encoding="ascii")
    status, _, err = run(*argv)
    assert status == 2
    error_line(err, "finalize", "cannot be refreshed")


def test_check_submission(run: Run, entry: Path) -> None:
    status, out, err = run("check-submission", entry, "--suite", SUITE)
    assert (status, err) == (0, "")
    assert out == "valid: 2 files, cells L0 frequency (hidden, open)\n"
    status, out, _ = run("check-submission", entry, "--suite", SUITE, "--json")
    assert status == 0
    assert json.loads(out) == {"valid": True, "problems": [], "open": {}}


def test_check_submission_scores_the_open_tasks(run: Run, entry: Path) -> None:
    status, out, _ = run("check-submission", entry, "--suite", SUITE, "--score-open")
    assert status == 0
    lines = out.splitlines()
    assert re.fullmatch(r"L0-O01 frequency: Score -?\d\.\d{4}", lines[1])
    assert lines[2].startswith("L0 frequency, open tasks: Score ")
    status, out, _ = run("check-submission", entry, "--suite", SUITE, "--score-open", "--json")
    assert status == 0
    document = json.loads(out)
    assert list(document["open"]["frequency"]) == ["L0"]


def test_check_submission_prints_every_problem(run: Run, entry: Path) -> None:
    (entry / "L0-H01.frequency.npy").write_bytes(b"short")
    (entry / "notes.txt").write_text("x", encoding="ascii")
    status, out, err = run("check-submission", entry, "--suite", SUITE)
    assert (status, err) == (2, "")
    lines = out.splitlines()
    assert len(lines) >= 1
    assert all(re.match(r"E[123]\d\d ", line) for line in lines)
    status, out, _ = run("check-submission", entry, "--suite", SUITE, "--json")
    assert status == 2
    document = json.loads(out)
    assert document["valid"] is False
    assert [f"{code} {message}" for code, message in document["problems"]] == lines


def test_an_open_only_manifest_asks_for_the_fetched_suite(
    run: Run, entry: Path, tmp_path: Path
) -> None:
    only = tmp_path / "open-only"
    assert run("build", "--suite", SUITE, "--manifest-only", "--out", only, "--quiet")[0] == 0
    options = ["--suite", SUITE, "--suite-dir", only]
    csv = tmp_path / "csv"
    for argv in (
        ["check-submission", entry],
        ["check-submission", entry, "--json"],
        ["finalize", entry, "--licence", "CC0-1.0"],
        ["score", entry, "--out", tmp_path / "s", "--part", "open"],
        ["pack", "--from-csv", csv, "--out", tmp_path / "s"],
    ):
        status, out, err = run(*argv, *options)
        assert (status, out) == (2, "")
        error_line(err, str(argv[0]), "status open-only", "pass --suite-dir DIR of the fetched")


def test_score(run: Run, entry: Path, key_options: list[str], tmp_path: Path) -> None:
    path = tmp_path / "scores.json"
    argv = ["score", entry, "--suite", SUITE, "--out", path]
    status, out, err = run(*argv, *key_options)
    assert (status, out, err) == (0, f"wrote {path}\n", "")
    scores = json.loads(path.read_text(encoding="ascii"))
    assert set(scores) == {"hidden", "open"}
    assert list(scores["hidden"]) == ["frequency"]
    assert list(scores["hidden"]["frequency"]) == ["L0"]
    status, _, err = run(*argv, *key_options)
    assert status == 1
    failed_line(err, "score", "it is never replaced")


def test_score_parts(run: Run, entry: Path, tmp_path: Path) -> None:
    argv = ["score", entry, "--suite", SUITE, "--out"]
    assert run(*argv, tmp_path / "open.json", "--part", "open")[0] == 0
    assert set(json.loads((tmp_path / "open.json").read_text(encoding="ascii"))) == {"open"}
    for part in ("hidden", "both"):
        status, _, err = run(*argv, tmp_path / "x.json", "--part", part)
        assert status == 2
        error_line(err, "score", f"--part {part} needs --key-file or --key-env")
    assert not (tmp_path / "x.json").exists()


@pytest.mark.filterwarnings("always")
@pytest.mark.parametrize("run_id", ["51234567890", "x; rm", None])
def test_score_status_3_prints_the_text_of_e900_only(
    run: Run,
    entry: Path,
    monkeypatch: pytest.MonkeyPatch,
    key_file: Path,
    tmp_path: Path,
    run_id: str | None,
) -> None:
    monkeypatch.delenv("GITHUB_RUN_ID", raising=False)
    if run_id is not None:
        monkeypatch.setenv("GITHUB_RUN_ID", run_id)

    def broken(*args: object, **kwargs: object) -> None:
        warnings.warn(f"key {KEY_TEXT}", RuntimeWarning, stacklevel=1)
        raise SuiteMismatch("L0-H01", "float", "test_policies.csv.gz", "exposure")

    monkeypatch.setattr(suite_cli, "truth_table", broken)
    path = tmp_path / "scores.json"
    argv = ["score", entry, "--suite", SUITE, "--out", path, "--key-file", key_file]
    status, out, err = run(*argv)
    assert (status, out) == (3, "")
    shown = run_id if run_id == "51234567890" else "local"
    assert err == (
        f"E900 internal scoring error in run {shown}; nothing was scored and no quota was used. "
        "The maintainers see this run\n"
    )
    assert not path.exists()


def test_score_refuses_an_invalid_submission(
    run: Run, entry: Path, monkeypatch: pytest.MonkeyPatch, key_file: Path, tmp_path: Path
) -> None:
    monkeypatch.setattr(suite_cli, "read_key", never)  # refused before a key is read
    (entry / "submission.json").unlink()
    argv = ["score", entry, "--suite", SUITE, "--out", tmp_path / "s", "--key-file", key_file]
    status, out, err = run(*argv)
    assert (status, err) == (2, "")
    assert out.startswith("E101 ")


# --- the whole program ---------------------------------------------------------------------------


def test_as_a_program(key_file: Path, tmp_path: Path) -> None:
    """A real process: the status reaches the shell and nothing else is printed."""

    def call(*argv: object) -> subprocess.CompletedProcess[str]:
        command = [sys.executable, "-m", "insbench", "suite", *map(str, argv)]
        return subprocess.run(command, capture_output=True, text=True, check=False)

    done = call("truth", "--suite", SUITE, "--out", tmp_path / "t", "--tasks", "L0-H01")
    assert done.returncode == 2
    done = call(
        *("truth", "--suite", SUITE, "--out", tmp_path / "t", "--tasks", "L0-H01"),
        *("--key-file", key_file, "--quiet"),
    )
    assert (done.returncode, done.stderr) == (0, "")
    assert done.stdout == f"wrote 1 truth tables to {tmp_path / 't'}\n"


class Leaving(io.StringIO):
    """A standard output whose reader goes after some lines, buffered like a pipe."""

    def __init__(self, lines: int, error: OSError) -> None:
        super().__init__()
        self.lines, self.error = lines, error

    def flush(self) -> None:
        if self.getvalue().count("\n") > self.lines:
            raise self.error


GONE = [
    BrokenPipeError(errno.EPIPE, "Broken pipe"),
    OSError(errno.EINVAL, "Invalid argument"),  # Windows
]


@pytest.mark.parametrize("error", GONE, ids=["posix", "windows"])
@pytest.mark.parametrize(
    ("argv", "lines"),
    [
        (["verify", "DIR"], 0),
        (["verify", "DIR"], 1),  # head -1
        (["verify", "DIR"], 13),  # every "ok" is out, the summary is not
        (["verify", "DIR", "--quiet"], 1),
        (["verify", "DIR", "--full", "--tasks", "L0-O01"], 1),
        (["list"], 0),
        (["list", "--suite", SUITE, "--json"], 0),
    ],
)
def test_a_reader_that_leaves_is_no_fault_of_the_files(
    tiny: TinyBuild,
    capfd: pytest.CaptureFixture[str],  # before monkeypatch, which restores its stdout
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    lines: int,
    error: OSError,
) -> None:
    """As in ``insbench suite verify DIR | head -1`` (D-245)."""
    argv = [str(tiny.root) if part == "DIR" else part for part in argv]
    if argv[0] == "verify":
        argv += ["--suite", SUITE]
    monkeypatch.setattr(sys, "stdout", Leaving(lines, error))
    assert main(["suite", *argv]) == 1
    assert capfd.readouterr().err == ""


@pytest.mark.parametrize("error", GONE, ids=["posix", "windows"])
def test_a_command_that_writes_files_says_that_it_stopped(
    tiny: TinyBuild,
    key_file: Path,
    capfd: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error: OSError,
) -> None:
    """`build` and `fetch` stop with DIR as it was; at the last line the files are complete."""
    build = ["build", "--suite", SUITE, "--tasks", "L0-O01"]
    fetch = ["fetch", "--suite", SUITE, "--manifest", str(tiny.root / "manifest.json")]
    fetch += ["--base-url", tiny.root.as_uri() + "/", "--cells", "L0", "--open"]
    truth = ["truth", "--suite", SUITE, "--tasks", "L0-H01", "--key-file", str(key_file)]
    for command in (build, fetch, truth):
        out = tmp_path / command[0]
        for lines in (0, 1):  # the progress line, the last line
            monkeypatch.setattr(sys, "stdout", Leaving(lines, error))
            assert main(["suite", *command, "--out", str(out)]) == 1
            assert capfd.readouterr().err == (
                f"insbench suite {command[0]}: error: cannot write the output: {error.strerror}\n"
            )
            if command is not truth:  # it keeps what it has written, as after any failure
                assert out.exists() is bool(lines)
            shutil.rmtree(out, ignore_errors=True)


@pytest.mark.parametrize("error", GONE, ids=["posix", "windows"])
def test_no_master_key_stays_without_its_commitment(
    capfd: pytest.CaptureFixture[str],  # before `real`, which asks for monkeypatch
    real: tuple[SuiteDefinition, bytes],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error: OSError,
) -> None:
    monkeypatch.setattr(sys, "stdout", Leaving(0, error))
    out = tmp_path / "new.key"
    assert main(["suite", "keygen", "--suite", "suite-test", "--out", str(out)]) == 1
    message = f"insbench suite keygen: error: cannot write the output: {error.strerror}\n"
    assert capfd.readouterr().err == message
    assert not out.exists()


@pytest.mark.parametrize("error", GONE, ids=["posix", "windows"])
def test_no_revealed_keys_stay_unreported(
    tiny: TinyBuild,
    key_file: Path,
    capfd: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error: OSError,
) -> None:
    manifest, out = tiny.root / "manifest.json", tmp_path / "reveal.json"
    argv = [*REVEAL, "--all-hidden", "--manifest", str(manifest), "--key-file", str(key_file)]
    monkeypatch.setattr(sys, "stdout", Leaving(0, error))
    assert main(["suite", *argv, "--out", str(out)]) == 1
    message = f"insbench suite reveal: error: cannot write the output: {error.strerror}\n"
    assert capfd.readouterr().err == message
    assert not out.exists()


def test_an_output_that_cannot_be_written_is_named(
    capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    full = OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(sys, "stdout", Leaving(0, full))
    assert main(["suite", "list"]) == 1
    message = "insbench suite list: error: cannot write the output: No space left on device\n"
    assert capfd.readouterr().err == message


@pytest.mark.parametrize("errors", ["apart", "same pipe"])  # `| head -1` and `2>&1 | head -1`
@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (["list"], 1),
        (["verify", "DIR"], 1),
        (["verify", "DIR", "--quiet"], 1),
        (["build", "--out", "NEW", "--tasks", "L0-O01"], 1),
        (["verify", "--files"], 2),  # a refusal keeps its status
    ],
)
def test_a_real_pipe_without_a_reader(
    tiny: TinyBuild, tmp_path: Path, command: list[str], expected: int, errors: str
) -> None:
    """The interpreter has nothing left to write at exit: no message of its own, no status 120."""
    places = {"DIR": str(tiny.root), "NEW": str(tmp_path / "new")}
    argv = [sys.executable, "-m", "insbench", "suite", *(places.get(p, p) for p in command)]
    if command != ["list"]:
        argv += ["--suite", SUITE]
    reading, writing = os.pipe()
    os.close(reading)
    try:
        stderr = subprocess.PIPE if errors == "apart" else writing
        done = subprocess.run(argv, stdout=writing, stderr=stderr, text=True, check=False)
    finally:
        os.close(writing)
    assert done.returncode == expected
    if errors == "apart":
        assert "BrokenPipeError" not in done.stderr
        assert len(done.stderr.splitlines()) == (command[0] == "build" or expected == 2)
    assert not (tmp_path / "new").exists()


def _options() -> Iterator[tuple[str, str]]:
    """Yield every option of every suite command."""
    parser = _build_parser()
    action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    suite = action.choices["suite"]
    nested = next(a for a in suite._actions if isinstance(a, argparse._SubParsersAction))
    for command, sub in nested.choices.items():
        for option in sub._option_string_actions:
            yield command, option


def test_no_option_takes_a_key_and_commands_that_need_one_offer_both() -> None:
    options: dict[str, set[str]] = {}
    for command, option in _options():
        options.setdefault(command, set()).add(option)
    with_key = {command for command, names in options.items() if "--key-file" in names}
    assert with_key == {"build", "verify", "truth", "reveal", "score"}
    for names in options.values():
        assert "--key" not in names
        assert ("--key-file" in names) == ("--key-env" in names)
