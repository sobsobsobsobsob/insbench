"""The rehearsal (spec §14.9.12): participant, bot and site on one machine.

``suite-tiny`` is rehearsed once for the whole module and its directory is kept: then
each check has to fail on a copy in which one thing is wrong. ``suite-practice`` needs
``--runslow``.
"""

import dataclasses
import gzip
import json
import os
import re
import shutil
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from leaderboard import rehearsal
from leaderboard.ledger import BRANCH, LedgerError, file_bytes, read_events, results_directory
from leaderboard.quotas import stale_event
from leaderboard.rehearsal import CASES, CHECKS, COMMANDS, RehearsalError, Stage, main, rehearse

pytestmark = [
    pytest.mark.skipif(os.name == "nt", reason="the bot runs on Linux; the rehearsal needs POSIX"),
    pytest.mark.skipif(shutil.which("git") is None, reason="needs git"),
]

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
KEY = bytes(range(32))
"""The public practice key."""


@pytest.fixture(scope="module")
def played(tmp_path_factory: pytest.TempPathFactory) -> Stage:
    """Return a finished rehearsal of ``suite-tiny``, which nobody may change."""
    pytest.importorskip("statsmodels")  # the participant fits a GLM
    return rehearse(tmp_path_factory.mktemp("rehearsal"), "suite-tiny")


@pytest.fixture
def stage(played: Stage, tmp_path: Path) -> Stage:
    """Return a copy of the rehearsal with what the checks but the search for secrets read."""
    root = tmp_path / "copy"
    root.mkdir()
    for name in ("base.git", "pulls", "runs", "comments", "truth"):
        shutil.copytree(played.root / name, root / name)
    for name in ("main/leaderboard/rules", "jobs/site/work/docs"):
        shutil.copytree(played.root / name, root / name)
    shutil.copy(played.root / "accounts.json", root)
    return Stage.load(root)


# --- the rehearsal ---------------------------------------------------------------------


def test_a_round_on_suite_tiny_is_rehearsed(played: Stage) -> None:
    """Every step ran and every check passed: `rehearse` raises otherwise."""
    names = [step.name.split()[0] for step in played.steps]
    for name in ("plan", "validate", "reserve", "truth", "score", "record", "check-pr", "site"):
        assert name in names
    assert len(list(played.release.glob("*.zip"))) + len(list(played.release.glob("*.gz"))) > 0


def test_the_cases_are_those_of_the_spec() -> None:
    codes = {case.submission_id: case.codes for case in CASES}
    assert codes["broken-files"] == ("E102", "E302")
    assert codes["fourth-entry"] == ("E501",)
    assert codes["broken-commit"] == codes["deleted-fork"] == ("E499",)
    assert codes["check-of-another"] == codes["new-account"] == ("E504",)
    stale = [case.number for case in CASES if case.outcome == "stale"]
    first_valid = next(case for case in CASES[1:] if case.outcome == "scored")
    assert len(stale) == 25
    assert max(stale) < first_valid.number
    assert [case.number for case in CASES] == list(range(1, len(CASES) + 1))
    assert sum(case.login == "alice" and case.outcome == "scored" for case in CASES) == 3


@pytest.mark.parametrize("days", [30, 75])
def test_the_past_of_the_rehearsal_is_stale_under_any_limit(tmp_path: Path, days: int) -> None:
    now = datetime(2027, 2, 1, tzinfo=UTC)
    stage = Stage(tmp_path, "suite-tiny")
    rehearsal._found_main(stage)
    path = stage.root / "main" / "leaderboard" / "rules" / "suite-tiny.json"
    path.write_bytes(file_bytes({**json.loads(path.read_bytes()), "stale_days": days}))
    past = [case for case in CASES if case.outcome == "stale"]
    for case in past:
        rehearsal._open_pull_request(stage, case, now)
    rehearsal._write_past(stage, now)
    stage.checkout(tmp_path / "ledger", f"refs/heads/{BRANCH}")
    events = read_events(tmp_path / "ledger", stage.suite)
    assert len(events) == len(past)
    for case in past:
        pull = stage.forge.pull_request(case.number)
        found = stale_event(
            events,
            rehearsal._rules(stage),
            pull_request=case.number,
            head_sha=pull.head_sha,
            now=now,
        )
        assert found is not None
        assert pull.created_at < found.at


def test_the_key_is_in_the_environment_of_truth_alone(played: Stage) -> None:
    holders = [
        step.name
        for step in played.steps
        if any(KEY.hex() in value for value in step.environment.values())
    ]
    assert holders == ["truth 101", "truth 102"]


@pytest.mark.slow
def test_a_round_on_suite_practice_is_rehearsed(tmp_path: Path) -> None:
    """Through the command line, which leaves nothing of the 720 MB behind."""
    assert main(["--workdir", str(tmp_path), "--suite", "suite-practice"]) == 0
    assert list(tmp_path.iterdir()) == []


# --- each check finds what it is for ---------------------------------------------------


def _change_step(stage: Stage, name: str, **changes: object) -> None:
    [index] = [i for i, step in enumerate(stage.steps) if step.name == name]
    stage.steps[index] = dataclasses.replace(stage.steps[index], **changes)  # type: ignore[arg-type]


def _key_for_score(stage: Stage) -> None:
    _change_step(stage, "score 102", environment={"SOMETHING": KEY.hex()})


def _key_in_an_argument(stage: Stage) -> None:
    _change_step(stage, "suite build", arguments=("--key", KEY.hex()))


def _chatty_truth(stage: Stage) -> None:
    _change_step(stage, "truth 102", out="truth step done\nL0-H01\n")


def _second_comment(stage: Stage) -> None:
    path = stage.root / "comments" / "28.jsonl"
    path.write_bytes(path.read_bytes() * 2)


def _open_scored_pull_request(stage: Stage) -> None:
    stage.forge.reopen(28)


def _other_expectation(stage: Stage) -> None:
    path = stage.answers / "answers.json"
    document = json.loads(path.read_text(encoding="ascii"))
    document["scores"]["reference-row"]["hidden"]["frequency"]["L0"]["L0-H01"] += 0.01
    path.write_text(json.dumps(document), encoding="ascii")


def _late_comment(stage: Stage) -> None:
    (stage.root / "comments" / "99.jsonl").write_bytes(b"{}\n")


def _late_reference(stage: Stage) -> None:
    stage.states[1]["refs/heads/other"] = "0" * 40


def _changed_result(stage: Stage) -> None:
    clone = stage.root / "clone"
    stage.checkout(clone, "refs/heads/leaderboard-data", depth=0)
    path = results_directory(clone, stage.suite) / "poisson-glm.json"
    path.write_bytes(path.read_bytes().replace(b"Poisson", b"poisson"))
    stage.git(clone, "commit", "--quiet", "--all", "--message", "leaderboard: record 104/1")
    stage.git(clone, "push", "--quiet", "origin", "HEAD:refs/heads/leaderboard-data")


def _loose_text(stage: Stage) -> None:
    path = stage.root / "comments" / "31.jsonl"
    comment = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(comment, str)
    path.write_text(json.dumps(comment + "\n\n@alice") + "\n", encoding="utf-8")


def _raw_page(stage: Stage) -> None:
    page = stage.site / "index.md"
    text = page.read_text(encoding="utf-8")
    page.write_text(text.replace("&lt;b&gt;Eve", "<b>Eve", 1), encoding="utf-8")


def _raw_csv(stage: Stage) -> None:
    table = stage.site / "leaderboard.csv"
    text = table.read_text(encoding="utf-8")
    assert "'=1+1" in text
    table.write_text(text.replace("'=1+1", "=1+1"), encoding="utf-8")


def _silent_about_the_copy(stage: Stage) -> None:
    path = stage.root / "comments" / "38.jsonl"
    text = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(text.replace("files agree", "files")) + "\n", encoding="utf-8")


def _silent_page(stage: Stage) -> None:
    page = stage.site / "index.md"
    text = page.read_text(encoding="utf-8")
    assert "files agree with" in text
    page.write_text(text.replace("files agree with", "files"), encoding="utf-8")


@pytest.mark.parametrize(
    ("check", "tamper", "message"),
    [
        ("steps", _key_for_score, "the environment of score 102"),
        ("steps", _key_in_an_argument, "an argument of suite build holds the key"),
        ("steps", _chatty_truth, "truth 102 printed something else"),
        ("decisions", _second_comment, "pull request 28 has 2 comments"),
        ("decisions", _open_scored_pull_request, "pull request 28 is open"),
        ("scores", _other_expectation, "the Scores of reference-row"),
        ("last sweep", _late_comment, "after the last sweep"),
        ("last sweep", _late_reference, "the last sweep wrote refs/heads/other"),
        ("ledger commits", _changed_result, "does more than add files"),
        ("ledger MAC", _changed_result, "the ledger does not verify"),
        ("comments", _loose_text, "the comment on pull request 31 has text outside its fence"),
        ("site", _raw_page, "elements \\['b'\\]"),
        ("site", _raw_csv, "the CSV has another method"),
        ("comments", _silent_about_the_copy, "the comment does not name the entry copied"),
        ("site", _silent_page, "the page does not name the entry copied"),
    ],
)
def test_a_check_fails_when_its_property_is_broken(
    stage: Stage, check: str, tamper: Callable[[Stage], None], message: str
) -> None:
    CHECKS[check](stage)
    if "ledger" in vars(stage):  # checked out by the first call
        del stage.ledger
    tamper(stage)
    with pytest.raises(RehearsalError, match=message):
        CHECKS[check](stage)


def test_a_verification_that_finds_nothing_is_found(
    stage: Stage, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rehearsal, "verify_ledger", lambda *args: None)
    with pytest.raises(RehearsalError, match="a flipped bit at byte 0"):
        CHECKS["ledger MAC"](stage)


def test_a_verification_that_says_more_is_found(
    stage: Stage, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def verify(*args: object) -> None:
        calls.append(args)
        if len(calls) > 2:
            raise LedgerError("the MAC should be 00")

    monkeypatch.setattr(rehearsal, "verify_ledger", verify)
    with pytest.raises(RehearsalError, match="more than it may"):
        CHECKS["ledger MAC"](stage)


# --- the search for secrets ------------------------------------------------------------


@pytest.fixture(scope="module")
def secrets(played: Stage) -> "rehearsal._Secrets":
    return rehearsal._Secrets(played)


def test_every_secret_is_found_in_its_forms(played: Stage, secrets: "rehearsal._Secrets") -> None:
    from insbench.suite import get_suite
    from insbench.suite._keys import ledger_key, sample_seed, task_key, world_seed

    values = [KEY, ledger_key(KEY, "suite-tiny")]
    seeds = []
    for spec in get_suite("suite-tiny").select(visibility="hidden"):
        secret = task_key(KEY, spec)
        values.append(secret)
        seeds += [sample_seed(secret), world_seed(secret, 0), world_seed(secret, 15)]
    assert len(values) == 8
    for value in values:
        for text in (value.hex(), value.hex().upper(), repr(value), f"x{value.hex()}00"):
            assert secrets.find(text.encode("ascii")) is not None
        assert secrets.find(b"\0" + value + b"\0") is not None
    for seed in seeds:
        for text in (f"seed={seed}", f"{seed:x}", f"0x{seed:032X}", f"[{seed}, 1]"):
            assert secrets.find(text.encode("ascii"), published=True) is not None
    assert secrets.find(b"0123456789abcdef" * 8) is None


def test_every_truth_value_is_found_by_its_digits(
    played: Stage, secrets: "rehearsal._Secrets"
) -> None:
    import numpy as np

    from insbench.suite._truth import read_truth

    for path in played.answers.glob("*.truth.npz"):
        table = read_truth(path)
        for values in (table.lambda_true, table.mu_true, table.pp_true):
            for value in values[::50].tolist():
                for text in (repr(value), f"{value:.13g}", f"{value:.15e}", f"x,{value:.16g},y"):
                    assert secrets.find(text.encode("ascii")) is not None, text
                # What a record may hold: the sketch of a prediction, stored as float32.
                rounded = float(np.float32(value))
                assert secrets.find(repr(rounded).encode("ascii")) is None, value
                assert secrets.find(f"{value:.6g}".encode("ascii")) is None, value


def test_unrounded_hidden_scores_are_found(played: Stage, secrets: "rehearsal._Secrets") -> None:
    answers = json.loads((played.answers / "answers.json").read_text(encoding="ascii"))
    score = answers["scores"]["allowed-account"]["hidden"]["frequency"]["L1"]["L1-H01"]
    assert 0.1 < score < 0.99
    assert secrets.find(repr(score).encode("ascii")) is not None
    assert secrets.find(f"{score:.2f}".encode("ascii")) is None
    digits = repr(score)[2:12]
    assert secrets.find(digits.encode("ascii")) is not None
    assert secrets.find(f"commit {digits:a<40}\n".encode("ascii")) is None  # part of a hash


def test_zeros_at_the_end_do_not_hide_a_number() -> None:
    for length in (12, 15):
        assert rehearsal._digits(1492.4629312000002, length) == {b"14924629312"}
    assert rehearsal._digits(0.0123456789012345, 12) == {b"123456789012"}
    assert rehearsal._digits(0.0123456789019999, 12) == {b"123456789019", b"12345678902"}
    assert rehearsal._digits(2.0 / 3.0, 12) == {b"666666666666", b"666666666667"}
    assert rehearsal._digits(0.25, 12) == set()
    assert rehearsal._digits(0.25000000000000006, 12) == set()


@pytest.mark.parametrize(
    ("published", "true"),
    [
        ("-0.28236990692711483", 282.3699069271145),
        ("-1.611832612737678", 1611.8326127376658),
    ],
)
def test_only_the_known_coincidences_are_no_leak(
    played: Stage, published: str, true: float
) -> None:
    """The published number passes; the true value it resembles is found (D-252)."""
    from insbench.suite._truth import read_truth

    secrets, what = rehearsal._Secrets(played), "a value of a hidden task"
    for length in (12, 15):
        secrets.numbers[length].update(dict.fromkeys(rehearsal._digits(true, length), what))
    row = f"6555,0.5,{published},1.25\n"
    # The last digit of the published number may be another one on another machine.
    for text in (row, published, row.replace(published, published[:-1] + "9")):
        assert secrets.find(text.encode("ascii"), published=True) is None
    # Outside the release files the number has no business, so it still counts there.
    assert secrets.find(row.encode("ascii")) == what
    for text in (
        repr(true),
        repr(-true),
        repr(true / 1000),
        f"{true:.12f}",
        published.removeprefix("-"),
        published.replace("-", "-0"),
        row + repr(true),
        repr(true) + row,
    ):
        assert secrets.find(f"1,{text},2".encode("ascii"), published=True) == what
    # No other number with a minus sign is left out, neither below one nor above.
    table = read_truth(played.answers / "L0-H01.truth.npz")
    for other in (table.lambda_true[7], table.mu_true[7]):
        assert secrets.find(f"1,-{float(other)!r},2".encode("ascii"), published=True) is not None


def test_a_leak_is_found_wherever_it_is(played: Stage, tmp_path: Path) -> None:
    """In a file, packed, in a git object that nothing refers to, and in an output."""
    root = tmp_path / "copy"
    (root / "release").mkdir(parents=True)
    shutil.copytree(played.truth, root / "truth")
    shutil.copytree(played.base, root / "base.git")
    stage = Stage.load(root)
    leaks = rehearsal._leaks
    assert list(leaks(stage)) == []

    from insbench.suite._truth import read_truth

    table = read_truth(stage.answers / "L0-H01.truth.npz")
    text = f"policy,rate\n1,{float(table.lambda_true[7])!r}\n".encode("ascii")
    (root / "release" / "table.csv").write_bytes(text)
    with gzip.open(root / "release" / "table.csv.gz", "wb") as packed:
        packed.write(text)
    with zipfile.ZipFile(root / "release" / "tables.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("table.csv.gz", (root / "release" / "table.csv.gz").read_bytes())
    (root / "logs").mkdir()
    (root / "logs" / "trace.txt").write_text(KEY.hex(), encoding="ascii")
    # The key file is known by its name and its content: a copy elsewhere is a leak.
    shutil.copy(rehearsal.KEY_FILE, root / "logs" / "other.key")
    blob = stage.git(stage.base, "hash-object", "-w", "--stdin", data=b"x" + text)
    _change_step(stage, "score 102", err=KEY.hex())

    found = {line.partition(" holds ")[0] for line in leaks(stage)}
    assert found == {
        "release/table.csv",
        "release/table.csv.gz, unpacked",
        "release/tables.zip, table.csv.gz, unpacked",
        "logs/trace.txt",
        "logs/other.key",
        f"base.git: the blob {blob}",
        "the error output of score 102",
    }
    with pytest.raises(RehearsalError, match="7 leaks, the first: "):
        CHECKS["secrets"](stage)


# --- the commands ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("workflow", "names"),
    [
        ("leaderboard-score.yml", ("plan", "validate", "reserve", "truth", "score", "record")),
        ("submission-check.yml", ("check-pr",)),
        ("pages.yml", ("site",)),
    ],
)
def test_the_commands_are_those_of_the_workflows(workflow: str, names: tuple[str, ...]) -> None:
    path = WORKFLOWS / workflow
    if not path.exists():
        pytest.skip(f"{workflow} does not exist yet")
    text = re.sub(r"\\\n", " ", path.read_text(encoding="utf-8"))
    text = " ".join(text.split())
    for name in names:
        # The rehearsal works out the commit of the ledger before the step, not in it.
        command = COMMANDS[name].partition(' "$LEDGER_COMMIT"')[0]
        assert command in text, name


# --- the command line ------------------------------------------------------------------


def test_a_directory_with_content_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "mine.txt").write_bytes(b"x")
    assert main(["--workdir", str(tmp_path)]) == 2
    assert "is not an empty directory" in capsys.readouterr().err
    assert [path.name for path in tmp_path.iterdir()] == ["mine.txt"]


def test_a_suite_with_a_secret_key_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as error:
        main(["--workdir", str(tmp_path / "new"), "--suite", "suite-2027.1"])
    assert error.value.code == 2
    with pytest.raises(ValueError, match="suite-tiny, suite-practice"):
        rehearse(tmp_path / "new", "suite-2027.1")
    assert not (tmp_path / "new").exists()


def _shortened(monkeypatch: pytest.MonkeyPatch, play: Callable[[Stage], None]) -> None:
    monkeypatch.setattr(rehearsal, "_play", play)
    monkeypatch.setattr(rehearsal, "CHECKS", {})


@pytest.mark.parametrize("keep", [False, True])
def test_the_directory_is_emptied_unless_it_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], keep: bool
) -> None:
    def play(stage: Stage) -> None:
        (stage.root / "folder").mkdir()
        (stage.root / "folder" / "file").write_bytes(b"x")
        (stage.root / "file").write_bytes(b"x")

    _shortened(monkeypatch, play)
    assert main(["--workdir", str(tmp_path / "new"), *(["--keep"] if keep else [])]) == 0
    assert sorted(path.name for path in (tmp_path / "new").iterdir()) == (
        ["file", "folder"] if keep else []
    )
    said = capsys.readouterr().out
    assert said.startswith("rehearsed suite-tiny: ")
    assert "accepted" not in said


def test_a_failure_keeps_the_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def play(stage: Stage) -> None:
        stage.run("odd step", ["git", "no-such-command"])

    _shortened(monkeypatch, play)
    assert main(["--workdir", str(tmp_path / "new")]) == 1
    captured = capsys.readouterr()
    assert "the step odd step ended with status 1, not 0" in captured.err
    assert "rehearsed" not in captured.out
    assert (tmp_path / "new" / "logs" / "01-odd-step.err").stat().st_size > 0


def test_every_failed_check_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(stage: Stage) -> None:
        raise RehearsalError("no")

    monkeypatch.setattr(rehearsal, "_play", lambda stage: None)
    monkeypatch.setattr(rehearsal, "CHECKS", {"a": fail, "b": lambda stage: None, "c": fail})
    assert main(["--workdir", str(tmp_path / "new")]) == 1
    captured = capsys.readouterr()
    assert captured.err.endswith("a: no\nc: no\n")
    assert [line.split("check ")[1] for line in captured.out.splitlines()] == [
        "a: FAILED",
        "b: ok",
        "c: FAILED",
    ]
