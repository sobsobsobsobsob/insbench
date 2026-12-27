"""The scoring run on a `LocalForge`: every transition of spec §14.9.3, end to end.

`Bench` plays the workflow: it runs the commands of the jobs in their order and under their
conditions, each job on a new checkout of the ledger. The suite is the committed
``suite-tiny`` with the public practice key, the accounts are invented, and every repository
is in a temporary directory. The truth tables, which are the same in every test, are built
once per process.
"""

import dataclasses
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import warnings
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest

from insbench.suite import _build, _keys, _scoring, _submission, _truth
from leaderboard import ledger as lb
from leaderboard import quotas, record, sweep
from leaderboard.forge import (
    GHOST,
    ChangedFile,
    CheckRun,
    ForgeError,
    ForgeUnavailableError,
    LocalForge,
    PullRequest,
)
from leaderboard.ledger import Event, LedgerError
from leaderboard.sweep import Run, SweepError
from tests.leaderboard.conftest import KEY, NOW, RECORD, ROOT, first_rules, merged
from tests.leaderboard.test_forge import commit, git

SUITE = "suite-tiny"
DATA = ROOT / "insbench" / "suite" / "data"
N_TEST = 400
MAX_FILES = 1 + 3 * 12
DAY = timedelta(days=1)
SECOND = timedelta(seconds=1)
IDS = {"alice": 1234567, "bob": 7654321, "carol": 5550001, "dave": 5550002}
SECRET = "a-secret-of-the-truth"
COMMIT = "f" * 40
SUBMISSIONS = "leaderboard/submissions"

pytestmark = pytest.mark.skipif(
    os.name == "nt", reason="the scoring run is for POSIX systems; its jobs run on ubuntu-24.04"
)

_real_truth_table = _build.truth_table
_tables: dict[tuple[str, bool], Any] = {}


def cached_truth_table(spec, manifest, key=None, **options):
    place = (spec.task, key is None)
    if place not in _tables:
        _tables[place] = _real_truth_table(spec, manifest, key=key, **options)
    return _tables[place]


# --- the bench -------------------------------------------------------------------------


WAVE = np.exp(0.3 * np.sin(np.arange(N_TEST)))


def packed(values: np.ndarray) -> bytes:
    return _submission.npy_header(N_TEST) + values.astype("<f4").tobytes()


def prediction(value: float | np.ndarray) -> bytes:
    """Return a file whose predictions differ from row to row, as those of a model do."""
    return packed(value * WAVE)


def submission(
    submission_id: str = "ridge-glm",
    value: float | np.ndarray = 0.1,
    *,
    labels: tuple[str, ...] = ("L0-H01", "L0-O01"),
    **metadata: Any,
) -> dict[str, bytes]:
    """Return the files of a valid submission, frequencies in proportion to `value`."""
    files = {f"{label}.frequency.npy": prediction(value) for label in labels}
    document = {
        "schema": 1,
        **merged(RECORD["submission"], {"suite": SUITE, "submission_id": submission_id}),
        **metadata,
        "files": {
            name: {"sha256": sweep._sha256(data), "n": N_TEST} for name, data in files.items()
        },
    }
    return {"submission.json": json.dumps(document).encode(), **files}


@dataclasses.dataclass
class Step:
    """What a command left behind."""

    status: int
    lines: list[str]
    errors: str
    outputs: dict[str, int]


class Bench:
    """The hub (`LocalForge`), the commands and the clock."""

    def __init__(self, root: Path, monkeypatch, capfd) -> None:
        self.root = root
        self.monkeypatch = monkeypatch
        self.capfd = capfd
        self.now = NOW
        self.run_id = 100
        self.hub = root / "hub"
        self.forge = LocalForge(self.hub)
        self.base = self.hub / "base.git"
        subprocess.run(["git", "init", "--quiet", "--bare", str(self.base)], check=True)
        commit(self.base, {"README.md": b"main\n"}, "refs/heads/main")
        self.rules = root / "rules"
        self.rules.mkdir()
        self.write_rules({**first_rules("suite-practice"), "suite": SUITE})
        self.amendments = root / "amendments"
        self.amendments.mkdir()
        self.lock = root / "lock.txt"
        self.lock.write_bytes(b"# python: 3.12.12\n")
        self.checkouts = 0
        self.empty = root / "empty-repository"
        subprocess.run(["git", "init", "--quiet", "--template=", str(self.empty)], check=True)
        git(self.empty, "remote", "add", "origin", str(self.base))
        for login in IDS:
            self.forge.register_account(login, datetime(2019, 1, 1, tzinfo=UTC))
        for name, value in {
            "LB_SUITE": SUITE,
            "GITHUB_RUN_ATTEMPT": "1",
            "GITHUB_SHA": COMMIT,
            "GITHUB_REPOSITORY": "owner/repo",
            "GITHUB_OUTPUT": str(root / "outputs"),
            "GITHUB_STEP_SUMMARY": str(root / "summary.md"),
            "RUNNER_TEMP": str(root),
        }.items():
            monkeypatch.setenv(name, value)
        for name in ("LB_ENV", "LB_MODE", "LB_PR", "LB_SKIP", "GH_TOKEN"):
            monkeypatch.delenv(name, raising=False)
        for module in (sweep, record):
            monkeypatch.setattr(module, "current_time", lambda: self.now)
        self.start()

    def write_rules(self, document: dict[str, Any]) -> None:
        self.rules_document = document
        (self.rules / f"{SUITE}.json").write_bytes(lb.file_bytes(document))

    def start(self, mode: str = "sweep", pull: str = "", skip: str = "") -> None:
        """Begin a new run of the workflow."""
        self.run_id += 1
        self.monkeypatch.setenv("GITHUB_RUN_ID", str(self.run_id))
        self.monkeypatch.setenv("LB_MODE", mode)
        self.monkeypatch.setenv("LB_PR", pull)
        self.monkeypatch.setenv("LB_SKIP", skip)
        place = self.root / f"run-{self.run_id}"
        self.queue, self.reserved = place / "queue", place / "reserved"
        self.truths, self.results = place / "truth", place / "results"

    # pull requests

    def submit(
        self,
        number: int,
        files: dict[str, bytes] | None = None,
        *,
        login: str = "alice",
        directory: str = "ridge-glm",
        checked: bool = True,
        paths: list[ChangedFile] | None = None,
        modes: dict[str, str] | None = None,
        run_at: datetime | None = None,
        **fields: Any,
    ) -> PullRequest:
        """Open a pull request, or push a new head commit to it."""
        files = submission(directory) if files is None else files
        placed = {f"{SUBMISSIONS}/{directory}/{name}": data for name, data in files.items()}
        head = commit(self.base, placed, f"refs/pull/{number}/head", modes)
        pull = PullRequest(
            **{
                "number": number,
                "state": "open",
                "draft": False,
                "head_sha": head,
                "head_repo": f"{login}/repo",
                "user_login": login,
                "user_id": IDS[login],
                "author_association": "NONE",
                "labels": frozenset(),
                "created_at": NOW - DAY + number * SECOND,
                **fields,
            }
        )
        changed = [ChangedFile(path, "added") for path in placed]
        self.forge.register(pull, changed if paths is None else paths)
        if checked:
            at = pull.created_at if run_at is None else run_at
            run = CheckRun(1000 + number, head, pull.head_repo, login, "completed", "success", at)
            self.forge.register_run(run)
        return pull

    def state(self, number: int) -> str:
        return self.forge.pull_request(number).state

    # the jobs

    def checkout(self) -> Path:
        """Check out the ledger as a job does: an empty repository if there is no branch."""
        self.checkouts += 1
        path = self.root / f"ledger-{self.checkouts}"
        shutil.copytree(self.empty, path)
        if git(self.base, "for-each-ref", f"refs/heads/{lb.BRANCH}"):  # loose or packed
            git(path, "fetch", "--quiet", "origin", lb.BRANCH)
            git(path, "checkout", "--quiet", "--detach", "FETCH_HEAD")
        return path

    def step(self, main, *arguments: object) -> Step:
        path = Path(os.environ["GITHUB_OUTPUT"])
        path.write_bytes(b"")
        self.capfd.readouterr()
        status = main([str(argument) for argument in arguments])
        said = self.capfd.readouterr()
        pairs = (line.split("=") for line in path.read_text().splitlines())
        return Step(status, said.out.splitlines(), said.err, {k: int(v) for k, v in pairs})

    def plan(self) -> Step:
        return self.step(
            sweep.main,
            *("plan", "--ledger", self.checkout(), "--out", self.queue),
            *("--suite-data", DATA, "--rules", self.rules, "--forge", self.hub),
            *("--amendments", self.amendments),
        )

    def validate(self) -> Step:
        return self.step(
            sweep.main,
            *("validate", "--queue", self.queue, "--ledger", self.checkout()),
            *("--suite-data", DATA, "--rules", self.rules, "--forge", self.hub),
            *("--amendments", self.amendments),
        )

    def reserve(self) -> Step:
        return self.step(
            sweep.main,
            *("reserve", "--queue", self.queue, "--ledger", self.checkout()),
            *("--out", self.reserved, "--rules", self.rules, "--forge", self.hub),
        )

    def truth(self) -> Step:
        self.monkeypatch.setenv("INSBENCH_SUITE_KEY", KEY.hex())
        return self.step(
            sweep.main,
            *("truth", "--reserved", self.reserved, "--suite-data", DATA),
            *("--out", self.truths, "--key-env", "INSBENCH_SUITE_KEY"),
        )

    def score(self, ledger: Path | None = None) -> Step:
        return self.step(
            sweep.main,
            *("score", "--queue", self.queue, "--reserved", self.reserved),
            *("--truth", self.truths, "--ledger", ledger or self.checkout(), "--suite-data", DATA),
            *("--out", self.results, "--rules", self.rules, "--lock", self.lock),
        )

    def record(self) -> Step:
        return self.step(
            record.main,
            *("--queue", self.queue, "--reserved", self.reserved, "--results", self.results),
            *("--ledger", self.checkout(), "--rules", self.rules, "--forge", self.hub),
        )

    def rest(self, plan: Step) -> dict[str, Step]:
        """Run the jobs after ``plan`` under the conditions of the workflow."""
        steps = {"plan": plan}
        assert plan.status == 0, plan.errors
        decided = plan.outputs["n_decided"]
        if plan.outputs["n_candidates"]:
            steps["validate"] = done = self.validate()
            assert done.status == 0, done.errors
            decided = done.outputs["n_decided"]
            if done.outputs["n_valid"]:
                steps["reserve"] = done = self.reserve()
                if done.status == 0 and done.outputs["n_reserved"]:
                    steps["truth"] = done = self.truth()
                    if done.status == 0:
                        steps["score"] = self.score()
        if decided:
            steps["record"] = self.record()
        return steps

    def sweep(self, mode: str = "sweep", pull: str = "", skip: str = "") -> dict[str, Step]:
        self.start(mode, pull, skip)
        return self.rest(self.plan())

    # what is written down

    def events(self) -> list[Event]:
        return lb.read_events(self.checkout(), SUITE)

    def outcomes(self) -> list[tuple[int, str, tuple[str, ...]]]:
        return [(event.pull_request, event.outcome, event.codes) for event in self.events()]

    def results_of(self) -> dict[str, dict[str, Any]]:
        directory = lb.results_directory(self.checkout(), SUITE)
        return {result.stem: result.record for result in lb.iter_results(directory, SUITE)}

    def add(self, *files: tuple[str, bytes]) -> None:
        lb.append(self.checkout(), dict(files), "test", at=self.now)

    def summary(self) -> str:
        return (self.root / "summary.md").read_text(encoding="ascii")


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """Fail on any connection, should a command reach the client of GitHub."""

    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def bench(tmp_path, monkeypatch, capfd):
    monkeypatch.setattr(_build, "truth_table", cached_truth_table)
    return Bench(tmp_path, monkeypatch, capfd)


def similar(*names: str, files: int = 2) -> list[dict[str, Any]]:
    """Return the ``derived_auto`` of an entry whose files all agree with those of others."""
    return [{"submission_id": name, "files": files} for name in names]


def withdraw(bench: Bench, submission_id: str) -> Path:
    """Write the amendment that withdraws an entry."""
    document = {
        "schema": 1,
        "result": f"{SUITE}/{submission_id}",
        "action": "withdraw",
        "track": None,
        "fields": [],
        "note": lb.WITHDRAWALS[0],
        "issue": "https://github.com/owner/repo/issues/12",
        "by": "dave",
        "date": "2027-02-01",
    }
    path = bench.amendments / f"20270201-{submission_id}.json"
    path.write_bytes(lb.file_bytes(document))
    return path


def event(**changes: Any) -> Event:
    values = {
        "suite": SUITE,
        "mode": "sweep",
        "pull_request": 900,
        "login": "alice",
        "user_id": IDS["alice"],
        "head_sha": "9" * 40,
        "outcome": "reserved",
        "codes": (),
        "submission_id": "old-entry",
        "result": None,
        "run_id": 7,
        "run_attempt": 1,
        "at": NOW - DAY,
    }
    return Event(**{**values, **changes})


# --- a scored submission ---------------------------------------------------------------


def test_a_submission_is_scored(bench):
    pull = bench.submit(17)
    steps = bench.sweep()
    assert {name: step.status for name, step in steps.items()} == dict.fromkeys(steps, 0)
    assert steps["plan"].outputs == {"n_candidates": 1, "n_decided": 0}
    assert steps["validate"].outputs == {"n_valid": 1, "n_decided": 1}
    assert steps["reserve"].outputs == {"n_reserved": 1}
    assert steps["truth"].lines == ["truth step done"]
    assert steps["score"].lines == ["17 scored"]
    assert steps["score"].errors == steps["truth"].errors == ""
    assert steps["record"].lines == ["17 scored"]

    reserved, scored = bench.events()
    assert (reserved.outcome, scored.outcome) == ("reserved", "scored")
    assert reserved.attempt == scored.attempt == (17, pull.head_sha, bench.run_id, 1)
    assert scored.result == "ridge-glm"
    assert bench.state(17) == "closed"
    kept = bench.results_of()["ridge-glm"]
    lb.verify_ledger(bench.checkout(), SUITE, _keys.ledger_key(KEY, SUITE))
    assert kept["submitter"] == {"login": "alice", "id": IDS["alice"]}
    assert kept["source"]["pull_request"] == 17
    assert kept["source"]["head_sha"] == pull.head_sha
    assert kept["source"]["n_files"] == 2
    assert kept["scorer"]["lock_sha256"] == sweep._sha256(bench.lock.read_bytes())
    assert kept["scorer"]["commit"] == COMMIT
    assert kept["scorer"]["rules"] == "2027.1-r1"
    assert kept["scorer"]["scored_at"] == lb.time_text(NOW)
    assert (kept["kind"], kept["revision"], kept["derived_auto"]) == ("submission", 1, [])

    # The numbers are those of the public library on the same files.
    from insbench.suite import get_suite
    from insbench.suite._manifest import read_manifest

    definition, manifest = get_suite(SUITE), read_manifest(SUITE)
    parsed = _submission.read_submission(submission(), manifest)

    def truths(label):
        key = KEY if "-H" in label else None
        return cached_truth_table(definition.task(label), manifest, key, definition=definition)

    for part in ("hidden", "open"):
        direct = _scoring.score_submission(parsed, manifest, truths, part=part)
        assert kept["scores"][part] == _scoring.published_scores(direct)

    [comment] = bench.forge.comments(17)
    assert comment.startswith("Scored under rules 2027.1-r1 in run ")
    assert "https://github.com/owner/repo/blob/leaderboard-data/leaderboard/results/" in comment
    messages = git(bench.base, "log", "--format=%s", lb.BRANCH).splitlines()
    assert messages == [
        f"leaderboard: record {bench.run_id}/1",
        f"leaderboard: reserve {bench.run_id}/1",
    ]
    assert "17" in bench.summary()

    # The next sweep finds nothing to do, also when the pull request is opened again.
    before = git(bench.base, "rev-parse", lb.BRANCH)
    bench.forge.reopen(17)
    again = bench.sweep()
    assert list(again) == ["plan"]
    assert again["plan"].outputs == {"n_candidates": 0, "n_decided": 0}
    assert git(bench.base, "rev-parse", lb.BRANCH) == before
    assert len(bench.forge.comments(17)) == 1


def test_the_slot_is_debited_and_the_pull_request_closed_before_any_score(bench, monkeypatch):
    bench.submit(17)
    bench.start()
    bench.plan()
    bench.validate()
    assert bench.state(17) == "open"
    bench.reserve()
    assert bench.state(17) == "closed"
    assert bench.outcomes() == [(17, "reserved", ())]
    assert not bench.truths.exists()
    assert not bench.results.exists()
    # Opening it again, or the end of the run, does not give the slot back.
    bench.forge.reopen(17)
    [reserved] = bench.events()
    rules = lb.read_rules(bench.rules, SUITE)
    assert quotas.counted_reservations([reserved], rules.suite) == [reserved]
    # Without that event in the ledger nothing is scored.
    bench.truth()
    git(bench.base, "update-ref", "-d", f"refs/heads/{lb.BRANCH}")
    done = bench.score()
    assert (done.status, done.lines) == (1, ["17 E900"])
    assert list(bench.results.iterdir()) == []


def test_files_of_the_queue(bench):
    files = submission(labels=("L0-H01", "L0-O01", "L1-H01"))
    pull = bench.submit(17, files)
    bench.start()
    bench.plan()
    bench.validate()
    run = Run.from_environment()
    [candidate] = sweep.read_plan(bench.queue, run)
    assert (candidate.pull_request, candidate.head_sha) == (17, pull.head_sha)
    [decision] = sweep.read_decisions(bench.queue, run)
    assert decision["cells"] == ["L0", "L1"]
    assert (
        decision["files_sha256"]
        == _submission.read_submission(files, sweep._load_suite(DATA, SUITE)[1]).files_sha256
    )
    names = [file["name"] for file in decision["files"]]
    assert names == ["L0-H01.frequency.npy", "L0-O01.frequency.npy", "L1-H01.frequency.npy"]
    for file in decision["files"]:
        content = (bench.queue / "17" / f"{file['index']}.npy").read_bytes()
        assert content == files[file["name"]]
    assert list(decision["open"]["frequency"]) == ["L0"]
    assert sorted(decision["sketch"]) == names
    with pytest.raises(SweepError, match=r"plan\.json is of another run"):
        sweep.read_plan(bench.queue, dataclasses.replace(run, run_attempt=2))
    (bench.queue / "plan.json").write_bytes(b"{}")
    with pytest.raises(SweepError, match=r"plan\.json is missing or damaged"):
        sweep.read_plan(bench.queue, run)


# --- rejections ------------------------------------------------------------------------


def changed(*names: str, status: str = "added") -> list[ChangedFile]:
    return [ChangedFile(f"{SUBMISSIONS}/{name}", status) for name in names]


GOOD = changed("ridge-glm/submission.json", "ridge-glm/L0-H01.frequency.npy")
PLAN_CASES = {
    "outside": ([*GOOD, ChangedFile("leaderboard/sweep.py", "modified")], ["E401"]),
    "the readme of submissions": ([*GOOD, *changed("README.md", status="modified")], ["E401"]),
    "two directories": ([*GOOD, *changed("other-id/submission.json")], ["E402"]),
    "no directory": (changed("submission.json"), ["E402"]),
    "a loose file": ([*GOOD, *changed("loose.txt")], ["E401"]),
    "modified": (
        [*GOOD, *changed("ridge-glm/L0-O01.frequency.npy", status="modified")],
        ["E403"],
    ),
    "removed": (changed("ridge-glm/submission.json", status="removed"), ["E403"]),
    "a name that is no id": (changed("Ridge_GLM/submission.json"), ["E105"]),
    "too many": (changed(*(f"ridge-glm/{k}.npy" for k in range(MAX_FILES + 1))), ["E103"]),
    "several": (
        [*changed("X/a", "X/b", status="renamed"), ChangedFile("README.md", "removed")],
        ["E401", "E403", "E403", "E105"],
    ),
}


def test_plan_rejects(bench):
    expected = {}
    for number, (paths, codes) in enumerate(PLAN_CASES.values(), start=17):
        bench.submit(number, paths=paths)
        expected[number] = codes
    steps = bench.sweep()
    assert list(steps) == ["plan", "record"]
    assert steps["plan"].outputs == {"n_candidates": 0, "n_decided": len(PLAN_CASES)}
    assert steps["plan"].lines == [
        f"{number} rejected {' '.join(codes)}" for number, codes in expected.items()
    ]
    assert bench.outcomes() == [
        (number, "rejected", tuple(codes)) for number, codes in expected.items()
    ]
    for number, codes in expected.items():
        assert bench.state(number) == "open"
        [comment] = bench.forge.comments(number)
        assert comment.startswith("This head commit was not scored.")
        assert all(code in comment for code in codes)
        for code in codes:  # the comment may be cut, the summary lists every problem
            assert f"{number} {code} " in bench.summary()
    # The head commits are terminal: no event and no comment again, until a new push.
    assert list(bench.sweep()) == ["plan"]
    bench.submit(17, submission(value=0.2))
    bench.start()
    assert bench.plan().lines == ["17 deferred E503"]  # ten rejections of one account
    bench.now += 7 * DAY
    assert bench.plan().lines == ["17 candidate"]


def test_the_exact_file_limit_and_the_most_problems(bench):
    names = [f"ridge-glm/{k}.npy" for k in range(MAX_FILES)]
    assert sweep.directory_problems(changed(*names), MAX_FILES) == ("ridge-glm", [])
    found = sweep.directory_problems(changed(*names, status="changed"), MAX_FILES)
    assert found is not None
    assert len(found[1]) == 20


def test_pull_requests_that_are_no_submissions(bench):
    bench.submit(17, paths=[ChangedFile("README.md", "modified")])
    bench.submit(18, paths=changed("README.md", status="modified"))
    bench.submit(19, draft=True)
    bench.submit(20, state="closed")
    bench.submit(21, labels=frozenset({sweep.REFERENCE_LABEL}))
    steps = bench.sweep()
    assert list(steps) == ["plan"]
    assert steps["plan"].outputs == {"n_candidates": 0, "n_decided": 0}
    assert not (bench.hub / "comments").exists()


def test_an_id_that_is_taken(bench):
    bench.submit(17)
    bench.sweep()
    bench.submit(18, submission(value=0.3), login="bob")  # the same id
    assert bench.sweep()["plan"].lines == ["18 rejected E404"]
    # A reservation without an outcome holds the id against others, not against itself.
    bench.add(lb.event_file(event(pull_request=19, submission_id="pending-id", login="carol")))
    for number in (19, 20):
        files = submission("pending-id", 0.2 + number / 100)
        bench.submit(number, files, directory="pending-id", login="bob")
    bench.start()
    assert bench.plan().lines == ["19 candidate", "20 rejected E404"]


def test_two_pull_requests_with_one_new_id(bench):
    bench.submit(17)
    bench.submit(18, submission(value=0.3), login="bob")
    steps = bench.sweep()
    assert steps["plan"].lines == ["17 candidate", "18 candidate"]
    waiting = "18 waits: it has the id of another candidate"
    assert steps["validate"].lines == ["17 valid", waiting]
    assert steps["validate"].outputs == {"n_valid": 1, "n_decided": 1}
    assert steps["reserve"].lines == ["18 waits for the next run", "17 reserved"]
    assert steps["score"].lines == ["17 scored"]
    assert {number for number, _, _ in bench.outcomes()} == {17}  # 18 waits without an event
    assert bench.sweep()["plan"].lines == ["18 rejected E404"]


@pytest.mark.parametrize(
    ("name", "value"), [("ridge-glm", 0.3), ("copy-id", 0.10005), ("copy-id", 0.1)]
)
def test_nobody_waits_for_a_submission_that_is_not_reserved(bench, name, value):
    """An older pull request that falls away between two jobs holds nobody back."""
    bench.submit(17)
    bench.submit(18, submission(name, value), directory=name, login="bob")
    bench.submit(19, submission(name, value), directory=name, login="carol")
    bench.start()
    bench.plan()
    assert [line[:8] for line in bench.validate().lines] == ["17 valid", "18 waits", "19 waits"]
    bench.forge.close(17)  # by its author, who opens it again after every run
    assert bench.reserve().lines == [
        "17 changed since it was validated",
        "19 waits for the next run",
        "18 reserved",
    ]
    bench.truth()
    assert bench.score().lines == ["18 scored"]
    assert bench.record().lines == ["18 scored"]


def test_nobody_overtakes_a_submission_that_waits(bench):
    """18 waits for 17 and 19 only for 18, which is the original of the two."""
    bench.submit(17)
    bench.submit(18, submission("second-id", 0.10005), directory="second-id", login="bob")
    bench.submit(19, submission("third-id", 0.10005), directory="third-id")
    assert bench.sweep()["reserve"].lines == [
        "18 waits for the next run",
        "19 waits for the next run",
        "17 reserved",
    ]
    assert bench.sweep()["reserve"].lines == ["19 waits for the next run", "18 reserved"]
    assert bench.sweep()["validate"].lines == ["19 rejected E405"]
    assert sorted(bench.results_of()) == ["ridge-glm", "second-id"]


def test_an_id_is_free_when_the_older_submission_is_rejected(bench):
    bench.submit(17, {**submission(), "submission.json": b"[]"})
    bench.submit(18, submission(value=0.3), login="bob")
    steps = bench.sweep()
    assert steps["validate"].lines == ["17 rejected E202", "18 valid"]
    assert steps["record"].lines == ["17 rejected", "18 scored"]


def test_the_files_must_be_those_of_the_listed_head(bench, monkeypatch):
    """GitHub lists the files of the current head, which may not be the one of the list."""
    bench.submit(17)
    real = LocalForge.changed_files

    def pushed(self, number, *arguments):
        bench.submit(17, submission(value=0.2))
        return real(self, number, *arguments)

    with monkeypatch.context() as patch:
        patch.setattr(LocalForge, "changed_files", pushed)
        steps = bench.sweep()
    assert list(steps) == ["plan"]
    assert steps["plan"].lines == ["17 changed while it was read"]
    assert bench.sweep()["score"].lines == ["17 scored"]


def test_long_lists_of_files_are_not_read_to_their_end(bench, monkeypatch):
    bench.submit(17, paths=changed(*(f"ridge-glm/{k}.npy" for k in range(200))))
    bench.submit(18, paths=[ChangedFile(f"notes/{k}.txt", "added") for k in range(200)])
    real, lengths = LocalForge.changed_files, []

    def counted(self, number, *arguments):
        files = real(self, number, *arguments)
        lengths.append(len(files))
        return files

    monkeypatch.setattr(LocalForge, "changed_files", counted)
    steps = bench.sweep()
    assert lengths == [MAX_FILES + 1] * 2
    assert steps["plan"].lines == [
        f"18 ignored: its first {MAX_FILES + 1} files are no submission",
        "17 rejected E103",
    ]
    assert f"E103 200 files, at most {MAX_FILES} are allowed" in bench.forge.comments(17)[0]


def test_a_deleted_author_is_nobody(bench):
    """GitHub shows an old account in place of a deleted one: its age says nothing."""
    login, user_id = GHOST
    pull = bench.submit(17, user_login=login, user_id=user_id, head_repo="some-org/repo")
    bench.forge.register_account(login, datetime(2008, 5, 14, tzinfo=UTC))
    run = CheckRun(1017, pull.head_sha, "some-org/repo", login, "completed", "success", NOW)
    bench.forge.register_run(run)
    assert bench.sweep()["plan"].lines == ["17 rejected E499"]


VALIDATE_CASES = {
    "an unknown file": ({"x`y\u202e.npy": b"x"}, ["E102", "E211"]),
    "another id": ({"submission.json": submission("other-id")["submission.json"]}, ["E208"]),
    "no metadata": ({"submission.json": b"[]"}, ["E202"]),
    "short": ({"L0-H01.frequency.npy": b"\x93NUMPY"}, ["E302"]),
    "changed after packing": ({"L0-H01.frequency.npy": prediction(0.2)}, ["E304"]),
    "a pickle": ({"L0-H01.frequency.npy": b"\x80\x04" + b"x" * 1726}, ["E303", "E304"]),
    "an incomplete cell": ({"L1-O01.frequency.npy": prediction(0.1)}, ["E211", "E309"]),
}


def test_validate_rejects(bench):
    expected = {}
    for number, (changes, codes) in enumerate(VALIDATE_CASES.values(), start=17):
        name = f"entry-{number}"
        bench.submit(number, {**submission(name), **changes}, directory=name)
        expected[number] = codes
    steps = bench.sweep()
    assert list(steps) == ["plan", "validate", "record"]
    assert steps["validate"].outputs == {"n_valid": 0, "n_decided": len(VALIDATE_CASES)}
    assert steps["validate"].lines == [
        f"{number} rejected {' '.join(codes)}" for number, codes in expected.items()
    ]
    assert bench.outcomes() == [
        (number, "rejected", tuple(codes)) for number, codes in expected.items()
    ]
    for event in bench.events():
        assert event.submission_id == f"entry-{event.pull_request}"
        [text] = bench.forge.comments(event.pull_request)
        assert text.isascii()
        assert text.count("`") == 6  # those of the fence


def test_problems_found_in_the_listing(bench):
    names = {f"{SUBMISSIONS}/ridge-glm/{name}": name for name in ("run.sh", "link", "module")}
    modes = dict(zip(names, ("100755", "120000", "160000"), strict=True))
    files = {**submission(), "run.sh": b"#!/bin/sh\n", "link": b"/etc/passwd", "module": b""}
    bench.submit(17, {**files, "sub/x": b"x"}, modes=modes)
    steps = bench.sweep()
    assert steps["validate"].lines == ["17 rejected " + " ".join(["E102"] * 4 + ["E104"] * 4)]
    [comment] = bench.forge.comments(17)
    for mode in ("040000", "100755", "120000", "160000"):
        assert f"not a regular file (git mode {mode})" in comment


def test_files_that_are_not_transferred(bench):
    large = b"x" * 204_800
    bench.submit(17, {**submission(), "L0-H01.frequency.npy": large})
    bench.submit(18, {**submission(), "submission.json": large}, login="bob", directory="bob-id")
    bench.submit(19, {**submission(), "submission.json": b"x" * 131_073}, login="carol")
    steps = bench.sweep()
    # 19 has the id of 17, which is free as soon as 17 is rejected.
    assert steps["validate"].lines == ["17 rejected E302", "18 rejected E201", "19 rejected E201"]
    assert ": 0 bytes" not in bench.forge.comments(17)[0]
    assert "at least 204800 bytes, expected 1728" in bench.forge.comments(17)[0]
    assert (
        "E201 submission.json: at least 204800 bytes, at most 131072 are allowed"
        in bench.forge.comments(18)[0]
    )
    assert "E201 submission.json: 131073 bytes, at most" in bench.forge.comments(19)[0]


def test_identical_files(bench):
    bench.submit(17)
    bench.sweep()
    bench.submit(18, submission("copy-id"), directory="copy-id", login="bob")
    steps = bench.sweep()
    assert steps["validate"].lines == ["18 rejected E405"]
    assert "identical to those of result ridge-glm" in bench.forge.comments(18)[0]


def test_a_copy_with_small_changes_is_named(bench):
    bench.submit(17)
    bench.sweep()
    for number, login, value in ((18, "bob", 0.10005), (19, "alice", 0.10006), (20, "bob", 0.11)):
        name = f"entry-{number}"
        bench.submit(number, submission(name, value), directory=name, login=login)
        bench.now += DAY
        bench.sweep()
    found = {stem: record["derived_auto"] for stem, record in bench.results_of().items()}
    # Not from an own entry (19 of alice), but from that of bob, which is as close.
    assert found == {
        "ridge-glm": [],
        "entry-18": similar("ridge-glm"),
        "entry-19": similar("entry-18"),
        "entry-20": [],
    }


def test_a_copy_with_one_changed_prediction_is_named(bench):
    """Attack: the positions of the sketch are public, so a copy changes one of them."""
    bench.submit(17)
    bench.sweep()
    factor = np.ones(N_TEST)
    for label in ("L0-H01", "L0-O01"):
        factor[lb.sketch_positions(label, N_TEST)[0]] = 1.002
    # And a row that no sketch keeps, which moves the mean of the logarithms.
    kept = {row for label in ("L0-H01", "L0-O01") for row in lb.sketch_positions(label, N_TEST)}
    factor[min(set(range(N_TEST)) - kept)] = 100.0
    bench.submit(18, submission("copy-id", 0.1 * factor), directory="copy-id", login="bob")
    bench.now += DAY
    assert bench.sweep()["score"].lines == ["18 scored"]
    kept = bench.results_of()["copy-id"]
    assert kept["derived_auto"] == similar("ridge-glm")
    assert "2 of 2 files agree with ridge-glm" in bench.forge.comments(18)[0].splitlines()


def test_a_shared_file_does_not_hold_an_entry_back_for_ever(bench):
    """Attack: an older pull request with one file of another one, closed after each check."""
    shared = {"L1-H01.frequency.npy": prediction(0.3)}

    def with_shared(name, value):
        files = {**submission(name, value), **shared}
        document = json.loads(files["submission.json"])
        entry = {"sha256": sweep._sha256(shared["L1-H01.frequency.npy"]), "n": N_TEST}
        document["files"] = {**document["files"], "L1-H01.frequency.npy": entry}
        return {**files, "submission.json": json.dumps(document).encode()}

    bench.submit(3, with_shared("block-id", 0.2), directory="block-id", login="bob")
    bench.submit(50, with_shared("honest-id", 0.1), directory="honest-id")
    bench.start()
    bench.plan()
    waiting = "50 waits: its files agree with those of another candidate"
    assert bench.validate().lines == ["3 valid", waiting]
    bench.forge.close(3)
    assert bench.reserve().lines == ["3 changed since it was validated", "50 reserved"]


def test_constant_predictions_are_not_compared(bench):
    """Every constant prediction of a task estimates the same mean of the portfolio."""
    for number, login, value in ((17, "alice", 0.1), (18, "bob", 0.10005)):
        name = f"null-{number}"
        constant = submission(name, value / WAVE)
        bench.submit(number, constant, directory=name, login=login)
    assert bench.sweep()["score"].lines == ["17 scored", "18 scored"]
    assert all(kept["derived_auto"] == [] for kept in bench.results_of().values())


def test_a_withdrawn_entry_is_compared_with_nothing(bench):
    """Attack: a copy that was scored first keeps its owner out, even after it is withdrawn."""
    bench.submit(17, submission("snipe-id"), directory="snipe-id", login="bob")
    bench.submit(18, submission("other-id", 0.2), directory="other-id", login="bob")
    bench.sweep()
    bench.submit(50, submission("honest-id"), directory="honest-id")
    bench.submit(51, submission("near-id", 0.2001), directory="near-id")
    bench.start()
    bench.plan()
    assert bench.validate().lines == ["50 rejected E405", "51 valid"]
    withdraw(bench, "snipe-id")
    withdraw(bench, "other-id")
    bench.now += DAY
    steps = bench.sweep()
    assert steps["score"].lines == ["50 scored", "51 scored"]
    kept = bench.results_of()
    assert kept["honest-id"]["derived_auto"] == kept["near-id"]["derived_auto"] == []
    # The id stays taken and the slots stay used.
    bench.submit(52, submission("snipe-id", 0.4), directory="snipe-id", login="carol")
    bench.submit(53, submission("third-id", 0.5), directory="third-id", login="bob")
    bench.submit(54, submission("fourth-id", 0.6), directory="fourth-id", login="bob")
    bench.now += DAY
    steps = bench.sweep()
    assert "52 rejected E404" in steps["plan"].lines
    assert steps["reserve"].lines == ["53 reserved", "54 deferred E501"]


@pytest.mark.parametrize("command", ["plan", "validate"])
def test_a_damaged_amendment_stops_a_run(bench, command):
    """Without its amendments a run would compare with entries that are withdrawn."""
    bench.submit(17)
    bench.start()
    bench.plan()
    path = withdraw(bench, "unknown-id")
    done = getattr(bench, command)()
    assert (done.status, done.outputs) == (1, {})
    assert path.name in done.errors
    path.unlink()
    bench.amendments.rmdir()
    done = getattr(bench, command)()
    assert (done.status, done.errors) == (1, "the directory of the amendments is missing\n")


def test_a_copy_in_the_same_run_waits_for_the_original(bench):
    bench.submit(17)
    bench.submit(18, submission("copy-id", 0.10005), directory="copy-id", login="bob")
    bench.submit(19, submission("same-id"), directory="same-id")
    first = bench.sweep()
    assert first["score"].lines == ["17 scored"]
    assert first["validate"].outputs == {"n_valid": 1, "n_decided": 1}
    waiting = "waits: its files agree with those of another candidate"
    assert first["validate"].lines == ["17 valid", f"18 {waiting}", f"19 {waiting}"]
    second = bench.sweep()
    assert second["validate"].lines == ["18 valid", "19 rejected E405"]
    assert bench.results_of()["copy-id"]["derived_auto"] == similar("ridge-glm")


def test_near_copies_of_one_account_do_not_wait(bench):
    bench.submit(17)
    bench.submit(18, submission("second-id", 0.10005), directory="second-id")
    assert bench.sweep()["score"].lines == ["17 scored", "18 scored"]
    assert bench.results_of()["second-id"]["derived_auto"] == []


def test_the_results_are_read_once_for_all_candidates(bench, monkeypatch):
    bench.submit(17)
    bench.sweep()
    for number, login, value in ((18, "bob", 0.10005), (19, "carol", 0.2), (20, "dave", 0.1)):
        name = f"entry-{number}"
        bench.submit(number, submission(name, value), directory=name, login=login)
    calls = []

    def counted(*arguments, **options):
        calls.append(arguments)
        return lb.iter_results(*arguments, **options)

    monkeypatch.setattr(sweep, "iter_results", counted)
    bench.start()
    bench.plan()
    assert bench.validate().lines == ["18 valid", "19 valid", "20 rejected E405"]
    assert len(calls) == 1
    found = {
        decision["pull_request"]: decision.get("derived_auto")
        for decision in sweep.read_decisions(bench.queue, Run.from_environment())
    }
    assert found == {18: similar("ridge-glm"), 19: [], 20: None}


# --- E499 ------------------------------------------------------------------------------


def failing(error: Exception, *numbers: int):
    """Return a method that raises for some pull requests."""

    def make(method):
        def call(self, number, *arguments):
            if number in numbers:
                raise error
            return method(self, number, *arguments)

        return call

    return make


def test_what_cannot_be_read_is_rejected_and_the_rest_goes_on(bench, monkeypatch):
    bench.submit(17)  # its files cannot be listed
    bench.submit(18, head_repo=None, login="bob", directory="fork-gone")
    pull = bench.submit(19, login="carol", directory="lost-commit")
    bench.submit(20, submission("good-id", 0.2), login="dave", directory="good-id")
    git(bench.base, "update-ref", "-d", "refs/pull/19/head")
    lost = dataclasses.replace(pull, head_sha="4" * 40)
    bench.forge.register(lost, bench.forge.changed_files(19))
    bench.forge.register_run(
        CheckRun(1019, "4" * 40, "carol/repo", "carol", "completed", "failure", pull.created_at)
    )
    wrap = failing(RuntimeError(SECRET), 17)
    monkeypatch.setattr(LocalForge, "changed_files", wrap(LocalForge.changed_files))
    steps = bench.sweep()
    assert steps["plan"].lines == [
        "19 candidate",
        "20 candidate",
        "17 rejected E499",
        "18 rejected E499",
    ]
    assert steps["validate"].lines == ["19 rejected E499", "20 valid"]
    assert steps["validate"].outputs == {"n_valid": 1, "n_decided": 4}
    assert steps["score"].lines == ["20 scored"]
    rejected = [event for event in bench.events() if event.outcome == "rejected"]
    assert [event.pull_request for event in rejected] == [17, 18, 19]
    assert all(event.submission_id is None for event in rejected)
    assert "push a new commit to try again" in bench.forge.comments(19)[0]


def test_an_outage_rejects_nobody(bench, monkeypatch):
    for number, login in ((17, "alice"), (18, "bob"), (19, "carol")):
        name = f"entry-{number}"
        bench.submit(number, submission(name, number / 100), directory=name, login=login)
    down = ForgeUnavailableError("GitHub is not available")
    with monkeypatch.context() as patch:
        patch.setattr(LocalForge, "changed_files", failing(down, 18)(LocalForge.changed_files))
        bench.start()
        plan = bench.plan()
    assert plan.lines[1:] == ["17 candidate"]
    assert plan.outputs == {"n_candidates": 1, "n_decided": 0}

    bench.start()
    assert bench.plan().outputs == {"n_candidates": 3, "n_decided": 0}
    second = sweep.read_plan(bench.queue, Run.from_environment())[1].head_sha
    with monkeypatch.context() as patch:
        patch.setattr(LocalForge, "fetch_tree", failing(down, second)(LocalForge.fetch_tree))
        assert bench.validate().outputs == {"n_valid": 1, "n_decided": 1}

    bench.start()
    bench.plan()
    bench.validate()
    with monkeypatch.context() as patch:
        patch.setattr(LocalForge, "pull_request", failing(down, 18)(LocalForge.pull_request))
        assert bench.reserve().outputs == {"n_reserved": 1}
    assert [bench.state(number) for number in (17, 18, 19)] == ["closed", "open", "open"]


def test_a_damaged_environment_or_ledger_rejects_nobody(bench, monkeypatch):
    bench.submit(17)
    bench.start()
    bench.plan()

    def drifted(*args, **options):
        raise ValueError(SECRET)

    with monkeypatch.context() as patch:
        patch.setattr(_build, "truth_table", drifted)
        done = bench.validate()
    assert (done.status, done.outputs) == (1, {})
    assert done.errors == "the open task L0-O01 cannot be rebuilt: ValueError\n"
    ledger = bench.checkout()
    folder = lb.results_directory(ledger, SUITE)
    folder.mkdir(parents=True)
    (folder / "bad-id.json").write_bytes(b"{}\n")
    done = bench.step(
        sweep.main,
        *("validate", "--queue", bench.queue, "--ledger", ledger, "--suite-data", DATA),
        *("--rules", bench.rules, "--forge", bench.hub),
    )
    assert (done.status, done.outputs) == (1, {})
    assert "bad-id" in done.errors


@pytest.mark.parametrize("error", [OSError(28, "No space left on device"), MemoryError()])
def test_a_runner_that_fails_rejects_nobody(bench, monkeypatch, error):
    bench.submit(17)
    bench.submit(18, submission("other-id", 0.2), directory="other-id", login="bob")
    bench.start()
    bench.plan()
    second = sweep.read_plan(bench.queue, Run.from_environment())[1].head_sha
    with monkeypatch.context() as patch:
        patch.setattr(LocalForge, "fetch_tree", failing(error, second)(LocalForge.fetch_tree))
        done = bench.validate()
    assert (done.status, done.outputs) == (1, {})
    assert done.errors == f"the runner failed: {type(error).__name__}\n"
    assert sweep.read_decisions(bench.queue, Run.from_environment()) == []
    assert bench.sweep()["score"].lines == ["17 scored", "18 scored"]


# --- a later version of the rules ------------------------------------------------------


@pytest.fixture
def later(bench, monkeypatch, later_rules):
    """Return a function that puts a later version of the rules in force.

    insbench stays the pinned one of the scoring environment: it knows only ``2027.1-r1``.
    """
    first = MappingProxyType({"2027.1-r1": _scoring.Rules()})
    monkeypatch.setattr(_scoring, "RULES", first)

    def enter(**constants: Any) -> str:
        version = later_rules(**constants)
        bench.write_rules({**bench.rules_document, "rules": version})
        return version

    return enter


@pytest.mark.parametrize(
    ("constants", "row"),
    [
        ({}, ["0.00", "0.00", "1/1", "0.0000"]),
        ({"floor": -0.15}, ["-0.15", "0.00", "0/1", "-0.1500"]),
        ({"floor": -1.0, "hidden_decimals": 3}, ["-0.147", "0.000", "0/1", "-0.1600"]),
        ({"floor": -0.1, "open_decimals": 2}, ["-0.10", "0.00", "1/1", "-0.10"]),
    ],
)
def test_the_pinned_insbench_scores_under_a_later_version(bench, later, constants, row):
    version = later(**constants)
    bench.submit(17)
    steps = bench.sweep()
    assert {name: step.status for name, step in steps.items()} == dict.fromkeys(steps, 0)
    assert steps["score"].lines == ["17 scored"]
    kept = bench.results_of()["ridge-glm"]
    assert kept["scorer"]["rules"] == version
    [comment] = bench.forge.comments(17)
    assert comment.startswith(f"Scored under rules {version} in run ")
    assert ["frequency", "L0", *row] in [line.split() for line in comment.splitlines()]


def test_a_rescore_under_a_later_version(bench, later):
    """The first revision keeps the version and the numbers that it was scored with."""
    bench.submit(17)
    bench.sweep()
    version = later(floor=-1.0, hidden_decimals=3)
    bench.now += DAY
    steps = bench.sweep("rescore")
    assert steps["record"].lines == ["17 scored"]
    kept = bench.results_of()
    old, new = kept["ridge-glm"], kept["ridge-glm.r2"]
    assert [record["scorer"]["rules"] for record in (old, new)] == ["2027.1-r1", version]
    means = [record["scores"]["hidden"]["frequency"]["L0"]["mean"] for record in (old, new)]
    assert means == [0.0, -0.147]


def test_a_version_without_constants_stops_the_run_before_anything_is_read(bench):
    bench.submit(17, {"submission.json": b"broken"})
    bench.start()
    known = bench.rules_document
    bench.write_rules({**known, "rules": "2027.1-r99"})
    done = bench.plan()
    assert (done.status, done.outputs) == (1, {})
    assert "rules must be one of 2027.1-r1" in done.errors
    bench.write_rules(known)
    bench.plan()
    bench.write_rules({**known, "rules": "2027.1-r99"})
    done = bench.validate()
    assert (done.status, done.outputs) == (1, {})
    assert "rules must be one of 2027.1-r1" in done.errors
    assert sweep.read_decisions(bench.queue, Run.from_environment()) == []


@dataclasses.dataclass(frozen=True)
class OlderRules:
    """The `Rules` of an insbench that lacks a constant of a later version."""

    version: str
    floor: float
    hidden_decimals: int
    open_decimals: int


@pytest.mark.parametrize("damage", ["other constants", "no such constant", "bad constant"])
def test_rules_that_insbench_cannot_use_reject_nobody(bench, monkeypatch, later_rules, damage):
    """A look-up inside the block of a candidate would reject everybody with E499 (D-249)."""
    bench.submit(17)
    bench.submit(18, {"submission.json": b"broken"}, directory="bob-id", login="bob")
    known = bench.rules_document
    bench.start()
    assert bench.plan().outputs == {"n_candidates": 2, "n_decided": 0}
    version, message = "2027.1-r1", "this insbench cannot score under the rules 2027.1-r1\n"
    with monkeypatch.context() as patch:
        if damage == "other constants":
            rules = _scoring.Rules(floor=-1.0)
            patch.setattr(_scoring, "RULES", MappingProxyType({version: rules}))
            message = f"this insbench has other scoring constants for the rules {version}\n"
        elif damage == "no such constant":
            patch.setattr(_scoring, "Rules", OlderRules)
        else:
            version = later_rules(pure_premium_power=2.0)
            bench.write_rules({**bench.rules_document, "rules": version})
            message = f"this insbench cannot score under the rules {version}\n"
        done = bench.validate()
        assert (done.status, done.outputs, done.errors) == (1, {}, message)
        assert sweep.read_decisions(bench.queue, Run.from_environment()) == []
        with pytest.raises(SweepError):
            sweep._scoring_rules(version)
    # Once the damage is repaired, both are decided as ever.
    bench.write_rules(known)
    bench.sweep()
    assert [outcome[:2] for outcome in bench.outcomes()] == [
        (17, "reserved"),
        (17, "scored"),
        (18, "rejected"),
    ]


def test_the_rules_are_resolved_before_the_first_candidate(bench, monkeypatch):
    """Damaged rules stop the run also when no entry of it gets as far as a Score."""
    bench.submit(17, {"submission.json": b"broken"})
    bench.start()
    bench.plan()
    damaged = MappingProxyType({"2027.1-r1": _scoring.Rules(floor=-1.0)})
    with monkeypatch.context() as patch:
        patch.setattr(_scoring, "RULES", damaged)
        done = bench.validate()
    assert (done.status, done.outputs) == (1, {})
    assert sweep.read_decisions(bench.queue, Run.from_environment()) == []


# --- deferrals -------------------------------------------------------------------------


@pytest.fixture
def planned(bench, write_files):
    """Return a function that plans on a plain directory with the given events."""

    def plan(*events: Event, mode: str = "sweep", now: datetime = NOW):
        ledger = bench.root / "plain"
        write_files(ledger, dict(map(lb.event_file, events)))
        candidates, decisions = sweep.plan(
            bench.forge,
            Run(SUITE, mode, None, 1, 1),
            ledger=ledger,
            rules=lb.read_rules(bench.rules, SUITE),
            max_files=MAX_FILES,
            now=now,
        )
        return (
            [candidate.pull_request for candidate in candidates],
            [sweep._codes(decision) for decision in decisions],
        )

    return plan


def reservations(n: int, at: datetime, **changes: Any) -> list[Event]:
    made = [{"pull_request": 900 + k, "submission_id": f"old-{k}"} for k in range(n)]
    return [event(**{**one, "at": at, **changes}) for one in made]


def test_scored_quota_at_the_edge_of_its_window(bench, planned):
    bench.submit(17)
    oldest = reservations(1, NOW - 90 * DAY)
    newer = [
        event(pull_request=910 + k, submission_id=f"new-{k}", at=NOW - 2 * DAY) for k in range(2)
    ]
    assert planned(*oldest, *newer) == ([17], [])
    assert planned(now=NOW - SECOND) == ([], ["17 deferred E501"])


@pytest.mark.parametrize(
    "changes",
    [
        {"mode": "reference"},
        {"user_id": IDS["bob"], "login": "bob"},
        {"suite": "suite-practice"},
    ],
)
def test_reservations_that_do_not_count(bench, planned, changes):
    bench.submit(17)
    assert planned(*reservations(3, NOW - 2 * DAY, **changes)) == ([17], [])


def test_daily_quota_at_midnight(bench, planned):
    bench.submit(17)
    midnight = datetime(2027, 2, 1, tzinfo=UTC)
    others = {"user_id": IDS["bob"], "login": "bob"}
    assert planned(*reservations(3, midnight - SECOND, **others)) == ([17], [])
    late = [
        event(pull_request=920 + k, submission_id=f"late-{k}", at=midnight, **others)
        for k in range(3)
    ]
    assert planned(*late) == ([], ["17 deferred E502"])


def test_rejected_quota_at_the_edge_of_its_window(bench, planned):
    bench.submit(17)
    refused = [
        event(
            pull_request=900 + k,
            outcome="rejected",
            codes=("E302",),
            at=NOW - 7 * DAY + (k > 0) * SECOND,
        )
        for k in range(10)
    ]
    assert planned(*refused) == ([17], [])
    # Both limits are reached: E503 comes first.
    more = reservations(3, NOW - 2 * DAY)
    assert planned(*more, now=NOW - SECOND) == ([], ["17 deferred E503"])


def test_age_of_an_account_at_its_edge(bench, planned):
    pull = bench.submit(17)
    bench.forge.register_account("alice", pull.created_at - 30 * DAY)
    assert planned() == ([17], [])
    bench.forge.register_account("alice", pull.created_at - 30 * DAY + SECOND)
    assert planned() == ([], ["17 deferred E504"])
    accounts = bench.hub / "accounts.json"
    accounts.write_text("{}", encoding="ascii")  # the age cannot be read
    assert planned() == ([], ["17 deferred E504"])
    bench.submit(17, labels=frozenset({quotas.NEW_ACCOUNT_LABEL}))
    assert planned() == ([17], [])


@pytest.mark.parametrize(
    ("changes", "passes"),
    [
        ({}, True),
        ({"conclusion": "failure"}, True),
        ({"head_repo": "Alice/Repo", "actor_login": "ALICE"}, True),
        ({"status": "in_progress", "conclusion": None}, False),
        ({"conclusion": "action_required"}, False),
        ({"conclusion": "cancelled"}, False),
        ({"conclusion": "skipped"}, False),
        ({"job_started": False}, False),
        ({"actor_login": "bob"}, False),
        ({"head_repo": "bob/repo"}, False),
        ({"head_repo": None}, False),
        ({"head_sha": "1" * 40}, False),
    ],
)
def test_the_check_run(bench, planned, changes, passes):
    pull = bench.submit(17, checked=False)
    run = CheckRun(5, pull.head_sha, "alice/repo", "alice", "completed", "success", NOW)
    started = {"job_started": changes.pop("job_started", True)}
    bench.forge.register_run(dataclasses.replace(run, **changes), **started)
    assert planned() == (([17], []) if passes else ([], ["17 deferred E504"]))


def test_a_deferral_is_said_once_and_decided_again(bench):
    bench.submit(17, checked=False)
    steps = bench.sweep()
    assert list(steps) == ["plan", "record"]
    assert bench.outcomes() == [(17, "deferred", ("E504",))]
    [comment] = bench.forge.comments(17)
    assert comment.startswith("This submission is queued; it is decided by a later run.")
    assert bench.state(17) == "open"
    again = bench.sweep()
    assert again["plan"].outputs == {"n_candidates": 0, "n_decided": 1}
    assert again["record"].status == 0
    assert len(bench.outcomes()) == len(bench.forge.comments(17)) == 1
    # Another code is said, and the pull request passes as soon as nothing holds it.
    bench.submit(17)
    bench.add(*map(lb.event_file, reservations(3, NOW - 90 * DAY + SECOND)))
    assert bench.sweep()["plan"].lines == ["17 deferred E501"]
    assert len(bench.forge.comments(17)) == 2
    bench.now += SECOND
    assert bench.sweep()["score"].lines == ["17 scored"]


def test_the_last_event_tells_why_a_head_waits_now(bench):
    """A reason that comes back is an event again, but no second comment."""
    late = reservations(3, NOW - 90 * DAY + SECOND)
    bench.submit(17, checked=False)
    bench.sweep()
    bench.submit(17)
    bench.add(*map(lb.event_file, late))
    bench.sweep()
    bench.sweep()
    # GitHub no longer tells the age of the account. (The other reason of E504, a check run
    # that is missing, does not come back after E501.)
    (bench.hub / "accounts.json").write_text("{}", encoding="ascii")
    bench.now += SECOND
    bench.sweep()
    bench.sweep()
    codes = [codes for number, outcome, codes in bench.outcomes() if outcome == "deferred"]
    assert codes == [("E504",), ("E501",), ("E504",)]
    assert [text.split()[12] for text in bench.forge.comments(17)] == ["E504", "E501"]
    # The stale rule counts from the last of them.
    bench.now += 30 * DAY
    assert bench.sweep()["plan"].lines == ["17 deferred E504"]
    bench.now += SECOND
    assert bench.sweep()["plan"].lines == ["17 stale"]


def test_both_reasons_of_e504_are_said_at_once(bench):
    """The code is said once per head commit, so the author would not hear of a second reason."""
    pull = bench.submit(17, checked=False)
    bench.forge.register_account("alice", pull.created_at - DAY)
    assert bench.sweep()["plan"].lines == ["17 deferred E504"]
    assert bench.outcomes() == [(17, "deferred", ("E504",))]
    [comment] = bench.forge.comments(17)
    for text in (comment, bench.summary()):
        assert "E504 no completed Submission check run" in text
        assert f"has to add the label {quotas.NEW_ACCOUNT_LABEL}" in text
    bench.submit(17)  # the run was approved, the account is as young as before
    assert bench.sweep()["plan"].lines == ["17 deferred E504"]
    assert len(bench.outcomes()) == len(bench.forge.comments(17)) == 1


def test_reserve_counts_the_quotas_again(bench):
    """One run may not pass more submissions than the slots that are left."""
    bench.add(*map(lb.event_file, reservations(2, NOW - 2 * DAY)))
    for number, login in ((17, "alice"), (18, "alice"), (19, "bob"), (20, "carol"), (21, "dave")):
        name = f"entry-{number}"
        bench.submit(number, submission(name, number / 100), directory=name, login=login)
    steps = bench.sweep()
    assert steps["plan"].outputs == {"n_candidates": 5, "n_decided": 0}
    assert steps["validate"].outputs == {"n_valid": 5, "n_decided": 5}
    # The second pull request of alice has its turn after the first of every account.
    assert steps["reserve"].lines == [
        "17 reserved",
        "19 reserved",
        "20 reserved",
        "21 deferred E502",
        "18 deferred E501",
    ]
    assert steps["score"].lines == ["17 scored", "19 scored", "20 scored"]
    assert [bench.state(number) for number in range(17, 22)] == [
        "closed",
        "open",
        "closed",
        "closed",
        "open",
    ]
    late = [item for item in bench.outcomes() if item[1] == "deferred"]
    assert late == [(18, "deferred", ("E501",)), (21, "deferred", ("E502",))]
    assert "leaderboard" not in "".join(steps["score"].lines)


def test_at_most_20_candidates(bench, planned):
    for number in range(1, 24):
        name = f"entry-{number}"
        bench.submit(number, {"submission.json": b"{}"}, directory=name, login="bob")
    bench.submit(24, paths=changed("a/b", "c/d"), login="bob")
    rejected = event(
        pull_request=22,
        head_sha=bench.forge.pull_request(22).head_sha,
        outcome="rejected",
        codes=("E302",),
        at=NOW - 31 * DAY,
    )
    # The oldest 20 pass; behind them only the stale rule applies.
    assert planned(rejected) == (list(range(1, 21)), ["22 stale"])


# --- the order of the queue ------------------------------------------------------------


def few(bench, limit: int) -> None:
    """Let a run take fewer candidates than the rules do."""
    bench.write_rules({**bench.rules_document, "max_candidates_per_sweep": limit})


def test_the_accounts_take_turns(bench, planned):
    """The oldest of every account, then the second oldest of every account, and so on."""
    owners = {1: "alice", 2: "alice", 3: "alice", 4: "bob", 5: "carol", 6: "bob", 7: "dave"}
    for number, login in owners.items():
        bench.submit(number, directory=f"entry-{number}", login=login)
    few(bench, 100)
    assert planned() == ([1, 4, 5, 7, 2, 6, 3], [])
    few(bench, 5)
    assert planned() == ([1, 4, 5, 7, 2], [])


def test_one_account_cannot_fill_a_run(bench):
    """Attack: as many older pull requests as a run takes, one closed after every check."""
    few(bench, 4)
    for number in range(1, 5):
        name = f"spam-{number:02d}"
        bench.submit(number, submission(name), directory=name, login="bob")
    bench.submit(50, submission("honest-id", 0.2), directory="honest-id")
    bench.start()
    plan = bench.plan()
    assert plan.lines == ["1 candidate", "50 candidate", "2 candidate", "3 candidate"]
    bench.validate()
    bench.forge.close(1)
    assert "50 reserved" in bench.reserve().lines


def test_the_place_is_the_first_check_run_of_the_head_commit(bench, planned):
    first = bench.submit(17, login="alice", run_at=NOW - 3 * SECOND)
    bench.submit(18, login="bob", directory="bob-id", run_at=NOW - 2 * SECOND)
    assert planned() == ([17, 18], [])
    run = CheckRun(1, first.head_sha, "alice/repo", "alice", "completed", "success", NOW)
    # The author closes and reopens the pull request, or a run is started again: nothing is lost.
    bench.forge.register_run(dataclasses.replace(run, run_id=2000))
    assert planned() == ([17, 18], [])
    # Runs of others for the same commit, and of other commits of the author, give no place.
    early = {"created_at": NOW - DAY}
    second = bench.forge.pull_request(18)
    for run_id, changes in enumerate(
        (
            {"head_sha": second.head_sha},
            {"head_sha": second.head_sha, "head_repo": "bob/repo"},
            {"head_sha": second.head_sha, "actor_login": "bob"},
            {"actor_login": "bob", "head_repo": "bob/repo"},
        ),
        start=3000,
    ):
        bench.forge.register_run(dataclasses.replace(run, run_id=run_id, **early, **changes))
    assert planned() == ([17, 18], [])
    # One that waited for approval was made when the commit was pushed.
    waited = {"head_sha": second.head_sha, "head_repo": "bob/repo", "actor_login": "bob"}
    waited |= {"run_id": 4000, "conclusion": "action_required"}
    bench.forge.register_run(dataclasses.replace(run, **waited, **early))
    assert planned() == ([18, 17], [])


def test_an_old_draft_gives_no_place_to_new_files(bench):
    """Attack: a draft of 20 days ago gets the files of a pull request that others can read."""
    old = {"login": "bob", "directory": "snipe-id", "created_at": NOW - 20 * DAY}
    bench.submit(10, submission("snipe-id", 0.3), draft=True, run_at=NOW - 20 * DAY, **old)
    assert bench.sweep()["plan"].lines == []
    bench.submit(50, submission("honest-id"), directory="honest-id", run_at=NOW - 60 * SECOND)
    bench.submit(10, submission("snipe-id"), run_at=NOW - SECOND, **old)
    steps = bench.sweep()
    assert steps["plan"].lines == ["50 candidate", "10 candidate"]
    assert steps["score"].lines == ["50 scored"]
    assert bench.sweep()["validate"].lines == ["10 rejected E405"]
    # With small changes the later entry names the earlier one, and not the other way round.
    bench.submit(11, submission("near-id", 0.10005), **{**old, "directory": "near-id"}, run_at=NOW)
    bench.sweep()
    found = {name: kept["derived_auto"] for name, kept in bench.results_of().items()}
    assert found == {"honest-id": [], "near-id": similar("honest-id")}


def test_the_earlier_place_goes_first_also_when_its_turn_is_later(bench):
    """The copy is the first pull request of its account, the original the third of its own."""
    for number, name in enumerate(("first-id", "second-id", "ridge-glm"), start=1):
        bench.submit(number, submission(name, number / 10), directory=name)
    bench.submit(4, submission("copy-id", 0.30005), directory="copy-id", login="bob")
    bench.submit(5, submission("copy-of-copy", 0.30005), directory="copy-of-copy", login="carol")
    steps = bench.sweep()
    assert steps["plan"].lines == [f"{number} candidate" for number in (1, 4, 5, 2, 3)]
    waiting = "waits: its files agree with those of another candidate"
    assert steps["validate"].lines == [
        *("1 valid", f"4 {waiting}", f"5 {waiting}", "2 valid", "3 valid")
    ]
    assert steps["validate"].outputs["n_valid"] == 3
    assert steps["reserve"].lines == [
        *("4 waits for the next run", "5 waits for the next run"),
        *("1 reserved", "3 reserved", "2 reserved"),
    ]
    assert bench.results_of()["ridge-glm"]["derived_auto"] == []


def test_a_head_that_ended_void_goes_behind_the_others(bench, planned):
    pulls = [
        bench.submit(number, directory=f"entry-{number}", login=login)
        for number, login in ((17, "alice"), (18, "bob"), (19, "alice"), (20, "carol"))
    ]
    bench.submit(21, directory="entry-21", login="dave", checked=False)
    late = {"at": NOW - 100 * DAY, "outcome": "void", "codes": ("E900",)}
    void = event(pull_request=17, head_sha=pulls[0].head_sha, **late)
    assert planned() == ([17, 18, 20, 19], ["21 deferred E504"])
    assert planned(void) == ([18, 19, 20, 17], ["21 deferred E504"])
    few(bench, 3)
    assert planned() == ([18, 19, 20], [])
    # The next head commit has not failed yet; nor has another pull request.
    bench.submit(17, submission("entry-17", 0.2), directory="entry-17")
    assert planned() == ([17, 18, 20], [])


def test_heads_without_a_finished_run_go_last(bench, planned):
    bench.submit(16, directory="entry-16", login="alice", checked=False)
    bench.submit(17, directory="entry-17", login="alice")
    bench.submit(18, directory="entry-18", login="bob")
    assert planned() == ([17, 18], ["16 deferred E504"])
    few(bench, 2)
    assert planned() == ([17, 18], [])


def test_pull_requests_whose_runs_were_not_read_wait_without_a_word(bench, monkeypatch):
    for number, login in ((17, "alice"), (18, "bob")):
        bench.submit(number, directory=f"entry-{number}", login=login)
    real = LocalForge.check_runs

    def lost(self, pulls):
        found = real(self, pulls)
        del found[17]
        return found

    with monkeypatch.context() as patch:
        patch.setattr(LocalForge, "check_runs", lost)
        plan = bench.plan()
    assert plan.lines == ["17 waits: its check runs could not be read", "18 candidate"]
    assert plan.outputs == {"n_candidates": 1, "n_decided": 0}

    def down(self, pulls):
        raise ForgeUnavailableError("GitHub is not available")

    with monkeypatch.context() as patch:
        patch.setattr(LocalForge, "check_runs", down)
        plan = bench.plan()
    assert plan.outputs == {"n_candidates": 0, "n_decided": 0}
    assert plan.lines == ["GitHub is not available: the other pull requests wait for the next run"]


def test_the_lookups_of_jobs_are_bounded(bench, planned, monkeypatch):
    """Runs without a started job, which an account can make in any number."""
    pull = bench.submit(17, checked=False)
    run = CheckRun(0, pull.head_sha, "alice/repo", "alice", "completed", "failure", NOW)
    for k in range(9):
        open_one = {"status": "in_progress", "conclusion": None}
        bench.forge.register_run(dataclasses.replace(run, run_id=5000 + k, **open_one))
    for k in range(50):
        bench.forge.register_run(dataclasses.replace(run, run_id=1000 + k), job_started=False)
    real, looked = LocalForge.job_started, []

    def counted(self, run):
        looked.append(run.run_id)
        return real(self, run)

    monkeypatch.setattr(LocalForge, "job_started", counted)
    assert planned() == ([], ["17 deferred E504"])
    assert looked == [1049, 1048, 1047, 1046, 1045]
    looked.clear()
    for run_id in (1047, 1048):
        bench.forge.register_run(dataclasses.replace(run, run_id=run_id))
    assert planned() == ([17], [])
    assert looked == [1049, 1048]


# --- longer than GitHub keeps a check run ----------------------------------------------


def forget(bench, *run_ids: int) -> None:
    """Delete check runs, as GitHub does after 90 days."""
    for run_id in run_ids:
        (bench.hub / "runs" / f"{run_id}.json").unlink()


def waited(pull: PullRequest, code: str = "E501", **changes: Any) -> Event:
    """Return the event of a sweep that deferred the head of a pull request."""
    values = {
        "pull_request": pull.number,
        "head_sha": pull.head_sha,
        "login": pull.user_login,
        "user_id": pull.user_id,
        "submission_id": None,
        "outcome": "deferred",
        "codes": (code,),
        "run_id": 50,
    }
    return event(**{**values, **changes})


def test_an_entry_that_outlives_its_check_run_is_scored(bench, monkeypatch):
    """E501 can last as long as GitHub keeps the run, and the run is older than the wait."""
    bench.add(*map(lb.event_file, reservations(3, NOW - SECOND)))
    bench.submit(17)
    assert bench.sweep()["plan"].lines == ["17 deferred E501"]
    forget(bench, 1017)
    asked = []
    monkeypatch.setattr(LocalForge, "job_started", lambda self, run: asked.append(run))
    bench.now = NOW + 90 * DAY - 2 * SECOND  # the last second before the slot opens
    assert bench.sweep()["plan"].lines == ["17 deferred E501"]
    assert len(bench.forge.comments(17)) == 1  # nobody is told to wait for an approval
    bench.now += SECOND
    steps = bench.sweep()
    assert steps["score"].lines == ["17 scored"]
    assert [step.status for step in steps.values()] == [0] * 6
    assert asked == []


def test_an_entry_that_no_run_looked_at_needs_a_new_commit(bench):
    """The leaderboard was off for longer than GitHub keeps a run: nothing shows the check."""
    bench.submit(17)
    forget(bench, 1017)
    bench.now += 91 * DAY
    assert bench.sweep()["plan"].lines == ["17 deferred E504"]
    # That event proves nothing either; a new commit is checked again.
    assert bench.sweep()["plan"].lines == ["17 deferred E504"]
    bench.submit(17, submission(value=0.2), run_at=bench.now)
    assert bench.sweep()["score"].lines == ["17 scored"]


@pytest.mark.parametrize(
    ("changes", "passes"),
    [
        ({}, True),
        ({"codes": ("E502",)}, True),
        ({"outcome": "void", "codes": ("E900",), "submission_id": "ridge-glm"}, True),
        ({"codes": ("E503",)}, False),
        ({"codes": ("E504",)}, False),
        ({"mode": "reference"}, False),
        ({"mode": "reference", "outcome": "void", "codes": ("E900",)}, False),
        ({"suite": "suite-practice"}, False),
        ({"pull_request": 18}, False),
        ({"head_sha": "1" * 40}, False),
    ],
)
def test_what_stands_for_a_deleted_run(bench, planned, changes, passes):
    pull = bench.submit(17, checked=False)
    changes = {"submission_id": "ridge-glm", **changes}
    assert planned(waited(pull, **changes)) == (
        ([17], []) if passes else ([], ["17 deferred E504"])
    )


def test_the_same_head_commit_in_another_pull_request(bench, planned):
    """Attack: a pull request with the public head commit of one that has waited long."""
    pull = bench.submit(17, checked=False)
    twin = dataclasses.replace(
        pull, number=18, user_login="bob", user_id=IDS["bob"], head_repo="bob/repo"
    )
    bench.forge.register(twin, bench.forge.changed_files(17))
    proof = waited(pull, at=NOW - 80 * DAY)
    assert planned(proof) == ([17], ["18 deferred E504"])
    # With a check run of its own it passes, at the place of that run.
    run = CheckRun(5, twin.head_sha, "bob/repo", "bob", "completed", "success", NOW - 70 * DAY)
    bench.forge.register_run(run)
    assert planned(proof) == ([17, 18], [])


def test_a_head_that_somebody_else_pushed_proves_nothing(bench):
    """Its run has another actor, so E504 stays, however often a sweep looks at it."""
    bench.add(*map(lb.event_file, reservations(3, NOW - DAY)))
    pull = bench.submit(17, checked=False)
    run = CheckRun(5, pull.head_sha, "alice/repo", "bob", "completed", "success", NOW)
    bench.forge.register_run(run)
    for _ in range(3):
        assert bench.sweep()["plan"].lines == ["17 deferred E504"]
        bench.now += DAY


def test_the_proof_gives_the_place_when_the_run_is_gone(bench, planned):
    first = bench.submit(17, login="alice", run_at=NOW - 80 * DAY)
    bench.submit(18, login="bob", directory="bob-id", run_at=NOW - 79 * DAY)
    # While the run is there it is the earlier one, so the event changes nothing.
    assert planned(waited(first, at=NOW - 78 * DAY)) == ([17, 18], [])
    forget(bench, 1017)
    assert planned() == ([18, 17], [])
    # The first of several events counts.
    assert planned(waited(first, at=NOW - 79 * DAY - SECOND, run_id=51)) == ([17, 18], [])
    # A run that the author started again later takes nothing away.
    again = CheckRun(2000, first.head_sha, "alice/repo", "alice", "completed", "success", NOW)
    bench.forge.register_run(again)
    assert planned() == ([17, 18], [])


def test_a_new_run_takes_nothing_from_the_proof(bench, planned, monkeypatch):
    """The author opened the pull request again, and the new run waits for an approval."""
    pull = bench.submit(17, checked=False)
    bench.submit(18, login="bob", directory="bob-id")
    run = CheckRun(1, pull.head_sha, "alice/repo", "alice", "in_progress", None, NOW)
    real, asked = LocalForge.job_started, []

    def counted(self, run):
        asked.append(run.run_id)
        return real(self, run)

    monkeypatch.setattr(LocalForge, "job_started", counted)
    bench.forge.register_run(run, job_started=False)
    assert planned(waited(pull, at=NOW - 80 * DAY)) == ([17, 18], [])
    waits = dataclasses.replace(run, run_id=2, status="completed", conclusion="action_required")
    bench.forge.register_run(waits, job_started=False)
    assert planned() == ([17, 18], [])
    # Nobody approved it in time: it is completed, and no job of it ever started.
    late = dataclasses.replace(waits, run_id=3, conclusion="failure")
    bench.forge.register_run(late, job_started=False)
    assert planned() == ([17, 18], [])
    assert asked == [1018] * 3  # the run of 18 alone


@pytest.mark.parametrize(("copied", "first", "second"), [(79, 18, 17), (81, 17, 18)])
def test_the_place_of_the_proof_decides_between_equal_files(bench, copied, first, second):
    """Pull request 18 was opened 90 days ago; its first proof is 80 days old, its run is gone."""
    opened, proved = NOW - 90 * DAY, NOW - 80 * DAY
    pull = bench.submit(18, checked=False, created_at=opened)
    files, at = submission("copy-id"), NOW - copied * DAY
    bench.submit(17, files, directory="copy-id", login="bob", created_at=opened, run_at=at)
    bench.add(lb.event_file(waited(pull, at=proved)))
    steps = bench.sweep()
    planned = json.loads((bench.queue / "plan.json").read_bytes())["candidates"]
    places = {candidate["pull_request"]: candidate["place"] for candidate in planned}
    assert places == {18: lb.time_text(proved), 17: lb.time_text(at)}
    decisions = sweep.read_decisions(bench.queue, Run.from_environment())
    assert {item["pull_request"]: item["after"] for item in decisions} == {
        first: [],
        second: [first],
    }
    assert steps["score"].lines == [f"{first} scored"]


def test_a_place_can_fall_back_when_the_run_is_gone(bench, planned):
    """The rules say so: a proof is later than its run, by days if that waited for approval."""
    first = bench.submit(18, login="alice", run_at=NOW - 90 * DAY)
    second = bench.submit(17, login="bob", directory="bob-id", run_at=NOW - 89 * DAY)
    third = bench.submit(16, login="carol", directory="carol-id", run_at=NOW - 88 * DAY)
    unapproved = waited(first, "E504", at=NOW - 89 * DAY, run_id=50)
    together = [waited(pull, at=NOW - 80 * DAY, run_id=51) for pull in (first, third)]
    assert planned(unapproved, waited(second, at=NOW - 88 * DAY), *together) == ([18, 17, 16], [])
    forget(bench, 1016, 1017, 1018)
    # Two proofs of one scoring run have the same time, and the lower number goes first.
    assert planned() == ([17, 16, 18], [])


def test_a_proof_stands_for_runs_that_cannot_be_read(bench, planned, monkeypatch, capfd):
    pull = bench.submit(17, run_at=NOW - 80 * DAY)
    bench.submit(18, login="bob", directory="bob-id", run_at=NOW - 79 * DAY)
    bench.submit(19, login="carol", directory="carol-id", run_at=NOW - 90 * DAY)
    real = LocalForge.check_runs

    def lost(self, pulls):
        found = real(self, pulls)
        del found[17], found[19]
        return found

    monkeypatch.setattr(LocalForge, "check_runs", lost)
    capfd.readouterr()
    assert planned(waited(pull, at=NOW - 78 * DAY)) == ([18, 17], [])
    assert capfd.readouterr().out == "19 waits: its check runs could not be read\n"


def test_events_that_prove_nothing_give_no_place(bench, planned):
    first = bench.submit(17, login="alice", run_at=NOW - 3 * SECOND)
    bench.submit(18, login="bob", directory="bob-id", run_at=NOW - 4 * SECOND)
    early = [waited(first, code, at=NOW - DAY + SECOND) for code in ("E503", "E504")]
    assert planned(*(dataclasses.replace(e, run_id=60 + k) for k, e in enumerate(early))) == (
        [18, 17],
        [],
    )


def test_a_void_head_without_a_run_stays_behind_the_others(bench, planned):
    pulls = [
        bench.submit(number, directory=f"entry-{number}", login=login, checked=number != 17)
        for number, login in ((17, "alice"), (18, "bob"), (19, "carol"))
    ]
    bench.submit(20, directory="entry-20", login="dave", checked=False)
    void = {"outcome": "void", "codes": ("E900",), "submission_id": "entry-17"}
    reserved = {"outcome": "reserved", "codes": (), "submission_id": "entry-17"}
    late = [waited(pulls[0], at=NOW - 100 * DAY, **each) for each in (reserved, void)]
    assert planned(*late) == ([18, 19, 17], ["20 deferred E504"])


def test_the_age_is_examined_also_with_a_proof(bench, planned):
    pull = bench.submit(17, checked=False)
    bench.forge.register_account("alice", pull.created_at - 30 * DAY + SECOND)
    assert planned(waited(pull)) == ([], ["17 deferred E504"])
    [decision] = plan_decisions(bench)
    assert [message for _, message in decision["problems"]] == [
        "account 'alice' was created less than 30 days before this pull request; a maintainer "
        "has to add the label leaderboard:allow-new-account"
    ]


def plan_decisions(bench) -> list[dict[str, Any]]:
    """Return what `plan` decides on the ledger of the fixture `planned`."""
    _, decisions = sweep.plan(
        bench.forge,
        Run(SUITE, "sweep", None, 1, 1),
        ledger=bench.root / "plain",
        rules=lb.read_rules(bench.rules, SUITE),
        max_files=MAX_FILES,
        now=NOW,
    )
    return decisions


def test_e503_is_said_also_when_the_run_is_gone(bench, planned):
    """The event that followed the check shows that the pull request is a submission."""
    pull = bench.submit(17, checked=False)
    assert planned(*refusals(10)) == ([], [])
    assert planned(waited(pull)) == ([], ["17 deferred E503"])


# --- E503 before anything is read ------------------------------------------------------


def refusals(n: int, **changes: Any) -> list[Event]:
    old = {"outcome": "rejected", "codes": ("E302",), "at": NOW - DAY, **changes}
    return [event(pull_request=900 + k, **old) for k in range(n)]


def test_an_account_at_its_limit_of_rejections_is_not_examined(bench, planned, monkeypatch):
    outside = ChangedFile("README.md", "modified")
    bench.submit(17, paths=[*changed("ridge-glm/x.npy"), outside])
    bench.submit(18, directory="other-id", login="bob")
    listed = []
    real = LocalForge.changed_files

    def counted(self, number, *arguments):
        listed.append(number)
        return real(self, number, *arguments)

    monkeypatch.setattr(LocalForge, "changed_files", counted)
    assert planned(*refusals(9)) == ([18], ["17 rejected E401"])
    listed.clear()
    assert planned(*refusals(10)) == ([18], ["17 deferred E503"])
    assert listed == [18]


def test_rejections_of_the_running_plan_count(bench):
    """Attack: many broken pull requests at once, which `plan` rejects without a limit."""
    for number in range(1, 15):
        bench.submit(number, paths=changed("a/b", "c/d"))
    bench.submit(50, directory="honest-id", login="bob")
    steps = bench.sweep()
    assert steps["plan"].lines == [
        "50 candidate",
        *(f"{number} rejected E402" for number in range(1, 11)),
        *(f"{number} deferred E503" for number in range(11, 15)),
    ]
    assert {name: step.status for name, step in steps.items() if step.status} == {}
    assert sum(outcome == "rejected" for _, outcome, _ in bench.outcomes()) == 10
    bench.now += 7 * DAY
    again = bench.sweep()["plan"].lines
    assert again == [f"{number} rejected E402" for number in range(11, 15)]


def test_heads_pushed_after_the_limit_are_not_rejected(bench):
    """Attack: one broken head commit of a pull request after the other."""
    paths = [*changed("ridge-glm/x.npy"), ChangedFile("README.md", "modified")]
    for k in range(12):
        bench.submit(17, submission(value=0.1 + k / 100), paths=paths)
        bench.sweep()
        bench.now += 60 * SECOND
    outcomes = [(outcome, codes) for _, outcome, codes in bench.outcomes()]
    assert outcomes == [("rejected", ("E401",))] * 10 + [("deferred", ("E503",))] * 2


def test_e503_says_nothing_about_a_pull_request_without_a_check_run(bench, planned):
    """The check runs for submissions only; without one it may be about anything else."""
    bench.submit(17, checked=False, paths=[ChangedFile("docs/index.md", "modified")])
    assert planned(*refusals(10)) == ([], [])


# --- the stale rule --------------------------------------------------------------------


def test_stale_pull_requests(bench, planned):
    pull = bench.submit(17)
    refused = event(
        pull_request=17, head_sha=pull.head_sha, outcome="rejected", codes=("E302",), at=NOW
    )
    assert planned(refused, now=NOW + 30 * DAY) == ([], [])
    assert planned(now=NOW + 30 * DAY + SECOND) == ([], ["17 stale"])
    bench.submit(17, submission(value=0.2))  # a new push starts again
    assert planned(now=NOW + 31 * DAY) == ([17], [])


def test_a_stale_pull_request_is_closed(bench):
    bench.submit(17, checked=False)
    bench.sweep()
    bench.now += 30 * DAY + SECOND
    before = bench.outcomes()
    steps = bench.sweep()
    assert list(steps) == ["plan", "record"]
    assert steps["record"].lines == ["17 stale"]
    assert bench.state(17) == "closed"
    assert bench.outcomes() == before
    assert bench.forge.comments(17)[1].startswith("Closed: the last check of this pull request")
    # Opened again with the same head commit, it is closed again.
    bench.forge.reopen(17)
    bench.sweep()
    assert bench.state(17) == "closed"


def test_a_stale_pull_request_that_moves_is_left_alone(bench):
    bench.submit(17, checked=False)
    bench.sweep()
    bench.now += 31 * DAY
    bench.start()
    plan = bench.plan()
    bench.submit(17, submission(value=0.2))
    assert plan.lines == ["17 stale"]
    bench.record()
    assert bench.state(17) == "open"
    assert len(bench.forge.comments(17)) == 1


# --- reserve ---------------------------------------------------------------------------


def test_a_head_that_moved_is_not_reserved(bench):
    bench.submit(17)
    bench.start()
    bench.plan()
    bench.validate()
    bench.submit(17, submission(value=0.2))
    done = bench.reserve()
    assert done.outputs == {"n_reserved": 0}
    assert done.lines == ["17 changed since it was validated"]
    assert bench.state(17) == "open"
    assert bench.record().lines == []
    assert bench.outcomes() == []
    assert bench.forge.comments(17) == []
    assert bench.sweep()["score"].lines == ["17 scored"]


def test_a_pull_request_that_its_author_closed_stays_closed(bench):
    bench.submit(17)
    bench.start()
    bench.plan()
    bench.validate()
    bench.forge.close(17)
    assert bench.reserve().outputs == {"n_reserved": 0}
    bench.record()
    assert bench.state(17) == "closed"
    assert bench.outcomes() == []


def test_a_pull_request_that_cannot_be_closed(bench, monkeypatch):
    bench.submit(17)
    bench.submit(18, submission("other-id", 0.2), directory="other-id", login="bob")
    wrap = failing(ForgeError("no"), 17)
    monkeypatch.setattr(LocalForge, "close", wrap(LocalForge.close))
    steps = bench.sweep()
    assert steps["reserve"].lines == ["18 reserved", "17 rejected E499"]
    assert bench.state(17) == "open"
    assert (17, "rejected", ("E499",)) in bench.outcomes()
    assert steps["score"].lines == ["18 scored"]


@pytest.mark.parametrize("arrives", [True, False])
@pytest.mark.parametrize("kind", [ForgeError, ForgeUnavailableError])
def test_one_lost_answer_to_a_close_rejects_nobody(bench, monkeypatch, arrives, kind):
    bench.submit(17)
    bench.submit(18, submission("other-id", 0.2), directory="other-id", login="bob")
    real, calls = LocalForge.close, []

    def lost(self, number):
        calls.append(number)
        if len(calls) > 1:
            return real(self, number)
        if arrives:
            real(self, number)
        raise kind("the state of pull 17: HTTP status 502", 502)

    monkeypatch.setattr(LocalForge, "close", lost)
    steps = bench.sweep()
    assert steps["reserve"].lines == ["17 reserved", "18 reserved"]
    assert calls == ([17, 18] if arrives else [17, 17, 18])
    assert steps["score"].lines == ["17 scored", "18 scored"]


def test_a_pull_request_that_is_opened_again_while_it_is_closed(bench, monkeypatch):
    """Only a pull request that is closed when it is read again has a head that cannot move."""
    bench.submit(17)
    monkeypatch.setattr(LocalForge, "close", LocalForge.pull_request)
    steps = bench.sweep()
    assert steps["reserve"].lines == ["17 changed since it was validated"]
    assert bench.outcomes() == []
    assert bench.state(17) == "open"


def no_answer(self, *arguments):
    raise ForgeUnavailableError("GitHub is not available", 502)


def test_an_outage_leaves_no_pull_request_closed(bench, monkeypatch):
    """The close arrives; after it GitHub answers nothing, the reopening included."""
    bench.submit(17)
    bench.submit(18, submission("other-id", 0.2), directory="other-id", login="bob")
    real = LocalForge.close

    def last_words(self, number):
        real(self, number)
        for name in ("pull_request", "close", "reopen"):
            patch.setattr(LocalForge, name, no_answer)
        no_answer(self)

    bench.start()
    bench.plan()
    bench.validate()
    with monkeypatch.context() as patch:
        patch.setattr(LocalForge, "close", last_words)
        done = bench.reserve()
    assert (done.status, done.outputs) == (0, {"n_reserved": 0})
    assert done.lines == [
        "GitHub is not available: the other submissions wait for the next run",
        "17 is not reserved and could not be opened again",
    ]
    assert [bench.state(number) for number in (17, 18)] == ["closed", "open"]
    assert bench.record().lines == ["17 released"]
    assert bench.state(17) == "open"
    assert bench.outcomes() == []
    assert bench.sweep()["score"].lines == ["17 scored", "18 scored"]


def test_a_failed_push_leaves_no_pull_request_closed(bench, monkeypatch):
    """The outage that stops the push stops the reopening too."""
    bench.submit(17)
    bench.submit(18, submission("other-id", 0.2), directory="other-id", login="bob")

    def refuse(*args, **options):
        raise LedgerError("the push failed 3 times")

    bench.start()
    bench.plan()
    bench.validate()
    broken = failing(ForgeError(SECRET, 502), 17)(LocalForge.reopen)
    with monkeypatch.context() as patch:
        patch.setattr(sweep, "append", refuse)
        patch.setattr(LocalForge, "reopen", broken)
        done = bench.reserve()
        assert (done.status, done.outputs) == (1, {"n_reserved": 0})
        assert done.lines == ["17 is not reserved and could not be opened again"]
        assert [bench.state(number) for number in (17, 18)] == ["closed", "open"]
        # If the last job fails too, a maintainer reads it in the summary.
        done = bench.record()
        assert done.lines == ["17 released", "17 reopening failed: ForgeError 502"]
        assert "17 reopening failed: ForgeError 502" in bench.summary()
    assert bench.record().lines == ["17 released"]
    assert bench.state(17) == "open"
    assert bench.forge.comments(17) == []


def test_a_moved_head_that_could_not_be_opened_again(bench, monkeypatch):
    bench.submit(17)
    bench.start()
    bench.plan()
    bench.validate()
    bench.submit(17, submission(value=0.2))
    with monkeypatch.context() as patch:
        patch.setattr(LocalForge, "reopen", no_answer)
        assert bench.reserve().lines == [
            "17 changed since it was validated",
            "17 is not reserved and could not be opened again",
        ]
    assert bench.state(17) == "closed"
    assert bench.record().lines == ["17 released"]  # the bot closed it, whatever its head is
    assert bench.state(17) == "open"


def test_a_push_that_fails_reserves_nothing(bench, monkeypatch):
    bench.submit(17)
    bench.submit(18, paths=changed("a/b", "c/d"), login="bob")

    def refuse(*args, **options):
        assert bench.state(17) == "closed"
        raise LedgerError("the push failed 3 times; the last: git push")

    with monkeypatch.context() as patch:
        patch.setattr(sweep, "append", refuse)
        steps = bench.sweep()
    assert steps["reserve"].status == 1
    assert steps["reserve"].outputs == {"n_reserved": 0}
    assert "nothing is reserved: the push failed" in steps["reserve"].errors
    assert bench.state(17) == "open"
    # The other decisions are recorded, and the next sweep scores the submission.
    assert bench.outcomes() == [(18, "rejected", ("E402",))]
    assert bench.forge.comments(17) == []
    assert bench.sweep()["score"].lines == ["17 scored"]


def test_a_reserve_job_that_breaks_off(bench, monkeypatch):
    bench.submit(17)

    def killed(*args, **options):
        raise KeyboardInterrupt

    bench.start()
    bench.plan()
    bench.validate()
    with monkeypatch.context() as patch:
        patch.setattr(sweep, "append", killed)
        with pytest.raises(KeyboardInterrupt):
            bench.reserve()
    assert bench.state(17) == "closed"
    assert not (bench.reserved / "reserved.json").exists()
    assert bench.record().lines == ["17 unfinished"]
    assert bench.state(17) == "open"
    assert bench.outcomes() == []


def test_a_push_whose_answer_was_lost_is_void(bench, monkeypatch):
    """The reservations count from the ledger, not from what `reserve` believes."""
    bench.submit(17)
    real = sweep.append

    def lost(*args, **options):
        real(*args, **options)
        raise LedgerError("the push failed")

    with monkeypatch.context() as patch:
        patch.setattr(sweep, "append", lost)
        steps = bench.sweep()
    assert steps["record"].lines == ["17 void"]
    assert bench.outcomes() == [(17, "reserved", ()), (17, "void", ("E900",))]
    assert bench.sweep()["score"].lines == ["17 scored"]


# --- truth and score -------------------------------------------------------------------


def test_truth_leaves_nothing_after_a_failure(bench, monkeypatch):
    bench.submit(17)

    def broken(spec, manifest, **options):
        print(SECRET)
        print(SECRET, file=sys.stderr)
        raise RuntimeError(f"{SECRET} {options['key'].hex()}")

    bench.start()
    bench.plan()
    bench.validate()
    bench.reserve()
    with monkeypatch.context() as patch:
        patch.setattr(_build, "truth_table", broken)
        done = bench.truth()
    assert (done.status, done.lines, done.errors) == (1, ["truth step failed"], "")
    assert not bench.truths.exists()
    assert "INSBENCH_SUITE_KEY" not in os.environ
    assert bench.record().lines == ["17 void"]


def test_truth_fails_without_a_word(bench, monkeypatch):
    bench.submit(17)
    bench.start()
    bench.plan()
    bench.validate()
    bench.reserve()

    def warn(spec, manifest, **options):
        warnings.warn(SECRET, RuntimeWarning, stacklevel=1)
        return cached_truth_table(spec, manifest, **options)

    def interrupt(*args, **options):
        raise KeyboardInterrupt(SECRET)

    checked = []

    def real_suite(patch):
        """Take the suite for one that is no practice suite, of another generator."""
        patch.setattr(_keys, "check_key", lambda *arguments: checked.append(arguments))
        load = sweep._load_suite

        def strict(*arguments):
            definition, manifest = load(*arguments)
            return dataclasses.replace(definition, practice=False, generator="9.9.9"), manifest

        patch.setattr(sweep, "_load_suite", strict)

    cases = {
        "a warning": lambda patch: patch.setattr(_build, "truth_table", warn),
        "an interrupt": lambda patch: patch.setattr(_build, "truth_table", interrupt),
        "another version": real_suite,
        "another key": lambda patch: patch.setenv("OTHER_KEY", "ff" * 32),
        "no key": lambda patch: patch.delenv("OTHER_KEY"),
    }
    options = ("truth", "--reserved", bench.reserved, "--suite-data", DATA, "--out", bench.truths)
    for name, prepare in cases.items():
        with monkeypatch.context() as patch, warnings.catch_warnings():
            warnings.simplefilter("default")  # not the errors that pytest makes of warnings
            patch.setenv("OTHER_KEY", KEY.hex())
            prepare(patch)
            done = bench.step(sweep.main, *options, "--key-env", "OTHER_KEY")
        assert (done.status, done.lines, done.errors) == (1, ["truth step failed"], ""), name
        assert not bench.truths.exists(), name
    assert checked == []  # the version is compared before the key is used
    monkeypatch.setenv("OTHER_KEY", KEY.hex())
    assert bench.step(sweep.main, *options, "--key-env", "OTHER_KEY").status == 0


def test_files_of_the_truth_step(bench):
    bench.submit(17)
    bench.sweep()
    names = sorted(path.name for path in bench.truths.iterdir())
    assert names == ["L0-H01.truth.npz", "ledger-mac.key"]  # hidden tasks of the needed cells
    assert stat.S_IMODE(bench.truths.stat().st_mode) == 0o700
    for path in bench.truths.iterdir():
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    mac = (bench.truths / "ledger-mac.key").read_bytes()
    assert mac == _keys.ledger_key(KEY, SUITE)
    assert KEY.hex() not in os.environ.values()


def prepared(bench) -> None:
    """Bring two submissions to the step ``score``."""
    bench.submit(17)
    bench.submit(18, submission("other-id", 0.2), directory="other-id", login="bob")
    bench.start()
    bench.plan()
    bench.validate()
    bench.reserve()
    assert bench.truth().status == 0


def test_score_says_nothing_about_a_failure(bench, monkeypatch):
    prepared(bench)
    table = _truth.read_truth(bench.truths / "L0-H01.truth.npz")

    def broken(kind):
        """Return a truth source that fails once, with a secret wherever it could leak."""
        calls = []

        def source(path):
            secret = SECRET
            calls.append(path)
            if len(calls) > 1:
                return table
            print(secret)
            print(secret, file=sys.stderr)
            if kind is UserWarning:
                warnings.warn(secret, stacklevel=1)
            raise kind(secret)

        return source

    for kind in (MemoryError, UserWarning, RuntimeError):
        shutil.rmtree(bench.results, ignore_errors=True)
        monkeypatch.setattr(_truth, "read_truth", broken(kind))
        done = bench.score()
        assert (done.status, done.lines, done.errors) == (1, ["17 E900", "18 scored"], "")
        assert [path.name for path in bench.results.iterdir()] == ["18.json"]
    recorded = bench.record()
    assert recorded.lines == ["17 void", "18 scored"]
    assert bench.state(17) == "open"
    assert bench.state(18) == "closed"
    comment = f"E900 internal scoring error in run {bench.run_id}; nothing was scored"
    assert bench.forge.comments(17)[0].startswith(comment)
    assert SECRET not in bench.summary()


def test_an_interrupted_score_step_names_the_rest(bench, monkeypatch):
    prepared(bench)

    def killed(*args, **options):
        raise KeyboardInterrupt(SECRET)

    monkeypatch.setattr(_scoring, "score_submission", killed)
    done = bench.score()
    assert (done.status, done.lines, done.errors) == (1, ["17 E900", "18 E900"], "")


def test_score_checks_the_canonical_files_again(bench):
    prepared(bench)
    path = bench.queue / "17" / "0.npy"
    path.write_bytes(prediction(0.3))
    assert bench.score().lines == ["17 E900", "18 scored"]
    decisions = bench.queue / "decisions.json"
    document = json.loads(decisions.read_bytes())
    # Even with the digest changed too, the digest of the whole submission differs.
    document["decisions"][0]["files"][0]["sha256"] = sweep._sha256(path.read_bytes())
    decisions.write_bytes(lb.file_bytes(document))
    assert bench.score().lines == ["17 E900", "18 scored"]
    path.write_bytes(prediction(0.1)[:-4] + np.array([np.nan], dtype="<f4").tobytes())
    assert bench.score().lines == ["17 E900", "18 scored"]


def test_score_verifies_the_ledger_first(bench, record_document):
    forged = record_document(
        "forged-id", suite=SUITE, submission={"suite": SUITE}, submitter={"login": "bob", "id": 9}
    )
    bench.submit(17)
    bench.start()
    bench.plan()
    bench.validate()
    bench.reserve()
    bench.truth()
    bench.add(lb.result_file(lb.sign_result(forged, KEY)))  # not the key of the ledger
    done = bench.score()
    assert (done.status, done.lines, done.errors) == (1, ["ledger verification failed"], "")
    assert bench.record().lines == ["17 void"]


def test_score_needs_the_reservation_of_its_own_run(bench, monkeypatch):
    """A reservation of an earlier run, void since, debits nothing."""
    bench.submit(17)
    with monkeypatch.context() as patch:
        patch.setattr(_build, "truth_table", cached_only_open)
        bench.sweep()
    assert [outcome for _, outcome, _ in bench.outcomes()] == ["reserved", "void"]
    bench.start()
    bench.plan()
    bench.validate()
    with monkeypatch.context() as patch:
        patch.setattr(sweep, "append", lambda *args, **options: COMMIT)  # nothing is pushed
        assert bench.reserve().lines == ["17 reserved"]
    bench.truth()
    done = bench.score()
    assert (done.status, done.lines) == (1, ["17 E900"])


def test_score_without_its_inputs(bench):
    bench.start()
    done = bench.score()
    assert (done.status, done.lines, done.errors) == (1, ["score step failed"], "")
    prepared(bench)
    bench.lock.unlink()
    done = bench.score()
    assert (done.status, done.lines, done.errors) == (1, ["17 E900", "18 E900"], "")


def test_the_commands_as_the_workflow_starts_them(bench):
    """`truth` and `score` in processes of their own, with warnings as errors."""
    bench.submit(17)
    bench.start()
    bench.plan()
    bench.validate()
    bench.reserve()
    commands = {
        "truth": ("--key-env", "INSBENCH_SUITE_KEY"),
        "score": (
            *("--queue", bench.queue, "--truth", bench.truths, "--ledger", bench.checkout()),
            *("--rules", bench.rules, "--lock", bench.lock),
        ),
    }
    for name, options in commands.items():
        out = bench.truths if name == "truth" else bench.results
        key = {"INSBENCH_SUITE_KEY": KEY.hex()} if name == "truth" else {}
        done = subprocess.run(
            [
                *(sys.executable, "-W", "error", "-m", "leaderboard.sweep", name),
                *("--reserved", bench.reserved, "--suite-data", DATA, "--out", out),
                *options,
            ],
            cwd=ROOT,
            env={**os.environ, **key},
            capture_output=True,
            text=True,
            check=False,
        )
        expected = {"truth": "truth step done\n", "score": "17 scored\n"}[name]
        assert (done.returncode, done.stdout, done.stderr) == (0, expected, "")
    bench.record()
    assert list(bench.results_of()) == ["ridge-glm"]


# --- record ----------------------------------------------------------------------------


def test_a_void_reservation_starts_again(bench, monkeypatch):
    bench.submit(17)
    with monkeypatch.context() as patch:
        patch.setattr(_build, "truth_table", cached_only_open)
        for _ in range(2):
            steps = bench.sweep()
            assert steps["truth"].lines == ["truth step failed"]
            assert "score" not in steps
            assert bench.state(17) == "open"
    assert [outcome for _, outcome, _ in bench.outcomes()] == ["reserved", "void"] * 2
    assert len(bench.forge.comments(17)) == 1  # E900 is said once per head commit
    rules = lb.read_rules(bench.rules, SUITE)
    assert quotas.counted_reservations(bench.events(), rules.suite) == []
    assert bench.sweep()["score"].lines == ["17 scored"]


def test_e900_is_said_for_every_head_commit(bench, monkeypatch):
    monkeypatch.setattr(_build, "truth_table", cached_only_open)
    for value in (0.1, 0.2):
        bench.submit(17, submission(value=value))
        assert bench.sweep()["record"].lines == ["17 void"]
        assert bench.sweep()["record"].lines == ["17 void"]
    assert len(bench.forge.comments(17)) == 2


def test_a_run_that_is_started_again(bench, monkeypatch):
    """All jobs of a run again: the second attempt has its own files and its own slot."""
    bench.submit(17)
    with monkeypatch.context() as patch:
        patch.setattr(_build, "truth_table", cached_only_open)
        bench.sweep()
    bench.run_id -= 1
    bench.start()
    shutil.rmtree(bench.queue.parent)
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    assert bench.rest(bench.plan())["record"].lines == ["17 scored"]
    found = [(event.run_id, event.run_attempt, event.outcome) for event in bench.events()]
    assert found == [
        (bench.run_id, attempt, outcome)
        for attempt, outcome in ((1, "reserved"), (1, "void"), (2, "reserved"), (2, "scored"))
    ]
    assert len(quotas.counted_reservations(bench.events(), SUITE)) == 1


def test_record_ends_the_reservations_of_its_own_attempt_alone(bench):
    prepared(bench)
    run = Run.from_environment()

    def found(attempt):
        return record.outcomes(
            dataclasses.replace(run, run_attempt=attempt),
            sweep.read_decisions(bench.queue, run),
            sweep.Reservations([], [], []),
            results=bench.results,
            ledger=bench.checkout(),
            rules=lb.read_rules(bench.rules, SUITE),
            repository="owner/repo",
            now=NOW,
        )

    assert [outcome.kind for outcome in found(1)] == ["void", "void"]
    assert found(2) == []


def cached_only_open(spec, manifest, key=None, **options):
    if key is not None:
        raise RuntimeError(SECRET)
    return cached_truth_table(spec, manifest, **options)


def test_a_result_that_does_not_fit_its_reservation(bench):
    prepared(bench)
    bench.score()
    path = bench.results / "17.json"
    good = json.loads(path.read_bytes())
    run, ledger = Run.from_environment(), bench.checkout()

    def kinds():
        found = record.outcomes(
            run,
            sweep.read_decisions(bench.queue, run),
            sweep.read_reservations(bench.reserved, run),
            results=bench.results,
            ledger=ledger,
            rules=lb.read_rules(bench.rules, SUITE),
            repository="owner/repo",
            now=NOW,
        )
        return [outcome.kind for outcome in found]

    assert kinds() == ["scored", "scored"]
    for change in (
        {"suite": "suite-other", "submission": {"suite": "suite-other"}},
        {"kind": "reference"},
        {"source": {"files_sha256": "0" * 64}},
        {"source": {"head_sha": "0" * 40}},
        {"source": {"pull_request": 18}},
        {"submission": {"submission_id": "another-id"}},
        {"submitter": {"id": 1}},
        {"revision": 2, "supersedes": 1},
        {"scorer": {"run_id": 5}},
        {"scorer": {"run_attempt": 2}},
        {"mac": "0" * 63},
        {"extra": 1},
    ):
        path.write_bytes(lb.file_bytes(merged(good, change)))
        assert kinds() == ["void", "scored"], change
    path.write_bytes(lb.file_bytes(good)[:-1])
    assert kinds() == ["void", "scored"]
    # A result that the ledger holds already is never written over.
    path.write_bytes(lb.file_bytes(good))
    taken = lb.results_directory(ledger, SUITE) / "ridge-glm.json"
    taken.parent.mkdir(parents=True)
    taken.write_bytes(b"")
    assert kinds() == ["void", "scored"]
    path.unlink()
    assert bench.record().lines == ["17 void", "18 scored"]
    assert list(bench.results_of()) == ["other-id"]


def test_calls_that_fail_are_noted_and_not_repeated(bench, monkeypatch):
    bench.submit(17, paths=changed("a/b", "c/d"))
    bench.submit(18, checked=False, login="bob")
    wrap = failing(ForgeError(SECRET, 502), 17)
    with monkeypatch.context() as patch:
        patch.setattr(LocalForge, "comment", wrap(LocalForge.comment))
        done = bench.sweep()["record"]
    assert done.status == 0
    assert done.lines == [
        "17 rejected",
        "18 deferred",
        "17 the comment failed: ForgeError 502",
    ]
    assert "17 the comment failed: ForgeError 502" in bench.summary()
    assert SECRET not in bench.summary()
    assert len(bench.forge.comments(18)) == 1
    bench.sweep()
    assert bench.forge.comments(17) == []  # the ledger is authoritative


def test_recording_a_run_twice_changes_nothing(bench):
    prepared(bench)
    bench.score()
    (bench.results / "18.json").unlink()
    decisions = bench.queue / "decisions.json"
    document = json.loads(decisions.read_bytes())
    refused = {**document["decisions"][0], "pull_request": 19, "decision": "rejected"}
    bench.submit(19)
    document["decisions"].append({**refused, "problems": [["E302", "x"]]})
    decisions.write_bytes(lb.file_bytes(document))
    assert bench.record().lines == ["17 scored", "18 void", "19 rejected"]
    before = bench.outcomes()
    again = bench.record()
    assert (again.status, again.lines) == (0, [])
    assert bench.outcomes() == before
    assert [len(bench.forge.comments(number)) for number in (17, 18, 19)] == [1, 1, 1]
    assert [bench.state(number) for number in (17, 18)] == ["closed", "open"]


def test_what_the_run_closed_is_settled_first(bench, monkeypatch):
    """GitHub may refuse the calls half-way: 30 rejections must not come before a result."""
    kinds = ("rejected", "stale", "scored", "deferred", "void", "released", "unfinished")
    found = []
    for number, kind in enumerate(kinds, start=17):
        closed = kind in ("scored", "void", "released", "unfinished")
        pull = bench.submit(number, state="closed" if closed else "open")
        item = {"pull_request": number, "head_sha": pull.head_sha}
        text = None if kind in ("released", "unfinished") else kind
        found.append(record.Outcome(kind, item, {}, text))
    calls = []

    def noted(name, method):
        def call(self, number, *arguments):
            calls.append((name, number))
            return method(self, number, *arguments)

        return call

    for name in ("comment", "close", "reopen"):
        monkeypatch.setattr(LocalForge, name, noted(name, getattr(LocalForge, name)))
    assert record.publish(bench.forge, found) == []
    assert calls == [
        ("comment", 19),
        *[("reopen", 21), ("comment", 21), ("reopen", 22), ("reopen", 23)],
        *[("comment", 17), ("close", 18), ("comment", 18), ("comment", 20)],
    ]


def test_nothing_is_said_before_it_is_in_the_ledger(bench, monkeypatch):
    prepared(bench)
    bench.score()

    def refuse(*args, **options):
        raise LedgerError("the push failed 3 times")

    with monkeypatch.context() as patch:
        patch.setattr(record, "append", refuse)
        done = bench.record()
    assert (done.status, done.lines, done.errors) == (1, [], "the push failed 3 times\n")
    assert bench.forge.comments(17) == []
    assert bench.state(17) == "closed"
    assert [outcome for _, outcome, _ in bench.outcomes()] == ["reserved", "reserved"]

    # A maintainer completes the reservation with mode rescore; no further slot is used.
    steps = bench.sweep("rescore", "17")
    assert steps["plan"].lines == ["17 candidate"]
    assert steps["record"].lines == ["17 scored"]
    last = bench.events()[-1]
    assert (last.mode, last.outcome, last.result) == ("rescore", "scored", "ridge-glm")
    assert [e.pull_request for e in lb.pending_reservations(bench.events())] == [18]
    assert len(quotas.counted_reservations(bench.events(), SUITE)) == 2
    assert bench.results_of()["ridge-glm"]["revision"] == 1
    assert len(bench.forge.comments(17)) == 1


def lose_the_record(bench, monkeypatch, mode: str = "sweep") -> None:
    """Run a sweep whose job ``record`` cannot push: its reservations stay open."""

    def refuse(*args, **options):
        raise LedgerError("the push failed 3 times")

    with monkeypatch.context() as patch:
        patch.setattr(record, "append", refuse)
        assert bench.sweep(mode)["record"].status == 1


def test_an_open_reservation_is_not_decided_again(bench, monkeypatch):
    bench.submit(17)
    lose_the_record(bench, monkeypatch)
    said = (
        f"17 has an open reservation of run {bench.run_id}: a maintainer completes it with mode "
        "rescore and pr 17\n"
    )
    bench.forge.reopen(17)
    steps = bench.sweep()
    assert list(steps) == ["plan"]
    assert (steps["plan"].lines, steps["plan"].errors) == ([], said)
    # Nor is it told that its account has no slot left: its own slot is one of the three.
    bench.add(*map(lb.event_file, reservations(2, NOW - DAY)))
    assert bench.sweep()["plan"].lines == []
    assert bench.forge.comments(17) == []
    steps = bench.sweep("rescore", "17")
    assert steps["record"].lines == ["17 scored"]
    assert len(quotas.counted_reservations(bench.events(), SUITE)) == 3
    assert "17 has" not in bench.sweep()["plan"].errors


def test_an_open_reservation_can_be_left_out(bench, monkeypatch):
    """LB_SKIP names it by its submission id, although it has no result yet."""
    bench.submit(17)
    lose_the_record(bench, monkeypatch)
    bench.start("rescore", "17", "ridge-glm")
    done = bench.plan()
    nothing = "there is no result and no open reservation to score again"
    assert (done.status, done.errors.splitlines()[-1]) == (1, nothing)
    assert bench.sweep("rescore", "17")["record"].lines == ["17 scored"]


def test_an_entry_is_no_copy_of_one_that_was_reserved_later(bench, monkeypatch):
    """A lost reservation keeps its place in the order when a maintainer completes it."""
    bench.submit(16, submission("first-id", 0.1), directory="first-id", login="dave")
    bench.sweep()
    bench.now += DAY
    bench.submit(17, submission(value=0.10005))
    lose_the_record(bench, monkeypatch)
    bench.now += DAY
    bench.submit(18, submission("later-id", 0.10003), directory="later-id", login="bob")
    bench.sweep()
    assert bench.sweep("rescore", "17")["record"].lines == ["17 scored"]
    found = {stem: kept["derived_auto"] for stem, kept in bench.results_of().items()}
    copied = similar("first-id")
    assert found == {"first-id": [], "later-id": copied, "ridge-glm": copied}


def test_a_lost_reservation_of_mode_reference_stays_a_reference(bench, monkeypatch):
    bench.submit(
        17,
        submission(track="reference"),
        labels=frozenset({sweep.REFERENCE_LABEL}),
        author_association="OWNER",
    )
    lose_the_record(bench, monkeypatch, "reference")
    assert bench.sweep("rescore", "17")["record"].lines == ["17 scored"]
    assert bench.results_of()["ridge-glm"]["kind"] == "reference"


def test_an_open_reservation_of_an_id_with_a_result(bench):
    """The result gets its next revision; a second first revision could not be written."""
    bench.submit(17)
    bench.sweep()
    lost = event(pull_request=17, submission_id="ridge-glm", at=bench.now)
    bench.add(lb.event_file(lost))
    assert bench.sweep("rescore", "17")["record"].lines == ["17 scored"]
    assert sorted(bench.results_of()) == ["ridge-glm", "ridge-glm.r2"]


def test_texts_of_participants_stay_in_the_fence(bench):
    name = "::set-output name=x::y\n# title @alice `code` <b>"
    paths = [*GOOD, ChangedFile(name, "added")]
    bench.submit(17, paths=paths)
    steps = bench.sweep()
    for step in steps.values():
        assert "alice" not in "\n".join(step.lines) + step.errors
    for text in (bench.forge.comments(17)[0], bench.summary()):
        assert text.isascii()
        blocks = text.split("```")
        assert "@alice" not in "".join(blocks[::2])
        assert any("@alice 'code' <b>" in block for block in blocks[1::2])
        assert "\n::set-output" not in text


# --- the modes reference and rescore ---------------------------------------------------


def test_mode_reference(bench):
    label = frozenset({sweep.REFERENCE_LABEL})
    files = submission("reference-row", track="reference")
    for number, association in ((17, "OWNER"), (18, "CONTRIBUTOR"), (19, "MEMBER")):
        name = f"row-{number}"
        files = submission(name, number / 100, track="reference")
        bench.submit(
            number,
            files,
            directory=name,
            labels=label,
            author_association=association,
            checked=False,
        )
    bench.submit(20, submission("other-id", 0.3, track="reference"), directory="other-id")
    bench.add(*map(lb.event_file, reservations(3, NOW - DAY)))
    steps = bench.sweep("reference", "19")
    assert steps["plan"].lines == ["19 candidate"]
    steps = bench.sweep("reference")
    assert steps["plan"].lines == ["17 candidate"]  # 18 is not trusted, 19 is done
    kept = bench.results_of()
    assert {name: record["kind"] for name, record in kept.items()} == dict.fromkeys(
        ("row-17", "row-19"), "reference"
    )
    assert len(quotas.counted_reservations(bench.events(), SUITE)) == 3
    # In a sweep the track is refused.
    bench.now += 100 * DAY
    assert bench.sweep()["validate"].lines == ["20 rejected E205"]


def test_mode_reference_names_a_row_whose_head_was_decided_by_a_sweep(bench):
    """The label came after a sweep had rejected the head commit; a new commit is needed."""
    files = submission("late-label", track="reference")
    bench.submit(17, files, directory="late-label", author_association="OWNER")
    assert bench.sweep()["validate"].lines == ["17 rejected E205"]
    label = frozenset({sweep.REFERENCE_LABEL})
    labelled = dataclasses.replace(bench.forge.pull_request(17), labels=label)
    bench.forge.register(labelled, bench.forge.changed_files(17))
    left_out = "17 is left out: its head commit is decided already"
    assert bench.sweep("reference")["plan"].lines == [left_out]
    assert bench.sweep()["plan"].lines == []


def test_mode_rescore(bench):
    """Every result gets a second revision, with its files, its kind and its copies."""
    bench.submit(17)
    bench.submit(
        18,
        submission("row-id", 0.2, track="reference"),
        directory="row-id",
        labels=frozenset({sweep.REFERENCE_LABEL}),
        author_association="OWNER",
    )
    bench.sweep()
    bench.sweep("reference")
    bench.submit(19, submission("copy-id", 0.10005), directory="copy-id", login="bob")
    bench.sweep()
    before = bench.results_of()
    n_events = len(bench.events())
    bench.now += DAY
    steps = bench.sweep("rescore")
    assert steps["plan"].outputs == {"n_candidates": 3, "n_decided": 0}
    assert steps["score"].lines == ["19 scored", "17 scored", "18 scored"]
    assert steps["record"].status == 0
    after = bench.results_of()
    assert set(after) == {*before, "copy-id.r2", "ridge-glm.r2", "row-id.r2"}
    for name, old in before.items():
        new = after[f"{name}.r2"]
        assert (new["revision"], new["supersedes"]) == (2, 1)
        assert new["scorer"]["scored_at"] == lb.time_text(NOW + DAY)
        for key in ("submission", "submitter", "source", "scores", "sketch", "kind"):
            assert new[key] == old[key]
        assert new["derived_auto"] == old["derived_auto"]
    assert after["ridge-glm.r2"]["derived_auto"] == []  # the original does not name its copy
    assert after["copy-id.r2"]["derived_auto"] == similar("ridge-glm")
    new = bench.events()[n_events:]
    assert {(event.mode, event.outcome) for event in new} == {("rescore", "scored")}
    assert bench.state(17) == "closed"
    steps = bench.sweep("rescore", "17")
    assert steps["record"].lines == ["17 scored"]
    assert bench.results_of()["ridge-glm.r3"]["supersedes"] == 2


def test_rescore_is_all_or_nothing(bench, monkeypatch):
    bench.submit(17)
    bench.submit(18, submission("other-id", 0.2), directory="other-id", login="bob")
    bench.sweep()
    kept = bench.results_of()
    # One submission cannot be scored: no result of the run is recorded.
    bench.start("rescore")
    bench.plan()
    bench.validate()
    assert bench.reserve().outputs == {"n_reserved": 2}
    assert [bench.state(number) for number in (17, 18)] == ["closed", "closed"]
    bench.truth()
    bench.score()
    (bench.results / "17-ridge-glm.json").unlink()
    done = bench.record()
    assert (done.status, done.errors) == (
        1,
        "nothing is recorded: ridge-glm was not scored again\n",
    )
    # One head commit is gone: the run ends before the truth is built.
    head = bench.forge.pull_request(18).head_sha
    (bench.base / "objects" / head[:2] / head[2:]).unlink()
    git(bench.base, "update-ref", "-d", "refs/pull/18/head")
    bench.start("rescore")
    bench.plan()
    done = bench.validate()
    assert done.status == 1
    assert "the result other-id cannot be scored again" in done.errors
    assert bench.results_of() == kept
    # Nothing at all to score again.
    bench.start("rescore", "99")
    done = bench.plan()
    assert (done.status, done.errors) == (
        1,
        "there is no result and no open reservation to score again\n",
    )


def test_rescore_leaves_out_what_is_withdrawn_or_skipped(bench):
    for number, login, value in ((17, "alice", 0.1), (18, "bob", 0.10005), (19, "carol", 0.2)):
        name = f"entry-{number}"
        bench.submit(number, submission(name, value), directory=name, login=login)
        bench.sweep()
    bench.now += DAY
    withdraw(bench, "entry-17")
    # The head commit of 19 is gone: the run ends and says how to go on without it.
    pull = bench.forge.pull_request(19)
    (bench.base / "objects" / pull.head_sha[:2] / pull.head_sha[2:]).unlink()
    git(bench.base, "update-ref", "-d", "refs/pull/19/head")
    bench.start("rescore")
    plan = bench.plan()
    left_out = "17 is left out: its result is withdrawn"
    assert plan.lines == [left_out, "18 candidate", "19 candidate"]
    done = bench.validate()
    assert (done.status, done.outputs) == (1, {})
    assert "the result entry-19 cannot be scored again: its files cannot be read" in done.errors
    assert "start the run again with entry-19 in LB_SKIP" in done.errors
    steps = bench.sweep("rescore", skip="entry-19")
    named = "19 is left out: its result is named in LB_SKIP"
    assert steps["plan"].lines == [left_out, named, "18 candidate"]
    assert steps["record"].lines == ["18 scored"]
    kept = bench.results_of()
    assert sorted(kept) == ["entry-17", "entry-18", "entry-18.r2", "entry-19"]
    assert kept["entry-18"]["derived_auto"] == similar("entry-17")
    assert kept["entry-18.r2"]["derived_auto"] == []  # the entry that it named is withdrawn


def test_rescore_refuses_an_unknown_name(bench):
    bench.submit(17)
    bench.sweep()
    for skip, message in (
        ("ridge-glm-v2", "LB_SKIP names ridge-glm-v2, which has no result"),
        ("ridge-glm  other-id", "LB_SKIP names other-id, which has no result"),
        ("ridge-glm", "there is no result and no open reservation to score again"),
        ("ridge-glm,other", "the variable LB_SKIP holds something else than submission ids"),
        ("Ridge", "the variable LB_SKIP holds something else than submission ids"),
    ):
        bench.start("rescore", skip=skip)
        done = bench.plan()
        assert (done.status, done.errors.splitlines()) == (1, [message]), skip


def test_rescore_adds_no_entry_to_the_list_of_the_record(bench):
    """What a new record says about other entries must be in the record that was verified."""
    bench.submit(17)
    bench.sweep()
    bench.start("rescore")
    for command in (bench.plan, bench.validate, bench.reserve, bench.truth):
        assert command().status == 0
    decisions = bench.queue / "decisions.json"
    document = json.loads(decisions.read_bytes())
    document["decisions"][0]["derived_auto"] = similar("other-id")
    decisions.write_bytes(lb.file_bytes(document))
    assert bench.score().lines == ["17 E900"]


def signed(record_of: dict[str, Any], key: bytes, **changes: Any) -> tuple[str, bytes]:
    """Return the ledger file of a second revision with changes."""
    document = merged(record_of, {"revision": 2, "supersedes": 1, **changes})
    del document["mac"]
    return lb.result_file(lb.sign_result(document, key))


def test_rescore_needs_the_files_of_the_result(bench):
    bench.submit(17)
    bench.sweep()
    key = _keys.ledger_key(KEY, SUITE)
    other = {"source": {"files_sha256": "0" * 64}}
    bench.add(signed(bench.results_of()["ridge-glm"], key, **other))
    bench.start("rescore")
    bench.plan()
    done = bench.validate()
    assert (done.status, done.outputs) == (1, {})
    assert "the result ridge-glm cannot be scored again" in done.errors


def test_rescore_signs_nothing_that_was_not_verified(bench, monkeypatch):
    """A forged record must not get a MAC because the checkout of one job failed."""
    bench.submit(17)
    bench.sweep()
    forged = {"submitter": {"login": "bob", "id": IDS["bob"]}}
    bench.add(signed(bench.results_of()["ridge-glm"], KEY, **forged))  # not the ledger key
    bench.start("rescore")
    for command in (bench.plan, bench.validate, bench.reserve, bench.truth):
        assert command().status == 0
    done = bench.score()
    assert (done.status, done.lines) == (1, ["ledger verification failed"])
    done = bench.score(bench.empty)
    assert (done.status, done.lines) == (1, ["17 E900"])
    assert list(bench.results.iterdir()) == []
    done = bench.record()
    assert done.errors == "nothing is recorded: ridge-glm was not scored again\n"


@pytest.mark.parametrize("lost", [False, True])
def test_rescore_needs_the_checkout_of_the_ledger(bench, monkeypatch, lost):
    bench.submit(17)
    if lost:
        lose_the_record(bench, monkeypatch)
    else:
        bench.sweep()
    bench.start("rescore", "17")
    for command in (bench.plan, bench.validate, bench.reserve, bench.truth):
        assert command().status == 0
    assert bench.score(bench.empty).lines == ["17 E900"]
    assert bench.score().lines == ["17 scored"]


# --- the run and its variables ---------------------------------------------------------


@pytest.mark.parametrize(
    ("suite", "environment", "ok"),
    [
        ("suite-practice", "suite-practice", True),
        ("suite-2027.1", "suite-2027-1", True),
        ("suite-practice", "suite-2027-1", False),
        ("suite-2027.1", "suite-practice", False),
        ("suite-2027.1", "suite-2027.1", False),
        ("suite-tiny", "suite-tiny", False),
        ("suite-practice", "", False),
        ("suite-practice", "pages", False),
    ],
)
def test_the_pair_of_variables(bench, monkeypatch, suite, environment, ok):
    monkeypatch.setenv("LB_SUITE", suite)
    monkeypatch.setenv("LB_ENV", environment)
    monkeypatch.setenv("GITHUB_REPOSITORY", "not a repository")  # ends before any request
    command = ("plan", "--ledger", bench.checkout(), "--out", bench.queue, "--suite-data", DATA)
    if ok and json.loads((DATA / suite / "manifest.json").read_bytes())["status"] == "complete":
        with pytest.raises(ValueError, match="owner/name"):
            sweep.main([str(part) for part in command])
        return
    done = bench.step(sweep.main, *command)
    assert done.status == 1
    message = "LEADERBOARD_SUITE and LEADERBOARD_ENV do not match\n"
    assert (done.errors == message) is not ok
    if ok:  # suite-2027.1 before the commit "suite-2027.1 manifest"
        assert done.errors == f"the manifest of {suite} is not complete: nothing can be scored\n"
    assert not bench.queue.exists()


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("LB_SUITE", "", "the variable LB_SUITE is not set"),
        ("LB_SUITE", "../x", "the variable LB_SUITE is not a suite name"),
        ("LB_MODE", "all", "the variable LB_MODE must be one of sweep, reference, rescore"),
        ("LB_PR", "17", "LB_PR is for the modes reference and rescore"),
        ("LB_SKIP", "ridge-glm", "LB_SKIP is for the mode rescore"),
        ("GITHUB_RUN_ID", "", "the variable GITHUB_RUN_ID is not set"),
        ("GITHUB_RUN_ID", "1\n2", "the variable GITHUB_RUN_ID is not a positive integer"),
        ("GITHUB_RUN_ATTEMPT", "0", "the variable GITHUB_RUN_ATTEMPT is not a positive integer"),
    ],
)
def test_bad_variables(bench, monkeypatch, name, value, message):
    monkeypatch.setenv(name, value)
    for command in (bench.plan, bench.record):
        done = command()
        assert (done.status, done.errors) == (1, f"{message}\n")


def test_a_bad_pull_request_number(bench):
    bench.start("rescore", "17; rm")
    assert bench.plan().errors == "the variable LB_PR is not a positive integer\n"


def test_rules_and_manifest_are_required(bench, tmp_path):
    (bench.rules / f"{SUITE}.json").write_bytes(
        lb.file_bytes({**bench.rules_document, "rules": "2099.1-r1"})
    )
    assert bench.plan().status == 1
    bench.write_rules(bench.rules_document)
    document = json.loads((DATA / SUITE / "manifest.json").read_bytes())
    assert sweep._max_files(DATA, SUITE) == MAX_FILES
    folder = tmp_path / "data" / SUITE
    folder.mkdir(parents=True)
    with pytest.raises(SweepError, match="cannot be read"):
        sweep._max_files(tmp_path / "data", SUITE)
    (folder / "manifest.json").write_text(json.dumps({**document, "status": "open"}))
    with pytest.raises(SweepError, match="not complete"):
        sweep._max_files(tmp_path / "data", SUITE)
    (folder / "manifest.json").write_text(json.dumps({**document, "suite": "suite-other"}))
    with pytest.raises(SweepError, match="cannot be read"):
        sweep._max_files(tmp_path / "data", SUITE)


def test_an_empty_checkout_is_no_empty_ledger(bench):
    """A checkout that failed must not open every quota."""
    empty = bench.root / "empty"
    sweep.check_checkout(bench.forge, empty)  # no branch and no checkout
    bench.add(lb.event_file(event()))
    good = bench.checkout()
    sweep.check_checkout(bench.forge, good)
    message = "not the head of the branch leaderboard-data"
    for path in (empty, bench.root):
        with pytest.raises(SweepError, match=message):
            sweep.check_checkout(bench.forge, path)
    inside = good / "ledger"  # a directory in a checkout, not a checkout of its own
    inside.mkdir()
    with pytest.raises(SweepError, match=message):
        sweep.check_checkout(bench.forge, inside)
    bench.add(lb.event_file(event(pull_request=901, submission_id="new-id")))
    with pytest.raises(SweepError, match=message):  # an older commit
        sweep.check_checkout(bench.forge, good)


def test_every_job_that_decides_needs_the_head_of_the_ledger(bench, monkeypatch):
    bench.submit(17)
    bench.add(lb.event_file(event()))
    old = bench.checkout()
    bench.add(lb.event_file(event(pull_request=901, submission_id="new-id")))
    bench.start()
    bench.plan()
    bench.validate()
    for ledger in (old, bench.empty):
        monkeypatch.setattr(bench, "checkout", lambda ledger=ledger: ledger)
        for command in (bench.plan, bench.reserve, bench.record):
            done = command()
            assert (done.status, done.lines, done.outputs) == (1, [], {})
            assert "not the head of the branch leaderboard-data" in done.errors
    assert bench.state(17) == "open"
    assert git(bench.base, "rev-list", "--count", lb.BRANCH) == "2"


def test_an_empty_queue(bench):
    steps = bench.sweep()
    assert steps["plan"].outputs == {"n_candidates": 0, "n_decided": 0}
    assert git(bench.base, "branch", "--list", lb.BRANCH) == ""


# --- check-pr --------------------------------------------------------------------------


@pytest.fixture
def merge(tmp_path):
    """Return a maker of a checkout of the merge commit of a pull request."""

    def make(files: dict[str, bytes]) -> Path:
        path = tmp_path / "merge"
        subprocess.run(["git", "init", "--quiet", str(path)], check=True)
        (path / "README.md").write_bytes(b"main\n")
        git(path, "add", "-A")
        git(path, "commit", "--quiet", "-m", "main")
        base = git(path, "rev-parse", "HEAD")
        for name, data in files.items():
            target = path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        git(path, "add", "-A")
        tree = git(path, "write-tree")
        head = git(path, "commit-tree", tree, "-p", base, data=b"head")
        merged_commit = git(path, "commit-tree", tree, "-p", base, "-p", head, data=b"merge")
        git(path, "checkout", "--quiet", "--detach", merged_commit)
        return path

    return make


def test_check_pr(bench, merge):
    def placed(files):
        return {f"{SUBMISSIONS}/ridge-glm/{name}": data for name, data in files.items()}

    def check(files):
        root = merge(files)
        summary = bench.root / "check.md"
        summary.unlink(missing_ok=True)
        done = bench.step(
            sweep.main,
            *("check-pr", "--root", root, "--summary", summary, "--rules", bench.rules),
        )
        text = summary.read_text(encoding="ascii")
        shutil.rmtree(root)
        return done, text

    done, text = check(placed(submission()))
    assert done.status == 0
    assert text.startswith("The submission is valid (2 prediction files). Scores of its open")
    assert "frequency     L0 " in text
    done, text = check(placed(submission(labels=("L0-H01",))))
    assert (done.status, text) == (
        0,
        "The submission is valid (1 prediction files). It has no open-task files.\n",
    )
    done, text = check({**placed(submission()), "README.md": b"changed\n"})
    assert done.status == 1
    assert "E401" in text
    broken = {**submission(), "x`\n::error::y": b"x", "L0-O01.frequency.npy": b"short"}
    done, text = check(placed(broken))
    assert done.status == 1
    assert ("E102" in text, "E302" in text) == (True, True)
    assert not any(line.startswith("::") for line in done.lines)
    assert text.count("`") == 6
    done, text = check({"README.md": b"changed\n"})
    assert (done.status, text) == (0, "The pull request holds no submission.\n")


def test_check_pr_uses_the_rules_in_force(bench, merge, later):
    files = {f"{SUBMISSIONS}/ridge-glm/{name}": data for name, data in submission().items()}
    root = merge(files)
    command = ("check-pr", "--root", root, "--rules", bench.rules)
    assert "frequency     L0       0.0000" in bench.step(sweep.main, *command).lines
    later(floor=-1.0, open_decimals=3)
    assert "frequency     L0       -0.160" in bench.step(sweep.main, *command).lines


def test_check_pr_before_the_hidden_build(bench, merge, monkeypatch):
    from insbench.suite import _manifest

    read = _manifest.read_manifest

    def early(*arguments, **options):
        return dataclasses.replace(read(*arguments, **options), status="open-only")

    monkeypatch.setattr(_manifest, "read_manifest", early)
    files = {f"{SUBMISSIONS}/ridge-glm/{name}": data for name, data in submission().items()}
    done = bench.step(sweep.main, "check-pr", "--root", merge(files))
    assert (done.status, done.errors) == (1, "")
    assert done.lines == [
        f"Nothing can be submitted to {SUITE} yet: its hidden tasks do not exist. "
        'The page "How to submit" names the suite that is scored now.'
    ]


def test_check_pr_without_a_merge_commit(bench, tmp_path, monkeypatch):
    done = bench.step(sweep.main, "check-pr", "--root", bench.checkout())
    assert (done.status, done.errors) == (1, "HEAD is not the merge commit of a pull request\n")
    monkeypatch.setenv("LB_SUITE", "suite-none")
    done = bench.step(sweep.main, "check-pr", "--root", tmp_path)
    assert (done.status, done.errors) == (
        1,
        "the variable LB_SUITE names no suite of this insbench\n",
    )
