"""The rehearsal: participant, bot and site on one machine (spec §14.9.12, D-168).

``python -m leaderboard.rehearsal --workdir DIR [--suite NAME] [--keep]`` builds a
practice suite, lets invented accounts open pull requests in a `LocalForge`, runs
the scoring workflow on them and builds the site, and then checks what is left
behind (`CHECKS`). A run that passes is *rehearsed*, never *accepted*: it shows
nothing of GitHub itself.

Each step is a process of its own with its own environment, and the commands of
the workflow are run as the workflow writes them (`COMMANDS`): every job on a new
sparse checkout, the steps before any install without site-packages, the artifacts
copied from job to job. The key is in the environment of the step ``truth`` alone.

Order of the runs::

    1  mode reference   the maintainers score a row, as they do before the opening
       (a month passes: 25 rejected pull requests of the past enter the ledger)
    2  mode sweep       every case of `CASES`
    3  mode sweep       must write nothing

The near-copy has the files of the row of run 1 with one prediction in ten halved; it
copies that row, because a copy of an entry of the same run waits for the next one. The
``main`` of the rehearsal differs from the working tree in the daily limit of the rules
file, which is raised to `DAILY_LIMIT` (``suite-tiny`` has no rules file: it gets that of
``suite-practice``); it has no amendments, and a stand-in for the lock file of the scoring
environment if there is none.

The rehearsal needs git and a POSIX system, uses no network, and refuses every suite
but the practice suites, whose key is public.
"""

import argparse
import base64
import csv
import functools
import gzip
import hashlib
import html.parser
import importlib.metadata
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import statistics
import string
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

from leaderboard.build_site import FILES, csv_text, escape
from leaderboard.comments import record_url, show, site_url
from leaderboard.forge import ChangedFile, CheckRun, LocalForge, PullRequest
from leaderboard.ledger import (
    BRANCH,
    TARGETS,
    VERIFICATION_FAILED,
    Event,
    LedgerError,
    RulesFile,
    Scoring,
    append,
    event_file,
    file_bytes,
    iter_results,
    read_events,
    read_rules,
    results_directory,
    scoring_of,
    verify_ledger,
)
from leaderboard.quotas import NEW_ACCOUNT_LABEL
from leaderboard.sweep import REFERENCE_LABEL, current_time

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from insbench.suite import TaskSpec
    from insbench.suite._truth import TruthTable

__all__ = [
    "CASES",
    "CHECKS",
    "COMMANDS",
    "Case",
    "RehearsalError",
    "Stage",
    "Step",
    "main",
    "rehearse",
]

SUITES: Final = ("suite-tiny", "suite-practice")
"""The suites whose key is public."""

ROOT: Final = Path(__file__).resolve().parents[1]
"""The working tree whose ``leaderboard/`` and ``.github/`` are rehearsed."""

KEY_FILE: Final = ROOT / "leaderboard" / "practice.key"
KEY_VARIABLE: Final = "INSBENCH_SUITE_KEY"
REPOSITORY: Final = "example/insbench"
"""The invented repository of the links."""

DAILY_LIMIT: Final = 20
"""E502 in the rehearsal: it scores more entries in a day than the rules allow."""

N_STALE: Final = 25
"""Stale pull requests ahead of the first valid one: more than a sweep takes candidates."""

COMMANDS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "plan": 'python3 -m leaderboard.sweep plan --ledger ledger --out "$RUNNER_TEMP/queue"',
        "validate": 'python -m leaderboard.sweep validate --queue "$RUNNER_TEMP/queue" '
        "--ledger ledger --suite-data suite-data/insbench/suite/data",
        "reserve": 'python3 -m leaderboard.sweep reserve --queue "$RUNNER_TEMP/queue" '
        '--ledger ledger --out "$RUNNER_TEMP/reserved"',
        "truth": "python -W error -m leaderboard.sweep truth "
        '--reserved "$RUNNER_TEMP/reserved" --suite-data suite-data/insbench/suite/data '
        '--out "$RUNNER_TEMP/truth" --key-env INSBENCH_SUITE_KEY',
        "score": 'python -W error -m leaderboard.sweep score --queue "$RUNNER_TEMP/queue" '
        '--reserved "$RUNNER_TEMP/reserved" --truth "$RUNNER_TEMP/truth" --ledger ledger '
        '--suite-data suite-data/insbench/suite/data --out "$RUNNER_TEMP/results"',
        "record": 'python3 -m leaderboard.record --queue "$RUNNER_TEMP/queue" '
        '--reserved "$RUNNER_TEMP/reserved" --results "$RUNNER_TEMP/results" --ledger ledger',
        "check-pr": 'python -m leaderboard.sweep check-pr --summary "$GITHUB_STEP_SUMMARY"',
        "site": 'python -m leaderboard.build_site --results "ledger/leaderboard/results/$LB_SUITE" '
        "--amendments leaderboard/amendments --rules leaderboard/rules "
        '--suite "$LB_SUITE" --out docs/leaderboard --ledger-commit "$LEDGER_COMMIT"',
    }
)
"""The commands of ``leaderboard-score.yml``, ``submission-check.yml`` and ``pages.yml``.

The rehearsal adds ``--forge`` to those that talk to GitHub (`_FORGED`)."""

_FORGED: Final = ("plan", "validate", "reserve", "record")
_MAIN: Final = "refs/heads/main"
_LEDGER: Final = f"refs/heads/{BRANCH}"
_SUBMISSIONS: Final = "leaderboard/submissions"
_DAY: Final = timedelta(days=1)


class RehearsalError(Exception):
    """A step or a check failed; the text says which and how."""


def _require(condition: object, text: str) -> None:
    if not condition:
        raise RehearsalError(text)


# --- the cases -------------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    """A pull request of the rehearsal and what has to become of it.

    Attributes
    ----------
    number : int
        The pull request; they are opened, and checked, in this order.
    login : str
        Its invented author.
    submission_id : str
        The directory that it adds.
    outcome : str
        ``scored``, ``rejected``, ``deferred`` or ``stale``.
    codes : tuple of str
        The codes of the event.
    """

    number: int
    login: str
    submission_id: str
    outcome: str
    codes: tuple[str, ...] = ()


REFERENCE: Final = Case(1, "maintainer", "reference-row", "scored")
_FIRST: Final = REFERENCE.number + N_STALE + 1
CASES: Final = (
    REFERENCE,
    *(
        Case(number, f"past-{number:02d}", "old-entry", "stale")
        for number in range(REFERENCE.number + 1, _FIRST)
    ),
    Case(_FIRST, "alice", "intercept-only", "scored"),
    Case(_FIRST + 1, "alice", "poisson-glm", "scored"),
    Case(_FIRST + 2, "alice", "true-values", "scored"),
    Case(_FIRST + 3, "alice", "fourth-entry", "deferred", ("E501",)),
    Case(_FIRST + 4, "bob", "broken-files", "rejected", ("E102", "E302")),
    Case(_FIRST + 5, "carol", "broken-commit", "rejected", ("E499",)),
    Case(_FIRST + 6, "dave", "deleted-fork", "rejected", ("E499",)),
    Case(_FIRST + 7, "erin", "check-of-another", "deferred", ("E504",)),
    Case(_FIRST + 8, "frank", "new-account", "deferred", ("E504",)),
    Case(_FIRST + 9, "grace", "allowed-account", "scored"),
    Case(_FIRST + 10, "heidi", "hostile-texts", "scored"),
    Case(_FIRST + 11, "ivan", "near-copy", "scored"),
)
"""Every pull request, in the order of their places; `_past` dates the rejections of the past."""

_BY_ID: Final = {case.submission_id: case for case in CASES if case.outcome != "stale"}
_SCORED: Final = tuple(case for case in CASES if case.outcome == "scored")
_YOUNG: Final = ("frank", "grace")
_PAST_RUN: Final = 1
_REFERENCE_RUN: Final = 101
_SWEEPS: Final = (102, 103)

HOSTILE_FILE: Final = "``` @alice <b>![x](y) $x$.txt"
"""The name of the extra file of ``broken-files``: it reaches a comment through E102."""

HOSTILE: Final[Mapping[str, Any]] = MappingProxyType(
    {
        "method": "=1+1 <script>alert(1)</script> @alice [x](javascript:x) ``` $x$ {{x}}",
        "authors": ["-2+3", "<b>Eve</b> </td></table>"],
        "team": "@example/team",
        "description": "+1 ``` </td></table><img src=x onerror=alert(1)> @bob # x **x** \\(x\\)",
        "code_url": "https://unlisted.example/`x`[y](z)$w$",
        "paper_url": "https://arxiv.org/abs/2027.00001",
    }
)
"""The texts of ``hostile-texts``: markup, mentions, a fence, formulas, an unlisted host."""


def _user_id(login: str) -> int:
    """Return the invented numeric id of an account."""
    return 1000 + list(dict.fromkeys(case.login for case in CASES)).index(login)


# --- the stage -------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    """A process that ran, and everything that it said."""

    name: str
    arguments: tuple[str, ...]
    environment: Mapping[str, str]
    status: int
    out: str
    err: str
    seconds: float


class Stage:
    """The directory of a rehearsal and the processes that ran in it.

    ``base.git``, ``pulls/``, ``runs/``, ``accounts.json`` and ``comments/`` are the
    `LocalForge`; ``release/`` the published suite, ``entries/`` the submissions,
    ``jobs/<run>/<job>/`` the runners with their workspace ``work`` and their
    ``RUNNER_TEMP`` ``temp``, ``logs/`` the output of every step. Secrets are allowed
    below ``truth/`` only: the truth tables of the runs, the answers of the referee and
    the environments of the steps.

    Parameters
    ----------
    root : Path
        The directory.
    suite : str
        The practice suite.
    say : callable, optional
        Receives a line for every step; by default nothing is said.
    """

    def __init__(self, root: Path, suite: str, say: Callable[[str], None] | None = None) -> None:
        self.root = Path(root).resolve()
        self.suite = suite
        self.say = say or (lambda line: None)
        self.release = self.root / "release"
        self.entries = self.root / "entries"
        self.jobs = self.root / "jobs"
        self.truth = self.root / "truth"
        self.answers = self.truth / "referee"
        self.base = self.root / "base.git"
        self.site = self.jobs / "site" / "work" / "docs" / "leaderboard"
        self.forge = LocalForge(self.root)
        self.steps: list[Step] = []
        self.states: list[dict[str, str]] = []
        """What the bot can write, before and after the last sweep (`state`)."""

    # what survives the process

    def save(self) -> None:
        """Write the steps and the states below ``truth/``, for `load`."""
        document = {
            "suite": self.suite,
            "steps": [asdict(step) for step in self.steps],
            "states": self.states,
        }
        (self.truth / "steps.json").write_text(json.dumps(document), encoding="utf-8")

    @classmethod
    def load(cls, root: Path) -> "Stage":
        """Return the stage of a rehearsal that was kept (``--keep``), to check it again.

        Parameters
        ----------
        root : Path
            The directory.

        Returns
        -------
        Stage
            The stage with its steps.
        """
        document = json.loads((Path(root) / "truth" / "steps.json").read_text(encoding="utf-8"))
        stage = cls(root, document["suite"])
        stage.steps = [
            Step(**{**step, "arguments": tuple(step["arguments"])}) for step in document["steps"]
        ]
        stage.states = document["states"]
        return stage

    # processes

    @functools.cached_property
    def _surroundings(self) -> dict[str, str]:
        """The variables that every process gets: nothing of the caller but the search path."""
        places = {name: self.root / name.lower() for name in ("HOME", "TMPDIR")}
        for place in places.values():
            place.mkdir(exist_ok=True)
        return {
            "PATH": os.environ.get("PATH", os.defpath),
            "LANG": "C.UTF-8",
            **{name: os.fspath(place) for name, place in places.items()},
        }

    def run(
        self,
        name: str,
        arguments: Sequence[str],
        *,
        directory: Path | None = None,
        environment: Mapping[str, str] | None = None,
        expected: int = 0,
    ) -> Step:
        """Run a step in a process of its own and keep what it said.

        Parameters
        ----------
        name : str
            The name of the step, for the log.
        arguments : sequence of str
            The program and its arguments.
        directory : Path, optional
            Where it runs; by default the directory of the rehearsal.
        environment : Mapping[str, str], optional
            Its variables, besides ``PATH``, ``LANG``, ``HOME`` and ``TMPDIR``.
        expected : int, default 0
            Its exit status.

        Returns
        -------
        Step
            The step.

        Raises
        ------
        RehearsalError
            If it ends with another status.
        """
        variables = {**self._surroundings, **(environment or {})}
        start = time.perf_counter()
        done = subprocess.run(
            list(arguments),
            cwd=directory or self.root,
            env=variables,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
        )
        out, err = (data.decode("utf-8", "backslashreplace") for data in (done.stdout, done.stderr))
        seconds = time.perf_counter() - start
        step = Step(name, tuple(arguments), variables, done.returncode, out, err, seconds)
        self.steps.append(step)
        log = self.root / "logs" / f"{len(self.steps):02d}-{name.replace(' ', '-')}"
        log.parent.mkdir(exist_ok=True)
        for suffix, text in ((".out", out), (".err", err)):
            log.with_suffix(suffix).write_text(text, encoding="utf-8")
        last = out.splitlines()[-1] if out else ""
        self.say(f"{seconds:6.1f} s  {name}  {last}".rstrip())
        if done.returncode != expected:
            said = "\n".join((out + err).splitlines()[-20:])
            raise RehearsalError(
                f"the step {name} ended with status {done.returncode}, not {expected}:\n{said}"
            )
        return step

    def suite_command(self, *arguments: str | Path) -> Step:
        """Run ``insbench suite <command>`` as a person does, without any other variable."""
        words = [os.fspath(argument) for argument in arguments]
        command = [sys.executable, "-m", "insbench", "suite", *words, "--suite", self.suite]
        return self.run(f"suite {words[0]}", command, environment=_with_insbench())

    def role(self, name: str) -> Step:
        """Run a function of `_ROLES` in a process of its own."""
        command = [sys.executable, "-m", "leaderboard.rehearsal", "--role", name]
        command += ["--workdir", os.fspath(self.root), "--suite", self.suite]
        return self.run(name, command, directory=ROOT, environment=_with_insbench())

    def git(self, directory: Path, *arguments: str, data: bytes = b"", login: str = "git") -> str:
        """Run git as an invented person and return what it prints.

        Parameters
        ----------
        directory : Path
            Where git runs.
        *arguments : str
            The command and its arguments.
        data : bytes, default b""
            Its standard input.
        login : str, default "git"
            The author of a commit.

        Returns
        -------
        str
            The output without the last newline.

        Raises
        ------
        RehearsalError
            If git fails.
        """
        return self._git(directory, arguments, data, login).decode("utf-8").rstrip("\n")

    def _git(
        self, directory: Path, arguments: Sequence[str], data: bytes = b"", login: str = "git"
    ) -> bytes:
        person = {"NAME": login, "EMAIL": f"{login}@example.invalid"}
        done = subprocess.run(
            ["git", "-C", os.fspath(directory), "-c", "core.autocrlf=false", *arguments],
            input=data,
            env={
                **self._surroundings,
                "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_TERMINAL_PROMPT": "0",
                **{
                    f"GIT_{who}_{k}": v
                    for who in ("AUTHOR", "COMMITTER")
                    for k, v in person.items()
                },
            },
            capture_output=True,
            check=False,
        )
        if done.returncode != 0:
            said = done.stderr.decode("utf-8", "replace").strip()
            raise RehearsalError(f"git {arguments[0]} failed: {said}")
        return done.stdout

    # repositories

    def checkout(
        self, path: Path, reference: str, *, depth: int = 1, sparse: Sequence[str] = ()
    ) -> None:
        """Check out a reference of ``base.git`` as ``actions/checkout`` does.

        A reference that does not exist leaves a repository without a commit: the
        workflow lets the checkout of the ledger fail before its first push.

        Parameters
        ----------
        path : Path
            The new directory.
        reference : str
            The full name of the reference.
        depth : int, default 1
            How many commits are fetched; 0 for all.
        sparse : sequence of str
            The directories of a sparse checkout; empty for everything.
        """
        path.mkdir(parents=True)
        self.git(path, "init", "--quiet", "--template=")
        self.git(path, "remote", "add", "origin", self.base.as_uri())
        if not self.git(self.base, "for-each-ref", reference):
            return
        limit = [f"--depth={depth}"] if depth else []
        name = reference.removeprefix("refs/")
        self.git(
            path, "fetch", "--quiet", "--no-tags", *limit, "origin", f"+{reference}:refs/got/{name}"
        )
        if sparse:
            self.git(path, "sparse-checkout", "set", "--cone", *sparse)
        self.git(path, "checkout", "--quiet", "--force", "-B", "checked-out", f"refs/got/{name}")

    @functools.cached_property
    def ledger(self) -> Path:
        """A full checkout of the ledger as it is when it is first asked for."""
        path = self.root / "ledger"
        if path.exists():
            shutil.rmtree(path)
        self.checkout(path, _LEDGER, depth=0)
        return path

    def state(self) -> dict[str, str]:
        """Return what the bot can write: references, pull requests and comments."""
        found = dict(
            line.split(" ", 1)[::-1]
            for line in self.git(
                self.base, "for-each-ref", "--format=%(objectname) %(refname)"
            ).splitlines()
        )
        for folder in ("pulls", "comments"):
            for path in sorted((self.root / folder).glob("*")):
                found[f"{folder}/{path.name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
        return found


def _with_insbench() -> dict[str, str]:
    """Return the variable that offers the insbench under test, as an install would.

    The workspace of a job comes first on the search path, so its ``leaderboard/`` runs.
    """
    found = importlib.util.find_spec("insbench")
    if found is None or found.origin is None:
        raise RehearsalError("insbench cannot be imported")
    return {"PYTHONPATH": os.fspath(Path(found.origin).resolve().parents[1])}


# --- main, the pull requests and the workflow ------------------------------------------


def _found_main(stage: Stage) -> None:
    """Make ``base.git``, whose ``main`` is the working tree as far as the workflow needs it."""
    tree = stage.root / "main"
    ignored = shutil.ignore_patterns("__pycache__", ".DS_Store")
    data = Path("insbench/suite/data") / stage.suite
    for name in (Path("leaderboard"), Path(".github"), data):
        shutil.copytree(ROOT / name, tree / name, ignore=ignored)
    for amendment in (tree / "leaderboard" / "amendments").glob("*.json"):
        amendment.unlink()  # they name results that this ledger does not have
    rules = tree / "leaderboard" / "rules"
    source = rules / f"{stage.suite}.json"
    if not source.exists():
        source = rules / "suite-practice.json"
    document = json.loads(source.read_bytes())
    document["suite"] = stage.suite
    document["quotas"]["scored_per_utc_day"] = DAILY_LIMIT
    (rules / f"{stage.suite}.json").write_bytes(file_bytes(document))
    lock = tree / "leaderboard" / "env" / f"{stage.suite}.txt"
    if not lock.exists():
        lock.parent.mkdir(exist_ok=True)
        lines = ["# a stand-in of the rehearsal, not a lock file"]
        lines += [f"{name}=={importlib.metadata.version(name)}" for name in ("numpy", "pandas")]
        lock.write_text("\n".join(lines) + "\n", encoding="ascii")
    stage.base.mkdir()
    stage.git(stage.base, "init", "--quiet", "--bare", "--template=")
    stage.git(tree, "init", "--quiet", "--template=")
    stage.git(tree, "add", "--all", "--force")
    stage.git(tree, "commit", "--quiet", "--message", "main", login="maintainer")
    stage.git(tree, "push", "--quiet", stage.base.as_uri(), f"HEAD:{_MAIN}")
    stage.checkout(stage.root / "fork", _MAIN)


def _rules(stage: Stage) -> RulesFile:
    """Return the rules of the rehearsal, those of its ``main``."""
    return read_rules(stage.root / "main" / "leaderboard" / "rules", stage.suite)


def _push_entry(stage: Stage, case: Case) -> tuple[str, list[ChangedFile]]:
    """Commit ``entries/<id>`` on a branch of the fork and push it as the head of a pull request."""
    fork = stage.root / "fork"
    place = f"{_SUBMISSIONS}/{case.submission_id}"
    branch = f"submit-{case.number}"
    stage.git(fork, "checkout", "--quiet", "-B", branch, f"refs/got/{_MAIN.removeprefix('refs/')}")
    shutil.copytree(stage.entries / case.submission_id, fork / place)
    stage.git(fork, "add", "--force", "--", place)
    message = f"Submission {case.submission_id}"
    stage.git(fork, "commit", "--quiet", "--message", message, login=case.login)
    stage.git(fork, "push", "--quiet", "origin", f"HEAD:refs/pull/{case.number}/head")
    listed = stage.git(fork, "diff", "--name-only", "-z", "--diff-filter=A", "HEAD^", "HEAD")
    files = [ChangedFile(path, "added") for path in listed.split("\0") if path]
    return stage.git(fork, "rev-parse", "HEAD"), files


def _broken_commit(stage: Stage, case: Case) -> str:
    """Push a commit that fails ``git fsck``: its tree has an entry named ``.git``."""
    blob = stage.git(stage.base, "hash-object", "-w", "--stdin", data=b"x")
    tree = stage.git(stage.base, "mktree", data=f"100644 blob {blob}\t.git\n".encode("ascii"))
    head = stage.git(stage.base, "commit-tree", tree, "-m", "a broken tree", login=case.login)
    stage.git(stage.base, "update-ref", f"refs/pull/{case.number}/head", head)
    return head


def _check_pull_request(stage: Stage, case: Case, head: str, *, valid: bool) -> None:
    """Run the workflow ``Submission check`` on the merge commit of a pull request."""
    tree = stage.git(stage.base, "rev-parse", f"{head}^{{tree}}")
    parents = ("-p", _MAIN, "-p", head)
    merge = stage.git(stage.base, "commit-tree", tree, *parents, "-m", "merge", login=case.login)
    reference = f"refs/pull/{case.number}/merge"
    stage.git(stage.base, "update-ref", reference, merge)
    work = stage.jobs / f"check-{case.number}" / "work"
    stage.checkout(work, reference, depth=2)
    variables = {
        "LB_SUITE": stage.suite,
        "GITHUB_STEP_SUMMARY": os.fspath(work.parent / "summary.md"),
    }
    _command(stage, "check-pr", work, variables, expected=0 if valid else 1)


def _open_pull_request(stage: Stage, case: Case, now: datetime, *, checked: bool = False) -> None:
    """Register a pull request with its account and, but for the odd cases, its check run."""
    if case.outcome == "stale":  # decided from the ledger: nobody may read its commit
        head = stage.git(stage.base, "rev-parse", _MAIN)
        files = [ChangedFile(f"{_SUBMISSIONS}/{case.submission_id}/submission.json", "added")]
    elif case.submission_id == "broken-commit":
        head = _broken_commit(stage, case)
        files = [ChangedFile(f"{_SUBMISSIONS}/{case.submission_id}/submission.json", "added")]
    else:
        head, files = _push_entry(stage, case)
    valid = case.outcome != "rejected"
    if checked:
        _check_pull_request(stage, case, head, valid=valid)
    created = now - _DAY if case.outcome != "stale" else _past(stage, now) - 20 * _DAY
    created += timedelta(minutes=case.number)
    age = 10 * _DAY if case.login in _YOUNG else 3000 * _DAY
    stage.forge.register_account(case.login, created - age)
    labels = {"grace": NEW_ACCOUNT_LABEL, "maintainer": REFERENCE_LABEL}
    repository = None if case.submission_id == "deleted-fork" else f"{case.login}/insbench"
    pull = PullRequest(
        number=case.number,
        state="open",
        draft=False,
        head_sha=head,
        head_repo=repository,
        user_login=case.login,
        user_id=_user_id(case.login),
        author_association="OWNER" if case.login == "maintainer" else "NONE",
        labels=frozenset({labels[case.login]} if case.login in labels else ()),
        created_at=created,
    )
    stage.forge.register(pull, files)
    actor = "mallory" if case.submission_id == "check-of-another" else case.login
    conclusion = "success" if valid else "failure"
    number = 1000 + case.number
    repository, at = f"{actor}/insbench", created + timedelta(seconds=20)
    stage.forge.register_run(
        CheckRun(number, head, repository, actor, "completed", conclusion, created_at=at)
    )


def _past(stage: Stage, now: datetime) -> datetime:
    """Return when the pull requests of the past were rejected: long enough ago to be stale."""
    return now - (_rules(stage).stale_days + 10) * _DAY


def _write_past(stage: Stage, now: datetime) -> None:
    """Enter the rejections of the past into the ledger, as a run of that day would have."""
    at = _past(stage, now)
    files = []
    for case in CASES:
        if case.outcome == "stale":
            event = Event(
                suite=stage.suite,
                mode="sweep",
                pull_request=case.number,
                login=case.login,
                user_id=_user_id(case.login),
                head_sha=stage.forge.pull_request(case.number).head_sha,
                outcome="rejected",
                codes=("E302",),
                submission_id=case.submission_id,
                result=None,
                run_id=_PAST_RUN,
                run_attempt=1,
                at=at,
            )
            files.append(event_file(event))
    path = stage.jobs / str(_PAST_RUN) / "ledger"
    stage.checkout(path, _LEDGER)
    append(path, dict(files), f"leaderboard: record {_PAST_RUN}/1", at=at)


def _command(
    stage: Stage,
    name: str,
    work: Path,
    variables: Mapping[str, str],
    *,
    expected: int = 0,
    secret: Mapping[str, str] | None = None,
) -> Step:
    """Run a command of a workflow in the workspace of its job.

    ``python3`` is the interpreter of the runner before any install: it runs without
    site-packages, so a step that needs more than the standard library fails.
    """
    words = [string.Template(word).substitute(variables) for word in shlex.split(COMMANDS[name])]
    installed = words[0] == "python"
    program = [sys.executable] if installed else [sys.executable, "-S"]
    if name in _FORGED:
        words += ["--forge", os.fspath(stage.root)]
    environment = {**variables, **(_with_insbench() if installed else {}), **(secret or {})}
    run = variables.get("GITHUB_RUN_ID")
    title = name if run is None else f"{name} {run}"
    arguments = [*program, *words[1:]]
    return stage.run(title, arguments, directory=work, environment=environment, expected=expected)


@dataclass(frozen=True)
class _Job:
    """A runner: its workspace, its ``RUNNER_TEMP`` and the variables of its steps."""

    stage: Stage
    folder: Path
    variables: Mapping[str, str]

    @property
    def work(self) -> Path:
        return self.folder / "work"

    @property
    def temp(self) -> Path:
        return self.folder / "temp"

    def command(self, name: str, secret: Mapping[str, str] | None = None) -> dict[str, str]:
        """Run a step and return the outputs that it sets."""
        outputs = Path(self.variables["GITHUB_OUTPUT"])
        outputs.write_bytes(b"")
        _command(self.stage, name, self.work, self.variables, secret=secret)
        lines = outputs.read_text(encoding="ascii").splitlines()
        return dict(line.split("=", 1) for line in lines)


def _job(
    stage: Stage, mode: str, run: int, name: str, artifacts: Iterable[Path], *, data: bool
) -> _Job:
    """Start a job: the checkouts and the downloads of the workflow."""
    folder = stage.jobs / str(run) / name
    temp = folder / "temp"
    sparse = ("leaderboard", ".github/actions") if data else ("leaderboard",)
    stage.checkout(folder / "work", _MAIN, sparse=sparse)
    if data:
        place = folder / "work" / "suite-data"
        stage.checkout(place, _MAIN, sparse=("insbench/suite/data",))
    stage.checkout(folder / "work" / "ledger", _LEDGER)
    temp.mkdir()
    for artifact in artifacts:
        if artifact.is_dir():
            shutil.copytree(artifact, temp / artifact.name)
    variables = {
        "LB_SUITE": stage.suite,
        "LB_MODE": mode,
        "LB_PR": "",
        # suite-tiny has no environment on GitHub, and a local run may leave the pair open.
        "LB_ENV": stage.suite if stage.suite == "suite-practice" else "",
        "GITHUB_REPOSITORY": REPOSITORY,
        "GITHUB_RUN_ID": str(run),
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_SHA": stage.git(stage.base, "rev-parse", _MAIN),
        "GITHUB_WORKSPACE": os.fspath(folder / "work"),
        "GITHUB_OUTPUT": os.fspath(folder / "outputs"),
        "GITHUB_STEP_SUMMARY": os.fspath(folder / "summary.md"),
        "RUNNER_TEMP": os.fspath(temp),
    }
    return _Job(stage, folder, variables)


def _score_workflow(stage: Stage, mode: str, run: int) -> None:
    """Run ``leaderboard-score.yml``: its jobs in their order and under their conditions."""
    start = functools.partial(_job, stage, mode, run)
    job = start("validate", (), data=True)
    planned = job.command("plan")
    validated = job.command("validate") if planned["n_candidates"] != "0" else {}
    queue = job.temp / "queue"
    decided = validated.get("n_decided") or planned["n_decided"]
    reserved = results = stage.root / "no-artifact"
    if (validated.get("n_valid") or "0") != "0":
        job = start("reserve", (queue,), data=False)
        made = job.command("reserve")
        reserved = job.temp / "reserved"
        if made.get("n_reserved", "") not in ("", "0"):
            job = start("score", (queue, reserved), data=True)
            job.command("truth", {KEY_VARIABLE: KEY_FILE.read_text(encoding="ascii")})
            try:
                job.command("score")
            finally:
                # The workflow deletes the truth tables; here they move to where they may be.
                shutil.move(job.temp / "truth", stage.truth / str(run))
            results = job.temp / "results"
    if decided != "0":
        start("record", (queue, reserved, results), data=False).command("record")


def _build_site(stage: Stage) -> None:
    """Run the step of ``pages.yml`` that writes the leaderboard page."""
    work = stage.jobs / "site" / "work"
    stage.checkout(work, _MAIN)
    stage.checkout(work / "ledger", _LEDGER)
    variables = {
        "LB_SUITE": stage.suite,
        "GITHUB_REPOSITORY": REPOSITORY,
        "LEDGER_COMMIT": stage.git(work / "ledger", "rev-parse", "--verify", "-q", "HEAD"),
    }
    _command(stage, "site", work, variables)


# --- the people ------------------------------------------------------------------------

_CHEAP: Final = ("L0", "L1")
"""The cells whose open tasks ``intercept-only`` predicts: they are rebuilt in a second."""

_FITTED: Final = 40_000
"""The training policies of ``poisson-glm``, at most."""

_BLIND: Final = {
    "uses_generator_code": False,
    "uses_other_worlds": False,
    "uses_open_truth": False,
    "uses_external_data": False,
    "per_task_manual_tuning": False,
}


def _participate(stage: Stage) -> None:
    """Fit the two models of the participant on the published files alone.

    The vehicle models and postcodes are left out, as the README shows: the training
    parts of ``suite-tiny`` are too small for a coefficient for each of them. The GLM is
    fitted to `_FITTED` policies at most: all of ``suite-practice`` take more than 2 GB.
    """
    from insbench import Dataset
    from insbench.baselines import Null, PoissonGLM
    from insbench.suite import get_suite, load_part, write_predictions

    def core(part: Dataset) -> Dataset:
        columns = ["vehicle_model", "postcode"]
        return replace(part, X=part.X.drop(columns=columns, errors="ignore"))

    for spec in get_suite(stage.suite).tasks:
        train, test = (core(load_part(stage.release, spec.task, p)) for p in ("train", "test"))
        sample = Dataset.from_frame(train.to_frame().head(_FITTED))
        models: dict[tuple[str, str], Any] = {
            ("poisson-glm", "frequency"): PoissonGLM().fit(sample)
        }
        if spec.visibility == "hidden" or spec.cell in _CHEAP:
            for target in TARGETS:
                models["intercept-only", target] = Null(target=target).fit(train)
        for (name, target), model in models.items():
            prediction = model.predict(test)
            write_predictions(
                stage.entries / name, spec, target, policy_id=test.policy_id, prediction=prediction
            )


def _values(stage: Stage, name: str, task: str, target: str) -> "NDArray[np.float64] | None":
    """Return the predictions of a file of an entry in published order, None without the file."""
    import numpy as np

    path = stage.entries / name / f"{task}.{target}.npy"
    return np.load(path).astype(np.float64) if path.exists() else None


def _other_predictions(
    spec: "TaskSpec", table: "TruthTable"
) -> "Iterator[tuple[str, str, NDArray[np.float64]]]":
    """Yield entry, target and predictions of a task for every entry but the participant's two.

    They start from the true values, so that their Scores lie between the floor and 1.00.
    """
    import numpy as np

    truth = (table.lambda_true, table.mu_true, table.pp_true)
    for target, values in zip(TARGETS, truth, strict=True):
        yield "true-values", target, values
    wave = np.sin(1.0 + np.arange(table.policy_id.size))
    frequency = table.lambda_true * np.exp(0.3 * wave)
    if spec.cell == "L0":
        yield REFERENCE.submission_id, "frequency", frequency
    if spec.visibility == "hidden" and spec.cell == "L0":
        halved = np.where(np.arange(wave.size) % 10 == 0, 0.5, 1.0)
        yield "near-copy", "frequency", frequency * halved * (1.0 + 2e-4 * wave[::-1])
        yield "fourth-entry", "frequency", frequency * 1.1
        yield "broken-files", "frequency", frequency * 1.2
        yield "hostile-texts", "frequency", np.full(wave.size, 50.0)  # below the floor
    if spec.visibility == "hidden" and spec.cell == "L1":
        yield "allowed-account", "frequency", table.lambda_true * np.exp(0.6 * wave)


def _finalize(stage: Stage, name: str) -> None:
    """Write the ``submission.json`` of an entry with the library."""
    from insbench.suite import finalize_submission

    texts: dict[str, Any] = {"method": f"Entry {name}", "authors": ["A. Author"]}
    if name == "hostile-texts":
        texts = dict(HOSTILE)
    told = {"uses_generator_code": True, "uses_open_truth": True} if name == "true-values" else {}
    path = finalize_submission(
        stage.entries / name,
        suite=stage.suite,
        submission_id=name,
        track="open" if told else "blind",
        declarations={**_BLIND, **told, "derived_from": []},
        licence="CC0-1.0",
        **texts,
    )
    if name == REFERENCE.submission_id:  # only the bot's mode reference admits this track
        document = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps({**document, "track": "reference"}), encoding="utf-8")


def _referee(stage: Stage) -> None:
    """Rebuild every task with the key, make the other entries and work out all Scores.

    The Scores are those of ``Task.evaluate*`` on the rebuilt task, aggregated here again
    (spec §14.8.2) without the code of the scoring step.
    """
    import numpy as np

    from insbench.suite import get_suite, write_predictions
    from insbench.suite._build import rebuild_task, scoring_table
    from insbench.suite._keys import read_key
    from insbench.suite._manifest import read_manifest
    from insbench.suite._truth import write_truth

    key = read_key(key_file=KEY_FILE)
    power = scoring_of(_rules(stage).rules).pure_premium_power
    definition, manifest = get_suite(stage.suite), read_manifest(stage.suite)
    stage.answers.mkdir(mode=0o700)
    scores: dict[str, dict[str, dict[str, dict[str, dict[str, float]]]]] = {}
    for spec in definition.tasks:
        hidden = spec.visibility == "hidden"
        built = rebuild_task(spec, manifest, key=key if hidden else None, definition=definition)
        table = scoring_table(built.task, built.test, built.published_id)
        if hidden:
            write_truth(stage.answers / f"{spec.task}.truth.npz", table)
        for name, target, prediction in _other_predictions(spec, table):
            write_predictions(
                stage.entries / name,
                spec,
                target,
                policy_id=table.policy_id,
                prediction=prediction,
            )
        # From the published order to that of the generated test part.
        ids = built.test.policy_id
        if built.published_id is not None:
            ids = built.published_id[ids - 1]
        rows = np.searchsorted(table.policy_id, ids)
        evaluate: dict[str, Callable[..., Any]] = {
            "frequency": built.task.evaluate,
            "severity": built.task.evaluate_severity,
            "pure_premium": functools.partial(built.task.evaluate_pure_premium, power=power),
        }
        for case in _SCORED:
            for target in TARGETS:
                values = _values(stage, case.submission_id, spec.task, target)
                if values is not None:
                    score = float(evaluate[target](values[rows], on=built.test).score)
                    parts = scores.setdefault(case.submission_id, {"hidden": {}, "open": {}})
                    cells = parts[spec.visibility].setdefault(target, {})
                    cells.setdefault(spec.cell, {})[spec.task] = score
    for name in dict.fromkeys(["fourth-entry", "broken-files", *scores]):
        if name not in ("intercept-only", "poisson-glm"):
            _finalize(stage, name)
    broken = stage.entries / "broken-files"
    first = min(broken.glob("*.npy"))
    first.write_bytes(first.read_bytes()[:-4])
    (broken / HOSTILE_FILE).write_bytes(b"x")
    document = {"key": key.hex(), "scores": scores}
    (stage.answers / "answers.json").write_text(json.dumps(document), encoding="ascii")


def _published(worlds: Mapping[str, float], part: str, scoring: Scoring) -> dict[str, Any]:
    """Return what may be published of the Scores of a cell (spec §14.8.2)."""
    decimals = scoring.hidden_decimals if part == "hidden" else scoring.open_decimals
    floored = [max(score, scoring.floor) for score in worlds.values()]
    spread = statistics.stdev(floored) if len(floored) > 1 else 0.0
    cell: dict[str, Any] = {
        "mean": round(statistics.fmean(floored), decimals),
        "sd": round(spread, decimals),
        "n_worlds": len(floored),
        "n_floored": sum(score < scoring.floor for score in worlds.values()),
    }
    if part == "open":
        cell["per_world"] = {
            task: round(score, decimals) + 0.0 for task, score in sorted(worlds.items())
        }
    return cell


_ROLES: Final[Mapping[str, Callable[[Stage], None]]] = MappingProxyType(
    {"participant": _participate, "referee": _referee}
)
"""What runs in a process of its own but is no command of the project."""


# --- the play --------------------------------------------------------------------------


def _play(stage: Stage) -> None:
    """Run every step of the rehearsal; the checks come afterwards."""
    now = current_time()
    stage.truth.mkdir(mode=0o700)

    # 1. The suite.
    options = ("--all", "--archives", "--quiet", "--key-file", KEY_FILE)
    stage.suite_command("build", "--out", stage.release, *options)
    stage.suite_command("verify", stage.release, "--all", "--files", "--quiet")

    # 2. The participant.
    _found_main(stage)
    stage.role("participant")
    declared = [f"{key}={str(value).lower()}" for key, value in _BLIND.items()]
    for name, method in (("intercept-only", "Intercept only"), ("poisson-glm", "Poisson GLM")):
        folder = stage.entries / name
        texts = ("--id", name, "--method", method, "--author", "A. Author", "--track", "blind")
        stage.suite_command(
            "finalize", folder, *texts, "--licence", "CC0-1.0", "--declare", *declared
        )
        stage.suite_command("check-submission", folder, "--score-open")

    # 3. The other cases.
    stage.role("referee")
    for case in CASES:
        folder = stage.entries / case.submission_id
        if case.submission_id in ("deleted-fork", "check-of-another", "new-account"):
            folder.mkdir()  # decided by `plan`, which reads no file
            (folder / "submission.json").write_bytes(b"{}\n")
        checked = case.submission_id in ("intercept-only", "broken-files")
        _open_pull_request(stage, case, now, checked=checked)

    # 4. The bot.
    _score_workflow(stage, "reference", _REFERENCE_RUN)
    _write_past(stage, now)
    _score_workflow(stage, "sweep", _SWEEPS[0])
    stage.states.append(stage.state())
    _score_workflow(stage, "sweep", _SWEEPS[1])
    stage.states.append(stage.state())

    # 5. The site.
    _build_site(stage)
    stage.save()


# --- the checks ------------------------------------------------------------------------


def _answers(stage: Stage) -> dict[str, Any]:
    document: dict[str, Any] = json.loads(
        (stage.answers / "answers.json").read_text(encoding="ascii")
    )
    return document


def _records(stage: Stage) -> dict[str, dict[str, Any]]:
    directory = results_directory(stage.ledger, stage.suite)
    return {result.stem: dict(result.record) for result in iter_results(directory, stage.suite)}


def _check_steps(stage: Stage) -> None:
    """Require the fixed lines of ``truth`` and ``score``, and the key in ``truth`` alone."""
    key = _answers(stage)["key"]
    # The accounts take turns: the first of each account, then the second of each.
    turns = {
        case.number: sum(other.login == case.login for other in CASES[:index])
        for index, case in enumerate(CASES)
    }
    sweep = sorted(_SCORED, key=lambda case: (turns[case.number], case.number))
    sweep.remove(REFERENCE)
    for run, cases in ((_REFERENCE_RUN, [REFERENCE]), (_SWEEPS[0], sweep)):
        lines = {
            f"truth {run}": "truth step done\n",
            f"score {run}": "".join(f"{case.number} scored\n" for case in cases),
        }
        for name, line in lines.items():
            found = [step for step in stage.steps if step.name == name]
            _require(len(found) == 1, f"the step {name} did not run once")
            _require((found[0].out, found[0].err) == (line, ""), f"{name} printed something else")
    for step in stage.steps:
        given = [name for name, value in step.environment.items() if key in value]
        expected = [KEY_VARIABLE] if step.name.startswith("truth ") else []
        _require(given == expected, f"the environment of {step.name} is not as it should be")
        shown = any(key in argument for argument in step.arguments)
        _require(not shown, f"an argument of {step.name} holds the key")
    names = [step.name for step in stage.steps if step.name.endswith(f" {_SWEEPS[1]}")]
    _require(names == [f"plan {_SWEEPS[1]}", f"record {_SWEEPS[1]}"], f"the last sweep ran {names}")


def _check_decisions(stage: Stage) -> None:
    """Require the outcome, the codes, the state and one comment of every pull request."""
    events = read_events(stage.ledger, stage.suite)
    for case in CASES:
        own = [event for event in events if event.pull_request == case.number]
        found = [(event.outcome, event.codes) for event in own]
        expected: list[tuple[str, tuple[str, ...]]] = [(case.outcome, case.codes)]
        if case.outcome == "scored":
            expected.insert(0, ("reserved", ()))
        elif case.outcome == "stale":
            expected = [("rejected", ("E302",))]
        _require(found == expected, f"pull request {case.number}: the events are {found}")
        pull = stage.forge.pull_request(case.number)
        closed = case.outcome in ("scored", "stale")
        _require(
            pull.state == ("closed" if closed else "open"),
            f"pull request {case.number} is {pull.state}",
        )
        count = len(stage.forge.comments(case.number))
        _require(count == 1, f"pull request {case.number} has {count} comments")


def _check_scores(stage: Stage) -> None:
    """Require the Scores of ``Task.evaluate*``, aggregated, and 1.00 for the true values."""
    records, rules = _records(stage), _rules(stage)
    scoring = scoring_of(rules.rules)
    expected: dict[str, Any] = {
        name: {
            part: {
                target: {cell: _published(worlds, part, scoring) for cell, worlds in cells.items()}
                for target, cells in targets.items()
            }
            for part, targets in parts.items()
        }
        for name, parts in _answers(stage)["scores"].items()
    }
    names = sorted(case.submission_id for case in _SCORED)
    _require(sorted(records) == names == sorted(expected), f"the results are {sorted(records)}")
    for name, record in records.items():
        _require(record["scores"] == expected[name], f"the Scores of {name} are not the expected")
        copied = {"submission_id": REFERENCE.submission_id, "files": record["source"]["n_files"]}
        similar = [copied] if name == "near-copy" else []
        _require(record["derived_auto"] == similar, f"derived_auto of {name} is not as expected")
    perfect = records["true-values"]["scores"]["hidden"]
    n_cells = len(rules.family_informative)
    for target in TARGETS:
        cells = perfect[target].values()
        _require(len(cells) == n_cells, f"true-values does not enter every cell of {target}")
        _require(
            all((cell["mean"], cell["sd"]) == (1.0, 0.0) for cell in cells),
            f"the true values do not score 1.00 with sd 0.00 ({target})",
        )
    floored = records["hostile-texts"]["scores"]["hidden"]["frequency"]["L0"]
    found = (floored["mean"], floored["n_floored"])
    _require(found == (scoring.floor, 1), "the floor was not reached")


def _check_last_sweep(stage: Stage) -> None:
    """Require the second sweep to write nothing."""
    before, after = stage.states
    changed = sorted(
        name for name in before.keys() | after.keys() if before.get(name) != after.get(name)
    )
    _require(not changed, f"the last sweep wrote {', '.join(changed)}")
    _require(stage.state() == after, "something was written after the last sweep")


def _check_commits(stage: Stage) -> None:
    """Require that every ledger commit only adds files, reservations before results."""
    messages: list[str] = []
    for commit in stage.git(stage.ledger, "rev-list", "--reverse", "HEAD").splitlines():
        parents = stage.git(stage.ledger, "rev-list", "--parents", "-1", commit).split()[1:]
        _require(len(parents) == (1 if messages else 0), "the ledger is not one line of commits")
        listed = stage.git(
            *(stage.ledger, "diff-tree", "--root", "-r", "--no-commit-id", "--name-status"),
            *("--no-renames", commit),
        )
        kinds = {line.split("\t")[0] for line in listed.splitlines()}
        _require(kinds == {"A"}, f"a commit of the ledger does more than add files: {kinds}")
        messages.append(stage.git(stage.ledger, "log", "-1", "--format=%an: %s", commit))
    runs = [("reserve", _REFERENCE_RUN), ("record", _REFERENCE_RUN), ("record", _PAST_RUN)]
    runs += [("reserve", _SWEEPS[0]), ("record", _SWEEPS[0])]
    expected = [f"github-actions[bot]: leaderboard: {step} {run}/1" for step, run in runs]
    _require(messages == expected, f"the commits of the ledger are {messages}")


def _ledger_key(stage: Stage) -> bytes:
    from insbench.suite._keys import ledger_key

    return ledger_key(bytes.fromhex(_answers(stage)["key"]), stage.suite)


def _check_mac(stage: Stage) -> None:
    """Require that ``verify_ledger`` passes, and finds one flipped bit wherever it is."""
    key = _ledger_key(stage)
    try:
        verify_ledger(stage.ledger, stage.suite, key)
    except LedgerError as error:
        raise RehearsalError(f"the ledger does not verify: {error}") from None
    copy = stage.root / "flipped"
    shutil.copytree(stage.ledger / "leaderboard", copy / "leaderboard")
    path = results_directory(copy, stage.suite) / f"{REFERENCE.submission_id}.json"
    data = path.read_bytes()
    verify_ledger(copy, stage.suite, key)
    for position in range(0, len(data), max(1, len(data) // 64)):
        flipped = bytearray(data)
        flipped[position] ^= 1
        path.write_bytes(flipped)
        try:
            verify_ledger(copy, stage.suite, key)
        except LedgerError as error:
            _require(str(error) == VERIFICATION_FAILED, "verify_ledger said more than it may")
        else:
            raise RehearsalError(f"a flipped bit at byte {position} of a result was not found")
    shutil.rmtree(copy)


# secrets

_LONG_RUN: Final = re.compile(rb"[0-9a-fA-F]{24,}")
_NUMBER: Final = re.compile(rb"[0-9][0-9.]{9,}")
_HASH: Final = re.compile(rb"(?<![0-9a-f])(?:[0-9a-f]{64}|[0-9a-f]{40})(?![0-9a-f])")
"""Commits and checksums are full of digits, which would agree with a number by chance."""
_COINCIDENCES: Final = (b"-0.282369" + b"90692711", b"-1.611832" + b"6127376")
"""Numbers of the frozen release files that agree with a hidden true value by chance (D-252).

Both are noise values of ``suite-practice`` with a minus sign, which no true value has:
``aux_09`` of policy 150961 of L4T-O01, close to a true pure premium of L4T-H01, and ``aux_03``
of policy 6555 of L3-H01, close to a true claim amount of L2-H01, each true value a thousand times
as large. The last digits of all four depend on the machine, and so does whether the first 15 of
a pair agree. Here stand the sign and the first 14 digits of each number, in two parts, because
the rehearsal searches this file too.
"""


def _secret_texts(stage: Stage) -> tuple[dict[bytes, str], dict[bytes, str]]:
    """Return the secrets of the suite, each with what it is: as digits and as raw bytes."""
    from insbench.suite import get_suite
    from insbench.suite._keys import MAX_WORLD_ATTEMPTS, sample_seed, task_key, world_seed

    key = bytes.fromhex(_answers(stage)["key"])
    keys = {"the key": key, "the MAC key": _ledger_key(stage)}
    seeds = {}
    for spec in get_suite(stage.suite).select(visibility="hidden"):
        secret = task_key(key, spec)
        keys[f"the task key of {spec.task}"] = secret
        seeds[f"the sample seed of {spec.task}"] = sample_seed(secret)
        for attempt in range(MAX_WORLD_ATTEMPTS):
            seeds[f"the world seed {attempt} of {spec.task}"] = world_seed(secret, attempt)
    digits = {value.hex().encode("ascii"): what for what, value in keys.items()}
    raw = {value: what for what, value in keys.items()}
    for what, value in keys.items():
        raw[repr(value)[2:-1].encode("ascii")] = f"{what} as a literal"
        raw[base64.b64encode(value)] = f"{what} in base64"
    for what, seed in seeds.items():
        digits[str(seed).encode("ascii")] = what
        digits[format(seed, "x").encode("ascii")] = what
    return digits, raw


def _digits(value: float, length: int) -> set[bytes]:
    """Return the first `length` digits of a number, cut and rounded; none if it has fewer.

    Zeros at the end are left out, because a number may be printed without them.
    """
    shortest = repr(value).partition("e")[0].replace(".", "").lstrip("0")
    if len(shortest) < length:
        return set()
    rounded = f"{value:.{length - 1}e}".partition("e")[0].replace(".", "")
    forms = {text.rstrip("0").encode("ascii") for text in (shortest[:length], rounded)}
    return {text for text in forms if len(text) >= min(length - 2, 10)}


class _Secrets:
    """Finds the secrets of a suite in any bytes.

    A truth value is found by its first 12 digits, in the published suite by its first
    15: a sketch in a result holds the float32 image of a prediction, which agrees with a
    true value in about 7 digits, and the suite publishes so many numbers that 12 digits
    of another one would agree by chance. Two numbers can agree in 15 as well and are left out
    there by name (`_COINCIDENCES`). A hidden Score is found by its first 10 digits.
    The exposure is no truth value here: most of it is published.
    """

    def __init__(self, stage: Stage) -> None:
        import numpy as np

        from insbench.suite._truth import read_truth

        self.digits, self.raw = _secret_texts(stage)
        self.numbers: dict[int, dict[bytes, str]] = {10: {}, 12: {}, 15: {}}
        for path in sorted(stage.answers.glob("*.truth.npz")):
            table = read_truth(path)
            task = path.name.partition(".")[0]
            for name in ("lambda_true", "mu_true", "pp_true"):
                values = getattr(table, name)
                self.raw[values[:2].tobytes()] = f"{name} of {task}"
                what = f"a value of {name} of {task}"
                for value in np.unique(values).tolist():
                    for length in (12, 15):
                        self.numbers[length].update(dict.fromkeys(_digits(value, length), what))
        for name, parts in _answers(stage)["scores"].items():
            for cells in parts["hidden"].values():
                for worlds in cells.values():
                    for task, score in worlds.items():
                        for text in _digits(abs(score), 10):
                            self.numbers[10][text] = f"the Score of {name} on {task}"
        _require(self.numbers[12] and self.numbers[15], "there is no truth value to look for")

    def find(self, data: bytes, *, published: bool = False) -> str | None:
        """Return what a text or a file holds that is secret, or None."""
        for match in _LONG_RUN.finditer(data):
            run = match[0].lower()
            for text, what in self.digits.items():
                if text in run:
                    return what
        for text, what in self.raw.items():
            if text in data:
                return what
        lengths = (15,) if published else (10, 12)
        for match in _NUMBER.finditer(data):
            if published and data.startswith(_COINCIDENCES, max(0, match.start() - 1)):
                continue
            digits = match[0].replace(b".", b"").lstrip(b"0")
            for length in lengths:
                found = self.numbers[length].get(digits[:length].rstrip(b"0"))
                if found is not None:
                    around = data[max(0, match.start() - 64) : match.end() + 64]
                    if not any(match[0] in name for name in _HASH.findall(around)):
                        return found
        return None


def _contents(name: str, data: bytes) -> Iterator[tuple[str, bytes]]:
    """Yield a file and, if it is packed, what is in it."""
    yield name, data
    if data[:2] == b"\x1f\x8b":
        yield from _contents(f"{name}, unpacked", gzip.decompress(data))
    elif data[:4] == b"PK\x03\x04":
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for member in archive.namelist():
                yield from _contents(f"{name}, {member}", archive.read(member))


def _objects(stage: Stage, repository: Path, seen: set[bytes]) -> Iterator[tuple[str, bytes]]:
    """Yield every object of a git repository that is not in `seen`, reachable or not."""
    command = ("cat-file", "--batch-all-objects", "--unordered")
    listed = stage._git(repository, (*command, "--batch-check=%(objectname)")).split()
    new = [name for name in listed if name not in seen]
    seen.update(new)
    data = stage._git(repository, ("cat-file", "--batch"), b"".join(name + b"\n" for name in new))
    position = 0
    while position < len(data):
        end = data.index(b"\n", position)
        name, kind, size = data[position:end].decode("ascii").split()
        start = end + 1
        yield f"the {kind} {name}", data[start : start + int(size)]
        position = start + int(size) + 1


def _everything(stage: Stage) -> Iterator[tuple[str, bytes]]:
    """Yield everything outside ``truth/`` once: files, packed content and git objects."""
    objects: set[bytes] = set()
    seen: set[bytes] = set()
    for folder, folders, files in os.walk(stage.root):
        here = Path(folder)
        if here == stage.root:
            folders.remove(stage.truth.name)
        if {"HEAD"} <= set(files) and {"objects", "refs"} <= set(folders):
            folders.remove("objects")
            for name, data in _objects(stage, here, objects):
                yield from _contents(f"{here.relative_to(stage.root)}: {name}", data)
        for file in files:
            path = here / file
            if path.is_symlink():
                continue
            data = path.read_bytes()
            digest = hashlib.sha256(data).digest()
            # A copy of the key file counts wherever it is, so small files are never skipped.
            if len(data) < 1000 or digest not in seen:
                seen.add(digest)
                yield from _contents(os.fspath(path.relative_to(stage.root)), data)


def _leaks(stage: Stage) -> Iterator[str]:
    """Yield every file outside ``truth/`` and every output that holds a secret, and which."""
    secrets = _Secrets(stage)
    public = KEY_FILE.read_bytes()
    blob = hashlib.sha1(b"blob %d\0" % len(public) + public, usedforsecurity=False).hexdigest()
    n_files = 0
    for name, data in _everything(stage):
        n_files += 1
        if data == public and (name.endswith("leaderboard/practice.key") or name.endswith(blob)):
            continue  # the practice key as the repository publishes it
        found = secrets.find(data, published=name.startswith("release"))
        if found is not None:
            yield f"{name} holds {found}"
    for step in stage.steps:
        for what, text in (("output", step.out), ("error output", step.err)):
            found = secrets.find(text.encode("utf-8"))
            if found is not None:
                yield f"the {what} of {step.name} holds {found}"
    stage.say(f"          searched {n_files} files, packed files and git objects")


def _check_secrets(stage: Stage) -> None:
    """Require that nothing outside ``truth/`` holds a key, a seed or a truth value."""
    leaks = list(_leaks(stage))
    _require(not leaks, f"{len(leaks)} leaks, the first: {leaks[:1]}")
    for name in ("home", "tmpdir"):
        left = [path.name for path in (stage.root / name).iterdir()]
        _require(not left, f"the steps left {left} in {name}")
    for run in (_REFERENCE_RUN, _SWEEPS[0]):
        folder = stage.truth / str(run)
        for path in (folder, *folder.iterdir()):
            mode = path.stat().st_mode & 0o777
            _require(mode == (0o700 if path == folder else 0o600), f"{path.name} has mode {mode:o}")
        same = all(
            path.read_bytes() == (stage.answers / path.name).read_bytes()
            for path in folder.glob("*.truth.npz")
        )
        _require(same, "a truth table differs from that of the rebuilt task")


# comments and site

_FENCED: Final = re.compile(r"(?P<text>[^`]*)\n\n```text\n(?P<inside>[^`]*)\n```")
_FIXED: Final[Mapping[str, str]] = MappingProxyType(
    {
        "scored": "Scored under rules {rules} in run {run}. The pull request is closed, not "
        "merged: that is the success state. Record: <{record}>. Table: <{site}>.",
        "rejected": "This head commit was not scored. Fix the problems below and push a new "
        "commit; nothing was counted against your scored quota.",
        "deferred": "This submission is queued; it is decided by a later run.",
        "stale": "Closed: the last check of this pull request ({date}) rejected it or waited for "
        "approval, and no new commit followed within {days} days. Push a new commit and open a new "
        "pull request to try again.",
    }
)
"""The text outside the fence, from spec §14.9.6 and not from the code under test."""


def _check_comments(stage: Stage) -> None:
    """Require the fixed text of the bot, and nothing else, outside the fence of a comment."""
    events, rules = read_events(stage.ledger, stage.suite), _rules(stage)
    for case in CASES:
        [body] = stage.forge.comments(case.number)
        [last] = [event for event in events if event.pull_request == case.number][-1:]
        text = _FIXED[case.outcome].format(
            rules=rules.rules,
            days=rules.stale_days,
            run=last.run_id,
            record=record_url(REPOSITORY, stage.suite, case.submission_id),
            site=site_url(REPOSITORY),
            date=f"{last.at:%Y-%m-%d}",
        )
        where = f"the comment on pull request {case.number}"
        if case.outcome == "stale":
            _require(body == text, f"{where} is not the fixed text")
            continue
        parts = _FENCED.fullmatch(body)
        _require(parts is not None and parts["text"] == text, f"{where} has text outside its fence")
        assert parts is not None
        lines = parts["inside"].splitlines()
        if case.outcome == "scored":
            _require(lines[0].split()[:2] == ["target", "cell"], f"{where} has no table")
        else:
            codes = tuple(line.split(" ", 1)[0] for line in lines)
            _require(codes == case.codes, f"{where} names {codes}")
    [body] = stage.forge.comments(_BY_ID["broken-files"].number)
    name = show(HOSTILE_FILE).replace("`", "'")
    _require(f"unexpected file {name}:" in body, "the hostile file name is not in the comment")
    [body] = stage.forge.comments(_BY_ID["near-copy"].number)
    _require(_similar(stage) in body.splitlines(), "the comment does not name the entry copied")


def _similar(stage: Stage) -> str:
    """Return what the comment and the page say about the near-copy."""
    n_files = _records(stage)["near-copy"]["source"]["n_files"]
    return f"{n_files} of {n_files} files agree with {REFERENCE.submission_id}"


class _Page(html.parser.HTMLParser):
    """Collects the elements, the links and the text of a page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: set[str] = set()
        self.attributes: set[str] = set()
        self.links: set[str] = set()
        self.texts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Note an element."""
        self.tags.add(tag)
        self.attributes |= {name for name, _ in attrs}
        self.links |= {value or "" for name, value in attrs if name in ("href", "src")}

    def handle_data(self, data: str) -> None:
        """Note a text."""
        self.texts.append(data)


_TAGS: Final = frozenset(
    {"a", "bdi", "br", "code", "details", "li", "ol", "small", "summary", "sup"}
    | {"table", "tbody", "td", "th", "thead", "tr"}
)
_ATTRIBUTES: Final = frozenset({"href", "rel", "scope", "title", "id", "data-search-exclude"})


def _check_site(stage: Stage) -> None:
    """Require hostile texts on the page and in the CSV file to be escaped and prefixed."""
    names = sorted(path.name for path in stage.site.iterdir())
    _require(names == sorted(FILES), f"the site has the files {names}")
    page, table, data = (
        (stage.site / name).read_text(encoding="utf-8")
        for name in ("index.md", "leaderboard.csv", "leaderboard.json")
    )
    parsed = _Page()
    parsed.feed(page)
    parsed.close()
    _require(parsed.tags <= _TAGS, f"the page has the elements {sorted(parsed.tags - _TAGS)}")
    _require(parsed.attributes <= _ATTRIBUTES, f"attributes: {sorted(parsed.attributes)}")
    own = f"https://github.com/{REPOSITORY}/"
    others = {link for link in parsed.links if not link.startswith((own, "#note-"))}
    _require(others == {HOSTILE["paper_url"]}, f"the page links to {sorted(others)}")
    shown = [HOSTILE["method"], *HOSTILE["authors"], HOSTILE["team"], HOSTILE["code_url"]]
    for text in shown:
        _require(escape(text) in page and text not in page, f"not escaped on the page: {text}")
        _require(text in parsed.texts, f"the page does not show {text}")

    rows = {row["submission_id"]: row for row in csv.DictReader(io.StringIO(table))}
    _require(rows.keys() == {case.submission_id for case in _SCORED}, "the CSV lacks an entry")
    row = rows["hostile-texts"]
    expected = {name: csv_text(str(HOSTILE[name])) for name in ("method", "team", "description")}
    expected["authors"] = csv_text("; ".join(HOSTILE["authors"]))
    for name, text in expected.items():
        _require(row[name] == text, f"the CSV has another {name}")
        _require(text.startswith("'"), f"{name} has no prefix")
    ledger = stage.git(stage.ledger, "rev-parse", "HEAD")
    document = json.loads(data)
    _require(document["ledger_commit"] == ledger, "the site is of another ledger")
    ranks = {row["submission_id"]: row["rank"] for row in document["rows"]}
    _require(ranks["true-values"] == 1, "the true values are not at the top")
    _require(ranks[REFERENCE.submission_id] is None, "the row of the maintainers has a rank")
    marked = {
        badge: [row["submission_id"] for row in document["rows"] if row[badge]]
        for badge in ("derived", "similar")
    }
    _require(marked == {"derived": [], "similar": ["near-copy"]}, f"the badges are {marked}")
    _require(f"{_similar(stage)}." in parsed.texts, "the page does not name the entry copied")


CHECKS: Final[Mapping[str, Callable[[Stage], None]]] = MappingProxyType(
    {
        "steps": _check_steps,
        "decisions": _check_decisions,
        "scores": _check_scores,
        "last sweep": _check_last_sweep,
        "ledger commits": _check_commits,
        "ledger MAC": _check_mac,
        "secrets": _check_secrets,
        "comments": _check_comments,
        "site": _check_site,
    }
)
"""Name -> check of a finished rehearsal, which raises `RehearsalError`."""


# --- the command line ------------------------------------------------------------------


def rehearse(
    workdir: Path, suite: str = "suite-tiny", say: Callable[[str], None] | None = None
) -> Stage:
    """Rehearse a scoring round in an empty directory and check it.

    Parameters
    ----------
    workdir : Path
        An empty or missing directory; everything is written there and stays.
    suite : str, default "suite-tiny"
        ``suite-tiny`` or ``suite-practice``.
    say : callable, optional
        Receives the progress, a line at a time.

    Returns
    -------
    Stage
        The finished rehearsal.

    Raises
    ------
    RehearsalError
        If a step or a check fails, with every check that failed.
    ValueError
        If the suite is no practice suite or the directory is not empty.
    """
    if suite not in SUITES:
        raise ValueError(f"the suite must be one of {', '.join(SUITES)}")
    workdir = Path(workdir)
    if workdir.exists() and (not workdir.is_dir() or any(workdir.iterdir())):
        raise ValueError(f"{workdir} is not an empty directory")
    workdir.mkdir(parents=True, exist_ok=True)
    stage = Stage(workdir, suite, say)
    _play(stage)
    failures = []
    for name, check in CHECKS.items():
        start = time.perf_counter()
        try:
            check(stage)
        except RehearsalError as error:
            failures.append(f"{name}: {error}")
        verdict = "FAILED" if failures and failures[-1].startswith(f"{name}: ") else "ok"
        stage.say(f"{time.perf_counter() - start:6.1f} s  check {name}: {verdict}")
    if failures:
        raise RehearsalError("\n".join(failures))
    return stage


def _largest_process() -> str:
    """Return the memory of the largest step, as text."""
    import resource

    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return f"{peak * (1 if sys.platform == 'darwin' else 1024) / 1e9:.2f} GB"


def main(argv: Sequence[str] | None = None) -> int:
    """Rehearse from the command line.

    Parameters
    ----------
    argv : sequence of str, optional
        The arguments; by default those of the process.

    Returns
    -------
    int
        The exit status: 0 if everything passed, 1 after a failure, 2 for
        invalid arguments.
    """
    parser = argparse.ArgumentParser(
        prog="python -m leaderboard.rehearsal",
        description="Rehearse a scoring round of the leaderboard on this machine, with the "
        "public practice key.",
    )
    text = "an empty or new directory for everything that is written"
    parser.add_argument("--workdir", type=Path, required=True, metavar="DIR", help=text)
    parser.add_argument(
        "--suite", choices=SUITES, default=SUITES[0], help="default: suite-tiny (about a minute)"
    )
    text = "keep the directory; without this it is emptied unless something fails"
    parser.add_argument("--keep", action="store_true", help=text)
    parser.add_argument("--role", choices=tuple(_ROLES), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.role is not None:
        _ROLES[args.role](Stage(args.workdir, args.suite))
        return 0
    start = time.perf_counter()
    try:
        stage = rehearse(args.workdir, args.suite, functools.partial(print, flush=True))
    except ValueError as error:
        print(f"rehearsal: {error}", file=sys.stderr)
        return 2
    except RehearsalError as error:
        print(f"rehearsal failed; {args.workdir} is kept:\n{error}", file=sys.stderr)
        return 1
    if not args.keep:
        for path in stage.root.iterdir():
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    print(
        f"rehearsed {args.suite}: {len(stage.steps)} steps, {len(CHECKS)} checks, "
        f"{time.perf_counter() - start:.0f} s, largest step {_largest_process()}; "
        "a rehearsal, not an acceptance"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
