"""The scoring run of the leaderboard, step by step (spec §14.9.2, D-168, D-214).

``python -m leaderboard.sweep <command>``; the workflows call nothing else but
`leaderboard.record` and `leaderboard.build_site`::

    plan      which pull requests are candidates, and what is decided already
    validate  fetch the candidates, check them, score their open tasks
    reserve   close the pull requests and debit the quotas, before any Score exists
    truth     rebuild the hidden tasks; the only command that sees the key
    score     score the reservations against the truth tables
    check-pr  the check of a pull request on the participant's side; no control

The commands hand their results on as files: ``plan.json`` and
``decisions.json`` in the directory ``--queue`` and ``reserved.json`` in
``--reserved``, canonical JSON with the suite, the mode and the run
(`read_plan`, `read_decisions`, `read_reservations`). They take the suite, the
mode, the pull request, what to skip and the run from the environment (`Run`).

``plan`` and ``reserve`` need the standard library only; insbench is imported
inside the functions of the other commands. From the first byte of the key on,
``truth`` and ``score`` print nothing but their fixed lines: a warning, a
traceback or a message of an exception could hold a secret.
"""

import argparse
import contextlib
import functools
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import tempfile
import warnings
from array import array
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

from leaderboard.comments import Problem, fenced, problem, show
from leaderboard.forge import (
    BLOB_LIMIT,
    GHOST,
    ChangedFile,
    CheckRun,
    Forge,
    ForgeError,
    ForgeUnavailableError,
    GitHubForge,
    LocalForge,
    PullRequest,
    TreeEntry,
    run_git,
)
from leaderboard.ledger import (
    BRANCH,
    MODES,
    SUBMISSION_ID,
    SUITE,
    TARGETS,
    VERIFICATION_FAILED,
    Event,
    LedgerError,
    Result,
    RulesFile,
    append,
    check_proof,
    derived_auto,
    event_file,
    file_bytes,
    has_terminal_event,
    iter_results,
    latest_revisions,
    parse_document,
    pending_reservations,
    read_amendments,
    read_events,
    read_rules,
    results_directory,
    scoring_of,
    sign_result,
    sketch,
    sketches_agree,
    time_text,
    verify_ledger,
    withdrawn_ids,
)
from leaderboard.quotas import (
    NEW_ACCOUNT_LABEL,
    account_age,
    rejected_quota,
    reserve_deferral,
    stale_event,
)

if TYPE_CHECKING:
    from insbench.suite._definition import SuiteDefinition
    from insbench.suite._manifest import Manifest
    from insbench.suite._scoring import Rules
    from insbench.suite._submission import SuiteLayout
    from insbench.suite._truth import TruthSource, TruthTable

__all__ = [
    "REFERENCE_LABEL",
    "Candidate",
    "Reservations",
    "Run",
    "SweepError",
    "check_checkout",
    "current_time",
    "directory_problems",
    "main",
    "open_forge",
    "plan",
    "read_decisions",
    "read_plan",
    "read_reservations",
    "reserve",
    "setting",
    "slot",
    "validate",
]

REFERENCE_LABEL: Final = "leaderboard:reference"
"""The label of the pull requests that mode ``reference`` scores."""

ENVIRONMENTS: Final[Mapping[str, str]] = MappingProxyType(
    {"suite-practice": "suite-practice", "suite-2027.1": "suite-2027-1"}
)
"""``LEADERBOARD_SUITE`` -> the only ``LEADERBOARD_ENV`` that fits it (spec §14.9.1)."""

RULES_DIRECTORY: Final = Path(__file__).resolve().parent / "rules"
"""The rules files of the checkout that runs."""

AMENDMENTS_DIRECTORY: Final = RULES_DIRECTORY.parent / "amendments"
"""The amendments of the checkout that runs."""

ENV_DIRECTORY: Final = RULES_DIRECTORY.parent / "env"
"""The lock files of the scoring environment, ``<suite>.txt`` (spec §14.9.7)."""

MAC_KEY_FILE: Final = "ledger-mac.key"
"""The key of the ledger MAC in the directory of the truth tables: 32 raw bytes."""

_TRUSTED: Final = ("OWNER", "MEMBER", "COLLABORATOR")
_SUBMISSIONS: Final = "leaderboard/submissions/"
_README: Final = f"{_SUBMISSIONS}README.md"
_MAX_PROBLEMS: Final = 20
_LOOKUPS: Final = 5
"""The most check runs of a head commit whose jobs are looked up."""
_KEPT_REQUESTS: Final = 300
"""Requests of the hour that ``plan`` leaves to ``reserve`` and ``record`` (prov.)."""
_SUITE_DATA: Final = "suite-data/insbench/suite/data"
_NUMBER: Final = re.compile(r"[1-9][0-9]{0,15}")
_CHANGES: Final = {"A": "added", "M": "modified", "D": "removed", "T": "changed"}


class SweepError(Exception):
    """A command cannot do its work; the text is one line without a value of a submission."""


# --- the run ---------------------------------------------------------------------------


def setting(name: str) -> str:
    """Return a variable of the workflow.

    Parameters
    ----------
    name : str
        The name of the environment variable.

    Returns
    -------
    str
        Its value.

    Raises
    ------
    SweepError
        If it is not set or empty.
    """
    value = os.environ.get(name, "")
    if not value:
        raise SweepError(f"the variable {name} is not set")
    return value


def _number(name: str, text: str) -> int:
    if _NUMBER.fullmatch(text) is None:
        raise SweepError(f"the variable {name} is not a positive integer")
    return int(text)


@dataclass(frozen=True)
class Run:
    """What the workflow says about a run.

    Attributes
    ----------
    suite : str
        ``LB_SUITE``.
    mode : str
        ``LB_MODE``: ``sweep`` (the default), ``reference`` or ``rescore``.
    pull_request : int or None
        ``LB_PR``: the only pull request to look at, in the modes
        ``reference`` and ``rescore``.
    run_id, run_attempt : int
        ``GITHUB_RUN_ID`` and ``GITHUB_RUN_ATTEMPT``.
    skip : tuple of str
        ``LB_SKIP``: the submission ids, separated by spaces, that mode
        ``rescore`` leaves as they are.
    """

    suite: str
    mode: str
    pull_request: int | None
    run_id: int
    run_attempt: int
    skip: tuple[str, ...] = ()

    @classmethod
    def from_environment(cls) -> "Run":
        """Read the variables of the workflow.

        Returns
        -------
        Run
            The run.

        Raises
        ------
        SweepError
            If a variable is missing or has a value that is not allowed.
        """
        suite = setting("LB_SUITE")
        if SUITE.fullmatch(suite) is None:
            raise SweepError("the variable LB_SUITE is not a suite name")
        mode = os.environ.get("LB_MODE") or "sweep"
        if mode not in MODES:
            raise SweepError(f"the variable LB_MODE must be one of {', '.join(MODES)}")
        only = os.environ.get("LB_PR") or None
        if only is not None and mode == "sweep":
            raise SweepError("LB_PR is for the modes reference and rescore")
        skip = tuple(os.environ.get("LB_SKIP", "").split())
        if skip and mode != "rescore":
            raise SweepError("LB_SKIP is for the mode rescore")
        if not all(map(SUBMISSION_ID.fullmatch, skip)):
            raise SweepError("the variable LB_SKIP holds something else than submission ids")
        return cls(
            suite=suite,
            mode=mode,
            pull_request=None if only is None else _number("LB_PR", only),
            run_id=_number("GITHUB_RUN_ID", setting("GITHUB_RUN_ID")),
            run_attempt=_number("GITHUB_RUN_ATTEMPT", setting("GITHUB_RUN_ATTEMPT")),
            skip=skip,
        )

    @property
    def header(self) -> dict[str, Any]:
        """The keys that open every file of the queue."""
        return {
            "schema": 1,
            "suite": self.suite,
            "mode": self.mode,
            "run_id": self.run_id,
            "run_attempt": self.run_attempt,
        }


def open_forge(local: str | None, workdir: Path, *, keep: int = 0) -> Forge:
    """Return the forge of a command.

    Parameters
    ----------
    local : str or None
        The root of a `LocalForge`; None for GitHub, with the repository of
        ``GITHUB_REPOSITORY`` and the token of ``GH_TOKEN`` (none if unset).
    workdir : Path
        Where head commits are fetched.
    keep : int, default 0
        The requests of the hour that this command leaves to the others.

    Returns
    -------
    Forge
        The forge.
    """
    if local is not None:
        return LocalForge(Path(local))
    repository, token = setting("GITHUB_REPOSITORY"), os.environ.get("GH_TOKEN", "")
    return GitHubForge(repository, token, workdir=workdir, keep=keep)


def check_checkout(forge: Forge, ledger: Path) -> None:
    """Require the checkout of the ledger to be the head of its branch.

    The workflows let the checkout of ``leaderboard-data`` fail, because the
    branch does not exist before the first push. If it fails for another
    reason, the empty directory must not pass for an empty ledger: every quota
    would be open and every decision made again.

    Parameters
    ----------
    forge : Forge
        Tells the head of the branch.
    ledger : Path
        The checkout; it may be missing when the branch is.

    Raises
    ------
    SweepError
        If the two differ.
    """
    head = forge.branch_head(BRANCH)
    found = None
    if ledger.is_dir():
        # Only a repository of its own counts, not that of main around it.
        ceiling = {"GIT_CEILING_DIRECTORIES": os.fspath(ledger.resolve().parent)}
        done = run_git(
            ledger.resolve(), "rev-parse", "--verify", "--quiet", "HEAD", environment=ceiling
        )
        found = done.stdout.decode("ascii").strip() if done.returncode == 0 else None
    if found != head:
        raise SweepError(f"the checkout of the ledger is not the head of the branch {BRANCH}")


# --- the files of the queue ------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    """A pull request that ``plan`` hands to ``validate``.

    Attributes
    ----------
    pull_request, head_sha : int, str
        The pull request and its head commit.
    login, user_id : str, int
        Its author.
    submission_id : str
        The name of the directory that it adds.
    kind : str
        ``submission``, or ``reference`` for a row of the maintainers.
    revision : int
        The revision of the result to be made: 1, but in mode ``rescore``.
    files_sha256 : str or None
        The digest that the files must have (mode ``rescore``).
    derived_auto : list of dict or None
        The list of the revision before this one without withdrawn entries
        (mode ``rescore``); None if it has to be found.
    place : str or None
        Its place in the queue: when GitHub made the first check run of its
        head commit, or, once GitHub has deleted that run, when the ledger
        first showed that it had passed (`_queue`); in mode ``reference`` when
        it was opened, None in mode ``rescore``. Of two candidates with the
        same files or the same id the one with the earlier place goes first.
    newer : list of str
        The entries that were reserved after this one, when a lost reservation
        is completed: this one is no copy of them.
    """

    pull_request: int
    head_sha: str
    login: str
    user_id: int
    submission_id: str
    kind: str = "submission"
    revision: int = 1
    files_sha256: str | None = None
    derived_auto: list[dict[str, Any]] | None = None
    place: str | None = None
    newer: list[str] = field(default_factory=list)


def slot(run: Run, item: Mapping[str, Any]) -> str:
    """Return the name that the bot gives to the files of a submission.

    Parameters
    ----------
    run : Run
        The run.
    item : Mapping
        A ``valid`` decision or a reservation.

    Returns
    -------
    str
        ``<pull request>``; in mode ``rescore`` ``<pull request>-<submission_id>``,
        because a pull request that was reopened may have several results.
    """
    number = f"{item['pull_request']:d}"
    return f"{number}-{item['submission_id']}" if run.mode == "rescore" else number


def _write(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(file_bytes(document))


def _read(path: Path, run: Run) -> dict[str, Any]:
    """Read a file of the queue and require it to be of this run."""
    try:
        document = parse_document(path.read_bytes())
    except (OSError, LedgerError):
        raise SweepError(f"{path.name} is missing or damaged") from None
    if any(document.get(key) != value for key, value in run.header.items()):
        raise SweepError(f"{path.name} is of another run")
    return document


def read_plan(queue: Path, run: Run) -> list[Candidate]:
    """Return the candidates of ``plan.json``.

    Parameters
    ----------
    queue : Path
        The directory of the queue.
    run : Run
        The run that must have written it.

    Returns
    -------
    list of Candidate
        In queue order.
    """
    return [Candidate(**item) for item in _read(queue / "plan.json", run)["candidates"]]


def read_decisions(queue: Path, run: Run) -> list[dict[str, Any]]:
    """Return the decisions of ``decisions.json``.

    Parameters
    ----------
    queue : Path
        The directory of the queue.
    run : Run
        The run that must have written it.

    Returns
    -------
    list of dict
        In queue order. ``decision`` is ``rejected`` (with ``problems``),
        ``deferred`` (with the ``problems`` of one code), ``stale`` (with
        ``checked``) or ``valid`` (with what the score step needs, and in
        ``after`` the earlier pull requests that go first).
    """
    decisions: list[dict[str, Any]] = _read(queue / "decisions.json", run)["decisions"]
    return decisions


def read_reservations(directory: Path, run: Run) -> "Reservations":
    """Return the content of ``reserved.json``.

    Parameters
    ----------
    directory : Path
        The directory that ``reserve`` wrote.
    run : Run
        The run that must have written it.

    Returns
    -------
    Reservations
        The reservations and the decisions that ``reserve`` made, and the
        pull requests that it could not open again.
    """
    document = _read(directory / "reserved.json", run)
    return Reservations(document["reserved"], document["decisions"], [], document["released"])


_SUBJECT: Final = ("pull_request", "head_sha", "login", "user_id", "submission_id")


def _subject(item: Mapping[str, Any]) -> dict[str, Any]:
    return {key: item[key] for key in _SUBJECT}


def _event(
    run: Run, item: Mapping[str, Any], outcome: str, at: datetime, codes: tuple[str, ...] = ()
) -> Event:
    """Return an event of this run about a decision or a reservation."""
    return Event(
        suite=run.suite,
        mode=run.mode,
        **_subject(item),
        outcome=outcome,
        codes=codes,
        result=None,
        run_id=run.run_id,
        run_attempt=run.run_attempt,
        at=at,
    )


def _refused(item: Mapping[str, Any], problems: Iterable[tuple[str, str]]) -> dict[str, Any]:
    """Return a decision ``rejected``, or ``deferred`` if its problem is one of E501-E504."""
    listed = [list(found) for found in problems][:_MAX_PROBLEMS]
    kind = "deferred" if listed[0][0].startswith("E50") else "rejected"
    return {**_subject(item), "decision": kind, "problems": listed}


def _codes(decision: Mapping[str, Any]) -> str:
    """Return a line about a decision that holds no text of a participant."""
    codes = [code for code, _ in decision.get("problems", ())]
    if decision["decision"] == "deferred":
        del codes[1:]  # E504 may have two reasons
    return " ".join([str(decision["pull_request"]), decision["decision"], *codes])


def _outputs(**values: int) -> None:
    """Set outputs of the workflow step."""
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="ascii") as handle:
            handle.writelines(f"{name}={value:d}\n" for name, value in values.items())


def current_time() -> datetime:
    """Return the time of a decision; every command reads the clock once.

    Returns
    -------
    datetime
        Now, in UTC.
    """
    return datetime.now(UTC)


# --- plan ------------------------------------------------------------------------------


def _inside(files: Iterable[ChangedFile]) -> list[ChangedFile]:
    """Return the changed files that make a pull request a submission."""
    return [file for file in files if file.path.startswith(_SUBMISSIONS) and file.path != _README]


def directory_problems(
    files: Sequence[ChangedFile], max_files: int, n_files: int | None = None
) -> tuple[str | None, list[Problem]] | None:
    """Apply the rules on the changed files of a pull request: E103, E401-E403, E105.

    Parameters
    ----------
    files : sequence of ChangedFile
        The files that the pull request changes.
    max_files : int
        The most files of a submission, ``1 + 3 * n_tasks``.
    n_files : int, optional
        How many files it changes, if `files` may be cut.

    Returns
    -------
    tuple or None
        The submission id (None unless the pull request changes exactly one
        directory with a valid name) and the problems. None if the pull
        request is no submission: nothing below ``leaderboard/submissions/``
        changes but its ``README.md``.
    """
    inside = _inside(files)
    if not inside:
        return None
    found: list[Problem] = []
    if len(files) > max_files:
        found.append(problem("E103", n=max(len(files), n_files or 0), max=max_files))
    parts = [file.path.removeprefix(_SUBMISSIONS).partition("/") for file in inside]
    names = sorted({name for name, slash, _ in parts if slash})
    name = names[0] if len(names) == 1 else None
    if name is None:
        found.append(problem("E402", n=len(names)))
    else:
        outside = [f.path for f in files if not f.path.startswith(f"{_SUBMISSIONS}{name}/")]
        if outside:
            found.append(problem("E401", id=name, path=outside[0]))
    found += [
        problem("E403", path=file.path, status=file.status)
        for file in inside
        if file.status != "added"
    ]
    if name is not None and SUBMISSION_ID.fullmatch(name) is None:
        found.append(problem("E105", dir=name))
        name = None
    return name, found[:_MAX_PROBLEMS]


def _concerns(pull: PullRequest, run: Run) -> bool:
    """Return whether a pull request belongs to the queue of the mode."""
    if pull.draft:
        return False
    if run.mode == "sweep":
        return REFERENCE_LABEL not in pull.labels
    return (
        REFERENCE_LABEL in pull.labels
        and pull.author_association in _TRUSTED
        and run.pull_request in (None, pull.number)
    )


def _own_runs(pull: PullRequest, runs: Iterable[CheckRun]) -> list[CheckRun]:
    """Return the check runs that the author of a pull request made for its head commit.

    Others can push the same commit to a fork of their own and open a pull
    request with it, or make runs for it; those runs say nothing about this one.
    """
    return [
        run
        for run in runs
        if run.head_sha == pull.head_sha
        and pull.head_repo is not None
        and run.head_repo is not None
        and run.head_repo.lower() == pull.head_repo.lower()
        and run.actor_login.lower() == pull.user_login.lower()
    ]


def _finished(run: CheckRun) -> bool:
    return run.status == "completed" and run.conclusion in ("success", "failure")


def _was_checked(forge: Forge, runs: Iterable[CheckRun]) -> bool:
    """Return whether one of the author's check runs ran (E504).

    Its conclusion is not trusted, because the pull request controls its code.
    That it ran shows that GitHub, or a maintainer, let the account run it.
    Closing and reopening a pull request makes any number of runs and each
    lookup is a request, so only the newest `_LOOKUPS` are asked about.
    """
    return any(forge.job_started(run) for run in list(filter(_finished, runs))[:_LOOKUPS])


def _in_rounds(
    pulls: Iterable[PullRequest], place: Callable[[PullRequest], datetime]
) -> list[PullRequest]:
    """Order by place, but take the first of every account before the second of any."""
    seen: Counter[int] = Counter()
    ranked = []
    for pull in sorted(pulls, key=lambda pull: (place(pull), pull.number)):
        ranked.append((seen[pull.user_id], pull))
        seen[pull.user_id] += 1
    return [pull for _, pull in sorted(ranked, key=lambda item: item[0])]


@dataclass(frozen=True)
class _Queued:
    """A pull request in the queue.

    It holds the check runs of its author, the newest first, its place, and
    the event of the ledger that shows that its head commit passed E504 (check)
    before, if there is one.
    """

    pull: PullRequest
    runs: list[CheckRun]
    place: datetime
    proof: Event | None = None


def _queue(forge: Forge, pulls: Iterable[PullRequest], events: Sequence[Event]) -> list[_Queued]:
    """Return the pull requests in the order in which mode ``sweep`` looks at them.

    The place of a pull request is the time at which GitHub made the first
    check run for its present head commit: neither the date of a commit, which
    its author writes, nor the opening of the pull request, which may be older
    than its files. The accounts take turns (`_in_rounds`). A head commit that
    was reserved before and ended void comes after all that were not, and one
    without a finished check run, which cannot be scored yet, comes last.

    GitHub deletes a run after 90 days, and an entry can wait longer for a slot
    (E501). An event that only a checked head commit can have (`check_proof`)
    then takes the place of the run: it puts the pull request among the checked
    ones, and its time counts as a time of a run. As it is later than the run
    that it stands for, it changes nothing while that run exists. If the runs
    cannot be read, it stands for them too; without it the pull request waits.
    """
    waiting = _in_rounds(pulls, lambda pull: pull.created_at)
    found = forge.check_runs(waiting)
    ranked: dict[int, _Queued] = {}
    groups: tuple[list[PullRequest], ...] = ([], [], [])
    void = {(event.pull_request, event.head_sha) for event in events if event.outcome == "void"}
    for pull in waiting:
        proof = check_proof(events, pull.number, pull.head_sha)
        if proof is None and pull.number not in found:
            print(f"{pull.number} waits: its check runs could not be read")
            continue
        own = _own_runs(pull, found.get(pull.number, ()))
        times = [run.created_at for run in own] + ([] if proof is None else [proof.at])
        place = min(times, default=pull.created_at)
        ranked[pull.number] = _Queued(pull, own, place, proof)
        failed = (pull.number, pull.head_sha) in void
        checked = proof is not None or any(map(_finished, own))
        groups[(1 if failed else 0) if checked else 2].append(pull)
    return [
        ranked[pull.number]
        for group in groups
        for pull in _in_rounds(group, lambda pull: ranked[pull.number].place)
    ]


def _waits(
    forge: Forge, queued: _Queued, events: Iterable[Event], rules: RulesFile, now: datetime
) -> list[Problem]:
    """Return what defers a submission in mode ``sweep``: E504, or E501 or E502.

    E504 is said once per head commit, so both of its reasons are looked at:
    the author would never hear of the second one. A head commit whose check
    the ledger proves needs no run any more, so no job is looked up for it.
    """
    pull, reasons = queued.pull, []
    if queued.proof is None and not _was_checked(forge, queued.runs):
        reasons.append(problem("E504 check", sha7=pull.head_sha))
    login = pull.user_login
    known = NEW_ACCOUNT_LABEL in pull.labels
    young = account_age(
        rules,
        login=login,
        account_created=None if known else forge.account_created(login),
        pull_created=pull.created_at,
        labels=pull.labels,
    )
    if young is not None:
        reasons.append(young)
    late = reserve_deferral(events, rules, login=login, user_id=pull.user_id, now=now)
    return reasons or ([] if late is None else [late])


def plan(
    forge: Forge,
    run: Run,
    *,
    ledger: Path,
    rules: RulesFile,
    max_files: int,
    now: datetime,
    withdrawn: Collection[str] = (),
) -> tuple[list[Candidate], list[dict[str, Any]]]:
    """Choose the candidates of a run (spec §14.9.2, ``plan``).

    A pull request whose head commit has a terminal event is dropped before
    any request about it, and so is one whose head commit has a reservation
    without an outcome: a maintainer completes that with mode ``rescore``. The
    rest is looked at in the order of `_queue`. An account that has reached the
    limit of rejections, those of this run included, waits (E503) before its
    files are listed. An exception about one pull request rejects it with E499
    and leaves the others alone; when GitHub does not answer at all, or the
    requests of this step are used up, the pull requests that are left wait for
    the next run.

    Parameters
    ----------
    forge : Forge
        The pull requests.
    run : Run
        The run.
    ledger : Path
        The checkout of the ledger.
    rules : RulesFile
        The rules of the suite.
    max_files : int
        The most files of a submission.
    now : datetime
        The time of the decisions, aware.
    withdrawn : collection of str
        The entries that amendments withdraw: mode ``rescore`` leaves them.

    Returns
    -------
    candidates : list of Candidate
        At most ``max_candidates_per_sweep``, in queue order; in mode
        ``rescore`` every result that is neither withdrawn nor in `Run.skip`,
        or what pull request `Run.pull_request` has of them.
    decisions : list of dict
        ``rejected``, ``deferred`` and ``stale`` (`read_decisions`).

    Raises
    ------
    SweepError
        If mode ``rescore`` finds nothing, or `Run.skip` names an unknown entry.
    ForgeError
        If the list of pull requests cannot be read.
    """
    events = read_events(ledger, run.suite)
    if run.mode == "rescore":
        return _rescored(run, ledger, events, withdrawn), []
    taken = set(latest_revisions(results_directory(ledger, run.suite)))
    pending = pending_reservations(events)
    for event in pending:
        print(
            f"{event.pull_request} has an open reservation of run {event.run_id}: a maintainer "
            f"completes it with mode rescore and pr {event.pull_request}",
            file=sys.stderr,
        )
    reserved = {(event.pull_request, event.head_sha) for event in pending}
    candidates: list[Candidate] = []
    decisions: list[dict[str, Any]] = []
    rejections: list[Event] = []

    def refuse(subject: Mapping[str, Any], problems: Iterable[tuple[str, str]]) -> None:
        decision = _refused(subject, problems)
        decisions.append(decision)
        if decision["decision"] == "rejected":
            codes = tuple(code for code, _ in decision["problems"])
            rejections.append(_event(run, subject, "rejected", now, codes))

    def examine(queued: _Queued, subject: dict[str, Any]) -> None:
        pull = queued.pull
        files = forge.changed_files(pull.number, max_files + 1)
        if not _inside(files):
            if len(files) > max_files:
                print(f"{pull.number} ignored: its first {len(files)} files are no submission")
            return
        # GitHub lists the files of the head that a pull request has now, which must be the
        # head that is validated and scored.
        current = forge.pull_request(pull.number)
        if (current.state, current.head_sha) != ("open", pull.head_sha):
            print(f"{pull.number} changed while it was read")
            return
        found = directory_problems(files, max_files, current.n_files)
        if found is None:
            return
        name, problems = found
        subject["submission_id"] = name
        if name in taken or any(
            event.submission_id == name and event.pull_request != pull.number for event in pending
        ):
            problems.append(problem("E404", id=name, suite=run.suite))
        if not problems and (pull.head_repo is None or pull.user_id == GHOST[1]):
            raise ForgeError("the head repository or the author is gone")
        if problems:
            refuse(subject, problems)
            return
        late = _waits(forge, queued, events, rules, now) if run.mode == "sweep" else []
        if late:
            refuse(subject, late)
            return
        kind = "reference" if run.mode == "reference" else "submission"
        candidates.append(Candidate(**subject, kind=kind, place=time_text(queued.place)))

    def subject_of(pull: PullRequest) -> dict[str, Any]:
        return {
            "pull_request": pull.number,
            "head_sha": pull.head_sha,
            "login": pull.user_login,
            "user_id": pull.user_id,
            "submission_id": None,
        }

    waiting: list[PullRequest] = []
    for pull in list(forge.open_pull_requests()):
        if not _concerns(pull, run):
            continue
        number, head = pull.number, pull.head_sha
        stale = stale_event(events, rules, pull_request=number, head_sha=head, now=now)
        if stale is not None:
            checked = time_text(stale.at)
            decisions.append({**subject_of(pull), "decision": "stale", "checked": checked})
        elif has_terminal_event(events, pull_request=number, head_sha=head):
            if run.mode == "reference":
                print(f"{number} is left out: its head commit is decided already")
        elif (number, head) not in reserved:
            waiting.append(pull)
    try:
        if run.mode == "sweep":
            queue = _queue(forge, waiting, events)
        else:
            queue = [_Queued(pull, [], pull.created_at) for pull in waiting]
        for queued in queue:
            if len(candidates) >= rules.max_candidates_per_sweep:
                break
            pull, subject = queued.pull, subject_of(queued.pull)
            if run.mode == "sweep":
                known = [*events, *rejections]
                login, user_id = pull.user_login, pull.user_id
                late = rejected_quota(known, rules, login=login, user_id=user_id, now=now)
                if late is not None:
                    # Its files are not listed. That it is a submission at all is known from a
                    # check run, because the workflow runs for changes of leaderboard/submissions
                    # only, or from an event that followed one.
                    if queued.runs or queued.proof is not None:
                        refuse(subject, [late])
                    continue
            try:
                examine(queued, subject)
            except ForgeUnavailableError:
                raise
            except Exception:
                refuse(subject_of(pull), [problem("E499")])
    except ForgeUnavailableError as error:
        print(f"{error}: the other pull requests wait for the next run")
    return candidates, decisions


def _rescored(
    run: Run, ledger: Path, events: list[Event], withdrawn: Collection[str]
) -> list[Candidate]:
    """Return the candidates of mode ``rescore``.

    With a pull request that has a reservation without an outcome, because the
    push of ``record`` failed, only that reservation is completed.
    """
    directory = results_directory(ledger, run.suite)
    taken = latest_revisions(directory)
    lost = [
        event
        for event in pending_reservations(events)
        if event.submission_id is not None and event.submission_id not in taken
    ]
    unknown = set(run.skip) - taken.keys() - {event.submission_id for event in lost}
    if unknown:
        raise SweepError(f"LB_SKIP names {min(unknown)}, which has no result")
    if run.pull_request is not None:
        open_ones = {
            event.submission_id: Candidate(
                pull_request=event.pull_request,
                head_sha=event.head_sha,
                login=event.login,
                user_id=event.user_id,
                submission_id=str(event.submission_id),
                kind="reference" if event.mode == "reference" else "submission",
                newer=sorted(
                    {
                        str(other.submission_id)
                        for other in events
                        if other.outcome == "reserved" and other.at > event.at
                    }
                ),
            )
            for event in lost
            if event.pull_request == run.pull_request and event.submission_id not in run.skip
        }
        if open_ones:
            return list(open_ones.values())
    found = []
    for result in iter_results(directory, run.suite, latest=True):
        number = result.record["source"]["pull_request"]
        if run.pull_request not in (None, number):
            continue
        if result.submission_id in withdrawn or result.submission_id in run.skip:
            why = "withdrawn" if result.submission_id in withdrawn else "named in LB_SKIP"
            print(f"{number} is left out: its result is {why}")
            continue
        found.append(
            Candidate(
                pull_request=number,
                head_sha=result.record["source"]["head_sha"],
                login=result.record["submitter"]["login"],
                user_id=result.user_id,
                submission_id=result.submission_id,
                kind=result.record["kind"],
                revision=result.revision + 1,
                files_sha256=result.files_sha256,
                derived_auto=[
                    item
                    for item in result.record["derived_auto"]
                    if item["submission_id"] not in withdrawn
                ],
            )
        )
    if not found:
        raise SweepError("there is no result and no open reservation to score again")
    return found


def _withdrawn(amendments: Path, ledger: Path, suite: str) -> set[str]:
    """Return the entries of a suite that the amendments of ``main`` withdraw."""
    if not amendments.is_dir():
        raise SweepError("the directory of the amendments is missing")
    known = latest_revisions(results_directory(ledger, suite))
    return withdrawn_ids(read_amendments(amendments, suite, known))


def _max_files(suite_data: Path, suite: str) -> int:
    """Return ``1 + 3 * n_tasks`` of the committed manifest, without insbench."""
    try:
        document = json.loads((suite_data / suite / "manifest.json").read_bytes())
        if document["suite"] != suite:
            raise ValueError
        complete, tasks = document["status"] == "complete", len(document["tasks"])
    except (OSError, ValueError, TypeError, KeyError):
        raise SweepError(f"the manifest of {suite} cannot be read") from None
    if not complete:
        raise SweepError(f"the manifest of {suite} is not complete: nothing can be scored")
    return 1 + len(TARGETS) * tasks


def _plan_command(args: argparse.Namespace) -> int:
    run = Run.from_environment()
    environment = os.environ.get("LB_ENV", "")
    if (args.forge is None or environment) and ENVIRONMENTS.get(run.suite) != environment:
        raise SweepError("LEADERBOARD_SUITE and LEADERBOARD_ENV do not match")
    rules = read_rules(args.rules, run.suite)
    max_files = _max_files(args.suite_data, run.suite)
    with tempfile.TemporaryDirectory() as workdir:
        forge = open_forge(args.forge, Path(workdir), keep=_KEPT_REQUESTS)
        check_checkout(forge, args.ledger)
        candidates, decisions = plan(
            forge,
            run,
            ledger=args.ledger,
            rules=rules,
            max_files=max_files,
            now=current_time(),
            withdrawn=_withdrawn(args.amendments, args.ledger, run.suite),
        )
    _write(args.out / "plan.json", {**run.header, "candidates": list(map(asdict, candidates))})
    _write(args.out / "decisions.json", {**run.header, "decisions": decisions})
    for candidate in candidates:
        print(f"{candidate.pull_request} candidate")
    for decision in decisions:
        print(_codes(decision))
    _outputs(n_candidates=len(candidates), n_decided=len(decisions))
    return 0


# --- validate --------------------------------------------------------------------------


def _load_suite(directory: Path, suite: str) -> "tuple[SuiteDefinition, Manifest]":
    """Return the committed definition and manifest of a suite."""
    from insbench.suite._definition import load_definition
    from insbench.suite._manifest import read_manifest

    folder = directory / suite
    try:
        definition = load_definition(folder / "definition.json")
        manifest = read_manifest(suite, path=folder / "manifest.json")
    except (OSError, ValueError):
        raise SweepError(f"the definition or the manifest of {suite} cannot be read") from None
    return definition, manifest


def _scoring_rules(version: str) -> "Rules":
    """Return the constants of a rules version as insbench takes them.

    They come from the table of the leaderboard (`leaderboard.ledger.SCORING`),
    because the insbench of the scoring environment may be older than the
    version. If it knows the version too, both must say the same. A failure is
    a `SweepError`: it is about the rules, and no pull request may be rejected
    for it.
    """
    from insbench.suite._scoring import RULES, Rules

    try:
        rules = Rules(version=version, **asdict(scoring_of(version)))
    except (TypeError, ValueError):
        raise SweepError(f"this insbench cannot score under the rules {version}") from None
    if RULES.get(version, rules) != rules:
        raise SweepError(f"this insbench has other scoring constants for the rules {version}")
    return rules


def _open_truth(definition: "SuiteDefinition", manifest: "Manifest") -> "TruthSource":
    """Return the truth tables of the open tasks, each rebuilt once from its public seeds.

    A task that cannot be rebuilt is a fault of the environment, so the
    failure is a `SweepError`: it must not reject the pull request at hand.
    """
    from insbench.suite._build import truth_table

    @functools.cache
    def source(label: str) -> "TruthTable":
        try:
            return truth_table(definition.task(label), manifest, definition=definition)
        except Exception as error:
            failure = type(error).__name__
        raise SweepError(f"the open task {label} cannot be rebuilt: {failure}")

    return source


def _listing_problems(
    entries: Sequence[TreeEntry], layout: "SuiteLayout", suite: str
) -> list[Problem]:
    """Apply E102-E104 to the listing alone, if it decides: no content is read then."""
    irregular = [entry for entry in entries if entry.mode != "100644"]
    if not irregular and len(entries) <= layout.max_files:
        return []
    found = [
        problem("E102", name=entry.name, suite=suite)
        for entry in entries
        if entry.name != "submission.json" and entry.name not in layout.names
    ]
    if len(entries) > layout.max_files:
        found.append(problem("E103", n=len(entries), max=layout.max_files))
    return found + [problem("E104", name=entry.name, mode=entry.mode) for entry in irregular]


def _oversized(found: tuple[str, str], missing: Iterable[str]) -> Problem:
    """Correct the problem of a file that was read as empty because it was not transferred."""
    code, message = found
    size = f"at least {BLOB_LIMIT} bytes"
    for name in missing:
        if name == "submission.json" and code == "E202":
            return Problem("E201", f"submission.json: {size}, at most 131072 are allowed")
        empty = f"{show(name)}: 0 bytes, "
        if code == "E302" and message.startswith(empty):
            return Problem(code, f"{show(name)}: {size}, {message.removeprefix(empty)}")
    return Problem(code, message)


def _compared(result: Result) -> Result:
    """Return what is compared with new files, small enough to keep it of every result."""
    sketches = {
        name: {"mean_log": kept["mean_log"], "values": array("d", kept["values"])}
        for name, kept in result.sketches.items()
    }
    return Result(
        {
            "submission": {"submission_id": result.submission_id},
            "submitter": {"id": result.user_id},
            "source": {"files_sha256": result.files_sha256},
            "sketch": sketches,
        }
    )


def validate(
    forge: Forge,
    run: Run,
    candidates: Sequence[Candidate],
    *,
    queue: Path,
    ledger: Path,
    suite_data: Path,
    rules: RulesFile,
    withdrawn: Collection[str] = (),
) -> list[dict[str, Any]]:
    """Fetch and check the candidates (spec §14.9.2, ``validate``).

    An exception about one candidate rejects it with E499; a failure of the
    runner (no memory, no disk) ends the command and rejects nobody. When
    GitHub does not answer, the candidates that are left wait for the next run.

    The id and the files of a submission (E404, E405, `derived_auto`) are
    compared with those of the results. A candidate with the submission id of
    one that has an earlier place, or with files that agree with its files,
    therefore names it in ``after``: `reserve` takes it only if nothing that
    goes first is reserved in this run.

    Parameters
    ----------
    forge : Forge
        Serves the head commits.
    run : Run
        The run.
    candidates : sequence of Candidate
        From `plan`.
    queue : Path
        Where the canonical files of a valid submission go, as
        ``<slot>/<k>.npy``.
    ledger : Path
        The checkout of the ledger.
    suite_data : Path
        ``<suite>/definition.json`` and ``manifest.json`` as committed.
    rules : RulesFile
        The rules of the suite.
    withdrawn : collection of str
        The entries that amendments withdraw: no files are compared with
        theirs. Their ids stay taken.

    Returns
    -------
    list of dict
        ``valid`` and ``rejected`` decisions (`read_decisions`).

    Raises
    ------
    SweepError
        If insbench cannot score under the rules, which is found out before the
        first candidate is looked at, if an open task cannot be rebuilt, the
        runner fails or, in mode ``rescore``, a result cannot be read again as
        it was.
    """
    from insbench.suite._scoring import published_scores, score_submission
    from insbench.suite._submission import SubmissionError, read_submission, suite_layout

    scoring = _scoring_rules(rules.rules)
    definition, manifest = _load_suite(suite_data, run.suite)
    layout, open_truth = suite_layout(manifest), _open_truth(definition, manifest)
    decisions: list[dict[str, Any]] = []
    places = {c.pull_request: (c.place or "", c.pull_request) for c in candidates}

    @functools.cache
    def results() -> list[Result]:
        """Read the results once: a year of them takes longer than the rest of the job."""
        found = iter_results(results_directory(ledger, run.suite), run.suite, latest=True)
        return [_compared(result) for result in found if result.submission_id not in withdrawn]

    def before(decision: Mapping[str, Any]) -> list[Mapping[str, Any]]:
        """Return the submissions of an earlier place with the same id or agreeing files."""

        def rival(other: Mapping[str, Any]) -> bool:
            if any(other[key] == decision[key] for key in ("submission_id", "files_sha256")):
                return True
            return other["user_id"] != decision["user_id"] and any(
                name in decision["sketch"] and sketches_agree(decision["sketch"][name], kept)
                for name, kept in other["sketch"].items()
            )

        own = places[decision["pull_request"]]
        found = [
            other
            for other in decisions
            if other["decision"] == "valid" and places[other["pull_request"]] < own and rival(other)
        ]
        return sorted(found, key=lambda other: places[other["pull_request"]])

    def check(candidate: Candidate) -> dict[str, Any]:
        item = asdict(candidate)
        entries = forge.fetch_tree(candidate.head_sha, _SUBMISSIONS + candidate.submission_id)
        entries.sort(key=lambda entry: entry.name)
        listed = _listing_problems(entries, layout, run.suite)
        if listed:
            return _refused(item, listed)
        content: dict[str, bytes] = {}
        missing = []
        for entry in entries:
            content[entry.name] = b""
            if entry.name != "submission.json" and entry.name not in layout.names:
                continue  # E102; its bytes do not matter
            if forge.blob_size(entry) is None:
                missing.append(entry.name)
            else:
                content[entry.name] = forge.read_blob(entry, BLOB_LIMIT)
        try:
            submission = read_submission(
                content,
                manifest,
                allow_reference=candidate.kind == "reference",
                directory_name=candidate.submission_id,
            )
        except SubmissionError as error:
            return _refused(item, [_oversized(found, missing) for found in error.problems])
        if candidate.files_sha256 not in (None, submission.files_sha256):
            raise ForgeError("the files differ from those of the result")
        arrays: Mapping[str, Any] = submission.files
        sketches = {name: sketch(layout.names[name][0], values) for name, values in arrays.items()}
        derived = candidate.derived_auto or []
        if candidate.derived_auto is None:
            older = [result for result in results() if result.submission_id not in candidate.newer]
            for result in older:
                if run.mode != "rescore" and result.files_sha256 == submission.files_sha256:
                    return _refused(item, [problem("E405", id=result.submission_id)])
            derived = derived_auto(sketches, candidate.user_id, older)
        opened = score_submission(submission, manifest, open_truth, part="open", rules=scoring)
        folder = queue / slot(run, item)
        folder.mkdir(parents=True)
        for index, name in enumerate(arrays):
            (folder / f"{index}.npy").write_bytes(content[name])
        entered = {
            cell
            for cells in submission.cells.values()
            for cell, parts in cells.items()
            if "hidden" in parts
        }
        return {
            **_subject(item),
            "decision": "valid",
            "after": [],
            "kind": candidate.kind,
            "revision": candidate.revision,
            "metadata": dict(submission.metadata),
            "files": [
                {"index": index, "name": name, "sha256": _sha256(content[name])}
                for index, name in enumerate(arrays)
            ],
            "files_sha256": submission.files_sha256,
            "cells": sorted(entered),
            "open": published_scores(opened),
            "sketch": sketches,
            "derived_auto": derived,
        }

    for candidate in candidates:
        try:
            decision = check(candidate)
        except ForgeUnavailableError as error:
            print(f"{error}: the other candidates wait for the next run")
            break
        except (SweepError, LedgerError):
            raise  # the environment or the ledger is damaged, not the pull request
        except (OSError, MemoryError) as error:
            # What a pull request can bring is bounded far below what a runner has.
            raise SweepError(f"the runner failed: {type(error).__name__}") from None
        except Exception:
            decision = _refused({**asdict(candidate), "submission_id": None}, [problem("E499")])
        if run.mode == "rescore" and decision["decision"] != "valid":
            break
        decisions.append(decision)
    if run.mode == "rescore" and len(decisions) < len(candidates):
        # All or nothing, unless a maintainer says which entry keeps its old result.
        name = candidates[len(decisions)].submission_id
        raise SweepError(
            f"the result {name} cannot be scored again: its files cannot be read. To leave it as "
            f"it is and score the others, start the run again with {name} in LB_SKIP (the input "
            "skip of the workflow)"
        )
    for decision in decisions:
        line = _codes(decision)
        if run.mode != "rescore" and decision["decision"] == "valid":
            first = before(decision)
            decision["after"] = [other["pull_request"] for other in first]
            if first:
                same = any(o["submission_id"] == decision["submission_id"] for o in first)
                reason = "it has the id" if same else "its files agree with those"
                line = f"{decision['pull_request']} waits: {reason} of another candidate"
        print(line, flush=True)
    return decisions


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_command(args: argparse.Namespace) -> int:
    run = Run.from_environment()
    decisions = read_decisions(args.queue, run)
    with tempfile.TemporaryDirectory(dir=os.environ.get("RUNNER_TEMP") or None) as workdir:
        found = validate(
            open_forge(args.forge, Path(workdir)),
            run,
            read_plan(args.queue, run),
            queue=args.queue,
            ledger=args.ledger,
            suite_data=args.suite_data,
            rules=read_rules(args.rules, run.suite),
            withdrawn=_withdrawn(args.amendments, args.ledger, run.suite),
        )
    decisions += found
    _write(args.queue / "decisions.json", {**run.header, "decisions": decisions})
    # One that waits for another candidate is counted with neither; that other one is counted.
    n_waiting = sum(bool(decision.get("after")) for decision in found)
    n_valid = sum(decision["decision"] == "valid" for decision in found) - n_waiting
    _outputs(n_valid=n_valid, n_decided=len(decisions) - n_waiting)
    return 0


# --- reserve ---------------------------------------------------------------------------


@dataclass
class Reservations:
    """What the job ``reserve`` did.

    Attributes
    ----------
    reserved : list of dict
        The submissions that may be scored, each with its suite cells.
    decisions : list of dict
        ``deferred`` and ``rejected`` decisions that take the place of
        ``valid`` ones.
    events : list of Event
        The ``reserved`` events; empty when read from a file.
    released : list of dict
        The pull requests that the job closed, did not reserve and could not
        open again: the job ``record`` tries once more.
    """

    reserved: list[dict[str, Any]]
    decisions: list[dict[str, Any]]
    events: list[Event]
    released: list[dict[str, Any]] = field(default_factory=list)


def _release(forge: Forge, item: Mapping[str, Any], made: Reservations) -> None:
    """Reopen a pull request that is not reserved, or note that this failed."""
    try:
        opened = forge.reopen(item["pull_request"]).state == "open"
    except Exception:
        opened = False
    if not opened:
        made.released.append(_subject(item))


def reserve(
    forge: Forge,
    run: Run,
    decisions: Iterable[Mapping[str, Any]],
    *,
    events: Sequence[Event],
    rules: RulesFile,
    now: datetime,
) -> Reservations:
    """Close the pull requests of the valid submissions and reserve their slots.

    The quotas E501 and E502 are counted again, with the reservations of this
    run. A pull request is closed first and read again afterwards: if its head
    is no longer the validated one it is reopened and nothing is decided, and
    otherwise the head can no longer move while it is scored. The answer to a
    close may be lost, so what counts is the state that is read afterwards. A
    pull request that its author closed in the meantime is left alone. The
    submissions that one comes ``after`` are settled before it, wherever they
    stand in the queue; if one of them is reserved, or waits for such a one,
    this one waits for the next run: nobody is overtaken.

    Parameters
    ----------
    forge : Forge
        The pull requests.
    run : Run
        The run; mode ``rescore`` closes nothing and makes no event.
    decisions : iterable of Mapping
        The decisions of `validate`; only ``valid`` ones count.
    events : sequence of Event
        The events of the ledger.
    rules : RulesFile
        The rules of the suite.
    now : datetime
        The time of the reservations, aware.

    Returns
    -------
    Reservations
        What was reserved, with the events that have to be pushed.
    """
    made = Reservations([], [], [])
    valid = [item for item in decisions if item["decision"] == "valid"]
    by_number = {item["pull_request"]: item for item in valid}
    settled: dict[str, bool] = {}

    def frozen(item: Mapping[str, Any]) -> bool:
        """Close a pull request; return whether it now holds the validated commit."""
        number = item["pull_request"]
        if forge.pull_request(number).state != "open":
            return False
        kept = False
        try:
            for last in (False, True):
                failure = None
                try:
                    forge.close(number)
                except Exception as error:
                    failure = error
                pull = forge.pull_request(number)
                if failure is None or pull.state == "closed":
                    break
                if last:
                    raise failure
            kept = pull.head_sha == item["head_sha"] and pull.state == "closed"
        finally:
            if not kept:
                _release(forge, item, made)
        return kept

    def settle(item: Mapping[str, Any]) -> bool:
        """Reserve a submission or not; return whether those that come after it wait."""
        name = slot(run, item)
        if name not in settled:
            settled[name] = any(settle(by_number[number]) for number in item["after"])
            if settled[name]:
                print(f"{item['pull_request']} waits for the next run")
            else:
                settled[name] = reserved(item)
        return settled[name]

    def reserved(item: Mapping[str, Any]) -> bool:
        if run.mode == "sweep":
            late = reserve_deferral(
                [*events, *made.events],
                rules,
                login=item["login"],
                user_id=item["user_id"],
                now=now,
            )
            if late is not None:
                made.decisions.append(_refused(item, [late]))
                return False
        if run.mode != "rescore":
            try:
                if not frozen(item):
                    print(f"{item['pull_request']} changed since it was validated")
                    return False
            except ForgeUnavailableError:
                raise
            except Exception:
                refused = {**item, "submission_id": None}
                made.decisions.append(_refused(refused, [problem("E499")]))
                return False
            made.events.append(_event(run, item, "reserved", now))
        extra = {key: item[key] for key in ("kind", "revision", "cells")}
        made.reserved.append({**_subject(item), **extra})
        return True

    try:
        for item in valid:
            settle(item)
    except ForgeUnavailableError as error:
        print(f"{error}: the other submissions wait for the next run")
    return made


def _reserve_command(args: argparse.Namespace) -> int:
    run, now = Run.from_environment(), current_time()
    decisions = read_decisions(args.queue, run)
    rules = read_rules(args.rules, run.suite)
    with tempfile.TemporaryDirectory() as workdir:
        forge = open_forge(args.forge, Path(workdir))
        check_checkout(forge, args.ledger)
        events = read_events(args.ledger, run.suite)
        made = reserve(forge, run, decisions, events=events, rules=rules, now=now)
        pushed = True
        if made.events:
            message = f"leaderboard: reserve {run.run_id}/{run.run_attempt}"
            try:
                append(args.ledger, dict(map(event_file, made.events)), message, at=now)
            except Exception as error:
                reason = error if isinstance(error, LedgerError) else type(error).__name__
                print(f"nothing is reserved: {reason}", file=sys.stderr)
                pushed = False
                for item in made.reserved:
                    _release(forge, item, made)
                made.reserved.clear()
    document = {**run.header, "reserved": made.reserved, "decisions": made.decisions}
    _write(args.out / "reserved.json", {**document, "released": made.released})
    for item in made.reserved:
        print(f"{item['pull_request']} reserved")
    for decision in made.decisions:
        print(_codes(decision))
    for item in made.released:
        print(f"{item['pull_request']} is not reserved and could not be opened again")
    _outputs(n_reserved=len(made.reserved))
    return 0 if pushed else 1


# --- truth and score -------------------------------------------------------------------


@contextlib.contextmanager
def _sealed() -> Iterator[None]:
    """Let nothing out while a secret is in memory; every warning is an error."""
    with (
        open(os.devnull, "w", encoding="utf-8") as sink,
        contextlib.redirect_stdout(sink),
        contextlib.redirect_stderr(sink),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("error")
        yield


def _write_truth(args: argparse.Namespace) -> None:
    """Write the truth tables of the reserved cells and the ledger key."""
    import insbench
    from insbench.suite._build import truth_table
    from insbench.suite._keys import check_key, ledger_key, read_key
    from insbench.suite._truth import write_truth

    key = read_key(key_file=args.key_file, key_env=args.key_env)
    if args.key_env is not None:
        del os.environ[args.key_env]
    run = Run.from_environment()
    definition, manifest = _load_suite(args.suite_data, run.suite)
    if not definition.practice and insbench.__version__ != definition.generator:
        raise SweepError("this insbench is not the generator of the suite")
    check_key(key, definition)
    reserved = read_reservations(args.reserved, run).reserved
    cells = {cell for item in reserved for cell in item["cells"]}
    if not cells <= set(definition.cells):
        raise SweepError("a reserved cell is not one of the suite")
    args.out.mkdir(mode=0o700, parents=True)
    try:
        for spec in definition.select(visibility="hidden"):
            if spec.cell in cells:
                table = truth_table(spec, manifest, key=key, definition=definition)
                write_truth(args.out / f"{spec.task}.truth.npz", table)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(args.out / MAC_KEY_FILE, flags, 0o600), "wb") as handle:
            handle.write(ledger_key(key, run.suite))
    except BaseException:
        shutil.rmtree(args.out, ignore_errors=True)
        raise


def _truth_command(args: argparse.Namespace) -> int:
    done = False
    with contextlib.suppress(BaseException), _sealed():
        _write_truth(args)
        done = True
    print("truth step done" if done else "truth step failed", flush=True)
    return 0 if done else 1


def _truth_source(directory: Path) -> "TruthSource":
    """Return the truth tables that the step before wrote."""
    from insbench.suite._truth import read_truth

    return functools.cache(lambda label: read_truth(directory / f"{label}.truth.npz"))


def _to_rescore(ledger: Path, suite: str) -> Callable[[Mapping[str, Any]], bool]:
    """Return whether the ledger holds what mode ``rescore`` replaces or completes.

    The plan read it from another checkout, and its MAC is checked in this one:
    what enters the new record must be in the record that was verified.
    """
    results = list(iter_results(results_directory(ledger, suite), suite, latest=True))
    similar = {result.submission_id: result.record["derived_auto"] for result in results}
    kept = {
        result.submission_id: (
            result.revision,
            result.record["kind"],
            result.record["submitter"],
            result.record["source"]["pull_request"],
            result.record["source"]["head_sha"],
            result.files_sha256,
        )
        for result in results
    }
    lost = [
        (
            event.submission_id,
            "reference" if event.mode == "reference" else "submission",
            {"login": event.login, "id": event.user_id},
            event.pull_request,
            event.head_sha,
        )
        for event in pending_reservations(read_events(ledger, suite))
    ]

    def known(item: Mapping[str, Any]) -> bool:
        who = {"login": item["login"], "id": item["user_id"]}
        source = (item["kind"], who, item["pull_request"], item["head_sha"])
        name = item["submission_id"]
        if name not in kept:
            return item["revision"] == 1 and (name, *source) in lost
        # Entries that were withdrawn since may have left the list.
        listed = all(found in similar[name] for found in item["derived_auto"])
        return listed and kept[name] == (item["revision"] - 1, *source, item["files_sha256"])

    return known


def _scorer(args: argparse.Namespace, run: Run) -> Callable[[Mapping[str, Any]], None]:
    """Return the function that scores one reservation and writes its signed record."""
    import numpy as np

    import insbench
    from insbench.suite._scoring import published_scores, score_submission
    from insbench.suite._submission import SCHEMA, read_submission, suite_layout

    now = time_text(current_time())
    key = (args.truth / MAC_KEY_FILE).read_bytes()
    _, manifest = _load_suite(args.suite_data, run.suite)
    layout, truth = suite_layout(manifest), _truth_source(args.truth)
    rules = _scoring_rules(read_rules(args.rules, run.suite).rules)
    lock = args.lock or ENV_DIRECTORY / f"{run.suite}.txt"
    scorer = {
        "rules": rules.version,
        "insbench": insbench.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "commit": setting("GITHUB_SHA"),
        "lock_sha256": _sha256(lock.read_bytes()),
        "run_id": run.run_id,
        "run_attempt": run.run_attempt,
        "scored_at": now,
    }
    valid = {
        (item["pull_request"], item["head_sha"], item["submission_id"]): item
        for item in read_decisions(args.queue, run)
        if item["decision"] == "valid"
    }
    debited = {
        (event.pull_request, event.head_sha, event.submission_id)
        for event in read_events(args.ledger, run.suite)
        if event.outcome == "reserved"
        and (event.run_id, event.run_attempt) == (run.run_id, run.run_attempt)
    }
    known = _to_rescore(args.ledger, run.suite) if run.mode == "rescore" else None
    args.out.mkdir(parents=True, exist_ok=True)

    def score(entry: Mapping[str, Any]) -> None:
        identity = (entry["pull_request"], entry["head_sha"], entry["submission_id"])
        item = valid[identity]
        if not (identity in debited if known is None else known(item)):
            raise SweepError("the ledger does not hold the reservation or the result")
        folder = args.queue / slot(run, item)
        content = {
            file["name"]: (folder / f"{file['index']:d}.npy").read_bytes() for file in item["files"]
        }
        # Every rule of the format is applied again, the digests of decisions.json included.
        files = {
            file["name"]: {
                "sha256": file["sha256"],
                "n": layout.n_test[layout.names[file["name"]][0]],
            }
            for file in item["files"]
        }
        document = {"schema": SCHEMA, **item["metadata"], "files": files}
        text = json.dumps(document, ensure_ascii=False, separators=(",", ":"))
        submission = read_submission(
            {"submission.json": text.encode("utf-8"), **content},
            manifest,
            allow_reference=item["kind"] == "reference",
            directory_name=item["submission_id"],
        )
        if submission.files_sha256 != item["files_sha256"]:
            raise SweepError("the files are not those that were validated")
        hidden = score_submission(submission, manifest, truth, part="hidden", rules=rules)
        revision = item["revision"]
        record = {
            "schema": 1,
            "suite": run.suite,
            "kind": item["kind"],
            "revision": revision,
            "supersedes": revision - 1 if revision > 1 else None,
            "submission": dict(submission.metadata),
            "submitter": {"login": item["login"], "id": item["user_id"]},
            "source": {
                "pull_request": item["pull_request"],
                "head_sha": item["head_sha"],
                "files_sha256": submission.files_sha256,
                "n_files": len(files),
            },
            "scores": {"hidden": published_scores(hidden), "open": item["open"]},
            "sketch": item["sketch"],
            "derived_auto": item["derived_auto"],
            "scorer": scorer,
        }
        (args.out / f"{slot(run, item)}.json").write_bytes(file_bytes(sign_result(record, key)))

    return score


def _score_command(args: argparse.Namespace) -> int:
    say = functools.partial(print, file=sys.stdout, flush=True)
    entries: list[dict[str, Any]] | None = None
    scored, listed = 0, 0
    with contextlib.suppress(BaseException), _sealed():
        run = Run.from_environment()
        entries = read_reservations(args.reserved, run).reserved
        try:
            verify_ledger(args.ledger, run.suite, (args.truth / MAC_KEY_FILE).read_bytes())
        except LedgerError:
            say(VERIFICATION_FAILED)
            return 1
        score = _scorer(args, run)
        for entry in entries:
            try:
                score(entry)
            except Exception:
                line = "E900"
            else:
                line, scored = "scored", scored + 1
            say(f"{entry['pull_request']:d} {line}")
            listed += 1
    if entries is None:
        say("score step failed")
        return 1
    for entry in entries[listed:]:  # the preparation failed: nothing was scored
        say(f"{entry['pull_request']:d} E900")
    return 0 if scored == len(entries) else 1


# --- check-pr --------------------------------------------------------------------------


def _changed_in(root: Path) -> list[ChangedFile]:
    """Return what the merge commit of a pull request changes against its base."""
    options = ("--name-status", "-z", "--no-renames", "--no-ext-diff")
    done = run_git(root, "diff", *options, "HEAD^1", "HEAD")
    if done.returncode != 0:
        raise SweepError("HEAD is not the merge commit of a pull request")
    fields = done.stdout.decode("utf-8", "surrogateescape").split("\0")[:-1]
    return [
        ChangedFile(path, _CHANGES.get(status, "changed"))
        for status, path in zip(fields[::2], fields[1::2], strict=True)
    ]


def _check_pr_command(args: argparse.Namespace) -> int:
    from insbench.suite._definition import get_suite
    from insbench.suite._manifest import read_manifest
    from insbench.suite._scoring import score_submission
    from insbench.suite._submission import SubmissionError, read_submission, suite_layout

    suite = setting("LB_SUITE")
    try:
        definition, manifest = get_suite(suite), read_manifest(suite)
    except ValueError:
        raise SweepError("the variable LB_SUITE names no suite of this insbench") from None

    def report(text: str, lines: Sequence[str]) -> None:
        print(text, *lines, sep="\n")
        if args.summary is not None:
            with args.summary.open("a", encoding="ascii") as handle:
                handle.write(f"{text}\n\n{fenced(lines)}\n" if lines else f"{text}\n")

    found = directory_problems(_changed_in(args.root), suite_layout(manifest).max_files)
    if found is None:
        report("The pull request holds no submission.", [])
        return 0
    if manifest.status == "open-only":
        report(
            f"Nothing can be submitted to {suite} yet: its hidden tasks do not exist. "
            'The page "How to submit" names the suite that is scored now.',
            [],
        )
        return 1
    name, problems = found
    if name is not None and not problems:
        try:
            submission = read_submission(args.root / _SUBMISSIONS / name, manifest)
        except SubmissionError as error:
            problems = [Problem(*each) for each in error.problems]
    if problems:
        report(
            "The submission is not valid. Fix the problems below and push a new commit.",
            [f"{code} {message}" for code, message in problems],
        )
        return 1
    rules = _scoring_rules(read_rules(args.rules, suite).rules)
    source = _open_truth(definition, manifest)
    scores = score_submission(submission, manifest, source, part="open", rules=rules)
    lines = [f"{'target':<13} {'cell':<5} {'open mean':>9}"]
    lines += [
        f"{target:<13} {cell:<5} {score.mean:>9.{rules.open_decimals}f}"
        for target, cells in scores.items()
        for cell, score in cells.items()
    ]
    text = f"The submission is valid ({len(submission.files)} prediction files)."
    if scores:
        report(f"{text} Scores of its open tasks:", lines)
    else:
        report(f"{text} It has no open-task files.", [])
    return 0


# --- the command line ------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m leaderboard.sweep", description="The scoring run of the leaderboard."
    )
    commands = parser.add_subparsers(dest="name", required=True, metavar="COMMAND")
    needed: dict[str, Any] = {"type": Path, "required": True, "metavar": "DIR"}
    data: dict[str, Any] = {"type": Path, "default": Path(_SUITE_DATA), "metavar": "DIR"}
    texts = {
        "--queue": "the directory of plan.json and decisions.json",
        "--ledger": "the checkout of the branch leaderboard-data",
        "--reserved": "the directory of reserved.json",
        "--truth": "the directory of the truth tables",
        "--out": "the directory to write",
    }

    def add(name: str, run: Callable[[argparse.Namespace], int], text: str, *options: str) -> Any:
        command = commands.add_parser(name, help=text, description=text)
        command.set_defaults(command=run)
        for option in options:
            command.add_argument(option, help=texts[option], **needed)
        return command

    def forge(command: Any) -> None:
        text = "read pull requests from a directory (LocalForge) instead of GitHub"
        command.add_argument("--forge", metavar="DIR", help=text)

    def rules(command: Any) -> None:
        text = "the directory of the rules files (default: the one of this checkout)"
        command.add_argument(
            "--rules", type=Path, default=RULES_DIRECTORY, metavar="DIR", help=text
        )

    def amendments(command: Any) -> None:
        text = "the directory of the amendments (default: the one of this checkout)"
        command.add_argument(
            "--amendments", type=Path, default=AMENDMENTS_DIRECTORY, metavar="DIR", help=text
        )

    def suite_data(command: Any) -> None:
        text = f"the committed suite files (default: {_SUITE_DATA})"
        command.add_argument("--suite-data", help=text, **data)

    command = add("plan", _plan_command, "choose the candidates", "--ledger", "--out")
    for option in (suite_data, rules, amendments, forge):
        option(command)
    command = add("validate", _validate_command, "check the candidates", "--queue", "--ledger")
    for option in (suite_data, rules, amendments, forge):
        option(command)
    command = add("reserve", _reserve_command, "close and debit", "--queue", "--ledger", "--out")
    for option in (rules, forge):
        option(command)
    command = add("truth", _truth_command, "rebuild the hidden tasks", "--reserved", "--out")
    suite_data(command)
    source = command.add_mutually_exclusive_group(required=True)
    source.add_argument("--key-env", metavar="NAME", help="the variable that holds the suite key")
    source.add_argument("--key-file", type=Path, metavar="FILE", help="the file of the suite key")
    command = add(
        "score",
        _score_command,
        "score the reservations",
        "--queue",
        "--reserved",
        "--truth",
        "--ledger",
        "--out",
    )
    for option in (suite_data, rules):
        option(command)
    command.add_argument(
        "--lock",
        type=Path,
        metavar="FILE",
        help="the lock file of the environment (default: leaderboard/env/<suite>.txt)",
    )
    command = add("check-pr", _check_pr_command, "check the pull request that is checked out")
    rules(command)
    command.add_argument("--summary", type=Path, metavar="FILE", help="the job summary to add to")
    command.add_argument(
        "--root", type=Path, default=Path("."), metavar="DIR", help="the checkout (default: .)"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run a command.

    Parameters
    ----------
    argv : sequence of str, optional
        The arguments; by default those of the process.

    Returns
    -------
    int
        The exit status: 0, or 1 after a failure.
    """
    args = _parser().parse_args(argv)
    try:
        status: int = args.command(args)
    except (SweepError, LedgerError, ForgeError) as error:
        print(error, file=sys.stderr)
        return 1
    return status


if __name__ == "__main__":
    sys.exit(main())
