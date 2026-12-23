"""The last job of a scoring run: write down what was decided, then say it (spec §14.9.2, D-168).

``python -m leaderboard.record --queue DIR --reserved DIR --results DIR --ledger DIR``
pushes every event and every result of a run as one commit of the ledger, and
only then comments on the pull requests, closes and reopens them. The ledger is
authoritative: a comment that fails is noted in the job summary and not tried
again, and a push that fails leaves the pull requests as they are.

The reservations of a run are read from the ledger, where ``reserve`` pushed
them, not from its answer: a reservation without a result becomes ``void``
(E900) whatever happened to the jobs in between. Mode ``rescore`` has no
reservations; its results are recorded together or not at all.

Standard library only. The job holds a write token and no key; it reads no byte
of a submission and computes no Score.
"""

import argparse
import dataclasses
import os
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, Final

from leaderboard import comments
from leaderboard.forge import Forge, ForgeError
from leaderboard.ledger import (
    Event,
    LedgerError,
    RulesFile,
    append,
    check_result,
    event_file,
    has_deferral,
    has_terminal_event,
    last_event,
    parse_document,
    parse_time,
    read_events,
    read_rules,
    result_file,
    result_stem,
)
from leaderboard.sweep import (
    RULES_DIRECTORY,
    Reservations,
    Run,
    SweepError,
    check_checkout,
    current_time,
    open_forge,
    read_decisions,
    read_reservations,
    setting,
    slot,
)

__all__ = ["Outcome", "main", "outcomes", "publish"]

_NOTHING: Final = Reservations([], [], [])
_CLOSED: Final = ("scored", "void", "unfinished", "released")
"""The outcomes of the pull requests that a run has closed, or may have closed."""


@dataclasses.dataclass(frozen=True)
class Outcome:
    """What a run ends with for one pull request.

    Attributes
    ----------
    kind : str
        ``scored``, ``void``, ``rejected``, ``deferred``, ``stale``,
        ``unfinished`` for a pull request that the job ``reserve`` may have
        closed before it broke off, or ``released`` for one that it closed,
        did not reserve and could not open again.
    decision : Mapping
        The decision of the queue (`leaderboard.sweep.read_decisions`).
    files : Mapping[str, bytes]
        Path in the ledger -> content; empty for ``stale``, ``unfinished``
        and ``released``.
    comment : str or None
        What to post; None if it was said before.
    """

    kind: str
    decision: Mapping[str, Any]
    files: Mapping[str, bytes]
    comment: str | None

    @property
    def pull_request(self) -> int:
        """The number of the pull request."""
        return int(self.decision["pull_request"])


def _result(
    directory: Path, ledger: Path, run: Run, decision: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Return the signed record of a valid decision, or None if there is none that fits it."""
    try:
        data = (directory / f"{slot(run, decision)}.json").read_bytes()
        record = check_result(parse_document(data))
        path, _ = result_file(record)
    except (OSError, LedgerError):
        return None
    found = (
        record["suite"],
        record["kind"],
        record["revision"],
        record["submission"]["submission_id"],
        record["submitter"]["id"],
        record["source"]["pull_request"],
        record["source"]["head_sha"],
        record["source"]["files_sha256"],
        record["scorer"]["run_id"],
        record["scorer"]["run_attempt"],
    )
    expected = (
        run.suite,
        decision["kind"],
        decision["revision"],
        decision["submission_id"],
        decision["user_id"],
        decision["pull_request"],
        decision["head_sha"],
        decision["files_sha256"],
        run.run_id,
        run.run_attempt,
    )
    return record if found == expected and not (ledger / path).exists() else None


def outcomes(
    run: Run,
    decisions: Sequence[Mapping[str, Any]],
    reservations: Reservations | None,
    *,
    results: Path,
    ledger: Path,
    rules: RulesFile,
    repository: str,
    now: datetime,
) -> list[Outcome]:
    """Work out the ledger files and the comment of every decision of a run.

    Nothing is written. What the ledger holds already is left out: a rejection
    of a head commit with a terminal event, a deferral when the last event of
    the head commit is one with the same code, and a reservation that has
    ended. So the last event tells why a pull request waits now, while its
    author hears of each reason once per head commit.

    Parameters
    ----------
    run : Run
        The run.
    decisions : sequence of Mapping
        The decisions of the queue (`leaderboard.sweep.read_decisions`).
    reservations : Reservations or None
        What ``reserve`` handed on; None if it handed on nothing.
    results : Path
        The directory of the job ``score``; it may be missing.
    ledger : Path
        The checkout of the ledger, with the reservations of the run.
    rules : RulesFile
        The rules of the suite.
    repository : str
        ``owner/name``, for the links.
    now : datetime
        The time of the events, aware.

    Returns
    -------
    list of Outcome
        In queue order.

    Raises
    ------
    SweepError
        If mode ``rescore`` lacks the result of a decision.
    """
    events = read_events(ledger, run.suite)
    limit = rules.comment_max_chars
    reserved = {
        (event.pull_request, event.head_sha): event
        for event in events
        if event.outcome == "reserved"
        and (event.run_id, event.run_attempt) == (run.run_id, run.run_attempt)
    }
    ended = {event.attempt for event in events if event.outcome in ("scored", "void")}
    later = {
        (item["pull_request"], item["head_sha"]): item
        for item in (reservations or _NOTHING).decisions
    }
    released = {item["pull_request"] for item in (reservations or _NOTHING).released}
    found: list[Outcome] = []

    def new_event(item: Mapping[str, Any], outcome: str, **values: Any) -> Event:
        return Event(
            suite=run.suite,
            mode=run.mode,
            pull_request=item["pull_request"],
            login=item["login"],
            user_id=item["user_id"],
            head_sha=item["head_sha"],
            outcome=outcome,
            submission_id=item["submission_id"],
            run_id=run.run_id,
            run_attempt=run.run_attempt,
            at=now,
            **{"codes": (), "result": None, **values},
        )

    def scored(item: Mapping[str, Any], event: Event, record: Mapping[str, Any]) -> None:
        name, revision = item["submission_id"], item["revision"]
        text = comments.scored(
            record,
            record_link=comments.record_url(repository, run.suite, name, revision),
            site_link=comments.site_url(repository),
            max_chars=limit,
        )
        found.append(Outcome("scored", item, dict([result_file(record), event_file(event)]), text))

    def settled(item: Mapping[str, Any], event: Event) -> None:
        """End a reservation: with its result, or void."""
        record = _result(results, ledger, run, item)
        if record is not None:
            stem = result_stem(item["submission_id"], item["revision"])
            done = dataclasses.replace(event, outcome="scored", result=stem, at=now)
            scored(item, done, record)
            return
        said = any(
            other.outcome == "void"
            and (other.pull_request, other.head_sha) == (event.pull_request, event.head_sha)
            for other in events
        )
        void = dataclasses.replace(event, outcome="void", codes=("E900",), at=now)
        text = None if said else comments.void(run.run_id)
        found.append(Outcome("void", item, dict([event_file(void)]), text))

    def refused(item: Mapping[str, Any]) -> None:
        problems = [(code, message) for code, message in item["problems"]]
        codes = tuple(code for code, _ in problems)
        number, head = item["pull_request"], item["head_sha"]
        text: str | None
        if item["decision"] == "deferred":
            codes = codes[:1]  # the event names the code, the comment every reason for it
            last = last_event([event for event in events if event.head_sha == head], number)
            if last is not None and (last.outcome, last.codes) == ("deferred", codes):
                return
            said = has_deferral(events, number, head, codes[0])
            text = None if said else comments.deferred(*problems, max_chars=limit)
        else:
            if has_terminal_event(events, number, head):
                return
            text = comments.rejected(problems, max_chars=limit)
        event = new_event(item, item["decision"], codes=codes)
        found.append(Outcome(item["decision"], item, dict([event_file(event)]), text))

    for decision in decisions:
        key = (decision["pull_request"], decision["head_sha"])
        if decision["decision"] == "stale":
            text = comments.stale(parse_time(decision["checked"]), rules.stale_days)
            found.append(Outcome("stale", decision, {}, text))
        elif decision["decision"] != "valid":
            refused(decision)
        elif run.mode == "rescore":
            record = _result(results, ledger, run, decision)
            if record is None:
                name = decision["submission_id"]
                raise SweepError(f"nothing is recorded: {name} was not scored again")
            stem = result_stem(decision["submission_id"], decision["revision"])
            scored(decision, new_event(decision, "scored", result=stem), record)
        elif key in reserved:
            if reserved[key].attempt not in ended:
                settled(decision, reserved[key])
        else:
            if key in later:
                refused(later[key])
            if decision["pull_request"] in released:
                found.append(Outcome("released", decision, {}, None))
            elif reservations is None:
                found.append(Outcome("unfinished", decision, {}, None))
    return found


def publish(forge: Forge, found: Sequence[Outcome]) -> list[str]:
    """Close, reopen and comment, each pull request on its own.

    Those that this run closed come first, whatever their place in the queue:
    a run that is stopped or refused by GitHub half-way must not leave a
    submission without its result, or closed although it was not scored.

    Parameters
    ----------
    forge : Forge
        The pull requests.
    found : sequence of Outcome
        What to say, after the ledger holds it.

    Returns
    -------
    list of str
        One line for each call that failed; nothing is tried again.
    """
    failures: list[str] = []

    def attempt(outcome: Outcome, what: str, call: Callable[[], object]) -> bool:
        try:
            call()
        except Exception as error:
            status = getattr(error, "status", None)
            reason = type(error).__name__ + (f" {status}" if status else "")
            failures.append(f"{outcome.pull_request} {what} failed: {reason}")
            return False
        return True

    def waits(outcome: Outcome, state: str) -> bool:
        """Return whether the pull request is in a state and still at the head decided on.

        A released one was closed by the bot, so its head does not matter.
        """
        pull = forge.pull_request(outcome.pull_request)
        same = pull.head_sha == outcome.decision["head_sha"] or outcome.kind == "released"
        return pull.state == state and same

    def close(outcome: Outcome) -> None:
        if waits(outcome, "open"):
            forge.close(outcome.pull_request)
            forge.comment(outcome.pull_request, outcome.comment or "")

    def reopen(outcome: Outcome) -> None:
        if waits(outcome, "closed"):
            forge.reopen(outcome.pull_request)

    for outcome in sorted(found, key=lambda outcome: outcome.kind not in _CLOSED):
        number, text = outcome.pull_request, outcome.comment
        if outcome.kind == "stale":
            attempt(outcome, "closing", partial(close, outcome))
            continue
        if outcome.kind in _CLOSED and outcome.kind != "scored":
            attempt(outcome, "reopening", partial(reopen, outcome))
        if text is not None:
            attempt(outcome, "the comment", partial(forge.comment, number, text))
    return failures


def _summary(run: Run, found: Sequence[Outcome], failures: Sequence[str]) -> str:
    """Return the summary of the job: public values, and texts of participants in a fence."""
    lines = [f"{'pull request':<13} {'decision':<11} submission"]
    for outcome in found:
        name = outcome.decision["submission_id"] or "-"
        lines.append(f"{outcome.pull_request:<13} {outcome.kind:<11} {name}")
    details = [
        f"{outcome.pull_request} {code} {message}"
        for outcome in found
        for code, message in outcome.decision.get("problems", ())
    ]
    blocks = [f"Run {run.run_id}/{run.run_attempt}, mode {run.mode}.", comments.fenced(lines)]
    if details:
        blocks += ["Every problem:", comments.fenced(details)]
    if failures:
        blocks += [
            "These calls failed; the ledger holds the decisions:",
            comments.fenced(failures),
        ]
    return "\n\n".join(blocks) + "\n"


def _record(args: argparse.Namespace) -> None:
    run, now = Run.from_environment(), current_time()
    rules = read_rules(args.rules, run.suite)
    decisions = read_decisions(args.queue, run)
    finished = (args.reserved / "reserved.json").exists()
    reservations = read_reservations(args.reserved, run) if finished else None
    with tempfile.TemporaryDirectory() as workdir:
        forge = open_forge(args.forge, Path(workdir))
        check_checkout(forge, args.ledger)
        found = outcomes(
            run,
            decisions,
            reservations,
            results=args.results,
            ledger=args.ledger,
            rules=rules,
            repository=setting("GITHUB_REPOSITORY"),
            now=now,
        )
        files = {path: data for outcome in found for path, data in outcome.files.items()}
        if files:
            append(
                args.ledger, files, f"leaderboard: record {run.run_id}/{run.run_attempt}", at=now
            )
        failures = publish(forge, found)
    for outcome in found:
        print(f"{outcome.pull_request} {outcome.kind}")
    for failure in failures:
        print(failure)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="ascii") as handle:
            handle.write(_summary(run, found, failures))


def main(argv: Sequence[str] | None = None) -> int:
    """Record a run.

    Parameters
    ----------
    argv : sequence of str, optional
        The arguments; by default those of the process.

    Returns
    -------
    int
        The exit status: 0, or 1 if nothing could be recorded.
    """
    parser = argparse.ArgumentParser(
        prog="python -m leaderboard.record", description="Record the decisions of a scoring run."
    )
    for option, text in (
        ("--queue", "the directory of decisions.json"),
        ("--reserved", "the directory of reserved.json; it may be missing"),
        ("--results", "the directory of the result records; it may be missing"),
        ("--ledger", "the checkout of the branch leaderboard-data"),
    ):
        parser.add_argument(option, type=Path, required=True, metavar="DIR", help=text)
    text = "the directory of the rules files (default: the one of this checkout)"
    parser.add_argument("--rules", type=Path, default=RULES_DIRECTORY, metavar="DIR", help=text)
    text = "act on the pull requests of a directory (LocalForge) instead of GitHub"
    parser.add_argument("--forge", metavar="DIR", help=text)
    try:
        _record(parser.parse_args(argv))
    except (SweepError, LedgerError, ForgeError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
