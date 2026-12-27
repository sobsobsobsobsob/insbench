r"""The ledger of the leaderboard: files, schemas, appending, MAC and sketches.

Spec §14.9.3-§14.9.6 (D-168, D-169) and the rules file of §14.8.5. The ledger
is the orphan branch ``leaderboard-data``, which only ever gains files::

    leaderboard/results/<suite>/<submission_id>.json             revision 1
    leaderboard/results/<suite>/<submission_id>.r<K>.json        revision K >= 2
    leaderboard/events/<YYYY-MM>/<pr>-<sha12>-<run>-<outcome>.json

Every file is canonical JSON (`canonical_json`) and a newline. This module
holds

* the schemas: `Event`, `check_result` and `Result`, `RulesFile`, `Amendment`;
* reading: `read_events`, `iter_results`, `latest_revisions`, `read_rules`,
  `read_amendments`, `withdrawn_ids`;
* the scoring constants of every rules version: `SCORING`, `scoring_of`;
* the states of a pull request that follow from the events: `last_event`,
  `has_terminal_event`, `has_deferral`, `check_proof`, `pending_reservations`;
* appending: `check_additions` refuses everything but new files of the layout
  above, and `append` pushes them as one commit;
* the MAC of the result records: `sign_result`, `verify_ledger`;
* comparing files: `sketch`, `sketches_agree`, `derived_auto`.

Standard library only, and no function reads a clock: the time is an argument.
A message names a file, a key or a rule; a value taken from a file is printed
through `show`, and no message or repr holds a MAC key.
"""

import contextlib
import functools
import hashlib
import hmac
import json
import math
import os
import re
import subprocess
import tempfile
import unicodedata
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

__all__ = [
    "ACTIONS",
    "BRANCH",
    "KNOWN_RULES",
    "LICENCE",
    "MODES",
    "OUTCOMES",
    "REDACTABLE",
    "SCORING",
    "SKETCH_SIZE",
    "SUBMISSION_ID",
    "SUITE",
    "TARGETS",
    "VERIFICATION_FAILED",
    "WITHDRAWALS",
    "Amendment",
    "Event",
    "LedgerError",
    "Quotas",
    "Result",
    "RulesFile",
    "Scoring",
    "append",
    "canonical_json",
    "check_additions",
    "check_proof",
    "check_result",
    "derived_auto",
    "event_file",
    "file_bytes",
    "has_deferral",
    "has_terminal_event",
    "iter_results",
    "last_event",
    "latest_revisions",
    "parse_document",
    "parse_time",
    "pending_reservations",
    "read_amendments",
    "read_events",
    "read_rules",
    "result_file",
    "result_stem",
    "results_directory",
    "scoring_of",
    "show",
    "sign_result",
    "sketch",
    "sketch_positions",
    "sketches_agree",
    "time_text",
    "verify_ledger",
    "withdrawn_ids",
]

BRANCH: Final = "leaderboard-data"
"""The branch that holds the ledger (spec §14.9.3)."""

TARGETS: Final = ("frequency", "severity", "pure_premium")
"""The targets of a task, in the order of the tables."""

MODES: Final = ("sweep", "reference", "rescore")
"""The modes of a scoring run (spec §14.9.2)."""

OUTCOMES: Final = ("rejected", "deferred", "reserved", "scored", "void")
"""The outcomes of an event (spec §14.9.3)."""

LICENCE: Final = "CC0-1.0"
"""The licence of every submission (owner-approved, O7)."""

ACTIONS: Final = ("withdraw", "annotate", "retrack", "redact")
"""The actions of an amendment (spec §14.9.5)."""

REDACTABLE: Final = (
    "method",
    "authors",
    "team",
    "description",
    "code_url",
    "paper_url",
    "login",
)
"""What an amendment ``redact`` can hide."""

WITHDRAWALS: Final = (
    "Withdrawn at the request of the submitter.",
    "Withdrawn for a false declaration.",
    "Withdrawn because one team used more than one account.",
    "Withdrawn for behaviour that the rules put out of bounds.",
    "Withdrawn for a text that breaks the code of conduct.",
)
"""The notes of an amendment ``withdraw``: the site shows them and no other text."""

SUBMISSION_ID: Final = re.compile(r"[a-z0-9][a-z0-9-]{2,39}")
"""A submission id (used with ``fullmatch``)."""

SUITE: Final = re.compile(r"suite-[a-z0-9][a-z0-9.]*")
"""A suite name (used with ``fullmatch``)."""

VERIFICATION_FAILED: Final = "ledger verification failed"
"""The only message of a failed `verify_ledger`: it says nothing about the record."""

SKETCH_SIZE: Final = 64
"""Positions of a sketch (spec §14.9.6)."""

_SKETCH_TAG: Final = b"insbench.sketch.v1"
_AGREEMENT: Final = 1e-3
"""The relative difference up to which two predictions are the same (spec §14.9.6)."""
_MAC_KEY_BYTES: Final = 32
_MAX_INTEGER: Final = 2**53
_EVENTS: Final = "leaderboard/events"
_RESULTS: Final = "leaderboard/results"

_ID: Final = SUBMISSION_ID.pattern
_REVISION: Final = r"(?:\.r([2-9]|[1-9][0-9]+))?"
_EVENT_PATH: Final = re.compile(
    rf"{_EVENTS}/[0-9]{{4}}-[0-9]{{2}}/[0-9]+-[0-9a-f]{{12}}-[0-9]+(?:\.[0-9]+)?"
    rf"-(?:{'|'.join(OUTCOMES)})\.json"
)
_RESULT_PATH: Final = re.compile(rf"{_RESULTS}/({SUITE.pattern})/({_ID}){_REVISION}\.json")
_RESULT_NAME: Final = re.compile(rf"({_ID}){_REVISION}\.json")
_STEM: Final = re.compile(rf"({_ID}){_REVISION}")
_AMENDMENT_NAME: Final = re.compile(rf"([0-9]{{8}})-({_ID})\.json")

_TIME: Final = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_DATE: Final = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_HEX40: Final = re.compile(r"[0-9a-f]{40}")
_HEX64: Final = re.compile(r"[0-9a-f]{64}")
_REJECTED: Final = re.compile(r"E[1-4][0-9]{2}")
_DEFERRED: Final = re.compile(r"E50[1-4]")
_VERSION: Final = re.compile(r"[0-9]{4}\.[0-9]+-r[1-9][0-9]*")
_SOFTWARE: Final = re.compile(r"[0-9A-Za-z.+-]{1,40}")
_CELL: Final = re.compile(r"[A-Z][A-Z0-9]{0,7}")
_FILE: Final = re.compile(rf"{_CELL.pattern}-[OH][0-9]{{2}}\.(?:{'|'.join(TARGETS)})\.npy")
_HOST: Final = re.compile(r"[a-z0-9-]+(?:\.[a-z0-9-]+)+")
_ISSUE: Final = re.compile(r"https://github\.com/[A-Za-z0-9-]+/[A-Za-z0-9._-]+/issues/[1-9][0-9]*")

_EVENT_KEYS: Final = (
    "schema",
    "suite",
    "mode",
    "pull_request",
    "login",
    "user_id",
    "head_sha",
    "outcome",
    "codes",
    "submission_id",
    "result",
    "run_id",
    "run_attempt",
    "at",
)
_RECORD_KEYS: Final = (
    "schema",
    "suite",
    "kind",
    "revision",
    "supersedes",
    "submission",
    "submitter",
    "source",
    "scores",
    "sketch",
    "derived_auto",
    "scorer",
)
_SUBMISSION_KEYS: Final = (
    "suite",
    "submission_id",
    "method",
    "authors",
    "team",
    "description",
    "code_url",
    "paper_url",
    "track",
    "declarations",
    "licence",
    "packed_with",
)
_FLAGS: Final = (
    "uses_generator_code",
    "uses_other_worlds",
    "uses_open_truth",
    "uses_external_data",
    "per_task_manual_tuning",
)
_CELL_KEYS: Final = ("mean", "sd", "n_worlds", "n_floored")
_SCORER_KEYS: Final = (
    "rules",
    "insbench",
    "numpy",
    "python",
    "commit",
    "lock_sha256",
    "run_id",
    "run_attempt",
    "scored_at",
)
_QUOTA_KEYS: Final = (
    "scored_per_account",
    "scored_window_days",
    "scored_per_utc_day",
    "rejected_per_account",
    "rejected_window_days",
)
_RULES_KEYS: Final = (
    "schema",
    "suite",
    "rules",
    "licence",
    "quotas",
    "account_min_age_days",
    "stale_days",
    "max_candidates_per_sweep",
    "comment_max_chars",
    "link_hosts",
    "cells",
)
_AMENDMENT_KEYS: Final = (
    "schema",
    "result",
    "action",
    "track",
    "fields",
    "note",
    "issue",
    "by",
    "date",
)


class LedgerError(ValueError):
    """A file of the ledger, the rules or an amendment breaks a rule, or appending is refused."""


# --- text, time and canonical JSON -----------------------------------------------------


def show(value: object) -> str:
    """Return the printable form of a value taken from a submission or from GitHub.

    ``ascii(value)`` cut to 80 characters (77 and ``"..."``): the function of
    the same name of `insbench.suite._submission` (spec §14.7.4), repeated here
    because this module does not import insbench.

    Parameters
    ----------
    value : object
        The value.

    Returns
    -------
    str
        At most 80 printable ASCII characters.
    """
    text = ascii(value)
    return text if len(text) <= 80 else text[:77] + "..."


def time_text(moment: datetime) -> str:
    """Return a time as the ledger writes it: UTC to the second, ``YYYY-MM-DDTHH:MM:SSZ``.

    Parameters
    ----------
    moment : datetime
        An aware time; a fraction of a second is dropped.

    Returns
    -------
    str
        The text.

    Raises
    ------
    ValueError
        If `moment` has no time zone.
    """
    return _utc(moment).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_time(text: str) -> datetime:
    """Return the time of a text of `time_text`.

    Parameters
    ----------
    text : str
        ``YYYY-MM-DDTHH:MM:SSZ``.

    Returns
    -------
    datetime
        The aware time in UTC.

    Raises
    ------
    ValueError
        If the text has another form or names no time.
    """
    if not isinstance(text, str) or _TIME.fullmatch(text) is None:
        raise ValueError("a time must have the form YYYY-MM-DDTHH:MM:SSZ")
    return datetime.fromisoformat(text)


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        raise ValueError("a time must have a time zone")
    return moment.astimezone(UTC).replace(microsecond=0)


def canonical_json(value: object) -> bytes:
    """Return the canonical JSON of a value (spec §14.9.3), as ASCII bytes without a newline.

    Parameters
    ----------
    value : JSON value
        Dicts with string keys, lists, strings, finite numbers, booleans, None.

    Returns
    -------
    bytes
        Sorted keys, compact separators, ASCII escapes.

    Examples
    --------
    >>> canonical_json({"b": [1, 2.5], "a": None})
    b'{"a":null,"b":[1,2.5]}'
    """
    text = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    return text.encode("ascii")


def file_bytes(document: Mapping[str, Any]) -> bytes:
    """Return the content of a ledger, rules or amendment file: canonical JSON and a newline.

    Parameters
    ----------
    document : Mapping
        The JSON object.

    Returns
    -------
    bytes
        The bytes of the file.
    """
    return canonical_json(document) + b"\n"


def parse_document(data: bytes) -> dict[str, Any]:
    """Return the JSON object of a file written by `file_bytes`.

    Only the canonical form is accepted, so a duplicate key, ``NaN``, another
    spacing or a missing newline is refused.

    Parameters
    ----------
    data : bytes
        The content of the file.

    Returns
    -------
    dict
        The document.

    Raises
    ------
    LedgerError
        If the bytes are not canonical JSON of an object and one newline. The
        text holds nothing of the file.
    """
    document: Any = None
    with contextlib.suppress(ValueError, RecursionError):
        document = json.loads(data)
        if isinstance(document, dict) and file_bytes(document) == data:
            return document
    raise LedgerError("not a JSON object in canonical form with one newline at the end")


# --- checks of JSON values -------------------------------------------------------------


def _need(condition: bool, what: str) -> None:
    if not condition:
        raise LedgerError(what)


def _keys(value: object, keys: Collection[str], where: str) -> dict[str, Any]:
    """Return `value` if it is an object with exactly these keys."""
    if not isinstance(value, dict):
        raise LedgerError(f"{where} must be an object")
    for key in keys:
        _need(key in value, f"{where} has no key {key}")
    for key in value:
        _need(key in keys, f"{where} has the unknown key {show(key)}")
    return value


def _integer(value: object, where: str, low: int = 1) -> int:
    if type(value) is not int or not low <= value < _MAX_INTEGER:
        raise LedgerError(f"{where} must be an integer of at least {low}")
    return value


def _number(value: object, where: str) -> float:
    if type(value) is not float or not math.isfinite(value) or str(value) == "-0.0":
        raise LedgerError(f"{where} must be a finite number with a decimal point")
    return value


def _matching(value: object, pattern: re.Pattern[str], where: str, what: str) -> str:
    if not isinstance(value, str) or pattern.fullmatch(value) is None:
        raise LedgerError(f"{where} must be {what}")
    return value


def _text(value: object, where: str, low: int, high: int) -> str:
    if not isinstance(value, str) or not low <= len(value) <= high:
        raise LedgerError(f"{where} must be a string of {low}-{high} characters")
    return value


def _one_of(value: object, choices: Collection[str], where: str) -> str:
    if not isinstance(value, str) or value not in choices:
        raise LedgerError(f"{where} must be one of {', '.join(choices)}")
    return value


def _time(value: object, where: str) -> datetime:
    with contextlib.suppress(ValueError):
        if isinstance(value, str):
            return parse_time(value)
    raise LedgerError(f"{where} must be a time YYYY-MM-DDTHH:MM:SSZ")


def _schema(document: Mapping[str, Any], where: str) -> None:
    _need(type(document["schema"]) is int and document["schema"] == 1, f"{where}.schema must be 1")


def _suite(value: object, where: str) -> str:
    return _matching(value, SUITE, where, "a suite name")


def _submission_id(value: object, where: str) -> str:
    return _matching(value, SUBMISSION_ID, where, "a submission id")


# --- events ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Event:
    """One event of the ledger (spec §14.9.3): what a run decided about a head commit.

    The constructor checks every rule of the schema and raises `LedgerError`.
    A ``scored`` or ``void`` event is made from its reservation with
    `dataclasses.replace`, so that it keeps the run and the attempt.

    Attributes
    ----------
    suite : str
        The suite; quotas and states never cross suites.
    mode : str
        One of `MODES`; mode ``rescore`` reserves nothing.
    pull_request : int
        The number of the pull request.
    login, user_id : str, int
        Its author as GitHub reports it; the id is the identity.
    head_sha : str
        The head commit, 40 lower-case hexadecimal digits.
    outcome : str
        One of `OUTCOMES`.
    codes : tuple of str
        The error codes in check order: at least one of E1xx-E4xx for
        ``rejected``, exactly one of E501-E504 for ``deferred``, ``("E900",)``
        for ``void``, none otherwise.
    submission_id : str or None
        None when unknown (E105, E402, E499), which only ``rejected`` and
        ``deferred`` allow.
    result : str or None
        The result file stem (`result_stem`) for ``scored``, else None.
    run_id, run_attempt : int
        The run of the workflow.
    at : datetime
        An aware time; kept in UTC to the second.
    """

    suite: str
    mode: str
    pull_request: int
    login: str
    user_id: int
    head_sha: str
    outcome: str
    codes: tuple[str, ...]
    submission_id: str | None
    result: str | None
    run_id: int
    run_attempt: int
    at: datetime

    def __post_init__(self) -> None:
        _suite(self.suite, "event.suite")
        _one_of(self.mode, MODES, "event.mode")
        _integer(self.pull_request, "event.pull_request")
        _text(self.login, "event.login", 1, 100)
        _integer(self.user_id, "event.user_id")
        _matching(self.head_sha, _HEX40, "event.head_sha", "40 lower-case hexadecimal digits")
        _one_of(self.outcome, OUTCOMES, "event.outcome")
        _integer(self.run_id, "event.run_id")
        _integer(self.run_attempt, "event.run_attempt")
        if self.submission_id is not None:
            _submission_id(self.submission_id, "event.submission_id")
        else:
            _need(
                self.outcome in ("rejected", "deferred"),
                f"event.submission_id must be set for the outcome {self.outcome}",
            )
        self._check_codes()
        if self.outcome == "scored":
            match = _STEM.fullmatch(self.result) if isinstance(self.result, str) else None
            _need(
                match is not None and match[1] == self.submission_id,
                "event.result must be the stem of a result file of event.submission_id",
            )
        else:
            _need(self.result is None, "event.result must be null unless the outcome is scored")
        _need(
            not (self.outcome == "reserved" and self.mode == "rescore"),
            "an event of mode rescore reserves nothing",
        )
        if not isinstance(self.at, datetime) or self.at.tzinfo is None:
            raise LedgerError("event.at must be a time with a time zone")
        object.__setattr__(self, "at", _utc(self.at))

    def _check_codes(self) -> None:
        codes = self.codes
        _need(
            isinstance(codes, tuple) and all(isinstance(code, str) for code in codes),
            "event.codes must be a list of error codes",
        )
        if self.outcome == "rejected":
            ok = bool(codes) and all(_REJECTED.fullmatch(code) for code in codes)
        elif self.outcome == "deferred":
            ok = len(codes) == 1 and _DEFERRED.fullmatch(codes[0]) is not None
        else:
            ok = codes == (("E900",) if self.outcome == "void" else ())
        _need(ok, f"event.codes does not fit the outcome {self.outcome}")

    @classmethod
    def from_json(cls, document: object) -> "Event":
        """Return the event of a parsed event file.

        Parameters
        ----------
        document : object
            The JSON object.

        Returns
        -------
        Event
            The event.

        Raises
        ------
        LedgerError
            If the document breaks the schema.
        """
        values = _keys(document, _EVENT_KEYS, "event")
        _schema(values, "event")
        codes = values["codes"]
        _need(isinstance(codes, list), "event.codes must be a list of error codes")
        fields = {key: values[key] for key in _EVENT_KEYS if key not in ("schema", "codes", "at")}
        return cls(**fields, codes=tuple(codes), at=_time(values["at"], "event.at"))

    def to_json(self) -> dict[str, Any]:
        """Return the JSON object of the event file.

        Returns
        -------
        dict
            A new dict with the keys of the schema.
        """
        document: dict[str, Any] = {"schema": 1}
        document.update({key: getattr(self, key) for key in _EVENT_KEYS if key != "schema"})
        document["codes"] = list(self.codes)
        document["at"] = time_text(self.at)
        return document

    @property
    def attempt(self) -> tuple[int, str, int, int]:
        """What ties a ``scored`` or ``void`` event to its reservation.

        The pull request, the head commit, the run and its attempt.
        """
        return self.pull_request, self.head_sha, self.run_id, self.run_attempt


def event_file(event: Event) -> tuple[str, bytes]:
    """Return the path in the ledger and the content of an event.

    Parameters
    ----------
    event : Event
        The event.

    Returns
    -------
    path : str
        ``leaderboard/events/<YYYY-MM>/<pr>-<sha12>-<run_id>-<outcome>.json``;
        from the second attempt of a run on, ``<run_id>.<run_attempt>``, so
        that a run that is started again finds a free name.
    content : bytes
        The bytes of the file.
    """
    run = f"{event.run_id}" if event.run_attempt == 1 else f"{event.run_id}.{event.run_attempt}"
    name = f"{event.pull_request}-{event.head_sha[:12]}-{run}-{event.outcome}.json"
    return f"{_EVENTS}/{event.at:%Y-%m}/{name}", file_bytes(event.to_json())


def _event_order(event: Event) -> tuple[datetime, int, int, bool, int, str]:
    """Return the sort key: by time, and in one second a reservation before its outcome."""
    return (
        event.at,
        event.run_id,
        event.run_attempt,
        event.outcome != "reserved",
        event.pull_request,
        event.head_sha,
    )


def read_events(ledger: Path, suite: str) -> list[Event]:
    """Return the events of one suite, oldest first.

    Parameters
    ----------
    ledger : Path
        The checkout of the ledger branch; a missing directory is an empty
        ledger.
    suite : str
        The suite; events of other suites are left out.

    Returns
    -------
    list of Event
        In the order of ``at``; within a second a reservation comes before
        what became of it.

    Raises
    ------
    LedgerError
        If an entry is not an event file of the layout, or an event of the
        suite breaks the schema or has another path than its content says.
    """
    _suite(suite, "suite")
    root = Path(ledger) / _EVENTS
    events = []
    for month in _listing(root):
        _need(month.is_dir(), f"{_EVENTS}/{show(month.name)} is not a directory")
        for file in _listing(month):
            path = f"{_EVENTS}/{month.name}/{file.name}"
            _need(_EVENT_PATH.fullmatch(path) is not None, f"{show(path)} is not an event file")
            with _naming(path):
                document = parse_document(_read(file))
                other = document.get("suite")
                if isinstance(other, str) and SUITE.fullmatch(other) and other != suite:
                    continue
                event = Event.from_json(document)
                _need(event_file(event)[0] == path, "the path is not that of its content")
            events.append(event)
    return sorted(events, key=_event_order)


def last_event(events: Iterable[Event], pull_request: int) -> Event | None:
    """Return the newest event of a pull request, whatever its head commit.

    Parameters
    ----------
    events : iterable of Event
        The events of one suite, oldest first (`read_events`).
    pull_request : int
        The number of the pull request.

    Returns
    -------
    Event or None
        None if the pull request has no event.
    """
    found = [event for event in events if event.pull_request == pull_request]
    return found[-1] if found else None


def has_terminal_event(events: Iterable[Event], pull_request: int, head_sha: str) -> bool:
    """Return whether a head commit was rejected or scored: it is never decided again.

    Parameters
    ----------
    events : iterable of Event
        The events of one suite.
    pull_request : int
        The number of the pull request.
    head_sha : str
        Its head commit.

    Returns
    -------
    bool
        True if a ``rejected`` or ``scored`` event exists for the pair.
    """
    return any(
        event.outcome in ("rejected", "scored")
        for event in events
        if event.pull_request == pull_request and event.head_sha == head_sha
    )


def has_deferral(events: Iterable[Event], pull_request: int, head_sha: str, code: str) -> bool:
    """Return whether a head commit was already deferred with a code.

    The bot comments on a deferral once per head commit and code.

    Parameters
    ----------
    events : iterable of Event
        The events of one suite.
    pull_request : int
        The number of the pull request.
    head_sha : str
        Its head commit.
    code : str
        ``"E501"`` to ``"E504"``.

    Returns
    -------
    bool
        True if such a ``deferred`` event exists.
    """
    return any(
        event.outcome == "deferred" and code in event.codes
        for event in events
        if event.pull_request == pull_request and event.head_sha == head_sha
    )


def check_proof(events: Iterable[Event], pull_request: int, head_sha: str) -> Event | None:
    """Return the first event that shows that a head commit had passed E504 (check).

    Mode ``sweep`` counts E501 and E502, and reserves a slot, only for a head
    commit for which it has found a completed check run of the author. GitHub
    deletes the run after 90 days; the event stays and stands in for it (spec
    §14.9.2). The other events show nothing of the kind: E503 is decided before
    E504, E504 says that a condition does not hold, and the modes ``reference``
    and ``rescore`` ask for no run.

    Parameters
    ----------
    events : iterable of Event
        The events of one suite, oldest first (`read_events`).
    pull_request : int
        The number of the pull request. Another pull request with the same
        head commit has to pass E504 itself.
    head_sha : str
        Its head commit.

    Returns
    -------
    Event or None
        The first event of mode ``sweep`` for the pair that is ``reserved``,
        ``void`` or ``deferred`` with E501 or E502; None if there is none.
    """
    return next(
        (
            event
            for event in events
            if (event.pull_request, event.head_sha) == (pull_request, head_sha)
            and event.mode == "sweep"
            and (event.outcome in ("reserved", "void") or event.codes in (("E501",), ("E502",)))
        ),
        None,
    )


def pending_reservations(events: Iterable[Event]) -> list[Event]:
    """Return the reservations that no later event completed or cancelled.

    A ``void`` event cancels the reservation of the same attempt; a ``scored``
    event completes every reservation of its head commit, because a maintainer
    completes a lost one with another run (mode ``rescore``).

    Parameters
    ----------
    events : iterable of Event
        The events of one suite.

    Returns
    -------
    list of Event
        The ``reserved`` events, in the order given. Their submission ids are
        taken (E404) although no result exists yet.
    """
    known = list(events)
    void = {event.attempt for event in known if event.outcome == "void"}
    scored = {(event.pull_request, event.head_sha) for event in known if event.outcome == "scored"}
    return [
        event
        for event in known
        if event.outcome == "reserved"
        and event.attempt not in void
        and (event.pull_request, event.head_sha) not in scored
    ]


# --- result records --------------------------------------------------------------------


def check_result(record: object, *, signed: bool = True) -> dict[str, Any]:
    """Check a result record against its schema (spec §14.9.4).

    The key sets are exact, so nothing but the published fields of §14.8.2 can
    enter ``scores``: no per-world hidden value, no truth, no seed.

    Parameters
    ----------
    record : object
        The JSON object.
    signed : bool, default True
        Whether the record holds its ``mac``.

    Returns
    -------
    dict
        The record itself.

    Raises
    ------
    LedgerError
        For the first rule that is broken.
    """
    keys = (*_RECORD_KEYS, "mac") if signed else _RECORD_KEYS
    values = _keys(record, keys, "record")
    _schema(values, "record")
    suite = _suite(values["suite"], "record.suite")
    kind = _one_of(values["kind"], ("submission", "reference"), "record.kind")
    revision = _integer(values["revision"], "record.revision")
    supersedes = values["supersedes"]
    _need(
        supersedes is None
        if revision == 1
        else type(supersedes) is int and supersedes == revision - 1,
        "record.supersedes must be null in revision 1 and the previous revision after it",
    )
    _check_metadata(values["submission"], suite, kind)
    submitter = _keys(values["submitter"], ("login", "id"), "record.submitter")
    _text(submitter["login"], "record.submitter.login", 1, 100)
    _integer(submitter["id"], "record.submitter.id")
    source = _keys(
        values["source"], ("pull_request", "head_sha", "files_sha256", "n_files"), "record.source"
    )
    _integer(source["pull_request"], "record.source.pull_request")
    _digits(source["head_sha"], _HEX40, "record.source.head_sha")
    _digits(source["files_sha256"], _HEX64, "record.source.files_sha256")
    n_files = _integer(source["n_files"], "record.source.n_files")
    _check_scores(values["scores"])
    _check_sketches(values["sketch"], n_files)
    _check_derived(values["derived_auto"], n_files)
    scorer = _keys(values["scorer"], _SCORER_KEYS, "record.scorer")
    _matching(scorer["rules"], _VERSION, "record.scorer.rules", "a rules version")
    for name in ("insbench", "numpy", "python"):
        _matching(scorer[name], _SOFTWARE, f"record.scorer.{name}", "a version")
    _digits(scorer["commit"], _HEX40, "record.scorer.commit")
    _digits(scorer["lock_sha256"], _HEX64, "record.scorer.lock_sha256")
    _integer(scorer["run_id"], "record.scorer.run_id")
    _integer(scorer["run_attempt"], "record.scorer.run_attempt")
    _time(scorer["scored_at"], "record.scorer.scored_at")
    if signed:
        _digits(values["mac"], _HEX64, "record.mac")
    return values


def _digits(value: object, pattern: re.Pattern[str], where: str) -> str:
    size = 40 if pattern is _HEX40 else 64
    return _matching(value, pattern, where, f"{size} lower-case hexadecimal digits")


def _ids(value: object, where: str) -> list[str]:
    if not isinstance(value, list):
        raise LedgerError(f"{where} must be a list of submission ids")
    ids = [_submission_id(item, f"{where} items") for item in value]
    _need(len(set(ids)) == len(ids), f"{where} must not repeat an id")
    return ids


def _check_derived(value: object, n_files: int) -> None:
    where = "record.derived_auto"
    if not isinstance(value, list):
        raise LedgerError(f"{where} must be a list")
    ids = []
    for item in value:
        entry = _keys(item, ("submission_id", "files"), f"{where} items")
        ids.append(_submission_id(entry["submission_id"], f"{where} items.submission_id"))
        files = _integer(entry["files"], f"{where} items.files")
        _need(files <= n_files, f"{where} items.files exceeds record.source.n_files")
    _need(ids == sorted(set(ids)), f"{where} must be sorted by submission_id, each once")


def _check_metadata(value: object, suite: str, kind: str) -> None:
    where = "record.submission"
    values = _keys(value, _SUBMISSION_KEYS, where)
    _need(values["suite"] == suite, f"{where}.suite must be record.suite")
    _submission_id(values["submission_id"], f"{where}.submission_id")
    _text(values["method"], f"{where}.method", 3, 80)
    authors = values["authors"]
    _need(isinstance(authors, list) and 1 <= len(authors) <= 20, f"{where}.authors must be a list")
    for author in authors:
        _text(author, f"{where}.authors items", 1, 80)
    for name, longest in (("team", 80), ("code_url", 200), ("paper_url", 200)):
        if values[name] is not None:
            _text(values[name], f"{where}.{name}", 0, longest)
    _text(values["description"], f"{where}.description", 0, 1000)
    track = _one_of(values["track"], ("blind", "open", "reference"), f"{where}.track")
    _need(
        track != "reference" or kind == "reference",
        f"{where}.track is reference in a record of kind submission",
    )
    declarations = _keys(values["declarations"], (*_FLAGS, "derived_from"), f"{where}.declarations")
    for name in _FLAGS:
        _need(type(declarations[name]) is bool, f"{where}.declarations.{name} must be a boolean")
    _ids(declarations["derived_from"], f"{where}.declarations.derived_from")
    _need(values["licence"] == LICENCE, f"{where}.licence must be {LICENCE}")
    _matching(values["packed_with"], _SOFTWARE, f"{where}.packed_with", "a version")


def _check_scores(value: object) -> None:
    scores = _keys(value, ("hidden", "open"), "record.scores")
    entered: dict[str, set[tuple[str, str]]] = {}
    for part in ("hidden", "open"):
        entered[part] = set()
        targets = scores[part]
        _need(isinstance(targets, dict), f"record.scores.{part} must be an object")
        for target, cells in targets.items():
            _one_of(target, TARGETS, f"the keys of record.scores.{part}")
            _need(isinstance(cells, dict) and bool(cells), f"record.scores.{part} lacks a cell")
            for label, cell in cells.items():
                _matching(label, _CELL, f"the cells of record.scores.{part}", "cell labels")
                _check_cell(cell, label, part)
                entered[part].add((target, label))
    _need(bool(entered["hidden"]), "record.scores.hidden must hold a cell")
    _need(
        entered["open"] <= entered["hidden"],
        "record.scores.open holds a cell that record.scores.hidden lacks",
    )


def _check_cell(value: object, label: str, part: str) -> None:
    where = f"a cell of record.scores.{part}"
    cell = _keys(value, _CELL_KEYS if part == "hidden" else (*_CELL_KEYS, "per_world"), where)
    _need(_number(cell["mean"], f"the mean of {where}") <= 1.0, f"the mean of {where} exceeds 1")
    _need(_number(cell["sd"], f"the sd of {where}") >= 0.0, f"the sd of {where} is negative")
    n_worlds = _integer(cell["n_worlds"], f"n_worlds of {where}")
    n_floored = _integer(cell["n_floored"], f"n_floored of {where}", low=0)
    _need(n_floored <= n_worlds, f"n_floored of {where} exceeds n_worlds")
    if part == "open":
        worlds = cell["per_world"]
        _need(
            isinstance(worlds, dict) and len(worlds) == n_worlds,
            f"per_world of {where} must hold n_worlds Scores",
        )
        for task, score in worlds.items():
            _need(
                re.fullmatch(rf"{label}-O[0-9]{{2}}", task) is not None,
                f"per_world of {where} must be keyed by its open tasks",
            )
            _need(_number(score, f"per_world of {where}") <= 1.0, f"a Score of {where} exceeds 1")


def _check_sketches(value: object, n_files: int) -> None:
    if not isinstance(value, dict) or len(value) != n_files:
        raise LedgerError("record.sketch must hold one sketch for each of the n_files files")
    for name, item in value.items():
        _matching(name, _FILE, "the keys of record.sketch", "<task>.<target>.npy names")
        entry = _keys(item, ("mean_log", "values"), "a sketch")
        _number(entry["mean_log"], "mean_log of a sketch")
        values = entry["values"]
        _need(
            isinstance(values, list) and 1 <= len(values) <= SKETCH_SIZE,
            f"the values of a sketch must be a list of 1-{SKETCH_SIZE} numbers",
        )
        for number in values:
            _need(_number(number, "a value of a sketch") > 0.0, "a value of a sketch must be > 0")


@dataclass(frozen=True, eq=False, repr=False)
class Result:
    """A checked result record of the ledger (spec §14.9.4).

    Attributes
    ----------
    record : Mapping[str, Any]
        The record as the file holds it, ``mac`` included; treat it as
        read-only.
    """

    record: Mapping[str, Any]

    def __repr__(self) -> str:
        return f"Result({self.suite}/{self.stem})"

    @property
    def suite(self) -> str:
        """The suite."""
        return str(self.record["suite"])

    @property
    def submission_id(self) -> str:
        """The submission id."""
        return str(self.record["submission"]["submission_id"])

    @property
    def revision(self) -> int:
        """The revision, from 1."""
        return int(self.record["revision"])

    @property
    def stem(self) -> str:
        """The file name without ``.json``."""
        return result_stem(self.submission_id, self.revision)

    @property
    def user_id(self) -> int:
        """The account that opened the pull request."""
        return int(self.record["submitter"]["id"])

    @property
    def files_sha256(self) -> str:
        """The digest of the prediction files (E405)."""
        return str(self.record["source"]["files_sha256"])

    @property
    def scored_at(self) -> datetime:
        """When the record was made, in UTC."""
        return parse_time(self.record["scorer"]["scored_at"])

    @property
    def sketches(self) -> Mapping[str, Mapping[str, Any]]:
        """File name -> sketch (`sketch`)."""
        sketches: Mapping[str, Mapping[str, Any]] = self.record["sketch"]
        return sketches


def result_stem(submission_id: str, revision: int = 1) -> str:
    """Return the name of a result file without ``.json``.

    Parameters
    ----------
    submission_id : str
        The submission id.
    revision : int, default 1
        The revision.

    Returns
    -------
    str
        ``<submission_id>``, or ``<submission_id>.r<K>`` for a revision K >= 2.

    Examples
    --------
    >>> result_stem("ridge-glm-v2"), result_stem("ridge-glm-v2", 2)
    ('ridge-glm-v2', 'ridge-glm-v2.r2')
    """
    _submission_id(submission_id, "the submission id")
    _integer(revision, "the revision")
    return submission_id if revision == 1 else f"{submission_id}.r{revision}"


def result_file(record: object) -> tuple[str, bytes]:
    """Return the path in the ledger and the content of a signed result record.

    Parameters
    ----------
    record : object
        A record with its ``mac`` (`sign_result`).

    Returns
    -------
    path : str
        ``leaderboard/results/<suite>/<submission_id>[.r<K>].json``.
    content : bytes
        The bytes of the file.

    Raises
    ------
    LedgerError
        If the record breaks the schema.
    """
    result = Result(check_result(record))
    return f"{_RESULTS}/{result.suite}/{result.stem}.json", file_bytes(dict(result.record))


def results_directory(ledger: Path, suite: str) -> Path:
    """Return the directory of the result files of a suite.

    Parameters
    ----------
    ledger : Path
        The checkout of the ledger branch.
    suite : str
        The suite.

    Returns
    -------
    Path
        ``<ledger>/leaderboard/results/<suite>``; it may not exist.
    """
    return Path(ledger) / _RESULTS / _suite(suite, "suite")


def latest_revisions(directory: Path) -> dict[str, int]:
    """Return the highest revision of every submission, from the file names alone.

    Parameters
    ----------
    directory : Path
        The result files of one suite (`results_directory`); a missing
        directory has none.

    Returns
    -------
    dict
        Submission id -> highest revision, sorted by id.

    Raises
    ------
    LedgerError
        If an entry is not a result file or a revision is missing: files of
        the ledger are never deleted, so the revisions of a submission are
        1, 2, ..., K.
    """
    found: dict[str, list[int]] = {}
    for file in _listing(Path(directory)):
        match = _RESULT_NAME.fullmatch(file.name)
        if match is None:
            raise LedgerError(f"{show(file.name)} is not a result file")
        found.setdefault(match[1], []).append(int(match[2] or 1))
    for submission_id, revisions in found.items():
        _need(
            sorted(revisions) == list(range(1, len(revisions) + 1)),
            f"{submission_id} lacks a revision",
        )
    return {submission_id: len(found[submission_id]) for submission_id in sorted(found)}


def iter_results(directory: Path, suite: str, *, latest: bool = False) -> Iterator[Result]:
    """Yield the checked results of one suite, one file at a time.

    A record with every sketch takes about 0.5 MB, so the records are read
    while they are used and not kept.

    Parameters
    ----------
    directory : Path
        The result files of the suite (`results_directory`); a missing
        directory has none.
    suite : str
        The suite that every record must name.
    latest : bool, default False
        Whether to yield only the highest revision of each submission.

    Yields
    ------
    Result
        By submission id, then by revision.

    Raises
    ------
    LedgerError
        If an entry is not a result file of the suite, or breaks the schema.
    """
    for submission_id, last in latest_revisions(directory).items():
        for revision in (last,) if latest else range(1, last + 1):
            name = f"{result_stem(submission_id, revision)}.json"
            with _naming(name):
                result = Result(check_result(parse_document(_read(Path(directory) / name))))
                _need(result.suite == suite, "the record is of another suite")
                _need(f"{result.stem}.json" == name, "the name is not that of its content")
            yield result


# --- the MAC ---------------------------------------------------------------------------


def _mac(record: Mapping[str, Any], key: bytes) -> str:
    if not isinstance(key, bytes):
        raise TypeError("the ledger key must be bytes")
    if len(key) != _MAC_KEY_BYTES:
        raise ValueError(f"the ledger key must be {_MAC_KEY_BYTES} bytes long")
    unsigned = {name: value for name, value in record.items() if name != "mac"}
    return hmac.digest(key, canonical_json(unsigned), "sha256").hex()


def sign_result(record: object, key: bytes) -> dict[str, Any]:
    """Return a copy of a result record with its ``mac``.

    Parameters
    ----------
    record : object
        The record without ``mac``.
    key : bytes
        The ledger key of the suite, 32 bytes (`insbench.suite._keys.ledger_key`).

    Returns
    -------
    dict
        The record and ``mac``: the lower-case hex of HMAC-SHA-256 of the
        canonical JSON of the record without ``mac``.

    Raises
    ------
    LedgerError
        If the record breaks the schema or holds a ``mac`` already.
    TypeError, ValueError
        If the key is not 32 bytes; the text does not show it.
    """
    values = check_result(record, signed=False)
    return {**values, "mac": _mac(values, key)}


def verify_ledger(ledger: Path, suite: str, key: bytes) -> None:
    """Check every result record of a suite: schema, file name, revisions and MAC.

    Records of other suites are not read, and events carry no MAC (spec
    §14.9.3).

    Parameters
    ----------
    ledger : Path
        The checkout of the ledger branch.
    suite : str
        The suite.
    key : bytes
        Its ledger key, 32 bytes.

    Raises
    ------
    LedgerError
        ``"ledger verification failed"`` for any failure, without the file,
        the reason or a value.
    TypeError, ValueError
        If the key is not 32 bytes; the text does not show it.
    """
    _mac({}, key)  # a wrong key is the caller's mistake, not a damaged ledger
    failed = False
    try:
        for result in iter_results(results_directory(ledger, suite), suite):
            if not hmac.compare_digest(_mac(result.record, key), result.record["mac"]):
                failed = True
    except (LedgerError, OSError):
        failed = True
    if failed:  # raised out here, so that no exception with a detail is attached
        raise LedgerError(VERIFICATION_FAILED)


# --- the rules file --------------------------------------------------------------------


@dataclass(frozen=True)
class Scoring:
    """The scoring constants of a rules version (spec §14.8.2, §14.8.6).

    The fields are those of `insbench.suite.Rules` but its version. A field
    that the pinned insbench of a scoring environment does not know stops the
    scoring run.
    """

    floor: float
    """Every world Score below it counts as the floor in a cell mean."""
    hidden_decimals: int
    """Decimals of the published mean and spread of a hidden cell."""
    open_decimals: int
    """Decimals of the published numbers of an open cell."""
    pure_premium_power: float
    """The Tweedie power of the pure premium."""


SCORING: Final[Mapping[str, Scoring]] = MappingProxyType(
    {"2027.1-r1": Scoring(0.0, hidden_decimals=2, open_decimals=4, pure_premium_power=1.5)}
)
"""Rules version -> its scoring constants; what the leaderboard scores with.

The scoring environment of a suite pins a released insbench, which knows only the versions of
its day, so a later version is entered here (spec §14.8.6). An entry is never changed or
removed: results of the ledger name it. A test keeps the versions that insbench knows too equal
to `insbench.suite._scoring.RULES`.
"""

KNOWN_RULES: Final = tuple(SCORING)
"""The rules versions that a rules file may name."""


def scoring_of(version: str) -> Scoring:
    """Return the scoring constants of a rules version.

    Parameters
    ----------
    version : str
        The version, as a rules file or a result record names it.

    Returns
    -------
    Scoring
        Its constants.

    Raises
    ------
    LedgerError
        If `SCORING` does not hold the version.
    """
    return SCORING[_one_of(version, SCORING, "the rules version")]


@dataclass(frozen=True)
class Quotas:
    """The limits of the accounts (spec §14.8.5)."""

    scored_per_account: int
    scored_window_days: int
    scored_per_utc_day: int
    rejected_per_account: int
    rejected_window_days: int


@dataclass(frozen=True)
class RulesFile:
    """The rules file of a suite, ``leaderboard/rules/<suite>.json`` (spec §14.8.5).

    Attributes
    ----------
    suite, rules, licence : str
        The suite, its rules version (one of `KNOWN_RULES`) and `LICENCE`.
    quotas : Quotas
        The limits of E501-E503.
    account_min_age_days : int
        The age of an account that needs no label (E504).
    stale_days : int
        After this many days a rejected or waiting pull request is closed.
    max_candidates_per_sweep : int
        The most pull requests of one run.
    comment_max_chars : int
        The length of a comment of the bot.
    link_hosts : tuple of str
        The hosts to which the site links.
    family_informative : Mapping[str, bool or None]
        Cell label -> the mark of spec §14.3.6; None until it is set.
    """

    suite: str
    rules: str
    licence: str
    quotas: Quotas
    account_min_age_days: int
    stale_days: int
    max_candidates_per_sweep: int
    comment_max_chars: int
    link_hosts: tuple[str, ...]
    family_informative: Mapping[str, bool | None]

    @classmethod
    def from_json(cls, document: object) -> "RulesFile":
        """Return the rules of a parsed rules file.

        Parameters
        ----------
        document : object
            The JSON object.

        Returns
        -------
        RulesFile
            The rules.

        Raises
        ------
        LedgerError
            If the document breaks the schema or names an unknown rules
            version.
        """
        values = _keys(document, _RULES_KEYS, "rules file")
        _schema(values, "rules file")
        limits = _keys(values["quotas"], _QUOTA_KEYS, "quotas")
        hosts = values["link_hosts"]
        _need(
            isinstance(hosts, list)
            and all(isinstance(host, str) and _HOST.fullmatch(host) for host in hosts)
            and hosts == sorted(set(hosts)),
            "link_hosts must be a sorted list of host names",
        )
        cells = values["cells"]
        _need(isinstance(cells, dict) and bool(cells), "cells must be an object with a cell")
        marks: dict[str, bool | None] = {}
        for label, cell in cells.items():
            _matching(label, _CELL, "the keys of cells", "cell labels")
            mark = _keys(cell, ("family_informative",), "a cell")["family_informative"]
            _need(
                mark is None or type(mark) is bool, "family_informative must be a boolean or null"
            )
            marks[label] = mark
        longest = _integer(values["comment_max_chars"], "comment_max_chars", low=1000)
        _need(longest <= 65536, "comment_max_chars must be at most 65536")
        return cls(
            suite=_suite(values["suite"], "suite"),
            rules=_one_of(values["rules"], KNOWN_RULES, "rules"),
            licence=_one_of(values["licence"], (LICENCE,), "licence"),
            quotas=Quotas(**{name: _integer(limits[name], name) for name in _QUOTA_KEYS}),
            account_min_age_days=_integer(
                values["account_min_age_days"], "account_min_age_days", low=0
            ),
            stale_days=_integer(values["stale_days"], "stale_days"),
            max_candidates_per_sweep=_integer(
                values["max_candidates_per_sweep"], "max_candidates_per_sweep"
            ),
            comment_max_chars=longest,
            link_hosts=tuple(hosts),
            family_informative=MappingProxyType(marks),
        )


def read_rules(directory: Path, suite: str) -> RulesFile:
    """Read the rules file of a suite.

    Parameters
    ----------
    directory : Path
        ``leaderboard/rules`` of ``main``.
    suite : str
        The suite.

    Returns
    -------
    RulesFile
        The rules.

    Raises
    ------
    LedgerError
        If the file is missing, not canonical JSON, breaks the schema or names
        another suite; the text names the file.
    """
    name = f"{_suite(suite, 'suite')}.json"
    with _naming(name):
        rules = RulesFile.from_json(parse_document(_read_main(Path(directory) / name)))
        _need(rules.suite == suite, "the file names another suite")
    return rules


# --- amendments ------------------------------------------------------------------------


@dataclass(frozen=True)
class Amendment:
    """A correction of a result that leaves its record as it is (spec §14.9.5).

    Attributes
    ----------
    name : str
        The file name, ``<YYYYMMDD>-<submission_id>.json``.
    suite, submission_id : str
        The result that is amended.
    action : str
        One of `ACTIONS`.
    track : str or None
        The new track, ``"blind"`` or ``"open"``, for ``retrack``.
    fields : tuple of str
        What ``redact`` hides, of `REDACTABLE`.
    note : str
        The public note, 1 to 500 characters; one of `WITHDRAWALS` for
        ``withdraw``.
    issue : str
        The URL of the public issue.
    by : str
        The login of the maintainer.
    date : date
        The day, equal to that of the file name.
    """

    name: str
    suite: str
    submission_id: str
    action: str
    track: str | None
    fields: tuple[str, ...]
    note: str
    issue: str
    by: str
    date: date

    @classmethod
    def from_json(cls, name: str, document: object) -> "Amendment":
        """Return the amendment of a parsed file.

        Parameters
        ----------
        name : str
            The file name.
        document : object
            The JSON object.

        Returns
        -------
        Amendment
            The amendment.

        Raises
        ------
        LedgerError
            If the document breaks the schema or does not fit the file name.
        """
        values = _keys(document, _AMENDMENT_KEYS, "amendment")
        _schema(values, "amendment")
        suite, _, submission_id = str(values["result"]).partition("/")
        _need(
            isinstance(values["result"], str)
            and SUITE.fullmatch(suite) is not None
            and SUBMISSION_ID.fullmatch(submission_id) is not None,
            "result must be <suite>/<submission_id>",
        )
        action = _one_of(values["action"], ACTIONS, "action")
        track = values["track"]
        if action == "retrack":
            track = _one_of(track, ("blind", "open"), "track")
        else:
            _need(track is None, f"track must be null for the action {action}")
        fields = values["fields"]
        _need(isinstance(fields, list), "fields must be a list")
        for field in fields:
            _one_of(field, REDACTABLE, "the items of fields")
        _need(len(set(fields)) == len(fields), "fields must not repeat a field")
        _need(
            bool(fields) == (action == "redact"),
            "fields must name what redact hides, and be [] for every other action",
        )
        note = _text(values["note"], "note", 1, 500)
        _need(
            not any(unicodedata.category(char)[0] == "C" for char in note),
            "note must not hold a control or format character",
        )
        _need(
            action != "withdraw" or note in WITHDRAWALS,
            "note must be one of the fixed reasons for the action withdraw",
        )
        day = _day(_matching(values["date"], _DATE, "date", "a day YYYY-MM-DD"))
        _need(
            name == f"{day:%Y%m%d}-{submission_id}.json",
            "the file name must be <date without hyphens>-<submission_id>.json",
        )
        return cls(
            name=name,
            suite=suite,
            submission_id=submission_id,
            action=action,
            track=track,
            fields=tuple(fields),
            note=note,
            issue=_matching(values["issue"], _ISSUE, "issue", "the URL of a GitHub issue"),
            by=_text(values["by"], "by", 1, 100),
            date=day,
        )


def _day(text: str) -> date:
    with contextlib.suppress(ValueError):
        return date.fromisoformat(text)
    raise LedgerError("date must be a day YYYY-MM-DD")


def read_amendments(directory: Path, suite: str, known: Collection[str]) -> list[Amendment]:
    """Return the amendments of one suite in file-name order, in which they apply.

    Every file is checked, also those of other suites.

    Parameters
    ----------
    directory : Path
        ``leaderboard/amendments`` of ``main``; a missing directory has none.
        Its ``README.md`` is skipped.
    suite : str
        The suite.
    known : collection of str
        The submission ids that have a result in the suite.

    Returns
    -------
    list of Amendment
        The amendments of the suite.

    Raises
    ------
    LedgerError
        If a file does not parse, breaks the schema or names an unknown
        result of the suite; the text names the file.
    """
    amendments = []
    for file in _listing(Path(directory)):
        if file.name == "README.md":
            continue
        with _naming(file.name):
            _need(_AMENDMENT_NAME.fullmatch(file.name) is not None, "not an amendment file")
            amendment = Amendment.from_json(file.name, parse_document(_read_main(file)))
            if amendment.suite != suite:
                continue
            _need(amendment.submission_id in known, "the result does not exist")
        amendments.append(amendment)
    return amendments


def withdrawn_ids(amendments: Iterable[Amendment]) -> set[str]:
    """Return the entries that amendments withdraw.

    Parameters
    ----------
    amendments : iterable of Amendment
        The amendments of one suite (`read_amendments`).

    Returns
    -------
    set of str
        Their submission ids, which stay taken.
    """
    return {each.submission_id for each in amendments if each.action == "withdraw"}


# --- reading files ---------------------------------------------------------------------


def _listing(directory: Path) -> list[Path]:
    """Return the entries of a directory by name; a missing directory has none."""
    if not directory.exists() and not directory.is_symlink():
        return []
    _need(
        directory.is_dir() and not directory.is_symlink(),
        f"{show(directory.name)} is not a directory",
    )
    return sorted(directory.iterdir(), key=lambda path: path.name)


def _read(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise LedgerError("missing, or not a regular file")
    return path.read_bytes()


def _read_main(path: Path) -> bytes:
    """Read a file of ``main``; git may have checked it out with CRLF on Windows."""
    return _read(path).replace(b"\r\n", b"\n")


@contextlib.contextmanager
def _naming(name: str) -> Iterator[None]:
    """Put the name of a file before the text of a `LedgerError`."""
    try:
        yield
    except LedgerError as error:
        raise LedgerError(f"{show(name)}: {error}") from None


# --- appending -------------------------------------------------------------------------


def check_additions(files: Mapping[str, bytes], existing: Collection[str]) -> None:
    """Refuse a change of the ledger that does more than add valid files.

    Parameters
    ----------
    files : Mapping[str, bytes]
        Path in the ledger -> content (`event_file`, `result_file`).
    existing : collection of str
        The paths that the ledger holds.

    Raises
    ------
    LedgerError
        If there is no file, a path exists already or is not of the layout, a
        content breaks its schema or belongs to another path, or a revision of
        a result lacks the one before it.
    """
    _need(bool(files), "there is no file to append")
    present = frozenset(existing)
    for path, content in files.items():
        with _naming(path):
            _need(path not in present, "the ledger is append-only, and the file exists")
            result = _RESULT_PATH.fullmatch(path)
            if result is not None:
                expected = result_file(parse_document(content))[0]
                if result[3] is not None:
                    stem = result_stem(result[2], int(result[3]) - 1)
                    before = f"{_RESULTS}/{result[1]}/{stem}.json"
                    _need(before in present or before in files, "the revision before it is missing")
            elif _EVENT_PATH.fullmatch(path) is not None:
                expected = event_file(Event.from_json(parse_document(content)))[0]
            else:
                raise LedgerError("not a path of the ledger")
            _need(expected == path, "the path is not that of its content")


class _GitError(LedgerError):
    """A git command failed; the text holds its name and status, never its output."""


_BOT: Final = "github-actions[bot]"
_GIT_LOCATION: Final = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY")


def _git(
    ledger: Path,
    *arguments: str,
    data: bytes = b"",
    environment: Mapping[str, str] | None = None,
    allowed: Collection[int] = (0,),
) -> tuple[int, str]:
    """Run git in the checkout of the ledger; return its status and output."""
    variables = {name: value for name, value in os.environ.items() if name not in _GIT_LOCATION}
    variables |= {"GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C", **(environment or {})}
    done = subprocess.run(
        ["git", "-C", os.fspath(ledger), "-c", "core.autocrlf=false", *arguments],
        input=data,
        env=variables,
        capture_output=True,
        check=False,
    )
    if done.returncode not in allowed:
        raise _GitError(f"git {arguments[0]} failed (exit status {done.returncode})")
    return done.returncode, done.stdout.decode("utf-8", "surrogateescape")


def append(
    ledger: Path,
    files: Mapping[str, bytes],
    message: str,
    *,
    at: datetime,
    attempts: int = 3,
    remote: str = "origin",
    branch: str = BRANCH,
) -> str:
    """Push new files to the ledger branch as one commit that only adds them.

    Each attempt fetches the branch, applies the files to its head and pushes;
    a push that loses a race is tried again on the new head. The branch is
    created when it does not exist. The commit is made in the object database
    (no filter, hook or index of the checkout takes part), and the checkout
    moves to it after the push.

    Parameters
    ----------
    ledger : Path
        A checkout of the ledger branch, or an empty repository with the
        remote when the branch does not exist yet.
    files : Mapping[str, bytes]
        Path in the ledger -> content (`event_file`, `result_file`).
    message : str
        The commit message.
    at : datetime
        The time of the commit, aware.
    attempts : int, default 3
        The most attempts.
    remote : str, default "origin"
        The remote.
    branch : str, default "leaderboard-data"
        The branch.

    Returns
    -------
    str
        The id of the pushed commit.

    Raises
    ------
    LedgerError
        If the change is refused (`check_additions`), the directory is not a
        clean checkout of the ledger branch, or no attempt succeeded. A
        refusal pushes nothing. After the last attempt the branch is read once
        more, because a push may arrive although its answer is lost; only if
        that fails too may the files have arrived, and the next `read_events`
        shows them.
    """
    _need(attempts >= 1, "there must be at least one attempt")
    stamp = f"{int(_utc(at).timestamp())} +0000"
    _check_checkout(ledger)
    commit = None
    for attempt in range(1, attempts + 1):
        try:
            head = _remote_head(ledger, remote, branch)
            if commit is not None and head is not None and _is_ancestor(ledger, commit, head):
                break  # the push before this attempt arrived although git reported a failure
            commit = _additive_commit(ledger, files, message, stamp, head)
            _git(ledger, "push", "--quiet", remote, f"{commit}:refs/heads/{branch}")
        except _GitError as error:
            if attempt == attempts:
                if commit is not None and _has_arrived(ledger, remote, branch, commit):
                    break
                raise LedgerError(f"the push failed {attempts} times; the last: {error}") from None
        else:
            break
    if commit is None:  # unreachable: the loop ends with a commit or raises
        raise LedgerError("nothing was pushed")
    # The files are published: a checkout that cannot follow must not look like a failed push.
    with contextlib.suppress(_GitError):
        _git(ledger, "checkout", "--quiet", "--detach", commit)
    return commit


def _check_checkout(ledger: Path) -> None:
    """Refuse a directory that is not the clean top level of a repository.

    A directory inside the checkout of ``main`` belongs to that repository
    when its own checkout failed early.
    """
    problem = "the ledger directory is not a git repository of its own"
    try:
        top = _git(ledger, "rev-parse", "--show-toplevel")[1].rstrip("\n")
        status = _git(ledger, "status", "--porcelain", "--untracked-files=all")[1]
    except _GitError:
        top, status = "", ""
    _need(bool(top) and Path(top).resolve() == Path(ledger).resolve(), problem)
    _need(status == "", "the checkout of the ledger has local changes")


def _is_ancestor(ledger: Path, commit: str, head: str) -> bool:
    status, _ = _git(ledger, "merge-base", "--is-ancestor", commit, head, allowed=(0, 1))
    return status == 0


def _has_arrived(ledger: Path, remote: str, branch: str, commit: str) -> bool:
    """Return whether the branch holds a commit; False if it cannot be read."""
    try:
        head = _remote_head(ledger, remote, branch)
        return head is not None and _is_ancestor(ledger, commit, head)
    except LedgerError:
        return False


def _remote_head(ledger: Path, remote: str, branch: str) -> str | None:
    """Fetch the ledger branch and return its head, or None if it does not exist.

    The checkout must be one of that branch: its commit, if it has one, is the
    head or an ancestor of it.
    """
    reference = f"refs/heads/{branch}"
    head = None
    if _git(ledger, "ls-remote", "--exit-code", remote, reference, allowed=(0, 2))[0] == 0:
        _git(ledger, "fetch", "--quiet", "--no-tags", remote, reference)
        head = _git(ledger, "rev-parse", "--verify", "FETCH_HEAD")[1].strip()
    unborn = _git(ledger, "rev-parse", "--verify", "--quiet", "HEAD", allowed=(0, 1))[0] == 1
    _need(
        unborn or (head is not None and _is_ancestor(ledger, "HEAD", head)),
        f"the ledger directory is not a checkout of the branch {branch}",
    )
    return head


def _additive_commit(
    ledger: Path, files: Mapping[str, bytes], message: str, stamp: str, parent: str | None
) -> str:
    """Return a commit that adds `files` to `parent`, or starts the branch."""
    listed = [] if parent is None else _paths(ledger, "ls-tree", "-r", "-z", "--name-only", parent)
    check_additions(files, listed)
    entries = []
    for path, content in files.items():
        blob = _git(ledger, "hash-object", "-w", "--stdin", data=content)[1].strip()
        entries.append(f"100644 {blob}\t{path}\n")
    with tempfile.TemporaryDirectory() as folder:
        index = {"GIT_INDEX_FILE": os.path.join(folder, "index")}
        _git(ledger, "read-tree", parent or "--empty", environment=index)
        listing = "".join(entries).encode("ascii")
        _git(ledger, "update-index", "--add", "--index-info", data=listing, environment=index)
        tree = _git(ledger, "write-tree", environment=index)[1].strip()
    who = {
        f"GIT_{role}_{field}": value
        for role in ("AUTHOR", "COMMITTER")
        for field, value in (
            ("NAME", _BOT),
            ("EMAIL", f"{_BOT}@users.noreply.github.com"),
            ("DATE", stamp),
        )
    }
    parents = () if parent is None else ("-p", parent)
    commit = _git(
        ledger, "commit-tree", tree, *parents, data=message.encode("utf-8"), environment=who
    )[1].strip()
    if parent is not None:
        kept = ("diff-tree", "-r", "-z", "--no-renames", "--name-only", "--diff-filter=a")
        _need(not _paths(ledger, *kept, parent, commit), "the commit would change existing files")
    return commit


def _paths(ledger: Path, *arguments: str) -> list[str]:
    return [path for path in _git(ledger, *arguments)[1].split("\0") if path]


# --- comparing files -------------------------------------------------------------------


@functools.lru_cache(maxsize=1024)
def sketch_positions(task: str, n: int) -> tuple[int, ...]:
    r"""Return the rows of a prediction file that its sketch keeps (spec §14.9.6).

    The first 64 distinct values, over :math:`j = 0, 1, \dots`, of the first
    eight bytes (big-endian) of the SHA-256 of ``insbench.sketch.v1``, the task
    and :math:`j`, joined by the byte 0x1F, modulo `n`.

    Parameters
    ----------
    task : str
        The task label.
    n : int
        The number of rows of the file.

    Returns
    -------
    tuple of int
        64 rows in ascending order; every row when ``n <= 64``.
    """
    _integer(n, "the length of a file")
    if n <= SKETCH_SIZE:
        return tuple(range(n))
    found: set[int] = set()
    j = 0
    while len(found) < SKETCH_SIZE:
        message = b"\x1f".join((_SKETCH_TAG, task.encode("ascii"), str(j).encode("ascii")))
        found.add(int.from_bytes(hashlib.sha256(message).digest()[:8], "big") % n)
        j += 1
    return tuple(sorted(found))


def sketch(task: str, values: Iterable[float]) -> dict[str, Any]:
    """Return the sketch of one prediction file (spec §14.9.6).

    Parameters
    ----------
    task : str
        The task label.
    values : iterable of float
        The predictions of the file: the float32 values as float64, positive
        and finite. A numpy array is read through ``tolist``.

    Returns
    -------
    dict
        ``{"mean_log": ..., "values": [...]}``: the mean of the logarithms and
        the values at `sketch_positions`.

    Raises
    ------
    ValueError
        If there is no value or one is not positive and finite.
    """
    listed = values.tolist() if hasattr(values, "tolist") else values
    data = [float(value) for value in listed]
    if not data or not all(0.0 < value < math.inf for value in data):
        raise ValueError("a sketch needs positive finite values")
    return {
        "mean_log": math.fsum(map(math.log, data)) / len(data),
        "values": [data[position] for position in sketch_positions(task, len(data))],
    }


def sketches_agree(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Return whether two files of the same name agree (spec §14.9.6).

    At least three quarters of the kept values, 48 of 64, are the same within
    1e-3, relative. ``mean_log`` does not enter: one changed prediction in a
    row that no sketch keeps moves it as far as one likes. A file whose kept
    values are all the same is not compared, because every constant prediction
    of a task estimates the same portfolio mean.

    Parameters
    ----------
    a, b : Mapping
        Sketches (`sketch`) of two files of the same name.

    Returns
    -------
    bool
        True if they agree.
    """
    ours, others = a["values"], b["values"]
    if len(ours) != len(others):
        return False
    left = len(ours) // 4  # so many may differ: ceil(0.75 k) of k have to be the same
    for x, y in zip(ours, others, strict=True):
        if abs(x / y - 1.0) > _AGREEMENT:
            if left == 0:
                return False
            left -= 1
    return not any(max(kept) / min(kept) - 1.0 <= _AGREEMENT for kept in (ours, others))


def derived_auto(
    sketches: Mapping[str, Mapping[str, Any]], user_id: int, results: Iterable[Result]
) -> list[dict[str, Any]]:
    """Return the entries of other accounts whose files agree with new ones (spec §14.9.6).

    Parameters
    ----------
    sketches : Mapping[str, Mapping]
        File name -> sketch of the new submission.
    user_id : int
        The account that opened its pull request.
    results : iterable of Result
        The results of the suite, highest revisions (`iter_results` with
        ``latest=True``).

    Returns
    -------
    list of dict
        ``{"submission_id": id, "files": n}``, sorted by id, for each result
        of another account with ``n >= 1`` agreeing files of the same name. A
        rescore keeps the list of the revision before it: compared again, the
        entry that was scored first would name the later ones.
    """
    found = {}
    for result in results:
        if result.user_id == user_id:
            continue
        files = sum(
            name in sketches and sketches_agree(sketches[name], other)
            for name, other in result.sketches.items()
        )
        if files:
            found[result.submission_id] = files
    return [{"submission_id": name, "files": found[name]} for name in sorted(found)]
