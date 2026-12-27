"""Every text that the bot of the leaderboard posts (spec §14.7.4, §14.9.6, D-168).

`problem` makes the messages that the bot raises itself (E102-E105, E401-E405,
E499, E501-E504, E900); the others come from `insbench.suite.read_submission`.
`rejected`, `deferred`, `void`, `scored` and `stale` build the comments, and the
bot posts nothing else.

A value of a submission or of GitHub is printed through `show`, and only
inside the one fenced block of a comment, where each backtick is replaced
(`fenced`): no mention, link, image or markup of a participant renders. Outside
the fence there are only fixed text, codes, numbers, dates and links that this
module builds.

Standard library only, and no function reads a clock.
"""

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from types import MappingProxyType
from typing import Any, Final, NamedTuple

from leaderboard.ledger import BRANCH, SUITE, TARGETS, result_stem, scoring_of, show

__all__ = [
    "CUT_LINE",
    "MESSAGES",
    "Problem",
    "agreements",
    "deferred",
    "fenced",
    "problem",
    "record_url",
    "rejected",
    "scored",
    "show",
    "site_url",
    "stale",
    "void",
]

CUT_LINE: Final = "(cut; the run summary lists every problem)"
"""The last line of a comment that was longer than ``comment_max_chars``."""

_MAX_AGREEING: Final = 20
"""The most entries with agreeing files that `agreements` names."""

_REPOSITORY: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9._-]+")
_URL: Final = re.compile(r"https://[A-Za-z0-9.-]+(?:/[A-Za-z0-9._~/-]*)?")
_PLAIN: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_SHA: Final = re.compile(r"[0-9a-f]{40}")


class Problem(NamedTuple):
    """A code and its message; equal to a `Problem` of ``insbench.suite`` with the same two."""

    code: str
    """``"E102"`` ... ``"E900"``."""
    message: str
    """The exact text of spec §14.7.4."""


# --- messages --------------------------------------------------------------------------

MESSAGES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "E102": "unexpected file {name}: a submission holds submission.json and "
        "<task>.<target>.npy files of suite {suite}",
        "E103": "{n} files, at most {max} are allowed",
        "E104": "{name}: not a regular file (git mode {mode})",
        "E105": "directory name {dir} is not a valid submission id (3-40 characters: "
        "lower-case letters, digits, hyphens; first character a letter or digit)",
        "E401": "the pull request changes files outside leaderboard/submissions/{id}/ (first: "
        "{path}); a submission pull request adds one directory and nothing else",
        "E402": "the pull request adds {n} submission directories; one pull request is one "
        "submission",
        "E403": "{path} is {status}; a submission only adds files",
        "E404": "submission id {id} already has a result in {suite}; choose another id",
        "E405": "the prediction files are identical to those of result {id}",
        "E499": "the pull request could not be read; push a new commit to try again",
        "E501": "account {login} has {k} scored submissions in the last {days} days (limit "
        "{limit}); the next slot opens on {date}",
        "E502": "the limit of {limit} scored submissions per UTC day over all accounts is "
        "reached; this pull request stays in the queue",
        "E503": "account {login} has {k} rejected submissions in the last {days} days (limit "
        "{limit}); the queue reopens for it on {date}",
        "E504 check": "no completed Submission check run of this pull request's author and head "
        "repository exists for commit {sha7}; if it waits for approval, a maintainer has to "
        "approve the run",
        "E504 age": "account {login} was created less than {days} days before this pull request; "
        "a maintainer has to add the label leaderboard:allow-new-account",
        "E900": "internal scoring error in run {run_id}; nothing was scored and no quota was "
        "used. The maintainers see this run",
    }
)
"""Kind -> message: the code, or for E504 the code and what failed (``check``, ``age``).

The windows of E501 and E503 are 90 and 7 days under rules ``2027.1-r1``."""


def _plain(value: object) -> str:
    """Print a name that is a plain word as it is, and anything else through `show`."""
    if isinstance(value, str) and len(value) <= 80 and _PLAIN.fullmatch(value):
        return value
    return show(value)


def _count(value: object) -> str:
    if type(value) is not int:
        raise TypeError("a number of a message must be an int")
    return str(value)


def _day(value: object) -> str:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise TypeError("a date of a message must be a time with a time zone")
    return f"{value.astimezone(UTC):%Y-%m-%d}"


def _sha7(value: object) -> str:
    if not isinstance(value, str) or _SHA.fullmatch(value) is None:
        raise ValueError("a head commit must have 40 lower-case hexadecimal digits")
    return value[:7]


_PRINTERS: Final[Mapping[str, Callable[[object], str]]] = MappingProxyType(
    dict.fromkeys(("name", "dir", "path", "login"), show)
    | dict.fromkeys(("id", "suite", "status", "mode"), _plain)
    | dict.fromkeys(("n", "max", "k", "limit", "days", "run_id"), _count)
    | {"date": _day, "sha7": _sha7}
)


def problem(kind: str, **values: object) -> Problem:
    """Return a problem with the exact message of spec §14.7.4.

    Parameters
    ----------
    kind : str
        A key of `MESSAGES`.
    **values : object
        The placeholders of the message. ``name``, ``dir``, ``path`` and
        ``login`` are printed through `show`; ``id``, ``suite``, ``status`` and
        ``mode`` as they are when they are plain words, else through `show`;
        numbers are ints, ``date`` is an aware datetime and ``sha7`` the full
        head commit.

    Returns
    -------
    Problem
        The code and the message.

    Raises
    ------
    KeyError
        If the kind or a placeholder is unknown or missing.

    Examples
    --------
    >>> problem("E404", id="ridge-glm-v2", suite="suite-2027.1").message
    'submission id ridge-glm-v2 already has a result in suite-2027.1; choose another id'
    """
    printed = {name: _PRINTERS[name](value) for name, value in values.items()}
    return Problem(kind[:4], MESSAGES[kind].format_map(printed))


# --- the fence and the cut -------------------------------------------------------------


def _fence_line(text: str) -> str:
    """Return one printable ASCII line without a backtick."""
    printable = "".join(char if " " <= char <= "~" else ascii(char)[1:-1] for char in text)
    return printable.replace("`", "'")


def fenced(lines: Iterable[str]) -> str:
    """Return a fenced block of plain text that nothing in the lines can close.

    Parameters
    ----------
    lines : iterable of str
        The lines; a character that is not printable ASCII is escaped, a
        newline included, and each backtick becomes ``'``.

    Returns
    -------
    str
        The block, from the line of the opening fence to that of the closing
        one.
    """
    return "\n".join(["```text", *map(_fence_line, lines), "```"])


def _comment(text: str, lines: Iterable[str], max_chars: int) -> str:
    """Return a comment: fixed text, then the fence, cut to `max_chars` characters."""
    body = f"{text}\n\n{fenced(lines)}"
    if len(body) <= max_chars:
        return body
    tail = f"\n```\n\n{CUT_LINE}"
    kept = max_chars - len(tail)
    if kept < len(text) + len("\n\n```text\n"):
        raise ValueError("max_chars leaves no room for the text of the comment")
    return body[:kept].rstrip("\n") + tail


# --- links -----------------------------------------------------------------------------


def _repository(repository: str) -> str:
    if _REPOSITORY.fullmatch(repository) is None:
        raise ValueError("a repository must have the form owner/name")
    return repository


def record_url(repository: str, suite: str, submission_id: str, revision: int = 1) -> str:
    """Return the URL of a result file on the ledger branch.

    Parameters
    ----------
    repository : str
        ``owner/name``.
    suite : str
        The suite.
    submission_id : str
        The submission id.
    revision : int, default 1
        The revision of the result.

    Returns
    -------
    str
        The URL on github.com.
    """
    if SUITE.fullmatch(suite) is None:
        raise ValueError("the suite must be a suite name")
    stem = result_stem(submission_id, revision)
    place = f"{BRANCH}/leaderboard/results/{suite}/{stem}.json"
    return f"https://github.com/{_repository(repository)}/blob/{place}"


def site_url(repository: str) -> str:
    """Return the URL of the leaderboard page on the project site of a repository.

    Parameters
    ----------
    repository : str
        ``owner/name``.

    Returns
    -------
    str
        ``https://<owner>.github.io/<name>/leaderboard/``, the address of a
        GitHub Pages project site without a custom domain.
    """
    owner, name = _repository(repository).split("/")
    return f"https://{owner.lower()}.github.io/{name}/leaderboard/"


def _link(url: str) -> str:
    if _URL.fullmatch(url) is None:
        raise ValueError("a link of a comment must be a plain https URL")
    return f"<{url}>"


# --- the comments ----------------------------------------------------------------------


def rejected(problems: Iterable[tuple[str, str]], *, max_chars: int) -> str:
    """Return the comment on a rejected head commit.

    Parameters
    ----------
    problems : iterable of (code, message)
        The problems in check order.
    max_chars : int
        The limit ``comment_max_chars`` of the rules file.

    Returns
    -------
    str
        The Markdown text.
    """
    return _comment(
        "This head commit was not scored. Fix the problems below and push a new commit; "
        "nothing was counted against your scored quota.",
        [f"{code} {message}" for code, message in problems],
        max_chars,
    )


def deferred(reason: tuple[str, str], *others: tuple[str, str], max_chars: int) -> str:
    """Return the comment on a deferred pull request.

    Parameters
    ----------
    reason : (code, message)
        The problem E501-E504.
    *others : (code, message)
        Further reasons with the same code: E504 has two.
    max_chars : int
        The limit ``comment_max_chars`` of the rules file.

    Returns
    -------
    str
        The Markdown text.
    """
    return _comment(
        "This submission is queued; it is decided by a later run.",
        [f"{code} {message}" for code, message in (reason, *others)],
        max_chars,
    )


def void(run_id: int) -> str:
    """Return the comment on a reservation that ended without a result (E900).

    Parameters
    ----------
    run_id : int
        The run of the workflow.

    Returns
    -------
    str
        The code and the message E900, and what it means for the queue; a
        fixed text but for the run.
    """
    return (
        f"{' '.join(problem('E900', run_id=run_id))}. This commit stays in the queue, behind "
        "the others; a new commit takes a new place."
    )


def stale(checked: datetime, days: int) -> str:
    """Return the comment on a pull request that is closed because nothing happened.

    Parameters
    ----------
    checked : datetime
        The time of its last event, aware.
    days : int
        ``stale_days`` of the rules file.

    Returns
    -------
    str
        The text.
    """
    return (
        f"Closed: the last check of this pull request ({_day(checked)}) rejected it or waited "
        f"for approval, and no new commit followed within {_count(days)} days. Push a new commit "
        "and open a new pull request to try again."
    )


def _decimals(value: float, decimals: int) -> str:
    """Print a published number with at least `decimals` decimals, never rounding it."""
    text = format(Decimal(repr(value)), "f")
    whole, _, fraction = text.partition(".")
    fraction = fraction.rstrip("0").ljust(decimals, "0")
    return f"{whole}.{fraction}"


def agreements(similar: Sequence[Mapping[str, Any]], n_files: int) -> list[str]:
    """Return the sentences about the entries whose files agree with those of an entry.

    They state what was found (spec §14.9.6), not where the files come from.

    Parameters
    ----------
    similar : sequence of Mapping
        ``derived_auto`` of the result record.
    n_files : int
        ``source.n_files`` of the record.

    Returns
    -------
    list of str
        One sentence without a full stop for each of the first 20 entries, and
        one with the number of the others.

    Examples
    --------
    >>> agreements([{"submission_id": "ridge-glm-v2", "files": 12}], 180)
    ['12 of 180 files agree with ridge-glm-v2']
    """
    said = [
        f"{_count(item['files'])} of {_count(n_files)} files agree with "
        f"{_plain(item['submission_id'])}"
        for item in similar[:_MAX_AGREEING]
    ]
    if len(similar) > _MAX_AGREEING:
        said.append(f"and {len(similar) - _MAX_AGREEING} more entries, listed in the record")
    return said


def scored(record: Mapping[str, Any], *, record_link: str, site_link: str, max_chars: int) -> str:
    """Return the comment on a scored submission.

    It shows the published numbers, with the decimals of the rules of the
    record, and none of the texts of the submission (method, authors, team,
    description, URLs), and names the entries of other accounts with agreeing
    files.

    Parameters
    ----------
    record : Mapping
        The result record (spec §14.9.4).
    record_link, site_link : str
        The URLs of the record (`record_url`) and of the leaderboard page.
    max_chars : int
        The limit ``comment_max_chars`` of the rules file.

    Returns
    -------
    str
        The Markdown text.
    """
    scores, scorer = record["scores"], record["scorer"]
    scoring = scoring_of(scorer["rules"])
    rows = [("target", "cell", "hidden mean", "sd", "floored", "open mean")]
    for target in TARGETS:
        opened = scores["open"].get(target, {})
        for label, cell in sorted(scores["hidden"].get(target, {}).items()):
            rows.append(
                (
                    target,
                    label,
                    _decimals(cell["mean"], scoring.hidden_decimals),
                    _decimals(cell["sd"], scoring.hidden_decimals),
                    f"{cell['n_floored']}/{cell['n_worlds']}",
                    _decimals(opened[label]["mean"], scoring.open_decimals)
                    if label in opened
                    else "-",
                )
            )
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    lines = [
        "  ".join(
            text.ljust(width) if column < 2 else text.rjust(width)
            for column, (text, width) in enumerate(zip(row, widths, strict=True))
        )
        for row in rows
    ]
    lines += agreements(record["derived_auto"], record["source"]["n_files"])
    return _comment(
        f"Scored under rules {_plain(scorer['rules'])} in run {_count(scorer['run_id'])}. The "
        "pull request is closed, not merged: that is the success state. Record: "
        f"{_link(record_link)}. Table: {_link(site_link)}.",
        lines,
        max_chars,
    )
