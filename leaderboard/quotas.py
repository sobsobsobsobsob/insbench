"""Quotas and time rules of the leaderboard's queue (spec §14.8.5, §14.9.6, D-168).

Every rule is a function of the events of the ledger, the rules file and the
time ``now`` that the caller passes in: no function reads a clock. A function
returns the problem that defers the pull request, or None. Only events of the
suite of the rules file count, whatever the caller passes.

An event counts in a window of D days while less than D x 86 400 seconds have
passed since its time ``at``; at exactly D x 86 400 seconds it has left. Limits
defer and never reject (spec §14.8.5). Standard library only.
"""

from collections.abc import Collection, Iterable
from datetime import UTC, datetime, timedelta
from typing import Final

from leaderboard.comments import Problem, problem
from leaderboard.ledger import Event, RulesFile, last_event

__all__ = [
    "NEW_ACCOUNT_LABEL",
    "account_age",
    "counted_reservations",
    "daily_quota",
    "plan_deferral",
    "rejected_quota",
    "reserve_deferral",
    "scored_quota",
    "stale_event",
]

NEW_ACCOUNT_LABEL: Final = "leaderboard:allow-new-account"
"""The label with which a maintainer lets a young account pass (E504)."""


def _aware(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        raise ValueError("a time must have a time zone")
    return moment.astimezone(UTC)


def counted_reservations(events: Iterable[Event], suite: str) -> list[Event]:
    """Return the reservations that count for E501 and E502.

    Parameters
    ----------
    events : iterable of Event
        Events of the ledger, with the reservations of the current run.
    suite : str
        The suite that is scored.

    Returns
    -------
    list of Event
        The ``reserved`` events of mode ``sweep`` in the suite without a
        ``void`` event of the same pull request, head commit, run and attempt.
        A withdrawn result and a reservation without an outcome count.
    """
    known = [event for event in events if event.suite == suite]
    void = {event.attempt for event in known if event.outcome == "void"}
    return [
        event
        for event in known
        if event.outcome == "reserved" and event.mode == "sweep" and event.attempt not in void
    ]


def _over_limit(
    events: Iterable[Event], limit: int, days: int, now: datetime
) -> tuple[int, datetime] | None:
    """Return the count in the window and when it falls below the limit, if it is reached."""
    window = timedelta(days=days)
    times = sorted(event.at for event in events if _aware(now) - event.at < window)
    if len(times) < limit:
        return None
    return len(times), times[len(times) - limit] + window


def scored_quota(
    events: Iterable[Event], rules: RulesFile, *, login: str, user_id: int, now: datetime
) -> Problem | None:
    """Apply the limit of scored submissions per account (E501).

    Parameters
    ----------
    events : iterable of Event
        Events of the ledger, with the reservations of the current run.
    rules : RulesFile
        The rules file of the suite.
    login : str
        The author of the pull request, for the message.
    user_id : int
        Its numeric id: the identity that counts.
    now : datetime
        The time of the decision, aware.

    Returns
    -------
    Problem or None
        E501 with the day on which the next slot opens, or None.
    """
    limits = rules.quotas
    own = [e for e in counted_reservations(events, rules.suite) if e.user_id == user_id]
    over = _over_limit(own, limits.scored_per_account, limits.scored_window_days, now)
    if over is None:
        return None
    return problem(
        "E501",
        login=login,
        k=over[0],
        days=limits.scored_window_days,
        limit=limits.scored_per_account,
        date=over[1],
    )


def daily_quota(events: Iterable[Event], rules: RulesFile, *, now: datetime) -> Problem | None:
    """Apply the limit of scored submissions per UTC day over all accounts (E502).

    Parameters
    ----------
    events : iterable of Event
        Events of the ledger, with the reservations of the current run.
    rules : RulesFile
        The rules file of the suite.
    now : datetime
        The time of the decision, aware.

    Returns
    -------
    Problem or None
        E502 or None.
    """
    today = _aware(now).date()
    count = sum(event.at.date() == today for event in counted_reservations(events, rules.suite))
    limit = rules.quotas.scored_per_utc_day
    return problem("E502", limit=limit) if count >= limit else None


def rejected_quota(
    events: Iterable[Event], rules: RulesFile, *, login: str, user_id: int, now: datetime
) -> Problem | None:
    """Apply the limit of rejected submissions per account (E503).

    Parameters
    ----------
    events : iterable of Event
        Events of the ledger.
    rules : RulesFile
        The rules file of the suite.
    login : str
        The author of the pull request, for the message.
    user_id : int
        Its numeric id: the identity that counts.
    now : datetime
        The time of the decision, aware.

    Returns
    -------
    Problem or None
        E503 with the day on which the count falls below the limit, or None.
    """
    limits = rules.quotas
    own = [
        event
        for event in events
        if event.suite == rules.suite
        and event.user_id == user_id
        and event.outcome == "rejected"
        and event.mode == "sweep"
    ]
    over = _over_limit(own, limits.rejected_per_account, limits.rejected_window_days, now)
    if over is None:
        return None
    return problem(
        "E503",
        login=login,
        k=over[0],
        days=limits.rejected_window_days,
        limit=limits.rejected_per_account,
        date=over[1],
    )


def plan_deferral(
    events: Iterable[Event], rules: RulesFile, *, login: str, user_id: int, now: datetime
) -> Problem | None:
    """Apply the quotas in the order of the step ``plan``: E503, E501, E502.

    Parameters
    ----------
    events : iterable of Event
        Events of the ledger.
    rules : RulesFile
        The rules file of the suite.
    login : str
        The author of the pull request.
    user_id : int
        Its numeric id.
    now : datetime
        The time of the decision, aware.

    Returns
    -------
    Problem or None
        The first quota that is reached, or None.
    """
    known = list(events)
    return rejected_quota(known, rules, login=login, user_id=user_id, now=now) or reserve_deferral(
        known, rules, login=login, user_id=user_id, now=now
    )


def reserve_deferral(
    events: Iterable[Event], rules: RulesFile, *, login: str, user_id: int, now: datetime
) -> Problem | None:
    """Apply the quotas that the job ``reserve`` counts again: E501, E502.

    Parameters
    ----------
    events : iterable of Event
        Events of the ledger and the reservations that the run has made so
        far.
    rules : RulesFile
        The rules file of the suite.
    login : str
        The author of the pull request.
    user_id : int
        Its numeric id.
    now : datetime
        The time of the decision, aware.

    Returns
    -------
    Problem or None
        The first quota that is reached, or None.
    """
    known = list(events)
    return scored_quota(known, rules, login=login, user_id=user_id, now=now) or daily_quota(
        known, rules, now=now
    )


def account_age(
    rules: RulesFile,
    *,
    login: str,
    account_created: datetime | None,
    pull_created: datetime,
    labels: Collection[str],
) -> Problem | None:
    """Apply the minimum age of an account (E504, age).

    Parameters
    ----------
    rules : RulesFile
        The rules file of the suite.
    login : str
        The author of the pull request.
    account_created : datetime or None
        When the account was created, aware; None if GitHub did not tell, and
        then the label is required.
    pull_created : datetime
        When the pull request was opened, aware.
    labels : collection of str
        The labels of the pull request; `NEW_ACCOUNT_LABEL` lets it pass.

    Returns
    -------
    Problem or None
        E504 or None.
    """
    if NEW_ACCOUNT_LABEL in labels:
        return None
    days = rules.account_min_age_days
    if account_created is not None:
        age = _aware(pull_created) - _aware(account_created)
        if age >= timedelta(days=days):
            return None
    return problem("E504 age", login=login, days=days)


def stale_event(
    events: Iterable[Event],
    rules: RulesFile,
    *,
    pull_request: int,
    head_sha: str,
    now: datetime,
) -> Event | None:
    """Return the event that makes a pull request stale (spec §14.9.6).

    Parameters
    ----------
    events : iterable of Event
        Events of the ledger, oldest first (`leaderboard.ledger.read_events`).
    rules : RulesFile
        The rules file of the suite.
    pull_request : int
        The number of the pull request.
    head_sha : str
        Its current head commit.
    now : datetime
        The time of the decision, aware.

    Returns
    -------
    Event or None
        The last event of the pull request if it is ``rejected``, or
        ``deferred`` with E504, for this head commit and more than
        ``stale_days`` x 86 400 seconds old; else None.
    """
    last = last_event((e for e in events if e.suite == rules.suite), pull_request)
    if last is None or last.head_sha != head_sha:
        return None
    if last.outcome != "rejected" and last.codes != ("E504",):
        return None
    return last if _aware(now) - last.at > timedelta(days=rules.stale_days) else None
