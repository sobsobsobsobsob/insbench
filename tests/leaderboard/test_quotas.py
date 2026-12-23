"""Quotas E501-E504 and the stale rule at the edges of their windows (spec §14.8.5, §14.9.6)."""

from datetime import UTC, datetime, timedelta

import pytest

from leaderboard import quotas
from leaderboard.ledger import Event, read_rules, time_text
from tests.leaderboard.conftest import HEAD, NOW, ROOT, SUITE

SECOND = timedelta(seconds=1)
ALICE = {"login": "alice", "user_id": 1234567}


@pytest.fixture(scope="module")
def rules():
    return read_rules(ROOT / "leaderboard" / "rules", SUITE)


@pytest.fixture
def event(event_document):
    """Return a maker of events; `age` counts back from NOW and `n` separates them."""

    def make(age=timedelta(0), n=1, **changes):
        changes = {"at": time_text(NOW - age), "run_id": n, "pull_request": n, **changes}
        return Event.from_json(event_document(**changes))

    return make


def test_scored_quota_at_the_edge_of_the_window(rules, event):
    window = timedelta(days=90)
    young = [event(timedelta(days=50), 2), event(timedelta(days=60), 3)]
    inside = [event(window - SECOND, 1), *young]
    found = quotas.scored_quota(inside, rules, **ALICE, now=NOW)
    # The oldest was made on 2026-11-03T05:41:03Z and leaves 90 days later.
    assert found == (
        "E501",
        "account 'alice' has 3 scored submissions in the last 90 days (limit 3); the next slot "
        "opens on 2027-02-01",
    )
    assert quotas.scored_quota([event(window, 1), *young], rules, **ALICE, now=NOW) is None
    assert quotas.scored_quota(inside, rules, **ALICE, now=NOW + SECOND) is None
    assert quotas.scored_quota(inside[1:], rules, **ALICE, now=NOW) is None


def test_the_date_is_that_on_which_the_count_falls_below_the_limit(rules, event):
    # Five in the window: a slot opens when the third oldest leaves, not the oldest.
    events = [event(timedelta(days=days), days) for days in (80, 70, 40, 20, 10)]
    found = quotas.scored_quota(events, rules, **ALICE, now=NOW)
    opens = NOW - timedelta(days=40) + timedelta(days=90)
    assert "has 5 scored" in found.message
    assert found.message.endswith(f"opens on {opens:%Y-%m-%d}")


def test_what_counts_for_the_scored_quota(rules, event):
    base = [event(n=n) for n in (1, 2)]
    third = event(n=3)
    full = [*base, third]
    assert quotas.scored_quota(full, rules, **ALICE, now=NOW).code == "E501"
    # The same account under another login, but not another account with the same login.
    assert quotas.scored_quota(full, rules, login="bob", user_id=1234567, now=NOW)
    assert quotas.scored_quota(full, rules, login="alice", user_id=7, now=NOW) is None
    # A void reservation does not count, one that was scored or has no outcome does.
    scored = event(n=3, outcome="scored", result="ridge-glm-v2")
    assert quotas.scored_quota([*full, scored], rules, **ALICE, now=NOW)
    void = event(n=3, outcome="void", codes=["E900"])
    assert quotas.scored_quota([*full, void], rules, **ALICE, now=NOW) is None
    # The void event of another attempt, head or pull request cancels nothing.
    for changes in ({"run_attempt": 2}, {"head_sha": "a" * 40}, {"pull_request": 9}, {"run_id": 9}):
        other = event(n=3, outcome="void", codes=["E900"], **changes)
        assert quotas.scored_quota([*full, other], rules, **ALICE, now=NOW)
    # Reference rows and other suites do not count.
    for changes in ({"mode": "reference"}, {"suite": "suite-practice"}):
        assert quotas.scored_quota([*base, event(n=3, **changes)], rules, **ALICE, now=NOW) is None


def test_daily_quota_is_a_utc_day_over_all_accounts(rules, event):
    midnight = datetime(2027, 2, 1, tzinfo=UTC)
    age = NOW - midnight
    events = [event(age, 1, user_id=1), event(age, 2, user_id=2), event(age, 3, user_id=3)]
    assert quotas.daily_quota(events, rules, now=NOW) == (
        "E502",
        "the limit of 3 scored submissions per UTC day over all accounts is reached; this pull "
        "request stays in the queue",
    )
    before = [event(age + SECOND, 1, user_id=1), *events[1:]]
    assert quotas.daily_quota(before, rules, now=NOW) is None
    last = midnight + timedelta(days=1) - SECOND
    assert quotas.daily_quota(events, rules, now=last)
    assert quotas.daily_quota(events, rules, now=last + SECOND) is None


def test_rejected_quota(rules, event):
    window = timedelta(days=7)

    def rejections(count, oldest):
        ages = [oldest, *[timedelta(hours=hour) for hour in range(1, count)]]
        return [event(age, n, outcome="rejected", codes=["E306"]) for n, age in enumerate(ages, 1)]

    found = quotas.rejected_quota(rejections(10, window - SECOND), rules, **ALICE, now=NOW)
    assert found == (
        "E503",
        "account 'alice' has 10 rejected submissions in the last 7 days (limit 10); the queue "
        "reopens for it on 2027-02-01",
    )
    assert quotas.rejected_quota(rejections(10, window), rules, **ALICE, now=NOW) is None
    assert quotas.rejected_quota(rejections(9, SECOND), rules, **ALICE, now=NOW) is None
    assert (
        quotas.rejected_quota(rejections(10, SECOND), rules, login="b", user_id=2, now=NOW) is None
    )
    # Reference rows of a maintainer do not count.
    others = [
        event(timedelta(hours=n), n, outcome="rejected", codes=["E306"], mode="reference")
        for n in range(1, 11)
    ]
    assert quotas.rejected_quota(others, rules, **ALICE, now=NOW) is None


def test_order_of_the_quotas(rules, event):
    reserved = [event(n=n) for n in (1, 2, 3)]
    rejected = [event(n=n, outcome="rejected", codes=["E499"]) for n in range(10, 20)]
    everything = [*reserved, *rejected]
    # The step `plan` asks for E503 first, before it looks at a pull request (test_sweep.py).
    assert quotas.rejected_quota(iter(everything), rules, **ALICE, now=NOW).code == "E503"
    assert quotas.rejected_quota(iter(reserved), rules, **ALICE, now=NOW) is None
    assert quotas.reserve_deferral(iter(reserved), rules, **ALICE, now=NOW).code == "E501"
    assert quotas.reserve_deferral(iter(everything), rules, **ALICE, now=NOW).code == "E501"
    other = {"login": "bob", "user_id": 2}
    assert quotas.rejected_quota(iter(everything), rules, **other, now=NOW) is None
    assert quotas.reserve_deferral(iter(everything), rules, **other, now=NOW).code == "E502"
    assert quotas.reserve_deferral([], rules, **ALICE, now=NOW) is None


def test_account_age(rules):
    def check(created, labels=()):
        return quotas.account_age(
            rules, login="alice", account_created=created, pull_created=NOW, labels=labels
        )

    edge = NOW - timedelta(days=30)
    assert check(edge) is None
    assert check(edge + SECOND) == (
        "E504",
        "account 'alice' was created less than 30 days before this pull request; a maintainer "
        "has to add the label leaderboard:allow-new-account",
    )
    assert check(None).code == "E504"
    label = {quotas.NEW_ACCOUNT_LABEL}
    assert check(None, label) is None
    assert check(NOW, label) is None


def test_stale_event(rules, event):
    def stale(events, head=HEAD, now=NOW):
        return quotas.stale_event(events, rules, pull_request=1, head_sha=head, now=now)

    edge = timedelta(days=30)
    old = event(edge + SECOND, outcome="rejected", codes=["E306"])
    assert stale([old]) == old
    assert stale([old], now=NOW - SECOND) is None  # exactly 30 days are not more than 30 days
    assert stale([old], head="a" * 40) is None  # a new commit waits for its own decision
    waiting = event(edge + SECOND, outcome="deferred", codes=["E504"])
    assert stale([waiting]) == waiting
    assert stale([event(edge + SECOND, outcome="deferred", codes=["E501"])]) is None
    assert stale([event(edge + SECOND)]) is None
    assert stale([old, event(SECOND, outcome="deferred", codes=["E502"])]) is None
    assert stale([event(edge + SECOND, outcome="rejected", codes=["E102"], n=2)]) is None
    practice = event(edge * 2, outcome="rejected", codes=["E306"], suite="suite-practice")
    assert stale([practice]) is None
    assert stale([]) is None


def test_a_time_needs_a_time_zone(rules, event):
    naive = datetime(2027, 2, 1)
    with pytest.raises(ValueError, match="time zone"):
        quotas.scored_quota([event()], rules, **ALICE, now=naive)
    with pytest.raises(ValueError, match="time zone"):
        quotas.daily_quota([], rules, now=naive)
