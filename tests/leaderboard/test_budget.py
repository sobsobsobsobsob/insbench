"""What one account can take of the requests that all pull requests share (spec §14.9.11).

`Hub` stands for GitHub: it serves pull requests of any size below urllib's handling of
statuses, tells how many requests of the hour are left and refuses the rest. That the job
token has 1,000 requests an hour is GitHub's documentation from memory; the tests need
only that there is a limit. Nothing here uses the network; the accounts are invented.
"""

import email.message
import io
import json
import re
import urllib.request
import urllib.response
from collections import Counter
from datetime import timedelta
from urllib.parse import parse_qs, urlsplit

import pytest

from leaderboard import forge as fg
from leaderboard import sweep
from leaderboard.forge import GitHubForge
from leaderboard.ledger import read_rules, time_text
from leaderboard.sweep import Run
from tests.leaderboard.conftest import NOW, ROOT
from tests.leaderboard.test_forge import REPOSITORY, TOKEN, _no_network, opener  # noqa: F401

API = f"https://api.github.com/repos/{REPOSITORY}"
RUN = Run("suite-2027.1", "sweep", None, 5, 1)
MAX_FILES = 361
HONEST = [f"leaderboard/submissions/honest/{n}" for n in ("submission.json", "L0-H01.severity.npy")]
STARTED = [{"started_at": "2027-01-30T09:12:44Z", "runner_name": "runner"}]


class Hub(urllib.request.BaseHandler):
    """Serves pull requests until the requests of the hour are used up.

    Number 5000 is that of alice; the others are those of bob, or with ``crowd`` each has an
    account of its own. ``runs`` tells how many check runs without a started job one has; the
    others have one that ran.
    """

    def __init__(self, files, runs=None, budget=1000, crowd=False):
        self.files = files
        self.runs = runs or {}
        self.budget = budget
        self.crowd = crowd
        self.seen = Counter()

    def https_open(self, request):
        url = request.full_url
        self.seen[re.sub(r"[0-9]+", "N", url.partition("?")[0].removeprefix(API))] += 1
        left = self.budget - self.seen.total()
        body, following = self.answer(url) if left >= 0 else ({}, None)
        headers = email.message.Message()
        headers["X-RateLimit-Remaining"] = str(max(left, 0))
        if following:
            headers["Link"] = f'<{following}>; rel="next"'
        content = io.BytesIO(json.dumps(body).encode())
        done = urllib.response.addinfourl(content, headers, url, 200 if left >= 0 else 403)
        done.msg = "status"
        return done

    @staticmethod
    def page(url, items):
        base, _, number = url.partition("&page=")
        k = int(number or 1)
        more = f"{base}&page={k + 1}" if 100 * k < len(items) else None
        return items[100 * (k - 1) : 100 * k], more

    def pull(self, number):
        login = "alice" if number == 5000 else f"user-{number}" if self.crowd else "bob"
        user_id = {"alice": 7, "bob": 8}.get(login, 100 + number)
        return {
            "number": number,
            "state": "open",
            "draft": False,
            "user": {"login": login, "id": user_id},
            "head": {"sha": f"{number:040x}", "repo": {"full_name": f"{login}/repo"}},
            "author_association": "NONE",
            "labels": [],
            "created_at": "2027-01-01T00:00:00Z",
        }

    def answer(self, url):
        if "/pulls?" in url:
            return self.page(url, [self.pull(number) for number in sorted(self.files)])
        if "/files?" in url:
            names = self.files[int(re.search(r"/pulls/([0-9]+)/", url)[1])]
            return self.page(url, [{"filename": name, "status": "added"} for name in names])
        if "/pulls/" in url:
            number = int(url.rpartition("/")[2])
            return {**self.pull(number), "changed_files": len(self.files[number])}, None
        if "/submission-check.yml/runs" in url:
            return self.check_runs(
                {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
            ), None
        if "/jobs?" in url:
            number = int(re.search(r"/runs/([0-9]+)/", url)[1]) // 10_000
            return {"jobs": [] if number in self.runs else STARTED}, None
        if "/users/" in url:
            return {"created_at": "2019-01-01T00:00:00Z"}, None
        raise AssertionError(f"not served: {url}")

    def check_runs(self, query):
        """Serve a page of the runs, the newest first, of one head commit or of all."""
        if "head_sha" in query:
            numbers = [int(query["head_sha"], 16)]
        else:
            numbers = sorted(self.files, reverse=True)
        listed = [(n, k) for n in numbers for k in reversed(range(self.runs.get(n, 1)))]
        first = 100 * (int(query.get("page", 1)) - 1)
        page = []
        for number, k in listed[first : first + 100]:
            pull = self.pull(number)
            page.append(
                {
                    "id": 10_000 * number + k,
                    "head_sha": pull["head"]["sha"],
                    "head_repository": pull["head"]["repo"],
                    "actor": pull["user"],
                    "status": "completed",
                    "conclusion": "failure",
                    "event": "pull_request",
                    "created_at": time_text(NOW - timedelta(days=1) + timedelta(seconds=number)),
                }
            )
        return {"total_count": len(listed), "workflow_runs": page}


@pytest.fixture
def decide(tmp_path):
    """Return a function that plans on a hub: candidates, decisions and the requests used."""

    def plan(hub):
        forge = GitHubForge(REPOSITORY, TOKEN, workdir=tmp_path / "work", keep=300)
        forge._opener = opener(hub)
        forge._pause = lambda seconds: None
        candidates, decisions = sweep.plan(
            forge,
            RUN,
            ledger=tmp_path / "ledger",
            rules=read_rules(ROOT / "leaderboard" / "rules", RUN.suite),
            max_files=MAX_FILES,
            now=NOW,
        )
        return (
            [candidate.pull_request for candidate in candidates],
            [sweep._codes(decision) for decision in decisions],
        )

    return plan


def test_large_pull_requests_that_are_no_submissions(decide, capfd):
    many = [f"notes/{k}" for k in range(3000)]
    hub = Hub({**dict.fromkeys(range(1, 35), many), 5000: HONEST})
    assert decide(hub) == ([5000], [])
    assert hub.seen["/pulls/N/files"] == 34 * 4 + 1  # 362 names are four pages, not thirty
    assert hub.seen["/pulls/N"] == 1  # of the honest one: the others need no second look
    assert hub.seen.total() < 150
    assert capfd.readouterr().out.count("files are no submission") == 34


def test_large_pull_requests_in_the_directory_of_submissions(decide):
    many = [f"leaderboard/submissions/spam/{k}" for k in range(3000)]
    hub = Hub({**dict.fromkeys(range(1, 35), many), 5000: HONEST}, crowd=True)
    candidates, decisions = decide(hub)
    assert candidates == [5000]
    assert decisions == [f"{number} rejected E103" for number in range(1, 35)]
    assert hub.seen.total() < 200


def test_large_pull_requests_of_one_account(decide):
    """After its tenth rejection an account costs no more requests."""
    many = [f"leaderboard/submissions/spam/{k}" for k in range(3000)]
    hub = Hub({**dict.fromkeys(range(1, 35), many), 5000: HONEST})
    candidates, decisions = decide(hub)
    assert candidates == [5000]
    assert decisions == [
        *(f"{number} rejected E103" for number in range(1, 11)),
        *(f"{number} deferred E503" for number in range(11, 35)),
    ]
    assert hub.seen["/pulls/N/files"] == 10 * 4 + 1
    assert hub.seen["/pulls/N"] == 10 + 1


def test_check_runs_without_number(decide):
    spam = ["leaderboard/submissions/spam/submission.json"]
    hub = Hub({1: spam, 5000: HONEST}, runs={1: 990})
    assert decide(hub) == ([5000], ["1 deferred E504"])
    assert hub.seen["/actions/runs/N/jobs"] == 5 + 1
    assert hub.seen.total() < 30


def test_one_listing_of_the_check_runs_serves_the_queue(decide):
    spam = {n: ["leaderboard/submissions/spam/submission.json"] for n in range(1, 150)}
    hub = Hub({**spam, 5000: HONEST}, crowd=True)
    assert decide(hub) == ([*range(1, 21)], [])
    assert hub.seen["/actions/workflows/submission-check.yml/runs"] == 2


def test_the_lookups_of_check_runs_leave_requests_for_the_rest(decide, capfd):
    """Many accounts with many runs each: the first of the queue are decided all the same."""
    spam = {n: ["leaderboard/submissions/spam/submission.json"] for n in range(1, 400)}
    hub = Hub({**spam, 5000: HONEST}, runs=dict.fromkeys(range(100, 400), 990), crowd=True)
    assert decide(hub) == ([*range(1, 21)], [])
    assert hub.seen["/actions/workflows/submission-check.yml/runs"] == fg._RUN_REQUESTS
    assert "5000 waits: its check runs could not be read" in capfd.readouterr().out


class Moving(Hub):
    """One account makes 60 more check runs after the first page of all runs was read."""

    def check_runs(self, query):
        if query.get("page") == "2":
            self.runs[210] += 60
        return super().check_runs(query)


def test_new_check_runs_do_not_make_the_queue_wait(decide, capfd):
    """Attack: the listing of all runs, nearly as long as the budget, is useless in the end."""
    spam = {n: ["leaderboard/submissions/spam/submission.json"] for n in range(1, 211)}
    hub = Moving({**spam, 5000: HONEST}, runs={n: 94 + (n > 100) for n in spam})
    candidates, _ = decide(hub)
    assert candidates == [5000]
    assert hub.seen["/actions/workflows/submission-check.yml/runs"] == fg._RUN_REQUESTS
    assert "5000 waits" not in capfd.readouterr().out


def test_a_plan_leaves_requests_for_the_jobs_that_follow(decide, capfd):
    """What was decided is recorded, so the next run starts behind it."""
    spam = {n: [f"leaderboard/submissions/{k}/x" for k in "ab"] for n in range(1, 600)}
    hub = Hub({**spam, 5000: HONEST}, crowd=True)
    candidates, decisions = decide(hub)
    assert candidates == []
    assert decisions == [f"{number} rejected E402" for number in range(1, len(decisions) + 1)]
    assert 300 < len(decisions) < 400
    assert hub.seen.total() == 701  # 299 are left: fewer than 300, so nothing more is asked
    said = capfd.readouterr().out
    assert "this step has used its share of the requests: the other pull requests wait" in said


def test_the_step_plan_keeps_requests(monkeypatch, tmp_path):
    monkeypatch.setenv("GITHUB_REPOSITORY", REPOSITORY)
    assert sweep.open_forge(None, tmp_path)._keep == 0
    assert sweep.open_forge(None, tmp_path, keep=300)._keep == sweep._KEPT_REQUESTS == 300
