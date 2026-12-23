"""The forge protocol: `GitHubForge` against recorded answers, `LocalForge` as its equal.

Nothing here uses the network. The answers in ``data/github.json`` stand for the REST
interface: they are served below urllib's handling of statuses and redirects, so that the
whole client runs, and a request that is not in the file fails the test. Head commits are
fetched from bare repositories in temporary directories. Every account is invented.
"""

import dataclasses
import email.message
import io
import json
import os
import shutil
import socket
import subprocess
import urllib.error
import urllib.request
import urllib.response
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from leaderboard import forge as fg
from leaderboard.forge import (
    ChangedFile,
    CheckRun,
    ForgeError,
    ForgeUnavailableError,
    GitHubForge,
    LocalForge,
    PullRequest,
    TreeEntry,
)

REPOSITORY = "owner/repo"
API = "https://api.github.com"
TOKEN = "an-invented-token"
ANSWERS = Path(__file__).parent / "data" / "github.json"
HEAD = {number: str(number) * 40 for number in (3, 5, 8, 9)}
DIRECTORY = "leaderboard/submissions/ridge-glm-v2"
RUNS = f"{API}/repos/{REPOSITORY}/actions/workflows/submission-check.yml/runs"


# --- recorded answers ------------------------------------------------------------------


class Recorded(urllib.request.BaseHandler):
    """Answers https requests from a list of exchanges and keeps the requests."""

    def __init__(self, exchanges):
        self.answers = {}
        for item in exchanges:
            self.answers.setdefault((item["method"], item["url"]), []).append(item)
        self.requests = []

    def https_open(self, request):
        self.requests.append(request)
        listed = self.answers.get((request.get_method(), request.full_url))
        if listed is None:
            raise AssertionError(f"not recorded: {request.get_method()} {request.full_url}")
        item = listed.pop(0) if len(listed) > 1 else listed[0]
        if "error" in item:
            raise item["error"]
        headers = email.message.Message()
        for name in ("Link", "Location"):
            if name.lower() in item:
                headers[name] = item[name.lower()]
        content = item["body"]
        data = content if isinstance(content, bytes) else json.dumps(content).encode()
        answer = urllib.response.addinfourl(
            io.BytesIO(data), headers, request.full_url, item["status"]
        )
        answer.msg = "status"
        return answer


def opener(heard):
    """Return the opener of the client with the recorded answers in place of the network.

    ``build_opener`` would keep urllib's own https handler, which comes first and connects.
    """
    made = urllib.request.OpenerDirector()
    for handler in (
        fg._NoRedirects(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
        heard,
    ):
        made.add_handler(handler)
    return made


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Fail on any connection, should a test reach the real client."""

    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def recorded():
    return json.loads(ANSWERS.read_text(encoding="ascii"))


@pytest.fixture
def github(tmp_path):
    """Return a maker of a `GitHubForge` that hears the given answers and never waits."""

    def make(exchanges, **options):
        made = GitHubForge(REPOSITORY, TOKEN, workdir=tmp_path / "work", **options)
        made.heard = Recorded(exchanges)
        made._opener = opener(made.heard)
        made.pauses = []
        made._pause = made.pauses.append
        return made

    return make


def answer(path, body=None, status=200, method="GET", **more):
    url = f"{API}/repos/{REPOSITORY}{path}"
    return {
        "method": method,
        "url": url,
        "status": status,
        "body": {} if body is None else body,
        **more,
    }


REPOSITORY_ANSWERS = answer("", {"full_name": REPOSITORY})


# --- one scenario for both forges ------------------------------------------------------

PULLS = {
    3: PullRequest(
        number=3,
        state="open",
        draft=False,
        head_sha=HEAD[3],
        head_repo="alice/repo",
        user_login="alice",
        user_id=1234567,
        author_association="NONE",
        labels=frozenset({"leaderboard:allow-new-account", "question"}),
        created_at=datetime(2027, 1, 10, 8, tzinfo=UTC),
    ),
    5: PullRequest(
        number=5,
        state="open",
        draft=True,
        head_sha=HEAD[5],
        head_repo="bob/repo",
        user_login="bob",
        user_id=7654321,
        author_association="CONTRIBUTOR",
        labels=frozenset(),
        created_at=datetime(2027, 1, 30, 9, 12, 44, tzinfo=UTC),
    ),
    8: PullRequest(
        number=8,
        state="closed",
        draft=False,
        head_sha=HEAD[8],
        head_repo=None,
        user_login="mallory",
        user_id=5550001,
        author_association="NONE",
        labels=frozenset(),
        created_at=datetime(2027, 1, 30, 9, 12, 44, tzinfo=UTC),
    ),
    9: PullRequest(
        number=9,
        state="open",
        draft=False,
        head_sha=HEAD[9],
        head_repo=None,
        user_login="ghost",
        user_id=10137,
        author_association="NONE",
        labels=frozenset(),
        created_at=datetime(2027, 1, 31, 23, 59, 59, tzinfo=UTC),
    ),
}
FILES = [
    ChangedFile(f"{DIRECTORY}/L0-H01.frequency.npy", "added"),
    ChangedFile(f"{DIRECTORY}/submission.json", "added"),
    ChangedFile("README.md", "modified"),
    ChangedFile("docs/new.md", "renamed"),
]


def check(run_id, login, status, conclusion, head_repo=...):
    repository = f"{login}/repo" if head_repo is ... else head_repo
    at = datetime(2027, 1, 10, 8, tzinfo=UTC) + timedelta(seconds=run_id - 100)
    return CheckRun(run_id, HEAD[3], repository, login, status, conclusion, at)


CHECKS = [
    check(107, "alice", "in_progress", None),
    check(106, "alice", "completed", "action_required"),
    check(105, "alice", "completed", "failure"),
    check(104, "bob", "completed", "success"),
    check(103, "alice", "completed", "success"),
    check(102, "alice", "completed", "success"),
    check(101, "mallory", "completed", "success", None),
]
"""The runs of pull request 3, whoever started them."""
STARTED = {105: False, 104: True, 103: True, 101: False}
"""Whether a job of a run ever ran."""


@pytest.fixture
def local(tmp_path):
    root = tmp_path / "local"
    made = LocalForge(root)
    subprocess.run(["git", "init", "--quiet", "--bare", str(root / "base.git")], check=True)
    main = commit(root / "base.git", {"README.md": b"main\n"}, "refs/heads/main")
    made.main = main
    for pull in PULLS.values():
        made.register(pull, FILES if pull.number == 3 else [])
    for run in CHECKS:
        made.register_run(run, job_started=STARTED.get(run.run_id, True))
    made.register_run(dataclasses.replace(CHECKS[-1], run_id=90, head_sha=HEAD[5]))
    made.register_account("alice", datetime(2019, 3, 4, 5, 6, 7, tzinfo=UTC))
    return made


def scenario(forge):
    """Return what a forge says about the scenario, reads before writes."""
    seen = {
        "open": list(forge.open_pull_requests()),
        "one": [forge.pull_request(3), forge.pull_request(8)],
        "files": forge.changed_files(3),
        "checks": forge.check_runs([PULLS[3], PULLS[9]]),
        "no pull requests": forge.check_runs([]),
        "started": {n: forge.job_started(check(n, "alice", "completed", None)) for n in STARTED},
        "accounts": [forge.account_created("alice"), forge.account_created("nobody")],
        "branches": [forge.branch_head("main") is None, forge.branch_head("leaderboard-data")],
    }
    with pytest.raises(ForgeError) as missing:
        forge.pull_request(404)
    assert not isinstance(missing.value, ForgeUnavailableError)
    forge.comment(3, "Hello \u00e9")
    seen["closed"] = forge.close(3)
    return seen


def test_github_and_local_say_the_same(github, recorded, local):
    far = github(recorded)
    expected = {
        "open": [PULLS[3], PULLS[5], PULLS[9]],
        "one": [PULLS[3], PULLS[8]],
        "files": FILES,
        "checks": {3: CHECKS, 9: []},
        "no pull requests": {},
        "started": STARTED,
        "accounts": [datetime(2019, 3, 4, 5, 6, 7, tzinfo=UTC), None],
        "branches": [False, None],
        "closed": dataclasses.replace(PULLS[3], state="closed"),
    }
    assert scenario(far) == expected
    assert scenario(local) == expected
    assert far.branch_head("main") == "a" * 40
    assert local.branch_head("main") == local.main
    assert local.comments(3) == ["Hello \u00e9"]
    assert local.comments(5) == []
    assert local.reopen(3) == PULLS[3]
    assert local.changed_files(3) == FILES
    assert local.pull_request(3) == PULLS[3]


def test_requests_of_github(github, recorded):
    forge = github(recorded)
    scenario(forge)
    for request in forge.heard.requests:
        assert request.get_header("Accept") == "application/vnd.github+json"
        assert request.get_header("X-github-api-version") == "2022-11-28"
        assert request.unredirected_hdrs["Authorization"] == f"Bearer {TOKEN}"
        assert "Authorization" not in request.headers  # never carried to another address
        assert request.full_url.startswith(f"{API}/")
    asked = [(request.get_method(), request.full_url) for request in forge.heard.requests]
    assert len(asked) == len(set(asked))
    # One listing for all pull requests, and jobs only when they are asked for.
    assert [url for _, url in asked if url.startswith(RUNS)] == [f"{RUNS}?per_page=100"]
    jobs = [url for _, url in asked if "/jobs" in url]
    assert [url.split("/")[-2] for url in jobs] == ["105", "104", "103", "101"]
    writes = {r.get_method(): json.loads(r.data) for r in forge.heard.requests if r.data}
    assert writes == {"POST": {"body": "Hello \u00e9"}, "PATCH": {"state": "closed"}}
    assert repr(forge) == "GitHubForge('owner/repo')"
    assert forge.pauses == []


def test_reopen_and_public_reads(github, recorded, tmp_path):
    done = next(item for item in recorded if item["method"] == "PATCH")
    done["body"]["state"] = "open"
    forge = github([done])
    assert forge.reopen(3) == PULLS[3]
    assert json.loads(forge.heard.requests[0].data) == {"state": "open"}
    forge = GitHubForge(REPOSITORY, "", workdir=tmp_path)
    forge._opener = opener(heard := Recorded(recorded))
    forge.pull_request(3)
    assert "Authorization" not in heard.requests[0].unredirected_hdrs


def test_at_most_3000_files(github, monkeypatch):
    monkeypatch.setattr(fg, "MAX_CHANGED_FILES", 3)
    path = "/pulls/3/files?per_page=100"
    listed = [{"filename": f"f{k}", "status": "added"} for k in range(2)]
    pages = [
        answer(f"{path}{more}", listed, link=f'<{API}/repos/{REPOSITORY}{path}&page=2>; rel="next"')
        for more in ("", "&page=2")
    ]
    forge = github(pages)
    assert [file.path for file in forge.changed_files(3)] == ["f0", "f1", "f0"]
    assert len(forge.heard.requests) == 2


def test_no_more_files_are_read_than_are_needed(github, local):
    path = "/pulls/3/files?per_page=100"
    listed = [{"filename": f"f{k}", "status": "added"} for k in range(100)]
    link = f'<{API}/repos/{REPOSITORY}{path}&page=2>; rel="next"'
    forge = github([answer(path, listed, link=link)])  # page 2 is not recorded
    assert [file.path for file in forge.changed_files(3, 38)] == [f"f{k}" for k in range(38)]
    assert local.changed_files(3, 2) == FILES[:2]


def test_the_number_of_changed_files(github, recorded, local):
    item = next(item for item in recorded if item["url"].endswith("/pulls/3"))
    item["body"]["changed_files"] = 4321
    assert github([item]).pull_request(3).n_files == 4321
    item["body"]["changed_files"] = "4321"
    forge_error(lambda: github([item]).pull_request(3), "unexpected form")
    del item["body"]["changed_files"]
    assert github([item]).pull_request(3).n_files is None  # as in a list of GitHub
    assert local.pull_request(3).n_files == len(FILES)


def test_endless_and_foreign_pages(github):
    path = "/pulls/3/files?per_page=100"
    itself = f'<{API}/repos/{REPOSITORY}{path}>; rel="next"'
    forge = github([answer(path, [], link=itself)])
    forge_error(lambda: forge.changed_files(3), "more than 100 pages")
    for url in ("https://example.com/x", f"{API}.example.com/x", "http://api.github.com/x"):
        forge = github([answer(path, [], link=f'<{url}>; rel="next"')])
        forge_error(lambda forge=forge: forge.changed_files(3), "another host")
        assert len(forge.heard.requests) == 1


# --- failures of GitHub ----------------------------------------------------------------


def forge_error(call, fragment, *, unavailable=False, status=None):
    with pytest.raises(ForgeError) as caught:
        call()
    error = caught.value
    assert isinstance(error, ForgeUnavailableError) == unavailable
    assert fragment in str(error)
    assert error.status == status
    assert error.__cause__ is None
    assert TOKEN not in repr(error)
    return error


@pytest.mark.parametrize("status", [404, 410, 422, 451])
def test_a_refused_read_is_tried_once(github, status):
    forge = github([answer("/pulls/3", {"message": "a secret of GitHub"}, status)])
    error = forge_error(
        lambda: forge.pull_request(3), f"pull 3: HTTP status {status}", status=status
    )
    assert "secret" not in str(error)
    assert len(forge.heard.requests) == 1


@pytest.mark.parametrize("status", [401, 403, 429])
def test_a_refused_token_says_nothing_about_a_pull_request(github, status):
    forge = github([answer("/pulls/3", {}, status)])
    forge_error(lambda: forge.pull_request(3), "not available", unavailable=True, status=status)
    assert forge.pauses == []


def test_a_server_error_is_that_of_the_pull_request_if_the_repository_answers(github):
    broken = answer("/pulls/3/files?per_page=100", {}, 502)
    forge = github([broken, REPOSITORY_ANSWERS])
    forge_error(lambda: forge.changed_files(3), "HTTP status 502", status=502)
    assert forge.pauses == [2.0, 4.0]
    assert len(forge.heard.requests) == 4
    forge = github([broken, answer("", {}, 502)])
    forge_error(lambda: forge.changed_files(3), "not available", unavailable=True, status=502)


@pytest.mark.parametrize(
    "error", [urllib.error.URLError("no route"), TimeoutError(), ConnectionResetError()]
)
def test_no_answer(github, error):
    forge = github([answer("/pulls/3", error=error)])
    forge_error(lambda: forge.pull_request(3), "not available", unavailable=True)
    assert len(forge.heard.requests) == 3


def test_a_read_recovers_and_a_write_is_not_repeated(github, recorded):
    good = next(item for item in recorded if item["url"].endswith("/pulls/3"))
    lost = answer("/pulls/3", error=TimeoutError())
    assert github([lost, answer("/pulls/3", {}, 503), good]).pull_request(3) == PULLS[3]
    for call, method, path in (
        (lambda forge: forge.close(3), "PATCH", "/pulls/3"),
        (lambda forge: forge.comment(3, "x"), "POST", "/issues/3/comments"),
    ):
        forge = github([answer(path, method=method, error=TimeoutError())])
        forge_error(lambda forge=forge, call=call: call(forge), "not available", unavailable=True)
        assert len(forge.heard.requests) == 1


def test_an_account_that_cannot_be_read_is_unknown_but_an_outage_is_not(github):
    url = f"{API}/users/nobody"
    exchange = {"method": "GET", "url": url, "status": 404, "body": {}}
    assert github([exchange]).account_created("nobody") is None
    assert github([{**exchange, "status": 200}]).account_created("nobody") is None
    forge = github([{**exchange, "status": 403}])
    forge_error(lambda: forge.account_created("nobody"), "an account", unavailable=True, status=403)
    quoted = {**exchange, "url": f"{API}/users/a%2F..%3Fb"}
    assert github([quoted]).account_created("a/..?b") is None


# --- the check runs --------------------------------------------------------------------


def heads(n):
    """Return pull requests 1 to n of as many accounts, each with a head commit of its own."""
    return [
        dataclasses.replace(
            PULLS[3], number=k, head_sha=f"{k:040x}", user_login=f"user-{k}", user_id=k
        )
        for k in range(1, n + 1)
    ]


def run_of(pull, run_id, *, login=None, **changes):
    login = login or pull.user_login
    return {
        "id": run_id,
        "event": "pull_request",
        "head_sha": pull.head_sha,
        "head_repository": {"full_name": f"{login}/repo"},
        "actor": {"login": login, "id": 1},
        "status": "completed",
        "conclusion": "success",
        "created_at": "2027-01-10T08:00:05Z",
        **changes,
    }


def runs_page(query, runs, total=None, **more):
    """Return the recorded answer to one listing of check runs."""
    body = {"total_count": len(runs) if total is None else total, "workflow_runs": runs}
    exchange = {"method": "GET", "url": f"{RUNS}?{query}per_page=100", "status": 200, "body": body}
    return {**exchange, **more}


def head_page(pull, runs, total=None, actor="", **more):
    actor = f"&actor={actor}" if actor else ""
    query = f"head_sha={pull.head_sha}&event=pull_request{actor}&"
    return runs_page(query, runs, total, **more)


def ids_of(found):
    return {number: [run.run_id for run in runs] for number, runs in found.items()}


def test_one_listing_serves_every_pull_request(github):
    """GitHub is asked for all runs of the workflow if that takes no more requests."""
    first, second, third = heads(3)
    runs = [run_of(first, 1000 - k) for k in range(100)]
    last = [run_of(second, 7), run_of(third, 6, event="push"), run_of(second, 5)]
    forge = github([runs_page("", runs, 103), runs_page("page=2&", last, 103)])
    found = ids_of(forge.check_runs([third, second, first]))
    assert found == {3: [], 2: [7, 5], 1: list(range(1000, 900, -1))}
    assert len(forge.heard.requests) == 2


def test_each_head_is_asked_for_when_the_workflow_has_more_runs(github):
    """After a year the listing of all runs is longer than the queue."""
    first, second = heads(2)
    pages = [runs_page("", [run_of(first, 900)] * 100, 201)]
    pages += [head_page(first, [run_of(first, 900)]), head_page(second, [run_of(second, 4)])]
    forge = github(pages)
    assert ids_of(forge.check_runs([first, second])) == {1: [900], 2: [4]}
    assert len(forge.heard.requests) == 3
    forge = github(pages[1:])  # for one pull request its own runs are the shorter listing
    assert ids_of(forge.check_runs([first])) == {1: [900]}


def test_the_listing_of_all_runs_takes_half_of_the_requests_at_most(github, monkeypatch):
    """It can turn out useless, and the other way must still reach the first of the queue."""
    monkeypatch.setattr(fg, "_RUN_REQUESTS", 4)
    pulls = heads(5)
    two = [runs_page("", [run_of(pulls[0], 9)] * 100, 200), runs_page("page=2&", [], 200)]
    each = [head_page(pull, [run_of(pull, pull.number)]) for pull in pulls]
    forge = github([*two, *each])
    assert ids_of(forge.check_runs(pulls)) == {1: [9, 1], 2: [2]}  # two pages, then two heads
    forge = github([runs_page("", [run_of(pulls[0], 9)] * 100, 201), *each])
    assert ids_of(forge.check_runs(pulls)) == {1: [9, 1], 2: [2], 3: [3]}


def test_a_listing_that_moved_while_it_was_read_is_not_used(github):
    """A new run pushes the oldest one behind the last page: it could be the first of a head."""
    first, second = heads(2)
    newest = [run_of(first, 1000 - k) for k in range(100)]
    moved = [newest[-1], *[run_of(second, 899 - k) for k in range(99)]]  # 800 is not there
    forge = github(
        [
            runs_page("", newest, 200),
            runs_page("page=2&", moved, 201),
            head_page(first, newest),
            head_page(second, [run_of(second, 899 - k) for k in range(100)]),
        ]
    )
    assert ids_of(forge.check_runs([first, second]))[2][-1] == 800
    assert len(forge.heard.requests) == 4


def test_runs_of_others_do_not_hide_those_of_the_author(github):
    """Anyone can push the public commit to a fork and make runs for it, without number."""
    [pull] = heads(1)
    flood = [run_of(pull, 1000 - k, login="mallory") for k in range(100)]
    own = run_of(pull, 3)
    forge = github([head_page(pull, flood, 990), head_page(pull, [own], actor="user-1")])
    assert ids_of(forge.check_runs([pull])) == {1: [*range(1000, 900, -1), 3]}
    assert len(forge.heard.requests) == 2


def test_an_answer_about_one_pull_request_leaves_the_others_alone(github, capsys):
    first, second, third = heads(3)
    lost = head_page(second, [], status=422)
    odd = head_page(third, [run_of(third, 5, created_at=None)])
    forge = github([runs_page("", [], 999), head_page(first, [run_of(first, 9)]), lost, odd])
    assert ids_of(forge.check_runs([first, second, third])) == {1: [9]}
    assert capsys.readouterr().out.splitlines() == [
        "2: the check runs: HTTP status 422",
        "3: the check runs: GitHub answered in an unexpected form",
    ]
    # An odd run in the listing of all runs does not stop the others either.
    bad = [run_of(first, 9), run_of(second, 8, status=None)]
    forge = github([runs_page("", bad), head_page(first, bad[:1]), head_page(second, bad[1:])])
    assert ids_of(forge.check_runs([first, second])) == {1: [9]}
    refused = github([runs_page("", [], status=403)])
    forge_error(
        lambda: refused.check_runs([first, second]), "not available", unavailable=True, status=403
    )


def test_the_requests_for_check_runs_are_bounded(github, monkeypatch):
    """Those that come first are looked up; the others are not in the answer."""
    monkeypatch.setattr(fg, "_RUN_REQUESTS", 4)
    pulls = heads(9)
    pages = [head_page(pull, [run_of(pull, pull.number)]) for pull in pulls]
    pages[1] = head_page(pulls[1], [], 101)  # needs a second request
    pages.append(head_page(pulls[1], [], actor="user-2"))
    forge = github([runs_page("", [], 401), *pages])
    assert ids_of(forge.check_runs(pulls)) == {1: [1], 2: []}
    assert len(forge.heard.requests) == 4
    pages[2] = head_page(pulls[2], [], 101)
    forge = github([runs_page("", [], 401), pages[0], pages[3], pages[2]])
    order = [pulls[0], pulls[3], pulls[2]]  # the last request does not settle the third
    assert ids_of(forge.check_runs(order)) == {1: [1], 4: [4]}


def test_a_missing_workflow_concerns_every_pull_request(github):
    for exchange in (head_page(PULLS[3], [], status=404), runs_page("", [], status=404)):
        forge = github([exchange])
        pulls = [PULLS[3]] if "head_sha" in exchange["url"] else [PULLS[3], PULLS[9]]
        forge_error(
            lambda forge=forge, pulls=pulls: forge.check_runs(pulls),
            "submission-check.yml",
            unavailable=True,
        )


@pytest.mark.skipif(os.name == "nt", reason="git serves the branch on ubuntu-24.04 only")
def test_a_branch_is_read_without_the_rest_interface(github, tmp_path):
    """A run whose requests are used up must still record what it decided."""
    base = tmp_path / "served" / f"{REPOSITORY}.git"
    base.parent.mkdir(parents=True)
    subprocess.run(["git", "init", "--quiet", "--bare", str(base)], check=True)
    head = commit(base, {"README.md": b"main\n"}, "refs/heads/main")
    commit(base, {"x": b"x"}, "refs/heads/other/refs/heads/leaderboard-data")
    refused = [answer(f"/git/ref/heads/{name}", {}, 403) for name in ("main", "leaderboard-data")]
    forge = github(refused, git=(tmp_path / "served").as_uri())
    assert forge.branch_head("main") == head
    assert forge.branch_head("leaderboard-data") is None
    base.rename(tmp_path / "gone")
    forge_error(lambda: forge.branch_head("main"), "does not answer", unavailable=True)


def test_redirects_are_refused(github):
    moved = answer("/pulls/3", {}, 302, location="https://example.com/pulls/3")
    forge = github([moved])
    forge_error(lambda: forge.pull_request(3), "HTTP status 302", status=302)
    assert len(forge.heard.requests) == 1  # nothing was asked of the other host


@pytest.mark.parametrize(
    "body",
    [
        b"<html>",
        b"\xff",
        [],
        {"number": 3},
        {"number": "3", "state": "open"},
    ],
)
def test_answers_of_another_form(github, body):
    url = f"{API}/repos/{REPOSITORY}/pulls/3"
    forge = github([{"method": "GET", "url": url, "status": 200, "body": body}])
    with pytest.raises(ForgeError, match=r"JSON|unexpected form") as caught:
        forge.pull_request(3)
    assert not isinstance(caught.value, ForgeUnavailableError)
    assert caught.value.__cause__ is None


@pytest.mark.parametrize("change", ["head_sha", "created_at", "labels", "draft"])
def test_a_pull_request_with_a_strange_value(github, recorded, change):
    item = next(item for item in recorded if item["url"].endswith("/pulls/3"))
    document = item["body"]
    if change == "head_sha":
        document["head"]["sha"] = "--upload-pack=x"
    else:
        document[change] = {"created_at": "yesterday", "labels": [{}], "draft": 1}[change]
    forge_error(lambda: github([item]).pull_request(3), "unexpected form")


def test_an_answer_without_end(github, monkeypatch):
    monkeypatch.setattr(fg, "_MAX_ANSWER", 10)
    forge = github([answer("/pulls/3", {"message": "x" * 100})])
    forge_error(lambda: forge.pull_request(3), "too many bytes")


def test_the_opener_of_the_client_refuses_redirects(tmp_path):
    handlers = GitHubForge(REPOSITORY, TOKEN, workdir=tmp_path)._opener.handlers
    redirecting = [h for h in handlers if isinstance(h, urllib.request.HTTPRedirectHandler)]
    assert [type(handler) for handler in redirecting] == [fg._NoRedirects]


def test_arguments_of_the_forge(tmp_path):
    for repository in ("owner", "owner/repo/x", "../x", "owner/re po", ""):
        with pytest.raises(ValueError, match="owner/name"):
            GitHubForge(repository, TOKEN, workdir=tmp_path)
    with pytest.raises(ValueError, match="https"):
        GitHubForge(REPOSITORY, TOKEN, workdir=tmp_path, api="http://api.github.com")


# --- head commits ----------------------------------------------------------------------


def git(directory, *arguments, data=None, **environment):
    values = {"NAME": "test", "EMAIL": "test", "DATE": "1800000000 +0000"}
    who = {f"GIT_{r}_{f}": v for r in ("AUTHOR", "COMMITTER") for f, v in values.items()}
    done = subprocess.run(
        ["git", "-C", str(directory), *arguments],
        check=True,
        capture_output=True,
        input=data,
        env={**os.environ, **who, **environment},
    )
    return done.stdout.decode().strip()


def commit(base, files, reference, modes=None):
    """Point a reference at a new commit with the given files, made without a working tree."""
    lines = [f"commit {reference}\nmark :1\ncommitter t <t> 1800000000 +0000\ndata 0\n".encode()]
    for path, content in files.items():
        mode = (modes or {}).get(path, "100644")
        place = "".join(f"\\{byte:03o}" for byte in path.encode("utf-8", "surrogateescape"))
        if mode == "160000":
            lines.append(f'M {mode} {"1" * 40} "{place}"\n'.encode())
        else:
            lines.append(f'M {mode} inline "{place}"\ndata {len(content)}\n'.encode())
            lines.append(content + b"\n")
    lines.append(b"get-mark :1\n")
    script = b"".join([f"reset {reference}\n\n".encode(), *lines])
    return git(base, "fast-import", "--quiet", "--force", data=script)


HOSTILE = {
    f"{DIRECTORY}/submission.json": b'{"schema": 1}',
    f"{DIRECTORY}/run.sh": b"#!/bin/sh\n",
    f"{DIRECTORY}/link": b"/etc/passwd",
    f"{DIRECTORY}/module": b"",
    f"{DIRECTORY}/sub/inner.txt": b"inner",
    f"{DIRECTORY}/new\nline\t`x`": b"odd",
    f"{DIRECTORY}/\udcff\u202e": b"not UTF-8",
    f"{DIRECTORY}/small.npy": b"s" * (fg.BLOB_LIMIT - 1),
    f"{DIRECTORY}/large.npy": b"l" * fg.BLOB_LIMIT,
    f"{DIRECTORY}-other/submission.json": b"{}",
    ".gitattributes": b"* filter=evil\n",
}
MODES = {
    f"{DIRECTORY}/run.sh": "100755",
    f"{DIRECTORY}/link": "120000",
    f"{DIRECTORY}/module": "160000",
}


@pytest.fixture(params=["github", "local"])
def fetching(request, tmp_path, local, github):
    """Return each forge over a bare repository, and that repository."""
    if os.name == "nt":
        pytest.skip("head commits are fetched on ubuntu-24.04 only")
    if request.param == "local":
        return local, local.root / "base.git"
    base = tmp_path / "served" / f"{REPOSITORY}.git"
    base.parent.mkdir(parents=True)
    subprocess.run(["git", "init", "--quiet", "--bare", str(base)], check=True)
    # What github.com allows; LocalForge sets it for itself.
    git(base, "config", "uploadpack.allowFilter", "true")
    git(base, "config", "uploadpack.allowAnySHA1InWant", "true")
    commit(base, {"README.md": b"main\n"}, "refs/heads/main")
    return github([], git=(tmp_path / "served").as_uri()), base


def test_a_head_commit_is_read_as_data(fetching, monkeypatch, tmp_path):
    forge, base = fetching
    head = commit(base, HOSTILE, "refs/pull/3/head", MODES)
    # The configuration of the user must not take part.
    evil = tmp_path / "evil.config"
    evil.write_text('[core]\n\thooksPath = /nonexistent\n[alias]\n\tfetch = "!false"\n[bad\n')
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(evil))
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "elsewhere"))
    entries = {entry.name: entry for entry in forge.fetch_tree(head, DIRECTORY)}
    assert {name: (entry.mode, entry.kind) for name, entry in entries.items()} == {
        "submission.json": ("100644", "blob"),
        "run.sh": ("100755", "blob"),
        "link": ("120000", "blob"),
        "module": ("160000", "commit"),
        "sub": ("040000", "tree"),
        "new\nline\t`x`": ("100644", "blob"),
        "\udcff\u202e": ("100644", "blob"),
        "small.npy": ("100644", "blob"),
        "large.npy": ("100644", "blob"),
    }
    assert forge.blob_size(entries["submission.json"]) == 13
    assert forge.read_blob(entries["submission.json"], 13) == b'{"schema": 1}'
    assert forge.read_blob(entries["link"], 100) == b"/etc/passwd"
    assert forge.read_blob(entries["\udcff\u202e"], 100) == b"not UTF-8"
    small, large = entries["small.npy"], entries["large.npy"]
    assert forge.blob_size(small) == fg.BLOB_LIMIT - 1 == 204_799
    assert forge.read_blob(small, fg.BLOB_LIMIT) == b"s" * 204_799
    assert forge.blob_size(large) is None
    forge_error(lambda: forge.read_blob(large, 10**9), "larger than the limit")
    forge_error(lambda: forge.read_blob(small, 100), "larger than the limit")
    for name in ("sub", "module"):
        forge_error(lambda name=name: forge.blob_size(entries[name]), "only a file")
    # Nothing was checked out: the only new files are those of one bare repository.
    folders = [path for path in forge._objects._workdir.iterdir() if path.is_dir()]
    assert len(folders) == 1
    names = {path.name for path in folders[0].rglob("*")}
    assert names.isdisjoint({"submission.json", "run.sh", "link", "hooks", "index"})


def test_each_fetch_has_its_own_repository(fetching):
    forge, base = fetching
    first = commit(base, {f"{DIRECTORY}/a": b"1"}, "refs/pull/3/head")
    second = commit(base, {f"{DIRECTORY}/b": b"2"}, "refs/pull/4/head")
    [a] = forge.fetch_tree(first, DIRECTORY)
    [b] = forge.fetch_tree(second, DIRECTORY)
    assert forge.read_blob(b, 10) == b"2"
    assert forge.blob_size(a) is None
    assert forge.fetch_tree(second, "leaderboard/none") == []


def test_what_cannot_be_fetched(fetching, tmp_path):
    forge, base = fetching
    error = "the head commit cannot be fetched"
    forge_error(lambda: forge.fetch_tree("7" * 40, DIRECTORY), error)
    # git fsck refuses a tree with an entry named .git: the commit is the participant's.
    blob = git(base, "hash-object", "-w", "--stdin", data=b"x")
    line = f"100644 blob {blob}\t.git\n".encode()
    tree = git(base, "mktree", data=line)
    bad = git(base, "commit-tree", tree, data=b"bad")
    git(base, "update-ref", "refs/pull/6/head", bad)
    forge_error(lambda: forge.fetch_tree(bad, DIRECTORY), error)
    base.rename(tmp_path / "gone")
    forge_error(lambda: forge.fetch_tree(bad, DIRECTORY), "does not answer", unavailable=True)
    left = forge._objects._workdir
    assert not any(path.name.startswith("fetch-") for path in left.iterdir())


def test_the_size_of_a_fetch_is_bounded(fetching, monkeypatch):
    """The files of a head commit outside the submission are transferred too."""
    forge, base = fetching
    files = {f"other/{k}": os.urandom(20_000) for k in range(150)}
    head = commit(base, {f"{DIRECTORY}/a": b"1", **files}, "refs/pull/3/head")
    assert len(forge.fetch_tree(head, DIRECTORY)) == 1
    monkeypatch.setattr(fg, "FETCH_LIMIT", 2_000_000)
    forge_error(lambda: forge.fetch_tree(head, DIRECTORY), "the head commit cannot be fetched")
    small = commit(base, {f"{DIRECTORY}/b": b"2"}, "refs/pull/4/head")
    assert [entry.name for entry in forge.fetch_tree(small, DIRECTORY)] == ["b"]
    assert len([path for path in forge._objects._workdir.iterdir() if path.is_dir()]) == 1


def test_a_listing_is_bounded(fetching, monkeypatch):
    forge, base = fetching
    head = commit(base, {f"{DIRECTORY}/{k:03d}": b"1" for k in range(200)}, "refs/pull/3/head")
    monkeypatch.setattr(fg, "_MAX_LISTING", 10_000)
    forge_error(lambda: forge.fetch_tree(head, DIRECTORY), "lists too much")


def test_a_runner_that_cannot_fetch_is_no_fault_of_a_commit(fetching, monkeypatch):
    forge, base = fetching
    head = commit(base, {f"{DIRECTORY}/a": b"1"}, "refs/pull/3/head")
    usage = shutil.disk_usage(base)
    with monkeypatch.context() as patch:
        patch.setattr(fg.shutil, "disk_usage", lambda path: usage._replace(free=10**6))
        forge_error(lambda: forge.fetch_tree(head, DIRECTORY), "disk", unavailable=True)
    real = fg.run_git

    def broken(directory, *arguments, **options):
        if arguments[0] == "init":
            raise ForgeError("git init did not run to its end")
        return real(directory, *arguments, **options)

    with monkeypatch.context() as patch:
        patch.setattr(fg, "run_git", broken)
        forge_error(lambda: forge.fetch_tree(head, DIRECTORY), "git init", unavailable=True)
    assert len(forge.fetch_tree(head, DIRECTORY)) == 1


def test_only_plain_arguments_reach_git(fetching):
    forge, _ = fetching
    for head in ("HEAD", "--upload-pack=touch x", "A" * 40, "a" * 39, ""):
        forge_error(lambda head=head: forge.fetch_tree(head, DIRECTORY), "40 lower-case")
    for directory in ("", "/etc", "a/../b", "-r", "a//b", "a/", ":(glob)**", "a b"):
        forge_error(lambda d=directory: forge.fetch_tree(HEAD[3], d), "plain path")
    entry = TreeEntry("100644", "blob", "1" * 40, "x")
    forge_error(lambda: forge.blob_size(entry), "no commit was fetched")


def test_how_git_runs(github, monkeypatch, tmp_path):
    """The token is in no argument, and nothing of the caller's environment reaches git."""
    monkeypatch.setenv("GH_TOKEN", TOKEN)
    monkeypatch.setenv("GIT_SSH_COMMAND", "touch x")
    monkeypatch.setenv("SECRET", "x")
    calls = []

    def run(command, **options):
        calls.append((command, options))
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr(fg.subprocess, "run", run)
    forge = github([])
    forge.fetch_tree(HEAD[3], DIRECTORY)
    assert [command[17] for command, _ in calls] == ["init", "fetch", "ls-tree"]
    for command, options in calls:
        assert command[0] == "git"
        assert TOKEN not in " ".join(command)
        assert options["stdin"] == subprocess.DEVNULL
        assert options.get("shell", False) is False
        assert options["timeout"] == 300.0
        configured = dict(part.split("=", 1) for part in command[4:17:2])
        assert configured["core.hooksPath"] == os.devnull
        assert configured["fetch.fsckObjects"] == "true"
        environment = options["env"]
        assert set(environment).isdisjoint({"SECRET", "GH_TOKEN", "GIT_SSH_COMMAND", "HOME"})
        assert environment["GIT_NO_LAZY_FETCH"] == "1"
        assert environment["GIT_CONFIG_NOSYSTEM"] == "1"
        assert environment["GIT_CONFIG_GLOBAL"] == os.devnull
        assert environment["GIT_TERMINAL_PROMPT"] == "0"
    fetch, options = calls[1]
    assert fetch[17:] == [
        "fetch",
        "--quiet",
        "--depth=1",
        "--no-tags",
        "--no-recurse-submodules",
        "--no-write-fetch-head",
        "--filter=blob:limit=200k",
        f"https://github.com/{REPOSITORY}.git",
        HEAD[3],
    ]
    environment = options["env"]
    assert environment["GIT_ALLOW_PROTOCOL"] == "https"
    assert environment["GIT_CONFIG_COUNT"] == "2"
    assert environment["GIT_CONFIG_KEY_0"] == "http.followRedirects"
    assert environment["GIT_CONFIG_VALUE_0"] == "false"
    assert environment["GIT_CONFIG_KEY_1"] == "http.https://github.com/.extraHeader"
    assert environment["GIT_CONFIG_VALUE_1"].startswith("Authorization: Basic ")
    for _, others in (calls[0], calls[2]):
        assert others["env"]["GIT_ALLOW_PROTOCOL"] == ""
        assert "GIT_CONFIG_COUNT" not in others["env"]


def test_git_that_does_not_end_or_does_not_exist(monkeypatch, tmp_path):
    for error in (subprocess.TimeoutExpired("git", 1), FileNotFoundError("git")):

        def run(*args, error=error, **options):
            raise error

        monkeypatch.setattr(fg.subprocess, "run", run)
        forge_error(lambda: fg.run_git(tmp_path, "status"), "git status did not run to its end")


def test_the_local_forge_reads_only_its_files(local):
    (local.root / "pulls" / "3.json").write_text("{", encoding="ascii")
    forge_error(lambda: local.pull_request(3), "pulls/3.json cannot be read")
    (local.root / "pulls" / "3.json").write_text('{"changed_files": []}', encoding="ascii")
    forge_error(lambda: local.pull_request(3), "unexpected form")
    forge_error(lambda: local.comment(77, "x"), "cannot be read")
    assert local.comments(77) == []
