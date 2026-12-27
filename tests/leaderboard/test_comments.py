"""The texts of the bot: exact messages, and participant text that stays in its fence."""

import re

import pytest
from hypothesis import given
from hypothesis import strategies as st

from insbench.suite import _submission
from leaderboard import comments
from tests.leaderboard.conftest import HEAD, NOW, SUITE

MAX = 20_000
HOSTILE = (
    "@alice please look",
    "[click](https://example.org/x)",
    "![x](https://example.org/x.png)",
    "```\n# heading\n@alice\n```",
    "~~~\n@alice",
    "`````text",
    "<script>alert(1)</script><!--",
    "\u202egnp.exe\u2066\u200b\x00\x1b[31m\r\n@alice",
    "https://example.org/ #1 owner/repo#2",
    "@alice " * 5_000,
    "`" * 32_768,
    "\udc80\ud800",
)


def split(body: str) -> tuple[str, list[str], str]:
    """Split a comment as Markdown reads it: before, inside and after its only fence."""
    lines = body.split("\n")
    fences = [number for number, line in enumerate(lines) if re.match(r" {0,3}(```|~~~)", line)]
    opening = fences[0]
    closing = next(n for n in fences[1:] if re.fullmatch(r" {0,3}```+\s*", lines[n]))
    assert lines[opening] == "```text"
    assert closing == fences[-1], "a line after the fence opens another one"
    return (
        "\n".join(lines[:opening]),
        lines[opening + 1 : closing],
        "\n".join(lines[closing + 1 :]),
    )


# --- messages --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "values", "text"),
    [
        (
            "E401",
            {"id": "ridge-glm", "path": "README.md"},
            "the pull request changes files outside leaderboard/submissions/ridge-glm/ (first: "
            "'README.md'); a submission pull request adds one directory and nothing else",
        ),
        (
            "E402",
            {"n": 2},
            "the pull request adds 2 submission directories; one pull request is one submission",
        ),
        (
            "E403",
            {"path": "a/b.npy", "status": "modified"},
            "'a/b.npy' is modified; a submission only adds files",
        ),
        (
            "E404",
            {"id": "ridge-glm", "suite": SUITE},
            "submission id ridge-glm already has a result in suite-2027.1; choose another id",
        ),
        (
            "E405",
            {"id": "ridge-glm"},
            "the prediction files are identical to those of result ridge-glm",
        ),
        ("E499", {}, "the pull request could not be read; push a new commit to try again"),
        (
            "E501",
            {"login": "alice", "k": 3, "days": 90, "limit": 3, "date": NOW},
            "account 'alice' has 3 scored submissions in the last 90 days (limit 3); the next "
            "slot opens on 2027-02-01",
        ),
        (
            "E504 check",
            {"sha7": HEAD},
            "no completed Submission check run of this pull request's author and head repository "
            "exists for commit 0123456; if it waits for approval, a maintainer has to approve "
            "the run",
        ),
        (
            "E900",
            {"run_id": 5},
            "internal scoring error in run 5; nothing was scored and no quota was used. The "
            "maintainers see this run",
        ),
    ],
)
def test_messages_of_the_specification(kind, values, text):
    assert comments.problem(kind, **values) == (kind[:4], text)


def test_shared_messages_are_those_of_the_suite_library():
    layout = _submission.SuiteLayout(SUITE, {}, {}, {}, {})
    entry = _submission._Entry("x@y `z`", "120000", 0, lambda limit: b"")
    reader = _submission._Reader(layout, [entry, entry], "Bad Name", False)
    reader.directory_rules()
    ours = [
        comments.problem("E102", name="x@y `z`", suite=SUITE),
        comments.problem("E103", n=2, max=1),
        comments.problem("E104", name="x@y `z`", mode="120000"),
        comments.problem("E105", dir="Bad Name"),
    ]
    assert set(ours) == {tuple(p) for p in reader.problems if p.code != "E101"}


def test_values_of_a_message_are_checked():
    # An id that is not a plain word, such as the name of a wrong directory, is escaped.
    assert "submissions/'@x y'/" in comments.problem("E401", id="@x y", path="p").message
    for kind, values, error in (
        ("E402", {"n": "2"}, TypeError),
        ("E402", {}, KeyError),
        ("E402", {"n": 2, "other": 1}, KeyError),
        ("E777", {}, KeyError),
        ("E504 check", {"sha7": "main"}, ValueError),
        ("E501", {"login": "a", "k": 3, "days": 90, "limit": 3, "date": "2027"}, TypeError),
    ):
        with pytest.raises(error):
            comments.problem(kind, **values)


# --- the fence -------------------------------------------------------------------------


@pytest.mark.parametrize("value", HOSTILE, ids=range(len(HOSTILE)))  # Windows: short names only
def test_hostile_values_stay_inside_the_fence(value):
    shown = [
        comments.problem("E102", name=value, suite=SUITE),
        comments.problem("E403", path=value, status=value),
        comments.problem("E504 age", login=value, days=30),
        ("E205", value),  # a message that forgot show() is still harmless
    ]
    body = comments.rejected(shown, max_chars=MAX)
    before, inside, after = split(body)
    assert before == (
        "This head commit was not scored. Fix the problems below and push a new commit; nothing "
        "was counted against your scored quota.\n"
    )
    assert after in ("", f"\n{comments.CUT_LINE}")
    assert len(body) <= MAX
    assert body.isascii()
    assert all(line.isprintable() and "`" not in line for line in inside)
    assert all(len(line) < 400 for line in inside[:3])  # values are cut to 80 characters
    assert "@alice" not in before + after
    _, lines, _ = split(comments.deferred(shown[2], max_chars=MAX))
    assert lines == [inside[2]]


@given(st.lists(st.text(max_size=300), max_size=20), st.integers(1000, 3000))
def test_any_text_stays_inside_the_fence(texts, limit):
    problems = [("E205", text) for text in texts]
    whole = comments.rejected(problems, max_chars=10**9)
    body = comments.rejected(problems, max_chars=limit)
    before, inside, after = split(body)
    assert len(body) <= limit
    assert len(split(whole)[1]) == len(texts)
    assert before == split(whole)[0]
    assert whole.split("\n")[3:][: len(inside) - 1] == inside[:-1]
    assert after == ("" if len(whole) <= limit else f"\n{comments.CUT_LINE}")


def test_the_body_is_cut_at_the_limit():
    problems = [("E102", "x" * 200)] * 20
    whole = comments.rejected(problems, max_chars=MAX)
    assert comments.rejected(problems, max_chars=len(whole)) == whole
    body = comments.rejected(problems, max_chars=len(whole) - 1)
    assert len(body) <= len(whole) - 1
    assert body.endswith("\n```\n\n(cut; the run summary lists every problem)")
    split(body)
    with pytest.raises(ValueError, match="no room"):
        comments.rejected(problems, max_chars=100)


# --- the comments ----------------------------------------------------------------------


def test_a_deferral_with_two_reasons():
    both = [("E504", "first `x`"), ("E504", "second")]
    assert comments.deferred(*both, max_chars=MAX) == (
        "This submission is queued; it is decided by a later run.\n\n```text\nE504 first 'x'\n"
        "E504 second\n```"
    )


def test_fixed_comments():
    assert comments.deferred(comments.problem("E502", limit=3), max_chars=MAX) == (
        "This submission is queued; it is decided by a later run.\n\n```text\nE502 the limit of 3 "
        "scored submissions per UTC day over all accounts is reached; this pull request stays in "
        "the queue\n```"
    )
    assert comments.void(5) == (
        "E900 internal scoring error in run 5; nothing was scored and no quota was used. The "
        "maintainers see this run. This commit stays in the queue, behind the others; a new "
        "commit takes a new place."
    )
    assert comments.stale(NOW, 30) == (
        "Closed: the last check of this pull request (2027-02-01) rejected it or waited for "
        "approval, and no new commit followed within 30 days. Push a new commit and open a new "
        "pull request to try again."
    )


def test_scored_comment_shows_numbers_and_no_text_of_the_submission(record_document):
    cell = {"mean": 0.9, "sd": 0.05, "n_worlds": 12, "n_floored": 1}
    record = record_document(
        submission={
            "method": "@alice METHOD",
            "authors": ["AUTHOR"],
            "team": "TEAM",
            "description": "DESCRIPTION",
            "code_url": "https://example.org/CODE",
            "paper_url": "https://example.org/PAPER",
        },
        scores={"hidden": {"severity": {"L4T": cell, "L4": cell}}},
    )
    link = comments.record_url("owner/repo", SUITE, "ridge-glm-v2", 2)
    assert link == (
        "https://github.com/owner/repo/blob/leaderboard-data/leaderboard/results/suite-2027.1/"
        "ridge-glm-v2.r2.json"
    )
    site = comments.site_url("Owner/repo")
    assert site == "https://owner.github.io/repo/leaderboard/"
    body = comments.scored(record, record_link=link, site_link=site, max_chars=MAX)
    before, inside, after = split(body)
    assert before == (
        "Scored under rules 2027.1-r1 in run 51234567890. The pull request is closed, not "
        f"merged: that is the success state. Record: <{link}>. Table: <{site}>.\n"
    )
    assert after == ""
    assert [line.split() for line in inside[1:]] == [
        ["frequency", "L0", "0.99", "0.00", "0/1", "0.9871"],
        ["severity", "L4", "0.90", "0.05", "1/12", "-"],
        ["severity", "L4T", "0.90", "0.05", "1/12", "-"],
    ]
    for word in ("METHOD", "AUTHOR", "TEAM", "DESCRIPTION", "CODE", "PAPER", "alice"):
        assert word not in body


def test_the_scored_comment_has_the_decimals_of_its_rules(record_document, later_rules):
    """The numbers are never cut: what an older version published stays as it was."""
    version = later_rules(hidden_decimals=3, open_decimals=5)
    link = "https://example.org/"
    for rules, row in (
        ("2027.1-r1", ["frequency", "L0", "0.99", "0.00", "0/1", "0.9871"]),
        (version, ["frequency", "L0", "0.990", "0.000", "0/1", "0.98710"]),
    ):
        record = record_document(scorer={"rules": rules})
        body = comments.scored(record, record_link=link, site_link=link, max_chars=MAX)
        assert split(body)[1][1].split() == row


def test_the_scored_comment_names_the_entries_with_agreeing_files(record_document):
    """What was found, inside the fence, and no judgement."""
    similar = [{"submission_id": f"entry-{k:02d}", "files": k} for k in range(1, 23)]
    record = record_document(source={"n_files": 180}, derived_auto=similar[:2])
    link = "https://example.org/"
    body = comments.scored(record, record_link=link, site_link=link, max_chars=MAX)
    _, inside, after = split(body)
    assert inside[-2:] == [
        "1 of 180 files agree with entry-01",
        "2 of 180 files agree with entry-02",
    ]
    assert after == ""
    record = record_document(source={"n_files": 180}, derived_auto=similar)
    body = comments.scored(record, record_link=link, site_link=link, max_chars=MAX)
    assert split(body)[1][-2:] == [
        "20 of 180 files agree with entry-20",
        "and 2 more entries, listed in the record",
    ]
    for word in ("copy", "copied", "derived", "detected", "plagiar"):
        assert word not in body.lower()


def test_links_are_built_from_checked_parts(record_document):
    for repository in ("owner", "a/b/c", "a b/c", "owner/repo)", "-x/y"):
        with pytest.raises(ValueError, match="owner/name"):
            comments.site_url(repository)
    with pytest.raises(ValueError, match="suite name"):
        comments.record_url("owner/repo", "../x", "ridge-glm-v2")
    with pytest.raises(ValueError, match="submission id"):
        comments.record_url("owner/repo", SUITE, "x/y")
    for link in ("javascript:alert(1)", "http://example.org/", "https://example.org/>x"):
        with pytest.raises(ValueError, match="plain https URL"):
            comments.scored(record_document(), record_link=link, site_link=link, max_chars=MAX)


def test_published_numbers_are_never_rounded():
    shown = [comments._decimals(value, 2) for value in (1.0, 0.9, 0.0, 0.125, 0.0001, -2e7, 1e-5)]
    assert shown == ["1.00", "0.90", "0.00", "0.125", "0.0001", "-20000000.00", "0.00001"]
