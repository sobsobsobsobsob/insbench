"""The ledger: canonical JSON, schemas, reading, appending, MAC and sketches (spec §14.9.3-6).

Every git repository of these tests is made in a temporary directory, and the "remote" is a
bare repository next to it: nothing here uses the network or the repository of the project.
"""

import dataclasses
import hashlib
import hmac
import json
import math
import os
import re
import subprocess
import sys
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from insbench.suite import _keys, _scoring, _submission
from leaderboard import ledger as lb
from leaderboard.ledger import Amendment, Event, LedgerError, Result, RulesFile
from tests.leaderboard.conftest import HEAD, KEY, NOW, ROOT, SUITE

RULES = ROOT / "leaderboard" / "rules"
AMENDMENT = {
    "schema": 1,
    "result": f"{SUITE}/ridge-glm-v2",
    "action": "withdraw",
    "track": None,
    "fields": [],
    "note": "Withdrawn at the request of the submitter.",
    "issue": "https://github.com/owner/repo/issues/12",
    "by": "alice",
    "date": "2027-03-01",
}
AMENDMENT_NAME = "20270301-ridge-glm-v2.json"


def similar(name, files=1):
    """Return an item of ``derived_auto``."""
    return {"submission_id": name, "files": files}


# --- canonical JSON, time, show --------------------------------------------------------


def test_canonical_json_is_stable_and_that_of_the_suite_library():
    value = {"b": [1, 2.5, None, True], "a": {"é": "\u202e", "Z": 0.1}}
    text = b'{"a":{"Z":0.1,"\\u00e9":"\\u202e"},"b":[1,2.5,null,true]}'
    assert lb.canonical_json(value) == text == _keys.canonical_json(value)
    assert lb.file_bytes(value) == text + b"\n"
    assert lb.parse_document(text + b"\n") == value
    with pytest.raises(ValueError, match="Out of range"):
        lb.canonical_json({"a": math.nan})


@pytest.mark.parametrize(
    "data",
    [
        b'{"a":1}',
        b'{"a":1}\n\n',
        b'{"a":1}\r\n',
        b'{"a": 1}\n',
        b'{"b":1,"a":1}\n',
        b'{"a":1,"a":1}\n',
        b'{"a":NaN}\n',
        b'{"a":1.50}\n',
        b"[1]\n",
        b"",
        b"\xff\xfe\n",
        '{"a":"é"}\n'.encode(),
        '{"a":1}\n'.encode("utf-16"),
        b'{"a":' + b"[" * 100_000 + b"\n",
    ],
)
def test_only_canonical_documents_are_read(data):
    with pytest.raises(LedgerError, match=r"^not a JSON object in canonical form") as error:
        lb.parse_document(data)
    assert error.value.__cause__ is None


def test_time_is_utc_to_the_second():
    local = datetime(2027, 2, 1, 7, 41, 2, 999_999, tzinfo=timezone(timedelta(hours=2)))
    assert lb.time_text(local) == "2027-02-01T05:41:02Z"
    assert lb.parse_time("2027-02-01T05:41:02Z") == NOW
    with pytest.raises(ValueError, match="time zone"):
        lb.time_text(datetime(2027, 2, 1))
    for text in ("2027-02-01T05:41:02+00:00", "2027-02-30T05:41:02Z", "2027-02-01", ""):
        with pytest.raises(ValueError):  # noqa: PT011
            lb.parse_time(text)


@pytest.mark.parametrize(
    "value", ["alice", "@x `y`", "a\nb\u202e", "x" * 32_768, "\udc80", 17, None, ["é"], "'\""]
)
def test_show_is_that_of_the_suite_library(value):
    assert lb.show(value) == _submission.show(value)


def test_the_scoring_constants_of_every_version():
    """What was published never changes; insbench may know fewer versions, but no other ones."""
    assert lb.SCORING["2027.1-r1"] == lb.Scoring(0.0, 2, 4, 1.5)
    assert tuple(lb.SCORING) == lb.KNOWN_RULES
    assert set(_scoring.RULES) <= set(lb.SCORING)
    for version, rules in _scoring.RULES.items():
        ours = {"version": version, **dataclasses.asdict(lb.SCORING[version])}
        assert ours == dataclasses.asdict(rules)
    assert lb.scoring_of("2027.1-r1") is lb.SCORING["2027.1-r1"]
    for unknown in ("2027.1-r0", "", None):
        with pytest.raises(LedgerError, match=r"the rules version must be one of 2027\.1-r1"):
            lb.scoring_of(unknown)


def test_the_pinned_insbench_takes_every_scoring_constant():
    """The scoring environment has a released insbench, not the one that runs this test."""
    lock = (ROOT / "leaderboard" / "env" / f"{SUITE}.txt").read_text(encoding="utf-8")
    [version] = re.findall(r"^insbench==(\S+)", lock, re.MULTILINE)
    snapshot = ROOT / "tests" / "api" / f"public_api_{version}.json"
    [signature] = re.findall(r'"Rules\(([^)]*)\)"', snapshot.read_text(encoding="utf-8"))
    known = re.findall(r"(\w+)=", signature)
    assert known == ["version", *(field.name for field in dataclasses.fields(lb.Scoring))]


def test_constants_are_those_of_the_suite_library():
    assert lb.TARGETS == _submission.TARGETS
    assert lb.LICENCE == _submission.LICENCE
    assert lb.SUBMISSION_ID.pattern == _submission.SUBMISSION_ID.pattern
    # The block `submission` of a record is `Submission.metadata` (spec §14.7.5, §14.9.4).
    assert set(lb._SUBMISSION_KEYS) == set(_submission.KEYS) - {"schema", "files"}
    assert (*lb._FLAGS, "derived_from") == _submission.DECLARATIONS


# --- events ----------------------------------------------------------------------------


def test_event_round_trip_and_path(event_document):
    document = event_document()
    event = Event.from_json(document)
    assert event.to_json() == document
    assert event.at == NOW
    path, content = lb.event_file(event)
    assert path == ("leaderboard/events/2027-02/17-0123456789ab-51234567890-reserved.json")
    assert lb.parse_document(content) == document
    second = Event.from_json(event_document(run_attempt=2))
    assert lb.event_file(second)[0].endswith("/17-0123456789ab-51234567890.2-reserved.json")


@pytest.mark.parametrize(
    "changes",
    [
        {"outcome": "scored", "result": "ridge-glm-v2"},
        {"outcome": "scored", "result": "ridge-glm-v2.r12", "mode": "rescore"},
        {"outcome": "void", "codes": ["E900"]},
        {"outcome": "rejected", "codes": ["E302", "E302", "E306"]},
        {"outcome": "rejected", "codes": ["E499"], "submission_id": None},
        {"outcome": "deferred", "codes": ["E504"]},
        {"login": "some-app[bot]", "mode": "reference"},
    ],
)
def test_valid_events(event_document, changes):
    document = event_document(**changes)
    assert Event.from_json(document).to_json() == document


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"schema": 2}, "event.schema must be 1"),
        ({"schema": True}, "event.schema must be 1"),
        ({"extra": 1}, "event has the unknown key 'extra'"),
        ({"suite": "../x"}, "event.suite must be a suite name"),
        ({"mode": "x"}, "event.mode must be one of"),
        ({"pull_request": 0}, "event.pull_request must be an integer"),
        ({"pull_request": True}, "event.pull_request must be an integer"),
        ({"user_id": 2**60}, "event.user_id must be an integer"),
        ({"login": ""}, "event.login must be a string"),
        ({"head_sha": HEAD.upper()}, "event.head_sha must be 40"),
        ({"head_sha": HEAD + "\n"}, "event.head_sha must be 40"),
        ({"outcome": "validated"}, "event.outcome must be one of"),
        ({"codes": ["E501"]}, "does not fit the outcome reserved"),
        ({"codes": "E501"}, "event.codes must be a list"),
        ({"outcome": "void"}, "does not fit the outcome void"),
        ({"outcome": "rejected"}, "does not fit the outcome rejected"),
        ({"outcome": "rejected", "codes": ["E501"]}, "does not fit the outcome rejected"),
        ({"outcome": "deferred", "codes": ["E501", "E502"]}, "does not fit the outcome deferred"),
        ({"submission_id": None}, "event.submission_id must be set"),
        ({"submission_id": "A"}, "event.submission_id must be a submission id"),
        ({"result": "ridge-glm-v2"}, "event.result must be null"),
        ({"outcome": "scored"}, "event.result must be the stem"),
        ({"outcome": "scored", "result": "other"}, "event.result must be the stem"),
        ({"outcome": "scored", "result": "ridge-glm-v2.r1"}, "event.result must be the stem"),
        ({"mode": "rescore"}, "mode rescore reserves nothing"),
        ({"at": "2027-02-01"}, "event.at must be a time"),
        ({"run_attempt": 0}, "event.run_attempt must be an integer"),
    ],
)
def test_invalid_events(event_document, changes, message):
    with pytest.raises(LedgerError, match=message):
        Event.from_json(event_document(**changes))


def test_missing_key_and_naive_time_of_an_event(event_document):
    document = event_document()
    del document["at"]
    with pytest.raises(LedgerError, match="event has no key at"):
        Event.from_json(document)
    values = {k: v for k, v in event_document().items() if k not in ("schema", "codes", "at")}
    with pytest.raises(LedgerError, match="time zone"):
        Event(**values, codes=(), at=datetime(2027, 2, 1))


def test_read_events_scopes_to_the_suite_and_orders(tmp_path, event_document, write_files):
    make = [
        event_document(outcome="scored", result="ridge-glm-v2"),  # same second as its reservation
        event_document(),
        event_document(pull_request=3, at="2027-01-31T23:59:59Z", run_id=5),
        event_document(suite="suite-practice", pull_request=4),
    ]
    write_files(tmp_path, dict(lb.event_file(Event.from_json(document)) for document in make))
    found = lb.read_events(tmp_path, SUITE)
    assert [(e.pull_request, e.outcome) for e in found] == [
        (3, "reserved"),
        (17, "reserved"),
        (17, "scored"),
    ]
    assert [e.pull_request for e in lb.read_events(tmp_path, "suite-practice")] == [4]
    assert lb.read_events(tmp_path / "absent", SUITE) == []


def test_read_events_refuses_a_damaged_ledger(tmp_path, event_document, write_files):
    path, content = lb.event_file(Event.from_json(event_document()))
    cases = {
        path: content[:-1],
        path.replace("17-", "18-"): content,
        path.replace("2027-02", "2027-03"): content,
        "leaderboard/events/2027-02/notes.txt": b"",
        "leaderboard/events/notes.txt": b"",
    }
    for number, (name, data) in enumerate(cases.items()):
        root = tmp_path / str(number)
        write_files(root, {name: data})
        with pytest.raises(LedgerError):
            lb.read_events(root, SUITE)


def test_states_of_a_pull_request(event_document):
    def event(**changes):
        return Event.from_json(event_document(**changes))

    other = "a" * 40
    events = [
        event(outcome="rejected", codes=["E306"], head_sha=other, run_id=1),
        event(outcome="deferred", codes=["E501"], run_id=2),
        event(run_id=3),
        event(outcome="void", codes=["E900"], run_id=3),
        event(run_id=3, run_attempt=2),
    ]
    assert lb.last_event(events, 17) == events[-1]
    assert lb.last_event(events, 18) is None
    assert lb.has_terminal_event(events, 17, other)
    assert not lb.has_terminal_event(events, 17, HEAD)
    assert not lb.has_terminal_event(events, 18, other)
    assert lb.has_deferral(events, 17, HEAD, "E501")
    assert not lb.has_deferral(events, 17, HEAD, "E502")
    assert not lb.has_deferral(events, 17, other, "E501")
    # The void event belongs to the first attempt of run 3 only.
    assert lb.pending_reservations(events) == [events[-1]]
    lost = event(outcome="scored", result="ridge-glm-v2", mode="rescore", run_id=9)
    assert lb.has_terminal_event([*events, lost], 17, HEAD)
    assert lb.pending_reservations([*events, lost]) == []


@pytest.mark.parametrize(
    ("changes", "proves"),
    [
        ({"outcome": "deferred", "codes": ["E501"]}, True),
        ({"outcome": "deferred", "codes": ["E502"]}, True),
        ({"outcome": "reserved"}, True),
        ({"outcome": "void", "codes": ["E900"]}, True),
        ({"outcome": "deferred", "codes": ["E503"]}, False),
        ({"outcome": "deferred", "codes": ["E504"]}, False),
        ({"outcome": "rejected", "codes": ["E302"]}, False),
        ({"mode": "reference", "outcome": "reserved"}, False),
        ({"mode": "reference", "outcome": "void", "codes": ["E900"]}, False),
        ({"mode": "rescore", "outcome": "void", "codes": ["E900"]}, False),
        ({"mode": "rescore", "outcome": "deferred", "codes": ["E501"]}, False),
        ({"outcome": "reserved", "pull_request": 18}, False),
        ({"outcome": "reserved", "head_sha": "a" * 40}, False),
    ],
)
def test_which_events_prove_the_check(event_document, changes, proves):
    event = Event.from_json(event_document(**changes))
    assert lb.check_proof([event], 17, HEAD) == (event if proves else None)
    assert lb.check_proof([], 17, HEAD) is None


def test_the_first_proof_counts(event_document):
    late = [{"codes": ["E504"]}, {"codes": ["E503"]}, {"codes": ["E502"]}, {"codes": ["E501"]}]
    events = [
        Event.from_json(event_document(outcome="deferred", run_id=run, **changes))
        for run, changes in enumerate(late, start=1)
    ]
    assert lb.check_proof(events, 17, HEAD) == events[2]


# --- result records --------------------------------------------------------------------


def test_record_of_the_specification_is_valid(record_document):
    record = record_document()
    assert lb.check_result(record, signed=False) is record
    signed = lb.sign_result(record, KEY)
    assert "mac" not in record
    result = Result(lb.check_result(signed))
    assert (result.suite, result.submission_id, result.revision) == (SUITE, "ridge-glm-v2", 1)
    assert result.user_id == 1234567
    assert result.files_sha256 == "ab" * 32
    assert result.scored_at == datetime(2027, 2, 1, 5, 44, 10, tzinfo=UTC)
    assert repr(result) == "Result(suite-2027.1/ridge-glm-v2)"
    path, content = lb.result_file(signed)
    assert path == "leaderboard/results/suite-2027.1/ridge-glm-v2.json"
    assert lb.parse_document(content) == signed


HIDDEN = {"mean": 0.99, "sd": 0.0, "n_worlds": 1, "n_floored": 0}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"extra": 1}, "record has the unknown key 'extra'"),
        ({"mac": "0" * 64}, "record has the unknown key 'mac'"),
        ({"kind": "x"}, "record.kind must be one of"),
        ({"revision": 2, "supersedes": None}, "record.supersedes"),
        ({"supersedes": 1}, "record.supersedes"),
        ({"submission": {"suite": "suite-practice"}}, "submission.suite must be record.suite"),
        ({"submission": {"files": {}}}, "record.submission has the unknown key 'files'"),
        ({"submission": {"track": "reference"}}, "track is reference in a record of kind"),
        ({"submission": {"licence": "MIT"}}, "licence must be CC0-1.0"),
        ({"submission": {"authors": []}}, "authors must be a list"),
        ({"submission": {"declarations": {"uses_open_truth": 0}}}, "must be a boolean"),
        ({"submission": {"declarations": {"derived_from": ["a-b", "a-b"]}}}, "not repeat"),
        ({"submitter": {"email": "x"}}, "record.submitter has the unknown key"),
        ({"source": {"n_files": 3}}, "one sketch for each of the n_files files"),
        ({"source": {"files_sha256": "AB" * 32}}, "64 lower-case hexadecimal digits"),
        ({"derived_auto": [similar("b-b"), similar("a-a")]}, "derived_auto must be sorted"),
        ({"derived_auto": [similar("a-a"), similar("a-a", 2)]}, "derived_auto must be sorted"),
        ({"derived_auto": ["a-a"]}, "derived_auto items must be an object"),
        ({"derived_auto": {"a-a": 1}}, "derived_auto must be a list"),
        ({"derived_auto": [{"submission_id": "a-a"}]}, "derived_auto items has no key files"),
        ({"derived_auto": [similar("A a")]}, "items.submission_id must be a submission id"),
        ({"derived_auto": [similar("a-a", 0)]}, "items.files must be an integer"),
        ({"derived_auto": [similar("a-a", 3)]}, "items.files exceeds record.source.n_files"),
        ({"scorer": {"rules": "r1"}}, "scorer.rules must be a rules version"),
        ({"scorer": {"scored_at": "now"}}, "scored_at must be a time"),
        ({"scorer": {"seed": 1}}, "record.scorer has the unknown key 'seed'"),
        ({"scores": {"hidden": {"overall": {"L0": HIDDEN}}}}, "must be one of frequency"),
        ({"scores": {"hidden": {"severity": {}}}}, "lacks a cell"),
        ({"scores": {"hidden": {"frequency": {"l0": HIDDEN}}}}, "must be cell labels"),
        ({"scores": {"open": {"severity": {"L0": HIDDEN}}}}, "has no key per_world"),
        ({"scores": {"hidden": {"frequency": {"L0": {"mean": 1.01}}}}}, "exceeds 1"),
        ({"scores": {"hidden": {"frequency": {"L0": {"mean": 1}}}}}, "with a decimal point"),
        ({"scores": {"hidden": {"frequency": {"L0": {"mean": -0.0}}}}}, "with a decimal point"),
        ({"scores": {"hidden": {"frequency": {"L0": {"mean": math.nan}}}}}, "finite number"),
        ({"scores": {"hidden": {"frequency": {"L0": {"sd": -0.1}}}}}, "is negative"),
        ({"scores": {"hidden": {"frequency": {"L0": {"n_floored": 2}}}}}, "exceeds n_worlds"),
        ({"scores": {"hidden": {"frequency": {"L0": {"per_world": {}}}}}}, "unknown key 'per_w"),
        ({"scores": {"hidden": {"frequency": {"L0": {"gini": 0.1}}}}}, "unknown key 'gini'"),
        (
            {"scores": {"open": {"frequency": {"L0": {"per_world": {"L0-H01": 0.5}}}}}},
            "must hold n_worlds Scores",
        ),
        ({"sketch": {"L0-H01.frequency.npy": {"values": [0.0]}}}, "must be > 0"),
        ({"sketch": {"L0-H01.frequency.npy": {"values": [0.5] * 65}}}, "a list of 1-64 numbers"),
        ({"sketch": {"L0-H01.frequency.npy": {"mean_log": math.inf}}}, "finite number"),
    ],
)
def test_invalid_records(record_document, changes, message):
    with pytest.raises(LedgerError, match=message):
        lb.check_result(record_document(**changes), signed=False)


def test_an_open_cell_needs_its_hidden_cell(record_document):
    record = record_document()
    record["scores"]["open"]["severity"] = record["scores"]["open"]["frequency"]
    with pytest.raises(LedgerError, match=r"holds a cell that record\.scores\.hidden lacks"):
        lb.check_result(record, signed=False)
    record["scores"]["hidden"] = {}
    with pytest.raises(LedgerError, match=r"record\.scores\.hidden must hold a cell"):
        lb.check_result(record, signed=False)


def test_published_scores_fit_the_schema(record_document):
    # The scoring library and the schema agree on the fields of a cell (spec §14.8.2, §14.9.4).
    hidden = _scoring.cell_score([0.5, -3.0], ["L0-H01", "L0-H02"], part="hidden")
    opened = _scoring.cell_score([-2e7, 1.0], ["L0-O01", "L0-O02"], part="open")
    record = record_document()
    record["scores"] = {
        "hidden": _scoring.published_scores({"frequency": {"L0": hidden}}),
        "open": _scoring.published_scores({"frequency": {"L0": opened}}),
    }
    lb.check_result(record, signed=False)
    assert set(record["scores"]["hidden"]["frequency"]["L0"]) == {
        "mean",
        "sd",
        "n_worlds",
        "n_floored",
    }


def results(record_document, *entries):
    return dict(lb.result_file(lb.sign_result(record_document(*entry), KEY)) for entry in entries)


def test_reading_results(tmp_path, record_document, write_files):
    files = results(
        record_document, ("ridge-glm-v2",), ("ridge-glm-v2", 2), ("aaa",), ("ridge-glm-v2", 3)
    )
    write_files(tmp_path, files)
    directory = lb.results_directory(tmp_path, SUITE)
    assert lb.latest_revisions(directory) == {"aaa": 1, "ridge-glm-v2": 3}
    stems = [r.stem for r in lb.iter_results(directory, SUITE)]
    assert stems == ["aaa", "ridge-glm-v2", "ridge-glm-v2.r2", "ridge-glm-v2.r3"]
    latest = [r.stem for r in lb.iter_results(directory, SUITE, latest=True)]
    assert latest == ["aaa", "ridge-glm-v2.r3"]
    assert lb.latest_revisions(tmp_path / "absent") == {}
    assert list(lb.iter_results(tmp_path / "absent", SUITE)) == []
    with pytest.raises(LedgerError, match="another suite"):
        list(lb.iter_results(directory, "suite-practice"))
    (directory / "ridge-glm-v2.r2.json").unlink()
    with pytest.raises(LedgerError, match="ridge-glm-v2 lacks a revision"):
        lb.latest_revisions(directory)
    (directory / "notes.txt").write_bytes(b"")
    with pytest.raises(LedgerError, match=r"'notes\.txt' is not a result file"):
        lb.latest_revisions(directory)


# --- the MAC ---------------------------------------------------------------------------


def test_mac_is_that_of_the_specification(record_document):
    record = record_document()
    text = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    expected = hmac.new(KEY, text.encode("ascii"), hashlib.sha256).hexdigest()
    signed = lb.sign_result(record, KEY)
    assert signed["mac"] == expected
    with pytest.raises(LedgerError, match="unknown key 'mac'"):
        lb.sign_result(signed, KEY)
    # The ledger key of the suite library has the form that the ledger expects.
    lb.sign_result(record, _keys.ledger_key(_keys.PRACTICE_KEY, "suite-practice"))


def test_verify_ledger_reads_only_its_suite(tmp_path, record_document, write_files):
    write_files(tmp_path, results(record_document, ("ridge-glm-v2",), ("ridge-glm-v2", 2)))
    other = tmp_path / "leaderboard/results/suite-practice/x.json"
    write_files(tmp_path, {str(other.relative_to(tmp_path)): b"damaged"})
    lb.verify_ledger(tmp_path, SUITE, KEY)
    lb.verify_ledger(tmp_path, "suite-tiny", KEY)  # no results
    with pytest.raises(LedgerError, match=f"^{lb.VERIFICATION_FAILED}$"):
        lb.verify_ledger(tmp_path, "suite-practice", KEY)


def test_verify_ledger_detects_every_tampering(tmp_path, record_document, write_files):
    files = results(record_document, ("ridge-glm-v2",), ("ridge-glm-v2", 2))
    first, second = files
    data = files[first]
    edited = json.loads(data)
    edited["submission"]["method"] = "Another"
    planted = lb.file_bytes({**record_document("planted"), "mac": "0" * 64})
    cases = [
        {first: lb.file_bytes(edited)},
        {first: data[:-1] + b" "},
        {first.replace("ridge-glm-v2", "ridge-glm-v3"): data},
        {first.replace("ridge-glm-v2", "planted"): planted},
        {first.replace("ridge-glm-v2.json", "notes.txt"): b"x"},
    ]
    cases += [
        {first: data[:i] + bytes([data[i] ^ 1]) + data[i + 1 :]} for i in range(0, len(data), 17)
    ]
    for number, changes in enumerate(cases):
        root = tmp_path / str(number)
        write_files(root, {**files, **changes})
        with pytest.raises(LedgerError) as error:
            lb.verify_ledger(root, SUITE, KEY)
        assert str(error.value) == lb.VERIFICATION_FAILED
        assert error.value.__cause__ is None
        assert error.value.__context__ is None
    # A deleted revision and another key are found too.
    root = tmp_path / "deleted"
    write_files(root, {second: files[second]})
    with pytest.raises(LedgerError, match=lb.VERIFICATION_FAILED):
        lb.verify_ledger(root, SUITE, KEY)
    root = tmp_path / "key"
    write_files(root, files)
    with pytest.raises(LedgerError, match=lb.VERIFICATION_FAILED):
        lb.verify_ledger(root, SUITE, _keys.ledger_key(KEY, SUITE))


def test_no_message_shows_a_key(tmp_path, record_document):
    for wrong, kind in ((KEY.hex(), TypeError), (KEY[:31], ValueError), (KEY + KEY, ValueError)):
        for call in (
            lambda key: lb.verify_ledger(tmp_path, SUITE, key),
            lambda key: lb.sign_result(record_document(), key),
        ):
            with pytest.raises(kind) as error:
                call(wrong)
            text = f"{error.value!r}"
            assert KEY.hex()[:16] not in text
            assert repr(KEY)[2:20] not in text


# --- rules and amendments --------------------------------------------------------------


@pytest.mark.parametrize("suite", ["suite-2027.1", "suite-practice"])
def test_what_the_texts_say_of_the_constants_is_true(suite):
    """Some texts state the constants in words; no code can take them from the table."""
    constants = lb.scoring_of(lb.read_rules(RULES, suite).rules)
    assert constants == lb.Scoring(0.0, 2, 4, 1.5), (
        "the rules in force have other scoring constants: go through the list in "
        'leaderboard/README.md, "Changing the rules", and then change this test'
    )


def test_rules_files_of_the_specification():
    names = sorted(path.name for path in RULES.iterdir())
    assert {"suite-2027.1.json", "suite-practice.json"} <= set(names)
    for name in names:
        rules = lb.read_rules(RULES, name.removesuffix(".json"))
        assert rules.rules == "2027.1-r1"
        assert rules.licence == "CC0-1.0"
        # The limits of 2027.1-r1 (spec §14.8.5, owner-approved: O7). Another limit needs
        # another version (§14.8.6), so whoever changes one changes both here.
        assert rules.quotas == lb.Quotas(3, 90, 3, 10, 7)
        assert (rules.account_min_age_days, rules.stale_days) == (30, 30)
        assert (rules.max_candidates_per_sweep, rules.comment_max_chars) == (20, 20_000)
        assert rules.link_hosts == (
            "arxiv.org",
            "codeberg.org",
            "doi.org",
            "github.com",
            "gitlab.com",
            "osf.io",
            "zenodo.org",
        )
        assert tuple(rules.family_informative) == ("L0", "L1", "L2", "L3", "L4", "L4T")
        if name != "suite-2027.1.json":
            assert set(rules.family_informative.values()) == {False}


def rules_document():
    return json.loads((RULES / "suite-2027.1.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"rules": "2027.1-r0"}, "rules must be one of 2027.1-r1"),
        ({"licence": "MIT"}, "licence must be one of CC0-1.0"),
        ({"extra": 1}, "unknown key 'extra'"),
        ({"stale_days": 0}, "stale_days must be an integer of at least 1"),
        ({"comment_max_chars": 999}, "comment_max_chars must be"),
        ({"comment_max_chars": 65_537}, "at most 65536"),
        ({"link_hosts": ["b.org", "a.org"]}, "sorted list of host names"),
        ({"link_hosts": ["https://a.org"]}, "sorted list of host names"),
        ({"cells": {}}, "cells must be an object with a cell"),
        ({"cells": {"L0": {"family_informative": 1}}}, "must be a boolean or null"),
        ({"quotas": {"scored_per_account": 3}}, "quotas has no key scored_window_days"),
    ],
)
def test_invalid_rules(changes, message):
    with pytest.raises(LedgerError, match=message):
        RulesFile.from_json({**rules_document(), **changes})


def test_read_rules_names_the_file(tmp_path):
    with pytest.raises(LedgerError, match=r"^'suite-tiny\.json': missing"):
        lb.read_rules(tmp_path, "suite-tiny")
    (tmp_path / "suite-tiny.json").write_bytes(lb.file_bytes(rules_document()))
    with pytest.raises(LedgerError, match=r"^'suite-tiny\.json': the file names another suite"):
        lb.read_rules(tmp_path, "suite-tiny")
    # A checkout of main on Windows may end the line with CRLF.
    crlf = lb.file_bytes(rules_document()).replace(b"\n", b"\r\n")
    (tmp_path / "suite-2027.1.json").write_bytes(crlf)
    assert lb.read_rules(tmp_path, SUITE).suite == SUITE


def test_committed_amendments_are_valid():
    directory = ROOT / "leaderboard" / "amendments"
    ids = {path.name[9:-5] for path in directory.glob("*.json")}
    for suite in (SUITE, "suite-practice"):
        lb.read_amendments(directory, suite, ids)


@pytest.mark.parametrize(
    "changes",
    [
        {},
        *({"note": note} for note in lb.WITHDRAWALS),
        {"action": "annotate", "note": "x" * 500},
        {"action": "retrack", "track": "open"},
        {"action": "redact", "fields": ["login", "method"]},
    ],
)
def test_valid_amendments(changes):
    amendment = Amendment.from_json(AMENDMENT_NAME, {**AMENDMENT, **changes})
    assert (amendment.suite, amendment.submission_id) == (SUITE, "ridge-glm-v2")
    assert amendment.fields == tuple(changes.get("fields", ()))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"extra": 1}, "unknown key 'extra'"),
        ({"result": "ridge-glm-v2"}, "result must be"),
        ({"result": None}, "result must be"),
        ({"action": "delete"}, "action must be one of"),
        ({"track": "open"}, "track must be null for the action withdraw"),
        ({"action": "retrack", "track": "reference"}, "track must be one of blind, open"),
        ({"action": "redact"}, "fields must name what redact hides"),
        ({"fields": ["method"]}, "fields must name what redact hides"),
        ({"action": "redact", "fields": ["mac"]}, "items of fields must be one of"),
        ({"action": "redact", "fields": ["team", "team"]}, "must not repeat"),
        ({"note": "it copies ridge-glm-v1"}, "note must be one of the fixed reasons"),
        ({"note": lb.WITHDRAWALS[0].lower()}, "note must be one of the fixed reasons"),
        ({"note": ""}, "note must be a string of 1-500 characters"),
        ({"note": "x" * 501}, "note must be a string of 1-500 characters"),
        ({"note": "a\nb"}, "control or format character"),
        ({"issue": "javascript:alert(1)"}, "issue must be the URL of a GitHub issue"),
        ({"date": "2027-02-30"}, "date must be a day"),
        ({"date": "2027-03-02"}, "the file name must be"),
    ],
)
def test_invalid_amendments(changes, message):
    with pytest.raises(LedgerError, match=message):
        Amendment.from_json(AMENDMENT_NAME, {**AMENDMENT, **changes})


def test_read_amendments(tmp_path):
    later = {**AMENDMENT, "date": "2027-04-01", "action": "annotate"}
    other = {**AMENDMENT, "date": "2027-03-02", "result": "suite-practice/ridge-glm-v2"}
    (tmp_path / "README.md").write_text("text", encoding="utf-8")
    for document in (later, AMENDMENT, other):
        name = f"{document['date'].replace('-', '')}-ridge-glm-v2.json"
        (tmp_path / name).write_bytes(lb.file_bytes(document))
    found = lb.read_amendments(tmp_path, SUITE, {"ridge-glm-v2"})
    assert [amendment.action for amendment in found] == ["withdraw", "annotate"]
    assert lb.withdrawn_ids(found) == {"ridge-glm-v2"}
    assert lb.withdrawn_ids(found[1:]) == set()
    assert lb.read_amendments(tmp_path / "absent", SUITE, ()) == []
    with pytest.raises(LedgerError, match=f"^'{AMENDMENT_NAME}': the result does not exist"):
        lb.read_amendments(tmp_path, SUITE, {"other"})
    (tmp_path / "notes.txt").write_bytes(b"")
    with pytest.raises(LedgerError, match=r"^'notes\.txt': not an amendment file"):
        lb.read_amendments(tmp_path, SUITE, {"ridge-glm-v2"})


def test_the_command_of_the_amendments_readme_writes_the_canonical_form(tmp_path):
    draft, final = tmp_path / "draft.json", tmp_path / AMENDMENT_NAME
    document = {**AMENDMENT, "action": "annotate", "note": "é"}
    draft.write_text(json.dumps(document, indent=2), encoding="utf-8")
    command = [sys.executable, "-m", "json.tool", "--sort-keys", "--compact"]
    plain = {**os.environ, "PYTHON_COLORS": "0"}  # FORCE_COLOR colours the file from Python 3.14 on
    subprocess.run([*command, str(draft), str(final)], check=True, env=plain)
    found = lb.read_amendments(tmp_path / "x", SUITE, ())
    assert found == []
    draft.unlink()
    assert lb.read_amendments(tmp_path, SUITE, {"ridge-glm-v2"})[0].note == "é"


def test_the_amendments_readme_lists_the_reasons_and_a_valid_draft():
    text = Path(lb.__file__).with_name("amendments").joinpath("README.md").read_text("utf-8")
    listed = [line for line in text.splitlines() if line.startswith("- `Withdrawn")]
    assert listed == [f"- `{reason}`" for reason in lb.WITHDRAWALS]
    draft = json.loads(text.split("```json\n")[1].split("```")[0])
    draft["issue"] = draft["issue"].replace("<owner>/<repo>", "alice/insbench")
    assert lb.Amendment.from_json(AMENDMENT_NAME, draft).action == "withdraw"


# --- appending -------------------------------------------------------------------------


def git(directory: Path, *arguments: str) -> str:
    who = {f"GIT_{r}_{f}": "test" for r in ("AUTHOR", "COMMITTER") for f in ("NAME", "EMAIL")}
    done = subprocess.run(
        ["git", "-C", str(directory), "-c", "commit.gpgsign=false", *arguments],
        check=True,
        capture_output=True,
        env={**os.environ, **who},
    )
    return done.stdout.decode()


@pytest.fixture
def remote(tmp_path) -> Path:
    path = tmp_path / "base.git"
    subprocess.run(["git", "init", "--quiet", "--bare", str(path)], check=True)
    return path


def checkout(remote: Path, name: str) -> Path:
    path = remote.parent / name
    subprocess.run(["git", "init", "--quiet", str(path)], check=True)
    git(path, "remote", "add", "origin", str(remote))
    if git(path, "ls-remote", "origin", lb.BRANCH):
        git(path, "fetch", "--quiet", "origin", lb.BRANCH)
        git(path, "checkout", "--quiet", "--detach", "FETCH_HEAD")
    return path


def event_files(event_document, **changes):
    return dict([lb.event_file(Event.from_json(event_document(**changes)))])


def tree(remote: Path) -> list[str]:
    return git(remote, "ls-tree", "-r", "--name-only", lb.BRANCH).splitlines()


def test_check_additions(record_document, event_document):
    events = event_files(event_document)
    (path,) = events
    lb.check_additions(events, ())
    first = results(record_document, ("ridge-glm-v2",))
    second = results(record_document, ("ridge-glm-v2", 2))
    lb.check_additions({**first, **second}, [path])
    lb.check_additions(second, list(first))
    unsigned = lb.file_bytes(record_document())
    for files, existing, message in (
        ({}, (), "there is no file to append"),
        (events, [path], "append-only, and the file exists"),
        (second, (), "the revision before it is missing"),
        ({"README.md": b"x"}, (), "not a path of the ledger"),
        ({"leaderboard/events/../../x.json": b"x"}, (), "not a path of the ledger"),
        ({path: b"x"}, (), "canonical form"),
        ({path.replace("17-", "18-"): events[path]}, (), "not that of its content"),
        ({next(iter(first)): unsigned}, (), "record has no key mac"),
    ):
        with pytest.raises(LedgerError, match=message):
            lb.check_additions(files, existing)


def test_append_creates_the_branch_and_only_adds(remote, event_document, record_document):
    ledger = checkout(remote, "ledger")
    first = event_files(event_document)
    commit = lb.append(ledger, first, "leaderboard: reserve 1/1", at=NOW)
    assert tree(remote) == list(first)
    assert git(remote, "rev-list", "--count", lb.BRANCH).strip() == "1"
    shown = git(remote, "log", "-1", "--format=%H|%an|%cn|%aI|%cI|%s", lb.BRANCH).strip()
    bot, moment = "github-actions[bot]", "2027-02-01T05:41:02+00:00"
    author = shown.replace("Z", "+00:00")
    assert author == f"{commit}|{bot}|{bot}|{moment}|{moment}|leaderboard: reserve 1/1"
    # The checkout follows, so the next step reads what was pushed.
    assert [e.outcome for e in lb.read_events(ledger, SUITE)] == ["reserved"]
    second = {
        **results(record_document, ("ridge-glm-v2",)),
        **event_files(event_document, outcome="scored", result="ridge-glm-v2"),
    }
    lb.append(ledger, second, "leaderboard: record 1/1", at=NOW)
    assert tree(remote) == sorted([*first, *second])
    status = git(remote, "log", "-1", "--format=", "--name-status", "--no-renames", lb.BRANCH)
    assert {line[0] for line in status.splitlines()} == {"A"}
    for path, content in {**first, **second}.items():
        assert (ledger / path).read_bytes() == content
    lb.verify_ledger(ledger, SUITE, KEY)
    with pytest.raises(LedgerError, match="append-only"):
        lb.append(ledger, first, "again", at=NOW)
    assert git(remote, "rev-list", "--count", lb.BRANCH).strip() == "2"


def test_append_from_a_stale_checkout_keeps_the_files_of_others(remote, event_document):
    a, b = checkout(remote, "a"), checkout(remote, "b")
    files = [event_files(event_document, pull_request=number) for number in (1, 2, 3)]
    lb.append(a, files[0], "one", at=NOW)
    lb.append(b, files[1], "two", at=NOW)  # b was cloned before the branch existed
    lb.append(a, files[2], "three", at=NOW)  # a does not know commit two
    assert tree(remote) == [path for each in files for path in each]


def test_append_from_a_shallow_checkout(remote, event_document, tmp_path):
    # actions/checkout fetches one commit; the branch may move on before the push.
    files = [event_files(event_document, pull_request=number) for number in (1, 2, 3, 4)]
    first = checkout(remote, "first")
    for number in (0, 1):
        lb.append(first, files[number], "earlier", at=NOW)
    shallow = tmp_path / "shallow"
    options = ["--quiet", "--depth", "1", "--branch", lb.BRANCH, "-c", "core.autocrlf=false"]
    subprocess.run(["git", "clone", *options, remote.as_uri(), str(shallow)], check=True)
    assert git(shallow, "rev-list", "--count", "HEAD").strip() == "1"
    lb.append(first, files[2], "meanwhile", at=NOW)
    lb.append(shallow, files[3], "from the shallow checkout", at=NOW)
    assert tree(remote) == [path for each in files for path in each]
    assert git(remote, "rev-list", "--count", lb.BRANCH).strip() == "4"


def test_append_retries_a_lost_race(remote, event_document, monkeypatch):
    ledger, rival = checkout(remote, "ledger"), checkout(remote, "rival")
    files = [event_files(event_document, pull_request=number) for number in (1, 2)]
    real, pushes = lb._git, []

    def racing(where, *arguments, **options):
        if arguments[0] == "push" and where == ledger:
            pushes.append(arguments)
            if len(pushes) == 1:
                lb.append(rival, files[0], "rival", at=NOW)
        return real(where, *arguments, **options)

    monkeypatch.setattr(lb, "_git", racing)
    lb.append(ledger, files[1], "late", at=NOW)
    assert len(pushes) == 2
    assert tree(remote) == [path for each in files for path in each]


@pytest.mark.parametrize("attempts", [3, 1])
def test_a_push_that_arrived_but_reported_a_failure_is_not_repeated(
    remote, event_document, monkeypatch, attempts
):
    ledger = checkout(remote, "ledger")
    files = event_files(event_document)
    real, pushes = lb._git, []

    def dropped(where, *arguments, **options):
        done = real(where, *arguments, **options)
        if arguments[0] == "push":
            pushes.append(arguments)
            raise lb._GitError("git push failed (exit status 128)")
        return done

    monkeypatch.setattr(lb, "_git", dropped)
    commit = lb.append(ledger, files, "once", at=NOW, attempts=attempts)
    assert len(pushes) == 1
    assert git(remote, "rev-parse", lb.BRANCH).strip() == commit
    assert git(ledger, "rev-parse", "HEAD").strip() == commit


def test_append_gives_up_and_pushes_nothing(remote, event_document, tmp_path):
    ledger = checkout(remote, "ledger")
    git(ledger, "remote", "set-url", "origin", str(tmp_path / "secret-token@absent"))
    with pytest.raises(LedgerError, match=r"^the push failed 3 times; the last: git ") as error:
        lb.append(ledger, event_files(event_document), "x", at=NOW)
    assert "secret-token" not in str(error.value)
    assert git(remote, "for-each-ref") == ""


def test_append_refuses_a_directory_that_is_not_a_ledger(remote, event_document, tmp_path):
    files = event_files(event_document)
    code = checkout(remote, "code")
    (code / "main.py").write_text("x", encoding="utf-8")
    with pytest.raises(LedgerError, match="local changes"):
        lb.append(code, files, "x", at=NOW)
    git(code, "add", ".")
    git(code, "commit", "--quiet", "-m", "code")
    with pytest.raises(LedgerError, match="not a checkout of the branch leaderboard-data"):
        lb.append(code, files, "x", at=NOW)
    # The checkout of the ledger failed, and its directory lies inside that of main.
    (code / "ledger").mkdir()
    for directory in (code / "ledger", tmp_path / "absent"):
        with pytest.raises(LedgerError, match="not a git repository of its own"):
            lb.append(directory, files, "x", at=NOW)
    assert git(remote, "for-each-ref") == ""


# --- comparing files -------------------------------------------------------------------


def positions(task: str, n: int) -> list[int]:
    """The rule of spec §14.9.6, written out again."""
    found, j = [], 0
    while len(found) < 64:
        head = b"insbench.sketch.v1\x1f" + task.encode("ascii") + b"\x1f" + str(j).encode("ascii")
        position = int.from_bytes(hashlib.sha256(head).digest()[:8], "big") % n
        if position not in found:
            found.append(position)
        j += 1
    return sorted(found)


def test_sketch_positions():
    for task, n in (("L2-H07", 40_000), ("L4T-O03", 2_000), ("L0-H01", 65)):
        assert list(lb.sketch_positions(task, n)) == positions(task, n)
    assert lb.sketch_positions("L2-H07", 40_000) != lb.sketch_positions("L2-H08", 40_000)
    assert lb.sketch_positions("L0-H01", 64) == tuple(range(64))
    assert lb.sketch_positions("L0-H01", 1) == (0,)


def test_sketch_of_an_array_and_of_a_list():
    values = np.linspace(0.05, 0.3, 2_000, dtype=np.float32)
    found = lb.sketch("L0-H01", values)
    assert found == lb.sketch("L0-H01", [float(v) for v in values])
    assert found["values"] == [float(values[p]) for p in positions("L0-H01", 2_000)]
    assert found["mean_log"] == math.fsum(math.log(float(v)) for v in values) / 2_000
    assert all(type(value) is float for value in found["values"])
    for bad in ([], [0.0], [1.0, -1.0], [math.nan], [math.inf]):
        with pytest.raises(ValueError, match="positive finite values"):
            lb.sketch("L0-H01", bad)


def sketch_of(values, mean_log=-2.0):
    return {"mean_log": mean_log, "values": list(values)}


def test_agreement_rule():
    """At least three quarters of the kept values are the same within 1e-3, relative."""
    values = np.linspace(0.05, 0.3, 64)
    base = sketch_of(values)
    assert lb.sketches_agree(base, base)
    assert lb.sketches_agree(sketch_of(values * 1.0009), base)
    assert not lb.sketches_agree(sketch_of(values * 1.0011), base)
    assert not lb.sketches_agree(sketch_of(values * 0.9989), base)
    assert not lb.sketches_agree(sketch_of(values[:-1]), base)
    # 16 of 64 may differ, whichever they are and by however much.
    rng = np.random.default_rng(0)
    for changed, agree in ((16, True), (17, False)):
        for _ in range(5):
            other = values.copy()
            other[rng.choice(64, changed, replace=False)] *= 5.0
            assert lb.sketches_agree(sketch_of(other), base) is agree
            assert lb.sketches_agree(base, sketch_of(other)) is agree
    # The mean of the logarithms is told and not compared: one row of 40,000 can move it.
    assert lb.sketches_agree(sketch_of(values, mean_log=3.0), base)


@pytest.mark.parametrize(("k", "needed"), [(1, 1), (2, 2), (3, 3), (4, 3), (5, 4), (63, 48)])
def test_agreement_of_short_files(k, needed):
    values = np.linspace(0.05, 0.3, k)
    if k == 1:  # one prediction is a constant one
        assert not lb.sketches_agree(sketch_of(values), sketch_of(values))
        return
    for same in range(k + 1):
        other = np.where(np.arange(k) < same, values, values * 3.0)
        assert lb.sketches_agree(sketch_of(other), sketch_of(values)) == (same >= needed)


def test_constant_predictions_are_never_compared():
    varied = np.linspace(0.05, 0.3, 64)
    for constant in (np.full(64, 0.1), 0.1 * np.linspace(1.0, 1.0009, 64)):
        for a, b in ((constant, constant), (constant, varied), (varied, constant)):
            assert not lb.sketches_agree(sketch_of(a), sketch_of(b))
    # Nor is a file that has the constant of another one in most rows.
    mostly = np.where(np.arange(64) < 60, 0.1, 0.5)
    assert not lb.sketches_agree(sketch_of(mostly), sketch_of(np.full(64, 0.1)))
    assert not lb.sketches_agree(sketch_of(np.full(64, 0.1)), sketch_of(mostly))
    nearly = 0.1 * np.linspace(1.0, 1.0011, 64)
    assert lb.sketches_agree(sketch_of(nearly), sketch_of(nearly))


@pytest.mark.filterwarnings("ignore:.*have no claims:RuntimeWarning")  # rare levels, few rows
def test_honest_models_do_not_agree():
    """Other model, fewer training rows, other seed: far from three quarters on an open task."""
    pytest.importorskip("lightgbm")
    pytest.importorskip("statsmodels")
    from insbench import Dataset
    from insbench.baselines import LightGBMPoisson, PoissonGLM
    from insbench.suite import open_task

    task = open_task("L2-O01", suite="suite-tiny")
    train, test = task.split("random", 0.2)
    fewer = Dataset.from_frame(train.to_frame().head(1200))
    small = {"num_boost_round": 60}
    kept = [
        lb.sketch("L2-O01", model.predict(test).astype("<f4"))
        for model in (
            PoissonGLM().fit(train),
            PoissonGLM().fit(fewer),
            LightGBMPoisson(**small).fit(train),
            LightGBMPoisson(**small, seed=1).fit(train),
        )
    ]
    for i, a in enumerate(kept):
        assert lb.sketches_agree(a, a)
        for b in kept[:i]:
            assert not lb.sketches_agree(a, b)
            same = np.isclose(a["values"], b["values"], rtol=1e-3, atol=0.0)
            assert np.count_nonzero(same) <= 16


def test_derived_auto(record_document):
    original = Result(record_document("original"))
    second = Result(record_document("a-second", submitter={"id": 7}))

    def scaled(factor):
        return {
            name: sketch_of([v * factor for v in item["values"]])
            for name, item in original.sketches.items()
        }

    sketches, entries = scaled(1.0005), [original, second]
    both = [similar("a-second", 2), similar("original", 2)]
    assert lb.derived_auto(sketches, 99, entries) == both
    assert lb.derived_auto(sketches, 7, entries) == [similar("original", 2)]
    one = dict([next(iter(sketches.items()))])
    assert lb.derived_auto(one, 99, entries) == [similar("a-second"), similar("original")]
    renamed = dict(zip(["L1-H01.frequency.npy"], one.values(), strict=True))
    assert lb.derived_auto(renamed, 99, entries) == []
    assert lb.derived_auto(scaled(0.5), 99, entries) == []
    lb.check_result(record_document(derived_auto=both), signed=False)


def test_a_record_with_every_sketch_has_the_stated_size(record_document):
    # Spec §14.9.4: about 0.5 MB with all 360 sketches.
    values = np.linspace(0.05, 0.3, 40_000, dtype=np.float32)
    names = [
        f"{cell}-{part}{world:02d}.{target}.npy"
        for cell in ("L0", "L1", "L2", "L3", "L4", "L4T")
        for part, count in (("H", 12), ("O", 8))
        for world in range(1, count + 1)
        for target in lb.TARGETS
    ]
    one = lb.sketch("L0-H01", values)
    record = record_document(source={"n_files": 360})
    record["sketch"] = dict.fromkeys(names, one)
    size = len(lb.result_file(lb.sign_result(record, KEY))[1])
    assert 400_000 < size < 600_000


# --- the practice key ------------------------------------------------------------------


def test_the_practice_key_is_the_public_one():
    data = (ROOT / "leaderboard" / "practice.key").read_bytes()
    assert data == _keys.PRACTICE_KEY.hex().encode("ascii")
    assert len(data) == 64
