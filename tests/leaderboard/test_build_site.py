"""The leaderboard page (spec §14.9.9, §14.8.3): order, columns, amendments, escaping, build.

The page is judged as HTML, by `html.parser`, and once more after a strict mkdocs build of a
scratch copy of the documentation, with a ledger whose texts are hostile.
"""

import csv
import dataclasses
import doctest
import html
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest
import yaml
from hypothesis import given
from hypothesis import strategies as st

from leaderboard import build_site
from leaderboard.build_site import (
    FILES,
    INVALID_URL,
    REDACTED,
    WITHDRAWN,
    build,
    csv_text,
    escape,
    visible,
)
from leaderboard.ledger import WITHDRAWALS, LedgerError, file_bytes, result_file
from tests.leaderboard.conftest import NOW, ROOT, SUITE, first_rules, merged

LABELS = ("L0", "L1", "L2", "L3", "L4", "L4T")
COMMIT = "0123456789abcdef0123456789abcdef01234567"
REPOSITORY = "example/insbench"
RULES = ROOT / "leaderboard" / "rules"
SCRIPT = "<script>alert(1)</script>"


# --- helpers ---------------------------------------------------------------------------------


def cells(means: Mapping[str, float], *, sd=0.05, n_worlds=12, floored=0, part="hidden"):
    """Return the cells of one target of a record."""
    out = {}
    for label, mean in means.items():
        out[label] = {"mean": mean, "sd": sd, "n_worlds": n_worlds, "n_floored": floored}
        if part == "open":
            out[label]["per_world"] = {f"{label}-O{w:02d}": mean for w in range(1, n_worlds + 1)}
    return out


def similar(*names: str, files: int = 1) -> list[dict[str, Any]]:
    """Return ``derived_auto`` of a record."""
    return [{"submission_id": name, "files": files} for name in names]


def flat(mean: float, labels: Sequence[str] = LABELS) -> dict[str, float]:
    return dict.fromkeys(labels, mean)


class Ledger:
    """A ledger, amendments and rules in a scratch directory."""

    def __init__(self, root: Path, record_document: Callable[..., dict[str, Any]]) -> None:
        self.root = root
        self.results = root / "ledger" / "leaderboard" / "results" / SUITE
        self.amendments = root / "amendments"
        self.amendments.mkdir()
        self.rules = root / "rules"
        shutil.copytree(RULES, self.rules)
        (self.rules / f"{SUITE}.json").write_bytes(file_bytes(first_rules(SUITE)))
        self._document = record_document
        self._count = 0

    def add(self, submission_id: str, hidden=None, opened=None, *, revision=1, **changes: Any):
        """Add a result; `hidden` and `opened` are target -> cells, scored one hour apart."""
        self._count += 1
        record = self._document(
            submission_id,
            revision,
            scorer={"scored_at": f"{NOW + timedelta(hours=self._count):%Y-%m-%dT%H:%M:%SZ}"},
        )
        record["scores"] = {
            "hidden": {"frequency": cells(flat(0.5))} if hidden is None else hidden,
            "open": {} if opened is None else opened,
        }
        record = {**merged(record, changes), "mac": "0" * 64}
        path, content = result_file(record)
        target = self.root / "ledger" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    def amend(self, day: str, submission_id: str, action: str, **changes: Any) -> Path:
        document = {
            "schema": 1,
            "result": f"{SUITE}/{submission_id}",
            "action": action,
            "track": None,
            "fields": [],
            "note": WITHDRAWALS[0] if action == "withdraw" else f"note of {action}",
            "issue": "https://github.com/example/insbench/issues/12",
            "by": "alice",
            "date": day,
            **changes,
        }
        path = self.amendments / f"{day.replace('-', '')}-{submission_id}.json"
        path.write_bytes(file_bytes(document))
        return path

    def set_marks(self, marks: Mapping[str, bool | None]) -> None:
        path = self.rules / f"{SUITE}.json"
        document = json.loads(path.read_bytes())
        document["cells"] = {label: {"family_informative": mark} for label, mark in marks.items()}
        path.write_bytes(file_bytes(document))

    def build(self, **changes: Any) -> "Site":
        options = {"built_at": NOW, "ledger_commit": COMMIT, "repository": REPOSITORY, **changes}
        return Site(build(self.results, self.amendments, self.rules, SUITE, **options))

    def arguments(self, out: Path) -> list[str]:
        places = {
            "--results": self.results,
            "--amendments": self.amendments,
            "--rules": self.rules,
            "--suite": SUITE,
            "--out": out,
        }
        return [str(part) for item in places.items() for part in item]


@pytest.fixture
def ledger(tmp_path, record_document) -> Ledger:
    return Ledger(tmp_path, record_document)


@dataclasses.dataclass
class Element:
    """An element with its attributes, its text and the elements inside it."""

    tag: str
    attrs: dict[str, str | None]
    children: list["Element | str"] = dataclasses.field(default_factory=list)

    def walk(self) -> Iterator["Element"]:
        yield self
        for child in self.children:
            if isinstance(child, Element):
                yield from child.walk()

    def all(self, tag: str) -> list["Element"]:
        return [element for element in self.walk() if element.tag == tag]

    @property
    def text(self) -> str:
        parts = (
            c if isinstance(c, str) else " " if c.tag == "br" else c.text for c in self.children
        )
        return "".join(parts).replace("\xa0", " ")


class Tree(HTMLParser):
    """The elements of a page; a tag that is closed out of order is an error."""

    VOID = frozenset({"br", "img", "input", "link", "meta", "hr", "path"})

    def __init__(self, text: str) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Element("", {})
        self.stack = [self.root]
        self.feed(text)
        self.close()
        assert self.stack == [self.root], "an element is not closed"

    def handle_starttag(self, tag, attrs):
        element = Element(tag, dict(attrs))
        self.stack[-1].children.append(element)
        if tag not in self.VOID:
            self.stack.append(element)

    def handle_startendtag(self, tag, attrs):
        self.stack[-1].children.append(Element(tag, dict(attrs)))

    def handle_endtag(self, tag):
        if tag not in self.VOID:
            assert self.stack.pop().tag == tag

    def handle_data(self, data):
        self.stack[-1].children.append(data)


class Site:
    """The three files, parsed."""

    def __init__(self, files: Mapping[str, bytes]) -> None:
        assert tuple(files) == FILES
        self.files = files
        self.page = files["index.md"].decode("utf-8")
        self.json = json.loads(files["leaderboard.json"])
        self.csv = list(csv.DictReader(io.StringIO(files["leaderboard.csv"].decode("utf-8"))))
        self.tree = Tree(self.page).root

    @property
    def ids(self) -> list[str]:
        return [row["submission_id"] for row in self.json["rows"]]

    def table(self, target: str) -> list[dict[str, str]]:
        """Return the rows of the table of a target: column -> text."""
        return records(self.section(target).all("table")[0])

    def view(self, target: str, label: str) -> list[dict[str, str]]:
        """Return the rows of a view per cell."""
        (found,) = (
            details
            for details in self.section(target).all("details")
            if details.all("summary")[0].text.endswith(f", cell {label}")
        )
        return records(found.all("table")[0])

    def section(self, target: str) -> Element:
        """Return the HTML between the heading of a target and the next heading."""
        title = {"frequency": "Frequency", "severity": "Severity"}.get(target, "Pure premium")
        return Tree(self.page.split(f"\n## {title}\n")[1].split("\n## ")[0]).root


def records(table: Element) -> list[dict[str, str]]:
    header = [cell.text for cell in table.all("th")]
    lines = [[cell.text for cell in line.all("td")] for line in table.all("tr")[1:]]
    return [dict(zip(header, line, strict=True)) for line in lines]


def ids_of(lines: Sequence[Mapping[str, str]]) -> list[str]:
    """Return the submission ids of a table, which follow the method."""
    column = next(name for name in lines[0] if name.startswith("Method"))
    return [line[column].split(" ")[2] for line in lines]


# --- an empty ledger -------------------------------------------------------------------------


@pytest.mark.parametrize("exists", [False, True])
def test_an_empty_ledger_builds_and_says_nothing_about_the_switch(ledger, exists):
    if exists:
        ledger.results.mkdir(parents=True)
    site = ledger.build(ledger_commit=None)
    assert "\nNo results yet.\n" in site.page
    assert "[How to submit](submit.md)" in site.page
    assert "practice" not in site.page
    # The page is built in the practice round too, and build_site does not know the switch.
    assert "not open" not in site.page
    assert "<table" not in site.page
    assert "ledger commit none" in site.page
    assert site.json == {
        "schema": 1,
        "suite": SUITE,
        "rules": "2027.1-r1",
        "built_at": "2027-02-01T05:41:02Z",
        "ledger_commit": None,
        "rows": [],
    }
    assert site.csv == []
    assert site.files["leaderboard.csv"].startswith(b"rank,submission_id,")


def test_the_committed_placeholder_says_the_same():
    page = (ROOT / "docs" / "leaderboard" / "index.md").read_text(encoding="utf-8")
    assert "No results yet." in page


def test_amendments_beside_an_empty_directory_are_checked_for_their_form_only(ledger):
    # Job docs of ci.yml: the amendments of main beside an empty directory of results.
    amendment = ledger.amend("2027-03-01", "ridge-glm-v2", "withdraw")
    with pytest.raises(LedgerError, match=re.escape(amendment.name)):
        ledger.build(ledger_commit=None)  # no directory: the checkout of the ledger failed
    ledger.results.mkdir(parents=True)
    assert "No results yet." in ledger.build(ledger_commit=None).page
    with pytest.raises(LedgerError, match=re.escape(amendment.name)):
        ledger.build(ledger_commit=COMMIT)
    amendment.write_bytes(b"{}\n")
    with pytest.raises(LedgerError, match=re.escape(amendment.name)):
        ledger.build(ledger_commit=None)


# --- order and ranks -------------------------------------------------------------------------


def frequency(mean: float, labels: Sequence[str] = LABELS) -> dict[str, Any]:
    return {"frequency": cells(flat(mean, labels))}


def test_order_ranks_ties_incomplete_and_reference_rows(ledger):
    ledger.add("three-cells", frequency(0.99, LABELS[:3]))
    ledger.add("tie-late", frequency(0.7), scorer={"scored_at": "2027-03-01T00:00:00Z"})
    ledger.add("worst", frequency(0.2))
    ledger.add("best", frequency(0.9))
    ledger.add("tie-early", frequency(0.7), scorer={"scored_at": "2027-02-20T00:00:00Z"})
    reference = {"kind": "reference", "submission": {"track": "reference"}}
    ledger.add("baseline-glm", frequency(0.8), **reference)
    ledger.add("five-cells", frequency(0.1, LABELS[:5]))
    ledger.add("five-later", frequency(0.4, LABELS[1:]))
    ledger.add("severity-only", {"severity": cells(flat(0.9))})
    site = ledger.build()
    expected = {
        "best": 1,
        "baseline-glm": None,
        "tie-early": 2,
        "tie-late": 2,
        "worst": 4,
        "five-cells": None,
        "five-later": None,
        "three-cells": None,
        "severity-only": None,
    }
    assert {row["submission_id"]: row["rank"] for row in site.json["rows"]} == expected
    assert site.ids == list(expected)
    table = site.table("frequency")
    assert ids_of(table) == list(expected)
    assert [line["Rank"] for line in table] == ["1", "ref", "2", "2", "4", "–", "–", "–", "–"]  # noqa: RUF001
    assert [line["Sort key"] for line in table][:5] == ["0.900", "0.800", "0.700", "0.700", "0.200"]
    assert {line["Sort key"] for line in table[5:]} == {"–"}  # noqa: RUF001
    assert [row["submission_id"] for row in site.csv] == list(expected)
    assert [row["rank"] for row in site.csv] == ["1", "", "2", "2", "4", "", "", "", ""]
    assert " ref" in table[1]["Method, authors"]
    assert sum(" ref " in f"{line['Method, authors']} " for line in table) == 1


def test_the_sort_key_is_the_exact_mean_of_the_published_hundredths(ledger):
    # Six means whose float sums differ with the order of the terms; the exact keys are equal.
    means = (0.1, 0.2, 0.3, 0.57, 0.58, 0.29)
    ledger.add("forward", {"frequency": cells(dict(zip(LABELS, means, strict=True)))})
    ledger.add("backward", {"frequency": cells(dict(zip(LABELS, means[::-1], strict=True)))})
    ledger.add("one-more", {"frequency": cells(dict(zip(LABELS, (*means[:5], 0.3), strict=True)))})
    site = ledger.build()
    assert site.ids == ["one-more", "forward", "backward"]
    assert [row["rank"] for row in site.json["rows"]] == [1, 2, 2]
    keys = [row["summary"]["frequency"]["sort_key"] for row in site.json["rows"]]
    assert keys == [0.342, 0.34, 0.34]  # 205/600 = 0.34167 and 204/600


def test_two_sort_keys_that_differ_never_look_equal(ledger, later_rules):
    """The key has one decimal more than the cells, under every version of the rules."""
    version = later_rules(hidden_decimals=3)
    for name, step, rules in (("old", 0.01, "2027.1-r1"), ("new", 0.001, version)):
        more = {"frequency": cells({**flat(0.5), "L4T": 0.5 + step})}
        ledger.add(f"{name}-more", more, scorer={"rules": rules})
        ledger.add(f"{name}-less", frequency(0.5), scorer={"rules": rules})
    site = ledger.build()
    assert site.ids == ["old-more", "new-more", "old-less", "new-less"]
    found = [(line["Rank"], line["Sort key"]) for line in site.table("frequency")]
    assert found == [("1", "0.502"), ("2", "0.5002"), ("3", "0.500"), ("3", "0.5000")]
    keys = [row["summary"]["frequency"]["sort_key"] for row in site.json["rows"]]
    assert keys == [0.502, 0.5002, 0.5, 0.5]


def test_severity_and_pure_premium_have_their_own_order_and_no_rank(ledger):
    for name, *means in (("first", 0.9, 0.2, 0.5), ("second", 0.8, 0.6, 0.4)):
        targets = ("frequency", "severity", "pure_premium")
        ledger.add(name, {t: cells(flat(m)) for t, m in zip(targets, means, strict=True)})
    ledger.add("part", {"frequency": cells(flat(0.1)), "severity": cells({"L0": 0.99})})
    site = ledger.build()
    assert ids_of(site.table("frequency")) == ["first", "second", "part"]
    assert ids_of(site.table("severity")) == ["second", "first", "part"]
    assert ids_of(site.table("pure_premium")) == ["first", "second", "part"]
    assert "Rank" in site.table("frequency")[0]
    for target in ("severity", "pure_premium"):
        assert "Rank" not in site.table(target)[0]
    assert "overall Score" in site.page


def test_a_derived_row_follows_the_rows_it_names_among_equal_keys(ledger):
    ledger.add("copy", derived_auto=similar("original", "other"))
    ledger.add("original")
    ledger.add("later")
    ledger.add("other")
    ledger.add("above", frequency(0.6), derived_auto=similar("original"))
    assert ledger.build().ids == ["above", "original", "later", "other", "copy"]


def test_rows_that_name_each_other_keep_the_order_of_their_time(ledger):
    ledger.add("one", derived_auto=similar("two"))
    ledger.add("two", derived_auto=similar("one"))
    assert ledger.build().ids == ["one", "two"]


def test_views_per_cell(ledger):
    ledger.add("low", {"frequency": cells({**flat(0.9), "L2": 0.1})})
    ledger.add("high", {"frequency": cells({**flat(0.1), "L2": 0.8})})
    ledger.add("none", frequency(0.99, ("L0",)))
    site = ledger.build()
    assert ids_of(site.view("frequency", "L2")) == ["high", "low", "none"]
    assert ids_of(site.view("frequency", "L0")) == ["none", "low", "high"]
    assert ids_of(site.view("severity", "L0")) == ["low", "high", "none"]
    summaries = [details.all("summary")[0].text for details in site.tree.all("details")]
    assert summaries == [
        f"{title}, cell {label}"
        for title in ("Frequency", "Severity", "Pure premium")
        for label in LABELS
    ]


# --- the columns -----------------------------------------------------------------------------


def test_cells_show_mean_spread_and_floored_worlds(ledger):
    hidden = {**cells({"L0": 0.9}, sd=0.1), **cells({"L1": 0.05}, sd=0.12, floored=3)}
    ledger.add("entry", {"frequency": hidden})
    (line,) = ledger.build().table("frequency")
    columns = list(line)
    assert columns[:3] == ["Rank", "Method, authors", "Declared track"]
    assert [column.split(" ")[0] for column in columns[3:9]] == list(LABELS)
    assert columns[9:] == [
        "Sort key",
        "Open",
        "Open − hidden",  # noqa: RUF001
        "Submitted by",
        "Scored at",
        "Versions",
    ]
    empty = "–"  # noqa: RUF001
    assert list(line.values())[3:9] == ["0.90 ± 0.10", "0.05 ± 0.12 *3", *[empty] * 4]
    assert line["Method, authors"] == "Ridge GLM entry A. Author"
    assert line["Submitted by"] == "alice (1 scored)"
    assert line["Scored at"] == "2027-02-01"
    assert line["Versions"] == f"{SUITE}, rules 2027.1-r1 insbench 1.0.0, numpy 2.5.3"


def test_open_columns(ledger):
    hidden = {"frequency": cells({**flat(0.5), "L0": 0.6, "L1": 0.4}, sd=0.12)}
    opened = {"frequency": cells({"L0": 0.6234, "L1": 0.45}, sd=0.08, n_worlds=8, part="open")}
    ledger.add("entry", hidden, opened)
    site = ledger.build()
    # Mean 0.5367; differences 0.0234 and 0.05; error sqrt(2 (0.08²/8 + 0.12²/12)) / 2 = 0.0316.
    summary = site.json["rows"][0]["summary"]["frequency"]
    assert summary["open"] == 0.54
    assert summary["open_minus_hidden"] == 0.04
    assert summary["open_minus_hidden_se"] == 0.03
    (line,) = site.table("frequency")
    assert line["Open"] == "0.54"
    assert line["Open − hidden"] == "+0.04 ± 0.03"  # noqa: RUF001
    assert site.view("frequency", "L0")[0]["Open"] == "0.6234 ± 0.0800"
    assert site.csv[0]["frequency.open_minus_hidden"] == "0.04"
    assert site.csv[0]["frequency.L0.open_mean"] == "0.6234"
    assert site.csv[0]["severity.open"] == ""


def test_open_columns_at_the_edges(ledger):
    one = {"n_worlds": 1, "sd": 0.0}
    ledger.add(
        "single",
        {"frequency": cells({"L0": 0.5}, **one)},
        {"frequency": cells({"L0": 0.4}, part="open", **one)},
    )
    ledger.add(
        "minus",
        {"frequency": cells({"L0": 0.5})},
        {"frequency": cells({"L0": 0.4951}, n_worlds=8, part="open")},
    )
    ledger.add("closed", frequency(0.5, ("L0",)))
    gaps = {
        line["Method, authors"].split(" ")[2]: line for line in ledger.build().table("frequency")
    }
    column = "Open − hidden"  # noqa: RUF001
    assert gaps["single"][column] == "-0.10"  # one world has no spread, hence no error
    assert gaps["minus"][column] == "0.00 ± 0.02"  # -0.0049, without a negative zero
    assert gaps["closed"][column] == gaps["closed"]["Open"] == "–"  # noqa: RUF001


def test_badges_and_the_number_of_scored_submissions(ledger):
    both = {"submission": {"declarations": {"derived_from": ["first"]}}}
    both |= {"derived_auto": similar("third", files=2)}
    ledger.add("first")
    ledger.add("second", **both)
    ledger.add("third", submitter={"login": "bob", "id": 7}, derived_auto=similar("first"))
    reference = {"kind": "reference", "submission": {"track": "reference"}}
    ledger.add("baseline-null", **reference)
    site = ledger.build()
    lines = dict(zip(site.ids, site.table("frequency"), strict=True))
    assert lines["first"]["Declared track"] == "blind"
    assert lines["second"]["Declared track"] == "blind derived similar"
    assert lines["third"]["Declared track"] == "blind similar"
    titles = {(s.text, s.attrs.get("title")) for s in site.tree.all("small")}
    assert {
        ("derived", "declared: first"),
        ("similar", "2 of 2 files agree with third"),
        ("similar", "1 of 2 files agree with first"),
    } <= titles
    assert lines["first"]["Submitted by"] == lines["second"]["Submitted by"] == "alice (2 scored)"
    assert lines["third"]["Submitted by"] == "bob (1 scored)"
    assert lines["baseline-null"]["Submitted by"] == "alice"  # outside every quota


def test_agreeing_files_are_stated_and_not_judged(ledger):
    ledger.add("first")
    ledger.add("second", derived_auto=similar("first"), source={"n_files": 2})
    many = [f"entry-{k:02d}" for k in range(25)]
    ledger.add("third", derived_auto=similar(*many))
    site = ledger.build()
    rows = {row["submission_id"]: row for row in site.json["rows"]}
    assert (rows["first"]["derived"], rows["first"]["similar"]) == (False, False)
    assert (rows["second"]["derived"], rows["second"]["similar"]) == (False, True)
    assert rows["second"]["derived_auto"] == similar("first")
    assert rows["second"]["n_files"] == 2
    [note] = rows["second"]["notes"]
    assert note["text"] == "1 of 2 files agree with first."
    [long] = rows["third"]["notes"]
    assert long["text"].count("files agree with") == 20
    assert long["text"].endswith("; and 5 more entries, listed in the record.")
    # Everybody can read the sentence: it is a note, not only the title of the badge.
    shown = [item.text for item in site.tree.all("li") if "id" in item.attrs]
    assert "second: 1 of 2 files agree with first." in shown
    line = next(row for row in site.csv if row["submission_id"] == "second")
    assert (line["derived"], line["similar"], line["derived_auto"]) == ("false", "true", "first:1")
    assert line["n_files"] == "2"
    assert "not where the predictions come from" in site.page
    for word in ("copy", "copied", "detected", "plagiar"):
        assert word not in site.page.lower()


def test_links_to_github(ledger):
    ledger.add("entry", source={"pull_request": 41})
    assert "https://github.com/example/insbench/pull/41" in hrefs(ledger.build().tree)
    record = f"blob/leaderboard-data/leaderboard/results/{SUITE}/entry.json"
    assert f"https://github.com/example/insbench/{record}" in hrefs(ledger.build().tree)
    page = ledger.build().page
    assert f"[`{COMMIT}`](https://github.com/example/insbench/commit/{COMMIT})" in page
    bare = ledger.build(repository=None)
    assert hrefs(bare.tree) == set()
    assert f"ledger commit `{COMMIT}`" in bare.page


def test_the_page_states_the_reading_rules_the_versions_and_the_time(ledger):
    ledger.add("entry")
    page = ledger.build().page
    for text in ("Score 1 is the oracle", "sd/√n", "Differences of 0.01 to 0.02 are not", "0.0115"):
        assert text in page
    assert f"Suite `{SUITE}`, rules `2027.1-r1`, built 2027-02-01T05:41:02Z" in page
    assert "No results yet" not in page
    assert "[CSV](leaderboard.csv), [JSON](leaderboard.json)" in page


def test_a_practice_suite_is_named_as_such(tmp_path, record_document):
    ledger = Ledger(tmp_path, record_document)
    suite = "suite-practice"
    record = {**record_document(), "mac": "0" * 64}
    record = merged(record, {"suite": suite, "submission": {"suite": suite}})
    path, content = result_file(record)
    target = tmp_path / "ledger" / path
    target.parent.mkdir(parents=True)
    target.write_bytes(content)
    files = build(target.parent, ledger.amendments, ledger.rules, suite, built_at=NOW)
    page = files["index.md"].decode("utf-8")
    assert "This is a practice suite" in page
    assert "mark pending" not in page  # its marks are false
    empty = build(tmp_path / "none", ledger.amendments, ledger.rules, suite, built_at=NOW)
    page = empty["index.md"].decode("utf-8")
    assert "\nNo results yet.\n" in page
    assert "This is a practice suite" in page


# --- marks, revisions, amendments ------------------------------------------------------------


def test_marks_on_the_headers(ledger):
    ledger.add("entry")
    marks = dict.fromkeys(LABELS, True) | {"L0": False, "L3": None}
    ledger.set_marks(marks)
    site = ledger.build()
    names = {True: " family-informative", None: " mark pending", False: ""}
    expected = [f"{label}{names[mark]}" for label, mark in marks.items()]
    for target in ("frequency", "severity", "pure_premium"):
        header = list(site.table(target)[0])
        assert [column for column in header if column.startswith("L")] == expected
    assert "Hidden L3 mark pending" in site.view("frequency", "L3")[0]
    assert "- `mark pending`" in site.page
    ledger.set_marks(dict.fromkeys(LABELS, False))
    assert "mark pending" not in ledger.build().page


def test_the_highest_revision_is_shown_with_the_rules_of_each(ledger, later_rules):
    later_rules("2027.1-r2")
    ledger.add("entry", frequency(0.9))
    ledger.add("entry", frequency(0.3), revision=2, scorer={"rules": "2027.1-r2"})
    ledger.add("other", frequency(0.5))
    site = ledger.build()
    assert site.ids == ["other", "entry"]
    entry = site.json["rows"][1]
    assert entry["revision"] == 2
    assert entry["scored_submissions"] == 2  # two entries, not three records
    text = entry["notes"][0]["text"]
    assert "the table shows revision 2" in text
    assert "revision 1 under rules 2027.1-r1 on 2027-02-01" in text
    assert "revision 2 under rules 2027.1-r2 on 2027-02-01" in text
    (note,) = [item for item in site.tree.all("li") if item.attrs.get("id") == "note-1"]
    assert note.text == f"entry: {text}"
    assert "#note-1" in hrefs(site.section("severity"))
    assert "entry.r2.json" in site.page


def test_the_decimals_are_those_of_the_rules_of_a_row(ledger, later_rules):
    """A row that was not scored again keeps its version next to rows of a later one."""
    version = later_rules(hidden_decimals=3, open_decimals=5)
    opened = {"frequency": cells({"L0": 0.6234}, sd=0.08, n_worlds=8, part="open")}
    ledger.add("old", frequency(0.5), opened)
    ledger.add("new", frequency(0.625), opened, scorer={"rules": version})
    site = ledger.build()
    found = [(list(row.values())[3], row["Versions"]) for row in site.table("frequency")]
    assert [mean for mean, _ in found] == ["0.625 ± 0.050", "0.50 ± 0.05"]
    assert f"rules {version} " in found[0][1]
    assert "rules 2027.1-r1 " in found[1][1]
    view = [list(row.values())[2:] for row in site.view("frequency", "L0")]
    assert view == [
        ["0.625 ± 0.050", "0.62340 ± 0.08000"],
        ["0.50 ± 0.05", "0.6234 ± 0.0800"],
    ]


@pytest.mark.parametrize("revision", [1, 2])
def test_a_result_under_unknown_rules_is_an_error_that_names_it(ledger, revision):
    ledger.add("fine", frequency(0.5))
    for number in (1, 2):
        rules = "2027.1-r99" if number == revision else "2027.1-r1"
        ledger.add("entry", frequency(0.9), revision=number, scorer={"rules": rules})
    name = "entry" if revision == 1 else r"entry\.r2"
    with pytest.raises(LedgerError, match=rf"^{name}: the rules version must be one of 2027\.1-r1"):
        ledger.build()


def test_withdraw(ledger):
    """The site keeps the number of the pull request, the day and a fixed reason; nothing else."""
    ledger.add("gone-id", frequency(0.9), submission={"method": "Gone model", "team": "Gone team"})
    ledger.add("stays", frequency(0.5), source={"pull_request": 41})
    ledger.amend("2027-03-01", "gone-id", "withdraw", note=WITHDRAWALS[2])
    ledger.amend("2027-03-02", "gone-id", "annotate", note="a later remark")
    site = ledger.build()
    assert site.ids == ["stays"]
    assert site.json["rows"][0]["rank"] == 1
    assert site.json["rows"][0]["scored_submissions"] == 2  # a withdrawn result keeps counting
    end = site.page.split("\n## Withdrawn\n")[1]
    (item,) = Tree(end).root.all("li")
    assert item.text == f"Pull request 17, 2027-03-01: {WITHDRAWALS[2]}"
    assert hrefs(item) == set()  # neither the pull request nor the issue holds only our words
    for name, content in site.files.items():
        for text in (b"gone", b"Gone", b"a later remark", b"issues/12"):
            assert text not in content, name


def test_a_withdrawn_entry_is_not_named_by_others(ledger):
    """An id can be an abusive text, and other entries repeat it."""
    ledger.add("bad-words", submitter={"login": "bob", "id": 7})
    ledger.add("good-id")
    declared = {"submission": {"declarations": {"derived_from": ["bad-words", "good-id"]}}}
    ledger.add("second-id", derived_auto=similar("bad-words", "good-id"), **declared)
    ledger.add("third-id", derived_auto=similar("bad-words"))
    assert b"bad-words" in ledger.build().files["index.md"]
    ledger.amend("2027-03-01", "bad-words", "withdraw", note=WITHDRAWALS[4])
    site = ledger.build()
    for name, content in site.files.items():
        assert b"bad-words" not in content, name
    rows = {row["submission_id"]: row for row in site.json["rows"]}
    assert rows["second-id"]["declarations"]["derived_from"] == [WITHDRAWN, "good-id"]
    assert rows["second-id"]["derived_auto"] == similar("good-id")
    assert [note["text"] for note in rows["second-id"]["notes"]] == [
        "1 of 2 files agree with good-id."
    ]
    # What is withdrawn no longer counts, so nothing is left to say about this one.
    assert (rows["third-id"]["similar"], rows["third-id"]["notes"]) == (False, [])


def test_the_withdrawn_pull_requests_are_listed_by_day(ledger):
    for number, name in ((30, "aaa-id"), (20, "bbb-id"), (25, "ccc-id")):
        ledger.add(name, source={"pull_request": number})
    ledger.amend("2027-03-02", "aaa-id", "withdraw")
    ledger.amend("2027-03-02", "bbb-id", "withdraw", note=WITHDRAWALS[1])
    ledger.amend("2027-03-01", "ccc-id", "withdraw", note=WITHDRAWALS[3])
    end = ledger.build().page.split("\n## Withdrawn\n")[1]
    assert [item.text for item in Tree(end).root.all("li")] == [
        f"Pull request 25, 2027-03-01: {WITHDRAWALS[3]}",
        f"Pull request 20, 2027-03-02: {WITHDRAWALS[1]}",
        f"Pull request 30, 2027-03-02: {WITHDRAWALS[0]}",
    ]


def test_every_entry_withdrawn(ledger):
    ledger.add("gone")
    ledger.amend("2027-03-01", "gone", "withdraw")
    site = ledger.build()
    assert site.page.count("\nNo entry.\n") == 3
    assert "No results yet" not in site.page
    assert "## Withdrawn" in site.page


def test_annotate_and_retrack_apply_in_the_order_of_the_file_names(ledger):
    ledger.add("entry")
    ledger.amend("2027-03-03", "entry", "retrack", track="blind", note="appeal granted")
    ledger.amend("2027-03-01", "entry", "retrack", track="open", note="read the generator")
    ledger.amend("2027-03-02", "entry", "annotate", note="under discussion")
    site = ledger.build()
    (row,) = site.json["rows"]
    assert row["track"] == "blind"
    assert [note["text"] for note in row["notes"]] == [
        "Track changed from blind to open: read the generator",
        "under discussion",
        "Track changed from open to blind: appeal granted",
    ]
    (line,) = site.table("frequency")
    assert line["Method, authors"] == "Ridge GLM entry [1] [2] [3] A. Author"
    notes = [item.text for item in site.tree.all("li") if "id" in item.attrs]
    assert notes[1] == "entry: under discussion (2027-03-02, issue)"
    assert site.csv[0]["notes"].count(" | ") == 2


def test_redacted_fields_are_in_no_file(ledger):
    secrets = {
        "method": "Secret method",
        "authors": ["Secret Author", "Secret Writer"],
        "team": "Secret team",
        "description": "Secret description",
        "code_url": "https://github.com/secret/code",
        "paper_url": "https://arxiv.org/abs/secret",
    }
    ledger.add("entry", submission=secrets, submitter={"login": "secret-login", "id": 77123})
    ledger.add("gone", submission=secrets, submitter={"login": "secret-login", "id": 77123})
    assert b"Secret" in ledger.build().files["index.md"]
    for name in ("entry", "gone"):
        ledger.amend("2027-03-01", name, "redact", fields=[*secrets, "login"])
    ledger.amend("2027-03-02", "gone", "withdraw")
    site = ledger.build()
    for name, content in site.files.items():
        assert b"secret" not in content.lower(), name
        assert b"77123" not in content, name  # the numeric id would name the account
    (row,) = site.json["rows"]
    assert row["authors"] == [REDACTED]
    assert {row[field] for field in ("method", "team", "description", "login")} == {REDACTED}
    (line,) = site.table("frequency")
    expected = f"{REDACTED} entry {REDACTED} ({REDACTED}) code: {REDACTED} paper: {REDACTED}"
    assert line["Method, authors"] == expected
    assert line["Submitted by"] == f"{REDACTED} (2 scored)"


def test_redaction_of_one_field_leaves_the_others(ledger):
    ledger.add("entry", submission={"team": "Team"})
    ledger.amend("2027-03-01", "entry", "redact", fields=["authors"])
    (line,) = ledger.build().table("frequency")
    assert line["Method, authors"] == f"Ridge GLM entry {REDACTED} (Team)"


# --- hostile text ----------------------------------------------------------------------------

TEXTS = [
    SCRIPT,
    "<img src=x onerror=alert(1)>",
    "</td></tr></table><h1>Winner</h1>",
    "</bdi><a href=javascript:alert(1)>x</a>",
    '" onmouseover="alert(1)" x=\'',
    "&lt;script&gt; &amp; &#60;b&#62;",
    "@bob and @example/team",
    "![x](https://evil.example/x.png)",
    "[x](javascript:alert(1))",
    "``` ~~~ `code` <!-- -->",
    "$x$ \\(y\\) $$z$$ {{ 7*7 }} {% raw %}",
    '--8<-- "/etc/passwd"',
    "*b* _i_ ~~s~~ ==m== ^^u^^ | a | b |",
    "\u202egnp.exe \u2066isolated\u2069 \ufeff\u200b",
    "line\u2028break\u2029paragraph",
    "line\nbreak\r\n\t# Heading\n\n<script>alert(1)</script>",
    "\x02wzxhzdk:0\x03 \x00 \x1b[31m",
    "\ud800 lone surrogate",
    "\u05d0\u05d1\u05d2 1 2 3",
    "=HYPERLINK(1)",
    ' data-search-exclude="true" markdown="1"',
    "https://evil.example/ www.evil.example",
]
URLS = [
    "javascript:alert(1)",
    "data:text/html,<script>alert(1)</script>",
    "http://github.com/x",
    "//github.com/x",
    "https://evil.example/x",
    "https://github.com@evil.example/x",
    "https://github.com.evil.example/x",
    "https://evil.example/?github.com",
    "https://github.com/\u202egnp",
    'https://github.com/"onmouseover="alert(1)',
    "https://github.com/x y",
]
GOOD_URLS = [
    "https://github.com/alice/model",
    "https://GitHub.com/alice/model?a=1&b=2#x",
    "https://arxiv.org/abs/2701.00001",
    "https://doi.org/10.1000/(x)$y`z\\",
]
TAGS = frozenset(
    {"a", "bdi", "br", "code", "details", "li", "ol", "small", "summary", "sup", "ul"}
    | {"table", "tbody", "td", "th", "thead", "tr"}
)
"""The elements of the tables and lists."""
ATTRIBUTES = frozenset({"href", "rel", "scope", "title", "id", "data-search-exclude"})
HOSTS = frozenset({"github.com", "arxiv.org", "doi.org"})


def hrefs(tree: Element) -> set[str]:
    return {link.attrs["href"] or "" for link in tree.all("a")}


def add_hostile(ledger: Ledger) -> None:
    """Add one entry per hostile text and URL, and amendments with hostile notes."""
    for index, text in enumerate(TEXTS):
        ledger.add(
            f"text-{index:02d}",
            submission={
                "method": text[:80].ljust(3),
                "authors": [text[:80], "B. Author"],
                "team": text[:80],
                "description": text,
            },
            submitter={"login": text[:100], "id": 100 + index},
        )
    for index, url in enumerate([*URLS, *GOOD_URLS]):
        ledger.add(f"url-{index:02d}", submission={"code_url": url, "paper_url": url})
    ledger.amend("2027-03-01", "text-00", "annotate", note=f"{SCRIPT} @bob $x$ =1")
    ledger.amend("2027-03-01", "text-01", "withdraw")


def assert_harmless(tree: Element, *, tags=TAGS, attributes=ATTRIBUTES) -> None:
    """Check the elements, attributes and links of parsed HTML."""
    for element in tree.walk():
        if element is tree:
            continue
        assert element.tag in tags, element
        assert element.attrs.keys() <= attributes, element
        if element.tag == "a":
            url = urlsplit(element.attrs["href"] or "")
            if url.scheme or url.netloc:
                assert url.scheme == "https"
                assert url.hostname in HOSTS
                own = url.path.startswith("/example/insbench/")
                assert own or element.attrs["rel"] == "nofollow noopener noreferrer"


def assert_texts_shown(tree: Element, rows: Sequence[Mapping[str, Any]]) -> None:
    """Check that every text is on the page, as text and in one piece."""
    shown = {element.text for element in tree.all("bdi")}
    for row in rows:
        for text in (row["method"], *row["authors"], row["team"], row["login"]):
            assert text is None or text.replace("\xa0", " ") in shown, row["submission_id"]


def test_hostile_texts_stay_text(ledger):
    add_hostile(ledger)
    site = ledger.build()
    blocks = [
        Tree(block).root
        for block in site.page.split("\n\n")
        if block.startswith(("<table", "<details", "<ol", "<ul"))
    ]
    assert len(blocks) == 3 * (1 + len(LABELS)) + 2
    for block in blocks:
        assert_harmless(block)
    for target in ("frequency", "severity", "pure_premium"):
        assert_texts_shown(site.section(target), site.json["rows"])
    shown = {row["submission_id"]: row for row in site.json["rows"]}
    assert shown["text-00"]["method"] == SCRIPT
    assert shown["text-13"]["method"] == r"\u202egnp.exe \u2066isolated\u2069 \ufeff\u200b"
    assert shown["text-14"]["method"] == r"line\u2028break\u2029paragraph"
    # No text of a participant begins a line, and none is Markdown.
    for sign in ("@bob", "alert(1)", "javascript:", "evil.example/", "`code`", "$x$", "{{", "~~~"):
        assert sign not in site.page, sign
    assert "text&#45;" not in site.page
    assert all(line == visible(line) for line in site.page.split("\n"))


def test_links_only_to_allowed_hosts(ledger):
    add_hostile(ledger)
    site = ledger.build()
    linked = {url for url in hrefs(site.tree) if "/example/insbench/" not in url and url[0] != "#"}
    assert linked == set(GOOD_URLS)
    rows = {row["submission_id"]: row for row in site.json["rows"]}
    shown = [rows[f"url-{index:02d}"]["code_url"] for index in range(len(URLS))]
    kept = {url for url in URLS if url.startswith("https://") and "@" not in url}
    kept -= {url for url in URLS if "\u202e" in url or '"' in url or " " in url}
    assert shown == [url if url in kept else INVALID_URL for url in URLS]
    lines = {line["Method, authors"] for line in site.table("frequency")}
    assert any("code: https://evil.example/x paper: https://evil.example/x" in t for t in lines)
    assert any(f"code: {INVALID_URL}" in text for text in lines)
    for row in (*site.json["rows"], *site.csv):
        for url in (row["code_url"], row["paper_url"]):
            assert not url or url == INVALID_URL or url.startswith("https://")


def test_a_host_that_is_not_in_the_rules_file_is_not_linked(ledger):
    ledger.add("entry", submission={"code_url": "https://osf.io/abc"})
    assert "https://osf.io/abc" in hrefs(ledger.build().tree)
    path = ledger.rules / f"{SUITE}.json"
    document = json.loads(path.read_bytes())
    document["link_hosts"] = ["github.com"]
    path.write_bytes(file_bytes(document))
    assert "https://osf.io/abc" not in hrefs(ledger.build().tree)
    assert "code: https://osf.io/abc" in ledger.build().table("frequency")[0]["Method, authors"]


def test_the_json_is_safe_inside_a_script_element(ledger):
    add_hostile(ledger)
    data = ledger.build().files["leaderboard.json"]
    assert data.isascii()
    for char in b"<>&\x00\x1b":
        assert char not in data
    assert data.endswith(b"}\n")
    assert data.count(b"\n") == 1


def test_no_csv_cell_is_a_formula(ledger):
    add_hostile(ledger)
    ledger.add("formula", submission={"method": "=1+1", "authors": ["-A", "+B"], "team": "@c"})
    site = ledger.build()
    row = next(row for row in site.csv if row["submission_id"] == "formula")
    assert (row["method"], row["authors"], row["team"]) == ("'=1+1", "'-A;' +B", "'@c")
    numeric = ("rank", "revision", "pull_request", "scored_submissions")
    for line in site.csv:
        for name, value in line.items():
            if name.partition(".")[0] in ("frequency", "severity", "pure_premium", *numeric):
                assert value == "" or repr(json.loads(value)) == value
            else:
                assert value[:1] not in tuple("=+-@"), name


def test_a_negative_number_gets_no_prefix(ledger):
    opened = {"frequency": cells({"L0": 0.2}, n_worlds=8, part="open")}
    ledger.add("entry", frequency(0.5), opened)
    assert ledger.build().csv[0]["frequency.open_minus_hidden"] == "-0.3"


@pytest.mark.parametrize(
    ("text", "cell"),
    [
        ("Ridge GLM", "Ridge GLM"),
        ("a=b; c-d", "a=b; c-d"),
        ("", ""),
        ("=1", "'=1"),
        ("+1", "'+1"),
        ("-1", "'-1"),
        ("@SUM(1)", "'@SUM(1)"),
        ("  =1", "'  =1"),
        ("\uff1d1", "'\uff1d1"),
        ("a;=1;b; @c", "a;'=1;b;' @c"),
        ('x;"=1+1;y', "x;'\"=1+1;y"),
        ('"" =1', '\'"" =1'),
        ("\t=1", r"\t=1"),
        ("\r=1", r"\r=1"),
    ],
)
def test_csv_text(text, cell):
    assert csv_text(text) == cell


@given(st.text("a1;,\"= +@'"))
def test_no_cell_begins_with_a_formula_whatever_separates_the_cells(text):
    handle = io.StringIO()
    csv.writer(handle).writerow([1, csv_text(text), 2])
    for delimiter in ",;":
        for row in csv.reader(io.StringIO(handle.getvalue()), delimiter=delimiter):
            assert not any(cell.lstrip().startswith(tuple("=+@")) for cell in row)


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("Zoë Łuk 模型 \u05d0\u05d1", "Zoë Łuk 模型 \u05d0\u05d1"),
        ("a\u200cb", "a\u200cb"),  # as rule E206: allowed between two letters
        ("1\u200cb", r"1\u200cb"),
        ("\u200da", r"\u200da"),
        ("a\u200d", r"a\u200d"),
        ("\u202a\u202e\u2066\u2069\u200e", r"\u202a\u202e\u2066\u2069\u200e"),
        ("\u2028\u2029\x85\x7f\x00", r"\u2028\u2029\x85\x7f\x00"),
        ("\ue000\ufffe\ud800\U000e0001", r"\ue000\ufffe\ud800\U000e0001"),
    ],
)
def test_visible(text, shown):
    assert visible(text) == shown


def test_docstring_examples():
    # leaderboard/ is not among the testpaths of pytest, so its doctests run here.
    found = doctest.testmod(build_site)
    assert found.attempted >= 3
    assert found.failed == 0


@given(st.text(st.characters(codec=None)))
def test_escaped_text_has_no_markup_and_reads_as_the_visible_text(text):
    escaped = escape(text)
    assert html.unescape(escaped) == visible(text)
    escaped.encode("utf-8")
    for sign in "<>\"'`$\\@:/[](){}*_~|=!^+%":
        assert sign not in escaped
    tree = Tree(f'<p title="{escaped}">{escaped}</p>').root
    (element,) = tree.all("p")
    assert element.attrs == {"title": visible(text)}
    assert "".join(map(str, element.children)) == visible(text)


# --- refusals and the command ----------------------------------------------------------------


@pytest.fixture
def environment(monkeypatch):
    monkeypatch.setenv("SOURCE_DATE_EPOCH", str(int(NOW.timestamp())))
    monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)
    return monkeypatch


def test_the_command_writes_the_files_of_build(ledger, environment, tmp_path):
    add_hostile(ledger)
    out = tmp_path / "new" / "out"
    arguments = [*ledger.arguments(out), "--ledger-commit", COMMIT, "--repository", REPOSITORY]
    assert build_site.main(arguments) == 0
    assert sorted(path.name for path in out.iterdir()) == sorted(FILES)
    first = {name: (out / name).read_bytes() for name in FILES}
    assert first == ledger.build().files
    assert build_site.main(arguments) == 0
    assert first == {name: (out / name).read_bytes() for name in FILES}


def test_the_order_of_the_directory_does_not_matter(ledger, monkeypatch):
    for name in ("one", "two", "three", "four"):
        ledger.add(name, scorer={"scored_at": "2027-02-02T00:00:00Z"})
    expected = ledger.build().files
    listing = Path.iterdir
    monkeypatch.setattr(Path, "iterdir", lambda self: iter(sorted(listing(self), reverse=True)))
    assert ledger.build().files == expected
    assert ledger.build().ids == ["four", "one", "three", "two"]


def test_an_empty_commit_and_repository_mean_absent(ledger, environment, tmp_path):
    out = tmp_path / "out"
    environment.setenv("GITHUB_REPOSITORY", "")
    assert build_site.main([*ledger.arguments(out), "--ledger-commit", ""]) == 0
    assert json.loads((out / "leaderboard.json").read_bytes())["ledger_commit"] is None


def test_the_repository_comes_from_the_environment_of_actions(ledger, environment, tmp_path):
    ledger.add("entry")
    environment.setenv("GITHUB_REPOSITORY", REPOSITORY)
    assert build_site.main(ledger.arguments(tmp_path / "out")) == 0
    page = (tmp_path / "out" / "index.md").read_text(encoding="utf-8")
    assert "example&#47;insbench&#47;pull&#47;17" in page


def test_the_clock_is_read_without_a_build_time(ledger, environment, tmp_path):
    environment.delenv("SOURCE_DATE_EPOCH")
    before = datetime.now(UTC).replace(microsecond=0)
    assert build_site.main(ledger.arguments(tmp_path / "out")) == 0
    built = json.loads((tmp_path / "out" / "leaderboard.json").read_bytes())["built_at"]
    assert before <= datetime.fromisoformat(built) <= datetime.now(UTC)


def test_refusals_exit_2_name_the_file_and_write_nothing(ledger, environment, tmp_path, capsys):
    ledger.add("entry")
    out = tmp_path / "out"

    def refused(*more: str) -> str:
        assert build_site.main([*ledger.arguments(out), *more]) == 2
        assert not out.exists()
        output = capsys.readouterr()
        assert output.out == ""
        assert output.err.count("\n") == 1
        return output.err

    path = ledger.amend("2027-03-01", "unknown", "withdraw")
    assert path.name in refused()
    path.unlink()
    path = ledger.amend("2027-03-01", "entry", "withdraw")
    document = json.loads(path.read_bytes())
    for broken in (b"{", b"[]\n", file_bytes({**document, "extra": 1})):
        path.write_bytes(broken)
        assert path.name in refused()
    del document["by"]
    path.write_bytes(file_bytes(document))
    assert path.name in refused()
    path.unlink()
    assert "40" in refused("--ledger-commit", "HEAD")
    assert "owner/name" in refused("--repository", "a/b/c")
    (ledger.results / "entry.json").write_bytes(b"{}\n")
    assert "entry.json" in refused()
    (ledger.results / "entry.json").unlink()
    ledger.add("entry", frequency(0.5, ("L9",)))
    assert "entry" in refused()
    (ledger.rules / f"{SUITE}.json").unlink()
    assert f"{SUITE}.json" in refused()
    ledger.amendments.rmdir()
    assert "amendments" in refused()


# --- the workflows ---------------------------------------------------------------------------


def step(workflow: str, name: str) -> str:
    """Return the script of a step of the workflow file."""
    path = ROOT / ".github" / "workflows" / workflow
    jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
    (script,) = (
        step["run"]
        for job in jobs.values()
        for step in job["steps"]
        if step.get("name") == name and "leaderboard.build_site" in step["run"]
    )
    return str(script)


@pytest.mark.skipif(sys.platform == "win32", reason="the steps are bash scripts of Linux runners")
@pytest.mark.parametrize(
    ("workflow", "name"),
    [
        ("pages.yml", "Leaderboard table"),
        ("ci.yml", "Leaderboard page from an empty results directory"),
    ],
)
def test_the_steps_of_the_workflows_run_as_they_are(workflow, name, tmp_path):
    # On a checkout whose ledger branch does not exist yet; runner, git and python as there.
    shutil.copytree(ROOT / "leaderboard", tmp_path / "leaderboard")
    (tmp_path / "docs").mkdir()
    done = subprocess.run(
        ["bash", "-e", "-c", step(workflow, name)],
        cwd=tmp_path,
        env={
            "PATH": os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]]),
            "RUNNER_TEMP": str(tmp_path / "temp"),
            "LB_SUITE": SUITE,
            "GITHUB_REPOSITORY": REPOSITORY,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    out = tmp_path / "docs" / "leaderboard"
    assert sorted(path.name for path in out.iterdir()) == sorted(FILES)
    assert "No results yet." in (out / "index.md").read_text(encoding="utf-8")
    assert json.loads((out / "leaderboard.json").read_bytes())["ledger_commit"] is None


# --- the site --------------------------------------------------------------------------------

SITE_MODULES = ("mkdocs", "material", "mkdocstrings")


@pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in SITE_MODULES),
    reason="the documentation tools are not installed (extra docs)",
)
def test_the_site_builds_in_strict_mode_and_the_rendered_page_is_harmless(ledger, tmp_path):
    add_hostile(ledger)
    ledger.add("entry", *[{"severity": cells(flat(0.4), part=part)} for part in ("hidden", "open")])
    built = ledger.build()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    ignore = shutil.ignore_patterns("__pycache__", "*.gz", "*.npz")
    shutil.copytree(ROOT / "docs", scratch / "docs", ignore=ignore)
    shutil.copytree(ROOT / "insbench", scratch / "insbench", ignore=ignore)
    shutil.copy(ROOT / "mkdocs.yml", scratch)
    for name, content in built.files.items():
        (scratch / "docs" / "leaderboard" / name).write_bytes(content)
    done = subprocess.run(
        [sys.executable, "-m", "mkdocs", "build", "--strict", "--site-dir", str(tmp_path / "site")],
        cwd=scratch,
        env=dict(os.environ, NO_MKDOCS_2_WARNING="1"),
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    place = tmp_path / "site" / "leaderboard"
    for name in ("leaderboard.csv", "leaderboard.json"):
        assert (place / name).read_bytes() == built.files[name]

    article = rendered_article(place / "index.html")
    tables = article.all("table")
    assert len(tables) == 3 * (1 + len(LABELS))
    lists = [part for part in article.children if isinstance(part, Element)]
    lists = [part for part in lists if part.tag == "ol" or part.text.startswith("\n<img")]
    for block in [*tables, *lists]:
        assert_harmless(block)
    assert not {"script", "img", "iframe", "style", "form", "object"} & {
        element.tag for element in article.walk()
    }
    for element in article.walk():
        assert not any(name.startswith("on") for name in element.attrs)
    rows = built.json["rows"]
    for table in (tables[0], tables[1 + len(LABELS)], tables[2 * (1 + len(LABELS))]):
        assert_texts_shown(table, rows)
        assert len(table.all("tr")) == 1 + len(rows)
    # What the browser shows is what the Markdown file says, table by table.
    assert [records(table) for table in tables] == [records(t) for t in built.tree.all("table")]
    headings = [element.attrs["id"] for tag in ("h1", "h2", "h3") for element in article.all(tag)]
    assert headings == [
        "leaderboard",
        "frequency",
        "severity",
        "pure-premium",
        "reading-the-tables",
        "notes",
        "withdrawn",
        "build",
    ]

    # The search index feeds the only script that reads page text: no entry is in it.
    index = json.loads((tmp_path / "site" / "search" / "search_index.json").read_bytes())
    texts = [d["text"] for d in index["docs"] if d["location"].startswith("leaderboard/#")]
    assert any("Score 1 is the oracle" in text for text in texts)
    for text in texts:
        assert "alert" not in text
        assert "Ridge GLM" not in text


def rendered_article(path: Path) -> Element:
    """Return the content of a rendered page, without the navigation of the theme."""
    text = path.read_text(encoding="utf-8")
    start = text.index("<article")
    end = text.index("</article>") + len("</article>")
    assert text.count("<article") == text.count("</article>") == 1
    (article,) = Tree(text[start:end]).root.all("article")
    return article
