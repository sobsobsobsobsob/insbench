r"""The leaderboard page of the documentation site (spec §14.9.9, §14.8.3; D-169, D-170).

``python -m leaderboard.build_site --results DIR --amendments DIR --rules DIR
--suite NAME --out DIR [--ledger-commit SHA]`` writes three files into
``--out`` (``docs/leaderboard`` on the runner, never committed):

* ``index.md``: one table per target, the views per cell, the reading rules,
  the notes, the withdrawn pull requests, the rules version, the build time
  and the ledger commit;
* ``leaderboard.json`` and ``leaderboard.csv``: the same rows for reuse.

`build` is a function of its arguments: the same files and the same
``built_at`` give the same bytes. The command takes the build time from
``SOURCE_DATE_EPOCH`` when it is set, else from the clock.

**Participant text is hostile.** Amendments are applied while the rows are
made, so nothing that was redacted or withdrawn reaches a renderer: of a
withdrawn entry only the number of the pull request, the date and the reason,
one of `leaderboard.ledger.WITHDRAWALS`, are left. Then

* `visible` spells out control, format, bidirectional and line-separator
  characters;
* `escape` writes every ASCII punctuation character but ``.``, ``,`` and ``-``
  as a character reference, so that neither the HTML nor a Markdown extension
  sees markup, a mention or a scheme. The tables are raw HTML blocks, Markdown
  is never made from such text, and it stands in ``<bdi>``, so that text
  written from right to left does not reorder its neighbours;
* a URL becomes a link only on a host of ``link_hosts``;
* the tables carry ``data-search-exclude``: the search of the site, its only
  script that reads page text, does not index them;
* `csv_text` applies the prefix rule against formulas;
* the JSON is ASCII without ``<``, ``>`` and ``&``: safe inside a script
  element.

Standard library only.
"""

import argparse
import csv
import html
import io
import math
import os
import re
import string
import sys
import unicodedata
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Final

from leaderboard.comments import agreements, record_url
from leaderboard.ledger import (
    TARGETS,
    Amendment,
    LedgerError,
    RulesFile,
    canonical_json,
    iter_results,
    read_amendments,
    read_rules,
    scoring_of,
    show,
    time_text,
    withdrawn_ids,
)

__all__ = [
    "FILES",
    "INVALID_URL",
    "REDACTED",
    "WITHDRAWN",
    "build",
    "csv_text",
    "escape",
    "main",
    "visible",
]

FILES: Final = ("index.md", "leaderboard.csv", "leaderboard.json")
"""The files that the command writes into ``--out``, and nothing else."""

REDACTED: Final = "[redacted]"
"""What stands for a field that an amendment hides."""

WITHDRAWN: Final = "[withdrawn]"
"""What stands for the id of a withdrawn entry in ``derived_from`` of another one."""

INVALID_URL: Final = "[not an https URL]"
"""What stands for a ``code_url`` or ``paper_url`` that breaks the pattern of spec §14.7.2."""

_PRACTICE: Final = ("suite-practice", "suite-tiny")
_TITLES: Final = {
    "frequency": "Frequency",
    "severity": "Severity",
    "pure_premium": "Pure premium",
}
_EMPTY: Final = "&ndash;"
_SUMMARY: Final = ("sort_key", "open", "open_minus_hidden", "open_minus_hidden_se")
_COLUMNS: Final = (
    "rank",
    "submission_id",
    "revision",
    "reference",
    "method",
    "authors",
    "team",
    "description",
    "code_url",
    "paper_url",
    "track",
    "derived",
    "derived_from",
    "similar",
    "derived_auto",
    "n_files",
    "pull_request",
    "login",
    "scored_submissions",
    "scored_at",
    "suite",
    "rules",
    "insbench",
    "numpy",
    "notes",
)

_URL: Final = re.compile(r"https://([A-Za-z0-9.-]+)(?::[0-9]{1,5})?(?:/[^\s\"'<>]*)?")
_REPOSITORY: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9._-]+")
_COMMIT: Final = re.compile(r"[0-9a-f]{40}")
_FORMULA: Final = re.compile(r"(^|;)(?=[\s\"]*[=+\-@\uff1d\uff0b\uff0d\uff20])")
_REFERENCES: Final = {
    ord(char): f"&#{ord(char)};" if html.escape(char) == char else html.escape(char)
    for char in string.punctuation
    if char not in ".,-"
}

Row = dict[str, Any]
"""One row of the site: what ``leaderboard.json`` holds for an entry."""

SortKey = tuple[int, Fraction]
"""Number of cells entered, then their exact mean when all are entered (else 0)."""


# --- text ------------------------------------------------------------------------------


def visible(text: str) -> str:
    r"""Return a text with every character that hides or reorders text spelled out.

    Control, format (bidirectional controls included), surrogate, private-use
    and unassigned characters, and the separators U+2028 and U+2029, become
    their Python escape. As in rule E206 (spec §14.7.2), U+200C and U+200D stay
    between two letters, where some scripts need them.

    Parameters
    ----------
    text : str
        Any text.

    Returns
    -------
    str
        One line of text.

    Examples
    --------
    >>> print(visible("abc\u202edef\n"))
    abc\u202edef\n
    """
    out = []
    for index, char in enumerate(text):
        category = unicodedata.category(char)
        hidden = category[0] == "C" or category in ("Zl", "Zp")
        if char in "\u200c\u200d" and 0 < index < len(text) - 1:
            around = text[index - 1], text[index + 1]
            hidden = any(unicodedata.category(other)[0] != "L" for other in around)
        out.append(ascii(char)[1:-1] if hidden else char)
    return "".join(out)


def escape(text: str) -> str:
    """Return a text for the content or a quoted attribute of an element of the page.

    `visible`, then ``html.escape(quote=True)``, and every other ASCII
    punctuation character but ``.``, ``,`` and ``-`` as a decimal reference. A
    browser shows the same text as with ``html.escape`` alone.

    Parameters
    ----------
    text : str
        Any text.

    Returns
    -------
    str
        Text without markup of HTML, Markdown, TeX or a template language.

    Examples
    --------
    >>> escape("<b> $x$ @bob")
    '&lt;b&gt; &#36;x&#36; &#64;bob'
    """
    return visible(text).translate(_REFERENCES)


def csv_text(text: str) -> str:
    """Return a text cell of the CSV file, which no spreadsheet reads as a formula.

    A cell that begins with ``=``, ``+``, ``-`` or ``@`` gets the prefix ``'``
    (spec §14.9.9). The rule also holds after white space and quotation marks,
    for the full-width forms of the four, and after ``;``, which separates
    cells in the locales with a decimal comma: there a quotation mark of the
    text ends an empty quoted part, and the formula would begin the cell.

    Parameters
    ----------
    text : str
        Any text.

    Returns
    -------
    str
        The text through `visible`, with the prefixes.

    Examples
    --------
    >>> csv_text("=1+1"), csv_text("GLM; =1+1"), csv_text("Ridge-GLM")
    ("'=1+1", "GLM;' =1+1", 'Ridge-GLM')
    """
    return _FORMULA.sub(r"\1'", visible(text))


def _fixed(value: float, decimals: int) -> str:
    """Print a published number with at least `decimals` decimals, never rounding it."""
    whole, _, fraction = format(Decimal(repr(value)), "f").partition(".")
    return f"{whole}.{fraction.rstrip('0').ljust(decimals, '0')}"


# --- numbers ---------------------------------------------------------------------------


def _mean(values: Sequence[Fraction]) -> Fraction | None:
    return sum(values, Fraction()) / len(values) if values else None


def _exact(cell: Mapping[str, Any]) -> Fraction:
    """Return the published mean of a cell as the decimal number that was published."""
    return Fraction(repr(cell["mean"]))


def _rounded(value: Fraction | None, decimals: int) -> float | None:
    return None if value is None else float(round(value, decimals))


def _key_decimals(rules: str) -> int:
    """Return the decimals of a sort key: one more than those of a hidden cell.

    So two sort keys that differ never look equal, as the mean of up to ten cells changes by
    at least a tenth of the last decimal of a cell.
    """
    return scoring_of(rules).hidden_decimals + 1


def _summary(
    scores: Mapping[str, Any], target: str, n_cells: int, key_decimals: int
) -> dict[str, float | None]:
    """Return the sort key and the open columns of one target (spec §14.8.3)."""
    hidden, opened = scores["hidden"].get(target, {}), scores["open"].get(target, {})
    pairs = [(opened[label], hidden[label]) for label in hidden if label in opened]
    cells = [cell for pair in pairs for cell in pair]
    error = None
    if pairs and all(cell["n_worlds"] > 1 for cell in cells):
        variance = math.fsum(cell["sd"] ** 2 / cell["n_worlds"] for cell in cells)
        error = round(math.sqrt(variance) / len(pairs), 2)
    means = [_exact(cell) for cell in hidden.values()]
    return {
        "sort_key": _rounded(_mean(means), key_decimals) if len(means) == n_cells else None,
        "open": _rounded(_mean([_exact(cell) for cell in opened.values()]), 2),
        "open_minus_hidden": _rounded(_mean([_exact(a) - _exact(b) for a, b in pairs]), 2),
        "open_minus_hidden_se": error,
    }


# --- order -----------------------------------------------------------------------------


def _target_key(target: str, n_cells: int) -> Callable[[Row], SortKey]:
    """Return the key of a target table: complete rows by their mean, then by cells entered."""

    def key(row: Row) -> SortKey:
        cells = row["scores"]["hidden"].get(target, {})
        mean = _mean([_exact(cell) for cell in cells.values()])
        return len(cells), mean if mean is not None and len(cells) == n_cells else Fraction()

    return key


def _cell_key(target: str, label: str) -> Callable[[Row], SortKey]:
    """Return the key of a view per cell: rows with the cell by its mean, then the others."""

    def key(row: Row) -> SortKey:
        cell = row["scores"]["hidden"].get(target, {}).get(label)
        return (0, Fraction()) if cell is None else (1, _exact(cell))

    return key


def _ordered(rows: Iterable[Row], key: Callable[[Row], SortKey]) -> list[Row]:
    """Sort by `key`, descending; among equal keys the row that was scored earlier is first."""
    groups: dict[SortKey, list[Row]] = {}
    for row in sorted(rows, key=lambda row: (row["scored_at"], row["submission_id"])):
        groups.setdefault(key(row), []).append(row)
    return [row for value in sorted(groups, reverse=True) for row in _after(groups[value])]


def _similar(row: Row) -> list[str]:
    return [item["submission_id"] for item in row["derived_auto"]]


def _after(rows: Sequence[Row]) -> list[Row]:
    """Move each row behind the rows that its ``derived_auto`` names (spec §14.9.6)."""
    left, out = list(rows), []
    while left:
        ids = {row["submission_id"] for row in left}
        # Two rows that name each other keep their order.
        first = next((row for row in left if ids.isdisjoint(_similar(row))), left[0])
        left = [row for row in left if row is not first]
        out.append(first)
    return out


def _set_ranks(rows: Iterable[Row], n_cells: int) -> None:
    """Set the competition ranks: rows with all hidden frequency cells, without references."""
    key = _target_key("frequency", n_cells)
    ranked = [row for row in rows if not row["reference"] and key(row)[0] == n_cells]
    keys = [key(row) for row in ranked]
    for row, own in zip(ranked, keys, strict=True):
        row["rank"] = 1 + sum(other > own for other in keys)


# --- rows ------------------------------------------------------------------------------


def _url(url: str | None) -> str | None:
    """Return a URL as the site shows it: only https URLs of the pattern of spec §14.7.2."""
    if url is None:
        return None
    return url if _URL.fullmatch(url) and visible(url) == url else INVALID_URL


def _row(record: Mapping[str, Any], n_cells: int, n_scored: int, withdrawn: Collection[str]) -> Row:
    """Return the row of a result record, before its amendments, without `withdrawn` ids."""
    submission, scorer = record["submission"], record["scorer"]
    declared = submission["declarations"]["derived_from"]
    named = [WITHDRAWN if name in withdrawn else name for name in declared]
    similar = [item for item in record["derived_auto"] if item["submission_id"] not in withdrawn]
    n_files, team = record["source"]["n_files"], submission["team"]
    decimals = _key_decimals(scorer["rules"])
    return {
        "submission_id": submission["submission_id"],
        "revision": record["revision"],
        "reference": record["kind"] == "reference",
        "rank": None,
        "method": visible(submission["method"]),
        "authors": [visible(author) for author in submission["authors"]],
        "team": None if team is None else visible(team),
        "description": visible(submission["description"]),
        "code_url": _url(submission["code_url"]),
        "paper_url": _url(submission["paper_url"]),
        "track": submission["track"],
        "declarations": {**submission["declarations"], "derived_from": named},
        "derived": bool(named),
        "similar": bool(similar),
        "derived_auto": similar,
        "n_files": n_files,
        "scores": record["scores"],
        "summary": {
            target: _summary(record["scores"], target, n_cells, decimals) for target in TARGETS
        },
        "pull_request": record["source"]["pull_request"],
        "login": visible(record["submitter"]["login"]),
        "scored_submissions": n_scored,
        "scored_at": scorer["scored_at"],
        "suite": record["suite"],
        "rules": scorer["rules"],
        "insbench": scorer["insbench"],
        "numpy": scorer["numpy"],
        "notes": [_note(f"{'; '.join(agreements(similar, n_files))}.")] if similar else [],
    }


def _note(text: str, amendment: Amendment | None = None) -> dict[str, str | None]:
    return {
        "text": visible(text),
        "date": None if amendment is None else amendment.date.isoformat(),
        "issue": None if amendment is None else amendment.issue,
    }


def _amend(row: Row, amendment: Amendment) -> None:
    """Apply an amendment other than ``withdraw`` (spec §14.9.5)."""
    if amendment.action == "annotate":
        row["notes"].append(_note(amendment.note, amendment))
    elif amendment.action == "retrack":
        text = f"Track changed from {row['track']} to {amendment.track}: {amendment.note}"
        row["notes"].append(_note(text, amendment))
        row["track"] = amendment.track
    elif amendment.action == "redact":
        for field in amendment.fields:
            row[field] = [REDACTED] if field == "authors" else REDACTED


def _revisions(records: Sequence[Mapping[str, Any]]) -> str:
    """Return the note of an entry that was scored again (spec §14.8.6)."""
    scorers = [record["scorer"] for record in records]
    parts = [
        f"revision {revision} under rules {scorer['rules']} on {scorer['scored_at'][:10]}"
        for revision, scorer in enumerate(scorers, start=1)
    ]
    return f"Scored again; the table shows revision {len(records)}. Scored: {', '.join(parts)}."


def _read_rows(
    results: Path, amendments: Path, suite: str, labels: Collection[str], *, no_ledger: bool
) -> tuple[list[Row], list[tuple[int, Amendment]]]:
    """Return the rows of the tables, and the withdrawals with their pull requests.

    `no_ledger` says that the caller has no ledger at all. With an empty
    directory of results (job docs of ``ci.yml``, which has the amendments of
    ``main`` beside it) the amendments are then checked for their form only.
    """
    records: dict[str, list[dict[str, Any]]] = {}
    for result in iter_results(results, suite):
        for part in result.record["scores"].values():
            for cells in part.values():
                if not cells.keys() <= set(labels):
                    raise LedgerError(f"{result.stem}: a cell is not in the rules file")
        try:
            scoring_of(result.record["scorer"]["rules"])
        except LedgerError as error:
            raise LedgerError(f"{result.stem}: {error}") from None
        # The sketches are most of a record; the site does not use them.
        slim = {key: value for key, value in result.record.items() if key != "sketch"}
        records.setdefault(result.submission_id, []).append(slim)
    if no_ledger and not records and results.is_dir():
        read_amendments(amendments, suite, {file.stem[9:] for file in amendments.iterdir()})
        return [], []
    scored = Counter(
        entry[0]["submitter"]["id"] for entry in records.values() if entry[0]["kind"] != "reference"
    )
    amended = read_amendments(amendments, suite, records.keys())
    withdrawn = withdrawn_ids(amended)
    rows = {}
    for submission_id, entry in records.items():
        row = _row(entry[-1], len(labels), scored[entry[-1]["submitter"]["id"]], withdrawn)
        if len(entry) > 1:
            row["notes"].append(_note(_revisions(entry)))
        rows[submission_id] = row
    removed = []
    for amendment in amended:
        if amendment.action == "withdraw":
            removed.append((rows[amendment.submission_id]["pull_request"], amendment))
        else:
            _amend(rows[amendment.submission_id], amendment)
    removed.sort(key=lambda item: (item[1].date, item[0]))
    listed = [row for submission_id, row in rows.items() if submission_id not in withdrawn]
    _set_ranks(listed, len(labels))
    return _ordered(listed, _target_key("frequency", len(labels))), removed


# --- the data files --------------------------------------------------------------------


def _json(document: Mapping[str, Any]) -> bytes:
    """Return canonical JSON that can also stand inside a script element."""
    data = canonical_json(document)
    for char in b"<>&":  # they occur only inside strings
        data = data.replace(bytes([char]), b"\\u%04x" % char)
    return data + b"\n"


def _csv_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return csv_text(value) if isinstance(value, str) else repr(value)


def _csv(rows: Iterable[Row], labels: Sequence[str]) -> bytes:
    """Return the rows as CSV: one line per entry, one column per number."""
    fields = [
        (part, name)
        for part in ("hidden", "open")
        for name in ("mean", "sd", "n_worlds", "n_floored")
    ]
    header = list(_COLUMNS)
    for target in TARGETS:
        header += [f"{target}.{name}" for name in _SUMMARY]
        header += [f"{target}.{label}.{part}_{name}" for label in labels for part, name in fields]
    stream = io.StringIO()
    writer = csv.writer(stream, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        flat = {
            **row,
            "authors": "; ".join(row["authors"]),
            "derived_from": " ".join(row["declarations"]["derived_from"]),
            "derived_auto": " ".join(
                f"{item['submission_id']}:{item['files']}" for item in row["derived_auto"]
            ),
            "notes": " | ".join(note["text"] for note in row["notes"]),
        }
        values = [flat[name] for name in _COLUMNS]
        for target in TARGETS:
            values += [row["summary"][target][name] for name in _SUMMARY]
            for label in labels:
                for part, name in fields:
                    cell = row["scores"][part].get(target, {}).get(label)
                    values.append(None if cell is None else cell[name])
        writer.writerow([_csv_value(value) for value in values])
    return stream.getvalue().encode("utf-8")


# --- the page --------------------------------------------------------------------------


class _Page:
    """What the pieces of the page share: the rules, the repository and the notes."""

    def __init__(self, rules: RulesFile, repository: str | None) -> None:
        self.rules = rules
        self.repository = repository
        self.notes: list[tuple[str, dict[str, str | None]]] = []
        self.numbers: dict[str, list[int]] = {}

    def number_notes(self, rows: Iterable[Row]) -> None:
        """Give each note its number, in the order of `rows`."""
        for row in rows:
            for note in row["notes"]:
                self.notes.append((row["submission_id"], note))
                self.numbers.setdefault(row["submission_id"], []).append(len(self.notes))

    def link(self, url: str, content: str) -> str | None:
        """Return a link to a URL of a submission or an amendment, None if it gets none."""
        match = _URL.fullmatch(url)
        if match is None or match[1].lower() not in self.rules.link_hosts:
            return None
        return f'<a href="{escape(url)}" rel="nofollow noopener noreferrer">{content}</a>'

    def badge(self, name: str, url: str | None) -> str:
        """Return the badge ``code`` or ``paper``: a link, or the URL as text."""
        if url is None:
            return ""
        return f" {self.link(url, name) or f'{name}: {_text(url)}'}"

    def title(self, row: Row) -> str:
        """Return the method, linked to the pull request, and the submission id."""
        method, name = _text(row["method"]), f"<code>{row['submission_id']}</code>"
        if self.repository is not None:
            pull = f"https://github.com/{self.repository}/pull/{row['pull_request']}"
            result = record_url(
                self.repository, row["suite"], row["submission_id"], row["revision"]
            )
            method = f'<a href="{escape(pull)}">{method}</a>'
            name = f'<a href="{escape(result)}">{name}</a>'
        return f"{method} {name}"

    def entry(self, row: Row, *, full: bool) -> str:
        """Return the cell of an entry; `full` adds the authors and the links."""
        numbers = self.numbers.get(row["submission_id"], ())
        marks = "".join(f' <sup><a href="#note-{n}">[{n}]</a></sup>' for n in numbers)
        title = f"{self.title(row)}{' <small>ref</small>' if row['reference'] else ''}{marks}"
        if not full:
            return title
        authors = ", ".join(map(_text, row["authors"]))
        team = "" if row["team"] is None else f" ({_text(row['team'])})"
        links = self.badge("code", row["code_url"]) + self.badge("paper", row["paper_url"])
        return f"{title}<br>{authors}{team}{links}"

    def heading(self, label: str) -> str:
        """Return the header of a cell column with its mark (spec §14.3.6)."""
        mark = self.rules.family_informative[label]
        if mark is None:
            return f"{label}<br><small>mark&nbsp;pending</small>"
        return f"{label}<br><small>family-informative</small>" if mark else label

    def note(self, note: Mapping[str, str | None]) -> str:
        """Return the text of a note with its date and issue."""
        text, issue = _text(str(note["text"])), note["issue"]
        if issue is None:
            return text
        return f"{text} ({note['date']}, {self.link(issue, 'issue') or _text(issue)})"


def _text(text: str) -> str:
    """Return hostile text as an element of its own direction."""
    return f"<bdi>{escape(text)}</bdi>"


def _track(row: Row) -> str:
    """Return the track with the badges ``derived`` (declared) and ``similar`` (found)."""
    titles = {
        "derived": f"declared: {', '.join(row['declarations']['derived_from'])}",
        "similar": "; ".join(agreements(row["derived_auto"], row["n_files"])),
    }
    badges = [
        f' <small title="{escape(title)}">{name}</small>'
        for name, title in titles.items()
        if row[name]
    ]
    return "".join([str(row["track"]), *badges])


def _score(cell: Mapping[str, Any] | None, decimals: int) -> str:
    """Return ``mean ± sd`` and ``*k`` when k worlds were floored.

    `decimals` are those of the rules under which the row was scored.
    """
    if cell is None:
        return _EMPTY
    floored = f"&nbsp;*{cell['n_floored']}" if cell["n_floored"] else ""
    mean, spread = _fixed(cell["mean"], decimals), _fixed(cell["sd"], decimals)
    return f"{mean}&nbsp;&plusmn;&nbsp;{spread}{floored}"


def _gap(summary: Mapping[str, float | None]) -> str:
    gap, error = summary["open_minus_hidden"], summary["open_minus_hidden_se"]
    if gap is None:
        return _EMPTY
    text = f"{'+' if gap > 0 else ''}{_fixed(gap, 2)}"
    return text if error is None else f"{text}&nbsp;&plusmn;&nbsp;{_fixed(error, 2)}"


def _number(value: float | None, decimals: int) -> str:
    return _EMPTY if value is None else _fixed(value, decimals)


def _versions(row: Row) -> str:
    """Return what the entry was scored with, on two lines that do not wrap."""
    lines = (
        f"{row['suite']}, rules {row['rules']}",
        f"insbench {row['insbench']}, numpy {row['numpy']}",
    )
    return "<br>".join(line.replace(" ", "&nbsp;") for line in lines)


def _html_table(header: Iterable[str], lines: Iterable[Iterable[str]]) -> list[str]:
    """Return a table as lines of one raw HTML block; the cells are HTML already."""
    head = "".join(f'<th scope="col">{cell}</th>' for cell in header)
    body = ["<tr>" + "".join(f"<td>{cell}</td>" for cell in line) + "</tr>" for line in lines]
    start = '<table data-search-exclude="true">'
    return [start, f"<thead><tr>{head}</tr></thead>", "<tbody>", *body, "</tbody>", "</table>"]


def _target_table(page: _Page, rows: Sequence[Row], target: str) -> list[str]:
    """Return the table of one target (spec §14.9.9); only frequency shows ranks."""
    labels = list(page.rules.family_informative)
    ranked = target == "frequency"
    header = ["Rank"] if ranked else []
    header += ["Method, authors", "Declared track", *map(page.heading, labels), "Sort key"]
    header += ["Open", "Open &minus; hidden", "Submitted by", "Scored at", "Versions"]
    lines = []
    for row in _ordered(rows, _target_key(target, len(labels))):
        summary = row["summary"][target]
        cells = row["scores"]["hidden"].get(target, {})
        decimals = scoring_of(row["rules"]).hidden_decimals
        rank = "ref" if row["reference"] else row["rank"] or _EMPTY
        n_scored = "" if row["reference"] else f" ({row['scored_submissions']}&nbsp;scored)"
        line = [str(rank)] if ranked else []
        line += [page.entry(row, full=True), _track(row)]
        line += [_score(cells.get(label), decimals) for label in labels]
        line += [_number(summary["sort_key"], _key_decimals(row["rules"]))]
        line += [_number(summary["open"], 2), _gap(summary)]
        line += [f"{_text(row['login'])}{n_scored}", row["scored_at"][:10], _versions(row)]
        lines.append(line)
    return _html_table(header, lines)


def _cell_view(page: _Page, rows: Sequence[Row], target: str, label: str) -> list[str]:
    """Return the view of one cell: the rows by its hidden mean (spec §14.8.3)."""
    lines = []
    for row in _ordered(rows, _cell_key(target, label)):
        hidden, opened = (
            row["scores"][part].get(target, {}).get(label) for part in ("hidden", "open")
        )
        scoring = scoring_of(row["rules"])
        numbers = [
            _score(hidden, scoring.hidden_decimals),
            _score(opened, scoring.open_decimals),
        ]
        lines.append([page.entry(row, full=False), _track(row), *numbers])
    header = ["Method", "Declared track", f"Hidden {page.heading(label)}", "Open"]
    summary = f"<summary>{_TITLES[target]}, cell {label}</summary>"
    return ["<details>", summary, *_html_table(header, lines), "</details>", ""]


_READING: Final = """\
- Score 1 is the oracle, which knows the true values; Score 0 is the best constant prediction.
  Scores are not comparable across levels or targets, and there is no overall Score.
- A cell shows the mean of the Scores of its hidden worlds, ± their standard deviation. A world
  Score below 0 counts as 0 (the floor), and `*k` says that k worlds were floored. The floor
  raises the mean of a model whose world Scores lie near or below 0, mostly for severity and pure
  premium: Scores spread with standard deviation 0.05 around −0.02 give a mean of 0.0115.
- The standard deviation is a spread over worlds, not a standard error. The standard error of the
  mean is about sd/√n for n hidden worlds (12 per cell in `suite-2027.1`). All entries share the
  same worlds, so a difference between two entries is more precise than their spreads suggest.
- Hidden means are published to 0.01, and never per world. **Differences of 0.01 to 0.02 are not
  evidence**: twelve worlds leave differences of that size open, and many submissions can add as
  much ([Rules](rules.md)).
- The sort key is the mean of the hidden cell means of a row, not a Score. A row that lacks a
  cell has no sort key and no rank and follows the others. Equal sort keys share a rank.
- "Open" is the mean of the open cell means. "Open − hidden" is the mean difference over the cells
  entered in both parts, ± its standard error: a check of how well results on the open worlds
  carry over to the hidden ones.
- Rows marked "ref" are reference models of the maintainers. They are not ranked.
- The track is what the submitter declared; it is not verified. "derived" means that the submitter
  declared to have used predictions of other entries.
- "similar" states a finding, not where the predictions come from: files of the entry agree with
  those of an entry of another account that was scored before. Two files agree when at least 48 of
  64 fixed rows have the same prediction within 0.1%. The note of the row says how many files do.
  Files with one constant prediction are not compared, and an average of other entries is not found.
  So a row without "similar" shows nothing about where its predictions come from.
- `family-informative`: knowing the family of worlds that the generator draws from, without any
  data of the task, already predicts the worlds of this cell well."""  # noqa: RUF001

_PENDING: Final = """\
- `mark pending`: it is not decided yet whether the cell is `family-informative`. The leaderboard
  opens only after the marks are set."""

_NO_RESULTS: Final = """\
No results yet.

[How to submit](submit.md) describes the format, [Rules](rules.md) the scoring and the quotas."""

_PRACTICE_NOTE: Final = """\
**This is a practice suite.** Its key is public, so anyone can compute its true values. The table
tests the submission process, and its ranks mean nothing."""


def _index(
    rows: Sequence[Row],
    withdrawn: Sequence[tuple[int, Amendment]],
    page: _Page,
    built_at: str,
    ledger_commit: str | None,
) -> str:
    """Return ``index.md``."""
    rules = page.rules
    out = ["# Leaderboard", ""]
    if not rows and not withdrawn:
        out += [_NO_RESULTS, ""]
        if rules.suite in _PRACTICE:
            out += [_PRACTICE_NOTE, ""]
    else:
        page.number_notes(rows)
        out += [
            f"Suite `{rules.suite}`, one table per target. The columns are the hidden cells of the "
            "suite. [How to submit](submit.md), [Rules](rules.md). The same rows as data: "
            "[CSV](leaderboard.csv), [JSON](leaderboard.json).",
            "",
        ]
        if rules.suite in _PRACTICE:
            out += [_PRACTICE_NOTE, ""]
        for target in TARGETS:
            out += [f"## {_TITLES[target]}", ""]
            if not rows:
                out += ["No entry.", ""]
                continue
            out += [*_target_table(page, rows, target), ""]
            for label in rules.family_informative:
                out += _cell_view(page, rows, target, label)
        out += ["## Reading the tables", "", _READING]
        if None in rules.family_informative.values():
            out += [_PENDING]
        out += [""]
    if page.notes:
        out += ["## Notes", "", '<ol data-search-exclude="true">']
        for number, (submission_id, note) in enumerate(page.notes, start=1):
            text = f"<code>{submission_id}</code>: {page.note(note)}"
            out.append(f'<li id="note-{number}">{text}</li>')
        out += ["</ol>", ""]
    if withdrawn:
        out += ["## Withdrawn", "", '<ul data-search-exclude="true">']
        for number, amendment in withdrawn:
            pull = f"Pull request {number}"
            out.append(f"<li>{pull}, {amendment.date.isoformat()}: {escape(amendment.note)}</li>")
        out += ["</ul>", ""]
    commit = "none" if ledger_commit is None else f"`{ledger_commit}`"
    if ledger_commit is not None and page.repository is not None:
        commit = f"[{commit}](https://github.com/{page.repository}/commit/{ledger_commit})"
    out += [
        "## Build",
        "",
        f"Suite `{rules.suite}`, rules `{rules.rules}`, built {built_at}, ledger commit {commit}.",
        "",
    ]
    return "\n".join(out)


# --- the command -----------------------------------------------------------------------


def build(
    results: Path,
    amendments: Path,
    rules: Path,
    suite: str,
    *,
    built_at: datetime,
    ledger_commit: str | None = None,
    repository: str | None = None,
) -> dict[str, bytes]:
    """Return the content of the files of the site.

    Parameters
    ----------
    results : Path
        The result files of the suite (`leaderboard.ledger.results_directory`);
        a missing directory is an empty ledger.
    amendments : Path
        ``leaderboard/amendments`` of ``main``.
    rules : Path
        ``leaderboard/rules`` of ``main``.
    suite : str
        The suite.
    built_at : datetime
        The build time, aware.
    ledger_commit : str, optional
        The commit of the ledger that `results` belongs to.
    repository : str, optional
        ``owner/name`` on GitHub, for the links to pull requests, records and
        the ledger commit; without it these are not linked.

    Returns
    -------
    dict
        The name of each of `FILES` -> its bytes.

    Raises
    ------
    LedgerError
        If a rules, amendment or result file breaks its schema, an amendment
        names an unknown result, a result names an unknown rules version,
        `amendments` is not a directory, or `ledger_commit` or `repository` has
        another form. The text names the file. Only when `results` is an empty
        directory and `ledger_commit` is None may an amendment name an unknown
        result: there is no ledger to compare it with.
    """
    # Without this a mistyped path would bring back what was withdrawn or redacted.
    if not Path(amendments).is_dir():
        raise LedgerError(f"{show(str(amendments))}: the directory of the amendments is missing")
    if ledger_commit is not None and _COMMIT.fullmatch(ledger_commit) is None:
        raise LedgerError("the ledger commit must have 40 lower-case hexadecimal digits")
    if repository is not None and _REPOSITORY.fullmatch(repository) is None:
        raise LedgerError("the repository must have the form owner/name")
    file = read_rules(rules, suite)
    labels = list(file.family_informative)
    rows, withdrawn = _read_rows(
        Path(results), Path(amendments), suite, labels, no_ledger=ledger_commit is None
    )
    time = time_text(built_at)
    document = {
        "schema": 1,
        "suite": suite,
        "rules": file.rules,
        "built_at": time,
        "ledger_commit": ledger_commit,
        "rows": rows,
    }
    page = _index(rows, withdrawn, _Page(file, repository), time, ledger_commit)
    return dict(
        zip(FILES, (page.encode("utf-8"), _csv(rows, labels), _json(document)), strict=True)
    )


def _build_time() -> datetime:
    """Return ``SOURCE_DATE_EPOCH`` as a time, or the current time if it is not set."""
    epoch = os.environ.get("SOURCE_DATE_EPOCH", "")
    return datetime.fromtimestamp(int(epoch), UTC) if epoch else datetime.now(UTC)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command.

    Parameters
    ----------
    argv : sequence of str, optional
        The arguments; by default those of the process.

    Returns
    -------
    int
        0, or 2 when a file or an argument is refused; then nothing is
        written.
    """
    parser = argparse.ArgumentParser(
        prog="python -m leaderboard.build_site",
        description="Write the leaderboard page and its data files (spec section 14.9.9).",
        allow_abbrev=False,
    )
    parser.add_argument("--results", type=Path, required=True, metavar="DIR")
    parser.add_argument("--amendments", type=Path, required=True, metavar="DIR")
    parser.add_argument("--rules", type=Path, required=True, metavar="DIR")
    parser.add_argument("--suite", required=True, metavar="NAME")
    parser.add_argument("--out", type=Path, required=True, metavar="DIR")
    parser.add_argument(
        "--ledger-commit", default="", metavar="SHA", help="empty when there is no ledger yet"
    )
    parser.add_argument(
        "--repository",
        default=os.environ.get("GITHUB_REPOSITORY", ""),
        metavar="OWNER/NAME",
        help="for the links to GitHub (default: GITHUB_REPOSITORY)",
    )
    arguments = parser.parse_args(argv)
    try:
        files = build(
            arguments.results,
            arguments.amendments,
            arguments.rules,
            arguments.suite,
            built_at=_build_time(),
            ledger_commit=arguments.ledger_commit or None,
            repository=arguments.repository or None,
        )
    except LedgerError as error:
        print(f"build_site: {error}", file=sys.stderr)
        return 2
    arguments.out.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (arguments.out / name).write_bytes(content)
    return 0


if __name__ == "__main__":
    sys.exit(main())
