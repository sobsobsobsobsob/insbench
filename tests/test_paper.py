"""Checks of the draft preprint in ``docs/paper`` (D-180).

The checks read the Markdown and the BibTeX file as text and need no pandoc:

- every citation key of the paper resolves to an entry of ``references.bib``, every entry is
  cited, and every entry records the check of its source in the field ``verified``;
- every decimal number, percentage and "n of m" count of the prose sits in a span
  ``[text]{.measured src="..."}`` or ``[text]{.fixed src="..."}`` whose text appears verbatim in
  the cited section of ``docs/spec.md``, entry of ``docs/decisions.md`` or generated table of
  ``docs/paper/tables``;
- every pending table block names its producer, and a generated table, once it exists, is the
  block's content;
- ``docs/paper/make_tables.py`` reproduces the committed tables byte for byte, and the numbers of
  those tables occur in the documents that they name;
- the numbers of the abstract, of the two hand-written tables of the wider family and of the
  paragraphs that quote a generated table are those of the cells that the text names;
- the comparison on the page of the hidden results, from which a table of the paper is read,
  follows from the means and standard deviations of the two results pages, and the overview
  ``docs/results/index.md`` rounds them;
- every reference to a section of the paper is a link whose number is that of the section;
- no sentence of the must-not-claim list (``MUST_NOT_CLAIM``) occurs in any Markdown file of
  ``docs/paper``, and each pattern of the list is itself tested on a sentence it must catch and
  one it must let pass;
- the authors are the owner's placeholder and no e-mail address appears;
- the draft stays out of the documentation site and the source distribution.
"""

from __future__ import annotations

import math
import re
import runpy
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "docs" / "paper"
PAPER = PAPER_DIR / "paper.md"
README = PAPER_DIR / "README.md"
BIB = PAPER_DIR / "references.bib"
TABLES = PAPER_DIR / "tables"
MAKE_TABLES = PAPER_DIR / "make_tables.py"
RESULTS = ROOT / "docs" / "results" / "suite-2027.1-open.md"
HIDDEN_RESULTS = ROOT / "docs" / "results" / "suite-2027.1-hidden.md"
RESULTS_INDEX = ROOT / "docs" / "results" / "index.md"
SPEC = ROOT / "docs" / "spec.md"
DECISIONS = ROOT / "docs" / "decisions.md"
MKDOCS = ROOT / "mkdocs.yml"

if not PAPER_DIR.is_dir() and not (ROOT / ".git").exists():
    # The source distribution ships the tests but not the draft (check D5 of
    # tools/release_check.py); in a checkout of the repository a missing draft fails below.
    pytest.skip("docs/paper is not part of the source distribution", allow_module_level=True)

AUTHORS_PLACEHOLDER = "Authors: to be filled by the owner"

# Sections the draft must keep, in this order (level-1 headings of paper.md).
REQUIRED_SECTIONS = (
    "Introduction",
    "Related work",
    "The generator with known truth",
    "The oracle-relative Score and class ceilings",
    "Levels 0-4 and their pre-registered criteria",
    "Measuring family risk and trying a wider family",
    "The suite with hidden worlds",
    "The leaderboard and its rules",
    "Results",
    "Discussion",
    "Reproducibility and versioning",
    "Limitations",
    "Availability",
    "References",
)

# Packages that may produce a table of the paper (spec §14, notation: package names).
KNOWN_PRODUCERS = frozenset({"BASE", "CLOSE", "LB", "REL", "PAPER"})
# The tables of the paper with the package whose numbers they hold: the open baseline results
# (BASE, D-182, D-234), family risk after its confirmation run (CLOSE, D-228, D-234), the hidden
# cells of the reference rows as the leaderboard published them (LB, D-247) and the platforms of
# gate G2 (its runs exist, the table is not written, D-185).
# The wide family was not adopted (D-217): its numbers are quoted from spec §14.2 and §14.3.7.
REQUIRED_TABLES = {
    "base_open": "BASE",
    "family_risk": "CLOSE",
    "hidden": "LB",
    "levels": "PAPER",
    "acceptance": "PAPER",
    "reproducibility": "REL",
}
# The tables that docs/paper/make_tables.py writes; the others wait for a run of their producer.
SCRIPT_TABLES = frozenset({"levels", "acceptance", "base_open", "family_risk", "hidden"})

# --- BibTeX -------------------------------------------------------------------------------


@dataclass(frozen=True)
class BibEntry:
    kind: str
    key: str
    fields: dict[str, str]


_ENTRY_HEAD = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,")
_FIELD_HEAD = re.compile(r"(\w+)\s*=\s*")
_SEPARATORS = re.compile(r"[\s,]*")
_BARE_VALUE = re.compile(r"[\w.-]+")


def _braced(text: str, start: int) -> tuple[str, int]:
    """Return the content of the balanced braces opening at ``start`` and the next offset."""
    depth = 0
    for pos in range(start, len(text)):
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : pos], pos + 1
    raise ValueError(f"unbalanced braces from offset {start}")


def parse_bib(text: str) -> list[BibEntry]:
    """Parse the entries of a BibTeX file; a line starting with ``%`` is a comment."""
    entries: list[BibEntry] = []
    pos = 0
    while (at := text.find("@", pos)) >= 0:
        line_start = text.rfind("\n", 0, at) + 1
        if text[line_start:at].lstrip().startswith("%"):
            newline = text.find("\n", at)
            pos = newline if newline >= 0 else len(text)
            continue
        head = _ENTRY_HEAD.match(text, at)
        if head is None:
            raise ValueError(f"malformed entry at offset {at}")
        kind, key = head.group(1).lower(), head.group(2)
        pos = head.end()
        fields: dict[str, str] = {}
        while True:
            separators = _SEPARATORS.match(text, pos)
            assert separators is not None  # the pattern also matches the empty string
            pos = separators.end()
            if pos >= len(text):
                raise ValueError(f"entry {key} is not closed")
            if text[pos] == "}":
                pos += 1
                break
            field = _FIELD_HEAD.match(text, pos)
            if field is None:
                raise ValueError(f"malformed field in entry {key} at offset {pos}")
            name = field.group(1).lower()
            pos = field.end()
            if text[pos] == "{":
                value, pos = _braced(text, pos)
            elif text[pos] == '"':
                end = text.index('"', pos + 1)
                value, pos = text[pos + 1 : end], end + 1
            else:
                bare = _BARE_VALUE.match(text, pos)
                if bare is None:
                    raise ValueError(f"malformed value of {name} in entry {key}")
                value, pos = bare.group(0), bare.end()
            if name in fields:
                raise ValueError(f"field {name} twice in entry {key}")
            fields[name] = " ".join(value.split())
        entries.append(BibEntry(kind, key, fields))
    return entries


# --- Markdown helpers -----------------------------------------------------------------------

_FENCED = re.compile(r"^(```|~~~).*?^\1[^\n]*$", re.S | re.M)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_INLINE_CODE = re.compile(r"`[^`\n]*`")
_LINK_TARGET = re.compile(r"\]\([^)\s]*\)")
_CITATION_GROUP = re.compile(r"\[[^\[\]]*@[^\[\]]*\]")
# Pandoc citation keys: a letter, digit or _ first; internal punctuation allowed (pandoc manual).
_CITATION_KEY = re.compile(r"(?<![\w@.])-?@([A-Za-z0-9_](?:[\w]|[:.#$%&+?<>~/-](?=\w))*)")
_SPAN = re.compile(r'\[([^\[\]]+)\]\{\.(measured|fixed) src="([^"]+)"\}')
_SPAN_START = re.compile(r"\{\.(?:measured|fixed)\b")
_EMAIL = re.compile(r"[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")

# A number that reads as a result or a constant: a decimal (not a section number such as §14.2,
# not part of a version such as v0.4 or 1.0.0, not inside an identifier such as suite-2027.1;
# a sign before it, as in -0.02, does not hide it; a leading point, as in .05, counts), a number
# in scientific notation, a percentage, or a count "n of m". Integers alone are not checked.
_PERCENT_SIGN = r"\s?(?:%|percent\b|per cent\b)"
_NUMBER = re.compile(
    r"(?<![\w.§/\\])(?<![\w.]-)"
    r"(?:\d+\.\d+(?:[eE][-+\u2212]?\d+)?|\d+[eE][-+\u2212]?\d+|\.\d+)"
    rf"(?![\w.]*\d)(?!{_PERCENT_SIGN})"
)
_PERCENT = re.compile(rf"(?<![\w.])\d+(?:\.\d+)?{_PERCENT_SIGN}")
_N_OF_M = re.compile(r"\b\d+ of \d+\b")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _blank(match: re.Match[str]) -> str:
    """Replace a removed part by its line breaks, so that line numbers stay those of the file."""
    return "\n" * match.group(0).count("\n") or " "


def _without_code_and_comments(text: str) -> str:
    text = _FENCED.sub(_blank, text)
    text = _COMMENT.sub(_blank, text)
    return _INLINE_CODE.sub(_blank, text)


def _normalise(text: str) -> str:
    """Collapse white space and unify the minus sign, for verbatim comparison."""
    text = text.replace("\u2212", "-")
    return " ".join(text.split())


def _line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _front_matter(text: str) -> str:
    match = re.match(r"---\n(.*?)\n---\n", text, re.S)
    assert match is not None, "paper.md must start with a YAML metadata block"
    return match.group(1)


def _section(path: Path, number: str) -> str:
    """Return the text of section ``number`` of ``path`` up to the next heading of its level."""
    lines = _read(path).splitlines()
    heading = re.compile(rf"^(#{{2,6}})\s+{re.escape(number)}\.?\s")
    any_heading = re.compile(r"^(#{1,6})\s")
    in_fence = False
    start: int | None = None
    level = 0
    for index, line in enumerate(lines):
        if line.startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if start is None:
            match = heading.match(line)
            if match:
                start, level = index, len(match.group(1))
        else:
            other = any_heading.match(line)
            if other and len(other.group(1)) <= level:
                return "\n".join(lines[start:index])
    if start is None:
        raise KeyError(f"no section {number} in {path.name}")
    return "\n".join(lines[start:])


def _decision(entry: str) -> str:
    text = _read(DECISIONS)
    match = re.search(rf"^## {re.escape(entry)} \u00b7.*?(?=^## D-|\Z)", text, re.S | re.M)
    if match is None:
        raise KeyError(f"no decision {entry}")
    return match.group(0)


def _source_text(src: str) -> str:
    kind, _, ref = src.partition(":")
    if kind == "spec":
        return _section(SPEC, ref)
    if kind == "decisions":
        return _decision(ref)
    if kind == "table":
        table = TABLES / f"{ref}.md"
        if not table.is_file():
            raise KeyError(f"generated table {table.name} does not exist")
        return _read(table)
    raise KeyError(f"unknown source kind {kind!r} (spec:, decisions:, table:)")


def _contains_number_text(source: str, quoted: str) -> bool:
    pattern = rf"(?<![\w.]){re.escape(_normalise(quoted))}(?!\w|\.\d)"
    return re.search(pattern, _normalise(source)) is not None


class Span(NamedTuple):
    text: str
    kind: str
    src: str
    line: int


def _spans(text: str) -> list[Span]:
    prose = _without_code_and_comments(text)
    return [
        Span(m.group(1), m.group(2), m.group(3), _line_of(prose, m.start()))
        for m in _SPAN.finditer(prose)
    ]


class TableBlock(NamedTuple):
    name: str
    producer: str
    source: str
    body: str


_TABLE_START = re.compile(
    r"<!-- table: (?P<name>[a-z0-9_]+) \| producer: (?P<producer>[A-Z][A-Z-]*) "
    r"\| source: (?P<source>[^>]+?) -->"
)
_TABLE_END = re.compile(r"<!-- end table: (?P<name>[a-z0-9_]+) -->")
_TABLE_BLOCK = re.compile(
    r"<!-- table: (?P<name>[a-z0-9_]+) \|.*?<!-- end table: (?P=name) -->", re.S
)


def _without_generated_tables(text: str, generated: frozenset[str]) -> str:
    """Blank every table block whose generated file exists: its numbers are read from that file,
    which ``test_table_blocks_are_pending_or_generated`` compares with the block."""

    def blank(match: re.Match[str]) -> str:
        return _blank(match) if match.group("name") in generated else match.group(0)

    return _TABLE_BLOCK.sub(blank, text)


def _generated_tables() -> frozenset[str]:
    return frozenset(path.stem for path in TABLES.glob("*.md") if path.name != "README.md")


def _table_blocks(text: str) -> list[TableBlock]:
    starts = list(_TABLE_START.finditer(text))
    ends = list(_TABLE_END.finditer(text))
    assert len(starts) == len(ends), "every '<!-- table: ... -->' needs one '<!-- end table -->'"
    assert text.count("<!-- table:") == len(starts), "a table marker is malformed"
    blocks = []
    for start, end in zip(starts, ends, strict=True):
        assert start.group("name") == end.group("name"), f"table {start.group('name')} ends wrong"
        assert start.end() < end.start(), f"table {start.group('name')} ends before it starts"
        blocks.append(
            TableBlock(
                start.group("name"),
                start.group("producer"),
                start.group("source"),
                text[start.end() : end.start()].strip(),
            )
        )
    return blocks


# --- Must-not-claim list --------------------------------------------------------------------

_NEGATION = r"(?:not|no|never|nor|neither|cannot|without|none)"


def _gap(width: int) -> str:
    """Up to ``width`` characters inside one clause, without crossing a negation.

    A point between two digits (a version such as 1.0.0) does not end the clause.
    """
    return rf"(?:(?!\b{_NEGATION}\b)(?:[^.;:!?]|(?<=\d)\.(?=\d))){{0,{width}}}?"


_HIDDEN = r"hidden (?:cells?|tasks?|worlds?|half|part|means?|Scores?)"
# "in all 12 hidden worlds", "in 9 of the 12 hidden worlds", "in every hidden world"
_IN_HIDDEN_WORLDS = (
    r"in (?:every|each|all|most|many|several|some|one|two|three|four|five|six|seven|eight|nine|ten"
    r"|eleven|twelve|\d+)(?: of)?(?: the)?(?: (?:\d+|twelve))? hidden (?:worlds?|tasks?)"
)
_COMPARED = (
    r"(?:above|below|higher|lower|ahead|behind|better|worse|exceeds?|leads?|scores?|reaches)"
)
_OUTSIDER = (
    r"(?:participants?|entrants?|submitters?|teams?"
    r"|(?:outside|external|independent) (?:entr(?:y|ies)|models?|submissions?|persons?|users?))"
)
_SCORED = r"(?:scored|scores?|reached|reaches|achieved|achieves|averaged|obtained)"


@dataclass(frozen=True)
class Claim:
    """A statement the draft must not make, with a sentence it must catch and one it must pass."""

    name: str
    pattern: str
    reason: str
    catches: str
    passes: str


MUST_NOT_CLAIM: tuple[Claim, ...] = (
    Claim(  # in the place of "leaderboard-open", whose reason lapsed with the opening (D-247)
        "leaderboard-closed",
        rf"\bleaderboard\b{_gap(40)}\b(?:is|stays|remains) (?:still )?(?:switched off|off|closed)\b"
        rf"|\bleaderboard\b{_gap(40)}\b(?:is|has) not (?:yet )?(?:been )?"
        r"(?:open|opened|live|launched)\b"
        r"|\bleaderboard (?:will|is to) (?:open|be opened|go live)\b"
        r"|\b(?:before|until|when|once|after) (?:the|its|this|our) leaderboard "
        r"(?:opens|goes live)\b"
        r"|\buntil the owner (?:opens|switches)\b",
        "the leaderboard was opened after the reference rows had been scored (D-247)",
        "The leaderboard is switched off until the owner opens it.",
        "The leaderboard was opened after the reference rows had been scored.",
    ),
    Claim(
        "leaderboard-participants",
        rf"\b(?:participants?|teams?|entrants?|users?)\b{_gap(20)}\b(?:have|has) "
        r"(?:submitted|entered|taken part|joined|competed)\b"
        rf"|\b(?:has|have) (?:received|attracted|collected)\b{_gap(20)}"
        r"\b(?:submissions|entries|participants)\b"
        r"|\b(?:top|leading|best) (?:entry|team|participant) (?:is|was)\b"
        rf"|\bleaderboard\b{_gap(20)}\b(?:has|had|lists?|shows?) "
        r"(?:\d+|several|many|some|its first) (?:entries|submissions|participants|teams)\b",
        "nobody from outside has an entry: the only rows are the seven reference rows (D-247)",
        "Five teams have submitted predictions to the leaderboard.",
        "Submissions are pull requests that are never merged.",
    ),
    Claim(
        "released",
        r"\b(?:insbench|the package|the library|the suite|the benchmark|the preprint|this paper"
        r"|this draft|v1\.0|version 1\.0(?:\.0)?|suite-2027\.1|the hidden half|the release)\b"
        rf"{_gap(40)}\b(?:is|are|has been|have been|was|were) (?:now )?"
        r"(?:released|published|uploaded|tagged|public|publicly available"
        r"|available for download)\b"
        r"|\bwe (?:have )?(?:now )?(?:release[ds]?|publish(?:ed|es)?|upload(?:ed|s)?) "
        r"(?:insbench|the package|the library|the suite|the benchmark|the code|the data)\b",
        "the stage creates no release, tag, upload or anything public; publication is the owner's "
        "(spec §14.1, D-157)",
        "The suite has been released with its manifest.",
        "No release, no tag and no upload to a package index exists.",
    ),
    Claim(
        "pypi",
        r"\b(?:available|installable|installed|downloadable) (?:on|from|via|through) PyPI\b"
        r"|\bpip install insbench\b"
        r"|\b(?:is|are|was|were|has been|now) (?:on|in) PyPI\b"
        r"|(?<!not )(?<!never )\b(?:uploaded|published|released|pushed) (?:to|on) PyPI\b",
        "the package is not uploaded to PyPI; the upload is the owner's (runbook step 23)",
        "insbench is available on PyPI.",
        "No upload to a package index exists.",
    ),
    Claim(
        "hidden-unbreakable",
        r"\bunbreakable\b"
        r"|\b(?:provably|perfectly|fully|completely|absolutely) "
        r"(?:secure|safe|secret|hidden|protected)\b"
        r"|\b(?:cannot|can never|could never|will never) be "
        r"(?:broken|cracked|recovered|reverse[- ]engineered|reconstructed|inferred)\b"
        r"|\bimpossible to (?:recover|infer|reconstruct|reverse|break|crack)\b"
        r"|\b(?:guarantees?|ensures?) (?:the )?(?:secrecy|that no\b|no leak)",
        "the protection is a protocol with a stated threat model and residual channels, not a "
        "proof (spec §14.5.8, §14.8.7)",
        "The hidden worlds cannot be recovered by any participant.",
        "The protection of the truth is a protocol whose effect is estimated, not proven.",
    ),
    Claim(
        "family-fitting",
        r"\b(?:hidden (?:worlds?|seeds?|tasks?|cells?)|widening|the wide family|world_structure)\b"
        rf"{_gap(60)}\b(?:prevents?|eliminates?|removes?|closes?|stops?|rules? out)\b"
        rf"{_gap(40)}\b(?:fitting|tuning|overfitting|advantage|gap|family)\b",
        "hidden seeds hide a world, not the family; the wide family was not adopted, and with "
        "its constants R-FR1 and R-FR2 still failed at some levels (D-217, spec §14.3.7)",
        "Hidden worlds prevent fitting to the generator family.",
        "Hidden seeds hide a world, not the family, and the widening does not remove it.",
    ),
    Claim(
        "realistic",
        rf"\b(?:is|are|looks?|resembles?|seems?|appears?)\s+(?:(?!{_NEGATION}\b)\w+\s+){{0,2}}"
        r"realistic\b"
        r"|\brealistic (?:portfolios?|data|claims|insurance data|markets?|tariffs?)\b"
        r"|\bindistinguishable from real\b"
        r"|\bmatch(?:es|ing)? real(?:-world)? (?:portfolios?|data|markets?|claims)\b"
        r"|\bcalibrated to (?:a |the )?(?:real |actual )?(?:markets?|portfolios?|insurers?)\b"
        r"|\brepresentative of (?:real|actual)\b"
        r"|\bsuitable for (?:setting )?(?:real )?(?:tariffs|premiums|pricing)\b"
        r"|\b(?:mirrors?|reproduces?|replicates?) (?:the )?(?:real|actual)(?:-world)? "
        r"(?:portfolios?|data|markets?|claims)\b",
        "the generator is calibrated only to nine freMTPL2 aggregates; every other constant is "
        "frozen without a source (D-132, D-177)",
        "The generated portfolios are realistic.",
        "Nine aggregates of one public portfolio are the only targets taken from data.",
    ),
    Claim(
        "transfer-to-real",
        rf"\b(?:rankings?|results?|scores?|conclusions?)\b{_gap(60)}"
        r"\b(?:carr(?:y|ies) over|transfers?|generali[sz]es?|appl(?:y|ies)|extends?) to real\b",
        "a ranking on insbench is a ranking on its family (spec §14.8.8)",
        "A ranking on insbench carries over to real portfolios.",
        "A ranking on insbench is a ranking on this family, not on real portfolios.",
    ),
    Claim(
        "comparable",
        r"\b(?:is|are) (?:directly |fully )?comparable (?:across|between) "
        r"(?:levels|sample sizes|suites|targets)\b",
        "Scores depend on the level, the sample size and the target (spec §9, §14.8.3)",
        "Scores are comparable across levels.",
        "Scores are not comparable across levels, sample sizes, targets or suites.",
    ),
    Claim(
        "first-or-only",
        r"\b(?:the|a) first\b(?:\s+\w+){0,3}\s+(?:benchmark|generator|leaderboard)\b"
        r"|\bthe only\b(?:\s+\w+){0,3}\s+(?:benchmark|generator|leaderboard)\b"
        r"|\bfirst[- ]of[- ]its[- ]kind\b|\bunprecedented\b|\bnovel benchmark\b",
        "the search of prior art was not systematic: the wording is 'we are not aware of'",
        "insbench is the first pricing benchmark with hidden worlds.",
        "We are not aware of a pricing benchmark that combines these parts.",
    ),
    Claim(
        "unmeasured-results",
        r"\b(?:TabPFN|neural (?:networks?|nets?)|deep learning|transformers?|foundation models?"
        r"|LightGBM\w*|PoissonGLM\w*|PoissonGAM|GammaGLM|GLMM|gradient boosting"
        r"|boosted (?:trees?|models?)|the GLM|the GAM|the baselines?)\b"
        rf"{_gap(50)}\b(?:outperforms?|beats?|wins?|dominates?|is best|scores? best"
        r"|ranks? first)\b",
        "the open tasks give the Scores of fixed library settings on one family (D-182, D-234): "
        "the text gives the Scores and names no winner; no model outside the baselines was run",
        "LightGBM outperforms the GLM at level 2.",
        "The ranking among the baselines is a result, not a criterion.",
    ),
    Claim(
        "tuned-or-state-of-the-art",
        r"\bstate[- ]of[- ]the[- ]art\b"
        r"|\b(?:carefully |well[- ])?(?:tuned|optimi[sz]ed) baselines?\b"
        r"|\bbaselines? (?:are|were|have been) (?:carefully |extensively )?(?:tuned|optimi[sz]ed)\b"
        r"|\bstrongest baselines?\b",
        "the baselines use fixed library settings (spec §8.6)",
        "The baselines were carefully tuned.",
        "The baselines use fixed settings of the library; they are reference points.",
    ),
    Claim(
        "cross-platform",
        r"\b(?:identical|reproduced|reproducible|reproduces|match(?:es|ed)?|pass(?:es|ed)?"
        rf"|verified|green)\b{_gap(40)}\b(?:on|across) (?:all |every |each )?"
        r"(?:three |several |multiple )?(?:operating systems|platforms|systems)\b"
        r"|\bcross-platform (?:identical|reproducib\w*|verified)\b",
        "gate G2 has not run on runners (D-185)",
        "The golden snapshots pass on all three operating systems.",
        "The cross-platform gate has not run.",
    ),
    Claim(
        "actuaries",
        r"\b(?:reviewed|validated|checked|endorsed|approved|vetted) by (?:\w+ ){0,2}"
        r"actuar(?:y|ies)\b"
        r"|\bactuar(?:y|ies) (?:have |has )?(?:reviewed|validated|endorsed|approved|vetted)\b",
        "no review by practising actuaries took place (spec §14.12.8)",
        "The generator was reviewed by practising actuaries.",
        "No review of the generator by practising actuaries has taken place.",
    ),
    Claim(
        "sourced-constants",
        r"\b(?:all|every|each) (?:\w+ ){0,2}constants? (?:is|are|has|have)(?: been)? "
        r"(?:sourced|calibrated|estimated)\b"
        r"|\bfully calibrated\b|\bconstants (?:all )?have (?:a )?sources?\b",
        "74 rows of the calibration record are frozen without a source (spec §14.12.6)",
        "Every constant is calibrated.",
        "Most constants are design choices with the status frozen, no source.",
    ),
    Claim(
        "fremtpl2-licence",
        r"freMTPL2[^.]{0,80}\b(?:licen[cs]ed?|licen[cs]es|CC0|GPL|public domain)\b"
        r"|\b(?:licen[cs]ed?|licen[cs]es|CC0|GPL|public domain)\b[^.]{0,80}freMTPL2",
        "the sources of freMTPL2 state different licences; the text says only 'aggregates "
        "computed locally' (D-132)",
        "freMTPL2 is available under CC0.",
        "The only targets taken from data are nine aggregates of freMTPL2, computed locally.",
    ),
    Claim(
        "outside-participant",
        r"\b(?:an?|one|the) (?:outside|external|independent) (?:participant|person|user|team)\b"
        rf"{_gap(40)}\b(?:submitted|has submitted|entered|took part|has taken part)\b",
        "the acceptance clause X10 is pending (spec §14.14.3)",
        "An external participant submitted a result without help.",
        "The clause asks for an outside person who submits to the practice leaderboard.",
    ),
    Claim(
        "leaderboard-secure",
        r"\b(?:leaderboard|scorer|scoring|pipeline|protocol|suite"
        rf"|hidden (?:worlds?|seeds?|tasks?|truth|half))\b{_gap(30)}\b(?:is|are) "
        r"(?:\w+ )?(?:secure|tamper[- ]proof|leak[- ]proof|cheat[- ]proof|attack[- ]proof)\b",
        "the leaderboard is secure only within its stated threat model (spec §14.9.11)",
        "The scoring pipeline is fully secure.",
        "The protection is a protocol whose effect is estimated, not proven.",
    ),
    # The next two are in the place of "hidden-results": the reference rows have hidden results
    # since D-247, but only as cells, and nobody else has any.
    Claim(
        "hidden-per-world",
        rf"\b{_COMPARED}\b{_gap(60)}\b{_IN_HIDDEN_WORLDS}\b"
        rf"|\b{_IN_HIDDEN_WORLDS}\b{_gap(60)}\b{_COMPARED}\b"
        r"|\b(?:best|worst|smallest|largest|lowest|highest|median) (?:Score (?:of|in|on|over) )?"
        r"(?:(?:a|the|all|any|its|\d+|twelve) ){0,2}hidden (?:worlds?|tasks?)\b"
        rf"|\bL(?:[0-4]|4T)-H\d\d\b{_gap(60)}\b\d\.\d"
        r"|\bhidden (?:cell )?(?:mean|Score|value)s? (?:of |is |was )?\d\.\d{3,}",
        "a hidden cell is published as a mean, a standard deviation and a count of floored worlds, "
        "to two decimals and never per world (spec §14.8.2)",
        "The boosted model is above the additive ceiling in all 12 hidden worlds.",
        "The hidden mean is 0.78 over 12 worlds; the Scores of single hidden worlds are secret.",
    ),
    Claim(
        "hidden-outside-entries",
        rf"\b{_OUTSIDER}\b{_gap(40)}\b{_SCORED}\b{_gap(60)}\b{_HIDDEN}\b"
        rf"|\b{_HIDDEN}\b{_gap(60)}\b{_OUTSIDER}\b{_gap(40)}\b{_SCORED}\b",
        "the only results on hidden cells are those of the seven reference rows of the maintainers "
        "(D-247)",
        "On the hidden cells an outside entry reached a mean of 0.9.",
        "No entry of an outside participant is quoted; the hidden results are the reference rows.",
    ),
    Claim(
        "validated-on-real",
        r"\b(?:is|are|was|were|has been|have been)(?: (?!(?:not|never)\b)\w+)? "
        r"(?:validated|verified|confirmed|tested|checked) (?:on|against|with) "
        r"(?:an? |the |several |two |three )?(?:real|actual|public)(?:[- ]world)? "
        r"(?:portfolios?|data|datasets?|claims)\b",
        "no real portfolio was used for validation; nine aggregates of freMTPL2 set constants of "
        "the data defects (D-132, D-177)",
        "The generator was validated on a real portfolio.",
        "insbench has not been validated on a real portfolio.",
    ),
    Claim(
        "mark-separates-cells",
        r"\b(?:some|two|three|four|five)(?: of the (?:six )?)? ?cells "
        r"(?:are marked|(?:carry|have) the mark)\b"
        r"|\b(?:the )?(?:unmarked|other two) cells? (?:is|are|do|does)\b",
        "all six cells of suite-2027.1 carry the mark family-informative (D-234)",
        "Four cells carry the mark family-informative.",
        "All six cells carry the mark family-informative.",
    ),
    Claim(
        "no-go-without-cost",
        r"\b(?:little|nothing) (?:is|was|has been) lost\b"
        rf"|\b(?:the no-go|dropping|removing)\b{_gap(60)}\bcosts? (?:little|nothing)\b",
        "by FR2 the wide family was the better one at levels 2 to 4 (D-229 corrects D-217)",
        "Little is lost by dropping the wider family.",
        "Dropping the wider family gave up some protection against readers of the code.",
    ),
    Claim(
        "verdict-on-glms",
        r"(?<![\w-])(?:GLMs?|GAMs?|generali[sz]ed linear models?|additive models?)\b"
        rf"{_gap(40)}\b(?:fails?|breaks? down|(?:is|are) (?:unsuitable|useless|unable|inferior)"
        r"|cannot (?:handle|model|cope))\b",
        "the flat GLM and GAM fit one free coefficient per postcode by default (D-225): their low "
        "Scores at levels 3 and 4 are no verdict on the model classes",
        "GLMs fail at levels 3 and 4.",
        "The two low rows are the price of an unpenalised coefficient, not a verdict on GLMs.",
    ),
)


# Further sentences each pattern must catch (close variants of its example), and negated
# sentences it must let pass; the list is extended, never shortened.
MORE_CATCHES: dict[str, tuple[str, ...]] = {
    "leaderboard-closed": (
        "The leaderboard of suite-2027.1 is not open.",
        "The leaderboard has not opened.",
        "The leaderboard stays off.",
        "The leaderboard will open after the release.",
        "No hidden-cell result exists before the leaderboard opens.",
    ),
    "hidden-per-world": (
        "In every hidden world the GLM scores below the boosted model.",
        "The dictionary model is ahead in 9 of the 12 hidden worlds.",
        "The worst hidden world has a Score of 0.5.",
        "In L1-H03 the GLM has a Score of 0.55.",
        "The hidden mean is 0.7812.",
    ),
    "hidden-outside-entries": (
        "A participant scored 0.92 on the hidden tasks.",
        "Two teams achieved a higher mean on the hidden cells than the baselines.",
    ),
    "leaderboard-participants": ("The leaderboard has 12 entries.",),
    "released": ("insbench 1.0.0 was released in 2027.", "We release the suite under CC0."),
    "pypi": ("insbench is on PyPI.", "The package was uploaded to PyPI."),
    "hidden-unbreakable": ("The hidden seeds can never be recovered.",),
    "realistic": ("The generator mirrors real portfolios.", "It reproduces real claims."),
    "leaderboard-secure": ("Hidden worlds are secure.",),
    "validated-on-real": ("The levels were carefully tested against real data.",),
    "mark-separates-cells": ("Four of the six cells are marked.",),
    "no-go-without-cost": ("Dropping the wider family costs little.",),
    "verdict-on-glms": ("An additive model cannot handle postcodes.",),
}
MORE_PASSES: dict[str, tuple[str, ...]] = {
    "leaderboard-closed": (
        "The leaderboard of suite-2027.1 is open.",
        "The owner can switch the leaderboard off.",
    ),
    "hidden-per-world": (
        "The GLM scores lower on the hidden worlds than on the open ones.",
        "Nine of its hidden worlds were floored at zero.",
    ),
    "hidden-outside-entries": (
        "The reference entries were scored on the hidden tasks before the leaderboard was opened "
        "to participants.",
    ),
    "pypi": ("insbench is not on PyPI.", "The package was not uploaded to PyPI."),
    "realistic": ("Generative models that imitate a real portfolio pursue another aim.",),
    "validated-on-real": ("No real portfolio was used for validation.",),
}


def _claim_text(text: str) -> str:
    """The text as it reads: comments and emphasis markers removed, white space collapsed."""
    text = _COMMENT.sub(" ", text)
    text = text.replace("*", "")
    return " ".join(text.split())


def _markdown_files() -> list[Path]:
    return sorted(PAPER_DIR.rglob("*.md"))


# --- Tests: files and front matter ---------------------------------------------------------


def test_paper_files_exist() -> None:
    for path in (PAPER, README, BIB):
        assert path.is_file(), f"{path.relative_to(ROOT)} is missing"


def test_authors_are_the_owners_placeholder() -> None:
    front = _front_matter(_read(PAPER))
    authors = re.search(r"^author:\s*\n((?:\s+- .*\n?)+)", front, re.M)
    assert authors is not None, "the metadata block needs an author list"
    items = [line.strip()[2:].strip().strip('"') for line in authors.group(1).splitlines()]
    assert items == [AUTHORS_PLACEHOLDER]
    assert not re.search(r"^(?:affiliation|institute|email|orcid):", front, re.M | re.I)


def test_no_email_address_in_the_paper_directory() -> None:
    for path in sorted(PAPER_DIR.rglob("*")):
        if path.is_file():
            found = _EMAIL.findall(_read(path))
            assert not found, f"{path.relative_to(ROOT)} holds an e-mail address"


def test_draft_stays_out_of_the_site_and_the_sdist() -> None:
    # D-180: publication is the owner's, so neither the site nor the sdist carries the draft.
    config = tomllib.loads(_read(ROOT / "pyproject.toml"))
    sdist = config["tool"]["hatch"]["build"]["targets"]["sdist"]
    assert "docs/paper" in sdist.get("exclude", []), "pyproject: sdist must exclude docs/paper"
    block = re.search(r"^exclude_docs:\s*\|\s*\n((?:[ \t]+\S.*(?:\n|$))+)", _read(MKDOCS), re.M)
    assert block is not None, "mkdocs.yml needs an exclude_docs block"
    assert "paper/" in block.group(1).split(), "mkdocs.yml: exclude_docs must list paper/"


def test_readme_marks_the_draft_and_gives_the_build_command() -> None:
    text = _read(README)
    assert "not published" in text
    assert "pandoc paper.md --citeproc" in text


def test_required_sections_in_order() -> None:
    body = _FENCED.sub(" ", _read(PAPER))
    headings = [
        m.group(1).strip() for m in re.finditer(r"^# (.+?)(?:\s+\{[^}]*\})?\s*$", body, re.M)
    ]
    assert headings == list(REQUIRED_SECTIONS)


_HEADING = re.compile(r"^# (?P<title>.+?)\s+\{(?P<attributes>[^}]*)\}\s*$", re.M)
_SECTION_LINK = re.compile(r"\[Section (?P<number>\d+)\]\(#(?P<id>[a-z-]+)\)")


def test_section_references_point_to_their_sections() -> None:
    text = _without_code_and_comments(_read(PAPER))
    headings = [m.group("attributes") for m in _HEADING.finditer(text)]
    assert len(headings) == len(REQUIRED_SECTIONS), "every section needs an identifier {#...}"
    numbered = [attributes for attributes in headings if attributes != "-"]
    numbers = {attributes.lstrip("#"): n for n, attributes in enumerate(numbered, start=1)}
    links = list(_SECTION_LINK.finditer(text))
    assert links, "the paper has no reference to a section"
    for link in links:
        assert numbers.get(link.group("id")) == int(link.group("number")), link.group(0)
    assert not re.search(r"\bSections? \d", _SECTION_LINK.sub(" ", text)), "a bare section number"


# --- Tests: citations ----------------------------------------------------------------------


def _entries() -> list[BibEntry]:
    return parse_bib(_read(BIB))


def _cited_keys() -> set[str]:
    text = _without_code_and_comments(_read(PAPER))
    return set(_CITATION_KEY.findall(text))


def test_bib_parses_with_unique_keys() -> None:
    keys = [entry.key for entry in _entries()]
    assert keys, "references.bib has no entry"
    assert len(keys) == len(set(keys)), "a citation key occurs twice"
    for key in keys:
        assert re.fullmatch(r"[a-z][a-z0-9]*", key), f"key {key!r}: lower-case letters and digits"


def test_every_bib_entry_records_its_verification() -> None:
    for entry in _entries():
        verified = entry.fields.get("verified", "")
        match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2}): (.{20,})", verified)
        assert match, f"{entry.key}: needs verified = {{YYYY-MM-DD: what was checked}}"
        assert "note" not in entry.fields, f"{entry.key}: record the check in 'verified'"


def test_every_bib_entry_can_be_found() -> None:
    for entry in _entries():
        fields = entry.fields
        assert {"author", "title"} <= fields.keys(), f"{entry.key}: author and title"
        assert fields.keys() & {"doi", "url", "eprint"}, f"{entry.key}: doi, url or eprint"
        if "doi" in fields:
            assert re.fullmatch(r"10\.\d{4,9}/\S+", fields["doi"]), f"{entry.key}: doi format"
        if "eprint" in fields:
            assert fields.get("archiveprefix") == "arXiv", f"{entry.key}: archiveprefix"
            assert re.fullmatch(r"\d{4}\.\d{4,5}", fields["eprint"]), f"{entry.key}: arXiv id"
        if entry.kind in {"article", "inproceedings", "book", "techreport"}:
            assert re.fullmatch(r"\d{4}", fields.get("year", "")), f"{entry.key}: year"


def test_every_citation_resolves_and_every_entry_is_cited() -> None:
    cited = _cited_keys()
    keys = {entry.key for entry in _entries()}
    assert cited, "the paper cites nothing"
    assert not cited - keys, f"cited without a verified entry: {sorted(cited - keys)}"
    assert not keys - cited, f"entries never cited: {sorted(keys - cited)}"


def test_parse_bib_reads_nested_braces_and_comments() -> None:
    text = (
        "% a comment with @misc{not, an = {entry}}\n"
        "@article{abc2020x,\n  title = {A {Nested} Title},\n  year = 2020,\n"
        '  author = "Doe, Jane",\n}\n'
    )
    (entry,) = parse_bib(text)
    assert entry == BibEntry(
        "article", "abc2020x", {"title": "A {Nested} Title", "year": "2020", "author": "Doe, Jane"}
    )


# --- Tests: numbers ------------------------------------------------------------------------


def test_spans_are_well_formed() -> None:
    prose = _without_code_and_comments(_read(PAPER))
    assert len(_SPAN_START.findall(prose)) == len(_SPAN.findall(prose)), (
        'a span must read [text]{.measured src="kind:ref"} or [text]{.fixed src="kind:ref"}'
    )


@pytest.mark.parametrize("span", _spans(_read(PAPER)), ids=lambda s: f"line{s.line}:{s.text}")
def test_span_text_appears_in_its_source(span: Span) -> None:
    source = _source_text(span.src)
    assert _contains_number_text(source, span.text), (
        f"line {span.line}: {span.text!r} is not in {span.src}"
    )


def test_every_number_of_the_prose_has_a_source() -> None:
    text = _without_generated_tables(_read(PAPER), _generated_tables())
    prose = _without_code_and_comments(text)
    prose = _LINK_TARGET.sub("]", prose)
    prose = _CITATION_GROUP.sub(_blank, prose)
    prose = _SPAN.sub(_blank, prose)
    problems = [
        f"line {_line_of(prose, m.start())}: {m.group(0)!r}"
        for regex in (_NUMBER, _PERCENT, _N_OF_M)
        for m in regex.finditer(prose)
    ]
    assert not problems, "numbers without a source span: " + "; ".join(problems)


def test_number_patterns() -> None:
    def numbers(text: str) -> list[str]:
        return [m.group(0) for r in (_NUMBER, _PERCENT, _N_OF_M) for m in r.finditer(text)]

    assert numbers("p = 0.331 and 1.06e-4, 6.5 %, in 20 of 20 worlds") == [
        "0.331",
        "1.06e-4",
        "6.5 %",
        "20 of 20",
    ]
    assert numbers("§14.2, v0.4, numpy 2.5.3, D-179, 1.0.0rc1, levels 0-4, 200 000") == []
    assert numbers("FR2 above -0.02, p=.05, 7 percent, 0.01-0.02") == [
        "0.02",
        ".05",
        "0.01",
        "7 percent",
    ]
    assert numbers("suite-2027.1, §14.3.4, D-1.5") == []
    assert _contains_number_text("p = 0.331 (W = 42.29)", "0.331")
    assert not _contains_number_text("p = 0.3312", "0.331")
    assert _contains_number_text("FR2 \u2264 \u22120.02", "-0.02")


# --- Tests: generated tables ---------------------------------------------------------------


def test_table_blocks_name_their_producer() -> None:
    blocks = _table_blocks(_read(PAPER))
    names = [block.name for block in blocks]
    assert len(names) == len(set(names)), "a table name occurs twice"
    producers = {block.name: block.producer for block in blocks}
    for name, producer in REQUIRED_TABLES.items():
        assert producers.get(name) == producer, f"table {name} from {producer} is required"
    for block in blocks:
        assert block.producer in KNOWN_PRODUCERS, f"table {block.name}: unknown producer"


def test_generated_table_blocks_are_left_out_of_the_number_check() -> None:
    text = (
        "Before.\n<!-- table: base_open | producer: BASE | source: x -->\n| 0.9 |\n"
        "<!-- end table: base_open -->\n<!-- table: hidden | producer: LB | source: y -->\n"
        "Pending: 0.5, generated by package LB.\n<!-- end table: hidden -->\nAfter.\n"
    )
    left = _without_generated_tables(text, frozenset({"base_open"}))
    assert "0.9" not in left
    assert "Pending: 0.5" in left
    assert left.count("\n") == text.count("\n")


def test_table_blocks_are_pending_or_generated() -> None:
    for block in _table_blocks(_read(PAPER)):
        generated = TABLES / f"{block.name}.md"
        if generated.is_file():
            assert block.body == _read(generated).strip(), (
                f"table {block.name}: the block must be the content of {generated.name}"
            )
        else:
            assert block.body.startswith("Pending:"), f"table {block.name}: pending text"
            assert block.producer in block.body, f"table {block.name}: name the producer"


def test_make_tables_reproduces_the_committed_tables(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # run_path leaves no byte code beside the script; --out leaves paper.md alone.
    paper = PAPER.read_bytes()
    main = runpy.run_path(str(MAKE_TABLES))["main"]
    assert main(["--out", str(tmp_path)]) == 0
    capsys.readouterr()
    assert {path.stem for path in tmp_path.iterdir()} == SCRIPT_TABLES
    for path in sorted(tmp_path.iterdir()):
        committed = TABLES / path.name
        assert committed.is_file(), f"run {MAKE_TABLES.relative_to(ROOT)}: {path.name} is missing"
        assert path.read_bytes() == committed.read_bytes(), (
            f"{path.name} is out of date: run python {MAKE_TABLES.relative_to(ROOT)}"
        )
    assert PAPER.read_bytes() == paper


def test_only_the_tables_without_a_run_are_pending() -> None:
    pending = {
        block.name for block in _table_blocks(_read(PAPER)) if block.body.startswith("Pending:")
    }
    assert pending == set(REQUIRED_TABLES) - _generated_tables()
    assert _generated_tables() >= SCRIPT_TABLES


def _numbers_missing(text: str, source: str) -> list[str]:
    """The decimals, percentages and counts of ``text`` that ``source`` does not hold."""
    found = [m.group(0) for r in (_NUMBER, _PERCENT, _N_OF_M) for m in r.finditer(text)]
    return [number for number in found if not _contains_number_text(source, number)]


def test_acceptance_table_quotes_its_sources() -> None:
    # Independent of the check in the script: every row against the sections that it names.
    lines = [line for line in _read(TABLES / "acceptance.md").splitlines() if line[:3] == "| v"]
    assert len(lines) > 15
    for line in lines:
        *cells, sources = (cell.strip() for cell in line.strip("|").split("|"))
        refs = [
            f"spec:{ref[1:]}" if ref.startswith("§") else f"decisions:{ref}"
            for ref in sources.split(", ")
        ]
        source = " ".join(_source_text(ref) for ref in refs)
        row = " ; ".join(cells[1:])
        assert not _numbers_missing(row, source), f"not in {sources}: {row}"
    assert sum("**fails**" in line for line in lines) == 1, "the failure of v0.2 stays on record"


def test_result_tables_quote_their_sources() -> None:
    counts = "is above the additive ceiling in this many open worlds"
    kept = [line for line in _read(TABLES / "base_open.md").splitlines() if counts not in line]
    assert not _numbers_missing("\n".join(kept), _read(RESULTS))
    counts = "differences are larger than two standard errors"
    kept = [line for line in _read(TABLES / "hidden.md").splitlines() if counts not in line]
    assert not _numbers_missing("\n".join(kept), _read(HIDDEN_RESULTS))
    risk = _read(TABLES / "family_risk.md")
    source = " ".join(map(_source_text, ("spec:14.3.4", "spec:14.3.7", "decisions:D-228")))
    assert not _numbers_missing(risk, source)


def test_worlds_above_the_additive_ceiling_are_counted_from_the_results() -> None:
    # The one derived line of base_open.md, counted here from the per-world tables again.
    section = _read(RESULTS).split("### Every world, frequency")[1].split("\n## ")[0]
    cells: list[str] = []
    for table in re.findall(r"(?:^\|.*\n)+", section, re.M):
        rows = [[c.strip() for c in line.strip("|").split("|")] for line in table.splitlines()]
        values = {row[0]: row[1:] for row in rows}
        pairs = zip(values["`baseline-lightgbm`"], values["*additive ceiling*"], strict=True)
        above = [float(model) > float(ceiling) for model, ceiling in pairs]
        cells.append(f"{sum(above)} of {len(above)} (`{rows[0][0]}`)")
    assert len(cells) == 6
    assert f"in this many open worlds: {', '.join(cells)}." in _read(TABLES / "base_open.md")


# --- Tests: the numbers of the text against the cells that it names ---------------------------
# A span only says that its number occurs in the source. These tests look up the cell itself.

_LEVELS = ("0", "1", "2", "3", "4")
_CELLS = ("L0", "L1", "L2", "L3", "L4", "L4T")


def _rows(text: str, *header: str) -> dict[str, dict[str, str]]:
    """The only pipe table of ``text`` with the columns ``header``, by the first cell of a row.

    Spans are replaced by their text, minus signs are unified, code and emphasis marks dropped.
    """
    text = _SPAN.sub(r"\1", text.replace("\u2212", "-")).replace("`", "")
    found = []
    for table in re.findall(r"(?:^ *\|.*(?:\n|\Z))+", text, re.M):
        names, _, *rows = (
            [cell.strip().strip("*") for cell in line.strip().strip("|").split("|")]
            for line in table.splitlines()
        )
        if set(header) <= set(names):
            found.append({row[0]: dict(zip(names, row, strict=True)) for row in rows})
    assert len(found) == 1, f"{len(found)} tables with the columns {header}"
    return found[0]


def _paragraphs(text: str) -> dict[str, str]:
    """The text after each bold lead ``**Lead.**`` up to the next lead, heading or table."""
    parts = re.split(r"^(?=\*\*[A-Z0-9]|#|<!-- table:)", _FENCED.sub(_blank, text), flags=re.M)
    leads = [(re.match(r"\*\*([^*]+)\*\*", part), part) for part in parts]
    return {" ".join(lead[1].split()): part for lead, part in leads if lead}


_TARGETS = ("Frequency", "Severity", "Pure premium")


def _parts(path: Path, *names: str) -> dict[str, str]:
    """The text below each heading of ``names``, up to the next heading of any level."""
    text = _read(path)
    return {name: re.split(rf"^#+ {name}$", text, flags=re.M)[1].split("\n#")[0] for name in names}


class _Page:
    """The numbers of the two results pages, as they are written there."""

    def __init__(self) -> None:
        paired = ("Paired differences, frequency", "Resolution, frequency")
        self.parts = _parts(RESULTS, *_TARGETS, *paired)
        self.hidden_parts = _parts(HIDDEN_RESULTS, *_TARGETS)

    def mean(self, entry: str, cell: str, target: str = "Frequency") -> str:
        return _rows(self.parts[target], "Entry", *_CELLS)[entry][cell].split()[0]

    def spread(self, entry: str, cell: str, target: str = "Frequency") -> str:
        return _rows(self.parts[target], "Entry", *_CELLS)[entry][cell].split()[2]

    def hidden(self, entry: str, cell: str, target: str = "Frequency") -> tuple[str, str]:
        """Mean and standard deviation over the hidden worlds."""
        found = _rows(self.hidden_parts[target], "Entry", *_CELLS)[entry][cell].split()
        return found[0], found[2]

    def pair(self, first: str, second: str, cell: str) -> tuple[str, str, str]:
        """Mean, standard deviation and half-width of the paired difference."""
        name = f"{first} - {second}"
        mean, _, sd = _rows(self.parts["Paired differences, frequency"], "Pair")[name][cell].split()
        half = _rows(self.parts["Resolution, frequency"], "Pair")[name][cell]
        return mean.lstrip("+"), sd, half


def test_abstract_rounds_the_numbers_of_the_body() -> None:
    (abstract,) = re.findall(r"^abstract: \|\n(.*?)^\S", _read(PAPER), re.S | re.M)
    prior = _rows(_section(SPEC, "14.3.7"), "FR1", "R-FR1 (W3)")
    sref = r"$S_\text{ref}$"
    levels = ("0", "1", "4")
    cells = [prior[level]["FR1"] for level in levels] + [prior[level][sref] for level in levels]
    assert [span.text for span in _spans(abstract)] == [f"{float(c.split()[0]):.2f}" for c in cells]
    assert {prior[level]["R-FR1 (W3)"] for level in levels} == {"fails"}
    (worlds,) = {row[r"$N_\text{w}$"] for row in prior.values()}
    assert f"on {worlds} registered worlds per level" in " ".join(abstract.split())
    # "at level 3 by less than the standard error of the difference", over 8 open worlds
    mean, sd, _ = _Page().pair("baseline-lightgbm", "family-dictionary", "L3")
    assert "at level 3 by less than the standard error" in " ".join(abstract.split())
    assert -float(sd) / math.sqrt(8) < float(mean) < 0


def test_wider_family_tables_quote_the_cells_that_they_name() -> None:
    spec, log = _section(SPEC, "14.3.7"), _decision("D-229")
    adopted = _rows(spec, "FR1", "R-FR1", "Above cap", "Worlds", "Median", r"$N_\text{w}$")
    record = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in _normalise_lines(spec)
        if re.match(r"\| [12] \| [0-4] \|", line)
    ]
    wide = {(row[0], row[1]): row for row in record}  # by pass and level
    assert len(wide) == 10
    dictionary = _rows(log, "Level", "Dictionary model", "Second line, this family")
    text = _read(PAPER)
    prior = _rows(text, "Level", "FR1, adopted")
    second = _rows(text, "Level", "FR2, adopted")
    assert tuple(prior) == tuple(second) == _LEVELS
    for level in _LEVELS:
        one, two, fitted = wide["1", level], wide["2", level], dictionary[level]
        assert list(prior[level].values())[1:4] == [adopted[level]["FR1"], one[8], two[8]]
        line = [fitted["Second line, this family"], one[15].split()[0], two[15].split()[0]]
        assert list(second[level].values())[1:] == [
            fitted["Dictionary model"],
            fitted["FR2"],
            one[13],
            two[13],
            *line,
        ]
        # The text: the line is above every fitted model of the adopted family at levels 2 to 4,
        # and below the dictionary model of the wider family at levels 2 and 3.
        best = max(float(fitted["Dictionary model"]), float(fitted["Best baseline"]))
        assert (float(line[0]) > best) == (level in "234")
        if level in "23":
            assert all(float(row[12]) > float(row[15].split()[0]) for row in (one, two))
    lost = [span.text for span in _spans(_paragraphs(text)["What was lost."])]
    gains = {
        level: [float(dictionary[level]["FR2"]) - float(wide[p, level][13]) for p in "12"]
        for level in "234"
    }
    falls = [
        float(dictionary[level]["Second line, this family"]) - float(wide[p, level][15].split()[0])
        for level in "234"
        for p in "12"
    ]
    assert lost[:4] == [
        *(f"{min(gain):.3f} to {max(gain):.3f}" for gain in gains.values()),
        f"{min(falls):.2f} to {max(falls):.2f}",
    ]
    assert lost[4:] == [
        wide["1", "3"][12],
        wide["2", "3"][12],
        dictionary["3"]["Dictionary model"],
        wide["1", "2"][12],
        wide["2", "2"][12],
        wide["1", "2"][15].split()[0],
        wide["2", "2"][15].split()[0],
    ]


def _normalise_lines(text: str) -> list[str]:
    return [_normalise(line) for line in text.splitlines()]


def _signed(value: float, decimals: int) -> str:
    text = f"{value:+.{decimals}f}"
    return text if float(text) else text[1:]


def _in_standard_errors(
    mean: str, spread: str, hidden_mean: str, hidden_spread: str
) -> tuple[float, float, float]:
    """Open minus hidden mean over its standard error, and its range given the rounding."""
    m, s, hm, hs = map(float, (mean, spread, hidden_mean, hidden_spread))

    def ratio(at: float, sd: float) -> float:
        return (m - at) / math.sqrt(s**2 / 8 + sd**2 / 12)

    half = 0.005
    corners = [ratio(hm + a * half, max(hs + b * half, 0.0)) for a in (-1, 1) for b in (-1, 1)]
    return ratio(hm, hs), min(corners), max(corners)


def _exceptions() -> dict[tuple[str, str, str], list[str]]:
    """The rows of the page on differences of more than two standard errors."""
    name = "Differences of more than two standard errors"
    lines = _normalise_lines(_parts(HIDDEN_RESULTS, name)[name].replace("`", ""))
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in lines if line[:1] == "|"]
    assert rows[0][:5] == ["Target", "Entry", "Cell", "Hidden", "Open"]
    return {(row[0], row[1], row[2]): row[3:] for row in rows[2:]}


def test_hidden_results_page_follows_from_the_published_numbers() -> None:
    page = _Page()
    within, beyond, certain, undecided, by_chance = 0, {}, [], 0, 0.0
    for target in _TARGETS:
        cells = _rows(page.hidden_parts[target], "Entry", *_CELLS)
        assert list(cells) == list(_rows(page.parts[target], "Entry", *_CELLS))[: len(cells)]
        assert set(cells.pop("baseline-null").values()) == {"baseline-null", "0.00 ± 0.00 (12*)"}
        gaps = _rows(page.hidden_parts[target], "Open - hidden", *_CELLS)
        assert list(gaps) == list(cells)
        for entry in cells:
            for cell in _CELLS:
                open_, hidden = (
                    (page.mean(entry, cell, target), page.spread(entry, cell, target)),
                    page.hidden(entry, cell, target),
                )
                gap = _signed(float(open_[0]) - float(hidden[0]), 2)
                ratio, low, high = _in_standard_errors(*open_, *hidden)
                assert gaps[entry][cell] == f"{gap} ({_signed(ratio, 1)})", (target, entry, cell)
                if entry == "baseline-glmm" and cell in ("L0", "L1", "L2"):
                    assert cells[entry][cell] == cells["baseline-glm"][cell]
                    continue  # the same model as the GLM, counted once
                key = (target.lower(), entry, cell)
                least = 0.0 if low < 0 < high else min(abs(low), abs(high))
                if abs(ratio) > 2:
                    spread = f"{_signed(low, 1)} to {_signed(high, 1)}"
                    beyond[key] = [
                        *map(" ± ".join, (hidden, open_)),
                        gap,
                        _signed(ratio, 2),
                        spread,
                    ]
                else:
                    within += 1
                    undecided += max(abs(low), abs(high)) > 2
                if least > 2:
                    certain.append(key)
                a, b = float(open_[1]) ** 2 / 8, float(hidden[1]) ** 2 / 12
                by_chance += 2 * float(stats.t.sf(2, (a + b) ** 2 / (a**2 / 7 + b**2 / 11)))
    assert _exceptions() == beyond
    assert certain == [("frequency", "baseline-glm", "L1")]
    text = " ".join(_read(HIDDEN_RESULTS).split())
    for sentence in (
        f"There are {within + len(beyond)} comparisons",
        f"In {within} of them the difference is at most two standard errors, in {len(beyond)} it",
        f"about {by_chance:.0f} of {within + len(beyond)} would be expected",
        f"for {undecided} of the {within}, the rounding leaves both answers open",
    ):
        assert sentence in text
    count = (
        f"{len(beyond)} of {within + len(beyond)} differences are larger than two standard errors"
    )
    assert count in _read(TABLES / "hidden.md")
    assert f"In {within} of {within + len(beyond)} comparisons" in _read(RESULTS_INDEX)


def test_results_index_rounds_the_two_pages() -> None:
    page = _Page()
    rows = _rows(_read(RESULTS_INDEX), "Entry", *_CELLS)
    assert len(rows) == 6
    for entry, row in rows.items():
        for cell in _CELLS:
            both = f"{float(page.mean(entry, cell)):.2f} / {page.hidden(entry, cell)[0]}"
            assert row[cell] == both, (entry, cell)


def test_paragraphs_quote_the_cells_that_they_name() -> None:
    page = _Page()
    glm, gam, boosted, mixed = (f"baseline-{name}" for name in ("glm", "gam", "lightgbm", "glmm"))
    prior, dictionary = "family-prior", "family-dictionary"
    linear, additive = "linear ceiling", "additive ceiling"
    m, pair, amount = page.mean, page.pair, "Pure premium"
    fr1 = _rows(_section(SPEC, "14.3.7"), "FR1", "R-FR1 (W3)")
    errors = _rows(_decision("D-228"), "Level", "Standard error", "FR1 - cap")
    marks = _rows(_section(SPEC, "14.3.7"), "Cell", "R-FR2 (W4)")
    wins = r"Tasks with $S_\text{dict}$ above the baseline"
    shown = [(glm, gam), (gam, boosted), (boosted, mixed), (boosted, prior), (boosted, dictionary)]
    halves = [pair(*names, cell)[2] for names in shown for cell in _CELLS]
    mixed_halves = [pair(boosted, mixed, cell)[2] for cell in ("L3", "L4", "L4T")]
    behind = [pair(boosted, prior, cell)[0] for cell in ("L2", "L3", "L4", "L4T")]
    closest = min(errors.values(), key=lambda row: abs(float(row["FR1 - cap"])))
    exceptions, hidden, spread = _exceptions(), page.hidden, page.spread
    largest = max(exceptions.values(), key=lambda row: abs(float(row[3])))
    assert largest is exceptions["frequency", gam, "L0"]
    flat = exceptions["frequency", glm, "L1"]
    expected = {
        "Levels 0 to 2.": [m(glm, "L0"), m(gam, "L1"), m(boosted, "L2"), m(additive, "L2")],
        "Levels 3 and 4: the two flat models.": [
            m(glm, "L3"),
            m(gam, "L3"),
            max(m(entry, cell) for entry in (glm, gam) for cell in ("L4", "L4T")),
            *(m(mixed, cell) for cell in ("L3", "L4", "L4T")),
        ],
        "The boosted model and the additive ceiling.": [
            *(m(entry, c) for c in ("L2", "L3", "L4", "L4T") for entry in (boosted, additive)),
            "3 of 8",  # counted in the test of the generated table
            m(linear, "L3"),
        ],
        "Severity and pure premium.": [
            m(entry, cell, amount) for cell in ("L0", "L2") for entry in (glm, boosted)
        ],
        "Uncertainty.": [
            "95 %",
            min(halves),
            max(halves),
            min(mixed_halves),
            max(mixed_halves),
        ],
        "The prior without data.": [
            fr1["1"]["FR1"],
            fr1["1"][r"$S_\text{ref}$"].split()[0],
            closest["FR1 - cap"],
            fr1["4"]["FR1"],
            m(prior, "L4"),
            pair(boosted, prior, "L4")[0],
        ],
        "The prior with data.": [
            marks["L2"][wins],
            marks["L2"]["FR2"],
            pair(boosted, dictionary, "L2")[1],
            marks["L3"]["FR2"],
            marks["L3"][wins],
            pair(boosted, dictionary, "L3")[1],
            marks["L4"]["FR2"],
            pair(boosted, dictionary, "L4")[1],
        ],
        "Open and hidden means.": [
            f"{len(exceptions)} of 51",  # both counted in the test of the page
            largest[3],
            largest[4].split()[0],
            hidden(glm, "L1")[0],
            m(glm, "L1"),
            flat[3],
        ],
        "Spread over the worlds.": [
            *(
                number
                for entry, cell in ((glm, "L1"), (gam, "L1"), (prior, "L1"), (prior, "L2"))
                for number in (hidden(entry, cell)[1], spread(entry, cell))
            ),
            hidden(boosted, "L1")[1],
            *pair(boosted, mixed, "L1")[1:],
        ],
        "The two family rows.": [
            hidden(prior, "L1")[0],
            hidden(boosted, "L1")[0],
            hidden(dictionary, "L2")[0],
            hidden(dictionary, "L3")[0],
        ],
        "What it cannot show.": [
            m(prior, "L0"),
            m(glm, "L0"),
            m(prior, "L1"),
            m(gam, "L1"),
            min(behind),
            max(behind),
        ],
        "Why the Score needs the two family rows.": [
            m(prior, "L1"),
            m(boosted, "L1"),
            *pair(boosted, prior, "L1")[:2],
            m(dictionary, "L2"),
        ],
        "What the baseline table does not say.": ["0.033"],  # row L4.2 of the acceptance table
        "Resolution with 12 hidden worlds.": [
            pair(boosted, mixed, "L3")[0],
            pair(boosted, mixed, "L3")[2],
            pair(boosted, dictionary, "L3")[0],
            pair(boosted, dictionary, "L3")[2],
            hidden(boosted, "L3")[0],
            hidden(dictionary, "L3")[0],
            hidden(mixed, "L3")[0],
        ],
    }
    paragraphs = _paragraphs(_read(PAPER))
    quoted = {
        lead: [_normalise(s.text) for s in _spans(part) if s.src.startswith("table:")]
        for lead, part in paragraphs.items()
    }
    assert {lead: numbers for lead, numbers in quoted.items() if numbers} == expected
    in_errors = float(closest["FR1 - cap"]) / float(closest["Standard error"])
    without_data = " ".join(paragraphs["The prior without data."].split())
    assert f"at level {closest['Level']}, which is {in_errors:.0f} standard errors" in without_data
    # The statements of the part on the hidden cells
    fitted = (glm, gam, boosted, mixed, prior)
    assert float(hidden(dictionary, "L2")[0]) > max(float(hidden(e, "L2")[0]) for e in fitted)
    assert hidden(dictionary, "L3")[0] == hidden(boosted, "L3")[0]
    assert float(m(prior, "L1")) > float(m(boosted, "L1"))
    assert float(hidden(prior, "L1")[0]) < float(hidden(boosted, "L1")[0])
    least = float(hidden(glm, "L1")[1]) - float(hidden(boosted, "L1")[1]) - 0.01  # the rounding
    assert least > float(pair(boosted, mixed, "L1")[1]), "the spread of the difference in L1"
    # "within 0.06 of the best fitted baseline in every cell"
    for cell, row in marks.items():
        best = float(row[r"$S_\text{ref}(T_\text{cell})$"].split()[0])
        assert best - max(float(m(prior, cell)), float(m(dictionary, cell))) < 0.06


# --- Tests: claims -------------------------------------------------------------------------


def test_must_not_claim_list_is_consistent() -> None:
    names = [claim.name for claim in MUST_NOT_CLAIM]
    assert len(names) == len(set(names))
    for claim in MUST_NOT_CLAIM:
        regex = re.compile(claim.pattern, re.I)
        assert regex.search(_claim_text(claim.catches)), f"{claim.name}: misses its example"
        assert not regex.search(_claim_text(claim.passes)), f"{claim.name}: catches its pass case"
    assert set(MORE_CATCHES) | set(MORE_PASSES) <= set(names)
    for claim in MUST_NOT_CLAIM:
        regex = re.compile(claim.pattern, re.I)
        for sentence in MORE_CATCHES.get(claim.name, ()):
            assert regex.search(_claim_text(sentence)), f"{claim.name}: misses {sentence!r}"
        for sentence in MORE_PASSES.get(claim.name, ()):
            assert not regex.search(_claim_text(sentence)), f"{claim.name}: catches {sentence!r}"


@pytest.mark.parametrize("claim", MUST_NOT_CLAIM, ids=lambda c: c.name)
def test_paper_does_not_claim(claim: Claim) -> None:
    regex = re.compile(claim.pattern, re.I)
    for path in _markdown_files():
        found = regex.search(_claim_text(_read(path)))
        assert found is None, (
            f"{path.relative_to(ROOT)} says {found.group(0)!r} ({claim.name}): {claim.reason}"
        )
