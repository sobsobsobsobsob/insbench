"""Write the generated tables of the draft preprint (D-180, D-207).

Usage, from the root of the repository, with insbench installed::

    python docs/paper/make_tables.py             # tables/*.md and the blocks of paper.md
    python docs/paper/make_tables.py --out DIR   # the eight tables only, into DIR

Eight tables are written: ``levels``, ``acceptance``, ``base_open``, ``family_risk``, ``hidden``
and ``reproducibility`` of the main text, ``knobs`` and ``card`` of the appendices. The knobs come
from the package: their values from ``insbench.list_levels()``, their meaning from the docstring
of ``insbench.config.Knobs`` and their range from the message with which the package refuses a
value. The keys of the card are those of ``insbench.Card``. Every other number is
read from a document of the repository: ``docs/spec.md``, ``docs/decisions.md``, one of the two
results pages ``docs/results/suite-2027.1-open.md`` and ``docs/results/suite-2027.1-hidden.md``,
or, for ``reproducibility``, the release record ``docs/release-records/1.0.0.md`` and the page
``docs/acceptance.md``.
The wording of the tables ``acceptance``, ``reproducibility`` and ``card`` is written here, and so
are the two versions of ``HIDDEN_RUN``. The script stops when a number or a phrase that a row rests
on is not in its source, or when the card has other keys. No world is built and nothing is
measured. The output depends on the documents and on the package only, so two runs give the same
bytes; ``tests/test_paper.py`` compares them with the committed files.

``make_figures.py`` draws the figures from the tables that this script writes.
"""

from __future__ import annotations

import argparse
import inspect
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import insbench
from insbench.card import SCHEMA_VERSION
from insbench.config import Knobs, resolve_knobs

PAPER_DIR = Path(__file__).resolve().parent
DOCS = PAPER_DIR.parent
PAPER = PAPER_DIR / "paper.md"
SPEC = DOCS / "spec.md"
DECISIONS = DOCS / "decisions.md"
RESULTS = DOCS / "results" / "suite-2027.1-open.md"
HIDDEN_RESULTS = DOCS / "results" / "suite-2027.1-hidden.md"
RECORD = DOCS / "release-records" / "1.0.0.md"
ACCEPTANCE_PAGE = DOCS / "acceptance.md"

CELLS = ("L0", "L1", "L2", "L3", "L4", "L4T")
FIXED_COLUMNS = ("level", "name", "since", "available", "structure", "description")

Row = Sequence[str]
MINUS = "\N{MINUS SIGN}"

# --- Reading the documents -----------------------------------------------------------------


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _slice(path: Path, heading: str) -> str:
    """Return the part of ``path`` from the heading that matches to the next of its level."""
    pattern = re.compile(rf"^(#{{2,6}}) {heading}")
    lines = _read(path).splitlines()
    start, level, in_fence = -1, 0, False
    for index, line in enumerate(lines):
        if line.startswith("```"):
            in_fence = not in_fence
        if in_fence:
            continue
        found = pattern.match(line)
        if start < 0 and found:
            start, level = index, len(found.group(1))
        elif start >= 0 and (other := re.match(r"(#{1,6}) ", line)) and len(other[1]) <= level:
            return "\n".join(lines[start:index])
    if start < 0:
        raise LookupError(f"{path.name} has no heading {heading!r}")
    return "\n".join(lines[start:])


def _source(ref: str) -> str:
    """Return the text of ``§n`` of the specification or of the decision ``D-nnn``."""
    if ref.startswith("§"):
        return _slice(SPEC, rf"{re.escape(ref[1:])}\.? ")
    return _slice(DECISIONS, rf"{re.escape(ref)} ")


def _tables(text: str) -> list[list[list[str]]]:
    """Return every pipe table of ``text`` as rows of cells, without the separator row."""
    tables: list[list[list[str]]] = []
    previous = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("|"):
            if not previous:
                tables.append([])
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if not all(re.fullmatch(r":?-+:?", cell) for cell in cells):
                tables[-1].append(cells)
        previous = line.startswith("|")
    return tables


def _table(text: str, *header: str) -> list[dict[str, str]]:
    """Return the only table of ``text`` whose header holds every name of ``header``."""
    found = [table for table in _tables(text) if set(header) <= set(table[0])]
    if len(found) != 1:
        raise LookupError(f"{len(found)} tables with the columns {header}, expected one")
    names, *rows = found[0]
    if any(len(row) != len(names) for row in rows):
        raise LookupError(f"a row of the table with the columns {header} has another length")
    return [dict(zip(names, row, strict=True)) for row in rows]


# --- Writing Markdown ------------------------------------------------------------------------


def _markdown(
    label: str, caption: str, header: Row, rows: Sequence[Row], widths: Sequence[int]
) -> str:
    """Return a pandoc pipe table; ``widths`` are the relative widths of wrapped columns.

    The table stands in a division with the identifier ``tbl-<label>``, to which the text links:
    pandoc gives a pipe table no identifier of its own.
    """
    if any(len(row) != len(header) for row in (*rows, widths)):
        raise ValueError(f"table {label}: rows and widths need {len(header)} columns")
    lines = [f"::: {{#tbl-{label}}}", f"Table: {caption}", ""]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join("-" * width for width in widths) + " |")
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join([*lines, ":::"])


# --- levels ------------------------------------------------------------------------------------

# Every knob that differs between levels needs its meaning here; a missing one is an error.
KNOB_MEANINGS: Mapping[str, str] = {
    "weights": "weights of the components `lin` / `nonlin` / `inter`",
    "n_interactions": "interaction terms",
    "step_share": "share of step functions in the non-linear component",
    "frailty_var": "variance of the frailty",
    "n_noise_features": "features without an effect",
    "tail_prob": "probability that a claim amount has a Pareto tail",
    "n_vehicle_models": "vehicle models, nested in 12 brands",
    "vehicle_model_weight": "weight of the vehicle-model effect",
    "n_postcodes": "postcodes, nested in regions",
    "postcode_weight": "weight of the postcode effect",
    "covariate_drift": "strength of the drift of the features, 0 to 1",
    "concept_drift": "strength of the drift of the true frequency, 0 to 1",
    "inflation": "claims inflation per year",
    "missing_rate": "probability that an eligible cell is missing",
    "missing_mechanism": "how missingness arises (no effect at rate 0)",
    "error_rate": "probability of an input error in an eligible cell",
    "duplicate_rate": "probability that a policy has a duplicate record",
    "exposure_error_rate": "probability that a recorded exposure is an artefact",
}


def _knob(value: object) -> str:
    if isinstance(value, tuple):
        return " / ".join(_knob(part) for part in value)
    return f"`{value}`" if isinstance(value, str) else f"{value:g}"


def levels() -> str:
    """Return the knobs that differ between the levels, and those that do not."""
    records = insbench.list_levels().to_dict("records")
    knobs = [name for name in records[0] if name not in FIXED_COLUMNS]
    values = {name: [_knob(record[name]) for record in records] for name in knobs}
    varying = [name for name in knobs if len(set(values[name])) > 1]
    if set(varying) != set(KNOB_MEANINGS):
        raise LookupError(f"KNOB_MEANINGS and the presets differ: {varying}")
    header = ["Knob", "Meaning", *(f"{record['level']} `{record['name']}`" for record in records)]
    rows = [[f"`{name}`", KNOB_MEANINGS[name], *values[name]] for name in varying]
    table = _markdown(
        "levels",
        "The knobs that differ between the levels, from `insbench.list_levels()`.",
        header,
        rows,
        [20, 34, 10, 14, 16, 16, 16],
    )
    fixed = ", ".join(f"`{name}` {values[name][0]}" for name in knobs if name not in varying)
    return f"{table}\n\nThe other knobs have one value at every level: {fixed}.\n"


# --- knobs -------------------------------------------------------------------------------------

DEFAULT_LEVEL = int(inspect.signature(insbench.make_task).parameters["level"].default)

# What the first sentence of a docstring holds besides the meaning of the knob: the accepted values,
# which have a column of their own, references, and the letter that the specification uses.
_LEFT_OUT = (
    r" \((?:see|spec) [^)]*\)",
    r",? in ``[\[(][^`]*[\])]``",
    r": 0 \(off[^)]*\) or an integer .*",
    r", from 0 to .*",
    r": each ``>= 0``.*",
    r"[,:] ``\"\w+\"``.*",
    r"; a positive value requires .*",
    r" with the id ``[^`]*``",
    r"(?<=Drift|ation) ``\w+``(?= of)",
    r"^(?:Observation knob ``\w+``|In ``\[[^`]*\]``): (?:the (?=probability))?",
)
# A docstring that gives the two values only.
_BEFORE = {"interaction_order": "size of an interaction term: "}


def _knob_meanings() -> dict[str, str]:
    """Return the first sentence of every knob in the docstring of ``Knobs``."""
    text = str(inspect.getdoc(Knobs)).split("Parameters\n----------\n")[1]
    entries = re.findall(r"^(\w+) : .+\n((?: {4}.*\n|\n)+)", text, re.MULTILINE)
    meanings = {}
    for name, body in entries:
        sentence = re.split(r"\.(?: |$)", " ".join(body.split()), maxsplit=1)[0]
        for pattern in _LEFT_OUT:
            sentence = re.sub(pattern, "", sentence)
        sentence = _BEFORE.get(name, "") + sentence.replace("``", "`")
        meanings[name] = sentence[0].upper() + sentence[1:]
    return meanings


def _refusal(**overrides: object) -> str:
    """Return the message with which the package refuses these values; no world is built."""
    try:
        resolve_knobs(DEFAULT_LEVEL, overrides)
    except ValueError as error:
        return str(error)
    raise LookupError(f"the package accepts {overrides}")


def _spelled(number: str) -> str:
    """Write a limit without an exponent; no line may break between its thousands."""
    value = float(number)
    if value >= 10_000:
        return f"{value:,.0f}".replace(",", "\u00a0")
    return f"{value:.6f}".rstrip("0") if 0 < abs(value) < 0.001 else number


def _allowed(name: str, default: object) -> str:
    """Return the values that a knob accepts, read from the refusal of a value outside."""
    if name == "weights":
        for wrong, reason in (((-1, 1, 1), ">= 0"), ((1, 1, 1), "sum to 1"), ((1, 0), "three")):
            _found(rf"({reason})", _refusal(weights=wrong), "the refusal of weights")
        return "three numbers of at least 0 with the sum 1"
    if name == "n_interactions":
        pairs, triples = (
            _found(
                r"from (0 to \d+)", _refusal(n_interactions=-5, interaction_order=order), "Knobs"
            )
            for order in (2, 3)
        )
        return f"{pairs} pairs or {triples} triples"
    if isinstance(default, str):
        message = _refusal(**{name: "none of them"}).split(", got ")[0]
        *first, last = (f"`{value}`" for value in re.findall(r"'(\w+)'", message))
        return f"{', '.join(first)} or {last}"
    message = _refusal(**{name: -5}).split(", got ")[0]
    interval = re.fullmatch(rf"{name} must be in ([\[(])(\S+), (\S+)\]", message)
    if interval:
        low, high = _spelled(interval[2]), _spelled(interval[3])
        return f"above {low}, at most {high}" if interval[1] == "(" else f"{low} to {high}"
    return _found(rf"^{name} must be (.+)$", message, "the refusal of a knob")


def knobs() -> str:
    """Return every knob with its default, the values that it accepts and its meaning."""
    presets = insbench.list_levels().set_index("level")
    names = [name for name in presets.columns if name not in FIXED_COLUMNS]
    default, meanings = presets.loc[DEFAULT_LEVEL], _knob_meanings()
    if list(meanings) != names:
        raise LookupError("the docstring of Knobs and list_levels() name other knobs")
    table = _markdown(
        "knobs",
        f"The {len(names)} knobs of a world, from the package: the value of level {DEFAULT_LEVEL}, "
        "which `make_task` uses when no level is given, the values that a knob accepts and what it "
        "sets.",
        ["Knob", "Default", "Accepted values", "What it sets"],
        [
            [f"`{name}`", _knob(default[name]), _allowed(name, default[name]), meanings[name]]
            for name in names
        ],
        [23, 11, 24, 52],
    )
    for wrong, reason in (
        ({"weights": (0.5, 0, 0.5), "n_interactions": 0}, "must be at least 1 when the inter"),
        ({"vehicle_model_weight": 0.1}, "requires n_vehicle_models > 0"),
        ({"postcode_weight": 0.1}, "requires n_postcodes > 0"),
        ({"frailty_var": 1, "freq_sev_dependence": -0.5}, r"must be > -1/\(2 frailty_var\)"),
    ):
        _found(f"({reason})", _refusal(**wrong), "the refusal of two knobs")
    note = (
        "Three rules tie knobs together. A positive weight of `inter` needs at least one "
        "interaction term. A positive weight of the vehicle models or of the postcodes needs a "
        "positive number of them. With a positive `frailty_var`, `freq_sev_dependence` must be "
        "larger than -0.5 divided by `frailty_var`."
    )
    return f"{table}\n\n{note}\n"


# --- card --------------------------------------------------------------------------------------

# The keys of a card in their order, and what a reader of the paper needs to know of each. The
# names inside a text are keys of that part; tests/test_paper.py looks them up in a real card.
CARD: Sequence[tuple[tuple[str, ...], str]] = (
    (("schema_version",), f"the version of this layout, {SCHEMA_VERSION}"),
    (("insbench_version", "numpy_version"), "the versions that generated the task"),
    (("level",), "the level whose knobs were the starting point"),
    (("n_policies",), "the number of policies"),
    (("dgp_seed", "seed"), "the seed of the world and the seed of the sample"),
    (("knobs",), "the values of all {knobs} knobs, changes against the level included"),
    (
        ("feature_dag",),
        "how the clean records are drawn: the rating features, vehicle models, postcodes and start "
        "dates in `features`, then `noise_features` and `exposure`",
    ),
    (
        ("world",),
        "the truth: every constant of the frequency, among them the `components` with their "
        "weights, coefficients and curves, the intercept `beta_0` and the `linear_coefficients`; "
        "the same for the amounts in `severity`; the calendar with drift and inflation in "
        "`timeline`; and statistics on the reference sample in `reference`, among them the "
        "`shares` of the variance: `linear`, `nonlinear`, `vehicle_model`, `postcode` and "
        "`interaction`",
    ),
    (
        ("corruption",),
        "how the data defects are made, one block each for `errors`, `exposure`, `missing` and "
        "`duplicates`; empty (null) when every defect is switched off",
    ),
    (
        ("calibration",),
        "`targets`, what the knobs aim at, and `achieved`, what the portfolio has: for example "
        "`expected_frequency`, `observed_frequency`, `oracle_gini`, the figures `by_start_year` "
        "and the defects that occurred in `observed`",
    ),
    (("data_license",), "`CC0-1.0`"),
    (("disclaimer",), "the data are synthetic and must not be used to set real premiums"),
)


def card() -> str:
    """Return the keys of a card with what they hold."""
    values = resolve_knobs(DEFAULT_LEVEL).to_dict()
    # A card with an empty world, which gives the keys in the order of the file.
    empty = insbench.Card("1", "1", DEFAULT_LEVEL, 1, 0, 0, values, {}, {}, {}).to_dict()
    if [key for keys, _ in CARD for key in keys] != list(empty):
        raise LookupError(f"CARD and the keys of a card differ: {list(empty)}")
    if (("data_license",), f"`{empty['data_license']}`") not in CARD:
        raise LookupError(f"the licence of a card is {empty['data_license']}")
    return (
        _markdown(
            "card",
            f"The keys of `card.json` in their order (schema {SCHEMA_VERSION}, from "
            "`insbench.Card`). Names in the second column are keys inside the part.",
            ["Key", "What it holds"],
            [
                [", ".join(f"`{key}`" for key in keys), text.format(knobs=len(values))]
                for keys, text in CARD
            ],
            [32, 78],
        )
        + "\n"
    )


# --- acceptance --------------------------------------------------------------------------------

# (stage, criterion, worlds, recorded result, verdict, sources). Numbers as the sources write
# them: _check_row compares each of them with the text of the sources.
ACCEPTANCE: Sequence[tuple[str, str, str, str, str, tuple[str, ...]]] = (
    (
        "v0.1",
        "Level 0: linear ceiling 1 up to rounding; Score of `PoissonGLM` at least 0.95; Wald "
        "$p$ of its coefficients at least 0.001",
        "1000-1019",
        "smallest Score 0.9848, smallest $p$ 0.196; 20 / 20 worlds",
        "holds",
        ("§9",),
    ),
    (
        "v0.1",
        "Level 1: additive ceiling at least 0.98; additive minus linear at least 0.08",
        "1000-1019",
        "smallest additive ceiling 0.999983, smallest difference 0.1024; 20 / 20 worlds",
        "holds",
        ("§9",),
    ),
    (
        "v0.1",
        "Level 2: one minus additive at least 0.08",
        "1000-1019",
        "smallest value 0.1905; 20 / 20 worlds",
        "holds",
        ("§9",),
    ),
    (
        "v0.1",
        "Levels 0-2: claim frequency of 1 000 000 policies within ±2 % of the target",
        "1000",
        "+0.23 %, -0.22 % and +0.32 %",
        "holds",
        ("§9",),
    ),
    (
        "v0.2",
        "Levels 0-2: mean severity of 1 000 000 policies within ±5 % of the target, in three "
        "settings",
        "1000",
        "recorded as met, without values",
        "holds",
        ("§10.10",),
    ),
    (
        "v0.2",
        "The severity knobs leave the features, the true frequency and the split unchanged",
        "snapshots",
        "recorded as met",
        "holds",
        ("§10.10",),
    ),
    (
        "v0.2",
        "Level 0: Wald $p$ of the severity coefficients at least 0.001, on 200 000 policies",
        "1000-1019",
        "19 of 20 worlds; $p$ = 1.06e-4 in world 1015",
        "**fails**",
        ("§10.10",),
    ),
    (
        "v0.2, amended",
        "The same criterion on 1 000 000 policies, a size decided after that failure",
        "1000-1019",
        "20 of 20 worlds; smallest $p$ 0.0453, world 1015 $p$ = 0.331",
        "holds",
        ("§10.10", "D-179"),
    ),
    (
        "v0.2, amended",
        "The same criterion on 1 000 000 policies in fresh worlds",
        "5000-5019",
        "20 of 20 worlds; smallest $p$ 0.0645",
        "holds",
        ("§10.10", "D-179"),
    ),
    (
        "v0.3",
        "L3.1: `PoissonGLMM` has a higher Score than the flat `PoissonGLM` in at least 18 of "
        "the 20 worlds",
        "2000-2019",
        "20 of 20 worlds; smallest difference 0.4254, median 0.5535",
        "holds",
        ("§12.12", "§13.12"),
    ),
    (
        "v0.3",
        "L3.2: the same against `PoissonGLM` without the columns `vehicle_model` and `postcode`",
        "2000-2019",
        "20 of 20 worlds; smallest difference 0.0613, median 0.0763",
        "holds",
        ("§12.12", "§13.12"),
    ),
    (
        "v0.3",
        "L3.3: the vehicle-model and postcode effects carry at least 0.08 of the variance of "
        "the true log frequency",
        "2000-2019",
        "20 of 20 worlds; smallest share 0.1679",
        "holds",
        ("§12.12", "§13.12"),
    ),
    (
        "v0.3",
        "Level 3: claim frequency of 1 000 000 policies within ±2 % of the target; new knobs "
        "leave unrelated outputs unchanged",
        "2000",
        "recorded as met",
        "holds",
        ("§12.12", "§13.12"),
    ),
    (
        "v0.3",
        "With drift switched on, every model scores lower out of time than on the random split, "
        "at levels 0-3 and in every world",
        "2000-2019",
        "12 of 12 tests pass; smallest loss of a fitted model 0.1280",
        "holds",
        ("§12.12", "§13.12"),
    ),
    (
        "v0.4",
        "A1: without defects the data are those of v0.3, bit for bit",
        "fast tests",
        "recorded as met",
        "holds",
        ("§13.12",),
    ),
    (
        "v0.4",
        "A2: defects change the observed records only, in seven settings",
        "3000",
        "met in every setting",
        "holds",
        ("§13.12",),
    ),
    (
        "v0.4",
        "A3: every evaluation uses the clean truth, and the oracle scores exactly 1",
        "3000-3019",
        "no failure, both splits, three targets",
        "holds",
        ("§13.12",),
    ),
    (
        "v0.4",
        "L4.1: every baseline fits the defective data and predicts finite positive values",
        "3000-3019",
        "every fit in every world",
        "holds",
        ("§13.12",),
    ),
    (
        "v0.4",
        "L4.2: each of six models scores lower with the defects than without, in at least 18 of "
        "the 20 worlds",
        "3000-3019",
        "20 of 20 worlds for each model; smallest drop 0.033 (`PoissonGAM` without the two "
        "columns)",
        "holds",
        ("§13.12",),
    ),
    (
        "v0.4",
        "L4.3: vehicle-model and postcode share at least 0.08; one minus additive at least "
        "0.08; the frozen-time oracle loses out of time; the severity tail is on",
        "3000-3019",
        "smallest share 0.160; smallest value 0.268; smallest loss 0.0098; tail on in 20 of 20 "
        "worlds",
        "holds",
        ("§13.12",),
    ),
    (
        "v0.4",
        "Level 4: claim frequency of 1 000 000 policies within ±2 % of its expectation",
        "3000",
        "-1.04 %",
        "holds",
        ("§13.12",),
    ),
)

_CHECKED_NUMBER = re.compile(
    r"(?<![\w.])(?:\d+ (?:of(?: the)?|/) \d+|\d+(?:\.\d+)?(?:e-\d+)?(?: %)?(?![\d.]*\d))"
)


def _plain(text: str) -> str:
    return " ".join(text.replace(MINUS, "-").replace("≥ 18", "at least 18").split())


def _check_row(row: tuple[str, str, str, str, str, tuple[str, ...]]) -> None:
    """Raise ``LookupError`` if a number of the row is in none of its sources."""
    _, criterion, worlds, result, _, refs = row
    source = _plain(" ".join(_source(ref) for ref in refs))
    for match in _CHECKED_NUMBER.finditer(_plain(f"{criterion} ; {worlds} ; {result}")):
        number = re.escape(match.group(0))
        if not re.search(rf"(?<![\w.]){number}(?!\d|\.\d)", source):
            raise LookupError(f"{match.group(0)!r} is not in {', '.join(refs)}")


def acceptance() -> str:
    """Return the acceptance criteria of v0.1 to v0.4 with their recorded results."""
    for row in ACCEPTANCE:
        _check_row(row)
    rerun = "4493 passed and 1 failed"
    if rerun not in _plain(_source("§13.12")):
        raise LookupError(f"{rerun!r} is not in §13.12")
    table = _markdown(
        "acceptance",
        "The acceptance criteria of v0.1 to v0.4 and their recorded results. A criterion must "
        "hold in every world of the row unless it names a smaller number. Worlds are given by "
        "their `dgp_seed`.",
        ["Stage", "Criterion", "Worlds", "Recorded result", "Verdict", "Source"],
        [[*row[:5], ", ".join(row[5])] for row in ACCEPTANCE],
        [6, 44, 12, 34, 9, 14],
    )
    note = (
        "The criteria of v0.1 to v0.3 were run again with the code of v0.4 (§13.12): "
        f"{rerun}, the failure being the severity criterion in world 1015; the drift criterion "
        "was run separately."
    )
    return f"{table}\n\n{note}\n"


# --- base_open -----------------------------------------------------------------------------------

LIGHTGBM, ADDITIVE = "`baseline-lightgbm`", "*additive ceiling*"
PAIRS = (
    ("`baseline-glm`", "`baseline-gam`"),
    ("`baseline-gam`", LIGHTGBM),
    (LIGHTGBM, "`baseline-glmm`"),
    (LIGHTGBM, "`family-prior`"),
    (LIGHTGBM, "`family-dictionary`"),
)


def _entry(rows: list[dict[str, str]], key: str, name: str) -> dict[str, str]:
    (row,) = [row for row in rows if row[key] == name]
    return row


def _worlds_above(section: str, cell: str) -> str:
    """Count the worlds of a cell in which the boosted model is above the additive ceiling."""
    rows = _table(section, cell, "O01")
    model, ceiling = _entry(rows, cell, LIGHTGBM), _entry(rows, cell, ADDITIVE)
    worlds = [name for name in model if name != cell]
    above = sum(float(model[world]) > float(ceiling[world]) for world in worlds)
    return f"{above} of {len(worlds)}"


def base_open() -> str:
    """Return the baseline results on the open tasks, from the generated results page."""
    page = {name: _slice(RESULTS, f"{name}$") for name in ("Frequency", "Severity", "Pure premium")}
    header = ["Entry", *CELLS]
    widths = [22, *[18] * len(CELLS)]
    scores = _markdown(
        "open-frequency",
        "Frequency Scores on the open tasks of `suite-2027.1`: mean ± standard deviation over "
        "the 8 open worlds of a cell, one fit per world. A Score below 0 counts as 0; (n*) is "
        "the number of worlds in which that happened. The last two rows are class ceilings, not "
        "models.",
        header,
        [[row[name] for name in header] for row in _table(page["Frequency"], "Entry", *CELLS)],
        widths,
    )
    above = ", ".join(f"{_worlds_above(page['Frequency'], cell)} (`{cell}`)" for cell in CELLS)
    amounts = _markdown(
        "open-amounts",
        "Severity and pure premium on the same tasks, in the same form. The Score of "
        "`baseline-null` is 0 in every cell and is left out.",
        ["Target", *header],
        [
            [target.lower(), *(row[name] for name in header)]
            for target in ("Severity", "Pure premium")
            for row in _table(page[target], "Entry", *CELLS)
            if row["Entry"] != "`baseline-null`"
        ],
        [14, *widths],
    )
    differences = _table(_slice(RESULTS, "Paired differences, frequency$"), "Pair", *CELLS)
    halves = _table(_slice(RESULTS, "Resolution, frequency$"), "Pair", *CELLS)
    names = [f"{first} {MINUS} {second}" for first, second in PAIRS]
    resolution = _markdown(
        "open-pairs",
        "Paired differences of the frequency Score, first entry minus second: mean ± standard "
        "deviation over the 8 open worlds, and in brackets the half-width of the 95 % interval "
        "(Student t) that a mean difference over the 12 hidden worlds of the cell would have if "
        "its standard deviation were that of the open worlds.",
        ["Pair", *CELLS],
        [
            [
                name,
                *(
                    f"{_entry(differences, 'Pair', name)[cell]} "
                    f"({_entry(halves, 'Pair', name)[cell]})"
                    for cell in CELLS
                ),
            ]
            for name in names
        ],
        widths,
    )
    count = f"{LIGHTGBM} is above the additive ceiling in this many open worlds: {above}."
    return f"{scores}\n\n{count}\n\n{amounts}\n\n{resolution}\n"


# --- family_risk ---------------------------------------------------------------------------------


def family_risk() -> str:
    """Return the results of W3 and W4 with the marks of the cells."""
    section = _source("§14.3.7")
    confirmed = _table(section, "FR1", "R-FR1 (W3)")
    errors = _table(_source("D-228"), "Level", "Standard error", "FR1 - cap")
    marks = _table(section, "R-FR1 (W3)", "R-FR2 (W4)", "`family_informative`")
    reference = r"$S_\text{ref}$"
    rows = []
    for row in confirmed:
        error = _entry(errors, "Level", row["Level"])
        if (error["FR1"], error["Cap"]) != (row["FR1"], row["Cap"]):
            raise LookupError(f"D-228 and spec §14.3.7 differ at level {row['Level']}")
        rows.append(
            [
                row["Level"],
                row["FR1"],
                error["Standard error"],
                row["Median"],
                row["Above cap"],
                row[reference],
                row["Cap"],
                error["FR1 - cap"],
                row["R-FR1 (W3)"],
            ]
        )
    prior = _markdown(
        "prior",
        "The rule R-FR1 (run W3 of the specification) on the 1000 family worlds 10000-10999 of "
        "each level. The limit is "
        f"{reference} minus 0.08, with {reference} from the tuning worlds 0-19. The standard "
        "error is that of FR1 and takes the limit as given.",
        [
            "Level",
            "FR1",
            "Standard error",
            "Median",
            "Share of worlds above the limit",
            f"{reference} (baseline)",
            "Limit",
            "FR1 minus limit",
            "R-FR1",
        ],
        rows,
        [7, 8, 10, 8, 14, 26, 8, 10, 8],
    )
    informative = {"true": "yes", "false": "no"}
    dictionary = _markdown(
        "dictionary",
        "The rule R-FR2 (run W4 of the specification) on the 8 open tasks of each cell, and the "
        "resulting mark. R-FR2 "
        "holds when FR2 is at most -0.02. A cell is marked when one of the two rules fails.",
        [
            "Cell",
            "Dictionary model",
            "Best fitted baseline",
            "FR2",
            "Tasks in which the dictionary model scores higher",
            "R-FR2",
            "R-FR1",
            "Mark `family-informative`",
        ],
        [
            [
                row["Cell"],
                row[r"Mean $\max(S_\text{dict}, 0)$"],
                row[r"$S_\text{ref}(T_\text{cell})$"],
                row["FR2"],
                row[r"Tasks with $S_\text{dict}$ above the baseline"],
                row["R-FR2 (W4)"],
                row["R-FR1 (W3)"],
                informative[row["`family_informative`"]],
            ]
            for row in marks
        ],
        [6, 11, 28, 9, 18, 8, 8, 12],
    )
    return f"{prior}\n\n{dictionary}\n"


# --- hidden --------------------------------------------------------------------------------------

TARGETS = ("Frequency", "Severity", "Pure premium")


def hidden() -> str:
    """Return the reference results on the hidden tasks, from their results page."""
    page = {name: _slice(HIDDEN_RESULTS, f"{name}$") for name in TARGETS}
    header = ["Entry", *CELLS]
    widths = [22, *[18] * len(CELLS)]
    scores = _markdown(
        "hidden-frequency",
        "Frequency Scores of the reference entries on the hidden tasks of `suite-2027.1`, as the "
        "leaderboard publishes them: mean ± standard deviation over the 12 hidden worlds of a "
        "cell, to two decimals. A Score below 0 counts as 0; (n*) is the number of worlds in "
        "which that happened.",
        header,
        [[row[name] for name in header] for row in _table(page["Frequency"], "Entry", *CELLS)],
        widths,
    )
    amounts = _markdown(
        "hidden-amounts",
        "Severity and pure premium on the same tasks, in the same form. The Score of "
        "`baseline-null` is 0 in every cell and is left out.",
        ["Target", *header],
        [
            [target.lower(), *(row[name] for name in header)]
            for target in TARGETS[1:]
            for row in _table(page[target], "Entry", *CELLS)
            if row["Entry"] != "`baseline-null`"
        ],
        [14, *widths],
    )
    gap = f"Open {MINUS} hidden"
    gaps = [(target, row) for target in TARGETS for row in _table(page[target], gap, *CELLS)]
    differences = _markdown(
        "differences",
        "Mean Score over the 8 open worlds minus mean Score over the 12 hidden worlds; a plus "
        "sign means a lower Score on the hidden worlds. In brackets the same difference in "
        "standard errors, from the two standard deviations over worlds.",
        ["Target", *header],
        [[target.lower(), row[gap], *(row[cell] for cell in CELLS)] for target, row in gaps],
        [14, *widths],
    )
    columns = ["Target", "Entry", "Cell", "Hidden", "Open", gap, "In standard errors"]
    columns.append("Range given the rounding")
    beyond = _table(
        _slice(HIDDEN_RESULTS, "Differences of more than two standard errors$"), *columns
    )
    exceptions = _markdown(
        "exceptions",
        "The differences of more than two standard errors. The last column is the range that is "
        "left when the hidden mean and the hidden standard deviation are each up to 0.005 away "
        "from the printed number.",
        columns,
        [[row[name] for name in columns] for row in beyond],
        [14, 22, 6, 14, 18, 10, 10, 16],
    )
    # In L0 to L2 the mixed model is the same model as the GLM and is counted once.
    count = len(gaps) * len(CELLS) - 3
    note = (
        f"{len(beyond)} of {count} differences are larger than two standard errors. In `L0` to "
        "`L2` `baseline-glmm` is the same model as `baseline-glm` and is counted once."
    )
    return f"{scores}\n\n{amounts}\n\n{differences}\n\n{exceptions}\n\n{note}\n"


# --- reproducibility -----------------------------------------------------------------------------

SYSTEMS = {"Linux": "ubuntu-24.04", "macOS": "macos-15", "Windows": "windows-2025"}
# Python and numpy of the hidden run of G5, from leaderboard/env/suite-2027.1.txt as it was at the
# commit of the run. They are written here because that file can get other versions later.
HIDDEN_RUN = ("814fdd4", "3.12.15", "2.5.3")


def _found(pattern: str, text: str, where: str) -> str:
    """Return the first group of ``pattern`` in ``text``, or stop."""
    match = re.search(pattern, " ".join(text.split()))
    if match is None:
        raise LookupError(f"{where} does not say {pattern!r}")
    return match.group(1)


def _runs(gate: Mapping[str, str]) -> list[str]:
    """Return the runs of a green gate of the release record as links."""
    if gate["Result"] != "green":
        raise LookupError(f"{gate['Gate']} is not green in {RECORD.name}")
    return [
        f"[{number}]({url}{number})"
        for url, number in re.findall(r"(https://\S+?/actions/runs/)(\d+)", gate["Run"])
    ]


def reproducibility() -> str:
    """Return what gates G2 and G5 and the local checks of 1.0.0 (L1 to L3) compared."""
    record = _read(RECORD)
    gates = {row["Gate"]: row for row in _table(record, "Gate", "Run", "Result")}
    local = {row["Check"]: row for row in _table(record, "Check", "Versions", "Result")}
    tagged = _found(r"Tagged commit: ([0-9a-f]{7})", record, RECORD.name)
    before = _found(r"at commit ([0-9a-f]{7}), on macOS arm64", record, RECORD.name)
    numpys = _found(r"Verified numpy releases: ([\d., ]*\d)", record, RECORD.name).split(", ")
    lowest, *middle, newest = numpys

    # What the jobs of G2 cover: the cells that the specification lists
    jobs = {row["Job"].strip("`"): row for row in _table(_source("§14.13.2"), "Job", "Cells")}
    for job in ("golden", "golden-numpy"):
        for image in SYSTEMS.values():
            _found(rf"(`{image}`)", jobs[job]["Cells"], f"spec §14.13.2, {job}")
    cells, where = jobs["golden"]["Cells"], "spec §14.13.2, golden"
    old = _found(
        rf"Python ([\d.]+) with `lowest-direct` \(numpy {re.escape(lowest)}\)", cells, where
    )
    new = _found(r"Python ([\d.]+) with `highest`", cells, where)
    between = _found(
        rf"numpy {re.escape(', '.join(middle))}, Python ([\d.]+)",
        jobs["golden-numpy"]["Cells"],
        "spec §14.13.2, golden-numpy",
    )
    page = _read(ACCEPTANCE_PAGE)
    done = "48 open tasks on three systems and 72 hidden tasks, (0 mismatches)"
    clean = _found(done, page, ACCEPTANCE_PAGE.name)
    commit, *pinned = HIDDEN_RUN
    if commit != tagged:
        raise LookupError(f"HIDDEN_RUN is of {commit}, but {RECORD.name} is of {tagged}")

    snapshots = "every golden snapshot and the frozen digests of version 1"
    columns = "tasks of `suite-2027.1` built again; the digest of every column against the manifest"
    (golden,), (opened, hidden_run) = _runs(gates["G2"]), _runs(gates["G5"])
    three, ends = ", ".join(SYSTEMS), [f"{old}, {new}", f"{lowest}, {newest}"]
    rows = [
        ["G2", three, old, f"{lowest} (lowest)", snapshots, "green"],
        ["G2", three, between, ", ".join(middle), snapshots, "green"],
        ["G2", three, new, f"{newest} (newest)", snapshots, "green"],
        ["G5", three, *ends, f"the 48 open {columns}", f"green, {clean}"],
        ["G5", "Linux", *pinned, f"the 72 hidden {columns}", f"green, {clean}"],
    ]
    compared = {
        "L1": ("macOS on arm64", "the whole fast suite"),
        "L2": ("macOS on arm64", "the frozen-data tests"),
        "L3": ("macOS, x86-64 build under emulation", "the frozen-data tests"),
    }
    for number, (check, (system, tests)) in enumerate(compared.items(), start=1):
        what = _found(rf"\| X8 \| ({tests}) [^|]*\({check}\)", page, ACCEPTANCE_PAGE.name)
        versions = local[check]["Versions"]
        python = _found(r"Python ([\d.]+)", versions, f"{RECORD.name}, {check}")
        numpy = _found(r"numpy ([\d.]+(?:, [\d.]+)*(?: and [\d.]+)?)", versions, RECORD.name)
        if ("x86-64" in versions) != ("x86-64" in system):
            raise LookupError(f"{RECORD.name}, {check}: another processor than in the table")
        numpy = numpy.replace(" and ", ", ")
        # The paper does not use the names L1 to L3, which are also names of cells.
        rows.append([f"local {number}", system, python, numpy, what, local[check]["Result"]])
    images = ", ".join(f"`{image}`" for image in SYSTEMS.values())
    table = _markdown(
        "platforms",
        "Where the data of insbench 1.0.0 were generated again and compared. G2 and G5 are gates "
        f"of the release: runs of GitHub Actions on the tagged commit `{tagged}`, on the machines "
        f"{images}. The three local checks were made before the release, on commit `{before}`; "
        "they do not stand in for a gate.",
        ["Check", "System", "Python", "numpy", "What was compared", "Result"],
        rows,
        [8, 17, 10, 13, 34, 18],
    )
    note = (
        f"The runs: {golden} for G2, {opened} for the open tasks of G5 and {hidden_run} for the "
        "hidden ones."
    )
    return f"{table}\n\n{note}\n"


# --- Command line ----------------------------------------------------------------------------

TABLES: Mapping[str, Callable[[], str]] = {
    "levels": levels,
    "acceptance": acceptance,
    "base_open": base_open,
    "family_risk": family_risk,
    "hidden": hidden,
    "reproducibility": reproducibility,
    "knobs": knobs,
    "card": card,
}


def _typeset(text: str) -> str:
    """Write a negative number with a minus sign; a range such as 0-19 keeps its hyphen."""
    return re.sub(r"(?<![\w-])-(?=\d)", MINUS, text)


def fill_block(paper: str, name: str, content: str) -> str:
    """Return ``paper`` with the body of the table block ``name`` replaced by ``content``."""
    start, end = rf"<!-- table: {name} \|[^>]*-->\n", rf"<!-- end table: {name} -->"
    block = re.compile(rf"({start}).*?({end})", re.DOTALL)
    filled, count = block.subn(lambda m: f"{m[1]}\n{content.strip()}\n\n{m[2]}", paper)
    if count != 1:
        raise LookupError(f"paper.md has {count} blocks {name!r}, expected one")
    return filled


def main(argv: Sequence[str] | None = None) -> int:
    """Write the tables and, without ``--out``, fill the blocks of ``paper.md``."""
    parser = argparse.ArgumentParser(description="Write the generated tables of the preprint.")
    parser.add_argument("--out", type=Path, help="write the tables here and leave paper.md alone")
    out = parser.parse_args(argv).out
    contents = {name: _typeset(make()) for name, make in TABLES.items()}
    directory = PAPER_DIR / "tables" if out is None else out
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in contents.items():
        (directory / f"{name}.md").write_text(content, encoding="utf-8", newline="\n")
    if out is None:
        paper = _read(PAPER)
        for name, content in contents.items():
            paper = fill_block(paper, name, content)
        PAPER.write_text(paper, encoding="utf-8", newline="\n")
    print(f"wrote {', '.join(contents)} to {directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
