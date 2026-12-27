"""Draw the figures of the draft preprint as SVG files (D-250).

Usage, from the root of the repository, after ``make_tables.py``::

    python docs/paper/make_figures.py             # figures/*.svg
    python docs/paper/make_figures.py --out DIR   # the four figures into DIR

Four figures are written: ``path``, a schematic of the way from a world to a Score, and three
charts, whose numbers are read from the generated tables ``tables/base_open.md``,
``tables/family_risk.md`` and ``tables/hidden.md``. Nothing is measured and no number is typed in
this script. It needs the standard library only, and two runs give the same bytes;
``tests/test_paper.py`` compares them with the committed files and reads the numbers back from
the positions of the marks.

The figures must work in black and white print and for colour-blind readers. So a series is told
from another by the shape or the lightness of its marks, never by the hue alone, and all text is
at least ``TEXT`` units high on a canvas that is ``WIDTH`` units wide.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from html import escape
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
TABLES = PAPER_DIR / "tables"

WIDTH = 640  # units of every canvas; the figure is as wide as the text column
TEXT = 15  # font size; about 8 pt in a column of 345 pt, the LaTeX article class at 10 pt
FONT = "Helvetica, Arial, 'Liberation Sans', sans-serif"

INK, SOFT, GRID, PAPER = "#191919", "#555555", "#d9d9d9", "#ffffff"
DARK, MIDDLE, PALE = "#0f4a96", "#6aabf1", "#ececec"

CELLS = ("L0", "L1", "L2", "L3", "L4", "L4T")
CELL_NAMES = {
    "L0": "glm",
    "L1": "smooth",
    "L2": "interactions",
    "L3": "geography",
    "L4": "real_life",
    "L4T": "out of time",
}
ENTRIES = (
    "baseline-glm",
    "baseline-gam",
    "baseline-lightgbm",
    "baseline-glmm",
    "family-prior",
    "family-dictionary",
)

# --- Reading the tables ----------------------------------------------------------------------


def _table(name: str, *header: str) -> dict[str, dict[str, str]]:
    """Return the first table of ``tables/<name>.md`` with the columns ``header``, by first cell.

    Code marks and emphasis are dropped, and a minus sign is written as a hyphen.
    """
    text = (TABLES / f"{name}.md").read_text(encoding="utf-8").replace("\N{MINUS SIGN}", "-")
    for block in re.findall(r"(?:^\|.*\n)+", text, re.M):
        names, _, *rows = (
            [cell.strip().strip("`*") for cell in line.strip("|").split("|")]
            for line in block.splitlines()
        )
        if set(header) <= set(names):
            return {row[0]: dict(zip(names, row, strict=True)) for row in rows}
    raise LookupError(f"tables/{name}.md has no table with the columns {header}")


def _mean_and_spread(cell: str) -> tuple[str, str]:
    """Split ``0.78 ± 0.08 (1*)`` into the mean and the standard deviation, as written."""
    match = re.fullmatch(r"(\d\.\d+) ± (\d\.\d+)(?: \(\d+\*\))?", cell)
    if match is None:
        raise ValueError(f"not a mean with a standard deviation: {cell!r}")
    return match[1], match[2]


# --- Drawing ---------------------------------------------------------------------------------


def _n(value: float) -> str:
    """Write a coordinate with at most two decimals."""
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _text(
    x: float, y: float, text: str, *, anchor: str = "start", bold: bool = False, fill: str = INK
) -> str:
    weight = ' font-weight="bold"' if bold else ""
    return (
        f'<text x="{_n(x)}" y="{_n(y)}" text-anchor="{anchor}"{weight} fill="{fill}">'
        f"{escape(text, quote=False)}</text>"
    )


def _line(
    x1: float, y1: float, x2: float, y2: float, *, stroke: str = INK, width: float = 1
) -> str:
    return (
        f'<line x1="{_n(x1)}" y1="{_n(y1)}" x2="{_n(x2)}" y2="{_n(y2)}" '
        f'stroke="{stroke}" stroke-width="{_n(width)}"/>'
    )


def _rect(
    x: float, y: float, width: float, height: float, *, fill: str, stroke: str = "none"
) -> str:
    return (
        f'<rect x="{_n(x)}" y="{_n(y)}" width="{_n(width)}" height="{_n(height)}" '
        f'fill="{fill}" stroke="{stroke}"/>'
    )


def _dot(x: float, y: float, r: float) -> str:
    """Draw a filled circle; a thin white ring parts it from what lies below."""
    return (
        f'<circle cx="{_n(x)}" cy="{_n(y)}" r="{_n(r)}" fill="{DARK}" stroke="{PAPER}" '
        'stroke-width="1"/>'
    )


def _diamond(x: float, y: float, r: float = 5) -> str:
    """Draw a hollow diamond."""
    points = f"{_n(x - r)},{_n(y)} {_n(x)},{_n(y - r)} {_n(x + r)},{_n(y)} {_n(x)},{_n(y + r)}"
    return f'<polygon points="{points}" fill="{PAPER}" stroke="{INK}" stroke-width="1.3"/>'


def _group(title: str, *parts: str) -> str:
    """Group the marks of one item; the title names it with its numbers as the source has them."""
    return "\n".join(["<g>", f"<title>{escape(title, quote=False)}</title>", *parts, "</g>"])


def _svg(name: str, title: str, description: str, height: int, body: Sequence[str]) -> str:
    """Return the whole file."""
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
            f'viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="{name}-title '
            f'{name}-desc" font-family="{FONT}" font-size="{TEXT}">',
            f'<title id="{name}-title">{escape(title, quote=False)}</title>',
            f'<desc id="{name}-desc">{escape(description, quote=False)} Written by '
            "docs/paper/make_figures.py; do not edit.</desc>",
            _rect(0, 0, WIDTH, height, fill=PAPER),
            *body,
            "</svg>",
            "",
        ]
    )


class _Scale:
    """A linear axis from ``low`` at ``left`` to ``high`` at ``right``."""

    def __init__(self, low: float, high: float, left: float, right: float) -> None:
        self.low, self.high, self.left, self.right = low, high, left, right

    def __call__(self, value: float) -> float:
        share = (value - self.low) / (self.high - self.low)
        return self.left + share * (self.right - self.left)

    def grid(self, ticks: Sequence[str], top: float, bottom: float) -> list[str]:
        """Draw a line per tick from ``top`` to ``bottom`` and its label below."""
        parts = []
        for tick in ticks:
            x = self(float(tick))
            parts.append(_line(x, top, x, bottom, stroke=GRID))
            parts.append(_text(x, bottom + 17, tick, anchor="middle", fill=SOFT))
        return parts


# --- path ------------------------------------------------------------------------------------

BOX_WIDTH, BOX_HEIGHT = 188, 78
COLUMNS, ROWS = (8, 226, 444), (8, 122, 236, 350)


def _box(column: int, row: int, lines: Sequence[str], *, fill: str, ink: str = INK) -> list[str]:
    x, y = COLUMNS[column], ROWS[row]
    parts = [_rect(x + 0.5, y + 0.5, BOX_WIDTH - 1, BOX_HEIGHT - 1, fill=fill, stroke=INK)]
    for index, line in enumerate(lines):
        middle = x + BOX_WIDTH / 2
        parts.append(
            _text(middle, y + 23 + 20 * index, line, anchor="middle", bold=index == 0, fill=ink)
        )
    return parts


def _arrow(*points: tuple[float, float]) -> str:
    """Draw a line through ``points`` with a head at the last one."""
    (x0, y0), (x1, y1) = points[-2:]
    dx, dy = (x1 > x0) - (x1 < x0), (y1 > y0) - (y1 < y0)
    base = (x1 - 9 * dx, y1 - 9 * dy)
    line = " ".join(f"{_n(x)},{_n(y)}" for x, y in (*points[:-1], base))
    head = (
        f"{_n(x1)},{_n(y1)} {_n(base[0] - 5 * dy)},{_n(base[1] - 5 * dx)} "
        f"{_n(base[0] + 5 * dy)},{_n(base[1] + 5 * dx)}"
    )
    return (
        f'<polyline points="{line}" fill="none" stroke="{INK}" stroke-width="1.5"/>\n'
        f'<polygon points="{head}" fill="{INK}"/>'
    )


def path() -> str:
    """Return the schematic of the way from a world to a Score."""
    left, middle, right = COLUMNS
    half, tall = BOX_WIDTH / 2, BOX_HEIGHT / 2
    first, second, third, fourth = ROWS
    body = [
        *_box(0, 0, ("World", "level and dgp_seed:", "the true functions"), fill=PALE),
        *_box(1, 0, ("Portfolio", "seed: policies with", "features and exposure"), fill=PALE),
        *_box(2, 0, ("Truth", "frequency and severity", "of every policy"), fill=PALE),
        *_box(1, 1, ("Records", "claims drawn at random;", "at level 4 also defects"), fill=PALE),
        *_box(0, 2, ("Training part", "policies", "with their claims"), fill=PAPER),
        *_box(1, 2, ("Test part", "policies", "without their claims"), fill=PAPER),
        *_box(0, 3, ("Model", "fitted on", "the training part"), fill=PAPER),
        *_box(1, 3, ("Prediction", "for every policy", "of the test part"), fill=PAPER),
        *_box(2, 3, ("Score", "1 is the truth, 0 is", "the best constant"), fill=DARK, ink=PAPER),
        _arrow((left + BOX_WIDTH, first + tall), (middle, first + tall)),
        _arrow((middle + BOX_WIDTH, first + tall), (right, first + tall)),
        _arrow((middle + half, first + BOX_HEIGHT), (middle + half, second)),
        _arrow(
            (right + 36, first + BOX_HEIGHT),
            (right + 36, second + tall),
            (middle + BOX_WIDTH, second + tall),
        ),
        _arrow((middle, second + tall), (left + half, second + tall), (left + half, third)),
        _arrow((middle + half, second + BOX_HEIGHT), (middle + half, third)),
        _arrow((left + half, third + BOX_HEIGHT), (left + half, fourth)),
        _arrow((middle + half, third + BOX_HEIGHT), (middle + half, fourth)),
        _arrow((left + BOX_WIDTH, fourth + tall), (middle, fourth + tall)),
        _arrow((middle + BOX_WIDTH, fourth + tall), (right, fourth + tall)),
        _arrow((right + 160, first + BOX_HEIGHT), (right + 160, fourth)),
    ]
    for index, line in enumerate(("The Score uses", "the truth, not", "the test claims.")):
        body.append(_text(right + 148, third + 14 + 20 * index, line, anchor="end", fill=SOFT))
    keys = (
        (PALE, "Generator: for a hidden task the seeds, truth and test claims stay secret"),
        (PAPER, "Participant: the two published parts, the model and the prediction"),
        (DARK, "Scoring: the leaderboard shows means over the worlds of a cell"),
    )
    for index, (fill, label) in enumerate(keys):
        y = fourth + BOX_HEIGHT + 22 + 24 * index
        body.append(_rect(left + 0.5, y + 0.5, 22, 14, fill=fill, stroke=INK))
        body.append(_text(left + 32, y + 13, label))
    return _svg(
        "path",
        "The path from a world to a Score",
        "A schematic without numbers. The words are those of docs/spec.md, sections 2, 8 and 14.5.",
        fourth + BOX_HEIGHT + 22 + 24 * len(keys),
        body,
    )


# --- ceilings --------------------------------------------------------------------------------

HATCH = (
    '<defs><pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" '
    f'patternTransform="rotate(45)"><rect width="7" height="7" fill="{PALE}"/>'
    f'<line x1="0" y1="0" x2="0" y2="7" stroke="{SOFT}" stroke-width="1.4"/></pattern></defs>'
)


def ceilings() -> str:
    """Return the mean class ceilings of the open worlds, one bar per cell."""
    table = _table("base_open", "Entry", *CELLS)
    left, right, top, pitch, thick = 150, 500, 56, 34, 20
    bottom = top + pitch * len(CELLS)
    scale = _Scale(0, 1, left, right)
    columns = (566, WIDTH - 4)
    body = [HATCH, *scale.grid(("0", "0.2", "0.4", "0.6", "0.8", "1"), top, bottom)]
    keys = (
        (DARK, "linear class"),
        (MIDDLE, "added by the additive class"),
        ("url(#hatch)", "outside both classes"),
    )
    for x, (fill, label) in zip((4, 132, 362), keys, strict=True):
        body += [_rect(x, 8, 22, 14, fill=fill), _text(x + 29, 21, label)]
    body.append(_text(columns[1], 21, "Ceiling", anchor="end", bold=True))
    body += [
        _text(x, top - 12, label, anchor="end", fill=SOFT)
        for x, label in zip(columns, ("linear", "additive"), strict=True)
    ]
    for index, cell in enumerate(CELLS):
        linear, additive = (
            _mean_and_spread(table[f"{name} ceiling"][cell])[0] for name in ("linear", "additive")
        )
        y = top + pitch * index + (pitch - thick) / 2
        ends = [scale(value) for value in (0, float(linear), float(additive), 1)]
        fills = [fill for fill, _ in keys]
        bars = [
            _rect(start + (2 if part else 0), y, end - start - (2 if part else 0), thick, fill=fill)
            for part, (start, end, fill) in enumerate(zip(ends, ends[1:], fills, strict=False))
            if end - start > 2
        ]
        body.append(_text(4, y + 15, cell, bold=True))
        body.append(_text(44, y + 15, CELL_NAMES[cell]))
        body.append(_group(f"{cell}: linear ceiling {linear}, additive ceiling {additive}", *bars))
        body += [
            _text(x, y + 15, f"{float(value):.2f}", anchor="end")
            for x, value in zip(columns, (linear, additive), strict=True)
        ]
    body.append(
        _text(
            (left + right) / 2, bottom + 40, "Score (0: best constant, 1: truth)", anchor="middle"
        )
    )
    return _svg(
        "ceilings",
        "Class ceilings of the frequency Score by cell",
        "Means over the 8 open worlds of each cell, from docs/paper/tables/base_open.md.",
        bottom + 50,
        body,
    )


# --- family_prior ----------------------------------------------------------------------------


def family_prior() -> str:
    """Return the family prior FR1 of each level against its limit and the best baseline."""
    table = _table("family_risk", "Level", "FR1", "Limit", "R-FR1")
    left, right, top, pitch = 150, 540, 74, 42
    bottom = top + pitch * len(table)
    scale = _Scale(0.55, 1, left, right)
    body = [
        _dot(12, 16, 6),
        _text(26, 21, "FR1, the prior without data"),
        _rect(262, 8, 40, 16, fill=GRID),
        _line(262, 5, 262, 27, width=2.5),
        _text(314, 21, "limit, and the margin up to the best"),
        _diamond(302, 16),
        _text(314, 41, "fitted baseline"),
        _text(WIDTH - 4, top - 10, "Rule", anchor="end", bold=True),
        *scale.grid(("0.6", "0.7", "0.8", "0.9", "1"), top, bottom),
    ]
    reference = r"$S_\text{ref}$ (baseline)"
    for index, (level, row) in enumerate(table.items()):
        y = top + pitch * (index + 0.5)
        best = row[reference].split()[0]
        low, high = scale(float(row["Limit"])), scale(float(best))
        title = (
            f"Level {level}: FR1 {row['FR1']}, limit {row['Limit']}, best fitted baseline {best}"
        )
        # A level, not a cell: FR1 rests on other worlds, the true total and clean features.
        body.append(_text(4, y + 5, f"Level {level}", bold=True))
        body.append(_text(64, y + 5, CELL_NAMES[f"L{level}"]))
        body.append(
            _group(
                title,
                _rect(low, y - 8, high - low, 16, fill=GRID),
                _line(low, y - 13, low, y + 13, width=2.5),
                _diamond(high, y),
                _dot(scale(float(row["FR1"])), y, 6),
            )
        )
        body.append(_text(WIDTH - 4, y + 5, row["R-FR1"], anchor="end"))
    body.append(
        _text(
            (left + right) / 2, bottom + 40, "Score (0: best constant, 1: truth)", anchor="middle"
        )
    )
    return _svg(
        "family_prior",
        "The family prior against the limit of the rule R-FR1",
        "FR1 over 1000 family worlds per level, from docs/paper/tables/family_risk.md.",
        bottom + 50,
        body,
    )


# --- hidden_scores ---------------------------------------------------------------------------


def _estimate(scale: _Scale, y: float, mean: str, spread: str, *, hidden: bool) -> list[str]:
    """Draw a mean with a whisker of one standard deviation to each side."""
    low, high = (scale(float(mean) + sign * float(spread)) for sign in (-1, 1))
    x = scale(float(mean))
    if hidden:
        return [_dot(x, y, 4), _line(low, y, high, y, stroke=DARK, width=2.5)]
    return [_line(low, y, high, y, width=1.2), _diamond(x, y, 4.5)]


def hidden_scores() -> str:
    """Return the hidden and the open frequency Scores of the reference rows, a panel per cell."""
    tables = {"hidden": _table("hidden", "Entry", *CELLS), "open": _table("base_open", *CELLS)}
    first, plot, gap, pitch = 140, 152, 18, 31
    height = pitch * len(ENTRIES)
    body = [
        *(_dot(20, 15, 4), _line(4, 15, 36, 15, stroke=DARK, width=2.5)),
        _text(44, 20, "12 hidden worlds"),
        *(_line(184, 15, 216, 15, width=1.2), _diamond(200, 15, 4.5)),
        _text(224, 20, "8 open worlds"),
        _text(WIDTH - 4, 20, "whisker: ± one standard deviation", anchor="end", fill=SOFT),
    ]
    for index, cell in enumerate(CELLS):
        left = first + (plot + gap) * (index % 3)
        top = 66 + (height + 66) * (index // 3)
        scale = _Scale(-0.05, 1.05, left, left + plot)
        body.append(f'<g id="panel-{cell}">')
        body.append(_text(left, top - 10, cell, bold=True))
        body.append(_text(left + (32 if cell != "L4T" else 40), top - 10, CELL_NAMES[cell]))
        body += scale.grid(("0", "0.5", "1"), top, top + height)
        for row, entry in enumerate(ENTRIES):
            y = top + pitch * (row + 0.5)
            if index % 3 == 0:
                body.append(_text(4, y + 5, entry))
            for part, offset in (("hidden", -6), ("open", 6)):
                mean, spread = _mean_and_spread(tables[part][entry][cell])
                marks = _estimate(scale, y + offset, mean, spread, hidden=part == "hidden")
                body.append(_group(f"{entry}, {cell}, {part}: {mean} ± {spread}", *marks))
        body.append("</g>")
    bottom = 66 + 2 * height + 66
    body.append(
        _text(
            first + 1.5 * plot + gap,
            bottom + 40,
            "Frequency Score (0: best constant, 1: truth)",
            anchor="middle",
        )
    )
    return _svg(
        "hidden_scores",
        "Frequency Scores of the reference entries on the hidden and the open worlds",
        "From docs/paper/tables/hidden.md and docs/paper/tables/base_open.md. The entry "
        "baseline-null has 0 everywhere and is left out.",
        bottom + 50,
        body,
    )


# --- Command line ----------------------------------------------------------------------------

FIGURES: Mapping[str, Callable[[], str]] = {
    "path": path,
    "ceilings": ceilings,
    "family_prior": family_prior,
    "hidden_scores": hidden_scores,
}


def main(argv: Sequence[str] | None = None) -> int:
    """Write the figures."""
    parser = argparse.ArgumentParser(description="Draw the figures of the preprint.")
    parser.add_argument("--out", type=Path, default=PAPER_DIR / "figures", help="the directory")
    out = parser.parse_args(argv).out
    out.mkdir(parents=True, exist_ok=True)
    for name, draw in FIGURES.items():
        (out / f"{name}.svg").write_text(draw(), encoding="utf-8", newline="\n")
    print(f"wrote {', '.join(FIGURES)} to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
