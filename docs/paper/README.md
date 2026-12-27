# Draft preprint (DRAFT, not published)

This directory holds the draft preprint on the methodology of insbench (decision D-180). It is a
working draft: the title is a working title, the authors are a placeholder, and whether, when and
where the text is published, and under which names, is the owner's decision (runbook step 26,
checklist item X14 of spec §14.14). Nothing here is to be posted, uploaded or announced by an
agent.

## Files

| File | Content |
| --- | --- |
| `paper.md` | the paper with its four appendices: pandoc Markdown with a YAML metadata block, citations as `[@key]`, mathematics as `$...$` |
| `references.bib` | the bibliography; only entries whose source was opened and checked |
| `make_tables.py` | the script that writes the tables of the next row and puts them into `paper.md` |
| `tables/` | generated tables, one Markdown file per table block of `paper.md`: `levels`, `acceptance`, `base_open`, `family_risk`, `hidden`, `reproducibility`, `knobs`, `card` |
| `make_figures.py` | the script that draws the figures of the next row from the tables |
| `figures/` | generated figures, one SVG file each: `path`, `ceilings`, `family_prior`, `hidden_scores` |

## Tables

From the root of the repository, with insbench installed:

```bash
python -B docs/paper/make_tables.py             # write tables/*.md and fill their blocks in paper.md
python -B docs/paper/make_tables.py --out DIR   # write the eight files to DIR only
```

The script needs the standard library and insbench. It measures nothing and builds no world, and two
runs give the same bytes. `-B` keeps byte code out of this directory.

| Table | Read from |
| --- | --- |
| `levels` | `insbench.list_levels()`; the meaning of each knob is text of the script |
| `acceptance` | the results of spec §9, §10.10, §12.12 and §13.12 and of D-179. The rows are text of the script; it stops when a number of a row is not in the sources that the row names |
| `base_open` | `docs/results/suite-2027.1-open.md` |
| `family_risk` | spec §14.3.7 and D-228 |
| `hidden` | `docs/results/suite-2027.1-hidden.md`, which copies the seven reference rows of the leaderboard from the commit of the ledger that it names |
| `reproducibility` | the release record `docs/release-records/1.0.0.md` (gates G2 and G5, checks L1 to L3), `docs/acceptance.md` (X8 and X11) and the jobs of spec §14.13.2. The wording is text of the script; it stops when a source says something else. The versions of the hidden run are written in the script too, because the lock file of the scoring environment can change after the run. The local checks L1 to L3 are called "local 1" to "local 3" in the paper, because `L1` to `L3` are cells of the suite there |
| `knobs` | the package: names and defaults from `insbench.list_levels()`, the meaning from the docstring of `insbench.config.Knobs`, the accepted values from the message with which the package refuses another one |
| `card` | the keys of `insbench.Card`; what each of them holds is text of the script, which stops when the card has other keys |

When one of these documents changes, run the script again and read the prose around the table: the
script does not update sentences. The two tables of the wider family are written by hand in
`paper.md`, with a span on every number; the tests compare each of their cells with spec §14.3.7 and
D-229.

## Figures

After the tables, from the root of the repository:

```bash
python -B docs/paper/make_figures.py             # write figures/*.svg
python -B docs/paper/make_figures.py --out DIR   # write the four files to DIR only
```

The script needs the standard library only. It reads the generated tables, holds no number of its own
and gives the same bytes in every run.

| Figure | Shows | Read from |
| --- | --- | --- |
| `path` | the path from a world to a Score, a schematic without numbers | spec §2, §8 and §14.5; its words are text of the script |
| `ceilings` | the mean class ceilings of each cell on the open worlds | `tables/base_open.md` |
| `family_prior` | FR1 of each level against the limit of the rule R-FR1 | `tables/family_risk.md` |
| `hidden_scores` | the frequency Scores of the reference entries, hidden beside open, with their spread | `tables/hidden.md`, `tables/base_open.md` |

To look at a figure, open the SVG file in a browser. After a change of a drawing look at the result:
the tests find labels that overlap or leave the canvas only by an estimate of their width.

## Build

The HTML preview needs pandoc 3 and nothing else. From this directory:

```bash
pandoc paper.md --citeproc --number-sections -s --mathml -o paper.html           # HTML preview
pandoc paper.md --citeproc --number-sections --pdf-engine=xelatex -o paper.pdf   # PDF
pandoc paper.md --citeproc --number-sections -s -o paper.tex                     # LaTeX source
```

- **HTML.** Keep `paper.html` in this directory, because it loads the files of `figures/`. To pass it
  on as one file, add `--embed-resources --quiet`; without `--quiet` pandoc warns about the `src` of
  every number, which is no file. With this option pandoc also marks every such number as an image
  (`role="img"`), so a screen reader may not read it out. Remove these marks before you pass the file
  on: `perl -pi -e 's/<span role="img" class="(measured|fixed)"/<span class="$1"/g' paper.html`.
- **PDF.** The simplest way is to open `paper.html` in a browser and to print it to a PDF file. The
  style in the metadata block makes the cells of the tables small enough that no column is cut off.
  After a change of a wide table (`levels`, `family_risk`) look at it in the printed file. The
  command above gives the layout of LaTeX; the metadata block sets its margins and the smaller type of
  its tables. It needs a TeX distribution with XeLaTeX and the program
  `rsvg-convert`, which turns the SVG files into PDF (on macOS `brew install librsvg`). Without
  `rsvg-convert` it stops with "Package svg Error".
- **LaTeX source.** `paper.tex` loads the figures with the package `svg`, which needs Inkscape and
  the option `--shell-escape`. A venue that takes no SVG gets the figures as PDF, made with
  `rsvg-convert -f pdf`.
- **Numbers of figures and tables.** LaTeX numbers them itself. In HTML a style in the metadata block
  of `paper.md` does it. Both count captions, so every table needs one.

Build outputs are not committed. The tests (`tests/test_paper.py`, in the fast suite) do not need
pandoc: they read `paper.md` and `references.bib` as text.

## Rules, each checked by `tests/test_paper.py`

1. **Citations.** Every key cited in `paper.md` is an entry of `references.bib`, and every entry is
   cited. Every entry has the field `verified = {YYYY-MM-DD: <what was read and what it
   confirmed>}`. The field is a custom one, not `note`, so that the record of the check is never
   printed in the rendered bibliography (BibTeX styles such as plain print `note`; every style
   ignores an unknown field). What the text says about a source must not go beyond this field. A
   source that was not opened and checked does not enter; an idea that needs it goes to the open
   points of the package report instead.
2. **Numbers.** Every decimal number, number in scientific notation, percentage and count of the
   form "n of m" in the prose (outside code and comments) sits in a span that names its source:
   - `[0.331]{.measured src="decisions:D-179"}` for a measurement;
   - `[0.08]{.fixed src="spec:9"}` for a constant or threshold of the specification.

   `src` is `spec:<section number>` (a section of `docs/spec.md`), `decisions:<D-nnn>` (an entry
   of `docs/decisions.md`) or `table:<name>` (the generated file `tables/<name>.md`). The test
   requires the span text to appear verbatim in that source. Integers such as world ranges and
   sizes fixed by the design need no span. A sign does not hide a number (`-0.02` needs a span).
   A reader of the HTML or the PDF does not see the spans; the notice at the start says so.
   A span only shows that its number occurs in the source. For the abstract, the tables of the wider
   family and every paragraph that quotes a generated table, the tests also look up the cell that the
   sentence names. A new paragraph with such a number needs an entry in
   `test_paragraphs_quote_the_cells_that_they_name`.
   The body of a table block whose generated file exists is not checked for spans: its numbers
   are those of the generated file, which rule 3 compares with the block.
3. **Tables.** Every generated table is a block

   ```text
   <!-- table: <name> | producer: <package> | source: <where the numbers come from> -->
   <the content of tables/<name>.md>
   <!-- end table: <name> -->
   ```

   Every table, generated or not, has a caption and stands in a division with an identifier,
   `::: {#tbl-<label>}`, because pandoc gives a pipe table no identifier of its own. The text refers
   to every table with a link that carries its number, `[Table 7](#tbl-prior)`, and never by its
   position.

   The block must hold exactly the content of the file. The eight blocks `levels`, `acceptance`,
   `base_open`, `family_risk`, `hidden`, `reproducibility`, `knobs` and `card` are required, and no
   table may be pending. `make_tables.py` must reproduce the eight files byte for byte, and their
   numbers must occur in the documents that they name. The differences on the page of the hidden
   results are computed again from the means and standard deviations of the two results pages. The
   systems and versions of `reproducibility` are compared with the workflows, its results and runs
   with the release record.
   For `knobs` a test gives the package the limits and values just outside them. For `card` a test
   builds a small task of level 4 and looks up every key that the table names.
4. **Figures.** Every figure of `paper.md` is written as

   ```text
   <!-- figure: <name> | source: <where the numbers come from> -->
   ![<caption>](figures/<name>.svg){#fig-<name> alt="<alternative text>"}
   ```

   with a hyphen for each `_` of the name in the identifier. `make_figures.py` must reproduce the
   files byte for byte. The tests read the position of every mark and compare it with the results
   pages and spec §14.3.7.
   - The text refers to the figure before it comes, with a link that carries its number,
     `[Figure 2](#fig-ceilings)`.
   - The caption says what is shown and what a bar or a whisker means. A spread over worlds is not a
     standard error, and the caption says which of the two is drawn. A number in a caption needs a
     span, like any number of the prose.
   - The alternative text says in words what a reader sees. It holds no decimal number.
   - A figure works in a black and white print: a series is told from another by the shape or the
     lightness of its marks and never by the hue alone. All labels have one size, at least 8 pt in the
     text column of LaTeX.
5. **Sections.** Every section and subsection has an identifier (`## Family risk {#marks}`), and a
   reference to it is a link that carries its number, `[Section 9.2](#marks)`. The number must be
   that of the section. Section 9 is long, so a reference names its part.
   An appendix has a letter in its title and a hyphen in its attributes, `# Appendix C. The card
   {#card -}`, so pandoc gives it no number. A reference is `[Appendix C](#card)`, and the text
   refers to every appendix. The appendices stand after the references.
6. **Claims.** `MUST_NOT_CLAIM` in `tests/test_paper.py` lists statements that no Markdown file and
   no figure of this directory may make, each with its reason and with a sentence the pattern must
   catch and one it must let pass. Extend the list rather than weakening a pattern. When the reason
   of a rule lapses, a rule for what would be wrong now takes its place: so `leaderboard-closed` and
   the two `hidden-` rules came in when the leaderboard opened (D-247), and `gates-not-run` and
   `reproducible-everywhere` when the runs of the release commit were quoted (D-250). `not-released`,
   `later-release` and `preprint-published` stand in the place of two rules from before the release
   of insbench 1.0.0. `later-release` names the newest release and moves on with every release
   (D-251). The last five rules of the list
   hold statements of an earlier draft that a review found to be wrong (D-250).
7. **Symbols.** A symbol has one meaning in the whole text. Appendix A lists every symbol of the
   formulas with the section where it comes first, every short name such as FR1 or L3.1, also those
   of the appendices, and the classes behind the entries. A new symbol or name needs a row there.
8. **Abstract.** It can be read without the text and has at most 1920 characters, the limit of
   arXiv.
9. **Addresses.** Section 13 names the repository, the package, the files of the suite, the site and
   the leaderboard; the notice at the start names the repository.
10. **Authors.** The metadata block keeps the single author line of the placeholder until the owner
    sets the authors; no e-mail address appears in this directory.

## What is still a placeholder

Only what the owner has to decide:

- the title, which is a working title;
- the authors;
- the date line, and with it whether, when and where the text is published.

## Where this directory is excluded

The draft must not be published by accident: it belongs neither on the documentation site nor in
the source distribution. `mkdocs.yml` lists `paper/` under `exclude_docs`, and `pyproject.toml`
excludes `docs/paper` from the sdist (check D5 of `tools/release_check.py`); `tests/test_paper.py`
checks both settings. The sdist ships the tests without this directory, so the paper tests skip
themselves outside a checkout of the repository.
