# Generated tables of the draft preprint

One Markdown file per table block of `../paper.md`, named `<name>.md` after the block `<!-- table:
<name> | producer: ... -->`. A file here is written by a script, never by hand; when it appears,
the block of `paper.md` is replaced by its content, and `tests/test_paper.py` checks that the two
agree. Numbers quoted in the prose from a table carry `src="table:<name>"`. The charts of
`../figures/` are drawn from these files.

`python -B docs/paper/make_tables.py`, run from the root of the repository, writes `levels.md`,
`acceptance.md`, `base_open.md`, `family_risk.md`, `hidden.md`, `reproducibility.md`, `knobs.md` and
`card.md` and fills their blocks.
