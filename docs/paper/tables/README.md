# Generated tables of the draft preprint

One Markdown file per table block of `../paper.md`, named `<name>.md` after the block `<!-- table:
<name> | producer: ... -->`. A file here is written by a script, never by hand; when it appears,
the block of `paper.md` is replaced by its content, and `tests/test_paper.py` checks that the two
agree. Numbers quoted in the prose from a table carry `src="table:<name>"`.

`python -B docs/paper/make_tables.py`, run from the root of the repository, writes `levels.md`,
`acceptance.md`, `base_open.md` and `family_risk.md` and fills their blocks. `hidden` and
`reproducibility` have no file yet: the runs that they wait for have not taken place.
