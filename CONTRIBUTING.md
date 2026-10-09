# Contributing to insbench

Requirements live in [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md); the
mathematics in [docs/spec.md](docs/spec.md); decisions and their reasons in
[docs/decisions.md](docs/decisions.md).

## Workflow

- One roadmap task = one branch = one pull request with green CI.
- Every pull request updates `CHANGELOG.md`. A change that alters generated
  data for the same inputs goes under "Data changes".
- A decision the overview leaves open goes into `docs/decisions.md`
  (date · decision · alternatives considered · rationale).
- Changes to a hard invariant, the license, the name, core dependencies, or
  (after 0.1) the public API need the owner's approval.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.11+
pip install -e ".[dev]"
```

## Checks (all run in CI)

```bash
ruff check . && ruff format --check .
mypy                       # strict, package only
pytest --cov               # fast suite, coverage of the package must stay >= 90 %
pytest --runslow           # also statistical tests (nightly CI, before releases)
```

Set `HYPOTHESIS_PROFILE=ci` to run property tests derandomized, as CI does.

## Rules

- **Randomness** flows only through `insbench.rng` streams. No built-in `hash()`,
  no stdlib `random`, no `np.random.default_rng` or legacy `np.random.*`
  functions; `tests/test_hygiene.py` enforces this. New stream roots are
  appended to `insbench.rng.STREAMS`; never rename or reuse one.
- **Vectorise**: no Python loops over policies.
- **No real row-level data** in the repository or tests, including freMTPL2.
  Calibration uses aggregates with sources in `docs/calibration.md`.
- **Honest tests**: never relax a threshold to fit a result. If an expected
  ranking of models fails, fix the generator or the level preset.

## Golden tests

`tests/golden` pins generated data: integer and categorical columns bit for bit
(SHA-256 of a canonical form), float columns with `rtol=1e-10`, on every OS and
numpy version in CI.

When a change is meant to alter data:

1. Run `pytest --update-golden` and review the diff of `tests/golden/data`
   (one line per column, so the diff shows which columns changed).
2. Record the change under "Data changes" in `CHANGELOG.md`.
3. Commit the new golden files with the change.

A golden failure you did not intend is a reproducibility bug: fix the code, do
not update the files.

## Definition of done

Code is covered by tests, public objects have numpydoc docstrings with an
example, CHANGELOG is updated, CI is green.
