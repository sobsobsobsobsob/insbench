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
pip install -e ".[dev,baselines]"
```

The `baselines` extra (statsmodels, patsy, lightgbm) is needed for the full
test suite. On macOS, LightGBM needs the OpenMP runtime: `brew install libomp`.

## Checks (all run in CI)

```bash
ruff check . && ruff format --check .   # both cover notebooks; format also Python blocks in Markdown
mypy                       # strict, package only
pytest --cov               # fast suite, coverage of the package must stay >= 90 %
pytest --runslow           # also statistical tests and the acceptance protocol (nightly CI, before releases)
```

`pytest --runslow` includes `tests/test_acceptance.py`, the v0.1 acceptance
protocol of [docs/spec.md](docs/spec.md) §9 (class ceilings in 20 worlds per
level, 200,000 policies each, `seed = dgp_seed`). It runs in a single process
and takes about 40 seconds on a laptop, with a peak memory of about 1.2 GB. To
skip it, add `--ignore=tests/test_acceptance.py`.

Set `HYPOTHESIS_PROFILE=ci` to run property tests derandomized, as CI does.

mypy cannot type-check pandas, scipy, statsmodels and patsy, which ship no
usable type information; `pyproject.toml` treats them as untyped (D-026), and
code wraps their results with `np.asarray(..., dtype=...)`.

## Benchmarks

[benchmarks/](benchmarks/README.md) holds scripts that are not part of the test
suite: `generation.py` checks the time and memory budget of generating
1,000,000 policies (run it before a release and after changes to the
generator); `score_table.py` computes the class ceilings and the Scores of the
baselines by level and world (run it for stage reports; with `--ceilings-only`
it fits no model and takes well under a second per world, which is what tuning
the level presets against the ceiling criteria needs); `learning_curves.py`
computes the Scores of the baselines against the number of policies (for stage
reports). Both use `seed = dgp_seed` unless `--seed` is given; the tuning
record of the presets (D-053) uses `--seed 0`.

```bash
python benchmarks/generation.py
python benchmarks/score_table.py run tuning.jsonl --levels 0 1 2 --first 0 --last 99 --seed 0 --ceilings-only
python benchmarks/score_table.py run scores.jsonl --levels 0 1 2 --first 0 --last 19
python benchmarks/score_table.py summary scores.jsonl
python benchmarks/learning_curves.py run curves.jsonl --levels 1 2 --first 0 --last 9
python benchmarks/learning_curves.py summary curves.jsonl
```

## Tuning worlds and acceptance worlds

Level presets and anything else that is chosen by looking at ceilings or Scores
are tuned on `dgp_seed` 0-99 only. `dgp_seed` 1000-1019 are the pre-registered
acceptance worlds (D-023): they are run only to check final presets, never to
choose knobs, and a failure there is not fixed by tuning on them.

## Rules

- **Randomness** flows only through `insbench.rng` streams. No built-in `hash()`,
  no stdlib `random`, no `np.random.default_rng` or legacy `np.random.*`
  functions; `tests/test_hygiene.py` enforces this. New stream roots are
  appended to `insbench.rng.STREAMS`; never rename or reuse one.
- **Vectorise**: no Python loops over policies.
- **No real row-level data** in the repository or tests, including freMTPL2.
  Calibration uses aggregates with sources in `docs/calibration.md`.
- **Honest tests**: never relax a threshold to fit a result. If a level misses
  its ceiling criteria, fix the generator or the level preset.

## Golden tests

`tests/golden` pins generated data: integer and categorical columns bit for bit
(SHA-256 of a canonical form), float columns with `rtol=1e-10`, on every OS and
numpy version in CI. Two kinds of snapshot are stored in `tests/golden/data`:
the raw random streams (`rng_*.json`), and world snapshots
`world_l<level>_d<dgp_seed>.json` for levels 0-2 and `dgp_seed` 0-2, each
holding a task of 5,000 policies with `seed` 0: both parts of the default split
(policy ids, features, exposure, claim counts) and the true frequency of each
part. A change to the world, the portfolio, the claims or the split therefore
fails a world snapshot.

When a change is meant to alter data (and only then):

1. Run `pytest --update-golden` and review the diff of `tests/golden/data`
   (one line per column, so the diff shows which columns changed).
2. Record the change under "Data changes" in `CHANGELOG.md`.
3. Commit the new golden files with the change.

A golden failure you did not intend is a reproducibility bug: fix the code, do
not update the files.

## Definition of done

Code is covered by tests, public objects have numpydoc docstrings with an
example, CHANGELOG is updated, CI is green.
