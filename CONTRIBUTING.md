# Contributing to insbench

Requirements live in [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md); the
mathematics in [docs/spec.md](docs/spec.md); decisions and their reasons in
[docs/decisions.md](docs/decisions.md). Everyone taking part follows the
[code of conduct](CODE_OF_CONDUCT.md). A security problem, or anything that
could reveal the hidden truth of a suite, is reported privately as described in
[SECURITY.md](SECURITY.md), never in a public issue or pull request. A
leaderboard submission is not a code contribution: it follows
`docs/leaderboard/submit.md` and touches only `leaderboard/submissions/`.

## Workflow

- One roadmap task = one branch = one pull request with green CI; the pull
  request template lists the definition of done.
- Every pull request updates `CHANGELOG.md` under `## [Unreleased]`. Within
  major version 1 generated data do not change (invariant 8, D-177): the golden
  tests and the frozen manifest `tests/golden/frozen_major_1.json`
  (`tests/test_frozen.py`) must pass untouched.
- A change of the public API rewrites its snapshot with
  `python -m tests.test_public_api --write`, and the diff needs a CHANGELOG
  entry; after 1.0.0 a removal or an incompatible change needs a new major
  version (`docs/stability.md`).
- A decision the overview leaves open goes into `docs/decisions.md`
  (date · decision · alternatives considered · rationale).
- Changes to a hard invariant, the license, the name, core dependencies, or
  (after 0.1) the public API need the owner's approval.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.11+
pip install -e ".[dev,baselines,parquet]"
```

The `baselines` extra (statsmodels, patsy, lightgbm) is needed for the full
test suite, and the `parquet` extra (pyarrow) for the Parquet tests of the
command line. On macOS, LightGBM needs the OpenMP runtime: `brew install libomp`.

## Checks (all run in CI)

```bash
ruff check . && ruff format --check .   # both cover notebooks; format also Python blocks in Markdown
mypy                       # strict, insbench/ and tools/
pytest --cov               # fast suite, coverage of the package must stay >= 90 %
pytest --runslow           # also statistical tests and the acceptance protocols of v0.1 and v0.2 (weekly job slow)
pytest --runslow --runv03  # also the v0.3 acceptance on worlds 2000-2019, except the drift criterion
pytest --runslow --runv03 --rundrift -m drift   # the drift criterion alone
pytest --runslow --runv03 --rundrift -m v03_acceptance   # the v0.3 acceptance with drift (weekly job v03)
pytest --runslow --runv04  # also the v0.4 acceptance on worlds 3000-3019
pytest --runslow --runv04 -m v04_acceptance     # the v0.4 acceptance alone (weekly job v04)
python tools/release_check.py source --dry-run  # version, CITATION.cff, classifier, CHANGELOG (job package)
```

In zsh, the shell of macOS, run `setopt interactive_comments` once before you paste lines with a
comment behind them.

`ci.yml` runs these jobs (spec §14.13.2): `lint`; `test` (Linux, Python
3.11-3.14, with coverage); `core-only`; `minimum-versions`; `golden` (every
golden snapshot and the frozen manifest on Linux, macOS and Windows at the
lower bounds and the newest versions); `golden-numpy` (the same three systems, the
middle of the verified numpy releases); `test-os` (the whole suite on macOS and Windows);
`docs` (`mkdocs build --strict`); and `package` (`uv build`, `twine check`,
`tools/release_check.py` and a smoke test of the wheel). The weekly workflow
`nightly.yml` runs the jobs `slow`, `v03`, `v04` and `prerelease`. Every action
is pinned to a full commit SHA with its release named in a comment
(`tests/test_hygiene.py`, `tests/test_release_files.py`).

A pull request leaves macOS out of `golden-numpy` and of `Suite (open)`, because GitHub gives the
project five macOS jobs at a time (D-246). They start after the merge; one that is cancelled without
a step has found no machine and is started again with `gh run rerun RUN_ID --failed`. For a change that could differ
between systems, such as one of the generator, the random streams or the numpy range, start them on
the branch before the merge: `gh workflow run ci.yml --ref BRANCH` and
`gh workflow run suite-open.yml --ref BRANCH`.

The fast suite takes about 13 min in one process (7285 passed, 152 skipped with
`pytest -q`, without coverage, on a laptop running other jobs, 2026-12-22, during
the stage v1.0), with a peak resident set of 2.9 GB. In v0.4 it took about 400 s
(4381 passed, 147 skipped; 4372 passed in 384 s before the level-4 golden
snapshots, D-153). The tests of v0.4 add about 90-100 s to it, mostly in the
property and stream-spy tests, whose cost is building the worlds.

`pytest --runslow` includes `tests/test_acceptance.py`, the acceptance
protocols of v0.1 ([docs/spec.md](docs/spec.md) §9: class ceilings in 20
worlds per level, 200,000 policies each, `seed = dgp_seed`) and v0.2 (§10.10:
mean severity on 1,000,000 policies in three settings, severity coefficient
recovery at level 0, frequency unchanged by the severity knobs), on the worlds
`dgp_seed` 1000-1019. That part runs in a single process and took about 75
seconds on a laptop in v0.2, with a peak memory of about 1.2 GB. Since D-179
(the owner's decision on D-071) the severity-recovery criterion runs on
1,000,000 policies in the worlds 1000-1019 and in the fresh worlds 5000-5019;
its one run passed in all 40 worlds (2026-12-17, 38 s and 1.36 GB peak for
both tests on a laptop). To skip the module, add
`--ignore=tests/test_acceptance.py`. The whole `pytest --runslow --runv03`
took 16 min and 4.6 GB on a 10-core laptop in v0.4; `pytest --runslow` alone is
not measured.

The v0.3 acceptance protocol (§12.12) runs on the fresh worlds `dgp_seed`
2000-2019 (D-090). Every test of it is marked `v03_acceptance` and skipped
unless `--runv03` is given as well as `--runslow`, so a routine
`pytest --runslow` never scores those worlds: the level-3 preset (D-098) and
the drift settings (D-107) are fixed before any acceptance run.

- `tests/test_acceptance.py`, with `--runv03`: the level-3 criteria L3.1-L3.3
  (`PoissonGLMM` against the flat `PoissonGLM` and against `PoissonGLM`
  without the hc columns, and the hc shares), the frequency at level 3 on
  1,000,000 policies and the unchanged-data checks at levels 0-2. Measured on
  tuning worlds with `seed = dgp_seed`: about 5 s per level-3 world on an
  idle laptop and up to 30 s under load (`dgp_seed` 0-2), with a peak memory
  of about 2 GB per world (peak memory footprint 1.9-2.0 GB on `dgp_seed` 0
  and 1); 1.7 s and 0.8 GB for the frequency check and 3-9 s per level for
  the unchanged-data checks (`dgp_seed` 5). On the worlds 2000-2019 the whole
  module (v0.1, v0.2 and v0.3 parts) took 4.5 min with a peak memory
  footprint of 2.2 GB, on a 10-core laptop running other jobs.
- `tests/test_acceptance_drift.py`, marked `drift` as well, also needs
  `--rundrift`: with drift switched on, every baseline scores lower out of
  time than at random, at levels 0-3 in every world. Measured on tuning worlds
  (`dgp_seed` 0 and 1): about 14, 14, 24 and 28 s per world at levels 0-3 on
  an idle laptop, 27 min to about 1 h for 20 worlds and 4 levels, with a peak
  memory of 4.9 GB at level 2 (`PoissonGAM`). On the worlds 2000-2019 it took
  30 min with a peak resident set of 4.8 GB (memory footprint 5.9 GB), on a
  10-core laptop running other jobs. The weekly CI runs it with the rest of
  the v0.3 acceptance in the job `v03`.

The v0.4 acceptance protocol (§13.12) runs on the fresh worlds `dgp_seed`
3000-3019 with `seed = dgp_seed` (D-129). `tests/test_acceptance_v04.py`
generates each world at level 4 with 200,000 policies and its twin (every
defect knob at 0) and checks A2 (defects change only the observed data, in
seven settings on `dgp_seed` 3000), A3 (`Oracle` scores 1 on the observed
parts, and every evaluation equals that on `task.clean_data(test)`), L4.1
(every baseline fits and predicts on the observed parts of both splits), L4.2
(six models score lower on the observed than on the clean data in at least 18
of 20 worlds), L4.3 (every structure present) and the frequency check on
1,000,000 policies. Every test is marked `slow` and `v04_acceptance` and
skipped unless both `--runslow` and `--runv04` are given, so a routine
`pytest --runslow` never scores those worlds: the level-4 preset is fixed by
its tuning rule (D-139, D-140) before any acceptance run. A smoke run of its
functions on tuning worlds at reduced size (not part of the suite) took 22 s
and 43 s per world at 20,000 policies (`dgp_seed` 5 and 6), and 79 s in all
with A2 on `dgp_seed` 7 at 20,000 policies and the frequency check on
`dgp_seed` 5 at 100,000. The designs estimate 70-110 s per world at 200,000
policies, 25-40 min for the 20 worlds and a peak of about 3 GB (spec §13.12);
a level-4 benchmark process that fits `PoissonGAM` without the hc columns at
200,000 policies (160,000 training rows), as the module does, peaked at about
4.2 GB on a tuning world (D-155). On the worlds 3000-3019 the module took
16 min 19 s on a 10-core laptop (959.7 s for the table of the twenty worlds,
about 48 s per world), with a peak of 6.1 GB (2026-12-17, D-154). The weekly CI
runs it in its own job, `v04`.

Set `HYPOTHESIS_PROFILE=ci` to run property tests derandomized, as CI does.

mypy cannot type-check pandas, scipy, statsmodels and patsy, which ship no
usable type information; `pyproject.toml` treats them as untyped (D-026), and
code wraps their results with `np.asarray(..., dtype=...)`.

## Benchmarks

[benchmarks/](benchmarks/README.md) holds scripts that are not part of the test
suite: `generation.py` checks the time and memory budget of generating
1,000,000 policies at levels 0-4 (run it before a release and after changes to
the generator; at level 4 it also times the observation layer);
`score_table.py` computes the class ceilings and the Scores of the baselines by
level and world (run it for stage reports; with `--ceilings-only` it fits no
model and takes well under a second per world at levels 0-2 and about 2-3 s at
level 3, which is what tuning the level presets against the ceiling and share
criteria needs; at level 3 it adds `PoissonGLMM`, the rows `PoissonGLM-nohc`
and `PoissonGLMM-iid`, the five shares and the criteria lines L3.1-L3.3; at
level 4 it generates each world and its twin, gives three Scores per model,
clean, observed and observed→clean, and the lines L4.1-L4.3);
`learning_curves.py` computes the Scores of the baselines against the number of
policies (for stage reports); `score_table.py --targets frequency severity
pure_premium` and `learning_curves.py --target severity|pure_premium` score the
severity and pure-premium baselines; `realism.py` describes generated
portfolios against the targets of `docs/calibration.md` (at level 4 also the
realised defects) and refuses every set of acceptance worlds; `drift_table.py`
scores the baselines out of time against random under the drift settings of the
v0.3 protocol, and with `--proxies-only` (only `Null` is fitted) it is the
screen of the drift tuning rule (`--levels 4` is reported only, and the worlds
3000-3019 are refused); `level4_tuning.py` runs the tuning rule of the level-4
preset (spec §13.10, D-140): `screen` on `dgp_seed` 0-99, `confirm` on 0-19
with the noise of `dgp_seed` 0 and `seed` 1-20, and `summary`, which gives the
verdict and the next step. All of them use `seed = dgp_seed` unless `--seed` is
given; the tuning records of the presets (D-053, D-098) and of the drift
settings (D-107) use `--seed 0`, and `level4_tuning.py` refuses every seed
outside 0-99. On the worlds 3000-3019 `score_table.py` and `learning_curves.py`
run only the v0.4 protocol (level 4, no overrides).

```bash
python benchmarks/generation.py
python benchmarks/score_table.py run tuning.jsonl --levels 0 1 2 --first 0 --last 99 --seed 0 --ceilings-only
python benchmarks/score_table.py run scores.jsonl --levels 0 1 2 --first 0 --last 19 \
    --targets frequency severity pure_premium
python benchmarks/score_table.py summary scores.jsonl
python benchmarks/realism.py run realism.jsonl
python benchmarks/learning_curves.py run curves.jsonl --levels 1 2 --first 0 --last 9
python benchmarks/learning_curves.py summary curves.jsonl
python benchmarks/score_table.py run tuning3.jsonl --levels 3 --first 0 --last 99 --seed 0 --ceilings-only
python benchmarks/score_table.py run models3.jsonl --levels 3 --first 0 --last 19 --seed 0 --workers 2
python benchmarks/drift_table.py run screen.jsonl --levels 0 1 2 3 --first 0 --last 99 --seed 0 \
    --setting F --proxies-only --workers 4
python benchmarks/drift_table.py run drift.jsonl --first 0 --last 19 --seed 0 --workers 3
python benchmarks/drift_table.py summary drift.jsonl
python benchmarks/generation.py --levels 4
python benchmarks/score_table.py run models4.jsonl --levels 4 --first 0 --last 4 --seed 0 --workers 2
python benchmarks/level4_tuning.py candidates
python benchmarks/level4_tuning.py screen screen4.jsonl --candidates 0 --workers 4
python benchmarks/level4_tuning.py confirm confirm4.jsonl --candidates 0 --workers 3
python benchmarks/level4_tuning.py summary screen4.jsonl confirm4.jsonl
```

The level-4 confirmation peaks at about 4 GB per process (`PoissonGAM`
without the hc columns at 200,000 policies), so keep `--workers` at 3 or
fewer on a 16 GB machine.

## Tuning worlds and acceptance worlds

Level presets and anything else that is chosen by looking at ceilings, shares
or Scores are tuned on `dgp_seed` 0-99 only, with `seed` 0. `dgp_seed`
1000-1019 are the pre-registered acceptance worlds of v0.1 and v0.2 (D-023),
`dgp_seed` 2000-2019 those of v0.3 (D-090) and `dgp_seed` 3000-3019 those of
v0.4 (D-129): they are run only to check final presets, never to choose
knobs, and a failure there is not fixed by tuning on them. Each acceptance
world draws its portfolio with `seed = dgp_seed`, so their sample seeds are
not used on other worlds either. The exceptions to `seed` 0 are the noise
estimates of the drift tuning rule and of the level-4 tuning rule, `dgp_seed`
0 with `seed` 1-20 (D-107, D-140), since worlds that share a sample seed
share their portfolio. With `seed` 0 the tuning worlds also share their data
defects, which do not depend on `dgp_seed`, so the defect shares of the
level-4 screen are in effect one draw per candidate.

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
numpy version in CI. These kinds of snapshot are stored in
`tests/golden/data`:

- the raw random streams and distribution primitives (`rng_*.json`);
- world snapshots `world_l<level>_d<dgp_seed>.json` for levels 0-3 and
  `dgp_seed` 0-2, each holding a task of 5,000 policies with `seed` 0: both
  parts of the default split (policy ids, features, exposure, claim counts)
  and the true frequency of each part;
- severity snapshots `severity_l<level>_d<dgp_seed>.json` (levels 0-3) plus
  three knob cases (`severity_lognormal_tail`, `severity_gamma_tail`,
  `severity_targets`) holding `mu_true`, `pp_true` and the claims table (with
  `claim_date` at level 3);
- timeline snapshots `timeline_l<level>_default.json` (levels 0, 2 and 3):
  the start days, the claim day offsets and both parts of
  `split("out_of_time", 0.2)`;
- drift snapshots `timeline_l<level>_drift.json` (levels 0, 2 and 3): the
  preset with `covariate_drift` 1, `concept_drift` 1 and `inflation` 0.1
  (start days, every column of `X`, exposure, claim counts, `lambda_true`,
  `mu_true`, `pp_true`, the claims table and both parts of
  `split("out_of_time", 0.2)`); they depend on the level trend κ
  (`insbench.timeline.LEVEL_TREND`, D-107, D-125);
- the postcode geometry (`geography_n<n>.json`, the `postcode_table`), the
  vehicle-model catalogue (`vehicle_models_n<n>.json`) and the spatial field
  of `dgp_seed` 0 (`spatial_field_n<n>_d0.json`);
- defect snapshots (`tests/golden/test_golden_corruption.py`, `dgp_seed` 0,
  `seed` 0, 5,000 policies): `missing_l3_{mcar,mar,mnar}.json` (the level-3
  preset with `missing_rate` 0.2 and each mechanism: the missing cells of
  every eligible column), `errors_l3.json` (`error_rate` 0.3: the positions
  and values of the changed cells), `duplicates_l2.json` (the level-2 preset
  with `duplicate_rate` 0.3, `error_rate` 0.05 and `missing_rate` 0.1: the
  record ids of `task.data` and of both parts of the random split) and
  `exposure_l2.json` (`exposure_error_rate` 0.3: the positions, forms and
  recorded days of the artefacts), each with the matching statistics of
  `calibration["achieved"]["observed"]`;
- the keyed sample streams of the hidden suite tasks (`keyed_streams.json`,
  D-159, D-198);
- level-4 snapshots (`world_l4`, `severity_l4` and `corruption_l4`, written
  after the tuning of the level-4 preset, D-139): `world_l4_d{0,1,2}`,
  `severity_l4_d{0,1,2}` and `corruption_l4_d{0,1,2}` (NaN stored as null).

A change to the world, the portfolio, the claim counts or the split fails a
world snapshot; a change to the true severity or the claim amounts fails a
severity snapshot; a change to the start or claim dates or the out-of-time
split fails a timeline snapshot; a change to the drift (the transports, the
drift world, the period truth, the price index or κ) fails a drift snapshot;
a change to the observation layer (the defect streams, forms, masks or
copies) fails a defect snapshot. With every defect knob at 0 no defect stream
is drawn, so the snapshots of levels 0-3 do not depend on the observation
layer.

When a change is meant to alter data (and only then; none may within major
version 1):

1. Run `--update-golden` only on the golden cases whose data are meant to
   change, selected by node id or `-k`, for example
   `pytest 'tests/golden/test_golden_timeline.py::test_timeline_default[3]' --update-golden`.
   The option rewrites every file it covers, including the `meta` line with
   the insbench and numpy versions, and the existing files carry the
   version that wrote them (0.1.0.dev0, 0.2.0.dev0, 0.3.0.dev0 or 1.0.0.dev0). On the
   whole suite, or on a whole module, files that must stay byte-identical
   (D-077) would change. Then check that `git diff --stat tests/golden/data`
   lists only the files you meant to change, and review their diff (one line
   per column, so the diff shows which columns changed).
2. Record the change under "Data changes" in `CHANGELOG.md`.
3. Commit the new golden files with the change.

A golden failure you did not intend is a reproducibility bug: fix the code, do
not update the files.

The `meta` line of a golden file names the insbench version that wrote it and
is never compared: a file stamped `0.1.0.dev0` that still passes is the evidence
that its data have not changed since. From version 1.0 the data are frozen for
the major version (D-177): `tests/golden/frozen_major_1.json` holds the column
digests of every golden task and `tests/test_frozen.py` rebuilds and compares
them, so a snapshot rewritten with other data still fails there. New snapshots
are added to the manifest by the commit that adds them.

## Releases

Releases are cut by the owner with the runbook `docs/release.md`; the gates
G1-G7 and the release workflow are specified in [docs/spec.md](docs/spec.md)
§14.13. `tools/release_check.py` holds the checks that `release.yml` and the
job `package` run (version, `CITATION.cff`, classifier, CHANGELOG, the built
wheel and sdist, the manifest commit of a suite). A version bump changes
`insbench/__init__.py`, the classifier in `pyproject.toml`, `CITATION.cff` and
the first section of `CHANGELOG.md` together; `tests/test_release_files.py`
checks that they agree. No release candidate is tagged; only the owner tags
`vX.Y.Z`.

## Definition of done

Code is covered by tests, public objects have numpydoc docstrings with an
example, the public API snapshot and CHANGELOG are updated, CI is green.
