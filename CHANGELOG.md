# Changelog

All notable changes to insbench are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). From 1.0.0 the
project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
with the data clause of [docs/stability.md](docs/stability.md). Headings
used: Added, Changed, Deprecated, Removed, Fixed, Data changes, Baseline
results.

**Data changes.** Before 1.0, any change that alters generated data for the
same insbench inputs (parameters and seeds) was listed under "Data changes"
in the version where it happened (invariant 8). From 1.0, generated data do
not change within a major version, so "Data changes" stays empty in every
1.x release (D-177).

## [Unreleased]

## [1.0.1] - 2026-12-27

Repairs of the command line, and in the repository of the scoring code of the leaderboard. No
generated value, no Score and no public name changes: code and files made with 1.0.0 stay valid. The
leaderboard keeps scoring with insbench 1.0.0, whose Scores are the same (D-251).

### Added

- The leaderboard of `suite-2027.1`, with seven reference rows on all 120 tasks. The practice round
  has ended: an entry for `suite-practice` is no longer scored, and the guide "How to submit" uses
  `suite-2027.1` (D-247).
- `docs/results/suite-2027.1-hidden.md`: the results of the reference rows on the hidden tasks (D-247).
- The draft preprint in `docs/paper`, still not published, has four figures and the table of the
  platforms, which was the last one missing. `docs/paper/make_figures.py` draws the figures from the
  tables with the standard library; a test compares the files byte for byte (D-250).
- Four appendices of the draft preprint: the notation, the 29 knobs with the values that they accept,
  the keys of `card.json` and the acceptance protocols with their failures. The tables of the knobs
  and of the card are written from the package. The draft also tells that the acceptance worlds of
  v0.1 were run twice, which only a pull request had recorded (D-250).

### Changed

- The scoring environment of `suite-2027.1` installs insbench 1.0.0 from PyPI, pinned by
  hash (D-244).
- `insbench suite build` refuses to write the files of `suite-2027.1`, which only insbench 1.0.0 may
  do (D-164). Use `insbench suite fetch` instead; the practice suites are built as before.
- On a pull request `golden-numpy` and "Suite (open)" run without macOS, of which GitHub gives
  the project five jobs at a time. Pushes to `main`, the weekly runs and runs by hand keep it
  (D-246).

### Fixed

- `insbench suite verify DIR --full` no longer reports `card.json: float floats` for the
  rounding differences between two platforms, as it did on macOS for 40 of the 48 open tasks
  of `suite-2027.1`: numbers in the JSON files may also differ by an absolute 1e-12 (D-245).
  `--files` and `--regenerate` were not affected.
- When the reader of the output has gone, as in `insbench suite verify DIR | head -1`, an
  `insbench suite` command that has more to print ends with status 1 and without the
  interpreter's message.
  `verify` named the directory as unreadable before. A command that writes files says that
  the output cannot be written, and `keygen` and `reveal` leave no file then (D-245).
- `docs/suite.md`, `docs/api/cli.md` and the docstring of `load_part` say that `fetch` needs
  `--overwrite` to add cells, and that the floats of published files equal generated ones
  within a relative 1e-10 on another platform (D-245). The docstrings of `Rules` and `RULES` say
  that the leaderboard keeps the table of all rules versions (D-249).
- The rehearsal of the leaderboard could take a published noise value of `suite-practice` for a
  hidden true value, on some machines and for two of the values (D-252). Nothing had leaked.
- Leaderboard: an entry that waits for a slot (E501, E502) longer than GitHub keeps the run of
  "Submission check", 90 days, stays in the queue and needs no new commit. Its place is then the time
  of its first E501 or E502. An entry that no scoring run looked at in that time still needs a new
  commit (D-249).
- Leaderboard: a later version of the rules works with the pinned insbench 1.0.0, which knows only
  `2027.1-r1`. The scoring constants of every version are now in `leaderboard/ledger.py`. Before, every
  entry would have been rejected with E499. The rules in force did not change (D-249).

## [1.0.0] - 2026-12-25

The first release of insbench. It generates synthetic motor-insurance portfolios
whose true claim frequency, severity and pure premium are known, at five levels
of difficulty, and scores pricing models against that truth.

- The data of levels 0-4 are frozen for major version 1, and the public interface
  follows semantic versioning ([docs/stability.md](https://sobsobsobsobsob.github.io/insbench/stability/)).
- The task suite `suite-2027.1` has 48 open tasks and 72 hidden ones. The package
  holds its definition and manifest, the GitHub release `suite-2027.1` its files.
- The leaderboard of `suite-2027.1` opens after this release. The
  [site](https://sobsobsobsobsob.github.io/insbench/leaderboard/) shows its state.
- All portfolios are synthetic. Read the
  [scope and known limitations](https://sobsobsobsobsob.github.io/insbench/limitations/) first.

The lists below give the changes against the last development version,
0.4.0.dev0 (commit 9b877de), which was never released.

A wider family of worlds, behind a knob `world_structure` with card schema 5,
was tried in this stage and not adopted (D-217); spec §14.2 has the numbers
and commit ff91df2 the code.

### Added

- V1.0 stage "Frozen benchmark" opens (D-157): spec §14 and the
  decisions from D-157 on; the overview revised with the owner's decisions of
  2026-12-17.
- `insbench._digest` (internal): column digests for manifests. Exact columns
  use SHA-256 of a canonical byte form, `datetime64` included; float columns
  a NaN mask plus correctly rounded moments and a row-weighted sum, compared
  at rtol 1e-10; JSON documents are digested too (D-161, D-187).
- `tests/golden/frozen_major_1.json`, written by `tools/frozen_manifest.py`,
  and `tests/test_frozen.py`: the column digests of the 27 tasks of the golden
  tests, from the v0.4 data (9b877de). Within major 1 the data must stay
  equal (D-177, D-188).
- Hygiene tests (D-165, D-176, D-183, D-189): import rules for `hmac`,
  `hashlib`, `secrets` and `os.urandom`; no pytest warning filter by an
  insbench class; knob names distinct from the fixed columns of
  `list_levels()`; workflows parse, declare permissions and pin actions by
  SHA; workflows of key environments use no cache, no `pull_request_target`
  and no pull-request checkout. The randomness bans also cover `tools/` and
  `benchmarks/`.
- The warning filter `default:numpy .* is not a verified
  numpy:UserWarning`; the `docs` extra (mkdocs-material, mkdocstrings);
  pyyaml in the `dev` extra (D-192).
- `.gitignore`: key files (except `leaderboard/practice.key`),
  `*.truth.npz`, `/suite-out/`.
- Acceptance (D-179, the owner's decision on D-071): the level-0 severity
  coefficient criterion of spec §10.10 also runs in 20 fresh pre-registered
  worlds `dgp_seed` 5000-5019
  (`test_level_0_severity_wald_p_value_at_least_0001_in_every_fresh_world`).
- `insbench.evaluate`, `insbench.evaluate_severity`,
  `insbench.evaluate_pure_premium`: task-free scorers; the prediction is
  positional-only, and the truth, the exposure and the claim data are required
  keywords (D-175).
- `insbench.Calibration` and `insbench.WorldError` (re-exports), and
  `insbench.ReproducibilityWarning`: `make_task` warns once per process on a
  numpy outside `VERIFIED_NUMPY` (2.1-2.5)
  (D-176).
- `Dataset.from_frame(frame, *, claims=None, feature_dag=None)`, the inverse
  of `to_frame` (D-175).
- `LightGBMPoisson.hyperparameters` and `LightGBMTweedie.hyperparameters`
  (read-only, return a copy).
- `insbench/_deprecation.py` (internal), the deprecation helpers of spec
  §14.11.5; nothing is deprecated at 1.0.0.
- `tests/api/public_api.json`, the snapshot of the public interface, and
  `tests/test_public_api.py` with the 1.0.0 compatibility rule (`python -m
  tests.test_public_api --write`); `tests/test_reproducibility.py`,
  `tests/test_deprecation.py`, `tests/test_baselines_unlabelled.py`.
- (internal) keyed sample streams for the hidden tasks of a suite.
  `insbench.rng.KeyedSeed`, a final `int` subclass. A sample stream of a
  `KeyedSeed` takes its entropy from `keyed_entropy(seed, key)`, the first 128
  bits of HMAC-SHA-256 keyed by the seed over `b"insbench.keyed-stream.v1"`
  and the stream's spawn key. `check_seed` returns a `KeyedSeed` unchanged.
  `world_stream` refuses it with `TypeError("dgp_seed must not be a KeyedSeed:
  world streams are never keyed")`. Plain integer seeds run the code of v0.4.
- Tests: the E vectors of spec §14.5.6, recomputed with hmac and hashlib. A
  stream spy on levels 0-4 checks 17/17/27/29/47 sample streams, every one
  keyed, with the world unchanged (`tests/suite/test_keyed.py`). Also:
  pickling and copying keep the class, and a static scan keeps insbench free
  of caches and mappings keyed by a seed.
- `.github/workflows/release.yml` (spec §14.13.4, D-181). A dispatch builds
  and checks only (`dry_run`, default true; `dry_run=false` is refused). From
  a pushed tag `vX.Y.Z` it runs `release_check source --tag`, builds, runs
  twine check, `release_check dist` and the wheel smoke test, publishes to
  PyPI by trusted publishing in the environment `pypi` (owner approval), and
  creates a draft GitHub release with the CHANGELOG section as its notes. No
  rc tags.
- `tools/release_check.py` (spec §14.13.6), with five modes: `source
  --dry-run` (S1-S8: version, `CITATION.cff`, classifier, CHANGELOG, frozen
  manifest and API snapshot, verified numpy, complete suite manifests),
  `source --tag` (T1-T4: final version, on `origin/main`, the release record,
  nothing else merged after the tag), `dist` (D1-D5: the wheel and sdist
  contents), `manifest-commit` (M1-M4: the rule X..X+1 of D-164) and `notes`
  (N1).
- `ci.yml` jobs `docs` (`mkdocs build --strict`, with the leaderboard page
  built from an empty results directory) and `package` (`uv build`, `twine
  check --strict`, `release_check dist` and `source --dry-run`, a smoke test
  of the wheel in a clean environment).
- `SECURITY.md` (software vulnerabilities and benchmark integrity, reported
  through GitHub's private vulnerability reporting), `CODE_OF_CONDUCT.md`,
  `CITATION.cff`, issue forms (bug, reproducibility, leaderboard dispute), a
  pull-request template, `CODEOWNERS` and a Dependabot configuration for the
  pinned actions.
- `docs/release.md`, the owner's release runbook (steps 1-26 as cited by the
  specification; steps 5, 6 and 16 void), and
  `docs/release-records/README.md`, the format of the release record of each
  tagged version.
- `tests/test_release_files.py` (static rules of `ci.yml`, `nightly.yml` and
  `release.yml`; `release_check` on temporary git repositories and minimal
  distributions; community files; the runbook's step numbers).
- The documentation site (mkdocs-material with mkdocstrings, extra `docs`;
  D-180): `mkdocs.yml` and the pages index, quickstart, stability (the
  stability contract of spec §14.11), limitations (scope and known
  limitations, one disposition per frozen, deferred or post-1.0 item of spec
  §14.12), suite, acceptance, results/, leaderboard/{index,submit,rules} and
  the API reference api/.
- `.github/workflows/pages.yml` ("Site"). It builds the site with the
  leaderboard table from the ledger branch and deploys it to GitHub Pages from
  `main` (D-169).
- `tests/test_docs.py`. It covers the strict site build (skipped without the
  extra `docs`), the `pycon` examples of the pages, README links inside the
  repository, an Examples section for every stable public object, no reference
  from a public docstring into an internal module, the dispositions on the
  limitations page, the calibration statuses, API reference coverage, and the
  pages workflow.
- The definition of the frozen suite `suite-2027.1` (six cells, 48 open and 72
  hidden tasks, 200,000 policies each) and the open half of its manifest.
  `insbench suite list`, `get_suite()`, `open_task("L0-O01")` and `insbench suite
  verify --suite suite-2027.1 --regenerate --open` work with it. The hidden half
  is built at the release commit, and its digests complete the manifest (D-231).
- Results of the seven reference entries on the 48 open tasks of `suite-2027.1`
  (`docs/results/suite-2027.1-open.md`), and the marks `family-informative` in
  `leaderboard/rules/suite-2027.1.json`: all six cells carry the mark (D-234).
- Documentation of the task suite: the cells, the files and what hidden tasks
  show and hide, every command of `insbench suite` with real output, the
  reference of `insbench.suite`, and a complete walk to a submission (D-233).
- An example in the docstring of every stable public object of `insbench` and
  `insbench.baselines` (41 were missing). The examples use only the public API
  and run in the fast suite (D-230).
- Corrections of the README, the notebook and the public pages after an audit
  (D-236); a test runs the code of the notebook; an issue form "Contact the
  maintainers".
- `benchmarks/probing.py` measures what choosing among many submissions and
  probing can gain from the published hidden numbers. The residual stated on the
  rules page rests on it (D-237).
- Release checks S9, S10 and T5 of `tools/release_check.py`, a separate job for
  code without pinned hashes in `release.yml`, and a runbook that says what to do
  when a gate is red (D-235).
- Draft preprint in docs/paper (D-180), not published. It has a working title,
  an authors placeholder, an abstract and all sections up to availability.
  `docs/paper/make_tables.py` writes four of its tables from the specification
  and the results page; the tables of the hidden cells and of the platforms wait
  for the leaderboard and for CI. It cites 37 references, each checked against
  its record on 2026-12-17. Build with pandoc (docs/paper/README.md).
- `tests/test_paper.py`, which needs no pandoc. It checks that every citation
  resolves to an entry with a `verified` record, that every number in the
  prose carries a source span found verbatim in docs/spec.md or
  docs/decisions.md, that the generated-table blocks name their producer, the
  must-not-claim list (23 patterns, each with its own self-test), the authors
  placeholder and the absence of e-mail addresses, and that the draft is
  excluded from the documentation site and the sdist.
- `insbench.card.MIN_READABLE_SCHEMA` is 4, the current card schema. Cards of
  insbench 0.4 are read as they are, and a later schema brings an upgrader for
  the older ones (D-178, D-209, D-217).
- `benchmarks/family_risk.py`: the family-risk statistics FR1 and FR2 with
  the global-PCA second line, `S_ref(L)` with the out-of-time cell L4T, the
  confirmation run and the mark `family-informative`. The last two refuse to
  run without a registration entry that names D-174 (D-173, D-211, D-217; not
  in the wheel).
- `--override KEY=VALUE` (repeatable) in `score_table.py`, `drift_table.py`,
  `level4_tuning.py`, `learning_curves.py` and `realism.py`. With it the
  acceptance worlds 1000-1019, 2000-2019 and 3000-3019 are refused; without it
  the tools are unchanged.
- `insbench.suite` (provisional, spec §14.4-§14.6): `list_suites`,
  `get_suite`, `TaskSpec`, `SuiteDefinition`, `open_task`, `load_part` and
  `verify`: frozen task lists, reading a published part as a `Dataset` (the
  test part of a hidden task is unlabelled), and checking suite files against
  their manifest (D-212, D-213).
- The practice suites `suite-tiny` (12 tasks of 2,000 policies) and
  `suite-practice` (12 tasks of 200,000 policies) as package data, with
  definitions and complete manifests. They use the public practice key.
- (internal) the derivation of hidden seeds with HMAC-SHA-256, the descriptor
  check, relabelling, key handling, suite building with stored archives,
  column-digest manifests and the truth gate. Vectors in
  `tests/suite/vectors.json`.
- (internal) `insbench.suite._submission` and `insbench.suite._scoring`: the
  submission format of spec §14.7 (byte-exact header, every message E101 to
  E309, no numpy.load or pickle) and the scoring of rules 2027.1-r1 (D-214).
- The command group `insbench suite` (provisional) with `list`, `build`,
  `verify`, `fetch`, `keygen`, `truth`, `reveal`, `pack`, `finalize`,
  `check-submission` and `score`. A key is given only as a file
  (`--key-file`) or as the name of a variable (`--key-env`), and no command
  prints a key or a seed (D-218).
- `insbench.suite` (provisional) exports `write_predictions`,
  `finalize_submission`, `read_submission` and `score_submission`.
- `insbench.suite.verify` (provisional) also compares a `manifest.json` found
  beside the files with the complete manifest of the installed insbench, and
  the content of every file whose SHA-256 that manifest does not record. A
  manifest passed explicitly is taken as it is (D-213, D-218).
- Leaderboard tooling in `leaderboard/`, not part of the package. A practice
  round scores `suite-practice` until the leaderboard of `suite-2027.1` opens
  (D-239).
  - The ledger (schemas of events, results, rules and amendments,
    append-only commits, the MAC of the results, copy detection), the quotas
    E501 to E504, the comments of the bot, the rules files of
    `suite-2027.1` and `suite-practice`, and the public practice key (D-219).
  - `forge.py`, the only access to GitHub, with an offline form that keeps
    everything in a directory; `sweep.py` and `record.py`, the steps of a
    scoring run: choose and check the candidates, reserve their slots before
    any Score exists, score them against the hidden tasks, and write the
    outcome to the ledger before any comment. A pull request that the bot
    closes is reserved or opened again (a failure to do so is named in the job
    summary), an open reservation is completed and never decided twice, and
    the requests and the transfer that one pull request can cause are bounded
    (D-168, D-220).
  - The queue: the place of a pull request is the time of the first check run
    of its present head commit, the accounts take turns, and a head commit
    whose scoring ended void comes after the others. An account at the limit
    of rejections (E503) waits before its files are listed (D-223).
  - Two prediction files agree when 48 of 64 kept predictions are equal within
    0.1 %; constant files are not compared. The site and the comment say "n of
    m files agree with" the earlier entry (badge `similar`); `derived` stands
    only for what the submitter declared (D-223).
  - A withdrawn result is shown with the number of its pull request, the date
    and one of five fixed reasons only. No later entry is compared with it, and
    mode `rescore` leaves it out, as it does the entries named in `LB_SKIP`
    (D-223).
  - `build_site.py`: the leaderboard page of the documentation site and the
    same rows as CSV and JSON, from the ledger, the amendments and the rules
    file. Text of participants is escaped, and only allowed hosts are linked
    (D-169, D-221).
  - `python -m leaderboard.rehearsal` rehearses a scoring round (suite build,
    submissions, hostile cases, scoring run, site) on one machine with the
    public practice key and checks Scores, decisions, ledger, comments, site
    and the absence of secrets (D-222).
  - `leaderboard/baselines/`: `python -m leaderboard.baselines.run` with `fit`,
    `finalize`, `score` and `table` fits the seven reference rows from the
    published files of a suite, writes and checks their submissions, scores the
    open tasks and writes the page of these Scores (D-182, D-225).
- The workflows `suite-open.yml`, `suite-hidden.yml`, `submission-check.yml`
  and `leaderboard-score.yml`, and the action
  `.github/actions/scoring-env`, which installs the scoring environment from
  the lock files `leaderboard/env/suite-2027.1.txt` and `suite-practice.txt`.
  The build back end of the wheel that runs beside the key is pinned by hash
  in `leaderboard/env/build.txt` (D-163, D-168, D-224).
- Tests: `tests/suite/`, `tests/leaderboard/`, `tests/test_workflows.py`
  (22 rules for the workflows, each with a broken copy that it must notice) and
  `tests/test_baseline_runner.py`; the rebuild of `suite-practice`, its
  rehearsal and the fit of all reference rows on it are marked slow.
  `tests/api/public_api.json` gains the provisional `insbench.suite` entries.

### Changed

- The CI job `golden-numpy` runs on macOS and Windows too, so every verified numpy release is
  checked on three systems (D-243).
- The name `insbench` is final, and the leaderboard rules 2027.1-r1 contain the changes of
  D-223; a text that breaks the code of conduct is a ground for withdrawal (D-239).
- The page "How to submit" and the check of a submission after a dry run of the practice round;
  the archive of uv beside the key is pinned by its SHA-256 (D-240).
- The weekly job `prerelease` has a time limit that it can keep, and Dependabot updates an action
  in all places at once (D-241).
- Acceptance (D-179): the level-0 severity coefficient criterion (GammaGLM,
  robust clustered joint Wald p ≥ 0.001, threshold unchanged) runs on
  1,000,000 policies instead of 200,000 in the worlds 1000-1019; the other
  criteria of §9 and §10.10 keep 200,000 policies. The owner decided this on
  2026-12-17 after world 1015 failed at 200,000 policies (p = 1.06e-4), on
  the size measured on the tuning worlds alone (D-071). The threshold, the
  size and the world lists do not change again. Its one run (2026-12-17)
  passed in all 40 worlds: the smallest p is 0.045 in 1000-1019 and 0.064 in
  5000-5019, and world 1015 has p = 0.331 (spec §10.10).
- `tests/golden/_golden.py` takes the canonical byte form of exact columns
  from `insbench._digest`; the bytes are identical and no golden file
  changes.
- The tools in `benchmarks/` refuse the reserved worlds of v1.0
  (`dgp_seed` 4000-4019, 5000-5019, 10000-10999) as worlds and as sample
  seeds, like the earlier acceptance worlds; the property tests never draw
  them (`tests/_seeds.py`, D-191).
- CI (D-185, D-190): every action pinned to a commit SHA; fixed runner labels
  (ubuntu-24.04, macos-15, windows-2025); a timeout on every job; one
  matrix for pushes and pull requests (Linux test cells, the golden
  snapshots and the frozen manifest on three systems, golden checks at numpy
  2.2-2.4, the full macOS and Windows suites). The
  nightly workflow runs weekly. The sdist ships `tools/`.
- `Dataset.claim_count` is `NDArray[np.int64] | None`. An unlabelled dataset
  has no claims, can be predicted by every baseline, and makes every `fit`,
  `Task.evaluate*`, `Task.ceilings` and `coefficient_recovery` raise
  `ValueError` ('... needs claim counts; this dataset has none (an unlabelled
  part)'). `to_frame()` omits `claim_count`, and two unlabelled datasets
  compare by their other fields (D-175).
- In `Task.evaluate`, `Task.evaluate_severity` and
  `Task.evaluate_pure_premium` the prediction is positional-only;
  `pred_rate=`, `pred_severity=` and `pred_premium=` given by keyword raise
  `TypeError` (D-175).
- `LightGBMPoisson(**hyperparameters)` and
  `LightGBMTweedie(**hyperparameters)`: the mutable attribute `params` is
  replaced by the read-only property `hyperparameters` (D-175).
- Every module other than `insbench` and `insbench.baselines` is declared
  internal (package docstring) (D-175).
- `ci.yml` triggers. Pull requests ignore only `leaderboard/submissions/**`. A
  weekly schedule (Mondays 04:37 UTC) runs every job, also `test-os`, which a
  private repository skips on pull requests (D-185).
- `nightly.yml` is the weekly workflow `Weekly` (Mondays 03:17 UTC) with jobs
  `slow` (including the D-071 criterion), `v03` (the drift criterion included;
  the job `drift` is folded into it), `v04` and `prerelease`.
- `CONTRIBUTING.md` now names the CI jobs and the weekly jobs, the frozen data
  of major 1, the public-API snapshot, the release process, the code of
  conduct and the security policy.
- The sdist leaves out `docs/paper` (check D5).
- `docs/calibration.md`. Every constant without a source has the status
  `frozen, no source` (74 rows); the status values are now `sourced`, `frozen,
  no source` and `not calibrated` (D-177, O6). No number or source changed.
- `Task.__repr__` prints `seed=<keyed>` for a keyed sample seed and never its
  digits (spec §14.5.5).
- The package classifier is `Development Status :: 5 - Production/Stable` (spec
  §14.11.1).
- This file: the record of the development versions 0.1.0.dev0 to 0.4.0.dev0
  moved, unchanged, into the section "Development history before 1.0" at the
  end; `tools/release_check.py` (check S4) pins its text by SHA-256.
- `Card` refuses a `dgp_seed` or `seed` whose type is not exactly `int`
  (bool, numpy integers, int subclasses such as the keyed seed of a hidden
  task), and knobs whose names are not exactly the 29 knobs (D-209, D-217).

### Removed

- `Null.rate` (use `Null.constant`) (D-175).

### Fixed

- `insbench suite` no longer passes the option `float_precision`, deprecated in pandas
  3.1, to `pandas.read_csv` when pandas is 3.1 or newer (D-238).
- `PoissonGLM` and `PoissonGAM` fit a rank-deficient design on every platform, with a
  covariance of NaN. With some linear-algebra libraries `fit` raised `RuntimeError`
  (D-238).
- `insbench suite fetch` closes the connection when it refuses a redirect (D-238).
- On macOS with numpy 2.1 or 2.2 (Accelerate), the gamma GLM and the sparse
  Poisson fits no longer trigger the spurious 'divide by zero / overflow /
  invalid value encountered in matmul' warnings, and the test suite ignores
  these three messages only there. The minimum-versions check passes again;
  the numpy floor is unchanged (D-194).
- Statements in public docstrings that were wrong or out of date (D-230): the
  drift knobs are off at levels 0 to 3, not at every preset; equal data is
  promised on verified numpy releases, not on every supported one; class
  ceilings exist for the frequency only; the severity recovery protocol uses
  1,000,000 policies; the "Raises" sections of `fit`, `predict` and
  `Task.evaluate_severity` name all their cases.
- `tools/release_check.py manifest-commit` compares the data of the open tasks
  and not the compressed bytes, which differ between machines; the source
  distribution no longer contains the README files of `leaderboard/`; tests of
  the suite no longer depend on the machine or on the development version
  (D-232).
- The tables of `Report`, `Model` and `Null` and one list of `make_task` render
  correctly on the documentation site (D-230).

### Data changes

- 1.0.0 changes no generated value: every level-0-4 value equals that
  of 0.4.0.dev0 (the golden tests and the frozen manifest check it).

## Development history before 1.0 (versions 0.1.0.dev0 to 0.4.0.dev0, never released)

#### Added

- Project foundation (v0.0): packaging with hatchling, MIT code license, CC0
  data license, README, CONTRIBUTING, AGENTS.md.
- `insbench.rng`: named random streams. World streams are fed by `dgp_seed`,
  sample streams by `seed`; the domain is part of the stream key, so the two
  never coincide. Stream roots are registered (append-only) with sub-streams per
  feature. Seeds are validated to `[0, 2**128)`, and the bit generator is
  `PCG64DXSM`.
- Tests: independence and isolation of streams (adding a stream leaves existing
  streams unchanged), a static check that randomness only flows through
  `insbench.rng`, and hypothesis property tests.
- Golden-test framework (`tests/golden`) with snapshots of the raw streams and
  of the numpy distribution primitives the generator will use;
  `pytest --update-golden` rewrites them.
- CI: ruff, mypy (strict) and pytest on Python 3.11–3.14 × Linux, macOS,
  Windows; a minimum-versions job (numpy 2.1, scipy 1.14.1, pandas 2.2.3); a
  nightly job for statistical tests and pre-release dependencies.
- Documentation: `docs/spec.md` (data generating process and evaluation;
  v0.2 in §10), `docs/decisions.md`, `docs/calibration.md`.
- Claim frequency (v0.1). The public API is `make_task`, `list_levels`, `Task`,
  `Dataset`, `Report`, `Ceilings` and `Card`, with the baseline models in
  `insbench.baselines`.
- Features and exposure (`insbench.portfolio`): ten rating features sampled
  along a fixed dependency graph (`driver_age`, `licence_years`, `bonus_malus`,
  `vehicle_age`, `vehicle_power`, `vehicle_brand`, `fuel`, `region`,
  `density`, `area`), up to 200 noise features `aux_01`, … that never enter
  the truth (the odd-numbered ones correlated with a numeric feature through
  `dependence_strength`), and exposure in whole days with a share
  `full_year_share` of full years.
- True claim frequency: three components on a reference sample of 200,000
  policies per world, `lin` (log-linear effects, the design of `PoissonGLM`),
  `nonlin` (monotone and U-shaped smooth shapes and, at level 2, monotone
  step functions) and `inter` (pairwise or three-way interactions with
  random signs, functions of the features of their terms only and
  residualised on the additive functions of those features), mixed with the
  nominal `weights`. The main effect of every numeric feature has a
  guaranteed direction; for a feature in no interaction term it is the
  whole effect of the feature on λ. The intercept is calibrated so
  that the exposure-weighted mean frequency on the reference sample equals
  `target_freq`. A world depends only on the knobs of the truth and
  `dgp_seed`; the reference sample is drawn at `dependence_strength` 1 and
  `full_year_share` 0.25 whatever the task's values.
- Claim counts: Poisson given λ and exposure, mixed with gamma frailty of
  variance `frailty_var`; counts are prefix-stable in `n_policies`.
- Levels 0 (`glm`), 1 (`smooth`) and 2 (`interactions`) with presets, and
  `overrides` for every knob. Invalid knobs raise `TypeError` or `ValueError`
  with the list of valid knobs and a suggestion for typos; knobs of future
  versions raise `NotImplementedError`. `list_levels()` returns the preset
  table, including levels 3–4 with the version they arrive in.
- `make_task(level, n_policies, dgp_seed, seed, overrides)` returning a
  `Task` with `data`, `knobs`, `split("random", test_size)`, `evaluate`,
  `truth` and `card`. `Task.data` and everything a task returns are
  independent copies; editing them never changes later results. Tasks can be
  pickled and copied.
- `Dataset` (`X`, `exposure`, `claim_count`, `policy_id`, `to_frame()`).
- `Card`: knobs, seeds, true parameters, calibration targets and achieved
  statistics, numpy version and licence (`CC0-1.0`) as strict, deterministic
  JSON (`to_json`, `from_json`); a card holds everything needed to rebuild
  its world and its task.
- `Card.schema_version` (1 in v0.1, 2 in v0.2, 3 in v0.3, 4 from v0.4; see
  Changed), the first key of a card; a card with another version, or without
  the key, is refused (D-060).
- The world summary in the card (`world["reference"]`) has `shares`, the
  linear, non-linear and interaction shares of log λ measured on the
  reference sample (from the R² on the linear design and on the additive
  class design, D-063), and `main_effects`, the log range, argmin and argmax
  of the main effect of each numeric feature (D-051); interaction terms
  record their `sign` and `youth` (D-054).
- Class ceilings (`insbench.ceilings`): `Task.ceilings(on=dataset)` returns a
  `Ceilings` (exported from `insbench`) with the largest Score a linear and an
  additive model can reach on the dataset, computed from the truth by a
  Kullback-Leibler projection: an in-sample optimum of the class on that
  dataset, optimistic on small datasets (D-057).
- Metrics (`insbench.metrics`): `evaluate` returns a `Report` with Score
  relative to the best constant, excess expected deviance, observed deviances
  of the model and the oracle, Gini, oracle Gini and their ratio, and
  calibration by exposure-weighted deciles. The Poisson deviance is accurate to
  about 1e-15 relative error, also for predictions arbitrarily close to the
  truth. A `Report` prints as an aligned ASCII table and `to_dict()` gives
  strict JSON, with undefined values (Score when all true frequencies are
  equal) as `null`. Invalid predictions raise errors that give the number of
  offending values and the index of the first.
- Baselines (`insbench.baselines`): `Null`, `PoissonGLM` (robust HC0
  covariance), `PoissonGAM`, `LightGBMPoisson` with fixed hyperparameters, and
  `Oracle`; `coefficient_recovery` and `CoefficientRecovery`, a robust joint
  Wald test of fitted GLM coefficients against the true ones from the card.
  The GLM and GAM leave out levels or basis functions without training claims,
  refuse fits with no claims or with no more policies than coefficients, and
  warn when the maximum-likelihood estimate may not exist.
- The `baselines` extra: `statsmodels>=0.14.4`, `patsy>=1.0.1`,
  `lightgbm>=4.5.0`. Generating data and evaluating predictions need only
  numpy, scipy and pandas.
- Acceptance tests of the v0.1 protocol (`tests/test_acceptance.py`, slow, on
  `dgp_seed` 1000–1019 with `seed` = `dgp_seed`) and benchmarks:
  `benchmarks/generation.py` (time and peak memory of 1,000,000 policies per
  level) and `benchmarks/score_table.py` (per-world ceilings and Scores, with
  `--seed`, default `seed` = `dgp_seed`, and `--ceilings-only`, which fits no
  model).
- `benchmarks/learning_curves.py`: Scores of `PoissonGLM`, `PoissonGAM` and
  `LightGBMPoisson` against the number of policies (10,000 to 200,000), with
  the ceilings of each test part.
- CI: the test matrix and the minimum-versions job install the `baselines`
  extra (with libomp on macOS for LightGBM); a core-only job checks that
  insbench works without it; the nightly job runs the acceptance tests.
- Severity and pure premium (v0.2; spec §10):
  - Six knobs, the same at levels 0–2: `target_sev` (2,000, provisional),
    `sev_signal_strength` (0.3), `severity_family` (`"gamma"` or
    `"lognormal"`), `tail_prob` (0), `tail_alpha` (2.5) and
    `freq_sev_dependence` (0). The four that were reserved
    (`severity_family`, `tail_prob`, `tail_alpha`, `freq_sev_dependence`)
    leave `FUTURE_KNOBS`; `target_sev` and `sev_signal_strength` are new
    (D-064).
  - True severity: the components `lin`, `nonlin` and `inter` of the level,
    drawn from their own world streams with the frequency's directions
    except density, which lowers the severity (D-065); γ₀ makes the
    claim-weighted mean of `mu_true` on the reference sample equal
    `target_sev`. `mu_true` includes the factor 1 + ρφ of the dependence;
    `pp_true` = λ · `mu_true`.
  - Claim amounts: a gamma or lognormal body with mean 1 and coefficient of
    variation 1, optionally with a Pareto tail spliced above the body's
    (1 − p) quantile, normalised to mean 1 exactly over the 52-bit key grid
    of the draws, scaled by μ⁰ = `mu_true` / (1 + ρφ) and by Θ^ρ / E[Θ^ρ],
    so that the expected amount of a claim is `mu_true` (D-066 to D-068,
    D-074). One draw per claim from the new sample stream `amounts`; the
    claims table is prefix-stable in `n_policies`.
  - `Dataset.claims` (`policy_id`, `claim_id`, `amount`, validated);
    `Task.data` and both parts of `Task.split` carry their claims;
    `Task.truth` adds `mu_true` and `pp_true`; the `Task` repr shows the
    total amount and the observed severity.
  - `Task.evaluate_severity` (gamma deviance against `mu_true`, weights
    e·λ) and `Task.evaluate_pure_premium` (Tweedie deviance of power
    `power` in (1, 2), default 1.5, against `pp_true`, weights e). `Report`
    gains the fields `target` and `power` (D-069, D-076).
  - The card has schema version 2: the six knobs, `world["severity"]`, the
    severity calibration targets and achieved statistics, and the property
    `Card.severity_linear_coefficients` (D-078).
  - Baselines: `GammaGLM` (IRLS with one row per claiming policy, robust
    covariance clustered by policy, a damped Newton fallback when IRLS
    fails), `LightGBMTweedie` (power 1.5, trained in the unit severity /
    frequency, hyperparameters of `LightGBMPoisson`), a `target` keyword for
    `Null`, `Oracle` and `coefficient_recovery` (severity recovery against
    the card), `Null.constant`, the field `CoefficientRecovery.target`, and
    a `Model` protocol (D-079, D-080).
  - Command line `insbench generate` and `insbench levels` (also
    `python -m insbench`): CSV or Parquet tables and `card.json`, knob
    overrides with `--set`, all-or-nothing writes, one-line errors with
    status 2 (arguments) or 1 (output) (D-070, D-081). The `parquet` extra
    (`pyarrow>=22.0.0`).
  - Acceptance tests of the v0.2 protocol (spec §10.10), `--targets` for
    `benchmarks/score_table.py`, `--target` for
    `benchmarks/learning_curves.py`, and the realism report
    `benchmarks/realism.py`, whose results are in `docs/calibration.md`
    (D-071, D-082, D-083). The severity-recovery criterion fails in
    acceptance world 1015 (p = 1.06e-4); it is not relaxed, and the owner
    decides (D-071).
- Complex features and time (v0.3; spec §12):
  - Eight knobs, appended after `freq_sev_dependence` and off by default
    (D-092): `n_vehicle_models` (0 or 24–2000), `vehicle_model_weight`
    ([0, 4]), `n_postcodes` (0 or 200–5000), `spatial_range` ([0.02, 0.5],
    default 0.15), `postcode_weight` ([0, 4]), `covariate_drift`,
    `concept_drift` and `inflation` (each [0, 1]). A weight above 0 needs its
    count above 0. The two weights are nominal on the scale of `weights`,
    which stays the three-tuple of the base components (owner decision,
    D-084). New stream roots, appended: world `highcard`, `sev_highcard`,
    `spatial`, `sev_spatial`, `drift_lin`, `drift_nonlin`, `drift_inter`;
    sample `timeline`, `claim_times` (D-093).
  - Vehicle models (D-094): a catalogue per `n_vehicle_models` (Webster
    allocation over the 12 brands with at least 2 models per brand, Zipf
    exponent 1 within a brand, labels such as `"B03-017"`), the categorical
    column `vehicle_model` of `X`, drawn within the policy's brand, and the
    component `vehicle_model`, an effect within the brand.
  - Postcodes (D-095, D-096): a geometry that depends only on `n_postcodes`
    (the cells of a grid over a disc-shaped country, divided into the 20
    regions; labels `"P00001"`, …), the categorical column `postcode` of
    `X`, drawn within the policy's region through a Gaussian copula on the
    latent density (ρ 0.95, provisional) with a sixth `dependence_strength`
    coupling, and the component `postcode`, a Matérn 3/2 random field with a
    nugget and range `spatial_range`, residualised on the region. The
    public `insbench.postcode_table(n_postcodes)` gives the labels, regions,
    coordinates and grid positions (owner decision, D-088); coordinates are
    never columns of `X`.
  - `X` holds the ten base features, then `vehicle_model` and `postcode`
    when their counts are above 0, then the noise features. A column whose
    weight is 0 has no effect. The truth combines five components, `lin`,
    `nonlin`, `inter`, `vehicle_model` and `postcode`; the reference sample
    gains the hc columns only when their weight is above 0 (amends D-056,
    owner decision, D-084); `reference["shares"]` has the five keys
    `linear`, `nonlinear`, `vehicle_model`, `postcode` and `interaction`,
    which sum to 1 (D-097). The severity truth gets hc components of its
    own, drawn independently with the same weights (D-108).
  - Level 3 (`geography`) is available: level 2's knobs plus
    `n_vehicle_models` 400, `vehicle_model_weight` 0.15, `n_postcodes` 2000,
    `spatial_range` 0.15 and `postcode_weight` 0.15, provisional values
    without a source (D-091), kept by the tuning rule on `dgp_seed` 0–99
    (D-098: they pass its first two steps, and its runtime step was met by
    a faster engine instead of fewer postcodes). Level 4 still raises
    `NotImplementedError`.
  - Calendar time (owner decisions D-086, D-087; D-102 to D-105): every
    policy starts on a day from 2021-01-01 to 2025-12-31 and every claim
    falls on a day within its policy's period; both are always generated
    and kept outside `X`. `covariate_drift` moves driver age, vehicle age,
    density and fuel with the start date; `concept_drift` moves the true
    frequency towards a drift world, with the level trend
    `insbench.timeline.LEVEL_TREND` (−0.12 per year at `concept_drift` 1,
    a stress setting tuned on `dgp_seed` 0–99 by D-107, whose candidate
    list D-125 continued after none of its eight candidates was
    confirmed); `inflation` multiplies the amounts by the price index
    (1 + r)^t at the claim time. Under concept drift or inflation
    `lambda_true` and `mu_true` are averages over the policy's period (hard
    invariant 4 amended). Renewals and cancellations are deferred.
  - `Dataset.start_date` (a new last field, stored as `datetime64[D]`;
    `None` is allowed for datasets built by the user), the column
    `start_date` at the end of `Dataset.to_frame()`, and the column
    `claim_date` at the end of the claims table; `start_date` is a reserved
    column name of `X`.
  - `Task.split("out_of_time", test_size)` (D-106): the policies with the
    latest start dates form the test part, ties going to the smaller
    `policy_id`; it uses no random numbers, and without drift it is a
    placebo of the random split.
  - Baselines (owner decision D-089; D-099 to D-101): `PoissonGLM` one-hot
    encodes `vehicle_model` and `postcode` when they are in `X` (the flat
    GLM, one reference level per brand and per region) and then fits with
    a new sparse penalised Poisson Newton engine (numpy and scipy only), as
    `PoissonGAM` does; the new `PoissonGLMM(*, spatial=True)` gives the
    vehicle models independent random effects and the postcodes a proper
    conditional autoregressive prior of Leroux type on the grid (independent
    effects with `spatial=False`), with the penalties chosen by empirical
    Bayes (generalised Fellner–Schall updates, at most 200) and the
    attributes `random_effects`, `variance_components`, `converged`,
    `n_outer` and `n_iter`; `LightGBMPoisson` and `LightGBMTweedie` take the
    two columns as integer codes in category order; `GammaGLM` ignores them.
    `coefficient_recovery` refuses a task with a positive hc weight, and for
    the frequency under concept drift and for the severity under inflation.
  - The card has schema version 3: the 24 knobs; `feature_dag` entries for
    `vehicle_model`, `postcode` and `start_date` and the drift rules;
    `world["components"]` with five keys (also in the severity part);
    `world["timeline"]`; the five shares; and, in `calibration["achieved"]`,
    the numbers of vehicle models and postcodes with policies and with
    claims, the first and last start date and the statistics `by_start_year`.
  - Command line: `--level 3`, the new knobs in `--set`, `start_date` in
    the policies table, `claim_date` in the claims table, and
    `postcodes.<ext>` (the `postcode_table` of the task) when the task has
    postcodes; `insbench levels` prints the new knobs.
  - Acceptance tests of the v0.3 protocol (spec §12.12) on fresh
    pre-registered worlds, `dgp_seed` 2000–2019 with `seed` = `dgp_seed`
    (owner decision, D-090): in `tests/test_acceptance.py` the level-3
    criteria L3.1–L3.3 (owner decision, D-085), the frequency at level 3 on
    1,000,000 policies and the unchanged-data checks at levels 0–2; in
    `tests/test_acceptance_drift.py` the drift criterion, every baseline
    scoring lower out of time than at random, with one drift setting per
    target chosen by the tuning rule on `dgp_seed` 0–99 (κ = −0.12,
    r_S = 0.10, r_P = 0.15; D-107, D-125). They are marked
    `v03_acceptance` and run only with `pytest --runslow --runv03` (the
    drift criterion, marked `drift`, also needs `--rundrift`), so a routine
    `pytest --runslow` does not score those worlds.
  - Benchmarks: level 3 in `score_table.py` (with `PoissonGLMM`, the
    diagnostic rows `PoissonGLM-nohc` and `PoissonGLMM-iid`, the five shares
    and the criteria lines L3.1–L3.3), in `learning_curves.py` and in
    `generation.py`; the new `benchmarks/drift_table.py`, the drift table of
    the stage report and the screen and confirmation of the drift tuning
    rule.
- Real life (v0.4; spec §13): data defects in the data that models see,
  while the truth, the claims and the evaluation stay clean, and level 4:
  - Five knobs, appended after `inflation` and off by default (D-133;
    `KNOB_NAMES` has 29 names): `missing_rate` ([0, 0.5], per eligible
    cell), `missing_mechanism` (`"MCAR"`, `"MAR"` or `"MNAR"`,
    case-sensitive, with a did-you-mean hint; `config.MISSING_MECHANISMS`),
    `error_rate` ([0, 1], per eligible cell), `duplicate_rate` and
    `exposure_error_rate` ([0, 1], per policy; owner decision, D-131). They
    change only the observed records: the world, the clean portfolio, the
    truth, the claims and the split policies do not depend on them.
    `config.DEFECT_KNOBS` names the four rates; `config.COPY_ID_OFFSET`
    (10⁹) and `config.check_copy_ids`: `make_task` refuses `n_policies` ≥
    10⁹ when `duplicate_rate` > 0 (owner decision, D-130). No new stream
    root: the defects draw from sub-streams of the sample root
    `corruption`, each created only when used (D-134).
  - The observation layer, the internal modules `insbench.corruption`
    (`observe`, `Observed`) and `insbench.missingness`, which `make_task`
    runs after the clean dataset only when a rate is positive. It reads the
    clean features, day counts and start days and nothing of the claims or
    the truth (D-135). In this order (the first three on the original
    records):
    - input errors of a validated entry system on the eligible columns
      (`driver_age`, `licence_years`, `bonus_malus`, `vehicle_age`,
      `vehicle_power`, `vehicle_brand`, `fuel`, `region`, `density`, and
      `vehicle_model` and `postcode` when present): a last-digit
      substitution kept in the range, the defaults `bonus_malus` 100 and
      `vehicle_age` 0, the sentinel 99 of `driver_age` and `vehicle_age`,
      `density` divided by 100, an adjacent level of a categorical (D-137);
    - exposure artefacts that only enlarge the recorded exposure,
      `full_term` (365 days) and `overlap` (1–83 days more), so it lies in
      (0, 448/365] while the clean exposure stays in (0, 1] (owner
      decision, D-131; D-138);
    - missing values by source block (`licence`, `history`, `vehicle`,
      `location`, `auxiliary`), whose present columns are missing together,
      with `driver_age` and `region` always observed: MCAR, MAR (given the
      clean driver age, region and start day) or MNAR (on the block's own
      clean value), each eligible column missing with probability
      `missing_rate` on average over the canonical population (D-136);
    - then zero-claim copies of the observed records, with the id
      `COPY_ID_OFFSET` + `policy_id`, right after their original (owner
      decision, D-130).

    Every defect is nested across its rate and prefix-stable in
    `n_policies`, and does not depend on `dgp_seed`.
  - Tasks with defects (owner decision, D-126): `Task.data` and both parts
    of `Task.split` hold the observed records. The split is decided on
    policies with the v0.3 draws: the training part holds every record of
    its policies, the test part only the original record of each test
    policy. `evaluate`, `evaluate_severity`, `evaluate_pure_premium`,
    `truth` and `ceilings` read the clean exposure, claim counts and truth
    of each row's policy, and the identity check compares `policy_id`,
    `claim_count` and `start_date`, not the exposure. The four integer
    columns that can be missing (`licence_years`, `bonus_malus`,
    `vehicle_age`, `vehicle_power`) are float64 iff `missing_rate` > 0. The
    new public `Task.clean_data(on)` returns the clean data of the distinct
    policies of a dataset; the `Task` repr gains a `defects:` line.
  - Baselines handle the defects internally (owner decision, D-127; the
    rules of D-141 in the internal module `insbench/baselines/_defects.py`):
    a numeric value outside `FEATURE_RANGE` counts as missing; the
    regressions impute the lower median or the exposure-weighted mode of the
    training rows and append merged indicators `missing[<col>]` that have a
    training claim; a missing `vehicle_model` or `postcode` takes its
    parent's effect; LightGBM reads NaN natively; every baseline caps the
    exposure at 1; unknown labels still raise; the rules never warn. On data
    without defects every baseline gives its v0.3 results, bit for bit.
    `coefficient_recovery` refuses a task with any defect knob above 0.
  - Level 4 (`real_life`) is available (D-139, values provisional, D-132):
    the level-3 preset plus `tail_prob` 0.05, `tail_alpha` 2.5,
    `covariate_drift` 0.5, `concept_drift` 0.25 (a level trend of −0.03 per
    year), `inflation` 0.03, `missing_mechanism` `"MNAR"`, `duplicate_rate`
    0.01 (below the freMTPL2 bound 0.0137, D-132), `exposure_error_rate`
    0.0124 (the expected share of recorded exposures above 1 equals
    freMTPL2's 0.181 %, D-138), and `missing_rate` and `error_rate` chosen
    by the tuning rule of D-140 on `dgp_seed` 0–99: 0.10 and 0.045 (candidate 7,
    the first confirmed; `missing_rate` is at its cap).
  - The card has schema version 4 (D-142): the 29 knobs; the new
    keyword-only last field `Card.corruption`, `None` without defects,
    otherwise the order of the defects and, per defect, its rate, columns,
    forms, blocks and streams, with `missing["dtypes"]` as the schema for
    `pandas.read_csv`; and the last key `observed` of
    `calibration["achieved"]` (`n_rows`, `n_copies`, `missing`, `errors`,
    `exposure`, `recorded_frequency`), `None` without defects. Every other
    statistic of `achieved` stays one of the clean portfolio.
  - Command line (D-142): on a task with defects `policies.<ext>` holds the
    observed records, `truth.<ext>` one row per record, and the new
    `policies_clean.<ext>` the clean policies (the bytes of the
    `policies.<ext>` of the task with every defect knob at 0); CSV writes
    the four integer columns that can be missing as integers, with an empty
    field for NaN; `--level 4` and the new knobs in `--set`; `insbench
    levels` prints them.
  - Tests (D-143): a property test with the defect knobs on (levels 0–4)
    and the v0.3 property test with them at 0, a stream spy, the AST,
    signature and structural oracle-safety tests, the forms, masks, rates,
    nesting and prefix stability of each defect, and golden snapshots of the
    four mechanisms (see Data changes). Acceptance tests of the v0.4
    protocol (spec §13.12) on fresh pre-registered worlds, `dgp_seed`
    3000–3019 with `seed` = `dgp_seed` (owner decision, D-129), in
    `tests/test_acceptance_v04.py`: A2, A3, L4.1–L4.3 and the frequency
    check at level 4, marked `slow` and `v04_acceptance` and run only with
    `pytest --runslow --runv04`. Results (2026-12-17): all 22 tests pass;
    L4.2 holds in 20 of 20 worlds for each of the six models (smallest drop
    0.033, `PoissonGAM` without hc), L4.3 in every world, no unexpected
    warning; 16 min 19 s and a peak of 6.1 GB on a 10-core laptop (spec
    §13.12).
  - Benchmarks: level 4 in `generation.py` (with the time of the
    observation layer; 2.65 s and 1,171 MB at 1,000,000 policies on a
    loaded laptop), in `score_table.py` (each world and its twin, three
    Scores per model, the L4.1–L4.3 lines), in `learning_curves.py` and in
    `realism.py` (a table of the realised defects against their knobs), and
    `--levels 4` in `drift_table.py` (reported only); the new
    `benchmarks/level4_tuning.py` (`candidates`, `screen`, `confirm`,
    `summary`), the tuning rule of the level-4 preset (D-140).

#### Changed

- Project overview amended with the owner's approval: stream keys include the
  domain, seeds stop below 2**128, invariant 1 accounts for the numpy version,
  Python ≥ 3.11, orthogonalised components (since the revision of 2026-12-12
  only `inter`, D-051; D-063, approved by the owner on 2026-12-12,
  residualises it only on the additive functions of its own features), Score
  relative to the best constant, coefficient
  recovery via a joint Wald test, λ no longer rounded, exposure in days, new
  knobs `full_year_share` and `step_share`. See `docs/decisions.md`.
- Revision after the design review of v0.1, approved by the owner on
  2026-12-12:
  - The project overview is in English and describes the revision (D-062).
  - Levels are defined by what they add, not by an expected winner:
    `LevelPreset.structure` and the `structure` column of `list_levels()`
    replace `expected_winner`. The descriptions of levels 1 and 2 say
    "monotone and U-shaped effects … part of which a linear predictor cannot
    follow" and "monotone step functions" (D-057).
  - Acceptance criteria are class ceilings: level 0 linear ceiling
    ≥ 1 − 1e-6 with `PoissonGLM` Score ≥ 0.95 and Wald p ≥ 0.001; level 1
    additive ceiling ≥ 0.98 and additive − linear ≥ 0.08; level 2
    1 − additive ≥ 0.08; each in every acceptance world, with `seed` =
    `dgp_seed`. Baseline rankings are reported as results, not criteria
    (D-057, D-058).
  - `dependence_strength`, in [0, 1], is for each of the five coupled
    features of the DAG separately the probability that a policy's value
    follows its actual parent (was a multiplier of every coupling in
    [0, 2]); the marginals of the ten DAG features no longer depend on it,
    while the odd noise features (correlation 0.5 `dependence_strength` with
    their base feature) change their marginal shape with it (D-055).
  - `weights` and `step_share` are nominal weights, not variance shares; the
    shares are measured on the reference sample (D-051).
  - When the weight of `lin` is below 1, `Card.linear_coefficients` are
    those of the `lin` component alone, not the linear part of the truth:
    `nonlin` has a linear part of its own.
- `inter` is residualised only on the intercept and the additive functions
  of the features of its own terms, not on the whole linear design and
  `z_nonlin`: a feature in no interaction term now moves log λ by exactly
  its main effect, in its guaranteed direction (before, at level 2 it could
  move the other way). The interaction share is 1 minus the R² of log λ on
  the additive class design. The card's `inter` section no longer has
  `on_nonlin` and `nonlin_share`; `schema_version` stays 1 (D-063).
- Version `0.1.0.dev0`; `0.2.0.dev0` for the development of v0.2;
  `0.3.0.dev0` for the development of v0.3; `0.4.0.dev0` for the
  development of v0.4.
- Doctests of the baseline models are skipped, not failed, when the
  `baselines` extra is not installed (a `conftest.py` at the repository root).
- v0.2: `Card.schema_version` is 2; cards of schema version 1 are refused
  with a message that says how to regenerate them. The correlation reported
  for a truth that is constant on the reference sample is 0, not NaN. The
  Gini stays finite for weights near the smallest float. CI installs the
  `parquet` extra in the Python 3.14 cells of the test matrix and in the
  nightly jobs; the core-only job checks that pyarrow is absent.
- Project overview amended with the owner's approval of 2026-12-15 for v0.3
  (D-084 to D-091): the two weight knobs and the hc columns of the reference
  sample (amends D-056), the level-3 criteria, dates outside `X` and the
  period truth (hard invariant 4), renewals and cancellations deferred,
  `postcode_table`, the baselines of v0.3, the acceptance worlds 2000–2019
  and provisional constants.
- v0.3: `Card.schema_version` is 3; cards of schema 1 and 2 are refused with
  the message that says how to regenerate them. `list_levels()` gains the
  eight knob columns (the two counts as `Int64`), and its row 3 is
  available. `FUTURE_KNOBS` keeps only the four data-quality knobs of v0.4,
  so `inflation` is no longer refused. `world["reference"]["shares"]` has
  five keys; at levels 0–2 the three v0.2 values are unchanged and the two
  new ones are 0. `Dataset` equality and pickling include `start_date`, and
  `Task` checks the start dates of a dataset passed as `on` when it has
  them. `SPLIT_KINDS` is `("random", "out_of_time")`.
- v0.3: on the sparse engine (only with hc columns in `X`), the rule of
  D-045 is applied in one pass with one warning that names the first 10
  columns, and linearly dependent columns get the coefficient 0 with NaN
  rows of the covariance (D-099 amends D-045). Without hc columns
  `PoissonGLM` and `PoissonGAM` run the v0.2 statsmodels path, with the
  results of v0.2.
- v0.3 benchmarks and CI: `realism.py` also refuses the worlds 2000–2019 and
  the sample seed of any acceptance world; `score_table.py` and
  `learning_curves.py` refuse the sample seed of an acceptance world on
  other worlds, record a refused or failed fit as a NaN Score with its
  message and count the warnings of each fit; `score_table.py` lines store
  the resolved knobs. pytest has the options `--runv03` and `--rundrift` and
  the markers `v03_acceptance` and `drift`; the nightly workflow has a job
  `drift` (timeout 240 min) for the drift criterion. Both nightly jobs pass
  `--runv03`, since the settings are fixed and recorded (D-098, D-107,
  D-125).
- Owner decisions of 2026-12-16 for v0.4 (D-126 to D-132): the data model
  and public API of tasks with defects, the baselines that handle defects,
  renewals and cancellations deferred again (amends D-087 in timing only;
  their designs are recorded in spec §11), the acceptance worlds 3000–3019,
  duplicates as zero-claim copies, the knob `exposure_error_rate` with a
  recorded exposure above 1 (amends the overview's exposure property: the
  clean exposure lies in (0, 1], the recorded exposure in (0, 448/365]),
  and freMTPL2 aggregates as calibration sources.
- v0.4: `Card.schema_version` is 4; cards of schema 1–3 are refused with
  the message that says how to regenerate them. `FUTURE_KNOBS` is empty (its
  mechanism stays), so the four data-quality knobs no longer raise
  `NotImplementedError`. `list_levels()` gains the five knob columns, and
  its row 4 is available. A task pickled by insbench 0.3 does not load in
  0.4: its knobs lack the five new ones.
- v0.4 baselines (owner decision, D-127; amends spec §8.6, §10.8 and
  §12.10): a missing value no longer raises `ValueError` but is handled by
  the defect rules; the Poisson offsets, the LightGBM `init_score`, label and
  weights, and `Null` use the exposure capped at 1; the GAM knots read the
  valid training values. On data without defects nothing changes.
- v0.4 benchmarks and CI: on the worlds 3000–3019 `score_table.py` and
  `learning_curves.py` run only the v0.4 protocol (level 4, `seed` =
  `dgp_seed`, no overrides), `drift_table.py` and `realism.py` refuse them,
  and every tool refuses their sample seeds on other worlds;
  `level4_tuning.py` refuses every seed outside 0–99. `generation.py`
  measures levels 0–4 by default. pytest has the option `--runv04` and the
  marker `v04_acceptance`; the nightly workflow has a job `v04` for the v0.4
  acceptance tests.

#### Fixed

- Class ceilings: Newton's method stops when the step changes log μ by less
  than 1e-10 on every policy, not when every coefficient of the step is
  below it. A column with tiny entries kept the step above the tolerance at
  the rounding floor, so a converged projection could raise `RuntimeError`
  (found on a 26-policy level-2 dataset; whether it did depended on the
  numpy/scipy version).
- README: the drift example prints the Scores that the code gives (0.901 at
  random and 0.683 out of time under drift); the text showed 0.944 and
  0.867, which neither the v0.3 nor the v0.4 code reproduces.

#### Data changes

- First release that generates data: features, noise features, exposure,
  true frequencies and claim counts for levels 0–2.
- The standardised summands of `nonlin` and `inter` are saturated with
  `3·tanh(v/3)`, so that no small group of policies carries most of the
  signal (D-027); for a smooth shape the saturation acts on its B-spline
  coefficients (D-052).
- Generator revision of 2026-12-12 (D-051 to D-059):
  - Levels 1 and 2: the truth changed (shape-constrained `nonlin` without
    residualisation, the new driver-age valley, monotone steps of
    `vehicle_age` and `bonus_malus` only, signed interaction terms), so
    `lambda_true` and the claim counts differ at the same inputs. Level 1
    uses `signal_strength` 0.6 and weights (0.1, 0.9, 0) (D-053).
  - Level 0 and every feature, noise feature and exposure at
    `dependence_strength` 1 are unchanged bit for bit.
  - Features and noise features at `dependence_strength` below 1 changed
    (D-055).
  - The reference sample is canonical (`dependence_strength` 1,
    `full_year_share` 0.25), so a world built with other values of these
    knobs has a different truth than before: that of the same world at the
    preset values (D-056).
  - Level 2 once more after the review (D-063): `inter` is residualised only
    on additive functions of the features of its terms, so `lambda_true` and
    the claim counts change again at the same inputs. Levels 0 and 1,
    features, noise features and exposure are unchanged. The card's `inter`
    section has no `on_nonlin` and `nonlin_share`.
- Golden snapshots `tests/golden/data/world_l{0,1,2}_d{0,1,2}.json` (levels
  0–2 × `dgp_seed` 0–2, 5,000 policies, `seed` 0), generated with numpy 2.5.3
  and reproduced unchanged with numpy 2.1.0 and pandas 2.2.3; the level-1 and
  level-2 snapshots were regenerated after the revision, and the level-2
  snapshots again after D-063 (λ and claim counts only); they reproduce on
  numpy 2.1.0 and 2.5.x.
- v0.2 adds claim amounts, `mu_true` and `pp_true`. The policies table, the
  true frequency, the claim counts and the split are unchanged for every
  value of the six severity knobs; the v0.1 world snapshots are
  byte-identical. The raw-stream and primitive snapshots gain entries for
  the new streams and the amount draw (additions only), and new snapshots
  `tests/golden/data/severity_*.json` pin the true severity and the claims
  (D-077).
- With the eight new knobs at their defaults, as at the presets of levels
  0–2, v0.3 changes no generated value (spec §12): `X`, exposure,
  `lambda_true`, `mu_true`, `pp_true`, the claim counts, the columns
  `policy_id`, `claim_id` and `amount` of the claims table and the random
  split are bit-identical to v0.2. Additions (owner decision, D-086): the field
  `Dataset.start_date` with the column `start_date` of the policies table,
  and the column `claim_date` of the claims table, drawn from the two new
  sample streams `timeline` and `claim_times`, on which no existing draw
  depends. The card changes its layout (schema 3), not its data values.
- Golden snapshots of v0.3, additions only (D-077), generated with numpy
  2.5.3: every existing file is byte-identical except
  `tests/golden/data/rng_raw_streams.json`, which gains the entries of the
  nine new stream roots for both of its seeds (its existing entries are
  byte-identical; its `meta` line changes). New files:
  - `world_l3_d{0,1,2}.json` and `severity_l3_d{0,1,2}.json`: the level-3
    preset, `dgp_seed` 0–2, 5,000 policies, `seed` 0 (both parts of the
    random split with every column of `X`, exposure, claim counts and λ;
    `mu_true`, `pp_true` and the claims with `claim_date`);
  - `timeline_l{0,2,3}_default.json`: start days, claim day offsets and
    both parts of `split("out_of_time", 0.2)` at the presets;
  - `geography_n{200,2000,5000}.json`: `postcode_table`;
  - `vehicle_models_n{24,400,2000}.json`: the catalogue's labels and models
    per brand;
  - `spatial_field_n{200,2000,5000}_d0.json`: the spatial field of
    `dgp_seed` 0 at three (`n_postcodes`, `spatial_range`) settings;
  - `timeline_l{0,2,3}_drift.json` (spec §12.9), written after the tuning
    of the level trend κ (D-107, D-125) at κ = −0.12: the preset with
    `covariate_drift` 1, `concept_drift` 1 and `inflation` 0.1, `dgp_seed`
    0, 5,000 policies, `seed` 0 (start days, every column of `X`,
    exposure, claim counts, `lambda_true`, `mu_true` and `pp_true`, the
    claims table with `amount` and `claim_date`, and both parts of
    `split("out_of_time", 0.2)`).
- With the five new knobs at their defaults, as at the presets of levels
  0–3, v0.4 changes no generated value (spec §13, criterion A1): `X`
  (values and dtypes), exposure, start dates, `lambda_true`, `mu_true`,
  `pp_true`, the claim counts, the claims table, both splits, the truth
  table, the ceilings, every baseline result and the tables written by
  `insbench generate` are bit-identical to v0.3, and no `corruption/*`
  stream is created. The card changes its layout (schema 4: five knob keys,
  `corruption` and `calibration["achieved"]["observed"]` `None`), not its
  data values. A task with a positive defect knob, level 4 included, is new
  data.
- Golden snapshots of v0.4, additions only (D-077), generated with numpy
  2.5.3: every existing file is byte-identical, `rng_raw_streams.json`
  included (`git diff --stat` lists only the new files). New files, written
  by `tests/golden/test_golden_corruption.py` (`dgp_seed` 0, `seed` 0,
  5,000 policies):
  - `missing_l3_mcar.json`, `missing_l3_mar.json`, `missing_l3_mnar.json`:
    the level-3 preset with `missing_rate` 0.2 and each mechanism (the
    positions of the missing cells of every eligible column and
    `achieved["observed"]["missing"]`);
  - `errors_l3.json`: the level-3 preset with `error_rate` 0.3 (the
    positions and observed values of the changed cells of every eligible
    column and `achieved["observed"]["errors"]`);
  - `duplicates_l2.json`: the level-2 preset with `duplicate_rate` 0.3,
    `error_rate` 0.05 and `missing_rate` 0.1 (the record ids of `task.data`
    and of both parts of `split("random")`);
  - `exposure_l2.json`: the level-2 preset with `exposure_error_rate` 0.3
    (the positions, forms and recorded days of the changed policies and
    `achieved["observed"]["exposure"]`);
  - the level-4 snapshots, written after the tuning of the level-4 preset
    (D-139, D-143): `world_l4_d{0,1,2}.json`, `severity_l4_d{0,1,2}.json` and `corruption_l4_d{0,1,2}.json`; their float NaN is written as null
    (`tests/golden/_golden.py`, additive: no other file changed).
