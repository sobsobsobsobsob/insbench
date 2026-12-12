# Changelog

All notable changes to insbench are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

**Data changes.** Before 1.0, any change that alters generated data for the
same insbench inputs (parameters and seeds) is listed under "Data changes" in
the release where it happens (invariant 8). After 1.0, generated data does not
change within a major version.

## [Unreleased]

### Added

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
- Documentation: `docs/spec.md` (data generating process and evaluation for
  v0.1), `docs/decisions.md`, `docs/calibration.md`.
- Claim frequency (v0.1). The public API is `make_task`, `list_levels`, `Task`,
  `Dataset`, `Report` and `Card`, with the baseline models in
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
  `nonlin` (random smooth shapes and, at level 2, step functions) and `inter`
  (pairwise or three-way interactions that no additive model can represent),
  orthogonalised and mixed with exact variance shares `weights`. The intercept
  is calibrated so that the exposure-weighted mean frequency on the reference
  sample equals `target_freq`. A world depends only on the knobs and
  `dgp_seed`.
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
  `dgp_seed` 1000–1019) and benchmarks: `benchmarks/generation.py` (time and
  peak memory of 1,000,000 policies per level) and `benchmarks/score_table.py`
  (per-world Score tables).
- CI: the test matrix and the minimum-versions job install the `baselines`
  extra (with libomp on macOS for LightGBM); a core-only job checks that
  insbench works without it; the nightly job runs the acceptance tests.

### Changed

- Project overview amended with the owner's approval: stream keys include the
  domain, seeds stop below 2**128, invariant 1 accounts for the numpy version,
  Python ≥ 3.11, orthogonalised components, Score relative to the best
  constant, coefficient recovery via a joint Wald test, λ no longer rounded,
  exposure in days, new knobs `full_year_share` and `step_share`. See
  `docs/decisions.md`.
- Version `0.1.0.dev0`.
- Doctests of the baseline models are skipped, not failed, when the
  `baselines` extra is not installed (a `conftest.py` at the repository root).

### Data changes

- First release that generates data: features, noise features, exposure,
  true frequencies and claim counts for levels 0–2.
- The standardised summands of `nonlin` and `inter` are saturated with
  `3·tanh(v/3)`, so that no small group of policies carries most of the signal
  (D-027, awaiting the owner's approval).
- Level 1 uses `signal_strength` 0.45 instead of 0.6 (D-028, awaiting the
  owner's approval).
- Golden snapshots `tests/golden/data/world_l{0,1,2}_d{0,1,2}.json` (levels
  0–2 × `dgp_seed` 0–2, 5,000 policies, `seed` 0), generated with numpy 2.5.3
  and reproduced unchanged with numpy 2.1.0 and pandas 2.2.3.
