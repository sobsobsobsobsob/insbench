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
- `Card.schema_version` (1 in v0.1, 2 from v0.2; see Changed), the first key
  of a card; a card with another
  version, or without the key, is refused (D-060).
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

### Changed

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
- Version `0.1.0.dev0`; `0.2.0.dev0` for the development of v0.2.
- Doctests of the baseline models are skipped, not failed, when the
  `baselines` extra is not installed (a `conftest.py` at the repository root).
- v0.2: `Card.schema_version` is 2; cards of schema version 1 are refused
  with a message that says how to regenerate them. The correlation reported
  for a truth that is constant on the reference sample is 0, not NaN. The
  Gini stays finite for weights near the smallest float. CI installs the
  `parquet` extra in the Python 3.14 cells of the test matrix and in the
  nightly jobs; the core-only job checks that pyarrow is absent.

### Fixed

- Class ceilings: Newton's method stops when the step changes log μ by less
  than 1e-10 on every policy, not when every coefficient of the step is
  below it. A column with tiny entries kept the step above the tolerance at
  the rounding floor, so a converged projection could raise `RuntimeError`
  (found on a 26-policy level-2 dataset; whether it did depended on the
  numpy/scipy version).

### Data changes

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
