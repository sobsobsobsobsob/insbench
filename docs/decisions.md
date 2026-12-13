# Decision log

Format: date · decision · alternatives considered · rationale. Newest entries at
the bottom. Entries marked **owner-approved** change the project overview and
were agreed with the product owner; the others are agent decisions within the
overview's "decide independently" rules.

---

## D-001 · 2026-10-08 · Working name `insbench`

- **Decision:** keep `insbench` as the package and import name. The final name
  remains an open question for the owner.
- **Checked:** `insbench`, `ins-bench`, `insurance-bench`, `insurbench` are all
  unregistered on PyPI (HTTP 404 on the JSON API). On GitHub the only repository
  with that name is `chasercodeio/INSBench` (cell-nucleus segmentation, 0 stars,
  last updated 2024-03), unrelated and inactive.
- **Rationale:** the name is free; renaming before the first release is cheap
  because stream keys do not include the package name.

## D-002 · 2026-10-08 · Code license MIT, data CC0 — owner-approved

- **Alternatives:** Apache-2.0 for code.
- **Rationale:** MIT matches the closest related projects and is the overview
  default. Copyright is held by "The insbench contributors"; the owner can
  replace it with a person or organisation.

## D-003 · 2026-10-08 · English for code, docstrings, README and docs — owner-approved

Amended by D-062: `docs/PROJECT_OVERVIEW.md` is in English too, by the
owner's instruction of 2026-12-12.

- **Alternatives:** Russian.
- **Rationale:** international audience. `docs/PROJECT_OVERVIEW.md` stays in
  Russian as the owner's source document.

## D-004 · 2026-10-08 · Private GitHub repository

- **Decision:** `github.com/sobsobsobsobsob/insbench`, private.
- **Alternatives:** public from the start.
- **Rationale:** making the repository public is a public action that requires
  the owner's confirmation. Note that on a private repository macOS and Windows
  CI minutes are billed with multipliers, so CI runs on pull requests and on
  `main` only, not on every branch push.

## D-005 · 2026-10-08 · Python ≥ 3.11, CI on 3.11–3.14 — owner-approved

- **Alternatives:** Python ≥ 3.10 with CI on 3.10–3.13 (original overview).
- **Rationale:** Python 3.10 reaches end of life in October 2026, and current
  numpy (≥ 2.3), scipy (≥ 1.16) and pandas 3 do not support it, so "3.10 with the
  latest numpy" cannot be tested. numpy ≥ 2.5 and scipy ≥ 1.18 already require
  Python ≥ 3.12, so on 3.11 CI exercises an older numpy (2.4.x), which widens
  the range of numpy versions under test. Python 3.15 is released; adding it to
  the matrix is an open question.

## D-006 · 2026-10-08 · Dependency ranges

- **Decision:** `numpy>=2.1,<3`, `scipy>=1.14.1`, `pandas>=2.2.3`. A CI job
  installs the lower bounds (`uv pip install --resolution lowest-direct`) on all
  three OSes with Python 3.11; the main matrix installs the latest versions.
- **Alternatives:** numpy 1.x support; tighter upper bounds on numpy minors.
- **Rationale:** numpy 2 fixes the integer default (int64 on Windows) and the
  type-promotion rules (NEP 50), both relevant to bitwise reproducibility. An
  upper bound per numpy minor would break installs at every numpy release; the
  golden tests at both ends of the range, plus a nightly pre-release job, detect
  a numpy release that changes a sampler. Verified locally: the golden
  snapshots match on numpy 2.1.0 (Python 3.11) and 2.5.3 (Python 3.12).

## D-007 · 2026-10-08 · Invariant 1 accounts for numpy — owner-approved

- **Decision:** "same insbench version + same parameters and seeds + numpy within
  the supported range = same data". The numpy version is recorded in the world
  card.
- **Alternatives:** own samplers built on `Generator.random()` (inverse CDFs),
  independent of numpy's distribution code.
- **Rationale:** numpy guarantees only the raw bit streams (NEP 19). Own samplers
  are slower and would still depend on `scipy.special`. Golden tests on the
  distribution primitives (`tests/golden/test_golden_rng.py`) turn a silent change
  into a CI failure.

## D-008 · 2026-10-08 · Stream keys — owner-approved

- **Decision:** `SeedSequence(entropy=seed, spawn_key=(domain, crc32(root),
  crc32(sub), ...))` with `domain` 0 for world streams (`dgp_seed`) and 1 for
  sample streams (`seed`); roots are registered in `insbench.rng.STREAMS`
  (append-only), sub-names are free-form; seeds are limited to `[0, 2**128)`;
  the bit generator is `PCG64DXSM`, named explicitly; `crc32` is kept.
- **Alternatives:** the original `spawn_key=(crc32(name),)`; a 64/128-bit hash
  instead of crc32; `default_rng`.
- **Rationale:**
  - Without a domain, `dgp_seed == seed` (the default 0/0) makes equally named
    world and sample streams identical; in particular the portfolio would be a
    prefix of the reference sample.
  - Sub-names give per-feature streams, so adding a feature or a noise column
    never shifts the others.
  - `SeedSequence` pads the seed to four 32-bit words only when it is shorter;
    for seeds ≥ 2**128 the seed and spawn key can trade words. Verified on numpy
    2.5.3: `SeedSequence(0, spawn_key=(1, k))` equals
    `SeedSequence(2**128, spawn_key=(k,))`. Below 2**128 the encoding is
    injective because every key element is below 2**32. 128 bits are enough for
    hidden v1.0 seeds.
  - `default_rng`'s bit generator may change between numpy releases.
  - crc32 collisions among a few dozen registered names are checked by a test.

## D-009 · 2026-10-08 · Flat package layout

- **Decision:** `insbench/` at the repository root, as in the overview.
- **Alternatives:** `src/` layout.
- **Rationale:** follows the overview; CI installs the package in editable
  mode and checks `__version__` against the installed metadata.

## D-010 · 2026-10-08 · Extras added together with their code

- **Decision:** v0.0 declares only the `dev` extra; `baselines` (statsmodels,
  patsy, lightgbm) and `polars` arrive in v0.1 with the code that uses them.
- **Rationale:** every declared extra is then installed and tested in CI.

## D-011 · 2026-10-08 · Golden-file format

- **Decision:** one JSON file per case in `tests/golden/data`, one line per
  column. Exact columns (integer, boolean, categorical, string) are stored as a
  SHA-256 of a canonical byte form (values only: independent of int width,
  category order and codes) plus a five-value preview; float columns are stored
  in full and compared with `rtol=1e-10`. Rewritten only with
  `pytest --update-golden`, and every data change goes into CHANGELOG.
- **Alternatives:** `.npz` files (binary, noisy diffs because zip timestamps change);
  hashes of floats (cannot express a tolerance).
- **Rationale:** platform-independent, diff-friendly, and a failure names the
  column that changed.

## D-012 · 2026-10-08 · Test conventions

- **Decision:** hypothesis runs derandomized in CI (`HYPOTHESIS_PROFILE=ci`);
  tests marked `slow` run only with `--runslow` (nightly CI and before
  releases); warnings are errors; docstring examples run as doctests; coverage
  of the package must stay ≥ 90 %.
- **Rationale:** the overview requires tests that never flake.

## D-013 · 2026-10-08 · Randomness hygiene enforced by an AST test

- **Decision:** `tests/test_hygiene.py` rejects the built-in `hash()`, the stdlib
  `random` module, `default_rng`, and any use of `numpy.random` outside `rng.py`
  except the `Generator` type.
- **Alternatives:** ruff's banned-API rule.
- **Rationale:** ruff cannot ban a builtin; one mechanism covers all cases.

## D-014 · 2026-10-08 · ruff does not format the overview

- **Decision:** `docs/PROJECT_OVERVIEW.md` is excluded from ruff.
- **Rationale:** ruff ≥ 0.16 formats Python code blocks inside Markdown and
  rewrote the owner's API samples.

## D-015 · 2026-10-08 · No rounding of λ before sampling counts — owner-approved

- **Decision:** drop "round λ to 12 significant digits". `lambda_true` is exactly
  the λ used to sample counts.
- **Rationale:** rounding is discontinuous: two platforms that differ by a few
  ulp still round differently near a bin edge (probability ~1e-4–1e-3 per
  policy). And it is not needed: numpy's Poisson sampler changes a count only
  if a uniform falls within ~1e-16 of a threshold, so ulp-level differences in
  λ almost never change counts. Golden tests on the full OS × numpy matrix are
  the actual safeguard.

## D-016 · 2026-10-08 · Components orthogonalised on the reference sample — owner-approved

Superseded in part by D-051: `nonlin` is no longer residualised on the `lin`
design, so the weights are nominal, not variance shares; the shares are
measured on the reference sample. `inter` stayed residualised as below
until D-063 (next note).

Revised by D-063 for `inter`: it is residualised only on the intercept and
the additive functions of the features of its own terms, not on the `lin`
design or `z_nonlin`, so it is orthogonal only to those functions.

- **Decision:** `nonlin` is residualised on the `lin` design; `inter` on the
  `lin` design, `z_nonlin` and additive spline bases of the features involved;
  then each is standardised. The weights `w_k` become exact variance shares of η
  on the reference sample. See spec §5.
- **Alternatives:** normalise only by `sd_ref(η)` (original).
- **Rationale:** without orthogonalisation the components are correlated (a U
  shape in age has a linear part; a product of dependent features has main
  effects), so part of the "non-linearity" is captured by a GLM and part of the
  "interaction" by a GAM. That shrinks the gaps the level criteria require and
  makes `w` mean something other than stated.

## D-017 · 2026-10-08 · Score reference is the best constant on the truth — owner-approved

- **Decision:** `Score = 1 − Excess(model) / Excess(c*)` with
  `c* = Σ e λ / Σ e` over the evaluated set.
- **Alternatives:** train-set frequency (original; `evaluate(pred, on=test)`
  never sees the train set); remembering the last split inside `Task`
  (stateful); a `train=` argument.
- **Rationale:** `c*` minimises Excess over all constants, needs only the
  evaluated set, and is deterministic. Score 0 now means "as good as the best
  possible constant"; the `Null` baseline, fitted on train, scores slightly
  below 0.

## D-018 · 2026-10-08 · Coefficient recovery outside `evaluate`; Wald criterion — owner-approved

- **Decision:** `Report` has no `coef_recovery`. `insbench.baselines` provides
  a coefficient-recovery helper that compares fitted GLM coefficients with the
  true coefficients from the card. The v0.1 criterion "every coefficient within
  2 SE" becomes "robust joint Wald test p ≥ 0.001 in each of the 20 acceptance
  worlds".
- **Rationale:** `evaluate` receives predictions, not coefficients. With about
  40 coefficients, even a perfect generator puts all of them within 2 SE with
  probability ≈ 0.95⁴⁰ ≈ 13 %. The Wald test has a false-failure rate of
  about 2 % across 20 worlds and still detects any real bias (p ≈ 0 at 200,000
  policies).

## D-019 · 2026-10-08 · Gini and calibration definitions

- **Decision:** the concentration curve has cumulative exposure on the x-axis
  and cumulative expected claims `e·λ` on the y-axis, policies sorted by
  decreasing prediction, tied predictions merged into one segment. Calibration
  deciles are exposure-weighted quantiles of λ̂.
- **Rationale:** with exposure on the x-axis, sorting by the true λ is optimal
  (rearrangement inequality), so `gini_ratio ≤ 1`. Merging ties gives a
  constant prediction a Gini of exactly 0 instead of one that depends on row
  order.

## D-020 · 2026-10-08 · Feature distributions are the same in every world (v0.1)

- **Decision:** the feature DAG and its parameters are fixed (spec §4) and
  depend only on knobs; `dgp_seed` changes the risk functions only.
- **Alternatives:** sample the DAG parameters per world.
- **Rationale:** feature distributions are calibration targets; cards stay
  small; published test features of hidden v1.0 worlds reveal nothing about
  `dgp_seed`.

## D-021 · 2026-10-08 · Exposure in whole days, independent of features (v0.1)

- **Decision:** exposure = days / 365 with days ∈ {1, …, 365}; a full year with
  probability `full_year_share` (new v0.1 knob), otherwise a Beta-distributed
  partial term. `target_freq` is exposure-weighted: β₀ makes Σ e λ / Σ e on the
  reference sample equal `target_freq`.
- **Rationale:** the overview mentions exposure knobs but did not list them, and
  dates arrive only in v0.3. Day counts are realistic and reproducible bit for
  bit (division is correctly rounded on every platform). Exposure weighting
  makes the calibration target equal what the acceptance test measures
  (ΣN/Σe), even after exposure starts depending on features in v0.3.

## D-022 · 2026-10-08 · Level 1 uses smooth shapes only — owner-approved

Amended by D-051, D-057 and D-059: `step_share` is a nominal weight within
`nonlin`, not a variance share; levels have no expected winner; step
functions exist for `vehicle_age` and `bonus_malus` only. Level 1 still has
no steps.

- **Decision:** step functions in `nonlin` are controlled by a new knob
  `step_share` (variance share of steps within `nonlin`): 0 at level 1, 0.3 at
  level 2. Spline knots of the DGP are random per world and do not coincide with
  the knots of `PoissonGAM`.
- **Rationale:** steps favour tree models, which contradicts "GAM wins at level
  1"; aligned knots would rig the GAM win.

## D-023 · 2026-10-08 · Pre-registered acceptance worlds

Extended by D-058: each acceptance world draws its portfolio with `seed` =
`dgp_seed`.

- **Decision:** presets are tuned on `dgp_seed` 0–99; acceptance criteria are
  evaluated on `dgp_seed` 1000–1019, which are not used while tuning.
- **Rationale:** tuning presets on the acceptance worlds would overfit the test
  (invariant 9, honest tests).

## D-024 · 2026-10-08 · Degenerate knob values

- **Decision:** `frailty_var = 0` means Θ ≡ 1 and no frailty draws; components
  with zero weight are not evaluated and their streams are not used;
  `signal_strength` must be > 0; `w_inter > 0` requires `n_interactions ≥ 1`.
  A knob from a future version raises `NotImplementedError` whenever it is
  present in `overrides`, even at its default value.
- **Rationale:** avoids Gamma(∞, 0), division by a zero standard deviation and a
  0/0 Score.

## D-025 · 2026-10-08 · The GLM design equals the `lin` design

- **Decision:** `lin` uses fixed transforms (log for `bonus_malus` and
  `density`, linear for the other numeric features, one-hot for `vehicle_brand`,
  `fuel`, `region`; `area` is not used in the truth). `PoissonGLM` uses the same
  design.
- **Rationale:** level 0 promises "GLM ≈ oracle"; that holds only if the GLM
  can represent `lin` exactly. Estimated Score at level 0 ≈ 0.99 (spec §9).

## D-026 · 2026-12-11 · mypy and untyped libraries

- **Decision:** pandas, scipy, statsmodels and patsy ship no type information
  that mypy in strict mode can use. `pyproject.toml` sets
  `ignore_missing_imports` for them, so their objects are `Any` inside
  insbench, and every result taken from them is wrapped with
  `np.asarray(..., dtype=...)` before it is used further. numpy and lightgbm
  are typed and are checked normally.
- **Alternatives:** stub packages (`pandas-stubs`, `scipy-stubs`) as dev
  dependencies.
- **Rationale:** stubs track library versions, and insbench supports two major
  versions of pandas (2.2 and 3); they also produce hundreds of strictness
  errors that say nothing about insbench. Converting to typed numpy arrays at
  the boundary keeps the checked code typed where it matters.

## D-027 · 2026-12-12 · Saturation of standardised summands

Status: deviates from the overview; awaits the owner's approval.

Superseded in part by D-052: a smooth shape of `nonlin` is saturated on its
standardised B-spline coefficients, not on its values. The measurements, the
residual effect and the rationale's "exact variance shares" below describe
the construction before D-051; current tails are in D-061, the corners of
the box in D-051. The design of the revision that the owner approved on
2026-12-12 keeps the saturation.

- **Decision:** every standardised summand of `nonlin` and `inter` passes
  through `sat(v) = 3·tanh(v/3)` and is standardised again on the reference
  sample R before it is weighted: each smooth shape, each step function, and
  each standardised interaction product (`std(sat(std(·)))`). Each interaction
  factor is also saturated, without a second standardisation: a numeric factor
  is `sat((t_j − c_j)/σ_j)` with `c_j`, `σ_j` the mean and population standard
  deviation of `t_j` on R; a categorical factor is `sat` of its N(0, 1) level
  scores after these are standardised over the policies of R. A saturated
  factor therefore has a mean slightly below 0 and a standard deviation below 1
  on R (for `bonus_malus` at level 2, `dgp_seed` 1: mean −0.05, sd 0.84). The
  limit 3 is `insbench.components._numerics.SATURATION`. Level 0 (`lin` only)
  is not affected.
- **Effect:** without saturation, as spec §5.3–5.4 first specified the
  components, a few policies carried most of the signal at levels 1 and 2.
  Standardised shapes reached +16 sd (`bonus_malus` 230), +7 sd
  (`driver_age` 18) and −14 sd (`density` at its lower bound); products of
  interaction factors were heavier still; λ reached 39 claims a year in some
  worlds; and the 0.1 % of policies with the largest contribution carried up to
  a third of Excess(c*), so that Scores measured the fit on a handful of
  policies. With saturation, measured on R (200,000 policies) of `dgp_seed`
  0–39 at `target_freq` 0.10:

  | Level | `signal_strength` | Largest λ of a world (median / max, claims a year) | Top 0.1 % share of Excess(c*) (median / max) |
  | --- | --- | --- | --- |
  | 1 | 0.6 (before D-028) | 1.39 / 4.42 | 0.066 / 0.194 |
  | 1 | 0.45 (preset, D-028) | 0.75 / 1.79 | 0.053 / 0.136 |
  | 2 | 0.6 (preset) | 1.58 / 4.63 | 0.059 / 0.114 |
- **Residual effect:** away from R, at corners of the box of valid feature
  values, `|z_nonlin|` reaches about 17 (at most 9.6 on R) over the presets of
  levels 1 and 2 with `dgp_seed` 1–10, and λ can be a hundred times
  `target_freq` or more. For one valid policy of the level-1 world with
  `dgp_seed` 1 (driver_age 90, licence_years 0, bonus_malus 54, vehicle_age 0,
  vehicle_power 15, density 30,000), λ is 12.3 claims a year at the preset
  (maximum on R 0.99) and 57.5 at `signal_strength` 0.6. The extremes come
  from the linear fit on the `lin` design that the residualisation subtracts,
  which saturation of the summands does not bound; nothing bounds λ for valid
  policies outside R (see the module docstring of `insbench/world.py`).
- **Alternatives:** a hard clip (introduces kinks that no smooth model can
  follow, so it would change which model wins); winsorising the features
  (changes X); a limit of 2 or 4 (the remaining extremes come from the linear
  term of the residualisation at extreme `bonus_malus` and do not move with the
  limit); a lower `signal_strength` (does not change the shape of the tail).
- **Rationale:** a benchmark whose Score is decided by a few hundred policies
  is noisy and rewards extrapolation at the edges rather than the fit of the
  shape. Saturation acts per feature in `nonlin` and per term in `inter`,
  before the residualisations of D-016, so `nonlin` stays additive and `inter`
  stays a pure interaction, and the weights remain exact variance shares.
  Slow regression guards on the tails (`tests/test_world.py`, `TAIL_GUARDS`)
  fail if the behaviour before this decision returns.

## D-028 · 2026-12-12 · Level presets after tuning

Status: deviates from the overview; awaits the owner's approval.

Superseded by D-053 (reverted): level 1 uses `signal_strength` 0.6 and
weights (0.1, 0.9, 0), and the expected-winner criterion this entry tuned
against is replaced by the ceiling criteria of D-057. The text below is the
record of the old protocol.

- **Decision:** levels 0 and 2 keep their provisional presets. Level 1 keeps
  weights (0.4, 0.6, 0) and `frailty_var` 0.3 and uses `signal_strength`
  0.45 instead of 0.6. The overview lists one default for `signal_strength`
  (0.6) and names the weights and the frailty variance as the levers to tune,
  hence the status.
- **Protocol:** spec §9 on the tuning worlds `dgp_seed` 0–99 (D-023): 200,000
  policies, `seed` 0, random split with `test_size` 0.2, Scores on the test
  part. The spec §9 criterion at level 1 is that `PoissonGAM` has the highest
  Score in at least 18 of 20 worlds and its median Score exceeds the second
  best median by at least 0.05. The column "P(pass)" estimates how often the
  criterion would hold on 20 worlds resampled from the tuning worlds.

  | Level 1 variant | Worlds | GAM best in | Gap of medians to the second best | P(pass) |
  | --- | --- | --- | --- | --- |
  | provisional preset | 100 | 98 | 0.0455 | 0.06 |
  | weights (0.2, 0.8, 0) | 60 | 59 | 0.0462 | 0.08 |
  | weights (0.6, 0.4, 0) | 60 | 60 | 0.0435 | 0.007 |
  | `frailty_var` 0.0 | 60 | 60 | 0.0416 | 0.008 |
  | `frailty_var` 2.0 | 60 | 60 | 0.0578 | 0.998 |
  | `signal_strength` 0.5 | 100 | 100 | 0.0626 | 0.999 |
  | `signal_strength` 0.45 | 100 | 100 | 0.0736 | 1.000 |

  At the chosen preset the median Scores on the 100 tuning worlds are
  `PoissonGAM` 0.950, `LightGBMPoisson` 0.876, `PoissonGLM` 0.446. At the
  provisional presets of levels 0 and 2 (100 worlds each) the expected winner
  is best in every world: at level 0 `PoissonGLM` reaches Score ≥ 0.95 in all
  100 (minimum 0.982) and no Wald p-value is below 0.001 (minimum 0.0043); at
  level 2 `LightGBMPoisson` leads by 0.29 in median.
- **Alternatives:** `signal_strength` 0.45 at all three levels (also meets
  every criterion on the tuning worlds and keeps one value for all levels, but
  changes two levels that need no change); a lower `target_freq`; weaker
  LightGBM hyperparameters (not a legitimate lever: baselines are not tuned to
  produce a result); `frailty_var` 2.0 at level 1, a lever the overview does
  name. It meets the criterion on the tuning worlds, with a smaller margin
  than `signal_strength` 0.45, but it changes the claim counts a user sees: on
  level-1 worlds (`dgp_seed` 0–2, 400,000 policies each) the share of policies
  with two or more claims among those with at least one rises from 6.1 % at
  `frailty_var` 0.3 to 11.6 % at 2.0, and the share with three or more from
  0.45 % to 2.0 %. Whether such counts are still within the range of real motor
  portfolios is a calibration question without a sourced answer yet
  (`docs/calibration.md`).
- **Rationale:** the weights do not move the gap between the GAM and boosting.
  The frailty variance moves it only by making the claim counts much more
  dispersed. `signal_strength` moves it without touching the count
  distribution and with the larger margin; 0.45 was chosen over 0.5 for that
  margin: the smallest gap over the resamples is 0.057 at 0.45 and 0.047 at
  0.5. The acceptance worlds 1000–1019 were not used for any of this (D-023).
  If the owner prefers to stay with the levers the overview names,
  `frailty_var` 2.0 with `signal_strength` 0.6 is the alternative to adopt;
  the level-1 golden snapshots and the acceptance run then have to be redone.

## D-029 · 2026-12-11 · Knob validation and coercion

Amended by D-055: `dependence_strength` is in [0, 1], and the portfolio
sampler checks that range.

- **Decision:**
  - `Knobs.__post_init__` validates every knob, so every `Knobs` instance is
    valid by construction; `resolve_knobs` only checks the level, the overrides
    container and the key names. `Knobs.from_dict` (used to rebuild a world
    from `truth_params`) gets the same checks.
  - Wrong kinds of object (`str`, `None`, `bool`, a non-mapping) raise
    `TypeError`; a number with a bad value (out of range, NaN, infinite,
    non-integral, an unknown key) raises `ValueError`. `bool` is rejected
    everywhere.
  - `n_policies` and the integer knobs accept integral floats and convert them
    (`n_policies=1e6`, `n_noise_features=10.0`); 2.5 raises `ValueError`.
    `level` accepts integers only.
  - The weights must sum to 1 within 1e-9 (`math.fsum`) and are stored as
    given, not rescaled.
  - Overrides errors are reported in a fixed order: all unknown keys first, in
    one message, with a `difflib` suggestion drawn from current and future
    knob names; then future knobs (`NotImplementedError`, D-024); then values.
    `level`, `n_policies`, `dgp_seed` and `seed` get the hint that they are
    arguments of `make_task`.
  - `n_interactions` is limited by `MAX_INTERACTIONS` = {order 2: 8, order 3:
    4}, the sizes of the interaction whitelists; it lives in `insbench.config`
    so that the configuration does not import the truth components.
    `n_noise_features` is at most `MAX_NOISE_FEATURES` = 200.
  - Knob ranges are enforced only in `insbench.config`. The samplers check only
    what they need (`dependence_strength` finite and ≥ 0, `full_year_share` in
    [0, 1]). A positive subnormal `frailty_var` is accepted by the
    configuration (see D-041).
- **Alternatives:** a separate `validate(knobs)` called by `make_task`;
  `ValueError` for everything; integers only; normalising the weights to sum
  exactly 1; failing on the first problem in dict order; repeating the knob
  ranges in the samplers.
- **Rationale:** components and the generator can take a `Knobs` without
  re-checking it. The `TypeError`/`ValueError` split follows Python
  convention, and `True` silently becoming 1 would hide mistakes. `1e6` is the
  natural way to write a million, whereas a level is an identifier. Rescaling
  would change the values a user passed and those echoed in `truth_params`.
  A fixed error order makes the outcome independent of dict order.
- **For the owner before 0.1:** accepting integral floats for integer knobs and
  `n_policies` becomes part of the public API at the freeze.

## D-030 · 2026-12-11 · Level table

Superseded in part by D-057: `expected_winner` is replaced by `structure`
(what the level adds to the true frequency) in `LevelPreset` and
`list_levels()`; the acceptance tests no longer look up a winner.

- **Decision:** level names are `glm`, `smooth`, `interactions`, `geography`,
  `real_life`; levels 0–2 use `interaction_order` 2. `expected_winner` is a
  baseline class name for levels 0–2 (`PoissonGLM`, `PoissonGAM`,
  `LightGBMPoisson`) and a short description for levels 3–4.
  `list_levels()` returns one row per level 0–4 with one column per knob;
  levels that are not available yet have missing knob values (NaN, `<NA>` in
  nullable `Int64` columns, `None` for weights) and show the version they
  arrive in. All presets live in one table in `insbench/config.py`.
- **Alternatives:** free-text winners for all levels; listing only available
  levels; storing the knobs of a level as one dict column.
- **Rationale:** acceptance tests look the class up in `insbench.baselines` by
  name. A row of an available level can be passed back as `overrides`, and
  future levels stay visible with their arrival version.

## D-031 · 2026-12-11 · Portfolio sampling primitives and constants

Amended by D-055: the bonus-malus table is indexed by `min(13, L)`, with `L`
the licence years the policy's bonus-malus follows (its own or a ghost
draw); `dependence_strength` no longer scales the index. The noise constants
are the population moments at every `dependence_strength`.

- **Decision:**
  - Primitives: numpy `poisson` and `binomial` for bonus-malus claims and
    vehicle power; one uniform per policy against row-wise cumulative tables
    for `vehicle_brand`, `fuel` and `region`; `floor` of beta, exponential and
    gamma variates for ages.
  - The bonus-malus table has rows 0..13 and is indexed by
    `min(13, floor(d·L))`, with the cap applied before the integer cast;
    `floor(d·L)` as first written in spec §4.1 exceeds the table for d > 1.
  - Noise features are standardised with fixed constants: the exact
    population mean and standard deviation at `dependence_strength` 1, rounded
    to four significant figures, of raw `driver_age`, `bonus_malus`,
    `vehicle_age`, `vehicle_power` and of log `density`; the tests recompute
    them. `aux_j` uses base feature `(j − 1) mod 5`.
  - Exposure: a policy has a full year iff `u < full_year_share` with `u`
    uniform on [0, 1); both exposure sub-streams (`ref/exposure/full`,
    `ref/exposure/partial` on world streams, and their sample-stream
    counterparts) are always drawn.
  - Design columns are named `feature[level]` (for example `fuel[diesel]`),
    with `intercept` first; the linear design has 39 columns.
  - `category_codes` maps labels with `pd.Index(levels).get_indexer(labels)`
    (with a fast path for a categorical that already has the schema's
    categories) and raises `ValueError` for unknown labels.
- **Alternatives:** inverse CDFs everywhere; a 73-row bonus-malus table;
  standardising `bonus_malus` on its log; sample moments for noise features;
  `u ≤ share`; `feature_level` or `feature=level` names;
  `pd.Categorical(values, categories=levels).codes`.
- **Rationale:** the chosen primitives are those spec §2 allows, are fast, and
  gave bit-identical output on numpy 2.1.0 and 2.5.3. The capped index equals
  the spec wherever the spec is defined. Spec §4.4 names only density as
  logged and requires fixed numbers. With `u < share`, shares 0 and 1 give no
  and only full years exactly. Feature names contain underscores, so brackets
  parse unambiguously. pandas 3 warns (`Pandas4Warning`) when
  `pd.Categorical` meets values outside the categories, and the test suite
  turns warnings into errors.

## D-032 · 2026-12-11 · Metric inputs and degenerate cases

- **Decision:**
  - `insbench.metrics.evaluate(pred_rate, *, lambda_true, exposure,
    claim_count)` requires `lambda_true` and `exposure` finite and strictly
    positive, `claim_count` of an integer dtype and ≥ 0, and `pred_rate`
    one-dimensional, finite and > 0 (booleans, strings, complex numbers,
    dates, missing and masked values rejected). Wrong kinds raise
    `TypeError`; wrong shapes, lengths and values raise `ValueError`, naming
    the number of offending values and the index of the first. Inputs are
    validated in the order truth, exposure, counts, prediction; within the
    prediction NaN is reported before non-positive values.
  - Object-dtype predictions are classified with `pd.isna` and
    `pd.api.types.infer_dtype` (real numbers only).
  - Undefined metrics are NaN in the `Report` and `None` in `to_dict()`:
    Score when Excess(c*) = 0 (all λ equal, including a single policy),
    `gini_ratio` when the oracle Gini is not positive, and the ratio of a
    calibration decile without policies. No other metric can be undefined.
  - c* = Σ e·λ / Σ e is clipped to [min λ, max λ], so a constant truth gives
    exactly that constant and Excess(c*) exactly 0.
  - Computations run under `np.errstate(all="ignore")`; if any metric is not
    finite, `evaluate` raises `ValueError` naming the range of `pred_rate`. An
    infinity is never reported.
  - Score is unbounded below and `gini_ratio` can be negative; neither is
    clipped.
  - The helper functions (`excess_deviance`, `best_constant`, `score`,
    `observed_deviance`, `gini`, `calibration`) check only that their
    arguments are one-dimensional, equally long and non-empty;
    `poisson_deviance` checks nothing. Full validation lives in `evaluate`.
- **Alternatives:** allowing zero exposure or zero λ; accepting float counts
  such as 1.0 or booleans as 0/1; clipping non-positive predictions to an
  epsilon; raising an error for a constant truth; returning Score 0 or 1 by
  convention; `Optional[float]` fields that hold `None`; returning ±inf;
  bounding predictions to a fixed range such as [1e-12, 1e6]; validating in
  every helper.
- **Rationale:** with strictly positive truth and exposure every non-empty
  decile has positive expected claims, and the oracle is a valid prediction.
  Float counts usually signal a mixed-up argument; clipping predictions would
  change a score silently. A constant truth is a legal dataset on which
  Excess, deviances and calibration remain meaningful, and any conventional
  Score there would be false (the oracle and the best constant coincide).
  Float fields keep arithmetic simple; `None` keeps JSON strict. Infinite
  metrics arise only for predictions near 1e308 or 5e-324 and cannot be
  printed, compared or serialised sensibly. The helpers serve tests,
  baselines and experiments outside the domain of `evaluate`, for example the
  Gini of a ranking with negative scores.
- **For the owner before 0.1:** NaN in the dataclass versus `None` (or an
  error) for undefined values. When λ varies only in its last bits, Excess(c*)
  is of order 1e-33 and Score is a meaningless large negative number; nothing
  flags this.

## D-033 · 2026-12-11 · Numerically stable Poisson deviance

- **Decision:** the half deviance per policy is computed as
  `2·y·t·[1/(1 − r) − r·S(t)]` with `r = (μ − y)/(μ + y)`, `t = r²` and
  `S(t) = 1/3 + t/5 + t²/7 + …` (11 terms) when μ/y ∈ [2/3, 3/2]; elsewhere as
  `(μ − y) − y·log(μ/y)`, using `log μ − log y` when the quotient is subnormal
  or overflows; `y = 0` gives μ.
- **Alternatives:** the textbook `y·log(y/μ) − y + μ`; `scipy.special.xlogy`
  or `rel_entr`; a `log1p` rearrangement (still cancels at second order).
- **Rationale:** the value is O((μ − y)²/y) while the textbook terms are O(y),
  so for a nearly perfect model all digits are lost and the result can be
  negative, which breaks Excess ≥ 0 and Excess(oracle) = 0. The series form has
  no cancellation: maximum relative error measured at 1.65e-15, exactly 0 at
  equality, never negative. It needs only numpy.

## D-034 · 2026-12-11 · Gini and calibration deciles: exact rules

Extends D-019.

- **Decision:**
  - Gini: one stable ascending sort, tie groups merged, cumulative sums at
    group ends, `Gini = 1 − Σ width·(y_g + y_{g−1}) / (X·Y)`, which equals
    `2∫(C(u) − u)du` for the decreasing order. A single tie group gives
    exactly 0; negative values are reported as they are.
  - Calibration: the decile of a policy is the number of edges
    `(j/10 − 1e-9)·W`, j = 1..9, that are ≤ B, where W is the total exposure
    and B the exposure of the policies with a strictly smaller prediction.
    Tied predictions are never split, so deciles can be empty. The result
    always has ten slots: `by_decile` is NaN and `exposure_share` 0 for an
    empty decile, and `max_abs_log_ratio` runs over non-empty deciles.
- **Alternatives:** sorting descending and integrating directly; breaking ties
  by row order or at random; clipping `gini_ratio` to [0, 1]; `pandas.qcut`
  style cut points on prediction values (fails on or splits ties); assignment
  by the midpoint of cumulative exposure; a variable number of deciles; no
  tolerance on the edges.
- **Rationale:** the rules are invariant to row order and to splitting a
  policy into several rows, and one sort serves both metrics. A negative Gini
  is information (ranking worse than random). Equal exposures give equal
  deciles; without the 1e-9 tolerance, rounding in cumulative sums of
  exposures such as 0.1, 1/3 or days/365 put policies lying exactly on an edge
  on either side, and 10 of 20 equal-exposure test cases gave unequal deciles.
  A fixed length keeps the table and the JSON schema stable.
- **For the owner:** the tolerance-based rule (constant `_EDGE_TOLERANCE` in
  `insbench/metrics.py`) should be confirmed for the spec.

## D-035 · 2026-12-11 · Report and Card contents

- **Decision:**
  - `Report` fields, in order: `score`, `excess`, `best_constant_excess`,
    `best_constant`, `observed_deviance`, `oracle_observed_deviance`, `gini`,
    `oracle_gini`, `gini_ratio`, `calibration`, `n_policies`, `n_claims`,
    `total_exposure`. Deviances are per unit of exposure. `Calibration` has
    `overall`, `by_decile`, `exposure_share`, `max_abs_log_ratio`.
  - Both are frozen dataclasses with value equality in which NaN equals NaN
    (fields compared after replacing NaN by `None`); they define no
    `__hash__` and are not hashable.
  - `str(report)` is a 17-line ASCII table: a header with sizes, ten metric
    rows (name, value aligned on the decimal point, one-line explanation),
    then the decile table; `n/a` and `-` mark undefined entries.
  - The `Card` holds the knobs, seeds, true parameters, numpy version and
    licence (SPDX id `CC0-1.0`). `calibration.targets` holds `frequency`
    (`target_freq`), `sd_log_lambda` (`signal_strength`) and
    `full_year_share`; `calibration.achieved` holds the achieved statistics
    plus `n_claims`, `total_exposure` and `sd_log_lambda`. A card checks that
    the world it carries has the same knobs and `dgp_seed` as the card itself.
  - `Card.to_json` writes strict ASCII JSON with indent 2 and no trailing
    newline. It is byte-identical for the same task on the same platform and
    numpy version; across platforms floats agree to rtol 1e-10.
- **Alternatives:** only the fields named in spec §8.3, or the extras in a
  nested object; default dataclass equality (two equal reports with an
  undefined Score would compare unequal); a `__hash__`; the default dataclass
  repr, a pandas DataFrame or Unicode box drawing; a free-text licence; compact
  JSON; omitting the numpy version.
- **Rationale:** Score and `gini_ratio` are ratios, and their numerators,
  denominators and c* are needed to interpret them, to check them by hand and
  to explain an undefined value; the sizes make a stored report
  self-describing. `tests/test_hygiene.py` forbids the built-in `hash()`
  (D-013), and a report has no use as a dict key. The ASCII table is readable
  in any terminal, log and notebook and needs no optional dependency; it
  prints the attribute names verbatim. The overview asks for the numpy version
  (D-007) and for exact, deterministic JSON; the consistency check stops a
  hand-edited card from describing two different worlds.
- **For the owner before 0.1:** the names and set of `Report` and
  `Calibration` fields (including `exposure_share` and `max_abs_log_ratio`),
  their unhashability, and the English-only printed table (it uses the term
  "policy-years") become public API at the freeze.

## D-036 · 2026-12-11 · The random split

- **Decision:** `n_test = floor(test_size·n + 0.5)`, so halves round up. One
  uniform per policy comes from the sample stream `split/random`; the `n_test`
  policies with the smallest draws form the test part (stable sort, ties to the
  smaller `policy_id`). Both parts are returned in increasing `policy_id`
  order. `test_size` must be a finite real number in (0, 1) (`bool` excluded)
  and both parts must be non-empty.
- **Alternatives:** a Bernoulli(`test_size`) flag per policy (random part
  sizes); a random permutation (same distribution, but not nested in
  `test_size`).
- **Rationale:** the size is exact and documented; the split depends only on
  `seed` and `n_policies`, not on `dgp_seed`, the knobs or the level; and test
  parts are nested as `test_size` grows.

## D-037 · 2026-12-11 · How a Task identifies a dataset

- **Decision:** `Task.evaluate` and `Task.truth` identify policies by
  `policy_id` and never read X. A dataset is rejected as foreign if an id lies
  outside 1..n or if its exposure or claim counts differ from the task's at
  those ids (exact comparison). Subsets, reorderings and resamples of the
  task's own policies are accepted; an empty dataset is rejected.
- **Alternatives:** accept only the objects returned by `split` (identity
  check); compare X as well.
- **Rationale:** another `seed` changes the exposure, and edited counts are
  caught, so every realistic foreign or tampered dataset is rejected at O(n)
  cost without comparing frames; users can evaluate on their own subsets. A
  dataset with modified features is still evaluated against the original
  truth.

## D-038 · 2026-12-12 · What a Task hands out is detached

- **Decision:**
  - `Task.data` returns a new, independent `Dataset` on every access: the
    `policy_id`, `exposure` and `claim_count` arrays are copied, and X is
    copied with `X.copy(deep=False)` under pandas 3 (copy-on-write makes a
    shallow copy independent) and deeply under pandas 2.2. Split parts are
    fresh by construction (fancy indexing and `take`).
  - A `Dataset` built by the user keeps read-only views over the caller's
    arrays and keeps X as given; it does not copy.
  - Inside `make_task`, features and noise features are joined with
    `pd.concat(axis=1)`: with `copy=False` on pandas < 3, without the keyword
    on pandas ≥ 3 (where it is deprecated). On pandas 2.2 this still merges the
    float64 columns into one block, one extra copy of those columns (88 MB at
    1,000,000 policies with 10 noise features).
  - `World.reference` is frozen at every depth: nested mappings are read-only
    proxies over private copies, lists become tuples, and the mapping passed to
    `World.from_dict` is not shared. `to_dict` returns plain dicts and lists,
    and its JSON output is unchanged.
- **Alternatives:** copying only X; making the task's arrays non-writable
  (an array that owns its memory can be made writable again); an immutable
  buffer under every `Dataset` (a copy for every split part); a deep copy of X
  under pandas 3 (0.17 s and about 170 MB per access at 1,000,000 policies);
  copying in every `Dataset`; inserting columns one at a time (pandas warns
  about fragmentation above 100 blocks, an error under `-W error`);
  `copy.deepcopy` of the reference with only the top two levels wrapped.
- **Rationale:** nothing a caller does to an object handed out by a Task, or
  to a world's summary, may change later results of `split`, `evaluate`,
  `truth` or `card`. Without the copies, setting `flags.writeable` or writing
  through `X[col].to_numpy()` reaches the task's storage under both pandas
  versions. Copying 24 MB of arrays at 1,000,000 policies costs
  milliseconds. A user-built `Dataset` wraps the user's own data, and its
  docstring promises not to copy.

## D-039 · 2026-12-11 · Additions to the public surface

Amended by D-057: `Ceilings` is also exported from the top-level namespace.

- **Decision:** the top-level namespace is exactly `make_task`,
  `list_levels`, `Task`, `Dataset`, `Report`, `Card` and `__version__`.
  Beyond the API of the overview:
  - `insbench.baselines` also exports `CoefficientRecovery` (the result type of
    `coefficient_recovery`) and `FrequencyModel` (the model protocol).
  - `Dataset` has `__len__`, value equality (not hashable), a short repr and
    pickle support that revalidates on load; `Task` can be pickled and copied.
  - `Card` has the `linear_coefficients` property and `__str__`;
    `insbench.card` has the constants `DATA_LICENSE` and `DISCLAIMER`.
  - Internal modules expose what other modules need: `insbench.portfolio` has
    `linear_predictor`, `category_codes`, `noise_columns`, `DESIGN_COLUMNS`,
    `DESIGN_SLICES`, `FEATURE_RANGE`, `TRANSFORM_RANGE`, `NOISE_BASES`;
    `insbench.claims` has `MIN_FRAILTY_VAR`; `insbench.task.SPLIT_KINDS` is a
    module constant. These modules remain internal (the package docstring says
    so).
- **Alternatives:** a plain dict from `coefficient_recovery`; an unpicklable
  `Dataset`; exposing only the samplers, `transform` and `linear_design` from
  the portfolio module.
- **Rationale:** each addition is small and needed by tests, by users of the
  card, or by parallel tooling that pickles tasks. A typed, frozen result
  documents its fields. The truth components and the baselines need the same
  design layout and ranges; `linear_predictor` avoids building a dense design
  matrix (312 MB at 1,000,000 policies).
- **For the owner before 0.1:** the extra exports of `insbench.baselines` and
  the `Card` and `Dataset` additions become public API at the freeze.

## D-040 · 2026-12-11 · Least-squares numerics and guards in the world

Amended by D-063: the additive share in `reference["shares"]`, a diagnostic
that the truth does not depend on, is fitted by a pivoted Cholesky
factorisation that drops dependent columns, as the class ceilings are.

- **Decision:**
  - Every least-squares problem of the world (anchor fits, residualisations,
    projections) centres the columns on R, scales them to unit root mean
    square, factorises with Householder QR (LAPACK `geqrf`) and solves the
    triangular system. There is no rank truncation. A constant column, a zero
    pivot, or a 2-norm condition number above `MAX_CONDITION` = 1e4 raises
    `WorldError`. A summand needs a standard deviation above
    `MIN_RELATIVE_SD` = 1e-4 of its natural scale, and a residual must keep at
    least `MIN_RESIDUAL_SHARE` = 1e-6 of the variance.
  - λ = max(exp(β₀ + clip(s·η̃, −300, 300)), tiny), with `LOG_CLIP` = 300 and
    `MIN_LAMBDA` the smallest normal float64; `reference["n_clipped"]` counts
    clipped policies on R. β₀ is computed with a max-shift to avoid overflow.
  - The reference sample has `N_REF` = 200,000 policies and is part of the
    definition of a world. An internal keyword `n_ref` (at least 1,000) allows
    smaller samples in tests only; a smaller R is a prefix of a larger one.
  - Spline knots of `nonlin` are six sorted uniforms mapped into the central
    90 % of the transform range with a minimum gap of 2 % of that range
    (`MIN_KNOT_GAP`), not unconditional uniforms. The anchor of each shape is
    fitted by least squares on 1,001 grid points; the tests check the fit's
    conditioning for extreme knot draws and its accuracy (5 % of the range)
    only for evenly spread knots.
- **Alternatives:** `lstsq` with an `rcond` cut-off (silently drops
  directions); a tighter `MAX_CONDITION` of about 1e3; unconditional uniform
  knots; requiring anchor accuracy for every knot draw.
- **Rationale:** rank truncation would hide a degenerate design and make the
  truth depend on a tolerance. The condition numbers observed in the worlds of
  the test suite are at most about 23, so rounding errors stay far inside the
  rtol 1e-10 reproducibility budget; `MAX_CONDITION` only rejects degenerate
  designs (at 1e4 the bound 1e-16·κ² would be 1e-8, so it does not by itself
  guarantee the budget). Neither the clip nor the floor is active in any world
  observed (the floor is reachable only for `target_freq` below about
  1e-170). The minimum gap keeps the knots distinct and well separated. When knots
  crowd at one end, a cubic spline cannot follow the anchor at the other end;
  that is acceptable because the anchor only centres the random coefficients,
  whose noise has a standard deviation of half their spread.

## D-041 · 2026-12-11 · Claim draws and tiny frailty variances

- **Decision:** Θ ~ Gamma(1/φ, scale φ) from the sample stream `frailty`
  (only if φ > 0) and N ~ Poisson(e·λ·Θ) from `claims`, each one vectorised
  draw of length n, so counts are prefix-stable. A positive φ below
  `MIN_FRAILTY_VAR` (the smallest normal float64, about 2.2e-308) is raised to
  it, where Θ is exactly 1 on numpy 2.1 and 2.5; the frailty stream is still
  used. An expected count above 1e18 raises `ValueError`. The summary
  `reference["expected_claim_share"]` is computed as
  `1 − exp(−m·log1p(x)/x)` with x = φ·m, and the series `1 − x/2` for the
  exponent's factor when x < 1e-8.
- **Alternatives:** treating a subnormal φ like 0 and skipping the frailty
  stream; rejecting 0 < φ < tiny in the configuration; drawing
  `standard_gamma(k)/k` with a capped k; the power form `(1 + φm)^(−1/φ)`.
- **Rationale:** for a subnormal φ the shape 1/φ overflows and every Θ became
  infinite. Raising φ to the smallest normal float gives the counts of φ = 0
  while keeping the rule of D-024 that the frailty stream is used iff φ > 0;
  skipping the stream would break that rule. The power form rounds 1 + φm to 1
  for tiny φ and reported a claim share of 0; only this summary statistic is
  affected.

## D-042 · 2026-12-11 · Step thresholds on lumpy features

- **Decision:** the two thresholds a < b of a step function are values of the
  feature on R (raw scale); the segments are x ≤ a, a < x ≤ b and x > b. With
  q₁ ≤ q₂ two sorted U(0.2, 0.8) draws, a is the q₁ quantile and b the q₂
  quantile (smallest value whose cumulative count reaches the level), computed
  with integer arithmetic on counts. If both fall on the same value (an atom
  such as the 64 % of policies at `bonus_malus` 50), b becomes the q₂ quantile
  of the policies above a. Both are then moved down as far as needed so that
  each segment holds at least one distinct value; fewer than three distinct
  values raises `WorldError`. U(0.2, 0.8) describes the drawn levels, not the
  realised shares: over `dgp_seed` 1–40 at level 2 (weights (0, 1, 0)), the
  share of R at or below b exceeded 0.85 for `bonus_malus` in 10 worlds and for
  `vehicle_age` in 2, with a maximum of about 0.96.
- **Alternatives:** moving b to the next distinct value above a (closer to
  the nominal range).
- **Rationale:** with atoms, no rule that keeps three non-empty segments can
  keep the realised shares in [0.2, 0.8]; even the first threshold leaves it
  through discreteness alone. The rule is deterministic and every segment is
  populated. Changing it would change every level-2 world and its golden
  snapshots, so it is recorded rather than changed.

## D-043 · 2026-12-11 · The additive basis of the inter projection

Amended by D-056 and D-054: the reference sample is always drawn at
`dependence_strength` 1, so only `vehicle_power` gets the indicator basis;
`inter/term_<kk>` also gives the sign of the term.

Amended by D-063: the design is `[1, D, S]` (the intercept, the one-hot
columns of the categorical features of the terms and S); no other column of
`X_lin` and no `z_nonlin` enters, so the two-step projection below is gone.

- **Decision:**
  - Selection: one uniform per whitelist entry (stream `inter/pairs` or
    `inter/triples`), a stable argsort, and the first `n_interactions`
    entries; terms are numbered in order of selection, and the stream
    `inter/term_<kk>` of each term gives its weight and categorical scores.
  - The additive basis S of a numeric feature is built from its distinct raw
    values on R. With at most `SATURATED_MAX` = 12 distinct values
    (`vehicle_power` always, `bonus_malus` at low `dependence_strength`) it is
    the piecewise-linear B-spline basis with a knot at every value, which on R
    is the set of value indicators. Otherwise it is a cubic B-spline basis with
    5 interior knots at the 1/6..5/6 count-quantiles of the policies strictly
    between the smallest and largest value, each moved up to the next unused
    value where atoms make quantiles coincide (9 functions). The design
    `[X_lin, S]` drops the linear column of each feature that has a basis and
    one basis function per feature (the one with the largest column sum), and
    is full rank by construction (Schoenberg–Whitney).
  - The projection on `[X_lin, z_nonlin, S]` is done in two steps: the
    products and `z_nonlin` are both residualised on `[X_lin, S]`, and the
    product residual is then projected on the residual of `z_nonlin`.
    `z_nonlin` enters only if `w_nonlin > 0`.
- **Alternatives:** cubic splines with 8 degrees of freedom for every feature
  (spec §5.4 as first written); a joint factorisation with `z_nonlin` as a
  column.
- **Rationale:** a feature with a dozen values cannot carry a cubic basis with
  more functions than values, and the indicator basis represents every
  function of such a feature, so the residual is a pure interaction. Prefix
  stability means adding a term never changes the earlier ones. `z_nonlin` is
  close to the span of S when all its features have a basis, which would make
  a joint factorisation ill-conditioned; the two-step form is algebraically
  the same projection.

## D-044 · 2026-12-11 · Baseline definitions

- **Decision:**
  - `PoissonGLM` uses the `lin` design (D-025), fitted by IRLS in statsmodels
    with offset log(exposure) and at most 100 iterations. Its covariance is
    White's sandwich estimator HC0, `B·M·B` with `B = (X'·diag(μ)·X)⁻¹` and
    `M = X'·diag((N − μ)²)·X`, without a small-sample factor. It is NaN for
    design columns that are zero on the training data, and NaN in full when the
    design is rank deficient.
  - `PoissonGAM` uses one B-spline basis per numeric feature, with knots that
    depend only on the training values of that feature (`spline_knots`):
    boundary knots at the smallest and largest training values with at least
    ceil(0.01·n) policies at or beyond them; values clamped to the boundaries
    at fit and predict time, so each function is constant outside; at most 6
    interior knots at the quantiles j/7 of the training values between the
    third-smallest and third-largest distinct clamped values, equal knots
    merged; degree min(3, D − 1) for D distinct clamped values; the first
    basis function dropped and one intercept. Missing feature columns raise a
    `ValueError` naming them, at fit and at predict time.
  - `LightGBMPoisson` has fixed hyperparameters, set in one place
    (`insbench.baselines.lgbm.DEFAULT_PARAMS`): 400 boosting rounds, learning
    rate 0.05, 16 leaves, `min_data_in_leaf` 200, `min_sum_hessian_in_leaf` 5,
    `lambda_l2` 1, feature and bagging fractions 0.8 with bagging every round,
    `max_bin` 255, `cat_smooth` 10, `cat_l2` 10, `min_data_per_group` 100,
    seed 0, one thread, Poisson objective with `deterministic` and
    `force_row_wise`.
  - A model whose `predict` receives X without the columns it uses raises
    "X lacks the columns [...] that <Model> uses; predict needs the same
    feature columns as fit".
- **Alternatives:** HC1–HC3 (statsmodels returns the same estimator for a GLM
  whichever is requested, so HC0 names what is computed); GAM boundary knots
  at the minimum and maximum; interior knots at quantiles of all values;
  hyperparameters tuned per level.
- **Rationale:** baselines are references, not competitors to be tuned to
  produce a result; their definitions are fixed and deterministic so that
  Scores are reproducible. With boundaries at the extremes, the outermost GAM
  basis functions would rest on a handful of policies, often without a claim,
  and their coefficients would run away. Leaving the two outermost distinct
  values on each side out of the quantiles keeps a point mass at a boundary
  (about 64 % of policies at `bonus_malus` 50) from absorbing the knots and
  makes the basis full rank for any distribution of the values, including a
  feature with few values such as `vehicle_power` (Schoenberg–Whitney). The
  GAM knots do not coincide with the knots of the data generating process
  (D-022).

## D-045 · 2026-12-12 · Fits without a maximum-likelihood estimate

- **Decision:** `PoissonGLM` and `PoissonGAM`:
  - refuse a training set without claims (`ValueError`: the Poisson
    maximum-likelihood estimate of a claim frequency does not exist; the same
    message for all four models, since `fit` checks this first);
  - leave out a non-negative design column (a categorical level, a B-spline
    basis function, a non-negative extra column) whose training policies have
    no claims: coefficient 0, NaN covariance row and column, the policies of
    its support left out of the fit, and one `RuntimeWarning` naming the
    columns. Those policies remain predictable (a zero-claim level is predicted
    like the reference level);
  - refuse to fit when the remaining policies are no more than the remaining
    estimable coefficients (`ValueError` giving both numbers and the number of
    policies left out);
  - warn (`RuntimeWarning`) that the estimate may not exist when statsmodels
    reports perfect separation or when a training policy's fitted rate falls
    below `MIN_RATE_RATIO` = 1e-4 of the overall rate. Statsmodels warnings are
    recorded during the fit: convergence and singular-matrix warnings are
    ignored, perfect separation becomes the warning above, and every other
    warning is re-raised after the fit under the caller's filters.
- **Alternatives:** keeping those policies with the coefficient forced to 0
  (a constrained MLE) or clamping the coefficient to a floor; a threshold of
  1e-6 or 1e-8; an exact linear-programming separation test
  (`scipy.optimize.linprog`); refitting with a tighter tolerance; ignoring
  `PerfectSeparationWarning`; comparing the raw n with the raw number of
  columns.
- **Rationale:** as the coefficient of a zero-claim column goes to −∞, the
  fitted means of its policies go to 0 and they drop out of the likelihood, so
  leaving them out gives exactly the finite part of the extended MLE; keeping
  them would bias other coefficients and the Wald test (a test shows the fit
  is bit-identical to one without those policies). Separated fits end at
  rates of 1e-5 to 1e-31 of the mean, true rates stay above 0.05 of the mean,
  and no plausible policy is 10⁴ times less risky than average; 1e-6 misses
  runaway GAM fits at 1.2e-6 and 8.3e-6. The LP test misses runaway fits whose
  MLE formally exists and brings its own tolerances. Policies left out no
  longer inform the fit, so they cannot count towards identifying the rest.
  At a few thousand policies, `PoissonGAM` (80–170 columns, about 130 claims)
  warns in about a third of worlds, because its fitted rates really do fall
  that low; fits with at least 20,000 policies never warn. The `PoissonGLM`
  docstring example simulates a base rate of 0.3 so that every region has
  claims and the example does not warn.

## D-046 · 2026-12-11 · Coefficient recovery

Extends D-018.

- **Decision:** `coefficient_recovery` refuses (`ValueError`) unless the `lin`
  weight is 1, whatever the level. Model columns outside the linear design
  (noise features `aux_*`, other numeric columns) have true coefficient 0 and
  take part in the joint Wald test. Coefficients whose robust variance is not
  finite and positive (a level without training policies or without training
  claims, D-045) are left out and reduce the degrees of freedom; the remaining
  covariance block must be finite. The p-value is `chi2.sf(wald, df)`. The
  default model is `PoissonGLM` fitted on the training part of `task.split()`;
  the truth comes from `task.card().linear_coefficients`.
- **Alternatives:** comparing "effective linear coefficients" when
  `w_lin < 1`; testing only the 39 design columns.
- **Rationale:** with `w_lin < 1` the GLM converges to a projection of the
  truth, not to effective coefficients, so the test would always fail. The
  true coefficient of a noise feature really is 0, so including it makes the
  test stronger. Requiring every covariance entry of a column to be finite
  would let one unidentified level make every coefficient unidentified.

## D-047 · 2026-12-12 · Test thresholds rest on written arguments

Amended by D-061 (tail guards per level, with the values given there). The
Null floor of the acceptance tests (D-057) rests on an analytic argument,
given at `NULL_SCORE_FLOOR` in `tests/test_acceptance.py`, that holds for a
preset `signal_strength` of at least 0.3, which the test asserts. Corrected after the review of 2026-12-12: the Null floor −0.05 is
a sanity bound for gross errors, not a calibration test. A Null that is 20 %
off the mean frequency scores −0.04 to −0.13 depending on the level and the
world, so the floor catches errors from about 25 % upward, not "a 20 %
error" as the rationale below says.

- **Decision:** every statistical assertion states its argument next to it:
  a chi-square quantile, a Bonferroni bound, an expected-Score formula, or a
  Monte Carlo standard error of the statistic. Seeds are fixed, so the tests
  are deterministic. Examples:
  - distribution tests of the portfolio: 400,000 draws, goodness-of-fit
    p > 1e-5 and |z| < 4.5 against exact distributions computed independently
    with scipy;
  - the Bregman identity (spec §8.5): |Monte Carlo mean − Excess| below 4
    standard errors over 1,000 simulations, with the standard error required
    to be below 3 % of Excess (0.6 % in the slow version) so the test has
    power; checked for Poisson, gamma-mixed Poisson and a two-point count
    distribution with the same mean;
  - GLM recovery: a Wald statistic at the true Fisher information
    (`d'·X'·diag(e·λ)·X·d`) below `chi2.ppf(0.999, 39)`, Bonferroni
    max |z| < 4, and the median ratio of robust to true standard errors within
    0.05 of 1 (Monte Carlo sd 0.0095 over 30 replications); the nested GLM
    with noise columns against a likelihood-ratio bound `chi2.ppf(0.999, 3)`;
  - LightGBM with every policy split into two half-exposure rows: the mean log
    prediction moves by less than 0.1·log 2, and the two fits differ by less
    than the fit differs from the truth;
  - tail regression guards for levels 1–2 over `dgp_seed` 0–19 (largest λ 10,
    top-0.1 % share of Excess(c*) 0.20, |z| 16, |η| 10, largest share of one
    policy in expected claims 1e-3), about twice the measured worst values;
    the test also requires the worst world to exceed a quarter of each guard,
    so that a guard cannot become vacuous;
  - Null Score in the acceptance tests: in [−0.05, 0), where < 0 holds exactly
    because c* minimises Excess over constants.
  Tests of the baselines import the optional packages in `try/except` and
  skip only the model tests, so the `Null` tests and the tests of behaviour
  without the optional packages still run.
- **Alternatives:** ad-hoc bounds (for example max |log ratio| < 0.2); bounds
  widened until they pass; a fixed relative tolerance of 5 %; the Wald test with
  the estimated HC0 covariance; exact equality of the LightGBM fits; a Null
  floor derived from `signal_strength`; module-level `pytest.importorskip`.
- **Rationale:** invariant 9 (honest tests): an unjustified bound either fails
  by chance or tests nothing. A bound that fails in a Monte Carlo of its
  statistic is replaced by one with an argument, never loosened. With 39 coefficients and sparse levels, the
  Wald statistic with an estimated HC0 covariance has a heavier tail than
  χ²₃₉ (sd 10.6 against 8.8 in 40 replications), so its 0.999 quantile would
  be miscalibrated. Trees count rows (`min_data_in_leaf`, bagging), so split
  rows cannot give identical fits, while the defect targeted, mishandled
  exposure, shifts every prediction by log 2. The lowest Null Score on 400
  tuning runs was −0.0077; −0.05 is 6.5 times that and still catches a 20 %
  error in the mean frequency (about −0.11 at `signal_strength` 0.6). It
  should be revisited if `signal_strength` drops below about 0.3.

## D-048 · 2026-12-12 · Acceptance tests and benchmarks

Superseded in part by D-057 and D-058: the acceptance tests check class
ceilings, fit only `PoissonGLM` (level 0) and use `seed` = `dgp_seed`; the
run time and memory below are those of the old protocol.
`benchmarks/score_table.py` also computes the ceilings, keys resume on the
sample seeds and the set of models as well, and has `--seed` and
`--ceilings-only`. The part on `benchmarks/generation.py` stands.

- **Decision:**
  - `tests/test_acceptance.py` runs the protocol of spec §9 on the acceptance
    worlds `dgp_seed` 1000–1019 as slow tests. Every competitor (GLM, GAM,
    LightGBM) plus Null and Oracle is fitted in every world at every level, so
    the failure table is complete. "Best among the baselines" means strictly
    the highest Score among `PoissonGLM`, `PoissonGAM` and `LightGBMPoisson`; a
    tie is not a win, and Null and Oracle are not competitors. Per-world Score
    rows are cached with `functools.cache` (the tasks are not kept). The run
    takes about 15 minutes in one process with a peak memory of about 3.5 GB.
  - `benchmarks/generation.py` measures time and peak memory of
    `make_task(n_policies=1_000_000)` per level on one thread against 10 s and
    2 GB. 2 GB is read as 2,000 MB of 10⁶ bytes and applies to the peak
    resident memory of the whole child process; time covers `make_task` alone,
    and import time is reported separately.
  - `benchmarks/score_table.py` writes a resumable per-world Score table and a
    Markdown summary for stage reports; resume is keyed on (level,
    `dgp_seed`, canonical overrides JSON), and the script warns when overrides
    are combined with acceptance worlds. The test module and the script each
    carry their own copy of the protocol constants.
- **Alternatives:** fitting only the GLM at level 0 (saves about 200 s);
  module-scoped fixtures; `idxmax`, which breaks ties by column order; 2 GiB;
  timing including imports; a free-text tag as resume key; importing the
  protocol from `benchmarks/`.
- **Rationale:** a complete table explains a failure. Caching plain rows keeps
  memory low and does not depend on test order. The stricter memory reading
  cannot pass by choice of unit. `benchmarks/` is not a package and is not
  shipped, and tests must not depend on scripts.

## D-049 · 2026-12-11 · Golden snapshots of worlds

Amended on 2026-12-12: the level-1 and level-2 snapshots were regenerated
after the generator revision (D-051 to D-059; CHANGELOG, "Data changes") and
reproduce on numpy 2.1.0 and 2.5.x; the level-0 snapshots are unchanged.
The level-2 snapshots were regenerated once more after D-063 (λ and claim
counts only).

- **Decision:** nine snapshots `tests/golden/data/world_l{0,1,2}_d{0,1,2}.json`
  (levels 0–2 × `dgp_seed` 0–2), each with 5,000 policies, `seed` 0, both
  split parts, X, exposure, claim counts and the truth, in the format of D-011.
  They were generated with numpy 2.5.3 and reproduce unchanged with numpy
  2.1.0 and pandas 2.2.3.
- **Alternatives:** fewer policies at level 2, or digests plus a sample of
  values for the noise columns.
- **Rationale:** the snapshots cover every level with its own knobs at both
  ends of the supported numpy range. A level-2 file is about 1.26 MB (5.15 MiB
  for all nine) because float columns are stored in full and the ten noise
  columns dominate; whether to shrink them is open for the owner.

## D-050 · 2026-12-11 · Version 0.1.0.dev0

- **Decision:** `insbench.__version__` is `0.1.0.dev0` until the release.
- **Alternatives:** 0.1.0 now.
- **Rationale:** the version 0.1.0 and its publication need the owner's
  confirmation.

## D-051 · 2026-12-12 · `nonlin` with shape-constrained anchors and no residualisation — owner-approved

Supersedes D-016 for `lin` and `nonlin`; `inter` stays orthogonalised.

Amended by D-063: `inter` is residualised only on additive functions of the
features of its own terms (not on `[X_lin, z_nonlin, S]`), and the shares are
two R² values (non-linear = additive class minus linear design, interaction
= 1 − additive), not `w_inter / Var_R(η)`. The level-2 shares and corner
figures below are from before D-063; current: shares 0.652 / 0.054 / 0.288,
`|z_inter|` up to 15.2 at the corners against 8.2 on R, worst corner λ 65.1
against 1.32 on R.

- **Decision:**
  - The smooth shapes have anchors with a fixed direction (`SHAPES` in
    `insbench/components/nonlin.py`): increasing for `bonus_malus`
    (`(t + log 2)²`) and `density` (`−exp(−t/3)`), decreasing and saturating
    for `vehicle_age` (`−(1 − exp(−V/2.5))`), a valley for `driver_age`
    (D-053). Knots and coefficient noise are drawn as before (D-040, same
    draws in the same order); the noisy coefficients are then put into the
    shape: sorted ascending or descending for a monotone feature; for the
    valley, the part up to the anchor's minimum sorted descending and the
    part after it rebuilt convex (D-052).
  - By the variation-diminishing property of B-splines a monotone
    coefficient sequence gives a monotone function, and a valley whose right
    part has non-decreasing slopes against the Greville abscissae stays
    unimodal when a linear term with a non-positive slope is added. With the
    signs of `lin`, the main effect of every numeric feature (its `lin` and
    `nonlin` parts) has a guaranteed direction on the whole logical range at
    every knob setting: non-decreasing in `bonus_malus`, `density` and
    `vehicle_power`, non-increasing in `vehicle_age` and `licence_years`,
    non-increasing and then non-decreasing in `driver_age`. Tests check it.
  - No residualisation on the `lin` design and no projection of the steps on
    the smooth part: `z_nonlin = std(√(1 − q)·g_smooth + √q·g_step)` with
    `g_smooth` and `g_step` the standardised weighted sums. `inter` is still
    residualised on `[X_lin, z_nonlin, S]` (D-043).
  - The weights `w_k` are nominal and `Var_R(η)` is not 1 (`sd_R(η)` median
    1.14 at level 1, 1.16 at level 2). The world summary
    `reference["shares"]` replaces `variance_shares`: on R, linear = R² of η
    on the linear design (least squares with intercept), interaction =
    `w_inter / Var_R(η)` (exact, by orthogonality), non-linear = the rest.
    `reference["main_effects"]` gives the log range, argmin and argmax of
    each numeric main effect between the 1 % and 99 % quantiles of R
    (internal `World.main_effect`).
- **Effect** (R of `dgp_seed` 0–19, median [min, max]): level 1 (weights
  0.1 / 0.9 / 0) linear share 0.789 [0.697, 0.843], non-linear 0.211
  [0.157, 0.303]; level 2 (0.3 / 0.3 / 0.4, `step_share` 0.3) linear 0.652
  [0.629, 0.680], non-linear 0.048 [0.038, 0.069], interaction 0.297
  [0.282, 0.312]. The nominal weights overstate the non-linear share
  because monotone shapes are largely linear in the transforms:
  corr(`z_lin`, `z_nonlin`) is 0.48 [0.31, 0.67] at level 1 and 0.58
  [0.47, 0.70] at level 2. Off R, at the corners of the box of valid
  feature values: at level 1 the largest λ is 9.0 (90 times `target_freq`)
  against 3.7 on R, `|z_nonlin|` ≤ 6.9 (6.5 on R) and `|z_lin|` up to 8.5
  (5.0 on R), against `|z_nonlin|` of about 17 before (D-027); at level 2
  `|z_inter|` reaches 16.5 against 7.95 on R, and the worst corner
  (`dgp_seed` 18: driver_age 90, licence_years 0, bonus_malus 230,
  vehicle_age 0, vehicle_power 15, density 30,000, B05, diesel, R06) has
  λ 92.7 against at most 1.25 on R, because the additive fit that `inter`
  subtracts is unbounded off R.
- **Alternatives:** keeping the residualisation and exact shares (D-016):
  monotone shapes and exact orthogonal shares cannot both hold. The residual
  of a near-linear monotone anchor is a small, noise-dominated U that is
  then rescaled up; in v0.1 as first built, some bonus-malus values in 54–100
  were more than 10 % safer than 50 in 39 of 40 worlds. Unconstrained noisy
  coefficients (non-monotone shapes); constraints checked on a grid (no
  guarantee between grid points).
- **Rationale:** a truth in which a higher bonus-malus lowers the risk in
  most worlds is not credible. Constraints on the coefficients give the
  directions everywhere by a theorem. Measured shares report what the
  weights no longer state, and the levels are defined by class ceilings
  instead (D-057).

## D-052 · 2026-12-12 · Saturation of spline coefficients and the valley's convex rebuild

Revises D-027 for the smooth shapes of `nonlin`.

- **Decision:**
  - A smooth shape is saturated on its standardised B-spline coefficients:
    `f̃_j = std Σ_i sat((c_ji − mean_R f_j) / sd_R f_j)·B_ji`. B-splines are
    non-negative and sum to one, so the result is bounded by 3 like a
    saturated value; `sat` is increasing, so sorted coefficients stay
    sorted. Step functions (on their three levels) and `inter` are
    saturated as in D-027.
  - `sat` is concave above 0, so the valley's convex rebuild is applied
    again to the saturated coefficients.
  - Convex rebuild of the right part of the valley (`nonlin._convex_rise`):
    the right part starts at the valley's floor (the minimum of the sorted
    left part, which replaces the coefficient at the anchor's minimum); the
    absolute increments of the path from there to the last coefficient
    become slopes against the Greville abscissae, sorted ascending and laid
    out again; the rebuilt part is scaled so that it ends at the last
    coefficient (the net rise), or stays flat at the floor if the last
    coefficient is lower.
  - Two edge cases that hypothesis found (a floor below the coefficient at
    the minimum; a subnormal last coefficient whose scaling overflowed to
    infinity) are pinned as explicit examples in `tests/test_components.py`.
- **Alternatives:** saturating the values, `sat(std f_j)`, as D-027
  specified: it keeps monotone shapes monotone but flattens the valley's
  rise near age 90, and with the negative `lin` slope of `driver_age` the
  main effect then falls again. 20 of 180 worlds were not unimodal (`w_lin`
  0.7: 2 of 20; 0.8: 5; 0.9: 6; 0.95: 7), none with coefficient
  saturation. Scaling the rebuilt rise to the sum of the absolute increments
  (the first implementation): the coefficient noise then inflated the rise,
  up to 26 times the minimum of the age curve at age 90.
- **Rationale:** coefficient saturation keeps the tail bound of D-027 and
  the shape guarantees of D-051 together. Scaling to the net rise keeps the
  scale of the anchor: the noise changes the shape of the rise, not its
  height.

## D-053 · 2026-12-12 · An exaggerated driver-age U; level 1 at `signal_strength` 0.6

Supersedes D-028 (reverted).

- **Decision:**
  - The `driver_age` anchor is `exp(−(A − 18)/8) + max(0, (A − 30)/60)²`, a
    valley with its minimum at 41.7 and the value 1.0 at ages 18 and 90. Its
    shape weight is Uniform(2, 3); the other smooth shapes and the steps keep
    Uniform(0.5, 1.5). The weight applies at every level with `nonlin`, so
    level 2 has the same U at its smaller `nonlin` weight.
  - Presets: level 0 unchanged; level 1 `signal_strength` 0.6, weights
    (0.1, 0.9, 0), `frailty_var` 0.3, no steps; level 2 unchanged
    (`signal_strength` 0.6, weights (0.3, 0.3, 0.4), `step_share` 0.3,
    3 interactions, 10 noise features). `signal_strength` is 0.6 at every
    level.
  - Relativities of the age curve against its minimum, medians over worlds:
    level 1 about 4.9 at age 20 and 4.8 at age 90 (2.9–9.2 over the worlds;
    `dgp_seed` 0–99); level 2 2.1 at age 20 and 1.45 at age 90 (1.25–1.81;
    `dgp_seed` 0–19). The level-1 U is exaggerated on purpose: a modelling
    choice, not a calibration claim (`docs/calibration.md`).
- **Protocol:** tuning worlds `dgp_seed` 0–99 (D-023) with `seed` 0, 200,000
  policies, `split("random", 0.2)`, ceilings on the 40,000-policy test part,
  criteria of D-057 (`benchmarks/score_table.py run … --levels 0 1 2 --first
  0 --last 99 --seed 0 --ceilings-only`). Level-1 record: the anchor is
  `exp(−(A − 18)/τ) + κ·max(0, (A − k)/(90 − k))²`; the gap is additive minus
  linear ceiling; "fail" counts worlds below 0.08; the age columns are
  medians over worlds of the relativity at ages 20 and 90 against the
  minimum of the age curve.

  | Variant | Gap median / min | Fail | Age 20 | Age 90 median [range] |
  | --- | --- | --- | --- | --- |
  | provisional: τ 10, k 50, κ 0.8, age weight U(1, 3), `w_lin` 0.1 | 0.105 / 0.035 | 23 | 3.8 | 3.5 [1.5, 8.2] |
  | same with `w_lin` 0.05 | 0.123 / 0.040 | 11 | | |
  | same with `w_lin` 0 | 0.183 / 0.060 | 4 | | |
  | τ 10, k 40, κ 0.8, U(2, 3), `w_lin` 0.1 | 0.130 / 0.043 | 6 | 4.3 | 3.6 [2.1, 10.3] |
  | τ 10, k 35, κ 1.0, U(2, 3), `w_lin` 0.1, rise scaled to the sum of increments | 0.165 / 0.075 | 1 | 4.4 | 4.7 [2.5, 19.1] |
  | τ 8, k 30, κ 1.0, U(2, 3), `w_lin` 0.1, net rise (chosen) | 0.185 / 0.101 | 0 | 4.9 | 4.8 [2.9, 9.2] |

  Final presets on the 100 tuning worlds (level 2 with the `inter`
  construction of D-063):

  | Level | Linear ceiling median [min, max] | Additive ceiling min | Additive − linear median / min / 5 % quantile | 1 − additive median / min | Worlds failing |
  | --- | --- | --- | --- | --- | --- |
  | 0 | 1.0000 [1.000000, 1.0000] | 1.000000 | 0 | 0 | 0 / 100 |
  | 1 | 0.8129 [0.7140, 0.8993] | 0.999983 | 0.187 / 0.101 / 0.120 | 0 | 0 / 100 |
  | 2 | 0.7166 [0.6523, 0.7837] | 0.727113 | 0.063 / 0.038 / 0.046 | 0.221 / 0.170 | 0 / 100 |

- **Findings:** the level-1 gap is driven by the part of the driver-age
  valley that a straight line in age cannot follow: over the tuning worlds
  corr(gap, measured non-linear share) = 0.96 and corr(gap, argmin of the
  age curve) = −0.68, since a late minimum leaves most policies on the
  falling branch, which a line follows. Hence the earlier minimum (41.7
  instead of 53.0) and the larger weight.
- **Alternatives:** the provisional anchor (23 of 100 worlds below 0.08) and
  the intermediate variants above (1 to 6 failures); `w_lin` 0 at level 1
  (passes easily, but removes every effect of `licence_years`,
  `vehicle_power`, `vehicle_brand`, `fuel` and `region` from level 1);
  `signal_strength` 0.45 (D-028: it met the old criterion by giving the
  models less information).
- **Rationale:** with plausible monotone shapes on realistic feature
  distributions a log-linear model on the right transforms captures most of
  an additive truth (a prototype gave linear ceilings of 0.88–0.93), so a
  level whose non-linearity carries a measurable share of the attainable
  Score at 200,000 policies needs a strong curvature somewhere. Driver age is
  the rating factor where a U is expected. The young-driver side (about 4.9
  times the minimum) is plausible; the old-age side (about 4.8) is the price
  of the level and is not calibrated.

## D-054 · 2026-12-12 · Signs of interaction terms; the young-driver and power prior — owner-approved

Amended by D-063: `z_inter` is residualised only on additive functions of
the features of its own terms; no additive function of those features in
that design represents it, and it is not orthogonal to the other
components.

- **Decision:** every term of `inter` enters as `σ_k·ω''_k·p̃_k` with a sign
  `σ_k = +1` if `u < 0.5`, else −1, where `u` is one uniform drawn from
  `inter/term_<kk>` after the weight and the categorical scores. Prior
  (provisional): a term with both `driver_age` and `vehicle_power` uses the
  reversed driver-age factor `−sat((t − c)/σ)` ("youth") and `σ_k = +1`, so
  in the pair (`driver_age`, `vehicle_power`) a powerful car raises the risk
  more for a young driver; its uniform is drawn as well, so stream positions
  do not depend on the rule. The card stores `sign` and `youth` for each
  term. The signs do not change the residualisation, so `z_inter` still
  carries nothing that an additive function of its features in the span of
  the design [1, D, S] can represent (the additive class of the ceilings
  captures a little of it, spec §5.4).
- **Limitation:** the prior holds for pairs only. In the triple
  (`driver_age`, `vehicle_power`, `density`) the third factor, `sat` of the
  standardised log density, is negative for about half of R (50.3 %), so
  the age × power contrast flips sign there. The triple keeps this
  construction; the prior does not describe it.
- **Alternatives:** all terms positive (before: every numeric × numeric term
  made concordant extremes riskier, so young drivers in powerful cars came
  out safer in 39 of 39 worlds); random signs without a prior; priors for
  more pairs.
- **Rationale:** the construction should not decide which combinations of
  extremes are risky. The prior covers the one combination whose direction
  motor pricing commonly assumes; it has no recorded source yet and is
  provisional.

## D-055 · 2026-12-12 · `dependence_strength` is a per-feature coupling probability — owner-approved

- **Decision:**
  - `d` = `dependence_strength` is in [0, 1] (configuration and portfolio
    sampler): for each of the five coupled features separately, the
    probability that a policy's value follows its actual parent,
    independently across features. It is not a share of policies: only d⁵
    of the policies follow all five couplings. Five edges: `bonus_malus` ←
    `licence_years`, `vehicle_power` ← `driver_age`, `vehicle_brand` ←
    `vehicle_power`, `fuel` ← `vehicle_age`, `density` ← `region`. A policy
    is coupled for a child if `u_i < d`, with `u_i` from the sample stream
    `features/couple_<child>`; otherwise the child uses a ghost parent drawn
    from the parent's own marginal (`features/ghost_<parent>`). Every
    coupling formula is the old one at d = 1.
  - The marginals of the ten DAG features do not depend on d. For a single
    edge, `Cov(g(child), h(parent))` is d times its value at d = 1 for any
    g, h; along the chain `driver_age` → `vehicle_power` → `vehicle_brand`
    the two coupling indicators are independent, so `Cov(age, brand)` ∝ d².
    Noise features: ρ_j = 0.5·d for odd j (the cap at 1.9 is gone), so the
    marginal shape of an odd noise feature depends on d (normal at d = 0).
  - The same policies stay coupled as d grows, but `bonus_malus` and
    `vehicle_brand` are not paired across values of d (same `seed`): the
    claim count behind `bonus_malus` comes from one stream whose draws shift
    when an earlier policy's rate changes, and a brand follows the power
    actually drawn.
  - At d = 1 no coupling or ghost stream is drawn, so the output is
    bit-identical to the previous sampler (level presets, level-0 golden
    data); at d = 0 no coupling stream is drawn.
  - A ghost parent that needs two draws (`ghost_licence_years`: a Beta age,
    then an exponential delay; `ghost_vehicle_power`: a Beta age, then a
    binomial) spawns two child generators (`Generator.spawn(2)`), each making
    one draw.
  - The logical constraints (licence ≤ age − 18, area from density) and the
    age-licence delay are not couplings: corr(`driver_age`,
    `licence_years`) is 0.98 at every d.
- **Alternatives:** the old multiplier of every coupling in [0, 2]: it
  changed the marginals (at d = 0 no policy had bonus-malus 50, all were at
  100 or above, against 63.9 % at 50 at every d now), was not monotone in
  the dependence it claimed to control, and changed the truth, because R was
  drawn with the task's d (D-056). Two draws in a row from one generator:
  numpy's beta, gamma and binomial samplers use rejection, so the second
  draw would start at a position that depends on n and break prefix
  stability.
- **Rationale:** a knob named for dependence must change the dependence only;
  the marginals are calibration targets (D-020). The joint distribution of a
  child and its parent is `d·coupled + (1 − d)·product of the marginals`,
  which the tests compute exactly. One vectorised draw per generator keeps samples prefix-stable at
  every d.

## D-056 · 2026-12-12 · A canonical reference sample — owner-approved

- **Decision:** the reference sample R is drawn by `reference_sample(dgp_seed,
  *, n_ref)` with the fixed `REFERENCE_DEPENDENCE` = 1.0 and
  `REFERENCE_FULL_YEAR_SHARE` = 0.25 (`insbench/world.py`), the values of
  the level presets. A world depends on `dgp_seed` and the knobs of the
  truth only. A task with another `dependence_strength` or `full_year_share`
  has the same truth function and a different portfolio (a covariate
  shift); `target_freq` and `signal_strength` then hold exactly on R and
  approximately on the portfolio.
- **Alternatives:** drawing R with the task's portfolio knobs (before): a
  different `dependence_strength` changed the truth function itself, so a
  comparison across d mixed the effect of dependence with that of another
  world.
- **Rationale:** portfolio knobs should change the portfolio only. At the
  presets nothing changes; a world built with other values of these two
  knobs now has the truth function of the world at the preset values.

## D-057 · 2026-12-12 · Class ceilings define the levels — owner-approved

Replaces the expected-winner criterion (D-028, D-030, D-048).

- **Decision:**
  - The ceiling of a model class C on a dataset D is the largest Score any
    predictor in C can reach: `ceiling(C) = 1 − min_{f ∈ C} Excess_D(f) /
    Excess_D(c*)`. The minimiser is the Kullback-Leibler projection of λ on
    `{exp(Bθ)}`, which minimises `Σ e·(μ − λ·log μ)`; it exists and is unique
    because λ > 0. Public: `Task.ceilings(on=dataset)` returns `Ceilings`
    (`linear`, `additive`, `best_constant_excess`, `linear_excess`,
    `additive_excess`, `n_policies`; NaN when Excess(c*) = 0). Module
    `insbench.ceilings` (numpy, scipy, pandas). Ceilings are diagnostics from
    the truth: not part of the card, not under golden tests.
  - A ceiling is an in-sample optimum: the best member of the class is
    chosen on D itself, from a class whose indicators and knots also come
    from D. It is not what a model of the class reaches with unlimited
    data. A model of the class fitted on other data stays below it by its
    estimation error, which shrinks with n, plus its approximation error
    against the class, which does not (for `PoissonGAM`, fixed-knot clamped
    splines: 0.001–0.011 at 200,000 policies). The optimum is optimistic,
    more so on small datasets: the additive ceiling exceeds the Score of the
    additive class's best model fitted on 200,000 policies by about 0.003 on
    a 40,000-policy test part, 0.011–0.014 on 10,000 test policies (n =
    50,000) and 0.05–0.08 on 2,000 test policies (n = 10,000) (level 2,
    tuning worlds). Learning-curve tables must be read with this.
  - Classes, on the features of the truth (no `area`, no noise features):
    `linear` is the 39-column linear design of `PoissonGLM`; `additive` is an
    intercept, indicators of every distinct value present of the five
    integer features (reference: the most frequent value, the smallest on a
    tie), cubic B-splines of log density with 20 interior knots (knot j is
    the smallest value whose share of policies at or below it reaches j/21,
    in integer arithmetic; equal knots merged, knots at the ends dropped, the
    first basis function dropped) and one-hot `vehicle_brand`, `fuel` and
    `region` over the levels present (reference: the first level of the
    list, or the first one present). About 275 columns on 40,000 policies.
    Linear ⊂ additive, so additive ≥ linear. A pairwise class is not
    computed: at `interaction_order` 2 its ceiling is 1 by construction.
  - Algorithm: zero and exactly dependent columns are dropped once, chosen
    by a diagonally pivoted Cholesky factorisation (LAPACK `dpstrf`) of the
    unit-diagonal, exposure-weighted Gram matrix with `RANK_TOLERANCE` 1e-10;
    the start is the exposure-weighted least-squares fit of log λ; Newton
    steps are solved by Cholesky and halved until the objective (changes
    summed with `expm1`) does not increase, at most 60 times; the iteration
    stops when the Newton step changes log μ by less than `STEP_TOLERANCE`
    (1e-10) on every policy and raises `RuntimeError` after 100 iterations.
    The test is scale-free: the first rule (every coefficient of the step
    below 1e-10) let a column with tiny entries keep the step above the
    tolerance at the rounding floor, so a converged projection raised
    `RuntimeError` on a 26-policy level-2 dataset, depending on the
    numpy/scipy version. Levels 0–2 need a handful of iterations (up to 6
    at level 2; one or two at level 0).
  - Acceptance (spec §9) on `dgp_seed` 1000–1019 (D-023, D-058), 200,000
    policies, `split("random", 0.2)`, everything on the test part:
    - level 0: linear ceiling ≥ 1 − 1e-6, `PoissonGLM` Score ≥ 0.95 and Wald
      p ≥ 0.001 (D-018), in each world;
    - level 1: additive ceiling ≥ 0.98 and additive − linear ≥ 0.08, in each
      world;
    - level 2: 1 − additive ≥ 0.08 in each world;
    - frequency: 1,000,000 policies, `dgp_seed` 1000, `seed` 1000, levels
      0–2: ΣN/Σe within ±2 % of `target_freq` (relative sd about 0.5 %, a
      4-sigma band).
  - Baseline rankings are results, not criteria: `benchmarks/score_table.py`
    reports them next to the ceilings, and `benchmarks/learning_curves.py`
    gives the Scores of `PoissonGLM`, `PoissonGAM` and `LightGBMPoisson` at
    10,000 to 200,000 policies. The acceptance module fits only `PoissonGLM`
    (level 0) and scores `Null` and `Oracle` as a check of the protocol; it
    takes about 40 s with a peak of about 1.2 GB.
- **Acceptance result:** run once on 2026-12-12 at commit 3f1a7fd, all 12 tests
  passed (40.5 s, peak RSS 1.18 GB). Over `dgp_seed` 1000–1019: level 0
  linear ceiling 1 in every world, `PoissonGLM` Score min 0.985, Wald p min
  0.196; level 1 additive ceiling min 0.999983, additive − linear median
  0.162, min 0.102; level 2 1 − additive median 0.236, min 0.191; every
  criterion holds in 20 of 20 worlds. Frequency on 1 000 000 policies
  (`dgp_seed` 1000, `seed` 1000): 0.1002, 0.0998 and 0.1003 at levels 0–2.
  The full table is in spec §9.
- **Alternatives:** the expected winner ("the level's baseline has the
  highest Score in at least 18 of 20 worlds and leads the second best median
  by 0.05"): it certifies three fixed baseline configurations at 200,000
  policies, not model classes, and D-028 met it by lowering
  `signal_strength`, that is by giving the models less information. Fitted
  models as proxies for the classes (mixes estimation cost with what a class
  can express). The first IRLS step (weights `e·λ`) as start: 3 of 5,000
  random problems with log rates spread over [−6, 6] ended with a
  numerically singular Hessian, none from the chosen start. Zero columns for
  absent categorical levels.
- **Rationale:** a level is defined by what its truth contains, and a ceiling
  measures that from the truth, without fitting to claims. At level 1 the
  margin 0.08 is about four times the estimation cost of the 83-parameter
  `PoissonGAM` at the protocol size (an expected summed test Excess of
  about p/4 = 21 against a summed Excess(c*) of about 1,000 at
  `signal_strength` 0.6: about 0.02 of the Score), so the structure the
  level adds stands well above the cost of fitting a flexible model. At
  level 2 the `PoissonGAM` has 173 columns (it also splines the ten noise
  features) and costs about 0.05 of the Score, so 0.08 is only about 1.6
  times its cost there; the level-2 criterion states that interactions
  carry a visible share of the attainable Score, and the level-2 preset is
  far above it (1 − additive at least 0.170 on the tuning worlds, D-053).
  The additive threshold 0.98: at level 1 the
  additive class misses only what the 20-knot density spline cannot follow,
  at most 1.7e-5 on the 100 tuning worlds (D-053). Dropping dependent columns does not
  change the class, and the pivoted factorisation and the integer knot rule
  make the result independent of row order.

## D-058 · 2026-12-12 · Acceptance worlds use `seed` = `dgp_seed` — owner-approved

- **Decision:** each acceptance world draws its portfolio with `seed` =
  `dgp_seed` (1000–1019), and the frequency check uses `dgp_seed` 1000 with
  `seed` 1000. The presets were tuned with `seed` 0 on `dgp_seed` 0–99.
  `benchmarks/score_table.py` and `benchmarks/learning_curves.py` default to
  `seed` = `dgp_seed`; `--seed` fixes one sample seed for every world.
- **Alternatives:** `seed` 0 in every world (before).
- **Rationale:** sample streams depend on `seed` alone (D-008), so with
  `seed` 0 every world had the same features and exposures: all tuning
  worlds shared one portfolio, and acceptance would have reused it. With
  `seed` = `dgp_seed` no two acceptance worlds share a portfolio and none
  shares the tuning portfolio, so tuning and acceptance share no sample-side
  noise.

## D-059 · 2026-12-12 · Monotone step functions of vehicle age and bonus-malus — owner-approved

- **Decision:** `STEP_FEATURES` is (`vehicle_age`, `bonus_malus`);
  `driver_age` has no step function. The three levels, drawn N(0, I₃) as
  before, are sorted in the direction of the feature: ascending for
  `bonus_malus`, descending for `vehicle_age`. Thresholds are unchanged
  (D-042).
- **Alternatives:** keeping the `driver_age` step: its young-driver effect is
  in the smooth valley, and a decreasing step after the valley's minimum
  would break unimodality. Unsorted levels (non-monotone main effects).
- **Rationale:** sorted levels give each step function the direction of its
  feature's smooth shape and `lin` sign, so the guarantees of D-051 hold at
  level 2 too. Step functions of integer features lie in the additive class,
  so they count towards the additive ceiling, not the interactions.

## D-060 · 2026-12-12 · Card schema version — owner-approved

Amended by D-063: the `inter` section lost `on_nonlin` and `nonlin_share`
before version 1 was released, so the version stays 1.

- **Decision:** a card has a top-level `schema_version`
  (`insbench.card.SCHEMA_VERSION` = 1), a keyword-only field with that
  default and the first key of `to_dict` and of the JSON form. A card with
  another version raises `ValueError`, and a card without the key is
  refused. `str(card)` shows it. The version is raised whenever a key
  changes its meaning or goes away.
- **Alternatives:** no version; relying on `insbench_version`, which changes
  with every release, including releases that keep the layout.
- **Rationale:** the revision changed the meaning of keys (`shares` replaces
  `variance_shares`; the linear coefficients are those of `lin` alone;
  interaction terms gained `sign` and `youth`), and cards are meant to be
  stored and read later. No card was published before, so refusing cards
  without the key breaks nothing.

## D-061 · 2026-12-12 · Tail guards per level

Amends D-047.

- **Decision:** the slow regression guards on the tails
  (`tests/test_world.py`) use fixed knobs per level, `TAIL_KNOBS`
  (`signal_strength` 0.6; level 1 weights (0.1, 0.9, 0); level 2 weights
  (0.3, 0.3, 0.4) with `step_share` 0.3), instead of one signal strength for
  both levels, and per-level guards `TAIL_GUARDS` over `dgp_seed` 0–19. The
  worst world must still exceed a quarter of each guard.

  | Level | Largest λ | Top 0.1 % share of Excess(c*) | Largest abs z_k | Largest abs η | Largest policy share of expected claims |
  | --- | --- | --- | --- | --- | --- |
  | 1 | 8 | 0.20 | 15 | 10 | 8e-4 |
  | 2 | 10 | 0.20 | 16 | 10 | 5e-4 |

  Worst world on R after the final tuning (D-053) and D-063: level 1 3.73,
  0.117, 6.50, 6.45, 3.4e-4; level 2 5.45, 0.130, 8.20 (`z_inter`), 7.04,
  2.5e-4; no clipped policy. The comment above `TAIL_KNOBS` records these
  measurements and the rule.
- **Alternatives:** the guards of D-047 for both levels (10, 0.20, 16, 10,
  1e-3): when the guards were set, the level-1 worst world (largest λ 1.65,
  largest policy share 1.5e-4) was below a quarter of them, so they tested
  nothing there. The first per-level guards (level 1: 4, 0.15, 10, 10,
  4e-4), set at two to three times the worst world before the final tuning
  of the driver-age shape: after the stronger U of D-053 the level-1 guard
  on λ was only 1.07 times the worst world and that on the largest policy
  share 1.18 times.
- **Rationale:** a guard is a round number two to three times the worst
  world where the guard of the construction before the revision allows it
  (10, 0.20, 16, 10 and 1e-3 for both levels), and that guard otherwise, so
  no guard is wider than before the revision. Level 1 gets 8.0 (2.1 times
  the worst world), 15 (2.3 times) and 8e-4 (2.4 times); the top share
  (0.20, 1.7 times) and `|η|` (10, 1.6 times) are held at the old cap.
  Level 2 is unchanged; its guards on λ (1.8 times), the top share (1.5),
  `|z_k|` (1.95) and `|η|` (1.4) are held at the cap, and the guard on the
  largest policy share is 2.0 times the worst world.

## D-062 · 2026-12-12 · The project overview is in English — owner-approved

Amends D-003.

- **Decision:** `docs/PROJECT_OVERVIEW.md` is in English, by the owner's
  instruction of 2026-12-12. The Russian text is replaced, not kept next to
  the translation; the translation was updated to the revision of
  2026-12-12 in the same step (its "Revisions of 2026-12-12" note), and
  `AGENTS.md` says so.
- **Alternatives:** the Russian source with an English translation next to
  it (two texts to keep in step).
- **Rationale:** the owner's instruction; one source of requirements, in the
  language of the rest of the project.

## D-063 · 2026-12-12 · `inter` is residualised only on additive functions of its own features

Revises D-016 for `inter`; supersedes the `inter` parts of D-043, D-051 and
D-054. Status: changes the overview's statement on `inter`, which rests on
an owner-approved entry (D-016); awaits the owner's approval with the stage.

- **Decision:**
  - `z_inter = std res(Σ σ_k ω″_k p̃_k | [1, D, S])` on R: D holds the
    one-hot columns (without the reference level) of the categorical
    features of the selected terms, S the additive spline basis of each
    numeric feature of the terms (D-043), which reproduces `t_j`. No column
    of another feature and no `z_nonlin` enters (before: `[X_lin, z_nonlin,
    S]`).
  - `z_inter` is a function of the features of its terms alone
    (`InterComponent.features`). For a feature in no term the
    ceteris-paribus effect on log λ equals `World.main_effect` exactly, and
    the direction guarantee of D-051 holds for the truth itself, for every
    policy. For a feature in a term the interaction adds a part that depends
    on its partners, and the guarantee covers the additive part only.
  - `z_inter` is orthogonal on R only to the additive functions of its own
    features in that design, not to `X_lin`, `z_lin` or `z_nonlin`, so
    `Var_R(η) = Σ w_k + 2 Σ_{k<l} √(w_k w_l) corr(z_k, z_l)` over all three
    pairs.
  - `reference["shares"]`: linear = R² of η on the linear design; additive
    = R² of η on `insbench.ceilings.additive_class_design` of R; non-linear
    = additive − linear; interaction = 1 − additive. Without `inter` the
    additive R² is set to 1, so the shares of levels 0 and 1 are unchanged.
    The interaction share is at most `w_inter / Var_R(η)`. The additive fit
    uses sparse normal equations, a pivoted Cholesky factorisation
    (`RANK_TOLERANCE`, as the ceilings) and an explicit residual: about
    0.12 s at 200,000 policies (`build_world` at level 2 about 0.46 s
    instead of 0.42 s).
  - Card: the `inter` section is `order`, `terms`, `numeric`, `fit`
    (`linear`, `splines`), `mean`, `sd`, `condition`; `on_nonlin` and
    `nonlin_share` are gone. Only the intercept and the level columns of the
    categorical features of the terms may be non-zero in `fit.linear`, which
    is enforced on load. `schema_version` stays 1 (D-060).
  - `World` validates every feature of the truth, also those no present
    component reads; an `inter`-only world would otherwise accept invalid
    values of the features it does not read.
- **Effect:** level 2 only; level 1 is unchanged. Tuning worlds (`dgp_seed`
  0–99, `seed` 0, ceilings only): linear ceiling 0.7166 [0.6523, 0.7837],
  additive ceiling 0.7786 [0.7271, 0.8296], additive − linear median 0.063,
  min 0.038; 1 − additive median 0.221, min 0.170 (`dgp_seed` 74), 5 %
  quantile 0.181, so 100 of 100 worlds meet 1 − additive ≥ 0.08. Shares on
  R (`dgp_seed` 0–19): linear 0.652 [0.628, 0.681], non-linear 0.054
  [0.041, 0.089], interaction 0.288 [0.271, 0.309]. The main-effect log
  ranges move by at most 0.002 (through `sd_R(η)`). Tails on R, worst
  world: λ 5.45, top 0.1 % share 0.130, `|z|` 8.20 (`z_inter`), `|η|`
  7.04, largest policy share 2.5e-4, no clipped policy. Corners of the box:
  `|z_inter|` up to 15.2 against 8.2 on R; the largest corner λ of a world
  has median 10.0 and range [2.4, 65.1]; in `dgp_seed` 18 the corner policy
  of D-051 has λ 65.1 (651 times `target_freq`) against at most 1.32 on R.
  The level-2 golden snapshots changed in λ and the claim counts only.
- **Review finding:** with the old projection, in `dgp_seed` 17 at level 2,
  `licence_years` (in no term) raised log λ by +0.238 over 0–58 years
  against a main effect of −0.233; over `dgp_seed` 0–99, 19 of 217 (world,
  feature in no term) pairs differed from `main_effect` by more than 0.2 in
  log (worst 0.62). After: 0 of 217, worst 1.3e-15. A new direction test
  fails 12 of 504 ceteris-paribus curves on the old code and 0 on the new.
- **Alternatives:** keeping the old projection and documenting that main
  effects hold only for the `lin` + `nonlin` part (rejected: the very
  defect the revision removed, directions the truth does not have, would
  remain at level 2); adding the additive part of `inter` to `main_effect`
  (rejected: the directions would still not be guaranteed).
- **Rationale:** residualising on the whole linear design put a linear term
  in every design column into `z_inter`, also for features in no term, so
  the stated main effects and their directions did not describe the truth
  at level 2. Residualising only on additive functions of the term features
  keeps what the level needs (`z_inter` holds nothing that an additive model
  of its own features in that basis can represent) and leaves the effect of
  every other feature as stated. Orthogonality to the other components is
  no longer needed: the shares are measured (D-051) and the level is
  defined by its ceilings (D-057), which stay far above the criterion.
